"""One-shot hardware, package, and HuggingFace gated-repo preflight for Stage S0 server runs.

Run immediately after SSHing into the rented GPU server BEFORE downloading datasets or training:
    python scripts/17_server_s0_preflight.py --cache-dir /data/helix_s0
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.server.encoders import ENCODER_REGISTRY


REQUIRED_PACKAGES = (
    "torch",
    "timm",
    "huggingface_hub",
    "numpy",
    "scipy",
    "sklearn",
    "pandas",
    "pyarrow",
    "h5py",
    "anndata",
    "PIL",
    "tifffile",
)
OPTIONAL_PACKAGES = ("openslide",)
GATED_REPOS = (
    ("MahmoodLab/UNI2-h", "model"),
    ("paige-ai/Virchow2", "model"),
    ("MahmoodLab/hest", "dataset"),
)


def _check_hardware(cache_dir: Path) -> dict:
    info: dict = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(cache_dir)
        info["disk_free_gb"] = round(usage.free / (1024 ** 3), 1)
        info["disk_total_gb"] = round(usage.total / (1024 ** 3), 1)
    except OSError as exc:
        info["disk_error"] = str(exc)

    # Cross-platform RAM check without extra dependencies.
    ram_gb = None
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        ram_gb = round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 1)
    elif os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            ram_gb = None
    info["ram_total_gb"] = ram_gb

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        info["torch_version"] = None
        info["cuda_available"] = False
    return info


def _check_packages() -> dict:
    status = {}
    for pkg in REQUIRED_PACKAGES + OPTIONAL_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            status[pkg] = {
                "installed": True,
                "version": getattr(mod, "__version__", "unknown"),
                "required": pkg in REQUIRED_PACKAGES,
            }
        except Exception as exc:
            status[pkg] = {
                "installed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "required": pkg in REQUIRED_PACKAGES,
            }
    return status


def _check_hf_access(check_network: bool) -> dict:
    token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    result: dict = {"hf_token_env_present": token_present, "repos": {}}
    if not check_network:
        result["note"] = "Skipped remote HF check (--skip-hf-network)"
        return result
    try:
        from huggingface_hub import HfApi
    except ImportError:
        result["error"] = "huggingface_hub not installed"
        return result

    api = HfApi()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for repo_id, repo_type in GATED_REPOS:
        try:
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, token=token)
            result["repos"][repo_id] = {"accessible": True, "gated": bool(getattr(info, "gated", False))}
        except Exception as exc:
            result["repos"][repo_id] = {"accessible": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight check for HELIX Stage S0 server validation.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "work" / "server_s0_cache")
    parser.add_argument("--skip-hf-network", action="store_true", help="Do not query remote HuggingFace endpoints.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    hw = _check_hardware(args.cache_dir)
    pkgs = _check_packages()
    hf = _check_hf_access(check_network=not args.skip_hf_network)

    warnings = []
    if not hw.get("cuda_available"):
        warnings.append("CUDA GPU not detected (CPU-only mode is too slow for real UNI2-h / Virchow2 extraction).")
    elif hw.get("gpu_vram_gb", 0) < 20:
        warnings.append(f"GPU VRAM is {hw.get('gpu_vram_gb')} GB (< 20 GB recommended for UNI2-h BF16 batching).")
    if hw.get("ram_total_gb") is not None and hw["ram_total_gb"] < 48:
        warnings.append(f"System RAM is {hw['ram_total_gb']} GB (< 64 GB recommended for Visium HD / WSI decoding).")
    if hw.get("disk_free_gb") is not None and hw["disk_free_gb"] < 150:
        warnings.append(f"Free disk is {hw['disk_free_gb']} GB (< 200 GB recommended for Stage S0).")
    missing_req = [k for k, v in pkgs.items() if v["required"] and not v["installed"]]
    if missing_req:
        warnings.append(f"Missing required Python packages: {', '.join(missing_req)}")
    for repo_id, st in hf.get("repos", {}).items():
        if not st.get("accessible"):
            warnings.append(f"HuggingFace repo inaccessible: {repo_id} (apply for academic access & export HF_TOKEN)")

    report = {
        "hardware": hw,
        "packages": pkgs,
        "encoders_supported": sorted(ENCODER_REGISTRY),
        "huggingface": hf,
        "warnings": warnings,
        "ready_for_s0": len(warnings) == 0,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== HELIX Stage S0 Server Preflight ===")
    print(f"GPU: {hw.get('gpu_name', 'None')} ({hw.get('gpu_vram_gb', 0)} GB) | RAM: {hw.get('ram_total_gb')} GB | "
          f"CPU: {hw.get('cpu_count')} | Free Disk: {hw.get('disk_free_gb')} GB")
    print(f"HF_TOKEN env present: {hf['hf_token_env_present']}")
    if warnings:
        print("\nWarnings / Action Needed:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\nALL CHECKS PASSED: Server is ready for Stage S0!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
