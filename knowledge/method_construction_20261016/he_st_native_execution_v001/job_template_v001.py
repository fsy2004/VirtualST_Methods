#!/usr/bin/env python3
"""Describe a future native job; only --prepare-metadata may launch preparation.

Standard library only. Never writes a release or executes run/fixture/_worker.
No arguments prints a plan with explicit unknown-host/executable placeholders.
"""
import argparse
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys


SCOPE = "knowledge/method_construction_20261016/he_st_native_execution_v001"
WORK = "work/method_construction_20261016/he_st_native_execution_v001"
OUTPUT = WORK + "/actual/output"
PROPOSAL = "experiments/HE_ST_NATIVE_ENGINEERING_20261017/proposal_config_v001.json"
MODULE = "virtualst.he_st_native_execution_v001.cli"
UNKNOWN_PYTHON = "<FUTURE_FROZEN_PYTHON_EXECUTABLE>"
UNKNOWN_HOST = "<OWNER_FROZEN_HOST_JSON>"
UNKNOWN_RELEASE = "<OWNER_AUTHORED_EXACT_RELEASE_JSON>"


def relative(value):
    if (not value or "\\" in value or "\x00" in value or ":" in value
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive
            or any(part in (".", "..", "") for part in value.split("/"))
            or str(PurePosixPath(value)) != value):
        raise ValueError("Expected a canonical repository-relative POSIX path: " + value)
    return value


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    result.add_argument("--proposal", default=PROPOSAL)
    result.add_argument("--card", default=SCOPE + "/future_actual_card_v001.json")
    result.add_argument("--host", help="Repository-relative future host JSON; never inferred")
    result.add_argument("--python-executable", help="Exact absolute future interpreter path")
    result.add_argument("--output", default=OUTPUT, help="Expected execution output, NOT prepare --output")
    result.add_argument("--release", help="Repository-relative owner-authored release; command rendering only")
    result.add_argument("--stage", choices=("all", "cuda_interface"), default="all")
    result.add_argument("--prepare-metadata", action="store_true",
                        help="Explicit future opt-in: execute ONLY native metadata preparation")
    return result


def plan(args):
    root = Path(args.root)
    if not root.is_absolute():
        raise ValueError("--root must be the absolute sole repository root")
    for value in (args.proposal, args.card, args.output, args.host, args.release):
        if value is not None:
            relative(value)
    if not any(args.card.startswith(prefix + "/") for prefix in (SCOPE, WORK)):
        raise ValueError("--card must remain inside a native execution card/work scope")
    if args.output != OUTPUT:
        raise ValueError("Current native CLI fixes output_relative to " + OUTPUT
                         + "; it exposes no execution-output override")
    if args.python_executable and not Path(args.python_executable).is_absolute():
        raise ValueError("--python-executable must be an exact absolute path")
    executable = args.python_executable or UNKNOWN_PYTHON
    common = [executable, "-B", "-m", MODULE]
    return {
        "status": "DESCRIBE_ONLY_NOT_EXECUTION_READINESS",
        "actual_host": "UNKNOWN_UNVERIFIED; a supplied path is not a measured host",
        "cwd": str(root),
        "environment_set": {"PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
        "prepare_argv": common + ["prepare", "--root", str(root), "--proposal", args.proposal,
                                   "--output", args.card, "--mode", "actual", "--host", args.host or UNKNOWN_HOST],
        "owner_only_future_run_argv": common + ["run", "--root", str(root), "--card", args.card,
                                                "--release", args.release or UNKNOWN_RELEASE, "--stage", args.stage],
        "expected_execution_output_relative": args.output,
        "limits": "Inherited from proposal and card.py DEFAULT_LIMITS; no CLI limit override",
        "release": "Never created or executed by this wrapper; exact source/input/budget/host freeze required",
    }


def bounded_path(root, reference):
    current = root
    for part in reference.split("/"):
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Symlink/junction references are forbidden: " + reference)
    if not current.resolve().is_relative_to(root):
        raise ValueError("Reference escapes repository: " + reference)
    return current


def prepare_metadata(args, description):
    if not args.host or not args.python_executable:
        raise ValueError("--prepare-metadata requires explicit --host and --python-executable")
    root = Path(args.root)
    if root.is_symlink() or (hasattr(root, "is_junction") and root.is_junction()):
        raise ValueError("Repository root must not be a symlink/junction")
    root = root.resolve()
    paths = {key: bounded_path(root, getattr(args, key)) for key in ("proposal", "card", "host", "output")}
    if paths["card"].exists() or paths["output"].exists():
        raise ValueError("Card/output already exists; preserve it, do not retry or overwrite")
    if not paths["proposal"].is_file() or not Path(args.python_executable).is_file():
        raise ValueError("Exact proposal and future executable must already exist")
    if paths["host"].stat().st_size > 8 * 2**20:
        raise ValueError("Host metadata exceeds 8 MiB")
    def unique(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("Duplicate host JSON key: " + key)
            obj[key] = value
        return obj
    def invalid_constant(value):
        raise ValueError("Invalid host JSON constant: " + value)
    host = json.loads(paths["host"].read_text(encoding="utf-8-sig"),
                      object_pairs_hook=unique, parse_constant=invalid_constant)
    if not isinstance(host, dict):
        raise ValueError("Host metadata must be a JSON object")
    for key in ("python_executable", "hostname", "os", "device"):
        if (not isinstance(host.get(key), str) or not host[key].strip()
                or any(mark in host[key] for mark in ("<", ">"))):
            raise ValueError("Concrete host field required: " + key)
    for key in ("RAM_nominal_bytes", "GPU_nominal_bytes"):
        if type(host.get(key)) is not int or host[key] <= 0:
            raise ValueError("Positive integer host byte field required: " + key)
    if (host["device"] != "cuda:0" or not Path(host["python_executable"]).is_absolute()
            or Path(host["python_executable"]).resolve() != Path(args.python_executable).resolve()):
        raise ValueError("Frozen cuda:0 and exact matching executable are required")
    environment = dict(os.environ)
    environment.update(description["environment_set"])
    # Only this explicit branch imports the PROJECT in a separate metadata-only process.
    # No run argv, release writer, backend construction or payload hash/decode exists here.
    return subprocess.run(description["prepare_argv"], cwd=root, env=environment, check=False).returncode


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        description = plan(args)
        if args.prepare_metadata:
            return prepare_metadata(args, description)
        print(json.dumps(description, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "TEMPLATE_REFUSED", "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
