"""Offline, frozen Kaiko ViT-B/16 extraction from registered ST-Net spots.

The input adapter supplies exact source-ID joins and raw 224-pixel RGB crops.
This module never passes RNA counts to the image encoder. Its output is a
per-section NPZ with coordinate-order embeddings and an auditable run receipt.
It is an extraction tool, not a predictor or a scientific validation result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Callable, Sequence

import numpy as np
import torch

from src import stnet_input


PATCH_SIZE = 224
EMBEDDING_DIM = 768
MODEL_NAME = "vit_base_patch16_224"
NPZ_SCHEMA = "virtualst.frozen_kaiko_embeddings.v1"
PREPROCESSING = {
    "image": "raw-orientation RGB; 224x224 pixels centered at round-half-even source X,Y",
    "border": "reject",
    "resize": None,
    "pixel_range": "uint8 [0,255] -> float32 [0,1]",
    "channel_order": "RGB",
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5],
    "source_scale": "nominal ST-Net estimate only; no scanner calibration or resampling",
}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_SAFE_SECTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_gene_ids(gene_ids: Sequence[str]) -> str:
    return sha256(json.dumps(list(gene_ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _inside(root: Path, value: str | Path, *, must_exist: bool = False) -> Path:
    candidate = Path(value)
    path = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=must_exist)
    if not path.is_relative_to(root):
        raise ValueError(f"path escapes repository: {value}")
    return path


def _read_resource(path: Path) -> tuple[dict, str]:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("resource manifest exceeds 1 MiB")
    payload = path.read_bytes()
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("resource manifest must be an object")
    return value, sha256(payload).hexdigest()


def _positive_bound(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("registered extraction wall-time ceiling exceeded")


def _atomic_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".receipt-", suffix=".json", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _validate_run(args: argparse.Namespace) -> dict:
    root = Path(args.repository_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("repository root is not a directory")
    resource_path = _inside(root, args.resource_manifest, must_exist=True)
    input_path = _inside(root, args.input_manifest, must_exist=True)
    catalog_path = _inside(root, args.catalog_manifest, must_exist=True) if args.catalog_manifest else None
    output_dir = _inside(root, args.output_dir)
    receipt_path = _inside(root, args.receipt)
    resource, resource_hash = _read_resource(resource_path)
    if resource.get("encoder") != "Kaiko pathology ViT-B/16" or resource.get("release_tag") != "0.0.1":
        raise ValueError("unsupported registered encoder or release")
    if resource.get("server") is not False:
        raise ValueError("local-only manifest required")
    allowed = resource.get("allowed_sections")
    if not isinstance(allowed, list) or not allowed or len(set(allowed)) != len(allowed):
        raise ValueError("registered allowed_sections missing or duplicated")
    if not args.section or len(set(args.section)) != len(args.section) or any(s not in allowed for s in args.section):
        raise ValueError("requested section is not uniquely registered")
    if any(not isinstance(s, str) or _SAFE_SECTION.fullmatch(s) is None or ".." in s
           for s in args.section):
        raise ValueError("unsafe section ID")
    bounds = {
        "wall": _positive_bound(resource.get("maximum_pilot_wall_seconds"), "registered wall ceiling"),
        "batch": _positive_bound(resource.get("maximum_initial_batch_size"), "registered batch ceiling"),
        "image": _positive_bound(resource.get("maximum_image_pixels"), "registered image ceiling"),
        "counts": _positive_bound(resource.get("maximum_selected_count_bytes"), "registered count ceiling"),
        "threads": _positive_bound(resource.get("maximum_torch_threads"), "registered thread ceiling"),
    }
    for supplied, label, registered in (
        (args.max_wall_seconds, "wall", bounds["wall"]),
        (args.batch_size, "batch", bounds["batch"]),
        (args.max_image_pixels, "image", bounds["image"]),
        (args.max_selected_count_bytes, "counts", bounds["counts"]),
        (args.torch_threads, "threads", bounds["threads"]),
    ):
        if type(supplied) is not int or supplied < 1 or supplied > registered:
            raise ValueError(f"{label} must be within the registered ceiling")
    if args.device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    declared_output = resource.get("outputs")
    if not isinstance(declared_output, str):
        raise ValueError("registered output destinations missing")
    for target in (output_dir, receipt_path):
        relative = target.relative_to(root).as_posix()
        if target == output_dir:
            if relative not in declared_output or not relative.startswith("data/derived/"):
                raise ValueError("output directory is not registered")
        elif target.parent.relative_to(root).as_posix() not in declared_output:
            raise ValueError("receipt directory is not registered")
    weight_path = _inside(root, resource.get("destination", ""), must_exist=True)
    if weight_path != _inside(root, args.weight_file, must_exist=True):
        raise ValueError("weight path differs from registered destination")
    if weight_path.stat().st_size != _positive_bound(resource.get("bytes"), "registered weight bytes"):
        raise ValueError("weight byte length differs from registration")
    if not isinstance(args.expected_weight_sha256, str) or _DIGEST.fullmatch(args.expected_weight_sha256) is None:
        raise ValueError("expected local weight SHA-256 is required")
    weight_hash = _hash_file(weight_path)
    if weight_hash != args.expected_weight_sha256:
        raise ValueError("local weight SHA-256 mismatch")
    license_path = weight_path.parent / "LICENSE.original.txt"
    if not license_path.is_file() or _hash_file(license_path) != resource.get("license_sha256"):
        raise ValueError("registered encoder license missing or changed")
    runtime_dir = _inside(root, resource.get("runtime_target", ""), must_exist=True)
    if not runtime_dir.is_dir():
        raise ValueError("isolated timm runtime target is absent")
    dependency = resource.get("dependency_artifact")
    if not isinstance(dependency, dict) or dependency.get("version") != "1.0.30":
        raise ValueError("unexpected timm version declaration")
    if receipt_path.exists():
        raise FileExistsError("receipt already exists; preserve the earlier attempt")
    for section in args.section:
        if (output_dir / f"{section}.npz").exists():
            raise FileExistsError(f"embedding output already exists for {section}")
    return {
        "root": root, "resource": resource, "resource_path": resource_path,
        "resource_sha256": resource_hash, "input_path": input_path,
        "catalog_path": catalog_path, "output_dir": output_dir,
        "receipt_path": receipt_path, "weight_path": weight_path,
        "weight_sha256": weight_hash, "license_path": license_path,
        "runtime_dir": runtime_dir,
    }


def load_local_model(weight_path: Path, runtime_dir: Path, device: str) -> torch.nn.Module:
    """Load only the local plain state dict into a locally constructed timm model."""
    sys.path.insert(0, str(runtime_dir))
    try:
        import timm
        if (getattr(timm, "__version__", None) != "1.0.30" or
                not Path(timm.__file__).resolve().is_relative_to(runtime_dir)):
            raise ValueError("timm did not load from the pinned isolated target")
        model = timm.create_model(MODEL_NAME, num_classes=0,
                                  dynamic_img_size=True, pretrained=False)
        state = torch.load(weight_path, weights_only=True, map_location="cpu")
        if (type(state) is not dict or not state or
                any(type(key) is not str or not isinstance(value, torch.Tensor)
                    for key, value in state.items())):
            raise ValueError("checkpoint is not a plain tensor state dict")
        expected = model.state_dict()
        if state.keys() != expected.keys():
            missing = sorted(set(expected) - set(state))
            unexpected = sorted(set(state) - set(expected))
            raise ValueError(f"checkpoint state keys differ: {len(missing)} missing, {len(unexpected)} unexpected")
        for key, value in state.items():
            if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
                raise ValueError(f"checkpoint tensor shape/dtype differs: {key}")
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)
        model.eval()
        return model.to(device)
    finally:
        sys.path.remove(str(runtime_dir))


def _tensor_from_crop(crop: stnet_input.Crop) -> torch.Tensor:
    if crop.image.mode != "RGB" or crop.image.size != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError("crop must be native 224x224 RGB")
    if any(crop.padding_left_top_right_bottom):
        raise ValueError("padded crops are excluded from this extraction")
    pixels = np.asarray(crop.image)
    if pixels.dtype != np.uint8 or pixels.shape != (PATCH_SIZE, PATCH_SIZE, 3):
        raise ValueError("crop pixels must be RGB uint8")
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).to(torch.float32)
    return tensor.div_(255.0).sub_(0.5).div_(0.5)


def extract_section(data: stnet_input.SectionData, model: torch.nn.Module,
                    *, device: str, batch_size: int, deadline: float) -> tuple[np.ndarray, dict]:
    """Extract in coordinate order; the only model input is transformed RGB."""
    if len(data.spots) < 1:
        raise ValueError("section has no coordinate-selected spots")
    if batch_size < 1 or batch_size > 8:
        raise ValueError("batch size outside local extraction bound")
    features = np.empty((len(data.spots), EMBEDDING_DIM), dtype=np.float32)
    processed = 0
    batches = 0
    crop_seconds = 0.0
    inference_seconds = 0.0
    pending: list[torch.Tensor] = []

    def flush() -> None:
        nonlocal processed, batches, inference_seconds
        if not pending:
            return
        _check_deadline(deadline)
        start = time.monotonic()
        tensor = torch.stack(pending).to(device)
        with torch.inference_mode():
            result = model(tensor)
        if not isinstance(result, torch.Tensor) or result.shape != (len(pending), EMBEDDING_DIM):
            raise ValueError("encoder must produce one 768-dimensional vector per crop")
        if not bool(torch.isfinite(result).all().item()):
            raise ValueError("encoder produced nonfinite features")
        features[processed:processed + len(pending)] = result.detach().to("cpu", dtype=torch.float32).numpy()
        if device == "cuda":
            torch.cuda.synchronize()
        inference_seconds += time.monotonic() - start
        processed += len(pending)
        batches += 1
        pending.clear()
        _check_deadline(deadline)

    start_crop = time.monotonic()
    for index, crop in enumerate(stnet_input.iter_crops(data, PATCH_SIZE, border="reject")):
        _check_deadline(deadline)
        if index >= len(data.spots):
            raise ValueError("crop stream exceeded coordinate-selected spots")
        spot = data.spots[index]
        if (crop.source_id != spot.source_id or crop.x != spot.x or crop.y != spot.y or
                crop.center_col != round(spot.x) or crop.center_row != round(spot.y)):
            raise ValueError("crop ID or center differs from coordinate-order source")
        pending.append(_tensor_from_crop(crop))
        if len(pending) == batch_size:
            crop_seconds += time.monotonic() - start_crop
            flush()
            start_crop = time.monotonic()
    crop_seconds += time.monotonic() - start_crop
    flush()
    if processed != len(data.spots):
        raise ValueError("crop stream omitted coordinate-selected spots")
    return features, {
        "spot_count": processed, "batch_count": batches,
        "crop_wall_seconds": crop_seconds,
        "inference_wall_seconds": inference_seconds,
    }


def _write_section_npz(path: Path, data: stnet_input.SectionData, embeddings: np.ndarray,
                       provenance: dict) -> str:
    if embeddings.shape != (len(data.spots), EMBEDDING_DIM) or embeddings.dtype != np.float32:
        raise ValueError("embedding matrix does not match selected spot count/dimension")
    if path.exists():
        raise FileExistsError("embedding output already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    coordinates = np.asarray([(s.x, s.y) for s in data.spots], dtype=np.float64)
    centers = np.asarray([(round(s.x), round(s.y)) for s in data.spots], dtype=np.int64)
    grid = np.asarray([(s.grid_row, s.grid_col) for s in data.spots], dtype=np.int64)
    with tempfile.NamedTemporaryFile(mode="w+b", dir=path.parent,
                                     prefix=".embeddings-", suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(
                handle, schema=np.asarray(NPZ_SCHEMA),
                section_id=np.asarray(data.section), patient_id=np.asarray(data.source_patient_label),
                spot_ids=np.asarray([s.source_id for s in data.spots], dtype=np.str_),
                xy=coordinates, center_xy=centers, grid_row_col=grid,
                embeddings=embeddings,
                provenance_json=np.asarray(json.dumps(provenance, sort_keys=True, ensure_ascii=False)),
            )
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if path.exists():
            raise FileExistsError("embedding output appeared during extraction")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return _hash_file(path)


def load_embeddings(path: str | Path, *, expected_sha256: str | None = None,
                    expected_spot_ids: Sequence[str] | None = None) -> dict:
    """Read a completed encoder NPZ without pickle and verify shape and ID order.

    A caller doing RNA readout must pass `expected_spot_ids` from its separately
    verified SectionData and compare patient/section/source hashes as appropriate.
    """
    path = Path(path).resolve(strict=True)
    if expected_sha256 is not None:
        if _DIGEST.fullmatch(expected_sha256) is None or _hash_file(path) != expected_sha256:
            raise ValueError("embedding NPZ SHA-256 mismatch")
    required = {"schema", "section_id", "patient_id", "spot_ids", "xy", "center_xy",
                "grid_row_col", "embeddings", "provenance_json"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("embedding NPZ schema fields differ")
        record = {key: archive[key].copy() for key in required}
    if record["schema"].shape != () or str(record["schema"]) != NPZ_SCHEMA:
        raise ValueError("unknown embedding NPZ schema")
    for scalar in ("section_id", "patient_id", "provenance_json"):
        if record[scalar].shape != () or not str(record[scalar]):
            raise ValueError(f"invalid embedding NPZ scalar: {scalar}")
    ids = record["spot_ids"]
    if ids.ndim != 1 or ids.dtype.kind != "U" or len(ids) < 1 or len(set(ids.tolist())) != len(ids):
        raise ValueError("invalid or duplicate embedding spot IDs")
    if expected_spot_ids is not None and ids.tolist() != list(expected_spot_ids):
        raise ValueError("embedding spot order differs from verified source IDs")
    count = len(ids)
    if (record["xy"].shape != (count, 2) or record["xy"].dtype != np.float64 or
            not np.isfinite(record["xy"]).all()):
        raise ValueError("invalid source XY in embedding NPZ")
    for key in ("center_xy", "grid_row_col"):
        if record[key].shape != (count, 2) or record[key].dtype != np.int64:
            raise ValueError(f"invalid {key} in embedding NPZ")
    if (record["embeddings"].shape != (count, EMBEDDING_DIM) or
            record["embeddings"].dtype != np.float32 or
            not np.isfinite(record["embeddings"]).all()):
        raise ValueError("invalid embedding matrix")
    if not np.array_equal(record["center_xy"], np.rint(record["xy"]).astype(np.int64)):
        raise ValueError("pixel centers differ from round-half-even source XY")
    provenance = json.loads(str(record["provenance_json"]))
    if (not isinstance(provenance, dict) or provenance.get("schema") != NPZ_SCHEMA or
            provenance.get("section") != str(record["section_id"]) or
            provenance.get("source_patient_label") != str(record["patient_id"])):
        raise ValueError("embedding provenance differs from section/patient")
    record["provenance"] = provenance
    return record


def run(args: argparse.Namespace, *, model_loader: Callable = load_local_model,
        section_loader: Callable = stnet_input.load_section) -> dict:
    """Execute a bounded attempt; leave a running or failed receipt on interruption."""
    config = _validate_run(args)
    started = time.monotonic()
    cpu_started = time.process_time()
    deadline = started + args.max_wall_seconds
    code_path = Path(__file__).resolve(strict=True)
    adapter_path = Path(stnet_input.__file__).resolve(strict=True)
    bound_files = {
        "encoder_code_sha256": _hash_file(code_path),
        "adapter_code_sha256": _hash_file(adapter_path),
        "resource_manifest_sha256": config["resource_sha256"],
        "input_manifest_sha256": _hash_file(config["input_path"]),
    }
    if config["catalog_path"]:
        bound_files["catalog_manifest_sha256"] = _hash_file(config["catalog_path"])
    receipt = {
        "schema": "virtualst.frozen_kaiko_extraction_receipt.v1",
        "status": "running", "started_at_utc": _utc(),
        "sections_requested": list(args.section),
        "model": {"name": MODEL_NAME, "release_tag": "0.0.1",
                  "source_repository_revision": config["resource"]["source_repository_revision"],
                  "weight_path": str(config["weight_path"].relative_to(config["root"])),
                  "weight_local_sha256": config["weight_sha256"],
                  "weight_publisher_sha256": config["resource"].get("publisher_sha256"),
                  "license_sha256": config["resource"]["license_sha256"],
                  "timm_version": config["resource"]["dependency_artifact"]["version"],
                  "pretraining_overlap": config["resource"].get("pretraining_overlap")},
        "preprocessing": PREPROCESSING,
        "source_bindings": bound_files,
        "runtime": {"device_requested": args.device, "batch_size": args.batch_size,
                    "torch_threads": args.torch_threads,
                    "wall_ceiling_seconds": args.max_wall_seconds,
                    "image_pixel_ceiling": args.max_image_pixels,
                    "selected_count_byte_ceiling": args.max_selected_count_bytes},
        "sections": [],
    }
    _atomic_json(config["receipt_path"], receipt)
    try:
        torch.set_num_threads(args.torch_threads)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _check_deadline(deadline)
        model_started = time.monotonic()
        model = model_loader(config["weight_path"], config["runtime_dir"], args.device)
        receipt["model_load_wall_seconds"] = time.monotonic() - model_started
        if not isinstance(model, torch.nn.Module):
            raise ValueError("model loader did not return a torch module")
        model.eval()
        model.requires_grad_(False)
        _check_deadline(deadline)
        for section in args.section:
            section_started = time.monotonic()
            data = section_loader(
                config["input_path"], section, repository_root=config["root"],
                catalog_manifest_path=config["catalog_path"],
                max_image_pixels=args.max_image_pixels,
                max_selected_count_bytes=args.max_selected_count_bytes,
            )
            data_load_seconds = time.monotonic() - section_started
            _check_deadline(deadline)
            if (data.section != section or data.repository_root.resolve() != config["root"] or
                    data.manifest_sha256 != bound_files["input_manifest_sha256"] or
                    data.catalog_manifest_sha256 != bound_files.get("catalog_manifest_sha256")):
                raise ValueError("adapter section, root or manifest binding differs from request")
            if data.counts.shape != (len(data.spots), len(data.gene_ids)):
                raise ValueError("adapter count shape differs from selected source IDs")
            if data.counts.nbytes > args.max_selected_count_bytes:
                raise ValueError("adapter count matrix exceeds registered byte ceiling")
            embeddings, timings = extract_section(data, model, device=args.device,
                                                   batch_size=args.batch_size, deadline=deadline)
            _check_deadline(deadline)
            provenance = {
                "schema": NPZ_SCHEMA,
                "source_patient_label": data.source_patient_label,
                "section": section,
                "input_manifest_sha256": data.manifest_sha256,
                "catalog_manifest_sha256": data.catalog_manifest_sha256,
                "source_files": [{"role": d["role"], "sha256": d["sha256"],
                                  "bytes": d["bytes"], "destination": d["destination"]}
                                 for d in data.source_files],
                "model_weight_local_sha256": config["weight_sha256"],
                "encoder_code_sha256": bound_files["encoder_code_sha256"],
                "adapter_code_sha256": bound_files["adapter_code_sha256"],
                "preprocessing": PREPROCESSING,
            }
            output_path = config["output_dir"] / f"{section}.npz"
            output_hash = _write_section_npz(output_path, data, embeddings, provenance)
            section_receipt = {
                "section": section, "patient_id": data.source_patient_label,
                "status": "complete", "spot_count": len(data.spots),
                "excluded_count_id_count": len(data.excluded_count_ids),
                "excluded_coordinate_id_count": len(data.excluded_coordinate_ids),
                "gene_count": len(data.gene_ids), "gene_id_sha256": _hash_gene_ids(data.gene_ids),
                "selected_count_bytes": data.counts.nbytes,
                "image_dimensions_wh": [data.image_width, data.image_height],
                "source_files": provenance["source_files"],
                "output": str(output_path.relative_to(config["root"])),
                "output_sha256": output_hash,
                "data_load_wall_seconds": data_load_seconds,
                "section_wall_seconds": time.monotonic() - section_started,
                **timings,
            }
            receipt["sections"].append(section_receipt)
            _atomic_json(config["receipt_path"], receipt)
        for label, path in (
            ("encoder_code_sha256", code_path), ("adapter_code_sha256", adapter_path),
            ("resource_manifest_sha256", config["resource_path"]),
            ("input_manifest_sha256", config["input_path"]),
        ):
            if _hash_file(path) != bound_files[label]:
                raise ValueError(f"source binding changed during extraction: {label}")
        if config["catalog_path"] and _hash_file(config["catalog_path"]) != bound_files["catalog_manifest_sha256"]:
            raise ValueError("catalog manifest changed during extraction")
        if _hash_file(config["weight_path"]) != config["weight_sha256"]:
            raise ValueError("model weight changed during extraction")
        if _hash_file(config["license_path"]) != config["resource"]["license_sha256"]:
            raise ValueError("model license changed during extraction")
        _check_deadline(deadline)
        receipt["status"] = "complete"
        return receipt
    except BaseException as exc:
        receipt["status"] = "failed"
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        receipt["finished_at_utc"] = _utc()
        receipt["wall_seconds"] = time.monotonic() - started
        receipt["process_cpu_seconds"] = time.process_time() - cpu_started
        if args.device == "cuda" and torch.cuda.is_available():
            receipt["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            receipt["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            receipt["cuda_device_name"] = torch.cuda.get_device_name()
        _atomic_json(config["receipt_path"], receipt)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--resource-manifest", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--catalog-manifest")
    parser.add_argument("--section", action="append", required=True,
                        help="Repeat only for sections explicitly listed in the resource manifest")
    parser.add_argument("--weight-file", required=True)
    parser.add_argument("--expected-weight-sha256", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-wall-seconds", type=int, default=600)
    parser.add_argument("--max-image-pixels", type=int, default=100_000_000)
    parser.add_argument("--max-selected-count-bytes", type=int, default=128 * 1024**2)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
