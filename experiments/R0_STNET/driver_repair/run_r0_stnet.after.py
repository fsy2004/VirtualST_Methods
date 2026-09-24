"""Bounded, provenance-checked driver for the descriptive ST-Net R0 study.

`--preflight` reads source headers, coordinates, and completed image embeddings;
it does not inspect count values or run a fit. `--run` first freezes the same
preflight plan in an exclusive receipt, then creates one-section count memmaps
and executes the preregistered readout and geometry. No network or encoder is
invoked here. Real execution requires a separately prepared cohort QC manifest.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_limits

from src import stnet_input
from src.frozen_kaiko_encoder import load_embeddings
from src.r0_geometry import SupportCost, _as_complete_error, evaluate_fold
from src.r0_readout import (SEED, SectionRecord, plan_folds, region_partition,
                            run_readout, section_record_from_sources)


CONFIG_SCHEMA = "virtualst.r0_run_config.v1"
QC_SCHEMA = "virtualst.r0_cohort_qc.v1"
RECEIPT_SCHEMA = "virtualst.r0_driver_receipt.v1"
MAX_DERIVED_BYTES = 1024**3
MAX_COUNT_CACHE_BYTES = 6 * 1024**3
MAX_SUMMARY_BYTES = 8 * 1024**2
COUNT_CACHE_OVERHEAD_PER_SECTION = 1024**2
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_ROLES = ("count_matrix", "histology_image", "spot_coordinates")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_ids(ids: Sequence[str]) -> str:
    return sha256(json.dumps(list(ids), separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _read_json(path: Path, *, max_bytes: int = 8 * 1024**2) -> tuple[dict, str]:
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"missing or oversized JSON: {path}")
    raw = path.read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return obj, sha256(raw).hexdigest()


def _cache_disk_bytes(path: Path) -> int:
    """Account for every cache file, including incomplete and reused entries."""
    if not path.exists():
        return 0
    if not path.is_dir() or path.is_symlink():
        raise ValueError("count cache root must be a real directory")
    total = 0
    for item in path.rglob("*"):
        if item.is_symlink():
            raise ValueError("count cache cannot contain symlinks")
        if item.is_file():
            total += item.stat().st_size
    return total


def _inside(root: Path, value: str, *, exists: bool = False) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError("paths must be explicit relative repository paths")
    path = (root / value).resolve(strict=exists)
    if not path.is_relative_to(root):
        raise ValueError("path escapes repository")
    return path


def _verify_declared(path: Path, expected: str, *, expected_bytes: int | None = None) -> str:
    if not isinstance(expected, str) or _DIGEST.fullmatch(expected) is None:
        raise ValueError(f"missing SHA-256 declaration for {path}")
    if not path.is_file() or (expected_bytes is not None and path.stat().st_size != expected_bytes):
        raise ValueError(f"missing file or byte-length mismatch: {path}")
    actual = _hash_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def _verify_once(path: Path, expected: str, cache: dict[Path, tuple[str, int]]) -> str:
    previous = cache.get(path)
    if previous is not None:
        if previous != (expected, path.stat().st_size):
            raise ValueError(f"shared provenance declaration changed: {path}")
        return expected
    digest = _verify_declared(path, expected)
    cache[path] = digest, path.stat().st_size
    return digest


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _exclusive_json(path: Path, obj: dict, *, max_bytes: int | None = None) -> int:
    raw = (json.dumps(_jsonable(obj), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if max_bytes is not None and len(raw) > max_bytes:
        raise OSError("R0 derived output would exceed 1 GiB ceiling")
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return len(raw)


def _replace_receipt(path: Path, obj: dict) -> None:
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        raise FileExistsError(f"stale receipt temporary file: {temporary}")
    _exclusive_json(temporary, obj)
    os.replace(temporary, path)


def _gene_header_and_ids(path: Path, *, max_count_rows: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(rows, None)
        if not header or len(header) < 9:
            raise ValueError("count matrix header has fewer than eight genes")
        genes = tuple(header[1:])
        if any(not gene for gene in genes) or len(set(genes)) != len(genes):
            raise ValueError("count matrix has empty or duplicate gene IDs")
        ids, seen = [], set()
        for line, row in enumerate(rows, 2):
            if len(ids) >= max_count_rows or len(row) != len(header):
                raise ValueError(f"count row ceiling or width failure at line {line}")
            source_id = row[0]
            if stnet_input._GRID_ID.fullmatch(source_id) is None or source_id in seen:
                raise ValueError(f"invalid or duplicate count source ID at line {line}")
            ids.append(source_id)
            seen.add(source_id)
    return genes, tuple(ids)


def _nominal_grid_mpp(spots: tuple) -> float:
    design = np.asarray([(1.0, spot.grid_row, spot.grid_col) for spot in spots])
    xy = np.asarray([(spot.x, spot.y) for spot in spots])
    coefficients, _, rank, _ = np.linalg.lstsq(design, xy, rcond=None)
    if rank != 3:
        raise ValueError("source grid cannot identify two affine axes")
    row_pitch = float(np.linalg.norm(coefficients[1]))
    col_pitch = float(np.linalg.norm(coefficients[2]))
    if row_pitch <= 0 or col_pitch <= 0:
        raise ValueError("source grid has zero pixel pitch")
    return 200.0 / math.sqrt(row_pitch * col_pitch)


def _source_catalog(root: Path, catalog_path: Path) -> tuple[dict, str, dict[str, dict[str, dict]]]:
    catalog, digest = stnet_input._read_manifest(catalog_path)
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("core_files"), list):
        raise ValueError("R0 requires the registered B11 source catalog")
    sections: dict[str, dict[str, dict]] = {}
    for item in catalog["core_files"]:
        if not isinstance(item, dict):
            raise ValueError("malformed B11 catalog descriptor")
        section, role = item.get("section"), item.get("role")
        if (not isinstance(section, str) or _SAFE_ID.fullmatch(section) is None or
                role not in _ROLES or role in sections.setdefault(section, {})):
            raise ValueError("duplicate or unsafe B11 section descriptor")
        sections[section][role] = item
    if len(sections) != catalog.get("sections"):
        raise ValueError("B11 section count differs from descriptors")
    for section, roles in sections.items():
        if set(roles) != set(_ROLES) or len({d.get("source_patient_label") for d in roles.values()}) != 1:
            raise ValueError(f"incomplete or conflicting B11 section {section}")
    return catalog, digest, sections


@dataclass(frozen=True)
class SectionPlan:
    section: str
    patient: str
    retained_spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    region_spot_counts: tuple[int, int, int, int]
    region_mask_area_px2: tuple[float, ...]
    estimated_mpp: float
    embedding_path: Path
    embedding_sha256: str
    receipt_path: Path
    receipt_sha256: str
    source_files: tuple[dict, ...]
    excluded_coordinate_ids: tuple[str, ...]
    excluded_count_ids: tuple[str, ...]
    coordinate_id_count: int
    count_id_count: int
    visual_review_artifacts: dict


@dataclass(frozen=True)
class PreparedRun:
    root: Path
    config: dict
    config_sha256: str
    catalog_path: Path
    catalog_sha256: str
    qc_path: Path
    qc_sha256: str
    protocol_sha256: str
    plans: tuple[SectionPlan, ...]
    excluded: tuple[dict, ...]
    common_gene_ids: tuple[str, ...]
    roles: tuple
    encoder_identity: dict
    output_dir: Path
    summary_path: Path
    count_cache_dir: Path
    count_cache_lower_payload_bytes: int
    count_cache_upper_bound_bytes: int
    count_cache_existing_bytes: int


def _qc_entry(root: Path, entry: dict, section: str, patient: str, source_spots: tuple,
              image_size: tuple[int, int]) -> tuple[tuple[str, ...], tuple[int, ...],
                                                    tuple[float, ...], float, dict]:
    if entry.get("patient") != patient or entry.get("review_status") != "pass_coarse_structural_plausibility":
        raise ValueError(f"eligible section lacks matching patient/coarse review: {section}")
    if not entry.get("reviewer") or not entry.get("reviewed_at_utc") or not entry.get("overlay_path"):
        raise ValueError(f"eligible section lacks independent visual QC ledger: {section}")
    crops = entry.get("review_crop_paths")
    if not isinstance(crops, list) or len(crops) != 5 or any(not isinstance(x, str) or not x for x in crops):
        raise ValueError(f"eligible section needs five review crop paths: {section}")
    visual_paths = [entry["overlay_path"], *crops]
    visual = []
    for name in visual_paths:
        path = _inside(root, name, exists=True)
        if not path.is_file():
            raise ValueError(f"visual review artifact is not a file: {name}")
        visual.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                       "sha256": _hash_file(path)})
    ids = entry.get("retained_spot_ids")
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError(f"invalid retained spot IDs: {section}")
    source_index = {spot.source_id: i for i, spot in enumerate(source_spots)}
    try:
        positions = [source_index[id_] for id_ in ids]
    except KeyError as exc:
        raise ValueError(f"retained spot absent from source coordinates: {section}") from exc
    if positions != sorted(positions):
        raise ValueError("retained IDs must preserve source coordinate order")
    width, height = image_size
    for position in positions:
        spot = source_spots[position]
        cx, cy = round(spot.x), round(spot.y)
        if cx - 112 < 0 or cy - 112 < 0 or cx + 112 > width or cy + 112 > height:
            raise ValueError(f"retained spot crosses unpadded 224-pixel image border: {section}")
    xy = np.asarray([(source_spots[i].x, source_spots[i].y) for i in positions])
    _, region_counts = region_partition(xy)
    areas = entry.get("region_mask_area_px2")
    if (not isinstance(areas, list) or len(areas) != 16 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in areas) or
            areas[0] != 0 or areas[15] <= 0):
        raise ValueError(f"invalid 16-mask capture areas: {section}")
    for small in range(16):
        for large in range(16):
            if small & large == small and areas[small] > areas[large] + 1e-8:
                raise ValueError(f"nonmonotone capture areas: {section}")
    mpp = entry.get("estimated_mpp")
    if type(mpp) not in (int, float) or not math.isfinite(mpp) or mpp <= 0:
        raise ValueError(f"missing nominal-pitch mpp estimate: {section}")
    estimated = _nominal_grid_mpp(source_spots)
    if not math.isclose(float(mpp), estimated, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"QC estimated mpp differs from 200-um nominal grid audit: {section}")
    declared_spots = entry.get("region_mask_spot_counts")
    if declared_spots is not None:
        expected = [sum(int(region_counts[j]) for j in range(4) if mask & (1 << j))
                    for mask in range(16)]
        if declared_spots != expected:
            raise ValueError(f"16-mask spot counts differ from retained XY regions: {section}")
    declared_um2 = entry.get("region_mask_nominal_area_um2")
    if declared_um2 is not None:
        if (not isinstance(declared_um2, list) or len(declared_um2) != 16 or
                any(type(x) not in (int, float) or not math.isfinite(x) or
                    not math.isclose(x, areas[i] * float(mpp)**2, rel_tol=1e-6, abs_tol=1e-5)
                    for i, x in enumerate(declared_um2))):
            raise ValueError(f"16-mask nominal area disagrees with pixel area and mpp: {section}")
    return (tuple(ids), tuple(int(n) for n in region_counts),
            tuple(float(a) for a in areas), float(mpp),
            {"reviewer": entry["reviewer"], "reviewed_at_utc": entry["reviewed_at_utc"],
             "files": visual})


def _encoder_binding(root: Path, artifact: dict, *, section: str, patient: str,
                     source: dict[str, dict], catalog_sha: str, ids: tuple[str, ...],
                     source_spots: tuple, gene_ids: tuple[str, ...], shared_identity: dict | None,
                     verified_files: dict[Path, tuple[str, int]]
                     ) -> tuple[Path, str, Path, str, dict]:
    if artifact.get("section") != section:
        raise ValueError("encoder artifact section differs from QC")
    receipt_path = _inside(root, artifact.get("encoder_receipt_path"), exists=True)
    receipt_sha = _verify_once(receipt_path, artifact.get("encoder_receipt_sha256"), verified_files)
    receipt, _ = _read_json(receipt_path)
    if receipt.get("schema") != "virtualst.frozen_kaiko_extraction_receipt.v1" or receipt.get("status") != "complete":
        raise ValueError("encoder receipt is incomplete")
    sections = [x for x in receipt.get("sections", []) if isinstance(x, dict) and x.get("section") == section]
    if len(sections) != 1 or sections[0].get("status") != "complete" or sections[0].get("patient_id") != patient:
        raise ValueError("encoder receipt section is incomplete or duplicated")
    section_receipt = sections[0]
    bound = receipt.get("source_bindings")
    model = receipt.get("model")
    if not isinstance(bound, dict) or not isinstance(model, dict):
        raise ValueError("encoder receipt missing model/source bindings")
    identity = {"model_weight_local_sha256": model.get("weight_local_sha256"),
                "encoder_code_sha256": bound.get("encoder_code_sha256"),
                "adapter_code_sha256": bound.get("adapter_code_sha256"),
                "preprocessing": receipt.get("preprocessing"),
                "model_release_tag": model.get("release_tag")}
    if (shared_identity is not None and identity != shared_identity):
        raise ValueError("encoder checkpoint, code, or preprocessing differs across sections")
    if (bound.get("input_manifest_sha256") != catalog_sha or
            bound.get("catalog_manifest_sha256") != catalog_sha or
            section_receipt.get("spot_count") != len(ids) or
            section_receipt.get("gene_count") != len(gene_ids) or
            section_receipt.get("gene_id_sha256") != _hash_ids(gene_ids)):
        raise ValueError("encoder receipt differs from catalog/retained IDs/gene header")
    expected_source = [{key: source[role][key] for key in ("role", "sha256", "bytes", "destination")}
                       for role in _ROLES]
    if section_receipt.get("source_files") != expected_source:
        raise ValueError("encoder receipt source descriptors differ from catalog")
    resource_path = _inside(root, artifact.get("resource_manifest_path"), exists=True)
    _verify_once(resource_path, bound.get("resource_manifest_sha256"), verified_files)
    if artifact.get("resource_manifest_sha256") != bound.get("resource_manifest_sha256"):
        raise ValueError("resource declaration differs from encoder receipt")
    weight_path = _inside(root, model.get("weight_path"), exists=True)
    _verify_once(weight_path, model.get("weight_local_sha256"), verified_files)
    license_path = weight_path.parent / "LICENSE.original.txt"
    _verify_once(license_path, model.get("license_sha256"), verified_files)
    _verify_once(root / "src" / "frozen_kaiko_encoder.py", bound.get("encoder_code_sha256"), verified_files)
    _verify_once(root / "src" / "stnet_input.py", bound.get("adapter_code_sha256"), verified_files)
    npz_path = _inside(root, artifact.get("embedding_path"), exists=True)
    npz_sha = artifact.get("embedding_sha256")
    if (npz_path != _inside(root, section_receipt.get("output"), exists=True) or
            npz_sha != section_receipt.get("output_sha256")):
        raise ValueError("embedding file differs from complete receipt")
    payload = load_embeddings(npz_path, expected_sha256=npz_sha, expected_spot_ids=ids)
    provenance = payload["provenance"]
    if (str(payload["section_id"]) != section or str(payload["patient_id"]) != patient or
            provenance.get("input_manifest_sha256") != catalog_sha or
            provenance.get("catalog_manifest_sha256") != catalog_sha or
            provenance.get("source_files") != expected_source or
            any(provenance.get(key) != identity[key] for key in
                ("model_weight_local_sha256", "encoder_code_sha256", "adapter_code_sha256", "preprocessing"))):
        raise ValueError("embedding NPZ provenance differs from complete receipt")
    lookup = {spot.source_id: spot for spot in source_spots}
    xy = np.asarray([(lookup[id_].x, lookup[id_].y) for id_ in ids], dtype=np.float64)
    grid = np.asarray([(lookup[id_].grid_row, lookup[id_].grid_col) for id_ in ids], dtype=np.int64)
    if not np.array_equal(payload["xy"], xy) or not np.array_equal(payload["grid_row_col"], grid):
        raise ValueError("embedding XY/grid differ from verified source coordinates")
    return npz_path, npz_sha, receipt_path, receipt_sha, identity


def prepare_run(config_path: str | Path, *, repository_root: str | Path) -> PreparedRun:
    """Read-only structural preflight; no source count value is parsed."""
    root = Path(repository_root).resolve(strict=True)
    config_path = Path(config_path).resolve(strict=True)
    if not config_path.is_relative_to(root):
        raise ValueError("run config must be inside repository")
    config, config_sha = _read_json(config_path)
    if config.get("schema") != CONFIG_SCHEMA or config.get("seed") != SEED:
        raise ValueError("unsupported R0 config or nonfrozen seed")
    if config.get("max_readout_cpu_seconds") != 1800 or config.get("max_derived_output_bytes") != MAX_DERIVED_BYTES:
        raise ValueError("R0 requires registered 1800 CPU seconds and 1 GiB derived output ceiling")
    cache_limit = config.get("max_count_cache_bytes")
    if type(cache_limit) is not int or not 0 < cache_limit <= MAX_COUNT_CACHE_BYTES:
        raise ValueError("R0 count cache needs an explicit ceiling at or below 6 GiB")
    if type(config.get("min_available_memory_bytes")) is not int or config["min_available_memory_bytes"] < 0:
        raise ValueError("explicit memory floor required")
    if type(config.get("max_rss_bytes")) is not int or config["max_rss_bytes"] <= 0:
        raise ValueError("explicit RSS ceiling required")
    catalog_path = _inside(root, config.get("catalog_manifest_path"), exists=True)
    catalog, catalog_sha, sections = _source_catalog(root, catalog_path)
    if catalog_sha != config.get("catalog_manifest_sha256"):
        raise ValueError("B11 catalog hash differs from run config")
    protocol_path = root / "protocols" / "R0_STNET_DESCRIPTIVE.md"
    protocol_sha = _verify_declared(protocol_path, config.get("protocol_sha256"))
    qc_path = _inside(root, config.get("cohort_qc_path"), exists=True)
    qc_sha = _verify_declared(qc_path, config.get("cohort_qc_sha256"))
    qc, _ = _read_json(qc_path)
    entries = qc.get("sections")
    if qc.get("schema") != QC_SCHEMA or not isinstance(entries, list) or len(entries) != len(sections):
        raise ValueError("QC manifest must enumerate every B11 section")
    by_section = {item.get("section"): item for item in entries if isinstance(item, dict)}
    if len(by_section) != len(sections) or set(by_section) != set(sections):
        raise ValueError("QC section ledger duplicates or omits a B11 section")
    artifacts = config.get("encoder_artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("encoder_artifacts must be a per-section list")
    artifact_by_section = {item.get("section"): item for item in artifacts if isinstance(item, dict)}
    if len(artifact_by_section) != len(artifacts):
        raise ValueError("duplicate or malformed encoder artifact section")
    eligible = {s for s, item in by_section.items()
                if item.get("review_status") == "pass_coarse_structural_plausibility"}
    if set(artifact_by_section) != eligible:
        raise ValueError("encoder artifacts must cover exactly the QC-pass sections")
    output_dir = _inside(root, config.get("output_dir"))
    summary_path = _inside(root, config.get("summary_path"))
    cache_dir = _inside(root, config.get("count_cache_dir"))
    if (not output_dir.relative_to(root).as_posix().startswith("data/derived/R0_STNET/") or
            not cache_dir.relative_to(root).as_posix().startswith("data/derived/R0_counts") or
            not summary_path.relative_to(root).as_posix().startswith("experiments/R0_STNET/")):
        raise ValueError("R0 output paths must use declared derived/summary locations")
    if output_dir.exists() or summary_path.exists():
        raise FileExistsError("R0 output already exists; preserve the earlier attempt")
    plans: list[SectionPlan] = []
    excluded: list[dict] = []
    shared: dict | None = None
    visual_seen: set[str] = set()
    verified_files: dict[Path, tuple[str, int]] = {}
    for section in sorted(sections):
        source = sections[section]
        patient = source["count_matrix"]["source_patient_label"]
        item = by_section[section]
        if item.get("review_status") != "pass_coarse_structural_plausibility":
            if (item.get("patient") != patient or not item.get("reason") or
                    item.get("review_status") in (None, "not_reviewed", "pending",
                                                  "eligible_pending_visual_review") or
                    not item.get("reviewer") or not item.get("reviewed_at_utc")):
                raise ValueError("excluded QC section needs patient, status and reason")
            excluded.append({"section": section, "patient": patient,
                             "review_status": item["review_status"], "reason": item["reason"]})
            continue
        paths = {role: stnet_input._verified_path(source[role], root) for role in _ROLES}
        image_size = stnet_input._read_image_header(paths["histology_image"],
                                                    config.get("max_image_pixels", 100_000_000))
        coordinate_spots = stnet_input._read_coordinates(paths["spot_coordinates"], *image_size,
                                                         config.get("max_coordinate_rows", 10_000))
        genes, count_ids = _gene_header_and_ids(paths["count_matrix"],
                                               max_count_rows=config.get("max_count_rows", 10_000))
        count_set = set(count_ids)
        coordinate_set = {spot.source_id for spot in coordinate_spots}
        spots = tuple(spot for spot in coordinate_spots if spot.source_id in count_set)
        if any(not (0 <= spot.x < image_size[0] and 0 <= spot.y < image_size[1])
               for spot in spots):
            raise ValueError(f"joined coordinate outside raw image bounds: {section}")
        excluded_coordinates = tuple(spot.source_id for spot in coordinate_spots
                                     if spot.source_id not in count_set)
        excluded_counts = tuple(source_id for source_id in count_ids if source_id not in coordinate_set)
        if not spots or item.get("excluded_coordinate_ids") != list(excluded_coordinates) or \
                item.get("excluded_count_ids") != list(excluded_counts):
            raise ValueError(f"QC exact inner-join exclusion ledger differs from source IDs: {section}")
        ids, counts, areas, mpp, visual = _qc_entry(root, item, section, patient, spots, image_size)
        visual_paths = {file["path"] for file in visual["files"]}
        if len(visual_paths) != 6 or visual_paths & visual_seen:
            raise ValueError("visual review files must be distinct within and across sections")
        visual_seen.update(visual_paths)
        ep, es, rp, rs, identity = _encoder_binding(root, artifact_by_section[section],
            section=section, patient=patient, source=source, catalog_sha=catalog_sha,
            ids=ids, source_spots=spots, gene_ids=genes, shared_identity=shared,
            verified_files=verified_files)
        if shared is None:
            shared = identity
        plans.append(SectionPlan(section, patient, ids, genes, counts, areas, mpp,
                                 ep, es, rp, rs, tuple(source[role] for role in _ROLES),
                                 excluded_coordinates, excluded_counts,
                                 len(coordinate_spots), len(count_ids), visual))
    if not plans:
        raise ValueError("no structurally eligible sections")
    shared_genes = set(plans[0].gene_ids)
    for plan in plans[1:]:
        shared_genes.intersection_update(plan.gene_ids)
    if len(shared_genes) < 8:
        raise ValueError("fewer than eight exact common source gene headers")
    patient_ids = tuple(sorted({plan.patient for plan in plans}))
    roles = plan_folds(patient_ids)
    cache_existing = _cache_disk_bytes(cache_dir)
    lower_payload = sum(len(plan.retained_spot_ids) * len(plan.gene_ids) * 4 for plan in plans)
    upper_total = cache_existing
    for plan in plans:
        folder = cache_dir / plan.section
        if folder.exists():
            if (not folder.is_dir() or not (folder / "counts.npy").is_file() or
                    not (folder / "counts.json").is_file()):
                raise FileExistsError(f"partial count cache requires explicit recovery: {plan.section}")
        else:
            upper_total += (len(plan.retained_spot_ids) * len(plan.gene_ids) * 8 +
                            COUNT_CACHE_OVERHEAD_PER_SECTION)
    if upper_total > cache_limit:
        raise OSError("conservative R0 count-cache upper estimate exceeds registered ceiling")
    return PreparedRun(root, config, config_sha, catalog_path, catalog_sha, qc_path, qc_sha,
                       protocol_sha, tuple(plans), tuple(excluded), tuple(sorted(shared_genes)),
                       roles, shared or {}, output_dir, summary_path, cache_dir,
                       lower_payload, upper_total, cache_existing)


def frozen_plan(prepared: PreparedRun) -> dict:
    """Reviewable, hashable decisions written before any count-value fitting."""
    return {
        "schema": "virtualst.r0_pre_fit_freeze.v1", "seed": SEED,
        "config_sha256": prepared.config_sha256,
        "catalog_manifest_sha256": prepared.catalog_sha256,
        "cohort_qc_sha256": prepared.qc_sha256,
        "protocol_sha256": prepared.protocol_sha256,
        "eligible_sections": [{"section": p.section, "patient": p.patient,
            "retained_spot_ids": p.retained_spot_ids, "retained_spot_id_sha256": _hash_ids(p.retained_spot_ids),
            "gene_header_sha256": _hash_ids(p.gene_ids), "gene_header_count": len(p.gene_ids),
            "excluded_coordinate_ids": p.excluded_coordinate_ids,
            "excluded_count_ids": p.excluded_count_ids,
            "coordinate_id_count": p.coordinate_id_count,
            "count_id_count": p.count_id_count,
            "coordinate_count_intersection_count": p.coordinate_id_count - len(p.excluded_coordinate_ids),
            "coordinate_missing_count_fraction": len(p.excluded_coordinate_ids) / p.coordinate_id_count,
            "count_missing_coordinate_fraction": len(p.excluded_count_ids) / p.count_id_count,
            "embedding_sha256": p.embedding_sha256, "encoder_receipt_sha256": p.receipt_sha256,
            "region_spot_counts": p.region_spot_counts,
            "visual_review_artifacts": p.visual_review_artifacts} for p in prepared.plans],
        "excluded_sections": prepared.excluded,
        "common_gene_ids": prepared.common_gene_ids,
        "common_gene_header_sha256": _hash_ids(prepared.common_gene_ids),
        "patient_roles": prepared.roles,
        "encoder_identity": prepared.encoder_identity,
        "count_cache_resource": {"max_bytes": prepared.config["max_count_cache_bytes"],
            "uint32_lower_payload_estimate_bytes": prepared.count_cache_lower_payload_bytes,
            "int64_upper_with_existing_and_per_section_overhead_bytes":
                prepared.count_cache_upper_bound_bytes,
            "existing_cache_bytes_at_preflight": prepared.count_cache_existing_bytes,
            "per_new_section_overhead_reserve_bytes": COUNT_CACHE_OVERHEAD_PER_SECTION},
        "frozen_rules": {"panel_genes_per_fold": 8, "prevalence_fraction": 0.1,
            "variance_rank_decimals": 12, "penalties": [0.1, 1.0, 10.0],
            "threshold_tau": 0.5, "eta": 1.0 / 3.0,
            "fixed_q": [0.0, 1.0, 4.0, 9.0], "cost_fractions": [0.5, 1.0],
            "region_min_spots": 8, "blas_threads": 4,
            "label_denominator": "all_assayed_source_gene_IDs_per_section",
            "missing_region_truth": "unavailable_if_any_retained_spot_has_zero_library"},
    }


def _memory_snapshot() -> dict:
    try:
        import psutil
    except ImportError:
        return {"psutil_available": False, "rss_bytes": None, "available_bytes": None}
    return {"psutil_available": True,
            "rss_bytes": psutil.Process().memory_info().rss,
            "available_bytes": psutil.virtual_memory().available}


def _check_memory(config: dict) -> dict:
    snapshot = _memory_snapshot()
    if snapshot["psutil_available"]:
        if snapshot["available_bytes"] < config["min_available_memory_bytes"]:
            raise MemoryError("available memory below registered R0 floor")
        if snapshot["rss_bytes"] > config["max_rss_bytes"]:
            raise MemoryError("R0 process RSS exceeds registered ceiling")
    return snapshot


def _cache_counts(prepared: PreparedRun, plan: SectionPlan, section: stnet_input.SectionData) -> np.ndarray:
    """Create/reuse an immutable source-bound .npy count memmap for one section."""
    folder = prepared.count_cache_dir / plan.section
    path, meta_path = folder / "counts.npy", folder / "counts.json"
    limit = prepared.config["max_count_cache_bytes"]
    current_bytes = _cache_disk_bytes(prepared.count_cache_dir)
    if current_bytes > limit:
        raise OSError("existing or partial count cache exceeds registered ceiling")
    source_ids = tuple(spot.source_id for spot in section.spots)
    lookup = {id_: i for i, id_ in enumerate(source_ids)}
    positions = [lookup[id_] for id_ in plan.retained_spot_ids]
    max_count = int(np.max(section.counts))
    dtype = np.dtype("uint32" if max_count <= np.iinfo(np.uint32).max else "int64")
    identity = {"schema": "virtualst.r0_count_cache.v1", "section": plan.section,
                "patient": plan.patient, "catalog_manifest_sha256": prepared.catalog_sha256,
                "raw_source_files": [{k: d[k] for k in ("role", "destination", "bytes", "sha256")}
                                     for d in plan.source_files],
                "retained_spot_ids": plan.retained_spot_ids,
                "retained_spot_id_sha256": _hash_ids(plan.retained_spot_ids),
                "gene_ids": plan.gene_ids, "gene_header_sha256": _hash_ids(plan.gene_ids),
                "shape": [len(positions), len(plan.gene_ids)], "dtype": dtype.str}
    if folder.exists():
        if not path.is_file() or not meta_path.is_file():
            raise FileExistsError("partial count cache exists; never overwrite it")
        meta, _ = _read_json(meta_path, max_bytes=4 * 1024**2)
        if any(meta.get(k) != _jsonable(v) for k, v in identity.items()):
            raise ValueError("count cache identity differs from source/QC")
        _verify_declared(path, meta.get("npy_sha256"), expected_bytes=meta.get("npy_bytes"))
        cache = np.load(path, mmap_mode="r", allow_pickle=False)
        if cache.shape != tuple(identity["shape"]) or cache.dtype.str != dtype.str:
            raise ValueError("count cache matrix shape/dtype differs from sidecar")
        return cache
    projected = len(positions) * len(plan.gene_ids) * dtype.itemsize + COUNT_CACHE_OVERHEAD_PER_SECTION
    if current_bytes + projected > limit:
        raise OSError("new count cache would exceed registered ceiling before allocation")
    folder.mkdir(parents=True, exist_ok=False)
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(identity["shape"]))
    for start in range(0, len(plan.gene_ids), 1024):
        stop = min(start + 1024, len(plan.gene_ids))
        cache[:, start:stop] = section.counts[positions, start:stop]
    cache.flush()
    del cache
    meta = {**identity, "npy_bytes": path.stat().st_size, "npy_sha256": _hash_file(path)}
    _exclusive_json(meta_path, meta)
    if _cache_disk_bytes(prepared.count_cache_dir) > limit:
        raise OSError("count cache exceeded registered ceiling after creation")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _cost_table(plan: SectionPlan) -> dict[int, SupportCost]:
    return {mask: SupportCost(sum(plan.region_spot_counts[j] for j in range(4) if mask & (1 << j)),
                              plan.region_mask_area_px2[mask],
                              plan.region_mask_area_px2[mask] * plan.estimated_mpp**2)
            for mask in range(16)}


def _endpoint_summary(readout, records: Sequence[SectionRecord]) -> dict:
    """Patient-balanced descriptive errors and RNA-free local H&E distance strata."""
    record_by_section = {r.section_id: r for r in records}
    result = {}
    for fold in readout.folds:
        local_dim = next(iter(record_by_section.values())).embeddings.shape[1]
        feature_mean = fold.feature_mean_meanfit[:local_dim]
        feature_sd = fold.feature_sd_meanfit[:local_dim]
        distances = {}
        for output in fold.outputs:
            if output.arm != "local_plus_section_mean":
                continue
            record = record_by_section[output.section_id]
            scaled = (record.embeddings - feature_mean) / feature_sd
            means = np.vstack([scaled[output.region_index == j].mean(axis=0) for j in range(4)])
            distances[output.section_id] = np.linalg.norm(means[1:] - means[0], axis=1)
        fit_sections = [o for o in fold.outputs if o.arm == "local_plus_section_mean" and o.role == "mean_fit"]
        fit_patients = set(fold.roles.mean_fit)
        weights, values = [], []
        for output in fit_sections:
            sections_per_patient = sum(o.patient_id == output.patient_id for o in fit_sections)
            for distance in distances[output.section_id]:
                values.append(float(distance))
                weights.append(1.0 / (len(fit_patients) * sections_per_patient * 3))
        ordering = sorted(range(len(values)), key=lambda i: (values[i], i))
        cumulative = 0.0
        median = None
        for i in ordering:
            cumulative += weights[i]
            if cumulative >= 0.5 - 1e-15:
                median = values[i]
                break
        patient_data = {}
        for patient in fold.roles.evaluation:
            patient_outputs = [o for o in fold.outputs if o.patient_id == patient and
                               o.role == "evaluation" and o.arm == "local_plus_section_mean"]
            section_data = []
            for output in patient_outputs:
                observed, predicted = output.observed_contrast, output.predicted_contrast
                control = next(o for o in fold.outputs if o.section_id == output.section_id and
                               o.role == "evaluation" and o.arm == "mean_control")
                local = next(o for o in fold.outputs if o.section_id == output.section_id and
                             o.role == "evaluation" and o.arm == "local_only")
                finite = np.isfinite(observed)
                valid_claim = (output.claim_direction != 0) & finite
                missed = (output.claim_direction == 0) & finite & (np.abs(observed) > 0.5)
                gene_mae = [float(np.mean(np.abs(observed[:, g] - predicted[:, g])[finite[:, g]]))
                            for g in range(len(output.gene_ids)) if finite[:, g].any()]
                control_gene_mae = [float(np.mean(np.abs(observed[:, g] -
                                    control.predicted_contrast[:, g])[finite[:, g]]))
                                    for g in range(len(output.gene_ids)) if finite[:, g].any()]
                local_gene_mae = [float(np.mean(np.abs(observed[:, g] -
                                  local.predicted_contrast[:, g])[finite[:, g]]))
                                  for g in range(len(output.gene_ids)) if finite[:, g].any()]
                gene_error = [float(np.mean(output.claim_failure[:, g][valid_claim[:, g]]))
                              for g in range(len(output.gene_ids)) if valid_claim[:, g].any()]
                gene_missed = [float(missed[:, g].sum() / finite[:, g].sum())
                               for g in range(len(output.gene_ids)) if finite[:, g].any()]
                high = (distances[output.section_id] > median)[:, None]
                strata = {}
                for name, mask in (("high", high), ("low", ~high)):
                    selected = np.broadcast_to(mask, valid_claim.shape) & valid_claim
                    per_gene = [float(np.mean(output.claim_failure[:, g][selected[:, g]]))
                                for g in range(len(output.gene_ids)) if selected[:, g].any()]
                    strata[name] = float(np.mean(per_gene)) if per_gene else None
                cluster = sum(int(np.sum(output.claim_failure[:, g][valid_claim[:, g]]) >= 2)
                              for g in range(len(output.gene_ids)))
                contrast_error = observed - predicted
                crossproducts = np.full((3, 3), np.nan)
                for j in range(3):
                    for k in range(3):
                        both = finite[j] & finite[k]
                        if both.any():
                            crossproducts[j, k] = float(np.mean(contrast_error[j, both] *
                                                             contrast_error[k, both]))
                section_data.append({"section": output.section_id,
                    "contrast_mae": float(np.mean(gene_mae)) if gene_mae else None,
                    "mean_control_contrast_mae": float(np.mean(control_gene_mae)) if control_gene_mae else None,
                    "local_only_contrast_mae": float(np.mean(local_gene_mae)) if local_gene_mae else None,
                    "threshold_error_fraction": float(np.mean(gene_error)) if gene_error else None,
                    "missed_true_fraction": float(np.mean(gene_missed)) if gene_missed else None,
                    "shared_reference_two_plus_wrong_claim_gene_count": cluster,
                    "contrast_error_crossproduct_by_query": crossproducts,
                    "valid_observed_contrast_count": int(finite.sum()),
                    "unknown_observed_contrast_count": int((~finite).sum()),
                    "valid_claim_count": int(valid_claim.sum()),
                    "unclaimed_true_count": int(missed.sum()), "he_distance_strata": strata})
            def section_mean(key):
                vals = [x[key] for x in section_data if x[key] is not None]
                return float(np.mean(vals)) if vals else None
            patient_data[patient] = {"sections": section_data,
                "contrast_mae_equal_section": section_mean("contrast_mae"),
                "mean_control_contrast_mae_equal_section": section_mean("mean_control_contrast_mae"),
                "local_only_contrast_mae_equal_section": section_mean("local_only_contrast_mae"),
                "threshold_error_fraction_equal_section_gene": section_mean("threshold_error_fraction"),
                "missed_true_fraction_equal_section_gene": section_mean("missed_true_fraction"),
                "he_high_threshold_error_fraction_equal_section":
                    float(np.mean([x["he_distance_strata"]["high"] for x in section_data
                                   if x["he_distance_strata"]["high"] is not None]))
                    if any(x["he_distance_strata"]["high"] is not None for x in section_data) else None,
                "he_low_threshold_error_fraction_equal_section":
                    float(np.mean([x["he_distance_strata"]["low"] for x in section_data
                                   if x["he_distance_strata"]["low"] is not None]))
                    if any(x["he_distance_strata"]["low"] is not None for x in section_data) else None}
            hi = patient_data[patient]["he_high_threshold_error_fraction_equal_section"]
            lo = patient_data[patient]["he_low_threshold_error_fraction_equal_section"]
            patient_data[patient]["he_high_minus_low_threshold_error"] = hi - lo if hi is not None and lo is not None else None
            main = patient_data[patient]["contrast_mae_equal_section"]
            baseline = patient_data[patient]["mean_control_contrast_mae_equal_section"]
            patient_data[patient]["contrast_mae_improvement_vs_mean_control"] = (
                baseline - main if main is not None and baseline is not None else None)
        paired = [item["he_high_minus_low_threshold_error"] for item in patient_data.values()
                  if item["he_high_minus_low_threshold_error"] is not None]
        result[str(fold.roles.fold)] = {"he_distance_lower_weighted_median": median,
            "fold_mean_within_patient_he_high_minus_low_threshold_error":
                float(np.mean(paired)) if paired else None,
            "patients_with_both_he_distance_strata": len(paired),
            "evaluation_patients": patient_data}
    patients = {patient: data for fold in result.values()
                for patient, data in fold["evaluation_patients"].items()}
    if len(patients) != len({patient for fold in readout.folds
                             for patient in fold.roles.evaluation}):
        raise ValueError("endpoint summary does not cover every evaluation patient exactly once")
    def median_iqr(key: str) -> dict:
        values = [item[key] for item in patients.values() if item[key] is not None]
        return {"n_patients": len(values),
                "median": float(np.median(values)) if values else None,
                "q1": float(np.percentile(values, 25)) if values else None,
                "q3": float(np.percentile(values, 75)) if values else None}
    result["patient_balanced_descriptive_distribution"] = {
        "main_contrast_mae": median_iqr("contrast_mae_equal_section"),
        "mean_control_contrast_mae": median_iqr("mean_control_contrast_mae_equal_section"),
        "main_improvement_vs_mean_control": median_iqr("contrast_mae_improvement_vs_mean_control"),
        "he_high_minus_low_threshold_error": median_iqr("he_high_minus_low_threshold_error")}
    return result


def _inversion_signature(inversion) -> tuple:
    return (inversion.section_id, inversion.gene_id,
            tuple(inversion.bad_targets), tuple(inversion.correct_targets))


def _missing_complete_residual_patients(fold, arm: str) -> tuple[dict, ...]:
    """Identify only the protocol's complete-region availability failure.

    Structural mismatches and infinities remain hard errors. This mirrors the
    geometry input contract before checking missing finite regional errors.
    """
    genes = tuple(fold.selected_gene_ids)
    patients = tuple(fold.roles.residual)
    residual = [o for o in fold.outputs if o.role == "residual" and o.arm == arm]
    if (not genes or len(set(genes)) != len(genes) or not patients or
            len(set(patients)) != len(patients) or not residual or
            set(o.patient_id for o in residual) != set(patients) or
            len({(o.patient_id, o.section_id) for o in residual}) != len(residual) or
            any(o.fold != fold.roles.fold or tuple(o.gene_ids) != genes for o in residual)):
        raise ValueError("residual geometry input has a structural role/fold/gene mismatch")
    missing = []
    for patient in patients:
        own = [o for o in residual if o.patient_id == patient]
        complete_sections = [o.section_id for o in own
                             if _as_complete_error(o, len(genes)) is not None]
        if not complete_sections:
            missing.append({"patient_id": patient, "section_ids": [o.section_id for o in own],
                            "complete_section_count": 0})
    return tuple(missing)


def _geometry_summary(geometry_results: Mapping[str, Any], evaluation_patients: Sequence[str],
                      *, unavailable: Mapping[str, dict] | None = None) -> dict:
    """Extract patient-level evidence from geometry outputs without recomputing J/T."""
    expected = {"local_plus_section_mean__raw", "local_plus_section_mean__bias_only",
                "local_plus_section_mean_smoothed__raw"}
    unavailable = {} if unavailable is None else dict(unavailable)
    if set(geometry_results) & set(unavailable) or set(geometry_results) | set(unavailable) != expected:
        raise ValueError("geometry summary needs the three preregistered variants")
    summary = {}
    paired_by_variant = {key: {patient: 0 for patient in evaluation_patients}
                         for key in unavailable}
    for key, reason in unavailable.items():
        summary[key] = {"status": "unavailable_missing_complete_residual", **reason,
                        "same_pair_inversion_under_both_regional_shapes_by_patient":
                            paired_by_variant[key]}
    target_shapes = ("propagated_diagonal_regional", "propagated_half_shrinkage")
    for variant_key, result in geometry_results.items():
        inversion = {}
        by_shape_patient: dict[str, dict[str, set[tuple]]] = {}
        for audit in result.inversion_audits:
            if audit.cost_fraction != 1.0:
                continue
            shape = audit.shape_name
            patient = audit.patient_id
            by_shape_patient.setdefault(shape, {}).setdefault(patient, set()).update(
                _inversion_signature(item) for item in audit.inversions)
            inversion.setdefault(shape, {}).setdefault(patient,
                {"feasible_matched_pair_count": 0, "inversion_count": 0})
            inversion[shape][patient]["feasible_matched_pair_count"] += audit.feasible_matched_pair_count
            inversion[shape][patient]["inversion_count"] += audit.inversion_count
        paired = {}
        for patient in evaluation_patients:
            common = by_shape_patient.get(target_shapes[0], {}).get(patient, set()) & \
                     by_shape_patient.get(target_shapes[1], {}).get(patient, set())
            paired[patient] = len(common)
        paired_by_variant[variant_key] = paired
        summary[variant_key] = {"inversions_at_full_support_by_shape_patient": inversion,
            "status": "available",
            "same_pair_inversion_under_both_regional_shapes_by_patient": paired,
            "patient_t_by_shape": _jsonable(result.patient_t),
            "selection_count": len(result.selections),
            "unknown_claim_count_across_fixed_q_cap_enumerations":
                sum(s.unknown_claim_count for s in result.selections)}
    qualifying = [patient for patient in evaluation_patients
                  if all(paired_by_variant[key][patient] > 0 for key in paired_by_variant)]
    summary["patients_with_shared_pair_in_all_three_variants"] = qualifying
    return summary


def _decision_gate_summary(endpoint: dict, fold_geometry_summaries: Mapping[str, dict]) -> dict:
    """Apply the fixed descriptive entry conjunction to patient/fold summaries."""
    patients = [data for key, fold in endpoint.items() if key.isdigit()
                for data in fold["evaluation_patients"].values()]
    improvements = [data["contrast_mae_improvement_vs_mean_control"] for data in patients
                    if data["contrast_mae_improvement_vs_mean_control"] is not None]
    patient_mean = float(np.mean(improvements)) if improvements else None
    qualifying = {fold: tuple(item["patients_with_shared_pair_in_all_three_variants"])
                  for fold, item in fold_geometry_summaries.items()}
    qualified_patients = {patient for ids in qualifying.values() for patient in ids}
    qualified_folds = sum(bool(ids) for ids in qualifying.values())
    he_positive = [key for key, fold in endpoint.items() if key.isdigit() and
                   fold["fold_mean_within_patient_he_high_minus_low_threshold_error"] is not None and
                   fold["fold_mean_within_patient_he_high_minus_low_threshold_error"] > 0]
    criteria = {"patient_mean_main_mae_lower_than_mean_control":
                    patient_mean is not None and patient_mean > 0,
                "six_patients_across_three_folds_have_shared_pair_in_all_variants":
                    len(qualified_patients) >= 6 and qualified_folds >= 3,
                "positive_within_patient_he_high_minus_low_error_in_three_folds":
                    len(he_positive) >= 3}
    return {"descriptive_entry_gate_met": all(criteria.values()), "criteria": criteria,
            "patient_mean_mae_improvement": patient_mean,
            "patient_improvement_available_count": len(improvements),
            "patient_improvement_unavailable_count": len(patients) - len(improvements),
            "qualifying_patient_count": len(qualified_patients),
            "qualifying_patient_ids_by_fold": qualifying,
            "qualifying_fold_count": qualified_folds,
            "he_positive_fold_ids": he_positive,
            "he_evaluable_fold_count": sum(key.isdigit() and
                fold["fold_mean_within_patient_he_high_minus_low_threshold_error"] is not None
                for key, fold in endpoint.items()),
            "interpretation": "fixed descriptive development gate, not significance, calibration, or efficacy"}


def execute_run(prepared: PreparedRun) -> dict:
    """Run once into exclusive destinations, leaving a failed receipt on errors."""
    if prepared.output_dir.exists() or prepared.summary_path.exists():
        raise FileExistsError("R0 output already exists")
    memory = _check_memory(prepared.config)
    prepared.output_dir.parent.mkdir(parents=True, exist_ok=True)
    prepared.output_dir.mkdir(exist_ok=False)
    freeze = frozen_plan(prepared)
    freeze_path = prepared.output_dir / "frozen_pre_fit.json"
    _exclusive_json(freeze_path, freeze)
    freeze_sha = _hash_file(freeze_path)
    receipt_path = prepared.output_dir / "receipt.json"
    receipt = {"schema": RECEIPT_SCHEMA, "status": "running", "started_at_utc": _utc(),
               "pre_fit_freeze_sha256": freeze_sha, "memory_at_start": memory,
               "sections_cached": [], "derived_output_bytes": 0,
               "count_cache_max_bytes": prepared.config["max_count_cache_bytes"],
               "count_cache_bytes": _cache_disk_bytes(prepared.count_cache_dir),
               "interpretation": "descriptive adaptive development; no coverage/efficacy claim"}
    _exclusive_json(receipt_path, receipt)
    started = time.perf_counter()
    cpu_started = time.process_time()
    blas_limit = None

    def derived_bytes() -> int:
        return sum(path.stat().st_size for path in prepared.output_dir.iterdir() if path.is_file())

    def cpu_remaining() -> float:
        remaining = 1800.0 - (time.process_time() - cpu_started)
        if remaining <= 0:
            raise TimeoutError("R0 local CPU ceiling of 1800 seconds exceeded")
        return remaining

    try:
        blas_limit = threadpool_limits(limits=4, user_api="blas")
        records: list[SectionRecord] = []
        for plan in prepared.plans:
            cpu_remaining()
            receipt["memory_latest"] = _check_memory(prepared.config)
            source = stnet_input.load_section(prepared.catalog_path, plan.section,
                repository_root=prepared.root, catalog_manifest_path=prepared.catalog_path,
                max_image_pixels=prepared.config.get("max_image_pixels", 100_000_000),
                max_selected_count_bytes=prepared.config.get("max_selected_count_bytes", 128 * 1024**2))
            if (source.source_patient_label != plan.patient or source.gene_ids != plan.gene_ids or
                    source.manifest_sha256 != prepared.catalog_sha256 or
                    source.catalog_manifest_sha256 != prepared.catalog_sha256 or
                    source.excluded_coordinate_ids != plan.excluded_coordinate_ids or
                    source.excluded_count_ids != plan.excluded_count_ids):
                raise ValueError("run-time source differs from frozen pre-fit plan")
            payload = load_embeddings(plan.embedding_path, expected_sha256=plan.embedding_sha256,
                                      expected_spot_ids=plan.retained_spot_ids)
            cache = _cache_counts(prepared, plan, source)
            record = section_record_from_sources(source, payload, retained_counts=cache,
                                                 retained_count_spot_ids=plan.retained_spot_ids)
            records.append(record)
            receipt["sections_cached"].append(plan.section)
            receipt["count_cache_bytes"] = _cache_disk_bytes(prepared.count_cache_dir)
            receipt["memory_latest"] = _check_memory(prepared.config)
            _replace_receipt(receipt_path, receipt)
            del source, payload, cache
        readout = run_readout(records, seed=SEED,
                              max_cpu_seconds=cpu_remaining())
        cpu_remaining()
        if readout.common_gene_ids != prepared.common_gene_ids or readout.ridge_fit_count != 40:
            raise RuntimeError("readout differs from frozen common headers or 40-fit protocol")
        receipt["readout_cpu_seconds"] = readout.cpu_seconds
        receipt["ridge_fit_count"] = readout.ridge_fit_count
        _replace_receipt(receipt_path, receipt)
        plan_by_section = {p.section: p for p in prepared.plans}
        endpoint = _endpoint_summary(readout, records)
        fold_metadata = []
        fold_geometry_summaries = {}
        for fold in readout.folds:
            geometry = {}
            geometry_results = {}
            unavailable_geometry = {}
            costs = {o.section_id: _cost_table(plan_by_section[o.section_id])
                     for o in fold.outputs if o.role == "evaluation" and o.arm == "local_plus_section_mean"}
            for arm, variant in (("local_plus_section_mean", "raw"),
                                 ("local_plus_section_mean", "bias_only"),
                                 ("local_plus_section_mean_smoothed", "raw")):
                key = f"{arm}__{variant}"
                missing = _missing_complete_residual_patients(fold, arm)
                if missing:
                    reason = {"missing_residual_patients": missing,
                              "reason": "at least one residual-role patient has no complete four-region/eight-gene section"}
                    unavailable_geometry[key] = reason
                    geometry[key] = {"status": "unavailable_missing_complete_residual", **reason}
                    continue
                result = evaluate_fold(fold, costs, arm=arm, variant=variant)
                geometry_results[key] = result
                geometry[key] = _jsonable(result)
                cpu_remaining()
            compact_geometry = _geometry_summary(geometry_results, fold.roles.evaluation,
                                                 unavailable=unavailable_geometry)
            fold_geometry_summaries[str(fold.roles.fold)] = compact_geometry
            spot_path = prepared.output_dir / f"fold_{fold.roles.fold}_spot_predictions.npz"
            spot_arrays = {}
            regional = []
            for output in fold.outputs:
                key = f"{output.arm}__{output.section_id}"
                spot_arrays[key] = output.spot_prediction
                regional.append({field.name: _jsonable(getattr(output, field.name))
                                 for field in fields(output) if field.name != "spot_prediction"})
            projected_spot_bytes = sum(array.nbytes for array in spot_arrays.values()) + 100_000
            if derived_bytes() + projected_spot_bytes + MAX_SUMMARY_BYTES > MAX_DERIVED_BYTES:
                raise OSError("R0 spot predictions would exceed 1 GiB derived output ceiling")
            with spot_path.open("xb") as handle:
                np.savez_compressed(handle, **spot_arrays)
            fold_doc = {"roles": _jsonable(fold.roles), "selected_gene_ids": fold.selected_gene_ids,
                "candidate_gene_count": fold.candidate_gene_count,
                "selected_gene_scores": fold.selected_gene_scores,
                "target_mean_meanfit": fold.target_mean_meanfit,
                "target_sd_meanfit": fold.target_sd_meanfit,
                "feature_mean_meanfit": fold.feature_mean_meanfit,
                "feature_sd_meanfit": fold.feature_sd_meanfit,
                "fit_weight_receipts": fold.fit_weight_receipts,
                "tune_weight_receipts": fold.tune_weight_receipts,
                "refit_weight_receipts": fold.refit_weight_receipts,
                "models": fold.models, "mean_control_refit": fold.mean_control_refit,
                "ridge_fit_count": fold.ridge_fit_count,
                "regional_outputs": regional, "geometry": geometry,
                "geometry_patient_summary": compact_geometry,
                "spot_prediction_file": spot_path.name,
                "spot_prediction_sha256": _hash_file(spot_path)}
            metadata_path = prepared.output_dir / f"fold_{fold.roles.fold}.json"
            _exclusive_json(metadata_path, fold_doc,
                            max_bytes=MAX_DERIVED_BYTES - derived_bytes() - MAX_SUMMARY_BYTES)
            fold_metadata.append({"fold": fold.roles.fold, "metadata_file": metadata_path.name,
                                  "metadata_sha256": _hash_file(metadata_path),
                                  "spot_prediction_file": spot_path.name,
                                  "spot_prediction_sha256": _hash_file(spot_path)})
            derived = derived_bytes()
            receipt["derived_output_bytes"] = derived
            receipt["memory_latest"] = _check_memory(prepared.config)
            _replace_receipt(receipt_path, receipt)
            if derived > MAX_DERIVED_BYTES:
                raise OSError("R0 derived readout output exceeds 1 GiB ceiling")
            cpu_remaining()
        summary = {"schema": "virtualst.r0_descriptive_summary.v1",
            "status": "complete", "pre_fit_freeze_sha256": freeze_sha,
            "source_catalog_sha256": prepared.catalog_sha256,
            "cohort_qc_sha256": prepared.qc_sha256, "protocol_sha256": prepared.protocol_sha256,
            "eligible_section_count": len(prepared.plans),
            "eligible_patient_count": len({p.patient for p in prepared.plans}),
            "excluded_sections": prepared.excluded,
            "ridge_fit_count": readout.ridge_fit_count,
            "total_cpu_seconds": time.process_time() - cpu_started,
            "readout_cpu_seconds": readout.cpu_seconds,
            "readout_wall_seconds": readout.wall_seconds,
            "count_cache_max_bytes": prepared.config["max_count_cache_bytes"],
            "count_cache_bytes_at_completion": _cache_disk_bytes(prepared.count_cache_dir),
            "endpoint": endpoint, "fold_geometry_summary": fold_geometry_summaries,
            "descriptive_entry_gate": _decision_gate_summary(endpoint, fold_geometry_summaries),
            "geometry_unavailable_fold_count": sum(any(v.get("status") ==
                "unavailable_missing_complete_residual" for v in fold_summary.values()
                if isinstance(v, dict)) for fold_summary in fold_geometry_summaries.values()),
            "fold_artifacts": fold_metadata,
            "interpretation": "adaptive descriptive development only; not calibrated coverage or clinical efficacy"}
        prepared.summary_path.parent.mkdir(parents=True, exist_ok=True)
        _exclusive_json(prepared.summary_path, summary,
                        max_bytes=min(MAX_SUMMARY_BYTES, MAX_DERIVED_BYTES - derived_bytes()))
        receipt.update({"status": "complete", "finished_at_utc": _utc(),
                        "wall_seconds": time.perf_counter() - started,
                        "total_cpu_seconds": time.process_time() - cpu_started,
                        "summary_path": str(prepared.summary_path.relative_to(prepared.root)),
                        "summary_sha256": _hash_file(prepared.summary_path),
                        "count_cache_bytes": _cache_disk_bytes(prepared.count_cache_dir),
                        "memory_at_end": _memory_snapshot()})
        _replace_receipt(receipt_path, receipt)
        return summary
    except BaseException as exc:
        receipt.update({"status": "failed", "finished_at_utc": _utc(),
                        "wall_seconds": time.perf_counter() - started,
                        "total_cpu_seconds": time.process_time() - cpu_started,
                        "failure_type": type(exc).__name__, "failure_message": str(exc),
                        "memory_at_failure": _memory_snapshot()})
        try:
            receipt["count_cache_bytes_at_failure"] = _cache_disk_bytes(prepared.count_cache_dir)
        except (OSError, ValueError) as accounting_error:
            receipt["count_cache_accounting_error"] = str(accounting_error)
        _replace_receipt(receipt_path, receipt)
        raise
    finally:
        if blas_limit is not None:
            blas_limit.restore_original_limits()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--config", required=True, help="relative or absolute path inside repository")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true", help="read-only freeze preview; no count values")
    action.add_argument("--run", action="store_true", help="exclusive bounded R0 execution")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prepared = prepare_run(args.config, repository_root=args.repository_root)
    if args.preflight:
        print(json.dumps(_jsonable({"status": "preflight_ready", "frozen_plan": frozen_plan(prepared)}),
                         sort_keys=True, allow_nan=False))
    else:
        summary = execute_run(prepared)
        print(json.dumps({"status": summary["status"], "summary_path":
                          str(prepared.summary_path.relative_to(prepared.root))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
