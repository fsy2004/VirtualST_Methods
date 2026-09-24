"""D054 one-shot count-only complementary half-depth reference-label audit.

This runner deliberately does not import the R0 scientific runner, load predictions,
fit a model, or use old gate fields. Review source before invoking ``--run`` once.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REGISTRATION = HERE / "registration.json"
START = HERE / "run01_start.json"
SECTIONS = HERE / "run01_sections.jsonl"
RESULT = HERE / "run01_result.json"
FAILURE = HERE / "run01_failure.json"
PREFLIGHT_FAILURE = HERE / "run01_preflight_failure.json"
EXECUTION_CONTRACT = HERE / "execution_contract.json"
EXECUTION_CONTRACT_SHA256 = "e8230b9822c38ec9e747052522d0da13dfa82de203dcb80b8886f635b936b501"
LIMIT_OUTPUT = 16 * 1024 * 1024
TAU = 0.5
SEED = 20260925
ALLOCATIONS = 32
PROC = psutil.Process()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path, guard=None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            if guard is not None:
                guard()
            h.update(block)
    return h.hexdigest()


def inside(relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
        raise ValueError("source path escapes repository")
    path = (ROOT / candidate).resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError("source path missing or outside repository")
    return path


def verified(binding: dict) -> Path:
    path = inside(binding["path"])
    if path.stat().st_size != binding["bytes"] or digest(path) != binding["sha256"]:
        raise ValueError(f"source binding mismatch: {binding['path']}")
    return path


def json_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def id_hash(values: list[str]) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def finite_json(value):
    """Convert NumPy scalars and unavailable/nonfinite values to pure JSON types."""
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value


def json_bytes(value: object, *, pretty: bool = False) -> bytes:
    return (json.dumps(finite_json(value), ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2 if pretty else None,
                       separators=None if pretty else (",", ":")) + "\n").encode("utf-8")


def exclusive(path: Path, value: object) -> int:
    payload = json_bytes(value, pretty=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return len(payload)


def fold_metadata(path: Path) -> dict:
    """Extract only three permitted top-level fields from a bound fold JSON.

    Other fields are passed over line by line and never parsed or accessed.
    """
    wanted = {"roles", "selected_gene_ids", "target_sd_meanfit"}
    found: dict = {}
    capture = None
    buffer = ""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if capture is None:
                match = re.match(r'^  "(roles|selected_gene_ids|target_sd_meanfit)":\s*(.*)$', line)
                if not match:
                    continue
                capture = match.group(1)
                if capture in found:
                    raise ValueError("duplicate permitted fold field")
                buffer = match.group(2)
            else:
                buffer += line
            if len(buffer) > 16384:
                raise ValueError("permitted fold field unexpectedly large")
            try:
                value, _ = decoder.raw_decode(buffer.lstrip())
            except json.JSONDecodeError:
                continue
            found[capture] = value
            capture = None
            buffer = ""
    if capture is not None or set(found) != wanted:
        raise ValueError("frozen fold metadata missing")
    roles = found["roles"]
    genes = found["selected_gene_ids"]
    sd = found["target_sd_meanfit"]
    if (not isinstance(roles, dict) or not isinstance(genes, list) or len(genes) != 8
            or len(set(genes)) != 8 or not isinstance(sd, list) or len(sd) != 8
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in sd)):
        raise ValueError("invalid frozen fold roles, panel, or standard deviations")
    return found


def preflight() -> tuple[dict, dict, dict, dict, dict, str]:
    registration = json_file(REGISTRATION)
    if registration.get("decision") != "D054" or registration.get("status") != "registered_unstarted":
        raise ValueError("D054 is not registered and unstarted")
    task = registration["task"]
    limits = registration["limits"]
    if (task["seed"] != SEED or task["allocations"] != ALLOCATIONS
            or task["probabilities"] != [0.5] or task["genes_per_fold"] != 8
            or task["eligible_sections"] != 67 or task["patient_groups"] != 23
            or task["threshold"] != TAU or task["category_count"] != 9
            or limits["scientific_invocations"] != 1 or limits["cpu_seconds"] != 300
            or limits["wall_seconds"] != 600 or limits["output_bytes"] != LIMIT_OUTPUT
            or limits["additional_working_array_bytes"] != 268435456
            or registration["additional_limits"]["rss_bytes"] != 1073741824):
        raise ValueError("registered D054 contract differs from runner")
    protocol = inside(registration["protocol"])
    if digest(protocol) != registration["protocol_sha256"]:
        raise ValueError("Astra protocol hash changed")
    review = inside("experiments/N3_NEXT_ENTRY_REVIEW/astra_review.json")
    if digest(review) != registration["review_sha256"]:
        raise ValueError("Astra review JSON hash changed")
    if digest(EXECUTION_CONTRACT) != EXECUTION_CONTRACT_SHA256:
        raise ValueError("frozen D054 execution contract changed")
    if json_file(EXECUTION_CONTRACT)["registration_sha256"] != digest(REGISTRATION):
        raise ValueError("execution contract registration hash differs")
    if len(registration["source_bindings"]) != 23 or len(registration["count_cache_sidecar_bindings"]) != 67:
        raise ValueError("registered binding count differs")
    paths = {}
    for binding in [*registration["source_bindings"], *registration["count_cache_sidecar_bindings"]]:
        if binding["path"] in paths:
            raise ValueError("duplicate source binding")
        paths[binding["path"]] = verified(binding)
    frozen = json_file(paths["data/derived/R0_STNET/run01/frozen_pre_fit.json"])
    qc = json_file(paths["manifests/r0_cohort_qc.json"])
    if frozen["catalog_manifest_sha256"] != qc["catalog_sha256"]:
        raise ValueError("frozen source catalog differs from QC")
    if (frozen.get("seed") != 20260924
            or frozen["frozen_rules"].get("label_denominator") != "all_assayed_source_gene_IDs_per_section"
            or frozen["frozen_rules"].get("missing_region_truth") != "unavailable_if_any_retained_spot_has_zero_library"
            or frozen["frozen_rules"].get("region_min_spots") != 8
            or frozen["frozen_rules"].get("threshold_tau") != TAU):
        raise ValueError("original R0 reference rules changed")
    eligible = {x["section"]: x for x in frozen["eligible_sections"]}
    qc_eligible = {x["section"]: x for x in qc["sections"] if x.get("review_status") == "pass_coarse_structural_plausibility"}
    if len(eligible) != 67 or set(eligible) != set(qc_eligible):
        raise ValueError("eligible section identities differ")
    folds = {}
    evaluations = {}
    for i in range(5):
        metadata = fold_metadata(paths[f"data/derived/R0_STNET/run01/fold_{i}.json"])
        roles = metadata["roles"]
        original = next((x for x in frozen["patient_roles"] if x["fold"] == i), None)
        if original is None or any(roles.get(k) != original.get(k) for k in
            ("fold", "seed", "frozen_patient_order", "mean_fit", "tuning", "residual", "evaluation")):
            raise ValueError("fold role metadata differs from frozen pre-fit")
        folds[i] = metadata
        for patient in roles["evaluation"]:
            if patient in evaluations:
                raise ValueError("patient evaluated in more than one fold")
            evaluations[patient] = i
    if len(evaluations) != 23 or {x["patient"] for x in eligible.values()} != set(evaluations):
        raise ValueError("patient group mapping incomplete")
    sidecars = {Path(x["path"]).parts[-2]: x for x in registration["count_cache_sidecar_bindings"]}
    if set(sidecars) != set(eligible):
        raise ValueError("count sidecars do not match eligible sections")
    return registration, eligible, qc_eligible, folds, sidecars, frozen["catalog_manifest_sha256"]


def source_xy(qc: dict, ids: list[str]) -> np.ndarray:
    candidates = [x for x in qc["source_files"] if x["role"] == "spot_coordinates"]
    if len(candidates) != 1:
        raise ValueError("coordinate source descriptor is ambiguous")
    source = candidates[0]
    path = inside(source["destination"])
    if path.stat().st_size != source["bytes"] or digest(path) != source["sha256"]:
        raise ValueError("coordinate source hash differs from QC")
    lookup = {key: i for i, key in enumerate(ids)}
    if len(lookup) != len(ids):
        raise ValueError("duplicate retained spot ID")
    xy = np.full((len(ids), 2), np.nan, dtype=np.float64)
    seen = set()
    source_order = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None or len(header) != 3 or header[1:] != ["X", "Y"]:
            raise ValueError("coordinate source header differs")
        for row in reader:
            if len(row) != 3 or row[0] in seen:
                raise ValueError("duplicate or malformed coordinate row")
            seen.add(row[0])
            if row[0] in lookup:
                xy[lookup[row[0]]] = [float(row[1]), float(row[2])]
                source_order.append(row[0])
    if source_order != ids:
        raise ValueError("retained spot order differs from coordinate source")
    if not np.isfinite(xy).all():
        raise ValueError("retained coordinate missing or nonfinite")
    return xy


def regions(xy: np.ndarray, declared_counts: list[int], midpoint: list[float] | None = None) -> np.ndarray:
    mid = (xy.min(axis=0) + xy.max(axis=0)) / 2
    if midpoint is not None and not np.allclose(mid, midpoint, rtol=0, atol=1e-9):
        raise ValueError("QC coordinate midpoint differs")
    region = (xy[:, 0] >= mid[0]).astype(np.int8) + 2 * (xy[:, 1] >= mid[1]).astype(np.int8)
    actual = np.bincount(region, minlength=4)
    if list(actual) != list(declared_counts) or np.any(actual < 8):
        raise ValueError("four frozen region counts differ")
    return region


def normalized(panel: np.ndarray, library: np.ndarray) -> np.ndarray:
    if panel.ndim != 2 or panel.shape[1] != 8 or library.shape != (panel.shape[0],):
        raise ValueError("panel/library shape mismatch")
    out = np.full(panel.shape, np.nan, dtype=np.float64)
    valid = library > 0
    out[valid] = np.log1p(10000.0 * panel[valid] / library[valid, None])
    return out


def contrasts(panel: np.ndarray, library: np.ndarray, region: np.ndarray, sd: np.ndarray) -> np.ndarray:
    y = normalized(panel, library)
    means = np.full((4, 8), np.nan, dtype=np.float64)
    for j in range(4):
        values = y[region == j]
        if len(values) and np.isfinite(values).all():
            means[j] = values.mean(axis=0)
    return (means[1:] - means[0]) / sd[None, :]


def labels(delta: np.ndarray) -> np.ndarray:
    out = np.zeros(delta.shape, dtype=np.int8)
    out[delta > TAU] = 1
    out[delta < -TAU] = -1
    return out


def paired_variance(panel: np.ndarray, library: np.ndarray, region: np.ndarray,
                    sd: np.ndarray) -> np.ndarray:
    """Untuned first-order paired complementary delta variance, 3 x 8."""
    result = np.full((3, 8), np.nan, dtype=np.float64)
    valid = library > 0
    spot_var = np.full(panel.shape, np.nan, dtype=np.float64)
    p = panel[valid] / library[valid, None]
    spot_var[valid] = (10000.0 / (1.0 + 10000.0 * p))**2 * p * (1.0 - p) / library[valid, None]
    means = np.full((4, 8), np.nan, dtype=np.float64)
    for j in range(4):
        mask = region == j
        if np.isfinite(spot_var[mask]).all():
            means[j] = spot_var[mask].sum(axis=0) / int(mask.sum())**2
    result[:] = 4.0 * (means[1:] + means[0]) / (sd[None, :]**2)
    if np.any(result[np.isfinite(result)] < -1e-12):
        raise ValueError("delta variance propagation invalid")
    return np.where(np.isfinite(result), np.maximum(result, 0), np.nan)


def summarize_allocation(a: np.ndarray, b: np.ndarray, full: np.ndarray) -> dict:
    available = np.isfinite(a) & np.isfinite(b)
    la, lb = labels(a), labels(b)
    opposing = available & (la * lb == -1)
    discordant = available & (la != lb)
    to_zero = available & ((la == 0) != (lb == 0))
    with_full_a = np.isfinite(a) & np.isfinite(full)
    with_full_b = np.isfinite(b) & np.isfinite(full)
    with_full_pair = available & np.isfinite(full)
    return {"requested": 24, "available": int(available.sum()),
            "unknown": int((~available).sum()), "opposing": int(opposing.sum()),
            "discordant": int(discordant.sum()), "threshold_to_zero": int(to_zero.sum()),
            "abs_paired_sum": float(np.abs(a[available] - b[available]).sum()),
            "with_full_a": int(with_full_a.sum()),
            "with_full_b": int(with_full_b.sum()),
            "with_full_pair": int(with_full_pair.sum()),
            "abs_a_full_sum": float(np.abs(a[with_full_a] - full[with_full_a]).sum()),
            "abs_b_full_sum": float(np.abs(b[with_full_b] - full[with_full_b]).sum()),
            "mean_half_minus_full_sum": float((((a[with_full_pair] + b[with_full_pair]) / 2) - full[with_full_pair]).sum()),
            "original_above_tau_requested": int((np.isfinite(full) & (np.abs(full) > TAU)).sum()),
            "original_above_tau_available": int((available & np.isfinite(full) & (np.abs(full) > TAU)).sum()),
            "original_above_tau_opposing": int((opposing & np.isfinite(full) & (np.abs(full) > TAU)).sum())}


def process_section(section: str, original: dict, qc: dict, fold: int,
                    metadata: dict, binding: dict, rng: np.random.Generator,
                    guard, original_catalog_sha: str) -> dict:
    sidecar = json_file(inside(binding["path"]))
    ids = sidecar["retained_spot_ids"]
    genes = sidecar["gene_ids"]
    panel = metadata["selected_gene_ids"]
    sd = np.asarray(metadata["target_sd_meanfit"], dtype=np.float64)
    if (sidecar.get("schema") != "virtualst.r0_count_cache.v1"
            or sidecar["section"] != section or sidecar["patient"] != original["patient"]
            or sidecar["patient"] != qc["patient"] or ids != original["retained_spot_ids"]
            or ids != qc["retained_spot_ids"] or len(genes) != len(set(genes))
            or len(ids) != len(set(ids)) or len(panel) != 8):
        raise ValueError(f"count/ID/QC identity mismatch: {section}")
    if (sidecar["retained_spot_id_sha256"] != id_hash(ids)
            or sidecar["gene_header_sha256"] != id_hash(genes)
            or sidecar["catalog_manifest_sha256"] != original_catalog_sha):
        raise ValueError("count cache internal ID/catalog hashes differ")
    side_sources = {(x["role"], x["destination"], x["bytes"], x["sha256"])
                    for x in sidecar["raw_source_files"]}
    qc_sources = {(x["role"], x["destination"], x["bytes"], x["sha256"])
                  for x in qc["source_files"]}
    if side_sources != qc_sources or len(side_sources) != 3:
        raise ValueError("count cache source provenance differs from QC")
    index = {g: i for i, g in enumerate(genes)}
    if any(g not in index for g in panel):
        raise ValueError("frozen gene absent from section assay")
    xy = source_xy(qc, ids)
    region = regions(xy, original["region_spot_counts"], qc.get("region_midpoint_xy"))
    if qc["region_spot_counts"] != original["region_spot_counts"]:
        raise ValueError("frozen and QC region counts differ")
    array_path = inside(binding["array_path"])
    if (array_path.stat().st_size != sidecar["npy_bytes"]
            or digest(array_path, guard) != sidecar["npy_sha256"]):
        raise ValueError("count array hash differs from sidecar")
    count = np.load(array_path, mmap_mode="r", allow_pickle=False)
    try:
        if (count.shape != tuple(sidecar["shape"]) or count.shape != (len(ids), len(genes))
                or count.dtype.str != sidecar["dtype"] or count.dtype.kind not in "iu"):
            raise ValueError("count array shape/dtype differs from sidecar")
        # The mapped matrix is not an added array, but this projection charges
        # its full size plus masks, panel/category copies, draw temporaries and
        # a 64 MiB margin against the stricter additional-array ceiling.
        projected_working = (2 * count.nbytes + count.shape[0] * 9 * 8 * 10
                             + 64 * 1024 * 1024)
        if projected_working > 268435456:
            raise ValueError("conservative additional-array projection exceeds 256 MiB")
        if int(np.iinfo(count.dtype).max) * len(genes) > np.iinfo(np.int64).max:
            raise ValueError("count dtype and assay width could overflow int64 library sum")
        if count.dtype.kind == "i" and np.any(count < 0):
            raise ValueError("count array has negative counts")
        library = count.sum(axis=1, dtype=np.int64)
        if np.any(library < 0) or np.any(library > 2**53):
            raise ValueError("library sum negative or beyond exact float integer range")
        selected = np.asarray(count[:, [index[g] for g in panel]], dtype=np.int64)
        remainder = library - selected.sum(axis=1, dtype=np.int64)
        if np.any(remainder < 0):
            raise ValueError("nonpanel remainder is negative")
        categories = np.column_stack([selected, remainder])
        if not np.array_equal(categories.sum(axis=1, dtype=np.int64), library):
            raise ValueError("nine categories do not rejoin all-assay library")
        full = contrasts(selected, library, region, sd)
        variance = paired_variance(selected, library, region, sd)
        proportional = contrasts(selected.astype(np.float64) / 2,
                                 library.astype(np.float64) / 2, region, sd)
        if not np.array_equal(np.isnan(proportional), np.isnan(full)):
            raise ValueError("proportional-half availability changed")
        proportional_error = float(np.max(np.abs(proportional[np.isfinite(full)] - full[np.isfinite(full)]),
                                          initial=0.0))
        if proportional_error > 1e-12:
            raise ValueError("proportional-half arithmetic control failed")
        half_a = np.full((ALLOCATIONS, 3, 8), np.nan, dtype=np.float64)
        half_b = np.full_like(half_a, np.nan)
        allocation_summary = []
        for draw in range(ALLOCATIONS):
            guard()
            a = rng.binomial(categories, 0.5)
            b = categories - a
            if not np.array_equal(a + b, categories):
                raise ValueError("complementary count rejoin failed")
            lib_a = a.sum(axis=1, dtype=np.int64)
            lib_b = b.sum(axis=1, dtype=np.int64)
            if not np.array_equal(lib_a + lib_b, library):
                raise ValueError("complementary library rejoin failed")
            half_a[draw] = contrasts(a[:, :8], lib_a, region, sd)
            half_b[draw] = contrasts(b[:, :8], lib_b, region, sd)
            allocation_summary.append(summarize_allocation(half_a[draw], half_b[draw], full))
        query_summary = []
        for target in range(3):
            for gene_idx in range(8):
                aa = half_a[:, target, gene_idx]
                bb = half_b[:, target, gene_idx]
                available = np.isfinite(aa) & np.isfinite(bb)
                pair = aa[available] - bb[available]
                la, lb = labels(aa), labels(bb)
                var = variance[target, gene_idx]
                empirical_rms = float(np.sqrt(np.mean(pair**2))) if len(pair) else None
                query_summary.append({"target_region": target + 1, "gene_index": gene_idx,
                    "requested": ALLOCATIONS, "available": int(available.sum()),
                    "unknown": int((~available).sum()),
                    "opposing": int((available & (la * lb == -1)).sum()),
                    "discordant": int((available & (la != lb)).sum()),
                    "paired_abs_mean": float(np.abs(pair).mean()) if len(pair) else None,
                    "paired_rms": empirical_rms,
                    "delta_pair_sd_approx": float(np.sqrt(var)) if np.isfinite(var) else None,
                    "rms_to_delta_sd": empirical_rms / np.sqrt(var) if empirical_rms is not None and var > 0 else None})
        guard()
        return finite_json({"section": section, "patient": original["patient"], "fold": fold,
            "gene_ids": panel, "spot_count": len(ids),
            "region_spot_counts": original["region_spot_counts"],
            "count_sidecar_sha256": binding["sha256"],
            "count_array_sha256": sidecar["npy_sha256"],
            "coordinate_source_sha256": next(x["sha256"] for x in qc["source_files"] if x["role"] == "spot_coordinates"),
            "full_delta": full, "half_a_delta": half_a, "half_b_delta": half_b,
            "allocation_summary": allocation_summary, "query_summary": query_summary,
            "pair_delta_variance": variance,
            "controls": {"exact_nine_category_rejoin_all_32": True,
                         "exact_all_assay_library_rejoin_all_32": True,
                         "proportional_half_max_abs_delta_error": proportional_error},
            "rng": {"seed": SEED, "bit_generator": "PCG64", "allocation_order": "sorted section; panel order; remainder last"}})
    finally:
        del count


def mean_available(values: list[float | None]) -> float | None:
    present = [x for x in values if x is not None]
    return float(sum(present) / len(present)) if present else None


def section_rates(record: dict) -> dict:
    """Aggregate saved contrasts without needing count arrays again."""
    full = np.asarray(record["full_delta"], dtype=np.float64)
    a = np.asarray(record["half_a_delta"], dtype=np.float64)
    b = np.asarray(record["half_b_delta"], dtype=np.float64)
    if full.shape != (3, 8) or a.shape != (ALLOCATIONS, 3, 8) or b.shape != a.shape:
        raise ValueError("saved contrast axes differ from frozen contract")
    available = np.isfinite(a) & np.isfinite(b)
    full_available = np.isfinite(full)
    la, lb = labels(a), labels(b)
    binary_values = {
        "opposing": la * lb == -1,
        "discordant": la != lb,
        "threshold_to_zero": (la == 0) != (lb == 0),
    }
    allocation_any = [
        {"lower": int(np.any(available[i] & binary_values["opposing"][i])),
         "unknown": int(np.any(~available[i]))}
        for i in range(ALLOCATIONS)]
    out = {"section": record["section"], "patient": record["patient"],
           "allocation_any": allocation_any}
    for name, base in (("all", np.ones((3, 8), dtype=bool)),
                       ("full_above_threshold", full_available & (np.abs(full) > TAU))):
        selected = np.broadcast_to(base, a.shape)
        requested = int(selected.sum())
        avail = selected & available
        unknown = requested - int(avail.sum())
        part = {"requested": requested, "available": int(avail.sum()),
                "unknown": unknown}
        for key, condition in binary_values.items():
            count = int(np.sum(avail & condition))
            part[key] = {"count": count, "requested": requested,
                "available": int(avail.sum()), "unknown": unknown,
                "available_rate": count / int(avail.sum()) if np.any(avail) else None,
                "lower": count / requested if requested else None,
                "upper": (count + unknown) / requested if requested else None}
        continuous = {
            "absolute_pair_difference": (np.abs(a - b), avail),
            "absolute_half_a_full": (np.abs(a - full[None, :, :]),
                                     selected & np.isfinite(a) & full_available[None, :, :]),
            "absolute_half_b_full": (np.abs(b - full[None, :, :]),
                                     selected & np.isfinite(b) & full_available[None, :, :]),
            "mean_half_bias": ((a + b) / 2 - full[None, :, :],
                               avail & full_available[None, :, :]),
        }
        for key, (values, mask) in continuous.items():
            count = int(mask.sum())
            part[key] = float(values[mask].mean()) if count else None
            part[key + "_available"] = count
        out[name] = part
    if out["all"]["requested"] != ALLOCATIONS * 24:
        raise ValueError("section requested denominator differs")
    return out


def aggregate(records: list[dict]) -> dict:
    by_patient: dict[str, list[dict]] = {}
    for record in records:
        by_patient.setdefault(record["patient"], []).append(record)
    if len(records) != 67 or len(by_patient) != 23:
        raise ValueError("section/patient completion count differs")
    section_rows = [section_rates(x) for x in records]
    row_by_section = {x["section"]: x for x in section_rows}
    patient_rows = {}
    binary_names = ("opposing", "discordant", "threshold_to_zero")
    continuous_names = ("absolute_pair_difference", "absolute_half_a_full",
                        "absolute_half_b_full", "mean_half_bias")
    for patient in sorted(by_patient):
        sections = sorted(by_patient[patient], key=lambda x: x["section"])
        rows = [row_by_section[x["section"]] for x in sections]
        item = {"sections": len(rows)}
        for subset in ("all", "full_above_threshold"):
            part = {"included_sections": sum(x[subset]["requested"] > 0 for x in rows),
                    "requested": sum(x[subset]["requested"] for x in rows),
                    "available": sum(x[subset]["available"] for x in rows),
                    "unknown": sum(x[subset]["unknown"] for x in rows)}
            for endpoint in binary_names:
                part[endpoint] = {k: mean_available([x[subset][endpoint][k] for x in rows])
                                  for k in ("available_rate", "lower", "upper")}
            for endpoint in continuous_names:
                part[endpoint] = mean_available([x[subset][endpoint] for x in rows])
                part[endpoint + "_available_sections"] = sum(
                    x[subset][endpoint] is not None for x in rows)
            item[subset] = part
        any_lower, any_upper = [], []
        for allocation in range(ALLOCATIONS):
            observed = any(x["allocation_any"][allocation]["lower"] for x in rows)
            unknown = any(x["allocation_any"][allocation]["unknown"] for x in rows)
            any_lower.append(int(observed))
            any_upper.append(int(observed or unknown))
        item["any_conflict"] = {"lower": mean_available(any_lower),
                                "upper": mean_available(any_upper),
                                "allocations": ALLOCATIONS}
        patient_rows[patient] = item
    cohort = {}
    for subset in ("all", "full_above_threshold"):
        part = {"requested": sum(x[subset]["requested"] for x in patient_rows.values()),
                "available": sum(x[subset]["available"] for x in patient_rows.values()),
                "unknown": sum(x[subset]["unknown"] for x in patient_rows.values())}
        for endpoint in binary_names:
            part[endpoint] = {k: mean_available([x[subset][endpoint][k] for x in patient_rows.values()])
                              for k in ("available_rate", "lower", "upper")}
        for endpoint in continuous_names:
            values = [x[subset][endpoint] for x in patient_rows.values()]
            part[endpoint] = mean_available(values)
            part[endpoint + "_available_patients"] = sum(v is not None for v in values)
        cohort[subset] = part
    cohort["any_conflict"] = {k: mean_available([x["any_conflict"][k] for x in patient_rows.values()])
                              for k in ("lower", "upper")}
    if cohort["all"]["requested"] != 67 * ALLOCATIONS * 24:
        raise ValueError("cohort requested denominator differs")
    return {"sections": section_rows, "patients": patient_rows, "cohort": cohort,
            "opposing_witness_count": sum(x["all"]["opposing"]["count"] for x in section_rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute the single registered scientific invocation")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 0
    if any(p.exists() for p in (START, SECTIONS, RESULT, FAILURE, PREFLIGHT_FAILURE)):
        raise FileExistsError("D054 run01 artifact already exists; refusing a rerun or overwrite")
    started_wall = time.monotonic()
    started_cpu = sum(PROC.cpu_times()[:2])
    try:
        registration, eligible, qc, folds, sidecars, catalog_sha = preflight()
    except BaseException as exc:
        exclusive(PREFLIGHT_FAILURE, {"decision": "D054", "status": "preflight_failed_before_count_array_read",
            "utc": utc(), "source_sha256": digest(Path(__file__).resolve()),
            "registration_sha256": digest(REGISTRATION), "error_type": type(exc).__name__,
            "error": str(exc), "wall_seconds": time.monotonic() - started_wall,
            "cpu_seconds": sum(PROC.cpu_times()[:2]) - started_cpu})
        raise
    source_hash = digest(Path(__file__).resolve())
    registration_hash = digest(REGISTRATION)
    start_payload = {"decision": "D054", "status": "started", "started_at_utc": utc(),
        "started_monotonic_ns": time.monotonic_ns(), "source_sha256": source_hash,
        "registration_sha256": registration_hash,
        "protocol_sha256": registration["protocol_sha256"],
        "review_sha256": registration["review_sha256"],
        "verified_source_binding_count": len(registration["source_bindings"]),
        "verified_sidecar_binding_count": len(registration["count_cache_sidecar_bindings"]),
        "rng": {"numpy": np.__version__, "bit_generator": "PCG64", "seed": SEED,
                "section_order": "sorted section ID", "category_order": "fold selected_gene_ids then nonpanel remainder"},
        "limits": registration["limits"], "additional_limits": registration["additional_limits"]}
    start_bytes = exclusive(START, start_payload)
    peak_rss = PROC.memory_info().rss
    records = []
    section_bytes = 0
    def guard():
        nonlocal peak_rss
        wall = time.monotonic() - started_wall
        cpu = sum(PROC.cpu_times()[:2]) - started_cpu
        peak_rss = max(peak_rss, PROC.memory_info().rss)
        if wall > 600 or cpu > 300 or peak_rss > 1073741824:
            raise RuntimeError(f"resource ceiling reached: wall={wall:.3f}, cpu={cpu:.3f}, rss={peak_rss}")
        available_memory = psutil.virtual_memory().available
        if available_memory < 536870912:
            raise RuntimeError(f"available system memory below 512 MiB: {available_memory}")
    try:
        rng = np.random.Generator(np.random.PCG64(SEED))
        with SECTIONS.open("xb") as output:
            for section in sorted(eligible):
                guard()
                original = eligible[section]
                patient = original["patient"]
                fold = next(i for i, m in folds.items() if patient in m["roles"]["evaluation"])
                row = process_section(section, original, qc[section], fold, folds[fold],
                                      sidecars[section], rng, guard, catalog_sha)
                payload = json_bytes(row)
                if start_bytes + section_bytes + len(payload) > 12 * 1024 * 1024:
                    raise RuntimeError("section evidence approaches 16 MiB output ceiling")
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
                section_bytes += len(payload)
                records.append(row)
                guard()
        summary = aggregate(records)
        guard()
        result = {"decision": "D054", "status": "complete", "finished_at_utc": utc(),
            "source_sha256": source_hash, "registration_sha256": registration_hash,
            "sections_sha256": digest(SECTIONS), "sections_bytes": section_bytes,
            "scientific_invocations": 1, "allocations_per_section": ALLOCATIONS,
            "seed": SEED, "numpy": np.__version__, "bit_generator": "PCG64",
            "wall_seconds": time.monotonic() - started_wall,
            "cpu_seconds": sum(PROC.cpu_times()[:2]) - started_cpu,
            "peak_observed_rss_bytes": peak_rss,
            "claim_limit": "Conditional half-depth measurement-reference stability only; no model, full-depth uncertainty, recapture or new-patient guarantee",
            **summary}
        result_bytes = len(json_bytes(result, pretty=True))
        if start_bytes + section_bytes + result_bytes > LIMIT_OUTPUT:
            raise RuntimeError("final evidence exceeds 16 MiB output ceiling")
        exclusive(RESULT, result)
        print(json.dumps({"status": "complete", "sections": len(records),
                          "patients": 23, "sections_sha256": result["sections_sha256"]}))
        return 0
    except BaseException as exc:
        failure = {"decision": "D054", "status": "failed_partial", "utc": utc(),
            "completed_sections": [x["section"] for x in records],
            "sections_bytes": section_bytes,
            "sections_sha256": digest(SECTIONS) if SECTIONS.exists() else None,
            "source_sha256": source_hash, "registration_sha256": registration_hash,
            "wall_seconds": time.monotonic() - started_wall,
            "cpu_seconds": sum(PROC.cpu_times()[:2]) - started_cpu,
            "peak_observed_rss_bytes": peak_rss,
            "error_type": type(exc).__name__, "error": str(exc)}
        if not FAILURE.exists():
            exclusive(FAILURE, failure)
        raise


if __name__ == "__main__":
    sys.exit(main())
