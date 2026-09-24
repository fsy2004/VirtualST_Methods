"""Independent, metadata-only verification of the completed R0 Kaiko feature run.

Reads embeddings and source coordinate CSVs, but never RNA count values or fits.
Run only after encoder_run01.json has status ``complete``. The script writes one
atomic verification report and does not alter extraction outputs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


NPZ_KEYS = {
    "schema", "section_id", "patient_id", "spot_ids", "xy", "center_xy",
    "grid_row_col", "embeddings", "provenance_json",
}
NPZ_SCHEMA = "virtualst.frozen_kaiko_embeddings.v1"
GRID_ID = re.compile(r"(\d+)x(\d+)\Z")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def within(root: Path, relative: str) -> Path:
    p = Path(relative)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"unsafe relative path: {relative}")
    target = (root / p).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"path is not a regular file inside repository: {relative}")
    return target


def descriptor_fields(files: list[dict]) -> list[dict]:
    return [
        {key: entry[key] for key in ("role", "sha256", "bytes", "destination")}
        for entry in files
    ]


def source_coordinates(root: Path, qc_section: dict) -> tuple[dict[str, tuple[float, float]], list[str]]:
    sources = {entry["role"]: entry for entry in qc_section["source_files"]}
    descriptor = sources["spot_coordinates"]
    path = within(root, descriptor["destination"])
    if path.stat().st_size != descriptor["bytes"] or digest(path) != descriptor["sha256"]:
        raise ValueError("source coordinate file size or SHA-256 differs from QC")
    coordinates: dict[str, tuple[float, float]] = {}
    order: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["", "X", "Y"]:
            raise ValueError("unexpected coordinate CSV header")
        for row in reader:
            if len(row) != 3 or GRID_ID.fullmatch(row[0]) is None or row[0] in coordinates:
                raise ValueError("invalid or duplicate coordinate source ID")
            xy = (float(row[1]), float(row[2]))
            if not all(math.isfinite(value) for value in xy):
                raise ValueError("nonfinite source coordinate")
            coordinates[row[0]] = xy
            order.append(row[0])
    return coordinates, order


def verify_section(root: Path, qc_section: dict, row: dict, receipt: dict) -> dict:
    section = qc_section["section"]
    if row["section"] != section or row["status"] != "complete":
        raise ValueError("section receipt identity or completion status differs")
    if row["patient_id"] != qc_section["patient"]:
        raise ValueError("section receipt patient differs from frozen QC")
    expected_ids = qc_section["retained_spot_ids"]
    if len(expected_ids) != qc_section["retained_spot_count"] or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("invalid frozen QC retained spot IDs")
    if row["spot_count"] != len(expected_ids):
        raise ValueError("receipt spot count differs from frozen QC")
    if row["excluded_count_id_count"] != len(qc_section["excluded_count_ids"]):
        raise ValueError("receipt excluded count ID count differs from frozen QC")
    if row["excluded_coordinate_id_count"] != len(qc_section["excluded_coordinate_ids"]):
        raise ValueError("receipt excluded coordinate ID count differs from frozen QC")
    if row["gene_count"] != qc_section["assay_gene_count"]:
        raise ValueError("receipt gene count differs from frozen QC")
    if row["image_dimensions_wh"] != [qc_section["image_width"], qc_section["image_height"]]:
        raise ValueError("receipt image dimensions differ from frozen QC")
    expected_sources = descriptor_fields(qc_section["source_files"])
    if row["source_files"] != expected_sources:
        raise ValueError("receipt source descriptors differ from frozen QC")
    for descriptor in expected_sources:
        path = within(root, descriptor["destination"])
        if path.stat().st_size != descriptor["bytes"]:
            raise ValueError(f"source file size differs from frozen QC: {descriptor['role']}")
    expected_output = f"data/derived/R0_frozen_kaiko_v1/{section}.npz"
    if Path(row["output"]).as_posix() != expected_output:
        raise ValueError("receipt output path is not the section's frozen feature path")
    path = within(root, row["output"])
    if digest(path) != row["output_sha256"]:
        raise ValueError("feature NPZ SHA-256 differs from completed receipt")

    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != NPZ_KEYS:
            raise ValueError("NPZ keys differ from frozen schema")
        schema = archive["schema"]
        section_id = archive["section_id"]
        patient_id = archive["patient_id"]
        ids = archive["spot_ids"]
        xy = archive["xy"]
        centers = archive["center_xy"]
        grid = archive["grid_row_col"]
        embeddings = archive["embeddings"]
        provenance_scalar = archive["provenance_json"]
    if schema.shape != () or str(schema) != NPZ_SCHEMA:
        raise ValueError("NPZ schema scalar differs")
    if section_id.shape != () or str(section_id) != section:
        raise ValueError("NPZ section differs from frozen QC")
    if patient_id.shape != () or str(patient_id) != qc_section["patient"]:
        raise ValueError("NPZ patient differs from frozen QC")
    if ids.shape != (len(expected_ids),) or ids.dtype.kind != "U" or ids.tolist() != expected_ids:
        raise ValueError("NPZ spot IDs/order differ from frozen QC")
    if xy.shape != (len(expected_ids), 2) or xy.dtype != np.float64 or not np.isfinite(xy).all():
        raise ValueError("NPZ original XY array invalid")
    if centers.shape != xy.shape or centers.dtype != np.int64:
        raise ValueError("NPZ center XY array invalid")
    if grid.shape != xy.shape or grid.dtype != np.int64:
        raise ValueError("NPZ grid ID array invalid")
    if embeddings.shape != (len(expected_ids), 768) or embeddings.dtype != np.float32:
        raise ValueError("NPZ embedding matrix must be float32 N x 768")
    if not np.isfinite(embeddings).all():
        raise ValueError("NPZ embedding matrix has nonfinite values")
    if not np.array_equal(centers, np.rint(xy).astype(np.int64)):
        raise ValueError("NPZ pixel centers differ from round-half-even original XY")

    source_xy, source_order = source_coordinates(root, qc_section)
    if len(source_order) != qc_section["coordinate_id_count"]:
        raise ValueError("source coordinate row count differs from frozen QC")
    if [source_id for source_id in source_order if source_id in set(expected_ids)] != expected_ids:
        raise ValueError("NPZ/QC selected spot order differs from source coordinate order")
    if set(source_xy) - set(expected_ids) != set(qc_section["excluded_coordinate_ids"]):
        raise ValueError("source coordinate-only ID set differs from frozen QC")
    if qc_section["border_excluded_ids"]:
        raise ValueError("frozen QC has border exclusions not handled by this verifier")
    for index, source_id in enumerate(expected_ids):
        if tuple(xy[index]) != source_xy[source_id]:
            raise ValueError(f"NPZ XY differs from source coordinate CSV: {source_id}")
        match = GRID_ID.fullmatch(source_id)
        assert match is not None
        if tuple(grid[index]) != (int(match[1]), int(match[2])):
            raise ValueError(f"NPZ grid indices differ from source ID: {source_id}")

    if provenance_scalar.shape != ():
        raise ValueError("NPZ provenance is not a scalar")
    provenance = json.loads(str(provenance_scalar))
    bindings = receipt["source_bindings"]
    expected_provenance = {
        "schema": NPZ_SCHEMA,
        "source_patient_label": qc_section["patient"],
        "section": section,
        "input_manifest_sha256": bindings["input_manifest_sha256"],
        "catalog_manifest_sha256": bindings["catalog_manifest_sha256"],
        "source_files": expected_sources,
        "model_weight_local_sha256": receipt["model"]["weight_local_sha256"],
        "encoder_code_sha256": bindings["encoder_code_sha256"],
        "adapter_code_sha256": bindings["adapter_code_sha256"],
        "preprocessing": receipt["preprocessing"],
    }
    if provenance != expected_provenance:
        raise ValueError("NPZ provenance differs from uniform receipt/QC binding")
    return {"section": section, "patient_id": qc_section["patient"],
            "spot_count": len(expected_ids), "output_bytes": path.stat().st_size,
            "output_sha256": row["output_sha256"], "source_coordinate_sha256": expected_sources[2]["sha256"]}


def verify(root: Path) -> dict:
    receipt_path = root / "experiments/R0_STNET/encoder_run01.json"
    qc_path = root / "manifests/r0_cohort_qc.json"
    resource_path = root / "manifests/r0_encoder_resources.json"
    receipt_sha = digest(receipt_path)
    qc_sha = digest(qc_path)
    resource_sha = digest(resource_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    resource = json.loads(resource_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "complete":
        raise RuntimeError(f"encoder receipt is {receipt.get('status')}; no completed-run verification written")
    if receipt.get("schema") != "virtualst.frozen_kaiko_extraction_receipt.v1":
        raise ValueError("unexpected encoder receipt schema")
    if qc.get("schema") != "virtualst.r0_cohort_qc.v1":
        raise ValueError("unexpected frozen QC schema")
    eligible = [section for section in qc["sections"]
                if section["review_status"] == "pass_coarse_structural_plausibility"]
    sections = [section["section"] for section in eligible]
    if len(sections) != 67 or len(set(sections)) != 67:
        raise ValueError("frozen QC does not identify 67 distinct eligible sections")
    if sections != resource["allowed_sections"] or sections != receipt["sections_requested"]:
        raise ValueError("frozen QC, resource and receipt section orders differ")
    rows = receipt["sections"]
    if len(rows) != 67 or [row["section"] for row in rows] != sections:
        raise ValueError("receipt does not contain exactly the 67 requested sections in order")
    bindings = receipt["source_bindings"]
    if bindings["resource_manifest_sha256"] != resource_sha:
        raise ValueError("resource manifest differs from receipt binding")
    if resource["cohort_qc_sha256"] != qc_sha:
        raise ValueError("frozen QC differs from resource binding")
    catalog_path = root / "manifests/public_data_b11.json"
    catalog_sha = digest(catalog_path)
    if (bindings["input_manifest_sha256"] != catalog_sha or
            bindings["catalog_manifest_sha256"] != catalog_sha or
            qc["catalog_sha256"] != catalog_sha):
        raise ValueError("input/catalog manifest binding differs")
    code_paths = {"encoder_code_sha256": root / "src/frozen_kaiko_encoder.py",
                  "adapter_code_sha256": root / "src/stnet_input.py"}
    for key, path in code_paths.items():
        if digest(path) != bindings[key] or resource["source_sha256"][f"src/{path.name}"] != bindings[key]:
            raise ValueError(f"current source code or resource differs: {key}")
    weight_path = within(root, resource["destination"])
    if (weight_path.stat().st_size != resource["bytes"] or
            digest(weight_path) != resource["expected_weight_local_sha256"] or
            receipt["model"]["weight_local_sha256"] != resource["expected_weight_local_sha256"]):
        raise ValueError("model weight identity differs")
    license_path = weight_path.parent / "LICENSE.original.txt"
    if digest(license_path) != resource["license_sha256"] or receipt["model"]["license_sha256"] != resource["license_sha256"]:
        raise ValueError("model license identity differs")
    if (receipt["model"]["timm_version"] != resource["dependency_artifact"]["version"] or
            receipt["model"]["source_repository_revision"] != resource["source_repository_revision"]):
        raise ValueError("model version differs from resource registration")

    verified = []
    failures = []
    for qc_section, row in zip(eligible, rows, strict=True):
        try:
            verified.append(verify_section(root, qc_section, row, receipt))
        except Exception as exc:
            failures.append({"section": qc_section["section"],
                             "error_type": type(exc).__name__, "message": str(exc)})
    total_bytes = sum(item["output_bytes"] for item in verified)
    if total_bytes > resource["maximum_derived_embedding_bytes"]:
        failures.append({"section": None, "error_type": "ResourceLimit",
                         "message": "derived embedding bytes exceed registered cap"})
    if len(verified) != 67:
        failures.append({"section": None, "error_type": "IncompleteVerification",
                         "message": "fewer than 67 section NPZs passed"})
    return {
        "schema": "virtualst.r0_feature_verification.v1",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_status": "passed" if not failures else "failed",
        "scope": "Independent metadata and embedding verification; no RNA values or model fitting read",
        "receipt_path": "experiments/R0_STNET/encoder_run01.json",
        "receipt_sha256": receipt_sha,
        "receipt_status": receipt["status"],
        "cohort_qc_path": "manifests/r0_cohort_qc.json",
        "cohort_qc_sha256": qc_sha,
        "resource_path": "manifests/r0_encoder_resources.json",
        "resource_sha256": resource_sha,
        "catalog_sha256": catalog_sha,
        "source_code_sha256": bindings,
        "model_weight_local_sha256": resource["expected_weight_local_sha256"],
        "section_count_expected": 67,
        "section_count_verified": len(verified),
        "patient_count_verified": len({item["patient_id"] for item in verified}),
        "spot_count_verified": sum(item["spot_count"] for item in verified),
        "derived_embedding_bytes_verified": total_bytes,
        "derived_embedding_byte_cap": resource["maximum_derived_embedding_bytes"],
        "checks": ["NPZ SHA256 vs completed receipt", "exact QC spot IDs and order",
                   "patient and section identity", "finite float32 N x 768 embeddings",
                   "original XY and grid IDs vs hashed coordinate source CSV",
                   "NPZ/QC/receipt uniform source, model, preprocessing and code provenance",
                   "source file presence and declared sizes", "aggregate derived byte cap"],
        "limitations": ["Raw image/count SHA256 values inherited from previously verified acquisition and QC; not rehashed here",
                        "Feature integrity and provenance do not establish registration accuracy, pretraining nonoverlap, prediction quality or scientific validity"],
        "sections": verified,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", default="experiments/R0_STNET/feature_verification.json")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    report = verify(root)
    destination = root / args.output
    if destination.exists():
        raise FileExistsError(f"verification report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=destination.parent,
                                     prefix=".feature-verification-", suffix=".json", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({key: report[key] for key in (
        "verification_status", "section_count_verified", "patient_count_verified",
        "spot_count_verified", "derived_embedding_bytes_verified", "failures")}))
    return 0 if report["verification_status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
