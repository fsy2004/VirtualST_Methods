"""Read-only processed HER2ST input audit. No model, training or normalization.

This code does not fetch data. Source/permission and download limits are audited
separately. ID rounding is an explicit documented option, never auto-detected.
"""
import argparse
import csv
import datetime as dt
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import json
import math
from pathlib import Path


def verify_file(path, *, expected_bytes, expected_git_blob):
    path = Path(path)
    size = path.stat().st_size
    if size != expected_bytes:
        raise ValueError(f"File size mismatch: {path.name}")
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk); blob.update(chunk)
    if blob.hexdigest() != expected_git_blob:
        raise ValueError(f"Git blob mismatch: {path.name}")
    return {"bytes": size, "sha256": sha.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def audit_counts(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        genes = header[1:]
        if not genes or any(not g for g in genes):
            raise ValueError("Empty gene header")
        if len(set(genes)) != len(genes):
            raise ValueError("Duplicate gene headers")
        seen, ids, zero_lib = set(), [], []
        gene_sum = [0] * len(genes)
        total, nonzero = 0, 0
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Count row width mismatch at line {line}")
            spot = row[0]
            if not spot:
                raise ValueError(f"Empty spot at line {line}")
            if spot in seen:
                raise ValueError(f"Duplicate spot ID: {spot}")
            seen.add(spot); ids.append(spot)
            library = 0
            for j, raw in enumerate(row[1:]):
                try:
                    value = int(raw)
                except ValueError:
                    try:
                        value = Decimal(raw)
                    except InvalidOperation as exc:
                        raise ValueError(f"Invalid count at line {line}, column {j+2}") from exc
                    if not value.is_finite() or value != value.to_integral_value():
                        raise ValueError(f"Invalid count at line {line}, column {j+2}")
                if value < 0:
                    raise ValueError(f"Invalid count at line {line}, column {j+2}")
                value = int(value)
                library += value; gene_sum[j] += value; nonzero += value > 0
            if library == 0:
                zero_lib.append(spot)
            total += library
        if not ids:
            raise ValueError("Empty count matrix")
    return {"spots": len(ids), "genes": len(genes), "spot_ids": ids,
            "gene_ids": genes, "total_counts": total, "nonzero_entries": nonzero,
            "zero_library_spot_ids": zero_lib,
            "all_zero_gene_ids": [g for g, n in zip(genes, gene_sum) if n == 0]}


def audit_positions(path, *, width, height):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        columns = reader.fieldnames
        required = {"x", "y", "pixel_x", "pixel_y"}
        if not columns or len(columns) != len(set(columns)) or not required.issubset(columns):
            raise ValueError("Position columns missing or duplicate")
        records, seen, seen_pixels = [], set(), set()
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Position row width mismatch at line {line}")
            r = {key: float(row[key]) for key in required}
            if not all(math.isfinite(v) for v in r.values()):
                raise ValueError(f"Nonfinite position at line {line}")
            if not (0 <= r["pixel_x"] < width and 0 <= r["pixel_y"] < height):
                raise ValueError(f"Pixel out of bounds at line {line}")
            xy = (r["x"], r["y"])
            if xy in seen:
                raise ValueError(f"Duplicate grid position at line {line}")
            pixel = (r["pixel_x"], r["pixel_y"])
            if pixel in seen_pixels:
                raise ValueError(f"Duplicate pixel position at line {line}")
            seen_pixels.add(pixel)
            seen.add(xy); records.append(r)
        if not records:
            raise ValueError("Empty position table")
    return {"rows": len(records), "columns": columns, "finite_in_bounds": True,
            "count_id_mapping_status": "not_inferred", "_records": records}


def match_spots(count_ids, records, *, rule):
    if rule != "round_half_even_grid_xy":
        raise ValueError("No audited mapping rule selected")
    position_ids = [f'{round(r["x"])}x{round(r["y"])}' for r in records]
    if len(position_ids) != len(set(position_ids)):
        raise ValueError("Mapping creates duplicate spot IDs")
    counts, positions = set(count_ids), set(position_ids)
    return {"rule": rule, "matched_spots": len(counts & positions),
            "counts_without_selected_position": sorted(counts - positions),
            "selected_position_without_counts": sorted(positions - counts),
            "unique_mapping": True,
            "all_selected_spots_have_counts": positions.issubset(counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite previous audit output")
    m = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = {"run_id": m["run_id"], "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "source_commit": m["source_commit"],
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "scope": "single-section data contract, no scientific performance evidence",
              "status": "failed", "files": {}, "errors": []}
    try:
        files = {}
        for item in m["files"]:
            path = Path(item["local_path"])
            files[item["role"]] = path
            result["files"][item["role"]] = verify_file(path, expected_bytes=item["declared_bytes"], expected_git_blob=item["git_blob_sha1"])
        if set(files) != {"counts", "he_image", "positions"} or len(m["files"]) != 3:
            raise ValueError("Manifest must contain exactly three distinct input roles")
        from PIL import Image
        with Image.open(files["he_image"]) as im:
            size, mode, fmt = im.size, im.mode, im.format
            im.verify()
        with Image.open(files["he_image"]) as im:
            im.load()
        result["image"] = {"width": size[0], "height": size[1], "mode": mode, "format": fmt, "decoded": True}
        counts = audit_counts(files["counts"])
        positions = audit_positions(files["positions"], width=size[0], height=size[1])
        result["counts"] = {k: v for k, v in counts.items() if k not in {"spot_ids", "gene_ids"}}
        result["positions"] = {k: v for k, v in positions.items() if not k.startswith("_")}
        result["matching"] = match_spots(counts["spot_ids"], positions["_records"], rule=m["coordinate_id_rule"])
        if not result["matching"]["all_selected_spots_have_counts"]:
            raise ValueError("Selected tissue spot(s) missing expression; preserve mismatch for review")
        result["status"] = "passed_structural_contract_only"
        result["limitations"] = ["No independent registration/pathology validation", "No patient-generalization test", "No model or performance endpoint", "No filtering, normalization or imputation performed"]
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": result["run_id"], "status": result["status"], "errors": result["errors"]}))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
