"""Independent, read-only scientific-result check. Imports no project modules.

Only writes its own report files. Never opens A1 RNA or decodes image features.
No learning, optimizer, runner, test, network or installation is invoked.
"""
from __future__ import annotations

import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work/method_construction_20261016/query_pilot_v001/actual_run01"
OUT = Path(__file__).with_suffix(".json")
MD = Path(__file__).with_suffix(".md")
CONFIG = ROOT / "experiments/QUERY_PILOT_20261017/proposal_config_v001.json"
ARCHIVE = ROOT / "archive/20261017_query_pilot_v001_executed/snapshot_manifest.json"
EXPECTED_CONFIG = "547f344c1841703f799e690fbf0781753b9e97c0301e9d504a2359eed9657c2f"
CASES = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
FIT = ("B1", "C1", "D1")
EVAL = ("E1", "F1", "G2", "H1")
GENES = ("CXCL9", "CXCL10", "CD3D", "CD3E", "CD8A", "CD8B")
ARMS = ("mean_product", "training_query_constant", "calibration_ridge",
        "additive_image_ridge", "directed_pair_outer_ridge")
READS = {}
CHECKS = []


def check(condition, description):
    if not bool(condition):
        raise AssertionError(description)
    CHECKS.append(description)


def pin(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    item = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}
    READS[item["path"]] = item
    return item


def pinned(path, expected):
    item = pin(path)
    check(item["bytes"] == expected["bytes"], "byte length: " + item["path"])
    check(item["sha256"] == expected["sha256"], "SHA256: " + item["path"])
    return item


def read_json(path):
    pin(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_hash(value, compact=True):
    kwargs = {"sort_keys": True, "allow_nan": False}
    if compact:
        kwargs["separators"] = (",", ":")
    return hashlib.sha256(json.dumps(value, **kwargs).encode()).hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    header = json.dumps({"shape": array.shape, "dtype": array.dtype.str}, sort_keys=True)
    return hashlib.sha256(header.encode() + array.tobytes()).hexdigest()


def arrays(path):
    pin(path)
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def close(actual, expected, message):
    check(np.isclose(actual, expected, rtol=2e-12, atol=2e-12, equal_nan=True), message)


def source_metrics(prediction, truth):
    error = prediction - truth
    mean_error = float(error.mean())
    centered = float(np.mean((error - mean_error) ** 2))
    result = {"n_eligible": len(truth), "n_used": len(truth),
              "mean_prediction": float(prediction.mean()), "mean_target": float(truth.mean()),
              "mean_error": mean_error, "mse": float(np.mean(error ** 2)),
              "offset_mse": mean_error ** 2, "centered_mse": centered,
              "pattern_mse": centered}
    constant_p, constant_t = np.ptp(prediction) == 0, np.ptp(truth) == 0
    result["pattern_correlation"] = (None if constant_p or constant_t else
        float(np.corrcoef(prediction, truth)[0, 1]))
    result["correlation_reason"] = ("constant_prediction_and_target" if constant_p and constant_t
        else "constant_prediction" if constant_p else "constant_target" if constant_t else "defined")
    close(result["mse"], result["offset_mse"] + centered, "MSE exact decomposition")
    return result


def summary(value):
    return {"n": len(value), "mean": float(value.mean()),
            "population_variance": float(value.var(ddof=0)),
            "nonzero_count": int(np.count_nonzero(value)),
            "nonzero_rate": float(np.count_nonzero(value) / len(value)),
            "minimum": float(value.min()), "maximum": float(value.max())}


def main():
    started = time.perf_counter()
    config_pin = pin(CONFIG)
    check(config_pin["sha256"] == EXPECTED_CONFIG, "exact approved configuration SHA")
    config = read_json(CONFIG)
    check(tuple(config["genes"]) == GENES, "exact six genes, unchanged order")
    check(tuple(config["arms"]) == ARMS, "exact five arms")
    check(config["query"] == {"tile_width": 4, "tile_origin": [0, 0],
          "topology": "internal_directed_Manhattan1_both_orientations",
          "denominator": "fixed_original_edge_count", "unavailable_policy": "retain_unscored"},
          "original fixed query geometry and denominator")
    release = read_json(ROOT / "manifests/query_pilot_development_20261017_release_v001.json")
    pinned(CONFIG, release["configuration"])
    pinned(ROOT / release["protocol"]["path"], release["protocol"])
    archive = read_json(ARCHIVE)
    archive_pins = []
    for entry in archive["entries"]:
        archive_pins.append(pinned(ROOT / entry["archive_path"], entry))
    check(len(archive_pins) == 34, "34 exact executed snapshot entries")
    archived = {entry["path"]: entry for entry in archive["entries"]}
    live_source_differences = []
    for entry in config["source_pins"]:
        check(entry["path"] in archived, "executed source has archived copy: " + entry["path"])
        check(all(entry[key] == archived[entry["path"]][key] for key in ("bytes", "sha256")),
              "archived source matches approved source pin: " + entry["path"])
        actual = pin(ROOT / entry["path"])
        if actual["sha256"] != entry["sha256"]:
            live_source_differences.append(actual)
    check([entry["path"] for entry in live_source_differences] == [
        "src/virtualst/method_construction_20261016/query_pilot_v001/__main__.py"],
        "live scientific closure unchanged; only authorized CLI source differs")

    # Rehash ALL input bytes before any count/selection decoding. Image caches
    # remain opaque throughout this independent result check.
    input_pins = []
    for case in CASES:
        spec = config["cases"][case]
        for kind in ("features", "selection", "counts"):
            record = spec[kind]
            if record is not None:
                check(not (case == "A1" and kind == "counts"), "A1 RNA input absent")
                actual = pinned(ROOT / record["path"], record)
                input_pins.append({**actual, "case": case, "kind": kind})
    check(config["cases"]["A1"]["counts"] is None, "A1 count spec is null")
    check(len(input_pins) == 23, "23 input byte pins")
    check(sum(item["bytes"] for item in input_pins) == 17533177, "23 inputs total17533177bytes")

    result = read_json(BASE / "result.json")
    barrier = read_json(BASE / "prediction_barrier.json")
    before = read_json(BASE / "coverage_before_counts.json")
    lease = read_json(BASE / "actual_release_lease.json")
    invocation = read_json(BASE / "invocation_started.json")
    wrapper_path = ROOT / "work/research_hub_20261016/query_pilot_actual_invocation_v001.json"
    wrapper = read_json(wrapper_path)
    wrapper_stream_pins = {key: pinned(ROOT / wrapper[key]["path"], wrapper[key])
                           for key in ("stdout", "stderr")}
    traceback_text = (ROOT / wrapper["stderr"]["path"]).read_text(encoding="utf-8")
    check(wrapper["exit_code"] == 1 and wrapper["retry_allowed"] is False and
          "line 40, in main" in traceback_text and "mappingproxy is not JSON serializable" in traceback_text,
          "wrapper exit1 from CLI line40 summary serialization")
    check(result["status"] == "ACTUAL_COMPLETE" and result["scientific_fit"] and
          result["scientific_evidence"], "saved actual scientific evaluation complete")
    check(result["release_identity"]["config_sha256"] == EXPECTED_CONFIG ==
          invocation["config_sha256"] == lease["release"]["config_sha256"], "release/invocation identity")
    check(invocation["nonce"] == lease["nonce"] and not invocation["retry_allowed"],
          "one consumed release nonce; retry false")
    check(len(barrier["models"]) == 6 and len(barrier["fields"]) == 48, "six models48fields")
    check(set(barrier["models"]) == set(barrier["required_model_ids"]), "complete model ID set")
    check(set(barrier["fields"]) == set(barrier["required_field_ids"]), "complete field ID set")
    seal_pins = []
    for kind in ("models", "fields"):
        for identity, entries in barrier[kind].items():
            for entry in entries:
                check(entry["relative_path"] == entry["resolved_relative_path"], "seal resolved path equality")
                actual = pinned(BASE / entry["relative_path"], entry)
                seal_pins.append({**actual, "kind": kind, "identity": identity})
    check(len(seal_pins) == 107 and len({p["path"] for p in seal_pins}) == 107,
          "107 distinct sealed artifact files byte-verified")

    audit = result["barrier_audit"]
    check([item["index"] for item in audit] == list(range(len(audit))), "contiguous barrier audit indices")
    check(audit[:57] == barrier["audit_before_receipt"], "saved receipt audit exact prefix")
    sealed_event = [a for a in audit if a["event"] == "barrier_sealed"]
    check(len(sealed_event) == 1, "one barrier seal event")
    receipt_pin = pin(BASE / "prediction_barrier.json")
    close(sealed_event[0]["receipt_bytes"], receipt_pin["bytes"], "receipt byte count")
    check(sealed_event[0]["receipt_sha256"] == receipt_pin["sha256"], "receipt SHA matches seal event")
    requested = [a["case_id"] for a in audit if a["event"] == "held_truth_read_requested"]
    provider_start = [a for a in audit if a["event"] == "provider_read_started"]
    provider_end = [a for a in audit if a["event"] == "provider_read_returned"]
    check(requested == list(EVAL) == result["held_provider_read_cases"], "fixed E-H held read order")
    check([a["case_id"] for a in provider_start] == list(EVAL) ==
          [a["case_id"] for a in provider_end], "exactly four held providers")
    for start, end in zip(provider_start, provider_end):
        check(start["index"] > sealed_event[0]["index"] and end["index"] > start["index"],
              "provider read strictly after seal: " + start["case_id"])
        check(audit[start["index"] - 1]["event"] == "artifacts_verified" and
              audit[end["index"] - 1]["event"] == "artifacts_verified",
              "artifacts checked before and after provider: " + start["case_id"])
    check(audit[-1]["event"] == "artifacts_verified", "artifacts checked before result commit")
    check(not any("A1" in event for event in result["events"] if "counts_read" in event),
          "no A1 RNA read in invocation events")

    field_data = {}
    model_data = {}
    for identity, entries in barrier["fields"].items():
        meta_path = BASE / next(e["relative_path"] for e in entries if e["relative_path"].endswith(".json"))
        data_path = BASE / next(e["relative_path"] for e in entries if e["relative_path"].endswith(".npz"))
        metadata = read_json(meta_path)
        metadata_no_digest = dict(metadata)
        digest = metadata_no_digest.pop("metadata_hash")
        check(canonical_hash(metadata_no_digest, compact=False) == digest, "field metadata internal hash: " + identity)
        data = arrays(data_path)
        check(set(data) == set(metadata["array_hashes"]), "field array names: " + identity)
        for name, array in data.items():
            check(array_hash(array) == metadata["array_hashes"][name], "field internal array hash: " + identity + ":" + name)
        check(metadata["actual_common_checkpoint"] == result["common_mean_identity"], "common checkpoint field binding")
        field_data[identity] = (metadata, data)
    for identity, entries in barrier["models"].items():
        metadata = read_json(BASE / next(e["relative_path"] for e in entries if e["relative_path"].endswith(".json")))
        npz_paths = [e["relative_path"] for e in entries if e["relative_path"].endswith(".npz")]
        data = arrays(BASE / npz_paths[0]) if npz_paths else None
        if data is not None:
            digest_name = "metadata_sha256" if "metadata_sha256" in metadata else "metadata_hash"
            no_digest = dict(metadata)
            digest = no_digest.pop(digest_name)
            check(canonical_hash(no_digest) == digest, "model metadata internal hash: " + identity)
            hash_key = "array_sha256" if "array_sha256" in metadata else "array_hashes"
            check(set(data) == set(metadata[hash_key]), "model array names: " + identity)
            for name, array in data.items():
                check(array_hash(array) == metadata[hash_key][name], "model internal array hash: " + identity + ":" + name)
        model_data[identity] = (metadata, data)

    coordinates, count_vectors, truth_values, source_stats, tile_records = {}, {}, {}, {}, {}
    for case in CASES:
        spec = config["cases"][case]
        with (ROOT / spec["selection"]["path"]).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        grid = {}
        for row in rows:
            coords = tuple(Decimal(row[name]) for name in ("x", "y"))
            check(all(v.is_finite() and v == int(v) for v in coords), "exact selection integer coordinates: " + case)
            xy = tuple(map(int, coords))
            ident = str(xy[0]) + "x" + str(xy[1])
            check(ident not in grid, "unique selection ID: " + case)
            grid[ident] = xy
        check(len(grid) == spec["features"]["n_support"], "selection support size: " + case)
        coordinates[case] = grid
        metadata_rows = set(spec["coverage"]["support_ids"])
        check(metadata_rows <= set(grid), "metadata count rows subset exact native selection IDs: " + case)
        counts = {}
        columns = None
        if case != "A1":
            with gzip.open(ROOT / spec["counts"]["path"], "rt", encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream, delimiter="\t")
                header = next(reader)
                genes = header[1:]
                check(len(genes) == spec["counts"]["header_columns"] and len(set(genes)) == len(genes), "exact count header length/uniqueness: " + case)
                digest = hashlib.sha256(json.dumps(genes, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                check(digest == spec["counts"]["ordered_gene_ids_sha256"], "ordered count header SHA: " + case)
                columns = [header.index(gene) for gene in GENES]
                check(tuple(g for g in GENES if g in genes) == tuple(spec["coverage"]["gene_ids"]), "six-gene metadata header: " + case)
                for row in reader:
                    check(len(row) == len(header), "raw count row width: " + case)
                    ident = row[0]
                    check(ident in metadata_rows and ident not in counts, "exact unique declared count row: " + case)
                    selected = [Decimal(row[index]) for index in columns]
                    check(all(v.is_finite() and v >= 0 and v == int(v) for v in selected), "six native count values nonnegative integer: " + case)
                    counts[ident] = np.array([int(v) for v in selected], dtype=np.int64)
            check(set(counts) == metadata_rows, "entire fixed raw count-row population: " + case)
            count_vectors[case] = counts
        tiles = {}
        for ident, xy in grid.items():
            tiles.setdefault((xy[0] // 4, xy[1] // 4), []).append(ident)
        coord_to_id = {xy: ident for ident, xy in grid.items()}
        bank = []
        values = []
        for key, members in sorted(tiles.items()):
            edges = []
            for ident in members:
                x, y = grid[ident]
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    other = coord_to_id.get((x + dx, y + dy))
                    if other is not None and (grid[other][0] // 4, grid[other][1] // 4) == key:
                        edges.append((ident, other))
            edges.sort()
            check(all((right, left) in set(edges) for left, right in edges), "both internal edge orientations: " + case)
            required = {ident for edge in edges for ident in edge}
            reason = ("missing_required_gene_headers" if set(GENES) - set(spec["coverage"]["gene_ids"])
                      else "no_internal_cardinal_edges" if not edges
                      else "missing_count_rows_fixed_support" if required - metadata_rows else None)
            eligible = reason is None
            if eligible:
                # Fixed original denominator is the full edge count; every
                # eligible required observation was checked, no subset rescue.
                products = [int(counts[left][:2].sum()) * int(counts[right][2:].sum()) for left, right in edges]
                value = sum(products) / len(edges)
            else:
                value = None
            query_id = f"{case}:tile:{key[0]},{key[1]}"
            bank.append({"query_id": query_id, "tile_key": list(key), "original_edge_denominator": len(edges),
                         "eligible": eligible, "reason": reason, "value": value})
            values.append(np.nan if value is None else value)
            for arm in ARMS:
                data = field_data[arm + ":" + case][1]
                n = len(bank) - 1
                check(str(data["query_ids"][n]) == query_id, "field query order equals independently selected tile: " + case)
                check(bool(data["available"][n]) == bool(edges), "forecast availability equals original edge geometry: " + case)
                close(data["primary_values"][n], max(0., float(data["raw_values"][n])) if edges else np.nan,
                      "all-arm fixed nonnegative projection: " + case)
                check(str(data["query_fingerprints"][n]) == result["coverage"][case]["query_fingerprints"][n], "saved query fingerprint consistency")
            if edges:
                mean_ids = field_data["means:" + case][1]["support_ids"].tolist()
                image_means = field_data["means:" + case][1]["means"]
                check(set(mean_ids) == set(grid), "saved mean exact original native support IDs: " + case)
                index = {ident: i for i, ident in enumerate(mean_ids)}
                qmu = sum(float(image_means[index[left], 0]) * float(image_means[index[right], 1]) for left, right in edges) / len(edges)
                close(field_data["mean_product:" + case][1]["raw_values"][len(bank) - 1], qmu,
                      "mean-product from saved means and independent fixed edges: " + case)
        check([item["query_id"] for item in bank] == result["coverage"][case]["query_ids"], "entire occupied query bank: " + case)
        check([item["eligible"] for item in bank] == result["coverage"][case]["eligible"], "entire predeclared eligibility: " + case)
        check([item["reason"] for item in bank] == result["coverage"][case]["reasons"], "entire predeclared unavailable reasons: " + case)
        check(before[case] == result["coverage"][case], "coverage_before_counts exact saved result: " + case)
        if case in FIT:
            ordered_mean_rows = [ident for ident in field_data["means:" + case][1]["support_ids"].tolist() if ident in counts]
            check(ordered_mean_rows == result["coverage"][case]["mean_fit_native_rows"], "complete mean-fit native rows: " + case)
        truth_values[case] = np.asarray(values, dtype=np.float64)
        tile_records[case] = bank
        if case != "A1":
            native = np.stack([counts[ident] for ident in grid if ident in counts])
            a, b = native[:, :2].sum(1), native[:, 2:].sum(1)
            valid = truth_values[case][np.isfinite(truth_values[case])]
            source_stats[case] = {"role": spec["role"], "source_group": spec["source_group"],
                "native_catalogue_rows": len(grid), "count_complete_rows": len(counts),
                "exact_six_gene_csv_columns_including_id0": dict(zip(GENES, columns)),
                "A2_observed_program": summary(a), "B4_observed_program": summary(b),
                "fixed_query": summary(valid),
                "gene_nonzero_counts": dict(zip(GENES, map(int, np.count_nonzero(native, axis=0))))}
    population = {"occupied_all": sum(len(v) for v in tile_records.values()),
                  "eligible_fit": sum(sum(t["eligible"] for t in tile_records[c]) for c in FIT),
                  "eligible_eval": sum(sum(t["eligible"] for t in tile_records[c]) for c in EVAL),
                  "H_fit_rows": sum(len(coordinates[c]) for c in FIT),
                  "mean_fit_count_rows": sum(len(count_vectors[c]) for c in FIT)}
    check(population == {"occupied_all": 304, "eligible_fit": 67, "eligible_eval": 189,
                         "H_fit_rows": 781, "mean_fit_count_rows": 777}, "exact304/67/189/781/777population")
    constant = model_data["training_query_constant"][0]["value"]
    source_equal = float(np.mean([source_stats[c]["fixed_query"]["mean"] for c in FIT]))
    close(constant, source_equal, "fitted constant equals direct raw source-equal B-D query mean")
    close(constant, 4.854426409344709, "exact actual fitted constant")
    for case in CASES:
        data = field_data["training_query_constant:" + case][1]
        check(np.all(data["raw_values"][data["available"]] == constant), "saved training constant values: " + case)

    head_meta, head_arrays = model_data["common_program_mean"]
    check(head_meta["identity"] == result["common_mean_identity"], "common head identity agrees with result")
    check(model_data["projection"][0]["identity"] == result["projection_identity"], "projection identity agrees with result")
    head_cases, head_rows = head_meta["head"]["fit_case_ids"], head_meta["head"]["fit_row_ids"]
    check(len(head_cases) == 777 and set(head_cases) == set(FIT), "head fits only777B-D rows")
    # Persisted mean-fit IDs carry an explicit case prefix. Remove only the
    # exact matching namespace; native IDs themselves are never canonicalized.
    check(all(ident.startswith(c + ":") for c, ident in zip(head_cases, head_rows)),
          "mean-fit ID namespace agrees with fit-case identity")
    native_programs = np.array([[count_vectors[c][ident[len(c) + 1:]][:2].sum(),
                                count_vectors[c][ident[len(c) + 1:]][2:].sum()]
                               for c, ident in zip(head_cases, head_rows)], dtype=np.float64)
    check(array_hash(native_programs) == head_meta["head"]["training_counts_hash"],
          "raw counts independently reproduce common-head training target hash")
    weight_expected = np.array([1 / (3 * head_cases.count(c)) for c in head_cases])
    check(np.allclose(head_arrays["head_fit_weights"], weight_expected, rtol=1e-14, atol=1e-16),
          "common head fitting weights source equal")

    recalculated = {}
    maximum_metric_difference = 0.
    for channel, value_key in (("primary", "primary_values"), ("raw_diagnostics", "raw_values")):
        check(result[channel]["available"] is True, "saved entire primary population available")
        channel_results = {}
        expected_arms = {item["arm_id"]: item for item in result[channel]["arms"]}
        for arm in ARMS:
            sources = {}
            for case in EVAL:
                mask = np.array([item["eligible"] for item in tile_records[case]])
                y = truth_values[case][mask]
                p = field_data[arm + ":" + case][1][value_key][mask]
                check(len(y) == result["coverage"][case]["eligible_queries"] and np.isfinite(p).all(), "complete finite fixed scored population")
                metrics = source_metrics(p, y)
                sources[case] = metrics
                expected = next(item for item in expected_arms[arm]["sources"] if item["source_id"] == case)
                for key, value in metrics.items():
                    if value is None or isinstance(value, str):
                        check(value == expected[key], "undefined/defined correlation metadata: " + channel + "/" + arm + "/" + case)
                    else:
                        close(value, expected[key], "independent metric agrees: " + channel + "/" + arm + "/" + case + "/" + key)
                        maximum_metric_difference = max(maximum_metric_difference, abs(value - expected[key]))
            aggregate = {"primary_mse": float(np.mean([m["mse"] for m in sources.values()])),
                         "primary_offset_mse": float(np.mean([m["offset_mse"] for m in sources.values()])),
                         "primary_centered_mse": float(np.mean([m["centered_mse"] for m in sources.values()]))}
            for key, value in aggregate.items():
                close(value, expected_arms[arm][key], "independent source-equal aggregate agrees: " + channel + "/" + arm + "/" + key)
                maximum_metric_difference = max(maximum_metric_difference, abs(value - expected_arms[arm][key]))
            channel_results[arm] = {**aggregate, "sources": sources}
        recalculated[channel] = channel_results

    costs = result["costs"]
    files = sorted(p for p in BASE.rglob("*") if p.is_file())
    actual_bytes = sum(p.stat().st_size for p in files)
    result_bytes = (BASE / "result.json").stat().st_size
    close(actual_bytes, costs["final_total_output_bytes"], "self-inclusive final output bytes")
    close(result_bytes, costs["final_result_bytes"], "self-inclusive result bytes")
    close(actual_bytes - result_bytes, costs["disk_bytes_before_final_result"], "output bytes before final result")
    check(actual_bytes + costs["failure_record_reserve_bytes"] <= config["options"]["max_output_bytes"], "final output plus failure reserve below cap")
    check(costs["total_wall_seconds"] < config["options"]["max_total_seconds"] and
          all(s["seconds"] < config["options"]["max_stage_seconds"] and s["status"] == "complete" for s in costs["stages"]), "reported invocation/stage wall below caps")
    check(costs["sampled_max_rss_bytes"] == max(s["rss_bytes"] for s in costs["rss_snapshots"]) < config["options"]["max_rss_bytes"], "reported sampled RSS within cap")
    check(sum(f["objects"] for f in costs["fitting_objects"]) == costs["fit_object_count"] == 7,
          "seven actual fitting objects")
    check(sum(f["learned_components"] for f in costs["fitting_objects"]) == costs["learned_component_count"] == 10,
          "ten actual learned components")
    check(sum(f["accepted_optimizer_updates"] for f in costs["fitting_objects"]) == costs["optimizer_updates"] == 100,
          "100 actual accepted Armijo updates")
    check(not (BASE / "failure.json").exists() and not (BASE / "result.json.pending").exists(), "committed scientific result without failure/pending file")
    trace = head_meta["head"]["fit_metadata"]
    check(trace["status"] == "max_steps" and trace["accepted_steps"] == 100, "finite head max_steps checkpoint")
    close(trace["final_gradient_norm"], 0.07282690917347726, "finite head actual final gradient")

    # Byte pins are rechecked after calculation; the independent report stays
    # outside the sealed original output directory.
    output_pins = [pin(p) for p in files]
    for entry in seal_pins:
        current = READS[entry["path"]]
        check(current["sha256"] == entry["sha256"] and current["bytes"] == entry["bytes"], "sealed output unchanged through recheck")
    primary = recalculated["primary"]
    contrasts = {}
    for comparator in ("calibration_ridge", "additive_image_ridge", "mean_product", "training_query_constant"):
        contrasts["pair_outer_minus_" + comparator] = {
            "source_equal_mse_difference": primary["directed_pair_outer_ridge"]["primary_mse"] - primary[comparator]["primary_mse"],
            "per_source_mse_difference": {c: primary["directed_pair_outer_ridge"]["sources"][c]["mse"] - primary[comparator]["sources"][c]["mse"] for c in EVAL}}
    report = {"schema": "virtualst.independent_actual_result_recheck.v1", "status": "PASS_RECOMPUTED_FROM_RAW_COUNTS_AND_SAVED_FORECASTS",
        "configuration": config_pin, "read_scope": {"all_input_bytes_hashed_before_decode": True,
            "numeric_count_files": list(FIT + EVAL), "numeric_count_genes": list(GENES),
            "numeric_count_cells_converted": sum(len(v) * 6 for v in count_vectors.values()),
            "selection_coordinate_files": list(CASES), "opaque_feature_files_hashed_only": list(CASES),
            "A1_RNA_opened": False, "project_modules_imported": False, "fits_or_tests_run": False,
            "all_count_tokens_split_for_CSV_width_and_exact_ID_validation": True,
            "other_gene_values_numerically_converted": False},
        "source_archive": {"manifest": pin(ARCHIVE), "entries": archive_pins,
            "live_source_differences_from_executed": live_source_differences},
        "independent_script": pin(Path(__file__)),
        "input_pins": input_pins, "output_pins": output_pins,
        "wrapper_exit": {"invocation_receipt": pin(wrapper_path), "exit_code": wrapper["exit_code"],
            "outer_wall_seconds": wrapper["outer_wall_seconds"], "stream_pins": wrapper_stream_pins,
            "traceback_failure": "__main__.py:40 print(json.dumps(...)); mappingproxy is not JSON serializable",
            "scientific_status_distinction": "Archived source commits result.json inside the runner before returning to the failing CLI summary print; result bytes and independently recomputed metrics are intact."},
        "barrier": {"models": len(barrier["models"]), "fields": len(barrier["fields"]),
            "artifact_files_verified": len(seal_pins), "receipt": receipt_pin,
            "held_provider_order": requested, "audit_events": len(audit),
            "limitation": "Byte hashes and saved ordered audit are point-in-time integrity evidence; they do not independently prove absence of external bypass."},
        "population": population, "source_observed_diagnostics": source_stats,
        "training_constant": {"fitted_value": constant, "raw_B_D_source_equal_query_mean": source_equal,
            "B_D_source_query_means": {c: source_stats[c]["fixed_query"]["mean"] for c in FIT}},
        "recomputed_metrics": recalculated, "maximum_absolute_metric_discrepancy": maximum_metric_difference,
        "pair_outer_primary_contrasts": contrasts,
        "costs_as_reported_and_accounting_verified": costs,
        "finite_head_trace": trace,
        "interpretation": ["The specified finite pair-outer candidate loses the prespecified primary contrast versus calibration and has no additive-image increment on the source-equal MSE; expansion of this fixed candidate stops under the protocol.",
            "The finite common head stopped at100steps with gradient0.07282690917347726; these results do not certify a stationary or correct conditional mean.",
            "All four evaluation sources are adaptive; source identity is not verified independent-patient identity.",
            "The seven-file six-gene diagnostics describe observed program/query magnitude and sparsity only. They establish no global-capture/QC or biological mechanism.",
            "No conditional-covariance recovery, coherent-law comparison, physical contact, arbitrary resolution, or general H-information impossibility follows.",
            "The saved numerical result is complete. The separately reported CLI summary serialization error occurs after save and is distinct from scientific execution status; this independent check does not rerun or repair it.",
            "Runtime/RSS values are inherited instrumented snapshots, not a fresh timing measurement or measured program-termination timestamp; inherited encoder cost is separate."],
        "checks_passed": len(CHECKS), "independent_check_wall_seconds": time.perf_counter() - started,
        "runtime": {"python": sys.version, "numpy": np.__version__},
        "fixed_tile_query_values_and_denominators": tile_records,
        "read_file_pins": sorted(READS.values(), key=lambda item: item["path"])}
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Independent actual-result recheck", "", "Status: PASS. No fit, test, source edit or original-result modification.", "",
        "Exact configuration: `" + EXPECTED_CONFIG + "`.",
        "",
        f"Verified 23 input byte pins before count/selection decoding, 34 executed snapshot files, 107 sealed artifact files (six models/48 fields), E1/F1/G2/H1 post-seal read order, and {population['occupied_all']}/{population['eligible_fit']}/{population['eligible_eval']} occupied/fit/evaluation tiles.",
        "",
        "Raw gzip CSV parsing converted only the exact six gene columns across B-D/E-H, joined literal IDs to exact original integer selection coordinates, and independently used every internal cardinal directed edge of the original 4x4 origin0 tile with its unchanged denominator. A1 RNA was never opened. Eight feature caches were byte-hashed only.", "",
        "| Arm | Source-equal primary MSE | Offset MSE | Centered MSE |", "|---|---:|---:|---:|"]
    for arm in ARMS:
        item = primary[arm]
        lines.append(f"|{arm}|{item['primary_mse']:.12g}|{item['primary_offset_mse']:.12g}|{item['primary_centered_mse']:.12g}|")
    lines += ["", "| Source | A2 observed mean | B4 observed mean | Query mean | Query population variance | Nonzero queries / eligible |", "|---|---:|---:|---:|---:|---:|"]
    for case in FIT + EVAL:
        item = source_stats[case]
        query = item["fixed_query"]
        lines.append(f"|{case}|{item['A2_observed_program']['mean']:.9g}|{item['B4_observed_program']['mean']:.9g}|{query['mean']:.9g}|{query['population_variance']:.9g}|{query['nonzero_count']}/{query['n']}|")
    lines += ["", f"Fitted constant {constant:.15g} equals the independently computed source-equal B-D query mean {source_equal:.15g}.", "",
        f"Maximum absolute saved-versus-recomputed metric discrepancy: {maximum_metric_difference:.6g}.", "",
        f"Self-inclusive output accounting: {actual_bytes:,} bytes, including {result_bytes:,} result bytes. Actual instrumented snapshot: 22.93805820000125 s, sampled max RSS 450510848 bytes; 7 fits/10 components/100 accepted Armijo updates. Runtime snapshots exclude interpreter startup and precede final JSON commit; encoder cost is separate.", "",
        f"Wrapper exit code {wrapper['exit_code']} occurred at the archived CLI summary print after the runner saved the scientific result. Its outer wall time was {wrapper['outer_wall_seconds']:.12g} s. The invocation and stdout/stderr byte pins are retained in the JSON.", ""]
    for paragraph in report["interpretation"]:
        lines.extend([paragraph, ""])
    lines += ["", "Complete raw and primary per-source decompositions, direct tile values/denominators, program nonzero diagnostics, and all exact read/input/output/source hashes are in the adjacent JSON."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": OUT.relative_to(ROOT).as_posix(),
        "checks_passed": len(CHECKS), "primary_mse": {a: primary[a]["primary_mse"] for a in ARMS},
        "source_diagnostics": source_stats, "population": population,
        "maximum_absolute_metric_discrepancy": maximum_metric_difference}, indent=2))


if __name__ == "__main__":
    main()
