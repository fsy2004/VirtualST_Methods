"""Independent, post-completion arithmetic check; never fit or resume a run.

Import is inert. Only main() checks the actual disk run, and its first two reads
are the terminal process receipt and completed result JSON. NumPy, raw counts
and every numeric archive are unavailable until that completion gate succeeds.
No VirtualST module is imported or called by this independent implementation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile


REPOSITORY = Path(__file__).resolve().parents[2]
CONFIG_SHA = "0d2a9dfdd62295b4722822038cba01e7012a4226d91dc5cd187ded4fffee3f04"
CARD_SHA = "564bbc2fcee48e6096e5d2d420503248a51f49d071fc8502fce3e219714502b5"
CONFIG_PATH = "experiments/QUERY_JOINT_DESIGN_20261017/actual_config_v001.json"
CARD_PATH = "protocols/QUERY_JOINT_DESIGN_FALSIFIER_20261017_v001.md"
RUN_PATH = "work/method_construction_20261016/query_joint_design_v001/actual_run01"
PROCESS_PATH = "work/research_hub_20261016/joint_actual01_process.json"
CHECK_PATH = "experiments/QUERY_JOINT_DESIGN_20261017/independent_check_v001.json"
ALL_CASES = ("A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1")
FIT_CASES = ("B1", "C1", "D1")
EVAL_CASES = ("E1", "F1", "G2", "H1")
GENES = ("CXCL9", "CXCL10", "CD3D", "CD3E", "CD8A", "CD8B")
ARMS = ("reference_molecular", "diagonal_joint_molecular", "full_joint_molecular",
        "full_joint_direct", "packet_assisted_own", "padded_assisted_own",
        "packet_molecular", "padded_molecular")
MODELS = ("projection", "edge_scaler", "packet_helper", "padded_rb_helper",
          "moment_B1", "moment_C1", "moment_D1", "joint_direct")
PREDICTION_STATUS = "ALL_JOINT_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION"
NATIVE = re.compile(r"(-?(?:0|[1-9][0-9]*))x(-?(?:0|[1-9][0-9]*))\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path, cap=32 * 1024**2):
    require(path.is_file() and 0 < path.stat().st_size <= cap, "Missing/oversized JSON: " + str(path))
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, "Duplicate JSON key")
            out[key] = value
        return out
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def contained(root, relative):
    pure = PurePosixPath(relative)
    require(isinstance(relative, str) and not pure.is_absolute() and "\\" not in relative
            and ":" not in relative and pure.as_posix() == relative
            and all(p not in (".", "..") for p in pure.parts), "Noncanonical relative path")
    path = root.joinpath(*pure.parts)
    require(path.resolve().is_relative_to(root.resolve()), "Path escaped declared root")
    return path


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def verify_pin(root, record):
    path = contained(root, record.get("relative_path", record.get("path")))
    require(path.is_file() and path.stat().st_size == record["bytes"], "Pinned byte count changed: " + str(path))
    require(digest(path) == record["sha256"], "Pinned SHA changed: " + str(path))
    return path


def completion_gate(root):
    """Must precede even importing NumPy or reading any actual numeric archive."""
    process = json_file(root / PROCESS_PATH, 1024**2)
    require(type(process.get("exit_code")) is int and process["exit_code"] == 0,
            "Process is not terminal-success; numeric verification forbidden")
    if "config_sha256" in process:
        require(process["config_sha256"] == CONFIG_SHA, "Process config binding changed")
    result = json_file(root / RUN_PATH / "result.json")
    require(result.get("status") == "JOINT_ACTUAL_COMPLETE"
            and result.get("scientific_evidence") is True
            and result.get("execution_kind") == "actual_scientific"
            and result.get("release_identity", {}).get("config_sha256") == CONFIG_SHA,
            "No exact completed scientific result; numeric verification forbidden")
    return process, result


def numeric_archive(path, names=None, cap=64 * 1024**2):
    import numpy as np
    require(path.is_file() and path.stat().st_size <= cap, "Numeric archive byte cap exceeded")
    with zipfile.ZipFile(path) as stream:
        members = stream.infolist()
        require(len({m.filename for m in members}) == len(members)
                and sum(m.file_size for m in members) <= cap, "Expanded archive cap/uniqueness failed")
    with np.load(path, allow_pickle=False, max_header_size=16384) as stream:
        if names is not None:
            require(set(stream.files) == set(names), "Unexpected numeric array names")
        values = {key: stream[key] for key in stream.files}
    for value in values.values():
        require(value.dtype.kind in "biuf" and np.isfinite(value).all(), "Nonfinite/nonnumeric numeric archive")
    return values


def native_coordinates(ids):
    result = []
    require(len(ids) == len(set(ids)), "Repeated original native ID")
    for ident in ids:
        match = NATIVE.fullmatch(ident)
        require(match is not None, "Noncanonical original native ID")
        result.append(tuple(map(int, match.groups())))
    return tuple(result)


def enumerate_population(metadata):
    """Derive legal states and flat ordering without the original compiler."""
    import numpy as np
    ids = tuple(metadata["support_ids"])
    xy = native_coordinates(ids)
    require(tuple(map(tuple, metadata["native_grid_xy"])) == xy, "Native ID/grid mismatch")
    require(0 < len(ids) <= 16 and len({(x // 4, y // 4) for x, y in xy}) == 1,
            "Population escaped its original 4x4 tile")
    positions = dict(zip(ids, xy))
    edges = tuple((a, b) for a, b in combinations(sorted(ids), 2)
                  if sum(abs(x - y) for x, y in zip(positions[a], positions[b])) == 1)
    require(edges and tuple(map(tuple, metadata["edge_ids"])) == edges, "Original cardinal edge graph/order changed")
    active = tuple(sorted({v for edge in edges for v in edge}))
    budget = min(4, len(active))
    states, edge_lists = [], []
    for vertices in combinations(active, budget):
        chosen = set(vertices)
        induced = tuple(i for i, edge in enumerate(edges) if set(edge) <= chosen)
        if induced:
            states.append(vertices)
            edge_lists.append(induced)
    offsets = np.asarray([0] + list(__import__("itertools").accumulate(map(len, edge_lists))), dtype=np.int64)
    state_indices = np.repeat(np.arange(len(states)), np.diff(offsets))
    edge_indices = np.asarray([e for row in edge_lists for e in row], dtype=np.int64)
    cover = np.full(len(edge_indices), 1 / (len(edges) * math.comb(len(active) - 2, budget - 2)))
    require(metadata["endpoint_budget"] == budget and metadata["n_states"] == len(states)
            and metadata["n_variables"] == len(edge_indices), "Saved population dimensions changed")
    return dict(ids=ids, xy=xy, edges=edges, active=active, budget=budget, states=tuple(states),
                edge_lists=tuple(edge_lists), offsets=offsets, state_indices=state_indices,
                edge_indices=edge_indices, cover=cover)


def read_six_gene_counts(path, spec, coverage_ids):
    """Select original gene columns only; unrelated text cells are never converted."""
    import numpy as np
    wanted = set(coverage_ids)
    native_coordinates(tuple(coverage_ids))
    result, seen = {}, set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        genes = header[1:]
        require(len(genes) == spec["header_columns"] and len(set(genes)) == len(genes), "Original gene header width/uniqueness changed")
        encoded = json.dumps(tuple(genes), separators=(",", ":")).encode()
        require(sha256(encoded).hexdigest() == spec["ordered_gene_ids_sha256"], "Original ordered gene-header SHA changed")
        require(all(g in genes for g in GENES), "A required original six-gene column is missing")
        columns = [1 + genes.index(g) for g in GENES]
        for line, row in enumerate(reader, 2):
            require(line <= 300001 and len(row) == len(header), "Raw count row bound/width changed")
            ident = row[0]
            native_coordinates((ident,))
            require(ident not in seen, "Repeated raw original count ID")
            seen.add(ident)
            if ident not in wanted:
                continue
            values = np.asarray([float(row[i]) for i in columns], dtype=np.float64)
            require(np.isfinite(values).all() and (values >= 0).all()
                    and np.equal(values, np.floor(values)).all(), "Native captured counts must be finite nonnegative integers")
            result[ident] = values
    require(set(result) == wanted, "Missing original count rows; no zero imputation")
    return result


def edge_truth(population, counts):
    import numpy as np
    values = []
    for a, b in population["edges"]:
        require(a in counts and b in counts, "Active original endpoint is missing")
        first, second = counts[a], counts[b]
        values.append((first[:2].sum() * second[2:].sum() + second[:2].sum() * first[2:].sum()) / 2)
    result = np.asarray(values, dtype=np.float64)
    require(np.isfinite(result).all(), "Native query overflow")
    return result


def joint_predictions(population, arrays, truth):
    import numpy as np
    d, k, m = len(population["edge_indices"]), len(population["states"]), len(population["edges"])
    q, p, a = (arrays[name] for name in ("q", "p", "a"))
    require(q.shape == a.shape == arrays["reference_q"].shape == (d,) and p.shape == (k,), "Joint q/p/a shape changed")
    require(np.isfinite(q).all() and np.isfinite(p).all() and np.isfinite(a).all()
            and np.min(q) >= 0 and np.min(p) > 0 and np.min(a) >= 0, "Invalid joint masses")
    mass = np.bincount(population["edge_indices"], weights=q, minlength=m)
    sums = np.bincount(population["state_indices"], weights=q, minlength=k)
    weights = np.bincount(population["state_indices"], weights=a, minlength=k)
    require(np.max(np.abs(mass - 1 / m)) <= 1e-10 and abs(float(p.sum()) - 1) <= 1e-10,
            "Original uniform edge conservation/probability failed")
    require(np.max(np.abs(sums - p)) <= 1e-10 and np.max(np.abs(weights - 1)) <= 1e-10
            and np.max(np.abs(a - q / p[population["state_indices"]])) <= 1e-10,
            "Joint conditional weight identity failed")
    floor_residual = float(np.min(q - .05 * population["cover"]))
    require(floor_residual >= -1e-12, "Joint exploration floor failed")
    predicted = np.bincount(population["state_indices"],
                            weights=a * truth[population["edge_indices"]], minlength=k)
    if k == 1:
        predicted[:] = truth.mean()
    return predicted, dict(edge_mass_max_abs=float(np.max(np.abs(mass - 1 / m))),
                           state_probability_max_abs=float(np.max(np.abs(sums - p))),
                           conditional_weight_sum_max_abs=float(np.max(np.abs(weights - 1))),
                           exploration_floor_min_residual=floor_residual)


def control_predictions(population, metadata, arrays, helper, truth):
    import numpy as np
    p, w, ordinary = (arrays[n] for n in ("probabilities", "rb_weights", "ordinary_weights"))
    final = tuple(tuple(x) for x in metadata["observed_endpoint_sets"])
    histories = tuple(tuple(x) for x in metadata["states_edge_indices"])
    n, m = len(histories), len(truth)
    require(p.shape == (n,) and w.shape == ordinary.shape == (n, m) and helper.shape == (m,), "Control law/helper shape changed")
    require(np.min(p) > 0 and abs(float(p.sum()) - 1) <= 1e-10 and np.min(w) >= 0,
            "Control probabilities/weights invalid")
    actual = np.zeros_like(w)
    groups = defaultdict(list)
    for h, (draw, endpoints) in enumerate(zip(histories, final)):
        require(draw and len(set(draw)) == len(draw) and all(type(e) is int and 0 <= e < m for e in draw), "Invalid original control history")
        require(len(endpoints) == population["budget"] and tuple(sorted(endpoints)) in population["states"], "Control final-S/budget changed")
        actual[h, list(draw)] = 1 / len(draw)
        groups[tuple(endpoints)].append(h)
        require(all(w[h, e] == 0 or set(edge) <= set(endpoints)
                    for e, edge in enumerate(population["edges"])), "Control uses an unobserved edge")
    require(np.max(np.abs(actual - ordinary)) <= 1e-12, "Original control history weights changed")
    rb = np.zeros_like(w)
    for indices in groups.values():
        conditional = p[indices] / p[indices].sum()
        rb[indices] = conditional @ actual[indices]
    require(np.max(np.abs(w - rb)) <= 1e-10 and np.max(np.abs(p @ w - 1 / m)) <= 1e-10,
            "Probability-weighted FINAL-S RB law failed")
    molecular = w @ truth
    assisted = float(helper.mean()) + w @ (truth - helper)
    if len(population["states"]) == 1:
        molecular[:] = assisted[:] = truth.mean()
    return p, molecular, assisted, final


def risk_statistics(values, probabilities, target):
    import numpy as np
    require(values.shape == probabilities.shape and values.ndim == 1
            and np.isfinite(values).all() and np.isfinite(probabilities).all(), "Invalid prediction/probability vector")
    mean = float(probabilities @ values)
    mse = float(probabilities @ ((values - target) ** 2))
    variance = float(probabilities @ ((values - mean) ** 2))
    require(all(math.isfinite(x) for x in (mean, mse, variance)), "Risk arithmetic overflow")
    return dict(design_expected_mse=mse, design_bias=mean - target, design_variance=variance)


def expansion_screen(source_risks):
    means = {a: math.fsum(source_risks[c][a] for c in EVAL_CASES) / 4 for a in ARMS}
    candidate = "full_joint_molecular"
    contrasts = {}
    for control in ARMS:
        if control == candidate:
            continue
        baseline = means[control]
        reduction = 1 - means[candidate] / baseline if baseline > 0 else None
        by_source = {c: dict(candidate_mse=source_risks[c][candidate], control_mse=source_risks[c][control],
                             absolute_reduction=source_risks[c][control] - source_risks[c][candidate],
                             relative_reduction=(1 - source_risks[c][candidate] / source_risks[c][control])
                             if source_risks[c][control] > 0 else None) for c in EVAL_CASES}
        source_pass = all(source_risks[c][candidate] < source_risks[c][control] for c in EVAL_CASES)
        contrasts[control] = dict(candidate_mean_mse=means[candidate], control_mean_mse=baseline,
            absolute_reduction=baseline - means[candidate], relative_reduction=reduction,
            mean_20_percent_pass=baseline > 0 and means[candidate] <= .8 * baseline,
            all_four_sources_strictly_lower=source_pass, sources=by_source)
    return means, dict(threshold_relative_reduction=.2, contrasts=contrasts,
                       expansion_pass=all(v["mean_20_percent_pass"] and v["all_four_sources_strictly_lower"]
                                          for v in contrasts.values()),
                       zero_comparator_rule="No positive relative gain; JSON null, never NaN/division by zero",
                       meaning="Prospective operational development screen; no clinical/statistical/independence claim")


class Residuals:
    def __init__(self):
        self.records = {}

    def close(self, name, actual, expected, atol=1e-8, rtol=2e-10):
        import numpy as np
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Comparison shape/finite error: " + name)
        error = float(np.max(np.abs(a - b), initial=0))
        scaled = float(np.max(np.abs(a - b) / np.maximum(1., np.maximum(np.abs(a), np.abs(b))), initial=0))
        prior = self.records.setdefault(name, dict(max_abs=0., max_relative_to_at_least_one=0., comparisons=0))
        prior["max_abs"] = max(prior["max_abs"], error)
        prior["max_relative_to_at_least_one"] = max(prior["max_relative_to_at_least_one"], scaled)
        prior["comparisons"] += 1
        require(np.all(np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))), "Independent arithmetic mismatch: " + name)


def verify_completed(root, process, result):
    """Read actual numeric files only when caller has passed completion_gate."""
    import numpy as np
    run = root / RUN_PATH
    require(digest(root / CONFIG_PATH) == CONFIG_SHA and digest(root / CARD_PATH) == CARD_SHA,
            "Frozen source configuration/card SHA changed")
    config = json_file(root / CONFIG_PATH)
    release = json_file(root / "manifests/query_joint_design_development_20261017_release_v001.json")
    require(config["output_dir"] == RUN_PATH and tuple(config["arms"]) == ARMS
            and tuple(config["genes"]) == GENES and config["schema"] == "virtualst.query_joint_design.actual_release.v1",
            "Frozen NEW config/arms/genes/output changed")
    require(release["config"]["sha256"] == CONFIG_SHA and release["card"]["sha256"] == CARD_SHA,
            "Hub release binding changed")
    verify_pin(root, release["config"]); verify_pin(root, release["card"])
    verify_pin(root, release["source_completion"])
    sources = config["source_pins"]
    require(len(sources) == 37 and len({p["path"] for p in sources}) == 37, "Expected exactly 37 source pins")
    inputs = []
    for case in ALL_CASES:
        record = config["cases"][case]
        inputs.extend((record["features"], record["selection"]))
        if case == "A1":
            require(record["counts"] is None and "CD3E" not in record["coverage"]["gene_ids"], "A1 availability changed")
        else:
            inputs.append(record["counts"])
    inputs.extend((config["projection"]["metadata"], config["projection"]["arrays"]))
    require(len(inputs) == 25 and len({p["path"] for p in inputs}) == 25, "Expected exactly 25 operational inputs")
    for pin in sources + inputs:
        verify_pin(root, pin)
    barrier = json_file(run / "prediction_barrier.json")
    require(set(barrier["models"]) == set(MODELS)
            and set(barrier["fields"]) == {"case_plan:" + c for c in ALL_CASES}, "Barrier 8-model/8-plan sets changed")
    barrier_pins = {}
    for records in list(barrier["models"].values()) + list(barrier["fields"].values()):
        for record in records:
            verify_pin(run, record)
            barrier_pins[record["relative_path"]] = record
    audit = result["preassay_barrier_audit"]
    require([x["index"] for x in audit] == list(range(len(audit))), "Barrier audit order/index changed")
    sealed = [x for x in audit if x["event"] == "barrier_sealed"]
    require(len(sealed) == 1 and sealed[0]["receipt_sha256"] == digest(run / "prediction_barrier.json"), "Barrier sealed receipt SHA changed")
    for kind, required_ids in (("model", MODELS), ("field", tuple("case_plan:" + c for c in ALL_CASES))):
        registered = [x for x in audit if x["event"] == kind + "_registered"]
        require(len(registered) == 8 and {x["artifact_id"] for x in registered} == set(required_ids)
                and all(x["index"] < sealed[0]["index"] for x in registered), "Registration occurred after seal or duplicated")
    require(result["held_simulator_decoded_once_cases"] == list(EVAL_CASES), "Held decode list is not exactly once in source order")
    events = result["events"]
    seal_event = events.index("ALL_H_MODEL_DESIGNS_SEALED_BEFORE_HELD_DECODE")
    require(events.count("ALL_H_MODEL_DESIGNS_SEALED_BEFORE_HELD_DECODE") == 1
            and [e for e in events if e.startswith("isolated_held_simulator:")] == ["isolated_held_simulator:" + c for c in EVAL_CASES]
            and all(events.index("isolated_held_simulator:" + c) > seal_event for c in EVAL_CASES), "Held decode/seal event order changed")
    stages = result["costs"]["stages"]
    names = [x["stage"] for x in stages]
    require(all(x["status"] == "complete" for x in stages), "Incomplete stage in completed result")
    for case in EVAL_CASES:
        required = ["all_H_model_design_barrier", "held_simulator_decode_once:" + case,
                    "sparse_joint_reference_predictions:" + case, "sparse_joint_diagonal_predictions:" + case,
                    "sparse_joint_full_predictions:" + case, "sparse_control_packet_predictions:" + case,
                    "sparse_control_padded_predictions:" + case, "separate_full_truth_scoring:" + case]
        require(all(names.count(s) == 1 for s in required) and [names.index(s) for s in required] == sorted(names.index(s) for s in required),
                "Case-stage seal/decode/prediction/scoring order changed")
    coverage = result["coverage"]
    require(sum(coverage[c]["n_occupied"] for c in ALL_CASES) == 304
            and sum(coverage[c]["n_eligible"] for c in FIT_CASES) == 67
            and sum(coverage[c]["n_eligible"] for c in EVAL_CASES) == 189
            and coverage["A1"]["n_eligible"] == 0, "Original 304/67/189/A1 population changed")
    plans = {c: json_file(run / "plans" / (c + "_case_plan.json")) for c in ALL_CASES}
    for case, plan in plans.items():
        flags = coverage[case]["eligible"]
        require(plan["case_id"] == case and plan["source_group"] == config["cases"][case]["source_group"]
                and len(flags) == coverage[case]["n_occupied"] and sum(flags) == coverage[case]["n_eligible"]
                and [r["index"] for r in plan["records"]] == [i for i, flag in enumerate(flags) if flag], "Case-plan original ROI indices changed")
        require(plan["allowed_joint_solution_fingerprints"] == sorted({fp for r in plan["records"] for fp in r["laws"].values()})
                and plan["allowed_control_design_fingerprints"] == sorted({fp for r in plan["records"] for fp in r["controls"].values()}),
                "Sealed plan law banks differ from the original ROI records")
    residuals = Residuals()
    source_risks, checked_rois, law_residuals = {}, [], []
    # Fitting geometry/law feasibility needs no fitting RNA, H or model arrays.
    # Evaluate zero test vectors solely to run the same independent constraints.
    for case in FIT_CASES:
        for record in plans[case]["records"]:
            folder = run / "fields" / case / str(record["index"])
            meta = json_file(folder / "population.json"); pop = enumerate_population(meta)
            require(meta["population_fingerprint"] == record["population_fingerprint"], "Fitting population identity changed")
            for law_name in ("reference", "diagonal", "full"):
                lm = json_file(folder / (law_name + ".json"))
                require(lm["fingerprint"] == record["laws"][law_name]
                        and lm["query_id"] == record["query_id"]
                        and lm["npz_sha256"] == digest(folder / (law_name + ".npz")), "Fitting law identity/bytes changed")
                arrays = numeric_archive(folder / (law_name + ".npz"), ("q", "p", "a", "reference_q"))
                _, errors = joint_predictions(pop, arrays, np.zeros(len(pop["edges"])))
                law_residuals.append(dict(case_id=case, query_id=record["query_id"], law=law_name, **errors))
    diagnostics = {(r["case_id"], r["query_id"]): r for r in result["ROI_diagnostics"]}
    require(len(diagnostics) == len(result["ROI_diagnostics"]) == 189, "ROI diagnostics missing/duplicated")
    for case in EVAL_CASES:
        case_record = config["cases"][case]
        counts = read_six_gene_counts(contained(root, case_record["counts"]["path"]), case_record["counts"], case_record["coverage"]["support_ids"])
        manifest = json_file(run / "predictions" / (case + "_predictions.json"))
        require(manifest["case_id"] == case and manifest["source_group"] == case_record["source_group"]
                and manifest["status"] == PREDICTION_STATUS
                and manifest["allowed_joint_solution_fingerprints"] == plans[case]["allowed_joint_solution_fingerprints"]
                and manifest["allowed_control_design_fingerprints"] == plans[case]["allowed_control_design_fingerprints"], "Prediction case/law bank binding changed")
        prediction_path = verify_pin(run, manifest["predictions"])
        require(manifest["predictions"]["path"] == "predictions/" + case + ".npz", "Prediction path changed")
        predictions = numeric_archive(prediction_path)
        require(sorted(predictions) == manifest["arrays"], "Prediction array manifest changed")
        risks = {a: [] for a in ARMS}; expected_keys = set()
        for record in plans[case]["records"]:
            index, query = record["index"], record["query_id"]
            folder = run / "fields" / case / str(index)
            meta = json_file(folder / "population.json")
            pop = enumerate_population(meta)
            tile = (pop["xy"][0][0] // 4, pop["xy"][0][1] // 4)
            require(query == f"{case}:tile:{tile[0]},{tile[1]}" and query == coverage[case]["query_ids"][index]
                    and meta["population_fingerprint"] == record["population_fingerprint"], "Original query/tile/population identity changed")
            truth = edge_truth(pop, counts); target = float(truth.mean())
            expected, probabilities, controls = {}, {}, {}
            lookup = {s: i for i, s in enumerate(pop["states"])}
            references = []
            for control in ("packet", "padded"):
                cm = json_file(folder / (control + ".json"))
                require(cm["fingerprint"] == record["controls"][control]
                        and cm["npz_sha256"] == digest(folder / (control + ".npz")), "Control identity/array hash changed")
                ca = numeric_archive(folder / (control + ".npz"))
                hm = json_file(folder / (control + "_helper.json"))
                require(hm["geometry_fingerprint"] == cm["fingerprint"] and tuple(map(tuple, hm["edge_ids"])) == pop["edges"], "Helper original edge/design identity changed")
                helper = numeric_archive(folder / (control + "_helper.npz"), ("values",))["values"]
                p, molecular, assisted, final = control_predictions(pop, cm, ca, helper, truth)
                expected[control + "_molecular"], expected[control + "_assisted_own"] = molecular, assisted
                probabilities[control + "_molecular"] = probabilities[control + "_assisted_own"] = p
                controls[control] = np.zeros(len(pop["edge_indices"]))
                for h, endpoints in enumerate(final):
                    s = lookup[tuple(sorted(endpoints))]; edges = pop["edge_lists"][s]
                    controls[control][pop["offsets"][s]:pop["offsets"][s + 1]] += p[h] * ca["rb_weights"][h, list(edges)]
            declared_reference = .05 * pop["cover"] + .95 * (controls["packet"] + controls["padded"]) / 2
            for law_name, arm in (("reference", "reference_molecular"), ("diagonal", "diagonal_joint_molecular"), ("full", "full_joint_molecular")):
                lm = json_file(folder / (law_name + ".json"))
                require(lm["fingerprint"] == record["laws"][law_name] and lm["query_id"] == query
                        and lm["population_fingerprint"] == meta["population_fingerprint"]
                        and lm["source_group"] == case_record["source_group"]
                        and lm["npz_sha256"] == digest(folder / (law_name + ".npz")), "Joint law query/identity/array SHA changed")
                la = numeric_archive(folder / (law_name + ".npz"), ("q", "p", "a", "reference_q"))
                calculated, errors = joint_predictions(pop, la, truth)
                residuals.close("known_final_S_reference", la["reference_q"], declared_reference, atol=1e-12, rtol=1e-10)
                if law_name == "reference":
                    residuals.close("reference_law_q", la["q"], declared_reference, atol=1e-12, rtol=1e-10)
                expected[arm], probabilities[arm] = calculated, la["p"]
                law_residuals.append(dict(case_id=case, query_id=query, law=law_name, **errors))
                if law_name == "full":
                    probabilities["full_joint_direct"] = la["p"]
            row = diagnostics[(case, query)]
            residuals.close("native_target", row["target"], target)
            require(row["n_edges"] == len(truth) and row["endpoint_budget"] == pop["budget"], "ROI original denominator/budget changed")
            computed = {}
            for arm in ARMS:
                key = f"ROI{index}_{arm}"; expected_keys.add(key)
                require(key in predictions and predictions[key].shape == probabilities[arm].shape, "Saved prediction state shape changed")
                if arm != "full_joint_direct":
                    residuals.close("saved_molecular_or_assisted_prediction", predictions[key], expected[arm])
                elif len(pop["states"]) == 1:
                    residuals.close("direct_census_known_T", predictions[key], np.full(1, target))
                stats = risk_statistics(predictions[key], probabilities[arm], target)
                for name, value in stats.items():
                    residuals.close("ROI_" + name, row["arms"][arm][name], value)
                residuals.close("MSE_equals_variance_plus_bias_squared", stats["design_expected_mse"], stats["design_variance"] + stats["design_bias"]**2)
                if arm != "full_joint_direct":
                    require(abs(stats["design_bias"]) <= 1e-8 + 2e-9 * max(1, abs(target)), "Nondirect design bias exceeded finite tolerance")
                risks[arm].append(stats["design_expected_mse"]); computed[arm] = stats
            checked_rois.append(dict(case_id=case, query_id=query, original_index=index, n_edges=len(truth),
                                     endpoint_budget=pop["budget"], census=len(pop["states"]) == 1,
                                     native_target=target, arms=computed))
        require(set(predictions) == expected_keys, "Extra/missing saved ROI prediction arrays")
        source_risks[case] = {a: math.fsum(risks[a]) / len(risks[a]) for a in ARMS}
        for arm in ARMS:
            residuals.close("source_ROI_uniform_mean", result["source_risks"][case][arm], source_risks[case][arm])
    primary, screen = expansion_screen(source_risks)
    for arm in ARMS:
        residuals.close("source_equal_primary", result["primary_source_equal_design_MSE"][arm], primary[arm])
    costs = result["costs"]; fits = costs["fitting_objects"]
    expected_fit_names = ["edge_scaler", "packet_helper", "padded_rb_helper", "moment_B1", "moment_C1", "moment_D1", "joint_direct"]
    require([x["fit_object"] for x in fits] == expected_fit_names and costs["fit_object_count"] == 7
            and costs["learned_component_count"] == sum(x["learned_components"] for x in fits) == 11,
            "Returned 7-object/11-component cost ledger changed")
    require(costs["closed_solves"] == sum(x["detail"].get("closed_solves", 0) for x in fits) == 3,
            "Three closed solves were not accounted")
    moment_metadata, accepted = {}, 0
    for case in FIT_CASES:
        metadata = json_file(run / "models" / ("moment_" + case + ".json"))
        info = metadata["source_metadata"]["fit_info"]
        fit = next(x for x in fits if x["fit_object"] == "moment_" + case)
        require(metadata["source_group"] == config["cases"][case]["source_group"]
                and fit["accepted_optimizer_updates"] == fit["detail"]["accepted_projected_steps"] == info["accepted_steps"], "Source moment fit/step metadata mismatch")
        residuals.close("moment_fit_relative_gap", info["relative_gap"], info["gap_bound"] / max(1, abs(info["loss"])))
        accepted += info["accepted_steps"]
        moment_metadata[case] = {k: info[k] for k in ("status", "loss", "gap_bound", "relative_gap", "accepted_steps", "trial_steps", "elapsed_seconds")}
        moment_metadata[case]["sigma"] = metadata["source_metadata"]["sigma"]
    require(costs["optimizer_updates"] == costs["projected_gradient_accepted_steps"] == accepted
            and sum(x["accepted_optimizer_updates"] for x in fits) == accepted
            and costs["new_AdamW_updates"] == costs["new_mean_Armijo_steps"] == 0
            and costs["inherited_projection_fitting_objects"] == 2, "Optimizer/PCA/AdamW accounting changed")
    law_records = result["law_optimization"]
    expected_laws = {(c, r["query_id"], law) for c in ALL_CASES for r in plans[c]["records"] for law in ("reference", "diagonal", "full")}
    require({(r["case_id"], r["query_id"], r["law"]) for r in law_records} == expected_laws
            and len(law_records) == len(expected_laws), "Law optimization metadata missing/duplicated")
    statuses = Counter(r["certificate"]["status"] for r in law_records)
    fw = sum(r["certificate"].get("accepted_iterations") or 0 for r in law_records)
    require(fw == costs["H_only_design_FW_accepted_iterations"], "Deployment design FW accounting changed")
    groups = {}
    for label, selected in (("all_training_and_evaluation_laws", law_records),
                            ("evaluation_laws", [r for r in law_records if r["case_id"] in EVAL_CASES]),
                            ("evaluation_full_laws", [r for r in law_records if r["case_id"] in EVAL_CASES and r["law"] == "full"])):
        counts_status = Counter(r["certificate"]["status"] for r in selected); denominator = len(selected)
        unresolved = sum(v for k, v in counts_status.items() if "UNRESOLVED" in k)
        fallback = counts_status["REFERENCE_ON_CONSTRUCTION_FAILURE"]
        groups[label] = dict(count=denominator, status_counts=dict(counts_status),
                             unresolved_fraction=unresolved / denominator if denominator else None,
                             construction_failure_reference_fraction=fallback / denominator if denominator else None)
    return dict(status="INDEPENDENT_JOINT_CHECK_PASSED", scientific_evidence=True,
        config_sha256=CONFIG_SHA, card_sha256=CARD_SHA, source_pins_verified=37, input_pins_verified=25,
        barrier_model_ids_verified=8, barrier_case_plans_verified=8, barrier_artifact_pins_verified=len(barrier_pins),
        process=process, population=dict(occupied=304, fitting=67, evaluation=189, A1="retained unavailable"),
        arithmetic_residuals=residuals.records,
        max_abs_nondirect_design_bias=max(abs(r["arms"][a]["design_bias"]) for r in checked_rois for a in ARMS if a != "full_joint_direct"),
        joint_law_max_abs_edge_mass_residual=max(r["edge_mass_max_abs"] for r in law_residuals),
        source_risks=source_risks, primary_source_equal_design_MSE=primary, prospective_screen=screen,
        ROI_diagnostics=checked_rois, law_constraint_residuals=law_residuals,
        law_optimization=groups, source_moment_fit_metadata=moment_metadata,
        costs=dict(new_objects=7, new_components=11, new_closed_solves=3,
                   projected_gradient_accepted_steps=accepted, new_AdamW_updates=0, new_mean_Armijo_steps=0,
                   H_only_deployment_FW_accepted_iterations=fw, historical_PCA_objects_separate=2,
                   cumulative_actual_invocations=9, cumulative_returned_objects=47,
                   historical_AdamW_updates=1540, historical_mean_Armijo_steps=100, historical_training_FW=16,
                   checker_scientific_invocations_added=0, checker_fitting_objects_added=0),
        limits=["Independent raw captured-count target and finite-design arithmetic only; direct predictions are evaluated without refitting or mirroring their compiler.",
                "Metadata and byte pins establish recorded workflow integrity, not an adversarial filesystem or causal/clinical/physical-assay guarantee.",
                "All eight cases are adaptive; no independent patient inference, p values or untouched confirmation.",
                "Moment/optimizer certificate metadata is preserved, not independently reoptimized or certified by interval arithmetic."])


def main():
    # Never move any source/config/raw/archive operation above this gate.
    try:
        process, result = completion_gate(REPOSITORY)
    except Exception as error:
        print(json.dumps(dict(status="VERIFICATION_NOT_STARTED", error_type=type(error).__name__, reason=str(error))))
        return 2
    output = REPOSITORY / CHECK_PATH
    if output.exists():
        print(json.dumps(dict(status="VERIFICATION_NOT_STARTED", reason="Independent check output already exists; overwrite forbidden")))
        return 2
    try:
        report = verify_completed(REPOSITORY, process, result)
        code = 0
    except Exception as error:
        report = dict(status="INDEPENDENT_JOINT_CHECK_FAILED", scientific_evidence=True,
                      config_sha256=CONFIG_SHA, error_type=type(error).__name__, reason=str(error),
                      checker_scientific_invocations_added=0, checker_fitting_objects_added=0)
        code = 1
    report["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["verifier_source_sha256"] = digest(Path(__file__))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=report["status"], output=CHECK_PATH, sha256=digest(output),
                         bytes=output.stat().st_size, checker_scientific_invocations_added=0)))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
