"""One registered residual-role amplitude falsification of completed R0 outputs.

This script reads only the hash-bound JSON records named in
manifests/r0_amplitude_config.json. It does not read raw data, feature arrays,
or spot-prediction NPZ files, and it never refits the encoder or ridge model.
The exclusive receipt makes a failed attempt terminal for this registration.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from statistics import mean
from typing import Any

import psutil


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "manifests/r0_amplitude_config.json"
OUTPUT_DIR = ROOT / "experiments/R0_AMPLITUDE"
RECEIPT_PATH = OUTPUT_DIR / "run01_receipt.json"
RESULT_PATH = OUTPUT_DIR / "run01.json"
REPORT_PATH = ROOT / "outputs/R0_AMPLITUDE_RESULTS.md"
ARMS = ("scaled_main", "raw_main", "mean_control", "local_only",
        "main_smoothing_only", "main_bias_only")
SOURCE_ARMS = {"raw_main": "local_plus_section_mean",
               "mean_control": "mean_control", "local_only": "local_only",
               "main_smoothing_only": "local_plus_section_mean_smoothed"}
ROLE_NAMES = ("mean_fit", "tuning", "residual", "evaluation")
EXPECTED_SOURCES = {"protocols/R0_AMPLITUDE_FALSIFICATION.md",
                    "protocols/R0_STNET_DESCRIPTIVE.md",
                    "manifests/r0_run_config.json", "experiments/R0_STNET/run01.json",
                    "data/derived/R0_STNET/run01/receipt.json",
                    *(f"data/derived/R0_STNET/run01/fold_{fold}.json"
                      for fold in range(5))}


def ensure(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def inside(relative: str) -> Path:
    ensure(isinstance(relative, str), "Source path must be a string")
    candidate = Path(relative)
    ensure(not candidate.is_absolute() and ".." not in candidate.parts,
           f"Unsafe source path: {relative}")
    resolved = (ROOT / candidate).resolve()
    ensure(resolved.is_relative_to(ROOT), f"Source path escapes repository: {relative}")
    return resolved


def hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> dict:
    ensure(path.is_file() and path.stat().st_size <= max_bytes,
           f"Missing or oversized registered JSON: {path}")
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant {value}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    ensure(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def exclusive_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def replace_receipt(value: dict) -> None:
    temporary = RECEIPT_PATH.with_suffix(".tmp")
    ensure(not temporary.exists(), "Stale receipt temporary file; preserving it")
    exclusive_write(temporary, json_bytes(value))
    os.replace(temporary, RECEIPT_PATH)


def output_bytes(extra: int = 0) -> int:
    total = extra
    for path in OUTPUT_DIR.rglob("*"):
        ensure(not path.is_symlink(), "Amplitude output cannot contain symlinks")
        if path.is_file():
            total += path.stat().st_size
    if REPORT_PATH.is_file():
        total += REPORT_PATH.stat().st_size
    return total


class Budget:
    def __init__(self, config: dict):
        self.started_wall = time.perf_counter()
        self.started_cpu = time.process_time()
        self.process = psutil.Process(os.getpid())
        self.cpu_limit = config["max_cpu_seconds"]
        self.wall_limit = config["max_wall_seconds"]
        self.rss_limit = config["max_rss_bytes"]
        self.output_limit = config["max_output_bytes"]
        self.peak_rss = 0

    def snapshot(self) -> dict:
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        return {"cpu_seconds": time.process_time() - self.started_cpu,
                "wall_seconds": time.perf_counter() - self.started_wall,
                "rss_bytes": rss, "peak_observed_rss_bytes": self.peak_rss,
                "output_bytes": output_bytes()}

    def check(self, stage: str, *, planned_bytes: int = 0) -> dict:
        snap = self.snapshot()
        if snap["cpu_seconds"] > self.cpu_limit:
            raise TimeoutError(f"Registered 60-process-CPU-second ceiling exceeded at {stage}")
        if snap["wall_seconds"] > self.wall_limit:
            raise TimeoutError(f"Registered 600-wall-second ceiling exceeded at {stage}")
        if snap["rss_bytes"] > self.rss_limit:
            raise MemoryError(f"Registered 1.5-GiB RSS ceiling exceeded at {stage}")
        if snap["output_bytes"] + planned_bytes > self.output_limit:
            raise OSError(f"Registered 20-MiB new-output ceiling exceeded at {stage}")
        return snap


def numeric(value: Any, where: str) -> float:
    ensure(type(value) in (int, float) and math.isfinite(value),
           f"Non-finite or missing prediction: {where}")
    return float(value)


def contrast_matrix(value: Any, where: str, *, observed: bool) -> list[list[float | None]]:
    ensure(isinstance(value, list) and len(value) == 3 and
           all(isinstance(row, list) and len(row) == 8 for row in value),
           f"Contrast must be 3 targets by 8 genes: {where}")
    result = []
    for j, row in enumerate(value):
        parsed = []
        for g, entry in enumerate(row):
            if observed and entry is None:
                parsed.append(None)
            else:
                parsed.append(numeric(entry, f"{where}[{j},{g}]"))
        result.append(parsed)
    return result


def same_observed(left: list[list[float | None]], right: list[list[float | None]]) -> bool:
    return all((a is None and b is None) or
               (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-12))
               for row_a, row_b in zip(left, right) for a, b in zip(row_a, row_b))


def fold_roles(doc: dict, fold: int, patient_universe: set[str] | None) -> tuple[dict, set[str]]:
    roles = doc["roles"]
    ensure(roles["fold"] == fold and roles["seed"] == 20260924,
           f"Fold or seed mismatch: {fold}")
    groups = [set(roles[key]) for key in ROLE_NAMES]
    union = set.union(*groups)
    ensure(sum(map(len, groups)) == len(union) == len(roles["frozen_patient_order"])
           and set(roles["frozen_patient_order"]) == union,
           f"Overlapping or incomplete patient roles: fold {fold}")
    ensure(len(roles["residual"]) == 4 and len(roles["tuning"]) == 3 and
           len(roles["evaluation"]) in (4, 5),
           f"R0 patient-role sizes differ from registration: fold {fold}")
    if patient_universe is not None:
        ensure(union == patient_universe,
               f"Patient universe differs across folds: {fold}")
    return roles, union


def index_outputs(doc: dict, roles: dict, fold: int,
                  section_to_patient: dict[str, str]) -> dict[tuple[str, str], dict]:
    panel = doc["selected_gene_ids"]
    ensure(len(panel) == len(set(panel)) == 8 and doc["ridge_fit_count"] == 8,
           f"Gene panel or original fit count mismatch: fold {fold}")
    indexed = {}
    for output in doc["regional_outputs"]:
        patient, role, arm, section = (output[key] for key in
                                       ("patient_id", "role", "arm", "section_id"))
        ensure(output["fold"] == fold and role in ROLE_NAMES and
               patient in roles[role] and output["gene_ids"] == panel,
               f"Output role/fold/panel mismatch: fold {fold}, {section}")
        prior = section_to_patient.setdefault(section, patient)
        ensure(prior == patient, f"Section changed patient across folds: {section}")
        key = (arm, section)
        ensure(key not in indexed, f"Duplicate arm/section output: {key}")
        indexed[key] = output
    expected_arms = {"local_plus_section_mean", "local_plus_section_mean_smoothed",
                     "local_only", "local_only_smoothed", "mean_control"}
    sections = set(section_to_patient)
    ensure(len(indexed) == len(sections) * len(expected_arms) and
           {arm for arm, _ in indexed} == expected_arms and
           all((arm, section) in indexed for section in sections for arm in expected_arms),
           f"Original fold outputs omit an arm/section: fold {fold}")
    return indexed


def fit_scalar(residual_outputs: list[dict], residual_patients: list[str], fold: int) -> dict:
    """Compute exactly one constrained scalar from residual-role outputs only."""
    ensure(len(residual_patients) == len(set(residual_patients)) == 4,
           f"Residual role differs from registered four patients: fold {fold}")
    groups: dict[str, list[dict]] = {patient: [] for patient in residual_patients}
    for output in residual_outputs:
        patient = output["patient_id"]
        ensure(output["fold"] == fold and output["role"] == "residual" and
               output["arm"] == "local_plus_section_mean" and patient in groups,
               "Scalar fitter received non-residual or non-main input")
        groups[patient].append(output)
    terms_num, terms_den, terms_unit = [], [], []
    patient_receipts = []
    missing = []
    for patient in residual_patients:
        complete = []
        seen_sections = set()
        for output in groups[patient]:
            section = output["section_id"]
            ensure(section not in seen_sections,
                   f"Duplicate residual section: fold {fold}, {section}")
            seen_sections.add(section)
            y = contrast_matrix(output["observed_contrast"], section, observed=True)
            x = contrast_matrix(output["predicted_contrast"], section, observed=False)
            if all(value is not None for row in y for value in row):
                complete.append((section, x, y))
        if not complete:
            missing.append(patient)
            patient_receipts.append({"patient_id": patient,
                                     "source_sections": len(groups[patient]),
                                     "complete_sections": 0, "weight_per_contrast": None})
            continue
        weight = 1.0 / (4 * len(complete) * 8 * 3)
        patient_receipts.append({"patient_id": patient,
                                 "source_sections": len(groups[patient]),
                                 "complete_sections": len(complete),
                                 "weight_per_contrast": weight,
                                 "complete_section_ids": [item[0] for item in complete]})
        for _, x, y in complete:
            for j in range(3):
                for g in range(8):
                    xv = x[j][g]
                    yv = y[j][g]
                    terms_num.append(weight * xv * yv)
                    terms_den.append(weight * xv * xv)
                    terms_unit.append(weight * (yv - xv) ** 2)
    base = {"fold": fold, "attempt_status": "unavailable", "residual_patients":
            patient_receipts, "missing_complete_residual_patients": missing,
            "numerator": None, "denominator": None, "scalar": None,
            "residual_objective_at_one": None, "residual_objective_at_fitted": None}
    if missing:
        base["reason"] = "at least one residual-role patient has no complete section"
        return base
    numerator = math.fsum(terms_num)
    denominator = math.fsum(terms_den)
    objective_one = math.fsum(terms_unit)
    base.update({"numerator": numerator, "denominator": denominator,
                 "residual_objective_at_one": objective_one})
    if denominator == 0:
        base["reason"] = "zero weighted sum of predicted contrast squares"
        return base
    ensure(denominator > 0, f"Invalid scalar denominator: fold {fold}")
    scalar = max(0.0, numerator / denominator)
    # Reuse the same patient/section/gene/query weights; no role is changed.
    objective_fitted = math.fsum(terms_unit) + (scalar - 1) ** 2 * denominator - \
        2 * (scalar - 1) * (numerator - denominator)
    ensure(math.isfinite(scalar) and math.isfinite(objective_fitted) and
           objective_fitted <= objective_one + 1e-10,
           f"Constrained scalar arithmetic failure: fold {fold}")
    base.update({"attempt_status": "fitted", "scalar": scalar,
                 "residual_objective_at_fitted": objective_fitted})
    return base


def section_metrics(predicted: list[list[float]], observed: list[list[float | None]],
                    tau: float) -> dict:
    gene_mae, gene_mse = [], []
    counts = {key: 0 for key in ("contrasts_total", "observed_available",
                                 "observed_unavailable", "observed_true",
                                 "issued_total", "issued_evaluable", "issued_unknown",
                                 "correct", "wrong", "missed_true")}
    for gene in range(8):
        errors = []
        for target in range(3):
            x, y = predicted[target][gene], observed[target][gene]
            counts["contrasts_total"] += 1
            claim = abs(x) > tau
            if claim:
                counts["issued_total"] += 1
            if y is None:
                counts["observed_unavailable"] += 1
                if claim:
                    counts["issued_unknown"] += 1
                continue
            counts["observed_available"] += 1
            errors.append(y - x)
            true = abs(y) > tau
            if true:
                counts["observed_true"] += 1
            if claim:
                counts["issued_evaluable"] += 1
                if (1 if x > 0 else -1) * y > tau:
                    counts["correct"] += 1
                else:
                    counts["wrong"] += 1
            elif true:
                counts["missed_true"] += 1
        if errors:
            gene_mae.append(mean(abs(error) for error in errors))
            gene_mse.append(mean(error * error for error in errors))
    ensure(counts["correct"] + counts["wrong"] == counts["issued_evaluable"] and
           counts["issued_evaluable"] + counts["issued_unknown"] == counts["issued_total"],
           "Claim count arithmetic mismatch")
    return {"mae_equal_gene": mean(gene_mae) if gene_mae else None,
            "mse_equal_gene": mean(gene_mse) if gene_mse else None,
            "genes_with_observed_contrast": len(gene_mae), **counts,
            "correct_fraction_issued_evaluable":
                counts["correct"] / counts["issued_evaluable"]
                if counts["issued_evaluable"] else None,
            "wrong_fraction_issued_evaluable":
                counts["wrong"] / counts["issued_evaluable"]
                if counts["issued_evaluable"] else None,
            "missed_fraction_observed_true":
                counts["missed_true"] / counts["observed_true"]
                if counts["observed_true"] else None}


def patient_metrics(sections: list[dict], arm: str) -> dict:
    metrics = [item["arms"][arm] for item in sections if item["arms"][arm] is not None]
    count_keys = ("contrasts_total", "observed_available", "observed_unavailable",
                  "observed_true", "issued_total", "issued_evaluable", "issued_unknown",
                  "correct", "wrong", "missed_true")
    if not metrics:
        return {"sections_total": len(sections), "sections_with_arm": 0,
                "sections_with_mae": 0, "mae_equal_section_gene": None,
                "mse_equal_section_gene": None,
                **{key: None for key in count_keys},
                "correct_claims_per_section": None,
                "wrong_claims_per_section": None,
                "issued_claims_per_section": None,
                "correct_fraction_issued_evaluable": None,
                "wrong_fraction_issued_evaluable": None,
                "missed_fraction_observed_true": None}
    counts = {key: sum(item[key] for item in metrics) for key in count_keys}
    mae = [item["mae_equal_gene"] for item in metrics if item["mae_equal_gene"] is not None]
    mse = [item["mse_equal_gene"] for item in metrics if item["mse_equal_gene"] is not None]
    n_sections = len(sections)
    return {"sections_total": n_sections, "sections_with_arm": len(metrics),
            "sections_with_mae": len(mae),
            "mae_equal_section_gene": mean(mae) if mae else None,
            "mse_equal_section_gene": mean(mse) if mse else None,
            **counts,
            "correct_claims_per_section": counts["correct"] / n_sections,
            "wrong_claims_per_section": counts["wrong"] / n_sections,
            "issued_claims_per_section": counts["issued_total"] / n_sections,
            "correct_fraction_issued_evaluable":
                counts["correct"] / counts["issued_evaluable"]
                if counts["issued_evaluable"] else None,
            "wrong_fraction_issued_evaluable":
                counts["wrong"] / counts["issued_evaluable"]
                if counts["issued_evaluable"] else None,
            "missed_fraction_observed_true":
                counts["missed_true"] / counts["observed_true"]
                if counts["observed_true"] else None}


def compare_saved(value: float | None, expected: float | None, where: str) -> None:
    if value is None or expected is None:
        ensure(value is None and expected is None, f"Availability mismatch: {where}")
    else:
        ensure(math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10),
               f"Saved R0 endpoint differs: {where}")


def render_report(result: dict) -> str:
    primary = result["primary"]
    comparison = result["patient_balanced_counts_per_section"]
    lines = ["# R0A ordinary amplitude falsification", "",
        "This is one prospectively registered simple-control diagnostic using the completed "
        "R0 development folds. It is adaptive development, not final confirmation, a "
        "calibrated-risk release, or a new method.", "",
        "## Source and fit", "",
        "The original R0 artifacts were read with their registered SHA-256 bindings. "
        "One common nonnegative scalar was attempted per fold using only complete sections "
        "from that fold's four residual-role patients. It is shared across eight genes "
        "and three target contrasts, with no intercept or tuning.", "",
        "| Fold | Complete residual sections by patient | Numerator | Denominator | c | Residual MSE at 1 | Residual MSE at c |",
        "|---:|---|---:|---:|---:|---:|---:|"]
    for fold in result["folds"]:
        fit = fold["scalar_fit"]
        counts = ", ".join(f"{item['patient_id']}:{item['complete_sections']}"
                           for item in fit["residual_patients"])
        def fmt(value: float | None) -> str:
            return "NA" if value is None else f"{value:.6f}"
        lines.append(f"| {fold['fold']} | {counts} | {fmt(fit['numerator'])} | "
                     f"{fmt(fit['denominator'])} | {fmt(fit['scalar'])} | "
                     f"{fmt(fit['residual_objective_at_one'])} | "
                     f"{fmt(fit['residual_objective_at_fitted'])} |")
    lines.extend(["", "## Held-out patient results", "",
        f"Primary paired patient-mean MAE improvement (raw minus scaled): "
        f"**{primary['improvement']:.6f}** over {primary['paired_patients']} patients."
        if primary["improvement"] is not None else
        f"Primary paired patient-mean MAE improvement is unavailable "
        f"({primary['paired_patients']}/{primary['required_patients']} paired patients).",
        f"Registered interpretation: {primary['stop_interpretation']}", "",
        "| Arm | Patients with MAE | Patient-mean MAE | Patient-mean MSE | Issued | Correct | Wrong | Missed true |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        item = result["arms"][arm]
        def fmt(value: float | None) -> str:
            return "NA" if value is None else f"{value:.6f}"
        lines.append(f"| {arm.replace('_', ' ')} | {item['patients_with_mae']} | "
                     f"{fmt(item['patient_mean_mae'])} | {fmt(item['patient_mean_mse'])} | "
                     f"{item['issued_total']} | {item['correct']} | {item['wrong']} | "
                     f"{item['missed_true']} |")
    lines.extend(["", "Claims use the unchanged |predicted contrast| > 0.5 rule; a claimed "
        "contrast is correct only if signed observed contrast is strictly greater than 0.5. "
        "Unknown observed truth remains a separate denominator. Counts are nested "
        "descriptions; patients are the comparison units.", "",
        "| Comparison (patient-balanced counts per section) | Raw main | Scaled main | Difference |",
        "|---|---:|---:|---:|"])
    for key, label in (("correct", "Correct claims"), ("wrong", "Wrong claims")):
        item = comparison[key]
        fmt = lambda value: "NA" if value is None else f"{value:.6f}"
        lines.append(f"| {label} | {fmt(item['raw'])} | {fmt(item['scaled'])} | "
                     f"{fmt(item['scaled_minus_raw'])} |")
    absorption = ("unavailable" if primary["improvement"] is None else
                  ", ".join(primary["absorbing_controls"]) if primary["absorbing_controls"] else
                  "none at equal or lower patient-mean MAE")
    lines.extend(["", f"Simple-control absorption: {absorption}.",
        f"Wrong-claim increase: {'yes' if primary['wrong_claims_increased'] else 'no' if primary['wrong_claims_increased'] is False else 'unavailable'}.", "",
        "| Fold | Patient | Sections | Raw MAE | Scaled MAE | Raw minus scaled | Raw correct/wrong | Scaled correct/wrong |",
        "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for patient in result["patients"]:
        raw = patient["arms"]["raw_main"]
        scaled = patient["arms"]["scaled_main"]
        fmt = lambda value: "NA" if value is None else f"{value:.4f}"
        delta = (None if raw["mae_equal_section_gene"] is None or
                 scaled["mae_equal_section_gene"] is None else
                 raw["mae_equal_section_gene"] - scaled["mae_equal_section_gene"])
        lines.append(f"| {patient['fold']} | {patient['patient_id']} | {raw['sections_total']} | "
                     f"{fmt(raw['mae_equal_section_gene'])} | "
                     f"{fmt(scaled['mae_equal_section_gene'])} | {fmt(delta)} | "
                     f"{raw['correct']}/{raw['wrong']} | "
                     f"{scaled['correct'] if scaled['correct'] is not None else 'NA'}/"
                     f"{scaled['wrong'] if scaled['wrong'] is not None else 'NA'} |")
    lines.extend(["", "## Evidence boundary", "",
        "The five folds share some source patients and do not provide independent confirmation. "
        "The scalar is an ordinary residual-role calibration of contrast amplitude. It "
        "does not change R0's covariance identification limit, source supports, panel, "
        "threshold, risk calibration, or original geometry. No finite 95% coverage, "
        "clinical benefit, whole-slide utility, or method novelty follows. The original "
        "R0 negative/inconclusive gate remains preserved.", "",
        "Exact patient and section denominators, transformed evaluation contrasts, source "
        "hashes, and resource receipts are in `experiments/R0_AMPLITUDE/run01.json` "
        "and `run01_receipt.json`.", ""])
    return "\n".join(lines)


def execute(config: dict, receipt: dict, budget: Budget) -> dict:
    ensure(config.get("schema") == "virtualst.r0_amplitude_config.v1" and
           config.get("candidate_count") == 1 and config.get("max_scalar_fit_attempts") == 5 and
           config.get("max_cpu_seconds") == 60 and config.get("max_wall_seconds") == 600 and
           config.get("max_rss_bytes") == 1610612736 and
           config.get("max_output_bytes") == 20971520 and config.get("tau") == 0.5 and
           config.get("primary") == "patient_mean_mae_raw_minus_scaled" and
           config.get("no_ridge_encoder_fits") is True and config.get("no_server") is True and
           config.get("output_dir") == "experiments/R0_AMPLITUDE" and
           config.get("report_path") == "outputs/R0_AMPLITUDE_RESULTS.md",
           "Amplitude configuration differs from the one registered experiment")
    sources = config.get("source_sha256")
    ensure(isinstance(sources, dict) and set(sources) == EXPECTED_SOURCES,
           "Source hash list differs from registered R0A inputs")
    for relative, expected in sources.items():
        path = inside(relative)
        ensure(path.is_file() and isinstance(expected, str) and len(expected) == 64,
               f"Missing source/hash: {relative}")
        ensure(hash_file(path) == expected, f"Source SHA-256 mismatch: {relative}")
        budget.check(f"hash {relative}")
    receipt["source_hashes_verified"] = list(sorted(sources))
    replace_receipt(receipt)
    source_config = read_json(inside("manifests/r0_run_config.json"))
    source_summary = read_json(inside("experiments/R0_STNET/run01.json"))
    source_receipt = read_json(inside("data/derived/R0_STNET/run01/receipt.json"))
    ensure(source_summary.get("status") == source_receipt.get("status") == "complete" and
           source_receipt["summary_sha256"] == sources["experiments/R0_STNET/run01.json"] and
           source_summary["protocol_sha256"] == sources["protocols/R0_STNET_DESCRIPTIVE.md"] and
           source_config["protocol_sha256"] == source_summary["protocol_sha256"] and
           source_summary["pre_fit_freeze_sha256"] == source_receipt["pre_fit_freeze_sha256"] and
           source_summary["ridge_fit_count"] == 40,
           "Original R0 summary/receipt/config binding differs")
    index = {int(item["fold"]): item for item in source_summary["fold_artifacts"]}
    ensure(set(index) == set(range(5)) and len(source_summary["fold_artifacts"]) == 5,
           "Original R0 fold index differs")
    fold_results = []
    all_patient_sections: dict[str, list[dict]] = defaultdict(list)
    evaluation_seen: set[str] = set()
    patient_universe: set[str] | None = None
    section_to_patient: dict[str, str] = {}
    for fold in range(5):
        budget.check(f"before fold {fold}")
        artifact = index[fold]
        relative = f"data/derived/R0_STNET/run01/fold_{fold}.json"
        ensure(artifact["metadata_file"] == f"fold_{fold}.json" and
               artifact["metadata_sha256"] == sources[relative],
               f"Fold metadata identity differs in original summary: {fold}")
        doc = read_json(inside(relative))
        roles, patient_universe = fold_roles(doc, fold, patient_universe)
        indexed = index_outputs(doc, roles, fold, section_to_patient)
        ensure(len(section_to_patient) == source_summary["eligible_section_count"],
               f"Original section coverage differs in fold {fold}")
        evaluation = set(roles["evaluation"])
        ensure(not (evaluation_seen & evaluation),
               f"Evaluation patient appears in two folds: {fold}")
        evaluation_seen.update(evaluation)
        residual_outputs = [output for output in doc["regional_outputs"]
                            if output["role"] == "residual" and
                            output["arm"] == "local_plus_section_mean"]
        ensure(receipt["scalar_fit_attempts"] == fold, "Scalar attempt sequence differs")
        receipt["scalar_fit_attempts"] += 1
        receipt["active_fold"] = fold
        replace_receipt(receipt)
        fit = fit_scalar(residual_outputs, roles["residual"], fold)
        receipt["fold_attempts"].append({"fold": fold, "fit": fit})
        receipt.pop("active_fold")
        replace_receipt(receipt)
        budget.check(f"scalar fit {fold}")
        shape = doc["geometry"]["local_plus_section_mean__raw"]
        ensure(shape.get("status", "available") == "available" and
               shape["shape_fit"]["gene_ids"] == doc["selected_gene_ids"] and
               set(shape["shape_fit"]["residual_patient_ids"]) == set(roles["residual"]),
               f"Saved raw residual bias unavailable or role-mismatched: fold {fold}")
        bias = shape["shape_fit"]["bias"]
        ensure(isinstance(bias, list) and len(bias) == 4 and
               all(isinstance(row, list) and len(row) == 8 for row in bias),
               f"Saved regional bias has wrong shape: fold {fold}")
        bias_delta = [[numeric(bias[j + 1][g], "bias") - numeric(bias[0][g], "bias")
                       for g in range(8)] for j in range(3)]
        fold_sections = []
        for patient in roles["evaluation"]:
            section_ids = sorted(section for section, owner in section_to_patient.items()
                                 if owner == patient)
            ensure(section_ids, f"No evaluation sections for patient {patient}")
            for section in section_ids:
                raw_output = indexed[("local_plus_section_mean", section)]
                observed = contrast_matrix(raw_output["observed_contrast"],
                                           f"observed {section}", observed=True)
                raw = contrast_matrix(raw_output["predicted_contrast"],
                                      f"raw {section}", observed=False)
                predicted = {"raw_main": raw,
                             "main_bias_only": [[raw[j][g] + bias_delta[j][g]
                                                 for g in range(8)] for j in range(3)]}
                if fit["scalar"] is not None:
                    predicted["scaled_main"] = [[fit["scalar"] * raw[j][g]
                                                  for g in range(8)] for j in range(3)]
                for arm, source_arm in SOURCE_ARMS.items():
                    if arm == "raw_main":
                        continue
                    source = indexed[(source_arm, section)]
                    other_observed = contrast_matrix(source["observed_contrast"],
                                                     f"observed {source_arm} {section}",
                                                     observed=True)
                    ensure(same_observed(observed, other_observed),
                           f"Control observed contrast differs in {section}: {source_arm}")
                    predicted[arm] = contrast_matrix(source["predicted_contrast"],
                                                     f"{source_arm} {section}", observed=False)
                metrics = {arm: section_metrics(predicted[arm], observed, config["tau"])
                           if arm in predicted else None for arm in ARMS}
                row = {"fold": fold, "patient_id": patient, "section_id": section,
                       "selected_gene_ids": doc["selected_gene_ids"],
                       "observed_available_contrasts":
                           metrics["raw_main"]["observed_available"],
                       "observed_unavailable_contrasts":
                           metrics["raw_main"]["observed_unavailable"],
                       "scaled_predicted_contrast": predicted.get("scaled_main"),
                       "arms": metrics}
                fold_sections.append(row)
                all_patient_sections[patient].append(row)
        fold_results.append({"fold": fold, "roles": roles,
                             "metadata_sha256": sources[relative],
                             "scalar_fit": fit,
                             "evaluation_section_count": len(fold_sections)})
        budget.check(f"evaluation fold {fold}")
        del doc, indexed
    ensure(receipt["scalar_fit_attempts"] == 5 and patient_universe is not None and
           evaluation_seen == patient_universe and
           len(evaluation_seen) == source_summary["eligible_patient_count"] and
           len(all_patient_sections) == len(evaluation_seen),
           "Five attempts or evaluation patient coverage differ from original R0")
    patient_results = []
    for fold_info in fold_results:
        fold = fold_info["fold"]
        for patient in fold_info["roles"]["evaluation"]:
            arm_metrics = {arm: patient_metrics(all_patient_sections[patient], arm)
                           for arm in ARMS}
            saved = source_summary["endpoint"][str(fold)]["evaluation_patients"][patient]
            for arm, key in (("raw_main", "contrast_mae_equal_section"),
                             ("mean_control", "mean_control_contrast_mae_equal_section"),
                             ("local_only", "local_only_contrast_mae_equal_section")):
                compare_saved(arm_metrics[arm]["mae_equal_section_gene"], saved[key],
                              f"{patient} {arm}")
            patient_results.append({"fold": fold, "patient_id": patient,
                                    "arms": arm_metrics})
    arm_summary = {}
    for arm in ARMS:
        rows = [patient["arms"][arm] for patient in patient_results]
        mae = [row["mae_equal_section_gene"] for row in rows
               if row["mae_equal_section_gene"] is not None]
        mse = [row["mse_equal_section_gene"] for row in rows
               if row["mse_equal_section_gene"] is not None]
        arm_summary[arm] = {"patients_with_mae": len(mae),
                            "patient_mean_mae": mean(mae) if mae else None,
                            "patient_mean_mse": mean(mse) if mse else None,
                            **{key: sum(row[key] for row in rows if row[key] is not None) if
                               any(row[key] is not None for row in rows) else None for key in
                               ("contrasts_total", "observed_available",
                                "observed_unavailable", "observed_true",
                                "issued_total", "issued_evaluable", "issued_unknown",
                                "correct", "wrong", "missed_true")}}
    required = len(patient_universe)
    paired = [patient for patient in patient_results if
              patient["arms"]["raw_main"]["mae_equal_section_gene"] is not None and
              patient["arms"]["scaled_main"]["mae_equal_section_gene"] is not None]
    improvement = mean(patient["arms"]["raw_main"]["mae_equal_section_gene"] -
                       patient["arms"]["scaled_main"]["mae_equal_section_gene"]
                       for patient in paired) if len(paired) == required else None
    controls = []
    if improvement is not None:
        for arm in ("mean_control", "local_only", "main_smoothing_only", "main_bias_only"):
            if arm_summary[arm]["patient_mean_mae"] is not None and \
                    arm_summary[arm]["patient_mean_mae"] <= arm_summary["scaled_main"]["patient_mean_mae"]:
                controls.append(arm)
    count_comparison = {}
    for key in ("correct", "wrong"):
        raw_count = mean(patient["arms"]["raw_main"][f"{key}_claims_per_section"]
                         for patient in paired) if len(paired) == required else None
        scaled_count = mean(patient["arms"]["scaled_main"][f"{key}_claims_per_section"]
                            for patient in paired) if len(paired) == required else None
        count_comparison[key] = {"raw": raw_count, "scaled": scaled_count,
                                 "scaled_minus_raw": scaled_count - raw_count
                                 if raw_count is not None else None}
    wrong_increased = (count_comparison["wrong"]["scaled_minus_raw"] > 0
                       if count_comparison["wrong"]["scaled_minus_raw"] is not None else None)
    interpretation = ("Unavailable: at least one evaluation patient lacks a fitted scalar or paired MAE."
                      if improvement is None else
                      "Nonpositive paired patient-mean MAE improvement closes global amplitude correction as a useful point-error remedy in this cohort."
                      if improvement <= 0 else
                      "Positive paired MAE improvement supports only ordinary amplitude calibration in adaptive development; no conditional-geometry expansion follows.")
    result = {"schema": "virtualst.r0_amplitude_result.v1", "status": "complete",
        "config_sha256": hash_file(CONFIG_PATH), "source_sha256": sources,
        "folds": fold_results, "patients": patient_results,
        "evaluation_sections": [section for patient in all_patient_sections.values()
                                for section in patient],
        "arms": arm_summary,
        "patient_balanced_counts_per_section": count_comparison,
        "primary": {"improvement": improvement, "paired_patients": len(paired),
                    "required_patients": required,
                    "stop_interpretation": interpretation,
                    "wrong_claims_increased": wrong_increased,
                    "correct_claims_increased_without_wrong_increase":
                        count_comparison["correct"]["scaled_minus_raw"] > 0 and
                        wrong_increased is False if improvement is not None else None,
                    "absorbing_controls": controls},
        "interpretation": "adaptive contrast-level simple control; not calibrated risk, confirmation, or novelty"}
    return result


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if RECEIPT_PATH.exists() or RESULT_PATH.exists() or REPORT_PATH.exists():
        raise FileExistsError("R0A receipt/result/report exists; refusing a second attempt or overwrite")
    receipt = {"schema": "virtualst.r0_amplitude_receipt.v1", "status": "running",
               "started_at_utc": utc(), "config_sha256": hash_file(CONFIG_PATH),
               "runner_sha256": hash_file(Path(__file__).resolve()),
               "scalar_fit_attempts": 0, "fold_attempts": [],
               "source_hashes_verified": [], "interpretation": "one registered adaptive diagnostic"}
    exclusive_write(RECEIPT_PATH, json_bytes(receipt))
    budget = None
    try:
        config = read_json(CONFIG_PATH)
        budget = Budget(config)
        budget.check("start")
        result = execute(config, receipt, budget)
        report = render_report(result)
        result_data = json_bytes(result)
        report_data = report.encode("utf-8")
        budget.check("before output", planned_bytes=len(result_data) + len(report_data) + 4096)
        exclusive_write(RESULT_PATH, result_data)
        exclusive_write(REPORT_PATH, report_data)
        final = budget.check("after output")
        receipt.update({"status": "complete", "finished_at_utc": utc(),
                        "result_sha256": hash_file(RESULT_PATH),
                        "report_sha256": hash_file(REPORT_PATH),
                        "resources": final})
        budget.check("before completion receipt", planned_bytes=len(json_bytes(receipt)))
        replace_receipt(receipt)
        print(json.dumps({"status": "complete", "scalar_fit_attempts": 5,
                          "primary_improvement": result["primary"]["improvement"],
                          "result": str(RESULT_PATH.relative_to(ROOT)),
                          "report": str(REPORT_PATH.relative_to(ROOT))}))
        return 0
    except BaseException as error:
        receipt.update({"status": "failed", "finished_at_utc": utc(),
                        "failure_type": type(error).__name__,
                        "failure_message": str(error)})
        if budget is not None:
            try:
                receipt["resources_at_failure"] = budget.snapshot()
            except Exception as snapshot_error:
                receipt["resource_snapshot_error"] = str(snapshot_error)
        replace_receipt(receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
