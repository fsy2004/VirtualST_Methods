"""Audit and summarize the completed, frozen R0 descriptive readout.

This reads saved artifacts only. It neither fits a model nor changes any R0
decision. The two small outputs are created exclusively and never overwritten.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "manifests/r0_run_config.json"
AUDIT_PATH = ROOT / "experiments/R0_STNET/descriptive_results_audit.json"
REPORT_PATH = ROOT / "outputs/R0_DESCRIPTIVE_RESULTS.md"
VARIANTS = (
    "local_plus_section_mean__raw",
    "local_plus_section_mean__bias_only",
    "local_plus_section_mean_smoothed__raw",
)
VARIANT_LABELS = ("raw", "bias only", "smoothing only")
SHAPES = ("propagated_diagonal_regional", "propagated_half_shrinkage")
ALL_SHAPES = ("diagonal_query", *SHAPES)
ROLES = ("mean_fit", "tuning", "residual", "evaluation")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_hash(path: Path, expected: str, name: str) -> str:
    require(isinstance(expected, str) and len(expected) == 64, f"Missing {name} hash")
    require(path.is_file(), f"Missing {name}: {path}")
    observed = file_hash(path)
    require(observed == expected, f"{name} SHA-256 mismatch: {path}")
    return observed


def inside(relative: str) -> Path:
    require(isinstance(relative, str), "Artifact path must be a string")
    candidate = Path(relative)
    require(not candidate.is_absolute() and ".." not in candidate.parts,
            f"Unsafe artifact path: {relative}")
    resolved = (ROOT / candidate).resolve()
    require(resolved.is_relative_to(ROOT), f"Artifact escapes repository: {relative}")
    return resolved


def optional_mean(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return mean(present) if present else None


def close(saved: float | None, observed: float | None, where: str) -> None:
    if saved is None or observed is None:
        require(saved is None and observed is None, f"Availability mismatch: {where}")
    else:
        require(math.isclose(float(saved), observed, rel_tol=1e-10, abs_tol=1e-10),
                f"Value mismatch: {where}")


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = math.floor(index)
    hi = math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def distribution(values: list[float | None]) -> dict[str, float | int | None]:
    present = [float(x) for x in values if x is not None]
    return {"available_patients": len(present), "mean": optional_mean(present),
            "median": quantile(present, 0.5), "q1": quantile(present, 0.25),
            "q3": quantile(present, 0.75)}


def display(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "unavailable"
    if value != 0 and abs(value) < 10 ** (-digits):
        return f"{value:.3g}"
    return f"{value:.{digits}f}"


def report_signature(bad: dict, correct: dict) -> tuple:
    return (bad["section_id"], bad["gene_id"], tuple(bad["targets"]),
            tuple(correct["targets"]))


def inversion_signature(item: dict) -> tuple:
    return (item["section_id"], item["gene_id"], tuple(item["bad_targets"]),
            tuple(item["correct_targets"]))


def score(value: float | None) -> float:
    # The driver serializes an infinite J to null. No score is inferred from RNA.
    return math.inf if value is None else float(value)


def recompute_full_support_pairs(reports: list[dict]) -> tuple[int, set[tuple]]:
    bad = [r for r in reports if r["truth_status"] == "bad"]
    correct = [r for r in reports if r["claim_outcomes"] and
               all(outcome == "correct" for outcome in r["claim_outcomes"])]
    feasible = 0
    inverted: set[tuple] = set()
    for b in bad:
        for c in correct:
            if b["gene_id"] != c["gene_id"] or len(b["targets"]) != len(c["targets"]):
                continue
            # The common support is a subset of the complete retained section.
            feasible += 1
            if score(b["score_j"]) > score(c["score_j"]):
                inverted.add(report_signature(b, c))
    return feasible, inverted


def verify_roles(freeze: dict) -> tuple[dict[int, dict], dict[str, dict], dict[str, list[str]]]:
    sections = freeze["eligible_sections"]
    by_section = {item["section"]: item for item in sections}
    require(len(by_section) == len(sections), "Duplicate frozen section")
    by_patient: dict[str, list[str]] = defaultdict(list)
    for item in sections:
        by_patient[item["patient"]].append(item["section"])
        require(len(item["retained_spot_ids"]) == item["coordinate_count_intersection_count"],
                f"Frozen spot count mismatch: {item['section']}")
    patients = set(by_patient)
    roles = {int(item["fold"]): item for item in freeze["patient_roles"]}
    require(set(roles) == set(range(5)), "Expected five frozen outer folds")
    evaluation_seen: list[str] = []
    for fold, item in roles.items():
        require(item["seed"] == freeze["seed"], f"Seed mismatch in fold {fold}")
        groups = [set(item[key]) for key in ROLES]
        require(sum(map(len, groups)) == len(set.union(*groups)) == len(patients),
                f"Overlapping or incomplete patient roles in fold {fold}")
        require(set.union(*groups) == patients, f"Patient universe mismatch in fold {fold}")
        require(set(item["frozen_patient_order"]) == patients,
                f"Frozen order mismatch in fold {fold}")
        evaluation_seen.extend(item["evaluation"])
    require(len(evaluation_seen) == len(patients) and set(evaluation_seen) == patients,
            "Evaluation patients do not partition the cohort exactly once")
    return roles, by_section, by_patient


def verify_fold(fold_doc: dict, expected_roles: dict, by_section: dict[str, dict],
                common_genes: set[str]) -> dict[str, dict]:
    fold_id = expected_roles["fold"]
    require(fold_doc["roles"] == expected_roles, f"Role mismatch in fold {fold_id}")
    genes = fold_doc["selected_gene_ids"]
    require(len(genes) == 8 and len(set(genes)) == 8 and set(genes) <= common_genes,
            f"Gene panel mismatch in fold {fold_id}")
    require(fold_doc["ridge_fit_count"] == 8, f"Fit count mismatch in fold {fold_id}")
    outputs = fold_doc["regional_outputs"]
    expected_arms = {"local_plus_section_mean", "local_plus_section_mean_smoothed",
                     "local_only", "local_only_smoothed", "mean_control"}
    seen = set()
    main_evaluation: dict[str, dict] = {}
    for output in outputs:
        section = output["section_id"]
        arm = output["arm"]
        patient = output["patient_id"]
        role = output["role"]
        require(section in by_section and by_section[section]["patient"] == patient,
                f"Section/patient mismatch in fold {fold_id}: {section}")
        require(arm in expected_arms and role in ROLES and patient in expected_roles[role],
                f"Arm/role mismatch in fold {fold_id}: {section}")
        require(output["fold"] == fold_id and output["gene_ids"] == genes,
                f"Fold/gene mismatch in regional output {section}")
        require(output["spot_ids"] == by_section[section]["retained_spot_ids"],
                f"Frozen spot IDs mismatch in regional output {section}")
        key = (section, arm)
        require(key not in seen, f"Duplicate section/arm in fold {fold_id}: {key}")
        seen.add(key)
        if role == "evaluation" and arm == "local_plus_section_mean":
            main_evaluation[section] = output
    require(len(seen) == len(by_section) * len(expected_arms),
            f"Missing regional outputs in fold {fold_id}")
    expected_evaluation = {section for section, item in by_section.items()
                           if item["patient"] in expected_roles["evaluation"]}
    require(set(main_evaluation) == expected_evaluation,
            f"Evaluation output coverage mismatch in fold {fold_id}")
    return main_evaluation


def audit_geometry(fold_doc: dict, expected_roles: dict, by_section: dict[str, dict]) -> tuple[dict, dict]:
    fold_id = expected_roles["fold"]
    evaluation = expected_roles["evaluation"]
    expected_sections = {section for section, item in by_section.items()
                         if item["patient"] in evaluation}
    variants: dict[str, dict] = {}
    pairs_by_variant: dict[str, dict[str, set[tuple] | None]] = {}
    for variant in VARIANTS:
        geometry = fold_doc["geometry"][variant]
        status = geometry.get("status", "available")
        if status != "available":
            require(status == "unavailable_missing_complete_residual",
                    f"Unexpected geometry status in fold {fold_id}: {status}")
            variants[variant] = {"status": status,
                                 "missing_residual_patients": geometry["missing_residual_patients"]}
            pairs_by_variant[variant] = {patient: None for patient in evaluation}
            continue
        require(geometry["fold"] == fold_id and set(geometry["report_families"]) == set(ALL_SHAPES),
                f"Geometry fold or shape mismatch in fold {fold_id}")
        require(set(geometry["report_families"][SHAPES[0]]) == expected_sections,
                f"Geometry section coverage mismatch in fold {fold_id}")
        full_audits: dict[tuple[str, str], dict] = {}
        half_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
        for item in geometry["inversion_audits"]:
            section, patient, shape = item["section_id"], item["patient_id"], item["shape_name"]
            require(section in expected_sections and by_section[section]["patient"] == patient
                    and shape in ALL_SHAPES, f"Inversion audit identity mismatch in fold {fold_id}")
            fraction = item["cost_fraction"]
            require(fraction in (0.5, 1.0), f"Unexpected cost cap in fold {fold_id}")
            require(item["inversion_count"] == len(item["inversions"]) and
                    0 <= item["inversion_count"] <= item["feasible_matched_pair_count"],
                    f"Inversion audit denominator mismatch in fold {fold_id}")
            if fraction == 1.0:
                key = (shape, section)
                require(key not in full_audits, f"Duplicate full-support inversion audit in fold {fold_id}")
                full_audits[key] = item
            else:
                half_counts.setdefault(shape, {}).setdefault(patient,
                    {"feasible": 0, "inversions": 0})
                half_counts[shape][patient]["feasible"] += item["feasible_matched_pair_count"]
                half_counts[shape][patient]["inversions"] += item["inversion_count"]
        require(set(full_audits) == {(shape, section) for shape in ALL_SHAPES
                                      for section in expected_sections},
                f"Full-support audit coverage mismatch in fold {fold_id}")
        shape_patient_pairs: dict[str, dict[str, set[tuple]]] = {
            shape: {patient: set() for patient in evaluation} for shape in ALL_SHAPES}
        shape_patient_counts: dict[str, dict[str, dict[str, int]]] = {
            shape: {patient: {"feasible": 0, "inversions": 0} for patient in evaluation}
            for shape in ALL_SHAPES}
        truth_counts = {"good": 0, "bad": 0, "unknown": 0}
        for shape in ALL_SHAPES:
            require(set(geometry["report_families"][shape]) == expected_sections,
                    f"Report family coverage mismatch in fold {fold_id}: {shape}")
            for section in expected_sections:
                patient = by_section[section]["patient"]
                reports = geometry["report_families"][shape][section]
                for report in reports:
                    require(report["section_id"] == section and report["patient_id"] == patient,
                            f"Report identity mismatch in fold {fold_id}: {section}")
                    if shape == SHAPES[0]:
                        require(report["truth_status"] in truth_counts,
                                f"Unexpected report truth status in fold {fold_id}")
                        truth_counts[report["truth_status"]] += 1
                feasible, inversions = recompute_full_support_pairs(reports)
                saved = full_audits[(shape, section)]
                saved_pairs = {inversion_signature(item) for item in saved["inversions"]}
                require(feasible == saved["feasible_matched_pair_count"] and
                        inversions == saved_pairs and len(saved_pairs) == saved["inversion_count"],
                        f"Saved inversion audit differs from report families: fold {fold_id}, {section}, {shape}")
                shape_patient_pairs[shape][patient].update(inversions)
                shape_patient_counts[shape][patient]["feasible"] += feasible
                shape_patient_counts[shape][patient]["inversions"] += len(inversions)
        common = {patient: (shape_patient_pairs[SHAPES[0]][patient] &
                            shape_patient_pairs[SHAPES[1]][patient])
                  if all(shape_patient_counts[shape][patient]["feasible"] > 0
                         for shape in SHAPES) else None
                  for patient in evaluation}
        variants[variant] = {"status": "available",
            "report_truth_denominators_one_propagated_shape": truth_counts,
            "full_support_by_shape_patient": shape_patient_counts,
            "half_support_by_shape_patient": half_counts,
            "same_pair_both_propagated_shapes_by_patient":
                {patient: len(common[patient]) if common[patient] is not None else None
                 for patient in evaluation}}
        pairs_by_variant[variant] = common
    qualified = [patient for patient in evaluation
                 if all(pairs_by_variant[variant][patient] is not None and
                        pairs_by_variant[variant][patient] for variant in VARIANTS)]
    return {"variants": variants, "qualified_patients": qualified}, pairs_by_variant


def audit_endpoint(endpoint: dict, roles: dict[int, dict], by_patient: dict[str, list[str]],
                   main_outputs: dict[int, dict[str, dict]]) -> tuple[dict, dict, dict]:
    patient_values: dict[str, dict] = {}
    fold_values: dict[str, dict] = {}
    totals = {key: 0 for key in ("sections", "valid_contrasts", "unknown_contrasts",
                                  "valid_claims", "missed_true_contrasts", "zero_library_spots")}
    for fold_id, role in roles.items():
        saved_fold = endpoint[str(fold_id)]
        saved_patients = saved_fold["evaluation_patients"]
        require(set(saved_patients) == set(role["evaluation"]),
                f"Endpoint patient roles mismatch in fold {fold_id}")
        paired_he = []
        for patient in role["evaluation"]:
            saved = saved_patients[patient]
            sections = saved["sections"]
            require({entry["section"] for entry in sections} == set(by_patient[patient]) and
                    len(sections) == len(by_patient[patient]),
                    f"Endpoint section coverage mismatch for {patient}")
            main = optional_mean([s["contrast_mae"] for s in sections])
            control = optional_mean([s["mean_control_contrast_mae"] for s in sections])
            local = optional_mean([s["local_only_contrast_mae"] for s in sections])
            high = optional_mean([s["he_distance_strata"]["high"] for s in sections])
            low = optional_mean([s["he_distance_strata"]["low"] for s in sections])
            he = high - low if high is not None and low is not None else None
            improvement = control - main if control is not None and main is not None else None
            for key, value in (("contrast_mae_equal_section", main),
                               ("mean_control_contrast_mae_equal_section", control),
                               ("local_only_contrast_mae_equal_section", local),
                               ("he_high_minus_low_threshold_error", he),
                               ("contrast_mae_improvement_vs_mean_control", improvement)):
                close(saved[key], value, f"patient {patient}, {key}")
            if he is not None:
                paired_he.append(he)
            counts = {key: 0 for key in totals}
            for section in sections:
                section_id = section["section"]
                output = main_outputs[fold_id][section_id]
                counts["sections"] += 1
                counts["valid_contrasts"] += section["valid_observed_contrast_count"]
                counts["unknown_contrasts"] += section["unknown_observed_contrast_count"]
                counts["valid_claims"] += section["valid_claim_count"]
                counts["missed_true_contrasts"] += section["unclaimed_true_count"]
                counts["zero_library_spots"] += output["zero_library_spots"]
                require(section["valid_observed_contrast_count"] +
                        section["unknown_observed_contrast_count"] == 24,
                        f"Contrast availability denominator mismatch: {section_id}")
                require(section["valid_claim_count"] <= section["valid_observed_contrast_count"] and
                        section["unclaimed_true_count"] <= section["valid_observed_contrast_count"],
                        f"Claim availability mismatch: {section_id}")
            for key in totals:
                totals[key] += counts[key]
            patient_values[patient] = {"fold": fold_id, "section_count": len(sections),
                "main_mae": main, "mean_control_mae": control, "local_only_mae": local,
                "main_improvement_vs_mean_control": improvement,
                "threshold_error_fraction": saved["threshold_error_fraction_equal_section_gene"],
                "missed_true_fraction": saved["missed_true_fraction_equal_section_gene"],
                "he_high_minus_low_threshold_error": he, **counts}
        fold_he = optional_mean(paired_he)
        close(saved_fold["fold_mean_within_patient_he_high_minus_low_threshold_error"],
              fold_he, f"fold {fold_id} H&E high-minus-low")
        require(saved_fold["patients_with_both_he_distance_strata"] == len(paired_he),
                f"H&E availability mismatch in fold {fold_id}")
        fold_values[str(fold_id)] = {"evaluation_patients": len(role["evaluation"]),
            "patients_with_both_he_strata": len(paired_he),
            "mean_within_patient_he_high_minus_low_threshold_error": fold_he,
            "positive": fold_he is not None and fold_he > 0}
    require(len(patient_values) == sum(len(role["evaluation"]) for role in roles.values()),
            "Endpoint omitted an evaluation patient")
    return patient_values, fold_values, totals


def summarize() -> tuple[dict, str]:
    config = read_json(CONFIG_PATH)
    require(config.get("schema") == "virtualst.r0_run_config.v1" and config.get("seed") == 20260924,
            "Run configuration differs from frozen R0")
    summary_path = inside(config["summary_path"])
    output_dir = inside(config["output_dir"])
    require(summary_path == ROOT / "experiments/R0_STNET/run01.json" and
            output_dir == ROOT / "data/derived/R0_STNET/run01",
            "Result paths are not registered R0 run01")
    receipt = read_json(output_dir / "receipt.json")
    require(receipt.get("status") == "complete",
            "R0 readout is incomplete; no results will be reported")
    summary = read_json(summary_path)
    require(summary.get("schema") == "virtualst.r0_descriptive_summary.v1" and
            summary.get("status") == receipt.get("status") == "complete",
            "R0 readout is incomplete; no results will be reported")
    hashes = {"summary_sha256": checked_hash(summary_path, receipt["summary_sha256"], "summary"),
              "receipt_sha256": file_hash(output_dir / "receipt.json")}
    require(receipt["summary_path"].replace("\\", "/") == config["summary_path"].replace("\\", "/"),
            "Receipt summary path differs from config")
    freeze_path = output_dir / "frozen_pre_fit.json"
    hashes["pre_fit_freeze_sha256"] = checked_hash(
        freeze_path, receipt["pre_fit_freeze_sha256"], "pre-fit freeze")
    freeze = read_json(freeze_path)
    require(freeze["schema"] == "virtualst.r0_pre_fit_freeze.v1" and
            summary["pre_fit_freeze_sha256"] == hashes["pre_fit_freeze_sha256"] and
            freeze["config_sha256"] == file_hash(CONFIG_PATH),
            "Pre-fit freeze is not bound to summary/config")
    hashes["config_sha256"] = freeze["config_sha256"]
    for label, relpath, key in (("protocol", "protocols/R0_STNET_DESCRIPTIVE.md", "protocol_sha256"),
                                ("cohort_qc", config["cohort_qc_path"], "cohort_qc_sha256"),
                                ("source_catalog", config["catalog_manifest_path"],
                                 "catalog_manifest_sha256")):
        expected = config[key]
        checked_hash(inside(relpath), expected, label)
        require(freeze[key] == expected and
                summary[("source_catalog_sha256" if label == "source_catalog" else key)] == expected,
                f"{label} identity differs across configuration, freeze, and result")
        hashes[key] = expected
    roles, by_section, by_patient = verify_roles(freeze)
    feature_artifacts = config["encoder_artifacts"]
    require(len(feature_artifacts) == len(by_section) and
            {item["section"] for item in feature_artifacts} == set(by_section),
            "Frozen encoder artifact coverage differs from eligible sections")
    shared_checked: set[tuple[str, str]] = set()
    for item in feature_artifacts:
        section = by_section[item["section"]]
        require(item["embedding_sha256"] == section["embedding_sha256"] and
                item["encoder_receipt_sha256"] == section["encoder_receipt_sha256"],
                f"Feature identity differs from pre-fit freeze: {item['section']}")
        checked_hash(inside(item["embedding_path"]), item["embedding_sha256"],
                     f"frozen embedding {item['section']}")
        for stem in ("encoder_receipt", "resource_manifest"):
            binding = (item[f"{stem}_path"], item[f"{stem}_sha256"])
            if binding not in shared_checked:
                checked_hash(inside(binding[0]), binding[1], stem)
                shared_checked.add(binding)
    require(summary["eligible_section_count"] == len(by_section) and
            summary["eligible_patient_count"] == len(by_patient) and
            summary["ridge_fit_count"] == receipt["ridge_fit_count"] == 40,
            "Cohort or fit count differs from frozen plan")
    require(summary["excluded_sections"] == freeze["excluded_sections"],
            "Excluded section ledger differs from pre-fit freeze")
    require(summary["total_cpu_seconds"] >= 0 and
            summary["count_cache_bytes_at_completion"] >= 0,
            "Invalid resource accounting in result")
    artifacts = {int(item["fold"]): item for item in summary["fold_artifacts"]}
    require(set(artifacts) == set(roles) and len(summary["fold_artifacts"]) == 5,
            "Fold artifact index does not match frozen folds")
    fold_geometry: dict[str, dict] = {}
    main_outputs: dict[int, dict[str, dict]] = {}
    common_genes = set(freeze["common_gene_ids"])
    for fold_id in sorted(roles):
        item = artifacts[fold_id]
        require(item["metadata_file"] == f"fold_{fold_id}.json" and
                item["spot_prediction_file"] == f"fold_{fold_id}_spot_predictions.npz",
                f"Unexpected fold artifact name: {fold_id}")
        metadata_path = output_dir / item["metadata_file"]
        spot_path = output_dir / item["spot_prediction_file"]
        checked_hash(metadata_path, item["metadata_sha256"], f"fold {fold_id} metadata")
        checked_hash(spot_path, item["spot_prediction_sha256"], f"fold {fold_id} spot predictions")
        fold_doc = read_json(metadata_path)
        require(fold_doc["spot_prediction_sha256"] == item["spot_prediction_sha256"] and
                fold_doc["spot_prediction_file"] == item["spot_prediction_file"],
                f"Fold {fold_id} spot prediction binding mismatch")
        main_outputs[fold_id] = verify_fold(fold_doc, roles[fold_id], by_section, common_genes)
        geometry, _ = audit_geometry(fold_doc, roles[fold_id], by_section)
        fold_geometry[str(fold_id)] = geometry
        compact = fold_doc["geometry_patient_summary"]
        require(set(compact["patients_with_shared_pair_in_all_three_variants"]) ==
                set(geometry["qualified_patients"]),
                f"Compact geometry qualification mismatch in fold {fold_id}")
        require(summary["fold_geometry_summary"][str(fold_id)] == compact,
                f"Summary/fold geometry mismatch in fold {fold_id}")
    patient_values, fold_values, totals = audit_endpoint(
        summary["endpoint"], roles, by_patient, main_outputs)
    improvements = [item["main_improvement_vs_mean_control"] for item in patient_values.values()]
    patient_mean_improvement = optional_mean(improvements)
    qualifying_by_fold = {fold: entry["qualified_patients"] for fold, entry in fold_geometry.items()}
    qualifying_patients = {patient for ids in qualifying_by_fold.values() for patient in ids}
    qualifying_folds = sum(bool(ids) for ids in qualifying_by_fold.values())
    positive_he_folds = [fold for fold, item in fold_values.items() if item["positive"]]
    criteria = {
        "patient_mean_main_mae_lower_than_mean_control":
            patient_mean_improvement is not None and patient_mean_improvement > 0,
        "six_patients_across_three_folds_have_shared_pair_in_all_variants":
            len(qualifying_patients) >= 6 and qualifying_folds >= 3,
        "positive_within_patient_he_high_minus_low_error_in_three_folds":
            len(positive_he_folds) >= 3,
    }
    gate_met = all(criteria.values())
    saved_gate = summary["descriptive_entry_gate"]
    require(saved_gate["criteria"] == criteria and saved_gate["descriptive_entry_gate_met"] == gate_met,
            "Independent gate recomputation differs from driver summary")
    close(saved_gate["patient_mean_mae_improvement"], patient_mean_improvement,
          "patient-mean MAE improvement")
    require(saved_gate["qualifying_patient_count"] == len(qualifying_patients) and
            saved_gate["qualifying_fold_count"] == qualifying_folds and
            set(saved_gate["he_positive_fold_ids"]) == set(positive_he_folds),
            "Driver gate counts differ from independent recomputation")
    for fold, ids in qualifying_by_fold.items():
        require(set(saved_gate["qualifying_patient_ids_by_fold"][fold]) == set(ids),
                f"Driver gate patient IDs differ in fold {fold}")
    patient_rows = []
    for fold_id in sorted(roles):
        for patient in roles[fold_id]["evaluation"]:
            row = dict(patient_id=patient, **patient_values[patient])
            row["same_pair_inversions_by_variant"] = {
                variant: fold_geometry[str(fold_id)]["variants"][variant].get(
                    "same_pair_both_propagated_shapes_by_patient", {}).get(patient)
                for variant in VARIANTS}
            row["qualifies_in_all_three_variants"] = patient in qualifying_by_fold[str(fold_id)]
            patient_rows.append(row)
    distributions = {"main_mae": distribution([r["main_mae"] for r in patient_rows]),
        "mean_control_mae": distribution([r["mean_control_mae"] for r in patient_rows]),
        "local_only_mae": distribution([r["local_only_mae"] for r in patient_rows]),
        "main_improvement_vs_mean_control": distribution(improvements),
        "he_high_minus_low_threshold_error": distribution(
            [r["he_high_minus_low_threshold_error"] for r in patient_rows])}
    availability = {"eligible_patients": len(by_patient), "eligible_sections": len(by_section),
        "eligible_paired_spots": sum(len(x["retained_spot_ids"]) for x in by_section.values()),
        "coordinate_ids": sum(x["coordinate_id_count"] for x in by_section.values()),
        "coordinate_only_ids": sum(len(x["excluded_coordinate_ids"]) for x in by_section.values()),
        "count_ids": sum(x["count_id_count"] for x in by_section.values()),
        "count_only_ids": sum(len(x["excluded_count_ids"]) for x in by_section.values()),
        "excluded_section_count": len(freeze["excluded_sections"]),
        "evaluation": totals,
        "patient_mae_available": sum(r["main_improvement_vs_mean_control"] is not None
                                     for r in patient_rows),
        "patient_he_strata_available": sum(r["he_high_minus_low_threshold_error"] is not None
                                           for r in patient_rows),
        "geometry_available_folds_by_variant": {
            variant: sum(fold_geometry[str(f)]["variants"][variant]["status"] == "available"
                         for f in roles) for variant in VARIANTS}}
    truth = {"good": 0, "bad": 0, "unknown": 0}
    for fold_id in roles:
        variant = fold_geometry[str(fold_id)]["variants"][VARIANTS[0]]
        if variant["status"] == "available":
            for status, count in variant["report_truth_denominators_one_propagated_shape"].items():
                truth[status] += count
    availability["raw_report_truth_one_propagated_shape"] = truth
    audit = {"schema": "virtualst.r0_descriptive_results_audit.v1", "source_run":
        "experiments/R0_STNET/run01.json", "source_hashes": hashes,
        "verification": "registered source and feature hashes, roles, fold artifacts, full-support report-pair audits and fixed gate matched",
        "resource_limits": {"cpu_seconds": config["max_readout_cpu_seconds"],
            "observed_cpu_seconds": summary["total_cpu_seconds"],
            "cpu_within_limit": summary["total_cpu_seconds"] <= config["max_readout_cpu_seconds"],
            "count_cache_bytes": config["max_count_cache_bytes"],
            "observed_count_cache_bytes": summary["count_cache_bytes_at_completion"],
            "count_cache_within_limit":
                summary["count_cache_bytes_at_completion"] <= config["max_count_cache_bytes"]},
        "availability": availability, "distributions": distributions,
        "patient_results": patient_rows, "fold_he_effects": fold_values,
        "fold_geometry": fold_geometry,
        "independent_descriptive_entry_gate": {"met": gate_met, "criteria": criteria,
            "patient_mean_mae_improvement": patient_mean_improvement,
            "qualifying_patient_count": len(qualifying_patients),
            "qualifying_fold_count": qualifying_folds,
            "positive_he_fold_count": len(positive_he_folds)},
        "limits": ["Adaptive patient-held-out development only.",
                   "Fixed-q curves are descriptive, not calibrated releases.",
                   "No independent final-calibration patients or finite 95% coverage claim.",
                   "Original image/RNA registration, scanner calibration, block independence, and encoder pretraining overlap remain unverified."]}
    return audit, render_report(audit, summary)


def render_report(audit: dict, summary: dict) -> str:
    availability = audit["availability"]
    ev = availability["evaluation"]
    gate = audit["independent_descriptive_entry_gate"]
    lines = ["# R0 ST-Net descriptive results", "",
        "This is a frozen, patient-held-out **development** readout of the registered ST-Net source.",
        "It is not final confirmation, a calibrated release, or a claim of method superiority.", "",
        "## Provenance and availability", "",
        f"- Source result: `experiments/R0_STNET/run01.json` "
        f"(SHA-256 `{audit['source_hashes']['summary_sha256']}`).",
        f"- Pre-fit freeze: `data/derived/R0_STNET/run01/frozen_pre_fit.json` "
        f"(SHA-256 `{audit['source_hashes']['pre_fit_freeze_sha256']}`).",
        f"- Eligible support: {availability['eligible_patients']} author-reported patient groups, "
        f"{availability['eligible_sections']} sections, {availability['eligible_paired_spots']:,} paired spots. "
        f"{availability['excluded_section_count']} structurally reviewed "
        f"{'section was' if availability['excluded_section_count'] == 1 else 'sections were'} excluded.",
        f"- Exact ID join: {availability['coordinate_only_ids']:,}/{availability['coordinate_ids']:,} "
        f"coordinate IDs lack counts; {availability['count_only_ids']:,}/{availability['count_ids']:,} "
        "count IDs lack coordinates. These are retained as separate availability denominators.",
        f"- Evaluation: {ev['sections']} sections; {ev['valid_contrasts']:,} observed contrasts "
        f"and {ev['unknown_contrasts']:,} unavailable contrasts; {ev['valid_claims']:,} "
        f"evaluable issued claims, {ev['missed_true_contrasts']:,} unclaimed true contrasts, "
        f"and {ev['zero_library_spots']:,} zero-library spot occurrences.",
        f"- Fits: {summary['ridge_fit_count']} ridge fits, "
        f"{summary['total_cpu_seconds']:.1f} total CPU seconds "
        f"({'within' if audit['resource_limits']['cpu_within_limit'] else 'above'} the registered "
        f"{audit['resource_limits']['cpu_seconds']}-second ceiling). "
        "All five fold metadata and spot-prediction files matched their registered hashes.",
        f"- Geometry availability across five folds: raw "
        f"{availability['geometry_available_folds_by_variant'][VARIANTS[0]]}/5, bias only "
        f"{availability['geometry_available_folds_by_variant'][VARIANTS[1]]}/5, smoothing only "
        f"{availability['geometry_available_folds_by_variant'][VARIANTS[2]]}/5. "
        "Using one propagated shape to count each raw report once, labeled good/bad/unknown "
        f"reports total {availability['raw_report_truth_one_propagated_shape']['good']:,}/"
        f"{availability['raw_report_truth_one_propagated_shape']['bad']:,}/"
        f"{availability['raw_report_truth_one_propagated_shape']['unknown']:,}.", "",
        "## Fixed descriptive entry gate", "",
        f"**{'Met' if gate['met'] else 'Not met'}**. The gate was recomputed from saved "
        "section and report-family values, then checked against the driver's result.", "",
        "| Criterion | Observed | Result |", "|---|---:|---|",
        f"| Patient-mean main MAE improvement versus mean control | "
        f"{display(gate['patient_mean_mae_improvement'])} over "
        f"{availability['patient_mae_available']}/{availability['eligible_patients']} patients | "
        f"{'pass' if gate['criteria']['patient_mean_main_mae_lower_than_mean_control'] else 'fail or unavailable'} |",
        f"| Same report pair inverted under both propagated shapes in each of raw, bias-only, "
        f"and smoothing-only variants | {gate['qualifying_patient_count']} patients / "
        f"{gate['qualifying_fold_count']} folds (requires 6 / 3) | "
        f"{'pass' if gate['criteria']['six_patients_across_three_folds_have_shared_pair_in_all_variants'] else 'not met; sparse matched pairs'} |",
        f"| Positive within-patient H&E high-minus-low threshold-error effect | "
        f"{gate['positive_he_fold_count']} folds (requires 3) | "
        f"{'pass' if gate['criteria']['positive_within_patient_he_high_minus_low_error_in_three_folds'] else ('unavailable' if availability['patient_he_strata_available'] == 0 else 'not met')} |",
        "", "The inversion criterion uses the same bad/correct report pair within each variant "
        "for both propagated regional shapes at the 100% support cap. A missing fold geometry "
        "or zero feasible pairs supplies no qualifying evidence.", "",
        "## Patient-level point and inversion results", "",
        "MAE values average genes within section, then sections within patient. Positive "
        "improvement means lower main MAE than the mean control. `NA` denotes unavailable "
        "geometry, zero feasible matched pairs in either required propagated shape, or "
        "unavailable point evidence. A numeric zero means feasible pairs existed in both "
        "shapes but none inverted as the same pair.", "",
        "| Fold | Patient | Sections | Main MAE | Mean control | Local only | Improvement | "
        "Raw shared inversions | Bias shared inversions | Smooth shared inversions | All variants |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|" ]
    for row in audit["patient_results"]:
        counts = row["same_pair_inversions_by_variant"]
        pair_cells = ["NA" if counts[v] is None else str(counts[v]) for v in VARIANTS]
        lines.append(f"| {row['fold']} | {row['patient_id']} | {row['section_count']} | "
            f"{display(row['main_mae'])} | {display(row['mean_control_mae'])} | "
            f"{display(row['local_only_mae'])} | "
            f"{display(row['main_improvement_vs_mean_control'])} | "
            f"{' | '.join(pair_cells)} | "
            f"{'yes' if row['qualifies_in_all_three_variants'] else 'no'} |")
    lines.extend(["", "At the primary 100% support cap, feasible matched pairs and "
                  "inversions retain their own denominators by fitted shape:", "",
                  "| Variant | Shape | Available folds | Patients with feasible pairs | Feasible pairs | Inversions |",
                  "|---|---|---:|---:|---:|---:|"])
    for variant, label in zip(VARIANTS, VARIANT_LABELS):
        for shape in SHAPES:
            available = 0
            patients_with_pairs = 0
            feasible = 0
            inverted = 0
            for fold in audit["fold_geometry"].values():
                item = fold["variants"][variant]
                if item["status"] != "available":
                    continue
                available += 1
                for patient_counts in item["full_support_by_shape_patient"][shape].values():
                    feasible += patient_counts["feasible"]
                    inverted += patient_counts["inversions"]
                    patients_with_pairs += patient_counts["feasible"] > 0
            lines.append(f"| {label} | `{shape}` | {available}/5 | "
                         f"{patients_with_pairs}/{availability['eligible_patients']} | "
                         f"{feasible if available else 'NA'} | "
                         f"{inverted if available else 'NA'} |")
    lines.append("A zero feasible-pair denominator is unavailable inversion evidence; "
                 "it is not evidence that all comparable reports ranked correctly.")
    lines.extend(["", "Across equally weighted patients:", "",
        "| Quantity | Available patients | Mean | Median | IQR |",
        "|---|---:|---:|---:|---:|"])
    for key, label in (("main_mae", "Main contrast MAE"),
                       ("mean_control_mae", "Mean-control contrast MAE"),
                       ("local_only_mae", "Local-only contrast MAE"),
                       ("main_improvement_vs_mean_control", "Main improvement"),
                       ("he_high_minus_low_threshold_error", "H&E high-minus-low error")):
        item = audit["distributions"][key]
        interval = (f"{display(item['q1'])} to {display(item['q3'])}"
                    if item["q1"] is not None else "unavailable")
        lines.append(f"| {label} | {item['available_patients']} | {display(item['mean'])} | "
                     f"{display(item['median'])} | {interval} |")
    lines.extend(["", "## H&E-distance stratification", "",
        "The split uses the frozen mean-fit lower weighted median of distances between "
        "regional mean local embeddings. Effects average high and low error fractions "
        "within each evaluable patient, then patients within a fold.", "",
        "| Fold | Patients with both strata / evaluation patients | High minus low | Positive |",
        "|---:|---:|---:|---|"])
    for fold, item in sorted(audit["fold_he_effects"].items()):
        verdict = ("unavailable" if item["mean_within_patient_he_high_minus_low_threshold_error"]
                   is None else ("yes" if item["positive"] else "no"))
        lines.append(f"| {fold} | {item['patients_with_both_he_strata']}/"
                     f"{item['evaluation_patients']} | "
                     f"{display(item['mean_within_patient_he_high_minus_low_threshold_error'])} | "
                     f"{verdict} |")
    lines.extend(["", "## Interpretation limits", "",
        "The measured ST values are processed capture observations on the exact paired "
        "support, not an error-free biological field. Patient labels come from the source; "
        "tissue-block independence, original registration, scanner calibration, and "
        "encoder-pretraining overlap remain unresolved. The registered five outer folds "
        "have no independent final-calibration role. Fixed `q` values 0, 1, 4, and 9 "
        "are descriptive sensitivity settings, not calibrated releases or a finite 95% "
        "coverage guarantee. The small regional assay does not establish whole-slide "
        "performance, clinical utility, or novelty.", "",
        "Machine-readable denominators, fold/variant availability, propagated-shape "
        "inversion counts, and verification receipts are in "
        "`experiments/R0_STNET/descriptive_results_audit.json`.", ""])
    return "\n".join(lines)


def main() -> int:
    if AUDIT_PATH.exists() or REPORT_PATH.exists():
        raise FileExistsError("Descriptive report or audit already exists; refusing overwrite")
    audit, report = summarize()
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(report)
    print(json.dumps({"status": "complete", "gate_met":
                      audit["independent_descriptive_entry_gate"]["met"],
                      "audit": str(AUDIT_PATH.relative_to(ROOT)),
                      "report": str(REPORT_PATH.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
