"""C15-R2 guarded single-run entry point; never runs scientific work on import.

One charged invocation runs the 18 literals before fitting. The real phase
writes a complete fit checkpoint before reading any evaluation RNA. The
external controller enforces combined R1+R2 cumulative resource caps.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

for _thread_environment in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_environment] = "1"

import numpy as np


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.c15_nativefield_adapter_r2 import (  # noqa: E402
    R0Fold0Adapter, REGISTERED_FOLD0, directed_four_neighbors, native_region_means,
    between_region_variance,
)
from src.c15_nativefield_relation import (  # noqa: E402
    DIRECT_ARM, EVALUATION_PATIENTS, FIT_PATIENTS, FIXED_ARMS, IDENTITY_ARM,
    NATIVE_FITTED_ARMS, SectionPair, build_section_basis, fit_all_models,
    fit_candidate_identity, predict_direct, predict_native, question_cost,
    question_scale, question_truth, questions_for_deployment, strict_split_quantile,
)


def file_sha(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_read(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def _relative_path(relative: str) -> Path:
    path = (REPO / relative).resolve(strict=True)
    path.relative_to(REPO)
    return path


def verify_source_lock() -> dict:
    lock = json_read(HERE / "source_lock.json")
    if lock.get("schema") != "virtualst.c15_r2_source_lock.v1":
        raise ValueError("missing accepted C15-R2 source lock")
    for relative, expected in lock.get("sha256", {}).items():
        if file_sha(_relative_path(relative)) != expected:
            raise ValueError(f"locked source changed: {relative}")
    if len(lock.get("sha256", {})) < 10:
        raise ValueError("incomplete source lock")
    return lock


def verify_input_manifest(adapter: R0Fold0Adapter, config: dict, manifest: dict) -> list[dict]:
    if (config.get("schema") != "virtualst.c15_r1_execution_config.v1" or
            manifest.get("schema") != "virtualst.c15_r1_input_manifest.v1" or
            manifest.get("fold") != config.get("fold") or config.get("fold") != 0 or
            tuple(config.get("fit_patients", ())) != FIT_PATIENTS or
            tuple(config.get("evaluation_patients", ())) != EVALUATION_PATIENTS or
            tuple(manifest.get("fit_patients", ())) != FIT_PATIENTS or
            tuple(manifest.get("evaluation_patients", ())) != EVALUATION_PATIENTS):
        raise ValueError("input manifest/frozen fold role mismatch")
    sources = manifest["source_artifacts"]
    binding = adapter.binding
    for stem in ("config", "qc", "prefit", "fold", "predictions"):
        if sources[f"{stem}_sha256"] != getattr(binding, f"{stem}_sha256"):
            raise ValueError("registered source SHA mismatch")
        if file_sha(_relative_path(sources[f"{stem}_path"])) != sources[f"{stem}_sha256"]:
            raise ValueError("registered source bytes changed")
    eligible = {s["section"]: s for s in adapter.qc["sections"]
                if s["patient"] in (*FIT_PATIENTS, *EVALUATION_PATIENTS) and
                s["review_status"] == "pass_coarse_structural_plausibility"}
    items = manifest.get("sections", ())
    if len(items) != len(eligible) or {s["section_id"] for s in items} != set(eligible):
        raise ValueError("original eligible section set mismatch")
    for item in items:
        section = item["section_id"]
        patient = item["patient_id"]
        role = item["role"]
        if (eligible[section]["patient"] != patient or
                item["retained_spot_count"] != eligible[section]["retained_spot_count"] or
                (patient in FIT_PATIENTS) != (role == "residual") or
                (patient in EVALUATION_PATIENTS) != (role == "evaluation") or
                item["count_meta_path"] != f"data/derived/R0_counts/{section}/counts.json" or
                item["count_npy_path"] != f"data/derived/R0_counts/{section}/counts.npy"):
            raise ValueError("section identity, role or path mismatch")
        if file_sha(_relative_path(item["count_meta_path"])) != item["count_meta_sha256"]:
            raise ValueError("count metadata changed")
        meta = json_read(_relative_path(item["count_meta_path"]))
        if (meta["npy_sha256"] != item["count_npy_sha256"] or
                meta["npy_bytes"] != item["count_npy_bytes"] or
                _relative_path(item["count_npy_path"]).stat().st_size != item["count_npy_bytes"]):
            raise ValueError("count array source binding mismatch")
        # This is an opaque byte/hash pass, including evaluation files. It
        # freezes every input before fitting without decoding evaluation Y.
        if file_sha(_relative_path(item["count_npy_path"])) != item["count_npy_sha256"]:
            raise ValueError("count array bytes changed before fitting")
        artifact = adapter.encoder_artifacts[section]
        if (item["image_path"] != artifact["embedding_path"].replace("\\", "/") or
                item["image_sha256"] != artifact["embedding_sha256"]):
            raise ValueError("frozen image source binding mismatch")
    return sorted(items, key=lambda x: (x["patient_id"], x["section_id"]))


def _portable(value):
    if isinstance(value, np.ndarray):
        return _portable(value.tolist())
    if isinstance(value, np.generic):
        return _portable(value.item())
    if isinstance(value, tuple):
        return [_portable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_portable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def write_json(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(f"immutable output exists: {path.name}")
    data = json.dumps(_portable(obj), ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    with path.open("xb") as handle:
        handle.write(data)
        handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def fit_record(fit) -> dict:
    record = {"arm": getattr(fit, "arm", DIRECT_ARM), "ridge": fit.ridge,
              "h0": fit.h0, "fit_patients": fit.fit_patients,
              "coefficients": fit.coefficients}
    if isinstance(fit.standardizers, dict):
        record["standardizers"] = {
            family: [{"mean": x.mean, "sd": x.sd, "raw_sd": x.raw_sd,
                      "constant": x.constant}
                     for x in items]
            for family, items in fit.standardizers.items()}
    else:
        record["standardizers"] = [
            {"mean": x.mean, "sd": x.sd, "raw_sd": x.raw_sd,
             "constant": x.constant}
            for x in fit.standardizers]
    return record


def _directed_frozen_check(deployment, frozen: np.ndarray) -> float:
    directed = directed_four_neighbors(deployment.xy_pixels, deployment.spot_ids)
    reconstructed = np.vstack([
        np.asarray(deployment.mu)[[i, *neighbors]].mean(axis=0)
        for i, neighbors in enumerate(directed)])
    delta = float(np.max(np.abs(reconstructed - frozen)))
    if not math.isfinite(delta) or delta > 1e-6:
        raise ValueError("STOP-INVALID_INPUT: frozen directed smoother fails source identity")
    return delta


def native_predictions(adapter: R0Fold0Adapter, deployment, models: dict,
                       identity) -> tuple[dict[str, np.ndarray], float]:
    basis = build_section_basis(deployment, models["C15_RELATION"].h0)
    local = adapter.load_frozen_prediction(deployment, "local_only")
    directed = adapter.load_frozen_prediction(deployment, "local_plus_section_mean_smoothed")
    check = _directed_frozen_check(deployment, directed)
    fields = {
        "FROZEN_MAIN": np.asarray(deployment.mu),
        "FROZEN_LOCAL": local,
        "FROZEN_DIRECTED_SMOOTH": directed,
        "SYMMETRIC_SPATIAL": basis.p_sp_mu,
        "IMAGE_CONDUCTANCE": basis.p_he_mu,
    }
    for arm in NATIVE_FITTED_ARMS:
        fields[arm] = predict_native(models[arm], deployment)
    fields[IDENTITY_ARM] = predict_native(identity, deployment)
    if set(fields) != set((*FIXED_ARMS, *NATIVE_FITTED_ARMS, IDENTITY_ARM)):
        raise ValueError("required native arm missing")
    identity_delta = float(np.max(np.abs(fields["C15_RELATION"] - fields[IDENTITY_ARM])))
    if not math.isfinite(identity_delta) or identity_delta > 1e-8:
        raise ValueError("STOP-INVALID_INPUT: candidate identity field differs")
    return fields, check


def evaluate_pairs(adapter: R0Fold0Adapter, pairs: list[SectionPair],
                   models: dict, identity) -> tuple[list[dict], list[dict], list[dict],
                                                    dict[str, np.ndarray], dict]:
    rows: list[dict] = []
    secondary: list[dict] = []
    support_ledger: list[dict] = []
    fields_to_save: dict[str, np.ndarray] = {}
    diagnostics = {"directed_smoother_maxdiff": 0.0,
                   "candidate_identity_field_maxdiff": 0.0,
                   "direct_negative_h_count": 0,
                   "truth_unavailable_primary_count": 0}
    for pair in pairs:
        d = pair.deployment
        native, directed_delta = native_predictions(adapter, d, models, identity)
        diagnostics["directed_smoother_maxdiff"] = max(
            diagnostics["directed_smoother_maxdiff"], directed_delta)
        diagnostics["candidate_identity_field_maxdiff"] = max(
            diagnostics["candidate_identity_field_maxdiff"],
            float(np.max(np.abs(native["C15_RELATION"] - native[IDENTITY_ARM]))))
        direct = predict_direct(models[DIRECT_ARM], d)
        questions = questions_for_deployment(d)
        support_ledger.append({
            "role": d.role, "patient_id": d.patient_id, "section_id": d.section_id,
            "ordered_native_spot_ids": d.spot_ids, "ordered_gene_ids": d.gene_ids,
            "xy_source_pixels": d.xy_pixels, "original_region_index": d.region_index,
            "symmetric_graph_edges_native_indices": d.graph_edges,
            "region_spot_counts": d.region_spot_counts,
            "all_union_area_pixels2": d.mask_union_area_pixels2,
            "all_union_area_nominal_um2": d.mask_union_area_nominal_um2,
            "estimated_mpp_uncalibrated": d.nominal_estimated_mpp,
            "questions": [{
                "family": q.family, "question_id": q.question_id, **question_cost(q),
                "support_native_indices": np.flatnonzero(q.support_spots),
                "linear_weights_on_support": (q.linear_weights[q.support_spots]
                                               if q.linear_weights is not None else None),
                "h_weights_on_support": (q.h_weights[q.support_spots]
                                         if q.h_weights is not None else None),
                "error_scale_by_gene": [question_scale(q, s)
                                        for s in d.target_sd_meanfit],
            } for q in questions],
        })
        for arm, field in native.items():
            fields_to_save[f"{arm}__{d.section_id}"] = np.asarray(field, dtype=np.float64)
        fields_to_save[f"TRUTH__{d.section_id}"] = np.asarray(pair.truth.y, dtype=np.float64)
        for q in questions:
            truth = question_truth(q, pair.truth.y)
            cost = question_cost(q)
            values = {arm: question_truth(q, field) for arm, field in native.items()}
            values[DIRECT_ARM] = direct[q.question_id]
            for g, gene in enumerate(d.gene_ids):
                scale = question_scale(q, d.target_sd_meanfit[g])
                available = bool(np.isfinite(truth[g]))
                if not available:
                    diagnostics["truth_unavailable_primary_count"] += 1
                for arm, prediction in values.items():
                    if not math.isfinite(float(prediction[g])):
                        raise ValueError("UNCERTAIN-COMPUTATION: required prediction absent")
                    error = float(abs(prediction[g] - truth[g])) if available else None
                    if arm == DIRECT_ARM and q.family == "H" and prediction[g] < 0:
                        diagnostics["direct_negative_h_count"] += 1
                    rows.append({
                        "role": d.role, "patient_id": d.patient_id,
                        "section_id": d.section_id, "gene_id": gene,
                        "family": q.family, "question_id": q.question_id,
                        "arm": arm, "truth_available": available,
                        "truth_native": float(truth[g]) if available else None,
                        "prediction_native": float(prediction[g]),
                        "absolute_error_native": error,
                        "normalized_absolute_error": error / scale if available else None,
                        "error_scale": scale, **cost,
                    })
        region = np.asarray(d.region_index)
        for arm, field in {"TRUTH": pair.truth.y, **native}.items():
            means = native_region_means(field, region)
            between = between_region_variance(means, np.asarray(d.region_spot_counts))
            secondary.append({"role": d.role, "patient_id": d.patient_id,
                              "section_id": d.section_id, "arm": arm,
                              "between_quadrant_variance_by_gene": between})
        secondary.append({"role": d.role, "patient_id": d.patient_id,
                          "section_id": d.section_id, "arm": DIRECT_ARM,
                          "between_quadrant_variance_by_gene": None,
                          "status": "unavailable_no_coherent_native_field"})
    return rows, secondary, support_ledger, fields_to_save, diagnostics


def descriptive_summary(rows: list[dict], fields: dict[str, np.ndarray],
                        diagnostics: dict) -> dict:
    eval_rows = [r for r in rows if r["role"] == "evaluation"]
    arms = (*FIXED_ARMS, *NATIVE_FITTED_ARMS, DIRECT_ARM)
    by_section = defaultdict(list)
    missing = []
    for row in eval_rows:
        if row["arm"] == "C15_RELATION" and not row["truth_available"]:
            missing.append({k: row[k] for k in ("patient_id", "section_id", "gene_id",
                                                "family", "question_id")})
        if row["normalized_absolute_error"] is not None:
            key = (row["arm"], row["family"], row["patient_id"], row["section_id"])
            by_section[key].append(row["normalized_absolute_error"])
    patient_loss = {}
    family_loss = {}
    c_subtables = {}
    for arm in arms:
        patient_loss[arm] = {}
        family_loss[arm] = {}
        c_subtables[arm] = {}
        for family in ("C", "G", "H"):
            patient_loss[arm][family] = {}
            for patient in EVALUATION_PATIENTS:
                section_means = [float(np.mean(values)) for (a, f, p, _), values
                                 in by_section.items() if (a, f, p) == (arm, family, patient)]
                patient_loss[arm][family][patient] = (float(np.mean(section_means))
                                                       if section_means else None)
            values = list(patient_loss[arm][family].values())
            family_loss[arm][family] = (float(np.mean(values)) if all(
                v is not None for v in values) else None)
        for subtype, question_ids in (("magnitude", {f"R{k}" for k in range(4)}),
                                      ("contrast", {f"R{k}-R0" for k in range(1, 4)})):
            by_patient = {}
            for patient in EVALUATION_PATIENTS:
                per_section = defaultdict(list)
                for row in eval_rows:
                    if (row["arm"] == arm and row["family"] == "C" and
                            row["patient_id"] == patient and
                            row["question_id"] in question_ids and
                            row["normalized_absolute_error"] is not None):
                        per_section[row["section_id"]].append(row["normalized_absolute_error"])
                by_patient[patient] = (float(np.mean([np.mean(v) for v in per_section.values()]))
                                       if per_section else None)
            c_subtables[arm][subtype] = {
                "patient_loss": by_patient,
                "mean_patient_loss": (float(np.mean(list(by_patient.values())))
                                      if all(v is not None for v in by_patient.values()) else None),
            }
    paired = {family: {arm: {patient: (
        patient_loss[arm][family][patient] - patient_loss["C15_RELATION"][family][patient]
        if patient_loss[arm][family][patient] is not None and
        patient_loss["C15_RELATION"][family][patient] is not None else None)
        for patient in EVALUATION_PATIENTS} for arm in arms if arm != "C15_RELATION"}
        for family in ("C", "G", "H")}
    action_delta = 0.0
    evaluation_sections = {r["section_id"] for r in eval_rows}
    for key, value in fields.items():
        if not key.startswith("C15_RELATION__"):
            continue
        section = key.split("__", 1)[1]
        if section not in evaluation_sections:
            continue
        local = fields[f"LOCAL_SPATIAL__{section}"]
        scale = np.asarray(REGISTERED_FOLD0.target_sd)
        action_delta = max(action_delta, float(np.max(np.abs(value - local) /
                                                     scale[None, :])))
    row_lookup = {(r["patient_id"], r["section_id"], r["gene_id"], r["family"],
                   r["question_id"], r["arm"]): r for r in eval_rows}
    for row in eval_rows:
        if row["arm"] != "C15_RELATION":
            continue
        local = row_lookup[(row["patient_id"], row["section_id"], row["gene_id"],
                            row["family"], row["question_id"], "LOCAL_SPATIAL")]
        action_delta = max(action_delta, abs(row["prediction_native"] -
                                             local["prediction_native"]) / row["error_scale"])
    if missing:
        decision = "UNCERTAIN-APPLICABILITY"
    elif action_delta <= 1e-8:
        decision = "NO_ACTION_DIFFERENCE"
    elif any(family_loss["C15_RELATION"][f] >= min(
            family_loss[arm][f] for arm in arms if arm != "C15_RELATION")
             for f in ("C", "G", "H")):
        decision = "FAIL_DESCRIPTIVE"
    else:
        decision = "DESCRIPTIVE_SIGNAL_ONLY"
    return {"decision": decision, "evaluation_patients": EVALUATION_PATIENTS,
            "family_loss": family_loss, "patient_loss": patient_loss,
            "C_magnitude_contrast_subtables": c_subtables,
            "paired_control_minus_candidate_by_patient": paired,
            "missing_required_primary_questions": missing,
            "max_candidate_vs_local_native_or_normalized_function_change": action_delta,
            "diagnostics": diagnostics,
            "calibration": {"n_final": 0, "alpha": 0.05,
                            "strict_split_quantile": "positive_infinity",
                            "releases_by_arm": {arm: 0 for arm in arms},
                            "useful_effect_claims": 0},
            "effect_risk_applicability_gate": "untestable_in_this_packet"}


def run_fixture(attempt: str) -> int:
    verify_source_lock()
    import importlib.util
    import io
    import unittest

    exact = (
        ("test_c15_nativefield_adapter.py", (
            "test_exact_patient_role_no_alias_or_duplicate",
            "test_exact_spot_panel_patient_binding",
            "test_normalization_uses_all_assayed_ids_and_keeps_zero_total_unknown",
            "test_coordinate_regions_and_native_mean_order",
            "test_nonlinear_native_variance_is_not_variance_of_residuals",
            "test_symmetric_graph_and_exact_id_ties",
            "test_deployment_schema_contains_no_measured_y_or_library_total",
        )),
        ("test_c15_nativefield_relation.py", (
            "test_fit_weighted_population_standardizer_and_frozen_validation_transform",
            "test_weighted_ridge_matches_independent_gram_identity_and_penalizes_intercept",
            "test_inner_bandwidth_uses_only_supplied_fit_patients_and_lower_weighted_median",
            "test_image_conductance_follows_graph_edge_order_despite_nonlexicographic_ids",
            "test_direct_linear_six_columns_span_the_corrected_field_function",
            "test_direct_h_fifteen_columns_include_off_diagonal_quadratic_products",
            "test_zero_final_calibration_has_infinite_strict_threshold_and_no_release",
            "test_patient_section_spot_weights_and_canonical_ridge_tie",
            "test_native_questions_use_full_field_population_h_and_exact_union_cost",
            "test_missing_native_member_and_invalid_geometry_do_not_create_truth_or_free_cost",
        )),
        ("test_c15_nativefield_lineage_r2.py", (
            "test_count_prefit_canonical_ids_accept_distinct_qc_file_hash_and_reject_tamper",
        )),
    )
    suite = unittest.TestSuite()
    for filename, names in exact:
        path = REPO / "tests" / filename
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load frozen fixture: {filename}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        available = {name for name in vars(module) if name.startswith("test_")}
        if available != set(names):
            raise ValueError(f"literal fixture function list changed: {filename}")
        for name in names:
            suite.addTest(unittest.FunctionTestCase(getattr(module, name)))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = stream.getvalue()
    print(report, end="")
    success = result.wasSuccessful() and result.testsRun == 18 and not result.skipped
    receipt = HERE / f"fixture_result_{attempt}.json"
    write_json(receipt, {"schema": "virtualst.c15_r2_fixture_result.v1",
                         "framework": "stdlib unittest.FunctionTestCase",
                         "expected_tests": 18, "tests_run": result.testsRun,
                         "failure_count": len(result.failures),
                         "error_count": len(result.errors),
                         "skip_count": len(result.skipped),
                         "failures": [traceback for _, traceback in result.failures],
                         "errors": [traceback for _, traceback in result.errors],
                         "success": bool(success)})
    return 0 if success else 1


def run_real(attempt: str) -> int:
    if attempt != "run01":
        raise ValueError("R2 permits only one compound run01 invocation")
    lock = verify_source_lock()
    config_path = HERE / "execution_config.json"
    manifest_path = HERE / "input_manifest.json"
    config, manifest = json_read(config_path), json_read(manifest_path)
    adapter = R0Fold0Adapter(REPO)
    items = verify_input_manifest(adapter, config, manifest)
    fit_items = [x for x in items if x["role"] == "residual"]
    eval_items = [x for x in items if x["role"] == "evaluation"]
    if not fit_items or not eval_items:
        raise ValueError("missing exact residual/evaluation roles")
    result_dir = HERE / attempt
    result_dir.mkdir(exist_ok=False)
    write_json(result_dir / "pre_fit_binding.json", {
        "schema": "virtualst.c15_r1_pre_fit_binding.v1",
        "source_lock_sha256": file_sha(HERE / "source_lock.json"),
        "execution_config_sha256": file_sha(config_path),
        "input_manifest_sha256": file_sha(manifest_path),
        "fit_sections": [x["section_id"] for x in fit_items],
        "evaluation_sections": [x["section_id"] for x in eval_items],
        "declared_selected_count_bytes": sum(x["count_npy_bytes"] for x in items),
        "opaque_count_hash_pass_bytes_before_fit": sum(x["count_npy_bytes"] for x in items),
        "all_attempt_cap": config["limits"], "source_count": len(lock["sha256"]),
    })
    fit_deployments = [adapter.load_deployment(
        patient_id=x["patient_id"], section_id=x["section_id"], role="residual")
        for x in fit_items]
    fit_pairs = [SectionPair(d, adapter.load_truth(d, purpose="fit"))
                 for d in fit_deployments]
    models, fit_ledger = fit_all_models(fit_pairs)
    identity = fit_candidate_identity(fit_pairs, models["C15_RELATION"])
    checkpoint = {"schema": "virtualst.c15_r1_frozen_fit.v1",
                  "source_lock_sha256": file_sha(HERE / "source_lock.json"),
                  "input_manifest_sha256": file_sha(manifest_path),
                  "execution_config_sha256": file_sha(config_path),
                  "fit_ledger": fit_ledger,
                  "models": {arm: fit_record(fit) for arm, fit in models.items()},
                  "candidate_identity": fit_record(identity),
                  "fit_count_io_events": adapter.input_io_events.copy(),
                  "n_final_calibration_patients": 0,
                  "evaluation_truth_opened": False}
    write_json(result_dir / "fit_checkpoint.json", checkpoint)
    checkpoint_sha = file_sha(result_dir / "fit_checkpoint.json")
    # The first evaluation count read is strictly below the immutable checkpoint.
    eval_deployments = [adapter.load_deployment(
        patient_id=x["patient_id"], section_id=x["section_id"], role="evaluation")
        for x in eval_items]
    # This durable exclusive marker is the retry boundary. A later failure
    # cannot be classified as pre-evaluation even if no result was written.
    write_json(result_dir / "evaluation_opened.json", {
        "schema": "virtualst.c15_r1_evaluation_opened.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "first_evaluation_section": eval_items[0]["section_id"],
        "first_evaluation_patient": eval_items[0]["patient_id"],
    })
    eval_pairs = [SectionPair(d, adapter.load_truth(d, purpose="evaluation"))
                 for d in eval_deployments]
    rows, secondary, support_ledger, fields, diagnostics = evaluate_pairs(
        adapter, [*fit_pairs, *eval_pairs], models, identity)
    summary = descriptive_summary(rows, fields, diagnostics)
    if strict_split_quantile((), config["alpha"]) != math.inf:
        raise ValueError("invalid zero-calibration strict rank")
    np.savez_compressed(result_dir / "native_fields.npz", **fields)
    io_events = adapter.input_io_events.copy()
    io_keys = ("mapped_count_file_bytes", "truth_load_hash_pass_bytes",
               "all_assay_normalization_logical_bytes", "panel_gather_logical_bytes")
    write_json(result_dir / "input_io_ledger.json", {
        "schema": "virtualst.c15_r1_input_io_ledger.v1",
        "source": "adapter call accounting; physical OS reads/page-cache hits unobserved",
        "pre_fit_opaque_count_hash_pass_bytes": sum(x["count_npy_bytes"] for x in items),
        "events": io_events,
        "totals": {key: sum(int(event[key]) for event in io_events) for key in io_keys},
    })
    write_json(result_dir / "function_rows.json", {
        "schema": "virtualst.c15_r1_function_rows.v1", "rows": rows,
        "secondary_between_quadrant_variance": secondary})
    write_json(result_dir / "support_ledger.json", {
        "schema": "virtualst.c15_r1_support_ledger.v1", "sections": support_ledger})
    write_json(result_dir / "descriptive_summary.json", {
        "schema": "virtualst.c15_r1_descriptive_summary.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "native_fields_sha256": file_sha(result_dir / "native_fields.npz"),
        "input_io_ledger_sha256": file_sha(result_dir / "input_io_ledger.json"),
        "function_rows_sha256": file_sha(result_dir / "function_rows.json"),
        "support_ledger_sha256": file_sha(result_dir / "support_ledger.json"),
        **summary})
    new_bytes = sum(x.stat().st_size for x in result_dir.iterdir() if x.is_file())
    if new_bytes > config["limits"]["new_output_mib"] * 1024 ** 2:
        raise RuntimeError("UNCERTAIN-COMPUTATION: output cap exceeded")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("real",))
    parser.add_argument("--attempt", choices=("run01",), default="run01")
    args = parser.parse_args()
    fixture_status = run_fixture(args.attempt)
    if fixture_status != 0:
        return fixture_status
    return run_real(args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
