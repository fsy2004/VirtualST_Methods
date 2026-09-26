"""One hash-bound C16 fixture-plus-real invocation; no work on import."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.metadata
import importlib.util
import io
import math
import os
from pathlib import Path
import sys
import unittest

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.C15_REAL_NATIVE_R2.run_c15_native import (  # noqa: E402
    file_sha, json_read, verify_input_manifest, write_json,
)
from src.c15_nativefield_adapter_r2 import R0Fold0Adapter, REGISTERED_FOLD0  # noqa: E402
from src.c15_nativefield_relation import (  # noqa: E402
    EVALUATION_PATIENTS, FIT_PATIENTS, LAMBDAS, SectionPair, question_cost,
    question_scale, question_truth, questions_for_deployment, strict_split_quantile,
)
from src.c16_common_moments import (  # noqa: E402
    CertifiedSolveError, FAMILIES, NEW_ARMS, fit_direct_grid, fit_moment_grid, fit_nugget_grid,
    held_family_loss, predict_question, prepare_role, select_inner_pairs,
    select_lambdas, verify_reference_contract,
)


REFERENCE_ARMS = (
    "C15_RELATION", "FROZEN_MAIN", "FROZEN_LOCAL", "FROZEN_DIRECTED_SMOOTH",
    "SYMMETRIC_SPATIAL", "IMAGE_CONDUCTANCE", "AFFINE", "LOCAL_SPATIAL",
    "FULL_NATIVE", "DIRECT_FUNCTIONAL",
)
REFERENCE_IDENTITY = "CANDIDATE_IDENTITY"
FIXTURE_NAMES = (
    "test_01_native_mean_second_moment_readout_matches_independent_algebra",
    "test_02_one_tiny_actual_psd_backend_solve_and_rejection_branches",
    "test_03_zero_covariance_limit_is_deterministic_common_field",
    "test_04_equal_support_union_identity_for_one_common_object",
    "test_05_frozen_c_g_scale_and_gradient_distance_cancellation",
    "test_06_symmetric_offdiagonal_factor_two_in_readout_and_frobenius",
    "test_07_constant_field_has_zero_h_and_exact_nugget_trace",
    "test_08_inner_role_and_global_standardizers_keep_direct_deployment_span",
    "test_09_reference_identity_truth_availability_and_physical_cost_contract",
)


def _relative_path(relative: str) -> Path:
    path = (REPO / relative).resolve(strict=True)
    path.relative_to(REPO)
    return path


def verify_source_lock() -> dict:
    lock = json_read(HERE / "source_lock.json")
    if lock.get("schema") != "virtualst.c16_source_lock.v1":
        raise ValueError("STOP_INVALID: C16 source lock schema")
    frozen = lock.get("sha256", {})
    required = {
        "src/c16_common_moments.py", "tests/test_c16_common_moments.py",
        "experiments/C16_COMMON_MOMENTS/run_c16.py",
        "experiments/C16_COMMON_MOMENTS/invoke_c16.ps1",
        "experiments/C16_COMMON_MOMENTS/execution_config.json",
        "experiments/C16_COMMON_MOMENTS/input_manifest.json",
        "coordination/hub/C16_EXECUTION_CARD_v001.md",
        "workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.md",
        "workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.json",
        "workstreams/validation_design/C16_RUNTIME_v001.json",
        "experiments/C15_REAL_NATIVE_R2/source_lock.json",
        "experiments/C15_REAL_NATIVE_R2/run01/descriptive_summary.json",
        "experiments/C15_REAL_NATIVE_R2/run01/function_rows.json",
        "experiments/C15_REAL_NATIVE_R2/run_c15_native.py",
        "src/c15_nativefield_adapter_r2.py", "src/c15_nativefield_adapter.py",
        "src/c15_nativefield_relation.py",
    }
    if not required.issubset(frozen):
        raise ValueError("STOP_INVALID: source lock missing reachable/reference files")
    for relative, digest in frozen.items():
        if file_sha(_relative_path(relative)) != digest:
            raise ValueError(f"STOP_INVALID: locked source changed: {relative}")
    return lock


def verify_config(config: dict) -> None:
    roles = config.get("fit_roles", {})
    fitting = config.get("fitting", {})
    arms = config.get("scored_arms", {})
    limits = config.get("limits", {})
    options = config.get("solver_options", {})
    if (config.get("schema") != "virtualst.c16_execution_config.v1" or
            config.get("phase") != "real" or config.get("attempt") != "run01" or
            config.get("compound_invocations") != 1 or
            config.get("retry_allowance") != 0 or roles.get("fold") != 0 or
            tuple(roles.get("fit_tune_patients", ())) != FIT_PATIENTS or
            tuple(roles.get("adaptive_evaluation_patients", ())) != EVALUATION_PATIENTS or
            roles.get("section_count") != 26 or roles.get("gene_count") != 8 or
            roles.get("primary_questions_per_gene_section") != {"C": 7, "G": 2, "H": 4} or
            roles.get("final_calibration_patients") != 0 or
            tuple(fitting.get("lambdas", ())) != LAMBDAS or
            fitting.get("nuisance_role_fits") != 5 or
            fitting.get("new_scientific_multigene_solves_max") != 65 or
            arms.get("candidate") != NEW_ARMS[0] or
            tuple(arms.get("new_genuine_controls", ())) != NEW_ARMS[1:] or
            tuple(arms.get("saved_c15_scientific_references", ())) != REFERENCE_ARMS or
            arms.get("total") != 14 or arms.get("genuine_controls") != 13 or
            config.get("solver_name") != "CLARABEL" or
            config.get("solver_dtype") != "float64" or
            options != {"max_iter": 200, "tol_gap_abs": 1e-8,
                        "tol_gap_rel": 1e-8, "tol_feas": 1e-8, "max_threads": 1} or
            config.get("solver_warm_start") is not False or
            config.get("solver_verbose") is not False or
            config.get("solver_fallback") is not False or
            limits.get("whole_cpu_seconds") != 250 or
            limits.get("external_wall_seconds") != 450 or
            limits.get("conservative_combined_peak_working_set_bytes") != 1024 ** 3 or
            limits.get("new_scientific_output_bytes") != 32 * 1024 ** 2 or
            limits.get("numerical_threads") != 1):
        raise ValueError("STOP_INVALID: C16 finite scientific config changed")
    runtime = Path(config["runtime_python"]).resolve(strict=True)
    if runtime != Path(sys.executable).resolve():
        raise ValueError("STOP_INVALID: wrong frozen Python runtime")
    versions = config["runtime_versions"]
    for package in ("cvxpy", "clarabel", "numpy", "scipy", "osqp", "cffi", "scs"):
        if importlib.metadata.version(package) != versions[package]:
            raise ValueError(f"STOP_INVALID: runtime package changed: {package}")
    if sys.version.split()[0] != versions["python"]:
        raise ValueError("STOP_INVALID: Python version changed")
    if strict_split_quantile((), .05) != math.inf:
        raise ValueError("STOP_INVALID: zero-calibration rank changed")


def verify_reference_hashes(config: dict) -> dict:
    artifacts = config["saved_reference_artifacts"]
    for stem in ("source_lock", "descriptive_summary", "function_rows"):
        item = artifacts[stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: C15 reference changed: {stem}")
    if (artifacts["copied_input_manifest_sha256"] != file_sha(HERE / "input_manifest.json") or
            artifacts["source_lock"]["sha256"] !=
            "c76470c87638341ac7c10b53a06cc462884eb068b8a0a4fa98311f6dddb81a52"):
        raise ValueError("STOP_INVALID: wrong saved-reference lineage")
    return artifacts


def run_fixture() -> bool:
    spec = importlib.util.spec_from_file_location("c16_fixed_literals", REPO / "tests" /
                                                 "test_c16_common_moments.py")
    if spec is None or spec.loader is None:
        raise ValueError("STOP_INVALID: C16 literal module unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    available = {name for name in vars(module) if name.startswith("test_")}
    if available != set(FIXTURE_NAMES):
        raise ValueError("STOP_INVALID: exact nine literal function list changed")
    # Count the actual backend entry call without adding a second tiny solve.
    actual_solves = 0
    original = module.solve_certified

    def counted_solve(*args, **kwargs):
        nonlocal actual_solves
        actual_solves += 1
        return original(*args, **kwargs)

    module.solve_certified = counted_solve
    suite = unittest.TestSuite(unittest.FunctionTestCase(getattr(module, name))
                               for name in FIXTURE_NAMES)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    print(stream.getvalue(), end="", flush=True)
    success = (result.wasSuccessful() and result.testsRun == 9 and
               len(result.skipped) == 0 and actual_solves == 1)
    write_json(HERE / "fixture_result_run01.json", {
        "schema": "virtualst.c16_fixture_result.v1",
        "expected_tests": 9, "tests_run": result.testsRun,
        "failure_count": len(result.failures), "error_count": len(result.errors),
        "skip_count": len(result.skipped), "tiny_backend_solves": actual_solves,
        "failures": [trace for _, trace in result.failures],
        "errors": [trace for _, trace in result.errors], "success": bool(success),
    })
    return bool(success)


def _standard_record(standard) -> dict:
    return {"mean": standard.mean, "sd": standard.sd,
            "raw_sd": standard.raw_sd,
            "constant": getattr(standard, "constant",
                                getattr(standard, "constant_at_fit", None))}


def _role_record(role, patients: tuple[str, ...]) -> dict:
    nuisance = role.nuisance
    return {
        "fit_patients": patients, "h0": role.h0,
        "bandwidth_ledger": role.nuisance_ledger,
        "nuisance": {"arm": nuisance.arm, "ridge": nuisance.ridge,
                     "h0": nuisance.h0, "fit_patients": nuisance.fit_patients,
                     "coefficients": nuisance.coefficients,
                     "standardizers": [_standard_record(s) for s in nuisance.standardizers]},
        "native_standardizers": [_standard_record(s) for s in role.native_standards],
        "no_conductance_standardizers": [_standard_record(s)
                                         for s in role.no_conductance_standards],
        "native_basis_constant_convention": "training-constant nonintercept columns zero at deployment",
        "direct_constant_convention": "unit scale; preserve deployment minus fit mean",
    }


def _fit_record(fit: dict) -> dict:
    record = dict(fit)
    if fit["arm"] == "DIRECT_EXPANDED_MAE":
        record["standardizers"] = {
            family: [_standard_record(s) for s in fit["standardizers"][family]]
            for family in FAMILIES}
    return record


def _fit_arm_grid(arm, pairs, role, options, lambdas) -> dict:
    if arm == "C16_COMMON_MOMENT":
        return fit_moment_grid(pairs, role, options, no_conductance=False,
                               lambdas=lambdas)
    if arm == "DIRECT_EXPANDED_MAE":
        return fit_direct_grid(pairs, role, options, lambdas=lambdas)
    if arm == "COMMON_MEAN_PLUS_NUGGET":
        return fit_nugget_grid(pairs, role, options, lambdas=lambdas)
    if arm == "MOMENT_NO_CONDUCTANCE":
        return fit_moment_grid(pairs, role, options, no_conductance=True,
                               lambdas=lambdas)
    raise ValueError("unknown fixed C16 arm")


def _role_scores(pairs, role, fit):
    patients = tuple(sorted({p.deployment.patient_id for p in pairs}))
    individual = {patient: held_family_loss([
        p for p in pairs if p.deployment.patient_id == patient], role, fit)
        for patient in patients}
    average = {family: float(np.mean([individual[p][family] for p in patients]))
               for family in (*FAMILIES, "equal_family")}
    return {"by_patient": individual, "average": average}


def fit_all(pairs: list[SectionPair], options: dict,
            result_dir: Path) -> tuple[dict, dict, object]:
    if {p.deployment.patient_id for p in pairs} != set(FIT_PATIENTS):
        raise ValueError("STOP_INVALID: fitting patient set changed")
    deployments = [p.deployment for p in pairs]
    inner_scores = {arm: {lam: [] for lam in LAMBDAS} for arm in NEW_ARMS}
    inner_records = []
    scientific_solve_count = 0
    nuisance_fit_count = 0
    for fold_index, held_patient in enumerate(FIT_PATIENTS, 1):
        train, held = select_inner_pairs(pairs, held_patient)
        if len({p.deployment.patient_id for p in train}) != 3:
            raise ValueError("STOP_INVALID: LOPO training role not three patients")
        role = prepare_role(train, deployments)
        nuisance_fit_count += 1
        role_path = result_dir / f"inner_{fold_index:02d}_role.json"
        write_json(role_path, {"schema": "virtualst.c16_inner_role.v1",
                               "held_patient": held_patient,
                               "role": _role_record(role, tuple(sorted({
                                   p.deployment.patient_id for p in train})))})
        grids = {}
        grid_artifacts = {}
        for arm in NEW_ARMS:
            grid = _fit_arm_grid(arm, train, role, options, LAMBDAS)
            scientific_solve_count += 6 if arm == "COMMON_MEAN_PLUS_NUGGET" else 3
            grid_path = result_dir / f"inner_{fold_index:02d}_{arm}_grid.json"
            write_json(grid_path, {"schema": "virtualst.c16_inner_grid.v1",
                                   "held_patient": held_patient, "arm": arm,
                                   "role_sha256": file_sha(role_path),
                                   "fits": {str(lam): _fit_record(grid[lam]) for lam in LAMBDAS}})
            grid_artifacts[arm] = {"path": grid_path.name,
                                   "sha256": file_sha(grid_path)}
            scores = {}
            for lam in LAMBDAS:
                fit = grid[lam]
                held_score = held_family_loss(held, role, fit)
                train_score = _role_scores(train, role, fit)
                inner_scores[arm][lam].append(held_score)
                scores[str(lam)] = {"held": held_score, "train": train_score}
            grids[arm] = scores
        inner_records.append({"held_patient": held_patient,
                              "role_artifact": {"path": role_path.name,
                                                "sha256": file_sha(role_path)},
                              "grid_artifacts": grid_artifacts,
                              "scores": grids})
    selected = select_lambdas(inner_scores)
    final_role = prepare_role(pairs, deployments)
    nuisance_fit_count += 1
    final_role_path = result_dir / "final_role.json"
    write_json(final_role_path, {"schema": "virtualst.c16_final_role.v1",
                                 "role": _role_record(final_role, FIT_PATIENTS),
                                 "selected_lambdas": selected})
    final_models = {}
    final_artifacts = {}
    for arm in NEW_ARMS:
        grid = _fit_arm_grid(arm, pairs, final_role, options, (selected[arm],))
        scientific_solve_count += 2 if arm == "COMMON_MEAN_PLUS_NUGGET" else 1
        fit = grid[selected[arm]]
        final_models[arm] = fit
        path = result_dir / f"final_{arm}.json"
        write_json(path, {"schema": "virtualst.c16_final_arm.v1", "arm": arm,
                          "role_sha256": file_sha(final_role_path),
                          "selected_lambda": selected[arm],
                          "fit": _fit_record(fit),
                          "fit_role_score": _role_scores(pairs, final_role, fit)})
        final_artifacts[arm] = {"path": path.name, "sha256": file_sha(path)}
    if scientific_solve_count != 65 or nuisance_fit_count != 5:
        raise RuntimeError("UNCERTAIN_COMPUTATION: solve/nuisance cardinality")
    checkpoint = {
        "inner_roles": inner_records,
        "selected_lambdas": selected,
        "final_role_artifact": {"path": final_role_path.name,
                                "sha256": file_sha(final_role_path)},
        "final_arm_artifacts": final_artifacts,
        "scientific_multigene_solves": scientific_solve_count,
        "shared_native_nuisance_fits": nuisance_fit_count,
        "tiny_literal_backend_solves": 1,
    }
    return checkpoint, final_models, final_role


def evaluate_new(pairs: list[SectionPair], role, models: dict) -> list[dict]:
    rows = []
    for pair in pairs:
        d = pair.deployment
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            cost = question_cost(q)
            for arm in NEW_ARMS:
                prediction, components = predict_question(models[arm], role, d, q)
                for g, gene in enumerate(d.gene_ids):
                    scale = question_scale(q, d.target_sd_meanfit[g])
                    available = bool(np.isfinite(truth[g]))
                    error = float(abs(prediction[g] - truth[g])) if available else None
                    rows.append({
                        "role": d.role, "patient_id": d.patient_id,
                        "section_id": d.section_id, "gene_id": gene,
                        "family": q.family, "question_id": q.question_id,
                        "arm": arm, "truth_available": available,
                        "truth_native": float(truth[g]) if available else None,
                        "prediction_native": float(prediction[g]),
                        "absolute_error_native": error,
                        "normalized_absolute_error": error / scale if available else None,
                        "error_scale": scale, "moment_components": components[g], **cost,
                    })
    if len(rows) != len(pairs) * 13 * 8 * len(NEW_ARMS):
        raise RuntimeError("UNCERTAIN_COMPUTATION: C16 new-arm row count")
    return rows


def summarize(rows: list[dict], reference_summary: dict, binding: dict) -> dict:
    eval_rows = [r for r in rows if r["role"] == "evaluation"]
    arms = (*REFERENCE_ARMS, *NEW_ARMS)
    if (len(eval_rows) != 14 * 13 * 8 * len(arms) or
            {r["arm"] for r in eval_rows} != set(arms)):
        raise ValueError("STOP_INVALID: combined evaluation rows incomplete")
    by_section = defaultdict(list)
    missing = []
    for row in eval_rows:
        if not row["truth_available"]:
            missing.append({key: row[key] for key in
                            ("patient_id", "section_id", "gene_id", "family", "question_id")})
        elif row["normalized_absolute_error"] is not None:
            by_section[(row["arm"], row["family"], row["patient_id"],
                        row["section_id"])].append(row["normalized_absolute_error"])
    patient_loss = {arm: {family: {} for family in FAMILIES} for arm in arms}
    family_loss = {arm: {} for arm in arms}
    c_subtables = {arm: {} for arm in arms}
    for arm in arms:
        for family in FAMILIES:
            for patient in EVALUATION_PATIENTS:
                sections = [float(np.mean(values)) for (a, f, p, _), values in
                            by_section.items() if (a, f, p) == (arm, family, patient)]
                patient_loss[arm][family][patient] = (float(np.mean(sections))
                                                       if sections else None)
            values = tuple(patient_loss[arm][family].values())
            family_loss[arm][family] = (float(np.mean(values))
                                        if all(v is not None for v in values) else None)
        for subtype, ids in (("magnitude", {f"R{k}" for k in range(4)}),
                             ("contrast", {f"R{k}-R0" for k in range(1, 4)})):
            by_patient = {}
            for patient in EVALUATION_PATIENTS:
                sections = defaultdict(list)
                for row in eval_rows:
                    if (row["arm"] == arm and row["patient_id"] == patient and
                            row["family"] == "C" and row["question_id"] in ids and
                            row["normalized_absolute_error"] is not None):
                        sections[row["section_id"]].append(row["normalized_absolute_error"])
                by_patient[patient] = (float(np.mean([np.mean(v) for v in sections.values()]))
                                       if sections else None)
            c_subtables[arm][subtype] = {
                "patient_loss": by_patient,
                "mean_patient_loss": (float(np.mean(tuple(by_patient.values())))
                                      if all(v is not None for v in by_patient.values()) else None),
            }
    for arm in REFERENCE_ARMS:
        for family in FAMILIES:
            old = reference_summary["family_loss"][arm][family]
            new = family_loss[arm][family]
            if old is None or new is None or abs(old - new) > 1e-8 * max(1.0, abs(old)):
                raise ValueError("STOP_INVALID: recomputed saved C15 reference loss differs")
    candidate = NEW_ARMS[0]
    controls = tuple(arm for arm in arms if arm != candidate)
    best = {family: min((family_loss[arm][family], arm) for arm in controls)
            if all(family_loss[arm][family] is not None for arm in controls)
            else (None, None) for family in FAMILIES}
    unique_missing = list({tuple(entry.items()): entry for entry in missing}.values())
    if unique_missing:
        decision = "UNCERTAIN_APPLICABILITY"
    elif any(family_loss[candidate][family] is None or best[family][0] is None
             for family in FAMILIES):
        decision = "UNCERTAIN_COMPUTATION"
    elif all(family_loss[candidate][family] < best[family][0] for family in FAMILIES):
        decision = "DESCRIPTIVE_SIGNAL_ONLY"
    else:
        decision = "FAIL_DESCRIPTIVE"
    paired = {family: {arm: {patient: (
        patient_loss[candidate][family][patient] - patient_loss[arm][family][patient]
        if patient_loss[candidate][family][patient] is not None and
        patient_loss[arm][family][patient] is not None else None)
        for patient in EVALUATION_PATIENTS} for arm in controls}
        for family in FAMILIES}
    return {
        "decision": decision, "scored_family_count": len(arms),
        "genuine_control_count": len(controls),
        "fit_plus_evaluation_rows_new_arms": len(rows) - 26 * 13 * 8 * len(REFERENCE_ARMS),
        "evaluation_rows_scored_arms": len(eval_rows),
        "evaluation_patients": EVALUATION_PATIENTS,
        "family_loss": family_loss, "patient_loss": patient_loss,
        "strongest_genuine_control_by_family": {
            f: {"arm": best[f][1], "mean_patient_loss": best[f][0]}
            for f in FAMILIES},
        "candidate_minus_best_control_by_family": {
            f: (family_loss[candidate][f] - best[f][0]
                if family_loss[candidate][f] is not None and best[f][0] is not None
                else None) for f in FAMILIES},
        "paired_candidate_minus_each_control_by_patient": paired,
        "C_magnitude_contrast_subtables": c_subtables,
        "missing_required_primary_questions": unique_missing,
        "reference_contract": binding,
        "calibration": {"n_final": 0, "strict_split_quantile": "positive_infinity",
                        "releases_by_arm": {arm: 0 for arm in arms},
                        "useful_effect_claims": 0},
        "original_N3_gate": "untestable_in_this_adaptive_packet",
    }


def run_real() -> None:
    lock = verify_source_lock()
    config_path = HERE / "execution_config.json"
    manifest_path = HERE / "input_manifest.json"
    config = json_read(config_path)
    verify_config(config)
    verify_reference_hashes(config)
    manifest = json_read(manifest_path)
    adapter = R0Fold0Adapter(REPO)
    # Opaque hashes bind all 26 count arrays before fitting; no evaluation Y decode.
    items = verify_input_manifest(adapter, json_read(
        REPO / "experiments/C15_REAL_NATIVE_R2/execution_config.json"), manifest)
    fit_items = [item for item in items if item["role"] == "residual"]
    eval_items = [item for item in items if item["role"] == "evaluation"]
    if len(items) != 26 or len(fit_items) != 12 or len(eval_items) != 14:
        raise ValueError("STOP_INVALID: frozen section cardinality")
    result_dir = HERE / "run01"
    result_dir.mkdir(exist_ok=False)
    write_json(result_dir / "pre_fit_binding.json", {
        "schema": "virtualst.c16_pre_fit_binding.v1",
        "source_lock_sha256": file_sha(HERE / "source_lock.json"),
        "execution_config_sha256": file_sha(config_path),
        "input_manifest_sha256": file_sha(manifest_path),
        "reference_artifact_hashes": config["saved_reference_artifacts"],
        "selected_count_npy_bytes": sum(item["count_npy_bytes"] for item in items),
        "opaque_count_hash_pass_bytes": sum(item["count_npy_bytes"] for item in items),
        "fit_sections": [item["section_id"] for item in fit_items],
        "evaluation_sections": [item["section_id"] for item in eval_items],
        "source_lock_entries": len(lock["sha256"]),
    })
    fit_deployments = [adapter.load_deployment(patient_id=item["patient_id"],
                                               section_id=item["section_id"],
                                               role="residual") for item in fit_items]
    fit_pairs = [SectionPair(d, adapter.load_truth(d, purpose="fit"))
                 for d in fit_deployments]
    try:
        fit_packet, models, role = fit_all(fit_pairs, config["solver_options"], result_dir)
    except CertifiedSolveError as exc:
        write_json(result_dir / "failed_solver_certificate.json", {
            "schema": "virtualst.c16_failed_solver_certificate.v1",
            "reason": str(exc), "raw_backend": exc.certificate,
            "evaluation_truth_opened": False,
        })
        raise
    write_json(result_dir / "fit_checkpoint.json", {
        "schema": "virtualst.c16_frozen_fit.v1",
        "source_lock_sha256": file_sha(HERE / "source_lock.json"),
        "execution_config_sha256": file_sha(config_path),
        "input_manifest_sha256": file_sha(manifest_path),
        "reference_hashes": {k: v["sha256"] for k, v in
                             config["saved_reference_artifacts"].items()
                             if isinstance(v, dict) and "sha256" in v},
        "fit": fit_packet,
        "fit_count_io_events": adapter.input_io_events.copy(),
        "n_final_calibration_patients": 0,
        "evaluation_truth_opened": False,
    })
    checkpoint_sha = file_sha(result_dir / "fit_checkpoint.json")
    # This immutable marker precedes the first evaluation Y or C15 row decode.
    write_json(result_dir / "evaluation_opened.json", {
        "schema": "virtualst.c16_evaluation_opened.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "first_evaluation_patient": eval_items[0]["patient_id"],
        "first_evaluation_section": eval_items[0]["section_id"],
    })
    eval_deployments = [adapter.load_deployment(patient_id=item["patient_id"],
                                                section_id=item["section_id"],
                                                role="evaluation") for item in eval_items]
    eval_pairs = [SectionPair(d, adapter.load_truth(d, purpose="evaluation"))
                  for d in eval_deployments]
    reference_packet = json_read(_relative_path(
        config["saved_reference_artifacts"]["function_rows"]["path"]))
    reference_rows = reference_packet["rows"]
    binding = verify_reference_contract(reference_rows, [*fit_pairs, *eval_pairs],
                                        (*REFERENCE_ARMS, REFERENCE_IDENTITY))
    if binding["verified_rows"] != 26 * 13 * 8 * 11:
        raise ValueError("STOP_INVALID: exact C15 reference row count")
    reference_summary = json_read(_relative_path(
        config["saved_reference_artifacts"]["descriptive_summary"]["path"]))
    new_rows = evaluate_new([*fit_pairs, *eval_pairs], role, models)
    write_json(result_dir / "new_arm_function_rows.json", {
        "schema": "virtualst.c16_new_arm_function_rows.v1", "rows": new_rows,
    })
    scientific_refs = [row for row in reference_rows if row["arm"] in REFERENCE_ARMS]
    summary = summarize([*scientific_refs, *new_rows], reference_summary, binding)
    io_events = adapter.input_io_events.copy()
    io_keys = ("mapped_count_file_bytes", "truth_load_hash_pass_bytes",
               "all_assay_normalization_logical_bytes", "panel_gather_logical_bytes")
    write_json(result_dir / "input_io_ledger.json", {
        "schema": "virtualst.c16_input_io_ledger.v1",
        "source": "adapter call accounting; OS physical bytes/page-cache hits unknown",
        "pre_fit_opaque_count_hash_pass_bytes": sum(item["count_npy_bytes"] for item in items),
        "events": io_events,
        "totals": {key: sum(int(event[key]) for event in io_events) for key in io_keys},
    })
    write_json(result_dir / "descriptive_summary.json", {
        "schema": "virtualst.c16_descriptive_summary.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "evaluation_opened_sha256": file_sha(result_dir / "evaluation_opened.json"),
        "new_arm_function_rows_sha256": file_sha(result_dir / "new_arm_function_rows.json"),
        "input_io_ledger_sha256": file_sha(result_dir / "input_io_ledger.json"),
        "c15_reference_rows_sha256": file_sha(_relative_path(
            config["saved_reference_artifacts"]["function_rows"]["path"])),
        **summary,
    })
    print(f"C16 complete: {summary['decision']} with {len(new_rows)} new-arm rows",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("real",))
    parser.add_argument("--attempt", choices=("run01",), default="run01")
    args = parser.parse_args()
    if args.phase != "real" or args.attempt != "run01":
        raise ValueError("C16 accepts one compound real/run01 invocation")
    verify_source_lock()
    verify_config(json_read(HERE / "execution_config.json"))
    if not run_fixture():
        return 1
    run_real()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
