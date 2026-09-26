"""One hash-bound C17 fixture-plus-real invocation; no work on import."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import unittest

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_read(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_science_modules() -> None:
    """Import scientific code only after the actual interpreter has its grant."""
    import numpy as _np
    from experiments.C15_REAL_NATIVE_R2.run_c15_native import (
        verify_input_manifest as _verify_input_manifest, write_json as _write_json,
    )
    from src.c15_nativefield_adapter_r2 import R0Fold0Adapter as _R0Fold0Adapter
    from src.c15_nativefield_relation import (
        EVALUATION_PATIENTS as _EVALUATION_PATIENTS, FIT_PATIENTS as _FIT_PATIENTS,
        LAMBDAS as _LAMBDAS, SectionPair as _SectionPair,
        question_cost as _question_cost, question_scale as _question_scale,
        question_truth as _question_truth, questions_for_deployment as _questions_for_deployment,
        strict_split_quantile as _strict_split_quantile,
    )
    from src.c17_split_energy_r4 import (
        AnalyticSolveError as _AnalyticSolveError,
        CertifiedSolveError as _CertifiedSolveError, FAMILIES as _FAMILIES,
        NEW_ARMS as _NEW_ARMS, fit_direct_grid as _fit_direct_grid,
        fit_joint_grid as _fit_joint_grid, fit_blend_grid as _fit_blend_grid,
        held_family_loss as _held_family_loss, predict_question as _predict_question,
        prepare_role as _prepare_role, select_inner_pairs as _select_inner_pairs,
        select_lambdas as _select_lambdas,
        verify_reference_contract as _verify_reference_contract,
        configure_solver_journal as _configure_solver_journal,
        reject_gene_validation as _reject_gene_validation,
    )
    globals().update({
        "np": _np, "verify_input_manifest": _verify_input_manifest,
        "write_json": _write_json, "R0Fold0Adapter": _R0Fold0Adapter,
        "EVALUATION_PATIENTS": _EVALUATION_PATIENTS, "FIT_PATIENTS": _FIT_PATIENTS,
        "LAMBDAS": _LAMBDAS, "SectionPair": _SectionPair,
        "question_cost": _question_cost, "question_scale": _question_scale,
        "question_truth": _question_truth,
        "questions_for_deployment": _questions_for_deployment,
        "strict_split_quantile": _strict_split_quantile,
        "CertifiedSolveError": _CertifiedSolveError, "FAMILIES": _FAMILIES,
        "AnalyticSolveError": _AnalyticSolveError,
        "NEW_ARMS": _NEW_ARMS, "fit_direct_grid": _fit_direct_grid,
        "fit_joint_grid": _fit_joint_grid, "fit_blend_grid": _fit_blend_grid,
        "held_family_loss": _held_family_loss, "predict_question": _predict_question,
        "prepare_role": _prepare_role, "select_inner_pairs": _select_inner_pairs,
        "select_lambdas": _select_lambdas,
        "verify_reference_contract": _verify_reference_contract,
        "configure_solver_journal": _configure_solver_journal,
        "reject_gene_validation": _reject_gene_validation,
    })


REFERENCE_ARMS = (
    "C15_RELATION", "FROZEN_MAIN", "FROZEN_LOCAL", "FROZEN_DIRECTED_SMOOTH",
    "SYMMETRIC_SPATIAL", "IMAGE_CONDUCTANCE", "AFFINE", "LOCAL_SPATIAL",
    "FULL_NATIVE", "DIRECT_FUNCTIONAL",
)
REFERENCE_IDENTITY = "CANDIDATE_IDENTITY"
C16_REFERENCE_ARMS = ("C16_COMMON_MOMENT", "DIRECT_EXPANDED_MAE",
                      "COMMON_MEAN_PLUS_NUGGET", "MOMENT_NO_CONDUCTANCE")
FIXTURE_NAMES = (
    "test_01_role_basis_scaler_exclusion_and_constant_deployment_span",
    "test_02_constant_annihilation_and_family_scale_contract",
    "test_03_psd_covariance_identity_and_h_lower_bound",
    "test_04_native_readout_and_union_identity",
    "test_05_tied_level_shape_span_and_constraint",
    "test_06_native_energy_trace_and_frobenius_cross_terms",
    "test_07_canonical_original_mapping_and_old_penalty_rejection",
    "test_08_truth_reference_and_evaluation_role_boundary",
    "test_09_control_tuning_and_backend_status_contracts",
    "test_10_one_tiny_known_optimum_psd_backend_solve",
)


def _relative_path(relative: str) -> Path:
    path = (REPO / relative).resolve(strict=True)
    path.relative_to(REPO)
    return path


def _same_path(actual: str, expected: str) -> bool:
    return os.path.normcase(os.path.abspath(actual)) == os.path.normcase(os.path.abspath(expected))


def _exclusive_fsynced_json(path: Path, packet: dict) -> None:
    payload = (json.dumps(packet, sort_keys=True, separators=(",", ":"),
                          allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def interpreter_handshake(config: dict) -> None:
    handshake = config["interpreter_handshake"]
    if (handshake["identity_schema"] != "virtualst.c17_r4_interpreter_identity.v1" or
            handshake["grant_schema"] != "virtualst.c17_r4_interpreter_grant.v1" or
            handshake["grant_wait_seconds_max"] != 30):
        raise ValueError("STOP_INVALID: interpreter handshake contract changed")
    identity_path = REPO / handshake["identity_path"]
    grant_path = REPO / handshake["grant_path"]
    identity_path.parent.resolve(strict=True).relative_to(REPO)
    grant_path.parent.resolve(strict=True).relative_to(REPO)
    if identity_path.exists() or grant_path.exists():
        raise ValueError("STOP_INVALID: interpreter identity/grant already exists")
    actuals = (sys.executable, getattr(sys, "_base_executable", ""),
               sys.prefix, sys.base_prefix)
    expecteds = (handshake["expected_sys_executable"],
                 handshake["expected_sys_base_executable"],
                 handshake["expected_sys_prefix"], handshake["expected_sys_base_prefix"])
    if any(not _same_path(actual, expected) for actual, expected in zip(actuals, expecteds)):
        raise ValueError("STOP_INVALID: actual Python interpreter/prefix does not match")
    if sys.version.split()[0] != config["runtime_versions"]["python"]:
        raise ValueError("STOP_INVALID: Python version changed")
    packages = {}
    names = (*handshake["venv_packages"], *handshake["base_reused_packages"])
    if set(names) != {"cvxpy", "clarabel", "scs", "numpy", "scipy", "osqp", "cffi"}:
        raise ValueError("STOP_INVALID: interpreter package set changed")
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"STOP_INVALID: package module absent: {name}")
        location = str(importlib.metadata.distribution(name).locate_file(""))
        root = (handshake["venv_site_packages"] if name in handshake["venv_packages"]
                else handshake["base_site_packages"])
        if (importlib.metadata.version(name) != config["runtime_versions"][name] or
                not _same_path(location, root) or
                not _same_path(os.path.commonpath((spec.origin, root)), root)):
            raise ValueError(f"STOP_INVALID: interpreter package location/version: {name}")
        packages[name] = {"version": importlib.metadata.version(name),
                          "module_origin": spec.origin,
                          "distribution_location": location}
    identity = {"schema": handshake["identity_schema"], "pid": os.getpid(),
                "sys_executable": sys.executable,
                "sys_base_executable": getattr(sys, "_base_executable", ""),
                "sys_prefix": sys.prefix, "sys_base_prefix": sys.base_prefix,
                "python_version": sys.version.split()[0], "packages": packages}
    temporary = identity_path.with_name(identity_path.name + ".tmp")
    _exclusive_fsynced_json(temporary, identity)
    os.rename(temporary, identity_path)
    digest = file_sha(identity_path)
    deadline = time.monotonic() + handshake["grant_wait_seconds_max"]
    while time.monotonic() < deadline:
        try:
            grant = json_read(grant_path)
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            time.sleep(.05)
            continue
        expected = {"schema": handshake["grant_schema"], "status": "GRANTED",
                    "pid": os.getpid(), "phase": "real", "attempt": "run01",
                    "identity_sha256": digest,
                    "source_lock_sha256": file_sha(HERE / "source_lock.json"),
                    "root_release_sha256": file_sha(HERE / "release_real_run01.json")}
        if any(grant.get(key) != value for key, value in expected.items()):
            raise ValueError("STOP_INVALID: interpreter grant binding mismatch")
        return
    raise TimeoutError("STOP_INVALID: interpreter grant not received within 30 seconds")


def verify_source_lock() -> dict:
    lock = json_read(HERE / "source_lock.json")
    if lock.get("schema") != "virtualst.c17_r4_source_lock.v1":
        raise ValueError("STOP_INVALID: C17-R4 source lock schema")
    frozen = lock.get("sha256", {})
    required = {
        "src/c17_split_energy_r4.py", "tests/test_c17_split_energy_r4.py",
        "experiments/C17_SPLIT_ENERGY_R4/run_c17.py",
        "experiments/C17_SPLIT_ENERGY_R4/invoke_c17.ps1",
        "experiments/C17_SPLIT_ENERGY_R4/execution_config.json",
        "experiments/C17_SPLIT_ENERGY_R4/input_manifest.json",
        "coordination/hub/C17_R4_SCALAR_CLOSURE_CARD_v001.md",
        "experiments/C17_SPLIT_ENERGY_R3/source_lock.json",
        "experiments/C17_SPLIT_ENERGY_R3/attempt_001.json",
        "experiments/C17_SPLIT_ENERGY_R3/fixture_result_run01.json",
        "experiments/C17_SPLIT_ENERGY_R3/run01/solve_journal.jsonl",
        "experiments/C17_SPLIT_ENERGY_R3/attempt_001.stderr.txt",
        "workstreams/validation_design/C17_R3_IMPLEMENTATION_RESULT_v001.md",
        "workstreams/validation_design/C17_R3_IMPLEMENTATION_RESULT_v001.json",
        "coordination/hub/C17_R3_RESULT_REVIEW_v001.md",
        "coordination/hub/C17_R3_RESULT_REVIEW_v001.json",
        "src/c17_split_energy_r3.py", "tests/test_c17_split_energy_r3.py",
        "experiments/C17_SPLIT_ENERGY_R3/run_c17.py",
        "experiments/C17_SPLIT_ENERGY_R3/invoke_c17.ps1",
        "experiments/C17_SPLIT_ENERGY_R3/execution_config.json",
        "experiments/C17_SPLIT_ENERGY_R3/input_manifest.json",
        "coordination/hub/C17_R3_EXACT_CONGRUENCE_CARD_v001.md",
        "experiments/C17_SPLIT_ENERGY_R2/source_lock.json",
        "experiments/C17_SPLIT_ENERGY_R2/attempt_001.json",
        "experiments/C17_SPLIT_ENERGY_R2/fixture_result_run01.json",
        "experiments/C17_SPLIT_ENERGY_R2/run01/solve_journal.jsonl",
        "experiments/C17_SPLIT_ENERGY_R2/attempt_001.stderr.txt",
        "workstreams/validation_design/C17_R2_IMPLEMENTATION_RESULT_v001.json",
        "coordination/hub/C17_R2_RESULT_REVIEW_v001.json",
        "src/c17_split_energy_r2.py", "tests/test_c17_split_energy_r2.py",
        "experiments/C17_SPLIT_ENERGY_R2/run_c17.py",
        "experiments/C17_SPLIT_ENERGY_R2/invoke_c17.ps1",
        "experiments/C17_SPLIT_ENERGY_R2/execution_config.json",
        "experiments/C17_SPLIT_ENERGY_R2/input_manifest.json",
        "coordination/hub/C17_R2_LINEAR_CANONICAL_CORRECTION_v001.md",
        "experiments/C17_SPLIT_ENERGY/source_lock.json",
        "experiments/C17_SPLIT_ENERGY/attempt_001.json",
        "experiments/C17_SPLIT_ENERGY/fixture_result_run01.json",
        "experiments/C17_SPLIT_ENERGY/run01/solve_journal.jsonl",
        "experiments/C17_SPLIT_ENERGY/attempt_001.stderr.txt",
        "workstreams/validation_design/C17_IMPLEMENTATION_RESULT_v001.json",
        "coordination/hub/C17_RESULT_REVIEW_v001.json",
        "src/c17_split_energy.py", "tests/test_c17_split_energy.py",
        "experiments/C17_SPLIT_ENERGY/run_c17.py",
        "experiments/C17_SPLIT_ENERGY/invoke_c17.ps1",
        "experiments/C17_SPLIT_ENERGY/execution_config.json",
        "experiments/C17_SPLIT_ENERGY/input_manifest.json",
        "coordination/hub/C17_EXECUTION_CARD_v001.md",
        "workstreams/method_innovation/C17_COMMON_FIELD_DESIGN_v001.md",
        "workstreams/method_innovation/C17_COMMON_FIELD_DESIGN_v001.json",
        "experiments/C16_COMMON_MOMENTS_R4/source_lock.json",
        "experiments/C16_COMMON_MOMENTS_R4/run01/fit_checkpoint.json",
        "experiments/C16_COMMON_MOMENTS_R4/run01/descriptive_summary.json",
        "experiments/C16_COMMON_MOMENTS_R4/run01/new_arm_function_rows.json",
        "experiments/C16_COMMON_MOMENTS_R4/attempt_001.json",
        "coordination/hub/C16_R4_RESULT_REVIEW_v001.json",
        "workstreams/validation_design/C16_R4_IMPLEMENTATION_RESULT_v001.json",
        "src/c16_common_moments_r4.py",
        "src/c16_common_moments_r4.py", "tests/test_c16_common_moments_r4.py",
        "experiments/C16_COMMON_MOMENTS_R4/run_c16.py",
        "experiments/C16_COMMON_MOMENTS_R4/invoke_c16.ps1",
        "experiments/C16_COMMON_MOMENTS_R4/execution_config.json",
        "experiments/C16_COMMON_MOMENTS_R4/input_manifest.json",
        "coordination/hub/C16_R4_APPROXIMATE_POLICY_v001.md",
        "coordination/hub/C16_R3_OBJECTIVE_CORRECTION_v001.md",
        "coordination/hub/C16_R2_NUMERICAL_CONTINUATION_v001.md",
        "coordination/hub/C16_EXECUTION_CARD_v001.md",
        "coordination/hub/C16_CANONICAL_DIAGNOSTIC_CARD_v001.md",
        "coordination/hub/C16_CANONICAL_DIAGNOSTIC_RESULT_v001.md",
        "coordination/hub/C16_RESOURCE_DIAGNOSIS_v001.json",
        "workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.md",
        "workstreams/method_innovation/C16_COMMON_OBJECT_DESIGN_v001.json",
        "workstreams/validation_design/C16_RUNTIME_v001.json",
        "experiments/C15_REAL_NATIVE_R2/source_lock.json",
        "experiments/C15_REAL_NATIVE_R2/run01/descriptive_summary.json",
        "experiments/C15_REAL_NATIVE_R2/run01/function_rows.json",
        "experiments/C15_REAL_NATIVE_R2/run_c15_native.py",
        "experiments/C15_REAL_NATIVE_R2/execution_config.json",
        "experiments/C16_COMMON_MOMENTS/source_lock.json",
        "experiments/C16_COMMON_MOMENTS/attempt_001.json",
        "experiments/C16_COMMON_MOMENTS/run01/failed_solver_certificate.json",
        "experiments/C16_COMMON_MOMENTS_R2/source_lock.json",
        "experiments/C16_COMMON_MOMENTS_R2/attempt_001.json",
        "experiments/C16_COMMON_MOMENTS_R2/run01/failed_solver_certificate.json",
        "experiments/C16_COMMON_MOMENTS_R3/source_lock.json",
        "experiments/C16_COMMON_MOMENTS_R3/attempt_001.json",
        "experiments/C16_COMMON_MOMENTS_R3/run01/failed_solver_certificate.json",
        "coordination/hub/C16_R3_RESULT_REVIEW_v001.json",
        "workstreams/validation_design/C16_R3_IMPLEMENTATION_RESULT_v001.json",
        "experiments/C16_CANONICAL_DIAGNOSTIC/run01/diagnostic_result.json",
        "src/c15_nativefield_adapter_r2.py", "src/c15_nativefield_adapter.py",
        "src/c15_nativefield_relation.py", "src/r0_readout.py",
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
    if (config.get("schema") != "virtualst.c17_r4_execution_config.v1" or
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
            fitting.get("gene_block_count") != 8 or
            fitting.get("level_dim") != 5 or fitting.get("shape_dim") != 4 or
            fitting.get("energy_epsilon") != 1e-6 or
            fitting.get("scientific_gene_objective_backend_scale") != 8 or
            fitting.get("direct_split_three_family_gene_objective_scale") != 8 or
            fitting.get("blend_stage_count") != 2 or
            fitting.get("single_lambda_selected_after_eight_gene_aggregation") is not True or
            fitting.get("new_scientific_gene_solves_max") != 520 or
            fitting.get("analytic_nugget_stages_expected") != 104 or
            fitting.get("total_scientific_stages_max") != 624 or
            fitting.get("new_scientific_solves_by_arm") != {
                "C17_SPLIT_ENERGY": 104, "SPLIT_FIELD_BLEND_NUGGET": 104,
                "TIED_LEVEL_SHAPE_TRACE": 104,
                "SPLIT_ENERGY_FROBENIUS": 104, "DIRECT_SPLIT_MAE": 104} or
            fitting.get("analytic_stages_by_arm") != {
                "SPLIT_FIELD_BLEND_NUGGET": 104} or
            fitting.get("solve_journal") !=
            "experiments/C17_SPLIT_ENERGY_R4/run01/solve_journal.jsonl" or
            fitting.get("solve_journal_schema") != "virtualst.c17_r4_solve_event.v1" or
            fitting.get("solve_journal_fsync_before_and_after_each_call") is not True or
            arms.get("candidate") != NEW_ARMS[0] or
            tuple(arms.get("new_genuine_controls", ())) != NEW_ARMS[1:] or
            tuple(arms.get("saved_c15_scientific_references", ())) != REFERENCE_ARMS or
            tuple(arms.get("saved_c16_scientific_references", ())) != C16_REFERENCE_ARMS or
            arms.get("total") != 19 or arms.get("genuine_controls") != 18 or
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
            limits.get("new_scientific_output_bytes") != 48 * 1024 ** 2 or
            limits.get("numerical_threads") != 1 or
            limits.get("global_prior_cpu_seconds") != 407.14967 or
            limits.get("global_prior_wall_seconds") != 399.6271766):
        raise ValueError("STOP_INVALID: C17-R4 finite scientific config changed")
    if config.get("solver_acceptance") != {
            "allowed_status_pairs": [
                {"clarabel_status": "Solved", "cvxpy_status": "optimal",
                 "report_label": "full-status"},
                {"clarabel_status": "AlmostSolved",
                 "cvxpy_status": "optimal_inaccurate",
                 "report_label": "approximate-status"}],
            "require_original_validation_for_approximate": True,
            "raw_primal_dual_residual_max": 1e-7,
            "relative_objective_gap_max": 1e-7,
            "original_primal_feasibility_max": 1e-7,
            "psd_eigenvalue_relative_floor": -1e-7,
            "post_fit_projection_or_clipping": False}:
        raise ValueError("STOP_INVALID: finite-accuracy status policy changed")
    if config.get("status_reporting") != {
            "counts_by_arm": True, "max_primal_residual_by_arm": True,
            "max_dual_residual_by_arm": True,
            "max_scaled_primal_dual_gap_by_arm": True,
            "checkpoint_and_summary": True, "science_calls_only": True}:
        raise ValueError("STOP_INVALID: optimization status report changed")
    objective = config.get("objective_mapping", {})
    if objective != {
            "matrix_representation": "unrestricted_upper_triangle_affine_symmetric",
            "candidate_penalty": "alpha_R_e_alpha_plus_trace_Q_e_M_plus_tau",
            "frobenius_control_penalty": "alpha_R_e_alpha_plus_b_Q_e_b_plus_trace_Q_e_M_Q_e_M_plus_tau_squared",
            "backend_scale_by_arm": {"C17_SPLIT_ENERGY": 8,
                                     "SPLIT_FIELD_BLEND_NUGGET": 8,
                                     "TIED_LEVEL_SHAPE_TRACE": 8,
                                     "SPLIT_ENERGY_FROBENIUS": 8,
                                     "DIRECT_SPLIT_MAE": 8,
                                     "TINY_PSD": 1},
            "blend_stage_backend_scale": {"mean": 8, "nugget": 8},
            "required_views": ["raw_primal_dual", "canonical_quadratic_plus_offset",
                               "chain_inverted", "reconstructed_expression",
                               "recomputed_original"],
            "relative_absolute_tolerance": 1e-7,
            "canonical_offset_required_every_call": True,
            "production_builder_fixed_point_regression": True,
            "frobenius_full_cross_terms_verified": True,
            "tied_equality_checked": True,
            "blend_stage_objectives_checked_separately": True,
            "absent_p_policy": {
                "allowed_phase": "science",
                "allowed_arm": "SPLIT_FIELD_BLEND_NUGGET",
                "allowed_stage": "nugget",
                "require_affine_original_objective": True,
                "interpretation": "implicit_zero_for_affine_blend_nugget",
                "reject_other_absent_p": True},
            "canonical_preparation_failure_journal_event": "preparation_failed"}:
        raise ValueError("STOP_INVALID: objective mapping contract changed")
    if config.get("solver_coordinate_congruence") != {
            "roots": "symmetric_positive_eigendecomposition_float64",
            "transform": "gamma_R_root_alpha_beta_Q_root_b_W_Q_root_M_Q_root",
            "inverse": "alpha_R_inv_gamma_b_Q_inv_beta_M_Q_inv_W_Q_inv",
            "fit_epsilon_unchanged": 1e-6,
            "allow_eigen_clip": False, "allow_rank_drop": False,
            "allow_extra_regularization": False,
            "root_identity_tolerance": 1e-7,
            "original_penalty_and_full_objective_recomputed": True,
            "original_output_upper_triangle": "M",
            "transformed_psd_additional_only": True}:
        raise ValueError("STOP_INVALID: exact congruence contract changed")
    if config.get("scalar_nugget_policy") != {
            "method": "lower_weighted_median", "stages": 104,
            "backend_science_max": 520, "total_science_stages_max": 624,
            "analytic_status_label": "closed_form",
            "tie": "smallest_nonnegative_minimizer",
            "h_zero_constant_loss": True, "reject_negative_h": True,
            "original_checks_required": True,
            "canonical_zero_p_required": True,
            "analytic_journal_events": ["analytic_before", "analytic_certified",
                                        "analytic_accepted", "analytic_rejected"]}:
        raise ValueError("STOP_INVALID: scalar nugget policy changed")
    runtime = Path(config["runtime_python"]).resolve(strict=True)
    if runtime != Path(getattr(sys, "_base_executable", "")).resolve():
        raise ValueError("STOP_INVALID: wrong frozen Python runtime")
    if not _same_path(sys.executable, config["runtime_venv_executable"]):
        raise ValueError("STOP_INVALID: wrong frozen virtual environment")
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
    c16 = config["saved_c16_reference_artifacts"]
    for stem in ("source_lock", "fit_checkpoint", "descriptive_summary",
                 "new_arm_function_rows"):
        item = c16[stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: C16 scientific reference changed: {stem}")
    if c16.get("decode_only_after_c17_fit_checkpoint_and_evaluation_opened") is not True:
        raise ValueError("STOP_INVALID: C16 reference decode boundary")
    for stem in ("attempt", "implementation_result", "result_review"):
        item = config["closed_r4_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed R4 evidence changed: {stem}")
    for stem in ("source_lock", "attempt", "failed_solver_certificate",
                 "canonical_diagnostic"):
        item = config["closed_r2_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed R2/diagnostic changed: {stem}")
    for stem in ("source_lock", "attempt", "failed_solver_certificate",
                 "result_review", "implementation_result"):
        item = config["closed_r3_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed R3 evidence changed: {stem}")
    for stem in ("source_lock", "attempt", "fixture_result", "solve_journal",
                 "stderr", "implementation_result", "result_review"):
        item = config["closed_c17_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed C17 evidence changed: {stem}")
    for stem in ("source_lock", "attempt", "fixture_result", "solve_journal",
                 "stderr", "implementation_result", "result_review"):
        item = config["closed_c17_r2_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed C17-R2 evidence changed: {stem}")
    for stem in ("source_lock", "attempt", "fixture_result", "solve_journal",
                 "stderr", "implementation_result", "result_review"):
        item = config["closed_c17_r3_artifacts"][stem]
        if file_sha(_relative_path(item["path"])) != item["sha256"]:
            raise ValueError(f"STOP_INVALID: closed C17-R3 evidence changed: {stem}")
    return artifacts


def run_fixture(result_dir: Path) -> bool:
    spec = importlib.util.spec_from_file_location("c17_fixed_literals", REPO / "tests" /
                                                 "test_c17_split_energy_r4.py")
    if spec is None or spec.loader is None:
        raise ValueError("STOP_INVALID: C17 literal module unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    available = {name for name in vars(module) if name.startswith("test_")}
    if available != set(FIXTURE_NAMES):
        raise ValueError("STOP_INVALID: exact ten literal function list changed")
    # Count the actual backend entry call without adding a second tiny solve.
    actual_solves = 0
    original = module.solve_certified
    tiny_path = result_dir / "fixture_tiny_certificate.json"

    def counted_solve(*args, **kwargs):
        nonlocal actual_solves
        try:
            certificate = original(*args, **kwargs)
            actual_solves += 1
            return certificate
        except CertifiedSolveError as exc:
            if exc.certificate.get("backend_called") is not False:
                actual_solves += 1
            write_json(result_dir / "fixture_tiny_failed_certificate.json", {
                "schema": "virtualst.c17_r4_tiny_failed_certificate.v1",
                "reason": str(exc), "raw_backend": exc.certificate})
            raise

    module.solve_certified = counted_solve

    tiny_certificate = None

    def persist_tiny(certificate):
        nonlocal tiny_certificate
        tiny_certificate = certificate
        write_json(tiny_path, {"schema": "virtualst.c17_r4_tiny_certificate.v1",
                               "certificate": certificate})

    module.fixture_certificate_sink = persist_tiny
    suite = unittest.TestSuite(unittest.FunctionTestCase(getattr(module, name))
                               for name in FIXTURE_NAMES)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if tiny_certificate is not None and not module.fixture_terminal:
        try:
            reject_gene_validation(tiny_certificate, RuntimeError("fixture assertion failed"))
        except CertifiedSolveError:
            pass
    print(stream.getvalue(), end="", flush=True)
    success = (result.wasSuccessful() and result.testsRun == 10 and
               len(result.skipped) == 0 and actual_solves == 1 and tiny_path.is_file())
    write_json(HERE / "fixture_result_run01.json", {
        "schema": "virtualst.c17_r4_fixture_result.v1",
        "expected_tests": 10, "tests_run": result.testsRun,
        "failure_count": len(result.failures), "error_count": len(result.errors),
        "skip_count": len(result.skipped), "tiny_backend_solves": actual_solves,
        "failures": [trace for _, trace in result.failures],
        "errors": [trace for _, trace in result.errors], "success": bool(success),
        "tiny_certificate_sha256": file_sha(tiny_path) if tiny_path.is_file() else None,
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
        "split_basis_standardizers": [_standard_record(s)
                                      for s in role.basis_standards],
        "R_e": role.R_e, "Q_e": role.Q_e,
        "energy_gram_diagnostics": role.gram_diagnostics,
        "energy_congruence": [{
            "R_root": item.R_root, "R_inv_root": item.R_inv_root,
            "Q_root": item.Q_root, "Q_inv_root": item.Q_inv_root,
            "diagnostics": item.diagnostics}
            for item in role.congruences],
        "split_basis_constant_convention": "unit scale; preserve deployment minus fit mean",
        "direct_constant_convention": "unit scale; preserve deployment minus fit mean",
    }


def _fit_record(fit: dict) -> dict:
    record = dict(fit)
    if fit["arm"] == "DIRECT_SPLIT_MAE":
        record["standardizers"] = {
            family: [_standard_record(s) for s in fit["standardizers"][family]]
            for family in FAMILIES}
    return record


def _gene_progress(result_dir: Path, role_id: str):
    directory = result_dir / "gene_fits"
    directory.mkdir(exist_ok=True)

    def persist(record: dict) -> dict:
        arm = record["arm"]
        lam = str(record["lambda"]).replace(".", "p")
        name = (f"{role_id}_{arm}_lambda{lam}_g{record['gene_index']:02d}_"
                f"{record['stage']}.json")
        path = directory / name
        write_json(path, {"schema": "virtualst.c17_r4_gene_fit.v1",
                          "role": role_id, **record})
        return {"path": f"run01/gene_fits/{name}", "sha256": file_sha(path)}

    return persist


def _fit_arm_grid(arm, pairs, role, options, lambdas, *, role_id,
                  result_dir) -> dict:
    progress = _gene_progress(result_dir, role_id)
    if arm in ("C17_SPLIT_ENERGY", "TIED_LEVEL_SHAPE_TRACE",
               "SPLIT_ENERGY_FROBENIUS"):
        return fit_joint_grid(pairs, role, options, arm=arm,
                              lambdas=lambdas, role_id=role_id, progress=progress)
    if arm == "DIRECT_SPLIT_MAE":
        return fit_direct_grid(pairs, role, options, lambdas=lambdas,
                               role_id=role_id, progress=progress)
    if arm == "SPLIT_FIELD_BLEND_NUGGET":
        return fit_blend_grid(pairs, role, options, lambdas=lambdas,
                              role_id=role_id, progress=progress)
    raise ValueError("unknown fixed C17 arm")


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
    scientific_backend_count = 0
    analytic_stage_count = 0
    nuisance_fit_count = 0
    for fold_index, held_patient in enumerate(FIT_PATIENTS, 1):
        train, held = select_inner_pairs(pairs, held_patient)
        if len({p.deployment.patient_id for p in train}) != 3:
            raise ValueError("STOP_INVALID: LOPO training role not three patients")
        role = prepare_role(train, deployments)
        nuisance_fit_count += 1
        role_path = result_dir / f"inner_{fold_index:02d}_role.json"
        write_json(role_path, {"schema": "virtualst.c17_r4_inner_role.v1",
                               "held_patient": held_patient,
                               "role": _role_record(role, tuple(sorted({
                                   p.deployment.patient_id for p in train})))})
        grids = {}
        grid_artifacts = {}
        for arm in NEW_ARMS:
            role_id = f"inner_{fold_index:02d}"
            grid = _fit_arm_grid(arm, train, role, options, LAMBDAS,
                                 role_id=role_id, result_dir=result_dir)
            scientific_backend_count += 8 * 3
            if arm == "SPLIT_FIELD_BLEND_NUGGET":
                analytic_stage_count += 8 * 3
            grid_path = result_dir / f"inner_{fold_index:02d}_{arm}_grid.json"
            write_json(grid_path, {"schema": "virtualst.c17_r4_inner_grid.v1",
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
    write_json(final_role_path, {"schema": "virtualst.c17_r4_final_role.v1",
                                 "role": _role_record(final_role, FIT_PATIENTS),
                                 "selected_lambdas": selected})
    final_models = {}
    final_artifacts = {}
    for arm in NEW_ARMS:
        grid = _fit_arm_grid(arm, pairs, final_role, options, (selected[arm],),
                             role_id="final", result_dir=result_dir)
        scientific_backend_count += 8
        if arm == "SPLIT_FIELD_BLEND_NUGGET":
            analytic_stage_count += 8
        fit = grid[selected[arm]]
        final_models[arm] = fit
        path = result_dir / f"final_{arm}.json"
        write_json(path, {"schema": "virtualst.c17_r4_final_arm.v1", "arm": arm,
                          "role_sha256": file_sha(final_role_path),
                          "selected_lambda": selected[arm],
                          "fit": _fit_record(fit),
                          "fit_role_score": _role_scores(pairs, final_role, fit)})
        final_artifacts[arm] = {"path": path.name, "sha256": file_sha(path)}
    if (scientific_backend_count != 520 or analytic_stage_count != 104 or
            scientific_backend_count + analytic_stage_count != 624 or
            nuisance_fit_count != 5):
        raise RuntimeError("UNCERTAIN_COMPUTATION: backend/analytic/nuisance cardinality")
    checkpoint = {
        "inner_roles": inner_records,
        "selected_lambdas": selected,
        "final_role_artifact": {"path": final_role_path.name,
                                "sha256": file_sha(final_role_path)},
        "final_arm_artifacts": final_artifacts,
        "scientific_backend_gene_solves": scientific_backend_count,
        "analytic_nugget_stages": analytic_stage_count,
        "total_scientific_stages": scientific_backend_count + analytic_stage_count,
        "scalar_nugget_tie_rule": "smallest_nonnegative_minimizer",
        "shared_native_nuisance_fits": nuisance_fit_count,
        "tiny_literal_backend_solves": 1,
    }
    return checkpoint, final_models, final_role


def journal_summary(result_dir: Path, *, require_complete: bool) -> dict:
    path = result_dir / "solve_journal.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        events = [json.loads(line) for line in handle if line.strip()]
    if any(event.get("schema") != "virtualst.c17_r4_solve_event.v1"
           for event in events):
        raise ValueError("STOP_INVALID: mixed solve/analytic journal schema")
    before = [event for event in events if event["event"] == "before"]
    accepted = [event for event in events if event["event"] == "accepted"]
    rejected = [event for event in events if event["event"] == "rejected"]
    preparation_failed = [event for event in events
                          if event["event"] == "preparation_failed"]
    analytic_before = [event for event in events
                       if event["event"] == "analytic_before"]
    analytic_certified = [event for event in events
                          if event["event"] == "analytic_certified"]
    analytic_accepted = [event for event in events
                         if event["event"] == "analytic_accepted"]
    analytic_rejected = [event for event in events
                         if event["event"] == "analytic_rejected"]
    indexes = [event["index"] for event in before]
    if indexes != list(range(1, len(before) + 1)):
        raise ValueError("STOP_INVALID: solve journal index discontinuity")
    analytic_indexes = [event["analytic_index"] for event in analytic_before]
    if analytic_indexes != list(range(1, len(analytic_before) + 1)):
        raise ValueError("STOP_INVALID: analytic journal index discontinuity")
    if require_complete and (len(before) != 521 or len(accepted) != 521 or
                             rejected or preparation_failed or
                             {event["index"] for event in accepted} != set(indexes) or
                             sum(event["phase"] == "fixture" for event in before) != 1 or
                             sum(event["phase"] == "science" for event in before) != 520 or
                             len(analytic_before) != 104 or
                             len(analytic_certified) != 104 or
                             len(analytic_accepted) != 104 or analytic_rejected or
                             {event["analytic_index"] for event in analytic_certified} !=
                             set(analytic_indexes) or
                             {event["analytic_index"] for event in analytic_accepted} !=
                             set(analytic_indexes) or
                             any(event["phase"] != "science" or
                                 event["arm"] != "SPLIT_FIELD_BLEND_NUGGET" or
                                 event["stage"] != "nugget"
                                 for event in analytic_before)):
        raise RuntimeError("UNCERTAIN_COMPUTATION: incomplete backend/analytic journal")
    science_accepted = [event for event in accepted if event["phase"] == "science"]
    status_by_arm = {}
    for arm in NEW_ARMS:
        events = [event for event in science_accepted if event["arm"] == arm]
        if any((event["backend_status"], event["cvxpy_status"],
                event["status_label"]) not in (
                    ("Solved", "optimal", "full-status"),
                    ("AlmostSolved", "optimal_inaccurate", "approximate-status"))
               for event in events):
            raise ValueError("STOP_INVALID: accepted status pair changed")
        residuals = [max(float(event["r_prim"]), float(event["r_dual"]))
                     for event in events]
        status_by_arm[arm] = {
            "accepted_calls": len(events),
            "full_status_calls": sum(event["status_label"] == "full-status"
                                     for event in events),
            "approximate_status_calls": sum(
                event["status_label"] == "approximate-status" for event in events),
            "max_primal_residual": (max(float(event["r_prim"]) for event in events)
                                    if events else None),
            "max_dual_residual": (max(float(event["r_dual"]) for event in events)
                                  if events else None),
            "max_residual": max(residuals) if events else None,
            "max_scaled_primal_dual_gap": (
                max(float(event["scaled_primal_dual_gap"]) for event in events)
                if events else None),
        }
    if len(science_accepted) != sum(item["accepted_calls"]
                                    for item in status_by_arm.values()):
        raise ValueError("STOP_INVALID: accepted scientific arm missing")
    if require_complete and {
            arm: status_by_arm[arm]["accepted_calls"] for arm in NEW_ARMS} != {
            "C17_SPLIT_ENERGY": 104, "SPLIT_FIELD_BLEND_NUGGET": 104,
            "TIED_LEVEL_SHAPE_TRACE": 104,
            "SPLIT_ENERGY_FROBENIUS": 104, "DIRECT_SPLIT_MAE": 104}:
        raise RuntimeError("UNCERTAIN_COMPUTATION: arm solve cardinality")
    if any(event["status_label"] != "closed_form" for event in analytic_accepted):
        raise ValueError("STOP_INVALID: analytic stages masquerade as backend status")
    analytic_max = {
        key: (max(float(event[key]) for event in analytic_certified)
              if analytic_certified else None)
        for key in ("absolute_primal_dual_gap", "max_dual_bound_violation",
                    "max_epigraph_violation", "complementarity")}
    return {"path": "run01/solve_journal.jsonl", "sha256": file_sha(path),
            "before_calls": len(before), "accepted_calls": len(accepted),
            "rejected_calls": len(rejected), "science_calls": sum(
                event["phase"] == "science" for event in before),
            "canonical_preparation_failures": preparation_failed,
            "accepted_science_calls": len(science_accepted),
            "analytic_before_stages": len(analytic_before),
            "analytic_certified_stages": len(analytic_certified),
            "analytic_accepted_stages": len(analytic_accepted),
            "analytic_rejected_stages": len(analytic_rejected),
            "analytic_status_label": "closed_form",
            "analytic_max_diagnostics": analytic_max,
            "status_by_arm": status_by_arm}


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
        raise RuntimeError("UNCERTAIN_COMPUTATION: C17 new-arm row count")
    return rows


def summarize(rows: list[dict], c15_summary: dict, c16_summary: dict,
              binding: dict) -> dict:
    eval_rows = [r for r in rows if r["role"] == "evaluation"]
    arms = (*REFERENCE_ARMS, *C16_REFERENCE_ARMS, *NEW_ARMS)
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
            old = c15_summary["family_loss"][arm][family]
            new = family_loss[arm][family]
            if old is None or new is None or abs(old - new) > 1e-8 * max(1.0, abs(old)):
                raise ValueError("STOP_INVALID: recomputed saved C15 reference loss differs")
    for arm in C16_REFERENCE_ARMS:
        for family in FAMILIES:
            old = c16_summary["family_loss"][arm][family]
            new = family_loss[arm][family]
            if old is None or new is None or abs(old - new) > 1e-8 * max(1.0, abs(old)):
                raise ValueError("STOP_INVALID: recomputed saved C16 reference loss differs")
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
        "fit_plus_evaluation_rows_new_arms": (
            len(rows) - 26 * 13 * 8 * (len(REFERENCE_ARMS) + len(C16_REFERENCE_ARMS))),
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


def run_real(result_dir: Path) -> None:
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
    write_json(result_dir / "pre_fit_binding.json", {
        "schema": "virtualst.c17_r4_pre_fit_binding.v1",
        "source_lock_sha256": file_sha(HERE / "source_lock.json"),
        "execution_config_sha256": file_sha(config_path),
        "input_manifest_sha256": file_sha(manifest_path),
        "reference_artifact_hashes": config["saved_reference_artifacts"],
        "c16_reference_artifact_hashes": config["saved_c16_reference_artifacts"],
        "closed_r4_artifacts": config["closed_r4_artifacts"],
        "closed_c17_artifacts": config["closed_c17_artifacts"],
        "closed_c17_r2_artifacts": config["closed_c17_r2_artifacts"],
        "closed_c17_r3_artifacts": config["closed_c17_r3_artifacts"],
        "closed_r1_artifacts": config["closed_r1_artifacts"],
        "closed_r2_artifacts": config["closed_r2_artifacts"],
        "closed_r3_artifacts": config["closed_r3_artifacts"],
        "interpreter_identity_sha256": file_sha(HERE / "interpreter_identity_run01.json"),
        "interpreter_grant_sha256": file_sha(HERE / "interpreter_grant_run01.json"),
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
            "schema": "virtualst.c17_r4_failed_solver_certificate.v1",
            "reason": str(exc), "raw_backend": exc.certificate,
            "evaluation_truth_opened": False,
            "solve_journal": journal_summary(result_dir, require_complete=False),
        })
        raise
    except AnalyticSolveError as exc:
        write_json(result_dir / "failed_analytic_certificate.json", {
            "schema": "virtualst.c17_r4_failed_analytic_certificate.v1",
            "reason": str(exc), "closed_form": exc.certificate,
            "evaluation_truth_opened": False,
            "solve_journal": journal_summary(result_dir, require_complete=False),
        })
        raise
    journal = journal_summary(result_dir, require_complete=True)
    write_json(result_dir / "fit_checkpoint.json", {
        "schema": "virtualst.c17_r4_frozen_fit.v1",
        "source_lock_sha256": file_sha(HERE / "source_lock.json"),
        "execution_config_sha256": file_sha(config_path),
        "input_manifest_sha256": file_sha(manifest_path),
        "reference_hashes": {k: v["sha256"] for k, v in
                             config["saved_reference_artifacts"].items()
                             if isinstance(v, dict) and "sha256" in v},
        "c16_reference_hashes": {k: v["sha256"] for k, v in
                                  config["saved_c16_reference_artifacts"].items()
                                  if isinstance(v, dict) and "sha256" in v},
        "fit": fit_packet,
        "solve_journal": journal,
        "optimization_status_by_arm": journal["status_by_arm"],
        "analytic_nugget_status": {
            "accepted_stages": journal["analytic_accepted_stages"],
            "status_label": journal["analytic_status_label"],
            "max_diagnostics": journal["analytic_max_diagnostics"]},
        "scalar_nugget_tie_rule": "smallest_nonnegative_minimizer",
        "scalar_tie_disclosure": (
            "The lower weighted median selects the smallest nonnegative "
            "minimizer of a flat optimum; earlier generic-solver tie selection "
            "was unspecified and predictions need not be identical."),
        "optimization_status_interpretation": (
            "Finite-accuracy numerical diagnostics, not exact global-optimality "
            "or prediction-error certificates."),
        "fit_count_io_events": adapter.input_io_events.copy(),
        "n_final_calibration_patients": 0,
        "evaluation_truth_opened": False,
    })
    checkpoint_sha = file_sha(result_dir / "fit_checkpoint.json")
    # This immutable marker precedes the first evaluation Y or saved row decode.
    write_json(result_dir / "evaluation_opened.json", {
        "schema": "virtualst.c17_r4_evaluation_opened.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "first_evaluation_patient": eval_items[0]["patient_id"],
        "first_evaluation_section": eval_items[0]["section_id"],
    })
    eval_deployments = [adapter.load_deployment(patient_id=item["patient_id"],
                                                section_id=item["section_id"],
                                                role="evaluation") for item in eval_items]
    eval_pairs = [SectionPair(d, adapter.load_truth(d, purpose="evaluation"))
                  for d in eval_deployments]
    c15_packet = json_read(_relative_path(
        config["saved_reference_artifacts"]["function_rows"]["path"]))
    c15_rows = c15_packet["rows"]
    c15_binding = verify_reference_contract(c15_rows, [*fit_pairs, *eval_pairs],
                                            (*REFERENCE_ARMS, REFERENCE_IDENTITY))
    if c15_binding["verified_rows"] != 26 * 13 * 8 * 11:
        raise ValueError("STOP_INVALID: exact C15 reference row count")
    c15_summary = json_read(_relative_path(
        config["saved_reference_artifacts"]["descriptive_summary"]["path"]))
    c16_packet = json_read(_relative_path(
        config["saved_c16_reference_artifacts"]["new_arm_function_rows"]["path"]))
    c16_rows = c16_packet["rows"]
    c16_binding = verify_reference_contract(c16_rows, [*fit_pairs, *eval_pairs],
                                            C16_REFERENCE_ARMS)
    if c16_binding["verified_rows"] != 26 * 13 * 8 * 4:
        raise ValueError("STOP_INVALID: exact C16 reference row count")
    c16_summary = json_read(_relative_path(
        config["saved_c16_reference_artifacts"]["descriptive_summary"]["path"]))
    new_rows = evaluate_new([*fit_pairs, *eval_pairs], role, models)
    write_json(result_dir / "new_arm_function_rows.json", {
        "schema": "virtualst.c17_r4_new_arm_function_rows.v1", "rows": new_rows,
    })
    scientific_c15 = [row for row in c15_rows if row["arm"] in REFERENCE_ARMS]
    binding = {"C15": c15_binding, "C16_R4": c16_binding}
    summary = summarize([*scientific_c15, *c16_rows, *new_rows],
                        c15_summary, c16_summary, binding)
    io_events = adapter.input_io_events.copy()
    io_keys = ("mapped_count_file_bytes", "truth_load_hash_pass_bytes",
               "all_assay_normalization_logical_bytes", "panel_gather_logical_bytes")
    write_json(result_dir / "input_io_ledger.json", {
        "schema": "virtualst.c17_r4_input_io_ledger.v1",
        "source": "adapter call accounting; OS physical bytes/page-cache hits unknown",
        "pre_fit_opaque_count_hash_pass_bytes": sum(item["count_npy_bytes"] for item in items),
        "events": io_events,
        "totals": {key: sum(int(event[key]) for event in io_events) for key in io_keys},
    })
    write_json(result_dir / "descriptive_summary.json", {
        "schema": "virtualst.c17_r4_descriptive_summary.v1",
        "fit_checkpoint_sha256": checkpoint_sha,
        "evaluation_opened_sha256": file_sha(result_dir / "evaluation_opened.json"),
        "new_arm_function_rows_sha256": file_sha(result_dir / "new_arm_function_rows.json"),
        "input_io_ledger_sha256": file_sha(result_dir / "input_io_ledger.json"),
        "c15_reference_rows_sha256": file_sha(_relative_path(
            config["saved_reference_artifacts"]["function_rows"]["path"])),
        "c16_reference_rows_sha256": file_sha(_relative_path(
            config["saved_c16_reference_artifacts"]["new_arm_function_rows"]["path"])),
        "optimization_status_by_arm": journal["status_by_arm"],
        "analytic_nugget_status": {
            "accepted_stages": journal["analytic_accepted_stages"],
            "status_label": journal["analytic_status_label"],
            "max_diagnostics": journal["analytic_max_diagnostics"]},
        "scalar_nugget_tie_rule": "smallest_nonnegative_minimizer",
        "scalar_tie_disclosure": (
            "This prospective lower-endpoint tie rule can change predictions "
            "when the scalar optimum is an interval."),
        "optimization_status_interpretation": (
            "Finite-accuracy numerical diagnostics, not exact global-optimality "
            "or robust superiority for small performance differences."),
        **summary,
    })
    print(f"C17-R4 complete: {summary['decision']} with {len(new_rows)} new-arm rows",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("real",))
    parser.add_argument("--attempt", choices=("run01",), default="run01")
    args = parser.parse_args()
    if args.phase != "real" or args.attempt != "run01":
        raise ValueError("C17-R4 accepts one compound real/run01 invocation")
    verify_source_lock()
    config = json_read(HERE / "execution_config.json")
    interpreter_handshake(config)
    _load_science_modules()
    verify_config(config)
    result_dir = HERE / "run01"
    result_dir.mkdir(exist_ok=False)
    configure_solver_journal(result_dir / "solve_journal.jsonl")
    if not run_fixture(result_dir):
        return 1
    run_real(result_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
