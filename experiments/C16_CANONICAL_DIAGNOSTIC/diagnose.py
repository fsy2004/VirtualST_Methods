"""One fixed-point CVXPY canonical objective diagnostic; never optimize.

This script uses only synthetic constants and the one saved C16-R2 accepted
gene certificate. It does not open native inputs, evaluation data, or C15 rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import clarabel
import cvxpy as cp
import cvxpy.settings as settings
import numpy as np
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL
from cvxpy.reductions.solvers.solving_chain import SolvingChain


REPO = Path(__file__).resolve().parents[2]
SAVED_FIT = (REPO / "experiments/C16_COMMON_MOMENTS_R2/run01/gene_fits/"
             "inner_01_C16_COMMON_MOMENT_lambda0p01_g00_moment.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "diagnostic_result.json"
EXPECTED_VENV = "C:/Users/fsy/Desktop/VirtualST_Methods/work/c16-venv"
EXPECTED_BASE = "C:/Users/fsy/AppData/Local/Programs/Python/Python312"


def runtime_identity() -> dict:
    actual = {"pid": os.getpid(), "python_version": sys.version.split()[0],
              "sys_executable": sys.executable,
              "sys_base_executable": getattr(sys, "_base_executable", ""),
              "sys_prefix": sys.prefix, "sys_base_prefix": sys.base_prefix,
              "cvxpy_version": cp.__version__, "clarabel_version": clarabel.__version__,
              "numpy_version": np.__version__}
    expected_paths = {
        "sys_executable": EXPECTED_VENV + "/Scripts/python.exe",
        "sys_base_executable": EXPECTED_BASE + "/python.exe",
        "sys_prefix": EXPECTED_VENV, "sys_base_prefix": EXPECTED_BASE,
    }
    def normalized(path):
        return os.path.normcase(os.path.abspath(path))
    if (actual["python_version"] != "3.12.5" or
            actual["cvxpy_version"] != "1.7.5" or
            actual["clarabel_version"] != "0.11.1" or
            actual["numpy_version"] != "2.4.6" or
            any(normalized(actual[key]) != normalized(value)
                for key, value in expected_paths.items())):
        raise RuntimeError("Pinned diagnostic interpreter/package identity mismatch")
    return actual


def forbidden_solver_entry(*_args, **_kwargs):
    raise RuntimeError("ZERO_SOLVER_DIAGNOSTIC: optimizer entry forbidden")


def block_all_solver_entries() -> None:
    # These guards are installed before construction or canonicalization.
    cp.Problem.solve = forbidden_solver_entry
    cp.Problem._solve = forbidden_solver_entry
    SolvingChain.solve_via_data = forbidden_solver_entry
    CLARABEL.solve_via_data = forbidden_solver_entry
    clarabel.DefaultSolver = forbidden_solver_entry


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_problem(formulation: str):
    b = cp.Variable(2, name="b")
    tau = cp.Variable(nonneg=True, name="tau")
    t = cp.Variable(3, nonneg=True, name="absolute_loss_epigraph")
    if formulation == "symmetric_matrix_sum_squares":
        matrix_variable = cp.Variable((2, 2), symmetric=True, name="M_symmetric")
        M = matrix_variable
        matrix_penalty = cp.sum_squares(M)
    elif formulation == "explicit_vector_frobenius":
        matrix_variable = cp.Variable(3, name="m_upper_triangle")
        M = cp.bmat([[matrix_variable[0], matrix_variable[1]],
                     [matrix_variable[1], matrix_variable[2]]])
        matrix_penalty = cp.quad_form(matrix_variable, np.diag([1., 2., 1.]))
    else:
        raise ValueError("unknown fixed formulation")

    lam = cp.Parameter(nonneg=True, value=.01, name="lambda")
    xb = np.array([[1., -.5], [.2, .7], [-.4, .3]], dtype=np.float64)
    xm = np.array([[1., .5, .5, 2.], [-.2, 1., 1., .4],
                   [.3, -.7, -.7, .8]], dtype=np.float64)
    xt = np.array([0., 1., -1.], dtype=np.float64)
    y = np.array([.2, -.1, .3], dtype=np.float64)
    original_w = np.array([.2, .3, .5], dtype=np.float64) / 8.
    residual = xb @ b + xm @ cp.vec(M, order="C") + xt * tau - y
    loss = cp.sum(cp.multiply(original_w, t))
    penalty = (lam / 8) * (cp.sum_squares(b) + matrix_penalty + cp.square(tau))
    K = cp.bmat([[cp.Constant(np.ones((1, 1))), cp.reshape(b, (1, 2), order="C")],
                 [cp.reshape(b, (2, 1), order="C"), M]])
    problem = cp.Problem(cp.Minimize(8 * (loss + penalty)),
                         [t >= residual, t >= -residual, K >> 0])
    return problem, {"b": b, "matrix_variable": matrix_variable,
                     "M": M, "tau": tau, "t": t, "lambda": lam,
                     "original_w": original_w}


def fixed_points():
    return (
        {"name": "zero", "b": [0., 0.], "M": [[0., 0.], [0., 0.]],
         "tau": 0., "t": [10., 10., 10.]},
        {"name": "positive_offdiagonal", "b": [.1, -.2],
         "M": [[1., .25], [.25, 2.]], "tau": .3, "t": [10., 10., 10.]},
        {"name": "negative_offdiagonal", "b": [-.3, .15],
         "M": [[.7, -.4], [-.4, 1.5]], "tau": .7, "t": [10., 10., 10.]},
    )


def canonical_coordinate_vector(program, handles: dict, formulation: str,
                                point: dict) -> tuple[np.ndarray, list[dict]]:
    """Fill the actual ParamConeProg variable blocks, including packed M."""
    x = np.zeros(program.x.size, dtype=np.float64)
    values = {
        handles["b"].id: np.asarray(point["b"], dtype=np.float64),
        handles["tau"].id: np.asarray([point["tau"]], dtype=np.float64),
        handles["t"].id: np.asarray(point["t"], dtype=np.float64),
    }
    matrix = np.asarray(point["M"], dtype=np.float64)
    # CvxAttr2Constr reduces symmetric M to a three-entry upper-triangle
    # variable (np.triu_indices order); the explicit formulation uses the
    # same three independent coordinates directly.
    values[handles["matrix_variable"].id] = matrix[np.triu_indices(2)]
    mapping = []
    expected_ids = set(values)
    actual_ids = set(program.var_id_to_col)
    if actual_ids != expected_ids:
        raise RuntimeError(f"Unexpected canonical variable IDs: {sorted(actual_ids ^ expected_ids)}")
    for variable in program.variables:
        start = int(program.var_id_to_col[variable.id])
        value = values[variable.id].reshape(-1, order="F")
        if value.size != variable.size:
            raise RuntimeError(f"Canonical variable width changed: {variable.name()}")
        x[start:start + variable.size] = value
        mapping.append({"id": variable.id, "canonical_name": variable.name(),
                        "start": start, "size": variable.size,
                        "coordinates": value.tolist(),
                        "source": ("packed symmetric upper triangle"
                                   if variable.id == handles["matrix_variable"].id and
                                   formulation == "symmetric_matrix_sum_squares" else
                                   "explicit upper triangle" if variable.id ==
                                   handles["matrix_variable"].id else "direct variable")})
    return x, sorted(mapping, key=lambda item: item["start"])


def inspect_formulation(formulation: str) -> dict:
    problem, handles = build_problem(formulation)
    data, chain, inverse_data = problem.get_problem_data(
        cp.CLARABEL, solver_opts={"max_iter": 200, "tol_gap_abs": 1e-8,
                                 "tol_gap_rel": 1e-8, "tol_feas": 1e-8,
                                 "max_threads": 1})
    program = data[settings.PARAM_PROB]
    P = data.get(settings.P)
    if P is None:
        raise RuntimeError("Expected quadratic canonical P matrix is absent")
    P_dense = np.asarray(P.toarray(), dtype=np.float64)
    c = np.asarray(data[settings.C], dtype=np.float64).reshape(-1)
    offset = float(inverse_data[-1][settings.OFFSET])
    if P_dense.shape != (program.x.size, program.x.size) or c.size != program.x.size:
        raise RuntimeError("Canonical quadratic dimensions disagree")
    point_records = []
    for point in fixed_points():
        handles["b"].value = np.asarray(point["b"], dtype=np.float64)
        handles["matrix_variable"].value = (
            np.asarray(point["M"], dtype=np.float64)
            if formulation == "symmetric_matrix_sum_squares" else
            np.asarray(point["M"], dtype=np.float64)[np.triu_indices(2)])
        handles["tau"].value = float(point["tau"])
        handles["t"].value = np.asarray(point["t"], dtype=np.float64)
        x, mapping = canonical_coordinate_vector(program, handles, formulation, point)
        original = float(problem.objective.value)
        matrix = np.asarray(point["M"], dtype=np.float64)
        manual = float(np.dot(8 * handles["original_w"], point["t"]) +
                       .01 * (np.dot(point["b"], point["b"]) +
                              np.sum(matrix * matrix) + point["tau"] ** 2))
        without_offset = float(.5 * x @ P_dense @ x + c @ x)
        canonical = without_offset + offset
        point_records.append({"name": point["name"], "matrix": point["M"],
                              "b": point["b"], "tau": point["tau"], "t": point["t"],
                              "canonical_x": x.tolist(), "coordinate_mapping": mapping,
                              "direct_expression_value": original,
                              "independent_manual_value": manual,
                              "canonical_without_offset": without_offset,
                              "canonical_with_offset": canonical,
                              "direct_minus_canonical_without_offset": original - without_offset,
                              "direct_minus_canonical_with_offset": original - canonical})
    return {"formulation": formulation, "reduction_chain": [
                type(reduction).__name__ for reduction in chain.reductions],
            "parameter_lambda": .01, "canonical_offset": offset,
            "canonical_P": P_dense.tolist(), "canonical_c": c.tolist(),
            "points": point_records}


def saved_gene_correspondence() -> dict:
    with SAVED_FIT.open("r", encoding="utf-8") as handle:
        fit = json.load(handle)
    if (fit.get("gene_id") != "ENSG00000255823" or
            fit.get("arm") != "C16_COMMON_MOMENT" or
            fit.get("lambda") != .01 or fit.get("gene_index") != 0):
        raise RuntimeError("Saved single-gene evidence identity changed")
    matrix = np.asarray(fit["M"], dtype=np.float64)
    if matrix.shape != (5, 5):
        raise RuntimeError("Saved single-gene matrix shape changed")
    raw = float(fit["backend"]["obj_val_primal"])
    direct = float(fit["scaled_backend_original_check"]["cvxpy_objective"])
    difference = direct - raw
    candidate_missing_penalty = .01 * float(np.sum(matrix * matrix))
    return {"saved_fit_path": str(SAVED_FIT.relative_to(REPO)).replace("\\", "/"),
            "saved_fit_sha256": sha256(SAVED_FIT), "raw_clarabel_primal": raw,
            "cvxpy_expression_value": direct,
            "cvxpy_minus_raw": difference,
            "lambda_times_matrix_frobenius_squared": candidate_missing_penalty,
            "difference_minus_candidate": difference - candidate_missing_penalty,
            "interpretation": "Scalar correspondence is corroborative only; no real problem canonicalization or solver call."}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    block_all_solver_entries()
    identity = runtime_identity()
    results = [inspect_formulation(name) for name in
               ("symmetric_matrix_sum_squares", "explicit_vector_frobenius")]
    for result in results:
        if any(not math.isfinite(point["direct_expression_value"])
               for point in result["points"]):
            raise RuntimeError("Nonfinite fixed-point objective")
    packet = {"schema": "virtualst.c16_canonical_fixed_point_diagnostic.v1",
              "solver_calls": 0, "synthetic_fixed_points_per_formulation": 3,
              "runtime_identity": identity,
              "formulations": results,
              "single_saved_gene_scalar_correspondence": saved_gene_correspondence()}
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(packet, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_BINARY, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    print("ZERO_SOLVER_DIAGNOSTIC_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
