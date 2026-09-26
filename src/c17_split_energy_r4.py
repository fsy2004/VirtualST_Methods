"""One C17 split-level/shape common-field screen; no work on import."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence

import cvxpy as cp
import cvxpy.settings as cps
import numpy as np
from scipy import sparse

from src.c15_nativefield_relation import (
    FIT_PATIENTS, LAMBDAS, NativeFit, Question, SectionPair,
    build_section_basis, choose_lambda, fit_bandwidth,
    native_patient_spot_weights, predict_native, question_cost,
    question_scale, question_truth, questions_for_deployment,
)
from src.c16_common_moments_r4 import (
    CertifiedSolveError, _check_fit_pairs,
    _epigraph, _raw_certificate, _section_weights, _strict_backend,
    aggregate_original_objective, apply_direct_standardizer,
    fit_direct_standardizer, fit_fixed_nuisance, moment_matrix_from_upper,
    reassemble_gene_order, select_inner_pairs, validate_objective_mapping_values,
    validate_original, validate_psd, verify_reference_contract,
)


FAMILIES = ("C", "G", "H")
FAMILY_QUESTIONS = {"C": 7, "G": 2, "H": 4}
NEW_ARMS = ("C17_SPLIT_ENERGY", "SPLIT_FIELD_BLEND_NUGGET",
            "TIED_LEVEL_SHAPE_TRACE", "SPLIT_ENERGY_FROBENIUS",
            "DIRECT_SPLIT_MAE")
TOL = 1e-7
EPSILON = 1e-6
_SOLVE_JOURNAL: Path | None = None
_SOLVE_INDEX = 0
_ANALYTIC_INDEX = 0


class AnalyticSolveError(RuntimeError):
    def __init__(self, message: str, certificate: Mapping):
        super().__init__(message)
        self.certificate = dict(certificate)


@dataclass(frozen=True)
class BasisStandardizer:
    mean: np.ndarray
    sd: np.ndarray
    raw_sd: np.ndarray
    constant_at_fit: np.ndarray


@dataclass(frozen=True)
class EnergyCongruence:
    R_e: np.ndarray
    Q_e: np.ndarray
    R_root: np.ndarray
    R_inv_root: np.ndarray
    Q_root: np.ndarray
    Q_inv_root: np.ndarray
    diagnostics: dict

    def to_solver(self, alpha: np.ndarray, b: np.ndarray,
                  M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (self.R_root @ np.asarray(alpha),
                self.Q_root @ np.asarray(b),
                self.Q_root @ np.asarray(M) @ self.Q_root)

    def to_original(self, gamma: np.ndarray, beta: np.ndarray,
                    W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (self.R_inv_root @ np.asarray(gamma),
                self.Q_inv_root @ np.asarray(beta),
                self.Q_inv_root @ np.asarray(W) @ self.Q_inv_root)


def energy_congruence(R_e: np.ndarray, Q_e: np.ndarray) -> EnergyCongruence:
    """Exact invertible SPD roots, with no clipping or extra ridge."""
    factors = []
    diagnostics = {}
    for name, supplied, width in (("R", R_e, 5), ("Q", Q_e, 4)):
        matrix = np.asarray(supplied, dtype=np.float64)
        if (matrix.shape != (width, width) or not np.isfinite(matrix).all() or
                not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)):
            raise ValueError("STOP_INVALID: non-symmetric native energy Gram")
        eigen, vectors = np.linalg.eigh(matrix)
        if not np.isfinite(eigen).all() or eigen[0] <= 0:
            raise ValueError("STOP_INVALID: non-SPD native energy Gram")
        root = (vectors * np.sqrt(eigen)) @ vectors.T
        inverse = (vectors * (1. / np.sqrt(eigen))) @ vectors.T
        scale = max(1., float(np.linalg.norm(matrix, ord="fro")))
        root_error = float(np.linalg.norm(root @ root - matrix, ord="fro") / scale)
        inverse_error = float(np.linalg.norm(root @ inverse - np.eye(width),
                                             ord="fro") / width)
        if (not np.isfinite(root).all() or not np.isfinite(inverse).all() or
                max(root_error, inverse_error) > TOL):
            raise RuntimeError("STOP_INVALID: native-energy root reconstruction")
        diagnostics[name] = {"minimum_eigenvalue": float(eigen[0]),
                             "maximum_eigenvalue": float(eigen[-1]),
                             "root_reconstruction_relative_error": root_error,
                             "root_inverse_identity_error": inverse_error}
        factors.extend((root, inverse))
    return EnergyCongruence(np.asarray(R_e, dtype=np.float64).copy(),
                            np.asarray(Q_e, dtype=np.float64).copy(),
                            *factors, diagnostics)


@dataclass
class RoleFeatures:
    h0: float
    nuisance: NativeFit
    nuisance_ledger: dict
    basis_standards: tuple[BasisStandardizer, ...]
    R_e: np.ndarray
    Q_e: np.ndarray
    gram_diagnostics: tuple[dict, ...]
    congruences: tuple[EnergyCongruence, ...]
    section_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def configure_solver_journal(path: Path) -> None:
    global _SOLVE_JOURNAL, _SOLVE_INDEX, _ANALYTIC_INDEX
    if _SOLVE_JOURNAL is not None:
        raise RuntimeError("solver journal configured twice")
    with path.open("xb") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    _SOLVE_JOURNAL = path
    _SOLVE_INDEX = 0
    _ANALYTIC_INDEX = 0


def _journal_event(event: dict) -> None:
    if _SOLVE_JOURNAL is None:
        raise RuntimeError("solver journal absent")
    safe = {key: ("NaN" if math.isnan(value) else
                  "Infinity" if value > 0 else "-Infinity")
            if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in event.items()}
    data = (json.dumps({"schema": "virtualst.c17_r4_solve_event.v1", **safe},
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    with _SOLVE_JOURNAL.open("ab") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _raw_split_basis(deployment, nuisance: NativeFit, h0: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    d = deployment
    geometry = build_section_basis(d, h0)
    s = np.asarray(d.target_sd_meanfit, dtype=np.float64)
    mu = np.asarray(d.mu, dtype=np.float64)
    nu = predict_native(nuisance, d)
    if (nu.shape != mu.shape or not np.isfinite(nu).all() or
            not np.isfinite(s).all() or np.any(s <= 0)):
        raise ValueError("STOP_INVALID: split basis nuisance or inherited scale")
    raw = np.stack((
        mu / s[None, :],
        (geometry.p_sp_mu - mu) / s[None, :],
        (geometry.p_he_mu - geometry.p_sp_mu) / s[None, :],
        (nu - mu) / s[None, :],
    ), axis=2)
    return raw, nu


def _fit_basis_standardizer(x: np.ndarray, weights: np.ndarray
                            ) -> BasisStandardizer:
    matrix = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (matrix.ndim != 2 or matrix.shape[1] != 4 or
            w.shape != (len(matrix),) or not np.isfinite(matrix).all() or
            not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0):
        raise ValueError("STOP_INVALID: split basis fitting weights")
    mean = np.average(matrix, axis=0, weights=w)
    raw_sd = np.sqrt(np.maximum(np.average((matrix - mean) ** 2,
                                           axis=0, weights=w), 0.0))
    constant = raw_sd <= 1e-12
    sd = np.where(constant, 1.0, raw_sd)
    return BasisStandardizer(mean, sd, raw_sd, constant)


def _section_features(raw: np.ndarray, nu: np.ndarray,
                      standards: Sequence[BasisStandardizer]
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw.shape[1] != len(standards) or raw.shape[:2] != nu.shape:
        raise ValueError("STOP_INVALID: split section feature dimensions")
    Z = np.stack([(raw[:, g, :] - standards[g].mean) / standards[g].sd
                  for g in range(len(standards))], axis=1)
    mean = Z.mean(axis=0)
    L = np.column_stack((np.ones(len(standards)), mean))
    V = Z - mean[None, :, :]
    if not np.isfinite(Z).all():
        raise ValueError("STOP_INVALID: nonfinite split basis")
    return L, V, nu


def prepare_role(pairs: Sequence[SectionPair],
                 deployments: Sequence) -> RoleFeatures:
    patients = _check_fit_pairs(pairs)
    h0, bandwidth_ledger = fit_bandwidth([pair.deployment for pair in pairs])
    nuisance = fit_fixed_nuisance(pairs, h0)
    all_deployments = {d.section_id: d for d in deployments}
    if not {pair.deployment.section_id for pair in pairs}.issubset(all_deployments):
        raise ValueError("STOP_INVALID: training deployment absent from split role")
    raw_and_nu = {section: _raw_split_basis(d, nuisance, h0)
                  for section, d in all_deployments.items()}
    spot_weights = native_patient_spot_weights(pairs)
    standards = []
    for g in range(len(pairs[0].deployment.gene_ids)):
        x = np.concatenate([raw_and_nu[pair.deployment.section_id][0][:, g, :]
                            for pair in pairs])
        w = np.concatenate([spot_weights[pair.deployment.section_id]
                            for pair in pairs])
        standards.append(_fit_basis_standardizer(x, w))
    standards = tuple(standards)
    cached = {section: _section_features(raw, nu, standards)
              for section, (raw, nu) in raw_and_nu.items()}
    section_weight = _section_weights(pairs)
    genes = len(standards)
    R = np.zeros((genes, 5, 5), dtype=np.float64)
    Q = np.zeros((genes, 4, 4), dtype=np.float64)
    for pair in pairs:
        section = pair.deployment.section_id
        L, V, _ = cached[section]
        weight = section_weight[section]
        for g in range(genes):
            R[g] += weight * np.outer(L[g], L[g])
            Q[g] += weight * (V[:, g, :].T @ V[:, g, :]) / len(V)
    R_e = R + EPSILON * np.eye(5)
    Q_e = Q + EPSILON * np.eye(4)
    diagnostics = tuple({
        "R_min_eigenvalue": float(np.linalg.eigvalsh(R[g])[0]),
        "Q_min_eigenvalue": float(np.linalg.eigvalsh(Q[g])[0]),
        "R_e_min_eigenvalue": float(np.linalg.eigvalsh(R_e[g])[0]),
        "Q_e_min_eigenvalue": float(np.linalg.eigvalsh(Q_e[g])[0]),
        "epsilon": EPSILON,
    } for g in range(genes))
    if (not np.isfinite(R_e).all() or not np.isfinite(Q_e).all() or
            any(item["R_e_min_eigenvalue"] <= 0 or
                item["Q_e_min_eigenvalue"] <= 0 for item in diagnostics)):
        raise ValueError("STOP_INVALID: split role native energy Gram")
    congruences = tuple(energy_congruence(R_e[g], Q_e[g])
                        for g in range(genes))
    return RoleFeatures(h0, nuisance, bandwidth_ledger, standards,
                        R_e, Q_e, diagnostics, congruences, cached)


def split_basis_for_deployment(d, role: RoleFeatures
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if d.section_id not in role.section_cache:
        role.section_cache[d.section_id] = _section_features(
            *_raw_split_basis(d, role.nuisance, role.h0), role.basis_standards)
    return role.section_cache[d.section_id]


def split_coefficients(q: Question, nu: np.ndarray, L: np.ndarray,
                       V: np.ndarray, s: float
                       ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    native = np.asarray(nu, dtype=np.float64)
    level = np.asarray(L, dtype=np.float64)
    shape = np.asarray(V, dtype=np.float64)
    if (level.shape != (5,) or shape.shape != (len(native), 4) or
            not math.isfinite(s) or s <= 0):
        raise ValueError("split native support or inherited scale mismatch")
    if q.family != "H":
        a = np.asarray(q.linear_weights, dtype=np.float64)
        return (float(a @ native), s * float(a.sum()) * level,
                s * (a @ shape), np.zeros((4, 4)), 0.0)
    w = np.asarray(q.h_weights, dtype=np.float64)
    w_nu = float(w @ native)
    w_v = w @ shape
    base = float(w @ (native * native) - w_nu * w_nu)
    xb = 2 * s * (shape.T @ (w * native) - w_v * w_nu)
    xm = s * s * (shape.T @ (w[:, None] * shape) - np.outer(w_v, w_v))
    xt = s * s * (float(w.sum()) - float(w @ w))
    return base, np.zeros(5), xb, xm, xt


def split_readout(q: Question, nu: np.ndarray, L: np.ndarray, V: np.ndarray,
                  s: float, alpha: np.ndarray, b: np.ndarray, M: np.ndarray,
                  tau: float) -> tuple[float, dict]:
    base, xa, xb, xm, xt = split_coefficients(q, nu, L, V, s)
    pred = float(base + xa @ alpha + xb @ b + np.sum(xm * M) + xt * tau)
    if q.family != "H":
        return pred, {}
    mean = np.asarray(nu) + s * (float(L @ alpha) + np.asarray(V) @ b)
    w = np.asarray(q.h_weights)
    h_mean = float(w @ (mean * mean) - float(w @ mean) ** 2)
    structured = pred - h_mean - xt * tau
    return pred, {"h_mean": h_mean, "structured": structured,
                  "nugget": xt * tau}


def split_direct_features(q: Question, nu: np.ndarray, L: np.ndarray,
                          V: np.ndarray, s: float) -> np.ndarray:
    base, xa, xb, xm, xt = split_coefficients(q, nu, L, V, s)
    scale = s * s if q.family == "H" else question_scale(q, s)
    if q.family == "H":
        upper = [((1.0 if j == k else 2.0) * xm[j, k] / scale)
                 for j in range(4) for k in range(j, 4)]
        out = np.asarray([1., base / scale, *(xb / scale), *upper,
                          xt / scale], dtype=np.float64)
        if len(out) != 17:
            raise ValueError("H split direct feature width")
        return out
    out = np.asarray([1., base / scale, *(xa / scale),
                      *(xb / scale)], dtype=np.float64)
    if len(out) != 11:
        raise ValueError("linear split direct feature width")
    return out


def _objective_mapping(raw, inverted, problem: cp.Problem, P, c: np.ndarray,
                       offset: float, canonical: dict, context: Mapping) -> dict:
    x = np.asarray(raw.x, dtype=np.float64).reshape(-1)
    if x.size != c.size or not np.isfinite(x).all():
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: raw x dimension/finite")
    no_offset = float(.5 * x @ P @ x + c @ x)
    mapped = no_offset + offset
    scale = 1 if context["phase"] == "fixture" else 8
    evidence = {"canonical": canonical, "canonical_x": x.tolist(),
                "raw_primal": float(raw.obj_val),
                "raw_dual": float(raw.obj_val_dual),
                "canonical_without_offset": no_offset,
                "canonical_plus_offset": mapped,
                "chain_inverted_objective": float(inverted.opt_val),
                "reconstructed_expression_objective": float(problem.objective.value),
                "original_unit_scale": scale,
                "mapped_original_unit_objective": mapped / scale}
    return evidence


def _canonical_objective_data_r2(data: Mapping, inverse_data: Sequence, *,
                                 context: Mapping, problem: cp.Problem):
    """Audit Clarabel's unchanged canonical objective, including a lawful LP."""
    c = np.asarray(data[cps.C], dtype=np.float64).reshape(-1)
    offset = float(inverse_data[-1][cps.OFFSET])
    program = data.get(cps.PARAM_PROB)
    if program is None or int(program.x.size) != c.size:
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: canonical variable dimension")
    P = data.get(cps.P)
    if P is None:
        if not (context.get("phase") == "science" and
                context.get("arm") == "SPLIT_FIELD_BLEND_NUGGET" and
                context.get("stage") == "nugget" and
                problem.objective.expr.is_affine()):
            raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: absent quadratic P outside affine blend nugget")
        P = sparse.csc_matrix((c.size, c.size), dtype=np.float64)
        interpretation = "implicit_zero_for_affine_blend_nugget"
    else:
        interpretation = "supplied_quadratic"
    if not sparse.issparse(P):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: canonical P not sparse")
    coo = P.tocoo(copy=True)
    coo.sum_duplicates()
    if (P.shape != (c.size, c.size) or not np.isfinite(coo.data).all() or
            not np.isfinite(c).all() or not math.isfinite(offset)):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: canonical P/c/OFFSET")
    record = {"P_shape": list(P.shape), "P_row": coo.row.tolist(),
              "P_col": coo.col.tolist(), "P_data": coo.data.tolist(),
              "c": c.tolist(), "OFFSET": offset,
              "P_interpretation": interpretation}
    return record, P, c, offset


def solve_certified(problem: cp.Problem, solver_options: Mapping,
                    context: Mapping) -> dict:
    """One journaled call with raw-to-original objective evidence."""
    global _SOLVE_INDEX
    keys = ("phase", "role", "arm", "lambda", "gene_index", "gene_id", "stage")
    if _SOLVE_JOURNAL is None or set(context) != set(keys):
        raise RuntimeError("missing exact C17 solver journal context")
    options = dict(solver_options)
    try:
        data, chain, inverse_data = problem.get_problem_data(
            cp.CLARABEL, solver_opts=options.copy())
        canonical, P, c, offset = _canonical_objective_data_r2(
            data, inverse_data, context=context, problem=problem)
    except Exception as exc:
        _journal_event({"event": "preparation_failed",
                        "next_backend_index": _SOLVE_INDEX + 1,
                        **{key: context[key] for key in keys},
                        "error_type": type(exc).__name__, "error": str(exc)})
        reason = (str(exc) if "STOP_INVALID_OBJECTIVE_MAPPING" in str(exc) else
                  "UNCERTAIN_COMPUTATION: canonical preparation failed")
        raise CertifiedSolveError(
            reason,
            {"next_backend_index": _SOLVE_INDEX + 1,
             "context": dict(context), "preparation_error_type": type(exc).__name__,
             "preparation_error": str(exc), "backend_called": False}) from exc
    _SOLVE_INDEX += 1
    index = _SOLVE_INDEX
    _journal_event({"event": "before", "index": index,
                    **{key: context[key] for key in keys}})
    try:
        raw = chain.solve_via_data(problem, data, warm_start=False, verbose=False,
                                   solver_opts=options.copy())
    except Exception as exc:
        _journal_event({"event": "rejected", "index": index,
                        "error_type": type(exc).__name__, "error": str(exc)})
        raise CertifiedSolveError("UNCERTAIN_COMPUTATION: backend call failed",
                                  {"journal_index": index, "context": dict(context),
                                   "canonical": canonical,
                                   "backend_error_type": type(exc).__name__,
                                   "backend_error": str(exc)}) from exc
    snapshot = _raw_certificate(raw, problem)
    try:
        inverted = chain.invert(raw, inverse_data)
        problem.unpack(inverted)
    except Exception as exc:
        _journal_event({"event": "rejected", "index": index,
                        "backend_status": snapshot["backend_status"],
                        "error_type": type(exc).__name__, "error": str(exc)})
        raise CertifiedSolveError(
            "UNCERTAIN_COMPUTATION: cannot invert/unpack Clarabel solution",
            {"journal_index": index, "context": dict(context),
             "canonical": canonical, **snapshot, "mapping_error": str(exc)}) from exc
    snapshot = _raw_certificate(raw, problem)
    try:
        mapping = _objective_mapping(raw, inverted, problem, P, c, offset,
                                     canonical, context)
        validate_objective_mapping_values(mapping)
    except Exception as exc:
        mapping = locals().get("mapping", {"canonical": canonical})
        _journal_event({"event": "rejected", "index": index,
                        "backend_status": snapshot["backend_status"],
                        "cvxpy_status": snapshot["cvxpy_status"],
                        "mapping_error": str(exc)})
        reason = (str(exc) if "STOP_INVALID_OBJECTIVE_MAPPING" in str(exc) else
                  "UNCERTAIN_COMPUTATION: objective mapping unavailable")
        raise CertifiedSolveError(
            reason, {"journal_index": index, "context": dict(context),
                     **snapshot, "objective_mapping": mapping,
                     "mapping_error": str(exc)}) from exc
    try:
        certificate = _strict_backend(raw, problem)
    except CertifiedSolveError as exc:
        snapshot = exc.certificate
        _journal_event({"event": "rejected", "index": index,
                        **{key: snapshot.get(key) for key in
                           ("backend_status", "cvxpy_status", "r_prim", "r_dual",
                            "obj_val", "obj_val_dual")}})
        exc.certificate = {"journal_index": index, "context": dict(context),
                           **snapshot, "objective_mapping": mapping}
        raise
    _journal_event({"event": "backend_accepted", "index": index,
                    "backend_status": certificate["backend_status"],
                    "cvxpy_status": certificate["cvxpy_status"],
                    "status_label": certificate["status_label"],
                    "r_prim": certificate["r_prim"],
                    "r_dual": certificate["r_dual"],
                    "scaled_primal_dual_gap": certificate["scaled_primal_dual_gap"],
                    "obj_val": certificate["obj_val_primal"],
                    "obj_val_dual": certificate["obj_val_dual"],
                    "mapped_backend_objective": mapping["canonical_plus_offset"]})
    return {"journal_index": index, "context": dict(context), **certificate,
            "objective_mapping": mapping}


def accept_gene_validation(certificate: Mapping) -> None:
    _journal_event({"event": "accepted", "index": certificate["journal_index"],
                    "phase": certificate["context"]["phase"],
                    "arm": certificate["context"]["arm"],
                    "backend_status": certificate["backend_status"],
                    "cvxpy_status": certificate["cvxpy_status"],
                    "status_label": certificate["status_label"],
                    "r_prim": certificate["r_prim"],
                    "r_dual": certificate["r_dual"],
                    "scaled_primal_dual_gap": certificate["scaled_primal_dual_gap"],
                    "validation": "original objective/epigraph and applicable PSD/tau/equality checks passed; gene certificate persisted"})


def reject_gene_validation(certificate: Mapping, exc: Exception) -> None:
    _journal_event({"event": "rejected", "index": certificate["journal_index"],
                    "validation": "independent validation or durable gene evidence failed",
                    "error_type": type(exc).__name__, "error": str(exc)})
    reason = (str(exc) if "STOP_INVALID_OBJECTIVE_MAPPING" in str(exc) else
              "UNCERTAIN_COMPUTATION: independent gene validation")
    raise CertifiedSolveError(
        reason, {"journal_index": certificate["journal_index"],
                 "context": certificate["context"], "backend": dict(certificate),
                 "validation_error_type": type(exc).__name__,
                 "validation_error": str(exc)}) from exc


def frobenius_energy_matrix(Q_e: np.ndarray) -> np.ndarray:
    """Free-upper-vector Gram for tr(Q_e M Q_e M), including cross terms."""
    q = np.asarray(Q_e, dtype=np.float64)
    if q.shape != (4, 4) or not np.isfinite(q).all() or not np.allclose(
            q, q.T, rtol=0, atol=1e-12):
        raise ValueError("STOP_INVALID: Frobenius native-energy Gram")
    eigen, vectors = np.linalg.eigh(q)
    if eigen[0] <= 0:
        raise ValueError("STOP_INVALID: nonpositive Frobenius native-energy Gram")
    root = (vectors * np.sqrt(eigen)) @ vectors.T
    basis = []
    for row in range(4):
        for col in range(row, 4):
            E = np.zeros((4, 4), dtype=np.float64)
            E[row, col] = 1.
            E[col, row] = 1.
            basis.append((root @ E @ root).reshape(-1))
    design = np.stack(basis, axis=1)
    gram = design.T @ design
    if np.linalg.eigvalsh(gram)[0] <= 0 or not np.isfinite(gram).all():
        raise ValueError("STOP_INVALID: Frobenius vector Hessian")
    return gram


def validate_tied(alpha: np.ndarray, b: np.ndarray) -> dict:
    level = np.asarray(alpha, dtype=np.float64)
    shape = np.asarray(b, dtype=np.float64)
    if level.shape != (5,) or shape.shape != (4,) or not np.isfinite(
            level).all() or not np.isfinite(shape).all():
        raise RuntimeError("UNCERTAIN_COMPUTATION: nonfinite tied coefficients")
    delta = float(np.max(np.abs(level[1:] - shape)))
    scale = max(1.0, float(np.max(np.abs(level[1:]))),
                float(np.max(np.abs(shape))))
    if delta > TOL * scale:
        raise RuntimeError("UNCERTAIN_COMPUTATION: tied original equality")
    return {"max_alpha_shape_difference": delta, "scale": scale}


def _split_rows(pairs: Sequence[SectionPair], role: RoleFeatures) -> list[list[dict]]:
    by_gene = [[] for _ in pairs[0].deployment.gene_ids]
    section_weight = _section_weights(pairs)
    for pair in pairs:
        d = pair.deployment
        L, V, nu = split_basis_for_deployment(d, role)
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            for g in range(len(d.gene_ids)):
                s = float(d.target_sd_meanfit[g])
                scale = question_scale(q, s)
                base, xa, xb, xm, xt = split_coefficients(
                    q, nu[:, g], L[g], V[:, g, :], s)
                by_gene[g].append({
                    "family": q.family, "section": d.section_id,
                    "patient": d.patient_id, "question": q.question_id,
                    "base": base, "xa": xa / scale, "xb": xb / scale,
                    "xm": xm.reshape(-1) / scale, "xt": xt / scale,
                    "y": (float(truth[g]) - base) / scale,
                    "weight": section_weight[d.section_id] /
                    (3 * len(d.gene_ids) * FAMILY_QUESTIONS[q.family]),
                })
    return by_gene


def _joint_gene_problem(rows: list[dict], energy: EnergyCongruence,
                        lam: cp.Parameter, arm: str):
    """Same objective in exact energy coordinates; backend scale remains eight."""
    if arm not in ("C17_SPLIT_ENERGY", "TIED_LEVEL_SHAPE_TRACE",
                   "SPLIT_ENERGY_FROBENIUS"):
        raise ValueError("unknown split joint arm")
    gamma = cp.Variable(5)
    beta = cp.Variable(4)
    w, W, frobenius_weights = moment_matrix_from_upper(4)
    alpha = energy.R_inv_root @ gamma
    b = energy.Q_inv_root @ beta
    M = energy.Q_inv_root @ W @ energy.Q_inv_root
    tau = cp.Variable(nonneg=True)
    xa = np.vstack([row["xa"] for row in rows])
    xb = np.vstack([row["xb"] for row in rows])
    xm = np.vstack([row["xm"] for row in rows])
    xt = np.asarray([row["xt"] for row in rows])
    y = np.asarray([row["y"] for row in rows])
    weights = 8 * np.asarray([row["weight"] for row in rows])
    residual = xa @ alpha + xb @ b + xm @ cp.vec(M, order="C") + xt * tau - y
    loss, bounds, epigraph = _epigraph(residual, weights)
    if arm == "SPLIT_ENERGY_FROBENIUS":
        penalty = lam * (cp.sum_squares(gamma) + cp.sum_squares(beta) +
                         cp.quad_form(w, np.diag(frobenius_weights)) +
                         cp.square(tau))
    else:
        penalty = lam * (cp.sum_squares(gamma) + cp.trace(W) + tau)
    K = cp.bmat([[cp.Constant(np.ones((1, 1))),
                  cp.reshape(beta, (1, 4), order="C")],
                 [cp.reshape(beta, (4, 1), order="C"), W]])
    constraints = [*bounds, K >> 0]
    if arm == "TIED_LEVEL_SHAPE_TRACE":
        constraints.append(alpha[1:] == b)
    problem = cp.Problem(cp.Minimize(loss + penalty), constraints)
    return problem, gamma, beta, w, W, tau, [epigraph], penalty


def _joint_energy_check(arm: str, alpha: np.ndarray, b: np.ndarray,
                        M: np.ndarray, tau: float, R_e: np.ndarray,
                        Q_e: np.ndarray, gram: np.ndarray | None) -> dict:
    level = float(alpha @ R_e @ alpha)
    if arm == "SPLIT_ENERGY_FROBENIUS":
        packed = M[np.triu_indices(4)]
        by_matrix = float(np.trace(Q_e @ M @ Q_e @ M))
        by_vector = float(packed @ gram @ packed)
        if (not math.isfinite(by_matrix) or not math.isfinite(by_vector) or
                abs(by_matrix - by_vector) >
                TOL * max(1.0, abs(by_matrix), abs(by_vector))):
            raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: Frobenius energy")
        return {"level": level, "shape_mean": float(b @ Q_e @ b),
                "matrix_by_trace": by_matrix, "matrix_by_upper_vector": by_vector,
                "nugget": tau * tau}
    return {"level": level, "matrix_trace": float(np.trace(Q_e @ M)),
            "nugget": tau}


def _assert_original_objective(original_backend: float,
                               transformed_backend: float,
                               mapped_backend: float) -> float:
    values = (original_backend, transformed_backend, mapped_backend)
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: nonfinite original coordinate objective")
    delta = max(abs(original_backend - transformed_backend),
                abs(original_backend - mapped_backend))
    if delta > TOL * max(1.0, *(abs(value) for value in values)):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original coordinate objective")
    return delta


def _validate_original_epigraph(residuals: Sequence[float],
                                epigraphs: Sequence[tuple]) -> dict:
    """Check fitted epigraph variables against independently reconstructed rows."""
    residual = np.asarray(residuals, dtype=np.float64).reshape(-1)
    if len(epigraphs) != 1:
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original epigraph count")
    _, t, _ = epigraphs[0]
    bound = np.asarray(t.value, dtype=np.float64).reshape(-1)
    if (residual.shape != bound.shape or not np.isfinite(residual).all() or
            not np.isfinite(bound).all()):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original epigraph shape/finite")
    violation = max(float(np.max(np.abs(residual) - bound)),
                    float(np.max(-bound)))
    if violation > TOL:
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original epigraph feasibility")
    return {"max_original_coordinate_epigraph_violation": violation}


def validate_joint_original_coordinates(rows: list[dict],
                                        energy: EnergyCongruence, arm: str,
                                        lam: float, gamma: np.ndarray,
                                        beta: np.ndarray, W: np.ndarray,
                                        tau: float, transformed_backend: float,
                                        mapped_backend: float,
                                        epigraphs: Sequence[tuple]) -> dict:
    """Recompute the entire fitted joint objective from alpha,b,M and rows."""
    alpha, b, M = energy.to_original(gamma, beta, W)
    residuals = [float(row["xa"] @ alpha + row["xb"] @ b +
                       row["xm"] @ M.reshape(-1) + row["xt"] * tau - row["y"])
                 for row in rows]
    original_epigraph = _validate_original_epigraph(residuals, epigraphs)
    loss = float(sum(8 * row["weight"] * abs(residual)
                     for row, residual in zip(rows, residuals)))
    level = float(alpha @ energy.R_e @ alpha)
    if arm == "SPLIT_ENERGY_FROBENIUS":
        shape = float(b @ energy.Q_e @ b)
        matrix = float(np.trace(energy.Q_e @ M @ energy.Q_e @ M))
        original_energy = level + shape + matrix + tau * tau
        transformed_energy = float(gamma @ gamma + beta @ beta +
                                   np.sum(W * W) + tau * tau)
    else:
        shape = None
        matrix = float(np.trace(energy.Q_e @ M))
        original_energy = level + matrix + tau
        transformed_energy = float(gamma @ gamma + np.trace(W) + tau)
    original_penalty = float(lam * original_energy)
    transformed_penalty = float(lam * transformed_energy)
    penalty_delta = abs(original_penalty - transformed_penalty)
    if (not all(math.isfinite(value) for value in
                (original_penalty, transformed_penalty, loss)) or
            penalty_delta > TOL * max(1.0, abs(original_penalty),
                                      abs(transformed_penalty))):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: congruence penalty")
    original_backend = loss + original_penalty
    objective_delta = _assert_original_objective(
        original_backend, transformed_backend, mapped_backend)
    return {"original_backend_objective": original_backend,
            "original_unit_gene_objective": original_backend / 8,
            "original_loss_backend_units": loss,
            "original_penalty_backend_units": original_penalty,
            "transformed_penalty_backend_units": transformed_penalty,
            "penalty_difference": penalty_delta,
            "original_vs_transformed_and_mapped_objective_difference":
                objective_delta,
            "original_epigraph": original_epigraph,
            "original_energy_level": level,
            "original_energy_shape": shape,
            "original_energy_matrix": matrix,
            "original_energy_tau": tau * tau if arm ==
                "SPLIT_ENERGY_FROBENIUS" else tau}


def validate_blend_mean_original_coordinates(rows: list[dict],
                                              energy: EnergyCongruence,
                                              lam: float, gamma: np.ndarray,
                                              beta: np.ndarray,
                                              transformed_backend: float,
                                              mapped_backend: float,
                                              epigraphs: Sequence[tuple]) -> dict:
    alpha = energy.R_inv_root @ gamma
    b = energy.Q_inv_root @ beta
    selected = [row for row in rows if row["family"] in ("C", "G")]
    residuals = [float(row["xa"] @ alpha + row["xb"] @ b - row["y"])
                 for row in selected]
    original_epigraph = _validate_original_epigraph(residuals, epigraphs)
    loss = float(sum(12 * row["weight"] * abs(residual)
                     for row, residual in zip(selected, residuals)))
    original_penalty = float(lam * (alpha @ energy.R_e @ alpha +
                                    b @ energy.Q_e @ b))
    transformed_penalty = float(lam * (gamma @ gamma + beta @ beta))
    penalty_delta = abs(original_penalty - transformed_penalty)
    if (not all(math.isfinite(value) for value in
                (loss, original_penalty, transformed_penalty)) or
            penalty_delta > TOL * max(1.0, abs(original_penalty),
                                      abs(transformed_penalty))):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: blend congruence penalty")
    original_backend = loss + original_penalty
    objective_delta = _assert_original_objective(
        original_backend, transformed_backend, mapped_backend)
    return {"original_backend_objective": original_backend,
            "original_unit_gene_stage_objective": original_backend / 8,
            "original_loss_backend_units": loss,
            "original_penalty_backend_units": original_penalty,
            "transformed_penalty_backend_units": transformed_penalty,
            "penalty_difference": penalty_delta,
            "original_vs_transformed_and_mapped_objective_difference":
                objective_delta,
            "original_epigraph": original_epigraph}


def fit_joint_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                   solver_options: Mapping, *, arm: str,
                   lambdas: Sequence[float] = LAMBDAS, role_id: str,
                   progress) -> dict[float, dict]:
    by_gene = _split_rows(pairs, role)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    for g, gene_id in enumerate(gene_ids):
        parameter = cp.Parameter(nonneg=True)
        congruence = role.congruences[g]
        problem, gamma_var, beta_var, w_var, W_var, tau, epis, penalty = \
            _joint_gene_problem(by_gene[g], congruence, parameter, arm)
        for lam in lambdas:
            parameter.value = float(lam)
            cert = solve_certified(problem, solver_options, {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "joint"})
            try:
                audit = validate_original(
                    problem, epis, penalty,
                    cert["objective_mapping"]["canonical_plus_offset"])
                gamma = np.asarray(gamma_var.value, dtype=np.float64).copy()
                beta = np.asarray(beta_var.value, dtype=np.float64).copy()
                solver_matrix = np.asarray(W_var.value, dtype=np.float64).copy()
                solver_packed = np.asarray(w_var.value, dtype=np.float64).copy()
                level, shape, matrix = congruence.to_original(
                    gamma, beta, solver_matrix)
                packed = matrix[np.triu_indices(4)].copy()
                nugget = float(tau.value)
                if (gamma.shape != (5,) or beta.shape != (4,) or
                        solver_matrix.shape != (4, 4) or
                        solver_packed.shape != (10,) or
                        not np.isfinite(gamma).all() or
                        not np.isfinite(beta).all() or
                        not np.isfinite(solver_matrix).all() or
                        not np.isfinite(solver_packed).all() or
                        not np.isfinite(level).all() or
                        not np.isfinite(shape).all() or
                        not np.isfinite(matrix).all() or
                        not np.allclose(solver_matrix, solver_matrix.T,
                                        rtol=0, atol=1e-7) or
                        not np.allclose(solver_matrix[np.triu_indices(4)],
                                        solver_packed, rtol=0, atol=1e-12) or
                        not np.allclose(matrix, matrix.T, rtol=0, atol=1e-7)):
                    raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: split reconstruction")
                solver_psd = validate_psd(beta, solver_matrix, nugget)
                psd = validate_psd(shape, matrix, nugget)
                energy = _joint_energy_check(arm, level, shape, matrix,
                                             nugget, role.R_e[g], role.Q_e[g],
                                             frobenius_energy_matrix(role.Q_e[g])
                                             if arm == "SPLIT_ENERGY_FROBENIUS"
                                             else None)
                equality = validate_tied(level, shape) if arm == \
                    "TIED_LEVEL_SHAPE_TRACE" else None
                original_check = validate_joint_original_coordinates(
                    by_gene[g], congruence, arm, float(lam), gamma, beta,
                    solver_matrix, nugget, audit["original_objective"],
                    cert["objective_mapping"]["canonical_plus_offset"], epis)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            full = {"arm": arm, "lambda": float(lam), "gene_index": g,
                    "gene_id": gene_id, "stage": "joint", "alpha": level,
                    "b": shape, "M": matrix, "upper_triangle": packed,
                    "tau": nugget, "backend": cert,
                    "scaled_backend_original_check": audit,
                    "original_coordinate_check": original_check,
                    "original_gene_objective":
                        original_check["original_unit_gene_objective"],
                    "objective_backend_scale": 8, "psd_check": psd,
                    "transformed_psd_check": solver_psd,
                    "solver_coordinates": {"gamma": gamma, "beta": beta,
                                           "W": solver_matrix,
                                           "upper_triangle": solver_packed},
                    "energy_check": energy, "tied_equality_check": equality}
            try:
                reference = progress(full)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            accept_gene_validation(cert)
            collected[float(lam)][g] = {
                "gene_index": g, "gene_id": gene_id, "alpha": level,
                "b": shape, "M": matrix, "tau": nugget,
                "progress_ref": reference,
                "original_gene_objective":
                    original_check["original_unit_gene_objective"],
                "scaled_backend_objective":
                    cert["objective_mapping"]["canonical_plus_offset"]}
    solved = {}
    for lam in lambdas:
        ordered = reassemble_gene_order(collected[float(lam)], gene_ids)
        objective_check = aggregate_original_objective(ordered, 8)
        solved[float(lam)] = {
            "arm": arm, "lambda": float(lam),
            "alpha": np.stack([item["alpha"] for item in ordered]),
            "b": np.stack([item["b"] for item in ordered]),
            "M": np.stack([item["M"] for item in ordered]),
            "tau": np.asarray([item["tau"] for item in ordered]),
            "gene_artifacts": [item["progress_ref"] for item in ordered],
            "reassembled_original_objective_check": objective_check,
            "objective_backend_scale_per_gene": 8}
    return solved


def _direct_rows(pairs: Sequence[SectionPair], role: RoleFeatures) -> dict:
    by_family = {family: [[] for _ in pairs[0].deployment.gene_ids]
                 for family in FAMILIES}
    section_weight = _section_weights(pairs)
    for pair in pairs:
        d = pair.deployment
        L, V, nu = split_basis_for_deployment(d, role)
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            native_truth = question_truth(q, nu)
            for g in range(len(d.gene_ids)):
                s = float(d.target_sd_meanfit[g])
                scale = question_scale(q, s)
                by_family[q.family][g].append({
                    "x": split_direct_features(q, nu[:, g], L[g], V[:, g, :], s),
                    "y": (float(truth[g]) - float(native_truth[g])) / scale,
                    "weight": section_weight[d.section_id] /
                              FAMILY_QUESTIONS[q.family],
                })
    return by_family


def fit_direct_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                    solver_options: Mapping,
                    lambdas: Sequence[float] = LAMBDAS, *, role_id: str,
                    progress) -> dict[float, dict]:
    rows = _direct_rows(pairs, role)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    arm = "DIRECT_SPLIT_MAE"
    for g, gene_id in enumerate(gene_ids):
        standards, betas, epigraphs, constraints, losses, regularizers = \
            {}, {}, [], [], [], []
        for family in FAMILIES:
            items = rows[family][g]
            raw = np.vstack([item["x"] for item in items])
            w = np.asarray([item["weight"] for item in items])
            y = np.asarray([item["y"] for item in items])
            standard = fit_direct_standardizer(raw, w)
            standards[family] = standard
            x = apply_direct_standardizer(raw, standard)
            beta = cp.Variable(x.shape[1])
            betas[family] = beta
            loss, bound, epigraph = _epigraph(x @ beta - y, w / 3)
            losses.append(loss)
            constraints.extend(bound)
            epigraphs.append(epigraph)
            regularizers.append(cp.sum_squares(beta))
        parameter = cp.Parameter(nonneg=True)
        penalty = (parameter / 3) * sum(regularizers)
        problem = cp.Problem(cp.Minimize(sum(losses) + penalty), constraints)
        for lam in lambdas:
            parameter.value = float(lam)
            cert = solve_certified(problem, solver_options, {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "direct"})
            try:
                audit = validate_original(
                    problem, epigraphs, penalty,
                    cert["objective_mapping"]["canonical_plus_offset"])
                coefficients = {family: np.asarray(betas[family].value,
                                                    dtype=np.float64).copy()
                                for family in FAMILIES}
                if not all(np.isfinite(beta).all() for beta in coefficients.values()):
                    raise RuntimeError("UNCERTAIN_COMPUTATION: direct coefficients")
                original_direct_loss = 0.
                direct_epigraphs = {}
                for family, epi in zip(FAMILIES, epigraphs):
                    items = rows[family][g]
                    raw = np.vstack([item["x"] for item in items])
                    x = apply_direct_standardizer(raw, standards[family])
                    y = np.asarray([item["y"] for item in items])
                    residual = x @ coefficients[family] - y
                    direct_epigraphs[family] = _validate_original_epigraph(
                        residual, [epi])
                    original_direct_loss += float(sum(
                        item["weight"] * abs(float(value)) / 3
                        for item, value in zip(items, residual)))
                original_direct_penalty = float(lam) * sum(
                    float(beta @ beta) for beta in coefficients.values()) / 3
                original_direct_backend = (original_direct_loss +
                                           original_direct_penalty)
                original_direct_delta = _assert_original_objective(
                    original_direct_backend, audit["original_objective"],
                    cert["objective_mapping"]["canonical_plus_offset"])
                original_direct_check = {
                    "original_backend_objective": original_direct_backend,
                    "original_unit_gene_objective": original_direct_backend / 8,
                    "original_loss_backend_units": original_direct_loss,
                    "original_penalty_backend_units": original_direct_penalty,
                    "original_vs_transformed_and_mapped_objective_difference":
                        original_direct_delta,
                    "original_epigraph_by_family": direct_epigraphs}
            except Exception as exc:
                reject_gene_validation(cert, exc)
            full = {"arm": arm, "lambda": float(lam), "gene_index": g,
                    "gene_id": gene_id, "stage": "direct",
                    "coefficients": coefficients,
                    "standardizers": {family: {
                        "mean": standards[family].mean,
                        "sd": standards[family].sd,
                        "raw_sd": standards[family].raw_sd,
                        "constant_at_fit": standards[family].constant_at_fit}
                        for family in FAMILIES},
                    "backend": cert, "scaled_backend_original_check": audit,
                    "original_coordinate_check": original_direct_check,
                    "original_gene_objective":
                        original_direct_check["original_unit_gene_objective"],
                    "objective_backend_scale": 8}
            try:
                reference = progress(full)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            accept_gene_validation(cert)
            collected[float(lam)][g] = {
                "gene_index": g, "gene_id": gene_id,
                "coefficients": coefficients, "standardizers": standards,
                "progress_ref": reference,
                "original_gene_objective":
                    original_direct_check["original_unit_gene_objective"],
                "scaled_backend_objective":
                    cert["objective_mapping"]["canonical_plus_offset"]}
    solved = {}
    for lam in lambdas:
        ordered = reassemble_gene_order(collected[float(lam)], gene_ids)
        objective_check = aggregate_original_objective(ordered, 8)
        solved[float(lam)] = {
            "arm": arm, "lambda": float(lam),
            "coefficients": {family: np.stack([
                item["coefficients"][family] for item in ordered])
                for family in FAMILIES},
            "standardizers": {family: tuple(
                item["standardizers"][family] for item in ordered)
                for family in FAMILIES},
            "gene_artifacts": [item["progress_ref"] for item in ordered],
            "reassembled_original_objective_check": objective_check,
            "objective_backend_scale_per_gene": 8}
    return solved


def _blend_mean_gene_problem(rows: list[dict], energy: EnergyCongruence,
                             lam: cp.Parameter):
    chosen = [row for row in rows if row["family"] in ("C", "G")]
    gamma = cp.Variable(5)
    beta = cp.Variable(4)
    alpha = energy.R_inv_root @ gamma
    b = energy.Q_inv_root @ beta
    xa = np.vstack([row["xa"] for row in chosen])
    xb = np.vstack([row["xb"] for row in chosen])
    y = np.asarray([row["y"] for row in chosen])
    # Original stage averages genes and the two fitted families; backend is 8x.
    weights = 12 * np.asarray([row["weight"] for row in chosen])
    loss, bounds, epigraph = _epigraph(xa @ alpha + xb @ b - y, weights)
    penalty = lam * (cp.sum_squares(gamma) + cp.sum_squares(beta))
    return (cp.Problem(cp.Minimize(loss + penalty), bounds), gamma, beta,
            [epigraph], penalty)


def _blend_nugget_gene_problem(rows: list[dict], lam: cp.Parameter):
    chosen = [row for row in rows if row["family"] == "H"]
    tau = cp.Variable(nonneg=True)
    target = cp.Parameter(len(chosen))
    xt = np.asarray([row["xt"] for row in chosen])
    weights = 24 * np.asarray([row["weight"] for row in chosen])
    loss, bounds, epigraph = _epigraph(xt * tau - target, weights)
    penalty = lam * tau
    return (cp.Problem(cp.Minimize(loss + penalty), bounds), tau, target,
            [epigraph], penalty)


def _scalar_inputs(weights, h, y, lam):
    try:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        heights = np.asarray(h, dtype=np.float64).reshape(-1)
        target = np.asarray(y, dtype=np.float64).reshape(-1)
        strength = float(lam)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnalyticSolveError(
            "STOP_INVALID: scalar nugget input conversion",
            {"input_error": str(exc), "backend_called": False}) from exc
    snapshot = {"weights": [float(v) if math.isfinite(v) else str(v) for v in w],
                "h": [float(v) if math.isfinite(v) else str(v) for v in heights],
                "y": [float(v) if math.isfinite(v) else str(v) for v in target],
                "lambda": strength if math.isfinite(strength) else str(strength),
                "backend_called": False}
    if (not len(w) or w.shape != heights.shape or w.shape != target.shape or
            not np.isfinite(w).all() or not np.isfinite(heights).all() or
            not np.isfinite(target).all() or not math.isfinite(strength) or
            np.any(w < 0) or np.any(heights < 0) or strength <= 0):
        raise AnalyticSolveError("STOP_INVALID: scalar nugget input domain", snapshot)
    return w, heights, target, strength, snapshot


def validate_scalar_certificate(weights, h, y, lam,
                                certificate: Mapping) -> dict:
    """Check the original scalar LP primal/dual, including every h=0 row."""
    w, heights, target, strength, snapshot = _scalar_inputs(weights, h, y, lam)
    evidence = dict(certificate)
    try:
        tau = float(evidence["tau"])
        u = np.asarray(evidence["u"], dtype=np.float64).reshape(-1)
        t = np.asarray(evidence["t"], dtype=np.float64).reshape(-1)
        if (u.shape != w.shape or t.shape != w.shape or
                not math.isfinite(tau) or not np.isfinite(u).all() or
                not np.isfinite(t).all()):
            raise ValueError("scalar certificate dimension or finite value")
        residual = heights * tau - target
        primal = math.fsum(float(a * abs(r))
                           for a, r in zip(w, residual)) + strength * tau
        dual = -math.fsum(float(v * z) for v, z in zip(u, target))
        slope = strength + math.fsum(float(a * b)
                                    for a, b in zip(heights, u))
        bound_violation = max(0., float(np.max(np.abs(u) - w)))
        epigraph_violation = max(0., float(np.max(np.abs(residual) - t)),
                                  float(np.max(-t)))
        epigraph_slack = float(np.max(np.abs(t - np.abs(residual))))
        complementarity = abs(tau * slope)
        gap = abs(primal - dual)
        objective_scale = max(1., abs(primal), abs(dual))
        dual_scale = max(1., abs(strength),
                         math.fsum(float(a * b) for a, b in zip(w, heights)))
        epigraph_scale = max(1., float(np.max(np.abs(residual))),
                              float(np.max(np.abs(t))))
        diagnostics = {
            "residual": residual.tolist(), "primal_objective": primal,
            "dual_objective": dual, "dual_slope": slope,
            "max_dual_bound_violation": bound_violation,
            "max_epigraph_violation": epigraph_violation,
            "max_epigraph_slack": epigraph_slack,
            "complementarity": complementarity,
            "absolute_primal_dual_gap": gap,
            "relative_primal_dual_gap": gap / objective_scale,
            "original_unit_stage_objective": primal / 8,
            "objective_scale": objective_scale, "dual_scale": dual_scale,
            "epigraph_scale": epigraph_scale}
        evidence.update(diagnostics)
        if (not all(math.isfinite(float(value)) for key, value in diagnostics.items()
                    if key != "residual") or
                tau < 0 or
                bound_violation > TOL * max(1., float(np.max(w))) or
                slope < -TOL * dual_scale or
                complementarity > TOL * objective_scale or
                gap > TOL * objective_scale or
                epigraph_violation > TOL * epigraph_scale or
                epigraph_slack > TOL * epigraph_scale):
            raise ValueError("scalar primal/dual/epigraph numerical gate")
        for key in ("primal_objective", "dual_objective"):
            if key in certificate and abs(float(certificate[key]) - diagnostics[key]) > \
                    TOL * objective_scale:
                raise ValueError("scalar recorded objective differs from recomputation")
        return diagnostics
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        evidence.update(snapshot)
        evidence["validation_error"] = str(exc)
        raise AnalyticSolveError(
            "UNCERTAIN_COMPUTATION: scalar primal/dual/epigraph certificate",
            evidence) from exc


def scalar_nugget_solution(weights, h, y, lam) -> dict:
    """Exact weighted-median argmin with the prospective lower-endpoint tie rule."""
    w, heights, target, strength, snapshot = _scalar_inputs(weights, h, y, lam)
    breakpoints = [(0., -1, strength)]
    for index, (weight, height, value) in enumerate(zip(w, heights, target)):
        if height > 0:
            point = float(value / height)
            mass = float(weight * height)
            if not math.isfinite(point) or not math.isfinite(mass):
                raise AnalyticSolveError(
                    "STOP_INVALID: scalar breakpoint finite value", snapshot)
            breakpoints.append((point, index, mass))
    breakpoints.sort(key=lambda item: (item[0], item[1]))
    total = math.fsum(point[2] for point in breakpoints)
    half = total / 2
    if not math.isfinite(total) or total <= 0:
        raise AnalyticSolveError("STOP_INVALID: scalar weighted mass", snapshot)
    selected = None
    for position in range(len(breakpoints)):
        cumulative = math.fsum(item[2] for item in breakpoints[:position + 1])
        if cumulative >= half:
            selected = (position, breakpoints[position][0], cumulative)
            break
    if selected is None:
        raise AnalyticSolveError("UNCERTAIN_COMPUTATION: no scalar weighted median",
                                 snapshot)
    tau = max(0., selected[1])
    residual = heights * tau - target
    t = np.abs(residual)
    u = np.zeros_like(w)
    tied = []
    for index, (weight, height, value) in enumerate(zip(w, heights, target)):
        if height == 0:
            u[index] = weight if -value > 0 else -weight if -value < 0 else 0.
        else:
            point = float(value / height)
            if point < tau:
                u[index] = weight
            elif point > tau:
                u[index] = -weight
            elif tau == 0:
                u[index] = weight  # deterministic right subgradient at boundary
            else:
                tied.append(index)
    active_factor = None
    if tau > 0:
        active_mass = math.fsum(float(w[index] * heights[index])
                                for index in tied)
        if active_mass <= 0:
            raise AnalyticSolveError(
                "UNCERTAIN_COMPUTATION: positive median without active mass",
                snapshot)
        nonactive_slope = strength + math.fsum(
            float(height * value) for height, value in zip(heights, u))
        active_factor = -nonactive_slope / active_mass
        for index in tied:
            u[index] = active_factor * w[index]
    primal = math.fsum(float(a * abs(r)) for a, r in zip(w, residual)) + strength * tau
    dual = -math.fsum(float(a * b) for a, b in zip(u, target))
    certificate = {
        "method": "lower_weighted_median",
        "tie_rule": "smallest_nonnegative_minimizer",
        "status_label": "closed_form",
        "backend_called": False,
        "tau": float(tau), "u": u.tolist(), "t": t.tolist(),
        "residual": residual.tolist(),
        "primal_objective": primal, "dual_objective": dual,
        "lower_weighted_median": selected[1],
        "selected_breakpoint_position": selected[0],
        "selected_cumulative_mass": selected[2],
        "weighted_mass_total": total, "weighted_mass_half": half,
        "active_subgradient_factor": active_factor,
        "breakpoints": [{"value": point, "row_index": index, "mass": mass}
                        for point, index, mass in breakpoints],
        "h_zero_rows": int(np.count_nonzero(heights == 0)),
        "zero_weight_rows": int(np.count_nonzero(w == 0)),
        "weights": w.tolist(), "h": heights.tolist(), "y": target.tolist(),
        "lambda": strength}
    certificate.update(validate_scalar_certificate(w, heights, target,
                                                   strength, certificate))
    return certificate


def solve_nugget_scalar(problem: cp.Problem, tau_var: cp.Variable,
                        target: cp.Parameter, epigraphs: Sequence[tuple],
                        h_rows: list[dict], alpha: np.ndarray, b: np.ndarray,
                        lam: float, context: Mapping,
                        solver_options: Mapping) -> dict:
    """One journaled analytic stage; canonicalize the actual LP without solving."""
    global _ANALYTIC_INDEX
    keys = ("phase", "role", "arm", "lambda", "gene_index", "gene_id", "stage")
    if (_SOLVE_JOURNAL is None or set(context) != set(keys) or
            context["phase"] != "science" or
            context["arm"] != "SPLIT_FIELD_BLEND_NUGGET" or
            context["stage"] != "nugget"):
        raise RuntimeError("STOP_INVALID: analytic nugget context")
    _ANALYTIC_INDEX += 1
    index = _ANALYTIC_INDEX
    _journal_event({"event": "analytic_before", "analytic_index": index,
                    **{key: context[key] for key in keys}})
    evidence = {"analytic_index": index, "context": dict(context),
                "backend_called": False}
    try:
        fixed = np.outer(b, b)
        y = np.asarray([row["y"] - row["xa"] @ alpha - row["xb"] @ b -
                        row["xm"] @ fixed.reshape(-1) for row in h_rows],
                       dtype=np.float64)
        h = np.asarray([row["xt"] for row in h_rows], dtype=np.float64)
        weights = np.asarray([24 * row["weight"] for row in h_rows],
                             dtype=np.float64)
        certificate = scalar_nugget_solution(weights, h, y, lam)
        evidence["scalar"] = certificate
        target.value = y
        tau_var.value = certificate["tau"]
        if len(epigraphs) != 1:
            raise ValueError("scalar production epigraph count")
        epigraphs[0][1].value = np.asarray(certificate["t"], dtype=np.float64)
        data, _, inverse_data = problem.get_problem_data(
            cp.CLARABEL, solver_opts=dict(solver_options))
        canonical, P, c, offset = _canonical_objective_data_r2(
            data, inverse_data, context=context, problem=problem)
        if canonical["P_interpretation"] != "implicit_zero_for_affine_blend_nugget":
            raise ValueError("scalar canonical P must be implicit zero")
        program = data[cps.PARAM_PROB]
        by_id = {tau_var.id: np.asarray([certificate["tau"]]),
                 epigraphs[0][1].id: np.asarray(certificate["t"])}
        if set(program.var_id_to_col) != set(by_id):
            raise ValueError("scalar canonical variable identity")
        x = np.zeros(program.x.size, dtype=np.float64)
        for variable in program.variables:
            start = program.var_id_to_col[variable.id]
            x[start:start + variable.size] = by_id[variable.id].reshape(
                -1, order="F")
        canonical_value = float(.5 * x @ P @ x + c @ x + offset)
        expression_value = float(problem.objective.value)
        evidence["canonical"] = {"data": canonical, "x": x.tolist(),
                                 "canonical_plus_offset": canonical_value,
                                 "expression_objective": expression_value,
                                 "scalar_original_objective":
                                     certificate["primal_objective"]}
        original_residual = np.asarray([
            row["xa"] @ alpha + row["xb"] @ b +
            row["xm"] @ fixed.reshape(-1) + row["xt"] * certificate["tau"] -
            row["y"] for row in h_rows], dtype=np.float64)
        original_loss = math.fsum(
            float(24 * row["weight"] * abs(residual))
            for row, residual in zip(h_rows, original_residual))
        original_penalty = float(lam) * certificate["tau"]
        original_backend = original_loss + original_penalty
        evidence["original_residual"] = original_residual.tolist()
        evidence["original_coordinate_check"] = {
            "original_backend_objective": original_backend,
            "original_unit_gene_stage_objective": original_backend / 8,
            "original_loss_backend_units": original_loss,
            "original_penalty_backend_units": original_penalty,
            "scalar_primal_objective": certificate["primal_objective"],
            "canonical_plus_offset": canonical_value,
            "expression_objective": expression_value}
        bound = np.asarray(epigraphs[0][1].value, dtype=np.float64).reshape(-1)
        if bound.shape == original_residual.shape and np.isfinite(bound).all():
            evidence["original_coordinate_check"]["max_original_epigraph_violation_before_gate"] = max(
                float(np.max(np.abs(original_residual) - bound)),
                float(np.max(-bound)))
        difference = max(
            _assert_original_objective(original_backend,
                                       certificate["primal_objective"],
                                       canonical_value),
            _assert_original_objective(original_backend, expression_value,
                                       canonical_value))
        original_epigraph = _validate_original_epigraph(
            original_residual, epigraphs)
        evidence["canonical"]["original_objective_difference"] = difference
        evidence["original_coordinate_check"].update({
            "original_epigraph": original_epigraph,
            "max_original_vs_scalar_canonical_objective_difference": difference})
    except Exception as exc:
        if isinstance(exc, AnalyticSolveError):
            evidence["scalar_failure"] = exc.certificate
        evidence["error_type"] = type(exc).__name__
        evidence["error"] = str(exc)
        _journal_event({"event": "analytic_rejected", "analytic_index": index,
                        **{key: context[key] for key in keys},
                        "error_type": type(exc).__name__, "error": str(exc)})
        raise AnalyticSolveError("UNCERTAIN_COMPUTATION: analytic nugget stage",
                                 evidence) from exc
    _journal_event({"event": "analytic_certified", "analytic_index": index,
                    **{key: context[key] for key in keys},
                    "status_label": "closed_form",
                    "primal_objective": certificate["primal_objective"],
                    "dual_objective": certificate["dual_objective"],
                    "dual_slope": certificate["dual_slope"],
                    "max_dual_bound_violation":
                        certificate["max_dual_bound_violation"],
                    "max_epigraph_violation":
                        certificate["max_epigraph_violation"],
                    "complementarity": certificate["complementarity"],
                    "absolute_primal_dual_gap":
                        certificate["absolute_primal_dual_gap"]})
    return {"tau": certificate["tau"], "certificate": evidence,
            "original_coordinate_check": evidence["original_coordinate_check"]}


def accept_analytic_stage(evidence: Mapping) -> None:
    context = evidence["context"]
    _journal_event({"event": "analytic_accepted",
                    "analytic_index": evidence["analytic_index"],
                    **context, "status_label": "closed_form", "validation":
                    "scalar primal/dual/epigraph, original PSD and durable gene evidence passed"})


def reject_analytic_stage(evidence: Mapping, exc: Exception) -> None:
    context = evidence["context"]
    _journal_event({"event": "analytic_rejected",
                    "analytic_index": evidence["analytic_index"],
                    **context, "error_type": type(exc).__name__,
                    "error": str(exc)})
    failed = {**dict(evidence), "validation_error_type": type(exc).__name__,
              "validation_error": str(exc)}
    raise AnalyticSolveError("UNCERTAIN_COMPUTATION: analytic nugget validation",
                             failed) from exc


def fit_blend_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                   solver_options: Mapping,
                   lambdas: Sequence[float] = LAMBDAS, *, role_id: str,
                   progress) -> dict[float, dict]:
    by_gene = _split_rows(pairs, role)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    arm = "SPLIT_FIELD_BLEND_NUGGET"
    for g, gene_id in enumerate(gene_ids):
        parameter = cp.Parameter(nonneg=True)
        congruence = role.congruences[g]
        mean_problem, gamma_var, beta_var, mean_epi, mean_penalty = \
            _blend_mean_gene_problem(by_gene[g], congruence, parameter)
        h_problem, tau_var, target, h_epi, _h_penalty = \
            _blend_nugget_gene_problem(by_gene[g], parameter)
        h_rows = [row for row in by_gene[g] if row["family"] == "H"]
        for lam in lambdas:
            parameter.value = float(lam)
            mean_cert = solve_certified(mean_problem, solver_options, {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "mean"})
            try:
                mean_audit = validate_original(
                    mean_problem, mean_epi, mean_penalty,
                    mean_cert["objective_mapping"]["canonical_plus_offset"])
                gamma = np.asarray(gamma_var.value, dtype=np.float64).copy()
                beta = np.asarray(beta_var.value, dtype=np.float64).copy()
                level = congruence.R_inv_root @ gamma
                shape = congruence.Q_inv_root @ beta
                if (gamma.shape != (5,) or beta.shape != (4,) or
                        not np.isfinite(gamma).all() or
                        not np.isfinite(beta).all() or
                        not np.isfinite(level).all() or
                        not np.isfinite(shape).all()):
                    raise RuntimeError("UNCERTAIN_COMPUTATION: blend mean coefficients")
                mean_original_check = validate_blend_mean_original_coordinates(
                    by_gene[g], congruence, float(lam), gamma, beta,
                    mean_audit["original_objective"],
                    mean_cert["objective_mapping"]["canonical_plus_offset"],
                    mean_epi)
            except Exception as exc:
                reject_gene_validation(mean_cert, exc)
            mean_record = {"arm": arm, "lambda": float(lam), "gene_index": g,
                           "gene_id": gene_id, "stage": "mean", "alpha": level,
                           "b": shape, "backend": mean_cert,
                           "scaled_backend_original_check": mean_audit,
                           "original_coordinate_check": mean_original_check,
                           "solver_coordinates": {"gamma": gamma,
                                                  "beta": beta},
                           "original_gene_objective":
                               mean_original_check["original_unit_gene_stage_objective"],
                           "objective_backend_scale": 8}
            try:
                mean_ref = progress(mean_record)
            except Exception as exc:
                reject_gene_validation(mean_cert, exc)
            accept_gene_validation(mean_cert)
            fixed = np.outer(shape, shape)
            analytic = solve_nugget_scalar(
                h_problem, tau_var, target, h_epi, h_rows, level, shape,
                float(lam), {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "nugget"}, solver_options)
            h_cert = analytic["certificate"]
            try:
                nugget = float(analytic["tau"])
                h_original_check = analytic["original_coordinate_check"]
                original_K = np.block([[np.ones((1, 1)), shape[None, :]],
                                       [shape[:, None], fixed]])
                transformed_fixed = np.outer(beta, beta)
                transformed_K = np.block([[np.ones((1, 1)), beta[None, :]],
                                          [beta[:, None], transformed_fixed]])
                h_cert["psd_precheck"] = {
                    "original_minimum_K_eigenvalue":
                        float(np.linalg.eigvalsh(original_K)[0]),
                    "original_K_spectral_scale":
                        float(np.linalg.norm(original_K, 2)),
                    "transformed_minimum_K_eigenvalue":
                        float(np.linalg.eigvalsh(transformed_K)[0]),
                    "transformed_K_spectral_scale":
                        float(np.linalg.norm(transformed_K, 2))}
                psd = validate_psd(shape, fixed, nugget)
                solver_psd = validate_psd(beta, transformed_fixed, nugget)
            except Exception as exc:
                reject_analytic_stage(h_cert, exc)
            h_record = {"arm": arm, "lambda": float(lam), "gene_index": g,
                        "gene_id": gene_id, "stage": "nugget", "alpha": level,
                        "b": shape, "M": fixed, "tau": nugget,
                        "closed_form_certificate": h_cert,
                        "closed_form_status": "closed_form",
                        "backend_called": False,
                        "original_coordinate_check": h_original_check,
                        "original_gene_objective":
                            h_original_check["original_unit_gene_stage_objective"],
                        "objective_backend_scale": 8, "psd_check": psd,
                        "transformed_psd_check": solver_psd,
                        "mean_artifact": mean_ref}
            try:
                h_ref = progress(h_record)
            except Exception as exc:
                reject_analytic_stage(h_cert, exc)
            accept_analytic_stage(h_cert)
            collected[float(lam)][g] = {
                "gene_index": g, "gene_id": gene_id, "alpha": level,
                "b": shape, "M": fixed, "tau": nugget,
                "mean_ref": mean_ref, "h_ref": h_ref,
                "mean_original_gene_objective":
                    mean_original_check["original_unit_gene_stage_objective"],
                "h_original_gene_objective":
                    h_original_check["original_unit_gene_stage_objective"],
                "mean_scaled_backend_objective":
                    mean_cert["objective_mapping"]["canonical_plus_offset"],
                "h_scaled_backend_objective":
                    h_cert["canonical"]["canonical_plus_offset"]}
    solved = {}
    for lam in lambdas:
        ordered = reassemble_gene_order(collected[float(lam)], gene_ids)
        mean_check = aggregate_original_objective([
            {"original_gene_objective": item["mean_original_gene_objective"],
             "scaled_backend_objective": item["mean_scaled_backend_objective"]}
            for item in ordered], 8)
        h_check = aggregate_original_objective([
            {"original_gene_objective": item["h_original_gene_objective"],
             "scaled_backend_objective": item["h_scaled_backend_objective"]}
            for item in ordered], 8)
        solved[float(lam)] = {
            "arm": arm, "lambda": float(lam),
            "alpha": np.stack([item["alpha"] for item in ordered]),
            "b": np.stack([item["b"] for item in ordered]),
            "M": np.stack([item["M"] for item in ordered]),
            "tau": np.asarray([item["tau"] for item in ordered]),
            "mean_gene_artifacts": [item["mean_ref"] for item in ordered],
            "h_gene_artifacts": [item["h_ref"] for item in ordered],
            "reassembled_mean_original_objective_check": mean_check,
            "reassembled_h_original_objective_check": h_check,
            "objective_backend_scale_per_gene_stage": 8}
    return solved


def predict_question(fit: Mapping, role: RoleFeatures, deployment,
                     q: Question) -> tuple[np.ndarray, list[dict]]:
    d = deployment
    L, V, nu = split_basis_for_deployment(d, role)
    values, components = [], []
    for g in range(len(d.gene_ids)):
        s = float(d.target_sd_meanfit[g])
        if fit["arm"] == "DIRECT_SPLIT_MAE":
            raw = split_direct_features(q, nu[:, g], L[g], V[:, g, :], s)
            standard = fit["standardizers"][q.family][g]
            x = apply_direct_standardizer(raw, standard)
            baseline = float(question_truth(q, nu[:, g, None])[0])
            prediction = baseline + question_scale(q, s) * float(
                x @ fit["coefficients"][q.family][g])
            values.append(prediction)
            components.append({})
        else:
            value, detail = split_readout(
                q, nu[:, g], L[g], V[:, g, :], s,
                fit["alpha"][g], fit["b"][g], fit["M"][g], fit["tau"][g])
            values.append(value)
            components.append(detail)
    out = np.asarray(values, dtype=np.float64)
    if not np.isfinite(out).all():
        raise RuntimeError("UNCERTAIN_COMPUTATION: nonfinite C17 query prediction")
    return out, components


def held_family_loss(pairs: Sequence[SectionPair], role: RoleFeatures,
                     fit: Mapping) -> dict[str, float]:
    if len({pair.deployment.patient_id for pair in pairs}) != 1:
        raise ValueError("LOPO scoring requires one held patient")
    section_values = {family: [] for family in FAMILIES}
    for pair in pairs:
        d = pair.deployment
        question_values = {family: [] for family in FAMILIES}
        for q in questions_for_deployment(d):
            pred, _ = predict_question(fit, role, d, q)
            truth = question_truth(q, pair.truth.y)
            scale = np.asarray([question_scale(q, s) for s in d.target_sd_meanfit])
            if not np.isfinite(truth).all():
                raise ValueError("STOP_INVALID: held fitting truth unavailable")
            question_values[q.family].append(
                float(np.mean(np.abs(pred - truth) / scale)))
        for family in FAMILIES:
            if len(question_values[family]) != FAMILY_QUESTIONS[family]:
                raise ValueError("LOPO question family size mismatch")
            section_values[family].append(float(np.mean(question_values[family])))
    result = {family: float(np.mean(section_values[family])) for family in FAMILIES}
    result["equal_family"] = float(np.mean([result[family] for family in FAMILIES]))
    return result


def select_lambdas(inner_scores: Mapping[str, Mapping[float, Sequence[dict]]]
                   ) -> dict[str, float]:
    selected = {}
    for arm in NEW_ARMS:
        losses = {lam: float(np.mean([entry["equal_family"] for entry in
                                      inner_scores[arm][lam]])) for lam in LAMBDAS}
        selected[arm] = choose_lambda(losses)
    return selected
