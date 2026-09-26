"""Exact gene-block C16-R4 common-moment screen; no work on import.

All fitting inputs must be exact C15 fold-0 residual pairs. The returned
coefficients are real-valued query-decision surrogates, not identified moments.
"""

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

from src.c15_nativefield_relation import (
    FIT_PATIENTS, LAMBDAS, NativeFit, Question, SectionPair, Standardizer,
    apply_standardizer, build_section_basis, choose_lambda, fit_bandwidth,
    fit_standardizer, full_native_design, native_patient_spot_weights,
    predict_native, question_scale, question_truth, questions_for_deployment,
    question_cost, ridge_from_gram,
)


FAMILIES = ("C", "G", "H")
FAMILY_QUESTIONS = {"C": 7, "G": 2, "H": 4}
NEW_ARMS = ("C16_COMMON_MOMENT", "DIRECT_EXPANDED_MAE",
            "COMMON_MEAN_PLUS_NUGGET", "MOMENT_NO_CONDUCTANCE")
TOL = 1e-7
_SOLVE_JOURNAL: Path | None = None
_SOLVE_INDEX = 0


def configure_solver_journal(path: Path) -> None:
    """Create the sole append-only journal before the literal/backend call."""
    global _SOLVE_JOURNAL, _SOLVE_INDEX
    if _SOLVE_JOURNAL is not None:
        raise RuntimeError("solver journal configured twice")
    with path.open("xb") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    _SOLVE_JOURNAL = path
    _SOLVE_INDEX = 0


def _journal_event(event: dict) -> None:
    if _SOLVE_JOURNAL is None:
        raise RuntimeError("solver journal absent")
    safe = {key: ("NaN" if math.isnan(value) else
                  "Infinity" if value > 0 else "-Infinity")
            if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in event.items()}
    data = (json.dumps({"schema": "virtualst.c16_r4_solve_event.v1", **safe},
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    with _SOLVE_JOURNAL.open("ab") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def scale_separable_gene_objective(original_loss, original_penalty):
    """Multiply both original independent gene terms by eight."""
    return 8 * (original_loss + original_penalty)


def reassemble_gene_order(records: Mapping[int, Mapping], gene_ids: Sequence[str]) -> list[Mapping]:
    """Reject missing, duplicated or permuted gene-block records."""
    if set(records) != set(range(len(gene_ids))):
        raise ValueError("incomplete gene-block reconstruction")
    ordered = [records[index] for index in range(len(gene_ids))]
    if any(record.get("gene_index") != index or record.get("gene_id") != gene_ids[index]
           for index, record in enumerate(ordered)):
        raise ValueError("gene-block order/identity mismatch")
    return ordered


def aggregate_original_objective(records: Sequence[Mapping], backend_scale: float) -> dict:
    original = float(sum(item["original_gene_objective"] for item in records))
    from_backend = float(sum(item["scaled_backend_objective"] / backend_scale
                             for item in records))
    difference = abs(original - from_backend)
    if (not all(math.isfinite(v) for v in (original, from_backend, difference)) or
            difference > TOL * max(1.0, abs(original))):
        raise RuntimeError("UNCERTAIN_COMPUTATION: aggregated original-unit objective")
    return {"original_unit_objective": original,
            "backend_objective_mapped_to_original_units": from_backend,
            "difference": difference, "per_gene_backend_scale": backend_scale}


class CertifiedSolveError(RuntimeError):
    def __init__(self, message: str, certificate: dict):
        super().__init__(message)
        self.certificate = certificate


@dataclass(frozen=True)
class DirectStandardizer:
    mean: np.ndarray
    sd: np.ndarray
    raw_sd: np.ndarray
    constant_at_fit: np.ndarray


@dataclass(frozen=True)
class RoleFeatures:
    h0: float
    nuisance: NativeFit
    nuisance_ledger: dict
    native_standards: tuple[Standardizer, ...]
    no_conductance_standards: tuple[Standardizer, ...]
    native_basis: dict[str, np.ndarray]
    no_conductance_basis: dict[str, np.ndarray]


def select_inner_pairs(pairs: Sequence[SectionPair], held_patient: str
                       ) -> tuple[list[SectionPair], list[SectionPair]]:
    if held_patient not in FIT_PATIENTS:
        raise ValueError("held patient must be one registered fit patient")
    train = [pair for pair in pairs if pair.deployment.patient_id != held_patient]
    held = [pair for pair in pairs if pair.deployment.patient_id == held_patient]
    if ({pair.deployment.patient_id for pair in train} != set(FIT_PATIENTS) - {held_patient}
            or {pair.deployment.patient_id for pair in held} != {held_patient}):
        raise ValueError("inner role excludes exactly one original patient")
    return train, held


def _check_fit_pairs(pairs: Sequence[SectionPair]) -> tuple[str, ...]:
    patients = tuple(sorted({pair.deployment.patient_id for pair in pairs}))
    if (len(patients) not in (3, 4) or not set(patients).issubset(FIT_PATIENTS)
            or len({pair.deployment.section_id for pair in pairs}) != len(pairs)
            or any(pair.deployment.role != "residual" or pair.truth.role != "residual"
                   or not np.isfinite(pair.truth.y).all()
                   or not np.all(pair.truth.available) for pair in pairs)):
        raise ValueError("STOP_INVALID: incomplete/aliased fitting role or native truth")
    return patients


def fit_fixed_nuisance(pairs: Sequence[SectionPair], h0: float) -> NativeFit:
    """One fixed-lambda-1 FULL_NATIVE ridge, not a three-lambda grid."""
    patients = _check_fit_pairs(pairs)
    weights = native_patient_spot_weights(pairs)
    raw = np.concatenate([full_native_design(pair.deployment) for pair in pairs])
    target = np.concatenate([
        (pair.truth.y - pair.deployment.mu) /
        np.asarray(pair.deployment.target_sd_meanfit)[None, :]
        for pair in pairs
    ])
    w = np.concatenate([weights[pair.deployment.section_id] for pair in pairs])
    standard = fit_standardizer(raw, w)
    design = apply_standardizer(raw, standard)
    gram = design.T @ (w[:, None] * design)
    rhs = design.T @ (w[:, None] * target)
    beta = ridge_from_gram(gram, rhs, 1.0)
    return NativeFit("FULL_NATIVE", 1.0, h0, beta, (standard,), patients)


def raw_native_basis(deployment, nuisance: NativeFit, h0: float) -> np.ndarray:
    d = deployment
    basis = build_section_basis(d, h0)
    s = np.asarray(d.target_sd_meanfit, dtype=np.float64)
    mu = np.asarray(d.mu, dtype=np.float64)
    nu = predict_native(nuisance, d)
    if nu.shape != mu.shape or not np.isfinite(nu).all():
        raise ValueError("nonfinite or misaligned fixed nuisance")
    return np.stack((
        np.ones_like(mu), mu / s[None, :],
        (basis.p_sp_mu - mu) / s[None, :],
        (basis.p_he_mu - basis.p_sp_mu) / s[None, :],
        (nu - mu) / s[None, :],
    ), axis=2)


def _fit_basis_standards(pairs: Sequence[SectionPair], raw: Mapping[str, np.ndarray],
                         *, no_conductance: bool) -> tuple[Standardizer, ...]:
    weights = native_patient_spot_weights(pairs)
    cols = (0, 1, 2, 4) if no_conductance else (0, 1, 2, 3, 4)
    standards = []
    for g in range(len(pairs[0].deployment.gene_ids)):
        x = np.concatenate([raw[pair.deployment.section_id][:, g, :][:, cols]
                            for pair in pairs])
        w = np.concatenate([weights[pair.deployment.section_id] for pair in pairs])
        standards.append(fit_standardizer(x, w))
    return tuple(standards)


def _apply_basis(raw: np.ndarray, standards: Sequence[Standardizer],
                 *, no_conductance: bool) -> np.ndarray:
    cols = (0, 1, 2, 4) if no_conductance else (0, 1, 2, 3, 4)
    return np.stack([apply_standardizer(raw[:, g, :][:, cols], standards[g])
                     for g in range(raw.shape[1])], axis=1)


def prepare_role(pairs: Sequence[SectionPair], deployments: Sequence) -> RoleFeatures:
    patients = _check_fit_pairs(pairs)
    if any(d.patient_id in FIT_PATIENTS and d.patient_id not in patients
           and d.role != "residual" for d in deployments):
        raise ValueError("unexpected inner held role")
    h0, h0_ledger = fit_bandwidth([pair.deployment for pair in pairs])
    nuisance = fit_fixed_nuisance(pairs, h0)
    all_deployments = {d.section_id: d for d in deployments}
    if not {pair.deployment.section_id for pair in pairs}.issubset(all_deployments):
        raise ValueError("training deployment absent from role cache")
    raw = {section: raw_native_basis(d, nuisance, h0)
           for section, d in all_deployments.items()}
    native_std = _fit_basis_standards(pairs, raw, no_conductance=False)
    no_cond_std = _fit_basis_standards(pairs, raw, no_conductance=True)
    full = {section: _apply_basis(value, native_std, no_conductance=False)
            for section, value in raw.items()}
    reduced = {section: _apply_basis(value, no_cond_std, no_conductance=True)
               for section, value in raw.items()}
    return RoleFeatures(h0, nuisance, h0_ledger, native_std, no_cond_std,
                        full, reduced)


def basis_for_deployment(d, role: RoleFeatures, *, no_conductance: bool) -> np.ndarray:
    cached = role.no_conductance_basis if no_conductance else role.native_basis
    if d.section_id in cached:
        return cached[d.section_id]
    raw = raw_native_basis(d, role.nuisance, role.h0)
    # The same held/evaluation X is used by 13 questions and four new arms.
    # Cache both unchanged role-fitted transforms on the first X-only access.
    role.native_basis[d.section_id] = _apply_basis(
        raw, role.native_standards, no_conductance=False)
    role.no_conductance_basis[d.section_id] = _apply_basis(
        raw, role.no_conductance_standards, no_conductance=True)
    return role.no_conductance_basis[d.section_id] if no_conductance else role.native_basis[d.section_id]


def moment_coefficients(q: Question, mu: np.ndarray, B: np.ndarray, s: float
                        ) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Affine native readout base + xb.b + sum(xm*M) + xt*tau."""
    u = np.asarray(mu, dtype=np.float64)
    basis = np.asarray(B, dtype=np.float64)
    if basis.shape[0] != len(u) or not math.isfinite(s) or s <= 0:
        raise ValueError("moment native support or inherited scale mismatch")
    width = basis.shape[1]
    if q.family != "H":
        a = np.asarray(q.linear_weights, dtype=np.float64)
        return float(a @ u), s * (a @ basis), np.zeros((width, width)), 0.0
    w = np.asarray(q.h_weights, dtype=np.float64)
    w_mu = float(w @ u)
    w_basis = w @ basis
    base = float(w @ (u * u) - w_mu * w_mu)
    xb = 2 * s * (basis.T @ (w * u) - w_basis * w_mu)
    centered = basis.T @ (w[:, None] * basis) - np.outer(w_basis, w_basis)
    xm = (s * s) * centered
    xt = (s * s) * (float(w.sum()) - float(w @ w))
    return base, xb, xm, xt


def moment_readout(q: Question, mu: np.ndarray, B: np.ndarray, s: float,
                   b: np.ndarray, M: np.ndarray, tau: float) -> tuple[float, dict]:
    base, xb, xm, xt = moment_coefficients(q, mu, B, s)
    pred = float(base + xb @ b + np.sum(xm * M) + xt * tau)
    if q.family == "H":
        mean = np.asarray(mu) + s * np.asarray(B) @ np.asarray(b)
        h_mean, _, _, _ = moment_coefficients(q, mean, np.zeros_like(B), s)
        structured = pred - h_mean - xt * tau
        return pred, {"h_mean": h_mean, "structured": structured,
                      "nugget": xt * tau}
    return pred, {}


def _section_weights(pairs: Sequence[SectionPair]) -> dict[str, float]:
    patients = _check_fit_pairs(pairs)
    counts = {p: sum(pair.deployment.patient_id == p for pair in pairs)
              for p in patients}
    return {pair.deployment.section_id: 1.0 / (len(patients) *
            counts[pair.deployment.patient_id]) for pair in pairs}


def _moment_rows(pairs: Sequence[SectionPair], role: RoleFeatures, *,
                 no_conductance: bool) -> list[list[dict]]:
    by_gene: list[list[dict]] = [[] for _ in pairs[0].deployment.gene_ids]
    section_weight = _section_weights(pairs)
    for pair in pairs:
        d = pair.deployment
        B = basis_for_deployment(d, role, no_conductance=no_conductance)
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            for g in range(len(d.gene_ids)):
                scale = question_scale(q, d.target_sd_meanfit[g])
                base, xb, xm, xt = moment_coefficients(
                    q, d.mu[:, g], B[:, g, :], d.target_sd_meanfit[g])
                by_gene[g].append({
                    "family": q.family, "section": d.section_id,
                    "patient": d.patient_id, "question": q.question_id,
                    "base": base, "xb": xb / scale, "xm": xm.reshape(-1) / scale,
                    "xt": xt / scale, "y": (float(truth[g]) - base) / scale,
                    "weight": section_weight[d.section_id] /
                    (3 * len(d.gene_ids) * FAMILY_QUESTIONS[q.family]),
                })
    return by_gene


def _raw_certificate(raw, problem: cp.Problem) -> dict:
    out = {"backend_status": str(getattr(raw, "status", "MISSING")),
           "cvxpy_status": str(getattr(problem, "status", "MISSING"))}
    for key in ("r_prim", "r_dual", "obj_val", "obj_val_dual",
                "iterations", "solve_time"):
        value = getattr(raw, key, None)
        out[key] = float(value) if value is not None else None
    for key in ("x", "z", "s"):
        value = getattr(raw, key, None)
        out[f"raw_{key}"] = list(value) if value is not None else None
    return out


def _backend_scale(context: Mapping) -> int:
    return 1 if context["arm"] in ("DIRECT_EXPANDED_MAE", "TINY_PSD") else 8


def _canonical_objective_data(data: Mapping, inverse_data: Sequence) -> tuple[dict, object, np.ndarray, float]:
    P = data.get(cps.P)
    if P is None:
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: quadratic P absent")
    coo = P.tocoo(copy=True)
    coo.sum_duplicates()
    c = np.asarray(data[cps.C], dtype=np.float64).reshape(-1)
    offset = float(inverse_data[-1][cps.OFFSET])
    if (P.shape != (c.size, c.size) or not np.isfinite(coo.data).all() or
            not np.isfinite(c).all() or not math.isfinite(offset)):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: canonical P/c/OFFSET")
    record = {"P_shape": list(P.shape), "P_row": coo.row.tolist(),
              "P_col": coo.col.tolist(), "P_data": coo.data.tolist(),
              "c": c.tolist(), "OFFSET": offset}
    return record, P, c, offset


def validate_objective_mapping_values(mapping: Mapping) -> None:
    """Check the complete raw/canonical/inverted/expression identity at 1e-7."""
    values = [float(mapping[key]) for key in (
        "raw_primal", "canonical_without_offset", "canonical_plus_offset",
        "chain_inverted_objective", "reconstructed_expression_objective",
        "mapped_original_unit_objective", "raw_dual")]
    scale = float(mapping["original_unit_scale"])
    if not math.isfinite(scale) or scale not in (1., 8.) or not all(
            math.isfinite(value) for value in values):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: nonfinite mapped value")
    raw, canonical, mapped, inverted, expression = values[:5]
    for left, right in ((raw, canonical), (mapped, inverted),
                        (mapped, expression), (inverted, expression)):
        if abs(left - right) > TOL * max(1.0, abs(left), abs(right)):
            raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: raw/canonical/inverted/expression disagree")
    if abs(float(mapping["mapped_original_unit_objective"]) - mapped / scale) > (
            TOL * max(1.0, abs(mapped / scale))):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original-unit scale")


def _objective_mapping(raw, inverted, problem: cp.Problem, P, c: np.ndarray,
                       offset: float, canonical: dict, context: Mapping) -> dict:
    x = np.asarray(raw.x, dtype=np.float64).reshape(-1)
    if x.size != c.size or not np.isfinite(x).all():
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: raw x dimension/finite")
    no_offset = float(.5 * x @ P @ x + c @ x)
    mapped = no_offset + offset
    scale = _backend_scale(context)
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


def _strict_backend(raw, problem: cp.Problem) -> dict:
    snapshot = _raw_certificate(raw, problem)
    needed = ("status", "r_prim", "r_dual", "obj_val", "obj_val_dual",
              "iterations", "solve_time", "x", "z", "s")
    if any(not hasattr(raw, key) for key in needed):
        raise CertifiedSolveError("UNCERTAIN_COMPUTATION: missing raw Clarabel certificate",
                                  snapshot)
    vals = {key: float(getattr(raw, key)) for key in
            ("r_prim", "r_dual", "obj_val", "obj_val_dual")}
    allowed = {("Solved", "optimal"): "full-status",
               ("AlmostSolved", "optimal_inaccurate"): "approximate-status"}
    label = allowed.get((str(raw.status), str(problem.status)))
    gap_scale = max(1.0, abs(vals["obj_val"]), abs(vals["obj_val_dual"]))
    scaled_gap = abs(vals["obj_val"] - vals["obj_val_dual"]) / gap_scale
    if (label is None or not all(math.isfinite(v) for v in vals.values()) or
            vals["r_prim"] > TOL or vals["r_dual"] > TOL or
            scaled_gap > TOL):
        raise CertifiedSolveError("UNCERTAIN_COMPUTATION: backend status/residual/gap",
                                  snapshot)
    return {"backend_status": str(raw.status), "cvxpy_status": problem.status,
            "status_label": label,
            "r_prim": vals["r_prim"], "r_dual": vals["r_dual"],
            "scaled_primal_dual_gap": scaled_gap,
            "obj_val_primal": vals["obj_val"],
            "obj_val_dual": vals["obj_val_dual"],
            "iterations": int(raw.iterations),
            "solve_time_seconds": float(raw.solve_time),
            "raw_x": list(raw.x), "raw_z": list(raw.z), "raw_s": list(raw.s)}


def solve_certified(problem: cp.Problem, solver_options: Mapping,
                    context: Mapping) -> dict:
    """One journaled solve with raw-to-original objective evidence."""
    global _SOLVE_INDEX
    keys = ("phase", "role", "arm", "lambda", "gene_index", "gene_id", "stage")
    if _SOLVE_JOURNAL is None or set(context) != set(keys):
        raise RuntimeError("missing exact R4 solver journal context")
    options = dict(solver_options)
    data, chain, inverse_data = problem.get_problem_data(cp.CLARABEL,
                                                          solver_opts=options.copy())
    canonical, P, c, offset = _canonical_objective_data(data, inverse_data)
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
        raise CertifiedSolveError("UNCERTAIN_COMPUTATION: cannot invert/unpack Clarabel solution",
                                  {"journal_index": index, "context": dict(context),
                                   "canonical": canonical, **snapshot,
                                   "mapping_error": str(exc)}) from exc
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
        raise CertifiedSolveError(reason,
                                  {"journal_index": index, "context": dict(context),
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
                    "r_prim": certificate["r_prim"], "r_dual": certificate["r_dual"],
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
                    "validation": "original objective/epigraph and applicable PSD/tau checks passed; gene certificate persisted"})


def reject_gene_validation(certificate: Mapping, exc: Exception) -> None:
    _journal_event({"event": "rejected", "index": certificate["journal_index"],
                    "validation": "independent validation or durable gene evidence failed",
                    "error_type": type(exc).__name__, "error": str(exc)})
    reason = (str(exc) if "STOP_INVALID_OBJECTIVE_MAPPING" in str(exc) else
              "UNCERTAIN_COMPUTATION: independent gene validation")
    raise CertifiedSolveError(reason,
                              {"journal_index": certificate["journal_index"],
                               "context": certificate["context"],
                               "backend": dict(certificate),
                               "validation_error_type": type(exc).__name__,
                               "validation_error": str(exc)}) from exc


def _epigraph(residual: cp.Expression, weights: np.ndarray):
    t = cp.Variable(len(weights), nonneg=True)
    return cp.sum(cp.multiply(weights, t)), [t >= residual, t >= -residual], (residual, t, weights)


def validate_original(problem: cp.Problem, epigraphs: Sequence[tuple],
                      penalty: cp.Expression,
                      mapped_backend_objective: float) -> dict:
    original = float(penalty.value)
    max_violation = 0.0
    for residual, t, weights in epigraphs:
        r = np.asarray(residual.value, dtype=np.float64).reshape(-1)
        upper = np.asarray(t.value, dtype=np.float64).reshape(-1)
        if not np.isfinite(r).all() or not np.isfinite(upper).all():
            raise RuntimeError("UNCERTAIN_COMPUTATION: nonfinite primal epigraph")
        original += float(np.dot(weights, np.abs(r)))
        max_violation = max(max_violation, float(np.max(np.abs(r) - upper)),
                            float(np.max(-upper)))
    reconstructed = float(problem.objective.value)
    delta = abs(original - mapped_backend_objective)
    if (not all(math.isfinite(value) for value in
                (original, mapped_backend_objective, reconstructed, delta)) or
            max_violation > TOL or
            delta > TOL * max(1.0, abs(original), abs(mapped_backend_objective)) or
            abs(reconstructed - mapped_backend_objective) >
            TOL * max(1.0, abs(reconstructed), abs(mapped_backend_objective))):
        raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: original objective/epigraph")
    return {"original_objective": original, "cvxpy_objective": float(problem.value),
            "original_objective_difference": delta,
            "mapped_backend_objective": mapped_backend_objective,
            "max_epigraph_violation": max_violation}


def validate_psd(b: np.ndarray, M: np.ndarray, tau: float) -> dict:
    vec = np.asarray(b, dtype=np.float64)
    mat = np.asarray(M, dtype=np.float64)
    k = np.block([[np.ones((1, 1)), vec[None, :]], [vec[:, None], mat]])
    eigen = np.linalg.eigvalsh(k)
    norm = max(1.0, float(np.linalg.norm(k, 2)))
    if (not np.isfinite(k).all() or not math.isfinite(tau) or
            tau < -TOL or eigen[0] < -TOL * norm):
        raise RuntimeError("UNCERTAIN_COMPUTATION: raw PSD/tau feasibility")
    return {"minimum_K_eigenvalue": float(eigen[0]),
            "K_spectral_scale": norm, "raw_tau": float(tau)}


def moment_matrix_from_upper(width: int) -> tuple[cp.Variable, cp.Expression, np.ndarray]:
    """Exact symmetric M(v) with full Frobenius weights in free coordinates."""
    if width < 1:
        raise ValueError("nonpositive moment matrix width")
    upper_rows, upper_cols = np.triu_indices(width)
    v = cp.Variable(len(upper_rows))
    fill = np.zeros((width * width, len(upper_rows)), dtype=np.float64)
    for index, (row, col) in enumerate(zip(upper_rows, upper_cols)):
        fill[row + col * width, index] = 1.
        fill[col + row * width, index] = 1.
    M = cp.reshape(fill @ v, (width, width), order="F")
    weights = np.where(upper_rows == upper_cols, 1., 2.)
    return v, M, weights


def _moment_gene_problem(rows: list[dict], lam: cp.Parameter):
    width = int(math.sqrt(len(rows[0]["xm"])))
    b = cp.Variable(width)
    v, M, frobenius_weights = moment_matrix_from_upper(width)
    tau = cp.Variable(nonneg=True)
    xb = np.vstack([row["xb"] for row in rows])
    xm = np.vstack([row["xm"] for row in rows])
    xt = np.asarray([row["xt"] for row in rows])
    y = np.asarray([row["y"] for row in rows])
    original_w = np.asarray([row["weight"] for row in rows])
    residual = xb @ b + xm @ cp.vec(M, order="C") + xt * tau - y
    original_loss, bound, (residual, t, _) = _epigraph(residual, original_w)
    original_penalty = (lam / 8) * (
        cp.sum_squares(b) + cp.quad_form(v, np.diag(frobenius_weights)) +
        cp.square(tau))
    backend_penalty = 8 * original_penalty
    k = cp.bmat([[cp.Constant(np.ones((1, 1))), cp.reshape(b, (1, width), order="C")],
                 [cp.reshape(b, (width, 1), order="C"), M]])
    problem = cp.Problem(cp.Minimize(scale_separable_gene_objective(
        original_loss, original_penalty)), [*bound, k >> 0])
    backend_epigraph = [(residual, t, 8 * original_w)]
    return problem, b, v, M, tau, backend_epigraph, backend_penalty


def fit_moment_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                    solver_options: Mapping, *, no_conductance: bool,
                    lambdas: Sequence[float] = LAMBDAS, role_id: str,
                    progress) -> dict[float, dict]:
    by_gene = _moment_rows(pairs, role, no_conductance=no_conductance)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    arm = "MOMENT_NO_CONDUCTANCE" if no_conductance else "C16_COMMON_MOMENT"
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    for g, gene_id in enumerate(gene_ids):
        parameter = cp.Parameter(nonneg=True)
        problem, b, v, M, tau, epigraphs, penalty = _moment_gene_problem(
            by_gene[g], parameter)
        for lam in lambdas:
            parameter.value = float(lam)
            cert = solve_certified(problem, solver_options, {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "moment"})
            try:
                audit = validate_original(
                    problem, epigraphs, penalty,
                    cert["objective_mapping"]["canonical_plus_offset"])
                beta = np.asarray(b.value, dtype=np.float64).copy()
                matrix = np.asarray(M.value, dtype=np.float64).copy()
                packed = np.asarray(v.value, dtype=np.float64).copy()
                if (not np.isfinite(packed).all() or
                        not np.allclose(matrix[np.triu_indices(matrix.shape[0])],
                                        packed, rtol=0, atol=1e-12)):
                    raise RuntimeError("STOP_INVALID_OBJECTIVE_MAPPING: symmetric reconstruction")
                nugget = float(tau.value)
                psd = validate_psd(beta, matrix, nugget)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            full = {"arm": arm, "lambda": float(lam), "gene_index": g,
                    "gene_id": gene_id, "stage": "moment", "b": beta,
                    "M": matrix, "upper_triangle": packed, "tau": nugget,
                    "backend": cert,
                    "scaled_backend_original_check": audit,
                    "original_gene_objective": audit["original_objective"] / 8,
                    "objective_backend_scale": 8, "psd_check": psd}
            try:
                reference = progress(full)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            accept_gene_validation(cert)
            collected[float(lam)][g] = {"gene_index": g, "gene_id": gene_id,
                                        "b": beta, "M": matrix, "tau": nugget,
                                        "progress_ref": reference,
                                        "original_gene_objective": audit["original_objective"] / 8,
                                        "scaled_backend_objective": cert["objective_mapping"]["canonical_plus_offset"]}
    solved = {}
    for lam in lambdas:
        ordered = reassemble_gene_order(collected[float(lam)], gene_ids)
        objective_check = aggregate_original_objective(ordered, 8)
        solved[float(lam)] = {"arm": arm, "lambda": float(lam),
                              "b": np.stack([item["b"] for item in ordered]),
                              "M": np.stack([item["M"] for item in ordered]),
                              "tau": np.asarray([item["tau"] for item in ordered]),
                              "gene_artifacts": [item["progress_ref"] for item in ordered],
                              "reassembled_original_objective_check": objective_check,
                              "objective_backend_scale_per_gene": 8}
    return solved


def fit_direct_standardizer(x: np.ndarray, weights: np.ndarray) -> DirectStandardizer:
    """Constant fit features keep unit scale and deployment deviations."""
    matrix = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (matrix.ndim != 2 or matrix.shape[1] < 2 or w.shape != (len(matrix),)
            or not np.isfinite(matrix).all() or not np.isfinite(w).all()
            or np.any(w < 0) or w.sum() <= 0
            or not np.array_equal(matrix[:, 0], np.ones(len(matrix)))):
        raise ValueError("invalid direct training features/weights")
    mean = np.zeros(matrix.shape[1])
    sd = np.ones(matrix.shape[1])
    mean[1:] = np.average(matrix[:, 1:], axis=0, weights=w)
    variance = np.average((matrix[:, 1:] - mean[1:]) ** 2, axis=0, weights=w)
    raw_sd = np.sqrt(np.maximum(variance, 0.0))
    constant = raw_sd <= 1e-12
    sd[1:] = np.where(constant, 1.0, raw_sd)
    flagged = np.zeros(matrix.shape[1], dtype=bool)
    flagged[1:] = constant
    raw = np.ones(matrix.shape[1])
    raw[1:] = raw_sd
    return DirectStandardizer(mean, sd, raw, flagged)


def apply_direct_standardizer(x: np.ndarray, standard: DirectStandardizer) -> np.ndarray:
    matrix = np.asarray(x, dtype=np.float64)
    if matrix.shape[-1] != len(standard.mean):
        raise ValueError("direct standardizer feature width mismatch")
    return (matrix - standard.mean) / standard.sd


def direct_features(q: Question, mu: np.ndarray, B: np.ndarray,
                    s: float) -> np.ndarray:
    base, xb, xm, xt = moment_coefficients(q, mu, B, s)
    if q.family == "H":
        normalized = s * s
        upper = []
        for j in range(B.shape[1]):
            for k in range(j, B.shape[1]):
                upper.append((1.0 if j == k else 2.0) * xm[j, k] / normalized)
        out = np.asarray([1.0, base / normalized, *(xb / normalized),
                          *upper, xt / normalized], dtype=np.float64)
        if len(out) != 23:
            raise ValueError("H direct expanded control must have 23 features")
        return out
    scale = question_scale(q, s)
    out = np.asarray([1.0, base / scale, *(xb / scale)], dtype=np.float64)
    if len(out) != 7:
        raise ValueError("linear direct expanded control must have seven features")
    return out


def _direct_rows(pairs: Sequence[SectionPair], role: RoleFeatures) -> dict:
    section_weight = _section_weights(pairs)
    rows = {family: [[] for _ in pairs[0].deployment.gene_ids]
            for family in FAMILIES}
    for pair in pairs:
        d = pair.deployment
        B = basis_for_deployment(d, role, no_conductance=False)
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            baseline = question_truth(q, d.mu)
            for g in range(len(d.gene_ids)):
                scale = question_scale(q, d.target_sd_meanfit[g])
                rows[q.family][g].append({
                    "x": direct_features(q, d.mu[:, g], B[:, g, :],
                                         d.target_sd_meanfit[g]),
                    "y": (float(truth[g]) - float(baseline[g])) / scale,
                    "weight": section_weight[d.section_id] / FAMILY_QUESTIONS[q.family],
                })
    return rows


def fit_direct_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                    solver_options: Mapping,
                    lambdas: Sequence[float] = LAMBDAS, *, role_id: str,
                    progress) -> dict[float, dict]:
    rows = _direct_rows(pairs, role)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    for g, gene_id in enumerate(gene_ids):
        standards = {}
        beta = {}
        epigraphs = []
        constraints = []
        losses = []
        regularizers = []
        for family in FAMILIES:
            items = rows[family][g]
            raw = np.vstack([item["x"] for item in items])
            w = np.asarray([item["weight"] for item in items])
            y = np.asarray([item["y"] for item in items])
            standard = fit_direct_standardizer(raw, w)
            standards[family] = standard
            x = apply_direct_standardizer(raw, standard)
            coefficient = cp.Variable(x.shape[1])
            beta[family] = coefficient
            residual = x @ coefficient - y
            loss, bound, epigraph = _epigraph(residual, w)
            losses.append(loss)
            constraints.extend(bound)
            epigraphs.append(epigraph)
            regularizers.append(cp.sum_squares(coefficient))
        parameter = cp.Parameter(nonneg=True)
        penalty = parameter * sum(regularizers)
        problem = cp.Problem(cp.Minimize(sum(losses) + penalty), constraints)
        for lam in lambdas:
            parameter.value = float(lam)
            cert = solve_certified(problem, solver_options, {
                "phase": "science", "role": role_id,
                "arm": "DIRECT_EXPANDED_MAE", "lambda": float(lam),
                "gene_index": g, "gene_id": gene_id, "stage": "direct"})
            try:
                audit = validate_original(
                    problem, epigraphs, penalty,
                    cert["objective_mapping"]["canonical_plus_offset"])
                coefficients = {family: np.asarray(beta[family].value,
                                                    dtype=np.float64).copy()
                                for family in FAMILIES}
            except Exception as exc:
                reject_gene_validation(cert, exc)
            full = {"arm": "DIRECT_EXPANDED_MAE", "lambda": float(lam),
                    "gene_index": g, "gene_id": gene_id, "stage": "direct",
                    "coefficients": coefficients,
                    "standardizers": {family: {
                        "mean": standards[family].mean,
                        "sd": standards[family].sd,
                        "raw_sd": standards[family].raw_sd,
                        "constant_at_fit": standards[family].constant_at_fit}
                        for family in FAMILIES},
                    "backend": cert, "original_gene_check": audit,
                    "objective_backend_scale": 1}
            try:
                reference = progress(full)
            except Exception as exc:
                reject_gene_validation(cert, exc)
            accept_gene_validation(cert)
            collected[float(lam)][g] = {"gene_index": g, "gene_id": gene_id,
                                        "coefficients": coefficients,
                                        "standardizers": standards,
                                        "progress_ref": reference,
                                        "original_gene_objective": audit["original_objective"],
                                        "scaled_backend_objective": cert["objective_mapping"]["canonical_plus_offset"]}
    solved = {}
    for lam in lambdas:
        ordered = reassemble_gene_order(collected[float(lam)], gene_ids)
        objective_check = aggregate_original_objective(ordered, 1)
        solved[float(lam)] = {"arm": "DIRECT_EXPANDED_MAE", "lambda": float(lam),
                              "coefficients": {family: np.stack([
                                  item["coefficients"][family] for item in ordered])
                                  for family in FAMILIES},
                              "standardizers": {family: tuple(
                                  item["standardizers"][family] for item in ordered)
                                  for family in FAMILIES},
                              "gene_artifacts": [item["progress_ref"] for item in ordered],
                              "reassembled_original_objective_check": objective_check,
                              "objective_backend_scale_per_gene": 1}
    return solved


def _mean_gene_problem(items: list[dict], lam: cp.Parameter):
    width = len(items[0]["xb"])
    b = cp.Variable(width)
    selected = [item for item in items if item["family"] in ("C", "G")]
    xb = np.vstack([item["xb"] for item in selected])
    y = np.asarray([item["y"] for item in selected])
    original_w = 1.5 * np.asarray([item["weight"] for item in selected])
    residual = xb @ b - y
    original_loss, bound, (residual, t, _) = _epigraph(residual, original_w)
    original_penalty = (lam / 8) * cp.sum_squares(b)
    backend_penalty = 8 * original_penalty
    problem = cp.Problem(cp.Minimize(scale_separable_gene_objective(
        original_loss, original_penalty)), bound)
    return problem, b, [(residual, t, 8 * original_w)], backend_penalty


def _nugget_gene_problem(items: list[dict], lam: cp.Parameter):
    selected = [item for item in items if item["family"] == "H"]
    tau = cp.Variable(nonneg=True)
    target = cp.Parameter(len(selected))
    xt = np.asarray([item["xt"] for item in selected])
    original_w = 3.0 * np.asarray([item["weight"] for item in selected])
    residual = xt * tau - target
    original_loss, bound, (residual, t, _) = _epigraph(residual, original_w)
    original_penalty = (lam / 8) * cp.square(tau)
    backend_penalty = 8 * original_penalty
    problem = cp.Problem(cp.Minimize(scale_separable_gene_objective(
        original_loss, original_penalty)), bound)
    return problem, tau, target, [(residual, t, 8 * original_w)], backend_penalty


def fit_nugget_grid(pairs: Sequence[SectionPair], role: RoleFeatures,
                    solver_options: Mapping,
                    lambdas: Sequence[float] = LAMBDAS, *, role_id: str,
                    progress) -> dict[float, dict]:
    by_gene = _moment_rows(pairs, role, no_conductance=False)
    gene_ids = tuple(pairs[0].deployment.gene_ids)
    arm = "COMMON_MEAN_PLUS_NUGGET"
    collected: dict[float, dict[int, dict]] = {float(lam): {} for lam in lambdas}
    for g, gene_id in enumerate(gene_ids):
        parameter = cp.Parameter(nonneg=True)
        mean_problem, b_var, mean_epi, mean_penalty = _mean_gene_problem(
            by_gene[g], parameter)
        h_problem, tau_var, target, h_epi, h_penalty = _nugget_gene_problem(
            by_gene[g], parameter)
        selected = [item for item in by_gene[g] if item["family"] == "H"]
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
                beta = np.asarray(b_var.value, dtype=np.float64).copy()
            except Exception as exc:
                reject_gene_validation(mean_cert, exc)
            mean_record = {
                "arm": arm, "lambda": float(lam), "gene_index": g,
                "gene_id": gene_id, "stage": "mean", "b": beta,
                "backend": mean_cert, "scaled_backend_original_check": mean_audit,
                "original_gene_objective": mean_audit["original_objective"] / 8,
                "objective_backend_scale": 8}
            try:
                mean_ref = progress(mean_record)
            except Exception as exc:
                reject_gene_validation(mean_cert, exc)
            accept_gene_validation(mean_cert)
            target.value = np.asarray([
                item["y"] - item["xb"] @ beta -
                beta @ item["xm"].reshape(len(beta), -1) @ beta
                for item in selected], dtype=np.float64)
            h_cert = solve_certified(h_problem, solver_options, {
                "phase": "science", "role": role_id, "arm": arm,
                "lambda": float(lam), "gene_index": g, "gene_id": gene_id,
                "stage": "nugget"})
            try:
                h_audit = validate_original(
                    h_problem, h_epi, h_penalty,
                    h_cert["objective_mapping"]["canonical_plus_offset"])
                nugget = float(tau_var.value)
                matrix = np.outer(beta, beta)
                psd = validate_psd(beta, matrix, nugget)
            except Exception as exc:
                reject_gene_validation(h_cert, exc)
            h_record = {
                "arm": arm, "lambda": float(lam), "gene_index": g,
                "gene_id": gene_id, "stage": "nugget", "b": beta,
                "M": matrix, "tau": nugget, "backend": h_cert,
                "scaled_backend_original_check": h_audit,
                "original_gene_objective": h_audit["original_objective"] / 8,
                "objective_backend_scale": 8, "psd_check": psd,
                "mean_artifact": mean_ref}
            try:
                h_ref = progress(h_record)
            except Exception as exc:
                reject_gene_validation(h_cert, exc)
            accept_gene_validation(h_cert)
            collected[float(lam)][g] = {"gene_index": g, "gene_id": gene_id,
                                        "b": beta, "M": matrix, "tau": nugget,
                                        "mean_ref": mean_ref, "h_ref": h_ref,
                                        "mean_original_gene_objective": mean_audit["original_objective"] / 8,
                                        "mean_scaled_backend_objective": mean_cert["objective_mapping"]["canonical_plus_offset"],
                                        "h_original_gene_objective": h_audit["original_objective"] / 8,
                                        "h_scaled_backend_objective": h_cert["objective_mapping"]["canonical_plus_offset"]}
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
        solved[float(lam)] = {"arm": arm, "lambda": float(lam),
                              "b": np.stack([item["b"] for item in ordered]),
                              "M": np.stack([item["M"] for item in ordered]),
                              "tau": np.asarray([item["tau"] for item in ordered]),
                              "mean_gene_artifacts": [item["mean_ref"] for item in ordered],
                              "h_gene_artifacts": [item["h_ref"] for item in ordered],
                              "reassembled_mean_original_objective_check": mean_check,
                              "reassembled_h_original_objective_check": h_check,
                              "objective_backend_scale_per_gene": 8}
    return solved


def predict_question(fit: Mapping, role: RoleFeatures, deployment,
                     q: Question) -> tuple[np.ndarray, list[dict]]:
    d = deployment
    no_cond = fit["arm"] == "MOMENT_NO_CONDUCTANCE"
    B = basis_for_deployment(d, role, no_conductance=no_cond)
    values = []
    components = []
    for g in range(len(d.gene_ids)):
        s = d.target_sd_meanfit[g]
        mu = d.mu[:, g]
        if fit["arm"] == "DIRECT_EXPANDED_MAE":
            row = direct_features(q, mu, B[:, g, :], s)
            standard = fit["standardizers"][q.family][g]
            z = apply_direct_standardizer(row, standard)
            baseline = float(question_truth(q, mu)[0])
            prediction = baseline + question_scale(q, s) * float(
                z @ fit["coefficients"][q.family][g])
            values.append(prediction)
            components.append({})
        else:
            value, detail = moment_readout(q, mu, B[:, g, :], s,
                                           fit["b"][g], fit["M"][g], fit["tau"][g])
            values.append(value)
            components.append(detail)
    out = np.asarray(values, dtype=np.float64)
    if not np.isfinite(out).all():
        raise RuntimeError("UNCERTAIN_COMPUTATION: nonfinite query prediction")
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
            question_values[q.family].append(float(np.mean(np.abs(pred - truth) / scale)))
        for family in FAMILIES:
            if len(question_values[family]) != FAMILY_QUESTIONS[family]:
                raise ValueError("LOPO question family size mismatch")
            section_values[family].append(float(np.mean(question_values[family])))
    result = {family: float(np.mean(section_values[family])) for family in FAMILIES}
    result["equal_family"] = float(np.mean([result[family] for family in FAMILIES]))
    return result


def select_lambdas(inner_scores: Mapping[str, Mapping[float, Sequence[dict]]]) -> dict[str, float]:
    selected = {}
    for arm in NEW_ARMS:
        losses = {lam: float(np.mean([entry["equal_family"] for entry in
                                      inner_scores[arm][lam]])) for lam in LAMBDAS}
        selected[arm] = choose_lambda(losses)
    return selected


def verify_reference_contract(saved_rows: Sequence[dict], pairs: Sequence[SectionPair],
                              arms: Sequence[str]) -> dict:
    """Bind every saved C15 row to independently regenerated role/truth/cost.

    Call this only after the durable evaluation-opened marker. The saved
    predictions are reference outputs; only their operator identity, source
    keys and error arithmetic are checked here, not refitted.
    """
    expected = {}
    for pair in pairs:
        d = pair.deployment
        for q in questions_for_deployment(d):
            truth = question_truth(q, pair.truth.y)
            cost = question_cost(q)
            for g, gene in enumerate(d.gene_ids):
                key = (d.role, d.patient_id, d.section_id, gene, q.family,
                       q.question_id)
                if key in expected:
                    raise ValueError("STOP_INVALID: repeated source question identity")
                expected[key] = {
                    "truth_available": bool(np.isfinite(truth[g])),
                    "truth_native": float(truth[g]) if np.isfinite(truth[g]) else None,
                    "error_scale": float(question_scale(q, d.target_sd_meanfit[g])),
                    **cost,
                }
    allowed_arms = tuple(arms)
    if len(set(allowed_arms)) != len(allowed_arms) or len(saved_rows) != len(expected) * len(allowed_arms):
        raise ValueError("STOP_INVALID: reference row/arm count mismatch")
    observed = set()
    predictions = {}
    max_numeric_difference = 0.0
    for row in saved_rows:
        key = tuple(row.get(k) for k in
                    ("role", "patient_id", "section_id", "gene_id", "family", "question_id"))
        full_key = (*key, row.get("arm"))
        if key not in expected or row.get("arm") not in allowed_arms or full_key in observed:
            raise ValueError("STOP_INVALID: reference ID or duplicate mismatch")
        observed.add(full_key)
        target = expected[key]
        for field in ("truth_available", "support_mask", "native_spot_count"):
            if row.get(field) != target[field]:
                raise ValueError(f"STOP_INVALID: reference {field} mismatch")
        for field in ("truth_native", "error_scale", "union_area_pixels2",
                      "union_area_nominal_um2", "distance_pixels"):
            got, want = row.get(field), target[field]
            if got is None or want is None:
                if got is not None or want is not None:
                    raise ValueError(f"STOP_INVALID: reference {field} missingness")
                continue
            delta = abs(float(got) - float(want))
            max_numeric_difference = max(max_numeric_difference, delta)
            if (not math.isfinite(float(got)) or
                    delta > 1e-12 * max(1.0, abs(float(got)), abs(float(want)))):
                raise ValueError(f"STOP_INVALID: reference {field} mismatch")
        prediction = row.get("prediction_native")
        if prediction is None or not math.isfinite(float(prediction)):
            raise ValueError("STOP_INVALID: reference prediction unavailable")
        predictions[full_key] = float(prediction)
        if target["truth_available"]:
            error = abs(float(prediction) - target["truth_native"])
            normalized = error / target["error_scale"]
            for field, want in (("absolute_error_native", error),
                                ("normalized_absolute_error", normalized)):
                got = row.get(field)
                if (got is None or not math.isfinite(float(got)) or
                        abs(float(got) - want) > 1e-8 * max(1.0, abs(want))):
                    raise ValueError(f"STOP_INVALID: reference readout {field} mismatch")
        elif row.get("absolute_error_native") is not None or row.get("normalized_absolute_error") is not None:
            raise ValueError("STOP_INVALID: reference unavailable truth has error")
    if len(observed) != len(expected) * len(allowed_arms):
        raise ValueError("STOP_INVALID: missing reference row")
    identity_delta = 0.0
    if "C15_RELATION" in allowed_arms and "CANDIDATE_IDENTITY" in allowed_arms:
        for key, target in expected.items():
            delta = abs(predictions[(*key, "C15_RELATION")] -
                        predictions[(*key, "CANDIDATE_IDENTITY")]) / target["error_scale"]
            identity_delta = max(identity_delta, delta)
            if delta > 1e-8:
                raise ValueError("STOP_INVALID: saved C15 algebra identity readout")
    return {"verified_rows": len(observed), "verified_question_gene_keys": len(expected),
            "verified_arms": allowed_arms,
            "maximum_saved_candidate_identity_normalized_difference": identity_delta,
            "max_absolute_truth_scale_cost_difference": max_numeric_difference}
