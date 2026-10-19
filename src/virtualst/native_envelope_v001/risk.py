"""Gene-streamed native Gram operators and a finite convex-envelope search.

The canonical bank supplies the gain objective.  Every nonempty patient and
deletion scenario supplies a separate excess-risk constraint.  Weak-dual affine
bounds require no Slater assumption; their binary64 values remain diagnostics.
Use certificate.repair_and_certify before accepting a prediction state.
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction

import numpy as np

from .contracts import (
    SolverConfig, array_identity, canonical, clean_metadata, coefficient_array,
    deadline_check, owned_array,
)
from .certificate import _positive_scalar, _snapshot_cases


class GeneOperators:
    """One gene only: G[usable patient,scenario,D,D], b[...,D]."""
    def __init__(self, G, b, nonempty, patient_ids, patient_n_obs, gene_id, K, P,
                 design_rows):
        self.G = owned_array(G, ndim=4)
        self.b = owned_array(b, ndim=3)
        self.nonempty = owned_array(nonempty, dtype=np.bool_, ndim=1)
        self.patient_ids = tuple(patient_ids)
        self.patient_n_obs = tuple(patient_n_obs)
        self.gene_id, self.K, self.P = gene_id, K, P
        self.design_rows = int(design_rows)

    @property
    def canonical_G(self):
        return self.G[:, 0].mean(axis=0) if len(self.patient_ids) else np.zeros(self.G.shape[2:])

    @property
    def canonical_b(self):
        return self.b[:, 0].mean(axis=0) if len(self.patient_ids) else np.zeros(self.b.shape[2:])


def _gene_operators(bundle, gene_index, scale_squared, deadline):
    K, P, G_count = bundle.shape
    if type(gene_index) is not int or not 0 <= gene_index < G_count:
        raise ValueError("Declared gene index required")
    usable = bundle.usable_patient_ids
    patient_index = {p: i for i, p in enumerate(usable)}
    all_nobs = dict(zip(bundle.patient_ids, bundle.patient_n_obs))
    S, D = len(bundle.scenario_ids), K*P
    G = np.zeros((len(usable), S, D, D), dtype=np.float64)
    b = np.zeros((len(usable), S, D), dtype=np.float64)
    nonempty = np.zeros(len(usable), dtype=np.bool_)
    design_rows = 0
    for case in bundle.cases:
        deadline_check(deadline)
        if case.patient_id not in patient_index:
            continue
        mask = case.observed[:, gene_index]
        if not np.any(mask):
            continue
        q = patient_index[case.patient_id]
        nonempty[q] = True
        # Match mix_native's explicit roundoff normalization of the H basis.
        pi = case.basis[mask] / case.basis[mask].sum(axis=1)[:, None]
        direct = case.direct[mask, gene_index]
        residual = case.counts[mask, gene_index] - direct
        denominator = all_nobs[case.patient_id] * scale_squared
        if not math.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError("Native risk denominator overflow/underflow")
        for v in range(S):
            deadline_check(deadline)
            delta = case.branches[v, :, :, gene_index][:, mask].T - direct[:, None]
            design = (pi[:, :, None] * delta[:, None, :]).reshape(len(direct), D)
            # Complete outer products retain all (basis,reference) cross terms.
            G[q, v] += (design.T @ design) / denominator
            b[q, v] += (design.T @ residual) / denominator
            design_rows += len(direct)
    G = .5*G + .5*G.swapaxes(-1, -2)
    if not np.isfinite(G).all() or not np.isfinite(b).all():
        raise FloatingPointError("Nonfinite numerical native-risk operator")
    deadline_check(deadline)
    return GeneOperators(G, b, nonempty, usable, tuple(all_nobs[p] for p in usable),
                         bundle.gene_ids[gene_index], K, P, design_rows)


def build_gene_operators(cases, gene_index, *, scale_squared, deadline=math.inf):
    """Inspectable one-gene Eq7 operator; no all-gene Gram tensor is built."""
    scale_squared = _positive_scalar(scale_squared, "scale_squared")
    bundle = _snapshot_cases(cases, deadline=deadline)
    return _gene_operators(bundle, gene_index, scale_squared, deadline)


def project_capped_simplex(blocks):
    """Euclidean nonnegative capped-simplex projection, one row per basis.

    Threshold projection is followed only by an exact stored-row roundoff guard.
    This guard does not promote a floating sum slightly above one to feasibility.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    if blocks.ndim != 2 or not np.isfinite(blocks).all():
        raise ValueError("Finite [K,P] coefficient blocks required")
    result = np.maximum(blocks, 0.).copy()
    for row in result:
        if not row.size:
            continue
        if math.fsum(row) > 1:
            ordered = np.sort(row)[::-1]
            shifted = np.cumsum(ordered) - 1.
            qualifying = np.flatnonzero(ordered - shifted / np.arange(1, len(row)+1) > 0)
            rho = int(qualifying[-1])
            row[:] = np.maximum(row - shifted[rho]/(rho+1), 0.)
        # Check only near an active cap; far-interior rows cannot overshoot by
        # floating summation.  Fraction supplies the final exact stored check.
        if math.fsum(row) >= 1-8*np.finfo(float).eps*max(1, len(row)):
            exact = sum((Fraction.from_float(float(x)) for x in row), Fraction(0))
            if exact > 1:
                j = int(np.argmax(row))
                row[j] = np.nextafter(max(0., row[j]-float(exact-1)), 0.)
                if sum((Fraction.from_float(float(x)) for x in row), Fraction(0)) > 1:
                    raise FloatingPointError("Exact simplex roundoff repair failed")
    return result


def weak_affine_lower_bound(Q, c, x, *, K, P):
    """Eq12 weak lower bound in real arithmetic; returned float is diagnostic.

    Q must be the convex Lagrangian quadratic with nonnegative multipliers.
    Binary64 roundoff is not outward bounded by this function.
    """
    Q, c, x = (np.asarray(value, dtype=np.float64) for value in (Q, c, x))
    D = K*P
    if Q.shape != (D, D) or c.shape != (D,) or x.shape != (D,):
        raise ValueError("Weak-bound quadratic axes disagree")
    gradient = 2*(Q @ x) - 2*c
    objective = float(x @ (Q @ x) - 2*c @ x)
    affine_minimum = sum(min(0., float(row.min())) for row in gradient.reshape(K, P)) if P else 0.
    return float(objective-gradient @ x+affine_minimum)


def _values(G, b, x, ledger):
    ledger["quadratic_forms"] += int(G.shape[0])
    ledger["alignment_dot_products"] += int(G.shape[0])
    return np.einsum("i,aij,j->a", x, G, x, optimize=False) - 2*(b @ x)


def _ray_candidate(x, G, b, Q0, c0, K, P, ledger):
    ledger["ray_repairs"] += 1
    ledger["quadratic_forms"] += int(G.shape[0])
    ledger["alignment_dot_products"] += int(G.shape[0])
    a = np.einsum("i,aij,j->a", x, G, x, optimize=False)
    c = b @ x
    if not np.isfinite(a).all() or not np.isfinite(c).all():
        raise FloatingPointError("Nonfinite numerical ray constraint")
    # This numerical ray is a proposal only.  Roundoff-sized negative quadratic
    # values are not evidence of negative variance; original-entry exact rescoring
    # remains mandatory and no diagonal repair is silently installed.
    ledger["negative_ray_quadratics"] += int(np.count_nonzero(a < 0))
    a = np.maximum(a, 0.)
    if np.any(c < 0) or np.any((c == 0) & (a > 0)):
        return np.zeros_like(x)
    active = a > 0
    t_max = min(1., float(np.min(2*c[active]/a[active]))) if np.any(active) else 1.
    A, B = float(x @ (Q0 @ x)), float(c0 @ x)
    ledger["dense_matrix_vector_products"] += 1
    ledger["quadratic_forms"] += 1
    ledger["alignment_dot_products"] += 1
    if not math.isfinite(A) or not math.isfinite(B):
        raise FloatingPointError("Nonfinite numerical ray objective")
    t = min(t_max, max(0., B/A)) if A > 0 else 0.
    # Retreat one representable step from an active feasibility boundary.
    if t > 0 and t == t_max and t_max < 1:
        t = float(np.nextafter(t, 0.))
    ledger["projections"] += 1
    return project_capped_simplex((t*x).reshape(K, P)).reshape(-1)


def _solve_gene(operators, config, deadline, ledger):
    K, P = operators.K, operators.P
    D = K*P
    active_G = operators.G[operators.nonempty].reshape(-1, D, D)
    active_b = operators.b[operators.nonempty].reshape(-1, D)
    Q0 = operators.canonical_G + config.ridge*np.eye(D)
    c0 = operators.canonical_b
    x, best = np.zeros(D), np.zeros(D)
    nu = np.zeros(len(active_b))
    upper, lower = 0., None
    report = dict(gene_id=operators.gene_id, status="MAX_STEPS", strict=False,
        nonempty_constraints=len(active_b), outer_steps=0, inner_steps=0,
        numerical_upper_bound=0., numerical_lower_bound=None, numerical_gap=None,
        gap_classification="NUMERICAL_DIAGNOSTIC", rigorous_optimizer_gap=False,
        lower_bound_above_upper=False, projected_gradient_residual=None,
        gram_policy="SYMMETRIZED_OUTER_PRODUCTS_NO_DIAGONAL_REPAIR",
        psd_roundoff_bound="UNBOUNDED_BINARY64_DIAGNOSTIC_ONLY",
        psd_arithmetic_tolerance=None, diagonal_repair=0.)
    for outer in range(config.outer_steps):
        deadline_check(deadline)
        Q = Q0 + np.einsum("a,aij->ij", nu, active_G, optimize=False)
        c = c0 + nu @ active_b
        ledger["lagrangian_matrix_combinations"] += 1
        ledger["lagrangian_alignment_combinations"] += 1
        trace = float(np.trace(Q))
        if not np.isfinite(Q).all() or not np.isfinite(c).all() or not math.isfinite(trace) or trace <= 0:
            report["status"] = "NUMERICAL_FAILURE"
            break
        for _ in range(config.inner_steps):
            deadline_check(deadline)
            ledger["quadratic_inner_attempts"] += 1
            ledger["dense_matrix_vector_products"] += 1
            gradient = 2*(Q @ x)-2*c
            if not np.isfinite(gradient).all():
                report["status"] = "NUMERICAL_FAILURE"
                break
            proposed = project_capped_simplex((x-gradient/(2*trace)).reshape(K, P)).reshape(-1)
            ledger["projections"] += 1
            residual = float(np.linalg.norm(proposed-x))
            if not math.isfinite(residual):
                report["status"] = "NUMERICAL_FAILURE"
                break
            report["projected_gradient_residual"] = residual
            x = proposed
            ledger["quadratic_inner_steps"] += 1
            report["inner_steps"] += 1
        if report["status"] == "NUMERICAL_FAILURE":
            break
        bound = weak_affine_lower_bound(Q, c, x, K=K, P=P)
        ledger["dense_matrix_vector_products"] += 2
        ledger["quadratic_forms"] += 1
        ledger["alignment_dot_products"] += 1
        ledger["affine_dot_products"] += 1
        ledger["weak_affine_bounds"] += 1
        if not math.isfinite(bound):
            report["status"] = "NUMERICAL_FAILURE"
            break
        lower = bound if lower is None else max(lower, bound)
        candidate = _ray_candidate(x, active_G, active_b, Q0, c0, K, P, ledger)
        excess = _values(active_G, active_b, candidate, ledger)
        objective = float(candidate @ (Q0 @ candidate)-2*c0 @ candidate)
        ledger["dense_matrix_vector_products"] += 1
        ledger["quadratic_forms"] += 1
        ledger["alignment_dot_products"] += 1
        ledger["candidate_checks"] += 1
        if (np.isfinite(excess).all() and math.isfinite(objective)
                and np.all(excess <= 0) and objective < upper):
            best, upper = candidate.copy(), objective
            ledger["incumbent_updates"] += 1
        report["outer_steps"] = outer+1
        if lower > upper:
            report.update(status="NUMERICAL_BOUND_FAILURE", lower_bound_above_upper=True)
            break
        gap = upper-lower
        if gap <= config.gap_tolerance:
            report["status"] = "NUMERICAL_GAP_TOLERANCE"
            break
        dual_excess = _values(active_G, active_b, x, ledger)
        nu = np.maximum(0., nu + (config.dual_step/math.sqrt(outer+1))*dual_excess)
        ledger["dual_updates"] += 1
        if not np.isfinite(nu).all():
            report["status"] = "NUMERICAL_FAILURE"
            break
    report.update(numerical_upper_bound=upper, numerical_lower_bound=lower,
                  numerical_gap=None if lower is None or lower > upper else upper-lower,
                  nonzero_coefficients=int(np.count_nonzero(best)))
    deadline_check(deadline)
    return best.reshape(K, P), report


class CoefficientFit:
    """Owned candidate coefficients; strict native rescoring is a separate step."""
    def __init__(self, coefficients, report):
        self._coefficients = owned_array(coefficients, ndim=3)
        self._report = clean_metadata(report)

    @property
    def coefficients(self):
        return self._coefficients.copy()

    @property
    def report(self):
        return json.loads(canonical(self._report))


def fit_coefficients(cases, *, scale_squared, config, deadline=math.inf):
    """Run the declared finite gene-wise QCQP search, keeping zero throughout.

    MAX_STEPS is a completed finite search with unresolved optimization accuracy.
    No returned binary64 bound is a rigorous optimizer certificate.  Timeout
    raises, so an interrupted search is never mistaken for a completed pipeline.
    """
    if type(config) is not SolverConfig:
        raise TypeError("Exact SolverConfig required")
    started = time.monotonic()
    scale_squared = _positive_scalar(scale_squared, "scale_squared")
    bundle = _snapshot_cases(cases, deadline=deadline)
    K, P, G = bundle.shape
    coefficients = np.zeros((K, P, G), dtype=np.float64)
    ledger = dict(gene_operator_builds=0, design_rows=0, gram_products=0,
        alignment_products=0, dense_matrix_vector_products=0, quadratic_forms=0,
        alignment_dot_products=0, affine_dot_products=0,
        lagrangian_matrix_combinations=0, lagrangian_alignment_combinations=0,
        quadratic_inner_attempts=0, quadratic_inner_steps=0,
        projections=0, weak_affine_bounds=0, ray_repairs=0, candidate_checks=0,
        dual_updates=0, incumbent_updates=0, negative_ray_quadratics=0)
    per_gene = []
    for g, gene in enumerate(bundle.gene_ids):
        deadline_check(deadline)
        observed_entries = sum(int(c.observed[:, g].sum()) for c in bundle.cases)
        if not P or not observed_entries:
            per_gene.append(dict(gene_id=gene,
                status="EMPTY_REFERENCE_STRUCTURAL_ZERO" if not P else "UNOBSERVED_GENE_STRUCTURAL_ZERO",
                observed_entries=observed_entries, strict=False,
                gap_classification="STRUCTURAL_ZERO_NO_NUMERICAL_SOLVE"))
            continue
        try:
            operators = _gene_operators(bundle, g, scale_squared, deadline)
            ledger["gene_operator_builds"] += 1
            ledger["design_rows"] += operators.design_rows
            pairs = sum(int(np.any(c.observed[:, g])) for c in bundle.cases)*len(bundle.scenario_ids)
            ledger["gram_products"] += pairs
            ledger["alignment_products"] += pairs
            weights, report = _solve_gene(operators, config, deadline, ledger)
            coefficients[:, :, g] = weights
            report["observed_entries"] = observed_entries
            per_gene.append(report)
            # operators is overwritten per gene: no full-G collection exists.
            del operators
        except (FloatingPointError, OverflowError) as error:
            per_gene.append(dict(gene_id=gene, status="NUMERICAL_FAILURE_STRUCTURAL_ZERO",
                observed_entries=observed_entries, strict=False,
                failure_type=type(error).__name__,
                gap_classification="UNRESOLVED_NUMERICAL_FAILURE"))
    coefficients = coefficient_array(coefficients, K, P, G, strict=True)
    statuses = [item["status"] for item in per_gene]
    if any("FAILURE" in status for status in statuses):
        status = "NUMERICAL_UNCERTAINTY"
    elif "MAX_STEPS" in statuses:
        status = "MAX_STEPS"
    elif any(status == "NUMERICAL_GAP_TOLERANCE" for status in statuses):
        status = "NUMERICAL_GAP_TOLERANCE"
    else:
        status = "STRUCTURAL_ZERO"
    deadline_check(deadline)
    report = dict(schema="virtualst.native_envelope.coefficient_fit.v001", status=status,
        strict=False, strict_rescore_required=True, finite_search_completed=True,
        optimization_certified=False, gap_classification="NUMERICAL_DIAGNOSTIC",
        objective="CANONICAL_USABLE_PATIENT_AVERAGE_EXCESS_PLUS_RIDGE",
        constraints="EVERY_NONEMPTY_PATIENT_GENE_SCENARIO_EXCESS_NONPOSITIVE",
        scale_squared=scale_squared, ridge=config.ridge,
        patient_n_obs=[dict(patient_id=p, n_obs=n) for p, n in
                       zip(bundle.patient_ids, bundle.patient_n_obs)],
        canonical_average_patients=list(bundle.usable_patient_ids),
        per_gene=per_gene, coefficients=array_identity(coefficients), costs=ledger,
        elapsed_seconds=time.monotonic()-started,
        storage="GENE_STREAMED_Q_S_D_D; BOUNDED_CALIBRATION_PREDICTION_INPUTS",
        scientific_validation=False)
    result = CoefficientFit(coefficients, report)
    deadline_check(deadline)
    return result
