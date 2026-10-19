"""Exact finite calibration rescoring of the *actual* native float forward.

Fractions certify stored binary64 means, targets, scales and coefficients.  They
do not certify the optimizer lower bound, unseen patients, or an ideal real
arithmetic mixture different from ``mix_native``.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math

import numpy as np

from .contracts import (
    CalibrationCase, MIXTURE_RECIPE, array_identity, canonical, clean_metadata,
    coefficient_array, deadline_check, identity, mix_native, owned_array,
)


def _positive_scalar(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Positive finite " + name + " required")
    return float(value)


def _checked_deadline(deadline):
    if type(deadline) not in (int, float) or math.isnan(deadline) or deadline == -math.inf:
        raise ValueError("Monotonic deadline or positive infinity required")
    deadline_check(deadline)
    return deadline


@dataclass(frozen=True)
class _CaseSnapshot:
    case_id: str
    patient_id: str
    direct: np.ndarray
    branches: np.ndarray
    basis: np.ndarray
    counts: np.ndarray
    observed: np.ndarray
    source_identity: str


@dataclass(frozen=True)
class _CalibrationSnapshot:
    cases: tuple
    patient_ids: tuple
    patient_n_obs: tuple
    scenario_ids: tuple
    gene_ids: tuple
    reference_ids: tuple
    K: int

    @property
    def shape(self):
        return self.K, len(self.reference_ids), len(self.gene_ids)

    @property
    def usable_patient_ids(self):
        return tuple(p for p, n in zip(self.patient_ids, self.patient_n_obs) if n)


def _snapshot_cases(cases, *, deadline=math.inf):
    """Snapshot public copies once; never borrow a CalibrationCase's arrays."""
    _checked_deadline(deadline)
    cases = tuple(cases)
    if not cases or any(type(case) is not CalibrationCase for case in cases):
        raise ValueError("Nonempty exact CalibrationCase sequence required")
    first = cases[0]
    axes = (tuple(first.scenario_ids), tuple(first.gene_ids), tuple(first.reference_ids))
    rows, seen = [], set()
    n_obs = {}
    K = None
    for case in cases:
        deadline_check(deadline)
        if case.case_id in seen:
            raise ValueError("Calibration case IDs must be unique")
        seen.add(case.case_id)
        if (tuple(case.scenario_ids), tuple(case.gene_ids), tuple(case.reference_ids)) != axes:
            raise ValueError("Calibration scenario/gene/reference axes disagree")
        values = case.snapshot()
        for array in values.values():
            array.flags.writeable = False
        this_K = values["basis"].shape[1]
        if K is None:
            K = this_K
        elif K != this_K:
            raise ValueError("Calibration basis axes disagree")
        # The identity is of precisely these owned snapshots, including masked
        # values; later mutations of caller objects do not affect this operation.
        source_id = identity(dict(case_id=case.case_id, patient_id=case.patient_id,
            scenarios=list(axes[0]), genes=list(axes[1]), references=list(axes[2]),
            arrays={key: array_identity(value) for key, value in values.items()}))
        rows.append(_CaseSnapshot(case.case_id, case.patient_id,
            source_identity=source_id, **values))
        n_obs[case.patient_id] = n_obs.get(case.patient_id, 0) + int(values["observed"].sum())
    patient_ids = tuple(sorted(n_obs))
    deadline_check(deadline)
    return _CalibrationSnapshot(tuple(rows), patient_ids,
        tuple(n_obs[p] for p in patient_ids), *axes, K)


def _fraction(value):
    return Fraction.from_float(float(value))


def _fraction_record(value):
    try:
        approximation = float(value)
    except OverflowError:
        approximation = None
    if approximation is not None and not math.isfinite(approximation):
        approximation = None
    return dict(numerator=str(value.numerator), denominator=str(value.denominator),
                approximation=approximation)


def _base_report(bundle, coefficients, scale_squared, ridge):
    return dict(schema="virtualst.native_envelope.certificate.v001",
        strict=False, status="UNRESCORED", complete=False,
        recipe=MIXTURE_RECIPE,
        arithmetic="EXACT_FRACTION_FROM_ACTUAL_BINARY64_FORWARD",
        scope="FINITE_FITTING_CALIBRATION_PATIENT_GENE_SCENARIO_ONLY",
        optimizer_gap="NOT_CERTIFIED_BY_THIS_RESCORE",
        coefficients=array_identity(coefficients),
        scale_squared=scale_squared, ridge=ridge,
        inputs=[dict(case_id=c.case_id, patient_id=c.patient_id,
                     snapshot_identity=c.source_identity) for c in bundle.cases],
        patient_n_obs=[dict(patient_id=p, n_obs=n) for p, n in
                       zip(bundle.patient_ids, bundle.patient_n_obs)],
        canonical_average_patients=list(bundle.usable_patient_ids),
        scenario_ids=list(bundle.scenario_ids), per_gene=[],
        costs=dict(native_forward_calls=0, native_output_entries=0,
                   exact_observed_entry_differences=0, exact_coefficient_squares=0))


def _certify_snapshot(bundle, coefficients, *, scale_squared, ridge, deadline):
    deadline_check(deadline)
    K, P, G = bundle.shape
    # This initial check rejects negative/nonfinite/substantively excessive rows.
    # A roundoff-size overshoot is still rejected as a *strict* simplex below.
    values = coefficient_array(coefficients, K, P, G, strict=False)
    report = _base_report(bundle, values, scale_squared, ridge)
    exact_rows = True
    for k in range(K):
        deadline_check(deadline)
        for g in range(G):
            exact_rows = exact_rows and sum((_fraction(x) for x in values[k, :, g]), Fraction(0)) <= 1
    report["exact_stored_simplex"] = exact_rows
    if not exact_rows:
        report.update(status="EXACT_SIMPLEX_VIOLATION", complete=True)
        return clean_metadata(report)

    usable = bundle.usable_patient_ids
    observed_gene_counts = np.zeros(G, dtype=np.int64)
    for case in bundle.cases:
        observed_gene_counts += case.observed.sum(axis=0)
    if not np.any(values):
        # mix_native has an explicit zero-correction return of direct.copy().
        # Hence every exact entry risk difference and every regularizer is 0.
        report["per_gene"] = [dict(gene_id=gene, observed_entries=int(observed_gene_counts[g]),
            strict=True, structural_zero=True, maximum_excess=_fraction_record(Fraction(0)),
            canonical_penalized_objective=_fraction_record(Fraction(0)))
            for g, gene in enumerate(bundle.gene_ids)]
        deadline_check(deadline)
        report.update(strict=True, status="STRICT_STRUCTURAL_ZERO", complete=True,
                      forward_outputs_materialized=False)
        return clean_metadata(report)

    # Each full native output is evaluated once with exactly the deployment
    # recipe.  These bounded prototype outputs are temporary calibration state;
    # none is attached to the predictor.  No Gram surrogate decides feasibility.
    forwards = []
    for case in bundle.cases:
        outputs = []
        for v in range(len(bundle.scenario_ids)):
            deadline_check(deadline)
            output = mix_native(case.direct, case.branches[v], case.basis, values)
            outputs.append(output)
            report["costs"]["native_forward_calls"] += 1
            report["costs"]["native_output_entries"] += int(output.size)
        forwards.append(tuple(outputs))
    report["forward_outputs_materialized"] = True
    denominators = {p: n for p, n in zip(bundle.patient_ids, bundle.patient_n_obs) if n}
    scale = _fraction(scale_squared)
    penalty = _fraction(ridge)
    strict = True
    for g, gene in enumerate(bundle.gene_ids):
        deadline_check(deadline)
        # Scalar exact sums are streamed by gene.  All cases for a patient use
        # that patient's SAME all-gene, all-case observed-entry denominator.
        sums = {p: [Fraction(0) for _ in bundle.scenario_ids] for p in usable}
        gene_nonempty = {p: False for p in usable}
        for case, outputs in zip(bundle.cases, forwards):
            if case.patient_id not in denominators:
                continue
            indices = np.flatnonzero(case.observed[:, g])
            if not len(indices):
                continue
            gene_nonempty[case.patient_id] = True
            for row in indices:
                deadline_check(deadline)
                y, d = _fraction(case.counts[row, g]), _fraction(case.direct[row, g])
                for v, output in enumerate(outputs):
                    m = _fraction(output[row, g])
                    sums[case.patient_id][v] += (m-y)**2 - (d-y)**2
                    report["costs"]["exact_observed_entry_differences"] += 1
        terms = [(p, v, sums[p][v] / (denominators[p]*scale))
                 for p in usable if gene_nonempty[p]
                 for v in range(len(bundle.scenario_ids))]
        worst = max(terms, key=lambda term: term[2]) if terms else (None, None, Fraction(0))
        canonical_sum = sum((sums[p][0] / (denominators[p]*scale) for p in usable), Fraction(0))
        canonical = canonical_sum / len(usable) if usable else Fraction(0)
        norm = sum((_fraction(x)**2 for x in values[:, :, g].flat), Fraction(0))
        report["costs"]["exact_coefficient_squares"] += K*P
        objective = canonical + penalty*norm
        # A completely missing gene has the prospective coefficient-zero rule,
        # even if no empirical risk constraint is available for it.
        missing_zero = bool(observed_gene_counts[g]) or not np.any(values[:, :, g])
        gene_strict = worst[2] <= 0 and objective <= 0 and missing_zero
        strict = strict and gene_strict
        report["per_gene"].append(dict(gene_id=gene,
            observed_entries=int(observed_gene_counts[g]), nonempty_constraints=len(terms),
            strict=gene_strict, missing_gene_zero=missing_zero,
            maximum_excess=_fraction_record(worst[2]),
            worst_patient_id=worst[0],
            worst_scenario_id=None if worst[1] is None else bundle.scenario_ids[worst[1]],
            canonical_penalized_objective=_fraction_record(objective)))
    deadline_check(deadline)
    report.update(strict=bool(strict), complete=True,
                  status="STRICT_EMPIRICAL_CERTIFICATE" if strict else "STRICT_UNSAFE")
    return clean_metadata(report)


def certify_coefficients(cases, coefficients, *, scale_squared, ridge, deadline=math.inf):
    """Return a JSON strict certificate; deadlines raise, invalid arrays reject.

    A positive risk difference of even one exact binary64 fraction fails.  No
    numerical tolerance is promoted to strict empirical no-harm.
    """
    scale_squared = _positive_scalar(scale_squared, "scale_squared")
    ridge = _positive_scalar(ridge, "ridge")
    bundle = _snapshot_cases(cases, deadline=deadline)
    report = _certify_snapshot(bundle, coefficients, scale_squared=scale_squared,
                              ridge=ridge, deadline=deadline)
    deadline_check(deadline)
    return report


class CertificateResult:
    """Owned final coefficient tensor and a detached JSON rescore report."""
    def __init__(self, coefficients, report):
        self._coefficients = owned_array(coefficients, ndim=3)
        self._report = clean_metadata(report)

    @property
    def coefficients(self):
        return self._coefficients.copy()

    @property
    def report(self):
        return json.loads(canonical(self._report))


def repair_and_certify(cases, coefficients, *, scale_squared, ridge,
                       max_shrinks=8, deadline=math.inf):
    """Try finite power-of-two ray shrinks, then retain structural zero.

    Every accepted nonzero candidate is rescored from actual float outputs.
    Exhausted time raises; it is never relabelled as completed structural zero.
    """
    if type(max_shrinks) is not int or max_shrinks < 0:
        raise ValueError("Prospective nonnegative finite shrink budget required")
    scale_squared = _positive_scalar(scale_squared, "scale_squared")
    ridge = _positive_scalar(ridge, "ridge")
    bundle = _snapshot_cases(cases, deadline=deadline)
    values = coefficient_array(coefficients, *bundle.shape, strict=False)
    attempts, summaries = 0, []
    totals = dict(native_forward_calls=0, native_output_entries=0,
                  exact_observed_entry_differences=0, exact_coefficient_squares=0)
    candidate = values.copy()
    for shrink in range(max_shrinks+1):
        report = _certify_snapshot(bundle, candidate, scale_squared=scale_squared,
                                  ridge=ridge, deadline=deadline)
        attempts += 1
        for key in totals:
            totals[key] += report["costs"][key]
        summaries.append(dict(shrinks=shrink, strict=report["strict"], status=report["status"]))
        if report["strict"]:
            report.update(repair=dict(attempts=attempts, ray_shrinks=shrink,
                structural_zero_fallback=False, history=summaries), total_rescore_costs=totals)
            result = CertificateResult(candidate, report)
            deadline_check(deadline)
            return result
        if shrink < max_shrinks:
            candidate = candidate * .5
    deadline_check(deadline)
    candidate = np.zeros(bundle.shape, dtype=np.float64)
    report = _certify_snapshot(bundle, candidate, scale_squared=scale_squared,
                              ridge=ridge, deadline=deadline)
    attempts += 1
    report.update(repair=dict(attempts=attempts, ray_shrinks=max_shrinks,
        structural_zero_fallback=True, history=summaries), total_rescore_costs=totals)
    result = CertificateResult(candidate, report)
    deadline_check(deadline)
    return result
