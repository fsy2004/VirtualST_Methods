"""Transparent same-reference NNLS completion and reference-only panel control.

This is not PERSIST, an official reproduction, or a scientific result. The
completion input is predicted anchor means; the panel selector instead consumes
legal UNPAIRED reference RNA on fixed validation rows. Neither accepts H&E,
paired query labels or target library totals. Reference splitting, dictionary
fitting and initialization ancestry must be enforced by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import nnls

from .mean_bridge import ReferenceMeanDictionary


class UnsupportedReferenceQuery(ValueError):
    pass


class CompletionBudgetExceeded(RuntimeError):
    pass


def _ids(values: Sequence[str], name: str, unique: bool = True) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(name + ' must be an ID sequence')
    values = tuple(values)
    if not values or any(not isinstance(x, str) or not x or x != x.strip() for x in values):
        raise ValueError(name + ' must contain nonempty trimmed IDs')
    if unique and len(set(values)) != len(values):
        raise ValueError(name + ' must be unique')
    return values


def _mask_and_values(values, mask, shape: tuple[int, int], name: str):
    values = np.asarray(values, float)
    mask = np.asarray(mask)
    if values.shape != shape or mask.shape != shape or mask.dtype != bool:
        raise ValueError(name + ' values and boolean mask must have shape ' + str(shape))
    if not np.isfinite(values[mask]).all() or (values[mask] < 0).any():
        raise ValueError(name + ' observed values must be finite and nonnegative')
    return values, mask


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def _freeze(value):
    array = np.ascontiguousarray(value, dtype=float)
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


@dataclass(frozen=True)
class ReferenceSupport:
    rank: int
    query_supported: bool
    rowspace_residual: float
    singular_values: tuple[float, ...]


def reference_support(anchor_rows, query_rows, *, rank_rtol=1e-10) -> ReferenceSupport:
    """Authoritative v002 dictionary-mean support diagnostic, including tiny rows.

    Future bridge/completion callers should pass dictionary.rows(A),
    dictionary.rows(Q) here instead of the frozen v001 dictionary_query_support
    helper, whose raw query norm can underflow. Overlaps/repeated Q are allowed.
    This numerical support test does not establish transport or second moments.
    """
    a, q = np.asarray(anchor_rows, float), np.asarray(query_rows, float)
    if (a.ndim != 2 or q.ndim != 2 or not a.size or not q.size or a.shape[1] != q.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(q).all()):
        raise ValueError('Finite nonempty compatible reference rows required')
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError('rank_rtol must be in (0,1)')
    a_scale, q_scale = float(np.max(np.abs(a))), float(np.max(np.abs(q)))
    # Raw Frobenius norms can underflow to zero for finite 1e-200 rows. Infer
    # support using a scale-free row basis, never "zero norm => zero query".
    scaled_a = a / a_scale if a_scale else a
    _, scaled_singular, rows = np.linalg.svd(scaled_a, full_matrices=False)
    keep = scaled_singular > rank_rtol * scaled_singular[0]
    basis = rows[keep]
    if q_scale:
        scaled_q = q / q_scale
        residual = scaled_q - (scaled_q @ basis.T) @ basis
        relative = float(np.linalg.norm(residual) / np.linalg.norm(scaled_q))
    else:
        relative = 0.  # Exactly zero entries, not an underflowed norm.
    with np.errstate(over='ignore', invalid='ignore'):
        singular = scaled_singular * a_scale
    if not np.isfinite(relative) or not np.isfinite(singular).all():
        raise ArithmeticError('Nonfinite reference support calculation')
    return ReferenceSupport(int(keep.sum()),
                            relative <= rank_rtol, relative,
                            tuple(float(x) for x in singular))


@dataclass(frozen=True, eq=False)
class CompletionResult:
    coefficients: np.ndarray
    query_means: np.ndarray
    residual_norms: np.ndarray
    support: tuple[ReferenceSupport, ...]
    maxiter_per_row: int

    def __post_init__(self):
        for name in ('coefficients', 'query_means', 'residual_norms'):
            object.__setattr__(self, name, _freeze(getattr(self, name)))


def complete_anchor_means(dictionary: ReferenceMeanDictionary, anchor_ids: Sequence[str],
        predicted_anchor_means, query_ids: Sequence[str], *, observed_mask=None,
        require_supported: bool = True, rank_rtol: float = 1e-10,
        maxiter: int | None = None) -> CompletionResult:
    """Solve min_{z>=0} ||B_A z - predicted_anchor_mean||_2 for each row.

    Each row uses exactly its observed anchors. Unobserved entries may be NaN.
    An entirely missing row fails; no zero imputation or implicit prior is used.
    Rank-deficient predictions may be returned with require_supported=False,
    but their unsupported query components remain reference-dependent choices.
    Nonnegative zeros are legal outputs; no hidden epsilon is added.
    """
    if not isinstance(dictionary, ReferenceMeanDictionary):
        raise TypeError('dictionary must be ReferenceMeanDictionary')
    anchors, queries = _ids(anchor_ids, 'anchor_ids'), _ids(query_ids, 'query_ids', False)
    a, q = dictionary.rows(anchors), dictionary.rows(queries)
    values = np.asarray(predicted_anchor_means, float)
    if values.ndim != 2 or not values.shape[0] or values.shape[1] != len(anchors):
        raise ValueError('predicted anchor means must have shape N x A')
    mask = np.ones(values.shape, bool) if observed_mask is None else observed_mask
    values, mask = _mask_and_values(values, mask, values.shape, 'predicted anchor')
    iterations = 3 * dictionary.n_programs if maxiter is None else _positive_integer(maxiter, 'maxiter')
    if not isinstance(require_supported, (bool, np.bool_)):
        raise ValueError('require_supported must be boolean')
    coefficients, residuals, reports = [], [], []
    for row in range(len(values)):
        selected = mask[row]
        if not selected.any():
            raise ValueError('No observed anchors in row ' + str(row))
        current = a[selected]
        report = reference_support(current, q, rank_rtol=rank_rtol)
        if require_supported and not report.query_supported:
            raise UnsupportedReferenceQuery('Query not supported by anchors in row ' + str(row))
        # A positive scalar applied jointly to A and b preserves the NNLS
        # minimizer. Normalize the dictionary block before SciPy's arithmetic
        # so tiny finite entries do not make its quadratic products vanish.
        scale = float(np.max(np.abs(current)))
        if scale == 0:
            raise ArithmeticError('Selected dictionary block is exactly zero')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            scaled_values = values[row, selected] / scale
        if not np.isfinite(scaled_values).all():
            raise ArithmeticError('Scaled NNLS inputs exceed the finite numerical domain')
        coef, _ = nnls(current / scale, scaled_values, maxiter=iterations)
        with np.errstate(over='ignore', invalid='ignore'):
            difference = current @ coef - values[row, selected]
            residual_scale = float(np.max(np.abs(difference)))
            residual = 0. if residual_scale == 0 else float(residual_scale * np.linalg.norm(difference / residual_scale))
        if not np.isfinite(coef).all() or (coef < 0).any() or not np.isfinite(residual):
            raise ArithmeticError('NNLS left the finite nonnegative domain')
        coefficients.append(coef)
        residuals.append(residual)
        reports.append(report)
    coefficients = np.asarray(coefficients)
    with np.errstate(over='ignore', invalid='ignore'):
        predicted = coefficients @ q.T
    if not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ArithmeticError('Nonfinite reference completion')
    return CompletionResult(coefficients, predicted, np.asarray(residuals), tuple(reports), iterations)


def masked_count_mean_score(predicted_means, counts, observed_mask, support_weights) -> float:
    """One fixed observed-Q mean score; zero mean with positive count has +inf risk.

    The denominator is fixed weighted observed target cells, independent of panel.
    Sampling-Poisson truth is not asserted. A negative score is possible because
    mean-independent constants are omitted. Missing cells are never zero-imputed.
    """
    means = np.asarray(predicted_means, float)
    if means.ndim != 2 or not means.size or not np.isfinite(means).all() or (means < 0).any():
        raise ValueError('Predicted means must be finite and nonnegative')
    y, mask = _mask_and_values(counts, observed_mask, means.shape, 'query')
    weights = np.asarray(support_weights, float)
    if weights.shape != (len(means),) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid source/support weights')
    if not np.isclose(weights.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError('Source/support weights must sum to one')
    effective = mask & (weights[:, None] > 0)
    denominator = float(np.sum(weights[:, None] * effective))
    if denominator <= 0:
        raise ValueError('No observed weighted query targets')
    if ((means == 0) & effective & (np.where(effective, y, 0.) > 0)).any():
        return float('inf')
    terms = np.zeros_like(means)
    positive = effective & (means > 0)
    with np.errstate(over='ignore', invalid='ignore'):
        terms[positive] = means[positive] - y[positive] * np.log(means[positive])
        score = float(np.sum(weights[:, None] * terms) / denominator)
    if not np.isfinite(score):
        raise ArithmeticError('Count score exceeds finite numerical domain')
    return score


@dataclass(frozen=True)
class ReferencePanelStep:
    selected: str
    scores: tuple[tuple[str, float], ...]
    selected_score: float
    fallback_rows: int
    unsupported_rows: int


@dataclass(frozen=True)
class ReferencePanelResult:
    selected_ids: tuple[str, ...]
    baseline_score: float
    steps: tuple[ReferencePanelStep, ...]
    nnls_calls: int
    reference_boundary: str


def greedy_reference_panel(dictionary: ReferenceMeanDictionary,
        candidate_ids: Sequence[str], query_ids: Sequence[str],
        reference_anchor_counts, anchor_mask, reference_query_counts, query_mask,
        support_weights, fallback_query_means, *, budget: int, reference_boundary: str,
        maxiter: int | None = None, rank_rtol: float = 1e-10,
        max_nnls_calls: int = 1000000) -> ReferencePanelResult:
    """Reference-only, fixed-Q validation-score greedy control; NOT PERSIST.

    All candidates can be chosen freely; no eight-gene candidate seed is forced.
    Rank-deficient early panels use the explicit NNLS choice, with support flags.
    A row with no acquired reference anchor uses the PROVIDED training-reference
    query constant. It is never dropped from the fixed target mask/denominator.
    Solver failures propagate and are not converted into fallback predictions.
    Even a worsening best addition is retained to reach the declared fixed budget.
    The caller must fit B and fallback on legal reference-training material and
    declare the separate reference-validation rows used here; this API cannot
    certify source identities. No paired Q/H inputs are used by this algorithm.
    """
    if not isinstance(dictionary, ReferenceMeanDictionary):
        raise TypeError('dictionary must be ReferenceMeanDictionary')
    candidates, queries = _ids(candidate_ids, 'candidate_ids'), _ids(query_ids, 'query_ids')
    if set(candidates) & set(queries):
        raise ValueError('Fixed queries and eligible anchors must be disjoint')
    dictionary.rows(candidates); dictionary.rows(queries)
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError('rank_rtol must be in (0,1)')
    if maxiter is not None:
        _positive_integer(maxiter, 'maxiter')
    budget = _positive_integer(budget, 'budget')
    calls_cap = _positive_integer(max_nnls_calls, 'max_nnls_calls')
    if budget > len(candidates):
        raise ValueError('Budget exceeds eligible distinct genes')
    if not isinstance(reference_boundary, str) or not reference_boundary.strip():
        raise ValueError('Reference training/validation boundary must be declared')
    anchors = np.asarray(reference_anchor_counts, float)
    if anchors.ndim != 2 or not anchors.shape[0] or anchors.shape[1] != len(candidates):
        raise ValueError('Reference anchors must have shape N x candidate genes')
    anchors, available = _mask_and_values(anchors, anchor_mask, anchors.shape, 'reference anchor')
    fallback = np.asarray(fallback_query_means, float)
    shape = (len(anchors), len(queries))
    if fallback.shape != shape:
        raise ValueError('Explicit fallback means must have shape N x Q')
    if not np.all(fallback == fallback[0]):
        raise ValueError('Fallback must be one fixed reference-training query constant, repeated across rows')
    # Validate the fixed query mask/weights/fallback before any candidate handling.
    baseline = masked_count_mean_score(fallback, reference_query_counts, query_mask, support_weights)
    selected, steps, calls = [], [], 0
    for _ in range(budget):
        details = []
        for gene in sorted(set(candidates) - set(selected)):
            panel = selected + [gene]
            columns = [candidates.index(x) for x in panel]
            observed = available[:, columns]
            have_anchors = observed.any(axis=1)
            needed = int(have_anchors.sum())
            if calls + needed > calls_cap:
                raise CompletionBudgetExceeded('Reference selector NNLS call cap exhausted')
            predictions = fallback.copy()
            unsupported = 0
            if needed:
                result = complete_anchor_means(dictionary, panel, anchors[have_anchors][:, columns], queries,
                    observed_mask=observed[have_anchors], require_supported=False,
                    maxiter=maxiter, rank_rtol=rank_rtol)
                calls += needed
                predictions[have_anchors] = result.query_means
                unsupported = sum(not r.query_supported for r in result.support)
            score = masked_count_mean_score(predictions, reference_query_counts, query_mask, support_weights)
            details.append((gene, score, int((~have_anchors).sum()), unsupported))
        best = min(details, key=lambda item: (item[1], item[0]))
        if not np.isfinite(best[1]):
            raise ArithmeticError('No finite reference-panel candidate score at this budget step')
        selected.append(best[0])
        steps.append(ReferencePanelStep(best[0], tuple((g, s) for g, s, _, _ in details),
                                       best[1], best[2], best[3]))
    return ReferencePanelResult(tuple(selected), baseline, tuple(steps), calls, reference_boundary)
