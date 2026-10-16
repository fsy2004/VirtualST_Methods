"""Finite deterministic anchor-only head fitting for constructed method work.

Defaults implement the declared full-batch Armijo rule, not a convergence or
global-optimum guarantee: alpha starts at 1 EACH accepted-step search, c=1e-4,
at most 50 halvings (51 trial points), at most 100 accepted steps, and stopping
when ||grad||_F/(1+|loss|)<=1e-6. Caps may be reduced, never silently expanded.
No query labels, paired full-panel totals, hidden warm starts, ridge or clipping
are accepted. The caller owns reference ancestry and the fit-only feature boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from .mean_bridge import (
    AnchorLossResult, MeanBridge, PositiveImageCoefficientHead, ReferenceMeanDictionary,
)


def _bounded_integer(value, name: str, lower: int, upper: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return int(value)


@dataclass(frozen=True)
class ArmijoOptions:
    initial_step_size: float = 1.0
    armijo_c: float = 1e-4
    max_halvings: int = 50
    max_accepted_steps: int = 100
    relative_gradient_tolerance: float = 1e-6

    def __post_init__(self):
        for name in ("initial_step_size", "armijo_c", "relative_gradient_tolerance"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.armijo_c >= 1:
            raise ValueError("armijo_c must be less than one")
        object.__setattr__(self, "max_halvings",
            _bounded_integer(self.max_halvings, "max_halvings", 0, 50))
        object.__setattr__(self, "max_accepted_steps",
            _bounded_integer(self.max_accepted_steps, "max_accepted_steps", 0, 100))


def initialize_reference_head(n_programs: int, n_features: int,
        reference_coefficient: float, *, intercept_index: int,
        coefficient_floor: float = 1e-6, max_abs_logit: float = 60.) -> PositiveImageCoefficientHead:
    """Create the same reference-only numerical initializer for every panel.

    The caller supplies a positive scalar ALREADY derived from the legal unpaired
    reference and fixed gene catalogue. This function cannot inspect counts or
    verify that ancestry. It explicitly applies c=max(coefficient_floor,scalar),
    sets all nonintercept W entries to zero, and sets each intercept to
    softplus^-1(c). The intercept feature must be constant one. The floor concerns
    initialization only; it never clips predictions or fitting parameters.
    """
    k = _bounded_integer(n_programs, "n_programs", 1, np.iinfo(np.intp).max)
    d = _bounded_integer(n_features, "n_features", 1, np.iinfo(np.intp).max)
    index = _bounded_integer(intercept_index, "intercept_index", 0, d - 1)
    if np.ndim(reference_coefficient) != 0 or isinstance(reference_coefficient, (bool, np.bool_)):
        raise ValueError("reference_coefficient must be a positive scalar")
    coefficient, floor = float(reference_coefficient), float(coefficient_floor)
    if not np.isfinite(coefficient) or coefficient <= 0 or not np.isfinite(floor) or floor <= 0:
        raise ValueError("reference coefficient and initialization floor must be finite and positive")
    c = max(coefficient, floor)
    # Stable for both small positive c and large c; expm1(c) would overflow.
    intercept = c + np.log(-np.expm1(-c))
    weights = np.zeros((k, d), dtype=np.float64)
    weights[:, index] = intercept
    head = PositiveImageCoefficientHead(weights, max_abs_logit)
    if abs(intercept) > head.max_abs_logit:
        raise ValueError("reference initialization intercept exceeds declared logit range")
    return head


@dataclass(frozen=True, eq=False)
class TrainingTraceEntry:
    accepted_step: int
    loss: float
    gradient: np.ndarray
    gradient_norm: float
    relative_gradient_norm: float
    step_size: float | None
    halvings: int

    def __post_init__(self):
        value = np.ascontiguousarray(self.gradient, dtype=np.float64)
        frozen = np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)
        object.__setattr__(self, "gradient", frozen)


@dataclass(frozen=True, eq=False)
class AnchorFitResult:
    model: MeanBridge
    initial_head: PositiveImageCoefficientHead
    status: str
    accepted_steps: int
    halvings: int
    trial_evaluations: int
    trace: tuple[TrainingTraceEntry, ...]
    rejection_counts: Mapping[str, int]
    options: ArmijoOptions

    def __post_init__(self):
        object.__setattr__(self, "rejection_counts", MappingProxyType(dict(self.rejection_counts)))


def _trace_entry(evaluation: AnchorLossResult, accepted_step: int,
                 alpha: float | None, halvings: int) -> TrainingTraceEntry:
    gradient = evaluation.gradient
    scale = float(np.max(np.abs(gradient)))
    with np.errstate(over="ignore", invalid="ignore"):
        norm = 0. if scale == 0 else float(scale * np.sqrt(np.sum((gradient / scale) ** 2)))
    if not np.isfinite(norm):
        raise FloatingPointError("computed gradient norm exceeds finite numerical domain")
    relative = norm / (1. + abs(evaluation.loss))
    return TrainingTraceEntry(accepted_step, evaluation.loss, gradient, norm, relative,
                              alpha, halvings)


def _validated_trial_score(head, x, rows, safe_y, effective, weights) -> AnchorLossResult:
    """Numeric-only evaluation after the initial bridge validates all label inputs.

    Same analytic responsibility form as the pinned mean_bridge implementation;
    masks/weights/labels are fixed defensive copies and are not reinterpreted.
    Only FloatingPointError from this computed trial is a backtracking rejection.
    """
    _, beta, derivative = head._state(x)
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        means = beta @ rows.T
        if not np.all(np.isfinite(means)) or np.any(means <= 0):
            raise FloatingPointError("trial count means leave positive finite support")
        score = np.where(effective, means - safe_y * np.log(means), 0.)
        loss = np.sum(weights[:, None] * score)
        component_mass = beta[:, None, :] * rows[None, :, :]
        responsibility = component_mass / means[:, :, None]
        expected_mass = np.sum(np.where(effective[:, :, None], component_mass, 0.), axis=1)
        observed_mass = np.einsum("na,nak->nk", safe_y, responsibility)
        d_logits = weights[:, None] * (derivative / beta) * (expected_mass - observed_mass)
        gradient = d_logits.T @ x
    if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("trial score/gradient leaves finite numerical domain")
    return AnchorLossResult(float(loss), gradient, means)


def fit_anchor_head(initial_model: MeanBridge, features, anchor_counts, mask,
        support_weights, *, options: ArmijoOptions | None = None) -> AnchorFitResult:
    """Fit a fresh copy of the EXPLICIT caller-supplied initial model.

    This low-level function honors its initial W exactly; it never retrieves a
    previous fit or resets W silently. Use refit_anchor_head for a final refit
    guaranteed to construct a fresh reference-only initializer. Initial malformed
    labels, weights, shapes, provenance/model contracts, or numerical states raise;
    they are not converted into line-search failure. Status is converged,
    max_steps, or line_search_exhausted. Trace includes the initial state. If the
    mathematically positive Armijo decrease rounds to zero and trial loss is
    unchanged, that unrepresentable decrease is a numerical-domain rejection.
    """
    if not isinstance(initial_model, MeanBridge):
        raise TypeError("initial_model must be MeanBridge")
    if options is None:
        options = ArmijoOptions()
    if not isinstance(options, ArmijoOptions):
        raise TypeError("options must be ArmijoOptions")
    x = np.array(features, dtype=np.float64, copy=True)
    counts = np.array(anchor_counts, dtype=np.float64, copy=True)
    observed = np.array(mask, copy=True)
    weights = np.array(support_weights, dtype=np.float64, copy=True)
    initial_head = PositiveImageCoefficientHead(initial_model.head.W, initial_model.head.max_abs_logit)
    current_model = MeanBridge(initial_model.dictionary, initial_head,
                               initial_model.anchor_ids, initial_model.fitting_boundary)
    # The sole label/shape/support validation happens before candidate handling.
    evaluation = current_model.anchor_loss_and_gradient(x, counts, observed, weights)
    rows = current_model.dictionary.rows(current_model.anchor_ids)
    effective = observed & (weights[:, None] > 0)
    safe_y = np.where(effective, counts, 0.)
    trace = [_trace_entry(evaluation, 0, None, 0)]
    accepted, total_halvings, trials = 0, 0, 0
    rejections = {name: 0 for name in
                  ("parameter_nonfinite", "logit_domain", "numeric_domain", "armijo")}

    def finish(status):
        return AnchorFitResult(current_model, initial_head, status, accepted,
            total_halvings, trials, tuple(trace), rejections, options)

    while True:
        if trace[-1].relative_gradient_norm <= options.relative_gradient_tolerance:
            return finish("converged")
        if accepted >= options.max_accepted_steps:
            return finish("max_steps")
        found = False
        # Restart alpha each step: no inherited line-search state across refits.
        for halving in range(options.max_halvings + 1):
            alpha = options.initial_step_size * .5 ** halving
            trials += 1
            with np.errstate(over="ignore", invalid="ignore"):
                trial_w = current_model.head.W - alpha * evaluation.gradient
                trial_logits = x @ trial_w.T
            candidate = candidate_entry = None
            if not np.all(np.isfinite(trial_w)):
                reason = "parameter_nonfinite"
            elif alpha <= 0 or np.array_equal(trial_w, current_model.head.W):
                # A rounded zero update is not a successful Armijo step merely
                # because the requested loss decrease also rounded to zero.
                reason = "numeric_domain"
            elif (not np.all(np.isfinite(trial_logits)) or
                  np.any(np.abs(trial_logits) > current_model.head.max_abs_logit)):
                reason = "logit_domain"
            else:
                trial_head = PositiveImageCoefficientHead(trial_w, current_model.head.max_abs_logit)
                try:
                    candidate = _validated_trial_score(trial_head, x, rows, safe_y, effective, weights)
                    candidate_entry = _trace_entry(candidate, accepted + 1, alpha, halving)
                except FloatingPointError:
                    reason = "numeric_domain"
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        bound = (evaluation.loss -
                            (options.armijo_c * alpha * np.float64(trace[-1].gradient_norm)) *
                            trace[-1].gradient_norm)
                    if candidate.loss == evaluation.loss:
                        reason = "numeric_domain"
                    elif candidate.loss <= bound:
                        current_model = MeanBridge(current_model.dictionary, trial_head,
                            current_model.anchor_ids, current_model.fitting_boundary)
                        evaluation = candidate
                        trace.append(candidate_entry)
                        accepted += 1
                        found = True
                        break
                    else:
                        reason = "armijo"
            rejections[reason] += 1
            if halving < options.max_halvings:
                total_halvings += 1
        if not found:
            return finish("line_search_exhausted")


def refit_anchor_head(dictionary: ReferenceMeanDictionary, anchor_ids: Sequence[str],
        fitting_boundary: str, features, anchor_counts, mask, support_weights, *,
        reference_coefficient: float, intercept_index: int,
        coefficient_floor: float = 1e-6, max_abs_logit: float = 60.,
        options: ArmijoOptions | None = None) -> AnchorFitResult:
    """Final-panel convenience API: always discard any provisional model state.

    No provisional model parameter is accepted. Dimensions/intercept are obtained
    from legal supplied H-only features; the constant coefficient scalar comes
    from the caller's reference-only calculation, never paired full-panel totals.
    """
    if not isinstance(dictionary, ReferenceMeanDictionary):
        raise TypeError("dictionary must be ReferenceMeanDictionary")
    x = np.array(features, dtype=np.float64, copy=True)
    if x.ndim != 2 or min(x.shape, default=0) <= 0:
        raise ValueError("features must have nonempty matrix shape")
    index = _bounded_integer(intercept_index, "intercept_index", 0, x.shape[1] - 1)
    if not np.all(x[:, index] == 1.):
        raise ValueError("explicit intercept feature must be a constant-one column")
    head = initialize_reference_head(dictionary.n_programs, x.shape[1], reference_coefficient,
        intercept_index=index, coefficient_floor=coefficient_floor, max_abs_logit=max_abs_logit)
    initial = MeanBridge(dictionary, head, anchor_ids, fitting_boundary)
    return fit_anchor_head(initial, x, anchor_counts, mask, support_weights, options=options)
