"""Finite two-round design probabilities and final-observation reconstruction.

Only constructed H and typed sparse RNA are accepted here.  The primary RB
answer is a positive convex pilot average; signed parent values are retained
independently as diagnostics.  All sums use the original edge denominator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb, fsum, isfinite
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..query_sampling_v001.geometry import CompiledDesign, UnavailableDesignError
from ..query_sampling_v001.packet import active_support_ids
from .contract import (AdaptiveCounts, ConditionalPolicy, PreparedContext, SIX_GENE_IDS,
                       _hash, _index, _native_ids, _ro, validate_counts)


PROBABILITY_TOLERANCE = 2e-14
IDENTITY_RELATIVE_TOLERANCE = 2e-12
IDENTITY_ABSOLUTE_TOLERANCE = 2e-12


def _scores(scores, pilot_index):
    original = np.asarray(scores)
    if original.dtype.kind not in "iuf" or np.iscomplexobj(original):
        raise ValueError("moment scores must be a real nonnegative numeric vector")
    scores = np.asarray(original, dtype=np.float64)
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("full original-edge moment scores must be finite and nonnegative")
    pilot_index = _index(pilot_index, len(scores))
    if scores[pilot_index] != 0:
        raise ValueError("pilot self score must be exactly zero")
    return scores, pilot_index


def water_filling(scores, pilot_index):
    """Solve min sum(m/q), q>=1/[2(N-1)], with exact finite active sets.

    Float64 effective probabilities are returned unchanged after the solve.
    Their compensated sum/floor residuals must be <=2e-14; no component clip,
    posthoc normalization or positive-history pruning is used.  Scaling square
    roots by their maximum avoids overflow/underflow from total raw scores.
    """
    scores, pilot_index = _scores(scores, pilot_index)
    indices = [f for f in range(len(scores)) if f != pilot_index]
    k, lower = len(indices), 1 / (2 * len(indices))
    q = np.zeros(len(scores), dtype=np.float64)
    candidate = scores[indices]
    if np.all(candidate == candidate[0]):
        q[indices] = 1 / k
    else:
        # sqrt before division preserves ratios spanning the float64 range.
        roots = np.sqrt(candidate)
        roots = roots / float(np.max(roots))
        order = sorted(range(k), key=lambda j: (roots[j], j))
        floor_count = 0
        while True:
            free = order[floor_count:]
            free_sum = fsum(float(roots[j]) for j in free)
            if not free_sum > 0:
                raise ArithmeticError("water-filling free mass vanished")
            c = (1 - lower * floor_count) / free_sum
            if c * float(roots[free[0]]) >= lower:
                for j in order[:floor_count]:
                    q[indices[j]] = lower
                for j in free:
                    q[indices[j]] = c * roots[j]
                break
            floor_count += 1
            if floor_count >= k:
                raise ArithmeticError("water-filling exhausted finite active set")
    if (not np.isfinite(q).all() or q[pilot_index] != 0
            or abs(fsum(float(v) for v in q) - 1) > PROBABILITY_TOLERANCE
            or np.min(q[indices]) < lower - PROBABILITY_TOLERANCE):
        raise ArithmeticError("effective conditional probabilities fail normalization/floor")
    return _ro(q)


def _prepared(prepared):
    if type(prepared) is not PreparedContext:
        raise TypeError("PreparedContext required")
    prepared.validate_binding()
    if not prepared.design.available:
        raise UnavailableDesignError("edge-empty original query is unavailable")
    return prepared


def final_endpoint_sets(prepared):
    """Enumerate support using H-free geometry only; no RNA-dependent cache."""
    prepared = _prepared(prepared)
    if prepared.is_census:
        return (prepared.active_endpoint_ids,)
    result = []
    for endpoints in combinations(prepared.active_endpoint_ids, 4):
        selected = set(endpoints)
        if sum(set(edge).issubset(selected) for edge in prepared.design.edge_ids) >= 2:
            result.append(endpoints)
    return tuple(result)


def padding_probability(design, endpoint_ids, i, f):
    """Exact uniform active-endpoint padding factor; incompatible S has p=0."""
    if type(design) is not CompiledDesign:
        raise TypeError("original CompiledDesign required")
    if not design.available:
        raise UnavailableDesignError("edge-empty original query is unavailable")
    i, f = _index(i, design.n_edges, "pilot_index"), _index(f, design.n_edges, "second_index")
    if i == f:
        raise ValueError("second edge must differ from pilot")
    endpoints = _native_ids(endpoint_ids)
    active = active_support_ids(design)
    if not set(endpoints).issubset(active):
        raise ValueError("padding endpoints must be original active native IDs")
    if len(active) <= 4:
        raise ValueError("census bypass has no two-round padding law")
    if len(endpoints) != 4:
        return 0.0
    union = set(design.edge_ids[i]) | set(design.edge_ids[f])
    if not union.issubset(endpoints):
        return 0.0
    return 1 / comb(len(active) - len(union), 4 - len(union))


def raw_parent_value(t_i, t_f, N, q_if):
    """Raw signed difference parent.  No clipping or learned target scaling."""
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, Integral) or N < 2:
        raise ValueError("parent requires original edge denominator N>=2")
    if any(isinstance(v, (bool, np.bool_)) or not np.isscalar(v) or np.iscomplexobj(v)
           for v in (t_i, t_f, q_if)):
        raise ValueError("parent inputs must be finite real scalars")
    t_i, t_f, q_if = float(t_i), float(t_f), float(q_if)
    if not all(isfinite(v) for v in (t_i, t_f, q_if)) or t_i < 0 or t_f < 0 or not 0 < q_if <= 1:
        raise ValueError("nonnegative finite edge values and positive probability required")
    result = t_i + (t_f - t_i) / (int(N) * q_if)
    if not isfinite(result):
        raise ArithmeticError("raw parent exceeds declared finite numeric representation")
    return result


@dataclass(frozen=True, slots=True)
class AdaptiveHistory:
    pilot_index: int
    second_index: int
    padding_probability: float
    probability: float
    conditional_probability: float
    parent_value: float


@dataclass(frozen=True, slots=True, eq=False)
class AdaptivePrediction:
    value: float
    probability: float
    coefficients: np.ndarray = field(repr=False)
    observed_edge_indices: tuple[int, ...]
    conditional_scores: Mapping[int, np.ndarray] = field(repr=False)
    conditional_probabilities: Mapping[int, np.ndarray] = field(repr=False)
    parent_conditional_mean: float
    parent_conditional_second_moment: float
    compatible_histories: tuple[AdaptiveHistory, ...]
    diagnostics: Mapping[str, float]

    def __post_init__(self):
        object.__setattr__(self, "coefficients", _ro(self.coefficients))
        for name in ("conditional_scores", "conditional_probabilities"):
            object.__setattr__(self, name, MappingProxyType({
                int(k): _ro(v) for k, v in getattr(self, name).items()}))
        object.__setattr__(self, "observed_edge_indices", tuple(self.observed_edge_indices))
        object.__setattr__(self, "compatible_histories", tuple(self.compatible_histories))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def _observed_values(design, observation, observed_edges):
    rows = {ident: row for row, ident in enumerate(observation.endpoint_ids)}
    programs = {}
    for ident, row in rows.items():
        programs[ident] = (fsum(float(v) for v in observation.counts[row, :2]),
                           fsum(float(v) for v in observation.counts[row, 2:]))
    values = {}
    for e in observed_edges:
        u, v = design.edge_ids[e]
        au, bu = programs[u]
        av, bv = programs[v]
        value = (au * bv + av * bu) / 2
        if not isfinite(value):
            raise ArithmeticError("observed raw edge product exceeds finite representation")
        values[e] = value
    return values


def reconstruct_final(prepared: PreparedContext, observation: AdaptiveCounts,
                      score_pilot: ConditionalPolicy) -> AdaptivePrediction:
    """Compute actual adaptive p(S) and conditional RB from H plus final S only.

    Census returns the known original-edge average and never calls the policy.
    A supported noncensus S needs >=2 induced ORIGINAL edges.  The callback is
    evaluated once per induced pilot, each time with just its ordered two rows.
    """
    prepared = _prepared(prepared)
    validate_counts(prepared, observation, stage="final")
    design, N = prepared.design, prepared.design.n_edges
    selected = set(observation.endpoint_ids)
    observed = tuple(e for e, ids in enumerate(design.edge_ids) if set(ids).issubset(selected))
    if not prepared.is_census and len(observed) < 2:
        raise ValueError("unsupported final S: fewer than two induced original edges")
    t = _observed_values(design, observation, observed)
    coefficients = np.zeros(N)
    if prepared.is_census:
        coefficients[:] = 1 / N
        value = fsum(t.values()) / N
        return AdaptivePrediction(value, 1.0, coefficients, observed, {}, {}, value,
                                  value * value, (), {"coefficient_sum_residual": fsum(coefficients) - 1,
                                  "history_sum_residual": 0.0, "parent_identity_residual": 0.0,
                                  "q_sum_max_residual": 0.0, "q_floor_max_deficit": 0.0})
    if not callable(score_pilot):
        raise TypeError("noncensus reconstruction requires an explicit pilot-only score callable")
    row = {ident: k for k, ident in enumerate(observation.endpoint_ids)}
    scores, probabilities, histories, r = {}, {}, [], {}
    q_residuals, floor_deficits = [], []
    for i in observed:
        ids = design.edge_ids[i]
        pilot = AdaptiveCounts(design.fingerprint, ids, SIX_GENE_IDS,
            observation.counts[[row[v] for v in ids]], prepared.identity,
            _hash({"final_request": observation.request_identity, "hypothetical_pilot": i}), "pilot")
        validate_counts(prepared, pilot, stage="pilot", pilot_index=i)
        m, _ = _scores(score_pilot(i, pilot), i)
        if m.shape != (N,):
            raise ValueError("policy must score the entire ORIGINAL edge bank")
        m = _ro(m)
        q = water_filling(m, i)
        scores[i], probabilities[i] = m, q
        q_residuals.append(abs(fsum(float(v) for v in q) - 1))
        floor_deficits.append(max(0.0, 1 / (2 * (N - 1)) - min(q[f] for f in range(N) if f != i)))
        r[i] = []
        for f in observed:
            if i != f:
                g = padding_probability(design, observation.endpoint_ids, i, f)
                qg = float(q[f]) * g
                r[i].append(qg)
                histories.append((i, f, g, qg / N, raw_parent_value(t[i], t[f], N, q[f])))
    total_r = fsum(fsum(v) for v in r.values())
    probability = fsum(h[3] for h in histories)
    if not isfinite(probability) or probability <= 0 or probability > 1 + PROBABILITY_TOLERANCE:
        raise ArithmeticError("actual RNA-dependent final-S probability is invalid")
    for i in observed:
        coefficients[i] = fsum(r[i]) / total_r
    value = fsum(float(coefficients[i]) * t[i] for i in observed)
    conditional = tuple(AdaptiveHistory(i, f, g, w, w / probability, z)
                        for i, f, g, w, z in histories)
    parent_mean = fsum(h.conditional_probability * h.parent_value for h in conditional)
    parent_second = fsum(h.conditional_probability * h.parent_value ** 2 for h in conditional)
    diagnostics = {"coefficient_sum_residual": fsum(float(v) for v in coefficients) - 1,
                   "history_sum_residual": fsum(h.conditional_probability for h in conditional) - 1,
                   "parent_identity_residual": parent_mean - value,
                   "probability_identity_residual": total_r / N - probability,
                   "q_sum_max_residual": max(q_residuals),
                   "q_floor_max_deficit": max(floor_deficits)}
    if (not all(isfinite(v) for v in (value, parent_mean, parent_second, *diagnostics.values()))
            or abs(parent_mean - value) > IDENTITY_ABSOLUTE_TOLERANCE + IDENTITY_RELATIVE_TOLERANCE * abs(value)
            or abs(diagnostics["coefficient_sum_residual"]) > PROBABILITY_TOLERANCE
            or abs(diagnostics["history_sum_residual"]) > PROBABILITY_TOLERANCE
            or np.any(coefficients < 0) or value < 0):
        raise ArithmeticError("finite RB/parent/convex-probability identity failed")
    # Four native vertices induce at most a four-cycle in this cardinal graph.
    if len(scores) > 4 or len(conditional) > 12:
        raise ArithmeticError("native4x4 induced-edge reconstruction bound exceeded")
    return AdaptivePrediction(value, probability, coefficients, observed, scores, probabilities,
                              parent_mean, parent_second, conditional, diagnostics)
