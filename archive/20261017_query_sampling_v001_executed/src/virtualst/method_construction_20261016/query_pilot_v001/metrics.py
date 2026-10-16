"""DRAFT fixed-population query MSE; no scientific data discovery or inference.

Eligibility is supplied by an external, predeclared geometry ledger. Only eligible
queries enter arithmetic; excluded queries remain explicit ledger entries rather
than artificial zero-weight observations. Query rows are not edge observations.
All five arms share a declared output policy and the same four-source population.
This module validates that policy but never clips or otherwise changes predictions.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


EVALUATION_SOURCES = ('E1', 'F1', 'G2', 'H1')
FITTING_SOURCES = ('B1', 'C1', 'D1')
UNAVAILABLE_COVERAGE_SOURCES = ('A1',)
PRIMARY_POLICY = 'DRAFT_source_equal_query_mse_v001'


def _ids(values, name, n=None, *, unique=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(name + ' must be an ordered identity sequence')
    result = tuple(values)
    if (n is not None and len(result) != n) or any(
            not isinstance(v, str) or not v or v != v.strip() for v in result):
        raise ValueError(name + ' must contain aligned nonempty trimmed identities')
    if unique and len(set(result)) != len(result):
        raise ValueError(name + ' must be unique')
    return result


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(name + ' must be a nonempty trimmed identity')
    return value


def _freeze(value, dtype):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class QueryPopulation:
    sample_ids: tuple[str, ...]
    instance_query_fingerprints: tuple[str, ...]
    source_ids: tuple[str, ...]
    eligible: np.ndarray
    eligibility_reasons: tuple[str, ...]
    query_contract_id: str
    granularity: str = 'query'

    def __post_init__(self):
        samples = _ids(self.sample_ids, 'sample_ids', unique=True)
        if not samples:
            raise ValueError('A nonempty predeclared query population is required')
        n = len(samples)
        sources = _ids(self.source_ids, 'source_ids', n)
        if not set(sources) <= set(EVALUATION_SOURCES):
            raise ValueError('Primary population may contain only E1/F1/G2/H1 queries')
        eligible = np.asarray(self.eligible)
        if eligible.shape != (n,) or eligible.dtype != bool:
            raise ValueError('Eligibility must be an explicit boolean N-vector')
        if self.granularity != 'query':
            raise ValueError('This primary measures query risk, not edge risk')
        object.__setattr__(self, 'sample_ids', samples)
        object.__setattr__(self, 'source_ids', sources)
        object.__setattr__(self, 'instance_query_fingerprints', _ids(
            self.instance_query_fingerprints, 'instance_query_fingerprints', n))
        object.__setattr__(self, 'eligibility_reasons', _ids(
            self.eligibility_reasons, 'eligibility_reasons', n))
        object.__setattr__(self, 'eligible', _freeze(eligible, bool))
        _text(self.query_contract_id, 'query_contract_id')


@dataclass(frozen=True, eq=False)
class QueryValues:
    values: np.ndarray
    available: np.ndarray
    sample_ids: tuple[str, ...]
    instance_query_fingerprints: tuple[str, ...]
    query_contract_id: str
    granularity: str = 'query'

    def __post_init__(self):
        values, mask = np.asarray(self.values, float), np.asarray(self.available)
        if values.ndim != 1 or not values.size or mask.shape != values.shape or mask.dtype != bool:
            raise ValueError('Values and boolean availability must be aligned nonempty N-vectors')
        if not np.isfinite(values[mask]).all():
            raise ValueError('Available query values must be finite')
        if self.granularity != 'query':
            raise ValueError('This primary measures query risk, not edge risk')
        n = len(values)
        object.__setattr__(self, 'sample_ids', _ids(self.sample_ids, 'sample_ids', n, unique=True))
        object.__setattr__(self, 'instance_query_fingerprints', _ids(
            self.instance_query_fingerprints, 'instance_query_fingerprints', n))
        _text(self.query_contract_id, 'query_contract_id')
        object.__setattr__(self, 'values', _freeze(values, float))
        object.__setattr__(self, 'available', _freeze(mask, bool))


@dataclass(frozen=True)
class EligibilityEntry:
    sample_id: str
    instance_query_fingerprint: str
    source_id: str
    eligible: bool
    reason: str


@dataclass(frozen=True)
class SourceCounts:
    source_id: str
    declared_queries: int
    eligible_queries: int
    noneligible_queries: int
    available_eligible_targets: int
    available_eligible_predictions: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class SourceMetrics:
    source_id: str
    available: bool
    reason: str
    n_eligible: int
    n_used: int
    mean_prediction: float | None = None
    mean_target: float | None = None
    mean_error: float | None = None
    mse: float | None = None
    offset_mse: float | None = None
    centered_mse: float | None = None
    pattern_mse: float | None = None
    pattern_correlation: float | None = None
    correlation_reason: str = 'unavailable_source'


@dataclass(frozen=True)
class ArmMetrics:
    arm_id: str
    sources: tuple[SourceMetrics, ...]
    primary_mse: float | None
    primary_offset_mse: float | None
    primary_centered_mse: float | None


@dataclass(frozen=True)
class PrimaryComparison:
    available: bool
    reasons: tuple[str, ...]
    arms: tuple[ArmMetrics, ...]
    source_counts: tuple[SourceCounts, ...]
    eligibility_ledger: tuple[EligibilityEntry, ...]
    policy: str = PRIMARY_POLICY
    output_policy: str = 'raw_unclipped'
    evaluation_sources: tuple[str, ...] = EVALUATION_SOURCES
    fitting_sources: tuple[str, ...] = FITTING_SOURCES
    unavailable_coverage_sources: tuple[str, ...] = UNAVAILABLE_COVERAGE_SOURCES
    eight_case_complete: bool = False
    source_independence_claim: bool = False

    def arm(self, arm_id: str) -> ArmMetrics:
        for result in self.arms:
            if result.arm_id == arm_id:
                return result
        raise KeyError(arm_id)


def _mean(values):
    magnitude = float(np.max(np.abs(values)))
    return float(magnitude * np.mean(values / magnitude)) if magnitude else 0.


def _correlation(predicted, target):
    p_constant = bool(np.max(predicted) == np.min(predicted))
    t_constant = bool(np.max(target) == np.min(target))
    if p_constant or t_constant:
        reason = 'constant_prediction_and_target' if p_constant and t_constant else (
            'constant_prediction' if p_constant else 'constant_target')
        return None, reason
    # Correlation is invariant to independent positive scaling on either side.
    p = predicted / np.max(np.abs(predicted))
    t = target / np.max(np.abs(target))
    p, t = p - np.mean(p), t - np.mean(t)
    p, t = p / np.max(np.abs(p)), t / np.max(np.abs(t))
    result = float((p @ t) / (np.sqrt(p @ p) * np.sqrt(t @ t)))
    if not np.isfinite(result):
        raise ArithmeticError('Pattern correlation exceeds the numerical domain')
    return result, 'defined'


def _source_metrics(source, predicted, target):
    n = len(target)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        error = predicted - target
        if not np.isfinite(error).all():
            raise ArithmeticError('Query error exceeds the numerical domain')
        magnitude = float(np.max(np.abs(error)))
        scaled = error / magnitude if magnitude else error
        scaled_mean = float(np.mean(scaled))
        mse = float(magnitude * (magnitude * np.mean(scaled * scaled)))
        offset = float(magnitude * (magnitude * scaled_mean * scaled_mean))
        centered = float(magnitude * (magnitude * np.mean((scaled - scaled_mean) ** 2)))
        mean_error = float(magnitude * scaled_mean)
    if not np.isfinite([mse, offset, centered, mean_error]).all():
        raise ArithmeticError('Query MSE decomposition exceeds the numerical domain')
    correlation, reason = _correlation(predicted, target)
    # centered(error) == centered(prediction)-centered(target), exactly in the
    # estimand. Use the error form to avoid subtracting two large common offsets.
    return SourceMetrics(source, True, 'complete_predeclared_source', n, n,
        _mean(predicted), _mean(target), mean_error, mse, offset, centered,
        centered, correlation, reason)


def evaluate_five_arm_primary(population: QueryPopulation, targets: QueryValues,
        predictions: Mapping[str, QueryValues], *, arm_ids: Sequence[str],
        prediction_policy: str = 'raw_unclipped') -> PrimaryComparison:
    """Uniform eligible-query MSE within source, then equal mean over four sources.

    All five arms share one complete declared population. If an eligible target or
    any arm is unavailable, the entire primary is unavailable for every arm. No
    source or query is silently dropped. Eligibility must precede outcome access;
    this numeric module cannot certify the provenance of the supplied ledger.
    The caller applies any nonnegative projection to all arms before this call.
    Its declaration is checked on available eligible predictions and targets;
    target values are never transformed. Raw diagnostics use a separate call.
    """
    if not isinstance(population, QueryPopulation) or not isinstance(targets, QueryValues):
        raise TypeError('Typed query population and targets are required')
    if prediction_policy not in ('raw_unclipped', 'nonnegative_projection'):
        raise ValueError('Unknown prediction policy')
    arms = _ids(arm_ids, 'arm_ids', 5, unique=True)
    if not isinstance(predictions, Mapping) or set(predictions) != set(arms):
        raise ValueError('Exactly the five declared prediction arms are required')
    for name, data in [('targets', targets)] + [(a, predictions[a]) for a in arms]:
        if not isinstance(data, QueryValues):
            raise TypeError(name + ' must be QueryValues')
        if (data.sample_ids != population.sample_ids or
                data.instance_query_fingerprints != population.instance_query_fingerprints or
                data.query_contract_id != population.query_contract_id):
            raise ValueError(name + ' must match the exact ordered query population')
        if prediction_policy == 'nonnegative_projection':
            claimed = population.eligible & data.available
            if (data.values[claimed] < 0).any():
                raise ValueError(name + ' violates the declared nonnegative projection policy')
    ledger = tuple(EligibilityEntry(s, f, source, bool(eligible), reason) for
        s, f, source, eligible, reason in zip(population.sample_ids,
            population.instance_query_fingerprints, population.source_ids,
            population.eligible, population.eligibility_reasons))
    source_ids = np.asarray(population.source_ids)
    counts, reasons, metrics = [], [], {arm: [] for arm in arms}
    for source in EVALUATION_SOURCES:
        declared = source_ids == source
        selected = declared & population.eligible
        n = int(selected.sum())
        counts.append(SourceCounts(source, int(declared.sum()), n,
            int((declared & ~population.eligible).sum()),
            int((selected & targets.available).sum()),
            tuple((arm, int((selected & predictions[arm].available).sum())) for arm in arms)))
        missing = []
        if not n:
            missing.append('no_eligible_queries:' + source)
        for name, data in [('targets', targets)] + [(a, predictions[a]) for a in arms]:
            for index in np.flatnonzero(selected & ~data.available):
                missing.append('unavailable_query:' + source + ':' + name + ':' + population.sample_ids[index])
        reasons.extend(missing)
        for arm in arms:
            metrics[arm].append(SourceMetrics(source, False, 'incomplete_common_population', n, 0)
                if missing else _source_metrics(source, predictions[arm].values[selected], targets.values[selected]))
    complete = not reasons
    results = []
    for arm in arms:
        rows = tuple(metrics[arm])
        # Divide before summing to avoid overflow of four finite nonnegative MSEs.
        primary = float(sum(m.mse / 4 for m in rows)) if complete else None
        offset = float(sum(m.offset_mse / 4 for m in rows)) if complete else None
        centered = float(sum(m.centered_mse / 4 for m in rows)) if complete else None
        if complete and not np.isfinite([primary, offset, centered]).all():
            raise ArithmeticError('Source-equal primary exceeds the numerical domain')
        results.append(ArmMetrics(arm, rows, primary, offset, centered))
    return PrimaryComparison(complete, tuple(reasons), tuple(results), tuple(counts), ledger,
                             output_policy=prediction_policy)
