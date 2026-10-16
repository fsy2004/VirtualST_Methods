"""Whole-gene query design for one shared conditional-mean predictor.

Inputs contain model means, their parameter derivatives and legal availability
metadata only. No query-expression labels, count-derived offsets or model fitting
are accepted. The trace is a working curvature criterion, not a sampling variance.
All parameter vectors must use one consistent ordering (the companion bridge uses
program-major ordering).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class UnsupportedQuery(ValueError):
    """Current anchors leave a query-sensitive parameter direction unsupported."""


def _readonly(value: np.ndarray, dtype=float) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _ids(values: Sequence[str], name: str) -> tuple[str, ...]:
    result = tuple(values)
    if not result or any(not isinstance(v, str) or not v for v in result):
        raise ValueError(name + ' must contain nonempty string IDs')
    if len(set(result)) != len(result):
        raise ValueError(name + ' must be unique')
    return result


def _psd(matrix: np.ndarray, rtol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError('Expected a nonempty square matrix')
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite curvature')
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError('rtol must be in (0,1)')
    scale = float(np.max(np.abs(matrix)))
    scaled = matrix / scale if scale else matrix.copy()
    if np.linalg.norm(scaled - scaled.T, ord=np.inf) > rtol * max(np.linalg.norm(scaled, ord=np.inf), 1.0):
        raise ValueError('Curvature must be symmetric')
    # Scale BEFORE symmetrizing; two finite 1e308 entries otherwise overflow.
    symmetric_scaled = (scaled + scaled.T) / 2
    scaled_values, vectors = np.linalg.eigh(symmetric_scaled)
    spectral_scale = float(np.max(np.abs(scaled_values)))
    if scaled_values[0] < -rtol * spectral_scale:
        raise ValueError('Curvature must be positive semidefinite')
    with np.errstate(over='ignore', invalid='ignore'):
        values = scaled_values * scale
        symmetric = symmetric_scaled * scale
    if not np.isfinite(values).all() or not np.isfinite(symmetric).all():
        raise ArithmeticError('Curvature spectrum exceeds the finite numerical domain')
    return symmetric, values, vectors


@dataclass(frozen=True)
class QuerySupport:
    rank: int
    dimension: int
    query_supported: bool
    unsupported_query_fraction: float
    condition_on_range: float
    eigenvalues: tuple[float, ...]


def assess_support(information: np.ndarray, target: np.ndarray, *,
                   rtol: float = 1e-10, support_rtol: float = 1e-8) -> QuerySupport:
    """Check whether the query curvature lies in the information range.

    Tolerances define a disclosed floating-point support diagnostic. They do not
    establish model adequacy, dictionary transport or biological identifiability.
    """
    info, values, vectors = _psd(information, rtol)
    query, _, _ = _psd(target, rtol)
    if info.shape != query.shape:
        raise ValueError('Information/target dimensions differ')
    if not np.isfinite(support_rtol) or not 0 <= support_rtol < 1:
        raise ValueError('support_rtol must be in [0,1)')
    cutoff = rtol * max(float(values[-1]), 0.0)
    keep = values > cutoff
    null = vectors[:, ~keep]
    query_scale = float(np.max(np.abs(query)))
    scaled_query = query / query_scale if query_scale else query
    mass = float(np.trace(scaled_query))
    residual = float(np.trace(null.T @ scaled_query @ null)) if null.size else 0.0
    if not np.isfinite([mass, residual]).all():
        raise ArithmeticError('Nonfinite query support calculation')
    fraction = max(0.0, residual / mass) if mass > 0 else 0.0
    positive = values[keep]
    condition = float(positive[-1] / positive[0]) if positive.size else float('inf')
    return QuerySupport(int(keep.sum()), len(values), fraction <= support_rtol,
                        fraction, condition, tuple(float(x) for x in values))


def query_criterion(information: np.ndarray, target: np.ndarray, *,
                    rtol: float = 1e-10, support_rtol: float = 1e-8) -> float:
    """tr(T I^+) on supported queries; otherwise raise rather than add a ridge."""
    report = assess_support(information, target, rtol=rtol, support_rtol=support_rtol)
    if not report.query_supported:
        raise UnsupportedQuery('Query-sensitive null directions: fraction=' +
                               str(report.unsupported_query_fraction))
    _, values, vectors = _psd(information, rtol)
    keep = values > rtol * max(float(values[-1]), 0.0)
    if not keep.any():
        return 0.0  # Only a zero target can pass support for zero information.
    query = np.asarray(target, dtype=float)
    query_scale = float(np.max(np.abs(query)))
    scaled_query = query / query_scale if query_scale else query
    projected = vectors[:, keep].T @ scaled_query @ vectors[:, keep]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        result = float(np.sum((np.diag(projected) / values[keep]) * query_scale))
    if not np.isfinite(result):
        raise ArithmeticError('Query criterion exceeds the finite numerical domain')
    return result


def direct_block_gain(information: np.ndarray, target: np.ndarray,
                      gene_information: np.ndarray, *, rtol: float = 1e-10,
                      support_rtol: float = 1e-8) -> float:
    """Exact augmented-pseudoinverse difference, including new nuisance directions.

    Projecting a candidate only into the CURRENT information range is invalid.
    This path preserves the candidate's full parameter-space coupling.
    """
    info, _, _ = _psd(information, rtol)
    addition, _, _ = _psd(gene_information, rtol)
    if info.shape != addition.shape:
        raise ValueError('Gene/information dimensions differ')
    before = query_criterion(info, target, rtol=rtol, support_rtol=support_rtol)
    with np.errstate(over='ignore', invalid='ignore'):
        augmented = info + addition
    _, old_values, old_vectors = _psd(info, rtol)
    _, new_values, new_vectors = _psd(augmented, rtol)
    old_range = old_vectors[:, old_values > rtol * max(float(old_values[-1]), 0.0)]
    new_null = new_vectors[:, new_values <= rtol * max(float(new_values[-1]), 0.0)]
    # A moving relative cutoff must not erase/rotate away an OLD estimable
    # direction: small target trace mass there can still have large T/F risk.
    if old_range.size and new_null.size:
        loss = np.linalg.norm(new_null.T @ old_range, ord=2)
        if loss > 1e-7:
            raise ArithmeticError('Augmented numerical range lost an old estimable direction; use a fixed well-conditioned quotient')
    after = query_criterion(augmented, target, rtol=rtol,
                            support_rtol=support_rtol)
    delta = before - after
    if delta < -1e-7 * max(abs(before), abs(after), np.finfo(float).tiny):
        raise ArithmeticError('Numerical rank change made PSD design gain negative')
    return float(delta)


@dataclass(frozen=True)
class MeanGeometry:
    """Frozen model snapshot on a legal H-only design pool.

    means: N x G; derivatives: N x G x P for the SAME P shared parameters.
    support_weights: fixed N weights summing to one; availability: N x G bool
    metadata specifying which labels a gene acquisition would expose.
    """
    gene_ids: tuple[str, ...]
    means: np.ndarray
    derivatives: np.ndarray
    support_weights: np.ndarray
    availability: np.ndarray

    def __post_init__(self):
        ids = _ids(self.gene_ids, 'gene_ids')
        means = np.asarray(self.means, dtype=float)
        derivative = np.asarray(self.derivatives, dtype=float)
        weights = np.asarray(self.support_weights, dtype=float)
        availability = np.asarray(self.availability)
        if means.ndim != 2 or not means.shape[0] or means.shape[1] != len(ids):
            raise ValueError('means must have shape N x G')
        if derivative.ndim != 3 or derivative.shape[:2] != means.shape or not derivative.shape[2]:
            raise ValueError('derivatives must have shape N x G x P')
        if weights.shape != (means.shape[0],) or not np.isfinite(weights).all():
            raise ValueError('support_weights must have shape N')
        if (weights < 0).any() or not np.isclose(weights.sum(), 1.0, rtol=1e-12, atol=1e-14):
            raise ValueError('Nonnegative support_weights must sum to one')
        if availability.shape != means.shape or availability.dtype != bool:
            raise ValueError('availability must be an N x G boolean matrix')
        if not np.isfinite(means).all() or (means <= 0).any():
            raise ValueError('All model means must be finite and strictly positive')
        if not np.isfinite(derivative).all():
            raise ValueError('Nonfinite model derivatives')
        object.__setattr__(self, 'gene_ids', ids)
        for name, value, dtype in [('means', means, float), ('derivatives', derivative, float),
                                   ('support_weights', weights, float),
                                   ('availability', availability, bool)]:
            object.__setattr__(self, name, _readonly(value, dtype))

    def index(self, gene_id: str) -> int:
        try:
            return self.gene_ids.index(gene_id)
        except ValueError as exc:
            raise ValueError('Unknown gene ID: ' + str(gene_id)) from exc

    def block(self, gene_id: str) -> np.ndarray:
        """N x P factor U, with F_g = U.T @ U; no count values needed."""
        g = self.index(gene_id)
        factor = np.sqrt(self.support_weights * self.availability[:, g] / self.means[:, g])
        result = factor[:, None] * self.derivatives[:, g, :]
        if not np.isfinite(result).all():
            raise ArithmeticError('Nonfinite gene curvature factor')
        return result

    def information(self, anchor_ids: Sequence[str]) -> np.ndarray:
        anchors = _ids(anchor_ids, 'anchor_ids')
        result = np.zeros((self.derivatives.shape[2],) * 2)
        for gene in anchors:
            block = self.block(gene)
            result += block.T @ block
        return result

    def query_target(self, query_ids: Sequence[str], query_weights=None) -> np.ndarray:
        """Query risk geometry; model means/Jacobians only, no query labels/mask."""
        queries = _ids(query_ids, 'query_ids')
        weights = np.full(len(queries), 1 / len(queries)) if query_weights is None else np.asarray(query_weights, float)
        if weights.shape != (len(queries),) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Invalid query weights')
        if not np.isclose(weights.sum(), 1.0, rtol=1e-12, atol=1e-14):
            raise ValueError('Query weights must sum to one')
        result = np.zeros((self.derivatives.shape[2],) * 2)
        for gene, weight in zip(queries, weights):
            g = self.index(gene)
            factors = np.sqrt(self.support_weights / self.means[:, g])[:, None] * self.derivatives[:, g, :]
            result += weight * (factors.T @ factors)
        return result


@dataclass(frozen=True)
class AcquisitionChoice:
    selected: str
    scores: tuple[tuple[str, float], ...]
    current_criterion: float
    acquired_ids: tuple[str, ...]


def select_next(geometry: MeanGeometry, acquired_ids: Sequence[str],
                candidate_ids: Sequence[str], query_ids: Sequence[str], *,
                budget: int, query_weights=None, rtol: float = 1e-10,
                support_rtol: float = 1e-8) -> AcquisitionChoice:
    """One deterministic whole-gene acquisition at a FIXED model snapshot.

    The caller reveals the selected gene only after selection, refits only on the
    cumulative panel, and rebuilds geometry after every declared acquisition round.
    There is no warm-start curriculum or final refit hidden in this function.
    """
    acquired = _ids(acquired_ids, 'acquired_ids')
    candidates = _ids(candidate_ids, 'candidate_ids')
    queries = _ids(query_ids, 'query_ids')
    if set(queries) & set(candidates) or set(queries) & set(acquired):
        raise ValueError('Fixed queries must be disjoint from every acquired/candidate gene')
    if not set(acquired) <= set(candidates):
        raise ValueError('Every acquired gene must belong to the declared candidate pool')
    if not isinstance(budget, int) or isinstance(budget, bool) or not len(acquired) < budget <= len(candidates):
        raise ValueError('Budget must include the seed and allow this next distinct acquisition')
    remaining = sorted(set(candidates) - set(acquired))
    info = geometry.information(acquired)
    target = geometry.query_target(queries, query_weights)
    current = query_criterion(info, target, rtol=rtol, support_rtol=support_rtol)
    scores = []
    for gene in remaining:
        block = geometry.block(gene)
        score = direct_block_gain(info, target, block.T @ block,
                                  rtol=rtol, support_rtol=support_rtol)
        scores.append((gene, score))
    # Exact equal scores use a gene-ID tie break; no statistical tolerance is used.
    selected = min(scores, key=lambda pair: (-pair[1], pair[0]))[0]
    return AcquisitionChoice(selected, tuple(scores), current, acquired + (selected,))


def dictionary_query_support(dictionary: np.ndarray, anchor_indices: Sequence[int],
                             query_indices: Sequence[int], *, rtol: float = 1e-10) -> dict:
    """Unrestricted coefficient-mean support, separate from parametric tangents."""
    matrix = np.asarray(dictionary, dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError('Invalid reference dictionary')
    anchors = tuple(anchor_indices)
    queries = tuple(query_indices)
    for indices in [anchors, queries]:
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('Nonempty unique indices required')
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i < 0 or i >= len(matrix) for i in indices):
            raise ValueError('Invalid gene index')
    if set(anchors) & set(queries):
        raise ValueError('Query and anchor indices must be disjoint')
    selected = matrix[list(anchors)]
    target = matrix[list(queries)]
    singular = np.linalg.svd(selected, compute_uv=False)
    pseudo = np.linalg.pinv(selected, rcond=rtol)
    residual = target - target @ pseudo @ selected
    norm = np.linalg.norm(target)
    relative = float(np.linalg.norm(residual) / norm) if norm else 0.0
    return {'query_supported': relative <= rtol,
            'relative_rowspace_residual': relative,
            'anchor_rank': int(np.sum(singular > rtol * singular[0])) if singular.size else 0,
            'singular_values': tuple(float(x) for x in singular),
            'query_amplification_norm': float(np.linalg.norm(target @ pseudo, ord=2)),
            'meaning': 'Fixed dictionary mean support only; no transport or efficacy claim'}
