"""Fixed-query mean compatibility, independent of observations and fitting.

For q=(i,j,g,h), a mean-product log contrast is a_ig+a_jh-a_ih-a_jg.
The residual below measures distance to ALL free mean potentials on the declared
query set. It is a geometric diagnostic, not a test of dependence or biology.
Dense SVD is deliberately limited to small constructed/reviewable query sets.
Weighted least-squares foundation: Jiang et al., arXiv:0811.1067v2, Sec.5.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Iterable

import numpy as np


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(name + ' must be an integer')
    return int(value)


def _immutable(value: np.ndarray) -> np.ndarray:
    # Immutable bytes backing prevents re-enabling writeability through setflags.
    raw = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(raw.tobytes(), dtype=np.float64).reshape(raw.shape)


@dataclass(frozen=True)
class MeanCompatibility:
    """Prepared H/ID-only projection, with a declared numerical rank tolerance."""

    n_spots: int
    n_genes: int
    quartets: tuple[tuple[int, int, int, int], ...]
    weights: np.ndarray
    contrast: np.ndarray
    whitened_basis: np.ndarray
    rank_tolerance: float

    @property
    def rank(self) -> int:
        return self.whitened_basis.shape[1]

    @property
    def beyond_mean_dimension(self) -> int:
        return len(self.quartets) - self.rank

    def split(self, log_moment_ratios: object) -> dict[str, object]:
        """Split finite predicted/population contrasts; accepts no count matrix.

        A positive residual of an estimated/predicted field alone is not evidence
        for true second-moment structure. Validation needs independent fields.
        """
        value = np.asarray(log_moment_ratios, dtype=np.float64)
        if value.shape != (len(self.quartets),) or not np.isfinite(value).all():
            raise ValueError('One finite log moment ratio per declared quartet required')
        root = np.sqrt(self.weights)
        white = root * value
        fitted_white = self.whitened_basis @ (self.whitened_basis.T @ white)
        mean = fitted_white / root
        residual = value - mean
        energy = float(white @ white)
        residual_white = root * residual
        residual_energy = float(residual_white @ residual_white)
        return dict(mean_compatible=_immutable(mean), beyond_mean=_immutable(residual),
                    total_energy=energy, beyond_mean_energy=residual_energy,
                    beyond_mean_fraction=None if energy == 0 else residual_energy/energy,
                    rank=self.rank, beyond_mean_dimension=self.beyond_mean_dimension,
                    rank_tolerance=self.rank_tolerance)

    def mean_contrasts(self, potentials: object) -> np.ndarray:
        value = np.asarray(potentials, dtype=np.float64)
        if value.shape != (self.n_spots, self.n_genes) or not np.isfinite(value).all():
            raise ValueError('Finite spot by gene log potentials required')
        return self.contrast @ value.ravel()


def prepare_mean_compatibility(
    n_spots: int, n_genes: int, quartets: Iterable[tuple[int, int, int, int]],
    *, weights: object | None = None, max_dense_entries: int = 1_000_000,
) -> MeanCompatibility:
    """Prepare the complete declared domain once, never from count outcomes.

    Subsetting a prepared projection changes its geometric domain; call split on
    the complete domain. Missing observations do not authorize filling a log ratio
    with zero. Row/gene gauges are handled by SVD, without fabricated constraints.
    """
    n = _integer(n_spots, 'n_spots')
    g_count = _integer(n_genes, 'n_genes')
    cap = _integer(max_dense_entries, 'max_dense_entries')
    if n < 2 or g_count < 2 or cap <= 0:
        raise ValueError('At least two spots/genes and a positive entry cap required')
    rows = []
    for raw in quartets:
        if not isinstance(raw, (tuple, list)) or len(raw) != 4:
            raise ValueError('Each quartet must be (i,j,g,h)')
        i,j,g,h = (_integer(x, 'quartet index') for x in raw)
        if not (0 <= i < n and 0 <= j < n and 0 <= g < g_count and 0 <= h < g_count):
            raise ValueError('Quartet index out of range')
        if i == j or g == h:
            raise ValueError('Distinct spots and genes required')
        rows.append((i,j,g,h))
    q = tuple(rows)
    if not q or len(set(q)) != len(q):
        raise ValueError('Nonempty domain with no duplicate oriented quartets required')
    if len(q)*n*g_count > cap:
        raise ValueError('Dense constructed-query geometry cap exceeded; use a sparse implementation')
    w = np.ones(len(q)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(q),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Fixed finite positive query weights required')
    # A common weight multiplier changes energies, not the projection.
    D = np.zeros((len(q), n*g_count))
    for row, (i,j,g,h) in enumerate(q):
        D[row, i*g_count+g] = 1
        D[row, j*g_count+h] = 1
        D[row, i*g_count+h] = -1
        D[row, j*g_count+g] = -1
    root = np.sqrt(w)
    white_D = root[:,None] * D
    U,s,_ = np.linalg.svd(white_D, full_matrices=False)
    tolerance = float(np.finfo(float).eps * max(white_D.shape) * s[0])
    rank = int(np.sum(s > tolerance))
    return MeanCompatibility(n, g_count, q, _immutable(w), _immutable(D),
                             _immutable(U[:,:rank]), tolerance)
