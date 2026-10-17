"""Sparse normalized closed-neighborhood overlap K = S S.T.

Only neighborhoods and degree factors are prepared, in O(n + nnz) storage.
Requested covariance entries are computed by intersections; no dense n-by-n
array or molecular input is constructed or retained.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contract import HOnlySection, _capture, _check_binding, _hash, _ro

KERNEL_RULE = 'normalized_closed_one_hop_overlap_SStransposed_v001'


@dataclass(frozen=True, slots=True, eq=False)
class OverlapKernel:
    image: HOnlySection
    neighbors: tuple[tuple[int, ...], ...] = field(init=False)
    identity: str = field(init=False)
    _neighbor_sets: tuple[frozenset[int], ...] = field(init=False, repr=False)
    _degrees: np.ndarray = field(init=False, repr=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.image) is not HOnlySection:
            raise TypeError('Exact HOnlySection required for sparse graph-kernel preparation')
        self.image.validate_binding()
        neighbors = [{i} for i in range(self.image.n_supports)]
        for a, b in self.image.edges:
            neighbors[int(a)].add(int(b)); neighbors[int(b)].add(int(a))
        neighbors = tuple(tuple(sorted(row)) for row in neighbors)
        object.__setattr__(self, 'neighbors', neighbors)
        object.__setattr__(self, '_neighbor_sets', tuple(frozenset(row) for row in neighbors))
        object.__setattr__(self, '_degrees', _ro([len(row) for row in neighbors], np.int64))
        object.__setattr__(self, 'identity', _hash({'schema': 'arrangement_overlap_kernel.v001',
            'image': self.image.identity, 'kernel_rule': KERNEL_RULE, 'neighbors': neighbors}))
        object.__setattr__(self, '_binding', _capture(self, ('image', 'neighbors', 'identity',
            '_neighbor_sets', '_degrees')))

    def validate_binding(self):
        _check_binding(self, self._binding, 'Sparse overlap kernel')
        self.image.validate_binding()

    def values(self, i, j):
        """Scalar or broadcast integer row-index queries, in complete-support context."""
        self.validate_binding()
        i, j = np.asarray(i), np.asarray(j)
        if (i.dtype.kind not in 'iu' or j.dtype.kind not in 'iu'
                or np.any(i < 0) or np.any(j < 0)
                or np.any(i >= self.image.n_supports) or np.any(j >= self.image.n_supports)):
            raise ValueError('Kernel queries require exact in-catalogue integer support indices')
        try:
            i, j = np.broadcast_arrays(i, j)
        except ValueError as exc:
            raise ValueError('Kernel index arrays must broadcast to one query shape') from exc
        result = np.empty(i.shape, dtype=np.float64)
        for k, (a, b) in enumerate(zip(i.flat, j.flat)):
            a, b = int(a), int(b)
            overlap = len(self._neighbor_sets[a] & self._neighbor_sets[b])
            result.flat[k] = overlap / np.sqrt(float(self._degrees[a]) * float(self._degrees[b]))
        return float(result) if result.ndim == 0 else _ro(result)


def prepare_overlap_kernel(image):
    return OverlapKernel(image)
