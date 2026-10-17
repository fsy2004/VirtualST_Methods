"""Streamed exact old-parameter allocations, never an N x J x K x G tensor."""
from dataclasses import dataclass
import numpy as np
from .operator import frozen_array
from .score import _parameters, validate_mean


class FrozenCost(dict):
    """JSON-serializable counters with no mutable public state."""
    def _blocked(self, *args, **kwargs):
        raise TypeError("cost counters are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _blocked


@dataclass(frozen=True, eq=False)
class AllocationStats:
    C: np.ndarray
    T: np.ndarray
    D: np.ndarray
    ehat: np.ndarray
    mu: np.ndarray
    S: np.ndarray
    record_identity: str
    cost: dict

    def __post_init__(self):
        for name in ("C", "T", "D", "ehat", "mu", "S"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        object.__setattr__(self, "cost", FrozenCost(self.cost))


def _profiles(B, genes):
    b = np.asarray(B)
    if b.dtype != np.float64 or b.ndim != 2 or b.shape[1] != genes or not np.isfinite(b).all() or np.any(b <= 0):
        raise ValueError("profiles must be positive finite float64 K x G")
    if not np.allclose(b.sum(axis=1), 1., rtol=0., atol=1e-9):
        raise ValueError("profile rows must sum to one")
    return b


def _chunk(gene_chunk):
    if not isinstance(gene_chunk, int) or gene_chunk <= 0:
        raise ValueError("gene_chunk must be a positive integer")


def stream_allocations(record, V, B, kappa=2., gene_chunk=2):
    _parameters(kappa, 0.)
    _chunk(gene_chunk)
    record.validate_binding()
    a = record.image.operator
    b = _profiles(B, record.targets.shape[1])
    v = np.asarray(V)
    if v.dtype != np.float64 or v.shape != (a.n_atoms, b.shape[0]) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("V must be finite nonnegative float64 J x K")
    S = a.forward(v)
    mu = validate_mean(S @ b, record)
    y = np.where(record.observed, record.targets, 0.)
    ehat = (kappa + y.sum(axis=1)) / (kappa + np.where(record.observed, mu, 0.).sum(axis=1))
    C, D = np.zeros_like(b), np.zeros_like(b)
    rb = np.zeros_like(S)
    chunks = 0
    for start in range(0, b.shape[1], gene_chunk):
        sl = slice(start, start + gene_chunk)
        R = record.weights[:, None] * y[:, sl] / mu[:, sl]
        C[:, sl] = b[:, sl] * (S.T @ R)
        D[:, sl] = S.T @ ((record.weights * ehat)[:, None] * record.observed[:, sl])
        rb += R @ b[:, sl].T
        chunks += 1
    T = v * a.adjoint(rb)
    cost = {"allocation_calls": 1, "operator_forward_calls": 1, "operator_adjoint_calls": 1,
            "gene_chunks": chunks, "largest_gene_chunk": min(gene_chunk, b.shape[1]),
            "latent_tensor_materialized": False, "numerical_optimization_calls": 0, "learning_updates": 0}
    return AllocationStats(C, T, D, ehat, mu, S, record.identity, cost)


def neural_exposures(record, B_new, ehat, gene_chunk=2):
    _chunk(gene_chunk)
    record.validate_binding()
    b = _profiles(B_new, record.targets.shape[1])
    e = np.asarray(ehat)
    if e.dtype != np.float64 or e.shape != record.weights.shape or not np.isfinite(e).all() or np.any(e <= 0):
        raise ValueError("old ehat must be aligned finite positive float64")
    support_exposure = np.zeros((record.image.operator.n_supports, b.shape[0]), dtype=np.float64)
    for start in range(0, b.shape[1], gene_chunk):
        sl = slice(start, start + gene_chunk)
        support_exposure += ((record.weights * e)[:, None] * record.observed[:, sl]) @ b[:, sl].T
    return frozen_array(record.image.operator.adjoint(support_exposure))
