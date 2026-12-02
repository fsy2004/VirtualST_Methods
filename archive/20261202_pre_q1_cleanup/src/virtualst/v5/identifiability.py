"""Eq. 5–6: fixed linear designs, affine row certificates and HiGHS bounds."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.optimize import linprog

from .dictionary import BoundedResidualComparator, BoundedResidualMean, FloatArray, StateDictionary, _array
from .joint_pgf import CaptureOperator

Bin = tuple[int, str]
Window = Sequence[Bin]


def _reject_comparator(*values: object) -> None:
    if any(isinstance(x, (BoundedResidualMean, BoundedResidualComparator)) for x in values):
        raise TypeError("bounded_residual predictions are excluded from linear certificates")


def design(capture: CaptureOperator, dictionary: StateDictionary,
           source: Sequence[Window], target: Window) -> tuple[FloatArray, FloatArray]:
    """Build capture-weighted rows on source-major p. A window is a set of bins."""
    _reject_comparator(capture, dictionary, source, target)
    shape = len(capture.n), dictionary.D.shape[1]
    if dictionary.genes != capture.genes:
        raise ValueError("Capture and dictionary gene axes must match")
    lookup = {gene: i for i, gene in enumerate(dictionary.genes)}

    def row(window: Window) -> FloatArray:
        _reject_comparator(window)
        result = np.zeros(shape)
        by_gene: dict[str, list[int]] = {}
        for i, gene in dict.fromkeys(window):
            if not 0 <= i < capture.windows:
                raise ValueError("Native window index out of range")
            by_gene.setdefault(gene, []).append(i)
        sources = slice(None)
        for gene, windows in by_gene.items():
            g = lookup[gene]
            coef = capture.coefficient(g, sources, windows, shape[1]).sum(axis=1)
            result += capture.n[:, None] * coef * dictionary.D[g]
        return result.ravel()

    rows = np.array([row(window) for window in source]).reshape(len(source), np.prod(shape))
    return rows, row(target)


@dataclass(frozen=True)
class MassPolytope:
    """Per-source capped nonnegative simplex with optional permanently fixed zeros."""

    shape: tuple[int, int]
    cap: ArrayLike
    fixed_zero: ArrayLike = False

    def arrays(self) -> tuple[FloatArray, np.ndarray]:
        _reject_comparator(self.cap, self.fixed_zero)
        a, j = self.shape
        if min(a, j) < 1:
            raise ValueError("A nonempty source-state shape is required")
        cap = np.broadcast_to(_array(self.cap), (a,))
        fixed = np.broadcast_to(np.asarray(self.fixed_zero, dtype=bool), self.shape)
        if np.any(cap < 0):
            raise ValueError("Mass caps must be nonnegative")
        return cap, fixed | (cap[:, None] == 0)

    def affine_hull(self) -> "AffineHull":
        cap, fixed = self.arrays()
        free = ~fixed
        origin = np.where(free, cap[:, None] / (1 + free.sum(axis=1, keepdims=True)), 0.)
        return AffineHull(origin.ravel(), np.eye(fixed.size)[:, free.ravel()])


@dataclass(frozen=True)
class AffineHull:
    origin: ArrayLike
    basis: ArrayLike


@dataclass(frozen=True)
class RowCertificate:
    status: str
    q_star: FloatArray
    amplification: float
    residual: float
    back_substitution_residual: float
    rank: int
    threshold: float
    singular_values: FloatArray
    intercept: float

    def decode(self, y: ArrayLike) -> float:
        _reject_comparator(y)
        y = _array(y)
        if y.shape != self.q_star.shape or self.status != "numeric_pass":
            raise ValueError("Decoding requires matching source means and a passing row test")
        return float(self.intercept + self.q_star @ y)


def _linear_arrays(M: ArrayLike, c: ArrayLike) -> tuple[FloatArray, FloatArray]:
    M, c = _array(M), _array(c)
    if M.ndim != 2 or c.shape != (M.shape[1],) or not c.size:
        raise ValueError("Require a matrix M and a target vector over its columns")
    return M, c


def row_certificate(M: ArrayLike, c: ArrayLike,
                    hull: AffineHull | MassPolytope | None = None) -> RowCertificate:
    """FP64 compact SVD. The residual is in affine parameter coordinates."""
    _reject_comparator(M, c, hull)
    M, c = _linear_arrays(M, c)
    if isinstance(hull, MassPolytope):
        hull = hull.affine_hull()
    if hull is None:
        A, v, origin = M, c, np.zeros_like(c)
    else:
        _reject_comparator(hull.origin, hull.basis)
        origin, R = _array(hull.origin), _array(hull.basis)
        if (origin.shape != c.shape or R.ndim != 2 or R.shape[0] != c.size
                or not np.allclose(R.T @ R, np.eye(R.shape[1]), atol=1e-12, rtol=0)):
            raise ValueError("Affine hull needs an origin and orthonormal basis")
        A, v = M @ R, R.T @ c
    left, s, right = np.linalg.svd(A, full_matrices=False)
    threshold = s[0] * (max(A.shape) * np.finfo(float).eps) if s.size else 0.
    rank = int(np.count_nonzero(s > threshold))
    coordinates = right[:rank] @ v
    residual = np.linalg.norm(v - right[:rank].T @ coordinates)
    q = left[:, :rank] @ (coordinates / s[:rank])
    status = "numeric_pass" if residual <= 1e-9 * (1 + np.linalg.norm(v)) else "numeric_fail"
    return RowCertificate(status, q, float(np.linalg.norm(q)), float(residual),
                          float(np.linalg.norm(A.T @ q - v)), rank, float(threshold),
                          s, float(c @ origin - q @ (M @ origin)))


@dataclass(frozen=True)
class SharpBounds:
    status: str
    lo: float | None = None
    hi: float | None = None
    primal_residual: tuple[float, float] | None = None
    dual_gap: tuple[float, float] | None = None
    dual_residual: tuple[float, float] | None = None


def sharp_bounds(M: ArrayLike, c: ArrayLike, K: MassPolytope, y: ArrayLike,
                 eps: ArrayLike) -> SharpBounds:
    """Extrema on the mass polytope intersected with row-wise observation bands."""
    _reject_comparator(M, c, K, y, eps)
    M, c = _linear_arrays(M, c)
    y = _array(y)
    eps = np.broadcast_to(_array(eps), y.shape)
    cap, fixed = K.arrays()
    if y.shape != (M.shape[0],) or fixed.size != c.size or np.any(eps < 0):
        raise ValueError("Inconsistent polytope or error budget")
    mass_constraint = sparse.kron(sparse.eye(K.shape[0]), np.ones((1, K.shape[1])))
    A = sparse.vstack((mass_constraint, sparse.csr_matrix(M), sparse.csr_matrix(-M)), format="csr")
    b = np.r_[cap, y + eps, eps - y]
    bounds = [(0., 0. if zero else None) for zero in fixed.ravel()]
    tol = 1e-9

    def endpoint(cost: FloatArray) -> tuple[str, float, float, float, float]:
        result = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                         options={"primal_feasibility_tolerance": tol,
                                  "dual_feasibility_tolerance": tol})
        if result.status == 2:
            return "infeasible", 0., 0., 0., 0.
        if result.status != 0 or not result.success:
            raise ArithmeticError(f"HiGHS failed: {result.message}")
        x = result.x
        marg, low, high = (result.ineqlin.marginals, result.lower.marginals,
                           result.upper.marginals)
        value = float(cost @ x)
        primal = float(max(0., np.max(A @ x - b, initial=0), -x.min(),
                           np.max(x[fixed.ravel()], initial=0)))
        dual = float(max(0., np.max(marg, initial=0), -low.min(), high.max(),
                         np.max(np.abs(high[~fixed.ravel()]), initial=0),
                         np.max(np.abs(cost - A.T @ marg - low - high))))
        gap = abs(value - float(b @ marg))
        if (primal > tol * (1 + np.max(np.abs(b), initial=0))
                or dual > tol * (1 + np.max(np.abs(cost))) or gap > tol * (1 + abs(value))):
            raise ArithmeticError("HiGHS primal feasibility, dual feasibility or gap check failed")
        return "optimal", value, primal, gap, dual

    status, lo, p_lo, g_lo, d_lo = endpoint(c)
    if status == "infeasible":
        return SharpBounds(status)
    status, neg_hi, p_hi, g_hi, d_hi = endpoint(-c)
    if status != "optimal" or lo > -neg_hi + tol * (1 + abs(lo)):
        raise ArithmeticError("Inconsistent HiGHS endpoints")
    return SharpBounds("optimal", lo, -neg_hi, (p_lo, p_hi), (g_lo, g_hi), (d_lo, d_hi))
