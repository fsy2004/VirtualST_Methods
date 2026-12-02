"""Eq. 2: sparse Condat–Vu forward solve and active-set adjoint."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from ..v4.geometry import TissueGeometry
from ..v4.transport import BarrierTransportSolver, _scipy_coo
from .dictionary import FloatArray, _array


@dataclass(frozen=True)
class Barrier:
    incidence: sparse.spmatrix | ArrayLike
    conductance: ArrayLike

    @classmethod
    def from_geometry(cls, geometry: TissueGeometry) -> "Barrier":
        return cls(_scipy_coo(geometry.D_e).tocsr(),
                   geometry.B_e.detach().cpu().double().numpy())

    @staticmethod
    def fixed_reference(geometry: TissueGeometry) -> sparse.spmatrix:
        """V4 reference Laplacian. V5 differentiates through explicit edges."""
        return BarrierTransportSolver(geometry, ell_m=(1.,)).K_B


@dataclass(frozen=True)
class MassOptions:
    tv: float
    ell: float
    R0: sparse.spmatrix | ArrayLike | None = None
    kkt_tol: float = 1e-10
    max_iter: int = 50_000
    initial: ArrayLike | None = None


@dataclass(frozen=True)
class _System:
    R0: sparse.csr_matrix
    H: sparse.csr_matrix
    L: sparse.csr_matrix
    T: sparse.csr_matrix
    b: FloatArray
    weights: FloatArray
    cap: FloatArray
    tv: float
    ell_squared: float
    edges: int
    coordinates: int
    barrier_edges: int
    exposures: int
    step: float
    dual_step: float
    H_bound: float
    L_squared_bound: float


@dataclass(frozen=True)
class MassSolution:
    p: FloatArray
    z: FloatArray
    status: str
    iterations: int
    kkt: float
    primal_residual: float
    dual_residual: float
    feasibility: float
    active_zero: np.ndarray
    active_cap: np.ndarray
    fused: np.ndarray
    system: _System


@dataclass(frozen=True)
class MassVJP:
    status: str
    F: FloatArray | None = None
    h: FloatArray | None = None
    B_e: FloatArray | None = None
    adjoint_residual: float | None = None
    active_rank: int | None = None


def _cap_values(cap: ArrayLike, n: int) -> FloatArray:
    result = np.broadcast_to(_array(cap), (n,)).copy()
    if np.any(result < 0):
        raise ValueError("Mass caps must be nonnegative")
    return result


def project_bounded_nonneg_mass(value: ArrayLike, cap: ArrayLike) -> FloatArray:
    """Euclidean projection of each row onto the capped nonnegative simplex."""
    x = _array(value)
    if x.ndim not in (1, 2) or not x.shape[-1]:
        raise ValueError("Projection requires a state vector or source-state matrix")
    rows = np.atleast_2d(x)
    return _project(rows, _cap_values(cap, rows.shape[0])).reshape(x.shape)


def _project(rows: FloatArray, caps: FloatArray) -> FloatArray:
    out = np.maximum(rows, 0)
    out[caps == 0] = 0
    counts = np.arange(1, rows.shape[1] + 1)
    for i in np.flatnonzero(out.sum(axis=1) > caps):
        descending = np.sort(rows[i])[::-1]
        # Translation avoids cancellation when the cap is small relative to x.
        centered = descending - descending[0]
        shift = (np.cumsum(centered) - caps[i]) / counts
        k = np.flatnonzero(centered > shift)[-1]
        out[i] = np.maximum((rows[i] - descending[0]) - shift[k], 0)
    return out


def _matrix(value: sparse.spmatrix | ArrayLike) -> sparse.csr_matrix:
    result = sparse.csr_matrix(value, dtype=np.float64, copy=True)
    result.sum_duplicates()
    if not np.isfinite(result.data).all():
        raise ValueError("Operators must be finite")
    return result


def _norm_bound(matrix: sparse.csr_matrix) -> float:
    """Round the nonnegative row-sum bound upward, including accumulation error."""
    if not matrix.nnz:
        return 0.
    count = int(np.diff(matrix.indptr).max())
    gamma = count * np.finfo(float).eps
    total = abs(matrix).sum(axis=1).max()
    return float(np.nextafter(total / (1 - gamma), np.inf))


def _inf(vector: FloatArray) -> float:
    return float(np.max(np.abs(vector), initial=0))


def _system(F: FloatArray, U: sparse.spmatrix | ArrayLike, V: sparse.spmatrix | ArrayLike,
            edges: ArrayLike, h: ArrayLike, barrier: Barrier, cap: ArrayLike,
            options: MassOptions) -> _System:
    a, j = F.shape
    n = a * j
    caps = _cap_values(cap, a)
    U, V, D = map(_matrix, (U, V, barrier.incidence))
    pairs, h, B = np.asarray(edges), _array(h), _array(barrier.conductance)
    if pairs.size == 0:
        pairs = np.empty((0, 2), dtype=np.intp)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
            or np.any((pairs < 0) | (pairs >= a)) or h.shape != (len(pairs),)
            or U.shape[1] != n or U.shape[0] % a or V.shape[1] != n
            or D.shape[1] == 0 or V.shape[0] % D.shape[1] or B.shape != (D.shape[0],)
            or np.any(h < 0) or np.any(B < 0)):
        raise ValueError("Inconsistent source, barrier, or edge axes")
    incidence = sparse.csr_matrix(
        (np.tile([1., -1.], len(pairs)), (np.repeat(np.arange(len(pairs)), 2),
                                         pairs.ravel())), shape=(len(pairs), a),
    )
    coordinates = U.shape[0] // a
    L = (sparse.kron(incidence, sparse.eye(coordinates), format="csr") @ U).tocsr()
    exposures = V.shape[0] // D.shape[1]
    T = (sparse.kron(D, sparse.eye(exposures), format="csr") @ V).tocsr()
    R = sparse.eye(n, format="csr") if options.R0 is None else _matrix(options.R0)
    if R.shape != (n, n) or (R - R.T).nnz:
        raise ValueError("R0 must be symmetric positive definite on flattened mass")
    diagonal = R.diagonal()
    if np.any(diagonal <= 0):
        raise ValueError("R0 must be positive definite")
    off_diagonal = abs(R - sparse.diags(diagonal)).sum(axis=1).A1
    if np.any(diagonal <= off_diagonal):
        linalg.cholesky(R.toarray(), lower=True)
    ell2 = options.ell ** 2
    H = (R + T.T @ T.multiply((ell2 * np.repeat(B, exposures))[:, None])).tocsr()
    H = ((H + H.T) * 0.5).tocsr()
    h_bound = _norm_bound(H)
    l_bound = float(np.nextafter(_norm_bound(L) * _norm_bound(L.T.tocsr()), np.inf))
    dual_step = 1. / max(1., np.sqrt(l_bound))
    step = 0.9 / (h_bound / 2 + dual_step * l_bound)
    if not 1 / step - dual_step * l_bound > h_bound / 2:
        raise ArithmeticError("Condat–Vu step sizes violate the operator norm bound")
    return _System(R, H, L, T, R @ F.ravel(), options.tv * np.repeat(h, coordinates),
                   caps, options.tv, ell2, len(pairs), coordinates, len(B), exposures,
                   step, dual_step, h_bound, l_bound)


def solve_mass(F: ArrayLike, U: sparse.spmatrix | ArrayLike, V: sparse.spmatrix | ArrayLike,
               edges: ArrayLike, h: ArrayLike, barrier: Barrier, cap: ArrayLike,
               options: MassOptions) -> MassSolution:
    """Solve for [source, state] mass with source-major flattened operators."""
    F = _array(F)
    if F.ndim != 2 or not all(F.shape):
        raise ValueError("F must be a nonempty source-state matrix")
    if (np.any(_array([options.tv, options.ell]) < 0)
            or not 0 < options.kkt_tol < 1 or options.max_iter < 1):
        raise ValueError("Require nonnegative penalties and a positive iteration budget")
    system = _system(F, U, V, edges, h, barrier, cap, options)
    H, L, b, w = system.H, system.L, system.b, system.weights
    t, sigma = system.step, system.dual_step
    initial = F if options.initial is None else _array(options.initial)
    if initial.shape != F.shape:
        raise ValueError("Initial mass must have the shape of F")

    def project(x: FloatArray) -> FloatArray:
        return _project(x.reshape(F.shape), system.cap).ravel()

    p, z = project(initial.ravel()), np.zeros(L.shape[0])
    feasibility_tol = 16 * np.finfo(float).eps * (1 + _inf(system.cap))
    status = "unconverged"
    for iteration in range(options.max_iter + 1):
        Lp = L @ p
        p_next = project(p - t * (H @ p - b + L.T @ z))
        z_fixed = np.clip(z + sigma * Lp, -w, w)
        rp, rz = _inf(p - p_next) / t, _inf(z - z_fixed) / sigma
        kkt = max(rp / (1 + _inf(b)), rz / (1 + _inf(Lp)))
        rows = p.reshape(F.shape)
        excess = max(0., float(np.max(rows.sum(axis=1) - system.cap)), -float(p.min()))
        if kkt <= options.kkt_tol and excess <= feasibility_tol:
            status = "converged"
            break
        if iteration < options.max_iter:
            z = np.clip(z + sigma * (2 * (L @ p_next) - Lp), -w, w)
            p = p_next
    active_tol = max(64 * np.finfo(float).eps, 16 * max(rp, rz))
    return MassSolution(rows, z, status, iteration, kkt, rp, rz, excess,
                        rows <= active_tol, system.cap - rows.sum(axis=1) <= active_tol,
                        (w > 0) & (np.abs(Lp) <= active_tol), system)


def implicit_vjp(solution: MassSolution, grad_p: ArrayLike) -> MassVJP:
    """Differentiate on a strictly complementary face via a QR-reduced KKT solve."""
    if solution.status != "converged":
        return MassVJP("unconverged")
    gradient = _array(grad_p)
    if gradient.shape != solution.p.shape:
        raise ValueError("Adjoint RHS must match solution shape")
    s = solution.system
    rows, zeros, caps, fused = (
        solution.p, solution.active_zero, solution.active_cap, solution.fused,
    )
    a, j = rows.shape
    p = rows.ravel()
    tol = 64 * max(np.finfo(float).eps * (1 + _inf(s.b)), solution.primal_residual,
                   solution.dual_residual)
    slack = s.weights[fused] - np.abs(solution.z[fused])
    if np.any(slack <= tol):
        return MassVJP("nondifferentiable")
    stationarity = (s.H @ p - s.b + s.L.T @ solution.z).reshape(rows.shape)
    eta = np.zeros(a)
    for i in np.flatnonzero(caps & (s.cap > 0)):
        positive = ~zeros[i]
        if not positive.any():
            return MassVJP("nondifferentiable")
        eta[i] = -stationarity[i, positive].mean()
        if eta[i] <= tol or _inf(stationarity[i, positive] + eta[i]) > tol:
            return MassVJP("nondifferentiable")
    if np.any((stationarity + eta[:, None])[zeros & (s.cap[:, None] > 0)] <= tol):
        return MassVJP("nondifferentiable")

    cap_rows = sparse.kron(sparse.eye(a, format="csr"), np.ones((1, j)), format="csr")
    E = sparse.vstack((sparse.eye(p.size, format="csr")[zeros.ravel()],
                       cap_rows[caps & (s.cap > 0)], s.L[fused]), format="csr")
    if E.shape[0]:
        _, triangular, order = linalg.qr(E.T.toarray(), mode="economic", pivoting=True)
        diagonal = np.abs(triangular.diagonal())
        rank = int(np.count_nonzero(diagonal > max(E.shape) * np.finfo(float).eps * diagonal[0]))
        E = E[order[:rank]]
    rank = E.shape[0]
    saddle = sparse.bmat([[s.H, E.T], [E, None]], format="csc") if rank else s.H.tocsc()
    rhs = np.r_[gradient.ravel(), np.zeros(rank)]
    adjoint = spsolve(saddle, rhs)
    residual = _inf(saddle @ adjoint - rhs)
    if not np.isfinite(adjoint).all() or residual > 1e-9 * (1 + _inf(rhs)):
        return MassVJP("adjoint_failed", adjoint_residual=residual, active_rank=rank)
    alpha = adjoint[:p.size]
    difference = s.L @ p
    signs = np.where((s.weights > 0) & ~fused, np.sign(difference), 0.)
    edge_h = -s.tv * (signs * (s.L @ alpha)).reshape(s.edges, s.coordinates).sum(axis=1)
    barrier_gradient = -s.ell_squared * (s.T @ alpha) * (s.T @ p)
    return MassVJP("differentiable", (s.R0 @ alpha).reshape(rows.shape), edge_h,
                   barrier_gradient.reshape(s.barrier_edges, s.exposures).sum(axis=1), residual, rank)
