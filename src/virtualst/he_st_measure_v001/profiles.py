"""Exact masked Q-profile roots and a separate fixed-V/full-panel reference."""
from dataclasses import dataclass
import math
import time
import numpy as np
from .allocation import FrozenCost, _profiles
from .operator import frozen_array
from .score import _parameters


@dataclass(frozen=True, eq=False)
class ProfileResult:
    B: np.ndarray
    status: str
    kkt_residual: float
    simplex_residual: float
    iterations: int
    cost: dict
    row_status: tuple
    inactive_profiles: tuple

    def __post_init__(self):
        object.__setattr__(self, "B", frozen_array(self.B))
        object.__setattr__(self, "cost", FrozenCost(self.cost))

    @property
    def KKT(self):
        return self.kkt_residual

    @property
    def stationarity(self):
        return self.kkt_residual


def solve_profiles(C, D, beta=.001, max_iterations=128, tolerance=1e-10):
    """Minimize sum D*b-(C+beta)*log(b) on each positive row simplex.

    The bracket uses h=nu+min(D)>0, avoiding cancellation near -min(D).
    A complete-panel/constant-D row uses its exact normalized-prior shortcut.
    ``iterations`` counts root iterations summed across rows, never neural fits.
    """
    started = time.perf_counter()
    c, d = np.asarray(C), np.asarray(D)
    if c.dtype != np.float64 or d.dtype != np.float64 or c.ndim != 2 or c.shape != d.shape or min(c.shape, default=0) <= 0:
        raise ValueError("C and D must be aligned nonempty float64 K x G matrices")
    if not np.isfinite(c).all() or not np.isfinite(d).all() or np.any(c < 0) or np.any(d < 0):
        raise ValueError("nonfinite or negative allocation/exposure statistics")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("the declared positive profile prior beta is required")
    if not isinstance(max_iterations, int) or max_iterations < 0 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid root iteration budget/tolerance")
    a = c + beta
    B = np.empty_like(c)
    row_status = []
    total_iterations = 0
    root_evaluations = 0
    shortcuts = 0
    for k in range(len(c)):
        if np.all(d[k] == d[k, 0]):
            B[k] = a[k] / a[k].sum()
            row_status.append("CONVERGED_CONSTANT_EXPOSURE")
            shortcuts += 1
            continue
        delta = d[k] - d[k].min()
        lo, hi = 0., float(a[k].sum())
        h = hi / 2.
        status = "MAX_ITERATIONS"
        for _ in range(max_iterations):
            total_iterations += 1
            denominator = delta + h
            terms = a[k] / denominator
            f = float(terms.sum() - 1.)
            root_evaluations += 1
            if not np.isfinite(f):
                status = "NUMERICAL_FAILURE"
                break
            # Keep the returned simplex compatible with the stricter deployment
            # model setter, while the caller's tolerance governs the certificate.
            if abs(f) <= min(tolerance, 1e-13):
                status = "CONVERGED_ROOT"
                break
            if f > 0:
                lo = h
            else:
                hi = h
            derivative = -float((terms / denominator).sum())
            candidate = h - f / derivative
            h = candidate if np.isfinite(candidate) and lo < candidate < hi else (lo + hi) / 2.
        B[k] = a[k] / (delta + h)
        row_status.append(status)
    if not np.isfinite(B).all() or np.any(B <= 0):
        status, kkt, simplex = "NUMERICAL_FAILURE", float("inf"), float("inf")
    else:
        gradient = d - a / B
        tangent = gradient - gradient.mean(axis=1, keepdims=True)
        simplex = float(np.max(np.abs(B.sum(axis=1) - 1.)))
        kkt = max(float(np.max(np.abs(tangent))), simplex)
        status = "CONVERGED" if all(x.startswith("CONVERGED") for x in row_status) and kkt <= max(tolerance * 10., 1e-12) else "MAX_ITERATIONS"
    cost = {"profile_solver_calls": 1, "numerical_optimization_calls": 1, "scalar_root_rows": len(c) - shortcuts,
            "constant_exposure_rows": shortcuts, "scalar_root_iterations": total_iterations,
            "scalar_root_evaluations": root_evaluations, "max_iterations_per_row": max_iterations,
            "learning_updates": 0, "seconds": time.perf_counter() - started}
    return ProfileResult(B, status, kkt, simplex, total_iterations, cost, tuple(row_status), tuple(np.flatnonzero(c.sum(axis=1) == 0).tolist()))


@dataclass(frozen=True, eq=False)
class IndependentReferenceResult:
    B: np.ndarray
    status: str
    objective: float
    stationarity: float
    iterations: int
    cost: dict
    lower_bound: float
    certified_interior: bool
    simplex_residual: float
    solver_message: str

    def __post_init__(self):
        object.__setattr__(self, "B", frozen_array(self.B))
        object.__setattr__(self, "cost", FrozenCost(self.cost))


def independent_convex_profile_reference(record, V, *, B_init, kappa=2., beta=.001, max_iterations=128):
    """Independent SciPy SLSQP observed-loss reference, only full panel/fixed V.

    This routine deliberately does not call allocations, profile roots, or the
    shared score/gradient. Full-panel simplex constraints fix each row total,
    making its remaining observed-profile objective convex. A 1e-12 lower bound
    is declared; only an interior solution can receive the interior KKT certificate.
    The caller must charge this optimization, including unsuccessful attempts.
    """
    from scipy.optimize import minimize
    started = time.perf_counter()
    _parameters(kappa, beta)
    if beta <= 0 or not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("reference requires positive beta and a positive iteration budget")
    record.validate_binding()
    if not record.observed.all():
        raise ValueError("convex observed-profile reference requires a complete common panel")
    b0 = _profiles(B_init, record.targets.shape[1]).copy()
    v = np.asarray(V)
    if v.dtype != np.float64 or v.shape != (record.image.operator.n_atoms, len(b0)) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("fixed V must be finite nonnegative float64 J x K")
    S = record.image.operator.forward(v)
    if np.any(S.sum(axis=1) <= 0):
        raise ValueError("fixed V leaves a native support without modeled mass")
    lower_bound = 1e-12
    if np.any(b0 < lower_bound):
        raise ValueError("B_init violates the declared 1e-12 lower bound")
    y, omega = record.targets, record.weights
    n = y.sum(axis=1)
    shape = b0.shape
    counts = {"objective_evaluations": 0, "gradient_evaluations": 0}

    def objective(flat):
        counts["objective_evaluations"] += 1
        b = flat.reshape(shape)
        mu = S @ b
        return float(np.dot(omega, (kappa + n) * np.log(kappa + mu.sum(axis=1)) - (y * np.log(mu)).sum(axis=1)) - beta * np.log(b).sum())

    def jacobian(flat):
        counts["gradient_evaluations"] += 1
        b = flat.reshape(shape)
        mu = S @ b
        native_gradient = omega[:, None] * ((kappa + n)[:, None] / (kappa + mu.sum(axis=1))[:, None] - y / mu)
        return (S.T @ native_gradient - beta / b).ravel()

    row_jacobian = np.zeros((shape[0], b0.size), dtype=np.float64)
    for k in range(shape[0]):
        row_jacobian[k, k * shape[1]:(k + 1) * shape[1]] = 1.
    constraints = {"type": "eq", "fun": lambda x: x.reshape(shape).sum(axis=1) - 1., "jac": lambda x: row_jacobian}
    result = minimize(objective, b0.ravel(), jac=jacobian, method="SLSQP", bounds=[(lower_bound, 1.)] * b0.size,
                      constraints=constraints, options={"maxiter": max_iterations, "ftol": 1e-12, "disp": False})
    b = result.x.reshape(shape)
    final_objective = objective(result.x)
    gradient = jacobian(result.x).reshape(shape)
    stationarity = float(np.max(np.abs(gradient - gradient.mean(axis=1, keepdims=True))))
    simplex = float(np.max(np.abs(b.sum(axis=1) - 1.)))
    interior = bool(np.all(b > lower_bound * 100.))
    finite = bool(np.isfinite(b).all() and np.isfinite(final_objective) and np.isfinite(stationarity))
    certified = finite and interior and simplex <= 1e-9 and stationarity <= 1e-5
    status = "CONVERGED" if result.success and certified else ("SLSQP_SUCCESS_UNCERTIFIED" if result.success else "MAX_ITERATIONS" if result.status == 9 else "NUMERICAL_FAILURE")
    cost = {**counts, "reference_solver_calls": 1, "numerical_optimization_calls": 1,
            "optimizer_iterations": int(result.nit), "max_iterations": max_iterations, "learning_updates": 0,
            "operator_forward_calls": 1, "seconds": time.perf_counter() - started, "scipy_status": int(result.status)}
    return IndependentReferenceResult(b, status, final_objective, stationarity, int(result.nit), cost,
                                      lower_bound, certified, simplex, str(result.message))
