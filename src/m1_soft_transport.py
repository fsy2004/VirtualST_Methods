"""Fixed-input semi-unbalanced entropic transport; correctness-only transfer.

Pi is MASS. Exact rows mu, KL-soft columns nu, entropy base mu*nu'.
No learned head, reference fit, RNA/count input, query or efficacy evaluator.
Known generalized Sinkhorn specialization; no novel-theorem claim.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, xlogy

NORMAL_LOG_MIN = float(np.log(np.finfo(np.float64).tiny))


def _mass(value, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 1 or a.size < 1 or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError(f"{name} must be a strictly positive finite vector; no epsilon replacement")
    if abs(float(a.sum())-1.) > 1e-12:
        raise ValueError(f"{name} must sum to one; no silent normalization")
    return a


def _problem(cost, mu, nu, tau, kappa):
    a, b = _mass(mu, "mu"), _mass(nu, "nu")
    c = np.asarray(cost, dtype=np.float64)
    if c.shape != (a.size, b.size) or not np.isfinite(c).all():
        raise ValueError("cost must be a finite [N,K] matrix")
    tau, kappa = float(tau), float(kappa)
    if not np.isfinite(tau) or tau <= 0 or np.isnan(kappa) or kappa < 0:
        raise ValueError("tau must be finite positive; kappa finite nonnegative or positive infinity")
    return c, a, b, tau, kappa


def _coupling(value, shape, strictly_positive=False):
    pi = np.asarray(value, dtype=np.float64)
    if pi.shape != shape or not np.isfinite(pi).all() or np.any(pi < 0):
        raise ValueError("coupling must be finite nonnegative [N,K]")
    if strictly_positive and np.any(pi <= 0):
        raise ValueError("stationarity gradient requires a strictly positive coupling")
    return pi


def _kl(a, b):
    # Log difference avoids ratio overflow/underflow; xlogy(0,0)=0.
    return float(np.sum(xlogy(a, a)-a*np.log(b)-a+b))


def transport_objective(coupling, cost, mu, nu, tau, kappa):
    """Original generalized-KL objective, including all -a+b constants.

    The finite objective is defined off the row constraint too, for independent
    constrained oracles. Infinity branch returns regularized base cost only
    for a numerically feasible hard plan (absolute feasibility <=1e-12).
    """
    c, a, b, tau, kappa = _problem(cost, mu, nu, tau, kappa)
    pi = _coupling(coupling, c.shape)
    if np.isinf(kappa) and (np.max(np.abs(pi.sum(1)-a)) > 1e-12 or np.max(np.abs(pi.sum(0)-b)) > 1e-12):
        return float("inf")
    with np.errstate(over="ignore", invalid="ignore"):
        log_base = np.log(a)[:, None]+np.log(b)[None]
        # mu*nu may underflow while the coupling is fully representable.
        entropy = float(np.sum(xlogy(pi, pi)-pi*log_base)-pi.sum()+a.sum()*b.sum())
        value = float(np.sum(pi*c))+tau*entropy
        if kappa > 0 and np.isfinite(kappa):
            value += kappa*_kl(pi.sum(0), b)
    return float(value)


def transport_gradient(coupling, cost, mu, nu, tau, kappa):
    """Unconstrained g; row multipliers or hard row/column multipliers removed separately."""
    c, a, b, tau, kappa = _problem(cost, mu, nu, tau, kappa)
    pi = _coupling(coupling, c.shape, strictly_positive=True)
    g = c+tau*(np.log(pi)-np.log(a)[:, None]-np.log(b)[None])
    if kappa > 0 and np.isfinite(kappa):
        g += kappa*(np.log(pi.sum(0))-np.log(b))[None]
    return g


def direct_row_coupling(cost, mu, nu, tau):
    """Kappa0 identity: nu-weighted independent row-softmax, transported mass."""
    c, a, b, tau, _ = _problem(cost, mu, nu, tau, 0.)
    with np.errstate(over="ignore", invalid="ignore"):
        score = np.log(b)[None]-(c-c.min(1, keepdims=True))/tau
        log_pi = np.log(a)[:, None]+score-logsumexp(score, axis=1, keepdims=True)
    if not np.isfinite(log_pi).all() or np.min(log_pi) < NORMAL_LOG_MIN:
        raise FloatingPointError("Positive mass cannot be reliably materialized in float64")
    return np.exp(log_pi)


def fixed_point_row_coupling(cost, mu, nu, tau, kappa, column_mass):
    """Algebraic identity at a finite solution; column_mass is numerical q, not deployment RNA."""
    c, a, b, tau, kappa = _problem(cost, mu, nu, tau, kappa)
    if not np.isfinite(kappa):
        raise ValueError("Finite fixed-point-bias identity excludes the hard infinity control")
    q = _mass(column_mass, "column_mass")
    if q.shape != b.shape:
        raise ValueError("column_mass must have shape [K]")
    with np.errstate(over="ignore", invalid="ignore"):
        bias = -kappa/tau*(np.log(q)-np.log(b))
        score = np.log(b)[None]-(c-c.min(1, keepdims=True))/tau+bias[None]
        log_pi = np.log(a)[:, None]+score-logsumexp(score, axis=1, keepdims=True)
    if not np.isfinite(log_pi).all() or np.min(log_pi) < NORMAL_LOG_MIN:
        raise FloatingPointError("Fixed-point mass cannot be reliably materialized")
    return np.exp(log_pi)


def _diagnostics(log_pi, c, a, b, tau, kappa):
    """Diagnostics from the ACTUAL freshly row-projected coupling, never stale iterates."""
    log_m = np.log(a)[:, None]+np.log(b)[None]
    if not np.isfinite(log_pi).all() or np.min(log_pi) < NORMAL_LOG_MIN:
        return {"coupling": None, "log_coupling": log_pi.copy(), "column_mass": None,
                "objective": None, "objective_role": "UNAVAILABLE_UNDERFLOW",
                "row_residual": None, "column_residual": None, "column_relative_residual": None,
                "stationarity_residual": None, "hard_separability_residual": None,
                "dual_objective": None, "duality_gap": None, "raw_duality_gap": None,
                "gap_status": "UNAVAILABLE_UNDERFLOW", "materialization_failure": True}
    pi = np.exp(log_pi)
    q = pi.sum(0)
    row_residual = float(np.max(np.abs(pi.sum(1)-a)/a))
    col_residual = float(np.max(np.abs(q-b)))
    col_relative = float(np.max(np.abs(q-b)/b))
    # Removing a row-constant cost is algebraically exact and avoids cancellation.
    shifted_cost = c-c.min(1, keepdims=True)
    g0 = shifted_cost+tau*(log_pi-log_m)
    if np.isinf(kappa):
        separability = float(np.max(np.abs(g0-g0[:, :1]-g0[:1]+g0[0, 0])))
        stat_residual = separability
        # This is the base value of the hard iterate, which may be infeasible.
        # A finite primal gap is not certified by tolerance-level feasibility.
        objective = transport_objective(pi, c, a, b, tau, 0.)
        potential_b = g0[0]-g0[0, 0]
        potential_a = g0[:, 0]+c.min(1)
        dual = float(potential_a@a+potential_b@b-tau*(pi.sum()-a.sum()*b.sum()))
        gap, raw_gap = None, None
        gap_status = "UNAVAILABLE_HARD_APPROXIMATE_FEASIBILITY"
        objective_role = "BASE_VALUE_OF_HARD_ITERATE"
    else:
        g = g0+kappa*(np.log(q)-np.log(b))[None]
        row_center = (pi*g).sum(1)/a
        stat_residual = float(np.max(np.abs(g-row_center[:, None])))
        separability = None
        objective = transport_objective(pi, c, a, b, tau, kappa)
        # Fresh q chooses column dual potential beta=-kappa log(q/nu).
        # Optimal row potential uses LSE, giving a valid dual lower bound.
        with np.errstate(over="ignore", invalid="ignore"):
            beta = -kappa*(np.log(q)-np.log(b))
            score = np.log(b)[None]+(beta[None]-shifted_cost)/tau
            alpha = c.min(1)-tau*logsumexp(score, axis=1)
            dual = float(alpha@a-tau*(a.sum()-a.sum()*b.sum())-kappa*(q.sum()-b.sum()))
        raw_gap = float(objective-dual)
        rounding = 256*np.finfo(np.float64).eps*(1+abs(objective)+abs(dual))
        if not np.isfinite(dual) or not np.isfinite(raw_gap):
            gap, gap_status = None, "UNAVAILABLE_NUMERICAL_DUAL"
        elif raw_gap < -rounding:
            gap, gap_status = None, "INVALID_NEGATIVE_GAP"
        else:
            gap, gap_status = max(0., raw_gap), "AVAILABLE"
        objective_role = "ORIGINAL_FINITE_KL_OBJECTIVE"
    return {"coupling": pi, "log_coupling": log_pi.copy(), "column_mass": q,
            "objective": objective, "objective_role": objective_role,
            "row_residual": row_residual, "column_residual": col_residual,
            "column_relative_residual": col_relative, "stationarity_residual": stat_residual,
            "hard_separability_residual": separability, "dual_objective": dual,
            "duality_gap": gap, "raw_duality_gap": raw_gap, "gap_status": gap_status,
            "materialization_failure": False}


def solve_soft_transport(cost, mu, nu, tau, kappa, maxiter=10000, tol=1e-9):
    """Deterministic log-domain scaling with explicit convergence/failure status.

    One sweep updates u then v, and a fresh row projection precedes EVERY
    diagnostic. No epsilon floors/annealing/restarts/outer optimization.
    Strict materialization policy: a current iterate's active mass below the
    normal float64 range is reported as NUMERICAL_UNDERFLOW. This does not
    establish that the optimum is unmaterializable; no converged zero column.
    Infinity is a separately labelled balanced entropic control.
    """
    c, a, b, tau, kappa = _problem(cost, mu, nu, tau, kappa)
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or not 1 <= maxiter <= 10000:
        raise ValueError("maxiter must be an integer in [1,10000]")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite positive")
    hard = np.isinf(kappa)
    gamma = 1. if hard else (0. if kappa == 0 else 1./(1.+tau/kappa))
    log_a, log_b = np.log(a), np.log(b)
    with np.errstate(over="ignore", invalid="ignore"):
        centered = c-c.min(1, keepdims=True)
        log_kernel = log_a[:, None]+log_b[None]-centered/tau
    log_v = np.zeros_like(b)
    common = {"converged": False, "status": "MAXITER_EXHAUSTED", "iterations": 0,
              "maxiter": int(maxiter), "tol": tol, "gamma": gamma,
              "mode": "hard_column_control" if hard else "finite_soft_columns",
              "objective_evaluations": 0, "row_projections": 0,
              "line_search_evaluations": 0, "dtype": "float64",
              "underflow_policy": "Reject current iterate's unmaterializable or subnormal positive coupling; no claim about optimum; no epsilon/zeros",
              "numerical_convergence_is_exact_theorem": False}
    if not np.isfinite(log_kernel).all():
        common.update({"status": "NUMERICAL_FAILURE", "failure_reason": "Cost/tau or row-offset arithmetic exceeded float64 log range"})
        common.update(_diagnostics(np.full_like(c, np.nan), c, a, b, tau, kappa))
        return common
    stat_scale = 1.+float(np.max(np.abs(centered)))+tau+(0. if hard else kappa)
    if not np.isfinite(stat_scale):
        common.update({"status": "NUMERICAL_FAILURE", "failure_reason": "Stationarity tolerance scale exceeded float64 range"})
        common.update(_diagnostics(np.full_like(c, np.nan), c, a, b, tau, kappa))
        return common
    for iteration in range(1, int(maxiter)+1):
        log_u = log_a-logsumexp(log_kernel+log_v[None], axis=1)
        if hard or kappa > 0:
            log_v = gamma*(log_b-logsumexp(log_kernel+log_u[:, None], axis=0))
        else:
            log_v.fill(0.)
        # Project using final updated v; reported q/residuals use this Pi.
        row_scores = log_kernel+log_v[None]
        log_pi = log_a[:, None]+row_scores-logsumexp(row_scores, axis=1, keepdims=True)
        diagnostic = _diagnostics(log_pi, c, a, b, tau, kappa)
        common.update(diagnostic)
        common["iterations"] = iteration
        common["row_projections"] = 2*iteration  # update u and final output row projection
        if diagnostic["materialization_failure"]:
            common.update({"status": "NUMERICAL_UNDERFLOW", "failure_reason": "Current iterate's active positive mass is below reliable normal float64 range; no claim about optimum; no field released"})
            return common
        common["objective_evaluations"] += 1
        if not np.isfinite(diagnostic["objective"]) or not np.isfinite(diagnostic["stationarity_residual"]):
            common.update({"status": "NUMERICAL_FAILURE", "failure_reason": "Nonfinite final objective or stationarity residual"})
            return common
        feasible = diagnostic["row_residual"] <= min(tol, 1e-12)
        stationary = diagnostic["stationarity_residual"] <= tol*stat_scale
        if hard:
            converged = feasible and stationary and diagnostic["column_relative_residual"] <= min(tol, 1e-12)
        else:
            converged = (feasible and stationary and diagnostic["gap_status"] == "AVAILABLE"
                         and diagnostic["duality_gap"] <= tol*(1+abs(diagnostic["objective"])))
        if converged:
            common.update({"converged": True, "status": "CONVERGED", "failure_reason": None})
            return common
    common["failure_reason"] = "Finite sweep budget exhausted before all fresh residual/gap criteria passed"
    return common


def barycentric_readout(coupling, mu, reference_values):
    """Unscaled query-independent fractions [N]; reference values are fitting-only objects.

    Scale s is applied externally after this fraction readout. No target RNA,
    query or eligible totals are accepted. Tiny rounding overshoot (<=1e-12)
    is clamped to the reference range; larger convex-range error is rejected.
    """
    a = _mass(mu, "mu")
    r = np.asarray(reference_values, dtype=np.float64)
    if r.ndim != 1 or r.size < 1 or not np.isfinite(r).all() or np.any(r < 0) or np.any(r > 1):
        raise ValueError("reference_values must be finite fractions [K] in [0,1]")
    pi = _coupling(coupling, (a.size, r.size))
    if np.max(np.abs(pi.sum(1)-a)/a) > 1e-12:
        raise ValueError("Readout requires the declared row spatial mass")
    field = pi@r/a
    low, high = float(r.min()), float(r.max())
    if np.any(field < low-1e-12) or np.any(field > high+1e-12):
        raise FloatingPointError("Barycentric field violates reference convex range")
    return np.clip(field, low, high)


def predict_transport_field(cost, mu, nu, reference_values, tau, kappa,
                            maxiter=10000, tol=1e-9):
    """Return native fraction only when numerical criteria passed; failed field is None."""
    result = solve_soft_transport(cost, mu, nu, tau, kappa, maxiter=maxiter, tol=tol)
    field = barycentric_readout(result["coupling"], mu, reference_values) if result["converged"] else None
    return {"field": field, "solver": result}
