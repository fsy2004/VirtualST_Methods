"""D137 guarded mean and exact hard-max correction on immutable full773 stats.

One SLSQP concave-dual stage, then a fixed primal epigraph stage for every
ordinary hardmax fit. Their combined caps remain300 iterations/800 kernels.
No entropy, rank truncation, failure-triggered restart or fallback.
The mean control delegates to the immutable accepted D135 implementation.
Every new-arm fit gets one original-coordinate native radial construction and
one fresh native/band/weak-dual-gap certificate; infeasibility stays explicit.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from src import m1_relative_risk_learner_v2 as old

FeatureMap = old.FeatureMap
FittingPreparation = old.FittingPreparation
CorrectionModel = old.CorrectionModel
NumericalFailure = old.NumericalFailure
ImagePatient = old.ImagePatient
FitTruth = old.FitTruth
DIMENSION = old.DIMENSION
prepare_fitting = old.prepare_fitting

GUARD = "GUARDED_MEAN_REPORT_CORRECTION"
HARD_MAX = "DIRECT_HARD_MAX_RELATIVE_CORRECTION"
MEAN = "MEAN_TRUST_CORRECTION"
ARMS = (GUARD, HARD_MAX, MEAN)
LAMBDA_MENU = (.001, .01, .1, 1.)
MAX_ITERATIONS = 300
MAX_JOINT_EVALUATIONS = 800
DUAL_FTOL = 1e-15
FEASIBILITY_REL = 1e-9
BAND_REL = 1e-9
GAP_REL = 1e-7
LINEAR_REL = 1e-9
SIMPLEX_SUM_TOL = 1e-12
EIG_ERROR_FACTOR = 128.


def _bump(counters, key):
    counters[key] = counters.get(key, 0)+1


def _layout(prep):
    nonzero = np.flatnonzero(prep.r != 0)
    equal = np.flatnonzero(prep.r == 0)
    return nonzero, equal, np.minimum(0., 2*prep.r), np.maximum(0., 2*prep.r)


def _multipliers(prep, arm, x):
    m = len(prep.r)
    if arm == HARD_MAX:
        return x[:-1], float(x[-1]), np.zeros(m), np.zeros(m), np.zeros(m)
    if arm == MEAN:
        return np.full(m, 1/m), float(x[-1]), np.zeros(m), np.zeros(m), np.zeros(m)
    nz, eq, _, _ = _layout(prep)
    k = len(nz)
    alpha, beta, eta = np.zeros(m), np.zeros(m), np.zeros(m)
    alpha[nz], beta[nz] = x[:k], x[k:2*k]
    eta[nz] = alpha[nz]-beta[nz]
    eta[eq] = x[2*k:2*k+len(eq)]
    return np.full(m, 1/m), float(x[-1]), alpha, beta, eta


def _dual(prep, arm, lambda_, x, counters):
    """Analytic dual and envelope gradient in an exact orthogonal basis."""
    pi, mu, alpha, beta, eta = _multipliers(prep, arm, x)
    diagonal = lambda_+mu*prep.eigenvalues
    if (np.any(diagonal <= 0) or not np.isfinite(diagonal).all()
            or np.any(pi < 0) or mu < 0):
        raise NumericalFailure("INVALID_SPECTRAL_DUAL_DOMAIN")
    b = prep.rotated_T.T @ (pi*prep.r-.5*eta)+mu*prep.rotated_h
    inv_b = b/diagonal
    U = prep.rotated_T.T*np.sqrt(pi)
    inv_U = U/diagonal[:, None]
    _bump(counters, "dual_cholesky_calls")
    factor = cho_factor(np.eye(len(pi))+U.T @ inv_U, lower=True, check_finite=True)
    _bump(counters, "dual_linear_solves")
    w = inv_b-inv_U @ cho_solve(factor, U.T @ inv_b, check_finite=True)
    z = prep.rotated_T @ w
    losses = z*z-2*prep.r*z
    q = float(np.sum(prep.eigenvalues*w*w)-2*prep.rotated_h @ w)
    if arm == HARD_MAX:
        value = -float(b @ w)
        gradient = np.r_[losses, q]
    else:
        nz, eq, lower, upper = _layout(prep)
        value = -float(b @ w)-float(alpha @ upper)+float(beta @ lower)
        gradient = np.r_[z[nz]-upper[nz], lower[nz]-z[nz], z[eq], q]
    return value, gradient, w


def _normalize_pi(x, diagnostics):
    """Deterministic finite-simplex representation, not a fit/restart."""
    pi = np.array(x[:-1], dtype=float, copy=True)
    total = math.fsum(float(v) for v in pi)
    if (not np.isfinite(pi).all() or np.any(pi < 0)
            or not np.isfinite(total) or total <= 0
            or abs(total-1.) > SIMPLEX_SUM_TOL):
        raise NumericalFailure("INVALID_HARD_MAX_SIMPLEX")
    before = pi.copy()
    pi /= total
    j = int(np.argmax(pi))
    pi[j] += 1.-math.fsum(float(v) for v in pi)
    if np.any(pi < 0):
        raise NumericalFailure("INVALID_NORMALIZED_HARD_MAX_SIMPLEX")
    diagnostics["simplex_normalization"] = {
        "pre_sum": total, "post_sum": math.fsum(float(v) for v in pi),
        "norm_motion": float(np.linalg.norm(pi-before))}
    return np.r_[pi, x[-1]]


def _native_spectral_floor(prep, counters):
    """Full reconstruction/orthogonality bound; no eigenvalue projection.

    H=V diag(d) V' + R.  The negative part is bounded below by
    min(0,min(d))*(1+||VV'-I||), then subtract ||R||.  Symmetric
    operator norms are bounded by row-sum norms with floating allowances.
    """
    _bump(counters, "native_spectral_checks")
    eps = np.finfo(float).eps
    gamma = (8*DIMENSION*eps)/(1-8*DIMENSION*eps)
    V, d = prep.eigenvectors, prep.eigenvalues
    reconstruction = (V*d) @ V.T
    orthogonal_product = V @ V.T
    absolute_reconstruction = (np.abs(V)*np.abs(d)) @ np.abs(V).T
    absolute_orthogonal_product = np.abs(V) @ np.abs(V).T
    counters["native_spectral_dense_matmuls"] = counters.get("native_spectral_dense_matmuls", 0)+4
    reconstruction_error = float(np.max(np.sum(
        np.abs(prep.H-reconstruction)+gamma*(np.abs(prep.H)+absolute_reconstruction), axis=1)))
    orthogonality_error = float(np.max(np.sum(
        np.abs(orthogonal_product-np.eye(DIMENSION))
        +gamma*(np.eye(DIMENSION)+absolute_orthogonal_product), axis=1)))
    reconstruction_error = float(np.nextafter(reconstruction_error*(1+gamma), np.inf))
    orthogonality_error = float(np.nextafter(orthogonality_error*(1+gamma), np.inf))
    floor = min(0., float(np.min(d)))*(1+orthogonality_error)-reconstruction_error
    floor = float(np.nextafter(floor, -np.inf))
    if not np.isfinite([floor, reconstruction_error, orthogonality_error]).all():
        raise NumericalFailure("NONFINITE_NATIVE_SPECTRAL_BOUND")
    return floor, reconstruction_error, orthogonality_error


def _fresh_certificate(prep, w, arm, lambda_, x, counters):
    """Original-coordinate weak-dual bound with residual and roundoff allowance.

    No finite-multiplier attainment assumption is needed for a valid lower bound.
    A conservative fresh spectral floor is used in the residual quadratic bound.
    """
    _bump(counters, "fresh_certificates")
    pi, mu, alpha, beta, eta = _multipliers(prep, arm, x)
    lower, upper = np.minimum(0., 2*prep.r), np.maximum(0., 2*prep.r)
    z = prep.T @ w
    losses = z*z-2*prep.r*z
    primal = float((np.mean(losses) if arm in (GUARD, MEAN) else np.max(losses))
                   +lambda_*float(w @ w))
    Hw = prep.H @ w
    q = float(w @ Hw-2*prep.h @ w)
    upper_error = float(max(0., np.max(z-upper)))
    lower_error = float(max(0., np.max(lower-z)))
    band_tol = BAND_REL*(1+float(max(np.max(np.abs(lower)), np.max(np.abs(upper)))))
    K = lambda_*np.eye(DIMENSION)+(prep.T.T*pi) @ prep.T+mu*prep.H
    K = (K+K.T)/2
    b = prep.T.T @ (pi*prep.r-.5*eta)+mu*prep.h
    _bump(counters, "certificate_cholesky_calls")
    factor = cho_factor(K, lower=True, check_finite=True)
    _bump(counters, "certificate_linear_solves")
    solved = cho_solve(factor, b, check_finite=True)
    Ksolved = K @ solved
    residual = Ksolved-b
    linear_residual = float(np.linalg.norm(residual)/(1+np.linalg.norm(b)))
    eps = np.finfo(float).eps
    gamma = (8*DIMENSION*eps)/(1-8*DIMENSION*eps)
    h_floor, reconstruction_error, orthogonality_error = _native_spectral_floor(prep, counters)
    absolute_report_gram = (np.abs(prep.T.T)*np.abs(pi)) @ np.abs(prep.T)
    counters["certificate_report_gram_products"] = counters.get("certificate_report_gram_products", 0)+2
    assembly_error = gamma*(lambda_+float(np.linalg.norm(absolute_report_gram, ord=np.inf))
                            +abs(mu)*float(np.linalg.norm(prep.H, ord=np.inf)))
    assembly_error = float(np.nextafter(assembly_error*(1+gamma), np.inf))
    spectral_floor = float(np.nextafter(lambda_+mu*h_floor-assembly_error, -np.inf))
    if not np.isfinite(spectral_floor) or spectral_floor <= 0:
        raise NumericalFailure("FRESH_POSITIVE_SPECTRAL_FLOOR_REJECTED")
    absolute_Kx = np.abs(K) @ np.abs(solved)
    absolute_b = np.abs(prep.T.T) @ (np.abs(pi*prep.r)+.5*np.abs(eta))+abs(mu)*np.abs(prep.h)
    b_assembly_error = gamma*float(np.linalg.norm(absolute_b))*(1+gamma)
    solved_norm = float(np.linalg.norm(solved))
    residual_error = (gamma*float(np.linalg.norm(absolute_Kx+np.abs(b)))
                      +b_assembly_error+assembly_error*solved_norm)
    residual_bound = float(np.linalg.norm(residual))+residual_error
    quadratic_upper = float(2*b @ solved-solved @ Ksolved
                            +residual_bound**2/spectral_floor)
    offset = -float(alpha @ upper)+float(beta @ lower) if arm == GUARD else 0.
    absolute_quadratic = float(np.abs(solved) @ absolute_Kx)
    allowance = gamma*(1+abs(primal)+abs(offset)
                       +2*float(np.abs(b) @ np.abs(solved))+absolute_quadratic
                       +residual_bound**2/spectral_floor)
    allowance += 2*b_assembly_error*solved_norm+assembly_error*solved_norm**2
    counters["certificate_full_matrix_matvecs"] = counters.get("certificate_full_matrix_matvecs", 0)+3
    dual_unrounded = offset-quadratic_upper
    bound = dual_unrounded-allowance
    gap = primal-bound
    gap_tol = GAP_REL*(1+abs(primal)+prep.N0)
    native_tol = FEASIBILITY_REL*(1+prep.N0)
    dual_ok = bool(mu >= 0 and np.all(alpha >= 0) and np.all(beta >= 0)
                   and np.isfinite(x).all())
    if arm == HARD_MAX:
        dual_ok = dual_ok and bool(np.all(pi >= 0)
                                  and abs(math.fsum(float(v) for v in pi)-1.) <= SIMPLEX_SUM_TOL)
    stationarity = 2*(lambda_*w+prep.T.T @ (pi*(z-prep.r))
                      +mu*(Hw-prep.h))+(prep.T.T @ eta if arm == GUARD else 0.)
    finite = bool(np.isfinite([primal, q, gap, bound, allowance, linear_residual]).all()
                  and np.isfinite(w).all())
    accepted = bool(finite and dual_ok and q <= native_tol
                    and (arm != GUARD or max(upper_error, lower_error) <= band_tol)
                    and linear_residual <= LINEAR_REL and -gap_tol <= gap <= gap_tol)
    return {
        "accepted": accepted, "certificate_type": "FRESH_ORIGINAL_WEAK_DUAL",
        "primal": primal, "dual_lower_bound": bound, "dual_unrounded": dual_unrounded,
        "gap": gap, "gap_tolerance": gap_tol, "roundoff_allowance": allowance,
        "native_q": q, "N0": prep.N0, "native_multiplier": mu,
        "native_feasibility_tolerance": native_tol,
        "band_checked": arm == GUARD, "band_lower": lower.tolist(),
        "band_upper": upper.tolist(), "band_predictions": z.tolist(),
        "band_upper_violation": upper_error, "band_lower_violation": lower_error,
        "band_feasibility_tolerance": band_tol,
        "upper_multipliers": alpha.tolist(), "lower_multipliers": beta.tolist(),
        "equality_indices": np.flatnonzero(prep.r == 0).tolist(),
        "free_equality_multipliers": eta[prep.r == 0].tolist() if arm == GUARD else [],
        "dual_feasible": dual_ok, "patient_weights": pi.tolist(),
        "report_losses": losses.tolist(), "stationarity_norm": float(np.linalg.norm(stationarity)),
        "linear_residual": linear_residual, "linear_residual_tolerance": LINEAR_REL,
        "native_spectral_lower_floor": h_floor,
        "native_eigen_reconstruction_error_bound": reconstruction_error,
        "native_eigen_orthogonality_error_bound": orthogonality_error,
        "K_assembly_error_bound": assembly_error, "b_assembly_error_bound": b_assembly_error,
        "spectral_lower_floor": spectral_floor, "residual_norm_bound": residual_bound,
        "coefficient_norm": float(np.linalg.norm(w)),
        "hard_max_duality_slack": float(np.max(losses)-pi @ losses) if arm == HARD_MAX else None}


def _zero_certificate(prep, arm, lambda_, counters):
    _bump(counters, "fresh_certificates")
    # The immutable null-space checker validates native/report support; this is
    # not an arbitrary zero fallback. Its objective at zero is also zero here.
    cert = old._non_slater_certificate(prep, old.ARMS[1], lambda_, None)
    cert.update(arm=arm, band_checked=arm == GUARD,
                band_upper_violation=0., band_lower_violation=0.,
                band_feasibility_tolerance=BAND_REL*(1+2*float(np.max(np.abs(prep.r)))))
    _bump(counters, "nullspace_certificates")
    return cert


def _epigraph_kernel(prep, state, lambda_, counters):
    """Full original-coordinate objective/constraints and analytic Jacobians."""
    w, level = state[:-1], float(state[-1])
    Hw = prep.H @ w
    _bump(counters, "primal_full_H_matvecs")
    z = prep.T @ w
    _bump(counters, "primal_report_matvecs")
    losses = z*z-2*prep.r*z
    q = float(w @ Hw-2*prep.h @ w)
    value = float(level+lambda_*float(w @ w))
    gradient = np.r_[2*lambda_*w, 1.]
    constraints = np.r_[level-losses, -q]
    jacobian = np.vstack((np.column_stack((-2*(z-prep.r)[:, None]*prep.T,
                                          np.ones(len(z)))),
                          np.r_[2*(prep.h-Hw), 0.]))
    if (not np.isfinite(value) or not np.isfinite(gradient).all()
            or not np.isfinite(constraints).all() or not np.isfinite(jacobian).all()):
        raise NumericalFailure("NONFINITE_PRIMAL_EPIGRAPH_KERNEL")
    return value, gradient, constraints, jacobian


def _polish_hard_max(prep, w, lambda_, counters, diag):
    """One mandatory epigraph phase; retain the original feasible dual tuple.

    Each fresh exact-state kernel is charged once. Separate SciPy callback
    requests and cache hits are recorded; cache equality is exact, never close.
    Internal dense SLSQP QP/BFGS work is uninstrumented and not a small oracle.
    """
    remaining = MAX_ITERATIONS-counters["optimizer_iterations"]
    if remaining <= 0 or counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
        raise NumericalFailure("NO_REMAINING_PRIMAL_EPIGRAPH_ALLOWANCE")
    z = prep.T @ w
    _bump(counters, "primal_initial_report_matvecs")
    start = np.r_[w, float(np.max(z*z-2*prep.r*z))]
    if not np.isfinite(start).all():
        raise NumericalFailure("NONFINITE_PRIMAL_EPIGRAPH_INITIAL_STATE")
    stage = {"state": "STARTED", "fixed_every_ordinary_hardmax": True,
             "initial_level": float(start[-1]), "initial_coefficient_norm": float(np.linalg.norm(w)),
             "remaining_iterations_at_entry": remaining,
             "remaining_joint_kernels_at_entry": MAX_JOINT_EVALUATIONS-counters["joint_evaluations"],
             "internal_SLSQP_QP_cost_instrumented": False}
    diag["primal_epigraph_stage"] = stage
    cache_state, cache_result = None, None

    def kernel(state, request):
        nonlocal cache_state, cache_result
        _bump(counters, "primal_"+request+"_requests")
        if cache_state is not None and np.array_equal(state, cache_state):
            _bump(counters, "primal_kernel_cache_hits")
            return cache_result
        if counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
            raise NumericalFailure("JOINT_EVALUATION_CAP_PRIMAL_EPIGRAPH")
        _bump(counters, "joint_evaluations")
        _bump(counters, "primal_joint_evaluations")
        cache_state = np.array(state, dtype=float, copy=True)
        cache_result = _epigraph_kernel(prep, cache_state, lambda_, counters)
        return cache_result

    def objective(state):
        value, gradient, _, _ = kernel(state, "objective")
        return value, gradient

    def objective_jacobian(state):
        return kernel(state, "objective_jacobian")[1]

    def constraints(state):
        return kernel(state, "constraint")[2]

    def constraint_jacobian(state):
        return kernel(state, "constraint_jacobian")[3]

    def callback(_):
        _bump(counters, "optimizer_iterations")
        _bump(counters, "primal_optimizer_iterations")
        if counters["optimizer_iterations"] > MAX_ITERATIONS:
            raise NumericalFailure("OPTIMIZER_ITERATION_CAP_PRIMAL_EPIGRAPH")

    # Separate fun/jac requests expose cache behavior without a second kernel.
    _bump(counters, "primal_optimizer_invocations")
    result = minimize(lambda state: objective(state)[0], start, method="SLSQP",
                      jac=objective_jacobian,
                      constraints=({"type": "ineq", "fun": constraints,
                                    "jac": constraint_jacobian},),
                      callback=callback,
                      options={"maxiter": remaining, "ftol": DUAL_FTOL, "disp": False})
    final = np.array(result.x, dtype=float, copy=True)
    if not np.isfinite(final).all():
        raise NumericalFailure("NONFINITE_PRIMAL_EPIGRAPH_FINAL_STATE")
    value, _, violations, _ = kernel(final, "final")
    stage.update(state="RETURNED_BEFORE_ORIGINAL_CERTIFICATE",
                 optimizer_success=bool(result.success), optimizer_status=int(result.status),
                 optimizer_message=str(result.message), optimizer_level=float(final[-1]),
                 epigraph_objective=value,
                 epigraph_max_violation=float(max(0., -np.min(violations[:-1]))),
                 native_q=float(-violations[-1]),
                 coefficient_norm_motion=float(np.linalg.norm(final[:-1]-w)))
    # Fresh original max(E), not the optimizer's auxiliary level, certifies w.
    return final[:-1]


def fit_correction(prep, arm, lambda_, tau=None):
    """Registered finite estimator; all failures retain diagnostics."""
    counters = {"fit_calls": 1, "optimizer_iterations": 0, "joint_evaluations": 0,
                "fresh_certificates": 0, "dual_cholesky_calls": 0,
                "dual_linear_solves": 0, "certificate_cholesky_calls": 0,
                "certificate_linear_solves": 0, "native_spectral_checks": 0,
                "native_spectral_dense_matmuls": 0, "certificate_report_gram_products": 0,
                "certificate_full_matrix_matvecs": 0,
                "native_restoration_checks": 0, "native_restoration_applications": 0,
                "native_restoration_matvecs": 0, "nullspace_certificates": 0,
                "dual_optimizer_invocations": 0, "dual_optimizer_iterations": 0,
                "dual_joint_evaluations": 0, "primal_optimizer_invocations": 0,
                "primal_optimizer_iterations": 0, "primal_joint_evaluations": 0,
                "primal_objective_requests": 0, "primal_objective_jacobian_requests": 0,
                "primal_constraint_requests": 0, "primal_constraint_jacobian_requests": 0,
                "primal_final_requests": 0, "primal_kernel_cache_hits": 0,
                "primal_full_H_matvecs": 0, "primal_report_matvecs": 0,
                "primal_initial_report_matvecs": 0}
    diag = {"status": "STARTED", "counters": counters,
            "solver": "SLSQP_CONCAVE_DUAL_NO_RESTART",
            "initial_primal": "zero", "initial_dual": "zero_band_multipliers,uniform_pi,mu0"}
    try:
        if not isinstance(prep, FittingPreparation) or arm not in ARMS:
            raise ValueError("registered immutable preparation and exact arm required")
        lambda_ = float(lambda_)
        if lambda_ not in LAMBDA_MENU or tau is not None:
            raise ValueError("frozen fourlambda menu and tauNone required")
        if arm == MEAN:
            model = old.fit_correction(prep, MEAN, lambda_, None)
            legacy_certificate = model.diagnostics["certificate"]
            legacy_counters = dict(model.diagnostics["counters"])
            defaults = counters
            counters = dict(legacy_counters)
            for key, value in defaults.items():
                counters.setdefault(key, value)
            diag = model.diagnostics
            diag["counters"] = counters
            diag["immutable_mean_certificate"] = legacy_certificate
            diag["immutable_mean_counters"] = legacy_counters
            diag["delegated_mean_control"] = {
                "implementation": "immutable85472ec7_D135_mean",
                "public_fit_count": 1, "nested_call_double_counted": False}
            if model.status == "ZERO_CORRECTION":
                if not (np.all(prep.h == 0) and np.all(model.coef == 0)
                        and legacy_certificate["accepted"]
                        and legacy_certificate["certificate_type"] == "EXACT_ZERO_H_NULLSPACE"):
                    raise NumericalFailure("INVALID_DELEGATED_MEAN_ZERO_CERTIFICATE")
                counters["nullspace_certificates"] = 1
                diag["strengthened_mean_acceptance"] = "LEGITIMATE_EXACT_ZERO_H_NULLSPACE_RETAINED"
            else:
                # Executed immutable mean branches: one small solve per joint
                # evaluation and one full original certificate. Charge these
                # source-derived operations plus the additional new certificate.
                counters["dual_cholesky_calls"] = legacy_counters["joint_evaluations"]
                counters["dual_linear_solves"] = legacy_counters["joint_evaluations"]
                counters["certificate_cholesky_calls"] = 1
                counters["certificate_linear_solves"] = 1
                counters["certificate_report_gram_products"] = 1
                counters["certificate_full_matrix_matvecs"] = 5
                x = np.array([float(legacy_certificate["native_multiplier"])])
                cert = _fresh_certificate(prep, model.coef, MEAN, lambda_, x, counters)
                diag["certificate"] = cert
                diag["strengthened_mean_acceptance"] = "UNCHANGED_COEFFICIENT_FRESH_WEAK_BOUND"
                if not cert["accepted"]:
                    raise NumericalFailure("STRENGTHENED_MEAN_CERTIFICATE_REJECTED")
            return model
        if np.all(prep.h == 0):
            cert = _zero_certificate(prep, arm, lambda_, counters)
            diag["certificate"] = cert
            if not cert["accepted"]:
                raise NumericalFailure("NON_SLATER_NULLSPACE_CERTIFICATE_REJECTED")
            w = np.zeros(DIMENSION)
            diag["status"] = "ZERO_CORRECTION"
        else:
            m = len(prep.r)
            if arm == HARD_MAX:
                diag["solver"] = "FIXED_DUAL_THEN_FULL_PRIMAL_EPIGRAPH_NO_RESTART"
            if arm == GUARD:
                nz, eq, _, _ = _layout(prep)
                start = np.zeros(2*len(nz)+len(eq)+1)
                bounds = [(0., None)]*(2*len(nz))+[(None, None)]*len(eq)+[(0., None)]
                constraints = ()
            else:
                start = np.r_[np.full(m, 1/m), 0.]
                bounds = [(0., 1.)]*m+[(0., None)]
                constraints = ({"type": "eq", "fun": lambda x: float(np.sum(x[:-1])-1.),
                                "jac": lambda x: np.r_[np.ones(m), 0.]},)

            def joint(x):
                if counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
                    raise NumericalFailure("JOINT_EVALUATION_CAP")
                _bump(counters, "joint_evaluations")
                _bump(counters, "dual_joint_evaluations")
                value, gradient, _ = _dual(prep, arm, lambda_, x, counters)
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise NumericalFailure("NONFINITE_DUAL_EVALUATION")
                return -value, -gradient

            def callback(_):
                _bump(counters, "optimizer_iterations")
                _bump(counters, "dual_optimizer_iterations")
                if counters["optimizer_iterations"] > MAX_ITERATIONS:
                    raise NumericalFailure("OPTIMIZER_ITERATION_CAP")

            _bump(counters, "dual_optimizer_invocations")
            result = minimize(joint, start, method="SLSQP", jac=True, bounds=bounds,
                              constraints=constraints, callback=callback,
                              options={"maxiter": MAX_ITERATIONS, "ftol": DUAL_FTOL, "disp": False})
            diag.update(optimizer_success=bool(result.success), optimizer_status=int(result.status),
                        optimizer_message=str(result.message))
            x = np.array(result.x, dtype=float, copy=True)
            if arm == HARD_MAX:
                x = _normalize_pi(x, diag)
            if counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
                raise NumericalFailure("JOINT_EVALUATION_CAP_BEFORE_FINAL")
            _bump(counters, "joint_evaluations")
            _bump(counters, "dual_joint_evaluations")
            _, _, rotated = _dual(prep, arm, lambda_, x, counters)
            w = prep.eigenvectors @ rotated
            if arm == HARD_MAX:
                w = _polish_hard_max(prep, w, lambda_, counters, diag)
            diag["native_restoration"] = {}
            w, restoration = old._restore_native_feasibility(prep, w, counters,
                                                             diag["native_restoration"])
            cert = _fresh_certificate(prep, w, arm, lambda_, x, counters)
            diag["certificate"] = cert
            restoration["post_q"] = cert["native_q"]
            if not cert["accepted"]:
                raise NumericalFailure("FRESH_GUARD_OR_HARD_MAX_CERTIFICATE_REJECTED")
            diag["status"] = "CONVERGED"
        return CorrectionModel(prep.feature_map, prep.sigma, w, prep.patients,
                               arm, lambda_, None, prep.c_F, diag)
    except Exception as exc:
        diag["status"] = "UNCERTAIN_COMPUTATION_NOT_EFFICACY"
        diag["failure"] = getattr(exc, "code", type(exc).__name__)
        if isinstance(exc, NumericalFailure):
            if arm == MEAN and exc.diagnostics:
                raise
            exc.diagnostics = diag
            raise
        raise NumericalFailure(type(exc).__name__+": "+str(exc), diag) from exc


def predict_correction(model, image, baseline_packet, alpha=1.):
    if isinstance(model, CorrectionModel) and model.arm in (GUARD, HARD_MAX) and float(alpha) != 1.:
        raise ValueError("guarded mean and hardmax deployment alpha fixed1")
    return old.predict_correction(model, image, baseline_packet, alpha=alpha)


def model_snapshot(model):
    return old.model_snapshot(model)
