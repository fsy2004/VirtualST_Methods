"""D135 versioned convex native-trust correction, with one radial restoration.

An orthogonal eigensystem plus Woodbury evaluates the *same* 773-dimensional
dual. Acceptance independently rebuilds the original-coordinate full matrix.
No rank truncation, whitening, retries or solver fallback. One original-coordinate
native restoration precedes the unchanged fresh certificate in ordinary fits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize, brentq
from scipy.special import logsumexp, softmax, xlogy

from src.m1_soft_reference_learner import ImagePatient, FitTruth

DIMENSION = 773
ARMS = ("RELATIVE_REPORT_DRO", "MEAN_TRUST_CORRECTION", "ABSOLUTE_REPORT_DRO")
ROBUST_MENU = ((.01, .1), (.01, 1.), (1., .1), (1., 1.))
MEAN_MENU = (.001, .01, .1, 1.)
MAX_ITERATIONS = 300
MAX_JOINT_EVALUATIONS = 800
FEASIBILITY_REL = 1e-9
GAP_REL = 1e-7
LINEAR_REL = 1e-9
# Frozen numerical conventions, unrelated to observed efficacy.
NULL_EIG_FACTOR = 128.0  # factor * eps * dimension * max(1, ||H||_2)
NULL_REPORT_REL = 1e-10
SIMPLEX_LOWER = 1e-15  # computational domain only; full-estimator gap required
DUAL_FTOL = 1e-15


class NumericalFailure(RuntimeError):
    def __init__(self, code, diagnostics=None):
        self.code = code
        self.diagnostics = {} if diagnostics is None else diagnostics
        super().__init__(code)


def _frozen(value):
    out = np.array(value, dtype=float, copy=True)
    out.setflags(write=False)
    return out


def _raw_features(image):
    if not isinstance(image, ImagePatient):
        raise TypeError("ImagePatient only; no truth or report query input")
    return np.column_stack((np.ones(len(image.embeddings)), image.embeddings,
                            np.nan_to_num(image.relative_depth, nan=0.),
                            image.anchored_tumor, image.tumor, image.stroma))


@dataclass(frozen=True)
class FeatureMap:
    patients: tuple[str, ...]
    mean: np.ndarray
    sd: np.ndarray

    def __post_init__(self):
        mean, sd = _frozen(self.mean), _frozen(self.sd)
        if (mean.shape != (DIMENSION,) or sd.shape != (DIMENSION,)
                or not np.isfinite(mean).all() or not np.isfinite(sd).all()
                or np.any(sd <= 0) or mean[0] != 0 or sd[0] != 1):
            raise ValueError("invalid frozen full773 feature map")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "sd", sd)

    @classmethod
    def fit(cls, images):
        if not isinstance(images, Mapping) or not images:
            raise ValueError("nonempty fitting image dictionary required")
        keys = tuple(sorted(images))
        if any(not isinstance(images[p], ImagePatient) or images[p].patient != p for p in keys):
            raise ValueError("image keys must equal patient IDs")
        mean = sum(_raw_features(images[p]).mean(axis=0) for p in keys) / len(keys)
        variance = sum(np.mean((_raw_features(images[p])-mean)**2, axis=0)
                       for p in keys) / len(keys)
        sd = np.sqrt(variance)
        sd[sd < 1e-12] = 1.
        mean[0], sd[0] = 0., 1.
        return cls(keys, mean, sd)

    def transform(self, image):
        phi = (_raw_features(image)-self.mean)/self.sd
        if phi.shape[1] != DIMENSION or not np.isfinite(phi).all():
            raise NumericalFailure("NONFINITE_FULL_FEATURES")
        return phi


def _baseline_field(value, n):
    # Preparation receives p -> complete clipped field, not a baseline model.
    out = np.asarray(value, dtype=float)
    if (out.shape != (n,) or not np.isfinite(out).all()
            or np.any(out < 0) or np.any(out > 1)):
        raise ValueError("complete baseline field must be finite bounded full native[N]")
    return out


@dataclass(frozen=True)
class FittingPreparation:
    feature_map: FeatureMap
    sigma: float
    c_F: float
    H: np.ndarray
    h: np.ndarray
    N0: float
    T: np.ndarray
    r: np.ndarray
    patients: tuple[str, ...]
    report_patients: tuple[str, ...]
    native_counts: tuple[int, ...]
    eigenvalues: np.ndarray = field(init=False, repr=False)
    eigenvectors: np.ndarray = field(init=False, repr=False)
    rotated_T: np.ndarray = field(init=False, repr=False)
    rotated_h: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if (len(self.patients) < 4 or len(self.report_patients) < 3
                or tuple(sorted(self.patients)) != self.patients
                or self.feature_map.patients != self.patients
                or len(set(self.report_patients)) != len(self.report_patients)
                or not set(self.report_patients).issubset(self.patients)
                or len(self.native_counts) != len(self.patients)
                or min(self.native_counts) < 1
                or not np.isfinite([self.sigma, self.c_F, self.N0]).all()
                or self.sigma < 1e-6 or self.c_F <= 0 or self.N0 < 0):
            raise ValueError("invalid common correction preparation identity/scalars")
        for name in ("H", "h", "T", "r"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        m = len(self.report_patients)
        if (self.H.shape != (DIMENSION, DIMENSION) or self.h.shape != (DIMENSION,)
                or self.T.shape != (m, DIMENSION) or self.r.shape != (m,)
                or any(not np.isfinite(getattr(self, x)).all() for x in ("H", "h", "T", "r"))
                or not np.array_equal(self.H, self.H.T)):
            raise ValueError("invalid finite symmetric full773 sufficient statistics")
        vals, vecs = eigh(self.H, check_finite=True, driver="evd")
        tol = NULL_EIG_FACTOR*np.finfo(float).eps*DIMENSION*max(1., float(np.max(np.abs(vals))))
        if vals[0] < -tol:
            raise ValueError("native Gram matrix is not positive semidefinite")
        # Retain all signed eigenvalues: no PSD projection/rank truncation.
        for name, value in (("eigenvalues", vals), ("eigenvectors", vecs),
                            ("rotated_T", self.T @ vecs), ("rotated_h", vecs.T @ self.h)):
            object.__setattr__(self, name, _frozen(value))


def prepare_fitting(images, truths, baseline_fields):
    if (not isinstance(images, Mapping) or not isinstance(truths, Mapping)
            or not isinstance(baseline_fields, Mapping)
            or set(images) != set(truths) or set(images) != set(baseline_fields)
            or len(images) < 4):
        raise ValueError("exact matching F dictionaries with at least4 patients required")
    keys = tuple(sorted(images))
    fmap = FeatureMap.fit(images)
    fields, ys, valid, phi, reports = {}, {}, {}, {}, []
    for p in keys:
        image, truth = images[p], truths[p]
        if not isinstance(truth, FitTruth) or truth.patient != p:
            raise ValueError("FitTruth identity must match image")
        n = len(image.embeddings)
        if truth.fraction.shape != (n,) or np.any(truth.valid_native & ~image.count_present):
            raise ValueError("truth/native count-ID shape or validity mismatch")
        if ((image.operator is None) != (truth.operator is None)
                or (image.operator is not None and not np.array_equal(image.operator, truth.operator))):
            raise ValueError("exact frozen image/truth operator identity required")
        v = truth.valid_native
        if not np.any(v):
            raise ValueError("every fitting patient needs lawful native supervision")
        if truth.primary_available:
            support = image.anchored_tumor & image.count_present
            if np.any(support & ~v):
                raise ValueError("available primary requires every fixed support row valid")
            reports.append(p)
        fields[p] = _baseline_field(baseline_fields[p], n)
        ys[p], valid[p], phi[p] = truth.fraction, v, fmap.transform(image)
    if len(reports) < 3:
        raise ValueError("at least3 available fitting reports required")
    mean_y = sum(float(np.mean(ys[p][valid[p]])) for p in keys)/len(keys)
    sigma = max(math.sqrt(sum(float(np.mean((ys[p][valid[p]]-mean_y)**2))
                              for p in keys)/len(keys)), 1e-6)
    c_F = float(np.mean([images[p].operator @ images[p].operator for p in reports]))
    if not np.isfinite(c_F) or c_F <= 0:
        raise ValueError("positive fitting report normalization required")
    H, h, N0 = np.zeros((DIMENSION, DIMENSION)), np.zeros(DIMENSION), 0.
    for p in keys:
        z = phi[p][valid[p]]
        residual = (ys[p][valid[p]]-fields[p][valid[p]])/sigma
        H += z.T @ z/(len(keys)*len(z))
        h += z.T @ residual/(len(keys)*len(z))
        N0 += float(residual @ residual)/(len(keys)*len(z))
    H = (H+H.T)/2
    T = np.stack([phi[p].T @ images[p].operator/math.sqrt(c_F) for p in reports])
    r = np.array([images[p].operator @ (np.nan_to_num(ys[p], nan=0.)-fields[p])
                  /(sigma*math.sqrt(c_F)) for p in reports])
    return FittingPreparation(fmap, sigma, c_F, H, h, N0, T, r, keys,
                              tuple(reports), tuple(int(valid[p].sum()) for p in keys))


def _objective(prep, w, arm, lambda_, tau):
    z = prep.T @ w
    excess = z*z-2*prep.r*z
    losses = (z-prep.r)**2 if arm == "ABSOLUTE_REPORT_DRO" else excess
    if arm == "MEAN_TRUST_CORRECTION":
        weights = np.full(len(losses), 1/len(losses))
        value = float(np.mean(losses))
    else:
        weights = softmax(losses/tau)
        value = float(tau*(logsumexp(losses/tau)-math.log(len(losses))))
    value += lambda_*float(w @ w)
    grad = 2*prep.T.T @ (weights*(z-prep.r))+2*lambda_*w
    q = float(w @ prep.H @ w-2*prep.h @ w)
    return value, grad, q, weights, losses


def _dual_eval(prep, pi, mu, arm, lambda_, tau):
    """Exact dual value/gradient with orthogonal coordinates and Woodbury."""
    diagonal = lambda_+mu*prep.eigenvalues
    if np.any(diagonal <= 0) or not np.isfinite(diagonal).all():
        raise NumericalFailure("NONPOSITIVE_SPECTRAL_BASE")
    base_b = prep.rotated_T.T @ (pi*prep.r)+mu*prep.rotated_h
    inv_b = base_b/diagonal
    U = prep.rotated_T.T*np.sqrt(pi)
    inv_U = U/diagonal[:, None]
    small = np.eye(len(pi))+U.T @ inv_U
    factor = cho_factor(small, lower=True, check_finite=True)
    rotated_w = inv_b-inv_U @ cho_solve(factor, U.T @ inv_b, check_finite=True)
    z = prep.rotated_T @ rotated_w
    losses = (z-prep.r)**2 if arm == "ABSOLUTE_REPORT_DRO" else z*z-2*prep.r*z
    value = -float(base_b @ rotated_w)
    derivative_pi = losses.copy()
    if arm == "ABSOLUTE_REPORT_DRO":
        value += float(pi @ (prep.r**2))
    if arm != "MEAN_TRUST_CORRECTION":
        value -= float(tau*np.sum(xlogy(pi, pi*len(pi))))
        derivative_pi -= tau*(np.log(pi*len(pi))+1.)
    q = float(np.sum(prep.eigenvalues*rotated_w**2)-2*prep.rotated_h @ rotated_w)
    return value, derivative_pi, q, rotated_w


def _fresh_certificate(prep, w, mu, arm, lambda_, tau):
    primal, grad, q, pi, losses = _objective(prep, w, arm, lambda_, tau)
    K = lambda_*np.eye(DIMENSION)+(prep.T.T*pi) @ prep.T+mu*prep.H
    b = prep.T.T @ (pi*prep.r)+mu*prep.h
    factor = cho_factor(K, lower=True, check_finite=True)
    solved = cho_solve(factor, b, check_finite=True)
    residual = K @ solved-b
    linear_residual = float(np.linalg.norm(residual)/(1+np.linalg.norm(b)))
    # lambda_min(K)>=lambda in exact arithmetic. Residual quadratic identity
    # gives a lower bound without assuming the computed solve is exact.
    quadratic_upper = float(2*b @ solved-solved @ K @ solved
                            + (residual @ residual)/lambda_)
    entropy = 0. if arm == "MEAN_TRUST_CORRECTION" else float(tau*np.sum(xlogy(pi, pi*len(pi))))
    offset = float(pi @ (prep.r**2)) if arm == "ABSOLUTE_REPORT_DRO" else 0.
    dual_unrounded = offset-quadratic_upper-entropy
    # gamma_n dot-product/matvec allowance in original coordinates. This is
    # conservative and can reject ill-conditioned solves; it never enlarges
    # the frozen feasibility/gap acceptance tolerances.
    eps = np.finfo(float).eps
    gamma = (8*DIMENSION*eps)/(1-8*DIMENSION*eps)
    absolute_quadratic = float(np.abs(solved) @ (np.abs(K) @ np.abs(solved)))
    allowance = gamma*(1+abs(primal)+abs(offset)+abs(entropy)
                       +2*float(np.abs(b) @ np.abs(solved))+absolute_quadratic
                       +float(residual @ residual)/lambda_)
    lower_bound = dual_unrounded-allowance
    gap = primal-lower_bound
    gap_tol = GAP_REL*(1+abs(primal)+prep.N0)
    feasibility_tol = FEASIBILITY_REL*(1+prep.N0)
    stationarity = grad+2*mu*(prep.H @ w-prep.h)
    finite = np.isfinite([primal, q, mu, linear_residual, gap, allowance]).all()
    accepted = bool(finite and mu >= 0 and q <= feasibility_tol
                    and linear_residual <= LINEAR_REL and -gap_tol <= gap <= gap_tol)
    return {"accepted": accepted, "certificate_type": "FRESH_FULL_CHOLESKY_PRIMAL_DUAL",
            "primal": primal, "dual_lower_bound": lower_bound, "dual_unrounded": dual_unrounded,
            "gap": gap, "gap_tolerance": gap_tol, "roundoff_allowance": allowance,
            "native_q": q, "N0": prep.N0, "native_feasibility_tolerance": feasibility_tol,
            "native_multiplier": mu, "linear_residual": linear_residual,
            "linear_residual_tolerance": LINEAR_REL,
            "stationarity_norm": float(np.linalg.norm(stationarity)),
            "complementarity": float(mu*q), "patient_weights": pi.tolist(),
            "report_losses": losses.tolist(), "coefficient_norm": float(np.linalg.norm(w))}


def _non_slater_certificate(prep, arm, lambda_, tau):
    eig_tol = NULL_EIG_FACTOR*np.finfo(float).eps*DIMENSION*max(1., float(np.max(np.abs(prep.eigenvalues))))
    null = prep.eigenvectors[:, prep.eigenvalues <= eig_tol]
    native_null_error = float(np.linalg.norm(prep.H @ null, ord=2)) if null.shape[1] else 0.
    report_null_error = float(np.linalg.norm(prep.T @ null, ord=2)) if null.shape[1] else 0.
    report_tol = NULL_REPORT_REL*(1+float(np.linalg.norm(prep.T, ord=2)))
    accepted = bool(np.all(prep.h == 0) and prep.eigenvalues[0] >= -eig_tol
                    and native_null_error <= eig_tol*(1+1e-8)
                    and report_null_error <= report_tol)
    objective, _, q, pi, losses = _objective(prep, np.zeros(DIMENSION), arm, lambda_, tau)
    return {"accepted": accepted, "certificate_type": "EXACT_ZERO_H_NULLSPACE",
            "h_exactly_zero": True, "native_eigenvalue_tolerance": eig_tol,
            "minimum_native_eigenvalue": float(prep.eigenvalues[0]),
            "null_dimension": int(null.shape[1]), "native_null_error": native_null_error,
            "report_null_error": report_null_error, "report_null_tolerance": report_tol,
            "unique_zero_reason": "T annihilates native nullspace; positive ridge penalizes every coefficient",
            "primal": objective, "native_q": q, "N0": prep.N0,
            "patient_weights": pi.tolist(), "report_losses": losses.tolist(),
            "coefficient_norm": 0., "native_multiplier": None,
            "dual_lower_bound": None, "gap": None, "linear_residual": None}


def _restore_native_feasibility(prep, w, counters, diagnostics=None):
    """One deterministic feasible-primal construction; acceptance is external.

    Check every positiveq, including those below the old acceptance tolerance.
    No zero substitution or iterative repair. Original H is used; all geometry
    and objective/certificate semantics are unchanged from the frozen V1.
    """
    info = {} if diagnostics is None else diagnostics
    info.update(status="STARTED", pre_s=None, pre_a=None, pre_q=None,
                theta=None, coefficient_norm_motion=None, post_q=None)
    if counters.get("native_restoration_checks", 0) >= 1:
        raise NumericalFailure("NATIVE_RESTORATION_CHECK_CAP")
    counters["native_restoration_checks"] = counters.get("native_restoration_checks", 0)+1
    if w.shape != (DIMENSION,) or not np.isfinite(w).all():
        raise NumericalFailure("NONFINITE_NATIVE_RESTORATION_INPUT")
    if counters.get("native_restoration_matvecs", 0) >= 2:
        raise NumericalFailure("NATIVE_RESTORATION_MATVEC_CAP")
    counters["native_restoration_matvecs"] = counters.get("native_restoration_matvecs", 0)+1
    Hw = prep.H @ w
    s, a = float(w @ Hw), float(2*prep.h @ w)
    q = s-a
    info.update(pre_s=s, pre_a=a, pre_q=q)
    if not np.isfinite([s, a, q]).all():
        raise NumericalFailure("NONFINITE_NATIVE_RESTORATION_QUADRATIC")
    if q <= 0:
        info.update(status="IDENTITY", theta=1., coefficient_norm_motion=0.)
        return w, info
    if not s > a > 0:
        raise NumericalFailure("INVALID_NATIVE_RESTORATION_RAY")
    ratio = float(a/s)
    if not np.isfinite(ratio) or not 0 < ratio <= 1:
        raise NumericalFailure("INVALID_OR_UNDERFLOW_NATIVE_RESTORATION_RATIO")
    theta = float(np.nextafter(ratio, 0.))
    info["theta"] = theta
    if not 0 < theta < 1:
        raise NumericalFailure("INVALID_OR_UNDERFLOW_NATIVE_RESTORATION_THETA")
    if counters.get("native_restoration_applications", 0) >= 1:
        raise NumericalFailure("NATIVE_RESTORATION_APPLICATION_CAP")
    counters["native_restoration_applications"] = counters.get("native_restoration_applications", 0)+1
    restored = theta*w
    if np.any((w != 0) & (restored == 0)):
        raise NumericalFailure("NATIVE_RESTORATION_COEFFICIENT_UNDERFLOW")
    motion = float(np.linalg.norm(restored-w))
    info["coefficient_norm_motion"] = motion
    if not np.isfinite(restored).all() or not np.isfinite(motion):
        raise NumericalFailure("NONFINITE_NATIVE_RESTORATION_MOTION")
    info["status"] = "APPLIED_BEFORE_FRESH_CERTIFICATE"
    return restored, info


@dataclass(frozen=True)
class CorrectionModel:
    feature_map: FeatureMap
    sigma: float
    coef: np.ndarray
    patients: tuple[str, ...]
    arm: str
    lambda_: float
    tau: float | None
    c_F: float
    diagnostics: dict

    def __post_init__(self):
        object.__setattr__(self, "coef", _frozen(self.coef))

    @property
    def w(self):
        return self.coef

    @property
    def status(self):
        return self.diagnostics["status"]


def fit_correction(prep, arm, lambda_, tau=None):
    counters = {"fit_calls": 1, "optimizer_iterations": 0,
                "joint_evaluations": 0, "fresh_certificates": 0,
                "native_restoration_checks": 0, "native_restoration_applications": 0,
                "native_restoration_matvecs": 0}
    diagnostics = {"status": "STARTED", "counters": counters,
                   "initial_primal": "zero", "initial_dual": "uniform_pi,mu0",
                   "solver": "SLSQP_CONCAVE_DUAL_NO_RESTART"}
    try:
        if not isinstance(prep, FittingPreparation) or arm not in ARMS:
            raise ValueError("registered preparation and exact arm required")
        lambda_ = float(lambda_)
        if arm == "MEAN_TRUST_CORRECTION":
            if lambda_ not in MEAN_MENU or tau is not None:
                raise ValueError("mean uses frozen lambda and tauNone")
        else:
            tau = float(tau)
            if (lambda_, tau) not in ROBUST_MENU:
                raise ValueError("robust arm uses frozen lambda/tau menu")
        if np.all(prep.h == 0):
            certificate = _non_slater_certificate(prep, arm, lambda_, tau)
            counters["fresh_certificates"] += 1
            if not certificate["accepted"]:
                raise NumericalFailure("NON_SLATER_NULLSPACE_CERTIFICATE_REJECTED", diagnostics)
            w = np.zeros(DIMENSION)
            diagnostics.update(certificate=certificate, status="ZERO_CORRECTION")
        else:
            m = len(prep.r)
            uniform = np.full(m, 1/m)
            mean = arm == "MEAN_TRUST_CORRECTION"
            start = np.zeros(1) if mean else np.r_[uniform, 0.]

            def joint(x):
                if counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
                    raise NumericalFailure("JOINT_EVALUATION_CAP", diagnostics)
                counters["joint_evaluations"] += 1
                pi, mu = (uniform, float(x[0])) if mean else (x[:-1], float(x[-1]))
                value, dpi, q, _ = _dual_eval(prep, pi, mu, arm, lambda_, tau)
                gradient = np.array([-q]) if mean else -np.r_[dpi, q]
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise NumericalFailure("NONFINITE_DUAL_EVALUATION", diagnostics)
                return -value, gradient

            def callback(_):
                counters["optimizer_iterations"] += 1

            if mean:
                # The mean dual has one scalar multiplier. Its derivative isq,
                # monotone decreasing; bracket frommu0 and solve its unique
                # active root. This is the sole mean algorithm, no fallback.
                diagnostics["solver"] = "BRACKET_BRENT_MEAN_DUAL_NO_RESTART"

                def native_equation(multiplier):
                    return -float(joint(np.array([multiplier]))[1][0])

                q0 = native_equation(0.)
                if q0 <= 0:
                    mu = 0.
                    diagnostics.update(optimizer_success=True, optimizer_message="inactive native trust atmu0", optimizer_status=0)
                else:
                    upper = 1.
                    q_upper = native_equation(upper)
                    while q_upper > 0:
                        if counters["optimizer_iterations"] >= MAX_ITERATIONS-1:
                            raise NumericalFailure("MEAN_BRACKET_ITERATION_CAP", diagnostics)
                        counters["optimizer_iterations"] += 1
                        upper *= 2.
                        q_upper = native_equation(upper)
                    mu, result = brentq(native_equation, 0., upper, xtol=1e-13,
                                        rtol=4*np.finfo(float).eps,
                                        maxiter=MAX_ITERATIONS-counters["optimizer_iterations"],
                                        full_output=True, disp=False)
                    counters["optimizer_iterations"] += int(result.iterations)
                    diagnostics.update(optimizer_success=bool(result.converged), optimizer_message=str(result.flag),
                                       optimizer_status=0 if result.converged else 1,
                                       mean_bracket_upper=upper)
                pi = uniform
            else:
                constraints = ({"type": "eq", "fun": lambda x: float(np.sum(x[:-1])-1),
                                "jac": lambda x: np.r_[np.ones(m), 0.]},)
                result = minimize(joint, start, method="SLSQP", jac=True,
                                  bounds=[(SIMPLEX_LOWER, 1.)]*m+[(0., None)],
                                  constraints=constraints, callback=callback,
                                  options={"maxiter": MAX_ITERATIONS, "ftol": DUAL_FTOL, "disp": False})
                diagnostics.update(optimizer_success=bool(result.success), optimizer_message=str(result.message),
                                   optimizer_status=int(result.status))
                pi, mu = result.x[:-1], float(result.x[-1])
            if counters["joint_evaluations"] >= MAX_JOINT_EVALUATIONS:
                raise NumericalFailure("JOINT_EVALUATION_CAP_BEFORE_FINAL", diagnostics)
            counters["joint_evaluations"] += 1
            _, _, _, rotated_w = _dual_eval(prep, pi, mu, arm, lambda_, tau)
            w = prep.eigenvectors @ rotated_w
            restoration = {}
            diagnostics["native_restoration"] = restoration
            w, restoration = _restore_native_feasibility(prep, w, counters, restoration)
            certificate = _fresh_certificate(prep, w, mu, arm, lambda_, tau)
            counters["fresh_certificates"] += 1
            restoration["post_q"] = certificate["native_q"]
            diagnostics["certificate"] = certificate
            if not certificate["accepted"]:
                raise NumericalFailure("FRESH_CONVEX_CERTIFICATE_REJECTED", diagnostics)
            diagnostics["status"] = "CONVERGED"
        return CorrectionModel(prep.feature_map, prep.sigma, w, prep.patients,
                               arm, lambda_, tau, prep.c_F, diagnostics)
    except Exception as exc:
        diagnostics["status"] = "UNCERTAIN_COMPUTATION_NOT_EFFICACY"
        diagnostics["failure"] = getattr(exc, "code", type(exc).__name__)
        if isinstance(exc, NumericalFailure):
            exc.diagnostics = diagnostics
            raise
        raise NumericalFailure(type(exc).__name__+": "+str(exc), diagnostics) from exc


def predict_correction(model, image, baseline_packet, alpha=1.):
    if not isinstance(model, CorrectionModel) or not isinstance(image, ImagePatient):
        raise TypeError("accepted CorrectionModel and ImagePatient required")
    if model.diagnostics.get("status") not in ("CONVERGED", "ZERO_CORRECTION"):
        raise ValueError("unaccepted correction model")
    if image.patient in model.patients:
        raise ValueError("deployment recipient must be outside correction fittingF")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite in[0,1]")
    if not isinstance(baseline_packet, Mapping) or "field" not in baseline_packet:
        raise ValueError("baseline packet requires complete clipped field")
    baseline = _baseline_field(baseline_packet["field"], len(image.embeddings)).copy()
    correction = model.sigma*(model.feature_map.transform(image) @ model.coef)
    applied = alpha*correction
    raw = baseline+applied
    if not np.isfinite(raw).all():
        raise NumericalFailure("NONFINITE_CORRECTED_FIELD")
    deployed = np.clip(raw, 0., 1.)
    return {"baseline": baseline, "correction": correction, "applied_correction": applied,
            "raw": raw, "deployed": deployed, "field": deployed.copy(),
            "unclipped_field": raw.copy(), "raw_field": raw.copy(), "alpha": alpha}


def model_snapshot(model):
    """Deployment state only: no native/report statistics, Y or baseline packets."""
    return {"schema": 1, "feature_dimension": DIMENSION, "patients": list(model.patients),
            "feature_mean": model.feature_map.mean.tolist(), "feature_sd": model.feature_map.sd.tolist(),
            "sigma": model.sigma, "coef": model.coef.tolist(), "arm": model.arm,
            "lambda": model.lambda_, "tau": model.tau, "c_F": model.c_F,
            "status": model.diagnostics["status"]}
