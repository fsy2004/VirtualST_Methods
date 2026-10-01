"""Fixed K16 bounded partition learners on in-memory objects only.

D123 adoption controls the finite menus and solver checks. No file/data readers,
reference banks, evaluator, target-patient RNA or biological efficacy claims.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import lstsq, solve
from scipy.optimize import lsq_linear
from scipy.special import expit
from src.m1_soft_reference_learner import ImagePatient, FitTruth, ImageMap, BasisScale, NumericalFailure

ARMS = ("BOX_NATIVE_REPORT", "UNRESTRICTED_NATIVE_REPORT", "BOX_NATIVE_ONLY",
        "UNRESTRICTED_NATIVE_ONLY", "BOX_REPORT_ONLY", "CE16_NATIVE_ONLY",
        "DIRECT_PARTITION_REPORT")
SQUARE_MENU = ((.75, .001), (.75, .1), (1.5, .001), (1.5, .1))
CE_MENU = ((.75, .01), (.75, 1.), (1.5, .01), (1.5, 1.))
K, DIMENSION = 16, 76


def _frozen(value):
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _bump(counters, name, amount=1):
    counters[name] = counters.get(name, 0)+int(amount)


def primary_target(image, truth):
    """ALL needed S, even zero-a sites, is validated before safe arithmetic."""
    if not isinstance(image, ImagePatient) or not isinstance(truth, FitTruth):
        raise TypeError("Immutable ImagePatient/FitTruth required")
    if image.patient != truth.patient or len(image.embeddings) != len(truth.fraction):
        raise ValueError("Image/truth patient and native support mismatch")
    if not truth.primary_available:
        raise ValueError("Primary report is unavailable")
    if image.operator is None or truth.operator is None or not np.array_equal(image.operator, truth.operator):
        raise ValueError("Primary supervision must use exact image operator")
    support = image.anchored_tumor & image.count_present
    if not support.any() or not truth.valid_native[support].all() or not np.isfinite(truth.fraction[support]).all():
        raise ValueError("Every fixed needed S row must be eligible, including zero-a")
    value = float(image.operator[support] @ truth.fraction[support])
    if not np.isfinite(value):
        raise ValueError("Nonfinite primary target")
    return value


def _centers(z, weights, identifiers, counters):
    if len(z) < K or not np.isfinite(z).all() or not np.isfinite(weights).all():
        raise ValueError("Finite sites sufficient for fixed K16 required")
    order = sorted(range(len(z)), key=lambda i: (tuple(z[i]), identifiers[i]))
    chosen = [order[0]]
    for _ in range(K-1):
        distance = np.min(np.sum((z[:, None]-z[chosen])**2, axis=2), axis=1)
        maximum = float(distance.max())
        if maximum <= 0:
            raise ValueError("Insufficient distinct prototypes; no fallback")
        chosen.append(next(i for i in order if distance[i] == maximum))
    centers = z[chosen].copy()
    for _ in range(20):
        # Charge every attempted Lloyd step, including an empty-cluster failure.
        _bump(counters, "lloyd_updates")
        assignments = np.argmin(np.sum((z[:, None]-centers)**2, axis=2), axis=1)
        if set(assignments) != set(range(K)):
            raise ValueError("Empty prototype; no restart")
        centers = np.array([(weights[assignments == k, None]*z[assignments == k]).sum(0)/
                            weights[assignments == k].sum() for k in range(K)])
    centers = centers[sorted(range(K), key=lambda k: tuple(centers[k]))]
    assignments = np.argmin(np.sum((z[:, None]-centers)**2, axis=2), axis=1)
    if len(np.unique(centers, axis=0)) != K or set(assignments) != set(range(K)):
        raise ValueError("Empty/duplicate final prototype")
    distances = np.array([np.sum((centers[k]-centers[j])**2)/DIMENSION
                          for k in range(K) for j in range(k+1, K)])
    return _frozen(centers), float(max(np.median(distances), 1e-12))


def partition_weights(z, centers, H, alpha):
    z, centers = np.asarray(z), np.asarray(centers)
    if z.ndim != 2 or z.shape[1] != DIMENSION or centers.shape != (K, DIMENSION):
        raise ValueError("Finite z[N,76] and centers[16,76] required")
    if not np.isfinite(z).all() or not np.isfinite(centers).all() or not np.isfinite(H) or H <= 0 or alpha not in (.75, 1.5):
        raise ValueError("Invalid partition inputs")
    logits = -np.sum((z[:, None]-centers)**2, axis=2)/(2*alpha**2*H*DIMENSION)
    if not np.isfinite(logits).all():
        raise NumericalFailure("NONFINITE_PARTITION_LOGITS")
    exponentials = np.exp(logits-logits.max(axis=1, keepdims=True))
    phi = exponentials/exponentials.sum(axis=1, keepdims=True)
    if not np.isfinite(phi).all() or np.any(phi < 0) or np.max(np.abs(phi.sum(1)-1)) > 1e-12:
        raise NumericalFailure("PARTITION_STOCHASTICITY_FAILED")
    return _frozen(phi)


@dataclass
class Preparation:
    images: dict
    truths: dict
    patients: tuple
    mapping: ImageMap
    basis: BasisScale
    centers: np.ndarray
    H: float
    sigma: float
    mean_y: float
    z: dict
    global_context: dict
    report_targets: dict
    counters: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)


def prepare_fold(images, truths):
    counters = {"preparation_attempts": 1}
    images, truths = dict(images), dict(truths)
    if set(images) != set(truths) or len(images) < 3:
        raise ValueError("Matching F-only images/truths and >=3 whole patients required")
    patients = tuple(sorted(images))
    targets = {}
    for p in patients:
        image, truth = images[p], truths[p]
        if not isinstance(image, ImagePatient) or not isinstance(truth, FitTruth):
            raise TypeError("Immutable ImagePatient/FitTruth only")
        if p != image.patient or p != truth.patient or len(image.embeddings) != len(truth.fraction):
            raise ValueError("F identity/native support mismatch")
        if not truth.valid_native.any() or np.any(truth.valid_native & ~image.count_present):
            raise ValueError("Each F patient requires valid count-ID native supervision")
        if truth.operator is not None and (image.operator is None or not np.array_equal(truth.operator, image.operator)):
            raise ValueError("Frozen image/supervision operator mismatch")
        if truth.primary_available:
            targets[p] = primary_target(image, truth)
    if len(targets) < 2:
        raise ValueError("At least two available F reports required")
    try:
        _bump(counters, "PCA_fits")
        mapping = ImageMap.fit(images)
        raw, global_context = {}, {}
        for p in patients:
            _bump(counters, "image_transformations")
            _, g, psi = mapping.transform(images[p])
            raw[p], global_context[p] = psi, _frozen(g)
        mean = sum(raw[p].mean(0) for p in patients)/len(patients)
        variance = sum(((raw[p]-mean)**2).mean(0) for p in patients)/len(patients)
        sd = np.sqrt(variance); sd[sd < 1e-12] = 1.
        mean[0], sd[0] = 0., 1.
        basis = BasisScale(_frozen(mean), _frozen(sd))
        z = {p: _frozen(np.clip(basis.transform(raw[p])[:, 1:], -6, 6)) for p in patients}
        weights = np.concatenate([np.full(len(z[p]), 1/(len(patients)*len(z[p]))) for p in patients])
        identifiers = [(p, i) for p in patients for i in range(len(z[p]))]
        _bump(counters, "center_preparations")
        centers, H = _centers(np.concatenate([z[p] for p in patients]), weights, identifiers, counters)
        mean_y = float(np.mean([truths[p].fraction[truths[p].valid_native].mean() for p in patients]))
        variance_y = float(np.mean([np.mean((truths[p].fraction[truths[p].valid_native]-mean_y)**2) for p in patients]))
        sigma = float(max(np.sqrt(variance_y), 1e-6))
        if not np.isfinite(sigma) or not np.isfinite(mean_y):
            raise ValueError("Nonfinite F response scale")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        raise NumericalFailure("PREPARATION_FAILED", {"error": str(exc), "counters": dict(counters)}) from exc
    return Preparation(images, truths, patients, mapping, basis, centers, H, sigma, mean_y,
                       z, global_context, targets, counters)


def _training_phi(prep, alpha):
    if alpha not in prep.cache:
        result = {}
        for p in prep.patients:
            _bump(prep.counters, "partition_evaluations")
            result[p] = partition_weights(prep.z[p], prep.centers, prep.H, alpha)
        prep.cache[alpha] = result
    else:
        _bump(prep.counters, "partition_cache_hits")
    return prep.cache[alpha]


def augmented_system(prep, phi, arm, penalty):
    """Original native/report/prior rows; outside-S NaNs never enter products."""
    rows, targets = [], []
    use_native = arm != "BOX_REPORT_ONLY"
    use_reports = arm in ("BOX_NATIVE_REPORT", "UNRESTRICTED_NATIVE_REPORT", "BOX_REPORT_ONLY")
    for p in prep.patients:
        truth = prep.truths[p]
        if use_native:
            valid = truth.valid_native
            factor = 1/(prep.sigma*np.sqrt(len(prep.patients)*valid.sum()))
            rows.append(phi[p][valid]*factor)
            targets.append(truth.fraction[valid]*factor)
        if use_reports and p in prep.report_targets:
            image = prep.images[p]; support = image.anchored_tumor & image.count_present
            factor = 1/(prep.sigma*np.linalg.norm(image.operator)*np.sqrt(len(prep.report_targets)))
            rows.append((image.operator[support] @ phi[p][support])[None]*factor)
            targets.append(np.array([prep.report_targets[p]*factor]))
    factor = np.sqrt(penalty/K)/prep.sigma
    rows.append(np.eye(K)*factor)
    targets.append(np.full(K, prep.mean_y*factor))
    return np.vstack(rows), np.concatenate(targets)


@dataclass
class Model:
    arm: str
    alpha: float
    penalty: float
    patients: tuple
    mapping: ImageMap
    basis: BasisScale
    centers: np.ndarray
    H: float
    sigma: float
    mean_y: float
    status: str = "UNAVAILABLE"
    coef: np.ndarray | None = None
    direct_mean: np.ndarray | None = None
    direct_sd: np.ndarray | None = None
    direct_offset: float = 0.
    ce_offset: float = 0.
    ce_v0: float = 1.
    diagnostics: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return self.status == "CONVERGED"


def _normal_diagnostics(design, target, coefficient):
    residual = design @ coefficient-target
    gradient = 2*(design.T @ residual)
    scale = 1+float(np.max(np.abs(2*design.T @ target)))
    return float(residual @ residual), gradient, scale


def _box_solve(design, target, counters):
    _bump(counters, "box_solver_calls")
    result = lsq_linear(design, target, bounds=(0., 1.), method="bvls", tol=1e-12, max_iter=1000)
    _bump(counters, "box_iterations", result.nit)
    coefficient = np.asarray(result.x)
    objective, gradient, scale = _normal_diagnostics(design, target, coefficient)
    _bump(counters, "box_fresh_validations")
    feasibility = float(max(0., -coefficient.min(), coefficient.max()-1))
    kkt = gradient.copy()
    lower, upper = coefficient <= 1e-10, coefficient >= 1-1e-10
    kkt[lower] = np.minimum(gradient[lower], 0.)
    kkt[upper] = np.maximum(gradient[upper], 0.)
    diagnostics = {"objective": objective, "relative_feasibility": feasibility,
                   "relative_kkt": float(np.max(np.abs(kkt))/scale),
                   "solver_status": int(result.status), "solver_iterations": int(result.nit)}
    if not result.success or result.nit > 1000 or not np.isfinite(coefficient).all() or not np.isfinite(gradient).all() or not np.isfinite(objective) or feasibility > 1e-10 or diagnostics["relative_kkt"] > 1e-8 or np.any(coefficient < 0) or np.any(coefficient > 1):
        raise NumericalFailure("BOX_FRESH_OPTIMALITY_FAILED", diagnostics)
    return _frozen(coefficient), diagnostics


def _linear_solve(design, target, counters):
    _bump(counters, "unrestricted_direct_linear_solves")
    coefficient, _, _, _ = lstsq(design, target, lapack_driver="gelsd", check_finite=True)
    objective, gradient, scale = _normal_diagnostics(design, target, coefficient)
    _bump(counters, "linear_fresh_validations")
    diagnostics = {"objective": objective, "relative_normal_residual": float(np.max(np.abs(gradient))/scale)}
    if not np.isfinite(coefficient).all() or not np.isfinite(objective) or diagnostics["relative_normal_residual"] > 1e-9:
        raise NumericalFailure("LINEAR_NORMAL_RESIDUAL_FAILED", diagnostics)
    return _frozen(coefficient), diagnostics


def ce_value_gradient_hessian(u, phi, y, weights, offset, v0, penalty):
    eta = offset+phi @ u
    f = expit(eta)
    value = float(weights @ (np.logaddexp(0., eta)-y*eta)/v0+penalty*(u @ u)/2)
    gradient = phi.T @ (weights*(f-y)/v0)+penalty*u
    hessian = phi.T @ ((weights*f*(1-f)/v0)[:, None]*phi)+penalty*np.eye(K)
    return value, gradient, hessian


def _ce_objective(u, phi, y, weights, offset, v0, penalty, counters):
    if counters.get("CE_objective_evaluations", 0) >= 2100:
        raise NumericalFailure("CE_OBJECTIVE_CAP")
    _bump(counters, "CE_objective_evaluations")
    eta = offset+phi @ u
    return float(weights @ (np.logaddexp(0., eta)-y*eta)/v0+penalty*(u @ u)/2)


def _ce_derivatives(u, phi, y, weights, offset, v0, penalty, counters):
    eta = offset+phi @ u; f = expit(eta)
    _bump(counters, "CE_gradient_evaluations")
    _bump(counters, "CE_Hessian_evaluations")
    gradient = phi.T @ (weights*(f-y)/v0)+penalty*u
    hessian = phi.T @ ((weights*f*(1-f)/v0)[:, None]*phi)+penalty*np.eye(K)
    return gradient, hessian


def _ce_solve(phi, y, weights, mean_y, penalty, counters):
    _bump(counters, "CE_fit_calls")
    m0 = float(np.clip(mean_y, 1e-6, 1-1e-6))
    v0, offset = m0*(1-m0), float(np.log(m0)-np.log1p(-m0))
    u = np.zeros(K)
    objective = _ce_objective(u, phi, y, weights, offset, v0, penalty, counters)
    label_scale = float(np.max(np.abs(phi.T @ (weights*y/v0))))
    for _ in range(100):
        _bump(counters, "CE_Newton_iterations")
        gradient, hessian = _ce_derivatives(u, phi, y, weights, offset, v0, penalty, counters)
        scale = 1+label_scale+penalty*float(np.max(np.abs(u)))
        if np.max(np.abs(gradient))/scale <= 1e-8:
            break
        _bump(counters, "CE_linear_solves")
        step = solve(hessian, -gradient, assume_a="pos", check_finite=True)
        slope = float(gradient @ step)
        if not np.isfinite(step).all() or not np.isfinite(slope) or slope >= 0:
            raise NumericalFailure("CE_NEWTON_DIRECTION_FAILED")
        accepted = False
        for backtrack in range(20):
            _bump(counters, "CE_backtracking_trials")
            length = 2.**(-backtrack)
            proposal = u+length*step
            value = _ce_objective(proposal, phi, y, weights, offset, v0, penalty, counters)
            if np.isfinite(value) and value <= objective+1e-4*length*slope:
                u, objective, accepted = proposal, value, True
                break
        if not accepted:
            raise NumericalFailure("CE_ARMIJO_FAILED")
    # Fresh validation is charged even after exhausting the iteration budget.
    _bump(counters, "CE_fresh_gradient_validations")
    eta = offset+phi @ u
    gradient = phi.T @ (weights*(expit(eta)-y)/v0)+penalty*u
    _bump(counters, "CE_gradient_evaluations")
    objective = _ce_objective(u, phi, y, weights, offset, v0, penalty, counters)
    scale = 1+label_scale+penalty*float(np.max(np.abs(u)))
    diagnostics = {"objective": objective, "relative_stationarity": float(np.max(np.abs(gradient))/scale),
                   "prior_m0": m0, "prior_v0": v0, "offset": offset}
    if not np.isfinite(u).all() or not np.isfinite(objective) or not np.isfinite(gradient).all() or diagnostics["relative_stationarity"] > 1e-8:
        raise NumericalFailure("CE_FRESH_STATIONARITY_FAILED", diagnostics)
    return _frozen(u), offset, v0, diagnostics


def fit_arm(prep, arm, alpha, penalty):
    if not isinstance(prep, Preparation):
        raise TypeError("Preparation required")
    model = Model(arm, float(alpha), float(penalty), prep.patients, prep.mapping, prep.basis,
                  prep.centers, prep.H, prep.sigma, prep.mean_y, counters={"model_fit_invocations": 1})
    try:
        menu = CE_MENU if arm == "CE16_NATIVE_ONLY" else SQUARE_MENU
        if arm not in ARMS or (alpha, penalty) not in menu:
            raise ValueError("Arm/configuration outside immutable adoption menu")
        phi = _training_phi(prep, alpha)
        if arm == "CE16_NATIVE_ONLY":
            design = np.vstack([phi[p][prep.truths[p].valid_native] for p in prep.patients])
            y = np.concatenate([prep.truths[p].fraction[prep.truths[p].valid_native] for p in prep.patients])
            weights = np.concatenate([np.full(prep.truths[p].valid_native.sum(),
                                      1/(len(prep.patients)*prep.truths[p].valid_native.sum())) for p in prep.patients])
            model.coef, model.ce_offset, model.ce_v0, model.diagnostics = _ce_solve(
                design, y, weights, prep.mean_y, penalty, model.counters)
        elif arm == "DIRECT_PARTITION_REPORT":
            reports = tuple(sorted(prep.report_targets))
            features = []
            for p in reports:
                image = prep.images[p]; support = image.anchored_tumor & image.count_present
                features.append(np.r_[image.operator[support] @ phi[p][support], prep.global_context[p]])
            features = np.array(features)
            model.direct_mean = _frozen(features.mean(0))
            sd = np.sqrt(((features-model.direct_mean)**2).mean(0)); sd[sd < 1e-12] = 1.
            model.direct_sd = _frozen(sd)
            model.direct_offset = float(np.mean([prep.report_targets[p] for p in reports]))
            standardized = (features-model.direct_mean)/model.direct_sd
            norm = np.array([np.linalg.norm(prep.images[p].operator) for p in reports])
            factors = 1/(np.sqrt(len(reports))*norm)
            design = np.vstack((standardized*factors[:, None], np.eye(22)*np.sqrt(penalty/22)))
            target = np.r_[(np.array([prep.report_targets[p] for p in reports])-model.direct_offset)/prep.sigma*factors,
                           np.zeros(22)]
            model.coef, model.diagnostics = _linear_solve(design, target, model.counters)
        else:
            design, target = augmented_system(prep, phi, arm, penalty)
            solver = _box_solve if arm.startswith("BOX") else _linear_solve
            model.coef, model.diagnostics = solver(design, target, model.counters)
        model.status = "CONVERGED"
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        model.status = exc.status if isinstance(exc, NumericalFailure) else "FIT_FAILED"
        model.diagnostics = dict(getattr(exc, "diagnostics", {}), error=str(exc))
    model.diagnostics["status"] = model.status
    return model


def predict_arm(model, image):
    if not isinstance(model, Model) or not isinstance(image, ImagePatient):
        raise TypeError("Model and immutable ImagePatient only")
    if image.patient in model.patients:
        raise ValueError("Deployment recipient must be outside all F patients")
    counters = {"prediction_invocations": 1}
    packet = {"field": None, "raw_field": None, "direct_fraction_report": None,
              "diagnostics": {"status": model.status, "counters": counters}}
    if not model.accepted:
        return packet
    if model.arm == "DIRECT_PARTITION_REPORT" and image.operator is None:
        packet["diagnostics"]["status"] = "UNAVAILABLE_IMAGE_OPERATOR"
        return packet
    try:
        _bump(counters, "image_transformations")
        _, g, psi = model.mapping.transform(image)
        z = np.clip(model.basis.transform(psi)[:, 1:], -6, 6)
        _bump(counters, "partition_evaluations")
        phi = partition_weights(z, model.centers, model.H, model.alpha)
        if model.arm == "DIRECT_PARTITION_REPORT":
            support = image.anchored_tumor & image.count_present
            h = np.r_[image.operator[support] @ phi[support], g]
            raw = model.direct_offset+model.sigma*((h-model.direct_mean)/model.direct_sd) @ model.coef
            lower, upper = image.operator[image.operator < 0].sum(), image.operator[image.operator > 0].sum()
            packet["direct_fraction_report"] = float(np.clip(raw, lower, upper))
            packet["diagnostics"]["unclipped_direct_fraction_report"] = float(raw)
            if not np.isfinite(raw):
                raise NumericalFailure("NONFINITE_DIRECT_REPORT")
        else:
            if model.arm == "CE16_NATIVE_ONLY":
                field_value = expit(model.ce_offset+phi @ model.coef)
            else:
                field_value = phi @ model.coef
                if model.arm.startswith("UNRESTRICTED"):
                    packet["raw_field"] = _frozen(field_value)
                    field_value = np.clip(field_value, 0, 1)
            if not np.isfinite(field_value).all() or np.any(field_value < -1e-10) or np.any(field_value > 1+1e-10):
                raise NumericalFailure("DEPLOYMENT_DOMAIN_FAILED")
            packet["field"] = _frozen(field_value)
        packet["diagnostics"]["status"] = "VALIDATED"
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        packet.update(field=None, raw_field=None, direct_fraction_report=None)
        packet["diagnostics"].update(status=getattr(exc, "status", "PREDICTION_FAILED"),
                                     error=str(exc), details=getattr(exc, "diagnostics", {}))
    return packet


def model_snapshot(model):
    """Finite flat deployment arrays and metadata only; no fitting RNA/images."""
    result = {"arm": model.arm, "status": model.status, "accepted": model.accepted,
              "alpha": model.alpha, "penalty": model.penalty, "patients": np.asarray(model.patients, dtype=str),
              "sigma": model.sigma, "mean_y_F": model.mean_y, "PCA_mean": model.mapping.mean,
              "PCA_components": model.mapping.components, "PCA_sd": model.mapping.pc_sd,
              "basis_mean": model.basis.mean, "basis_sd": model.basis.sd, "centers": model.centers,
              "H": model.H, "coef": np.empty(0) if model.coef is None else model.coef,
              "direct_mean": np.empty(0) if model.direct_mean is None else model.direct_mean,
              "direct_sd": np.empty(0) if model.direct_sd is None else model.direct_sd,
              "direct_offset": model.direct_offset, "ce_offset": model.ce_offset, "ce_v0": model.ce_v0}
    for value in result.values():
        array = np.asarray(value)
        if array.dtype.kind == "O" or (array.dtype.kind in "fc" and not np.isfinite(array).all()):
            raise ValueError("Snapshot must contain finite non-object arrays/scalars")
    return result

