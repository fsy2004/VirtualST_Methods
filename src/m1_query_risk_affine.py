"""D127 fixed affine query-risk treatments on immutable in-memory inputs.

No readers, evaluator or deployment truth. Immutable SOFT helper equations are
reused with an observable preparation sequence; shared costs return as deltas.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from src import m1_soft_reference_learner as soft

ImagePatient, FitTruth, NumericalFailure = soft.ImagePatient, soft.FitTruth, soft.NumericalFailure
ARMS = ("QUERY_RISK_AFFINE_OFFSET", "NORM_REPORT_AFFINE_OFFSET",
        "NATIVE_ONLY_AFFINE_OFFSET", "REPORT_ONLY_AFFINE_OFFSET",
        "CGL_AFFINE_OFFSET", "CGL_AFFINE_ZERO_OFFSET")
JOINT_MENU = ((.01, 1.), (.01, 10.), (1., 1.), (1., 10.))
ALPHA_MENU = (.001, .01, .1, 1.)
DIMENSION, TAU = 76, .5
_frozen, _bump = soft._frozen, soft._bump


def menu_for(arm):
    return tuple((a, None) for a in ALPHA_MENU) if arm in ARMS[2:4] else JOINT_MENU


class _CountedMap:
    def __init__(self, original, counters):
        self.original, self.counters = original, counters

    def transform(self, image):
        _bump(self.counters, "image_transformations")
        return self.original.transform(image)


@dataclass
class Preparation:
    images: dict
    truths: dict
    patients: tuple
    mapping: soft.ImageMap | None = None
    basis: soft.BasisScale | None = None
    reference_banks: dict = field(default_factory=dict)
    deploy_bank: soft.ReferenceBank | None = None
    bank_failures: dict = field(default_factory=dict)
    sigma: float = 0.
    mean_y: float = 0.
    z: dict = field(default_factory=dict)
    zbar: np.ndarray | None = None
    native_gram: np.ndarray | None = None
    centered_gram: np.ndarray | None = None
    trace: float = 0.
    report_patients: tuple = ()
    operator_norms: dict = field(default_factory=dict)
    projected_reports: dict = field(default_factory=dict)
    c_F: float = 0.
    counters: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    deployment_cache: dict = field(default_factory=dict)


def _validate_fitting(images, truths):
    if set(images) != set(truths) or len(images) < 3:
        raise ValueError("Matching F-only images/truths and >=3 whole patients required")
    for p in images:
        image, truth = images[p], truths[p]
        if not isinstance(image, ImagePatient) or not isinstance(truth, FitTruth):
            raise TypeError("Immutable ImagePatient/FitTruth required")
        if p != image.patient or p != truth.patient or len(image.embeddings) != len(truth.fraction):
            raise ValueError("F patient/native-support mismatch")
        if not truth.valid_native.any() or np.any(truth.valid_native & ~image.count_present):
            raise ValueError("Valid F native rows require count IDs")
        if truth.operator is not None and (image.operator is None or not np.array_equal(image.operator, truth.operator)):
            raise ValueError("Frozen image/supervision operator mismatch")
        if truth.primary_available:
            support = image.anchored_tumor & image.count_present
            if image.operator is None or not support.any() or not truth.valid_native[support].all():
                raise ValueError("Complete fixed S must validate, including zero-a rows")


def prepare_fitting_group(images, truths):
    counters = {"preparation_attempts": 1}
    try:
        images, truths = dict(images), dict(truths)
        _validate_fitting(images, truths)
        patients = tuple(sorted(images))
        prep = Preparation(images, truths, patients, counters=counters)
        _bump(counters, "PCA_fits")
        prep.mapping = soft.ImageMap.fit(images)
        mapping = _CountedMap(prep.mapping, counters)
        raw = {p: mapping.transform(images[p])[2] for p in patients}
        mean = sum(z.mean(0) for z in raw.values())/len(patients)
        variance = sum(((z-mean)**2).mean(0) for z in raw.values())/len(patients)
        sd = np.sqrt(variance); sd[sd < 1e-12] = 1.
        mean[0], sd[0] = 0., 1.
        prep.basis = soft.BasisScale(_frozen(mean), _frozen(sd))
        prep.mean_y = float(np.mean([t.fraction[t.valid_native].mean() for t in truths.values()]))
        variance_y = np.mean([np.mean((t.fraction[t.valid_native]-prep.mean_y)**2) for t in truths.values()])
        prep.sigma = float(max(np.sqrt(variance_y), 1e-6))
        if not np.isfinite(prep.sigma) or prep.sigma <= 0 or not np.isfinite(prep.mean_y):
            raise ValueError("Nonpositive/nonfinite F response scale")
        # Same immutable SOFT preparation order and bank construction equations.
        for recipient in (*patients, "__DEPLOY__"):
            references = images if recipient == "__DEPLOY__" else {p: images[p] for p in patients if p != recipient}
            _bump(counters, "reference_preparation_attempts")
            try:
                bank = soft.bind_reference_values(soft.image_bank(references, mapping, counters), truths)
                if recipient == "__DEPLOY__":
                    prep.deploy_bank = bank
                else:
                    prep.reference_banks[recipient] = bank
            except (ValueError, FloatingPointError, NumericalFailure) as exc:
                _bump(counters, "reference_preparation_failures")
                prep.bank_failures[recipient] = {"status": "REFERENCE_BANK_UNAVAILABLE", "error": str(exc)}
        prep.z = {p: _frozen(prep.basis.transform(raw[p])[:, 1:]) for p in patients}
        prep.zbar = _frozen(sum(prep.z[p][truths[p].valid_native].mean(0) for p in patients)/len(patients))
        native, centered = np.zeros((DIMENSION, DIMENSION)), np.zeros((DIMENSION, DIMENSION))
        for p in patients:
            z = prep.z[p][truths[p].valid_native]
            x = z-prep.zbar; xp = z-z.mean(0)
            native += x.T @ x/(len(patients)*len(z))
            centered += xp.T @ xp/(len(patients)*len(z))
        prep.native_gram, prep.centered_gram = _frozen(native), _frozen(centered)
        prep.trace = float(np.trace(native))
        if not np.isfinite(prep.trace) or prep.trace < 0 or not np.isfinite(native).all() or not np.isfinite(centered).all():
            raise NumericalFailure("FEATURE_TRACE_OR_GRAM_FAILED")
        reports = tuple(p for p in patients if truths[p].primary_available)
        prep.report_patients = reports
        for p in reports:
            support = images[p].anchored_tumor & images[p].count_present
            a = images[p].operator[support]
            prep.operator_norms[p] = float(a @ a)
            prep.projected_reports[p] = _frozen(a @ prep.z[p][support])
        prep.c_F = float(np.mean(list(prep.operator_norms.values()))) if reports else 0.
        if reports and (not np.isfinite(prep.c_F) or prep.c_F <= 0):
            raise NumericalFailure("REPORT_GEOMETRY_FAILED")
        _bump(counters, "sufficient_geometry_preparations")
        _bump(counters, "preparation_accepted")
        return prep
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        _bump(counters, "preparation_failures")
        diagnostics = dict(getattr(exc, "diagnostics", {}), error=str(exc), counters=dict(counters))
        raise NumericalFailure("PREPARATION_FAILED", diagnostics) from exc


def alias_report(prep):
    if not isinstance(prep, Preparation):
        raise TypeError("Preparation required")
    _bump(prep.counters, "alias_reports")
    projections = {p: float(np.linalg.norm(prep.projected_reports[p])) for p in prep.report_patients}
    active = [p for p in prep.report_patients if projections[p] > 0.]
    norms = [prep.operator_norms[p] for p in active]
    spread = float((max(norms)-min(norms))/max(norms)) if norms else 0.
    return {"family_numerical_alias": bool(not active or spread <= 1e-12),
            "zero_projected_query": not active, "available_patient_norms": dict(prep.operator_norms),
            "active_projected_patient": active, "norm_relative_spread": spread,
            "projection_norms": projections, "c_F": prep.c_F, "relative_flag_tolerance": 1e-12,
            "classification": "Geometry-only numerical family alias flag; not exact theorem or fitted-response equality"}


def _statistics(prep, zero_offset):
    key = "ZERO" if zero_offset else "ROW"
    _bump(prep.counters, "sufficient_statistic_requests")
    if key in prep.cache:
        _bump(prep.counters, "sufficient_statistic_cache_hits")
        return prep.cache[key]
    residuals = {}
    for p in prep.patients:
        if zero_offset:
            offset = np.zeros(len(prep.z[p]))
        else:
            if p not in prep.reference_banks:
                raise NumericalFailure("REFERENCE_BANK_UNAVAILABLE", {"patient": p, "bank_failures": prep.bank_failures})
            _bump(prep.counters, "ROW_packet_attempts")
            packet = soft._packet(prep.images[p], _CountedMap(prep.mapping, prep.counters), prep.basis,
                                  prep.reference_banks[p], TAU, prep.counters, "ROW_RESIDUAL")
            offset = packet["row"]
        residuals[p] = (prep.truths[p].fraction-offset)/prep.sigma
    rbar = float(np.mean([residuals[p][prep.truths[p].valid_native].mean() for p in prep.patients]))
    native_rhs, centered_rhs = np.zeros(DIMENSION), np.zeros(DIMENSION)
    native_constant, centered_constant = 0., 0.
    for p in prep.patients:
        valid = prep.truths[p].valid_native
        z, r = prep.z[p][valid], residuals[p][valid]
        x, rc = z-prep.zbar, r-rbar
        xp, rp = z-z.mean(0), r-r.mean()
        weight = 1/(len(prep.patients)*len(z))
        native_rhs += weight*x.T @ rc; centered_rhs += weight*xp.T @ rp
        native_constant += weight*float(rc @ rc); centered_constant += weight*float(rp @ rp)
    query, normalized = np.zeros((DIMENSION, DIMENSION)), np.zeros((DIMENSION, DIMENSION))
    query_rhs, norm_rhs = np.zeros(DIMENSION), np.zeros(DIMENSION)
    query_constant, norm_constant = 0., 0.
    for p in prep.report_patients:
        support = prep.images[p].anchored_tumor & prep.images[p].count_present
        a = prep.images[p].operator[support]
        h = a @ (prep.z[p][support]-prep.zbar)
        v = float(a @ (residuals[p][support]-rbar))
        raw_weight = 1/(len(prep.report_patients)*prep.c_F)
        norm_weight = 1/(len(prep.report_patients)*prep.operator_norms[p])
        query += raw_weight*np.outer(h, h); normalized += norm_weight*np.outer(h, h)
        query_rhs += raw_weight*h*v; norm_rhs += norm_weight*h*v
        query_constant += raw_weight*v*v; norm_constant += norm_weight*v*v
    result = {"rbar": rbar, "native_rhs": native_rhs, "centered_rhs": centered_rhs,
              "native_constant": native_constant, "centered_constant": centered_constant,
              "query_gram": query, "norm_gram": normalized, "query_rhs": query_rhs,
              "norm_rhs": norm_rhs, "query_constant": query_constant, "norm_constant": norm_constant}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise NumericalFailure("NONFINITE_SUFFICIENT_STATISTICS")
    prep.cache[key] = result
    _bump(prep.counters, "sufficient_response_preparations")
    return result


@dataclass
class Model:
    arm: str
    alpha: float
    component_weight: float | None
    prep: Preparation
    status: str = "UNAVAILABLE"
    coef: np.ndarray | None = None
    rbar: float = 0.
    intercept: float = 0.
    rho: float = 0.
    diagnostics: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return self.status == "CONVERGED"

    @property
    def patients(self):
        return self.prep.patients

    @property
    def mapping(self):
        return self.prep.mapping

    @property
    def basis(self):
        return self.prep.basis

    @property
    def sigma(self):
        return self.prep.sigma

    @property
    def zbar(self):
        return self.prep.zbar


def fit_arm(prep, arm, alpha, component_weight):
    if not isinstance(prep, Preparation):
        raise NumericalFailure("FIT_INPUT_FAILED", {"counters": {"model_fit_invocations": 1, "model_fit_failures": 1}})
    before = dict(prep.counters)
    model = Model(arm, alpha, component_weight, prep, counters={"model_fit_invocations": 1})
    try:
        if arm not in ARMS or (alpha, component_weight) not in menu_for(arm):
            raise ValueError("Arm/configuration outside immutable four-option menu")
        if not np.isfinite(prep.trace) or prep.trace < 0 or not np.isfinite(prep.sigma) or prep.sigma <= 0:
            raise ValueError("Nonfinite/negative trace or nonpositive response scale")
        if arm in (ARMS[0], ARMS[1], ARMS[3]) and (len(prep.report_patients) < 2 or prep.c_F <= 0):
            raise ValueError("At least two available F reports and positive common c_F required")
        stats = _statistics(prep, arm == ARMS[5])
        if arm == ARMS[3]:
            gram, rhs, constant = stats["query_gram"].copy(), stats["query_rhs"].copy(), stats["query_constant"]
        else:
            gram, rhs, constant = prep.native_gram.copy(), stats["native_rhs"].copy(), stats["native_constant"]
            if arm in (ARMS[0], ARMS[1]):
                name = "query" if arm == ARMS[0] else "norm"
                gram += component_weight*stats[name+"_gram"]
                rhs += component_weight*stats[name+"_rhs"]
                constant += component_weight*stats[name+"_constant"]
            elif arm in (ARMS[4], ARMS[5]):
                gram += component_weight*prep.centered_gram
                rhs += component_weight*stats["centered_rhs"]
                constant += component_weight*stats["centered_constant"]
        model.rho = float(alpha*prep.trace/DIMENSION)
        if prep.trace > 0. and (not np.isfinite(model.rho) or model.rho <= 0.):
            raise NumericalFailure("AFFINE_RHO_FAILED", {"feature_trace": prep.trace,
                                                        "rho": model.rho, "alpha": alpha})
        normal = gram+model.rho*np.eye(DIMENSION)
        if prep.trace == 0.:
            coefficient = np.zeros(DIMENSION)
            _bump(model.counters, "exact_zero_trace_states")
        else:
            _bump(model.counters, "affine_cholesky_attempts")
            factor = cho_factor(normal, lower=True, check_finite=True)
            _bump(model.counters, "affine_linear_solves")
            coefficient = cho_solve(factor, rhs, check_finite=True)
        _bump(model.counters, "affine_fresh_validations")
        residual = float(np.max(np.abs(normal @ coefficient-rhs))/(1+np.max(np.abs(rhs))))
        objective = float(constant-2*coefficient @ rhs+coefficient @ normal @ coefficient)
        model.rbar = stats["rbar"]
        model.intercept = float(model.rbar-prep.zbar @ coefficient)
        model.diagnostics = {"relative_normal_residual": residual, "objective": objective,
                             "feature_trace": prep.trace, "rho": model.rho, "c_F": prep.c_F,
                             "lambda_effective": float(component_weight/prep.c_F) if arm == ARMS[0] else 0.,
                             "zero_trace": prep.trace == 0.}
        if not np.isfinite(coefficient).all() or not np.isfinite(objective) or not np.isfinite(model.intercept) or residual > 1e-9 or not np.isfinite(residual):
            raise NumericalFailure("AFFINE_FRESH_NORMAL_RESIDUAL_FAILED", model.diagnostics)
        model.coef = _frozen(coefficient)
        model.status = "CONVERGED"
        _bump(model.counters, "model_fit_accepted")
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        model.status = getattr(exc, "status", "FIT_FAILED")
        model.diagnostics = dict(getattr(exc, "diagnostics", {}), error=str(exc))
        _bump(model.counters, "model_fit_failures")
    for key, value in prep.counters.items():
        delta = value-before.get(key, 0)
        if delta:
            _bump(model.counters, key, delta)
    model.diagnostics["status"] = model.status
    return model


def predict_arm(model, image):
    counters = {"prediction_invocations": 1}
    if not isinstance(model, Model) or not isinstance(image, ImagePatient):
        _bump(counters, "prediction_failures")
        raise NumericalFailure("PREDICTION_INPUT_FAILED", {"counters": counters})
    if image.patient in model.prep.patients:
        _bump(counters, "prediction_failures")
        raise NumericalFailure("PREDICTION_F_RECIPIENT_FORBIDDEN", {"counters": counters})
    result = {"field": None, "raw_field": None, "unclipped_field": None, "row_field": None,
              "direct_fraction_report": None, "diagnostics": {"status": model.status, "counters": counters}}
    if not model.accepted:
        _bump(counters, "prediction_failures")
        return result
    try:
        prep = model.prep
        zero = model.arm == ARMS[5]
        key = (id(image), "ZERO" if zero else "ROW")
        _bump(counters, "deployment_packet_requests")
        if key not in prep.deployment_cache:
            mapping = _CountedMap(prep.mapping, counters)
            if zero:
                psi = mapping.transform(image)[2]
                z, row = prep.basis.transform(psi)[:, 1:], np.zeros(len(psi))
            else:
                if prep.deploy_bank is None:
                    raise NumericalFailure("REFERENCE_BANK_UNAVAILABLE")
                _bump(counters, "ROW_packet_attempts")
                packet = soft._packet(image, mapping, prep.basis, prep.deploy_bank, TAU, counters, "ROW_RESIDUAL")
                z, row = packet["psi"][:, 1:], packet["row"]
            prep.deployment_cache[key] = (image, _frozen(z), _frozen(row))
        else:
            _bump(counters, "deployment_packet_cache_hits")
        retained, z, row = prep.deployment_cache[key]
        if retained is not image:
            raise NumericalFailure("DEPLOYMENT_CACHE_IDENTITY_MISMATCH")
        raw = row+prep.sigma*(model.rbar+(z-prep.zbar) @ model.coef)
        field_value = np.clip(raw, 0, 1)
        if not np.isfinite(raw).all() or not np.isfinite(field_value).all() or np.any(field_value < 0) or np.any(field_value > 1):
            raise NumericalFailure("DEPLOYMENT_FIELD_FAILED")
        raw = _frozen(raw)
        result.update(field=_frozen(field_value), raw_field=raw, unclipped_field=raw, row_field=row)
        result["diagnostics"].update(status="VALIDATED", clipping_fraction=float(np.mean(raw != field_value)))
        _bump(counters, "prediction_accepted")
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError, NumericalFailure) as exc:
        _bump(counters, "prediction_failures")
        result["diagnostics"].update(status=getattr(exc, "status", "PREDICTION_FAILED"), error=str(exc),
                                     details=getattr(exc, "diagnostics", {}))
    return result


def model_snapshot(model):
    prep, bank = model.prep, model.prep.deploy_bank
    result = {"arm": model.arm, "status": model.status, "accepted": model.accepted,
              "patients": np.asarray(prep.patients, dtype=str), "alpha": model.alpha,
              "component_weight_present": model.component_weight is not None,
              "component_weight": 0. if model.component_weight is None else model.component_weight,
              "tau": TAU, "sigma": prep.sigma, "mean_y_F": prep.mean_y,
              "feature_trace": prep.trace, "rho": model.rho, "c_F": prep.c_F,
              "zbar": prep.zbar, "rbar": model.rbar, "intercept": model.intercept,
              "theta": np.empty(0) if model.coef is None else model.coef,
              "coef": np.empty(0) if model.coef is None else model.coef,
              "PCA_mean": prep.mapping.mean, "PCA_components": prep.mapping.components,
              "PCA_sd": prep.mapping.pc_sd, "basis_mean": prep.basis.mean, "basis_sd": prep.basis.sd,
              "reference_bank_available": bank is not None,
              "reference_patients": np.asarray((), dtype=str) if bank is None else np.asarray(bank.patients, dtype=str),
              "reference_centers": np.empty((0, 10)) if bank is None else bank.centers,
              "reference_capacity": np.empty(0) if bank is None else bank.capacity,
              "reference_values": np.empty(0) if bank is None else bank.values}
    for value in result.values():
        array = np.asarray(value)
        if array.dtype.kind == "O" or (array.dtype.kind in "fc" and not np.isfinite(array).all()):
            raise ValueError("Snapshots must contain finite non-object scalars/arrays")
    return result
