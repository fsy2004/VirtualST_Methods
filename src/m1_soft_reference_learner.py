"""In-memory, fitting-boundary soft-reference learners; no data readers or evaluator.

All outputs are fractions. Image-only deployment, fitting-only reference values,
patient-reference cross-fitting, and certified finite numerical status are explicit.
The primitive is separately owned: this module never changes its implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
from scipy.linalg import cho_factor, cho_solve, svd
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.m1_soft_transport import (solve_soft_transport, direct_row_coupling,
                                  barycentric_readout, transport_gradient)

ARMS = ("SOFT_RESIDUAL", "ROW_RESIDUAL", "HARD_RESIDUAL",
        "NU_BOUNDED_MEAN_DIAGNOSTIC", "LEARNED_GLOBAL_BIAS",
        "REFERENCE_CONTEXT", "DIRECT_SEMANTIC_REPORT",
        "Q_BOUNDED_MEAN_ABLATION", "PLAIN_CONTEXT", "ZERO")


class NumericalFailure(RuntimeError):
    def __init__(self, status, diagnostics=None):
        super().__init__(status)
        self.status, self.diagnostics = status, diagnostics or {}


def _frozen(value, dtype=np.float64):
    a = np.array(value, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _bool(value, n, name):
    a = np.asarray(value)
    if a.shape != (n,) or a.dtype != np.bool_:
        raise ValueError(f"{name} must be a bool[N] array")
    return _frozen(a, bool)


def _operator(value, n):
    if value is None:
        return None
    a = _frozen(value)
    if a.shape != (n,) or not np.isfinite(a).all() or np.linalg.norm(a) == 0 or abs(a.sum()) > 1e-10:
        raise ValueError("operator must be finite nonzero [N] with sum zero")
    return a


@dataclass(frozen=True)
class ImagePatient:
    patient: str
    embeddings: np.ndarray
    relative_depth: np.ndarray
    anchored_tumor: np.ndarray
    tumor: np.ndarray
    stroma: np.ndarray
    count_present: np.ndarray
    operator: np.ndarray | None = None

    def __post_init__(self):
        x = _frozen(self.embeddings)
        if not isinstance(self.patient, str) or not self.patient or x.ndim != 2 or x.shape[1] != 768 or len(x) < 1 or not np.isfinite(x).all():
            raise ValueError("patient and finite embeddings[N,768] are required")
        n = len(x)
        object.__setattr__(self, "embeddings", x)
        for name in ("anchored_tumor", "tumor", "stroma", "count_present"):
            object.__setattr__(self, name, _bool(getattr(self, name), n, name))
        d = _frozen(self.relative_depth)
        if d.shape != (n,) or np.isinf(d).any() or np.any(self.tumor & self.stroma) or np.any(self.anchored_tumor & ~self.tumor):
            raise ValueError("invalid image-only depth/compartment metadata")
        if np.any(~np.isfinite(d[self.anchored_tumor])) or np.any((d[self.anchored_tumor] < 0) | (d[self.anchored_tumor] > 1)):
            raise ValueError("anchored depths must be finite in [0,1]")
        if np.any(np.isfinite(d[~self.anchored_tumor])):
            raise ValueError("undefined depth must be NaN outside anchored tumor")
        a = _operator(self.operator, n)
        if a is not None:
            support = self.anchored_tumor & self.count_present
            if np.any((a != 0) & ~support) or abs(float(a @ np.nan_to_num(d))-1) > 1e-8:
                raise ValueError("operator must use fixed anchored count-ID support and normalized depth")
        object.__setattr__(self, "relative_depth", d)
        object.__setattr__(self, "operator", a)


@dataclass(frozen=True)
class FitTruth:
    patient: str
    fraction: np.ndarray
    valid_native: np.ndarray
    operator: np.ndarray | None
    primary_available: bool

    def __post_init__(self):
        y = _frozen(self.fraction)
        if y.ndim != 1 or len(y) < 1:
            raise ValueError("fraction must be [N]")
        valid = _bool(self.valid_native, len(y), "valid_native")
        if not np.isfinite(y[valid]).all() or np.any((y[valid] < 0) | (y[valid] > 1)) or np.any(~np.isnan(y[~valid])):
            raise ValueError("valid fractions lie in [0,1]; invalid fractions remain NaN")
        if not isinstance(self.primary_available, (bool, np.bool_)):
            raise ValueError("primary_available must be bool")
        a = _operator(self.operator, len(y))
        if self.primary_available and a is None:
            raise ValueError("available primary requires frozen operator")
        object.__setattr__(self, "fraction", y)
        object.__setattr__(self, "valid_native", valid)
        object.__setattr__(self, "operator", a)


def _bump(counter, name, amount=1):
    counter[name] = counter.get(name, 0) + amount


def _compact_solver(solved):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in solved.items() if not isinstance(v, np.ndarray) or v.ndim < 2}


@dataclass(frozen=True)
class ImageMap:
    patients: tuple[str, ...]
    mean: np.ndarray
    components: np.ndarray
    pc_sd: np.ndarray

    @classmethod
    def fit(cls, images):
        keys = tuple(sorted(images))
        x = np.concatenate([images[p].embeddings for p in keys])
        weights = np.concatenate([np.full(len(images[p].embeddings), 1/(len(keys)*len(images[p].embeddings))) for p in keys])
        mean = weights @ x
        _, singular, vt = svd((x-mean)*np.sqrt(weights[:, None]), full_matrices=False, check_finite=True)
        if len(singular) < 6 or singular[5]**2 <= 1e-10*max(1., singular[0]**2):
            raise ValueError("Fitting images have insufficient six-component positive PCA rank")
        components = vt[:6].copy()
        for row in components:
            j = np.argmax(np.abs(row))
            if row[j] < 0:
                row *= -1
        return cls(keys, _frozen(mean), _frozen(components), _frozen(singular[:6]))

    def transform(self, image):
        if not isinstance(image, ImagePatient):
            raise TypeError("ImagePatient only; no expression object")
        scores = (image.embeddings-self.mean) @ self.components.T/self.pc_sd
        if not np.isfinite(scores).all():
            raise NumericalFailure("NONFINITE_IMAGE_TRANSFORM")
        pc = np.clip(scores, -6, 6)
        depth = np.nan_to_num(image.relative_depth, nan=0.)
        phi = np.column_stack((pc, depth, image.anchored_tumor, image.tumor, image.stroma))
        g = np.array([pc[:, 0].mean(), pc[:, 1].mean(), image.tumor.mean(), image.stroma.mean(), image.anchored_tumor.mean(), depth.mean()])
        psi = np.column_stack((np.ones(len(phi)), phi, np.broadcast_to(g, (len(phi), 6)), (phi[:, :, None]*g).reshape(len(phi), 60)))
        return phi, g, psi


@dataclass(frozen=True)
class BasisScale:
    mean: np.ndarray
    sd: np.ndarray

    def transform(self, psi):
        return (psi-self.mean)/self.sd


@dataclass(frozen=True)
class ImageBank:
    patients: tuple[str, ...]
    centers: np.ndarray
    capacity: np.ndarray
    assignments: dict[str, np.ndarray]


@dataclass(frozen=True)
class ReferenceBank:
    patients: tuple[str, ...]
    centers: np.ndarray
    capacity: np.ndarray
    values: np.ndarray


def image_bank(images, mapping, counter=None):
    """H&E and count-ID metadata only; this API cannot receive RNA values."""
    counter = {} if counter is None else counter
    keys = tuple(sorted(images))
    if len(keys) < 2 or any(not images[p].count_present.any() for p in keys):
        raise ValueError("Reference bank requires at least two patients with declared count IDs")
    pieces = [mapping.transform(images[p])[0][images[p].count_present] for p in keys]
    x = np.concatenate(pieces)
    weights = np.concatenate([np.full(len(z), 1/(len(keys)*len(z))) for z in pieces])
    identifiers = [(p, int(i)) for p in keys for i in np.flatnonzero(images[p].count_present)]
    order = sorted(range(len(x)), key=lambda i: (tuple(x[i]), identifiers[i]))
    chosen = [order[0]]
    for _ in range(3):
        dist = np.min(np.sum((x[:, None]-x[chosen])**2, axis=2), axis=1)
        maximum = dist.max()
        if maximum <= 0:
            raise ValueError("Duplicate reference atoms; no K fallback")
        chosen.append(next(i for i in order if dist[i] == maximum))
    centers = x[chosen].copy()
    for _ in range(20):
        assignment = np.argmin(np.sum((x[:, None]-centers)**2, axis=2), axis=1)
        if set(assignment) != set(range(4)):
            raise ValueError("Empty reference atom; no restart")
        centers = np.array([(weights[assignment == k, None]*x[assignment == k]).sum(0)/weights[assignment == k].sum() for k in range(4)])
        _bump(counter, "lloyd_updates")
    permutation = sorted(range(4), key=lambda k: tuple(centers[k]))
    centers = centers[permutation]
    assignment = np.argmin(np.sum((x[:, None]-centers)**2, axis=2), axis=1)
    capacity = np.bincount(assignment, weights=weights, minlength=4)
    if np.any(capacity <= 0) or len(np.unique(centers, axis=0)) != 4:
        raise ValueError("Empty/duplicate final atom")
    assignments = {}
    cursor = 0
    for p, z in zip(keys, pieces):
        full = np.full(len(images[p].embeddings), -1, dtype=int)
        full[images[p].count_present] = assignment[cursor:cursor+len(z)]
        assignments[p] = _frozen(full, int)
        cursor += len(z)
    _bump(counter, "image_bank_preparations")
    return ImageBank(keys, _frozen(centers), _frozen(capacity), assignments)


def bind_reference_values(bank, truths):
    """Only value binding uses fitting truth; prototypes/capacity cannot change."""
    numerator, denominator = np.zeros(4), np.zeros(4)
    for p in bank.patients:
        truth = truths[p]
        eligible = truth.valid_native & (bank.assignments[p] >= 0)
        if not eligible.any():
            raise ValueError("Each declared reference patient needs valid native supervision")
        w = 1/(len(bank.patients)*eligible.sum())
        for k in range(4):
            use = eligible & (bank.assignments[p] == k)
            numerator[k] += w*truth.fraction[use].sum()
            denominator[k] += w*use.sum()
    if np.any(denominator <= 0):
        raise ValueError("Atom has no valid fraction; no zero imputation")
    return ReferenceBank(bank.patients, bank.centers, bank.capacity, _frozen(numerator/denominator))


@dataclass
class FoldPreparation:
    images: dict[str, ImagePatient]
    truths: dict[str, FitTruth]
    mapping: ImageMap
    basis: BasisScale
    reference_banks: dict[str, ReferenceBank]
    deploy_bank: ReferenceBank | None
    sigma: float
    mean_y: float
    counters: dict[str, int] = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    bank_failures: dict = field(default_factory=dict)
    deployment_cache: dict = field(default_factory=dict)


def prepare_fold(images, truths):
    images, truths = dict(images), dict(truths)
    if set(images) != set(truths) or len(images) < 3:
        raise ValueError("Exactly matching F-only images/truths and >=3 patients required")
    for p in images:
        image, truth = images[p], truths[p]
        if p != image.patient or p != truth.patient or len(truth.fraction) != len(image.embeddings) or np.any(truth.valid_native & ~image.count_present):
            raise ValueError("F identity/native-support mismatch")
        if truth.operator is not None and (image.operator is None or not np.array_equal(truth.operator, image.operator)):
            raise ValueError("Supervision operator must equal frozen image-only metadata")
        if truth.primary_available and (image.operator is None or not truth.valid_native[image.anchored_tumor & image.count_present].all()):
            raise ValueError("Primary validity cannot renormalize fixed support")
        if not truth.valid_native.any():
            raise ValueError("Fitting patient has no valid native fraction")
    mapping = ImageMap.fit(images)
    psi = {p: mapping.transform(images[p])[2] for p in sorted(images)}
    mean = sum(z.mean(0) for z in psi.values())/len(psi)
    variance = sum(((z-mean)**2).mean(0) for z in psi.values())/len(psi)
    sd = np.sqrt(variance); sd[sd < 1e-12] = 1.
    mean[0], sd[0] = 0., 1.
    basis = BasisScale(_frozen(mean), _frozen(sd))
    mean_y = float(np.mean([t.fraction[t.valid_native].mean() for t in truths.values()]))
    variance_y = np.mean([np.mean((t.fraction[t.valid_native]-mean_y)**2) for t in truths.values()])
    sigma = float(max(np.sqrt(variance_y), 1e-6))
    counters = {"PCA_fits": 1}
    banks, failures, deploy = {}, {}, None
    for recipient in (*sorted(images), "__DEPLOY__"):
        references = images if recipient == "__DEPLOY__" else {j: images[j] for j in images if j != recipient}
        _bump(counters, "reference_preparation_attempts")
        try:
            bank = bind_reference_values(image_bank(references, mapping, counters), truths)
            if recipient == "__DEPLOY__":
                deploy = bank
            else:
                banks[recipient] = bank
        except (ValueError, FloatingPointError, NumericalFailure) as exc:
            failures[recipient] = {"status": "REFERENCE_BANK_UNAVAILABLE", "reason": str(exc)}
            _bump(counters, "reference_preparation_failures")
    return FoldPreparation(images, truths, mapping, basis, banks, deploy, sigma, mean_y,
                           counters, bank_failures=failures)


def bounded_mean_projection(row, mu, target, reference):
    low, high = float(reference.min()), float(reference.max())
    if not low-1e-12 <= target <= high+1e-12:
        raise ValueError("Mean target outside reference range")
    if low == high:
        return np.full_like(row, low), {"mean_residual": abs(low-target), "clipping_fraction": 0., "shift": 0.}
    left, right = low-float(row.max()), high-float(row.min())
    for _ in range(100):
        mid = (left+right)/2
        value = np.clip(row+mid, low, high)
        if float(mu @ value) < target:
            left = mid
        else:
            right = mid
    shift = (left+right)/2
    value = np.clip(row+shift, low, high)
    residual = abs(float(mu @ value)-target)
    if residual > 1e-12:
        raise NumericalFailure("MEAN_PROJECTION_FAILED")
    return value, {"mean_residual": residual, "clipping_fraction": float(np.mean(value != row+shift)), "shift": shift}


def _packet(image, mapping, basis, bank, tau, counter, kind):
    if image.patient in bank.patients:
        raise ValueError("Recipient lineage occurs in reference bank")
    phi, g, psi = mapping.transform(image)
    psi = basis.transform(psi)
    mu = np.full(len(phi), 1/len(phi))
    cost = np.sum((phi[:, None]-bank.centers)**2, axis=2)/10.
    lognu = np.log(bank.capacity)-mu @ cost
    nu = np.exp(lognu-logsumexp(lognu))
    coupling = direct_row_coupling(cost, mu, nu, tau)
    _bump(counter, "row_closed_form_calls")
    weights = coupling/mu[:, None]
    row = weights @ bank.values
    result = {"phi": phi, "g": g, "psi": psi, "mu": mu, "cost": cost, "nu": nu,
              "r": bank.values, "weights": weights, "row": row, "offset": row,
              "centers": bank.centers, "reference_patients": bank.patients}
    if kind in ("SOFT_RESIDUAL", "HARD_RESIDUAL", "Q_BOUNDED_MEAN_ABLATION"):
        hard = kind == "HARD_RESIDUAL"
        kappa = np.inf if hard else 1.
        _bump(counter, "hard_solver_calls" if hard else "soft_solver_calls")
        solved = solve_soft_transport(cost, mu, nu, tau, kappa)
        _bump(counter, "solver_sweeps", solved["iterations"])
        if not solved["converged"]:
            raise NumericalFailure(solved["status"], {"solver": _compact_solver(solved)})
        if not hard:
            gradient = transport_gradient(solved["coupling"], cost, mu, nu, tau, kappa)
            center = (solved["coupling"]*gradient).sum(1)/mu
            gap = float(mu @ (center-gradient.min(1)))
            if gap < -1e-12 or gap > 1e-9*(1+np.max(np.abs(cost))+tau+kappa):
                raise NumericalFailure("FRESH_FW_GAP_FAILED", {"FW_gap": gap})
            solved = dict(solved, FW_gap=max(0., gap))
        pure = barycentric_readout(solved["coupling"], mu, bank.values)
        result.update({"solver": solved, "pure": pure, "q": solved["column_mass"]})
        if kind == "Q_BOUNDED_MEAN_ABLATION":
            result["offset"], result["projection"] = bounded_mean_projection(row, mu, float(solved["column_mass"] @ bank.values), bank.values)
            result["candidate_dependent_solver_cost_charged"] = True
        else:
            result["offset"] = pure
    elif kind == "NU_BOUNDED_MEAN_DIAGNOSTIC":
        result["offset"], result["projection"] = bounded_mean_projection(row, mu, float(nu @ bank.values), bank.values)
    elif kind == "REFERENCE_CONTEXT":
        result["psi"] = np.column_stack((psi, weights*bank.values))
    for key, value in list(result.items()):
        if isinstance(value, np.ndarray):
            result[key] = _frozen(value)
    return result


@dataclass(frozen=True)
class RegressionRecord:
    psi: np.ndarray
    offset: np.ndarray
    truth: FitTruth


def regression_system(records, sigma):
    m = len(records); reports = [r for r in records if r.truth.primary_available]
    if len(reports) < 2:
        raise ValueError("At least two available fitting-gradient patients required")
    rows, rhs = [], []
    for record in records:
        valid = record.truth.valid_native
        factor = 1/np.sqrt(m*valid.sum())
        rows.append(record.psi[valid]*factor)
        rhs.append((record.truth.fraction[valid]-record.offset[valid])/sigma*factor)
        if record.truth.primary_available:
            a = record.truth.operator; norm = np.linalg.norm(a)
            factor = 1/(norm*np.sqrt(len(reports)))
            rows.append((a @ record.psi)[None]*factor)
            # Invalid native sites have zero query weight; never replace required truth.
            y = np.where(valid, record.truth.fraction, 0.)
            rhs.append(np.array([a @ (y-record.offset)/sigma*factor]))
    return np.concatenate(rows), np.concatenate(rhs)


def solve_ridge(design, target, ridge, counter=None):
    if ridge <= 0 or not np.isfinite(ridge) or not np.isfinite(design).all() or not np.isfinite(target).all():
        raise ValueError("Finite strictly penalized ridge problem required")
    hessian = design.T @ design+ridge*np.eye(design.shape[1])
    rhs = design.T @ target
    coef = cho_solve(cho_factor(hessian, lower=True, check_finite=True), rhs)
    residual = float(np.max(np.abs(hessian @ coef-rhs))/(1+np.max(np.abs(rhs))))
    objective = float(np.sum((design @ coef-target)**2)+ridge*np.sum(coef**2))
    if counter is not None:
        _bump(counter, "cholesky_calls")
        _bump(counter, "ridge_linear_solves")
    if residual > 1e-9 or not np.isfinite(objective) or not np.isfinite(coef).all():
        raise NumericalFailure("NORMAL_GRADIENT_FAILED")
    return coef, {"objective": objective, "normal_gradient_residual": residual}


def _bias_descriptors(packet, sigma, mean_y):
    atom = np.column_stack((packet["centers"]/6., np.clip((packet["r"]-mean_y)/sigma, -6, 6)/6.))
    global_vector = packet["g"].copy(); global_vector[:2] /= 6.
    return atom, np.r_[1., global_vector]


def bias_objective_gradient(flat, packets, truths, sigma, mean_y, ridge, counter=None):
    """Analytic variable-projection envelope; this function never sees soft q."""
    B = np.asarray(flat).reshape(11, 7)
    if not np.isfinite(B).all():
        raise NumericalFailure("NONFINITE_BIAS")
    updated, records = [], []
    for packet, truth in zip(packets, truths):
        atom, global_vector = _bias_descriptors(packet, sigma, mean_y)
        logits = np.log(packet["nu"])[None]-packet["cost"]/packet["tau"]+(atom @ B @ global_vector)[None]
        W = np.exp(logits-logsumexp(logits, axis=1, keepdims=True))
        t = W @ packet["r"]
        records.append(RegressionRecord(packet["psi"], t, truth))
        updated.append((packet, atom, global_vector, W, t))
    design, target = regression_system(records, sigma)
    coef, stats = solve_ridge(design, target, ridge, counter)
    gradient = 2*ridge*B
    m = len(records); nreports = sum(t.primary_available for t in truths)
    for record, item in zip(records, updated):
        packet, atom, global_vector, W, t = item
        valid = record.truth.valid_native
        delta = np.zeros(len(t))
        error = (t+sigma*record.psi @ coef-record.truth.fraction)/sigma
        delta[valid] = 2*error[valid]/(sigma*m*valid.sum())
        if record.truth.primary_available:
            a = record.truth.operator
            query_error = float(a @ np.where(valid, error, 0.))
            delta += 2*query_error*a/(sigma*nreports*float(a @ a))
        score = delta @ (W*(packet["r"][None]-t[:, None]))
        gradient += np.outer(atom.T @ score, global_vector)
    value = stats["objective"]+ridge*float(np.sum(B**2))
    if counter is not None:
        _bump(counter, "bias_objective_calls")
        _bump(counter, "bias_gradient_calls")
    return value, gradient.ravel(), coef, stats


@dataclass
class FittedArm:
    arm: str
    tau: float
    ridge: float
    patients: tuple[str, ...]
    mapping: ImageMap
    basis: BasisScale
    bank: ReferenceBank | None
    sigma: float
    mean_y: float
    status: str = "UNAVAILABLE"
    coef: np.ndarray | None = None
    B: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)
    deployment_cache: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return self.status in ("CONVERGED", "NO_FIT")


def _training_packet(prep, p, arm, tau):
    # Candidate-q work reuses only a real, tagged SOFT solve on the same inputs.
    key_arm = "SOFT_RESIDUAL" if arm == "Q_BOUNDED_MEAN_ABLATION" else arm
    key = (p, key_arm, tau)
    _bump(prep.counters, "coupling_requests")
    if key not in prep.cache:
        prep.cache[key] = _packet(prep.images[p], prep.mapping, prep.basis, prep.reference_banks[p], tau, prep.counters, key_arm)
    else:
        _bump(prep.counters, "coupling_cache_hits")
    packet = dict(prep.cache[key], tau=tau)
    if arm == "Q_BOUNDED_MEAN_ABLATION":
        packet["offset"], packet["projection"] = bounded_mean_projection(packet["row"], packet["mu"], float(packet["q"] @ packet["r"]), packet["r"])
        packet["candidate_dependent_solver_cost_charged"] = True
        packet["shared_soft_solve_attribution"] = key
        _bump(prep.counters, "dependent_soft_solve_attributions")
        _bump(prep.counters, "dependent_shared_solver_sweeps", packet["solver"]["iterations"])
    return packet


def _deployment_packet(model, image, counter):
    # A retained immutable object guards identity against ID reuse and same-ID
    # image substitution. All lambda fits from this preparation share the cache.
    key_arm = "SOFT_RESIDUAL" if model.arm == "Q_BOUNDED_MEAN_ABLATION" else model.arm
    key = (id(image), key_arm, model.tau)
    _bump(counter, "deployment_coupling_requests")
    if key not in model.deployment_cache:
        packet = _packet(image, model.mapping, model.basis, model.bank, model.tau, counter, key_arm)
        model.deployment_cache[key] = (image, packet)
    else:
        retained_image, packet = model.deployment_cache[key]
        if retained_image is not image:
            raise NumericalFailure("DEPLOYMENT_CACHE_IDENTITY_MISMATCH")
        _bump(counter, "deployment_coupling_cache_hits")
    packet = dict(model.deployment_cache[key][1])
    if model.arm == "Q_BOUNDED_MEAN_ABLATION":
        packet["offset"], packet["projection"] = bounded_mean_projection(packet["row"], packet["mu"], float(packet["q"] @ packet["r"]), packet["r"])
        packet["candidate_dependent_solver_cost_charged"] = True
        packet["shared_soft_solve_attribution"] = (image.patient, key_arm, model.tau)
        _bump(counter, "dependent_soft_solve_attributions")
        _bump(counter, "dependent_shared_solver_sweeps", packet["solver"]["iterations"])
    return packet


def _direct_basis(packet, operator):
    return np.r_[operator @ packet["psi"], operator @ (packet["weights"]*packet["r"]), packet["g"], packet["nu"] @ packet["r"], packet["r"].min(), packet["r"].max()]


def fit_arm(prep, arm, tau, ridge):
    if arm not in ARMS or tau not in (.5, 2.) or ridge not in (.01, 1.):
        raise ValueError("Outside frozen arms/tau/ridge menu")
    model = FittedArm(arm, tau, ridge, tuple(sorted(prep.images)), prep.mapping, prep.basis,
                      prep.deploy_bank, prep.sigma, prep.mean_y, deployment_cache=prep.deployment_cache)
    start = dict(prep.counters)
    if arm == "ZERO":
        model.status = "NO_FIT"
        model.counters = {"supervised_fits": 0}
        return model
    _bump(prep.counters, "supervised_fits")
    try:
        if arm != "PLAIN_CONTEXT" and prep.bank_failures:
            raise NumericalFailure("REFERENCE_BANK_UNAVAILABLE", {"bank_failures": prep.bank_failures})
        keys = sorted(prep.images)
        truths = [prep.truths[p] for p in keys]
        if arm == "PLAIN_CONTEXT":
            packets = [{"psi": prep.basis.transform(prep.mapping.transform(prep.images[p])[2]), "offset": np.zeros(len(prep.images[p].embeddings))} for p in keys]
        else:
            packets = [_training_packet(prep, p, arm, tau) for p in keys]
        if arm == "DIRECT_SEMANTIC_REPORT":
            use = [(packet, truth) for packet, truth in zip(packets, truths) if truth.primary_available]
            if len(use) < 2:
                raise NumericalFailure("INSUFFICIENT_FITTING_REPORTS")
            design = np.array([_direct_basis(packet, truth.operator) for packet, truth in use])/np.sqrt(len(use))
            target = np.array([truth.operator @ (np.where(truth.valid_native, truth.fraction, 0.)-packet["row"])/prep.sigma for packet, truth in use])/np.sqrt(len(use))
            model.coef, model.diagnostics = solve_ridge(design, target, ridge, prep.counters)
        elif arm == "LEARNED_GLOBAL_BIAS":
            calls_before = prep.counters.get("bias_optimizer_calls", 0)
            def evaluate(flat):
                if prep.counters.get("bias_optimizer_calls", 0)-calls_before >= 2000:
                    raise NumericalFailure("BIAS_CALL_CAP_EXHAUSTED")
                _bump(prep.counters, "bias_optimizer_calls")
                value, gradient, _, _ = bias_objective_gradient(flat, packets, truths, prep.sigma, prep.mean_y, ridge, prep.counters)
                return value, gradient
            result = minimize(evaluate, np.zeros(77), jac=True, method="L-BFGS-B", bounds=[(-2., 2.)]*77,
                              options={"maxiter": 1000, "maxfun": 2000, "maxls": 20, "ftol": 1e-12, "gtol": 1e-6})
            _bump(prep.counters, "bias_final_validation_calls")
            value, gradient, coef, stats = bias_objective_gradient(result.x, packets, truths, prep.sigma, prep.mean_y, ridge, prep.counters)
            projected = float(np.max(np.abs(result.x-np.clip(result.x-gradient, -2., 2.))))
            model.diagnostics = dict(stats, objective=value, projected_gradient_residual=projected,
                                     optimizer_success=bool(result.success), optimizer_message=str(result.message),
                                     optimizer_calls=prep.counters.get("bias_optimizer_calls", 0)-calls_before,
                                     final_validation_calls=1,
                                     nonconvex_global_optimum_claim=False)
            if projected > 1e-6 or not np.isfinite(projected):
                raise NumericalFailure("UNCERTAIN_OPTIMIZATION", model.diagnostics)
            model.B, model.coef = _frozen(result.x.reshape(11, 7)), _frozen(coef)
        else:
            records = [RegressionRecord(packet["psi"], packet["offset"], truth) for packet, truth in zip(packets, truths)]
            design, target = regression_system(records, prep.sigma)
            model.coef, model.diagnostics = solve_ridge(design, target, ridge, prep.counters)
        model.coef = _frozen(model.coef)
        model.status = "CONVERGED"
        if arm != "PLAIN_CONTEXT":
            model.diagnostics["training_reference_patients"] = {p: list(prep.reference_banks[p].patients) for p in keys}
            model.diagnostics["pure_training_field_summaries"] = {p: {"native_sites": len(packet["row"]), "row_min": float(packet["row"].min()), "row_max": float(packet["row"].max()), "transport_present": "pure" in packet, "projection": packet.get("projection")} for p, packet in zip(keys, packets)}
            if arm == "Q_BOUNDED_MEAN_ABLATION":
                model.diagnostics["shared_soft_solve_attribution"] = {p: {"source_key": packet["shared_soft_solve_attribution"], "source_solver_sweeps": packet["solver"]["iterations"], "candidate_dependent": True} for p, packet in zip(keys, packets)}
        else:
            model.diagnostics["tau_alias_values"] = [.5, 2.]
    except (NumericalFailure, ValueError, FloatingPointError) as exc:
        reason = exc.status if isinstance(exc, NumericalFailure) else str(exc)
        model.status = "UNCERTAIN_OPTIMIZATION" if arm == "LEARNED_GLOBAL_BIAS" and reason != "REFERENCE_BANK_UNAVAILABLE" else "NUMERICAL_UNAVAILABLE"
        if isinstance(exc, NumericalFailure):
            model.diagnostics.update(exc.diagnostics)
        model.diagnostics["failure_reason"] = reason
        model.coef, model.B = None, None
    model.counters = {k: prep.counters.get(k, 0)-start.get(k, 0) for k in set(prep.counters) | set(start)}
    model.diagnostics["shared_preparation_totals"] = dict(prep.counters)
    return model


def predict_arm(model, image):
    """Only image-only metadata is accepted; no evaluation fraction/validity arguments."""
    if not isinstance(image, ImagePatient):
        raise TypeError("Deployment accepts ImagePatient only")
    if image.patient in model.patients:
        raise ValueError("Deployment recipient must be outside F and its reference lineage")
    counters = {}
    result = {"field": None, "direct_fraction_report": None, "raw_field": None,
              "unclipped_field": None, "row_field": None, "soft_field": None,
              "hard_field": None, "constant_nu_mean_field": None, "constant_q_mean_field": None,
              "diagnostics": {"status": model.status, "counters": counters}}
    if model.status not in ("CONVERGED", "NO_FIT"):
        return result
    if model.arm == "ZERO":
        result["field"] = np.zeros(len(image.embeddings))
        result["raw_field"] = result["field"].copy()
        result["unclipped_field"] = result["field"].copy()
        return result
    try:
        if model.arm == "PLAIN_CONTEXT":
            psi = model.basis.transform(model.mapping.transform(image)[2]); t = np.zeros(len(psi))
            packet = {"psi": psi, "offset": t}
        else:
            packet = _deployment_packet(model, image, counters)
            t, psi = packet["offset"], packet["psi"]
        if model.arm == "DIRECT_SEMANTIC_REPORT":
            if image.operator is None:
                result["diagnostics"]["status"] = "UNAVAILABLE_IMAGE_OPERATOR"
                return result
            a = image.operator
            raw = float(a @ packet["row"]+model.sigma*_direct_basis(packet, a) @ model.coef)
            result["direct_fraction_report"] = float(np.clip(raw, a[a < 0].sum(), a[a > 0].sum()))
            result["diagnostics"]["unclipped_direct_fraction_report"] = raw
            return result
        if model.arm == "LEARNED_GLOBAL_BIAS":
            atom, global_vector = _bias_descriptors(packet, model.sigma, model.mean_y)
            logits = np.log(packet["nu"])[None]-packet["cost"]/model.tau+(atom @ model.B @ global_vector)[None]
            weights = np.exp(logits-logsumexp(logits, axis=1, keepdims=True))
            t = weights @ packet["r"]
        unclip = t+model.sigma*psi @ model.coef
        result["field"] = np.clip(unclip, 0, 1)
        result["raw_field"], result["unclipped_field"] = t.copy(), unclip
        result["diagnostics"].update({
                                       "clipping_fraction": float(np.mean(result["field"] != unclip)),
                                       "reference_range_broken_before_clip": bool(model.arm != "PLAIN_CONTEXT" and np.any((unclip < packet["r"].min()) | (unclip > packet["r"].max())))})
        for key in ("q", "nu", "projection", "solver", "candidate_dependent_solver_cost_charged", "shared_soft_solve_attribution"):
            if key in packet:
                value = packet[key]
                result["diagnostics"][key] = (_compact_solver(value) if key == "solver" else value.tolist() if isinstance(value, np.ndarray) else value)
        if "row" in packet:
            result["row_field"] = packet["row"].copy()
            if "pure" in packet:
                result["hard_field" if model.arm == "HARD_RESIDUAL" else "soft_field"] = packet["pure"].copy()
            result["constant_nu_mean_field"] = packet["row"]+float(packet["nu"] @ packet["r"]-packet["mu"] @ packet["row"])
            if "q" in packet:
                result["constant_q_mean_field"] = packet["row"]+float(packet["q"] @ packet["r"]-packet["mu"] @ packet["row"])
    except NumericalFailure as exc:
        result["diagnostics"].update({"status": "NUMERICAL_UNAVAILABLE", "failure_reason": exc.status, **exc.diagnostics})
    return result


def model_snapshot(model):
    """Flat deployment arrays/scalars only; no raw fitting image or native truth."""
    kappa = (np.inf if model.arm == "HARD_RESIDUAL" else 1. if model.arm in ("SOFT_RESIDUAL", "Q_BOUNDED_MEAN_ABLATION") else 0.)
    bank = model.bank
    return {"arm": model.arm, "status": model.status, "tau": model.tau,
            "ridge": model.ridge, "kappa": kappa, "sigma": model.sigma,
            "mean_y_F": model.mean_y, "patients": np.asarray(model.patients),
            "PCA_mean": model.mapping.mean, "PCA_components": model.mapping.components,
            "PCA_sd": model.mapping.pc_sd, "basis_mean": model.basis.mean,
            "basis_sd": model.basis.sd, "reference_bank_available": bank is not None,
            "reference_patients": np.asarray((), dtype=str) if bank is None else np.asarray(bank.patients),
            "reference_centers": np.empty((0, 10)) if bank is None else bank.centers,
            "reference_capacity": np.empty(0) if bank is None else bank.capacity,
            "reference_values": np.empty(0) if bank is None else bank.values,
            "coef": np.empty(0) if model.coef is None else model.coef,
            "B": np.empty((0, 0)) if model.B is None else model.B}
