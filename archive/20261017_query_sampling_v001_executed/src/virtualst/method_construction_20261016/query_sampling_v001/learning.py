"""Supervised, fixed-penalty auxiliary learning for a finite sampling design.

Only fitting ROIs receive full edge truth. Every ROI is one finite population;
the loss averages design randomness inside it, then ROIs inside sources, then
sources. It does not regard edges/design draws as independent biological units.
The two modes fit the SAME linear family against their own RB or SRS risk.

Ancestry records are checked caller declarations, not proof of raw-data origin.
No real-data loader, automatic feature transform, intercept, search, clipping,
or target-sample adaptation is provided here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Literal

import numpy as np

from .geometry import CompiledDesign, FiniteObservationDesign


Mode = Literal["rb", "srs", "ordinary"]
PENALTY = 1.0
RCOND = 1e-12
NORMAL_RESIDUAL_TOL = 1e-8
CENTERING_POLICY = "per_roi_column_mean"
AUXILIARY_CENSUS_POLICY = "all_states_cover_active_edge_vertices_zero_design_contrasts"
DIRECT_CENSUS_POLICY = "states_cover_active_edge_vertices_zero_loss_original_weights_scaler_all_rows"
_SCHEMA = "virtualst.query_sampling_v001.learned_helper.v1"


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty identity")
    return value


def _texts(value, name, *, nonempty=True):
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of identities")
    result = tuple(value)
    if (nonempty and not result) or any(not isinstance(x, str) or not x.strip() for x in result):
        raise ValueError(f"{name} must contain nonempty identities")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _freeze(value):
    value = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)


def _real_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real; complex values cannot be discarded")
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc


def _array_hash(value):
    value = np.ascontiguousarray(value, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _mode(mode):
    if mode not in ("rb", "srs", "ordinary"):
        raise ValueError("mode must be 'rb', 'srs', or 'ordinary'")
    return mode


def _center(X):
    try:
        with np.errstate(over="raise", invalid="raise"):
            centered = X - X.mean(axis=0, keepdims=True)
    except FloatingPointError as exc:
        raise ValueError("Features exceed the finite supported centering scale") from exc
    return centered


@dataclass(frozen=True)
class InputAncestry:
    """Declared origin of one H input or training-only full-truth input."""

    input_id: str
    source_group: str
    role: str = "fitting"
    modality: Literal["h_only", "training_truth"] = "h_only"

    def __post_init__(self):
        _text(self.input_id, "input_id")
        _text(self.source_group, "source_group")
        if self.role != "fitting":
            raise ValueError("Input ancestry role must be fitting; evaluation RNA is forbidden")
        if self.modality not in ("h_only", "training_truth"):
            raise ValueError("Input ancestry modality must be h_only or training_truth")


@dataclass(frozen=True, eq=False, kw_only=True)
class TrainingROI:
    """One complete FITTING population with exact edge-ordered features/truth.

    X contains only H-derived inputs. full_t is supervised training truth and
    never enters model.predict. Every input must have declared fitting-source
    ancestry; both H and truth declarations are mandatory. Feature production
    inside its fitting boundary remains the caller's responsibility.
    """

    source_group: str
    roi_id: str
    design: CompiledDesign | FiniteObservationDesign
    X: np.ndarray
    full_t: np.ndarray
    feature_names: tuple[str, ...]
    feature_identity: str
    input_ancestry: tuple[InputAncestry, ...]
    role: str = "fitting"

    def __post_init__(self):
        _text(self.source_group, "source_group")
        _text(self.roi_id, "roi_id")
        _text(self.feature_identity, "feature_identity")
        if self.role != "fitting":
            raise ValueError("TrainingROI role must be fitting")
        if not isinstance(self.design, (CompiledDesign, FiniteObservationDesign)):
            raise TypeError("design must be a compiled finite observation design")
        if self.design.source_group != self.source_group or self.design.query_id != self.roi_id:
            raise ValueError("TrainingROI source/ROI must match its compiled geometry")
        if self.design.n_edges == 0:
            raise ValueError("Empty M=0 populations are unavailable; exclude explicitly before fitting")
        X = _real_array(self.X, "X")
        full_t = _real_array(self.full_t, "full_t")
        if X.ndim != 2 or X.shape[0] != self.design.n_edges or X.shape[1] == 0:
            raise ValueError("X must be population_edges x features, with at least one feature")
        if full_t.shape != (self.design.n_edges,):
            raise ValueError("full_t must match the full edge population")
        if not np.isfinite(X).all() or not np.isfinite(full_t).all():
            raise ValueError("Training features and full edge truth must be finite")
        names = _texts(self.feature_names, "feature_names")
        if len(names) != X.shape[1]:
            raise ValueError("feature_names must match X columns")
        ancestry = tuple(self.input_ancestry)
        if not ancestry or any(not isinstance(a, InputAncestry) for a in ancestry):
            raise ValueError("Typed fitting input_ancestry is required")
        if any(a.source_group != self.source_group for a in ancestry):
            raise ValueError("Every ancestry source must match this fitting ROI source")
        if {a.modality for a in ancestry} != {"h_only", "training_truth"}:
            raise ValueError("Both H-only and training-truth ancestry are required")
        if len({a.input_id for a in ancestry}) != len(ancestry):
            raise ValueError("Input ancestry IDs must be unique within an ROI")
        object.__setattr__(self, "X", _freeze(X))
        object.__setattr__(self, "full_t", _freeze(full_t))
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "input_ancestry", ancestry)


@dataclass(frozen=True)
class FittingRecord:
    roi_id: str
    source_group: str
    geometry_fingerprint: str
    X_fingerprint: str
    truth_fingerprint: str
    n_edges: int
    n_designs: int
    risk_weight: float
    n_census_states: int = 0


@dataclass(frozen=True)
class FitCost:
    """Actual code work, separately labeled from scientific fitting activity."""

    evidence_kind: str
    fitting_objects: int
    closed_solves: int
    scientific_fitting_objects: int
    scientific_closed_solves: int
    optimizer_updates: int
    n_sources: int
    n_rois: int
    n_features: int
    n_design_rows: int
    augmented_rows: int
    augmented_rank: int
    solve_seconds: float
    fit_seconds: float
    objective: float
    gradient_inf_norm: float
    relative_normal_residual: float
    fitting_components: int = 1
    learned_transform_components: int = 0


def _validated_training(rois, allowed_fit_sources, held_sources, mode, roi_type=TrainingROI):
    if mode is not None:
        _mode(mode)
    allowed = _texts(allowed_fit_sources, "allowed_fit_sources")
    held = _texts(held_sources, "held_sources", nonempty=False)
    if set(allowed) & set(held):
        raise ValueError("Allowed fitting and held sources must be disjoint")
    rois = tuple(rois)
    if not rois or any(not isinstance(r, roi_type) for r in rois):
        raise ValueError("At least one correctly typed fitting ROI is required")
    if len({r.roi_id for r in rois}) != len(rois):
        raise ValueError("ROI IDs must be globally unique")
    if any(r.source_group not in allowed or r.source_group in held for r in rois):
        raise ValueError("Every fitting source must be allowed and excluded from held sources")
    names, identity = rois[0].feature_names, rois[0].feature_identity
    if any(r.feature_names != names or r.feature_identity != identity for r in rois):
        raise ValueError("Every fitting ROI must use exactly the same feature names and identity")
    ancestry = {}
    for roi in rois:
        for entry in roi.input_ancestry:
            if entry.source_group not in allowed or entry.source_group in held:
                raise ValueError("Held/non-fitting input ancestry is forbidden")
            if entry.input_id in ancestry and ancestry[entry.input_id] != entry:
                raise ValueError("Repeated ancestry input IDs must have consistent declarations")
            ancestry[entry.input_id] = entry
    rois = tuple(sorted(rois, key=lambda r: r.roi_id))
    counts = Counter(r.source_group for r in rois)
    weights = tuple(1.0 / (len(counts) * counts[r.source_group]) for r in rois)
    return rois, tuple(sorted(allowed)), tuple(sorted(held)), weights, tuple(ancestry[k] for k in sorted(ancestry))


def _design_system(rois, weights, mode):
    matrices, targets = [], []
    for roi, weight in zip(rois, weights):
        # Geometry mode rows are (weights - u); each row has its declared p(F).
        contrasts = roi.design.contrast_rows(mode)
        if contrasts.shape != (roi.design.n_designs, roi.design.n_edges) or roi.design.n_designs == 0:
            raise ValueError("Compiled design contrast rows do not match the declared design")
        # A whole-design active-vertex census is deployed as the exact known T
        # for every assisted arm. Preserve its original zero-valued loss rows.
        # Mixed-S unpadded history estimators retain their original contrasts.
        if np.all(_census_state_mask(roi.design)):
            contrasts = np.zeros_like(contrasts)
        try:
            with np.errstate(over="raise", invalid="raise"):
                scale = np.sqrt(weight * roi.design.probabilities)
                matrices.append(scale[:, None] * (contrasts @ _center(roi.X)))
                targets.append(scale * (contrasts @ roi.full_t))
        except FloatingPointError as exc:
            raise ValueError("Design system exceeds the finite supported numeric scale") from exc
    A, target = np.vstack(matrices), np.concatenate(targets)
    if not np.isfinite(A).all() or not np.isfinite(target).all():
        raise ValueError("Finite design system required")
    return A, target


def _census_state_mask(design):
    """Geometry-only known-T states: every original active edge vertex is in S."""
    active = {vertex for edge in design.edge_ids for vertex in edge}
    return np.array([bool(active) and active.issubset(endpoints)
                     for endpoints in design.endpoint_sets], dtype=bool)


def design_objective_and_gradient(coefficients, rois, *, allowed_fit_sources, held_sources, mode):
    """Exact source-equal/ROI-uniform design risk plus fixed ||theta||^2.

    No covariance eigendecomposition/clipping is needed: this is evaluated from
    the enumerated contrast rows. All supplied coefficients are penalized,
    including any constant columns (which centering annihilates).
    """
    rois, _, _, weights, _ = _validated_training(rois, allowed_fit_sources, held_sources, mode)
    theta = _real_array(coefficients, "coefficients")
    if theta.shape != (rois[0].X.shape[1],) or not np.isfinite(theta).all():
        raise ValueError("Finite coefficient vector must match the exact feature schema")
    A, target = _design_system(rois, weights, mode)
    with np.errstate(over="raise", invalid="raise"):
        try:
            error = A @ theta - target
            objective = float(error @ error + PENALTY * (theta @ theta))
            gradient = 2.0 * (A.T @ error + PENALTY * theta)
        except FloatingPointError as exc:
            raise ValueError("Objective exceeds the finite supported numeric scale") from exc
    return objective, _freeze(gradient)


@dataclass(frozen=True, eq=False, kw_only=True)
class LearnedHelper:
    coefficients: np.ndarray
    mode: Mode
    feature_names: tuple[str, ...]
    feature_identity: str
    input_ancestry: tuple[InputAncestry, ...]
    fitting_records: tuple[FittingRecord, ...]
    allowed_fit_sources: tuple[str, ...]
    held_sources: tuple[str, ...]
    cost: FitCost
    penalty: float = PENALTY
    rcond: float = RCOND
    centering_policy: str = CENTERING_POLICY
    status: str = "closed_solve"
    census_policy: str = AUXILIARY_CENSUS_POLICY
    solve_relative_tolerance: float = NORMAL_RESIDUAL_TOL

    _component_counts = (1, 0)

    def __post_init__(self):
        _mode(self.mode)
        if self.penalty != PENALTY or self.rcond != RCOND or self.centering_policy != CENTERING_POLICY:
            raise ValueError("This helper fixes penalty=1, rcond=1e-12 and per-ROI centering")
        if self.census_policy != AUXILIARY_CENSUS_POLICY:
            raise ValueError("Unsupported auxiliary known-census fitting policy")
        self._validate_common()

    def _validate_common(self):
        if self.solve_relative_tolerance != NORMAL_RESIDUAL_TOL:
            raise ValueError("The normal-equation residual tolerance is fixed at 1e-8")
        names = _texts(self.feature_names, "feature_names")
        _text(self.feature_identity, "feature_identity")
        theta = _real_array(self.coefficients, "coefficients")
        if theta.shape != (len(names),) or not np.isfinite(theta).all():
            raise ValueError("Finite coefficients must match feature names")
        if self.status != "closed_solve":
            raise ValueError("Only a completed closed_solve model may be persisted")
        allowed = _texts(self.allowed_fit_sources, "allowed_fit_sources")
        held = _texts(self.held_sources, "held_sources", nonempty=False)
        if set(allowed) & set(held):
            raise ValueError("Fitting/held source declarations must be disjoint")
        ancestry, records = tuple(self.input_ancestry), tuple(self.fitting_records)
        if not ancestry or any(not isinstance(a, InputAncestry) for a in ancestry):
            raise ValueError("Typed fitting input ancestry is required")
        if len({a.input_id for a in ancestry}) != len(ancestry):
            raise ValueError("Model ancestry must be deduplicated by input ID")
        if not records or any(not isinstance(r, FittingRecord) for r in records):
            raise ValueError("Typed fitting records are required")
        if len({r.roi_id for r in records}) != len(records):
            raise ValueError("Model fitting ROI IDs must be unique")
        if any(r.source_group not in allowed or r.source_group in held for r in records):
            raise ValueError("Model fitting record has forbidden source ancestry")
        if any(a.source_group not in allowed or a.source_group in held for a in ancestry):
            raise ValueError("Model input ancestry has a held/non-fitting source")
        if not isinstance(self.cost, FitCost):
            raise ValueError("Typed actual fit cost is required")
        sources = {r.source_group for r in records}
        counts = Counter(r.source_group for r in records)
        for record in records:
            for field in ("roi_id", "source_group", "geometry_fingerprint", "X_fingerprint", "truth_fingerprint"):
                _text(getattr(record, field), field)
            if record.n_edges < 1 or record.n_designs < 1:
                raise ValueError("Fitting populations and their designs must be nonempty")
            if not isinstance(record.n_census_states, int) or not 0 <= record.n_census_states <= record.n_designs:
                raise ValueError("Fitting census state counts must match the original design population")
            if record.risk_weight != 1.0 / (len(sources) * counts[record.source_group]):
                raise ValueError("Fitting record risk weights must be source-equal and ROI-uniform")
        if {a.source_group for a in ancestry} != sources:
            raise ValueError("Model ancestry sources must match actual fitting sources")
        for source in sources:
            if {a.modality for a in ancestry if a.source_group == source} != {"h_only", "training_truth"}:
                raise ValueError("Every fitting source requires H and training-truth ancestry")
        cost = self.cost
        scientific = int(cost.evidence_kind == "scientific")
        if cost.evidence_kind not in ("constructed", "scientific"):
            raise ValueError("Fit cost evidence_kind must be constructed or scientific")
        if (cost.fitting_objects, cost.closed_solves, cost.scientific_fitting_objects,
                cost.scientific_closed_solves, cost.optimizer_updates) != (1, 1, scientific, scientific, 0):
            raise ValueError("Fit cost must record one actual closed solve and its scientific status")
        if (cost.fitting_components, cost.learned_transform_components) != self._component_counts:
            raise ValueError("Fit components must match the model and its learned preprocessing")
        n_design_rows = sum(r.n_designs for r in records)
        expected_rank = len(names)
        if self._component_counts == (2, 1) and all(r.n_census_states == r.n_designs for r in records):
            expected_rank -= 1  # No direct data loss: minimum-norm intercept is zero.
            if np.any(theta != 0):
                raise ValueError("An all-census direct fit must retain the zero minimum-norm coefficients")
        if (cost.n_sources, cost.n_rois, cost.n_features, cost.n_design_rows,
                cost.augmented_rows, cost.augmented_rank) != (
                len(sources), len(records), len(names), n_design_rows, n_design_rows + len(names), expected_rank):
            raise ValueError("Fit cost dimensions/rank must match the fitted object")
        if any(not np.isfinite(v) or v < 0 for v in (
                cost.solve_seconds, cost.fit_seconds, cost.objective,
                cost.gradient_inf_norm, cost.relative_normal_residual)):
            raise ValueError("Finite nonnegative fit diagnostics required")
        if cost.relative_normal_residual > self.solve_relative_tolerance:
            raise ValueError("Closed solve exceeds the fixed normal-equation residual tolerance")
        if cost.fit_seconds < cost.solve_seconds:
            raise ValueError("Whole-fit time must include closed-solve time")
        object.__setattr__(self, "coefficients", _freeze(theta))
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "input_ancestry", ancestry)
        object.__setattr__(self, "fitting_records", records)
        object.__setattr__(self, "allowed_fit_sources", allowed)
        object.__setattr__(self, "held_sources", held)

    @property
    def training_design(self):
        return self.mode

    @property
    def fitting_roi_ids(self):
        return tuple(r.roi_id for r in self.fitting_records)

    @property
    def fitting_sources(self):
        return tuple(sorted({r.source_group for r in self.fitting_records}))

    @property
    def geometry_fingerprints(self):
        return tuple(r.geometry_fingerprint for r in self.fitting_records)

    def _metadata(self):
        return {
            "schema": _SCHEMA, "mode": self.mode, "feature_names": list(self.feature_names),
            "feature_identity": self.feature_identity,
            "input_ancestry": [asdict(a) for a in self.input_ancestry],
            "fitting_records": [asdict(r) for r in self.fitting_records],
            "allowed_fit_sources": list(self.allowed_fit_sources), "held_sources": list(self.held_sources),
            "cost": asdict(self.cost), "penalty": self.penalty, "rcond": self.rcond,
            "centering_policy": self.centering_policy, "status": self.status, "census_policy": self.census_policy,
            "solve_relative_tolerance": self.solve_relative_tolerance,
            "coefficient_fingerprint": _array_hash(self.coefficients),
        }

    @property
    def identity(self):
        return hashlib.sha256(_canonical(self._metadata())).hexdigest()

    def predict(self, X, *, feature_names, feature_identity):
        """Predict ONE ROI's entire edge population before any target assay.

        Each call centers all columns within that one ROI. Concatenating ROIs
        changes the transform and is forbidden by the one-ROI caller contract.
        The returned helper is signed and immutable; it is never clipped.
        """
        names = _texts(feature_names, "feature_names")
        if names != self.feature_names or feature_identity != self.feature_identity:
            raise ValueError("Prediction requires exact fitted feature names and identity")
        X = _real_array(X, "X")
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != len(names) or not np.isfinite(X).all():
            raise ValueError("Prediction X must be one nonempty finite ROI edge-by-feature matrix")
        try:
            with np.errstate(over="raise", invalid="raise"):
                prediction = _center(X) @ self.coefficients
        except FloatingPointError as exc:
            raise ValueError("Prediction exceeds the finite supported numeric scale") from exc
        if not np.isfinite(prediction).all():
            raise ValueError("Finite prediction required")
        return _freeze(prediction)

    def save(self, directory):
        """Create a new immutable JSON/NPZ artifact and immediately reload-check it."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        arrays = directory / "coefficients.npz"
        np.savez(arrays, coefficients=self.coefficients)
        metadata = self._metadata()
        metadata.update(identity=self.identity, arrays_file="coefficients.npz",
                        arrays_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest())
        manifest = directory / "model.json"
        manifest.write_bytes(_canonical(metadata) + b"\n")
        loaded = load_helper(directory)
        if loaded.identity != self.identity or not np.array_equal(loaded.coefficients, self.coefficients):
            raise RuntimeError("Saved model reload did not preserve identity and coefficients")
        return manifest


def fit_supervised_helper(rois, *, allowed_fit_sources, held_sources, mode,
                          evidence_kind):
    """One augmented least-squares solve; fixed lambda=1 and rcond=1e-12.

    `evidence_kind` is a required caller declaration. It does not turn a
    real-data fit into a nonscientific activity. The cost always counts the
    actual fitting object and closed solve, even on a constructed law.
    """
    started = time.perf_counter()
    if evidence_kind not in ("constructed", "scientific"):
        raise ValueError("evidence_kind must be constructed or scientific")
    rois, allowed, held, weights, ancestry = _validated_training(
        rois, allowed_fit_sources, held_sources, mode)
    A, target = _design_system(rois, weights, mode)
    n_features = A.shape[1]
    augmented = np.vstack((A, np.eye(n_features)))
    augmented_target = np.concatenate((target, np.zeros(n_features)))
    solve_started = time.perf_counter()
    coefficients, _, rank, _ = np.linalg.lstsq(augmented, augmented_target, rcond=RCOND)
    solve_seconds = time.perf_counter() - solve_started
    if rank != n_features or not np.isfinite(coefficients).all():
        raise ValueError("Fixed-rcond augmented solve did not identify every penalized coefficient")
    error = A @ coefficients - target
    objective = float(error @ error + coefficients @ coefficients)
    half_gradient = A.T @ error + coefficients
    gradient_norm = float(np.max(np.abs(2.0 * half_gradient)))
    normal_scale = 1.0 + float(np.linalg.norm(A.T @ target, ord=np.inf))
    relative_residual = float(np.linalg.norm(half_gradient, ord=np.inf) / normal_scale)
    if not np.isfinite(relative_residual) or relative_residual > NORMAL_RESIDUAL_TOL:
        raise ValueError("Closed solve exceeds the fixed normal-equation residual tolerance")
    records = tuple(FittingRecord(
        roi_id=r.roi_id, source_group=r.source_group, geometry_fingerprint=r.design.fingerprint,
        X_fingerprint=_array_hash(r.X), truth_fingerprint=_array_hash(r.full_t),
        n_edges=r.design.n_edges, n_designs=r.design.n_designs, risk_weight=w,
        n_census_states=int(np.count_nonzero(_census_state_mask(r.design))),
    ) for r, w in zip(rois, weights))
    scientific = int(evidence_kind == "scientific")
    cost = FitCost(
        evidence_kind=evidence_kind, fitting_objects=1, closed_solves=1,
        scientific_fitting_objects=scientific, scientific_closed_solves=scientific,
        optimizer_updates=0, n_sources=len({r.source_group for r in rois}), n_rois=len(rois),
        n_features=n_features, n_design_rows=len(A), augmented_rows=len(augmented),
        augmented_rank=int(rank), solve_seconds=solve_seconds,
        fit_seconds=time.perf_counter() - started, objective=objective,
        gradient_inf_norm=gradient_norm, relative_normal_residual=relative_residual,
    )
    return LearnedHelper(
        coefficients=coefficients, mode=mode, feature_names=rois[0].feature_names,
        feature_identity=rois[0].feature_identity, input_ancestry=ancestry,
        fitting_records=records, allowed_fit_sources=allowed, held_sources=held, cost=cost,
    )


def load_helper(directory):
    """Reload a no-pickle artifact, validating bytes, metadata and model identity."""
    directory = Path(directory)
    manifest = directory if directory.is_file() else directory / "model.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    expected = {
        "schema", "mode", "feature_names", "feature_identity", "input_ancestry", "fitting_records",
        "allowed_fit_sources", "held_sources", "cost", "penalty", "rcond", "centering_policy",
        "status", "census_policy", "solve_relative_tolerance", "coefficient_fingerprint", "identity", "arrays_file", "arrays_sha256",
    }
    if not isinstance(metadata, dict) or set(metadata) != expected or metadata["schema"] != _SCHEMA:
        raise ValueError("Unsupported or incomplete model manifest")
    if metadata["arrays_file"] != "coefficients.npz":
        raise ValueError("Model arrays_file must be the fixed local coefficients.npz")
    arrays = manifest.parent / "coefficients.npz"
    if hashlib.sha256(arrays.read_bytes()).hexdigest() != metadata["arrays_sha256"]:
        raise ValueError("Model NPZ byte checksum mismatch")
    try:
        with np.load(arrays, allow_pickle=False) as archive:
            if set(archive.files) != {"coefficients"}:
                raise ValueError("Only coefficients may be persisted in the model NPZ")
            coefficients = archive["coefficients"]
            if coefficients.dtype != np.dtype("float64"):
                raise ValueError("Model coefficients must be float64")
            coefficients = np.array(coefficients, copy=True)
    except (OSError, TypeError) as exc:
        raise ValueError("Invalid no-pickle model NPZ") from exc
    if _array_hash(coefficients) != metadata["coefficient_fingerprint"]:
        raise ValueError("Model coefficient content fingerprint mismatch")
    try:
        model = LearnedHelper(
            coefficients=coefficients, mode=metadata["mode"],
            feature_names=metadata["feature_names"], feature_identity=metadata["feature_identity"],
            input_ancestry=tuple(InputAncestry(**a) for a in metadata["input_ancestry"]),
            fitting_records=tuple(FittingRecord(**r) for r in metadata["fitting_records"]),
            allowed_fit_sources=metadata["allowed_fit_sources"], held_sources=metadata["held_sources"],
            cost=FitCost(**metadata["cost"]), penalty=metadata["penalty"], rcond=metadata["rcond"],
            centering_policy=metadata["centering_policy"], status=metadata["status"],
            census_policy=metadata["census_policy"],
            solve_relative_tolerance=metadata["solve_relative_tolerance"],
        )
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid typed model metadata") from exc
    if model.identity != metadata["identity"]:
        raise ValueError("Model metadata/identity checksum mismatch")
    return model


DIRECT_SCALING_POLICY = "fit_source_roi_state_weighted_nonintercept_population_sd"
_DIRECT_SCHEMA = "virtualst.query_sampling_v001.direct_conditional_ridge.v1"


@dataclass(frozen=True, eq=False, kw_only=True)
class DirectTrainingROI:
    """One fitting ROI's legal direct-query features, one row per design state.

    Z must be compiled from the declared H and that state's endpoint counts.
    The row correspondence and typed ancestry are caller declarations, not a
    proof that an arbitrary supplied matrix was produced without hidden truth.
    Repeated endpoint states retain their original design probabilities; they
    do not become additional independent ROIs.
    """

    source_group: str
    roi_id: str
    design: CompiledDesign | FiniteObservationDesign
    Z: np.ndarray
    target_T: float
    state_probabilities: np.ndarray
    feature_names: tuple[str, ...]
    feature_identity: str
    input_ancestry: tuple[InputAncestry, ...]
    role: str = "fitting"

    def __post_init__(self):
        _text(self.source_group, "source_group")
        _text(self.roi_id, "roi_id")
        _text(self.feature_identity, "feature_identity")
        if self.role != "fitting":
            raise ValueError("DirectTrainingROI role must be fitting")
        if not isinstance(self.design, (CompiledDesign, FiniteObservationDesign)):
            raise TypeError("design must be a compiled finite observation design")
        if self.design.source_group != self.source_group or self.design.query_id != self.roi_id:
            raise ValueError("Direct training source/ROI must match its geometry")
        if self.design.n_edges == 0 or self.design.n_designs == 0:
            raise ValueError("Empty populations are unavailable for direct fitting")
        Z = _real_array(self.Z, "Z")
        probabilities = _real_array(self.state_probabilities, "state_probabilities")
        if Z.ndim != 2 or Z.shape[0] != self.design.n_designs or Z.shape[1] < 1:
            raise ValueError("Z must have one row per exact design state and an intercept column")
        if not np.isfinite(Z).all() or not np.all(Z[:, 0] == 1.0):
            raise ValueError("Finite Z with an exact all-one leading intercept is required")
        if probabilities.shape != (len(Z),) or not np.array_equal(probabilities, self.design.probabilities):
            raise ValueError("State probabilities must exactly equal the compiled design law")
        target = _real_array(self.target_T, "target_T")
        if target.shape != () or not np.isfinite(target):
            raise ValueError("target_T must be one finite full fitting-population query")
        names = _texts(self.feature_names, "feature_names")
        if len(names) != Z.shape[1] or names[0] != "intercept":
            raise ValueError("Feature names must match Z and start with intercept")
        ancestry = tuple(self.input_ancestry)
        if not ancestry or any(not isinstance(a, InputAncestry) for a in ancestry):
            raise ValueError("Typed fitting input ancestry required")
        if any(a.source_group != self.source_group for a in ancestry):
            raise ValueError("Every direct input ancestry source must match the fitting ROI")
        if {a.modality for a in ancestry} != {"h_only", "training_truth"}:
            raise ValueError("Both H and training truth ancestry required")
        if len({a.input_id for a in ancestry}) != len(ancestry):
            raise ValueError("Input ancestry IDs must be unique within an ROI")
        object.__setattr__(self, "Z", _freeze(Z))
        object.__setattr__(self, "state_probabilities", _freeze(probabilities))
        object.__setattr__(self, "target_T", float(target))
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "input_ancestry", ancestry)


@dataclass(frozen=True, eq=False, kw_only=True)
class DirectConditionalRidge:
    """Same-input direct query comparator with a fit-only frozen standardizer."""

    coefficients: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    feature_names: tuple[str, ...]
    feature_identity: str
    input_ancestry: tuple[InputAncestry, ...]
    fitting_records: tuple[FittingRecord, ...]
    allowed_fit_sources: tuple[str, ...]
    held_sources: tuple[str, ...]
    cost: FitCost
    penalty: float = PENALTY
    rcond: float = RCOND
    scaling_policy: str = DIRECT_SCALING_POLICY
    intercept_policy: str = "leading_exact_one_unpenalized"
    status: str = "closed_solve"
    census_policy: str = DIRECT_CENSUS_POLICY
    solve_relative_tolerance: float = NORMAL_RESIDUAL_TOL

    _component_counts = (2, 1)

    def __post_init__(self):
        if self.penalty != PENALTY or self.rcond != RCOND:
            raise ValueError("Direct ridge fixes penalty=1 and rcond=1e-12")
        if self.scaling_policy != DIRECT_SCALING_POLICY or self.intercept_policy != "leading_exact_one_unpenalized":
            raise ValueError("Unsupported direct standardization/intercept policy")
        if self.census_policy != DIRECT_CENSUS_POLICY:
            raise ValueError("Unsupported direct known-census fitting policy")
        LearnedHelper._validate_common(self)
        if self.feature_names[0] != "intercept":
            raise ValueError("Direct features must start with intercept")
        centers, scales = _real_array(self.centers, "centers"), _real_array(self.scales, "scales")
        if centers.shape != self.coefficients.shape or scales.shape != self.coefficients.shape:
            raise ValueError("Standardizer dimensions must match exact feature schema")
        if not np.isfinite(centers).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Finite centers and strictly positive scales required")
        if centers[0] != 0 or scales[0] != 1:
            raise ValueError("Intercept center/scale must stay 0/1")
        object.__setattr__(self, "centers", _freeze(centers))
        object.__setattr__(self, "scales", _freeze(scales))

    @property
    def training_design(self):
        return "direct_conditional"

    @property
    def fitting_roi_ids(self):
        return tuple(r.roi_id for r in self.fitting_records)

    @property
    def fitting_sources(self):
        return tuple(sorted({r.source_group for r in self.fitting_records}))

    @property
    def geometry_fingerprints(self):
        return tuple(r.geometry_fingerprint for r in self.fitting_records)

    def _metadata(self):
        return {
            "schema": _DIRECT_SCHEMA, "feature_names": list(self.feature_names),
            "feature_identity": self.feature_identity,
            "input_ancestry": [asdict(a) for a in self.input_ancestry],
            "fitting_records": [asdict(r) for r in self.fitting_records],
            "allowed_fit_sources": list(self.allowed_fit_sources), "held_sources": list(self.held_sources),
            "cost": asdict(self.cost), "penalty": self.penalty, "rcond": self.rcond,
            "scaling_policy": self.scaling_policy, "intercept_policy": self.intercept_policy,
            "status": self.status, "census_policy": self.census_policy,
            "solve_relative_tolerance": self.solve_relative_tolerance,
            "coefficient_fingerprint": _array_hash(self.coefficients),
            "centers_fingerprint": _array_hash(self.centers), "scales_fingerprint": _array_hash(self.scales),
        }

    @property
    def identity(self):
        return hashlib.sha256(_canonical(self._metadata())).hexdigest()

    def predict_features(self, Z, *, feature_names, feature_identity):
        if _texts(feature_names, "feature_names") != self.feature_names or feature_identity != self.feature_identity:
            raise ValueError("Direct prediction requires exact fitted feature schema and identity")
        Z = _real_array(Z, "Z")
        if Z.ndim != 2 or len(Z) == 0 or Z.shape[1] != len(self.feature_names):
            raise ValueError("Direct feature prediction requires nonempty states x exact features")
        if not np.isfinite(Z).all() or not np.all(Z[:, 0] == 1):
            raise ValueError("Finite direct features with exact leading intercept required")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                prediction = ((Z - self.centers) / self.scales) @ self.coefficients
        except FloatingPointError as exc:
            raise ValueError("Direct prediction exceeds the finite supported numeric scale") from exc
        if not np.isfinite(prediction).all():
            raise ValueError("Finite direct predictions required")
        return _freeze(prediction)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        arrays = directory / "direct_arrays.npz"
        np.savez(arrays, coefficients=self.coefficients, centers=self.centers, scales=self.scales)
        metadata = self._metadata()
        metadata.update(identity=self.identity, arrays_file="direct_arrays.npz",
                        arrays_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest())
        manifest = directory / "model.json"
        manifest.write_bytes(_canonical(metadata) + b"\n")
        loaded = load_direct_conditional_ridge(directory)
        if loaded.identity != self.identity:
            raise RuntimeError("Saved direct model reload did not preserve identity")
        return manifest


def _direct_system(rois, roi_weights):
    Z = np.vstack([r.Z for r in rois])
    target = np.concatenate([np.full(r.design.n_designs, r.target_T) for r in rois])
    weights = np.concatenate([weight * r.state_probabilities for r, weight in zip(rois, roi_weights)])
    census_mask = np.concatenate([_census_state_mask(r.design) for r in rois])
    fit_weights = weights * (~census_mask)  # Keep original mass; do not renormalize.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            centers = weights @ Z
            constant = np.all(Z == Z[0], axis=0)
            # Fix exact constants before variance arithmetic, avoiding a
            # spurious residual from last-bit summation of the design masses.
            centers[constant] = Z[0, constant]
            centers[0] = 0.0
            centered = Z - centers
            variance = weights @ (centered * centered)
            scales = np.sqrt(variance)
            scales[constant] = 1.0
            scales[0] = 1.0
            if np.any(scales <= 0):
                raise ValueError("Nonconstant direct features require positive finite weighted variance")
            standardized = (Z - centers) / scales
            A = np.sqrt(fit_weights)[:, None] * standardized
            weighted_target = np.sqrt(fit_weights) * target
    except FloatingPointError as exc:
        raise ValueError("Direct standardization exceeds the finite supported numeric scale") from exc
    return A, weighted_target, centers, scales


def fit_direct_conditional_ridge(rois, *, allowed_fit_sources, held_sources, evidence_kind):
    """One fit-only weighted standardizer plus one fixed-lambda ridge solve.

    The leading intercept is unpenalized. All other standardized coefficients
    have lambda=1, including constant columns. No target-domain rescaling,
    model selection, or nonnegative projection is performed. Census-state loss
    is zero with original weights retained. The scaler uses ALL original rows.
    If every state is a census, the zero data system leaves the unpenalized
    intercept unidentified; the minimum-norm solve fixes it to zero, records
    augmented rank P-1 and relies on the exact-known-T deployment wrapper.
    """
    started = time.perf_counter()
    if evidence_kind not in ("constructed", "scientific"):
        raise ValueError("evidence_kind must be constructed or scientific")
    rois, allowed, held, weights, ancestry = _validated_training(
        rois, allowed_fit_sources, held_sources, None, DirectTrainingROI)
    A, target, centers, scales = _direct_system(rois, weights)
    n_features = A.shape[1]
    regularizer = np.eye(n_features)
    regularizer[0, 0] = 0.0
    augmented = np.vstack((A, regularizer))
    augmented_target = np.r_[target, np.zeros(n_features)]
    solve_started = time.perf_counter()
    coefficients, _, rank, _ = np.linalg.lstsq(augmented, augmented_target, rcond=RCOND)
    solve_seconds = time.perf_counter() - solve_started
    all_census = all(np.all(_census_state_mask(r.design)) for r in rois)
    expected_rank = n_features - int(all_census)
    if rank != expected_rank or not np.isfinite(coefficients).all():
        raise ValueError("Direct augmented solve did not identify every coefficient")
    error = A @ coefficients - target
    half_gradient = A.T @ error + regularizer @ coefficients
    relative_residual = float(np.linalg.norm(half_gradient, ord=np.inf) /
        (1.0 + float(np.linalg.norm(A.T @ target, ord=np.inf))))
    if not np.isfinite(relative_residual) or relative_residual > NORMAL_RESIDUAL_TOL:
        raise ValueError("Direct closed solve exceeds the fixed normal-equation residual tolerance")
    records = tuple(FittingRecord(
        roi_id=r.roi_id, source_group=r.source_group, geometry_fingerprint=r.design.fingerprint,
        X_fingerprint=_array_hash(r.Z), truth_fingerprint=_array_hash(np.array([r.target_T])),
        n_edges=r.design.n_edges, n_designs=r.design.n_designs, risk_weight=w,
        n_census_states=int(np.count_nonzero(_census_state_mask(r.design))),
    ) for r, w in zip(rois, weights))
    scientific = int(evidence_kind == "scientific")
    cost = FitCost(
        evidence_kind=evidence_kind, fitting_objects=1, closed_solves=1,
        scientific_fitting_objects=scientific, scientific_closed_solves=scientific,
        optimizer_updates=0, n_sources=len({r.source_group for r in rois}), n_rois=len(rois),
        n_features=n_features, n_design_rows=len(A), augmented_rows=len(augmented),
        augmented_rank=int(rank), solve_seconds=solve_seconds, fit_seconds=time.perf_counter() - started,
        objective=float(error @ error + np.sum(coefficients[1:] ** 2)),
        gradient_inf_norm=float(np.max(np.abs(2 * half_gradient))),
        relative_normal_residual=relative_residual,
        fitting_components=2, learned_transform_components=1,
    )
    return DirectConditionalRidge(
        coefficients=coefficients, centers=centers, scales=scales,
        feature_names=rois[0].feature_names, feature_identity=rois[0].feature_identity,
        input_ancestry=ancestry, fitting_records=records,
        allowed_fit_sources=allowed, held_sources=held, cost=cost,
    )


def load_direct_conditional_ridge(directory):
    directory = Path(directory)
    manifest = directory if directory.is_file() else directory / "model.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    expected = {
        "schema", "feature_names", "feature_identity", "input_ancestry", "fitting_records",
        "allowed_fit_sources", "held_sources", "cost", "penalty", "rcond", "scaling_policy",
        "intercept_policy", "status", "coefficient_fingerprint", "centers_fingerprint",
        "scales_fingerprint", "census_policy", "solve_relative_tolerance", "identity", "arrays_file", "arrays_sha256",
    }
    if not isinstance(metadata, dict) or set(metadata) != expected or metadata["schema"] != _DIRECT_SCHEMA:
        raise ValueError("Unsupported or incomplete direct model manifest")
    if metadata["arrays_file"] != "direct_arrays.npz":
        raise ValueError("Direct model arrays must be fixed local direct_arrays.npz")
    arrays = manifest.parent / "direct_arrays.npz"
    if hashlib.sha256(arrays.read_bytes()).hexdigest() != metadata["arrays_sha256"]:
        raise ValueError("Direct model NPZ byte checksum mismatch")
    with np.load(arrays, allow_pickle=False) as archive:
        if set(archive.files) != {"coefficients", "centers", "scales"}:
            raise ValueError("Unexpected arrays in direct model")
        values = {key: np.array(archive[key], copy=True) for key in archive.files}
    for key, value in values.items():
        fingerprint = "coefficient_fingerprint" if key == "coefficients" else f"{key}_fingerprint"
        if value.dtype != np.dtype("float64") or _array_hash(value) != metadata[fingerprint]:
            raise ValueError("Direct model numeric dtype/content fingerprint mismatch")
    try:
        model = DirectConditionalRidge(
            **values, feature_names=metadata["feature_names"], feature_identity=metadata["feature_identity"],
            input_ancestry=tuple(InputAncestry(**a) for a in metadata["input_ancestry"]),
            fitting_records=tuple(FittingRecord(**r) for r in metadata["fitting_records"]),
            allowed_fit_sources=metadata["allowed_fit_sources"], held_sources=metadata["held_sources"],
            cost=FitCost(**metadata["cost"]), penalty=metadata["penalty"], rcond=metadata["rcond"],
            scaling_policy=metadata["scaling_policy"], intercept_policy=metadata["intercept_policy"],
            status=metadata["status"],
            census_policy=metadata["census_policy"],
            solve_relative_tolerance=metadata["solve_relative_tolerance"],
        )
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid typed direct model metadata") from exc
    if model.identity != metadata["identity"]:
        raise ValueError("Direct model metadata/identity checksum mismatch")
    return model
