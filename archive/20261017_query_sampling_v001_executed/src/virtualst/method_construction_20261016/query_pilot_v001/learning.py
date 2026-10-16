"""Fit-only H standardization/PCA and a common full-feature positive mean head.

Source-only pilot construction; this module opens no data files. B1/C1/D1 are
declared fitting cases, not independently verified patients. PCA8 supplies query
features only. The two-output mean head uses ALL standardized input channels plus
an intercept and a declared L2 penalty, with unit exposure and no library offset.
Program labels must already be complete native six-gene count sums from the
separate contract. Missing rows are rejected, never silently filtered here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ..mean_bridge import MeanBridge, PositiveImageCoefficientHead, ReferenceMeanDictionary
from ..training import ArmijoOptions


FIT_CASES = ("B1", "C1", "D1")
_PROGRAMS = {"A2": ("CXCL9", "CXCL10"), "B4": ("CD3D", "CD3E", "CD8A", "CD8B")}


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _readonly(value):
    value = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)


def _array(value, name, ndim):
    value = np.array(value, dtype=np.float64, copy=True)
    if value.ndim != ndim or min(value.shape, default=0) <= 0 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a nonempty finite {ndim}-dimensional array")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _strings(values, name, *, unique=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    result = tuple(_text(value, name) for value in values)
    if not result or (unique and len(set(result)) != len(result)):
        raise ValueError(f"{name} must be nonempty and unique where declared")
    return result


def _ancestry(value, name):
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a nonempty string mapping")
    return MappingProxyType({_text(key, name): _text(item, name) for key, item in value.items()})


def _hash(value):
    return sha256(json.dumps(_plain(value), sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode("utf-8")).hexdigest()


def _array_hash(value):
    value = np.ascontiguousarray(value)
    header = json.dumps({"shape": list(value.shape), "dtype": value.dtype.str}, sort_keys=True)
    return sha256(header.encode("utf-8") + value.tobytes()).hexdigest()


def source_balanced_weights(fit_case_ids):
    """Each declared B1/C1/D1 case has weight 1/3; its rows have equal weights."""
    cases = _strings(fit_case_ids, "fitting case IDs")
    if set(cases) != set(FIT_CASES):
        raise ValueError("fitting cases must contain exactly B1, C1, D1; evaluation cases forbidden")
    counts = {case: cases.count(case) for case in FIT_CASES}
    return _readonly(np.array([1. / (3 * counts[case]) for case in cases]))


def _fit_rows(row_ids, case_ids, row_weights, n):
    ids = _strings(row_ids, "fitting row IDs", unique=True)
    cases = _strings(case_ids, "fitting case IDs")
    weights = _array(row_weights, "row weights", 1)
    if len(ids) != n or len(cases) != n or weights.shape != (n,):
        raise ValueError("fitting IDs/cases/weights must match H rows")
    expected = source_balanced_weights(cases)
    if not np.allclose(weights, expected, rtol=0., atol=1e-12):
        raise ValueError("row weights must be case-balanced and uniform within B1/C1/D1")
    return ids, cases, weights


@dataclass(frozen=True, eq=False)
class WeightedPCAProjection:
    magnitudes: np.ndarray
    center_scaled: np.ndarray
    scale_scaled: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    fit_weights: np.ndarray
    fit_row_ids: Sequence[str]
    fit_case_ids: Sequence[str]
    fit_row_feature_hashes: Sequence[str]
    feature_producer_identity: str
    fit_boundary: str
    ancestry: Mapping[str, str]
    n_components: int
    rank_rtol: float
    numerical_rank: int
    fit_input_hash: str
    fit_costs: Mapping
    identity: str = field(init=False)

    def __post_init__(self):
        arrays = {name: _array(getattr(self, name), name, 2 if name == "components" else 1)
                  for name in ("magnitudes", "center_scaled", "scale_scaled", "components",
                               "singular_values", "fit_weights")}
        d = len(arrays["magnitudes"])
        if arrays["center_scaled"].shape != (d,) or arrays["scale_scaled"].shape != (d,):
            raise ValueError("standardizer parameter shapes must match input channels")
        if np.any(arrays["magnitudes"] <= 0) or np.any(arrays["scale_scaled"] <= 0):
            raise ValueError("standardizer numeric scales must be positive")
        if isinstance(self.n_components, (bool, np.bool_)) or not isinstance(self.n_components, (int, np.integer)) or self.n_components < 1:
            raise ValueError("n_components must be an explicit positive integer")
        k = int(self.n_components)
        if arrays["components"].shape != (k, d) or arrays["singular_values"].shape != (k,):
            raise ValueError("PCA component/singular-value shapes do not match declared n_components")
        ids, cases, weights = _fit_rows(self.fit_row_ids, self.fit_case_ids, arrays["fit_weights"], len(arrays["fit_weights"]))
        hashes = _strings(self.fit_row_feature_hashes, "fit H row hashes")
        if len(hashes) != len(ids):
            raise ValueError("fit H row hashes must match fitting IDs")
        tolerance = float(self.rank_rtol)
        if not np.isfinite(tolerance) or not 0 < tolerance < 1 or self.numerical_rank < k:
            raise ValueError("invalid declared PCA rank contract")
        for name, value in arrays.items():
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "fit_weights", _readonly(weights))
        object.__setattr__(self, "fit_row_ids", ids)
        object.__setattr__(self, "fit_case_ids", cases)
        object.__setattr__(self, "fit_row_feature_hashes", hashes)
        object.__setattr__(self, "feature_producer_identity", _text(self.feature_producer_identity, "feature producer identity"))
        object.__setattr__(self, "fit_boundary", _text(self.fit_boundary, "fit boundary"))
        object.__setattr__(self, "ancestry", _ancestry(self.ancestry, "projection ancestry"))
        object.__setattr__(self, "fit_input_hash", _text(self.fit_input_hash, "fit H identity"))
        object.__setattr__(self, "n_components", k)
        object.__setattr__(self, "rank_rtol", tolerance)
        object.__setattr__(self, "fit_costs", _freeze(_plain(self.fit_costs)))
        if not np.isfinite(self.center).all() or not np.isfinite(self.scale).all():
            raise FloatingPointError("standardizer actual parameters exceed finite range")
        object.__setattr__(self, "identity", _hash({"projection": self._metadata(include_costs=False),
            "arrays": {key: _array_hash(value) for key, value in self._arrays().items()}}))

    @property
    def center(self):
        return self.magnitudes * self.center_scaled

    @property
    def scale(self):
        return self.magnitudes * self.scale_scaled

    @classmethod
    def fit(cls, H, row_weights, *, fit_row_ids, fit_case_ids,
            feature_producer_identity, fit_boundary, ancestry, n_components=8, rank_rtol=1e-12):
        h = _array(H, "H", 2)
        ids, cases, weights = _fit_rows(fit_row_ids, fit_case_ids, row_weights, len(h))
        if isinstance(n_components, (bool, np.bool_)) or not isinstance(n_components, (int, np.integer)) or not 1 <= n_components <= min(h.shape[1], len(h) - 1):
            raise ValueError("declared n_components exceeds input dimensions/centered row capacity; no automatic shrink")
        tolerance = float(rank_rtol)
        if not np.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("rank_rtol must be finite in (0,1)")
        started = perf_counter()
        magnitudes = np.max(np.abs(h), axis=0)
        magnitudes[magnitudes == 0] = 1.
        scaled = h / magnitudes
        center = weights @ scaled
        deviation = scaled - center
        scale = np.sqrt(weights @ deviation ** 2)
        constant = np.all(h == h[0], axis=0)
        # Declared constant-channel policy: unit original-channel scale, no drop.
        scale[constant] = 1. / magnitudes[constant]
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise FloatingPointError("nonconstant feature variance is not numerically representable")
        standardized = (scaled - center) / scale
        # Exact constant columns do not acquire variation from weight-sum rounding.
        standardized[:, constant] = 0.
        center[constant] = scaled[0, constant]
        standardizer_seconds = perf_counter() - started
        started = perf_counter()
        _, singular, vt = np.linalg.svd(np.sqrt(weights)[:, None] * standardized, full_matrices=False)
        rank = 0 if singular[0] == 0 else int(np.sum(singular > tolerance * singular[0]))
        if rank < n_components:
            raise ValueError("weighted standardized H rank is below declared n_components; no automatic shrink")
        components = vt[:n_components].copy()
        for row in components:
            pivot = int(np.argmax(np.abs(row)))
            if row[pivot] < 0:
                row *= -1
        pca_seconds = perf_counter() - started
        costs = {"standardizer": {"objects": 1, "seconds": standardizer_seconds},
                 "pca": {"objects": 1, "seconds": pca_seconds}}
        return cls(magnitudes, center, scale, components, singular[:n_components], weights,
            ids, cases, tuple(_array_hash(row) for row in h), feature_producer_identity,
            fit_boundary, ancestry, int(n_components), tolerance, rank, _array_hash(h), costs)

    def standardize(self, H, *, feature_producer_identity):
        if feature_producer_identity != self.feature_producer_identity:
            raise ValueError("H feature producer identity differs from the fitted transform")
        h = _array(H, "H", 2)
        if h.shape[1] != len(self.magnitudes):
            raise ValueError("H channels differ from the fitted producer shape")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = (h / self.magnitudes - self.center_scaled) / self.scale_scaled
        if not np.isfinite(value).all():
            raise FloatingPointError("standardized H exceeds finite numerical range")
        return value

    def transform(self, H, *, feature_producer_identity):
        value = self.standardize(H, feature_producer_identity=feature_producer_identity) @ self.components.T
        if not np.isfinite(value).all():
            raise FloatingPointError("projected H exceeds finite numerical range")
        return value

    def _arrays(self):
        return {f"projection_{name}": getattr(self, name) for name in
                ("magnitudes", "center_scaled", "scale_scaled", "components", "singular_values", "fit_weights")}

    def _metadata(self, *, include_costs=True):
        result = {name: _plain(getattr(self, name)) for name in ("fit_row_ids", "fit_case_ids",
            "fit_row_feature_hashes", "feature_producer_identity", "fit_boundary", "ancestry",
            "n_components", "rank_rtol", "numerical_rank", "fit_input_hash")}
        result["standardization"] = "case-balanced population SD; exact constant channels unit scale"
        result["pca"] = "SVD sqrt(weight)*standardized H; largest-absolute-loading-positive sign"
        if include_costs:
            result["fit_costs"] = _plain(self.fit_costs)
        return result

    def save(self, stem, *, overwrite=False):
        _save(stem, {"kind": "projection", "projection": self._metadata(), "identity": self.identity},
              self._arrays(), overwrite)

    @classmethod
    def load(cls, stem):
        metadata, arrays = _load(stem)
        if metadata.get("kind") != "projection":
            raise ValueError("artifact is not a projection")
        result = _restore_projection(metadata["projection"], arrays)
        if result.identity != metadata["identity"]:
            raise ValueError("projection parameter identity integrity failure")
        return result


def _program_definitions(value):
    if not isinstance(value, Mapping) or tuple(value) != ("A2", "B4"):
        raise ValueError("program definitions must be ordered A2 then B4")
    result = {key: tuple(genes) for key, genes in value.items()}
    if result != _PROGRAMS:
        raise ValueError("program definitions differ from the fixed unit-sum native six-gene contract")
    return MappingProxyType(result)


def _gradient_norm(gradient):
    scale = float(np.max(np.abs(gradient)))
    with np.errstate(over="ignore", invalid="ignore"):
        norm = 0. if scale == 0 else float(scale * np.sqrt(np.sum((gradient / scale) ** 2)))
    if not np.isfinite(norm):
        raise FloatingPointError("mean-head gradient norm exceeds finite range")
    return norm


def _penalized_loss(bridge, features, counts, weights, l2_lambda):
    result = bridge.anchor_loss_and_gradient(features, counts, np.ones(counts.shape, dtype=bool), weights)
    with np.errstate(over="ignore", invalid="ignore"):
        penalty = .5 * l2_lambda * np.sum(bridge.head.W[:, 1:] ** 2)
        gradient = result.gradient.copy()
        gradient[:, 1:] += l2_lambda * bridge.head.W[:, 1:]
        loss = result.loss + penalty
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise FloatingPointError("penalized mean objective exceeds finite range")
    return float(loss), gradient


def _fit_penalized(initial, features, counts, weights, options, l2_lambda):
    """Local full-batch objective wrapper; frozen old solver/source is untouched."""
    current = initial
    loss, gradient = _penalized_loss(current, features, counts, weights, l2_lambda)
    trace, accepted, halvings, trials = [], 0, 0, 0
    while True:
        norm = _gradient_norm(gradient)
        trace.append({"accepted_step": accepted, "loss": loss, "gradient_norm": norm,
                      "relative_gradient_norm": norm / (1. + abs(loss))})
        if norm / (1. + abs(loss)) <= options.relative_gradient_tolerance:
            return current.head, "converged", accepted, halvings, trials, trace
        if accepted >= options.max_accepted_steps:
            return current.head, "max_steps", accepted, halvings, trials, trace
        found = False
        for h in range(options.max_halvings + 1):
            alpha = options.initial_step_size * .5 ** h
            trials += 1
            with np.errstate(over="ignore", invalid="ignore"):
                trial_w = current.head.W - alpha * gradient
                logits = features @ trial_w.T
            if (alpha > 0 and np.isfinite(trial_w).all() and np.isfinite(logits).all()
                    and np.max(np.abs(logits)) <= current.head.max_abs_logit
                    and not np.array_equal(trial_w, current.head.W)):
                trial = MeanBridge(current.dictionary,
                    PositiveImageCoefficientHead(trial_w, current.head.max_abs_logit),
                    current.anchor_ids, current.fitting_boundary)
                try:
                    trial_loss, trial_gradient = _penalized_loss(trial, features, counts, weights, l2_lambda)
                    _gradient_norm(trial_gradient)
                except FloatingPointError:
                    pass
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        bound = loss - (options.armijo_c * alpha * np.float64(norm)) * norm
                    if trial_loss < loss and trial_loss <= bound:
                        trace[-1].update(next_step_size=alpha, next_step_halvings=h)
                        current, loss, gradient = trial, trial_loss, trial_gradient
                        accepted += 1
                        found = True
                        break
            if h < options.max_halvings:
                halvings += 1
        if not found:
            return current.head, "line_search_exhausted", accepted, halvings, trials, trace


@dataclass(frozen=True, eq=False)
class ProgramMeanCheckpoint:
    projection: WeightedPCAProjection
    head: PositiveImageCoefficientHead
    initial_W: np.ndarray
    initial_program_means: np.ndarray
    fit_weights: np.ndarray
    fit_row_ids: Sequence[str]
    fit_case_ids: Sequence[str]
    program_definitions: Mapping
    training_ancestry: Mapping[str, str]
    fit_boundary: str
    training_counts_hash: str
    fit_metadata: Mapping
    training_trace: Sequence
    identity: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.projection, WeightedPCAProjection) or not isinstance(self.head, PositiveImageCoefficientHead):
            raise TypeError("checkpoint requires actual fitted transform and positive head objects")
        if self.head.W.shape != (2, len(self.projection.magnitudes) + 1):
            raise ValueError("mean head must retain all standardized H channels plus intercept")
        ids, cases, weights = _fit_rows(self.fit_row_ids, self.fit_case_ids, self.fit_weights, len(self.fit_row_ids))
        for name in ("initial_W", "initial_program_means"):
            array = _array(getattr(self, name), name, 2 if name == "initial_W" else 1)
            if array.shape != (self.head.W.shape if name == "initial_W" else (2,)):
                raise ValueError("initial mean-head parameter shape mismatch")
            object.__setattr__(self, name, _readonly(array))
        object.__setattr__(self, "fit_row_ids", ids)
        object.__setattr__(self, "fit_case_ids", cases)
        object.__setattr__(self, "fit_weights", _readonly(weights))
        object.__setattr__(self, "program_definitions", _program_definitions(self.program_definitions))
        object.__setattr__(self, "training_ancestry", _ancestry(self.training_ancestry, "training ancestry"))
        object.__setattr__(self, "fit_boundary", _text(self.fit_boundary, "mean fit boundary"))
        object.__setattr__(self, "training_counts_hash", _text(self.training_counts_hash, "training counts hash"))
        object.__setattr__(self, "fit_metadata", _freeze(_plain(self.fit_metadata)))
        object.__setattr__(self, "training_trace", _freeze(_plain(self.training_trace)))
        identity_metadata = self._metadata()
        identity_metadata.pop("training_trace")
        identity_metadata["fit_metadata"].pop("seconds")
        identity_metadata["fit_metadata"].pop("projection_fit_costs")
        object.__setattr__(self, "identity", _hash({"head": identity_metadata,
            "projection_identity": self.projection.identity,
            "arrays": {key: _array_hash(value) for key, value in self._head_arrays().items()}}))

    def predict_means(self, H, *, feature_producer_identity):
        full = self.projection.standardize(H, feature_producer_identity=feature_producer_identity)
        return self.head.coefficients(np.column_stack((np.ones(len(full)), full)))

    def _head_arrays(self):
        return {"head_W": self.head.W, "head_initial_W": self.initial_W,
                "initial_program_means": self.initial_program_means, "head_fit_weights": self.fit_weights}

    def _metadata(self):
        result = {name: _plain(getattr(self, name)) for name in ("fit_row_ids", "fit_case_ids",
            "program_definitions", "training_ancestry", "fit_boundary", "training_counts_hash",
            "fit_metadata", "training_trace")}
        result["max_abs_logit"] = self.head.max_abs_logit
        return result

    def save(self, stem, *, overwrite=False):
        _save(stem, {"kind": "program_mean", "projection": self.projection._metadata(),
            "head": self._metadata(), "projection_identity": self.projection.identity,
            "identity": self.identity}, {**self.projection._arrays(), **self._head_arrays()}, overwrite)

    @classmethod
    def load(cls, stem):
        metadata, arrays = _load(stem)
        if metadata.get("kind") != "program_mean":
            raise ValueError("artifact is not a program-mean checkpoint")
        projection = _restore_projection(metadata["projection"], arrays)
        head_metadata = dict(metadata["head"])
        bound = head_metadata.pop("max_abs_logit")
        result = cls(projection, PositiveImageCoefficientHead(arrays["head_W"], bound),
            arrays["head_initial_W"], arrays["initial_program_means"], arrays["head_fit_weights"],
            **head_metadata)
        if result.identity != metadata["identity"] or projection.identity != metadata["projection_identity"]:
            raise ValueError("actual checkpoint/transform parameter identity integrity failure")
        return result


def fit_program_means(projection, H, program_counts, complete_native_rows, row_weights, *,
        fit_row_ids, fit_case_ids, feature_producer_identity, program_definitions,
        training_ancestry, fit_boundary, options=None, initialization_floor=1e-6,
        max_abs_logit=60., l2_lambda=1.):
    """One fresh full-D mean fit using strict complete six-gene program sums.

    The separate count contract owns verifying those sums against the six gene
    rows. This API receives ONLY the two program sums and an all-complete mask,
    never a full gene matrix, evaluation labels or target library totals.
    """
    started = perf_counter()
    if not isinstance(projection, WeightedPCAProjection):
        raise TypeError("projection must be an actual fitted WeightedPCAProjection")
    h = _array(H, "fitting H", 2)
    ids, cases, weights = _fit_rows(fit_row_ids, fit_case_ids, row_weights, len(h))
    lookup = {row_id: (case, digest) for row_id, case, digest in zip(
        projection.fit_row_ids, projection.fit_case_ids, projection.fit_row_feature_hashes)}
    for row_id, case, row in zip(ids, cases, h):
        if row_id not in lookup:
            raise ValueError("mean fitting rows must be a subset of projection fitting IDs")
        expected_case, digest = lookup[row_id]
        if case != expected_case:
            raise ValueError("mean fitting case differs from the projection row case")
        if _array_hash(row) != digest:
            raise ValueError("mean fitting feature row identity differs from the projection fitting H")
    complete = np.asarray(complete_native_rows)
    if complete.shape != (len(h),) or complete.dtype != np.dtype(bool) or not complete.all():
        raise ValueError("mean fitting requires every supplied row complete for all six native genes")
    counts = _array(program_counts, "two program count columns", 2)
    if counts.shape != (len(h), 2):
        raise ValueError("mean fitting accepts exactly two program count columns, not full gene labels")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)) or np.any(counts > 2 ** 53 - 1):
        raise ValueError("program sums must be exact nonnegative representable integer counts")
    programs = _program_definitions(program_definitions)
    ancestry = _ancestry(training_ancestry, "training ancestry")
    boundary = _text(fit_boundary, "mean fitting boundary")
    floor, penalty = float(initialization_floor), float(l2_lambda)
    if not np.isfinite(floor) or floor <= 0 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("initialization floor must be positive and L2 lambda nonnegative, both finite")
    if options is None:
        options = ArmijoOptions()
    if not isinstance(options, ArmijoOptions):
        raise TypeError("options must be ArmijoOptions")
    full = projection.standardize(h, feature_producer_identity=feature_producer_identity)
    features = np.column_stack((np.ones(len(h)), full))
    initial_means = np.maximum(weights @ counts, floor)
    initial_w = np.zeros((2, features.shape[1]))
    initial_w[:, 0] = initial_means + np.log(-np.expm1(-initial_means))
    # Fixed program coordinate map. No RNA reference, dictionary learning or
    # off-panel transport is performed despite reuse of the legacy class name.
    dictionary = ReferenceMeanDictionary(np.eye(2), tuple(programs),
        ("fixed_program_identity_no_unpaired_RNA_reference",),
        {"role": "fixed 2x2 identity program readout; not a learned RNA reference"})
    initial = MeanBridge(dictionary, PositiveImageCoefficientHead(initial_w, max_abs_logit), tuple(programs), boundary)
    head, status, accepted, halvings, trials, trace = _fit_penalized(
        initial, features, counts, weights, options, penalty)
    metadata = {"objects": 1, "seconds": perf_counter() - started, "status": status,
        "accepted_steps": accepted, "halvings": halvings, "trial_evaluations": trials,
        "initialization_origin": "fitting_program_counts_only", "initialization_floor": floor,
        "l2_lambda": penalty, "penalty_intercept_index": 0,
        "exposure": "unit; no observed library total", "feature_input": "all standardized H channels",
        "fixed_readout": "2x2 identity; no unpaired RNA reference", "options": asdict(options),
        "initial_loss": trace[0]["loss"], "final_loss": trace[-1]["loss"],
        "final_gradient_norm": trace[-1]["gradient_norm"],
        "projection_fit_costs": _plain(projection.fit_costs)}
    return ProgramMeanCheckpoint(projection, head, initial_w, initial_means, weights,
        ids, cases, programs, ancestry, boundary, _array_hash(counts), metadata, trace)


def _restore_projection(metadata, arrays):
    info = dict(metadata)
    info.pop("standardization", None)
    info.pop("pca", None)
    values = {name: arrays[f"projection_{name}"] for name in ("magnitudes", "center_scaled",
        "scale_scaled", "components", "singular_values", "fit_weights")}
    return WeightedPCAProjection(**values, **info)


def _save(stem, metadata, arrays, overwrite):
    stem = Path(stem)
    array_path, metadata_path = Path(str(stem) + ".npz"), Path(str(stem) + ".json")
    if not overwrite and (array_path.exists() or metadata_path.exists()):
        raise FileExistsError("learning artifact target already exists")
    payload = {"schema": "virtualst.query_pilot_v001.learning.v1", **metadata,
               "array_sha256": {key: _array_hash(value) for key, value in arrays.items()}}
    payload["metadata_sha256"] = _hash(payload)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(array_path, **arrays)
    metadata_path.write_text(json.dumps(payload, sort_keys=True, indent=2,
        allow_nan=False) + "\n", encoding="utf-8")


def _load(stem):
    stem = Path(stem)
    metadata = json.loads(Path(str(stem) + ".json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("learning metadata integrity failure")
    digest = metadata.pop("metadata_sha256", None)
    if digest != _hash(metadata):
        raise ValueError("learning metadata integrity failure")
    if metadata.get("schema") != "virtualst.query_pilot_v001.learning.v1":
        raise ValueError("unsupported learning artifact schema")
    with np.load(Path(str(stem) + ".npz"), allow_pickle=False, max_header_size=16384) as saved:
        if set(saved.files) != set(metadata["array_sha256"]):
            raise ValueError("learning array integrity failure")
        arrays = {key: saved[key] for key in saved.files}
    if any(array.dtype != np.dtype(np.float64) or _array_hash(array) != metadata["array_sha256"][key]
           for key, array in arrays.items()):
        raise ValueError("learning array integrity failure")
    return metadata, arrays
