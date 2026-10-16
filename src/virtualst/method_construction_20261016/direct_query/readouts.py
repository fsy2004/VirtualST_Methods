"""Analytic first/second moments of two common-base nonnegative laws.

Known mathematical constructions only: no learner, labels, sampler or encoder.
One instance describes one H-conditional law over flattened gene/support bases.
Every program/region is a linear map of that SAME base law. Query adjacency is
never assumed to be a PSD covariance kernel. Exact atom zeros and zero means are
legal; zero atom-normalization denominators are not. No probability floor, PSD
ridge, eigenvalue clipping or target-library normalization is inserted silently.

Dense covariance/kernel PSD checks and matrix readouts are deliberately limited
to declared tiny dimensions. Gaussian kernels and sparse pair readouts avoid a
full base-by-base allocation. Numerical PSD/symmetry tolerance is explicit and
persisted; acceptance within tolerance is a numerical check, not an exact proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np


def _array(value, name, ndim):
    result = np.array(value, dtype=np.float64, copy=True, order="C")
    if result.ndim != ndim or min(result.shape, default=0) <= 0:
        raise ValueError(f"{name} must have nonempty {ndim}-dimensional shape")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _readonly(value):
    value = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)


def _finite(value, name):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"{name} exceeds finite numerical domain")
    return value


def _limit(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= 512:
        raise ValueError("dense_limit must be an explicit integer in [1,512]")
    return int(value)


def _ancestry(value, name):
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a nonempty string mapping")
    result = dict(value)
    if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
           for k, v in result.items()):
        raise ValueError(f"{name} accepts descriptive strings, not label arrays")
    return MappingProxyType(result)


def _base_ids(value, n):
    if value is None:
        return tuple(f"base:{i}" for i in range(n))
    if isinstance(value, (str, bytes)):
        raise ValueError("base_ids must be an ordered sequence")
    result = []
    for item in value:
        if isinstance(item, str) and item:
            result.append(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2 and all(isinstance(s, str) and s for s in item):
            result.append(tuple(item))
        else:
            raise ValueError("base_ids require strings or (support_id,gene_id) string pairs")
    if len(result) != n or len(set(result)) != n:
        raise ValueError("base_ids must be unique and match base mean shape")
    return tuple(result)


def _initialize_base(instance):
    means = _array(instance.base_means, "base means", 1)
    if np.any(means < 0):
        raise ValueError("base means must be nonnegative")
    object.__setattr__(instance, "base_means", _readonly(means))
    object.__setattr__(instance, "base_ids", _base_ids(instance.base_ids, len(means)))
    object.__setattr__(instance, "input_ancestry", _ancestry(instance.input_ancestry, "input ancestry"))
    object.__setattr__(instance, "query_ancestry", _ancestry(instance.query_ancestry, "query ancestry"))
    object.__setattr__(instance, "dense_limit", _limit(instance.dense_limit))


def _weights(value, n):
    weights = _array(value, "linear weights", 1)
    if weights.shape != (n,):
        raise ValueError("linear weight shape must match base means")
    return weights


def _pairs(left, right, n):
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 1 or right.shape != left.shape:
        raise ValueError("pair indices must be matching one-dimensional arrays")
    if left.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    for value in (left, right):
        if value.dtype.kind not in "iu" or np.any(value < 0) or np.any(value >= n):
            raise ValueError("pair indices must be integers within base support")
    return left.astype(np.intp), right.astype(np.intp)


def _weighted_pairs(a, b, chunk_size=4096):
    # Streaming contraction does not materialize a full base-by-base matrix.
    left, right = np.flatnonzero(a), np.flatnonzero(b)
    for i in left:
        for start in range(0, len(right), chunk_size):
            j = right[start:start + chunk_size]
            yield np.full(len(j), i, dtype=np.intp), j, a[i] * b[j]


def _psd(value, n, limit, tolerance, name):
    if n > limit:
        raise ValueError(f"dense {name} PSD validation exceeds declared tiny dense_limit")
    matrix = _array(value, name, 2)
    if matrix.shape != (n, n):
        raise ValueError(f"{name} shape must match base coordinates")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0:
        return _readonly(matrix)
    scaled = matrix / scale
    if np.max(np.abs(scaled - scaled.T)) > tolerance:
        raise ValueError(f"{name} must be symmetric PSD")
    # Explicit numerical symmetry canonicalization; no eigenvalue repair.
    symmetric = .5 * scaled + .5 * scaled.T
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if not np.isfinite(eigenvalues).all() or eigenvalues.min() < -tolerance:
        raise ValueError(f"{name} must be PSD within declared numerical tolerance")
    # Scaling is for validation, not a reparameterization: preserve exact bits
    # of an already symmetric matrix for idempotent artifact reload.
    stored = matrix if np.array_equal(matrix, matrix.T) else .5 * matrix + .5 * matrix.T
    return _readonly(stored)


class _Readout:
    @property
    def mean(self):
        return self.base_means

    def linear_mean(self, weights):
        """Signed linear maps are supported; nonnegative program weights are a subset."""
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.dot(_weights(weights, len(self.mean)), self.mean)
        return float(_finite(result, "linear mean"))

    def second_moment_matrix(self):
        n = len(self.mean)
        if n > self.dense_limit:
            raise ValueError("dense second-moment matrix exceeds declared tiny dense_limit")
        i, j = np.indices((n, n))
        return self.pair_second_moments(i.ravel(), j.ravel()).reshape(n, n)

    def covariance_matrix(self):
        with np.errstate(over="ignore", invalid="ignore"):
            value = self.second_moment_matrix() - np.outer(self.mean, self.mean)
        return _finite(value, "covariance matrix")

    def save(self, stem, *, overwrite=False):
        save_readout(self, stem, overwrite=overwrite)

    @classmethod
    def load(cls, stem):
        result = load_readout(stem)
        if not isinstance(result, cls):
            raise ValueError("readout artifact has a different law type")
        return result


@dataclass(frozen=True, eq=False)
class FiniteAtomReadout(_Readout):
    base_means: np.ndarray
    gate_probabilities: np.ndarray
    amplitudes: np.ndarray
    input_ancestry: Mapping[str, str]
    query_ancestry: Mapping[str, str]
    base_ids: Sequence | None = None
    gate_floor: float | None = None
    probability_tolerance: float = 1e-12
    dense_limit: int = 128
    denominators: np.ndarray = field(init=False, repr=False)
    relative_atoms: np.ndarray = field(init=False, repr=False)
    atom_values: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        _initialize_base(self)
        p = _array(self.gate_probabilities, "gate probabilities", 1)
        amplitudes = _array(self.amplitudes, "atom amplitudes", 2)
        if amplitudes.shape != (len(self.mean), len(p)):
            raise ValueError("atom amplitudes must have shape (base coordinates,atoms)")
        if np.any(p <= 0):
            raise ValueError("gate probabilities must be strictly positive")
        tolerance = float(self.probability_tolerance)
        if not np.isfinite(tolerance) or not 0 <= tolerance <= 1e-6:
            raise ValueError("probability_tolerance must be explicit and in [0,1e-6]")
        if not np.isclose(p.sum(), 1., rtol=0., atol=tolerance):
            raise ValueError("gate probabilities must sum to one; no renormalization is inserted")
        if self.gate_floor is not None:
            floor = float(self.gate_floor)
            if not np.isfinite(floor) or floor <= 0 or floor > 1 or np.any(p < floor):
                raise ValueError("gate probabilities violate the declared positive gate floor")
            object.__setattr__(self, "gate_floor", floor)
        if np.any(amplitudes < 0):
            raise ValueError("atom amplitudes must be nonnegative; exact zeros are allowed")
        with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
            denominators = amplitudes @ p
            if np.any(denominators <= 0) or not np.isfinite(denominators).all():
                raise ValueError("every atom-normalization denominator must be finite and positive")
            relative = amplitudes / denominators[:, None]
            values = self.mean[:, None] * relative
        _finite(relative, "relative atoms")
        _finite(values, "latent atom values")
        for name, value in (("gate_probabilities", p), ("amplitudes", amplitudes),
                            ("denominators", denominators), ("relative_atoms", relative),
                            ("atom_values", values)):
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "probability_tolerance", tolerance)

    def pair_second_moments(self, left, right):
        left, right = _pairs(left, right, len(self.mean))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            root_p = np.sqrt(self.gate_probabilities)[None, :]
            values = np.einsum("er,er->e", self.atom_values[left] * root_p,
                               self.atom_values[right] * root_p)
        return _finite(values, "atom pair second moments")

    def linear_second_moment(self, left_weights, right_weights):
        a, b = _weights(left_weights, len(self.mean)), _weights(right_weights, len(self.mean))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            left, right = a @ self.atom_values, b @ self.atom_values
            root_p = np.sqrt(self.gate_probabilities)
            value = np.dot(left * root_p, right * root_p)
        return float(_finite(value, "atom linear second moment"))

    def linear_second_moment_amplitude_gradient(self, left_weights, right_weights):
        """Exact derivative with p and mu fixed, including d_l(a) normalization."""
        a, b = _weights(left_weights, len(self.mean)), _weights(right_weights, len(self.mean))
        with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
            left, right = a @ self.atom_values, b @ self.atom_values
            sensitivity = a[:, None] * right[None, :] + b[:, None] * left[None, :]
            center = np.sum(self.gate_probabilities[None, :] * self.relative_atoms * sensitivity, axis=1)
            gradient = ((self.mean[:, None] * self.gate_probabilities[None, :] /
                self.denominators[:, None]) * (sensitivity - center[:, None]))
        return _finite(gradient, "atom amplitude gradient")


@dataclass(frozen=True, eq=False)
class GaussianPSDKernel:
    """PSD by construction on native Euclidean coordinates, not graph adjacency."""
    positions: np.ndarray
    length_scale: float
    identity: str = "euclidean_gaussian_psd"
    dense_limit: int = 128

    def __post_init__(self):
        positions = _array(self.positions, "Gaussian kernel positions", 2)
        scale = float(self.length_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Gaussian length_scale must be finite and positive")
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError("Gaussian kernel identity must be a nonempty string")
        object.__setattr__(self, "positions", _readonly(positions))
        object.__setattr__(self, "length_scale", scale)
        object.__setattr__(self, "dense_limit", _limit(self.dense_limit))

    def pair_values(self, left, right):
        left, right = _pairs(left, right, len(self.positions))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            delta = (self.positions[left] - self.positions[right]) / self.length_scale
            distance_squared = np.einsum("ed,ed->e", delta, delta)
            values = np.exp(-.5 * distance_squared)
        return _finite(values, "Gaussian kernel pairs")

    def matrix(self):
        n = len(self.positions)
        if n > self.dense_limit:
            raise ValueError("dense Gaussian kernel exceeds declared tiny dense_limit")
        i, j = np.indices((n, n))
        return self.pair_values(i.ravel(), j.ravel()).reshape(n, n)


@dataclass(frozen=True, eq=False)
class LognormalReadout(_Readout):
    base_means: np.ndarray
    input_ancestry: Mapping[str, str]
    query_ancestry: Mapping[str, str]
    covariance: np.ndarray | None = None
    loadings: np.ndarray | None = None
    kernel: np.ndarray | GaussianPSDKernel | None = None
    kernel_identity: str | None = None
    base_ids: Sequence | None = None
    psd_tolerance: float = 1e-12
    dense_limit: int = 128

    def __post_init__(self):
        _initialize_base(self)
        tolerance = float(self.psd_tolerance)
        if not np.isfinite(tolerance) or not 0 <= tolerance <= 1e-6:
            raise ValueError("psd_tolerance must be explicit and in [0,1e-6]")
        object.__setattr__(self, "psd_tolerance", tolerance)
        n = len(self.mean)
        if self.covariance is not None:
            if self.loadings is not None or self.kernel is not None or self.kernel_identity is not None:
                raise ValueError("supply either full covariance or loadings plus a declared PSD kernel")
            object.__setattr__(self, "covariance",
                _psd(self.covariance, n, self.dense_limit, tolerance, "log covariance"))
        else:
            if self.loadings is None or self.kernel is None:
                raise ValueError("loadings require an explicitly declared PSD kernel")
            loadings = _array(self.loadings, "lognormal loadings", 2)
            if loadings.shape[0] != n:
                raise ValueError("loading shape must match base means")
            object.__setattr__(self, "loadings", _readonly(loadings))
            if isinstance(self.kernel, GaussianPSDKernel):
                if len(self.kernel.positions) != n:
                    raise ValueError("Gaussian kernel positions must match base means")
                identity = self.kernel.identity if self.kernel_identity is None else self.kernel_identity
            else:
                object.__setattr__(self, "kernel",
                    _psd(self.kernel, n, self.dense_limit, tolerance, "covariance kernel"))
                identity = self.kernel_identity
            if not isinstance(identity, str) or not identity:
                raise ValueError("a declared PSD kernel identity is required")
            object.__setattr__(self, "kernel_identity", identity)

    def _kernel_pairs(self, left, right):
        if isinstance(self.kernel, GaussianPSDKernel):
            return self.kernel.pair_values(left, right)
        return self.kernel[left, right]

    def _covariance_pairs(self, left, right):
        if self.covariance is not None:
            return self.covariance[left, right]
        with np.errstate(over="ignore", invalid="ignore"):
            value = self._kernel_pairs(left, right) * np.einsum(
                "er,er->e", self.loadings[left], self.loadings[right])
        return _finite(value, "log covariance pairs")

    def pair_second_moments(self, left, right):
        left, right = _pairs(left, right, len(self.mean))
        c = self._covariance_pairs(left, right)
        result = np.zeros(len(left), dtype=np.float64)
        positive = (self.mean[left] > 0) & (self.mean[right] > 0)
        # Log arithmetic preserves zero mean rows and avoids unnecessary exp(C)
        # overflow when small mean factors keep the actual moment representable.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            result[positive] = np.exp(np.log(self.mean[left[positive]]) +
                np.log(self.mean[right[positive]]) + c[positive])
        return _finite(result, "lognormal pair second moments")

    def linear_second_moment(self, left_weights, right_weights):
        a, b = _weights(left_weights, len(self.mean)), _weights(right_weights, len(self.mean))
        result = 0.
        with np.errstate(over="ignore", invalid="ignore"):
            for left, right, weight in _weighted_pairs(a, b):
                result += float(np.dot(weight, self.pair_second_moments(left, right)))
        return float(_finite(result, "lognormal linear second moment"))

    def linear_second_moment_loading_gradient(self, left_weights, right_weights):
        """Exact derivative through C_ij=kappa_ij u_i^T u_j; no fitting is performed."""
        if self.loadings is None:
            raise ValueError("loading gradients require the loadings parameterization")
        a, b = _weights(left_weights, len(self.mean)), _weights(right_weights, len(self.mean))
        gradient = np.zeros_like(self.loadings)
        with np.errstate(over="ignore", invalid="ignore"):
            for left, right, weight in _weighted_pairs(a, b):
                scale = weight * self.pair_second_moments(left, right) * self._kernel_pairs(left, right)
                np.add.at(gradient, left, scale[:, None] * self.loadings[right])
                np.add.at(gradient, right, scale[:, None] * self.loadings[left])
        return _finite(gradient, "lognormal loading gradient")


def _array_hash(value):
    header = json.dumps({"dtype": value.dtype.str, "shape": list(value.shape)}, sort_keys=True)
    return sha256(header.encode("utf-8") + np.ascontiguousarray(value).tobytes()).hexdigest()


def _metadata_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def save_readout(readout, stem, *, overwrite=False):
    """Persist parameters/means and bound provenance, never labels or raw inputs."""
    if not isinstance(readout, (FiniteAtomReadout, LognormalReadout)):
        raise TypeError("unsupported analytic readout")
    arrays = {"base_means": readout.mean}
    if isinstance(readout, FiniteAtomReadout):
        kind = "finite_atom"
        arrays.update(gate_probabilities=readout.gate_probabilities, amplitudes=readout.amplitudes)
        options = {"gate_floor": readout.gate_floor, "probability_tolerance": readout.probability_tolerance}
    else:
        kind = "lognormal"
        options = {"psd_tolerance": readout.psd_tolerance, "kernel_identity": readout.kernel_identity,
            "kernel_mode": "full", "gaussian_length_scale": None, "gaussian_identity": None,
            "gaussian_dense_limit": None}
        if readout.covariance is not None:
            arrays["covariance"] = readout.covariance
        else:
            arrays["loadings"] = readout.loadings
            if isinstance(readout.kernel, GaussianPSDKernel):
                arrays["positions"] = readout.kernel.positions
                options.update(kernel_mode="gaussian", gaussian_length_scale=readout.kernel.length_scale,
                    gaussian_identity=readout.kernel.identity, gaussian_dense_limit=readout.kernel.dense_limit)
            else:
                arrays["kernel"] = readout.kernel
                options["kernel_mode"] = "dense"
    metadata = {"schema": "virtualst.direct_query.analytic_readout.v1", "kind": kind,
        "base_ids": list(readout.base_ids), "input_ancestry": dict(readout.input_ancestry),
        "query_ancestry": dict(readout.query_ancestry), "dense_limit": readout.dense_limit,
        "options": options, "array_sha256": {key: _array_hash(value) for key, value in arrays.items()}}
    metadata["metadata_sha256"] = _metadata_hash(metadata)
    stem = Path(stem)
    array_path, metadata_path = Path(str(stem) + ".npz"), Path(str(stem) + ".json")
    if not overwrite and (array_path.exists() or metadata_path.exists()):
        raise FileExistsError("readout artifact target already exists")
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(array_path, **arrays)
    metadata_path.write_text(json.dumps(metadata, sort_keys=True, indent=2,
        allow_nan=False) + "\n", encoding="utf-8")


def load_readout(stem):
    """No-pickle exact reload with parameter, query and input ancestry integrity.

    Hashes detect mismatch/corruption, not an adversary rewriting both artifacts.
    """
    stem = Path(stem)
    metadata = json.loads(Path(str(stem) + ".json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("readout metadata integrity failure")
    digest = metadata.pop("metadata_sha256", None)
    if digest != _metadata_hash(metadata):
        raise ValueError("readout metadata integrity failure")
    if set(metadata) != {"schema", "kind", "base_ids", "input_ancestry", "query_ancestry",
                          "dense_limit", "options", "array_sha256"}:
        raise ValueError("readout metadata integrity failure: unexpected/missing fields")
    if metadata["schema"] != "virtualst.direct_query.analytic_readout.v1":
        raise ValueError("unsupported readout schema")
    with np.load(Path(str(stem) + ".npz"), allow_pickle=False, max_header_size=16384) as saved:
        if set(saved.files) != set(metadata["array_sha256"]):
            raise ValueError("readout array integrity failure")
        arrays = {key: saved[key] for key in saved.files}
    if any(value.dtype != np.dtype(np.float64) or _array_hash(value) != metadata["array_sha256"][key]
           for key, value in arrays.items()):
        raise ValueError("readout array integrity failure")
    common = {key: metadata[key] for key in
              ("base_ids", "input_ancestry", "query_ancestry", "dense_limit")}
    options = metadata["options"]
    if metadata["kind"] == "finite_atom":
        if set(arrays) != {"base_means", "gate_probabilities", "amplitudes"} or set(options) != {"gate_floor", "probability_tolerance"}:
            raise ValueError("finite-atom artifact integrity failure")
        return FiniteAtomReadout(**arrays, **common, **options)
    if metadata["kind"] != "lognormal" or set(options) != {"psd_tolerance", "kernel_identity",
            "kernel_mode", "gaussian_length_scale", "gaussian_identity", "gaussian_dense_limit"}:
        raise ValueError("lognormal artifact integrity failure")
    kwargs = {"base_means": arrays["base_means"], "psd_tolerance": options["psd_tolerance"], **common}
    mode = options["kernel_mode"]
    if mode == "full" and set(arrays) == {"base_means", "covariance"}:
        return LognormalReadout(covariance=arrays["covariance"], **kwargs)
    if mode == "dense" and set(arrays) == {"base_means", "loadings", "kernel"}:
        kernel = arrays["kernel"]
    elif mode == "gaussian" and set(arrays) == {"base_means", "loadings", "positions"}:
        kernel = GaussianPSDKernel(arrays["positions"], options["gaussian_length_scale"],
            options["gaussian_identity"], options["gaussian_dense_limit"])
    else:
        raise ValueError("lognormal kernel artifact integrity failure")
    return LognormalReadout(loadings=arrays["loadings"], kernel=kernel,
                            kernel_identity=options["kernel_identity"], **kwargs)
