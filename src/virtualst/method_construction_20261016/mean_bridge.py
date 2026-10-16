"""Positive reference count-mean bridge, independent of real-data runners.

This module receives caller-preprocessed features, never images, full-gene labels,
query labels, or target library totals. The caller must fit preprocessing on the
legal fitting partition and document that boundary. B is a frozen, nonnegative
reference mean map; it is not an identified cell-type system. Its columns sum to
one, so coefficients carry total mean mass over this reference gene catalogue.
Query support/identifiability and reference transport are caller responsibilities.

Numerical contract: finite float64 arrays; nonzero dictionary rows/columns;
strictly positive finite head/readout means; logits within an explicitly bounded
interval (default +/-60, at most +/-700). No epsilon, target offset, hidden prior,
or clipping repairs unsupported numerical states. Count score omits constants
independent of the predicted mean and assumes no Poisson sampling truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np


def _matrix(value, name: str) -> np.ndarray:
    try:
        array = np.array(value, dtype=np.float64, copy=True, order="C")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite numeric matrix") from error
    if array.ndim != 2 or min(array.shape, default=0) <= 0:
        raise ValueError(f"{name} must have nonempty two-dimensional shape")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _readonly(array: np.ndarray) -> np.ndarray:
    # An immutable bytes owner also prevents re-enabling NumPy's WRITEABLE flag.
    return np.frombuffer(np.ascontiguousarray(array).tobytes(),
                         dtype=np.float64).reshape(array.shape)


def _ids(values: Sequence[str], name: str, *, unique: bool = True) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of IDs")
    result = tuple(values)
    if not result or any(not isinstance(v, str) or not v or v != v.strip()
                         for v in result):
        raise ValueError(f"{name} must contain nonempty, whitespace-trimmed strings")
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _positive_means(value: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(value)) or np.any(value <= 0):
        raise FloatingPointError("count means must be finite and strictly positive on support")
    return value


@dataclass(frozen=True, eq=False)
class ReferenceMeanDictionary:
    """Defensive frozen GxK count dictionary with explicit reference ancestry.

    Input columns are normalized once. B may have zero entries, but every row
    and column must be nonzero. Provenance is descriptive string metadata only;
    this constructor does not accept labels or reference count arrays.
    """

    B: np.ndarray
    gene_ids: Sequence[str]
    reference_sources: Sequence[str]
    provenance: Mapping[str, str]

    def __post_init__(self):
        matrix = _matrix(self.B, "dictionary B")
        genes = _ids(self.gene_ids, "gene IDs")
        sources = _ids(self.reference_sources, "reference source ancestry")
        if matrix.shape[0] != len(genes):
            raise ValueError("dictionary shape must match gene IDs")
        if np.any(matrix < 0):
            raise ValueError("dictionary must be nonnegative")
        if np.any(np.all(matrix == 0, axis=1)):
            raise ValueError("dictionary contains a zero row")
        with np.errstate(over="ignore"):
            sums = matrix.sum(axis=0)
        if np.any(sums <= 0) or not np.all(np.isfinite(sums)):
            raise ValueError("dictionary column sums must be finite and positive")
        matrix /= sums
        if np.any(np.all(matrix == 0, axis=1)):
            raise ValueError("dictionary row underflowed during column normalization")
        if not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be a string mapping")
        provenance = dict(self.provenance)
        if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
               for k, v in provenance.items()):
            raise ValueError("provenance keys/values must be nonempty strings, not label arrays")
        object.__setattr__(self, "B", _readonly(matrix))
        object.__setattr__(self, "gene_ids", genes)
        object.__setattr__(self, "reference_sources", sources)
        object.__setattr__(self, "provenance", MappingProxyType(provenance))

    @property
    def n_programs(self) -> int:
        return self.B.shape[1]

    def rows(self, query_ids: Sequence[str]) -> np.ndarray:
        """Return ordered rows; repeated queries retain their requested positions."""
        queries = _ids(query_ids, "query IDs", unique=False)
        lookup = {gene: index for index, gene in enumerate(self.gene_ids)}
        unknown = [gene for gene in queries if gene not in lookup]
        if unknown:
            raise ValueError(f"unknown query gene IDs: {unknown}")
        return _readonly(self.B[[lookup[gene] for gene in queries]])

    def readout(self, beta, query_ids: Sequence[str]) -> np.ndarray:
        """Compute B_Q beta in row-batch form: beta @ B_Q.T.

        Nonnegative beta includes zero mass, useful for additive region algebra.
        The image head separately enforces strict positivity of deployed means.
        """
        coefficients = _matrix(beta, "coefficient beta")
        if coefficients.shape[1] != self.n_programs:
            raise ValueError("coefficient shape must match dictionary program dimension")
        if np.any(coefficients < 0):
            raise ValueError("coefficient beta must be nonnegative")
        with np.errstate(over="ignore", invalid="ignore"):
            means = coefficients @ self.rows(query_ids).T
        if not np.all(np.isfinite(means)):
            raise FloatingPointError("dictionary readout must be finite")
        return means


@dataclass(frozen=True, eq=False)
class PositiveImageCoefficientHead:
    """One shared beta_i=softplus(W x_i), W stored KxD.

    No separate intercept is inferred: callers may supply a constant feature.
    Parameter vector order is program-major: W.reshape(-1, order='C').
    """

    W: np.ndarray
    max_abs_logit: float = 60.0

    def __post_init__(self):
        weights = _matrix(self.W, "head W")
        bound = float(self.max_abs_logit)
        if not np.isfinite(bound) or not 0 < bound <= 700:
            raise ValueError("max_abs_logit must be finite and in (0, 700]")
        object.__setattr__(self, "W", _readonly(weights))
        object.__setattr__(self, "max_abs_logit", bound)

    def _state(self, features) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = _matrix(features, "features")
        if x.shape[1] != self.W.shape[1]:
            raise ValueError("feature shape must match W feature dimension")
        with np.errstate(over="ignore", invalid="ignore"):
            logits = x @ self.W.T
        if not np.all(np.isfinite(logits)) or np.any(np.abs(logits) > self.max_abs_logit):
            raise ValueError("feature/parameter logits exceed declared finite logit range")
        beta = np.logaddexp(0., logits)
        derivative = np.empty_like(logits)
        positive = logits >= 0
        derivative[positive] = 1. / (1. + np.exp(-logits[positive]))
        exp_negative = np.exp(logits[~positive])
        derivative[~positive] = exp_negative / (1. + exp_negative)
        _positive_means(beta)
        return x, beta, derivative

    def coefficients(self, features) -> np.ndarray:
        return self._state(features)[1]

    def coefficient_jacobian(self, features) -> np.ndarray:
        """Return J_i = d beta_i / d vec(W), shape (N,K,K*D)."""
        x, _, derivative = self._state(features)
        k, d = self.W.shape
        jacobian = np.einsum("nk,nf,kl->nklf", derivative, x, np.eye(k))
        jacobian = jacobian.reshape(x.shape[0], k, k * d)
        if not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("coefficient Jacobian must be finite")
        return jacobian


@dataclass(frozen=True, eq=False)
class AnchorLossResult:
    loss: float
    gradient: np.ndarray
    anchor_means: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "gradient", _readonly(self.gradient))
        object.__setattr__(self, "anchor_means", _readonly(self.anchor_means))


@dataclass(frozen=True, eq=False)
class MeanBridge:
    """Shared positive coefficient learner constrained only by declared anchors.

    support_weights are nonnegative N-vectors summing to one (absolute tolerance
    1e-12). Score is sum_i w_i sum_a mask_ia*(m_ia-y_ia log m_ia), with no implicit
    normalization over missing anchors. Positive-weight rows must observe an
    anchor. Unobserved cells may contain NaN: they are never used as labels.
    """

    dictionary: ReferenceMeanDictionary
    head: PositiveImageCoefficientHead
    anchor_ids: Sequence[str]
    fitting_boundary: str

    def __post_init__(self):
        if not isinstance(self.dictionary, ReferenceMeanDictionary):
            raise TypeError("dictionary must be ReferenceMeanDictionary")
        if not isinstance(self.head, PositiveImageCoefficientHead):
            raise TypeError("head must be PositiveImageCoefficientHead")
        if self.dictionary.n_programs != self.head.W.shape[0]:
            raise ValueError("dictionary and head program dimensions must match")
        anchors = _ids(self.anchor_ids, "anchor IDs")
        self.dictionary.rows(anchors)
        object.__setattr__(self, "anchor_ids", anchors)
        object.__setattr__(self, "fitting_boundary",
                           _text(self.fitting_boundary, "caller preprocessing fitting boundary"))

    def coefficients(self, features) -> np.ndarray:
        return self.head.coefficients(features)

    def query_means(self, features, query_ids: Sequence[str]) -> np.ndarray:
        return _positive_means(self.dictionary.readout(self.coefficients(features), query_ids))

    def query_count_mean_gradients(self, features, query_ids: Sequence[str]) -> np.ndarray:
        """Return d m_i,Q / d vec(W), shape (N,Q,K*D), query order preserved."""
        rows = self.dictionary.rows(query_ids)
        gradient = np.einsum("qk,nkp->nqp", rows,
                             self.head.coefficient_jacobian(features))
        # Match the positivity contract of the corresponding queried prediction.
        self.query_means(features, query_ids)
        if not np.all(np.isfinite(gradient)):
            raise FloatingPointError("query count-mean gradient must be finite")
        return gradient

    def anchor_loss_and_gradient(self, features, anchor_counts, mask,
                                 support_weights) -> AnchorLossResult:
        x, beta, derivative = self.head._state(features)
        n = x.shape[0]
        expected = (n, len(self.anchor_ids))
        counts = np.asarray(anchor_counts, dtype=np.float64)
        observed = np.asarray(mask)
        if counts.shape != expected or observed.shape != expected:
            raise ValueError("anchor counts/mask shape must be N x declared anchor count; full-G labels forbidden")
        if observed.dtype != np.dtype(bool):
            raise ValueError("anchor mask must be boolean")
        if not np.all(np.isfinite(counts[observed])) or np.any(counts[observed] < 0):
            raise ValueError("observed anchor counts must be finite and nonnegative")
        weights = np.asarray(support_weights, dtype=np.float64)
        if weights.shape != (n,) or not np.all(np.isfinite(weights)):
            raise ValueError("support weights must be a finite N-vector")
        if np.any(weights < 0):
            raise ValueError("support weights must be nonnegative")
        if not np.isclose(weights.sum(), 1., rtol=0., atol=1e-12):
            raise ValueError("support weights must be normalized to sum to one")
        if np.any((weights > 0) & ~observed.any(axis=1)):
            raise ValueError("positive-weight supports must have an observed anchor")
        rows = self.dictionary.rows(self.anchor_ids)
        means = _positive_means(beta @ rows.T)
        # A zero support weight means no contribution. Remove that row before
        # score arithmetic so an irrelevant large count cannot produce 0*inf.
        effective = observed & (weights[:, None] > 0)
        y = np.where(effective, counts, 0.)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            score = np.where(effective, means - y * np.log(means), 0.)
            loss = np.sum(weights[:, None] * score)
            # dL/dlogit uses responsibilities; unlike y/mean this remains stable
            # when beta and means are tiny but the logit derivative is well scaled.
            component_mass = beta[:, None, :] * rows[None, :, :]
            responsibility = component_mass / means[:, :, None]
            expected_mass = np.sum(np.where(effective[:, :, None], component_mass, 0.), axis=1)
            observed_mass = np.einsum("na,nak->nk", y, responsibility)
            d_logits = weights[:, None] * (derivative / beta) * (expected_mass - observed_mass)
            gradient = d_logits.T @ x
        if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("anchor score/gradient exceeds finite numerical range")
        return AnchorLossResult(float(loss), gradient, means)

    def anchor_gradient_step(self, features, anchor_counts, mask, support_weights,
                             *, learning_rate: float) -> tuple[MeanBridge, AnchorLossResult]:
        """One explicit ordinary gradient step; no fitting loop or data discovery."""
        rate = float(learning_rate)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        result = self.anchor_loss_and_gradient(features, anchor_counts, mask, support_weights)
        with np.errstate(over="ignore", invalid="ignore"):
            updated = self.head.W - rate * result.gradient
        head = PositiveImageCoefficientHead(updated, self.head.max_abs_logit)
        head.coefficients(features)  # Reject a step outside the declared logit domain.
        return MeanBridge(self.dictionary, head, self.anchor_ids, self.fitting_boundary), result

    def save(self, stem: str | Path, *, overwrite: bool = False) -> None:
        """Save only B/W numeric arrays plus integrity-bound JSON; never labels."""
        stem = Path(stem)
        array_path, metadata_path = Path(str(stem) + ".npz"), Path(str(stem) + ".json")
        if not overwrite and (array_path.exists() or metadata_path.exists()):
            raise FileExistsError("bridge persistence target already exists")
        stem.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema": "virtualst.positive_mean_bridge.v1",
            "gene_ids": list(self.dictionary.gene_ids),
            "reference_sources": list(self.dictionary.reference_sources),
            "reference_provenance": dict(self.dictionary.provenance),
            "anchor_ids": list(self.anchor_ids),
            "fitting_boundary": self.fitting_boundary,
            "max_abs_logit": self.head.max_abs_logit,
            "array_sha256": {"B": _array_hash(self.dictionary.B), "W": _array_hash(self.head.W)},
        }
        metadata["metadata_sha256"] = _metadata_hash(metadata)
        np.savez(array_path, B=self.dictionary.B, W=self.head.W)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True,
                                            allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, stem: str | Path) -> MeanBridge:
        """Load no-pickle arrays; bind ancestry/anchors and parameters by hashes.

        Hashes detect accidental mismatch, not an adversary rewriting both files.
        """
        stem = Path(stem)
        metadata = json.loads(Path(str(stem) + ".json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("bridge metadata integrity failure")
        digest = metadata.pop("metadata_sha256", None)
        if digest != _metadata_hash(metadata):
            raise ValueError("bridge metadata integrity failure")
        expected_fields = {"schema", "gene_ids", "reference_sources", "reference_provenance",
                           "anchor_ids", "fitting_boundary", "max_abs_logit", "array_sha256"}
        if set(metadata) != expected_fields:
            raise ValueError("bridge metadata integrity failure: unexpected/missing fields")
        if metadata.get("schema") != "virtualst.positive_mean_bridge.v1":
            raise ValueError("unsupported mean bridge persistence schema")
        with np.load(Path(str(stem) + ".npz"), allow_pickle=False, max_header_size=16384) as saved:
            if set(saved.files) != {"B", "W"}:
                raise ValueError("bridge array integrity failure: expected only B and W")
            b, w = saved["B"], saved["W"]
            if (b.dtype != np.dtype(np.float64) or w.dtype != np.dtype(np.float64) or
                    _array_hash(b) != metadata["array_sha256"]["B"] or
                    _array_hash(w) != metadata["array_sha256"]["W"]):
                raise ValueError("bridge array integrity failure")
        dictionary = ReferenceMeanDictionary(b, metadata["gene_ids"],
            metadata["reference_sources"], metadata["reference_provenance"])
        # Stored B has already been normalized. Validate but preserve exact bits,
        # avoiding repeated floating-point renormalization on round trips.
        if b.ndim != 2 or not np.allclose(b.sum(axis=0), 1., rtol=0., atol=1e-12):
            raise ValueError("stored dictionary column normalization integrity failure")
        object.__setattr__(dictionary, "B", _readonly(b))
        return cls(dictionary, PositiveImageCoefficientHead(w, metadata["max_abs_logit"]),
                   metadata["anchor_ids"], metadata["fitting_boundary"])


def _array_hash(array: np.ndarray) -> str:
    header = json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}, sort_keys=True)
    return sha256(header.encode("utf-8") + np.ascontiguousarray(array).tobytes()).hexdigest()


def _metadata_hash(metadata: dict) -> str:
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()
