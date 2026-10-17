"""Constructed-only, modality-separated immutable input and evidence contracts."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from .operator import SupportOperator, frozen_array, _ids


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _identity(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")


@dataclass(frozen=True, eq=False)
class ImageInputs:
    pixels: np.ndarray
    operator: SupportOperator
    gene_ids: tuple
    source_group: str
    section_id: str
    input_id: str

    def __post_init__(self):
        if not isinstance(self.operator, SupportOperator):
            raise TypeError("operator must be a SupportOperator")
        p = np.asarray(self.pixels)
        if p.dtype != np.float64 or p.ndim != 4 or p.shape[0] != self.operator.n_atoms or p.shape[1] != 3 or min(p.shape[2:]) <= 0:
            raise ValueError("pixels must be float64 J x 3 x H x W with operator-bound atoms")
        if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
            raise ValueError("constructed RGB pixels must be finite and in [0,1]")
        for name in ("source_group", "section_id", "input_id"):
            _text(getattr(self, name), name)
        genes = tuple(self.gene_ids)
        if not genes:
            raise ValueError("a nonempty fit-defined gene panel is required")
        object.__setattr__(self, "gene_ids", _ids(genes, len(genes), "gene"))
        object.__setattr__(self, "pixels", frozen_array(p))

    @property
    def metadata(self):
        return {"schema": "virtualst.he_st_measure.image_inputs.v1", "evidence_kind": "constructed_image_only",
                "shape": list(self.pixels.shape), "pixel_sha256": _digest(self.pixels),
                "operator_identity": self.operator.identity, "gene_ids": list(self.gene_ids),
                "source_group": self.source_group, "section_id": self.section_id, "input_id": self.input_id}

    @property
    def identity(self):
        return _identity(self.metadata)

    def validate(self):
        """Validation is construction-time; immutable bytes preserve this binding."""
        return self

    def validate_binding(self):
        return self.validate()


@dataclass(frozen=True, eq=False)
class TrainingRecord:
    image: ImageInputs
    targets: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    evidence_kind: str = "constructed_expected"
    truth_input_id: str = ""

    def __post_init__(self):
        if not isinstance(self.image, ImageInputs):
            raise TypeError("training record requires count-free ImageInputs")
        if self.evidence_kind not in ("constructed_expected", "constructed_integer"):
            raise ValueError("only explicitly typed constructed evidence is accepted")
        _text(self.truth_input_id, "truth_input_id")
        y = np.asarray(self.targets)
        m = np.asarray(self.observed)
        weights = np.asarray(self.weights)
        shape = (self.image.operator.n_supports, len(self.image.gene_ids))
        if y.dtype != np.float64 or y.shape != shape or m.dtype != np.bool_ or m.shape != shape:
            raise ValueError("targets must be float64 and observed must be bool in native-support/panel order")
        if not np.array_equal(np.isnan(y), ~m) or not np.isfinite(y[m]).all() or np.any(y[m] < 0):
            raise ValueError("NaN must mark exactly missing entries; observed targets must be finite and nonnegative")
        if self.evidence_kind == "constructed_integer" and np.any(y[m] != np.floor(y[m])):
            raise ValueError("integer evidence cannot contain fractional expected targets")
        if weights.dtype != np.float64 or weights.shape != (shape[0],) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("weights must be a finite nonnegative float64 vector, without automatic normalization")
        object.__setattr__(self, "targets", frozen_array(y))
        object.__setattr__(self, "observed", frozen_array(m, np.bool_))
        object.__setattr__(self, "weights", frozen_array(weights))

    @property
    def metadata(self):
        return {"schema": "virtualst.he_st_measure.training_record.v1", "image_identity": self.image.identity,
                "image_input_id": self.image.input_id, "truth_input_id": self.truth_input_id,
                "source_group": self.image.source_group, "section_id": self.image.section_id,
                "operator_identity": self.image.operator.identity, "gene_ids": list(self.image.gene_ids),
                "shape": list(self.targets.shape), "target_sha256": _digest(self.targets),
                "observed_sha256": _digest(self.observed), "weights_sha256": _digest(self.weights),
                "evidence_kind": self.evidence_kind, "observed_entries": int(self.observed.sum()),
                "observed_zeros": int(np.sum(self.observed & (self.targets == 0)))}

    @property
    def identity(self):
        return _identity(self.metadata)

    def validate_binding(self, image=None):
        if image is not None and (not isinstance(image, ImageInputs) or image.identity != self.image.identity):
            raise ValueError("training evidence is bound to different pixels/geometry/panel/source")
        return self

    def validate(self):
        return self.validate_binding()
