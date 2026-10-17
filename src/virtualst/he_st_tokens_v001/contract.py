"""Count-free canvas inputs and separately bound constructed native evidence."""
from dataclasses import dataclass, field
import hashlib
import numpy as np
from virtualst.he_st_measure_v001.operator import frozen_array, _ids
from .geometry import TokenGeometry, validate_canvas, _identity


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")


@dataclass(frozen=True, eq=False)
class TokenHOnlyInputs:
    canvas: np.ndarray
    geometry: TokenGeometry
    gene_ids: tuple = ("g1", "g2", "g3")
    input_id: str = ""
    source_group: str = "synthetic_probe"
    section_id: str = ""

    def __post_init__(self):
        if not isinstance(self.geometry, TokenGeometry):
            raise TypeError("geometry must be the fixed TokenGeometry")
        for name in ("input_id", "source_group", "section_id"):
            _text(getattr(self, name), name)
        genes = tuple(self.gene_ids)
        if not genes:
            raise ValueError("a nonempty ordered gene panel is required")
        object.__setattr__(self, "gene_ids", _ids(genes, len(genes), "gene"))
        object.__setattr__(self, "canvas", frozen_array(validate_canvas(self.canvas), np.uint8))

    @property
    def operator(self):
        return self.geometry.operator

    def metadata(self):
        return {"schema": "virtualst.he_st_tokens.h_only_inputs.v001", "evidence_kind": "constructed_image_only",
                "shape": list(self.canvas.shape), "canvas_sha256": _digest(self.canvas),
                "geometry_identity": self.geometry.identity, "operator_identity": self.operator.identity,
                "gene_ids": list(self.gene_ids), "input_id": self.input_id,
                "source_group": self.source_group, "section_id": self.section_id}

    @property
    def identity(self):
        return _identity(self.metadata())

    def validate(self):
        validate_canvas(self.canvas)
        return self


@dataclass(frozen=True, eq=False)
class NativeScoreRecord:
    """NumPy observation arrays deliberately match the frozen CPU64 score seam."""
    image: TokenHOnlyInputs
    targets: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    evidence_kind: str = "constructed_integer"
    truth_input_id: str = ""
    _image_identity: str = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.image, TokenHOnlyInputs):
            raise TypeError("native evidence requires count-free TokenHOnlyInputs")
        self.image.validate()
        if self.evidence_kind not in ("constructed_integer", "constructed_expected"):
            raise ValueError("only explicitly constructed native evidence is accepted")
        _text(self.truth_input_id, "truth_input_id")
        y, m, w = np.asarray(self.targets), np.asarray(self.observed), np.asarray(self.weights)
        shape = (self.image.operator.n_supports, len(self.image.gene_ids))
        if y.dtype != np.float64 or y.shape != shape or m.dtype != np.bool_ or m.shape != shape:
            raise ValueError("targets float64 and mask bool must align with native supports and gene panel")
        if not np.array_equal(np.isnan(y), ~m) or not np.isfinite(y[m]).all() or np.any(y[m] < 0):
            raise ValueError("missing entries must be exactly NaN; observed values must be finite nonnegative")
        if self.evidence_kind == "constructed_integer" and np.any(y[m] != np.floor(y[m])):
            raise ValueError("constructed_integer evidence requires integer observed counts")
        if w.dtype != np.float64 or w.shape != (shape[0],) or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("weights must be aligned nonnegative finite float64; no normalization is applied")
        object.__setattr__(self, "targets", frozen_array(y))
        object.__setattr__(self, "observed", frozen_array(m, np.bool_))
        object.__setattr__(self, "weights", frozen_array(w))
        object.__setattr__(self, "_image_identity", self.image.identity)

    def metadata(self):
        return {"schema": "virtualst.he_st_tokens.native_score_record.v001",
                "image_identity": self._image_identity, "truth_input_id": self.truth_input_id,
                "operator_identity": self.image.operator.identity, "gene_ids": list(self.image.gene_ids),
                "evidence_kind": self.evidence_kind, "shape": list(self.targets.shape),
                "target_sha256": _digest(self.targets), "observed_sha256": _digest(self.observed),
                "weights_sha256": _digest(self.weights), "observed_entries": int(self.observed.sum()),
                "observed_zeros": int(np.sum(self.observed & (self.targets == 0)))}

    @property
    def identity(self):
        return _identity(self.metadata())

    def validate_binding(self, image=None):
        self.image.validate()
        value = self.image if image is None else image
        if not isinstance(value, TokenHOnlyInputs) or value.identity != self._image_identity or self.image.identity != self._image_identity:
            raise ValueError("native evidence is bound to a different canvas/geometry/panel/source identity")
        return self

    def validate(self):
        return self.validate_binding()
