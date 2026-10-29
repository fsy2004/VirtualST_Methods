"""Lawful fixed H evidence, geometry and fitting-only normalization.

This module does not read pixels, arrays, weights or RNA from disk. Supplied
native crop descriptors/prefixes remain native-index evidence, never atom mass.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace, fields, is_dataclass
import math
import threading
import weakref
from typing import Sequence
import torch
from torch import Tensor


MODES = ("native_descriptor", "native_prefix", "ordered_patch", "ordered_tokens")


# Cache no tensor payload and add no dataclass/persistence fields. Entries are
# scoped to an owning object's lifetime, never a caller-supplied content label.
_ADMITTED = {}
_ADMISSION_LOCK = threading.RLock()


def _tensor_guard(value: Tensor, *, identity=True):
    try:
        version = value._version
    except RuntimeError as exc:
        raise ValueError("fixed evidence requires version-tracked owned tensors") from exc
    common = (id(value) if identity else None, version, value.requires_grad,
              value.dtype, value.device, value.layout, tuple(value.shape))
    if value.layout == torch.sparse_coo:
        return common + (value.is_coalesced(), value._nnz(),
            _tensor_guard(value._indices(), identity=False),
            _tensor_guard(value._values(), identity=False))
    if value.layout != torch.strided:
        raise ValueError("fixed evidence guards require strided or sparse COO tensors")
    storage = value.untyped_storage()
    return common + (tuple(value.stride()), value.storage_offset(), value.data_ptr(),
                     storage.data_ptr(), storage.nbytes(), storage._cdata,
                     value.is_conj(), value.is_neg())


def _field_guard(value):
    if isinstance(value, Tensor):
        return ("tensor", _tensor_guard(value))
    if is_dataclass(value):
        return ("dataclass", type(value), id(value), _object_guard(value))
    if isinstance(value, tuple):
        # Admitted tuples contain immutable scalar IDs/shapes/provenance. Keep
        # their identity and value; tuple identity makes normal reuse O(1).
        return ("tuple", id(value), value)
    if value is None or type(value) in (str, int, float, bool):
        return (type(value), value)
    raise ValueError("unsupported mutable evidence metadata")


def _object_guard(owner):
    return tuple((f.name, _field_guard(getattr(owner, f.name))) for f in fields(owner))


def _validate_owned(owner, numeric_validation, *, full=False):
    """Full initial integrity, then fail-closed ownership/version guards.

    full=True rescans only the SAME unchanged admission. Mutation is rejected,
    even if still numerically valid, rather than silently re-admitted. A caller
    deliberately constructing new evidence must use its normal cloning factory.
    PyTorch .data, raw-storage/NumPy/foreign pointer writes that bypass version
    counters and hostile private cache edits are outside this cooperative API.
    """
    if type(full) is not bool:
        raise ValueError("explicit full revalidation boolean required")
    key = id(owner)
    with _ADMISSION_LOCK:
        entry = _ADMITTED.get(key)
        before = _object_guard(owner)
        if entry is not None and entry["reference"]() is owner:
            if entry["rejected"] or before != entry["guard"]:
                entry["rejected"] = True
                raise ValueError("admitted fixed evidence changed; construct a new owned object")
            if not full:
                return "guard"
        numeric_validation()
        after = _object_guard(owner)
        if after != before:
            if entry is not None:
                entry["rejected"] = True
            raise ValueError("fixed evidence changed during complete validation")
        def release(reference):
            with _ADMISSION_LOCK:
                current = _ADMITTED.get(key)
                if current is not None and current["reference"] is reference:
                    del _ADMITTED[key]
        _ADMITTED[key] = dict(reference=weakref.ref(owner, release), guard=after, rejected=False)
        return "full"


def _ids(ids: tuple[str, ...], n: int, name: str) -> None:
    if not isinstance(ids, tuple) or len(ids) != n or len(set(ids)) != n or not all(isinstance(x, str) and x for x in ids):
        raise ValueError(f"{name}: unique ordered nonempty IDs required")


def _fixed(value: Tensor, name: str, cap: int) -> Tensor:
    if not isinstance(value, Tensor) or value.requires_grad or value.numel() > cap:
        raise ValueError(f"{name}: fixed tensor within storage cap required")
    # Owned clones must retain ordinary version counters even when a caller
    # constructs query evidence inside inference_mode.
    with torch.inference_mode(False):
        return value.detach().clone()


@dataclass(frozen=True)
class EvidenceLimits:
    max_units: int = 1_000_000
    max_native: int = 1_000_000
    max_values: int = 250_000_000
    max_edges: int = 4_000_000
    max_capture_nnz: int = 8_000_000
    max_tokens_per_unit: int = 4096
    max_degree: int = 64

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class EvidenceIdentity:
    scene_id: str
    source_id: str
    feature_recipe_id: str
    extractor_id: str
    pretraining_id: str
    normalization_recipe_id: str
    mask_recipe_id: str
    coordinate_transform_id: str
    provenance: tuple[str, ...]
    view_bank_id: str = "fixed"
    patient_id: str | None = None
    token_layout: str = "none"
    registration_verified: bool = False
    jpeg_microns_per_pixel: float | None = None
    supervision_ancestry: str = "unknown"
    ancestry_fit_group_ids: tuple[str, ...] = ()

    def validate(self):
        for name in ("scene_id", "source_id", "feature_recipe_id", "extractor_id", "pretraining_id",
                     "normalization_recipe_id", "mask_recipe_id", "coordinate_transform_id", "view_bank_id", "token_layout"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"explicit identity {name} required")
        if not isinstance(self.provenance, tuple) or not self.provenance or not all(isinstance(x, str) and x for x in self.provenance):
            raise ValueError("explicit immutable evidence provenance required")
        if self.patient_id is not None and (not isinstance(self.patient_id, str) or not self.patient_id):
            raise ValueError("unknown patient must be None")
        if not isinstance(self.registration_verified, bool):
            raise ValueError("explicit registration status required")
        if self.jpeg_microns_per_pixel is not None and not (math.isfinite(self.jpeg_microns_per_pixel) and self.jpeg_microns_per_pixel > 0):
            raise ValueError("mpp must be positive or unknown")
        if self.supervision_ancestry not in ("image_only", "fitting_rna", "unknown"):
            raise ValueError("target-RNA evidence ancestry is not lawful query input")
        _ids(self.ancestry_fit_group_ids, len(self.ancestry_fit_group_ids), "ancestry fitting groups")
        if self.supervision_ancestry == "fitting_rna" and not self.ancestry_fit_group_ids:
            raise ValueError("RNA-trained evidence requires explicit ancestral fitting groups")
        if self.supervision_ancestry == "image_only" and self.ancestry_fit_group_ids:
            raise ValueError("image-only ancestry cannot simultaneously declare RNA fitting groups")

    def require_fitting_ancestry(self, fit_group_ids: tuple[str, ...]) -> None:
        """Admit declared provenance; this cannot prove payload integrity by itself."""
        self.validate()
        if self.supervision_ancestry == "unknown":
            raise ValueError("unknown supervision ancestry is not admitted for fitting/query")
        if self.supervision_ancestry == "fitting_rna" and not set(self.ancestry_fit_group_ids).issubset(fit_group_ids):
            raise ValueError("upstream RNA training extends beyond current fitting groups")


@dataclass(frozen=True)
class SceneGeometry:
    source_kind: str
    unit_ids: tuple[str, ...]
    native_ids: tuple[str, ...]
    unit_coordinates: Tensor
    native_coordinates: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    full_domain_id: str
    canonical_C0_id: str
    coordinate_id: str
    coordinate_scale: float = 1.
    areas: Tensor | None = None
    capture: Tensor | None = None
    reference_area_px2: float | None = None
    capture_kind: str = "dimensionless_weight"
    limits: EvidenceLimits = field(default_factory=EvidenceLimits)

    def __post_init__(self):
        for name in ("unit_coordinates", "native_coordinates", "edge_index", "edge_weight"):
            object.__setattr__(self, name, _fixed(getattr(self, name), name, self.limits.max_values))
        if self.areas is not None:
            object.__setattr__(self, "areas", _fixed(self.areas, "areas", self.limits.max_units))
        if self.capture is not None:
            c = self.capture
            if not isinstance(c, Tensor) or c.layout != torch.sparse_coo or not c.is_coalesced() or c.requires_grad or c._nnz() > self.limits.max_capture_nnz:
                raise ValueError("C0 must be fixed coalesced sparse COO within nnz cap")
            object.__setattr__(self, "capture", _fixed(c, "capture", self.limits.max_native * self.limits.max_units))
        self.validate()

    def validate(self, *, full=False):
        return _validate_owned(self, self._validate_full, full=full)

    def _validate_full(self):
        if self.source_kind not in ("native_index", "microdomain"):
            raise ValueError("source_kind must distinguish native indices from tissue microdomains")
        u, i = len(self.unit_ids), len(self.native_ids)
        if not 0 < u <= self.limits.max_units or not 0 < i <= self.limits.max_native:
            raise ValueError("unit/native cap exceeded or empty domain")
        _ids(self.unit_ids, u, "units")
        _ids(self.native_ids, i, "native")
        for name in ("full_domain_id", "canonical_C0_id", "coordinate_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"explicit {name} required")
        if not math.isfinite(self.coordinate_scale) or self.coordinate_scale <= 0:
            raise ValueError("fixed relative coordinate scale must be positive")
        x, y = self.unit_coordinates, self.native_coordinates
        if x.shape != (u, 2) or y.shape != (i, 2) or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("fixed floating unit/native 2D coordinates required")
        for value in (x, y, self.edge_weight):
            if value.requires_grad or value.dtype != x.dtype or value.device != x.device or not bool(torch.isfinite(value).all()):
                raise ValueError("fixed geometry dtype/device/finite mismatch")
        e = self.edge_index
        if e.ndim != 2 or e.shape[0] != 2 or e.dtype != torch.long or e.device != x.device or e.requires_grad or e.shape[1] > self.limits.max_edges:
            raise ValueError("fixed [2,E] int64 edges within cap required")
        if self.edge_weight.shape != (e.shape[1],) or not bool((self.edge_weight > 0).all()):
            raise ValueError("positive edge weights required")
        if not bool((e >= 0).all()) or not bool((e < u).all()) or not bool((e[0] < e[1]).all()) or torch.unique(e[0] * u + e[1]).numel() != e.shape[1]:
            raise ValueError("edges must be unique undirected in-range pairs")
        if bool((torch.bincount(e.reshape(-1), minlength=u) > self.limits.max_degree).any()):
            raise ValueError("geometry degree cap exceeded")
        if self.source_kind == "native_index":
            if self.unit_ids != self.native_ids or not torch.equal(x, y) or self.areas is not None or self.capture is not None or self.reference_area_px2 is not None:
                raise ValueError("native-index evidence cannot pretend to carry atom area/capture mass")
        else:
            a, c = self.areas, self.capture
            if a is None or c is None or self.reference_area_px2 is None or not (math.isfinite(self.reference_area_px2) and self.reference_area_px2 > 0):
                raise ValueError("microdomain route requires explicit area/C0/reference-area convention")
            if a.shape != (u,) or a.requires_grad or a.dtype != x.dtype or a.device != x.device or not bool(torch.isfinite(a).all()) or not bool((a > 0).all()):
                raise ValueError("positive fixed relative microdomain areas required")
            if c.layout != torch.sparse_coo or not c.is_coalesced() or c.shape != (i, u) or c.requires_grad or c.dtype != x.dtype or c.device != x.device or c._nnz() > self.limits.max_capture_nnz:
                raise ValueError("fixed sparse native capture structure mismatch")
            if not bool(torch.isfinite(c.values()).all()) or not bool((c.values() >= 0).all()):
                raise ValueError("nonnegative finite capture values required")
            if self.capture_kind not in ("dimensionless_weight", "probability"):
                raise ValueError("capture convention kind unknown")
            row = a.new_zeros(i).index_add_(0, c.indices()[0], c.values())
            if not bool((row > 0).all()):
                raise ValueError("each native capture row requires positive source support")
            if self.capture_kind == "probability" and not bool((self.coverage <= 1 + 1e-6).all()):
                raise ValueError("probability capture columns must sum <=1")

    @property
    def coverage(self) -> Tensor:
        if self.source_kind != "microdomain":
            raise ValueError("native-index regime has no tissue capture coverage")
        return self.areas.new_zeros(len(self.unit_ids)).index_add(0, self.capture.indices()[1], self.capture.values())

    @property
    def covered_area(self) -> Tensor:
        return (self.coverage * self.areas).sum()

    @property
    def full_weights(self) -> Tensor:
        return self.areas if self.source_kind == "microdomain" else self.unit_coordinates.new_ones(len(self.unit_ids))

    @property
    def capture_weights(self) -> Tensor:
        return self.coverage * self.areas if self.source_kind == "microdomain" else self.full_weights

    def to(self, *, device, dtype: torch.dtype) -> "SceneGeometry":
        """Move only fixed small geometry, never the scene's prefix/pixel payload."""
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("geometry computation requires float32/64")
        if self.unit_coordinates.device == torch.device(device) and self.unit_coordinates.dtype == dtype:
            return self
        return replace(self, unit_coordinates=self.unit_coordinates.to(device=device, dtype=dtype),
                       native_coordinates=self.native_coordinates.to(device=device, dtype=dtype),
                       edge_index=self.edge_index.to(device=device), edge_weight=self.edge_weight.to(device=device, dtype=dtype),
                       areas=None if self.areas is None else self.areas.to(device=device, dtype=dtype),
                       capture=None if self.capture is None else self.capture.to(device=device, dtype=dtype))


@dataclass(frozen=True)
class NativePrefixAux:
    """Original float64 H-only crop statistics, not pixels or atom mass."""
    native_ids: tuple[str, ...]
    weights: Tensor
    geometry: Tensor
    rgb: Tensor

    def __post_init__(self):
        for name in ("weights", "geometry", "rgb"):
            object.__setattr__(self, name, _fixed(getattr(self, name), name, 10_000_000))
        self.validate()

    def validate(self, *, full=False):
        return _validate_owned(self, self._validate_full, full=full)

    def _validate_full(self):
        n = len(self.native_ids)
        _ids(self.native_ids, n, "exact prefix auxiliary IDs")
        for name, shape in (("weights", (n, 196)), ("geometry", (n, 2)), ("rgb", (n, 6))):
            x = getattr(self, name)
            if x.shape != shape or x.dtype != torch.float64 or x.device != self.weights.device or x.requires_grad or not bool(torch.isfinite(x).all()):
                raise ValueError("exact prefix auxiliary shape/float64/device contract required")
        if not bool((self.weights >= 0).all()) or not torch.allclose(self.weights.sum(1), self.weights.new_ones(n), atol=1e-12, rtol=0):
            raise ValueError("original clipped crop weights must have unit row mass")
        if not bool(((self.geometry[:, 1] >= 0) & (self.geometry[:, 1] <= 1)).all()):
            raise ValueError("invalid original crop valid fraction")


@dataclass(frozen=True)
class SceneEvidence:
    mode: str
    values: Tensor
    valid: Tensor
    geometry: SceneGeometry
    identity: EvidenceIdentity
    positions: Tensor | None = None
    halo_values: Tensor | None = None
    halo_valid: Tensor | None = None
    halo_positions: Tensor | None = None
    grid_shape: tuple[int, int] | None = None
    prefix_auxiliary: NativePrefixAux | None = None

    def __post_init__(self):
        cap = self.geometry.limits.max_values
        supplied = [getattr(self, n) for n in ("values", "valid", "positions", "halo_values", "halo_valid", "halo_positions")]
        if sum(x.numel() for x in supplied if isinstance(x, Tensor)) > cap:
            raise ValueError("total evidence storage cap exceeded")
        for name in ("values", "valid", "positions", "halo_values", "halo_valid", "halo_positions"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _fixed(value, name, cap))
        if self.mode == "native_prefix":
            if self.grid_shape is None or len(self.grid_shape) != 2 or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in self.grid_shape):
                raise ValueError("native prefix requires explicit patch grid shape")
            if self.positions is None:
                with torch.inference_mode(False):
                    pos = self.prefix_positions(self.values, self.grid_shape)
                object.__setattr__(self, "positions", pos)
            if self.halo_values is not None and self.halo_positions is None:
                with torch.inference_mode(False):
                    pos = self.prefix_positions(self.halo_values, self.grid_shape)
                object.__setattr__(self, "halo_positions", pos)
        self.validate()

    @staticmethod
    def prefix_positions(values: Tensor, shape: tuple[int, int]) -> Tensor:
        h, w = shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=values.device, dtype=values.dtype),
                               torch.linspace(-1, 1, w, device=values.device, dtype=values.dtype), indexing="ij")
        return torch.cat((values.new_zeros((1, 2)), torch.stack((xx, yy), -1).reshape(-1, 2)), 0)

    @property
    def feature_width(self) -> int:
        return self.values.shape[1] if self.mode == "ordered_patch" else self.values.shape[-1]

    def _validate_values(self, x: Tensor, valid: Tensor, positions: Tensor | None, *, halo: bool):
        g = self.geometry
        u = len(g.unit_ids)
        if x.dtype != g.unit_coordinates.dtype or x.device != g.unit_coordinates.device or x.requires_grad or not bool(torch.isfinite(x).all()):
            raise ValueError("evidence must be fixed finite floating and match geometry")
        if valid is None or valid.dtype != x.dtype or valid.device != x.device or valid.requires_grad or not bool(torch.isfinite(valid).all()) or not bool((valid >= 0).all()):
            raise ValueError("fixed nonnegative floating evidence validity weights required")
        if self.mode == "native_descriptor":
            if halo or x.ndim != 2 or x.shape[0] != u or x.shape[1] < 1 or valid.shape != (u,) or not bool((valid > 0).all()) or positions is not None:
                raise ValueError("native descriptors require [I,F], positive row validity, no pseudo patch positions")
        elif self.mode == "ordered_patch":
            if x.ndim != 4 or x.shape[0] != u or min(x.shape[1:]) < 1 or valid.shape != (u, x.shape[2], x.shape[3]) or positions is not None:
                raise ValueError("ordered pixels require [A,C,H,W] and [A,H,W] validity")
            if x.shape[2] * x.shape[3] > g.limits.max_tokens_per_unit:
                raise ValueError("patch pixel-grid cap exceeded")
            if not bool((valid.sum((1, 2)) > 0).all()) or not bool((x.permute(0, 2, 3, 1)[valid == 0] == 0).all()):
                raise ValueError("every patch needs valid support and zero invalid storage")
        else:
            if x.ndim != 3 or x.shape[0] != u or min(x.shape[1:]) < 1 or valid.shape != x.shape[:2] or x.shape[1] > g.limits.max_tokens_per_unit:
                raise ValueError("ordered tokens require bounded [U,T,F] and [U,T] weights")
            if positions is None or positions.shape not in ((x.shape[1], 2), (u, x.shape[1], 2)) or positions.dtype != x.dtype or positions.device != x.device or positions.requires_grad or not bool(torch.isfinite(positions).all()):
                raise ValueError("ordered token positions required, matching dtype/device")
            if not bool((valid.sum(1) > 0).all()) or not bool((x[valid == 0] == 0).all()):
                raise ValueError("each token unit needs valid support and zero invalid storage")
            if self.mode == "native_prefix":
                if self.identity.token_layout != "cls_then_row_major" or x.shape[1] != 1 + math.prod(self.grid_shape) or not bool((valid[:, 0] > 0).all()):
                    raise ValueError("native prefix must explicitly declare valid CLS plus row-major patch grid")
                expected = self.prefix_positions(x, self.grid_shape)
                if positions.ndim != 2 or not torch.equal(positions, expected):
                    raise ValueError("native prefix positions must match its declared fixed token layout")

    def validate(self, *, full=False):
        return _validate_owned(self, self._validate_full, full=full)

    def _validate_full(self):
        self.geometry.validate(full=True)
        self.identity.validate()
        supplied = [getattr(self, n) for n in ("values", "valid", "positions", "halo_values", "halo_valid", "halo_positions")]
        if sum(x.numel() for x in supplied if isinstance(x, Tensor)) > self.geometry.limits.max_values:
            raise ValueError("total evidence storage cap exceeded")
        if self.mode not in MODES:
            raise ValueError("unknown evidence mode")
        native = self.mode in ("native_descriptor", "native_prefix")
        if native != (self.geometry.source_kind == "native_index"):
            raise ValueError("native descriptors/prefixes cannot be supplied as atom evidence")
        if self.mode == "native_prefix" and self.identity.supervision_ancestry == "fitting_rna":
            raise ValueError("native_prefix route admits original image-only prefixes, not RNA-trained tail activations")
        if self.prefix_auxiliary is not None:
            self.prefix_auxiliary.validate(full=True)
            if self.mode != "native_prefix" or self.prefix_auxiliary.native_ids != self.geometry.native_ids or self.prefix_auxiliary.weights.device != self.values.device:
                raise ValueError("exact auxiliary statistics belong only to the same native prefix rows")
        self._validate_values(self.values, self.valid, self.positions, halo=False)
        if self.halo_values is None:
            if self.halo_valid is not None or self.halo_positions is not None:
                raise ValueError("halo fields require actual supplied halo evidence")
        else:
            self._validate_values(self.halo_values, self.halo_valid, self.halo_positions, halo=True)
            halo_width = self.halo_values.shape[1] if self.mode == "ordered_patch" else self.halo_values.shape[-1]
            if halo_width != self.feature_width:
                raise ValueError("local/halo channel width must match shared encoder")

    def recipe_contract(self) -> dict:
        return dict(mode=self.mode, source_kind=self.geometry.source_kind, feature_width=self.feature_width,
                    value_shape=tuple(self.values.shape[1:]),
                    halo_shape=None if self.halo_values is None else tuple(self.halo_values.shape[1:]),
                    grid_shape=self.grid_shape, feature_recipe_id=self.identity.feature_recipe_id,
                    extractor_id=self.identity.extractor_id, pretraining_id=self.identity.pretraining_id,
                    normalization_recipe_id=self.identity.normalization_recipe_id,
                    mask_recipe_id=self.identity.mask_recipe_id, view_bank_id=self.identity.view_bank_id,
                    exact_prefix_auxiliary=self.prefix_auxiliary is not None,
                    token_layout=self.identity.token_layout, has_halo=self.halo_values is not None)


@dataclass(frozen=True)
class EvidenceScaler:
    mode: str
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    fit_scene_ids: tuple[str, ...]
    fit_source_ids: tuple[str, ...]
    feature_recipe_id: str
    normalization_recipe_id: str
    scaler_id: str
    fit_group_ids: tuple[str, ...] = ()
    definition: str = "fitting_local_validity_weighted_channel_moments"
    recipe_contract: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if self.mode not in MODES or not self.mean or len(self.mean) != len(self.scale) or not all(math.isfinite(x) for x in self.mean) or not all(math.isfinite(x) and x > 0 for x in self.scale):
            raise ValueError("invalid scaler mode/channel moments")
        _ids(self.fit_scene_ids, len(self.fit_scene_ids), "scaler scenes")
        _ids(self.fit_source_ids, len(self.fit_source_ids), "scaler sources")
        _ids(self.fit_group_ids, len(self.fit_group_ids), "scaler fitting groups")
        if not self.fit_scene_ids or not self.fit_source_ids or not self.feature_recipe_id or not self.normalization_recipe_id or not self.scaler_id or self.definition not in ("fitting_local_validity_weighted_channel_moments", "fixed_identity"):
            raise ValueError("scaler fitting identity/definition required")
        if self.definition == "fixed_identity" and (any(x != 0 for x in self.mean) or any(x != 1 for x in self.scale)):
            raise ValueError("identity normalization must have exactly zero/one moments")
        if not isinstance(self.recipe_contract, tuple) or not self.recipe_contract or len(dict(self.recipe_contract)) != len(self.recipe_contract):
            raise ValueError("complete immutable evidence recipe contract required")

    @classmethod
    def fit(cls, scenes: Sequence[SceneEvidence], *, fit_scene_ids: tuple[str, ...], scaler_id: str,
            min_scale: float = 1e-8, fit_group_ids: tuple[str, ...] = (), chunk_units: int = 8) -> "EvidenceScaler":
        if not scenes or not math.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("nonempty fitting evidence/positive scale floor required")
        if isinstance(chunk_units, bool) or not isinstance(chunk_units, int) or chunk_units < 1:
            raise ValueError("positive scaler chunk budget required")
        actual_ids = tuple(s.identity.scene_id for s in scenes)
        if actual_ids != fit_scene_ids:
            raise ValueError("explicit ordered fitting membership must match supplied scenes")
        contract = scenes[0].recipe_contract()
        total, mean, m2 = 0., None, None
        for scene in scenes:
            scene.validate()
            scene.identity.require_fitting_ancestry(fit_group_ids)
            if scene.recipe_contract() != contract:
                raise ValueError("scaler fitting scenes require identical evidence recipe")
            for start in range(0, scene.values.shape[0], chunk_units):
                x = scene.values[start:start + chunk_units].detach().to(device="cpu", dtype=torch.float64)
                if scene.mode == "ordered_patch":
                    x = x.permute(0, 2, 3, 1)
                x = x.reshape(-1, scene.feature_width)
                w = scene.valid[start:start + chunk_units].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
                mass = float(w.sum())
                bm = (w[:, None] * x).sum(0) / mass
                bv = (w[:, None] * (x - bm).square()).sum(0)
                if not math.isfinite(mass) or not bool(torch.isfinite(bv).all()) or not bool(torch.isfinite(bm).all()):
                    raise FloatingPointError("nonfinite fitting channel moments")
                if mean is None:
                    total, mean, m2 = mass, bm, bv
                else:
                    delta = bm - mean
                    m2 = m2 + bv + delta.square() * total * mass / (total + mass)
                    mean = mean + delta * mass / (total + mass)
                    total += mass
        scale = (m2 / total).sqrt().clamp_min(min_scale)
        return cls(scenes[0].mode, tuple(mean.tolist()), tuple(scale.tolist()), fit_scene_ids,
                   tuple(dict.fromkeys(s.identity.source_id for s in scenes)),
                   scenes[0].identity.feature_recipe_id, scenes[0].identity.normalization_recipe_id, scaler_id,
                   fit_group_ids, recipe_contract=tuple(sorted(contract.items())))

    def transform(self, scene: SceneEvidence, *, halo: bool = False) -> Tensor:
        scene.validate()
        self.validate_contract(scene)
        x = scene.halo_values if halo else scene.values
        valid = scene.halo_valid if halo else scene.valid
        if x is None:
            raise ValueError("requested halo is absent")
        return self.normalize_values(x, valid)

    def validate_contract(self, scene: SceneEvidence) -> None:
        scene.identity.require_fitting_ancestry(self.fit_group_ids)
        if scene.mode != self.mode or scene.feature_width != len(self.mean) or scene.identity.feature_recipe_id != self.feature_recipe_id or scene.identity.normalization_recipe_id != self.normalization_recipe_id:
            raise ValueError("scaler/evidence recipe mismatch")
        if scene.recipe_contract() != dict(self.recipe_contract):
            raise ValueError("fitted extractor/pretraining/mask/view/layout contract changed")

    def normalize_values(self, x: Tensor, valid: Tensor) -> Tensor:
        """Normalize a validated fixed chunk on its computation device."""
        if x.requires_grad or valid.requires_grad or x.device != valid.device or x.dtype != valid.dtype:
            raise ValueError("normalization chunks must be fixed on one device/dtype")
        if self.mode == "ordered_patch":
            mean, scale, mask = x.new_tensor(self.mean)[None, :, None, None], x.new_tensor(self.scale)[None, :, None, None], valid[:, None] > 0
        else:
            mean, scale, mask = x.new_tensor(self.mean), x.new_tensor(self.scale), valid[..., None] > 0
        return torch.where(mask, (x - mean) / scale, torch.zeros_like(x))

    @classmethod
    def identity(cls, scenes: Sequence[SceneEvidence], *, fit_scene_ids: tuple[str, ...],
                 scaler_id: str, fit_group_ids: tuple[str, ...] = ()) -> "EvidenceScaler":
        """Explicit no-additional-scaling choice; not mislabeled as fitted moments."""
        if not scenes or tuple(s.identity.scene_id for s in scenes) != fit_scene_ids:
            raise ValueError("explicit fitting membership required for identity preprocessing state")
        contract = scenes[0].recipe_contract()
        for scene in scenes:
            scene.validate()
            scene.identity.require_fitting_ancestry(fit_group_ids)
            if scene.recipe_contract() != contract:
                raise ValueError("identity normalization requires a common evidence recipe")
        return cls(scenes[0].mode, (0.,) * scenes[0].feature_width, (1.,) * scenes[0].feature_width,
                   fit_scene_ids, tuple(dict.fromkeys(s.identity.source_id for s in scenes)),
                   scenes[0].identity.feature_recipe_id, scenes[0].identity.normalization_recipe_id,
                   scaler_id, fit_group_ids, "fixed_identity", tuple(sorted(contract.items())))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "EvidenceScaler":
        value = dict(value)
        for key in ("mean", "scale", "fit_scene_ids", "fit_source_ids", "fit_group_ids"):
            value[key] = tuple(value[key])
        value["recipe_contract"] = tuple((k, tuple(v) if k in ("grid_shape", "value_shape", "halo_shape") and v is not None else v)
                                         for k, v in value["recipe_contract"])
        return cls(**value)


def assemble_native_prefix_evidence(*, local_prefix: Tensor, geometry: SceneGeometry,
                                    identity: EvidenceIdentity, grid_shape: tuple[int, int],
                                    context_prefix: Tensor | None = None,
                                    local_patch_weights: Tensor | None = None,
                                    side_features: Tensor | None = None,
                                    side_feature_names: tuple[str, ...] = (),
                                    exact_prefix_auxiliary: NativePrefixAux | None = None) -> SceneEvidence:
    """Pure supplied-tensor adapter, with no bank/file loading or integrity claim.

    Prefix tokens are present even if their original padded crop intersects little
    tissue. Local clipped-footprint weights are explicit feature channels, NOT
    atom area or token-presence masks. Context weight is unknown (value/known=0).
    Side channels must have independently established H/geometry-only provenance.
    The recipe ID records this assembly and the ordered side-channel names.
    """
    geometry.validate()
    identity.validate()
    if not isinstance(grid_shape, tuple) or len(grid_shape) != 2 or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in grid_shape):
        raise ValueError("explicit positive prefix grid dimensions required")
    if geometry.source_kind != "native_index" or identity.token_layout != "cls_then_row_major":
        raise ValueError("native prefix assembly requires native-index CLS/row-major identities")
    if local_prefix.ndim != 3 or local_prefix.shape[0] != len(geometry.unit_ids) or local_prefix.shape[1] != 1 + math.prod(grid_shape):
        raise ValueError("actual supplied prefix shape must match explicit unit/grid identities")
    u, t, f = local_prefix.shape
    base = geometry.unit_coordinates
    for value in (local_prefix, context_prefix, local_patch_weights, side_features):
        if value is not None and (value.requires_grad or value.dtype != base.dtype or value.device != base.device or not bool(torch.isfinite(value).all())):
            raise ValueError("prefix assembly inputs must be fixed finite and match geometry")
    if context_prefix is not None and context_prefix.shape != local_prefix.shape:
        raise ValueError("local/context prefix shape mismatch")
    if local_patch_weights is not None and (local_patch_weights.shape != (u, t - 1) or not bool((local_patch_weights >= 0).all())):
        raise ValueError("local patch weights require nonnegative [native,patches]")
    p = 0 if side_features is None else side_features.shape[-1]
    if side_features is not None and (side_features.ndim != 2 or side_features.shape[0] != u):
        raise ValueError("side features require fixed [native,channels]")
    _ids(side_feature_names, p, "side feature names")
    if u * t * (f + 2 + p) * (1 + (context_prefix is not None)) > geometry.limits.max_values:
        raise ValueError("assembled prefix exceeds explicit storage budget")
    weight = local_prefix.new_zeros((u, t, 1))
    known = torch.zeros_like(weight)
    if local_patch_weights is not None:
        weight[:, 1:, 0] = local_patch_weights
        known[:, 1:, 0] = 1
    side = local_prefix.new_empty((u, t, 0)) if side_features is None else side_features[:, None].expand(-1, t, -1)
    local = torch.cat((local_prefix, weight, known, side), -1)
    context = None if context_prefix is None else torch.cat((context_prefix, torch.zeros_like(weight), torch.zeros_like(known), side), -1)
    recipe_suffix = ":native_prefix_aux_v1:local_weights=" + ("present:" if local_patch_weights is not None else "absent:") + ",".join(side_feature_names)
    qualified = replace(identity, feature_recipe_id=identity.feature_recipe_id + recipe_suffix,
                        provenance=identity.provenance + ("native_prefix_aux_v1:local_weight_and_known;context_weight_unknown;side=" + ",".join(side_feature_names),))
    return SceneEvidence("native_prefix", local, local.new_ones((u, t)), geometry, qualified,
                         halo_values=context, halo_valid=None if context is None else context.new_ones((u, t)),
                         grid_shape=grid_shape, prefix_auxiliary=exact_prefix_auxiliary)
