"""Typed, immutable inputs for the D198 two-round native endpoint protocol.

The context contains geometry and RNA-blind PCA8 H only.  Sparse count objects
have no provider, arbitrary-ID reader, or full-field state.  Provenance strings
bind local objects; they do not prove upstream data provenance or event order.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from numbers import Integral
from typing import Callable

import numpy as np

from ..query_sampling_v001.geometry import CompiledDesign, UnavailableDesignError
from ..query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from ..query_sampling_v001.packet import active_support_ids


PROTOCOL_RULE = "uniform-pilot-rna-conditional-second-edge-symmetric-activepad-Bmin4-finalS-rb-v002"
MAX_EXACT_COUNT = 2 ** 53


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be an exact nonempty trimmed string")
    return value


def _ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an ordered native ID sequence")
    try:
        values = tuple(_text(v, name) for v in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an ordered native ID sequence") from exc
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")
    return values


def _native_ids(values):
    values = _ids(values, "endpoint_ids")
    for value in values:
        try:
            xy = tuple(int(v) for v in value.split("x"))
        except ValueError as exc:
            raise ValueError("endpoint_ids must be exact native integer coordinate IDs") from exc
        if len(xy) != 2 or value != f"{xy[0]}x{xy[1]}":
            raise ValueError("endpoint_ids must be exact native integer coordinate IDs")
    return values


def _ro(values, dtype=np.float64):
    """Copy to an immutable bytes owner, preventing writeability re-enabling."""
    values = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _index(value, size, name="pilot_index"):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an exact integer")
    value = int(value)
    if not 0 <= value < size:
        raise ValueError(f"{name} outside original edge bank")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class AdaptiveCounts:
    geometry_fingerprint: str
    endpoint_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    counts: np.ndarray = field(repr=False)
    context_identity: str
    request_identity: str
    stage: str
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("geometry_fingerprint", "context_identity", "request_identity"):
            _text(getattr(self, name), name)
        endpoints = _native_ids(self.endpoint_ids)
        genes = _ids(self.gene_ids, "gene_ids")
        if genes != SIX_GENE_IDS:
            raise ValueError("exact ordered original six-gene schema required")
        if self.stage not in ("pilot", "final"):
            raise ValueError("stage must be 'pilot' or 'final'")
        if (self.stage == "pilot" and len(endpoints) != 2) or len(endpoints) > 4:
            raise ValueError("pilot needs two rows; final permits at most four rows")
        original = np.asarray(self.counts)
        if original.dtype.kind not in "iuf" or np.iscomplexobj(original):
            raise ValueError("counts must be real numeric integer-valued entries")
        if original.shape != (len(endpoints), 6):
            raise ValueError("counts must have one ordered six-gene row per endpoint")
        # Count representation is declared explicitly: every stored integer is
        # exactly representable in float64.  Exceeding it is a data failure,
        # never a clipped/rounded count or scientific zero.
        if (not np.isfinite(original).all() or np.any(original < 0)
                or np.any(original > MAX_EXACT_COUNT)):
            raise ValueError("counts outside finite nonnegative exact-float64 integer representation")
        counts = np.asarray(original, dtype=np.float64)
        if np.any(counts != np.floor(counts)):
            raise ValueError("counts must be integer-valued")
        counts = _ro(counts)
        object.__setattr__(self, "endpoint_ids", endpoints)
        object.__setattr__(self, "gene_ids", genes)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "identity", _hash({
            "schema": "virtualst.adaptive_counts.v002", "geometry": self.geometry_fingerprint,
            "endpoint_ids": endpoints, "gene_ids": genes, "context": self.context_identity,
            "request": self.request_identity, "stage": self.stage,
            "counts_sha256": sha256(counts.tobytes()).hexdigest()}))
        object.__setattr__(self, "_binding", (self.geometry_fingerprint, self.endpoint_ids,
            self.gene_ids, self.counts, self.context_identity, self.request_identity, self.stage, self.identity))

    def validate_binding(self):
        names = ("geometry_fingerprint", "endpoint_ids", "gene_ids", "counts", "context_identity",
                 "request_identity", "stage", "identity")
        if any(getattr(self, name) is not value for name, value in zip(names, self._binding)):
            raise ValueError("sparse count field was replaced after immutable binding")


_BASE_OBJECTS = ("support_ids", "native_grid_xy", "edges", "edge_ids")
_BASE_SCALARS = ("query_id", "source_group", "geometry_input_id", "tile_origin", "tile_key",
                 "n_edges", "fingerprint")
_H_OBJECTS = ("support_ids", "features")
_H_SCALARS = ("geometry_fingerprint", "feature_identity", "input_identity", "rna_blind", "identity")


@dataclass(frozen=True, slots=True, eq=False)
class PreparedContext:
    """An explicit checked snapshot; no global object-ID or RNA-derived cache.

    Native geometry is recompiled and H copied once at preparation.  Use-time
    checks compare captured field identities/scalars, avoiding a full-law hash
    per request.  Deliberate arbitrary private memory attacks are out of scope.
    """
    design: CompiledDesign
    image_context: HOnlyQueryContext
    identity: str = field(init=False)
    active_endpoint_ids: tuple[str, ...] = field(init=False)
    support_budget: int = field(init=False)
    is_census: bool = field(init=False)
    _snapshots: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.design) is not CompiledDesign or type(self.image_context) is not HOnlyQueryContext:
            raise TypeError("original CompiledDesign and HOnlyQueryContext required")
        supplied, source_h = self.design, self.image_context
        design = replace(supplied)
        if (design.fingerprint != supplied.fingerprint or design.edge_ids != supplied.edge_ids
                or design.n_edges != supplied.n_edges or not np.array_equal(design.edges, supplied.edges)):
            raise ValueError("native geometry changed behind its compiled identity")
        image = replace(source_h)
        if (image.identity != source_h.identity or image.geometry_fingerprint != design.fingerprint
                or image.support_ids != design.support_ids
                or image.features.shape != (len(design.support_ids), 8)):
            raise ValueError("PCA8 H must match exact native geometry, order and frozen identity")
        active = active_support_ids(design)
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "image_context", image)
        object.__setattr__(self, "active_endpoint_ids", active)
        object.__setattr__(self, "support_budget", min(4, len(active)))
        object.__setattr__(self, "is_census", bool(design.n_edges and len(active) <= 4))
        object.__setattr__(self, "identity", _hash({"schema": "virtualst.prepared_adaptive_context.v002",
            "geometry": design.fingerprint, "H": image.identity, "rule": PROTOCOL_RULE,
            "active_endpoint_ids": active, "B": min(4, len(active))}))
        object.__setattr__(self, "_snapshots", (
            (design, _BASE_OBJECTS, tuple(getattr(design, n) for n in _BASE_OBJECTS),
             _BASE_SCALARS, tuple(getattr(design, n) for n in _BASE_SCALARS)),
            (image, _H_OBJECTS, tuple(getattr(image, n) for n in _H_OBJECTS),
             _H_SCALARS, tuple(getattr(image, n) for n in _H_SCALARS)),
            (self, (), (), ("identity", "active_endpoint_ids", "support_budget", "is_census"),
             (self.identity, self.active_endpoint_ids, self.support_budget, self.is_census))))

    @property
    def active_support_ids(self):
        return self.active_endpoint_ids

    def validate_binding(self):
        if self.design is not self._snapshots[0][0] or self.image_context is not self._snapshots[1][0]:
            raise ValueError("prepared geometry/H object was replaced after binding")
        for obj, names, objects, scalar_names, scalars in self._snapshots:
            if (any(getattr(obj, n) is not v for n, v in zip(names, objects))
                    or any(getattr(obj, n) != v for n, v in zip(scalar_names, scalars))):
                raise ValueError("prepared geometry/H field was replaced after binding")


ConditionalPolicy = Callable[[int, AdaptiveCounts], np.ndarray]


def validate_counts(prepared, observation, *, stage, pilot_index=None):
    """Check exact stage, catalogue, gene order and H/geometry binding at use."""
    if type(prepared) is not PreparedContext or type(observation) is not AdaptiveCounts:
        raise TypeError("PreparedContext and AdaptiveCounts required")
    prepared.validate_binding()
    observation.validate_binding()
    if not prepared.design.available:
        raise UnavailableDesignError("edge-empty original query is unavailable")
    if (observation.geometry_fingerprint != prepared.design.fingerprint
            or observation.context_identity != prepared.identity or observation.stage != stage
            or observation.gene_ids != SIX_GENE_IDS):
        raise ValueError("count stage or exact geometry/H/gene binding differs")
    if not set(observation.endpoint_ids).issubset(prepared.active_endpoint_ids):
        raise ValueError("assayed endpoints must be original active native IDs")
    if stage == "pilot":
        pilot_index = _index(pilot_index, prepared.design.n_edges)
        if observation.endpoint_ids != prepared.design.edge_ids[pilot_index]:
            raise ValueError("pilot rows must follow the exact ordered original edge IDs")
    elif stage == "final":
        if len(observation.endpoint_ids) != prepared.support_budget:
            raise ValueError("final observation must contain exactly B distinct active endpoints")
    else:
        raise ValueError("unknown count validation stage")
    return observation
