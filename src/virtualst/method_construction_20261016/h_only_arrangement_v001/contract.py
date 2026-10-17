"""Typed H-only sections and fitting-only oriented count-product observations.

Source groups, sections and optional patient IDs remain separate identities.
RNA-blind provenance is a checked caller declaration, not proof of raw origin.
No deployment image object contains a count, observation mask or provider.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json

import numpy as np

MAX_EXACT_COUNT = 2 ** 53
GRAPH_RULE = 'declared_h_only_undirected_graph_v001'


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(name + ' must be an exact nonempty trimmed identity')
    return value


def _ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(name + ' must be an ordered identity sequence')
    result = tuple(_text(v, name) for v in values)
    if len(set(result)) != len(result):
        raise ValueError(name + ' must contain unique exact IDs')
    return result


def _ro(value, dtype=None):
    value = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _array_hash(value):
    value = np.ascontiguousarray(value)
    return _hash({'shape': value.shape, 'dtype': value.dtype.str,
                  'sha256': sha256(value.tobytes()).hexdigest()})


def _capture(obj, names):
    return names, tuple(getattr(obj, name) for name in names)


def _check_binding(obj, binding, name):
    if any(getattr(obj, key) is not value for key, value in zip(*binding)):
        raise ValueError(name + ' field replaced after immutable binding')


@dataclass(frozen=True, slots=True)
class Quartet:
    """Ordered native locations (i,j) and genes (g,h), all within one section."""
    i: str
    j: str
    g: str
    h: str
    identity: str = field(init=False, compare=False)

    def __post_init__(self):
        for name in ('i', 'j', 'g', 'h'):
            _text(getattr(self, name), name)
        if self.i == self.j or self.g == self.h:
            raise ValueError('Quartets require distinct locations and distinct genes')
        object.__setattr__(self, 'identity', _hash({'schema': 'arrangement_quartet.v001',
            'i': self.i, 'j': self.j, 'g': self.g, 'h': self.h}))

    @property
    def location_ids(self):
        return self.i, self.j

    @property
    def gene_ids(self):
        return self.g, self.h


@dataclass(frozen=True, slots=True)
class InputAncestry:
    """Declared fitting input; this does not turn a source into a patient."""
    input_id: str
    source_group: str
    role: str = 'fitting'
    modality: str = 'h_only'

    def __post_init__(self):
        _text(self.input_id, 'input_id'); _text(self.source_group, 'source_group')
        if self.role != 'fitting' or self.modality not in ('h_only', 'training_truth'):
            raise ValueError('Fitting H-only or fitting full-truth ancestry required')


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class HOnlySection:
    support_ids: tuple[str, ...]
    native_xy: np.ndarray = field(repr=False)
    gene_ids: tuple[str, ...]
    features: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)
    feature_producer_id: str
    input_identity: str
    source_group: str
    section_id: str
    assay: str
    patient_id: str | None = None
    graph_rule: str = GRAPH_RULE
    rna_blind: bool = True
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        supports, genes = _ids(self.support_ids, 'support_ids'), _ids(self.gene_ids, 'gene_ids')
        if not supports or not genes:
            raise ValueError('A native section requires nonempty support and gene catalogues')
        for name in ('feature_producer_id', 'input_identity', 'source_group', 'section_id', 'assay', 'graph_rule'):
            _text(getattr(self, name), name)
        if self.patient_id is not None:
            _text(self.patient_id, 'patient_id')
        if self.rna_blind is not True:
            raise ValueError('Declared H-only features and graph required')
        xy = np.asarray(self.native_xy)
        if (xy.dtype.kind not in 'iu' or xy.shape != (len(supports), 2)
                or np.any(xy > np.iinfo(np.int64).max)):
            raise ValueError('Exact support-aligned integer native coordinates required')
        xy = _ro(xy, np.int64)
        if len({tuple(row) for row in xy}) != len(supports):
            raise ValueError('Native support coordinates must be unique')
        H = np.asarray(self.features)
        if (H.dtype.kind not in 'iuf' or H.ndim != 2 or H.shape[0] != len(supports)
                or H.shape[1] < 1 or not np.isfinite(H).all()):
            raise ValueError('Finite real H-only n-support by D feature array required')
        H = _ro(H, np.float64)
        edges = np.asarray(self.edges)
        if edges.size == 0 and edges.shape == (0,):
            # Empty tuple is the explicit no-edge graph; arbitrary wrong empty
            # matrix shapes still fail below.
            edges = np.empty((0, 2), dtype=np.int64)
        if (edges.dtype.kind not in 'iu' or edges.ndim != 2 or edges.shape[1:] != (2,)
                or np.any(edges < 0) or np.any(edges >= len(supports))):
            raise ValueError('Graph edges must be integer native row-index pairs')
        edge_rows = tuple(tuple(sorted((int(a), int(b)))) for a, b in edges)
        if any(a == b for a, b in edge_rows) or len(set(edge_rows)) != len(edge_rows):
            raise ValueError('Undirected graph requires unique edges and no explicit self edges')
        edges = _ro(np.asarray(sorted(edge_rows), dtype=np.int64).reshape(-1, 2))
        object.__setattr__(self, 'support_ids', supports); object.__setattr__(self, 'gene_ids', genes)
        object.__setattr__(self, 'native_xy', xy); object.__setattr__(self, 'features', H)
        object.__setattr__(self, 'edges', edges)
        object.__setattr__(self, 'identity', _hash({'schema': 'arrangement_h_only_section.v001',
            'support_ids': supports, 'native_xy': _array_hash(xy), 'gene_ids': genes,
            'features': _array_hash(H), 'edges': _array_hash(edges),
            **{name: getattr(self, name) for name in ('feature_producer_id', 'input_identity',
                'source_group', 'section_id', 'assay', 'patient_id', 'graph_rule', 'rna_blind')}}))
        names = ('support_ids', 'native_xy', 'gene_ids', 'features', 'edges', 'feature_producer_id',
                 'input_identity', 'source_group', 'section_id', 'assay', 'patient_id', 'graph_rule',
                 'rna_blind', 'identity')
        object.__setattr__(self, '_binding', _capture(self, names))

    def validate_binding(self):
        _check_binding(self, self._binding, 'H-only section')

    @property
    def n_supports(self):
        return len(self.support_ids)

    @property
    def n_genes(self):
        return len(self.gene_ids)


@dataclass(frozen=True, slots=True, eq=False)
class TrainingSection:
    image: HOnlySection
    counts: np.ndarray = field(repr=False)
    observed: np.ndarray = field(repr=False)
    quartets: tuple[Quartet, ...]
    input_ancestry: tuple[InputAncestry, ...]
    role: str = 'fitting'
    count_units: str = 'raw_native_integer_counts'
    count_transform: str = 'none'
    quartet_indices: np.ndarray = field(init=False, repr=False)
    eligible: np.ndarray = field(init=False, repr=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _ancestry_binding: tuple = field(init=False, repr=False)
    _quartet_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.image) is not HOnlySection or self.role != 'fitting':
            raise ValueError('Typed H-only section and fitting-only training role required')
        if self.count_units != 'raw_native_integer_counts' or self.count_transform != 'none':
            raise ValueError('Products require declared raw native integer counts with no transformation')
        self.image.validate_binding()
        shape = (self.image.n_supports, self.image.n_genes)
        counts, observed = np.asarray(self.counts), np.asarray(self.observed)
        if counts.dtype.kind not in 'iuf' or counts.shape != shape:
            raise ValueError('Raw count matrix must retain the original support/gene catalogue')
        if observed.dtype != np.bool_ or observed.shape != shape:
            raise ValueError('Explicit boolean observation mask must match every raw count entry')
        finite = np.isfinite(counts)
        if (np.isinf(counts).any() or np.any(observed & ~finite) or np.any(counts[finite] < 0)
                or np.any(counts[finite] > MAX_EXACT_COUNT)):
            raise ValueError('Observed entries need finite nonnegative counts; unknown NaN requires mask=False')
        counts = np.asarray(counts, dtype=np.float64)
        if np.any(counts[finite] != np.floor(counts[finite])):
            raise ValueError('Finite raw counts must be exactly represented integer values')
        counts, observed = _ro(counts), _ro(observed)
        quartets = tuple(self.quartets)
        if any(type(q) is not Quartet for q in quartets) or len(set(quartets)) != len(quartets):
            raise ValueError('Declared quartet identities/orientations must be unique and typed')
        positions = {v: i for i, v in enumerate(self.image.support_ids)}
        genes = {v: i for i, v in enumerate(self.image.gene_ids)}
        try:
            indices = np.asarray([(positions[q.i], positions[q.j], genes[q.g], genes[q.h])
                                  for q in quartets], dtype=np.int64).reshape(-1, 4)
        except KeyError as exc:
            raise ValueError('Every quartet ID must belong to its exact section and gene catalogue') from exc
        i, j, g, h = indices.T
        eligible = observed[i, g] & observed[j, h] & observed[i, h] & observed[j, g]
        ancestry = tuple(self.input_ancestry)
        if (not ancestry or any(type(a) is not InputAncestry for a in ancestry)
                or len({a.input_id for a in ancestry}) != len(ancestry)
                or any(a.source_group != self.image.source_group or a.role != 'fitting' for a in ancestry)
                or {a.modality for a in ancestry} != {'h_only', 'training_truth'}
                or not any(a.input_id == self.image.input_identity and a.modality == 'h_only' for a in ancestry)):
            raise ValueError('Unique source-matched fitting H/input-identity and training-truth ancestry required')
        object.__setattr__(self, 'counts', counts); object.__setattr__(self, 'observed', observed)
        object.__setattr__(self, 'quartets', quartets); object.__setattr__(self, 'input_ancestry', ancestry)
        object.__setattr__(self, 'quartet_indices', _ro(indices)); object.__setattr__(self, 'eligible', _ro(eligible))
        object.__setattr__(self, 'identity', _hash({'schema': 'arrangement_training_section.v001',
            'image': self.image.identity, 'counts': _array_hash(counts), 'observed': _array_hash(observed),
            'quartets': [q.identity for q in quartets], 'eligible': _array_hash(eligible),
            'input_ancestry': [asdict(a) for a in ancestry], 'role': self.role,
            'count_units': self.count_units, 'count_transform': self.count_transform}))
        names = ('image', 'counts', 'observed', 'quartets', 'input_ancestry', 'role',
                 'count_units', 'count_transform', 'quartet_indices', 'eligible', 'identity')
        object.__setattr__(self, '_binding', _capture(self, names))
        object.__setattr__(self, '_ancestry_binding', tuple((a, a.input_id, a.source_group, a.role, a.modality) for a in ancestry))
        object.__setattr__(self, '_quartet_binding', tuple((q, q.i, q.j, q.g, q.h, q.identity) for q in quartets))

    @property
    def source_group(self):
        return self.image.source_group

    @property
    def section_id(self):
        return self.image.section_id

    @property
    def n_eligible(self):
        return int(np.count_nonzero(self.eligible))

    def validate_binding(self):
        _check_binding(self, self._binding, 'Training section')
        self.image.validate_binding()
        if any((a.input_id, a.source_group, a.role, a.modality) != (i, s, r, m)
               for a, i, s, r, m in self._ancestry_binding):
            raise ValueError('Training input ancestry changed after binding')
        if any((q.i, q.j, q.g, q.h, q.identity) != (i, j, g, h, identity)
               for q, i, j, g, h, identity in self._quartet_binding):
            raise ValueError('Oriented quartet changed after binding')

    def products(self):
        """Original Q-length A/B; ineligible rows remain NaN, known zeros stay zero."""
        self.validate_binding()
        A = np.full(len(self.quartets), np.nan); B = A.copy()
        i, j, g, h = self.quartet_indices[self.eligible].T
        # Index only the complete observed cells: unknown placeholders never
        # enter products, sums or an inferred zero-information label.
        A[self.eligible] = self.counts[i, g] * self.counts[j, h]
        B[self.eligible] = self.counts[i, h] * self.counts[j, g]
        return _ro(A), _ro(B)


def validate_training_sections(records, *, allowed_fit_sources, held_sources, evidence_kind):
    allowed, held = _ids(allowed_fit_sources, 'allowed_fit_sources'), _ids(held_sources, 'held_sources')
    if not allowed or set(allowed) & set(held) or evidence_kind not in ('constructed', 'scientific'):
        raise ValueError('Explicit disjoint fitting/held source boundary and evidence kind required')
    records = tuple(records)
    if not records or any(type(r) is not TrainingSection for r in records):
        raise ValueError('Original typed fitting sections are required, including no-eligible sections')
    for record in records:
        record.validate_binding()
    keys = [(r.source_group, r.section_id) for r in records]
    if len(set(keys)) != len(keys) or {r.source_group for r in records} != set(allowed):
        raise ValueError('Unique original sections must cover exactly all declared fitting sources')
    first = records[0].image
    if any((r.image.gene_ids, r.image.feature_producer_id, r.image.features.shape[1],
            r.image.assay, r.image.graph_rule) != (first.gene_ids, first.feature_producer_id,
            first.features.shape[1], first.assay, first.graph_rule) for r in records):
        raise ValueError('Fitting sections require common gene order, H producer/width, assay and graph rule')
    ancestry = {}
    for record in records:
        for a in record.input_ancestry:
            if a.source_group not in allowed or a.source_group in held:
                raise ValueError('Held/non-fitting input ancestry is forbidden')
            if a.input_id in ancestry and ancestry[a.input_id] != a:
                raise ValueError('Repeated ancestry IDs must have identical declared origins')
            ancestry[a.input_id] = a
    return tuple(sorted(records, key=lambda r: (r.source_group, r.section_id)))
