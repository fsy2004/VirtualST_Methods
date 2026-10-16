"""Train-only bounded features for the RNA-adaptive contrast policy.

Full native counts occur only in typed fitting records.  Deployment compilers
accept exactly one typed pilot and RNA-blind PCA8 H.  Provenance declarations
bind local objects; they cannot establish an upstream measurement's origin.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
import zipfile

import numpy as np

from ..query_sampling_v001.geometry import CompiledDesign
from ..query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from ..query_sampling_v001.learning import InputAncestry
from .contract import (AdaptiveCounts, MAX_EXACT_COUNT, PreparedContext,
                       validate_counts)

DIMENSION = 260
FEATURE_SCHEMA = 'pilot-contrast260-v002'
_SCHEMA = 'virtualst.query_adaptive_v002.feature_scaler.v1'
_WEIGHT_POLICY = 'source_equal_ROI_uniform_original_eligible_edge_uniform'
H_NAMES = tuple(f'mean_PC{k + 1}' for k in range(8)) + tuple(
    f'absdiff_PC{k + 1}' for k in range(8))
RNA_NAMES = tuple(f'log1p_sum_{g}' for g in SIX_GENE_IDS) + tuple(
    f'log1p_absdiff_{g}' for g in SIX_GENE_IDS) + ('log1p_raw_edge_t',)
GEOMETRY_NAMES = ('shared_endpoint', 'midpoint_row_distance_over3',
                  'midpoint_column_distance_over3', 'same_orientation',
                  'active_endpoints_over16', 'original_edges_over24')
FEATURE_NAMES = (('intercept',) + tuple('pilot_H_' + n for n in H_NAMES)
    + tuple('candidate_H_' + n for n in H_NAMES) + GEOMETRY_NAMES
    + tuple('pilot_RNA_' + n for n in RNA_NAMES)
    + tuple('candidate_H_' + h + '_by_pilot_RNA_' + r for h in H_NAMES for r in RNA_NAMES))


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(name + ' must be an exact nonempty identity')
    return value


def _texts(value, name, *, nonempty=True):
    if isinstance(value, (str, bytes)):
        raise ValueError(name + ' must be an identity sequence')
    values = tuple(value)
    if (nonempty and not values) or len(set(values)) != len(values):
        raise ValueError(name + ' must contain unique identities')
    return tuple(_text(v, name) for v in values)


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _hash(value):
    return sha256(json.dumps(_plain(value), sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _ro(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _array_hash(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    return _hash({'shape': array.shape, 'dtype': array.dtype.str,
                  'sha256': sha256(array.tobytes()).hexdigest()})


def _source_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _counts(value, n_rows):
    array = np.asarray(value)
    if (array.dtype.kind not in 'iuf' or array.shape != (n_rows, 6)
            or not np.isfinite(array).all() or np.any(array < 0)
            or np.any(array > MAX_EXACT_COUNT)):
        raise ValueError('Finite nonnegative exact-integer support-aligned six-gene counts required')
    array = np.asarray(array, dtype=np.float64)
    if np.any(array != np.floor(array)):
        raise ValueError('Raw native counts must be integer-valued')
    return array


def _observed_mask(value, n_rows):
    mask = np.ones((n_rows, 6), dtype=bool) if value is None else np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (n_rows, 6):
        raise ValueError('observed must be an explicit boolean support-aligned six-gene mask')
    return np.frombuffer(np.ascontiguousarray(mask).tobytes(), dtype=np.bool_).reshape(mask.shape)


def _observed_hash(mask):
    return _hash({'shape': mask.shape, 'dtype': mask.dtype.str,
                  'sha256': sha256(mask.tobytes()).hexdigest()})


def _native_counts(value, design, observed):
    """Retain unknown isolated entries; every original active entry is known."""
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or array.shape != (len(design.support_ids), 6):
        raise ValueError('Raw counts must retain the original support-aligned six-gene catalogue')
    active = np.unique(design.edges)
    if not observed[active].all():
        raise ValueError('Every active endpoint must have all six genes observed')
    # An explicit false mask never licenses using a structural placeholder as a
    # measured count. NaN retains unknown state; finite raw placeholders remain
    # unchanged and masked. Infinite/negative/fractional placeholders are invalid.
    finite = np.isfinite(array)
    if (np.isinf(array).any() or np.any(observed & ~finite)
            or np.any(array[finite] < 0) or np.any(array[finite] > MAX_EXACT_COUNT)):
        raise ValueError('Observed counts must be finite; isolated unknowns require observed=False')
    array = np.asarray(array, dtype=np.float64)
    if np.any(array[finite] != np.floor(array[finite])):
        raise ValueError('Finite raw native count entries must be integer-valued')
    return array


def _ancestry(value, source_group, input_identity):
    entries = tuple(value)
    if (not entries or any(type(a) is not InputAncestry for a in entries)
            or len({a.input_id for a in entries}) != len(entries)):
        raise ValueError('Unique typed fitting H/truth ancestry required')
    for a in entries:
        _text(a.input_id, 'ancestry input_id'); _text(a.source_group, 'ancestry source_group')
        if a.role != 'fitting' or a.source_group != source_group:
            raise ValueError('Every input must belong to this fitting source')
    if {a.modality for a in entries} != {'h_only', 'training_truth'}:
        raise ValueError('Both RNA-blind H and fitting-only full-count ancestry required')
    if not any(a.input_id == input_identity and a.modality == 'h_only' for a in entries):
        raise ValueError('H input identity must have an explicit H-only ancestry record')
    return entries


def _ancestry_snapshot(entries):
    return tuple((a, a.input_id, a.source_group, a.role, a.modality) for a in entries)


def _validate_ancestry_snapshot(snapshot):
    if any((a.input_id, a.source_group, a.role, a.modality) != (identity, source, role, modality)
           for a, identity, source, role, modality in snapshot):
        raise ValueError('Input ancestry was replaced after immutable binding')


@dataclass(frozen=True, slots=True, eq=False)
class ContrastTrainingROI:
    """Original fitting catalogue; unknown isolated RNA stays explicitly masked.

    Every active endpoint is fully observed. Isolated rows may retain NaN under
    observed=False, and remain in the H catalogue without entering RNA labels.
    """
    design: CompiledDesign
    image_context: HOnlyQueryContext
    counts: np.ndarray = field(repr=False)
    input_ancestry: tuple[InputAncestry, ...]
    role: str = 'fitting'
    observed: np.ndarray | None = field(default=None, repr=False)
    identity: str = field(init=False)
    _prepared: PreparedContext = field(init=False, repr=False)
    _binding: tuple = field(init=False, repr=False)
    _ancestry_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if self.role != 'fitting':
            raise ValueError('ContrastTrainingROI role must be fitting')
        prepared = PreparedContext(self.design, self.image_context)
        if not prepared.design.available:
            raise ValueError('Edge-empty original populations are unavailable, never zero training targets')
        observed = _observed_mask(self.observed, len(prepared.design.support_ids))
        counts = _ro(_native_counts(self.counts, prepared.design, observed))
        ancestry = _ancestry(self.input_ancestry, prepared.design.source_group,
                             prepared.image_context.input_identity)
        object.__setattr__(self, 'design', prepared.design)
        object.__setattr__(self, 'image_context', prepared.image_context)
        object.__setattr__(self, 'counts', counts)
        object.__setattr__(self, 'observed', observed)
        object.__setattr__(self, 'input_ancestry', ancestry)
        object.__setattr__(self, '_prepared', prepared)
        object.__setattr__(self, 'identity', _hash({'schema': 'adaptive_contrast_training_roi.v002',
            'geometry': self.design.fingerprint, 'H': self.image_context.identity,
            'counts': _array_hash(counts), 'observed': _observed_hash(observed),
            'gene_ids': SIX_GENE_IDS, 'role': self.role,
            'input_ancestry': [asdict(a) for a in ancestry]}))
        names = ('design', 'image_context', 'counts', 'input_ancestry', 'role', 'observed',
                 'identity', '_prepared')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))
        object.__setattr__(self, '_ancestry_binding', _ancestry_snapshot(ancestry))

    @property
    def source_group(self):
        return self.design.source_group

    @property
    def roi_id(self):
        return self.design.query_id

    @property
    def fingerprint(self):
        return self.identity

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Fitting ROI field replaced after immutable binding')
        self._prepared.validate_binding()
        _validate_ancestry_snapshot(self._ancestry_binding)


def validate_training_records(records, *, allowed_fit_sources, held_sources, evidence_kind):
    """Validate the complete declared fitting bank and return deterministic order."""
    allowed = _texts(allowed_fit_sources, 'allowed_fit_sources')
    held = _texts(held_sources, 'held_sources', nonempty=False)
    if set(allowed) & set(held) or evidence_kind not in ('constructed', 'scientific'):
        raise ValueError('Explicit disjoint source boundary and constructed/scientific evidence required')
    records = tuple(records)
    if not records or any(type(r) is not ContrastTrainingROI for r in records):
        raise ValueError('At least one typed original fitting ROI required')
    for record in records:
        record.validate_binding()
    if len({r.roi_id for r in records}) != len(records):
        raise ValueError('Fitting ROI IDs must be globally unique')
    if {r.source_group for r in records} != set(allowed):
        raise ValueError('Original fitting population must cover exactly the declared fitting sources')
    if any(r.source_group in held for r in records):
        raise ValueError('Held source cannot enter training')
    if len({r.image_context.feature_identity for r in records}) != 1:
        raise ValueError('Every fitting ROI must use the same frozen PCA8 feature schema')
    ancestry = {}
    for record in records:
        for a in record.input_ancestry:
            if a.source_group not in allowed or a.source_group in held:
                raise ValueError('Held/non-fitting input ancestry forbidden')
            if a.input_id in ancestry and ancestry[a.input_id] != a:
                raise ValueError('Repeated input ancestry IDs require consistent declarations')
            ancestry[a.input_id] = a
    return tuple(sorted(records, key=lambda r: r.roi_id))


def raw_edge_targets(design, counts, observed=None):
    """Raw t in ORIGINAL edge order, reading only active endpoint count rows.

    An optional explicit mask additionally rejects unobserved active entries.
    Unknown isolated entries are neither read nor assigned scientific zeros.
    """
    if type(design) is not CompiledDesign:
        raise TypeError('Original CompiledDesign required')
    values = np.asarray(counts)
    if values.dtype.kind not in 'iuf' or values.shape != (len(design.support_ids), 6):
        raise ValueError('Original support-aligned six-gene count shape required')
    active = np.unique(design.edges)
    if observed is not None and not _observed_mask(observed, len(design.support_ids))[active].all():
        raise ValueError('Every target endpoint must have all six genes observed')
    _counts(values[active], len(active))
    # Index before arithmetic: an unknown isolated row never enters a sum,
    # product, mean or label, even transiently.
    rows = np.asarray(values[design.edges], dtype=np.float64)
    A, B = rows[:, :, :2].sum(axis=2), rows[:, :, 2:].sum(axis=2)
    targets = (A[:, 0] * B[:, 1] + A[:, 1] * B[:, 0]) / 2
    if not np.isfinite(targets).all():
        raise ValueError('Raw target exceeds finite numeric representation')
    return _ro(targets)


def edge_h16(design, context):
    """PCA8 endpoint means and absolute differences, with no molecular input."""
    return _edge_h16_prepared(PreparedContext(design, context))


def _edge_h16_prepared(prepared):
    H = prepared.image_context.features
    u, v = prepared.design.edges.T
    try:
        with np.errstate(over='raise', invalid='raise'):
            result = np.concatenate((H[u] / 2 + H[v] / 2, np.abs(H[u] - H[v])), axis=1)
    except FloatingPointError as exc:
        raise ValueError('H edge features exceed finite numeric representation') from exc
    return _ro(result)


def _rna13_rows(rows):
    rows = _counts(rows, 2)
    A, B = rows[:, :2].sum(axis=1), rows[:, 2:].sum(axis=1)
    t = (A[0] * B[1] + A[1] * B[0]) / 2
    return np.concatenate((np.log1p(rows[0] + rows[1]),
                           np.log1p(np.abs(rows[0] - rows[1])), [np.log1p(t)]))


def pilot_rna13(pilot_counts):
    """Symmetric molecular13 from a typed two-row pilot (binding checked by compiler)."""
    if type(pilot_counts) is not AdaptiveCounts or pilot_counts.stage != 'pilot':
        raise TypeError('Typed pilot AdaptiveCounts required')
    pilot_counts.validate_binding()
    return _ro(_rna13_rows(pilot_counts.counts))


def _fitting_metadata(records):
    by_source = Counter(r.source_group for r in records)
    return tuple({'source_group': r.source_group, 'roi_id': r.roi_id,
        'geometry_fingerprint': r.design.fingerprint, 'H_identity': r.image_context.identity,
        'counts_hash': _array_hash(r.counts), 'observed_hash': _observed_hash(r.observed),
        'record_identity': r.identity,
        'n_edges': r.design.n_edges,
        'original_risk_weight': 1 / (len(by_source) * by_source[r.source_group])}
        for r in records)


def _weighted_statistics(values, weights):
    try:
        with np.errstate(over='raise', invalid='raise'):
            # Center at a real row before averaging: truly constant columns
            # retain exactly zero variance despite rounded weight summation.
            mean = values[0] + weights @ (values - values[0])
            variance = weights @ ((values - mean) ** 2)
            scale = np.sqrt(variance)
    except FloatingPointError as exc:
        raise ValueError('Train-only scaling exceeds finite numeric representation') from exc
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError('Finite train-only means/scales required')
    zero = tuple(int(i) for i in np.flatnonzero(scale == 0))
    scale[list(zero)] = 1.
    return _ro(mean), _ro(scale), zero


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FeatureScaler:
    h_mean: np.ndarray
    h_scale: np.ndarray
    rna_mean: np.ndarray
    rna_scale: np.ndarray
    h_zero_columns: tuple[int, ...]
    rna_zero_columns: tuple[int, ...]
    h_feature_identity: str
    allowed_fit_sources: tuple[str, ...]
    held_sources: tuple[str, ...]
    evidence_kind: str
    input_ancestry: tuple[InputAncestry, ...]
    fitting_records: tuple
    fit_info: Mapping
    implementation_sha256: str
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _ancestry_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        allowed = tuple(sorted(_texts(self.allowed_fit_sources, 'allowed_fit_sources')))
        held = tuple(sorted(_texts(self.held_sources, 'held_sources', nonempty=False)))
        if set(allowed) & set(held) or self.evidence_kind not in ('constructed', 'scientific'):
            raise ValueError('Explicit disjoint scaler fitting boundary required')
        _text(self.h_feature_identity, 'h_feature_identity')
        _text(self.implementation_sha256, 'implementation_sha256')
        for name, size in (('h_mean', 16), ('h_scale', 16), ('rna_mean', 13), ('rna_scale', 13)):
            value = np.asarray(getattr(self, name))
            if value.dtype.kind not in 'iuf' or value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError('Exact finite H16/RNA13 scaler arrays required')
            if name.endswith('scale') and np.any(value <= 0):
                raise ValueError('Strictly positive scaler divisors required')
            object.__setattr__(self, name, _ro(value))
        for name, size, scales in (('h_zero_columns', 16, self.h_scale),
                                    ('rna_zero_columns', 13, self.rna_scale)):
            indices = tuple(getattr(self, name))
            if (indices != tuple(sorted(set(indices))) or any(type(i) is not int or not 0 <= i < size for i in indices)
                    or any(scales[i] != 1 for i in indices)):
                raise ValueError('Recorded zero columns must use divisor one')
            object.__setattr__(self, name, indices)
        ancestry = tuple(self.input_ancestry)
        if (not ancestry or any(type(a) is not InputAncestry or a.role != 'fitting'
                               or a.source_group not in allowed for a in ancestry)
                or len({a.input_id for a in ancestry}) != len(ancestry)
                or {a.modality for a in ancestry} != {'h_only', 'training_truth'}):
            raise ValueError('Unique fitting H/truth scaler ancestry required')
        records = tuple(self.fitting_records)
        required = {'source_group', 'roi_id', 'geometry_fingerprint', 'H_identity', 'counts_hash', 'observed_hash',
                    'record_identity', 'n_edges', 'original_risk_weight'}
        if (not records or any(not isinstance(r, Mapping) or set(r) != required for r in records)
                or {r['source_group'] for r in records} != set(allowed)
                or len({r['roi_id'] for r in records}) != len(records)):
            raise ValueError('Exact original fitting population scaler metadata required')
        counts = Counter(r['source_group'] for r in records)
        for r in records:
            for key in required - {'n_edges', 'original_risk_weight'}:
                _text(r[key], key)
            if (type(r['n_edges']) is not int or not 1 <= r['n_edges'] <= 24
                    or r['original_risk_weight'] != 1 / (len(counts) * counts[r['source_group']])):
                raise ValueError('Original source-equal ROI masses and edges required')
        info = dict(self.fit_info)
        if (info.get('weight_policy') != _WEIGHT_POLICY or info.get('n_original_rois') != len(records)
                or info.get('n_training_edges') != sum(r['n_edges'] for r in records)
                or not np.isfinite(info.get('elapsed_seconds', np.nan)) or info['elapsed_seconds'] < 0):
            raise ValueError('Scaler training work and original weight policy required')
        object.__setattr__(self, 'allowed_fit_sources', allowed)
        object.__setattr__(self, 'held_sources', held)
        object.__setattr__(self, 'input_ancestry', ancestry)
        object.__setattr__(self, 'fitting_records', _freeze(records))
        object.__setattr__(self, 'fit_info', _freeze(info))
        object.__setattr__(self, 'identity', _hash(self.metadata()))
        names = ('h_mean', 'h_scale', 'rna_mean', 'rna_scale', 'h_zero_columns', 'rna_zero_columns',
                 'h_feature_identity', 'allowed_fit_sources', 'held_sources', 'evidence_kind',
                 'input_ancestry', 'fitting_records', 'fit_info', 'implementation_sha256', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))
        object.__setattr__(self, '_ancestry_binding', _ancestry_snapshot(ancestry))

    @property
    def fit_sources(self):
        return self.allowed_fit_sources

    h_means = property(lambda self: self.h_mean)
    h_scales = property(lambda self: self.h_scale)
    rna_means = property(lambda self: self.rna_mean)
    rna_scales = property(lambda self: self.rna_scale)

    @property
    def cost(self):
        return {'fitting_objects': 1, 'learned_transform_components': 2,
            'component_definition': 'H16 and pilotRNA13 train-only mean/scale transforms',
            'scientific_fitting_objects': int(self.evidence_kind == 'scientific'),
            'optimizer_updates': 0, 'closed_form_solves': 0,
            'total_seconds': self.fit_info['elapsed_seconds']}

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Scaler field replaced after immutable fitting-boundary binding')
        _validate_ancestry_snapshot(self._ancestry_binding)

    def validate_records(self, records, *, allowed_fit_sources, held_sources, evidence_kind):
        self.validate_binding()
        records = validate_training_records(records, allowed_fit_sources=allowed_fit_sources,
                                            held_sources=held_sources, evidence_kind=evidence_kind)
        if (tuple(sorted(allowed_fit_sources)) != self.allowed_fit_sources
                or tuple(sorted(held_sources)) != self.held_sources or evidence_kind != self.evidence_kind
                or _plain(_fitting_metadata(records)) != _plain(self.fitting_records)):
            raise ValueError('Scaler must be bound to the exact same fitting bank and boundary')
        return records

    def metadata(self):
        return {'schema': _SCHEMA, 'feature_schema': FEATURE_SCHEMA, 'feature_names': FEATURE_NAMES,
            'gene_ids': SIX_GENE_IDS, 'h_mean_hash': _array_hash(self.h_mean),
            'h_scale_hash': _array_hash(self.h_scale), 'rna_mean_hash': _array_hash(self.rna_mean),
            'rna_scale_hash': _array_hash(self.rna_scale), 'h_zero_columns': self.h_zero_columns,
            'rna_zero_columns': self.rna_zero_columns, 'h_feature_identity': self.h_feature_identity,
            'allowed_fit_sources': self.allowed_fit_sources, 'held_sources': self.held_sources,
            'evidence_kind': self.evidence_kind, 'input_ancestry': [asdict(a) for a in self.input_ancestry],
            'fitting_records': self.fitting_records, 'fit_info': self.fit_info,
            'implementation_sha256': self.implementation_sha256}

    def save(self, directory):
        self.validate_binding()
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'scaler.npz'
        with path.open('xb') as stream:
            np.savez(stream, h_mean=self.h_mean, h_scale=self.h_scale,
                     rna_mean=self.rna_mean, rna_scale=self.rna_scale)
        record = self.metadata()
        record.update(identity=self.identity, arrays_sha256=sha256(path.read_bytes()).hexdigest())
        record['metadata_hash'] = _hash(record)
        metadata = directory / 'scaler.json'
        metadata.write_text(json.dumps(_plain(record), sort_keys=True, allow_nan=False), encoding='utf-8')
        if type(self).load(directory).identity != self.identity:
            raise RuntimeError('Feature scaler persistence changed identity')
        return metadata

    @classmethod
    def load(cls, directory):
        directory = Path(directory); path = directory / 'scaler.json'; arrays = directory / 'scaler.npz'
        if path.stat().st_size > 8 * 1024 ** 2 or arrays.stat().st_size > 65536:
            raise ValueError('Feature scaler artifact exceeds bounded allocation')
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.pop('metadata_hash', None) != _hash(record) or record.pop('schema', None) != _SCHEMA:
            raise ValueError('Feature scaler metadata integrity/schema failure')
        identity = record.pop('identity'); expected = record.pop('arrays_sha256')
        if sha256(arrays.read_bytes()).hexdigest() != expected:
            raise ValueError('Feature scaler array byte integrity failure')
        names = ('h_mean', 'h_scale', 'rna_mean', 'rna_scale')
        with zipfile.ZipFile(arrays) as archive:
            members = archive.infolist()
            if (len(members) != 4 or {m.filename for m in members} != {n + '.npy' for n in names}
                    or any(m.file_size > 4096 for m in members)):
                raise ValueError('Feature scaler archive members/allocation failure')
        with np.load(arrays, allow_pickle=False, max_header_size=16384) as saved:
            values = {n: saved[n] for n in names}
        for n in names:
            if values[n].dtype != np.float64 or _array_hash(values[n]) != record.pop(n + '_hash'):
                raise ValueError('Feature scaler array dtype/content failure')
        if (record.pop('feature_schema') != FEATURE_SCHEMA
                or tuple(record.pop('feature_names')) != FEATURE_NAMES
                or tuple(record.pop('gene_ids')) != SIX_GENE_IDS
                or record['implementation_sha256'] != _source_hash()):
            raise ValueError('Feature scaler implementation/feature/gene schema changed')
        record['input_ancestry'] = tuple(InputAncestry(**a) for a in record['input_ancestry'])
        result = cls(**values, **record)
        if result.identity != identity:
            raise ValueError('Feature scaler identity changed on load')
        return result


def fit_feature_scaler(records, *, allowed_fit_sources, held_sources, evidence_kind):
    started = perf_counter()
    records = validate_training_records(records, allowed_fit_sources=allowed_fit_sources,
                                        held_sources=held_sources, evidence_kind=evidence_kind)
    fitted = _fitting_metadata(records)
    H, RNA, weights, ancestry = [], [], [], {}
    for record, meta in zip(records, fitted):
        H.append(edge_h16(record.design, record.image_context))
        RNA.append(np.asarray([_rna13_rows(record.counts[edge]) for edge in record.design.edges]))
        weights.append(np.full(record.design.n_edges, meta['original_risk_weight'] / record.design.n_edges))
        for a in record.input_ancestry:
            ancestry[a.input_id] = a
    weights = np.concatenate(weights)
    h_mean, h_scale, h_zero = _weighted_statistics(np.concatenate(H), weights)
    rna_mean, rna_scale, rna_zero = _weighted_statistics(np.concatenate(RNA), weights)
    return FeatureScaler(h_mean=h_mean, h_scale=h_scale, rna_mean=rna_mean, rna_scale=rna_scale,
        h_zero_columns=h_zero, rna_zero_columns=rna_zero,
        h_feature_identity=records[0].image_context.feature_identity,
        allowed_fit_sources=tuple(allowed_fit_sources), held_sources=tuple(held_sources),
        evidence_kind=evidence_kind, input_ancestry=tuple(ancestry[k] for k in sorted(ancestry)),
        fitting_records=fitted, fit_info={'weight_policy': _WEIGHT_POLICY,
            'n_original_rois': len(records), 'n_training_edges': sum(r.design.n_edges for r in records),
            'elapsed_seconds': perf_counter() - started}, implementation_sha256=_source_hash())


def _bounded(values, mean, scale):
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            x = (values - mean) / scale
            return x / np.hypot(1., x)
    except FloatingPointError as exc:
        raise ValueError('Features exceed the finite supported standardization scale') from exc


def _geometry6(prepared, pilot_index):
    design = prepared.design
    coordinates = prepared.design.native_grid_xy[prepared.design.edges]
    midpoint = coordinates.mean(axis=1)
    orientation = coordinates[:, 0, 0] == coordinates[:, 1, 0]
    pilot_ids = set(prepared.design.edge_ids[pilot_index])
    return np.column_stack((
        [bool(pilot_ids & set(ids)) for ids in prepared.design.edge_ids],
        np.abs(midpoint[:, 0] - midpoint[pilot_index, 0]) / 3,
        np.abs(midpoint[:, 1] - midpoint[pilot_index, 1]) / 3,
        orientation == orientation[pilot_index],
        np.full(design.n_edges, len(prepared.active_endpoint_ids) / 16),
        np.full(design.n_edges, design.n_edges / 24)))


def _feature_identity(scaler, no_rna):
    # These are the original raw API's two identities, also returned unchanged
    # from a prepared compiler. They describe the feature schema, not one ROI.
    return _hash({'schema': FEATURE_SCHEMA, 'feature_names': FEATURE_NAMES,
                  'scaler': scaler.identity, 'no_rna': no_rna})


def _assemble_pair_features(design, h, geometry, pilot_index, pilot_counts, scaler, no_rna, identity):
    """Shared arithmetic after ingress validation; no RNA-derived state survives."""
    v = np.zeros(13) if no_rna else _bounded(pilot_rna13(pilot_counts), scaler.rna_mean, scaler.rna_scale)
    X = np.column_stack((np.ones(design.n_edges), np.broadcast_to(h[pilot_index], h.shape), h,
                         geometry, np.broadcast_to(v, (design.n_edges, 13)),
                         (h[:, :, None] * v[None, None, :]).reshape(design.n_edges, 208))) / np.sqrt(DIMENSION)
    if (X.shape != (design.n_edges, DIMENSION) or not np.isfinite(X).all()
            or np.any(np.linalg.norm(X, axis=1) > 1 + 1e-12)):
        raise ValueError('Finite bounded260 feature contract failed')
    return _ro(X), FEATURE_NAMES, identity


@dataclass(frozen=True, slots=True, eq=False)
class PreparedPairFeatures:
    """Once-prepared H/scaler-bound compiler with no molecular cache.

    Preparation owns only bounded H16, native geometry6 and schema identities.
    Every compile validates a fresh typed pilot, computes its RNA13 and drops
    the temporary molecular arrays on return. No context reconstruction or
    complete content hashing occurs inside the repeated callback.
    """
    prepared: PreparedContext
    scaler: FeatureScaler
    identity: str = field(init=False)
    _bounded_h: np.ndarray = field(init=False, repr=False)
    _geometry: np.ndarray = field(init=False, repr=False)
    _feature_identities: tuple[str, str] = field(init=False, repr=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.prepared) is not PreparedContext or type(self.scaler) is not FeatureScaler:
            raise TypeError('Exact PreparedContext and shared FeatureScaler required')
        self.prepared.validate_binding(); self.scaler.validate_binding()
        if self.prepared.image_context.feature_identity != self.scaler.h_feature_identity:
            raise ValueError('Deployment H must use the fitted frozen PCA8 feature schema')
        h = _ro(_bounded(_edge_h16_prepared(self.prepared), self.scaler.h_mean, self.scaler.h_scale))
        n = self.prepared.design.n_edges
        geometry = _ro(np.asarray([_geometry6(self.prepared, i) for i in range(n)]).reshape(n, n, 6))
        identities = (_feature_identity(self.scaler, False), _feature_identity(self.scaler, True))
        object.__setattr__(self, '_bounded_h', h)
        object.__setattr__(self, '_geometry', geometry)
        object.__setattr__(self, '_feature_identities', identities)
        object.__setattr__(self, 'identity', _hash({'schema': 'adaptive_prepared_pair_features.v002',
            'prepared': self.prepared.identity, 'scaler': self.scaler.identity,
            'bounded_h_hash': _array_hash(h), 'geometry_hash': _array_hash(geometry),
            'feature_identities': identities}))
        names = ('prepared', 'scaler', 'identity', '_bounded_h', '_geometry', '_feature_identities')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, name) for name in names)))

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Prepared pair feature field replaced after immutable binding')
        self.prepared.validate_binding(); self.scaler.validate_binding()

    def compile(self, pilot_index, pilot_counts, *, no_rna=False):
        if type(no_rna) is not bool:
            raise TypeError('Explicit noRNA flag required')
        self.validate_binding()
        validate_counts(self.prepared, pilot_counts, stage='pilot', pilot_index=pilot_index)
        pilot_index = int(pilot_index)
        return _assemble_pair_features(self.prepared.design, self._bounded_h,
            self._geometry[pilot_index], pilot_index, pilot_counts, self.scaler,
            no_rna, self._feature_identities[int(no_rna)])


def prepare_pair_features(prepared, scaler):
    """Freeze reusable geometry/H work once; retain no pilot/count/provider."""
    return PreparedPairFeatures(prepared, scaler)


def compile_pair_features(design, context, pilot_index, pilot_counts, scaler, *, no_rna=False):
    """Raw ingress API retains fresh full context validation on every call."""
    if type(scaler) is not FeatureScaler or type(no_rna) is not bool:
        raise TypeError('Typed shared FeatureScaler and explicit noRNA flag required')
    scaler.validate_binding()
    prepared = PreparedContext(design, context)
    validate_counts(prepared, pilot_counts, stage='pilot', pilot_index=pilot_index)
    if context.feature_identity != scaler.h_feature_identity:
        raise ValueError('Deployment H must use the fitted frozen PCA8 feature schema')
    pilot_index = int(pilot_index)
    h = _bounded(_edge_h16_prepared(prepared), scaler.h_mean, scaler.h_scale)
    return _assemble_pair_features(design, h, _geometry6(prepared, pilot_index),
        pilot_index, pilot_counts, scaler, no_rna, _feature_identity(scaler, no_rna))
