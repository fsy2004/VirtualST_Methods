"""Same-observation387-column ridge for the actual RNA-adaptive endpoint law.

The raw regression is a biased comparator.  The optional observed-edge range
projection adds no fitted object and has no universal risk guarantee.  Census
predictions bypass both heads with the captured-count query known from S.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
import zipfile

import numpy as np

from ..query_sampling_v001.features import SLOT_POLICY, _edge_slot, _vertex_slots
from ..query_sampling_v001.learning import InputAncestry
from .contract import (AdaptiveCounts, PreparedContext, PROTOCOL_RULE, SIX_GENE_IDS,
                       _ro, validate_counts)
from .inference import AdaptivePrediction, final_endpoint_sets, reconstruct_final


DIMENSION = 387
RIDGE_PENALTY = 1.
_SCHEMA = 'virtualst.query_adaptive_v002.direct.v1'
DIRECT_FEATURE_NAMES = ('intercept',) + tuple(
    f'H_slot{s}_pc{i}' for s in range(16) for i in range(8)) + tuple(
    f'catalogue_slot{s}' for s in range(16)) + tuple(
    f'assayed_slot{s}' for s in range(16)) + tuple(
    f'count_slot{s}_{g}' for s in range(16) for g in SIX_GENE_IDS) + tuple(
    f'edge_present_slot{s}' for s in range(24)) + tuple(
    f'edge_observed_slot{s}' for s in range(24)) + tuple(
    f'edge_t_slot{s}' for s in range(24)) + (
    'adaptive_RB', 'noRNA_readout_at_same_S', 'sum_A2', 'sum_B4',
    'sum_A2_squared', 'sum_B4_squared', 'sum_A2_times_sum_B4') + tuple(
    f'adaptive_a_slot{s}' for s in range(24)) + (
    'population_edges', 'unique_assayed_supports', 'actual_adaptive_p_S') + tuple(
    f'conditional_moment_slot{s}' for s in range(24))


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


def _array_hash(value):
    a = np.ascontiguousarray(value, dtype=np.float64)
    return _hash({'shape': a.shape, 'dtype': a.dtype.str,
                  'sha256': sha256(a.tobytes()).hexdigest()})


def _feature_identity(prepared):
    return _hash({'rule': 'native362-adaptive-a-two-readouts-pS-moment24-v002',
        'columns': DIRECT_FEATURE_NAMES, 'slot_policy': SLOT_POLICY,
        'H_transform': prepared.image_context.feature_identity, 'protocol': PROTOCOL_RULE,
        'census_moment_summary': 'all observed pilots for N>=2; empty N1 mean zero'})


def _prediction_equal(supplied, expected):
    if type(supplied) is not AdaptivePrediction:
        raise TypeError('Typed final AdaptivePrediction required')
    for name in ('value', 'probability', 'parent_conditional_mean',
                 'parent_conditional_second_moment'):
        if not np.isclose(getattr(supplied, name), getattr(expected, name),
                          rtol=2e-12, atol=2e-12):
            raise ValueError('Prediction does not match this final observation and frozen policy')
    if supplied.observed_edge_indices != expected.observed_edge_indices:
        raise ValueError('Prediction observed-edge ordering differs from final S')
    if (supplied.coefficients.shape != expected.coefficients.shape
            or not np.allclose(supplied.coefficients, expected.coefficients, rtol=2e-12, atol=2e-12)):
        raise ValueError('Adaptive coefficients differ from actual final-observation law')
    for name in ('conditional_scores', 'conditional_probabilities'):
        actual, wanted = getattr(supplied, name), getattr(expected, name)
        if set(actual) != set(wanted) or any(
                not np.array_equal(actual[i], wanted[i]) for i in wanted):
            raise ValueError('Conditional score/probability maps differ from frozen policy')


def compile_direct_features(prepared, final_counts, adaptive_prediction,
                            no_rna_prediction, policy_state):
    """Compile H plus exactly S RNA, checking the adaptive policy's score maps.

    The noRNA state is bound upstream by the acquisition adapter.  Here its
    supplied maps are checked for internally lawful reconstruction at this S;
    this signature cannot authenticate which noRNA state produced those maps.
    """
    from .learning import MomentState, PreparedMomentPolicy
    validate_counts(prepared, final_counts, stage='final')
    if type(policy_state) not in (MomentState, PreparedMomentPolicy):
        raise TypeError('Concrete frozen MomentState or PreparedMomentPolicy required')
    policy_state.validate_binding()
    if type(policy_state) is PreparedMomentPolicy and policy_state.prepared is not prepared:
        raise ValueError('Prepared policy must bind the exact supplied PreparedContext object')
    if policy_state.no_rna:
        raise ValueError('Adaptive direct features require the RNA-conditioned policy state')
    callback = policy_state if type(policy_state) is PreparedMomentPolicy else lambda i, pilot: (
        policy_state.conditional_scores(prepared.design, prepared.image_context, i, pilot))
    expected = reconstruct_final(prepared, final_counts, callback)
    _prediction_equal(adaptive_prediction, expected)
    if type(no_rna_prediction) is not AdaptivePrediction:
        raise TypeError('Typed same-S noRNA prediction required')
    reference = reconstruct_final(prepared, final_counts,
        lambda i, pilot: no_rna_prediction.conditional_scores[i])
    _prediction_equal(no_rna_prediction, reference)
    design = prepared.design
    score_maps = dict(expected.conditional_scores)
    if prepared.is_census and design.n_edges >= 2:
        positions = {v: j for j, v in enumerate(final_counts.endpoint_ids)}
        for i in expected.observed_edge_indices:
            ids = design.edge_ids[i]
            pilot = AdaptiveCounts(design.fingerprint, ids, SIX_GENE_IDS,
                final_counts.counts[[positions[v] for v in ids]], prepared.identity,
                'direct-census-pilot:' + final_counts.request_identity + ':' + str(i), 'pilot')
            score_maps[i] = policy_state.conditional_scores(design, prepared.image_context, i, pilot)
    slots = _vertex_slots(design)
    H = np.zeros((16, 8)); occupancy = np.zeros(16); mask = np.zeros(16)
    counts = np.zeros((16, 6))
    for row, ident in enumerate(design.support_ids):
        slot = slots[ident][0]
        H[slot] = prepared.image_context.features[row]
        occupancy[slot] = 1.; mask[slot] = float(ident in final_counts.endpoint_ids)
    for row, ident in enumerate(final_counts.endpoint_ids):
        counts[slots[ident][0]] = final_counts.counts[row]
    a, b = counts[:, :2].sum(axis=1), counts[:, 2:].sum(axis=1)
    edge_occ = np.zeros(24); edge_obs = np.zeros(24); edge_t = np.zeros(24)
    coefficients = np.zeros(24); moments = np.zeros(24)
    with np.errstate(over='raise', invalid='raise'):
        for e, (first, second) in enumerate(design.edge_ids):
            slot = _edge_slot(slots[first], slots[second])
            u, v = slots[first][0], slots[second][0]
            edge_occ[slot] = 1.; coefficients[slot] = expected.coefficients[e]
            if mask[u] and mask[v]:
                edge_obs[slot] = 1.; edge_t[slot] = (a[u] * b[v] + a[v] * b[u]) / 2
            if score_maps:
                pilot_values = [score_maps[i][e]
                                for i in expected.observed_edge_indices if i != e]
                moments[slot] = fsum(float(v) for v in pilot_values) / len(pilot_values)
        total_a, total_b = float(a.sum()), float(b.sum())
        z = np.concatenate(([1.], H.ravel(), occupancy, mask, counts.ravel(),
            edge_occ, edge_obs, edge_t, [expected.value, reference.value, total_a, total_b,
            total_a ** 2, total_b ** 2, total_a * total_b], coefficients,
            [design.n_edges, prepared.support_budget, expected.probability], moments))
    if z.shape != (DIMENSION,) or not np.isfinite(z).all():
        raise FloatingPointError('Direct387 features exceed the fixed finite numeric domain')
    return _ro(z), DIRECT_FEATURE_NAMES, _feature_identity(prepared)


@dataclass(frozen=True, eq=False)
class AdaptiveDirectROI:
    prepared: PreparedContext
    Z: np.ndarray = field(repr=False)
    p: np.ndarray = field(repr=False)
    target_T: float
    input_ancestry: tuple[InputAncestry, ...]
    role: str = 'fitting'
    policy_identity: str = ''
    feature_identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _ancestry_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.prepared) is not PreparedContext:
            raise TypeError('PreparedContext required for fitting direct rows')
        self.prepared.validate_binding()
        states = final_endpoint_sets(self.prepared)
        if np.iscomplexobj(self.Z) or np.iscomplexobj(self.p):
            raise ValueError('Real features and actual adaptive probabilities required')
        Z, p = _ro(self.Z), _ro(self.p)
        if (Z.shape != (len(states), DIMENSION) or not np.isfinite(Z).all()
                or not np.all(Z[:, 0] == 1)):
            raise ValueError('One finite387-column row for every supported final S required')
        if (p.shape != (len(states),) or not np.isfinite(p).all() or np.any(p < 0)
                or abs(fsum(float(v) for v in p) - 1) > 2e-12
                or not np.array_equal(Z[:, 362], p)):
            raise ValueError('Actual final-S p must be nonnegative, sum to1 and match feature p(S)')
        if self.prepared.is_census and (len(p) != 1 or p[0] != 1):
            raise ValueError('Census retains exactly one final S with probability1')
        slots = _vertex_slots(self.prepared.design)
        for row, ids in zip(Z, states):
            wanted = np.zeros(16)
            for ident in ids:
                wanted[slots[ident][0]] = 1.
            if not np.array_equal(row[145:161], wanted):
                raise ValueError('Direct rows must follow core canonical supported final-S order')
        if (isinstance(self.target_T, (bool, np.bool_)) or not np.isscalar(self.target_T)
                or np.iscomplexobj(self.target_T) or not np.isfinite(self.target_T)
                or self.target_T < 0 or self.role != 'fitting'):
            raise ValueError('Fitting-only finite nonnegative captured-query target required')
        ancestry = tuple(self.input_ancestry)
        source = self.prepared.design.source_group
        if (not ancestry or any(type(a) is not InputAncestry or a.source_group != source
                               or a.role != 'fitting' for a in ancestry)
                or len({a.input_id for a in ancestry}) != len(ancestry)
                or {a.modality for a in ancestry} != {'h_only', 'training_truth'}
                or self.prepared.image_context.input_identity not in
                   {a.input_id for a in ancestry if a.modality == 'h_only'}):
            raise ValueError('Explicit same-source H/count ancestry and exact H input required')
        if not isinstance(self.policy_identity, str) or self.policy_identity != self.policy_identity.strip():
            raise ValueError('Policy identity must be an exact string')
        object.__setattr__(self, 'Z', Z); object.__setattr__(self, 'p', p)
        object.__setattr__(self, 'input_ancestry', ancestry)
        object.__setattr__(self, '_ancestry_binding', tuple(
            (a, a.input_id, a.source_group, a.role, a.modality) for a in ancestry))
        object.__setattr__(self, 'target_T', float(self.target_T))
        object.__setattr__(self, 'feature_identity', _feature_identity(self.prepared))
        names = ('prepared', 'Z', 'p', 'target_T', 'input_ancestry', 'role',
                 'policy_identity', 'feature_identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Fitting direct record field replaced after immutable binding')
        for a, input_id, source_group, role, modality in self._ancestry_binding:
            if (a.input_id, a.source_group, a.role, a.modality) != (input_id, source_group, role, modality):
                raise ValueError('Direct input ancestry changed after immutable binding')
        self.prepared.validate_binding()


@dataclass(frozen=True, eq=False)
class DirectState:
    mean: np.ndarray = field(repr=False)
    scale: np.ndarray = field(repr=False)
    coefficients: np.ndarray = field(repr=False)
    feature_identity: str
    metadata: Mapping
    identity: str = field(init=False)
    feature_names: tuple[str, ...] = field(init=False, default=DIRECT_FEATURE_NAMES)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        for name in ('mean', 'scale', 'coefficients'):
            raw = getattr(self, name)
            if np.iscomplexobj(raw):
                raise ValueError('Real direct state arrays required')
            a = _ro(raw)
            if a.shape != (DIMENSION,) or not np.isfinite(a).all():
                raise ValueError('Finite387-column direct state arrays required')
            object.__setattr__(self, name, a)
        if (np.any(self.scale <= 0) or self.mean[0] != 0 or self.scale[0] != 1
                or not isinstance(self.feature_identity, str) or not self.feature_identity):
            raise ValueError('Positive scales, unscaled intercept and feature identity required')
        metadata = _plain(self.metadata)
        if (metadata.get('lambda') != RIDGE_PENALTY
                or tuple(metadata.get('feature_schema', ())) != DIRECT_FEATURE_NAMES):
            raise ValueError('Fixed lambda1 direct feature metadata required')
        object.__setattr__(self, 'metadata', _freeze(metadata))
        identity = _hash({'arrays': {n: _array_hash(getattr(self, n)) for n in
            ('mean', 'scale', 'coefficients')}, 'feature_identity': self.feature_identity,
            'metadata': self.metadata})
        object.__setattr__(self, 'identity', identity)
        names = ('mean', 'scale', 'coefficients', 'feature_identity', 'feature_names', 'metadata', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Direct state field replaced after immutable binding')

    @property
    def cost(self):
        return self.metadata['cost']

    def predict_features(self, Z, *, feature_identity):
        """Raw unconstrained ridge; the query wrapper handles census separately."""
        self.validate_binding()
        if feature_identity != self.feature_identity or np.iscomplexobj(Z):
            raise ValueError('Exact direct feature schema and real inputs required')
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape[-1:] != (DIMENSION,) or not np.isfinite(Z).all() or not np.all(Z[..., 0] == 1):
            raise ValueError('Finite387 features with explicit intercept required')
        with np.errstate(over='raise', invalid='raise'):
            result = ((Z - self.mean) / self.scale) @ self.coefficients
        if not np.isfinite(result).all():
            raise FloatingPointError('Raw direct prediction exceeds finite numeric domain')
        return result

    def predict(self, prepared, final_counts, adaptive_prediction, no_rna_prediction, policy_state):
        self.validate_binding()
        validate_counts(prepared, final_counts, stage='final')
        if prepared.is_census:
            return float(reconstruct_final(prepared, final_counts,
                lambda i, pilot: (_ for _ in ()).throw(AssertionError('Census never calls policy'))).value)
        policy_state.validate_binding()
        policies = self.metadata['policy_identities']
        if policies and policy_state.identity not in policies:
            raise ValueError('Direct state was fitted with a different frozen adaptive policy')
        z, _, identity = compile_direct_features(prepared, final_counts, adaptive_prediction,
                                                 no_rna_prediction, policy_state)
        if identity != self.feature_identity:
            raise ValueError('Fitted direct H/schema differs from this context')
        return float(self.predict_features(z, feature_identity=identity))

    def predict_range(self, prepared, final_counts, adaptive_prediction, no_rna_prediction, policy_state):
        """Project raw output to observed-edge min/max; zero additional fitting."""
        value = self.predict(prepared, final_counts, adaptive_prediction, no_rna_prediction, policy_state)
        if prepared.is_census:
            return value
        rows = {v: row for row, v in enumerate(final_counts.endpoint_ids)}
        values = []
        for i in adaptive_prediction.observed_edge_indices:
            u, v = (final_counts.counts[rows[x]] for x in prepared.design.edge_ids[i])
            values.append((float(u[:2].sum()) * float(v[2:].sum())
                           + float(v[:2].sum()) * float(u[2:].sum())) / 2)
        return float(min(max(value, min(values)), max(values)))

    def save(self, directory):
        self.validate_binding()
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'arrays.npz'
        with path.open('xb') as stream:
            np.savez(stream, mean=self.mean, scale=self.scale, coefficients=self.coefficients)
        record = {'schema': _SCHEMA, 'feature_identity': self.feature_identity,
            'metadata': _plain(self.metadata), 'identity': self.identity,
            'arrays_sha256': sha256(path.read_bytes()).hexdigest()}
        record['metadata_hash'] = _hash(record)
        meta = directory / 'model.json'
        meta.write_text(json.dumps(record, sort_keys=True, allow_nan=False), encoding='utf-8')
        if load_direct_state(directory).identity != self.identity:
            raise RuntimeError('Direct persistence changed model identity')
        return meta

    @classmethod
    def load(cls, directory):
        return load_direct_state(directory)


def fit_direct(records, *, allowed_fit_sources, held_sources, evidence_kind='constructed', block_size=128):
    """Source/ROI/ACTUAL-p balanced ridge, accumulating block normal equations."""
    started = perf_counter()
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Fitting and held sources must be explicit identity sequences')
    records, allowed, held = tuple(records), tuple(allowed_fit_sources), tuple(held_sources)
    if (not allowed or any(not isinstance(s, str) or not s or s != s.strip() for s in allowed + held)
            or len(set(allowed)) != len(allowed) or len(set(held)) != len(held)
            or set(allowed) & set(held) or evidence_kind not in ('constructed', 'scientific')
            or type(block_size) is not int or not 1 <= block_size <= 4096):
        raise ValueError('Explicit disjoint fitting boundary, evidence kind and finite block size required')
    if not records or any(type(r) is not AdaptiveDirectROI for r in records):
        raise TypeError('Nonempty typed AdaptiveDirectROI records required')
    for r in records:
        r.validate_binding()
    records = tuple(sorted(records, key=lambda r: (r.prepared.design.source_group, r.prepared.design.query_id)))
    if {r.prepared.design.source_group for r in records} != set(allowed):
        raise ValueError('Every allowed fitting source and no held source must supply direct rows')
    keys = [(r.prepared.design.source_group, r.prepared.design.query_id) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate direct ROI cannot add independent population mass')
    identity = records[0].feature_identity
    if any(r.feature_identity != identity for r in records):
        raise ValueError('Every direct ROI must share exact PCA/schema identity')
    policies = {r.policy_identity for r in records if r.policy_identity}
    if len(policies) > 1 or (policies and any(not r.policy_identity for r in records)):
        raise ValueError('Shared frozen adaptive policy identity required across fitting ROIs')
    if evidence_kind == 'scientific' and not policies:
        raise ValueError('Scientific direct fitting requires explicit frozen policy identity')
    ancestry = {}
    for r in records:
        for a in r.input_ancestry:
            if a.input_id in ancestry and ancestry[a.input_id] != a:
                raise ValueError('Repeated input ancestry IDs must remain consistent')
            ancestry[a.input_id] = a
    source_counts = Counter(r.prepared.design.source_group for r in records)
    weights = [1 / (len(allowed) * source_counts[r.prepared.design.source_group]) for r in records]
    mean = np.zeros(DIMENSION)
    minimum = np.full(DIMENSION, np.inf); maximum = np.full(DIMENSION, -np.inf)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for r, weight in zip(records, weights):
            for begin in range(0, len(r.p), block_size):
                Z, p = r.Z[begin:begin + block_size], r.p[begin:begin + block_size]
                mean += weight * (p @ Z)
                minimum = np.minimum(minimum, Z.min(axis=0)); maximum = np.maximum(maximum, Z.max(axis=0))
        constant = minimum == maximum
        mean[constant] = minimum[constant]; mean[0] = 0.
        variance = np.zeros(DIMENSION)
        for r, weight in zip(records, weights):
            for begin in range(0, len(r.p), block_size):
                Z, p = r.Z[begin:begin + block_size], r.p[begin:begin + block_size]
                variance += weight * (p @ ((Z - mean) ** 2))
        scale = np.sqrt(variance); scale[(scale == 0) | constant] = 1.; scale[0] = 1.
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise FloatingPointError('Direct fitting scaler exceeds finite numeric domain')
    gram = np.eye(DIMENSION); gram[0, 0] = 0.; rhs = np.zeros(DIMENSION)
    loss_mass = 0.; normal_blocks = 0
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for r, weight in zip(records, weights):
            if r.prepared.is_census:
                continue
            loss_mass += weight * fsum(float(p) for p in r.p)
            for begin in range(0, len(r.p), block_size):
                Z = (r.Z[begin:begin + block_size] - mean) / scale
                w = weight * r.p[begin:begin + block_size]
                gram += Z.T @ (w[:, None] * Z)
                rhs += r.target_T * (w @ Z); normal_blocks += 1
    if loss_mass == 0:
        beta = np.zeros(DIMENSION); residual = 0.; solves = 0
    else:
        beta = np.linalg.solve(gram, rhs); solves = 1
        denominator = max(1., float(np.linalg.norm(gram, np.inf) * np.linalg.norm(beta, np.inf)
                                   + np.linalg.norm(rhs, np.inf)))
        residual = float(np.linalg.norm(gram @ beta - rhs, np.inf) / denominator)
        if not np.isfinite(beta).all() or not np.isfinite(residual) or residual > 1e-8:
            raise ArithmeticError('Direct normal equations fail at fixed lambda1')
    metadata = {'allowed_fit_sources': allowed, 'held_sources': held, 'evidence_kind': evidence_kind,
        'source_ROI_counts': dict(source_counts), 'lambda': RIDGE_PENALTY,
        'feature_schema': DIRECT_FEATURE_NAMES, 'policy_identities': sorted(policies),
        'implementation_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_ancestry': [asdict(ancestry[k]) for k in sorted(ancestry)],
        'fitting_records': [{'source_group': r.prepared.design.source_group,
            'roi_id': r.prepared.design.query_id, 'context_identity': r.prepared.identity,
            'geometry_fingerprint': r.prepared.design.fingerprint,
            'H_identity': r.prepared.image_context.identity, 'policy_identity': r.policy_identity,
            'Z_hash': _array_hash(r.Z), 'actual_p': r.p.tolist(), 'p_hash': _array_hash(r.p),
            'target_T': r.target_T, 'original_ROI_weight': weight, 'census': r.prepared.is_census}
            for r, weight in zip(records, weights)],
        'zero_scale_columns': np.flatnonzero((variance == 0) | constant).tolist(),
        'intercept': 'unscaled/unpenalized',
        'census': 'known-T bypass; zero loss; original source/ROI mass in scaler',
        'stacking': 'moment/scalers trained on same fitting bank; no cross-fit claim',
        'noRNA_binding': 'upstream state binding; compiler checks same-S internal law only',
        'range_projection': 'optional observed-edge min/max; zero additional fit; no universal risk claim',
        'cost': {'fitting_objects': 1, 'learned_components': 2,
            'scientific_fitting_objects': int(evidence_kind == 'scientific'),
            'closed_solves': solves, 'closed_form_solves': solves, 'optimizer_updates': 0,
            'normal_relative_residual': residual, 'state_rows': sum(len(r.p) for r in records),
            'normal_blocks': normal_blocks, 'block_size': block_size, 'loss_mass': loss_mass,
            'census_mass': sum(w for r, w in zip(records, weights) if r.prepared.is_census),
            'seconds': perf_counter() - started}}
    return DirectState(mean, scale, beta, identity, metadata)


def load_direct_state(directory):
    directory = Path(directory); meta, path = directory / 'model.json', directory / 'arrays.npz'
    if meta.stat().st_size > 8 * 1024 ** 2 or path.stat().st_size > 32768:
        raise ValueError('Direct snapshot exceeds finite cap')
    record = json.loads(meta.read_text(encoding='utf-8'))
    if (record.pop('metadata_hash', None) != _hash(record) or record.pop('schema', None) != _SCHEMA
            or record.pop('arrays_sha256', None) != sha256(path.read_bytes()).hexdigest()):
        raise ValueError('Direct snapshot integrity/schema differs')
    identity = record.pop('identity')
    if set(record) != {'feature_identity', 'metadata'}:
        raise ValueError('Unexpected direct snapshot metadata')
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) != 3 or sum(v.file_size for v in archive.infolist()) > 32768:
            raise ValueError('Expanded direct snapshot exceeds finite cap')
    with np.load(path, allow_pickle=False, max_header_size=16384) as arrays:
        if set(arrays.files) != {'mean', 'scale', 'coefficients'}:
            raise ValueError('Unexpected direct snapshot arrays')
        state = DirectState(**record, **{k: arrays[k] for k in arrays.files})
    if state.identity != identity:
        raise ValueError('Direct state identity changed on reload')
    return state
