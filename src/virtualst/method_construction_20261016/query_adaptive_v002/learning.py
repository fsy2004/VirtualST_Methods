"""Convex pilot-conditioned contrast learning on declared fitting populations.

Pairs are dependent training labels inside source/ROI populations, not patients.
Deployment reads one typed pilot only.  The fitted loss targets a squared
difference moment; its finite feature/radius family need not recover that moment.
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

from ..query_sampling_v001.inference import SIX_GENE_IDS
from ..query_sampling_v001.learning import InputAncestry
from .contract import AdaptiveCounts, PreparedContext
from . import features

_SCHEMA = 'virtualst.query_adaptive_v002.conditional_contrast.v1'
DIMENSION = 260
PENALTY = .001
RADIUS = 10.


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
    a = np.ascontiguousarray(value, dtype=np.float64)
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _array_hash(value):
    a = np.ascontiguousarray(value, dtype=np.float64)
    return _hash({'shape': a.shape, 'dtype': a.dtype.str,
                  'sha256': sha256(a.tobytes()).hexdigest()})


def _source_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class MomentFitOptions:
    max_steps: int = 500
    max_seconds: float = 60.
    max_halvings: int = 40
    relative_gap_tolerance: float = 1e-6
    lambda_m: float = PENALTY
    radius: float = RADIUS

    def __post_init__(self):
        if type(self.max_steps) is not int or not 0 <= self.max_steps <= 500:
            raise ValueError('At most500 accepted projected steps')
        if type(self.max_halvings) is not int or not 0 <= self.max_halvings <= 40:
            raise ValueError('At most40 backtracking halvings per step')
        if (isinstance(self.max_seconds, (bool, np.bool_))
                or not np.isfinite(self.max_seconds) or not 0 <= self.max_seconds <= 60):
            raise ValueError('At most60 seconds, checked between finite operations')
        if (self.relative_gap_tolerance != 1e-6 or self.lambda_m != PENALTY
                or self.radius != RADIUS):
            raise ValueError('Fixed gap1e-6, lambda.001 and radius10')


def contrast_objective_and_gradient(X, y, weights, theta):
    """Equation11/12; this pure numeric API contains no data loading or fitting."""
    for value in (X, y, weights, theta):
        if np.iscomplexobj(value):
            raise ValueError('Real contrast objective inputs required')
    X, y, weights, theta = (np.asarray(v, dtype=np.float64)
                             for v in (X, y, weights, theta))
    if (X.ndim != 2 or X.shape[1] != DIMENSION or y.shape != (len(X),)
            or weights.shape != y.shape or theta.shape != (DIMENSION,)
            or not len(X) or any(not np.isfinite(v).all() for v in (X, y, weights, theta))
            or np.any(y < 0) or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)
            or np.linalg.norm(theta) > RADIUS + 1e-12
            or np.any(np.linalg.norm(X, axis=1) > 1 + 1e-12)):
        raise ValueError('Normalized finite nonnegative pairs and feasible bounded features/theta required')
    return _objective_gradient(X, y, weights, theta)


def _objective_gradient(X, y, weights, theta):
    eta = X @ theta
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        fitted = y * np.exp(-eta)
        loss = float(weights @ (fitted + eta) + PENALTY * (theta @ theta) / 2)
        gradient = X.T @ (weights * (1 - fitted)) + PENALTY * theta
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise ValueError('Contrast objective exceeds finite numeric representation')
    return loss, gradient


def _project(theta):
    norm = float(np.linalg.norm(theta))
    return theta if norm <= RADIUS else theta * (RADIUS / norm)


def _solve(X, y, weights, options, started):
    theta = np.zeros(DIMENSION)
    loss, gradient = _objective_gradient(X, y, weights, theta)
    evaluations = 1
    # Gradient itself is a legal normal-cone subgradient, including at theta0.
    residual = gradient.copy()
    gap = float(residual @ residual) / (2 * PENALTY)
    accepted = trials = rejected = 0
    initial_trace_bound = float(weights @ (y * np.einsum('ij,ij->i', X, X))) + PENALTY
    L = max(PENALTY, initial_trace_bound)
    trace = []
    status = 'MAX_STEPS_UNRESOLVED'
    while True:
        relative = gap / max(1., abs(loss))
        if relative <= options.relative_gap_tolerance:
            status = 'CONVERGED'; break
        if accepted >= options.max_steps:
            status = 'MAX_STEPS_UNRESOLVED'; break
        if perf_counter() - started >= options.max_seconds:
            status = 'TIME_CAP_UNRESOLVED'; break
        trial_L = max(PENALTY, L / 2)
        found = False
        for _ in range(options.max_halvings + 1):
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            proposed = _project(theta - gradient / trial_L)
            proposed_loss, proposed_gradient = _objective_gradient(X, y, weights, proposed)
            evaluations += 1; trials += 1
            if perf_counter() - started >= options.max_seconds:
                rejected += 1
                status = 'TIME_CAP_UNRESOLVED'; break
            delta = proposed - theta
            majorant = loss + gradient @ delta + trial_L * (delta @ delta) / 2
            slack = 1e-13 * max(1., abs(loss), abs(majorant))
            if proposed_loss <= majorant + slack and proposed_loss <= loss + slack:
                residual = proposed_gradient - gradient + trial_L * (theta - proposed)
                theta, loss, gradient = proposed, proposed_loss, proposed_gradient
                L = trial_L; accepted += 1
                gap = float(residual @ residual) / (2 * PENALTY)
                trace.append((accepted, loss, gap, L))
                found = True; break
            rejected += 1; trial_L *= 2
        if not found:
            if status != 'TIME_CAP_UNRESOLVED':
                status = 'BACKTRACKING_EXHAUSTED_UNRESOLVED'
            break
    return theta, {'status': status, 'loss': loss, 'objective': loss,
        'gap_bound': gap, 'relative_gap': gap / max(1., abs(loss)),
        'accepted_steps': accepted, 'trial_steps': trials, 'rejected_trials': rejected,
        'objective_gradient_evaluations': evaluations, 'trace': trace,
        'initial_zero_point_trace_bound': initial_trace_bound,
        'global_Lipschitz_bound': np.exp(RADIUS) * (initial_trace_bound - PENALTY) + PENALTY,
        'normal_cone_residual': residual.tolist(),
        'certificate_kind': 'computed_projected_gradient_normal_cone_residual',
        'gap_boundary': 'floating-point feasible normal-cone residual / (2lambda); not interval-certified arithmetic'}


def _uniform_time_cap(y, weights):
    # At theta0 the full-bank objective is E[y] and grad0=E[(1-y)phi].
    # ||phi||<=1 gives this certificate without completing expensive feature
    # construction.  This returns the same feasible uniform policy, not a fit
    # to the subset of pairs compiled before the time boundary.
    norm_bound = float(weights @ np.abs(1 - y))
    loss = float(weights @ y)
    gap = norm_bound ** 2 / (2 * PENALTY)
    return np.zeros(DIMENSION), {'status': 'TIME_CAP_UNRESOLVED', 'loss': loss,
        'objective': loss, 'gap_bound': gap, 'relative_gap': gap / max(1., abs(loss)),
        'accepted_steps': 0, 'trial_steps': 0, 'rejected_trials': 0,
        'objective_gradient_evaluations': 0, 'trace': [], 'normal_cone_residual': None,
        'gradient_norm_upper_bound': norm_bound,
        'certificate_kind': 'complete_bank_bounded_feature_gradient_at_uniform_theta0',
        'gap_boundary': '||grad0||<=sum(w*abs(1-y)) from ||phi||<=1; strong gap bound, not a partial-bank fit or interval-certified arithmetic'}


@dataclass(frozen=True, eq=False, kw_only=True)
class MomentState:
    theta: np.ndarray
    sigma2: float
    zero_contrast: bool
    no_rna: bool
    scaler: features.FeatureScaler
    allowed_fit_sources: tuple[str, ...]
    held_sources: tuple[str, ...]
    evidence_kind: str
    options: MomentFitOptions
    input_ancestry: tuple[InputAncestry, ...]
    fitting_records: tuple
    fit_info: Mapping
    implementation_sha256: str
    _binding: tuple = field(init=False, repr=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if type(self.scaler) is not features.FeatureScaler or type(self.options) is not MomentFitOptions:
            raise TypeError('Typed shared fitted scaler and finite options required')
        self.scaler.validate_binding()
        if (np.iscomplexobj(self.theta) or np.shape(self.theta) != (DIMENSION,)
                or not np.isfinite(self.theta).all() or np.linalg.norm(self.theta) > RADIUS + 1e-12):
            raise ValueError('Feasible finite260 theta required')
        if type(self.no_rna) is not bool or type(self.zero_contrast) is not bool:
            raise ValueError('Explicit noRNA/zero-contrast states required')
        if (not np.isfinite(self.sigma2) or self.sigma2 < 0
                or self.zero_contrast != (self.sigma2 == 0)
                or (self.zero_contrast and np.any(self.theta != 0))):
            raise ValueError('Exactlyzero contrast uses exactzero theta/sigma2')
        if self.no_rna and np.any(np.asarray(self.theta)[39:] != 0):
            raise ValueError('noRNA refit cannot contain molecular/interaction coefficients')
        allowed, held = tuple(self.allowed_fit_sources), tuple(self.held_sources)
        if (not allowed or len(set(allowed)) != len(allowed) or len(set(held)) != len(held)
                or set(allowed) & set(held) or self.evidence_kind not in ('constructed', 'scientific')):
            raise ValueError('Explicit disjoint fitting boundary required')
        if (allowed != tuple(self.scaler.allowed_fit_sources) or held != tuple(self.scaler.held_sources)
                or self.evidence_kind != self.scaler.evidence_kind):
            raise ValueError('Shared scaler fitting boundary must match model exactly')
        ancestry = tuple(self.input_ancestry)
        if (not ancestry or any(type(a) is not InputAncestry or a.source_group not in allowed for a in ancestry)
                or {a.modality for a in ancestry} != {'h_only', 'training_truth'}
                or len({a.input_id for a in ancestry}) != len(ancestry)):
            raise ValueError('Unique fitting H/truth ancestry required')
        records = tuple(self.fitting_records)
        if not records or {r['source_group'] for r in records} != set(allowed):
            raise ValueError('Original population fitting records required')
        info = dict(self.fit_info)
        statuses = ('CONVERGED', 'ZERO_CONTRAST_MODEL', 'MAX_STEPS_UNRESOLVED',
                    'TIME_CAP_UNRESOLVED', 'BACKTRACKING_EXHAUSTED_UNRESOLVED')
        if (info.get('status') not in statuses or not 0 <= info.get('accepted_steps', -1) <= 500
                or any(not np.isfinite(info.get(k, np.nan)) or info[k] < 0 for k in
                       ('gap_bound', 'relative_gap', 'elapsed_seconds', 'original_zero_pair_mass'))
                or not np.isfinite(info.get('loss', np.nan))
                or info['relative_gap'] != info['gap_bound'] / max(1., abs(info['loss']))
                or (self.zero_contrast != (info['status'] == 'ZERO_CONTRAST_MODEL'))):
            raise ValueError('Explicit finite status/gap/work required')
        object.__setattr__(self, 'theta', _ro(self.theta))
        object.__setattr__(self, 'allowed_fit_sources', allowed)
        object.__setattr__(self, 'held_sources', held)
        object.__setattr__(self, 'input_ancestry', ancestry)
        object.__setattr__(self, 'fitting_records', _freeze(records))
        object.__setattr__(self, 'fit_info', _freeze(info))
        object.__setattr__(self, 'identity', _hash(self.metadata()))
        names = ('theta', 'sigma2', 'zero_contrast', 'no_rna', 'scaler', 'allowed_fit_sources',
                 'held_sources', 'evidence_kind', 'options', 'input_ancestry', 'fitting_records',
                 'fit_info', 'implementation_sha256', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Fitted state field replaced after immutable binding')
        self.scaler.validate_binding()

    def conditional_scores(self, design, context, pilot_index, pilot_counts):
        self.validate_binding()
        X, _, _ = features.compile_pair_features(design, context, pilot_index, pilot_counts,
                                                  self.scaler, no_rna=self.no_rna)
        scores = np.ones(design.n_edges) if self.zero_contrast else np.exp(X @ self.theta)
        scores[pilot_index] = 0.
        return _ro(scores)

    def prepare_policy(self, prepared):
        """Bind frozen model/scaler to one checked RNA-blind context before assay."""
        return PreparedMomentPolicy(self, prepared)

    @property
    def cost(self):
        return {'fitting_objects': 1, 'learned_components': 2,
            'component_definition': 'one training sigma2 and one260parameter contrast regressor; shared scaler charged separately',
            'scientific_fitting_objects': int(self.evidence_kind == 'scientific'),
            'accepted_projected_steps': self.fit_info['accepted_steps'],
            'trial_steps': self.fit_info['trial_steps'],
            'objective_gradient_evaluations': self.fit_info['objective_gradient_evaluations'],
            'optimizer_type': 'projected_gradient_quadratic_majorization; not AdamW/FW',
            'closed_form_solves': 0, 'total_seconds': self.fit_info['elapsed_seconds']}

    def metadata(self):
        return {'schema': _SCHEMA, 'theta_hash': _array_hash(self.theta), 'sigma2': self.sigma2,
            'zero_contrast': self.zero_contrast, 'no_rna': self.no_rna, 'scaler_identity': self.scaler.identity,
            'allowed_fit_sources': self.allowed_fit_sources, 'held_sources': self.held_sources,
            'evidence_kind': self.evidence_kind, 'options': asdict(self.options),
            'input_ancestry': [asdict(a) for a in self.input_ancestry],
            'fitting_records': self.fitting_records, 'fit_info': self.fit_info,
            'feature_schema': 'pilot-contrast260-v002', 'implementation_sha256': self.implementation_sha256}

    def save(self, directory):
        self.validate_binding()
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        self.scaler.save(directory / 'scaler')
        arrays = directory / 'theta.npz'
        with arrays.open('xb') as stream:
            np.savez(stream, theta=self.theta)
        record = self.metadata()
        record.update(identity=self.identity, arrays_sha256=sha256(arrays.read_bytes()).hexdigest())
        record['metadata_hash'] = _hash(record)
        path = directory / 'model.json'
        path.write_text(json.dumps(_plain(record), sort_keys=True, allow_nan=False), encoding='utf-8')
        if load_moment_state(directory).identity != self.identity:
            raise RuntimeError('Conditional moment persistence changed model identity')
        return path

    @classmethod
    def load(cls, directory):
        return load_moment_state(directory)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedMomentPolicy:
    """Explicit per-ROI H cache, never a pilot/RNA or global object-ID cache.

    The identity remains the original fitted model identity.  Context and scaler
    bindings are checked separately against exact captured objects on every use.
    """
    state: MomentState
    prepared: PreparedContext
    pair_features: features.PreparedPairFeatures = field(init=False, repr=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.state) is not MomentState or type(self.prepared) is not PreparedContext:
            raise TypeError('Exact fitted MomentState and PreparedContext required')
        self.state.validate_binding(); self.prepared.validate_binding()
        pair_features = features.prepare_pair_features(self.prepared, self.state.scaler)
        object.__setattr__(self, 'pair_features', pair_features)
        object.__setattr__(self, 'identity', self.state.identity)
        names = ('state', 'prepared', 'pair_features', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    @property
    def no_rna(self):
        return self.state.no_rna

    @property
    def scaler(self):
        return self.state.scaler

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Prepared policy field replaced after immutable binding')
        self.state.validate_binding(); self.pair_features.validate_binding()
        if (self.pair_features.prepared is not self.prepared
                or self.pair_features.scaler is not self.state.scaler):
            raise ValueError('Prepared policy context/scaler differs from captured bundle')

    def __call__(self, pilot_index, pilot_counts):
        self.validate_binding()
        X, _, _ = self.pair_features.compile(pilot_index, pilot_counts, no_rna=self.no_rna)
        scores = np.ones(self.prepared.design.n_edges) if self.state.zero_contrast else np.exp(X @ self.state.theta)
        scores[pilot_index] = 0.
        return _ro(scores)

    def conditional_scores(self, design, context, pilot_index, pilot_counts):
        self.validate_binding()
        if design is not self.prepared.design or context is not self.prepared.image_context:
            raise ValueError('Prepared policy accepts only its exact captured geometry/H objects')
        return self(pilot_index, pilot_counts)


def fit_conditional_contrast(records, scaler, *, allowed_fit_sources, held_sources,
                             evidence_kind, no_rna=False, options=None):
    started = perf_counter()
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Source boundaries must be identity sequences')
    allowed_fit_sources, held_sources = tuple(allowed_fit_sources), tuple(held_sources)
    options = MomentFitOptions() if options is None else options
    if type(options) is not MomentFitOptions or type(no_rna) is not bool:
        raise TypeError('Typed fitting options and explicit noRNA flag required')
    if evidence_kind == 'scientific' and options != MomentFitOptions():
        raise ValueError('Scientific fitting uses full finite prospective defaults')
    records = features.validate_training_records(records, allowed_fit_sources=allowed_fit_sources,
                       held_sources=held_sources, evidence_kind=evidence_kind)
    if type(scaler) is not features.FeatureScaler:
        raise TypeError('Shared train-only FeatureScaler required')
    scaler.validate_records(records, allowed_fit_sources=allowed_fit_sources,
                            held_sources=held_sources, evidence_kind=evidence_kind)
    counts_by_source = Counter(r.source_group for r in records)
    n_sources = len(counts_by_source)
    Xs, ds, ws, fitted, populations = [], [], [], [], []
    zero_mass = 0.
    for record in records:
        design = record.design; n = design.n_edges
        mass = 1. / (n_sources * counts_by_source[record.source_group])
        targets = features.raw_edge_targets(design, record.counts, observed=record.observed)
        fitted.append({'source_group': record.source_group, 'roi_id': record.roi_id,
            'geometry_fingerprint': design.fingerprint, 'H_identity': record.image_context.identity,
            'counts_hash': _array_hash(record.counts), 'n_edges': n, 'n_pairs': n * (n - 1),
            'observed_mask_hash': _hash({'shape': record.observed.shape,
                'dtype': record.observed.dtype.str, 'sha256': sha256(record.observed.tobytes()).hexdigest()}),
            'n_unobserved_inactive_entries': int(np.sum(~record.observed)),
            'original_risk_weight': mass, 'pair_weight_before_normalization': mass / (n * (n - 1)) if n >= 2 else 0.})
        if n < 2:
            zero_mass += mass; continue
        populations.append((record, targets))
        for i in range(n):
            keep = np.arange(n) != i
            ds.append((targets[keep] - targets[i]) ** 2)
            ws.append(np.full(n - 1, mass / (n * (n - 1))))
    ancestry = {}
    for record in records:
        for item in record.input_ancestry:
            ancestry[item.input_id] = item
    if ds:
        differences = np.concatenate(ds); weights = np.concatenate(ws)
        pair_mass = float(weights.sum()); weights /= pair_mass
        sigma2 = float(weights @ differences)
    else:
        weights = differences = np.empty(0); sigma2 = 0.; pair_mass = 0.
    if not np.isfinite(sigma2):
        raise ValueError('Training contrast scale exceeds finite representation')
    compiled_pairs = 0
    if sigma2 == 0:
        theta = np.zeros(DIMENSION)
        info = {'status': 'ZERO_CONTRAST_MODEL', 'loss': 0., 'objective': 0., 'gap_bound': 0.,
            'relative_gap': 0., 'accepted_steps': 0, 'trial_steps': 0, 'rejected_trials': 0,
            'objective_gradient_evaluations': 0, 'trace': [], 'normal_cone_residual': [0.] * DIMENSION,
            'certificate_kind': 'exact_zero_contrast',
            'gap_boundary': 'exact zero training contrast; uniform score policy, not an optimization certificate for a missing target'}
    else:
        expired = False
        for record, targets in populations:
            design = record.design; n = design.n_edges
            if perf_counter() - started >= options.max_seconds:
                expired = True; break
            prepared = PreparedContext(design, record.image_context)
            pair_features = features.prepare_pair_features(prepared, scaler)
            positions = {v: j for j, v in enumerate(design.support_ids)}
            for i in range(n):
                if perf_counter() - started >= options.max_seconds:
                    expired = True; break
                endpoints = design.edge_ids[i]
                pilot = AdaptiveCounts(design.fingerprint, endpoints, SIX_GENE_IDS,
                    record.counts[[positions[v] for v in endpoints]], prepared.identity,
                    'fitting-pilot:' + record.roi_id + ':' + str(i), 'pilot')
                X, _, _ = pair_features.compile(i, pilot, no_rna=no_rna)
                Xs.append(X[np.arange(n) != i]); compiled_pairs += n - 1
            if expired:
                break
        if expired or perf_counter() - started >= options.max_seconds:
            theta, info = _uniform_time_cap(differences / sigma2, weights)
        else:
            theta, info = _solve(np.concatenate(Xs), differences / sigma2, weights, options, started)
    info.update(elapsed_seconds=perf_counter() - started, original_zero_pair_mass=zero_mass,
        original_nonempty_pair_mass=pair_mass, n_pairs=len(differences),
        n_compiled_pairs=compiled_pairs, n_original_rois=len(records),
        source_weights={s: 1 / n_sources for s in sorted(counts_by_source)},
        training_weight_policy='source_equal_ROI_uniform_ordered_distinct_original_pairs; nonempty pair weights normalized once',
        time_boundary='complete source validation/scalar scale pass charged; checks before each native pilot feature compile and finite solver operation; final state serialization/validation separate',
        sigma2_units='captured-count-fourth', no_rna_refitted=no_rna,
        shared_scaler_identity=scaler.identity)
    return MomentState(theta=theta, sigma2=sigma2, zero_contrast=sigma2 == 0., no_rna=no_rna,
        scaler=scaler, allowed_fit_sources=scaler.allowed_fit_sources, held_sources=scaler.held_sources,
        evidence_kind=evidence_kind, options=options,
        input_ancestry=tuple(ancestry[k] for k in sorted(ancestry)), fitting_records=tuple(fitted),
        fit_info=info, implementation_sha256=_source_hash())


def load_moment_state(directory):
    directory = Path(directory); path = directory / 'model.json'; arrays = directory / 'theta.npz'
    if path.stat().st_size > 8 * 1024 ** 2 or arrays.stat().st_size > 65536:
        raise ValueError('Conditional moment artifact exceeds bounded allocation')
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.pop('metadata_hash', None) != _hash(record) or record.get('schema') != _SCHEMA:
        raise ValueError('Conditional moment metadata integrity/schema failure')
    identity = record.pop('identity'); expected = record.pop('arrays_sha256')
    if sha256(arrays.read_bytes()).hexdigest() != expected:
        raise ValueError('Conditional moment array byte integrity failure')
    with zipfile.ZipFile(arrays) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].filename != 'theta.npy' or members[0].file_size > 8192:
            raise ValueError('Conditional moment archive members/allocation failure')
    with np.load(arrays, allow_pickle=False, max_header_size=16384) as saved:
        theta = saved['theta']
    if theta.dtype != np.float64 or theta.shape != (DIMENSION,) or _array_hash(theta) != record.pop('theta_hash'):
        raise ValueError('Conditional moment theta dtype/shape/content failure')
    if record['implementation_sha256'] != _source_hash():
        raise ValueError('Conditional moment implementation changed')
    scaler = features.FeatureScaler.load(directory / 'scaler')
    if scaler.identity != record.pop('scaler_identity'):
        raise ValueError('Conditional moment scaler identity mismatch')
    if record.pop('feature_schema') != 'pilot-contrast260-v002':
        raise ValueError('Conditional moment feature schema mismatch')
    record.pop('schema')
    record['options'] = MomentFitOptions(**record['options'])
    record['input_ancestry'] = tuple(InputAncestry(**a) for a in record['input_ancestry'])
    state = MomentState(theta=theta, scaler=scaler, **record)
    if state.identity != identity:
        raise ValueError('Conditional moment identity changed on reload')
    return state
