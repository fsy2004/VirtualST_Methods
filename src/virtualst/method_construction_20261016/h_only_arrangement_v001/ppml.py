"""Raw-count two-way PPML mean control with an exact extended support face.

Section nuisance effects are profiled at each current H-only field and never
become deployment inputs. A finite nuisance profile is not generally unbiased
across small sections; correct-mean PPML's true-nuisance population identity is
a different statement. Nonfinite/unresolved profiles fail closed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter

import numpy as np
import torch

from .contract import MAX_EXACT_COUNT, validate_training_sections
from .kernel import prepare_overlap_kernel
from .model import ArrangementNet
from .scaler import HScaler, fit_scaler
from .utils import array_hash, digest, frozen, plain, readonly


@dataclass(frozen=True)
class ProfileOptions:
    max_sweeps: int = 1000
    max_seconds: float = 5.
    margin_tolerance: float = 1e-10

    def __post_init__(self):
        if type(self.max_sweeps) is not int or not 0 <= self.max_sweeps <= 1000:
            raise ValueError('Log-IPF permits at most1000 prospective sweeps')
        if (type(self.max_seconds) not in (int, float) or not np.isfinite(self.max_seconds)
                or not 0 <= self.max_seconds <= 5 or self.margin_tolerance != 1e-10):
            raise ValueError('Log-IPF requires at most5s and fixed margin tolerance1e-10')


@dataclass(frozen=True)
class PPMLFitOptions:
    max_steps: int = 100
    max_seconds: float = 60.
    learning_rate: float = .001
    penalty: float = .001
    width: int = 64
    seed: int = 20261017
    profile: ProfileOptions = field(default_factory=ProfileOptions)

    def __post_init__(self):
        if type(self.max_steps) is not int or not 0 <= self.max_steps <= 100:
            raise ValueError('At most100 finite neural updates permitted')
        if (type(self.max_seconds) not in (int, float) or not np.isfinite(self.max_seconds)
                or not 0 <= self.max_seconds <= 60 or self.learning_rate != .001
                or self.penalty != .001 or self.width != 64 or self.seed != 20261017
                or type(self.profile) is not ProfileOptions):
            raise ValueError('Declared60s/width64/seed20261017/lr.001/L2.001/profile contract required')


def _scc(adjacency):
    """Iterative Kosaraju: no recursion-depth or SciPy dependency."""
    n = len(adjacency); reverse = [[] for _ in range(n)]
    for first, row in enumerate(adjacency):
        for second in row:
            reverse[second].append(first)
    seen, order = set(), []
    for start in range(n):
        if start in seen:
            continue
        seen.add(start); stack = [(start, iter(adjacency[start]))]
        while stack:
            node, iterator = stack[-1]
            child = next(iterator, None)
            if child is None:
                order.append(node); stack.pop()
            elif child not in seen:
                seen.add(child); stack.append((child, iter(adjacency[child])))
    labels = np.full(n, -1, dtype=np.int64); component = 0
    for start in reversed(order):
        if labels[start] >= 0:
            continue
        labels[start] = component; stack = [start]
        while stack:
            node = stack.pop()
            for child in reverse[node]:
                if labels[child] < 0:
                    labels[child] = component; stack.append(child)
        component += 1
    return labels


def _face(counts, observed):
    n, G = counts.shape; adjacency = [[] for _ in range(n + G)]
    rows, genes = np.nonzero(observed)
    for i, g in zip(rows, genes):
        adjacency[int(i)].append(n + int(g))
        if counts[i, g] > 0:
            adjacency[n + int(g)].append(int(i))
    labels = _scc(adjacency)
    active = observed & (labels[:n, None] == labels[None, n:])
    forced = observed & ~active
    if np.any(counts[forced] != 0):
        raise ArithmeticError('Residual graph incorrectly removed a positive observed count')
    ar, ag = active.any(axis=1), active.any(axis=0)
    components = tuple((np.flatnonzero(ar & (labels[:n] == label)),
                        np.flatnonzero(ag & (labels[n:] == label)))
                       for label in np.unique(labels[:n][ar]))
    rank = int(active.sum() - ar.sum() - ag.sum() + len(components))
    return active, forced, components, rank


def _lse(values):
    maximum = float(np.max(values))
    return maximum + float(np.log(np.exp(values - maximum).sum()))


@dataclass(frozen=True, slots=True, eq=False)
class PPMLProfile:
    mu: np.ndarray
    active: np.ndarray
    forced_zero: np.ndarray
    gradient: np.ndarray
    row_effects: np.ndarray
    gene_effects: np.ndarray
    status: str
    loss: float | None
    row_margin_error: float | None
    column_margin_error: float | None
    gauge_residual: float | None
    shape_rank: int
    receipt: dict
    identity: str = field(init=False)

    def __post_init__(self):
        if self.status not in ('RESOLVED', 'NO_SHAPE_INFORMATION', 'UNRESOLVED', 'NONFINITE'):
            raise ValueError('Explicit extended-profile status required')
        for name in ('mu', 'gradient', 'row_effects', 'gene_effects'):
            object.__setattr__(self, name, readonly(getattr(self, name)))
        for name in ('active', 'forced_zero'):
            object.__setattr__(self, name, readonly(getattr(self, name), dtype=bool))
        object.__setattr__(self, 'receipt', frozen(plain(self.receipt)))
        object.__setattr__(self, 'identity', digest({'status': self.status, 'receipt': self.receipt,
            'arrays': {name: array_hash(getattr(self, name)) for name in
                       ('mu', 'active', 'forced_zero', 'gradient', 'row_effects', 'gene_effects')}}))


def profile_table(f, counts, observed, options=None):
    """SCC extended-face profile; original observed denominator is never reduced.

    Unknown count placeholders outside observed are never read. Outside-mask mu
    is NaN, its gradient zero; observed forced zeros are exactly mu=gradient=0.
    Finite alpha/beta are returned only on active rows/genes. No epsilon, count
    rounding, nuisance ridge or finite approximation to a boundary is inserted.
    """
    started = perf_counter(); options = ProfileOptions() if options is None else options
    if type(options) is not ProfileOptions:
        raise TypeError('Declared bounded ProfileOptions required')
    f, counts, observed = np.asarray(f), np.asarray(counts), np.asarray(observed)
    if (f.dtype.kind not in 'iuf' or counts.dtype.kind not in 'iuf' or f.ndim != 2
            or not all(f.shape) or counts.shape != f.shape or observed.shape != f.shape
            or observed.dtype != np.bool_):
        raise ValueError('Aligned real f/raw counts and explicit boolean observation matrix required')
    y = counts[observed]
    if (not np.isfinite(y).all() or np.any(y < 0) or np.any(y > MAX_EXACT_COUNT)
            or np.any(y != np.floor(y))):
        raise ValueError('Observed PPML entries must be finite nonnegative raw integers, never rounded')
    f = np.asarray(f, dtype=np.float64)
    # Mask before every count operation: unknown placeholders remain outside the
    # residual graph and all margin arithmetic.
    Y = np.zeros(f.shape); Y[observed] = y
    active, forced, components, rank = _face(Y, observed)
    row_target, col_target = Y.sum(axis=1), Y.sum(axis=0)
    alpha, beta = np.full(f.shape[0], np.nan), np.full(f.shape[1], np.nan)
    ar, ag = np.flatnonzero(active.any(axis=1)), np.flatnonzero(active.any(axis=0))
    alpha[ar] = 0.; beta[ag] = 0.
    mu = np.full(f.shape, np.nan); mu[observed] = 0.
    gradient = np.zeros(f.shape); sweeps = 0
    status, loss, row_error, col_error, gauge = 'UNRESOLVED', None, None, None, None
    reason = 'SWEEP_CAP'
    row_genes = {int(i): np.flatnonzero(active[i]) for i in ar}
    gene_rows = {int(g): np.flatnonzero(active[:, g]) for g in ag}
    if not np.isfinite(f[observed]).all():
        status, reason = 'NONFINITE', 'NONFINITE_CURRENT_FIELD'
    elif not active.any():
        status, loss, row_error, col_error, gauge = 'NO_SHAPE_INFORMATION', 0., 0., 0., 0.
        reason = 'EMPTY_ACTIVE_FACE'
    else:
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                for _ in range(options.max_sweeps):
                    if perf_counter() - started >= options.max_seconds:
                        reason = 'TIME_CAP'; break
                    for i in ar:
                        genes = row_genes[int(i)]
                        alpha[i] = np.log(row_target[i]) - _lse(beta[genes] + f[i, genes])
                    for g in ag:
                        rows = gene_rows[int(g)]
                        beta[g] = np.log(col_target[g]) - _lse(alpha[rows] + f[rows, g])
                    for rows, genes in components:
                        center = beta[genes].mean()
                        beta[genes] -= center; alpha[rows] += center
                    eta = f[active] + np.broadcast_to(alpha[:, None], f.shape)[active] + np.broadcast_to(beta[None, :], f.shape)[active]
                    fitted = np.exp(eta)
                    if not np.isfinite(fitted).all() or np.any(fitted <= 0):
                        raise FloatingPointError('Active-face mean overflow/underflow')
                    mu[active] = fitted; sweeps += 1
                    row_error = float(np.max(np.abs(np.nansum(mu, axis=1) - row_target) / np.maximum(1., row_target)))
                    col_error = float(np.max(np.abs(np.nansum(mu, axis=0) - col_target) / np.maximum(1., col_target)))
                    gauge = max(float(abs(beta[genes].mean())) for _, genes in components)
                    loss = float(np.sum(fitted - Y[active] * eta))
                    if not np.isfinite(loss) or not np.isfinite(alpha[ar]).all() or not np.isfinite(beta[ag]).all():
                        raise FloatingPointError('Nonfinite profile effects/objective')
                    gradient[active] = fitted - Y[active]
                    if max(row_error, col_error) <= options.margin_tolerance:
                        if perf_counter() - started >= options.max_seconds:
                            reason = 'TIME_CAP'; break
                        status = 'RESOLVED' if rank else 'NO_SHAPE_INFORMATION'
                        reason = 'MARGIN_TOLERANCE'; break
        except (FloatingPointError, OverflowError):
            status, reason, loss, row_error, col_error, gauge = 'NONFINITE', 'NONFINITE_LOG_IPF', None, None, None, None
    receipt = {'schema': 'h_only_arrangement_ppml_profile.v1', 'status': status, 'reason': reason,
        'n_observed': int(observed.sum()), 'n_active': int(active.sum()), 'n_forced_zero': int(forced.sum()),
        'n_components': len(components), 'shape_rank': rank, 'sweeps': sweeps,
        'elapsed_seconds': perf_counter() - started, 'row_margin_error': row_error,
        'column_margin_error': col_error, 'gauge_residual': gauge, 'loss': loss,
        'margin_error_rule': 'max absolute margin error divided by max(1, original margin); tolerance1e-10',
        'options': asdict(options), 'observed_hash': array_hash(observed),
        'observed_counts_hash': array_hash(y), 'observed_f_hash': array_hash(f[observed]),
        'face_rule': 'residual digraph row->gene for all observed; reverse iff positive; same SCC',
        'gauge_rule': 'mean beta zero separately in every active component',
        'time_boundary': 'checked between bounded sweeps; no hard interruption of a finite sweep'}
    return PPMLProfile(mu, active, forced, gradient, alpha, beta, status, loss,
                       row_error, col_error, gauge, rank, receipt)


@dataclass(frozen=True, slots=True, eq=False)
class PPMLFitResult:
    status: str
    deployment: object | None
    fit_info: dict
    identity: str = field(init=False)

    def __post_init__(self):
        if (self.status not in ('RESOLVED', 'UNRESOLVED', 'NONFINITE', 'ALL_NO_SHAPE_INFORMATION')
                or self.fit_info.get('status') != self.status
                or (self.deployment is not None) != (self.status == 'RESOLVED')):
            raise ValueError('Only fully resolved PPML fitting can release H-only deployment')
        object.__setattr__(self, 'fit_info', frozen(plain(self.fit_info)))
        object.__setattr__(self, 'identity', digest({'status': self.status, 'fit_info': self.fit_info,
            'deployment': None if self.deployment is None else self.deployment.identity}))

    @property
    def cost(self):
        return self.fit_info['cost']


def fit_ppml_mean(records, *, allowed_fit_sources, held_sources, evidence_kind='constructed', scaler=None, options=None):
    """Finite same-encoder raw-count PPML with fresh unpenalized nuisance fits.

    RESOLVED means the declared neural schedule finished with every current and
    final nuisance profile resolved. It is neither a neural optimality certificate
    nor a finite-section unbiasedness claim. No nuisance effects are exported.
    """
    started = perf_counter(); options = PPMLFitOptions() if options is None else options
    if type(options) is not PPMLFitOptions:
        raise TypeError('Declared finite PPMLFitOptions required')
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Fitting/held sources require explicit identity sequences, not strings')
    allowed_fit_sources, held_sources = tuple(allowed_fit_sources), tuple(held_sources)
    records = validate_training_sections(records, allowed_fit_sources=allowed_fit_sources,
        held_sources=held_sources, evidence_kind=evidence_kind)
    if scaler is None:
        scaler = fit_scaler(records, allowed_fit_sources=allowed_fit_sources, held_sources=held_sources, evidence_kind=evidence_kind)
        scaler_fits = 1
    else:
        scaler_fits = 0
        if type(scaler) is not HScaler:
            raise TypeError('Shared fitting-only HScaler required')
        scaler.validate_binding()
        expected = {(r.source_group, r.section_id, r.image.identity) for r in records}
        supplied = {(r['source_group'], r['section_id'], r['H_identity']) for r in scaler.metadata['fitting_records']}
        if (expected != supplied or set(allowed_fit_sources) != set(scaler.metadata['allowed_fit_sources'])
                or set(held_sources) != set(scaler.metadata['held_sources'])
                or evidence_kind != scaler.metadata['evidence_kind']):
            raise ValueError('PPML scaler must bind the exact fitting H population and boundary')
    sources = Counter(r.source_group for r in records)
    prepared, summaries, ancestry = [], [], {}
    for record in records:
        kernel = prepare_overlap_kernel(record.image)
        X = torch.tensor(np.array(scaler.transform(record.image, kernel)), dtype=torch.float64)
        count = int(record.observed.sum()); mass = 1 / (len(sources) * sources[record.source_group])
        prepared.append((record, X, mass / count if count else 0.))
        summaries.append({'source_group': record.source_group, 'section_id': record.section_id,
            'patient_id': record.image.patient_id, 'assay': record.image.assay,
            'H_identity': record.image.identity, 'training_identity': record.identity,
            'counts_hash': array_hash(record.counts), 'observed_hash': array_hash(record.observed),
            'count_units': record.count_units, 'count_transform': record.count_transform,
            'n_observed': count, 'original_section_weight': mass, 'observed_cell_weight': mass / count if count else 0.})
        for entry in record.input_ancestry:
            ancestry[entry.input_id] = asdict(entry)
    architecture = {'input_dim': scaler.descriptor_dim, 'n_genes': len(records[0].image.gene_ids),
                    'width': options.width, 'rank': 0, 'seed': options.seed, 'mode': 'mean_only'}
    network = ArrangementNet(**{k: v for k, v in architecture.items() if k != 'mode'})
    optimizer = torch.optim.AdamW(network.parameters(), lr=options.learning_rate, weight_decay=0.)
    profile_calls = profile_sweeps = gradient_evaluations = accepted = 0
    profile_seconds = 0.; latest_profiles = []; trace = []
    status, reason = 'RESOLVED', 'DECLARED_NEURAL_SCHEDULE_COMPLETE'

    def objective():
        nonlocal profile_calls, profile_sweeps, profile_seconds, latest_profiles
        raw = next(network.parameters()).sum() * 0; profiles = []
        for record, X, weight in prepared:
            remaining = options.max_seconds - (perf_counter() - started)
            if remaining <= 0:
                return None, None, 'UNRESOLVED', 'OVERALL_TIME_CAP'
            try:
                f, _ = network(X)
            except (FloatingPointError, OverflowError, ValueError):
                return None, None, 'NONFINITE', 'NONFINITE_CURRENT_NETWORK'
            bounded = replace(options.profile, max_seconds=min(options.profile.max_seconds, remaining))
            profile = profile_table(f.detach().numpy(), record.counts, record.observed, bounded)
            profile_calls += 1; profile_sweeps += profile.receipt['sweeps']; profile_seconds += profile.receipt['elapsed_seconds']
            profiles.append(profile)
            if profile.status not in ('RESOLVED', 'NO_SHAPE_INFORMATION'):
                latest_profiles = profiles
                return None, None, 'NONFINITE' if profile.status == 'NONFINITE' else 'UNRESOLVED', 'NUISANCE_' + profile.status
            # This detached envelope surrogate has exactly the raw profile's
            # value and (mu-Y) gradient; nuisance values are not differentiated.
            g = torch.tensor(np.array(profile.gradient), dtype=torch.float64)
            raw = raw + weight * (f.new_tensor(profile.loss) + ((f - f.detach()) * g).sum())
        latest_profiles = profiles
        penalty = options.penalty * sum(p.square().sum() for p in network.parameters()) / 2
        loss = raw + penalty
        if not bool(torch.isfinite(loss)):
            return None, None, 'NONFINITE', 'NONFINITE_RAW_OBJECTIVE'
        if perf_counter() - started >= options.max_seconds:
            return None, None, 'UNRESOLVED', 'OVERALL_TIME_CAP'
        return loss, raw, None, None

    final_loss = final_raw = None
    for _ in range(options.max_steps):
        optimizer.zero_grad(set_to_none=True)
        loss, raw, failed, why = objective()
        if failed:
            status, reason = failed, why; break
        if not any(p.shape_rank for p in latest_profiles):
            status, reason = 'ALL_NO_SHAPE_INFORMATION', 'ALL_ACTIVE_FACE_CYCLE_RANKS_ZERO'; break
        loss.backward(); gradient_evaluations += 1
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in network.parameters()):
            status, reason = 'NONFINITE', 'NONFINITE_ENVELOPE_GRADIENT'; break
        if perf_counter() - started >= options.max_seconds:
            status, reason = 'UNRESOLVED', 'OVERALL_TIME_CAP'; break
        optimizer.step(); accepted += 1
        trace.append({'update': accepted, 'objective_before_update': float(loss.detach()), 'raw_ppml_before_update': float(raw.detach())})
        if any(not bool(torch.isfinite(p).all()) for p in network.parameters()):
            status, reason = 'NONFINITE', 'NONFINITE_NEURAL_UPDATE'; break
    if status == 'RESOLVED':
        # Mandatory fresh nuisance profile at the final updated field, including
        # the zero-update finite schedule. No last-iteration nuisance is reused.
        with torch.no_grad():
            final_loss, final_raw, failed, why = objective()
        if failed:
            status, reason = failed, why
        elif not any(p.shape_rank for p in latest_profiles):
            status, reason = 'ALL_NO_SHAPE_INFORMATION', 'ALL_ACTIVE_FACE_CYCLE_RANKS_ZERO'
    if status == 'ALL_NO_SHAPE_INFORMATION' and final_loss is None:
        # The evaluated current raw profile is already constant in f; report
        # its data-only constant while withholding every deployment object.
        final_raw = sum(weight * profile.loss for (_, _, weight), profile in zip(prepared, latest_profiles))
        final_loss = final_raw + float(options.penalty * sum(p.detach().square().sum() for p in network.parameters()) / 2)
    info = {'schema': 'h_only_arrangement_ppml_fit.v1', 'status': status, 'reason': reason,
        'evidence_kind': evidence_kind, 'allowed_fit_sources': sorted(allowed_fit_sources), 'held_sources': sorted(held_sources),
        'options': asdict(options), 'optimizer': 'AdamW weight_decay=0; explicit lambda||theta||^2/2',
        'objective': None if final_loss is None else float(final_loss),
        'raw_ppml_risk': None if final_raw is None else float(final_raw),
        'weight_policy': 'source_equal_section_equal_original_observed_cell_uniform; forcedzero/empty-section mass retained',
        'section_records': summaries, 'final_profile_receipts': [plain(p.receipt) for p in latest_profiles],
        'input_ancestry': [ancestry[k] for k in sorted(ancestry)], 'trace': trace,
        'count_units': 'raw_native_integer_counts', 'count_transform': 'none',
        'no_nuisance_deployment': True, 'final_profiles_recomputed': status == 'RESOLVED',
        'actual_scientific_fits': int(evidence_kind == 'scientific'),
        'cost': {'fitting_objects': 1, 'scaler_fits': scaler_fits, 'parameters': network.parameter_count,
            'optimizer_updates': accepted, 'objective_gradient_evaluations': gradient_evaluations,
            'profile_calls': profile_calls, 'log_ipf_sweeps': profile_sweeps, 'profile_seconds': profile_seconds,
            'scc_face_preparations': profile_calls, 'total_seconds': perf_counter() - started,
            'n_original_sections': len(records), 'n_original_observed_cells': sum(s['n_observed'] for s in summaries),
            'empty_observed_original_mass': sum(s['original_section_weight'] for s in summaries if not s['n_observed'])},
        'time_boundary': 'validation/scaler/descriptor/network/profile/gradient/final-profile work included; profile caps min(5s, remaining60s); checked between finite operations',
        'limits': ['A resolved finite schedule is not neural optimality.',
            'True-nuisance correct-mean PPML population score is valid under NB dispersion; finite two-way profiling is generally biased.',
            'Tree-only profiles have zero shape gradient but retain their data-only raw-loss constant and original denominator.',
            'Only H-only double contrasts are released; exp(f) is not calibrated captured expression.',
            'Source IDs are not proved independent patients; no scientific efficacy or mainline selection.']}
    deployment = None
    if status == 'RESOLVED':
        from .deployment import DeploymentModel
        deployment = DeploymentModel.from_network(network, architecture, scaler, info)
    return PPMLFitResult(status, deployment, info)
