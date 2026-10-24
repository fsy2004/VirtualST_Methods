"""NumPy float64 construction; no image encoder, RNA deployment or real-data adapter."""
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np


def frozen(a):
    a = np.array(a, dtype=np.float64, copy=True)
    # Immutable bytes backing prevents callers re-enabling WRITEABLE.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class Config:
    hidden: int = 8
    baseline_steps: int = 10
    expert_steps: int = 10
    checkpoint_every: int = 5
    learning_rate: float = .01
    beta: float = .5
    eta: float = 0.
    ridge: float = 0.
    epsilon: float = 1e-6
    kmax: int = 3
    seed: int = 0
    row_block: int = 128

    def __post_init__(self):
        for name in ('hidden', 'checkpoint_every', 'row_block'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(name)
        for name in ('baseline_steps', 'expert_steps', 'seed', 'kmax'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(name)
        if self.kmax > 3:
            raise ValueError('kmax must be <=3')
        for name in ('learning_rate', 'beta', 'epsilon', 'eta', 'ridge'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (name in ('learning_rate', 'beta', 'epsilon') and value == 0):
                raise ValueError(name)


@dataclass(frozen=True)
class BaseReference:
    content_id: str
    feature_recipe: str
    context_recipe: str
    native_recipe: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v for v in asdict(self).values()):
            raise ValueError('Nonempty immutable base/recipe identifiers required')


@dataclass(frozen=True)
class FixedFeatures:
    values: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    row_ids: tuple

    def __post_init__(self):
        object.__setattr__(self, 'values', frozen(self.values))
        object.__setattr__(self, 'feature_ids', tuple(self.feature_ids))
        object.__setattr__(self, 'row_ids', tuple(self.row_ids))
        if any(not isinstance(v, str) or not v for v in (*self.feature_ids, *self.row_ids)):
            raise ValueError('feature/native row IDs must be nonempty strings')
        if self.values.ndim != 2 or self.values.shape != (len(self.row_ids), len(self.feature_ids)):
            raise ValueError('feature/row identity shape')
        if len(set(self.row_ids)) != len(self.row_ids) or len(set(self.feature_ids)) != len(self.feature_ids):
            raise ValueError('duplicate feature or native row ID')
        if not np.isfinite(self.values).all():
            raise ValueError('nonfinite frozen features')


@dataclass(frozen=True)
class NativeBatch:
    features: FixedFeatures
    targets: np.ndarray
    mask: np.ndarray
    groups: tuple
    gene_ids: tuple
    row_ids: tuple

    def __post_init__(self):
        if not isinstance(self.features, FixedFeatures):
            raise TypeError('features must be FixedFeatures with explicit recipe/order/row identity')
        object.__setattr__(self, 'targets', frozen(self.targets))
        m = np.array(self.mask, dtype=bool, copy=True)
        object.__setattr__(self, 'mask', np.frombuffer(m.tobytes(), dtype=bool).reshape(m.shape))
        for name in ('groups', 'gene_ids', 'row_ids'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if any(not isinstance(v, str) or not v for v in (*self.groups, *self.gene_ids)):
            raise ValueError('group/gene IDs must be nonempty strings')
        if self.targets.shape != self.mask.shape or self.targets.shape != (len(self.groups), len(self.gene_ids)):
            raise ValueError('native target/mask/group/gene shape')
        if self.row_ids != self.features.row_ids or len(self.row_ids) != len(self.groups):
            raise ValueError('native row IDs differ')
        if len(set(self.gene_ids)) != len(self.gene_ids) or not self.gene_ids:
            raise ValueError('gene identity')


def observed_weights(targets, mask, groups):
    y, m = np.asarray(targets), np.asarray(mask, dtype=bool)
    if y.ndim != 2 or y.shape != m.shape or len(groups) != len(y):
        raise ValueError('risk shapes')
    if not np.isfinite(y[m]).all() or (y[m] < 0).any():
        raise ValueError('observed counts must be finite and nonnegative')
    ids = tuple(dict.fromkeys(groups))
    if not ids:
        raise ValueError('empty groups')
    w = np.zeros(y.shape, dtype=np.float64)
    for group in ids:
        rows = np.array([g == group for g in groups])
        selected = rows[:, None] & m
        n = int(selected.sum())
        if not n:
            raise ValueError('empty eligible group: ' + str(group))
        w[selected] = 1. / (len(ids) * n)
    return w


def raw_risk(targets, predictions, mask, groups):
    w = observed_weights(targets, mask, groups)
    m = np.asarray(mask, dtype=bool)
    p = np.asarray(predictions, dtype=np.float64)
    if p.shape != w.shape or not np.isfinite(p[m]).all():
        raise ValueError('nonfinite or misaligned observed predictions')
    e = np.asarray(targets)[m] - p[m]
    value = float(.5 * np.sum(w[m] * e * e, dtype=np.float64))
    if not np.isfinite(value):
        raise FloatingPointError('nonfinite raw risk')
    return value


@dataclass(frozen=True)
class PositiveExpert:
    params: tuple
    epsilon: float = 1e-6

    def __post_init__(self):
        object.__setattr__(self, 'params', tuple(frozen(a) for a in self.params))

    def predict(self, x):
        u, a, v, b = self.params
        s = np.tanh(np.asarray(x, dtype=np.float64) @ u + a) @ v + b
        out = np.logaddexp(0., s) + self.epsilon
        if not np.isfinite(out).all():
            raise FloatingPointError('nonfinite expert output')
        return out


def initialize_expert(n_features, n_genes, config, seed):
    rng = np.random.default_rng(seed)
    return PositiveExpert((rng.normal(0, 1 / np.sqrt(max(1, n_features)), (n_features, config.hidden)),
                           np.zeros(config.hidden), rng.normal(0, .1, (config.hidden, n_genes)),
                           np.zeros(n_genes)), config.epsilon)


def stage_objective_gradient(expert, x, y, mask, groups, previous, anchor, beta, eta, row_block=128):
    if beta <= 0 or eta < 0 or row_block <= 0:
        raise ValueError('objective configuration')
    w = observed_weights(y, mask, groups)
    y, previous, mask = np.asarray(y), np.asarray(previous), np.asarray(mask, bool)
    if previous.shape != y.shape or not np.isfinite(previous[mask]).all():
        raise ValueError('previous predictions')
    u, a, v, b = expert.params
    grad = [np.zeros_like(p) for p in expert.params]
    q = 0.
    for start in range(0, len(x), row_block):
        sl = slice(start, start + row_block)
        xb, mb, wb = x[sl], mask[sl], w[sl]
        hidden = np.tanh(xb @ u + a)
        logits = hidden @ v + b
        h = np.logaddexp(0., logits) + expert.epsilon
        diff = h[mb] - previous[sl][mb]
        e = y[sl][mb] - previous[sl][mb]
        q += float(np.sum(wb[mb] * (-e * diff + beta / 2 * diff * diff)))
        cov = np.zeros_like(h)
        cov[mb] = wb[mb] * (beta * diff - e)
        sigmoid = np.exp(-np.logaddexp(0., -logits))
        d = cov * sigmoid
        grad[2] += hidden.T @ d
        grad[3] += d.sum(axis=0)
        dh = (d @ v.T) * (1 - hidden * hidden)
        grad[0] += xb.T @ dh
        grad[1] += dh.sum(axis=0)
    anchor_params = anchor.params if isinstance(anchor, PositiveExpert) else anchor
    for j, (p, origin) in enumerate(zip(expert.params, anchor_params)):
        delta = p - origin
        q += eta / 2 * float(np.sum(delta * delta))
        grad[j] += eta * delta
    if not np.isfinite(q) or any(not np.isfinite(g).all() for g in grad):
        raise FloatingPointError('nonfinite objective/gradient')
    return q, tuple(grad)


def line_candidate(y, previous, expert_predictions, mask, groups, ridge=0.):
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('ridge')
    w = observed_weights(y, mask, groups)
    mask = np.asarray(mask, bool)
    old = raw_risk(y, previous, mask, groups)
    h = np.asarray(expert_predictions)
    if h.shape != w.shape or not np.isfinite(h[mask]).all():
        raise FloatingPointError('nonfinite candidate')
    v = h[mask] - np.asarray(previous)[mask]
    e = np.asarray(y)[mask] - np.asarray(previous)[mask]
    A, B = float(np.sum(w[mask] * e * v)), float(np.sum(w[mask] * v * v))
    if not np.isfinite([A, B]).all():
        raise FloatingPointError('nonfinite line coefficients')
    alpha = 0. if B == 0 else float(np.clip(A / (B + ridge), 0, 1))
    candidate = np.array(previous, dtype=np.float64, copy=True)
    candidate[mask] = (1 - alpha) * np.asarray(previous)[mask] + alpha * h[mask]
    risk = raw_risk(y, candidate, mask, groups)
    tolerance = float(64 * np.finfo(np.float64).eps * max(1., abs(old), abs(risk)))
    actual = old - risk
    return dict(A=A, B=B, alpha=alpha, old_risk=old, candidate_risk=risk,
                predicted_delta=alpha * A - alpha * alpha * B / 2,
                actual_delta=actual, tolerance=tolerance, admissible=bool(actual > tolerance))


def select_checkpoint(trials):
    best = None
    for trial in trials:
        if trial['admissible'] and (best is None or trial['actual_delta'] > best['actual_delta']):
            best = trial
    return best


@dataclass(frozen=True)
class Predictor:
    base_reference: BaseReference
    feature_ids: tuple
    panel: tuple
    mean: np.ndarray
    scale: np.ndarray
    baseline: PositiveExpert
    experts: tuple
    coefficients: tuple
    config: Config
    status: str
    provenance: dict
    selected_k: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'mean', frozen(self.mean))
        object.__setattr__(self, 'scale', frozen(self.scale))
        for name in ('feature_ids', 'panel', 'experts', 'coefficients'):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def predict(self, features, gene_ids=None):
        if not isinstance(features, FixedFeatures):
            raise TypeError('prediction requires identified FixedFeatures; no RNA input')
        if features.base_reference != self.base_reference or features.feature_ids != self.feature_ids:
            raise ValueError('base/context/native recipe or feature order mismatch')
        x = (features.values - self.mean) / self.scale
        result = self.baseline.predict(x)
        for expert, alpha in zip(self.experts, self.coefficients):
            result = (1 - alpha) * result + alpha * expert.predict(x)
        if gene_ids is None:
            return result
        out = np.full((len(x), len(gene_ids)), np.nan)
        lookup = {g: i for i, g in enumerate(self.panel)}
        for j, gene in enumerate(gene_ids):
            if gene in lookup:
                out[:, j] = result[:, lookup[gene]]
        return out

    @property
    def state_id(self):
        digest = hashlib.sha256()
        for a in (self.mean, self.scale, *self.baseline.params, *(p for e in self.experts for p in e.params)):
            digest.update(a.tobytes())
        digest.update(json.dumps([asdict(self.base_reference), self.feature_ids, self.panel, self.coefficients,
                                  [e.epsilon for e in (self.baseline, *self.experts)]], sort_keys=True).encode())
        return digest.hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'mean': self.mean, 'scale': self.scale}
        for i, expert in enumerate((self.baseline, *self.experts)):
            for j, p in enumerate(expert.params):
                arrays[f'e{i}_{j}'] = p
        metadata = dict(schema='stagewise_native_risk.v1', base_reference=asdict(self.base_reference),
                        feature_ids=self.feature_ids, panel=self.panel, coefficients=self.coefficients,
                        config=asdict(self.config), status=self.status, provenance=self.provenance,
                        selected_k=self.selected_k, state_id=self.state_id)
        arrays['metadata'] = np.array(json.dumps(metadata, sort_keys=True, allow_nan=False))
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            if meta['schema'] != 'stagewise_native_risk.v1':
                raise ValueError('artifact schema')
            config = Config(**meta['config'])
            experts = tuple(PositiveExpert(tuple(data[f'e{i}_{j}'] for j in range(4)), config.epsilon)
                            for i in range(1 + len(meta['coefficients'])))
            model = cls(BaseReference(**meta['base_reference']), tuple(meta['feature_ids']), tuple(meta['panel']),
                        data['mean'], data['scale'], experts[0], experts[1:], tuple(meta['coefficients']),
                        config, meta['status'], meta['provenance'], meta['selected_k'])
            if model.state_id != meta['state_id']:
                raise ValueError('artifact state hash mismatch')
            return model


@dataclass
class FitResult:
    status: str
    model: object
    prefixes: tuple
    events: list
    error: object = None


@dataclass
class SelectionResult:
    status: str
    model: object
    folds: tuple
    selected_k: object
    validation_risks: object
    refit: object
    error: object = None
    work: dict = field(default_factory=dict)


class _Deadline(Exception):
    pass


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise _Deadline('finite deadline reached')


def _subset(batch, rows):
    rows = np.asarray(rows, dtype=bool)
    row_ids = tuple(r for r, keep in zip(batch.row_ids, rows) if keep)
    features = FixedFeatures(batch.features.values[rows], batch.features.feature_ids, batch.features.base_reference, row_ids)
    return NativeBatch(features, batch.targets[rows], batch.mask[rows],
                       tuple(g for g, keep in zip(batch.groups, rows) if keep), batch.gene_ids, row_ids)


def fit_trajectory(batch, config, base_reference, receipt_path=None, artifact_path=None, deadline=None, kmax=None):
    """Return failures as typed statuses with receipt, never promote partial work to completion."""
    events, prefixes, model = [], [], None
    work = dict(preprocessing=0, forwards=0, backwards=0, optimizer_steps=0, exports=0,
                forwards_attempted=0, backwards_attempted=0, optimizer_steps_attempted=0, exports_attempted=0)
    started = time.monotonic()
    phase = 'preprocessing'
    saved_state = None
    operation = None
    input_boundary = dict(groups=list(dict.fromkeys(batch.groups)), rows=list(batch.row_ids),
                          gene_ids=list(batch.gene_ids), base_reference=asdict(base_reference))

    def emit(**event):
        event.update(phase=phase, work=dict(work), elapsed_seconds=time.monotonic() - started,
                     input_boundary=input_boundary,
                     last_state=None if model is None else model.state_id,
                     last_state_path=None if saved_state is None else str(artifact_path),
                     persisted_state=saved_state)
        events.append(event)
        if receipt_path is not None:
            path = Path(receipt_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf8') as handle:
                handle.write(json.dumps(event, allow_nan=False, sort_keys=True) + '\n')

    def persist():
        nonlocal saved_state, operation
        if artifact_path is not None and model is not None:
            operation = 'artifact_save'
            work['exports_attempted'] += 1
            model.save(artifact_path)
            work['exports'] += 1
            saved_state = model.state_id
            operation = None
            _check(deadline)

    def train(anchor, steps, previous, beta, eta, checkpoint):
        nonlocal operation
        current = anchor
        first = [np.zeros_like(p) for p in anchor.params]
        second = [np.zeros_like(p) for p in anchor.params]
        for step in range(steps + 1):
            _check(deadline)
            if step == 0 or step % config.checkpoint_every == 0 or step == steps:
                work['forwards_attempted'] += 1
                operation = 'checkpoint_forward'
                prediction = current.predict(x)
                work['forwards'] += 1
                operation = None
                work['forwards_attempted'] += 1
                work['backwards_attempted'] += 1
                operation = 'checkpoint_gradient'
                q, grads = stage_objective_gradient(current, x, y, mask, batch.groups, previous, anchor, beta, eta, config.row_block)
                work['forwards'] += 1
                work['backwards'] += 1
                operation = None
                norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
                _check(deadline)
                checkpoint(step, current, prediction, q, norm)
            if step == steps:
                break
            work['forwards_attempted'] += 1
            work['backwards_attempted'] += 1
            operation = 'training_gradient'
            q, grads = stage_objective_gradient(current, x, y, mask, batch.groups, previous, anchor, beta, eta, config.row_block)
            work['forwards'] += 1
            work['backwards'] += 1
            operation = None
            work['optimizer_steps_attempted'] += 1
            params = []
            for j, (p, g) in enumerate(zip(current.params, grads)):
                first[j] = .9 * first[j] + .1 * g
                second[j] = .999 * second[j] + .001 * g * g
                params.append(p - config.learning_rate * (first[j] / (1 - .9 ** (step + 1))) /
                              (np.sqrt(second[j] / (1 - .999 ** (step + 1))) + 1e-8))
            current = PositiveExpert(tuple(params), config.epsilon)
            work['optimizer_steps'] += 1

    try:
        _check(deadline)
        if batch.features.base_reference != base_reference:
            raise ValueError('base reference mismatch')
        limit = config.kmax if kmax is None else kmax
        if not isinstance(limit, int) or not 0 <= limit <= config.kmax:
            raise ValueError('trajectory stage limit')
        panel_idx = np.flatnonzero(batch.mask.any(axis=0))
        if not len(panel_idx):
            raise ValueError('empty fold-local panel')
        y, mask = batch.targets[:, panel_idx], batch.mask[:, panel_idx]
        observed_weights(y, mask, batch.groups)
        mean = batch.features.values.mean(axis=0)
        scale = batch.features.values.std(axis=0)
        scale = np.where(scale > 0, scale, 1.)
        x = (batch.features.values - mean) / scale
        provenance = dict(boundary_groups=list(dict.fromkeys(batch.groups)), boundary_rows=list(batch.row_ids),
                          panel_rule='any_observed_in_training_boundary',
                          denominators={str(g): int(mask[np.array([v == g for v in batch.groups])].sum()) for g in dict.fromkeys(batch.groups)})
        work['preprocessing'] += 1
        emit(event='boundary', **provenance)
        anchor = initialize_expert(x.shape[1], y.shape[1], config, config.seed)
        phase = 'baseline'
        baseline_best = [float('inf')]

        def baseline_checkpoint(step, expert, pred, q, norm):
            nonlocal model
            risk = raw_risk(y, pred, mask, batch.groups)
            if risk < baseline_best[0]:
                baseline_best[0] = risk
                model = Predictor(base_reference, batch.features.feature_ids, tuple(batch.gene_ids[i] for i in panel_idx),
                                  mean, scale, expert, (), (), config, 'PARTIAL', provenance)
                persist()
            emit(event='checkpoint', step=step, Q=q, raw_risk=risk, gradient_norm=norm)

        train(anchor, config.baseline_steps, np.zeros_like(y), 1., 0., baseline_checkpoint)
        _check(deadline)
        prefixes.append(model)
        status = 'COMPLETE'
        for stage in range(1, limit + 1):
            phase = 'stage_' + str(stage)
            work['forwards_attempted'] += 1 + len(model.experts)
            operation = 'accepted_prefix_forward'
            previous = model.predict(batch.features)
            work['forwards'] += 1 + len(model.experts)
            operation = None
            _check(deadline)
            previous = frozen(previous)
            anchor = initialize_expert(x.shape[1], y.shape[1], config, config.seed + stage)
            best = [None, None]

            def checkpoint(step, expert, pred, q, norm):
                trial = line_candidate(y, previous, pred, mask, batch.groups, config.ridge)
                trial.update(step=step, Q=q, gradient_norm=norm)
                emit(event='checkpoint', **trial)
                if trial['admissible'] and (best[0] is None or trial['actual_delta'] > best[0]['actual_delta']):
                    best[:] = [trial, expert]

            train(anchor, config.expert_steps, previous, config.beta, config.eta, checkpoint)
            _check(deadline)
            if best[0] is None:
                status = 'STALLED_VALID'
                break
            model = replace(model, experts=(*model.experts, best[1]), coefficients=(*model.coefficients, best[0]['alpha']))
            persist()
            emit(event='accepted', stage=stage, **best[0])
            prefixes.append(model)
        model = replace(model, status=status, selected_k=limit)
        persist()
        while len(prefixes) < limit + 1:
            prefixes.append(model)
        work['forwards_attempted'] += 1 + len(model.experts)
        operation = 'terminal_forward'
        terminal_risk = raw_risk(y, model.predict(batch.features), mask, batch.groups)
        work['forwards'] += 1 + len(model.experts)
        operation = None
        _check(deadline)
        emit(event='terminal', status=status, terminal_raw_risk=terminal_risk)
        _check(deadline)
        return FitResult(status, model, tuple(prefixes), events)
    except Exception as exc:
        status = 'DEADLINE' if isinstance(exc, _Deadline) else 'ERROR'
        if model is not None:
            model = replace(model, status=status)
        error = dict(type=type(exc).__name__, message=str(exc))
        if operation is not None:
            error['partial_operation'] = operation
            error['partial_work'] = 'attempt counted; internal completion unknown'
        # Never retry the operation that may have caused an I/O failure. The
        # last successfully saved predictor remains recoverable and the receipt
        # carries the failure status independently of its prior artifact status.
        try:
            emit(event='terminal', status=status, error=error)
        except Exception as receipt_error:
            error['receipt_error'] = dict(type=type(receipt_error).__name__, message=str(receipt_error))
        return FitResult(status, model, tuple(prefixes), events, error)


def fit_grouped(batch, config, base_reference, receipt_path=None, artifact_path=None, deadline=None):
    folds, risks = [], []
    started = time.monotonic()
    validation_work = dict(forwards=0, forwards_attempted=0, exports=0, exports_attempted=0)
    coverage = []
    refit = None
    operation = None
    input_boundary = dict(groups=list(dict.fromkeys(batch.groups)), rows=list(batch.row_ids),
                          gene_ids=list(batch.gene_ids), base_reference=asdict(base_reference))

    def total_work():
        total = dict(validation_work)
        for result in [*folds, *([] if refit is None else [refit])]:
            if result.events:
                for key, value in result.events[-1].get('work', {}).items():
                    total[key] = total.get(key, 0) + value
        total['trajectories'] = len(folds) + (refit is not None)
        total['elapsed_seconds'] = time.monotonic() - started
        return total

    def selection_emit(event):
        event['input_boundary'] = input_boundary
        if receipt_path is not None:
            path = Path(receipt_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf8') as handle:
                handle.write(json.dumps(event, allow_nan=False) + '\n')
    try:
        groups = tuple(dict.fromkeys(batch.groups))
        if len(groups) != 4:
            raise ValueError('first slice requires exactly four reported groups')
        for i, group in enumerate(groups):
            train = _subset(batch, [g != group for g in batch.groups])
            valid = _subset(batch, [g == group for g in batch.groups])
            fold_path = None if artifact_path is None else str(artifact_path) + f'.fold{i}.npz'
            fold = fit_trajectory(train, config, base_reference, receipt_path, fold_path, deadline)
            folds.append(fold)
            if fold.status not in ('COMPLETE', 'STALLED_VALID'):
                return SelectionResult(fold.status, fold.model, tuple(folds), None, None, None, fold.error, total_work())
            idx = [valid.gene_ids.index(g) for g in fold.model.panel]
            eligible = valid.mask[:, idx]
            observed_weights(valid.targets[:, idx], eligible, valid.groups)
            fold_coverage = dict(excluded_group=group, panel=list(fold.model.panel),
                                 eligible_entries=int(eligible.sum()),
                                 observed_entries_all_genes=int(valid.mask.sum()),
                                 validation_rows=list(valid.row_ids),
                                 training_denominators=fold.model.provenance['denominators'])
            coverage.append(fold_coverage)
            row = []
            for prefix in fold.prefixes:
                _check(deadline)
                validation_work['forwards_attempted'] += 1 + len(prefix.experts)
                operation = 'validation_forward'
                row.append(2 * raw_risk(valid.targets[:, idx], prefix.predict(valid.features), valid.mask[:, idx], valid.groups))
                validation_work['forwards'] += 1 + len(prefix.experts)
                operation = None
                _check(deadline)
            risks.append(row)
            selection_emit(dict(event='validation', coverage=fold_coverage, mse=row,
                                cumulative_work=total_work(), last_state=fold.model.state_id))
        validation = np.asarray(risks, dtype=np.float64)
        chosen = int(np.argmin(validation.mean(axis=0)))
        refit = fit_trajectory(batch, config, base_reference, receipt_path, artifact_path, deadline, chosen)
        if refit.model is not None:
            refit.model = replace(refit.model, selected_k=chosen,
                                  provenance={**refit.model.provenance, 'selection': {'fold_groups': list(groups),
                                  'coverage': coverage, 'validation_mse': validation.tolist(), 'selected_k': chosen}})
            if artifact_path is not None:
                _check(deadline)
                operation = 'selection_artifact_save'
                validation_work['exports_attempted'] += 1
                refit.model.save(artifact_path)
                validation_work['exports'] += 1
                operation = None
                _check(deadline)
        selection_emit(dict(event='selection_terminal', status=refit.status, selected_k=chosen,
                            work=total_work(), coverage=coverage,
                            last_state=None if refit.model is None else refit.model.state_id))
        _check(deadline)
        return SelectionResult(refit.status, refit.model, tuple(folds), chosen, validation, refit, refit.error, total_work())
    except Exception as exc:
        status = 'DEADLINE' if isinstance(exc, _Deadline) else 'ERROR'
        error = dict(type=type(exc).__name__, message=str(exc))
        if operation is not None:
            error['partial_operation'] = operation
            error['partial_work'] = 'attempt counted; internal completion unknown'
        retained = refit.model if refit is not None else (folds[-1].model if folds else None)
        if retained is not None:
            retained = replace(retained, status=status)
        try:
            selection_emit(dict(event='selection_terminal', status=status, error=error, work=total_work(),
                                coverage=coverage, last_state=None if retained is None else retained.state_id))
        except Exception as receipt_error:
            error['receipt_error'] = dict(type=type(receipt_error).__name__, message=str(receipt_error))
        return SelectionResult(status, retained, tuple(folds), None, np.asarray(risks), refit, error, total_work())
