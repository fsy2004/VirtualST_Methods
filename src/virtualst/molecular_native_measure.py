"""Molecular observable measures from fixed H-only descriptors.

Constructed mechanism prototype, not a pretrained molecular foundation model.
Bank provenance and intervention meaning are caller supplied and must be real.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from .stagewise_native_risk import FixedFeatures, BaseReference
from .stagewise_native_risk.core import frozen, observed_weights, raw_risk


@dataclass(frozen=True)
class MolecularBank:
    values: np.ndarray
    query_ids: tuple
    state_ids: tuple
    gene_ids: tuple
    source_id: str
    units: str = 'fixed-reference captured-profile'
    basal_query: str = 'basal'

    def __post_init__(self):
        object.__setattr__(self, 'values', frozen(self.values))
        for name in ('query_ids', 'state_ids', 'gene_ids'):
            ids = tuple(getattr(self, name))
            if not ids or len(set(ids)) != len(ids):
                raise ValueError(name)
            object.__setattr__(self, name, ids)
        if self.values.shape != (len(self.query_ids), len(self.state_ids), len(self.gene_ids)):
            raise ValueError('bank dimensions')
        if not np.isfinite(self.values).all() or (self.values < 0).any():
            raise ValueError('bank profiles must be finite and nonnegative')
        if self.basal_query not in self.query_ids or not self.source_id or not self.units:
            raise ValueError('bank provenance/basal query')


@dataclass(frozen=True)
class Config:
    hidden: int = 8
    steps: int = 300
    learning_rate: float = .03
    seed: int = 0
    ridge: float = 1e-6

    def __post_init__(self):
        if self.hidden < 1 or self.steps < 0 or self.learning_rate <= 0 or self.ridge < 0:
            raise ValueError('finite training configuration')
        if not np.isfinite([self.learning_rate, self.ridge]).all():
            raise ValueError('nonfinite configuration')


def _amplitudes(params, x):
    u, a, v, b = params
    hidden = np.tanh(x @ u + a)
    logits = hidden @ v + b
    return np.logaddexp(0., logits), hidden, logits


def objective_gradient(params, x, y, mask, groups, dictionary, ridge=0., metric=None):
    """Whole-boundary native raw risk; mask before subtraction; one ridge term."""
    weights = observed_weights(y, mask, groups)
    mask = np.asarray(mask, bool)
    amplitudes, hidden, logits = _amplitudes(params, x)
    pred = amplitudes @ dictionary
    error = np.zeros_like(pred)
    error[mask] = pred[mask] - np.asarray(y)[mask]
    pulled = error if metric is None else np.einsum('nij,nj->ni', metric, error)
    delta = weights * pulled
    raw = float(.5 * np.sum(weights * error * pulled))
    dz = (delta @ dictionary.T) * np.exp(-np.logaddexp(0., -logits))
    dh = (dz @ params[2].T) * (1 - hidden * hidden)
    grads = (x.T @ dh, dh.sum(0), hidden.T @ dz, dz.sum(0))
    penalty = ridge / 2 * sum(float(np.sum(p * p)) for p in params)
    grads = tuple(g + ridge * p for g, p in zip(grads, params))
    if not np.isfinite(raw + penalty) or any(not np.isfinite(g).all() for g in grads):
        raise FloatingPointError('nonfinite molecular measure objective')
    return raw + penalty, grads


@dataclass(frozen=True)
class Model:
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    bank: MolecularBank
    config: Config
    training_genes: tuple

    def __post_init__(self):
        object.__setattr__(self, 'params', tuple(frozen(p) for p in self.params))
        object.__setattr__(self, 'mean', frozen(self.mean))
        object.__setattr__(self, 'scale', frozen(self.scale))

    def amplitudes(self, features):
        if not isinstance(features, FixedFeatures):
            raise TypeError('H-only identified FixedFeatures required')
        if features.feature_ids != self.feature_ids or features.base_reference != self.base_reference:
            raise ValueError('descriptor/recipe identity mismatch')
        return _amplitudes(self.params, (features.values - self.mean) / self.scale)[0]

    def predict(self, features, query='basal', gene_ids=None):
        qi = self.bank.query_ids.index(query)
        pred = self.amplitudes(features) @ self.bank.values[qi]
        if gene_ids is None:
            return pred
        out = np.full((len(pred), len(gene_ids)), np.nan)
        for j, gene in enumerate(gene_ids):
            if gene in self.bank.gene_ids:
                out[:, j] = pred[:, self.bank.gene_ids.index(gene)]
        return out

    def save(self, path):
        meta = dict(feature_ids=self.feature_ids, base_reference=asdict(self.base_reference),
                    config=asdict(self.config), training_genes=self.training_genes,
                    bank={k: v for k, v in asdict(self.bank).items() if k != 'values'})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as handle:
            np.savez_compressed(handle, **{f'p{i}': p for i, p in enumerate(self.params)},
                                mean=self.mean, scale=self.scale, bank=self.bank.values,
                                metadata=np.array(json.dumps(meta, sort_keys=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            return cls(tuple(data[f'p{i}'] for i in range(4)), data['mean'], data['scale'],
                       tuple(meta['feature_ids']), BaseReference(**meta['base_reference']),
                       MolecularBank(data['bank'], **meta['bank']), Config(**meta['config']),
                       tuple(meta['training_genes']))


@dataclass
class FitResult:
    model: Model
    history: list


def fit_measure(features, targets, mask, groups, gene_ids, bank, config=Config()):
    """Train one image-to-measure map; retain minimum scheduled actual raw risk."""
    y, mask = np.asarray(targets, dtype=np.float64), np.asarray(mask, bool)
    observed_weights(y, mask, groups)
    if y.shape != (len(features.row_ids), len(gene_ids)):
        raise ValueError('training native shapes')
    idx = [bank.gene_ids.index(g) for g in gene_ids]
    dictionary = bank.values[bank.query_ids.index(bank.basal_query)][:, idx]
    mean, scale = features.values.mean(0), features.values.std(0)
    scale = np.where(scale > 0, scale, 1.)
    x = (features.values - mean) / scale
    rng = np.random.default_rng(config.seed)
    target_level = max(float(y[mask].mean()), 1e-3)
    a0 = target_level / max(float(dictionary.sum(0).mean()), 1e-6)
    b0 = a0 + np.log(-np.expm1(-a0))
    params = (rng.normal(0, 1 / np.sqrt(max(1, x.shape[1])), (x.shape[1], config.hidden)),
              np.zeros(config.hidden), rng.normal(0, .05, (config.hidden, len(bank.state_ids))),
              np.full(len(bank.state_ids), b0))
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    best, best_risk, history = None, float('inf'), []
    for step in range(config.steps + 1):
        loss, grads = objective_gradient(params, x, y, mask, groups, dictionary, config.ridge)
        if step % 10 == 0 or step == config.steps:
            pred = _amplitudes(params, x)[0] @ dictionary
            risk = raw_risk(y, pred, mask, groups)
            history.append(dict(step=step, objective=loss, raw_risk=risk,
                                gradient_norm=float(np.sqrt(sum(np.sum(g * g) for g in grads)))))
            if risk < best_risk:
                best_risk = risk
                best = tuple(frozen(p) for p in params)
        if step == config.steps:
            break
        updated = []
        for j, (p, g) in enumerate(zip(params, grads)):
            first[j] = .9 * first[j] + .1 * g
            second[j] = .999 * second[j] + .001 * g * g
            updated.append(p - config.learning_rate * (first[j] / (1 - .9 ** (step + 1))) /
                           (np.sqrt(second[j] / (1 - .999 ** (step + 1))) + 1e-8))
        params = tuple(updated)
    return FitResult(Model(best, mean, scale, features.feature_ids, features.base_reference,
                           bank, config, tuple(gene_ids)), history)


def _reference_weights(bank, reference_weights):
    weights = np.ones(len(bank.state_ids)) if reference_weights is None else np.asarray(reference_weights, dtype=float)
    if weights.shape != (len(bank.state_ids),) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('positive finite declared reference weights required')
    return weights / weights.sum()


def observable_projection(bank, gene_ids, reference_weights=None):
    """Weighted minimum-norm projection from observed basal genes to every query.

    Basal fitted-gene readouts are exact identities, including rank-deficient
    reference cases; other readouts use the declared finite pseudoinverse.
    """
    weights = _reference_weights(bank, reference_weights)
    indices = [bank.gene_ids.index(g) for g in gene_ids]
    qi = bank.query_ids.index(bank.basal_query)
    basal = bank.values[qi][:, indices]
    inverse = np.linalg.pinv(np.sqrt(weights[:, None]) * basal, rcond=1e-10)
    projection = np.stack([inverse @ (np.sqrt(weights[:, None]) * values) for values in bank.values])
    projection[qi][:, indices] = np.eye(len(indices))
    return frozen(projection)


def compress_bank(bank, n_states, response_weight=1., reference_weights=None,
                  return_info=False, iterations=30, projection_genes=None):
    """Finite weighted observable quantization with exact centroid updates.

    The distortion is weighted standardized basal error plus response_weight
    times standardized response error. Optional projection_genes makes the
    latter the part unexplained by a linear basal readout. Every query centroid
    averages decoded values before deployment, using the same declared weights.
    """
    if (not 1 <= n_states <= len(bank.state_ids) or not np.isfinite(response_weight)
            or response_weight < 0 or iterations < 1):
        raise ValueError('compression configuration')
    weights = _reference_weights(bank, reference_weights)
    basal = bank.values[bank.query_ids.index(bank.basal_query)]
    if projection_genes is None:
        residual = bank.values - basal[None]
    else:
        indices = [bank.gene_ids.index(g) for g in projection_genes]
        projection = observable_projection(bank, projection_genes, weights)
        residual = bank.values - np.einsum('kg,pgj->pkj', basal[:, indices], projection)
    response = residual.transpose(1, 0, 2).reshape(len(bank.state_ids), -1)

    def normalize(values):
        mean = weights @ values
        scale = np.sqrt(weights @ ((values - mean) ** 2))
        # Ignore numerically zero projection residuals instead of amplifying noise.
        scale = np.where(scale > 1e-10 * max(1., float(np.abs(values).max())), scale, np.inf)
        return (values - mean) / scale / np.sqrt(max(1, values.shape[1]))

    b_geometry, r_geometry = normalize(basal), normalize(response)
    geometry = np.concatenate([b_geometry, np.sqrt(response_weight) * r_geometry], axis=1)
    chosen = [int(np.argmax(weights))]
    distance = np.sum((geometry - geometry[chosen[0]]) ** 2, axis=1)
    for _ in range(1, n_states):
        score = weights * distance
        score[chosen] = -1
        new = int(np.argmax(score))
        chosen.append(new)
        distance = np.minimum(distance, np.sum((geometry - geometry[new]) ** 2, axis=1))
    centers = geometry[chosen].copy()
    history, best = [], None
    for iteration in range(iterations):
        distances = np.sum((geometry[:, None] - centers[None]) ** 2, axis=2)
        assignment = np.argmin(distances, axis=1)
        # Split a non-singleton cell for empty centers; ties are deterministic.
        for empty in range(n_states):
            if not np.any(assignment == empty):
                sizes = np.bincount(assignment, minlength=n_states)
                eligible = sizes[assignment] > 1
                score = weights * distances[np.arange(len(weights)), assignment]
                score[~eligible] = -1
                assignment[int(np.argmax(score))] = empty
        centers = np.stack([np.average(geometry[assignment == j], axis=0, weights=weights[assignment == j])
                            for j in range(n_states)])
        objective = float(np.sum(weights[:, None] * (geometry - centers[assignment]) ** 2))
        history.append(dict(iteration=iteration, objective=objective))
        if best is None or objective < best[0]:
            best = (objective, assignment.copy())
        if iteration and np.array_equal(assignment, previous):
            break
        previous = assignment.copy()
    assignment = best[1]
    values = np.stack([np.average(bank.values[:, assignment == j], axis=1, weights=weights[assignment == j])
                       for j in range(n_states)], axis=1)
    masses = np.bincount(assignment, weights=weights, minlength=n_states)
    def distortion(values):
        centers = np.stack([np.average(values[assignment == j], axis=0, weights=weights[assignment == j])
                            for j in range(n_states)])
        return float(np.sum(weights[:, None] * (values - centers[assignment]) ** 2))
    info = dict(assignment=assignment.tolist(), reference_weights=weights.tolist(), cluster_masses=masses.tolist(),
                history=history, objective=best[0], basal_distortion=distortion(b_geometry),
                response_distortion=distortion(r_geometry), projection_genes=projection_genes)
    compressed = MolecularBank(values, bank.query_ids, tuple('cluster:' + str(j) for j in range(n_states)),
                               bank.gene_ids, bank.source_id + '|weighted_observable_quantization',
                               bank.units, bank.basal_query)
    return (compressed, info) if return_info else compressed


@dataclass(frozen=True)
class ObservableBridge:
    direct: Model
    measure: Model
    projection: np.ndarray
    correction: np.ndarray
    reference_weights: np.ndarray
    full_source_id: str

    def __post_init__(self):
        for name in ('projection', 'correction', 'reference_weights'):
            object.__setattr__(self, name, frozen(getattr(self, name)))

    def amplitudes(self, features):
        return self.measure.amplitudes(features)

    def predict_raw(self, features, query='basal'):
        qi = self.measure.bank.query_ids.index(query)
        direct = self.direct.predict(features, gene_ids=self.measure.training_genes)
        return direct @ self.projection[qi] + self.amplitudes(features) @ self.correction[qi]

    def predict(self, features, query='basal', gene_ids=None):
        # Signed observable residuals are allowed internally. Query counts are
        # projected onto the nonnegative orthant; basal fitted genes are unchanged.
        pred = np.maximum(self.predict_raw(features, query), 0.)
        if gene_ids is None:
            return pred
        result = np.full((len(pred), len(gene_ids)), np.nan)
        for j, gene in enumerate(gene_ids):
            if gene in self.measure.bank.gene_ids:
                result[:, j] = pred[:, self.measure.bank.gene_ids.index(gene)]
        return result

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.direct.save(path / 'direct.npz')
        self.measure.save(path / 'measure.npz')
        np.savez_compressed(path / 'bridge.npz', projection=self.projection, correction=self.correction,
                            reference_weights=self.reference_weights, full_source_id=np.array(self.full_source_id))

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path / 'bridge.npz', allow_pickle=False) as data:
            return cls(Model.load(path / 'direct.npz'), Model.load(path / 'measure.npz'),
                       data['projection'], data['correction'], data['reference_weights'], str(data['full_source_id']))


def assemble_bridge(direct_model, measure_model, full_bank, reference_weights=None):
    """No fitting: freeze direct native predictions and add molecular residuals."""
    if (measure_model.bank.gene_ids != full_bank.gene_ids or measure_model.bank.query_ids != full_bank.query_ids
            or direct_model.base_reference != measure_model.base_reference):
        raise ValueError('bridge bank/feature identities')
    genes = measure_model.training_genes
    if any(g not in direct_model.bank.gene_ids for g in genes):
        raise ValueError('direct model lacks fitted genes')
    projection = observable_projection(full_bank, genes, reference_weights)
    indices = [full_bank.gene_ids.index(g) for g in genes]
    qi = full_bank.query_ids.index(full_bank.basal_query)
    basal = measure_model.bank.values[qi][:, indices]
    correction = measure_model.bank.values - np.einsum('kg,pgj->pkj', basal, projection)
    correction[qi][:, indices] = 0.
    return ObservableBridge(direct_model, measure_model, projection, correction,
                            _reference_weights(full_bank, reference_weights), full_bank.source_id)


def fit_observable_bridge(features, targets, mask, groups, gene_ids, full_bank, compressed_bank,
                          reference_weights=None, config=Config(), direct_model=None):
    """Two honest native fits, or one additional fit when direct state is supplied."""
    direct_history = []
    if direct_model is None:
        identity = MolecularBank(np.eye(len(gene_ids))[None], ('basal',), tuple(gene_ids), tuple(gene_ids),
                                 'direct_native_identity', full_bank.units)
        fitted = fit_measure(features, targets, mask, groups, gene_ids, identity, config)
        direct_model, direct_history = fitted.model, fitted.history
    measure = fit_measure(features, targets, mask, groups, gene_ids, compressed_bank, config)
    result = FitResult(assemble_bridge(direct_model, measure.model, full_bank, reference_weights), measure.history)
    result.direct_history = direct_history
    return result


@dataclass(frozen=True)
class RecoverableOperator:
    """Reference-mixture conditional scenario at supplied basal values, not E[Yp|H]."""
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    projection: np.ndarray
    query_ids: tuple
    gene_ids: tuple
    observed_gene_ids: tuple
    basal_query: str
    source_id: str
    config: Config

    def __post_init__(self):
        object.__setattr__(self, 'params', tuple(frozen(p) for p in self.params))
        for name in ('mean', 'scale', 'projection'):
            object.__setattr__(self, name, frozen(getattr(self, name)))

    def predict_raw(self, basal, query='basal'):
        basal = np.asarray(basal, dtype=float)
        if basal.ndim != 2 or basal.shape[1] != len(self.observed_gene_ids) or not np.isfinite(basal).all():
            raise ValueError('operator basal matrix/order')
        u, a, v, b = self.params
        residual = (np.tanh((basal - self.mean) / self.scale @ u + a) @ v + b)
        residual = residual.reshape(len(basal), len(self.query_ids), len(self.gene_ids))
        qi = self.query_ids.index(query)
        result = basal @ self.projection[qi] + residual[:, qi]
        if query == self.basal_query:
            for j, gene in enumerate(self.observed_gene_ids):
                result[:, self.gene_ids.index(gene)] = basal[:, j]
        return result

    def predict(self, basal, query='basal', gene_ids=None):
        pred = np.maximum(self.predict_raw(basal, query), 0.)
        if gene_ids is None:
            return pred
        out = np.full((len(pred), len(gene_ids)), np.nan)
        for j, gene in enumerate(gene_ids):
            if gene in self.gene_ids:
                out[:, j] = pred[:, self.gene_ids.index(gene)]
        return out

    def jacobian(self, basal, query='basal'):
        """Jacobian of RAW query outputs, [row,input_gene,output_gene]."""
        basal = np.asarray(basal, dtype=float)
        u, a, v, _ = self.params
        hidden = np.tanh(((basal - self.mean) / self.scale) @ u + a)
        qi = self.query_ids.index(query)
        head = v[:, qi * len(self.gene_ids):(qi + 1) * len(self.gene_ids)]
        jac = self.projection[qi][None] + np.einsum('ih,nh,hg->nig', u / self.scale[:, None], 1-hidden*hidden, head)
        if query == self.basal_query:
            for j, gene in enumerate(self.observed_gene_ids):
                jac[:, :, self.gene_ids.index(gene)] = np.eye(len(self.observed_gene_ids))[:, j]
        return jac

    def save(self, path):
        meta = dict(query_ids=self.query_ids, gene_ids=self.gene_ids, observed_gene_ids=self.observed_gene_ids,
                    basal_query=self.basal_query, source_id=self.source_id, config=asdict(self.config))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as handle:
            np.savez_compressed(handle, **{f'p{i}': p for i, p in enumerate(self.params)},
                                mean=self.mean, scale=self.scale, projection=self.projection,
                                metadata=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            return cls(tuple(data[f'p{i}'] for i in range(4)), data['mean'], data['scale'], data['projection'],
                       tuple(meta['query_ids']), tuple(meta['gene_ids']), tuple(meta['observed_gene_ids']),
                       meta['basal_query'], meta['source_id'], Config(**meta['config']))


@dataclass
class OperatorFit:
    operator: RecoverableOperator
    history: list


def fit_recoverable_operator(bank, reference_amplitudes, reference_weights, observed_gene_ids, config=Config()):
    """Fit response codes from basal mixtures, using reference molecular outcomes.

    The caller supplies mixture masses and their sampling weights explicitly.
    No H rows or held molecular observations enter this reference fit.
    """
    amplitudes = np.asarray(reference_amplitudes, dtype=float)
    weights = np.asarray(reference_weights, dtype=float)
    if (amplitudes.ndim != 2 or amplitudes.shape[1] != len(bank.state_ids)
            or not np.isfinite(amplitudes).all() or (amplitudes < 0).any()
            or weights.shape != (len(amplitudes),) or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError('explicit nonnegative mixtures and positive sampling weights required')
    weights = weights / weights.sum()
    indices = [bank.gene_ids.index(g) for g in observed_gene_ids]
    qi = bank.query_ids.index(bank.basal_query)
    basal = amplitudes @ bank.values[qi][:, indices]
    targets = np.einsum('mk,pkj->mpj', amplitudes, bank.values)
    inverse = np.linalg.pinv(np.sqrt(weights[:, None]) * basal, rcond=1e-10)
    projection = np.stack([inverse @ (np.sqrt(weights[:, None]) * targets[:, p]) for p in range(len(bank.query_ids))])
    projection[qi][:, indices] = np.eye(len(indices))
    residual_targets = (targets - np.einsum('mg,pgj->mpj', basal, projection)).reshape(len(basal), -1)
    fixed = np.array([qi * len(bank.gene_ids) + j for j in indices])
    residual_targets[:, fixed] = 0.
    mean = weights @ basal
    scale = np.sqrt(weights @ ((basal - mean) ** 2))
    scale = np.where(scale > 0, scale, 1.)
    x = (basal - mean) / scale
    rng = np.random.default_rng(config.seed)
    params = (rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], config.hidden)), np.zeros(config.hidden),
              np.zeros((config.hidden, residual_targets.shape[1])), np.zeros(residual_targets.shape[1]))
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    history, best, best_loss = [], None, float('inf')
    for step in range(config.steps + 1):
        u, a, v, b = params
        hidden = np.tanh(x @ u + a)
        pred = hidden @ v + b
        pred[:, fixed] = 0.
        error = pred - residual_targets
        raw = float(np.sum(weights[:, None] * error * error) / (2 * error.shape[1]))
        cov = weights[:, None] * error / error.shape[1]
        cov[:, fixed] = 0.
        dh = (cov @ v.T) * (1 - hidden * hidden)
        grads = (x.T @ dh, dh.sum(0), hidden.T @ cov, cov.sum(0))
        grads = tuple(g + config.ridge * p for g, p in zip(grads, params))
        if not np.isfinite(raw) or any(not np.isfinite(g).all() for g in grads):
            raise FloatingPointError('nonfinite recoverable operator fit')
        if step % 10 == 0 or step == config.steps:
            history.append(dict(step=step, raw_risk=raw, gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads)))))
            if raw < best_loss:
                best_loss, best = raw, tuple(frozen(p) for p in params)
        if step == config.steps:
            break
        updated = []
        for j, (p, g) in enumerate(zip(params, grads)):
            first[j] = .9 * first[j] + .1 * g
            second[j] = .999 * second[j] + .001 * g*g
            updated.append(p - config.learning_rate * (first[j] / (1-.9**(step+1))) /
                           (np.sqrt(second[j] / (1-.999**(step+1))) + 1e-8))
        params = tuple(updated)
    return OperatorFit(RecoverableOperator(best, mean, scale, projection, bank.query_ids, bank.gene_ids,
                                          tuple(observed_gene_ids), bank.basal_query, bank.source_id, config), history)


@dataclass(frozen=True)
class RecoveredModel:
    direct: Model
    operator: RecoverableOperator

    def predict_raw(self, features, query='basal'):
        basal = self.direct.predict(features, gene_ids=self.operator.observed_gene_ids)
        return self.operator.predict_raw(basal, query)

    def predict(self, features, query='basal', gene_ids=None):
        basal = self.direct.predict(features, gene_ids=self.operator.observed_gene_ids)
        return self.operator.predict(basal, query, gene_ids)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.direct.save(path / 'direct.npz')
        self.operator.save(path / 'operator.npz')

    @classmethod
    def load(cls, path):
        return cls(Model.load(Path(path) / 'direct.npz'), RecoverableOperator.load(Path(path) / 'operator.npz'))


def regulatory_response_bank(basal_profiles, regulation, decay, interventions, dt, gene_ids, state_ids,
                             source_id='constructed-regulatory-dynamics'):
    """Finite positive production/decay intervention trajectories, before mixing.

    regulation[target,regulator]; each intervention=(production_multiplier,steps).
    Parameters are supplied, not inferred from observational H or basal counts.
    """
    basal, regulation, decay = np.asarray(basal_profiles, float), np.asarray(regulation, float), np.asarray(decay, float)
    if (basal.shape != (len(state_ids), len(gene_ids)) or regulation.shape != (len(gene_ids), len(gene_ids))
            or decay.shape != (len(gene_ids),) or not np.isfinite(basal).all() or (basal <= 0).any()
            or not np.isfinite(regulation).all() or not np.isfinite(decay).all() or (decay <= 0).any()
            or not np.isfinite(dt) or dt <= 0 or dt * decay.max() > 1):
        raise ValueError('positive finite dynamics and dt*max(decay)<=1 required')
    production = basal * decay
    offset = production + np.log(-np.expm1(-production)) - np.log1p(basal) @ regulation.T
    values, queries = [basal.copy()], ['basal']
    for name, (multiplier, steps) in interventions.items():
        multiplier = np.asarray(multiplier, float)
        if (name == 'basal' or multiplier.shape != decay.shape or not np.isfinite(multiplier).all()
                or (multiplier < 0).any() or not isinstance(steps, int) or steps < 0):
            raise ValueError('intervention multiplier/steps')
        state = basal.copy()
        for _ in range(steps):
            synthesis = np.logaddexp(0., offset + np.log1p(state) @ regulation.T)
            state = state * (1 - dt * decay) + dt * multiplier * synthesis
        if not np.isfinite(state).all():
            raise FloatingPointError('nonfinite regulatory trajectory')
        values.append(state)
        queries.append(name)
    return MolecularBank(np.stack(values), tuple(queries), tuple(state_ids), tuple(gene_ids), source_id,
                         'fixed-reference expression; production/decay finite time')


def response_pullback_metric(operator, basal, query='response', kappa=1.):
    """Freeze raw molecular susceptibility at H-only anchor basal predictions.

    operator may be a fixed linear readout [input_gene,output_gene] or a fitted
    RecoverableOperator. Returns (immutable metric[N,G,G], scalar normalization).
    No observed training RNA is used to construct the metric.
    """
    basal = np.asarray(basal, dtype=float)
    if not np.isfinite(kappa) or kappa < 0 or basal.ndim != 2:
        raise ValueError('pullback configuration')
    if isinstance(operator, RecoverableOperator):
        jac = operator.jacobian(basal, query)
    else:
        linear = np.asarray(operator, dtype=float)
        if linear.ndim != 2 or linear.shape[0] != basal.shape[1]:
            raise ValueError('linear readout shape')
        jac = np.broadcast_to(linear, (len(basal), *linear.shape))
    gram = np.einsum('nig,njg->nij', jac, jac)
    scale = float(np.trace(gram, axis1=1, axis2=2).mean() / basal.shape[1])
    if not np.isfinite(scale) or not np.isfinite(gram).all():
        raise ValueError('nonfinite molecular susceptibility')
    if scale <= 1e-12:
        scale = 1.
    return frozen(np.eye(basal.shape[1])[None] + kappa * gram / scale), scale


def fit_metric_native(features, targets, mask, groups, gene_ids, anchor_model, metric, config=Config()):
    """Same-start continuation of a positive native head under a frozen H metric.

    Select minimum scheduled metric risk; report raw risk separately. Optimizer
    moments restart equally in all comparison arms. The output is the ordinary
    prediction-only Model and needs neither metric nor molecular operator at H.
    """
    anchor_model.amplitudes(features)  # Validate the existing H identity contract.
    y, mask = np.asarray(targets, float), np.asarray(mask, bool)
    observed_weights(y, mask, groups)
    metric = np.asarray(metric, float)
    if metric.shape != (len(y), y.shape[1], y.shape[1]) or not np.isfinite(metric).all():
        raise ValueError('frozen metric shape/values')
    if not np.allclose(metric, metric.transpose(0, 2, 1)) or np.linalg.eigvalsh(metric).min() <= 0:
        raise ValueError('symmetric positive-definite metric required')
    idx = [anchor_model.bank.gene_ids.index(g) for g in gene_ids]
    dictionary = anchor_model.bank.values[anchor_model.bank.query_ids.index(anchor_model.bank.basal_query)][:, idx]
    x = (features.values - anchor_model.mean) / anchor_model.scale
    params = tuple(np.array(p, copy=True) for p in anchor_model.params)
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    history, best, best_risk = [], None, float('inf')
    for step in range(config.steps + 1):
        objective, grads = objective_gradient(params, x, y, mask, groups, dictionary, config.ridge, metric)
        if step % 10 == 0 or step == config.steps:
            pred = _amplitudes(params, x)[0] @ dictionary
            penalty = config.ridge / 2 * sum(float(np.sum(p*p)) for p in params)
            score = objective - penalty
            history.append(dict(step=step, metric_risk=score, raw_risk=raw_risk(y,pred,mask,groups),
                                gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads)))))
            if score < best_risk:
                best_risk, best = score, tuple(frozen(p) for p in params)
        if step == config.steps:
            break
        updated = []
        for j, (p, g) in enumerate(zip(params, grads)):
            first[j] = .9*first[j]+.1*g
            second[j] = .999*second[j]+.001*g*g
            updated.append(p-config.learning_rate*(first[j]/(1-.9**(step+1))) /
                           (np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        params = tuple(updated)
    model = Model(best, anchor_model.mean, anchor_model.scale, anchor_model.feature_ids,
                  anchor_model.base_reference, anchor_model.bank, config, tuple(gene_ids))
    return FitResult(model, history)
