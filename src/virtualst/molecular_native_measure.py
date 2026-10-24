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


def objective_gradient(params, x, y, mask, groups, dictionary, ridge=0.):
    """Whole-boundary native raw risk; mask before subtraction; one ridge term."""
    weights = observed_weights(y, mask, groups)
    mask = np.asarray(mask, bool)
    amplitudes, hidden, logits = _amplitudes(params, x)
    pred = amplitudes @ dictionary
    delta = np.zeros_like(pred)
    delta[mask] = weights[mask] * (pred[mask] - np.asarray(y)[mask])
    raw = raw_risk(y, pred, mask, groups)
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


def compress_bank(bank, n_states, response_weight=1.):
    """Response-aware partition; average decoded responses, never decode mean state.

    Equal reference-state weights are explicit. This is a finite coreset choice,
    not a theorem that every image-conditioned within-cluster mixture is equal.
    """
    if not 1 <= n_states <= len(bank.state_ids) or response_weight < 0:
        raise ValueError('compression configuration')
    basal = bank.values[bank.query_ids.index(bank.basal_query)]
    response = (bank.values - basal[None]).transpose(1, 0, 2).reshape(len(bank.state_ids), -1)
    def normalize(a):
        scale = a.std(0)
        return (a - a.mean(0)) / np.where(scale > 0, scale, 1.)
    geometry = np.concatenate([normalize(basal), np.sqrt(response_weight) * normalize(response)], axis=1)
    chosen = [0]
    distance = np.sum((geometry - geometry[0]) ** 2, axis=1)
    for _ in range(1, n_states):
        distance[chosen] = -1
        new = int(np.argmax(distance))
        chosen.append(new)
        distance = np.minimum(distance, np.sum((geometry - geometry[new]) ** 2, axis=1))
    assignment = np.argmin(np.sum((geometry[:, None] - geometry[chosen][None]) ** 2, axis=2), axis=1)
    # Retain a representative in an otherwise empty identical-state cluster.
    for j, index in enumerate(chosen):
        assignment[index] = j
    values = np.stack([bank.values[:, assignment == j].mean(1) for j in range(n_states)], axis=1)
    return MolecularBank(values, bank.query_ids, tuple('cluster:' + str(j) for j in range(n_states)),
                         bank.gene_ids, bank.source_id + f'|response_coreset:{n_states}:{response_weight}',
                         bank.units, bank.basal_query)
