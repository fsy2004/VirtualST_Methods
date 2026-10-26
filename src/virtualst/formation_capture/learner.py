"""Finite same-law learner and RNA-free Monte Carlo deployment.

This is a computational construction, not a validated scientific estimator.
Stochastic objectives are estimates, not acceptance/descent certificates. Every
committed step means only that the optimizer returned finite state. Failed work
and consumed random streams are retained; model/q/optimizer state is rolled back
to the last finite transaction. Deployment checkpoints never contain q or RNA.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import copy
import json
import math
import os
from pathlib import Path
import time
import uuid
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from .core import FormationCapture, SolverConfig
from .inputs import FeatureScaler, QueryInputs, TrainingScene


@dataclass(frozen=True)
class Schedule:
    cycles: int = 10
    q_steps: int = 2
    global_steps: int = 1
    q_draws: int = 4
    global_q_draws: int = 4
    risk_draws: int = 8
    rho: float = 0.01
    q_lr: float = 0.001
    global_lr: float = 0.001
    raw_parameter_l2: float = 0.0
    seed: int = 1234
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        for key in ('cycles', 'q_steps', 'global_steps', 'q_draws',
                    'global_q_draws', 'risk_draws'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('rho', 'q_lr', 'global_lr'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not math.isfinite(self.raw_parameter_l2) or self.raw_parameter_l2 < 0:
            raise ValueError('raw_parameter_l2 must be finite and nonnegative')
        if not isinstance(self.seed, int) or self.seed < 0 or self.seed >= 2**63 - 16:
            raise ValueError('seed must be an integer in [0, 2**63-16)')
        if self.max_seconds is not None and (
                not math.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError('max_seconds must be finite and positive')


def gaussian_kl(nu: Tensor, ell: Tensor, mu: Tensor, log_scale: Tensor) -> Tensor:
    """Whole-scene diagonal Gaussian KL; no division by atoms or dimensions."""
    return (log_scale - ell + 0.5 * (
        torch.exp(2 * (ell - log_scale))
        + (nu - mu).square() * torch.exp(-2 * log_scale) - 1)).sum()


def poisson_nll(rates: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
    """Mean over joint draws, sum over observed native entries, exact zeros.

    A zero rate at an observed zero has score zero; a positive observed count
    at zero rate has infinite score and fails the finite transaction. No floor
    changes the observation law. Missing entries are not read arithmetically.
    """
    values = rates[..., mask]
    y = counts[mask].to(dtype=rates.dtype)
    if (values < 0).any() or not torch.isfinite(values).all():
        raise FloatingPointError('nonfinite or negative native Poisson rate')
    # Clamping only the log argument where y==0 avoids the undefined 0*log(0)
    # derivative; the zero-count score and derivative remain lambda and one.
    log_argument = torch.where(y > 0, values, torch.ones_like(values))
    return (values - y * log_argument.log() + torch.lgamma(y + 1)).sum(-1).mean()


def independent_mean_risk(rates_a: Tensor, rates_b: Tensor,
                          counts: Tensor, mask: Tensor) -> Tensor:
    """Unbiased cross-product risk when A and B are independent prior draws.

    Neither branch is detached: both complete formation derivatives contribute.
    This public algebra helper cannot certify independence of supplied tensors;
    the learner enforces independent named random streams.
    """
    a, b = rates_a.mean(0)[mask], rates_b.mean(0)[mask]
    y = counts[mask].to(dtype=a.dtype)
    return 0.5 * ((a - y) * (b - y)).sum()


def _finite(tree: Any) -> bool:
    if isinstance(tree, Tensor):
        return bool(torch.isfinite(tree).all())
    if isinstance(tree, Mapping):
        return all(_finite(x) for x in tree.values())
    if isinstance(tree, (tuple, list)):
        return all(_finite(x) for x in tree)
    if isinstance(tree, float):
        return math.isfinite(tree)
    return True


def _cpu_tree(tree: Any) -> Any:
    if isinstance(tree, Tensor):
        return tree.detach().cpu().clone()
    if isinstance(tree, dict):
        return {k: _cpu_tree(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_cpu_tree(v) for v in tree)
    return copy.deepcopy(tree)


def _generator(device: torch.device, seed: int) -> torch.Generator:
    result = torch.Generator(device=device)
    result.manual_seed(seed)
    return result


def _sample(mu: Tensor, log_scale: Tensor, draws: int,
            generator: torch.Generator) -> Tensor:
    epsilon = torch.randn((draws,) + tuple(mu.shape), device=mu.device,
                          dtype=mu.dtype, generator=generator)
    return mu.unsqueeze(0) + log_scale.exp().unsqueeze(0) * epsilon


def _kwargs(query: QueryInputs, scaler: FeatureScaler | None) -> dict[str, Tensor]:
    query.validate()
    result = dict(query.core_kwargs())
    if scaler is not None:
        if query.metadata.scaler_id != 'identity':
            raise ValueError('fitted scaler expects raw identity-scaled query features')
        if query.metadata.feature_recipe_id != scaler.recipe_id:
            raise ValueError('query descriptor recipe differs from fitted scaler')
        result['features'] = scaler.transform(result['features'])
    elif query.metadata.scaler_id != 'identity':
        raise ValueError('nonidentity features require an explicitly persisted fitting scaler')
    return result


@dataclass
class Prediction:
    mean: Tensor
    mc_standard_error: Tensor
    predictive_variance: Tensor
    rate_draws: Tensor
    seed: int
    bin_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    work: dict[str, Any]

    def covariance(self) -> Tensor:
        """Full native covariance in flattened (bin,gene) order, allocated on request."""
        flat = self.rate_draws.flatten(1)
        centered = flat - flat.mean(0)
        return centered.T @ centered / (flat.shape[0] - 1) + torch.diag(self.mean.flatten())

    def unions(self, q: Tensor) -> dict[str, Tensor]:
        """Shared-event QY moments; fractional Q is a weighted summary.

        The returned covariance is flattened (union,gene). Shot noise uses
        Q diag(mu_g) Q', including overlap; unions are never independently drawn.
        """
        if q.ndim != 2 or q.shape[1] != self.mean.shape[0]:
            raise ValueError('Q must have shape [unions,native bins]')
        if q.device != self.mean.device or q.dtype != self.mean.dtype:
            raise ValueError('Q must match prediction device/dtype')
        if not torch.isfinite(q).all() or (q < 0).any():
            raise ValueError('Q must be finite and nonnegative')
        draws = torch.einsum('ui,lig->lug', q, self.rate_draws)
        mean = draws.mean(0)
        flat = draws.flatten(1)
        centered = flat - flat.mean(0)
        latent = centered.T @ centered / (flat.shape[0] - 1)
        shot = torch.einsum('ui,vi,ig->uvg', q, q, self.mean)
        n, g = mean.shape
        covariance = latent.reshape(n, g, n, g)
        eye = torch.eye(g, dtype=q.dtype, device=q.device)
        covariance = covariance + torch.einsum('uvg,gh->ugvh', shot, eye)
        return {'mean': mean, 'mc_standard_error': draws.std(0, unbiased=True) / math.sqrt(draws.shape[0]),
                'covariance': covariance.reshape(n * g, n * g), 'rate_draws': draws}


def _model_config(model: FormationCapture) -> dict[str, Any]:
    return copy.deepcopy(model.config)


def _new_model(config: Mapping[str, Any]) -> FormationCapture:
    config = dict(config)
    if isinstance(config.get('solver'), Mapping):
        config['solver'] = SolverConfig(**config['solver'])
    return FormationCapture(**config)


def initialize_model(*, seed: int, dtype: torch.dtype = torch.float64,
                     device: str | torch.device = 'cpu', **config: Any) -> FormationCapture:
    """Seed diverse profiles and H networks without changing caller RNG state."""
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('model dtype must be float32 or float64')
    if not isinstance(seed, int) or seed < 0 or seed >= 2**63:
        raise ValueError('invalid initialization seed')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _new_model(config).to(device=device, dtype=dtype)
    model.initialization_seed = seed
    return model


def _atomic_new(path: str | Path, payload: dict[str, Any]) -> None:
    """Publish a new immutable file; never overwrite an accepted checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temp.open('xb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        # Hard-link publication is atomic and fails if the destination exists.
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Predictor:
    """Only shared fitted parameters, fitting-only scaler and lawful identity.

    Query is a fresh QueryInputs. No training scene/q/optimizer/counts are retained.
    Metadata is JSON-only provenance, not a second source of prediction tensors.
    """
    schema = 'virtualst.formation_capture.predictor.v1'

    def __init__(self, model: FormationCapture, *, gene_ids: Sequence[str],
                 scaler: FeatureScaler | None, identity: Mapping[str, Any],
                 schedule: Schedule, receipt: Mapping[str, Any]) -> None:
        self._model = copy.deepcopy(model).eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        self.gene_ids = tuple(gene_ids)
        self.scaler = copy.deepcopy(scaler)
        # JSON coercion excludes arbitrary tensor/object payloads in identity.
        self.identity = json.loads(json.dumps(dict(identity), allow_nan=False))
        self.schedule = schedule
        self.receipt = json.loads(json.dumps(dict(receipt), allow_nan=False))

    @torch.no_grad()
    def predict(self, query: QueryInputs, *, draws: int, seed: int) -> Prediction:
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
            raise ValueError('at least two prior draws required for Monte Carlo error')
        if not isinstance(seed, int) or seed < 0 or seed >= 2**63:
            raise ValueError('invalid prediction seed')
        if tuple(query.gene_ids) != self.gene_ids:
            raise ValueError('ordered gene panel differs from fitted panel')
        _check_query_identity(query, self.identity)
        kw = _kwargs(query, self.scaler)
        model_parameter = next(self._model.parameters())
        if kw['features'].device != model_parameter.device or kw['features'].dtype != model_parameter.dtype:
            raise ValueError('query features must match loaded model dtype/device')
        before = _core_work(self._model)
        mu, ell = self._model.prior(kw['features'], kw['areas'])
        w = _sample(mu, ell, draws, _generator(mu.device, seed))
        rates = self._model(w, **kw)
        if not _finite(rates) or (rates < 0).any():
            raise FloatingPointError('nonfinite/negative prior prediction')
        mean, variance = rates.mean(0), rates.var(0, unbiased=True)
        return Prediction(mean, (variance / draws).sqrt(), mean + variance,
                          rates, seed, tuple(query.bin_ids), self.gene_ids,
                          {'prior_draws': draws, 'forward_calls_returned': 1,
                           'core_before': before, 'core_after': _core_work(self._model)})

    def save(self, path: str | Path) -> None:
        parameter = next(self._model.parameters())
        payload = {'schema': self.schema, 'model_config': _model_config(self._model),
                   'model_state': _cpu_tree(self._model.state_dict()),
                   'dtype': str(parameter.dtype).removeprefix('torch.'),
                   'gene_ids': list(self.gene_ids),
                   'scaler': asdict(self.scaler) if self.scaler is not None else None,
                   'identity': self.identity, 'schedule': asdict(self.schedule),
                   'receipt': self.receipt}
        _atomic_new(path, payload)

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = 'cpu') -> Predictor:
        data = torch.load(path, map_location='cpu', weights_only=True)
        expected = {'schema', 'model_config', 'model_state', 'dtype', 'gene_ids',
                    'scaler', 'identity', 'schedule', 'receipt'}
        if not isinstance(data, dict) or set(data) != expected or data['schema'] != cls.schema:
            raise ValueError('not a lawful deployment checkpoint')
        if data['dtype'] not in ('float32', 'float64'):
            raise ValueError('unsupported model dtype')
        model = _new_model(data['model_config']).to(device=device, dtype=getattr(torch, data['dtype']))
        model.load_state_dict(data['model_state'], strict=True)
        if not _finite(model.state_dict()):
            raise ValueError('checkpoint parameters are not finite')
        scaler_data = data['scaler']
        if scaler_data is not None:
            scaler_data = dict(scaler_data)
            for key in ('mean', 'scale', 'fit_scene_ids'):
                scaler_data[key] = tuple(scaler_data[key])
        return cls(model, gene_ids=data['gene_ids'],
                   scaler=FeatureScaler(**scaler_data) if scaler_data is not None else None,
                   identity=data['identity'], schedule=Schedule(**data['schedule']),
                   receipt=data['receipt'])


def _core_work(model: FormationCapture) -> dict[str, Any]:
    # Core owns the nested solve counter implementation. Absence stays unknown.
    counter = getattr(model, 'work', None)
    if counter is None:
        return {'nested_solver_work': 'unavailable'}
    if hasattr(counter, 'as_dict'):
        return copy.deepcopy(counter.as_dict())
    if isinstance(counter, Mapping):
        return copy.deepcopy(dict(counter))
    if hasattr(counter, '__dataclass_fields__'):
        return asdict(counter)
    return {'nested_solver_work': 'unavailable'}


def _check_query_identity(query: QueryInputs, identity: Mapping[str, Any]) -> None:
    # Exact metadata fields are supplied by the input contract, not inferred
    # from a target assay's counts or total. Compare declared invariant subset.
    metadata = json.loads(json.dumps(asdict(query.metadata), allow_nan=False))
    for key, expected in identity['query_contract'].items():
        if key not in metadata or metadata[key] != expected:
            raise ValueError(f'query convention differs: {key}')


@dataclass
class FitResult:
    predictor: Predictor
    receipt: dict[str, Any]
    training_state: dict[str, Any] = field(repr=False)

    def save_training(self, path: str | Path) -> None:
        """Separate reproducibility state, deliberately rejected by Predictor.load.

        Includes terminal q/optimizer/RNG and no RNA tensors. This is an exact
        terminal snapshot; an automatic resume API is not asserted or provided.
        """
        _atomic_new(path, self.training_state)


def fit(model: FormationCapture, scenes: Sequence[TrainingScene], *,
        schedule: Schedule, identity: Mapping[str, Any],
        scaler: FeatureScaler | None = None) -> FitResult:
    """Finite alternating q/global Adam updates of the specified joint law.

    Mutates a private model copy. Caller model is never silently changed. The
    required identity fields are supplied before fitting and persisted. The
    initializer must already use diverse profiles (the core default does).
    No validation data, target total, normalized RNA or query library size exists
    in this API. Deadline is a soft boundary checked before and after each step;
    completed over-deadline work is rolled back, not mislabelled uncomputed.
    """
    if not scenes:
        raise ValueError('at least one fitting scene required')
    required = {'git', 'source_identity', 'extractor_identity', 'atom_recipe',
                'area_reference', 'query_contract', 'calibration_flags'}
    if not required.issubset(identity):
        raise ValueError(f'identity missing {sorted(required - set(identity))}')
    # Explicit allowlist: prevent training arrays/teachers leaking into deployment.
    if set(identity) != required:
        raise ValueError('identity must contain only the declared provenance fields')
    identity = json.loads(json.dumps(dict(identity), allow_nan=False))
    if not isinstance(identity['query_contract'], dict) or not identity['query_contract']:
        raise ValueError('nonempty query_contract required')
    invariant_keys = {'assay_id', 'atom_recipe_id', 'mask_recipe_id',
                      'feature_recipe_id', 'extractor_id', 'pretraining_id',
                      'capture_convention_id', 'reference_area_px2',
                      'scaler_id', 'feature_unit', 'capture_kind', 'native_bins_disjoint'}
    if not invariant_keys.issubset(identity['query_contract']):
        raise ValueError(f'query_contract missing {sorted(invariant_keys - set(identity["query_contract"]))}')
    private = copy.deepcopy(model)
    private.train()
    core_work_initial = _core_work(private)
    parameters = list(private.parameters())
    if not parameters or not _finite(private.state_dict()):
        raise ValueError('initial model must have finite parameters')
    for p in parameters:
        p.requires_grad_(True)
    gene_ids = tuple(scenes[0].query.gene_ids)
    group_n: dict[str, int] = {}
    scene_ids: list[str] = []
    kwargs: list[dict[str, Tensor]] = []
    for scene in scenes:
        scene.validate()
        if tuple(scene.query.gene_ids) != gene_ids:
            raise ValueError('all scenes must use the same ordered gene panel')
        if len(scene.query.gene_ids) != private.n_genes:
            raise ValueError('model gene dimension differs from ordered scene panel')
        if scene.query.features.shape[1] != private.n_features:
            raise ValueError('model feature dimension differs from scene descriptors')
        _check_query_identity(scene.query, identity)
        scene_ids.append(scene.query.metadata.scene_id)
        group_n[scene.group_id] = group_n.get(scene.group_id, 0) + int(scene.mask.sum())
        kw = _kwargs(scene.query, scaler)
        if kw['features'].device != parameters[0].device or kw['features'].dtype != parameters[0].dtype:
            raise ValueError('fitting features must match model dtype/device')
        kwargs.append(kw)
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError('duplicate fitting scene IDs')
    if any(n <= 0 for n in group_n.values()):
        raise ValueError('each fitting group needs at least one observed native entry')
    if scaler is not None and set(scaler.fit_scene_ids) != set(scene_ids):
        raise ValueError('scaler must be fitted on exactly these fitting scenes')
    weights = [1.0 / (len(group_n) * group_n[s.group_id]) for s in scenes]
    q = []
    with torch.no_grad():
        for kw in kwargs:
            mu, ell = private.prior(kw['features'], kw['areas'])
            q.append(nn.ParameterList([nn.Parameter(mu.detach().clone()), nn.Parameter(ell.detach().clone())]))
    q_optim = [torch.optim.Adam(x.parameters(), lr=schedule.q_lr) for x in q]
    optimizer = torch.optim.Adam(parameters, lr=schedule.global_lr)
    streams = {name: _generator(parameters[0].device, schedule.seed + offset)
               for offset, name in enumerate(('q', 'global_q', 'risk_a', 'risk_b'))}
    work: dict[str, int] = {key: 0 for key in (
        'q_steps_attempted', 'q_steps_returned', 'q_steps_committed',
        'global_steps_attempted', 'global_steps_returned', 'global_steps_committed',
        'forward_calls_attempted', 'forward_calls_returned',
        'q_draws_generated', 'global_q_draws_generated',
        'risk_a_draws_generated', 'risk_b_draws_generated',
        'backwards_attempted', 'backwards_returned')}
    work['prior_calls_attempted'] = len(q)
    work['prior_calls_returned'] = len(q)
    work['fitting_scene_input_traversals'] = len(scenes)
    work['feature_scaler_transforms'] = len(scenes) if scaler is not None else 0
    work['state_snapshots_returned'] = 0
    history: list[dict[str, Any]] = []
    start = time.monotonic()
    status, failure = 'completed_finite_schedule', None
    phase, cycle, scene_index, step = 'initialization', -1, -1, -1

    def expired() -> bool:
        return schedule.max_seconds is not None and time.monotonic() - start >= schedule.max_seconds

    def forward_draws(mu: Tensor, ell: Tensor, count: int, stream: str,
                      kw: dict[str, Tensor]) -> Tensor:
        w = _sample(mu, ell, count, streams[stream])
        work[stream + '_draws_generated'] += count
        work['forward_calls_attempted'] += 1
        rates = private(w, **kw)
        work['forward_calls_returned'] += 1
        return rates

    def snapshot() -> dict[str, Any]:
        result = {'model': copy.deepcopy(private.state_dict()),
                'q': [copy.deepcopy(x.state_dict()) for x in q],
                'optimizer': copy.deepcopy(optimizer.state_dict()),
                'q_optimizer': [copy.deepcopy(x.state_dict()) for x in q_optim]}
        work['state_snapshots_returned'] += 1
        return result

    def prior(kw: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        work['prior_calls_attempted'] += 1
        result = private.prior(kw['features'], kw['areas'])
        work['prior_calls_returned'] += 1
        return result

    def restore(state: dict[str, Any]) -> None:
        private.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        for module, saved, opt, saved_opt in zip(q, state['q'], q_optim, state['q_optimizer']):
            module.load_state_dict(saved)
            opt.load_state_dict(saved_opt)

    def update(loss: Tensor, opt: torch.optim.Optimizer,
               active: Sequence[Tensor], kind: str) -> dict[str, Any]:
        if not _finite(loss):
            raise FloatingPointError('objective estimate is not finite')
        work['backwards_attempted'] += 1
        loss.backward()
        work['backwards_returned'] += 1
        if any(p.grad is None or not _finite(p.grad) for p in active):
            raise FloatingPointError('missing or nonfinite active gradient')
        grad_norm = math.sqrt(sum(float(p.grad.detach().square().sum()) for p in active))
        if not math.isfinite(grad_norm):
            raise FloatingPointError('nonfinite gradient norm')
        opt.step()
        work[kind + '_steps_returned'] += 1
        if not _finite(private.state_dict()) or not all(_finite(x.state_dict()) for x in q) or not _finite(opt.state_dict()):
            raise FloatingPointError('optimizer returned nonfinite state')
        if expired():
            raise TimeoutError('finite deadline exceeded during returned step')
        return {'cycle': cycle, 'phase': phase, 'scene_index': scene_index,
                'step': step, 'preupdate_estimate': float(loss.detach()),
                'gradient_norm': grad_norm, 'meaning': 'finite_optimizer_return_no_descent_claim'}

    def commit(event: dict[str, Any], kind: str) -> dict[str, Any]:
        # The complete copy can fail (e.g. allocation/runtime error). Publish no
        # commit receipt until it succeeds; outer failure restores old accepted.
        candidate = snapshot()
        history.append(event)
        work[kind + '_steps_committed'] += 1
        return candidate

    accepted = snapshot()
    try:
        for cycle in range(schedule.cycles):
            phase = 'q'
            for p in parameters:
                p.requires_grad_(False)
            for scene_index, (scene, kw, weight, posterior, opt) in enumerate(zip(scenes, kwargs, weights, q, q_optim)):
                for step in range(schedule.q_steps):
                    if expired():
                        raise TimeoutError('finite deadline reached before step')
                    work['q_steps_attempted'] += 1
                    opt.zero_grad(set_to_none=True)
                    mu, ell = prior(kw)
                    rates = forward_draws(posterior[0], posterior[1], schedule.q_draws, 'q', kw)
                    loss = weight * (poisson_nll(rates, scene.counts, scene.mask)
                                     + gaussian_kl(posterior[0], posterior[1], mu, ell))
                    event = update(loss, opt, list(posterior.parameters()), 'q')
                    accepted = commit(event, 'q')
            phase, scene_index = 'global', -1
            for p in parameters:
                p.requires_grad_(True)
            for step in range(schedule.global_steps):
                if expired():
                    raise TimeoutError('finite deadline reached before step')
                work['global_steps_attempted'] += 1
                optimizer.zero_grad(set_to_none=True)
                terms = []
                for scene, kw, weight, posterior in zip(scenes, kwargs, weights, q):
                    mu, ell = prior(kw)
                    nu, qe = posterior[0].detach(), posterior[1].detach()
                    rates = forward_draws(nu, qe, schedule.global_q_draws, 'global_q', kw)
                    a = forward_draws(mu, ell, schedule.risk_draws, 'risk_a', kw)
                    b = forward_draws(mu, ell, schedule.risk_draws, 'risk_b', kw)
                    terms.append(weight * (poisson_nll(rates, scene.counts, scene.mask)
                        + gaussian_kl(nu, qe, mu, ell)
                        + schedule.rho * independent_mean_risk(a, b, scene.counts, scene.mask)))
                loss = torch.stack(terms).sum()
                if schedule.raw_parameter_l2:
                    loss = loss + 0.5 * schedule.raw_parameter_l2 * sum(p.square().sum() for p in parameters)
                event = update(loss, optimizer, parameters, 'global')
                accepted = commit(event, 'global')
    except (FloatingPointError, RuntimeError, ValueError, TimeoutError) as exc:
        restore(accepted)
        status = 'deadline_last_finite_state' if isinstance(exc, TimeoutError) else 'numerical_failure_last_finite_state'
        failure = {'type': type(exc).__name__, 'message': str(exc), 'phase': phase,
                   'cycle': cycle, 'scene_index': scene_index, 'step': step}
    finally:
        for p in parameters:
            p.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        for opt in q_optim:
            opt.zero_grad(set_to_none=True)
    receipt = {'status': status, 'failure': failure, 'history': history,
               'work': work, 'core_work_initial': core_work_initial,
               'core_work_terminal_including_failed_attempts': _core_work(private),
               'elapsed_seconds': time.monotonic() - start,
               'scene_ids': scene_ids, 'groups': group_n,
               'scene_weights': weights, 'schedule': asdict(schedule),
               'estimator': 'same_poisson_elbo_plus_two_independent_prior_mean_risk_branches',
               'scientific_status': 'unvalidated_computational_construction',
               'initialization': 'caller_supplied_core_state_not_reseeded_by_schedule',
               'initialization_seed': getattr(model, 'initialization_seed', None),
               'streams': {name: schedule.seed + i for i, name in enumerate(streams)}}
    predictor = Predictor(private, gene_ids=gene_ids, scaler=scaler,
                          identity=identity, schedule=schedule, receipt=receipt)
    training_state = {'schema': 'virtualst.formation_capture.training_terminal.v1',
                      'model_config': _model_config(private), 'model_state': _cpu_tree(private.state_dict()),
                      'q': [_cpu_tree(x.state_dict()) for x in q],
                      'optimizer': _cpu_tree(optimizer.state_dict()),
                      'q_optimizer': [_cpu_tree(x.state_dict()) for x in q_optim],
                      'rng_states': {name: rng.get_state().cpu() for name, rng in streams.items()},
                      'receipt': copy.deepcopy(receipt), 'identity': copy.deepcopy(identity),
                      'schedule': asdict(schedule), 'gene_ids': list(gene_ids),
                      'fitting_scene_metadata': [asdict(scene.query.metadata) for scene in scenes],
                      'observed_masks': [scene.mask.detach().cpu().clone() for scene in scenes],
                      'group_ids': [scene.group_id for scene in scenes],
                      'scaler': asdict(scaler) if scaler is not None else None}
    return FitResult(predictor, receipt, training_state)
