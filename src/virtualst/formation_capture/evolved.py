"""Finite evolved formation learner and RNA-free deployment.

New schema/factory: never load these states through the previous learner factory.
Scientific construction only; finite optimizer return does not establish efficacy.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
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

from .inputs import QueryInputs
from .evidence import FixedImageEvidence
from .hierarchy import AreaHierarchy, HierarchicalImagePrior
from .cooperative import CooperativeFormationCapture
from .count_law import CountLawSchedule, ProbeScales, ProbeSampler, fit_probe_scales, native_mean_score, pgf_score
from .learner import Prediction


@dataclass(frozen=True)
class EvolvedQuery:
    query: QueryInputs
    evidence: FixedImageEvidence
    hierarchy: AreaHierarchy

    def __post_init__(self):
        self.validate()

    def validate(self):
        self.query.validate()
        self.evidence.validate()
        self.hierarchy.validate()
        q, e, h = self.query, self.evidence, self.hierarchy
        if q.atom_ids != e.atom_ids or q.atom_ids != h.atom_ids:
            raise ValueError('query/evidence/hierarchy ordered atom identities differ')
        if q.metadata.scene_id != e.identity.scene_id or q.metadata.coordinate_id != e.identity.coordinate_id or q.metadata.coordinate_id != h.coordinate_id:
            raise ValueError('query/evidence/hierarchy scene/coordinate identities differ')
        if q.features.dtype != e.values.dtype or q.features.device != e.values.device:
            raise ValueError('query/evidence dtype/device mismatch')
        leaf = h.levels[0]
        if q.areas.dtype != leaf.areas.dtype or q.areas.device != leaf.areas.device or not torch.equal(q.areas, leaf.areas):
            raise ValueError('hierarchy must use exact supplied atom areas')
        if not torch.equal(q.edge_index, leaf.edge_index) or not torch.equal(q.edge_weight, leaf.edge_weight):
            raise ValueError('hierarchy leaf graph differs from declared formation geometry')


@dataclass(frozen=True)
class EvolvedTrainingScene:
    query: EvolvedQuery
    counts: Tensor
    mask: Tensor
    group_id: str

    def __post_init__(self):
        if not isinstance(self.counts, Tensor) or not isinstance(self.mask, Tensor) or self.counts.requires_grad:
            raise ValueError('fixed native counts/mask required')
        object.__setattr__(self, 'counts', self.counts.detach().clone())
        object.__setattr__(self, 'mask', self.mask.detach().clone())
        self.validate()

    def validate(self):
        self.query.validate()
        q = self.query.query
        shape = (len(q.bin_ids), len(q.gene_ids))
        if self.counts.shape != shape or self.mask.shape != shape or self.mask.dtype != torch.bool:
            raise ValueError('counts and observed mask must have native [bins,genes] shape')
        if self.counts.device != q.features.device or self.mask.device != q.features.device or self.counts.requires_grad:
            raise ValueError('fixed supervision device mismatch')
        if not isinstance(self.group_id, str) or not self.group_id or not bool(self.mask.any()):
            raise ValueError('known weighting group and at least one observed entry required')
        y = self.counts[self.mask]
        if not bool(torch.isfinite(y).all()) or bool((y < 0).any()) or not bool((y == y.round()).all()):
            raise ValueError('observed native counts must be finite nonnegative integers')
        if not bool((self.counts[~self.mask] == 0).all()):
            raise ValueError('missing entries require mask=False and zero storage')


@dataclass(frozen=True)
class EvidenceScaler:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    fit_scene_ids: tuple[str, ...]
    recipe_id: str
    definition: str = 'fitting_token_weighted_population_channel_moments'

    def __post_init__(self):
        if not self.mean or len(self.mean) != len(self.scale) or not all(math.isfinite(x) for x in self.mean):
            raise ValueError('invalid evidence scaler location')
        if not all(math.isfinite(x) and x > 0 for x in self.scale) or not self.recipe_id:
            raise ValueError('invalid evidence scale/recipe')
        if not self.fit_scene_ids or len(set(self.fit_scene_ids)) != len(self.fit_scene_ids):
            raise ValueError('unique evidence scale fitting scenes required')
        if self.definition != 'fitting_token_weighted_population_channel_moments':
            raise ValueError('unsupported evidence scaler definition')

    def transform(self, evidence: FixedImageEvidence):
        evidence.validate()
        if evidence.identity.feature_recipe_id != self.recipe_id or evidence.values.shape[-1] != len(self.mean):
            raise ValueError('evidence scaler recipe/width mismatch')
        x = evidence.values
        scaled = (x-x.new_tensor(self.mean))/x.new_tensor(self.scale)
        return torch.where(evidence.token_weights[..., None] > 0, scaled, torch.zeros_like(scaled))

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        for key in ('mean', 'scale', 'fit_scene_ids'):
            value[key] = tuple(value[key])
        return cls(**value)


def fit_evidence_scaler(scenes: Sequence[EvolvedTrainingScene], *, min_scale=1e-8):
    if not scenes or not math.isfinite(min_scale) or min_scale <= 0:
        raise ValueError('nonempty fitting evidence and finite scale floor required')
    total, mean, m2, ids, recipe = 0., None, None, [], None
    for scene in scenes:
        scene.validate()
        evidence = scene.query.evidence
        ids.append(evidence.identity.scene_id)
        if recipe is None:
            recipe = evidence.identity.feature_recipe_id
        if recipe != evidence.identity.feature_recipe_id:
            raise ValueError('evidence scaler requires one feature recipe')
        x = evidence.values.detach().to(device='cpu', dtype=torch.float64).flatten(0, 1)
        w = evidence.token_weights.detach().to(device='cpu', dtype=torch.float64).flatten()
        mass = float(w.sum())
        batch_mean = (w[:, None]*x).sum(0)/mass
        batch_m2 = (w[:, None]*(x-batch_mean).square()).sum(0)
        if mean is None:
            mean, m2, total = batch_mean, batch_m2, mass
        else:
            if mean.shape != batch_mean.shape:
                raise ValueError('evidence widths differ')
            delta = batch_mean-mean
            m2 = m2+batch_m2+delta.square()*total*mass/(total+mass)
            mean = mean+delta*mass/(total+mass)
            total += mass
    return EvidenceScaler(tuple(mean.tolist()), tuple((m2/total).sqrt().clamp_min(min_scale).tolist()), tuple(ids), recipe)


class EvolvedFormationModel(nn.Module):
    """Explicit prior/formation combination with no dormant old prior network."""
    def __init__(self, *, prior: Mapping[str, Any], formation: Mapping[str, Any]):
        super().__init__()
        prior, formation = dict(prior), dict(formation)
        if formation.get('prior_mode') != 'external':
            raise ValueError('evolved wrapper requires external formation prior')
        self.image_prior = HierarchicalImagePrior(**prior)
        self.formation = CooperativeFormationCapture(**formation)
        if self.formation.n_states != self.image_prior.n_states or self.formation.n_features != self.image_prior.hidden:
            raise ValueError('conditioner/formation latent and feature widths mismatch')
        self.config = {'prior': copy.deepcopy(self.image_prior.config), 'formation': copy.deepcopy(self.formation.config)}
        self.reset_work()

    def reset_work(self):
        self.image_prior.reset_work()
        self.formation.reset_work()
        self.work = {'encode_attempts': 0, 'encode_returns': 0, 'rate_attempts': 0,
                     'rate_returns': 0, 'noise_draws_generated': 0, 'noise_values_generated': 0}

    def encode(self, query: EvolvedQuery, scaler: EvidenceScaler):
        self.work['encode_attempts'] += 1
        query.validate()
        parameter = next(self.parameters())
        if query.evidence.values.dtype != parameter.dtype or query.evidence.values.device != parameter.device:
            raise ValueError('query dtype/device must match model')
        context = self.image_prior.encode(query.evidence, query.hierarchy, values=scaler.transform(query.evidence))
        self.work['encode_returns'] += 1
        return context

    def rates(self, query: EvolvedQuery, context, *, draws: int, generator: torch.Generator):
        if not isinstance(draws, int) or isinstance(draws, bool) or draws < 1:
            raise ValueError('positive finite draw count required')
        self.work['rate_attempts'] += 1
        scale = context.coefficient_log_std
        eps = torch.randn((draws,)+tuple(scale.shape), dtype=scale.dtype, device=scale.device, generator=generator)
        self.work['noise_draws_generated'] += draws
        self.work['noise_values_generated'] += eps.numel()
        w = self.image_prior.sample_state(context, query.hierarchy, eps)
        kw = query.query.core_kwargs()
        kw['features'] = context.fine_features
        value = self.formation(w, **kw)
        self.work['rate_returns'] += 1
        return value

    def work_snapshot(self):
        return {'wrapper': copy.deepcopy(self.work), 'prior': copy.deepcopy(self.image_prior.work),
                'formation': copy.deepcopy(self.formation.work)}


def initialize_evolved(*, seed: int, prior: Mapping[str, Any], formation: Mapping[str, Any],
                       dtype: torch.dtype = torch.float64, device='cpu'):
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError('invalid initialization seed')
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('float32/float64 required')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EvolvedFormationModel(prior=prior, formation=formation).to(device=device, dtype=dtype)
    model.initialization_seed = seed
    return model


CONTRACT_KEYS = ('assay_id', 'atom_recipe_id', 'mask_recipe_id', 'feature_recipe_id', 'extractor_id',
                 'pretraining_id', 'capture_convention_id', 'reference_area_px2', 'scaler_id',
                 'feature_unit', 'capture_kind', 'native_bins_disjoint')
EVIDENCE_KEYS = ('feature_recipe_id', 'extractor_id', 'pretraining_id', 'feature_unit')


def input_contract(query: EvolvedQuery):
    query.validate()
    return {'query': {k: getattr(query.query.metadata, k) for k in CONTRACT_KEYS},
            'evidence': {k: getattr(query.evidence.identity, k) for k in EVIDENCE_KEYS},
            'hierarchy_recipe_id': query.hierarchy.recipe_id,
            'hierarchy_limits': dict(query.hierarchy.limits)}


def _identity(value: Mapping[str, Any]):
    required = {'git', 'source_identity', 'input_contract', 'calibration_flags'}
    if not isinstance(value, Mapping) or set(value) != required:
        raise ValueError('identity requires exactly git/source_identity/input_contract/calibration_flags')
    value = json.loads(json.dumps(dict(value), allow_nan=False))
    if not isinstance(value['git'], str) or not value['git'] or not isinstance(value['source_identity'], str) or not value['source_identity']:
        raise ValueError('explicit immutable source identity required')
    if not isinstance(value['calibration_flags'], list) or not all(isinstance(x, str) and x for x in value['calibration_flags']):
        raise ValueError('calibration flags must be explicit strings')
    contract = value['input_contract']
    if not isinstance(contract, dict) or set(contract) != {'query', 'evidence', 'hierarchy_recipe_id', 'hierarchy_limits'}:
        raise ValueError('invalid invariant input contract')
    if set(contract['query']) != set(CONTRACT_KEYS) or set(contract['evidence']) != set(EVIDENCE_KEYS):
        raise ValueError('incomplete invariant input fields')
    if not isinstance(contract['hierarchy_recipe_id'], str) or not contract['hierarchy_recipe_id']:
        raise ValueError('hierarchy recipe required')
    return value


def _finite(value):
    if isinstance(value, Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, Mapping):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _cpu(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _save_new(path, value):
    """Atomic new-file publication. Existing accepted checkpoints never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        with temporary.open('xb') as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class EvolvedPredictor:
    schema = 'virtualst.formation_capture.evolved_predictor.v1'

    def __init__(self, model: EvolvedFormationModel, *, scaler: EvidenceScaler,
                 probe_scales: ProbeScales, gene_ids: tuple[str, ...], identity: Mapping[str, Any],
                 schedule: CountLawSchedule, receipt: Mapping[str, Any]):
        self._model = model.eval()
        self.scaler, self.probe_scales = scaler, probe_scales
        self.gene_ids = tuple(gene_ids)
        self.identity = _identity(identity)
        self.schedule = schedule
        self.receipt = copy.deepcopy(dict(receipt))
        if self.gene_ids != probe_scales.gene_ids or len(self.gene_ids) != model.formation.n_genes:
            raise ValueError('saved panel/model/probe scales differ')
        if scaler.fit_scene_ids != probe_scales.fit_scene_ids:
            raise ValueError('saved scale fitting memberships differ')

    @torch.no_grad()
    def predict(self, query: EvolvedQuery, *, draws: int, seed: int):
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
            raise ValueError('at least two complete prior draws required')
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
            raise ValueError('invalid prediction seed')
        query.validate()
        if tuple(query.query.gene_ids) != self.gene_ids or input_contract(query) != self.identity['input_contract']:
            raise ValueError('query panel or invariant input recipe differs from fitted model')
        before = self._model.work_snapshot()
        context = self._model.encode(query, self.scaler)
        rates = self._model.rates(query, context, draws=draws, generator=_generator(context.fine_features.device, seed))
        if not _finite(rates) or bool((rates < 0).any()):
            raise FloatingPointError('nonfinite/negative query rates')
        mean, variance = rates.mean(0), rates.var(0, unbiased=True)
        return Prediction(mean, (variance/draws).sqrt(), mean+variance, rates, seed,
                          tuple(query.query.bin_ids), self.gene_ids,
                          {'before': before, 'after': self._model.work_snapshot(), 'prior_draws': draws})

    def save(self, path):
        parameter = next(self._model.parameters())
        _save_new(path, {'schema': self.schema, 'model_config': copy.deepcopy(self._model.config),
                        'model_state': _cpu(self._model.state_dict()), 'dtype': str(parameter.dtype).removeprefix('torch.'),
                        'scaler': asdict(self.scaler), 'probe_scales': asdict(self.probe_scales),
                        'gene_ids': list(self.gene_ids), 'identity': self.identity,
                        'schedule': asdict(self.schedule), 'receipt': self.receipt})

    @classmethod
    def load(cls, path, *, device='cpu'):
        data = torch.load(path, map_location='cpu', weights_only=True)
        keys = {'schema', 'model_config', 'model_state', 'dtype', 'scaler', 'probe_scales',
                'gene_ids', 'identity', 'schedule', 'receipt'}
        if not isinstance(data, dict) or set(data) != keys or data['schema'] != cls.schema:
            raise ValueError('not an evolved deployment checkpoint')
        if data['dtype'] not in ('float32', 'float64'):
            raise ValueError('unsupported saved dtype')
        # Construct on CPU, without perturbing caller initialization randomness.
        with torch.random.fork_rng(devices=[]):
            model = EvolvedFormationModel(**data['model_config']).to(device=device, dtype=getattr(torch, data['dtype']))
        model.load_state_dict(data['model_state'], strict=True)
        if not _finite(model.state_dict()):
            raise ValueError('nonfinite saved model')
        return cls(model, scaler=EvidenceScaler.from_dict(data['scaler']),
                   probe_scales=ProbeScales.from_dict(data['probe_scales']), gene_ids=tuple(data['gene_ids']),
                   identity=data['identity'], schedule=CountLawSchedule.from_dict(data['schedule']), receipt=data['receipt'])


@dataclass
class EvolvedFitResult:
    predictor: EvolvedPredictor
    receipt: dict[str, Any]
    training_state: dict[str, Any] = field(repr=False)

    def save_training(self, path):
        _save_new(path, self.training_state)


def fit_evolved(model: EvolvedFormationModel, scenes: Sequence[EvolvedTrainingScene], *,
                schedule: CountLawSchedule, identity: Mapping[str, Any]) -> EvolvedFitResult:
    """Complete finite global learner; private model copy and fitting-only scales.

    Input/schema errors raise before fitting. Numerical/deadline failures return
    the last accepted finite state plus attempted-work/RNG evidence. No q exists.
    """
    if not scenes:
        raise ValueError('nonempty fitting scene set required')
    identity = _identity(identity)
    start = time.monotonic()
    private = copy.deepcopy(model)
    private.train()
    private.reset_work()
    params = list(private.parameters())
    if not params or not _finite(private.state_dict()):
        raise ValueError('initial model must be finite')
    for parameter in params:
        parameter.requires_grad_(True)
    genes = tuple(scenes[0].query.query.gene_ids)
    groups, group_scenes, ids, patient_groups = {}, {}, [], {}
    for scene in scenes:
        scene.validate()
        q = scene.query
        if tuple(q.query.gene_ids) != genes or len(genes) != private.formation.n_genes:
            raise ValueError('fitting panel mismatch')
        if input_contract(q) != identity['input_contract']:
            raise ValueError('fitting invariant identity mismatch')
        if q.evidence.values.dtype != params[0].dtype or q.evidence.values.device != params[0].device:
            raise ValueError('fitting dtype/device differs from model')
        if q.evidence.values.shape[-1] != private.image_prior.evidence_width:
            raise ValueError('evidence width mismatch')
        if private.image_prior.representation_mode == 'multiscale' and not q.hierarchy.transitions:
            raise ValueError('multiscale fitting requires hierarchy transitions')
        ids.append(q.query.metadata.scene_id)
        patient = q.query.metadata.patient_id
        if patient is not None:
            if patient in patient_groups and patient_groups[patient] != scene.group_id:
                raise ValueError('known patient cannot be split across fitting groups')
            patient_groups[patient] = scene.group_id
        groups[scene.group_id] = groups.get(scene.group_id, 0)+int(scene.mask.sum())
        group_scenes[scene.group_id] = group_scenes.get(scene.group_id, 0)+1
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate fitting scene identity')
    scaler = fit_evidence_scaler(scenes)
    probe_scales = fit_probe_scales(scenes)
    samplers = [ProbeSampler(s.mask, probe_scales, schedule) for s in scenes] if schedule.beta else []
    optimizer = torch.optim.Adam(params, lr=schedule.learning_rate)
    streams = {name: _generator(params[0].device, schedule.seed+i) for i, name in enumerate(('prior_a', 'prior_b', 'probes'))}
    work = dict(steps_attempted=0, steps_returned=0, steps_committed=0,
                backwards_attempted=0, backwards_returned=0, snapshots_attempted=0, snapshots_returned=0,
                fitting_scene_preflight_visits=len(scenes), evidence_scaler_scene_visits=len(scenes),
                evidence_scaler_token_slots=sum(s.query.evidence.token_weights.numel() for s in scenes),
                count_scale_scene_visits=len(scenes), training_scene_visits=0,
                count_scale_native_storage_entries=sum(s.counts.numel() for s in scenes),
                probes_attempted=0, probes_returned=0, probe_entries=0,
                mean_entries=0, rate_draws_a_attempted=0, rate_draws_b_attempted=0)
    history = []
    phase, step, scene_index = 'initial_snapshot', -1, -1
    status, failure = 'completed_finite_schedule', None

    def expired():
        return schedule.max_seconds is not None and time.monotonic()-start >= schedule.max_seconds

    def snapshot():
        work['snapshots_attempted'] += 1
        state = {'model': copy.deepcopy(private.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict())}
        work['snapshots_returned'] += 1
        return state

    accepted = snapshot()
    try:
        for step in range(schedule.steps):
            phase = 'prestep'
            if expired():
                raise TimeoutError('finite deadline reached before step')
            work['steps_attempted'] += 1
            optimizer.zero_grad(set_to_none=True)
            terms, mean_values, transform_values, family_counts = [], [], [], {}
            for scene_index, scene in enumerate(scenes):
                phase = 'scene_forward'
                if expired():
                    raise TimeoutError('finite deadline reached before scene')
                work['training_scene_visits'] += 1
                context = private.encode(scene.query, scaler)
                work['rate_draws_a_attempted'] += schedule.draws
                a = private.rates(scene.query, context, draws=schedule.draws, generator=streams['prior_a'])
                work['rate_draws_b_attempted'] += schedule.draws
                b = private.rates(scene.query, context, draws=schedule.draws, generator=streams['prior_b'])
                mean = native_mean_score(a, b, scene.counts, scene.mask)
                work['mean_entries'] += int(scene.mask.sum())
                mean_weight = 1/(len(groups)*groups[scene.group_id])
                term = mean_weight*mean
                mean_values.append(float(term.detach()))
                if schedule.beta:
                    phase = 'probe_score'
                    parts = []
                    sampler = samplers[scene_index]
                    for _ in range(schedule.probes):
                        work['probes_attempted'] += 1
                        selected, log_t, family, component = sampler.draw(generator=streams['probes'], dtype=a.dtype)
                        work['probe_entries'] += selected.numel()
                        parts.append(pgf_score(a.flatten(1)[:, selected], b.flatten(1)[:, selected],
                                               scene.counts.flatten()[selected], log_t))
                        work['probes_returned'] += 1
                        key = family+':scale'+str(component)
                        family_counts[key] = family_counts.get(key, 0)+1
                    transform = torch.stack(parts).mean()/(len(groups)*group_scenes[scene.group_id])
                    term = term+schedule.beta*transform
                    transform_values.append(float(transform.detach()))
                terms.append(term)
            phase, scene_index = 'backward', -1
            loss = torch.stack(terms).sum()
            if schedule.parameter_l2:
                loss = loss+.5*schedule.parameter_l2*sum(p.square().sum() for p in params)
            if not _finite(loss):
                raise FloatingPointError('nonfinite objective estimate')
            work['backwards_attempted'] += 1
            loss.backward()
            work['backwards_returned'] += 1
            missing = [name for name, p in private.named_parameters() if p.grad is None]
            if missing:
                raise FloatingPointError('unused trainable parameters: '+', '.join(missing))
            if not all(_finite(p.grad) for p in params):
                raise FloatingPointError('nonfinite complete model gradient')
            norm = math.sqrt(sum(float(p.grad.detach().square().sum()) for p in params))
            if not math.isfinite(norm):
                raise FloatingPointError('nonfinite gradient norm')
            phase = 'optimizer'
            optimizer.step()
            work['steps_returned'] += 1
            if not _finite(private.state_dict()) or not _finite(optimizer.state_dict()):
                raise FloatingPointError('nonfinite returned optimizer state')
            if expired():
                raise TimeoutError('finite deadline exceeded in returned step')
            event = {'step': step, 'objective_estimate': float(loss.detach()),
                     'native_mean_estimate': sum(mean_values), 'transform_estimate_before_beta': sum(transform_values),
                     'gradient_norm': norm, 'probe_family_components': family_counts,
                     'meaning': 'finite_optimizer_return_not_descent_or_efficacy'}
            phase = 'commit_snapshot'
            candidate = snapshot()
            if expired():
                raise TimeoutError('finite deadline exceeded while preparing commit snapshot')
            # No accepted state is replaced until its complete snapshot exists.
            history.append(event)
            accepted = candidate
            work['steps_committed'] += 1
    except (FloatingPointError, RuntimeError, ValueError, TimeoutError) as exc:
        private.load_state_dict(accepted['model'])
        optimizer.load_state_dict(accepted['optimizer'])
        status = 'deadline_last_finite_state' if isinstance(exc, TimeoutError) else 'numerical_failure_last_finite_state'
        failure = {'type': type(exc).__name__, 'message': str(exc), 'phase': phase,
                   'step': step, 'scene_index': scene_index}
    finally:
        optimizer.zero_grad(set_to_none=True)
    receipt = {'status': status, 'failure': failure, 'history': history, 'work': work,
               'nested_work_including_failed_attempts': private.work_snapshot(),
               'elapsed_seconds': time.monotonic()-start, 'scene_ids': ids, 'group_observed_entries': groups,
               'group_scene_counts': group_scenes, 'schedule': asdict(schedule),
               'known_patient_group_map': patient_groups,
               'group_identity_basis': 'caller_supplied_known_groups_not_a_claim_of_independence',
               'probe_laws': [s.describe() for s in samplers],
               'stream_seeds': {name: schedule.seed+i for i, name in enumerate(streams)},
               'initialization_seed': getattr(model, 'initialization_seed', None),
               'estimator': 'full_native_mean_plus_analytic_poisson_pgf_independent_branches_no_q',
               'scientific_status': 'unvalidated_computational_construction'}
    predictor = EvolvedPredictor(private, scaler=scaler, probe_scales=probe_scales, gene_ids=genes,
                                 identity=identity, schedule=schedule, receipt=receipt)
    terminal = {'schema': 'virtualst.formation_capture.evolved_training_terminal.v1',
                'model_config': copy.deepcopy(private.config), 'model_state': _cpu(private.state_dict()),
                'optimizer': _cpu(optimizer.state_dict()), 'rng_states': {k: v.get_state().cpu() for k, v in streams.items()},
                'scaler': asdict(scaler), 'probe_scales': asdict(probe_scales),
                'identity': identity, 'schedule': asdict(schedule), 'receipt': copy.deepcopy(receipt)}
    return EvolvedFitResult(predictor, receipt, terminal)

