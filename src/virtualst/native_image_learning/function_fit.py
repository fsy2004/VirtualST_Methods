"""Complete finite global-function learning, streamed anchor adjoints and query.

Input tensors are supplied, never loaded here. CPU prefix banks are not copied as
a whole to the model device or double precision. Optional volatile first-K
accepted-state encoder graphs replace their next replay, with complete covectors;
K=0 preserves serial replay. Retained graph memory requires actual qualification.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field, fields, replace, is_dataclass
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
import sys
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .evidence import SceneEvidence, EvidenceScaler
from .encoder import EncodedScene
from .observation import ObservationContract, normalize_observation_contract
from .shared_function import SharedFunctionModel, FunctionNumericalFailure, tensor_sha256
from .quadratic_function import QuadraticKernelModel


def _ids(value, name):
    if not isinstance(value, tuple) or not value or len(set(value)) != len(value) or not all(isinstance(x, str) and x for x in value):
        raise ValueError(f'{name} requires unique ordered nonempty IDs')


def _observation_contract(value):
    return normalize_observation_contract(value)


@dataclass(frozen=True)
class FunctionTrainingScene:
    evidence: SceneEvidence
    counts: Tensor
    observed: Tensor
    group_id: str
    gene_ids: tuple[str, ...]
    native_ids: tuple[str, ...]
    observation_contract: ObservationContract | Mapping[str, str]

    def __post_init__(self):
        if not isinstance(self.counts, Tensor) or not isinstance(self.observed, Tensor) or self.counts.requires_grad:
            raise ValueError('fixed native count and mask tensors required')
        object.__setattr__(self, 'counts', self.counts.detach().clone())
        object.__setattr__(self, 'observed', self.observed.detach().clone())
        object.__setattr__(self, 'observation_contract', ObservationContract.from_dict(self.observation_contract))
        self.validate()

    def validate(self):
        self.evidence.validate()
        _observation_contract(self.observation_contract)
        _ids(self.gene_ids, 'gene panel')
        _ids(self.native_ids, 'native count axis')
        if self.native_ids != self.evidence.geometry.native_ids:
            raise ValueError('native count IDs must exactly match the complete evidence axis')
        if self.counts.dtype not in (torch.int32, torch.int64, torch.float32, torch.float64):
            raise ValueError('native counts require integer or integer-valued floating storage')
        if self.counts.shape != (len(self.native_ids), len(self.gene_ids)) or self.observed.shape != self.counts.shape or self.observed.dtype != torch.bool:
            raise ValueError('native count/mask/panel shape mismatch')
        if self.counts.device != self.observed.device or self.counts.requires_grad or not bool(self.observed.any()):
            raise ValueError('fixed supervision and nonempty observed mask required')
        y = self.counts[self.observed]
        if not bool(torch.isfinite(y).all()) or bool((y < 0).any()) or not bool((y == y.round()).all()):
            raise ValueError('observed native counts must be finite nonnegative integers')
        if not bool((self.counts[~self.observed] == 0).all()):
            raise ValueError('unobserved storage must be zero with observed=False')
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError('explicit fitting group identity required')


@dataclass(frozen=True)
class FunctionSchedule:
    steps: int = 10
    learning_rate: float = .001
    tail_lr_factor: float = .1
    objective: str = 'native'
    eta: float = .001
    parameter_l2: float = 0.
    mean_form: str = 'moments'
    normalization: str = 'fit'
    seed: int = 394
    density_floor: float = 1e-6
    initial_mean_perturbation: float = .001
    max_seconds: float | None = None
    max_fit_units: int = 1_000_000
    max_fit_evidence_bytes: int = 3*1024**3
    max_native_values: int = 20_000_000
    max_feature_cache_bytes: int = 256*1024**2
    anchor_replay_rtol: float = 0.
    anchor_replay_atol: float = 0.
    max_retained_encoder_scenes: int = 0

    def __post_init__(self):
        if type(self.max_retained_encoder_scenes) is not int or not 0 <= self.max_retained_encoder_scenes <= 4:
            raise ValueError('max_retained_encoder_scenes must be an integer from0 through4')
        for name in ('steps', 'max_fit_units', 'max_fit_evidence_bytes', 'max_native_values', 'max_feature_cache_bytes'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.objective not in ('native', 'count_bound') or self.mean_form not in ('moments', 'quadratic_equivalent', 'quadratic') or self.normalization not in ('fit', 'identity'):
            raise ValueError('explicit objective/mean-form/preprocessing choice required')
        if self.objective == 'count_bound' and self.mean_form != 'moments':
            raise ValueError('count-bound objective requires the full moment path')
        for name in ('learning_rate', 'tail_lr_factor', 'eta', 'density_floor'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite positive')
        for name in ('parameter_l2', 'initial_mean_perturbation', 'anchor_replay_rtol', 'anchor_replay_atol'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite nonnegative')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63-4:
            raise ValueError('invalid finite RNG seed')
        if self.max_seconds is not None and not (math.isfinite(self.max_seconds) and self.max_seconds > 0):
            raise ValueError('finite positive deadline required')


class FunctionInitialStateFailure(RuntimeError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _finite(value):
    if isinstance(value, Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, Mapping):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _cpu(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _tensor_bytes(value):
    if isinstance(value, Tensor):
        if value.layout == torch.sparse_coo:
            return value._nnz()*(value.element_size()+value.sparse_dim()*value.indices().element_size())
        return value.numel()*value.element_size()
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(v) for v in value)
    if is_dataclass(value):
        return sum(_tensor_bytes(getattr(value, f.name)) for f in fields(value))
    return 0


def _json(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _source_identity(value):
    if not isinstance(value, Mapping) or set(value) != {'source_id', 'input_admission_id', 'calibration_flags', 'observation_contract'}:
        raise ValueError('source identity requires source_id/input_admission_id/calibration_flags/observation_contract')
    raw = dict(value)
    raw['observation_contract'] = _observation_contract(raw['observation_contract'])
    value = _json(raw)
    if not all(isinstance(value[k], str) and value[k] for k in ('source_id', 'input_admission_id')):
        raise ValueError('explicit source and supplied-input admission identity required')
    if not isinstance(value['calibration_flags'], list) or not all(isinstance(v, str) and v for v in value['calibration_flags']):
        raise ValueError('calibration flags must be explicit strings')
    value['observation_contract'] = _observation_contract(value['observation_contract'])
    return value


def _source_pins():
    """Bounded current source identity, not a full dependency-closure claim."""
    root = Path(__file__).resolve().parent
    result = {}
    for name in ('shared_function.py', 'quadratic_function.py', 'function_fit.py', 'evidence.py', 'encoder.py',
                 'pretrained_tail.py', 'observation.py', '__init__.py'):
        value = (root/name).read_bytes()
        result[name] = {'sha256': hashlib.sha256(value).hexdigest(), 'bytes': len(value)}
    return result


def _clock(expired):
    if expired is not None and expired():
        raise TimeoutError('finite shared-function deadline reached')


def _input_contract(scene: SceneEvidence):
    g = scene.geometry
    return _json({'evidence': scene.recipe_contract(), 'source_kind': g.source_kind,
                  'coordinate_transform_id': scene.identity.coordinate_transform_id,
                  'capture_kind': g.capture_kind if g.source_kind == 'microdomain' else None,
                  'reference_area_px2': g.reference_area_px2,
                  'coordinate_scale_policy': 'per_scene_declared_positive',
                  'domain_policy': 'encode_complete_scene_then_select_native_outputs'})


def _validate_precision(model):
    encoder_dtype = getattr(torch, model.config['encoder_dtype'])
    kernel_dtype = getattr(torch, model.config['kernel_dtype'])
    if any(p.dtype != encoder_dtype for p in model.encoder.parameters()):
        raise ValueError('encoder arithmetic differs from reconstructible model config')
    if any(p.dtype != kernel_dtype for name, p in model.named_parameters() if not name.startswith('encoder.')):
        raise ValueError('function arithmetic differs from reconstructible model config')
    if len({p.device for p in model.parameters()}) != 1:
        raise ValueError('model parameters must share one explicit compute device')


def _validate_estimator(model, schedule):
    if type(model) not in (SharedFunctionModel, QuadraticKernelModel):
        raise ValueError('unregistered function estimator class')
    if type(model) is QuadraticKernelModel:
        if schedule.objective != 'native' or schedule.mean_form != 'quadratic':
            raise ValueError('independent Q requires native risk and its quadratic mean, not Gaussian moments/bounds')
    elif schedule.mean_form == 'quadratic':
        raise ValueError('Gaussian model uses moments or the explicitly equivalent quadratic identity path')


def _new_function_model(family, config):
    if family == SharedFunctionModel.family_tag:
        return SharedFunctionModel(**config)
    if family == QuadraticKernelModel.family_tag:
        return QuadraticKernelModel(**config)
    raise ValueError('unknown saved function family; no factory fallback')


def _optimizer_groups(model, schedule):
    """Shared exact tail/adapter roles plus this family's actual kernel variables."""
    groups = model.encoder.optimizer_groups(base_lr=schedule.learning_rate,
                                           tail_lr_factor=schedule.tail_lr_factor)
    groups = [{**dict(group), 'params': list(group['params'])} for group in groups]
    function_parameters = [p for name, p in model.named_parameters() if not name.startswith('encoder.')]
    groups.append({'params': function_parameters, 'lr': schedule.learning_rate, 'role': 'function_parameters'})
    actual = [p for group in groups for p in group['params']]
    expected = list(model.parameters())
    if len({id(p) for p in actual}) != len(actual) or {id(p) for p in actual} != {id(p) for p in expected}:
        raise ValueError('optimizer roles must cover every actual parameter exactly once')
    if any(not math.isfinite(group.get('lr', schedule.learning_rate)) or group.get('lr', schedule.learning_rate) <= 0 for group in groups):
        raise ValueError('full function learner requires positive declared role learning rates')
    return groups


def _ancestry(model, supplied, fit_groups):
    value = supplied if supplied is not None else getattr(model, 'initialization_ancestry', None)
    if not isinstance(value, Mapping) or set(value) != {'kind', 'source_id', 'fit_group_ids', 'state_fingerprint'}:
        raise ValueError('bind parameter initialization to explicit ancestry and actual state fingerprint')
    value = _json(dict(value))
    if value['kind'] not in ('random', 'image_only', 'fitting_rna') or not isinstance(value['source_id'], str) or not value['source_id']:
        raise ValueError('unknown parameter supervision ancestry is not admitted')
    groups = value['fit_group_ids']
    if not isinstance(groups, list) or len(set(groups)) != len(groups) or not all(isinstance(x, str) and x for x in groups):
        raise ValueError('explicit unique ancestral fitting groups required')
    if value['kind'] == 'fitting_rna':
        if not groups or not set(groups).issubset(fit_groups):
            raise ValueError('initializer was RNA-trained outside the current fitting groups')
    elif groups:
        raise ValueError('non-RNA initializer cannot declare RNA fitting groups')
    if value['state_fingerprint'] != model.state_fingerprint():
        raise ValueError('actual initializer changed after its ancestry binding')
    return value


def _evidence_bytes(scene):
    # Supplied bank storage is counted without duplicating, casting or loading it.
    return sum(getattr(scene, name).numel()*getattr(scene, name).element_size()
               for name in ('values', 'valid', 'positions', 'halo_values', 'halo_valid', 'halo_positions')
               if getattr(scene, name) is not None)+_tensor_bytes(getattr(scene, 'prefix_auxiliary', None))


def _group_counts(scenes):
    groups, patient_groups = {}, {}
    for scene in scenes:
        groups[scene.group_id] = groups.get(scene.group_id, 0)+int(scene.observed.sum())
        patient = scene.evidence.identity.patient_id
        if patient is not None:
            if patient in patient_groups and patient_groups[patient] != scene.group_id:
                raise ValueError('a known patient cannot be split across fitting groups')
            patient_groups[patient] = scene.group_id
    return groups, patient_groups


def _fit_densities(scenes, groups, floor, *, geometry_dtype=torch.float64):
    genes = len(scenes[0].gene_ids)
    numerator = torch.zeros(genes, dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    observed_n = torch.zeros_like(numerator)
    for scene in scenes:
        # Match the fixed geometry arithmetic staged by the common encoder,
        # without staging or casting any prefix/pixel values.
        g = scene.evidence.geometry.to(device='cpu', dtype=geometry_dtype)
        if g.source_kind == 'native_index':
            exposure = torch.ones(len(g.native_ids), dtype=torch.float64)
        else:
            exposure = torch.sparse.mm(g.capture.detach().to(device='cpu', dtype=torch.float64),
                                       g.areas.detach().to(device='cpu', dtype=torch.float64)[:, None])[:, 0]
        y = scene.counts.detach().to(device='cpu', dtype=torch.float64)
        mask = scene.observed.detach().cpu()
        weight = 1/(len(groups)*groups[scene.group_id])
        # Missing values are storage zero by contract, but never enter as observations.
        numerator += weight*(torch.where(mask, y, 0.)*exposure[:, None]).sum(0)
        denominator += weight*(mask*exposure[:, None].square()).sum(0)
        observed_n += mask.sum(0)
    if bool((observed_n == 0).any()) or bool((denominator <= 0).any()):
        raise ValueError('each predicted gene needs supported fitting observations')
    if not bool((numerator > 0).any()):
        raise ValueError('all-zero fitting panel requires a separate declared degenerate model')
    exact = (numerator/denominator).clamp_min(0.)
    admitted = exact.clamp_min(floor)
    return admitted, {'definition': 'masked_group_weighted_homogeneous_native_density',
                      'unfloored': exact.tolist(), 'admitted': admitted.tolist(),
                      'floor': floor, 'floor_gene_indices': torch.nonzero(exact < floor).flatten().tolist(),
                      'geometry_arithmetic': str(geometry_dtype),
                      'observations_per_gene': observed_n.to(torch.int64).tolist()}


def _select_anchors(scenes, n_inducing, generator, work):
    by_group = {}
    for scene in scenes:
        by_group.setdefault(scene.group_id, []).extend((scene.evidence.identity.scene_id, uid)
                                                     for uid in scene.evidence.geometry.unit_ids)
    if sum(map(len, by_group.values())) < n_inducing:
        raise ValueError('inducing count exceeds distinct fitting units; no silent truncation')
    ordered = {}
    for group in sorted(by_group):
        pool = by_group[group]
        order = torch.randperm(len(pool), generator=generator).tolist()
        work['anchor_random_permutation_values'] += len(pool)
        ordered[group] = [pool[k] for k in order]
    refs, cursors = [], {g: 0 for g in ordered}
    while len(refs) < n_inducing:
        for group, pool in ordered.items():
            position = cursors[group]
            if position < len(pool):
                refs.append(pool[position])
                cursors[group] += 1
                if len(refs) == n_inducing:
                    break
    return tuple(refs)


def _hook_maps(owner):
    names = ('_forward_pre_hooks', '_forward_hooks', '_forward_pre_hooks_with_kwargs',
             '_forward_hooks_with_kwargs', '_forward_hooks_always_called',
             '_backward_pre_hooks', '_backward_hooks', '_post_accumulate_grad_hooks')
    return tuple((name, tuple((k, v if type(v) is bool else id(v))
                             for k, v in (getattr(owner, name, None) or {}).items())) for name in names)


def _tensor_ownership(value):
    """Version/storage metadata only: no prefix/parameter byte scans."""
    pointer = (value._indices().data_ptr(), value._values().data_ptr()) if value.layout == torch.sparse_coo else value.data_ptr()
    return (id(value), value._version, pointer, tuple(value.shape), str(value.dtype),
            str(value.device), str(value.layout), value.requires_grad,
            tuple(value.stride()) if value.layout == torch.strided else None, _hook_maps(value))


def _ownership(value):
    if isinstance(value, Tensor):
        return ('tensor', _tensor_ownership(value))
    if is_dataclass(value):
        return (type(value).__qualname__, id(value), tuple((f.name, _ownership(getattr(value, f.name))) for f in fields(value)))
    if isinstance(value, Mapping):
        return tuple((k, _ownership(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_ownership(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError('unsupported mutable object in retained encoder graph identity')


def _graph_dispatch(model):
    devices = sorted({p.device.index for p in model.parameters() if p.device.type == 'cuda'})
    cuda_rng = tuple((d, torch.cuda.get_rng_state(d).cpu().numpy().tobytes()) for d in devices)
    rng = (torch.random.get_rng_state().numpy().tobytes(), cuda_rng)
    cuda = torch.backends.cuda
    flags = (torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled('cpu'), torch.is_autocast_enabled('cuda'),
        torch.is_autocast_cache_enabled(),
        str(torch.get_autocast_dtype('cpu')), str(torch.get_autocast_dtype('cuda')),
        torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        cuda.matmul.allow_tf32, cuda.matmul.allow_fp16_reduced_precision_reduction,
        cuda.matmul.allow_bf16_reduced_precision_reduction, cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled(),
        getattr(cuda, 'cudnn_sdp_enabled', lambda: None)(), torch.backends.mha.get_fastpath_enabled(),
        torch.backends.cudnn.enabled, torch.backends.mkldnn.enabled,
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
        torch.get_float32_matmul_precision(), torch.get_num_threads())
    global_hooks = torch.nn.modules.module
    hooks = tuple((name, tuple((k, v if type(v) is bool else id(v))
                               for k, v in (getattr(global_hooks, name, None) or {}).items()))
                  for name in ('_global_forward_pre_hooks', '_global_forward_hooks',
                    '_global_forward_hooks_with_kwargs', '_global_forward_hooks_always_called',
                    '_global_backward_pre_hooks', '_global_backward_hooks'))
    return (flags, hooks), rng


def _graph_identity(model, scenes, scaler, work=None):
    """Exact ownership/version and deterministic-dispatch contract, not a hash."""
    dispatch = _graph_dispatch(model)
    if work is not None:
        work['retained_encoder_guard_checks'] += 1
        work['retained_encoder_guard_rng_state_bytes'] += len(dispatch[1][0])+sum(len(v) for _,v in dispatch[1][1])
    return (id(model), tuple((n, _tensor_ownership(p)) for n, p in model.named_parameters()),
        tuple((n, _tensor_ownership(b)) for n, b in model.named_buffers()),
        tuple((n, id(m), id(type(m).forward), id(vars(m)['forward']) if 'forward' in vars(m) else None,
               _hook_maps(m), m.training,
               tuple(sorted((k, v) for k, v in vars(m).items()
                            if not k.startswith('_') and type(v) in (str, int, float, bool, type(None)))))
              for n, m in model.named_modules()),
        _ownership(model.config), _ownership(model.encoder.config), _ownership(scaler),
        tuple(_ownership(s) for s in scenes), dispatch)


@dataclass
class AcceptedEncoderGraphs:
    """Volatile one-use roots, never attached to a model or persisted state."""
    roots: list
    identity: tuple
    feature_ownership: tuple
    root_ownership: tuple
    status: str = 'LIVE'
    consumed_scenes: list = field(default_factory=list)

    def __getstate__(self):
        raise TypeError('volatile accepted encoder graphs cannot be serialized or deep-copied')

    def invalidate(self, work, reason):
        remaining = sum(root is not None for root in self.roots)
        self.roots[:] = [None] * len(self.roots)
        work['retained_encoder_graphs_invalidated'] += remaining
        self.status = 'INVALID'


@dataclass(frozen=True)
class FunctionFeatureCache:
    """Detached complete-scene inputs and optional nonserializable live roots."""
    contexts: tuple[EncodedScene, ...]
    features: tuple[Tensor, ...]
    scene_ids: tuple[str, ...]
    model_instance: int
    parameter_versions: tuple[int, ...]
    logical_bytes: int
    encoder_graphs: AcceptedEncoderGraphs | None = field(default=None, repr=False, compare=False)

    def invalidate_graphs(self, work, reason):
        if self.encoder_graphs is not None:
            self.encoder_graphs.invalidate(work, reason)


def _cached_ownership(contexts, features):
    return (tuple(_ownership(c) for c in contexts), tuple(_tensor_ownership(x) for x in features))


def _feature_cache(model, scenes, scaler, schedule, work, expired=None, *, retain_encoder_graphs=False):
    start_versions = model.parameter_versions()
    contexts, inputs, total_bytes = [], [], 0
    k = min(schedule.max_retained_encoder_scenes, len(scenes)) if retain_encoder_graphs else 0
    roots = [None] * len(scenes)
    with torch.enable_grad():
        identity = _graph_identity(model, scenes, scaler, work) if k else None
    try:
        for j, scene in enumerate(scenes):
            _clock(expired)
            work['feature_refresh_scene_attempts'] += 1
            # Identical grad-enabled dispatch at K0/K>0. Only ownership differs.
            with torch.enable_grad():
                live = model.encoder(scene.evidence, scaler, encoder_state_id='fitting_current_state')
                x = model.features(live)
            detached = {f.name: getattr(live, f.name).detach()
                        for f in fields(live) if isinstance(getattr(live, f.name), Tensor)}
            context = replace(live, **detached)
            if j < k:
                if x.grad_fn is None or not x.requires_grad:
                    raise ValueError('retained encoder feature requires a live differentiable root')
                roots[j] = x
                work['retained_encoder_graphs_created'] += 1
                work['retained_encoder_root_values'] += x.numel()
                work['retained_encoder_graph_peak_scenes'] = max(work['retained_encoder_graph_peak_scenes'], j+1)
            x = x.detach()
            total_bytes += _tensor_bytes(context)+_tensor_bytes(x)
            if total_bytes > schedule.max_feature_cache_bytes:
                raise ValueError('low-dimensional complete-scene feature cache exceeds declared cap')
            contexts.append(context)
            inputs.append(x)
            work['feature_refresh_scene_returns'] += 1
            work['feature_cache_values_generated'] += x.numel()
            del live, detached
            _clock(expired)
        with torch.enable_grad():
            if k and _graph_identity(model, scenes, scaler, work) != identity:
                raise ValueError('retained encoder refresh changed semantic state or RNG')
    except BaseException:
        work['retained_encoder_graphs_invalidated'] += sum(r is not None for r in roots)
        roots.clear()
        x = live = context = detached = None
        raise
    if model.parameter_versions() != start_versions:
        roots.clear()
        raise ValueError('parameters changed while full fitting contexts were encoded')
    work['feature_cache_peak_logical_bytes'] = max(work['feature_cache_peak_logical_bytes'], total_bytes)
    return FunctionFeatureCache(tuple(contexts), tuple(inputs),
        tuple(s.evidence.identity.scene_id for s in scenes), id(model), start_versions, total_bytes,
        AcceptedEncoderGraphs(roots, identity, _cached_ownership(contexts, inputs),
            tuple(_tensor_ownership(r) if r is not None else None for r in roots)) if k else None)


def _validate_cache(model, scenes, cache, scaler=None, work=None):
    if (cache.model_instance != id(model) or cache.parameter_versions != model.parameter_versions()
            or cache.scene_ids != tuple(s.evidence.identity.scene_id for s in scenes)):
        raise ValueError('full-context function inputs are stale or have different fitting membership')
    graphs = cache.encoder_graphs
    if graphs is not None:
        if graphs.status != 'LIVE':
            raise ValueError('retained encoder graph is consumed, invalid or already in use')
        with torch.enable_grad():
            if (scaler is None or graphs.identity != _graph_identity(model, scenes, scaler, work) or
                    graphs.feature_ownership != _cached_ownership(cache.contexts, cache.features)):
                raise ValueError('retained encoder graph semantic state, input ownership or RNG changed')


def _anchor_rows(cache, refs):
    lookup = {sid: k for k, sid in enumerate(cache.scene_ids)}
    rows = []
    for sid, uid in refs:
        if sid not in lookup:
            raise ValueError('anchor scene absent from current complete contexts')
        j = lookup[sid]
        if uid not in cache.contexts[j].unit_ids:
            raise ValueError('anchor unit absent from current complete context')
        rows.append((j, cache.contexts[j].unit_ids.index(uid)))
    return rows


def _cached_anchors(model, cache, refs):
    rows = _anchor_rows(cache, refs)
    model.work['anchor_rows_gathered'] += len(rows)
    return torch.stack([cache.features[j][row] for j, row in rows])


@torch.enable_grad()
def _scene_data_term(model, scene, scaler, anchors, groups, schedule, work, basis=None,
                     context=None, feature_override=None):
    work['objective_scene_attempts'] += 1
    if context is None:
        context = model.encoder(scene.evidence, scaler, encoder_state_id='fitting_current_state')
    if basis is None:
        basis = model.prepare_basis(anchors)
    if schedule.mean_form in ('quadratic_equivalent', 'quadratic'):
        mean = model.quadratic_mean(context, basis, feature_override=feature_override)
        moments = None
    else:
        moments = model.moments(context, basis, feature_override=feature_override)
        mean = moments.native_mean
    y = scene.counts.to(device=mean.device, dtype=mean.dtype)
    mask = scene.observed.to(device=mean.device)
    work['native_supervision_values_staged'] += y.numel()
    raw_sum = .5*(mean[mask]-y[mask]).square().sum()
    native = raw_sum/(len(groups)*groups[scene.group_id])
    if schedule.objective == 'native':
        data_term = native
        bound_value = None
    else:
        bound = model.count_bound(moments, context, y, mask)
        nref = sum(groups.values())/len(groups)
        data_term = (nref/groups[scene.group_id])*bound
        bound_value = float(data_term.detach())
    if not _finite(data_term) or not _finite(native):
        raise FunctionNumericalFailure('nonfinite complete native objective')
    work['objective_scene_returns'] += 1
    return data_term, float(native.detach()), bound_value


def _regularizer(model, schedule):
    if type(model) is QuadraticKernelModel:
        if schedule.objective != 'native':
            raise ValueError('indefinite Q has no Gaussian count-bound/KL interpretation')
        base = model.coefficient_penalty()
        coefficient, kind = schedule.eta, 'quadratic_coefficient_ridge'
    else:
        base = model.global_kl()
        coefficient = schedule.eta if schedule.objective == 'native' else 1.
        kind = 'global_kl'
    value = coefficient*base
    penalty = base.new_zeros(())
    if schedule.parameter_l2:
        penalty = .5*schedule.parameter_l2*sum(p.square().sum() for p in model.parameters())
        value = value+penalty
    return value, {'kind': kind, 'raw_value': float(base.detach()), 'weight': coefficient,
                   'weighted_value': float((coefficient*base).detach())}, float(penalty.detach())


def _diagnostics(total, native, bound, regularizer, penalty, schedule):
    return {'objective': total, 'native_half_mse': native,
            'group_weighted_count_bound_nll': bound if schedule.objective == 'count_bound' else None,
            'regularizer': regularizer,
            'global_kl': regularizer['raw_value'] if regularizer['kind'] == 'global_kl' else None,
            'quadratic_coefficient_penalty': regularizer['raw_value'] if regularizer['kind'] == 'quadratic_coefficient_ridge' else None,
            'parameter_penalty': penalty}


def _evaluate_no_grad(model, scenes, refs, scaler, groups, schedule, work, expired=None, *, retain_encoder_graphs=False):
    work['objective_evaluations_attempted'] += 1
    with torch.no_grad():
        cache = _feature_cache(model, scenes, scaler, schedule, work, expired,
                               retain_encoder_graphs=retain_encoder_graphs)
        try:
            return _evaluate_cached(model, scenes, refs, scaler, groups, schedule, work, expired, cache)
        except BaseException:
            cache.invalidate_graphs(work, 'postobjective_failed')
            raise


def _evaluate_cached(model, scenes, refs, scaler, groups, schedule, work, expired, cache):
    with torch.no_grad():
        anchors = _cached_anchors(model, cache, refs)
        basis = model.prepare_basis(anchors)
        total, native, bound = 0., 0., 0.
        for j, scene in enumerate(scenes):
            _clock(expired)
            term, raw, count = _scene_data_term(model, scene, scaler, anchors, groups, schedule, work,
                basis=basis, context=cache.contexts[j], feature_override=cache.features[j])
            total += float(term.detach())
            native += raw
            if count is not None:
                bound += count
            del term
            _clock(expired)
        regularizer, regularizer_info, penalty = _regularizer(model, schedule)
        total += float(regularizer)
        if not all(math.isfinite(x) for x in (total, native, bound, penalty)) or not _finite(regularizer_info):
            raise FunctionNumericalFailure('nonfinite accepted-state objective')
    work['objective_evaluations_returned'] += 1
    return anchors, _diagnostics(total, native, bound, regularizer_info, penalty, schedule), cache


@torch.enable_grad()
def _stream_gradient(model, scenes, refs, scaler, groups, schedule, work, expired, *, feature_cache=None):
    """Exact first-order chain at one theta, with complete anchor-context replay.

    Kernel-space leaves accumulate both direct feature and anchor covectors.
    Scattering the latter into the selected feature rows gives one complete
    encoder adjoint per scene. This is not a stop-gradient estimator.
    """
    cache = feature_cache if feature_cache is not None else _feature_cache(model, scenes, scaler, schedule, work, expired)
    completed = False
    try:
        _validate_cache(model, scenes, cache, scaler, work)
        if cache.encoder_graphs is not None:
            cache.encoder_graphs.status = 'IN_USE'
        result = _stream_gradient_cached(model, scenes, refs, scaler, groups, schedule, work, expired, cache)
        completed = True
        return result
    finally:
        cache.invalidate_graphs(work, 'gradient_finished' if completed else 'gradient_failed')
        if completed and cache.encoder_graphs is not None:
            cache.encoder_graphs.status = 'CONSUMED'


def _stream_gradient_cached(model, scenes, refs, scaler, groups, schedule, work, expired, cache):
    x_leaves = [x.detach().requires_grad_(True) for x in cache.features]
    anchors = _cached_anchors(model, cache, refs).detach().requires_grad_(True)
    total, native, bound = 0., 0., 0.
    for j, scene in enumerate(scenes):
        if expired():
            raise TimeoutError('deadline reached before streamed scene gradient')
        # Re-factor per scene: no retained graph spanning all scenes. Counted as
        # Dscene*R independent M-by-M factors, never one RM-by-RM factor.
        term, raw, count = _scene_data_term(model, scene, scaler, anchors, groups, schedule, work,
            context=cache.contexts[j], feature_override=x_leaves[j])
        total += float(term.detach())
        native += raw
        if count is not None:
            bound += count
        work['data_backwards_attempted'] += 1
        term.backward()
        work['data_backwards_returned'] += 1
        del term
    if anchors.grad is None or not _finite(anchors.grad):
        raise FunctionNumericalFailure('missing/nonfinite inducing-coordinate adjoint')
    anchor_covector = anchors.grad.detach().clone()
    covectors = []
    for x in x_leaves:
        if x.grad is None or not _finite(x.grad):
            raise FunctionNumericalFailure('missing/nonfinite complete kernel-input adjoint')
        covectors.append(x.grad.detach().clone())
    for k, (j, row) in enumerate(_anchor_rows(cache, refs)):
        covectors[j][row] += anchor_covector[k]
        work['anchor_covectors_scattered'] += 1
    for j, scene in enumerate(scenes):
        if expired():
            raise TimeoutError('deadline reached before anchor-context adjoint replay')
        work['encoder_adjoint_scene_attempts'] += 1
        graphs = cache.encoder_graphs
        if graphs is not None and (graphs.identity != _graph_identity(model, scenes, scaler, work) or
                graphs.feature_ownership != _cached_ownership(cache.contexts, cache.features)):
            raise ValueError('retained encoder graph semantic state changed before consumption')
        retained = graphs is not None and graphs.roots[j] is not None
        if graphs is not None and graphs.root_ownership[j] is not None and not retained:
            raise ValueError('retained canonical scene root was removed before its consumption')
        if retained:
            # Complete direct+anchor covectors are final before any root is used.
            if _tensor_ownership(graphs.roots[j]) != graphs.root_ownership[j]:
                raise ValueError('retained canonical scene root ownership changed')
            replay = graphs.roots[j]
            graphs.roots[j] = None
            graphs.consumed_scenes.append(j)
            work['retained_encoder_graphs_consumed'] += 1
        else:
            context = model.encoder(scene.evidence, scaler, encoder_state_id='fitting_same_state_full_feature_replay')
            replay = model.features(context)
            work['encoder_replay_scene_forwards'] += 1
            del context
        try:
            difference = (replay.detach()-cache.features[j]).abs()
            work['replay_values_compared'] += difference.numel()
            work['max_replay_absolute_error'] = max(work['max_replay_absolute_error'], float(difference.max()))
            relative = difference/cache.features[j].abs().clamp_min(1.)
            work['max_replay_unit_relative_error'] = max(work['max_replay_unit_relative_error'], float(relative.max()))
            if not torch.allclose(replay.detach(), cache.features[j],
                                  rtol=schedule.anchor_replay_rtol, atol=schedule.anchor_replay_atol):
                work['replay_checks_failed'] += 1
                raise FunctionNumericalFailure('complete feature replay differs at unchanged model state')
            (replay*covectors[j]).sum().backward()
            work['encoder_adjoint_scene_returns'] += 1
            if retained:
                work['retained_encoder_graph_consumption_returns'] += 1
        finally:
            replay = None
    regularizer, regularizer_info, penalty = _regularizer(model, schedule)
    if not _finite(regularizer):
        raise FunctionNumericalFailure('nonfinite global regularizer')
    total += float(regularizer.detach())
    work['regularizer_backwards_attempted'] += 1
    regularizer.backward()
    work['regularizer_backwards_returned'] += 1
    return _diagnostics(total, native, bound, regularizer_info, penalty, schedule)


def _save_new(path, value):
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


@dataclass
class FunctionPrediction:
    mean: Tensor
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    work: dict
    objective_mode: str
    model_family: str
    observation_contract: ObservationContract
    scene_id: str
    full_domain_id: str
    canonical_C0_id: str
    status: str = 'model_based_native_mean_no_calibrated_uncertainty_claim'

    def union_mean(self, union: Tensor):
        if union.ndim != 2 or union.shape[1] != self.mean.shape[0] or union.dtype != self.mean.dtype or union.device != self.mean.device:
            raise ValueError('union operator must match native mean dimensions/device/dtype')
        if not bool(torch.isfinite(union).all()) or bool((union < 0).any()):
            raise ValueError('finite nonnegative summary weights required')
        return union@self.mean

    def unions(self, union: Tensor):
        return {'mean': self.union_mean(union), 'gene_ids': self.gene_ids,
                'observation_contract': self.observation_contract,
                'scene_id': self.scene_id, 'full_domain_id': self.full_domain_id,
                'canonical_C0_id': self.canonical_C0_id,
                'model_family': self.model_family,
                'summary_kind': 'same_event_union_mean' if bool(((union == 0) | (union == 1)).all())
                                else 'weighted_native_summary_mean',
                'uncertainty': 'not_reported_or_calibrated_by_this_mean_interface'}


@torch.no_grad()
def score_function_prediction(prediction: FunctionPrediction, counts: Tensor, observed: Tensor, *,
                              scene_id: str, native_ids: tuple[str, ...], gene_ids: tuple[str, ...],
                              full_domain_id: str, canonical_C0_id: str,
                              observation_contract: ObservationContract | Mapping[str, str]):
    """Separate native scorer, with no image/model/query execution or adaptation.

    Returns per-scene sums/counts; independent-group aggregation is external and
    must follow the prospectively chosen endpoint rather than this helper's name.
    """
    if not isinstance(prediction, FunctionPrediction):
        raise ValueError('native scoring requires a native prediction, not a union/weighted-summary object')
    truth_contract = ObservationContract.from_dict(observation_contract)
    prediction.observation_contract.validate_request(truth_contract)
    if (scene_id != prediction.scene_id or full_domain_id != prediction.full_domain_id or
            canonical_C0_id != prediction.canonical_C0_id or native_ids != prediction.native_ids or
            gene_ids != prediction.gene_ids):
        raise ValueError('scoring truth and prediction have different scene/domain/native/panel identities')
    if not isinstance(counts, Tensor) or not isinstance(observed, Tensor) or counts.shape != prediction.mean.shape or observed.shape != counts.shape or observed.dtype != torch.bool or counts.device != observed.device:
        raise ValueError('native scoring count/mask dimensions or device mismatch')
    if counts.dtype not in (torch.int32, torch.int64, torch.float32, torch.float64) or not bool(observed.any()):
        raise ValueError('nonempty native integer-count scoring observations required')
    y = counts[observed]
    if not _finite(y) or bool((y < 0).any()) or not bool((y == y.round()).all()) or not bool((counts[~observed] == 0).all()):
        raise ValueError('scoring counts violate native nonnegative integer/missing-storage contract')
    if not _finite(prediction.mean) or bool((prediction.mean < 0).any()):
        raise ValueError('scoring prediction must be finite nonnegative native means')
    mask = observed.to(prediction.mean.device)
    residual = prediction.mean[mask].detach().to(device='cpu', dtype=torch.float64)-y.detach().to(device='cpu', dtype=torch.float64)
    total, n = float(residual.square().sum()), int(observed.sum())
    return {'sum_squared_error': total, 'observed_entries': n, 'count_mse': total/n,
            'scene_id': scene_id, 'full_domain_id': full_domain_id, 'canonical_C0_id': canonical_C0_id,
            'observation_contract': prediction.observation_contract.to_dict(),
            'model_family': prediction.model_family, 'objective_mode': prediction.objective_mode,
            'meaning': 'per_scene_native_error_not_group_generalization_or_20percent_achievement'}


class FunctionPredictor:
    schema = 'virtualst.native_image_learning.function_predictor.v2'

    def __init__(self, model: SharedFunctionModel, *, scaler: EvidenceScaler,
                 anchors: Tensor, anchor_refs: tuple[tuple[str, str], ...],
                 gene_ids: tuple[str, ...], input_contract: Mapping[str, Any],
                 source_identity: Mapping[str, Any], schedule: FunctionSchedule,
                 receipt: Mapping[str, Any], source_pins: Mapping[str, Any],
                 runtime_torch: str, encoder_fingerprint: str | None = None):
        _validate_precision(model)
        _validate_estimator(model, schedule)
        _ids(gene_ids, 'saved gene panel')
        if len(gene_ids) != model.n_genes or anchors.shape != (model.n_inducing, model.feature_width) or not _finite(anchors):
            raise ValueError('saved panel/anchor dimensions mismatch')
        if len(anchor_refs) != model.n_inducing or len(set(anchor_refs)) != len(anchor_refs) or any(sid not in scaler.fit_scene_ids for sid, _ in anchor_refs):
            raise ValueError('anchors must retain exact unique fitting membership')
        self._model = model.eval()
        self.scaler, self.gene_ids = scaler, tuple(gene_ids)
        self._anchors = anchors.detach().to(device=model.global_mean.device, dtype=model.global_mean.dtype).clone()
        self.anchor_refs = tuple(tuple(x) for x in anchor_refs)
        self.input_contract = _json(dict(input_contract))
        self.source_identity = _source_identity(source_identity)
        self.observation_contract = ObservationContract.from_dict(self.source_identity['observation_contract'])
        self.schedule = schedule
        self.receipt = copy.deepcopy(dict(receipt))
        self.source_pins, self.runtime_torch = _json(dict(source_pins)), runtime_torch
        if runtime_torch != str(torch.__version__):
            raise ValueError('checkpoint torch version differs; explicit migration/verification required')
        actual = model.encoder.state_fingerprint()
        if encoder_fingerprint is not None and actual != encoder_fingerprint:
            raise ValueError('frozen inducing coordinates do not match the saved encoder state')
        self.encoder_fingerprint = actual
        self.model_fingerprint = model.state_fingerprint()
        expected_model = self.receipt.get('terminal_accepted_model_fingerprint')
        if expected_model != self.model_fingerprint:
            raise ValueError('complete global function state differs from the accepted model fingerprint')
        self._parameter_versions = model.parameter_versions()
        self.anchor_sha256 = tensor_sha256(self._anchors)
        self.last_prediction_receipt = None

    def _check_source(self):
        if _source_pins() != self.source_pins:
            raise ValueError('shared-function source changed since fitting/loading')
        if str(torch.__version__) != self.runtime_torch:
            raise ValueError('runtime torch version differs from fitted predictor')

    @torch.no_grad()
    def predict(self, scene: SceneEvidence, *, native_ids: tuple[str, ...] | None = None,
                mean_form: str | None = None,
                requested_contract: ObservationContract | Mapping[str, str] | None = None):
        started = time.monotonic()
        self._check_source()
        if self._model.parameter_versions() != self._parameter_versions:
            raise ValueError('fitted predictor changed; anchors/global function must be refitted together')
        if not all(p.requires_grad for p in self._model.parameters()):
            raise ValueError('predictor parameter flags changed its declared forward dispatch')
        scene.validate()
        self.observation_contract.validate_request(requested_contract)
        if _input_contract(scene) != self.input_contract:
            raise ValueError('new scene differs from the fitted evidence/observation contract')
        n_units = len(scene.geometry.unit_ids)
        if self._model.n_functions*n_units*self._model.n_inducing > self._model.max_kernel_entries or n_units*self._model.n_genes > self._model.max_source_gene_values:
            raise ValueError('query kernel/moment work cap exceeded before encoder execution')
        form = self.schedule.mean_form if mean_form is None else mean_form
        permitted = ('quadratic',) if type(self._model) is QuadraticKernelModel else ('moments', 'quadratic_equivalent')
        if form not in permitted:
            raise ValueError('mean calculation does not belong to the saved actual model family')
        before = self._model.work_snapshot()
        status = 'failed'
        try:
            # No query optimization/backward: enable grad only to use the same
            # deterministic attention/checkpoint forward dispatch as fitting.
            with torch.enable_grad():
                context = self._model.encoder(scene, self.scaler, encoder_state_id=self.encoder_fingerprint)
                basis = self._model.prepare_basis(self._anchors)
                full = (self._model.quadratic_mean(context, basis) if form in ('quadratic_equivalent', 'quadratic')
                        else self._model.moments(context, basis).native_mean).detach()
            ids = tuple(scene.geometry.native_ids)
            if native_ids is not None:
                _ids(native_ids, 'query native subset')
                lookup = {uid: j for j, uid in enumerate(ids)}
                if any(uid not in lookup for uid in native_ids):
                    raise ValueError('query requested native IDs outside the supplied complete scene')
                index = torch.tensor([lookup[uid] for uid in native_ids], device=full.device)
                full, ids = full[index], native_ids
            status = 'returned'
        finally:
            self.last_prediction_receipt = {'status': status, 'elapsed_seconds': time.monotonic()-started,
                'source_bytes_read': sum(x['bytes'] for x in self.source_pins.values()),
                'work_before': before, 'work_after': self._model.work_snapshot()}
        return FunctionPrediction(mean=full, native_ids=ids, gene_ids=self.gene_ids,
            work={'before': before, 'after': self._model.work_snapshot(), 'mean_form': form},
            objective_mode=self.schedule.objective, model_family=self._model.family_tag,
            observation_contract=self.observation_contract, scene_id=scene.identity.scene_id,
            full_domain_id=scene.geometry.full_domain_id, canonical_C0_id=scene.geometry.canonical_C0_id)

    def save(self, path):
        self._check_source()
        if self._model.parameter_versions() != self._parameter_versions:
            raise ValueError('cannot save a modified predictor with stale anchors')
        if self._model.state_fingerprint() != self.model_fingerprint:
            raise ValueError('predictor tensors changed outside the declared model lifecycle')
        _save_new(path, {'schema': self.schema, 'model_family': self._model.family_tag,
            'model_config': copy.deepcopy(self._model.config),
            'model_state': _cpu(self._model.state_dict()), 'scaler': self.scaler.to_dict(),
            'anchors': _cpu(self._anchors), 'anchor_refs': [list(x) for x in self.anchor_refs],
            'anchor_sha256': self.anchor_sha256, 'encoder_fingerprint': self.encoder_fingerprint,
            'gene_ids': list(self.gene_ids), 'input_contract': self.input_contract,
            'source_identity': self.source_identity, 'source_pins': self.source_pins,
            'runtime_torch': self.runtime_torch, 'schedule': asdict(self.schedule), 'receipt': self.receipt})

    @classmethod
    def load(cls, path, *, device='cpu', max_bytes: int = 512*1024**2):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError('explicit positive checkpoint byte cap required')
        path = Path(path)
        if not path.is_file() or path.stat().st_size > max_bytes:
            raise ValueError('checkpoint absent or exceeds admitted byte cap')
        value = torch.load(path, map_location='cpu', weights_only=True)
        expected = {'schema', 'model_family', 'model_config', 'model_state', 'scaler', 'anchors', 'anchor_refs',
                    'anchor_sha256', 'encoder_fingerprint', 'gene_ids', 'input_contract',
                    'source_identity', 'source_pins', 'runtime_torch', 'schedule', 'receipt'}
        if not isinstance(value, dict) or set(value) != expected or value['schema'] != cls.schema:
            raise ValueError('not a shared-function deployment checkpoint')
        if tensor_sha256(value['anchors']) != value['anchor_sha256']:
            raise ValueError('saved inducing coordinate digest mismatch')
        if value['source_pins'] != _source_pins() or value['runtime_torch'] != str(torch.__version__):
            raise ValueError('saved code/runtime differs; no silent compatibility conversion')
        with torch.random.fork_rng(devices=[]):
            model = _new_function_model(value['model_family'], value['model_config']).to(device=device)
        # The explicit mixed-precision constructor recreates actual new classes.
        model.load_state_dict(value['model_state'], strict=True)
        if not _finite(model.state_dict()):
            raise ValueError('nonfinite fitted function state')
        return cls(model, scaler=EvidenceScaler.from_dict(value['scaler']), anchors=value['anchors'],
                   anchor_refs=tuple(tuple(x) for x in value['anchor_refs']), gene_ids=tuple(value['gene_ids']),
                   input_contract=value['input_contract'], source_identity=value['source_identity'],
                   schedule=FunctionSchedule(**value['schedule']), receipt=value['receipt'],
                   source_pins=value['source_pins'], runtime_torch=value['runtime_torch'],
                   encoder_fingerprint=value['encoder_fingerprint'])


@dataclass
class FunctionFitResult:
    predictor: FunctionPredictor
    receipt: dict
    training_state: dict = field(repr=False)

    def save_training(self, path):
        _save_new(path, self.training_state)


def fit_function(model: SharedFunctionModel, scenes: Sequence[FunctionTrainingScene], *,
                 schedule: FunctionSchedule, source_identity: Mapping[str, Any],
                 initialization_ancestry: Mapping[str, Any] | None = None,
                 anchor_refs: tuple[tuple[str, str], ...] | None = None) -> FunctionFitResult:
    """Finite joint encoder/kernel/q fit; caller model and supplied inputs preserved.

    Each accepted state has its own freshly evaluated post-update objective and
    matching anchors. RNG/work are not rolled back after a failed attempt.
    """
    if not scenes:
        raise ValueError('nonempty fitting scenes required')
    source_identity = _source_identity(source_identity)
    start = time.monotonic()
    private_copy_bytes = _tensor_bytes(model.state_dict())
    private = copy.deepcopy(model)
    # The common encoder is deterministic. Keep one evaluation-mode dispatch
    # with gradients enabled for fitting/evaluation/query; eval does not freeze it.
    private.eval()
    private.reset_work()
    _validate_precision(private)
    _validate_estimator(private, schedule)
    for p in private.parameters():
        p.requires_grad_(True)
    if not _finite(private.state_dict()):
        raise ValueError('initial shared-function state must be finite')
    ids, native_values, units, evidence_bytes = [], 0, 0, 0
    genes, contract = scenes[0].gene_ids, _input_contract(scenes[0].evidence)
    expected_kind = 'native_index' if private.observation_mode == 'native_index' else 'microdomain'
    for scene in scenes:
        scene.validate()
        if _observation_contract(scene.observation_contract) != source_identity['observation_contract']:
            raise ValueError('fitting count-assay/convention identities differ')
        if scene.gene_ids != genes or len(genes) != private.n_genes:
            raise ValueError('ordered fitting panel differs from model')
        if _input_contract(scene.evidence) != contract or scene.evidence.geometry.source_kind != expected_kind:
            raise ValueError('fitting evidence/observation contracts differ')
        if scene.evidence.mode != private.encoder.mode or scene.evidence.feature_width != private.encoder.input_width:
            raise ValueError('fitting evidence does not match encoder construction')
        n_units = len(scene.evidence.geometry.unit_ids)
        if private.n_functions*n_units*private.n_inducing > private.max_kernel_entries or n_units*private.n_genes > private.max_source_gene_values:
            raise ValueError('fitting kernel/moment cap exceeded before encoder execution')
        ids.append(scene.evidence.identity.scene_id)
        native_values += scene.counts.numel()
        units += len(scene.evidence.geometry.unit_ids)
        evidence_bytes += _evidence_bytes(scene.evidence)
    if len(set(ids)) != len(ids) or units > schedule.max_fit_units or evidence_bytes > schedule.max_fit_evidence_bytes or native_values > schedule.max_native_values:
        raise ValueError('duplicate fitting scene or explicit total input/work cap exceeded')
    groups, patients = _group_counts(scenes)
    fit_groups = tuple(sorted(groups))
    ancestry = _ancestry(private, initialization_ancestry, fit_groups)
    evidence = [scene.evidence for scene in scenes]
    scaler_method = EvidenceScaler.fit if schedule.normalization == 'fit' else EvidenceScaler.identity
    scaler = scaler_method(evidence, fit_scene_ids=tuple(ids), fit_group_ids=fit_groups,
                           scaler_id=f'function_{schedule.normalization}_fitting_only')
    work = {key: 0 for key in ('anchor_random_permutation_values', 'feature_refresh_scene_attempts',
        'feature_refresh_scene_returns', 'feature_cache_values_generated', 'feature_cache_peak_logical_bytes',
        'feature_cache_peak_retained_bound_bytes',
        'retained_encoder_graphs_created', 'retained_encoder_root_values',
        'retained_encoder_graph_peak_scenes',
        'retained_encoder_guard_checks', 'retained_encoder_guard_rng_state_bytes',
        'retained_encoder_graphs_consumed', 'retained_encoder_graph_consumption_returns',
        'retained_encoder_graphs_invalidated', 'encoder_replay_scene_forwards',
        'encoder_adjoint_scene_attempts', 'encoder_adjoint_scene_returns', 'anchor_covectors_scattered',
        'replay_values_compared', 'replay_checks_failed', 'max_replay_absolute_error', 'max_replay_unit_relative_error',
        'objective_scene_attempts', 'objective_scene_returns', 'objective_evaluations_attempted',
        'objective_evaluations_returned', 'native_supervision_values_staged', 'data_backwards_attempted',
        'data_backwards_returned', 'regularizer_backwards_attempted', 'regularizer_backwards_returned',
        'steps_attempted', 'steps_returned', 'steps_committed', 'snapshots_attempted', 'snapshots_returned')}
    work.update(fitting_preflight_scenes=len(scenes), evidence_scaler_scenes=len(scenes),
                fitting_evidence_bytes=evidence_bytes, fitting_units=units, native_storage_values=native_values,
                private_model_copy_tensor_bytes=private_copy_bytes, snapshot_tensor_bytes=0,
                restore_tensor_bytes=0)
    source_pins = _source_pins()
    work['source_pin_reads'] = 1
    work['source_bytes_read'] = sum(x['bytes'] for x in source_pins.values())
    rng = {'anchors': torch.Generator(device='cpu').manual_seed(schedule.seed),
           'initial_mean': torch.Generator(device=private.global_mean.device).manual_seed(schedule.seed+1)}
    if anchor_refs is None:
        refs = _select_anchors(scenes, private.n_inducing, rng['anchors'], work)
        selection = 'seeded_group_round_robin_without_replacement'
    else:
        refs = tuple(tuple(x) for x in anchor_refs)
        selection = 'explicit_fitting_only_unit_references'
    pool = {(s.evidence.identity.scene_id, uid) for s in scenes for uid in s.evidence.geometry.unit_ids}
    if len(refs) != private.n_inducing or len(set(refs)) != len(refs) or any(ref not in pool for ref in refs):
        raise ValueError('anchor identity/size/fitting membership mismatch')
    density, density_receipt = _fit_densities(scenes, groups, schedule.density_floor,
                                            geometry_dtype=getattr(torch, private.config['encoder_dtype']))
    initialization = private.initialize_native(density.to(private.intercept),
        mean_perturbation=schedule.initial_mean_perturbation, generator=rng['initial_mean'])
    parameter_groups = _optimizer_groups(private, schedule)
    optimizer = torch.optim.Adam(parameter_groups, lr=schedule.learning_rate)
    optimizer_roles = [{'role': group.get('role', group.get('name', 'encoder_role')),
                        'lr': group['lr'], 'parameters': sum(p.numel() for p in group['params'])}
                       for group in parameter_groups]
    history, phase, step = [], 'initial_objective', -1
    accepted_cache = after_cache = None

    def expired():
        return schedule.max_seconds is not None and time.monotonic()-start >= schedule.max_seconds

    def check_source():
        current = _source_pins()
        work['source_pin_reads'] += 1
        work['source_bytes_read'] += sum(x['bytes'] for x in current.values())
        if current != source_pins:
            raise ValueError('source changed during shared-function fitting')

    def snapshot(anchors, diagnostics):
        work['snapshots_attempted'] += 1
        candidate = {'model': copy.deepcopy(private.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
                     'anchors': anchors.detach().clone(), 'diagnostics': copy.deepcopy(diagnostics),
                     'encoder_fingerprint': private.encoder.state_fingerprint(),
                     'model_fingerprint': private.state_fingerprint()}
        work['snapshot_tensor_bytes'] += _tensor_bytes(candidate)
        work['snapshots_returned'] += 1
        return candidate

    try:
        initial_anchors, initial_diagnostics, initial_cache = _evaluate_no_grad(private, scenes, refs, scaler, groups, schedule, work, expired)
        phase = 'initial_snapshot'
        initial_candidate = snapshot(initial_anchors, initial_diagnostics)
        _clock(expired)
        accepted = initial_candidate
        accepted_cache = initial_cache
        work['feature_cache_peak_retained_bound_bytes'] = accepted_cache.logical_bytes
        del initial_candidate, initial_cache, initial_anchors
    except (RuntimeError, ValueError, FloatingPointError, TimeoutError, MemoryError) as exc:
        if accepted_cache is not None:
            accepted_cache.invalidate_graphs(work, 'initial_state_failed')
        raise FunctionInitialStateFailure('no accepted initial function state: '+str(exc),
            {'phase': phase, 'work': copy.deepcopy(work), 'nested_work': private.work_snapshot(),
             'elapsed_seconds': time.monotonic()-start, 'source_identity': source_identity}) from exc
    status, failure = 'completed_finite_schedule', None
    try:
        for step in range(schedule.steps):
            phase = 'prestep'
            if expired():
                raise TimeoutError('finite deadline reached before step')
            check_source()
            optimizer.zero_grad(set_to_none=True)
            work['steps_attempted'] += 1
            phase = 'streamed_gradient_and_anchor_replay'
            before = _stream_gradient(private, scenes, refs, scaler, groups, schedule, work, expired,
                                      feature_cache=accepted_cache)
            missing = [name for name, p in private.named_parameters() if p.grad is None]
            if missing:
                raise FunctionNumericalFailure('unconnected trainable parameters: '+', '.join(missing))
            if not all(_finite(p.grad) for p in private.parameters()):
                raise FunctionNumericalFailure('nonfinite complete function gradient')
            gradient_norm = math.sqrt(sum(float(p.grad.detach().square().sum()) for p in private.parameters()))
            if not math.isfinite(gradient_norm):
                raise FunctionNumericalFailure('nonfinite gradient norm')
            if expired():
                raise TimeoutError('finite deadline exceeded before optimizer return')
            phase = 'optimizer'
            # Every retained tape has been consumed/dropped before mutation.
            accepted_cache.invalidate_graphs(work, 'before_optimizer_mutation')
            optimizer.step()
            work['steps_returned'] += 1
            if not _finite(private.state_dict()) or not _finite(optimizer.state_dict()):
                raise FunctionNumericalFailure('nonfinite optimizer proposal')
            phase = 'candidate_objective'
            after_anchors, after, after_cache = _evaluate_no_grad(private, scenes, refs, scaler, groups, schedule, work, expired,
                retain_encoder_graphs=step+1 < schedule.steps)
            work['feature_cache_peak_retained_bound_bytes'] = max(work['feature_cache_peak_retained_bound_bytes'],
                                                                  accepted_cache.logical_bytes+after_cache.logical_bytes)
            if expired():
                raise TimeoutError('finite deadline exceeded during candidate evaluation')
            phase = 'candidate_snapshot'
            check_source()
            candidate = snapshot(after_anchors, after)
            if expired():
                raise TimeoutError('finite deadline exceeded during candidate snapshot')
            event = {'step': step, 'before': before, 'accepted_state': after,
                     'gradient_norm': gradient_norm, 'acceptance': 'finite_model_optimizer_objective_not_descent_certificate'}
            history.append(event)
            accepted = candidate
            accepted_cache = after_cache
            after_cache = None
            work['steps_committed'] += 1
            del candidate, after_anchors
    except (RuntimeError, ValueError, FloatingPointError, TimeoutError, MemoryError) as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc), 'phase': phase, 'step': step}
        for cache in (accepted_cache, after_cache):
            if cache is not None:
                cache.invalidate_graphs(work, 'before_rollback')
        try:
            work['restore_tensor_bytes'] += _tensor_bytes(accepted['model'])+_tensor_bytes(accepted['optimizer'])
            private.load_state_dict(accepted['model'])
            optimizer.load_state_dict(accepted['optimizer'])
        except Exception as rollback:
            raise FunctionInitialStateFailure('rollback could not restore the accepted function state',
                {'original_failure': failure, 'rollback_failure': str(rollback), 'work': copy.deepcopy(work),
                 'nested_work': private.work_snapshot()}) from rollback
        status = 'deadline_last_finite_state' if isinstance(exc, TimeoutError) else 'numerical_failure_last_finite_state'
    finally:
        for cache in (accepted_cache, after_cache):
            if cache is not None:
                cache.invalidate_graphs(work, 'fitting_exit')
        accepted_cache = after_cache = None
        optimizer.zero_grad(set_to_none=True)
    receipt = {'status': status, 'failure': failure, 'history': history,
        'initial_objective': initial_diagnostics, 'terminal_accepted_objective': accepted['diagnostics'],
        'terminal_accepted_model_fingerprint': accepted['model_fingerprint'],
        'work': work, 'nested_work_including_failed_attempts': private.work_snapshot(),
        'elapsed_seconds': time.monotonic()-start, 'schedule': asdict(schedule), 'fit_scene_ids': ids,
        'fit_group_observed_counts': groups, 'known_patient_group_map': patients,
        'group_interpretation': 'caller_declared_known_groups_not_independence_proof',
        'initial_parameter_ancestry': ancestry, 'initialization': initialization,
        'model_family': private.family_tag,
        'optimizer_roles': optimizer_roles,
        'runtime': {'torch': str(torch.__version__), 'python': sys.version.split()[0],
                    'encoder_dtype': private.config['encoder_dtype'], 'kernel_dtype': private.config['kernel_dtype'],
                    'device': str(private.global_mean.device)}, 'source_pins': source_pins,
        'native_density_initialization': density_receipt, 'anchor_selection': selection,
        'anchor_refs': [list(x) for x in refs],
        'rng_streams': {'anchors': schedule.seed, 'initial_mean': schedule.seed+1},
        'gradient_method': 'kernel_feature_leaf_gradients_plus_scattered_anchor_covectors_canonical_full_scene_adjoint',
        'encoder_graph_reuse': {'max_retained_encoder_scenes': schedule.max_retained_encoder_scenes,
            'selection': 'first_K_canonical_fitting_scenes_nonfinal_postobjective_only',
            'initial_and_terminal_retention': False, 'live_graphs_serialized': False,
            'memory_status': 'root_values_counted_graph_saved_tensor_peak_requires_resource_measurement'},
        'factorization_cost': 'streamed_gradient_refactors_R_M_by_M_blocks_per_scene; no_RM_by_RM_factor',
        'mean_equivalence': ('Gaussian_quadratic_equivalent_is_identity_not_independent_competitor'
                            if type(private) is SharedFunctionModel else
                            'independent_unconstrained_symmetric_Q_native_risk_and_coefficient_ridge'),
        'scientific_status': 'unvalidated_full_computational_construction_no_20percent_claim'}
    predictor = FunctionPredictor(private, scaler=scaler, anchors=accepted['anchors'], anchor_refs=refs,
        gene_ids=genes, input_contract=contract, source_identity=source_identity, schedule=schedule,
        receipt=receipt, source_pins=source_pins, runtime_torch=str(torch.__version__),
        encoder_fingerprint=accepted['encoder_fingerprint'])
    terminal = {'schema': 'virtualst.native_image_learning.function_training_terminal.v2',
        'model_family': private.family_tag,
        'model_config': copy.deepcopy(private.config), 'model_state': _cpu(private.state_dict()),
        'optimizer': _cpu(optimizer.state_dict()), 'rng_states': {k: v.get_state().cpu() for k, v in rng.items()},
        'anchors': _cpu(accepted['anchors']), 'anchor_refs': [list(x) for x in refs],
        'scaler': scaler.to_dict(), 'gene_ids': list(genes), 'source_identity': source_identity,
        'input_contract': contract, 'schedule': asdict(schedule), 'receipt': copy.deepcopy(receipt)}
    work['training_terminal_tensor_bytes'] = _tensor_bytes(terminal)
    receipt['nested_work_including_failed_attempts'] = private.work_snapshot()
    receipt['elapsed_seconds'] = time.monotonic()-start
    receipt['elapsed_scope'] = 'through_terminal_tensor_copy_excluding_final_metadata_packaging'
    predictor.receipt = copy.deepcopy(receipt)
    terminal['receipt'] = copy.deepcopy(receipt)
    return FunctionFitResult(predictor, receipt, terminal)
