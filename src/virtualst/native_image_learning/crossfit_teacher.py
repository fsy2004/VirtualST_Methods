"""Fitting-only positive H-feature/cross-gene teacher, authored UNEXECUTED.

This is the compressed-H baseline producer, NOT the proposed student-H residual
bridge. It does not establish conditioning on the full student's image sigma-
field, noise-unbiasedness, biological denoising, or scientific benefit. No image
encoder, real input or teacher is executed on import.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .training_targets import (FrozenTrainingTargets, RawTrainingTargets, _tensor_sha, _json,
    target_execution_source_pins)


def _teacher_source_pins():
    pins=target_execution_source_pins()
    raw=Path(__file__).read_bytes()
    pins['native_image_learning/crossfit_teacher.py']=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return pins


_IMPORTED_SOURCE_PINS=_teacher_source_pins()


def teacher_execution_source_pins():
    if _IMPORTED_SOURCE_PINS!=_teacher_source_pins():
        raise ValueError('loaded cross-fitted teacher differs from current source')
    return copy.deepcopy(_IMPORTED_SOURCE_PINS)


@dataclass(frozen=True)
class ImageOnlyTeacherFeatures:
    scene_id: str
    group_id: str
    native_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    values: Tensor
    source_identity: str
    supervision_ancestry: str = 'image_only'
    source_metadata: dict | None = None

    def __post_init__(self):
        if self.supervision_ancestry != 'image_only' or not isinstance(self.source_identity, str) or not self.source_identity:
            raise ValueError('explicit image-only feature ancestry/source required')
        if not all(isinstance(x, str) and x for x in (self.scene_id, self.group_id)):
            raise ValueError('explicit feature scene/group IDs required')
        for ids in (self.native_ids, self.gene_ids):
            if not isinstance(ids, tuple) or not ids or len(set(ids)) != len(ids) or not all(isinstance(x, str) and x for x in ids):
                raise ValueError('unique ordered native/gene IDs required')
        if not isinstance(self.values, Tensor) or self.values.requires_grad or self.values.ndim != 2 or self.values.shape[0] != len(self.native_ids) or self.values.shape[1] < 1:
            raise ValueError('fixed image-only N by F feature tensor required')
        with torch.inference_mode(False):
            value = self.values.detach().to(device='cpu', dtype=torch.float64).clone()
        if not bool(torch.isfinite(value).all()):
            raise ValueError('finite image-only features required')
        object.__setattr__(self, 'values', value)
        object.__setattr__(self, '_sha256', _tensor_sha(value))
        object.__setattr__(self,'source_metadata',None if self.source_metadata is None else _json(self.source_metadata))

    def validate(self, scene):
        if (self.scene_id, self.group_id, self.native_ids, self.gene_ids) != (scene.evidence.identity.scene_id, scene.group_id, scene.native_ids, scene.gene_ids):
            raise ValueError('teacher feature scene/group/gene/row identity mismatch')
        if _tensor_sha(self.values) != self._sha256:
            raise ValueError('frozen teacher image features changed')

    def provenance(self):
        return dict(scene_id=self.scene_id, group_id=self.group_id,
                    native_ids_sha256=hashlib.sha256(json.dumps(self.native_ids).encode()).hexdigest(),
                    gene_ids_sha256=hashlib.sha256(json.dumps(self.gene_ids).encode()).hexdigest(), values_sha256=self._sha256,
                    shape=list(self.values.shape), source_identity=self.source_identity,
                    supervision_ancestry=self.supervision_ancestry,
                    source_metadata=copy.deepcopy(self.source_metadata),
                    full_student_H_sufficiency='unproven; compressed image representation')


def features_from_fresh_student(operation,scenes,scaler):
    """Frozen H0 from actual clean image-only student ancestry; no RNA inputs.

    H-only preprocessing uses the entire declared outer-fitting H scope. Inner
    teacher folds exclude RNA groups; this is not an H-blind preprocessing claim.
    H0 remains a compressed finite feature map, not the full student's H sigma-field.
    """
    from .native_amplitude_operation import parameter_identity,scaler_identity
    teacher_execution_source_pins()
    groups=tuple(dict.fromkeys(s.group_id for s in scenes))
    if getattr(operation,'_prediction_only',False) or parameter_identity(operation)!=operation.initial_parameter_identity:
        raise ValueError('teacher H features require complete fresh image-only student')
    if operation.fit_groups!=groups or scaler.fit_group_ids!=groups or scaler.fit_scene_ids!=tuple(s.evidence.identity.scene_id for s in scenes):
        raise ValueError('exact outer-fitting H/scaler membership required')
    binding=operation.base_initialization['binding']
    if binding['supervision_ancestry'] not in ('image_only','fresh'):
        raise ValueError('RNA-trained teacher H feature encoder is inadmissible')
    stamp=parameter_identity(operation)
    metadata=dict(student_initialization_sha256=stamp,scaler_sha256=scaler_identity(scaler),
        fitting_groups=list(groups),execution_source_pins=copy.deepcopy(operation.execution_source_pins),
        preprocessing_scope='outer-fitting H only; inner held-group H is included, no held-group RNA',
        information='compressed frozen image context, not full student H')
    result={}
    for scene in scenes:
        evidence=scene.evidence
        evidence.validate()
        if evidence.identity.supervision_ancestry!='image_only':
            raise ValueError('image-only feature inputs required, no supervised RNA ancestry')
        with torch.enable_grad():
            context=operation.base.encoder(evidence,scaler)
            n=context.unit_features.shape[0]
            values=torch.cat((context.unit_features,context.native_features,context.native_second_moment,
                context.native_geometry_features,context.full_summary.expand(n,-1),
                context.capture_summary.expand(n,-1),context.summary_features.expand(n,-1)),-1).detach()
        result[evidence.identity.scene_id]=ImageOnlyTeacherFeatures(evidence.identity.scene_id,
            scene.group_id,scene.native_ids,scene.gene_ids,values,stamp,source_metadata=metadata)
    if stamp!=parameter_identity(operation): raise ValueError('fresh feature construction changed student state')
    return result


@dataclass(frozen=True)
class TeacherSchedule:
    steps: int = 20
    learning_rate: float = .01
    hidden: int = 16
    rank: int = 4
    seed: int = 0
    backtracking_trials: int = 8
    backtracking_factor: float = .5

    def __post_init__(self):
        for key in ('steps', 'hidden', 'rank', 'backtracking_trials'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError('positive finite teacher dimensions/work budgets required')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('explicit nonnegative teacher seed required')
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0 or not math.isfinite(self.backtracking_factor) or not 0 < self.backtracking_factor < 1:
            raise ValueError('finite teacher learning rate and backtracking factor required')


class TeacherFitError(RuntimeError):
    """Failed attempted work plus last accepted small teacher state, never Z."""
    def __init__(self, message, receipt, accepted_state=None):
        super().__init__(message)
        self.receipt = copy.deepcopy(receipt)
        self.accepted_state = copy.deepcopy(accepted_state)


class _PositiveLowRankTeacher(nn.Module):
    def __init__(self, inputs, outputs, schedule, seed):
        super().__init__()
        # CPU float64, private RNG scope; no encoder or global seed mutation.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.hidden = nn.Linear(inputs, schedule.hidden, dtype=torch.float64)
            self.rank = nn.Linear(schedule.hidden, schedule.rank, dtype=torch.float64)
            self.output = nn.Linear(schedule.rank, outputs, dtype=torch.float64)
        with torch.no_grad():
            self.output.weight.mul_(.05)
            self.output.bias.zero_()

    def forward(self, x):
        return F.softplus(self.output(torch.tanh(self.rank(torch.tanh(self.hidden(x))))))


def _state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(_tensor_sha(value).encode())
    return digest.hexdigest()


def _covariates(scene, features, complement):
    # Slice BEFORE all RNA transformations. No target block count, mask, total
    # library, cross-gene scale or count summary is ever part of the input.
    y = scene.counts[:, complement].detach().to(device='cpu', dtype=torch.float64)
    mask = scene.observed[:, complement].detach().cpu()
    x = torch.cat((features.values, torch.where(mask, torch.log1p(y), torch.zeros_like(y)),
                   mask.to(dtype=torch.float64)), dim=1)
    if not bool(torch.isfinite(x).all()):
        raise ValueError('nonfinite teacher covariates')
    return x


def _fit_teacher(rows, schedule, seed, receipt):
    """Full masked original-unit risk, equal group means, finite transactional GD."""
    model = _PositiveLowRankTeacher(rows[0][1].shape[1], rows[0][2].shape[1], schedule, seed)
    sizes = {}
    gene_observations = torch.zeros(rows[0][2].shape[1], dtype=torch.int64)
    for group, x, y, mask in rows:
        sizes[group] = sizes.get(group, 0) + int(mask.sum())
        gene_observations += mask.sum(0)
    receipt['work'] = dict(objective_calls=0, backward_calls=0, scene_forwards=0,
                           parameter_trials=0, accepted_steps=0, rejected_trials=0,
                           prediction_scene_forwards=0, prediction_values=0,
                           model_initializations=1, parameter_values=sum(p.numel() for p in model.parameters()),
                           covariate_values_processed=0, target_values_scored=0)
    if any(n == 0 for n in sizes.values()) or bool((gene_observations == 0).any()):
        accepted = _state(model)
        receipt.update(status='FAILED', failure='teacher training group/block or gene has no observed labels',
                       accepted_state_sha256=_state_sha(accepted), trials=[])
        raise TeacherFitError(receipt['failure'], receipt, accepted)
    weights = {group: 1. / (len(sizes) * n) for group, n in sizes.items()}
    receipt['group_weights'] = weights
    work = receipt['work']

    def objective():
        work['objective_calls'] += 1
        total = torch.zeros((), dtype=torch.float64)
        for group, x, y, mask in rows:
            work['scene_forwards'] += 1
            work['covariate_values_processed'] += x.numel()
            work['target_values_scored'] += int(mask.sum())
            prediction = model(x)
            # Use indexing rather than multiplication to keep missing entries
            # outside the loss. Missing labels are not zero observations.
            total = total + weights[group] * (prediction[mask] - y[mask]).square().sum()
        return total

    accepted = _state(model)
    receipt['trials'] = []
    receipt['status'] = 'RUNNING'
    try:
        with torch.no_grad():
            current = float(objective())
        if not math.isfinite(current):
            raise FloatingPointError('nonfinite initial teacher risk')
        receipt['initial_objective'] = current
        for step in range(schedule.steps):
            model.zero_grad(set_to_none=True)
            loss = objective()
            work['backward_calls'] += 1
            loss.backward()
            gradients = [p.grad.detach().clone() for p in model.parameters()]
            if not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError('nonfinite teacher gradient')
            gradient_norm = float(torch.sqrt(sum(g.square().sum() for g in gradients)))
            if not math.isfinite(gradient_norm):
                raise FloatingPointError('nonfinite teacher gradient norm')
            rate = schedule.learning_rate
            committed = False
            for trial in range(schedule.backtracking_trials):
                work['parameter_trials'] += 1
                trial_receipt = dict(step=step, trial=trial, learning_rate=rate,
                    gradient_norm=gradient_norm, objective=None, accepted=False, status='ATTEMPTED')
                receipt['trials'].append(trial_receipt)
                with torch.no_grad():
                    for (name, p), gradient in zip(model.named_parameters(), gradients):
                        p.copy_(accepted[name] - rate * gradient)
                    parameters_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
                    proposed = float(objective()) if parameters_finite else float('inf')
                finite = math.isfinite(proposed)
                commit = finite and proposed <= current
                trial_receipt.update(objective=proposed if finite else None,
                    parameters_finite=parameters_finite, accepted=commit,
                    status='ACCEPTED' if commit else 'REJECTED')
                if commit:
                    accepted = _state(model)
                    current = proposed
                    work['accepted_steps'] += 1
                    committed = True
                    break
                work['rejected_trials'] += 1
                model.load_state_dict(accepted)
                rate *= schedule.backtracking_factor
            if not committed:
                raise RuntimeError('all finite teacher backtracking trials rejected')
        model.load_state_dict(accepted)
        model.requires_grad_(False)
        model.eval()
        receipt.update(status='ACCEPTED', final_objective=current,
                       accepted_state_sha256=_state_sha(accepted))
        return model
    except Exception as exc:
        model.load_state_dict(accepted)
        receipt.update(status='FAILED', failure_type=type(exc).__name__, failure=str(exc),
                       final_objective=current if 'current' in locals() and math.isfinite(current) else None,
                       accepted_state_sha256=_state_sha(accepted))
        raise TeacherFitError(str(exc), receipt, accepted) from exc


def generate_crossfit_targets(scenes, *, alpha, features=None, gene_blocks=None,
                              schedule=None, fit_group_ids):
    """Construct and freeze baseline Z INSIDE the actual whole fitting scope.

    Features map scene IDs to ImageOnlyTeacherFeatures; gene_blocks is an ordered
    tuple of disjoint tuples of gene IDs covering the complete fixed panel.
    Every teacher excludes every scene of its held-out GROUP. Target genes are
    output-only. At alpha0 the teacher, feature and group configuration is never
    consulted and the exact original raw learner remains available via is_raw.
    This factory performs no hyperparameter selection or outer-fold evaluation.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('prospective alpha in [0,1] required')
    scenes = tuple(scenes)
    if alpha == 0:
        return RawTrainingTargets(scenes)
    execution_pins=teacher_execution_source_pins()
    raw = RawTrainingTargets(scenes)
    groups = tuple(dict.fromkeys(scene.group_id for scene in scenes))
    if not isinstance(fit_group_ids, tuple) or len(set(fit_group_ids)) != len(fit_group_ids) or set(fit_group_ids) != set(groups) or len(groups) < 2:
        raise ValueError('at least two exact actual fitting groups required; no spot-fold substitute')
    if features is None or set(features) != {scene.evidence.identity.scene_id for scene in scenes}:
        raise ValueError('exact image-only per-scene feature mapping required')
    panel = scenes[0].gene_ids
    if any(scene.gene_ids!=panel or scene.observation_contract!=scenes[0].observation_contract for scene in scenes):
        raise ValueError('identical ordered teacher panel and observation/count units required')
    if not isinstance(gene_blocks, tuple) or not gene_blocks or not all(isinstance(b, tuple) and b for b in gene_blocks):
        raise ValueError('fixed disjoint nonempty gene-ID blocks required')
    flat = tuple(g for block in gene_blocks for g in block)
    if len(flat) != len(set(flat)) or set(flat) != set(panel):
        raise ValueError('gene blocks must partition the exact fitting panel')
    schedule = TeacherSchedule() if schedule is None else schedule
    if not isinstance(schedule, TeacherSchedule):
        raise ValueError('explicit TeacherSchedule required')
    feature_provenance = []
    widths = set()
    for scene in scenes:
        feature = features[scene.evidence.identity.scene_id]
        if not isinstance(feature, ImageOnlyTeacherFeatures):
            raise ValueError('typed image-only teacher feature binding required')
        feature.validate(scene)
        widths.add(feature.values.shape[1])
        feature_provenance.append(feature.provenance())
    if len(widths) != 1:
        raise ValueError('common teacher image-feature dimension required')
    targets = {s.evidence.identity.scene_id: torch.zeros_like(s.counts, dtype=torch.float64) for s in scenes}
    receipts = []
    factory_work = dict(covariate_build_calls=0, complementary_log1p_values=0,
                        image_feature_values_read=0, complementary_mask_values_read=0,
                        target_blend_values=0)

    def covariates(scene, complement):
        factory_work['covariate_build_calls'] += 1
        factory_work['complementary_log1p_values'] += len(scene.native_ids) * len(complement)
        factory_work['complementary_mask_values_read'] += len(scene.native_ids) * len(complement)
        factory_work['image_feature_values_read'] += features[scene.evidence.identity.scene_id].values.numel()
        return _covariates(scene, features[scene.evidence.identity.scene_id], complement)

    try:
        for fold, held_group in enumerate(groups):
            train = tuple(s for s in scenes if s.group_id != held_group)
            held = tuple(s for s in scenes if s.group_id == held_group)
            for block_index, block in enumerate(gene_blocks):
                indices = [panel.index(g) for g in block]
                complement = [i for i, g in enumerate(panel) if g not in block]
                seed = (schedule.seed + fold * len(gene_blocks) + block_index) % (2**63)
                receipt = dict(held_group_id=held_group, fit_group_ids=list(dict.fromkeys(s.group_id for s in train)),
                    fit_scene_ids=[s.evidence.identity.scene_id for s in train],
                    target_gene_ids=list(block), input_gene_ids=[panel[i] for i in complement], seed=seed,
                    normalization='none; mask-aware complementary log1p counts; no RNA library',
                    model='positive_MLP_low_rank_shared_block_readout', status='INITIALIZING')
                receipts.append(receipt)
                rows = [(s.group_id, covariates(s, complement),
                         s.counts.detach().to(device='cpu', dtype=torch.float64)[:, indices],
                         s.observed.detach().cpu()[:, indices]) for s in train]
                model = _fit_teacher(rows, schedule, seed, receipt)
                with torch.no_grad():
                    for scene in held:
                        key = scene.evidence.identity.scene_id
                        prediction = model(covariates(scene, complement))
                        receipt['work']['prediction_scene_forwards'] += 1
                        receipt['work']['prediction_values'] += prediction.numel()
                        receipt['work']['covariate_values_processed'] += len(scene.native_ids) * (features[key].values.shape[1] + 2 * len(complement))
                        if not bool(torch.isfinite(prediction).all()) or bool((prediction < 0).any()):
                            raise FloatingPointError('nonfinite or negative cross-fitted teacher targets')
                        y = scene.counts[:, indices].to(dtype=torch.float64)
                        factory_work['target_blend_values'] += y.numel()
                        z = (1. - alpha) * y + alpha * prediction.to(device=y.device)
                        z = torch.where(scene.observed[:, indices], z, torch.zeros_like(z))
                        targets[key][:, indices] = z
                del model
        # Both raw data and supplied fixed image features must survive the whole
        # factory unchanged. Neither teacher nor target tensors are saved here.
        raw.validate(scenes)
        for scene in scenes:
            features[scene.evidence.identity.scene_id].validate(scene)
    except Exception as exc:
        failure_receipt = dict(schema='native.crossfit_teacher.failure.v1', alpha=alpha,
                               status='FAILED', fits=copy.deepcopy(receipts), factory_work=factory_work,
                               failure=str(exc))
        accepted = exc.accepted_state if isinstance(exc, TeacherFitError) else None
        raise TeacherFitError(str(exc), failure_receipt, accepted) from exc
    work = {name: sum(r['work'][name] for r in receipts) for name in receipts[0]['work']}
    work.update(factory_work)
    # Detailed trial traces remain training-side metadata, available separately;
    # the saved student receives only compact summaries plus their content hash.
    summaries = [{key: copy.deepcopy(value) for key, value in r.items() if key != 'trials'} for r in receipts]
    metadata = dict(operation='compressed_H_group_excluded_positive_cross_gene_teacher_baseline',
                    target_space='nonnegative_surrogate', alpha=float(alpha),
                    fit_group_ids=list(groups), gene_blocks=[list(b) for b in gene_blocks],
                    schedule=asdict(schedule), teacher_fits=len(receipts), teacher_work=work,
                    fits=summaries, features=feature_provenance,
                    trials_sha256=hashlib.sha256(json.dumps(receipts, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                    semantics='biased surrogate risk; compressed H does not prove full-H tower consistency',
                    query='H-only student; no teacher/RNA/target dependency',
                    residual_bridge='NOT IMPLEMENTED; optional only with justified low-complexity residual, not default')
    if execution_pins!=teacher_execution_source_pins():
        raise ValueError('teacher source changed during cross-fitted target generation')
    metadata['teacher_execution_source_pins']=execution_pins
    provider = FrozenTrainingTargets(scenes, targets, metadata=metadata)
    provider._teacher_fit_receipts = _json(receipts)
    return provider
