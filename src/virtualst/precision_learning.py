"""Cross-source, H-only covariance teaching for an untransformed count mean.

The fixed nuisance geometry is shared by full and marginal-diagonal quadratic
students. Only the current residual enters its linear precision application;
the deployable learner contains no nuisance teacher or RNA-conditioned state.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType
import time

import torch

from .feature_identity import feature_identity
from .molecular_field import MolecularField, MolecularFieldOptions, _validate_pairs
from .tree_precision import TreePrecision, compile_precision


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _content_digest(value):
    """Hash tensor values and static topology without serializing count targets."""
    digest = sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(b'tensor\0')
            if item.requires_grad:
                raise ValueError('geometry nuisance tensors must be detached')
            array = item.detach().cpu().contiguous().numpy()
            digest.update(_json(dict(shape=list(array.shape), dtype=str(array.dtype))).encode())
            digest.update(array.tobytes())
        elif is_dataclass(item):
            digest.update(b'dataclass\0')
            for field in fields(item):
                digest.update(field.name.encode()); visit(getattr(item, field.name))
        elif isinstance(item, Mapping):
            digest.update(('mapping:'+str(len(item))+'\0').encode())
            for key in sorted(item):
                digest.update((_json(str(key))+'\0').encode()); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(('sequence:'+str(len(item))+'\0').encode())
            for child in item: visit(child)
        else:
            digest.update(('scalar:'+_json(item)+'\0').encode())
    visit(value)
    return digest.hexdigest()


def _binding(image, observation):
    """Bind only lawful H, identities and mask; no count values are hashed."""
    image.validate()
    shape = (len(image.support_ids), len(observation.gene_ids))
    if (observation.support_ids != image.support_ids or observation.assay != image.assay
            or observation.support != image.support or observation.observed.shape != shape
            or observation.observed.dtype != torch.bool or observation.observed.device.type != 'cpu'
            or not observation.gene_ids or len(set(observation.gene_ids)) != len(observation.gene_ids)
            or observation.counts.shape != shape or observation.counts.dtype != torch.float64
            or image.features.dtype != torch.float64 or image.features.device.type != 'cpu'
            or not bool(observation.observed.any())):
        raise ValueError('geometry native panel/support/mask/CPU float64 binding differs')
    return dict(case_id=image.case_id, source_group=image.source_group,
        support_ids=list(image.support_ids), gene_ids=list(observation.gene_ids),
        assay=image.assay, support=image.support, feature_producer=feature_identity(image),
        feature_source=image.feature_source, features_sha256=_content_digest(image.features),
        edges_sha256=_content_digest(image.edges), mask_sha256=_content_digest(observation.observed))


@dataclass(frozen=True)
class CrossFitGeometry(Mapping):
    """Read-only mapping of case IDs to fixed operators and frozen ancestry."""
    operators: Mapping
    bindings: Mapping
    teacher_folds: tuple
    options: Mapping
    diagonal_floor: float
    innovation_ridge: float
    sha256: str

    def __getitem__(self, case_id):
        return self.operators[case_id]

    def __iter__(self):
        return iter(self.operators)

    def __len__(self):
        return len(self.operators)

    def _identity(self):
        return _content_digest(dict(operators=self.operators, bindings=self.bindings,
            teacher_folds=self.teacher_folds, options=self.options,
            diagonal_floor=self.diagonal_floor, innovation_ridge=self.innovation_ridge))

    def validate(self, training_cases, options):
        pairs = tuple(training_cases)
        if self._identity() != self.sha256:
            raise ValueError('fixed covariance geometry changed after compilation')
        if self.options != options.__dict__:
            raise ValueError('cross-fit teacher options differ')
        if set(self) != {image.case_id for image, _ in pairs} or len(pairs) != len(self):
            raise ValueError('geometry fitting case set differs')
        for image, observation in pairs:
            binding = self.bindings[image.case_id]
            if _binding(image, observation) != binding['case']:
                raise ValueError('geometry image/panel/mask/native ordering differs')
            if (image.source_group in binding['teacher_fit_groups']
                    or image.case_id in binding['teacher_fit_cases']
                    or not torch.equal(self[image.case_id].mask, observation.observed)):
                raise ValueError('geometry teacher source exclusion or mask differs')
        return self

    @property
    def cost(self):
        return dict(teacher_fits=len(self.teacher_folds),
            teacher_updates=sum(fold['training']['steps'] for fold in self.teacher_folds),
            teacher_parameter_updates=sum(fold['parameter_count']*fold['training']['steps']
                for fold in self.teacher_folds),
            teacher_fit_seconds=sum(fold['training']['seconds'] for fold in self.teacher_folds),
            geometry_compile_seconds=sum(fold['geometry_compile_seconds'] for fold in self.teacher_folds),
            teacher_gradients_retained=False, reusable_between_full_and_diagonal=True)


def prepare_crossfit_geometry(training_cases, *, options: MolecularFieldOptions,
                             diagonal_floor=1e-8, innovation_ridge=0., guard=None):
    """Fit each excluded-source teacher once and compile its H-only prior.

    Current-case RNA values never enter its geometry. Other-source integer RNA
    trains the nuisance teacher. The observed mask selects a principal working
    covariance restriction; it never supplies missing-zero targets.
    """
    options.validate()
    for name, value, positive in (('diagonal_floor', diagonal_floor, True),
                                  ('innovation_ridge', innovation_ridge, False)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or (positive and value == 0)):
            raise ValueError('finite declared covariance regularization required: '+name)
    pairs = tuple(training_cases)
    if not pairs or len({image.case_id for image, _ in pairs}) != len(pairs):
        raise ValueError('unique declared geometry fitting cases required')
    case_bindings = {image.case_id:_binding(image, observation) for image, observation in pairs}
    reference = next(iter(case_bindings.values()))
    for binding in case_bindings.values():
        if any(binding[key] != reference[key] for key in ('gene_ids', 'assay', 'support', 'feature_producer')):
            raise ValueError('one geometry panel/assay/support/image producer required')
    sources = tuple(sorted({image.source_group for image, _ in pairs}))
    if len(sources) < 2:
        raise ValueError('cross-source covariance teaching needs at least two sources')
    operators, bindings, folds = {}, {}, []
    for source in sources:
        if guard is not None: guard()
        fitting = _validate_pairs(tuple(pair for pair in pairs if pair[0].source_group != source))
        held = tuple(pair for pair in pairs if pair[0].source_group == source)
        teacher = MolecularField._initialized(fitting, options)
        trace = teacher._optimize(fitting, steps=options.teacher_steps, joint_only=True, guard=guard)
        teacher._seal(dict(kind='out-of-source fixed covariance teacher', training=trace))
        teacher.requires_grad_(False)
        for parameter in teacher.parameters(): parameter.grad = None
        snapshot = _content_digest(teacher.state_dict())
        compile_start = time.perf_counter()
        with torch.no_grad():
            for image, observation in held:
                if guard is not None: guard()
                if image.case_id in teacher.fit_case_ids or image.source_group in teacher.fit_groups:
                    raise ValueError('covariance teacher contains its target source/case')
                prior = teacher.infer(image).circuit
                operators[image.case_id] = compile_precision(prior, observation.observed,
                    diagonal_floor=diagonal_floor, innovation_ridge=innovation_ridge)
                bindings[image.case_id] = dict(case=case_bindings[image.case_id],
                    teacher_fit_groups=list(teacher.fit_groups), teacher_fit_cases=list(teacher.fit_case_ids),
                    teacher_model_id=teacher.model_id, teacher_parameter_sha256=snapshot,
                    precision_metadata=operators[image.case_id].metadata)
        if _content_digest(teacher.state_dict()) != snapshot or any(
                parameter.requires_grad or parameter.grad is not None for parameter in teacher.parameters()):
            raise ValueError('teacher parameters changed or retained gradients during geometry compilation')
        folds.append(dict(excluded_source=source, teacher_fit_groups=list(teacher.fit_groups),
            teacher_fit_cases=list(teacher.fit_case_ids), teacher_model_id=teacher.model_id,
            teacher_parameter_sha256=snapshot, parameter_count=sum(p.numel() for p in teacher.parameters()),
            training=trace, geometry_compile_seconds=time.perf_counter()-compile_start,
            teacher_frozen=True, teacher_gradients_retained=False))
        del teacher
        if guard is not None: guard()
    values = dict(operators=MappingProxyType(operators), bindings=MappingProxyType(bindings),
        teacher_folds=tuple(folds), options=MappingProxyType(dict(options.__dict__)),
        diagonal_floor=float(diagonal_floor), innovation_ridge=float(innovation_ridge))
    geometry = CrossFitGeometry(**values, sha256='')
    geometry = CrossFitGeometry(**values, sha256=geometry._identity())
    return geometry.validate(pairs, options)


class PrecisionField(MolecularField):
    """Same image mean parameterization, optimized without a joint count term."""
    schema = 'virtualst-crossfit-precision-mean-field-v1'

    @classmethod
    def fit(cls, training_cases, *, options, geometry=None, risk='full', guard=None):
        options.validate()
        if risk not in ('full', 'diagonal', 'native'):
            raise ValueError('full/diagonal/native mean risk required')
        pairs = _validate_pairs(training_cases)
        created_geometry = False
        if risk == 'native':
            if geometry is not None:
                raise ValueError('native mean risk does not consume teacher geometry')
        elif geometry is None:
            geometry = prepare_crossfit_geometry(pairs, options=options, guard=guard)
            created_geometry = True
        if geometry is not None:
            if not isinstance(geometry, CrossFitGeometry):
                raise ValueError('source-bound CrossFitGeometry required')
            geometry.validate(pairs, options)
        if guard is not None: guard()
        student = cls._initialized(pairs, options)
        prepared = student._prepare(pairs)
        groups = Counter(image.source_group for image, _ in pairs)
        optimizer = torch.optim.AdamW(student.parameters(), lr=options.learning_rate,
            weight_decay=options.weight_decay)
        history = []
        start = time.perf_counter()
        for step in range(options.student_steps):
            if guard is not None: guard()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for image, observation, phi, tree in prepared:
                if guard is not None: guard()
                log_mean, mean = student._mean(student._circuit(phi, tree))
                mask = observation.observed
                # Select first: NaN placeholders cannot enter residual arithmetic.
                y, mu = observation.counts[mask], mean[mask]
                if risk == 'native':
                    score = (mu-y*log_mean[mask]).mean()
                else:
                    operator = geometry[image.case_id]
                    residual = torch.zeros_like(mean).masked_scatter(mask, mu-y)
                    score = (operator.quadratic(residual) if risk == 'full' else
                        .5*((mu-y).square()/operator.diagonal[mask]).mean())
                losses.append(score/(len(groups)*groups[image.source_group]))
            objective = torch.stack(losses).sum()
            if not bool(torch.isfinite(objective)):
                raise FloatingPointError('nonfinite fixed mean risk; no retry or clipping')
            objective.backward()
            if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                   for parameter in student.parameters()):
                raise FloatingPointError('nonfinite fixed mean-risk gradient')
            gradient_norm = sum(float(parameter.grad.detach().square().sum())
                for parameter in student.parameters() if parameter.grad is not None)**.5
            optimizer.step()
            history.append(dict(step=step+1, objective_before_update=float(objective.detach()),
                gradient_norm=gradient_norm))
            if guard is not None: guard()
        if geometry is not None: geometry.validate(pairs, options)
        nuisance = geometry.cost if geometry is not None else dict(teacher_fits=0,
            teacher_updates=0, teacher_parameter_updates=0, teacher_fit_seconds=0.,
            geometry_compile_seconds=0., teacher_gradients_retained=False)
        parameters = sum(parameter.numel() for parameter in student.parameters())
        student._seal(dict(kind='H-only mean learner with fixed out-of-source covariance',
            risk=risk, mean_only=True, joint_student_term=False, raw_count_targets=True,
            generated_soft_labels=False, native_target='assay captured-count mean on declared supports',
            geometry_sha256=geometry.sha256 if geometry is not None else None,
            geometry_binding=dict(geometry.bindings) if geometry is not None else {},
            covariance_parameters=dict(diagonal_floor=geometry.diagonal_floor,
                innovation_ridge=geometry.innovation_ridge) if geometry is not None else None,
            diagonal_control='full working covariance marginal diagonal; not shot-noise diagonal',
            teacher_folds=list(geometry.teacher_folds) if geometry is not None else [],
            training=dict(steps=options.student_steps, seconds=time.perf_counter()-start,
                history=history, objective=risk+' raw-count mean risk; source/section equal'),
            cost=dict(student_parameters=parameters, student_updates=options.student_steps,
                student_parameter_updates=parameters*options.student_steps,
                new_teacher_fits=nuisance['teacher_fits'] if created_geometry else 0,
                new_teacher_updates=nuisance['teacher_updates'] if created_geometry else 0,
                geometry_reused=geometry is not None and not created_geometry, nuisance=nuisance),
            joint_distribution_calibration='unclaimed; inherited latent computation supplies only the mean',
            efficacy='unmeasured', source_independence='declared source groups; unknown aliases unresolved'))
        return student
