"""Common fine checkpoint and honest H/RNA ancestry for projective stages.

The fixed dictionary sees all declared fitting images. The offset and common
fine checkpoint use only fine-supervised RNA. Every branch starts a fresh AdamW
optimizer with zero weight decay. Shared branches algebraically embed the same
isolated checkpoint before further learning; float64 checks record rounding.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from .feature_identity import feature_identity
from .projective_field import (
    ProjectiveField, ProjectiveFieldOptions, ProjectiveImageCase,
    _mean_offset, _validate_pairs)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _tensors_sha256(items):
    digest = sha256()
    for name, tensor in sorted(items):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(_json(dict(shape=list(array.shape), dtype=str(array.dtype))).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def parameter_sha256(model):
    return _tensors_sha256(model.named_parameters())


def _transforms_sha256(model):
    return _tensors_sha256((name, tensor) for name, tensor in model.state_dict().items()
                           if name.startswith('dictionary.') or name == 'offset')


def _image_binding(case):
    layout = case.validate()
    image = case.image
    if image.features.device.type != 'cpu' or image.features.dtype != torch.float64:
        raise ValueError('staged fitting requires CPU float64 H-only features')
    return dict(case_id=image.case_id, source_group=image.source_group, tree_id=layout.tree_id,
        support_ids=list(image.support_ids), assay=image.assay, support=image.support,
        producer=feature_identity(image), feature_source=image.feature_source,
        feature_width=image.features.shape[1], band_definitions=list(layout.band_definitions),
        features_sha256=_tensors_sha256((('features', image.features),)),
        edges_sha256=_tensors_sha256((('edges', image.edges),)))


def _supervision_binding(observation):
    safe = torch.zeros_like(observation.counts)
    safe[observation.observed] = observation.counts[observation.observed]
    return dict(case_id=observation.case_id, tree_id=observation.tree_id,
        source_group=observation.source_group, node_ids=list(observation.node_ids),
        gene_ids=list(observation.gene_ids), source=observation.source,
        observed_sha256=_tensors_sha256((('observed', observation.observed),)),
        selected_counts_sha256=_tensors_sha256((('safe_observed_counts', safe),)))


def _check_pairs(model, pairs):
    pairs = _validate_pairs(pairs)
    if pairs[0][1].gene_ids != model.gene_ids:
        raise ValueError('stage panel/order differs from common fine checkpoint')
    for case, _ in pairs:
        case_id = case.image.case_id
        if case_id not in model.image_bindings or _image_binding(case) != model.image_bindings[case_id]:
            raise ValueError('stage image differs from frozen declared H-only fitting catalogue')
    return pairs


class StagedProjectiveField(ProjectiveField):
    schema = 'virtualst-staged-projective-frontier-count-field-v1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_fit_case_ids, self.image_fit_groups = (), ()
        self.offset_fit_case_ids, self.offset_fit_groups = (), ()
        self.image_bindings, self.fine_supervision_bindings = {}, {}
        self._declared_image_cases = ()  # Runtime H-only references; never saved.

    def configuration(self):
        return dict(super().configuration(), image_fit_case_ids=list(self.image_fit_case_ids),
            image_fit_groups=list(self.image_fit_groups), offset_fit_case_ids=list(self.offset_fit_case_ids),
            offset_fit_groups=list(self.offset_fit_groups), image_bindings=self.image_bindings,
            fine_supervision_bindings=self.fine_supervision_bindings)

    def _fitted(self):
        if (not self.model_id or not self.fit_case_ids or not self.fit_groups
                or not self.image_fit_case_ids or not self.offset_fit_case_ids
                or self.dictionary.fit_case_ids != self.image_fit_case_ids
                or self.dictionary.fit_groups != self.image_fit_groups
                or not set(self.fit_case_ids) <= set(self.image_fit_case_ids)
                or not set(self.offset_fit_case_ids) <= set(self.fit_case_ids)
                or set(self.image_bindings) != set(self.image_fit_case_ids)
                or set(self.fine_supervision_bindings) != set(self.offset_fit_case_ids)
                or tuple(sorted({self.fit_case_groups[case] for case in self.fit_case_ids})) != self.fit_groups
                or self._identity() != self.model_id):
            raise ValueError('staged H/RNA/offset fitting identity or ancestry differs')

    @classmethod
    def load(cls, path, *, expected_sha256):
        path, limit = Path(path), 64*1024*1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('staged projective artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if (len({member.filename for member in members}) != len(members)
                    or sum(member.file_size for member in members) > limit):
                raise ValueError('staged projective archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2*1024*1024:
                raise ValueError('staged projective metadata limit')
            meta = json.loads(str(saved['metadata_json']))
            if meta['schema'] != cls.schema:
                raise ValueError('unknown staged projective schema')
            model = cls(meta['feature_width'], meta['gene_ids'],
                options=ProjectiveFieldOptions(**meta['options']),
                **{key: meta[key] for key in ('assay', 'support', 'feature_source', 'band_definitions', 'fit_case_ids', 'fit_groups')})
            expected = model.state_dict()
            if set(saved.files) != {*expected, 'metadata_json', 'model_id'}:
                raise ValueError('staged projective artifact members differ')
            restored = {}
            for name, tensor in expected.items():
                array = saved[name]
                if array.shape != tuple(tensor.shape) or array.dtype != tensor.numpy().dtype:
                    raise ValueError('staged projective array shape/dtype differs')
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite staged projective artifact')
                restored[name] = torch.from_numpy(array.copy())
            model.load_state_dict(restored)
            for key in ('fit_feature_sources', 'fit_tree_ids', 'fit_case_groups', 'image_bindings', 'fine_supervision_bindings'):
                setattr(model, key, meta[key])
            for key in ('image_fit_case_ids', 'image_fit_groups', 'offset_fit_case_ids', 'offset_fit_groups'):
                setattr(model, key, tuple(meta[key]))
            model.dictionary.set_fit_ancestry(model.image_fit_groups, model.image_fit_case_ids)
            if model.dictionary.configuration() != meta['dictionary']:
                raise ValueError('staged dictionary conventions differ')
            model._seal(meta['report'])
            model._fitted()
            if model.model_id != str(saved['model_id']):
                raise ValueError('staged projective content identity differs')
        return model


def initialize_fine(fine_pairs, *, image_cases, options=None, fine_steps=20, guard=None):
    """Fit one isolated fine checkpoint; all other declared fitting inputs are H.

No coarse observation argument exists on this path. Offset fitting and raw fine
loss inspect only ``fine_pairs``. Image-only transforms use all ``image_cases``.
"""
    options = options or ProjectiveFieldOptions(weight_decay=0.)
    options.validate()
    if options.sharing != 'isolated' or options.weight_decay != 0:
        raise ValueError('common isolated checkpoint and prospective zero weight decay required')
    if type(fine_steps) is not int or fine_steps < 1:
        raise ValueError('positive integer common fine steps required')
    fine_pairs = _validate_pairs(fine_pairs)
    images = tuple(image_cases)
    if not images or any(not isinstance(case, ProjectiveImageCase) for case in images):
        raise ValueError('explicit nonempty declared fitting H-only catalogue required')
    bindings = {_image_binding(case)['case_id']: _image_binding(case) for case in images}
    if len(bindings) != len(images):
        raise ValueError('duplicate declared H-only fitting case')
    first, obs = fine_pairs[0]
    reference = _image_binding(first)
    contract = ('assay', 'support', 'producer', 'feature_width', 'band_definitions')
    if any(any(binding[key] != reference[key] for key in contract) for binding in bindings.values()):
        raise ValueError('declared fitting H-only image contracts differ')
    model = StagedProjectiveField(first.image.features.shape[1], obs.gene_ids,
        assay=first.image.assay, support=first.image.support, feature_source=feature_identity(first.image),
        band_definitions=first.tree.band_definitions, options=options,
        fit_case_ids=tuple(case.image.case_id for case, _ in fine_pairs),
        fit_groups=tuple(sorted({case.image.source_group for case, _ in fine_pairs})))
    model.image_fit_case_ids = tuple(case.image.case_id for case in images)
    model.image_fit_groups = tuple(sorted({case.image.source_group for case in images}))
    model.offset_fit_case_ids, model.offset_fit_groups = model.fit_case_ids, model.fit_groups
    model.image_bindings = bindings
    model.fine_supervision_bindings = {observation.case_id: _supervision_binding(observation)
                                       for _, observation in fine_pairs}
    model.fit_feature_sources = {case.image.case_id: case.image.feature_source for case in images}
    model.fit_tree_ids = {case.image.case_id: case.tree.identity() for case in images}
    model.fit_case_groups = {case.image.case_id: case.image.source_group for case in images}
    model._declared_image_cases = images
    fine_pairs = _check_pairs(model, fine_pairs)
    model.dictionary.fit(tuple(case.image for case in images))
    with torch.no_grad():
        model.offset.copy_(_mean_offset(fine_pairs, options.mean_floor))
    transforms = _transforms_sha256(model)
    trace = model._optimize(fine_pairs, steps=fine_steps, guard=guard)
    if _transforms_sha256(model) != transforms:
        raise ValueError('fixed dictionary or fine-only offset changed during fitting')
    model._seal(dict(kind='common isolated fine checkpoint', training=trace, first_stage=trace,
        fine_checkpoint_parameter_sha256=parameter_sha256(model),
        fine_checkpoint_state_sha256=_tensors_sha256(model.state_dict().items()),
        fixed_transforms_sha256=transforms, preprocessing_inputs='all declared fitting H-only images',
        offset_inputs='only declared fine-supervised RNA',
        ancestry_optimizer_updates=fine_steps, new_optimizer_updates=fine_steps,
        weight_decay=0., efficacy='unmeasured'))
    return model


def _copy_ancestry(source, target):
    for key in ('fit_feature_sources', 'fit_tree_ids', 'fit_case_groups', 'image_bindings',
                'fine_supervision_bindings', 'image_fit_case_ids', 'image_fit_groups',
                'offset_fit_case_ids', 'offset_fit_groups'):
        setattr(target, key, deepcopy(getattr(source, key)))
    target.dictionary.set_fit_ancestry(target.image_fit_groups, target.image_fit_case_ids)
    target._declared_image_cases = source._declared_image_cases


def _embedded_shared(base, check_cases):
    target = StagedProjectiveField(base.dictionary.feature_width, base.gene_ids,
        assay=base.assay, support=base.support, feature_source=base.feature_source,
        band_definitions=base.band_definitions, options=replace(base.options, sharing='shared'),
        fit_case_ids=base.fit_case_ids, fit_groups=base.fit_groups)
    target.dictionary.load_state_dict(base.dictionary.state_dict())
    target.total_head.load_state_dict(base.total_head.state_dict())
    with torch.no_grad():
        target.offset.copy_(base.offset)
        width = base.options.hidden_width
        for band, (old, new) in enumerate(zip(base.bands, target.bands)):
            rows = slice(band*width, (band+1)*width)
            target.shared_hidden[0].weight[rows].copy_(old.program[0].weight)
            target.shared_hidden[0].bias[rows].copy_(old.program[0].bias)
            new.program.weight.zero_()
            new.program.weight[:, rows].copy_(old.program[2].weight)
            new.gene_contrasts.copy_(old.gene_contrasts)
    _copy_ancestry(base, target)
    max_mean, max_split = 0., 0.
    with torch.no_grad():
        for case in check_cases:
            layout = base._case_layout(case)
            phi = base.dictionary(case.image)
            old, new = base._field(phi, layout), target._field(phi, layout)
            max_mean = max(max_mean, float((old[2]-new[2]).abs().max()))
            if old[1].log_child_probability.numel():
                max_split = max(max_split, float((old[1].log_child_probability-new[1].log_child_probability).abs().max()))
    receipt = dict(kind='algebraic isolated-to-shared block embedding',
        checked_case_ids=[case.image.case_id for case in check_cases],
        max_abs_log_mean_error=max_mean, max_abs_log_split_error=max_split, tolerance=1e-12)
    if max(max_mean, max_split) > receipt['tolerance']:
        raise FloatingPointError('shared embedding exceeded declared float64 equivalence tolerance')
    return target, receipt


def embed_shared(base, *, diagnostic_cases=None):
    """Return an untrained same-function shared model for H-only diagnostics.

Diagnostic images may include deployment images; they never refit the dictionary
or offset and are never added to fitting ancestry. No optimizer is constructed.
"""
    if not isinstance(base, StagedProjectiveField):
        raise ValueError('common StagedProjectiveField checkpoint required')
    base._fitted()
    if base.report.get('kind') != 'common isolated fine checkpoint' or base.options.sharing != 'isolated':
        raise ValueError('common isolated fine checkpoint required for shared embedding')
    cases = tuple(diagnostic_cases) if diagnostic_cases is not None else base._declared_image_cases
    if not cases:
        raise ValueError('explicit H-only diagnostic cases required after checkpoint reload')
    target, receipt = _embedded_shared(base, cases)
    target._seal(dict(base.report, kind='untrained same-function shared embedding', embedding=receipt,
        new_optimizer_updates=0, common_fine_checkpoint_parameter_sha256=base.report['fine_checkpoint_parameter_sha256']))
    return target


def fork_stage(base, training_pairs, *, sharing='isolated', steps=20,
               stage='coarse', guard=None):
    """Clone a common checkpoint, then perform one fresh-AdamW native stage.

``fine_only`` accepts exactly the original fine supervision, including its mask.
``coarse`` receives only its explicitly supplied RNA; all images were declared
before the common checkpoint. The input base remains unchanged.
"""
    if not isinstance(base, StagedProjectiveField):
        raise ValueError('StagedProjectiveField common checkpoint required')
    base._fitted()
    if (base.report.get('kind') != 'common isolated fine checkpoint'
            or base.options.sharing != 'isolated' or base.options.weight_decay != 0
            or sharing not in ('isolated', 'shared') or stage not in ('coarse', 'fine_only')
            or type(steps) is not int or steps < 1):
        raise ValueError('declared common-checkpoint stage/sharing/zero-decay contract required')
    training_pairs = _check_pairs(base, training_pairs)
    if stage == 'fine_only':
        bindings = {observation.case_id: _supervision_binding(observation) for _, observation in training_pairs}
        if bindings != base.fine_supervision_bindings:
            raise ValueError('fine-only branch must reuse exactly its original fine supervision')
    elif any(case.image.case_id in base.offset_fit_case_ids for case, _ in training_pairs):
        raise ValueError('coarse-addition stage must use cases outside fine-offset fitting cases')
    before_base = base._identity()
    check_cases = base._declared_image_cases or tuple(case for case, _ in training_pairs)
    if sharing == 'shared':
        model, embedding = _embedded_shared(base, check_cases)
    else:
        model = deepcopy(base)
        embedding = dict(kind='exact deepcopy', checked_case_ids=[case.image.case_id for case in check_cases],
            max_abs_log_mean_error=0., max_abs_log_split_error=0., tolerance=0.)
    model.fit_case_ids = tuple(dict.fromkeys((*base.fit_case_ids, *(case.image.case_id for case, _ in training_pairs))))
    model.fit_groups = tuple(sorted({model.fit_case_groups[case] for case in model.fit_case_ids}))
    transforms = _transforms_sha256(model)
    band_before = [_tensors_sha256(module.state_dict().items()) for module in model.bands]
    trace = model._optimize(training_pairs, steps=steps, guard=guard)  # New optimizer for EVERY branch.
    protection = {}
    for band in trace['inactive_bands']:
        after = _tensors_sha256(model.bands[band].state_dict().items())
        protection[str(band)] = dict(before_sha256=band_before[band], after_sha256=after,
                                     exact_equal=after == band_before[band])
        if after != band_before[band]:
            raise ValueError('inactive band module changed during staged optimization')
    if _transforms_sha256(model) != transforms or transforms != base.report['fixed_transforms_sha256']:
        raise ValueError('frozen dictionary or fine-only offset changed in branch')
    if base._identity() != before_base:
        raise ValueError('common fine checkpoint changed while creating a branch')
    model._seal(dict(kind='staged projective native-count mean', stage=stage, sharing=sharing,
        training=trace, first_stage=base.report['training'], second_stage=trace,
        optimizer_reset=True, weight_decay=0., embedding=embedding,
        common_fine_checkpoint_parameter_sha256=base.report['fine_checkpoint_parameter_sha256'],
        common_fine_checkpoint_model_id=base.model_id,
        ancestry_optimizer_updates=base.report['training']['steps']+steps,
        new_optimizer_updates=steps, fixed_transforms_sha256=transforms,
        inactive_band_parameter_preservation=protection,
        fine_conditional_protection=sharing == 'isolated',
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        preprocessing_inputs='all declared fitting H-only images; never refitted by stage',
        offset_inputs='original fine-supervised RNA only; never refitted by stage',
        native_target='captured-count means on canonical unions of retained finest atoms',
        fine_identification='coarse labels do not identify unsupported fine allocation', efficacy='unmeasured'))
    return model
