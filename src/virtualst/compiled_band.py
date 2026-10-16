"""Fair cached full-band fitting and a frozen complete thin-SVD row basis.

The basis retains r=min(B*H,D) rows, without a numerical-rank threshold. Local
coefficients, biases, output heads and gene contrasts remain trainable. Adam in
these coefficients is a restricted learner, not projected full-coordinate Adam.
Deployment precomposes C@V outside persistent state and keys it to the sealed
model identity. The complete fixed basis remains part of storage and fit cost.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from .allocation_field import conserved_tree_flow
from .observation import native_count_score
from .projective_field import ProjectiveFieldOptions, _active_bands, _pool_fixed_dictionary
from .projective_staged import (
    StagedProjectiveField, _check_pairs, _copy_ancestry, _image_binding,
    _supervision_binding, _tensors_sha256, _transforms_sha256)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class BandImageCache:
    case_id: str
    image_binding: dict
    gene_ids: tuple[str, ...]
    parameterization: str
    fixed_inputs_sha256: str
    root_input: torch.Tensor
    band_inputs: tuple[torch.Tensor, ...]
    band_children: tuple[torch.Tensor, ...]
    layout: object
    sha256: str


def _cache_digest(cache):
    tensors = [('root_input', cache.root_input), ('parent', cache.layout.topology.parent),
               ('leaf_nodes', cache.layout.topology.leaf_nodes), ('sizes', cache.layout.sizes)]
    for band, (inputs, children) in enumerate(zip(cache.band_inputs, cache.band_children)):
        tensors.extend(((f'band{band}.inputs', inputs), (f'band{band}.children', children)))
    metadata = _json(dict(image_binding=cache.image_binding, gene_ids=list(cache.gene_ids),
        parameterization=cache.parameterization, fixed_inputs_sha256=cache.fixed_inputs_sha256,
        node_ids=list(cache.layout.node_ids), node_band=list(cache.layout.node_band),
        band_definitions=list(cache.layout.band_definitions)))
    return sha256((metadata+_tensors_sha256(tensors)).encode()).hexdigest()


def _raw_inputs(phi, layout):
    pooled = _pool_fixed_dictionary(phi, layout)
    children, inputs = [], []
    for band in range(len(layout.band_definitions)):
        indices = torch.tensor([node for node in range(1, len(layout.topology.parent))
            if layout.node_band[int(layout.topology.parent[node])] == band], dtype=torch.long)
        parents = layout.topology.parent[indices]
        ratios = torch.stack(((layout.sizes[indices]/layout.sizes[parents]).log(),
                              (layout.sizes[indices]/len(phi)).log()), 1)
        children.append(indices)
        inputs.append(torch.cat((pooled[indices], pooled[parents], ratios), 1))
    return pooled[0], tuple(children), tuple(inputs)


class CompiledBandField(StagedProjectiveField):
    schema = 'virtualst-compiled-band-field-v1'

    def __init__(self, *args, parameterization='basis', basis_rows=0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.options.sharing != 'isolated' or parameterization not in ('full', 'basis'):
            raise ValueError('isolated full or fixed-basis band parameterization required')
        self.parameterization = parameterization
        self.input_width = self.bands[0].program[0].in_features
        expected = min(len(self.bands)*self.options.hidden_width, self.input_width)
        if (type(basis_rows) is not int or (parameterization == 'basis' and basis_rows != expected)
                or (parameterization == 'full' and basis_rows != 0)):
            raise ValueError('complete thin-SVD dimension required; no rank threshold')
        self.basis_rows = basis_rows
        self.register_buffer('row_basis', torch.zeros((basis_rows, self.input_width), dtype=torch.float64))
        if parameterization == 'basis':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.options.seed)
                for module in self.bands:
                    module.program[0] = torch.nn.Linear(basis_rows, self.options.hidden_width, dtype=torch.float64)
        self._inference_cache = None  # (sealed identity, tuple of precomposed W); never persisted.

    def configuration(self):
        return dict(super().configuration(), parameterization=self.parameterization,
                    basis_rows=self.basis_rows, input_width=self.input_width)

    def _fixed_inputs_identity(self):
        return _tensors_sha256((name, tensor) for name, tensor in self.state_dict().items()
            if name.startswith('dictionary.') or name in ('offset', 'row_basis'))

    @torch.no_grad()
    def cache_image(self, case):
        layout = self._case_layout(case)
        binding = _image_binding(case)
        if case.image.case_id not in self.image_bindings or binding != self.image_bindings[case.image.case_id]:
            raise ValueError('cache image differs from frozen declared fitting H')
        root, children, inputs = _raw_inputs(self.dictionary(case.image), layout)
        if self.parameterization == 'basis':
            inputs = tuple(value@self.row_basis.T for value in inputs)
        cache = BandImageCache(case.image.case_id, binding, self.gene_ids,
            self.parameterization, self._fixed_inputs_identity(), root.detach(),
            tuple(value.detach() for value in inputs), children, layout, '')
        return BandImageCache(**{**cache.__dict__, 'sha256': _cache_digest(cache)})

    def _validate_cache(self, cache, case):
        if (not isinstance(cache, BandImageCache) or cache.case_id != case.image.case_id
                or cache.gene_ids != self.gene_ids or cache.parameterization != self.parameterization
                or cache.fixed_inputs_sha256 != self._fixed_inputs_identity()
                or cache.image_binding != _image_binding(case)
                or cache.sha256 != _cache_digest(cache)
                or any(value.requires_grad for value in (cache.root_input, *cache.band_inputs))):
            raise ValueError('compiled H-only cache identity/producer/tree/panel/transform differs')

    def _assemble(self, root_input, children, inputs, layout, *, raw=False):
        n = len(layout.support_ids)
        total = math.log(n)+self.offset+self.total_head(root_input)
        scores = root_input.new_zeros((len(layout.topology.parent)-1, len(self.gene_ids)))
        node_programs = root_input.new_zeros((len(layout.topology.parent), self.options.programs))
        composed = None
        if raw and self.parameterization == 'basis':
            if torch.is_grad_enabled():
                composed = tuple(module.program[0].weight@self.row_basis for module in self.bands)
            else:
                if self._inference_cache is None or self._inference_cache[0] != self.model_id:
                    weights = tuple((module.program[0].weight@self.row_basis).detach() for module in self.bands)
                    self._inference_cache = (self.model_id, weights)
                composed = self._inference_cache[1]
        for band, (module, indices, value) in enumerate(zip(self.bands, children, inputs)):
            if not len(indices):
                continue
            if composed is None:
                program = module.program(value)
            else:
                hidden = F.silu(F.linear(value, composed[band], module.program[0].bias))
                program = module.program[2](hidden)
            logits = layout.sizes[indices, None].log()+program@module.gene_contrasts.T
            scores = scores.index_copy(0, indices-1, logits)
            node_programs = node_programs.index_copy(0, indices, program)
        flow = conserved_tree_flow(layout.topology.parent, layout.topology.leaf_nodes, scores,
                                   topology=layout.topology)
        node_eta = total[None, :]+flow.node_log_mass
        means = node_eta.exp()
        if not torch.isfinite(node_eta).all() or not torch.isfinite(means).all() or torch.any(means <= 0):
            raise FloatingPointError('nonfinite/nonpositive compiled native count mean')
        return total, flow, node_eta, node_programs

    def _cached_field(self, cache):
        return self._assemble(cache.root_input, cache.band_children, cache.band_inputs, cache.layout)

    def _field(self, phi, layout):
        root, children, inputs = _raw_inputs(phi, layout)
        return self._assemble(root, children, inputs, layout, raw=True)

    def _optimize_cached(self, pairs, *, steps, caches=None, optimizer=None, guard=None):
        if type(steps) is not int or steps < 1:
            raise ValueError('positive integer cached stage steps required')
        pairs = _check_pairs(self, pairs)
        caches = tuple(self.cache_image(case) for case, _ in pairs) if caches is None else tuple(caches)
        if len(caches) != len(pairs):
            raise ValueError('one ordered H-only cache per fitting case required')
        prepared = []
        for (case, observation), cache in zip(pairs, caches):
            self._validate_cache(cache, case)
            rows = observation.validate(case, layout=cache.layout)
            measure = float((observation.observed.to(torch.float64)*cache.layout.sizes[list(rows), None]).sum())
            prepared.append((case, observation, cache, rows, measure,
                             _active_bands(cache.layout, observation, rows)))
        active = tuple(sorted({band for item in prepared for band in item[5]}))
        groups = Counter(case.image.source_group for case, _ in pairs)
        optimizer = optimizer or torch.optim.AdamW(self.parameters(), lr=self.options.learning_rate,
                                                  weight_decay=self.options.weight_decay)
        if {id(parameter) for parameter in self.parameters()} != {
                id(parameter) for group in optimizer.param_groups for parameter in group['params']}:
            raise ValueError('optimizer must own exactly the compiled estimator parameters')
        history, start = [], time.perf_counter()
        fixed = self._fixed_inputs_identity()
        for step in range(steps):
            if guard is not None:
                guard()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for case, observation, cache, rows, measure, _ in prepared:
                if guard is not None:
                    guard()
                eta = self._cached_field(cache)[2][list(rows)]
                score = native_count_score(eta, observation)*int(observation.observed.sum())/measure
                losses.append(score/(len(groups)*groups[case.image.source_group]))
            objective = torch.stack(losses).sum()
            if not torch.isfinite(objective):
                raise FloatingPointError('nonfinite cached raw native fitting objective')
            objective.backward()
            for band, module in enumerate(self.bands):
                if band not in active:
                    for parameter in module.parameters():
                        parameter.grad = None
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in self.parameters()):
                raise FloatingPointError('nonfinite cached native fitting gradient')
            optimizer.step()
            self._inference_cache = None
            history.append(dict(step=step+1, objective_before_update=float(objective.detach())))
            if guard is not None:
                guard()
        if self._fixed_inputs_identity() != fixed:
            raise ValueError('fixed basis, dictionary or offset changed during cached fitting')
        return dict(steps=steps, seconds=time.perf_counter()-start, history=history,
            active_bands=list(active), inactive_bands=[i for i in range(len(self.bands)) if i not in active],
            inactive_optimizer_action='grad=None; optimizer skips momentum, decay and step counter',
            objective='raw masked prefix-free frontier Poisson mean score',
            weighting='equal sources, equal sections, fixed observed descendant-atom denominator',
            section_denominators={case.image.case_id: measure for case, _, _, _, measure, _ in prepared})

    @classmethod
    def load(cls, path, *, expected_sha256):
        path, limit = Path(path), 64*1024*1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('compiled artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len({member.filename for member in members}) != len(members) or sum(member.file_size for member in members) > limit:
                raise ValueError('compiled archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2*1024*1024:
                raise ValueError('compiled metadata limit')
            meta = json.loads(str(saved['metadata_json']))
            if meta['schema'] != cls.schema:
                raise ValueError('unknown compiled band schema')
            model = cls(meta['feature_width'], meta['gene_ids'], options=ProjectiveFieldOptions(**meta['options']),
                **{key: meta[key] for key in ('assay', 'support', 'feature_source', 'band_definitions',
                    'fit_case_ids', 'fit_groups', 'parameterization', 'basis_rows')})
            if model.input_width != meta['input_width']:
                raise ValueError('compiled input width differs')
            expected = model.state_dict()
            if set(saved.files) != {*expected, 'metadata_json', 'model_id'}:
                raise ValueError('compiled artifact members differ')
            restored = {}
            for name, tensor in expected.items():
                array = saved[name]
                if array.shape != tuple(tensor.shape) or array.dtype != tensor.numpy().dtype or not np.isfinite(array).all():
                    raise ValueError('compiled array shape/dtype/finite contract differs')
                restored[name] = torch.from_numpy(array.copy())
            model.load_state_dict(restored)
            for key in ('fit_feature_sources', 'fit_tree_ids', 'fit_case_groups', 'image_bindings', 'fine_supervision_bindings'):
                setattr(model, key, meta[key])
            for key in ('image_fit_case_ids', 'image_fit_groups', 'offset_fit_case_ids', 'offset_fit_groups'):
                setattr(model, key, tuple(meta[key]))
            model.dictionary.set_fit_ancestry(model.image_fit_groups, model.image_fit_case_ids)
            if model.dictionary.configuration() != meta['dictionary']:
                raise ValueError('compiled dictionary conventions differ')
            model._seal(meta['report'])
            model._fitted()
            if model.model_id != str(saved['model_id']):
                raise ValueError('compiled artifact content identity differs')
        return model


def initialize_compiled(base, *, parameterization='basis', diagnostic_cases=None, guard=None):
    """Copy one common fine checkpoint; fixed-basis construction uses full thin SVD."""
    start = time.perf_counter()
    if not isinstance(base, StagedProjectiveField):
        raise ValueError('saved common fine StagedProjectiveField required')
    base._fitted()
    if (base.report.get('kind') != 'common isolated fine checkpoint'
            or base.options.sharing != 'isolated' or base.options.weight_decay != 0
            or parameterization not in ('full', 'basis')):
        raise ValueError('common isolated fine checkpoint, zero decay and declared parameterization required')
    if guard is not None:
        guard()
    input_width = base.bands[0].program[0].in_features
    rows = min(len(base.bands)*base.options.hidden_width, input_width) if parameterization == 'basis' else 0
    model = CompiledBandField(base.dictionary.feature_width, base.gene_ids,
        assay=base.assay, support=base.support, feature_source=base.feature_source,
        band_definitions=base.band_definitions, options=base.options,
        fit_case_ids=base.fit_case_ids, fit_groups=base.fit_groups,
        parameterization=parameterization, basis_rows=rows)
    model.dictionary.load_state_dict(base.dictionary.state_dict())
    model.total_head.load_state_dict(base.total_head.state_dict())
    svd_seconds, reconstruction = 0., 0.
    with torch.no_grad():
        model.offset.copy_(base.offset)
        if parameterization == 'basis':
            stacked = torch.cat([module.program[0].weight for module in base.bands], 0)
            svd_start = time.perf_counter()
            _, singular_values, right = torch.linalg.svd(stacked, full_matrices=False)
            svd_seconds = time.perf_counter()-svd_start
            model.row_basis.copy_(right)  # ALL returned rows, including zero-singular directions.
            if guard is not None:
                guard()
        for old, new in zip(base.bands, model.bands):
            weight = old.program[0].weight
            new.program[0].weight.copy_(weight if parameterization == 'full' else weight@model.row_basis.T)
            new.program[0].bias.copy_(old.program[0].bias)
            new.program[2].load_state_dict(old.program[2].state_dict())
            new.gene_contrasts.copy_(old.gene_contrasts)
            reconstructed = new.program[0].weight if parameterization == 'full' else new.program[0].weight@model.row_basis
            reconstruction = max(reconstruction, float((reconstructed-weight).abs().max()))
    _copy_ancestry(base, model)
    cases = tuple(diagnostic_cases) if diagnostic_cases is not None else base._declared_image_cases
    max_mean, max_split = 0., 0.
    with torch.no_grad():
        for case in cases:
            layout = base._case_layout(case)
            phi = base.dictionary(case.image)
            old, new = base._field(phi, layout), model._field(phi, layout)
            max_mean = max(max_mean, float((old[2]-new[2]).abs().max()))
            if old[1].log_child_probability.numel():
                max_split = max(max_split, float((old[1].log_child_probability-new[1].log_child_probability).abs().max()))
    if max(reconstruction, max_mean, max_split) > 1e-12:
        raise FloatingPointError('compiled initialization exceeds declared 1e-12 absolute tolerance')
    model._inference_cache = None
    model._seal(dict(kind='initialized compiled common fine checkpoint', parameterization=parameterization,
        common_fine_checkpoint_parameter_sha256=base.report['fine_checkpoint_parameter_sha256'],
        common_fine_checkpoint_model_id=base.model_id, first_stage=base.report['training'],
        fixed_transforms_sha256=_transforms_sha256(model),
        initialization=dict(r=rows, rule='all min(B*H,D) thin-SVD rows; no rank threshold',
            max_abs_weight_reconstruction_error=reconstruction, max_abs_log_mean_error=max_mean,
            max_abs_log_split_error=max_split, tolerance=1e-12,
            checked_case_ids=[case.image.case_id for case in cases]),
        svd_seconds=svd_seconds, initialization_seconds=time.perf_counter()-start,
        singular_values_retained=rows, weight_decay=0., new_optimizer_updates=0, efficacy='unmeasured'))
    return model


def fit_compiled(base, training_pairs, *, parameterization='basis', steps=20,
                 diagnostic_cases=None, guard=None):
    """Continue the original fine supervision with a fair H cache in BOTH arms."""
    start = time.perf_counter()
    pairs = _check_pairs(base, training_pairs)
    bindings = {observation.case_id: _supervision_binding(observation) for _, observation in pairs}
    if bindings != base.fine_supervision_bindings:
        raise ValueError('compiled fine comparison must reuse exact original fine counts and masks')
    model = initialize_compiled(base, parameterization=parameterization,
        diagnostic_cases=diagnostic_cases, guard=guard)
    initialization = dict(model.report)
    cache_start = time.perf_counter()
    caches = tuple(model.cache_image(case) for case, _ in pairs)
    cache_seconds = time.perf_counter()-cache_start
    fixed = model._fixed_inputs_identity()
    band_before = [_tensors_sha256(module.state_dict().items()) for module in model.bands]
    trace = model._optimize_cached(pairs, steps=steps, caches=caches, guard=guard)
    inactive = {str(band): dict(before_sha256=band_before[band],
        after_sha256=_tensors_sha256(model.bands[band].state_dict().items())) for band in trace['inactive_bands']}
    if any(value['before_sha256'] != value['after_sha256'] for value in inactive.values()) or model._fixed_inputs_identity() != fixed:
        raise ValueError('compiled inactive band or fixed preprocessing/basis changed')
    compilation_start = time.perf_counter()
    with torch.no_grad():
        weights = (tuple((module.program[0].weight@model.row_basis).detach() for module in model.bands)
                   if parameterization == 'basis' else ())
    compilation_seconds = time.perf_counter()-compilation_start
    cache_bytes = sum(tensor.numel()*tensor.element_size() for cache in caches
                      for tensor in (cache.root_input, *cache.band_inputs, *cache.band_children))
    model._seal(dict(kind='cached compiled native-count fine learner', parameterization=parameterization,
        common_fine_checkpoint_parameter_sha256=base.report['fine_checkpoint_parameter_sha256'],
        common_fine_checkpoint_model_id=base.model_id, first_stage=base.report['training'],
        second_stage=trace, training=trace, optimizer_reset=True, weight_decay=0.,
        new_optimizer_updates=steps, ancestry_optimizer_updates=base.report['training']['steps']+steps,
        initialization=initialization['initialization'], inactive_band_parameter_preservation=inactive,
        fixed_transforms_sha256=_transforms_sha256(model), fixed_inputs_sha256=fixed,
        optimization_geometry=('ordinary full-coordinate Adam with raw H cache' if parameterization == 'full'
            else 'Adam in fixed complete thin-SVD row-basis coefficients; not projected full Adam'),
        costs=dict(initialization_seconds=initialization['initialization_seconds'],
            svd_seconds=initialization['svd_seconds'], cache_seconds=cache_seconds,
            optimization_seconds=trace['seconds'], inference_compilation_seconds=compilation_seconds,
            total_fit_seconds=time.perf_counter()-start, cached_H_bytes=cache_bytes,
            trainable_parameters=sum(parameter.numel() for parameter in model.parameters()),
            fixed_basis_elements=model.row_basis.numel(), fixed_basis_bytes=model.row_basis.numel()*8,
            precomposed_inference_bytes=sum(weight.numel()*8 for weight in weights)),
        cache=dict(case_ids=[cache.case_id for cache in caches], sha256=[cache.sha256 for cache in caches],
            inputs='H-only fixed root pool and raw x' if parameterization == 'full' else 'H-only fixed root pool and V x',
            RNA_values=False), efficacy='unmeasured'))
    model._inference_cache = (model.model_id, weights) if weights else None
    return model
