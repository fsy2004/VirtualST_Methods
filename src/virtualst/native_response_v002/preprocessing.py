"""Native B panel/scalar scale and finite masked molecular-coordinate preparation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math

import torch

from virtualst.native_relation_v001.preprocessing import fit_preprocessing as _fit_native_preprocessing
from virtualst.native_query_v001.contracts import NativeTrainingCase
from .contracts import (ResponseConfig, ResponseTrainingCase, checked_ids, identity,
                        plain, tensor_identity)
from .observations import (ObservationState, GEOMETRY_NAMES, _architecture, _cpu64,
                           _hex, _reference, _signed_qr, fit_observation_state)

_META_KEYS = {'schema', 'gene_ids', 'B_patient_ids', 'B_case_ids', 'config',
              'reference_architecture', 'input_recipe_id', 'geometry_feature_names',
              'observation_metadata', 'native_preprocessing', 'original_inputs',
              'panel_restriction', 'axes', 'tensor_specs'}


def _align(case, gene_ids):
    """Original extra/reordered genes are legal; missing fitted genes stay NaN/False."""
    case.validate()
    n = case.slide.image.n_supports
    counts = torch.full((n, len(gene_ids)), float('nan'), dtype=torch.float64)
    observed = torch.zeros((n, len(gene_ids)), dtype=torch.bool)
    lookup = {gene: i for i, gene in enumerate(case.gene_ids)}
    shared = [(i, lookup[gene]) for i, gene in enumerate(gene_ids) if gene in lookup]
    if shared:
        destination, origin = zip(*shared)
        destination = torch.tensor(destination, dtype=torch.int64)
        origin = torch.tensor(origin, dtype=torch.int64)
        counts[:, destination] = case.counts.index_select(1, origin)
        observed[:, destination] = case.observed.index_select(1, origin)
    return counts, observed


def align_case(case, preparation):
    if type(case) is not ResponseTrainingCase or type(preparation) is not ResponsePreparation:
        raise TypeError('Separate response fitting case and exact preparation required')
    return _align(case, preparation.gene_ids)


class ResponsePreparation:
    """Only frozen transforms, axes, image selected state and ancestor receipts."""
    def __init__(self, state, metadata):
        if type(state) is not dict or type(metadata) is not dict:
            raise ValueError('Flat tensor state and plain preparation metadata required')
        metadata = plain(metadata)
        if set(metadata) != _META_KEYS or metadata['schema'] != 'virtualst.native_response.preparation.v002':
            raise ValueError('Exact preparation metadata schema required')
        genes = checked_ids(metadata['gene_ids'], 'fitted gene')
        patients = checked_ids(metadata['B_patient_ids'], 'B patient')
        cases = checked_ids(metadata['B_case_ids'], 'B case')
        if tuple(sorted(patients)) != patients or tuple(sorted(cases)) != cases:
            raise ValueError('Canonical sorted fitting patient/case identities required')
        if type(metadata['config']) is not dict:
            raise ValueError('Plain fitted response config required')
        config = ResponseConfig(**metadata['config'])
        if set(metadata['config']) != set(asdict(config)) or config.rank > len(genes):
            raise ValueError('Exact fitted config and rank<=panel size required')
        architecture = metadata['reference_architecture']
        _architecture(architecture)
        if (type(metadata['input_recipe_id']) is not str or not metadata['input_recipe_id']
                or metadata['geometry_feature_names'] != list(GEOMETRY_NAMES)):
            raise ValueError('Exact fitted input recipe and native geometry required')
        spec = architecture['selected_state_spec']
        expected = {'c_B', 'V', 'initial_means'} | {'observation.'+x for x in ('mean', 'scale', 'projection', 'centers')}
        expected |= {'reference_selected.'+name for name in spec}
        if set(state) != expected or any(type(name) is not str for name in state):
            raise ValueError('Exact flat preparation state keys required')
        self._c_B = _cpu64(state['c_B'], (), 'scalar c_B')
        self._V = _cpu64(state['V'], (len(genes), config.rank), 'fixed molecular axes')
        self._initial_means = _cpu64(state['initial_means'], (len(genes),), 'initial native means')
        if float(self._c_B) < 1 or bool((self._initial_means < 0).any()):
            raise ValueError('Scalar c_B>=1 and nonnegative initial means required')
        if not torch.allclose(self._V.T @ self._V, torch.eye(config.rank, dtype=torch.float64), atol=1e-10, rtol=1e-10):
            raise ValueError('Fixed molecular axes must have orthonormal columns')
        observation_state = {name: state['observation.'+name] for name in ('mean', 'scale', 'projection', 'centers')}
        self.observation_state = ObservationState.from_state(observation_state, metadata['observation_metadata'])
        obs = self.observation_state.metadata()
        if (obs['reference_architecture'] != architecture or obs['B_case_ids'] != list(cases)
                or obs['B_patient_ids'] != list(patients)
                or obs['input_recipe_id'] != metadata['input_recipe_id']
                or obs['geometry_feature_names'] != metadata['geometry_feature_names']
                or obs['fixed_channels'] != config.fixed_channels or obs['morphotypes'] != config.morphotypes
                or obs['fit']['seed'] != config.seed or obs['fit']['inventory_steps'] != config.inventory_steps):
            raise ValueError('Preparation and frozen inventory bindings differ')
        self._reference_selected = {}
        for name, item in spec.items():
            value = state['reference_selected.'+name]
            if (type(value) is not torch.Tensor or value.dtype != torch.float32
                    or value.device.type != 'cpu' or list(value.shape) != item['shape']
                    or value.requires_grad or value.grad_fn is not None or not bool(torch.isfinite(value).all())):
                raise ValueError('Finite detached selected reference image state required: '+name)
            self._reference_selected[name] = value.detach().clone().contiguous()
        selected_identity = identity({name: dict(shape=list(value.shape), dtype=str(value.dtype),
            sha256=tensor_identity(value)['sha256']) for name, value in self._reference_selected.items()})
        if selected_identity != obs['reference_selected_identity']:
            raise ValueError('Reference selected image state and inventory hash differ')
        self.gene_ids = genes; self.B_patient_ids = patients; self.B_case_ids = cases
        self._reference_architecture = plain(architecture)
        self.input_recipe_id = metadata['input_recipe_id']
        self.geometry_feature_names = tuple(metadata['geometry_feature_names'])
        self._metadata = metadata
        tensors = self.state_dict()
        if metadata['tensor_specs'] != {name: tensor_identity(value) for name, value in tensors.items()}:
            raise ValueError('Preparation flat tensor hash/specification mismatch')
        native = metadata['native_preprocessing']
        native_keys = {'schema', 'fitting_boundary', 'gene_ids', 'input_recipe_id', 'geometry_feature_names',
            'training_case_ids', 'training_patient_ids', 'patient_ids', 'training_cases', 'patient_statistics',
            'panel_provenance', 'constant_mean', 'global_scale', 'grouping', 'compatibility_group_index',
            'credited_preprocessing'}
        if (type(native) is not dict or set(native) != native_keys
                or native.get('schema') != 'virtualst.native_relation_preprocessing.v001'
                or native.get('gene_ids') != list(genes)
                or native.get('training_case_ids') != list(cases)
                or native.get('training_patient_ids') != list(patients)
                or native.get('patient_ids') != list(patients)
                or native.get('input_recipe_id') != metadata['input_recipe_id']
                or native.get('geometry_feature_names') != metadata['geometry_feature_names']
                or type(native.get('global_scale')) is not dict
                or set(native['global_scale']) != {'method', 'unbounded_second_moment'}):
            raise ValueError('Native B-only panel provenance mismatch')
        moment = native.get('global_scale', {}).get('unbounded_second_moment')
        if (type(moment) not in (int, float) or not math.isfinite(moment) or moment < 0
                or not math.isclose(float(self._c_B), math.sqrt(max(1., moment)), rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError('Scalar native global scale recipe mismatch')
        if type(metadata['original_inputs']) is not list or len(metadata['original_inputs']) != len(cases):
            raise ValueError('All original B input ancestors required')
        roster = []
        input_patients = set()
        for item in metadata['original_inputs']:
            if (type(item) is not dict or set(item) != {'case_id', 'patient_id', 'slide_identity',
                    'gene_ids', 'counts', 'observed'} or not _hex(item.get('slide_identity'))):
                raise ValueError('Exact original B input identity receipt required')
            checked_ids(item['gene_ids'], 'original assay gene')
            if item['patient_id'] not in patients:
                raise ValueError('Original patient outside B roster')
            roster.append(item['case_id']); input_patients.add(item['patient_id'])
            count_spec, mask_spec = item['counts'], item['observed']
            for value, dtype in ((count_spec, 'float64'), (mask_spec, 'bool')):
                if (type(value) is not dict or set(value) != {'shape', 'dtype', 'sha256'}
                        or value['dtype'] != dtype or not _hex(value['sha256'])
                        or type(value['shape']) is not list or len(value['shape']) != 2
                        or any(type(x) is not int or x < 1 for x in value['shape'])
                        or value['shape'][1] != len(item['gene_ids'])):
                    raise ValueError('Original count/mask shape and hash receipt required')
            if count_spec['shape'] != mask_spec['shape']:
                raise ValueError('Original count/mask shape mismatch')
        if roster != list(cases) or input_patients != set(patients):
            raise ValueError('Complete original B patient/case roster mismatch')
        if [x.get('slide_identity') for x in obs['fit']['descriptor_receipts']] != [x['slide_identity'] for x in metadata['original_inputs']]:
            raise ValueError('Frozen inventory and original B slide ancestors differ')
        restriction = metadata['panel_restriction']
        if (type(restriction) is not dict or set(restriction) != {'kind', 'requested_gene_ids', 'identity'}
                or restriction['kind'] not in ('native_ranked_B_panel', 'explicit_common_panel_gene_set')
                or not _hex(restriction['identity'])):
            raise ValueError('Explicit panel restriction identity required')
        expected_restriction = dict(kind=restriction['kind'], requested_gene_ids=restriction['requested_gene_ids'],
                                    original_inputs=metadata['original_inputs'])
        if restriction['identity'] != identity(expected_restriction):
            raise ValueError('Panel restriction identity mismatch')
        requested = restriction['requested_gene_ids']
        if restriction['kind'] == 'native_ranked_B_panel':
            if requested is not None: raise ValueError('Ranked native panel has no override')
        elif set(checked_ids(requested, 'common panel gene')) != set(genes):
            raise ValueError('Explicit original common panel gene set changed')
        axes = metadata['axes']
        axis_keys = {'rank', 'ridge', 'steps', 'seed', 'objective', 'centering', 'scale', 'update',
                     'V_step_size', 'objectives', 'step_sizes', 'patient_statistics', 'interpretation', 'costs'}
        if (type(axes) is not dict or set(axes) != axis_keys
                or axes.get('steps') != config.axis_steps or axes.get('seed') != config.seed
                or axes.get('ridge') != config.axis_ridge or axes.get('rank') != config.rank
                or type(axes.get('objectives')) is not list or len(axes['objectives']) != config.axis_steps
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in axes['objectives'])
                or type(axes['step_sizes']) is not list or len(axes['step_sizes']) != config.axis_steps
                or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in axes['step_sizes'])
                or type(axes['costs']) is not dict or any(type(x) is not int or x < 0 for x in axes['costs'].values())):
            raise ValueError('Finite fixed molecular-axis fitting receipt required')

    @property
    def c_B(self): return self._c_B.clone()
    @property
    def V(self): return self._V.clone()
    @property
    def initial_means(self): return self._initial_means.clone()
    @property
    def reference_architecture(self): return plain(self._reference_architecture)
    @property
    def reference_selected(self): return {name: value.clone() for name, value in self._reference_selected.items()}
    def metadata(self): return plain(self._metadata)
    @property
    def identity(self): return identity(self.metadata())

    def state_dict(self):
        state = dict(c_B=self.c_B, V=self.V, initial_means=self.initial_means)
        state.update({'observation.'+name: value for name, value in self.observation_state.state_dict().items()})
        state.update({'reference_selected.'+name: value for name, value in self.reference_selected.items()})
        return state

    @classmethod
    def from_state(cls, state, metadata): return cls(state, metadata)


def _axis_fit(cases, gene_ids, c_B, config):
    by_patient = defaultdict(list)
    for case in cases: by_patient[case.patient_id].append(case)
    groups, statistics = [], []
    for patient in sorted(by_patient):
        aligned = [_align(case, gene_ids) for case in by_patient[patient]]
        counts = torch.cat([x[0] for x in aligned]); mask = torch.cat([x[1] for x in aligned])
        number = mask.sum(0); nobs = int(mask.sum()); n = len(counts)
        if nobs == 0 or bool((number == 0).any()):
            raise ValueError('Every B patient must observe every selected gene somewhere')
        safe = torch.where(mask, counts, torch.zeros_like(counts))
        means = (safe/number).sum(0)
        centered = torch.where(mask, (safe-means)/c_B, torch.zeros_like(safe))
        if not bool(torch.isfinite(centered).all()): raise ValueError('Unsupported centered native count magnitude')
        groups.append((centered, mask, nobs, n))
        statistics.append(dict(patient_id=patient, case_ids=[x.case_id for x in by_patient[patient]],
            supports=n, observed_entries=nobs, observed_entries_by_gene=number.tolist()))
    generator = torch.Generator(device='cpu').manual_seed(config.seed)
    V = _signed_qr(torch.randn((len(gene_ids), config.rank), dtype=torch.float64, generator=generator))
    objectives, step_sizes = [], []
    solves = 0
    for _ in range(config.axis_steps):
        latents = []
        gradient = torch.zeros_like(V); curvature_bound = 0.
        for centered, mask, nobs, n in groups:
            z = torch.zeros((n, config.rank), dtype=torch.float64)
            ridge = config.axis_ridge*nobs/n
            for row in range(n):
                v = V[mask[row]]
                z[row] = torch.linalg.solve(v.T@v+ridge*torch.eye(config.rank, dtype=torch.float64),
                                             v.T@centered[row, mask[row]])
                solves += 1
            residual = torch.where(mask, z@V.T-centered, torch.zeros_like(centered))
            gradient += 2.*residual.T@z/nobs/len(groups)
            curvature_bound += 2.*float(z.square().sum())/nobs/len(groups)
            latents.append(z)
        step_size = 1./(1.+curvature_bound)
        V = _signed_qr(V-step_size*gradient)
        objective = 0.
        for (centered, mask, nobs, n), z in zip(groups, latents):
            residual = torch.where(mask, z@V.T-centered, torch.zeros_like(centered))
            objective += (float(residual.square().sum())/nobs
                          + config.axis_ridge*float(z.square().sum())/n)/len(groups)
        if not math.isfinite(objective) or not bool(torch.isfinite(V).all()):
            raise ValueError('Nonfinite finite masked molecular-axis fitting')
        objectives.append(objective); step_sizes.append(step_size)
    receipt = dict(rank=config.rank, ridge=config.axis_ridge, steps=config.axis_steps, seed=config.seed,
        objective='mean_patient(masked_centered_residual_squared/nobs_patient+ridge*Z_squared/N_patient)',
        centering='each_patient_observed_gene_mean_across_all_its_cases',
        scale='one_scalar_sqrt_native_global_scale_squared',
        update='row_masked_ridge_then_V_gradient_reduced_QR_largest_loading_positive',
        V_step_size='1/(1+2*mean_patient(Z_frobenius_squared/nobs_patient))',
        objectives=objectives, step_sizes=step_sizes, patient_statistics=statistics,
        interpretation='fixed_saved_numerical_coordinates_not_identified_biological_programs',
        costs=dict(row_ridge_solves=solves, V_gradient_steps=config.axis_steps,
                   reduced_QR_calls=config.axis_steps+1,
                   observed_entries_visited_per_axis_step=sum(x[2] for x in groups)))
    return V, receipt


def fit_preparation(B_cases, reference_encoder, *, config, panel_size, panel_gene_ids=None):
    """Fit supplied B only; optional predeclared B-panel set supports F controls."""
    if type(config) is not ResponseConfig or type(panel_size) is not int or panel_size < 1:
        raise ValueError('Exact response config and positive integer panel size required')
    if type(B_cases) not in (tuple, list) or not B_cases or any(type(x) is not ResponseTrainingCase for x in B_cases):
        raise TypeError('Nonempty original response fitting case sequence required')
    cases = tuple(sorted(B_cases, key=lambda x: x.case_id))
    if len({x.case_id for x in cases}) != len(cases): raise ValueError('Unique B fitting case IDs required')
    architecture, _ = _reference(reference_encoder)
    originals = []
    for case in cases:
        case.validate()
        originals.append(dict(case_id=case.case_id, patient_id=case.patient_id,
            slide_identity=case.slide.identity, gene_ids=list(case.gene_ids),
            counts=tensor_identity(case.counts), observed=tensor_identity(case.observed)))
    if panel_gene_ids is None:
        native_cases = tuple(case.as_native_case() for case in cases)
        requested = None; kind = 'native_ranked_B_panel'
    else:
        requested = list(checked_ids(panel_gene_ids, 'common panel gene'))
        if len(requested) != panel_size: raise ValueError('Common panel size and IDs disagree')
        native_cases = tuple(NativeTrainingCase(case.slide.image, tuple(requested), *_align(case, requested)) for case in cases)
        kind = 'explicit_common_panel_gene_set'
    native = _fit_native_preprocessing(native_cases, panel_size=panel_size)
    if requested is not None and set(native.gene_ids) != set(requested):
        raise ValueError('Selected common panel unavailable in at least one fitting patient')
    if config.rank > panel_size: raise ValueError('Axis rank cannot exceed fitted panel size')
    c_B = torch.tensor(math.sqrt(native.global_scale_squared), dtype=torch.float64)
    V, axes = _axis_fit(cases, native.gene_ids, c_B, config)
    observations = fit_observation_state(tuple(case.slide for case in cases), reference_encoder, config=config)
    selected = reference_encoder.selected_state_dict()
    restriction = dict(kind=kind, requested_gene_ids=requested,
        identity=identity(dict(kind=kind, requested_gene_ids=requested, original_inputs=originals)))
    state = dict(c_B=c_B, V=V, initial_means=native.initial_means)
    state.update({'observation.'+name: value for name, value in observations.state_dict().items()})
    state.update({'reference_selected.'+name: value for name, value in selected.items()})
    metadata = dict(schema='virtualst.native_response.preparation.v002', gene_ids=list(native.gene_ids),
        B_patient_ids=sorted({case.patient_id for case in cases}), B_case_ids=[case.case_id for case in cases],
        config=asdict(config), reference_architecture=architecture, input_recipe_id=cases[0].slide.image.input_recipe_id,
        geometry_feature_names=list(cases[0].slide.image.geometry_feature_names),
        observation_metadata=observations.metadata(), native_preprocessing=native.metadata,
        original_inputs=originals, panel_restriction=restriction, axes=axes,
        tensor_specs={name: tensor_identity(value) for name, value in state.items()})
    return ResponsePreparation(state, metadata)
