"""Frozen, image-only observation inventory fitted inside the supplied B boundary."""
from __future__ import annotations

from collections import defaultdict
import math

import torch

from .contracts import (NativeImageEncoder, NativeResponseSlide, ResponseConfig,
                        checked_ids, identity, plain, tensor_identity)

GEOMETRY_NAMES = ('log_native_mass', 'valid_fraction')
DESCRIPTOR_RECIPE = 'native_weighted_mean_std_contextCLS_RGB_geometry.v001'
_STATE_KEYS = {'mean', 'scale', 'projection', 'centers'}
_META_KEYS = {'schema', 'descriptor_recipe', 'descriptor_dim', 'fixed_channels',
              'morphotypes', 'reference_architecture', 'reference_selected_identity',
              'input_recipe_id', 'geometry_feature_names', 'B_case_ids',
              'B_patient_ids', 'fit', 'tensor_specs'}


def _cpu64(value, shape, name):
    if (type(value) is not torch.Tensor or value.dtype != torch.float64
            or value.device.type != 'cpu' or tuple(value.shape) != tuple(shape)
            or value.requires_grad or value.grad_fn is not None
            or not bool(torch.isfinite(value).all())):
        raise ValueError('Finite detached CPU64 '+name+' required')
    return value.detach().clone().contiguous()


def _reference(reference_encoder):
    if type(reference_encoder) is not NativeImageEncoder:
        raise TypeError('Exact native reference image encoder required')
    if reference_encoder.adapt_late or any(p.requires_grad for p in reference_encoder.parameters()):
        raise ValueError('Reference encoder must be all frozen with adapt_late=False')
    architecture = reference_encoder.architecture()
    if architecture.get('adapt_late') is not False:
        raise ValueError('Frozen reference architecture required')
    return plain(architecture), reference_encoder.selected_identity()


def _architecture(value):
    names = {'schema', 'embedding_dim', 'blocks', 'prefix_tokens', 'spatial_tokens', 'image_dtype',
             'base_reference', 'frozen_base_fingerprint', 'adapt_late', 'selected_state_spec',
             'selected_prefixes', 'prefix_boundary', 'context', 'input_shape', 'backbone_eval',
             'actual_base_loading'}
    if (type(value) is not dict or set(value) != names
            or value.get('schema') != 'virtualst.native_query.encoder.v001'
            or value.get('adapt_late') is not False
            or type(value.get('embedding_dim')) is not int or value['embedding_dim'] < 1
            or not _hex(value.get('frozen_base_fingerprint'))
            or value.get('blocks') != 12 or value.get('prefix_tokens') != 1
            or value.get('spatial_tokens') != 196 or value.get('image_dtype') != 'float32'
            or value.get('selected_prefixes') != ['blocks.11.', 'norm.']
            or value.get('prefix_boundary') != 'complete197_tokens_before_backbone_block11'
            or value.get('input_shape') != [3, 224, 224] or value.get('backbone_eval') is not True
            or type(value.get('base_reference')) is not dict or not value['base_reference']
            or type(value.get('selected_state_spec')) is not dict
            or not value['selected_state_spec']):
        raise ValueError('Declared frozen native reference architecture required')
    for name, spec in value['selected_state_spec'].items():
        if (type(name) is not str or not name.startswith(('blocks.11.', 'norm.'))
                or type(spec) is not dict or set(spec) != {'shape', 'dtype'}
                or spec['dtype'] != 'float32' or type(spec['shape']) is not list
                or any(type(x) is not int or x < 0 for x in spec['shape'])):
            raise ValueError('Exact selected image specification required')
    return value['embedding_dim']


def _hex(value):
    return type(value) is str and len(value) == 64 and all(x in '0123456789abcdef' for x in value)


def _signed_qr(value):
    """Fixed column order; largest absolute loading in each Q column is positive."""
    q = torch.linalg.qr(value, mode='reduced')[0]
    pivots = q.abs().argmax(dim=0)
    signs = q[pivots, torch.arange(q.shape[1])].sign()
    return q * torch.where(signs == 0, torch.ones_like(signs), signs)


def raw_descriptors(slide, reference_encoder):
    """Return actual reference-image features, RGB summaries and native geometry."""
    if type(slide) is not NativeResponseSlide:
        raise TypeError('Only a separate H-only full slide is accepted')
    slide.validate()
    architecture, selected_identity = _reference(reference_encoder)
    image = slide.image
    if tuple(image.geometry_feature_names) != GEOMETRY_NAMES:
        raise ValueError('Exact log_native_mass/valid_fraction geometry order required')
    if bool(((image.geometry[:, 1] < 0) | (image.geometry[:, 1] > 1)).any()):
        raise ValueError('Image valid fraction must lie in [0,1]')
    before = dict(reference_encoder.costs)
    with torch.no_grad():
        encoded = reference_encoder(image)
        local = encoded.local.detach().to(device='cpu', dtype=torch.float64)
        context = encoded.context.detach().to(device='cpu', dtype=torch.float64)
        n, e = image.n_supports, architecture['embedding_dim']
        if tuple(local.shape) != (n, 196, e) or tuple(context.shape) != (n, 197, e):
            raise ValueError('Actual native local/context token layout required')
        weights = image.native_weights / image.native_weights.sum(1, keepdim=True)
        mean = (local * weights.unsqueeze(-1)).sum(1)
        variance = ((local-mean.unsqueeze(1)).square() * weights.unsqueeze(-1)).sum(1)
        std = (variance.clamp_min(0)+1e-12).sqrt()
        local_rgb = image.local_views.to(torch.float64).mean(dim=(2, 3))
        context_rgb = image.context_views.to(torch.float64).mean(dim=(2, 3))
        result = torch.cat((mean, std, context[:, 0], local_rgb, context_rgb,
                            image.geometry), dim=1).contiguous()
    if _reference(reference_encoder) != (architecture, selected_identity):
        raise ValueError('Frozen reference image state changed while encoding')
    result = _cpu64(result, (n, 3*e+8), 'raw image descriptors')
    costs = {name: reference_encoder.costs[name]-before.get(name, 0)
             for name in reference_encoder.costs}
    costs.update(descriptor_rows=n, descriptor_elements=result.numel(),
                 native_weighted_token_elements=n*196*e,
                 rgb_pixel_values_reduced=2*n*3*224*224)
    receipt = dict(recipe=DESCRIPTOR_RECIPE, reference_selected_identity=selected_identity,
                   slide_identity=slide.identity, descriptor=tensor_identity(result), costs=costs)
    return result, receipt


class ObservationState:
    """Owned fitted transforms; restoration validates before any backbone factory."""
    def __init__(self, state, metadata):
        if type(state) is not dict or set(state) != _STATE_KEYS or type(metadata) is not dict:
            raise ValueError('Exact observation state and plain metadata required')
        metadata = plain(metadata)
        if set(metadata) != _META_KEYS or metadata['schema'] != 'virtualst.native_response.observations.v002':
            raise ValueError('Exact observation metadata schema required')
        e = _architecture(metadata['reference_architecture'])
        d, f, c = metadata['descriptor_dim'], metadata['fixed_channels'], metadata['morphotypes']
        if (type(d) is not int or d != 3*e+8 or type(f) is not int or not 1 <= f <= d
                or type(c) is not int or not 1 <= c <= 64
                or metadata['descriptor_recipe'] != DESCRIPTOR_RECIPE
                or not _hex(metadata['reference_selected_identity'])
                or type(metadata['input_recipe_id']) is not str or not metadata['input_recipe_id']
                or metadata['geometry_feature_names'] != list(GEOMETRY_NAMES)):
            raise ValueError('Invalid fixed observation dimensions or reference binding')
        b_cases = checked_ids(metadata['B_case_ids'], 'B case')
        b_patients = checked_ids(metadata['B_patient_ids'], 'B patient')
        if tuple(sorted(b_cases)) != b_cases or tuple(sorted(b_patients)) != b_patients:
            raise ValueError('Canonical B observation roster order required')
        fit = metadata['fit']
        fit_keys = {'boundary', 'seed', 'patient_weight', 'population_scale', 'projection',
                    'initialization', 'empty_cluster', 'inventory_steps', 'objectives',
                    'B_supports', 'patient_supports', 'descriptor_receipts', 'costs'}
        if (type(fit) is not dict or set(fit) != fit_keys or type(metadata['tensor_specs']) is not dict
                or fit.get('boundary') != 'B_images_only_no_labels'
                or type(fit.get('seed')) is not int or not 0 <= fit['seed'] < 2**63
                or type(fit.get('inventory_steps')) is not int or fit['inventory_steps'] < 1
                or type(fit.get('objectives')) is not list or len(fit['objectives']) != fit['inventory_steps']
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in fit['objectives'])
                or type(fit.get('patient_supports')) is not dict
                or set(fit['patient_supports']) != set(metadata['B_patient_ids'])
                or any(type(x) is not int or x < 1 for x in fit['patient_supports'].values())
                or fit.get('B_supports') != sum(fit['patient_supports'].values())
                or fit['B_supports'] < c or type(fit.get('descriptor_receipts')) is not list
                or len(fit['descriptor_receipts']) != len(metadata['B_case_ids'])):
            raise ValueError('Plain observation fitting receipt required')
        if (fit['patient_weight'] != '1/(P*all_patient_supports)'
                or fit['population_scale'] != 'sqrt(weighted_population_variance).clamp_min(1e-6)'
                or fit['projection'] != 'private_CPU_seeded_reduced_QR_largest_loading_positive'
                or fit['initialization'] != 'private_weighted_first_then_weighted_farthest_first_index_ties'
                or fit['empty_cluster'] != 'retain_previous_center'
                or type(fit['costs']) is not dict or set(fit['costs']) != {
                    'descriptor_rows', 'initialization_distance_elements', 'weighted_kmeans_distance_elements'}
                or any(type(x) is not int or x < 0 for x in fit['costs'].values())):
            raise ValueError('Exact finite image inventory recipe/costs required')
        for receipt in fit['descriptor_receipts']:
            if (type(receipt) is not dict or set(receipt) != {'recipe', 'reference_selected_identity',
                    'slide_identity', 'descriptor', 'costs'} or receipt['recipe'] != DESCRIPTOR_RECIPE
                    or receipt['reference_selected_identity'] != metadata['reference_selected_identity']
                    or not _hex(receipt['slide_identity']) or type(receipt['descriptor']) is not dict
                    or set(receipt['descriptor']) != {'dtype', 'shape', 'sha256'}
                    or receipt['descriptor']['dtype'] != 'float64'
                    or type(receipt['descriptor']['shape']) is not list or len(receipt['descriptor']['shape']) != 2
                    or type(receipt['descriptor']['shape'][0]) is not int or receipt['descriptor']['shape'][0] < 1
                    or receipt['descriptor']['shape'][1] != d or not _hex(receipt['descriptor']['sha256'])
                    or type(receipt['costs']) is not dict
                    or any(type(x) is not int or x < 0 for x in receipt['costs'].values())):
                raise ValueError('Exact original image descriptor hash/cost receipt required')
        if sum(x['descriptor']['shape'][0] for x in fit['descriptor_receipts']) != fit['B_supports']:
            raise ValueError('Original descriptor rows and complete B support count differ')
        shapes = dict(mean=(d,), scale=(d,), projection=(d, f), centers=(c, f))
        self._state = {key: _cpu64(state[key], shape, key) for key, shape in shapes.items()}
        if bool((self._state['scale'] < 1e-6).any()):
            raise ValueError('Population standard deviations must be clamped at 1e-6')
        if not torch.allclose(self._state['projection'].T @ self._state['projection'],
                              torch.eye(f, dtype=torch.float64), atol=1e-10, rtol=1e-10):
            raise ValueError('Fixed projection must have orthonormal columns')
        if metadata['tensor_specs'] != {k: tensor_identity(v) for k, v in self._state.items()}:
            raise ValueError('Observation tensor specification/hash mismatch')
        self._metadata = metadata

    def state_dict(self):
        return {name: value.clone() for name, value in self._state.items()}

    def metadata(self):
        return plain(self._metadata)

    @property
    def identity(self):
        return identity(self.metadata())

    @classmethod
    def from_state(cls, state, metadata):
        return cls(state, metadata)

    def transform(self, slide, reference_encoder):
        if type(slide) is not NativeResponseSlide:
            raise TypeError('Only separate original H-only slides are accepted')
        architecture, selected_identity = _reference(reference_encoder)
        if (architecture != self._metadata['reference_architecture']
                or selected_identity != self._metadata['reference_selected_identity']):
            raise ValueError('Frozen reference architecture/selected state binding changed')
        if (slide.image.input_recipe_id != self._metadata['input_recipe_id']
                or list(slide.image.geometry_feature_names) != self._metadata['geometry_feature_names']):
            raise ValueError('Fitted image recipe/geometry order changed')
        raw, receipt = raw_descriptors(slide, reference_encoder)
        standardized = (raw-self._state['mean'])/self._state['scale']
        fixed = standardized @ self._state['projection']
        distances = (fixed[:, None]-self._state['centers'][None]).square().sum(2)
        inventory = torch.softmax(-distances, dim=1)
        e = self._metadata['reference_architecture']['embedding_dim']
        stain = standardized[:, 3*e:3*e+3].clone()
        if any(not bool(torch.isfinite(x).all()) for x in (fixed, inventory, stain)):
            raise ValueError('Nonfinite frozen observation transform')
        costs = dict(receipt['costs'])
        costs.update(fixed_projection_multiply_adds=raw.shape[0]*raw.shape[1]*fixed.shape[1],
                     inventory_squared_distance_elements=distances.numel()*fixed.shape[1])
        return dict(fixed=fixed.clone(), inventory=inventory.clone(), stain=stain, costs=costs)


def fit_observation_state(B_slides, reference_encoder, *, config):
    if type(config) is not ResponseConfig:
        raise TypeError('Exact response config required')
    if type(B_slides) not in (tuple, list) or not B_slides:
        raise ValueError('Nonempty original B slide sequence required')
    if any(type(x) is not NativeResponseSlide for x in B_slides):
        raise TypeError('Only original H-only B slides fit the inventory')
    slides = tuple(sorted(B_slides, key=lambda x: x.case_id))
    if len({x.case_id for x in slides}) != len(slides):
        raise ValueError('Unique B slide IDs required')
    architecture, selected_identity = _reference(reference_encoder)
    recipe = slides[0].image.input_recipe_id
    if any(x.image.input_recipe_id != recipe for x in slides):
        raise ValueError('Common B image recipe required')
    by_patient = defaultdict(list)
    for slide in slides:
        slide.validate(); by_patient[slide.patient_id].append(slide)
    rows, weights, receipts = [], [], []
    p = len(by_patient)
    patient_rows = {patient: sum(x.image.n_supports for x in group)
                    for patient, group in by_patient.items()}
    for slide in slides:
        value, receipt = raw_descriptors(slide, reference_encoder)
        rows.append(value); receipts.append(receipt)
        weights.append(torch.full((len(value),), 1./p/patient_rows[slide.patient_id], dtype=torch.float64))
    values, weights = torch.cat(rows), torch.cat(weights)
    n, d = values.shape
    if n < config.morphotypes or config.fixed_channels > d:
        raise ValueError('Enough B rows for morphotypes and descriptor dimensions for projection required')
    mean = (values*weights[:, None]).sum(0)
    scale = ((values-mean).square()*weights[:, None]).sum(0).clamp_min(0).sqrt().clamp_min(1e-6)
    generator = torch.Generator(device='cpu').manual_seed(config.seed)
    projection = _signed_qr(torch.randn((d, config.fixed_channels), dtype=torch.float64, generator=generator))
    fixed = ((values-mean)/scale) @ projection
    first = int(torch.multinomial(weights, 1, generator=generator))
    selected = [first]
    initialization_distance_elements = 0
    while len(selected) < config.morphotypes:
        distance = (fixed[:, None]-fixed[selected][None]).square().sum(2).min(1).values
        initialization_distance_elements += n*len(selected)*config.fixed_channels
        scores = distance*weights
        scores[torch.tensor(selected, dtype=torch.int64)] = -1
        selected.append(int(scores.argmax()))
    centers = fixed[selected].clone()
    objectives = []
    for _ in range(config.inventory_steps):
        distance = (fixed[:, None]-centers[None]).square().sum(2)
        assignment = distance.argmin(1)
        updated = centers.clone()
        for cluster in range(config.morphotypes):
            mask = assignment == cluster
            if bool(mask.any()):
                cluster_weights = weights[mask]
                updated[cluster] = (fixed[mask]*cluster_weights[:, None]).sum(0)/cluster_weights.sum()
        centers = updated
        objective = float(((fixed[:, None]-centers[None]).square().sum(2).min(1).values*weights).sum())
        if not math.isfinite(objective):
            raise ValueError('Nonfinite finite weighted inventory fitting')
        objectives.append(objective)
    state = dict(mean=mean, scale=scale, projection=projection, centers=centers)
    metadata = dict(schema='virtualst.native_response.observations.v002', descriptor_recipe=DESCRIPTOR_RECIPE,
        descriptor_dim=d, fixed_channels=config.fixed_channels, morphotypes=config.morphotypes,
        reference_architecture=architecture, reference_selected_identity=selected_identity,
        input_recipe_id=recipe, geometry_feature_names=list(GEOMETRY_NAMES),
        B_case_ids=[x.case_id for x in slides], B_patient_ids=sorted(by_patient),
        fit=dict(boundary='B_images_only_no_labels', seed=config.seed, patient_weight='1/(P*all_patient_supports)',
            population_scale='sqrt(weighted_population_variance).clamp_min(1e-6)',
            projection='private_CPU_seeded_reduced_QR_largest_loading_positive',
            initialization='private_weighted_first_then_weighted_farthest_first_index_ties',
            empty_cluster='retain_previous_center', inventory_steps=config.inventory_steps,
            objectives=objectives, B_supports=n, patient_supports=patient_rows,
            descriptor_receipts=receipts,
            costs=dict(descriptor_rows=n, initialization_distance_elements=initialization_distance_elements,
                       weighted_kmeans_distance_elements=2*config.inventory_steps*n*config.morphotypes*config.fixed_channels)),
        tensor_specs={key: tensor_identity(value) for key, value in state.items()})
    return ObservationState(state, metadata)
