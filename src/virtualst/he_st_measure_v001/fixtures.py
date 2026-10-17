"""Prospective, deterministic synthetic inputs; no learning in generation.

The integer fixture is an algebraic observation example, not a stochastic patient
sample. Cases 2 and 3 use exact fractional conditional means as typed targets.
"""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def generated_arrays():
    arrays = {}
    arrays['c1_A'] = np.array([[1., .5, 0., 0.], [0., .3, 1.2, 0.], [0., 0., .4, .8]])
    arrays['c1_V'] = np.array([[2., .5], [.4, 1.8], [1.2, .7], [.3, 2.4]])
    arrays['c1_B'] = np.array([[.6, .3, .1], [.1, .2, .7]])
    arrays['c1_targets'] = np.array([[3., 0., 1.], [0., 2., np.nan], [1., np.nan, 0.]])
    arrays['c1_observed'] = np.isfinite(arrays['c1_targets'])
    arrays['c1_weights'] = np.array([.2, .3, .5])
    horizontal = np.array([[.2, .2], [.8, .8]])
    vertical = np.array([[.2, .8], [.2, .8]])
    patterns = {'H': np.repeat(horizontal[None], 3, axis=0),
                'V': np.repeat(vertical[None], 3, axis=0)}
    arrays['c1_pixels'] = np.stack([patterns[k] for k in 'HVHV'])
    arrays['c2_A'] = np.eye(4)
    arrays['c2_V'] = np.array([[10., 1.], [1., 9.], [6., 4.], [3., 7.]])
    arrays['c2_B_true'] = np.array([[.70, .20, .10], [.10, .25, .65]])
    arrays['c2_targets'] = arrays['c2_A'] @ arrays['c2_V'] @ arrays['c2_B_true']
    arrays['c2_observed'] = np.ones((4, 3), dtype=bool)
    arrays['c2_weights'] = np.full(4, .25)
    arrays['c2_pixels'] = np.stack([patterns[k] for k in 'HVHV'])
    arrays['c3_pixels'] = np.stack([patterns[k] for k in 'HHVVHVVH'])
    A = np.zeros((4, 8))
    for i in range(4):
        A[i, 2 * i:2 * i + 2] = [.25, .75]
    arrays['c3_A'] = A
    indicator = np.asarray([float(k == 'H') for k in 'HHVVHVVH'])
    amplitude = 4. + 6. * indicator
    gate = .15 + .70 * indicator
    arrays['c3_V_true'] = amplitude[:, None] * np.stack((gate, 1. - gate), axis=1)
    arrays['c3_B_true'] = arrays['c2_B_true'].copy()
    arrays['c3_targets'] = A @ arrays['c3_V_true'] @ arrays['c3_B_true']
    arrays['c3_observed'] = np.ones((4, 3), dtype=bool)
    arrays['c3_weights'] = np.full(4, .25)
    arrays['rank_exceeding_mu'] = np.ones((3, 3)) + 2 * np.eye(3)
    return arrays


def analytic_pixel_oracle(pixels, A, B):
    """Known image-contrast generator, not a fitted expression predictor."""
    h = (pixels[:, :, 1, :].mean(axis=(1, 2)) - pixels[:, :, 0, :].mean(axis=(1, 2))) / .6
    a = 4. + 6. * h
    w0 = .15 + .70 * h
    return A @ (a[:, None] * np.stack((w0, 1 - w0), axis=1)) @ B


def write_inputs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    arrays = generated_arrays()
    with (directory / 'inputs.npz').open('xb') as stream:
        np.savez(stream, **arrays)
    target = arrays['c3_targets']
    pooled = arrays['c3_pixels'].mean(axis=(2, 3))
    metadata = {'schema': 'he_st_measure_constructed_inputs.v001', 'seed': 20261017,
        'scientific_evidence': False, 'generated_random_draws': 0,
        'convention': 'synthetic_image_bag_v001', 'gene_ids': ['g1', 'g2', 'g3'],
        'cases': {
            'c1': {'evidence_kind': 'constructed_integer', 'description': 'Deterministic integer allocation/gradient fixture; unequal sparse supports, retained zeros and NaN missing entries.'},
            'c2': {'evidence_kind': 'constructed_expected', 'description': 'Fixed oracle amplitudes and full common panel; expected targets, independent observed convex profile reference.'},
            'c3': {'evidence_kind': 'constructed_expected', 'description': 'Pixel teacher HHVVHVVH with same per-patch RGB mean; no sampled counts.'}},
        'pixel_teacher': {'patch_shape': [3, 2, 2], 'atom_types': 'HHVVHVVH',
            'native_rows': 'disjoint atom pairs with weights .25,.75; every A row has unit mass',
            'amplitudes_H_V': [10., 4.], 'gate0_H_V': [.85, .15],
            'all_pooled_summaries_identical': bool(np.array_equal(pooled, np.broadcast_to(pooled[0], pooled.shape))),
            'native_mean_population_variance': float(np.mean((target - target.mean(axis=0)) ** 2)),
            'constant_native_mean_MSE_lower_bound': float(np.mean((target - target.mean(axis=0)) ** 2)),
            'analytic_pixel_oracle_MSE': float(np.mean((analytic_pixel_oracle(arrays['c3_pixels'], arrays['c3_A'], arrays['c3_B_true']) - target) ** 2)),
            'pooled_impossibility': 'Identical per-atom RGB summaries and unit-mass A rows force one common native mean in this pooled family; targets differ.'},
        'rank_exceeding': {'n_profiles': 2, 'true_rank': 3, 'singular_values': [5., 2., 2.],
            'unrestricted_rank2_Frobenius_squared_lower_bound': 4., 'native_entry_MSE_lower_bound': 4. / 9.,
            'interpretation': 'mu=A V B has rank at most2; no optimizer can exactly represent this positive rank3 table.'},
        'archive_sha256': sha256((directory / 'inputs.npz').read_bytes()).hexdigest(),
        'arrays': {k: {'shape': list(v.shape), 'dtype': v.dtype.str,
                       'sha256': sha256(np.ascontiguousarray(v).tobytes()).hexdigest()}
                   for k, v in arrays.items()}}
    (directory / 'inputs.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return metadata


def load_inputs(directory):
    directory = Path(directory)
    if (directory / 'inputs.npz').stat().st_size > 64 * 1024 ** 2:
        raise ValueError('Constructed input archive exceeds bounded size')
    metadata = json.loads((directory / 'inputs.json').read_text(encoding='utf-8'))
    if sha256((directory / 'inputs.npz').read_bytes()).hexdigest() != metadata['archive_sha256']:
        raise ValueError('Frozen constructed archive hash mismatch')
    with np.load(directory / 'inputs.npz', allow_pickle=False) as archive:
        if set(archive.files) != set(metadata['arrays']):
            raise ValueError('Frozen constructed input schema mismatch')
        arrays = {k: archive[k].copy() for k in archive.files}
    for key, value in arrays.items():
        spec = metadata['arrays'][key]
        if (list(value.shape) != spec['shape'] or value.dtype.str != spec['dtype']
                or sha256(np.ascontiguousarray(value).tobytes()).hexdigest() != spec['sha256']):
            raise ValueError('Frozen input array integrity mismatch: ' + key)
    return arrays, metadata


def make_records(directory):
    from .operator import SupportOperator
    from .contract import ImageInputs, TrainingRecord
    arrays, metadata = load_inputs(directory)
    records = {}
    for key in ('c1', 'c2', 'c3'):
        A = arrays[key + '_A']
        operator = SupportOperator.from_dense(A,
            support_ids=tuple(key + '_support_' + str(i) for i in range(len(A))),
            atom_ids=tuple(key + '_atom_' + str(j) for j in range(A.shape[1])),
            convention=metadata['convention'])
        image = ImageInputs(pixels=arrays[key + '_pixels'], operator=operator,
            gene_ids=tuple(metadata['gene_ids']), source_group='synthetic_fit_' + key,
            section_id='synthetic_section_' + key, input_id=key + '_synthetic_H')
        records[key] = TrainingRecord(image=image, targets=arrays[key + '_targets'],
            observed=arrays[key + '_observed'], weights=arrays[key + '_weights'],
            evidence_kind=metadata['cases'][key]['evidence_kind'], truth_input_id=key + '_constructed_truth')
    return records, arrays, metadata
