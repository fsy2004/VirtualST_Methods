"""Freeze one constructed source/input/configuration identity before learning."""
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import numpy as np
import scipy
import torch


def file_pin(path, root):
    path = Path(path)
    data = path.read_bytes()
    return {'path': path.relative_to(root).as_posix(), 'bytes': len(data),
            'sha256': sha256(data).hexdigest()}


def freeze_card(root):
    from .fixtures import load_inputs
    from .learning import FitOptions
    from .model import MeasureModel
    root = Path(root).resolve()
    knowledge = root / 'knowledge/method_construction_20261016/he_st_measure_v001'
    work = root / 'work/method_construction_20261016/he_st_measure_v001'
    manifest_path = knowledge / 'execution_source_manifest_v001.json'
    card_path = knowledge / 'constructed_card_v001.json'
    if manifest_path.exists() or card_path.exists() or (work / 'run01_lease.json').exists():
        raise ValueError('Constructed freeze/lease already exists; no overwrite or re-freeze')
    _, inputs = load_inputs(work / 'inputs_v001')
    model = MeasureModel(n_genes=3, n_profiles=2, hidden=8, seed=20261017)
    count = sum(p.numel() for p in model.parameters())
    neural = sum(p.numel() for p in model.neural_parameters())
    if (count, neural) != (345, 339):
        raise ValueError('Actual model size differs from the prospective architecture')
    paths = sorted((root / 'src/virtualst/he_st_measure_v001').glob('*.py'))
    paths += sorted((root / 'tests/he_st_measure_v001').glob('*.py'))
    paths += [root / 'src/virtualst/__init__.py', work / 'run_packet_v001.py']
    manifest = {'schema': 'he_st_measure_execution_source_manifest.v001',
        'frozen_utc': datetime.now(timezone.utc).isoformat(), 'pins': [file_pin(p, root) for p in paths],
        'source_scope': 'NEW self-contained he_st_measure_v001 plus unchanged package initializer',
        'scientific_release': False, 'learning_runs_at_freeze': 0,
        'freeze_primitive_cost': {'unfitted_model_constructions': 1, 'optimizer_updates': 0},
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                    'scipy': scipy.__version__, 'torch': torch.__version__}}
    with manifest_path.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
    card = {'schema': 'he_st_measure_constructed_card.v001', 'status': 'FROZEN_BEFORE_LEARNING',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'scientific_release': False, 'final_mainline_selected': False, 'seed': 20261017,
        'CPU_threads': 1, 'outer_seconds_ceiling': 600., 'persisted_output_bytes_ceiling': 256 * 1024 ** 2,
        'unique_output_directory': (work / 'run01').relative_to(root).as_posix(),
        'unique_lease': (work / 'run01_lease.json').relative_to(root).as_posix(),
        'no_tuning_restarts_retries_or_cap_extension': True,
        'source_manifest': file_pin(manifest_path, root),
        'input_directory': (work / 'inputs_v001').relative_to(root).as_posix(),
        'input_pins': [file_pin(work / 'inputs_v001' / name, root) for name in ('inputs.json', 'inputs.npz')],
        'model_architecture': model.architecture,
        'parameter_counts': {'total': count, 'neural': neural, 'profile_logits': count - neural},
        'fit_options': asdict(FitOptions()),
        'discriminator_1': {'description': 'Four atoms, unequal sparse A, two profiles/three genes, integer zeros and partial masks',
            'profile_Q_blocks': 1, 'free_logV_Q_gradient_steps': 1, 'max_line_trials': 8,
            'profile_root_max_iterations': 128, 'profile_prior_beta': .001,
            'kappa': 2., 'neural_penalty_for_free_logV': .0001,
            'initial_step': .1, 'armijo_c': .0001, 'shrink': .5,
            'observed_descent_tolerance': 1e-9,
            'dense_reference_only_checker_shape': [3, 4, 2, 3],
            'classification': 'Algorithmic allocation/Q block, not an image-network fit'},
        'discriminator_2': {'description': 'Fixed oracle V, full common panel; profile learner versus independent convex observed reference',
            'profile_learner_invocations': 1, 'profile_learner_max_iterations': 128,
            'profile_initializer_calls': 1, 'stationarity_stop': 1e-9,
            'independent_reference_invocations': 1, 'reference_solver': 'SLSQP',
            'reference_max_iterations': 128, 'reference_positive_bound': 1e-12,
            'certification_scope': 'Fixed V/full panel observed profile problem only'},
        'discriminator_3': {'description': 'One exact expected pixel teacher; one common training-only initialization and three matched-state arms',
            'arm_order': ['gem', 'bp', 'pooled'], 'GEM_outer_steps_max': 64,
            'GEM_neural_Q_gradients_per_outer': 1, 'GEM_line_trials_max': 8,
            'BP_AdamW_updates_max': 128, 'pooled_AdamW_updates_max': 128,
            'shared_initializer_calls': 1, 'raw_pixel_gradient_check_backward_calls': 1,
            'analytic_oracle_learning_calls': 0, 'teacher': inputs['pixel_teacher'],
            'H_only_persistence': 'Native mu from pixels+fixed geometry+saved state; exact reload and new count-free H-only query'},
        'rank_exceeding_losing_regime': inputs['rank_exceeding'],
        'predeclared_diagnostics': ['dense/streamed allocation and gradient residuals',
            'profile KKT and observed full-block descent', 'fixed-V objective gap and stationarity against independent reference',
            'native mean/total/spatial-difference errors for every pixel arm',
            'all forward/backward/Q/line/root/initializer/optimizer work, stalls/failures and wall times'],
        'interpretation': 'Fidelity and finite learnability only. MAX_STEPS is not an optimum; no requirement for GEM to win, no efficiency comparison from unequal costs, no real H&E efficacy or fine/factor identification.'}
    with card_path.open('x', encoding='utf-8') as stream:
        json.dump(card, stream, indent=2, sort_keys=True, allow_nan=False)
    return file_pin(card_path, root), file_pin(manifest_path, root)
