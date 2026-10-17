"""One stopped-source intake: independent dense loops and saved metrics, no fit."""
from pathlib import Path
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import torch

from he_st_independent_reference_v001 import fixture, reference
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.allocation import stream_allocations, neural_exposures
from virtualst.he_st_measure_v001.score import masked_score
from virtualst.he_st_measure_v001.profiles import solve_profiles


root = Path(__file__).resolve().parents[2]
started = time.perf_counter()
torch.set_num_threads(1)
completion_path = root / 'knowledge/method_construction_20261016/he_st_measure_v001/completion_v001.json'
payload = completion_path.read_bytes()
assert hashlib.sha256(payload).hexdigest() == '27ed59b86ce8b00e6e72060415af5dd073119725f6dc85cecebbd65190f26fe7'
completion = json.loads(payload)
assert completion['all_writes_stopped_after_this_receipt'] is True
assert set(completion['all_delegates'].values()) == {'COMPLETE_STOPPED'}
pins = []


def verify(value):
    if isinstance(value, dict):
        if all(key in value for key in ('path', 'sha256')):
            path = root / value['path']
            assert path.is_file(), value['path']
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == value['sha256'], value['path']
            if 'bytes' in value:
                assert len(raw) == value['bytes'], value['path']
            pins.append(value['path'])
        for child in value.values():
            verify(child)
    elif isinstance(value, list):
        for child in value:
            verify(child)


verify(completion)
f = fixture()
expected = reference(**f)
operator = SupportOperator.from_dense(f['A'])
image = ImageInputs(np.zeros((4, 3, 1, 1), dtype=np.float64), operator,
                    ('g0', 'g1', 'g2'), 'root-constructed-fit', 'root-section', 'root-image')
targets = np.where(f['M'], f['Y'], np.nan)
record = TrainingRecord(image, targets, f['M'], f['omega'],
                        'constructed_integer', 'root-algebra-no-sampled-observation')
stats = stream_allocations(record, f['V'], f['B'], kappa=f['kappa'], gene_chunk=1)
residuals = {}
for key in ('mu', 'C', 'T', 'D', 'ehat'):
    residuals[key] = float(np.max(np.abs(getattr(stats, key) - expected[key])))
    assert residuals[key] < 2e-12, (key, residuals[key])
score = masked_score(expected['mu'], record, kappa=f['kappa'])
assert abs(score - expected['score']) < 2e-12
V = torch.tensor(f['V'], requires_grad=True)
B = torch.tensor(f['B'])
mu = operator.forward(V) @ B
torch_score = masked_score(mu, record, kappa=f['kappa'])
gradient, = torch.autograd.grad(torch_score, V)
gradient_residual = float(np.max(np.abs(gradient.numpy() - expected['grad_V'])))
assert gradient_residual < 2e-12
E = neural_exposures(record, f['B'], stats.ehat, gene_chunk=1)
fisher_residual = float(np.max(np.abs(stats.T / f['V'] - E + expected['grad_V'])))
assert fisher_residual < 2e-12
profile = solve_profiles(stats.C, stats.D, beta=.001)
assert profile.status == 'CONVERGED'
q_gradient = stats.D - (stats.C + .001) / profile.B
q_kkt = float(np.max(np.abs(q_gradient - q_gradient.mean(axis=1, keepdims=True))))
simplex = float(np.max(np.abs(profile.B.sum(axis=1) - 1.)))
assert max(q_kkt, simplex) < 2e-10
wrong_B = (stats.C + .001) / (stats.C + .001).sum(axis=1, keepdims=True)
wrong_gradient = stats.D - (stats.C + .001) / wrong_B
wrong_kkt = float(np.max(np.abs(wrong_gradient - wrong_gradient.mean(axis=1, keepdims=True))))
assert wrong_kkt > 1e-3  # This mask requires the scalar root, not count normalization.

base = root / 'work/method_construction_20261016/he_st_measure_v001'
with np.load(base / 'inputs_v001/inputs.npz', allow_pickle=False) as arrays:
    true_mu = arrays['c3_targets'].copy()
    losing_mu = arrays['rank_exceeding_mu'].copy()
comparisons = {row['kind']: row for row in completion['pixel_teacher_discriminator']['comparisons']}
metric_checks = {}
for kind in ('gem', 'bp', 'pooled'):
    sealed = json.loads((base / f'run01/pixel_teacher/{kind}/sealed_prediction.json').read_text())
    predicted = np.array(sealed['native_mu'], dtype=np.float64)
    mse = float(np.mean((predicted - true_mu) ** 2))
    assert abs(mse - comparisons[kind]['native_mean_MSE']) < 1e-12
    metric_checks[kind] = mse
pooled_floor = float(np.mean((true_mu - true_mu.mean(axis=0, keepdims=True)) ** 2))
assert abs(pooled_floor - 1.5590963541666663) < 1e-12
singular = np.linalg.svd(losing_mu, compute_uv=False)
rank_bound = float(np.sum(singular[2:] ** 2) / losing_mu.size)
assert abs(rank_bound - 4 / 9) < 1e-12

report = {
    'schema': 'virtualst.he_st_measure_independent_intake.v001',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS',
    'completion_sha256': hashlib.sha256(payload).hexdigest(),
    'recursive_pin_rows': len(pins), 'recursive_unique_paths': len(set(pins)),
    'counting_rule': 'Every recursive path+sha256 dictionary in the final completion; not the worker top-level pin-list counting rule.',
    'independent_fixture': 'Five supports, four atoms, two profiles, three genes; unequal sparse A, weights, observed zeros, partial mask and one all-missing row.',
    'dense_loop_residuals': residuals, 'native_score_residual': abs(score - expected['score']),
    'autograd_V_residual': gradient_residual, 'first_gradient_Fisher_residual': fisher_residual,
    'profile_Q_KKT': q_kkt, 'profile_simplex_residual': simplex,
    'wrong_partial_mask_count_normalization_KKT': wrong_kkt,
    'saved_prediction_MSE_recomputed': metric_checks,
    'pooled_mean_MSE_floor_recomputed': pooled_floor,
    'rank_exceeding_MSE_bound_recomputed': rank_bound,
    'additional_root_work': {'optimizer_steps': 0, 'neural_fits': 0,
        'autograd_calls': 1, 'profile_Q_solver_calls': 1,
        'profile_scalar_root_iterations': profile.iterations,
        'scientific_calls': 0, 'old_packet_invocations': 0},
    'source_references': [],
    'known_static_finding': 'v001 GEM can mislabel a deadline-interrupted history as a line-search stall. Observed run01 used all8 trials without timeout; NEW status-only v002 repair is separately assigned.',
    'limits': 'Constructed numerical fidelity and saved-metric arithmetic; no new fitting, global neural optimum, solver superiority or real efficacy.',
    'seconds_excluding_import': time.perf_counter() - started,
}
for path in (Path(__file__), Path(__file__).with_name('he_st_independent_reference_v001.py')):
    raw = path.read_bytes()
    report['source_references'].append({'path': path.relative_to(root).as_posix(),
        'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
out = root / 'knowledge/research_hub_20261016/he_st_measure_independent_v001.json'
with out.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps(report, indent=2))
