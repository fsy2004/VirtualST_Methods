"""Invented derivative and fresh-process H-only boundary check; not science.

Authoring this script does not authorize execution. Run only after source freeze.
Uses no repository data, images, feature acquisition, servers or fitted studies.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

from virtualst.formation_capture.core import SolverConfig
from virtualst.formation_capture.inputs import QueryInputs, SceneMetadata, TrainingScene
from virtualst.formation_capture.learner import (
    Predictor, Schedule, fit, gaussian_kl, independent_mean_risk,
    initialize_model, poisson_nll,
)
import virtualst.formation_capture.learner as learner_module


def query(scene='invented-fit', shift=0.):
    dtype = torch.float64
    h = torch.tensor([[.1, .4], [.7, -.2], [-.3, .5]], dtype=dtype) + shift
    edges = torch.tensor([[0, 1], [1, 2]])
    contact = torch.tensor([[0., 1., 0.], [.5, 0., .5], [0., 1., 0.]], dtype=dtype).to_sparse().coalesce()
    capture = torch.tensor([[1., .3, 0.], [0., .2, 1.]], dtype=dtype).to_sparse().coalesce()
    metadata = SceneMetadata(
        scene_id=scene, source_id='invented-source', assay_id='invented-assay',
        coordinate_id='invented-pixels', coordinate_transform_id='identity',
        atom_recipe_id='invented-three-atoms', mask_recipe_id='invented-all',
        feature_recipe_id='invented-two-descriptors', extractor_id='no-extractor',
        pretraining_id='none', capture_convention_id='invented-fixed-weights',
        sensitivity_id='declared-only', reference_area_px2=1.,
        provenance=('entirely invented numeric fixture',),
        unverified_flags=('no physical calibration',))
    return QueryInputs(h, torch.tensor([1., .6, 1.2], dtype=dtype), edges,
                       torch.ones(2, dtype=dtype), contact, capture,
                       ('a', 'b', 'c'), ('left', 'right'), ('g1', 'g2'), metadata)


def identity(q):
    md = asdict(q.metadata)
    keys = ('assay_id', 'atom_recipe_id', 'mask_recipe_id', 'feature_recipe_id',
            'extractor_id', 'pretraining_id', 'capture_convention_id',
            'reference_area_px2', 'scaler_id', 'feature_unit', 'capture_kind',
            'native_bins_disjoint')
    return {'git': 'invented-check-source-pins-owned-by-root',
            'source_identity': 'source-frozen-before-execution',
            'extractor_identity': 'none-invented-descriptors',
            'atom_recipe': 'invented-three-atoms', 'area_reference': 'relative-one',
            'query_contract': {key: md[key] for key in keys},
            'calibration_flags': ['unverified-invented']}


def child(checkpoint, output):
    # Fresh interpreter constructs fresh H/G query only; no TrainingScene/counts/q.
    predictor = Predictor.load(checkpoint)
    prediction = predictor.predict(query('invented-new-query', .17), draws=11, seed=81)
    torch.save({'mean': prediction.mean, 'error': prediction.mc_standard_error}, output)


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    dtype = torch.float64
    # Fixed independent branch realizations: algebra checks both gradient paths.
    a = torch.tensor([[[1.2, .6]], [[.9, 1.1]]], dtype=dtype, requires_grad=True)
    b = torch.tensor([[[.3, .8]], [[1.4, .5]], [[.9, .7]]], dtype=dtype, requires_grad=True)
    y = torch.tensor([[2., 0.]], dtype=dtype)
    mask = torch.tensor([[True, True]])
    risk = independent_mean_risk(a, b, y, mask)
    ga, gb = torch.autograd.grad(risk, (a, b))
    torch.testing.assert_close(ga, ((b.mean(0) - y) / (2 * a.shape[0])).expand_as(a))
    torch.testing.assert_close(gb, ((a.mean(0) - y) / (2 * b.shape[0])).expand_as(b))
    # Exact zero-count Poisson derivative at zero and complete KL, no atom divisor.
    zero = torch.zeros((1, 1, 2), dtype=dtype, requires_grad=True)
    nll = poisson_nll(zero, torch.zeros((1, 2), dtype=dtype), mask)
    torch.testing.assert_close(torch.autograd.grad(nll, zero)[0], torch.ones_like(zero))
    nu = torch.tensor([[.1, -.2], [.3, .4]], dtype=dtype, requires_grad=True)
    ell = torch.tensor([[-.2, -.1], [.1, -.3]], dtype=dtype, requires_grad=True)
    mu, lp = torch.zeros_like(nu), torch.full_like(ell, .2)
    kl = gaussian_kl(nu, ell, mu, lp)
    gn, ge = torch.autograd.grad(kl, (nu, ell))
    torch.testing.assert_close(gn, (nu - mu) * torch.exp(-2 * lp))
    torch.testing.assert_close(ge, torch.exp(2 * (ell - lp)) - 1)
    q = query()
    scene = TrainingScene(q, torch.tensor([[2, 0], [1, 3]]), torch.ones((2, 2), dtype=torch.bool), 'source-group')
    model = initialize_model(seed=12, n_features=2, n_genes=2, n_states=2, n_channels=2,
                             hidden=4, solver=SolverConfig(rtol=1e-10, atol=1e-12, max_iter=50))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    schedule = Schedule(cycles=1, q_steps=1, global_steps=1, q_draws=3,
                        global_q_draws=3, risk_draws=3, rho=.02, seed=18)
    # One injected post-optimizer snapshot failure must not claim a committed
    # update or retain its q/model/optimizer state. No solver behavior is mocked.
    original_copy = learner_module.copy.deepcopy
    snapshot_model_copies = 0
    def fail_second_snapshot(value, *args, **kwargs):
        nonlocal snapshot_model_copies
        if isinstance(value, dict) and 'raw_sender' in value:
            snapshot_model_copies += 1
            if snapshot_model_copies == 2:
                raise RuntimeError('invented snapshot allocation failure')
        return original_copy(value, *args, **kwargs)
    with patch.object(learner_module.copy, 'deepcopy', side_effect=fail_second_snapshot):
        failed = fit(model, [scene], schedule=schedule, identity=identity(q))
    assert failed.receipt['status'] == 'numerical_failure_last_finite_state'
    assert failed.receipt['work']['q_steps_returned'] == 1
    assert failed.receipt['work']['q_steps_committed'] == 0
    assert failed.receipt['history'] == []
    for key, value in before.items():
        torch.testing.assert_close(failed.training_state['model_state'][key], value, rtol=0, atol=0)
    with torch.no_grad():
        initial_mu, initial_ell = model.prior(q.features, q.areas)
    torch.testing.assert_close(failed.training_state['q'][0]['0'], initial_mu, rtol=0, atol=0)
    torch.testing.assert_close(failed.training_state['q'][0]['1'], initial_ell, rtol=0, atol=0)
    assert failed.training_state['q_optimizer'][0]['state'] == {}
    result = fit(model, [scene], schedule=schedule, identity=identity(q))
    assert result.receipt['status'] == 'completed_finite_schedule', result.receipt
    assert result.receipt['work']['q_steps_committed'] == 1
    assert result.receipt['work']['global_steps_committed'] == 1
    assert result.receipt['work']['forward_calls_returned'] == 4
    assert result.receipt['work']['risk_a_draws_generated'] == 3
    assert result.receipt['work']['risk_b_draws_generated'] == 3
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    checkpoint = directory / 'prediction.pt'
    result.predictor.save(checkpoint)
    result.save_training(directory / 'training.pt')
    payload = torch.load(checkpoint, weights_only=True)
    assert not {'q', 'optimizer', 'counts', 'targets', 'target_total'} & set(payload)
    try:
        Predictor.load(directory / 'training.pt')
    except ValueError:
        pass
    else:
        raise AssertionError('training checkpoint accepted as deployment')
    try:
        result.predictor.save(checkpoint)
    except FileExistsError:
        pass
    else:
        raise AssertionError('accepted checkpoint overwritten')
    prediction = result.predictor.predict(query('invented-new-query', .17), draws=11, seed=81)
    subprocess.run([sys.executable, __file__, '--child', str(checkpoint), str(directory / 'reload.pt')], check=True)
    fresh = torch.load(directory / 'reload.pt', weights_only=True)
    torch.testing.assert_close(prediction.mean, fresh['mean'], rtol=0, atol=0)
    torch.testing.assert_close(prediction.mc_standard_error, fresh['error'], rtol=0, atol=0)
    union = prediction.unions(torch.tensor([[1., 1.], [1., 0.]], dtype=dtype))
    torch.testing.assert_close(union['mean'][0], prediction.mean.sum(0))
    # Explicit linear transform agrees with shared-event covariance, including overlap.
    transform = torch.kron(torch.tensor([[1., 1.], [1., 0.]], dtype=dtype), torch.eye(2, dtype=dtype))
    torch.testing.assert_close(union['covariance'], transform @ prediction.covariance() @ transform.T)
    (directory / 'receipt.json').write_text(json.dumps({'status': 'invented_checks_passed',
        'scientific_status': 'unvalidated', 'fit_receipt': result.receipt}, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'invented_checks_passed', 'output': str(directory)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--child', nargs=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.child:
        child(*args.child)
    elif args.output is not None:
        run(args.output)
    else:
        parser.error('--output unique-new-directory required')
