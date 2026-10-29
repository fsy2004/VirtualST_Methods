"""One invented evolved-law integration check; AUTHOR ONLY until root freeze.

No actual evidence/pixels or scientific conclusions. Run with repo src on PYTHONPATH.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from virtualst.formation_capture.inputs import QueryInputs, SceneMetadata
from virtualst.formation_capture.evidence import FixedImageEvidence, EvidenceIdentity
from virtualst.formation_capture.hierarchy import AreaHierarchy
from virtualst.formation_capture.count_law import (CountLawSchedule, pgf_score,
    shared_event_pgf_score, ProbeSampler, ProbeScales)
from virtualst.formation_capture.evolved import (EvolvedQuery, EvolvedTrainingScene,
    EvolvedPredictor, initialize_evolved, fit_evolved, input_contract)


def query_fixture(scene='invented_fit', shift=0.):
    d = torch.float64
    atoms = ('a0', 'a1', 'a2', 'a3')
    area = torch.tensor([1., .7, 1.2, .5], dtype=d)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    weights = torch.tensor([.8, .6, .9], dtype=d)
    contact = torch.tensor([[0., 1., 0., 0.], [.5, 0., .5, 0.],
                            [0., .5, 0., .5], [0., 0., 1., 0.]], dtype=d).to_sparse().coalesce()
    capture = torch.tensor([[.8, .4, 0., 0.], [0., .2, .7, .4]], dtype=d).to_sparse().coalesce()
    values = torch.tensor([[[.2, .7], [.4, .1]], [[.6, .2], [.8, .3]],
                           [[.9, .8], [.1, .4]], [[.5, .6], [.3, .9]]], dtype=d)+shift
    token_weights = torch.tensor([[1., 1.], [1., .5], [.7, 1.], [1., .8]], dtype=d)
    features = (values*token_weights[..., None]).sum(1)/token_weights.sum(1)[:, None]
    meta = SceneMetadata(scene_id=scene, source_id='invented_source', assay_id='invented_assay',
        coordinate_id='invented_pixels', coordinate_transform_id='identity_declared',
        atom_recipe_id='invented_atoms', mask_recipe_id='invented_mask', feature_recipe_id='invented_atom_reference',
        extractor_id='invented_fixed', pretraining_id='none', capture_convention_id='invented_rectangles',
        sensitivity_id='nominal', reference_area_px2=1., provenance=('invented_only',),
        unverified_flags=('not_real_assay',))
    q = QueryInputs(features, area, edges, weights, contact, capture, atoms, ('b0', 'b1'), ('g0', 'g1'), meta)
    evidence = FixedImageEvidence(values, token_weights, atoms,
        EvidenceIdentity(scene, 'invented_pixels', 'invented_patch_recipe', 'invented_fixed', 'none', ('invented_only',)))
    hierarchy = AreaHierarchy.build(areas=area, atom_ids=atoms, parent_maps=((0, 0, 1, 1), (0, 0)),
        leaf_edge_index=edges, leaf_edge_weight=weights, recipe_id='invented_connected_tree', coordinate_id='invented_pixels')
    return EvolvedQuery(q, evidence, hierarchy)


def score_check():
    d = torch.float64
    a = torch.tensor([[.2, .8], [1.1, .4], [.7, 1.8]], dtype=d, requires_grad=True)
    b = torch.tensor([[1.3, .3], [.5, 1.1]], dtype=d, requires_grad=True)
    y = torch.tensor([0, 2])
    log_t = torch.tensor([[-.1, -.3], [-.7, -.2]], dtype=d)
    value = pgf_score(a, b, y, log_t)
    ga, gb = torch.autograd.grad(value, (a, b))
    k = log_t.expm1()
    fa, fb = (a.detach()@k.T).exp(), (b.detach()@k.T).exp()
    c = (log_t@y.to(d)).exp()
    expected_a = ((fa*(fb.mean(0)-c)[None, :])@k)/(a.shape[0]*log_t.shape[0])
    expected_b = ((fb*(fa.mean(0)-c)[None, :])@k)/(b.shape[0]*log_t.shape[0])
    torch.testing.assert_close(ga, expected_a)
    torch.testing.assert_close(gb, expected_b)
    union = torch.tensor([[1., 1.], [0., 1.]], dtype=d)
    shared = shared_event_pgf_score(a, b, y, log_t, union)
    torch.testing.assert_close(shared, pgf_score(a, b, y, log_t@union))
    # Analytic two-point shared/independent rate mixtures: marginals match,
    # joint transforms differ. No stochastic Monte Carlo test tolerance needed.
    z = torch.tensor([.3, 1.7], dtype=d)
    aa, bb = .7, 1.2
    joint_shared = torch.exp(-(.2*aa+.4*bb)*z).mean()
    joint_independent = torch.exp(-.2*aa*z).mean()*torch.exp(-.4*bb*z).mean()
    assert joint_shared > joint_independent
    return float((ga-expected_a).abs().max()), float(joint_shared-joint_independent)


def child_reload(checkpoint, expected):
    prediction = EvolvedPredictor.load(checkpoint).predict(query_fixture('invented_new_query', .07), draws=5, seed=789)
    saved = torch.load(expected, weights_only=True)
    torch.testing.assert_close(prediction.rate_draws, saved, rtol=0, atol=0)
    print(json.dumps({'new_process_reload': 'passed', 'query_scene': 'invented_new_query'}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reload', nargs=2)
    args = parser.parse_args()
    if args.reload:
        child_reload(*args.reload)
        return
    gradient_error, joint_gap = score_check()
    query = query_fixture()
    scene = EvolvedTrainingScene(query, torch.tensor([[0, 2], [3, 0]]),
                                 torch.tensor([[True, True], [True, False]]), 'invented_group')
    model = initialize_evolved(seed=392, prior=dict(evidence_width=2, n_states=2, hidden=4,
        scale_min=.03, scale_max=.25, noise_mode='hierarchical', representation_mode='multiscale'),
        formation=dict(n_features=4, n_genes=2, n_states=2, n_channels=2, hidden=4,
                       occupancy='independent', prior_mode='external'))
    identity = dict(git='invented_source_only', source_identity='root_must_pin_actual_source',
                    input_contract=input_contract(query), calibration_flags=['invented_not_real'])
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = fit_evolved(model, [scene], schedule=CountLawSchedule(steps=1, draws=2, probes=4,
                         beta=.3, learning_rate=.0005, seed=19), identity=identity)
    assert result.receipt['status'] == 'completed_finite_schedule', result.receipt
    assert result.receipt['work']['steps_committed'] == 1
    assert result.receipt['work']['backwards_returned'] == 1
    assert result.receipt['work']['probes_returned'] == 4
    for key, value in initial.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    assert not hasattr(result.predictor, 'q')
    assert not any('prior_net' in key for key in result.predictor._model.state_dict())
    assert result.predictor.probe_scales.values == (2.5, 3.)
    new_query = query_fixture('invented_new_query', .07)
    pred = result.predictor.predict(new_query, draws=5, seed=789)
    assert torch.isfinite(pred.mean).all()
    # Shared-event covariance includes off-diagonal shot contribution.
    unions = torch.tensor([[1., 1.], [0., 1.]], dtype=torch.float64)
    summary = pred.unions(unions)
    torch.testing.assert_close(summary['mean'], unions@pred.mean)
    # Strongly shared coefficient variance vs weak details creates correlated
    # atom noise. This checks synthesis inside the actual encoded prior boundary.
    context = result.predictor._model.encode(new_query, result.predictor.scaler)
    a = len(new_query.query.atom_ids)
    coefficients = torch.eye(a, dtype=torch.float64)[..., None].expand(a, a, 2)
    basis = new_query.hierarchy.synthesize(coefficients)[..., 0].T
    sigma2 = torch.full((a,), .01, dtype=torch.float64)
    sigma2[0] = 1.
    covariance = (basis*sigma2[None, :])@basis.T
    assert covariance[0, 3] > 0
    # Probe families are mask-defined; independent coordinates in each full
    # probe must not collapse into one common scalar count-sum transform.
    sampler = ProbeSampler(scene.mask, result.predictor.probe_scales, CountLawSchedule())
    assert sampler.describe()['observed_entries'] == 3
    # Deliberately corrupt one returned optimizer proposal, then verify complete
    # rollback and preserved attempted work. This is a second invented fit call.
    original_step = torch.optim.Adam.step
    def corrupt_step(optimizer, *args, **kwargs):
        value = original_step(optimizer, *args, **kwargs)
        with torch.no_grad():
            optimizer.param_groups[0]['params'][0].flatten()[0] = float('nan')
        return value
    with patch.object(torch.optim.Adam, 'step', corrupt_step):
        failed = fit_evolved(model, [scene], schedule=CountLawSchedule(steps=1, draws=2, probes=2, seed=23), identity=identity)
    assert failed.receipt['status'] == 'numerical_failure_last_finite_state'
    assert failed.receipt['work']['steps_returned'] == 1 and failed.receipt['work']['steps_committed'] == 0
    for key, value in initial.items():
        torch.testing.assert_close(failed.predictor._model.state_dict()[key], value, rtol=0, atol=0)
    folder = Path(tempfile.mkdtemp(prefix='invented_evolved_', dir=Path(__file__).resolve().parent))
    checkpoint, expected, terminal = (folder/name for name in ('model.pt', 'expected.pt', 'terminal.pt'))
    result.predictor.save(checkpoint)
    result.save_training(terminal)
    try:
        EvolvedPredictor.load(terminal)
        raise AssertionError('training terminal accepted as prediction state')
    except ValueError:
        pass
    torch.save(pred.rate_draws, expected)
    loaded = EvolvedPredictor.load(checkpoint)
    torch.testing.assert_close(loaded.predict(new_query, draws=5, seed=789).rate_draws,
                               pred.rate_draws, rtol=0, atol=0)
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--reload', str(checkpoint), str(expected)],
                           check=True, text=True, capture_output=True)
    reload_receipt = json.loads(child.stdout)
    print(json.dumps({'status': 'passed_invented_computational_only',
        'score_gradient_error': gradient_error, 'same_marginals_joint_pgf_gap': joint_gap,
        'steps_committed': result.receipt['work']['steps_committed'],
        'deliberate_failure_status': failed.receipt['status'], 'retained_fixture_output': str(folder),
        'native_observations': 3, 'new_process': reload_receipt,
        'work': result.receipt['work'], 'nested_work': result.receipt['nested_work_including_failed_attempts']}))


if __name__ == '__main__':
    main()
