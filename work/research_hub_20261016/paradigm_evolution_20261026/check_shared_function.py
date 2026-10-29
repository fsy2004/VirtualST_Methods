"""AUTHORED ONLY: one tiny F-family math/streaming/persistence checker.

Root may execute after all relevant writers freeze. Invented tensors only; this
does not validate scientific efficacy, real cache admission or the20percent goal.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from virtualst.native_image_learning.evidence import (SceneGeometry, SceneEvidence,
    EvidenceIdentity, EvidenceScaler)
from virtualst.native_image_learning.shared_function import initialize_shared_function
from virtualst.native_image_learning.quadratic_function import QuadraticKernelModel, initialize_quadratic_function
from virtualst.native_image_learning.function_fit import (FunctionTrainingScene,
    FunctionSchedule, FunctionPredictor, fit_function, _stream_gradient,
    _group_counts, _fit_densities, _regularizer, score_function_prediction)


OBSERVATION = {'assay_id': 'invented_assay', 'count_unit_id': 'invented_native_integer_counts',
               'capture_convention_id': 'invented_native_index_supports'}


def evidence_fixture(sid='invented_a', *, shift=0., dtype=torch.float64):
    ids = tuple(f'{sid}:n{i}' for i in range(3))
    coordinates = torch.tensor([[0., 0.], [1., .1], [2., .4]], dtype=dtype)
    geometry = SceneGeometry('native_index', ids, ids, coordinates, coordinates,
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long), torch.tensor([.8, 1.1], dtype=dtype),
        sid+':complete', sid+':native_axis', 'invented_relative_pixels')
    identity = EvidenceIdentity(sid, sid+':source', 'invented_ordered_prefix', 'invented_no_extractor',
        'none', 'invented_fixed_channels', 'all_valid', 'invented_identity_transform',
        ('invented_only_no_real_pixels',), token_layout='cls_then_row_major',
        supervision_ancestry='image_only')
    values = torch.arange(45, dtype=dtype).reshape(3, 5, 3)/37+shift
    return SceneEvidence('native_prefix', values, torch.ones((3, 5), dtype=dtype), geometry,
        identity, halo_values=values.flip(-1)+.13, halo_valid=torch.ones((3, 5), dtype=dtype), grid_shape=(2, 2))


def training_fixture(dtype=torch.float64):
    a, b = evidence_fixture(dtype=dtype), evidence_fixture('invented_b', shift=.21, dtype=dtype)
    genes = ('g0', 'g1')
    y0 = torch.tensor([[1, 0], [0, 2], [3, 0]], dtype=torch.long)
    y1 = torch.tensor([[0, 1], [2, 0], [1, 4]], dtype=torch.long)
    mask0 = torch.tensor([[True, True], [True, True], [True, False]])
    mask1 = torch.ones_like(y1, dtype=torch.bool)
    return [FunctionTrainingScene(a, y0, mask0, 'group_a', genes, a.geometry.native_ids, OBSERVATION),
            FunctionTrainingScene(b, y1, mask1, 'group_b', genes, b.geometry.native_ids, OBSERVATION)]


def model_fixture(encoder_dtype='float64'):
    return initialize_shared_function(seed=394, encoder=dict(mode='native_prefix', input_width=3,
        hidden=4, heads=1, local_layers=1, context_layers=1, pooled_grid=2, use_halo=True,
        unit_batch_size=2, checkpoint_local=True, input_staging=True),
        n_genes=2, n_functions=2, n_inducing=3, encoder_dtype=encoder_dtype, kernel_dtype='float64',
        max_kernel_entries=10000, max_source_gene_values=10000).eval()


def quadratic_fixture(encoder_dtype='float64'):
    config = copy.deepcopy(model_fixture(encoder_dtype).config)
    config.pop('covariance_mode')
    config.pop('cholesky_floor')
    return initialize_quadratic_function(seed=394, **config).eval()


def math_and_streaming_check():
    scenes = training_fixture()
    scaler = EvidenceScaler.fit([s.evidence for s in scenes],
        fit_scene_ids=tuple(s.evidence.identity.scene_id for s in scenes),
        fit_group_ids=('group_a', 'group_b'), scaler_id='invented_only')
    groups, _ = _group_counts(scenes)
    refs = (('invented_a', 'invented_a:n0'), ('invented_b', 'invented_b:n1'), ('invented_a', 'invented_a:n2'))
    model = model_fixture()
    density, _ = _fit_densities(scenes, groups, 1e-6, geometry_dtype=torch.float64)
    model.initialize_native(density, mean_perturbation=.03, generator=torch.Generator().manual_seed(12))
    errors = {}
    for objective in ('native', 'count_bound'):
        schedule = FunctionSchedule(steps=1, objective=objective, eta=.03)
        streamed, full = copy.deepcopy(model), copy.deepcopy(model)
        streamed.zero_grad(set_to_none=True)
        _stream_gradient(streamed, scenes, refs, scaler, groups, schedule, defaultdict(int), lambda: False)
        contexts = [full.encoder(s.evidence, scaler) for s in scenes]
        anchors = full.gather_anchors(contexts, refs)
        basis = full.prepare_basis(anchors)
        pieces = []
        for scene, context in zip(scenes, contexts):
            moments = full.moments(context, basis)
            if objective == 'native':
                pieces.append(.5*(moments.native_mean[scene.observed]-scene.counts[scene.observed]).square().sum()
                              /(len(groups)*groups[scene.group_id]))
            else:
                pieces.append(full.count_bound(moments, context, scene.counts, scene.observed)
                              *(sum(groups.values())/len(groups))/groups[scene.group_id])
        regularizer, _, _ = _regularizer(full, schedule)
        (torch.stack(pieces).sum()+regularizer).backward()
        maximum = 0.
        for (name, p), (other_name, reference) in zip(streamed.named_parameters(), full.named_parameters()):
            assert name == other_name and p.grad is not None and reference.grad is not None, name
            torch.testing.assert_close(p.grad, reference.grad, rtol=2e-7, atol=2e-9, msg=name)
            maximum = max(maximum, float((p.grad-reference.grad).abs().max()))
        errors[objective] = maximum

    # Full mean and its exact constrained-quadratic expression, including all
    # covariance and encoder/inducing-location gradient paths.
    model.zero_grad(set_to_none=True)
    contexts = [model.encoder(s.evidence, scaler) for s in scenes]
    anchors = model.gather_anchors(contexts, refs)
    basis = model.prepare_basis(anchors)
    mean = model.moments(contexts[0], basis).native_mean
    quadratic = model.quadratic_mean(contexts[0], basis)
    torch.testing.assert_close(mean, quadratic, rtol=1e-10, atol=1e-11)
    params = list(model.parameters())
    gm = torch.autograd.grad(mean.square().sum(), params, retain_graph=True)
    gq = torch.autograd.grad(quadratic.square().sum(), params)
    for a, b in zip(gm, gq):
        torch.testing.assert_close(a, b, rtol=2e-7, atol=2e-9)
    errors['quadratic_mean'] = float((mean-quadratic).abs().max())
    errors['quadratic_gradient'] = max(float((a-b).abs().max()) for a, b in zip(gm, gq))
    # Updating the encoder invalidates a previously encoded context/basis.
    with torch.no_grad():
        next(model.encoder.parameters()).add_(.001)
    try:
        model.moments(contexts[0], basis)
        raise AssertionError('stale encoder/anchor state accepted')
    except ValueError:
        pass
    return errors


def measure_adapter_check():
    d = torch.float64
    ids, native = ('a0', 'a1', 'a2'), ('i0', 'i1')
    coordinates = torch.tensor([[0., 0.], [1., 0.], [2., 0.]], dtype=d)
    area = torch.tensor([.5, 1., 1.5], dtype=d)
    capture = torch.tensor([[.7, .2, 0.], [0., .3, .6]], dtype=d).to_sparse().coalesce()
    geometry = SceneGeometry('microdomain', ids, native, coordinates, coordinates[[0, 2]],
        torch.tensor([[0, 1], [1, 2]]), torch.ones(2, dtype=d), 'invented_microdomain_full',
        'invented_declared_C0', 'invented_pixels', areas=area, capture=capture, reference_area_px2=1.)
    identity = EvidenceIdentity('measure_scene', 'measure_source', 'invented_ordered_tokens', 'none', 'none',
        'identity_channels', 'all_valid', 'identity', ('invented_only',), supervision_ancestry='image_only')
    values = torch.arange(24, dtype=d).reshape(3, 4, 2)/31
    positions = torch.tensor([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]], dtype=d)
    scene = SceneEvidence('ordered_tokens', values, torch.ones((3, 4), dtype=d), geometry, identity, positions=positions)
    scaler = EvidenceScaler.identity([scene], fit_scene_ids=('measure_scene',), scaler_id='invented_measure')
    model = initialize_shared_function(seed=71, encoder=dict(mode='ordered_tokens', input_width=2,
        hidden=4, heads=1, local_layers=1, context_layers=1, unit_batch_size=2), n_genes=2,
        n_functions=2, n_inducing=2, observation_mode='measure', encoder_dtype='float64', kernel_dtype='float64').eval()
    context = model.encoder(scene, scaler)
    anchors = model.gather_anchors([context], (('measure_scene', 'a0'), ('measure_scene', 'a2')))
    moment = model.moments(context, model.prepare_basis(anchors))
    reference = torch.sparse.mm(capture, area[:, None]*(moment.log_mean+.5*moment.log_variance).exp())
    torch.testing.assert_close(moment.native_mean, reference, rtol=1e-12, atol=1e-12)
    return float((moment.native_mean-reference).abs().max())


def independent_quadratic_check():
    scenes = training_fixture()
    scaler = EvidenceScaler.identity([s.evidence for s in scenes],
        fit_scene_ids=tuple(s.evidence.identity.scene_id for s in scenes),
        fit_group_ids=('group_a', 'group_b'), scaler_id='invented_quadratic')
    refs = (('invented_a', 'invented_a:n0'), ('invented_b', 'invented_b:n1'), ('invented_a', 'invented_a:n2'))
    gaussian, quadratic = model_fixture(), quadratic_fixture()
    with torch.no_grad():
        gaussian.global_mean.fill_(.07)
        gaussian.global_cholesky_raw[:, ~gaussian.tri_diagonal] = .08
    quadratic.copy_gaussian_mean_for_identity(gaussian)
    cg = [gaussian.encoder(s.evidence, scaler) for s in scenes]
    cq = [quadratic.encoder(s.evidence, scaler) for s in scenes]
    bg = gaussian.prepare_basis(gaussian.gather_anchors(cg, refs))
    bq = quadratic.prepare_basis(quadratic.gather_anchors(cq, refs))
    mg, mq = gaussian.moments(cg[0], bg).native_mean, quadratic.quadratic_mean(cq[0], bq)
    torch.testing.assert_close(mg, mq, rtol=1e-10, atol=1e-11)
    converted_error = float((mg-mq).abs().max())
    # An actual Q family can leave the Gaussian constraint Q > -.5 I.
    with torch.no_grad():
        quadratic.quadratic_packed.zero_()
        quadratic.quadratic_packed[:, quadratic.tri_diagonal] = -1.
    assert bool((torch.linalg.eigvalsh(quadratic.quadratic_matrix()) < -.5).all())
    try:
        quadratic.global_kl()
        raise AssertionError('indefinite Q mislabeled a Gaussian posterior')
    except ValueError:
        pass
    groups, _ = _group_counts(scenes)
    schedule = FunctionSchedule(steps=1, mean_form='quadratic', eta=.03)
    streamed, full = copy.deepcopy(quadratic), copy.deepcopy(quadratic)
    _stream_gradient(streamed, scenes, refs, scaler, groups, schedule, defaultdict(int), lambda: False)
    contexts = [full.encoder(s.evidence, scaler) for s in scenes]
    basis = full.prepare_basis(full.gather_anchors(contexts, refs))
    parts = []
    for scene, context in zip(scenes, contexts):
        mean = full.quadratic_mean(context, basis)
        parts.append(.5*(mean[scene.observed]-scene.counts[scene.observed]).square().sum()
                     /(len(groups)*groups[scene.group_id]))
    penalty, info, _ = _regularizer(full, schedule)
    assert info['kind'] == 'quadratic_coefficient_ridge'
    (torch.stack(parts).sum()+penalty).backward()
    error = 0.
    for (name, a), (_, b) in zip(streamed.named_parameters(), full.named_parameters()):
        assert a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-7, atol=2e-9, msg=name)
        error = max(error, float((a.grad-b.grad).abs().max()))
    return {'converted_mean_identity_error': converted_error,
            'indefinite_Q_streamed_gradient_error': error}


def child_reload(checkpoint, expected):
    predictor = FunctionPredictor.load(checkpoint)
    query = evidence_fixture('new_query', shift=.17, dtype=torch.float32)
    result = predictor.predict(query)
    truth = torch.load(expected, weights_only=True)
    torch.testing.assert_close(result.mean.cpu(), truth, rtol=0, atol=0)
    print(json.dumps({'fresh_process_new_query': 'passed', 'mean_dtype': str(result.mean.dtype),
                      'actual_model_family': result.model_family}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reload', nargs=2)
    args = parser.parse_args()
    if args.reload:
        child_reload(*args.reload)
        return
    math_result = math_and_streaming_check()
    measure_error = measure_adapter_check()
    quadratic_math = independent_quadratic_check()
    scenes, model = training_fixture(torch.float32), model_fixture('float32')
    caller = {k: v.detach().clone() for k, v in model.state_dict().items()}
    source = {'source_id': 'invented_source_pinned_by_fitter', 'input_admission_id': 'invented_tensors_only',
              'calibration_flags': ['not_real_data_or_assay'], 'observation_contract': OBSERVATION}
    schedule = FunctionSchedule(steps=1, learning_rate=.0005, eta=.02, seed=17)
    fitted = fit_function(model, scenes, schedule=schedule, source_identity=source)
    assert fitted.receipt['status'] == 'completed_finite_schedule', fitted.receipt
    assert fitted.receipt['work']['steps_committed'] == 1
    assert fitted.receipt['terminal_accepted_objective'] == fitted.receipt['history'][-1]['accepted_state']
    assert fitted.predictor.model_fingerprint == fitted.receipt['terminal_accepted_model_fingerprint']
    for name, value in caller.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    new_query = evidence_fixture('new_query', shift=.17, dtype=torch.float32)
    result = fitted.predictor.predict(new_query)
    assert result.mean.dtype == torch.float64 and new_query.values.dtype == torch.float32
    torch.testing.assert_close(result.mean, fitted.predictor.predict(new_query, mean_form='quadratic_equivalent').mean,
                               rtol=1e-9, atol=1e-10)
    subset = (new_query.geometry.native_ids[2], new_query.geometry.native_ids[0])
    torch.testing.assert_close(fitted.predictor.predict(new_query, native_ids=subset).mean, result.mean[[2, 0]], rtol=0, atol=0)
    try:
        fitted.predictor.predict(new_query, requested_contract={**OBSERVATION, 'count_unit_id': 'different_unit'})
        raise AssertionError('incompatible requested observation unit accepted')
    except ValueError:
        pass
    fitting_prediction = fitted.predictor.predict(scenes[0].evidence)
    scoring_args = dict(scene_id=scenes[0].evidence.identity.scene_id, native_ids=scenes[0].native_ids,
        gene_ids=scenes[0].gene_ids, full_domain_id=scenes[0].evidence.geometry.full_domain_id,
        canonical_C0_id=scenes[0].evidence.geometry.canonical_C0_id)
    score = score_function_prediction(fitting_prediction, scenes[0].counts, scenes[0].observed,
        observation_contract=OBSERVATION, **scoring_args)
    assert score['observed_entries'] == 5
    try:
        score_function_prediction(fitting_prediction, scenes[0].counts, scenes[0].observed,
            observation_contract={**OBSERVATION, 'assay_id': 'different_assay'}, **scoring_args)
        raise AssertionError('incompatible scoring assay accepted')
    except ValueError:
        pass

    original_step = torch.optim.Adam.step
    def corrupt(optimizer, *a, **kw):
        returned = original_step(optimizer, *a, **kw)
        with torch.no_grad():
            optimizer.param_groups[0]['params'][0].flatten()[0] = float('nan')
        return returned
    with patch.object(torch.optim.Adam, 'step', corrupt):
        failed = fit_function(model, scenes, schedule=schedule, source_identity=source)
    assert failed.receipt['status'] == 'numerical_failure_last_finite_state'
    assert failed.receipt['work']['steps_returned'] == 1 and failed.receipt['work']['steps_committed'] == 0
    assert failed.receipt['initial_objective'] == failed.receipt['terminal_accepted_objective']
    assert failed.training_state['optimizer']['state'] == {}
    assert failed.predictor.model_fingerprint == failed.receipt['terminal_accepted_model_fingerprint']
    assert all(torch.isfinite(x).all() for x in failed.predictor._model.state_dict().values())

    folder = Path(tempfile.mkdtemp(prefix='invented_function_', dir=Path(__file__).resolve().parent))
    checkpoint, terminal, expected = (folder/name for name in ('model.pt', 'training.pt', 'expected.pt'))
    fitted.predictor.save(checkpoint)
    fitted.save_training(terminal)
    try:
        FunctionPredictor.load(terminal)
        raise AssertionError('training terminal accepted as deployment state')
    except ValueError:
        pass
    torch.save(result.mean.cpu(), expected)
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--reload', str(checkpoint), str(expected)],
                           capture_output=True, text=True, check=True)
    # Third finite invocation: a separately fitted independent Q estimator.
    qfit = fit_function(quadratic_fixture('float32'), scenes,
        schedule=FunctionSchedule(steps=1, mean_form='quadratic', learning_rate=.0005, eta=.02, seed=17),
        source_identity=source)
    assert qfit.receipt['status'] == 'completed_finite_schedule', qfit.receipt
    assert type(qfit.predictor._model) is QuadraticKernelModel
    assert qfit.receipt['terminal_accepted_objective']['global_kl'] is None
    assert qfit.receipt['terminal_accepted_objective']['regularizer']['kind'] == 'quadratic_coefficient_ridge'
    qresult = qfit.predictor.predict(new_query)
    qcheckpoint, qexpected = folder/'quadratic_model.pt', folder/'quadratic_expected.pt'
    qfit.predictor.save(qcheckpoint)
    torch.save(qresult.mean.cpu(), qexpected)
    qchild = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--reload', str(qcheckpoint), str(qexpected)],
                            capture_output=True, text=True, check=True)
    print(json.dumps({'status': 'passed_invented_computation_only', 'math': math_result,
        'measure_adapter_error': measure_error, 'finite_fit_commits': fitted.receipt['work']['steps_committed'],
        'independent_quadratic_math': quadratic_math, 'quadratic_fit_commits': qfit.receipt['work']['steps_committed'],
        'deliberate_failure': failed.receipt['status'], 'reload': json.loads(child.stdout),
        'quadratic_reload': json.loads(qchild.stdout),
        'retained_fixture_path': str(folder), 'work': fitted.receipt['work'],
        'nested_work': fitted.receipt['nested_work_including_failed_attempts']}))


if __name__ == '__main__':
    main()
