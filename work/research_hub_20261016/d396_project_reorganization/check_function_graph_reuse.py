"""AUTHORED/UNEXECUTED: bounded actual F/Q K0/K4 adjoint-lifecycle question.

Invoke run_check(output=NEW_DIRECTORY) only after root collective source freeze.
Four tiny invented complete scenes, two actual optimizer updates for each arm;
no real prefixes/counts/weights, resource admission or scientific efficacy claim.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import copy
import importlib.util
import json
import pickle
from pathlib import Path
from unittest.mock import patch


def run_check(*, output):
    import torch
    import virtualst.native_image_learning.function_fit as ff
    from virtualst.native_image_learning.evidence import EvidenceScaler
    from virtualst.native_image_learning.shared_function import initialize_shared_function
    from virtualst.native_image_learning.quadratic_function import initialize_quadratic_function
    root = Path(__file__).resolve().parents[3]
    fixture_path = root/'work/research_hub_20261016/paradigm_evolution_20261026/check_shared_function.py'
    spec = importlib.util.spec_from_file_location('function_graph_reuse_invented_fixtures', fixture_path)
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = dict(source_id='INVENTED_GRAPH_REUSE', input_admission_id='invented_fixture_only',
                  calibration_flags=['NO_REAL_DATA_OR_EFFICACY'], observation_contract=fixtures.OBSERVATION)
    tol = dict(rtol=2e-7, atol=2e-9)  # same existing mathematical-check tolerances

    def scenes_new():
        original = fixtures.training_fixture()
        scenes = []
        for i in range(4):
            evidence = fixtures.evidence_fixture(f'graph_scene_{i}', shift=.07*i)
            ref = original[i % 2]
            scenes.append(ff.FunctionTrainingScene(evidence, ref.counts, ref.observed, f'group_{i}',
                ref.gene_ids, evidence.geometry.native_ids, fixtures.OBSERVATION))
        return scenes

    def model_new(family):
        config = copy.deepcopy(fixtures.model_fixture().config)
        config.update(include_coordinates=True, include_domain_size=True, include_full_summary=True)
        if family == 'Q':
            config.pop('covariance_mode')
            config.pop('cholesky_floor')
        factory = initialize_shared_function if family == 'F' else initialize_quadratic_function
        return factory(seed=1701, **config).eval()

    def close(a, b, name='value'):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, **tol, msg=name)
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), name
            for k in a:
                close(a[k], b[k], name+'.'+str(k))
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b), name
            for i, (x,y) in enumerate(zip(a,b)):
                close(x,y,name+'.'+str(i))
        elif isinstance(a, float):
            torch.testing.assert_close(torch.tensor(a,dtype=torch.float64),torch.tensor(b,dtype=torch.float64),**tol,msg=name)
        else:
            assert a == b, name

    def assert_no_graph(value):
        if isinstance(value, ff.AcceptedEncoderGraphs) or isinstance(value, ff.FunctionFeatureCache):
            raise AssertionError('volatile feature graph escaped into persisted state')
        if isinstance(value, torch.Tensor):
            assert value.grad_fn is None and not value.requires_grad
        elif isinstance(value, dict):
            for item in value.values():
                assert_no_graph(item)
        elif isinstance(value, (tuple,list)):
            for item in value:
                assert_no_graph(item)

    fits, gradients, caches_seen = {}, {}, {}
    real_stream, real_evaluate = ff._stream_gradient, ff._evaluate_no_grad
    for family in ('F','Q'):
        for k in (0,4):
            recorded, caches = [], []
            def stream(*args, **kwargs):
                result = real_stream(*args, **kwargs)
                recorded.append({n:p.grad.detach().clone() for n,p in args[0].named_parameters()})
                return result
            def evaluate(*args, **kwargs):
                returned = real_evaluate(*args, **kwargs)
                caches.append(returned[2])
                return returned
            schedule = ff.FunctionSchedule(steps=2, eta=.03, normalization='identity', seed=91,
                mean_form='moments' if family == 'F' else 'quadratic', max_retained_encoder_scenes=k)
            with patch.object(ff,'_stream_gradient',stream), patch.object(ff,'_evaluate_no_grad',evaluate):
                fitted = ff.fit_function(model_new(family), scenes_new(), schedule=schedule, source_identity=source)
            assert fitted.receipt['status'] == 'completed_finite_schedule', fitted.receipt['failure']
            assert fitted.receipt['work']['steps_committed'] == 2 and len(recorded) == 2
            assert len(caches) == 3 and caches[0].encoder_graphs is None and caches[-1].encoder_graphs is None
            if k:
                graph = caches[1].encoder_graphs
                assert graph.consumed_scenes == [0,1,2,3] and all(x is None for x in graph.roots)
                assert fitted.receipt['work']['retained_encoder_graphs_created'] == 4
                assert fitted.receipt['work']['retained_encoder_graphs_consumed'] == 4
                assert fitted.receipt['work']['retained_encoder_graph_peak_scenes'] == 4
                assert fitted.receipt['work']['encoder_replay_scene_forwards'] == 4
            else:
                assert fitted.receipt['work']['retained_encoder_graphs_created'] == 0
                assert fitted.receipt['work']['encoder_replay_scene_forwards'] == 8
            fits[(family,k)], gradients[(family,k)], caches_seen[(family,k)] = fitted, recorded, caches
            assert_no_graph(fitted.training_state)
        a, b = fits[(family,0)], fits[(family,4)]
        close(gradients[(family,0)], gradients[(family,4)], family+'.every_named_gradient_two_updates')
        close(a.training_state['model_state'], b.training_state['model_state'], family+'.updated_parameters')
        close(a.training_state['optimizer'], b.training_state['optimizer'], family+'.optimizer')
        for i in range(2):
            close(a.receipt['history'][i]['before'],b.receipt['history'][i]['before'],family+'.before')
            close(a.receipt['history'][i]['accepted_state'],b.receipt['history'][i]['accepted_state'],family+'.accepted_postobjective')
        query = fixtures.evidence_fixture('graph_new_query', shift=.19)
        close(a.predictor.predict(query).mean,b.predictor.predict(query).mean,family+'.new_query')
        path = out/(family+'_predictor.pt')
        b.predictor.save(path)
        b.save_training(out/(family+'_training.pt'))
        loaded = ff.FunctionPredictor.load(path)
        close(loaded.predict(query).mean,b.predictor.predict(query).mean,family+'.saved_new_query')

    # Low-level repeated-anchor rows need additive covectors even though the
    # production fit admission requires unique anchor identities. Reconstruct a
    # separate full graph with repeated rows; do not reuse the streamed scatter.
    for family in ('F','Q'):
        scenes, streamed = scenes_new(), model_new(family)
        groups,_ = ff._group_counts(scenes)
        scaler = EvidenceScaler.identity([s.evidence for s in scenes],
            fit_scene_ids=tuple(s.evidence.identity.scene_id for s in scenes),scaler_id='invented_repeated',
            fit_group_ids=tuple(groups))
        refs = ((scenes[0].evidence.identity.scene_id,scenes[0].native_ids[0]),)*2 + ((scenes[1].evidence.identity.scene_id,scenes[1].native_ids[1]),)
        schedule = ff.FunctionSchedule(steps=1,eta=.03,normalization='identity',
            mean_form='moments' if family == 'F' else 'quadratic',max_retained_encoder_scenes=4)
        full = copy.deepcopy(streamed)
        work = defaultdict(int)
        cache = ff._evaluate_no_grad(streamed,scenes,refs,scaler,groups,schedule,work,lambda:False,retain_encoder_graphs=True)[2]
        try:
            pickle.dumps(cache.encoder_graphs)
        except TypeError:
            pass
        else:
            raise AssertionError('live encoder graph serialization admitted')
        real_stream(streamed,scenes,refs,scaler,groups,schedule,work,lambda:False,feature_cache=cache)
        assert cache.encoder_graphs.status == 'CONSUMED'
        contexts = [full.encoder(s.evidence,scaler) for s in scenes]
        features = [full.features(c) for c in contexts]
        anchors = torch.stack((features[0][0],features[0][0],features[1][1]))
        basis = full.prepare_basis(anchors)
        terms = []
        for scene, context in zip(scenes,contexts):
            mean = full.moments(context,basis).native_mean if family == 'F' else full.quadratic_mean(context,basis)
            terms.append(.5*(mean[scene.observed]-scene.counts[scene.observed]).square().sum()/(len(groups)*groups[scene.group_id]))
        regularizer,_,_ = ff._regularizer(full,schedule)
        (torch.stack(terms).sum()+regularizer).backward()
        close({n:p.grad for n,p in streamed.named_parameters()}, {n:p.grad for n,p in full.named_parameters()},family+'.repeated_anchor_direct_full_graph')
        try:
            real_stream(streamed,scenes,refs,scaler,groups,schedule,work,lambda:False,feature_cache=cache)
        except ValueError as exc:
            assert 'consumed' in str(exc)
        else:
            raise AssertionError('consumed feature tape reused')

    # Every rejected semantic mutation must drop all roots before returning.
    mutations = ('parameter','buffer','config','scaler','input','mode','RNG','dispatch','feature','forward_hook','forward_override')
    for name in mutations:
        with torch.random.fork_rng(devices=[]):
            model, scenes = model_new('F'), scenes_new()
            groups,_ = ff._group_counts(scenes)
            scaler = EvidenceScaler.identity([s.evidence for s in scenes],
                fit_scene_ids=tuple(s.evidence.identity.scene_id for s in scenes),scaler_id='invented_guard',fit_group_ids=tuple(groups))
            refs = tuple((scenes[i].evidence.identity.scene_id,scenes[i].native_ids[0]) for i in range(3))
            schedule = ff.FunctionSchedule(steps=1,max_retained_encoder_scenes=4)
            work = defaultdict(int)
            cache = ff._evaluate_no_grad(model,scenes,refs,scaler,groups,schedule,work,lambda:False,retain_encoder_graphs=True)[2]
            old_determinism = torch.are_deterministic_algorithms_enabled()
            old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
            with torch.no_grad():
                if name == 'parameter': next(model.parameters()).add_(.001)
                if name == 'buffer':
                    buffer = next(model.buffers()); buffer.copy_(buffer.clone())
                if name == 'input': scenes[0].evidence.values[0,0,0].add_(.001)
                if name == 'feature': cache.features[0][0,0].add_(.001)
            if name == 'config': model.config['invented_changed_guard'] = True
            if name == 'scaler': scaler = replace(scaler,scaler_id='changed_scaler')
            if name == 'mode': model.train()
            if name == 'forward_hook': model.encoder.register_forward_hook(lambda module, args, output: output)
            if name == 'forward_override':
                original_forward = model.encoder.forward
                model.encoder.forward = lambda *args, **kwargs: original_forward(*args, **kwargs)
            if name == 'RNG': torch.rand(1)
            if name == 'dispatch': torch.use_deterministic_algorithms(not old_determinism)
            try:
                try:
                    real_stream(model,scenes,refs,scaler,groups,schedule,work,lambda:False,feature_cache=cache)
                except ValueError:
                    assert cache.encoder_graphs.status == 'INVALID'
                    assert all(r is None for r in cache.encoder_graphs.roots)
                else:
                    raise AssertionError('stale semantic cache admitted: '+name)
            finally:
                torch.use_deterministic_algorithms(old_determinism,warn_only=old_warn)

    # Fail after a proposed postobjective has returned live roots and BEFORE its
    # snapshot/commit. The actual fitter must invalidate them before rollback.
    for family in ('F','Q'):
        counters, observed = {'pins':0}, []
        real_pins = ff._source_pins
        def fail_before_snapshot():
            counters['pins'] += 1
            value = real_pins()
            if counters['pins'] == 3:
                raise ValueError('invented candidate snapshot guard failure')
            return value
        def observe(*args,**kwargs):
            result = real_evaluate(*args,**kwargs)
            observed.append(result[2])
            return result
        with patch.object(ff,'_source_pins',fail_before_snapshot),patch.object(ff,'_evaluate_no_grad',observe):
            failed = ff.fit_function(model_new(family),scenes_new(),source_identity=source,
                schedule=ff.FunctionSchedule(steps=2,mean_form='moments' if family == 'F' else 'quadratic',max_retained_encoder_scenes=4))
        assert failed.receipt['status'] == 'numerical_failure_last_finite_state'
        assert failed.receipt['work']['steps_returned'] == 1 and failed.receipt['work']['steps_committed'] == 0
        close(failed.receipt['initial_objective'],failed.receipt['terminal_accepted_objective'],'rollback_initial_objective')
        assert failed.training_state['optimizer']['state'] == {}
        assert observed[1].encoder_graphs.status == 'INVALID'
        assert all(r is None for r in observed[1].encoder_graphs.roots)
        assert failed.receipt['work']['retained_encoder_graphs_invalidated'] == 4
        assert_no_graph(failed.training_state)
    receipt = dict(status='INVENTED_FUNCTION_GRAPH_REUSE_INTERFACE_CHECK_COMPLETE',
        families=['F','Q'],retention_values=[0,4],updates_each=2,actual_successful_fit_calls=4,
        deliberately_failed_fit_calls=2,all_named_gradients=True,objective_and_optimizer_equivalence=True,
        repeated_anchor_direct_full_graph=True,stale_guards=list(mutations),consumed_rejection=True,
        rollback_before_snapshot=True,no_live_graph_serialization=True,rtol=tol['rtol'],atol=tol['atol'],
        limitations='Invented CPUfloat64 small-adapter calculation only; proper-tail mixed-precision/resource measurement separate; no efficacy claim')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt
