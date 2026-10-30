"""Invented mathematical fixtures; no real-data efficacy or pilot release."""
import unittest

import torch

from virtualst.native_image_learning.amplitude_calibration import (
    calibrate_statistics, eligible_scene_weights, native_statistics,
    normalized_amplitude, query_amplitude, replay_calibration,
)
from virtualst.native_image_learning.profile_fit import coordinate_solve


class AmplitudeCalibrationTests(unittest.TestCase):
    def test_global_replay_matches_dense_shared_parameter_derivative(self):
        torch.manual_seed(1029)
        p = torch.nn.Parameter(torch.randn(22, dtype=torch.float64) * .1)
        y = [torch.tensor([[1., 2.], [3., 1.], [2., 4.]], dtype=torch.float64) + d for d in range(3)]
        masks = [torch.ones((3, 2), dtype=torch.bool) for _ in range(3)]
        masks[1][0, 1] = False
        y[1][0, 1] = 0
        weights = eligible_scene_weights(torch.ones((3, 2), dtype=torch.bool), ('A', 'A', 'B'))
        def values(d):
            q = (p[:6].reshape(3, 2) * (d+1) + torch.arange(6, dtype=p.dtype).reshape(3, 2)*.07).softmax(0)
            v = 3*(p[6:8] * (d+.8)).softmax(0)
            ell = p[8:10] * (d-1) + p[0]*p[10:12]*(d+.5)
            return q, v, ell
        def scene(d):
            q, v, ell = values(d)
            return native_statistics(q, v, ell, y[d], masks[d], .05 if d < 2 else .1)
        initial = torch.zeros((2, 2), dtype=p.dtype)
        for mode in ('coefficient', 'design_diagonal', 'prediction_energy'):
            result, gradients = replay_calibration(scene, 3, weights, initial,
                ridge=.2, sweeps=3, parameters=[p], metric_mode=mode)
            qs, vs, ells = zip(*(values(d) for d in range(3)))
            a, _, _ = normalized_amplitude(torch.stack(ells), weights)
            design = torch.cat([qs[d][:, :, None] * vs[d][None, None, :] * a[d][None, :, None]
                                for d in range(3)])
            target = torch.cat(y)
            w = torch.cat([masks[d].to(p)*(.05 if d<2 else .1) for d in range(3)])
            gram = torch.einsum('ng,ngp,ngq->gpq', w, design, design)
            metric = (torch.eye(2, dtype=p.dtype)[None].expand_as(gram) if mode=='coefficient'
                      else gram if mode=='prediction_energy'
                      else torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1)))
            rhs = torch.einsum('ng,ngp,ng->gp', w, design, target)
            c = coordinate_solve(gram+.2*metric, rhs, initial, 3)
            mu = torch.einsum('ngp,gp->ng', design, c)
            loss = .5*(w*(mu-target).square()).sum()+.1*torch.einsum('gp,gpq,gq->', c, metric, c)
            direct = torch.autograd.grad(loss, p)[0]
            torch.testing.assert_close(result.objective, loss.detach(), atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(gradients[0], direct, atol=2e-11, rtol=2e-10)
            # Central difference tests the full finite algorithm, not just a
            # second transcription of its global-adjoint equations.
            before = p.detach().clone()
            direction = torch.linspace(-.3, .4, p.numel(), dtype=p.dtype)
            outcomes = []
            for sign in (-1, 1):
                with torch.no_grad(): p.copy_(before+sign*1e-5*direction)
                out, _ = replay_calibration(scene, 3, weights, initial,
                    ridge=.2, sweeps=3, parameters=[p], metric_mode=mode)
                outcomes.append(out.objective)
            with torch.no_grad(): p.copy_(before)
            torch.testing.assert_close((outcomes[1]-outcomes[0])/2e-5,
                (gradients[0]*direction).sum(), atol=2e-8, rtol=2e-7)

    def test_eligibility_bypass_and_saved_query_reference(self):
        eligible = torch.tensor([[1,1,0],[1,0,0],[1,0,0]], dtype=torch.bool)
        w = eligible_scene_weights(eligible, ('A','A','B'))
        torch.testing.assert_close(w[:,0], torch.tensor([.25,.25,.5],dtype=w.dtype))
        ell = torch.tensor([[.2,.7,.3],[-.4,.1,.2],[.8,-.1,.4]],dtype=torch.float64,requires_grad=True)
        a,k,bypass=normalized_amplitude(ell,w)
        self.assertEqual(bypass.tolist(),[False,True,True])
        torch.testing.assert_close(a[:,1:],torch.ones_like(a[:,1:]))
        first=query_amplitude(ell[:1],k,bypass)
        torch.testing.assert_close(first,query_amplitude(ell,k,bypass)[:1])
        shifted,k2,b2=normalized_amplitude(ell+torch.tensor([2.,3.,4.]),w)
        torch.testing.assert_close(a,shifted)
        grad=torch.autograd.grad(a.sum(),ell)[0]
        torch.testing.assert_close(grad.sum(0),torch.zeros(3,dtype=ell.dtype),atol=1e-12,rtol=0)
        torch.testing.assert_close(grad[:,1:],torch.zeros_like(grad[:,1:]))

    def test_dynamic_metric_coordinate_covariance_and_null_gene(self):
        s=torch.tensor([[.3,0],[.8,0]],dtype=torch.float64)
        t=torch.tensor([[.7,0],[1.2,0]],dtype=torch.float64)
        yy=torch.tensor([[3.,0],[4.,0]],dtype=torch.float64)
        basis=torch.tensor([[1.,2.],[2.,.7]],dtype=torch.float64)
        ell=torch.tensor([[.3,0],[-.1,0]],dtype=torch.float64)
        w=torch.tensor([[.5,0],[.5,0]],dtype=torch.float64)
        c0=torch.zeros((2,2),dtype=torch.float64)
        scale=torch.tensor([.2,3.],dtype=torch.float64)
        for mode in ('coefficient','design_diagonal'):
            r=calibrate_statistics(s,t,yy,basis,ell,w,c0,ridge=.4,sweeps=2,metric_mode=mode)
            r2=calibrate_statistics(s,t,yy,basis*scale,ell,w,c0,ridge=.4,sweeps=2,metric_mode=mode)
            if mode=='design_diagonal':
                torch.testing.assert_close(r.coefficients,r2.coefficients*scale,atol=1e-12,rtol=1e-12)
                torch.testing.assert_close(r.objective,r2.objective,atol=1e-12,rtol=1e-12)
            else:
                self.assertGreater(float((r.coefficients-r2.coefficients*scale).abs().max()),.01)
            torch.testing.assert_close(r.coefficients[1],torch.zeros(2,dtype=torch.float64))

    def test_changed_scene_replay_is_rejected(self):
        x=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
        calls=[0]
        def scene(d):
            calls[0]+=1
            return native_statistics(torch.ones((2,1),dtype=x.dtype)/2,
                (x*calls[0]).reshape(1),x.reshape(1),torch.ones((2,1),dtype=x.dtype),
                torch.ones((2,1),dtype=torch.bool),.5)
        with self.assertRaisesRegex(ValueError,'state changed'):
            replay_calibration(scene,1,torch.ones((1,1),dtype=x.dtype),
                torch.zeros((1,1),dtype=x.dtype),ridge=.1,sweeps=2,parameters=[x])

    def test_actual_contextual_and_generic_consume_global_amplitude(self):
        from dataclasses import replace
        from virtualst.native_image_learning.native_contextual import (
            prepare_native_fixture, NativeContextTrainingScene, MODEL_FAMILY, GENERIC_FAMILY)
        from virtualst.native_image_learning.native_amplitude_operation import NativeAmplitudeOperation
        from virtualst.native_image_learning.evidence import SceneGeometry, EvidenceIdentity, SceneEvidence, EvidenceScaler
        from virtualst.native_image_learning.observation import ObservationContract
        torch.set_num_threads(2)
        groups=('A','B')
        scenes=[]
        for d in range(2):
            xy=torch.tensor([[0.,0.],[1.,0.],[2.,0.]])
            geo=SceneGeometry('native_index',('0','1','2'),('0','1','2'),xy,xy,
                torch.tensor([[0,1],[1,2]]),torch.ones(2),f'D{d}',f'C{d}','fixed_invented_graph')
            identity=EvidenceIdentity(f'fit{d}',f'fiction{d}','invented_descriptor','invented',
                'none','identity','all','fixed',('invented_no_real_data',),supervision_ancestry='image_only')
            evidence=SceneEvidence('native_descriptor',torch.arange(12,dtype=torch.float32).reshape(3,4)*.1+d,
                torch.ones(3),geo,identity)
            scenes.append(NativeContextTrainingScene(evidence,
                torch.tensor([[1.,2.],[3.,1.],[2.,4.]],dtype=torch.float64)+d,
                torch.ones((3,2),dtype=torch.bool),group_id=groups[d],gene_ids=('g1','g2'),
                native_ids=('0','1','2'),observation_contract=ObservationContract('invented','raw_native','native_index_no_atoms')))
        scaler=EvidenceScaler.fit([s.evidence for s in scenes],fit_scene_ids=('fit0','fit1'),
            scaler_id='invented_amp_fit',fit_group_ids=groups)
        for family,rank in ((MODEL_FAMILY,1),(GENERIC_FAMILY,1),(MODEL_FAMILY,0)):
            config=dict(encoder=dict(mode='native_descriptor',input_width=4,hidden=4,heads=1,
                local_layers=1,context_layers=1),n_genes=2,components=1,basis_count=2,n_states=2,
                n_channels=2,component_width=2,hidden=4,recurrence_steps=1,response_rank=rank,
                gene_chunk=2,graph_recipe_id='fixed_invented_graph',model_family=family)
            base=prepare_native_fixture(seed=9,config=config,fit_group_ids=groups,source_identity='INVENTED_ONLY')
            operation=NativeAmplitudeOperation(base,rank=1,seed=14,fit_groups=groups)
            state,gradient=operation.calibration_and_gradient(scenes,scaler,
                metric_mode='prediction_energy',ridge=.2,sweeps=2,gene_chunk=1)
            self.assertEqual(len(gradient),len(list(operation.parameters())))
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradient))
            if family==MODEL_FAMILY and rank==1:
                import copy
                from virtualst.native_image_learning.graph_response import GraphResponseModel
                graph=GraphResponseModel(encoder=copy.deepcopy(base.encoder),n_genes=2,
                    graph_recipe_id='fixed_invented_graph',hidden=4,message_rank=2,gene_width=2,
                    receiver_chunk=1,gene_chunk=1,checkpoint_response=True).apply_precision_policy()
                def graph_scene(d):
                    response=graph.shapes(scenes[d].evidence,scaler).raw_response
                    return native_statistics(response,response.new_ones(1),response.new_zeros(2),
                        scenes[d].counts,scenes[d].observed,1/12)
                graph_state,graph_gradients=replay_calibration(graph_scene,2,
                    torch.full((2,2),.5,dtype=torch.float64),torch.ones((2,1),dtype=torch.float64),
                    ridge=.1,sweeps=2,parameters=list(graph.parameters()))
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in graph_gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in graph_gradients),0)
                response=graph.shapes(scenes[0].evidence,scaler)
                torch.testing.assert_close(response.raw_response,response.probability*response.amplitude)
                dense=GraphResponseModel(**dict(graph.config,receiver_chunk=3,gene_chunk=2,
                    checkpoint_response=False)).apply_precision_policy()
                dense.load_state_dict(graph.state_dict())
                torch.testing.assert_close(response.raw_response,dense.shapes(scenes[0].evidence,scaler).raw_response,
                    atol=1e-12,rtol=1e-12)
                from virtualst.native_image_learning.native_graph_operation import prepare_graph_fixture,NativeGraphOperation
                from virtualst.native_image_learning.native_graph_persistence import SavedGraphPredictor
                from virtualst.native_image_learning.profile_fit import ProfileSchedule
                import tempfile
                from pathlib import Path
                graph_base=prepare_graph_fixture(seed=8,config=graph.config,fit_group_ids=groups,
                    source_identity='INVENTED_GRAPH_COMPLETE_FRESH')
                original_eta=graph_base.eta_bound
                graph_base.eta_bound+=.01
                with self.assertRaisesRegex(ValueError,'initialization'):
                    NativeGraphOperation(graph_base,fit_groups=groups)
                graph_base.eta_bound=original_eta
                graph_op=NativeGraphOperation(graph_base,fit_groups=groups)
                graph_fitted,graph_receipt=graph_op.fit_finite(scenes,scaler,schedule=ProfileSchedule(
                    outer_steps=2,coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=1))
                self.assertGreater(graph_receipt['accepted'],0)
                graph_prediction=SavedGraphPredictor(graph_op,graph_fitted,scaler,graph_receipt)
                from virtualst.native_image_learning.native_amplitude_persistence import SavedAmplitudePredictor as AcalOnlyPredictor
                with self.assertRaisesRegex(ValueError,'A-CAL'):
                    AcalOnlyPredictor(graph_op,graph_fitted,scaler,graph_receipt)
                graph_query=replace(scenes[0].evidence,values=scenes[0].evidence.values+.07,
                    identity=replace(scenes[0].evidence.identity,scene_id='novel_graph_H_only'))
                graph_expected=graph_prediction.predict(graph_query)
                with tempfile.TemporaryDirectory() as graph_folder:
                    graph_file=Path(graph_folder)/'graph.pt'
                    graph_prediction.save(graph_file)
                    graph_reloaded=SavedGraphPredictor.load(graph_file)
                    torch.testing.assert_close(graph_reloaded.predict(graph_query),graph_expected)
                    torch.testing.assert_close(graph_reloaded.predict(graph_query,native_ids=('2',),gene_ids=('g2',)),
                        graph_expected[2:,1:2])
                    with self.assertRaisesRegex(ValueError,'saved-only'):
                        graph_reloaded.operation.fit_finite(scenes,scaler,schedule=ProfileSchedule(outer_steps=1))
                    import subprocess,sys
                    torch.save(graph_query,Path(graph_folder)/'graph_query.pt')
                    graph_code="""import sys,torch
from pathlib import Path
from virtualst.native_image_learning.native_graph_persistence import SavedGraphPredictor
from virtualst.native_image_learning.evidence import SceneEvidence,SceneGeometry,EvidenceIdentity,EvidenceLimits
torch.set_num_threads(2)
folder=Path(sys.argv[1])
with torch.serialization.safe_globals([SceneEvidence,SceneGeometry,EvidenceIdentity,EvidenceLimits]):
    query=torch.load(folder/'graph_query.pt',weights_only=True)
torch.save(SavedGraphPredictor.load(folder/'graph.pt').predict(query),folder/'graph_prediction.pt')
"""
                    child=subprocess.run([sys.executable,'-c',graph_code,graph_folder],capture_output=True,text=True)
                    self.assertEqual(child.returncode,0,child.stderr)
                    torch.testing.assert_close(torch.load(Path(graph_folder)/'graph_prediction.pt',weights_only=True),graph_expected)
            full=operation.predict(scenes[0].evidence,scaler,state)
            subset=operation.predict(scenes[0].evidence,scaler,state,native_ids=('2','0'),gene_ids=('g2',))
            torch.testing.assert_close(subset,full[[2,0],1:2])
            self.assertGreater(float(full.sum()),0)
            from dataclasses import replace
            alternate=replace(scaler,mean=tuple(value+.1 for value in scaler.mean))
            with self.assertRaisesRegex(ValueError,'scaler'):
                operation.predict(scenes[0].evidence,alternate,state)
            before_bound=base.gain_bound
            base.gain_bound+=.01
            with self.assertRaisesRegex(ValueError,'stale'):
                operation.predict(scenes[0].evidence,scaler,state)
            base.gain_bound=before_bound
            buffer_name=next(name for name,value in base.named_buffers() if value.is_floating_point())
            buffer=dict(base.named_buffers())[buffer_name]
            before_buffer=buffer.clone()
            buffer.add_(.01)
            with self.assertRaisesRegex(ValueError,'stale'):
                operation.predict(scenes[0].evidence,scaler,state)
            buffer.copy_(before_buffer)
            from virtualst.native_image_learning.profile_fit import ProfileSchedule
            if family==MODEL_FAMILY and rank==1:
                from unittest.mock import patch
                from virtualst.native_image_learning.native_amplitude_operation import parameter_identity
                original=operation.calibration_and_gradient
                calls=[0]
                def injected_trial_failure(*args,**kwargs):
                    calls[0]+=1
                    if calls[0]==2: raise ValueError('injected uncommitted trial error')
                    return original(*args,**kwargs)
                before=parameter_identity(operation)
                with patch.object(operation,'calibration_and_gradient',side_effect=injected_trial_failure):
                    with self.assertRaisesRegex(ValueError,'uncommitted trial'):
                        operation.fit_finite(scenes,scaler,schedule=ProfileSchedule(
                            outer_steps=1,coordinate_sweeps=2,backtracks=2,learning_rate=.001,profile_gene_chunk=1))
                self.assertEqual(calls[0],2)
                self.assertEqual(parameter_identity(operation),before)
                with self.assertRaisesRegex(ValueError,'budget'):
                    operation.fit_finite(scenes,scaler,schedule=ProfileSchedule(
                        outer_steps=1,profile_gene_chunk=1,max_statistic_values=1))
            fitted,receipt=operation.fit_finite(scenes,scaler,schedule=ProfileSchedule(
                outer_steps=2,coordinate_sweeps=2,backtracks=3,learning_rate=.001,profile_gene_chunk=1))
            self.assertGreater(receipt['accepted'],0)
            accepted_losses=[entry['objective'] for entry in receipt['history'] if entry['event'] in ('initial','accepted')]
            self.assertTrue(all(a>b for a,b in zip(accepted_losses,accepted_losses[1:])))
            self.assertTrue(bool(torch.isfinite(operation.predict(scenes[0].evidence,scaler,fitted)).all()))
            from virtualst.native_image_learning.native_amplitude_persistence import SavedAmplitudePredictor
            import tempfile
            from pathlib import Path
            import subprocess,sys
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'predictor.pt'
                predictor=SavedAmplitudePredictor(operation,fitted,scaler,receipt)
                predictor.save(path)
                restored=SavedAmplitudePredictor.load(path)
                if family==MODEL_FAMILY and rank==1:
                    payload=torch.load(path,weights_only=True)
                    payload['numeric_state']['']['_prediction_only']=False
                    altered=Path(folder)/'bad_guard.pt'
                    torch.save(payload,altered)
                    with self.assertRaisesRegex(ValueError,'whitelist'):
                        SavedAmplitudePredictor.load(altered)
                    payload=torch.load(path,weights_only=True)
                    payload['calibration']['bypass']=~payload['calibration']['bypass']
                    torch.save(payload,Path(folder)/'bad_bypass.pt')
                    with self.assertRaisesRegex(ValueError,'bypass'):
                        SavedAmplitudePredictor.load(Path(folder)/'bad_bypass.pt')
                with self.assertRaisesRegex(ValueError,'saved-only'):
                    restored.operation.fit_finite(scenes,scaler,schedule=ProfileSchedule(outer_steps=1))
                novel=replace(scenes[0].evidence,values=scenes[0].evidence.values+.07,
                    identity=replace(scenes[0].evidence.identity,scene_id='novel_without_RNA'))
                expected=predictor.predict(novel)
                torch.testing.assert_close(restored.predict(novel),expected)
                with self.assertRaises(FileExistsError): predictor.save(path)
                if family==MODEL_FAMILY and rank==1:
                    torch.save(novel,Path(folder)/'query.pt')
                    code="""import sys,torch
from pathlib import Path
from virtualst.native_image_learning.native_amplitude_persistence import SavedAmplitudePredictor
from virtualst.native_image_learning.evidence import SceneEvidence,SceneGeometry,EvidenceIdentity,EvidenceLimits
torch.set_num_threads(2)
folder=Path(sys.argv[1])
with torch.serialization.safe_globals([SceneEvidence,SceneGeometry,EvidenceIdentity,EvidenceLimits]):
    evidence=torch.load(folder/'query.pt',weights_only=True)
loaded=SavedAmplitudePredictor.load(folder/'predictor.pt')
torch.save(loaded.predict(evidence),folder/'prediction.pt')
"""
                    completed=subprocess.run([sys.executable,'-c',code,folder],capture_output=True,text=True)
                    self.assertEqual(completed.returncode,0,completed.stderr)
                    torch.testing.assert_close(torch.load(Path(folder)/'prediction.pt',weights_only=True),expected)
            with torch.no_grad(): next(operation.amplitude.parameters()).add_(.01)
            with self.assertRaisesRegex(ValueError,'stale'):
                operation.predict(scenes[0].evidence,scaler,state)

    def test_metric_direct_parameter_path_is_retained_in_replay(self):
        p=torch.nn.Parameter(torch.tensor([.2,.4],dtype=torch.float64))
        def scene(d):
            return native_statistics(torch.ones((2,1),dtype=p.dtype)/2,
                p[:1].exp(),p[1:].tanh(),torch.ones((2,1),dtype=p.dtype),
                torch.ones((2,1),dtype=torch.bool),.5)
        def metric(gram):
            return torch.ones_like(gram)*p[1].exp()
        initial=torch.zeros((1,1),dtype=p.dtype)
        args=dict(ridge=.3,sweeps=2,parameters=[p],metric_builder=metric)
        result,gradient=replay_calibration(scene,1,torch.ones((1,1),dtype=p.dtype),initial,**args)
        before=p.detach().clone()
        outcomes=[]
        for sign in (-1,1):
            with torch.no_grad(): p.copy_(before+torch.tensor([0.,sign*1e-5]))
            out,_=replay_calibration(scene,1,torch.ones((1,1),dtype=p.dtype),initial,**args)
            outcomes.append(out.objective)
        with torch.no_grad(): p.copy_(before)
        torch.testing.assert_close(gradient[0][1],(outcomes[1]-outcomes[0])/2e-5,atol=1e-8,rtol=1e-6)

    def test_small_indefinite_custom_metric_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'positive semidefinite'):
            calibrate_statistics(torch.tensor([[1e-22]],dtype=torch.float64),
                torch.ones((1,1),dtype=torch.float64),torch.ones((1,1),dtype=torch.float64),
                torch.ones((1,2),dtype=torch.float64),torch.zeros((1,1),dtype=torch.float64),
                torch.ones((1,1),dtype=torch.float64),torch.zeros((1,2),dtype=torch.float64),
                ridge=1.,sweeps=1,metric_builder=lambda k: k.new_tensor([[[1e-20,-2e-20],[-2e-20,1e-20]]]))


if __name__=='__main__':
    unittest.main()
