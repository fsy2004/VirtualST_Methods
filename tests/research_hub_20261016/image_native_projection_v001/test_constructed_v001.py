"""NEW small actual-API checks. Execution requires the independent root gate."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import traceback
import unittest
from unittest.mock import patch
from dataclasses import replace
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[3]
USER_SITE=Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
sys.path.append(str(USER_SITE))
sys.path.insert(0,str(REPO/'src'))
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from virtualst.image_native_projection_v001.head import HeadConfig,solve_head

ARTIFACTS=None
OBS={}
DTYPE=torch.float64


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def imports():
    return sorted({str(Path(m.__file__).resolve().relative_to(REPO)).replace('\\','/')
        for n,m in sys.modules.items() if (n.startswith('virtualst') or n=='projection_retained_tiny')
        and getattr(m,'__file__',None)})


def branches(result):
    return [(x['iteration'],x['trial'],x['accepted']) for x in result.trace]


def configuration(**changes):
    from virtualst.image_native_projection_v001.contracts import ProjectionConfig
    values=dict(genes=('g0','g1','g2'),embedding_dim=8,frozen_width=2,learned_width=2,
        seed=41,epsilon=.01,ridge=.2,scale_floor=.02,trust=.03,head_steps=3,
        head_backtracks=4,head_tolerance=1e-10,outer_steps=1,outer_backtracks=3,
        step_size=.002,max_step_norm=.05,row_block=2)
    values.update(changes)
    return ProjectionConfig(**values)


def prepared(name,config=None):
    """Actual source adapter, one bank prepare, and F-only assay traversal."""
    from fixtures_v001 import inputs,engine,GENES
    from virtualst.image_native_projection_v001.features import ProjectionFeatures
    from virtualst.image_native_projection_v001.contracts import Scene,FitScene
    from virtualst.image_context_measure_v002.geometry import build_graph
    directory=ARTIFACTS/name;directory.mkdir(exist_ok=False)
    session,native,params=inputs(directory/'inputs');eng=engine()
    cfg=configuration() if config is None else config
    feature=ProjectionFeatures(eng._backbone.blocks[11],eng._backbone.norm,cfg,
        ledger={},image_spec=eng.image_spec)
    ids=tuple(session.cases);geometries={};h=session.H_only()
    with h.lease(ids):
        for cid in ids:
            hc=h.require_lease(cid)
            geometries[cid]=(hc.centers_xy,hc.component_ids,hc.support_ids)
    bank=eng.prepare(h,ids,directory/'bank',math.inf)
    scenes={cid:Scene(bank,cid,build_graph(*geometries[cid],k=2),tuple(geometries[cid][2])) for cid in ids}
    fitting=[]
    with session.lease(tuple(native)):
        for cid,(expected_y,expected_mask,pid) in native.items():
            yy=[];mm=[]
            for start in range(0,len(scenes[cid].support_ids),2):
                y,m=session.assay_block(cid,start,min(start+2,len(scenes[cid].support_ids)),GENES)
                yy.append(y);mm.append(m)
            y=torch.cat(yy);m=torch.cat(mm)
            torch.testing.assert_close(y,expected_y,equal_nan=True,rtol=0,atol=0)
            assert torch.equal(m,expected_mask)
            fitting.append(FitScene(scenes[cid],y,m,pid))
    return feature,fitting,scenes['h0'],session,params,directory


def state_hash(feature):
    digest=hashlib.sha256()
    for name,value in sorted(feature.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def capture_fit(feature,cases,*,frozen=False):
    import virtualst.image_native_projection_v001.training as training
    head_calls=[];scaler_calls=[];original=training.solve_head;original_scaler=feature.scaler
    def head(phi,y,mask,weights,config,**kwargs):
        result=original(phi,y,mask,weights,config,**kwargs)
        head_calls.append(dict(phi=phi.detach().clone(),y=y.detach().clone(),mask=mask.clone(),
            weights=weights.clone(),config=config,B=result.B.detach().clone(),
            feature_state=state_hash(feature),residual=float(result.residual.detach())))
        return result
    def scale(scenes):
        scenes=tuple(scenes);value=original_scaler(scenes)
        scaler_calls.append(dict(case_ids=tuple(s.case_id for s in scenes),
            value=tuple(v.clone() for v in value)))
        return value
    with patch.object(training,'solve_head',side_effect=head),patch.object(feature,'scaler',side_effect=scale):
        predictor=training.fit_native(feature,cases,frozen_representation=frozen,deadline=time.monotonic()+90.)
    return predictor,head_calls,scaler_calls


class ConstructedTests(unittest.TestCase):
    def test_01_literal_masked_zero_start_NNLS_and_empty_gene_outer_error(self):
        phi=torch.tensor([[1.,.4],[1.2,.8],[.7,1.1]],dtype=DTYPE,requires_grad=True)
        y=torch.tensor([[0.,2.,float('nan')],[3.,float('nan'),float('nan')],
                        [1.,4.,float('nan')]],dtype=DTYPE)
        mask=torch.isfinite(y);weights=torch.tensor([.125,.125,.25],dtype=DTYPE)
        cfg=HeadConfig(ridge=.3,epsilon=.01,max_steps=1,max_backtracks=3,tolerance=0.)
        calls=[]; result=solve_head(phi,y,mask,weights,cfg,charge=calls.append)
        # Independent scalar equation; no production objective/gradient is reused.
        curvature=cfg.ridge+sum(float(weights[i])*float(phi[i,j])**2
            for i in range(3) for g in range(3) if bool(mask[i,g]) for j in range(2))
        expected=torch.zeros((2,3),dtype=DTYPE)
        for j in range(2):
            for g in range(3):
                grad=sum(float(weights[i])*float(phi[i,j])*(cfg.epsilon-float(y[i,g]))
                         for i in range(3) if bool(mask[i,g]))
                expected[j,g]=max(0.,-grad/curvature)
        torch.testing.assert_close(result.B,expected,rtol=2e-14,atol=2e-14)
        literal=.5*cfg.ridge*sum(float(x)**2 for x in expected.flatten())
        for i in range(3):
            for g in range(3):
                if bool(mask[i,g]):
                    pred=cfg.epsilon+sum(float(phi[i,j])*float(expected[j,g]) for j in range(2))
                    literal+=.5*float(weights[i])*(pred-float(y[i,g]))**2
        self.assertAlmostEqual(float(result.objective),literal,places=13)
        self.assertAlmostEqual(result.trace[0]['L'],curvature,places=13)
        self.assertTrue(all(x['accepted'] for x in result.trace))
        self.assertEqual(result.B[:,2].count_nonzero().item(),0)
        outer_target=torch.tensor([7.,0.],dtype=DTYPE)
        outer_basis=torch.tensor([[1.,2.],[2.,1.]],dtype=DTYPE,requires_grad=True)
        outer_prediction=cfg.epsilon+outer_basis@result.B[:,2]
        outer=.5*(outer_prediction-outer_target).square().mean()
        self.assertGreater(float(outer),10.)
        unsupported_grads=torch.autograd.grad(outer,(phi,outer_basis))
        self.assertTrue(all(g.count_nonzero().item()==0 for g in unsupported_grads))
        self.assertEqual(calls.count('head_backtrack_trial'),1)
        zero=solve_head(phi,y,mask,weights,HeadConfig(ridge=.3,epsilon=.01,max_steps=0))
        self.assertEqual(zero.B.count_nonzero().item(),0)
        self.assertEqual(zero.trace,[])
        OBS['head_literal']=dict(final_objective=float(result.objective),literal_objective=literal,
            zero_start_proven_by_one_step=True,observed_zero_retained=True,
            empty_gene_B_zero=True,unsupported_gene_outer_error=float(outer),
            unsupported_gene_head_and_basis_derivative_exactly_zero=True,work=calls)

    def test_02_actual_finite_solver_VJP_and_numeric_L_derivative(self):
        base=torch.tensor([[.7,1.2],[1.3,.8],[.9,.5]],dtype=DTYPE)
        direction=torch.tensor([[.2,-.3],[.4,.1],[-.2,.5]],dtype=DTYPE)
        y=torch.tensor([[2.,4.],[5.,float('nan')],[3.,1.]],dtype=DTYPE)
        m=torch.isfinite(y);w=torch.tensor([.11,.17,.23],dtype=DTYPE)
        covector=torch.tensor([[.4,-.2],[.7,.5]],dtype=DTYPE)
        comparisons=[]
        for steps in (1,4):
            cfg=HeadConfig(ridge=.21,epsilon=.03,max_steps=steps,max_backtracks=4,tolerance=0.)
            phi=base.clone().requires_grad_();target=y.clone().requires_grad_()
            value=solve_head(phi,target,m,w,cfg)
            loss=(value.B*covector).sum()+.13*value.objective
            gradient,target_gradient=torch.autograd.grad(loss,(phi,target))
            actual=float((gradient*direction).sum());h=2e-6
            forward=[]; signatures=[]
            for sign in (1,-1):
                r=solve_head(base+sign*h*direction,y,m,w,cfg)
                forward.append(float((r.B*covector).sum()+.13*r.objective))
                signatures.append(branches(r))
                self.assertEqual((r.B>0).tolist(),(value.B>0).tolist())
            self.assertEqual(signatures[0],branches(value));self.assertEqual(signatures[1],branches(value))
            fd=(forward[0]-forward[1])/(2*h)
            self.assertAlmostEqual(actual,fd,delta=2e-6+2e-5*abs(fd))
            target_direction=torch.tensor([[.2,-.1],[.3,0.],[-.4,.5]],dtype=DTYPE)
            target_values=[]
            for sign in (1,-1):
                r=solve_head(base,y+sign*h*target_direction,m,w,cfg)
                self.assertEqual(branches(r),branches(value))
                target_values.append(float((r.B*covector).sum()+.13*r.objective))
            target_fd=(target_values[0]-target_values[1])/(2*h)
            target_ad=float((target_gradient*target_direction).sum())
            self.assertAlmostEqual(target_ad,target_fd,delta=2e-6+2e-5*abs(target_fd))
            self.assertEqual(float(target_gradient[1,1]),0.)
            comparisons.append(dict(steps=steps,VJP=actual,centralFD=fd,
                target_VJP=target_ad,target_centralFD=target_fd,masked_target_gradient_zero=True,
                branches=branches(value)))
        # A one-step detached-L surrogate has a different directional derivative.
        cfg=HeadConfig(ridge=.21,epsilon=.03,max_steps=1,max_backtracks=4,tolerance=0.)
        phi=base.clone().requires_grad_();rr,gg=m.nonzero(as_tuple=True)
        L=(w[rr,None]*phi[rr].square()).sum()+cfg.ridge
        contribution=phi[rr]*(w[rr]*(y[rr,gg]-cfg.epsilon))[:,None]
        numerator=phi.new_zeros((2,2)).index_add(1,gg,contribution.T)
        surrogate=torch.clamp(numerator/L.detach(),min=0)
        pred=(phi[rr]*surrogate[:,gg].T).sum(1)+cfg.epsilon
        obj=.5*(w[rr]*(pred-y[rr,gg]).square()).sum()+.5*cfg.ridge*surrogate.square().sum()
        partial=float((torch.autograd.grad((surrogate*covector).sum()+.13*obj,phi)[0]*direction).sum())
        self.assertGreater(abs(partial-comparisons[0]['VJP']),1e-3)
        OBS['finite_solver_VJP']=dict(comparisons=comparisons,detached_L_surrogate=partial,
            numeric_L_difference=abs(partial-comparisons[0]['VJP']),dtype='float64',FD_step=2e-6,
            tolerance='abs2e-6+relative2e-5, stable observed branch/active decisions')

    def test_03_head_monotone_final_residual_and_numerical_failure(self):
        phi=torch.tensor([[1.,.3],[.4,1.2],[1.1,.9]],dtype=DTYPE)
        y=torch.tensor([[3.,0.],[2.,1.],[4.,5.]],dtype=DTYPE)
        m=torch.ones_like(y,dtype=torch.bool);w=torch.tensor([.2,.2,.2],dtype=DTYPE)
        cfg=HeadConfig(ridge=.05,epsilon=.01,max_steps=12,max_backtracks=4,tolerance=0.)
        result=solve_head(phi,y,m,w,cfg)
        accepted=[r['objective'] for r in result.trace if r['accepted']]
        self.assertTrue(all(b<=a+1e-13 for a,b in zip(accepted,accepted[1:])))
        B=result.B.detach().clone().requires_grad_()
        obj=.5*(w[:,None]*(cfg.epsilon+phi@B-y).square()).sum()+.5*cfg.ridge*B.square().sum()
        grad=torch.autograd.grad(obj,B)[0]
        residual=torch.linalg.vector_norm(B-torch.clamp(B-grad,min=0))
        torch.testing.assert_close(result.objective,obj,rtol=2e-14,atol=2e-14)
        torch.testing.assert_close(result.residual,residual,rtol=2e-14,atol=2e-14)
        for bad in (float('nan'),float('inf')):
            z=phi.clone();z[0,0]=bad
            with self.assertRaises(FloatingPointError):solve_head(z,y,m,w,cfg)
        huge=phi*1e200
        with self.assertRaises(FloatingPointError):solve_head(huge,y,m,w,cfg)
        OBS['head_final_state']=dict(accepted_objectives=accepted,final_objective=float(obj),
            residual=float(residual),status=result.status,finite_failure_guards=True)

    def test_04_actual_two_view_CLS_and_fold_initial_fixed_scalers(self):
        feature,cases,held,_,_,_=prepared('features_actual')
        scene=cases[0].scene
        desc=feature.descriptors(scene)
        with scene.bank.lease([scene.case_id]):
            chunk=scene.bank.rows(scene.case_id,0,2)
            self.assertEqual(tuple(chunk.local.shape),(2,197,8))
            self.assertEqual(tuple(chunk.context.shape),(2,197,8))
            with torch.no_grad():
                local=feature.frozen_norm(feature.frozen_block(chunk.local))[:,0].double()
                context=feature.frozen_norm(feature.frozen_block(chunk.context))[:,0].double()
        expected=torch.cat((local,context,local,context),1)
        torch.testing.assert_close(desc[:2],expected,rtol=0,atol=0)
        self.assertGreater(float((local-context).abs().max()),1e-8)
        included=[c.scene for c in cases if c.patient_id!='A']
        scaler=feature.scaler(included)
        initial=torch.cat([feature.descriptors(s,initial=True) for s in included])
        torch.testing.assert_close(scaler[0],initial.mean(0),rtol=0,atol=0)
        torch.testing.assert_close(scaler[1],initial.std(0,unbiased=False).clamp_min(.02),rtol=0,atol=0)
        self.assertFalse(scaler[0].requires_grad);self.assertFalse(scaler[1].requires_grad)
        before=tuple(v.clone() for v in scaler)
        with torch.no_grad():feature.tail_norm.bias[0].add_(.125)
        after=feature.scaler(included)
        for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertGreater(float((feature.descriptors(scene)-desc).abs().max()),.1)
        phi=feature.basis(held,scaler)
        self.assertEqual(tuple(phi.shape),(3,5));self.assertTrue(bool((phi>0).all()))
        self.assertFalse(feature.C.requires_grad);self.assertFalse(feature.d.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in feature.frozen_block.parameters()))
        self.assertTrue(all(p.requires_grad for p in feature.tail_block.parameters()))
        OBS['image_adapter']=dict(fake_embedding_dim=8,production_embedding_dim=768,
            views=2,tokens_per_view=197,descriptor_dim=32,positive_phi_dim=5,
            exact_manual_both_view_CLS=True,fold_only_initial_scaler=True,
            initial_scaler_unchanged_after_tail_update=True,counts_from_F_only_source=True,
            charged=dict(feature.ledger))

    def test_05_frozen_dictionary_tail_VJP_and_scene_moment_crosssupport(self):
        from virtualst.image_native_projection_v001.contracts import Graph
        feature,cases,_,_,_,_=prepared('features_VJP')
        scene=cases[0].scene;scaler=feature.scaler([c.scene for c in cases])
        with torch.no_grad():
            feature.C.zero_();feature.d.zero_();feature.E.zero_();feature.b.zero_()
            feature.C[0,1+2*feature.config.embedding_dim]=.6
        phi=feature.basis(scene,scaler)
        gradient=torch.autograd.grad(phi[:,1].sum(),feature.tail_norm.bias)[0]
        self.assertGreater(abs(float(gradient[0])),1e-5)
        self.assertFalse(feature.C.requires_grad)
        # Identity context isolates the cross-support derivative to scene moments.
        n=3;d=feature.feature_dim
        graph=Graph(torch.arange(n,dtype=torch.int64)[:,None],torch.ones((n,1),dtype=DTYPE))
        moment_scene=SimpleNamespace(graph=graph)
        raw=torch.arange(n*d,dtype=DTYPE).reshape(n,d)/100.+.2
        fixed=(torch.zeros(d,dtype=DTYPE),torch.ones(d,dtype=DTYPE))
        with torch.no_grad():
            feature.C.zero_();feature.C[0,1+4*d]=.5;feature.C[1,1+5*d+1]=.6
        leaf=raw.clone().requires_grad_()
        with patch.object(feature,'descriptors',return_value=leaf):
            output=feature.basis(moment_scene,fixed)
        derivatives=[]
        for column,coordinate in ((1,0),(2,1)):
            grad=torch.autograd.grad(output[0,column],leaf,retain_graph=True)[0]
            self.assertGreater(abs(float(grad[2,coordinate])),1e-5)
            h=2e-6;values=[]
            for sign in (1,-1):
                changed=raw.clone();changed[2,coordinate]+=sign*h
                with patch.object(feature,'descriptors',return_value=changed):
                    values.append(float(feature.basis(moment_scene,fixed)[0,column]))
            fd=(values[0]-values[1])/(2*h);ad=float(grad[2,coordinate])
            self.assertAlmostEqual(ad,fd,delta=2e-7+abs(fd)*2e-6)
            derivatives.append(dict(column=column,other_support=2,coordinate=coordinate,VJP=ad,centralFD=fd))
        OBS['feature_VJP']=dict(frozen_C_transmits_tail_gradient=float(gradient[0]),
            moment_crosssupport=derivatives,identity_context_isolates_scene_moments=True,
            mean_and_second_moment_both_live=True)

    def test_06_actual_group_denominators_empty_fold_gene_and_independent_allF_refit(self):
        from virtualst.native_response_optimized_v001.source import SourceSession,DirectoryAssay
        feature,cases,held,_,_,_=prepared('fit_frozen')
        adjusted=[]
        for c in cases:
            if c.patient_id!='A':
                mask=c.observed.clone();mask[:,2]=False
                y=torch.where(mask,c.counts,torch.full_like(c.counts,float('nan')))
                c=replace(c,counts=y,observed=mask)
            adjusted.append(c)
        cases=adjusted;groups=tuple(dict.fromkeys(c.patient_id for c in cases))
        denoms={p:sum(int(c.observed.sum()) for c in cases if c.patient_id==p) for p in groups}
        def forbidden(*args,**kwargs):raise AssertionError('No assay capability during fit after F-only extraction')
        with patch.object(SourceSession,'assay_block',forbidden),patch.object(DirectoryAssay,'read',forbidden):
            predictor,heads,scalers=capture_fit(feature,cases,frozen=True)
        self.assertEqual(len(heads),len(groups)+1);self.assertEqual(len(scalers),len(groups)+1)
        self.assertEqual(predictor.receipt['patient_observed_entry_denominators'],denoms)
        self.assertEqual([r['case_id'] for r in predictor.receipt['fit_roster']],
                         [c.scene.case_id for c in cases])
        for c,r in zip(cases,predictor.receipt['fit_roster']):
            self.assertEqual(r['patient_id'],c.patient_id);self.assertEqual(tuple(r['support_ids']),c.scene.support_ids)
            with c.scene.bank._source.lease([c.scene.case_id]):
                self.assertEqual(r['H_identity'],c.scene.bank.case_identity(c.scene.case_id))
                self.assertEqual(r['source_id'],c.scene.bank._source.require_lease(c.scene.case_id).source_id)
        def scalar_identity(values):
            return [dict(shape=list(v.shape),dtype=str(v.dtype),
                sha256=hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()) for v in values]
        outer=0.;unsupported_error=0.
        for index,p in enumerate(groups):
            included=[c for c in cases if c.patient_id!=p];actual=heads[index]
            self.assertEqual(scalers[index]['case_ids'],tuple(c.scene.case_id for c in included))
            fold_meta=predictor.receipt['fold_metadata'][index]
            self.assertEqual(fold_meta['excluded_patient'],p)
            self.assertEqual(fold_meta['included_case_ids'],[c.scene.case_id for c in included])
            self.assertEqual(fold_meta['excluded_case_ids'],[c.scene.case_id for c in cases if c.patient_id==p])
            self.assertEqual(fold_meta['scaler_identity'],scalar_identity(scalers[index]['value']))
            initial=torch.cat([feature.descriptors(c.scene,initial=True) for c in included])
            torch.testing.assert_close(scalers[index]['value'][0],initial.mean(0),rtol=0,atol=0)
            torch.testing.assert_close(scalers[index]['value'][1],initial.std(0,unbiased=False).clamp_min(.02),rtol=0,atol=0)
            expected_w=torch.cat([torch.full_like(c.counts,1/((len(groups)-1)*denoms[c.patient_id])) for c in included])
            torch.testing.assert_close(actual['weights'],expected_w,rtol=0,atol=0)
            torch.testing.assert_close(actual['y'],torch.cat([c.counts for c in included]),equal_nan=True,rtol=0,atol=0)
            self.assertTrue(torch.equal(actual['mask'],torch.cat([c.observed for c in included])))
            if p=='A': self.assertEqual(actual['B'][:,2].count_nonzero().item(),0)
            for c in cases:
                if c.patient_id!=p:continue
                pred=feature.config.epsilon+feature.basis(c.scene,scalers[index]['value'])@actual['B']
                outer+=.5*float((pred[c.observed]-c.counts[c.observed]).square().sum())/(len(groups)*denoms[p])
                if p=='A':
                    mask=c.observed[:,2]
                    torch.testing.assert_close(pred[:,2],torch.full_like(pred[:,2],feature.config.epsilon),rtol=0,atol=0)
                    unsupported_error+=.5*float((pred[mask,2]-c.counts[mask,2]).square().sum())/(len(groups)*denoms[p])
        self.assertGreater(unsupported_error,0.)
        self.assertAlmostEqual(predictor.receipt['terminal_objective'],outer,delta=1e-11+abs(outer)*2e-13)
        final=heads[-1];self.assertEqual(scalers[-1]['case_ids'],tuple(c.scene.case_id for c in cases))
        all_w=torch.cat([torch.full_like(c.counts,1/(len(groups)*denoms[c.patient_id])) for c in cases])
        torch.testing.assert_close(final['weights'],all_w,rtol=0,atol=0)
        all_scaler=feature.scaler([c.scene for c in cases])
        for stored,independent in zip(predictor.scaler,all_scaler):
            torch.testing.assert_close(stored,independent,rtol=0,atol=0)
        self.assertEqual(predictor.receipt['final_scaler_identity'],scalar_identity(all_scaler))
        independent=solve_head(torch.cat([feature.basis(c.scene,all_scaler) for c in cases]),
            torch.cat([c.counts for c in cases]),torch.cat([c.observed for c in cases]),all_w,final['config'])
        torch.testing.assert_close(predictor.B,independent.B,rtol=0,atol=0)
        self.assertAlmostEqual(predictor.receipt['final_refit']['objective'],float(independent.objective),places=13)
        prediction=predictor.predict_h(held)
        self.assertTrue(bool(torch.isfinite(prediction).all() & (prediction>0).all()))
        OBS['fold_and_refit']=dict(groups=groups,observed_entry_denominators=denoms,
            excluded_group_labels_absent_from_head=True,unsupported_gene_outer_error=unsupported_error,
            independently_recomputed_outer=outer,terminal_objective=predictor.receipt['terminal_objective'],
            own_allF_scaler=True,independent_final_zero_start_head_exact=True,
            final_residual=float(independent.residual),work=predictor.receipt['work'])

    def test_07_allfold_same_state_descent_and_deadline_rollback(self):
        from virtualst.image_native_projection_v001.training import fit_native,ProjectionTrainingError
        feature,cases,held,_,_,_=prepared('fit_train',configuration(step_size=.0001))
        initial=state_hash(feature)
        predictor,heads,scalers=capture_fit(feature,cases)
        groups=tuple(dict.fromkeys(c.patient_id for c in cases));folds=len(groups)
        self.assertEqual((len(heads)-1)%folds,0)
        rounds=[]
        for start in range(0,len(heads)-1,folds):
            states=[h['feature_state'] for h in heads[start:start+folds]]
            self.assertEqual(len(set(states)),1);rounds.append(states[0])
        self.assertEqual(predictor.receipt['work']['outer_objectives'],len(rounds))
        trials=predictor.receipt['trials'];self.assertTrue(any(t['accepted'] for t in trials))
        for trial in trials:
            if trial['accepted']:self.assertLess(trial['objective'],trial['baseline_objective'])
        last=[t for t in trials if t['accepted']][-1]
        self.assertAlmostEqual(predictor.receipt['terminal_objective'],last['objective'],places=12)
        self.assertNotEqual(initial,state_hash(feature))
        self.assertEqual(predictor.receipt['criterion'],'TRAINING_OUTER_LOSS')
        before=state_hash(feature)
        with self.assertRaises(ProjectionTrainingError) as caught:
            fit_native(feature,cases,deadline=time.monotonic()-1.)
        self.assertEqual(before,state_hash(feature));self.assertEqual(caught.exception.receipt['status'],'FAILED')
        self.assertEqual(caught.exception.receipt['failure']['type'],'TimeoutError')
        full=predictor.predict_h(held)
        torch.testing.assert_close(predictor.predict_h(held,support_indices=[2,0],gene_indices=[2,0]),
                                  full[[2,0]][:,[2,0]],rtol=0,atol=0)
        OBS['outer_training']=dict(all_fold_same_state_round_hashes=rounds,trials=trials,
            final_objective=predictor.receipt['terminal_objective'],criterion=predictor.receipt['criterion'],
            deadline_failure_keeps_latest_accepted_state=True,full_scene_subset_exact=True,
            work=predictor.receipt['work'],frozen_initial_scaler_calls=len(scalers))

    def test_08_public_RGB_fit_save_drop_load_and_fresh_process_new_H(self):
        from fixtures_v001 import inputs,engine,factory,limits,hcase,block_factory,GENES
        from virtualst.image_native_projection_v001.adapters import System,load_system
        from virtualst.image_native_projection_v001.contracts import FitScene
        from virtualst.image_native_projection_v001.persistence import load
        from virtualst.native_response_optimized_v001.source import HOnlySession,SourceSession,DirectoryAssay
        from virtualst.native_response_optimized_v001.adapters import hcase_her2st
        from virtualst.native_response_optimized_v001.contracts import Ledger
        from virtualst.he_st_tokens_v001 import loader
        directory=ARTIFACTS/'public_roundtrip';directory.mkdir(exist_ok=False)
        session,native,input_params=inputs(directory/'inputs');cfg=configuration(step_size=.0001)
        held_params=input_params['h0']
        system=System(engine(),cfg,architecture='constructed_fake')
        trusted_spec=json.loads(json.dumps(system.image_spec))
        ids=tuple(session.cases)
        scenes=system.prepare(session.H_only(),ids,directory/'bank',time.monotonic()+60.,k=2)
        by_id={s.case_id:s for s in scenes};cases=[]
        with session.lease(tuple(native)):
            for cid,(_,_,pid) in native.items():
                yy=[];mm=[]
                for start in range(0,len(by_id[cid].support_ids),2):
                    y,m=session.assay_block(cid,start,min(start+2,len(by_id[cid].support_ids)),GENES)
                    yy.append(y);mm.append(m)
                cases.append(FitScene(by_id[cid],torch.cat(yy),torch.cat(mm),pid))
        result=system.fit(cases,deadline=time.monotonic()+90.)
        reference=system.predict(by_id['h0']).clone()
        bundle=directory/'bundle';system.save(bundle,provenance=dict(constructed=True,seed=41))
        metadata=json.loads((bundle/'bundle.json').read_text(encoding='utf8'))
        self.assertEqual(set(metadata['inventory']),{'features','final','ancestry'})
        self.assertTrue(metadata['inventory']['ancestry'])
        self.assertEqual(set(metadata['inventory']['final']),{'B','mean','std'})
        self.assertFalse(any(x in metadata['inventory'] for x in ('optimizer','teacher','targets','counts')))
        self.assertEqual(metadata['config']['genes'],list(GENES))
        saved_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
        # Delete all parent training references before own public load.
        del result,system,cases,scenes,by_id,session,native,input_params
        gc.collect()
        calls={'RNA':0,'base':0,'factory':0}
        def forbidden(*args,**kwargs):calls['RNA']+=1;raise AssertionError('H-only read RNA')
        def no_base(*args,**kwargs):calls['base']+=1;raise AssertionError('Original pretrained weights required')
        def build():calls['factory']+=1;return factory()
        with patch.object(SourceSession,'assay_block',forbidden),patch.object(DirectoryAssay,'read',forbidden), \
             patch.object(loader,'load_base',no_base):
            restored=load_system(bundle,backbone_factory=build,expected_image_spec=trusted_spec,
                limits=limits(),ledger=Ledger(),device='cpu',architecture='constructed_fake')
            # New image/geometry is created AFTER export/drop and has no assay store.
            fresh,params=hcase(directory/'newH','new_only_after_export','never_seen_patient',ordinal=19,n=3)
            original_held=hcase_her2st(held_params,limits=limits(),ledger=Ledger(),deadline=time.monotonic()+30.)
            H=HOnlySession({original_held.case_id:original_held,fresh.case_id:fresh},limits=limits(),ledger=Ledger())
            self.assertFalse(hasattr(H,'assay_block'));self.assertFalse(hasattr(H,'assays'))
            with self.assertRaises(ValueError):
                restored.prepare(H,(fresh.case_id,),directory/'wrong_graph_bank',time.monotonic()+30.,k=3)
            self.assertFalse((directory/'wrong_graph_bank').exists())
            original_scene,new_scene=restored.prepare(H,(original_held.case_id,fresh.case_id),directory/'reloaded_bank',time.monotonic()+60.)
            torch.testing.assert_close(restored.predict(original_scene),reference,rtol=0,atol=0)
            new_prediction=restored.predict(new_scene)
            torch.testing.assert_close(restored.predict(new_scene,support_indices=[2,0],gene_indices=[2,0]),
                new_prediction[[2,0]][:,[2,0]],rtol=0,atol=0)
        self.assertEqual(calls['RNA'],0);self.assertEqual(calls['base'],0)
        self.assertTrue(bool(torch.isfinite(new_prediction).all() & (new_prediction>0).all()))
        # Exercise load guards at the real public interface; the callback must stay untouched.
        mutations={
            'huge_config':lambda m:m['config'].__setitem__('embedding_dim',10**9),
            'frozen_flag':lambda m:m['flags'].__setitem__('frozen_norm.weight',True),
            'missing_flag':lambda m:m['flags'].pop('tail_norm.weight'),
            'final_axes':lambda m:m['inventory']['final']['B'].__setitem__('shape',[5,4]),
            'extra_metadata':lambda m:m.__setitem__('teacher',{}),
            'wrong_dictionary_dtype':lambda m:m['inventory']['features']['C'].__setitem__('dtype','float32')}
        rejections=[]
        for name,mutate in mutations.items():
            target=directory/('reject_'+name);shutil.copytree(bundle,target)
            meta=json.loads((target/'bundle.json').read_text(encoding='utf8'));mutate(meta)
            write(target/'bundle.json',meta);factory_calls=[]
            with self.assertRaises((ValueError,KeyError,TypeError)):
                load(target,block_norm_factory=block_factory(cfg,factory_calls),limits=limits())
            self.assertEqual(factory_calls,[]);rejections.append(name)
        request=directory/'fresh_request.json'
        write(request,dict(bundle=str(bundle),image_spec=trusted_spec,H_params=params))
        del restored,original_scene,new_scene,H,fresh,original_held
        gc.collect()
        child_dir=directory/'fresh_child'
        command=[sys.executable,'-s','-B','-X','utf8',str(Path(__file__).resolve()),
            '--artifact-dir',str(child_dir),'--fresh-child',str(request)]
        with (directory/'fresh_stdout.txt').open('wb') as stdout,(directory/'fresh_stderr.txt').open('wb') as stderr:
            child=subprocess.run(command,cwd=str(REPO),stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                timeout=60,check=False,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.assertEqual(child.returncode,0)
        receipt=json.loads((child_dir/'receipt.json').read_text(encoding='utf8'))
        self.assertEqual(receipt['calls']['RNA'],0);self.assertEqual(receipt['calls']['base'],0)
        child_prediction=torch.from_numpy(np.load(child_dir/'newH.npy',allow_pickle=False))
        torch.testing.assert_close(child_prediction,new_prediction,rtol=0,atol=0)
        self.assertEqual(saved_hashes,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()})
        OBS['public_roundtrip']=dict(parent_calls=calls,fresh_receipt=receipt,
            H_after_export_and_drop=True,exact_fresh_process_prediction=True,
            original_model_public_reload_exact=True,persisted_graph_k_used_by_default=True,
            changed_graph_rejected_before_engine_prepare=True,
            original_bundle_unchanged=True,rejected_before_factory=rejections,
            native_held_prediction_shape=list(reference.shape),new_prediction_shape=list(new_prediction.shape))


class RecordingResult(unittest.TextTestResult):
    def startTest(self,test):
        self.started=time.monotonic();super().startTest(test)
    def checkpoint_error(self,test,kind,error):
        write(ARTIFACTS/(test._testMethodName+'_'+kind+'.json'),dict(method=test.id(),
            kind=kind,traceback=''.join(traceback.format_exception(*error)),observations=OBS))
    def addFailure(self,test,error):
        super().addFailure(test,error);self.checkpoint_error(test,'failure',error)
    def addError(self,test,error):
        super().addError(test,error);self.checkpoint_error(test,'error',error)
    def stopTest(self,test):
        OBS.setdefault('elapsed_methods',{})[test.id()]=time.monotonic()-self.started
        write(ARTIFACTS/'checkpoint.json',dict(testsRun=self.testsRun,failures=len(self.failures),
            errors=len(self.errors),observations=OBS))
        super().stopTest(test)


def fresh_child(request,directory):
    from fixtures_v001 import factory,limits
    from virtualst.image_native_projection_v001.adapters import load_system
    from virtualst.native_response_optimized_v001.source import HOnlySession,SourceSession,DirectoryAssay
    from virtualst.native_response_optimized_v001.adapters import hcase_her2st
    from virtualst.native_response_optimized_v001.contracts import Ledger
    from virtualst.he_st_tokens_v001 import loader
    import virtualst.native_response_optimized_v001.source as source
    directory=Path(directory);directory.mkdir(exist_ok=False)
    data=json.loads(Path(request).read_text(encoding='utf8'));calls={'RNA':0,'base':0,'factory':0}
    def forbidden(*args,**kwargs):calls['RNA']+=1;raise AssertionError('No RNA capability in fresh H-only process')
    def no_base(*args,**kwargs):calls['base']+=1;raise AssertionError('No original model weights in fresh process')
    def create():calls['factory']+=1;return factory()
    with patch.object(SourceSession,'assay_block',forbidden),patch.object(DirectoryAssay,'read',forbidden), \
         patch.object(source,'aligned_read',forbidden),patch.object(loader,'load_base',no_base):
        system=load_system(data['bundle'],backbone_factory=create,expected_image_spec=data['image_spec'],
            limits=limits(),ledger=Ledger(),device='cpu',architecture='constructed_fake')
        h=hcase_her2st(data['H_params'],limits=limits(),ledger=Ledger(),deadline=time.monotonic()+30.)
        view=HOnlySession({h.case_id:h},limits=limits(),ledger=Ledger())
        if hasattr(view,'assay_block') or hasattr(view,'assays'):raise AssertionError('RNA interface exposed')
        scene=system.prepare(view,(h.case_id,),directory/'bank',time.monotonic()+30.)[0]
        prediction=system.predict(scene)
        torch.testing.assert_close(system.predict(scene,support_indices=[2,0],gene_indices=[2,0]),
            prediction[[2,0]][:,[2,0]],rtol=0,atol=0)
        np.save(directory/'newH.npy',prediction.numpy(),allow_pickle=False)
    write(directory/'receipt.json',dict(calls=calls,new_H_only=True,own_public_bundle=True,
        subset_exact_from_full_scene=True,actual_project_imports=imports()))


def main():
    global ARTIFACTS
    p=argparse.ArgumentParser();p.add_argument('--artifact-dir',required=True);p.add_argument('--fresh-child')
    args=p.parse_args()
    if args.fresh_child:return fresh_child(args.fresh_child,args.artifact_dir)
    ARTIFACTS=Path(args.artifact_dir);ARTIFACTS.mkdir(exist_ok=True)
    started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ConstructedTests))
    project_imports=set(imports())
    for receipt in ARTIFACTS.rglob('receipt.json'):
        if receipt.parent.name=='fresh_child':
            project_imports.update(json.loads(receipt.read_text(encoding='utf8')).get('actual_project_imports',[]))
    write(ARTIFACTS/'test_result.json',dict(schema='virtualst.projection.constructed.v001',
        testsRun=result.testsRun,successful=result.wasSuccessful(),failures=len(result.failures),
        errors=len(result.errors),elapsed_seconds=time.monotonic()-started,
        observations=OBS,actual_project_imports=sorted(project_imports),
        runtime=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
            CPU_only=True,threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads()),
        failure_details=[(str(t),tb) for t,tb in result.failures+result.errors],
        scope='NEW necessary small invented equations/actual API only; no efficacy claim'))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
