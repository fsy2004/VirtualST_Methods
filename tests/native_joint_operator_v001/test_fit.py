"""Independent complete neural-gradient and fitting-boundary contracts."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from joint_fixture import (BASE_REFERENCE,backbone_factory,make_batch,make_cases,
    cases_three_patients,block_manifest,make_joint_model,make_compiled_joint)
from virtualst.native_joint_operator_v001.contracts import (
    JointOperatorConfig,NativeTrainingCase,CompiledJointState,SolverConfig,
)
from virtualst.native_joint_operator_v001.training import accumulate_joint_gradients,FitConfig
import virtualst.native_joint_operator_v001.calibration as calibration
import virtualst.native_joint_operator_v001.training as engine
from virtualst.native_joint_operator_v001.calibration import (
    JointEnvelopeFitConfig,fit_joint_envelope,fit_joint_direct_control,
)
from virtualst.native_joint_operator_v001.persistence import load_h_only
from virtualst.native_relation_v002.preprocessing import align_case


def joint_config(mode='query'):
    return JointOperatorConfig(width=8,heads=2,probe_width=2,code_width=4,seed=37,
                              mode=mode,operator_ridge=.1,operator_pooling=1.)


def fit_config():
    return JointEnvelopeFitConfig(seconds=150,base_config=FitConfig(seconds=55,
        warmup_steps=1,joint_steps=1,terminal_steps=1,weight_decay=0.),
        solver_config=SolverConfig(ridge=.1,outer_steps=8,inner_steps=8,certificate_shrinks=4),
        basis_anchors=1)


def split_cases():
    cases=tuple(sorted(cases_three_patients(),key=lambda c:(c.patient_id,c.case_id)))
    return cases,tuple(c for c in cases if c.patient_id in ('p1','p2')),tuple(c for c in cases if c.patient_id=='p3')


def stub(base):
    return SimpleNamespace(model=base,report=dict(complete_predictor=True,status='NO_FIT_CONSTRUCTED_STUB'),checkpoint=None)


def dense_block_objective(model,cases,direct_weight):
    """Independent whole autograd graph and assembled joint block normal solve."""
    patients=tuple(sorted({c.patient_id for c in cases}));P=len(patients)
    aligned={c.case_id:align_case(c,model.preprocessing) for c in cases}
    denom={p:sum(int(aligned[c.case_id][1].sum()) for c in cases if c.patient_id==p) for p in patients}
    all_G={};all_c={};D=model.config.dimension
    if model.config.mode!='direct':
        probes={c.case_id:model.probe(c.image) for c in cases}
        for patient in patients:
            own=[c for c in cases if c.patient_id==patient]
            z=torch.cat([probes[c.case_id] for c in own])
            y=torch.cat([aligned[c.case_id][0] for c in own]);mask=torch.cat([aligned[c.case_id][1] for c in own])
            Gs=[];cs=[]
            for g in range(len(model.gene_ids)):
                selected=z[mask[:,g]];target=y[mask[:,g],g]
                if len(selected)<2:
                    Gs.append(z.new_zeros((D,D))+z.sum()*0);cs.append(z.new_zeros(D)+z.sum()*0)
                else:
                    x=selected-selected[0];x=x-x.mean(0)
                    e=target-target[0];e=e-e.mean()
                    Gs.append(x.T@x/len(x));cs.append((x*e[:,None]).sum(0)/len(x))
            all_G[patient]=torch.stack(Gs);all_c[patient]=torch.stack(cs)
    total=next(model.parameters()).new_zeros((),dtype=torch.float64)
    for patient in patients:
        if model.config.mode!='direct':
            refs=[p for p in patients if p!=patient];omega=1/len(refs)
            eye=torch.eye(D,dtype=torch.float64);zero=torch.zeros_like(eye)
            lam,tau=model.config.operator_ridge,model.config.operator_pooling
            betas=[]
            for g in range(len(model.gene_ids)):
                blocks=[[(lam+tau)*eye]+[-omega*tau*eye for p in refs]]
                for i,p in enumerate(refs):
                    blocks.append([-omega*tau*eye]+[
                        omega*(all_G[p][g]+tau*eye) if j==i else zero for j in range(len(refs))])
                matrix=torch.cat([torch.cat(row,dim=1) for row in blocks],dim=0)
                rhs=torch.cat([torch.zeros(D,dtype=torch.float64)]+[omega*all_c[p][g] for p in refs])
                betas.append(torch.linalg.solve(matrix,rhs)[:D])
            codes=model.codes_from_beta(torch.stack(betas))
        for case in [c for c in cases if c.patient_id==patient]:
            encoded=model.encode(case.image)
            if model.config.mode=='direct':direct=mean=torch.nn.functional.softplus(encoded.ellD)
            else:mean,direct=model.means_from_codes(encoded,codes)
            y,mask=aligned[case.case_id]
            total=total+((mean[mask]-y[mask]).square().sum()
                        +direct_weight*(direct[mask]-y[mask]).square().sum())/(P*denom[patient]*model.global_scale_squared)
    return total


class JointFitTests(unittest.TestCase):
    def test_interrupted_moment_solve_adjoint_and_reference_work_is_retained(self):
        for name,prefix,work in (
            ('compile_contrast_moments','moments_',dict(probe_case_forwards=2)),
            ('solve_joint','solve_',dict(K_factorization_attempts=3)),
            ('joint_adjoint','adjoint_',dict(adjoint_A_backsolve_attempts=1)),
            ('reference_vjp','reference_',dict(probe_case_backwards=1))):
            with self.subTest(stage=name):
                cases=make_cases();model=make_joint_model(cases=cases)
                caches={c.case_id:model.encoder.prefix_cache(c.image) for c in cases}
                costs={};error=FloatingPointError('injected partial work');error.costs=work
                with patch.object(engine,name,side_effect=error),self.assertRaises(FloatingPointError):
                    accumulate_joint_gradients(model,cases,model.preprocessing,caches,costs=costs)
                self.assertEqual(costs[prefix+'calls_attempted'],1)
                self.assertEqual(costs[prefix+'calls_failed'],1)
                for key,value in work.items():self.assertEqual(costs[prefix+'interrupted_'+key],value)

    def test_all_model_dense_block_gradient_matches_streamed_all_modes(self):
        cases=tuple(sorted(cases_three_patients(),key=lambda c:(c.patient_id,c.case_id)))
        for mode in ('query','readout','direct'):
            with self.subTest(mode=mode):
                dense=make_joint_model(mode,cases);streamed=make_joint_model(mode,cases)
                for (name,a),(other,b) in zip(dense.named_parameters(),streamed.named_parameters()):
                    self.assertEqual(name,other);torch.testing.assert_close(a,b,rtol=0,atol=0)
                dense.eval();streamed.eval()
                objective=dense_block_objective(dense,cases,.3);objective.backward()
                caches={c.case_id:streamed.encoder.prefix_cache(c.image) for c in cases};costs={}
                actual=accumulate_joint_gradients(streamed,cases,streamed.preprocessing,caches,
                    direct_weight=.3,warmup=False,deadline=math.inf,costs=costs)
                self.assertAlmostEqual(float(objective.detach()),actual['objective'],places=11)
                gradients={name:p.grad for name,p in dense.named_parameters()}
                nonzero=0
                for name,p in streamed.named_parameters():
                    expected=gradients[name]
                    if expected is None:
                        self.assertTrue(p.grad is None or not bool(p.grad.any()),name)
                    else:
                        self.assertIsNotNone(p.grad,name)
                        torch.testing.assert_close(p.grad,expected,rtol=3e-6,atol=3e-9,msg=name)
                        nonzero+=int(bool(expected.abs().sum()>0))
                self.assertGreater(nonzero,10)
                self.assertEqual(costs.get('episode_joint_solves',0),0 if mode=='direct' else 3)
                self.assertEqual(costs.get('complete_reference_vjps',0),0 if mode=='direct' else 1)

    def test_warmup_freezes_local_context_probes_and_retains_direct_learning(self):
        cases=make_cases();model=make_joint_model(cases=cases)
        model.set_image_adaptation(False);model.set_relation_learning(False)
        names=dict(model.named_parameters())
        self.assertTrue(any(name.startswith('context_probe.') for name in names))
        for name,p in names.items():
            if name.startswith(('context_probe.','probe_')):self.assertFalse(p.requires_grad,name)
            if name.startswith('direct_adapter.'):self.assertTrue(p.requires_grad,name)
        caches={c.case_id:model.encoder.prefix_cache(c.image) for c in cases};costs={}
        info=accumulate_joint_gradients(model,cases,model.preprocessing,caches,warmup=True,costs=costs)
        self.assertFalse(info['reference_pass'])
        self.assertEqual(costs.get('episode_joint_solves',0),0)
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()>0)
                            for name,p in names.items() if name.startswith('direct_adapter.')))
        self.assertTrue(all(p.grad is None for p in model.image_parameters()))

    def test_complete_fit_excludes_C_and_exports_exact_fresh_H(self):
        cases,B,C=split_cases();predicted=set()
        original_forward=calibration.decompose_joint_batch;original_align=calibration.align_case
        def forward(model,H,*a,**k):
            predicted.add(H.case_id);return original_forward(model,H,*a,**k)
        def align(case,*a,**k):
            self.assertEqual(predicted,{c.case_id for c in C})
            return original_align(case,*a,**k)
        rng=torch.random.get_rng_state().clone()
        with tempfile.TemporaryDirectory(prefix='jco_fitted_') as temporary:
            destination=Path(temporary)/'predictor'
            with patch.object(calibration,'decompose_joint_batch',side_effect=forward),patch.object(calibration,'align_case',side_effect=align):
                result=fit_joint_envelope(cases,B_patient_ids=('p1','p2'),block_manifest=block_manifest(B),
                    backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,joint_config=joint_config(),
                    panel_size=4,config=fit_config(),export_directory=destination)
            self.assertTrue(result.report['complete_predictor'],result.report)
            self.assertEqual(result.report['status'],'COMPLETE')
            self.assertEqual(result.report['base_fit']['costs']['committed_steps'],3)
            self.assertTrue(result.report['calibration']['strict'])
            self.assertEqual(result.model.base_model.preprocessing.metadata['training_patient_ids'],['p1','p2'])
            self.assertEqual(result.model.base_model.compiled_state.training_patient_ids,('p1','p2'))
            self.assertEqual(result.model.base_model.compiled_state.operator_ids,('joint_native_contrast',))
            image=make_batch('new_joint_H','new_patient',offset=.27)
            expected=result.model.predict_mean(image)
            restored,_=load_h_only(destination,backbone_factory=backbone_factory)
            torch.testing.assert_close(restored.predict_mean(image),expected,rtol=0,atol=0)
            self.assertEqual(restored.prediction_identity(),result.model.prediction_identity())
            output=Path(temporary)/'fresh.npy'
            child="""
import sys,numpy as np,torch
torch.set_num_threads(1)
from joint_fixture import backbone_factory,make_batch
from virtualst.native_joint_operator_v001.persistence import load_h_only
model,_=load_h_only(sys.argv[1],backbone_factory=backbone_factory)
np.save(sys.argv[2],model.predict_mean(make_batch('new_joint_H','new_patient',offset=.27)).numpy(),allow_pickle=False)
"""
            fresh=subprocess.run([sys.executable,'-c',child,str(destination),str(output)],
                env=os.environ.copy(),capture_output=True,text=True,timeout=60)
            self.assertEqual(fresh.returncode,0,(fresh.stdout+fresh.stderr)[-8000:])
            np.testing.assert_array_equal(np.load(output,allow_pickle=False),expected.numpy())
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_low_patient_full_F_direct_and_common_panel_control(self):
        cases=make_cases();base=make_compiled_joint('direct',cases)
        with patch.object(calibration,'fit_joint_dictionary',return_value=stub(base)) as fitted:
            result=fit_joint_envelope(cases,B_patient_ids=('p1',),block_manifest={},
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,joint_config=joint_config(),
                panel_size=4,config=fit_config())
        self.assertTrue(result.report['complete_predictor'],result.report)
        self.assertEqual(result.report['status'],'DIRECT_LOW_PATIENT_MODE')
        self.assertEqual(fitted.call_args.kwargs['joint_config'].mode,'direct')
        self.assertEqual({c.patient_id for c in fitted.call_args.args[0]},{'p1','p2'})
        self.assertEqual(result.model.coefficients.shape[1],0)
        with patch.object(calibration,'fit_joint_dictionary',return_value=stub(base)) as fitted:
            control=fit_joint_direct_control(cases,panel_gene_ids=tuple(reversed(base.gene_ids)),
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,joint_config=joint_config(),
                config=fit_config().base_config)
        self.assertTrue(control.report['control']['independent'])
        self.assertEqual(fitted.call_args.kwargs['joint_config'].mode,'direct')
        self.assertEqual({c.patient_id for c in fitted.call_args.args[0]},{'p1','p2'})

    def test_unusable_C_finishes_explicit_zero_but_bad_replay_is_incomplete(self):
        cases,B,C=split_cases();base=make_compiled_joint(cases=B)
        absent=tuple(NativeTrainingCase(c.image,('absent_gene',),torch.ones((c.image.n_supports,1),dtype=torch.float64),
                         torch.ones((c.image.n_supports,1),dtype=torch.bool)) for c in C)
        with patch.object(calibration,'fit_joint_dictionary',return_value=stub(base)):
            result=fit_joint_envelope(B+absent,B_patient_ids=('p1','p2'),block_manifest=block_manifest(B),
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,joint_config=joint_config(),
                panel_size=4,config=fit_config())
        self.assertTrue(result.report['complete_predictor'],result.report)
        self.assertEqual(result.report['status'],'DIRECT_NO_CALIBRATION_MODE')
        self.assertFalse(bool(result.model.coefficients.any()))
        def wrong_identity(model,*a,**k):
            state=model.compiled_state;codes=state.codes
            index=torch.nonzero(state.available)[0];codes[index[0],index[1],0]+=.1
            return CompiledJointState(state.operator_ids,state.training_patient_ids,state.gene_ids,
                codes,state.available,state.model_identity,state.metadata)
        base=make_compiled_joint(cases=B)
        with patch.object(calibration,'fit_joint_dictionary',return_value=stub(base)),patch.object(calibration,'compile_joint_codes',side_effect=wrong_identity):
            result=fit_joint_envelope(cases,B_patient_ids=('p1','p2'),block_manifest=block_manifest(B),
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,joint_config=joint_config(),
                panel_size=4,config=fit_config())
        self.assertIsNone(result.model)
        self.assertFalse(result.report['complete_predictor'])
        self.assertIsNotNone(result.checkpoint)


if __name__=='__main__':unittest.main()
