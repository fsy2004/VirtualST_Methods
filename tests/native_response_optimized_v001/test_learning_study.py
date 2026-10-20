"""Independent complete-graph/replay and genuine four-fit workflow obligations."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy as np
import torch

from _fixtures import BASE,ROOT,OUT,factory,make_session
from virtualst.native_response_optimized_v001.contracts import Ledger,tensor_record,stable_id
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_H
from virtualst.native_response_optimized_v001.model import ResidualPredictor
from virtualst.native_response_optimized_v001.learning import (fit_native,native_backward,_snapshot,_rollback,_transaction,_optimizer,_risk)
from virtualst.native_response_optimized_v001.operator import project_frame,project_sphere
from virtualst.native_response_optimized_v001.study import StudyPlan,run_study,score_saved,predict_native
from virtualst.native_response_optimized_v001.persistence import preflight_h_only,load_h_only


def _grads(model):return {n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters() if p.requires_grad}

class LearningStudyContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_complete_all_B_graph_and_replay_every_active_gradient_and_mixed_update(self):
        directory,session,stores,config,limits,ledger=make_session('allB_grad')
        deadline=time.monotonic()+120
        engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),('b0','b1','b2','c0'),directory/'bank',deadline)
        predictor,receipt=fit_native(session,bank,('b0','b1','b2'),('c0',),engine=engine,config=config,limits=limits,ledger=ledger,deadline=deadline,directory=directory/'fit')
        deployed=predictor.model;prep=deployed.prep
        model=ResidualPredictor(prep,config,engine,deployed.baseline,deployed.V.detach().clone(),float(deployed.s_Z),mode='inverse')
        model.load_state_dict(deployed.state_dict(),strict=True)
        prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in prep.B_case_ids}
        baseline={n:tensor_record(p) for n,p in model.baseline.named_parameters()}
        initial=_snapshot(model,None)
        def dense(detach=False):
            model.zero_grad(set_to_none=True)
            nu=model.scale(prepared)
            if detach:nu=nu.detach()
            loss=0.
            for cid in prep.B_case_ids:
                pc=prepared[cid];n=len(pc.hcase.support_ids)
                # Independent full image graph and full invented NG readout.
                a=torch.cat([model.adaptive_rows(pc,bank,r,min(n,r+limits.row_block)) for r in range(0,n,limits.row_block)])
                z,report=model.coordinates(a,pc,nu,deadline=deadline);self.assertTrue(report['complete'])
                h=model.baseline_hidden(pc,bank,limits,deadline)
                d0=model.baseline.readout(h,0,len(prep.gene_ids)).detach()
                f=torch.relu(d0+float(model.c_R)*(z@model.V.T))
                yrows=[];mrows=[]
                for r0 in range(0,n,limits.row_block):
                    yy=[];mm=[]
                    for g0 in range(0,len(prep.gene_ids),limits.gene_block):
                        yb,mb=session.assay_block(cid,r0,min(n,r0+limits.row_block),prep.gene_ids[g0:g0+limits.gene_block]);yy.append(yb);mm.append(mb)
                    yrows.append(torch.cat(yy,1));mrows.append(torch.cat(mm,1))
                y,m=torch.cat(yrows),torch.cat(mrows)
                loss=loss+((f[m]-y[m])/float(prep.c_B)).square().sum()/prep.patient_D[pc.hcase.patient_id]/len(prep.B_patient_ids)
            loss.backward();return float(loss),_grads(model)
        with session.lease(tuple(prepared),include_assays=True):
            dense_loss,dense_grads=dense()
            model.zero_grad(set_to_none=True)
            replay_loss,_=native_backward(model,prepared,bank,session,limits=limits,ledger=ledger,deadline=deadline)
            replay_grads=_grads(model)
            self.assertAlmostEqual(dense_loss,replay_loss,places=10)
            self.assertEqual(set(dense_grads),set(replay_grads))
            for name,gradient in dense_grads.items():
                self.assertEqual(gradient is None,replay_grads[name] is None,name)
                if gradient is not None:
                    self.assertTrue(torch.allclose(gradient,replay_grads[name],atol=2e-7 if gradient.dtype==torch.float32 else 2e-9,rtol=3e-4 if gradient.dtype==torch.float32 else 2e-6),name)
            _,detached=dense(True)
            self.assertGreater(float((dense_grads['U']-detached['U']).abs().max()),1e-10)
        self.assertEqual(baseline,{n:tensor_record(p) for n,p in model.baseline.named_parameters()})
        # One independent AdamW/projected proposal, including optimizer moments.
        _rollback(model,None,initial);model.zero_grad(set_to_none=True)
        with session.lease(tuple(prepared),include_assays=True):dense()
        opt=_optimizer(model,config);opt.step()
        with torch.no_grad():
            model.V.copy_(project_frame(model.V,model.V.grad,config.frame_learning_rate));model.U.copy_(project_sphere(model.U,model.U.grad,config.operator_learning_rate))
        expected={n:p.detach().clone() for n,p in model.named_parameters()};expected_mom=copy.deepcopy(opt.state_dict())
        _rollback(model,None,initial);model.zero_grad(set_to_none=True);opt2=_optimizer(model,config)
        with session.lease(tuple(prepared),include_assays=True):native_backward(model,prepared,bank,session,limits=limits,ledger=ledger,deadline=deadline)
        opt2.step()
        with torch.no_grad():
            model.V.copy_(project_frame(model.V,model.V.grad,config.frame_learning_rate));model.U.copy_(project_sphere(model.U,model.U.grad,config.operator_learning_rate))
        for name,p in model.named_parameters():self.assertTrue(torch.allclose(p,expected[name],atol=2e-7 if p.dtype==torch.float32 else 2e-9,rtol=3e-4 if p.dtype==torch.float32 else 2e-6),name)
        for index,state in expected_mom['state'].items():
            for key,value in state.items():self.assertTrue(torch.allclose(value,opt2.state_dict()['state'][index][key],atol=2e-7,rtol=3e-4),(index,key))

    def test_late_failure_rolls_back_parameters_moments_gradients_flags_and_rng(self):
        directory,session,stores,config,limits,ledger=make_session('late_rollback')
        deadline=time.monotonic()+120;engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),('b0','b1','b2','c0'),directory/'bank',deadline)
        predictor,_=fit_native(session,bank,('b0','b1','b2'),('c0',),engine=engine,config=config,limits=limits,ledger=ledger,deadline=deadline,directory=directory/'fit')
        deployed=predictor.model
        model=ResidualPredictor(deployed.prep,config,engine,deployed.baseline,deployed.V.detach().clone(),float(deployed.s_Z),mode='inverse')
        model.load_state_dict(deployed.state_dict(),strict=True)
        prepared={cid:prepare_H(session.case(cid),bank,model.prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in model.prep.B_case_ids}
        opt=_optimizer(model,config);before=_snapshot(model,opt)
        def inject(stage,index,model):
            with torch.no_grad():model.U.fill_(float('nan'))
            torch.rand(3)
            raise RuntimeError('deliberate late proposal failure')
        with self.assertRaisesRegex(RuntimeError,'deliberate late'):
            _transaction(model,opt,prepared,bank,session,config,limits,ledger,deadline,stage='deliberate',index=0,
                backward=lambda:native_backward(model,prepared,bank,session,limits=limits,ledger=ledger,deadline=deadline)[0],
                verify=lambda:_risk(model,prepared,bank,session,limits,ledger,deadline)[0],failure_hook=inject)
        after=_snapshot(model,opt)
        for key in ('parameters','buffers','gradients'):
            for name,value in before[key].items():
                self.assertEqual(value is None,after[key][name] is None)
                if value is not None:self.assertTrue(torch.equal(value,after[key][name]),(key,name))
        self.assertEqual(before['flags'],after['flags']);self.assertEqual(before['training'],after['training'])
        self.assertEqual(before['optimizer'],after['optimizer']);self.assertTrue(torch.equal(before['torch_rng'],after['torch_rng']))
        self.assertEqual(ledger.counts['optimizer_rollbacks'],1)

    def test_genuine_four_independent_fits_all_predictions_before_truth_and_fresh_saved_rescore(self):
        directory,session,stores,config,limits,ledger=make_session('four_arm')
        output=directory/'study';calls=[]
        def truth(cid):
            self.assertTrue((output/'prediction_seal.json').exists())
            seal=json.loads((output/'prediction_seal.json').read_text(encoding='utf-8'))
            self.assertEqual(sum(len(v) for v in seal['predictions'].values()),8)
            self.assertNotIn(cid,calls);calls.append(cid);return stores[cid]
        plan=StudyPlan('invented_four_arm_001',('b0','b1','b2'),('c0',),('h0','h1'))
        result=run_study(plan,session,factory=factory,base_reference=BASE,device='cpu',config=config,limits=limits,output_directory=output,total_seconds=180,truth_reader=truth)
        self.assertTrue(result['complete']);self.assertEqual(calls,['h0','h1'])
        self.assertEqual(len(result['fit_reports']),4);self.assertEqual(result['truth_read_calls'],{'h0':1,'h1':1})
        self.assertEqual(score_saved(output),result['score'])
        env=dict(__import__('os').environ);env['PYTHONPATH']=str(ROOT/'src')
        code='import json,sys;from virtualst.native_response_optimized_v001.study import score_saved;print(json.dumps(score_saved(sys.argv[1]),sort_keys=True))'
        child=subprocess.run([sys.executable,'-c',code,str(output)],env=env,capture_output=True,text=True,timeout=60)
        (directory/'fresh_rescore.stdout.txt').write_text(child.stdout,encoding='utf-8');(directory/'fresh_rescore.stderr.txt').write_text(child.stderr,encoding='utf-8')
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(json.loads(child.stdout),result['score'])
        events=result['resources']['events'];seal_index=next(i for i,e in enumerate(events) if e['phase']=='ALL_ARM_HELD_PREDICTIONS_SEALED')
        self.assertTrue(all(i>seal_index for i,e in enumerate(events) if e['phase']=='ORIGINAL_TRUTH_ENTRY'))
        self.assertFalse(result['score']['independent_confirmation']);self.assertEqual(result['score']['original_inputs_opened_by_rescore'],0)
        for counter in ('assay_physical_read_bytes','assay_logical_read_bytes','assay_read_returns'):
            self.assertGreater(result['resources']['counts'].get(counter,0),0,counter)
        self.assertIn('source_intake_at_entry',result)
        # A fresh load has no fitting assay capability; only H source is passed.
        checked=preflight_h_only(output/'models'/'optimized_inverse',limits=limits)
        loaded,engine=load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=Ledger(),deadline=time.monotonic()+60)
        supports=(session.case('h0').support_ids[-1],session.case('h0').support_ids[0]);genes=tuple(reversed(loaded.prep.gene_ids[:2]))
        subset=predict_native(loaded,engine,session.H_only(),'h0',limits=limits,ledger=Ledger(),deadline=time.monotonic()+60,directory=directory/'newH_subset',support_ids=supports,gene_ids=genes)
        full=np.load(directory/'newH_subset'/'full_mean.npy',allow_pickle=False)
        selected=np.load(directory/'newH_subset'/'requested_mean.npy',allow_pickle=False)
        self.assertTrue(np.array_equal(selected,full[np.ix_([2,0],[loaded.prep.gene_ids.index(g) for g in genes])]))
        self.assertTrue(subset['subset_after_complete_context_and_solve'])

if __name__=='__main__':unittest.main()
