"""NEW local-field integration/gradient contracts; authored UNEXECUTED."""
import copy
import random
import unittest
import numpy as np
import torch

from _field_fixtures import field_fixture
from virtualst.native_response_field_v001.learning import fit_native_field,joint_field
from virtualst.native_response_field_v001.model import FieldPredictor
from virtualst.native_response_optimized_v001.learning import _adaptive,_initialize,native_backward
from virtualst.native_response_optimized_v001.contracts import tensor_record


def gradients(model):
    return {n:None if p.grad is None else p.grad.detach().clone()
        for n,p in model.named_parameters() if p.requires_grad}


class LocalFieldLearningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_count_units_cannot_change_together_and_empty_fit_cannot_deploy(self):
        x=field_fixture('field_units_completion');model=x['model']
        try:
            with torch.no_grad():model.s_Z.mul_(2);model.c_R.mul_(2)
            with self.assertRaisesRegex(ValueError,'units are frozen'):model._field_guard()
            with torch.no_grad():model.s_Z.div_(2);model.c_R.div_(2)
            model._field_guard()
            with torch.no_grad():nu=float(model.scale(x['prepared']))
            energy=dict(complete=True,B_case_ids=list(x['B']),value=nu,preparation_identity=x['prep'].identity,
                field_spec=x['field_spec'].to_dict(),S=tensor_record(model.S),U=tensor_record(model.U),
                context_weight=tensor_record(model.context_weight),context_bias=tensor_record(model.context_bias))
            flags={n:p.requires_grad for n,p in model.named_parameters()}
            modes={n:m.training for n,m in model.named_modules()}
            with self.assertRaises(ValueError):
                FieldPredictor(model,x['prep'],0.,nu,dict(complete=True,stages=[],energy=energy))
            self.assertEqual(flags,{n:p.requires_grad for n,p in model.named_parameters()})
            self.assertEqual(modes,{n:m.training for n,m in model.named_modules()})
        finally:x['engine'].close()

    def test_all_B_native_reverse_matches_one_complete_graph_including_S_and_nu(self):
        x=field_fixture('field_full_gradient');model=x['model'];prep=x['prep']
        try:
            with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                model.zero_grad(set_to_none=True);nu=model.scale(x['prepared']);loss=0.
                for cid in prep.B_case_ids:
                    pc=x['prepared'][cid]
                    # Full actual row-tail graph is the independent dense route;
                    # production reverses a compact leaf then replays each tail.
                    adaptive=torch.cat([model.adaptive_rows(pc,x['bank'],r,min(pc.n_supports,r+x['limits'].row_block))
                        for r in range(0,pc.n_supports,x['limits'].row_block)])
                    u,report=model.coordinates(adaptive,pc,nu,deadline=x['deadline'])
                    self.assertTrue(report['complete'])
                    hidden=model.baseline_hidden(pc,x['bank'],x['limits'],x['deadline'])
                    f,_=model.readout(u,hidden,0,pc.n_supports,0,len(prep.gene_ids))
                    yrows=[];mrows=[]
                    for r0 in range(0,pc.n_supports,x['limits'].row_block):
                        ys=[];ms=[];r1=min(pc.n_supports,r0+x['limits'].row_block)
                        for g0 in range(0,len(prep.gene_ids),x['limits'].gene_block):
                            yy,mm=x['session'].assay_block(cid,r0,r1,prep.gene_ids[g0:g0+x['limits'].gene_block])
                            ys.append(yy);ms.append(mm)
                        yrows.append(torch.cat(ys,1));mrows.append(torch.cat(ms,1))
                    y=torch.cat(yrows);mask=torch.cat(mrows)
                    target=torch.where(mask,y,torch.zeros_like(y))
                    residual=torch.where(mask,(f-target)/float(prep.c_B),torch.zeros_like(f))
                    loss=loss+residual.square().sum()/(len(prep.B_patient_ids)*prep.patient_D[pc.patient_id])
                loss.backward();expected=gradients(model);value=float(loss.detach())
                model.zero_grad(set_to_none=True)
                actual,_=native_backward(model,x['prepared'],x['bank'],x['session'],limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'])
                found=gradients(model);self.assertAlmostEqual(actual,value,delta=1e-10)
                self.assertEqual(set(found),set(expected))
                for name in expected:
                    with self.subTest(parameter=name):
                        self.assertEqual(found[name] is None,expected[name] is None)
                        if expected[name] is not None:
                            image32=expected[name].dtype==torch.float32
                            torch.testing.assert_close(found[name],expected[name],
                                atol=2e-7 if image32 else 2e-9,rtol=3e-4 if image32 else 2e-6)
                self.assertGreater(float(found['S'].abs().max()),1e-10)
                self.assertGreater(float(found['W'].abs().max()),1e-10)
                self.assertGreater(float(found['U'].abs().max()),1e-10)
        finally:x['engine'].close()

    def test_U_only_initializer_preserves_W_S_reader_precision_and_image_state(self):
        x=field_fixture('field_U_only');model=x['model']
        try:
            teachers={cid:torch.linspace(-.2,.6,pc.n_supports,dtype=torch.float64)[:,None]
                for cid,pc in x['prepared'].items()}
            before={n:tensor_record(p) for n,p in model.named_parameters() if n!='U'}
            old_U=model.U.detach().clone()
            with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                updates=_initialize(model,teachers,x['prepared'],x['bank'],x['session'],x['config'],x['limits'],x['ledger'],x['deadline'])
            self.assertEqual(len(updates),x['config'].initializer_steps)
            self.assertTrue(all(u['status']=='COMMITTED' for u in updates))
            self.assertEqual(before,{n:tensor_record(p) for n,p in model.named_parameters() if n!='U'})
            self.assertFalse(torch.equal(old_U,model.U.detach()))
        finally:x['engine'].close()

    def test_late_joint_failure_restores_new_W_S_U_and_execution_state(self):
        x=field_fixture('field_joint_rollback');model=x['model']
        try:
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            flags={n:p.requires_grad for n,p in model.named_parameters()}
            torch_rng=torch.get_rng_state().clone();python_rng=random.getstate();numpy_rng=copy.deepcopy(np.random.get_state())
            def fail(stage,index,current):
                current.reader_hidden.weight.requires_grad_(False)
                torch.rand(2);random.random();np.random.random()
                raise RuntimeError('invented post-proposal field failure')
            with self.assertRaisesRegex(RuntimeError,'post-proposal field'):
                with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                    joint_field(model,x['prepared'],x['bank'],x['session'],x['config'],x['limits'],x['ledger'],x['deadline'],failure_hook=fail)
            for n,p in model.named_parameters():self.assertTrue(torch.equal(before[n],p.detach()),n)
            self.assertEqual(flags,{n:p.requires_grad for n,p in model.named_parameters()})
            self.assertTrue(torch.equal(torch_rng,torch.get_rng_state()));self.assertEqual(python_rng,random.getstate())
            actual=np.random.get_state();self.assertEqual(numpy_rng[0],actual[0]);np.testing.assert_array_equal(numpy_rng[1],actual[1]);self.assertEqual(numpy_rng[2:],actual[2:])
        finally:x['engine'].close()

    def test_public_invented_field_fit_completes_teachers_B_risk_and_C_seal(self):
        x=field_fixture('field_public_fit',model=False)
        try:
            predictor,receipt=fit_native_field(x['session'],x['bank'],x['B'],x['C'],engine=x['engine'],
                config=x['config'],field_spec=x['field_spec'],field_config=x['field_config'],
                limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'],directory=x['directory']/'fit')
            self.assertTrue(receipt['complete']);self.assertTrue(receipt['teachers_in_deployment'] is False)
            self.assertTrue(receipt['calibration']['all_predictions_before_targets'])
            self.assertTrue(receipt['energy']['complete']);predictor.validate()
            self.assertFalse(hasattr(predictor.model,'V'))
            self.assertEqual(tuple(predictor.model.W.shape),(3,2))
            self.assertTrue(all(not p.requires_grad for p in predictor.model.parameters()))
        finally:x['engine'].close()


if __name__=='__main__':unittest.main()
