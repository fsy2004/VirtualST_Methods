"""Actual complete old-state A1 tensor joint update and rollback contracts."""
import copy
from dataclasses import replace
import random
import unittest
import numpy as np
import torch

from _energy_fixtures import energy_fixture
from virtualst.native_response_energy_replay_v001.learning import (
    joint_energy_replay,fit_native_energy_replay)
from virtualst.native_response_tensor_metric_v001.metric import build_tensor_proposal
from virtualst.native_response_field_v001.atlas import project_charts
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.learning import native_backward
from virtualst.native_response_optimized_v001.contracts import IncompleteFit,tensor_record


class EnergyLearningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_joint_uses_complete_old_native_covector_and_old_manifold_state(self):
        x=energy_fixture('el_order');model=x['model']
        try:
            with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                model.zero_grad(set_to_none=True)
                native_backward(model,x['prepared'],x['bank'],x['session'],
                    limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'])
                old={name:tensor_record(v) for name,v in model.named_parameters()}
                with torch.no_grad():
                    expected_U,_=build_tensor_proposal(model,x['prepared'],
                        tensor_config=x['tensor_config'],config=x['config'],
                        limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'])
                    expected_W=project_frame(model.W,model.W.grad,x['config'].frame_learning_rate)
                    expected_S=project_charts(model.S,model.S.grad,
                        x['field_config'].atlas_chart_learning_rate,spec=x['field_spec'])
                updates,tensors,energies=joint_energy_replay(model,x['prepared'],x['bank'],
                    x['session'],x['config'],x['limits'],x['ledger'],x['deadline'],
                    tensor_config=x['tensor_config'],energy_config=x['energy_config'])
                self.assertEqual(len(updates),1);self.assertEqual(len(tensors),1)
                self.assertEqual(len(energies),1)
                self.assertEqual(updates[0]['stage'],'native_energy_replay_joint')
                self.assertEqual(energies[0]['proof']['old_state']['parameters'],old)
                self.assertEqual(energies[0]['proof']['gradient_records']['U'],
                    tensors[0]['proof']['old_state']['native_covector'])
                for actual,expected in ((model.U,expected_U),(model.W,expected_W),(model.S,expected_S)):
                    torch.testing.assert_close(actual,expected,atol=2e-11,rtol=2e-11)
                self.assertNotEqual(tensor_record(model.context_weight),old['context_weight'])
                self.assertEqual(x['ledger'].counts['optimizer_commits'],1)
        finally:
            x['engine'].close()

    def test_late_failure_restores_parameters_gradients_flags_modes_and_RNG_without_proofs(self):
        x=energy_fixture('el_rollback');model=x['model']
        try:
            model.U.grad=torch.full_like(model.U,.125)
            params={n:p.detach().clone() for n,p in model.named_parameters()}
            buffers={n:p.detach().clone() for n,p in model.named_buffers()}
            grads={n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()}
            flags={n:p.requires_grad for n,p in model.named_parameters()}
            modes={n:m.training for n,m in model.named_modules()}
            trng=torch.get_rng_state().clone();prng=random.getstate()
            nrng=copy.deepcopy(np.random.get_state())
            updates=[];tensors=[];energies=[]
            def fail(stage,index,current):
                self.assertEqual(stage,'native_energy_replay_joint')
                current.reader_hidden.weight.requires_grad_(False);current.train(False)
                torch.rand(2);random.random();np.random.random()
                raise RuntimeError('invented A1 post-proposal failure')
            with self.assertRaisesRegex(RuntimeError,'A1 post-proposal'):
                with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                    joint_energy_replay(model,x['prepared'],x['bank'],x['session'],
                        x['config'],x['limits'],x['ledger'],x['deadline'],
                        tensor_config=x['tensor_config'],energy_config=x['energy_config'],
                        failure_hook=fail,updates=updates,tensor_proofs=tensors,energy_proofs=energies)
            self.assertEqual(updates,[]);self.assertEqual(tensors,[]);self.assertEqual(energies,[])
            for n,p in model.named_parameters():
                self.assertTrue(torch.equal(params[n],p.detach()),n)
                if grads[n] is None:self.assertIsNone(p.grad,n)
                else:self.assertTrue(torch.equal(grads[n],p.grad),n)
            for n,p in model.named_buffers():self.assertTrue(torch.equal(buffers[n],p.detach()),n)
            self.assertEqual(flags,{n:p.requires_grad for n,p in model.named_parameters()})
            self.assertEqual(modes,{n:m.training for n,m in model.named_modules()})
            self.assertTrue(torch.equal(trng,torch.get_rng_state()))
            self.assertEqual(prng,random.getstate())
            now=np.random.get_state();self.assertEqual(nrng[0],now[0])
            np.testing.assert_array_equal(nrng[1],now[1]);self.assertEqual(nrng[2:],now[2:])
            self.assertEqual(x['ledger'].counts.get('optimizer_commits',0),0)
            self.assertEqual(x['ledger'].counts['optimizer_rollbacks'],1)
        finally:
            x['engine'].close()

    def test_last_case_old_state_mutation_rolls_back_and_publishes_no_proof(self):
        x=energy_fixture('el_mutation');model=x['model']
        try:
            old={n:p.detach().clone() for n,p in model.named_parameters()}
            calls=[];updates=[];tensors=[];energies=[]
            def hook(stage,cid,current):
                calls.append(cid)
                if cid==min(x['B']):
                    with torch.no_grad():current.context_bias.add_(.125)
            with self.assertRaisesRegex(ValueError,'(?i)(old.state|fingerprint|identity|changed)'):
                with x['bank'].lease(x['B']),x['session'].lease(x['B'],include_assays=True):
                    joint_energy_replay(model,x['prepared'],x['bank'],x['session'],
                        x['config'],x['limits'],x['ledger'],x['deadline'],
                        tensor_config=x['tensor_config'],energy_config=x['energy_config'],
                        replay_hook=hook,updates=updates,tensor_proofs=tensors,energy_proofs=energies)
            self.assertEqual(calls,list(reversed(sorted(x['B']))))
            for n,p in model.named_parameters():self.assertTrue(torch.equal(old[n],p.detach()),n)
            self.assertEqual(updates+tensors+energies,[])
            self.assertEqual(x['ledger'].counts['optimizer_rollbacks'],1)
            self.assertEqual(x['ledger'].counts.get('optimizer_commits',0),0)
        finally:
            x['engine'].close()

    def test_extra_budget_rejects_before_optimizer_snapshot_or_native_backward(self):
        x=energy_fixture('el_budget');model=x['model']
        try:
            old={n:tensor_record(p) for n,p in model.named_parameters()}
            with self.assertRaisesRegex(IncompleteFit,'(?i)(energy|budget)'):
                joint_energy_replay(model,x['prepared'],x['bank'],x['session'],
                    x['config'],x['limits'],x['ledger'],x['deadline'],
                    tensor_config=x['tensor_config'],
                    energy_config=replace(x['energy_config'],max_extra_bytes=1))
            self.assertEqual(x['ledger'].counts.get('optimizer_attempts',0),0)
            self.assertEqual(x['ledger'].counts.get('B_energy_prepasses',0),0)
            self.assertEqual(x['ledger'].counts.get('tensor_metric_original_guard_attempts',0),0)
            self.assertEqual(old,{n:tensor_record(p) for n,p in model.named_parameters()})
        finally:
            x['engine'].close()

    def test_public_case_tape_limit_rejects_before_fit_directory(self):
        x=energy_fixture('el_case_limit',model=False)
        try:
            output=x['directory']/'badfit'
            with self.assertRaisesRegex(ValueError,'case count'):
                fit_native_energy_replay(x['session'],x['bank'],x['B'],x['C'],
                    engine=x['engine'],config=x['config'],field_spec=x['field_spec'],
                    field_config=x['field_config'],tensor_config=x['tensor_config'],
                    energy_config=replace(x['energy_config'],max_cases=1),limits=x['limits'],
                    ledger=x['ledger'],deadline=x['deadline'],directory=output)
            self.assertFalse(output.exists());self.assertEqual(x['ledger'].counts.get('fit_entries',0),0)
        finally:
            x['engine'].close()


if __name__=='__main__':
    unittest.main()
