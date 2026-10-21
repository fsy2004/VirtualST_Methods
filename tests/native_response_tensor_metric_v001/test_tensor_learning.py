"""Actual tensor-native updater order and complete rollback on invented RGB/counts."""
import copy
from dataclasses import replace
import random
import unittest
import numpy as np
import torch

from _tensor_fixtures import tensor_fixture
from virtualst.native_response_tensor_metric_v001.learning import joint_tensor_metric
from virtualst.native_response_tensor_metric_v001.metric import build_tensor_proposal
from virtualst.native_response_field_v001.atlas import project_charts
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.learning import native_backward
from virtualst.native_response_optimized_v001.contracts import IncompleteFit


class TensorLearningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_native_step_uses_old_context_and_complete_old_gradients(self):
        x = tensor_fixture('tn_order'); model = x['model']
        try:
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                model.zero_grad(set_to_none=True)
                native_backward(model, x['prepared'], x['bank'], x['session'],
                    limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                # Expected U is computed BEFORE any actual AdamW step. Comparing
                # the complete transaction exposes use of updated context.
                with torch.no_grad():
                    expected_U, expected_proof = build_tensor_proposal(model, x['prepared'],
                        tensor_config=x['tensor_config'], config=x['config'],
                        limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                    expected_W = project_frame(model.W, model.W.grad, x['config'].frame_learning_rate)
                    expected_S = project_charts(model.S, model.S.grad,
                        x['field_config'].atlas_chart_learning_rate, spec=x['field_spec'])
                old_context = model.context_weight.detach().clone()
                updates, proofs = joint_tensor_metric(model, x['prepared'], x['bank'],
                    x['session'], x['config'], x['limits'], x['ledger'], x['deadline'],
                    tensor_config=x['tensor_config'])
                self.assertEqual(len(updates), x['config'].joint_steps)
                self.assertEqual(len(proofs), x['config'].joint_steps)
                self.assertEqual(updates[0]['stage'], 'native_tensor_metric_joint')
                torch.testing.assert_close(model.U, expected_U, atol=2e-12, rtol=2e-12)
                torch.testing.assert_close(model.W, expected_W, atol=2e-12, rtol=2e-12)
                torch.testing.assert_close(model.S, expected_S, atol=2e-12, rtol=2e-12)
                self.assertFalse(torch.equal(model.context_weight, old_context))
                # The old-state certificate, not mutable cost counters/timing,
                # must agree on the actual geometry and arithmetic update.
                self.assertEqual(proofs[0]['proof']['old_state'], expected_proof['old_state'])
        finally:
            x['engine'].close()

    def test_late_failure_restores_every_state_and_publishes_no_commit_proof(self):
        x = tensor_fixture('tn_rollback'); model = x['model']
        try:
            before = {n:p.detach().clone() for n,p in model.named_parameters()}
            buffers = {n:p.detach().clone() for n,p in model.named_buffers()}
            flags = {n:p.requires_grad for n,p in model.named_parameters()}
            modes = {n:m.training for n,m in model.named_modules()}
            torch_rng = torch.get_rng_state().clone()
            python_rng = random.getstate(); numpy_rng = copy.deepcopy(np.random.get_state())
            updates, proofs = [], []
            def fail(stage, index, current):
                current.reader_hidden.weight.requires_grad_(False)
                current.train(False)
                torch.rand(2); random.random(); np.random.random()
                raise RuntimeError('invented tensor post-proposal failure')
            with self.assertRaisesRegex(RuntimeError, 'tensor post-proposal'):
                with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                    joint_tensor_metric(model, x['prepared'], x['bank'], x['session'],
                        x['config'], x['limits'], x['ledger'], x['deadline'],
                        tensor_config=x['tensor_config'], failure_hook=fail,
                        updates=updates, proofs=proofs)
            self.assertEqual(updates, []); self.assertEqual(proofs, [])
            for n,p in model.named_parameters():
                self.assertTrue(torch.equal(before[n], p.detach()), n)
            for n,p in model.named_buffers():
                self.assertTrue(torch.equal(buffers[n], p.detach()), n)
            self.assertEqual(flags, {n:p.requires_grad for n,p in model.named_parameters()})
            self.assertEqual(modes, {n:m.training for n,m in model.named_modules()})
            self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
            self.assertEqual(python_rng, random.getstate())
            state = np.random.get_state()
            self.assertEqual(numpy_rng[0], state[0])
            np.testing.assert_array_equal(numpy_rng[1], state[1])
            self.assertEqual(numpy_rng[2:], state[2:])
            self.assertEqual(x['ledger'].counts.get('optimizer_commits', 0), 0)
            self.assertEqual(x['ledger'].counts['optimizer_rollbacks'], 1)
        finally:
            x['engine'].close()

    def test_budget_rejects_before_snapshot_attempt_or_native_backward(self):
        x = tensor_fixture('tn_admit'); model = x['model']
        try:
            small = replace(x['tensor_config'], max_resident_bytes=1, external_reserved_bytes=0)
            before = {n:p.detach().clone() for n,p in model.named_parameters()}
            with self.assertRaises(IncompleteFit):
                joint_tensor_metric(model, x['prepared'], x['bank'], x['session'],
                    x['config'], x['limits'], x['ledger'], x['deadline'], tensor_config=small)
            self.assertEqual(x['ledger'].counts.get('optimizer_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('B_energy_prepasses', 0), 0)
            for n,p in model.named_parameters():
                self.assertTrue(torch.equal(before[n], p.detach()), n)
        finally:
            x['engine'].close()


    def test_zero_external_reservation_rejected_before_public_fit_directory(self):
        from virtualst.native_response_tensor_metric_v001.learning import fit_native_tensor_metric
        x = tensor_fixture('tn_fit_admit', model=False)
        try:
            output = x['directory']/'badfit'
            invalid = replace(x['tensor_config'], external_reserved_bytes=0)
            with self.assertRaisesRegex(ValueError, 'Positive opaque'):
                fit_native_tensor_metric(x['session'], x['bank'], x['B'], x['C'],
                    engine=x['engine'], config=x['config'], field_spec=x['field_spec'],
                    field_config=x['field_config'], tensor_config=invalid, limits=x['limits'],
                    ledger=x['ledger'], deadline=x['deadline'], directory=output)
            self.assertFalse(output.exists())
            self.assertEqual(x['ledger'].counts.get('fit_entries', 0), 0)
        finally:
            x['engine'].close()


if __name__ == '__main__':
    unittest.main()
