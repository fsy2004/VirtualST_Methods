"""Actual finite native updater order and full rollback on invented RGB/counts."""
import copy
from dataclasses import replace
import random
import unittest
import numpy as np
import torch

from _metric_fixtures import metric_fixture
from virtualst.native_response_metric_v001.learning import joint_metric
from virtualst.native_response_metric_v001.metric import build_metric_proposal
from virtualst.native_response_field_v001.atlas import project_charts
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.learning import native_backward
from virtualst.native_response_optimized_v001.contracts import IncompleteFit


class MetricLearningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_native_step_uses_old_context_and_complete_old_gradients(self):
        x = metric_fixture('metric_old_state_order'); model = x['model']
        try:
            with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                model.zero_grad(set_to_none=True)
                native_backward(model, x['prepared'], x['bank'], x['session'],
                    limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                # Expected U is computed BEFORE any actual AdamW step. Comparing
                # the complete transaction exposes use of updated context.
                with torch.no_grad():
                    expected_U, expected_proof = build_metric_proposal(model, x['prepared'],
                        metric_config=x['metric_config'], config=x['config'],
                        limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'])
                    expected_W = project_frame(model.W, model.W.grad, x['config'].frame_learning_rate)
                    expected_S = project_charts(model.S, model.S.grad,
                        x['field_config'].atlas_chart_learning_rate, spec=x['field_spec'])
                old_context = model.context_weight.detach().clone()
                updates, proofs = joint_metric(model, x['prepared'], x['bank'],
                    x['session'], x['config'], x['limits'], x['ledger'], x['deadline'],
                    metric_config=x['metric_config'])
                self.assertEqual(len(updates), x['config'].joint_steps)
                self.assertEqual(len(proofs), x['config'].joint_steps)
                self.assertEqual(updates[0]['stage'], 'native_metric_joint')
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
        x = metric_fixture('metric_complete_rollback'); model = x['model']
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
                raise RuntimeError('invented metric post-proposal failure')
            with self.assertRaisesRegex(RuntimeError, 'metric post-proposal'):
                with x['bank'].lease(x['B']), x['session'].lease(x['B'], include_assays=True):
                    joint_metric(model, x['prepared'], x['bank'], x['session'],
                        x['config'], x['limits'], x['ledger'], x['deadline'],
                        metric_config=x['metric_config'], failure_hook=fail,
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
        x = metric_fixture('metric_admission_before_native'); model = x['model']
        try:
            small = replace(x['metric_config'], max_resident_bytes=1, external_reserved_bytes=0)
            before = {n:p.detach().clone() for n,p in model.named_parameters()}
            with self.assertRaises(IncompleteFit):
                joint_metric(model, x['prepared'], x['bank'], x['session'],
                    x['config'], x['limits'], x['ledger'], x['deadline'], metric_config=small)
            self.assertEqual(x['ledger'].counts.get('optimizer_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('B_energy_prepasses', 0), 0)
            for n,p in model.named_parameters():
                self.assertTrue(torch.equal(before[n], p.detach()), n)
        finally:
            x['engine'].close()


if __name__ == '__main__':
    unittest.main()
