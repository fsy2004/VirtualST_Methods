"""Small CPU-only checks of invasive measurement hooks; no backbone or weights."""
import unittest
import torch
from virtualst.he_st_tokens_v001.probe import CallBudget, TensorCosts


class ProbeInstrumentationChecks(unittest.TestCase):
    def test_forward_ceiling_blocks_the_next_primitive(self):
        budget = CallBudget()
        completed = []
        for index in range(4):
            budget.charge('full_backbone_forwards', 4)
            completed.append(index)
        with self.assertRaisesRegex(RuntimeError, 'ceiling'):
            budget.charge('full_backbone_forwards', 4)
            completed.append(4)
        self.assertEqual(completed, [0, 1, 2, 3])
        self.assertEqual(budget.calls['full_backbone_forwards'], 4)

    def test_transfer_hooks_preserve_dtype_bridge_and_exact_scalar_gradient(self):
        ledger = {}
        value = torch.tensor([1., 2.], dtype=torch.float32, requires_grad=True)
        with TensorCosts(torch, ledger) as costs:
            costs.stage = 'invented_scalar_graph'
            converted = value.to(dtype=torch.float64)
            self.assertIsNotNone(converted.grad_fn)
            loss = converted.square().sum()
            self.assertEqual(float(loss.detach().cpu()), 5.)
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
        torch.testing.assert_close(value.grad, torch.tensor([2., 4.]), rtol=0, atol=0)
        stats = ledger['tensor_operations_by_stage']['invented_scalar_graph']
        self.assertEqual(stats['dtype_conversion_calls'], 1)
        self.assertGreaterEqual(stats['to_calls'], 1)
        self.assertNotIn('cuda_scalar_host_conversion_calls', stats)

    def test_hook_exception_restores_all_global_methods(self):
        originals = {name: getattr(torch.Tensor, name) for name in ('to', 'cpu', '__bool__', '__float__')}
        synchronize = torch.cuda.synchronize
        with self.assertRaisesRegex(ValueError, 'injected'):
            with TensorCosts(torch, {}):
                raise ValueError('injected')
        for name, original in originals.items():
            self.assertIs(getattr(torch.Tensor, name), original)
        self.assertIs(torch.cuda.synchronize, synchronize)


if __name__ == '__main__':
    unittest.main(verbosity=2)
