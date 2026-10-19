"""NEW constructed first-order/transaction checks, authored without execution."""
import copy
import json
import unittest
from unittest.mock import patch

import torch

from virtualst.native_response_v001 import solver as solver_v001
from virtualst.native_response_v002 import solver
from virtualst.native_response_v002.solver import solve_response, IncompleteResponseAdjoint


def graph(n, receiver=(), sender=()):
    return dict(n_supports=n, receiver=torch.tensor(receiver, dtype=torch.int64),
        sender=torch.tensor(sender, dtype=torch.int64),
        kernels=torch.zeros((len(receiver), 3), dtype=torch.float64))


def dense_reference(values):
    """Independent block placement + full observation-space Schur oracle."""
    own, cross, edges, r, omega, nuisance, lambda_, gamma = values
    n, m, k = own.shape
    rows = []
    for i in range(n):
        blocks = []
        for j in range(n):
            block = own[i] if i == j else own.new_zeros((m, k))
            for e, (receiver, sender) in enumerate(zip(edges['receiver'].tolist(), edges['sender'].tolist())):
                if (i, j) == (receiver, sender):
                    block = block+cross[e]
            blocks.append(block)
        rows.append(torch.cat(blocks, dim=1))
    a = torch.cat(rows, dim=0)+cross.sum()*0.
    w = torch.diag(omega.reshape(-1))
    design = nuisance.reshape(n*m, nuisance.shape[2])
    if design.shape[1]:
        gram = design.T@w@design+gamma*torch.eye(design.shape[1], dtype=torch.float64)
        q = w-w@design@torch.linalg.solve(gram, design.T@w)
    else:
        q = w+(nuisance.sum()+gamma)*0.
    system = a.T@q@a+lambda_*torch.eye(n*k, dtype=torch.float64)
    return torch.linalg.solve(system, a.T@q@r.reshape(-1)).reshape(n, k)


def leaves(values):
    return [value.clone().requires_grad_() if type(value) is torch.Tensor else value for value in values]


def variables(values):
    return [value for value in values if type(value) is torch.Tensor]


class ScalableZeroRhsTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device='cpu').manual_seed(279)

    def rand(self, *shape):
        return torch.randn(shape, dtype=torch.float64, generator=self.generator)

    def solve(self, values, **changes):
        kwargs = dict(max_iterations=256, rtol=2e-12, atol=1e-13)
        kwargs.update(changes)
        return solve_response(*values, **kwargs)

    def small_general_zero(self):
        # Schur gram=16 -> exact binary arithmetic gives A^T Q r=0 with r!=0.
        # Both self and signed edge columns have paired first/second channels.
        return [torch.tensor([[[1.], [1.], [0.]], [[2.], [2.], [0.]]], dtype=torch.float64),
            torch.tensor([[[.5], [.5], [0.]], [[-.25], [-.25], [0.]]], dtype=torch.float64),
            graph(2, (0, 1), (1, 0)),
            torch.tensor([[0., .5, 4.], [0., .5, 4.]], dtype=torch.float64),
            torch.ones((2, 3), dtype=torch.float64),
            torch.tensor([[[1.], [0.], [1.]], [[1.], [0.], [1.]]], dtype=torch.float64),
            torch.tensor(.7, dtype=torch.float64), torch.tensor(12., dtype=torch.float64)]

    def large_zero_r(self):
        n, m, k = 65, 3, 2  # NK=130, beyond the frozen v001 bound.
        edges = graph(n, tuple(range(n)), tuple((i+1) % n for i in range(n)))
        return [self.rand(n, m, k)*.2, self.rand(n, m, k)*.1, edges,
            torch.zeros((n, m), dtype=torch.float64), self.rand(n, m).square()+.5,
            self.rand(n, m, 2)*.07, torch.tensor(1.7, dtype=torch.float64),
            torch.tensor(2., dtype=torch.float64)]

    def ordinary(self):
        return [self.rand(3, 3, 2)*.4, self.rand(4, 3, 2)*.2,
            graph(3, (0, 1, 2, 0), (1, 0, 0, 2)), self.rand(3, 3),
            self.rand(3, 3).square()+.4, self.rand(3, 3, 2)*.3,
            torch.tensor(.7, dtype=torch.float64), torch.tensor(.9, dtype=torch.float64)]

    def assert_plain(self, value):
        if type(value) is dict:
            self.assertTrue(all(type(key) is str for key in value))
            for item in value.values():
                self.assert_plain(item)
        elif type(value) is list:
            for item in value:
                self.assert_plain(item)
        else:
            self.assertIn(type(value), (str, int, float, bool, type(None)))

    def test_general_zero_rhs_all_parameter_gradients_match_independent_dense(self):
        original = self.small_general_zero()
        upstream = torch.tensor([[.7], [-1.2]], dtype=torch.float64)
        gradients = []
        for use_dense in (False, True):
            values = leaves(original)
            if use_dense:
                z = dense_reference(values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['reason'], 'exact_zero_rhs_matrixfree')
                self.assertEqual(report['backward']['status'], 'PENDING')
                self.assertIsNone(report['gradient_complete'])
            torch.testing.assert_close(z, torch.zeros_like(z), atol=2e-14, rtol=0.)
            gradients.append(torch.autograd.grad((z*upstream).sum(), variables(values)))
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)
        for index in (0, 1, 2, 3, 4, 6):
            self.assertGreater(float(gradients[0][index].abs().sum()), 1e-12)
        self.assertEqual(float(gradients[0][5]), 0.)  # lambda term is exactly zero.
        entry = report['backward']['entries'][0]
        self.assertTrue(entry['complete'], report)
        self.assertLessEqual(entry['residual_norm'], entry['tolerance'])
        self.assertTrue(report['gradient_complete'])
        self.assertEqual(entry['gradient_autograd_returned'], 1)
        self.assertEqual(entry['costs']['schur_cholesky_factorizations'], 1)
        self.assertEqual(entry['costs']['gradient_schur_cholesky_factorizations'], 1)
        self.assert_plain(report)
        json.dumps(report, allow_nan=False)

    def test_large_zero_r_full_input_gradients_and_live_backward_receipt(self):
        original = self.large_zero_r()
        upstream = self.rand(65, 2)
        gradients = []
        for use_dense in (False, True):
            values = leaves(original)
            if use_dense:
                z = dense_reference(values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['reason'], 'exact_zero_rhs_matrixfree')
                live = report['backward']
                frozen_before_backward = copy.deepcopy(report)
                torch.testing.assert_close(z, torch.zeros_like(z), atol=0., rtol=0.)
            gradients.append(torch.autograd.grad((z*upstream).sum(), variables(values)))
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-9)
        self.assertGreater(float(gradients[0][2].abs().sum()), 0.)
        self.assertIs(live, report['backward'])
        self.assertEqual(live['calls_entered'], 1)
        self.assertEqual(live['calls_returned'], 1)
        self.assertEqual(live['calls_failed'], 0)
        self.assertEqual(live['status'], 'COMPLETE')
        self.assertEqual(frozen_before_backward['backward']['status'], 'PENDING')
        self.assertGreater(live['iterations_returned'], 0)
        self.assertEqual(live['entries'][0]['costs']['matvec_calls'], 2*live['iterations_returned'])
        self.assert_plain(report)

    def test_large_nonzero_residual_zero_backprojection_has_no_dimension_cap(self):
        n = 129
        own = torch.zeros((n, 2, 1), dtype=torch.float64)
        own[:, 0, 0] = 1.
        cross = torch.zeros((n, 2, 1), dtype=torch.float64)
        cross[:, 0, 0] = .25
        edges = graph(n, tuple(range(n)), tuple((i+1) % n for i in range(n)))
        r = torch.zeros((n, 2), dtype=torch.float64); r[:, 1] = 2.
        original = [own, cross, edges, r, torch.ones((n, 2), dtype=torch.float64),
            torch.empty((n, 2, 0), dtype=torch.float64), torch.tensor(.7, dtype=torch.float64),
            torch.tensor(1., dtype=torch.float64)]
        gradients = []
        for dense in (False, True):
            values = leaves(original)
            if dense:
                z = dense_reference(values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['reason'], 'exact_zero_rhs_matrixfree')
            gradients.append(torch.autograd.grad(z.sum(), variables(values)))
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-9)
        self.assertGreater(float(gradients[0][0][:, 1].abs().sum()), 0.)
        self.assertGreater(float(gradients[0][1][:, 1].abs().sum()), 0.)
        self.assertTrue(report['gradient_complete'])

    def test_zero_rhs_never_uses_dense_K_or_Q_forward_or_backward(self):
        values = leaves(self.small_general_zero())
        original_eye = torch.eye
        eye_sizes = []
        def schur_eye(n, *args, **kwargs):
            eye_sizes.append(n)
            self.assertEqual(n, 1, 'Only nuisance Gram may allocate an identity')
            return original_eye(n, *args, **kwargs)
        with patch.object(torch.linalg, 'solve', side_effect=AssertionError('No dense solve permitted')):
            with patch.object(torch, 'eye', side_effect=schur_eye):
                z, report = self.solve(values)
                torch.autograd.grad(z.sum(), variables(values))
        self.assertEqual(eye_sizes, [1, 1, 1])  # primal Q, adjoint Q, RHS derivative Q.
        for costs in (report['costs'], report['backward']['entries'][0]['costs']):
            self.assertEqual(costs['dense_k_elements'], 0)
            self.assertEqual(costs['dense_q_elements'], 0)
            self.assertEqual(costs['dense_k_factorizations'], 0)
        self.assertEqual(report['costs']['dense_k_column_cache_elements'], 0)
        self.assertEqual(report['costs']['dense_basis_elements_constructed'], 0)

    def test_inference_needs_no_adjoint_and_report_remains_plain(self):
        values = leaves(self.small_general_zero())
        with torch.no_grad():
            z, report = self.solve(values, max_iterations=0)
        self.assertFalse(z.requires_grad)
        self.assertTrue(report['complete'], report)
        self.assertEqual(report['backward']['status'], 'NOT_REQUESTED')
        self.assertFalse(report['backward']['required'])
        self.assertEqual(report['backward']['calls_entered'], 0)
        self.assertEqual(report['backward']['entries'], [])
        self.assert_plain(report)

    def test_incomplete_adjoint_raises_named_error_and_blocks_optimizer_proposal(self):
        values = leaves(self.small_general_zero())
        optimizer = torch.optim.Adam(variables(values), lr=.01)
        before = [value.detach().clone() for value in variables(values)]
        before_state = copy.deepcopy(optimizer.state_dict())
        z, report = self.solve(values, max_iterations=0)
        self.assertTrue(report['complete'], report)  # primal zero is complete.
        with patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            with self.assertRaises(IncompleteResponseAdjoint) as caught:
                z.sum().backward()
                optimizer.step()
            self.assertEqual(step.call_count, 0)
        self.assertIs(caught.exception.solver_report, report)
        self.assertFalse(report['gradient_complete'])
        self.assertEqual(report['backward']['status'], 'FAILED')
        self.assertEqual(report['backward']['calls_entered'], 1)
        self.assertEqual(report['backward']['calls_returned'], 0)
        self.assertEqual(report['backward']['calls_failed'], 1)
        entry = report['backward']['entries'][0]
        self.assertEqual(entry['reason'], 'adjoint_iteration_budget')
        self.assertEqual(entry['iterations'], 0)
        self.assertGreater(entry['residual_norm'], entry['tolerance'])
        self.assertIsNotNone(entry['failure'])
        for actual, expected in zip(variables(values), before):
            self.assertTrue(torch.equal(actual.detach(), expected))
        self.assertEqual(optimizer.state_dict(), before_state)
        self.assert_plain(report)

    def test_backward_deadline_is_checked_even_after_complete_primal(self):
        values = leaves(self.small_general_zero())
        now = [0.]
        with patch.object(solver.time, 'monotonic', side_effect=lambda: now[0]):
            z, report = self.solve(values, deadline=1.)
            self.assertTrue(report['complete'], report)
            now[0] = 2.
            with self.assertRaises(IncompleteResponseAdjoint) as caught:
                z.sum().backward()
        self.assertIs(caught.exception.solver_report, report)
        self.assertEqual(report['backward']['entries'][0]['reason'], 'deadline_before_adjoint')
        self.assertIsNone(report['backward']['entries'][0]['residual_norm'])
        self.assertEqual(report['backward']['entries'][0]['costs']['matvec_calls'], 0)
        self.assertFalse(report['gradient_complete'])

    def test_mid_adjoint_deadline_retains_verified_partial_work(self):
        values = leaves(self.large_zero_r())
        # A forward clock admits deadline=1; a separate backward clock expires
        # after one actually verified PCG proposal.
        with patch.object(solver.time, 'monotonic', return_value=0.):
            z, report = self.solve(values, deadline=1.)
        calls = [0]
        def clock():
            calls[0] += 1
            return 0. if calls[0] <= 6 else 2.
        with patch.object(solver.time, 'monotonic', side_effect=clock):
            with self.assertRaises(IncompleteResponseAdjoint):
                (z*self.rand(65, 2)).sum().backward()
        entry = report['backward']['entries'][0]
        self.assertEqual(entry['reason'], 'deadline_adjoint')
        self.assertEqual(entry['attempted_iterations'], 1)
        self.assertEqual(entry['iterations'], 1)
        self.assertEqual(entry['costs']['matvec_calls'], 2)
        self.assertIsNotNone(entry['residual_norm'])
        self.assertIsNotNone(entry['error_bound'])
        self.assertEqual(entry['gradient_autograd_calls'], 0)

    def test_changed_saved_input_is_a_named_failed_adjoint(self):
        values = leaves(self.small_general_zero())
        z, report = self.solve(values)
        with torch.no_grad():
            values[0].add_(.125)
        with self.assertRaises(IncompleteResponseAdjoint) as caught:
            z.sum().backward()
        self.assertIs(caught.exception.solver_report, report)
        self.assertEqual(report['backward']['status'], 'FAILED')
        self.assertFalse(report['gradient_complete'])
        self.assertEqual(report['backward']['entries'][0]['reason'], 'adjoint_exception_RuntimeError')

    def test_multiple_backward_entries_are_retained_in_same_report(self):
        values = leaves(self.small_general_zero())
        z, report = self.solve(values)
        first = torch.autograd.grad(z.sum(), values[0], retain_graph=True)[0]
        second = torch.autograd.grad(z.sum(), values[0])[0]
        torch.testing.assert_close(first, second, atol=0., rtol=0.)
        self.assertEqual(report['backward']['calls_entered'], 2)
        self.assertEqual(report['backward']['calls_returned'], 2)
        self.assertEqual(report['backward']['calls_failed'], 0)
        self.assertEqual(len(report['backward']['entries']), 2)
        self.assertTrue(report['gradient_complete'])

    def test_ordinary_nonzero_forward_and_finite_gradients_match_frozen_v001(self):
        original = self.ordinary()
        upstream = self.rand(3, 2)
        for iterations in (2, 64):
            results, gradients = [], []
            for module in (solver_v001, solver):
                values = leaves(original)
                z, report = module.solve_response(*values, max_iterations=iterations, rtol=1e-12, atol=1e-13)
                results.append((z.detach(), report))
                gradients.append(torch.autograd.grad((z*upstream).sum(), variables(values)))
            torch.testing.assert_close(results[0][0], results[1][0], atol=0., rtol=0.)
            for key in ('complete', 'iterations', 'residual_norm', 'tolerance', 'reason', 'gradient_method'):
                self.assertEqual(results[0][1][key], results[1][1][key])
            for actual, expected in zip(*gradients):
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)

    def test_large_exact_zero_A_still_uses_connected_b_over_lambda(self):
        original = self.large_zero_r()
        original[0].zero_(); original[1].zero_(); original[3] = self.rand(65, 3)
        gradients = []
        for module in (solver_v001, solver):
            values = leaves(original)
            z, report = module.solve_response(*values, max_iterations=0, rtol=1e-12, atol=1e-13)
            self.assertTrue(report['complete'], report)
            self.assertEqual(report['reason'], 'exact_zero_operator')
            self.assertEqual(report['gradient_method'], 'exact_zero_operator_first_order')
            self.assertNotIn('backward', report)
            gradients.append(torch.autograd.grad(z.sum(), variables(values)))
        self.assertGreater(float(gradients[0][0].abs().sum()), 0.)
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=0., rtol=0.)

    def test_zero_upstream_needs_no_adjoint_iterations_and_returns_zero_gradients(self):
        values = leaves(self.small_general_zero())
        z, report = self.solve(values, max_iterations=0)
        gradients = torch.autograd.grad(z.sum()*0., variables(values))
        self.assertTrue(report['gradient_complete'])
        self.assertEqual(report['backward']['entries'][0]['reason'], 'adjoint_initial_tolerance')
        self.assertEqual(report['backward']['entries'][0]['iterations'], 0)
        self.assertEqual(report['backward']['entries'][0]['costs']['matvec_calls'], 0)
        for gradient in gradients:
            self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))


if __name__ == '__main__':
    unittest.main()
