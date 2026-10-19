"""Independent dense constructed references; no scientific efficacy claims."""
import math
import time
import unittest
from unittest.mock import patch
import torch

from virtualst.native_response_v001 import solver
from virtualst.native_response_v001.solver import profile_precision, solve_response
from test_operator import graph, dense_operator


def dense_precision(omega, nuisance, gamma):
    w = torch.diag(omega.reshape(-1))
    design = nuisance.reshape(omega.numel(), nuisance.shape[2])
    if design.shape[1] == 0:
        return w + 0.*(nuisance.sum()+gamma)
    gram = design.T@w@design + gamma*torch.eye(design.shape[1], dtype=w.dtype)
    return w-w@design@torch.linalg.solve(gram, design.T@w)


def dense_solve(own, cross, edges, r, omega, nuisance, lambda_, gamma):
    a = dense_operator(own, cross, edges)
    q = dense_precision(omega, nuisance, gamma)
    system = a.T@q@a + lambda_*torch.eye(a.shape[1], dtype=a.dtype)
    return torch.linalg.solve(system, a.T@q@r.reshape(-1)).reshape(own.shape[0], own.shape[2])


class ResponseSolverTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device='cpu').manual_seed(5277)

    def rand(self, *shape):
        return torch.randn(shape, dtype=torch.float64, generator=self.generator)

    def problem(self):
        edges = graph(3, (0, 1, 2, 0), (1, 0, 0, 2))
        return [self.rand(3, 3, 2)*.4, self.rand(4, 3, 2)*.2, edges,
            self.rand(3, 3), self.rand(3, 3).square()+.4, self.rand(3, 3, 2)*.3,
            torch.tensor(.7, dtype=torch.float64), torch.tensor(.9, dtype=torch.float64)]

    def solve(self, values, **changes):
        kwargs = dict(max_iterations=64, rtol=1e-12, atol=1e-13)
        kwargs.update(changes)
        return solve_response(*values, **kwargs)

    def test_schur_precision_vector_and_multiple_rhs_match_dense(self):
        values = self.problem()
        _, _, _, r, omega, nuisance, _, gamma = values
        q = dense_precision(omega, nuisance, gamma)
        torch.testing.assert_close(profile_precision(r, omega, nuisance, gamma).reshape(-1), q@r.reshape(-1), atol=1e-13, rtol=1e-13)
        multiple = self.rand(3, 3, 4)
        torch.testing.assert_close(profile_precision(multiple, omega, nuisance, gamma).reshape(9, 4), q@multiple.reshape(9, 4), atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(q, q.T, atol=2e-14, rtol=2e-14)
        self.assertGreater(float((r.reshape(-1)@(q@r.reshape(-1))).detach()), 0.)

    def test_empty_and_collinear_nuisance_design_are_valid(self):
        r, omega = self.rand(2, 3), self.rand(2, 3).square()+.3
        gamma = torch.tensor(.6, dtype=torch.float64, requires_grad=True)
        empty = torch.empty((2, 3, 0), dtype=torch.float64, requires_grad=True)
        result = profile_precision(r, omega, empty, gamma)
        torch.testing.assert_close(result, omega*r)
        gradients = torch.autograd.grad(result.sum(), (empty, gamma))
        self.assertEqual(gradients[0].numel(), 0)
        self.assertEqual(float(gradients[1]), 0.)
        collinear = torch.ones((2, 3, 3), dtype=torch.float64)
        q = dense_precision(omega, collinear, gamma)
        torch.testing.assert_close(profile_precision(r, omega, collinear, gamma).reshape(-1), q@r.reshape(-1))

    def test_full_joint_block_system_equals_profiled_dense_and_pcg(self):
        values = self.problem()
        own, cross, edges, r, omega, nuisance, lambda_, gamma = values
        a = dense_operator(own, cross, edges)
        w = torch.diag(omega.reshape(-1)); design = nuisance.reshape(9, 2)
        top = torch.cat((a.T@w@a+lambda_*torch.eye(6, dtype=torch.float64), a.T@w@design), dim=1)
        bottom = torch.cat((design.T@w@a, design.T@w@design+gamma*torch.eye(2, dtype=torch.float64)), dim=1)
        block = torch.cat((top, bottom), dim=0)
        rhs = torch.cat((a.T@w@r.reshape(-1), design.T@w@r.reshape(-1)))
        joint = torch.linalg.solve(block, rhs)[:6].reshape(3, 2)
        profiled = dense_solve(*values)
        actual, report = self.solve(values)
        self.assertTrue(report['complete'], report)
        torch.testing.assert_close(actual, joint, atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(actual, profiled, atol=2e-11, rtol=2e-11)
        q = dense_precision(omega, nuisance, gamma)
        residual = a.T@q@r.reshape(-1)-(a.T@q@a+lambda_*torch.eye(6, dtype=torch.float64))@actual.reshape(-1)
        self.assertAlmostEqual(report['residual_norm'], float(torch.linalg.vector_norm(residual)), delta=2e-13)
        error = float(torch.linalg.vector_norm(actual-profiled))
        self.assertLessEqual(error, report['error_bound']+2e-13)
        costs = report['costs']
        self.assertEqual(costs['dense_k_elements'], 0)
        self.assertEqual(costs['dense_k_factorizations'], 0)
        self.assertEqual(costs['schur_cholesky_factorizations'], 1)
        self.assertEqual(costs['response_forward_calls'], costs['matvec_calls'])
        self.assertEqual(costs['response_adjoint_calls'], costs['matvec_calls']+1)
        self.assertEqual(costs['precision_calls'], costs['matvec_calls']+1)
        self.assertEqual(costs['matvec_calls'], 2*report['iterations'])

    def test_gradients_for_A_r_omega_nuisance_gamma_lambda_match_dense(self):
        originals = self.problem()
        gradients = []
        upstream = self.rand(3, 2)
        for dense in (False, True):
            values = [v.clone().requires_grad_() if type(v) is torch.Tensor else v for v in originals]
            if dense:
                z = dense_solve(*values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['gradient_method'], 'actual_finite_unrolled_pcg')
            variables = [v for v in values if type(v) is torch.Tensor]
            gradients.append(torch.autograd.grad((z*upstream).sum()+.07*z.square().sum(), variables))
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-7)

    def test_one_finite_iteration_gradient_matches_actual_finite_difference(self):
        originals = self.problem()
        values = [v.clone().requires_grad_() if type(v) is torch.Tensor else v for v in originals]
        z, report = self.solve(values, max_iterations=1)
        self.assertFalse(report['complete'])
        self.assertEqual(report['iterations'], 1)
        derivative = torch.autograd.grad(z.square().sum(), values[0])[0][0, 0, 0]
        eps, losses = 1e-6, []
        for sign in (-1., 1.):
            changed = [v.clone() if type(v) is torch.Tensor else v for v in originals]
            changed[0][0, 0, 0] += sign*eps
            estimate, _ = self.solve(changed, max_iterations=1)
            losses.append(float(estimate.square().sum()))
        self.assertAlmostEqual(float(derivative), (losses[1]-losses[0])/(2*eps), delta=2e-7)

    def test_exact_zero_operator_has_nonzero_correct_first_order_A_gradient(self):
        originals = self.problem()
        originals[0].zero_(); originals[1].zero_()
        gradients = []
        for dense in (False, True):
            values = [v.clone().requires_grad_() if type(v) is torch.Tensor else v for v in originals]
            if dense:
                z = dense_solve(*values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['reason'], 'exact_zero_operator')
                self.assertEqual(report['costs']['dense_k_elements'], 0)
            torch.testing.assert_close(z, torch.zeros_like(z))
            gradients.append(torch.autograd.grad(z.sum(), [v for v in values if type(v) is torch.Tensor]))
        self.assertGreater(float(gradients[0][0].abs().sum()), 0.)
        self.assertGreater(float(gradients[0][1].abs().sum()), 0.)
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)

    def test_nonzero_A_zero_r_uses_differentiable_dense_branch(self):
        originals = self.problem(); originals[3].zero_()
        gradients = []
        for dense in (False, True):
            values = [v.clone().requires_grad_() if type(v) is torch.Tensor else v for v in originals]
            if dense:
                z = dense_solve(*values)
            else:
                z, report = self.solve(values)
                self.assertTrue(report['complete'], report)
                self.assertEqual(report['gradient_method'], 'differentiable_dense_zero_rhs')
                self.assertEqual(report['costs']['dense_k_elements'], 36)
                self.assertEqual(report['costs']['dense_k_assembly_columns'], 6)
                self.assertEqual(report['costs']['dense_k_factorizations'], 1)
            gradients.append(torch.autograd.grad(z.sum(), [v for v in values if type(v) is torch.Tensor]))
        self.assertGreater(float(gradients[0][2].abs().sum()), 0.)
        for actual, expected in zip(*gradients):
            torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)

    def test_zero_backprojection_nonzero_residual_requires_K_inverse_derivative(self):
        # A^T r=0 but d z/d A_2=r_2/(A^T A+lambda)=4/3, not r_2/lambda=4.
        own = torch.tensor([[[1.], [0.]]], dtype=torch.float64, requires_grad=True)
        cross = torch.empty((0, 2, 1), dtype=torch.float64)
        values = [own, cross, graph(1), torch.tensor([[0., 2.]], dtype=torch.float64),
            torch.ones((1, 2), dtype=torch.float64), torch.empty((1, 2, 0), dtype=torch.float64),
            torch.tensor(.5, dtype=torch.float64), torch.tensor(1., dtype=torch.float64)]
        z, report = self.solve(values)
        self.assertTrue(report['complete'], report)
        self.assertEqual(report['reason'], 'exact_zero_rhs_dense')
        derivative = torch.autograd.grad(z.sum(), own)[0]
        self.assertAlmostEqual(float(derivative[0, 1, 0]), 4./3., delta=1e-13)

    def test_large_general_zero_rhs_is_incomplete_but_large_zero_A_is_complete(self):
        d = solver.ZERO_RHS_DENSE_LIMIT+1
        own = torch.ones((d, 1, 1), dtype=torch.float64)
        values = [own, torch.empty((0, 1, 1), dtype=torch.float64), graph(d),
            torch.zeros((d, 1), dtype=torch.float64), torch.ones((d, 1), dtype=torch.float64),
            torch.empty((d, 1, 0), dtype=torch.float64), torch.tensor(.5, dtype=torch.float64),
            torch.tensor(.7, dtype=torch.float64)]
        z, report = self.solve(values)
        self.assertFalse(report['complete'])
        self.assertEqual(report['reason'], 'zero_rhs_gradient_dense_limit')
        self.assertEqual(report['residual_norm'], 0.)
        self.assertEqual(report['costs']['dense_k_elements'], 0)
        values[0] = torch.zeros_like(own).requires_grad_()
        values[3] = torch.ones((d, 1), dtype=torch.float64)
        z, report = self.solve(values)
        self.assertTrue(report['complete'], report)
        self.assertEqual(report['reason'], 'exact_zero_operator')
        gradient = torch.autograd.grad(z.sum(), values[0])[0]
        torch.testing.assert_close(gradient, torch.full_like(own, 2.))

    def test_signed_two_source_shrinkage_and_invisible_axis(self):
        own = torch.tensor([[[1.]], [[-1.]]], dtype=torch.float64)
        cross = torch.ones((2, 1, 1), dtype=torch.float64)
        edges = graph(2, (0, 1), (1, 0))
        truth = torch.tensor([[2.], [-.5]], dtype=torch.float64)
        a = dense_operator(own, cross, edges)
        lambda_ = torch.tensor(.4, dtype=torch.float64)
        values = [own, cross, edges, (a@truth.reshape(-1)).reshape(2, 1),
            torch.ones((2, 1), dtype=torch.float64), torch.empty((2, 1, 0), dtype=torch.float64),
            lambda_, torch.tensor(.8, dtype=torch.float64)]
        z, report = self.solve(values)
        self.assertTrue(report['complete'], report)
        torch.testing.assert_close(z, truth*(2./2.4), atol=1e-13, rtol=1e-13)
        invisible = [torch.tensor([[[1., 0.], [.5, 0.]]], dtype=torch.float64),
            torch.empty((0, 2, 2), dtype=torch.float64), graph(1),
            torch.tensor([[1., 2.]], dtype=torch.float64), torch.ones((1, 2), dtype=torch.float64),
            torch.empty((1, 2, 0), dtype=torch.float64), lambda_, torch.tensor(.8, dtype=torch.float64)]
        z, report = self.solve(invisible)
        self.assertTrue(report['complete'], report)
        self.assertEqual(float(z[0, 1]), 0.)
        self.assertAlmostEqual(float(z[0, 0]), 2./1.65, delta=1e-13)

    def test_iteration_budget_and_early_deadline_preserve_incomplete_status(self):
        values = self.problem()
        z, report = self.solve(values, max_iterations=0)
        self.assertFalse(report['complete'])
        self.assertEqual(report['reason'], 'iteration_budget')
        self.assertEqual(report['iterations'], 0)
        self.assertGreater(report['residual_norm'], report['tolerance'])
        torch.testing.assert_close(z, torch.zeros_like(z))
        _, report = self.solve(values, deadline=time.monotonic()-1.)
        self.assertFalse(report['complete'])
        self.assertEqual(report['reason'], 'deadline_before_profile')
        self.assertIsNone(report['residual_norm'])
        self.assertIsNone(report['error_bound'])
        self.assertEqual(report['costs']['schur_cholesky_factorizations'], 0)

    def test_mid_solve_deadline_returns_verified_partial_and_real_residual(self):
        values = self.problem()
        calls = [0]
        def clock():
            calls[0] += 1
            return 0. if calls[0] <= 7 else 2.
        with patch.object(solver.time, 'monotonic', side_effect=clock):
            z, report = self.solve(values, deadline=1.)
        self.assertFalse(report['complete'])
        self.assertEqual(report['iterations'], 1)
        self.assertEqual(report['reason'], 'deadline')
        own, cross, edges, r, omega, nuisance, lambda_, gamma = values
        a = dense_operator(own, cross, edges); q = dense_precision(omega, nuisance, gamma)
        residual = a.T@q@r.reshape(-1)-(a.T@q@a+lambda_*torch.eye(6, dtype=torch.float64))@z.reshape(-1)
        self.assertAlmostEqual(report['residual_norm'], float(torch.linalg.vector_norm(residual)), delta=2e-13)

    def test_invalid_weights_scalars_shapes_and_budgets_fail(self):
        values = self.problem()
        for index, invalid in ((4, -values[4]), (6, torch.tensor(0., dtype=torch.float64)),
                (7, torch.tensor(-1., dtype=torch.float64)), (3, values[3].float()),
                (5, torch.zeros((2, 3, 2), dtype=torch.float64))):
            changed = list(values); changed[index] = invalid
            with self.assertRaises(ValueError):
                self.solve(changed)
        for changes in (dict(max_iterations=-1), dict(max_iterations=True), dict(rtol=0., atol=0.),
                dict(rtol=float('nan')), dict(deadline=float('nan'))):
            with self.assertRaises(ValueError):
                self.solve(values, **changes)
        with self.assertRaises(ValueError):
            profile_precision(values[3].unsqueeze(0), values[4], values[5], values[7])


if __name__ == '__main__':
    unittest.main()
