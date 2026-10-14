"""Constructed untied monotone-kernel checks; no real data or paper reproduction."""
import unittest

import torch
import torch.nn.functional as functional

from src.virtualst.solver import (SolverOptions, count_residual, jacobian_apply,
                                 solve_count_state, _preconditioner)


torch.set_num_threads(1)
DTYPE = torch.float64
TIGHT = SolverOptions(atol=2e-12, rtol=2e-11, linear_rtol=1e-11,
                      linear_atol=1e-14, newton_steps=30, gmres_steps=60, restart=8)


def system():
    return (
        torch.tensor([[.3, -.2], [.1, .25], [-.2, .15]], dtype=DTYPE),
        torch.tensor([[.7, -.2], [.1, .6], [-.4, .3]], dtype=DTYPE),
        torch.tensor([[.1, -.2, .3], [.3, -.1, -.3], [-.2, .1, .2]], dtype=DTYPE),
        torch.tensor([[.15, .25], [.3, .05]], dtype=DTYPE),
        torch.tensor([[0., .27], [-.27, 0.]], dtype=DTYPE),
        torch.tensor(.8, dtype=DTYPE),
        torch.tensor([.2, .3, .5], dtype=DTYPE),
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long))


class SoftplusKernelChecks(unittest.TestCase):
    def test_potential_products_transpose_and_local_spd_geometry(self):
        b, v, c, edge, skew, mu, alpha, edges = args = system()
        z = torch.tensor([[.1, -.2], [.2, .3], [-.1, .2]], dtype=DTYPE,
                         requires_grad=True)
        change = z @ v.T
        potential = mu * z.square().sum() / 2
        potential = potential + (alpha * (functional.softplus(c + change)
            - functional.softplus(c) - c.sigmoid() * change)).sum()
        i, j = edges.unbind(1)
        potential = potential + (edge * (z[i] - z[j]).square()).sum() / 2
        potential_gradient, = torch.autograd.grad(potential, (z,))
        residual = count_residual(z, *args, geometry='softplus')
        torch.testing.assert_close(residual, potential_gradient + z @ skew.T - b,
                                   atol=2e-14, rtol=2e-14)
        full = torch.autograd.functional.jacobian(
            lambda x: count_residual(x.reshape_as(z), *args,
                                     geometry='softplus').flatten(), z.detach().flatten())
        probe = torch.tensor([[.2, .3], [-.1, .4], [.5, -.2]], dtype=DTYPE)
        for transpose in (False, True):
            product = jacobian_apply(probe, z.detach(), *args[1:],
                                     transpose=transpose, geometry='softplus')
            torch.testing.assert_close(product.flatten(),
                (full.T if transpose else full) @ probe.flatten(), atol=2e-14, rtol=2e-14)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh((full + full.T) / 2).min()),
                                float(mu) - 1e-13)
        pre = _preconditioner(z.detach(), v, c, edge, mu, alpha, edges, True,
                              geometry='softplus')
        symmetric = (full + full.T) / 2
        expected = torch.stack([torch.linalg.solve(symmetric[2*n:2*n+2, 2*n:2*n+2],
                                                   probe[n]) for n in range(3)])
        torch.testing.assert_close(pre(probe), expected, atol=2e-14, rtol=2e-14)

    def test_implicit_gradients_with_independent_count_decoder(self):
        base = system()
        params = [x.clone().requires_grad_() for x in base[:7]]
        output_loading = torch.tensor([[.4, .1], [-.2, .8]], dtype=DTYPE)
        output_beta = torch.tensor([[-.1, .2]], dtype=DTYPE)
        observed = torch.tensor([[0., 2.], [3., 1.], [2., 0.]], dtype=DTYPE)

        def objective(p):
            b, v, c, edge, raw_skew, mu, alpha = p
            skew = (raw_skew - raw_skew.T) / 2
            state, report = solve_count_state(b, v, c, edge, skew, mu, alpha,
                base[7], options=TIGHT, geometry='softplus')
            eta = state @ output_loading.T + output_beta
            return (eta.exp() - observed * eta).mean(), report

        loss, report = objective(params)
        gradients = torch.autograd.grad(loss, params)
        self.assertEqual(report['geometry'], 'softplus')
        self.assertTrue(report['adjoint']['converged'])
        generator = torch.Generator().manual_seed(43)
        for index, (parameter, gradient) in enumerate(zip(params, gradients)):
            direction = torch.randn(parameter.shape, dtype=DTYPE, generator=generator)
            direction /= direction.norm()
            delta = 2e-5
            plus, minus = [x.detach().clone() for x in params], [x.detach().clone() for x in params]
            plus[index] += delta * direction
            minus[index] -= delta * direction
            numerical = (objective(plus)[0] - objective(minus)[0]) / (2 * delta)
            torch.testing.assert_close((gradient * direction).sum(), numerical,
                atol=3e-8, rtol=2e-5, msg=f'softplus parameter group {index}')

    def test_centered_uncentered_equivalence_and_preconditioning(self):
        b, v, c, edge, skew, mu, alpha, edges = system()
        centered, report = solve_count_state(b, v, c, edge, skew, mu, alpha,
            edges, options=TIGHT, geometry='softplus')
        uncentered, _ = solve_count_state(b + (c.sigmoid() * alpha) @ v,
            v, c, edge, skew, mu, alpha, edges, options=TIGHT,
            centered=False, geometry='softplus')
        plain_options = SolverOptions(**{**TIGHT.__dict__, 'precondition': False})
        plain, _ = solve_count_state(b, v, c, edge, skew, mu, alpha,
            edges, options=plain_options, geometry='softplus')
        torch.testing.assert_close(centered, uncentered, atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(centered, plain, atol=2e-11, rtol=2e-11)
        self.assertTrue(report['converged'])

    def test_zero_drive_no_edges_and_offset_cancellation_backward(self):
        b, v, c, _, skew, mu, alpha, _ = system()
        b = torch.zeros_like(b[:1], requires_grad=True)
        v, c = v.requires_grad_(), c[:1].clone().requires_grad_()
        edge = torch.empty((0, 2), dtype=DTYPE, requires_grad=True)
        edges = torch.empty((0, 2), dtype=torch.long)
        state, report = solve_count_state(b, v, c, edge, skew, mu, alpha, edges,
                                          options=TIGHT, geometry='softplus')
        torch.testing.assert_close(state, torch.zeros_like(state), atol=0, rtol=0)
        b_grad, v_grad, c_grad, edge_grad = torch.autograd.grad(state.sum(), (b, v, c, edge))
        self.assertTrue(torch.isfinite(b_grad).all())
        torch.testing.assert_close(v_grad, torch.zeros_like(v), atol=0, rtol=0)
        torch.testing.assert_close(c_grad, torch.zeros_like(c), atol=0, rtol=0)
        self.assertEqual(edge_grad.shape, edge.shape)
        self.assertEqual(report['newton_steps'], 0)

    def test_scalar_root_against_independent_monotone_bisection(self):
        b, v, c = (torch.tensor([[x]], dtype=DTYPE) for x in (.3, 1.2, -.4))
        edge, edges = torch.empty((0, 1), dtype=DTYPE), torch.empty((0, 2), dtype=torch.long)
        skew = torch.zeros((1, 1), dtype=DTYPE)
        mu, alpha = torch.tensor(.8, dtype=DTYPE), torch.tensor([.7], dtype=DTYPE)
        state, _ = solve_count_state(b, v, c, edge, skew, mu, alpha, edges,
                                     options=TIGHT, geometry='softplus')
        low, high = -1., 1.
        for _ in range(70):
            middle = (low + high) / 2
            score = .8 * middle + .7 * 1.2 * (
                torch.sigmoid(torch.tensor(-.4 + 1.2 * middle, dtype=DTYPE))
                - torch.sigmoid(torch.tensor(-.4, dtype=DTYPE))) - .3
            if float(score) > 0:
                high = middle
            else:
                low = middle
        torch.testing.assert_close(state, torch.full_like(state, (low + high) / 2),
                                   atol=3e-12, rtol=3e-12)

    def test_bounded_logits_and_unknown_geometry(self):
        args = list(system())
        args[2] = torch.tensor([[1000., -1000., 0.]] * 3, dtype=DTYPE)
        state, report = solve_count_state(*args, options=TIGHT, geometry='softplus')
        self.assertTrue(torch.isfinite(state).all())
        self.assertEqual(report['geometry'], 'softplus')
        with self.assertRaises(ValueError):
            solve_count_state(*args, options=TIGHT, geometry='unknown')
        with self.assertRaises(ValueError):
            _preconditioner(state, args[1], args[2], args[3], args[5], args[6],
                             args[7], False, geometry='unknown')


if __name__ == '__main__':
    unittest.main(verbosity=2)
