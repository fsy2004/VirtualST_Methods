"""Small constructed numerical contracts; no public outcomes or efficacy test."""
import copy
import unittest
import torch

from src.virtualst.solver import (SolverOptions, SolveFailure, solve_count_state,
    count_residual, jacobian_apply, gmres, _preconditioner)
from src.virtualst.observation import (ImageCase, CountObservation, FeatureScaler,
                                      native_count_score)
from src.virtualst.model import CountQueryEstimator, fit_estimator


torch.set_num_threads(1)
DTYPE = torch.float64
TIGHT = SolverOptions(atol=2e-12, rtol=2e-11, linear_rtol=1e-11,
                      linear_atol=1e-14, newton_steps=35, gmres_steps=80, restart=12)


def system():
    drive = torch.tensor([[.3, -.2], [.1, .25], [-.2, .15]], dtype=DTYPE)
    loading = torch.tensor([[.7, -.2], [.1, .6], [-.4, .3]], dtype=DTYPE)
    beta = torch.tensor([[.1, -.2, .3], [.3, -.1, -.3], [-.2, .1, .2]], dtype=DTYPE)
    conductance = torch.tensor([[.15, .25], [.3, .05]], dtype=DTYPE)
    skew = torch.tensor([[0., .27], [-.27, 0.]], dtype=DTYPE)
    mu = torch.tensor(.8, dtype=DTYPE)
    alpha = torch.tensor([.2, .3, .5], dtype=DTYPE)
    edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    return drive, loading, beta, conductance, skew, mu, alpha, edges


def image(case_id='a', group='p1', shift=0.):
    return ImageCase(case_id, group, ('i0', 'i1', 'i2'),
        torch.tensor([[.1, .4], [.4, -.2], [-.3, .2]], dtype=DTYPE) + shift,
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        'constructed_assay', 'constructed_native', 'constructed_features')


def estimator(family='state', options=TIGHT):
    return CountQueryEstimator(2, ('g0', 'g1', 'g2'), system()[1], ('g0', 'g2'),
        assay='constructed_assay', support='constructed_native',
        prior_source='constructed fixed descriptors; not fitted RNA',
        family=family, hidden_width=4, options=options)


class OperatorChecks(unittest.TestCase):
    def test_analytic_jacobian_and_transpose_against_autograd(self):
        args = system()
        z = torch.tensor([[.1, -.2], [.2, .3], [-.1, .2]], dtype=DTYPE)
        full = torch.autograd.functional.jacobian(
            lambda t: count_residual(t.reshape_as(z), *args).flatten(), z.flatten())
        v = torch.tensor([[.2, .3], [-.1, .4], [.5, -.2]], dtype=DTYPE)
        actual = jacobian_apply(v, z, *args[1:])
        transposed = jacobian_apply(v, z, *args[1:], transpose=True)
        torch.testing.assert_close(actual.flatten(), full @ v.flatten(), atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(transposed.flatten(), full.T @ v.flatten(), atol=2e-14, rtol=2e-14)
        self.assertGreater(float((full-full.T).abs().max()), .1)
        self.assertGreater(float(torch.linalg.eigvalsh((full+full.T)/2).min()), float(args[5])-.00001)

    def test_linear_reduction_independently_assembled(self):
        b, u, beta, c, s, mu, alpha, edges = system()
        alpha = torch.zeros_like(alpha)
        z, report = solve_count_state(b, u, beta, c, s, mu, alpha, edges, options=TIGHT)
        matrix = torch.kron(torch.eye(3, dtype=DTYPE), mu*torch.eye(2, dtype=DTYPE) + s)
        for (i, j), weights in zip(edges.tolist(), c):
            for k in range(2):
                ii, jj = 2*i+k, 2*j+k
                matrix[ii, ii] += weights[k]
                matrix[jj, jj] += weights[k]
                matrix[ii, jj] -= weights[k]
                matrix[jj, ii] -= weights[k]
        expected = torch.linalg.solve(matrix, b.flatten()).reshape_as(b)
        torch.testing.assert_close(z, expected, atol=5e-12, rtol=5e-12)
        self.assertEqual(report['newton_steps'], 1)

    def test_centering_matches_reparameterized_original_equation(self):
        b, u, beta, c, s, mu, a, e = system()
        z1, _ = solve_count_state(b, u, beta, c, s, mu, a, e, options=TIGHT)
        b_total = b + (beta.exp()*a) @ u
        z2, _ = solve_count_state(b_total, u, beta, c, s, mu, a, e,
                                  options=TIGHT, centered=False)
        torch.testing.assert_close(z1, z2, atol=2e-11, rtol=2e-11)
        # This algebraic equality does not imply equal restricted forcing classes.

    def test_implicit_gradients_include_both_decoder_roles(self):
        base = system()
        raw_skew = base[4].clone()
        params = [x.clone().requires_grad_() for x in
                  (base[0], base[1], base[2], base[3], raw_skew, base[5], base[6])]

        def objective(p):
            b, u, beta, c, raw_s, mu, a = p
            s = (raw_s-raw_s.T)/2
            z, report = solve_count_state(b, u, beta, c, s, mu, a, base[7], options=TIGHT)
            eta = z @ u.T + beta
            # Nonuniform independent output functional, not root residual loss.
            y = torch.tensor([[0., 2., 1.], [3., 0., 1.], [1., 4., 0.]], dtype=DTYPE)
            return (eta.exp() - y*eta).mean(), report

        value, report = objective(params)
        derivatives = torch.autograd.grad(value, params)
        self.assertTrue(report['adjoint']['converged'])
        generator = torch.Generator().manual_seed(19)
        for index, (parameter, gradient) in enumerate(zip(params, derivatives)):
            direction = torch.randn(parameter.shape, generator=generator, dtype=DTYPE)
            direction /= direction.norm()
            delta = 2e-5
            plus, minus = [x.detach().clone() for x in params], [x.detach().clone() for x in params]
            plus[index] += delta*direction
            minus[index] -= delta*direction
            numerical = (objective(plus)[0]-objective(minus)[0])/(2*delta)
            expected = (gradient*direction).sum()
            torch.testing.assert_close(expected, numerical, atol=3e-8, rtol=2e-5,
                                       msg=f'parameter group {index}')

    def test_zero_drive_stable_centering_and_nonzero_drive_gradient(self):
        b, u, beta, c, s, mu, a, e = system()
        b = torch.zeros_like(b, requires_grad=True)
        z, report = solve_count_state(b, u, beta, c, s, mu, a, e, options=TIGHT)
        torch.testing.assert_close(z, torch.zeros_like(z), atol=0, rtol=0)
        self.assertEqual(report['newton_steps'], 0)
        grad, = torch.autograd.grad(z.sum(), (b,))
        jac = torch.autograd.functional.jacobian(
            lambda v: count_residual(v.reshape_as(z), b.detach(), u, beta, c, s, mu, a, e).flatten(),
            z.detach().flatten())
        expected = torch.linalg.solve(jac.T, torch.ones(z.numel(), dtype=DTYPE)).reshape_as(z)
        torch.testing.assert_close(grad, expected, atol=3e-12, rtol=3e-12)

    def test_stable_moment_handles_extreme_baseline_and_zero_change(self):
        z = torch.tensor([[1001.]], dtype=DTYPE, requires_grad=True)
        u = torch.ones((1, 1), dtype=DTYPE)
        beta = torch.tensor([[-1000.]], dtype=DTYPE)
        empty_edges = torch.empty((0, 2), dtype=torch.long)
        r = count_residual(z, torch.zeros_like(z), u, beta,
            torch.empty((0, 1), dtype=DTYPE), torch.zeros((1, 1), dtype=DTYPE),
            torch.tensor(1., dtype=DTYPE), torch.ones(1, dtype=DTYPE), empty_edges)
        torch.testing.assert_close(r, z+torch.exp(torch.ones_like(z)))
        grad, = torch.autograd.grad(r.sum(), (z,))
        torch.testing.assert_close(grad, 1+torch.exp(torch.ones_like(z)))

    def test_transposed_right_preconditioner_uses_true_residual(self):
        b, u, beta, c, s, mu, a, e = system()
        z, _ = solve_count_state(b, u, beta, c, s, mu, a, e, options=TIGHT)
        pre = _preconditioner(z, u, beta, c, mu, a, e, True)
        apply = lambda v: jacobian_apply(v, z, u, beta, c, s, mu, a, e, transpose=True)
        v, report = gmres(apply, b, pre, rtol=1e-11, atol=1e-14, max_steps=40, restart=6)
        self.assertTrue(report['converged'])
        torch.testing.assert_close(apply(v), b, atol=3e-12, rtol=3e-12)

    def test_root_residual_bound_against_tighter_root(self):
        args = system()
        coarse, report = solve_count_state(*args, options=SolverOptions(atol=1e-4, rtol=0.))
        exact, _ = solve_count_state(*args, options=TIGHT)
        self.assertLessEqual(float((coarse-exact).norm()), report['state_error_bound'] + 1e-10)

    def test_failed_work_and_invalid_skew_are_explicit(self):
        args = list(system())
        with self.assertRaises(SolveFailure):
            solve_count_state(*args, options=SolverOptions(newton_steps=1, atol=1e-15, rtol=0.))
        args[4] = torch.eye(2, dtype=DTYPE)
        with self.assertRaises(ValueError):
            solve_count_state(*args)

    def test_nonfinite_norm_cannot_be_accepted_as_converged(self):
        args = list(system())
        args[0] = torch.full_like(args[0], 1e200)
        with self.assertRaises(SolveFailure):
            solve_count_state(*args, options=TIGHT)

    def test_preconditioning_changes_work_not_the_root(self):
        args = system()
        a, _ = solve_count_state(*args, options=TIGHT)
        unconditioned = SolverOptions(**{**TIGHT.__dict__, 'precondition': False})
        b, _ = solve_count_state(*args, options=unconditioned)
        torch.testing.assert_close(a, b, atol=2e-11, rtol=2e-11)

    def test_residual_descent_fallback_after_linear_work_limit(self):
        args = system()
        options = SolverOptions(atol=1e-8, rtol=1e-8, newton_steps=80,
                                gmres_steps=1, restart=1, linear_rtol=1e-12)
        root, report = solve_count_state(*args, options=options)
        exact, _ = solve_count_state(*args, options=TIGHT)
        self.assertTrue(any(x['direction'] == 'residual' for x in report['history']))
        torch.testing.assert_close(root, exact, atol=3e-8, rtol=3e-8)

    def test_no_edge_implicit_backward_returns_zero_empty_coefficient_gradient(self):
        b, u, beta, c, s, mu, a, e = system()
        c = torch.empty((0, 2), dtype=DTYPE, requires_grad=True)
        edges = torch.empty((0, 2), dtype=torch.long)
        b = b[:1].clone().requires_grad_()
        z, _ = solve_count_state(b, u, beta[:1], c, s, mu, a, edges, options=TIGHT)
        b_grad, c_grad = torch.autograd.grad(z.sum(), (b, c))
        self.assertTrue(torch.isfinite(b_grad).all())
        self.assertEqual(c_grad.shape, c.shape)


class ObservationModelChecks(unittest.TestCase):
    def test_patient_balanced_scaler_uses_only_supplied_training_images(self):
        cases = (image('a', 'p1'), image('b', 'p1', 2.), image('c', 'p2', 4.))
        scaler = FeatureScaler(2)
        scaler.fit(cases)
        expected = .25*cases[0].features.mean(0)+.25*cases[1].features.mean(0)+.5*cases[2].features.mean(0)
        torch.testing.assert_close(scaler.center, expected)
        original = scaler.center.clone()
        scaler(image('unseen', 'p3', 1000.).features)
        torch.testing.assert_close(scaler.center, original)
        self.assertEqual(scaler.fit_groups, ('p1', 'p2'))

    def test_missing_is_masked_and_observed_zero_has_gradient(self):
        x = image()
        mask = torch.tensor([[True, False, True]]*3)
        y = torch.tensor([[0., float('nan'), 2.]]*3, dtype=DTYPE)
        obs = CountObservation(x.support_ids, ('g0', 'g1', 'g2'), y, mask,
                               x.assay, x.support, 'constructed')
        obs.validate(x)
        eta = torch.zeros((3, 3), dtype=DTYPE, requires_grad=True)
        loss = native_count_score(eta, obs)
        grad, = torch.autograd.grad(loss, (eta,))
        torch.testing.assert_close(grad[:, 1], torch.zeros(3, dtype=DTYPE))
        self.assertTrue(torch.all(grad[:, 0] > 0))
        self.assertTrue(torch.all(grad[:, 2] < 0))

    def test_query_panel_common_state_and_saved_contract(self):
        torch.manual_seed(2)
        x = image()
        model = estimator()
        model.fit_preprocessing((x,))
        with torch.no_grad():
            model.drive.weight.fill_(.03)
            model.drive.bias.copy_(torch.tensor([.15, -.1], dtype=DTYPE))
            model.skew_raw[0, 1] = .4
        inferred = model.infer(x)
        whole = model.query(inferred)
        subset = model.query(inferred, ('g2', 'g0'))
        torch.testing.assert_close(whole.state, subset.state, atol=0, rtol=0)
        torch.testing.assert_close(whole.log_mean[:, [2, 0]], subset.log_mean, atol=1e-14, rtol=1e-14)
        restored = estimator()
        restored.load_state_dict(copy.deepcopy(model.state_dict()))
        torch.testing.assert_close(restored.predict(x).mean, whole.mean, atol=2e-11, rtol=2e-11)
        self.assertEqual(restored.scaler.fit_groups, ('p1',))
        with torch.no_grad():
            model.intercept.add_(.01)
        with self.assertRaises(ValueError):
            model.query(inferred)
        with self.assertRaises(ValueError):
            estimator('direct').load_state_dict(copy.deepcopy(model.state_dict()))
        changed_solver = estimator(options=SolverOptions())
        with self.assertRaises(ValueError):
            changed_solver.load_state_dict(copy.deepcopy(restored.state_dict()))

    def test_id_and_prior_ancestry_mismatch_rejected(self):
        x = image()
        bad = CountObservation(tuple(reversed(x.support_ids)), ('g0',),
            torch.ones((3, 1), dtype=DTYPE), torch.ones((3, 1), dtype=torch.bool),
            x.assay, x.support, 'constructed')
        with self.assertRaises(ValueError):
            bad.validate(x)
        model = estimator()
        model.prior_fit_groups = ('not_training',)
        with self.assertRaises(ValueError):
            model.fit_preprocessing((x,))

    def test_constructed_end_to_end_updates_all_families(self):
        x = image()
        obs = CountObservation(x.support_ids, ('g0', 'g1', 'g2'),
            torch.tensor([[0., 2., 1.], [1., 3., 0.], [2., 0., 4.]], dtype=DTYPE),
            torch.ones((3, 3), dtype=torch.bool), x.assay, x.support, 'constructed')
        for family in ('direct', 'direct_mlp', 'monotone', 'state'):
            torch.manual_seed(7)
            model = estimator(family)
            before = model.intercept.detach().clone()
            history = fit_estimator(model, ((x, obs),), steps=2)
            self.assertEqual(len(history), 2)
            self.assertFalse(torch.equal(model.intercept, before))
            self.assertTrue(model.predict(x).diagnostics['converged'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
