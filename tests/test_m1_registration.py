"""REG-R1 algebra/API fixtures; no scientific teacher, report score or fit."""
import inspect
import unittest

import numpy as np
import torch

from src.m1_registration import (
    RegistrationField, binomial_log_likelihood, frozen_configs,
    registration_objective, registration_posterior,
)


class RegistrationBehavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.z = torch.tensor([[[1.2, -.7], [-.4, .9]],
                               [[.2, -.3], [1.1, -.8]]], dtype=torch.float64)
        self.c = torch.tensor([[3., 0.], [1., 2.]], dtype=torch.float64)
        self.l = torch.tensor([[4., 3.], [2., 4.]], dtype=torch.float64)
        self.rho = torch.tensor([[.7, .3], [.4, .6]], dtype=torch.float64)

    def test_binomial_matches_scalar_oracle_and_optional_constant(self):
        actual = binomial_log_likelihood(self.z, self.c, self.l)
        oracle = np.empty((2, 2, 2))
        for p in range(2):
            for k in range(2):
                for i in range(2):
                    z = float(self.z[p, k, i]); c = float(self.c[p, i]); l = float(self.l[p, i])
                    oracle[p, k, i] = -c * np.logaddexp(0., -z) - (l-c) * np.logaddexp(0., z)
        np.testing.assert_allclose(actual.numpy(), oracle, atol=1e-14)
        constant = torch.lgamma(self.l+1)-torch.lgamma(self.c+1)-torch.lgamma(self.l-self.c+1)
        np.testing.assert_allclose(binomial_log_likelihood(self.z, self.c, self.l, True), actual+constant[:, None], atol=1e-14)

    def test_joint_normalization_is_outside_logsumexp(self):
        ell = binomial_log_likelihood(self.z, self.c, self.l).sum(-1)
        expected = -(torch.logsumexp(torch.log(self.rho)+ell, dim=1)/2).mean()
        inside = -torch.logsumexp(torch.log(self.rho)+ell/2, dim=1).mean()
        actual = registration_objective(self.z, self.c, self.l, self.rho, "joint")
        self.assertAlmostEqual(float(actual), float(expected), places=13)
        self.assertGreater(abs(float(actual-inside)), .01)

    def test_one_site_joint_equals_site_mixture(self):
        args = self.z[:, :, :1], self.c[:, :1], self.l[:, :1], self.rho
        self.assertAlmostEqual(float(registration_objective(*args, "joint")), float(registration_objective(*args, "site_mixture")), places=13)

    def test_joint_and_site_mixture_are_distinct_generally(self):
        joint = registration_objective(self.z, self.c, self.l, self.rho, "joint")
        site = registration_objective(self.z, self.c, self.l, self.rho, "site_mixture")
        self.assertGreater(abs(float(joint-site)), .01)

    def test_point_prior_at_native_shift_collapses_all_modes(self):
        prior = torch.tensor([[1., 0.], [1., 0.]], dtype=torch.float64)
        values = [registration_objective(self.z, self.c, self.l, prior, mode) for mode in RegistrationField.MODES]
        np.testing.assert_allclose([float(x) for x in values], float(values[0]), atol=1e-13)

    def test_shift_invariant_gradients_and_map_constant(self):
        z = self.z[:, :1].repeat(1, 2, 1).detach().requires_grad_(True)
        base = registration_objective(z, self.c, self.l, self.rho, "joint")
        for mode in ("site_mixture", "expected_log", "mean_field", "native"):
            self.assertAlmostEqual(float(registration_objective(z, self.c, self.l, self.rho, mode)), float(base), places=12)
        # MAP includes the joint prior term; its additive constant cannot be erased.
        map_value = registration_objective(z, self.c, self.l, self.rho, "MAP")
        constant = -torch.log(self.rho.max(1).values).mean()/2
        self.assertAlmostEqual(float(map_value-base), float(constant), places=12)
        # Constrain the repeated logits to the SAME underlying field parameter.
        field = self.z[:, 0].detach().requires_grad_(True)
        gradients = []
        for mode in RegistrationField.MODES:
            loss = registration_objective(field[:, None].repeat(1, 2, 1), self.c, self.l, self.rho, mode)
            gradients.append(torch.autograd.grad(loss, field)[0].numpy())
        for gradient in gradients[1:]:
            np.testing.assert_allclose(gradient, gradients[0], atol=1e-13)

    def test_gradient_matches_finite_difference_all_modes(self):
        for mode in RegistrationField.MODES:
            z = self.z.clone().requires_grad_(True)
            value = registration_objective(z, self.c, self.l, self.rho, mode)
            gradient = torch.autograd.grad(value, z)[0]
            step = torch.zeros_like(z); step[0, 1, 1] = 1e-6
            high = registration_objective(z.detach()+step, self.c, self.l, self.rho, mode)
            low = registration_objective(z.detach()-step, self.c, self.l, self.rho, mode)
            self.assertAlmostEqual(float(gradient[0, 1, 1]), float((high-low)/2e-6), places=7)

    def test_count_limits_stability_and_invalid_inputs(self):
        z = torch.tensor([[[1000., -1000., 0.], [-1000., 1000., 0.]]], dtype=torch.float64, requires_grad=True)
        c = torch.tensor([[10., 0., 0.]], dtype=torch.float64)
        l = torch.tensor([[10., 10., 0.]], dtype=torch.float64)
        rho = torch.tensor([[.5, .5]], dtype=torch.float64)
        for mode in RegistrationField.MODES:
            loss = registration_objective(z, c, l, rho, mode)
            self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, z, retain_graph=True)[0]).all().item())
        for bad in (torch.tensor([[.5, 0.]]), torch.tensor([[5., 0.]]), torch.tensor([[float("nan"), 0.]])):
            with self.assertRaises(ValueError):
                binomial_log_likelihood(self.z, bad, self.l)
        with self.assertRaises(ValueError):
            registration_objective(self.z, self.c, self.l, self.rho*2, "joint")

    def test_posterior_is_fit_only_and_predict_uses_prior(self):
        model = RegistrationField(n_features=2, n_shifts=2, width=4, ridge=.01)
        x = np.arange(24., dtype=float).reshape(2, 2, 3, 2)/12-1
        prior = np.array([[.7, .3], [.4, .6]])
        logits = model.logits(x, prior)
        expected = (torch.as_tensor(prior)[:, :, None]*torch.sigmoid(logits)).sum(1).detach().numpy()
        np.testing.assert_allclose(model.predict(x, prior), expected, atol=1e-14)
        self.assertEqual(list(inspect.signature(model.predict).parameters), ["features", "prior"])
        with self.assertRaises(TypeError):
            model.predict(x, prior, counts=np.ones((2, 3)))
        a = registration_posterior(self.z, self.c, self.l, self.rho)
        b = registration_posterior(self.z, self.l-self.c, self.l, self.rho)
        np.testing.assert_allclose(a.sum(1).numpy(), 1., atol=1e-14)
        self.assertGreater(float(torch.abs(a-b).max()), .01)
        np.testing.assert_array_equal(model.predict(x, prior), expected)

    def test_deterministic_initialization_permutations_and_shift_invariance(self):
        x = np.arange(24., dtype=float).reshape(2, 2, 3, 2)/12-1
        prior = np.array([[.7, .3], [.4, .6]])
        for family, width in (("shared", 4), ("flex_context", 8)):
            model = RegistrationField(2, 2, width, .01, field_type=family)
            duplicate = RegistrationField(2, 2, width, .01, field_type=family)
            np.testing.assert_array_equal(model.predict(x, prior), duplicate.predict(x, prior))
            expected = model.predict(x, prior)
            np.testing.assert_allclose(model.predict(x[::-1].copy(), prior[::-1].copy()), expected[::-1], atol=1e-13)
            np.testing.assert_allclose(model.predict(x[:, :, [2, 0, 1]], prior), expected[:, [2, 0, 1]], atol=1e-13)
        invariant = np.repeat(x[:, :1], 2, axis=1)
        values = [RegistrationField(2, 2, 4, .01, mode).predict(invariant, prior) for mode in RegistrationField.MODES]
        for value in values[1:]:
            np.testing.assert_allclose(value, values[0], atol=1e-13)

    def test_penalty_mean_and_frozen_configuration_menu(self):
        model = RegistrationField(2, 2, 4, .01)
        x = np.arange(16., dtype=float).reshape(2, 2, 2, 2)/16
        data = registration_objective(model.logits(x, self.rho), self.c, self.l, self.rho, "joint")
        theta = torch.cat([parameter.reshape(-1) for parameter in model.parameters()])
        self.assertAlmostEqual(float(model.objective(x, self.rho, self.c, self.l)-data), float(.01*theta.square().mean()), places=13)
        self.assertEqual([(c["width"], c["ridge"]) for c in frozen_configs("shared")], [(4, 0.), (4, .01), (8, 0.), (8, .01)])
        self.assertEqual([(c["width"], c["ridge"]) for c in frozen_configs("flex_context")], [(8, 0.), (8, .01), (16, 0.), (16, .01)])


def run_resource_fixture():
    """ONE explicitly invoked dummy fit; no truth, operator or report score."""
    import hashlib
    import threading
    import time
    import psutil

    torch.set_num_threads(1)
    features = np.arange(4*3*8*2, dtype=np.float64).reshape(4, 3, 8, 2)/191-.5
    prior = np.tile(np.array([[.5, .25, .25]], dtype=np.float64), (4, 1))
    counts = np.array([[0, 1, 2, 3, 2, 4, 1, 0], [1, 0, 3, 2, 4, 1, 2, 1],
                       [2, 1, 0, 4, 3, 2, 1, 2], [1, 2, 3, 0, 1, 4, 2, 3]], dtype=np.float64)
    totals = np.full((4, 8), 5., dtype=np.float64)
    model = RegistrationField(2, 3, width=4, ridge=.01, mode="joint")
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.05):
            rss.append(process.memory_info().rss)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        model.fit(features, prior, counts, totals)
    finally:
        wall = time.perf_counter()-wall_start
        cpu = time.process_time()-cpu_start
        stop.set(); sampler.join()
        rss.append(process.memory_info().rss)
    predicted = model.predict(features, prior)
    assert predicted.shape == (4, 8) and np.isfinite(predicted).all()
    assert (predicted >= 0).all() and (predicted <= 1).all()
    assert model.fit_stats["objective_evaluations"] <= 80
    assert model.fit_stats["optimizer_iterations"] <= 80
    assert all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
    assert not any(key in model.__dict__ for key in ("counts", "totals", "posterior", "features", "prior"))
    result = dict(model.fit_stats)
    trace = result.pop("objective_trace")
    result.update({"fixture": "fixed_dummy_P4_K3_N8_D2_one_fit_no_report_score",
                   "fixture_sha256_float64_concat": hashlib.sha256(b"".join(value.tobytes() for value in (features, prior, counts, totals))).hexdigest(),
                   "config": {"field_type": "shared", "width": 4, "ridge": .01, "mode": "joint", "seed": 0},
                   "wall_seconds_fit_including_optimizer_setup": wall, "cpu_seconds_fit_including_optimizer_setup": cpu,
                   "rss_sample_count": len(rss), "rss_sampling_interval_seconds": .05,
                   "rss_start_bytes": rss[0], "rss_end_bytes": rss[-1], "rss_max_sampled_bytes": max(rss),
                   "rss_is_continuous_peak": False, "objective_first": trace[0], "objective_last_evaluated": trace[-1],
                   "prediction_contract_passed": True, "torch_version": torch.__version__, "psutil_version": psutil.__version__})
    return result


if __name__ == "__main__":
    unittest.main()
