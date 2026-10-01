"""Deterministic transport arithmetic fixtures, not model/scientific fits."""
import inspect
import math
import unittest

import numpy as np
from scipy.optimize import minimize

from src.m1_soft_transport import (
    barycentric_readout, direct_row_coupling, fixed_point_row_coupling,
    predict_transport_field, solve_soft_transport, transport_gradient,
    transport_objective,
)


class SoftTransportBehavior(unittest.TestCase):
    def setUp(self):
        self.mu = np.array([.4, .6])
        self.nu = np.array([.7, .3])
        self.cost = np.array([[0., 1.], [2., .25]])

    def assert_converged(self, result):
        self.assertEqual(result["status"], "CONVERGED")
        self.assertTrue(result["converged"])
        self.assertGreater(result["iterations"], 0)
        self.assertLessEqual(result["iterations"], 10000)
        self.assertLessEqual(result["row_residual"], 1e-12)
        self.assertTrue(np.isfinite(result["objective"]))

    def test_one_row_analytic_exponent_and_kappa0(self):
        cost = np.array([[0., 2*math.log(3)]])
        nu = np.array([.75, .25])
        soft = solve_soft_transport(cost, [1.], nu, 1., 1., tol=1e-12)
        self.assert_converged(soft)
        np.testing.assert_allclose(soft["coupling"], [[.9, .1]], atol=2e-12)
        self.assertAlmostEqual(soft["objective"], 2*math.log(6/5), places=11)
        row = solve_soft_transport(cost, [1.], nu, 1., 0., tol=1e-12)
        self.assert_converged(row)
        np.testing.assert_allclose(row["coupling"], [[27/28, 1/28]], atol=1e-14)
        np.testing.assert_allclose(row["coupling"], direct_row_coupling(cost, [1.], nu, 1.), atol=1e-14)
        self.assertEqual(row["iterations"], 1)

    def test_zero_cost_base_measure_and_one_atom(self):
        for kappa in (0., 1., np.inf):
            result = solve_soft_transport(np.zeros((2, 2)), self.mu, self.nu, .5, kappa)
            self.assert_converged(result)
            np.testing.assert_allclose(result["coupling"], self.mu[:, None]*self.nu, atol=1e-14)
            self.assertAlmostEqual(result["objective"], 0., places=13)
            one = solve_soft_transport([[.25], [1.5]], self.mu, [1.], .5, kappa)
            self.assert_converged(one)
            np.testing.assert_allclose(one["coupling"][:, 0], self.mu, atol=1e-14)
            np.testing.assert_allclose(barycentric_readout(one["coupling"], self.mu, [.3]), .3, atol=1e-14)

    def test_independent_scalar_objective_and_gradient(self):
        pi = np.array([[.2, .2], [.5, .1]])
        tau, kappa = .5, 1.
        m = self.mu[:, None]*self.nu
        q = pi.sum(0)
        expected = sum(pi[i,k]*self.cost[i,k]+tau*(pi[i,k]*math.log(pi[i,k]/m[i,k])-pi[i,k]+m[i,k]) for i in range(2) for k in range(2))
        expected += kappa*sum(q[k]*math.log(q[k]/self.nu[k])-q[k]+self.nu[k] for k in range(2))
        self.assertAlmostEqual(transport_objective(pi, self.cost, self.mu, self.nu, tau, kappa), expected, places=13)
        gradient = transport_gradient(pi, self.cost, self.mu, self.nu, tau, kappa)
        step = np.zeros_like(pi); step[0, 1] = 1e-6
        numeric = (transport_objective(pi+step, self.cost, self.mu, self.nu, tau, kappa)-transport_objective(pi-step, self.cost, self.mu, self.nu, tau, kappa))/2e-6
        self.assertAlmostEqual(gradient[0, 1], numeric, places=8)

    def test_original_objective_two_independent_slsqp_oracles(self):
        cases = [(self.cost, self.mu, self.nu, .5, 1.),
                 (np.array([[.25,1.5],[1.,.125],[.5,.75]]), np.array([.2,.3,.5]), np.array([.6,.4]), .75, .4)]
        for cost, mu, nu, tau, kappa in cases:
            n, k = cost.shape
            base = mu[:, None]*nu
            # Independent oracle: direct scalar/vector equation, no module helper.
            def objective(flat):
                pi = flat.reshape(n, k); q = pi.sum(0)
                return np.sum(pi*cost)+tau*np.sum(pi*np.log(pi/base)-pi+base)+kappa*np.sum(q*np.log(q/nu)-q+nu)
            def gradient(flat):
                pi = flat.reshape(n, k); q = pi.sum(0)
                return (cost+tau*np.log(pi/base)+kappa*np.log(q/nu)[None]).reshape(-1)
            constraint_matrix = np.zeros((n, n*k))
            for i in range(n):
                constraint_matrix[i, i*k:(i+1)*k] = 1.
            oracle = minimize(objective, base.reshape(-1), method="SLSQP", jac=gradient,
                              constraints={"type":"eq", "fun":lambda x:constraint_matrix@x-mu,
                                           "jac":lambda x:constraint_matrix},
                              bounds=[(1e-12, None)]*(n*k), options={"maxiter":1000,"ftol":1e-12})
            self.assertTrue(oracle.success, oracle.message)
            self.assertGreater(float(oracle.x.min()), 1e-8)  # Artificial bound inactive.
            result = solve_soft_transport(cost, mu, nu, tau, kappa, tol=1e-12)
            self.assert_converged(result)
            self.assertLessEqual(abs(result["objective"]-oracle.fun), 1e-9*(1+abs(oracle.fun)))
            np.testing.assert_allclose(result["coupling"].reshape(-1), oracle.x, atol=1e-8, rtol=0)
            g = gradient(result["coupling"].reshape(-1)).reshape(n,k)
            centered = g-(result["coupling"]*g).sum(1)[:,None]/mu[:,None]
            self.assertLess(float(np.abs(centered).max()), 1e-10)

    def test_fresh_stationarity_gap_and_global_bias_identity(self):
        result = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1., tol=1e-12)
        self.assert_converged(result)
        self.assertGreater(result["column_residual"], .01)
        self.assertLess(result["stationarity_residual"], 1e-10)
        self.assertEqual(result["gap_status"], "AVAILABLE")
        self.assertGreaterEqual(result["duality_gap"], 0.)
        self.assertLess(result["duality_gap"], 1e-10)
        self.assertLessEqual(result["dual_objective"], result["objective"]+1e-12)
        copied = fixed_point_row_coupling(self.cost, self.mu, self.nu, .5, 1., result["column_mass"])
        np.testing.assert_allclose(copied, result["coupling"], atol=2e-12)

    def test_hard_both_marginals_and_separability(self):
        hard = solve_soft_transport(self.cost, self.mu, self.nu, .5, np.inf, tol=1e-12)
        self.assert_converged(hard)
        np.testing.assert_allclose(hard["coupling"].sum(1), self.mu, atol=1e-13)
        np.testing.assert_allclose(hard["coupling"].sum(0), self.nu, atol=1e-12)
        self.assertLess(hard["hard_separability_residual"], 1e-12)
        self.assertEqual(hard["objective_role"], "BASE_VALUE_OF_HARD_ITERATE")
        self.assertEqual(hard["gap_status"], "UNAVAILABLE_HARD_APPROXIMATE_FEASIBILITY")
        self.assertIsNone(hard["duality_gap"])
        large = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1000., tol=1e-10)
        self.assert_converged(large)
        self.assertLess(float(np.abs(large["coupling"]-hard["coupling"]).max()), 5e-4)

    def test_permutation_and_row_cost_offset(self):
        result = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1., tol=1e-12)
        perm = solve_soft_transport(self.cost[::-1, ::-1], self.mu[::-1], self.nu[::-1], .5, 1., tol=1e-12)
        self.assert_converged(perm)
        np.testing.assert_allclose(perm["coupling"], result["coupling"][::-1, ::-1], atol=2e-12)
        shifted = solve_soft_transport(self.cost+np.array([[2.],[-3.]]), self.mu, self.nu, .5, 1., tol=1e-12)
        self.assert_converged(shifted)
        np.testing.assert_allclose(shifted["coupling"], result["coupling"], atol=2e-12)
        self.assertAlmostEqual(shifted["objective"]-result["objective"], float(self.mu@np.array([2.,-3.])), places=11)

    def test_mass_preserving_row_and_column_duplication(self):
        result = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1., tol=1e-12)
        row = solve_soft_transport(self.cost[[0,0,1]], [.2,.2,.6], self.nu, .5, 1., tol=1e-12)
        self.assert_converged(row)
        np.testing.assert_allclose(row["coupling"][:2], np.repeat(result["coupling"][:1]/2, 2, axis=0), atol=2e-12)
        np.testing.assert_allclose(row["coupling"][2], result["coupling"][1], atol=2e-12)
        col = solve_soft_transport(self.cost[:, [0,0,1]], self.mu, [.35,.35,.3], .5, 1., tol=1e-12)
        self.assert_converged(col)
        np.testing.assert_allclose(col["coupling"][:,:2].sum(1), result["coupling"][:,0], atol=2e-12)
        self.assertAlmostEqual(col["objective"], result["objective"], places=12)

    def test_strict_domain_and_zero_rejection_without_epsilon(self):
        bad = [({"mu":[0.,1.]},), ({"nu":[1.,0.]},), ({"mu":[.4,.7]},),
               ({"nu":[-.1,1.1]},), ({"cost":[[0.,np.inf],[1.,0.]]},),
               ({"tau":0.},), ({"tau":np.inf},), ({"kappa":-1.},), ({"kappa":np.nan},),
               ({"maxiter":10001},), ({"tol":0.},)]
        default = dict(cost=self.cost, mu=self.mu, nu=self.nu, tau=.5, kappa=1.)
        for (override,) in bad:
            with self.assertRaises(ValueError):
                solve_soft_transport(**dict(default, **override))

    def test_budget_exhaustion_does_not_release_field(self):
        result = solve_soft_transport(self.cost, self.mu, self.nu, .5, 1., maxiter=1, tol=1e-12)
        self.assertFalse(result["converged"])
        self.assertEqual(result["status"], "MAXITER_EXHAUSTED")
        self.assertEqual(result["iterations"], 1)
        self.assertGreater(result["stationarity_residual"], 1e-8)
        field = predict_transport_field(self.cost, self.mu, self.nu, [.2,.8], .5, 1., maxiter=1, tol=1e-12)
        self.assertIsNone(field["field"])

    def test_small_tau_materialization_failure_is_truthful(self):
        result = solve_soft_transport([[0.,1.],[1.,0.]], [.5,.5], [.5,.5], 1e-4, 1.)
        self.assertFalse(result["converged"])
        self.assertEqual(result["status"], "NUMERICAL_UNDERFLOW")
        self.assertIsNone(result["coupling"])
        self.assertTrue(np.isfinite(result["log_coupling"]).all())

    def test_hard_budget_exhaustion_labels_infeasible_iterate_truthfully(self):
        packet = predict_transport_field(self.cost, self.mu, self.nu, [.2,.8],
                                         .5, np.inf, maxiter=1, tol=1e-12)
        result = packet["solver"]
        self.assertFalse(result["converged"])
        self.assertEqual(result["status"], "MAXITER_EXHAUSTED")
        self.assertEqual(result["iterations"], 1)
        self.assertIsNone(packet["field"])
        self.assertGreater(result["column_residual"], .1)
        self.assertGreater(result["column_relative_residual"], .5)
        self.assertEqual(result["objective_role"], "BASE_VALUE_OF_HARD_ITERATE")
        self.assertTrue(np.isfinite(result["objective"]))
        self.assertEqual(result["objective"], transport_objective(
            result["coupling"], self.cost, self.mu, self.nu, .5, 0.))
        self.assertEqual(transport_objective(
            result["coupling"], self.cost, self.mu, self.nu, .5, np.inf), np.inf)

    def test_log_entropy_base_avoids_product_underflow(self):
        # mu*nu at(1,1) underflows, yet all optimal Pi entries remain normal.
        mass = np.array([1., 1e-200])
        cost = np.array([[0., -500.], [0., -500.]])
        result = solve_soft_transport(cost, mass, mass, 1., 0., tol=1e-12)
        self.assert_converged(result)
        self.assertGreater(float(result["coupling"].min()), np.finfo(float).tiny)
        self.assertTrue(np.isfinite(result["objective"]))
        self.assertAlmostEqual(result["objective"], -math.log(1+1e-200*math.exp(500)), places=10)

    def test_query_independent_bounded_fraction_readout_and_no_rna_api(self):
        packet = predict_transport_field(self.cost, self.mu, self.nu, [.2,.8], .5, 1.)
        self.assert_converged(packet["solver"])
        self.assertEqual(packet["field"].shape, (2,))
        self.assertTrue((packet["field"] >= .2).all() and (packet["field"] <= .8).all())
        pi = packet["solver"]["coupling"]
        np.testing.assert_allclose(barycentric_readout(pi, self.mu, [.3,.3]), .3, atol=1e-14)
        self.assertEqual(list(inspect.signature(barycentric_readout).parameters), ["coupling", "mu", "reference_values"])
        with self.assertRaises(TypeError):
            predict_transport_field(self.cost, self.mu, self.nu, [.2,.8], .5, 1., counts=[1,2])
        with self.assertRaises(ValueError):
            barycentric_readout(pi, self.mu, [.2,1.1])


def run_resource_fixture():
    """Explicitly invoked ONE literal dummy primitive; no outer learner/report."""
    import hashlib
    import threading
    import time
    import psutil
    import scipy

    cost = np.array([[.1,.7,1.2],[.3,.2,.9],[1.,.4,.2],[.2,.8,.6],
                     [.6,.3,.5],[.9,.7,.1],[.5,.9,.3],[.4,.6,.8]], dtype=np.float64)
    mu = np.full(8, 1/8, dtype=np.float64)
    nu = np.array([.5,.3,.2], dtype=np.float64)
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.005):
            rss.append(process.memory_info().rss)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        result = solve_soft_transport(cost, mu, nu, .75, 1., maxiter=10000, tol=1e-9)
    finally:
        wall, cpu = time.perf_counter()-wall_start, time.process_time()-cpu_start
        stop.set(); sampler.join(); rss.append(process.memory_info().rss)
    assert result["converged"]
    return {"fixture":"literal_N8_K3_cost_mu_nu_one_primitive_no_report_or_accuracy",
            "fixture_sha256_float64_concat":hashlib.sha256(b"".join(value.tobytes() for value in (cost,mu,nu))).hexdigest(),
            "wall_seconds_solver":wall,"cpu_seconds_solver":cpu,
            "rss_sample_count":len(rss),"rss_sampling_interval_seconds":.005,
            "rss_start_bytes":rss[0],"rss_end_bytes":rss[-1],"rss_max_sampled_bytes":max(rss),
            "rss_is_continuous_peak":False,"status":result["status"],
            "iterations":result["iterations"],"objective_evaluations":result["objective_evaluations"],
            "row_projections":result["row_projections"],"objective":result["objective"],
            "row_residual":result["row_residual"],"column_residual":result["column_residual"],
            "stationarity_residual":result["stationarity_residual"],"duality_gap":result["duality_gap"],
            "gap_status":result["gap_status"],"maxiter":10000,"tol":1e-9,"tau":.75,"kappa":1.,
            "numpy_version":np.__version__,"scipy_version":scipy.__version__,"psutil_version":psutil.__version__}


if __name__ == "__main__":
    unittest.main()
