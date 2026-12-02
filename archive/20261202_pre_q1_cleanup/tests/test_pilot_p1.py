"""Numerical contracts for the Paradigm I pilot."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nchypergeom_fisher

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.pilots.p1_conditional_enrichment import (
    CudaFisher, covariance, fisher_nll, ipf, oracle, poisson_cells, svec)


class MarginalTests(unittest.TestCase):
    def test_marginals_positive_and_cross_ratio_invariance(self):
        rng = np.random.default_rng(42)
        base = rng.lognormal(size=(13, 7))
        kernel = base * rng.lognormal(size=base.shape)
        result, error = ipf(kernel, base.sum(1), base.sum(0))
        self.assertGreater(result.min(), 0)
        self.assertLessEqual(error, 2e-11)
        np.testing.assert_allclose(result.sum(1), base.sum(1), rtol=2e-11)
        np.testing.assert_allclose(result.sum(0), base.sum(0), rtol=2e-11)
        def log_cross(a):
            z = np.log(a)
            return z - z[:, :1] - z[:1, :] + z[0, 0]
        np.testing.assert_allclose(log_cross(result), log_cross(kernel), atol=2e-13)

    def test_certified_oracle_is_native_deviance_optimum(self):
        y = np.array([[9., 0.], [3., 8.]])
        rows, cols = np.array([5., 15.]), np.array([11., 9.])
        def objective(u):
            return poisson_cells(y, np.array([[u, 5-u], [11-u, 4+u]])).mean()
        truth = min(objective(5.), minimize_scalar(objective, bounds=(1e-10, 5.),
                                                    method="bounded").fun)
        upper, lower = oracle(y, rows, cols)
        self.assertLessEqual(lower, truth + 1e-10)
        self.assertGreaterEqual(upper, truth - 1e-10)
        self.assertLessEqual(upper-lower, 5e-7)
        proxy, _ = ipf(y + 1e-6, rows, cols)
        self.assertGreaterEqual(poisson_cells(y, proxy).mean() + 1e-10, upper)


class FisherTests(unittest.TestCase):
    def test_probability_and_gradient_against_independent_reference(self):
        for a, b, c, d in ((4, 3, 2, 8), (12, 0, 8, 4), (0, 0, 2, 7), (53, 27, 59, 44)):
            r1, r2, c1 = a+b, c+d, a+c
            for eta in (-4., -.65, 0., 1.72, 4.):
                nll, grad = fisher_nll(a, r1, r2, c1, eta)
                expected = -nchypergeom_fisher.logpmf(a, r1+r2, c1, r1, np.exp(eta))
                h = 2e-6
                fd = (fisher_nll(a, r1, r2, c1, eta+h)[0] -
                      fisher_nll(a, r1, r2, c1, eta-h)[0]) / (2*h)
                self.assertAlmostEqual(nll, expected, places=10)
                self.assertAlmostEqual(grad, fd, places=6)

    def test_cuda_counts_and_score_match_scalar_reference(self):
        import torch
        if not (torch.cuda.is_available() and sys.platform == "win32"):
            self.skipTest("Pilot CUDA kernel runs on the Windows CUDA runtime")
        y = np.array([[1, 0, 27], [4, 7, 9], [12, 6, 81], [0, 0, 0], [140, 200, 70]])
        i, j = np.array([0, 1, 2, 2, 4]), np.array([1, 2, 3, 4, 0])
        eta = np.array([[.1, 2.], [-1.35, .9], [0., -9.], [5., -.09], [-9., 12.]])
        weights = np.arange(1, len(i)+1) / 30
        tensors = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device="cuda")
        args = [*(tensors(x, torch.int32) for x in (y, i, j)), tensors(eta, torch.float32),
                tensors(weights, torch.float32), tensors(gammaln(np.arange(450)+1.), torch.float64)]
        loss, gradient = CudaFisher(torch)(*args)
        expected = np.empty((*eta.shape, 2))
        for e, (r, s) in enumerate(zip(i, j)):
            for g in range(2):
                a, b = y[r, g:g+2]
                c, d = y[s, g:g+2]
                expected[e, g] = np.array(fisher_nll(a, a+b, c+d, a+c, eta[e, g])) * weights[e]
        np.testing.assert_allclose(loss.cpu(), expected[..., 0], rtol=2e-6, atol=3e-6)
        np.testing.assert_allclose(gradient.cpu(), expected[..., 1], rtol=2e-6, atol=3e-6)


class CovarianceTests(unittest.TestCase):
    def test_equal_means_different_heterogeneity_and_psd(self):
        center = np.linspace(-1., 1., 16)
        delta = np.arange(16.) / 8
        uniform = np.repeat(center[None, :], 196, axis=0)
        mixture = np.r_[uniform[:98] + delta, uniform[98:] - delta]
        v0, v1 = covariance(uniform), covariance(mixture)
        np.testing.assert_allclose(uniform.mean(0), mixture.mean(0), atol=1e-14)
        np.testing.assert_allclose(v0, 0, atol=1e-25)
        np.testing.assert_allclose(v1, np.outer(delta, delta), atol=1e-13)
        self.assertGreater(np.trace(v1), 0)
        self.assertGreaterEqual(np.linalg.eigvalsh(v1).min(), -1e-12)
        self.assertAlmostEqual(svec(v1) @ svec(v1), np.sum(v1*v1), places=10)


if __name__ == "__main__":
    unittest.main()
