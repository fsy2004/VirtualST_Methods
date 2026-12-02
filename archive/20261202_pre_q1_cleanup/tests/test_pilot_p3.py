"""Behavioral contracts for the exact Paradigm III pilot."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.pilots.p3_double_contrast_state import (
    UnidentifiableContrast, disjoint, kernel_predict, ratio, solve_contrasts, split_program,
)


class DoubleContrastTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.a = rng.uniform(0, 1, (24, 3))
        self.u = rng.normal(size=(24, 2))
        self.b = rng.normal(size=24)
        x = rng.normal(size=(24, 24))
        self.sigma = x @ x.T + np.eye(24)

    def test_exact_constraints_and_minimum_variance(self):
        a, u, b = self.a, self.u, self.b
        m = np.column_stack((a, u, b))
        rhs = np.zeros((6, 2))
        rhs[-1, 0], rhs[1, 1] = 1, 1
        for covariance in (self.sigma, self.sigma.diagonal()):
            with self.subTest(covariance=covariance.ndim):
                fit = solve_contrasts(a, u, b, covariance, 1)
                coef = np.column_stack((fit.c, fit.d))
                np.testing.assert_allclose(m.T @ coef, rhs, atol=1e-12)
                sigma = covariance if covariance.ndim == 2 else np.diag(covariance)
                projected = m @ np.linalg.lstsq(m, sigma @ coef, rcond=None)[0]
                np.testing.assert_allclose(sigma @ coef, projected, atol=1e-12)

    def test_exact_unidentifiability_with_redundant_nuisance(self):
        with self.assertRaises(UnidentifiableContrast):
            solve_contrasts(self.a, self.u, self.a[:, 0] + 2 * self.u[:, 1], self.sigma, 0)
        u = np.column_stack((self.u, self.u[:, 0], np.zeros(24)))
        fit = solve_contrasts(self.a, u, self.b, self.sigma, 0)
        np.testing.assert_allclose(u.T @ fit.c, 0, atol=1e-12)

    def test_ratio_recovery_with_varying_lineage_and_nuisance(self):
        fit = solve_contrasts(self.a, self.u, self.b, self.sigma, 1)
        pi = np.array([[.65, .05, .30], [.4, .20, .4], [.10, .85, .05]])
        s = np.array([.15, .85, .15])
        nuisance = np.array([[.05, -.5], [.7, .2], [-.05, -.15]])
        x = pi @ self.a.T + (pi[:, 1] * s)[:, None] * self.b + nuisance @ self.u.T
        pred, covered = ratio(x @ fit.c, x @ fit.d)
        np.testing.assert_allclose(pred, s, atol=1e-12)
        self.assertTrue(covered.all())
        w = np.array([1., 4., 2.])
        pred, _ = ratio(w @ (x @ fit.c), w @ (x @ fit.d))
        self.assertAlmostEqual(float(pred), np.average(s, weights=w * pi[:, 1]), places=12)
        pred, covered = ratio([1, 1, 1], [.04, .2, .3], floor=.05, supported=[True, True, False])
        np.testing.assert_array_equal(covered, [False, True, False])
        self.assertTrue(np.isnan(pred[[0, 2]]).all())

    def test_design_validation_zero_gene_overlap(self):
        genes = ["CDK1", "AURKA", "AURKB", "UBE2C", "MKI67", "TPX2", "RPA2", "PLK1"]
        design, validation = split_program(genes, ["RPA2"])
        self.assertFalse(set(design) & set(validation))
        self.assertEqual(set(design) | set(validation), set(genes))
        self.assertIn("RPA2", design)
        self.assertEqual((design, validation), split_program(reversed(genes), ["RPA2"]))
        with self.assertRaises(ValueError):
            disjoint(["CDK1"], ["CDK1"])

    def test_kernel_patient_balance_and_ratio_of_sums(self):
        x = np.zeros((4, 2), dtype=np.float32)
        ref = np.array([[1., 2.], [1., 2.], [1., 2.], [1., 3.]])
        prediction = kernel_predict(x, x[:1], ref, ["a", "a", "a", "b"], [.2])[.2]
        np.testing.assert_allclose(prediction, [[1., 1., 2.5]])
        estimate, _ = ratio(prediction[:, 1], prediction[:, 2])
        np.testing.assert_allclose(estimate, [.4])


if __name__ == "__main__":
    unittest.main()
