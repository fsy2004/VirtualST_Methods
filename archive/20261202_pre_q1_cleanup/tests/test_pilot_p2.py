"""Exact probability, geometry, and numerical checks for the Paradigm II pilot."""

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

from virtualst.pilots.p2_joint_shift_counts import (
    PITCH_UM, SHIFTS, Footprints, PairCounts, adjacent_pairs, covariance_terms,
    disk_kernels, pln_log_prob, zero_probabilities,
)


class JointCountsTests(unittest.TestCase):
    def setUp(self):
        self.kappa = 9.0
        self.pi = np.array([0.4, 0.6])
        self.intensities = np.array([[0.15, 3.4], [3.4, 0.15]])

    def enumerate_pairs(self, limit=64):
        y = np.indices((limit, limit)).reshape(2, -1).T[:, :, None].astype(float)
        rates = np.broadcast_to(self.intensities[None, :, None, :], (len(y), 2, 1, len(self.pi)))
        counts = PairCounts(y, rates)
        return np.exp(counts.shared(self.kappa, self.pi)).reshape(limit, limit), np.exp(
            counts.independent_shift(self.kappa, self.pi)).reshape(limit, limit)

    def test_exact_normalization(self):
        p, independent = self.enumerate_pairs()
        self.assertAlmostEqual(p.sum(), 1, places=13)
        self.assertAlmostEqual(independent.sum(), 1, places=13)

    def test_exact_covariance_identity_against_enumeration(self):
        p, independent = self.enumerate_pairs()
        a, c = np.indices(p.shape)
        mu, brightness, shift = covariance_terms(self.intensities[None], self.kappa, self.pi)
        np.testing.assert_allclose([(p*a).sum(), (p*c).sum()], mu[0], rtol=1e-12)
        brute = (p*a*c).sum() - mu.prod()
        self.assertAlmostEqual(brute, (brightness + shift).item(), places=12)
        self.assertAlmostEqual((independent*a*c).sum() - mu.prod(), mu.prod()/self.kappa, places=12)
        np.testing.assert_allclose(p.sum(axis=0), independent.sum(axis=0), atol=1e-13)
        np.testing.assert_allclose(p.sum(axis=1), independent.sum(axis=1), atol=1e-13)

    def test_exact_zero_probabilities(self):
        p, independent = self.enumerate_pairs()
        zeros = zero_probabilities(self.intensities[None], self.kappa, self.pi, (0.5, 0.0))
        formula = self.pi @ (1 + self.intensities.sum(axis=0) / self.kappa)**(-self.kappa)
        self.assertAlmostEqual(zeros[0, -1, 2], formula, places=14)
        np.testing.assert_allclose(zeros[0, -1], [p[0, :].sum(), p[:, 0].sum(), p[0, 0]], atol=1e-13)
        np.testing.assert_allclose(zeros[0, 2], [independent[0, :].sum(), independent[:, 0].sum(),
                                               independent[0, 0]], atol=1e-13)

    def test_negative_covariance_on_opposite_gradient_edge(self):
        gradient = np.array([[6., 0.], [-6., 0.]])
        m = 2 + gradient @ SHIFTS.T
        pi = np.r_[0.2, np.full(8, 0.1)]
        _, brightness, shift = covariance_terms(m[None], self.kappa, pi)
        self.assertLess(gradient[0] @ gradient[1], 0)
        self.assertGreater(brightness.item(), 0)
        self.assertLess(shift.item(), 0)
        self.assertLess((brightness + shift).item(), 0)

    def test_lognormal_matches_independent_quadrature_at_zero_correlation(self):
        sigma = .6
        y, m = np.array([[2., 4.]]), np.array([[1.4, 3.1]])
        integrals = []
        for n, base in zip(y[0], m[0]):
            def density(z):
                log_rate = np.log(base) + sigma*z - 0.5*sigma**2
                return np.exp(n*log_rate - np.exp(log_rate) - 0.5*z*z) / np.sqrt(2*np.pi)

            integrals.append(quad(density, -10, 10, epsabs=1e-12)[0])
        expected = np.log(integrals).sum() - gammaln(y + 1).sum()
        got = pln_log_prob(y, m, sigma, 0.0, order=25).item() - gammaln(y + 1).sum()
        self.assertAlmostEqual(got, expected, places=10)


class GeometryTests(unittest.TestCase):
    def test_exact_disk_gradient_matches_centered_numeric_derivative(self):
        points = np.array([[0., 0.], [.83, -.38], [1.17, 2.21]])
        _, analytic = disk_kernels(points, np.zeros((1, 2)))
        for axis in range(2):
            eps = np.eye(2)[axis] * 1e-5
            masses, _ = disk_kernels(points, np.stack((eps, -eps)))
            numerical = (masses[:, 0] - masses[:, 1]) / (2e-5)
            np.testing.assert_allclose(analytic[:, axis], numerical, atol=1e-10)

    def test_field_preserves_constant_and_integrates_shifted_footprint(self):
        grid = np.indices((3, 3)).reshape(2, -1).T
        footprints = Footprints(grid)
        m, gradient = footprints.integrate(np.full((len(grid), 2), 3.), np.array([2., 7.]))
        self.assertEqual(m.shape, (len(grid), 2, len(SHIFTS)))
        self.assertEqual(gradient.shape, (len(grid), 2, 2))
        np.testing.assert_allclose(m, np.broadcast_to(np.array([2., 7.])[None, :, None], m.shape))
        np.testing.assert_array_equal(gradient, 0)

        nodes = (1 + grid[:, :1]).astype(float)
        m, gradient = footprints.integrate(nodes, np.array([4.]))
        filled = nodes[footprints.fill][:, :, 0] - nodes.mean()
        mesh = np.indices(filled.shape).reshape(2, -1).T
        centers = np.column_stack(footprints.grid)
        kernel, grad = disk_kernels(centers[:, None] - mesh[None, :], SHIFTS)
        reference = nodes.mean() + np.einsum("n,ink->ik", filled.ravel(), kernel)
        scale = 4 / reference[:, 0].mean()
        np.testing.assert_allclose(m[:, 0], reference * scale, atol=1e-13)
        np.testing.assert_allclose(gradient[:, 0], np.einsum("n,ind->id", filled.ravel(), grad)*scale/PITCH_UM,
                                   atol=1e-13)

    def test_spatial_matching_uses_only_disjoint_one_hop_pairs(self):
        grid = np.indices((3, 3)).reshape(2, -1).T
        order = np.random.default_rng(42).permutation(len(grid))
        a, b = adjacent_pairs(grid), order[adjacent_pairs(grid[order])]
        self.assertEqual(len(a), 4)
        self.assertEqual(len(np.unique(a)), 2*len(a))
        self.assertTrue(np.all(np.abs(grid[a[:, 0]] - grid[a[:, 1]]).sum(axis=1) == 1))
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
