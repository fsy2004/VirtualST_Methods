"""Constructed exact-array/no-optimizer tests; no real measurement or efficacy."""
import itertools
import json
import math
import unittest

import numpy as np

from src.m1_visium_measurement import SCALE, summarize_marker_fraction


class VisiumMeasurementTests(unittest.TestCase):
    def test_binomial_enumeration_unbiased_noise_and_corrected_targets(self):
        # All 12 outcomes of two independent, small binomials. This tests the
        # estimator against known expectations, rather than repeating its code.
        L = np.array([2, 3])
        p = np.array([0.25, 0.6])
        A = np.array([[0.5, -0.5], [0.2, 0.8]])
        m = np.array([0.25, 0.75])
        P = np.tile(m, (2, 1))
        expected_noise = np.zeros(2)
        expected_zero = expected_heterogeneity = 0.0
        expected_projection_bias = np.zeros(2)
        probability_sum = 0.0
        for c in itertools.product(range(L[0] + 1), range(L[1] + 1)):
            probability = math.prod(math.comb(int(l), k) * q**k * (1-q)**(int(l)-k)
                                    for k, l, q in zip(c, L, p))
            out = summarize_marker_fraction(c, L, A, m, P)
            probability_sum += probability
            expected_noise += probability * np.array(out['native_variance'])
            expected_zero += probability * out['corrected_zero_energy']
            expected_heterogeneity += probability * out['corrected_native_heterogeneity']
            expected_projection_bias += probability * np.array(out['projection']['corrected_squared_bias'])
        truth = SCALE * p
        self.assertAlmostEqual(probability_sum, 1.0, places=14)
        np.testing.assert_allclose(expected_noise, SCALE**2 * p * (1-p) / L, rtol=1e-13)
        self.assertAlmostEqual(expected_zero, float(np.mean((A @ truth)**2)), places=6)
        self.assertAlmostEqual(expected_heterogeneity, float(m @ ((truth - m @ truth)**2)), places=6)
        np.testing.assert_allclose(expected_projection_bias, (A @ (P-np.eye(2)) @ truth)**2,
                                   atol=1e-7, rtol=1e-12)

    def test_projection_identity_and_covariance_after_leaf_averaging(self):
        C, L = [1, 2], [2, 5]
        A = np.array([[1., 0.], [1., -1.]])
        identity = summarize_marker_fraction(C, L, A, [1, 1], np.eye(2))
        np.testing.assert_array_equal(identity['projection']['reports'], identity['reports'])
        np.testing.assert_array_equal(identity['projection']['report_variance'], identity['report_variance'])
        np.testing.assert_array_equal(identity['projection']['corrected_squared_bias'], [0, 0])
        P = np.full((2, 2), 0.5)
        averaged = summarize_marker_fraction(C, L, A, [1, 1], P)
        v = np.array(averaged['native_variance'])
        self.assertAlmostEqual(averaged['projection']['reports'][0], SCALE * (0.5 + 0.4) / 2)
        self.assertAlmostEqual(averaged['projection']['report_variance'][0], float(v.sum()/4))
        # Both projected sites are the same random average. Their contrast has
        # exactly zero noise; treating projected sites as independent is wrong.
        self.assertEqual(averaged['projection']['report_variance'][1], 0.0)
        self.assertEqual(averaged['projection']['reports'][1], 0.0)
        self.assertGreater(float((A[1]**2) @ (P @ v)), 0.0)

    def test_invalid_observations_keep_all_support_unavailable(self):
        A = [[0, 1], [0, -1]]  # Invalid first site is not used by either report.
        cases = [([0, 1], [0, 3]), ([0, 1], [1, 3]), ([0.5, 1], [2, 3]),
                 ([-1, 1], [2, 3]), ([3, 1], [2, 3]), ([np.nan, 1], [2, 3]),
                 ([0, 1], [np.inf, 3]), ([0, 1], [2**53+1, 3]),
                 ([0, 1], [2**54, 3])]
        for C, L in cases:
            with self.subTest(C=C, L=L):
                out = summarize_marker_fraction(C, L, A, [0, 1])
                self.assertFalse(out['available'])
                self.assertEqual(out['available_count'], 0)
                self.assertEqual(out['retained_site_count'], 2)
                self.assertEqual(out['invalid_site_indices'], [0])
                self.assertIsNone(out['reports'])
                self.assertFalse(out['technical_entry_eligible'])
                json.dumps(out, allow_nan=False)

    def test_zero_counts_and_unclipped_heterogeneity_correction(self):
        zero = summarize_marker_fraction([0, 0], [2, 9], [[1, -1], [.5, .5]], [1, 3])
        self.assertTrue(zero['available'])
        self.assertEqual(zero['available_count'], 2)
        self.assertEqual(zero['normalized_mass'], [.25, .75])
        self.assertEqual(zero['field'], [0., 0.])
        self.assertEqual(zero['native_variance'], [0., 0.])
        self.assertEqual(zero['corrected_zero_energy'], 0.0)
        self.assertEqual(zero['above_2sd'], [False, False])
        self.assertFalse(zero['technical_entry_eligible'])
        noisy_constant = summarize_marker_fraction([1, 1], [2, 2], [[1, 0], [0, 1]], [1, 1])
        self.assertEqual(noisy_constant['spatial_mean'], 2500.0)
        self.assertEqual(noisy_constant['spatial_mean_variance'], 3125000.0)
        self.assertEqual(noisy_constant['native_heterogeneity'], 0.0)
        self.assertEqual(noisy_constant['corrected_native_heterogeneity'], -3125000.0)
        json.dumps(noisy_constant, allow_nan=False)

    def test_technical_entry_requires_both_strict_margins(self):
        C, L = [0, 8, 0, 8], [10]*4
        A = [[-.5, .5, -.5, .5], [-.75, -.25, .25, .75]]
        both = summarize_marker_fraction(C, L, A, [1]*4)
        self.assertEqual(both['above_2sd'], [True, True])
        self.assertGreater(both['corrected_zero_energy'], 0)
        self.assertTrue(both['technical_entry_eligible'])
        one = summarize_marker_fraction(C, L, [A[0], [0]*4], [1]*4)
        self.assertEqual(one['above_2sd'], [True, False])
        self.assertFalse(one['technical_entry_eligible'])
        boundary = summarize_marker_fraction([2, 2], [3, 3], [[1, 0], [0, 1]], [1, 1])
        self.assertEqual(boundary['reports'], boundary['margin_2sd'])
        self.assertEqual(boundary['above_2sd'], [False, False])

    def test_structural_errors_are_not_silent_measurement_exclusions(self):
        base = ([0, 1], [2, 3], [[1, -1], [.5, .5]], [1, 1])
        invalid = [([0], base[1], base[2], base[3]),
                   (base[0], base[1], [[1, -1]], base[3]),
                   (base[0], base[1], base[2], [-1, 2]),
                   (base[0], base[1], base[2], [0, 0])]
        for args in invalid:
            with self.assertRaises(ValueError):
                summarize_marker_fraction(*args)
        with self.assertRaises(ValueError):
            summarize_marker_fraction(*base, projection=np.ones((1, 2)))
        with self.assertRaises(ValueError):
            summarize_marker_fraction(*base, projection=[[np.nan, 0], [0, 1]])


if __name__ == '__main__':
    unittest.main()
