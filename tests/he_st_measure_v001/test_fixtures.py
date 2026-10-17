"""Pre-learning input/representation limits; no fitted estimator is executed."""
from pathlib import Path
import unittest
import numpy as np
from virtualst.he_st_measure_v001.fixtures import load_inputs, analytic_pixel_oracle

INPUTS = Path(__file__).resolve().parents[2] / 'work/method_construction_20261016/he_st_measure_v001/inputs_v001'


class FrozenFixtureChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays, cls.metadata = load_inputs(INPUTS)

    def test_integer_and_expected_targets_have_distinct_declared_evidence(self):
        a = self.arrays
        y = a['c1_targets'][a['c1_observed']]
        self.assertTrue(np.array_equal(y, np.floor(y)))
        self.assertTrue(np.any(y == 0))
        np.testing.assert_array_equal(np.isnan(a['c1_targets']), ~a['c1_observed'])
        self.assertEqual(self.metadata['cases']['c1']['evidence_kind'], 'constructed_integer')
        self.assertEqual(self.metadata['cases']['c3']['evidence_kind'], 'constructed_expected')
        self.assertEqual(self.metadata['generated_random_draws'], 0)

    def test_unequal_supports_and_oracle_forward(self):
        a = self.arrays
        self.assertEqual(np.count_nonzero(a['c1_A']), 6)
        self.assertGreater(np.ptp(a['c1_A'].sum(1)), 0)
        np.testing.assert_allclose(a['c2_A'] @ a['c2_V'] @ a['c2_B_true'], a['c2_targets'], atol=0, rtol=0)

    def test_pixel_teacher_is_nontrivial_while_all_pooled_inputs_are_identical(self):
        a = self.arrays
        pooled = a['c3_pixels'].mean(axis=(2, 3))
        np.testing.assert_array_equal(pooled, np.broadcast_to(pooled[0], pooled.shape))
        self.assertFalse(np.array_equal(a['c3_pixels'][0], a['c3_pixels'][2]))
        np.testing.assert_array_equal(a['c3_A'].sum(1), np.ones(4))
        predicted = analytic_pixel_oracle(a['c3_pixels'], a['c3_A'], a['c3_B_true'])
        np.testing.assert_array_equal(predicted, a['c3_targets'])
        floor = np.mean((predicted - predicted.mean(axis=0)) ** 2)
        self.assertGreater(floor, 1.)
        self.assertEqual(float(floor), self.metadata['pixel_teacher']['constant_native_mean_MSE_lower_bound'])

    def test_rank_exceeds_the_fixed_profile_family(self):
        values = self.arrays['rank_exceeding_mu']
        self.assertEqual(np.linalg.matrix_rank(values), 3)
        np.testing.assert_allclose(np.linalg.svd(values, compute_uv=False), [5., 2., 2.], atol=1e-14)
        self.assertEqual(self.metadata['rank_exceeding']['n_profiles'], 2)
        self.assertAlmostEqual(self.metadata['rank_exceeding']['native_entry_MSE_lower_bound'], 4 / 9)


if __name__ == '__main__':
    unittest.main()
