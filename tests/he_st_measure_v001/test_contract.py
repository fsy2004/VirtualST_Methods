import json
import unittest
import numpy as np
from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.operator import SupportOperator


class ContractChecks(unittest.TestCase):
    def setUp(self):
        self.op = SupportOperator.from_dense(np.array([[1., .2], [0., .7]]))
        self.pixels = np.full((2, 3, 2, 2), .4, dtype=np.float64)
        self.image = ImageInputs(self.pixels, self.op, ("g0", "g1"), "synthetic_source", "section0", "pixels0")
        self.y = np.array([[0., 2.], [3., np.nan]])
        self.mask = np.isfinite(self.y)
        self.weights = np.array([.3, .7])

    def record(self, **kw):
        values = dict(image=self.image, targets=self.y, observed=self.mask, weights=self.weights,
                      evidence_kind="constructed_integer", truth_input_id="integer_truth0")
        values.update(kw)
        return TrainingRecord(**values)

    def test_separate_modalities_and_native_zero(self):
        r = self.record()
        self.assertNotEqual(r.truth_input_id, r.image.input_id)
        self.assertEqual(r.targets[0, 0], 0.)
        self.assertTrue(r.observed[0, 0])
        self.assertEqual(r.metadata["observed_zeros"], 1)
        self.assertNotIn("targets", self.image.metadata)
        json.dumps(r.metadata, allow_nan=False)
        self.assertIs(r.validate_binding(self.image), r)

    def test_arrays_are_immutable_copies(self):
        r = self.record()
        self.pixels[:] = .9
        self.y[0, 0] = 4.
        self.weights[0] = .9
        self.assertEqual(self.image.pixels[0, 0, 0, 0], .4)
        self.assertEqual(r.targets[0, 0], 0.)
        self.assertEqual(r.weights[0], .3)
        for array in (self.image.pixels, r.targets, r.observed, r.weights):
            with self.assertRaises(ValueError):
                array.flags.writeable = True

    def test_identity_binds_pixels_geometry_panel_source_and_truth(self):
        r = self.record()
        other = ImageInputs(self.image.pixels, self.op, ("g1", "g0"), "synthetic_source", "section0", "pixels0")
        self.assertNotEqual(other.identity, self.image.identity)
        with self.assertRaisesRegex(ValueError, "bound to different"):
            r.validate_binding(other)
        self.assertNotEqual(r.identity, self.record(truth_input_id="truth1").identity)
        self.assertEqual(r.identity, self.record().identity)

    def test_expected_fractions_do_not_enter_integer_records(self):
        y = np.array([[.5, 2.], [3., np.nan]])
        r = self.record(targets=y, evidence_kind="constructed_expected")
        self.assertEqual(r.targets[0, 0], .5)
        with self.assertRaisesRegex(ValueError, "fractional"):
            self.record(targets=y)

    def test_mask_is_exact_missingness(self):
        for y in (np.array([[0., 2.], [3., 0.]]), np.array([[np.nan, 2.], [3., np.nan]]), np.array([[-1., 2.], [3., np.nan]])):
            with self.assertRaises(ValueError):
                self.record(targets=y)
        with self.assertRaises(ValueError):
            self.record(observed=self.mask.astype(np.float64))

    def test_no_actual_evidence_and_required_truth_source(self):
        with self.assertRaises(ValueError):
            self.record(evidence_kind="actual_counts")
        with self.assertRaises(ValueError):
            self.record(truth_input_id="")

    def test_rgb_shape_range_and_panel_contract(self):
        for p in (np.ones((2, 3, 2, 2), dtype=np.float32), np.ones((2, 1, 2, 2)), np.full((2, 3, 2, 2), 1.1), np.ones((1, 3, 2, 2))):
            with self.assertRaises(ValueError):
                ImageInputs(p, self.op, ("g0", "g1"), "s", "t", "H")
        with self.assertRaises(ValueError):
            ImageInputs(self.pixels, self.op, ("g0", "g0"), "s", "t", "H")

    def test_weights_not_normalized_and_allmissing_allowed(self):
        r = self.record(targets=np.full((2, 2), np.nan), observed=np.zeros((2, 2), dtype=bool), weights=np.array([2., 3.]))
        np.testing.assert_array_equal(r.weights, [2., 3.])
        self.assertEqual(r.metadata["observed_entries"], 0)
        with self.assertRaises(ValueError):
            self.record(weights=np.array([-.1, 1.]))


if __name__ == "__main__":
    unittest.main()
