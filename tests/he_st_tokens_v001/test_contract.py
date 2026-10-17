import unittest
import numpy as np
from virtualst.he_st_tokens_v001.contract import TokenHOnlyInputs, NativeScoreRecord
from virtualst.he_st_tokens_v001.geometry import TokenGeometry
from virtualst.he_st_measure_v001.score import masked_score


def image(**changes):
    args = dict(canvas=np.zeros((448,448,3), dtype=np.uint8), geometry=TokenGeometry.standard448(),
                input_id="invented_pixels", section_id="invented_section")
    args.update(changes)
    return TokenHOnlyInputs(**args)


def record(h=None, **changes):
    y = np.array([[3.,0.,1.],[1.,np.nan,2.],[0.,2.,1.],[2.,1.,0.]])
    args = dict(image=image() if h is None else h, targets=y, observed=np.isfinite(y),
                weights=np.array([.1,.2,.3,.4]), truth_input_id="invented_truth")
    args.update(changes)
    return NativeScoreRecord(**args)


class ContractTests(unittest.TestCase):
    def test_h_only_has_no_count_fields_and_immutable_canvas(self):
        source = np.zeros((448,448,3), dtype=np.uint8)
        h = image(canvas=source)
        before = h.identity
        source[:] = 50
        self.assertEqual(h.identity, before)
        self.assertEqual(int(h.canvas.max()), 0)
        self.assertFalse(hasattr(h, "targets"))
        self.assertFalse(hasattr(h, "weights"))
        with self.assertRaises(ValueError):
            h.canvas.flags.writeable = True

    def test_binding_separates_counts_from_h_identity(self):
        h = image()
        r = record(h)
        r2 = record(h, targets=np.where(r.observed, np.nan_to_num(r.targets)+1., np.nan))
        self.assertEqual(r.image.identity, r2.image.identity)
        self.assertNotEqual(r.identity, r2.identity)
        self.assertIs(r.validate_binding(h), r)
        for other in (image(input_id="other"), image(gene_ids=("g2","g1","g3")), image(source_group="other")):
            with self.assertRaises(ValueError):
                r.validate_binding(other)

    def test_arrays_are_numpy_immutable_and_zero_masks_preserved(self):
        r = record()
        for name in ("targets", "observed", "weights"):
            self.assertIsInstance(getattr(r, name), np.ndarray)
            with self.assertRaises(ValueError):
                getattr(r, name).flags.writeable = True
        self.assertEqual(r.metadata()["observed_zeros"], 3)
        self.assertEqual(r.metadata()["observed_entries"], 11)
        np.testing.assert_array_equal(r.weights, [.1,.2,.3,.4])
        self.assertTrue(np.isfinite(masked_score(np.ones((4,3),dtype=np.float64), r)))

    def test_dtype_shape_panel_and_text_validation(self):
        for changes in ({"canvas": np.zeros((448,448,3))}, {"gene_ids": ("g1","g1")},
                        {"section_id": ""}, {"input_id": ""}):
            with self.assertRaises(ValueError):
                image(**changes)
        r = record()
        for changes in ({"targets": r.targets.astype(np.float32)}, {"observed": r.observed.astype(np.uint8)},
                        {"weights": np.ones(3)}, {"truth_input_id": ""}):
            with self.assertRaises(ValueError):
                record(**changes)

    def test_missing_integer_negative_nonfinite_rejected(self):
        r = record()
        for value in (-1., .5, np.inf, np.nan):
            y = r.targets.copy()
            y[0,0] = value
            with self.assertRaises(ValueError):
                record(targets=y)
        with self.assertRaises(ValueError):
            record(observed=np.ones((4,3), dtype=bool))
        with self.assertRaises(ValueError):
            record(weights=np.array([.1,-.2,.3,.4]))

    def test_explicit_expected_evidence_retains_fractional_targets(self):
        r = record()
        y = r.targets.copy()
        y[0,0] = .5
        expected = record(targets=y, evidence_kind="constructed_expected")
        self.assertEqual(expected.targets[0,0], .5)
        with self.assertRaises(ValueError):
            record(evidence_kind="biological")
