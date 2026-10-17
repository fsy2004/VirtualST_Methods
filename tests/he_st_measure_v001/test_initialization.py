"""Closed-form initializer checks only: no neural optimization or fit."""
from dataclasses import FrozenInstanceError
import json
import unittest

import numpy as np
import torch

from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.initialization import (
    initialize_from_training, initialize_profiles_from_training, validate_fit_sources,
)
from virtualst.he_st_measure_v001.model import MeasureModel
from virtualst.he_st_measure_v001.operator import SupportOperator


def make_record(source="fit-A", *, missing=True):
    A = SupportOperator.from_dense(np.array([[1.0, 0.5, 0.0], [0.0, 0.25, 1.5], [0.2, 0.0, 0.4]]))
    pixels = np.linspace(0.05, 0.95, 36, dtype=np.float64).reshape(3, 3, 2, 2)
    image = ImageInputs(pixels, A, ("g0", "g1", "g2"), source, "section-A", "H-A")
    y = np.array([[3.0, 0.0, 1.0], [0.0, 4.0, 2.0], [1.0, 1.0, 6.0]])
    observed = np.ones(y.shape, dtype=bool)
    if missing:
        observed[0, 2] = False
        y[0, 2] = np.nan
    return TrainingRecord(image, y, observed, np.array([0.2, 0.3, 0.5]),
                          evidence_kind="constructed_expected", truth_input_id="expected-law-A")


class InitializationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_deterministic_diversity_and_prior_only_missing_fill(self):
        record = make_record()
        B, receipt = initialize_profiles_from_training(record, 2, allowed_fit_sources=("fit-A",))
        B2, receipt2 = initialize_profiles_from_training(record, 2, allowed_fit_sources=("fit-A",))
        np.testing.assert_array_equal(B, B2)
        self.assertEqual(receipt.selected_rows, receipt2.selected_rows)
        self.assertEqual(receipt.selected_rows[0], 0)
        expected = np.array([3.001, 0.001, 0.001])
        expected /= expected.sum()
        np.testing.assert_allclose(B[0], expected, rtol=0, atol=0)
        self.assertNotEqual(receipt.selected_rows[0], receipt.selected_rows[1])
        self.assertTrue(np.isnan(record.targets[0, 2]))
        self.assertFalse(record.observed[0, 2])

    def test_receipt_and_profile_array_are_immutable(self):
        B, receipt = initialize_profiles_from_training(make_record(), 2, allowed_fit_sources=("fit-A",))
        with self.assertRaises(FrozenInstanceError):
            receipt.beta = 2.0
        with self.assertRaises(ValueError):
            B.setflags(write=True)
        json.dumps(receipt.to_dict(), allow_nan=False)
        self.assertEqual(receipt.initializer_calls, 1)
        self.assertEqual(receipt.neural_initializations, 0)

    def test_initializer_preserves_seeded_gates_and_A_units(self):
        record = make_record()
        model = MeasureModel()
        before_gates = {name: p.detach().clone() for name, p in model.named_parameters()
                        if name.startswith("gate_head")}
        receipt = initialize_from_training(record, model, allowed_fit_sources=("fit-A",))
        for name, p in model.named_parameters():
            if name in before_gates:
                torch.testing.assert_close(p, before_gates[name], rtol=0, atol=0)
        with torch.no_grad():
            pixels = torch.tensor(record.image.pixels.copy())
            native_total = record.image.operator.forward(model.components(pixels)["a"])
        expected_total = (np.where(record.observed, record.targets, 0.0) + 0.001).sum(axis=1)
        self.assertAlmostEqual(float(np.dot(record.weights, native_total.numpy())),
                               float(np.dot(record.weights, expected_total)), places=12)
        self.assertEqual(receipt.initializer_calls, 1)
        self.assertEqual(receipt.neural_forward_calls, 1)
        self.assertEqual(receipt.neural_initializations, 1)
        self.assertIs(model._initialization_receipt, receipt)

    def test_repeat_model_initialization_from_same_seed_matches(self):
        record = make_record()
        first, second = MeasureModel(), MeasureModel()
        initialize_from_training(record, first, allowed_fit_sources=("fit-A",))
        initialize_from_training(record, second, allowed_fit_sources=("fit-A",))
        for name in first.state_dict():
            torch.testing.assert_close(first.state_dict()[name], second.state_dict()[name], rtol=0, atol=0)

    def test_held_and_outside_sources_rejected(self):
        record = make_record()
        for allowed, held in ((("fit-A",), ("fit-A",)), (("other",), ()), ((), ())):
            with self.assertRaises(ValueError):
                initialize_profiles_from_training(record, 2, allowed_fit_sources=allowed, held_sources=held)
        allowed, held = validate_fit_sources(record, ("fit-A",), ("held-B",))
        self.assertEqual(allowed, ("fit-A",))
        self.assertEqual(held, ("held-B",))

    def test_zero_observation_and_invalid_prior_rejected(self):
        record = make_record()
        empty = TrainingRecord(record.image, np.full((3, 3), np.nan), np.zeros((3, 3), dtype=bool),
                               record.weights, "constructed_expected", "missing-law")
        with self.assertRaises(ValueError):
            initialize_profiles_from_training(empty, 2, allowed_fit_sources=("fit-A",))
        for beta in (0.0, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                initialize_profiles_from_training(record, 2, allowed_fit_sources=("fit-A",), beta=beta)

    def test_more_profiles_than_eligible_rows_is_explicit_deterministic_cycle(self):
        B, receipt = initialize_profiles_from_training(make_record(), 5, allowed_fit_sources=("fit-A",))
        self.assertEqual(len(receipt.selected_rows), 5)
        self.assertEqual(receipt.selected_rows[0], receipt.selected_rows[3])
        np.testing.assert_array_equal(B[0], B[3])


if __name__ == "__main__":
    unittest.main()
