"""Autograd identities and zero-update/mocked failure seams; no training runs."""
from dataclasses import replace
import json
from unittest import mock
import unittest

import numpy as np
import torch

from virtualst.he_st_measure_v001.allocation import neural_exposures, stream_allocations
from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.learning import (
    FitOptions, fit_bp, fit_gem, frozen_neural_q, snapshot_neural_state,
)
from virtualst.he_st_measure_v001.model import MeasureModel
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.score import masked_score


def make_record():
    A = SupportOperator.from_dense(np.array([[0.8, 0.0, 0.3], [0.0, 1.4, 0.2]]))
    pixels = np.linspace(0.1, 0.9, 36, dtype=np.float64).reshape(3, 3, 2, 2)
    image = ImageInputs(pixels, A, ("g0", "g1", "g2"), "fit-A", "section-X", "H-X")
    y = np.array([[0.0, 1.25, np.nan], [2.5, 0.0, 0.75]])
    return TrainingRecord(image, y, np.isfinite(y), np.array([0.3, 0.7]),
                          "constructed_expected", "expected-law-X")


class LearningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fixed_defaults_and_hard_budget_bounds(self):
        opts = FitOptions()
        self.assertEqual((opts.gem_max_steps, opts.bp_max_steps, opts.max_line_trials), (64, 128, 8))
        self.assertEqual((opts.kappa, opts.beta, opts.lambda_R), (2.0, 0.001, 0.0001))
        self.assertEqual((opts.bp_learning_rate, opts.bp_weight_decay), (0.02, 0.0))
        for values in (dict(gem_max_steps=65), dict(bp_max_steps=129), dict(max_line_trials=9),
                       dict(bp_weight_decay=0.01), dict(rms_momentum=1.0), dict(gene_chunk=0)):
            with self.assertRaises(ValueError):
                FitOptions(**values)

    def test_old_Q_neural_gradient_equals_negative_observed_gradient(self):
        record, model = make_record(), MeasureModel()
        pixels = torch.tensor(record.image.pixels.copy())
        reference = snapshot_neural_state(model)
        with torch.no_grad():
            V = model.components(pixels)["V"].numpy()
        B = model.get_profiles()
        stats = stream_allocations(record, V, B, kappa=2.0, gene_chunk=1)
        E = neural_exposures(record, B, stats.ehat, gene_chunk=1)
        Q = frozen_neural_q(model, pixels, stats.T, E, reference, 0.0001)
        q_grad = torch.autograd.grad(Q, model.neural_parameters())
        parts = model.components(pixels)
        mu = record.image.operator.forward(parts["V"]) @ parts["B"]
        penalty = 0.0001 * sum(((p - reference[name]) ** 2).sum()
                               for name, p in model.named_parameters() if name in reference)
        loss = masked_score(mu, record, 2.0, 0.001, parts["B"], penalty)
        observed_grad = torch.autograd.grad(loss, model.neural_parameters())
        for qg, og in zip(q_grad, observed_grad):
            torch.testing.assert_close(qg, -og, rtol=2e-11, atol=2e-12)
        self.assertTrue(any(float(g.abs().max()) > 1e-8 for g in q_grad))

    def test_Q_penalty_uses_saved_initial_neural_parameters(self):
        record, model = make_record(), MeasureModel()
        pixels = torch.tensor(record.image.pixels.copy())
        reference = snapshot_neural_state(model)
        # Change only the reference, never a model parameter or optimizer state.
        altered_reference = {name: value - 0.2 for name, value in reference.items()}
        T, E = np.ones((3, 2)), np.ones((3, 2))
        q0 = frozen_neural_q(model, pixels, T, E, reference, 0.1)
        q1 = frozen_neural_q(model, pixels, T, E, altered_reference, 0.1)
        expected = 0.1 * sum(value.numel() * 0.2**2 for value in reference.values())
        self.assertAlmostEqual(float((q0 - q1).detach()), expected, places=12)

    def test_zero_update_GEM_seam_has_no_hidden_initializer_or_optimizer(self):
        record, model = make_record(), MeasureModel()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with mock.patch("virtualst.he_st_measure_v001.learning.stream_allocations") as allocations:
            result = fit_gem(record, model, options=replace(FitOptions(), gem_max_steps=0),
                             allowed_fit_sources=("fit-A",), held_sources=("held-B",))
        allocations.assert_not_called()
        self.assertEqual(result.status, "MAX_STEPS")
        self.assertEqual(result.fit_info["algorithm"], "GEM")
        self.assertTrue(result.deployable)
        self.assertEqual(result.cost["neural_updates"], 0)
        self.assertEqual(result.cost["initializer_calls"], 0)
        self.assertEqual(result.cost["backward_calls"], 0)
        json.dumps(result.fit_info, allow_nan=False)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_zero_update_BP_seam_never_steps_mocked_optimizer(self):
        record, model = make_record(), MeasureModel()
        with mock.patch("virtualst.he_st_measure_v001.learning.torch.optim.AdamW") as optimizer:
            result = fit_bp(record, model, options=replace(FitOptions(), bp_max_steps=0),
                            allowed_fit_sources=("fit-A",))
        optimizer.assert_called_once()
        optimizer.return_value.step.assert_not_called()
        self.assertEqual(result.fit_info["algorithm"], "BP")
        self.assertEqual(result.cost["bp_optimizer_steps"], 0)
        self.assertEqual(result.cost["neural_forward_calls"], 1)
        self.assertTrue(result.resolved)

    def test_mocked_allocation_failure_is_persistent_and_blocks_deployment(self):
        record, model = make_record(), MeasureModel()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with mock.patch("virtualst.he_st_measure_v001.learning.stream_allocations",
                        side_effect=ValueError("constructed mocked allocation failure")) as allocations:
            result = fit_gem(record, model, allowed_fit_sources=("fit-A",))
        allocations.assert_called_once()
        self.assertEqual(result.status, "NUMERICAL_FAILURE")
        self.assertFalse(result.deployable)
        self.assertEqual(result.cost["neural_updates"], 0)
        self.assertEqual(result.cost["block_rollbacks"], 1)
        self.assertEqual(result.history[-1]["failure"]["type"], "ValueError")
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_source_and_reference_mismatches_reject_before_fitting(self):
        record, model = make_record(), MeasureModel()
        with self.assertRaises(ValueError):
            fit_gem(record, model, allowed_fit_sources=("other",))
        with self.assertRaises(ValueError):
            fit_bp(record, model, allowed_fit_sources=("fit-A",), initial_neural_state={})

    def test_Q_shape_mismatch_rejected(self):
        record, model = make_record(), MeasureModel()
        with self.assertRaises(ValueError):
            frozen_neural_q(model, torch.tensor(record.image.pixels.copy()), np.ones((2, 2)),
                            np.ones((2, 2)), snapshot_neural_state(model))


if __name__ == "__main__":
    unittest.main()
