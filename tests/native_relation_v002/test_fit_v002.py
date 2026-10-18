"""All-mode full gradients, direct weighting and final v002 fitting boundary."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from v002_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases
# Frozen independent dense-reference algebra, not execution of its test suite.
from test_training import cases_three_patients, dense_objective
from virtualst.native_relation_v002.contracts import NativeImageEncoder
from virtualst.native_relation_v002.model import NativeRelationModel, RelationConfig
from virtualst.native_relation_v002.preprocessing import fit_preprocessing
from virtualst.native_relation_v002.training import FitConfig, fit_model, accumulate_gradients
from virtualst.native_relation_v002.persistence import save_h_only, load_h_only


def model_for(pp, mode="query"):
    return NativeRelationModel(NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE), pp,
        config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4, seed=31, mode=mode))


class FitV002Tests(unittest.TestCase):
    def test_all_modes_streamed_gradient_matches_independent_full_graph(self):
        cases = cases_three_patients()
        pp = fit_preprocessing(cases, panel_size=4)
        for mode in ("query", "readout", "direct"):
            with self.subTest(mode=mode):
                dense, streamed = model_for(pp, mode), model_for(pp, mode)
                expected, zetas = dense_objective(dense, cases, pp, beta=.37)
                expected.backward()
                if mode != "direct":
                    self.assertGreater(sum(float(v.grad.abs().sum()) for v in zetas.values()), 0.)
                caches = {case.case_id: streamed.encoder.prefix_cache(case.image) for case in cases}
                costs = {}
                info = accumulate_gradients(streamed, cases, pp, caches, beta=.37,
                    deadline=time.monotonic()+40, costs=costs)
                self.assertAlmostEqual(info["objective"], float(expected.detach()), places=12)
                self.assertEqual(costs["query_case_backwards"], len(cases))
                self.assertEqual(costs.get("reference_vjp_case_backwards", 0), 0 if mode == "direct" else len(cases))
                parameters = dict(dense.named_parameters())
                for name, parameter in streamed.named_parameters():
                    target = parameters[name].grad
                    if target is None:
                        self.assertIsNone(parameter.grad, name)
                    else:
                        self.assertIsNotNone(parameter.grad, name)
                        tolerance = dict(rtol=2e-4, atol=2e-9) if target.dtype == torch.float32 else dict(rtol=1e-7, atol=2e-10)
                        torch.testing.assert_close(parameter.grad, target, msg=f"{mode}/{name}", **tolerance)
                if mode == "direct":
                    self.assertGreater(float(streamed.probe_output.weight.grad.abs().sum()), 0.)

    def test_one_finite_query_fit_compiles_and_exports_exact_new_state(self):
        cases = cases_three_patients()
        rng = torch.random.get_rng_state().clone()
        result = fit_model(cases, backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
            relation_config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4, seed=17),
            panel_size=4, config=FitConfig(seconds=60, warmup_steps=1, joint_steps=1, terminal_steps=1,
                                           weight_decay=0))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(result.report["status"], "MAX_STEPS", result.report)
        self.assertEqual(result.report["costs"]["committed_steps"], 3)
        self.assertEqual(result.report["costs"]["reference_vjp_case_backwards"], 2*len(cases))
        self.assertEqual(result.report["learning_recipe"], "fanin_probe_controls_v002")
        self.assertTrue(result.report["complete_predictor"])
        model = result.model
        self.assertEqual(model.compiled_state.model_identity, model.prediction_identity())
        batch = make_batch("new_H", "new_patient", offset=.27)
        expected = model.predict_mean(batch)
        with tempfile.TemporaryDirectory(prefix="pmri_v002_fit_") as temporary:
            destination = Path(temporary)/"predictor"
            metadata = save_h_only(model, destination)
            loaded, restored_meta = load_h_only(destination, backbone_factory=backbone_factory)
            self.assertEqual(restored_meta, metadata)
            torch.testing.assert_close(loaded.predict_mean(batch), expected, rtol=0, atol=0)

    def test_finalizer_failure_does_not_return_a_completed_predictor(self):
        with patch("virtualst.native_relation_v002.training._schedule", return_value=iter(())), \
             patch("virtualst.native_relation_v002.training.compile_codes", side_effect=TimeoutError):
            result = fit_model(make_cases(), backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
                relation_config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4), panel_size=4,
                config=FitConfig(seconds=30, warmup_steps=1, joint_steps=1, terminal_steps=1))
        self.assertIsNone(result.model)
        self.assertIsNotNone(result.checkpoint)
        self.assertEqual(result.report["status"], "NO_COMPLETE_PREDICTOR")
        self.assertEqual(result.report["costs"]["committed_steps"], 0)


if __name__ == "__main__":
    unittest.main()
