"""Constructed derivative, exact patient weighting and accepted-state contracts."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases
from virtualst.native_query_v001.encoder import NativeImageEncoder
from virtualst.native_query_v001.model import NativeQueryModel, QueryConfig
from virtualst.native_query_v001.preprocessing import fit_preprocessing, align_case
from virtualst.native_query_v001.training import FitConfig, fit_model, _optimizer_transaction
from virtualst.native_query_v001.contracts import NativeTrainingCase
from virtualst.native_query_v001.persistence import save_h_only, load_h_only


def assert_nested(test, a, b):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for key in a:
            assert_nested(test, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_nested(test, x, y)
    else:
        test.assertEqual(a, b)


class EncoderTrainingChecks(unittest.TestCase):
    def test_true_late_gradient_cache_and_frozen_prefix(self):
        encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE)
        batch = make_batch()
        frozen = encoder._frozen_fingerprint
        before = {k: t.detach().clone() for k, t in encoder._frozen_state().items()}
        cache = encoder.prefix_cache(batch)
        self.assertEqual(cache.metadata["boundary"], "complete197_tokens_before_backbone_block11")
        cached = encoder(batch, cache=cache).local
        uncached = encoder(batch).local
        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
        cached[:, :, 0].square().sum().backward()
        for prefix in ("blocks.11.", "norm."):
            self.assertGreater(sum(float(p.grad.abs().sum()) for name, p in encoder.selected_named_parameters()
                                   if name.startswith(prefix) and p.grad is not None), 0)
        self.assertTrue(all(p.grad is None for name, p in encoder.backbone.named_parameters()
                            if not encoder._selected(name)))
        assert_nested(self, before, encoder._frozen_state())
        self.assertEqual(encoder._frozen_fingerprint, frozen)
        self.assertEqual(encoder.costs["prefix_batch_calls"], 2)
        batch.local_views.add_(.01)
        with self.assertRaisesRegex(ValueError, "binding"):
            encoder(batch, cache=cache)

    def test_one_three_phase_fit_matches_full_patient_gradient(self):
        cases = make_cases() + (NativeTrainingCase(make_batch("c3", "p1", n=1),
            ("g0", "g1", "g2", "g3"), torch.tensor([[0., 8., 1., 2.]], dtype=torch.float64),
            torch.ones(1, 4, dtype=torch.bool)),)
        config = QueryConfig(width=8, heads=2, seed=37)
        pp = fit_preprocessing(cases, panel_size=4)
        reference = NativeQueryModel(NativeImageEncoder(backbone_factory(BASE_REFERENCE),
            base_reference=BASE_REFERENCE), pp, config=config)
        reference.set_image_adaptation(False)
        # Independent warmup arithmetic; do not use loss_terms or trainer weights.
        total = torch.zeros((), dtype=torch.float64)
        denominators = {patient: sum(int(align_case(c, pp)[1].sum()) for c in cases
                                    if c.patient_id == patient) for patient in ("p1", "p2")}
        for case in cases:
            y, observed = align_case(case, pp)
            full, local = reference(case.image), reference(case.image, local_only=True)
            errors = ((full.mean[observed]-y[observed]).square().sum()
                      + (full.initial_mean[observed]-y[observed]).square().sum()
                      + .25*(local.mean[observed]-y[observed]).square().sum())
            total = total + errors/(2*denominators[case.patient_id])/pp.global_scale_squared
        total.backward()
        expected = [None if p.grad is None else p.grad.clone() for p in reference.new_parameters()]
        selected_initial = reference.encoder.selected_state_dict()
        original_step = torch.optim.AdamW.step
        captured = []

        def inspected_step(optimizer, *args, **kwargs):
            if not captured:
                captured.append([None if p.grad is None else p.grad.detach().clone()
                                 for p in optimizer.param_groups[1]["params"]])
            return original_step(optimizer, *args, **kwargs)

        rng = torch.random.get_rng_state().clone()
        with patch.object(torch.optim.AdamW, "step", inspected_step):
            fitted = fit_model(cases, backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
                query_config=config, panel_size=4, config=FitConfig(seconds=30,
                    warmup_steps=1, structured_steps=1, raw_steps=1,
                    gradient_clip=1e6, weight_decay=0.))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(fitted.report["status"], "MAX_STEPS")
        self.assertEqual(fitted.report["costs"]["committed_steps"], 3)
        self.assertEqual(fitted.report["costs"]["case_backwards"], 9)
        self.assertEqual(fitted.report["encoder_costs"]["prefix_batch_calls"], 3)
        self.assertEqual(fitted.report["prefix_cache_bytes"], 5*2*197*8*4)
        self.assertTrue(all(x["committed"] == 1 for x in fitted.report["phases"].values()))
        for actual, target in zip(captured[0], expected):
            if target is None:
                self.assertIsNone(actual)
            else:
                torch.testing.assert_close(actual, target, rtol=2e-12, atol=2e-13)
        self.assertTrue(any(not torch.equal(value, fitted.model.encoder.selected_state_dict()[key])
                            for key, value in selected_initial.items()))
        self.assertEqual(reference.encoder._frozen_fingerprint, fitted.model.encoder._frozen_fingerprint)
        prediction = fitted.model.predict_mean(make_batch("new", "unseen", offset=.31))
        self.assertEqual(tuple(prediction.shape), (2, 4))
        self.assertTrue(bool(torch.isfinite(prediction).all()))
        self.assertEqual(fitted.report["steps"][-1]["initial_weight"], 0)
        self.assertEqual(fitted.report["steps"][-1]["group_weight"], 0)
        # Exercise the actual fitted object's deployment boundary, in addition
        # to the separate fresh-process/corruption persistence contracts.
        with tempfile.TemporaryDirectory(prefix="native_query_fit_") as temporary:
            destination = Path(temporary)/"predictor"
            save_h_only(fitted.model, destination)
            restored, _ = load_h_only(destination, backbone_factory=backbone_factory)
            torch.testing.assert_close(restored.predict_mean(make_batch("new", "unseen", offset=.31)),
                                       prediction, rtol=0, atol=0)

    def test_atomic_proposal_restores_optimizer_and_parameters(self):
        parameter = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
        optimizer = torch.optim.AdamW([parameter], lr=.1, weight_decay=0)
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        before = parameter.detach().clone()
        state = deepcopy(optimizer.state_dict())
        real_step = optimizer.step

        def invalid_step():
            real_step()
            with torch.no_grad():
                parameter.fill_(math.nan)

        with patch.object(optimizer, "step", invalid_step):
            result = _optimizer_transaction([parameter], optimizer, time.monotonic()+10)
        self.assertEqual(result["status"], "NONFINITE_REJECTED")
        self.assertTrue(result["executed"] and result["returned"])
        self.assertTrue(torch.equal(before, parameter))
        assert_nested(self, state, optimizer.state_dict())
        # The optimizer really returns before a simulated deadline crossing;
        # both its moving moments and selected parameters must still roll back.
        with patch("virtualst.native_query_v001.training.time.monotonic", side_effect=[0., 0., 2.]):
            expired = _optimizer_transaction([parameter], optimizer, 1.)
        self.assertEqual(expired["status"], "TIME_LIMIT_REJECTED")
        self.assertTrue(expired["returned"])
        self.assertTrue(torch.equal(before, parameter))
        assert_nested(self, state, optimizer.state_dict())

    def test_no_completed_predictor_is_explicit(self):
        factory = unittest.mock.Mock(side_effect=AssertionError("factory must remain unopened"))
        with patch("virtualst.native_query_v001.training.time.monotonic", side_effect=[0., 2., 3.]):
            result = fit_model(make_cases(), backbone_factory=factory, base_reference=BASE_REFERENCE,
                query_config=QueryConfig(width=8, heads=2), panel_size=4,
                config=FitConfig(seconds=1, warmup_steps=1, structured_steps=1, raw_steps=1))
        self.assertIsNone(result.model)
        self.assertFalse(result.report["complete_predictor"])
        self.assertEqual(result.report["status"], "NO_COMPLETE_PREDICTOR")
        self.assertEqual(result.report["costs"]["optimizer_executed"], 0)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
