"""Regression coverage for the local HELIX B ∘ A lock-in boundaries."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtualst.models import helix_ba_unified as ba
from virtualst.models.helix_b import CaptureIntegral

spec = importlib.util.spec_from_file_location("verify_ba_lockin", ROOT / "scripts/16_verify_ba_lockin.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def positive_reference():
    profiles = runner.unit_rows(np.random.default_rng(12).lognormal(size=(7, 8, 2, 246)))
    return profiles, runner.unit_rows(profiles + 1e-8).mean(0)


class TestLockIn(unittest.TestCase):
    def test_sentinels_excluded_before_selection(self):
        path = ROOT / "data/molecular_reference/geo-gse96583-batch2"
        entries, sentinels, ifn = runner.molecular_gene_map(path)
        self.assertEqual(len(sentinels), 27)
        self.assertEqual(len(ifn), 20)
        genes = list(sentinels) + [g for g, _ in entries if g not in sentinels][:260]
        means = np.r_[np.full(len(sentinels), 1e6), np.arange(260)]
        chosen = ba.sentinel_free_rank(genes, means, set(genes), set(sentinels))
        self.assertEqual(len(chosen), 250)
        self.assertTrue(set(chosen).isdisjoint(sentinels))
        self.assertEqual(chosen[0], genes[-1])
        audited = runner.historical_panel_contract()
        sets = [set(v) & set(dict(entries)) - set(sentinels) for k, v in audited.items() if k.startswith("STNet")]
        self.assertEqual([len(s) for s in sets], [246] * 5)
        self.assertEqual(len(set.intersection(*sets)), 207)

    def test_rank_and_both_projective_endpoint_constraints(self):
        profiles, anchors = positive_reference()
        nuisance, null, report = ba.nuisance_null(profiles, 2, anchors)
        self.assertGreater(report["null_space_dim"], 100)
        self.assertEqual(report["target_endpoint_rank"], 2)
        self.assertTrue(np.isfinite(report["condition_number"]))
        pca = runner.pca_basis(null, profiles, 2)
        snr = ba.snr_basis(null, profiles, 2, profiles[:, 2].reshape(-1, 246).var(0))
        self.assertEqual((pca.shape[1], snr.shape[1]), (32, 12))
        for basis in (pca, snr):
            contrast = ba.endpoint_contrasts(basis, nuisance, anchors[2])
            self.assertLess(np.abs(nuisance @ basis).max(), 1e-12)
            self.assertLess(np.abs(nuisance @ contrast).max(), 1e-12)
            np.testing.assert_allclose(anchors[2] @ contrast, [[0, 1], [1, 1]], rtol=0, atol=1e-12)

    def test_capture_conservation_on_actual_calibrated_field(self):
        rng = np.random.default_rng(42)
        rates = rng.lognormal(size=(8, 196, 12))
        q = rng.random(196)
        q[:40] = 0
        q /= q.sum()
        capture = CaptureIntegral.tiled(len(rates), q)
        groups = np.arange(len(rates)).reshape(2, 4)
        original = capture(rates.reshape(-1, 12), groups)
        for tau in (0., .4, 1.):
            adjusted, native, error = ba.calibrate_rates(rates, q, 4, tau)
            w_lam = capture(adjusted.reshape(-1, 12))
            cw_lam = capture(adjusted.reshape(-1, 12), groups)
            self.assertLess(error, 1e-12)
            np.testing.assert_allclose(native, w_lam, rtol=0, atol=1e-12)
            np.testing.assert_allclose(w_lam[groups].sum(1), cw_lam, rtol=0, atol=1e-12)
            np.testing.assert_allclose(original, cw_lam, rtol=0, atol=1e-12)
            if tau == 0:
                np.testing.assert_allclose(np.diff(native[groups], axis=1), 0, rtol=0, atol=1e-12)
            if tau == 1:
                np.testing.assert_array_equal(rates, adjusted)

    def test_sketch_shape_orthonormality_and_unit_rms(self):
        axes = ba.sketch_axes()
        np.testing.assert_allclose(axes.T @ axes, np.eye(32), rtol=0, atol=1e-6)
        raw = np.random.default_rng(12).normal(size=(2, 196, 768)).astype("e")
        tokens = ba.sketch_tokens(raw, axes)
        self.assertEqual((tokens.shape, tokens.dtype), ((2, 196, 32), np.float16))
        np.testing.assert_allclose((tokens.astype("f") ** 2).mean(-1), 1, rtol=0, atol=6e-4)

    def test_calibration_model_receives_only_own_holdout_prediction(self):
        def section(name):
            return SimpleNamespace(unit=name, genes=("g",), counts=np.array([[1], [4]]),
                                   groups=np.array([[0], [1]]), quadrature=np.ones(1))

        train, valid, test = [section(n) for n in ("outer_train", "calibration", "outer_test")]
        fold = runner.Fold("outer", (train, valid), (test,))
        inner = runner.Fold("inner", (train,), (valid,))
        training = ([(train, train.groups, train.counts)], None, None, np.ones(1), (None, {}))
        parents = {"super_coarse_groups": lambda *_: np.array([[0, 1]])}
        with patch.object(runner, "fit_e5", side_effect=lambda arm, *_: arm) as fit:
            with patch.object(runner, "predict_e5",
                              return_value=({"coarse": np.array([[1.], [4.]])}, {})) as predict:
                for arm in ba.E5_NEURAL:
                    result = runner.fit_crossfit(arm, fold, [(inner, training)], ("g",), 32, None, parents)
                    self.assertEqual(result["tau"], 1.)
                    self.assertEqual(fit.call_args.args[0], arm)
                    self.assertIs(fit.call_args.args[1][0][0], train)
                    self.assertEqual(predict.call_args.args[0], arm)
                    self.assertIs(predict.call_args.args[1], valid)
                leaked = runner.Fold("bad", (train,), (test,))
                with self.assertRaisesRegex(ValueError, "crossed the outer training boundary"):
                    runner.fit_crossfit(ba.E5_NEURAL[0], fold, [(leaked, training)], ("g",), 32, None, parents)
        with self.assertRaisesRegex(ValueError, "leaked or empty"):
            runner.Fold("bad", (train,), (train,))

    def test_matched_schedule_bytes_and_paired_design(self):
        schedule = runner.matched_schedule(7 * 72)
        self.assertEqual(schedule.shape, (600, 24))
        np.testing.assert_array_equal(schedule, runner.matched_schedule(7 * 72))
        self.assertTrue(all(len(np.unique(batch // 72)) == 7 for batch in schedule))
        profiles = runner.unit_rows(np.random.default_rng(1).random((2, 5, 8, 2, 246)))
        x, share, state, _ = runner.paired_mixtures(profiles, 2, np.random.default_rng(42), 24, 8)
        self.assertEqual(x.shape, (24, 4, 8, 246))
        np.testing.assert_array_equal(share[:, 0], share[:, 1])
        np.testing.assert_array_equal(share[:, 2], share[:, 3])
        np.testing.assert_array_equal(state[:, 0], state[:, 2])
        np.testing.assert_array_equal(state[:, 1], state[:, 3])
        np.testing.assert_allclose(x.sum(-1), 1, rtol=0, atol=1e-12)



    def test_cascade_keeps_entire_residual_and_factorial_pairing(self):
        x = np.array([[[[.35, .4, .25]], [[.4, .35, .25]],
                       [[.3, .45, .25]], [[.45, .3, .25]]]])
        truth = np.array([[.15, .85, .15, .85]])
        observed = np.array([[28, 47, 25]])
        prediction = np.array([[31, 42, 27]])
        bank = {"held-slide": ("held-patient", prediction, observed)}
        result = runner.cascade_queries(runner.Query(x, truth, {}), bank, np.random.default_rng(42))
        np.testing.assert_allclose(result["3d_OOF_1x"].spectra - x,
                                   np.broadcast_to(np.array([.03, -.05, .02]), x.shape), atol=1e-15)
        self.assertEqual(result["3d_OOF_1x"].audit["residual_patients"], ["held-patient"])
        np.testing.assert_array_equal(result["3d_OOF_1x"].truth, truth)

@unittest.skipIf(ba.torch is None, "PyTorch is unavailable")
class TestTorchLockIn(unittest.TestCase):
    def test_native_fields_use_own_context_and_shapes(self):
        from virtualst.models.helix_a import TissueGraph

        torch = ba.torch
        tokens = torch.randn(2, 196, 32)
        cls = torch.randn(2, 768)
        xy = torch.randn(2, 196, 32)
        graph = TissueGraph(torch.tensor([[0], [1]]), torch.randn(1, 4, 64), torch.randn(1, 4, 64),
                            torch.ones(1), torch.ones(1), torch.ones(1), torch.zeros(2), 1)
        proto = np.random.default_rng(2).uniform(.01, 1, (8, 15))
        for arm in ba.E5_NEURAL:
            model = ba.SpatialRateField(arm, np.ones(15), proto).eval()
            with torch.inference_mode():
                rate = model(tokens, cls, xy, graph if model.contextual else None, 2)
            self.assertEqual(rate.shape, (2, 196, 15))
            self.assertTrue((rate > 0).all())
            self.assertEqual(model.contextual, arm.startswith("HELIX"))

    def test_exact_low_noise_projection_and_decoder_invariance(self):
        torch = ba.torch
        profiles, anchors = positive_reference()
        nuisance, null, _ = ba.nuisance_null(profiles, 2, anchors)
        pca = runner.pca_basis(null, profiles, 2)
        snr = ba.snr_basis(null, profiles, 2, profiles[:, 2].reshape(-1, 246).var(0))
        for name, basis in zip(ba.E6_NEURAL[2:], (pca, snr), strict=True):
            k = ba.endpoint_contrasts(basis, nuisance, anchors[2])
            model = ba.MatchedStateField(name, anchors, k, 2, basis).eval()
            target = anchors[2].mean(0)
            x = torch.as_tensor(np.stack((.2 * target + .8 * nuisance[0], .7 * target + .3 * nuisance[3])))
            with torch.inference_mode():
                features = model.state_features(x)
                rate, state, share, residual = model(x, diagnostics=True)
            self.assertEqual(len(model.state_ensemble), 3)
            self.assertLess(float((features[0] - features[1]).abs().max()), 1e-12)
            self.assertLess(float(residual), 1e-12)
            self.assertTrue((rate > 0).all())
            np.testing.assert_allclose((rate @ model.contrasts).numpy(),
                                       np.column_stack((state.numpy() * share.numpy(), share.numpy())), atol=1e-12)

    def test_every_neural_arm_consumes_same_updates(self):
        torch = ba.torch
        rng = np.random.default_rng(9)
        profiles, anchors = positive_reference()
        nuisance, null, _ = ba.nuisance_null(profiles, 2, anchors)
        pca = runner.pca_basis(null, profiles, 2)
        snr = ba.snr_basis(null, profiles, 2, profiles[:, 2].reshape(-1, 246).var(0))
        contrast = ba.endpoint_contrasts(pca, nuisance, anchors[2])
        x, share, state, _ = runner.paired_mixtures(profiles[:, None], 2, rng, 28, 8)
        bank = tuple(y.astype("f") for y in (x, x, share, state))
        schedule = runner.matched_schedule(28, 2)
        captured = []
        original = ba.MatchedStateField.forward

        def record(model, values, **kwargs):
            captured.append(values.detach().cpu().numpy().copy())
            return original(model, values, **kwargs)

        for arm, basis in zip(ba.E6_NEURAL, (None, None, pca, snr), strict=True):
            k = contrast if basis is None else ba.endpoint_contrasts(basis, nuisance, anchors[2])
            with patch.object(ba.MatchedStateField, "forward", record):
                model = runner.fit_state(arm, bank, schedule, anchors, k, contrast, 2, basis, torch.device("cpu"))
            self.assertEqual(len(model.state_ensemble), 3)
        self.assertEqual(len(captured), 8)
        for arm in range(4):
            for step in range(2):
                np.testing.assert_array_equal(captured[arm * 2 + step], bank[0][schedule[step]].reshape(-1, 246))

    def test_identity_map_ablation_keeps_global_and_high_pass_weights(self):
        torch = ba.torch
        torch.manual_seed(42)
        baseline = ba.LockInHELIXA(24, .2, False)
        torch.manual_seed(42)
        identity = ba.LockInHELIXA(24, .2, True)
        removed = set(baseline.state_dict()) - set(identity.state_dict())
        self.assertTrue(removed and all(k.startswith("transport.restriction.") for k in removed))
        self.assertEqual(identity.sheaf_residual[-2].p, .2)
        for k, v in identity.state_dict().items():
            torch.testing.assert_close(v, baseline.state_dict()[k])


if __name__ == "__main__":
    unittest.main()
