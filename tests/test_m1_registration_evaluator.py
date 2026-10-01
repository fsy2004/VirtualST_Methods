"""Fixed, nonrandom contract tests; this file never generates a science packet."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "src" / "m1_registration_evaluator.py"
SPEC = importlib.util.spec_from_file_location("m1_registration_evaluator", SOURCE)
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)


class EvaluatorContracts(unittest.TestCase):
    def test_default_geometry_roles_and_fixed_queries(self):
        cfg = evaluator.EvaluatorConfig()
        self.assertEqual((cfg.n_fit, cfg.n_tune, cfg.n_test, cfg.n_sites), (12, 6, 24, 32))
        x, shifts = evaluator.geometry(cfg)
        self.assertEqual(shifts.shape, (5,))
        self.assertEqual(shifts[2], 0.0)
        self.assertTrue(np.all(np.abs(x[None, :] + shifts[:, None]) <= 1.5))
        a = evaluator.query_operators(x)
        self.assertEqual(a.shape, (2, 32))
        np.testing.assert_allclose(a.sum(axis=1), 0.0, atol=1e-15)
        np.testing.assert_allclose(a @ np.ones(32), 0.0, atol=1e-15)
        np.testing.assert_allclose(a @ x, [32 / 31, 1.0], atol=1e-14)

    def test_literal_fixture_contract_without_random_draws(self):
        with patch.object(np.random, "default_rng", side_effect=AssertionError("RNG prohibited")):
            packet = evaluator.fixed_fixture()
        evaluator.validate_packet(packet)
        self.assertEqual(packet["features"].shape, (3, 5, 16, 5))
        self.assertEqual(packet["operators"].shape, (3, 2, 16))
        self.assertEqual(tuple(packet["roles"]), ("fit", "tune", "test"))
        self.assertEqual(packet["scale"], 1.0)
        self.assertEqual(packet["metadata"]["status"], "literal_correctness_fixture")

    def test_deployment_excludes_target_and_query_information(self):
        packet = evaluator.fixed_fixture()
        before = evaluator.deployment_view(packet, role="test")
        packet["counts"][:] = 0
        packet["truth_mean"][:] = 0.9
        packet["oracle_priorfield"][:] = 0.8
        packet["latent_delta"][:] = 0.2
        packet["operators"][:] *= -1
        after = evaluator.deployment_view(packet, role="test")
        self.assertEqual(set(before), {"features", "prior", "patient_ids", "support_x", "shifts", "image_envelope", "scale"})
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_supervision_views_enforce_roles_and_copy(self):
        packet = evaluator.fixed_fixture()
        fit = evaluator.supervision_view(packet, "fit")
        tune = evaluator.supervision_view(packet, "tune")
        self.assertEqual(fit["counts"].shape, (1, 16))
        self.assertEqual(tune["counts"].shape, (1, 16))
        self.assertNotIn("truth_mean", fit)
        self.assertNotIn("oracle_priorfield", tune)
        with self.assertRaises(ValueError):
            evaluator.supervision_view(packet, "test")
        fit["features"][:] = 99
        self.assertFalse(np.any(packet["features"] == 99))

    def test_invalid_counts_prior_ids_and_envelope_rejected(self):
        for mutate in (
            lambda p: p["counts"].__setitem__((0, 0), -1),
            lambda p: p["counts"].__setitem__((0, 0), 17),
            lambda p: p["totals"].__setitem__((0, 0), 0),
            lambda p: p["prior"].__setitem__((0, 0), 0.9),
            lambda p: p["patient_ids"].__setitem__(1, p["patient_ids"][0]),
            lambda p: p["support_x"].__setitem__((0, 0), -2),
        ):
            p = evaluator.fixed_fixture()
            mutate(p)
            with self.assertRaises(ValueError):
                evaluator.validate_packet(p)

    def test_known_independent_teacher_values(self):
        args = dict(u=np.array([-0.1, 0.0, 0.4]), landmark=0.0, phase=0.0, global_g=0.0)
        piecewise = evaluator.field_fraction("piecewise", **args)
        np.testing.assert_allclose(piecewise, [0.045, 0.265, 0.335], atol=1e-15)
        glm = evaluator.field_fraction("glm", u=np.array([0.0]), landmark=0.0, phase=0.0, global_g=0.0)
        np.testing.assert_allclose(glm, [1 / (1 + np.exp(2.8))], atol=1e-15)
        for law in evaluator.TEACHER_LAWS:
            value = evaluator.field_fraction(law, **args)
            self.assertTrue(np.all((value > 0) & (value < 1)))
        with self.assertRaises(ValueError):
            evaluator.field_fraction("candidate_output", **args)

    def test_prior_mean_is_finite_mixture_and_blurs_boundary(self):
        x = np.array([-0.02, 0.02])
        shifts = np.array([-0.12, -0.06, 0.0, 0.06, 0.12])
        prior = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        fields = np.stack([evaluator.field_fraction("piecewise", x + s, 0.0, 0.0, 0.0) for s in shifts])
        oracle = evaluator.prior_mean_field("shared_shift_piecewise", x, shifts, prior, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(oracle, prior @ fields, atol=1e-15)
        self.assertLess(oracle[1] - oracle[0], fields[2, 1] - fields[2, 0])
        onehot = np.array([0, 0, 1, 0, 0])
        aligned = evaluator.prior_mean_field("aligned_glm", x, shifts, onehot, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(aligned, evaluator.field_fraction("glm", x, 0.0, 0.0, 0.0))

    def test_informative_depth_is_image_only_and_known_binomial_contract(self):
        features = np.zeros((5, 16, 5))
        features[2, :, 1] = np.linspace(-1, 1, 16)
        totals = evaluator.depth_totals("nonlinear_depth", features)
        self.assertTrue(np.issubdtype(totals.dtype, np.integer))
        self.assertGreater(np.ptp(totals), 0)
        self.assertTrue(np.all(totals >= 12))
        np.testing.assert_array_equal(evaluator.depth_totals("aligned_glm", features), np.full(16, 64))

    def test_seed_families_and_fresh_law_are_separate(self):
        seeds = evaluator.seed_bank()
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertEqual(tuple(evaluator.MAIN_REGIMES), ("aligned_glm", "shared_shift_piecewise", "local_warp_smooth", "nonlinear_depth"))
        self.assertNotIn(evaluator.FRESH_REGIME, evaluator.MAIN_REGIMES)

    def test_fresh_zero_tune_contract_checked_before_any_draw(self):
        cfg = evaluator.EvaluatorConfig(n_tune=0)
        self.assertEqual((cfg.n_fit, cfg.n_tune, cfg.n_test), (12, 0, 24))
        with patch.object(np.random, "default_rng", side_effect=AssertionError("RNG prohibited")):
            with self.assertRaisesRegex(ValueError, "positive-main"):
                evaluator.generate_packet(evaluator.FRESH_REGIME)
            with self.assertRaisesRegex(ValueError, "zero tune"):
                evaluator.generate_packet(evaluator.FRESH_REGIME, config=evaluator.EvaluatorConfig(), fresh_main_signal=True)
            with self.assertRaisesRegex(ValueError, "separate tune"):
                evaluator.generate_packet("aligned_glm", config=cfg)


if __name__ == "__main__":
    unittest.main()
