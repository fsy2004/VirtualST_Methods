"""Deterministic C9 formula and role-contract checks; no generated study outcomes."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import c9_order_reporting as c9


class C9DeterministicChecks(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-0.75, 0.25], [0.5, -0.25], [1.0, 1.0]])
        self.order = np.array([[4, 3, 2, 1], [2, 4, 1, 3], [1, 3, 4, 2]], dtype=np.int8)

    def finite_gradient(self, function, value, tolerance=1e-5):
        loss, gradient = function(value)
        self.assertTrue(np.isfinite(loss))
        for k in range(len(value)):
            direction = np.zeros_like(value)
            direction[k] = 1e-6
            numerical = (function(value + direction)[0] - function(value - direction)[0]) / 2e-6
            self.assertAlmostEqual(gradient[k], numerical, delta=tolerance)

    def test_native_operator_truth_alias_and_footprint(self):
        self.assertEqual(len(c9.ACTIONS), 24)
        self.assertEqual(len(set(c9.ACTIONS)), 24)
        self.assertEqual(len(c9.EVAL_ACTIONS), 12)
        self.assertFalse(set(c9.TUNE_ACTIONS) & set(c9.EVAL_ACTIONS))
        y = np.array([[4.0, 3.0, 2.0, 1.0]])
        truth = c9.native_truth(y, np.array([c9.ACTION_INDEX[(1, 2, 3)]]))
        self.assertEqual(truth.tolist(), [[True, True]])
        reverse = c9.native_truth(y, np.array([c9.ACTION_INDEX[(3, 2, 1)]]))
        self.assertEqual(reverse.tolist(), [[False, False]])
        self.assertEqual(c9.ATOM_TRUTH[c9.ACTION_INDEX[(1, 2, 3)], c9.ORDER_INDEX[(1, 2, 3, 4)]].tolist(), [1, 1])
        self.assertTrue(np.all(c9.COMPAT.sum(axis=1) == 4))
        for action in c9.ACTIONS:
            self.assertEqual(len(set(action)), 3)
            self.assertEqual(sum(np.ones(3)), 3)

    def test_pl_normalization_and_restricted_identity(self):
        h = c9.h_features(self.x)
        beta = np.array([1.1, -0.3, 0.2])
        p = c9.pl_probabilities(h, beta)
        self.assertTrue(np.allclose(p.sum(axis=1), 1, atol=1e-12))
        u = h @ beta
        for row in range(len(self.x)):
            worth = np.exp(u[row])
            for action_id, (i, j, k) in enumerate(c9.ACTIONS):
                direct = worth[i - 1] / sum(worth[v - 1] for v in (i, j, k))
                direct *= worth[j - 1] / (worth[j - 1] + worth[k - 1])
                self.assertAlmostEqual(float(c9.COMPAT[action_id] @ p[row]), direct, delta=1e-12)

    def test_gaussian_joint_correlation_and_degenerate(self):
        for rho in (-0.5, 0.0, 0.5):
            p, error = c9.gaussian_joint_positive(np.zeros(2), np.array([[1, rho], [rho, 1]]))
            self.assertAlmostEqual(p, 0.25 + math.asin(rho) / (2 * math.pi), delta=1e-10)
            self.assertLessEqual(error, 1e-8)
        p, _ = c9.gaussian_joint_positive(np.array([1.0, -1.0]), np.zeros((2, 2)))
        self.assertEqual(p, 0.0)
        extreme_cov = np.array([[2.0, -1.0], [-1.0, 2.0]])
        p, error = c9.gaussian_joint_positive(np.array([72.0, 72.0]), extreme_cov)
        self.assertAlmostEqual(p, 1.0, delta=1e-8)
        self.assertLessEqual(error, 1e-8)
        p, error = c9.gaussian_joint_positive(np.array([72.0, 0.0]), extreme_cov)
        self.assertAlmostEqual(p, 0.5, delta=1e-8)
        self.assertLessEqual(error, 1e-8)

    def test_beta_gradients(self):
        h = c9.h_features(self.x)
        beta = np.array([0.6, -0.4, 0.25])
        self.finite_gradient(lambda b: c9.pl_objective(b, h, self.order, 0.01), beta)
        self.finite_gradient(lambda b: c9.pair_objective(b, h, self.order, 0.01, "PAIR-PL"), beta)
        self.finite_gradient(lambda b: c9.pair_objective(b, h, self.order, 0.01, "GAUSS-PROBIT"), beta)

    def test_softmax_and_augmented_query_gradients(self):
        phi = c9.phi_features(self.x)
        order_id = c9.order_indices(self.order)
        w = np.sin(np.arange(23 * 15)) * 0.01
        for kind in ("NATIVE-SOFTMAX", "QUERY-SOFTMAX"):
            objective = lambda value: c9.softmax_objective(value, phi, order_id, 0.1, kind)
            loss, gradient = objective(w)
            self.assertTrue(np.isfinite(loss))
            for k in (0, 1, 14, 21, 75, 144, 300, 344):
                d = np.zeros_like(w)
                d[k] = 1e-6
                numerical = (objective(w + d)[0] - objective(w - d)[0]) / 2e-6
                self.assertAlmostEqual(gradient[k], numerical, delta=1e-5)

    def test_rank_roles_ties_and_no_post_threshold_switch(self):
        self.assertEqual(c9.calibration_threshold(np.ones(18), np.ones(18, bool))[1], math.inf)
        scores = np.array([0.2] * 19)
        _, q = c9.calibration_threshold(scores, np.ones(19, bool))
        self.assertEqual(q, 0.2)
        self.assertFalse(0.2 > q)
        self.assertRaises(ValueError, c9.observed_orders, np.array([[0, 1, 1, 2.0]]))
        # A threshold changes emission only; the compiled choice remains fixed.
        pgood = np.zeros((81, 24))
        secondary = np.zeros_like(pgood)
        pgood[:, c9.EVAL_ACTIONS[0]] = 0.9
        pgood[:, c9.EVAL_ACTIONS[1]] = 0.8
        action, confidence = c9.select_actions(pgood, secondary)
        self.assertTrue(np.all(action == c9.EVAL_ACTIONS[0]))
        self.assertTrue(np.all(action[confidence > 0.1] == c9.EVAL_ACTIONS[0]))
        self.assertFalse(np.any(confidence > 0.95))
        self.assertTrue(np.all(c9.TRIPLE_ACTION_BY_ORDER.shape == np.array([4, 24])))
        # Ties across different support triples use the global action order.
        pgood.fill(0)
        competing = (c9.ACTION_INDEX[(3, 1, 4)], c9.ACTION_INDEX[(2, 3, 4)])
        pgood[:, list(competing)] = 0.9
        action, _ = c9.select_actions(pgood, secondary)
        self.assertTrue(np.all(action == c9.ACTION_INDEX[(2, 3, 4)]))
        # Role streams are deterministic and separate by their registered role index.
        a = np.random.default_rng(np.random.SeedSequence([13, 0, 0])).integers(0, 81, 8)
        b = np.random.default_rng(np.random.SeedSequence([13, 0, 0])).integers(0, 81, 8)
        c = np.random.default_rng(np.random.SeedSequence([13, 0, 1])).integers(0, 81, 8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(set(zip(np.zeros(8, dtype=int), range(8))) &
                         set(zip(np.ones(8, dtype=int), range(8))))

    def test_desk_action_witness(self):
        worth = np.array([1.0, 40.0, 1600.0, 33600.0])
        u = np.log(worth)[None, :]
        # Identity h matrix lets the vector of log worths be used as beta.
        p = c9.pl_probabilities(np.eye(4)[None, :, :], np.log(worth))
        pa, _ = c9.law_tables(p)
        a = c9.ACTION_INDEX[(3, 2, 1)]
        b = c9.ACTION_INDEX[(4, 3, 1)]
        self.assertGreater(pa[0, b], pa[0, a])
        gaussian, _, _ = c9.gaussian_action_tables(u, np.eye(4) * math.pi ** 2 / 6)
        self.assertGreater(gaussian[0, a], gaussian[0, b])


if __name__ == "__main__":
    unittest.main()
