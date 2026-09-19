"""Artificial algebra/boundary fixtures; no biological-performance evidence."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n1_relations import (
    RelationSpec, conditional_relation_moments, fit_patient_ridge, validate_pairs,
)


class N1BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1.], [1.], [-1.], [1.]])
        self.patients = np.array(["p1", "p1", "p2", "p2"])
        self.sections = np.array(["s1", "s1", "s2", "s2"])
        self.relation = RelationSpec(
            pairs=np.array([[0, 1], [2, 3]]),
            section_ids=self.sections,
            condition_ids=["shared", "shared"],
            psi=np.ones((2, 1)), support_mask=np.array([True, True]),
        )

    def test_complete_pair_loss_is_centered_loss(self):
        y = np.array([1., 3., 7., -2., 2., 4.])
        x = np.array([[-2.], [0.], [1.], [-1.], [1.], [3.]])
        patients = ["p1"] * 3 + ["p2"] * 3
        model = fit_patient_ridge(x, y, patients, alpha=0, gamma=0)
        r = y - model.predict(x)
        for indices in ([0, 1, 2], [3, 4, 5]):
            v = r[indices]
            pair_loss = sum((v[i] - v[j]) ** 2 for i in range(3) for j in range(i + 1, 3))
            self.assertAlmostEqual(pair_loss, 3 * np.sum((v - v.mean()) ** 2))
        self.assertTrue(model.within_level_unidentified)
        # Intercept convention is train-only, not a new patient's RNA intercept.
        self.assertAlmostEqual(model.predict(x).mean(), y.mean())

    def test_equal_patient_weight_invariant_to_whole_patient_replication(self):
        y = np.array([0., 4., 0., 2.])
        indices = np.array([0, 1, 0, 1, 0, 1, 2, 3])
        for gamma in (0., 1., 9.):
            original = fit_patient_ridge(self.x, y, self.patients, alpha=.3, gamma=gamma)
            repeated = fit_patient_ridge(self.x[indices], y[indices], self.patients[indices], alpha=.3, gamma=gamma)
            np.testing.assert_allclose(original.predict(self.x), repeated.predict(self.x), atol=1e-12)

    def test_mean_anchor_is_blind_to_balanced_opposite_slopes(self):
        y = np.array([-1., 1., 1., -1.])
        predictions = [fit_patient_ridge(self.x, y, self.patients, alpha=0, gamma=g).predict(self.x)
                       for g in (0., 1., 100.)]
        for pred in predictions:
            np.testing.assert_allclose(pred, 0, atol=1e-12)
        diagnostic = conditional_relation_moments(y - predictions[1], self.patients, self.relation)
        np.testing.assert_allclose(diagnostic.moments[:, 0, 0], [-2., 2.])
        self.assertEqual(diagnostic.keys, (("p1", "shared"), ("p2", "shared")))

    def test_observable_context_interaction_alone_resolves_constructed_case(self):
        context = np.array([1., 1., -1., -1.])
        design = np.column_stack([self.x[:, 0], context, self.x[:, 0] * context])
        y = 2 + self.x[:, 0] * context
        simple = fit_patient_ridge(design, y, self.patients, alpha=0)
        np.testing.assert_allclose(simple.predict(design), y, atol=1e-12)
        # This fixture refutes the necessity of a new mechanism in this case.

    def test_moment_penalty_is_augmented_least_squares(self):
        x = np.array([[-1.], [1.], [-2.], [2.], [-1.], [1.]])
        y = np.array([-1., 1., -1., 1., -3., 3.])
        p = ["p1", "p1", "p1", "p1", "p2", "p2"]
        spec = RelationSpec(np.array([[0, 1], [4, 5]]), ["s1"] * 4 + ["s2"] * 2,
                            ["shared", "shared"], np.ones((2, 1)), np.array([True, True]))
        alpha, strength = .5, 3.
        model = fit_patient_ridge(x, y, p, alpha=alpha, relation=spec, moment_strength=strength)
        # Independently solve this single-coefficient quadratic by scalar calculus.
        w = np.array([1/8] * 4 + [1/4] * 2)
        dx, dy = np.array([-2., -2.]), np.array([-2., -6.])
        beta = (np.sum(w * x[:, 0] * y) + strength * np.mean(dx * dy)) / (
            np.sum(w * x[:, 0] ** 2) + strength * np.mean(dx ** 2) + alpha)
        self.assertAlmostEqual(model.coefficients[0, 0], beta)
        self.assertEqual(model.mechanism_status, "direct_quadratic_baseline_not_new_algorithm")

    def test_training_does_not_modify_inputs_and_prediction_accepts_only_features(self):
        y = np.array([[1., 2.], [3., 4.], [2., 1.], [4., 3.]])
        x_before, y_before, p_before = self.x.copy(), y.copy(), self.patients.copy()
        model = fit_patient_ridge(self.x, y, self.patients, alpha=.1)
        self.assertEqual(model.predict(self.x).shape, y.shape)
        np.testing.assert_array_equal(self.x, x_before)
        np.testing.assert_array_equal(y, y_before)
        np.testing.assert_array_equal(self.patients, p_before)
        with self.assertRaises(TypeError):
            model.predict(self.x, y=y)

    def test_rejects_bad_training_arrays_and_ids(self):
        y = np.ones(4)
        cases = [
            (np.array([[np.nan], [1], [2], [3]]), y, self.patients),
            (self.x, [1, 2, np.inf, 4], self.patients),
            (self.x, y[:3], self.patients),
            (self.x, y, ["p1", "", "p2", "p2"]),
            (self.x, y, ["p1", "unknown", "p2", "p2"]),
            (self.x, y, ["p1", None, "p2", "p2"]),
            (self.x, y, ["p1", "p1"]),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                fit_patient_ridge(*args)
        for kwargs in ({"alpha": -1}, {"gamma": np.nan}, {"moment_strength": -1}, {"moment_strength": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_patient_ridge(self.x, y, self.patients, **kwargs)

    def test_rejects_invalid_pair_identities(self):
        for pairs in ([[0, 0]], [[0, 2]], [[0, 1], [1, 0]], [[0, 4]], [[0.5, 1]], []):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                validate_pairs(pairs, self.patients, self.sections)
        with self.assertRaises(ValueError):
            validate_pairs([[0, 1]], self.patients, ["s1", "other", "s2", "s2"])
        with self.assertRaises(ValueError):
            validate_pairs([[0, 1]], self.patients, ["s1", "unknown", "s2", "s2"])

    def test_zero_or_noncommon_support_is_rejected(self):
        for support, conditions in (([False, False], ["shared", "shared"]),
                                    ([True, False], ["shared", "shared"]),
                                    ([True, True], ["a", "b"])):
            spec = RelationSpec(self.relation.pairs, self.sections, conditions, np.ones((2, 1)), np.array(support))
            with self.subTest(support=support, conditions=conditions), self.assertRaises(ValueError):
                conditional_relation_moments(np.ones(4), self.patients, spec)

    def test_moment_weights_are_normalized_within_patient_condition(self):
        spec = RelationSpec(np.array([[0, 1], [0, 2], [3, 4]]), ["s1"] * 3 + ["s2"] * 2,
                            ["shared"] * 3, np.ones((3, 1)), np.ones(3, dtype=bool),
                            pair_weights=np.array([1., 3., 2.]))
        result = conditional_relation_moments([0., 1., 2., 0., 4.], ["p1"] * 3 + ["p2"] * 2, spec)
        np.testing.assert_allclose(result.moments[:, 0, 0], [-1.75, -4.])
        np.testing.assert_array_equal(result.pair_counts, [2, 1])

    def test_reversing_pairs_and_antisymmetric_psi_preserves_moments(self):
        y = np.array([-1., 1., 1., -1.])
        psi = self.x[self.relation.pairs[:, 0]] - self.x[self.relation.pairs[:, 1]]
        forward = RelationSpec(self.relation.pairs, self.sections, ["shared"] * 2,
                               psi, np.ones(2, dtype=bool))
        reverse = RelationSpec(self.relation.pairs[:, ::-1], self.sections, ["shared"] * 2,
                               -psi, np.ones(2, dtype=bool))
        first = conditional_relation_moments(y, self.patients, forward).moments
        second = conditional_relation_moments(y, self.patients, reverse).moments
        np.testing.assert_allclose(first, second)
        unit_reverse = RelationSpec(self.relation.pairs[:, ::-1], self.sections, ["shared"] * 2,
                                    np.ones((2, 1)), np.ones(2, dtype=bool))
        unit_moments = conditional_relation_moments(y, self.patients, self.relation).moments
        np.testing.assert_allclose(conditional_relation_moments(y, self.patients, unit_reverse).moments,
                                   -unit_moments)

    def test_full_augmented_system_matches_mean_anchor_and_moment_fit(self):
        x = np.array([[-1., 1.], [1., 2.], [2., -1.], [4., -2.]])
        y = np.array([5., 7., 2., 8.])
        alpha, gamma, strength = .7, 2., 3.
        model = fit_patient_ridge(x, y, self.patients, alpha=alpha, gamma=gamma,
                                  relation=self.relation, moment_strength=strength)
        # Independent full parameterization includes an unpenalized intercept.
        full_x = np.column_stack([np.ones(4), x])
        within = np.array([[.5, -.5, 0, 0], [-.5, .5, 0, 0],
                           [0, 0, .5, -.5], [0, 0, -.5, .5]])
        means = np.array([[.5, .5, 0, 0], [0, 0, .5, .5]])
        edges = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])
        design = np.vstack([.5 * within @ full_x, np.sqrt(gamma / 2) * means @ full_x,
                            np.sqrt(strength / 2) * edges @ full_x,
                            np.sqrt(alpha) * np.array([[0, 1, 0], [0, 0, 1]])])
        target = np.concatenate([.5 * within @ y, np.sqrt(gamma / 2) * means @ y,
                                 np.sqrt(strength / 2) * edges @ y, [0., 0.]])
        expected = np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(model.predict(x), full_x @ expected, atol=1e-12)

    def test_relation_comparison_requires_multiple_patients(self):
        spec = RelationSpec(np.array([[0, 1]]), ["s1", "s1"], ["shared"],
                            np.ones((1, 1)), np.array([True]))
        with self.assertRaisesRegex(ValueError, "at least two patients"):
            conditional_relation_moments([1., 2.], ["p1", "p1"], spec)


if __name__ == "__main__":
    unittest.main()
