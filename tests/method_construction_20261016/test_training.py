"""Tiny constructed checks for the bounded anchor-only solver; no real data."""

import inspect
import unittest

import numpy as np

from virtualst.method_construction_20261016.mean_bridge import (
    MeanBridge, ReferenceMeanDictionary,
)
from virtualst.method_construction_20261016.training import (
    ArmijoOptions, fit_anchor_head, initialize_reference_head, refit_anchor_head,
)


def reference():
    return ReferenceMeanDictionary(np.array([[4., 1.], [1., 4.], [2., 3.]]),
        ("a", "b", "q"), ("constructed unpaired reference",),
        {"initialization_origin": "caller reference-only scalar"})


def initial_model(c=.7):
    return MeanBridge(reference(), initialize_reference_head(2, 2, c, intercept_index=0),
                      ("a", "b"), "constructed fit-only feature boundary")


class AnchorTrainingChecks(unittest.TestCase):
    def test_fixed_reference_only_initialization_and_explicit_intercept(self):
        first = initialize_reference_head(3, 4, 1.7, intercept_index=2)
        second = initialize_reference_head(3, 4, 1.7, intercept_index=2)
        np.testing.assert_array_equal(first.W, second.W)
        self.assertFalse(np.shares_memory(first.W, second.W))
        np.testing.assert_array_equal(first.W[:, [0, 1, 3]], 0.)
        x = np.array([[2., -.7, 1., 10.], [-2., 3., 1., -4.]])
        np.testing.assert_allclose(first.coefficients(x), 1.7, atol=1e-15)
        tiny = initialize_reference_head(1, 1, 1e-12, intercept_index=0)
        np.testing.assert_allclose(tiny.coefficients(np.ones((1, 1))), 1e-6, rtol=1e-14)
        parameters = inspect.signature(initialize_reference_head).parameters
        self.assertNotIn("anchor_counts", parameters)
        self.assertNotIn("query_counts", parameters)
        self.assertNotIn("library_total", parameters)
        with self.assertRaisesRegex(ValueError, "positive"):
            initialize_reference_head(1, 1, 0., intercept_index=0)
        with self.assertRaisesRegex(ValueError, "intercept"):
            initialize_reference_head(1, 2, 1., intercept_index=2)
        with self.assertRaisesRegex(ValueError, "logit"):
            initialize_reference_head(1, 1, 1e5, intercept_index=0)

    def test_masked_anchor_fit_satisfies_recorded_armijo_and_monotone_loss(self):
        model = initial_model()
        original = model.head.W.copy()
        x = np.array([[1., -20.], [1., 10.], [1., 15.]])
        y = np.array([[0., 3.], [2., np.nan], [np.nan, 0.]])
        mask = np.array([[True, True], [True, False], [False, True]])
        options = ArmijoOptions(max_accepted_steps=12)
        result = fit_anchor_head(model, x, y, mask, np.array([.2, .3, .5]), options=options)
        self.assertGreater(result.accepted_steps, 0)
        self.assertGreater(result.halvings, 0)
        self.assertEqual(len(result.trace), result.accepted_steps + 1)
        np.testing.assert_array_equal(model.head.W, original)
        for previous, current in zip(result.trace, result.trace[1:]):
            self.assertLessEqual(current.loss, previous.loss)
            self.assertEqual(current.step_size,
                             options.initial_step_size * .5 ** current.halvings)
            bound = previous.loss - options.armijo_c * current.step_size * previous.gradient_norm ** 2
            self.assertLessEqual(current.loss, bound)
            self.assertAlmostEqual(current.relative_gradient_norm,
                current.gradient_norm / (1. + abs(current.loss)))
        final = result.model.anchor_loss_and_gradient(x, y, mask, np.array([.2, .3, .5]))
        self.assertEqual(final.loss, result.trace[-1].loss)
        np.testing.assert_array_equal(final.gradient, result.trace[-1].gradient)

    def test_converges_to_constructed_arithmetic_count_mean(self):
        ref = ReferenceMeanDictionary(np.ones((1, 1)), ("a",), ("reference",), {})
        model = MeanBridge(ref, initialize_reference_head(1, 1, 2., intercept_index=0),
                           ("a",), "constructed constant-image fit")
        result = fit_anchor_head(model, np.ones((2, 1)), np.array([[0.], [2.]]),
                                np.ones((2, 1), dtype=bool), np.array([.5, .5]))
        self.assertEqual(result.status, "converged")
        self.assertGreater(result.accepted_steps, 0)
        self.assertLessEqual(result.accepted_steps, 100)
        self.assertLessEqual(result.trace[-1].relative_gradient_norm, 1e-6)
        np.testing.assert_allclose(result.model.query_means(np.ones((1, 1)), ("a",)),
                                   1., atol=5e-6)

    def test_zero_steps_and_exact_exhaustion_budget(self):
        model = initial_model()
        result = fit_anchor_head(model, np.ones((1, 2)), np.array([[1., 2.]]),
            np.ones((1, 2), dtype=bool), np.ones(1),
            options=ArmijoOptions(max_accepted_steps=0))
        self.assertEqual(result.status, "max_steps")
        self.assertEqual((result.accepted_steps, result.halvings, result.trial_evaluations), (0, 0, 0))
        self.assertEqual(len(result.trace), 1)
        np.testing.assert_array_equal(result.model.head.W, model.head.W)
        self.assertFalse(np.shares_memory(result.model.head.W, model.head.W))
        ref = ReferenceMeanDictionary(np.ones((1, 1)), ("a",), ("reference",), {})
        narrow = MeanBridge(ref, initialize_reference_head(1, 1, np.log(2.),
            intercept_index=0, max_abs_logit=.1), ("a",), "constructed")
        exhausted = fit_anchor_head(narrow, np.ones((1, 1)), np.array([[1e100]]),
            np.ones((1, 1), dtype=bool), np.ones(1))
        self.assertEqual(exhausted.status, "line_search_exhausted")
        self.assertEqual(exhausted.accepted_steps, 0)
        self.assertEqual(exhausted.halvings, 50)
        self.assertEqual(exhausted.trial_evaluations, 51)
        self.assertEqual(exhausted.rejection_counts["logit_domain"], 51)
        np.testing.assert_array_equal(exhausted.model.head.W, narrow.head.W)
        no_halving = fit_anchor_head(narrow, np.ones((1, 1)), np.array([[100.]]),
            np.ones((1, 1), dtype=bool), np.ones(1), options=ArmijoOptions(max_halvings=0))
        self.assertEqual(no_halving.status, "line_search_exhausted")
        self.assertEqual((no_halving.halvings, no_halving.trial_evaluations), (0, 1))
        unrepresentable = fit_anchor_head(model, np.ones((1, 2)), np.array([[1., 2.]]),
            np.ones((1, 2), dtype=bool), np.ones(1), options=ArmijoOptions(
                initial_step_size=np.nextafter(0., 1.), max_halvings=1))
        self.assertEqual(unrepresentable.status, "line_search_exhausted")
        self.assertEqual(unrepresentable.accepted_steps, 0)
        self.assertEqual(unrepresentable.rejection_counts["numeric_domain"], 2)

    def test_bad_initial_inputs_raise_instead_of_becoming_solver_status(self):
        model = initial_model()
        with self.assertRaisesRegex(ValueError, "anchor"):
            fit_anchor_head(model, np.ones((2, 2)), np.ones((2, 3)),
                            np.ones((2, 3), dtype=bool), np.array([.5, .5]))
        with self.assertRaisesRegex(ValueError, "normalized"):
            fit_anchor_head(model, np.ones((2, 2)), np.ones((2, 2)),
                            np.ones((2, 2), dtype=bool), np.ones(2))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            fit_anchor_head(model, np.ones((1, 2)), np.array([[-1., 2.]]),
                            np.ones((1, 2), dtype=bool), np.ones(1))

    def test_final_refit_has_explicit_fresh_reference_initialization(self):
        ref = reference()
        x = np.array([[1., -.2], [1., .4]])
        y = np.array([[0., 2.], [2., 0.]])
        mask, weights = np.ones((2, 2), dtype=bool), np.array([.5, .5])
        kwargs = dict(dictionary=ref, anchor_ids=("a", "b"),
            fitting_boundary="constructed final fitting boundary", features=x,
            anchor_counts=y, mask=mask, support_weights=weights,
            reference_coefficient=.9, intercept_index=0,
            options=ArmijoOptions(max_accepted_steps=4))
        first = refit_anchor_head(**kwargs)
        # A separate provisional fit cannot supply or mutate this final initializer.
        provisional = fit_anchor_head(initial_model(3.), x, y, mask, weights,
                                      options=ArmijoOptions(max_accepted_steps=2))
        self.assertFalse(np.allclose(provisional.model.head.W, first.initial_head.W))
        second = refit_anchor_head(**kwargs)
        expected = initialize_reference_head(2, 2, .9, intercept_index=0)
        np.testing.assert_array_equal(first.initial_head.W, expected.W)
        np.testing.assert_array_equal(second.initial_head.W, expected.W)
        np.testing.assert_array_equal(first.model.head.W, second.model.head.W)
        with self.assertRaisesRegex(ValueError, "constant-one"):
            refit_anchor_head(**{**kwargs, "features": np.array([[.5, -.2], [1., .4]])})

    def test_options_are_explicit_finite_and_bounded(self):
        defaults = ArmijoOptions()
        self.assertEqual((defaults.initial_step_size, defaults.armijo_c,
            defaults.max_halvings, defaults.max_accepted_steps,
            defaults.relative_gradient_tolerance), (1., 1e-4, 50, 100, 1e-6))
        for kwargs in ({"max_halvings": 51}, {"max_accepted_steps": 101},
                       {"max_accepted_steps": -1}, {"armijo_c": 1.},
                       {"initial_step_size": np.inf},
                       {"relative_gradient_tolerance": -1.}):
            with self.assertRaises(ValueError):
                ArmijoOptions(**kwargs)


if __name__ == "__main__":
    unittest.main()
