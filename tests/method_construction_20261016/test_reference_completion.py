"""Constructed same-reference controls; no actual scientific inputs/fits."""
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.mean_bridge import (
    MeanBridge, PositiveImageCoefficientHead, ReferenceMeanDictionary,
)
from virtualst.method_construction_20261016.reference_completion import (
    CompletionBudgetExceeded, UnsupportedReferenceQuery, complete_anchor_means,
    greedy_reference_panel, masked_count_mean_score, reference_support,
)


def reference():
    return ReferenceMeanDictionary(np.array([[4., 1.], [1., 4.], [2., 3.], [3., 2.]]),
        ('a', 'b', 'q', 'r'), ('constructed-reference',), {'origin': 'hand specified'})


class ReferenceCompletionChecks(unittest.TestCase):
    def test_full_rank_exact_anchor_means_recover_same_ordered_queries(self):
        dictionary = reference()
        latent = np.array([[.3, 2.], [3., .7]])
        anchor_means = dictionary.readout(latent, ('b', 'a'))
        result = complete_anchor_means(dictionary, ('b', 'a'), anchor_means, ('r', 'q', 'r'))
        np.testing.assert_allclose(result.query_means,
            dictionary.readout(latent, ('r', 'q', 'r')), rtol=1e-13, atol=1e-14)
        self.assertTrue(all(row.query_supported for row in result.support))
        self.assertEqual(result.maxiter_per_row, 6)
        self.assertLess(np.max(result.residual_norms), 1e-13)

    def test_nonunique_coefficients_can_identify_only_the_supported_query(self):
        dictionary = ReferenceMeanDictionary(np.array([[1., 1.], [2., 2.], [1., 0.], [0., 1.]]),
            ('anchor', 'supported', 'q1', 'q2'), ('constructed',), {})
        exact = np.array([[.75]])
        result = complete_anchor_means(dictionary, ('anchor',), exact, ('supported', 'anchor'))
        np.testing.assert_allclose(result.query_means, [[1.5, .75]])
        self.assertEqual(result.support[0].rank, 1)
        with self.assertRaises(UnsupportedReferenceQuery):
            complete_anchor_means(dictionary, ('anchor',), exact, ('q1', 'q2'))
        arbitrary = complete_anchor_means(dictionary, ('anchor',), exact,
                                          ('q1', 'q2'), require_supported=False)
        self.assertFalse(arbitrary.support[0].query_supported)
        first, second = np.array([[1., 2.]]), np.array([[2., 1.]])
        np.testing.assert_allclose(dictionary.readout(first, ('anchor',)),
                                   dictionary.readout(second, ('anchor',)))
        self.assertFalse(np.allclose(dictionary.readout(first, ('q1', 'q2')),
                                     dictionary.readout(second, ('q1', 'q2'))))

    def test_actual_missing_anchors_are_omitted_and_not_zero_imputed(self):
        dictionary = ReferenceMeanDictionary(np.array([[1., 0.], [0., 1.], [1., 1.]]),
            ('a', 'b', 'q'), ('constructed',), {})
        values = np.array([[2., np.nan], [np.nan, 3.]])
        mask = np.array([[True, False], [False, True]])
        result = complete_anchor_means(dictionary, ('a', 'b'), values, ('q',),
                                       observed_mask=mask, require_supported=False)
        np.testing.assert_allclose(result.query_means, [[2.], [3.]])
        self.assertTrue(all(not r.query_supported for r in result.support))
        changed = np.where(mask, values, 1e100)
        np.testing.assert_array_equal(result.query_means, complete_anchor_means(dictionary,
            ('a', 'b'), changed, ('q',), observed_mask=mask, require_supported=False).query_means)
        with self.assertRaisesRegex(ValueError, 'No observed anchors'):
            complete_anchor_means(dictionary, ('a', 'b'), np.full((1, 2), np.nan), ('q',),
                                  observed_mask=np.zeros((1, 2), bool), require_supported=False)

    def test_tiny_orthogonal_query_norm_cannot_underflow_to_false_support(self):
        dictionary = ReferenceMeanDictionary(np.array([[1e-200, 0.], [0., 1e-200], [1., 1.]]),
            ('a', 'q', 'filler'), ('constructed',), {})
        report = reference_support(dictionary.rows(('a',)), dictionary.rows(('q',)))
        self.assertFalse(report.query_supported)
        self.assertAlmostEqual(report.rowspace_residual, 1.)
        self.assertEqual(report.rank, 1)
        with self.assertRaises(UnsupportedReferenceQuery):
            complete_anchor_means(dictionary, ('a',), [[1.]], ('q',))

    def test_joint_nnls_scaling_preserves_tiny_exact_anchor_information(self):
        dictionary = ReferenceMeanDictionary(np.array([[1e-200], [1.]]),
            ('a', 'q'), ('constructed',), {})
        result = complete_anchor_means(dictionary, ('a',), [[1e-200]], ('a', 'q', 'a'))
        np.testing.assert_allclose(result.coefficients, [[1.]], rtol=1e-13, atol=0.)
        np.testing.assert_allclose(result.query_means, [[1e-200, 1., 1e-200]], rtol=1e-13, atol=0.)
        self.assertLessEqual(result.residual_norms[0], 1e-213)
        # Scaling changes no well-conditioned NNLS boundary objective either.
        self.assertTrue(result.support[0].query_supported)

    def test_frozen_bridge_routes_dictionary_support_through_the_v002_safe_helper(self):
        dictionary = ReferenceMeanDictionary(np.array([[1e-200, 0.], [0., 1e-200], [1., 1.]]),
            ('a', 'q', 'filler'), ('constructed',), {})
        bridge = MeanBridge(dictionary, PositiveImageCoefficientHead(np.zeros((2, 1))),
                            ('a',), 'constructed H feature boundary')
        x = np.ones((1, 1))
        self.assertTrue(np.all(bridge.query_means(x, ('a', 'q')) > 0))
        support = reference_support(bridge.dictionary.rows(bridge.anchor_ids),
                                    bridge.dictionary.rows(('q',)))
        self.assertFalse(support.query_supported)
        with self.assertRaises(UnsupportedReferenceQuery):
            complete_anchor_means(dictionary, bridge.anchor_ids,
                                   bridge.query_means(x, bridge.anchor_ids), ('q',))
        # The same frozen bridge is valid when the tiny anchor spans the query.
        supported_dictionary = ReferenceMeanDictionary([[1e-200], [1.]],
            ('a', 'q'), ('constructed',), {})
        supported_bridge = MeanBridge(supported_dictionary,
            PositiveImageCoefficientHead(np.zeros((1, 1))), ('a',), 'constructed')
        completed = complete_anchor_means(supported_dictionary, ('a',),
            supported_bridge.query_means(x, ('a',)), ('q',))
        np.testing.assert_allclose(completed.query_means,
                                   supported_bridge.query_means(x, ('q',)), rtol=1e-13, atol=0.)

    def test_nnls_boundary_solution_and_native_zero_are_retained(self):
        dictionary = ReferenceMeanDictionary(np.array([[1., 0.], [1., 1.], [1., 0.], [0., 1.]]),
            ('a', 'b', 'q', 'r'), ('constructed',), {})
        result = complete_anchor_means(dictionary, ('a', 'b'), [[2., 0.], [0., 0.]], ('q', 'r'))
        np.testing.assert_allclose(result.coefficients[0], [3., 0.])
        np.testing.assert_allclose(result.query_means, [[1., 0.], [0., 0.]], atol=1e-14)
        self.assertAlmostEqual(result.residual_norms[0], np.sqrt(2))
        with self.assertRaises(ValueError):
            result.query_means[0, 0] = 7

    def test_fixed_mask_count_score_handles_zeros_and_zero_weights(self):
        y = np.array([[0., 2.], [1e308, np.nan]])
        means = np.array([[0., 2.], [0., 3.]])
        mask = np.array([[True, True], [True, False]])
        score = masked_count_mean_score(means, y, mask, np.array([1., 0.]))
        self.assertAlmostEqual(score, (2 - 2 * np.log(2)) / 2)
        self.assertTrue(np.isinf(masked_count_mean_score([[0.]], [[1.]], [[True]], [1.])))
        with self.assertRaisesRegex(ValueError, 'boolean mask'):
            masked_count_mean_score([[1.]], [[1.]], [[1]], [1.])
        with self.assertRaisesRegex(ValueError, 'No observed'):
            masked_count_mean_score([[1.]], [[np.nan]], [[False]], [1.])

    @staticmethod
    def selector_inputs():
        dictionary = ReferenceMeanDictionary(np.array([[1., 0.], [0., 1.], [2., 0.]]),
            ('a', 'b', 'q'), ('constructed-reference-training',), {})
        return dict(dictionary=dictionary, candidate_ids=('b', 'a'), query_ids=('q',),
            reference_anchor_counts=np.array([[3., 1.], [1., 3.]]),
            anchor_mask=np.ones((2, 2), bool), reference_query_counts=np.array([[2.], [6.]]),
            query_mask=np.ones((2, 1), bool), support_weights=np.array([.5, .5]),
            fallback_query_means=np.array([[4.], [4.]]),
            reference_boundary='constructed reference training B/constant; distinct validation rows')

    def test_reference_only_greedy_panel_targets_q_without_forced_seed(self):
        result = greedy_reference_panel(**self.selector_inputs(), budget=2)
        self.assertEqual(result.selected_ids, ('a', 'b'))
        self.assertEqual(result.nnls_calls, 6)
        self.assertEqual(len(result.steps), 2)
        self.assertTrue(np.isinf(dict(result.steps[0].scores)['b']))
        self.assertLess(result.steps[0].selected_score, result.baseline_score)
        self.assertEqual(result.steps[0].unsupported_rows, 0)

    def test_missing_reference_rows_keep_fixed_query_denominator_and_explicit_constant(self):
        kwargs = self.selector_inputs()
        kwargs['anchor_mask'] = np.zeros((2, 2), bool)
        kwargs['reference_anchor_counts'] = np.full((2, 2), np.nan)
        result = greedy_reference_panel(**kwargs, budget=1)
        self.assertEqual(result.selected_ids, ('a',))  # Exact-score ID tie break.
        self.assertEqual(result.nnls_calls, 0)
        self.assertEqual(result.steps[0].fallback_rows, 2)
        self.assertEqual(result.steps[0].selected_score, result.baseline_score)
        with self.assertRaisesRegex(ValueError, 'one fixed'):
            greedy_reference_panel(**{**kwargs, 'fallback_query_means': [[2.], [6.]]}, budget=1)

    def test_budgets_and_no_finite_candidate_are_explicit_failures(self):
        kwargs = self.selector_inputs()
        with self.assertRaises(CompletionBudgetExceeded):
            greedy_reference_panel(**kwargs, budget=1, max_nnls_calls=1)
        kwargs['reference_anchor_counts'] = np.zeros((2, 2))
        with self.assertRaisesRegex(ArithmeticError, 'No finite'):
            greedy_reference_panel(**kwargs, budget=1)
        with self.assertRaisesRegex(ValueError, 'Budget'):
            greedy_reference_panel(**self.selector_inputs(), budget=3)

    def test_nnls_solver_failure_is_not_replaced_by_fallback_or_a_zero(self):
        with patch('virtualst.method_construction_20261016.reference_completion.nnls',
                   side_effect=RuntimeError('constructed solver cap')):
            with self.assertRaisesRegex(RuntimeError, 'constructed solver cap'):
                greedy_reference_panel(**self.selector_inputs(), budget=1)

    def test_invalid_masks_ids_and_solver_parameters_fail_before_inference(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            complete_anchor_means(reference(), ('a', 'a'), [[1., 2.]], ('q',))
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            complete_anchor_means(reference(), ('a', 'b'), [[-1., 2.]], ('q',))
        with self.assertRaisesRegex(ValueError, 'rank_rtol'):
            reference_support(np.eye(2), np.eye(2), rank_rtol=-1)
        with self.assertRaisesRegex(ValueError, 'maxiter'):
            greedy_reference_panel(**self.selector_inputs(), budget=1, maxiter=0)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            greedy_reference_panel(**{**self.selector_inputs(), 'query_ids': ('a',)}, budget=1)


if __name__ == '__main__':
    unittest.main()
