"""One constructed bridge-to-acquisition-to-fresh-refit contract check."""
import unittest

import numpy as np

from virtualst.method_construction_20261016.global_design import MeanGeometry, select_next
from virtualst.method_construction_20261016.mean_bridge import MeanBridge, ReferenceMeanDictionary
from virtualst.method_construction_20261016.training import (
    ArmijoOptions, initialize_reference_head, refit_anchor_head,
)


class ReferenceDesignIntegration(unittest.TestCase):
    def test_shared_jacobians_acquire_one_gene_then_fresh_refit_without_query_labels(self):
        genes = ('a', 'b', 'c', 'd', 'q', 'r')
        reference = ReferenceMeanDictionary(
            np.array([[4., 1.], [1., 4.], [3., 2.], [2., 3.], [2., 1.], [1., 2.]]),
            genes, ('constructed-reference',), {'origin': 'hand specified, not scientific data'})
        x = np.array([[1., -1.], [1., 1.], [1., 0.]])
        weights = np.array([.25, .25, .5])
        seed = MeanBridge(reference, initialize_reference_head(2, 2, .9, intercept_index=0),
                          ('a', 'b'), 'constructed fit-only H pool')
        geometry = MeanGeometry(genes, seed.query_means(x, genes),
            seed.query_count_mean_gradients(x, genes), weights, np.ones((3, 6), bool))
        choice = select_next(geometry, ('a', 'b'), ('a', 'b', 'c', 'd'), ('q', 'r'), budget=3)
        self.assertEqual(len(choice.acquired_ids), 3)
        self.assertTrue(all(g not in ('q', 'r') for g in choice.acquired_ids))
        self.assertTrue(all(np.isfinite(score) for _, score in choice.scores))
        # Define ONLY revealed anchor labels; no q/r expression array is created.
        revealed = {'a': np.array([0., 1., 2.]), 'b': np.array([2., 0., 1.]),
                    choice.selected: np.array([1., 2., 0.])}
        labels = np.column_stack([revealed[g] for g in choice.acquired_ids])
        result = refit_anchor_head(reference, choice.acquired_ids, 'constructed fit-only H pool',
            x, labels, np.ones(labels.shape, bool), weights,
            reference_coefficient=.9, intercept_index=0,
            options=ArmijoOptions(max_accepted_steps=3))
        self.assertGreater(result.accepted_steps, 0)
        self.assertNotEqual(result.status, 'line_search_exhausted')
        np.testing.assert_array_equal(result.initial_head.W, seed.head.W)
        predicted = result.model.query_means(x, ('r', 'q'))
        self.assertEqual(predicted.shape, (3, 2))
        self.assertTrue(np.all(predicted > 0))
        np.testing.assert_allclose(predicted.sum(axis=0),
            reference.readout(result.model.coefficients(x).sum(axis=0, keepdims=True), ('r', 'q'))[0])


if __name__ == '__main__':
    unittest.main()
