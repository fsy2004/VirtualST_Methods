"""Constructed algebra/label-contract checks, not a scientific experiment."""
import inspect
import unittest

import numpy as np

from virtualst.method_construction_20261016.global_design import (
    MeanGeometry, UnsupportedQuery, assess_support, dictionary_query_support,
    direct_block_gain, query_criterion, select_next,
)


class GlobalDesignTests(unittest.TestCase):
    def test_global_shared_information_is_not_average_of_per_image_inverses(self):
        geometry = MeanGeometry(('a', 'q'), np.ones((2, 2)),
                                np.array([[[1.], [2.]], [[3.], [1.]]]),
                                np.array([.5, .5]), np.ones((2, 2), bool))
        info = geometry.information(('a',))
        target = geometry.query_target(('q',))
        self.assertAlmostEqual(query_criterion(info, target), .5)
        wrong_per_image = .5 * (4 / 1 + 1 / 9)
        self.assertGreater(abs(wrong_per_image - .5), 1)

    def test_whole_gene_block_matches_spd_woodbury(self):
        information = np.array([[2., .1, 0.], [.1, 3., .3], [0., .3, 1.]])
        target = np.array([[1., .2, 0.], [.2, 2., 0.], [0., 0., .7]])
        # Both rows belong to the SAME acquired gene at distinct H supports.
        block = np.array([[1., .7, .3], [.4, -.2, .9]])
        inverse = np.linalg.inv(information)
        expected = np.trace(np.linalg.solve(np.eye(2) + block @ inverse @ block.T,
                            block @ inverse @ target @ inverse @ block.T))
        actual = direct_block_gain(information, target, block.T @ block)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_new_nuisance_direction_invalidates_current_range_projection(self):
        information = np.diag([1., 0.])
        target = np.diag([1., 0.])
        addition = np.ones((2, 2))
        self.assertAlmostEqual(direct_block_gain(information, target, addition), 0., places=12)
        naive_current_range_gain = 1 - 1 / (1 + addition[0, 0])
        self.assertAlmostEqual(naive_current_range_gain, .5)

    def test_unsupported_queries_are_reported_without_a_ridge(self):
        info = np.diag([2., 0.])
        target = np.diag([0., 1.])
        report = assess_support(info, target)
        self.assertFalse(report.query_supported)
        self.assertEqual(report.rank, 1)
        with self.assertRaises(UnsupportedQuery):
            query_criterion(info, target)
        self.assertEqual(query_criterion(np.zeros((2, 2)), np.zeros((2, 2))), 0.)
        with self.assertRaises(ValueError):
            query_criterion(np.diag([1., -1.]), np.eye(2))

    def test_relative_rank_cutoff_cannot_erase_an_old_high_risk_direction(self):
        information = np.diag([2e-10, 1.])
        target = np.diag([1e-9, 1.])
        candidate_a = np.diag([0., 2.])
        candidate_b = np.diag([2e-10, 0.])
        exact_a = np.trace(target @ np.linalg.inv(information)) - np.trace(
            target @ np.linalg.inv(information + candidate_a))
        self.assertAlmostEqual(exact_a, 2 / 3)
        with self.assertRaisesRegex(ArithmeticError, 'old estimable direction'):
            direct_block_gain(information, target, candidate_a)
        self.assertAlmostEqual(direct_block_gain(information, target, candidate_b), 2.5)

    def test_large_finite_target_cannot_overflow_to_false_support(self):
        for target in [np.diag([1e308, 0.]), np.eye(3) * 7e307]:
            zero = np.zeros_like(target)
            report = assess_support(zero, target)
            self.assertFalse(report.query_supported)
            self.assertAlmostEqual(report.unsupported_query_fraction, 1.)
            with self.assertRaises(UnsupportedQuery):
                query_criterion(zero, target)
        target = np.diag([1e308, 0.])
        self.assertAlmostEqual(query_criterion(np.eye(2), target) / 1e308, 1.)
        self.assertTrue(np.isfinite(assess_support(np.eye(2) * 1e308, np.eye(2)).eigenvalues).all())

    def test_availability_removes_only_actual_labels_without_reweighting(self):
        jacobian = np.array([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
        geometry = MeanGeometry(('a', 'q'), np.ones((2, 2)), jacobian,
                                np.array([.25, .75]), np.array([[True, False], [False, False]]))
        np.testing.assert_allclose(geometry.information(('a',)), np.diag([.25, 0.]))
        # Q values are never read: the model target is defined on the whole H pool.
        np.testing.assert_allclose(geometry.query_target(('q',)), np.diag([.75, .25]))
        self.assertFalse(assess_support(geometry.information(('a',)),
                                       geometry.query_target(('q',))).query_supported)

    def test_monotone_whole_gene_acquisition_and_declared_budget(self):
        means = np.ones((1, 4))
        derivatives = np.array([[[1.], [2.], [2.], [3.]]])
        geometry = MeanGeometry(('seed', 'b', 'c', 'q'), means, derivatives,
                                np.ones(1), np.ones((1, 4), bool))
        first = select_next(geometry, ('seed',), ('seed', 'c', 'b'), ('q',), budget=3)
        self.assertEqual(first.selected, 'b')
        self.assertEqual(first.acquired_ids, ('seed', 'b'))
        second = select_next(geometry, first.acquired_ids, ('seed', 'b', 'c'), ('q',), budget=3)
        self.assertEqual(second.acquired_ids, ('seed', 'b', 'c'))
        with self.assertRaises(ValueError):
            select_next(geometry, second.acquired_ids, ('seed', 'b', 'c'), ('q',), budget=3)
        with self.assertRaises(ValueError):
            select_next(geometry, ('seed',), ('seed', 'q'), ('q',), budget=2)
        self.assertFalse(any('count' in p or 'label' in p for p in inspect.signature(select_next).parameters))

    def test_separable_shared_design_collapses_to_static_design(self):
        image = np.array([[2., .2], [.2, 1.]])
        molecular = np.array([[3., .1], [.1, 2.]])
        query = np.array([[1., .3], [.3, .8]])
        global_value = query_criterion(np.kron(image, molecular), np.kron(image, query))
        static_value = 2 * np.trace(query @ np.linalg.inv(molecular))
        self.assertAlmostEqual(global_value, static_value, places=12)

    def test_dictionary_support_is_separate_from_image_parameter_support(self):
        dictionary = np.array([[1., 0.], [0., 1.], [.4, .6]])
        self.assertTrue(dictionary_query_support(dictionary, (0, 1), (2,))['query_supported'])
        bad = dictionary_query_support(dictionary, (0,), (2,))
        self.assertFalse(bad['query_supported'])
        self.assertGreater(bad['relative_rowspace_residual'], .5)
        # Positivity does not remove this interior ambiguity.
        np.testing.assert_allclose(dictionary[[0]] @ np.array([2., 1.]),
                                   dictionary[[0]] @ np.array([2., 3.]))
        self.assertNotAlmostEqual(float(dictionary[2] @ np.array([2., 1.])),
                                  float(dictionary[2] @ np.array([2., 3.])))

    def test_geometry_copies_arrays_and_validates_information_contract(self):
        means = np.ones((1, 2))
        geometry = MeanGeometry(('a', 'q'), means, np.ones((1, 2, 1)),
                                np.ones(1), np.ones((1, 2), bool))
        means[:] = 99
        self.assertTrue(np.all(geometry.means == 1))
        with self.assertRaises(ValueError):
            geometry.means[0, 0] = 2
        with self.assertRaises(ValueError):
            MeanGeometry(('a', 'q'), np.ones((1, 2)), np.ones((1, 2, 1)),
                         np.array([2.]), np.ones((1, 2), bool))
        with self.assertRaises(ValueError):
            MeanGeometry(('a', 'q'), np.zeros((1, 2)), np.ones((1, 2, 1)),
                         np.ones(1), np.ones((1, 2), bool))


if __name__ == '__main__':
    unittest.main()
