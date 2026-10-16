"""Hand-specified query populations only; no scientific data or inference."""
import dataclasses
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.metrics import (
    EVALUATION_SOURCES, QueryPopulation, QueryValues, evaluate_five_arm_primary,
)


ARMS = ('mean', 'ridge', 'constant', 'local', 'reference')


def fixture(source_ids=('E1', 'F1', 'G2', 'H1'), target=None, predicted=None,
            eligible=None, availability=None):
    n = len(source_ids)
    ids, fingers = tuple(f's{i}' for i in range(n)), tuple(f'q{i}' for i in range(n))
    eligible = np.ones(n, bool) if eligible is None else np.asarray(eligible, bool)
    population = QueryPopulation(ids, fingers, tuple(source_ids), eligible,
        tuple('predeclared_geometry_eligible' if x else 'predeclared_geometry_exclusion' for x in eligible),
        'fixed-query-contract')
    target = np.arange(n, dtype=float) if target is None else np.asarray(target, float)
    predicted = target + 1 if predicted is None else np.asarray(predicted, float)
    available = np.ones(n, bool) if availability is None else np.asarray(availability, bool)
    truth = QueryValues(target, np.ones(n, bool), ids, fingers, population.query_contract_id)
    predictions = {arm: QueryValues(predicted, available, ids, fingers,
                                   population.query_contract_id) for arm in ARMS}
    return population, truth, predictions


def evaluate(population, truth, predictions):
    return evaluate_five_arm_primary(population, truth, predictions, arm_ids=ARMS)


class FixedQueryMetricsChecks(unittest.TestCase):
    def test_exact_source_decomposition_and_fixed_centered_pattern(self):
        sources = tuple(source for source in EVALUATION_SOURCES for _ in range(3))
        truth = np.tile([1., 2., 4.], 4)
        predicted = np.tile([2., 5., 4.], 4)
        result = evaluate(*fixture(sources, truth, predicted))
        self.assertTrue(result.available)
        row = result.arm('ridge').sources[0]
        self.assertAlmostEqual(row.mse, 10/3)
        self.assertAlmostEqual(row.mean_error, 4/3)
        self.assertAlmostEqual(row.offset_mse, 16/9)
        self.assertAlmostEqual(row.centered_mse, 14/9)
        expected = np.mean(((predicted[:3]-predicted[:3].mean()) -
                            (truth[:3]-truth[:3].mean()))**2)
        self.assertAlmostEqual(row.pattern_mse, expected)
        self.assertAlmostEqual(row.pattern_correlation, np.corrcoef(predicted[:3], truth[:3])[0,1])
        arm = result.arm('ridge')
        self.assertAlmostEqual(arm.primary_mse, arm.primary_offset_mse + arm.primary_centered_mse)

    def test_all_four_sources_have_equal_weight_despite_unequal_query_counts(self):
        sources = ('E1',) + ('F1',)*2 + ('G2',)*3 + ('H1',)*4
        error = np.repeat([1., 2., 3., 4.], [1, 2, 3, 4])
        result = evaluate(*fixture(sources, np.zeros(10), error))
        self.assertEqual(result.arm('mean').primary_mse, (1+4+9+16)/4)
        self.assertNotEqual(result.arm('mean').primary_mse, np.mean(error**2))
        self.assertEqual(tuple(c.eligible_queries for c in result.source_counts), (1,2,3,4))
        self.assertEqual(result.fitting_sources, ('B1','C1','D1'))
        self.assertEqual(result.unavailable_coverage_sources, ('A1',))
        self.assertFalse(result.eight_case_complete)
        self.assertFalse(result.source_independence_claim)

    def test_missing_eligible_prediction_invalidates_whole_five_arm_primary(self):
        population, truth, predictions = fixture()
        predictions['ridge'] = dataclasses.replace(predictions['ridge'],
            values=np.array([np.nan, 2., 3., 4.]), available=np.array([False,True,True,True]))
        result = evaluate(population, truth, predictions)
        self.assertFalse(result.available)
        self.assertTrue(all(a.primary_mse is None for a in result.arms))
        self.assertIn('unavailable_query:E1:ridge:s0', result.reasons)
        self.assertEqual(result.source_counts[0].available_eligible_predictions[1], ('ridge',0))
        self.assertTrue(all(a.sources[0].n_used == 0 for a in result.arms))

    def test_missing_target_and_entire_source_never_produce_three_source_average(self):
        population, truth, predictions = fixture()
        missing = dataclasses.replace(truth, values=np.array([0.,np.nan,2.,3.]),
            available=np.array([True,False,True,True]))
        self.assertFalse(evaluate(population, missing, predictions).available)
        result = evaluate(*fixture(('E1','F1','G2')))
        self.assertFalse(result.available)
        self.assertIn('no_eligible_queries:H1', result.reasons)
        self.assertIsNone(result.arm('ridge').primary_mse)
        self.assertEqual(len(result.arm('ridge').sources), 4)

    def test_noneligible_missing_query_remains_explicit_and_not_a_valid_zero_row(self):
        sources = ('E1','E1','F1','G2','H1')
        population, truth, predictions = fixture(sources, eligible=[True,False,True,True,True],
            availability=[True,False,True,True,True])
        truth = dataclasses.replace(truth, values=np.array([0.,np.nan,2.,3.,4.]),
            available=np.array([True,False,True,True,True]))
        result = evaluate(population, truth, predictions)
        self.assertTrue(result.available)
        self.assertFalse(result.eligibility_ledger[1].eligible)
        self.assertEqual(result.eligibility_ledger[1].reason, 'predeclared_geometry_exclusion')
        self.assertEqual(result.source_counts[0].declared_queries, 2)
        self.assertEqual(result.source_counts[0].eligible_queries, 1)
        self.assertEqual(result.arm('mean').sources[0].n_used, 1)

    def test_raw_negative_predictions_are_preserved_without_clipping_or_zero_imputation(self):
        result = evaluate(*fixture(target=np.ones(4), predicted=-np.ones(4)))
        self.assertEqual(result.arm('ridge').primary_mse, 4.)
        self.assertEqual(result.arm('ridge').sources[0].mean_prediction, -1.)
        self.assertEqual(result.output_policy, 'raw_unclipped')
        self.assertEqual(result.policy, 'DRAFT_source_equal_query_mse_v001')

    def test_external_nonnegative_projection_does_not_increase_any_arm_mse(self):
        sources = tuple(source for source in EVALUATION_SOURCES for _ in range(2))
        population, truth, predictions = fixture(sources, np.tile([0., 2.], 4))
        base = np.array([-1.,3.,-2.,1.,-3.,4.,-4.,2.])
        predictions = {arm: dataclasses.replace(predictions[arm], values=base + .1*i)
                       for i, arm in enumerate(ARMS)}
        raw = evaluate(population, truth, predictions)
        projected = {arm: dataclasses.replace(data, values=np.maximum(0., data.values))
                     for arm, data in predictions.items()}
        result = evaluate_five_arm_primary(population, truth, projected, arm_ids=ARMS,
                                          prediction_policy='nonnegative_projection')
        self.assertEqual(result.output_policy, 'nonnegative_projection')
        self.assertEqual(result.policy, raw.policy)
        for arm in ARMS:
            self.assertLessEqual(result.arm(arm).primary_mse, raw.arm(arm).primary_mse)
            for clipped_row, raw_row in zip(result.arm(arm).sources, raw.arm(arm).sources):
                self.assertLessEqual(clipped_row.mse, raw_row.mse)
        # The metric neither transforms targets nor modifies the raw diagnostics.
        np.testing.assert_array_equal(truth.values, np.tile([0., 2.], 4))
        np.testing.assert_array_equal(predictions['mean'].values, base)

    def test_claimed_projection_rejects_negative_eligible_input_and_unknown_policy(self):
        population, truth, predictions = fixture(target=np.ones(4), predicted=-np.ones(4))
        with self.assertRaisesRegex(ValueError, 'declared nonnegative'):
            evaluate_five_arm_primary(population, truth, predictions, arm_ids=ARMS,
                                      prediction_policy='nonnegative_projection')
        predictions = {arm: dataclasses.replace(data, values=np.zeros(4))
                       for arm, data in predictions.items()}
        negative_target = dataclasses.replace(truth, values=np.array([-1.,1.,1.,1.]))
        with self.assertRaisesRegex(ValueError, 'targets violates'):
            evaluate_five_arm_primary(population, negative_target, predictions, arm_ids=ARMS,
                                      prediction_policy='nonnegative_projection')
        with self.assertRaisesRegex(ValueError, 'Unknown prediction'):
            evaluate_five_arm_primary(population, truth, predictions, arm_ids=ARMS,
                                      prediction_policy='implicit_clipping')

    def test_constant_variance_correlation_is_none_and_pattern_offset_is_separate(self):
        sources = tuple(source for source in EVALUATION_SOURCES for _ in range(2))
        result = evaluate(*fixture(sources, np.ones(8), np.full(8, 3.)))
        row = result.arm('mean').sources[0]
        self.assertEqual(row.offset_mse, 4.)
        self.assertEqual(row.pattern_mse, 0.)
        self.assertIsNone(row.pattern_correlation)
        self.assertEqual(row.correlation_reason, 'constant_prediction_and_target')

    def test_target_or_arm_identity_mismatch_and_wrong_granularity_fail(self):
        population, truth, predictions = fixture()
        for changed in [dataclasses.replace(truth, sample_ids=tuple(reversed(truth.sample_ids))),
                        dataclasses.replace(truth, instance_query_fingerprints=('other',)+truth.instance_query_fingerprints[1:]),
                        dataclasses.replace(truth, query_contract_id='other')]:
            with self.assertRaisesRegex(ValueError, 'exact ordered'):
                evaluate(population, changed, predictions)
        predictions['local'] = dataclasses.replace(predictions['local'], sample_ids=tuple(reversed(truth.sample_ids)))
        with self.assertRaisesRegex(ValueError, 'exact ordered'):
            evaluate(population, truth, predictions)
        with self.assertRaisesRegex(ValueError, 'query risk'):
            dataclasses.replace(population, granularity='edge')

    def test_strict_masks_five_arm_set_and_array_immutability(self):
        population, truth, predictions = fixture()
        with self.assertRaisesRegex(ValueError, 'boolean'):
            dataclasses.replace(truth, available=np.ones(4, int))
        with self.assertRaisesRegex(ValueError, 'five'):
            evaluate(population, truth, {k:v for k,v in predictions.items() if k != 'ridge'})
        with self.assertRaises(ValueError):
            truth.values.setflags(write=True)


if __name__ == '__main__':
    unittest.main()
