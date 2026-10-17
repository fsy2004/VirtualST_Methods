"""Fit-boundary and failure behavior; no association optimizer fits here."""
import unittest
from unittest import mock
from dataclasses import replace
import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection
from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import InputAncestry
from virtualst.method_construction_20261016.h_only_arrangement_v001.kernel import prepare_overlap_kernel
from virtualst.method_construction_20261016.relative_moment_v001.scaler import fit_feature_scaler
from virtualst.method_construction_20261016.relative_moment_v001.learning import FitOptions, fit_association
from virtualst.method_construction_20261016.relative_moment_v001.contract import (
    ExpectedMomentSection, RawMomentSection, perturbed_oracle_margins, cross_fitted_margins)


def image(section='A', source='fit', values=None):
    return HOnlySection(support_ids=('i', 'j'), native_xy=np.array([[0, 0], [1, 0]]),
        gene_ids=('g', 'h'), features=np.array([[1., 0., 1.], [0., 1., 1.]]) if values is None else values,
        edges=np.array([[0, 1]]), feature_producer_id='constructed_H',
        input_identity='H:' + section, source_group=source, section_id=section, assay='invented_native')


class ScalerLearningChecks(unittest.TestCase):
    def test_full_H_and_zero_column_are_explicit(self):
        a = image(); s = fit_feature_scaler((a,), allowed_fit_sources=('fit',))
        np.testing.assert_array_equal(s.mean, [.5, .5, 1.])
        np.testing.assert_array_equal(s.scale, [.5, .5, 1.])
        self.assertEqual(s.descriptor_dim, 9)
        self.assertEqual(tuple(s.metadata['zero_scale_columns']), (2,))
        self.assertEqual(s.transform(a, prepare_overlap_kernel(a)).shape, (2, 9))
        self.assertEqual({x['modality'] for x in s.metadata['input_ancestry']}, {'h_only'})

    def test_held_H_excluded_and_schema_bound(self):
        a = image(); held = image('B', 'held', np.ones((2, 3)) * 999.)
        with self.assertRaises(ValueError):
            fit_feature_scaler((a, held), allowed_fit_sources=('fit',), held_sources=('held',))
        s = fit_feature_scaler((a,), allowed_fit_sources=('fit',), held_sources=('held',))
        np.testing.assert_array_equal(s.mean, [.5, .5, 1.])
        wrong = replace(held, feature_producer_id='foreign_producer')
        with self.assertRaises(ValueError):
            s.transform(wrong, prepare_overlap_kernel(wrong))

    def test_source_then_section_then_support_weights(self):
        a = image('A', 'one', np.zeros((2, 3)))
        b = image('B', 'one', np.ones((2, 3)) * 2.)
        c = image('C', 'two', np.ones((2, 3)) * 8.)
        s = fit_feature_scaler((a, b, c), allowed_fit_sources=('one', 'two'))
        np.testing.assert_allclose(s.mean, np.ones(3) * 4.5)

    def test_fixed_finite_options(self):
        self.assertEqual(FitOptions().max_steps, 300)
        for kwargs in ({'max_steps': 301}, {'max_seconds': 31}, {'penalty': .001},
                       {'learning_rate': .01}, {'width': 32}, {'rank': 4}, {'seed': 0}):
            with self.assertRaises(ValueError):
                FitOptions(**kwargs)

    def test_zero_information_stops_before_any_model_or_optimizer(self):
        a = image()
        ancestry = (InputAncestry(a.input_identity, 'fit'),
                    InputAncestry('invented_truth', 'fit', modality='training_truth'))
        record = ExpectedMomentSection(a, a.edges, np.zeros((1, 2, 2)), ancestry)
        margin = perturbed_oracle_margins(record, [[.5, .5]], [[.5, .5]],
                                         {'purpose': 'explicit_zero_information_failure_fixture'})
        s = fit_feature_scaler((a,), allowed_fit_sources=('fit',), evidence_kind='constructed_oracle')
        with mock.patch('torch.optim.AdamW', side_effect=AssertionError('No optimizer permitted')):
            fit = fit_association((record,), (margin,), scaler=s, allowed_fit_sources=('fit',))
        self.assertEqual(fit.status, 'ZERO_PRODUCT_INFORMATION_UNRESOLVED')
        self.assertEqual(fit.cost['initialized_models'], 0)
        self.assertEqual(fit.cost['AdamW_updates'], 0)
        with self.assertRaises(ValueError):
            fit.to_kernel(())

    def test_missing_full_table_stops_without_subset_or_optimizer(self):
        a = image()
        ancestry = (InputAncestry(a.input_identity, 'fit'),
                    InputAncestry('scored_truth', 'fit', modality='training_truth'))
        record = RawMomentSection(a, [[1., np.nan], [2., 3.]],
                                  np.array([[True, False], [True, True]]), a.edges, ancestry)
        margin = cross_fitted_margins(record, [[.5, .5]], [[.5, .5]],
            input_ancestry=(InputAncestry('complement_truth', 'fit', modality='training_truth'),),
            provenance={'fold_plan_identity': 'H_ID_only_test_plan', 'edge_fold_ids': ['f0'],
                'fold_receipts': [{'fold_id': 'f0', 'independence_statement': 'invented disjoint fields'}],
                'independence_kind': 'independent_fields'})
        s = fit_feature_scaler((a,), allowed_fit_sources=('fit',))
        with mock.patch('torch.optim.AdamW', side_effect=AssertionError('No optimizer permitted')):
            fit = fit_association((record,), (margin,), scaler=s,
                                  allowed_fit_sources=('fit',), evidence_kind='constructed')
        self.assertEqual(fit.status, 'MISSING_REQUIRED_TABLE_UNRESOLVED')
        self.assertEqual(fit.fit_info['original_declared_edges'], 1)
        self.assertEqual(fit.fit_info['missing_required_tables'], 1)
        self.assertIsNone(fit.network)


if __name__ == '__main__':
    unittest.main()
