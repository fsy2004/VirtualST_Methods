"""Invented native-section contract and raw oriented-product checks."""
from dataclasses import fields, replace
import unittest

import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import (
    HOnlySection, InputAncestry, Quartet, TrainingSection, validate_training_sections)


def image(*, source='fitA', name='section1', **changes):
    values = dict(support_ids=('spotA', 'spotB', 'isolated'), native_xy=np.asarray([[0, 0], [0, 1], [3, 3]]),
        gene_ids=('G', 'H', 'J'), features=np.arange(12).reshape(3, 4) / 7,
        edges=np.asarray([[1, 0]]), feature_producer_id='invented-encoder-D4',
        input_identity='invented-H:' + source + ':' + name, source_group=source, section_id=name,
        assay='invented-native-spot-assay')
    values.update(changes)
    return HOnlySection(**values)


def training(*, context=None, counts=None, observed=None, quartets=None):
    context = image() if context is None else context
    counts = np.asarray([[2., 3., 0.], [5., 7., 0.], [0., 0., 0.]]) if counts is None else counts
    observed = np.ones((3, 3), dtype=bool) if observed is None else observed
    quartets = (Quartet('spotA', 'spotB', 'G', 'H'),) if quartets is None else quartets
    ancestry = (InputAncestry(context.input_identity, context.source_group),
                InputAncestry('invented-RNA:' + context.source_group + ':' + context.section_id,
                              context.source_group, modality='training_truth'))
    return TrainingSection(context, counts, observed, quartets, ancestry)


class ArrangementContractChecks(unittest.TestCase):
    def test_raw_count_unit_metadata_rejects_normalized_or_log_transformed_products(self):
        record = training()
        self.assertEqual(record.count_units, 'raw_native_integer_counts')
        self.assertEqual(record.count_transform, 'none')
        for changes in ({'count_units': 'normalized_counts'}, {'count_units': 'CPM'},
                        {'count_units': 'TPM'}, {'count_transform': 'log1p'},
                        {'count_transform': 'normalized'}, {'counts': record.counts + .25}):
            with self.assertRaises(ValueError):
                replace(record, **changes)
        # Equality checks never round/floor the caller's entries into counts.
        values = record.counts.copy() + .25; before = values.copy()
        with self.assertRaises(ValueError):
            replace(record, counts=values)
        np.testing.assert_array_equal(values, before)
        object.__setattr__(record, 'count_units', 'normalized_counts')
        with self.assertRaises(ValueError):
            record.products()

    def test_oriented_ids_distinct_and_products_swap_complementarily(self):
        quads = (Quartet('spotA', 'spotB', 'G', 'H'), Quartet('spotB', 'spotA', 'G', 'H'),
                 Quartet('spotA', 'spotB', 'H', 'G'), Quartet('spotB', 'spotA', 'H', 'G'))
        record = training(quartets=quads)
        np.testing.assert_array_equal(record.quartet_indices, [[0, 1, 0, 1], [1, 0, 0, 1],
                                                               [0, 1, 1, 0], [1, 0, 1, 0]])
        A, B = record.products()
        np.testing.assert_array_equal(A, [14, 15, 15, 14]); np.testing.assert_array_equal(B, [15, 14, 14, 15])
        self.assertEqual(quads[0].location_ids, ('spotA', 'spotB')); self.assertEqual(quads[0].gene_ids, ('G', 'H'))
        self.assertEqual(len({q.identity for q in quads}), 4)
        for args in (('spotA', 'spotA', 'G', 'H'), ('spotA', 'spotB', 'G', 'G'),
                     (' spotA', 'spotB', 'G', 'H')):
            with self.assertRaises(ValueError):
                Quartet(*args)

    def test_shared_four_cell_mask_keeps_zero_information_and_unknowns(self):
        quads = (Quartet('spotA', 'spotB', 'G', 'H'), Quartet('spotA', 'spotB', 'G', 'J'))
        record = training(quartets=quads)
        np.testing.assert_array_equal(record.eligible, [True, True])
        np.testing.assert_array_equal(record.products()[0], [14, 0])
        np.testing.assert_array_equal(record.products()[1], [15, 0])
        for row, col in ((0, 0), (1, 1), (0, 1), (1, 0)):
            counts, observed = record.counts.copy(), record.observed.copy()
            counts[row, col] = np.nan; observed[row, col] = False
            masked = replace(record, counts=counts, observed=observed)
            self.assertFalse(masked.eligible[0]); self.assertTrue(np.isnan(masked.products()[0][0]))
            self.assertTrue(np.isnan(masked.counts[row, col])); self.assertEqual(len(masked.quartets), 2)
            with self.assertRaises(ValueError):
                replace(masked, observed=record.observed)

    def test_no_eligible_and_empty_quartet_sections_remain_in_fitting_bank(self):
        missing = training(counts=np.full((3, 3), np.nan), observed=np.zeros((3, 3), dtype=bool))
        empty = training(context=image(name='empty'), quartets=())
        other = training(context=image(source='fitB', name='other'))
        records = validate_training_sections((other, empty, missing), allowed_fit_sources=('fitA', 'fitB'),
                                             held_sources=('heldE',), evidence_kind='constructed')
        self.assertEqual(len(records), 3)
        self.assertEqual(missing.n_eligible, 0); self.assertEqual(empty.n_eligible, 0)
        self.assertTrue(np.isnan(missing.products()[0]).all()); self.assertEqual(empty.products()[0].shape, (0,))
        self.assertEqual(missing.image.patient_id, None); self.assertNotEqual(missing.source_group, missing.image.patient_id)

    def test_countfree_h_only_input_copies_arrays_and_binding_rejects_replacement(self):
        raw = np.arange(12.).reshape(3, 4); section = image(features=raw)
        raw[:] = 999
        self.assertFalse(np.all(section.features == 999))
        field_names = {f.name for f in fields(section)}
        self.assertTrue({'counts', 'observed', 'provider', 'labels'}.isdisjoint(field_names))
        for value in (section.features, section.edges, section.native_xy):
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        object.__setattr__(section, 'features', section.features.copy())
        with self.assertRaises(ValueError):
            section.validate_binding()

    def test_graph_native_schema_errors_and_canonical_undirected_order(self):
        section = image(edges=np.asarray([[2, 1], [1, 0]]))
        np.testing.assert_array_equal(section.edges, [[0, 1], [1, 2]])
        for changed in ({'edges': np.asarray([[0, 1], [1, 0]])}, {'edges': np.asarray([[1, 1]])},
                        {'edges': np.asarray([[0, 3]])}, {'edges': np.asarray([[0., 1.]])},
                        {'native_xy': np.asarray([[0, 0], [0, 0], [3, 3]])},
                        {'features': np.full((3, 4), np.inf)}, {'rna_blind': False},
                        {'gene_ids': ('G', 'G')}, {'patient_id': ' '}, {'support_ids': ('spotA', 'spotA', 'spotC')}):
            with self.assertRaises(ValueError):
                image(**changed)
        self.assertEqual(image(edges=()).edges.shape, (0, 2))

    def test_missing_native_or_gene_ids_and_malformed_counts_hard_fail(self):
        record = training()
        for changes in ({'counts': record.counts + .5}, {'counts': record.counts.astype(complex)},
                        {'counts': -np.ones((3, 3))}, {'counts': np.full((3, 3), np.inf)},
                        {'counts': record.counts[:2]}, {'observed': np.ones((3, 3), dtype=int)},
                        {'quartets': (Quartet('spotA', 'unknown', 'G', 'H'),)},
                        {'quartets': (Quartet('spotA', 'spotB', 'G', 'unknown'),)},
                        {'quartets': record.quartets * 2}, {'role': 'held'}):
            with self.assertRaises(ValueError):
                replace(record, **changes)

    def test_source_boundary_common_schema_and_exact_ancestry(self):
        record = training(); common = dict(allowed_fit_sources=('fitA',), held_sources=('heldE',), evidence_kind='constructed')
        for records, opts in (((record, record), common), ((record,), dict(common, held_sources=('fitA',))),
                              ((record,), dict(common, allowed_fit_sources=('fitA', 'fitB')))):
            with self.assertRaises(ValueError):
                validate_training_sections(records, **opts)
        for changes in ({'gene_ids': ('H', 'G', 'J')}, {'feature_producer_id': 'other'},
                        {'features': np.zeros((3, 5))}, {'assay': 'other-assay'}, {'graph_rule': 'other-rule'}):
            other = training(context=image(name='other', **changes))
            with self.assertRaises(ValueError):
                validate_training_sections((record, other), **common)
        for ancestry in (record.input_ancestry[:1],
                         (InputAncestry('wrong-H', 'fitA'), record.input_ancestry[1]),
                         (InputAncestry(record.image.input_identity, 'heldE'), record.input_ancestry[1])):
            with self.assertRaises(ValueError):
                replace(record, input_ancestry=ancestry)
        with self.assertRaises(ValueError):
            InputAncestry('RNA', 'fitA', role='held', modality='training_truth')

    def test_native_row_permutation_preserves_id_bound_products(self):
        record = training(); perm = np.asarray([2, 0, 1]); reverse = np.argsort(perm)
        section = replace(record.image, support_ids=tuple(record.image.support_ids[i] for i in perm),
            native_xy=record.image.native_xy[perm], features=record.image.features[perm],
            edges=reverse[record.image.edges])
        changed = replace(record, image=section, counts=record.counts[perm], observed=record.observed[perm])
        np.testing.assert_array_equal(record.products(), changed.products())
        for value in (record.counts, record.observed, record.eligible, record.quartet_indices, *record.products()):
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        object.__setattr__(changed, 'observed', changed.observed.copy())
        with self.assertRaises(ValueError):
            changed.products()


if __name__ == '__main__':
    unittest.main()
