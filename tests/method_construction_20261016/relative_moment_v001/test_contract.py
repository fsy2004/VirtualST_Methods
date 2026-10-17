"""Invented full-mark observations, typed oracles and bounded archives."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import array_hash, digest
from virtualst.method_construction_20261016.relative_moment_v001.contract import (
    RawMomentSection, ExpectedMomentSection, FixedBalancedProgram, FrozenMargins,
    oracle_margins, perturbed_oracle_margins, _write_archive, _read_archive)


def image(name='invented', *, source='fitA', **changes):
    values = dict(support_ids=('i', 'j', 'zero'), native_xy=np.array([[0, 0], [0, 1], [1, 1]]),
        gene_ids=('G', 'H', 'J'), features=np.array([[1., 0.], [0., 1.], [0., 0.]]),
        edges=np.array([[0, 1], [1, 2]]), feature_producer_id='invented-role-descriptor',
        input_identity='H:' + name, source_group=source, section_id=name, assay='invented-native-assay')
    values.update(changes)
    return HOnlySection(**values)


def ancestry(context):
    return (InputAncestry(context.input_identity, context.source_group),
        InputAncestry('RNA:' + context.section_id, context.source_group, modality='training_truth'))


def raw(context=None, **changes):
    context = image() if context is None else context
    values = dict(image=context, counts=np.array([[2, 3, 0], [5, 7, 0], [0, 0, 0]]),
        observed=np.ones((3, 3), dtype=bool), edge_pairs=context.edges, input_ancestry=ancestry(context))
    values.update(changes)
    return RawMomentSection(**values)


class FullMomentContractChecks(unittest.TestCase):
    def test_full_g_by_g_keeps_diagonal_zero_mass_and_transpose(self):
        record = raw()
        np.testing.assert_array_equal(record.tables[0], [[10, 14, 0], [15, 21, 0], [0, 0, 0]])
        np.testing.assert_array_equal(record.tables[1], np.zeros((3, 3)))
        np.testing.assert_array_equal(record.eligible, [True, True])
        reverse = raw(edge_pairs=np.array([[1, 0], [2, 1]]))
        np.testing.assert_array_equal(reverse.tables, record.tables.transpose(0, 2, 1))
        self.assertEqual(record.edge_ids, (('i', 'j'), ('j', 'zero')))
        self.assertEqual(float(record.tables[0].sum()), 5 * 12)

    def test_missing_whole_table_remains_nan_and_never_becomes_zero(self):
        record = raw(); counts, mask = record.counts.copy(), record.observed.copy()
        counts[0, 2] = np.nan; mask[0, 2] = False
        missing = replace(record, counts=counts, observed=mask)
        np.testing.assert_array_equal(missing.eligible, [False, True])
        self.assertTrue(np.isnan(missing.tables[0]).all())
        self.assertTrue(np.isnan(missing.counts[0, 2]))
        self.assertEqual(len(missing.tables), 2)
        with self.assertRaises(ValueError):
            replace(missing, observed=np.ones((3, 3), dtype=bool))

    def test_native_edges_and_untransformed_exact_count_boundary(self):
        record = raw()
        for changes in ({'edge_pairs': np.array([[0, 2]])}, {'edge_pairs': np.array([[0, 1], [1, 0]])},
                        {'edge_pairs': np.array([[0., 1.]])}, {'edge_pairs': np.array([[0, 0]])},
                        {'counts': record.counts + .1}, {'counts': -np.ones((3, 3))},
                        {'counts': np.ones((3, 3), dtype=complex)}, {'observed': np.ones((3, 3), dtype=int)},
                        {'counts': np.full((3, 3), np.inf)}, {'role': 'held'}):
            with self.assertRaises(ValueError):
                raw(**changes)
        large = raw(counts=np.array([[2**40, 0, 0], [2**40, 0, 0], [0, 0, 0]], dtype=np.int64))
        self.assertEqual(large.tables[0, 0, 0], float(2**80))

    def test_immutable_arrays_and_replacement_binding(self):
        record = raw()
        for value in (record.counts, record.observed, record.edge_pairs, record.tables, record.eligible):
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        object.__setattr__(record, 'counts', record.counts.copy())
        with self.assertRaises(ValueError):
            record.validate_binding()

    def test_expected_type_is_distinct_and_true_oracle_binds_exact_table(self):
        record = raw(); table = np.full((2, 3, 3), 4.2)
        expected = ExpectedMomentSection(record.image, record.edge_pairs, table, record.input_ancestry)
        margin = oracle_margins(expected)
        np.testing.assert_allclose(margin.row, np.full((2, 3), 1/3))
        margin.validate_for(expected)
        changed = replace(expected, tables=table * np.arange(1, 10).reshape(1, 3, 3))
        for other in (record, changed):
            with self.assertRaises(ValueError):
                margin.validate_for(other)
        with self.assertRaises(TypeError):
            oracle_margins(record)
        with self.assertRaises(ValueError):
            oracle_margins(replace(expected, tables=np.zeros((2, 3, 3))))

    def test_explicit_perturbation_requires_expected_type_and_provenance(self):
        record = raw(); expected = ExpectedMomentSection(record.image, record.edge_pairs,
            np.ones((2, 3, 3)), record.input_ancestry)
        row = np.array([[.6, .3, .1], [.5, .4, .1]])
        margin = perturbed_oracle_margins(expected, row, row, {'condition': 'fixed-invented-perturbation'})
        self.assertFalse(margin.provenance['is_true_margin_oracle'])
        self.assertTrue(margin.provenance['not_cross_fitted'])
        for candidate, provenance in ((record, {'condition': 'wrong-type'}), (expected, {})):
            with self.assertRaises((TypeError, ValueError)):
                perturbed_oracle_margins(candidate, row, row, provenance)
        with self.assertRaises(ValueError):
            perturbed_oracle_margins(expected, row * 2, row, {'condition': 'invalid'})

    def test_fixed_program_alignment_sum_zero_and_binding(self):
        p = FixedBalancedProgram(('G', 'H'), np.array([1., -1.]), 'predeclared')
        p.validate_binding()
        with self.assertRaises(ValueError):
            FixedBalancedProgram(('G', 'H'), np.array([1., -.5]), 'bad')
        object.__setattr__(p, 'weights', np.array([1., -1.]))
        with self.assertRaises(ValueError):
            p.validate_binding()

    def test_no_pickle_roundtrip_and_integrity_fail_closed(self):
        record = raw(); expected = ExpectedMomentSection(record.image, record.edge_pairs,
            np.ones((2, 3, 3)), record.input_ancestry)
        margin = oracle_margins(expected)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'margins'; margin.save(folder)
            loaded = FrozenMargins.load(folder)
            self.assertEqual(margin.identity, loaded.identity); loaded.validate_for(expected)
            np.testing.assert_array_equal(margin.row, loaded.row)
            archive = folder / 'margins.npz'
            data = bytearray(archive.read_bytes()); data[-1] ^= 1; archive.write_bytes(data)
            with self.assertRaises(ValueError):
                FrozenMargins.load(folder)

    def test_archive_preallocation_dtype_member_shape_and_hash_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'state.npz'; a = np.arange(6., dtype=np.float64).reshape(2, 3)
            specs = _write_archive(path, {'state': a})
            np.testing.assert_array_equal(_read_archive(path, specs)['state'], a)
            for bad in ({'state': {'shape': [2**30, 3], 'dtype': '<f8', 'hash': '0'*64}},
                        {'state': {'shape': [2, 3], 'dtype': '<i8', 'hash': '0'*64}},
                        {'other': specs['state']}):
                with patch('numpy.load', side_effect=AssertionError('must reject before numerical load')):
                    with self.assertRaises(ValueError):
                        _read_archive(path, bad)
            wrong = {'state': dict(specs['state'], hash='0'*64)}
            with self.assertRaises(ValueError):
                _read_archive(path, wrong)
            for dtype in (np.float32, object):
                with self.assertRaises(ValueError):
                    _write_archive(Path(tmp) / f'{dtype.__name__}.npz', {'state': a.astype(dtype)})
            # An untrusted archive cannot hide an object array behind safe metadata.
            evil = Path(tmp) / 'evil.npz'; np.savez(evil, state=np.array([object()], dtype=object))
            with patch('numpy.load', side_effect=AssertionError('must reject object header first')):
                with self.assertRaises(ValueError):
                    _read_archive(evil, {'state': {'shape': [1], 'dtype': '<f8', 'hash': '0'*64}})


if __name__ == '__main__':
    unittest.main()
