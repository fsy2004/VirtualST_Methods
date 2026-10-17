"""Invented full-catalogue geometry, predeclared bank and exact ROI weights."""
from dataclasses import replace
import unittest

import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.geometry import (
    GENE_PAIRS, GRAPH_RULE, SIX_GENE_IDS, compile_section_design, native_cardinal_edges)


def section(points=((2, 0), (10, 0), (3, 0), (4, 0), (10, 1), (11, 1), (20, 20)), permutation=None):
    xy = np.asarray(points, dtype=np.int64)
    H = np.arange(len(xy) * 768, dtype=float).reshape(len(xy), 768) / 17
    if permutation is not None:
        xy, H = xy[permutation], H[permutation]
    return HOnlySection(support_ids=tuple(f'{x}x{y}' for x, y in xy), native_xy=xy,
        gene_ids=SIX_GENE_IDS, features=H, edges=native_cardinal_edges(xy),
        feature_producer_id='invented-full768', input_identity='invented-H', source_group='invented-source',
        section_id='B1', assay='invented-native', graph_rule=GRAPH_RULE)


def design(image, supports=None, genes=SIX_GENE_IDS):
    return compile_section_design(image, case_id='B1', coverage_support_ids=image.support_ids if supports is None else supports,
                                   coverage_gene_ids=genes)


class ArrangementGeometryChecks(unittest.TestCase):
    def test_all_occupied_statuses_full_section_graph_and_only_available_ledger(self):
        image = section(); result = design(image)
        self.assertEqual([r.tile_key for r in result.rois], [(0, 0), (1, 0), (2, 0), (5, 5)])
        self.assertEqual([r.status for r in result.rois], ['AVAILABLE', 'EDGE_EMPTY', 'AVAILABLE', 'EDGE_EMPTY'])
        self.assertEqual(result.coverage['n_occupied'], 4); self.assertEqual(result.coverage['n_available'], 2)
        self.assertEqual(len(result.quartets), 45); self.assertEqual(len(result.roi_metadata), 2)
        self.assertEqual([r.n_edges for r in result.rois], [1, 0, 2, 0])
        self.assertTrue(any(set(pair) == {image.support_ids.index('3x0'), image.support_ids.index('4x0')} for pair in image.edges))
        self.assertFalse(any({q.i, q.j} == {'3x0', '4x0'} for q in result.quartets))
        self.assertEqual(result.roi_metadata[0]['n_declared_quartets'], 15)
        np.testing.assert_allclose(result.quartet_weights[:15], 1 / 30)
        np.testing.assert_allclose(result.quartet_weights[15:], 1 / 60)
        self.assertAlmostEqual(result.quartet_weights.sum(), 1.)

    def test_all_fifteen_gene_pairs_and_numeric_native_orientation(self):
        image = section(); result = design(image)
        self.assertEqual(tuple((q.g, q.h) for q in result.quartets[:15]), GENE_PAIRS)
        self.assertEqual(len(GENE_PAIRS), 15)
        for q in result.quartets:
            a, b = tuple(map(int, q.i.split('x'))), tuple(map(int, q.j.split('x')))
            self.assertLess(a, b); self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
        self.assertEqual(result.quartets[0].location_ids, ('2x0', '3x0'))

    def test_gene_unavailability_missing_rows_and_later_mask_independent_geometry(self):
        image = section(); missing = design(image, supports=tuple(s for s in image.support_ids if s != '10x1'))
        self.assertEqual(missing.coverage['n_available'], 1)
        self.assertEqual(missing.rois[2].status, 'UNAVAILABLE_COUNT_ROWS')
        self.assertEqual(len(missing.rois), 4); self.assertEqual(len(missing.quartets), 15)
        self.assertAlmostEqual(missing.quartet_weights.sum(), 1.)
        unavailable = design(image, genes=tuple(g for g in SIX_GENE_IDS if g != 'CD3E'))
        self.assertTrue(all(r.status == 'UNAVAILABLE_GENE_COVERAGE' for r in unavailable.rois))
        self.assertEqual(len(unavailable.quartets), 0); self.assertEqual(unavailable.quartet_weights.size, 0)
        self.assertEqual(unavailable.roi_metadata, ())

    def test_row_permutation_preserves_native_query_orientation_weights_and_status(self):
        original = design(section()); changed = design(section(permutation=np.asarray([6, 4, 2, 0, 5, 3, 1])))
        self.assertEqual(original.quartets, changed.quartets)
        np.testing.assert_array_equal(original.quartet_weights, changed.quartet_weights)
        self.assertEqual([r.status for r in original.rois], [r.status for r in changed.rois])
        for values in (original.quartet_weights, original.rois[0].edge_indices):
            with self.assertRaises(ValueError):
                values.setflags(write=True)

    def test_graph_and_geometry_replacement_are_rejected(self):
        image = section()
        with self.assertRaises(ValueError):
            design(replace(image, edges=image.edges[:-1]))
        result = design(image)
        object.__setattr__(result.rois[0], 'quartet_indices', ())
        with self.assertRaises(ValueError):
            result.validate_binding()


if __name__ == '__main__':
    unittest.main()
