"""Actual-format invented disk fixtures behind the distinct new release only."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_release import make_fixture, rewrite_config, barrier_payloads
from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import TrainingSection
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import release
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import real_adapter as adapter

WORK = release.WORK_ROOT / 'adapter' / 'fixturetests'


def fixture(root, *, missing=False, invalid_count=False, malformed_feature=False, partial_metadata=False):
    path, _, data = make_fixture(root)
    # Retain native feature order independently of selection/count order, with
    # one isolated H-only support whose missing RNA must remain unknown.
    ids = np.asarray(['1x0', '3x3', '0x0']); grid = np.asarray([[1, 0], [3, 3], [0, 0]], dtype=np.int64)
    pixel = grid.astype(float) + [10, 20]
    for case, spec in data['cases'].items():
        feature = root / spec['features']['path']
        arrays = {'embeddings': np.arange(3 * 768, dtype=np.float32).reshape(3, 768),
                  'spot_ids': ids, 'grid_xy': grid, 'pixel_xy': pixel}
        if malformed_feature and case == 'H1':
            arrays['embeddings'] = np.zeros((3, 767), dtype=np.float32)
        with feature.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        spec['features'] = release.file_pin(feature, root=root) | {'n_support': 3, 'width': 768}
        selection = root / spec['selection']['path']
        selection.write_text('x\ty\tpixel_x\tpixel_y\n0\t0\t10\t20\n1\t0\t11\t20\n3\t3\t13\t23\n', encoding='utf-8')
        spec['selection'] = release.file_pin(selection, root=root)
        if case == 'A1':
            continue
        # Reversed full gene columns prove literal original-six reordering.
        stored_genes = tuple(reversed(release.SIX_GENE_IDS)) + ('UNREQUESTED',)
        row0 = ['6', '5', '4', '3', '2', '0', 'UNPARSED_EXTRA_GENE']
        row1 = ['7', '6', '5', '4', '3', '2', 'UNPARSED_EXTRA_GENE']
        if missing and case == 'E1':
            row0[2] = 'NA'  # CD3E gap inside a predeclared AVAILABLE query.
        if invalid_count and case == 'B1':
            row0[0] = '0.5'
        text = 'spot\t' + '\t'.join(stored_genes) + '\n0x0\t' + '\t'.join(row0) + '\n1x0\t' + '\t'.join(row1) + '\n'
        if partial_metadata and case == 'C1':
            text = 'spot\t' + '\t'.join(stored_genes) + '\n1x0\t' + '\t'.join(row1) + '\n'
            spec['coverage']['support_ids'] = ['1x0']
        count = root / spec['counts']['path']; count.write_bytes(gzip.compress(text.encode(), mtime=0))
        spec['counts'] = release.file_pin(count, root=root) | {'header_columns': len(stored_genes),
            'ordered_gene_ids_sha256': sha256(json.dumps(stored_genes, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()}
    return path, rewrite_config(path, data), data


class ArrangementActualFormatChecks(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=WORK); self.root = Path(self.temporary.name)

    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to(WORK.resolve()))
        self.temporary.cleanup()

    def active(self, **changes):
        path, sha, _ = fixture(self.root, **changes)
        cap = release.verify_release(path, sha, fixture_root=self.root); cap.claim_output(); cap.begin_invocation()
        return cap

    def gate(self, cap, inputs):
        models, predictions, _ = barrier_payloads(cap)
        return cap.publish_prediction_barrier(models, predictions,
            {case: inputs.designs[case].identity for case in release.HELD_CASE_IDS})

    def test_all_full768_h_and_geometry_before_any_lazy_count_array(self):
        cap = self.active()
        with patch.object(adapter, '_decode_counts', side_effect=AssertionError('premature count decode')):
            inputs = adapter.load_inputs(cap)
        self.assertEqual(len(inputs.images), 8); self.assertEqual(len(inputs.designs), 8)
        self.assertEqual(inputs.events[-1], 'ALL_EIGHT_H_GEOMETRY_BEFORE_ANY_COUNT_ARRAY')
        self.assertEqual(sum(e.startswith('H_GEOMETRY_PREPARED:') for e in inputs.events), 8)
        for image in inputs.images.values():
            self.assertEqual(image.features.shape, (3, 768)); self.assertIsNone(image.patient_id)
            self.assertEqual(image.support_ids, ('1x0', '3x3', '0x0'))
        self.assertEqual(inputs.coverage['A1']['status_counts']['UNAVAILABLE_GENE_COVERAGE'], 1)
        with self.assertRaises(FileExistsError):
            adapter.load_inputs(cap)
        with self.assertRaises(PermissionError):
            inputs.load_fitting_counts('A1')

    def test_exact_raw_gene_row_order_observed_zero_and_isolated_unknown_retained(self):
        cap = self.active(); inputs = adapter.load_inputs(cap)
        frame = inputs.load_fitting_counts('B1'); frame.validate_binding()
        np.testing.assert_array_equal(frame.counts[0], [2, 3, 4, 5, 6, 7])
        np.testing.assert_array_equal(frame.counts[2], [0, 2, 3, 4, 5, 6])
        self.assertTrue(frame.observed[2, 0]); self.assertTrue(np.isnan(frame.counts[1]).all())
        self.assertFalse(frame.observed[1].any()); self.assertEqual(frame.role, 'fitting')
        record = TrainingSection(inputs.images['B1'], frame.counts, frame.observed,
            inputs.designs['B1'].quartets, frame.input_ancestry)
        self.assertEqual(record.n_eligible, 15)
        with self.assertRaises(PermissionError):
            inputs.load_fitting_counts('B1')
        with self.assertRaises(ValueError):
            frame.counts.setflags(write=True)

    def test_held_count_decode_requires_global_all_arm_source_gate_exact_geometry(self):
        cap = self.active(); inputs = adapter.load_inputs(cap)
        with patch.object(adapter, '_decode_counts', side_effect=AssertionError('unsealed held decode')):
            with self.assertRaises(RuntimeError):
                inputs.load_held_counts('E1', None)
        gate = self.gate(cap, inputs)
        frame = inputs.load_held_counts('E1', gate)
        self.assertEqual(frame.role, 'adaptive_evaluation'); self.assertEqual(frame.input_ancestry, ())
        with self.assertRaises(PermissionError):
            inputs.load_held_counts('E1', gate)
        self.assertEqual(inputs.events.count('COUNT_DECODE_ATTEMPT:E1'), 1)

    def test_later_missing_cell_mask_keeps_declared_queries_and_weights(self):
        cap = self.active(missing=True); inputs = adapter.load_inputs(cap)
        design = inputs.designs['E1']; before = design.quartet_weights.copy(); identities = tuple(q.identity for q in design.quartets)
        frame = inputs.load_held_counts('E1', self.gate(cap, inputs))
        self.assertFalse(frame.observed[2, 3]); self.assertTrue(np.isnan(frame.counts[2, 3]))
        self.assertEqual(design.coverage['n_available'], 1); self.assertEqual(len(design.quartets), 15)
        self.assertEqual(tuple(q.identity for q in design.quartets), identities)
        np.testing.assert_array_equal(design.quartet_weights, before)

    def test_predeclared_missing_row_status_visible_and_failed_decode_consumed(self):
        cap = self.active(invalid_count=True, partial_metadata=True); inputs = adapter.load_inputs(cap)
        self.assertEqual(inputs.designs['C1'].rois[0].status, 'UNAVAILABLE_COUNT_ROWS')
        self.assertEqual(inputs.designs['C1'].coverage['n_available'], 0)
        with self.assertRaises(ValueError):
            inputs.load_fitting_counts('B1')
        with self.assertRaises(PermissionError):
            inputs.load_fitting_counts('B1')
        self.assertEqual(inputs.events.count('COUNT_DECODE_ATTEMPT:B1'), 1)

    def test_bad_h_format_fails_before_any_counts_and_old_release_object_rejected(self):
        cap = self.active(malformed_feature=True)
        with patch.object(adapter, '_decode_counts', side_effect=AssertionError('bad H must precede counts')):
            with self.assertRaises(ValueError):
                adapter.load_inputs(cap)
        with self.assertRaises(TypeError):
            adapter.load_inputs(object())


if __name__ == '__main__':
    unittest.main()
