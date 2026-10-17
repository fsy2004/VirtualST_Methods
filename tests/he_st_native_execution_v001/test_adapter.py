"""New handwritten tiny files only; no learner, optimizer, actual inputs or CUDA."""
import copy
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from virtualst.he_st_native_execution_v001 import adapter
from virtualst.he_st_native_execution_v001.contracts import (
    ExecutionError, FIT_CASES, Ledger, ObservationGate, digest,
)


WORK = Path(__file__).resolve().parents[2] / 'work/method_construction_20261016/he_st_native_execution_v001/adapter'


class Permit:
    """Explicit fixture-only release/path stub; no reference to biological paths."""
    def __init__(self, root):
        self.root = root
        self.card_id, self.mode = 'handwritten-adapter-fixture', 'fixture'
        self.allowed_stages = ('fit_predict_score',)
        self.open_requests = []
        self.cases = {}
        self.card = {'panel': {'gene_ids': ['g1', 'g2'], 'identity': 'invented-panel',
                               'metadata_pin': {'path': 'invented', 'sha256': 'f' * 64, 'bytes': 1}},
            'assay': 'handwritten_integer_counts', 'support': 'handwritten_selection_grid',
            'limits': {'max_selection_bytes': 4096, 'max_supports': 20,
                'max_image_compressed_bytes': 4096, 'max_image_pixels': 100,
                'max_image_array_bytes': 300, 'max_neighbor_pairs': 100,
                'max_count_compressed_bytes': 4096, 'max_count_decompressed_bytes': 4096,
                'max_count_array_bytes': 4096, 'max_adapter_working_bytes': 10**6,
                'max_fitting_bytes': 10**7}}

    def require(self, stage):
        if stage not in self.allowed_stages:
            raise ExecutionError('RELEASE_REQUIRED', stage)

    def case(self, case_id):
        return copy.deepcopy(self.cases[case_id])

    def input_path(self, case_id, kind):
        self.open_requests.append((case_id, kind))
        path = (self.root / self.cases[case_id][kind]['path']).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise AssertionError('fixture path escape')
        return path


def pin(path, root):
    raw = path.read_bytes()
    return {'path': path.relative_to(root).as_posix(), 'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest()}


def make_case(permit, case_id='A1', *, selection=None, counts=None, image_format='PNG',
              image_mode='RGB', orientation=None, scale=1):
    image_path = permit.root / (case_id + '.' + image_format.lower())
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif(); exif[274] = orientation; kwargs['exif'] = exif
    Image.new(image_mode, (4, 4), (13, 27, 41) if image_mode == 'RGB' else 13).save(
        image_path, format=image_format, **kwargs)
    selection_path = permit.root / (case_id + '.tsv')
    selection_path.write_text(selection or 'x\ty\tpixel_x\tpixel_y\n2\t3\t1.25\t2.75\n1\t2\t3.25\t.5\n9\t9\t.25\t.25\n', encoding='utf-8')
    count_path = permit.root / (case_id + '.tsv.gz')
    text = counts if counts is not None else f'spot\tg2\tg1\n1x2\t{6*scale}\t{4*scale}\n2x3\t{2*scale}\t0\n'
    count_path.write_bytes(gzip.compress(text.encode(), mtime=0))
    case = {'case_id': case_id, 'role': 'fit' if case_id in FIT_CASES else 'score',
        'source_key': 'invented-source-' + case_id, 'window_side': 4,
        'width': 4, 'height': 4, 'orientation': 1 if orientation is None else orientation,
        'image': pin(image_path, permit.root), 'selection': pin(selection_path, permit.root),
        'counts': pin(count_path, permit.root)}
    permit.cases[case_id] = case
    return case


class AdapterChecks(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='handwritten_', dir=WORK))
        self.permit = Permit(self.directory)
        make_case(self.permit)

    def image(self, case_id='A1', **kwargs):
        return adapter.load_image(self.permit, case_id, **kwargs)

    def error(self, status, call):
        with self.assertRaises(ExecutionError) as caught:
            call()
        self.assertEqual(caught.exception.status, status)

    def test_order_actual_pixel_centers_and_h_only_neighbors(self):
        ledger = Ledger(); image = self.image(ledger=ledger)
        self.assertEqual(image.support_ids, ('2x3', '1x2', '9x9'))
        np.testing.assert_array_equal(image.image.geometry.centers_xy,
            [[1.25, 2.75], [3.25, .5], [.25, .25]])
        self.assertEqual(image.image.geometry.tokens_per_side, 14)
        self.assertEqual(image.source_key, 'invented-source-A1')
        self.assertEqual(self.permit.open_requests, [('A1', 'selection'), ('A1', 'image')])
        np.testing.assert_array_equal(image.neighbor_pairs, [[0, 1], [0, 2], [1, 2]])
        self.assertEqual(ledger.counts['image_immutable_copy_bytes'], 48)
        self.assertEqual(ledger.counts['image_pixel_hashes'], 1)

    def test_exact_grid_decimal_integer_accepts_without_rounding(self):
        make_case(self.permit, selection='x\ty\tpixel_x\tpixel_y\n02.0\t3e0\t1.1\t2.2\n')
        image = self.image()
        self.assertEqual(image.support_ids, ('2x3',))
        np.testing.assert_array_equal(image.image.geometry.centers_xy, [[1.1, 2.2]])

    def test_fractional_grid_rejected_without_half_even_or_truncation(self):
        for token in ('1.5', '2.1', 'NaN', '1e400'):
            with self.subTest(token=token):
                make_case(self.permit, selection=f'x\ty\tpixel_x\tpixel_y\n{token}\t3\t1\t2\n')
                self.error('SELECTION_GRID', self.image)

    def test_duplicate_integer_grid_alias_rejected(self):
        make_case(self.permit, selection='x\ty\tpixel_x\tpixel_y\n1\t2\t1\t2\n01.0\t2e0\t2\t1\n')
        self.error('SELECTION_GRID', self.image)

    def test_center_nonfinite_and_bounds_rejected(self):
        for px in ('NaN', 'inf', '-.01', '4'):
            with self.subTest(px=px):
                make_case(self.permit, selection=f'x\ty\tpixel_x\tpixel_y\n1\t2\t{px}\t2\n')
                self.error('SELECTION_CENTER', self.image)

    def test_missing_selection_columns_and_duplicate_header_rejected(self):
        for header in ('x\ty\tpixel_x', 'x\ty\tpixel_x\tpixel_y\tx'):
            make_case(self.permit, selection=header + '\n')
            self.error('SELECTION_HEADER', self.image)

    def test_selection_byte_and_row_caps_precede_allocation(self):
        self.permit.card['limits']['max_selection_bytes'] = 1
        self.error('INPUT_LIMIT', self.image)
        self.assertEqual(self.permit.open_requests, [])
        self.permit.card['limits']['max_selection_bytes'] = 4096
        self.permit.card['limits']['max_supports'] = 2
        self.error('INPUT_LIMIT', self.image)

    def test_selection_size_and_sha_reject_tamper(self):
        self.permit.cases['A1']['selection']['bytes'] += 1
        self.error('INPUT_SIZE', self.image)
        self.permit.cases['A1']['selection']['bytes'] -= 1
        self.permit.cases['A1']['selection']['sha256'] = '0' * 64
        self.error('INPUT_SHA256', self.image)

    def test_stage_denial_before_any_path_or_reader(self):
        self.permit.allowed_stages = ()
        self.error('RELEASE_REQUIRED', self.image)
        self.error('RELEASE_REQUIRED', lambda: adapter.load_counts(self.permit, None, purpose='fit'))
        self.error('RELEASE_REQUIRED', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(self.permit.open_requests, [])

    def test_image_compressed_pixel_array_working_caps_before_decode(self):
        for cap in ('max_image_compressed_bytes', 'max_image_pixels',
                    'max_image_array_bytes', 'max_adapter_working_bytes'):
            with self.subTest(cap=cap):
                previous = self.permit.card['limits'][cap]
                self.permit.card['limits'][cap] = 1
                with patch.object(Image.Image, 'load', side_effect=AssertionError('unexpected decode')):
                    self.error('INPUT_LIMIT', self.image)
                self.permit.card['limits'][cap] = previous

    def test_exact_header_dimensions_and_rgb_required(self):
        make_case(self.permit, image_mode='L')
        self.error('IMAGE_HEADER', self.image)
        make_case(self.permit)
        self.permit.cases['A1']['width'] = 5
        self.error('IMAGE_HEADER', self.image)

    def test_jpeg_and_exif_one_are_accepted(self):
        make_case(self.permit, image_format='JPEG', orientation=1)
        image = self.image()
        self.assertEqual(image.image.rgb.shape, (4, 4, 3))

    def test_unknown_orientation_checked_at_header_no_autorotate(self):
        make_case(self.permit, image_format='JPEG', orientation=6)
        self.permit.cases['A1']['orientation'] = None
        self.error('IMAGE_HEADER', self.image)

    def test_png_exif_rejected_before_pixel_load(self):
        make_case(self.permit, image_format='PNG', orientation=6)
        self.permit.cases['A1']['orientation'] = None
        with patch.object(Image.Image, 'load', side_effect=AssertionError('unexpected pixel load')):
            self.error('IMAGE_HEADER', self.image)

    def test_image_and_neighbor_immutable_owned_copies(self):
        image = self.image()
        for arr in (image.image.rgb, image.neighbor_pairs):
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):
                arr.setflags(write=True)

    def test_native_order_zero_missing_rows_and_columns_preserved(self):
        self.permit.card['panel']['gene_ids'].append('absent_gene')
        image = self.image(); ledger = Ledger()
        truth = adapter.load_counts(self.permit, image, purpose='fit', ledger=ledger)
        np.testing.assert_array_equal(truth.Y[:, :2], [[0, 2], [4, 6], [np.nan, np.nan]])
        np.testing.assert_array_equal(truth.M, [[True, True, False], [True, True, False], [False, False, False]])
        self.assertTrue(np.isnan(truth.Y[:, 2]).all())
        self.assertEqual(truth.Y.dtype, np.float64)
        self.assertEqual(truth.M.dtype, np.bool_)
        self.assertEqual(truth.support_ids, image.support_ids)
        self.assertEqual(ledger.counts['original_count_reads'], 1)
        self.assertEqual(ledger.counts['count_source_hash_attempts'], 1)
        self.assertFalse(truth.Y.flags.writeable); self.assertFalse(truth.M.flags.writeable)
        with self.assertRaises(ValueError):
            truth.Y.setflags(write=True)

    def test_count_allocation_cap_precedes_frozen_reader(self):
        image = self.image()
        self.permit.card['limits']['max_count_array_bytes'] = 1
        with patch('virtualst.data.load_her2st_counts', side_effect=AssertionError('reader called')):
            self.error('INPUT_LIMIT', lambda: adapter.load_counts(self.permit, image, purpose='fit'))
        self.assertNotIn(('A1', 'counts'), self.permit.open_requests)

    def test_count_compressed_cap_precedes_reader(self):
        image = self.image()
        self.permit.card['limits']['max_count_compressed_bytes'] = 1
        with patch('virtualst.data.load_her2st_counts', side_effect=AssertionError('reader called')):
            self.error('INPUT_LIMIT', lambda: adapter.load_counts(self.permit, image, purpose='fit'))

    def test_count_decompressed_cap_full_stream_checked(self):
        image = self.image()
        self.permit.card['limits']['max_count_decompressed_bytes'] = 10
        self.error('COUNT_DECODE', lambda: adapter.load_counts(self.permit, image, purpose='fit'))

    def test_count_sha_mismatch_rejected_by_single_frozen_read(self):
        self.permit.cases['A1']['counts']['sha256'] = '0' * 64
        image = self.image(); ledger = Ledger()
        self.error('COUNT_DECODE', lambda: adapter.load_counts(self.permit, image, purpose='fit', ledger=ledger))
        self.assertEqual(ledger.counts['original_count_read_attempts'], 1)
        self.assertEqual(ledger.counts['count_source_hash_attempts'], 1)

    def test_fit_cannot_read_score_role_and_score_requires_exact_gate(self):
        make_case(self.permit, 'E1'); image = self.image('E1')
        self.error('COUNT_ROLE', lambda: adapter.load_counts(self.permit, image, purpose='fit'))
        self.error('HELD_OBSERVATION_ORDER', lambda: adapter.load_counts(self.permit, image, purpose='score'))
        class FakeGate:
            def consume(self, *args):
                raise AssertionError('duck gate must not be accepted')
        self.error('HELD_OBSERVATION_ORDER', lambda: adapter.load_counts(self.permit, image, purpose='score', gate=FakeGate()))
        self.assertNotIn(('E1', 'counts'), self.permit.open_requests)

    def test_single_held_read_shared_observation_repeated_attempt_rejected(self):
        make_case(self.permit, 'E1'); image = self.image('E1'); ledger = Ledger()
        gate = ObservationGate(self.permit.card_id, ('E1',), 'invented-seal')
        truth = adapter.load_counts(self.permit, image, purpose='score', gate=gate, ledger=ledger)
        self.assertEqual(truth.case_id, 'E1')
        self.error('HELD_OBSERVATION_ORDER', lambda: adapter.load_counts(self.permit, image, purpose='score', gate=gate))
        self.assertEqual(self.permit.open_requests.count(('E1', 'counts')), 1)

    def test_failed_held_decode_and_preallocation_guard_consume_gate(self):
        make_case(self.permit, 'E1', counts='bad')
        image = self.image('E1'); gate = ObservationGate(self.permit.card_id, ('E1',), 'invented-seal')
        self.error('COUNT_DECODE', lambda: adapter.load_counts(self.permit, image, purpose='score', gate=gate))
        self.assertEqual(gate.opened, {'E1'})
        gate2 = ObservationGate(self.permit.card_id, ('E1',), 'invented-seal')
        self.permit.card['limits']['max_count_array_bytes'] = 1
        self.error('INPUT_LIMIT', lambda: adapter.load_counts(self.permit, image, purpose='score', gate=gate2))
        self.assertEqual(gate2.opened, {'E1'})

    def test_cross_card_or_metadata_rebinding_rejected_pre_io(self):
        image = self.image()
        self.permit.card_id = 'other-card'
        self.error('INPUT_BINDING', lambda: adapter.load_counts(self.permit, image, purpose='fit'))
        self.assertNotIn(('A1', 'counts'), self.permit.open_requests)

    def test_prediction_binding_reuses_no_rgb_or_selection_reads(self):
        make_case(self.permit, 'E1'); image = self.image('E1')
        metadata = dict(case_id='E1', support_ids=list(image.support_ids), gene_ids=list(image.gene_ids),
            source_key=image.source_key, panel_identity=self.permit.card['panel']['identity'],
            input_identity=image.input_identity, image_identity=image.image_identity,
            geometry_identity=image.geometry_identity)
        before = list(self.permit.open_requests)
        binding = adapter.bind_prediction(self.permit, 'E1', metadata)
        self.assertEqual(before, self.permit.open_requests)
        self.assertFalse(hasattr(binding, 'image'))
        gate = ObservationGate(self.permit.card_id, ('E1',), 'invented-seal')
        truth = adapter.load_counts(self.permit, binding, purpose='score', gate=gate)
        self.assertEqual(self.permit.open_requests[len(before):], [('E1', 'counts')])
        self.assertEqual(truth.support_ids, image.support_ids)
        self.assertEqual(truth.input_identity, image.input_identity)
        self.assertEqual(truth.image_identity, image.image_identity)
        self.assertNotEqual(truth.count_identity, truth.input_identity)
        for field, value in (('input_identity', '0'*64), ('gene_ids', ['wrong']), ('case_id', 'F1')):
            bad = {**metadata, field: value}
            self.error('INPUT_BINDING', lambda: adapter.bind_prediction(self.permit, 'E1', bad))

    def test_pure_card_binding_and_expected_support_count(self):
        image = self.image()
        card = {**self.permit.card, 'card_id': self.permit.card_id,
                'cases': [self.permit.case('A1')]}
        self.assertEqual(adapter.card_case_binding_identity(card, 'A1'), image.input_identity)
        self.permit.cases['A1']['expected_support_count'] = 2
        self.error('INPUT_BINDING', self.image)

    def test_binding_support_order_hash_and_expected_rows_checked(self):
        make_case(self.permit, 'E1'); image = self.image('E1')
        metadata = dict(case_id='E1', support_ids=list(image.support_ids), gene_ids=list(image.gene_ids),
            source_key=image.source_key, panel_identity=self.permit.card['panel']['identity'],
            input_identity=image.input_identity, image_identity=image.image_identity,
            geometry_identity=image.geometry_identity, support_order_identity='0'*64)
        self.error('INPUT_BINDING', lambda: adapter.bind_prediction(self.permit, 'E1', metadata))
        metadata['support_order_identity'] = digest(list(image.support_ids))
        self.assertEqual(adapter.bind_prediction(self.permit, 'E1', metadata).support_ids, image.support_ids)

    def test_four_fit_case_equal_means_weights_and_no_held_intake(self):
        for i, case_id in enumerate(FIT_CASES):
            make_case(self.permit, case_id, scale=i+1)
        # Held metadata/files are intentionally absent: reading them would fail.
        ledger = Ledger(); fitted = adapter.load_fitting(self.permit, ledger=ledger)
        np.testing.assert_array_equal(fitted.means, [5., 10.])
        self.assertEqual(fitted.summary['case_ids'], list(FIT_CASES))
        self.assertEqual(tuple(x.case_id for x in fitted.case_images), FIT_CASES)
        for example in fitted.batch.examples:
            np.testing.assert_array_equal(example.weights, [.125, .125, 0.])
            self.assertEqual(example.targets.shape[0], 3)
        self.assertAlmostEqual(float(fitted.batch.weights.sum()), 1.)
        self.assertEqual(ledger.counts['original_count_reads'], 4)
        self.assertEqual(ledger.counts['image_read_attempts'], 4)
        self.assertEqual(ledger.counts['fit_batch_constructions'], 1)
        self.assertEqual(set(c for c, _ in self.permit.open_requests), set(FIT_CASES))
        self.assertEqual(fitted.summary['means_sha256'], hashlib.sha256(fitted.means.tobytes()).hexdigest())

    def test_fit_panel_gene_absence_rejected_without_held_reselection(self):
        for case_id in FIT_CASES:
            make_case(self.permit, case_id)
        self.permit.card['panel']['gene_ids'].append('absent')
        self.error('FIT_PANEL_MISSING', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(set(c for c, _ in self.permit.open_requests), {'A1'})

    def test_fit_rgb_byte_guard_before_first_payload(self):
        for case_id in FIT_CASES:
            make_case(self.permit, case_id)
        self.permit.card['limits']['max_fitting_bytes'] = 1
        self.error('INPUT_LIMIT', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(self.permit.open_requests, [])


if __name__ == '__main__':
    unittest.main()
