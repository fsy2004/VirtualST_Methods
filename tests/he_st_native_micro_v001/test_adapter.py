"""Handwritten tiny PNG/TSV/gzip checks; no actual payloads or learning."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from virtualst.he_st_native_execution_v001 import adapter as frozen
from virtualst.he_st_native_execution_v001.contracts import ExecutionError, Ledger, ObservationGate, digest
from virtualst.he_st_native_micro_v001 import CASES, FIT_CASES, PLAN_SCHEMA
from virtualst.he_st_native_micro_v001 import adapter


WORK = Path(__file__).resolve().parents[2] / 'work/method_construction_20261016/he_st_native_micro_v001/adapter'


def pin(path, root):
    raw = path.read_bytes()
    return {'path': path.relative_to(root).as_posix(), 'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest()}


class Permit:
    """Fixture-only path/release stub; never refers to biological payloads."""
    def __init__(self, root, base, plan):
        self.root, self.open_requests = root, []
        self.card_id, self.mode = 'invented-micro-card', 'fixture'
        self.allowed_stages = ('fit_predict_score',)
        self.card = copy.deepcopy(base)
        self.card['card_id'] = self.card_id
        self.card['support_plan'] = copy.deepcopy(plan)
        for case in self.card['cases']:
            size = 16 if case['case_id'] in FIT_CASES else 32
            case.update(original_selection_rows=case['selection_rows'],
                        expected_support_count=size, selection_rows=size)

    def require(self, stage):
        if stage not in self.allowed_stages:
            raise ExecutionError('STAGE_NOT_RELEASED', stage)

    def case(self, case_id):
        return copy.deepcopy(next(c for c in self.card['cases'] if c['case_id'] == case_id))

    def input_path(self, case_id, kind):
        self.open_requests.append((case_id, kind))
        path = (self.root / self.case(case_id)[kind]['path']).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise AssertionError('fixture path escape')
        return path


def make_base(root):
    limits = {'max_selection_bytes': 8192, 'max_supports': 64,
        'max_image_compressed_bytes': 4096, 'max_image_pixels': 120,
        'max_image_array_bytes': 360, 'max_neighbor_pairs': 1024,
        'max_count_compressed_bytes': 4096, 'max_count_decompressed_bytes': 8192,
        'max_count_array_bytes': 8192, 'max_adapter_working_bytes': 2**20,
        'max_fitting_bytes': 16 * 2**20}
    base = {'card_id': 'invented-base-card', 'cases': [], 'limits': limits,
        'panel': {'gene_ids': ['g1', 'g2'], 'identity': 'invented-fixed-panel'},
        'assay': 'handwritten_integer_counts', 'support': 'handwritten_selection_grid'}
    for case_id in CASES:
        path = root / (case_id + '.tsv')
        text = 'x\ty\tpixel_x\tpixel_y\n' + ''.join(
            f'{i:02}.0\t{100+i}e0\t{.25 + (i % 8) * 1.5}\t{.25 + (i // 8) * 2.0}\n'
            for i in range(40))
        path.write_text(text, encoding='utf-8')
        base['cases'].append({'case_id': case_id, 'role': 'fit' if case_id in FIT_CASES else 'score',
            'source_key': 'invented-source-' + case_id, 'window_side': 4,
            'width': 12, 'height': 10, 'orientation': 1,
            'selection': pin(path, root), 'selection_rows': 40, 'expected_support_count': 40,
            # These files do not exist during selection-only preparation.
            'image': {'path': case_id + '.png', 'bytes': 1, 'sha256': 'a' * 64},
            'counts': {'path': case_id + '.tsv.gz', 'bytes': 1, 'sha256': 'b' * 64}})
    return base


def add_payloads(root, base, plan):
    for number, (case, record) in enumerate(zip(base['cases'], plan['cases'])):
        image_path = root / case['image']['path']
        rgb = np.arange(360, dtype=np.uint16).reshape(10, 12, 3).astype(np.uint8)
        Image.fromarray(rgb).save(image_path)
        case['image'] = pin(image_path, root)
        count_path = root / case['counts']['path']
        # Deliberately absent selected rows remain NaN/mask-false, never dropped.
        first, second = record['support_ids'][:2]
        scale = number + 1
        text = f'spot\tg2\tg1\n{second}\t{6*scale}\t{4*scale}\n{first}\t{2*scale}\t0\n'
        count_path.write_bytes(gzip.compress(text.encode(), mtime=0))
        case['counts'] = pin(count_path, root)


class MicroAdapterChecks(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='handwritten_', dir=WORK))
        self.base = make_base(self.root)
        self.plan = adapter.prepare_support_plan(self.root, self.base)
        add_payloads(self.root, self.base, self.plan)
        self.permit = Permit(self.root, self.base, self.plan)

    def error(self, status, call):
        with self.assertRaises(ExecutionError) as caught:
            call()
        self.assertEqual(caught.exception.status, status)

    def test_plan_exact_seeded_source_order_and_selection_only_capability(self):
        self.assertEqual(self.plan['schema'], PLAN_SCHEMA)
        for case_id, record in zip(CASES, self.plan['cases']):
            n = 16 if case_id in FIT_CASES else 32
            expected = sorted(range(40), key=lambda i: hashlib.sha256(
                json.dumps([20261017, case_id, i, f'{i}x{100+i}'],
                           sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).digest())[:n]
            self.assertEqual(record['ranked_indices'], expected)
            self.assertEqual(record['selected_indices'], sorted(expected))
            self.assertEqual(record['support_ids'], [f'{i}x{100+i}' for i in sorted(expected)])
            self.assertEqual(record['full_support_ids'], [f'{i}x{100+i}' for i in range(40)])
            self.assertEqual(record['original_selection_rows'], 40)
        context = adapter._SelectionPreparationOnly(self.root, self.base)
        for forbidden in ('counts', 'image', 'headers'):
            self.error('SELECTION_PREPARATION_ONLY', lambda: context.input_path('A1', forbidden))
        # Repeat preparation with image/count paths that do not even exist.
        base = copy.deepcopy(self.base)
        for case in base['cases']:
            case['image']['path'], case['counts']['path'] = 'absent.png', 'absent.gz'
        self.assertEqual(adapter.prepare_support_plan(self.root, base), self.plan)

    def test_prepare_reuses_exact_parser_pin_and_full_row_guards(self):
        case = self.base['cases'][0]
        selection = self.root / case['selection']['path']
        for replacement, status in (('0.5', 'SELECTION_GRID'), ('01.0', 'SELECTION_GRID')):
            original = selection.read_text(encoding='utf-8')
            text = original.replace('00.0\t100e0', replacement + '\t101e0', 1)
            selection.write_text(text, encoding='utf-8')
            case['selection'] = pin(selection, self.root)
            self.error(status, lambda: adapter.prepare_support_plan(self.root, self.base))
            selection.write_text(original, encoding='utf-8')
            case['selection'] = pin(selection, self.root)
        case['selection_rows'] = 41
        self.error('INPUT_BINDING', lambda: adapter.prepare_support_plan(self.root, self.base))
        case['selection_rows'] = 40
        case['selection']['sha256'] = '0' * 64
        self.error('INPUT_SHA256', lambda: adapter.prepare_support_plan(self.root, self.base))

    def test_too_few_held_rows_rejected_without_image_or_rna_access(self):
        case = self.base['cases'][-1]
        path = self.root / case['selection']['path']
        lines = path.read_text(encoding='utf-8').splitlines()
        path.write_text('\n'.join(lines[:32]) + '\n', encoding='utf-8')
        case.update(selection=pin(path, self.root), expected_support_count=31, selection_rows=31)
        self.error('SUPPORT_PLAN', lambda: adapter.prepare_support_plan(self.root, self.base))

    def test_full_rgb_original_bags_global_p14_and_complete_context(self):
        import virtualst.he_st_native_geometry_v001 as geometry_module
        ledger = Ledger()
        with patch.object(geometry_module, 'build_geometry', wraps=geometry_module.build_geometry) as build:
            image = adapter.load_image(self.permit, 'A1', ledger=ledger)
        self.assertIs(type(image), frozen.CaseImage)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(len(build.call_args.kwargs['support_ids']), 16)
        self.assertEqual(image.image.rgb.shape, (10, 12, 3))
        record = self.plan['cases'][0]
        g = image.image.geometry
        np.testing.assert_array_equal(g.centers_xy, record['centers_xy'])
        centers = np.asarray(record['centers_xy'])
        np.testing.assert_array_equal(g.nominal_bags, np.column_stack((centers-2, centers+2)))
        expected_clipped = np.column_stack((np.maximum(centers-2, 0),
            np.minimum(centers+2, [12, 10])))
        np.testing.assert_array_equal(g.clipped_bags, expected_clipped)
        self.assertEqual(g.tokens_per_side, 14)
        for atom in g.atoms:
            gy, gx = atom.global_yx
            self.assertAlmostEqual(atom.nominal_box[0], gx * 4 / 14)
            self.assertAlmostEqual(atom.nominal_box[1], gy * 4 / 14)
        for window in g.windows:
            self.assertEqual(window.spatial_token_count, 196)
            self.assertEqual(window.nominal_box[2] - window.nominal_box[0], 4)
            self.assertEqual(window.context_box[2] - window.context_box[0], 8)
        self.assertEqual(self.permit.open_requests, [('A1', 'selection'), ('A1', 'image')])
        self.assertEqual(ledger.counts['selection_rows'], 40)
        self.assertEqual(ledger.counts['image_decoded_rgb_bytes'], 360)

    def test_recomputed_original_plan_mismatch_precedes_rgb_decode(self):
        record = self.permit.card['support_plan']['cases'][0]
        unselected = next(i for i in range(40) if i not in record['selected_indices'])
        record['full_centers_xy'][unselected][0] += .125
        with patch.object(Image.Image, 'load', side_effect=AssertionError('unexpected RGB decode')):
            self.error('SUPPORT_PLAN', lambda: adapter.load_image(self.permit, 'A1'))
        self.assertEqual(self.permit.open_requests, [('A1', 'selection')])

    def test_all_eight_plan_bindings_and_release_precede_first_count(self):
        self.permit.card['support_plan']['cases'][-1]['ranked_indices'].reverse()
        self.error('SUPPORT_PLAN', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(self.permit.open_requests, [])
        self.permit.allowed_stages = ()
        self.error('STAGE_NOT_RELEASED', lambda: adapter.load_image(self.permit, 'A1'))
        self.error('STAGE_NOT_RELEASED', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(self.permit.open_requests, [])

    def test_fit_missing_rows_means_weights_types_and_no_held_intake(self):
        ledger = Ledger()
        fit = adapter.load_fitting(self.permit, ledger=ledger)
        self.assertIs(type(fit), frozen.FitData)
        self.assertEqual(tuple(image.case_id for image in fit.case_images), FIT_CASES)
        np.testing.assert_array_equal(fit.means, [5., 10.])
        for example in fit.batch.examples:
            self.assertEqual(example.targets.shape, (16, 2))
            np.testing.assert_array_equal(example.weights, [.125, .125] + [0.] * 14)
            self.assertTrue(np.isnan(example.targets[2:]).all())
            self.assertFalse(example.observed[2:].any())
        self.assertAlmostEqual(float(fit.batch.weights.sum()), 1.)
        self.assertEqual(ledger.counts['original_count_reads'], 4)
        self.assertEqual(ledger.counts['selection_rows'], 160)
        self.assertEqual({case for case, _ in self.permit.open_requests}, set(FIT_CASES))
        self.assertEqual(fit.summary['means_sha256'], hashlib.sha256(fit.means.tobytes()).hexdigest())

    def test_frozen_count_binding_single_held_intake_and_micro_rows(self):
        self.assertIs(adapter.load_counts, frozen.load_counts)
        self.assertIs(adapter.bind_prediction, frozen.bind_prediction)
        image = adapter.load_image(self.permit, 'E1')
        metadata = dict(case_id='E1', support_ids=list(image.support_ids), gene_ids=list(image.gene_ids),
            source_key=image.source_key, panel_identity=self.permit.card['panel']['identity'],
            input_identity=image.input_identity, image_identity=image.image_identity,
            geometry_identity=image.geometry_identity, support_order_identity=digest(list(image.support_ids)))
        before = list(self.permit.open_requests)
        binding = adapter.bind_prediction(self.permit, 'E1', metadata)
        self.assertEqual(self.permit.open_requests, before)
        gate = ObservationGate(self.permit.card_id, ('E1',), 'invented-seal')
        truth = adapter.load_counts(self.permit, binding, purpose='score', gate=gate)
        self.assertEqual(truth.Y.shape, (32, 2))
        self.error('HELD_OBSERVATION_ORDER', lambda: adapter.load_counts(
            self.permit, binding, purpose='score', gate=gate))
        self.assertEqual(self.permit.open_requests.count(('E1', 'counts')), 1)

    def test_embedded_identity_and_input_limits_before_payload(self):
        self.permit.card['support_plan']['identity'] = '0' * 64
        self.error('SUPPORT_PLAN', lambda: adapter.load_fitting(self.permit))
        del self.permit.card['support_plan']['identity']
        self.permit.card['limits']['max_fitting_bytes'] = 1
        self.error('INPUT_LIMIT', lambda: adapter.load_fitting(self.permit))
        self.assertEqual(self.permit.open_requests, [])


if __name__ == '__main__':
    unittest.main()
