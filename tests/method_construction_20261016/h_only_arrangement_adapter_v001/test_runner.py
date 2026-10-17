"""One retained genuine invented pipeline plus focused order/risk/failure checks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4
import numpy as np

from test_real_adapter import fixture
from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import release, runner, real_adapter
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.geometry import compile_section_design
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.evaluation import score_case, summarize

WORK = release.WORK_ROOT / 'runner'


class CompleteInventedPipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)
        cls.root = WORK / ('retained_pipeline_' + uuid4().hex)
        cls.root.mkdir(exist_ok=False)
        cls.path, cls.sha, _ = fixture(cls.root)
        cls.cap = release.verify_release(cls.path, cls.sha, fixture_root=cls.root)
        cls.decoded, cls.frames = [], {}
        original_decode, original_inputs = real_adapter._decode_counts, runner.load_inputs

        def load(cap):
            inputs = original_inputs(cap); cls.inputs = inputs; return inputs

        def decode(cap, case, image):
            if case in release.HELD_CASE_IDS:
                barrier = cap.assert_prediction_barrier()
                if len(barrier.prediction_pins) != 4:
                    raise AssertionError('Held decoding preceded complete four-model predictions')
                for arm in release.ARMS:
                    if not (cap.output_dir / 'models' / arm / 'model.json').is_file():
                        raise AssertionError('Held decoding preceded all four persisted models')
                    for held in release.HELD_CASE_IDS:
                        if not (cap.output_dir / 'predictions' / arm / (held + '.npz')).is_file():
                            raise AssertionError('Held decoding preceded all sixteen prediction archives')
            frame = original_decode(cap, case, image)
            cls.decoded.append(case); cls.frames[case] = frame
            return frame

        with patch.object(runner, 'load_inputs', side_effect=load), patch.object(real_adapter, '_decode_counts', side_effect=decode):
            cls.result = runner.run_pipeline(cls.cap)
        if cls.result['status'] != 'COMPLETE':
            raise AssertionError('Invented complete pipeline failed: ' + json.dumps(cls.result))
        pointer = {'scientific_evidence': False, 'execution_kind': 'constructed_fixture',
            'fixture_root': str(cls.root), 'config': str(cls.path), 'config_sha256': cls.sha,
            'output_dir': str(cls.cap.output_dir), 'result': str(cls.cap.output_dir / 'result.json'),
            'bank_mode': cls.result['bank_mode'], 'observed_geometry_bank': cls.result['observed_geometry_bank'],
            'retained_for_root_independent_checker': True}
        with (WORK / 'retained_fixtures_index.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(pointer, sort_keys=True) + '\n')

    def test_complete_real_format_disk_pipeline_is_retained_and_all_predictions_precede_counts(self):
        result = self.result
        self.assertFalse(result['scientific_evidence'])
        self.assertEqual(result['bank_mode'], 'constructed_tiny_not_real_bank')
        self.assertEqual(result['observed_geometry_bank'], {'total': 8, 'fitting': 3, 'adaptive_evaluation': 4})
        self.assertEqual(self.decoded, list(release.FIT_CASE_IDS + release.HELD_CASE_IDS))
        self.assertNotIn('A1', self.decoded)
        self.assertEqual(result['cost']['fitting_objects_returned'], 5)
        self.assertEqual(result['cost']['optimizer_updates'], 8)
        self.assertEqual(result['cost']['ppml_profile_calls'], 9)
        self.assertEqual(len(result['models']), 4)
        self.assertEqual(len(result['source_risks']), 4)
        events = list(result['events'])
        boundary = events.index('ALL_EIGHT_H_GEOMETRY_BEFORE_ANY_COUNT_ARRAY')
        self.assertTrue(all(events.index('COUNT_DECODE_ATTEMPT:' + c) > boundary for c in self.decoded))
        for arm in release.ARMS:
            for case in release.HELD_CASE_IDS:
                self.assertEqual(result['source_risks'][case]['arms'][arm]['status'], 'SCORED')
        before = sha256((self.cap.output_dir / 'result.json').read_bytes()).hexdigest()
        with self.assertRaises((RuntimeError, FileExistsError)):
            runner.run_pipeline(self.cap)
        self.assertEqual(before, sha256((self.cap.output_dir / 'result.json').read_bytes()).hexdigest())

    def test_mask_gap_is_none_and_blocks_screen_without_zero_truth_or_reweighting(self):
        case = 'E1'; design = self.inputs.designs[case]; frame = self.frames[case]
        predictions = {a: runner._load_prediction(self.cap.output_dir, a, case, design) for a in release.ARMS}
        observed = frame.observed.copy()
        first = design.quartets[0]
        observed[design.image.support_ids.index(first.i), design.image.gene_ids.index(first.g)] = False
        score = score_case(design, frame.counts, observed, predictions)
        self.assertEqual(score['status'], 'UNOBSERVED')
        self.assertGreater(score['n_unobserved_quartets'], 0)
        for arm in release.ARMS:
            self.assertIsNone(score['arms'][arm]['risk'])
            self.assertEqual(score['arms'][arm]['rois'][0]['status'], 'UNOBSERVED')
        scores = dict(self.result['source_risks']); scores[case] = score
        result = summarize(scores)
        self.assertEqual(result['status'], 'FAIL_INCOMPLETE_EVALUATION')
        self.assertEqual(result['screen'], 'UNASSESSED')
        self.assertTrue(all(v is None for v in result['primary'].values()))
        allzero = score_case(design, np.zeros_like(frame.counts), frame.observed, predictions)
        self.assertEqual(allzero['status'], 'SCORED')
        self.assertEqual(allzero['arms']['field']['risk'], 0.)
        self.assertEqual(allzero['n_observed_zero_product_quartets'], len(design.quartets))

    def test_evaluation_is_roi_equal_not_quartet_uniform(self):
        ids = ('0x0', '1x0', '4x0', '5x0', '6x0')
        image = HOnlySection(support_ids=ids, native_xy=np.asarray([[0, 0], [1, 0], [4, 0], [5, 0], [6, 0]]),
            gene_ids=release.SIX_GENE_IDS, features=np.zeros((5, 1)), edges=np.asarray([[0, 1], [2, 3], [3, 4]]),
            feature_producer_id='invented-H', input_identity='invented-H-input', source_group='invented-source',
            section_id='E1', assay='invented-native-ST')
        design = compile_section_design(image, case_id='E1', coverage_support_ids=ids, coverage_gene_ids=release.SIX_GENE_IDS)
        T = np.zeros(len(design.quartets)); T[list(design.rois[0].quartet_indices)] = 1.
        result = score_case(design, np.ones((5, 6)), np.ones((5, 6), bool), {a: T for a in release.ARMS})
        first = float(np.logaddexp(0, -1) + np.logaddexp(0, 1)); second = float(2 * np.log(2))
        self.assertAlmostEqual(result['arms']['field']['risk'], (first + second) / 2)
        self.assertNotAlmostEqual(result['arms']['field']['risk'], (first + 2 * second) / 3)

    def test_prospective_screen_requires_each_control_all_sources_and_handles_zero(self):
        cases = deepcopy(self.result['source_risks'])
        for case in cases.values():
            for arm in release.ARMS:
                case['arms'][arm]['risk'] = .7 if arm == 'field' else 1.
        self.assertEqual(summarize(cases)['screen'], 'PASS')
        cases['E1']['arms']['mean_only']['risk'] = .6
        self.assertEqual(summarize(cases)['screen'], 'FAIL')
        cases['E1']['arms']['mean_only']['risk'] = 1.
        for case in cases.values():
            case['arms']['ppml_mean']['risk'] = 0.
        result = summarize(cases)
        self.assertEqual(result['screen'], 'FAIL')
        self.assertIsNone(result['comparisons']['ppml_mean']['relative_reduction'])


class PipelineFailureChecks(unittest.TestCase):
    def fixture(self, root):
        path, digest, _ = fixture(root)
        return release.verify_release(path, digest, fixture_root=root)

    def test_later_failure_retains_returned_fit_work_and_never_opens_held_counts(self):
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            cap = self.fixture(Path(temp)); original = runner.fit_weighted
            def fail_later(*args, **kwargs):
                if kwargs['mode'] == 'mean_only':
                    raise RuntimeError('invented later fit failure')
                return original(*args, **kwargs)
            with patch.object(runner, 'fit_weighted', side_effect=fail_later):
                result = runner.run_pipeline(cap)
            self.assertEqual(result['status'], 'FAILED')
            self.assertEqual(result['cost']['fitting_objects_returned'], 2)
            self.assertEqual(result['cost']['optimizer_updates'], 2)
            self.assertEqual(result['completed_model_arms'], ['field'])
            self.assertFalse(any(e == 'COUNT_DECODE_ATTEMPT:' + c for e in result['events'] for c in release.HELD_CASE_IDS))

    def test_ppml_unavailable_is_not_replaced_and_prevents_any_held_read(self):
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            cap = self.fixture(Path(temp))
            cost = {'fitting_objects': 1, 'optimizer_updates': 0, 'profile_calls': 1}
            fake = SimpleNamespace(status='UNRESOLVED', deployment=None, cost=cost,
                fit_info={'schema': 'h_only_arrangement_ppml_fit.v1', 'status': 'UNRESOLVED', 'cost': cost})
            with patch.object(runner, 'fit_ppml_mean', return_value=fake):
                result = runner.run_pipeline(cap)
            self.assertEqual(result['status'], 'COMPARATOR_UNAVAILABLE')
            self.assertEqual(result['screen'], 'UNASSESSED'); self.assertIsNone(result['risk'])
            self.assertEqual(result['cost']['fitting_objects_returned'], 5)
            self.assertFalse(any(e == 'COUNT_DECODE_ATTEMPT:' + c for e in result['events'] for c in release.HELD_CASE_IDS))


if __name__ == '__main__':
    unittest.main()
