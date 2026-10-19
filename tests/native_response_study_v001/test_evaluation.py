"""Unexecuted four-arm evaluator contracts on invented RGB and integer counts.

SOURCE ONLY: ROOT executes after all registered source writers say ALLSTOP.
No model fitting, original data, remote source or pretrained weights are needed.
"""
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from study_fixture import make_slide
from virtualst.native_response_study_v001 import evaluation
from virtualst.native_response_study_v001.contracts import (
    ARM_IDS, StudyPlan, NativeResponseSlide, canonical, identity,
)
from virtualst.native_response_study_v001.evaluation import (
    PredictionWriter, preflight_prediction_set, evaluate_saved_predictions, score_saved,
)
from virtualst.native_paradigm_v001.data import NativeTruth

GENES = ('g0', 'g1')
PANEL_ID = identity(dict(kind='INVENTED_NO_FIT_B_PANEL', gene_ids=list(GENES)))
MODEL_REFS = {arm: identity(dict(kind='INVENTED_NO_FIT_MODEL', arm_id=arm)) for arm in ARM_IDS}
HELD = (('H1', 'q1', 'source_A', 1), ('H2', 'q1', 'source_A', 3),
    ('H3', 'q2', 'source_A', 1), ('H4', 'q3', 'source_B', 1))


def _plan(held=HELD, *, unknown_patients=(), aliases=None, **protocol_changes):
    specs = (('B1', 'b1', 'training_source', 1), ('B2', 'b2', 'training_source', 1),
        ('C1', 'c1', 'training_source', 1)) + tuple(held)
    slides = []
    for index, (case_id, patient, source, n) in enumerate(specs):
        original = make_slide(case_id, patient, offset=.17 * index, n=n)
        slides.append(NativeResponseSlide(original.image, original.centers_xy, original.component_ids,
            source_id=source, reported_patient_id=None if case_id in unknown_patients else patient,
            alias_ids=(aliases or {}).get(case_id, ())))
    roles = {slide.case_id: ('B' if index < 2 else 'C' if index == 2 else 'HELD')
        for index, slide in enumerate(slides)}
    protocol = dict(assessment_kind='CONSTRUCTED', aggregation='SOURCE',
        primary_arm='response_inverse', comparator_arm='full_F_direct',
        primary_contrast='RELATIVE_OF_AGGREGATE', allow_unknown_independence=True)
    protocol.update(protocol_changes)
    return (StudyPlan(slides, roles=roles, study_id='invented_own_four_arm_evaluator', protocol=protocol),
        {slide.case_id: slide for slide in slides})


def _truth(case, *, missing_panel=False, empty_panel=False, extra_support=False,
           patterned=False, source_override=()):
    supports = tuple(reversed(case['support_ids'])) + (('foreign_support',) if extra_support else ())
    genes = ('extra_gene', 'g1', 'g0') if not missing_panel else ('extra_gene', 'g1')
    Y = np.zeros((len(supports), len(genes)), dtype=np.float64)
    M = np.ones(Y.shape, dtype=np.bool_)
    Y[:, 0] = 11.
    if patterned:
        for row, support in enumerate(supports):
            k = int(support.removeprefix('s'))
            Y[row, genes.index('g0')] = k + 1
            Y[row, genes.index('g1')] = k + 2
    if empty_panel:
        Y[:, 1:] = np.nan
        M[:, 1:] = False
    source = case['source_id'] if source_override == () else source_override
    return NativeTruth(Y, M, case_id=case['case_id'], support_ids=supports,
        gene_ids=genes, source_id=source)


def _json(path):
    return json.loads(path.read_bytes())


def _reseal(path, value):
    value['identity'] = identity({key: item for key, item in value.items() if key != 'identity'})
    path.write_bytes(canonical(value))


def _byte_record(path):
    raw = path.read_bytes()
    return dict(name=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest())


def _replace_array(directory, record, values):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
    raw = stream.getvalue()
    (directory / record['name']).write_bytes(raw)
    # Expected shape/dtype metadata deliberately stay untouched: actual header
    # validation must reject a same-byte-size forged payload independently.
    record.update(bytes=len(raw), sha256=sha256(raw).hexdigest(),
        data_sha256=sha256(values.tobytes(order='C')).hexdigest())


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.slides = _plan()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='native_response_study_eval_')
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def writer(self, name='predictions', *, plan=None, **changes):
        plan = self.plan if plan is None else plan
        options = dict(panel_gene_ids=GENES, panel_identity=PANEL_ID, model_refs=MODEL_REFS)
        options.update(changes)
        return PredictionWriter(plan, self.root / name, **options)

    def seal(self, name='predictions', *, plan=None, slides=None, primary=None, comparator=None):
        plan = self.plan if plan is None else plan
        slides = self.slides if slides is None else slides
        primary = [1., 3., 2., 4.] if primary is None else primary
        comparator = [2., 4., 1., 3.] if comparator is None else comparator
        writer = self.writer(name, plan=plan)
        for index in reversed(range(len(plan.held_case_ids))):
            case_id = plan.held_case_ids[index]
            for arm in reversed(ARM_IDS):
                level = primary[index] if arm == 'response_inverse' else comparator[index]
                writer.add(arm, slides[case_id], np.full(
                    (len(plan.case(case_id)['support_ids']), len(GENES)), level, dtype=np.float64))
        return writer, writer.finish()

    def evaluate(self, *, plan=None, name='predictions', output='evaluation', reader=None, **changes):
        plan = self.plan if plan is None else plan
        reader = (lambda key: _truth(plan.case(key))) if reader is None else reader
        return evaluate_saved_predictions(plan, self.root / name, self.root / output,
            truth_reader=reader, **changes)

    def test_incomplete_seal_never_reaches_throwing_truth_reader(self):
        writer = self.writer()
        writer.add(ARM_IDS[0], self.slides['H1'], np.zeros((1, 2), dtype=np.float64))
        calls = []
        def forbidden(key):
            calls.append(key)
            raise AssertionError('premature original truth')
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.evaluate(reader=forbidden)
        self.assertEqual(calls, [])
        with self.assertRaises(ValueError):
            writer.finish()
        self.assertTrue((self.root / 'predictions' / 'FAILED.json').is_file())

    def test_complete_seal_and_all_copies_precede_first_throwing_truth(self):
        _, receipt = self.seal()
        calls = []
        class DeliberateTruthFailure(RuntimeError):
            pass
        def throwing(key):
            calls.append(key)
            prepared = preflight_prediction_set(self.plan, self.root / 'predictions')
            self.assertEqual(prepared['manifest'], receipt['manifest'])
            self.assertEqual(len(prepared['records']), 4 * len(HELD))
            self.assertTrue((self.root / 'evaluation' / 'prediction_manifest.json').is_file())
            for row in prepared['records']:
                self.assertTrue((self.root / 'evaluation' / row['array']['name']).is_file())
            raise DeliberateTruthFailure()
        with self.assertRaises(DeliberateTruthFailure):
            self.evaluate(reader=throwing)
        self.assertEqual(calls, ['H1'])
        failure = _json(self.root / 'evaluation' / 'FAILED.json')
        self.assertEqual(failure['truth_read_calls'], dict(H1=1, H2=0, H3=0, H4=0))
        with self.assertRaises((ValueError, FileNotFoundError)):
            score_saved(self.root / 'evaluation')

    def test_corrupted_last_prediction_has_zero_truth_callbacks(self):
        _, receipt = self.seal()
        last = receipt['manifest']['records'][-1]['array']['name']
        with (self.root / 'predictions' / last).open('ab') as handle:
            handle.write(b'foreign_bytes')
        calls = []
        with self.assertRaises(ValueError):
            self.evaluate(reader=lambda key: calls.append(key))
        self.assertEqual(calls, [])
        self.assertFalse((self.root / 'evaluation').exists())

    def test_once_only_all_cases_and_self_contained_saved_rescore(self):
        self.seal()
        calls = []
        def reader(key):
            self.assertNotIn(key, calls)
            calls.append(key)
            return _truth(self.plan.case(key))
        result = self.evaluate(reader=reader)
        self.assertEqual(calls, list(self.plan.held_case_ids))
        self.assertEqual(result['truth_read_calls'], {key: 1 for key in calls})
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertTrue(result['complete'])
        self.assertEqual(Path(result['directory']), self.root / 'evaluation')
        shutil.rmtree(self.root / 'predictions')
        with patch.object(evaluation, '_current_code_refs', side_effect=AssertionError('source reopened')):
            with patch.object(StudyPlan, 'validate_slide', side_effect=AssertionError('original H reopened')):
                self.assertEqual(score_saved(self.root / 'evaluation'), result['report'])
        self.assertEqual(calls, list(self.plan.held_case_ids))

    def test_nonuniform_case_patient_and_source_weights_are_distinct(self):
        self.seal()
        report = self.evaluate()['report']
        risk = report['aggregate_risks']
        self.assertEqual(risk['CASE']['arms']['response_inverse'], 7.5)
        self.assertEqual(risk['PATIENT']['arms']['response_inverse'], 9.)
        self.assertEqual(risk['SOURCE']['arms']['response_inverse'], 10.75)
        self.assertEqual(risk['SOURCE']['arms']['full_F_direct'], 8.)
        q1 = next(row for row in report['patient_metrics'] if row['model_patient_id'] == 'q1')
        self.assertEqual(q1['arms']['response_inverse'], dict(sse=56., n_obs=8, risk=7.))
        self.assertEqual(report['primary']['value'], 1. - 10.75 / 8.)
        per_case = [1.-1./4., 1.-9./16., 1.-4./1., 1.-16./9.]
        self.assertAlmostEqual(report['contrasts']['mean_case_relative']['value'], sum(per_case) / 4.)
        self.assertNotEqual(report['contrasts']['mean_case_relative']['value'], report['primary']['value'])
        self.assertIn('sum_case_in_model_patient', report['risk_formulas']['patient'])

    def test_original_truth_extra_genes_and_axis_order_are_saved_then_realigned(self):
        writer = self.writer()
        for key in self.plan.held_case_ids:
            case = self.plan.case(key)
            means = np.array([[i + 1., i + 2.] for i in range(len(case['support_ids']))], dtype=np.float64)
            for arm in ARM_IDS:
                writer.add(arm, self.slides[key], means)
        writer.finish()
        originals = {key: _truth(self.plan.case(key), patterned=True) for key in self.plan.held_case_ids}
        result = self.evaluate(reader=originals.__getitem__)
        for index, key in enumerate(self.plan.held_case_ids):
            row = result['manifest']['truth_records'][index]
            self.assertEqual(row['truth_metadata'], originals[key].metadata())
            self.assertEqual(row['truth_metadata']['gene_ids'], ['extra_gene', 'g1', 'g0'])
            self.assertEqual(row['truth_metadata']['support_ids'], list(reversed(self.plan.case(key)['support_ids'])))
            np.testing.assert_array_equal(np.load(self.root / 'evaluation' / row['Y']['name'], allow_pickle=False), originals[key].Y)
            np.testing.assert_array_equal(np.load(self.root / 'evaluation' / row['M']['name'], allow_pickle=False), originals[key].M)
        self.assertEqual(result['report']['aggregate_risks']['PATIENT']['arms']['response_inverse'], 0.)

    def test_truth_requires_exact_support_set_and_panel_coverage(self):
        for index, changes in enumerate((dict(extra_support=True), dict(missing_panel=True))):
            with self.subTest(changes=changes):
                name, output = 'p' + str(index), 'e' + str(index)
                self.seal(name)
                with self.assertRaises(ValueError):
                    self.evaluate(name=name, output=output, reader=lambda key: _truth(self.plan.case(key), **changes))
                self.assertTrue((self.root / output / 'FAILED.json').exists())

    def test_empty_panel_in_any_frozen_case_cannot_be_dropped(self):
        self.seal()
        calls = []
        def reader(key):
            calls.append(key)
            return _truth(self.plan.case(key), empty_panel=(key == 'H2'))
        with self.assertRaises(ValueError):
            self.evaluate(reader=reader)
        self.assertEqual(calls, ['H1', 'H2'])
        self.assertFalse((self.root / 'evaluation' / 'manifest.json').exists())

    def test_unknown_source_stays_null_and_source_aggregate_is_unavailable(self):
        held = list(HELD)
        held[-1] = ('H4', 'q3', None, 1)
        plan, slides = _plan(held, unknown_patients=('H4',))
        self.seal(plan=plan, slides=slides)
        report = self.evaluate(plan=plan)['report']
        self.assertIsNone(report['case_metrics'][-1]['source_id'])
        self.assertEqual(report['aggregate_risks']['SOURCE']['status'], 'UNAVAILABLE_UNKNOWN_SOURCE')
        self.assertIsNone(report['aggregate_risks']['SOURCE']['arms'])
        self.assertIsNone(report['primary']['value'])
        self.assertEqual(report['independence']['unknown_patient_case_ids'], ['H4'])
        self.assertEqual(report['independence']['unknown_source_case_ids'], ['H4'])
        self.assertEqual(report['source_metrics'], [])

    def test_known_source_patient_union_forms_conservative_components(self):
        held = (('H1', 'q1', 'source_A', 1), ('H2', 'q1', 'source_B', 3),
            ('H3', 'q2', 'source_A', 1), ('H4', 'q3', 'source_C', 1))
        plan, slides = _plan(held)
        self.seal(plan=plan, slides=slides)
        report = self.evaluate(plan=plan)['report']
        self.assertEqual(report['aggregate_risks']['SOURCE']['status'], 'AVAILABLE_CONSERVATIVE_SOURCE_COMPONENTS')
        self.assertEqual([row['source_ids'] for row in report['source_metrics']],
            [['source_A', 'source_B'], ['source_C']])
        self.assertEqual(report['source_metrics'][0]['model_patient_ids'], ['q1', 'q2'])
        self.assertEqual(report['source_metrics'][0]['arms']['response_inverse'], 5.5)
        self.assertEqual(report['aggregate_risks']['SOURCE']['arms']['response_inverse'], 10.75)

    def test_known_alias_cannot_cross_patient_or_role(self):
        for aliases in (dict(B1=('same_person',), H1=('same_person',)),
                dict(H1=('same_person',), H3=('same_person',))):
            with self.subTest(aliases=aliases):
                with self.assertRaises(ValueError):
                    _plan(aliases=aliases)

    def test_truth_source_must_preserve_known_and_unknown_exactly(self):
        self.seal()
        with self.assertRaises(ValueError):
            self.evaluate(reader=lambda key: _truth(self.plan.case(key), source_override=None))
        held = list(HELD)
        held[0] = ('H1', 'q1', None, 1)
        plan, slides = _plan(held)
        self.seal('unknown', plan=plan, slides=slides)
        with self.assertRaises(ValueError):
            self.evaluate(plan=plan, name='unknown', output='unknown_eval',
                reader=lambda key: _truth(plan.case(key), source_override='invented_source'))

    def test_zero_comparator_has_explicit_undefined_status_without_epsilon(self):
        self.seal(comparator=[0.] * 4)
        report = self.evaluate()['report']
        self.assertEqual(report['primary']['status'], 'UNDEFINED_ZERO_COMPARATOR')
        self.assertIsNone(report['primary']['value'])
        self.assertIsNone(report['primary']['percent'])
        self.assertEqual(report['contrasts']['mean_case_relative']['status'], 'UNDEFINED_AT_LEAST_ONE_CASE_CONTRAST')
        self.assertEqual(report['contrasts']['mean_case_relative']['defined_cases'], 0)
        self.assertTrue(all(row['status'] == 'UNDEFINED_ZERO_COMPARATOR'
            for row in report['contrasts']['mean_case_relative']['case_values']))
        self.assertNotIn('pvalue', canonical(report).decode())
        self.assertNotIn('success', report)

    def test_mean_case_relative_and_aggregate_relative_remain_independent(self):
        plan, slides = _plan(aggregation='CASE', primary_contrast='MEAN_CASE_RELATIVE')
        self.seal(plan=plan, slides=slides, comparator=[0., 4., 1., 3.])
        report = self.evaluate(plan=plan)['report']
        self.assertEqual(report['primary']['status'], 'UNDEFINED_AT_LEAST_ONE_CASE_CONTRAST')
        self.assertEqual(report['contrasts']['relative_of_aggregate']['CASE']['status'], 'DEFINED')

    def test_only_new_four_arm_ids_are_admitted(self):
        self.assertEqual(ARM_IDS, ('response_inverse', 'full_F_direct', 'B_direct', 'B_eco'))
        writer = self.writer()
        with self.assertRaises(ValueError):
            writer.add('jco_query', self.slides['H1'], np.zeros((1, 2), dtype=np.float64))
        self.assertTrue((self.root / 'predictions' / 'FAILED.json').exists())

    def test_invalid_means_domain_and_dtype_fail_writer(self):
        invalid = (np.array([[np.nan, 1.]], dtype=np.float64),
            np.array([[-1., 1.]], dtype=np.float64), np.zeros((1, 2), dtype=np.float32))
        for index, values in enumerate(invalid):
            with self.subTest(index=index):
                writer = self.writer('invalid' + str(index))
                with self.assertRaises(ValueError):
                    writer.add(ARM_IDS[0], self.slides['H1'], values)

    def test_duplicate_prediction_and_changed_original_slide_fail(self):
        writer = self.writer()
        writer.add(ARM_IDS[0], self.slides['H1'], np.zeros((1, 2), dtype=np.float64))
        with self.assertRaises(ValueError):
            writer.add(ARM_IDS[0], self.slides['H1'], np.zeros((1, 2), dtype=np.float64))
        changed = make_slide('H1', 'q1', offset=.99, n=1)
        writer = self.writer('changed')
        with self.assertRaises(ValueError):
            writer.add(ARM_IDS[0], changed, np.zeros((1, 2), dtype=np.float64))

    def test_prediction_and_evaluation_roots_are_exclusive(self):
        (self.root / 'existing').mkdir()
        with self.assertRaises(FileExistsError):
            self.writer('existing')
        self.seal()
        calls = []
        with self.assertRaises(FileExistsError):
            self.evaluate(output='existing', reader=lambda key: calls.append(key))
        self.assertEqual(calls, [])

    def test_prediction_manifest_is_last_and_roster_order_is_deterministic(self):
        original = evaluation._write_json
        observed = []
        def inspect(path, value):
            if path.name == 'manifest.json':
                observed.append(path)
                self.assertFalse(path.exists())
                self.assertEqual(len(list(path.parent.glob('prediction_*.npy'))), 4 * len(HELD))
            return original(path, value)
        with patch.object(evaluation, '_write_json', side_effect=inspect):
            _, result = self.seal()
        self.assertEqual(len(observed), 1)
        expected = [(key, arm) for key in self.plan.held_case_ids for arm in ARM_IDS]
        self.assertEqual([(row['case_id'], row['arm_id']) for row in result['manifest']['records']], expected)

    def test_evaluation_manifest_is_last_after_original_arrays_and_report(self):
        self.seal()
        original = evaluation._write_json
        observed = []
        def inspect(path, value):
            if path.name == 'manifest.json':
                observed.append(path)
                self.assertTrue((path.parent / 'report.json').is_file())
                self.assertEqual(len(list(path.parent.glob('truth_*.npy'))), 2 * len(HELD))
                self.assertFalse(path.exists())
            return original(path, value)
        with patch.object(evaluation, '_write_json', side_effect=inspect):
            self.evaluate()
        self.assertEqual(len(observed), 1)

    def test_forged_prediction_source_slide_panel_model_and_complete_are_rejected(self):
        changes = (lambda m: m['records'][0].update(source_id='foreign'),
            lambda m: m['records'][0].update(slide_identity='0' * 64),
            lambda m: m['records'][0].update(panel_identity='0' * 64),
            lambda m: m['records'][0].update(model_identity='0' * 64),
            lambda m: m.update(complete=1),
            lambda m: m['records'][0].update(gene_ids=['g1', 'g0']))
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                name = 'forged' + str(index)
                self.seal(name)
                path = self.root / name / 'manifest.json'
                manifest = _json(path)
                change(manifest)
                _reseal(path, manifest)
                calls = []
                with self.assertRaises(ValueError):
                    self.evaluate(name=name, output='unused' + str(index), reader=lambda key: calls.append(key))
                self.assertEqual(calls, [])

    def test_forged_saved_plan_binding_is_rejected(self):
        self.seal()
        self.evaluate()
        path = self.root / 'evaluation' / 'manifest.json'
        manifest = _json(path)
        manifest['study_metadata']['study_id'] = 'changed_plan'
        _reseal(path, manifest)
        with self.assertRaises(ValueError):
            score_saved(path.parent)

    def test_code_source_refs_are_pinned_and_strict(self):
        _, receipt = self.seal()
        refs = receipt['manifest']['code_refs']
        self.assertEqual(set(refs), set(evaluation.SOURCE_NAMES))
        self.assertTrue(all(len(value) == 64 for value in refs.values()))
        path = self.root / 'predictions' / 'manifest.json'
        manifest = _json(path)
        manifest['code_refs'][evaluation.SOURCE_NAMES[0]] = 'unknown'
        _reseal(path, manifest)
        with self.assertRaises(ValueError):
            preflight_prediction_set(self.plan, path.parent)

    def test_saved_report_risk_forgery_is_independently_rejected(self):
        self.seal()
        self.evaluate()
        directory = self.root / 'evaluation'
        report_path = directory / 'report.json'
        report = _json(report_path)
        report['aggregate_risks']['PATIENT']['arms']['response_inverse'] += 1.
        _reseal(report_path, report)
        manifest_path = directory / 'manifest.json'
        manifest = _json(manifest_path)
        manifest['report_file'] = _byte_record(report_path)
        _reseal(manifest_path, manifest)
        with self.assertRaises(ValueError):
            score_saved(directory)

    def test_boolean_cannot_impersonate_zero_in_saved_report(self):
        self.seal(primary=[0.] * 4)
        self.evaluate()
        directory = self.root / 'evaluation'
        report_path = directory / 'report.json'
        report = _json(report_path)
        report['aggregate_risks']['PATIENT']['arms']['response_inverse'] = False
        _reseal(report_path, report)
        manifest_path = directory / 'manifest.json'
        manifest = _json(manifest_path)
        manifest['report_file'] = _byte_record(report_path)
        _reseal(manifest_path, manifest)
        with self.assertRaises(ValueError):
            score_saved(directory)

    def test_noncanonical_boolean_npy_bytes_are_rejected_before_coercion(self):
        self.seal()
        self.evaluate()
        directory = self.root / 'evaluation'
        manifest_path = directory / 'manifest.json'
        manifest = _json(manifest_path)
        record = manifest['truth_records'][0]['M']
        path = directory / record['name']
        raw = bytearray(path.read_bytes())
        stream = io.BytesIO(raw)
        self.assertEqual(np.lib.format.read_magic(stream), (1, 0))
        np.lib.format.read_array_header_1_0(stream)
        offset = stream.tell()
        raw[offset] = 2  # NumPy would coerce this to True without raw-byte checking.
        path.write_bytes(raw)
        record.update(sha256=sha256(raw).hexdigest(), data_sha256=sha256(raw[offset:]).hexdigest())
        _reseal(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, 'Canonical bool'):
            score_saved(directory)

    def test_saved_truth_array_state_forgery_is_rejected(self):
        self.seal()
        self.evaluate()
        directory = self.root / 'evaluation'
        path = directory / 'manifest.json'
        manifest = _json(path)
        record = manifest['truth_records'][0]['Y']
        values = np.load(directory / record['name'], allow_pickle=False)
        values[0, 1] += 1.
        _replace_array(directory, record, values)
        _reseal(path, manifest)
        with self.assertRaises(ValueError):
            score_saved(directory)

    def test_saved_truth_read_counts_require_exact_integer_one(self):
        self.seal()
        self.evaluate()
        path = self.root / 'evaluation' / 'manifest.json'
        manifest = _json(path)
        manifest['truth_read_calls']['H1'] = True
        _reseal(path, manifest)
        with self.assertRaises(ValueError):
            score_saved(path.parent)

    def test_invalid_actual_npy_shape_dtype_and_order_are_rejected(self):
        invalid = (np.zeros((2, 1), dtype=np.float64), np.zeros((1, 2), dtype=np.int64),
            np.asfortranarray(np.zeros((3, 2), dtype=np.float64)))
        for index, values in enumerate(invalid):
            with self.subTest(index=index):
                name = 'header' + str(index)
                self.seal(name)
                path = self.root / name / 'manifest.json'
                manifest = _json(path)
                target = 4 if index == 2 else 0  # H2 has a genuine nontrivial Fortran axis.
                _replace_array(path.parent, manifest['records'][target]['array'], values)
                _reseal(path, manifest)
                with self.assertRaises(ValueError):
                    preflight_prediction_set(self.plan, path.parent)

    def test_array_allocation_bound_and_boolean_bytes_metadata_are_strict(self):
        for index, bad in enumerate((True, evaluation.MAX_ARCHIVE_BYTES + 1)):
            with self.subTest(bad=bad):
                name = 'bounds' + str(index)
                self.seal(name)
                path = self.root / name / 'manifest.json'
                manifest = _json(path)
                manifest['records'][0]['array']['bytes'] = bad
                _reseal(path, manifest)
                with self.assertRaises(ValueError):
                    preflight_prediction_set(self.plan, path.parent)

    def test_unknown_inventory_and_failure_marker_make_outputs_unloadable(self):
        self.seal()
        self.evaluate()
        directory = self.root / 'evaluation'
        (directory / 'unknown.npy').write_bytes(b'unregistered')
        with self.assertRaises(ValueError):
            score_saved(directory)
        (directory / 'unknown.npy').unlink()
        (directory / 'FAILED.json').write_bytes(b'{}')
        with self.assertRaises(ValueError):
            score_saved(directory)

    def test_expired_writer_and_evaluator_cannot_access_truth(self):
        with self.assertRaises(TimeoutError):
            self.writer(deadline=time.monotonic() - 1.)
        self.assertFalse((self.root / 'predictions').exists())
        self.seal()
        calls = []
        with self.assertRaises(TimeoutError):
            self.evaluate(reader=lambda key: calls.append(key), deadline=time.monotonic() - 1.)
        self.assertEqual(calls, [])

    def test_deadline_after_copy_prevents_first_truth_callback(self):
        self.seal()
        clock, calls = [10.], []
        original = evaluation._write_json
        def write_and_expire(path, value):
            result = original(path, value)
            if path.name == 'prediction_manifest.json':
                clock[0] = 21.
            return result
        with patch('time.monotonic', side_effect=lambda: clock[0]):
            with patch.object(evaluation, '_write_json', side_effect=write_and_expire):
                with self.assertRaises(TimeoutError):
                    self.evaluate(reader=lambda key: calls.append(key), deadline=20.)
        self.assertEqual(calls, [])
        self.assertTrue((self.root / 'evaluation' / 'FAILED.json').exists())

    def test_deadline_during_truth_preserves_partial_receipt_without_seal(self):
        self.seal()
        clock, calls = [10.], []
        def reader(key):
            calls.append(key)
            truth = _truth(self.plan.case(key))
            clock[0] = 21.
            return truth
        with patch('time.monotonic', side_effect=lambda: clock[0]):
            with self.assertRaises(TimeoutError):
                self.evaluate(reader=reader, deadline=20.)
        self.assertEqual(calls, ['H1'])
        self.assertFalse((self.root / 'evaluation' / 'manifest.json').exists())
        failure = _json(self.root / 'evaluation' / 'FAILED.json')
        self.assertEqual(failure['truth_read_calls']['H1'], 1)

    def test_exact_plan_and_truth_types_are_required(self):
        with self.assertRaises(TypeError):
            PredictionWriter(object(), self.root / 'badplan', panel_gene_ids=GENES,
                panel_identity=PANEL_ID, model_refs=MODEL_REFS)
        self.seal()
        with self.assertRaises(TypeError):
            self.evaluate(reader=lambda key: dict(case_id=key))


if __name__ == '__main__':
    unittest.main()
