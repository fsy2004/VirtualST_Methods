"""Authored evaluator boundary contracts on invented H and counts; NO neural fit.

These methods were written without importing/compiling/executing this module.
ROOT alone executes after all registered source writers have explicitly stopped.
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

from paradigm_fixture import make_batch, VIEW_RECIPE
from virtualst.native_paradigm_v001 import evaluation
from virtualst.native_paradigm_v001.contracts import ARM_IDS, canonical, identity
from virtualst.native_paradigm_v001.data import CaseIdentity, NativeStudyPlan, NativeTruth
from virtualst.native_paradigm_v001.evaluation import (
    PredictionWriter, preflight_prediction_set, evaluate_saved_predictions, score_saved,
)


GENES = ('g0', 'g1')
PANEL_ID = identity(dict(kind='CONSTRUCTED_B_ONLY_PANEL_NOT_A_FITTED_STUDY', genes=list(GENES)))
MODEL_REFS = {arm: identity(dict(kind='CONSTRUCTED_NO_FIT_MODEL_REFERENCE', arm_id=arm)) for arm in ARM_IDS}
HELD = (('H1', 'q1', 'source_A', 1), ('H2', 'q1', 'source_A', 3),
    ('H3', 'q2', 'source_A', 1), ('H4', 'q3', 'source_B', 1))


def _case(case_id, patient, source, role, n=1, **changes):
    options = dict(role=role, assay_id='invented_native_capture',
        native_support_convention='declared_original_native_support',
        support_ids=tuple('s' + str(index) for index in range(n)),
        input_recipe_id=VIEW_RECIPE.identity)
    options.update(changes)
    return CaseIdentity(case_id, patient, source, **options)


def _plan(held=HELD, *, changes=None, **protocol_changes):
    records = [_case('B1', 'b1', 'training_source', 'B'),
        _case('B2', 'b2', 'training_source', 'B'), _case('C1', 'c1', 'training_source', 'C')]
    for case_id, patient, source, n in held:
        records.append(_case(case_id, patient, source, 'HELD', n,
            **((changes or {}).get(case_id, {}))))
    protocol = dict(assessment_kind='CONSTRUCTED', aggregation='SOURCE',
        primary_arm='jco_query', comparator_arm='full_F_direct',
        primary_contrast='RELATIVE_OF_AGGREGATE', allow_unknown_independence=True)
    protocol.update(protocol_changes)
    return NativeStudyPlan(records, study_id='invented_evaluator_contract', protocol=protocol)


def _truth(case, *, extra_gene=True, missing_panel=False, empty_panel=False, extra_support=False):
    # ORIGINAL truth has reversed support/gene order and a measurable extra gene.
    supports = tuple(reversed(case.support_ids)) + (('foreign_support',) if extra_support else ())
    genes = ('extra_gene', 'g1', 'g0') if extra_gene else ('g1', 'g0')
    if missing_panel: genes = tuple(gene for gene in genes if gene != 'g0')
    Y = np.zeros((len(supports), len(genes)), dtype=np.float64)
    M = np.ones(Y.shape, dtype=np.bool_)
    if extra_gene: Y[:, genes.index('extra_gene')] = 11.
    if empty_panel:
        for gene in GENES:
            if gene in genes: Y[:, genes.index(gene)] = np.nan; M[:, genes.index(gene)] = False
    return NativeTruth(Y, M, case_id=case.case_id, support_ids=supports,
        gene_ids=genes, source_id=case.source_id)


def _read_json(path): return json.loads(path.read_bytes())


def _reseal_json(path, value):
    value['identity'] = identity({key: item for key, item in value.items() if key != 'identity'})
    path.write_bytes(canonical(value))


def _replace_array(directory, record, values):
    stream = io.BytesIO(); np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
    raw = stream.getvalue(); (directory / record['name']).write_bytes(raw)
    record.update(shape=list(values.shape), dtype=values.dtype.name, bytes=len(raw),
        sha256=sha256(raw).hexdigest(), data_sha256=sha256(values.tobytes(order='C')).hexdigest())


def _json_byte_record(path):
    raw = path.read_bytes()
    return dict(name=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest())


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = _plan()
        cls.images = {case_id: make_batch(case_id, patient, n=n)
            for case_id, patient, _, n in HELD}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='native_paradigm_evaluation_')
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def writer(self, name='predictions', *, study=None, **changes):
        study = self.study if study is None else study
        options = dict(panel_gene_ids=GENES, panel_identity=PANEL_ID,
            model_refs=MODEL_REFS, input_recipe_id=study.input_recipe_id)
        options.update(changes)
        return PredictionWriter(study, self.root / name, **options)

    def seal(self, name='predictions', *, study=None, primary=None, comparator=None):
        study = self.study if study is None else study
        primary = [1., 3., 2., 4.] if primary is None else primary
        comparator = [2., 4., 1., 3.] if comparator is None else comparator
        writer = self.writer(name, study=study)
        # Deliberately add out of order; the complete public manifest is deterministic.
        for index in reversed(range(len(study.held_case_ids))):
            case_id = study.held_case_ids[index]; case = study.case(case_id)
            image = self.images[case_id]
            for arm in reversed(ARM_IDS):
                level = primary[index] if arm == 'jco_query' else comparator[index]
                writer.add(arm, image, np.full((len(case.support_ids), len(GENES)), level, dtype=np.float64))
        return writer, writer.finish()

    def evaluate(self, *, study=None, name='predictions', output='evaluation', truth_reader=None):
        study = self.study if study is None else study
        truth_reader = (lambda case_id: _truth(study.case(case_id))) if truth_reader is None else truth_reader
        return evaluate_saved_predictions(study, self.root / name, self.root / output, truth_reader=truth_reader)

    def test_incomplete_seal_cannot_reach_throwing_truth_reader(self):
        writer = self.writer(); writer.add(ARM_IDS[0], self.images['H1'], np.zeros((1, 2), dtype=np.float64))
        calls = []
        def forbidden(case_id): calls.append(case_id); raise AssertionError('premature truth access')
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.evaluate(truth_reader=forbidden)
        self.assertEqual(calls, [])
        with self.assertRaises(ValueError): writer.finish()
        self.assertTrue((self.root / 'predictions' / 'FAILED.json').is_file())
        with self.assertRaises((ValueError, FileNotFoundError)):
            preflight_prediction_set(self.study, self.root / 'predictions')

    def test_complete_all_five_seal_precedes_first_throwing_truth_and_failure_is_unloadable(self):
        _, manifest = self.seal(); calls = []
        class ReachedAfterSeal(RuntimeError): pass
        def throwing(case_id):
            prepared = preflight_prediction_set(self.study, self.root / 'predictions')
            self.assertEqual(prepared['manifest'], manifest)
            self.assertEqual(len(prepared['records']), 5 * len(HELD))
            copied = self.root / 'evaluation'
            self.assertTrue((copied / 'prediction_manifest.json').is_file())
            self.assertTrue(all((copied / row['array']['name']).is_file() for row in prepared['records']))
            calls.append(case_id); raise ReachedAfterSeal('expected constructed barrier')
        with self.assertRaises(ReachedAfterSeal): self.evaluate(truth_reader=throwing)
        self.assertEqual(calls, ['H1'])
        self.assertTrue((self.root / 'evaluation' / 'FAILED.json').is_file())
        self.assertFalse((self.root / 'evaluation' / 'manifest.json').exists())
        with self.assertRaises((ValueError, FileNotFoundError)): score_saved(self.root / 'evaluation')

    def test_bad_last_prediction_hash_domain_axes_ids_and_inventory_make_zero_truth_calls(self):
        self.seal()
        for fault in ('hash', 'negative', 'nonfinite', 'shape', 'header_shape', 'header_dtype',
                'panel_order', 'case_id', 'model_reference', 'H_inputs', 'recipe', 'unknown_file'):
            with self.subTest(fault=fault):
                target = self.root / ('bad_' + fault); shutil.copytree(self.root / 'predictions', target)
                manifest = _read_json(target / 'manifest.json'); last = manifest['records'][-1]
                if fault == 'hash':
                    path = target / last['array']['name']; path.write_bytes(path.read_bytes()[:-1] + b'X')
                elif fault in ('negative', 'nonfinite', 'shape', 'header_shape', 'header_dtype'):
                    value = np.ones((1, 2), dtype=np.float64)
                    if fault == 'negative': value[0, 1] = -1.
                    if fault == 'nonfinite': value[0, 1] = np.nan
                    if fault in ('shape', 'header_shape'): value = value.T.copy()
                    if fault == 'header_dtype': value = value.astype(np.int64)
                    _replace_array(target, last['array'], value)
                    if fault == 'header_shape': last['array']['shape'] = [1, 2]
                    if fault == 'header_dtype': last['array']['dtype'] = 'float64'
                elif fault == 'panel_order': last['gene_ids'].reverse()
                elif fault == 'case_id': last['case_id'] = 'H1'
                elif fault == 'model_reference': last['model_identity'] = identity(dict(other='model'))
                elif fault == 'H_inputs': last['H_identity'] = identity(dict(other='H'))
                elif fault == 'recipe': last['input_recipe_id'] = identity(dict(other='recipe'))
                else: (target / 'undeclared.txt').write_text('extra', encoding='utf-8')
                _reseal_json(target / 'manifest.json', manifest)
                calls = []
                def forbidden(case_id): calls.append(case_id); raise AssertionError('truth barrier failed')
                with self.assertRaises(ValueError):
                    self.evaluate(name=target.name, output='result_' + fault, truth_reader=forbidden)
                self.assertEqual(calls, [])

    def test_truth_is_called_exactly_once_and_original_axes_survive_saved_only_recheck(self):
        self.seal(); calls = {case_id: 0 for case_id in self.study.held_case_ids}
        original = {}
        def reader(case_id):
            calls[case_id] += 1
            self.assertEqual(calls[case_id], 1)
            truth = _truth(self.study.case(case_id)); original[case_id] = truth.metadata(); return truth
        result = self.evaluate(truth_reader=reader)
        self.assertTrue(result['complete']); self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(calls, {case_id: 1 for case_id in calls})
        self.assertEqual(result['truth_read_calls'], calls)
        manifest = _read_json(self.root / 'evaluation' / 'manifest.json')
        self.assertEqual({row['case_id']: row['truth_metadata'] for row in manifest['truth_records']}, original)
        self.assertEqual(manifest['truth_records'][1]['Y']['shape'], [3, 3])
        self.assertEqual(manifest['truth_records'][1]['truth_metadata']['support_ids'], ['s2', 's1', 's0'])
        # No original prediction path, held reader or model handle remains available.
        shutil.rmtree(self.root / 'predictions')
        with patch.object(evaluation, 'preflight_prediction_set', side_effect=AssertionError('original access')):
            self.assertEqual(score_saved(self.root / 'evaluation'), result['report'])
        self.assertEqual(calls, {case_id: 1 for case_id in calls})

    def test_unequal_case_patient_source_weights_use_pooled_patient_denominators(self):
        self.seal(); report = self.evaluate()['report']; primary = 'jco_query'; comparator = 'full_F_direct'
        self.assertEqual([row['arms'][primary]['n_obs'] for row in report['case_metrics']], [2, 6, 2, 2])
        patients = {row['model_patient_id']: row for row in report['patient_metrics']}
        self.assertEqual(patients['q1']['arms'][primary], dict(sse=56., n_obs=8, risk=7.))
        self.assertEqual(patients['q1']['arms'][comparator], dict(sse=104., n_obs=8, risk=13.))
        risks = report['aggregate_risks']
        self.assertEqual(risks['CASE']['arms'][primary], 7.5)
        self.assertEqual(risks['PATIENT']['arms'][primary], 9.)
        self.assertEqual(risks['SOURCE']['arms'][primary], 10.75)
        self.assertEqual(risks['SOURCE']['arms'][comparator], 8.)
        self.assertEqual(report['primary']['value'], 1. - 10.75 / 8.)
        source_A = next(row for row in report['source_metrics'] if row['source_ids'] == ['source_A'])
        self.assertEqual(source_A['model_patient_ids'], ['q1', 'q2'])
        self.assertEqual(source_A['arms'][primary], 5.5)
        self.assertIn('sum_case_in_model_patient', report['risk_formulas']['patient'])

    def test_mean_case_relative_and_relative_of_aggregate_are_separate_explicit_formulas(self):
        study = _plan(aggregation='CASE', primary_contrast='MEAN_CASE_RELATIVE')
        self.seal(study=study); report = self.evaluate(study=study)['report']
        mean = (.75 + (1. - 9. / 16.) + (1. - 4.) + (1. - 16. / 9.)) / 4.
        contrasts = report['contrasts']
        self.assertAlmostEqual(contrasts['mean_case_relative']['value'], mean)
        self.assertEqual(contrasts['relative_of_aggregate']['CASE']['value'], 0.)
        self.assertAlmostEqual(report['primary']['value'], mean)
        self.assertNotEqual(contrasts['mean_case_relative']['value'], contrasts['relative_of_aggregate']['CASE']['value'])

    def test_zero_comparator_is_undefined_without_epsilon_threshold_or_pvalue(self):
        study = _plan(aggregation='CASE', primary_contrast='MEAN_CASE_RELATIVE')
        self.seal(study=study, comparator=[0., 0., 0., 0.])
        report = self.evaluate(study=study)['report']; contrasts = report['contrasts']
        self.assertEqual(contrasts['mean_case_relative']['status'], 'UNDEFINED_AT_LEAST_ONE_CASE_CONTRAST')
        self.assertEqual(contrasts['mean_case_relative']['defined_cases'], 0)
        self.assertIsNone(report['primary']['value']); self.assertIsNone(report['primary']['percent'])
        for value in contrasts['relative_of_aggregate'].values():
            self.assertEqual(value['status'], 'UNDEFINED_ZERO_COMPARATOR'); self.assertIsNone(value['value'])
        self.assertNotIn('pvalue', report); self.assertNotIn('screen_pass', report); self.assertNotIn('threshold', report)

    def test_known_patient_across_sources_unions_sources_without_duplicate_patient_weight(self):
        held = (HELD[0], ('H2', 'q1', 'source_B', 3), HELD[2], HELD[3])
        study = _plan(held); self.seal(study=study); report = self.evaluate(study=study)['report']
        self.assertEqual(report['aggregate_risks']['SOURCE']['status'], 'AVAILABLE_CONSERVATIVE_SOURCE_COMPONENTS')
        self.assertEqual(len(report['source_metrics']), 1)
        row = report['source_metrics'][0]
        self.assertEqual(row['source_ids'], ['source_A', 'source_B'])
        self.assertEqual(row['model_patient_ids'], ['q1', 'q2', 'q3'])
        self.assertEqual(row['arms']['jco_query'], 9.)

    def test_unknown_sources_remain_null_and_source_primary_unavailable(self):
        held = (('H1', 'q1', None, 1), ('H2', 'q1', None, 3), HELD[2], HELD[3])
        study = _plan(held); self.seal(study=study); report = self.evaluate(study=study)['report']
        self.assertEqual(report['aggregate_risks']['SOURCE']['status'], 'UNAVAILABLE_UNKNOWN_SOURCE')
        self.assertIsNone(report['aggregate_risks']['SOURCE']['arms'])
        self.assertEqual(report['independence']['unknown_source_case_ids'], ['H1', 'H2'])
        self.assertIsNone(report['primary']['value']); self.assertEqual(report['source_metrics'], [])
        self.assertEqual(report['case_metrics'][0]['source_id'], None)
        self.assertEqual(report['aggregate_risks']['PATIENT']['arms']['jco_query'], 9.)

    def test_alias_and_unknown_patient_groups_are_conservative_and_not_fabricated(self):
        changes = {'H1': dict(alias_ids=('known_alias_q1',)), 'H2': dict(alias_ids=('known_alias_q1',))}
        study = _plan(changes=changes); self.seal(study=study)
        self.assertEqual(len(self.evaluate(study=study)['report']['patient_metrics']), 3)
        bad = (HELD[0], ('H2', 'q_other', 'source_A', 3), HELD[2], HELD[3])
        with self.assertRaisesRegex(ValueError, 'COMMON model_patient_id'): _plan(bad, changes=changes)
        held = (('H1', None, 'source_A', 1), ('H2', None, 'source_A', 3), HELD[2], HELD[3])
        changes = {key: dict(split_group_id='q1', alias_ids=('known_alias_q1',)) for key in ('H1', 'H2')}
        unknown = _plan(held, changes=changes); self.seal('unknown', study=unknown)
        report = self.evaluate(study=unknown, name='unknown', output='unknown_result')['report']
        self.assertEqual(report['independence']['unknown_patient_case_ids'], ['H1', 'H2'])
        self.assertIsNone(report['identity_statuses'][0]['patient_id'])
        self.assertEqual(len(report['patient_metrics']), 3)
        self.assertEqual(report['independence']['inferential_claim'], 'NONE_DESCRIPTIVE_ONLY')

    def test_exact_support_and_panel_coverage_and_usable_each_case_are_required(self):
        self.seal()
        for fault in ('extra_support', 'missing_panel', 'empty_panel', 'source_mismatch'):
            with self.subTest(fault=fault):
                calls = []
                def reader(case_id):
                    calls.append(case_id); case = self.study.case(case_id)
                    if fault == 'source_mismatch':
                        truth = _truth(case); return NativeTruth(truth.Y, truth.M, case_id=case_id,
                            support_ids=truth.support_ids, gene_ids=truth.gene_ids, source_id='conflicting_source')
                    return _truth(case, **{fault: True})
                with self.assertRaises(ValueError): self.evaluate(output='bad_truth_' + fault, truth_reader=reader)
                self.assertEqual(calls, ['H1'])
                directory = self.root / ('bad_truth_' + fault)
                self.assertTrue((directory / 'FAILED.json').is_file())
                self.assertFalse((directory / 'manifest.json').exists())
        calls = []
        def last_empty(case_id):
            calls.append(case_id)
            return _truth(self.study.case(case_id), empty_panel=case_id == 'H4')
        with self.assertRaises(ValueError): self.evaluate(output='last_case_unusable', truth_reader=last_empty)
        self.assertEqual(calls, list(self.study.held_case_ids))
        self.assertTrue((self.root / 'last_case_unusable' / 'FAILED.json').is_file())
        self.assertFalse((self.root / 'last_case_unusable' / 'manifest.json').exists())

    def test_saved_only_report_and_original_truth_tampering_are_rejected_even_after_rehash(self):
        self.seal(); self.evaluate(); original = self.root / 'evaluation'
        for fault in ('report', 'truth', 'aligned_identity', 'call_boolean', 'unknown_file', 'failed_marker'):
            with self.subTest(fault=fault):
                target = self.root / ('saved_' + fault); shutil.copytree(original, target)
                manifest = _read_json(target / 'manifest.json')
                if fault == 'report':
                    report = _read_json(target / 'report.json'); report['primary']['value'] = .99
                    _reseal_json(target / 'report.json', report)
                    manifest['report_file'] = _json_byte_record(target / 'report.json')
                elif fault == 'truth':
                    row = manifest['truth_records'][-1]
                    values = np.zeros(tuple(row['Y']['shape']), dtype=np.float64)
                    values[:, 0] = 11.; values[:, 1:] = 3.
                    _replace_array(target, row['Y'], values)
                elif fault == 'aligned_identity': manifest['truth_records'][-1]['aligned_counts'] = '0' * 64
                elif fault == 'call_boolean': manifest['truth_read_calls']['H4'] = True
                elif fault == 'unknown_file': (target / 'unlisted.txt').write_text('extra', encoding='utf-8')
                else: (target / 'FAILED.json').write_text('{}', encoding='utf-8')
                _reseal_json(target / 'manifest.json', manifest)
                with self.assertRaises(ValueError): score_saved(target)

    def test_saved_bool_payload_requires_zero_one_bytes_before_numpy_boolean_coercion(self):
        self.seal(); self.evaluate(); target = self.root / 'evaluation'
        manifest = _read_json(target / 'manifest.json'); row = manifest['truth_records'][-1]
        record = row['M']; path = target / record['name']; raw = path.read_bytes()
        count = int(np.prod(record['shape'])); raw = raw[:-count] + b'\x02' + raw[-count + 1:]
        path.write_bytes(raw); record.update(sha256=sha256(raw).hexdigest(),
            data_sha256=sha256(raw[-count:]).hexdigest())
        _reseal_json(target / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'zero/one'): score_saved(target)

    def test_writer_failure_deadlines_and_postseal_misuse_never_create_or_damage_complete_seal(self):
        with self.assertRaises(TimeoutError): self.writer('expired', deadline=time.monotonic() - 1.)
        self.assertFalse((self.root / 'expired').exists())
        with self.assertRaises(ValueError): self.writer('nan_deadline', deadline=float('nan'))
        writer = self.writer('partial'); writer.add(ARM_IDS[0], self.images['H1'], np.zeros((1, 2), dtype=np.float64))
        with self.assertRaises(ValueError): writer.add(ARM_IDS[0], self.images['H1'], np.zeros((1, 2), dtype=np.float64))
        self.assertTrue((self.root / 'partial' / 'FAILED.json').is_file())
        self.assertFalse((self.root / 'partial' / 'manifest.json').exists())
        writer, sealed = self.seal()
        with self.assertRaises(ValueError): writer.finish()
        with self.assertRaises(ValueError): writer.add(ARM_IDS[0], self.images['H1'], np.zeros((1, 2), dtype=np.float64))
        with self.assertRaises(ValueError): writer.fail(RuntimeError('late misuse'))
        self.assertFalse((self.root / 'predictions' / 'FAILED.json').exists())
        self.assertEqual(preflight_prediction_set(self.study, self.root / 'predictions')['manifest'], sealed)
        interrupted = self.writer('expired_seal')
        for case_id in self.study.held_case_ids:
            for arm in ARM_IDS:
                interrupted.add(arm, self.images[case_id],
                    np.zeros((len(self.study.case(case_id).support_ids), 2), dtype=np.float64))
        with patch.object(evaluation, 'deadline_check', side_effect=TimeoutError('constructed seal deadline')):
            with self.assertRaises(TimeoutError): interrupted.finish()
        self.assertTrue((self.root / 'expired_seal' / 'FAILED.json').is_file())
        self.assertFalse((self.root / 'expired_seal' / 'manifest.json').exists())

    def test_expired_evaluation_and_midtruth_deadline_are_unloadable(self):
        self.seal(); calls = []
        def forbidden(case_id): calls.append(case_id); raise AssertionError('expired truth')
        with self.assertRaises(TimeoutError):
            evaluate_saved_predictions(self.study, self.root / 'predictions', self.root / 'expired',
                truth_reader=forbidden, deadline=time.monotonic() - 1.)
        self.assertEqual(calls, []); self.assertFalse((self.root / 'expired').exists())
        expired = [False]
        def check(_):
            if expired[0]: raise TimeoutError('constructed cooperative interruption')
        def reader(case_id):
            calls.append(case_id); expired[0] = True; return _truth(self.study.case(case_id))
        with patch.object(evaluation, 'deadline_check', side_effect=check), self.assertRaises(TimeoutError):
            self.evaluate(output='interrupted', truth_reader=reader)
        self.assertEqual(calls, ['H1'])
        self.assertTrue((self.root / 'interrupted' / 'FAILED.json').is_file())
        self.assertFalse((self.root / 'interrupted' / 'manifest.json').exists())


if __name__ == '__main__': unittest.main()
