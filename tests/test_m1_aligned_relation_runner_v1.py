"""One bounded root receipt: five fit mocks and one failure-egress mock.

Pure gate arithmetic adds no fit/solve and is reported separately. No learner,
data payload, old scientific source or resource fixture is imported/executed.
"""
import importlib.util
import json
import pathlib
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('new_aligned_runner', ROOT/'src/run_m1_aligned_relation_real_v1.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class MockProvider:
    def __init__(self):
        self.events = []
        self.images = {p: {'patient': p, 'native_ids': ('0', '1')}
                       for p in runner.PATIENTS}

    def image(self, patient):
        self.events.append(('IMAGE', patient))
        return self.images[patient]

    def fit_truth(self, fitting):
        self.events.append(('F_TRUTH', tuple(fitting)))
        return {p: {'patient': p, 'native_ids': ('0', '1')}
                for p in fitting}

    def tuner_truth(self, held):
        self.events.append(('TUNER_TRUTH', held))
        return {'patient': runner.tuner_for(held)}

    def evaluation_truth(self, held):
        self.events.append(('EVALUATION_TRUTH', held))
        return {'patient': held}

    def report(self, patient):
        return {'patient': patient, 'available': patient in runner.PRIMARY_PATIENTS,
                'operator': np.array([1., -1.]),
                'observation': {'relative_depth_gradient': .02}}


class MockLearner:
    def __init__(self):
        self.calls = []

    def prepare(self, images, truth, fitting, counters):
        counters['callbacks_started'] = counters.get('callbacks_started', 0)+1
        counters['baseline_fit_callbacks'] = counters.get('baseline_fit_callbacks', 0)+1
        if tuple(images) != tuple(fitting) or tuple(truth) != tuple(fitting):
            raise AssertionError('Only exact fitting inputs accepted')
        self.calls.append(('PREPARE', tuple(fitting)))
        return {'fit_ids': tuple(fitting)}

    def fit(self, prep, arm, ridge_lambda, counters):
        counters['callbacks_started'] = counters.get('callbacks_started', 0)+1
        counters['correction_fit_callbacks'] = counters.get('correction_fit_callbacks', 0)+1
        self.calls.append(('FIT', prep['fit_ids'], arm, ridge_lambda))
        return {'fit_ids': prep['fit_ids'], 'arm': arm, 'lambda': ridge_lambda}

    def predict(self, model, image, counters):
        self.calls.append(('PREDICT', model['fit_ids'], image['patient']))
        if image['patient'] in model['fit_ids']:
            raise AssertionError('This fixture must predict held/tuner only')
        field = np.array([.002, .002])
        return {'patient': image['patient'], 'native_ids': image['native_ids'],
                'raw_field': field, 'clipped_field': field.copy(), 'status': 'CERTIFIED_FINITE_FIELD'}

    def model_state(self, model):
        return {'arrays': {'coef': np.zeros(1)}, 'metadata': model}


class RootReceipt(unittest.TestCase):
    def test_one_budgeted_execution(self):
        ledger = {'fit_mocks': 0, 'egress_mocks': 0, 'gate_arithmetic_calls': 0,
                  'scientific_fits': 0, 'linear_solve_oracles': 0, 'resource_invocations': 0}
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as task_tmp:
            out = pathlib.Path(task_tmp)
            provider, learner, counters = MockProvider(), MockLearner(), {}
            engine = runner.Engine(out, lambda: None, learner, provider, np, counters)
            score = engine.select('A1', runner.CANDIDATE)
            self.assertTrue(score['available'])
            self.assertEqual(counters['callbacks_started'], 5)
            self.assertEqual(counters['baseline_fit_callbacks'], 2)
            self.assertEqual(counters['correction_fit_callbacks'], 3)
            ledger['fit_mocks'] = 5
            inner, outer, tuner = runner.roles_for('A1')
            self.assertEqual(tuner, 'B1')
            self.assertEqual(learner.calls[0], ('PREPARE', inner))
            fits = [v for v in learner.calls if v[0] == 'FIT']
            self.assertEqual([v[3] for v in fits], [.01, .1, .01])
            self.assertEqual(fits[-1][1], outer)
            self.assertEqual(engine.selections[0]['selected_slot'], 0)
            self.assertEqual(engine.selections[0]['tie_rule'], 'FIRST_EXACT_MINIMUM')
            self.assertNotIn('A1', inner)
            self.assertNotIn('B1', inner)
            self.assertNotIn('A1', outer)
            self.assertEqual(engine.select('A1', runner.CANDIDATE), score)
            self.assertEqual(counters['callbacks_started'], 5)
            self.assertEqual(len(engine.prep_journal), 2)
            self.assertEqual(len(engine.fit_journal), 3)
            self.assertEqual(len(engine.prediction_journal), 3)
            self.assertEqual(len(engine.selections), 1)
            saved = json.loads((out/'engine_journal.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['selections'][0]['selected_lambda'], .01)
            # Six (not spot-level) independent decision inputs and all8 rows.
            rows = {p: {'data_available': p in runner.PRIMARY_PATIENTS,
                        'arms': {runner.ROW: {'available': p in runner.PRIMARY_PATIENTS, 'squared_error': 1.},
                                 runner.CANDIDATE: {'available': p in runner.PRIMARY_PATIENTS, 'squared_error': .2}}}
                    for p in runner.PATIENTS}
            good = runner.evaluate_gate(rows, (runner.ROW,))
            ledger['gate_arithmetic_calls'] += 1
            self.assertTrue(good['passed'])
            self.assertEqual(good['comparisons'][runner.ROW]['strict_wins'], 6)
            for p, value in zip(runner.PRIMARY_PATIENTS, [.1, .1, 1.2, 1.2, 1.2, 1.2]):
                rows[p]['arms'][runner.CANDIDATE]['squared_error'] = value
            bad = runner.evaluate_gate(rows, (runner.ROW,))
            ledger['gate_arithmetic_calls'] += 1
            self.assertFalse(bad['passed'])
            self.assertLess(bad['comparisons'][runner.ROW]['candidate_mse'], .9)
            self.assertEqual(bad['comparisons'][runner.ROW]['strict_wins'], 2)
            unknown = runner.evaluate_gate(rows, (runner.ROW, 'NATIVE28'))
            ledger['gate_arithmetic_calls'] += 1
            self.assertEqual(unknown['decision'], 'UNCERTAIN_COMPUTATION_NOT_EFFICACY')
            rows['A1']['data_available'] = False
            with self.assertRaises(ValueError):
                runner.evaluate_gate(rows, (runner.ROW,))
            ledger['gate_arithmetic_calls'] += 1
            # One additional egress mock: invalid JSON cannot be silently saved.
            ledger['egress_mocks'] = 1
            with self.assertRaises(ValueError):
                runner.save(out/'nonfinite_failure.json', {'loss': float('nan')})
            self.assertFalse((out/'nonfinite_failure.json').exists())
            self.assertEqual(ledger['fit_mocks']+ledger['egress_mocks'], 6)
        receipt = ROOT/'work/research_20261002/root_guarded/aligned_runner_small_receipt_v001.json'
        self.assertFalse(receipt.exists(), 'No repeated receipt execution allowed')
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({'status': 'PASSED', 'root_callbacks': 6,
                                       'ledger': ledger, 'coverage': [
                                           'ExactF input dictionaries/tuner-excluded inner/held-excluded outer',
                                           'Two inner lambdas/first exact tie/only selected outer lambda',
                                           'Exact cache reuse adds no fit',
                                           'Six-patient conjunction and missing-control uncertainty',
                                           'Failure JSON egress rejects nonfinite value'],
                                       'limits': 'Mocks/pure arithmetic only; realrun/provider/caps release and fullresource not tested.'},
                                      indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
