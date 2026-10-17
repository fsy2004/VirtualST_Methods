"""Few literal micro seams; no actual model/learning/data or server invocation."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from virtualst.he_st_native_execution_v001.contracts import ExecutionError
from virtualst.he_st_native_micro_v001 import ARM_IDS, SCORE_CASES, RESULT_SCHEMA, SEAL_SCHEMA
from virtualst.he_st_native_micro_v001.backend import MicroBackend, initial_objective
from virtualst.he_st_native_micro_v001.fixture_backend import FixtureBackend
from virtualst.he_st_native_micro_v001.runner import run_pipeline, observation_gate
from test_card import prepare_fixture

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ['NATIVE_MICRO_PARENT_RUN'])
COUNTS = dict(constructed_pipelines=0, CLI_subprocesses=0, literal_objective_calls=0,
    actual_model_CUDA_optimizer_fit_server_calls=0)

def fixture(name):
    return prepare_fixture(root=ROOT, relative=(RUN/'fixtures'/name).relative_to(ROOT).as_posix())


class ParentChecks(unittest.TestCase):
    def test_three_fit_twelve_predictions_then_once_shared_truth(self):
        f = fixture('full')
        backend = FixtureBackend(); COUNTS['constructed_pipelines'] += 1
        result = run_pipeline(f['permit'], backend)
        self.assertEqual(result['schema'], RESULT_SCHEMA)
        self.assertEqual(set(result['models']), set(ARM_IDS))
        self.assertEqual(sum(map(len, result['predictions'].values())), 12)
        self.assertEqual(set(result['truths']), set(SCORE_CASES))
        kinds = [row[0] for row in backend.calls]
        self.assertEqual(kinds.count('fit'), 3); self.assertEqual(kinds.count('predict'), 12)
        self.assertLess(max(i for i, row in enumerate(kinds) if row == 'fit'), kinds.index('predict'))
        self.assertLess(max(i for i, row in enumerate(kinds) if row == 'predict'), kinds.index('held'))
        self.assertEqual([row[1] for row in backend.calls if row[0] == 'held'], list(SCORE_CASES))
        out = ROOT/f['card']['output_relative']
        seal = json.loads((out/'seal.json').read_text())
        self.assertEqual(seal['schema'], SEAL_SCHEMA)
        events = [json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
        stages = [row['stage'] for row in events]
        self.assertLess(stages.index('ALL_SUPPORT_PLANS_SEALED'), stages.index('MODEL_SEALED'))
        self.assertLess(stages.index('ALL_PREDICTIONS_SEALED'), stages.index('HELD_COUNTS_OPENED'))

    def test_failed_last_prediction_has_no_held_intake_or_primary(self):
        f = fixture('failure')
        class FailLast(FixtureBackend):
            def predict(self, arm, state, case_id, *args):
                if arm['id'] == ARM_IDS[-1] and case_id == SCORE_CASES[-1]:
                    raise ExecutionError('CONSTRUCTED_LAST_PREDICTION_FAILURE')
                return super().predict(arm, state, case_id, *args)
        backend = FailLast(); COUNTS['constructed_pipelines'] += 1
        with self.assertRaisesRegex(ExecutionError, 'CONSTRUCTED_LAST_PREDICTION_FAILURE'):
            run_pipeline(f['permit'], backend)
        self.assertFalse(any(row[0] == 'held' for row in backend.calls))
        output = ROOT/f['card']['output_relative']
        self.assertTrue((output/'failure.json').is_file())
        self.assertFalse((output/'finalresult.json').exists())
        self.assertFalse((output/'aggregate.json').exists())

    def test_three_arm_gate_rejects_missing_and_swapped_refs(self):
        models = {arm: dict(kind='model', arm_id=arm, card_id='c') for arm in ARM_IDS}
        predictions = {case: {arm: dict(kind='prediction', arm_id=arm, case_id=case, card_id='c')
            for arm in ARM_IDS} for case in SCORE_CASES}
        plan = dict(cases=[dict(case_id=case, support_ids=['s']) for case in SCORE_CASES])
        def verify(ref):
            return dict(source_key='literal', input_identity='i', image_identity='j', geometry_identity='g',
                support_ids=['s'], gene_ids=['G'], neighbor_pairs=[], order_identity='o')
        partial = deepcopy(predictions); partial['H1'].pop(ARM_IDS[-1])
        with self.assertRaises(ExecutionError):
            observation_gate('c', models, partial, verify_ref=verify, support_plan=plan)
        swapped = deepcopy(predictions); swapped['E1'][ARM_IDS[0]] = swapped['F1'][ARM_IDS[0]]
        with self.assertRaises(ExecutionError):
            observation_gate('c', models, swapped, verify_ref=verify, support_plan=plan)

    def test_real_backend_refuses_fixture_before_runtime(self):
        f = fixture('refuse')
        with patch('virtualst.he_st_native_micro_v001.backend.ActualRuntime', side_effect=AssertionError('runtime called')):
            with self.assertRaises(ExecutionError):
                MicroBackend().cuda_interface(f['permit'], RUN, SimpleNamespace())

    def test_initial_analytic_data_score_preserves_zero_and_missing(self):
        batch = SimpleNamespace(targets=np.array([[0., 2.], [1., np.nan]], dtype=np.float64),
            observed=np.array([[True, True], [True, False]]), weights=np.array([.5, .5]))
        proposal = dict(initialization={'epsilon_initialization_only': .01}, fit_objective_proposal={'kappa': 2.})
        COUNTS['literal_objective_calls'] += 1
        row = initial_objective(SimpleNamespace(means=np.array([1., 2.]), batch=batch), {'arm': 'mil'}, proposal)
        expected = .5*(4*math.log(5.02)-2*math.log(2.01)) + .5*(3*math.log(3.01)-math.log(1.01))
        self.assertAlmostEqual(row['value'], expected, places=12)
        self.assertIs(row['runtime_forward_evaluated'], False)
        self.assertEqual(row['kind'], 'ANALYTIC_INITIALIZED_CONSTANT_MEAN')

    def test_cli_actual_refusal_and_one_constructed_child(self):
        f = fixture('cli')
        env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONDONTWRITEBYTECODE='1')
        base = [sys.executable, '-B', '-m', 'virtualst.he_st_native_micro_v001.cli']
        common = ['--root', str(ROOT), '--card', str(ROOT/f['card_path']), '--release', str(ROOT/f['release_path'])]
        COUNTS['CLI_subprocesses'] += 1
        rejected = subprocess.run(base+['run']+common, capture_output=True, text=True, cwd=ROOT, env=env, timeout=15)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertFalse((ROOT/f['card']['output_relative']).exists())
        COUNTS['CLI_subprocesses'] += 1
        completed = subprocess.run(base+['fixture']+common, capture_output=True, text=True, cwd=ROOT, env=env, timeout=30)
        (RUN/'CLI_stdout.txt').write_text(completed.stdout); (RUN/'CLI_stderr.txt').write_text(completed.stderr)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads((ROOT/f['card']['output_relative']/'supervisor_result.json').read_text())
        self.assertEqual(report['status'], 'PASS'); self.assertEqual(report['child_launches'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
