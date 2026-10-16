"""Genuine NEW verifier/CLI/runner integration on invented disk payloads only."""
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import runner_fixture as fixture
from virtualst.method_construction_20261016.query_adaptive_v002 import cli, release, runner
from virtualst.method_construction_20261016.query_pilot_v001.learning import WeightedPCAProjection


class AdaptiveRunnerChecks(unittest.TestCase):
    def new_fixture(self):
        fixture.OWNED_WORK.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=fixture.OWNED_WORK, prefix='invented_runner_'))
        path, digest = fixture.make_fixture(root)
        return root, path, digest

    def test_01_genuine_cli_complete_pipeline_and_postprediction_scoring(self):
        root, path, digest = self.new_fixture()
        seen = []
        actual = runner._load_cached_controls
        def after_all_predictions(verified, coverage):
            for case in ('E1', 'F1', 'G2', 'H1'):
                self.assertTrue((verified.output_dir / 'predictions' / (case + '_predictions.json')).is_file())
            seen.append('all4persisted')
            return actual(verified, coverage)
        console = io.StringIO()
        with patch.object(WeightedPCAProjection, 'fit', side_effect=AssertionError('Inherited PCA must never refit')):
            with patch.object(runner, '_load_cached_controls', side_effect=after_all_predictions):
                with redirect_stdout(console):
                    status = cli.main(['--config', str(path), '--expected-sha256', digest], _fixture_root=root)
        self.assertEqual(status, 0, console.getvalue())
        printed = json.loads(console.getvalue())
        output = root / 'exclusive_output'
        result = json.loads((output / 'result.json').read_text())
        self.assertEqual(printed['status'], 'ADAPTIVE_ACTUAL_COMPLETE')
        self.assertFalse(printed['scientific_evidence'])
        self.assertFalse(result['scientific_evidence'])
        self.assertEqual(result['input_material_kind'], 'invented_disk_fixture')
        self.assertEqual(result['costs']['fit_object_count'], 4)
        self.assertEqual(result['costs']['learned_component_count'], 8)
        self.assertEqual(result['costs']['closed_solves'], 1)
        self.assertEqual(result['costs']['scientific_calls'], 0)
        self.assertEqual(result['costs']['scientific_fit_count'], 0)
        self.assertEqual(result['costs']['scientific_optimizer_updates'], 0)
        self.assertEqual(result['costs']['optimizer_updates'], result['costs']['projected_gradient_accepted_steps'])
        self.assertEqual(result['costs']['new_deployment_FW_iterations'], 0)
        self.assertEqual(result['held_simulator_decoded_once_cases'], ['E1', 'F1', 'G2', 'H1'])
        self.assertEqual(set(result['primary_source_equal_design_MSE']), set(release.ARMS))
        self.assertEqual(len(result['screen']['comparisons']), 12)
        self.assertEqual(seen, ['all4persisted'])
        events = result['events']
        seal = events.index('ALL_H_MODELS_POLICIES_AND_EIGHT_PLANS_SEALED_BEFORE_HELD_DECODE')
        for case in ('E1', 'F1', 'G2', 'H1'):
            self.assertLess(seal, events.index('isolated_held_simulator:' + case))
            receipt = json.loads((output / 'predictions' / (case + '_predictions.json')).read_text())
            self.assertEqual(receipt['status'], 'ALL_ADAPTIVE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION')
            with np.load(output / 'predictions' / (case + '.npz'), allow_pickle=False) as archive:
                for index in (0, 1):
                    prefix = 'ROI' + str(index) + '_'
                    for arm in release.NEW_ARMS:
                        p = archive[prefix + arm + '_actual_p']
                        self.assertTrue(np.all(p > 0))
                        self.assertAlmostEqual(float(p.sum()), 1., places=11)
                    q = archive[prefix + 'adaptive_q_by_pilot']
                    if index == 0:
                        np.testing.assert_allclose(q.sum(axis=1), 1., atol=2e-13)
                        np.testing.assert_array_equal(np.diag(q), 0.)
                        self.assertGreater(len(archive[prefix + 'final_endpoint_ids']), 1)
                    else:
                        self.assertEqual(len(archive[prefix + 'final_endpoint_ids']), 1)
                        self.assertEqual(float(archive[prefix + 'adaptive_rb_actual_p'][0]), 1.)
                        np.testing.assert_array_equal(q, 0.)
            with gzip.open(output / 'predictions' / (case + '_acquisitions.jsonl.gz'), 'rt') as stream:
                first = json.loads(next(stream))
            self.assertEqual(first['mode'], 'exact_history_replay')
            names = [e['event'] for e in first['events']]
            frozen = names.index('CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA')
            second = next(i for i, e in enumerate(first['events'])
                          if e.get('stage') == 'second_edge' and e['event'] == 'REQUEST_ISSUED')
            self.assertLess(frozen, second)
            self.assertEqual(first['unique_endpoint_count'], 4)
        self.assertEqual(result['coverage']['A1']['n_eligible'], 0)
        self.assertEqual(sum(result['inactive_missing_fitting_entries_ignored_by_all_edges'].values()), 6)
        for row in result['ROI_diagnostics']:
            for arm in release.NEW_ARMS[:3]:
                self.assertAlmostEqual(row['arms'][arm]['design_bias'], 0., places=9)
            self.assertEqual(row['parent_RB']['final_negative_output_probability'], 0.)
            self.assertGreaterEqual(row['parent_RB']['parent_expected_mse'] + 1e-7,
                                    row['parent_RB']['RB_expected_mse'])
            if row['census']:
                for arm in release.NEW_ARMS:
                    self.assertEqual(row['arms'][arm]['design_expected_mse'], 0.)
        for arm in release.ARMS:
            self.assertEqual(result['primary_source_equal_design_MSE'][arm],
                np.mean([result['source_risks'][c][arm] for c in ('E1', 'F1', 'G2', 'H1')]))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['--config', str(path), '--expected-sha256', digest], _fixture_root=root), 1)
        (fixture.OWNED_WORK / 'latest_complete_fixture.json').write_text(json.dumps({
            'fixture_root': str(root), 'config_path': str(path), 'config_sha256': digest,
            'output_dir': str(output), 'scientific_evidence': False,
            'total_wall_seconds': result['costs']['total_wall_seconds'],
            'fit_object_count': result['costs']['fit_object_count']}), encoding='utf-8')

    def test_02_completed_fit_is_charged_before_later_solver_failure(self):
        root, path, digest = self.new_fixture()
        verified = release.verify_adaptive_release(path, digest, fixture_root=root)
        verified.claim_output()
        actual, calls = runner.fit_conditional_contrast, []
        def fail_second(*args, **kwargs):
            calls.append(kwargs['no_rna'])
            if len(calls) == 2:
                raise RuntimeError('Deliberate invented second moment failure')
            return actual(*args, **kwargs)
        with patch.object(runner, 'fit_conditional_contrast', side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, 'Deliberate invented'):
                runner.run_adaptive_development(verified)
        failure = json.loads((verified.output_dir / 'failure.json').read_text())
        self.assertEqual(failure['status'], 'ADAPTIVE_FAILURE_NO_RETRY')
        self.assertEqual(failure['costs']['fit_object_count'], 2)
        self.assertEqual(failure['costs']['learned_component_count'], 4)
        self.assertEqual(failure['costs']['scientific_calls'], 0)
        self.assertEqual(failure['costs']['scientific_fit_count'], 0)
        self.assertEqual(failure['costs']['optimizer_updates'],
                         failure['costs']['projected_gradient_accepted_steps'])
        self.assertEqual(failure['held_simulator_open_cases'], [])
        self.assertFalse(failure['complete_primary_saved'])
        self.assertFalse((verified.output_dir / 'result.json').exists())
        before = (verified.output_dir / 'failure.json').read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'consumed'):
            runner.run_adaptive_development(verified)
        self.assertEqual((verified.output_dir / 'failure.json').read_bytes(), before)

    def test_03_wrong_marker_and_missing_payload_stop_before_numeric_loader(self):
        with patch('virtualst.cohort.load_cached_image') as loader:
            with self.assertRaisesRegex(TypeError, 'VerifiedAdaptiveRelease'):
                runner.run_adaptive_development(object())
            root, path, digest = self.new_fixture()
            config = json.loads(path.read_text())
            missing = root / config['cases']['E1']['counts']['path']
            missing.unlink()  # This test owns only its just-created invented file.
            with self.assertRaises((ValueError, FileNotFoundError)):
                release.verify_adaptive_release(path, digest, fixture_root=root)
            loader.assert_not_called()
        self.assertFalse((root / 'exclusive_output').exists())

    def test_04_stage_cap_charges_the_returned_object_before_abort(self):
        from types import SimpleNamespace
        from virtualst.method_construction_20261016.query_pilot_v001.runner import PilotBudget
        fixture.OWNED_WORK.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=fixture.OWNED_WORK, prefix='invented_cap_'))
        options = SimpleNamespace(max_rss_bytes=3 * 1024 ** 3, max_total_seconds=60,
            max_stage_seconds=1e-20, max_output_bytes=256 * 1024 ** 2, execution_kind='constructed_fixture')
        budget = PilotBudget(options, root)
        model = SimpleNamespace(cost={'fitting_objects': 1, 'learned_components': 2,
            'accepted_projected_steps': 7, 'objective_gradient_evaluations': 19, 'closed_form_solves': 0})
        with self.assertRaisesRegex(RuntimeError, 'Stage time cap'):
            budget.stage('invented_returned_fit', lambda: model,
                on_complete=lambda m, s: runner._account_fit(budget, 'invented_moment', m, s))
        report = runner._costs(budget, False)
        self.assertEqual(report['fit_object_count'], 1)
        self.assertEqual(report['projected_gradient_accepted_steps'], 7)
        self.assertEqual(report['objective_gradient_evaluations'], 19)
        self.assertEqual(report['scientific_calls'], 0)


if __name__ == '__main__':
    unittest.main()
