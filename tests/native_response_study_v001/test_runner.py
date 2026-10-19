"""Runner control/failure contracts; ROOT integration supplies genuine four fits.

The patched model harness tests orchestration through run_study and the real
PredictionWriter/evaluator. It is explicitly not numerical fitting evidence.
"""
from contextlib import ExitStack
from dataclasses import asdict
import gc
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from virtualst.native_response_v002.contracts import ResponseFitResult, ResponseConfig
from virtualst.native_response_study_v001 import runner
from virtualst.native_response_study_v001.contracts import ARM_IDS, canonical, identity
from study_fixture import make_plan, study_config, fitting_loader, held_loader, truth_for


class _PatchedModel:
    """Only the runner-facing protocol; never presented as a response predictor."""
    live = None

    def __init__(self, backbones, config, genes, prediction_id):
        gc.collect()
        if any(reference() is not None for reference in self.live):
            raise AssertionError('Runner retained a prior model across independent phases')
        self.backbones = backbones
        self.config = config
        self.gene_ids = tuple(genes)
        self.preparation = SimpleNamespace(identity=identity(dict(panel='patched_original_B')))
        self._prediction_id = prediction_id
        self.costs = dict(patched_test_forward=True)
        self.live.append(weakref.ref(self))

    def clear_caches(self):
        pass

    def prediction_identity(self):
        return self._prediction_id

    def forward(self, slide, *, branch, deadline):
        if branch != 'deployed' or time.monotonic() >= deadline:
            raise AssertionError('Declared deployed branch/deadline required')
        return torch.tensor([[float(int(gene[1:])+1) for gene in self.gene_ids]
            for _ in slide.support_ids], dtype=torch.float64)


class _Harness:
    def __init__(self):
        self.models = []
        self.fits = []
        self.preflights = []
        self.reloads = []
        self.exported = {}
        self.stack = ExitStack()

    def __enter__(self):
        self.stack.enter_context(patch.object(_PatchedModel, 'live', self.models))
        self.stack.enter_context(patch.object(runner, 'NativeResponseModel', _PatchedModel))
        self.stack.enter_context(patch.object(runner, 'fit_response', self.fit))
        self.stack.enter_context(patch.object(runner, 'save_h_only', self.save))
        self.stack.enter_context(patch.object(runner, 'preflight_h_only', self.preflight))
        self.stack.enter_context(patch.object(runner, 'load_h_only', self.load))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def fit(self, B, C, *, backbone_factory, base_reference, config, fit_config,
            panel_size, panel_gene_ids, device):
        genes = ('g0', 'g1', 'g2', 'g3') if panel_gene_ids is None else tuple(panel_gene_ids)
        # Full-F deliberately learns a different order under the common SET.
        if len(B) == 3:
            genes = tuple(reversed(genes))
        record = dict(B=[c.case_id for c in B], C=[c.case_id for c in C],
            mode=config.mode, panel_gene_ids=None if panel_gene_ids is None else list(panel_gene_ids),
            fit_config=asdict(fit_config), device=device)
        self.fits.append(record)
        prediction_id = identity(record)
        backbones = (backbone_factory(base_reference), backbone_factory(base_reference))
        model = _PatchedModel(backbones, config, genes, prediction_id)
        report = dict(status='PATCHED_CONSTRUCTED_RUNNER_TEST', complete_predictor=True,
            mode=config.mode, prediction_identity=prediction_id,
            original_B_inputs=[dict(case_id=c.case_id) for c in B],
            original_C_inputs=[dict(case_id=c.case_id) for c in C],
            fit_config=asdict(fit_config), costs=dict(patched_not_actual_fit=True))
        return ResponseFitResult(model, report)

    def save(self, model, directory, *, deadline):
        destination = Path(directory)
        destination.mkdir(exist_ok=False)
        metadata = dict(architecture=dict(gene_ids=list(model.gene_ids), config=asdict(model.config)),
            prediction_identity=model.prediction_identity(), patched_test_export=True)
        metadata['identity'] = identity(metadata)
        (destination/'metadata.json').write_bytes(canonical(metadata))
        (destination/'state.npz').write_bytes(b'PATCHED_NOT_NUMERICAL_STATE')
        self.exported[destination.name] = metadata
        return metadata

    def preflight(self, directory):
        arm = Path(directory).name
        self.preflights.append(arm)
        return json.loads((Path(directory)/'metadata.json').read_text())

    def load(self, directory, *, backbone_factory, device):
        arm = Path(directory).name
        if self.preflights != list(ARM_IDS):
            raise AssertionError('A reload factory ran before every exported leaf preflighted')
        self.reloads.append(arm)
        metadata = self.exported[arm]
        backbones = (backbone_factory(dict(patched_base=True)), backbone_factory(dict(patched_base=True)))
        model = _PatchedModel(backbones, ResponseConfig(**metadata['architecture']['config']),
            metadata['architecture']['gene_ids'], metadata['prediction_identity'])
        return model, metadata


def _backbone(base):
    return torch.nn.Linear(1, 1)


class TestSerialStudyRunner(unittest.TestCase):
    def run_at(self, directory, **changes):
        options = dict(fitting_loader=fitting_loader, held_loader=held_loader, truth_reader=truth_for,
            backbone_factory=_backbone, base_reference=dict(patched_base=True), config=study_config(),
            output_directory=directory)
        options.update(changes)
        return runner.run_study(make_plan(), **options)

    def test_public_orchestration_serial_models_common_panel_all_sealed_before_truth(self):
        with tempfile.TemporaryDirectory() as temp, _Harness() as harness:
            directory = Path(temp)/'study'
            calls = []

            def truth(case_id):
                self.assertFalse(any(reference() is not None for reference in harness.models))
                self.assertEqual(harness.reloads, list(ARM_IDS))
                manifest = json.loads((directory/'predictions'/'manifest.json').read_text())
                self.assertEqual(len(manifest['records']), 4*len(make_plan().held_case_ids))
                calls.append(case_id)
                return truth_for(case_id)

            result = self.run_at(directory, truth_reader=truth)
            self.assertTrue(result['complete'], result.get('failure'))
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual([record['B'] for record in harness.fits],
                [['c1', 'c2'], ['c1', 'c2', 'c3'], ['c1', 'c2'], ['c1', 'c2']])
            self.assertEqual([record['C'] for record in harness.fits], [['c3'], [], [], []])
            self.assertEqual([record['mode'] for record in harness.fits], ['inverse', 'direct', 'direct', 'eco'])
            self.assertIsNone(harness.fits[0]['panel_gene_ids'])
            self.assertTrue(all(record['panel_gene_ids'] == result['panel_gene_ids'] for record in harness.fits[1:]))
            self.assertEqual(calls, list(make_plan().held_case_ids))
            for phase in ('fit', 'reload'):
                self.assertEqual(result['factory_counts'][phase]['attempted'], 8)
                self.assertEqual(result['factory_counts'][phase]['returned'], 8)
                self.assertTrue(all(value == dict(attempted=2, returned=2)
                    for value in result['factory_counts'][phase]['by_arm'].values()))
            self.assertEqual(len(result['fit_reports']), 4)
            self.assertEqual(len(harness.models), 8)
            self.assertFalse(any(reference() is not None for reference in harness.models))
            self.assertEqual(runner.score_saved(directory/'evaluation'), result['report'])
            manifest = result['prediction_seal']['manifest']
            for row in manifest['records']:
                values = np.load(directory/'predictions'/row['array']['name'], allow_pickle=False)
                np.testing.assert_array_equal(values, np.tile(np.arange(1., 5.), (3, 1)))
            canonical(result)  # Public result contains no live tensor/model state.

    def test_actual_clock_and_opaque_work_start_before_fitting_loader(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'fit_response') as fit:
            directory = Path(temp)/'study'

            def bad_loader(plan):
                events = [json.loads(line) for line in (directory/'resources'/'events.jsonl').read_text().splitlines()]
                self.assertEqual(events[0]['event'], 'START')
                self.assertEqual(events[-1]['event'], 'FITTING_LOADER_ENTRY')
                self.assertIn('UNKNOWN', events[-1]['observed']['opaque_loader_work'])
                return {}

            result = self.run_at(directory, fitting_loader=bad_loader)
            self.assertFalse(result['complete'])
            fit.assert_not_called()
            self.assertTrue((directory/'FAILED.json').is_file())
            self.assertFalse((directory/'study_report.json').exists())

    def test_loader_config_mutation_cannot_resize_declared_fit_opportunities(self):
        cfg = study_config()
        original = cfg.metadata()
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'fit_response') as fit:
            def mutate(plan):
                cfg.total_seconds += 10.
                return fitting_loader(plan)
            result = self.run_at(Path(temp)/'study', config=cfg, fitting_loader=mutate)
            self.assertFalse(result['complete'])
            self.assertIn('config changed', result['failure']['message'])
            self.assertEqual(result['config'], original)
            fit.assert_not_called()

    def test_loader_elapsed_time_cannot_squeeze_first_arm_or_downstream_reserves(self):
        created = []
        actual_ledger = runner.StudyLedger
        class CapturedLedger(actual_ledger):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'StudyLedger', CapturedLedger), \
                patch.object(runner, 'fit_response') as fit:
            def expensive_loader(plan):
                created[0].deadline = time.monotonic()+100.
                return fitting_loader(plan)
            result = self.run_at(Path(temp)/'study', fitting_loader=expensive_loader)
            self.assertFalse(result['complete'])
            self.assertEqual(result['status'], 'INCOMPLETE_TimeoutError')
            self.assertIn('declared opportunities', result['failure']['message'])
            fit.assert_not_called()

    def test_expired_loader_fails_study_before_any_fit(self):
        created = []
        actual_ledger = runner.StudyLedger
        class CapturedLedger(actual_ledger):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'StudyLedger', CapturedLedger), \
                patch.object(runner, 'fit_response') as fit:
            def expired(plan):
                created[0].deadline = 0.
                return fitting_loader(plan)
            result = self.run_at(Path(temp)/'study', fitting_loader=expired)
            self.assertFalse(result['complete'])
            self.assertEqual(result['status'], 'INCOMPLETE_TimeoutError')
            fit.assert_not_called()

    def test_partial_fit_preserves_actual_report_drops_checkpoint_and_never_reads_truth(self):
        owners = []
        class CheckpointModel:
            def clear_caches(self):
                pass
        def partial(*args, **kwargs):
            model = CheckpointModel()
            owners.append(weakref.ref(model))
            return ResponseFitResult(None, dict(status='INCOMPLETE_TEST', complete_predictor=False,
                costs=dict(optimizer_attempted=1, optimizer_rolled_back=1)), dict(model=model, optimizer_state={}))
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'fit_response', side_effect=partial) as fit, \
                patch.object(runner, 'save_h_only') as export, patch.object(runner, 'load_h_only') as load, \
                patch.object(runner, 'evaluate_saved_predictions') as evaluate:
            directory = Path(temp)/'study'
            result = self.run_at(directory)
            self.assertFalse(result['complete'])
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(result['fit_reports']['response_inverse']['costs']['optimizer_rolled_back'], 1)
            export.assert_not_called()
            load.assert_not_called()
            evaluate.assert_not_called()
            gc.collect()
            self.assertFalse(any(reference() is not None for reference in owners))
            self.assertFalse((directory/'study_report.json').exists())

    def test_factory_reuse_of_live_backbone_is_rejected_and_counted(self):
        backbone = torch.nn.Linear(1, 1)
        def bad_fit(B, C, *, backbone_factory, base_reference, **kwargs):
            backbone_factory(base_reference)
            backbone_factory(base_reference)
            raise AssertionError('Reused live object should have failed')
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'fit_response', side_effect=bad_fit):
            result = self.run_at(Path(temp)/'study', backbone_factory=lambda base: backbone)
            self.assertFalse(result['complete'])
            self.assertIn('Reused live backbone', result['failure']['message'])
            self.assertEqual(result['factory_counts']['fit']['returned'], 2)
            self.assertEqual(result['fit_reports']['response_inverse']['status'], 'FAILED_TO_RETURN')

    def test_cross_arm_live_backbone_reuse_fails_before_second_fit_returns(self):
        first = torch.nn.Linear(1, 1)
        second = torch.nn.Linear(1, 1)
        outputs = iter((first, second, first))
        with tempfile.TemporaryDirectory() as temp, _Harness() as harness:
            result = self.run_at(Path(temp)/'study', backbone_factory=lambda base: next(outputs))
            self.assertFalse(result['complete'])
            self.assertIn('Reused live backbone from fit:response_inverse', result['failure']['message'])
            self.assertEqual(len(harness.fits), 2)
            self.assertEqual(result['factory_counts']['fit']['returned'], 3)
            self.assertEqual(result['fit_reports']['full_F_direct']['status'], 'FAILED_TO_RETURN')
            self.assertTrue(all(value == 0 for value in result['truth_read_calls'].values()))

    def test_fit_report_write_failure_preserves_original_io_and_actual_report_without_retry(self):
        actual_record = runner.StudyLedger.record_fit
        calls = []
        def failing_record(ledger, arm, report):
            calls.append(arm)
            # Exercise actual record_fit: its in-memory report precedes open('xb').
            (ledger.directory/(arm+'.fit.json')).mkdir()
            actual_record(ledger, arm, report)
        with tempfile.TemporaryDirectory() as temp, _Harness(), \
                patch.object(runner.StudyLedger, 'record_fit', new=failing_record):
            result = self.run_at(Path(temp)/'study')
            self.assertFalse(result['complete'])
            self.assertIn(result['failure']['type'], ('PermissionError', 'IsADirectoryError'))
            self.assertEqual(calls, ['response_inverse'])
            self.assertTrue(result['fit_reports']['response_inverse']['complete_predictor'])
            self.assertTrue(all(value == 0 for value in result['truth_read_calls'].values()))

    def test_fit_failure_record_io_cannot_replace_original_fit_exception(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(runner, 'fit_response', side_effect=RuntimeError('ORIGINAL_FIT_FAILURE')), \
                patch.object(runner.StudyLedger, 'record_fit', side_effect=OSError('RECORD_IO_FAILURE')):
            result = self.run_at(Path(temp)/'study')
            self.assertFalse(result['complete'])
            self.assertEqual(result['failure']['type'], 'RuntimeError')
            self.assertEqual(result['failure']['message'], 'ORIGINAL_FIT_FAILURE')
            self.assertIn('RECORD_IO_FAILURE', result['failure']['recording_notes'][0])

    def test_factory_parameter_storage_alias_is_rejected(self):
        first = torch.nn.Linear(1, 1)
        second = torch.nn.Linear(1, 1)
        second.weight = torch.nn.Parameter(first.weight.detach())
        outputs = iter((first, second))
        def bad_fit(B, C, *, backbone_factory, base_reference, **kwargs):
            backbone_factory(base_reference)
            backbone_factory(base_reference)
            raise AssertionError('Aliased live parameter should have failed')
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'fit_response', side_effect=bad_fit):
            result = self.run_at(Path(temp)/'study', backbone_factory=lambda base: next(outputs))
            self.assertFalse(result['complete'])
            self.assertIn('Aliased live backbone parameter', result['failure']['message'])

    def test_all_exported_leaves_preflight_before_first_reload_factory(self):
        with tempfile.TemporaryDirectory() as temp, _Harness() as harness:
            def fail_last(directory):
                metadata = harness.preflight(directory)
                if Path(directory).name == ARM_IDS[-1]:
                    raise ValueError('Last exported leaf is corrupted')
                return metadata
            with patch.object(runner, 'preflight_h_only', side_effect=fail_last), \
                    patch.object(runner, 'load_h_only') as load:
                result = self.run_at(Path(temp)/'study')
                self.assertFalse(result['complete'])
                self.assertEqual(harness.preflights, list(ARM_IDS))
                self.assertEqual(result['factory_counts']['fit']['returned'], 8)
                self.assertEqual(result['factory_counts']['reload']['attempted'], 0)
                load.assert_not_called()

    def test_original_h_identity_failure_prevents_truth_even_after_all_exports(self):
        with tempfile.TemporaryDirectory() as temp, _Harness(), patch.object(runner, 'evaluate_saved_predictions') as evaluate:
            wrong = held_loader('H2')
            result = self.run_at(Path(temp)/'study', held_loader=lambda case_id: wrong)
            self.assertFalse(result['complete'])
            self.assertEqual(result['factory_counts']['fit']['returned'], 8)
            self.assertEqual(result['factory_counts']['reload']['returned'], 2)
            self.assertTrue(all(value == 0 for value in result['truth_read_calls'].values()))
            evaluate.assert_not_called()

    def test_final_grid_prediction_failure_keeps_truth_closed_after_seven_saved_cells(self):
        calls = []
        with tempfile.TemporaryDirectory() as temp, _Harness(), \
                patch.object(runner, 'evaluate_saved_predictions') as evaluate:
            directory = Path(temp)/'study'
            def fail_last(case_id):
                calls.append(case_id)
                if len(calls) == 8:
                    raise RuntimeError('FINAL_HELD_CELL_FAILURE')
                return held_loader(case_id)
            result = self.run_at(directory, held_loader=fail_last)
            self.assertFalse(result['complete'])
            self.assertEqual(len(calls), 8)
            self.assertEqual(result['factory_counts']['reload']['returned'], 8)
            self.assertEqual(len(list((directory/'predictions').glob('*.npy'))), 7)
            self.assertFalse((directory/'predictions'/'manifest.json').exists())
            self.assertTrue(all(value == 0 for value in result['truth_read_calls'].values()))
            evaluate.assert_not_called()

    def test_late_report_write_deadline_retains_uncommitted_report_without_success_marker(self):
        actual_write = runner._write
        created = []
        actual_ledger = runner.StudyLedger
        class CapturedLedger(actual_ledger):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)
        def expired_after_write(path, value):
            actual_write(path, value)
            if Path(path).name == 'study_report.json':
                created[0].deadline = 0.
        with tempfile.TemporaryDirectory() as temp, _Harness(), patch.object(runner, 'StudyLedger', CapturedLedger), \
                patch.object(runner, '_write', side_effect=expired_after_write):
            directory = Path(temp)/'study'
            result = self.run_at(directory)
            self.assertFalse(result['complete'])
            self.assertEqual(result['status'], 'INCOMPLETE_TimeoutError')
            self.assertFalse((directory/'study_report.json').exists())
            self.assertTrue((directory/'study_report.uncommitted.json').exists())
            self.assertTrue((directory/'FAILED.json').exists())
            summary = json.loads((directory/'resources'/'summary.json').read_text())
            failure = json.loads((directory/'resources'/'failure_summary.json').read_text())
            self.assertEqual(summary['status'], 'COMPUTATION_COMPLETE')
            self.assertEqual(failure['status'], 'INCOMPLETE_TimeoutError')
            self.assertFalse(failure['final_study_report_committed'])
            self.assertEqual(result['resources']['status'], result['status'])

    def test_late_report_io_failure_records_failed_resource_status_without_complete_study(self):
        actual_write = runner._write
        def failed_report(path, value):
            if Path(path).name == 'study_report.json':
                raise OSError('FINAL_REPORT_IO_FAILURE')
            return actual_write(path, value)
        with tempfile.TemporaryDirectory() as temp, _Harness(), \
                patch.object(runner, '_write', side_effect=failed_report):
            directory = Path(temp)/'study'
            result = self.run_at(directory)
            self.assertFalse(result['complete'])
            self.assertEqual(result['failure']['message'], 'FINAL_REPORT_IO_FAILURE')
            self.assertEqual(result['resources']['status'], 'INCOMPLETE_OSError')
            self.assertFalse((directory/'study_report.json').exists())
            self.assertTrue((directory/'FAILED.json').exists())
            self.assertEqual(json.loads((directory/'resources'/'summary.json').read_text())['status'],
                'COMPUTATION_COMPLETE')
            self.assertEqual(json.loads((directory/'resources'/'failure_summary.json').read_text())['status'],
                'INCOMPLETE_OSError')


if __name__ == '__main__':
    unittest.main()
