"""End-to-end mocked packet seams, with every optimizer/initializer forbidden."""
import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from virtualst.he_st_measure_v001 import runner
from virtualst.he_st_measure_v001 import learning, initialization

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'work/method_construction_20261016/he_st_measure_v001'


class PacketSeamChecks(unittest.TestCase):
    def test_complete_mock_packet_seals_three_H_only_snapshots_without_optimization(self):
        mocks = WORK / 'runner_checks'
        mocks.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='mock_seam_', dir=mocks)) / 'output'
        card = {'input_directory': 'work/method_construction_20261016/he_st_measure_v001/inputs_v001'}
        card_path = WORK / 'inputs_v001/inputs.json'  # Read-only hash anchor for mock only.
        calls = []
        def fake_fit(record, model, **kwargs):
            calls.append(model.pooling)
            return SimpleNamespace(model=model, status='MOCK_UNFITTED', deployable=True,
                history=[], cost={'optimizer_updates': 0, 'neural_updates': 0},
                fit_info={'algorithm': 'mock_no_fit', 'deployable': True})
        def fake_init(*args, **kwargs):
            return {'method': 'mock_no_initialization', 'initializer_calls': 0}
        with mock.patch.object(runner, '_verify_card', return_value=(card, ROOT)), \
             mock.patch.object(runner, 'run_allocation_discriminator', return_value={'status': 'CHECKED'}), \
             mock.patch.object(runner, 'run_oracle_profile_discriminator', return_value={'status': 'STATIONARY'}), \
             mock.patch.object(runner, '_pixel_gradient_check', return_value={'mock_only': True, 'backward_calls': 0}), \
             mock.patch.object(learning, 'fit_gem', side_effect=fake_fit) as gem, \
             mock.patch.object(learning, 'fit_bp', side_effect=fake_fit) as bp, \
             mock.patch.object(initialization, 'initialize_from_training', side_effect=fake_init), \
             mock.patch('torch.optim.AdamW', side_effect=AssertionError('No optimizer allowed')), \
             mock.patch.object(runner, 'save_json', wraps=runner.save_json):
            result = runner.run_packet(card_path, directory)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(gem.call_count, 1)
        self.assertEqual(bp.call_count, 2)
        self.assertEqual(calls, ['unpooled', 'unpooled', 'destructive_spatial_mean'])
        import json
        report = json.loads((directory / 'pixel_teacher/report.json').read_text())
        self.assertEqual(report['cost']['H_only_roundtrips'], 3)
        self.assertTrue(all(a['deployment'] == 'EXACT_RELOAD_AND_NEW_H_ONLY_QUERY_VERIFIED'
                            for a in report['arm_receipts']))
        self.assertTrue(all(a['status'] == 'MOCK_UNFITTED' for a in report['arm_receipts']))
        self.assertEqual(len(list(directory.glob('pixel_teacher/*/H_only_model/state.npz'))), 3)

    def test_controller_is_syntactically_valid_without_execution(self):
        ast.parse((WORK / 'run_packet_v001.py').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
