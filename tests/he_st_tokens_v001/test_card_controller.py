"""Prospective-card/watchdog checks using only stdlib files and mocked processes."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from virtualst.he_st_tokens_v001 import card

REPOSITORY = Path(__file__).resolve().parents[2]
OWNED_WORK = REPOSITORY / 'work/method_construction_20261016/he_st_tokens_v001/controller_v012'
spec = importlib.util.spec_from_file_location('token_probe_parent_controller', OWNED_WORK / 'run_probe.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
MOCK_COUNTS = {'Popen_attempts': 0, 'mock_child_starts': 0, 'mock_child_kills': 0,
               'mock_descendant_kills': 0, 'actual_heavyweight_calls': 0}


def pin(relative, payload):
    return {'path': relative, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}


class FakeProcess:
    def __init__(self, pid, *, rss=1000, peak=1200, children=()):
        self.pid, self.rss, self.peak, self.descendants = pid, rss, peak, list(children)
        self.killed = False

    def children(self, recursive=True):
        return self.descendants

    def memory_info(self):
        return SimpleNamespace(rss=self.rss, peak_wset=self.peak)

    def kill(self):
        self.killed = True
        MOCK_COUNTS['mock_descendant_kills'] += 1


class FakePsutil:
    class Error(Exception):
        pass
    class NoSuchProcess(Error):
        pass
    __version__ = 'mock_no_runtime_process'

    def __init__(self, processes=None):
        self.processes = processes or {os.getpid(): FakeProcess(os.getpid())}

    def Process(self, pid):
        try:
            return self.processes[pid]
        except KeyError as exc:
            raise self.Error() from exc


class FakeChild:
    def __init__(self, returncode=None, pid=700001):
        self.pid, self.returncode = pid, returncode

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9
        MOCK_COUNTS['mock_child_kills'] += 1


class CardFixture(unittest.TestCase):
    def setUp(self):
        (OWNED_WORK / 'tmp').mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='mock_', dir=OWNED_WORK / 'tmp')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.card_path = self.root / card.CARD_PATH
        self.output = self.root / card.OUTPUT_PATH
        self.output.parent.mkdir(parents=True)
        self.sources = ['src/virtualst/__init__.py', 'src/virtualst/he_st_tokens_v001/__init__.py',
                        'src/virtualst/he_st_tokens_v001/card.py', 'src/virtualst/he_st_tokens_v001/probe.py',
                        'tests/he_st_tokens_v001/test_card_controller.py', card.CONTROLLER_PATH]
        native = []
        for row in card.NATIVE_FILES:
            data = ('mock immutable native ' + row['path']).encode()
            self.write(row['path'], data)
            native.append(pin(row['path'], data))
            self.sources.append(row['path'])
        assets = []
        for row in card.BASE_FILES:
            data = ('mock file only, never model load ' + row['path']).encode()
            self.write(row['path'], data)
            assets.append(pin(row['path'], data))
        for path in self.sources:
            if not (self.root / path).exists():
                self.write(path, ('# mock source ' + path).encode())
        archive = b'mocked archive bytes; never decoded'
        self.write(card.INPUT_DIRECTORY + '/synthetic_inputs.npz', archive)
        archive_hash = hashlib.sha256(archive).hexdigest()
        identity = copy.deepcopy(card.INPUT_IDENTITY)
        identity['archive_sha256'] = archive_hash
        self.start_patch('BASE_FILES', assets)
        self.start_patch('NATIVE_FILES', native)
        self.start_patch('INPUT_ARCHIVE_SHA256', archive_hash)
        self.start_patch('INPUT_IDENTITY', identity)
        self.metadata = {'schema': 'he_st_tokens.synthetic_probe_inputs.v001',
            'seed': 20261017, 'kappa': 2.0, 'beta': 0.0, 'lambda_R': 0.0,
            'generated_random_draws': 0, 'archive_sha256': archive_hash,
            'arrays': {'canvas': {'shape': [448, 448, 3], 'dtype': '|u1',
                                 'sha256': identity['canvas_sha256']}}}
        self.metadata.update({key: identity[key] for key in ('input_id', 'truth_input_id', 'gene_ids',
            'source_group', 'section_id', 'evidence_kind', 'actual_biological_payload')})
        self.write(card.INPUT_DIRECTORY + '/synthetic_inputs.json', json.dumps(self.metadata).encode())
        self.preflight = {**card.RUNTIME, 'cuda_available': True, 'selected_device': 'cuda:0',
            'cuda_device_count': 1, 'status': 'CUDA_RUNTIME_AVAILABLE_NO_MODEL_CONNECTIVITY_CLAIM',
            'model_constructions': 0, 'base_tensor_loads': 0, 'full_backbone_forwards': 0,
            'native_backwards': 0, 'optimizer_updates': 0, 'local_asset_hashes': assets}
        self.write(card.PREFLIGHT_PATH, json.dumps(self.preflight).encode())

    def start_patch(self, name, value):
        patcher = patch.object(card, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def freeze(self, **kwargs):
        return card.freeze_card(self.root, self.card_path, self.sources, True, **kwargs)

    def rehash_card(self, value):
        value.pop('content_sha256', None)
        value['content_sha256'] = card._digest(value)
        self.card_path.write_text(json.dumps(value), encoding='utf-8')

    def make_result(self, **changes):
        result = {'status': 'PASS', 'call_counts': {'full_backbone_forwards': 3,
            'native_backwards': 1, 'optimizer_constructor_attempts': 0, 'optimizer_updates': 0},
            'loader': {'base_loads': 2, 'model_initializations': 2, 'hash_calls': 6},
            'cuda_peak_allocated_bytes': 1024, 'cuda_peak_reserved_bytes': 2048,
            'child_terminal_rss_bytes': 1000, 'child_windows_peak_wset_bytes': 1200,
            'card_sha256': hashlib.sha256(self.card_path.read_bytes()).hexdigest(),
            'input_identity': card.INPUT_IDENTITY['count_free_image_identity'],
            'native_record_identity': card.INPUT_IDENTITY['native_record_identity']}
        result.update(changes)
        (self.output / 'result.json').write_text(json.dumps(result), encoding='utf-8')

    def run_parent(self, popen, psutil=None):
        with patch.dict(sys.modules, {'psutil': psutil or FakePsutil()}), \
             patch.object(controller.subprocess, 'Popen', popen):
            return controller.run(self.root, self.card_path)


class CardTests(CardFixture):
    def test_freeze_load_without_heavy_import_and_costs(self):
        modules_before = set(sys.modules)
        frozen = self.freeze()
        loaded = card.load_card(self.root, self.card_path)
        self.assertGreater(loaded['_validation_costs']['hash_calls'], 0)
        self.assertEqual(loaded['content_sha256'], frozen['content_sha256'])
        self.assertEqual(frozen['freeze_costs']['base_tensor_loads'], 0)
        self.assertFalse({'torch', 'timm', 'numpy'} & (set(sys.modules) - modules_before))
        self.assertEqual(card.load_card(self.root, self.card_path, verify_pins=False)['caps'], card.CAPS)
        frozen['caps']['outer_wall_seconds'] = 181
        self.assertEqual(card.CAPS['outer_wall_seconds'], 180)

    def test_stop_receipt_complete_closure_solepath_and_exclusivity(self):
        for receipt in (False, 1, 'COMPLETE_STOPPED'):
            with self.assertRaises(ValueError):
                card.freeze_card(self.root, self.card_path, self.sources, receipt)
        with self.assertRaises(ValueError):
            card.freeze_card(self.root, self.card_path, self.sources[1:], True)
        with self.assertRaises(ValueError):
            card.freeze_card(self.root, self.root / 'other.json', self.sources, True)
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_caps_and_config_tampering_rejected_even_with_recomputed_digest(self):
        frozen = self.freeze()
        for field, key, value in [('caps', 'outer_wall_seconds', 181),
                                  ('config', 'device', 'cpu'), ('config', 'native_backwards', 2),
                                  ('config', 'batch_size', 3), ('runtime', 'torch', 'other')]:
            changed = copy.deepcopy(frozen)
            changed[field][key] = value
            self.rehash_card(changed)
            with self.assertRaises(ValueError):
                card.load_card(self.root, self.card_path, verify_pins=False)

    def test_source_and_fixed_input_pin_changes_rejected(self):
        self.freeze()
        source = self.root / self.sources[0]
        original = source.read_bytes()
        source.write_bytes(original + b'changed')
        with self.assertRaises(ValueError):
            card.load_card(self.root, self.card_path)
        source.write_bytes(original)
        archive = self.root / card.INPUT_DIRECTORY / 'synthetic_inputs.npz'
        archive.write_bytes(archive.read_bytes() + b'changed')
        with self.assertRaises(ValueError):
            card.load_card(self.root, self.card_path)

    def test_input_metadata_and_preflight_rejected_before_freeze(self):
        self.metadata['gene_ids'] = ['g2', 'g1', 'g3']
        self.write(card.INPUT_DIRECTORY + '/synthetic_inputs.json', json.dumps(self.metadata).encode())
        with self.assertRaises(ValueError):
            self.freeze()
        self.metadata['gene_ids'] = ['g1', 'g2', 'g3']
        self.write(card.INPUT_DIRECTORY + '/synthetic_inputs.json', json.dumps(self.metadata).encode())
        self.preflight['cuda_available'] = False
        self.write(card.PREFLIGHT_PATH, json.dumps(self.preflight).encode())
        with self.assertRaises(ValueError):
            self.freeze()

    def test_pin_path_traversal_and_duplicate_json_rejected(self):
        with self.assertRaises(ValueError):
            card._file(self.root, '../outside')
        self.freeze()
        self.card_path.write_text('{"seed":1,"seed":2}', encoding='utf-8')
        with self.assertRaises(ValueError):
            card.load_card(self.root, self.card_path)

    def test_existing_probe_consumes_freeze_and_supplied_pin_checked(self):
        bad = pin(self.sources[0], b'wrong')
        with self.assertRaises(ValueError):
            self.freeze(input_pins=[bad])
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.freeze()


class WatchdogTests(CardFixture):
    def test_wall_cap_kills_child_and_descendant_without_retry(self):
        self.output.mkdir()
        grandchild = FakeProcess(700002)
        child_process = FakeProcess(700001, children=[grandchild])
        parent = FakeProcess(os.getpid(), children=[child_process, grandchild])
        psutil = FakePsutil({parent.pid: parent, child_process.pid: child_process, grandchild.pid: grandchild})
        child = FakeChild()
        watchdog = controller.ResourceWatchdog(self.output, 0.0, psutil, clock=lambda: 181.0)
        watchdog.set_child(child)
        watchdog.sample()
        self.assertEqual(watchdog.breach['reason'], 'OUTER_WALL_CAP')
        self.assertEqual(child.poll(), -9)
        self.assertTrue(grandchild.killed)
        self.assertEqual(watchdog.summary()['samples'], 1)

    def test_windows_peak_and_recursive_rss_enforced(self):
        self.output.mkdir()
        child_process = FakeProcess(700001, rss=100, peak=controller.CAPS['cpu_rss_bytes'] + 1)
        parent = FakeProcess(os.getpid(), children=[child_process])
        psutil = FakePsutil({parent.pid: parent, child_process.pid: child_process})
        watchdog = controller.ResourceWatchdog(self.output, 0, psutil, clock=lambda: 1)
        watchdog.sample()
        self.assertEqual(watchdog.breach['reason'], 'CPU_RSS_CAP')
        self.assertGreater(watchdog.summary()['windows_peak_wset_sum_max_bytes'], controller.CAPS['cpu_rss_bytes'])
        self.assertEqual(len(watchdog.summary()['process_peaks']), 2)

    def test_output_tree_cap_enforced(self):
        self.output.mkdir()
        (self.output / 'partial.log').write_bytes(b'12345')
        caps = {**controller.CAPS, 'persisted_bytes': 4}
        with patch.object(controller, 'CAPS', caps):
            watchdog = controller.ResourceWatchdog(self.output, 0, FakePsutil(), clock=lambda: 1)
            watchdog.sample()
        self.assertEqual(watchdog.breach['reason'], 'PERSISTED_BYTES_CAP')
        self.assertTrue((self.output / 'partial.log').exists())

    def test_accounting_failure_is_fail_closed_but_disappeared_descendant_is_recorded(self):
        self.output.mkdir()
        parent = FakeProcess(os.getpid())
        psutil = FakePsutil({parent.pid: parent})
        watchdog = controller.ResourceWatchdog(self.output, 0, psutil, clock=lambda: 1)
        with patch.object(parent, 'memory_info', side_effect=psutil.Error('mock access denied')):
            with self.assertRaises(psutil.Error):
                watchdog.sample()
        descendant = FakeProcess(700002)
        parent.descendants = [descendant]
        with patch.object(descendant, 'memory_info', side_effect=psutil.NoSuchProcess('mock exited')):
            watchdog.sample()
        self.assertIsNone(watchdog.breach)
        self.assertEqual(watchdog.summary()['disappeared_descendant_pids'], [700002])
        with patch.object(parent, 'children', side_effect=psutil.Error('mock tree access denied')):
            with self.assertRaises(psutil.Error):
                watchdog.sample()


class ParentTests(CardFixture):
    def test_one_mock_child_success_and_atomic_unique_lease(self):
        self.freeze()
        observed = []

        def launch(command, **kwargs):
            MOCK_COUNTS['Popen_attempts'] += 1
            MOCK_COUNTS['mock_child_starts'] += 1
            observed.append((command, kwargs))
            self.assertTrue((self.output / 'lease.json').is_file())
            self.make_result()
            return FakeChild(0)

        self.assertEqual(self.run_parent(launch), 0)
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['child_launches'], 1)
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0][0], controller.PYTHON_EXECUTABLE)
        self.assertEqual(observed[0][0][1:3], ['-m', 'virtualst.he_st_tokens_v001.probe'])
        environment = observed[0][1]['env']
        self.assertEqual(environment['PYTHONPATH'], str(self.root / 'src'))
        self.assertEqual(environment['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        self.assertEqual(environment['OMP_NUM_THREADS'], '1')
        self.assertEqual(environment['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertGreater(report['costs']['prelaunch_card_hash_validation']['hash_calls'], 0)
        with self.assertRaises(FileExistsError):
            self.run_parent(launch)
        self.assertEqual(len(observed), 1)

    def test_prelaunch_pin_failure_no_child_and_preserved_failure(self):
        self.freeze()
        source = self.root / self.sources[0]
        source.write_bytes(b'changed after freeze')
        popen = unittest.mock.Mock(side_effect=AssertionError('must not launch'))
        self.assertEqual(self.run_parent(popen), 1)
        popen.assert_not_called()
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['child_launch_attempts'], 0)
        self.assertEqual(report['failure']['stage'], 'card_and_source_pin_validation_before_child')
        self.assertTrue((self.output / 'lease.json').is_file())

    def test_launch_failure_preserved_once(self):
        self.freeze()

        def failed(*args, **kwargs):
            MOCK_COUNTS['Popen_attempts'] += 1
            raise OSError('mock Popen startup failure')

        self.assertEqual(self.run_parent(failed), 1)
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['child_launch_attempts'], 1)
        self.assertEqual(report['child_launches'], 0)
        self.assertTrue((self.output / 'stdout.txt').is_file())
        self.assertTrue((self.output / 'stderr.txt').is_file())

    def test_child_exit_import_failure_keeps_partial_progress(self):
        self.freeze()

        def launch(*args, **kwargs):
            MOCK_COUNTS['Popen_attempts'] += 1
            MOCK_COUNTS['mock_child_starts'] += 1
            (self.output / 'progress.json').write_text('{"status":"IMPORT_FAILED"}')
            return FakeChild(1)

        self.assertEqual(self.run_parent(launch), 1)
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['exit_code'], 1)
        self.assertEqual(report['partial_child_progress'], 'progress.json')
        self.assertEqual(report['child_launches'], 1)

    def test_postlaunch_record_failure_still_kills_registered_child(self):
        self.freeze()
        child = FakeChild()
        original_write = controller.write_json

        def write(path, value):
            if path.name == 'parent_launch.json':
                raise OSError('mock launch receipt write failure')
            return original_write(path, value)

        def launch(*args, **kwargs):
            MOCK_COUNTS['Popen_attempts'] += 1
            MOCK_COUNTS['mock_child_starts'] += 1
            return child

        with patch.object(controller, 'write_json', write):
            self.assertEqual(self.run_parent(launch), 1)
        self.assertEqual(child.poll(), -9)
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['child_launches'], 1)
        self.assertEqual(report['exit_code'], -9)

    def test_exact_child_counts_cuda_and_input_identity_gate(self):
        self.freeze()
        self.output.mkdir()
        self.make_result(call_counts={'full_backbone_forwards': 4})
        with self.assertRaises(ValueError):
            controller._child_result(self.output)
        self.make_result(cuda_peak_allocated_bytes=controller.CAPS['cuda_peak_allocated_bytes'] + 1)
        with self.assertRaises(ValueError):
            controller._child_result(self.output)
        self.make_result(input_identity='wrong')
        with self.assertRaises(ValueError):
            controller._child_result(self.output, input_identity=card.INPUT_IDENTITY)

    def test_child_self_memory_peak_and_parent_combined_bound(self):
        self.freeze()
        self.output.mkdir()
        for key in ('child_terminal_rss_bytes', 'child_windows_peak_wset_bytes'):
            for value in (None, -1, True, controller.CAPS['cpu_rss_bytes'] + 1):
                self.make_result(**{key: value})
                with self.assertRaises(ValueError):
                    controller._child_result(self.output)
        self.make_result(child_windows_peak_wset_bytes=controller.CAPS['cpu_rss_bytes'] - 100)
        with self.assertRaises(ValueError):
            controller._child_result(self.output, parent_peak_bytes=101)
        self.assertEqual(controller._child_result(self.output, parent_peak_bytes=100)['status'], 'PASS')

    def test_parent_late_memory_growth_rechecked_with_child_os_peak(self):
        self.freeze()
        parent = FakeProcess(os.getpid())
        psutil = FakePsutil({parent.pid: parent})
        original_load = card.load_card
        loads = []

        def load(*args, **kwargs):
            result = original_load(*args, **kwargs)
            loads.append(1)
            if len(loads) == 2:
                parent.peak = controller.CAPS['cpu_rss_bytes'] - 1000
            return result

        def launch(*args, **kwargs):
            MOCK_COUNTS['Popen_attempts'] += 1
            MOCK_COUNTS['mock_child_starts'] += 1
            self.make_result()
            return FakeChild(0)

        with patch.object(card, 'load_card', load):
            self.assertEqual(self.run_parent(launch, psutil), 1)
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertTrue(report['combined_cpu_peak_cap_exceeded'])

    def test_prelaunch_validation_wall_cost_can_prevent_child(self):
        self.freeze()
        popen = unittest.mock.Mock(side_effect=AssertionError('must not launch'))
        with patch.dict(sys.modules, {'psutil': FakePsutil()}), \
             patch.object(controller.subprocess, 'Popen', popen):
            result = controller.run(self.root, self.card_path,
                                    started=controller.time.perf_counter() - 181)
        self.assertEqual(result, 1)
        popen.assert_not_called()
        report = json.loads((self.output / 'parent_result.json').read_text())
        self.assertEqual(report['resources']['breach']['reason'], 'OUTER_WALL_CAP')
        self.assertEqual(report['child_launches'], 0)


if __name__ == '__main__':
    unittest.main()
