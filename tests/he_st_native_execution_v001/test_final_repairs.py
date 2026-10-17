"""Two stopped-source regressions: fake OS trees and literal cleanup lifetime.

No CUDA-stage invocation, project model construction, payload or actual child.
The cleanup seam executes only the saved function's disposal statements.
"""
import ast
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from virtualst.he_st_native_execution_v001 import card, supervisor

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ['NATIVE_EXECUTION_REPAIR_RUN'])
COUNTS = {'fake_supervisor_invocations': 0, 'fake_Popen_calls': 0,
          'literal_cleanup_executions': 0, 'actual_subprocesses': 0,
          'actual_CUDA_stage_calls': 0, 'actual_model_or_backend_calls': 0}


class MissingProcess(Exception):
    pass


class FakePermit:
    root = ROOT
    mode = 'fixture'
    card_id = 'literal_process_tree'
    def __init__(self, rss_cap):
        self.card = {'limits': {'total_wall_seconds': 10., 'process_RSS_bytes': rss_cap,
            'max_output_bytes': 2**20, 'max_json_bytes': 2**16},
            'host': {'python_executable': 'NOT_AN_EXECUTABLE'},
            'proposal': {'model_proposal': {'seed': 20261017}}}
    def require(self, stage):
        if stage != 'cuda_interface':
            raise AssertionError(stage)


class FakeProcess:
    def __init__(self, pid, rss, peak, descendants=()):
        self.pid, self.rss, self.peak = pid, rss, peak
        self.descendants = list(descendants)
        self.child_queries = 0
    def children(self, recursive):
        self.child_queries += 1
        if self.pid == os.getpid():
            raise AssertionError('Controller children are unrelated to the launched handle')
        if recursive is not True:
            raise AssertionError('Expected recursive launched-child subtree')
        return self.descendants
    def memory_info(self):
        return SimpleNamespace(rss=self.rss, peak_wset=self.peak)
    def kill(self):
        raise AssertionError('No process should be killed in a literal sampling check')


class FakeChild:
    pid = 2000000001
    def __init__(self):
        self.poll_calls = 0
    def poll(self):
        self.poll_calls += 1
        return None if self.poll_calls == 1 else 0
    def wait(self, timeout):
        return 0
    def kill(self):
        raise AssertionError('No real or fake child kill is required')


class Resource:
    pass


class FinalRepairChecks(unittest.TestCase):
    def supervisor_case(self, name, *, rss_cap=1000, vanished=False):
        output = RUN/'fixtures'/name
        output.mkdir(parents=True, exist_ok=False)
        permit = FakePermit(rss_cap)
        grandchild = FakeProcess(2000000002, 17, 18)
        parent = FakeProcess(os.getpid(), 11, 12)
        launched = FakeProcess(FakeChild.pid, 13, 14, [grandchild])
        process_queries = []
        def process(pid):
            process_queries.append(pid)
            if pid == parent.pid:
                return parent
            if pid == launched.pid:
                if vanished:
                    raise MissingProcess()
                return launched
            raise AssertionError('Unowned PID queried: '+str(pid))
        def popen(*args, **kwargs):
            COUNTS['fake_Popen_calls'] += 1
            (output/'finalresult.json').write_text(json.dumps({'status': 'PASS_STAGE', 'card_id': permit.card_id}))
            return FakeChild()
        fake_psutil = SimpleNamespace(Process=process, NoSuchProcess=MissingProcess)
        COUNTS['fake_supervisor_invocations'] += 1
        with patch.object(card, 'ExecutionPermit', FakePermit), \
                patch.object(card, 'acquire_lease', return_value={'output': str(output), 'nonce': 'literal'}), \
                patch.dict('sys.modules', {'psutil': fake_psutil}), \
                patch.object(supervisor.subprocess, 'Popen', side_effect=popen), \
                patch.object(supervisor.time, 'sleep', return_value=None):
            report = supervisor.launch(permit, card_path='literal_card', release_path='literal_release',
                mode='fixture', stage='cuda_interface')
        return report, parent, launched, process_queries

    def test_launched_subtree_excludes_controller_other_children(self):
        report, parent, launched, queries = self.supervisor_case('launched')
        self.assertEqual(report['status'], 'PASS', report)
        self.assertEqual(parent.child_queries, 0)
        self.assertGreater(launched.child_queries, 0)
        self.assertEqual(set(report['process_peaks']), {str(parent.pid), str(launched.pid), '2000000002'})
        self.assertEqual(report['sampled_tree_RSS_peak_bytes'], 41)
        self.assertEqual(report['sampled_OS_peak_sum_bytes'], 44)
        self.assertEqual(set(queries), {parent.pid, launched.pid})

    def test_prelaunch_samples_controller_only(self):
        before = COUNTS['fake_Popen_calls']
        report, parent, launched, queries = self.supervisor_case('prelaunch', rss_cap=10)
        self.assertEqual(report['failure_status'], 'PRELAUNCH_RESOURCE_CAP')
        self.assertEqual(report['child_launches'], 0)
        self.assertEqual(COUNTS['fake_Popen_calls'], before)
        self.assertEqual(queries, [parent.pid])
        self.assertEqual(parent.child_queries, 0)

    def test_exited_child_race_never_enumerates_controller_children(self):
        report, parent, launched, queries = self.supervisor_case('vanished', vanished=True)
        self.assertEqual(report['status'], 'PASS', report)
        self.assertEqual(set(report['process_peaks']), {str(parent.pid)})
        self.assertEqual(parent.child_queries, 0)
        self.assertEqual(report['sampled_tree_RSS_peak_bytes'], 11)

    def test_expired_token_and_gradient_refs_released_before_reload(self):
        # Execute the REAL frozen token dataclass definition without importing
        # Torch or creating a WindowEncoder, then the REAL stage cleanup block.
        encoder_source = ast.parse((ROOT/'src/virtualst/he_st_native_learner_v001/encoder.py').read_text())
        token_class = next(node for node in encoder_source.body if isinstance(node, ast.ClassDef) and node.name == '_ValidationToken')
        token_namespace = {'dataclass': dataclass}
        exec(compile(ast.Module(body=[token_class], type_ignores=[]), '<frozen token definition>', 'exec'), token_namespace)
        token_type = token_namespace['_ValidationToken']
        stage = ast.parse((ROOT/'src/virtualst/he_st_native_execution_v001/cuda_stage.py').read_text())
        body = next(node.body for node in stage.body if isinstance(node, ast.FunctionDef) and node.name == 'run_cuda_interface')
        start = next(i for i, node in enumerate(body) if isinstance(node, ast.Expr)
            and ast.unparse(node.value) == 'retained.clear()')
        stop = next(i for i in range(start+1, len(body)) if isinstance(body[i], ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'loaded' for target in body[i].targets))
        cleanup = ast.Module(body=body[start:stop], type_ignores=[])
        def resources():
            backbone, encoder, cache = Resource(), Resource(), Resource()
            encoder.backbone = backbone
            graph, gradient, index = Resource(), Resource(), Resource()
            graph.encoder = encoder
            token = token_type(encoder, Resource(), cache, (), (), '', (), (), '{}', 0, {}, {}, {}, active=False)
            namespace = dict(backbone=backbone, encoder=encoder, learner=graph, cache=cache,
                token=token, h=graph, V=graph, B=graph, mu=graph, score=graph,
                gradient=gradient, gradients=[gradient], local_ids=index, context_ids=index,
                retained=[graph], gc=gc, check=lambda: None)
            refs = {key: weakref.ref(value) for key, value in
                dict(backbone=backbone, encoder=encoder, cache=cache, graph=graph, gradient=gradient, indices=index, token=token).items()}
            return namespace, refs
        namespace, refs = resources()
        releases = []
        def release():
            releases.append(1)
            alive = [key for key, ref in refs.items() if ref() is not None]
            self.assertEqual(alive, [], 'Retained before second base load: '+str(alive))
        namespace['runtime'] = SimpleNamespace(release=release)
        COUNTS['literal_cleanup_executions'] += 1
        exec(compile(cleanup, '<actual CUDA-stage cleanup only>', 'exec'), namespace)
        self.assertEqual(releases, [1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
