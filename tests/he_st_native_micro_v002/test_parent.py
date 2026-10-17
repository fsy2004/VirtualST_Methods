"""Focused export/deployment/provenance and three-arm orchestration integration."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import torch

from virtualst.he_st_native_execution_v001.contracts import digest, ExecutionError
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001.contracts import Example, GlobalBatch
from virtualst.he_st_native_initialization_v001 import initialize_fit_means
from virtualst.he_st_native_micro_v001.fixture_backend import FixtureBackend as LiteralBackend
from virtualst.he_st_native_micro_v002 import ARM_IDS, RESULT_SCHEMA, METHOD_ID
from virtualst.he_st_native_micro_v002.cache import SafeWindowEncoder
from virtualst.he_st_native_micro_v002.transactions import selected_state_digest
from virtualst.he_st_native_micro_v002.export import save_verified, verify_provenance, load_verified
from virtualst.he_st_native_micro_v002.runner import run_pipeline
from virtualst.he_st_native_micro_v002.artifacts import ArtifactStore
from virtualst.he_st_native_micro_v002.backend import _clean_slot
from test_card import prepare_fixture
from test_cache import TinyBackbone, make_batch, make_budget

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ['NATIVE_V002_PARENT_RUN'])
COUNTS = dict(constructed_learners=0, constructed_backbone_reload=0,
    constructed_pipeline_calls=0, CLI_subprocesses=0, actual_model_data_CUDA_optimizer_fit_server_calls=0)

def fixture(name):
    return prepare_fixture(root=ROOT, relative=(RUN/'fixtures'/name).relative_to(ROOT).as_posix())

def backbone():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        value = TinyBackbone()
    return value

def make_export(permit, arm_id, directory):
    cfg = permit.card['proposal']['model_proposal']
    arm = next(row for row in permit.card['proposal']['arms'] if row['id'] == arm_id)
    encoder = SafeWindowEncoder(backbone(), hidden=cfg['hidden'], seed=cfg['seed'], device='cpu',
        token_retention=arm['token_retention'], adapt_late=arm['adapt_late'])
    learner = NativeLearner(encoder, tuple(permit.card['panel']['gene_ids']), arm=arm['arm'], K=cfg['K'], seed=cfg['seed'])
    COUNTS['constructed_learners'] += 1
    initialize_fit_means(learner, np.array([1., 2.], dtype=np.float64), seed=cfg['seed'])
    original = make_batch()
    batch = GlobalBatch(tuple(Example(example.image, example.targets[:, :2], example.observed[:, :2], example.weights)
        for example in original.examples), tuple(permit.card['panel']['gene_ids']))
    budget = make_budget(seconds=45.)
    costs = {}
    encoder.bind_batch(batch, budget=budget, ledger=costs)
    fence = encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=costs)
    commit = dict(schema='virtualst.native_micro_verified_commit.v002', kind='INITIAL_VERIFIED', step=0,
        verified=True, selected_state_sha256=selected_state_digest(learner), fence=fence)
    commit['commit_id'] = digest(commit)
    execution = dict(final_status='MAX_STEPS', candidate_status='VERIFIED', retained_verified_step=0,
        audit_reserve_seconds=10, executed_bp_updates=0, committed_bp_updates=0,
        committed_head_updates=0, committed_image_updates=0)
    saved = save_verified(learner, directory, permit, arm_id, commit, execution, budget=budget, ledger=costs)
    return learner, batch, budget, saved


class ParentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_verified_three_files_frozen_deployment_reload_equivalence(self):
        f = fixture('reload'); arm = ARM_IDS[0]
        directory = RUN/'deployment_reload'
        learner, batch, budget, saved = make_export(f['permit'], arm, directory)
        proof = verify_provenance(directory, f['permit'], arm)
        self.assertEqual(proof['training_method_id'], METHOD_ID)
        self.assertEqual({path.name for path in directory.iterdir()}, {'metadata.json', 'state.npz', 'training_provenance.json'})
        calls = []
        def factory(ref):
            calls.append(ref); COUNTS['constructed_backbone_reload'] += 1; return backbone()
        loaded = load_verified(directory, f['permit'], arm, RUN/'two_file_view', backbone_factory=factory,
            device='cpu', ledger={}, expected_base_reference=learner.encoder.base_reference)
        self.assertEqual(len(calls), 1)
        image = batch.examples[0].image
        expected = learner.predict(image, budget=budget)
        actual = loaded.predict(image, budget=make_budget())
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual({path.name for path in (RUN/'two_file_view').iterdir()}, {'metadata.json', 'state.npz'})

    def test_provenance_tamper_refuses_before_base_factory(self):
        f = fixture('tamper'); directory = RUN/'tamper_model'
        learner, _, _, _ = make_export(f['permit'], ARM_IDS[1], directory)
        path = directory/'training_provenance.json'; value = json.loads(path.read_text())
        value['last_verified']['step'] = 99; path.write_text(json.dumps(value))
        calls = []
        with self.assertRaises(ExecutionError):
            load_verified(directory, f['permit'], ARM_IDS[1], RUN/'forbidden_view',
                backbone_factory=lambda ref: calls.append(ref), device='cpu', ledger={},
                expected_base_reference=learner.encoder.base_reference)
        self.assertEqual(calls, []); self.assertFalse((RUN/'forbidden_view').exists())

    def test_precision_limited_model_explicit_v002_admission(self):
        f = fixture('precision'); directory = RUN/'precision_model'
        make_export(f['permit'], ARM_IDS[1], directory)
        output = RUN/'precision_store'; output.mkdir()
        selected = output/'selected'; shutil.copytree(directory, selected)
        store = ArtifactStore(output, f['card'])
        ref = store.model(ARM_IDS[1], dict(artifact_dir=selected, status='PRECISION_LIMITED', state_valid=True))
        row = store.verify_ref(ref)
        self.assertEqual(row['status'], 'PRECISION_LIMITED'); self.assertIs(row['optimization_limited'], True)

    def test_complete_three_arm_pipeline_and_barriers(self):
        f = fixture('pipeline')
        class Backend(LiteralBackend):
            def fit(self, arm, context, permit, output, ledger):
                self.calls.append(('fit', arm['id']))
                directory = Path(output)/'deployment'/arm['id']
                _, _, _, saved = make_export(permit, arm['id'], directory)
                commit = saved['commit']; execution = saved['provenance']['execution']
                return dict(artifact_dir=directory, status='MAX_STEPS', state_valid=True,
                    details=dict(training_method_id=METHOD_ID, last_verified_commit_id=commit['commit_id'],
                        last_verified_commit=commit, last_verified_step=0, candidate_status='VERIFIED',
                        audit_reserve_seconds=10, execution_counts=execution,
                        cap_explanation='Constructed initialized state; zero optimization'))
        backend = Backend(); COUNTS['constructed_pipeline_calls'] += 1
        result = run_pipeline(f['permit'], backend)
        self.assertEqual(result['schema'], RESULT_SCHEMA)
        self.assertEqual(len(result['models']), 3)
        self.assertEqual(sum(map(len, result['predictions'].values())), 12)
        kinds = [row[0] for row in backend.calls]
        self.assertLess(max(i for i, kind in enumerate(kinds) if kind == 'fit'), kinds.index('predict'))
        self.assertLess(max(i for i, kind in enumerate(kinds) if kind == 'predict'), kinds.index('held'))
        self.assertEqual([row[1] for row in backend.calls if row[0] == 'held'], ['E1','F1','G2','H1'])

    def test_cleanup_only_known_three_files(self):
        root = RUN/'cleanup'; slot = root/'slot'; slot.mkdir(parents=True)
        (slot/'unknown.txt').write_text('retain')
        with self.assertRaises(ExecutionError):
            _clean_slot(slot, root)
        self.assertTrue((slot/'unknown.txt').exists())

    def test_cli_actual_refuses_constructed_card_before_output(self):
        f = fixture('cli')
        env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-B', '-m', 'virtualst.he_st_native_micro_v002.cli', 'run',
            '--root', str(ROOT), '--card', str(ROOT/f['card_path']), '--release', str(ROOT/f['release_path'])]
        COUNTS['CLI_subprocesses'] += 1
        value = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=env, timeout=15)
        (RUN/'CLI_stdout.txt').write_text(value.stdout); (RUN/'CLI_stderr.txt').write_text(value.stderr)
        self.assertNotEqual(value.returncode, 0)
        self.assertFalse((ROOT/f['card']['output_relative']).exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
