"""Finite D340 affected checks; execute only through the released supervisor.

This file adds no biological endpoint and does not repeat the accepted 180-step
RGB learning check. The numerical reference uses literal dense equations.
"""
from pathlib import Path
import argparse
from contextlib import contextmanager
import copy
import dataclasses
import gc
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
import traceback
import unittest
import weakref
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
sys.path.append(str(USER_SITE))
sys.path.insert(0, str(REPO/'src'))
import numpy as np
import torch
from _fixtures_v001 import (GENES, factory, limits, make_hcase, make_inputs,
                             make_system, trusted_layout)
from _oracles_v001 import (objective_literal, rows_literal, raw_mse_literal,
                            grouped_relative_literal)
from virtualst.image_context_measure_v002 import MeasureSpec, Graph
from virtualst.image_context_study_v001.training import fit
from virtualst.image_context_study_v001.initialization import initialize_common, state_hash

ARTIFACTS = None
OBS = {}
torch.set_num_threads(1)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def state(model): return {n: v.detach().clone() for n, v in model.state_dict().items()}
def flags(model): return {n: bool(p.requires_grad) for n, p in model.named_parameters()}
def modes(model): return {n: bool(m.training) for n, m in model.named_modules()}


def spec(mode='dynamic', programs=2):
    return MeasureSpec(feature_dim=16, genes=GENES, programs=programs, rank=2,
                       width=5, mode=mode, seed=41,
                       assay_id='invented_native_integer_counts',
                       feature_provenance='retained_Tiny_RGB_source_API',
                       area_unit='one_original_native_support_identity_A')


def assert_state(test, actual, expected, *, exact=False):
    test.assertEqual(set(actual), set(expected))
    for n, v in expected.items():
        tol = (0, 0) if exact else ((3e-4, 3e-7) if n.startswith('tail.') else (3e-10, 3e-11))
        torch.testing.assert_close(actual[n], v, rtol=tol[0], atol=tol[1])


def assert_nested(test, actual, expected, *, exact=False):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0 if exact else 4e-4,
                                   atol=0 if exact else 5e-8)
    elif isinstance(expected, dict):
        test.assertEqual(set(actual), set(expected))
        for key in expected: assert_nested(test, actual[key], expected[key], exact=exact)
    elif isinstance(expected, (tuple, list)):
        test.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected): assert_nested(test, a, b, exact=exact)
    else: test.assertEqual(actual, expected)


class ConstructedTests(unittest.TestCase):
    def location(self, name):
        p = ARTIFACTS/name; p.mkdir(exist_ok=False); return p

    def test_01_literal_dense_covectors_gradients_oldAdam_step(self):
        system, scenes, cases, _ = make_system(self.location('literal'), spec())
        duplicate = Graph(torch.tensor([[1, 1, 2]]*5, dtype=torch.int64),
                          torch.tensor([[.25, .25, .5]]*5, dtype=torch.float64))
        selected = []
        for index, case in enumerate(cases):
            mask = torch.zeros_like(case.observed)
            mask[0, :2 if index == 1 else 3] = True
            if index == 2: mask[3, 2] = True
            selected.append(dataclasses.replace(case, scene=dataclasses.replace(case.scene, graph=duplicate),
                            observed=mask, counts=torch.where(mask, case.counts, torch.full_like(case.counts, float('nan')))))
        cases = selected
        original = state(system.model); ancestry = copy.deepcopy(system.ancestry)
        original_flags = flags(system.model); original_modes = modes(system.model)
        features = []; zs = []
        dense_loss = objective_literal(system, cases, leaves=features, zs=zs)
        dense_loss.backward()
        dense = {n: p.grad.detach().clone() for n, p in system.model.named_parameters() if p.requires_grad}
        sender_norms = [float(z.grad[1:3].abs().sum()) for z in zs]
        self.assertTrue(all(v > 1e-9 for v in sender_norms))
        self.assertTrue(all(torch.isfinite(v).all() for v in dense.values()))
        expected_optimizer = torch.optim.Adam([p for p in system.model.parameters() if p.requires_grad], lr=.003)
        expected_optimizer.step()
        expected_parameters = state(system.model); expected_adam = copy.deepcopy(expected_optimizer.state_dict())
        system.model.load_state_dict(original); system.model.zero_grad(set_to_none=True)
        actual = {}; encoder_calls = []; grad_modes = []
        forward_encoder = system.model.core.encoder.forward
        forward_tail = system.model.tail.forward
        def encoder(*args, **kwargs):
            encoder_calls.append(1); return forward_encoder(*args, **kwargs)
        def sensitive_tail(*args, **kwargs):
            enabled = torch.is_grad_enabled(); grad_modes.append(enabled)
            value = forward_tail(*args, **kwargs)
            return value if enabled else value+.025
        def hook(phase, model, optimizer, receipt):
            if phase == 'before_step':
                actual.update({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
        with patch.object(system.model.core.encoder, 'forward', encoder), patch.object(system.model.tail, 'forward', sensitive_tail):
            receipt = fit(system, cases, steps=1, lr=.003, deadline=time.monotonic()+120., hook=hook)
        self.assertEqual(receipt['commits'], 1); self.assertEqual(receipt['rollbacks'], 0)
        self.assertEqual(set(actual), set(dense))
        errors = {}
        for name, gradient in dense.items():
            tol = (3e-4, 3e-7) if name.startswith('tail.') else (3e-10, 3e-11)
            torch.testing.assert_close(actual[name], gradient, rtol=tol[0], atol=tol[1])
            errors[name] = float((actual[name]-gradient).abs().max())
        assert_state(self, state(system.model), expected_parameters)
        assert_nested(self, receipt['optimizer_state'], expected_adam)
        self.assertLessEqual(len(encoder_calls), 2*len(cases))
        self.assertTrue(grad_modes and all(grad_modes))
        self.assertEqual(flags(system.model), original_flags); self.assertEqual(modes(system.model), original_modes)
        assert_state(self, system.ancestry, ancestry, exact=True)
        self.assertAlmostEqual(receipt['losses'][0], float(dense_loss.detach()), places=10)
        OBS['literal_dense'] = dict(max_gradient_errors=errors, sender_z_covector_L1=sender_norms,
            encoder_calls=len(encoder_calls), slides=len(cases), unequal_patient_entry_denominators=[5, 4],
            repeated_sender_scatter_add=True, oldAdam_step_and_moments_match=True,
            full_gene_normalization=True, same_grad_enabled_capture_and_tail_replay=True)

    def test_02_failure_deadline_rollback_keeps_actual_work(self):
        records = []
        for failure in ('poststep_error', 'poststep_deadline', 'replay_mismatch', 'secondstep_error', 'endlease_deadline'):
            system, _, cases, _ = make_system(self.location(failure), spec())
            system.model.register_buffer('verification_buffer', torch.tensor([3.], dtype=torch.float64))
            original = state(system.model); original_flags = flags(system.model)
            before_random = random.getstate(); before_torch = torch.get_rng_state().clone()
            before_numpy = np.random.get_state()
            observed_optimizer = []; observed_before_opt = []; after_rollback_opt = []
            accepted = {}
            real_adam = torch.optim.Adam
            fake_clock = {'expired': False}
            def hook(phase, model, optimizer, receipt):
                if phase == 'before_step': observed_before_opt.append(copy.deepcopy(optimizer.state_dict()))
                if phase == 'after_step':
                    if failure == 'secondstep_error' and receipt['attempts'] == 1:
                        accepted['model'] = state(model); accepted['optimizer'] = copy.deepcopy(optimizer.state_dict())
                        return
                    random.random(); torch.rand(1); np.random.random(); model.verification_buffer.add_(1.)
                    if failure == 'poststep_error': raise RuntimeError('invented poststep failure')
                    if failure == 'poststep_deadline': fake_clock['expired'] = True
                    if failure == 'secondstep_error': raise RuntimeError('invented second-step failure with nonempty Adam')
            def adam(*args, **kwargs):
                optimizer = real_adam(*args, **kwargs); observed_optimizer.append(optimizer)
                return optimizer
            original_tail = system.model.tail.forward; calls = []
            def mismatch(*args, **kwargs):
                calls.append(1); result = original_tail(*args, **kwargs)
                return result+.125 if len(calls) > 3 else result
            real_time = time.monotonic
            def clock(): return real_time()+10000. if fake_clock['expired'] else real_time()
            bank = cases[0].scene.bank; original_lease = bank.lease
            @contextmanager
            def slow_closing_lease(*args, **kwargs):
                with original_lease(*args, **kwargs) as value:
                    yield value
                # Advance the finite clock only after the actual authenticated
                # bank guard has closed; no blocking sleep or old job is used.
                fake_clock['expired'] = True
            with patch.object(torch.optim, 'Adam', adam), patch('virtualst.image_context_study_v001.training.time.monotonic', clock):
                if failure == 'endlease_deadline':
                    with patch.object(bank, 'lease', slow_closing_lease):
                        receipt = fit(system, cases, steps=2, lr=.003, deadline=real_time()+120., hook=hook)
                elif failure == 'replay_mismatch':
                    with patch.object(system.model.tail, 'forward', mismatch):
                        receipt = fit(system, cases, steps=2, lr=.003, deadline=real_time()+120., hook=hook)
                else:
                    receipt = fit(system, cases, steps=2, lr=.003, deadline=real_time()+120., hook=hook)
            assert_state(self, state(system.model), accepted.get('model', original), exact=True)
            self.assertEqual(flags(system.model), original_flags)
            self.assertEqual(random.getstate(), before_random)
            torch.testing.assert_close(torch.get_rng_state(), before_torch, rtol=0, atol=0)
            after_numpy = np.random.get_state()
            self.assertEqual(after_numpy[0], before_numpy[0]); np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
            self.assertEqual(after_numpy[2:], before_numpy[2:])
            self.assertTrue(all(p.grad is None for p in system.model.parameters()))
            committed = 1 if failure == 'secondstep_error' else 0
            self.assertEqual(receipt['attempts'], 1+committed); self.assertEqual(receipt['commits'], committed)
            self.assertEqual(receipt['rollbacks'], 1)
            if committed:
                self.assertTrue(receipt['optimizer_state']['state'])
                assert_nested(self, receipt['optimizer_state'], accepted['optimizer'], exact=True)
                assert_nested(self, observed_optimizer[0].state_dict(), accepted['optimizer'], exact=True)
            else:
                self.assertEqual(receipt['optimizer_state']['state'], {})
                self.assertEqual(observed_optimizer[0].state_dict()['state'], {})
            self.assertEqual(system.ledger.counts['joint_attempts'], 1+committed)
            self.assertEqual(system.ledger.counts['joint_rollbacks'], 1)
            self.assertGreater(receipt['rows'], 0)
            records.append(dict(failure=failure, receipt={k:v for k,v in receipt.items() if k!='optimizer_state'},
                                actual_ledger=system.ledger.snapshot()))
        OBS['rollback'] = records

    def test_03_fit_only_common_mean_symmetry_and_next_step_alive(self):
        from virtualst.image_context_study_v001.contracts import ARMS
        from virtualst.native_response_optimized_v001.imaging import ImageEngine
        from virtualst.native_response_optimized_v001.contracts import Ledger
        from virtualst.image_context_measure_v002 import System
        from _fixtures_v001 import BASE
        directory = self.location('initialize')
        template, scenes, cases, session = make_system(directory/'base', spec())
        # One patient never observes g2; the other observes only zero g2 counts.
        # A rare/zero gene cannot force all other program contrasts to vanish.
        changed = []
        for case in cases:
            mask = case.observed.clone(); y = case.counts.clone()
            y[:, 0] *= 30
            if case.patient_id == 'patient_B': mask[:, 2] = False
            y[:, 2] = 0.
            y = torch.where(mask, y, torch.full_like(y, float('nan')))
            changed.append(dataclasses.replace(case, counts=y, observed=mask))
        cases = changed
        # Literal optimum of the ACTUAL patient-entry-normalized objective:
        # mu_g = sum_p(s_pg / den_p) / sum_p(n_pg / den_p).
        patients = sorted({c.patient_id for c in cases}); expected = []
        denominators = {p: sum(int(c.observed.sum()) for c in cases if c.patient_id == p) for p in patients}
        for g in range(len(GENES)):
            numerator = 0.; denominator = 0.
            for patient in patients:
                vals = [float(c.counts[i, g]) for c in cases if c.patient_id == patient
                        for i in range(len(c.scene.support_ids)) if bool(c.observed[i, g])]
                numerator += sum(vals)/denominators[patient]
                denominator += len(vals)/denominators[patient]
            expected.append(max(numerator/denominator, 1e-6))
        systems = []; records = {}; signatures = set()
        for arm, (mode, programs, frozen) in ARMS.items():
            arm_spec = dataclasses.replace(spec(mode, programs), width=16)
            system = System(ImageEngine(factory, device='cpu', base_reference=BASE, limits=limits(), ledger=Ledger()),
                            arm_spec, architecture='constructed_fake')
            initial = initialize_common(system, cases)
            torch.testing.assert_close(torch.tensor(initial['mean'], dtype=torch.float64),
                                       torch.tensor(expected, dtype=torch.float64), rtol=3e-14, atol=3e-14)
            signatures.add((initial['tail_hash'], initial['encoder_hash']))
            for scene in scenes:
                mu = system.predict(scene)
                torch.testing.assert_close(mu, torch.tensor(expected, dtype=torch.float64)[None].expand_as(mu), rtol=3e-14, atol=3e-14)
            if mode != 'direct':
                p = system.model.core.V.detach().softmax(-1)
                self.assertGreater(float((p[0, :2]-p[-1, :2]).abs().max()), 1e-4)
            systems.append(system)
            records[arm] = dict(initial=initial, before=state(system.model), flags=flags(system.model), modes=modes(system.model))
        self.assertEqual(len(signatures), 1)
        # All six models coexist here: no tensor storage/optimizer state sharing.
        storages = [set(p.data_ptr() for p in s.model.parameters()) for s in systems]
        for i in range(len(storages)):
            for j in range(i): self.assertFalse(storages[i] & storages[j])
        output = {}
        for (arm, (_, _, frozen)), system in zip(ARMS.items(), systems):
            record = records[arm]; gradients = []
            def hook(phase, model, optimizer, receipt):
                if phase == 'before_step':
                    gradients.append({n: float(p.grad.abs().sum()) for n,p in model.named_parameters()
                                      if p.requires_grad and p.grad is not None})
            receipt = fit(system, cases, steps=2, lr=.003, deadline=time.monotonic()+120., frozen_image=frozen, hook=hook)
            self.assertEqual(receipt['commits'], 2)
            named = [(n,p) for n,p in system.model.named_parameters() if p.requires_grad and not (frozen and n.startswith('tail.'))]
            excluded = 2*system.model.spec.width*(system.model.spec.programs+system.model.spec.rank) if system.model.spec.mode == 'local' else 0
            self.assertEqual(receipt['active_names'], [n for n,p in named])
            self.assertEqual(receipt['active_parameters'], sum(p.numel() for n,p in named))
            self.assertEqual(receipt['effective_active_parameters'], sum(p.numel() for n,p in named)-excluded)
            self.assertEqual(receipt['effective_decoder_parameters'], sum(p.numel() for n,p in named if n.startswith('core.') and not n.startswith('core.encoder.'))-excluded)
            self.assertEqual(flags(system.model), record['flags']); self.assertEqual(modes(system.model), record['modes'])
            self.assertTrue(any(v > 1e-9 for n,v in gradients[0].items() if n.startswith('core.') and not n.startswith('core.encoder.')))
            self.assertGreater(sum(v for n,v in gradients[1].items() if n.startswith('core.encoder.')), 1e-10)
            if frozen:
                for n,v in record['before'].items():
                    if n.startswith('tail.'): torch.testing.assert_close(system.model.state_dict()[n], v, rtol=0, atol=0)
                self.assertFalse(any(n.startswith('tail.') for n in receipt['active_names']))
                self.assertEqual(receipt['image_replay_rows'], 0)
            else:
                self.assertGreater(sum(v for n,v in gradients[1].items() if n.startswith('tail.')), 1e-10)
            output[arm] = dict(init=record['initial'], commits=receipt['commits'], gradient_L1=gradients,
                               active_names=receipt['active_names'], active_parameters=receipt['active_parameters'],
                               effective_active_parameters=receipt['effective_active_parameters'],
                               effective_decoder_parameters=receipt['effective_decoder_parameters'],
                               runtime_trainable_parameters=receipt['runtime_trainable_parameters'],
                               runtime_flags=flags(system.model), frozen_tail_equal=frozen)
        OBS['common_initialization'] = dict(expected_mean=expected, common_shared_state=True,
            six_independent_model_storages=True, program_symmetry_broken=True, next_step_alive=True, arms=output)

    def test_04_six_arm_serial_public_seal_once_truth_saved_score(self):
        from virtualst.image_context_study_v001.contracts import StudyPlan, ARMS
        from virtualst.image_context_study_v001.workflow import run_study, validate_seal, score_saved
        from virtualst.native_response_optimized_v001.imaging import ImageEngine
        from virtualst.native_response_optimized_v001.contracts import Ledger
        from virtualst.native_response_optimized_v001.source import SourceSession, DirectoryAssay
        from virtualst.image_context_measure_v002 import System
        import virtualst.native_response_optimized_v001.source as source_module
        from _fixtures_v001 import BASE
        directory = self.location('workflow')
        session, native = make_inputs(directory/'inputs', include_held=True)
        template, _, cases, _ = make_system(directory/'base', spec(), session=session)
        heldids = ('h0', 'h1', 'j0', 'k0')
        held = template.prepare(session.H_only(), heldids, directory/'held_bank', math.inf, k=2)
        identity = {cid: dict(patient_id=v['patient_id'], source_id=v['source_id'], H_identity=session.case(cid).identity,
                    support_ids=list(v['support_ids']), alias_ids=[], reported_patient_id=None)
                    for cid,v in native.items()}
        plan = StudyPlan(genes=GENES, fit_ids=('a0', 'a1', 'b0'), held_ids=heldids,
                         identity=identity, data_pins={'invented_fixture': 'D340_not_realdata'},
                         panel_pin={'genes': list(GENES), 'origin': 'invented_prespecified'},
                         split_pin={'origin': 'invented_patient_disjoint'},
                         steps=2, lr=.003, seconds_per_arm=90., seed=41)
        target = directory/'group'; provider_calls = []; models = []; factory_events = []
        def system_factory(*, arm, mode, programs, width, seed):
            self.assertEqual(provider_calls, [])
            if models: self.assertIsNone(models[-1](), 'previous fitting model still alive')
            s = System(ImageEngine(factory, device='cpu', base_reference=BASE, limits=limits(), ledger=Ledger()),
                       dataclasses.replace(spec(mode, programs), width=width, seed=seed), architecture='constructed_fake')
            models.append(weakref.ref(s)); factory_events.append(arm)
            return s
        def forbidden(*args, **kwargs): raise AssertionError('RNA source unavailable after fitting views constructed')
        def truth_provider():
            provider_calls.append(1); self.assertEqual(len(provider_calls), 1)
            checked_plan, seal = validate_seal(target)
            self.assertEqual(len(seal['files']), len(ARMS)*len(heldids))
            self.assertTrue(all((target/a/'study.json').is_file() for a in ARMS))
            self.assertTrue(all(m() is None for m in models))
            return {cid: {key: native[cid][key].numpy() if isinstance(native[cid][key], torch.Tensor) else native[cid][key]
                          for key in ('counts', 'observed', 'genes', 'support_ids', 'patient_id')}
                    for cid in heldids}
        load_kwargs = dict(root=REPO, device='cpu', limits=limits(), ledger=Ledger(),
                           constructed_factory=factory, trusted_layout=trusted_layout())
        with patch.object(SourceSession, 'assay_block', forbidden), patch.object(DirectoryAssay, 'read', forbidden), patch.object(source_module, 'aligned_read', forbidden):
            result = run_study(plan, target, system_factory=system_factory, fit_cases=cases,
                               held_scenes=held, load_kwargs=load_kwargs, truth_provider=truth_provider)
        self.assertEqual(factory_events, list(ARMS)); self.assertEqual(len(provider_calls), 1)
        case_mse = {}
        for cid in heldids:
            y = np.load(target/('truth__'+cid+'__counts.npy'), allow_pickle=False).tolist()
            m = np.load(target/('truth__'+cid+'__observed.npy'), allow_pickle=False).tolist()
            case_mse[cid] = {a: raw_mse_literal(np.load(target/(a+'__'+cid+'.npy'), allow_pickle=False).tolist(), y, m) for a in ARMS}
        for arm in ARMS:
            for cid in heldids: self.assertAlmostEqual(result['raw_mse'][arm][cid], case_mse[cid][arm], places=12)
            expected = grouped_relative_literal(case_mse, 'frozen_image_direct', arm,
                       {cid: identity[cid]['patient_id'] for cid in heldids},
                       {cid: identity[cid]['source_id'] for cid in heldids})
            key = 'source_patient_equal_mean_case_relative_improvement'
            self.assertAlmostEqual(result[key][arm], expected, places=12)
        with patch('virtualst.image_context_study_v001.training.fit', forbidden), patch('virtualst.image_context_study_v001.persistence.load', forbidden):
            recomputed = score_saved(target)
        self.assertEqual(recomputed, result); self.assertEqual(len(provider_calls), 1)
        # A separate saved-only process forbids importing numerical model
        # packages at the import boundary, rather than merely patching load().
        code = '''import sys,json
from pathlib import Path
sys.path.append(sys.argv[2]);sys.path.insert(0,str(Path(sys.argv[3])/'src'))
class NoModels:
 def find_spec(self,name,path=None,target=None):
  forbidden=('torch','virtualst.image_context_measure_v002','virtualst.native_context_measure_v001','virtualst.native_response_optimized_v001')
  if any(name==p or name.startswith(p+'.') for p in forbidden): raise RuntimeError('Saved scorer imported model package '+name)
sys.meta_path.insert(0,NoModels())
from virtualst.image_context_study_v001.workflow import score_saved
value=score_saved(sys.argv[1])
print(json.dumps({'scores':value,'torch_imported':'torch' in sys.modules,'project_imports':sorted(n for n in sys.modules if n.startswith('virtualst'))}))
'''
        saved_command = [sys.executable, '-s', '-B', '-X', 'utf8', '-c', code, str(target), str(USER_SITE), str(REPO)]
        saved_child = subprocess.run(saved_command, cwd=str(REPO), stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        (directory/'saved_child_stdout.json').write_bytes(saved_child.stdout)
        (directory/'saved_child_stderr.txt').write_bytes(saved_child.stderr)
        self.assertEqual(saved_child.returncode, 0, saved_child.stderr.decode(errors='replace'))
        saved_record = json.loads(saved_child.stdout)
        self.assertFalse(saved_record['torch_imported']); self.assertEqual(saved_record['scores'], result)
        # New H-only image and outer predictor in a fresh process with no source
        # assay access or original pretrained weight loader available.
        newhc, params = make_hcase(directory/'newH', 'new_RGB', 'new_patient', sign=-1)
        from virtualst.native_response_optimized_v001.source import HOnlySession
        from virtualst.image_context_study_v001.persistence import load
        loaded = load(target/'dynamic', **load_kwargs)
        newview = HOnlySession({newhc.case_id: newhc}, limits=limits(), ledger=Ledger())
        newscene = loaded.prepare(newview, (newhc.case_id,), directory/'newH_bank', math.inf, k=2)[0]
        expected = loaded.predict(newscene).numpy()
        beforeflags = flags(loaded.model); beforemodes = modes(loaded.model)
        np.save(directory/'expected_newH.npy', expected, allow_pickle=False)
        write(directory/'child_request.json', dict(bundle=str(target/'dynamic'), H_params=params,
              expected_flags=beforeflags, expected_modes=beforemodes))
        del loaded, newscene, newview, newhc, template, cases, held, session
        gc.collect()
        command = [sys.executable, '-s', '-B', '-X', 'utf8', str(Path(__file__).resolve()),
                   '--fresh-child', str(directory/'child_request.json'), '--artifact-dir', str(directory/'fresh')]
        done = subprocess.run(command, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        (directory/'fresh_stdout.txt').write_bytes(done.stdout); (directory/'fresh_stderr.txt').write_bytes(done.stderr)
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors='replace'))
        np.testing.assert_array_equal(np.load(directory/'fresh'/'newH.npy', allow_pickle=False), expected)
        OBS['serial_workflow'] = dict(arms=list(ARMS), held_cases=4, prediction_shards=24,
            steps_per_arm=2, provider_calls=1, all_prediction_and_public_state_saved_before_truth=True,
            fitting_model_dropped_between_arms=True, raw_MSE_independent_scalar_recomputation=True,
            saved_only_no_refit_no_load=True, fresh_process_new_H_equal=True,
            fresh_saved_score_model_import_forbidden=saved_record,
            primary_reference='frozen_image_direct', primary_reference_status='own_matched_reference_not_official_reproduction',
            scientific_scope='invented computational conduct only')


    def test_05_saved_outer_and_prediction_truth_schema_rejections(self):
        from virtualst.image_context_study_v001.persistence import load
        from virtualst.image_context_study_v001.workflow import validate_seal, score_saved
        from virtualst.native_response_optimized_v001.contracts import Ledger
        directory = self.location('schema'); group = ARTIFACTS/'workflow'/'group'
        self.assertTrue((group/'predictions_sealed.json').is_file(), 'full workflow evidence required')
        factory_calls = []
        def poison(): factory_calls.append(1); raise AssertionError('Factory ran before state rejection')
        def outer_case(name, mutate):
            target = directory/name; shutil.copytree(group/'dynamic', target)
            meta = json.loads((target/'study.json').read_text())
            mutate(target, meta); write(target/'study.json', meta)
            with self.assertRaises((ValueError, TypeError, KeyError, FileNotFoundError)):
                load(target, root=REPO, device='cpu', limits=limits(), ledger=Ledger(),
                     constructed_factory=poison, trusted_layout=trusted_layout())
            self.assertEqual(factory_calls, [])
        outer_case('wrong_own_source', lambda target, meta: meta['source_pins'].__setitem__('training.py', '0'*64))
        def inner_flag(target, meta):
            path = target/'model'/'bundle.json'; inner = json.loads(path.read_text())
            inner['flags']['tail.norm.weight'] = False
            write(path, inner); meta['files']['model/bundle.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
        outer_case('wrong_canonical_tail_flag', inner_flag)
        valid = group/'dynamic'
        total = sum(p.stat().st_size for p in (valid/'model').iterdir())
        maximum = max(p.stat().st_size for p in (valid/'model').iterdir())
        total_cap = max(maximum, (valid/'study.json').stat().st_size)+1
        self.assertGreater(total, total_cap)
        for cap in (dataclasses.replace(limits(), max_artifact_bytes=1),
                    dataclasses.replace(limits(), max_array_bytes=1),
                    dataclasses.replace(limits(), max_artifact_bytes=total_cap)):
            with self.assertRaises((ValueError, MemoryError)):
                load(valid, root=REPO, device='cpu', limits=cap, ledger=Ledger(),
                     constructed_factory=poison, trusted_layout=trusted_layout())
            self.assertEqual(factory_calls, [])
        def group_case(name, mutate, scorer):
            target = directory/name; shutil.copytree(group, target)
            mutate(target)
            with self.assertRaises((ValueError, TypeError, KeyError, FileNotFoundError)): scorer(target)
        def wrong_prediction(target):
            name = 'dynamic__h0.npy'; p = target/name
            np.save(p, np.load(p, allow_pickle=False).astype(np.float32), allow_pickle=False)
            seal = json.loads((target/'predictions_sealed.json').read_text())
            seal['files'][name] = hashlib.sha256(p.read_bytes()).hexdigest(); write(target/'predictions_sealed.json', seal)
        group_case('authenticated_wrong_prediction_dtype', wrong_prediction, validate_seal)
        def missing_truth_pin(target):
            seal = json.loads((target/'truth_sealed.json').read_text()); seal['files'].pop(next(iter(seal['files'])))
            write(target/'truth_sealed.json', seal)
        group_case('unsealed_truth_member', missing_truth_pin, score_saved)
        def noninteger_truth(target):
            name = 'truth__h0__counts.npy'; p = target/name
            y = np.load(p, allow_pickle=False); y[0, 0] += .5; np.save(p, y, allow_pickle=False)
            seal = json.loads((target/'truth_sealed.json').read_text())
            seal['files'][name] = hashlib.sha256(p.read_bytes()).hexdigest(); write(target/'truth_sealed.json', seal)
        group_case('authenticated_noninteger_truth', noninteger_truth, score_saved)
        OBS['saved_schema'] = dict(outer_source_and_canonical_flags_before_factory=True,
            outer_metadata_member_total_caps_before_factory=True,
            authenticated_wrong_prediction_dtype_rejected_before_truth=True,
            truth_exact_inventory_and_native_integer_rejected=True)

    def test_06_partial_fit_exports_rollback_state_without_truth(self):
        from virtualst.image_context_study_v001.contracts import StudyPlan
        from virtualst.image_context_study_v001.workflow import run_study
        from virtualst.native_response_optimized_v001.imaging import ImageEngine
        from virtualst.native_response_optimized_v001.contracts import Ledger
        from virtualst.image_context_measure_v002 import System
        from virtualst.image_context_study_v001.data import fit_scenes, OnceHeldTruth
        from _fixtures_v001 import BASE
        directory = self.location('partial')
        session, native = make_inputs(directory/'inputs', include_held=True)
        template, scenes, cases, _ = make_system(directory/'base', spec(), session=session)
        rebound = fit_scenes(scenes, [session.case(c.scene.case_id) for c in cases],
                            {c.scene.case_id: session.assays[c.scene.case_id].directory for c in cases},
                            GENES, limits=limits(), ledger=Ledger())
        for actual, original in zip(rebound, cases):
            torch.testing.assert_close(actual.counts, original.counts, rtol=0, atol=0, equal_nan=True)
            self.assertTrue(torch.equal(actual.observed, original.observed))
        delayed = OnceHeldTruth({'not_opened': {'descriptor': 'invented'}}, GENES, directory/'never_opened',
                                limits=limits(), ledger=Ledger(), deadline=time.monotonic()+30.)
        self.assertFalse(delayed.called); self.assertFalse((directory/'never_opened').exists())
        with patch('virtualst.native_response_optimized_v001.adapters.ingest_her2st', side_effect=RuntimeError('invented first open failure')):
            with self.assertRaisesRegex(RuntimeError, 'invented first open failure'): delayed()
            with self.assertRaisesRegex(RuntimeError, 'already requested'): delayed()
        heldids = ('h0',)
        held = template.prepare(session.H_only(), heldids, directory/'held_bank', math.inf, k=2)
        ids = ('a0', 'a1', 'b0')+heldids
        identity = {cid: dict(patient_id=native[cid]['patient_id'], source_id=native[cid]['source_id'], H_identity=session.case(cid).identity,
                             support_ids=list(native[cid]['support_ids']), alias_ids=[], reported_patient_id=None) for cid in ids}
        plan = StudyPlan(genes=GENES, fit_ids=ids[:3], held_ids=heldids, identity=identity,
                         data_pins={'invented': 'only'}, panel_pin={'prespecified': list(GENES)},
                         split_pin={'prespecified': list(ids)}, steps=2, lr=.003, seconds_per_arm=90.)
        def build(**kwargs):
            return System(ImageEngine(factory, device='cpu', base_reference=BASE, limits=limits(), ledger=Ledger()),
                          dataclasses.replace(spec(kwargs['mode'], kwargs['programs']), width=kwargs['width']), architecture='constructed_fake')
        provider_calls = []
        def truth(): provider_calls.append(1); raise AssertionError('partial fit consumed truth')
        admission_records = []
        for admission in ('before_factory', 'after_factory'):
            factory_calls = []; real_time = time.monotonic; tick = {'expired': False}
            def clock(): return real_time()+10000. if tick['expired'] else real_time()
            def admitted_factory(**kwargs):
                factory_calls.append(1)
                if admission == 'before_factory': raise AssertionError('Insufficient reserve entered factory')
                system = build(**kwargs); tick['expired'] = True
                return system
            with patch('virtualst.image_context_study_v001.workflow.time.monotonic', clock):
                rejected = run_study(plan, directory/('global_'+admission), system_factory=admitted_factory,
                         fit_cases=rebound, held_scenes=held, load_kwargs={}, truth_provider=truth,
                         common_deadline=real_time()+120.,
                         export_reserve_seconds=240. if admission == 'before_factory' else 1.)
            self.assertEqual(rejected['status'], 'inconclusive_common_deadline')
            self.assertFalse(rejected['truth_consumed']); self.assertEqual(provider_calls, [])
            self.assertEqual(len(factory_calls), 0 if admission == 'before_factory' else 1)
            self.assertFalse((directory/('global_'+admission)/'truth_access_started.json').exists())
            admission_records.append(rejected)
        def fail_after_step(phase, *args):
            if phase == 'after_step': raise RuntimeError('invented partial group failure')
        original_fit = fit
        def incomplete(*args, **kwargs): return original_fit(*args, **kwargs, hook=fail_after_step)
        target = directory/'group'
        with patch('virtualst.image_context_study_v001.training.fit', incomplete):
            result = run_study(plan, target, system_factory=build, fit_cases=rebound, held_scenes=held,
                               load_kwargs=dict(root=REPO, device='cpu', limits=limits(), ledger=Ledger(),
                                                constructed_factory=factory, trusted_layout=trusted_layout()), truth_provider=truth)
        self.assertEqual(result['status'], 'inconclusive_partial_fit'); self.assertEqual(provider_calls, [])
        self.assertTrue((target/'dynamic'/'study.json').is_file()); self.assertTrue((target/'inconclusive.json').is_file())
        self.assertFalse((target/'truth_access_started.json').exists()); self.assertFalse((target/'predictions_sealed.json').exists())
        self.assertEqual(result['fit']['attempts'], 1); self.assertEqual(result['fit']['rollbacks'], 1)
        self.assertEqual(result['fit']['commits'], 0); self.assertGreater(result['fit']['rows'], 0)
        OBS['partial_workflow'] = dict(partial_public_state_retained=True, incomplete_control_inconclusive=True,
            no_truth_open=True, original_assay_adapter_equal=True, delayed_truth_constructor_no_ingestion=True,
            delayed_truth_failure_still_once_only=True, global_insufficient_no_truth=admission_records)


class RecordingResult(unittest.TextTestResult):
    def startTest(self, test):
        self.started = time.monotonic(); super().startTest(test)
    def checkpoint(self, test, kind, err):
        write(ARTIFACTS/(test._testMethodName+'_'+kind+'.json'),
              dict(method=test.id(), kind=kind, traceback=''.join(traceback.format_exception(*err)), observations=OBS))
    def addFailure(self, test, err): super().addFailure(test, err); self.checkpoint(test, 'failure', err)
    def addError(self, test, err): super().addError(test, err); self.checkpoint(test, 'error', err)
    def stopTest(self, test):
        OBS.setdefault('elapsed_methods', {})[test.id()] = time.monotonic()-self.started
        write(ARTIFACTS/'checkpoint.json', dict(testsRun=self.testsRun, failures=len(self.failures), errors=len(self.errors), observations=OBS))
        super().stopTest(test)


def fresh_child(request, directory):
    from virtualst.native_response_optimized_v001.source import HOnlySession, SourceSession, DirectoryAssay
    from virtualst.native_response_optimized_v001.contracts import Ledger
    from virtualst.image_context_study_v001.persistence import load
    from virtualst.he_st_tokens_v001 import loader
    import virtualst.native_response_optimized_v001.source as source_module
    directory = Path(directory); directory.mkdir(exist_ok=False)
    data = json.loads(Path(request).read_text()); calls = {'RNA': 0, 'base': 0, 'factory': 0}
    def forbidden(*args, **kwargs): calls['RNA'] += 1; raise AssertionError('No RNA in H-only deployment')
    def no_base(*args, **kwargs): calls['base'] += 1; raise AssertionError('No original weights after public export')
    def constructed(): calls['factory'] += 1; return factory()
    with patch.object(SourceSession, 'assay_block', forbidden), patch.object(DirectoryAssay, 'read', forbidden), patch.object(source_module, 'aligned_read', forbidden), patch.object(loader, 'load_base', no_base):
        system = load(data['bundle'], root=REPO, device='cpu', limits=limits(), ledger=Ledger(),
                      constructed_factory=constructed, trusted_layout=trusted_layout())
        if flags(system.model) != data['expected_flags'] or modes(system.model) != data['expected_modes']:
            raise AssertionError('Canonical flags/modes changed in own outer load')
        from virtualst.native_response_optimized_v001.adapters import hcase_her2st
        hc = hcase_her2st(data['H_params'], limits=limits(), ledger=Ledger(), deadline=math.inf)
        view = HOnlySession({hc.case_id: hc}, limits=limits(), ledger=Ledger())
        if hasattr(view, 'assay_block') or hasattr(view, 'assays'): raise AssertionError('RNA capability exposed')
        scene = system.prepare(view, (hc.case_id,), directory/'bank', math.inf, k=2)[0]
        mu = system.predict(scene)
        torch.testing.assert_close(system.predict(scene, support_indices=[4, 0], gene_indices=[2, 0]), mu[[4, 0]][:, [2, 0]], rtol=0, atol=0)
        np.save(directory/'newH.npy', mu.numpy(), allow_pickle=False)
    write(directory/'receipt.json', dict(calls=calls, fresh_only_owned_public_bundle=True, new_H_only=True,
                                       subset_from_full_scene_exact=True))


def main():
    global ARTIFACTS
    p = argparse.ArgumentParser(); p.add_argument('--artifact-dir', required=True); p.add_argument('--fresh-child')
    args = p.parse_args()
    if args.fresh_child: return fresh_child(args.fresh_child, args.artifact_dir)
    ARTIFACTS = Path(args.artifact_dir); ARTIFACTS.mkdir(exist_ok=True)
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult).run(unittest.defaultTestLoader.loadTestsFromTestCase(ConstructedTests))
    imported = {n: str(m.__file__) for n,m in sys.modules.items() if n.startswith('virtualst') and getattr(m, '__file__', None)}
    write(ARTIFACTS/'test_result.json', dict(schema='virtualst.image_context_study.constructed.v001',
          testsRun=result.testsRun, successful=result.wasSuccessful(), failures=len(result.failures), errors=len(result.errors),
          elapsed_seconds=time.monotonic()-started, observations=OBS, actual_project_imports=imported,
          scope='Constructed RGB retained Tiny CPU only; no real data/weights/GPU/server/scientific utility.',
          failure_details=[(str(t), tb) for t,tb in result.failures+result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__': main()
