"""Invented public-fit/own-provenance contracts; authored, UNEXECUTED.

ROOT alone executes after ALLSTOP under a short exclusive output root. One
public fit is shared; the fresh child reloads and predicts without another fit.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest
from uuid import uuid4

import torch

from _energy_fixtures import energy_fixture, new_ledger, factory, DESCENDANT_LEDGER_SNAPSHOTS
from virtualst.native_response_energy_replay_v001 import persistence as disk
from virtualst.native_response_energy_replay_v001.learning import fit_native_energy_replay
from virtualst.native_response_field_v001 import persistence as forward_disk
from virtualst.native_response_optimized_v001.contracts import canonical, stable_id
from virtualst.native_response_optimized_v001.preparation import prepare_H


def leaf(prefix): return prefix+'_'+uuid4().hex[:8]


def read(root): return json.loads((root/'metadata.json').read_bytes())


def commit(root, value):
    value['identity'] = stable_id({k:v for k,v in value.items() if k != 'identity'})
    (root/'metadata.json').write_bytes(canonical(value))


def bind_inner(root):
    outer, inner = read(root), read(root/'forward')
    raw = (root/'forward'/'metadata.json').read_bytes()
    outer['forward'] = dict(directory='forward', identity=inner['identity'],
        bundle_identity=inner['bundle']['identity'], metadata_sha256=sha256(raw).hexdigest(),
        metadata_bytes=len(raw), numeric_file_bytes=sum(v['file_bytes'] for v in inner['arrays'].values()))
    commit(root, outer)


def paired(value):
    report = value['full_report']
    value['tensor_proofs'] = deepcopy(report['tensor_proofs'])
    value['energy_proofs'] = deepcopy(report['energy_proofs'])


def prediction(predictor, pc, bank, limits, deadline):
    full = torch.empty((pc.n_supports, len(predictor.gene_ids)), dtype=torch.float64)
    for r0,r1,g0,g1,mu in predictor.iter_predictions(pc, bank, limits=limits, deadline=deadline):
        full[r0:r1,g0:g1] = mu
    return full


class EnergyPersistenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('VIRTUALST_OPT_TEST_OUTPUT'):
            raise RuntimeError('ROOT supplies short exclusive output after ALLSTOP')
        torch.set_num_threads(1)
        cls.x = energy_fixture(leaf('ep'), model=False)
        x = cls.x
        try:
            cls.result = fit_native_energy_replay(x['session'], x['bank'], x['B'], x['C'],
                engine=x['engine'], config=x['config'], field_spec=x['field_spec'],
                field_config=x['field_config'], tensor_config=x['tensor_config'],
                energy_config=x['energy_config'], limits=x['limits'], ledger=x['ledger'],
                deadline=x['deadline'], directory=x['directory']/'fit')
            cls.root = x['directory']/'out'
            cls.saved = disk.save_h_only(cls.result, cls.root, limits=x['limits'],
                ledger=x['ledger'], deadline=x['deadline'])
        except BaseException:
            x['engine'].close()
            raise

    @classmethod
    def tearDownClass(cls): cls.x['engine'].close()

    def copied(self):
        root = self.x['directory']/leaf('c')
        shutil.copytree(self.root, root)
        return root

    def checked(self, root=None):
        return disk.preflight_h_only(self.root if root is None else root,
            limits=self.x['limits'], ledger=new_ledger())

    def loaded(self, root=None):
        return disk.load_h_only(self.checked(root), factory=factory, device='cpu',
            limits=self.x['limits'], ledger=new_ledger(), deadline=time.monotonic()+120)

    def test_public_full_fit_immutable_own_report_paired_proofs_and_compact_projection(self):
        self.assertIs(type(self.result), disk.EnergyReplayFitResult)
        report = self.result.report
        self.assertEqual(report['schema'], 'virtualst.energy_replay.full_fit.v001')
        self.assertEqual(report['mode'], 'native_energy_replay_tensor_field_inverse')
        self.assertEqual([row['stage'] for row in report['stages']],
            ['direct_warm', 'operator_initializer', 'native_energy_replay_joint'])
        self.assertEqual(len(report['energy_proofs']), self.x['config'].joint_steps)
        self.assertEqual(len(report['tensor_proofs']), self.x['config'].joint_steps)
        energy = report['energy_proofs'][0]['proof']
        tensor = report['tensor_proofs'][0]['proof']
        self.assertEqual(energy['schema'], 'virtualst.energy_replay.proof.v001')
        self.assertEqual(tensor['schema'], 'virtualst.tensor_metric.proof.v001')
        self.assertEqual(energy['gradient_records']['U'], tensor['old_state']['native_covector'])
        self.assertEqual(energy['old_state']['source_pins'], report['replay_source_pins'])
        self.assertTrue(report['field_coordinates']['final_teacher_refresh_complete'])
        self.assertEqual(self.result.tensor_config, self.x['tensor_config'])
        self.assertEqual(self.result.energy_config, self.x['energy_config'])
        with self.assertRaises(AttributeError): self.result._identity = 'forged'
        report['complete'] = False
        self.assertTrue(self.result.report['complete'])
        with self.assertRaises(TypeError): disk.EnergyReplayFitResult(None, None, {}, '0'*64)
        checked = self.checked()
        self.assertIs(type(checked), disk.CheckedEnergyReplayDeployment)
        self.assertEqual(checked.identity, self.saved['identity'])
        self.assertEqual(checked.metadata['full_report'], self.result.report)
        self.assertEqual(checked.metadata['compatibility']['native_stage'], 'native_energy_replay_joint')
        self.assertEqual(checked.bundle['receipt']['fit']['stage_commits']['field_native_joint'], 1)
        self.assertNotIn('energy_proofs', checked.bundle['receipt'])
        self.assertFalse(any('energy_replay' in name for name in checked.bundle['state_specs']))
        self.assertEqual(checked.costs['total_artifact_bytes'],
            sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()))
        with self.assertRaises(AttributeError): checked._root = self.root.parent

    def test_same_process_exact_state_and_new_H_fullcase_before_output_subset(self):
        predictor, engine, provenance = self.loaded()
        try:
            self.assertEqual(provenance, read(self.root))
            expected_bundle, expected = forward_disk.state_bundle(self.result.predictor)
            bundle, actual = forward_disk.state_bundle(predictor)
            self.assertEqual(bundle, expected_bundle)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
            x = self.x
            deadline = time.monotonic()+120
            source = x['session'].H_only()
            self.assertFalse(hasattr(source, 'assays'))
            bank = engine.prepare(source, ('h0',), x['directory']/leaf('h'), deadline)
            with source.lease(('h0',)), bank.lease(('h0',)):
                pc = prepare_H(source.case('h0'), bank, predictor.prep, config=x['config'],
                    limits=x['limits'], ledger=x['ledger'], deadline=deadline)
                actual = prediction(predictor, pc, bank, x['limits'], deadline)
                expected = prediction(self.result.predictor, pc, bank, x['limits'], deadline)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual[[2,0]][:,[2,0]], expected[[2,0]][:,[2,0]], rtol=0, atol=0)
        finally:
            engine.close()

    def test_fresh_process_new_H_subset_without_fit_and_finally_unique_ledgers(self):
        output = self.x['directory']/(leaf('f')+'.json')
        code = '''import json,sys,time,torch
from pathlib import Path
from _energy_fixtures import energy_fixture,new_ledger,LEDGERS,factory
from virtualst.native_response_energy_replay_v001 import persistence as disk
from virtualst.native_response_optimized_v001.contracts import Limits,canonical
from virtualst.native_response_optimized_v001.preparation import prepare_H
torch.set_num_threads(1)
root,limits_json,output,name=sys.argv[1:]
limits=Limits(**json.loads(limits_json));engine=None;x=None;result=dict(complete=False)
try:
 checked=disk.preflight_h_only(root,limits=limits,ledger=new_ledger())
 predictor,engine,provenance=disk.load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=new_ledger(),deadline=time.monotonic()+120)
 x=energy_fixture(name,model=False);source=x['session'].H_only();assert not hasattr(source,'assays')
 deadline=time.monotonic()+120;bank=engine.prepare(source,('h0',),x['directory']/'nh',deadline)
 with source.lease(('h0',)),bank.lease(('h0',)):
  pc=prepare_H(source.case('h0'),bank,predictor.prep,config=x['config'],limits=limits,ledger=x['ledger'],deadline=deadline)
  full=torch.empty((pc.n_supports,len(predictor.gene_ids)),dtype=torch.float64)
  for r0,r1,g0,g1,mu in predictor.iter_predictions(pc,bank,limits=limits,deadline=deadline):full[r0:r1,g0:g1]=mu
 result=dict(complete=True,identity=provenance['identity'],full=full.tolist(),subset=full[[2,0]][:,[2,0]].tolist())
except BaseException as error:
 result['failure']=dict(type=type(error).__name__,reason=str(error)[:2048]);raise
finally:
 try:
  if engine is not None:engine.close()
 finally:
  try:
   if x is not None:x['engine'].close()
  finally:
   result['ledger_snapshots']=[v.snapshot() for v in {id(v):v for v in LEDGERS}.values()]
   result['fit_entries']=sum(v['counts'].get('fit_entries',0) for v in result['ledger_snapshots'])
   result['energy_replay_fit_entries']=sum(v['counts'].get('energy_replay_fit_entries',0) for v in result['ledger_snapshots'])
   Path(output).write_bytes(canonical(result))
'''
        env = dict(os.environ)
        test_root = Path(__file__).resolve().parents[1]
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).parent),
            str(test_root/'native_response_tensor_metric_v001'),
            str(test_root/'native_response_field_v001'), env.get('PYTHONPATH', '')])
        observed = None
        try:
            completed = subprocess.run([sys.executable, '-c', code, str(self.root),
                json.dumps(self.x['limits'].to_dict()), str(output), leaf('ef')],
                capture_output=True, text=True, timeout=180,
                cwd=Path(__file__).resolve().parents[2], env=env)
        finally:
            # Preserve returned child work even when subprocess or assertions fail.
            if output.exists():
                observed = json.loads(output.read_bytes())
                DESCENDANT_LEDGER_SNAPSHOTS.extend(observed['ledger_snapshots'])
        self.assertEqual(completed.returncode, 0, completed.stderr[-4000:])
        self.assertIsNotNone(observed)
        self.assertTrue(observed['complete'])
        self.assertEqual(observed['identity'], self.saved['identity'])
        self.assertEqual(observed['fit_entries'], 0)
        self.assertEqual(observed['energy_replay_fit_entries'], 0)
        predictor, engine, _ = self.loaded()
        try:
            x = self.x; deadline = time.monotonic()+120; source = x['session'].H_only()
            bank = engine.prepare(source, ('h0',), x['directory']/leaf('e'), deadline)
            with source.lease(('h0',)), bank.lease(('h0',)):
                pc = prepare_H(source.case('h0'), bank, predictor.prep, config=x['config'],
                    limits=x['limits'], ledger=x['ledger'], deadline=deadline)
                expected = prediction(predictor, pc, bank, x['limits'], deadline)
            torch.testing.assert_close(torch.tensor(observed['full'], dtype=torch.float64), expected, rtol=0, atol=0)
            self.assertEqual(observed['subset'], expected[[2,0]][:,[2,0]].tolist())
        finally:
            engine.close()

    def test_new_entry_requires_outer_and_discloses_bare_inner_old_API_limitation(self):
        inner = forward_disk._preflight(self.root/'forward', limits=self.x['limits'],
            source_pins=None, ledger=new_ledger(), deadline=math.inf)
        self.assertIs(type(inner), forward_disk.CheckedFieldDeployment)
        self.assertEqual(read(self.root)['compatibility']['bare_inner_old_api'],
            'LOADABLE_WITHOUT_ENERGY_REPLAY_TRAINING_AUTHENTICATION')
        with self.assertRaises(ValueError): self.checked(self.root/'forward')
        calls = []
        with self.assertRaises(TypeError):
            disk.load_h_only(inner, factory=lambda:calls.append(1), device='cpu',
                limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)
        with self.assertRaises(TypeError):
            disk.save_h_only(self.result.predictor, self.x['directory']/leaf('b'),
                limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)
        self.assertEqual(calls, [])

    def test_invalid_actual_report_rejected_before_predictor_freezing(self):
        for label in ('old_schema','old_tensor_schema','old_stage','tensor_count','energy_count',
                'energy_index','energy_extra','calibration','initialization','energy','source','extra'):
            with self.subTest(label=label):
                report = self.result.report
                if label == 'old_schema': report['schema'] = 'virtualst.metric.full_fit.v001'
                elif label == 'old_tensor_schema': report['schema'] = 'virtualst.tensor_metric.full_fit.v001'
                elif label == 'old_stage': report['stages'][-1]['stage'] = 'native_tensor_metric_joint'
                elif label == 'tensor_count': report['tensor_proofs'] = []
                elif label == 'energy_count': report['energy_proofs'] = []
                elif label == 'energy_index': report['energy_proofs'][0]['index'] = True
                elif label == 'energy_extra': report['energy_proofs'][0]['proof']['forged'] = True
                elif label == 'calibration': report['calibration']['all_predictions_before_targets'] = False
                elif label == 'initialization': report['field_coordinates']['atlas_steps_committed'] = 0
                elif label == 'energy': report['energy']['U'] = report['energy']['S']
                elif label == 'source': report['replay_source_pins'] = report['replay_source_pins'][:-1]
                else: report['optimizer_state'] = {}
                model = self.result.predictor.model
                parameter = model.reader_hidden.weight
                parameter.requires_grad_(True)
                try:
                    with self.assertRaises((ValueError,TypeError)):
                        disk.seal_fit_result(model, self.result.predictor.prep, self.result.predictor.alpha,
                            self.result.predictor.nu, report, tensor_config=self.x['tensor_config'],
                            energy_config=self.x['energy_config'], ledger=new_ledger())
                    self.assertTrue(parameter.requires_grad)
                finally:
                    parameter.requires_grad_(False)
        self.result.predictor.validate()

    def test_rehashed_own_schema_config_proof_source_and_projection_before_factory(self):
        for label in ('schema','mode','source','stage','energy','tensor','config','forward','projection','extra'):
            with self.subTest(label=label):
                root = self.copied(); checked = self.checked(root); value = read(root)
                if label == 'schema': value['schema'] = 'virtualst.native_response_tensor_metric.h_only.v001.directory'
                elif label == 'mode': value['mode'] = 'native_tensor_metric_field_inverse'
                elif label == 'source': value['source_pins'] = value['source_pins'][:-1]
                elif label == 'stage': value['full_report']['stages'][-1]['stage'] = 'field_native_joint'
                elif label == 'energy': value['full_report']['energy_proofs'][0]['proof']['complete'] = False
                elif label == 'tensor': value['full_report']['tensor_proofs'][0]['proof']['complete'] = False
                elif label == 'config':
                    value['energy_config']['max_cases'] = True
                    value['full_report']['energy_config'] = deepcopy(value['energy_config'])
                elif label == 'forward': value['forward']['bundle_identity'] = '0'*64
                elif label == 'projection': value['compatibility']['native_stage'] = 'native_tensor_metric_joint'
                else: value['optimizer'] = {}
                paired(value); commit(root, value); calls = []
                with self.assertRaises((ValueError,TypeError)):
                    disk.load_h_only(checked, factory=lambda:calls.append(1), device='cpu',
                        limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)
                self.assertEqual(calls, [])

    def test_paired_proof_native_covector_old_state_and_source_binding(self):
        for label in ('covector','U','S','context_weight','context_bias','source','units','initial_frame','scale'):
            with self.subTest(label=label):
                root = self.copied(); value = read(root)
                energy = value['full_report']['energy_proofs'][0]['proof']
                if label == 'covector': energy['gradient_records']['U']['sha256'] = '0'*64
                elif label in ('U','S','context_weight','context_bias'):
                    energy['old_state']['parameters'][label]['sha256'] = '0'*64
                elif label == 'source': energy['old_state']['source_pins'] = energy['old_state']['source_pins'][:-1]
                elif label == 'units': energy['old_state']['buffers']['s_Z']['sha256'] = '0'*64
                elif label == 'initial_frame': energy['old_state']['parameters']['W']['sha256'] = '0'*64
                else: value['full_report']['tensor_proofs'][0]['proof']['geometry']['old_nu'] *= 2.
                paired(value); commit(root, value)
                with self.assertRaises(ValueError): self.checked(root)

    def test_self_consistent_paired_prepared_ancestry_rejected_before_factory(self):
        for kind in ('identity','patient','support'):
            with self.subTest(kind=kind):
                root = self.copied(); checked = self.checked(root); value = read(root)
                tensor = value['full_report']['tensor_proofs'][0]['proof']
                energy = value['full_report']['energy_proofs'][0]['proof']
                for proof in (tensor, energy):
                    old = proof['old_state']
                    if kind == 'identity': old['prepared'][0]['identity'] = '0'*64
                    elif kind == 'patient':
                        old['patient_N'] = {'x_'+key:n for key,n in old['patient_N'].items()}
                        for row in old['prepared']: row['patient_id'] = 'x_'+row['patient_id']
                    else:
                        first, second = old['prepared'][:2]
                        self.assertEqual(first['patient_id'], second['patient_id'])
                        first['supports'], second['supports'] = second['supports'], first['supports']
                        first['inventory']['shape'][0] = first['supports']
                        second['inventory']['shape'][0] = second['supports']
                for row, original in zip(energy['cases'], energy['old_state']['prepared']):
                    row['patient_id'] = original['patient_id']
                    row['supports'] = original['supports']
                paired(value); commit(root, value); calls = []
                with self.assertRaises(ValueError):
                    disk.load_h_only(checked, factory=lambda:calls.append(1), device='cpu',
                        limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)
                self.assertEqual(calls, [])

    def test_outer_numeric_inventory_limits_device_and_deadline_before_factory(self):
        calls = []
        for label in ('outer','numeric','extra','partial','inner_extra'):
            root = self.copied(); checked = self.checked(root)
            if label == 'outer':
                value = read(root); value['full_report']['final_B_verified'] = False; commit(root, value)
            elif label == 'numeric':
                member = next((root/'forward').glob('*.npy'))
                with member.open('r+b') as stream:
                    stream.seek(-1,2); byte = stream.read(1); stream.seek(-1,2); stream.write(bytes([byte[0]^1]))
            elif label == 'extra': (root/'FAILED.json').write_bytes(b'{}')
            elif label == 'partial': (root/'metadata.partial').write_bytes(b'{}')
            else: (root/'forward'/'unexpected.npy').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                disk.load_h_only(checked, factory=lambda:calls.append(1), device='cpu',
                    limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)
        checked = self.checked()
        for limits, device in ((replace(self.x['limits'], gene_block=3),'cpu'),(self.x['limits'],'cuda:0')):
            with self.assertRaises(ValueError):
                disk.load_h_only(checked, factory=lambda:calls.append(1), device=device,
                    limits=limits, ledger=new_ledger(), deadline=math.inf)
        with self.assertRaises(TimeoutError):
            disk.load_h_only(checked, factory=lambda:calls.append(1), device='cpu',
                limits=self.x['limits'], ledger=new_ledger(), deadline=0.)
        self.assertEqual(calls, [])

    def test_aggregate_both_metadata_and_numeric_quota(self):
        root = self.copied(); inner = read(root/'forward')
        inner_bytes = sum(p.stat().st_size for p in (root/'forward').iterdir())
        cap = max(inner_bytes, (root/'metadata.json').stat().st_size)+1024
        limits = replace(self.x['limits'], max_artifact_bytes=cap)
        inner['bundle']['execution']['limits'] = limits.to_dict()
        inner['bundle']['identity'] = stable_id({k:v for k,v in inner['bundle'].items() if k!='identity'})
        commit(root/'forward', inner); bind_inner(root)
        forward_disk._preflight(root/'forward', limits=limits, source_pins=None,
            ledger=new_ledger(), deadline=math.inf)
        self.assertGreater(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()), cap)
        with self.assertRaisesRegex(ValueError, 'Aggregate tensor'):
            disk.preflight_h_only(root, limits=limits, ledger=new_ledger())

    def test_factory_outer_or_inner_mutation_detected_before_restore_and_engine_closed(self):
        for layer in ('outer','inner'):
            with self.subTest(layer=layer):
                root = self.copied(); checked = self.checked(root); calls = []; ledger = new_ledger()
                def changing_factory():
                    calls.append(1)
                    target = root if layer == 'outer' else root/'forward'
                    (target/'FAILED.json').write_bytes(b'{}')
                    return factory()
                with self.assertRaises(ValueError):
                    disk.load_h_only(checked, factory=changing_factory, device='cpu',
                        limits=self.x['limits'], ledger=ledger, deadline=math.inf)
                self.assertEqual(calls, [1])
                self.assertEqual(ledger.counts.get('image_foundation_releases'), 1)

    def test_no_follow_numeric_file_symlink_host_skip_explicit(self):
        root = self.copied(); member = next((root/'forward').glob('*.npy'))
        target = self.x['directory']/(leaf('s')+'.npy')
        target.write_bytes(member.read_bytes()); member.unlink()
        try: member.symlink_to(target)
        except OSError as error: self.skipTest('Host disallows invented file symlink: '+type(error).__name__)
        with self.assertRaises(ValueError): self.checked(root)

    def test_actual_Windows_junction_rejected_without_factory(self):
        if os.name != 'nt': self.skipTest('Windows junction contract')
        link = self.x['directory']/leaf('j')
        made = subprocess.run(['cmd.exe','/c','mklink','/J',str(link),str(self.root)],
            capture_output=True, text=True, timeout=15)
        if made.returncode != 0: self.skipTest('Host disallows invented junction; exit '+str(made.returncode))
        self.assertTrue(link.is_junction())
        with self.assertRaisesRegex(ValueError, 'symbolic links/junctions'): self.checked(link)

    def test_nonregular_numeric_and_metadata_rejected(self):
        for kind in ('numeric','metadata'):
            root = self.copied()
            member = next((root/'forward').glob('*.npy')) if kind == 'numeric' else root/'metadata.json'
            member.unlink(); member.mkdir()
            with self.assertRaises(ValueError): self.checked(root)

    def test_authentic_source_closure_duplicate_metadata_and_exclusive_failed_save(self):
        ledger = new_ledger(); pins = disk.current_source_pins(ledger=ledger)
        self.assertEqual(len(pins), 39)
        self.assertEqual(sum('/native_response_energy_replay_v001/' in p['path'] for p in pins), 5)
        self.assertEqual(sum('/native_response_tensor_metric_v001/' in p['path'] for p in pins), 5)
        self.assertEqual(sum('/native_response_field_v001/' in p['path'] for p in pins), 9)
        self.assertGreater(ledger.counts.get('energy_replay_source_hash_bytes',0), 0)
        with self.assertRaises(ValueError):
            disk.preflight_h_only(self.root, limits=self.x['limits'], source_pins=pins[:-1], ledger=new_ledger())
        root = self.copied(); path = root/'metadata.json'; raw = path.read_bytes()
        path.write_bytes(b'{"schema":"duplicate",'+raw[1:])
        with self.assertRaises(ValueError): self.checked(root)
        root = self.x['directory']/leaf('z')
        with self.assertRaises(TimeoutError):
            disk.save_h_only(self.result, root, limits=self.x['limits'], ledger=new_ledger(), deadline=0.)
        self.assertTrue((root/'FAILED.json').is_file())
        self.assertFalse((root/'metadata.json').exists())
        with self.assertRaises(ValueError): self.checked(root)
        with self.assertRaises(FileExistsError):
            disk.save_h_only(self.result, root, limits=self.x['limits'], ledger=new_ledger(), deadline=math.inf)


if __name__ == '__main__': unittest.main()
