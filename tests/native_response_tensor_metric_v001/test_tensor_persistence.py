"""Constructed tensor-provenance contracts; authored UNEXECUTED source-only.

ROOT supplies one exclusive short output root after all source writers stop.
All images, counts and foundations are invented; no efficacy evidence follows.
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

from _tensor_fixtures import tensor_fixture, new_ledger, factory, DESCENDANT_LEDGER_SNAPSHOTS
from virtualst.native_response_tensor_metric_v001 import persistence as disk
from virtualst.native_response_tensor_metric_v001.learning import fit_native_tensor_metric
from virtualst.native_response_field_v001 import persistence as forward_disk
from virtualst.native_response_optimized_v001.contracts import canonical, stable_id
from virtualst.native_response_optimized_v001.preparation import prepare_H


def read(root):
    return json.loads((root/'metadata.json').read_bytes())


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


def prediction(predictor, pc, bank, limits, deadline):
    full = torch.empty((pc.n_supports, len(predictor.gene_ids)), dtype=torch.float64)
    for r0,r1,g0,g1,mu in predictor.iter_predictions(pc, bank, limits=limits, deadline=deadline):
        full[r0:r1,g0:g1] = mu
    return full


class TensorPersistenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('VIRTUALST_OPT_TEST_OUTPUT'):
            raise RuntimeError('ROOT must supply NEW exclusive VIRTUALST_OPT_TEST_OUTPUT after ALLSTOP')
        torch.set_num_threads(1)
        cls.x = tensor_fixture('tp_'+uuid4().hex[:12], model=False)
        x = cls.x
        try:
            cls.result = fit_native_tensor_metric(x['session'], x['bank'], x['B'], x['C'],
                engine=x['engine'], config=x['config'], field_spec=x['field_spec'],
                field_config=x['field_config'], tensor_config=x['tensor_config'],
                limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'], directory=x['directory']/'fit')
            cls.root = x['directory']/'out'
            cls.saved = disk.save_h_only(cls.result, cls.root, limits=x['limits'],
                ledger=x['ledger'], deadline=x['deadline'])
        except BaseException:
            x['engine'].close()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.x['engine'].close()

    def copied(self):
        root = self.x['directory']/('c_'+uuid4().hex[:12])
        shutil.copytree(self.root, root)
        return root

    def checked(self, root=None):
        return disk.preflight_h_only(self.root if root is None else root,
            limits=self.x['limits'], ledger=new_ledger())

    def loaded(self, root=None):
        checked = self.checked(root)
        return disk.load_h_only(checked, factory=factory, device='cpu', limits=self.x['limits'],
            ledger=new_ledger(), deadline=time.monotonic()+120)

    def test_public_full_fit_has_own_report_seal_and_explicit_compact_projection(self):
        self.assertIs(type(self.result), disk.TensorMetricFitResult)
        report = self.result.report
        self.assertEqual(report['schema'], 'virtualst.tensor_metric.full_fit.v001')
        self.assertEqual(report['mode'], 'native_tensor_metric_field_inverse')
        self.assertEqual([v['stage'] for v in report['stages']],
            ['direct_warm', 'operator_initializer', 'native_tensor_metric_joint'])
        self.assertEqual(len(report['tensor_proofs']), self.x['config'].joint_steps)
        self.assertEqual(report['tensor_proofs'][0]['stage'], 'native_tensor_metric_joint')
        self.assertEqual(report['tensor_proofs'][0]['proof']['schema'], 'virtualst.tensor_metric.proof.v001')
        self.assertTrue(report['field_coordinates']['final_teacher_refresh_complete'])
        with self.assertRaises(AttributeError): self.result._identity = 'forged'
        report['complete'] = False
        self.assertTrue(self.result.report['complete'])
        self.assertEqual(self.result.tensor_config, self.x['tensor_config'])
        with self.assertRaises(TypeError):
            disk.TensorMetricFitResult(None, self.result.predictor, self.result.report, '0'*64)
        checked = self.checked()
        self.assertIs(type(checked), disk.CheckedTensorMetricDeployment)
        self.assertEqual(checked.identity, self.saved['identity'])
        self.assertEqual(checked.metadata['full_report'], self.result.report)
        self.assertEqual(checked.metadata['compatibility']['native_stage'], 'native_tensor_metric_joint')
        self.assertEqual(checked.bundle['receipt']['fit']['stage_commits']['field_native_joint'], 1)
        self.assertNotIn('stages', checked.bundle['receipt'])
        with self.assertRaises(AttributeError): checked._root = self.root.parent
        self.assertEqual(checked.costs['total_artifact_bytes'],
            sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()))
        self.assertFalse(any('tensor_metric' in name for name in checked.bundle['state_specs']))

    def test_same_process_roundtrip_new_H_fullcase_then_output_subset(self):
        predictor, engine, provenance = self.loaded()
        x = self.x; deadline = time.monotonic()+120
        try:
            self.assertEqual(provenance, read(self.root))
            expected_bundle, expected_state = forward_disk.state_bundle(self.result.predictor)
            actual_bundle, actual_state = forward_disk.state_bundle(predictor)
            self.assertEqual(actual_bundle, expected_bundle)
            for name in expected_state:
                torch.testing.assert_close(actual_state[name], expected_state[name], rtol=0, atol=0)
            source = x['session'].H_only()
            self.assertFalse(hasattr(source, 'assays'))
            bank = engine.prepare(source, ('h0',), x['directory']/('h_'+uuid4().hex[:12]), deadline)
            with source.lease(('h0',)), bank.lease(('h0',)):
                pc = prepare_H(source.case('h0'), bank, predictor.prep, config=x['config'],
                    limits=x['limits'], ledger=x['ledger'], deadline=deadline)
                full = prediction(predictor, pc, bank, x['limits'], deadline)
                expected = prediction(self.result.predictor, pc, bank, x['limits'], deadline)
                torch.testing.assert_close(full, expected, rtol=0, atol=0)
                # Complete H inverse precedes selection of requested output rows/genes.
                torch.testing.assert_close(full[[2,0]][:,[2,0]], expected[[2,0]][:,[2,0]], rtol=0, atol=0)
        finally:
            engine.close()

    def test_fresh_process_outer_new_H_subset_without_fit_and_all_child_ledgers_counted(self):
        output = self.x['directory']/('f_'+uuid4().hex[:12]+'.json')
        code = '''import json,sys,time,torch
from pathlib import Path
from _tensor_fixtures import tensor_fixture,new_ledger,LEDGERS,factory
from virtualst.native_response_tensor_metric_v001 import persistence as disk
from virtualst.native_response_optimized_v001.contracts import Limits,canonical
from virtualst.native_response_optimized_v001.preparation import prepare_H
torch.set_num_threads(1)
root,limits_json,output,name=sys.argv[1:]
limits=Limits(**json.loads(limits_json))
engine=None;x=None;result=dict(complete=False)
try:
 checked=disk.preflight_h_only(root,limits=limits,ledger=new_ledger())
 predictor,engine,provenance=disk.load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=new_ledger(),deadline=time.monotonic()+120)
 x=tensor_fixture(name,model=False);source=x['session'].H_only();assert not hasattr(source,'assays')
 deadline=time.monotonic()+120;bank=engine.prepare(source,('h0',),x['directory']/'nh',deadline)
 with source.lease(('h0',)),bank.lease(('h0',)):
  pc=prepare_H(source.case('h0'),bank,predictor.prep,config=x['config'],limits=limits,ledger=x['ledger'],deadline=deadline)
  full=torch.empty((pc.n_supports,len(predictor.gene_ids)),dtype=torch.float64)
  for r0,r1,g0,g1,mu in predictor.iter_predictions(pc,bank,limits=limits,deadline=deadline):full[r0:r1,g0:g1]=mu
 result=dict(complete=True,identity=provenance['identity'],full=full.tolist(),subset=full[[2,0]][:,[2,0]].tolist())
except BaseException as error:
 result['failure']=dict(type=type(error).__name__,reason=str(error)[:2048]);raise
finally:
 if engine is not None:engine.close()
 if x is not None:x['engine'].close()
 result['ledger_snapshots']=[value.snapshot() for value in {id(v):v for v in LEDGERS}.values()]
 result['fit_entries']=sum(v['counts'].get('fit_entries',0) for v in result['ledger_snapshots'])
 result['tensor_fit_entries']=sum(v['counts'].get('tensor_fit_entries',0) for v in result['ledger_snapshots'])
 Path(output).write_bytes(canonical(result))
'''
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).parent),
            str(Path(__file__).parents[1]/'native_response_field_v001'), env.get('PYTHONPATH', '')])
        completed = subprocess.run([sys.executable, '-c', code, str(self.root),
            json.dumps(self.x['limits'].to_dict()), str(output), 'tf_'+uuid4().hex[:12]],
            capture_output=True, text=True, timeout=180, cwd=Path(__file__).resolve().parents[2], env=env)
        if output.exists():
            observed = json.loads(output.read_bytes())
            DESCENDANT_LEDGER_SNAPSHOTS.extend(observed['ledger_snapshots'])
        self.assertEqual(completed.returncode, 0, completed.stderr[-4000:])
        self.assertTrue(observed['complete'])
        self.assertEqual(observed['identity'], self.saved['identity'])
        self.assertEqual(observed['fit_entries'], 0)
        self.assertEqual(observed['tensor_fit_entries'], 0)
        predictor, engine, _ = self.loaded()
        try:
            x=self.x;deadline=time.monotonic()+120;source=x['session'].H_only()
            bank=engine.prepare(source,('h0',),x['directory']/('e_'+uuid4().hex[:12]),deadline)
            with source.lease(('h0',)),bank.lease(('h0',)):
                pc=prepare_H(source.case('h0'),bank,predictor.prep,config=x['config'],
                    limits=x['limits'],ledger=x['ledger'],deadline=deadline)
                expected=prediction(predictor,pc,bank,x['limits'],deadline)
            torch.testing.assert_close(torch.tensor(observed['full'],dtype=torch.float64),expected,rtol=0,atol=0)
            self.assertEqual(observed['subset'],expected[[2,0]][:,[2,0]].tolist())
        finally:
            engine.close()

    def test_new_entry_requires_outer_and_old_inner_limitation_is_explicit(self):
        inner = forward_disk._preflight(self.root/'forward', limits=self.x['limits'],
            source_pins=None, ledger=new_ledger(), deadline=math.inf)
        self.assertIs(type(inner), forward_disk.CheckedFieldDeployment)
        with self.assertRaises(ValueError): self.checked(self.root/'forward')
        calls=[]
        with self.assertRaises(TypeError):
            disk.load_h_only(inner,factory=lambda:calls.append(1),device='cpu',
                limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
        self.assertEqual(calls,[])
        with self.assertRaises(TypeError):
            disk.save_h_only(self.result.predictor,self.x['directory']/('b_'+uuid4().hex[:12]),
                limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)

    def test_invalid_actual_report_rejected_before_predictor_freezing(self):
        labels=('old_schema','old_metric_schema','old_stage','proof_count','proof_index',
            'proof_extra','calibration','initialization','energy','source','extra')
        for label in labels:
            with self.subTest(label=label):
                report=deepcopy(self.result.report)
                if label=='old_schema':report['schema']='virtualst.local_field.fit.v001'
                elif label=='old_metric_schema':report['schema']='virtualst.metric.full_fit.v001'
                elif label=='old_stage':report['stages'][-1]['stage']='native_metric_joint'
                elif label=='proof_count':report['tensor_proofs']=[]
                elif label=='proof_index':report['tensor_proofs'][0]['index']=True
                elif label=='proof_extra':report['tensor_proofs'][0]['proof']['forged']=True
                elif label=='calibration':report['calibration']['all_predictions_before_targets']=False
                elif label=='initialization':report['field_coordinates']['atlas_steps_committed']=0
                elif label=='energy':report['energy']['U']=report['energy']['S']
                elif label=='source':report['tensor_source_pins']=report['tensor_source_pins'][:-1]
                else:report['optimizer_state']={}
                model=self.result.predictor.model;parameter=model.reader_hidden.weight
                parameter.requires_grad_(True)
                try:
                    with self.assertRaises((ValueError,TypeError)):
                        disk.seal_fit_result(model,self.result.predictor.prep,self.result.predictor.alpha,
                            self.result.predictor.nu,report,tensor_config=self.x['tensor_config'],ledger=new_ledger())
                    self.assertTrue(parameter.requires_grad)
                finally:
                    parameter.requires_grad_(False)
        self.result.predictor.validate()

    def test_rehashed_outer_schema_report_proof_config_source_binding_rejected(self):
        for label in ('schema','mode','source','stage','proof','config','forward','projection','extra'):
            with self.subTest(label=label):
                root=self.copied();value=read(root)
                if label=='schema':value['schema']='virtualst.native_response_metric.h_only.v001.directory'
                elif label=='mode':value['mode']='native_metric_field_inverse'
                elif label=='source':value['source_pins']=value['source_pins'][:-1]
                elif label=='stage':value['full_report']['stages'][-1]['stage']='field_native_joint'
                elif label=='proof':
                    value['full_report']['tensor_proofs'][0]['proof']['complete']=False
                    value['tensor_proofs']=deepcopy(value['full_report']['tensor_proofs'])
                elif label=='config':
                    value['tensor_config']['tau']=2.
                    value['full_report']['tensor_config']=deepcopy(value['tensor_config'])
                elif label=='forward':value['forward']['bundle_identity']='0'*64
                elif label=='projection':value['compatibility']['native_stage']='native_metric_joint'
                else:value['optimizer']={}
                commit(root,value)
                with self.assertRaises((ValueError,TypeError)):self.checked(root)

    def test_self_consistent_proof_patient_support_and_prepared_ancestry_before_factory(self):
        for label in ('patient','support','prepared'):
            with self.subTest(label=label):
                root=self.copied();checked=self.checked(root);value=read(root)
                proof=value['full_report']['tensor_proofs'][0]['proof'];old=proof['old_state']
                if label=='patient':
                    old['patient_N']={'x_'+key:n for key,n in old['patient_N'].items()}
                    for row in old['prepared']:row['patient_id']='x_'+row['patient_id']
                elif label=='support':
                    first,second=old['prepared'][:2]
                    self.assertEqual(first['patient_id'],second['patient_id'])
                    self.assertNotEqual(first['supports'],second['supports'])
                    first['supports'],second['supports']=second['supports'],first['supports']
                    first['inventory']['shape'][0]=first['supports']
                    second['inventory']['shape'][0]=second['supports']
                else:old['prepared'][0]['identity']='0'*64
                disk.validate_tensor_proof(proof,tensor_config=self.x['tensor_config'],
                    config=self.x['config'],field_spec=self.x['field_spec'],ledger=new_ledger())
                value['tensor_proofs']=deepcopy(value['full_report']['tensor_proofs']);commit(root,value)
                calls=[]
                with self.assertRaises(ValueError):
                    disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',
                        limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
                self.assertEqual(calls,[])

    def test_outer_inner_numeric_leases_closed_inventory_and_exact_limits_before_factory(self):
        calls=[]
        for label in ('outer','numeric','extra','partial','inner_extra'):
            root=self.copied();checked=self.checked(root)
            if label=='outer':
                value=read(root);value['full_report']['final_B_verified']=False;commit(root,value)
            elif label=='numeric':
                member=next((root/'forward').glob('*.npy'))
                with member.open('r+b') as stream:
                    stream.seek(-1,2);value=stream.read(1);stream.seek(-1,2);stream.write(bytes([value[0]^1]))
            elif label=='extra':(root/'FAILED.json').write_bytes(b'{}')
            elif label=='partial':(root/'metadata.partial').write_bytes(b'{}')
            else:(root/'forward'/'unexpected.npy').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',
                    limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
        checked=self.checked()
        for limits,device in ((replace(self.x['limits'],gene_block=3),'cpu'),(self.x['limits'],'cuda:0')):
            with self.assertRaises(ValueError):
                disk.load_h_only(checked,factory=lambda:calls.append(1),device=device,
                    limits=limits,ledger=new_ledger(),deadline=math.inf)
        with self.assertRaises(TimeoutError):
            disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',
                limits=self.x['limits'],ledger=new_ledger(),deadline=0.)
        self.assertEqual(calls,[])

    def test_both_metadata_layers_plus_numeric_quota_not_only_inner(self):
        root=self.copied();inner=read(root/'forward')
        inner_bytes=sum(p.stat().st_size for p in (root/'forward').iterdir())
        cap=max(inner_bytes,(root/'metadata.json').stat().st_size)+1024
        limits=replace(self.x['limits'],max_artifact_bytes=cap)
        inner['bundle']['execution']['limits']=limits.to_dict()
        inner['bundle']['identity']=stable_id({k:v for k,v in inner['bundle'].items() if k!='identity'})
        commit(root/'forward',inner);bind_inner(root)
        forward_disk._preflight(root/'forward',limits=limits,source_pins=None,ledger=new_ledger(),deadline=math.inf)
        self.assertGreater(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),cap)
        with self.assertRaisesRegex(ValueError,'Aggregate tensor'):
            disk.preflight_h_only(root,limits=limits,ledger=new_ledger())

    def test_factory_outer_mutation_is_detected_before_parameter_restore_and_engine_closed(self):
        root=self.copied();checked=self.checked(root);calls=[];ledger=new_ledger()
        def changing_factory():
            calls.append(1);(root/'FAILED.json').write_bytes(b'{}');return factory()
        with self.assertRaises(ValueError):
            disk.load_h_only(checked,factory=changing_factory,device='cpu',
                limits=self.x['limits'],ledger=ledger,deadline=math.inf)
        self.assertEqual(calls,[1])
        self.assertEqual(ledger.counts.get('image_foundation_releases'),1)

    def test_factory_inner_mutation_is_detected_before_parameter_restore(self):
        root=self.copied();checked=self.checked(root);calls=[];ledger=new_ledger()
        def changing_factory():
            calls.append(1);(root/'forward'/'FAILED.json').write_bytes(b'{}');return factory()
        with self.assertRaises(ValueError):
            disk.load_h_only(checked,factory=changing_factory,device='cpu',
                limits=self.x['limits'],ledger=ledger,deadline=math.inf)
        self.assertEqual(calls,[1])
        self.assertEqual(ledger.counts.get('image_foundation_releases'),1)

    def test_no_follow_numeric_symbolic_member_host_skip_is_explicit(self):
        root=self.copied();member=next((root/'forward').glob('*.npy'))
        target=self.x['directory']/('s_'+uuid4().hex[:12]+'.npy')
        target.write_bytes(member.read_bytes());member.unlink()
        try:member.symlink_to(target)
        except OSError as error:self.skipTest('Host disallows invented file symlink: '+type(error).__name__)
        with self.assertRaises(ValueError):self.checked(root)

    def test_actual_windows_junction_rejected_without_factory(self):
        if os.name!='nt':self.skipTest('Windows junction contract')
        link=self.x['directory']/('j_'+uuid4().hex[:12])
        made=subprocess.run(['cmd.exe','/c','mklink','/J',str(link),str(self.root)],
            capture_output=True,text=True,timeout=15)
        if made.returncode!=0:self.skipTest('Host disallows invented junction; exit '+str(made.returncode))
        self.assertTrue(link.is_junction())
        with self.assertRaisesRegex(ValueError,'symbolic links/junctions'):self.checked(link)

    def test_nonregular_numeric_directory_and_outer_metadata_rejected(self):
        for label in ('numeric','metadata'):
            root=self.copied()
            member=next((root/'forward').glob('*.npy')) if label=='numeric' else root/'metadata.json'
            member.unlink();member.mkdir()
            with self.assertRaises(ValueError):self.checked(root)

    def test_exact_source_closure_duplicate_metadata_and_failed_exclusive_save(self):
        ledger=new_ledger();pins=disk.current_source_pins(ledger=ledger)
        self.assertEqual(len(pins),34)
        self.assertEqual(len([p for p in pins if '/native_response_tensor_metric_v001/' in p['path']]),5)
        self.assertEqual(len([p for p in pins if '/native_response_metric_v001/' in p['path']]),5)
        self.assertEqual(len([p for p in pins if '/native_response_field_v001/' in p['path']]),9)
        self.assertTrue(any(p['path']=='src/virtualst/__init__.py' for p in pins))
        self.assertGreater(ledger.snapshot()['counts'].get('tensor_source_hash_bytes',0),0)
        with self.assertRaises(ValueError):
            disk.preflight_h_only(self.root,limits=self.x['limits'],source_pins=pins[:-1],ledger=new_ledger())
        root=self.copied();path=root/'metadata.json';raw=path.read_bytes()
        path.write_bytes(b'{"schema":"duplicate",'+raw[1:])
        with self.assertRaises(ValueError):self.checked(root)
        root=self.x['directory']/('z_'+uuid4().hex[:12])
        with self.assertRaises(TimeoutError):
            disk.save_h_only(self.result,root,limits=self.x['limits'],ledger=new_ledger(),deadline=0.)
        self.assertTrue((root/'FAILED.json').is_file())
        self.assertFalse((root/'metadata.json').exists())
        with self.assertRaises(ValueError):self.checked(root)
        with self.assertRaises(FileExistsError):
            disk.save_h_only(self.result,root,limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)


if __name__=='__main__':
    unittest.main()
