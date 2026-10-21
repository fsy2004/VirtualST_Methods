"""NEW two-level provenance contracts, authored source-only and UNEXECUTED.

ROOT alone may run these after all writers stop, with an exclusive
VIRTUALST_OPT_TEST_OUTPUT. Every image/count/backbone below is invented.
No monkeypatch, actual scientific data or scientific efficacy claim.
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

from _metric_fixtures import metric_fixture, new_ledger, DESCENDANT_LEDGER_SNAPSHOTS
from _field_fixtures import factory
from virtualst.native_response_metric_v001 import persistence as disk
from virtualst.native_response_metric_v001.learning import fit_native_metric
from virtualst.native_response_field_v001 import persistence as forward_disk
from virtualst.native_response_optimized_v001.contracts import canonical, stable_id
from virtualst.native_response_optimized_v001.preparation import prepare_H


def read(root):
    return json.loads((root/'metadata.json').read_bytes())


def commit(root, value):
    value['identity'] = stable_id({k:v for k,v in value.items() if k != 'identity'})
    (root/'metadata.json').write_bytes(canonical(value))


def bind_inner(root):
    outer = read(root); inner = read(root/'forward')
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


class MetricPersistenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('VIRTUALST_OPT_TEST_OUTPUT'):
            raise RuntimeError('ROOT must provide NEW exclusive VIRTUALST_OPT_TEST_OUTPUT after ALLSTOP')
        torch.set_num_threads(1)
        cls.x = metric_fixture('mp_'+uuid4().hex[:12], model=False)
        x = cls.x
        try:
            cls.result = fit_native_metric(x['session'], x['bank'], x['B'], x['C'],
                engine=x['engine'], config=x['config'], field_spec=x['field_spec'],
                field_config=x['field_config'], metric_config=x['metric_config'],
                limits=x['limits'], ledger=x['ledger'], deadline=x['deadline'],
                directory=x['directory']/'actual_complete_metric_fit')
            cls.root = x['directory']/'complete_metric_outer'
            cls.saved = disk.save_h_only(cls.result, cls.root, limits=x['limits'],
                ledger=x['ledger'], deadline=x['deadline'])
        except BaseException:
            x['engine'].close()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.x['engine'].close()

    def copied(self, label):
        root = self.x['directory']/(label+'_'+uuid4().hex[:12])
        shutil.copytree(self.root, root)
        return root

    def loaded(self, root, *, supplied_factory=factory, limits=None, device='cpu'):
        admitted = self.x['limits'] if limits is None else limits
        checked = disk.preflight_h_only(root, limits=admitted, ledger=new_ledger())
        return disk.load_h_only(checked, factory=supplied_factory, device=device,
            limits=admitted, ledger=new_ledger(), deadline=time.monotonic()+120)

    def test_actual_complete_fit_is_sealed_and_projects_only_compact_forward_counts(self):
        self.assertIs(type(self.result), disk.MetricFitResult)
        report = self.result.report
        self.assertEqual(report['schema'], 'virtualst.metric.full_fit.v001')
        self.assertEqual([v['stage'] for v in report['stages']],
            ['direct_warm', 'operator_initializer', 'native_metric_joint'])
        self.assertEqual(len(report['metric_proofs']), 1)
        self.assertEqual(report['metric_proofs'][0]['stage'], 'native_metric_joint')
        self.assertTrue(report['complete'])
        with self.assertRaises(AttributeError):
            self.result._identity = 'forged'
        report['complete'] = False
        self.assertTrue(self.result.report['complete'])
        with self.assertRaises(TypeError):
            disk.MetricFitResult(None, self.result.predictor, self.result.report, '0'*64)
        checked = disk.preflight_h_only(self.root, limits=self.x['limits'], ledger=new_ledger())
        self.assertIs(type(checked), disk.CheckedMetricDeployment)
        self.assertEqual(checked.identity, self.saved['identity'])
        self.assertEqual(checked.metadata['full_report'], self.result.report)
        compact = checked.bundle['receipt']
        self.assertEqual(compact['schema'], 'virtualst.field.deployment_receipt.v001')
        self.assertEqual(compact['fit']['stage_commits']['field_native_joint'], 1)
        self.assertNotIn('stages', compact)
        self.assertEqual(checked.metadata['compatibility']['native_stage'], 'native_metric_joint')
        with self.assertRaises(AttributeError):
            checked._root = self.root.parent
        self.assertEqual(checked.costs['total_artifact_bytes'],
            sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()))

    def test_actual_outer_roundtrip_new_H_and_output_subset(self):
        predictor, engine, provenance = self.loaded(self.root)
        x = self.x; deadline = time.monotonic()+120
        try:
            self.assertEqual(provenance, read(self.root))
            expected_bundle, expected_state = forward_disk.state_bundle(self.result.predictor)
            actual_bundle, actual_state = forward_disk.state_bundle(predictor)
            self.assertEqual(expected_bundle, actual_bundle)
            for name in expected_state:
                torch.testing.assert_close(actual_state[name], expected_state[name], rtol=0, atol=0)
            hsource = x['session'].H_only()
            self.assertFalse(hasattr(hsource, 'assays'))
            bank = engine.prepare(hsource, ('h0',), x['directory']/('newH_'+uuid4().hex[:12]), deadline)
            with hsource.lease(('h0',)), bank.lease(('h0',)):
                pc = prepare_H(hsource.case('h0'), bank, predictor.prep, config=x['config'],
                    limits=x['limits'], ledger=x['ledger'], deadline=deadline)
                expected = prediction(self.result.predictor, pc, bank, x['limits'], deadline)
                actual = prediction(predictor, pc, bank, x['limits'], deadline)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual[[2,0]][:,[2,0]], expected[[2,0]][:,[2,0]], rtol=0, atol=0)
                self.fresh_expected = actual.tolist()
        finally:
            engine.close()

    def test_fresh_process_outer_load_new_H_and_subset_without_fitting(self):
        output = self.x['directory']/('fresh_metric_'+uuid4().hex[:12]+'.json')
        code = '''import json,sys,time,torch
from pathlib import Path
from _metric_fixtures import metric_fixture,new_ledger,LEDGERS
from _field_fixtures import factory
from virtualst.native_response_metric_v001 import persistence as disk
from virtualst.native_response_optimized_v001.contracts import Limits,canonical
from virtualst.native_response_optimized_v001.preparation import prepare_H
torch.set_num_threads(1)
root,limits_json,output,name=sys.argv[1:]
limits=Limits(**json.loads(limits_json)); checked=disk.preflight_h_only(root,limits=limits,ledger=new_ledger())
predictor,engine,provenance=disk.load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=new_ledger(),deadline=time.monotonic()+120)
x=metric_fixture(name,model=False)
try:
 source=x['session'].H_only();assert not hasattr(source,'assays')
 deadline=time.monotonic()+120
 bank=engine.prepare(source,('h0',),x['directory']/'fresh_newH',deadline)
 with source.lease(('h0',)),bank.lease(('h0',)):
  pc=prepare_H(source.case('h0'),bank,predictor.prep,config=x['config'],limits=limits,ledger=x['ledger'],deadline=deadline)
  full=torch.empty((pc.n_supports,len(predictor.gene_ids)),dtype=torch.float64)
  for r0,r1,g0,g1,mu in predictor.iter_predictions(pc,bank,limits=limits,deadline=deadline):full[r0:r1,g0:g1]=mu
 result=dict(identity=provenance['identity'],full=full.tolist(),subset=full[[2,0]][:,[2,0]].tolist(),fit_entries=x['ledger'].snapshot()['counts'].get('fit_entries',0))
finally:engine.close();x['engine'].close()
result['ledger_snapshots']=[value.snapshot() for value in {id(value):value for value in LEDGERS}.values()]
Path(output).write_bytes(canonical(result))
'''
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).parent),
            str(Path(__file__).parents[1]/'native_response_field_v001'), env.get('PYTHONPATH', '')])
        completed = subprocess.run([sys.executable, '-c', code, str(self.root),
            json.dumps(self.x['limits'].to_dict()), str(output), 'fresh_fixture_'+uuid4().hex[:12]],
            capture_output=True, text=True, timeout=180, cwd=Path(__file__).resolve().parents[2], env=env)
        self.assertEqual(completed.returncode, 0, completed.stderr[-4000:])
        observed = json.loads(output.read_bytes())
        DESCENDANT_LEDGER_SNAPSHOTS.extend(observed['ledger_snapshots'])
        self.assertEqual(observed['identity'], self.saved['identity'])
        self.assertEqual(observed['fit_entries'], 0)
        predictor, engine, _ = self.loaded(self.root)
        try:
            x=self.x; deadline=time.monotonic()+120; source=x['session'].H_only()
            bank=engine.prepare(source,('h0',),x['directory']/('fresh_expected_'+uuid4().hex[:12]),deadline)
            with source.lease(('h0',)),bank.lease(('h0',)):
                pc=prepare_H(source.case('h0'),bank,predictor.prep,config=x['config'],limits=x['limits'],ledger=x['ledger'],deadline=deadline)
                expected=prediction(predictor,pc,bank,x['limits'],deadline)
            torch.testing.assert_close(torch.tensor(observed['full'],dtype=torch.float64),expected,rtol=0,atol=0)
            self.assertEqual(observed['subset'],expected[[2,0]][:,[2,0]].tolist())
        finally:engine.close()

    def test_new_entry_requires_outer_but_bare_forward_old_api_remains_explicit(self):
        inner = forward_disk._preflight(self.root/'forward', limits=self.x['limits'],
            source_pins=None, ledger=new_ledger(), deadline=math.inf)
        self.assertIs(type(inner), forward_disk.CheckedFieldDeployment)
        with self.assertRaises(ValueError):
            disk.preflight_h_only(self.root/'forward', limits=self.x['limits'], ledger=new_ledger())
        calls=[]
        with self.assertRaises(TypeError):
            disk.load_h_only(inner,factory=lambda:calls.append(1),device='cpu',limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
        self.assertEqual(calls, [])
        with self.assertRaises(TypeError):
            disk.save_h_only(self.result.predictor,self.x['directory']/('bare_export_'+uuid4().hex[:12]),
                limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)

    def test_invalid_actual_reports_rejected_before_freezing_flags(self):
        for label in ('old_schema','old_stage','proof_count','proof_index','proof_extra','calibration','initialization','energy','source','extra'):
            with self.subTest(label=label):
                report=deepcopy(self.result.report)
                if label=='old_schema':report['schema']='virtualst.local_field.fit.v001'
                elif label=='old_stage':report['stages'][-1]['stage']='field_native_joint'
                elif label=='proof_count':report['metric_proofs']=[]
                elif label=='proof_index':report['metric_proofs'][0]['index']=True
                elif label=='proof_extra':report['metric_proofs'][0]['proof']['forged']=True
                elif label=='calibration':report['calibration']['all_predictions_before_targets']=False
                elif label=='initialization':report['field_coordinates']['atlas_steps_committed']=0
                elif label=='energy':report['energy']['U']=report['energy']['S']
                elif label=='source':report['metric_source_pins']=report['metric_source_pins'][:-1]
                else:report['optimizer_state']={}
                model=self.result.predictor.model; parameter=model.reader_hidden.weight
                parameter.requires_grad_(True)
                try:
                    with self.assertRaises((ValueError, TypeError)):
                        disk.seal_fit_result(model,self.result.predictor.prep,self.result.predictor.alpha,
                            self.result.predictor.nu,report,metric_config=self.x['metric_config'],ledger=new_ledger())
                    self.assertTrue(parameter.requires_grad)
                finally:parameter.requires_grad_(False)
        self.result.predictor.validate()

    def test_rehashed_outer_schema_report_proof_source_and_inner_binding_tampering(self):
        for label in ('schema','mode','source','stage','proof','config','forward','projection','extra'):
            with self.subTest(label=label):
                root=self.copied(label); value=read(root)
                if label=='schema':value['schema']='virtualst.native_response_field.h_only.v001.directory'
                elif label=='mode':value['mode']='local_field_inverse'
                elif label=='source':value['source_pins']=value['source_pins'][:-1]
                elif label=='stage':value['full_report']['stages'][-1]['stage']='field_native_joint'
                elif label=='proof':
                    value['full_report']['metric_proofs'][0]['proof']['complete']=False
                    value['metric_proofs']=deepcopy(value['full_report']['metric_proofs'])
                elif label=='config':
                    value['metric_config']['tau']*=2;value['full_report']['metric_config']=deepcopy(value['metric_config'])
                elif label=='forward':value['forward']['bundle_identity']='0'*64
                elif label=='projection':value['compatibility']['native_stage']='field_native_joint'
                else:value['optimizer']={}
                commit(root,value)
                with self.assertRaises((ValueError,TypeError)):
                    disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())

    def test_self_consistent_proof_roster_is_bound_to_fixed_preparation_before_factory(self):
        for label in ('renamed_patients','redistributed_supports'):
            root=self.copied('proof_ancestry_'+label)
            checked=disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())
            value=read(root);proof=value['full_report']['metric_proofs'][0]['proof']
            old=proof['old_state']
            if label=='renamed_patients':
                old['patient_N']={'forged_'+key:n for key,n in old['patient_N'].items()}
                for row in old['prepared']:row['patient_id']='forged_'+row['patient_id']
            else:
                # Same actual patient, same total supports/edges/resources/work;
                # the standalone proof remains internally consistent while its
                # per-case whole-case support ancestry has been forged.
                first,second=old['prepared'][:2]
                self.assertEqual(first['patient_id'],second['patient_id'])
                first['supports'],second['supports']=second['supports'],first['supports']
                first['inventory']['shape'][0]=first['supports']
                second['inventory']['shape'][0]=second['supports']
            disk.validate_metric_proof(proof,metric_config=self.x['metric_config'],
                config=self.x['config'],field_spec=self.x['field_spec'],ledger=new_ledger())
            value['metric_proofs']=deepcopy(value['full_report']['metric_proofs']);commit(root,value)
            calls=[]
            with self.assertRaises(ValueError):
                disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',
                    limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
            self.assertEqual(calls,[])

    def test_changed_both_level_leases_limits_device_precede_factory(self):
        calls=[]
        for label in ('outer','numeric','extra','partial','inner_extra'):
            root=self.copied('lease_'+label);checked=disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())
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
                disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)
        checked=disk.preflight_h_only(self.root,limits=self.x['limits'],ledger=new_ledger())
        for limits,device in ((replace(self.x['limits'],gene_block=3),'cpu'),(self.x['limits'],'cuda:0')):
            with self.assertRaises(ValueError):
                disk.load_h_only(checked,factory=lambda:calls.append(1),device=device,limits=limits,ledger=new_ledger(),deadline=math.inf)
        self.assertEqual(calls,[])

    def test_aggregate_outer_plus_inner_quota_even_when_inner_alone_is_admissible(self):
        root=self.copied('aggregate');inner=read(root/'forward')
        inner_bytes=sum(p.stat().st_size for p in (root/'forward').iterdir())
        cap=max(inner_bytes,(root/'metadata.json').stat().st_size)+1024
        limits=replace(self.x['limits'],max_artifact_bytes=cap)
        inner['bundle']['execution']['limits']=limits.to_dict()
        inner['bundle']['identity']=stable_id({k:v for k,v in inner['bundle'].items() if k!='identity'})
        commit(root/'forward',inner);bind_inner(root)
        forward_disk._preflight(root/'forward',limits=limits,source_pins=None,ledger=new_ledger(),deadline=math.inf)
        self.assertGreater(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),cap)
        with self.assertRaisesRegex(ValueError,'Aggregate metric'):
            disk.preflight_h_only(root,limits=limits,ledger=new_ledger())

    def test_factory_mutating_outer_is_detected_before_restore(self):
        root=self.copied('factory_mutation');checked=disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger());calls=[];ledger=new_ledger()
        def changing_factory():
            calls.append(1)
            (root/'FAILED.json').write_bytes(b'{}')
            return factory()
        with self.assertRaises(ValueError):
            disk.load_h_only(checked,factory=changing_factory,device='cpu',limits=self.x['limits'],ledger=ledger,deadline=math.inf)
        self.assertEqual(calls,[1])
        self.assertEqual(ledger.counts.get('image_foundation_releases'),1)

    def test_symbolic_outer_or_numeric_member_is_not_admitted(self):
        root=self.copied('symbolic');member=next((root/'forward').glob('*.npy'))
        target=self.x['directory']/('symbolic_target_'+uuid4().hex[:12]+'.npy')
        target.write_bytes(member.read_bytes());member.unlink()
        try:
            member.symlink_to(target)
        except OSError as error:
            self.skipTest('Host disallows creating invented symlink: '+type(error).__name__)
        with self.assertRaises(ValueError):
            disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())

    def test_actual_directory_junction_is_rejected_before_factory(self):
        if os.name != 'nt':
            self.skipTest('Windows junction contract')
        link = self.x['directory']/('junction_'+uuid4().hex[:12])
        made = subprocess.run(['cmd.exe', '/c', 'mklink', '/J', str(link), str(self.root)],
            capture_output=True, text=True, timeout=15)
        if made.returncode != 0:
            self.skipTest('Host disallows invented directory junction; exit '+str(made.returncode))
        self.assertTrue(link.is_junction())
        with self.assertRaisesRegex(ValueError, 'symbolic links/junctions'):
            disk.preflight_h_only(link, limits=self.x['limits'], ledger=new_ledger())

    def test_closed_source_snapshot_failed_save_and_duplicate_metadata(self):
        ledger=new_ledger();pins=disk.current_source_pins(ledger=ledger)
        self.assertEqual(len([p for p in pins if '/native_response_metric_v001/' in p['path']]),5)
        self.assertEqual(len([p for p in pins if '/native_response_field_v001/' in p['path']]),9)
        self.assertTrue(any(p['path'].endswith('/native_response_optimized_v001/persistence.py') for p in pins))
        self.assertTrue(any(p['path']=='src/virtualst/__init__.py' for p in pins))
        self.assertGreater(ledger.snapshot()['counts'].get('metric_source_hash_bytes',0),0)
        with self.assertRaises(ValueError):
            disk.preflight_h_only(self.root,limits=self.x['limits'],source_pins=pins[:-1],ledger=new_ledger())
        root=self.copied('duplicate');path=root/'metadata.json';raw=path.read_bytes()
        path.write_bytes(b'{"schema":"duplicate",'+raw[1:])
        with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())
        root=self.x['directory']/('expired_'+uuid4().hex[:12])
        with self.assertRaises(TimeoutError):
            disk.save_h_only(self.result,root,limits=self.x['limits'],ledger=new_ledger(),deadline=0.)
        self.assertTrue((root/'FAILED.json').is_file())
        self.assertFalse((root/'metadata.json').exists())
        with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=self.x['limits'],ledger=new_ledger())
        with self.assertRaises(FileExistsError):
            disk.save_h_only(self.result,root,limits=self.x['limits'],ledger=new_ledger(),deadline=math.inf)


if __name__ == '__main__':
    unittest.main()
