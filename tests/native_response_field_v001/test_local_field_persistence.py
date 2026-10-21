"""Independent local-field capsule contracts, authored UNEXECUTED.

ROOT must first admit constructed execution and supply a NEW exclusive
VIRTUALST_OPT_TEST_OUTPUT. All inputs below are invented RGB/count fixtures;
this file supplies no real-data experiment or scientific efficacy evidence.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from virtualst.native_response_field_v001 import persistence as disk
from virtualst.native_response_field_v001.learning import fit_native_field
from virtualst.native_response_field_v001.model import FieldPredictor
from virtualst.native_response_optimized_v001.contracts import Ledger, canonical, stable_id, tensor_record
from virtualst.native_response_optimized_v001.preparation import prepare_H

# Only test fixtures use a private alias. Production is imported exclusively
# through canonical virtualst paths, preserving exact class identities.
_fixture_path=Path(__file__).with_name('_field_fixtures.py')
_fixture_spec=importlib.util.spec_from_file_location('_virtualst_field_persistence_fixture_v001',_fixture_path)
fixture=importlib.util.module_from_spec(_fixture_spec); _fixture_spec.loader.exec_module(fixture)


def metadata(root): return json.loads((root/'metadata.json').read_bytes())


def commit(root,value):
    value['bundle']['identity']=stable_id({k:v for k,v in value['bundle'].items() if k!='identity'})
    value['identity']=stable_id({k:v for k,v in value.items() if k!='identity'})
    (root/'metadata.json').write_bytes(canonical(value))


def replace_tensor(root,name,transform):
    """Rehash a deliberate forged member, independently of container writers."""
    value=metadata(root); record=value['arrays'][name]; path=root/record['file']
    original=np.load(path,allow_pickle=False); changed=np.asarray(transform(original.copy()))
    with path.open('wb') as stream:
        np.lib.format.write_array(stream,changed,version=(1,0),allow_pickle=False)
    raw=path.read_bytes(); header=10+struct.unpack('<H',raw[8:10])[0]
    record.update(shape=list(changed.shape),header_bytes=header,file_bytes=len(raw),data_bytes=changed.nbytes,
        sha256=sha256(raw).hexdigest(),data_sha256=sha256(raw[header:]).hexdigest())
    value['bundle']['state_specs'][name]=tensor_record(torch.from_numpy(changed.copy()))
    commit(root,value)


def predict_full(predictor,pc,bank,limits,deadline):
    result=torch.empty((pc.n_supports,len(predictor.gene_ids)),dtype=torch.float64)
    for r0,r1,g0,g1,mu in predictor.iter_predictions(pc,bank,limits=limits,deadline=deadline):
        result[r0:r1,g0:g1]=mu
    return result


class FieldPersistenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('VIRTUALST_OPT_TEST_OUTPUT'):
            raise RuntimeError('ROOT must supply a NEW exclusive VIRTUALST_OPT_TEST_OUTPUT')
        torch.set_num_threads(1)
        cls.x=fixture.field_fixture('field_persistence_'+uuid4().hex,model=False)
        x=cls.x
        try:
            cls.predictor,cls.fit_receipt=fit_native_field(x['session'],x['bank'],x['B'],x['C'],
                engine=x['engine'],config=x['config'],field_spec=x['field_spec'],field_config=x['field_config'],
                limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'],directory=x['directory']/'actual_invented_fit')
            cls.root=x['directory']/'completed_capsule'
            cls.save_receipt=disk.save_h_only(cls.predictor,cls.root,limits=x['limits'],ledger=x['ledger'],deadline=x['deadline'])
        except BaseException:
            x['engine'].close(); raise

    @classmethod
    def tearDownClass(cls): cls.x['engine'].close()

    def copy_capsule(self,label):
        root=self.x['directory']/(label+'_'+uuid4().hex)
        shutil.copytree(self.root,root); return root

    def load(self,root,*,factory=None,limits=None,device='cpu'):
        limits=self.x['limits'] if limits is None else limits
        checked=disk.preflight_h_only(root,limits=self.x['limits'])
        return disk.load_h_only(checked,factory=fixture.factory if factory is None else factory,
            device=device,limits=limits,ledger=Ledger(),deadline=time.monotonic()+120)

    def test_complete_own_roundtrip_and_exact_numeric_inventory(self):
        checked=disk.preflight_h_only(self.root,limits=self.x['limits'])
        self.assertIs(type(checked),disk.CheckedFieldDeployment)
        self.assertEqual(checked.identity,self.save_receipt['identity'])
        with self.assertRaises(AttributeError): checked._root=self.root.parent
        self.assertFalse(any(isinstance(getattr(checked,k,None),torch.Tensor) for k in checked.__slots__))
        loaded,engine=self.load(self.root)
        try:
            expected,state=disk.state_bundle(self.predictor); actual,restored=disk.state_bundle(loaded)
            self.assertEqual(expected,actual)
            self.assertEqual(actual['schema'],'virtualst.field.predictor.v001')
            self.assertEqual(actual['kind'],'field_inverse')
            self.assertNotIn('model.V',state)
            self.assertEqual(state['model.W'].shape,(3,2))
            self.assertEqual(state['model.S'].shape,(2,1,1))
            self.assertEqual(set(state),set(disk.bundle_state_spec(actual)))
            for name in state: torch.testing.assert_close(state[name],restored[name],atol=0,rtol=0)
            self.assertEqual(actual['receipt']['fit']['stage_commits'],dict(direct_warm=1,rank_D_seed=1,
                field_atlas=1,operator_initializer=1,field_native_joint=1))
            self.assertNotIn('field_coordinates',actual['receipt'])
            self.assertEqual(actual['nu_binding']['S'],actual['state_specs']['model.S'])
        finally: engine.close()

    def test_new_H_only_roundtrip_replays_full_case_and_both_field_paths(self):
        loaded,engine=self.load(self.root); x=self.x; deadline=time.monotonic()+120
        try:
            hsource=x['session'].H_only()
            self.assertFalse(hasattr(hsource,'assays'))
            bank=engine.prepare(hsource,('h0',),x['directory']/('newH_bank_'+uuid4().hex),deadline)
            with hsource.lease(('h0',)),bank.lease(('h0',)):
                pc=prepare_H(hsource.case('h0'),bank,loaded.prep,config=x['config'],limits=x['limits'],ledger=x['ledger'],deadline=deadline)
                expected=predict_full(self.predictor,pc,bank,x['limits'],deadline)
                actual=predict_full(loaded,pc,bank,x['limits'],deadline)
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                # Exercise the finite inverse/decoder even if the C scalar is 0.
                coordinates=[]
                for predictor in (self.predictor,loaded):
                    model=predictor.model
                    with torch.no_grad():
                        adaptive=torch.cat([model.adaptive_rows(pc,bank,r,min(pc.n_supports,r+x['limits'].row_block))
                            for r in range(0,pc.n_supports,x['limits'].row_block)])
                        u,report=model.coordinates(adaptive,pc,torch.tensor(predictor.nu,dtype=torch.float64),deadline=deadline)
                    self.assertTrue(report['complete']); self.assertEqual(u.shape,(pc.n_supports,2)); coordinates.append(u)
                torch.testing.assert_close(coordinates[0],coordinates[1],atol=0,rtol=0)
                # A requested subset is selected only from the complete result.
                selected=actual[[2,0]][:,[2,0]]
                torch.testing.assert_close(selected,expected[[2,0]][:,[2,0]],atol=0,rtol=0)
        finally: engine.close()

    def test_fresh_process_load_restores_exact_capsule_without_training_inputs(self):
        report=self.x['directory']/('fresh_load_'+uuid4().hex+'.json')
        code='''import importlib.util,json,sys,time,torch
from pathlib import Path
from virtualst.native_response_field_v001 import persistence as disk
from virtualst.native_response_optimized_v001.contracts import Limits,Ledger,canonical
torch.set_num_threads(1)
root,limits_json,fixture_path,report=sys.argv[1:]
spec=importlib.util.spec_from_file_location('_virtualst_field_fresh_load_fixture_v001',fixture_path)
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
limits=Limits(**json.loads(limits_json));checked=disk.preflight_h_only(root,limits=limits)
predictor,engine=disk.load_h_only(checked,factory=fixture.factory,device='cpu',limits=limits,ledger=Ledger(),deadline=time.monotonic()+120)
try:
 meta,state=disk.state_bundle(predictor)
 Path(report).write_bytes(canonical(dict(identity=meta['identity'],state_specs=meta['state_specs'],receipt=meta['receipt'])))
finally:engine.close()
'''
        completed=subprocess.run([sys.executable,'-c',code,str(self.root),json.dumps(self.x['limits'].to_dict()),
            str(_fixture_path),str(report)],capture_output=True,text=True,timeout=180,
            cwd=Path(__file__).resolve().parents[2],env=dict(os.environ))
        self.assertEqual(completed.returncode,0,completed.stderr[-4000:])
        actual=json.loads(report.read_bytes()); expected,_=disk.state_bundle(self.predictor)
        self.assertEqual(actual,dict(identity=expected['identity'],state_specs=expected['state_specs'],receipt=expected['receipt']))

    def test_incomplete_actual_reports_never_manufacture_completion(self):
        for label in ('missing_stage','atlas','refresh','C_order','final_B'):
            with self.subTest(label=label):
                receipt=deepcopy(self.fit_receipt)
                if label=='missing_stage': receipt['stages']=receipt['stages'][:-1]
                elif label=='atlas': receipt['field_coordinates']['atlas_steps_committed']=0
                elif label=='refresh': receipt['field_coordinates']['final_teacher_refresh_complete']=False
                elif label=='C_order': receipt['calibration']['all_predictions_before_targets']=False
                else: receipt['final_B_verified']=False
                with self.assertRaises(ValueError):
                    candidate=FieldPredictor(self.predictor.model,self.predictor.prep,self.predictor.alpha,self.predictor.nu,receipt)
                    disk.state_bundle(candidate)

    def test_live_execution_flags_and_modes_are_bound(self):
        model=self.predictor.model
        model.reader_hidden.weight.requires_grad_(True)
        try:
            with self.assertRaises(ValueError): self.predictor.validate()
        finally: model.reader_hidden.weight.requires_grad_(False)
        model.reader_hidden.training=True
        try:
            with self.assertRaises(ValueError): self.predictor.validate()
        finally: model.reader_hidden.training=False
        self.predictor.validate()

    def test_rehashed_numeric_domain_and_chart_nu_tampering_rejected(self):
        changes=(('W',lambda a:2*a),('S',lambda a:a+4.),('U',lambda a:2*a),
            ('s_Z',lambda a:a*2),('c_R',lambda a:a*1.2),('c_R',lambda a:np.nextafter(a,np.inf)),
            ('S',lambda a:-a),('U',lambda a:-a))
        for index,(name,change) in enumerate(changes):
            with self.subTest(name=name,index=index):
                root=self.copy_capsule('numeric_'+str(index)); replace_tensor(root,'model.'+name,change)
                with self.assertRaises(ValueError): disk.preflight_h_only(root,limits=self.x['limits'])

    def test_own_schema_flags_receipts_sources_and_inventory_are_closed(self):
        for label in ('old_schema','old_kind','V','teacher','flags','module_mode','source','energy','unknown','shape'):
            with self.subTest(label=label):
                root=self.copy_capsule(label); value=metadata(root); bundle=value['bundle']
                if label=='old_schema': bundle['schema']='virtualst.optimized.predictor.v001'
                elif label=='old_kind': bundle['kind']='inverse'
                elif label=='V': value['arrays']['model.V']=deepcopy(value['arrays']['model.W'])
                elif label=='teacher': bundle['teachers']={}
                elif label=='flags': bundle['execution']['flags'][next(iter(bundle['execution']['flags']))]=True
                elif label=='module_mode': bundle['execution']['training']['reader_hidden']=True
                elif label=='source': value['source_pins']=value['source_pins'][:-1]
                elif label=='energy': bundle['receipt']['energy'].pop('S')
                elif label=='unknown': value['optimizer']={}
                else: value['arrays']['model.W']['shape']=[10**12,2]
                commit(root,value)
                with self.assertRaises(ValueError): disk.preflight_h_only(root,limits=self.x['limits'])

    def test_every_member_rechecked_before_factory_and_exact_limits_device(self):
        root=self.copy_capsule('lease'); checked=disk.preflight_h_only(root,limits=self.x['limits'])
        record=metadata(root)['arrays']['model.W']; path=root/record['file']
        with path.open('r+b') as stream:
            stream.seek(-1,2); value=stream.read(1); stream.seek(-1,2); stream.write(bytes([value[0]^1]))
        calls=[]
        with self.assertRaises(ValueError):
            disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',limits=self.x['limits'],ledger=Ledger(),deadline=math.inf)
        self.assertEqual(calls,[])
        valid=disk.preflight_h_only(self.root,limits=self.x['limits'])
        for limits,device in ((replace(self.x['limits'],gene_block=3),'cpu'),(self.x['limits'],'cuda:0')):
            with self.assertRaises(ValueError):
                disk.load_h_only(valid,factory=lambda:calls.append(1),device=device,limits=limits,ledger=Ledger(),deadline=math.inf)
        self.assertEqual(calls,[])

    def test_rehashed_small_quota_rejects_before_factory(self):
        root=self.copy_capsule('quota'); value=metadata(root)
        value['bundle']['execution']['limits']['max_artifact_bytes']=32; commit(root,value)
        small=replace(self.x['limits'],max_artifact_bytes=32)
        with self.assertRaises(ValueError): disk.preflight_h_only(root,limits=small)
        # Supplied source pins cannot omit the low-level dependency or ancestry.
        pins=disk.current_source_pins()
        self.assertTrue(any(p['path'].endswith('native_response_optimized_v001/persistence.py') for p in pins))
        self.assertTrue(any(p['path']=='src/virtualst/__init__.py' for p in pins))
        own=[p for p in pins if '/native_response_field_v001/' in p['path']]
        self.assertEqual(len(own),9)
        with self.assertRaises(ValueError): disk.preflight_h_only(self.root,limits=self.x['limits'],source_pins=pins[:-1])

    def test_failure_partial_extra_and_original_io_exception_remain_unloadable(self):
        for label in ('failed','extra','truncated','duplicate'):
            root=self.copy_capsule(label)
            if label=='failed': (root/'FAILED.json').write_bytes(b'{}')
            elif label=='extra': (root/'unexpected.npy').write_bytes(b'not numeric')
            elif label=='truncated':
                record=metadata(root)['arrays']['model.W']; path=root/record['file']; path.write_bytes(path.read_bytes()[:-1])
            else:
                path=root/'metadata.json'; raw=path.read_bytes(); path.write_bytes(b'{"schema":"duplicate",'+raw[1:])
            with self.assertRaises(ValueError): disk.preflight_h_only(root,limits=self.x['limits'])
        root=self.x['directory']/('expired_'+uuid4().hex)
        with self.assertRaises(TimeoutError):
            disk.save_h_only(self.predictor,root,limits=self.x['limits'],ledger=Ledger(),deadline=0.)
        self.assertTrue((root/'FAILED.json').is_file()); self.assertFalse((root/'metadata.json').exists())
        root=self.x['directory']/('io_failure_'+uuid4().hex); original=OSError('invented field disk failure')
        with patch.object(disk,'_write_tensor',side_effect=original):
            with self.assertRaises(OSError) as caught:
                disk.save_h_only(self.predictor,root,limits=self.x['limits'],ledger=Ledger(),deadline=math.inf)
        self.assertIs(caught.exception,original); self.assertTrue((root/'FAILED.json').is_file())
        with self.assertRaises(FileExistsError):
            disk.save_h_only(self.predictor,root,limits=self.x['limits'],ledger=Ledger(),deadline=math.inf)


if __name__=='__main__': unittest.main()
