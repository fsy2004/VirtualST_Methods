"""NEW joint persistence boundaries on invented CPU inputs; no real efficacy."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from joint_fixture import BASE_REFERENCE,backbone_factory,make_batch,make_joint_envelope,make_joint_model
from virtualst.native_joint_operator_v001.contracts import canonical,source_pins,OPERATOR_ID
from virtualst.native_joint_operator_v001.model import NativeJointOperatorPredictor
from virtualst.native_joint_operator_v001.persistence import load_h_only,save_h_only
from virtualst.native_joint_operator_v001 import persistence


def _sha(raw):return sha256(raw).hexdigest()


def _seal(directory,metadata):
    metadata['architecture_sha256']=_sha(canonical(metadata['architecture']))
    metadata['predictor_architecture_sha256']=_sha(canonical(metadata['predictor_architecture']))
    metadata['identity']=_sha(canonical({k:v for k,v in metadata.items() if k!='identity'}))
    (directory/'metadata.json').write_bytes(canonical(metadata))


class JointPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory(prefix='native_joint_persistence_')
        cls.root=Path(cls.temporary.name);cls.artifact=cls.root/'new_joint'
        cls.model=make_joint_envelope()
        cls.metadata=save_h_only(cls.model,cls.artifact,ancestry={'kind':'constructed_only'})

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def _copy(self,name):
        destination=self.root/name;shutil.copytree(self.artifact,destination)
        return destination,deepcopy(self.metadata)

    def _reject_before_factory(self,directory):
        calls=[]
        def forbidden(reference):
            calls.append(reference);raise AssertionError('Invalid state reached factory')
        with self.assertRaises(ValueError):load_h_only(directory,backbone_factory=forbidden)
        self.assertEqual(calls,[])

    def _array(self,name):
        with zipfile.ZipFile(self.artifact/'state.npz') as archive:
            return np.load(io.BytesIO(archive.read(name)),allow_pickle=False)

    def _replace_array(self,directory,metadata,name,value):
        stream=io.BytesIO();np.lib.format.write_array(stream,value,version=(1,0),allow_pickle=False)
        replacement=stream.getvalue()
        with zipfile.ZipFile(directory/'state.npz') as archive:
            members=[(member.filename,archive.read(member)) for member in archive.infolist()]
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
            for key,raw in members:archive.writestr(key,replacement if key==name else raw)
        payload=stream.getvalue();(directory/'state.npz').write_bytes(payload)
        metadata['arrays'][name].update(bytes=len(replacement),sha256=_sha(replacement),
            data_sha256=_sha(value.tobytes(order='C')))
        metadata['archive'].update(bytes=len(payload),sha256=_sha(payload));_seal(directory,metadata)

    def test_new_schema_actual_closure_operator_axis_and_plain_prediction_inventory(self):
        meta=self.metadata
        self.assertEqual(meta['schema'],'virtualst.native_joint_operator.h_only.v001')
        self.assertEqual({path.name for path in self.artifact.iterdir()},{'metadata.json','state.npz'})
        self.assertEqual(meta['source_pins'],source_pins())
        self.assertEqual(meta['predictor_architecture']['source_pins'],meta['source_pins'])
        self.assertEqual(meta['compiled']['operator_ids'],[OPERATOR_ID])
        self.assertNotEqual(meta['compiled']['operator_ids'],meta['compiled']['training_patient_ids'])
        self.assertNotIn('patient_ids',meta['compiled']);self.assertNotIn('reference_ids',meta['predictor_architecture'])
        expected=persistence._expected(meta['architecture'],meta['compiled'],meta['predictor_architecture'])
        self.assertEqual(set(meta['arrays']),set(expected))
        self.assertTrue(any(name.startswith('head.context_probe.') for name in expected))
        self.assertFalse(any(name.startswith(('encoder.','moments.','scenario.','optimizer.')) for name in expected))
        with zipfile.ZipFile(self.artifact/'state.npz') as archive:
            self.assertEqual(set(archive.namelist()),set(expected))
            self.assertTrue(all(member.compress_type==zipfile.ZIP_STORED for member in archive.infolist()))
        repository=Path(__file__).resolve().parents[2]
        for name,record in meta['source_pins'].items():
            raw=(repository/name).read_bytes()
            self.assertEqual(record,dict(bytes=len(raw),sha256=_sha(raw)))

    def test_load_restores_only_selected_image_and_head_preserving_frozen_versions_and_flags(self):
        held={}
        def factory(reference):
            backbone=backbone_factory(reference);held['backbone']=backbone
            held['before']={name:parameter._version for name,parameter in backbone.named_parameters()
                if not persistence.NativeImageEncoder._selected(name)}
            return backbone
        restored,meta=load_h_only(self.artifact,backbone_factory=factory)
        self.assertIs(type(restored),NativeJointOperatorPredictor);self.assertEqual(meta,self.metadata)
        self.assertEqual(restored.prediction_identity(),self.model.prediction_identity())
        self.assertEqual(restored.architecture(),self.model.architecture())
        self.assertEqual({name:p._version for name,p in held['backbone'].named_parameters()
            if not persistence.NativeImageEncoder._selected(name)},held['before'])
        self.assertEqual({name:p.requires_grad for name,p in restored.base_model.named_parameters()},
                         {name:p.requires_grad for name,p in self.model.base_model.named_parameters()})
        coefficients=restored.coefficients;coefficients[...] = 0
        mean=restored.basis.mean;mean[...] += 100
        self.assertEqual(restored.prediction_identity(),meta['prediction_identity'])

    def test_resealed_invalid_recipe_axes_payload_and_source_rejected_before_factory(self):
        kinds=('schema','operator_as_patient','B_ancestry','gene_order','probe_width','basis_dimension',
               'basis_B_image','extra_array','forbidden_payload','source','compiled_identity','dtype')
        for kind in kinds:
            with self.subTest(kind=kind):
                directory,meta=self._copy('reject_'+kind);arch=meta['predictor_architecture']
                if kind=='schema':meta['schema']='virtualst.native_relation.h_only.v002'
                elif kind=='operator_as_patient':meta['compiled']['operator_ids']=meta['compiled']['training_patient_ids']
                elif kind=='B_ancestry':meta['compiled']['training_patient_ids'].reverse()
                elif kind=='gene_order':meta['compiled']['gene_ids'].reverse()
                elif kind=='probe_width':meta['architecture']['config']['probe_width']+=1
                elif kind=='basis_dimension':arch['basis']['dimension']+=1
                elif kind=='basis_B_image':arch['basis']['metadata']['B_images'][0]['image_sha256']['local_views']='0'*64
                elif kind=='extra_array':meta['arrays']['calibration.gram.npy']=deepcopy(meta['arrays']['coefficients.npy'])
                elif kind=='forbidden_payload':meta['ancestry']={'nested':{'operator_gram':[[1.]]}}
                elif kind=='source':
                    path=next(iter(meta['source_pins']));meta['source_pins'][path]['sha256']='0'*64
                elif kind=='compiled_identity':meta['compiled']['identity']='0'*64
                else:meta['arrays']['compiled.codes.npy']['dtype']='float32'
                _seal(directory,meta);self._reject_before_factory(directory)

    def test_resealed_arrays_stay_bound_to_full_prediction_identity_before_factory(self):
        names=('coefficients.npy','basis.mean.npy','basis.scale.npy','basis.anchors.npy',
               'compiled.codes.npy','head.context_probe.weight.npy')
        for index,name in enumerate(names):
            with self.subTest(array=name):
                directory,meta=self._copy('array_'+str(index));value=self._array(name)
                value.flat[0]+=.0001;self._replace_array(directory,meta,name,value)
                self._reject_before_factory(directory)
        directory,meta=self._copy('archive_bytes');path=directory/'state.npz'
        path.write_bytes(path.read_bytes()+b'changed');self._reject_before_factory(directory)

    def test_exact_type_forbidden_ancestry_exclusive_and_partial_failure_are_unloadable(self):
        with self.assertRaises(TypeError):save_h_only(make_joint_model(),self.root/'uncompiled')
        for index,key in enumerate(('raw_counts','images','operator_gram','beta','local_v','scenario_bank','optimizer')):
            destination=self.root/('payload_'+str(index))
            with self.assertRaises(ValueError):save_h_only(self.model,destination,ancestry={'nested':{key:[[1.]]}})
            self.assertFalse(destination.exists())
        with self.assertRaises(FileExistsError):save_h_only(self.model,self.artifact)
        destination=self.root/'partial';original=Path.open
        def broken(path,*args,**kwargs):
            if path.name=='metadata.json' and args and args[0]=='xb':raise OSError('Constructed partial write failure')
            return original(path,*args,**kwargs)
        with patch.object(Path,'open',new=broken):
            with self.assertRaises(OSError):save_h_only(self.model,destination)
        self.assertFalse(json.loads((destination/'failure.json').read_bytes())['complete_predictor'])
        self._reject_before_factory(destination)

    def test_expired_export_and_stale_source_or_parameters_never_export_complete_predictor(self):
        destination=self.root/'expired'
        with self.assertRaises(TimeoutError):save_h_only(self.model,destination,deadline=0.)
        self.assertFalse(destination.exists())
        with patch.object(persistence,'source_pins',return_value={}):
            with self.assertRaises(ValueError):save_h_only(self.model,self.root/'source_stale')
        other=make_joint_envelope()
        with torch.no_grad():next(iter(other.base_model.new_parameters())).add_(.1)
        with self.assertRaises(ValueError):save_h_only(other,self.root/'weight_stale')

    def test_one_fresh_process_new_h_reproduces_native_cpu64_and_requested_gene_order(self):
        batch=make_batch(case_id='joint_fresh_H',patient_id='unseen_joint',n=2,offset=.27)
        genes=tuple(reversed(self.metadata['architecture']['gene_ids']))
        expected=self.model.predict_mean(batch,gene_ids=genes)
        self.assertEqual(expected.dtype,torch.float64);self.assertEqual(expected.device.type,'cpu')
        output=self.root/'fresh.npy';repository=Path(__file__).resolve().parents[2]
        environment=os.environ.copy()
        fixture_dirs=['native_joint_operator_v001','native_envelope_v001','native_relation_v002',
                      'native_relation_v001','native_query_v001']
        environment['PYTHONPATH']=os.pathsep.join([str(repository/'src')]+
            [str(repository/'tests'/name) for name in fixture_dirs])
        script='''
import sys,numpy as np,torch
from joint_fixture import backbone_factory,make_batch
from virtualst.native_joint_operator_v001.persistence import load_h_only
torch.set_num_threads(1)
m,_=load_h_only(sys.argv[1],backbone_factory=backbone_factory)
b=make_batch(case_id="joint_fresh_H",patient_id="unseen_joint",n=2,offset=.27)
y=m.predict_mean(b,gene_ids=tuple(reversed(m.base_model.gene_ids)))
np.save(sys.argv[2],y.numpy(),allow_pickle=False)
'''
        result=subprocess.run([sys.executable,'-c',script,str(self.artifact),str(output)],
            env=environment,cwd=repository,capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stderr)
        np.testing.assert_array_equal(np.load(output,allow_pickle=False),expected.numpy())


if __name__=='__main__':unittest.main()
