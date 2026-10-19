"""Genuine fresh-H reload and corrupt-state rejection before any base factory."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

from response_fixture import backbone_factory,make_model,make_slide
from virtualst.native_response_v001.contracts import canonical,identity,tensor_identity
from virtualst.native_response_v001.model import prediction_identity_from_state
from virtualst.native_response_v001 import persistence


def _rewrite_metadata(directory,change):
    path=Path(directory)/'metadata.json'
    metadata=json.loads(path.read_bytes())
    change(metadata)
    metadata['identity']=identity({key:value for key,value in metadata.items() if key!='identity'})
    path.write_bytes(canonical(metadata))


def _replace_array(directory,name,change):
    """Re-sign an intentionally invalid numeric state, so hashes alone cannot win."""
    directory=Path(directory);metadata=json.loads((directory/'metadata.json').read_bytes())
    with np.load(directory/'state.npz',allow_pickle=False) as archive:
        arrays={key+'.npy':archive[key].copy() for key in archive.files}
    arrays[name]=change(arrays[name])
    if name.startswith('prep.'):
        key=name[len('prep.'):-4]
        metadata['preparation']['tensor_specs'][key]=tensor_identity(torch.from_numpy(arrays[name]))
        metadata['architecture']['preparation_identity']=identity(metadata['preparation'])
    metadata['architecture_sha256']=identity(metadata['architecture'])
    head={key[len('head.'):-4]:torch.from_numpy(value) for key,value in arrays.items() if key.startswith('head.')}
    image={key[len('image.'):-4]:torch.from_numpy(value) for key,value in arrays.items() if key.startswith('image.')}
    metadata['prediction_identity']=prediction_identity_from_state(metadata['architecture'],head,image)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
        for key,value in sorted(arrays.items()):
            buffer=io.BytesIO();np.lib.format.write_array(buffer,value,version=(1,0),allow_pickle=False)
            payload=buffer.getvalue();archive.writestr(key,payload)
            metadata['arrays'][key]=dict(shape=list(value.shape),dtype=str(value.dtype),bytes=len(payload),
                sha256=persistence._sha(payload),data_sha256=persistence._sha(value.tobytes(order='C')))
    payload=stream.getvalue();(directory/'state.npz').write_bytes(payload)
    metadata['archive']=dict(name='state.npz',bytes=len(payload),sha256=persistence._sha(payload))
    metadata['identity']=identity({key:value for key,value in metadata.items() if key!='identity'})
    (directory/'metadata.json').write_bytes(canonical(metadata))


class HOnlyPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=make_model()

    def _saved(self,root,name='model'):
        path=Path(root)/name
        persistence.save_h_only(self.model,path)
        return path

    def _reject_before_factory(self,path):
        calls=[]
        def forbidden(base):
            calls.append(base)
            raise AssertionError('Corrupt state must not call a backbone factory')
        with self.assertRaises((ValueError,TypeError,KeyError)):
            persistence.load_h_only(path,backbone_factory=forbidden)
        self.assertEqual(calls,[])

    def test_roundtrip_new_H_exact_head_selected_only_restore_and_preserved_flags(self):
        slide=make_slide('saved_new_H','never_B',offset=.231)
        expected=self.model.predict_mean(slide)
        flags=tuple((name,p.requires_grad) for name,p in self.model.named_parameters())
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root)
            metadata=persistence.preflight_h_only(path)
            with mock.patch.object(torch.nn.Module,'load_state_dict',side_effect=AssertionError('Whole module restore forbidden')):
                restored,loaded=persistence.load_h_only(path,backbone_factory=backbone_factory)
            self.assertEqual(metadata,loaded)
            self.assertEqual(tuple((name,p.requires_grad) for name,p in restored.named_parameters()),flags)
            self.assertTrue(torch.equal(expected,restored.predict_mean(slide)))
            subset=restored.predict_mean(slide,support_ids=('s2','s0'),gene_ids=(restored.gene_ids[1],))
            self.assertTrue(torch.equal(subset,expected[[2,0]][:,[1]]))
            self.assertEqual(restored._frozen_cache[ id(slide) ][0],slide)
            self.assertEqual(restored.reference_encoder.architecture()['adapt_late'],False)
            self.assertFalse(any(p.requires_grad for p in restored.reference_encoder.parameters()))

    def test_fresh_process_constructs_genuinely_new_H_and_replays_saved_state(self):
        slide=make_slide('fresh_process_H','held_never_B',offset=.317)
        expected=self.model.predict_mean(slide)
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root);target=Path(root)/'fresh.npy'
            code='''import sys,numpy as np,torch
from response_fixture import backbone_factory,make_slide
from virtualst.native_response_v001.persistence import load_h_only
torch.set_num_threads(1)
model,metadata=load_h_only(sys.argv[1],backbone_factory=backbone_factory)
slide=make_slide('fresh_process_H','held_never_B',offset=.317)
np.save(sys.argv[2],model.predict_mean(slide).numpy(),allow_pickle=False)
assert model.reference_encoder.adapt_late is False
assert not any(p.requires_grad for p in model.reference_encoder.parameters())
print('FRESH_H_OK')
'''
            repo=Path(__file__).absolute().parents[2]
            environment=dict(os.environ)
            environment['PYTHONPATH']=os.pathsep.join((str(repo/'src'),str(repo/'tests/native_response_v001'),
                str(repo/'tests/native_query_v001'),environment.get('PYTHONPATH','')))
            result=subprocess.run([sys.executable,'-c',code,str(path),str(target)],
                cwd=str(repo),env=environment,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('FRESH_H_OK',result.stdout)
            self.assertTrue(np.array_equal(np.load(target,allow_pickle=False),expected.numpy()))

    def test_saved_inventory_contains_no_full_backbone_truth_teacher_or_query_cache(self):
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root);metadata=persistence.preflight_h_only(path)
            self.assertEqual({p.name for p in path.iterdir()},{'state.npz','metadata.json'})
            for name in metadata['arrays']:
                self.assertTrue(name.startswith(('head.','image.','prep.')))
                self.assertFalse(any(word in name for word in ('teacher','optimizer','local_views','context_views','cache','raw_counts')))
                if name.startswith('image.'):
                    self.assertTrue(name.startswith(('image.blocks.11.','image.norm.')))
                if name.startswith('prep.reference_selected.'):
                    self.assertTrue(name.startswith(('prep.reference_selected.blocks.11.','prep.reference_selected.norm.')))

    def test_corrupt_schema_duplicate_ID_array_shape_hash_and_extra_file_zero_factory(self):
        changes=(lambda m:m.update(schema='wrong'),
            lambda m:m['architecture']['gene_ids'].__setitem__(1,m['architecture']['gene_ids'][0]),
            lambda m:m['arrays']['head.alpha.npy'].update(shape=[1]),
            lambda m:m['archive'].update(sha256='0'*64))
        with tempfile.TemporaryDirectory() as root:
            for i,change in enumerate(changes):
                path=self._saved(root,'bad'+str(i));_rewrite_metadata(path,change)
                self._reject_before_factory(path)
            path=self._saved(root,'extra');(path/'undeclared.txt').write_text('extra')
            self._reject_before_factory(path)

    def test_complete_hash_consistent_invalid_axes_and_alpha_rejected_zero_factory(self):
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root,'axes')
            _replace_array(path,'prep.V.npy',lambda value:value*2)
            self._reject_before_factory(path)
            path=self._saved(root,'alpha')
            _replace_array(path,'head.alpha.npy',lambda value:np.asarray(1.5,dtype=np.float64))
            self._reject_before_factory(path)

    def test_archive_corruption_and_duplicate_JSON_keys_zero_factory(self):
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root,'archive')
            payload=bytearray((path/'state.npz').read_bytes());payload[40]^=1
            (path/'state.npz').write_bytes(payload)
            self._reject_before_factory(path)
            path=self._saved(root,'json')
            encoded=(path/'metadata.json').read_bytes()
            (path/'metadata.json').write_bytes(b'{"schema":"duplicate",'+encoded[1:])
            self._reject_before_factory(path)

    def test_source_drift_rejected_at_export_and_preflight_without_factories(self):
        altered=dict(self.model._source_snapshot)
        first=next(iter(altered));altered[first]=dict(altered[first],sha256='0'*64)
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root,'valid')
            with mock.patch.object(persistence,'source_pins',return_value=altered):
                self._reject_before_factory(path)
                failed=Path(root)/'drift_export'
                with self.assertRaises(ValueError):persistence.save_h_only(self.model,failed)
            self.assertTrue((failed/persistence.FAILURE_NAME).is_file())
            self._reject_before_factory(failed)

    def test_deadline_and_IO_failure_retain_named_unloadable_partial(self):
        with tempfile.TemporaryDirectory() as root:
            expired=Path(root)/'expired'
            with self.assertRaises(TimeoutError):
                persistence.save_h_only(self.model,expired,deadline=time.monotonic()-1)
            self.assertTrue((expired/persistence.FAILURE_NAME).is_file())
            self._reject_before_factory(expired)
            late=Path(root)/'late_metadata';original_deadline=persistence.deadline_check
            def expires_after_metadata(deadline):
                if (late/'metadata.json').exists():raise TimeoutError('Invented metadata fsync deadline')
                return original_deadline(deadline)
            with mock.patch.object(persistence,'deadline_check',side_effect=expires_after_metadata):
                with self.assertRaises(TimeoutError):persistence.save_h_only(self.model,late)
            self.assertTrue((late/'metadata.json').is_file())
            self.assertTrue((late/persistence.FAILURE_NAME).is_file())
            self._reject_before_factory(late)
            failed=Path(root)/'io';original_open=Path.open
            def failing_open(path,*args,**kwargs):
                if path==failed/'state.npz':raise OSError('Invented write failure')
                return original_open(path,*args,**kwargs)
            with mock.patch.object(Path,'open',new=failing_open):
                with self.assertRaises(OSError):persistence.save_h_only(self.model,failed)
            self.assertTrue((failed/persistence.FAILURE_NAME).is_file())
            self.assertFalse((failed/'metadata.json').exists())
            self._reject_before_factory(failed)

    def test_canonical_flag_drift_rejected_and_global_rng_preserved_by_load(self):
        with tempfile.TemporaryDirectory() as root:
            path=self._saved(root);before=torch.get_rng_state().clone()
            restored,_=persistence.load_h_only(path,backbone_factory=backbone_factory)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            restored.encoder.selected_parameters()[0].requires_grad_(False)
            with self.assertRaises(ValueError):persistence.save_h_only(restored,Path(root)/'flags')


if __name__=='__main__':unittest.main()
