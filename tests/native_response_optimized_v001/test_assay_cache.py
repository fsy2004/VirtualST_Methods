"""D293 invented native-axis/cache contracts; ROOT executes after ALLSTOP."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from virtualst.native_response_optimized_v001.contracts import Limits,Ledger,canonical,stable_id
from virtualst.native_response_optimized_v001.source import HCase,SourceSession,write_assay
from virtualst.native_response_optimized_v001.assay_cache import PanelCache,VerifiedLeafLRU,PANEL_SCHEMA


class AssayCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.ledger=Ledger()
        self.limits=Limits(row_block=2,gene_block=2,max_assay_leaf_cache_bytes=131072)
    def fixture(self,name='a',genes=('z','a','q','b','r','c','s','d'),rows=4):
        path=self.root/(name+'.png');Image.fromarray(np.full((12,12,3),len(name),dtype=np.uint8),'RGB').save(path)
        support=tuple('s'+str(i) for i in range(rows));centers=torch.arange(rows*2,dtype=torch.float64).reshape(rows,2)%10
        case=HCase(name,'p_'+name,support,centers,torch.zeros(rows,dtype=torch.int64),path,4)
        y=torch.arange(rows*len(genes),dtype=torch.float64).reshape(rows,len(genes));y[1,1]=float('nan')
        original=write_assay(self.root/('original_'+name),y,~torch.isnan(y),support,genes,self.limits,self.ledger)
        session=SourceSession([case],{name:original},limits=self.limits,ledger=self.ledger)
        return case,original,session,y
    def test_leaf_hits_use_immutable_bytes_and_owned_returned_arrays(self):
        case,original,session,y=self.fixture()
        with session.lease(('a',)):
            first,_=original.read(0,2,0,2);physical=self.ledger.counts['assay_physical_read_bytes']
            first[0,0]=999.
            second,_=original.read(0,2,0,2)
            self.assertEqual(float(second[0,0]),0.)
            self.assertEqual(self.ledger.counts['assay_physical_read_bytes'],physical)
            self.assertTrue(all(type(v) is bytes for v in original._leaf_cache._data.values()))
            self.assertGreater(self.ledger.counts['assay_leaf_cache_hits'],0)
        self.assertEqual(original.leaf_cache_info['resident_bytes'],0)
    def test_nested_pass_preserves_outer_snapshot_then_clears_on_exit(self):
        case,original,session,y=self.fixture()
        with session.lease(('a',)):
            original.read(0,2,0,2);payload=original.leaf_cache_info['resident_bytes'];physical=self.ledger.counts['assay_physical_read_bytes']
            with session.lease(('a',)):
                self.assertEqual(original.leaf_cache_info['depth'],2);original.read(0,2,0,2)
            self.assertEqual(original.leaf_cache_info['resident_bytes'],payload)
            self.assertEqual(self.ledger.counts['assay_physical_read_bytes'],physical)
        self.assertEqual(self.ledger.counts['assay_leaf_cache_resident_bytes'],0)
    def test_uncached_reads_outside_controlled_pass_still_authenticate(self):
        _,original,_,_=self.fixture();original.read(0,1,0,1);first=self.ledger.counts['assay_physical_read_bytes']
        original.read(0,1,0,1)
        self.assertEqual(self.ledger.counts['assay_physical_read_bytes'],2*first)
        self.assertFalse(original.leaf_cache_info['active'])
    def test_original_blocks_native_order_explicit_missing_and_escaped_generator(self):
        _,original,session,y=self.fixture()
        with session.lease(('a',)):
            blocks=list(session.original_blocks('a',gene_ids=('s','z','missing','a')))
            first=[g for r0,r1,genes,Y,M in blocks if r0==0 for g in genes]
            self.assertEqual(first,['z','a','s']);self.assertNotIn('missing',first)
            for r0,r1,genes,Y,M in blocks:
                indices=[original.gene_ids.index(g) for g in genes]
                torch.testing.assert_close(Y,y[r0:r1,indices],equal_nan=True)
            escaped=session.original_blocks('a');next(escaped)
        with self.assertRaisesRegex(ValueError,'pass'):next(escaped)
    def test_panel_cache_reordered_set_missing_and_original_authority_preserved(self):
        case,original,session,y=self.fixture();identity=original.identity
        with session.lease(('a',)):
            receipt=session.install_panel_cache(('a',),('q','absent','z'),self.root/'panels')
            cache=session._panel_caches['a'];self.assertEqual(cache.metadata['schema'],PANEL_SCHEMA)
            self.assertIs(session.assays['a'],original);self.assertEqual(original.identity,identity)
            self.assertEqual(cache.gene_ids,('absent','q','z'))
            left,lmask=session.assay_block('a',0,2,('q','z'));right,rmask=session.assay_block('a',0,2,('z','q'))
            torch.testing.assert_close(left[:,[1,0]],right);self.assertTrue(bool(lmask.all() and rmask.all()))
            missing,mask=session.assay_block('a',0,2,('absent','z'))
            self.assertTrue(bool(torch.isnan(missing[:,0]).all()));self.assertFalse(bool(mask[:,0].any()))
            again=session.install_panel_cache(('a',),('z','q','absent'),self.root/'panels')
            self.assertEqual(receipt,again)
            # Even an installed panel cannot invent original gene presence.
            genes=[g for r0,r1,gs,Y,M in session.original_blocks('a',gene_ids=('absent','q','z')) if r0==0 for g in gs]
            self.assertEqual(genes,['z','q'])
        view=session.H_only();self.assertFalse(hasattr(view,'_panel_caches'));self.assertFalse(hasattr(view,'assays'))
        self.assertEqual(session.assay_resource_policy['maximum_total_readers'],2)
    def test_original_mutation_invalidates_warm_raw_and_panel_caches(self):
        _,original,session,_=self.fixture()
        with self.assertRaises(ValueError):
            with session.lease(('a',)):
                session.install_panel_cache(('a',),('q','z'),self.root/'panels')
                session.assay_block('a',0,1,('q','z'))
                with (original.directory/'counts.npy').open('r+b') as stream:
                    stream.seek(-8,2);stream.write(np.asarray([111.],dtype='<f8').tobytes())
                session.assay_block('a',0,1,('q','z'))
        self.assertEqual(self.ledger.counts['assay_leaf_cache_resident_bytes'],0)
    def test_panel_mutation_and_wrong_ancestry_reject(self):
        case,original,session,_=self.fixture()
        with self.assertRaises(ValueError):
            with session.lease(('a',)):
                session.install_panel_cache(('a',),('q','z'),self.root/'panels');cache=session._panel_caches['a']
                # A forged self-consistent metadata digest cannot relabel raw ancestry.
                meta=cache.metadata;meta['original_assay_identity']='0'*64
                meta['identity']=stable_id({k:v for k,v in meta.items() if k!='identity'})
                (cache.directory/'panel.json').write_bytes(canonical(meta))
                with self.assertRaisesRegex(ValueError,'ancestry'):
                    PanelCache(cache.directory,original,case_id='a',H_identity=case.identity,limits=self.limits,ledger=self.ledger)
                # Outer end-hash rejects this changed invented cache too.
        with self.assertRaises(ValueError):cache.validate()
    def test_quota_eviction_bound_and_more_than8MiB_reject(self):
        with self.assertRaisesRegex(ValueError,'8MiB'):VerifiedLeafLRU(8*1024*1024+1,self.ledger)
        with self.assertRaises(ValueError):replace(self.limits,max_assay_leaf_cache_bytes=8*1024*1024+1)
        cache=VerifiedLeafLRU(8,self.ledger);cache.activate('invented_verified_snapshot')
        self.assertEqual(cache.get('a',lambda:b'123456'),b'123456')
        cache.get('b',lambda:b'abcdef')
        self.assertEqual(cache.resident_bytes,6);self.assertEqual(cache.peak_bytes,6)
        self.assertEqual(self.ledger.counts['assay_leaf_cache_evictions'],1);cache.deactivate()
        self.assertEqual(cache.resident_bytes,0)
    def test_deep_learner_target_cache_path_supports_build_read_and_disk_reuse(self):
        case,original,session,y=self.fixture()
        directory=self.root/('cache_'+90*'a')/(90*'b')
        self.assertGreater(len(str(directory/('0'*64)/'observed.npy')),260)
        def cleanup_deep_fixture():
            target=directory.parent.resolve()
            if target.parent!=self.root.resolve() or target.name!='cache_'+90*'a':
                raise ValueError('Deep cleanup must stay within this owned invented fixture')
            path='\\\\?\\'+str(target) if os.name=='nt' else str(target)
            if Path(path).exists():shutil.rmtree(path)
        self.addCleanup(cleanup_deep_fixture)
        with session.lease(('a',)):
            identities=session.install_panel_cache(('a',),('q','z'),directory)
            values,mask=session.assay_block('a',0,2,('q','z'))
            torch.testing.assert_close(values,y[:2,[2,0]],equal_nan=True)
            self.assertTrue(bool(mask.all()))
        fresh=SourceSession([case],{'a':original},limits=self.limits,ledger=self.ledger)
        with fresh.lease(('a',)):
            self.assertEqual(fresh.install_panel_cache(('a',),('z','q'),directory),identities)
            reused,_=fresh.assay_block('a',0,2,('q','z'))
            torch.testing.assert_close(reused,values,atol=0,rtol=0)
    def test_fragmented_original_requests_read_each_small_payload_once_per_pass(self):
        genes=tuple('g'+str((i*37)%128) for i in range(128))
        case,original,session,y=self.fixture(genes=genes,rows=8)
        payload=9*y.numel();before=self.ledger.counts.get('assay_physical_read_bytes',0)
        with session.lease(('a',)):
            for repeat in range(3):
                for r0 in range(0,8,2):
                    for g0 in range(0,128,2):session.assay_block('a',r0,r0+2,tuple(sorted(genes))[g0:g0+2])
        physical=self.ledger.counts['assay_physical_read_bytes']-before
        self.assertEqual(physical,payload)


if __name__=='__main__':unittest.main()
