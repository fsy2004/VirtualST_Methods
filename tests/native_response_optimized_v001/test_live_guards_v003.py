"""Invented hot-guard and before-return mutation contracts; ROOT-only execution."""
import os
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _fixtures import make_session
from virtualst.native_response_optimized_v001.source import _stat


class LiveGuardContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_direct_stat_snapshot_regular_missing_directory_and_symlink_domain(self):
        directory,session,stores,config,limits,ledger=make_session('guard_stat_v003')
        path=stores['b0'].directory/'counts.npy';value=os.stat(path,follow_symlinks=False)
        self.assertEqual(_stat(path),(value.st_size,value.st_mtime_ns,value.st_ctime_ns))
        for invalid in (directory,directory/'missing'):
            with self.assertRaises(ValueError):_stat(invalid)
        with patch('virtualst.native_response_optimized_v001.source.os.stat',
                   return_value=SimpleNamespace(st_mode=stat.S_IFLNK|0o777)):
            with self.assertRaises(ValueError):_stat(path)

    def test_cached_read_avoids_recanonicalization_and_still_pays_end_full_hashes(self):
        directory,session,stores,config,limits,ledger=make_session('guard_cached_v003')
        with session.lease(('b0',)):
            expected,expected_mask=session.assay_block('b0',0,2,('g0','g1'))
            physical=ledger.counts['assay_physical_read_bytes']
            with patch('virtualst.native_response_optimized_v001.source._regular',
                       side_effect=AssertionError('Canonical admission must not repeat per immutable cache hit')):
                actual,mask=session.assay_block('b0',0,2,('g0','g1'))
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            self.assertTrue(torch.equal(mask,expected_mask))
            self.assertEqual(ledger.counts['assay_physical_read_bytes'],physical)
            hashes_before_end=ledger.counts['full_hash_bytes']
        self.assertGreater(ledger.counts['full_hash_bytes'],hashes_before_end)
        self.assertEqual(ledger.counts['assay_leaf_cache_resident_bytes'],0)

    def test_original_mutation_during_cached_member_is_rejected_before_read_returns(self):
        directory,session,stores,config,limits,ledger=make_session('guard_original_mutation_v003')
        reader=stores['b0'];fired=[False]
        with self.assertRaises(ValueError):
            with session.lease(('b0',)):
                session.assay_block('b0',0,2,('g0','g1'))
                returns=ledger.counts['assay_read_returns'];real_get=reader._leaf_cache.get
                def mutate(key,loader):
                    result=real_get(key,loader)
                    if not fired[0]:
                        fired[0]=True
                        with (reader.directory/'counts.npy').open('r+b') as stream:
                            stream.seek(-8,2);stream.write(np.asarray([111.],dtype='<f8').tobytes())
                    return result
                with patch.object(reader._leaf_cache,'get',side_effect=mutate):
                    session.assay_block('b0',0,2,('g0','g1'))
        self.assertTrue(fired[0]);self.assertEqual(ledger.counts['assay_read_returns'],returns)
        self.assertEqual(ledger.counts['assay_leaf_cache_resident_bytes'],0)

    def test_warm_complete_original_and_panel_reads_use_two_outer_snapshot_guards(self):
        for kind in ('original','panel'):
            with self.subTest(kind=kind):
                directory,session,stores,config,limits,ledger=make_session('guard_two_'+kind+'_v004')
                with session.lease(('b0',)):
                    if kind=='panel':session.install_panel_cache(('b0',),('g0','g1'),directory/'panel')
                    session.assay_block('b0',0,2,('g0','g1'))
                    reader=stores['b0'] if kind=='original' else session._panel_caches['b0']
                    physical=ledger.counts['assay_physical_read_bytes']
                    with patch.object(reader,'_check_live',wraps=reader._check_live) as guards:
                        y,mask=reader.read(0,2,0,2)
                    self.assertEqual(ledger.counts['assay_physical_read_bytes'],physical)
                    self.assertEqual(guards.call_count,2,'An owned counts/mask return retains entry/end without redundant member guards')
                    self.assertEqual(y.shape,mask.shape);self.assertTrue(bool(torch.isfinite(y[mask]).all()))

    def test_panel_mutation_during_cached_member_is_rejected_before_read_returns(self):
        directory,session,stores,config,limits,ledger=make_session('guard_panel_mutation_v003')
        fired=[False]
        with self.assertRaises(ValueError):
            with session.lease(('b0',)):
                session.install_panel_cache(('b0',),('g0','g1'),directory/'panel')
                session.assay_block('b0',0,2,('g0','g1'));cache=session._panel_caches['b0']
                returns=ledger.counts['assay_read_returns'];real_get=cache._leaf_cache.get
                def mutate(key,loader):
                    result=real_get(key,loader)
                    if not fired[0]:
                        fired[0]=True
                        with (cache.directory/'observed.npy').open('r+b') as stream:
                            stream.seek(-1,2);stream.write(b'\x00')
                    return result
                with patch.object(cache._leaf_cache,'get',side_effect=mutate):
                    session.assay_block('b0',0,2,('g0','g1'))
        self.assertTrue(fired[0]);self.assertEqual(ledger.counts['assay_read_returns'],returns)
        self.assertEqual(ledger.counts['assay_leaf_cache_resident_bytes'],0)


if __name__=='__main__':unittest.main()
