"""Actual shuffled original-column call pattern; byte counts, not flaky timing."""
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from virtualst.native_response_optimized_v001.contracts import Limits,Ledger
from virtualst.native_response_optimized_v001.source import HCase,SourceSession,write_assay

class AssayAmplificationRegression(unittest.TestCase):
    def test_shuffled_original_axis_repeated_reads_are_bounded_by_owned_pass_snapshot(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);limits=Limits(row_block=4,gene_block=4);ledger=Ledger();n,g=8,128
            path=root/'H.png';Image.fromarray(np.zeros((32,32,3),dtype=np.uint8)).save(path)
            supports=tuple('s'+str(i) for i in range(n));genes=tuple('g'+str((i*37)%g).zfill(3) for i in range(g))
            h=HCase('original','p',supports,torch.tensor([[8.+i%4,8.+i//4] for i in range(n)],dtype=torch.float64),torch.zeros(n,dtype=torch.int64),path,4)
            Y=torch.arange(n*g,dtype=torch.float64).reshape(n,g);M=torch.ones(n,g,dtype=torch.bool);M[1,1]=False;Y[1,1]=float('nan')
            assay=write_assay(root/'original_assay',Y,M,supports,genes,limits,ledger)
            session=SourceSession({'original':h},{'original':assay},limits=limits,ledger=ledger)
            ordered=tuple(sorted(genes));lookup={x:i for i,x in enumerate(genes)}
            before=ledger.counts.get('assay_physical_read_bytes',0)
            with session.lease(('original',),include_assays=True):
                for repeat in range(2):
                    for r0 in range(0,n,4):
                        for c0 in range(0,g,4):
                            requested=ordered[c0:c0+4];y,m=session.assay_block('original',r0,r0+4,requested)
                            index=[lookup[x] for x in requested]
                            self.assertTrue(torch.equal(m,M[r0:r0+4,index]))
                            self.assertTrue(torch.allclose(y,Y[r0:r0+4,index],equal_nan=True))
            physical=ledger.counts['assay_physical_read_bytes']-before
            payload=Y.numel()*9
            self.assertLessEqual(physical,4*payload,dict(physical_bytes=physical,payload_bytes=payload,meaning='same source leaves must not be rehashed/reloaded for every fragmented gene'))

    def test_native_statistics_reuse_one_union_workspace_across_both_scans_and_cases(self):
        from test_model_preparation import native_columns_fixture,dense_reference_native_statistics
        from virtualst.native_response_optimized_v001.preparation import prepare_native
        with tempfile.TemporaryDirectory() as temp:
            session,bank,config,limits,ledger,deadline,truth=native_columns_fixture(temp)
            ids=('a','b','c');union=tuple(sorted({g for cid in ids for g in session.assays[cid].gene_ids}))
            expected=dense_reference_native_statistics(truth,ids,config,limits)
            shape=(min(limits.row_block,max(session.case(cid).n_supports for cid in ids)),len(union))
            allocations=[];original_full=torch.full
            def allocate(size,*args,**kwargs):
                result=original_full(size,*args,**kwargs)
                if tuple(size)==shape:allocations.append(result.untyped_storage().data_ptr())
                return result
            with patch('virtualst.native_response_optimized_v001.preparation.torch.full',side_effect=allocate):
                prep=prepare_native(session,bank,ids,config=config,limits=limits,ledger=ledger,deadline=deadline)
            self.assertEqual(len(allocations),1,'Prior row/case views must reuse a single admitted union workspace')
            self.assertEqual(ledger.counts['native_union_row_workspace_bytes_allocated'],9*shape[0]*shape[1])
            self.assertEqual(ledger.counts['native_union_row_workspace_peak_bytes'],9*shape[0]*shape[1])
            self.assertEqual(prep.gene_ids,expected['genes']);self.assertEqual(prep.patient_D,expected['D'])
            self.assertTrue(torch.equal(prep.initial_means,expected['initial_means']))
            self.assertTrue(torch.equal(prep.c_B,expected['c_B']))

if __name__=='__main__':unittest.main()
