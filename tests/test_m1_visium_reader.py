"""Constructed file fixture tests row identity and explicit barcode permutation."""
from pathlib import Path
import tempfile,unittest
import h5py,numpy as np
from src.m1_visium_reader import read_joined_counts

class ReaderTests(unittest.TestCase):
    def test_stable_marker_rows_full_catalog_total_and_barcode_join(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'constructed.h5'
            with h5py.File(path,'w') as f:
                g=f.create_group('matrix');g['shape']=[3,4]
                g['barcodes']=np.array(['A','B','C','D'],dtype='S')
                g['features/id']=np.array(['BACKGROUND','CD3D_STABLE','TRAC_STABLE'],dtype='S')
                g['features/feature_type']=np.array(['Gene Expression']*3,dtype='S')
                g['data']=np.array([2,8,3,7,4,6,5,15],dtype=np.int32)
                g['indices']=np.array([0,2,1,2,0,1,0,2],dtype=np.int32)
                g['indptr']=[0,2,4,6,8]
            c,l=read_joined_counts(path,['TRAC_STABLE','CD3D_STABLE'],['D','B','A','C'],expected_shape=(3,4))
            np.testing.assert_array_equal(c,[15,10,8,6]);np.testing.assert_array_equal(l,[20,10,10,10])
            with self.assertRaises(ValueError):read_joined_counts(path,['CD3D_STABLE','TRAC_STABLE'],['D','B','A','MISSING'],expected_shape=(3,4))
            with self.assertRaises(ValueError):read_joined_counts(path,['CD3D_STABLE','TRAC_STABLE'],['D','B','A','A'],expected_shape=(3,4))

if __name__=='__main__':unittest.main()
