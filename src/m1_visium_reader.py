"""Explicit stable-gene and barcode join for a caller-frozen CSC assay."""
import h5py
import numpy as np

def read_joined_counts(path,marker_identifiers,native_barcodes,*,expected_shape):
    names=np.asarray(native_barcodes).astype(str)
    if len(set(names))!=len(names):raise ValueError('Duplicate native barcode')
    with h5py.File(path,'r') as f:
        matrix=f['matrix'];identifiers=[s.decode() for s in matrix['features/id'][:]]
        features=[s.decode() for s in matrix['features/feature_type'][:]]
        source_names=[s.decode() for s in matrix['barcodes'][:]]
        if tuple(matrix['shape'][:])!=tuple(expected_shape) or len(names)!=expected_shape[1] or set(source_names)!=set(names) or len(set(source_names))!=len(source_names) or len(set(identifiers))!=len(identifiers) or any(t!='Gene Expression' for t in features):raise ValueError('Frozen feature/support contract changed')
        if len(set(marker_identifiers))!=2:raise ValueError('Exactly two distinct stable marker IDs required')
        marker_rows={identifiers.index(s) for s in marker_identifiers}
        data=matrix['data'][:];indices=matrix['indices'][:];indptr=matrix['indptr'][:]
        if np.any(data<0) or not np.issubdtype(data.dtype,np.integer):raise ValueError('Invalid source integer counts')
        if len(indptr)!=expected_shape[1]+1 or indptr[0]!=0 or indptr[-1]!=len(data) or len(indices)!=len(data) or np.any(np.diff(indptr.astype(np.int64))<0) or np.any(indices<0) or np.any(indices>=expected_shape[0]):raise ValueError('Invalid source CSC structure')
        c=np.empty(len(source_names),dtype=np.int64);l=np.empty(len(source_names),dtype=np.int64)
        for column in range(len(source_names)):
            begin,end=indptr[column:column+2];values=data[begin:end];rows=indices[begin:end]
            l[column]=values.sum(dtype=np.int64)
            c[column]=values[np.isin(rows,list(marker_rows))].sum(dtype=np.int64)
    lookup={name:i for i,name in enumerate(source_names)};join=np.array([lookup[s] for s in names])
    return c[join],l[join]
