"""H&E-pathology-defined inward relative-depth gradient; no RNA inputs.

Shortest paths run on the full invasive-tumor native cardinal graph.
Unanchored tumor components remain audited but have undefined depth/weight0.
Depth divides by the largest anchored H&E depth BEFORE count values.
Count-ID presence defines measured support; no RNA-dependent deletion.
"""
from collections import deque
import numpy as np


def tumor_distance_operator(geometry):
    labels=np.asarray(geometry['compartments'])
    present=np.asarray(geometry['count_row_present'],dtype=bool)
    n=len(labels)
    if present.shape!=(n,) or n<1:
        raise ValueError('Matching nonempty label and count-ID metadata required')
    edges=np.asarray(geometry['cardinal_edges'])
    if edges.ndim!=2 or edges.shape[1]!=2 or not np.issubdtype(edges.dtype,np.integer):
        raise ValueError('Integer native cardinal edges required')
    if edges.size and (edges.min()<0 or edges.max()>=n):
        raise ValueError('Edge index outside native support')
    tumor=labels=='invasive cancer';stroma=labels=='connective tissue'
    neighbors=[[] for _ in range(n)];seeds=set()
    for i,j in edges:
        if i==j:raise ValueError('No self edge')
        if tumor[i] and tumor[j]:neighbors[i].append(j);neighbors[j].append(i)
        if tumor[i] and stroma[j]:seeds.add(int(i))
        if tumor[j] and stroma[i]:seeds.add(int(j))
    depth=np.full(n,-1,dtype=np.int64)
    queue=deque(sorted(seeds))
    for i in seeds:depth[i]=0
    while queue:
        i=queue.popleft()
        for j in neighbors[i]:
            if depth[j]<0:depth[j]=depth[i]+1;queue.append(j)
    anchored=tumor&(depth>=0);measured=anchored&present
    dmax=int(depth[anchored].max()) if np.any(anchored) else 0
    relative=np.full(n,np.nan)
    if dmax>0:relative[anchored]=depth[anchored]/dmax
    elif np.any(anchored):relative[anchored]=0.
    reason=None
    if not seeds:reason='no_tumor_connective_anchor'
    elif not np.any((depth==0)&measured):reason='no_measured_anchor'
    elif not np.any((depth>0)&measured):reason='no_measured_interior'
    operator=None
    if reason is None:
        centered=relative[measured]-relative[measured].mean()
        ss=float(centered@centered)
        if ss<=0:reason='zero_measured_depth_variation'
        else:
            operator=np.zeros(n)
            operator[measured]=centered/ss
    audit={'geometry_available':operator is not None,'unavailable_reason':reason,
           'anchor_nodes':sorted(seeds),'anchored_tumor_nodes':int(anchored.sum()),
           'measured_anchored_tumor_nodes':int(measured.sum()),
           'unanchored_tumor_nodes':np.flatnonzero(tumor&~anchored).tolist(),
           'missing_count_anchored_nodes':np.flatnonzero(anchored&~present).tolist(),
           'max_native_graph_depth':dmax,'physical_distance_claim':False}
    return {'operator':operator,'native_graph_depth':depth,
            'relative_depth':relative,'measured_support':measured,'audit':audit}
