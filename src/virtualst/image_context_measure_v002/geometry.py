"""Bounded distance rows; complete scene and component-aware fixed graph."""
import torch
from .contracts import Graph

def build_graph(centers,components,support_ids,k=8):
    n=len(support_ids)
    if centers.dtype!=torch.float64 or centers.requires_grad or components.dtype!=torch.int64 or components.device.type!='cpu': raise ValueError('Fixed native geometry dtype/device')
    if centers.shape!=(n,2) or components.shape!=(n,) or centers.device.type!='cpu' or not bool(torch.isfinite(centers).all()) or len(set(support_ids))!=n or type(k)!=int or k<1: raise ValueError('Geometry')
    k=min(k,n); indices=torch.empty((n,k),dtype=torch.int64); weights=torch.zeros((n,k),dtype=torch.float64)
    for row in range(n):
        d=((centers-centers[row])**2).sum(1)
        candidates=[j for j in range(n) if components[j]==components[row]]
        chosen=sorted(candidates,key=lambda j:(float(d[j]),support_ids[j]))[:k]
        indices[row].fill_(row); indices[row,:len(chosen)]=torch.tensor(chosen)
        weights[row,:len(chosen)]=1./len(chosen)
    return Graph(indices,weights).validate(n)

