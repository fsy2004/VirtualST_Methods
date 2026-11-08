"""Batched exact sufficient-statistic allocation for production-sized panels."""
import numpy as np


def allocate_counts_batched(s,W,theta,counts,observed,rng):
    q=s@W;N,K=q.shape;G=theta.shape[1]
    positive=observed & (counts>0)
    p=q[:,None,:]*theta.T[None,:,:]
    p/=p.sum(axis=-1,keepdims=True)
    allocated=np.zeros((N,G,K),dtype=np.int64)
    allocated[positive]=rng.multinomial(counts[positive].astype(np.int64),p[positive])
    n_rg=allocated.sum(axis=0).T;n_ir=allocated.sum(axis=1)
    p=s[:,None,:]*W.T[None,:,:];p/=p.sum(axis=-1,keepdims=True)
    active=n_ir>0
    native=np.zeros((N,K,W.shape[0]),dtype=np.int64)
    native[active]=rng.multinomial(n_ir[active],p[active])
    return n_rg,native.sum(axis=0).T
