"""Augmented direct-report control; a transparent statistical adaptation.

It sees the full lawful shift bank and prior, fitting native counts, and every
registered fitting query. It is not a reproduction of published SPARC scores.
All feature scaling and ridge fitting are fit-only. No deployment RNA input.
"""
from __future__ import annotations
import numpy as np

def report_features(features, prior, operators):
    x=np.asarray(features,float);rho=np.asarray(prior,float);a=np.asarray(operators,float)
    if x.ndim!=4 or rho.shape!=x.shape[:2] or a.shape[0]!=len(x) or a.shape[-1]!=x.shape[2]:
        raise ValueError('P,K,N,D / P,K / P,Q,N required')
    if not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isfinite(rho).all() or np.any(rho<0) or not np.allclose(rho.sum(1),1):
        raise ValueError('finite H&E and probability prior required')
    # Full-bank features retain order; a prior-weighted bank mean is extra lawful
    # context shared with every query, not a molecular target feature.
    flat=x.transpose(0,2,1,3).reshape(len(x),x.shape[2],-1)
    meanbank=np.einsum('pk,pknd->pnd',rho,x)
    phi=np.concatenate([flat,flat**2,meanbank],axis=-1)
    weighted=np.einsum('pqn,pnf->pqf',a,phi)
    global_=phi.mean(axis=1)
    ng=a.shape[1]
    g=np.repeat(global_[:,None,:],ng,axis=1)
    # Operator pattern remains declared. Query-specific coefficients and global
    # interactions make this a serious direct rival rather than forced field ridge.
    q=np.broadcast_to(np.eye(ng)[None,:,:],(len(x),ng,ng))
    z=np.concatenate([weighted,g,q,weighted[:,:,:min(8,weighted.shape[-1])]*g[:,:,:min(8,g.shape[-1])]],axis=-1)
    return np.concatenate([z, np.einsum('pqf,pqj->pqfj',z,q).reshape(len(x),ng,-1)],axis=-1)

class DirectReports:
    def __init__(self,ridge=0.01):
        self.ridge=float(ridge)
        if not np.isfinite(self.ridge) or self.ridge<0: raise ValueError('ridge must be finite and nonnegative')
    def fit(self,features,prior,operators,counts,totals):
        c=np.asarray(counts,float);n=np.asarray(totals,float)
        if c.ndim!=2 or c.shape!=n.shape or c.shape!=(np.shape(features)[0],np.shape(features)[2]) or not np.isfinite(c).all() or not np.isfinite(n).all() or np.any(n<=0) or np.any(c<0) or np.any(c>n) or np.any(c!=np.floor(c)) or np.any(n!=np.floor(n)):
            raise ValueError('valid fitting count observations required')
        target=np.einsum('pqn,pn->pq',operators,c/n)
        z=report_features(features,prior,operators);self.q=z.shape[1]
        v=z.reshape(-1,z.shape[-1]);t=target.reshape(-1)
        self.mean=v.mean(0);self.scale=v.std(0);self.scale[self.scale<1e-10]=1
        design=np.column_stack([np.ones(len(v)),(v-self.mean)/self.scale])
        penalty=np.eye(design.shape[1])*self.ridge;penalty[0,0]=0
        # Ridge objective mean report squared error + lambda ||nonintercept||².
        self.coef=np.linalg.lstsq(design.T@design/len(t)+penalty,design.T@t/len(t),rcond=1e-10)[0]
        return self
    def predict(self,features,prior,operators):
        z=report_features(features,prior,operators)
        if z.shape[1]!=self.q: raise ValueError('frozen query-family contract required')
        v=z.reshape(-1,z.shape[-1]);d=np.column_stack([np.ones(len(v)),(v-self.mean)/self.scale])
        return (d@self.coef).reshape(len(z),self.q)
