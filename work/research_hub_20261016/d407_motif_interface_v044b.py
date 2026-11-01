"""Finite H-only motif/interface ridge. Construction prototype, not a released study.

No import-time data access. Tokens are streamed by site through frozen H APIs.
All fitted transforms are rebuilt within each source-LOO fitting boundary.
"""
import hashlib
import time
import numpy as np
from work.research_hub_20261016 import d407_count_native_v043g as G

H=G.H
E=G.E
require=E.require
SCHEMA='d407.motif_interface.v044b'
MODES=('full_routed','abundance_context_routed','full_pooled','abundance_context_pooled')
LAMBDAS=(1e-4,1e-3,1e-2)
EPSILON=1e-6
SCALE_FLOOR=1e-3


class FitIncomplete(RuntimeError):
    pass


def array_sha(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(str((a.shape,a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _ordered(fields):
    """Stable patient/site order, independent of input collection order."""
    out=[]
    for f in sorted(fields,key=lambda f:str(f['case'])):
        require(isinstance(f['case'],str) and all(isinstance(s,str) for s in f['ids']),'stable string patient/site IDs')
        require(len(f['rows'])>0 and len(f['rows'])==len(f['ids']),'nonempty source rows/IDs')
        require(len(set(f['ids']))==len(f['ids']),'unique source site IDs')
        for sid,row in sorted(zip(f['ids'],f['rows']),key=lambda q:str(q[0])):
            out.append((str(f['case']),str(sid),int(row),1/(len(fields)*len(f['rows']))))
    return out


def _patches(bank,row,projection):
    t=np.asarray(bank.data['tokens'][row],float)
    w=np.asarray(bank.data['weights'][row],float)
    require(t.ndim==3 and t.shape[0]==2 and t.shape[2]==projection.shape[0] and np.isfinite(t).all(),'finite two-role token tensor')
    n=t.shape[1]-1;side=int(np.sqrt(n))
    require(n>0 and side*side==n and w.shape==(n,) and np.isfinite(w).all() and (w>=0).all() and w.sum()>0,'square row-major patch grid and local weights')
    return t[:,1:]@projection,(w/w.sum(),np.full(n,1/n)),side


def _stream(bank,fields,projection,mean=None,scale=None,active=None):
    for case,sid,row,mass in _ordered(fields):
        z,weights,_=_patches(bank,row,projection)
        if mean is not None:z=(z-mean)/scale*active
        for role in range(2):
            yield z[role],mass*.5*weights[role],(case,sid,role)


def _token_scaler(bank,fields,projection):
    mean=np.zeros(32);second=np.zeros(32)
    for z,mass,_ in _stream(bank,fields,projection):
        mean+=mass@z;second+=mass@(z*z)
    variance=np.maximum(second-mean*mean,0)
    # Numerical equality detection avoids spurious variance from cancellation.
    minimum=np.full(32,np.inf);maximum=np.full(32,-np.inf)
    for z,w,_ in _stream(bank,fields,projection):
        z=z[w>0];minimum=np.minimum(minimum,z.min(0));maximum=np.maximum(maximum,z.max(0))
    active=(maximum>minimum)&(variance>0)
    return mean,np.maximum(np.sqrt(variance),SCALE_FLOOR),active


def _distances(z,c):
    return np.maximum(((z[:,None,:]-c[None,:,:])**2).sum(2),0)


def _centers(bank,fields,projection,mean,scale,active):
    def batches():return _stream(bank,fields,projection,mean,scale,active)
    first_batch=next(batches());first=first_batch[0][np.flatnonzero(first_batch[1]>0)[0]].copy();centers=[first]
    for _ in range(3):
        best=-1.;chosen=None
        for z,w,_ in batches():
            z=z[w>0];d=_distances(z,np.asarray(centers)).min(1)
            index=int(np.argmax(d))
            if float(d[index])>best:best=float(d[index]);chosen=z[index].copy()
        if best<=0:break
        centers.append(chosen)
    c=np.asarray(centers)
    for _ in range(20):
        sums=np.zeros_like(c);mass=np.zeros(len(c))
        for z,w,_ in batches():
            labels=_distances(z,c).argmin(1)
            np.add.at(sums,labels,w[:,None]*z);np.add.at(mass,labels,w)
        present=mass>0;c[present]=sums[present]/mass[present,None]
    # Lloyd can make initially distinct centers coincide. Collapse exact duplicates
    # in inherited deterministic order; feature/head dimension follows actual K.
    distinct=[]
    for center in c:
        if not any(np.array_equal(center,v) for v in distinct):distinct.append(center.copy())
    c=np.asarray(distinct)
    distances=[]
    for z,w,_ in batches():
        z=z[w>0];d=np.sqrt(_distances(z,c).min(1));distances.append(d[d>0])
    positive=np.concatenate(distances)
    bandwidth=float(np.median(positive)) if len(positive) else 1.
    bandwidth=max(bandwidth,SCALE_FLOOR)
    require(np.isfinite(bandwidth) and bandwidth>0,'finite motif temperature')
    return c,bandwidth


def _assign(z,centers,bandwidth):
    logits=-_distances(z,centers)/(2*bandwidth**2)
    logits-=logits.max(1,keepdims=True)
    t=np.exp(logits);return t/t.sum(1,keepdims=True)


def raw_basis(bank,rows,a):
    """[1, local K, context K, upper-triangular interface, local*context]."""
    centers=a['centers'];k=len(centers);out=[]
    for row in rows:
        z,weights,side=_patches(bank,int(row),a['projection'])
        z=(z-a['token_mean'])/a['token_scale']*a['token_active']
        local=_assign(z[0],centers,float(a['bandwidth']))
        context=_assign(z[1],centers,float(a['bandwidth']))
        l=weights[0]@local;c=weights[1]@context
        i,j=H.edges(side)
        require(len(i)>0,'grid must have an interface edge')
        ew=np.sqrt(weights[0][i]*weights[0][j]);ew=ew/ew.sum() if ew.sum()>0 else np.full(len(i),1/len(i))
        cross=np.einsum('e,ek,el->kl',ew,local[i],local[j]);interface=(cross+cross.T)/2
        out.append(np.concatenate(([1.],l,c,interface[np.triu_indices(k)],np.outer(l,c).ravel())))
    return np.asarray(out).reshape(len(rows),1+2*k+k*(k+1)//2+k*k)


def _xnormalize(x,fields):
    mass=np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields])
    mean=mass@x;variance=np.maximum(mass@(x*x)-mean*mean,0)
    active=np.ptp(x,axis=0)>0;mean[0]=0.;active[0]=True
    scale=np.maximum(np.sqrt(variance),SCALE_FLOOR);scale[0]=1.
    return mean,scale,active


def normalized_basis(bank,rows,a):
    x=raw_basis(bank,rows,a)[:,a['columns']]
    return (x-a['x_mean'])/a['x_scale']*a['x_active']


def _radii(anchors,offsets):
    result=[]
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        x=anchors[lo:hi,1:]
        if len(x)<=1:result.append(1.);continue
        d=_distances(x,x);d[d<=0]=np.inf
        nearest=np.sqrt(d.min(1));positive=nearest[(nearest>0)&np.isfinite(nearest)]
        result.append(max(float(np.median(positive)),SCALE_FLOOR) if len(positive) else 1.)
    return np.asarray(result)


def support_weights(x,a):
    """Stable smooth soft-min support and epsilon fallback, no query fitting."""
    logs=[]
    for p,(lo,hi) in enumerate(zip(a['source_offsets'][:-1],a['source_offsets'][1:])):
        d=_distances(x[:,1:],a['source_anchors'][lo:hi,1:]);q=-d/a['radii'][p]**2
        maximum=q.max(1);logmean=np.full(len(x),-np.inf);finite=np.isfinite(maximum)
        logmean[finite]=maximum[finite]+np.log(np.exp(q[finite]-maximum[finite,None]).mean(1))
        logs.append(.5*logmean)
    logits=np.column_stack([np.full(len(x),np.log(EPSILON))]+logs)
    logits-=logits.max(1,keepdims=True);weights=np.exp(logits)
    return weights/weights.sum(1,keepdims=True)


def expanded_design(x,a,mode):
    if mode.endswith('_pooled'):return x,np.zeros(len(x))
    gate=support_weights(x,a)
    return np.concatenate([gate[:,p,None]*x for p in range(1,gate.shape[1])],axis=1),gate[:,0]


def _preprocess(bank,fields,mode):
    dim=bank.data['tokens'].shape[-1]
    projection=np.random.default_rng(405).choice([-1.,1.],size=(dim,32))/np.sqrt(dim)
    mean,scale,active=_token_scaler(bank,fields,projection)
    centers,bandwidth=_centers(bank,fields,projection,mean,scale,active)
    a=dict(projection=projection,token_mean=mean,token_scale=scale,token_active=active,
           centers=centers,bandwidth=np.asarray(bandwidth))
    rows=[row for f in fields for row in f['rows']];x=raw_basis(bank,rows,a)
    a['columns']=np.arange(1+2*len(centers) if mode.startswith('abundance_context_') else x.shape[1])
    x=x[:,a['columns']]
    a['x_mean'],a['x_scale'],a['x_active']=_xnormalize(x,fields)
    x=(x-a['x_mean'])/a['x_scale']*a['x_active']
    a['source_anchors']=x.copy();a['source_offsets']=np.cumsum([0]+[len(f['rows']) for f in fields])
    a['radii']=_radii(x,a['source_offsets'])
    return a,x


def solve_head(design,fallback,y,w,lam,branches,basis_dimension):
    """Exact masked native MSE + (lambda/branches)||Delta||^2."""
    total=w.sum(0);b0=np.zeros(y.shape[1]);np.divide((w*y).sum(0),total,out=b0,where=total>0)
    penalty=lam/branches;B=np.zeros((design.shape[1],y.shape[1]));maximum_residual=0.
    for g in range(y.shape[1]):
        A=design.T@(w[:,g,None]*design)+penalty*np.eye(design.shape[1])
        rhs=design.T@(w[:,g]*(y[:,g]-b0[g]))
        chol=np.linalg.cholesky(A);beta=np.linalg.solve(chol.T,np.linalg.solve(chol,rhs))
        residual=float(np.linalg.norm(A@beta-rhs)/max(1.,np.linalg.norm(rhs)))
        if not np.isfinite(beta).all() or residual>1e-10:raise FitIncomplete('SPD residual exceeds 1e-10')
        B[:,g]=beta;maximum_residual=max(maximum_residual,residual)
    prediction=b0+design@B
    native_loss=float((w*(prediction-y)**2).sum());penalty_loss=float(penalty*(B*B).sum())
    return B,b0,dict(status='QUALIFIED',maximum_spd_residual=maximum_residual,native_loss_unclipped=native_loss,
                     ridge_penalty=penalty_loss,objective=native_loss+penalty_loss,unsupported_genes=np.flatnonzero(total==0).tolist())


def _fit_fixed(bank,fields,mode,lam):
    a,x=_preprocess(bank,fields,mode);design,fallback=expanded_design(x,a,mode)
    y,w=E.native(fields);branches=1 if mode.endswith('_pooled') else len(fields)
    B,b0,report=solve_head(design,fallback,y,w,lam,branches,x.shape[1])
    a.update(Delta=B,b0=b0,supported=np.asarray([g not in report['unsupported_genes'] for g in range(y.shape[1])],bool))
    return a,dict(report,effective_motifs=len(a['centers']),raw_basis_dimension=1+2*len(a['centers'])+len(a['centers'])*(len(a['centers'])+1)//2+len(a['centers'])**2,
                  basis_dimension=x.shape[1],head_dimension=design.shape[1],source_cases=[f['case'] for f in fields],lambda_value=lam)


def _predict_rows(bank,rows,a,mode):
    x=normalized_basis(bank,rows,a);design,fallback=expanded_design(x,a,mode)
    result=np.maximum(0.,a['b0']+design@a['Delta'])
    require(np.isfinite(result).all(),'finite native motif prediction')
    return result


def fit(fields,config):
    """Nested source-LOO selection (3 lambdas), final all-source refit."""
    start=time.monotonic();mode=config.get('mode','full_routed')
    require(mode in MODES and len(fields)>=1,'declared motif mode and >=1 distinct fitting sources')
    require(config.get('seed',405)==405,'fixed independent projection seed405')
    panel=list(config['panel']);require(len(set(panel))==len(panel),'unique ordered panel')
    require(all(np.shape(f['y'])==(len(f['rows']),len(panel)) for f in fields),'source target/panel shape')
    bank,_=H.rows(fields);records=[]
    # Each inner model rebuilds ALL H transforms, even across lambda values.
    for lam in (LAMBDAS if len(fields)>1 else ()):
        losses=[];folds=[]
        for held in range(len(fields)):
            train=[f for j,f in enumerate(fields) if j!=held]
            a,report=_fit_fixed(bank,train,mode,lam)
            q=fields[held];prediction=_predict_rows(bank,q['rows'],a,mode)
            target,weight=E.native([q]);risk=float((weight*(prediction-target)**2).sum())
            losses.append(risk)
            folds.append(dict(held_case=q['case'],training_cases=report['source_cases'],native_mse=risk,
                              maximum_spd_residual=report['maximum_spd_residual'],effective_motifs=report['effective_motifs'],
                              preprocessing_sha256={k:array_sha(a[k]) for k in ('projection','token_mean','token_scale','centers','x_mean','x_scale','source_anchors')}))
        records.append(dict(lambda_value=lam,native_patient_mean_risk=float(np.mean(losses)),folds=folds))
    selected=min(records,key=lambda r:(r['native_patient_mean_risk'],-r['lambda_value']))['lambda_value'] if records else 1e-3
    a,report=_fit_fixed(bank,fields,mode,selected)
    meta=dict(schema=SCHEMA,mode=mode,bank=str(bank.path),bank_sha256=H.sha(bank.path),panel=panel,
              source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],
              seed=405,lambda_value=selected,epsilon=EPSILON,scale_floor=SCALE_FLOOR,
              representation='joint_projected_patch_motifs_local_context_symmetric_interfaces_outer_product',
              constants=dict(projected_channels=32,maximum_motifs=4,lloyd_iterations=20,
                             bandwidth='unweighted positive-mass positive nearest-center token-distance median; fallback1; floor1e-3',
                             token_mass='equal patient, equal site, half each role; normalized local/uniform context',
                             support='half logmeanexp of negative squared distances divided by source radius squared',
                             radius='nearest strictly positive neighbor distance per site; median floor1e-3; degenerate1',
                             stable_order='lexicographic patient/site then local/context then rowmajor token; positive mass only for centers/h; exact duplicate centers collapsed preserving earliest',
                             parameterization='f=b0+expanded_design@Delta; ridge lambda/branches; no coupling'),
              arrays_sha256={k:array_sha(v) for k,v in a.items()},inner_selection=records,
              single_source_selection_fallback=len(fields)==1,numerical_certificates=report.copy(),scientific_evidence=False)
    report.update(status='QUALIFIED',mode=mode,inner_selection=records,lambda_value=selected,
                  source_fits=len(fields)*len(LAMBDAS)+1 if records else 1,seconds=time.monotonic()-start,
                  scientific_evidence=False,qualification='finite exact quadratic solves only')
    return dict(arrays=a,meta=meta),report


def predict(state,h,config):
    """Saved H-only query. No target access, fitting, or query-batch statistics."""
    meta=state['meta'];require(meta['schema']==SCHEMA,'saved motif schema')
    require(not {'y','mask'}&set(h) and h['case'] not in meta['source_cases'],'independent H-only query')
    require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'immutable H bank identity')
    require(all(array_sha(v)==meta['arrays_sha256'].get(k) for k,v in state['arrays'].items()),'saved transform/coefficient identity')
    bank,rows=H.rows([h])
    return _predict_rows(bank,rows,state['arrays'],meta['mode'])
