"""Whole-H weighted graph scattering and matched native Gaussian RKHS heads.
All input paths refer to sealed H-only banks; no original-array discovery or IO on import.
"""
import hashlib,json
from pathlib import Path
import numpy as np

MODES=('scattering','removal','moment','flattened','generic_pair')

def require(v,m):
    if not v:raise ValueError(m)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def edges(side):
    grid=np.arange(side*side).reshape(side,side)
    return np.concatenate([grid[:,:-1].ravel(),grid[:-1,:].ravel()]),np.concatenate([grid[:,1:].ravel(),grid[1:,:].ravel()])

def diffusion(z,w):
    n=len(z);side=int(np.sqrt(n));require(side*side==n,'explicit square rowmajor grid')
    grid=z.reshape(side,side,z.shape[1]);weight=w.reshape(side,side)
    horizontal=np.sqrt(weight[:,:-1]*weight[:,1:]);vertical=np.sqrt(weight[:-1,:]*weight[1:,:])
    degree=np.zeros((side,side));degree[:,:-1]+=horizontal;degree[:,1:]+=horizontal;degree[:-1,:]+=vertical;degree[1:,:]+=vertical
    scale=2*float(degree.max())
    if scale==0:return z.copy()
    lap=np.zeros_like(grid)
    delta=horizontal[:,:,None]*(grid[:,:-1]-grid[:,1:]);lap[:,:-1]+=delta;lap[:,1:]-=delta
    delta=vertical[:,:,None]*(grid[:-1,:]-grid[1:,:]);lap[:-1,:]+=delta;lap[1:,:]-=delta
    return z-lap.reshape(z.shape)/scale


def filters(z,w):
    p=diffusion(z,w);p2=diffusion(p,w);p4=diffusion(diffusion(p2,w),w)
    return [z-p,p-p2,p2-p4]

def features(tokens,local_weights,mode):
    require(mode in MODES,'declared whole-H mode')
    t=np.asarray(tokens,dtype=np.float64);w=np.asarray(local_weights,dtype=float)
    require(t.ndim==3 and t.shape[0]==2 and np.isfinite(t).all(),'two complete H roles')
    n=t.shape[1]-1;require(w.shape==(n,) and (w>=0).all() and w.sum()>0,'explicit local weights')
    if mode=='flattened':return t.reshape(-1)
    out=[]
    for role in range(2):
        z=t[role,1:];weight=w/w.sum() if role==0 else np.full(n,1/n)
        mean=weight@z;std=np.sqrt(np.maximum(weight@(z*z)-mean*mean,0))
        out.extend([mean,std])
        if mode in ('scattering','removal'):
            first=filters(z,weight);out.extend(weight@np.abs(v) for v in first)
            if mode=='scattering':
                second={j:filters(np.abs(first[j]),weight) for j in range(2)}
                out.extend(weight@np.abs(second[j][k]) for j in range(3) for k in range(j+1,3))
        elif mode=='generic_pair':
            # Fixed, supervised-target-independent finite shared relational map.
            rng=np.random.default_rng(405);projection=rng.choice([-1.,1.],size=(z.shape[1],32))/np.sqrt(z.shape[1])
            u=z@projection;i,j=edges(int(np.sqrt(n)));ew=np.sqrt(weight[i]*weight[j]);ew=ew/ew.sum() if ew.sum()>0 else np.full(len(i),1/len(i))
            out.extend([ew@(u[i]+u[j]),ew@np.abs(u[i]-u[j]),ew@(u[i]*u[j])])
    out.extend([t[0,0],t[1,0]])
    return np.concatenate(out)

# Only deterministic H descriptors are reused across nested fits. No scaler,
# kernel bandwidth, target, coefficient or model-selection result is cached.
_DESCRIPTOR_CACHE={}

class Bank:
    def __init__(self,manifest):
        self.path=Path(manifest).resolve();self.meta=json.loads(self.path.read_text(encoding='utf-8'))
        require(self.meta['status']=='H_ONLY_BANK_SEALED','sealed H-only bank')
        self.data={};self.cache=_DESCRIPTOR_CACHE.setdefault((str(self.path),sha(self.path)),{})
        for key in ('tokens','weights','positions'):
            rec=self.meta[key];p=self.path.parent/rec['file']
            require(p.resolve().parent==self.path.parent and sha(p)==rec['sha256'],'H-bank dependency pin')
            self.data[key]=np.load(p,mmap_mode='r',allow_pickle=False)
        n=len(self.meta['ids']);require(self.data['tokens'].shape[0]==n and self.data['weights'].shape[0]==n,'bank support inventory')
    def feature(self,row,mode):
        key=(int(row),mode)
        if mode=='flattened':return features(self.data['tokens'][row],self.data['weights'][row],mode)
        if key not in self.cache:self.cache[key]=features(self.data['tokens'][row],self.data['weights'][row],mode)
        return self.cache[key]

def rows(fields):
    require(fields and len({f['case'] for f in fields})==len(fields),'distinct training patients')
    manifest=fields[0]['bank'];require(all(f['bank']==manifest for f in fields),'one immutable H bank')
    bank=Bank(manifest);indices=[]
    for f in fields:
        require(len(f['ids'])==len(f['rows']),'IDs rows')
        for sid,r in zip(f['ids'],f['rows']):
            require(bank.meta['ids'][r]==sid and bank.meta['cases'][r]==f['case'],'bank patient/ID ancestry')
        indices.extend(f['rows'])
    return bank,indices

def preprocess(bank,fields,mode):
    means=[];seconds=[]
    for f in fields:
        total=None;sq=None
        for row in f['rows']:
            v=bank.feature(row,mode)
            if total is None:total=np.zeros_like(v);sq=np.zeros_like(v)
            total+=v;sq+=v*v
        means.append(total/len(f['rows']));seconds.append(sq/len(f['rows']))
    mean=sum(means)/len(means);scale=np.sqrt(np.maximum(sum(seconds)/len(seconds)-mean*mean,1e-10))
    return mean,scale

def gram(bank,left,right,mode,mean,scale):
    """Exact normalized squared distances via bounded dimension blocks.

    Only N x <=8192 float64 slices are materialized; raw flattened data is
    sliced while still float32/mmap. No repeated full-vector pair allocation.
    """
    left=list(left);right=list(right);dim=len(mean)
    cross=np.zeros((len(left),len(right)));lnorm=np.zeros(len(left));rnorm=np.zeros(len(right))
    same=left==right
    def block(indices,lo,hi):
        out=np.empty((len(indices),hi-lo),dtype=np.float64)
        for j,row in enumerate(indices):
            if mode=='flattened':out[j]=bank.data['tokens'][row].reshape(-1)[lo:hi]
            else:out[j]=bank.feature(row,mode)[lo:hi]
        out-=mean[lo:hi];out/=scale[lo:hi]
        return out
    for lo in range(0,dim,8192):
        hi=min(dim,lo+8192);x=block(left,lo,hi);y=x if same else block(right,lo,hi)
        lnorm+=np.einsum('ij,ij->i',x,x);rnorm+=np.einsum('ij,ij->i',y,y)
        cross+=x@y.T
    distance=np.maximum(0.,(lnorm[:,None]+rnorm[None,:]-2*cross)/dim)
    if same:np.fill_diagonal(distance,0.)
    return distance


def fit_once(fields,cfg):
    bank,indices=rows(fields);mode=cfg['mode'];mean,scale=preprocess(bank,fields,mode)
    dist=gram(bank,indices,indices,mode,mean,scale);positive=dist[dist>1e-12];bandwidth=float(np.median(positive)) if len(positive) else 1.
    k=np.exp(-dist/(2*bandwidth));weights=[];targets=[]
    for f in fields:
        y=np.asarray(f['y'],float);m=np.asarray(f['mask']);require(m.dtype==np.bool_ and y.shape==m.shape and len(y)==len(f['rows']) and m.any() and y.shape[1]==len(cfg['panel']),'native counts/masks/panel')
        v=y[m];require(np.isfinite(v).all() and (v>=0).all() and np.equal(v,np.floor(v)).all(),'observed integer counts')
        weights.append(m.astype(float)/(len(fields)*m.sum()));targets.append(np.where(m,y,0.))
    w=np.concatenate(weights);y=np.concatenate(targets);require((w.sum(0)>0).all(),'each gene observed in fitting')
    baseline=(w*y).sum(0)/w.sum(0);eps=max(1e-12,cfg['fraction']*float(w.max())*float(np.linalg.norm(k,2)))
    alpha=np.zeros_like(y);gap=0.
    for g in range(y.shape[1]):
        root=np.sqrt(w[:,g]);cov=root[:,None]*k*root[None,:];mat=cov+eps*np.eye(len(k));rhs=root*(y[:,g]-baseline[g]);b=np.linalg.solve(mat,rhs);alpha[:,g]=root*b
        residual=mat@b-rhs;gap+=float(residual@residual)*float(np.linalg.norm(cov,2))/(2*eps)
    ratio=gap/max(1.,.5*float((w*(y-baseline)**2).sum()))
    state=dict(arrays=dict(mean=mean,scale=scale,alpha=alpha,baseline=baseline,train_rows=np.asarray(indices,dtype=np.int64)),meta=dict(schema='d407.whole_histology.v043d',bank=str(bank.path),bank_sha256=sha(bank.path),mode=mode,bandwidth=bandwidth,training_cases=[f['case'] for f in fields],training_ids=[s for f in fields for s in f['ids']],panel=cfg['panel'],config=cfg))
    return state,dict(status='QUALIFIED' if ratio<=cfg.get('gap_relative',1e-4) else 'OPTIMIZATION_INCOMPLETE',maximum_gap_ratio=ratio,gap_bound=gap,epsilon=eps,observed=int((w>0).sum()),measured_zeros=int(((w>0)&(y==0)).sum()),feature_width=len(mean))

def predict(state,h,cfg):
    require(not {'y','mask'}&set(h),'H-only query')
    meta=state['meta'];a=state['arrays'];require(meta['schema']=='d407.whole_histology.v043d' and h['case'] not in meta['training_cases'],'saved independent query')
    require(len(meta['panel'])==len(a['baseline']),'saved panel dimensions')
    require(h['bank']==meta['bank'] and sha(meta['bank'])==meta['bank_sha256'],'saved H dependency')
    bank,ix=rows([h]);dist=gram(bank,ix,a['train_rows'],meta['mode'],a['mean'],a['scale'])
    value=a['baseline']+np.exp(-dist/(2*meta['bandwidth']))@a['alpha'];require(np.isfinite(value).all(),'finite native output')
    return np.maximum(value,0.)

def fit(fields,config):
    cfg=dict(gap_relative=1e-4,seed=405);cfg.update(config);require(cfg['mode'] in MODES and cfg['seed']==405 and len(fields)==2,'prospective whole-H contract')
    fractions=cfg.pop('fractions',[.05,.2,.8]);require(fractions and np.isfinite(fractions).all() and min(fractions)>0,'finite positive grid')
    results=[]
    for fraction in fractions:
        risks=[]
        for held in range(2):
            state,report=fit_once([fields[1-held]],dict(cfg,fraction=fraction))
            if report['status']!='QUALIFIED':return state,dict(status='OPTIMIZATION_INCOMPLETE',inner_report=report)
            f=fields[held];h={k:v for k,v in f.items() if k not in ('y','mask')};p=predict(state,h,cfg);risks.append(float(np.mean((p[f['mask']]-f['y'][f['mask']])**2)))
        results.append(dict(fraction=fraction,risk=float(np.mean(risks)),patients=risks))
    chosen=min(results,key=lambda x:(x['risk'],fractions.index(x['fraction'])))['fraction'];state,report=fit_once(fields,dict(cfg,fraction=chosen));report.update(inner_selection=results,selected_fraction=chosen,selection_scope='FITTING_PATIENTS_ONLY_NOT_CONFIRMATION')
    return state,report
