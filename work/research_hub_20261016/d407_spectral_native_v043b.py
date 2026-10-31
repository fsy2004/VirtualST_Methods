"""New adaptive native spectral learner. No IO, fitting or runtime work on import."""
import time
import numpy as np


def _field(h, train=False):
    required = {'case', 'ids', 'x', 'positions'}
    if not required <= set(h) or (not train and ({'y', 'mask'} & set(h))):
        raise ValueError('explicit H-only query contract')
    x = np.asarray(h['x'], dtype=np.float64)
    p = np.asarray(h['positions'], dtype=np.float64)
    if x.ndim != 2 or p.shape != (len(x), 2) or len(h['ids']) != len(x):
        raise ValueError('native H shapes')
    if not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError('finite H')
    if len(set(map(str, h['ids']))) != len(x):
        raise ValueError('unique native support IDs')
    if train:
        y, mask = np.asarray(h['y'], dtype=np.float64), np.asarray(h['mask'])
        if mask.dtype != np.bool_ or y.ndim != 2 or y.shape != mask.shape or len(y) != len(x):
            raise ValueError('counts/mask shapes')
        if not mask.any() or not np.isfinite(y[mask]).all() or (y[mask] < 0).any():
            raise ValueError('observed native nonnegative targets')
    return x, p


def _edges(h, neighbors):
    x, pos = _field(h)
    dist = ((pos[:, None] - pos[None, :]) ** 2).sum(2)
    edge = np.zeros_like(dist, dtype=bool)
    ids = np.asarray(list(map(str, h['ids'])))
    for i in range(len(x)):
        order = np.lexsort((ids, dist[i]))
        order = order[order != i][:min(neighbors, len(x)-1)]
        edge[i, order] = True
    return edge | edge.T, dist


def _scales(fields, cfg):
    hd, gd = [], []
    for f in fields:
        x, _ = _field(f, True)
        h = {k:v for k,v in f.items() if k not in ('y', 'mask')}
        edge, dist = _edges(h, cfg['neighbors'])
        delta = ((x[:, None, :min(768,x.shape[1])] - x[None, :, :min(768,x.shape[1])]) ** 2).mean(2)
        hd.extend(delta[edge].tolist()); gd.extend(dist[edge].tolist())
    def positive_median(a):
        a = np.asarray(a); a = a[a > 0]
        return float(np.median(a)) if len(a) else 1.0
    return positive_median(hd), positive_median(gd)


def bands(h, cfg, scales):
    x, _ = _field(h)
    edge, geo = _edges(h, cfg['neighbors'])
    hd = ((x[:,None,:min(768,x.shape[1])] - x[None,:,:min(768,x.shape[1])]) ** 2).mean(2)
    w = edge * np.exp(-hd/(2*scales[0]))
    degree = w.sum(1)
    eta = 1.0
    lap = (np.diag(degree) - w)/max(1.,float(degree.max()))
    raw = x / np.sqrt(x.shape[1])
    low = np.linalg.solve(np.eye(len(x)) + eta*lap, raw)
    return low, raw-low


def _svt(a, threshold):
    if threshold == 0:
        return a.copy()
    u,s,v = np.linalg.svd(a, full_matrices=False)
    return (u*np.maximum(s-threshold,0)) @ v


def _nuclear(a):
    return float(np.linalg.svd(a,compute_uv=False).sum())


def _solve(d, y, weight, cfg, eps, lambdas):
    size = [z.shape[1] for z in d]; z = np.concatenate(d,1)
    bounds = np.cumsum([0]+size)
    def split(a):return [a[bounds[i]:bounds[i+1]] for i in range(len(size))]
    mode = cfg['mode']; mx = float(weight.max())
    lipschitz = mx * float(np.linalg.norm(z,2)**2) + eps
    def grad(a): return z.T @ (weight*(z@a-y)) + eps*a
    def value(a):
        smooth = .5*float((weight*(z@a-y)**2).sum()) + .5*eps*float((a*a).sum())
        pen = lambdas[0]*_nuclear(a) if mode == 'joint' else sum(l*_nuclear(b) for l,b in zip(lambdas,split(a)))
        return smooth+pen
    def prox(a):
        if mode == 'joint': return _svt(a,lambdas[0]/lipschitz)
        return np.concatenate([_svt(b,l/lipschitz) for b,l in zip(split(a),lambdas)])
    a = np.zeros((z.shape[1],y.shape[1])); previous=a.copy(); extrap=a.copy(); t=1.; old=value(a)
    scale=max(1.,.5*float((weight*y*y).sum())); deadline=time.monotonic()+cfg['solver_seconds']
    gap=None; restarts=0
    for it in range(1,cfg['max_iterations']+1):
        if time.monotonic() > deadline: break
        ge=grad(extrap); new=prox(extrap-ge/lipschitz); obj=value(new)
        if obj > old+1e-12*max(1.,abs(old)):
            extrap=a.copy();t=1.;ge=grad(extrap);new=prox(extrap-ge/lipschitz);obj=value(new);restarts+=1
        if obj > old+1e-10*max(1.,abs(old)):
            raise ArithmeticError('accepted original convex objective increased')
        subgrad=grad(new)-ge+lipschitz*(extrap-new)
        gap=float((subgrad*subgrad).sum())/(2*eps)
        previous,a=a,new;old=obj
        if gap <= cfg['gap_relative']*scale:
            return split(a),dict(status='QUALIFIED',iterations=it,gap_bound=gap,gap_scale=scale,objective=obj,epsilon=eps,lipschitz=lipschitz,restarts=restarts)
        tn=.5*(1+np.sqrt(1+4*t*t));extrap=a+((t-1)/tn)*(a-previous);t=tn
    return split(a),dict(status='OPTIMIZATION_INCOMPLETE',iterations=it,gap_bound=gap,gap_scale=scale,objective=old,epsilon=eps,lipschitz=lipschitz,restarts=restarts)


def _normalize(fields):
    dim=fields[0]['x'].shape[1]-2
    if any('raw_x' not in f for f in fields):raise ValueError('explicit raw pooled H required for nested fitting')
    raw=[np.asarray(f['raw_x'],dtype=float) for f in fields]
    if any(a.shape!=(len(f['x']),dim) for a,f in zip(raw,fields)):raise ValueError('raw pooled H identity')
    mean=sum(a.mean(0) for a in raw)/len(raw)
    second=sum((a*a).mean(0) for a in raw)/len(raw)
    scale=np.sqrt(np.maximum(second-mean*mean,1e-10))
    out=[]
    for f,a in zip(fields,raw):
        z=dict(f);z['x']=np.concatenate(((a-mean)/scale,np.asarray(f['x'])[:,-2:]),1);out.append(z)
    return out,mean,scale


def _kernel_fit(zs,y,weights,baseline,cfg,mean,scale,scales):
    z=np.concatenate(zs,1)
    distance=np.maximum(0.,(z*z).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*z@z.T)
    positive=distance[distance>1e-12];bandwidth=float(np.median(positive)) if len(positive) else 1.
    k=np.exp(-distance/(2*bandwidth))
    if np.linalg.eigvalsh(k).min() < -1e-8:raise ArithmeticError('Gaussian kernel PSD')
    eps=max(1e-12,float(cfg['fraction'])*float(weights.max())*float(np.linalg.norm(k,2)))
    target=y-baseline;alpha=np.zeros_like(target);gap=0.
    for g in range(y.shape[1]):
        root=np.sqrt(weights[:,g]);cov=root[:,None]*k*root[None,:]
        mat=cov+eps*np.eye(len(k));rhs=root*target[:,g];b=np.linalg.solve(mat,rhs);alpha[:,g]=root*b
        residual=mat@b-rhs
        # RKHS primal gradient = Phi.T sqrt(W) residual. Bound without inverting K.
        gap+=float(residual@residual)*float(np.linalg.norm(cov,2))/(2*eps)
    state=dict(arrays=dict(baseline=baseline,kernel_train=z,kernel_alpha=alpha,normalizer_mean=mean,normalizer_scale=scale),meta=dict(schema='d407.native_spectral.v043b',mode='kernel',neighbors=cfg['neighbors'],scales=list(scales),training_cases=cfg['_cases'],feature_width=zs[0].shape[1],gene_count=len(baseline),chosen=[0,1],bandwidth=bandwidth))
    report=dict(status='QUALIFIED' if gap<=cfg['gap_relative']*max(1.,.5*float((weights*target**2).sum())) else 'OPTIMIZATION_INCOMPLETE',gap_bound=gap,epsilon=eps,iterations=1)
    return state,report


def fit_once(fields, cfg):
    if not fields or len({f['case'] for f in fields}) != len(fields):raise ValueError('distinct fitting patient fields')
    for f in fields:_field(f,True)
    fields,mean,scale=_normalize(fields)
    scales=_scales(fields,cfg);parts=[bands({k:v for k,v in f.items() if k not in ('y','mask')},cfg,scales) for f in fields]
    chosen=[0] if cfg['mode']=='low' else [0,1]
    zs=[np.concatenate([p[j] for p in parts]) for j in chosen]
    weights=np.concatenate([np.asarray(f['mask'],float)/(len(fields)*int(np.asarray(f['mask']).sum())) for f in fields])
    y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]).astype(float)
    total=weights.sum(0)
    if (total<=0).any():raise ValueError('gene has no fitting observations')
    baseline=(weights*y).sum(0)/total;target=y-baseline
    if cfg['mode']=='kernel':return _kernel_fit(zs,y,weights,baseline,dict(cfg,_cases=[f['case'] for f in fields]),mean,scale,scales)
    qs=[];ds=[]
    for z in zs:
        _,singular,vt=np.linalg.svd(z,full_matrices=False)
        q=vt.T;qs.append(q);ds.append(z@q)
        if np.max(np.abs(z-(z@q)@q.T))>1e-9*max(1.,np.max(np.abs(z))):raise ArithmeticError('row-space reconstruction')
    design=np.concatenate(ds,1)
    ldata=float(weights.max())*float(np.linalg.norm(design,2)**2)
    eps=max(1e-12,cfg['epsilon_relative']*ldata)
    gradients=[d.T@(weights*target) for d in ds]
    if cfg['mode']=='joint':lambdas=[cfg['fraction']*float(np.linalg.norm(np.concatenate(gradients,0),2))]
    elif cfg['mode']=='ridge':lambdas=[0.]*len(ds)
    else:lambdas=[cfg['fraction']*float(np.linalg.norm(g,2)) for g in gradients]
    if cfg['mode']=='ridge':
        coef=np.zeros((design.shape[1],y.shape[1]));worst=0.
        penalties=np.concatenate([np.full(d.shape[1],max(1e-12,float(frac)*float(weights.max())*float(np.linalg.norm(d,2)**2))) for d,frac in zip(ds,cfg['fraction'])])
        eps=float(penalties.min())
        for g in range(y.shape[1]):
            matrix=design.T@(weights[:,g,None]*design)+np.diag(penalties);rhs=design.T@(weights[:,g]*target[:,g]);coef[:,g]=np.linalg.solve(matrix,rhs)
            residual=matrix@coef[:,g]-rhs;worst+=float(residual@residual)/(2*eps)
        cuts=np.cumsum([0]+[d.shape[1] for d in ds]);cs=[coef[cuts[i]:cuts[i+1]] for i in range(len(ds))]
        report=dict(status='QUALIFIED' if worst<=cfg['gap_relative']*max(1.,.5*float((weights*target**2).sum())) else 'OPTIMIZATION_INCOMPLETE',gap_bound=worst,epsilon=eps,iterations=1)
    else:cs,report=_solve(ds,target,weights,cfg,eps,lambdas)
    arrays={'baseline':baseline,'normalizer_mean':mean,'normalizer_scale':scale}
    for j,q,c in zip(chosen,qs,cs):arrays['coef_'+str(j)]=q@c
    state=dict(arrays=arrays,meta=dict(schema='d407.native_spectral.v043b',mode=cfg['mode'],neighbors=cfg['neighbors'],scales=list(scales),training_cases=[f['case'] for f in fields],feature_width=fields[0]['x'].shape[1],gene_count=len(baseline),chosen=chosen))
    report.update(lambdas=lambdas,training_cases=state['meta']['training_cases'],rowspan_sizes=[len(c) for c in cs])
    return state,report


def predict(state,query_h,config):
    x,_=_field(query_h)
    if state['meta']['schema']!='d407.native_spectral.v043b' or x.shape[1]!=state['meta']['feature_width']:raise ValueError('saved model identity')
    if query_h['case'] in state['meta']['training_cases']:raise ValueError('query patient overlaps fitting')
    if 'raw_x' not in query_h:raise ValueError('explicit raw pooled query H required')
    dim=x.shape[1]-2;raw=np.asarray(query_h['raw_x'],dtype=float)
    if raw.shape!=(len(x),dim) or not np.isfinite(raw).all():raise ValueError('raw H query shape/finite')
    h=dict(query_h);h['x']=np.concatenate(((raw-state['arrays']['normalizer_mean'])/state['arrays']['normalizer_scale'],x[:,-2:]),1)
    views=bands(h,state['meta'],state['meta']['scales'])
    out=np.broadcast_to(state['arrays']['baseline'],(len(x),state['meta']['gene_count'])).copy()
    if state['meta']['mode']=='kernel':
        z=np.concatenate(views,1);train=state['arrays']['kernel_train'];distance=np.maximum(0.,(z*z).sum(1)[:,None]+(train*train).sum(1)[None,:]-2*z@train.T)
        out+=np.exp(-distance/(2*state['meta']['bandwidth']))@state['arrays']['kernel_alpha']
    else:
        for j in state['meta']['chosen']:out+=views[j]@state['arrays']['coef_'+str(j)]
    if not np.isfinite(out).all():raise FloatingPointError('finite prediction')
    return np.maximum(out,0.)


def fit(train_fields,config):
    cfg=dict(neighbors=4,epsilon_relative=.03,gap_relative=1e-4,max_iterations=5000,solver_seconds=45.)
    cfg.update(config)
    default_grid=[[a,b] for a in [.05,.2,.8] for b in [.05,.2,.8]] if cfg['mode']=='ridge' else [.05,.2,.8]
    fractions=cfg.pop('fractions',default_grid);rows=[]
    if len(train_fields)!=2:raise ValueError('fixed two-patient fitting contract')
    for frac in fractions:
        trials=[]
        for held in range(2):
            inner=[train_fields[1-held]];icfg=dict(cfg,fraction=frac);state,report=fit_once(inner,icfg)
            if report['status']!='QUALIFIED':return state,dict(status='OPTIMIZATION_INCOMPLETE',inner_report=report,inner_fraction=frac)
            f=train_fields[held];h={k:v for k,v in f.items() if k not in ('y','mask')};prediction=predict(state,h,icfg)
            trials.append(float(np.mean((prediction[f['mask']]-f['y'][f['mask']])**2)))
        rows.append(dict(fraction=frac,risk=float(np.mean(trials)),patients=trials))
    selected=min(rows,key=lambda row:(row['risk'],fractions.index(row['fraction'])))['fraction']
    state,report=fit_once(train_fields,dict(cfg,fraction=selected));report.update(inner_selection=rows,selected_fraction=selected,selection_scope='TWO_FITTING_PATIENTS_ONLY_NOT_CONFIRMATION')
    state['meta']['config']=dict(cfg,fraction=selected)
    return state,report
