"""New adaptive occurrence-conditioned native RKHS; no IO or work on import."""
import numpy as np
from work.research_hub_20261016 import d407_spectral_native_v043b as B


def _kernel(a,b,bandwidth):
    distance=np.maximum(0.,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
    return np.exp(-distance/(2*bandwidth))


def _dual(k,weight,target,epsilon):
    root=np.sqrt(weight);cov=root[:,None]*k*root[None,:]
    a=cov+epsilon*np.eye(len(k));rhs=root*target
    b=np.linalg.solve(a,rhs);alpha=root*b;residual=a@b-rhs
    gap=float(residual@residual)*float(np.linalg.norm(cov,2))/(2*epsilon)
    return alpha,gap


def fit_once(fields,cfg):
    for f in fields:B._field(f,True)
    fields,mean,scale=B._normalize(fields);scales=B._scales(fields,cfg)
    zs=[np.concatenate(B.bands({k:v for k,v in f.items() if k not in ('y','mask')},cfg,scales),1) for f in fields]
    z=np.concatenate(zs);dist=np.maximum(0.,(z*z).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*z@z.T)
    positive=dist[dist>1e-12];bandwidth=float(np.median(positive)) if len(positive) else 1.
    k=_kernel(z,z,bandwidth)
    weights=np.concatenate([np.asarray(f['mask'],float)/(len(fields)*int(np.asarray(f['mask']).sum())) for f in fields])
    y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]).astype(float)
    total=weights.sum(0)
    if (total<=0).any():raise ValueError('gene without fitting observations')
    event=(y>0).astype(float);pbar=(weights*event).sum(0)/total
    fo,fn=cfg['fraction'];maximum=float(weights.max());occ_eps=max(1e-12,fo*maximum*float(np.linalg.norm(k,2)))
    occ=np.zeros_like(y);gap_occ=0.
    for g in range(y.shape[1]):
        occ[:,g],gap=_dual(k,weights[:,g],event[:,g]-pbar[g],occ_eps);gap_occ+=gap
    gate=cfg['gate_floor']+(1-2*cfg['gate_floor'])*np.clip(pbar+k@occ,0.,1.)
    posweight=weights*event;mass=posweight.sum(0);bplus=np.zeros(y.shape[1]);np.divide((posweight*y).sum(0),mass,out=bplus,where=mass>0)
    alpha=np.zeros_like(y);gap_native=0.;native_scale=0.;eps_values=[]
    for g in range(y.shape[1]):
        if mass[g]==0:continue
        if cfg['mode']=='native':
            pg=gate[:,g];kg=pg[:,None]*k*pg[None,:];wg=weights[:,g];residual=y[:,g]-pg*bplus[g]
            eps=max(1e-12,fn*maximum*float(np.linalg.norm(kg,2)))
        elif cfg['mode']=='hurdle':
            kg=k;wg=posweight[:,g];residual=y[:,g]-bplus[g]
            active=wg>0;eps=max(1e-12,fn*float(wg.max())*float(np.linalg.norm(k[np.ix_(active,active)],2)))
        else:raise ValueError('native or ordinary hurdle mode required')
        alpha[:,g],gap=_dual(kg,wg,residual,eps);gap_native+=gap
        native_scale+=.5*float((wg*residual**2).sum());eps_values.append(eps)
    occ_scale=max(1.,.5*float((weights*(event-pbar)**2).sum()));native_scale=max(1.,native_scale)
    ratio=max(gap_occ/occ_scale,gap_native/native_scale)
    status='QUALIFIED' if ratio<=cfg['gap_relative'] else 'OPTIMIZATION_INCOMPLETE'
    arrays=dict(normalizer_mean=mean,normalizer_scale=scale,kernel_train=z,occurrence_baseline=pbar,occurrence_alpha=occ,rate_baseline=bplus,native_alpha=alpha,no_positive=(mass==0))
    if cfg['mode']=='native':arrays['training_gate']=gate
    state=dict(arrays=arrays,meta=dict(schema='d407.occurrence_native.v043c',mode=cfg['mode'],neighbors=cfg['neighbors'],scales=list(scales),bandwidth=bandwidth,feature_width=fields[0]['x'].shape[1],training_cases=[f['case'] for f in fields],gate_floor=cfg['gate_floor']))
    report=dict(status=status,maximum_gap_ratio=ratio,gap_occurrence=gap_occ,gap_native=gap_native,occurrence_scale=occ_scale,native_scale=native_scale,occurrence_epsilon=occ_eps,native_epsilon_min=min(eps_values) if eps_values else 0.,no_positive_genes=int((mass==0).sum()),native_includes_all_observed_zeros=cfg['mode']=='native',interpretation='Two sequential convex fits conditional on learned gate; not joint convex optimum, crossfit or calibrated probability guarantee')
    return state,report


def predict(state,query_h,config):
    x,_=B._field(query_h)
    if state['meta']['schema']!='d407.occurrence_native.v043c' or 'raw_x' not in query_h:raise ValueError('saved occurrence/native raw H contract')
    if query_h['case'] in state['meta']['training_cases']:raise ValueError('query patient overlaps fitting')
    raw=np.asarray(query_h['raw_x'],float)
    if raw.shape!=(len(x),x.shape[1]-2) or x.shape[1]!=state['meta']['feature_width']:raise ValueError('query raw H shape')
    h=dict(query_h);h['x']=np.concatenate(((raw-state['arrays']['normalizer_mean'])/state['arrays']['normalizer_scale'],x[:,-2:]),1)
    z=np.concatenate(B.bands(h,state['meta'],state['meta']['scales']),1);k=_kernel(z,state['arrays']['kernel_train'],state['meta']['bandwidth'])
    event=np.clip(state['arrays']['occurrence_baseline']+k@state['arrays']['occurrence_alpha'],0.,1.)
    floor=state['meta']['gate_floor'];gate=floor+(1-2*floor)*event
    if state['meta']['mode']=='native':value=gate*(state['arrays']['rate_baseline']+k@(state['arrays']['training_gate']*state['arrays']['native_alpha']))
    else:value=gate*np.maximum(1.,state['arrays']['rate_baseline']+k@state['arrays']['native_alpha'])
    value[:,state['arrays']['no_positive']]=0.
    if not np.isfinite(value).all():raise FloatingPointError('finite native prediction')
    return np.maximum(value,0.)


def fit(train_fields,config):
    cfg=dict(neighbors=4,gate_floor=.01,gap_relative=1e-4);cfg.update(config)
    if cfg['mode'] not in ('native','hurdle') or not 0<cfg['gate_floor']<.5:raise ValueError('frozen mode and positive gate convention')
    if len(train_fields)!=2 or len({f['case'] for f in train_fields})!=2:raise ValueError('two distinct fitting patients')
    fractions=cfg.pop('fractions',[[a,b] for a in [.05,.2,.8] for b in [.05,.2,.8]])
    if not fractions or any(len(pair)!=2 or not np.isfinite(pair).all() or min(pair)<=0 for pair in fractions):raise ValueError('positive finite scalar pairs')
    rows=[]
    for fraction in fractions:
        risks=[]
        for held in range(2):
            state,report=fit_once([train_fields[1-held]],dict(cfg,fraction=fraction))
            if report['status']!='QUALIFIED':return state,dict(status='OPTIMIZATION_INCOMPLETE',inner_report=report)
            f=train_fields[held];prediction=predict(state,{k:v for k,v in f.items() if k not in ('y','mask')},cfg)
            risks.append(float(np.mean((prediction[f['mask']]-f['y'][f['mask']])**2)))
        rows.append(dict(fraction=fraction,risk=float(np.mean(risks)),patients=risks))
    selected=min(rows,key=lambda row:(row['risk'],fractions.index(row['fraction'])))['fraction']
    state,report=fit_once(train_fields,dict(cfg,fraction=selected));state['meta']['config']=dict(cfg,fraction=selected)
    report.update(inner_selection=rows,selected_fraction=selected,selection_scope='FULL_PIPELINE_FITTING_PATIENTS_ONLY_NOT_CONFIRMATION')
    return state,report
