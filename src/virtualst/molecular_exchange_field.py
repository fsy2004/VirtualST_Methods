"""Finite H-conditioned signed exchange; associative, not a causal GRN.

Row-streamed graph forward/reverse: O(N G^2 K), K=2; working memory
O(N(F+H+G)+G^2), excluding input/optimizer state. No N x G x G cache.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
from .molecular_spatial_field import (SpatialConfig, ScenePrediction, SpatialFitResult,
    allocate_scores, allocation_score_gradient, _group_mean, _subset)
from .stagewise_native_risk import FixedFeatures, BaseReference
from .stagewise_native_risk.core import frozen, observed_weights, raw_risk, line_candidate


@dataclass(frozen=True)
class ExchangeGraph:
    ratio: np.ndarray
    support: np.ndarray
    edges: np.ndarray
    signs: np.ndarray
    strengths: np.ndarray
    descriptors: np.ndarray

    def __post_init__(self):
        for name in ('ratio','support','edges','signs','strengths','descriptors'):
            a=np.array(getattr(self,name),copy=True)
            a.setflags(write=False)
            object.__setattr__(self,name,a)


def build_graph(ratio, support, mean_counts):
    r=np.asarray(ratio,float); support=np.asarray(support,bool); mu=np.asarray(mean_counts,float)
    if r.ndim!=1 or r.shape!=support.shape or r.shape!=mu.shape or not np.isfinite(mu).all() or (mu<0).any():
        raise ValueError('gene-aligned finite nonnegative budget and reference mask required')
    if not np.isfinite(r[support]).all():
        raise ValueError('supported molecular ratios must be finite')
    r=np.where(support,r,0.)
    active=support & (r!=0) & (mu>0)
    edges=np.array([(g,h) for g in range(len(r)) for h in range(g+1,len(r)) if active[g] and active[h]],dtype=int).reshape(-1,2)
    if not len(edges):
        return ExchangeGraph(r,support,edges,np.zeros(0),np.zeros(0),np.zeros((0,4)))
    g,h=edges.T
    # Log-domain pair masses preserve huge/tiny finite pairs even when r/s
    # underflows. Normalize by exactly max(1,max row sum of raw pair masses).
    log_pair=np.log(np.abs(r[g]))+np.log(np.abs(r[h]))
    log_degrees=np.full(len(r),-np.inf)
    np.logaddexp.at(log_degrees,g,log_pair)
    np.logaddexp.at(log_degrees,h,log_pair)
    c=np.exp(log_pair-max(0.,float(log_degrees.max())))
    s=float(np.max(np.abs(r[active])))
    rr=np.zeros_like(r); rr[active]=r[active]/s
    product=np.abs(rr[g]*rr[h])
    e=np.column_stack((np.ones(len(g)),np.abs(rr[g]-rr[h]),np.abs(rr[g]+rr[h]),product))
    return ExchangeGraph(r,support,edges,np.sign(r[g])*np.sign(r[h]),c,e)


def _sigmoid(z):
    return np.exp(-np.logaddexp(0.,-z))


def _operator(hidden,params,graph,mode,gene_count):
    if mode not in ('dynamic','static','identity'):
        raise ValueError('exchange mode must be dynamic, static or identity')
    context=hidden if mode=='dynamic' else np.ones_like(hidden)
    gate=_sigmoid(graph.descriptors@(context@params[3])+params[4][0])
    w=graph.strengths*gate if mode!='identity' else np.zeros_like(gate)
    p=np.eye(gene_count)
    for j,(g,h) in enumerate(graph.edges):
        a=.5*w[j]; p[g,g]-=a; p[h,h]-=a
        p[g,h]+=a*graph.signs[j]; p[h,g]+=a*graph.signs[j]
    return p,gate,context


def lifted_operator(hidden,params,graph,mode='dynamic'):
    """Explicit positive 2G operator for inspection; production uses signed G form."""
    G=len(graph.ratio); _,gate,_=_operator(hidden,params,graph,mode,G)
    p=np.eye(2*G)
    for j,(g,h) in enumerate(graph.edges):
        w=0. if mode=='identity' else .5*graph.strengths[j]*gate[j]
        for channel in (0,1):
            a=2*g+channel; b=2*h+(channel if graph.signs[j]>0 else 1-channel)
            p[a,a]-=w; p[b,b]-=w; p[a,b]+=w; p[b,a]+=w
    return p


def exchange_scores(params,x,graph,mode='dynamic'):
    hidden=np.tanh(x@params[0]+params[1]); v=np.tanh(hidden@params[2])
    scores=np.empty_like(v)
    for i in range(len(x)):
        p,_,_=_operator(hidden[i],params,graph,mode,v.shape[1])
        scores[i]=p@(p@v[i])
    return scores,hidden,v


def exchange_objective_gradient(params,x,y,mask,groups,scene_ids,mean_counts,graph,mode='dynamic',ridge=0.):
    mask=np.asarray(mask,bool); weights=observed_weights(y,mask,groups)
    z,hidden,v=exchange_scores(params,x,graph,mode)
    pred,prob=allocate_scores(z,scene_ids,mean_counts)
    cov=np.zeros_like(pred); cov[mask]=weights[mask]*(pred[mask]-np.asarray(y)[mask])
    dz=allocation_score_gradient(pred,prob,cov,scene_ids)
    dv=np.empty_like(v); dh_gate=np.zeros_like(hidden)
    dB=np.zeros_like(params[3]); db=np.zeros_like(params[4])
    for i in range(len(x)):
        p,gate,context=_operator(hidden[i],params,graph,mode,v.shape[1])
        states=(v[i],p@v[i]); grad=dz[i].copy(); dw=np.zeros(len(graph.edges))
        for state in reversed(states):
            for j,(g,h) in enumerate(graph.edges):
                sign=graph.signs[j]
                dw[j]+=-.5*(grad[g]-sign*grad[h])*(state[g]-sign*state[h])
            grad=p.T@grad
        dv[i]=grad
        if mode!='identity':
            dt=dw*graph.strengths*gate*(1-gate)
            edge_sum=dt@graph.descriptors
            dB+=np.outer(context,edge_sum); db[0]+=dt.sum()
            if mode=='dynamic': dh_gate[i]=params[3]@edge_sum
    pre=dv*(1-v*v)
    dh=(pre@params[2].T+dh_gate)*(1-hidden*hidden)
    grads=(x.T@dh,dh.sum(0),hidden.T@pre,dB,db)
    # Ridge on body and B, not scalar gate logit; identity has no gate penalty.
    penalized=(True,True,True,mode!='identity',False)
    grads=tuple(g+ridge*p if use else g for g,p,use in zip(grads,params,penalized))
    obj=raw_risk(y,pred,mask,groups)+ridge/2*sum(float(np.sum(p*p)) for p,use in zip(params,penalized) if use)
    if not np.isfinite(obj) or any(not np.isfinite(g).all() for g in grads):
        raise FloatingPointError('nonfinite exchange objective or gradient')
    return obj,grads


@dataclass(frozen=True)
class MolecularExchangeField:
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    gene_ids: tuple
    mean_counts: np.ndarray
    graph: ExchangeGraph
    alpha: float
    config: SpatialConfig
    mode: str = 'dynamic'

    def __post_init__(self):
        object.__setattr__(self,'params',tuple(frozen(p) for p in self.params))
        for name in ('mean','scale','mean_counts'):
            object.__setattr__(self,name,frozen(getattr(self,name)))
        if self.mode not in ('dynamic','static','identity') or not 0<=self.alpha<=1:
            raise ValueError('valid mode and convex alpha required')
        F,H,G=len(self.feature_ids),self.config.hidden,len(self.gene_ids)
        if tuple(p.shape for p in self.params)!=((F,H),(H,),(H,G),(H,4),(1,)):
            raise ValueError('exchange parameter shapes')
        if self.mean.shape!=(F,) or self.scale.shape!=(F,) or self.mean_counts.shape!=(G,) or self.graph.ratio.shape!=(G,):
            raise ValueError('exchange fitted state dimensions')
        if not all(np.isfinite(a).all() for a in (*self.params,self.mean,self.scale,self.mean_counts)) or (self.scale<=0).any() or (self.mean_counts<0).any():
            raise ValueError('finite fitted state required')

    def predict_scene(self,features,*,scene_id,complete_row_ids):
        if not isinstance(features,FixedFeatures) or features.feature_ids!=self.feature_ids or features.base_reference!=self.base_reference:
            raise ValueError('frozen image identity mismatch')
        if not scene_id or tuple(complete_row_ids)!=features.row_ids:
            raise ValueError('full declared scene required; slice ScenePrediction')
        x=(features.values-self.mean)/self.scale
        z=exchange_scores(self.params,x,self.graph,self.mode)[0]
        pred=allocate_scores(z,(scene_id,)*len(x),self.mean_counts)[0]
        return ScenePrediction(features.row_ids,(1-self.alpha)*self.mean_counts+self.alpha*pred,scene_id)

    def save(self,path):
        meta=dict(feature_ids=self.feature_ids,base_reference=asdict(self.base_reference),gene_ids=self.gene_ids,
                  alpha=self.alpha,config=asdict(self.config),mode=self.mode,K=2,schema='molecular_exchange.v1')
        arrays={f'p{i}':p for i,p in enumerate(self.params)}
        arrays.update(mean=self.mean,scale=self.scale,mean_counts=self.mean_counts,ratio=self.graph.ratio,
                      support=self.graph.support,metadata=np.array(json.dumps(meta,allow_nan=False)))
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.tmp')
        with temporary.open('wb') as handle: np.savez_compressed(handle,**arrays)
        temporary.replace(path)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['schema']!='molecular_exchange.v1' or m['K']!=2: raise ValueError('exchange schema')
            graph=build_graph(d['ratio'],d['support'],d['mean_counts'])
            return cls(tuple(d[f'p{i}'] for i in range(5)),d['mean'],d['scale'],tuple(m['feature_ids']),
                       BaseReference(**m['base_reference']),tuple(m['gene_ids']),d['mean_counts'],graph,m['alpha'],SpatialConfig(**m['config']),m['mode'])


def _validate_scenes(batch,scene_ids):
    if len(scene_ids)!=len(batch.row_ids) or any(not s for s in scene_ids): raise ValueError('scene IDs required')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1: raise ValueError('scene spans groups')


def fit_exchange_field(batch,scene_ids,program_ratio,reference_support=None,config=SpatialConfig(),mode='dynamic'):
    _validate_scenes(batch,scene_ids)
    observed_weights(batch.targets,batch.mask,batch.groups)
    support=np.ones(len(batch.gene_ids),bool) if reference_support is None else reference_support
    mu=_group_mean(batch); graph=build_graph(program_ratio,support,mu)
    mean=batch.features.values.mean(0); scale=batch.features.values.std(0); scale=np.where(scale>0,scale,1.)
    x=(batch.features.values-mean)/scale; F=x.shape[1]; H=config.hidden; G=len(mu)
    rng=np.random.default_rng(config.seed)
    # Exact old free-gene initialization, including zero W; unlike rank-one's tiny W.
    params=(rng.normal(0,1/np.sqrt(F),(F,H)),np.zeros(H),np.zeros((H,G)),np.zeros((H,4)),np.array([np.log(.1/.9)]))
    first=[np.zeros_like(p) for p in params]; second=[p.copy() for p in first]
    baseline=np.broadcast_to(mu,batch.targets.shape)
    best=tuple(frozen(p) for p in params); alpha=0.; delta=0.; history=[]
    for step in range(config.steps+1):
        obj,grads=exchange_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,scene_ids,mu,graph,mode,config.ridge)
        if step%config.checkpoint_every==0 or step==config.steps:
            z=exchange_scores(params,x,graph,mode)[0]; pred=allocate_scores(z,scene_ids,mu)[0]
            trial=line_candidate(batch.targets,baseline,pred,batch.mask,batch.groups,config.alpha_ridge)
            history.append(dict(step=step,objective=float(obj),gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads))),**trial))
            if trial['admissible'] and trial['actual_delta']>delta:
                delta,alpha=trial['actual_delta'],trial['alpha']; best=tuple(frozen(p) for p in params)
        if step==config.steps: break
        new=[]
        for j,(p,g) in enumerate(zip(params,grads)):
            first[j]=.9*first[j]+.1*g; second[j]=.999*second[j]+.001*g*g
            new.append(p-config.learning_rate*(first[j]/(1-.9**(step+1)))/(np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        params=tuple(new)
    model=MolecularExchangeField(best,mean,scale,batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,mu,graph,alpha,config,mode)
    history.append(dict(event='work',adam_updates=config.steps,joint_backwards=config.steps+1,K=2,
                        parameters=sum(p.size for p in params),edges=len(graph.edges),mode=mode,
                        allocation_initialization='old_freegene_zero_W',graph_memory='row_streamed_G_squared'))
    return SpatialFitResult(model,history,'COMPLETE' if alpha>0 else 'STALLED_VALID')


def fit_transfer_exchange_field(batch,scene_ids,program_ratio,reference_support=None,config=SpatialConfig(),mode='dynamic'):
    _validate_scenes(batch,scene_ids); groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('at least two fitting groups required')
    predictions=np.empty_like(batch.targets); baselines=np.empty_like(batch.targets); folds=[]
    for group in groups:
        train=np.array([g!=group for g in batch.groups]); held=~train
        fit=fit_exchange_field(_subset(batch,train),tuple(s for s,k in zip(scene_ids,train) if k),program_ratio,reference_support,config,mode)
        baselines[held]=fit.model.mean_counts
        for scene in dict.fromkeys(s for s,k in zip(scene_ids,held) if k):
            rows=np.array([s==scene for s in scene_ids]) & held; part=_subset(batch,rows)
            predictions[rows]=fit.model.predict_scene(part.features,scene_id=scene,complete_row_ids=part.row_ids).values
        folds.append(dict(held_group=group,status=fit.status,selected_alpha=fit.model.alpha,
                          baseline_mean=fit.model.mean_counts.tolist(),feature_mean=fit.model.mean.tolist(),feature_scale=fit.model.scale.tolist(),history=fit.history))
    trial=line_candidate(batch.targets,baselines,predictions,batch.mask,batch.groups,config.alpha_ridge)
    gamma=trial['alpha'] if trial['admissible'] else 0.
    refit=fit_exchange_field(batch,scene_ids,program_ratio,reference_support,config,mode)
    model=replace(refit.model,alpha=refit.model.alpha*gamma)
    history=[dict(event='group_transfer',folds=folds,transfer_alpha=gamma,**trial),
             dict(event='all_F_refit',history=refit.history,refit_alpha=refit.model.alpha,total_fits=len(groups)+1)]
    result=SpatialFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',frozen(predictions),frozen(baselines),batch.mask)
    result.crossfit_row_ids=tuple(batch.row_ids)
    result.crossfit_groups=tuple(batch.groups)
    result.crossfit_scene_ids=tuple(scene_ids)
    result.crossfit_targets=frozen(batch.targets)
    return result


def save_exchange_result(result,directory):
    """Persist prediction-only model separately from training evidence/CF arrays."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    result.model.save(directory/'model.npz')
    meta=dict(status=result.status,history=result.history,
              crossfit_arrays=result.crossfit_predictions is not None)
    temporary=directory/'history.json.tmp'
    temporary.write_text(json.dumps(meta,allow_nan=False,indent=2),encoding='utf-8')
    temporary.replace(directory/'history.json')
    if result.crossfit_predictions is not None:
        temporary=directory/'crossfit.npz.tmp'
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,predictions=result.crossfit_predictions,
                                baselines=result.crossfit_baselines,mask=result.crossfit_mask,
                                targets=result.crossfit_targets,
                                row_ids=np.asarray(result.crossfit_row_ids),groups=np.asarray(result.crossfit_groups),
                                scene_ids=np.asarray(result.crossfit_scene_ids),gene_ids=np.asarray(result.model.gene_ids))
        temporary.replace(directory/'crossfit.npz')

