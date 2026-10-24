"""Strong direct same-information control for signed molecular exchange.

h=tanh(xU+a); t_ig=tanh(h_i A+m_g B+E_g+c)
z_ig=tanh(h_i W_g+t_ig v). The unrestricted W path contains ordinary
free-gene allocation exactly when v=0. E is a learned gene-specific embedding;
no graph, RNA query input, or detached image-to-conditioning path is used.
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
class ConditioningConfig:
    width: int = 8
    row_block: int = 128

    def __post_init__(self):
        if any(not isinstance(v,int) or isinstance(v,bool) or v<1 for v in (self.width,self.row_block)):
            raise ValueError('positive integer conditioning width and exact-forward row block required')


def gene_metadata(ratio,support,mean_counts):
    """Fixed ratio/sign/support information plus the same fold-local budget support.

    Signed log1p magnitude retains absolute reference scale; scaled ratio retains
    relative scale. Neither clipping nor outcome-derived gene descriptors occur.
    Unsupported nonfinite ratios become zero, as in the exchange reference.
    """
    r=np.asarray(ratio,float); support=np.asarray(support,bool); mu=np.asarray(mean_counts,float)
    if r.ndim!=1 or r.shape!=support.shape or r.shape!=mu.shape or not len(r):
        raise ValueError('aligned nonempty reference and gene budgets required')
    if not np.isfinite(mu).all() or (mu<0).any() or not np.isfinite(r[support]).all():
        raise ValueError('finite supported reference and nonnegative budgets required')
    r=np.where(support,r,0.)
    active=support & (r!=0) & (mu>0)
    scale=float(np.max(np.abs(r[active]))) if active.any() else 0.
    relative=np.zeros_like(r)
    if scale>0: relative[active]=r[active]/scale
    metadata=np.column_stack((relative,np.sign(r)*np.log1p(np.abs(r)),np.sign(r),support,mu>0))
    return frozen(metadata),frozen(r)


def initialize_parameters(feature_count,hidden,gene_count,conditioning,seed):
    rng=np.random.default_rng(seed); J=conditioning.width
    # The U draw and W=0 reproduce exchange/free-gene initialization exactly.
    return (rng.normal(0,1/np.sqrt(feature_count),(feature_count,hidden)),np.zeros(hidden),
            np.zeros((hidden,gene_count)),rng.normal(0,1/np.sqrt(hidden),(hidden,J)),
            rng.normal(0,1/np.sqrt(5),(5,J)),np.zeros((gene_count,J)),np.zeros(J),np.zeros(J))


def conditioned_scores(params,x,metadata,row_block=128):
    if not isinstance(row_block,int) or row_block<1: raise ValueError('positive row block required')
    U,a,W,A,B,E,c,v=params
    hidden=np.tanh(x@U+a); scores=np.empty((len(x),W.shape[1]))
    gene_offset=metadata@B+E+c
    for start in range(0,len(x),row_block):
        rows=slice(start,start+row_block)
        t=np.tanh((hidden[rows]@A)[:,None,:]+gene_offset[None,:,:])
        scores[rows]=np.tanh(hidden[rows]@W+t@v)
    return scores,hidden


def conditioned_objective_gradient(params,x,y,mask,groups,scene_ids,mean_counts,metadata,ridge=0.,row_block=128):
    if not np.isfinite(ridge) or ridge<0: raise ValueError('nonnegative finite ridge required')
    mask=np.asarray(mask,bool); weights=observed_weights(y,mask,groups)
    z,h=conditioned_scores(params,x,metadata,row_block)
    pred,prob=allocate_scores(z,scene_ids,mean_counts)
    cov=np.zeros_like(pred); cov[mask]=weights[mask]*(pred[mask]-np.asarray(y)[mask])
    dq=allocation_score_gradient(pred,prob,cov,scene_ids)*(1-z*z)
    U,a,W,A,B,E,c,v=params
    dW=h.T@dq; dh=dq@W.T
    dA=np.zeros_like(A); dB=np.zeros_like(B); dE=np.zeros_like(E)
    dc=np.zeros_like(c); dv=np.zeros_like(v); gene_offset=metadata@B+E+c
    for start in range(0,len(x),row_block):
        rows=slice(start,start+row_block)
        t=np.tanh((h[rows]@A)[:,None,:]+gene_offset[None,:,:])
        dv+=np.einsum('ng,ngj->j',dq[rows],t)
        dt=dq[rows,:,None]*v[None,None,:]*(1-t*t)
        by_row=dt.sum(1); by_gene=dt.sum(0)
        dA+=h[rows].T@by_row; dh[rows]+=by_row@A.T
        dB+=metadata.T@by_gene; dE+=by_gene; dc+=by_gene.sum(0)
    body=dh*(1-h*h)
    grads=(x.T@body,body.sum(0),dW,dA,dB,dE,dc,dv)
    # Penalize all direct-control parameters; no unpenalized gene branch.
    grads=tuple(g+ridge*p for g,p in zip(grads,params))
    objective=raw_risk(y,pred,mask,groups)+ridge/2*sum(float(np.sum(p*p)) for p in params)
    if not np.isfinite(objective) or any(not np.isfinite(g).all() for g in grads):
        raise FloatingPointError('nonfinite direct conditioned objective/gradient')
    return objective,grads


def computation_disclosure(F,H,G,J,N=None,row_block=128):
    return dict(parameters=F*H+H+H*G+J*(H+5+G+2),
        exchange_dynamic_parameters=F*H+H+H*G+4*H+1,
        freegene_parameters=F*H+H+H*G,metadata_columns=5,conditioning_width=J,
        forward='exact row blocks, no graph, approximation, truncation or stochastic subsampling',
        forward_cost='O(NFH + NHG + NHJ + NGJ + G*5J)',
        reverse_cost='same asymptotic order; one complete scene-coupled reverse pass',
        working_memory='O(N(F+H+G) + min(N,row_block)*G*J + GJ), excluding input/optimizer state',
        row_block=row_block,rows=N,conditioned_activation_elements_max=None if N is None else min(N,row_block)*G*J,
        initialization='exchange-identical U and zero W; random A/B, E=c=v=0; constant logits initially',
        ridge='all U,a,W,A,B,E,c,v; exchange scalar gate intercept is unpenalized, explicitly not identical penalty geometry')


@dataclass(frozen=True)
class GeneConditionedField:
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    gene_ids: tuple
    mean_counts: np.ndarray
    ratio: np.ndarray
    reference_support: np.ndarray
    alpha: float
    config: SpatialConfig
    conditioning: ConditioningConfig = ConditioningConfig()

    def __post_init__(self):
        object.__setattr__(self,'params',tuple(frozen(p) for p in self.params))
        for name in ('mean','scale','mean_counts','ratio'):
            object.__setattr__(self,name,frozen(getattr(self,name)))
        support=np.asarray(self.reference_support,bool)
        support=np.frombuffer(support.tobytes(),dtype=bool).reshape(support.shape)
        object.__setattr__(self,'reference_support',support)
        F,H,G,J=len(self.feature_ids),self.config.hidden,len(self.gene_ids),self.conditioning.width
        if tuple(p.shape for p in self.params)!=((F,H),(H,),(H,G),(H,J),(5,J),(G,J),(J,),(J,)):
            raise ValueError('conditioned field parameter shapes')
        if self.mean.shape!=(F,) or self.scale.shape!=(F,) or self.mean_counts.shape!=(G,):
            raise ValueError('conditioned fitted scaler/budget shapes')
        if not all(np.isfinite(v).all() for v in (*self.params,self.mean,self.scale,self.mean_counts)) or (self.scale<=0).any() or not 0<=self.alpha<=1:
            raise ValueError('finite conditioned state and convex alpha required')
        gene_metadata(self.ratio,support,self.mean_counts)

    def predict_scene(self,features,*,scene_id,complete_row_ids):
        if not isinstance(features,FixedFeatures) or features.feature_ids!=self.feature_ids or features.base_reference!=self.base_reference:
            raise ValueError('frozen image identity mismatch')
        if not scene_id or tuple(complete_row_ids)!=features.row_ids:
            raise ValueError('full declared scene required; slice the returned ScenePrediction')
        metadata,_=gene_metadata(self.ratio,self.reference_support,self.mean_counts)
        z=conditioned_scores(self.params,(features.values-self.mean)/self.scale,metadata,self.conditioning.row_block)[0]
        pred=allocate_scores(z,(scene_id,)*len(z),self.mean_counts)[0]
        return ScenePrediction(features.row_ids,(1-self.alpha)*self.mean_counts+self.alpha*pred,scene_id)

    def save(self,path):
        meta=dict(schema='gene_conditioned_field.v1',feature_ids=self.feature_ids,
            base_reference=asdict(self.base_reference),gene_ids=self.gene_ids,alpha=self.alpha,
            config=asdict(self.config),conditioning=asdict(self.conditioning))
        arrays={f'p{i}':p for i,p in enumerate(self.params)}
        arrays.update(mean=self.mean,scale=self.scale,mean_counts=self.mean_counts,ratio=self.ratio,
            reference_support=self.reference_support,metadata=np.array(json.dumps(meta,allow_nan=False)))
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_name(path.name+'.tmp')
        with temporary.open('wb') as handle: np.savez_compressed(handle,**arrays)
        temporary.replace(path)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
            if meta['schema']!='gene_conditioned_field.v1': raise ValueError('conditioned model schema')
            return cls(tuple(data[f'p{i}'] for i in range(8)),data['mean'],data['scale'],tuple(meta['feature_ids']),
                BaseReference(**meta['base_reference']),tuple(meta['gene_ids']),data['mean_counts'],data['ratio'],
                data['reference_support'],meta['alpha'],SpatialConfig(**meta['config']),ConditioningConfig(**meta['conditioning']))


def _validate_scenes(batch,scene_ids):
    if len(scene_ids)!=len(batch.row_ids) or any(not isinstance(s,str) or not s for s in scene_ids):
        raise ValueError('aligned nonempty scene identities required')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1: raise ValueError('scene spans groups')


def fit_gene_conditioned_field(batch,scene_ids,program_ratio,reference_support=None,config=SpatialConfig(),conditioning=ConditioningConfig()):
    _validate_scenes(batch,scene_ids); observed_weights(batch.targets,batch.mask,batch.groups)
    support=np.ones(len(batch.gene_ids),bool) if reference_support is None else np.asarray(reference_support,bool)
    mu=_group_mean(batch); metadata,ratio=gene_metadata(program_ratio,support,mu)
    mean=batch.features.values.mean(0); scale=batch.features.values.std(0); scale=np.where(scale>0,scale,1.)
    x=(batch.features.values-mean)/scale
    params=initialize_parameters(x.shape[1],config.hidden,len(mu),conditioning,config.seed)
    first=[np.zeros_like(p) for p in params]; second=[p.copy() for p in first]
    baseline=np.broadcast_to(mu,batch.targets.shape)
    best=tuple(frozen(p) for p in params); alpha=0.; delta=0.; history=[]
    for step in range(config.steps+1):
        objective,grads=conditioned_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,scene_ids,
            mu,metadata,config.ridge,conditioning.row_block)
        if step%config.checkpoint_every==0 or step==config.steps:
            pred=allocate_scores(conditioned_scores(params,x,metadata,conditioning.row_block)[0],scene_ids,mu)[0]
            trial=line_candidate(batch.targets,baseline,pred,batch.mask,batch.groups,config.alpha_ridge)
            history.append(dict(step=step,objective=float(objective),gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads))),**trial))
            if trial['admissible'] and trial['actual_delta']>delta:
                delta,alpha=trial['actual_delta'],trial['alpha']; best=tuple(frozen(p) for p in params)
        if step==config.steps: break
        new=[]
        for j,(p,g) in enumerate(zip(params,grads)):
            first[j]=.9*first[j]+.1*g; second[j]=.999*second[j]+.001*g*g
            new.append(p-config.learning_rate*(first[j]/(1-.9**(step+1)))/(np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        params=tuple(new)
    model=GeneConditionedField(best,mean,scale,batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,
        mu,ratio,support,alpha,config,conditioning)
    history.append(dict(event='work',adam_updates=config.steps,joint_backwards=config.steps+1,
        **computation_disclosure(x.shape[1],config.hidden,len(mu),conditioning.width,len(x),conditioning.row_block)))
    return SpatialFitResult(model,history,'COMPLETE' if alpha>0 else 'STALLED_VALID')


def fit_transfer_gene_conditioned_field(batch,scene_ids,program_ratio,reference_support=None,config=SpatialConfig(),conditioning=ConditioningConfig()):
    _validate_scenes(batch,scene_ids); groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('at least two fitting groups required')
    predictions=np.empty_like(batch.targets); baselines=np.empty_like(batch.targets); folds=[]; models=[]
    for group in groups:
        keep=np.array([g!=group for g in batch.groups]); held=~keep
        fitted=fit_gene_conditioned_field(_subset(batch,keep),tuple(s for s,k in zip(scene_ids,keep) if k),
            program_ratio,reference_support,config,conditioning)
        models.append(fitted.model); baselines[held]=fitted.model.mean_counts
        for scene in dict.fromkeys(s for s,k in zip(scene_ids,held) if k):
            rows=np.array([s==scene for s in scene_ids]) & held; part=_subset(batch,rows)
            predictions[rows]=fitted.model.predict_scene(part.features,scene_id=scene,complete_row_ids=part.row_ids).values
        folds.append(dict(held_group=group,fit_groups=list(dict.fromkeys(g for g,k in zip(batch.groups,keep) if k)),
            status=fitted.status,selected_alpha=fitted.model.alpha,baseline_mean=fitted.model.mean_counts.tolist(),
            feature_mean=fitted.model.mean.tolist(),feature_scale=fitted.model.scale.tolist(),history=fitted.history))
    trial=line_candidate(batch.targets,baselines,predictions,batch.mask,batch.groups,config.alpha_ridge)
    gamma=trial['alpha'] if trial['admissible'] else 0.
    refit=fit_gene_conditioned_field(batch,scene_ids,program_ratio,reference_support,config,conditioning)
    model=replace(refit.model,alpha=refit.model.alpha*gamma)
    history=[dict(event='group_transfer',folds=folds,transfer_alpha=gamma,**trial),
        dict(event='all_F_refit',history=refit.history,refit_alpha=refit.model.alpha,total_fits=len(groups)+1)]
    result=SpatialFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',frozen(predictions),frozen(baselines),batch.mask)
    result.crossfit_row_ids=tuple(batch.row_ids); result.crossfit_groups=tuple(batch.groups)
    result.crossfit_scene_ids=tuple(scene_ids); result.crossfit_targets=frozen(batch.targets)
    result.fold_models=tuple(models); result.unshrunk_refit_model=refit.model
    return result


def save_gene_conditioned_result(result,directory):
    """Prediction state is target-free; CF selection evidence is separate."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    result.model.save(directory/'model.npz')
    meta=dict(status=result.status,history=result.history,crossfit_arrays=result.crossfit_predictions is not None,
        interpretation='Adaptive F development; transfer-shrink-selected CF risk is selection risk, not independent assessment')
    temporary=directory/'history.json.tmp'
    temporary.write_text(json.dumps(meta,allow_nan=False,indent=2),encoding='utf8'); temporary.replace(directory/'history.json')
    if result.crossfit_predictions is not None:
        for i,model in enumerate(result.fold_models): model.save(directory/f'fold_{i}_model.npz')
        result.unshrunk_refit_model.save(directory/'all_F_unshrunk_model.npz')
        alpha=result.history[0]['transfer_alpha']
        temporary=directory/'crossfit.npz.tmp'
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,predictions=result.crossfit_predictions,baselines=result.crossfit_baselines,
                selected=result.crossfit_baselines+alpha*(result.crossfit_predictions-result.crossfit_baselines),
                transfer_alpha=alpha,mask=result.crossfit_mask,targets=result.crossfit_targets,
                row_ids=np.asarray(result.crossfit_row_ids),groups=np.asarray(result.crossfit_groups),
                scene_ids=np.asarray(result.crossfit_scene_ids),gene_ids=np.asarray(result.model.gene_ids))
        temporary.replace(directory/'crossfit.npz')
