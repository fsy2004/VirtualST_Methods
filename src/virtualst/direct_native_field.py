"""Unbounded positive H-only native-count MLP; no reference-bank memory.

h=softplus(xU+a), m_g=softplus(hW_g+b_g+inverse_softplus(mu_g)).
All-zero fitted genes remain exactly zero. Positive-budget gene outputs and
scene means have no fixed upper bound or normalization. Width defaults to32,
not a claim of capacity/work/penalty matching the retrieval model.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
from .molecular_spatial_field import SpatialConfig, SpatialFitResult, ScenePrediction, _group_mean, _subset
from .stagewise_native_risk import FixedFeatures, BaseReference
from .stagewise_native_risk.core import frozen, observed_weights, raw_risk, line_candidate

DEFAULT_CONFIG=SpatialConfig(hidden=32)


def softplus(value):
    return np.logaddexp(0.,value)


def _sigmoid(value):
    return np.exp(-np.logaddexp(0.,-value))


def mean_offset(mean_counts):
    mean=np.asarray(mean_counts,float)
    if mean.ndim!=1 or not len(mean) or not np.isfinite(mean).all() or (mean<0).any():
        raise ValueError('nonempty finite nonnegative native means required')
    offset=np.zeros_like(mean); active=mean>0
    # x+log(1-exp(-x)) is stable for both tiny and very large positive x.
    offset[active]=mean[active]+np.log(-np.expm1(-mean[active]))
    return offset,active


def direct_native_predictions(params,x,mean_counts):
    U,a,W,b=params; offset,active=mean_offset(mean_counts)
    pre=x@U+a; hidden=softplus(pre); logits=hidden@W+b+offset
    prediction=softplus(logits); prediction[:,~active]=0.
    return prediction,hidden,pre,logits


def direct_native_objective_gradient(params,x,y,mask,groups,mean_counts,ridge=0.):
    if not np.isfinite(ridge) or ridge<0: raise ValueError('finite nonnegative ridge required')
    mask=np.asarray(mask,bool); weights=observed_weights(y,mask,groups)
    pred,hidden,pre,logits=direct_native_predictions(params,x,mean_counts)
    cov=np.zeros_like(pred); cov[mask]=weights[mask]*(pred[mask]-np.asarray(y)[mask])
    dlogit=cov*_sigmoid(logits); dlogit[:,np.asarray(mean_counts)==0]=0.
    dh=(dlogit@params[2].T)*_sigmoid(pre)
    grads=(x.T@dh,dh.sum(0),hidden.T@dlogit,dlogit.sum(0))
    grads=tuple(g+ridge*p for g,p in zip(grads,params))
    objective=raw_risk(y,pred,mask,groups)+ridge/2*sum(float(np.sum(p*p)) for p in params)
    if not np.isfinite(objective) or any(not np.isfinite(g).all() for g in grads):
        raise FloatingPointError('nonfinite direct native objective/gradient')
    return objective,grads


def direct_native_disclosure(F,H,G,N=None):
    return dict(parameters=F*H+H+H*G+G,hidden=H,rows=N,reference_bank_atoms=0,
        forward_and_reverse_cost='O(NFH+NHG)',working_memory='O(N(F+H+G)), excluding input/optimizer state',
        output='independent softplus counts; no fixed scene mean or universal contrast bound',
        zero_rule='gene with zero fitted mean remains zero, matching no positive fitting support',
        penalty='ridge on U,a,W,b; inverse-softplus fitted mean offset is fixed and unpenalized',
        initialization='seeded normal U/sqrt(F), a=W=b=0, initial candidate equals fitted mean up to roundoff',
        comparison='default hidden32; neither parameter, penalty nor work matched to retrieval; no O(RG) reference bank',
        learning='ordinary supervised full-fitting-group loss; no reference reuse, episodic source exclusion is unnecessary inside this fit')


@dataclass(frozen=True)
class DirectNativeField:
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    gene_ids: tuple
    mean_counts: np.ndarray
    alpha: float
    config: SpatialConfig

    def __post_init__(self):
        object.__setattr__(self,'params',tuple(frozen(p) for p in self.params))
        for name in ('mean','scale','mean_counts'): object.__setattr__(self,name,frozen(getattr(self,name)))
        F,H,G=len(self.feature_ids),self.config.hidden,len(self.gene_ids)
        if tuple(p.shape for p in self.params)!=((F,H),(H,),(H,G),(G,)):
            raise ValueError('direct native parameter dimensions')
        if self.mean.shape!=(F,) or self.scale.shape!=(F,) or self.mean_counts.shape!=(G,):
            raise ValueError('direct native fitted dimensions')
        if not all(np.isfinite(v).all() for v in (*self.params,self.mean,self.scale)) or (self.scale<=0).any() or not 0<=self.alpha<=1:
            raise ValueError('finite direct state and convex alpha required')
        mean_offset(self.mean_counts)

    def predict(self,features):
        if not isinstance(features,FixedFeatures) or features.feature_ids!=self.feature_ids or features.base_reference!=self.base_reference:
            raise ValueError('frozen image identity mismatch')
        pred=direct_native_predictions(self.params,(features.values-self.mean)/self.scale,self.mean_counts)[0]
        if not np.isfinite(pred).all(): raise FloatingPointError('nonfinite direct count prediction')
        return frozen((1-self.alpha)*self.mean_counts+self.alpha*pred)

    def predict_scene(self,features,*,scene_id,complete_row_ids):
        # Compatibility label only: no scene denominator; predict also accepts slices.
        if not scene_id or tuple(complete_row_ids)!=features.row_ids: raise ValueError('declared row IDs mismatch')
        return ScenePrediction(features.row_ids,self.predict(features),scene_id)

    def save(self,path):
        metadata=dict(schema='direct_native_field.v1',feature_ids=self.feature_ids,base_reference=asdict(self.base_reference),
            gene_ids=self.gene_ids,alpha=self.alpha,config=asdict(self.config))
        arrays={f'p{i}':p for i,p in enumerate(self.params)}
        arrays.update(mean=self.mean,scale=self.scale,mean_counts=self.mean_counts,metadata=np.array(json.dumps(metadata,allow_nan=False)))
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_name(path.name+'.tmp')
        with temp.open('wb') as handle: np.savez_compressed(handle,**arrays)
        temp.replace(path)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['schema']!='direct_native_field.v1': raise ValueError('direct native schema')
            return cls(tuple(d[f'p{i}'] for i in range(4)),d['mean'],d['scale'],tuple(m['feature_ids']),
                BaseReference(**m['base_reference']),tuple(m['gene_ids']),d['mean_counts'],m['alpha'],SpatialConfig(**m['config']))


def fit_direct_native_field(batch,config=DEFAULT_CONFIG):
    observed_weights(batch.targets,batch.mask,batch.groups); mu=_group_mean(batch)
    mean=batch.features.values.mean(0); scale=batch.features.values.std(0); scale=np.where(scale>0,scale,1.)
    x=(batch.features.values-mean)/scale; F=x.shape[1]; H=config.hidden; G=len(mu)
    rng=np.random.default_rng(config.seed)
    params=(rng.normal(0,1/np.sqrt(F),(F,H)),np.zeros(H),np.zeros((H,G)),np.zeros(G))
    first=[np.zeros_like(p) for p in params]; second=[p.copy() for p in first]
    baseline=np.broadcast_to(mu,batch.targets.shape); best=tuple(frozen(p) for p in params)
    alpha=0.; delta=0.; history=[]
    for step in range(config.steps+1):
        objective,grads=direct_native_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,mu,config.ridge)
        if step%config.checkpoint_every==0 or step==config.steps:
            pred=direct_native_predictions(params,x,mu)[0]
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
    model=DirectNativeField(best,mean,scale,batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,mu,alpha,config)
    history.append(dict(event='work',adam_updates=config.steps,joint_backwards=config.steps+1,**direct_native_disclosure(F,H,G,len(x))))
    return SpatialFitResult(model,history,'COMPLETE' if alpha>0 else 'STALLED_VALID')


def fit_transfer_direct_native_field(batch,config=DEFAULT_CONFIG,*,scene_ids=None):
    groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('at least two fitting groups required')
    scenes=tuple(batch.groups) if scene_ids is None else tuple(scene_ids)
    if len(scenes)!=len(batch.row_ids) or any(not isinstance(s,str) or not s for s in scenes):
        raise ValueError('aligned provenance scene IDs required')
    for scene in dict.fromkeys(scenes):
        if len({g for g,s in zip(batch.groups,scenes) if s==scene})!=1: raise ValueError('scene spans groups')
    predictions=np.empty_like(batch.targets); baselines=np.empty_like(batch.targets); folds=[]; models=[]
    for group in groups:
        keep=np.array([g!=group for g in batch.groups]); held=~keep
        fit=fit_direct_native_field(_subset(batch,keep),config); models.append(fit.model)
        predictions[held]=fit.model.predict(_subset(batch,held).features); baselines[held]=fit.model.mean_counts
        folds.append(dict(held_group=group,fit_groups=list(dict.fromkeys(g for g,k in zip(batch.groups,keep) if k)),
            selected_alpha=fit.model.alpha,status=fit.status,baseline_mean=fit.model.mean_counts.tolist(),
            feature_mean=fit.model.mean.tolist(),feature_scale=fit.model.scale.tolist(),history=fit.history))
    trial=line_candidate(batch.targets,baselines,predictions,batch.mask,batch.groups,config.alpha_ridge)
    gamma=trial['alpha'] if trial['admissible'] else 0.; refit=fit_direct_native_field(batch,config)
    model=replace(refit.model,alpha=refit.model.alpha*gamma)
    history=[dict(event='group_transfer',folds=folds,transfer_alpha=gamma,**trial),
        dict(event='all_F_refit',history=refit.history,refit_alpha=refit.model.alpha,total_fits=len(groups)+1)]
    result=SpatialFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',frozen(predictions),frozen(baselines),batch.mask)
    result.crossfit_row_ids=tuple(batch.row_ids); result.crossfit_groups=tuple(batch.groups)
    result.crossfit_scene_ids=scenes; result.crossfit_targets=frozen(batch.targets)
    result.fold_models=tuple(models); result.unshrunk_refit_model=refit.model
    return result


def save_direct_native_result(result,directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True); result.model.save(directory/'model.npz')
    meta=dict(status=result.status,history=result.history,crossfit_arrays=result.crossfit_predictions is not None,
        interpretation='Adaptive F development; transfer-selected CF risk is selection risk, not independent assessment')
    temp=directory/'history.json.tmp'; temp.write_text(json.dumps(meta,allow_nan=False,indent=2),encoding='utf8'); temp.replace(directory/'history.json')
    if result.crossfit_predictions is not None:
        for i,model in enumerate(result.fold_models): model.save(directory/f'fold_{i}_model.npz')
        result.unshrunk_refit_model.save(directory/'all_F_unshrunk_model.npz'); gamma=result.history[0]['transfer_alpha']
        temp=directory/'crossfit.npz.tmp'
        with temp.open('wb') as handle:
            np.savez_compressed(handle,predictions=result.crossfit_predictions,baselines=result.crossfit_baselines,
                selected=result.crossfit_baselines+gamma*(result.crossfit_predictions-result.crossfit_baselines),transfer_alpha=gamma,
                targets=result.crossfit_targets,mask=result.crossfit_mask,row_ids=np.asarray(result.crossfit_row_ids),
                groups=np.asarray(result.crossfit_groups),scene_ids=np.asarray(result.crossfit_scene_ids),gene_ids=np.asarray(result.model.gene_ids))
        temp.replace(directory/'crossfit.npz')
