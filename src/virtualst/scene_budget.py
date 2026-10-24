"""Separate H-only scene means with group-held shrinkage toward pooled counts.

Initial scope: one complete scene per reported group. This estimates captured
native means, not molecules/cells/capture efficiency. Allocation cannot update
this fitted state: the model exports only an explicit ordered gene-mean vector.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
from .stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch
from .stagewise_native_risk.core import frozen, line_candidate


@dataclass(frozen=True)
class BudgetConfig:
    ridge: float = 1.
    shrink_ridge: float = 0.

    def __post_init__(self):
        if not np.isfinite([self.ridge,self.shrink_ridge]).all() or self.ridge<=0 or self.shrink_ridge<0:
            raise ValueError('positive finite fixed ridge and nonnegative shrink ridge required')


def scene_descriptor(features, *, scene_id, complete_row_ids):
    """Mean and population SD of every image descriptor in the declared scene."""
    if not isinstance(features,FixedFeatures) or not scene_id or tuple(complete_row_ids)!=features.row_ids:
        raise ValueError('complete identified H scene required')
    if not len(features.row_ids):
        raise ValueError('empty scene')
    return frozen(np.concatenate([features.values.mean(0),features.values.std(0)]))


@dataclass(frozen=True)
class SceneBudget:
    feature_ids: tuple
    base_reference: BaseReference
    gene_ids: tuple
    descriptor_mean: np.ndarray
    descriptor_scale: np.ndarray
    target_mean: np.ndarray
    target_scale: np.ndarray
    coefficients: np.ndarray
    eta: float
    config: BudgetConfig
    fit_groups: tuple
    status: str = 'COMPLETE'

    def __post_init__(self):
        for name in ('feature_ids','gene_ids','fit_groups'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        for name in ('descriptor_mean','descriptor_scale','target_mean','target_scale','coefficients'):
            object.__setattr__(self,name,frozen(getattr(self,name)))
        p,g=2*len(self.feature_ids),len(self.gene_ids)
        if (self.descriptor_mean.shape!=(p,) or self.descriptor_scale.shape!=(p,)
                or self.target_mean.shape!=(g,) or self.target_scale.shape!=(g,)
                or self.coefficients.shape!=(p,g) or not 0<=self.eta<=1
                or not all(np.isfinite(getattr(self,n)).all() for n in
                           ('descriptor_mean','descriptor_scale','target_mean','target_scale','coefficients'))
                or (self.descriptor_scale<=0).any() or (self.target_scale<=0).any() or (self.target_mean<0).any()):
            raise ValueError('finite aligned frozen scene budget state required')

    def _candidate(self,descriptor):
        x=(np.asarray(descriptor)-self.descriptor_mean)/self.descriptor_scale/np.sqrt(len(self.descriptor_mean))
        return np.maximum(0.,self.target_mean+(x@self.coefficients)*self.target_scale)

    def predict_scene(self,features,*,scene_id,complete_row_ids):
        if features.feature_ids!=self.feature_ids or features.base_reference!=self.base_reference:
            raise ValueError('scene descriptor identity mismatch')
        descriptor=scene_descriptor(features,scene_id=scene_id,complete_row_ids=complete_row_ids)
        candidate=self._candidate(descriptor)
        return frozen((1-self.eta)*self.target_mean+self.eta*candidate)

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        metadata=dict(schema='virtualst.scene_budget.v1',feature_ids=self.feature_ids,
                      base_reference=asdict(self.base_reference),gene_ids=self.gene_ids,
                      eta=self.eta,config=asdict(self.config),fit_groups=self.fit_groups,status=self.status,
                      units='expected captured counts per native support',descriptor='whole-scene mean and population SD')
        with path.open('wb') as stream:
            np.savez_compressed(stream,descriptor_mean=self.descriptor_mean,descriptor_scale=self.descriptor_scale,
                                target_mean=self.target_mean,target_scale=self.target_scale,coefficients=self.coefficients,
                                metadata=np.array(json.dumps(metadata,allow_nan=False)))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as saved:
            meta=json.loads(str(saved['metadata']))
            if meta['schema']!='virtualst.scene_budget.v1': raise ValueError('scene budget schema')
            return cls(tuple(meta['feature_ids']),BaseReference(**meta['base_reference']),tuple(meta['gene_ids']),
                       saved['descriptor_mean'],saved['descriptor_scale'],saved['target_mean'],saved['target_scale'],
                       saved['coefficients'],meta['eta'],BudgetConfig(**meta['config']),tuple(meta['fit_groups']),meta['status'])


@dataclass
class BudgetFit:
    model: SceneBudget
    history: list
    status: str
    cv_predictions: np.ndarray
    cv_baselines: np.ndarray
    group_targets: np.ndarray
    group_ids: tuple


def _group_summaries(batch,scene_ids):
    if not isinstance(batch,NativeBatch) or len(scene_ids)!=len(batch.row_ids):
        raise ValueError('aligned native batch and complete scene IDs required')
    scenes=tuple(scene_ids); groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('at least two reported fitting groups required')
    if any(not isinstance(s,str) or not s for s in scenes): raise ValueError('nonempty scene IDs required')
    if len(set(scenes))!=len(groups): raise ValueError('initial scene-budget scope requires one complete scene per group')
    descriptors=[]; targets=[]; scene_names=[]; observed=[]
    for group in groups:
        rows=np.array([g==group for g in batch.groups]); selected=set(s for s,k in zip(scenes,rows) if k)
        if len(selected)!=1: raise ValueError('a fitting group must be exactly one complete scene')
        scene=next(iter(selected))
        if any(g!=group for g,s in zip(batch.groups,scenes) if s==scene): raise ValueError('scene spans groups')
        mask=batch.mask[rows]; y=batch.targets[rows]
        if (not mask.any(axis=0).all() or not np.isfinite(y[mask]).all() or (y[mask]<0).any()):
            raise ValueError('each group/gene requires finite nonnegative observed native counts')
        values=batch.features.values[rows]
        descriptors.append(np.concatenate([values.mean(0),values.std(0)]))
        targets.append([float(y[:,j][mask[:,j]].mean()) for j in range(y.shape[1])])
        observed.append(mask.sum(0).tolist()); scene_names.append(scene)
    return np.asarray(descriptors),np.asarray(targets),groups,tuple(scene_names),observed


def _fit_ridge(descriptors,targets,groups,batch,config):
    xm=descriptors.mean(0); xs=descriptors.std(0); xs=np.where(xs>0,xs,1.)
    ym=targets.mean(0); ys=targets.std(0); ys=np.where(ys>0,ys,1.)
    x=(descriptors-xm)/xs/np.sqrt(descriptors.shape[1]); y=(targets-ym)/ys
    # min ||Ystd-Xstd B||_F²/(2D) + ridge*||B||_F²/2; solve D-by-D.
    coefficients=x.T@np.linalg.solve(x@x.T+len(x)*config.ridge*np.eye(len(x)),y)
    return SceneBudget(batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,
                       xm,xs,ym,ys,coefficients,1.,config,groups)


def fit_scene_budget(batch,scene_ids,config=BudgetConfig()):
    """D held-group ridge fits + one all-F refit, one fixed raw-risk eta.

    Descriptor and target scalers are rebuilt solely within each fitting fold.
    Held-group count means supervise eta, never query-time inference. Pooled
    means and unshrunk candidates are saved for independent rescore. No H input.
    """
    descriptors,targets,groups,scenes,counts=_group_summaries(batch,scene_ids)
    predictions=np.empty_like(targets); baselines=np.empty_like(targets); folds=[]
    for i,group in enumerate(groups):
        keep=np.arange(len(groups))!=i; fit_groups=tuple(g for j,g in enumerate(groups) if j!=i)
        model=_fit_ridge(descriptors[keep],targets[keep],fit_groups,batch,config)
        predictions[i]=model._candidate(descriptors[i]); baselines[i]=model.target_mean
        folds.append(dict(held_group=group,fit_groups=fit_groups,descriptor_mean=model.descriptor_mean.tolist(),
                          descriptor_scale=model.descriptor_scale.tolist(),target_mean=model.target_mean.tolist(),
                          target_scale=model.target_scale.tolist(),status='COMPLETE'))
    trial=line_candidate(targets,baselines,predictions,np.ones_like(targets,bool),groups,config.shrink_ridge)
    eta=trial['alpha'] if trial['admissible'] else 0.
    status='COMPLETE' if eta>0 else 'STALLED_VALID'
    refit=_fit_ridge(descriptors,targets,groups,batch,config)
    model=replace(refit,eta=eta,status=status)
    history=[dict(event='group_scene_summaries',groups=groups,scenes=scenes,observed_gene_entries=counts),
             dict(event='held_group_ridge',folds=folds),
             dict(event='held_group_shrinkage',eta=eta,**trial),
             dict(event='all_F_refit',fits=len(groups)+1,linear_solves=len(groups)+1,
                  optimizer_steps=0,ridge=config.ridge,target_units='mean observed captured count per native support')]
    return BudgetFit(model,history,status,frozen(predictions),frozen(baselines),frozen(targets),groups)
