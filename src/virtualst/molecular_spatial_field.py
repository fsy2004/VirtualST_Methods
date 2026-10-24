"""Mean-budget whole-scene allocation of expected native captured counts.

Construction only: neither fixed scene means nor spatial transfer are guaranteed
biologically correct. Normalization couples every row, including unobserved rows.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
from .stagewise_native_risk import FixedFeatures, BaseReference, NativeBatch
from .stagewise_native_risk.core import frozen, observed_weights, raw_risk, line_candidate


@dataclass(frozen=True)
class SpatialConfig:
    hidden: int = 8
    steps: int = 100
    learning_rate: float = .01
    seed: int = 17
    ridge: float = 1e-6
    checkpoint_every: int = 10
    alpha_ridge: float = 0.

    def __post_init__(self):
        if self.hidden < 1 or self.steps < 0 or self.checkpoint_every < 1 or self.learning_rate <= 0:
            raise ValueError('finite spatial configuration')
        if not np.isfinite([self.learning_rate,self.ridge,self.alpha_ridge]).all() or min(self.ridge,self.alpha_ridge)<0:
            raise ValueError('finite nonnegative penalties required')


def program_loading(mean_counts, direction):
    mean, direction=np.asarray(mean_counts,float),np.asarray(direction,float)
    if (mean.shape!=direction.shape or mean.ndim!=1 or not np.isfinite(mean).all()
            or not np.isfinite(direction).all() or (mean<0).any()):
        raise ValueError('finite mean and count-program direction required')
    if np.any(direction[mean==0]!=0):
        raise ValueError('zero-budget genes cannot carry a nonzero count displacement')
    loading=np.zeros_like(mean)
    loading[mean>0]=direction[mean>0]/mean[mean>0]
    normalizer=float(np.max(np.abs(loading))) if len(loading) else 0.
    if normalizer>0: loading/=normalizer
    return frozen(loading),normalizer


def allocate_scores(scores, scene_ids, mean_counts):
    scores, mean=np.asarray(scores,float),np.asarray(mean_counts,float)
    if scores.ndim!=2 or scores.shape!=(len(scene_ids),len(mean)) or not np.isfinite(scores).all() or (mean<0).any() or not np.isfinite(mean).all():
        raise ValueError('scene score/budget shapes or values')
    probabilities=np.empty_like(scores); prediction=np.empty_like(scores)
    for scene in dict.fromkeys(scene_ids):
        rows=np.array([s==scene for s in scene_ids])
        exp=np.exp(scores[rows]-scores[rows].max(0))
        p=exp/exp.sum(0)
        probabilities[rows]=p
        prediction[rows]=rows.sum()*mean*p
    return prediction,probabilities


def allocation_score_gradient(prediction, probabilities, covector, scene_ids):
    prediction,probabilities,covector=map(lambda x:np.asarray(x,float),(prediction,probabilities,covector))
    gradient=np.empty_like(prediction)
    for scene in dict.fromkeys(scene_ids):
        rows=np.array([s==scene for s in scene_ids])
        product=prediction[rows]*covector[rows]
        gradient[rows]=product-probabilities[rows]*product.sum(0)
    return gradient


def _forward(params,x,scene_ids,mean_counts,loading):
    u,a,v=params
    hidden=np.tanh(x@u+a)
    activation=np.tanh(hidden@v)
    scores=activation if loading is None else activation*np.asarray(loading)[None]
    prediction,probabilities=allocate_scores(scores,scene_ids,mean_counts)
    return prediction,probabilities,hidden,activation


def spatial_objective_gradient(params,x,y,mask,groups,scene_ids,mean_counts,loading=None,ridge=0.,
                               prior_loading=None,prior_strength=0.,return_loading_gradient=False):
    weights=observed_weights(y,mask,groups)
    mask=np.asarray(mask,bool)
    pred,p,hidden,activation=_forward(params,x,scene_ids,mean_counts,loading)
    cov=np.zeros_like(pred)
    cov[mask]=weights[mask]*(pred[mask]-np.asarray(y)[mask])
    score_grad=allocation_score_gradient(pred,p,cov,scene_ids)
    active_grad=score_grad if loading is None else (score_grad@np.asarray(loading))[:,None]
    pre_grad=active_grad*(1-activation*activation)
    hidden_grad=(pre_grad@params[2].T)*(1-hidden*hidden)
    grads=(x.T@hidden_grad,hidden_grad.sum(0),hidden.T@pre_grad)
    grads=tuple(g+ridge*param for g,param in zip(grads,params))
    objective=raw_risk(y,pred,mask,groups)+ridge/2*sum(float(np.sum(param*param)) for param in params)
    loading_gradient=None
    if return_loading_gradient:
        if loading is None or activation.shape[1]!=1:
            raise ValueError('a single loading and scalar image activation are required')
        loading_gradient=np.sum(activation[:,0,None]*score_grad,axis=0)
        if prior_loading is not None:
            delta=np.asarray(loading)-np.asarray(prior_loading)
            objective+=prior_strength/2*float(delta@delta)
            loading_gradient+=prior_strength*delta
    if not np.isfinite(objective) or any(not np.isfinite(g).all() for g in grads):
        raise FloatingPointError('nonfinite whole-scene objective/gradient')
    if loading_gradient is not None and not np.isfinite(loading_gradient).all():
        raise FloatingPointError('nonfinite adaptive loading gradient')
    return (objective,grads,loading_gradient) if return_loading_gradient else (objective,grads)


@dataclass(frozen=True)
class ScenePrediction:
    row_ids: tuple
    values: np.ndarray
    scene_id: str = ''

    def __post_init__(self):
        object.__setattr__(self,'values',frozen(self.values))

    def select(self,row_ids):
        lookup={r:i for i,r in enumerate(self.row_ids)}
        return self.values[[lookup[r] for r in row_ids]]


@dataclass(frozen=True)
class SpatialField:
    params: tuple
    mean: np.ndarray
    scale: np.ndarray
    feature_ids: tuple
    base_reference: BaseReference
    gene_ids: tuple
    mean_counts: np.ndarray
    loading: object
    alpha: float
    config: SpatialConfig
    loading_provenance: object = None

    def __post_init__(self):
        object.__setattr__(self,'params',tuple(frozen(p) for p in self.params))
        for name in ('mean','scale','mean_counts'):
            object.__setattr__(self,name,frozen(getattr(self,name)))
        if self.loading is not None: object.__setattr__(self,'loading',frozen(self.loading))
        if not 0<=self.alpha<=1: raise ValueError('convex allocation coefficient required')

    def predict_scene(self,features,*,scene_id,complete_row_ids):
        if (not isinstance(features,FixedFeatures) or features.feature_ids!=self.feature_ids
                or features.base_reference!=self.base_reference):
            raise ValueError('frozen image identity mismatch')
        if not scene_id or tuple(complete_row_ids)!=features.row_ids:
            raise ValueError('full declared scene required; slice the returned ScenePrediction')
        x=(features.values-self.mean)/self.scale
        allocation=_forward(self.params,x,(scene_id,)*len(x),self.mean_counts,self.loading)[0]
        values=(1-self.alpha)*self.mean_counts+self.alpha*allocation
        return ScenePrediction(features.row_ids,values,scene_id)

    def save(self,path):
        meta=dict(feature_ids=self.feature_ids,base_reference=asdict(self.base_reference),gene_ids=self.gene_ids,
                  alpha=self.alpha,config=asdict(self.config),molecular=self.loading is not None,
                  loading_provenance=self.loading_provenance)
        arrays={f'p{i}':p for i,p in enumerate(self.params)}
        arrays.update(mean=self.mean,scale=self.scale,mean_counts=self.mean_counts,metadata=np.array(json.dumps(meta)))
        if self.loading is not None: arrays['loading']=self.loading
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as handle: np.savez_compressed(handle,**arrays)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
            return cls(tuple(data[f'p{i}'] for i in range(3)),data['mean'],data['scale'],tuple(meta['feature_ids']),
                       BaseReference(**meta['base_reference']),tuple(meta['gene_ids']),data['mean_counts'],
                       data['loading'] if meta['molecular'] else None,meta['alpha'],SpatialConfig(**meta['config']),
                       meta.get('loading_provenance'))


@dataclass
class SpatialFitResult:
    model: SpatialField
    history: list
    status: str
    crossfit_predictions: object = None
    crossfit_baselines: object = None
    crossfit_mask: object = None


def _group_mean(batch):
    means=[]
    for group in dict.fromkeys(batch.groups):
        rows=np.array([g==group for g in batch.groups])
        if np.any(batch.mask[rows].sum(0)==0): raise ValueError('every fitted gene needs observations in every group')
        means.append([batch.targets[rows,j][batch.mask[rows,j]].mean() for j in range(len(batch.gene_ids))])
    return np.mean(means,axis=0)


def fit_spatial_field(batch,scene_ids,config=SpatialConfig(),program_direction=None):
    observed_weights(batch.targets,batch.mask,batch.groups)
    if len(scene_ids)!=len(batch.row_ids): raise ValueError('native scene identity length')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1:
            raise ValueError('one scene cannot span reported groups')
    mean_counts=_group_mean(batch)
    loading=None if program_direction is None else program_loading(mean_counts,program_direction)[0]
    mean=batch.features.values.mean(0);scale=batch.features.values.std(0);scale=np.where(scale>0,scale,1.)
    x=(batch.features.values-mean)/scale
    rng=np.random.default_rng(config.seed)
    width=len(mean_counts) if loading is None else 1
    params=(rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],config.hidden)),np.zeros(config.hidden),np.zeros((config.hidden,width)))
    first,second=[np.zeros_like(p) for p in params],[np.zeros_like(p) for p in params]
    baseline=np.broadcast_to(mean_counts,batch.targets.shape)
    best_params=tuple(frozen(p) for p in params);best_alpha=0.;best_delta=0.;history=[]
    for step in range(config.steps+1):
        objective,grads=spatial_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,scene_ids,mean_counts,loading,config.ridge)
        if step%config.checkpoint_every==0 or step==config.steps:
            pred=_forward(params,x,scene_ids,mean_counts,loading)[0]
            trial=line_candidate(batch.targets,baseline,pred,batch.mask,batch.groups,config.alpha_ridge)
            history.append(dict(step=step,objective=objective,gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads))),**trial))
            if trial['admissible'] and trial['actual_delta']>best_delta:
                best_delta,best_alpha=trial['actual_delta'],trial['alpha']
                best_params=tuple(frozen(p) for p in params)
        if step==config.steps: break
        updated=[]
        for j,(p,g) in enumerate(zip(params,grads)):
            first[j]=.9*first[j]+.1*g;second[j]=.999*second[j]+.001*g*g
            updated.append(p-config.learning_rate*(first[j]/(1-.9**(step+1)))/(np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        params=tuple(updated)
    model=SpatialField(best_params,mean,scale,batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,
                       mean_counts,loading,best_alpha,config)
    return SpatialFitResult(model,history,'COMPLETE' if best_alpha>0 else 'STALLED_VALID')


def _subset(batch,rows):
    rows=np.asarray(rows,bool)
    ids=tuple(r for r,k in zip(batch.row_ids,rows) if k)
    features=FixedFeatures(batch.features.values[rows],batch.features.feature_ids,batch.features.base_reference,ids)
    return NativeBatch(features,batch.targets[rows],batch.mask[rows],tuple(g for g,k in zip(batch.groups,rows) if k),batch.gene_ids,ids)


def fit_transfer_spatial_field(batch,scene_ids,config=SpatialConfig(),program_ratio=None):
    """Group-cross-fitted spatial shrinkage, then all-F refit; no H selection.

    Optional program_ratio is an external dimensionless response/control loading,
    not a direction pre-calibrated using all native F outcomes. Costs D+1 fits.
    """
    groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('at least two reported fitting groups for transfer shrinkage')
    if len(scene_ids)!=len(batch.row_ids): raise ValueError('native scene identity length')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1:
            raise ValueError('complete scene must stay inside one reported group')
    ratio=None if program_ratio is None else np.asarray(program_ratio,float)
    if ratio is not None and (ratio.shape!=(len(batch.gene_ids),) or not np.isfinite(ratio).all()):
        raise ValueError('fixed external dimensionless molecular ratio required')
    predictions=np.empty_like(batch.targets);baselines=np.empty_like(batch.targets);folds=[]
    for group in groups:
        train_rows=np.array([g!=group for g in batch.groups]);held_rows=~train_rows
        train=_subset(batch,train_rows)
        train_scenes=tuple(s for s,k in zip(scene_ids,train_rows) if k)
        direction=None if ratio is None else _group_mean(train)*ratio
        fitted=fit_spatial_field(train,train_scenes,config,direction)
        baselines[held_rows]=fitted.model.mean_counts
        for scene in dict.fromkeys(s for s,k in zip(scene_ids,held_rows) if k):
            rows=np.array([s==scene for s in scene_ids]) & held_rows
            held=_subset(batch,rows)
            predictions[rows]=fitted.model.predict_scene(held.features,scene_id=scene,complete_row_ids=held.row_ids).values
        folds.append(dict(held_group=group,status=fitted.status,selected_alpha=fitted.model.alpha,
                          baseline_mean=fitted.model.mean_counts.tolist(),history=fitted.history))
    trial=line_candidate(batch.targets,baselines,predictions,batch.mask,batch.groups,config.alpha_ridge)
    transfer_alpha=trial['alpha'] if trial['admissible'] else 0.
    direction=None if ratio is None else _group_mean(batch)*ratio
    refit=fit_spatial_field(batch,scene_ids,config,direction)
    model=replace(refit.model,alpha=refit.model.alpha*transfer_alpha)
    history=[dict(event='group_transfer',folds=folds,transfer_alpha=transfer_alpha,**trial),
             dict(event='all_F_refit',history=refit.history,refit_alpha=refit.model.alpha,total_fits=len(groups)+1)]
    return SpatialFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',
                            frozen(predictions),frozen(baselines),batch.mask)


def adaptive_spatial_objective_gradient(params,x,y,mask,groups,scene_ids,mean_counts,loading,
                                        prior_loading,prior_strength=.01,ridge=0.):
    """Ambient loading derivative before a sphere-constrained update.

    Joint body/loading derivatives use exactly the same whole-scene forward
    state. The reference penalty supplies no derivative to the image branch.
    """
    loading,prior=np.asarray(loading,float),np.asarray(prior_loading,float)
    if (loading.shape!=np.asarray(mean_counts).shape or prior.shape!=loading.shape
            or not np.isfinite(loading).all() or not np.isfinite(prior).all()
            or not np.isfinite(prior_strength) or prior_strength<0):
        raise ValueError('finite matched loading/anchor and nonnegative prior strength required')
    return spatial_objective_gradient(params,x,y,mask,groups,scene_ids,mean_counts,loading,ridge,
                                      prior,prior_strength,True)


def project_loading(loading,gradient,step,support=None):
    """Tangent gradient step followed by unit-sphere retraction on active genes."""
    loading,gradient=np.asarray(loading,float),np.asarray(gradient,float)
    active=np.ones(loading.shape,dtype=bool) if support is None else np.asarray(support,bool)
    if (loading.shape!=gradient.shape or active.shape!=loading.shape or not np.isfinite(loading).all()
            or not np.isfinite(gradient).all() or not np.isfinite(step) or step<0):
        raise ValueError('finite sphere update required')
    value=np.where(active,loading,0.)
    norm=float(np.linalg.norm(value))
    if norm==0: return frozen(value)  # No invented axis when the initializer has no direction.
    value/=norm
    grad=np.where(active,gradient,0.)
    tangent=grad-value*float(value@grad)
    updated=value-step*tangent
    return frozen(updated/np.linalg.norm(updated))


def loading_initializer(batch,scene_ids,mean_counts,mode='molecular',program_ratio=None):
    """F-only unit-L2 log-allocation axis, with equal-group native PCA control.

    PCA sees scene-centered raw count residuals, not H or held-group labels.
    Its count-space axis is converted by mu before matching the loading norm.
    """
    mean=np.asarray(mean_counts,float)
    if mean.shape!=(len(batch.gene_ids),) or len(scene_ids)!=len(batch.row_ids):
        raise ValueError('initializer panel/scene dimensions')
    active=mean>0
    info=dict(mode=mode,fit_groups=list(dict.fromkeys(batch.groups)),zero_budget_genes=[g for g,k in zip(batch.gene_ids,active) if not k])
    if mode=='molecular':
        ratio=np.asarray(program_ratio,float)
        if ratio.shape!=mean.shape or not np.isfinite(ratio).all():
            raise ValueError('fixed external finite response/control ratio required')
        value=np.where(active,ratio,0.)
        info['source']='external dimensionless molecular ratio; active support fitted inside boundary'
    elif mode=='basal_pc1':
        weights=observed_weights(batch.targets,batch.mask,batch.groups)
        residual=np.zeros_like(batch.targets)
        for scene in dict.fromkeys(scene_ids):
            rows=np.flatnonzero(np.array([s==scene for s in scene_ids]))
            for j in range(len(mean)):
                observed=rows[batch.mask[rows,j]]
                if len(observed):
                    residual[observed,j]=batch.targets[observed,j]-batch.targets[observed,j].mean()
        weighted=residual*np.sqrt(weights)
        _,singular,right=np.linalg.svd(weighted,full_matrices=False)
        leading=float(singular[0]) if len(singular) else 0.
        direction=right[0].copy() if leading>64*np.finfo(float).eps*max(1.,float(np.linalg.norm(weighted))) else np.zeros_like(mean)
        if np.any(direction) and direction[np.argmax(np.abs(direction))]<0: direction=-direction
        value=np.zeros_like(mean);value[active]=direction[active]/mean[active]
        info.update(source='fold-local scene-centered native residual PCA',leading_singular_value=leading,
                    count_direction=direction.tolist())
    else:
        raise ValueError('molecular or basal_pc1 initializer required')
    norm=float(np.linalg.norm(value))
    loading=value/norm if norm>0 else np.zeros_like(value)
    info.update(normalization='unit_L2_on_positive_budget_genes',pre_normalization_norm=norm,
                identifiable_direction=norm>0)
    return frozen(loading),info


def fit_rank_one_spatial_field(batch,scene_ids,config=SpatialConfig(),*,initialization='molecular',
                               program_ratio=None,learn_loading=True,prior_strength=.01):
    """Task-adapt one molecular/data axis at matched scalar-image/rank capacity.

    Image parameters use Adam; loading uses a tangent-gradient/retraction step.
    Both gradients are evaluated before either update. The uniform predictor is
    independently retained, so small nonzero activation initialization need not
    manufacture an improvement.
    """
    observed_weights(batch.targets,batch.mask,batch.groups)
    if len(scene_ids)!=len(batch.row_ids): raise ValueError('native scene identity length')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1:
            raise ValueError('one complete scene must stay in one reported group')
    mean_counts=_group_mean(batch)
    initial,initial_info=loading_initializer(batch,scene_ids,mean_counts,initialization,program_ratio)
    loading=initial
    mean=batch.features.values.mean(0);scale=batch.features.values.std(0);scale=np.where(scale>0,scale,1.)
    x=(batch.features.values-mean)/scale
    rng=np.random.default_rng(config.seed)
    params=(rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],config.hidden)),np.zeros(config.hidden),
            rng.normal(0,.01,(config.hidden,1)))
    first,second=[np.zeros_like(p) for p in params],[np.zeros_like(p) for p in params]
    baseline=np.broadcast_to(mean_counts,batch.targets.shape)
    best_params=tuple(frozen(p) for p in params);best_loading=loading;best_alpha=0.;best_delta=0.;history=[]
    for step in range(config.steps+1):
        objective,grads,load_grad=adaptive_spatial_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,
                                            scene_ids,mean_counts,loading,initial,prior_strength,config.ridge)
        if step%config.checkpoint_every==0 or step==config.steps:
            pred=_forward(params,x,scene_ids,mean_counts,loading)[0]
            trial=line_candidate(batch.targets,baseline,pred,batch.mask,batch.groups,config.alpha_ridge)
            history.append(dict(step=step,objective=objective,
                                gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads))),
                                loading_gradient_norm=float(np.linalg.norm(load_grad)),
                                reference_alignment=float(loading@initial) if np.any(initial) else None,**trial))
            if trial['admissible'] and trial['actual_delta']>best_delta:
                best_delta,best_alpha=trial['actual_delta'],trial['alpha']
                best_params=tuple(frozen(p) for p in params);best_loading=frozen(loading)
        if step==config.steps: break
        updated=[]
        for j,(p,g) in enumerate(zip(params,grads)):
            first[j]=.9*first[j]+.1*g;second[j]=.999*second[j]+.001*g*g
            updated.append(p-config.learning_rate*(first[j]/(1-.9**(step+1)))/(np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        if learn_loading: loading=project_loading(loading,load_grad,config.learning_rate,mean_counts>0)
        params=tuple(updated)
    provenance=dict(initialization=initialization,initial_loading=initial.tolist(),initializer=initial_info,
                    learn_loading=bool(learn_loading),prior_strength=float(prior_strength),
                    normalization='unit_L2',activation_initialization_std=.01,
                    alignment_coordinates='unit_L2_log_allocation_loading',
                    selected_log_alignment=float(best_loading@initial) if np.any(initial) else None,
                    interpretation='task-adapted predictive loading, not an identified biological program')
    model=SpatialField(best_params,mean,scale,batch.features.feature_ids,batch.features.base_reference,batch.gene_ids,
                       mean_counts,best_loading,best_alpha,config,provenance)
    return SpatialFitResult(model,history,'COMPLETE' if best_alpha>0 else 'STALLED_VALID')


def fit_rank_one_transfer_field(batch,scene_ids,config=SpatialConfig(),*,initialization='molecular',
                                program_ratio=None,learn_loading=True,prior_strength=.01):
    """D+1 whole-field fits; each initializer/mean/scaler is training-boundary local."""
    groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2 or len(scene_ids)!=len(batch.row_ids): raise ValueError('group-cross-fit boundary')
    for scene in dict.fromkeys(scene_ids):
        if len({g for g,s in zip(batch.groups,scene_ids) if s==scene})!=1:
            raise ValueError('complete scene must stay in one reported group')
    predictions=np.empty_like(batch.targets);baselines=np.empty_like(batch.targets);folds=[]
    options=dict(initialization=initialization,program_ratio=program_ratio,
                 learn_loading=learn_loading,prior_strength=prior_strength)
    for group in groups:
        train_rows=np.array([g!=group for g in batch.groups]);held_rows=~train_rows
        train=_subset(batch,train_rows);train_scenes=tuple(s for s,k in zip(scene_ids,train_rows) if k)
        fitted=fit_rank_one_spatial_field(train,train_scenes,config,**options)
        baselines[held_rows]=fitted.model.mean_counts
        for scene in dict.fromkeys(s for s,k in zip(scene_ids,held_rows) if k):
            rows=np.array([s==scene for s in scene_ids]) & held_rows
            held=_subset(batch,rows)
            predictions[rows]=fitted.model.predict_scene(held.features,scene_id=scene,complete_row_ids=held.row_ids).values
        folds.append(dict(held_group=group,status=fitted.status,selected_alpha=fitted.model.alpha,
                          loading=fitted.model.loading.tolist(),provenance=fitted.model.loading_provenance,
                          baseline_mean=fitted.model.mean_counts.tolist(),history=fitted.history))
    trial=line_candidate(batch.targets,baselines,predictions,batch.mask,batch.groups,config.alpha_ridge)
    transfer_alpha=trial['alpha'] if trial['admissible'] else 0.
    refit=fit_rank_one_spatial_field(batch,scene_ids,config,**options)
    model=replace(refit.model,alpha=refit.model.alpha*transfer_alpha)
    history=[dict(event='group_transfer',folds=folds,transfer_alpha=transfer_alpha,**trial),
             dict(event='all_F_refit',history=refit.history,refit_alpha=refit.model.alpha,total_fits=len(groups)+1)]
    return SpatialFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',
                            frozen(predictions),frozen(baselines),batch.mask)
