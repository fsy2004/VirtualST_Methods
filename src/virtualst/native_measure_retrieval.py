"""Group-excluded native molecular-measure retrieval (construction, utility unknown).

Training RNA is an explicit fitted reference bank, never a deployment query input.
Raw counts are not normalized outcomes. Molecular keys use transformed counts only
for geometry. Reference-group expectations and native risk are group balanced.
"""
from dataclasses import dataclass, asdict, field, replace
from pathlib import Path
import json
import numpy as np
from .stagewise_native_risk import FixedFeatures, BaseReference
from .stagewise_native_risk.core import frozen, observed_weights, line_candidate
from .molecular_spatial_field import ScenePrediction, _subset


def _immutable(a,dtype=float):
    a=np.array(a,dtype=dtype,copy=True)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class RetrievalConfig:
    latent: int = 8
    steps: int = 100
    learning_rate: float = .01
    seed: int = 17
    ridge: float = 1e-6
    checkpoint_every: int = 10
    alpha_ridge: float = 0.
    block_rows: int = 64
    mode: str = 'molecular'

    def __post_init__(self):
        for name in ('latent','checkpoint_every','block_rows'):
            if not isinstance(getattr(self,name),int) or getattr(self,name)<1: raise ValueError(name)
        for name in ('steps','seed'):
            if not isinstance(getattr(self,name),int) or getattr(self,name)<0: raise ValueError(name)
        if not np.isfinite([self.learning_rate,self.ridge,self.alpha_ridge]).all() or self.learning_rate<=0 or min(self.ridge,self.alpha_ridge)<0:
            raise ValueError('finite learning rate/nonnegative penalties required')
        if self.mode not in ('molecular','image_kernel'): raise ValueError('retrieval mode')


def _balanced_moments(values,mask,groups):
    """Equal-group observed moments; each group must observe every coordinate."""
    means=[]; variances=[]
    for group in dict.fromkeys(groups):
        rows=np.array([g==group for g in groups]); m=mask[rows]; v=values[rows]
        if (m.sum(0)==0).any(): raise ValueError('bank group lacks a requested gene/coordinate')
        avg=np.array([v[:,g][m[:,g]].mean() for g in range(v.shape[1])])
        var=np.array([np.mean((v[:,g][m[:,g]]-avg[g])**2) for g in range(v.shape[1])])
        means.append(avg); variances.append(var)
    if not means: raise ValueError('empty bank groups')
    mean=np.mean(means,axis=0)
    variance=np.mean([v+(a-mean)**2 for a,v in zip(means,variances)],axis=0)
    scale=np.sqrt(variance); scale=np.where(scale>0,scale,1.)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all(): raise FloatingPointError('nonfinite bank moments')
    return mean,scale


@dataclass(frozen=True)
class ReferenceBank:
    counts: np.ndarray
    mask: np.ndarray
    molecular_inputs: np.ndarray
    image_atoms: object
    image_mean: np.ndarray
    image_scale: np.ndarray
    molecular_mean: np.ndarray
    molecular_scale: np.ndarray
    pooled_mean: np.ndarray
    atom_ids: tuple
    atom_groups: tuple
    source_row_ids: tuple
    source_groups: tuple
    excluded_atom_ids: tuple
    feature_ids: tuple
    gene_ids: tuple
    base_reference: BaseReference

    def __post_init__(self):
        for name in ('counts','molecular_inputs','image_mean','image_scale','molecular_mean','molecular_scale','pooled_mean'):
            object.__setattr__(self,name,frozen(getattr(self,name)))
        object.__setattr__(self,'mask',_immutable(self.mask,bool))
        if self.image_atoms is not None: object.__setattr__(self,'image_atoms',frozen(self.image_atoms))
        for name in ('atom_ids','atom_groups','source_row_ids','source_groups','excluded_atom_ids','feature_ids','gene_ids'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        R,G,F=len(self.atom_ids),len(self.gene_ids),len(self.feature_ids)
        if self.counts.shape!=(R,G) or self.mask.shape!=(R,G) or self.molecular_inputs.shape!=(R,2*G) or len(self.atom_groups)!=R:
            raise ValueError('reference atom dimensions')
        if len(self.source_row_ids)!=len(self.source_groups) or len(set(self.source_row_ids))!=len(self.source_row_ids): raise ValueError('source IDs')
        if len(set(self.atom_ids))!=R or set(self.atom_ids)&set(self.excluded_atom_ids) or set(self.atom_ids)|set(self.excluded_atom_ids)!=set(self.source_row_ids):
            raise ValueError('atom/source provenance')
        for a,shape in ((self.image_mean,(F,)),(self.image_scale,(F,)),(self.molecular_mean,(G,)),(self.molecular_scale,(G,)),(self.pooled_mean,(G,))):
            if a.shape!=shape or not np.isfinite(a).all(): raise ValueError('bank scaler dimensions/values')
        if (self.image_scale<=0).any() or (self.molecular_scale<=0).any() or (self.counts<0).any() or not np.isfinite(self.counts).all() or not np.isfinite(self.molecular_inputs).all():
            raise ValueError('finite positive bank state')
        if self.image_atoms is not None and (self.image_atoms.shape!=(R,F) or not np.isfinite(self.image_atoms).all()): raise ValueError('image atoms')
        for group in dict.fromkeys(self.source_groups):
            rows=np.array([g==group for g in self.atom_groups])
            if not rows.any() or (self.mask[rows].sum(0)==0).any(): raise ValueError('bank group lacks gene support')

    @property
    def groups(self):
        return tuple(dict.fromkeys(self.source_groups))

    def provenance(self):
        return dict(source_row_ids=self.source_row_ids,source_groups=self.source_groups,
                    atom_ids=self.atom_ids,atom_groups=self.atom_groups,excluded_atom_ids=self.excluded_atom_ids,
                    image_mean=self.image_mean.tolist(),image_scale=self.image_scale.tolist(),
                    molecular_mean=self.molecular_mean.tolist(),molecular_scale=self.molecular_scale.tolist(),
                    pooled_mean=self.pooled_mean.tolist())


def build_reference_bank(batch,mode='molecular'):
    if mode not in ('molecular','image_kernel'): raise ValueError('bank mode')
    observed_weights(batch.targets,batch.mask,batch.groups)
    safe=np.zeros_like(batch.targets); safe[batch.mask]=batch.targets[batch.mask]
    logs=np.zeros_like(safe); logs[batch.mask]=np.log1p(safe[batch.mask])
    molecular_mean,molecular_scale=_balanced_moments(logs,batch.mask,batch.groups)
    pooled_mean,_=_balanced_moments(safe,batch.mask,batch.groups)
    image_mean,image_scale=_balanced_moments(batch.features.values,np.ones_like(batch.features.values,bool),batch.groups)
    keep=batch.mask.any(1)
    standardized=np.zeros_like(safe)
    for g in range(safe.shape[1]):
        rows=batch.mask[:,g]; standardized[rows,g]=(logs[rows,g]-molecular_mean[g])/molecular_scale[g]
    T=np.concatenate((standardized[keep],batch.mask[keep].astype(float)),axis=1)
    atoms=(batch.features.values[keep]-image_mean)/image_scale if mode=='image_kernel' else None
    return ReferenceBank(safe[keep],batch.mask[keep],T,atoms,image_mean,image_scale,molecular_mean,molecular_scale,
                         pooled_mean,tuple(r for r,k in zip(batch.row_ids,keep) if k),tuple(g for g,k in zip(batch.groups,keep) if k),
                         batch.row_ids,batch.groups,tuple(r for r,k in zip(batch.row_ids,keep) if not k),
                         batch.features.feature_ids,batch.gene_ids,batch.features.base_reference)


@dataclass(frozen=True)
class RetrievalEpisode:
    bank: ReferenceBank
    x: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    indices: np.ndarray
    query_ids: tuple
    query_group: str
    fixed_mixture: object = None

    def __post_init__(self):
        for name in ('x','targets'): object.__setattr__(self,name,frozen(getattr(self,name)))
        object.__setattr__(self,'mask',_immutable(self.mask,bool))
        object.__setattr__(self,'indices',_immutable(self.indices,int))
        if self.query_group in self.bank.groups or set(self.query_ids)&set(self.bank.source_row_ids): raise ValueError('query group/rows present in reference bank')
        if self.fixed_mixture is not None:
            mixture=frozen(self.fixed_mixture)
            if self.bank.image_atoms is None or mixture.shape!=self.targets.shape or not np.isfinite(mixture).all() or (mixture<0).any():
                raise ValueError('fixed image mixture cache')
            object.__setattr__(self,'fixed_mixture',mixture)


def prepare_episodes(batch,config=RetrievalConfig()):
    groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<2: raise ValueError('episodic fitting requires at least two groups')
    observed_weights(batch.targets,batch.mask,batch.groups)
    episodes=[]
    for group in groups:
        query=np.array([g==group for g in batch.groups]); bank=build_reference_bank(_subset(batch,~query),config.mode)
        x=(batch.features.values[query]-bank.image_mean)/bank.image_scale
        episode=RetrievalEpisode(bank,x,batch.targets[query],batch.mask[query],np.flatnonzero(query),
                                 tuple(r for r,k in zip(batch.row_ids,query) if k),group)
        if config.mode=='image_kernel':
            mixture=np.empty_like(episode.targets)
            for start in range(0,len(x),config.block_rows):
                sl=slice(start,start+config.block_rows)
                mixture[sl]=_mixture(_scores(x[sl],bank.image_atoms),bank)
            episode=replace(episode,fixed_mixture=mixture)
        episodes.append(episode)
    return tuple(episodes)


def initialize_retrieval(n_features,n_genes,config):
    rng=np.random.default_rng(config.seed); r=config.latent
    return (rng.normal(0,1/np.sqrt(n_features),(n_features,r)),np.zeros(r),
            rng.normal(0,1/np.sqrt(2*n_genes),(2*n_genes,r)),np.zeros(r),np.zeros(r),np.zeros(1))


def _keys(params,bank,mode):
    if mode=='image_kernel':
        if bank.image_atoms is None: raise ValueError('image-kernel bank required')
        return bank.image_atoms
    return bank.molecular_inputs@params[2]+params[3]


def _scores(query,keys):
    # Matrix-product distances avoid a B x R x latent difference tensor.
    scores=-(np.sum(query*query,axis=1)[:,None]+np.sum(keys*keys,axis=1)[None,:]-2*query@keys.T)/(2*query.shape[1])
    if not np.isfinite(scores).all(): raise FloatingPointError('nonfinite retrieval distances')
    return scores


def _probability(scores,columns):
    logits=scores[:,columns]; exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


def _mixture(scores,bank):
    value=np.zeros((len(scores),len(bank.gene_ids)))
    for group in bank.groups:
        rows=np.array([d==group for d in bank.atom_groups])
        if bank.mask[rows].all():
            columns=np.flatnonzero(rows)
            value+=(_probability(scores,columns)@bank.counts[columns])/len(bank.groups)
            continue
        for g in range(len(bank.gene_ids)):
            columns=np.flatnonzero(rows & bank.mask[:,g])
            value[:,g]+=_probability(scores,columns)@bank.counts[columns,g]/len(bank.groups)
    return value


def _forward_block(params,x,bank,keys,mode,fixed_mixture=None):
    q=x@params[0]+params[1]
    amp_logit=q@params[4]+params[5][0]
    amplitude=np.logaddexp(0.,amp_logit)/np.log(2.)
    if fixed_mixture is None:
        scores=_scores(x if mode=='image_kernel' else q,keys)
        mixture=_mixture(scores,bank)
    else:
        if mode!='image_kernel': raise ValueError('only fixed image geometry may be cached')
        scores=None; mixture=fixed_mixture
    pred=amplitude[:,None]*mixture
    if not np.isfinite(pred).all(): raise FloatingPointError('nonfinite native prediction')
    return pred,q,amp_logit,amplitude,scores,mixture


def retrieval_objective_gradient(params,episodes,config):
    """Exact joint full-episode native loss; blockwise manual reverse, no solver.

    Returns raw candidate predictions in original training row order, not commits.
    Each episode excludes its query group from every reference/scaler ancestor.
    """
    N=sum(len(e.x) for e in episodes); G=len(episodes[0].bank.gene_ids); D=len(episodes)
    if D<2: raise ValueError('at least two training episodes')
    grads=[np.zeros_like(p) for p in params]; predictions=np.empty((N,G)); objective=0.
    for ep in episodes:
        keys=_keys(params,ep.bank,config.mode); dk=np.zeros_like(keys)
        denominator=D*int(ep.mask.sum())
        if not denominator: raise ValueError('empty query group observations')
        for start in range(0,len(ep.x),config.block_rows):
            sl=slice(start,start+config.block_rows); x=ep.x[sl]; mask=ep.mask[sl]
            cached=None if ep.fixed_mixture is None else ep.fixed_mixture[sl]
            pred,q,amp_logit,amp,scores,v=_forward_block(params,x,ep.bank,keys,config.mode,cached)
            predictions[ep.indices[sl]]=pred
            cov=np.zeros_like(pred); residual=pred[mask]-ep.targets[sl][mask]
            cov[mask]=residual/denominator
            objective+=.5*float(np.sum(residual*residual))/denominator
            dt=np.sum(cov*v,axis=1)*np.exp(-np.logaddexp(0.,-amp_logit))/np.log(2.)
            dq=dt[:,None]*params[4]
            grads[4]+=q.T@dt; grads[5][0]+=dt.sum()
            if config.mode=='molecular':
                ds=np.zeros_like(scores)
                for group in ep.bank.groups:
                    rows=np.array([d==group for d in ep.bank.atom_groups])
                    if ep.bank.mask[rows].all():
                        columns=np.flatnonzero(rows)
                        prob=_probability(scores,columns); vals=ep.bank.counts[columns]
                        vg=prob@vals
                        weighted_cov=cov*amp[:,None]/len(ep.bank.groups)
                        ds[:,columns]+=prob*(weighted_cov@vals.T-np.sum(weighted_cov*vg,axis=1)[:,None])
                        continue
                    for g in range(G):
                        columns=np.flatnonzero(rows & ep.bank.mask[:,g])
                        prob=_probability(scores,columns); vals=ep.bank.counts[columns,g]
                        vg=prob@vals
                        ds[:,columns]+=prob*(vals[None,:]-vg[:,None])*(cov[:,g]*amp/len(ep.bank.groups))[:,None]
                r=config.latent
                dq+=(ds@keys-ds.sum(1)[:,None]*q)/r
                dk+=(ds.T@q-ds.sum(0)[:,None]*keys)/r
            grads[0]+=x.T@dq; grads[1]+=dq.sum(0)
        if config.mode=='molecular':
            grads[2]+=ep.bank.molecular_inputs.T@dk; grads[3]+=dk.sum(0)
    penalized=(True,True,config.mode=='molecular',config.mode=='molecular',True,False)
    for j,use in enumerate(penalized):
        if use:
            objective+=config.ridge/2*float(np.sum(params[j]*params[j])); grads[j]+=config.ridge*params[j]
    if not np.isfinite(objective) or any(not np.isfinite(g).all() for g in grads): raise FloatingPointError('nonfinite joint retrieval gradient')
    return float(objective),tuple(grads),predictions


@dataclass(frozen=True)
class NativeMeasureRetrieval:
    params: tuple
    bank: ReferenceBank
    reference_keys: np.ndarray
    alpha: float
    config: RetrievalConfig

    def __post_init__(self):
        object.__setattr__(self,'params',tuple(frozen(p) for p in self.params))
        object.__setattr__(self,'reference_keys',frozen(self.reference_keys))
        F,G,r=len(self.bank.feature_ids),len(self.bank.gene_ids),self.config.latent
        shapes=((F,r),(r,),(2*G,r),(r,),(r,),(1,))
        if tuple(p.shape for p in self.params)!=shapes or not all(np.isfinite(p).all() for p in self.params): raise ValueError('retrieval parameters')
        expected=(len(self.bank.atom_ids),F if self.config.mode=='image_kernel' else r)
        if self.reference_keys.shape!=expected or not np.isfinite(self.reference_keys).all(): raise ValueError('reference keys')
        if not np.isfinite(self.alpha) or not 0<=self.alpha<=1: raise ValueError('convex commit alpha')

    def predict(self,features):
        if not isinstance(features,FixedFeatures) or features.feature_ids!=self.bank.feature_ids or features.base_reference!=self.bank.base_reference:
            raise ValueError('frozen H identity mismatch')
        x=(features.values-self.bank.image_mean)/self.bank.image_scale
        pred=np.empty((len(x),len(self.bank.gene_ids)))
        for start in range(0,len(x),self.config.block_rows):
            sl=slice(start,start+self.config.block_rows)
            value=_forward_block(self.params,x[sl],self.bank,self.reference_keys,self.config.mode)[0]
            pred[sl]=(1-self.alpha)*self.bank.pooled_mean+self.alpha*value
        return ScenePrediction(features.row_ids,pred)

    def save(self,path):
        b=self.bank
        meta=dict(schema='native_measure_retrieval.v1',alpha=self.alpha,config=asdict(self.config),
                  atom_ids=b.atom_ids,atom_groups=b.atom_groups,source_row_ids=b.source_row_ids,source_groups=b.source_groups,
                  excluded_atom_ids=b.excluded_atom_ids,feature_ids=b.feature_ids,gene_ids=b.gene_ids,
                  base_reference=asdict(b.base_reference),image_atoms=b.image_atoms is not None,
                  reference_role='fitted_training_ancestors_not_query_RNA')
        arrays={f'p{i}':p for i,p in enumerate(self.params)}
        for name in ('counts','mask','molecular_inputs','image_mean','image_scale','molecular_mean','molecular_scale','pooled_mean'):
            arrays[name]=getattr(b,name)
        if b.image_atoms is not None: arrays['image_atoms']=b.image_atoms
        arrays.update(reference_keys=self.reference_keys,metadata=np.array(json.dumps(meta,allow_nan=False)))
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_name(path.name+'.tmp')
        with temporary.open('wb') as handle: np.savez_compressed(handle,**arrays)
        temporary.replace(path)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['schema']!='native_measure_retrieval.v1': raise ValueError('retrieval schema')
            bank=ReferenceBank(d['counts'],d['mask'],d['molecular_inputs'],d['image_atoms'] if m['image_atoms'] else None,
                               d['image_mean'],d['image_scale'],d['molecular_mean'],d['molecular_scale'],d['pooled_mean'],
                               tuple(m['atom_ids']),tuple(m['atom_groups']),tuple(m['source_row_ids']),tuple(m['source_groups']),
                               tuple(m['excluded_atom_ids']),tuple(m['feature_ids']),tuple(m['gene_ids']),BaseReference(**m['base_reference']))
            return cls(tuple(d[f'p{i}'] for i in range(6)),bank,d['reference_keys'],m['alpha'],RetrievalConfig(**m['config']))


@dataclass
class RetrievalFitResult:
    model: NativeMeasureRetrieval
    history: list
    status: str
    fold_states: tuple = ()
    crossfit_predictions: object = None
    crossfit_baselines: object = None
    crossfit_targets: object = None
    crossfit_mask: object = None
    crossfit_row_ids: tuple = ()
    crossfit_groups: tuple = ()
    selected_step: int = 0
    work: dict = field(default_factory=dict)


def fit_retrieval_field(batch,config=RetrievalConfig()):
    episodes=prepare_episodes(batch,config)
    params=initialize_retrieval(len(batch.features.feature_ids),len(batch.gene_ids),config)
    first=[np.zeros_like(p) for p in params]; second=[np.zeros_like(p) for p in params]
    baseline=np.empty_like(batch.targets)
    for ep in episodes: baseline[ep.indices]=ep.bank.pooled_mean
    best=tuple(frozen(p) for p in params); best_alpha=0.; best_delta=0.; best_step=0; history=[]; checkpoints=0
    for step in range(config.steps+1):
        obj,grads,pred=retrieval_objective_gradient(params,episodes,config)
        if step%config.checkpoint_every==0 or step==config.steps:
            trial=line_candidate(batch.targets,baseline,pred,batch.mask,batch.groups,config.alpha_ridge)
            history.append(dict(step=step,objective=obj,gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in grads))),**trial)); checkpoints+=1
            if trial['admissible'] and trial['actual_delta']>best_delta:
                best_delta,best_alpha,best_step=trial['actual_delta'],trial['alpha'],step
                best=tuple(frozen(p) for p in params)
        if step==config.steps: break
        new=[]
        for j,(p,g) in enumerate(zip(params,grads)):
            first[j]=.9*first[j]+.1*g; second[j]=.999*second[j]+.001*g*g
            new.append(p-config.learning_rate*(first[j]/(1-.9**(step+1)))/(np.sqrt(second[j]/(1-.999**(step+1)))+1e-8))
        params=tuple(new)
    bank=build_reference_bank(batch,config.mode)
    model=NativeMeasureRetrieval(best,bank,_keys(best,bank,config.mode),best_alpha,config)
    bank_pairs=sum(len(e.x)*len(e.bank.atom_ids) for e in episodes)
    dynamic_pairs=bank_pairs if config.mode=='molecular' else 0
    fixed_build_pairs=bank_pairs if config.mode=='image_kernel' else 0
    work=dict(model_fits=1,adam_updates=config.steps,joint_backwards=config.steps+1,
              episode_banks=len(episodes),final_inference_banks=1,checkpoints=checkpoints,
              pair_scores_per_objective=dynamic_pairs,
              fixed_mixture_build_pairs=fixed_build_pairs,
              fixed_mixture_builds=len(episodes) if config.mode=='image_kernel' else 0,
              fixed_mixture_cache_bytes=sum(e.fixed_mixture.nbytes for e in episodes if e.fixed_mixture is not None),
              total_pair_scores=(config.steps+1)*dynamic_pairs+fixed_build_pairs,
              query_blocks_per_objective=sum((len(e.x)+config.block_rows-1)//config.block_rows for e in episodes),
              stored_parameters=sum(p.size for p in params),
              active_parameters=sum(p.size for j,p in enumerate(params) if config.mode=='molecular' or j not in (2,3)),
              atom_count=len(bank.atom_ids),mode=config.mode,latent=config.latent,
              cost_note='pair scores exclude per-gene masked normalizations and matrix-product kernel operations')
    history.append(dict(event='episode_boundaries',episodes=[dict(query_group=e.query_group,query_ids=e.query_ids,**e.bank.provenance()) for e in episodes]))
    history.append(dict(event='work',**work))
    return RetrievalFitResult(model,history,'COMPLETE' if best_alpha>0 else 'STALLED_VALID',selected_step=best_step,work=work)


def fit_transfer_retrieval_field(batch,config=RetrievalConfig()):
    groups=tuple(dict.fromkeys(batch.groups))
    if len(groups)<3: raise ValueError('nested outer assessment requires >=3 reported groups')
    pred=np.empty_like(batch.targets); base=np.empty_like(batch.targets); folds=[]; states=[]; works=[]
    for group in groups:
        held=np.array([g==group for g in batch.groups]); train=_subset(batch,~held); query=_subset(batch,held)
        fit=fit_retrieval_field(train,config)
        pred[held]=fit.model.predict(query.features).values; base[held]=fit.model.bank.pooled_mean
        folds.append(dict(held_group=group,held_row_ids=query.row_ids,status=fit.status,selected_step=fit.selected_step,
                          selected_alpha=fit.model.alpha,history=fit.history,bank=fit.model.bank.provenance()))
        states.append(fit.model); works.append(fit.work)
    trial=line_candidate(batch.targets,base,pred,batch.mask,batch.groups,config.alpha_ridge)
    gamma=trial['alpha'] if trial['admissible'] else 0.
    refit=fit_retrieval_field(batch,config); works.append(refit.work)
    model=replace(refit.model,alpha=refit.model.alpha*gamma)
    history=[dict(event='outer_group_transfer',folds=folds,transfer_alpha=gamma,**trial),
             dict(event='all_F_refit',refit_alpha=refit.model.alpha,selected_step=refit.selected_step,history=refit.history)]
    work={key:sum(w[key] for w in works) for key in ('model_fits','adam_updates','joint_backwards','episode_banks','final_inference_banks','checkpoints','total_pair_scores','fixed_mixture_build_pairs','fixed_mixture_builds')}
    work['max_fit_fixed_mixture_cache_bytes']=max(w['fixed_mixture_cache_bytes'] for w in works)
    work.update(outer_prediction_pairs=sum(sum(g==group for g in batch.groups)*len(state.bank.atom_ids) for group,state in zip(groups,states)),
                outer_predictions=len(batch.row_ids),mode=config.mode,
                cost_note='training pair-score count separate from outer forward pairs; no solver/encoder passes')
    return RetrievalFitResult(model,history,'COMPLETE' if model.alpha>0 else 'STALLED_VALID',tuple(states),
                              frozen(pred),frozen(base),frozen(batch.targets),_immutable(batch.mask,bool),batch.row_ids,batch.groups,refit.selected_step,work)


def save_retrieval_result(result,directory):
    """Persist explicit reference-backed inference state, plus separate evidence."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    result.model.save(directory/'model.npz')
    fold_paths=[]
    for i,model in enumerate(result.fold_states):
        name=f'fold_{i:02d}.npz'; model.save(directory/name); fold_paths.append(name)
    metadata=dict(status=result.status,history=result.history,work=result.work,selected_step=result.selected_step,
                  fold_states=fold_paths,crossfit_arrays=result.crossfit_predictions is not None)
    temp=directory/'history.json.tmp'; temp.write_text(json.dumps(metadata,allow_nan=False,indent=2),encoding='utf-8'); temp.replace(directory/'history.json')
    if result.crossfit_predictions is not None:
        temp=directory/'crossfit.npz.tmp'
        with temp.open('wb') as handle:
            np.savez_compressed(handle,predictions=result.crossfit_predictions,baselines=result.crossfit_baselines,
                                targets=result.crossfit_targets,mask=result.crossfit_mask,row_ids=np.asarray(result.crossfit_row_ids),
                                groups=np.asarray(result.crossfit_groups),gene_ids=np.asarray(result.model.bank.gene_ids))
        temp.replace(directory/'crossfit.npz')
