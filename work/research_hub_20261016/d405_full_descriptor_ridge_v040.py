"""Full197 ORIGINAL14 -> full2312(+relative XY) -> native raw-count ridge.

Independent simple same-information reference; no learned full-H comparator
replacement and no import-time execution. All source-entry weights/masks/zeros
remain original. Head objective: sum_ng w_ng(y-b-Xbeta)^2 + lambda/G||beta||².
Intercept is unpenalized; clipping negative predictions occurs only at query.
"""
import copy
from dataclasses import asdict, replace
import math
import torch
from work.research_hub_20261016.d405_full_h_v039 import (
    FullHEncoder, FullHConfig, plain_hash, tensor_hash, relative_positions)


def _finite64(name,x):
    if not isinstance(x,torch.Tensor) or x.dtype!=torch.float64 or x.device.type!='cpu' or not bool(torch.isfinite(x).all()):
        raise ValueError(name+' requires finite CPU float64 tensor')


@torch.no_grad()
def solve_masked_ridge(X, counts, observed, source_ids, *, ridge, gene_chunk=128,
                       method='auto'):
    """Pure-tensor exact weighted masked ridge; no RNA/H loading.

    Source s has w=1/(S * observed entries in s), including zeros and all genes.
    Returns d*G coefficients and compact work/objective/KKT accounting. Identical
    masks share ONE factorization. Auto selects min(n_observed,d) solve dimension.
    Explicit primal/dual modes support independent constructed equivalence checks.
    ridge must be a fixed positive numeric lambda, effective penalty lambda/G.
    """
    _finite64('X',X)
    if X.ndim!=2 or min(X.shape)<1 or counts.ndim!=2 or counts.shape[0]!=len(X):
        raise ValueError('nonempty X[n,d], counts[n,G] required')
    if counts.dtype!=torch.float64 or counts.device.type!='cpu' or observed.dtype!=torch.bool or observed.device.type!='cpu' or observed.shape!=counts.shape:
        raise ValueError('CPU64 counts and exact bool mask required')
    yobs=counts[observed]
    if not bool(torch.isfinite(yobs).all()) or bool((yobs<0).any()) or bool((yobs!=yobs.floor()).any()):
        raise ValueError('observed native nonnegative integer counts required')
    if len(source_ids)!=len(X) or any(not isinstance(s,str) or not s for s in source_ids):
        raise ValueError('one explicit source id per native row')
    if type(ridge) not in (float,int) or not math.isfinite(ridge) or ridge<=0:
        raise ValueError('fixed positive finite numeric ridge required')
    if type(gene_chunk)!=int or not 1<=gene_chunk<=10000 or method not in ('auto','dual','primal'):
        raise ValueError('explicit bounded chunk and solve method')
    G=counts.shape[1]
    if G<1 or bool((observed.sum(0)==0).any()):
        raise ValueError('every reported gene needs native fitting measurements')
    sources=sorted(set(source_ids)); rowweights=torch.zeros(len(X),dtype=torch.float64)
    for source in sources:
        rows=torch.tensor([s==source for s in source_ids])
        entries=int(observed[rows].sum())
        if entries==0: raise ValueError('each fitting source needs measurements')
        rowweights[rows]=1./(len(sources)*entries)
    masks,inverse=torch.unique(observed.T,dim=0,return_inverse=True)
    beta=torch.empty(X.shape[1],G,dtype=torch.float64)
    intercept=torch.empty(G,dtype=torch.float64)
    effective=float(ridge)/G
    groups=[]; objective=0.; max_gradient=0.; max_intercept_gradient=0.
    for group,mask in enumerate(masks):
        genes=torch.where(inverse==group)[0]; rows=torch.where(mask)[0]
        x=X[rows]; w=rowweights[rows]; mass=w.sum(); mean=(w[:,None]*x).sum(0)/mass
        xc=x-mean; sw=w.sqrt(); Z=sw[:,None]*xc
        use_dual=method=='dual' or method=='auto' and len(rows)<X.shape[1]
        matrix=Z@Z.T if use_dual else Z.T@Z
        matrix=matrix+effective*torch.eye(len(matrix),dtype=torch.float64)
        factor=torch.linalg.cholesky(matrix)
        group_obj=0.
        for begin in range(0,len(genes),gene_chunk):
            cols=genes[begin:begin+gene_chunk]; y=counts[rows[:,None],cols[None,:]]
            ym=(w[:,None]*y).sum(0)/mass; yc=y-ym
            target=sw[:,None]*yc
            b=Z.T@torch.cholesky_solve(target,factor) if use_dual else torch.cholesky_solve(Z.T@target,factor)
            bias=ym-mean@b
            if not bool(torch.isfinite(b).all() & torch.isfinite(bias).all()):
                raise FloatingPointError('ridge solve nonfinite; no returned fitted state')
            beta[:,cols]=b; intercept[cols]=bias
            err=x@b+bias-y
            obj=(w[:,None]*err.square()).sum()+effective*b.square().sum()
            group_obj+=float(obj)
            gradient=2*(x.T@(w[:,None]*err)+effective*b)
            bg=2*(w[:,None]*err).sum(0)
            max_gradient=max(max_gradient,float(gradient.abs().max()))
            max_intercept_gradient=max(max_intercept_gradient,float(bg.abs().max()))
        objective+=group_obj
        groups.append(dict(outputs=len(genes),observed_rows=len(rows),solve_dimension=len(matrix),
                           method='dual' if use_dual else 'primal',objective=group_obj))
    return dict(beta=beta,intercept=intercept,receipt=dict(
        objective='original source-entry masked raw-count SSE + ridge/G * slope norm squared; intercept unpenalized',
        ridge=float(ridge),effective_penalty=effective,native_rows=len(X),outputs=G,
        observed_entries=int(observed.sum()),observed_zero_entries=int((yobs==0).sum()),
        source_entries={s:sum(int(observed[i].sum()) for i,t in enumerate(source_ids) if s==t) for s in sources},
        all_native_H_rows_used=True,mask_patterns=len(masks),factorizations=len(groups),
        groups=groups,original_objective=objective,max_slope_gradient=max_gradient,
        max_intercept_gradient=max_intercept_gradient,gene_chunk=gene_chunk))


def _check_original(front):
    if type(front) is not FullHEncoder or not front.scaler_fitting_fields:
        raise ValueError('actual fitted original full197 normalization required')
    if front.full_config.tail_trainable or any(p.requires_grad for p in front.tail.parameters()):
        raise ValueError('frozen original tail required')
    current=dict(front.tail.named_parameters())
    if set(current)!=set(front.original_state) or any(not torch.equal(current[k],v) for k,v in front.original_state.items()):
        raise ValueError('tail differs from ORIGINAL14 ancestor')
    _finite64('saved original derived mean',front.derived_mean)
    _finite64('saved original derived scale',front.derived_scale)
    if bool((front.derived_scale<=0).any()): raise ValueError('positive saved scale required')


@torch.no_grad()
def _features(front,field,position_mode):
    _check_original(front)
    # derived() consumes complete 197x768 local AND context roles before pooling.
    full=(front.derived(field)-front.derived_mean)/front.derived_scale
    if position_mode=='whole_field_relative_xy':
        full=torch.cat((full,relative_positions(field).to(torch.float64)),1)
    elif position_mode!='none': raise ValueError('declared position_mode required')
    _finite64('full original descriptor',full)
    return full


class FullDescriptorRidge:
    """Query only H; predicts every native support before any requested slice."""
    def __init__(self,front,panel,head,position_mode,ancestry):
        _check_original(front)
        self.front=front; self.panel=tuple(panel); self.beta=head['beta'].detach().clone()
        self.intercept=head['intercept'].detach().clone(); self.position_mode=position_mode
        self.ancestry=copy.deepcopy(ancestry); self.receipt=copy.deepcopy(head['receipt'])
        self._validate()

    def _validate(self):
        if not self.panel or len(set(self.panel))!=len(self.panel): raise ValueError('unique ordered panel')
        if self.position_mode not in ('none','whole_field_relative_xy'): raise ValueError('position mode')
        d=2314 if self.position_mode=='whole_field_relative_xy' else 2312
        _finite64('beta',self.beta); _finite64('intercept',self.intercept)
        if self.beta.shape!=(d,len(self.panel)) or self.intercept.shape!=(len(self.panel),): raise ValueError('head shape')

    @torch.no_grad()
    def predict(self,field,target_ids=None):
        self._validate()
        full=(_features(self.front,field,self.position_mode)@self.beta+self.intercept).clamp_min(0)
        _finite64('prediction',full)
        ids=field.support_ids if target_ids is None else tuple(target_ids)
        lookup={s:i for i,s in enumerate(field.support_ids)}
        if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(lookup): raise ValueError('native target IDs')
        return full[torch.tensor([lookup[s] for s in ids],dtype=torch.long)]

    def state(self):
        """Weights-only-compatible H-only predictor, without train counts/raw H."""
        _check_original(self.front); self._validate()
        front=self.front
        return dict(schema='d405.full_descriptor_ridge.v040',panel=list(self.panel),
            beta=self.beta.clone(),intercept=self.intercept.clone(),position_mode=self.position_mode,
            original_state={k:v.clone() for k,v in front.original_state.items()},
            origin=front.origin.to_dict(),config=asdict(front.full_config),
            mean=front.derived_mean.clone(),scale=front.derived_scale.clone(),
            raw_recipe=copy.deepcopy(front.raw_recipe),raw_recipe_hash=front.raw_recipe_hash,
            scaler_fields=list(front.scaler_fitting_fields),
            scaler_signatures=list(front.scaler_fitting_raw_signatures),
            ancestry=copy.deepcopy(self.ancestry),receipt=copy.deepcopy(self.receipt))

    @classmethod
    def from_state(cls,state):
        if state.get('schema')!='d405.full_descriptor_ridge.v040': raise ValueError('state schema')
        with torch.random.fork_rng(devices=[]):
            front=FullHEncoder(FullHConfig(**state['config']),state['original_state'],state['origin'])
        front.derived_mean.copy_(state['mean']); front.derived_scale.copy_(state['scale'])
        front.scaler_fitting_fields=tuple(state['scaler_fields'])
        front.scaler_fitting_raw_signatures=tuple(state['scaler_signatures'])
        front.raw_recipe=copy.deepcopy(state['raw_recipe']); front.raw_recipe_hash=state['raw_recipe_hash']
        if plain_hash(front.raw_recipe)!=front.raw_recipe_hash: raise ValueError('saved raw recipe identity')
        return cls(front,state['panel'],state,state['position_mode'],state['ancestry'])


@torch.no_grad()
def fit_full_descriptor_ridge(fields,contract,shared_original_front,*,ridge,
                              position_mode='whole_field_relative_xy',gene_chunk=128):
    """Explicit fit API; authoring/import does not execute it.

    shared_original_front may have a trainable configuration for other arms;
    its tail must still exactly equal ORIGINAL14. Deep-copy then freeze it here.
    Reuses its exact original fitting-only saved normalization; no re-fitting.
    """
    fields=tuple(fields); contract.validate(fields)
    front=copy.deepcopy(shared_original_front)
    front.full_config=replace(front.full_config,tail_trainable=False,checkpoint_tail=False)
    front.tail.requires_grad_(False); _check_original(front)
    signatures=tuple(t.h.signature() for t in fields)
    if front.scaler_fitting_fields!=tuple(t.h.field_id for t in fields) or front.scaler_fitting_raw_signatures!=signatures:
        raise ValueError('saved original normalization must match exact fitting H fields')
    X=torch.cat([_features(front,t.h,position_mode) for t in fields])
    head=solve_masked_ridge(X,torch.cat([t.counts for t in fields]),torch.cat([t.observed for t in fields]),
        [t.source_id for t in fields for _ in t.h.support_ids],ridge=ridge,gene_chunk=gene_chunk)
    if signatures!=tuple(t.h.signature() for t in fields): raise ValueError('fitting H changed')
    ancestry=dict(feature='FullHEncoder.derived ORIGINAL14 full197 -> weighted local mean/std + contextCLS + geometry/RGB',
        full_descriptor_width=X.shape[1],position_mode=position_mode,feature_identity=contract.feature_identity,
        fitting_sources=list(contract.fitting_sources),excluded_sources=list(contract.excluded_sources),
        scaler='exact saved original source-equal 2312 normalization',
        original_tail_identity=front.origin.initial_tail_identity,
        full_H_signatures=list(signatures),native_source_entries=head['receipt']['source_entries'],
        original_mean_sha256=tensor_hash(front.derived_mean),original_scale_sha256=tensor_hash(front.derived_scale))
    return FullDescriptorRidge(front,contract.panel,head,position_mode,ancestry)
