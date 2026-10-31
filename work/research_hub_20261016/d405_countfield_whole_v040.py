"""Bounded Poisson count-field teacher -> KL-constrained native student.

Pure CPU64 core; actual frozen ORIGINAL14/full2314 adapter is lazy. No import
I/O, fitting, NB-equivalence, real-data admission or scientific success claim.
Shared positive scale grid/prior are FIXED with E[d]=1. All state totals remain
free. Each undirected tree has its OWN normalizer and mixture identity.
"""
from dataclasses import dataclass,asdict
import copy
import hashlib
import json
import math
from pathlib import Path
import torch
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate

from work.research_hub_20261016.d406_fit_control_v041 import controlled_fit

TEACHER_BUNDLE_SCHEMA='d405.countfield.shared_teacher.v040'


@dataclass(frozen=True)
class CountFieldSpec:
    states:int=2
    metrics:tuple=((1.,1.),(2.,.5))
    dgrid:tuple=(.5,1.,1.5)
    dprior:tuple=(.25,.5,.25)
    edge_length:float=1.
    theta_bound:float=2.
    interaction_family:str='full_symmetric_centered'
    interaction_bound:float=2.
    interaction_residual_ridge:float=0.
    emission_lower:float=1e-5
    emission_upper:float=10000.
    gamma_shape:float=1.01
    gamma_rate:float=1e-4
    gamma_policy:str='anchored_gene_MODE'
    gamma_epsilon:float=.01
    theta_ridge:float=1e-5
    teacher_steps:int=4
    teacher_h_steps:int=2
    teacher_step:float=.1
    teacher_h_solver:str='legacy'
    teacher_h_inner_steps:int=64
    teacher_h_memory:int=8
    teacher_h_quadratic_steps:int=30
    teacher_h_armijo_trials:int=20
    teacher_h_max_calls:int=500000
    backtracks:int=12
    native_steps:int=3
    native_h_step:float=.05
    native_qp_steps:int=256
    gene_block:int=64
    native_upper:float=10000.
    native_ridge:float=.01
    native_kl_delta:float=.05
    seed:int=405

    def validate(self):
        if self.teacher_h_solver not in ('legacy','compact_pqn','gram_metric_moments'):raise ValueError('explicit teacher H solver')
        for name,cap in [('teacher_h_inner_steps',64),('teacher_h_memory',8),('teacher_h_quadratic_steps',30),('teacher_h_armijo_trials',20),('teacher_h_max_calls',2000000)]:
            if type(getattr(self,name)) is not int or not 1<=getattr(self,name)<=cap:raise ValueError('finite new teacher cap '+name)
        if self.teacher_h_solver in ('compact_pqn','gram_metric_moments') and self.teacher_steps>40:raise ValueError('new teacher outer cap40')
        for key in ('states','teacher_steps','teacher_h_steps','backtracks','native_steps','native_qp_steps','gene_block'):
            if type(getattr(self,key))!=int or not 1<=getattr(self,key)<=10000:raise ValueError('bounded integer '+key)
        if self.states>32:raise ValueError('at most32 discrete states')
        if self.interaction_family not in ('potts','full_symmetric_centered'):raise ValueError('explicit interaction family')
        for key in ('interaction_bound','interaction_residual_ridge'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<0:raise ValueError('nonnegative finite '+key)
        if self.gamma_policy not in ('anchored_gene_MODE','legacy_fixed'):raise ValueError('explicit Gamma prior policy')
        if not math.isfinite(self.gamma_epsilon) or self.gamma_epsilon<=0:raise ValueError('positive fixed Gamma epsilon for proper anchored prior')
        for key in ('edge_length','theta_bound','emission_lower','emission_upper','gamma_rate','teacher_step','native_h_step','native_upper','native_ridge'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<=0:raise ValueError('positive finite '+key)
        if self.emission_lower>=self.emission_upper or self.gamma_shape<1 or not math.isfinite(self.gamma_shape) or self.theta_ridge<0 or not math.isfinite(self.theta_ridge):raise ValueError('emission/Gamma/ridge bounds')
        if self.native_kl_delta<0 or math.isnan(self.native_kl_delta):raise ValueError('nonnegative KL delta or infinity')
        if type(self.seed)!=int or not 0<=self.seed<2**63:raise ValueError('seed')
        if not self.metrics or len(self.metrics)>16 or any(len(m)!=2 or any(not math.isfinite(v) or v<=0 for v in m) for m in self.metrics):raise ValueError('fixed positive geometry metrics')
        d=torch.tensor(self.dgrid,dtype=torch.float64);p=torch.tensor(self.dprior,dtype=torch.float64)
        if d.ndim!=1 or d.numel()<1 or d.numel()>32 or d.shape!=p.shape or not bool(torch.isfinite(d).all()&torch.isfinite(p).all()) or bool((d<=0).any()|(p<=0).any()) or abs(float(p.sum())-1)>1e-12 or abs(float(d@p)-1)>1e-12:raise ValueError('FIXED positive scale law must sum1 and E[d]=1')


def finite64(name,x):
    if not isinstance(x,torch.Tensor) or x.dtype!=torch.float64 or x.device.type!='cpu' or not bool(torch.isfinite(x).all()):raise ValueError(name+' finite CPU64 required')


@dataclass(frozen=True)
class CoreH:
    ids:tuple
    positions:torch.Tensor
    x:torch.Tensor

    def validate(self):
        finite64('positions',self.positions);finite64('descriptor',self.x)
        n=len(self.ids)
        if n<1 or len(set(self.ids))!=n or any(not isinstance(s,str) or not s for s in self.ids) or self.positions.shape!=(n,2) or self.x.ndim!=2 or self.x.shape[0]!=n or self.x.shape[1]<1:raise ValueError('all native H supports and descriptors')


@dataclass(frozen=True)
class CoreCounts:
    h:CoreH
    source:str
    y:torch.Tensor
    mask:torch.Tensor
    assay_id:str=''

    def validate(self):
        self.h.validate()
        if not isinstance(self.assay_id,str) or not self.assay_id:raise ValueError('explicit COMPLETE-H-field/slide assay_id required for shared scale')
        if not self.source or self.y.dtype!=torch.float64 or self.y.device.type!='cpu' or self.y.ndim!=2 or self.y.shape[0]!=len(self.h.ids) or self.y.shape[1]<1 or self.mask.shape!=self.y.shape or self.mask.dtype!=torch.bool or self.mask.device.type!='cpu':raise ValueError('native count/mask/source contract')
        v=self.y[self.mask]
        if not bool(torch.isfinite(v).all()) or bool((v<0).any()|(v!=v.floor()).any()):raise ValueError('observed nonnegative integer counts')


def geometry_trees(h,spec):
    """O(R*n**2) frontier Prim; same (distance,parentID,nodeID) historical ties.

    Distance storage is O(n**2), frontier O(n). No all-admitted cross product is
    rescanned each iteration, and no count-adaptive topology search occurs.
    """
    h.validate();trees=[];n=len(h.ids)
    for metric in spec.metrics:
        dist=((h.positions[:,None]-h.positions[None])*h.positions.new_tensor(metric)).square().sum(2)
        root=min(range(n),key=lambda i:h.ids[i]);edges=[]
        frontier={j:(float(dist[root,j]),h.ids[root],h.ids[j],root,j) for j in range(n) if j!=root}
        while frontier:
            _,_,_,i,j=min(frontier.values())
            edges.append((min(i,j),max(i,j)));del frontier[j]
            for remaining in frontier:
                candidate=(float(dist[j,remaining]),h.ids[j],h.ids[remaining],j,remaining)
                if candidate<frontier[remaining]:frontier[remaining]=candidate
        trees.append(tuple(sorted(edges)))
    return tuple(trees)


def tree_sum_product(unary,pair,edges,root=0):
    """Exact log partition and node/edge marginals; differentiable messages."""
    n,K=unary.shape
    if not 0<=root<n or len(edges)!=n-1 or pair.shape!=(len(edges),K,K):raise ValueError('tree/potential shapes')
    adjacency=[[] for _ in range(n)]
    for e,(i,j) in enumerate(edges):
        if not 0<=i<j<n:raise ValueError('canonical undirected edges')
        adjacency[i].append((j,e));adjacency[j].append((i,e))
    parent={root:None};order=[root]
    for i in order:
        for j,e in adjacency[i]:
            if j==parent[i]:continue
            if j in parent:raise ValueError('cyclic tree')
            parent[j]=i;order.append(j)
    if len(order)!=n:raise ValueError('disconnected tree')
    messages={}
    def cavity(i,excluded):
        total=unary[i]
        for j,_ in adjacency[i]:
            if j!=excluded:total=total+messages[j,i]
        return total
    def send(i,j,e):
        matrix=pair[e] if edges[e][0]==i else pair[e].T
        messages[i,j]=torch.logsumexp(cavity(i,j)[:,None]+matrix,0)
    for i in order[:0:-1]:
        j=parent[i];e=next(e for other,e in adjacency[i] if other==j);send(i,j,e)
    logZ=torch.logsumexp(cavity(root,None),0)
    for i in order:
        for j,e in adjacency[i]:
            if parent.get(j)==i:send(i,j,e)
    nodes=torch.stack([torch.softmax(cavity(i,None),0) for i in range(n)])
    beliefs=[]
    for e,(i,j) in enumerate(edges):
        v=cavity(i,j)[:,None]+cavity(j,i)[None,:]+pair[e]
        beliefs.append(torch.softmax(v.reshape(-1),0).reshape(K,K))
    edge=torch.stack(beliefs) if beliefs else unary.new_empty((0,K,K))
    return dict(logZ=logZ,nodes=nodes,edges=edge)


def potentials(h,theta,edges,spec):
    x=torch.cat((h.x,torch.ones(len(h.ids),1,dtype=torch.float64)),1)
    unary=x@theta['unary']
    K=unary.shape[1];centered=torch.eye(K,dtype=torch.float64)-torch.ones(K,K,dtype=torch.float64)/K
    # H-only computational support-distance unit, NOT physical capture size.
    # This keeps pixel coordinate units from silently annihilating all edges.
    distances=torch.cdist(h.positions,h.positions)
    positive=torch.where(distances>0,distances,torch.full_like(distances,float('inf')))
    nearest=positive.min(1).values;nearest=nearest[torch.isfinite(nearest)]
    pitch=nearest.median() if len(nearest) else unary.new_tensor(1.)
    features=[]
    for i,j in edges:
        d=(h.positions[i]-h.positions[j]).square().sum().sqrt()/(pitch*spec.edge_length)
        decay=torch.exp(-d)
        features.append(torch.stack((decay,decay*d,decay*torch.tanh((h.x[i]-h.x[j]).abs().mean()))))
    f=torch.stack(features) if features else unary.new_empty((0,3))
    if spec.interaction_family=='potts':
        if theta['edge'].shape!=(3,):raise ValueError('explicit Potts coefficients required')
        pair=(f@theta['edge'])[:,None,None]*centered[None]
    else:
        if theta['edge'].shape!=(3,K,K):raise ValueError('full symmetric centered matrices required; no implicit Potts cast')
        pair=torch.einsum('eh,hkl->ekl',f,theta['edge'])
    return unary,pair


def prior_field(h,theta,spec,trees=None):
    trees=geometry_trees(h,spec) if trees is None else trees
    parts=[]
    for edges in trees:
        u,b=potentials(h,theta,edges,spec);part=tree_sum_product(u,b,edges)
        parts.append(dict(part,unary=u,pair=b,topology=edges))
    alpha=torch.softmax(theta['mix'],0)
    gamma=sum(a*t['nodes'] for a,t in zip(alpha,parts))
    return dict(parts=parts,alpha=alpha,gamma=gamma)


def emission_terms(field,c,spec):
    """ONE NKG contraction per current emission table, reused over every r/q."""
    y=torch.where(field.mask,field.y,0.);m=field.mask.double()
    A=y@c.log().T;B=m@c.T;N=y.sum(1);constant=torch.lgamma(y+1).sum(1)
    d=c.new_tensor(spec.dgrid)
    return A[None]+N[None,:,None]*d.log()[:,None,None]-d[:,None,None]*B[None]-constant[None,:,None]


def count_posterior(field,theta,c,spec,trees=None):
    base=prior_field(field.h,theta,spec,trees);ell=emission_terms(field,c,spec)
    components=[];scores=[]
    for r,part in enumerate(base['parts']):
        row=[]
        for q in range(len(spec.dgrid)):
            post=tree_sum_product(part['unary']+ell[q],part['pair'],part['topology']);row.append(post)
            scores.append(base['alpha'][r].log()+math.log(spec.dprior[q])+post['logZ']-part['logZ'])
        components.append(row)
    scores=torch.stack(scores).reshape(len(spec.metrics),len(spec.dgrid));loglike=torch.logsumexp(scores.reshape(-1),0)
    weights=torch.softmax(scores.reshape(-1),0).reshape_as(scores)
    return dict(prior=base,components=components,weights=weights,loglike=loglike,emission_contractions=1)


def detached(value):
    if isinstance(value,torch.Tensor):return value.detach().clone()
    if isinstance(value,dict):return {k:detached(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(detached(v) for v in value)
    return value


def expected_prior_nll(post,h,theta,spec,trees):
    """Count-posterior q(r,z), D marginalized, retaining tree identity."""
    candidate=prior_field(h,theta,spec,trees);value=h.x.new_zeros(())
    for r,part in enumerate(candidate['parts']):
        for q,component in enumerate(post['components'][r]):
            value=value+post['weights'][r,q]*(part['logZ']-candidate['alpha'][r].log()-(component['nodes']*part['unary']).sum()-(component['edges']*part['pair']).sum())
    return value


def augmented_prior_kl(reference,h,theta,spec,trees):
    """EXACT KL over (tree identity, complete Z), not discarded-tree mixture KL."""
    candidate=prior_field(h,theta,spec,trees);value=h.x.new_zeros(())
    for a,old,new in zip(reference['alpha'],reference['parts'],candidate['parts']):
        value=value+a*((old['nodes']*(old['unary']-new['unary'])).sum()+(old['edges']*(old['pair']-new['pair'])).sum()-old['logZ']+new['logZ'])
    value=value+(reference['alpha']*(reference['alpha'].log()-candidate['alpha'].log())).sum()
    return value


def source_weights(fields):
    sources=sorted({f.source for f in fields})
    supports={s:sum(len(f.h.ids) for f in fields if f.source==s) for s in sources}
    entries={s:sum(int(f.mask.sum()) for f in fields if f.source==s) for s in sources}
    if any(v<=0 for v in entries.values()):raise ValueError('each native source needs observed counts')
    return [1/(len(sources)*supports[f.source]) for f in fields],{s:1/(len(sources)*entries[s]) for s in sources}


def centered_identity(K):
    return torch.eye(K,dtype=torch.float64)-torch.ones(K,K,dtype=torch.float64)/K


def project_interactions(value,spec):
    """Exact Euclidean projection: symmetric centered subspace, radial ball."""
    K=spec.states
    if spec.interaction_family=='potts':
        if value.shape!=(3,):raise ValueError('Potts interaction shape')
        return value.clamp(-spec.interaction_bound,spec.interaction_bound) if K>1 else torch.zeros_like(value)
    if value.shape!=(3,K,K):raise ValueError('full interaction shape')
    if K==1:return torch.zeros_like(value)
    C=centered_identity(K);symmetric=(value+value.transpose(1,2))/2
    centered=C[None]@symmetric@C[None]
    norm=centered.square().sum((1,2)).sqrt();radius=spec.interaction_bound*math.sqrt(K-1)
    scale=torch.minimum(torch.ones_like(norm),radius/torch.where(norm>0,norm,torch.ones_like(norm)))
    return centered*scale[:,None,None]


def project_theta(theta,spec):
    return {k:project_interactions(v,spec) if k=='edge' else v.clamp(-spec.theta_bound,spec.theta_bound) for k,v in theta.items()}


def interaction_residual(B):
    K=B.shape[-1]
    if K==1:return torch.zeros_like(B)
    C=centered_identity(K);a=(B*C[None]).sum((1,2))/(K-1)
    return B-a[:,None,None]*C[None]


def theta_penalty(theta,spec):
    ordinary=theta['unary'].square().mean()+theta['mix'].square().mean()
    if spec.states==1:edge=theta['edge'].sum()*0;extra=edge
    elif spec.interaction_family=='potts':edge=theta['edge'].square().mean();extra=edge*0
    else:
        edge=theta['edge'].square().sum()/(3*(spec.states-1))
        extra=spec.interaction_residual_ridge*interaction_residual(theta['edge']).square().sum()/(3*(spec.states-1))
    return spec.theta_ridge*(ordinary+edge)+extra


def prepare_gamma_prior(fields,weights,spec,control=None):
    """ONE fitting-only prior record in the SAME teacher source/support units.

    Anchored mu is the Gamma penalty MODE, not its distributional mean. Positive
    epsilon yields proper shape1+tau*mu/rate tau priors. No EM refresh, per-entry
    reweighting or state-responsibility-dependent anchor is performed.
    """
    G=fields[0].y.shape[1];exposure=torch.zeros(G,dtype=torch.float64);total=exposure.clone()
    for begin in range(0,G,spec.gene_block):
        _check(control,"prior.gene.before")
        end=min(G,begin+spec.gene_block)
        for f,a in zip(fields,weights):
            mask=f.mask[:,begin:end]
            exposure[begin:end]+=a*mask.sum(0).to(torch.float64)
            total[begin:end]+=a*torch.where(mask,f.y[:,begin:end],0.).sum(0)
    if bool((exposure<=0).any()):raise ValueError('every reported gene needs positive teacher-weighted fitting exposure')
    mu=total/exposure
    tau=spec.gamma_epsilon*exposure/spec.states if spec.gamma_policy=='anchored_gene_MODE' else torch.full_like(exposure,spec.gamma_rate)
    log_power=tau*mu if spec.gamma_policy=='anchored_gene_MODE' else torch.full_like(mu,spec.gamma_shape-1)
    for name,value in (('prior exposure',exposure),('prior mode anchor',mu),('prior rate',tau),('prior log power',log_power)):finite64(name,value)
    if bool((tau<=0).any()):raise ValueError('proper fixed Gamma rates must remain positive in float64')
    return dict(policy=spec.gamma_policy,epsilon=spec.gamma_epsilon,exposure=exposure.detach(),pooled_mean=mu.detach(),
        tau=tau.detach(),log_power=log_power.detach(),zero_gene=(total==0),
        weighting='fixed per-source/native-support teacher weights, unchanged across EM/trials',
        field_weights=tuple(dict(assay_id=f.assay_id,patient_source=f.source,native_supports=len(f.h.ids),teacher_weight=float(a)) for f,a in zip(fields,weights)),
        anchor_interpretation=('empirical penalty MODE, not Gamma mean' if spec.gamma_policy=='anchored_gene_MODE' else 'legacy fixed Gamma mode=(shape-1)/rate; pooled mean is diagnostic only'),computed_once_before_EM=True)


def gamma_penalty(c,spec,prior):return (prior['tau'][None]*c-prior['log_power'][None]*c.log()).sum()


def teacher_objective(fields,theta,c,spec,trees,weights,prior):
    return sum(a*(-count_posterior(f,theta,c,spec,t)['loglike']) for f,t,a in zip(fields,trees,weights))+gamma_penalty(c,spec,prior)+theta_penalty(theta,spec)


def emission_proposal(fields,posts,weights,c,spec,prior,control=None):
    numerator=torch.zeros_like(c);denominator=torch.zeros_like(c);d=c.new_tensor(spec.dgrid)
    for field,post,a in zip(fields,posts,weights):
        _check(control,"teacher.emission.field.before")
        # r_ikq = sum_tree posterior(tree,q)*posterior(z_i|tree,q,Y)
        responsibility=sum(post['weights'][r,:,None,None]*torch.stack([v['nodes'] for v in row]) for r,row in enumerate(post['components']))
        y=torch.where(field.mask,field.y,0.);m=field.mask.double()
        numerator+=a*responsibility.sum(0).T@y
        denominator+=a*(responsibility*d[:,None,None]).sum(0).T@m
        _check(control,"teacher.emission.field.after")
    return ((numerator+prior['log_power'][None])/(denominator+prior['tau'][None])).clamp(spec.emission_lower,spec.emission_upper)


def initial_parameters(fields,spec,prior,weights):
    D=fields[0].h.x.shape[1];K=spec.states;G=fields[0].y.shape[1]
    generator=torch.Generator().manual_seed(spec.seed)
    theta=dict(unary=.02*torch.randn(D+1,K,dtype=torch.float64,generator=generator),
        edge=.02*torch.randn(3,dtype=torch.float64,generator=generator),mix=torch.zeros(len(spec.metrics),dtype=torch.float64))
    theta['unary']=theta['unary'].clamp(-spec.theta_bound,spec.theta_bound)
    theta['mix']=theta['mix'].clamp(-spec.theta_bound,spec.theta_bound)
    scalar=theta['edge'].clamp(-spec.interaction_bound,spec.interaction_bound)
    if K==1:scalar=torch.zeros_like(scalar)
    theta['edge']=(scalar[:,None,None]*centered_identity(K)[None] if spec.interaction_family=='full_symmetric_centered' else scalar)
    sums=torch.zeros(K,G,dtype=torch.float64);numbers=torch.zeros_like(sums)
    direction=torch.randn(D,dtype=torch.float64,generator=generator)
    for f,a in zip(fields,weights):
        order=torch.argsort(f.h.x@direction,stable=True);labels=torch.empty(len(order),dtype=torch.long)
        labels[order]=torch.arange(len(order))*K//len(order)
        for k in range(K):
            rows=labels==k;sums[k]+=a*torch.where(f.mask[rows],f.y[rows],0.).sum(0);numbers[k]+=a*f.mask[rows].sum(0).to(torch.float64)
    c=((sums+prior['log_power'][None])/(numbers+prior['tau'][None])).clamp(spec.emission_lower,spec.emission_upper)
    c=(c*torch.exp(.03*torch.randn(K,G,dtype=torch.float64,generator=generator))).clamp(spec.emission_lower,spec.emission_upper)
    if spec.gamma_policy=='anchored_gene_MODE':c[:,prior['zero_gene']]=spec.emission_lower
    return theta,c


def _check(control,phase):
    if control is not None:control.check(phase)


def _checked(ctl,phase,fn,*args,**kwargs):
    _check(ctl,phase+'.before');value=fn(*args,**kwargs);_check(ctl,phase+'.after');return value


def _teacher_value(fields,theta,c,spec,trees,weights,prior,control):
    value=gamma_penalty(c,spec,prior)+theta_penalty(theta,spec)
    for f,t,a in zip(fields,trees,weights):
        value=value-a*_checked(control,'teacher.objective.field',count_posterior,f,theta,c,spec,t)['loglike']
    return value


def _fresh_posts(fields,theta,c,spec,trees,control):
    return [detached(_checked(control,'teacher.E.field',count_posterior,f,theta,c,spec,t)) for f,t in zip(fields,trees)]


def _surrogate(fields,posts,theta,spec,trees,weights,control):
    return sum(a*_checked(control,'teacher.H.field',expected_prior_nll,p,f.h,theta,spec,t) for f,p,t,a in zip(fields,posts,trees,weights))+theta_penalty(theta,spec)


def h_support_gap(theta,gradients,spec):
    """Support-function bound for THIS fixed-q convex linear-H subproblem only.

    Floating arithmetic, not an interval certificate or global GEM bound.
    Each centered-symmetric matrix has its own radius bound*sqrt(K-1).
    """
    total=0.;parts={}
    for k,g in gradients.items():
        if k!='edge':v=torch.where(g>=0,-spec.theta_bound,spec.theta_bound)
        elif spec.interaction_family=='potts':
            v=torch.where(g>=0,-spec.interaction_bound,spec.interaction_bound) if spec.states>1 else torch.zeros_like(g)
        else:
            C=centered_identity(spec.states);projected=C[None]@((g+g.transpose(1,2))/2)@C[None]
            norm=projected.square().sum((1,2)).sqrt();radius=spec.interaction_bound*math.sqrt(spec.states-1)
            v=-radius*projected/torch.where(norm>0,norm,torch.ones_like(norm))[:,None,None]
        parts[k]=float((g*(theta[k]-v)).sum());total+=parts[k]
    return dict(gap=max(0.,total),parts=parts,scope='fixed_q_convex_H_only_NO_global_GEM_certificate',floating_not_interval=True)


def teacher_diagnostics(fields,theta,c,spec,trees,weights,prior,control=None):
    posts=_fresh_posts(fields,theta,c,spec,trees,control)
    active={k:v.detach().requires_grad_() for k,v in theta.items()}
    loss=_surrogate(fields,posts,active,spec,trees,weights,control)
    gs=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
    gradient={k:torch.zeros_like(v) if g is None else g for (k,v),g in zip(active.items(),gs)}
    if any(not bool(torch.isfinite(g).all()) for g in gradient.values()):raise FloatingPointError('fresh H gradient')
    result=h_support_gap(theta,gradient,spec);result['normalized_gap']=result['gap']/max(1.,abs(float(loss)))
    proposal=_checked(control,'teacher.fresh_emission',emission_proposal,fields,posts,weights,c,spec,prior,control=control)
    def emission_surrogate(x):
        # Exact fixed-q Q difference: derivative at c determines S and E via
        # the same sufficient statistics as the closed-form proposal.
        numerator=torch.zeros_like(c);denominator=torch.zeros_like(c);d=c.new_tensor(spec.dgrid)
        for f,p,a in zip(fields,posts,weights):
            _check(control,'teacher.emission_diagnostic.field.before')
            r=sum(p['weights'][j,:,None,None]*torch.stack([v['nodes'] for v in row]) for j,row in enumerate(p['components']))
            numerator+=a*r.sum(0).T@torch.where(f.mask,f.y,0.)
            denominator+=a*(r*d[:,None,None]).sum(0).T@f.mask.double()
            _check(control,'teacher.emission_diagnostic.field.after')
        return ((denominator+prior['tau'][None])*x-(numerator+prior['log_power'][None])*x.log()).sum()
    gain=float(emission_surrogate(c)-emission_surrogate(proposal))
    objective=float(_teacher_value(fields,theta,c,spec,trees,weights,prior,control))
    result.update(fresh_q=True,emission_surrogate_gain=max(0.,gain),emission_relative_gain=max(0.,gain)/max(1.,abs(objective)),
        emission_max_displacement=float((proposal-c).abs().max()),outer_GEM_nonconvex=True)
    return result


def _fit_teacher_controlled(fields,theta,c,spec,trees,weights,prior,control):
    start_theta=detached(theta)
    objective=float(_teacher_value(fields,theta,c,spec,trees,weights,prior,control));initial=objective;events=[]
    if not math.isfinite(objective):raise FloatingPointError('initial teacher')
    def accept(iteration,diagnostics=None):
        control.accept(dict(kind='teacher',theta=theta,cT=c,prior=prior,spec=asdict(spec),objective=objective,iteration=iteration,diagnostics=diagnostics),phase='teacher.accepted',work=dict(iteration=iteration))
    accept(-1)
    for iteration in range(spec.teacher_steps):
        posts=_fresh_posts(fields,theta,c,spec,trees,control);oldc=c
        proposal=_checked(control,'teacher.emission',emission_proposal,fields,posts,weights,c,spec,prior,control=control);attempts=[]
        for trial in range(spec.backtracks):
            proposed=oldc+(.5**trial)*(proposal-oldc)
            value=float(_teacher_value(fields,theta,proposed,spec,trees,weights,prior,control))
            _check(control,'teacher.emission.trial.before_accept');ok=math.isfinite(value) and value<=objective
            attempts.append(dict(block='emission',trial=trial,accepted=ok,objective=value))
            control.emit(dict(phase='teacher.emission.trial',trial=trial,accepted=ok,finite=math.isfinite(value)))
            if ok:c=proposed.detach();objective=value;break
        for inner in range(spec.teacher_h_steps):
            active={k:v.detach().requires_grad_() for k,v in theta.items()};loss=_surrogate(fields,posts,active,spec,trees,weights,control)
            gs=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
            gs=tuple(torch.zeros_like(v) if g is None else g for v,g in zip(active.values(),gs))
            if any(not bool(torch.isfinite(g).all()) for g in gs):raise FloatingPointError('teacher H gradient')
            for trial in range(spec.backtracks):
                _check(control,'teacher.H.trial.before')
                candidate=project_theta({k:(theta[k]-spec.teacher_step*(.5**trial)*g).detach() for k,g in zip(theta,gs)},spec)
                after_s=_surrogate(fields,posts,candidate,spec,trees,weights,control)
                value=float(_teacher_value(fields,candidate,c,spec,trees,weights,prior,control))
                _check(control,'teacher.H.trial.before_accept')
                ok=bool(after_s<=loss.detach()) and math.isfinite(value) and value<=objective
                attempts.append(dict(block='H',inner=inner,trial=trial,accepted=ok,objective=value,surrogate=float(after_s)))
                control.emit(dict(phase='teacher.H.trial',trial=trial,accepted=ok,finite=math.isfinite(value)))
                if ok:theta=candidate;objective=value;break
        diagnostics=teacher_diagnostics(fields,theta,c,spec,trees,weights,prior,control)
        events.append(dict(iteration=iteration,after=objective,trials=attempts,diagnostics=diagnostics))
        movement=sum(float((theta[k]-start_theta[k]).square().sum()) for k in theta)
        diagnostics['H_movement_squared']=movement
        diagnostics['supported_stationary_initialization']=False
        accept(iteration,diagnostics)
        if movement>0 and diagnostics['normalized_gap']<=1e-3 and diagnostics['emission_relative_gain']<=1e-4:break
    movement=sum(float((theta[k]-start_theta[k]).square().sum()) for k in theta)
    diagnostics['H_movement_squared']=movement
    diagnostics['supported_stationary_initialization']=False
    status='LOCAL_STATIONARY_DIAGNOSTICS' if movement>0 and diagnostics['normalized_gap']<=1e-3 and diagnostics['emission_relative_gain']<=1e-4 else 'OPTIMIZATION_INCOMPLETE'
    # Outer latent GEM remains nonconvex, even when the convex H diagnostic is small.
    return theta,c,dict(initial=initial,final=objective,events=events,weighting='same fixed source/support weights for BOTH teacher GEM blocks; H never divided by G',fixed_scale_prior=True,diagnostics=diagnostics,status=status)


@controlled_fit
def fit_teacher(fields,theta,c,spec,trees,weights,prior,control=None):
    if spec.teacher_h_solver in ('compact_pqn','gram_metric_moments'):
        from work.research_hub_20261016.d406_teacher_H_solver_v041 import fit_teacher_atomic
        return fit_teacher_atomic(__import__(__name__,fromlist=['']),fields,theta,c,spec,trees,weights,prior,control)
    if control is not None:return _fit_teacher_controlled(fields,theta,c,spec,trees,weights,prior,control)
    events=[];objective=float(teacher_objective(fields,theta,c,spec,trees,weights,prior));initial=objective
    if not math.isfinite(objective):raise FloatingPointError('nonfinite initial teacher objective')
    for iteration in range(spec.teacher_steps):
        posts=[detached(count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)]
        oldc=c;proposal=emission_proposal(fields,posts,weights,c,spec,prior);attempts=[]
        for trial in range(spec.backtracks):
            proposed=oldc+(.5**trial)*(proposal-oldc)
            value=float(teacher_objective(fields,theta,proposed,spec,trees,weights,prior))
            accepted=math.isfinite(value) and value<=objective
            attempts.append(dict(block='emission',trial=trial,accepted=accepted,objective=value))
            if accepted:c=proposed.detach();objective=value;break
        for inner in range(spec.teacher_h_steps):
            active={k:v.detach().requires_grad_() for k,v in theta.items()}
            surrogate=sum(a*expected_prior_nll(p,f.h,active,spec,t) for f,p,t,a in zip(fields,posts,trees,weights))+theta_penalty(active,spec)
            gradients=torch.autograd.grad(surrogate,tuple(active.values()),allow_unused=True)
            gradients=tuple(torch.zeros_like(v) if g is None else g for v,g in zip(active.values(),gradients))
            if any(not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('teacher H gradient')
            for trial in range(spec.backtracks):
                candidate=project_theta({k:(theta[k]-spec.teacher_step*(.5**trial)*g).detach() for k,g in zip(theta,gradients)},spec)
                after_s=sum(a*expected_prior_nll(p,f.h,candidate,spec,t) for f,p,t,a in zip(fields,posts,trees,weights))+theta_penalty(candidate,spec)
                value=float(teacher_objective(fields,candidate,c,spec,trees,weights,prior))
                accepted=bool(after_s<=surrogate.detach()) and math.isfinite(value) and value<=objective
                attempts.append(dict(block='H',inner=inner,trial=trial,accepted=accepted,objective=value,surrogate=float(after_s),gradient_norm=sum(float(g.square().sum()) for g in gradients)**.5))
                if accepted:theta=candidate;objective=value;break
        events.append(dict(iteration=iteration,after=objective,trials=attempts))
    return theta,c,dict(initial=initial,final=objective,events=events,weighting='same fixed source/support weights for BOTH teacher GEM blocks; H never divided by G',fixed_scale_prior=True)


def native_objective(fields,theta,c,spec,trees,weights,control=None):
    value=c.new_zeros(())
    for f,t in zip(fields,trees):
        gamma=_checked(control,'native.objective.field',prior_field,f.h,theta,spec,t)['gamma']
        for start in range(0,c.shape[1],spec.gene_block):
            _check(control,'native.objective.gene.before')
            end=start+spec.gene_block;mask=f.mask[:,start:end]
            error=(gamma@c[:,start:end]-torch.where(mask,f.y[:,start:end],0.))[mask]
            value=value+weights[f.source]*error.square().sum()
            _check(control,"native.objective.gene.after")
    return value+(spec.native_ridge/c.shape[1])*c.square().sum()


@controlled_fit
@torch.no_grad()
def refit_native(fields,theta,spec,trees,weights,warm=None,control=None):
    if control is not None:
        if spec.native_qp_steps>4096:raise ValueError('controlled head declared cap4096')
        from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head
        features=[_checked(control,'native.head.field',prior_field,f.h,theta,spec,t)['gamma'] for f,t in zip(fields,trees)]
        coefficients,summary=refit_native_head(features,[f.y for f in fields],[f.mask for f in fields],
            [f.source for f in fields],weights,ridge=spec.native_ridge,upper=spec.native_upper,
            gene_block=spec.gene_block,warm=warm,max_sweeps=4096,control=control)
        summary['backend']='adaptive_native_head_v041'
        return coefficients,summary
    G=fields[0].y.shape[1];K=spec.states;lam=spec.native_ridge/G
    gammas=[_checked(control,'native.head.field',prior_field,f.h,theta,spec,t)['gamma'] for f,t in zip(fields,trees)]
    coefficients=torch.zeros(K,G,dtype=torch.float64) if warm is None else warm.clone();summaries=[]
    raw_scale=native_raw_risk_scale(fields,weights,control) if control is not None else None
    sweep_counts=[];worst=[]
    for begin in range(0,G,spec.gene_block):
        _check(control,'native.head.gene.before')
        end=min(G,begin+spec.gene_block);B=end-begin
        H=lam*torch.eye(K,dtype=torch.float64).repeat(B,1,1);rhs=torch.zeros(B,K,dtype=torch.float64);constant=torch.zeros(B,dtype=torch.float64);observed=torch.zeros(B,dtype=torch.long)
        for f,z in zip(fields,gammas):
            mask=f.mask[:,begin:end];y=torch.where(mask,f.y[:,begin:end],0.);w=mask.double()*weights[f.source]
            H+=torch.einsum('ng,ni,nj->gij',w,z,z);rhs+=torch.einsum('ng,ni->gi',w*y,z);constant+=(w*y.square()).sum(0);observed+=mask.sum(0)
        if bool((observed==0).any()):raise ValueError('every reported native gene needs measurements')
        a=coefficients[:,begin:end].T.clone()
        def quad(x):return torch.einsum('gi,gij,gj->g',x,H,x)-2*(rhs*x).sum(1)+constant
        solved=torch.linalg.solve(H,rhs[:,:,None]).squeeze(-1);feasible=(solved>=0).all(1)&(solved<=spec.native_upper).all(1)
        take=feasible&(quad(solved)<=quad(a));a=torch.where(take[:,None],solved,a)
        alpha=1/(2*torch.linalg.eigvalsh(H)[:,-1])
        cap=max(spec.native_qp_steps,4096) if control is not None else spec.native_qp_steps
        if control is not None and spec.native_qp_steps>4096:raise ValueError("controlled head declared cap4096")
        for sweep in range(cap):
            _check(control,"native.head.sweep.before")
            g=2*(torch.einsum('gij,gj->gi',H,a)-rhs)
            candidate=(a-alpha[:,None]*g).clamp(0,spec.native_upper)
            a=torch.where((quad(candidate)<=quad(a))[:,None],candidate,a)
            _check(control,'native.head.sweep.after')
            if control is not None and ((sweep+1)%min(spec.native_qp_steps,256)==0 or sweep+1==cap):
                probe=quadratic_box_certificate(a,H,rhs,constant,0.,spec.native_upper,reference_amplitude=1.,observed_entries=observed,ridge_lower_bound=torch.full((B,),lam,dtype=torch.float64))
                ps=probe['summary']
                if float(ps['normalized_sum'])<=1e-4 and float(ps['maximum_output_normalized'])<=1e-3 and float(ps['numerator_sum'])<=1e-3*raw_scale*B/G:break
        sweep_counts.append(sweep+1)
        cert=quadratic_box_certificate(a,H,rhs,constant,0.,spec.native_upper,reference_amplitude=1.,observed_entries=observed,ridge_lower_bound=torch.full((B,),lam,dtype=torch.float64))
        if control is not None:
            ratio=cert['guarded_excess_upper_bound']/cert['reference_energy'].clamp_min(torch.finfo(torch.float64).tiny)
            worst.append(dict(gene_index=begin+int(ratio.argmax()),ratio=float(ratio.max())))
        _check(control,'native.head.gene.after')
        coefficients[:,begin:end]=a.T;summaries.append({k:float(v) if isinstance(v,torch.Tensor) else v for k,v in cert['summary'].items()})
    summary=dict(outputs=G,observed_entries=sum(s['observed_entries_sum'] for s in summaries),
        guarded_excess_upper_bound=sum(s['numerator_sum'] for s in summaries),reference_energy=sum(s['reference_energy_sum'] for s in summaries),
        maximum_output_normalized=max(s['maximum_output_normalized'] for s in summaries),effective_penalty=lam,
        scope='fixed current H-only gamma bounded convex raw-native coefficient solve')
    if control is not None:
        U=summary['guarded_excess_upper_bound'];E=summary['reference_energy']
        adequate=U/max(E,torch.finfo(torch.float64).tiny)<=1e-4 and summary['maximum_output_normalized']<=1e-3 and U<=1e-3*raw_scale
        summary.update(raw_risk_scale=raw_scale,aggregate_normalized=U/max(E,torch.finfo(torch.float64).tiny),worst_blocks=worst,sweeps=sweep_counts,declared_sweep_cap=4096,status='HEAD_ADEQUATE' if adequate else 'HEAD_INCOMPLETE')
        if not adequate:control.stop('HEAD_INCOMPLETE','native.head',summary)
    return coefficients,summary


def native_raw_risk_scale(fields,weights,control=None):
    G=fields[0].y.shape[1];num=torch.zeros(G,dtype=torch.float64);den=torch.zeros_like(num)
    for f in fields:
        _check(control,'native.risk_scale.field.before')
        w=f.mask.double()*weights[f.source];num+=(w*torch.where(f.mask,f.y,0.)).sum(0);den+=w.sum(0)
        _check(control,'native.risk_scale.field.after')
    mean=num/den.clamp_min(torch.finfo(torch.float64).tiny);risk=0.
    for f in fields:
        _check(control,'native.risk_scale.residual.before')
        risk+=weights[f.source]*float((torch.where(f.mask,f.y-mean,0.)**2).sum())
        _check(control,'native.risk_scale.residual.after')
    return max(1.,risk)



def fingerprint(value):
    """Private tensor-content identity; never logs raw fitting values."""
    if isinstance(value,torch.Tensor):
        x=value.detach().cpu().contiguous()
        return hashlib.sha256(repr((str(x.dtype),tuple(x.shape))).encode()+x.numpy().tobytes()).hexdigest()
    if isinstance(value,dict):return {str(k):fingerprint(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [fingerprint(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return {'nonfinite_float':str(value)}
    return value


def digest(value):return hashlib.sha256(json.dumps(fingerprint(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def producer_sha():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def teacher_relevant_spec(spec):
    """Native-only budgets/penalties do not define the frozen teacher.

    gene_block only partitions independent pooled-Gamma anchor operations; its
    per-gene field reduction order is unchanged. Shared backtracks ARE relevant.
    """
    spec.validate()
    result={k:v for k,v in asdict(spec).items() if not k.startswith('native_') and k!='gene_block'}
    if spec.teacher_h_solver in ('compact_pqn','gram_metric_moments'):
        from work.research_hub_20261016.d406_teacher_H_solver_v041 import source_sha
        result['teacher_optimizer_source_sha256']=source_sha()
        if spec.teacher_h_solver=='gram_metric_moments':
            for name in ('d407_exact_h_moments_v042.py','d407_gram_h_solver_v042.py'):
                result[name+'_sha256']=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return result


def _validate_fitting_fields(fields,panel,spec):
    spec.validate();fields=tuple(fields)
    if not fields:raise ValueError('fitting fields required')
    for f in fields:f.validate()
    if len({f.assay_id for f in fields})!=len(fields):raise ValueError('one complete field per assay_id; join assay fragments before inference')
    G=fields[0].y.shape[1];D=fields[0].h.x.shape[1]
    if len(panel)!=G or len(set(panel))!=G or any(not isinstance(g,str) or not g for g in panel) or any(f.y.shape[1]!=G or f.h.x.shape[1]!=D for f in fields):raise ValueError('shared complete ordered panel/descriptor schema')
    return fields


def fitting_identity(fields,panel,spec):
    fields=_validate_fitting_fields(fields,panel,spec)
    return digest(dict(panel=tuple(panel),teacher_spec=teacher_relevant_spec(spec),producer=producer_sha(),
        torch_version=str(torch.__version__),fields=[dict(H=f.h.x,positions=f.h.positions,ids=f.h.ids,
            patient_source=f.source,assay_id=f.assay_id,mask=f.mask,observed_values=f.y[f.mask]) for f in fields]))


def teacher_targets(*,prior=None,post=None):
    """Shared node/pair/tree marginals; qY is not falsely a single-tree joint."""
    if (prior is None)==(post is None):raise ValueError('exactly one prior or posterior target')
    if post is None:
        mass=prior['alpha'];nodes=[v['nodes'] for v in prior['parts']];pairs=[v['edges'] for v in prior['parts']]
    else:
        mass=post['weights'].sum(1);nodes=[];pairs=[]
        for r,row in enumerate(post['components']):
            if float(mass[r])>0:
                weights=post['weights'][r]/mass[r]
                nodes.append(sum(a*v['nodes'] for a,v in zip(weights,row)))
                pairs.append(sum(a*v['edges'] for a,v in zip(weights,row)))
            else:
                # Conditional targets are unidentified at ZERO joint tree mass.
                # A valid H-only conditional is chosen, with exactly zero weight.
                nodes.append(post['prior']['parts'][r]['nodes']);pairs.append(post['prior']['parts'][r]['edges'])
    return detached(dict(tree=mass,conditional_nodes=torch.stack(nodes),pairs=pairs,node=sum(a*n for a,n in zip(mass,nodes))))


@controlled_fit
def prepare_teacher_bundle(fields,panel,*,spec=CountFieldSpec(),control=None,initializer_bundle=None):
    """Authoritative shared teacher; ONE complete fit, immutable content identity.

    Full report and work accounting live once here. Consumers report its charged
    shared cost plus their own incremental work; an external teacher is not free.
    This is a private fitting artifact, NOT deployment or trainer-resume state.
    """
    if initializer_bundle is not None:raise ValueError('old teacher initialization is NOT implemented; exact old-producer/data/law/Gamma provenance required; never resume or relabel bundle')
    fields=_validate_fitting_fields(fields,panel,spec);identity=fitting_identity(fields,panel,spec);source=producer_sha()
    support,_=source_weights(fields);trees=[_checked(control,'geometry.field',geometry_trees,f.h,spec) for f in fields]
    prior=_checked(control,'prior',prepare_gamma_prior,fields,support,spec,control=control);prior['panel']=tuple(panel)
    theta,cT=_checked(control,'initial_parameters',initial_parameters,fields,spec,prior,support)
    if control is not None:control.identity.update(count_source_sha=source,fitting_identity=identity,spec_identity=digest(asdict(spec)))
    theta,cT,report=fit_teacher(fields,theta,cT,spec,trees,support,prior,control=control)
    full=[detached(_checked(control,'teacher.targets.prior',prior_field,f.h,theta,spec,t)) for f,t in zip(fields,trees)]
    qY=[teacher_targets(post=_checked(control,'teacher.targets.E',count_posterior,f,theta,cT,spec,t)) for f,t in zip(fields,trees)]
    p0=[teacher_targets(prior=p) for p in full]
    trials=[v for e in report['events'] for v in e['trials']]
    work=dict(teacher_fit_calls=1,GEM_events=len(report['events']),
        emission_proposals=len(report['events']),emission_objective_trials=sum(v['block']=='emission' for v in trials),
        H_objective_trials=sum(v['block']=='H' for v in trials),
        accepted_emission_updates=sum(v['block']=='emission' and v['accepted'] for v in trials),
        accepted_H_updates=sum(v['block']=='H' and v['accepted'] for v in trials),
        original_marginal_objective_evaluations=1+len(trials),
        final_qY_field_posteriors=len(fields),final_H_prior_fields=len(fields),
        producer_anchor_gene_block=spec.gene_block,full_report_stored_once='teacher_report',
        interpretation='actual successful finite teacher work counts; no wall/memory or convergence claim')
    if control is not None:
        work.update(original_marginal_objective_evaluations=1+len(trials)+len(report['events']),
            diagnostic_fresh_E_field_posteriors=len(report['events'])*len(fields),
            EM_E_field_posteriors=len(report['events'])*len(fields),
            final_H_diagnostic_surrogate_evaluations=len(report['events']),
            control_checks_so_far=control.checks,cooperative_checks=True)
    if spec.teacher_h_solver in ('compact_pqn','gram_metric_moments'):
        work.update(report['solver_work'])
        work['original_marginal_objective_evaluations']=report['solver_work'].get('original_objective_calls',0)
        work['EM_E_field_posteriors']=report['solver_work'].get('posterior_field_inferences',0)
        work['diagnostic_fresh_E_field_posteriors']=0
        work['q_reuse']='each original evaluation returns exact q; accepted q reused for diagnostics and next outer; final bundle targets are charged separately'
    if producer_sha()!=source or fitting_identity(fields,panel,spec)!=identity:raise ValueError('producer or fitting fields mutated during teacher preparation')
    bundle=dict(schema=TEACHER_BUNDLE_SCHEMA,fitting_identity=identity,producer_sha=source,
        torch_version=str(torch.__version__),panel=tuple(panel),teacher_spec=teacher_relevant_spec(spec),
        theta=detached(theta),cT=cT.detach().clone(),qY=qY,pT0=p0,full_H_prior=full,trees=trees,
        teacher_report=detached(report),teacher_work=work,teacher_cost_charged=True,prior=detached(prior))
    bundle['bundle_identity']=digest(bundle)
    return bundle


def validate_teacher_bundle(bundle,fields,panel,spec):
    """Fail before any native/teacher update; return an OWNED detached snapshot.

    Content hashes detect mutation/provenance mismatch, not malicious re-signing
    by a caller. Freeze the canonical bundle_identity in a real study contract.
    """
    fields=_validate_fitting_fields(fields,panel,spec)
    keys={'schema','fitting_identity','producer_sha','torch_version','panel','teacher_spec','theta','cT',
        'qY','pT0','full_H_prior','trees','teacher_report','teacher_work','teacher_cost_charged','prior','bundle_identity'}
    if not isinstance(bundle,dict) or set(bundle)!=keys or bundle.get('schema')!=TEACHER_BUNDLE_SCHEMA:raise ValueError('shared teacher schema/keys')
    if bundle['producer_sha']!=producer_sha() or bundle['torch_version']!=str(torch.__version__) or tuple(bundle['panel'])!=tuple(panel) or bundle['teacher_spec']!=teacher_relevant_spec(spec) or bundle['fitting_identity']!=fitting_identity(fields,panel,spec):
        raise ValueError('shared teacher producer/data/source/panel/H/spec identity mismatch')
    if bundle['bundle_identity']!=digest({k:v for k,v in bundle.items() if k!='bundle_identity'}):raise ValueError('shared teacher state/targets/report mutation')
    K=spec.states;D=fields[0].h.x.shape[1];G=len(panel)
    cT=bundle['cT'];finite64('bundle cT',cT)
    if cT.shape!=(K,G) or bool((cT<spec.emission_lower).any()|(cT>spec.emission_upper).any()):raise ValueError('bounded shared emission table')
    theta=bundle['theta']
    for v in theta.values():finite64('bundle theta',v)
    edge=(3,) if spec.interaction_family=='potts' else (3,K,K)
    if set(theta)!= {'unary','edge','mix'} or theta['unary'].shape!=(D+1,K) or theta['edge'].shape!=edge or theta['mix'].shape!=(len(spec.metrics),):raise ValueError('shared theta shape/family')
    if any(bool((theta[k].abs()>spec.theta_bound).any()) for k in ('unary','mix')) or not torch.allclose(theta['edge'],project_interactions(theta['edge'],spec),atol=1e-11,rtol=0):raise ValueError('shared theta constraints')
    if any(len(bundle[k])!=len(fields) for k in ('trees','qY','pT0','full_H_prior')) or bundle['teacher_cost_charged'] is not True:raise ValueError('shared field targets/work scope')
    return detached(bundle)


# Compatible delegated wrapper name for contextual consumers, without imports.
validate_bundle=validate_teacher_bundle


@controlled_fit
def fit_core(fields,panel,*,spec=CountFieldSpec(),teacher_enabled=True,teacher_bundle=None,control=None):
    if not teacher_enabled and teacher_bundle is not None:raise ValueError('clean native removal forbids teacher bundle ancestry')
    fields=_validate_fitting_fields(fields,panel,spec);G=fields[0].y.shape[1];D=fields[0].h.x.shape[1]
    support_weights,entry_weights=source_weights(fields);prepared_here=False;owned_bundle=None
    if teacher_enabled:
        prepared_here=teacher_bundle is None
        supplied=prepare_teacher_bundle(fields,panel,spec=spec,control=control) if prepared_here else teacher_bundle
        owned_bundle=validate_teacher_bundle(supplied,fields,panel,spec)
        theta=detached(owned_bundle['theta']);cT=owned_bundle['cT'].clone();prior=owned_bundle['prior'];trees=owned_bundle['trees']
        reference=owned_bundle['full_H_prior'];original_report=owned_bundle['teacher_report']
        teacher_report={k:original_report[k] for k in ('initial','final','weighting','fixed_scale_prior')}
        teacher_report.update(status='SHARED_TEACHER_FROZEN',full_report_reference='teacher_bundle.teacher_report',bundle_identity=owned_bundle['bundle_identity'])
    else:
        trees=[_checked(control,'geometry.field',geometry_trees,f.h,spec) for f in fields];prior=_checked(control,'prior',prepare_gamma_prior,fields,support_weights,spec,control=control);prior['panel']=tuple(panel)
        theta,cT=_checked(control,'initial_parameters',initial_parameters,fields,spec,prior,support_weights)
        teacher_report=dict(status='DIRECT_NATIVE_REMOVAL_NO_TEACHER',events=[])
        reference=[detached(prior_field(f.h,theta,spec,t)) for f,t in zip(fields,trees)]
    if control is not None:
        control.identity.update(count_source_sha=producer_sha(),fitting_identity=fitting_identity(fields,panel,spec),spec_identity=digest(asdict(spec)))
    frozen=detached(theta)
    cN,certificate=refit_native(fields,theta,spec,trees,entry_weights,control=control)
    value=float(native_objective(fields,theta,cN,spec,trees,entry_weights,control=control));events=[];initial=value
    if control is not None and not math.isfinite(value):control.stop('NONFINITE','native.initial_objective')
    def accept_native(outer):
        if control is not None:control.accept(dict(kind='native',theta=theta,cN=cN,spec=asdict(spec),panel=tuple(panel),objective=value,certificate=certificate,outer=outer),phase='native.accepted',work=dict(outer=outer))
    accept_native(-1)
    for outer in range(spec.native_steps):
        _check(control,'native.outer.before')
        active={k:v.detach().requires_grad_() for k,v in theta.items()}
        loss=native_objective(fields,active,cN.detach(),spec,trees,entry_weights,control=control)
        gradients=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
        gradients=tuple(torch.zeros_like(v) if g is None else g for v,g in zip(active.values(),gradients))
        if any(not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('native H gradient')
        trials=[];committed=False
        for trial in range(spec.backtracks):
            _check(control,'native.trial.before')
            candidate=project_theta({k:(theta[k]-spec.native_h_step*(.5**trial)*g).detach() for k,g in zip(theta,gradients)},spec)
            kl=sum(a*_checked(control,'native.KL.field',augmented_prior_kl,r,f.h,candidate,spec,t) for f,r,t,a in zip(fields,reference,trees,support_weights))
            held=float(native_objective(fields,candidate,cN,spec,trees,entry_weights,control=control))
            acceptable=math.isfinite(held) and held<=value and (not teacher_enabled or float(kl)<=spec.native_kl_delta)
            proposed_certificate=None
            if acceptable:
                proposed,proposed_certificate=refit_native(fields,candidate,spec,trees,entry_weights,warm=cN,control=control)
                after=float(native_objective(fields,candidate,proposed,spec,trees,entry_weights,control=control))
                acceptable=math.isfinite(after) and after<=value
            else:after=held
            trials.append(dict(trial=trial,accepted=acceptable,native_objective=after,augmented_teacher_KL_per_support=float(kl),coefficient_certificate=proposed_certificate))
            _check(control,'native.trial.before_accept')
            if control is not None:control.emit(dict(phase='native.trial',trial=trial,accepted=acceptable))
            if acceptable:theta=candidate;cN=proposed;certificate=proposed_certificate;value=after;committed=True;break
        events.append(dict(outer=outer,accepted=committed,after=value,trials=trials))
        if committed:accept_native(outer)
        if not committed:break
    schema='d405.poisson_countfield_native_fullpair.v040' if spec.interaction_family=='full_symmetric_centered' else 'd405.poisson_countfield_native_potts.v040'
    state=dict(schema=schema,panel=tuple(panel),theta=detached(theta),cN=cN.detach(),spec=asdict(spec),adapter=None,
        provenance=dict(variant='frozen-original full2314 descriptor linear-unary/'+spec.interaction_family+' tree mixture',teacher_enabled=teacher_enabled,fixed_scale_prior=True,
            teacher_bundle_identity=owned_bundle['bundle_identity'] if owned_bundle else None,
            teacher_fitting_identity=owned_bundle['fitting_identity'] if owned_bundle else None,
            edge_distance_unit='H-only median nearest-positive native support distance; no physical capture interpretation',
            scale_unit='ONE shared D per COMPLETE H field/slide; patient source is a separate weighting/grouping unit'))
    report=dict(teacher=teacher_report,native=dict(initial=initial,final=value,events=events,certificate=certificate),
        teacher_work=dict(bundle_identity=owned_bundle['bundle_identity'] if owned_bundle else None,
            prepared_here=prepared_here,actual_teacher_fit_calls_here=int(prepared_here),
            charged_full_cost_per_arm=bool(owned_bundle),shared_cost_once=copy.deepcopy(owned_bundle['teacher_work']) if owned_bundle else None,
            amortization='deduplicate by bundle_identity across frozen qualified consumers; each arm also reports full teacher cost equivalent, never free warm',
            amortized_shared_cost=(dict(work_identity=digest(owned_bundle['teacher_work']),numerator=1,
                denominator='number_of_qualified_consumers_in_frozen_contrast',evaluated=False) if owned_bundle else None),
            native_head_refits_returned=1+sum(t['coefficient_certificate'] is not None for e in events for t in e['trials']),native_head_refits_committed=1+sum(e['accepted'] for e in events)),
        independent_sources=len(entry_weights),native_nodes=sum(len(f.h.ids) for f in fields),all_genes=G,
        observed_entries=sum(int(f.mask.sum()) for f in fields),observed_zeros=sum(int((f.y[f.mask]==0).sum()) for f in fields),
        unobserved_rows=sum(int((~f.mask.any(1)).sum()) for f in fields),teacher_native_emissions_separate=True,
        assay_scale_units=[dict(assay_id=f.assay_id,patient_source=f.source,native_supports=len(f.h.ids)) for f in fields],
        scale_scope='one complete-assay D draw; no fragment-independent scales; multiple assays may share a source weight',
        interaction=dict(family=spec.interaction_family,bound=spec.interaction_bound,
            base_penalty='theta_ridge * sum_l Frobenius(B_l)^2 / [3*(K-1)]; exactly matched Potts embedding',
            independent_edge_parameters=3*spec.states*(spec.states-1)//2 if spec.interaction_family=='full_symmetric_centered' else (3 if spec.states>1 else 0),
            orthogonal_residual_ridge=spec.interaction_residual_ridge),
        gamma_prior=dict(policy=prior['policy'],epsilon=prior['epsilon'],computed_once=True,interpretation=prior['anchor_interpretation'],
            zero_genes=int(prior['zero_gene'].sum()),zero_gene_numerical_floor_mass_per_support=int(prior['zero_gene'].sum())*spec.emission_lower,
            teacher_zero_gene_mass_min_state=float(cT[:,prior['zero_gene']].sum(1).min()),teacher_zero_gene_mass_max_state=float(cT[:,prior['zero_gene']].sum(1).max())),
        scientific_status='Both goals ACTIVE_UNPROVEN; same-teacher contextual GNN/reference remains a scientific-freeze dependency')
    if control is not None:report['native']['status']='LINESEARCH_STALLED' if events and not events[-1]['accepted'] else 'FINITE_LOCAL_DIAGNOSTICS_ONLY'
    return dict(model=CountFieldNative(state),state=state,report=report,
        teacher_bundle=owned_bundle if prepared_here else None,
        private_teacher_checkpoint=(dict(theta=frozen,cT=cT.detach(),spec=owned_bundle['teacher_spec'],fixed_gamma_prior=detached(prior),
            bundle_identity=owned_bundle['bundle_identity']) if owned_bundle else None))


class CountFieldNative:
    def __init__(self,state):
        schemas={'d405.poisson_countfield_native.v040':'potts','d405.poisson_countfield_native_potts.v040':'potts','d405.poisson_countfield_native_fullpair.v040':'full_symmetric_centered'}
        if state.get('schema') not in schemas:raise ValueError('native predictor schema')
        declared=copy.deepcopy(state['spec']);family=schemas[state['schema']]
        if state['schema']=='d405.poisson_countfield_native.v040':
            declared.setdefault('interaction_family','potts');declared.setdefault('interaction_bound',declared['theta_bound'])
            declared.setdefault('gamma_policy','legacy_fixed')
        if declared.get('interaction_family')!=family:raise ValueError('schema/family mismatch; no implicit coefficient-to-matrix conversion')
        self._state=copy.deepcopy(state);self.spec=CountFieldSpec(**declared);self.spec.validate()
        self._state['spec']=asdict(self.spec)
        if not state['panel'] or len(set(state['panel']))!=len(state['panel']) or any(not isinstance(g,str) or not g for g in state['panel']):raise ValueError('nonempty unique ordered panel')
        finite64('native cN',state['cN'])
        if state['cN'].shape!=(self.spec.states,len(state['panel'])) or bool((state['cN']<0).any()|(state['cN']>self.spec.native_upper).any()):raise ValueError('bounded native table')
        for v in state['theta'].values():finite64('student theta',v)
        theta=state['theta']
        expected=(3,) if family=='potts' else (3,self.spec.states,self.spec.states)
        if set(theta)!= {'unary','edge','mix'} or theta['unary'].ndim!=2 or theta['unary'].shape[0]<2 or theta['unary'].shape[1]!=self.spec.states or theta['edge'].shape!=expected or theta['mix'].shape!=(len(self.spec.metrics),):raise ValueError('student potential shapes')
        if any(bool((theta[k].abs()>self.spec.theta_bound).any()) for k in ('unary','mix')):raise ValueError('student unary/mix bounds')
        tolerance=256*torch.finfo(torch.float64).eps*self.spec.states*(1+self.spec.interaction_bound)
        if not torch.allclose(theta['edge'],project_interactions(theta['edge'],self.spec),atol=tolerance,rtol=0):raise ValueError('interaction symmetry/centering/norm constraint')
        self._front=None

    def state(self):return copy.deepcopy(self._state)

    def predict(self,h,target_ids=None):
        if self._state['adapter'] is not None:
            from work.research_hub_20261016 import d405_full_h_v039 as H
            from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features
            if type(h) is not H.FullHField:raise ValueError('H-only actual FullHField required')
            if self._front is None:self._front=_restore_adapter(self._state['adapter'])
            with torch.no_grad():x=_features(self._front,h,'whole_field_relative_xy')
            h=CoreH(h.support_ids,h.positions,x)
        if type(h) is not CoreH:raise ValueError('H-only query excludes count/posterior input')
        h.validate()
        if h.x.shape[1]+1!=self._state['theta']['unary'].shape[0]:raise ValueError('query descriptor schema differs')
        with torch.no_grad():prediction=prior_field(h,self._state['theta'],self.spec)['gamma']@self._state['cN']
        finite64('native prediction',prediction)
        ids=h.ids if target_ids is None else tuple(target_ids);lookup={s:i for i,s in enumerate(h.ids)}
        if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(lookup):raise ValueError('native ID subset')
        return prediction[torch.tensor([lookup[s] for s in ids])]


def _adapter_state(front):
    return dict(config=asdict(front.full_config),original={k:v.detach().clone() for k,v in front.original_state.items()},origin=front.origin.to_dict(),
        mean=front.derived_mean.detach().clone(),scale=front.derived_scale.detach().clone(),recipe=copy.deepcopy(front.raw_recipe),recipe_hash=front.raw_recipe_hash,
        scaler_fields=front.scaler_fitting_fields,scaler_signatures=front.scaler_fitting_raw_signatures)


def _restore_adapter(state):
    from work.research_hub_20261016 import d405_full_h_v039 as H
    with torch.random.fork_rng(devices=[]):front=H.FullHEncoder(H.FullHConfig(**state['config']),state['original'],state['origin'])
    front.derived_mean.copy_(state['mean']);front.derived_scale.copy_(state['scale']);front.raw_recipe=copy.deepcopy(state['recipe']);front.raw_recipe_hash=state['recipe_hash']
    front.scaler_fitting_fields=tuple(state['scaler_fields']);front.scaler_fitting_raw_signatures=tuple(state['scaler_signatures'])
    if H.plain_hash(front.raw_recipe)!=front.raw_recipe_hash:raise ValueError('saved recipe identity')
    return front


@controlled_fit
def fit_full_countfield(fields,contract,original_shared_front,*,spec=CountFieldSpec(),teacher_enabled=True,teacher_bundle=None,control=None):
    """Complete actual full197 adapter; only explicit invocation consumes H.

    FROZEN original tail BY DESIGN; this is not a trained-tail production claim.
    Precomputes full2314 once per fitting field; no original arrays in state.
    """
    if not teacher_enabled and teacher_bundle is not None:raise ValueError('clean native removal forbids teacher bundle ancestry')
    from dataclasses import replace
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features,_check_original
    fields=tuple(fields);contract.validate(fields);front=copy.deepcopy(original_shared_front)
    front.full_config=replace(front.full_config,tail_trainable=False,checkpoint_tail=False);front.tail.requires_grad_(False);_check_original(front)
    if front.scaler_fitting_fields!=tuple(f.h.field_id for f in fields) or front.scaler_fitting_raw_signatures!=tuple(f.h.signature() for f in fields):raise ValueError('original normalization/fitting boundary')
    converted=[]
    with torch.no_grad():
        for f in fields:
            _check(control,'adapter.field.before')
            converted.append(CoreCounts(CoreH(f.h.support_ids,f.h.positions,_features(front,f.h,'whole_field_relative_xy')),f.source_id,f.counts,f.observed,assay_id=f.h.field_id))
            _check(control,'adapter.field.after')
    out=fit_core(converted,contract.panel,spec=spec,teacher_enabled=teacher_enabled,teacher_bundle=teacher_bundle,control=control)
    out['state']['adapter']=_adapter_state(front);out['model']=CountFieldNative(out['state']);out['report']['full197_adapter_executed']=True
    return out
