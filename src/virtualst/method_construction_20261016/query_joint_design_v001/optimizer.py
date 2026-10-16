"""Finite H-only joint endpoint law and reconstruction-weight optimization.

Implements Sections4/6 of query_next_construction_v001.md. All bounds concern
the declared PSD moment family. No target count or scientific fitting occurs.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import zipfile
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from collections.abc import Mapping
import numpy as np

from .population import JointPopulation


def _ro(x):
    if np.iscomplexobj(x):raise ValueError('Real joint-law arrays required')
    a=np.ascontiguousarray(x,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _plain(x):
    if isinstance(x,Mapping):return {k:_plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_plain(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x


def _freeze(x):
    if isinstance(x,Mapping):return MappingProxyType({k:_freeze(v) for k,v in x.items()})
    if isinstance(x,(list,tuple)):return tuple(_freeze(v) for v in x)
    return x


def _hash(x):
    return sha256(json.dumps(_plain(x),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _array_id(a):
    return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256':sha256(a.tobytes()).hexdigest()}


@dataclass(frozen=True)
class JointOptions:
    eta:float=.05
    delta:float=.01
    kappa:float=2.
    tau:float=1e-5
    gap_tolerance:float=1e-3
    max_iterations:int=2000
    max_seconds:float=2.
    max_backtracks:int=40

    def __post_init__(self):
        # Limits may be shortened for constructed finite-cap checks; no silent
        # scientific configuration or expanded budget is implied by this API.
        if (self.eta,self.delta,self.kappa,self.tau,self.gap_tolerance,self.max_backtracks)!=(.05,.01,2.,1e-5,1e-3,40):
            raise ValueError('Fixed joint mathematical construction constants required')
        if type(self.max_iterations) is not int or not 0<=self.max_iterations<=2000:
            raise ValueError('Finite accepted-iteration cap <=2000 required')
        if isinstance(self.max_seconds,bool) or not np.isfinite(self.max_seconds) or not 0<self.max_seconds<=2.:
            raise ValueError('Positive per-ROI cap <=2seconds required')


@dataclass(frozen=True)
class JointSolution:
    population_fingerprint:str
    query_id:str
    source_group:str
    q:np.ndarray
    p:np.ndarray
    a:np.ndarray
    reference_q:np.ndarray
    certificate:Mapping
    moment_identities:tuple
    fingerprint:str=''

    def __post_init__(self):
        for name in ('population_fingerprint','query_id','source_group'):
            if not isinstance(getattr(self,name),str) or not getattr(self,name):raise ValueError('Explicit joint identity required')
        for name in ('q','p','a','reference_q'):
            arr=_ro(getattr(self,name))
            if arr.ndim!=1 or not np.isfinite(arr).all():raise ValueError('Finite flat joint-law arrays required')
            object.__setattr__(self,name,arr)
        object.__setattr__(self,'certificate',_freeze(_plain(self.certificate)))
        object.__setattr__(self,'moment_identities',tuple(tuple(x) for x in self.moment_identities))
        payload={name:getattr(self,name) for name in ('population_fingerprint','query_id','source_group','certificate','moment_identities')}
        payload['arrays']={name:_array_id(getattr(self,name)) for name in ('q','p','a','reference_q')}
        computed=_hash(payload)
        if self.fingerprint and self.fingerprint!=computed:raise ValueError('Joint law fingerprint differs')
        object.__setattr__(self,'fingerprint',computed)


def compile_reference(population):
    from ..query_sampling_v001.packet import compile_packet_design,compile_padded_srs_design
    packet=population.reference_from_design(compile_packet_design(population.base_geometry))
    padded=population.reference_from_design(compile_padded_srs_design(population.base_geometry))
    return population.lift_reference((packet+padded)/2,.05)


class RiskEngine:
    """O(K*sum|J_S|^2) finite perspective risks/gradients, no dense state covariance."""
    def __init__(self,population,matrices,denominators):
        self.population=population
        if np.iscomplexobj(matrices):raise ValueError('Real moment scenarios required')
        matrices=np.asarray(matrices,dtype=np.float64)
        self.denominators=np.asarray(denominators,dtype=np.float64)
        if matrices.ndim!=3 or matrices.shape[1:]!=(population.n_edges,population.n_edges):raise ValueError('K original-edge square moments required')
        if self.denominators.shape!=(len(matrices),) or not np.isfinite(self.denominators).all() or np.any(self.denominators<=0):raise ValueError('Positive scenario risk denominators required')
        if not np.isfinite(matrices).all():raise ValueError('Finite moment scenarios required')
        self.local=np.arange(population.n_variables)-population.offsets[population.state_indices]
        width=max(map(len,population.edge_lists))
        edge=np.zeros((population.n_states,width),dtype=np.int64)
        for i,indices in enumerate(population.edge_lists):edge[i,:len(indices)]=indices
        self.width=width
        self.blocks=matrices[:,edge[:,:,None],edge[:,None,:]]
        self.constant=np.einsum('i,kij,j->k',population.edge_mass,matrices,population.edge_mass)

    def evaluate(self,q,*,gradient=True):
        pop=self.population
        p=pop.state_probabilities(q)
        if np.any(p<=0):raise ValueError('Positive full-support law required')
        a=np.zeros((pop.n_states,self.width),dtype=np.float64)
        a[pop.state_indices,self.local]=np.asarray(q)/p[pop.state_indices]
        v=np.einsum('ksij,sj->ksi',self.blocks,a,optimize=True)
        quadratic=np.einsum('si,ksi->ks',a,v,optimize=True)
        risks=(quadratic@p-self.constant)/self.denominators
        if not np.isfinite(risks).all():raise FloatingPointError('Nonfinite declared moment risk')
        if not gradient:return risks
        grads=(2*v-quadratic[:,:,None])/self.denominators[:,None,None]
        return risks,grads[:,pop.state_indices,self.local]


def _center(a):
    # Double centering keeps an exact constant matrix exactly zero.
    return a-a.mean(axis=0,keepdims=True)-a.mean(axis=1,keepdims=True)+a.mean()


def prepare_scenarios(population,moment_matrices,q_ref,options):
    if not isinstance(moment_matrices,Mapping):raise TypeError('Named training-source moment mapping required')
    n=population.n_edges;P=np.eye(n)-np.ones((n,n))/n
    matrices=[];names=[];zero=[]
    for name,matrix in sorted(moment_matrices.items()):
        if not isinstance(name,str) or not name:raise ValueError('Explicit source moment name required')
        if np.iscomplexobj(matrix):raise ValueError('Real moment matrix required')
        a=np.asarray(matrix,dtype=np.float64)
        if a.shape!=(n,n) or not np.isfinite(a).all():raise ValueError('Finite original-edge moment shape required')
        scale=float(np.max(np.abs(a)))
        if scale==0:zero.append(name);continue
        a=a/scale
        if not np.allclose(a,a.T,rtol=0,atol=1e-12):raise ValueError('Symmetric moment required')
        a=_center((a+a.T)/2);contrast_scale=float(np.max(np.abs(a)))
        if contrast_scale==0:zero.append(name);continue
        a=(a/contrast_scale);a=(a+a.T)/2
        eigen=np.linalg.eigvalsh(a)
        if eigen.min()<-1e-10:raise ValueError('PSD contrast moment required; no indefinite repair')
        trace=float(np.trace(a))
        if trace<=0:raise ValueError('Nonzero PSD moment must have positive contrast trace')
        matrices.append((n-1)*a/trace+options.delta*P);names.append(name)
    if not matrices:return (),(),tuple(zero)
    matrices.append(P);names.append('isotropic_guard')
    raw_engine=RiskEngine(population,np.asarray(matrices),np.ones(len(matrices)))
    reference_risks=raw_engine.evaluate(q_ref,gradient=False)
    if np.any(reference_risks<=0):raise FloatingPointError('Positive noncensus reference risks required')
    denominators=reference_risks.copy();denominators[-1]*=options.kappa
    return (np.asarray(matrices),denominators),tuple(names),tuple(zero)


def _smooth(risks,gradient,tau):
    maximum=float(np.max(risks));ex=np.exp((risks-maximum)/tau);weights=ex/ex.sum()
    value=maximum+tau*np.log(ex.sum())
    return float(value),weights@gradient


def validate_joint_solution(population,solution):
    if not isinstance(population,JointPopulation) or not isinstance(solution,JointSolution):raise TypeError('Typed joint population/law required')
    if (solution.population_fingerprint,solution.query_id,solution.source_group)!=(population.fingerprint,population.query_id,population.source_group):raise ValueError('Joint law changed query/source/geometry')
    population.validate_mass(solution.q);population.validate_mass(solution.reference_q)
    if solution.p.shape!=(population.n_states,) or solution.a.shape!=(population.n_variables,):raise ValueError('Joint law array shape changed')
    if np.any(solution.q < .05*population.reference_q-1e-12):raise ValueError('Joint exploration floor violated')
    p=population.state_probabilities(solution.q)
    if np.any(p<=0) or not np.allclose(p,solution.p,atol=1e-12,rtol=0):raise ValueError('Joint probabilities differ from q')
    if not np.allclose(solution.q/solution.p[population.state_indices],solution.a,atol=1e-12,rtol=0):raise ValueError('Joint weights differ from q/p')
    weights=np.bincount(population.state_indices,weights=solution.a,minlength=population.n_states)
    if abs(float(solution.p.sum())-1)>1e-10 or np.max(np.abs(weights-1))>1e-10:raise ValueError('Joint state normalization violated')
    upper=solution.certificate.get('upper_bound')
    if upper is None:
        if solution.certificate.get('status')!='REFERENCE_ON_CONSTRUCTION_FAILURE':raise ValueError('Missing joint risk certificate')
    elif not np.isfinite(upper) or upper>1+1e-8:raise ValueError('Returned law exceeds declared reference risk')


def _optimize_joint_design(population,moment_matrices,*,moment_identities=None,options=None):
    if not isinstance(population,JointPopulation):raise TypeError('Compiled joint population required')
    options=JointOptions() if options is None else options
    if not isinstance(options,JointOptions):raise TypeError('Explicit finite joint options required')
    started=perf_counter();q_ref=compile_reference(population);identities=tuple(sorted((moment_identities or {}).items()))
    if population.n_states==1:
        scenario=();names=();zero=();best=q_ref;upper=lower=0.;status='CENSUS_KNOWN_QUERY';accepted=trials=0;best_ratios=[];gap=0.
    else:
        scenario,names,zero=prepare_scenarios(population,moment_matrices,q_ref,options)
        best=q_ref;accepted=trials=0;gap=None;lower=0.;upper=1.;best_ratios=[]
        if not names:
            status='ZERO_MOMENT_REFERENCE';upper=.5;lower=0.
            names=('isotropic_guard',);best_ratios=[.5]
        else:
            engine=RiskEngine(population,*scenario);q=q_ref.copy()
            ratios,gradients=engine.evaluate(q);best_ratios=ratios.copy();upper=float(ratios.max())
            status='ITERATION_CAP_UNRESOLVED'
            while True:
                value,gradient=_smooth(ratios,gradients,options.tau)
                vertex=population.linear_minimizer(gradient,options.eta)
                gap=float(gradient@(q-vertex))
                if gap < -1e-10*(1+np.linalg.norm(gradient,np.inf)):raise ArithmeticError('Negative FW oracle gap')
                gap=max(0.,gap)
                lower=max(lower,value-gap-options.tau*np.log(len(names)))
                if lower>upper+1e-9:raise ArithmeticError('Inconsistent finite convex certificate')
                if upper-lower<=options.gap_tolerance:status='CERTIFIED_GAP';break
                if accepted>=options.max_iterations:break
                if perf_counter()-started>=options.max_seconds:status='TIME_CAP_UNRESOLVED';break
                direction=vertex-q;step=1.;candidate=None
                for _ in range(options.max_backtracks):
                    if perf_counter()-started>=options.max_seconds:status='TIME_CAP_UNRESOLVED';break
                    proposal=q+step*direction;proposed_risks=engine.evaluate(proposal,gradient=False);trials+=1
                    maximum=float(proposed_risks.max());smooth=maximum+options.tau*np.log(np.exp((proposed_risks-maximum)/options.tau).sum())
                    if smooth<=value-.5*step*gap:
                        candidate=proposal;break
                    step*=.5
                if candidate is None:
                    if status!='TIME_CAP_UNRESOLVED':status='LINE_SEARCH_UNRESOLVED'
                    break
                q=candidate;accepted+=1;ratios,gradients=engine.evaluate(q)
                if float(ratios.max())<upper:best=q.copy();upper=float(ratios.max());best_ratios=ratios.copy()
    p=population.state_probabilities(best)
    certificate={'status':status,'eta':options.eta,'delta':options.delta,'kappa':options.kappa,'tau':options.tau,
        'lower_bound':float(lower),'upper_bound':float(upper),'optimality_gap':float(upper-lower),
        'last_FW_gap':gap,'scenario_names':names,'zero_moment_names':zero,
        'attained_ratios':[] if best_ratios is None else list(best_ratios),
        'accepted_iterations':accepted,'line_search_evaluations':trials,'seconds':perf_counter()-started,
        'max_iterations':options.max_iterations,'max_seconds':options.max_seconds,
        'scope':'declared regularized moment family only; no real-risk/order guarantee',
        'time_boundary':'API includes reference compilation, scenarios and optimization; checked between finite passes'}
    result=JointSolution(population.fingerprint,population.query_id,population.source_group,
        best,p,best/p[population.state_indices],q_ref,certificate,identities)
    validate_joint_solution(population,result)
    return result


def optimize_joint_design(population,moment_matrices,*,moment_identities=None,options=None):
    """Return a feasible finite law, with an explicit pre-assay failure receipt.

    Invalid declared moments never become repaired PSD matrices. The unchanged
    reference remains a lawful sampling law when modeled risk cannot be certified.
    """
    if not isinstance(population,JointPopulation):raise TypeError('Compiled joint population required')
    options=JointOptions() if options is None else options
    if not isinstance(options,JointOptions):raise TypeError('Explicit finite joint options required')
    started=perf_counter()
    try:
        return _optimize_joint_design(population,moment_matrices,moment_identities=moment_identities,options=options)
    except (ValueError,ArithmeticError) as error:
        q=compile_reference(population);p=population.state_probabilities(q)
        receipt={'status':'REFERENCE_ON_CONSTRUCTION_FAILURE','eta':options.eta,
            'upper_bound':None,'lower_bound':None,'optimality_gap':None,
            'error_type':type(error).__name__,'reason':str(error),
            'accepted_iterations':None,'line_search_evaluations':None,
            'seconds':perf_counter()-started,'risk_comparison':'UNASSESSABLE_MODEL_OR_NUMERICAL_FAILURE',
            'scope':'exact declared reference returned before RNA; no repaired matrix or measured real-risk guarantee'}
        solution=JointSolution(population.fingerprint,population.query_id,population.source_group,
            q,p,q/p[population.state_indices],q,receipt,tuple(sorted((moment_identities or {}).items())))
        validate_joint_solution(population,solution)
        return solution


def save_joint_solution(population,solution,stem):
    validate_joint_solution(population,solution);stem=Path(stem);meta=stem.with_suffix('.json');arrays=stem.with_suffix('.npz')
    if meta.exists() or arrays.exists():raise FileExistsError('Joint law snapshot exists')
    meta.parent.mkdir(parents=True,exist_ok=True)
    with arrays.open('xb') as f:np.savez(f,q=solution.q,p=solution.p,a=solution.a,reference_q=solution.reference_q)
    data={'schema':'virtualst.joint_query_solution.v1','population_fingerprint':solution.population_fingerprint,
        'query_id':solution.query_id,'source_group':solution.source_group,'certificate':_plain(solution.certificate),
        'moment_identities':solution.moment_identities,'fingerprint':solution.fingerprint,'npz_sha256':sha256(arrays.read_bytes()).hexdigest()}
    with meta.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    return meta,arrays


def load_joint_solution(population,stem):
    stem=Path(stem);meta=stem.with_suffix('.json');arrays=stem.with_suffix('.npz')
    if meta.stat().st_size>1024*1024 or arrays.stat().st_size>1024*1024:raise ValueError('Joint law exceeds finite snapshot cap')
    data=json.loads(meta.read_text(encoding='utf-8'))
    if data.pop('schema',None)!='virtualst.joint_query_solution.v1' or data.pop('npz_sha256',None)!=sha256(arrays.read_bytes()).hexdigest():raise ValueError('Joint snapshot bytes/schema differ')
    with zipfile.ZipFile(arrays) as archive:
        members=archive.infolist()
        if len(members)!=4 or sum(x.file_size for x in members)>1024*1024:raise ValueError('Expanded joint snapshot exceeds finite cap')
    with np.load(arrays,allow_pickle=False,max_header_size=16384) as saved:
        if set(saved.files)!={'q','p','a','reference_q'}:raise ValueError('Unexpected joint snapshot array')
        result=JointSolution(**data,**{k:saved[k] for k in saved.files})
    validate_joint_solution(population,result)
    return result
