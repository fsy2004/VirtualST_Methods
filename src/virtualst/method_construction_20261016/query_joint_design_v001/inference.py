"""Strict sparse-count inference for a frozen H-derived joint q/p/a law.

No loader, fitter, direct-model fit or actual-run entry point is provided here.
The b=0 estimate is an unprojected convex combination of observable raw t_e.
"""
from __future__ import annotations

from dataclasses import dataclass,field,replace
from hashlib import sha256
import json
from threading import RLock

import numpy as np

from ..query_sampling_v001.inference import EndpointCounts,HOnlyQueryContext,SIX_GENE_IDS
from ..query_sampling_v001.features import _vertex_slots,_edge_slot,SLOT_POLICY
from ..query_sampling_v001.geometry import CompiledDesign
from .population import JointPopulation,_verify_base
from .optimizer import JointSolution,validate_joint_solution


def _hash(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _text(value,name):
    if not isinstance(value,str) or not value or value!=value.strip():
        raise ValueError(name+' must be an exact nonempty identity')
    return value


def _ro(value):
    value=np.ascontiguousarray(value,dtype=np.float64)
    return np.frombuffer(value.tobytes(),dtype=value.dtype).reshape(value.shape)


def _validated_raw_joint_law(population,solution):
    if not isinstance(population,JointPopulation) or not isinstance(solution,JointSolution):
        raise TypeError('Typed joint population and frozen solution required')
    # Reconstruct with the supplied fingerprint: damage to arrays, certificate
    # or reference cannot hide behind a previously computed identity.
    checked=replace(solution)
    validate_joint_solution(population,checked)
    return checked


_PREPARED_TOKEN=object()
_POPULATION_OBJECT_FIELDS=('base_geometry','support_ids','native_grid_xy','edge_ids','endpoint_sets','edge_lists',
    'state_indices','edge_indices','offsets','reference_q','reference_p','edge_mass')
_POPULATION_SCALAR_FIELDS=('base_fingerprint','query_id','source_group','n_states','n_variables','n_edges','endpoint_budget','fingerprint')
_BASE_OBJECT_FIELDS=('support_ids','native_grid_xy','edges','edge_ids','draws','srs_weights','rb_weights',
    'uniform_weights','probabilities','support_costs','endpoint_sets','endpoint_groups','unique_endpoint_sets',
    'group_probabilities','tile_origin','tile_key')
_BASE_SCALAR_FIELDS=('query_id','source_group','geometry_input_id','n_edges','n_designs','m','fingerprint')


@dataclass(frozen=True,slots=True,init=False)
class PreparedJointLaw:
    """Explicit pre-assay checked copy, privately owned and immutable.

    Public operations bind the exact original typed population/base and a fixed
    number of captured field identities/scalars. They do not rehash/copy the
    full law or rescan masses. Arbitrary private in-process memory attacks are
    outside this contract. There is no global object-id cache or lazy bypass.
    """
    __population: object = field(repr=False)
    __base: object = field(repr=False)
    __solution: object = field(repr=False)
    __reference_p: object = field(repr=False)
    __population_type: object = field(repr=False)
    __base_type: object = field(repr=False)
    __population_objects: tuple = field(repr=False)
    __population_scalars: tuple = field(repr=False)
    __base_objects: tuple = field(repr=False)
    __base_scalars: tuple = field(repr=False)

    def __init__(self,token,*,population,solution):
        if token is not _PREPARED_TOKEN:
            raise TypeError('Use explicit prepare_joint_law before acquisition')
        base=population.base_geometry
        values={'population':population,'base':base,'solution':solution,
            'reference_p':_ro(population.state_probabilities(solution.reference_q)),
            'population_type':type(population),'base_type':type(base),
            'population_objects':tuple((name,getattr(population,name)) for name in _POPULATION_OBJECT_FIELDS),
            'population_scalars':tuple((name,getattr(population,name)) for name in _POPULATION_SCALAR_FIELDS),
            'base_objects':tuple((name,getattr(base,name)) for name in _BASE_OBJECT_FIELDS),
            'base_scalars':tuple((name,getattr(base,name)) for name in _BASE_SCALAR_FIELDS)}
        for name,value in values.items():
            object.__setattr__(self,'_PreparedJointLaw__'+name,value)

    def _check_population(self,population):
        if population is not self.__population or type(population) is not self.__population_type:
            raise ValueError('Prepared law is bound to its exact original typed population')
        base=self.__base
        if type(base) is not self.__base_type:
            raise ValueError('Prepared native base type changed')
        for object_,objects,scalars in ((population,self.__population_objects,self.__population_scalars),
                                      (base,self.__base_objects,self.__base_scalars)):
            if any(getattr(object_,name) is not value for name,value in objects) or any(
                    getattr(object_,name)!=value for name,value in scalars):
                raise ValueError('Prepared population/native base field was replaced after binding')

    @property
    def population_fingerprint(self):return self.__solution.population_fingerprint
    @property
    def query_id(self):return self.__solution.query_id
    @property
    def source_group(self):return self.__solution.source_group
    @property
    def q(self):return self.__solution.q
    @property
    def p(self):return self.__solution.p
    @property
    def a(self):return self.__solution.a
    @property
    def reference_q(self):return self.__solution.reference_q
    @property
    def reference_p(self):return self.__reference_p
    @property
    def certificate(self):return self.__solution.certificate
    @property
    def moment_identities(self):return self.__solution.moment_identities
    @property
    def fingerprint(self):return self.__solution.fingerprint


def prepare_joint_law(population,raw_solution):
    """Fully validate/copy exactly once, before RNA; return no mutable raw alias."""
    checked=_validated_raw_joint_law(population,raw_solution)
    # JointSolution already deep-freezes supported JSON certificate metadata.
    # Its source identity pairs must be strings, not mutable user containers.
    for pair in checked.moment_identities:
        if len(pair)!=2:
            raise ValueError('Prepared moment identities require name/hash pairs')
        for value in pair:
            _text(value,'prepared moment identity')
    return PreparedJointLaw(_PREPARED_TOKEN,population=population,solution=checked)


def _law(population,solution):
    if isinstance(solution,PreparedJointLaw):
        solution._check_population(population)
        return solution
    return _validated_raw_joint_law(population,solution)


def _context(population,context):
    if (not isinstance(context,HOnlyQueryContext) or context.geometry_fingerprint!=population.base_fingerprint
            or context.support_ids!=population.support_ids or context.features.shape!=(len(population.support_ids),8)):
        raise ValueError('Direct comparator requires the same fixed BASE-geometry PCA8 H context')
    if replace(context).identity!=context.identity:
        raise ValueError('H context content changed behind its frozen identity')


@dataclass
class _Attempt:
    consumed: bool = False
    lock: object = field(default_factory=RLock)


@dataclass(frozen=True)
class JointRequest:
    population_fingerprint: str
    solution_fingerprint: str
    query_id: str
    source_group: str
    state_index: int
    endpoint_ids: tuple[str,...]
    image_context_identity: str | None = None
    direct_model_identity: str | None = None
    gene_ids: tuple[str,...] = SIX_GENE_IDS
    fingerprint: str = field(init=False)
    _attempt: object = field(default_factory=_Attempt,repr=False,compare=False)

    def __post_init__(self):
        for name in ('population_fingerprint','solution_fingerprint','query_id','source_group'):
            _text(getattr(self,name),name)
        endpoints=tuple(self.endpoint_ids)
        if not 1<=len(endpoints)<=4 or len(set(endpoints))!=len(endpoints):
            raise ValueError('Joint request needs distinct exact-budget native endpoint IDs')
        for value in endpoints:
            _text(value,'endpoint ID')
        if type(self.state_index) is not int or self.state_index<0 or tuple(self.gene_ids)!=SIX_GENE_IDS:
            raise ValueError('Exact state index and fixed ordered six genes required')
        for value in (self.image_context_identity,self.direct_model_identity):
            if value is not None:
                _text(value,'pre-assay optional identity')
        object.__setattr__(self,'endpoint_ids',endpoints);object.__setattr__(self,'gene_ids',tuple(self.gene_ids))
        object.__setattr__(self,'fingerprint',_hash({name:getattr(self,name) for name in
            ('population_fingerprint','solution_fingerprint','query_id','source_group','state_index','endpoint_ids',
             'image_context_identity','direct_model_identity','gene_ids')}))

    @property
    def provider_attempts(self):
        return int(self._attempt.consumed)


def prepare_joint_request(population,solution,*,state_index=None,seed=None,image_context=None,direct_model_identity=None):
    checked=_law(population,solution)
    if image_context is not None:
        _context(population,image_context)
    if population.n_states==1 and state_index is None and seed is None:
        index=0
    else:
        if (state_index is None)==(seed is None):
            raise ValueError('Supply exactly one pre-RNA state index or random seed')
        if seed is not None:
            if isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or seed<0:
                raise ValueError('Explicit nonnegative integer acquisition seed required')
            index=int(np.random.default_rng(int(seed)).choice(population.n_states,p=checked.p))
        else:
            if isinstance(state_index,(bool,np.bool_)) or not isinstance(state_index,(int,np.integer)):
                raise ValueError('Exact integer state index required')
            index=int(state_index)
    if not 0<=index<population.n_states or checked.p[index]<=0:
        raise ValueError('State is not in the positive-probability frozen joint law')
    return JointRequest(population.fingerprint,checked.fingerprint,population.query_id,population.source_group,index,
        population.endpoint_sets[index],image_context.identity if image_context is not None else None,direct_model_identity)


def _request(population,solution,request):
    checked=_law(population,solution)
    if not isinstance(request,JointRequest):
        raise TypeError('Only typed pre-assay joint requests are permitted')
    if replace(request).fingerprint!=request.fingerprint:
        raise ValueError('Joint request content changed behind its pre-assay fingerprint')
    if (request.population_fingerprint,request.solution_fingerprint,request.query_id,request.source_group)!=(
            population.fingerprint,checked.fingerprint,population.query_id,population.source_group):
        raise ValueError('Joint request changed its geometry/source/query/frozen law')
    if (not 0<=request.state_index<population.n_states or request.endpoint_ids!=population.endpoint_sets[request.state_index]
            or len(request.endpoint_ids)!=population.endpoint_budget):
        raise ValueError('Requested native IDs are not this exact joint state/budget')
    return checked


def _observation(request,observation):
    if not isinstance(observation,EndpointCounts):
        raise TypeError('Inference accepts only typed S-row EndpointCounts, never a full truth array')
    if (observation.request_fingerprint!=request.fingerprint or observation.query_id!=request.query_id or
            observation.source_group!=request.source_group or set(observation.endpoint_ids)!=set(request.endpoint_ids)):
        raise ValueError('Missing/outside-S native rows or mismatched source/query/request')
    # Invoke the original observation contract again to reject a damaged
    # dataclass, rather than trusting its earlier construction alone.
    replace(observation)
    return observation


def acquire_joint_endpoints(population,solution,request,provider):
    _request(population,solution,request)
    with request._attempt.lock:
        if request._attempt.consumed:
            raise RuntimeError('Joint endpoint acquisition already attempted; no retry')
        request._attempt.consumed=True
        observation=provider(request)
        return _observation(request,observation)


def _terms(population,observation,indices):
    rows={s:i for i,s in enumerate(observation.endpoint_ids)}
    columns={gene:i for i,gene in enumerate(observation.gene_ids)}
    programs={s:(sum(observation.counts[i,columns[g]] for g in SIX_GENE_IDS[:2]),
                 sum(observation.counts[i,columns[g]] for g in SIX_GENE_IDS[2:])) for s,i in rows.items()}
    result=[]
    for e in indices:
        first,second=population.edge_ids[e]
        if first not in programs or second not in programs:
            raise ValueError('A joint coefficient uses an unobserved endpoint outside S')
        ai,bi=programs[first];aj,bj=programs[second]
        result.append((ai*bj+aj*bi)/2)
    return np.asarray(result,dtype=np.float64)


@dataclass(frozen=True)
class JointPrediction:
    available: bool
    value: float | None
    reason: str
    query_id: str
    source_group: str
    population_fingerprint: str
    solution_fingerprint: str | None
    request_fingerprint: str | None
    endpoint_ids: tuple
    unique_endpoint_count: int
    six_gene_entry_count: int
    census: bool
    solution_status: str | None
    raw_unclipped: bool = True
    physical_assay_cost: None = None


def estimate_joint_query(population,solution,request,observation):
    checked=_request(population,solution,request);_observation(request,observation)
    index=request.state_index;indices=population.edge_lists[index]
    begin,end=population.offsets[index:index+2]
    terms=_terms(population,observation,indices);weights=checked.a[begin:end]
    census=population.n_states==1
    value=float(terms.mean()) if census else float(weights@terms)
    if not np.isfinite(value) or value<0 or value<terms.min()-1e-10*(1+terms.max()) or value>terms.max()+1e-10*(1+terms.max()):
        raise ArithmeticError('b0 joint estimate is not a finite convex combination of observable t')
    return JointPrediction(True,value,'known_active_population_census' if census else 'fixed_b0_joint_estimate',
        population.query_id,population.source_group,population.fingerprint,checked.fingerprint,request.fingerprint,
        request.endpoint_ids,population.endpoint_budget,6*population.endpoint_budget,census,
        str(checked.certificate['status']))


def unavailable_joint_estimate(base_geometry):
    _verify_base(base_geometry)
    if not isinstance(base_geometry,CompiledDesign) or base_geometry.n_edges:
        raise ValueError('Only an original edge-empty query is unavailable here')
    return JointPrediction(False,None,'no_original_edges',base_geometry.query_id,base_geometry.source_group,
        base_geometry.fingerprint,None,None,(),0,0,False,None)


DIRECT_FEATURE_NAMES=('intercept',)+tuple(f'H_slot{s}_pc{i}' for s in range(16) for i in range(8))+tuple(
    f'catalogue_slot{s}' for s in range(16))+tuple(f'assayed_slot{s}' for s in range(16))+tuple(
    f'count_slot{s}_{gene}' for s in range(16) for gene in SIX_GENE_IDS)+tuple(
    f'edge_present_slot{s}' for s in range(24))+tuple(f'edge_observed_slot{s}' for s in range(24))+tuple(
    f'edge_t_slot{s}' for s in range(24))+('candidate_joint_estimate','reference_readout_at_same_S',
    'sum_A2','sum_B4','sum_A2_squared','sum_B4_squared','sum_A2_times_sum_B4')+tuple(
    f'candidate_a_slot{s}' for s in range(24))+('population_edges','unique_assayed_supports','candidate_p_S')


def direct_features(population,solution,request,observation,image_context):
    """363 same-input columns; q_ref readout at candidate S has no new unbiased claim."""
    checked=_request(population,solution,request);_context(population,image_context);_observation(request,observation)
    if request.image_context_identity!=image_context.identity:
        raise ValueError('PCA8 H context was not bound before this acquisition')
    slots=_vertex_slots(population.base_geometry)
    H=np.zeros((16,8));occupancy=np.zeros(16);mask=np.zeros(16);counts=np.zeros((16,6))
    for i,ident in enumerate(population.support_ids):
        slot=slots[ident][0];H[slot]=image_context.features[i];occupancy[slot]=1.
        mask[slot]=float(ident in request.endpoint_ids)
    columns={g:i for i,g in enumerate(observation.gene_ids)}
    for i,ident in enumerate(observation.endpoint_ids):
        counts[slots[ident][0]]=observation.counts[i,[columns[g] for g in SIX_GENE_IDS]]
    a=counts[:,:2].sum(axis=1);b=counts[:,2:].sum(axis=1)
    edge_occ=np.zeros(24);edge_obs=np.zeros(24);edge_t=np.zeros(24);coefficients=np.zeros(24)
    index=request.state_index;begin,end=population.offsets[index:index+2]
    for e,(first,second) in enumerate(population.edge_ids):
        slot=_edge_slot(slots[first],slots[second]);i=slots[first][0];j=slots[second][0]
        edge_occ[slot]=1.
        if mask[i] and mask[j]:
            edge_obs[slot]=1.;edge_t[slot]=(a[i]*b[j]+a[j]*b[i])/2
    for e,weight in zip(population.edge_lists[index],checked.a[begin:end]):
        first,second=population.edge_ids[e];coefficients[_edge_slot(slots[first],slots[second])]=weight
    candidate=estimate_joint_query(population,checked,request,observation).value
    p_ref=checked.reference_p[index] if isinstance(checked,PreparedJointLaw) else population.state_probabilities(checked.reference_q)[index]
    if p_ref<=0:
        raise ValueError('Declared reference must support the candidate observed state')
    reference=float((checked.reference_q[begin:end]/p_ref)@_terms(population,observation,population.edge_lists[index]))
    total_a=float(a.sum());total_b=float(b.sum())
    z=np.concatenate(([1.],H.ravel(),occupancy,mask,counts.ravel(),edge_occ,edge_obs,edge_t,
        [candidate,reference,total_a,total_b,total_a**2,total_b**2,total_a*total_b],coefficients,
        [population.n_edges,population.endpoint_budget,checked.p[index]]))
    if z.shape!=(363,) or not np.isfinite(z).all():
        raise ValueError('Matched joint direct features exceed their fixed363 finite domain')
    identity=_hash({'rule':'PCA8-native16-sixgenes-edge24-candidate-and-reference-readouts-a24-pS-v1',
        'columns':DIRECT_FEATURE_NAMES,'slot_policy':SLOT_POLICY,'H_transform':image_context.feature_identity})
    return _ro(z),DIRECT_FEATURE_NAMES,identity
