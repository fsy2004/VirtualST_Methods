"""Unclipped design estimators with exact, predeclared sparse endpoint inputs.

No inference API receives a full truth field. The caller must supply lawful H-only
helpers fixed independently of acquisition. Types/identities enforce the local
workflow; declared provenance is not proof of the caller's upstream data origin.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass,field
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Protocol
from threading import RLock
import zipfile

import numpy as np

from .geometry import CompiledDesign,FiniteObservationDesign

_DESIGNS=(CompiledDesign,FiniteObservationDesign)

SIX_GENE_IDS=('CXCL9','CXCL10','CD3D','CD3E','CD8A','CD8B')


def _ids(values,name):
    if isinstance(values,(str,bytes)):
        raise ValueError(name+' must be an ordered identity sequence')
    result=tuple(values)
    if len(set(result))!=len(result) or any(not isinstance(v,str) or not v or v!=v.strip() for v in result):
        raise ValueError(name+' must contain unique exact nonempty strings')
    return result


def _plain(value):
    if isinstance(value,Mapping):
        return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_plain(v) for v in value]
    return value


def _hash(value):
    return sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _array(value):
    a=np.ascontiguousarray(value)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _array_hash(value):
    a=np.ascontiguousarray(value)
    return _hash({'shape':a.shape,'dtype':a.dtype.str,'bytes':sha256(a.tobytes()).hexdigest()})


def _text(value,name):
    if not isinstance(value,str) or not value or value!=value.strip():
        raise ValueError(name+' must be an exact nonempty identity')
    return value


@dataclass(frozen=True,eq=False)
class FrozenEdgeHelper:
    geometry_fingerprint: str
    edge_ids: tuple
    values: np.ndarray
    feature_identity: str
    model_identity: str
    training_design: str = 'fixed'
    role: str = 'H_only_pre_assay'
    identity: str = field(init=False)

    def __post_init__(self):
        for name in ('geometry_fingerprint','feature_identity','model_identity'):
            _text(getattr(self,name),name)
        if self.training_design not in ('fixed','rb','srs','ordinary') or self.role!='H_only_pre_assay':
            raise ValueError('Helpers must be fixed H-only pre-assay fields, with declared training design')
        if np.iscomplexobj(self.values):
            raise ValueError('Auxiliary contrasts must be real')
        values=np.asarray(self.values,dtype=np.float64)
        if values.shape!=(len(self.edge_ids),) or len(values)>24 or not np.isfinite(values).all():
            raise ValueError('Helper values must match the finite complete edge bank')
        edges=tuple(tuple(x) if isinstance(x,(tuple,list)) else x for x in self.edge_ids)
        object.__setattr__(self,'edge_ids',edges)
        object.__setattr__(self,'values',_array(values))
        object.__setattr__(self,'identity',_hash({name:getattr(self,name) for name in
            ('geometry_fingerprint','edge_ids','feature_identity','model_identity','training_design','role')}|{'values':_array_hash(values)}))

    def save(self,stem):
        meta,array=Path(str(stem)+'.json'),Path(str(stem)+'.npz')
        if meta.exists() or array.exists():
            raise FileExistsError('Helper snapshot already exists')
        record={name:getattr(self,name) for name in ('geometry_fingerprint','edge_ids',
            'feature_identity','model_identity','training_design','role','identity')}
        record['schema']='virtualst.query_sampling.helper_snapshot.v1'
        record['values_hash']=_array_hash(self.values);record['metadata_hash']=_hash(record)
        with array.open('xb') as stream:
            np.savez(stream,values=self.values)
        with meta.open('x',encoding='utf-8') as stream:
            json.dump(_plain(record),stream,sort_keys=True,allow_nan=False)
        return meta,array


def freeze_helper(design,values,*,feature_identity,model_identity,training_design='fixed'):
    if not isinstance(design,_DESIGNS):
        raise TypeError('Compiled geometry required before a helper is frozen')
    return FrozenEdgeHelper(design.fingerprint,design.edge_ids,values,feature_identity,model_identity,training_design)


def _validate_helper(design,helper):
    if not isinstance(helper,FrozenEdgeHelper) or helper.geometry_fingerprint!=design.fingerprint or helper.edge_ids!=tuple(design.edge_ids):
        raise ValueError('Helper must match exact geometry and ordered edge IDs')


def load_helper_snapshot(stem,design):
    meta,array=Path(str(stem)+'.json'),Path(str(stem)+'.npz')
    if meta.stat().st_size>32768 or array.stat().st_size>32768:
        raise ValueError('Helper snapshot exceeds its tiny allocation cap')
    record=json.loads(meta.read_text(encoding='utf-8'))
    if record.pop('metadata_hash',None)!=_hash(record):
        raise ValueError('Helper snapshot metadata integrity failure')
    if record.pop('schema',None)!='virtualst.query_sampling.helper_snapshot.v1':
        raise ValueError('Unknown helper snapshot schema')
    with zipfile.ZipFile(array) as archive:
        members=archive.infolist()
        if len(members)!=1 or members[0].filename!='values.npy' or members[0].file_size>32768:
            raise ValueError('Helper snapshot array allocation mismatch')
    with np.load(array,allow_pickle=False,max_header_size=16384) as saved:
        values=saved['values']
    digest=record.pop('values_hash');identity=record.pop('identity')
    if values.dtype!=np.float64 or _array_hash(values)!=digest:
        raise ValueError('Helper snapshot array integrity failure')
    helper=FrozenEdgeHelper(values=values,**record)
    _validate_helper(design,helper)
    if helper.identity!=identity:
        raise ValueError('Helper snapshot identity mismatch')
    return helper


@dataclass(frozen=True,eq=False)
class HOnlyQueryContext:
    geometry_fingerprint: str
    support_ids: tuple[str,...]
    features: np.ndarray
    feature_identity: str
    input_identity: str
    rna_blind: bool = True
    identity: str = field(init=False)

    def __post_init__(self):
        supports=_ids(self.support_ids,'H support IDs')
        for name in ('geometry_fingerprint','feature_identity','input_identity'):
            _text(getattr(self,name),name)
        if np.iscomplexobj(self.features):
            raise ValueError('H context must be real')
        x=np.asarray(self.features,dtype=np.float64)
        if self.rna_blind is not True or x.ndim!=2 or x.shape[0]!=len(supports) or x.shape[1]<1 or not np.isfinite(x).all():
            raise ValueError('Context must contain declared RNA-blind H with exact native rows')
        object.__setattr__(self,'support_ids',supports);object.__setattr__(self,'features',_array(x))
        object.__setattr__(self,'identity',_hash({'geometry':self.geometry_fingerprint,'supports':supports,
            'feature_identity':self.feature_identity,'input_identity':self.input_identity,'H':_array_hash(x)}))


@dataclass
class _AcquisitionState:
    attempted: bool = False
    lock: object = field(default_factory=RLock)


@dataclass(frozen=True)
class AcquisitionRequest:
    geometry_fingerprint: str
    query_id: str
    source_group: str
    draw_index: int | None
    sampled_edge_ids: tuple
    endpoint_ids: tuple[str,...]
    helper_identities: tuple[str,...]
    direct_model_identities: tuple[str,...] = ()
    image_context_identity: str | None = None
    gene_ids: tuple[str,...] = SIX_GENE_IDS
    fingerprint: str = field(init=False)
    _acquisition_state: object = field(default_factory=_AcquisitionState,repr=False,compare=False)

    def __post_init__(self):
        for name in ('geometry_fingerprint','query_id','source_group'):
            _text(getattr(self,name),name)
        for name in ('endpoint_ids','helper_identities','direct_model_identities'):
            object.__setattr__(self,name,_ids(getattr(self,name),name))
        if tuple(self.gene_ids)!=SIX_GENE_IDS:
            raise ValueError('The unchanged six-gene acquisition contract is required')
        object.__setattr__(self,'gene_ids',tuple(self.gene_ids))
        object.__setattr__(self,'sampled_edge_ids',tuple(tuple(e) for e in self.sampled_edge_ids))
        if len(self.endpoint_ids)>4:
            raise ValueError('This declared molecular budget permits at most four unique endpoints')
        if self.image_context_identity is not None:
            _text(self.image_context_identity,'image_context_identity')
        object.__setattr__(self,'fingerprint',_hash({name:getattr(self,name) for name in
            ('geometry_fingerprint','query_id','source_group','draw_index','sampled_edge_ids','endpoint_ids',
             'helper_identities','direct_model_identities','image_context_identity','gene_ids')}))

    @property
    def provider_attempts(self):
        return int(self._acquisition_state.attempted)


def prepare_acquisition(design,helpers=(),*,draw_index=None,seed=None,image_context=None,direct_model_identities=()):
    """Freeze allowed helper/model IDs before requesting any molecular values."""
    if not isinstance(design,_DESIGNS):
        raise TypeError('Typed compiled geometry required')
    helpers=tuple(helpers)
    for helper in helpers:
        _validate_helper(design,helper)
    if image_context is not None and (not isinstance(image_context,HOnlyQueryContext) or
            image_context.geometry_fingerprint!=design.fingerprint or image_context.support_ids!=design.support_ids):
        raise ValueError('H context differs from the exact native geometry')
    if design.n_edges:
        if (draw_index is None)==(seed is None):
            raise ValueError('Supply exactly one geometry-only draw index or RNG seed')
        index=design.draw_index(seed) if draw_index is None else draw_index
        if type(index) is not int or not 0<=index<design.n_designs:
            raise ValueError('Draw index is outside the enumerated sampling design')
        endpoints=design.endpoint_sets[index]
        edge_ids=tuple(design.edge_ids[int(i)] for i in design.draws[index])
    else:
        if draw_index is not None:
            raise ValueError('An empty query has no sampling draw')
        index=None;endpoints=();edge_ids=()
    return AcquisitionRequest(design.fingerprint,design.query_id,design.source_group,index,edge_ids,
        tuple(endpoints),tuple(h.identity for h in helpers),tuple(direct_model_identities),
        image_context.identity if image_context is not None else None)


def _validate_request(design,request):
    if not isinstance(design,_DESIGNS) or not isinstance(request,AcquisitionRequest):
        raise TypeError('Typed geometry and acquisition request required')
    if (request.geometry_fingerprint,request.query_id,request.source_group)!=(design.fingerprint,design.query_id,design.source_group):
        raise ValueError('Acquisition request changed its query/source/catalogue identity')
    if not design.n_edges:
        if request.draw_index is not None or request.endpoint_ids or request.sampled_edge_ids:
            raise ValueError('Empty query cannot acquire native endpoints')
        return
    i=request.draw_index
    if type(i) is not int or not 0<=i<design.n_designs or request.endpoint_ids!=tuple(design.endpoint_sets[i]) or request.sampled_edge_ids!=tuple(design.edge_ids[int(e)] for e in design.draws[i]):
        raise ValueError('Acquisition request is not the exact predeclared geometry draw')


@dataclass(frozen=True,eq=False)
class EndpointCounts:
    request_fingerprint: str
    query_id: str
    source_group: str
    endpoint_ids: tuple[str,...]
    gene_ids: tuple[str,...]
    counts: np.ndarray
    observed: np.ndarray
    input_identity: str
    role: str = 'sparse_endpoint_assay'

    def __post_init__(self):
        for name in ('request_fingerprint','query_id','source_group','input_identity'):
            _text(getattr(self,name),name)
        endpoints=_ids(self.endpoint_ids,'observed native endpoint IDs');genes=_ids(self.gene_ids,'observed gene IDs')
        if self.role!='sparse_endpoint_assay' or set(genes)!=set(SIX_GENE_IDS) or not endpoints or len(endpoints)>4:
            raise ValueError('Only the exact sparse endpoint six-gene assay role is allowed')
        if np.iscomplexobj(self.counts):
            raise ValueError('Native counts must be real')
        counts=np.asarray(self.counts,dtype=np.float64);mask=np.asarray(self.observed)
        if counts.shape!=(len(endpoints),6) or mask.shape!=counts.shape or mask.dtype!=bool or not mask.all():
            raise ValueError('Missing endpoint/gene values cannot alter the sampling support')
        if not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts>2**53) or np.any(counts!=np.floor(counts)):
            raise ValueError('Observed native counts must be exact nonnegative integers')
        object.__setattr__(self,'endpoint_ids',endpoints);object.__setattr__(self,'gene_ids',genes)
        object.__setattr__(self,'counts',_array(counts));object.__setattr__(self,'observed',_array(mask))


def _validate_observation(request,observation):
    if not isinstance(observation,EndpointCounts):
        raise TypeError('Inference requires typed sparse EndpointCounts, never a full truth array')
    if (observation.request_fingerprint!=request.fingerprint or observation.query_id!=request.query_id or
            observation.source_group!=request.source_group or set(observation.endpoint_ids)!=set(request.endpoint_ids)):
        raise ValueError('Observed IDs include missing/outside-S rows or changed request/query/source')


def acquire_endpoints(design,request,provider):
    _validate_request(design,request)
    if not design.n_edges:
        return None
    with request._acquisition_state.lock:
        if request._acquisition_state.attempted:
            raise RuntimeError('Endpoint acquisition already attempted; no retry or resampling around failure')
        request._acquisition_state.attempted=True
        observation=provider(request)
        _validate_observation(request,observation)
        return observation


@dataclass(frozen=True)
class QueryEstimate:
    available: bool
    value: float | None
    reason: str
    estimator: str
    request_fingerprint: str
    helper_identity: str | None
    endpoint_ids: tuple[str,...]
    sampled_edge_count: int
    unique_endpoint_count: int
    six_gene_entry_count: int
    raw_design_unbiased_for_fixed_query: bool
    physical_assay_cost: None = None


def _observed_edge_terms(design,observation,indices):
    row={ident:i for i,ident in enumerate(observation.endpoint_ids)}
    column={gene:i for i,gene in enumerate(observation.gene_ids)}
    programs={ident:(sum(observation.counts[i,column[g]] for g in SIX_GENE_IDS[:2]),
                     sum(observation.counts[i,column[g]] for g in SIX_GENE_IDS[2:])) for ident,i in row.items()}
    terms=[]
    for e in indices:
        i,j=design.edges[e];a,b=design.support_ids[int(i)],design.support_ids[int(j)]
        if a not in programs or b not in programs:
            raise ValueError('A positive-weight edge requires an unobserved outside-S endpoint')
        ai,bi=programs[a];aj,bj=programs[b]
        terms.append((ai*bj+aj*bi)/2)
    return np.asarray(terms)


def estimate_query(design,request,observation,*,mode='rb',helper=None):
    """Unclipped design estimate, with exact T for a whole-design active census.

    Raw geometry covariance describes the parent history estimator. On a whole
    census law the deployed wrapper's effective risk/fit contrasts are zero.
    The variable-cost unpadded parent is retained for the pure RB identity check.
    """
    _validate_request(design,request)
    if mode not in ('rb','srs','ordinary'):
        raise ValueError('Unknown fixed sampling estimator')
    if helper is not None:
        _validate_helper(design,helper)
        if helper.identity not in request.helper_identities:
            raise ValueError('Helper was not bound before molecular acquisition')
    helper_id=helper.identity if helper is not None else None
    if not design.n_edges:
        if observation is not None:
            raise ValueError('Empty query cannot consume count values')
        return QueryEstimate(False,None,'no_internal_edges',mode,request.fingerprint,helper_id,(),0,0,0,False)
    _validate_observation(request,observation)
    weights=(design.rb_weights if mode=='rb' else design.srs_weights)[request.draw_index]
    active=np.flatnonzero(weights>0)
    active_vertices={name for edge in design.edge_ids for name in edge}
    whole_census=all(active_vertices.issubset(s) for s in design.endpoint_sets)
    terms=_observed_edge_terms(design,observation,range(design.n_edges) if whole_census else active)
    auxiliary=np.zeros(design.n_edges) if helper is None else helper.values
    scale=float(np.max(np.abs(auxiliary)))
    mean=scale*float(np.mean(auxiliary/scale)) if scale else 0.
    with np.errstate(over='ignore',invalid='ignore'):
        centered=auxiliary-mean
        value=float(terms.mean()) if whole_census else float(weights[active]@(terms-centered[active]))
    if not np.isfinite(value) or not np.isfinite(centered).all():
        raise FloatingPointError('Query reconstruction exceeds the finite numerical domain')
    count=len(request.endpoint_ids)
    return QueryEstimate(True,value,'known_active_population_census' if whole_census else 'complete_sparse_endpoint_assay',mode,request.fingerprint,helper_id,
        request.endpoint_ids,len(design.draws[request.draw_index]),count,6*count,True)


def compare_paired(design,request,observation,*,rb_helper,srs_helper):
    if rb_helper.training_design!='rb' or srs_helper.training_design!='srs':
        raise ValueError('Matched helper comparators require their declared RB/SRS training risks')
    return MappingProxyType({
        'molecular_only_srs':estimate_query(design,request,observation,mode='srs'),
        'molecular_only_rb':estimate_query(design,request,observation,mode='rb'),
        'ordinary_same_rb_helper':estimate_query(design,request,observation,mode='srs',helper=rb_helper),
        'ordinary_own_srs_helper':estimate_query(design,request,observation,mode='srs',helper=srs_helper),
        'rb_own_helper':estimate_query(design,request,observation,mode='rb',helper=rb_helper)})


class DirectConditionalQueryRegressor(Protocol):
    identity: str
    def predict_query(self,image_context:HOnlyQueryContext,request:AcquisitionRequest,observation:EndpointCounts)->float: ...


def estimate_direct_conditional(design,request,observation,image_context,model:DirectConditionalQueryRegressor):
    """Reserved same-H/S/counts comparator interface; no fitted direct model here."""
    _validate_request(design,request)
    if not design.n_edges:
        return QueryEstimate(False,None,'no_internal_edges','direct_conditional',request.fingerprint,None,(),0,0,0,False)
    _validate_observation(request,observation)
    if (not isinstance(image_context,HOnlyQueryContext) or image_context.identity!=request.image_context_identity or
            model.identity not in request.direct_model_identities):
        raise ValueError('Direct model and H context must be bound before the same acquisition')
    active_vertices={name for edge in design.edge_ids for name in edge}
    census=active_vertices.issubset(request.endpoint_ids)
    value=float(_observed_edge_terms(design,observation,range(design.n_edges)).mean()) if census else float(model.predict_query(image_context,request,observation))
    if not np.isfinite(value):
        raise FloatingPointError('Direct query comparator returned a nonfinite scalar')
    count=len(request.endpoint_ids)
    return QueryEstimate(True,value,'known_active_population_census' if census else 'direct_conditional_no_design_guarantee','direct_conditional',request.fingerprint,
        model.identity,request.endpoint_ids,len(design.draws[request.draw_index]),count,6*count,False)
