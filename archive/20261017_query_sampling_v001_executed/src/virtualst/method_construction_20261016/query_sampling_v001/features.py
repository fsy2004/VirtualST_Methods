"""Fixed actual-ready H/PCA edge and same-endpoint conditional-query features.

There is no data loader or fit execution on import. Fitting a new H transform is
restricted to B1/C1/D1, without RNA. The future run must pin its source/config,
eligibility, input artifacts and acquisition design before any actual computation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

from ..query_pilot_v001.contract import PilotImageCase
from ..query_pilot_v001.learning import WeightedPCAProjection,source_balanced_weights
from .geometry import CompiledDesign, FiniteObservationDesign
from .inference import (HOnlyQueryContext, SIX_GENE_IDS, _hash, _validate_helper,
    _validate_request, _validate_observation, estimate_query)
from .learning import (DirectConditionalRidge, InputAncestry, TrainingROI,
    _array_hash, _canonical, _freeze, _real_array, _text, _texts)

FIT_CASE_IDS=('B1','C1','D1')
PCA_WIDTH=8
EDGE_FEATURE_NAMES=tuple(f'endpoint_mean_pc{i}' for i in range(8))+tuple(
    f'endpoint_abs_difference_pc{i}' for i in range(8))+tuple(
    f'svec_symmetric_outer_pc{i}_pc{j}' for i in range(8) for j in range(i,8))
DIRECT_FEATURE_NAMES=('intercept',)+tuple(f'H_slot{s}_pc{i}' for s in range(16) for i in range(8))+tuple(
    f'catalogue_slot{s}' for s in range(16))+tuple(f'assayed_slot{s}' for s in range(16))+tuple(
    f'count_slot{s}_{gene}' for s in range(16) for gene in SIX_GENE_IDS)+tuple(
    f'edge_present_slot{s}' for s in range(24))+tuple(f'edge_observed_slot{s}' for s in range(24))+tuple(
    f'edge_t_slot{s}' for s in range(24))+('molecular_only_RB','candidate_assisted_RB',
    'sum_A2','sum_B4','sum_A2_squared','sum_B4_squared','sum_A2_times_sum_B4')+tuple(
    f'frozen_b_slot{s}' for s in range(24))+('population_edges','unique_assayed_supports')
SLOT_POLICY='vertex4y+x-horizontal3y+x-vertical12+4y+x'
EDGE_SCALING_POLICY='source_equal_roi_uniform_edge_uniform_population_sd'
_EDGE_SCALER_SCHEMA='virtualst.query_sampling_v001.edge_feature_scaler.v1'
_DESIGNS=(CompiledDesign,FiniteObservationDesign)


def fit_h_projection(images,*,evidence_kind):
    """Two learned objects: source-balanced standardizer and fixed PCA8, H only."""
    if evidence_kind not in ('constructed','scientific'):
        raise ValueError('Explicit evidence kind required')
    if not isinstance(images,Mapping) or set(images)!=set(FIT_CASE_IDS):
        raise ValueError('Only the exact B1/C1/D1 fitting image cases may fit PCA')
    producers=set();groups=set()
    for case_id in FIT_CASE_IDS:
        case=images[case_id]
        if not isinstance(case,PilotImageCase) or case.case_id!=case_id or case.embeddings.shape[1]!=768:
            raise ValueError('Fixed full768D native image case contract required')
        expected='constructed_fixture' if evidence_kind=='constructed' else 'actual_scientific'
        if case.provenance.get('execution_kind')!=expected:
            raise ValueError('Image evidence kind differs from declared fitting provenance')
        if case.source_group in groups:
            raise ValueError('Known provided fitting source keys must be distinct')
        producers.add(case.image_producer_identity);groups.add(case.source_group)
    if len(producers)!=1:
        raise ValueError('One fixed H producer required across fitting cases')
    cases=tuple(c for c in FIT_CASE_IDS for _ in images[c].support_ids)
    ids=tuple(c+':'+s for c in FIT_CASE_IDS for s in images[c].support_ids)
    return WeightedPCAProjection.fit(np.vstack([images[c].embeddings for c in FIT_CASE_IDS]),
        source_balanced_weights(cases),fit_row_ids=ids,fit_case_ids=cases,
        feature_producer_identity=next(iter(producers)),fit_boundary='B1/C1/D1 H only, no query/count values',
        ancestry={'H_inputs':','.join(images[c].input_identity for c in FIT_CASE_IDS),
            'source_groups':','.join(sorted(groups)),'evidence_kind':evidence_kind,
            'role':'query-sampling standardizer and PCA only; no mean-head fitting'},
        n_components=8,rank_rtol=1e-12)


def validate_frozen_h_projection(projection,*,expected_identity,feature_producer_identity,
        fitting_case_input_ids,fitting_source_groups):
    """Validate declared B-D ancestry of a separately byte-pinned historical PCA.

    The adapter must hash-check the historical artifact before loading it.
    This function consumes only its in-memory metadata; it neither reloads nor
    refits it, and does not certify encoder pretraining/patient independence.
    """
    if not isinstance(projection,WeightedPCAProjection):
        raise TypeError('The frozen pilot WeightedPCAProjection is required')
    _text(expected_identity,'expected_projection_identity')
    if projection.identity!=expected_identity or projection.feature_producer_identity!=feature_producer_identity:
        raise ValueError('Projection content/producer differs from its declared frozen identity')
    if (not isinstance(fitting_case_input_ids,Mapping) or set(fitting_case_input_ids)!=set(FIT_CASE_IDS)
            or not isinstance(fitting_source_groups,Mapping) or set(fitting_source_groups)!=set(FIT_CASE_IDS)):
        raise ValueError('Exact B1/C1/D1 H input and source mappings required')
    for value in tuple(fitting_case_input_ids.values())+tuple(fitting_source_groups.values()):
        _text(value,'fitting H/source identity')
    if len(set(fitting_source_groups.values()))!=3:
        raise ValueError('Declared B-D source groups must be distinct')
    if set(projection.fit_case_ids)!=set(FIT_CASE_IDS):
        raise ValueError('Historical PCA must have exactly B1/C1/D1 fitting ancestry')
    if any(not row.startswith(case+':') for row,case in zip(projection.fit_row_ids,projection.fit_case_ids)):
        raise ValueError('Projection fit row/case identities disagree')
    if projection.ancestry.get('H_inputs')!=','.join(fitting_case_input_ids[c] for c in FIT_CASE_IDS):
        raise ValueError('Projection H input ancestry differs from the declared B-D inputs')
    if projection.n_components!=8 or len(projection.magnitudes)!=768:
        raise ValueError('Fixed full768D to PCA8 representation required; no automatic rank substitution')
    return projection


def compile_h_context(design,image_case,projection,*,expected_projection_identity):
    if not isinstance(image_case,PilotImageCase) or not isinstance(projection,WeightedPCAProjection):
        raise TypeError('Actual typed image case and fitted H projection required')
    if (projection.identity!=expected_projection_identity or set(projection.fit_case_ids)!=set(FIT_CASE_IDS)
            or any(not row.startswith(case+':') for row,case in zip(projection.fit_row_ids,projection.fit_case_ids))):
        raise ValueError('Compile only the declared frozen B-D projection identity')
    if image_case.source_group!=design.source_group or projection.n_components!=8 or len(projection.magnitudes)!=768:
        raise ValueError('Source/feature transform does not match the fixed compiler')
    lookup={s:i for i,s in enumerate(image_case.support_ids)}
    if not set(design.support_ids)<=set(lookup):
        raise ValueError('Query native supports are outside the supplied image catalogue')
    index=[lookup[s] for s in design.support_ids]
    if not np.array_equal(image_case.native_grid_xy[index],design.native_grid_xy):
        raise ValueError('Exact native coordinates differ from the image catalogue')
    z=projection.transform(image_case.embeddings[index],feature_producer_identity=image_case.image_producer_identity)
    return HOnlyQueryContext(design.fingerprint,design.support_ids,z,
        'PCA8:'+projection.identity,image_case.input_identity)


def _check_context(design,context):
    if (not isinstance(context,HOnlyQueryContext) or context.geometry_fingerprint!=design.fingerprint
            or context.support_ids!=design.support_ids or context.features.shape[1]!=8):
        raise ValueError('Features require the exact fixed eight-channel H query context')


def edge_features(design,context):
    _check_context(design,context)
    x=context.features[design.edges[:,0]];y=context.features[design.edges[:,1]]
    outer=(x[:,:,None]*y[:,None,:]+y[:,:,None]*x[:,None,:])/2
    a,b=np.triu_indices(8)
    svec=outer[:,a,b]*np.where(a==b,1.,np.sqrt(2.))
    features=np.column_stack(((x+y)/2,np.abs(x-y),svec))
    if not np.isfinite(features).all():
        raise FloatingPointError('H edge descriptors exceed the numerical domain')
    return _freeze(features),EDGE_FEATURE_NAMES,_hash({'rule':'PCA8-mean-absdiff-svec-sqrt2-lexupper-v1',
        'columns':EDGE_FEATURE_NAMES,'H_transform':context.feature_identity})


@dataclass(frozen=True,eq=False,kw_only=True)
class EdgeFeatureRecord:
    """H-only fitting ROI record; no RNA or full truth is needed by the scaler."""
    source_group: str
    roi_id: str
    design: CompiledDesign | FiniteObservationDesign
    X: np.ndarray
    feature_names: tuple[str,...]
    feature_identity: str
    input_ancestry: tuple[InputAncestry,...]
    role: str='fitting'

    def __post_init__(self):
        _text(self.source_group,'source_group');_text(self.roi_id,'roi_id')
        _text(self.feature_identity,'feature_identity')
        if self.role!='fitting' or not isinstance(self.design,_DESIGNS):
            raise ValueError('H-only scaler records require fitting role and typed design')
        if (self.source_group,self.roi_id)!=(self.design.source_group,self.design.query_id):
            raise ValueError('H-only scaler record differs from compiled source/ROI')
        X=_real_array(self.X,'edge X')
        if X.shape!=(self.design.n_edges,52) or not len(X) or not np.isfinite(X).all():
            raise ValueError('H-only edge scaler requires a nonempty finite Mx52 population')
        if tuple(self.feature_names)!=EDGE_FEATURE_NAMES:
            raise ValueError('The exact fixed52 edge compiler schema is required')
        ancestry=tuple(self.input_ancestry)
        if not ancestry or any(not isinstance(a,InputAncestry) or a.modality!='h_only' or
                a.source_group!=self.source_group for a in ancestry):
            raise ValueError('Every edge scaler input must declare fitting H-only same-source ancestry')
        if len({a.input_id for a in ancestry})!=len(ancestry):
            raise ValueError('Input ancestry must be unique within the fitting ROI')
        object.__setattr__(self,'X',_freeze(X));object.__setattr__(self,'feature_names',EDGE_FEATURE_NAMES)
        object.__setattr__(self,'input_ancestry',ancestry)


@dataclass(frozen=True)
class EdgeScalerRecord:
    source_group: str
    roi_id: str
    geometry_fingerprint: str
    X_fingerprint: str
    n_edges: int
    risk_weight: float


@dataclass(frozen=True)
class EdgeScalerCost:
    evidence_kind: str
    fitting_objects: int
    learned_transform_components: int
    scientific_fitting_objects: int
    n_sources: int
    n_rois: int
    n_edge_rows: int
    seconds: float


@dataclass(frozen=True,eq=False,kw_only=True)
class EdgeFeatureScaler:
    centers: np.ndarray
    scales: np.ndarray
    feature_names: tuple[str,...]
    feature_identity: str
    fitting_records: tuple[EdgeScalerRecord,...]
    input_ancestry: tuple[InputAncestry,...]
    allowed_fit_sources: tuple[str,...]
    held_sources: tuple[str,...]
    cost: EdgeScalerCost
    scaling_policy: str=EDGE_SCALING_POLICY

    def __post_init__(self):
        centers=_real_array(self.centers,'centers');scales=_real_array(self.scales,'scales')
        if (centers.shape!=(52,) or scales.shape!=(52,) or not np.isfinite(centers).all()
                or not np.isfinite(scales).all() or np.any(scales<=0)):
            raise ValueError('Finite52-column means and positive SDs required')
        if tuple(self.feature_names)!=EDGE_FEATURE_NAMES or self.scaling_policy!=EDGE_SCALING_POLICY:
            raise ValueError('Exact fixed52 compiler/scaling policy required')
        _text(self.feature_identity,'raw feature identity')
        allowed=_texts(self.allowed_fit_sources,'allowed_fit_sources')
        held=_texts(self.held_sources,'held_sources',nonempty=False)
        if set(allowed)&set(held):
            raise ValueError('Fitting/held source sets must be disjoint')
        records=tuple(self.fitting_records);ancestry=tuple(self.input_ancestry)
        if not records or any(not isinstance(r,EdgeScalerRecord) for r in records):
            raise ValueError('Typed scaler fitting records required')
        if len({r.roi_id for r in records})!=len(records):
            raise ValueError('Scaler fitting ROI IDs must be unique')
        sources={r.source_group for r in records};counts=Counter(r.source_group for r in records)
        if not sources<=set(allowed) or sources&set(held):
            raise ValueError('Scaler fitting sources must be allowed and excluded from held sources')
        for record in records:
            for name in ('source_group','roi_id','geometry_fingerprint','X_fingerprint'):
                _text(getattr(record,name),name)
            if record.n_edges<1 or record.risk_weight!=1/(len(sources)*counts[record.source_group]):
                raise ValueError('Scaler records require nonempty source-equal/ROI-uniform populations')
        if not ancestry or any(not isinstance(a,InputAncestry) or a.modality!='h_only' for a in ancestry):
            raise ValueError('Scaler ancestry must be fitting H only')
        if len({a.input_id for a in ancestry})!=len(ancestry) or {a.source_group for a in ancestry}!=sources:
            raise ValueError('Scaler ancestry must be consistent, deduplicated and match fitting sources')
        cost=self.cost
        if not isinstance(cost,EdgeScalerCost) or cost.evidence_kind not in ('constructed','scientific'):
            raise ValueError('Typed, explicitly classified actual scaler cost required')
        if (cost.fitting_objects,cost.learned_transform_components,cost.scientific_fitting_objects,
                cost.n_sources,cost.n_rois,cost.n_edge_rows)!=(1,1,int(cost.evidence_kind=='scientific'),
                    len(sources),len(records),sum(r.n_edges for r in records)):
            raise ValueError('Scaler cost differs from actual fitting object/components/population')
        if not np.isfinite(cost.seconds) or cost.seconds<0:
            raise ValueError('Finite nonnegative scaler timing required')
        object.__setattr__(self,'centers',_freeze(centers));object.__setattr__(self,'scales',_freeze(scales))
        object.__setattr__(self,'feature_names',EDGE_FEATURE_NAMES)
        object.__setattr__(self,'fitting_records',records);object.__setattr__(self,'input_ancestry',ancestry)
        object.__setattr__(self,'allowed_fit_sources',allowed);object.__setattr__(self,'held_sources',held)

    def _metadata(self):
        return {'schema':_EDGE_SCALER_SCHEMA,'feature_names':list(self.feature_names),
            'feature_identity':self.feature_identity,'scaling_policy':self.scaling_policy,
            'fitting_records':[asdict(r) for r in self.fitting_records],
            'input_ancestry':[asdict(a) for a in self.input_ancestry],
            'allowed_fit_sources':list(self.allowed_fit_sources),'held_sources':list(self.held_sources),
            'cost':asdict(self.cost),'centers_fingerprint':_array_hash(self.centers),
            'scales_fingerprint':_array_hash(self.scales)}

    @property
    def identity(self):
        return sha256(_canonical(self._metadata())).hexdigest()

    @property
    def output_feature_identity(self):
        return _hash({'raw_feature_identity':self.feature_identity,'edge_scaler':self.identity,
            'policy':self.scaling_policy})

    def transform(self,X,*,feature_names,feature_identity):
        """Apply the frozen scaler; LearnedHelper then centers each ROI's columns."""
        if tuple(feature_names)!=self.feature_names or feature_identity!=self.feature_identity:
            raise ValueError('Edge transform requires exact fitted raw feature schema/identity')
        X=_real_array(X,'edge X')
        if X.ndim!=2 or X.shape[1]!=52 or not np.isfinite(X).all():
            raise ValueError('Edge transform requires a finite Mx52 matrix')
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                transformed=(X-self.centers)/self.scales
        except FloatingPointError as exc:
            raise ValueError('Edge scaling exceeds the finite numerical domain') from exc
        return _freeze(transformed)

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        arrays=directory/'edge_scaler.npz'
        np.savez(arrays,centers=self.centers,scales=self.scales)
        metadata=self._metadata()|{'identity':self.identity,'arrays_file':'edge_scaler.npz',
            'arrays_sha256':sha256(arrays.read_bytes()).hexdigest()}
        manifest=directory/'model.json';manifest.write_bytes(_canonical(metadata)+b'\n')
        if self.load(directory).identity!=self.identity:
            raise RuntimeError('Saved scaler reload changed identity')
        return manifest

    @classmethod
    def load(cls,directory):
        directory=Path(directory);manifest=directory if directory.is_file() else directory/'model.json'
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        expected={'schema','feature_names','feature_identity','scaling_policy','fitting_records',
            'input_ancestry','allowed_fit_sources','held_sources','cost','centers_fingerprint',
            'scales_fingerprint','identity','arrays_file','arrays_sha256'}
        if not isinstance(meta,dict) or set(meta)!=expected or meta['schema']!=_EDGE_SCALER_SCHEMA:
            raise ValueError('Unsupported/incomplete edge scaler manifest')
        if meta['arrays_file']!='edge_scaler.npz':
            raise ValueError('Scaler array path must be the fixed local edge_scaler.npz')
        arrays=manifest.parent/'edge_scaler.npz'
        if sha256(arrays.read_bytes()).hexdigest()!=meta['arrays_sha256']:
            raise ValueError('Scaler NPZ checksum mismatch')
        with np.load(arrays,allow_pickle=False) as archive:
            if set(archive.files)!={'centers','scales'}:
                raise ValueError('Unexpected scaler arrays')
            values={key:np.array(archive[key],copy=True) for key in archive.files}
        for key,value in values.items():
            if value.dtype!=np.float64 or _array_hash(value)!=meta[key+'_fingerprint']:
                raise ValueError('Scaler dtype/content checksum mismatch')
        model=cls(**values,feature_names=meta['feature_names'],feature_identity=meta['feature_identity'],
            fitting_records=tuple(EdgeScalerRecord(**r) for r in meta['fitting_records']),
            input_ancestry=tuple(InputAncestry(**a) for a in meta['input_ancestry']),
            allowed_fit_sources=meta['allowed_fit_sources'],held_sources=meta['held_sources'],
            cost=EdgeScalerCost(**meta['cost']),scaling_policy=meta['scaling_policy'])
        if model.identity!=meta['identity']:
            raise ValueError('Scaler metadata identity mismatch')
        return model


def fit_edge_scaler(records,*,allowed_fit_sources,held_sources,evidence_kind):
    """Fit one shared52-column H-only scaler, weights w_ROI / M_ROI.

    TrainingROI is accepted for convenience, but its full_t is never read and
    training_truth ancestry is excluded from the scaler input ledger.
    """
    started=time.perf_counter()
    if evidence_kind not in ('constructed','scientific'):
        raise ValueError('Explicit constructed/scientific evidence kind required')
    allowed=_texts(allowed_fit_sources,'allowed_fit_sources')
    held=_texts(held_sources,'held_sources',nonempty=False)
    if set(allowed)&set(held):
        raise ValueError('Fitting and held sources must be disjoint')
    converted=[]
    for record in records:
        if isinstance(record,TrainingROI):
            record=EdgeFeatureRecord(source_group=record.source_group,roi_id=record.roi_id,
                design=record.design,X=record.X,feature_names=record.feature_names,
                feature_identity=record.feature_identity,
                input_ancestry=tuple(a for a in record.input_ancestry if a.modality=='h_only'))
        if not isinstance(record,EdgeFeatureRecord):
            raise ValueError('Typed H-only edge records required')
        converted.append(record)
    records=tuple(sorted(converted,key=lambda r:r.roi_id))
    if not records or len({r.roi_id for r in records})!=len(records):
        raise ValueError('Nonempty globally unique fitting ROI records required')
    if any(r.source_group not in allowed or r.source_group in held for r in records):
        raise ValueError('Held/non-allowed source cannot fit the edge scaler')
    if any(r.feature_identity!=records[0].feature_identity for r in records):
        raise ValueError('Every fitting ROI must share the exact raw H feature identity')
    ancestry={}
    for record in records:
        for entry in record.input_ancestry:
            if entry.input_id in ancestry and ancestry[entry.input_id]!=entry:
                raise ValueError('Repeated H input ancestry IDs must be consistent')
            ancestry[entry.input_id]=entry
    source_counts=Counter(r.source_group for r in records)
    roi_weights=tuple(1/(len(source_counts)*source_counts[r.source_group]) for r in records)
    X=np.vstack([r.X for r in records])
    weights=np.concatenate([np.full(r.design.n_edges,w/r.design.n_edges) for r,w in zip(records,roi_weights)])
    try:
        with np.errstate(over='raise',invalid='raise'):
            constant=np.all(X==X[0],axis=0)
            centers=weights@X;centers[constant]=X[0,constant]
            scales=np.sqrt(weights@((X-centers)**2));scales[constant]=1.
    except FloatingPointError as exc:
        raise ValueError('Edge scaler moments exceed the finite numerical domain') from exc
    if np.any(scales<=0) or not np.isfinite(scales).all():
        raise ValueError('Nonconstant edge columns need positive finite weighted SD')
    fit_records=tuple(EdgeScalerRecord(r.source_group,r.roi_id,r.design.fingerprint,
        _array_hash(r.X),r.design.n_edges,w) for r,w in zip(records,roi_weights))
    return EdgeFeatureScaler(centers=centers,scales=scales,feature_names=EDGE_FEATURE_NAMES,
        feature_identity=records[0].feature_identity,fitting_records=fit_records,
        input_ancestry=tuple(ancestry[key] for key in sorted(ancestry)),allowed_fit_sources=tuple(sorted(allowed)),
        held_sources=tuple(sorted(held)),cost=EdgeScalerCost(evidence_kind,1,1,
            int(evidence_kind=='scientific'),len(source_counts),len(records),len(X),time.perf_counter()-started))


def load_edge_scaler(directory):
    return EdgeFeatureScaler.load(directory)


def _vertex_slots(design):
    slots={}
    for ident,(x,y) in zip(design.support_ids,design.native_grid_xy):
        local_x=int(x)-4*design.tile_key[0];local_y=int(y)-4*design.tile_key[1]
        if not 0<=local_x<4 or not 0<=local_y<4:
            raise ValueError('Features require exact original origin0 native4x4 positions')
        slots[ident]=(4*local_y+local_x,local_x,local_y)
    return slots


def _edge_slot(a,b):
    _,ax,ay=a;_,bx,by=b
    if ay==by and abs(ax-bx)==1:
        return 3*ay+min(ax,bx)
    if ax==bx and abs(ay-by)==1:
        return 12+4*min(ay,by)+ax
    raise ValueError('Only original native cardinal edges have fixed direct slots')


def direct_features(design,request,observation,context,*,helper):
    """All362 fixed inputs from H, current sparse assay and the frozen helper.

    Zero feature fill is accompanied by catalogue/observation masks. The helper
    must be bound in the acquisition request before any count acquisition.
    This includes all observed implied edges, regardless of sampling history.
    """
    _validate_request(design,request);_check_context(design,context)
    _validate_helper(design,helper)
    if not design.n_edges:
        raise ValueError('Edge-empty query has no conditional training/prediction target')
    if request.image_context_identity!=context.identity:
        raise ValueError('Direct H context was not frozen before endpoint acquisition')
    if helper.identity not in request.helper_identities:
        raise ValueError('Direct candidate helper was not frozen before endpoint acquisition')
    _validate_observation(request,observation)
    slots=_vertex_slots(design)
    H=np.zeros((16,8));occupancy=np.zeros(16);mask=np.zeros(16);counts=np.zeros((16,6))
    for i,ident in enumerate(design.support_ids):
        slot=slots[ident][0]
        H[slot]=context.features[i];occupancy[slot]=1.;mask[slot]=float(ident in request.endpoint_ids)
    genes={g:i for i,g in enumerate(observation.gene_ids)}
    for i,ident in enumerate(observation.endpoint_ids):
        counts[slots[ident][0]]=observation.counts[i,[genes[g] for g in SIX_GENE_IDS]]
    a=counts[:,:2].sum(axis=1);b=counts[:,2:].sum(axis=1)
    edge_occupancy=np.zeros(24);edge_observed=np.zeros(24);edge_t=np.zeros(24);frozen_b=np.zeros(24)
    for e,(first,second) in enumerate(design.edge_ids):
        slot=_edge_slot(slots[first],slots[second]);i=slots[first][0];j=slots[second][0]
        edge_occupancy[slot]=1.;frozen_b[slot]=helper.values[e]
        if mask[i] and mask[j]:
            edge_observed[slot]=1.;edge_t[slot]=(a[i]*b[j]+a[j]*b[i])/2
    molecular=estimate_query(design,request,observation,mode='rb').value
    candidate=estimate_query(design,request,observation,mode='rb',helper=helper).value
    total_a=float(a.sum());total_b=float(b.sum())
    z=np.concatenate(([1.],H.ravel(),occupancy,mask,counts.ravel(),edge_occupancy,edge_observed,edge_t,
        [molecular,candidate,total_a,total_b,total_a**2,total_b**2,total_a*total_b],frozen_b,
        [design.n_edges,len(request.endpoint_ids)]))
    if z.shape!=(362,) or not np.isfinite(z).all():
        raise FloatingPointError('Direct query features exceed the fixed finite domain')
    return _freeze(z),DIRECT_FEATURE_NAMES,_hash({'rule':'PCA8-native16-sixgenes-edge24-twoRB-b24-v1',
        'columns':DIRECT_FEATURE_NAMES,'slot_policy':SLOT_POLICY,'H_transform':context.feature_identity,
        'stacked_helper_model':helper.model_identity,'stacked_helper_feature':helper.feature_identity,
        'stacked_helper_training_design':helper.training_design})


@dataclass(frozen=True)
class DirectConditionalAdapter:
    model: object

    def __post_init__(self):
        if not isinstance(self.model,DirectConditionalRidge):
            raise TypeError('Fitted concrete DirectConditionalRidge required')

    @property
    def identity(self):
        return self.model.identity

    def predict_query(self,image_context,request,observation):
        # The design is bound explicitly by for_design; this wrapper never
        # accepts an oracle count field or refits from observed target counts.
        raise TypeError('Bind a geometry with for_design before inference')

    def for_design(self,design,candidate_helper):
        _validate_helper(design,candidate_helper)
        model=self.model
        class BoundDirectConditional:
            identity=model.identity
            def predict_query(self,image_context,request,observation):
                z,names,feature_id=direct_features(design,request,observation,image_context,helper=candidate_helper)
                return float(model.predict_features(z[None,:],feature_names=names,feature_identity=feature_id)[0])
        return BoundDirectConditional()
