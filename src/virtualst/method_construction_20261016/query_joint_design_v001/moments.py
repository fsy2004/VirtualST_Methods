"""Source-specific PSD contrast-second-moment regression, without real loaders.

The fitted object is Equation(4)-(5) of the frozen joint-design construction.
Only training ROIs contain full edge targets. Prediction accepts a distinct
H-only type and returns raw dimensionless contrast matrices, not target scales,
trace-normalized optimizer matrices, covariance-only laws or count distributions.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict,dataclass,field
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
import zipfile

import numpy as np

from ..query_sampling_v001.geometry import CompiledDesign
from ..query_sampling_v001.learning import InputAncestry
from .population import _verify_base

_SCHEMA='virtualst.query_joint_moments.v1'
_PSD_TOL=1e-10


def _plain(value):
    if isinstance(value,Mapping):
        return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_plain(v) for v in value]
    return value


def _freeze(value):
    if isinstance(value,Mapping):
        return MappingProxyType({k:_freeze(v) for k,v in value.items()})
    if isinstance(value,(list,tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _hash(value):
    return sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _array(value):
    a=np.ascontiguousarray(value,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _array_hash(value):
    a=np.ascontiguousarray(value,dtype=np.float64)
    return _hash({'shape':a.shape,'dtype':a.dtype.str,'bytes':sha256(a.tobytes()).hexdigest()})


def _text(value,name):
    if not isinstance(value,str) or not value or value!=value.strip():
        raise ValueError(name+' must be an exact nonempty identity')
    return value


def _ids(value,name,*,empty=False):
    if isinstance(value,(str,bytes)):
        raise ValueError(name+' must be an identity sequence')
    result=tuple(value)
    if (not empty and not result) or len(set(result))!=len(result):
        raise ValueError(name+' must be nonempty and unique')
    for item in result:
        _text(item,name)
    return result


def _real(value,name):
    if np.iscomplexobj(value):
        raise ValueError(name+' must be real')
    result=np.asarray(value,dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(name+' must be finite')
    return result


def _source_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True,eq=False,kw_only=True)
class MomentImageROI:
    geometry: CompiledDesign
    X: np.ndarray
    feature_names: tuple[str,...]
    feature_identity: str
    h_input_identity: str
    feature_contract: str = 'actual_52'

    def __post_init__(self):
        _verify_base(self.geometry)
        x=_real(self.X,'H edge descriptors');names=_ids(self.feature_names,'feature_names')
        if x.shape!=(self.geometry.n_edges,len(names)):
            raise ValueError('H must use each ORIGINAL actual edge once, not a padded missing-edge target')
        if self.feature_contract not in ('actual_52','constructed_tiny'):
            raise ValueError('Declare actual52 or explicitly constructed tiny feature contract')
        if (self.feature_contract=='actual_52' and len(names)!=52) or len(names)>52:
            raise ValueError('Actual H width is fixed52; tiny widths are constructed-only')
        for key in ('feature_identity','h_input_identity'):
            _text(getattr(self,key),key)
        object.__setattr__(self,'X',_array(x));object.__setattr__(self,'feature_names',names)

    @property
    def source_group(self):
        return self.geometry.source_group

    @property
    def roi_id(self):
        return self.geometry.query_id

    @property
    def fingerprint(self):
        return _hash({'geometry':self.geometry.fingerprint,'X':_array_hash(self.X),
            'features':self.feature_names,'feature_identity':self.feature_identity,
            'H_input':self.h_input_identity,'feature_contract':self.feature_contract})


@dataclass(frozen=True,eq=False,kw_only=True)
class MomentTrainingROI:
    image: MomentImageROI
    full_t: np.ndarray
    observed_edges: np.ndarray
    input_ancestry: tuple[InputAncestry,...]
    role: str = 'fitting'

    def __post_init__(self):
        if not isinstance(self.image,MomentImageROI) or self.role!='fitting':
            raise ValueError('Typed fitting H/ROI required; held truth is forbidden')
        n=self.image.geometry.n_edges
        if not n:
            raise ValueError('Edge-empty query is explicitly unavailable, never a fake zero training label')
        target=_real(self.full_t,'full fitting edge targets');mask=np.asarray(self.observed_edges)
        if target.shape!=(n,) or np.any(target<0):
            raise ValueError('Full targets must be the nonnegative ORIGINAL actual-edge population')
        if mask.dtype!=bool or mask.shape!=(n,) or not mask.all():
            raise ValueError('Missing actual-edge targets cannot be zero padded or removed')
        ancestry=tuple(self.input_ancestry)
        if not ancestry or any(not isinstance(a,InputAncestry) or a.source_group!=self.image.source_group for a in ancestry):
            raise ValueError('Typed same-fitting-source ancestry required')
        if {a.modality for a in ancestry}!={'h_only','training_truth'} or len({a.input_id for a in ancestry})!=len(ancestry):
            raise ValueError('Unique declared fitting H and training-truth inputs required')
        if self.image.h_input_identity not in {a.input_id for a in ancestry if a.modality=='h_only'}:
            raise ValueError('The actual H input identity must appear in fitting ancestry')
        object.__setattr__(self,'full_t',_array(target));object.__setattr__(self,'input_ancestry',ancestry)
        object.__setattr__(self,'observed_edges',np.frombuffer(mask.tobytes(),dtype=bool))

    @property
    def source_group(self):
        return self.image.source_group

    @property
    def roi_id(self):
        return self.image.roi_id


@dataclass(frozen=True)
class MomentFitOptions:
    max_steps: int = 2000
    max_seconds: float = 60.
    max_halvings: int = 40
    relative_gap_tolerance: float = 1e-6
    lambda_m: float = 1.

    def __post_init__(self):
        if type(self.max_steps) is not int or not 0<=self.max_steps<=2000:
            raise ValueError('At most2000 accepted projected steps; no extension')
        if type(self.max_halvings) is not int or not 0<=self.max_halvings<=40:
            raise ValueError('At most40 backtracking halvings')
        if isinstance(self.max_seconds,bool) or not np.isfinite(self.max_seconds) or not 0<=self.max_seconds<=60:
            raise ValueError('At most60 seconds per source; no extension')
        if self.relative_gap_tolerance!=1e-6 or self.lambda_m!=1.:
            raise ValueError('Fixed lambda1 and relative gap tolerance1e-6')


def _operators(image):
    n,d=image.X.shape
    if n==0:
        return np.empty((0,d)),np.empty((0,0)),np.empty((0,0)),np.empty((0,0))
    with np.errstate(over='raise',invalid='raise'):
        P=np.eye(n)-np.ones((n,n))/n
        Z=image.X-image.X.mean(axis=0,keepdims=True)
        diagonal=1.+np.sum(image.X*image.X,axis=1)/d
        L=np.zeros((n,len(image.geometry.support_ids)))
        for e,(i,j) in enumerate(image.geometry.edges):
            L[e,[int(i),int(j)]]=1/np.sqrt(2.)
        Knu=(P*diagonal[None,:])@P
        Komega=(P@L)@(P@L).T
    return Z,Knu,Komega,P


def _center_target(target):
    magnitude=float(np.max(np.abs(target)))
    mean=magnitude*float(np.mean(target/magnitude)) if magnitude else 0.
    centered=target-mean
    if not np.isfinite(centered).all():
        raise ValueError('Fitting contrast exceeds finite scale')
    return centered


def _source_scale(rois):
    centered=[_center_target(r.full_t) for r in rois]
    magnitude=max(float(np.max(np.abs(t))) for t in centered)
    if magnitude==0:
        return 1.,True,centered
    normalized=float(np.mean([float((t/magnitude)@(t/magnitude))/max(1,len(t)-1) for t in centered]))
    scale=magnitude*np.sqrt(normalized)
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Training-only source scale is not numerically representable')
    return float(scale),False,centered


def _prepare(rois,source_scale):
    if not np.isfinite(source_scale) or source_scale<=0:
        raise ValueError('A positive finite training source scale is required')
    prepared=[];lipschitz=2.
    for roi in rois:
        Z,Knu,Komega,P=_operators(roi.image)
        y=_center_target(roi.full_t)/source_scale
        target=np.outer(y,y)
        weight=1./(len(rois)*max(1,(len(y)-1)**2))
        with np.errstate(over='raise',invalid='raise'):
            gram=Z.T@Z
            map_norm=.5*(float(np.sum(Z*Z))**2+float(np.sum(gram*gram)))
            map_norm+=float(np.sum(Knu*Knu)+np.sum(Komega*Komega))
            lipschitz+=2*weight*map_norm
        prepared.append((Z,Knu,Komega,target,weight))
    if not np.isfinite(lipschitz):
        raise ValueError('Moment fitting Lipschitz bound exceeds finite domain')
    return prepared,float(lipschitz)


def _objective_gradient(prepared,Gamma,nu,omega):
    with np.errstate(over='raise',invalid='raise'):
        loss=float(np.sum(Gamma*Gamma)+nu*nu+omega*omega)
        gGamma=2*Gamma.copy();gnu=2*nu;gomega=2*omega
        for Z,Knu,Komega,target,weight in prepared:
            E=Z@Gamma@Z.T+nu*Knu+omega*Komega-target
            loss+=weight*float(np.sum(E*E))
            gGamma+=2*weight*(Z.T@E@Z)
            gnu+=2*weight*float(np.sum(E*Knu));gomega+=2*weight*float(np.sum(E*Komega))
    gGamma=(gGamma+gGamma.T)/2
    if not np.isfinite(loss) or not np.isfinite(gGamma).all() or not np.isfinite([gnu,gomega]).all():
        raise ValueError('Moment objective or gradient exceeds finite numerical domain')
    return float(loss),(gGamma,float(gnu),float(gomega))


def moment_objective_and_gradient(rois,Gamma,nu,omega,*,source_scale):
    """Unconstrained analytic gradient on symmetric coordinates for proof tests."""
    rois=tuple(rois)
    if not rois or any(not isinstance(r,MomentTrainingROI) for r in rois) or len({r.source_group for r in rois})!=1:
        raise ValueError('One nonempty source-specific typed fitting population required')
    d=rois[0].image.X.shape[1];matrix=_real(Gamma,'Gamma')
    if matrix.shape!=(d,d) or not np.allclose(matrix,matrix.T,rtol=0,atol=1e-12):
        raise ValueError('Gamma must be a finite symmetric feature-coordinate matrix')
    if not np.isfinite([nu,omega]).all():
        raise ValueError('Finite scalar parameters required')
    prepared,_=_prepare(rois,source_scale)
    loss,g=_objective_gradient(prepared,matrix,float(nu),float(omega))
    return loss,(_array(g[0]),g[1],g[2])


def _norm2(point):
    return float(np.sum(point[0]*point[0])+point[1]*point[1]+point[2]*point[2])


def _inner(first,second):
    return float(np.sum(first[0]*second[0])+first[1]*second[1]+first[2]*second[2])


def _subtract(first,second):
    return first[0]-second[0],first[1]-second[1],first[2]-second[2]


def _project(point):
    values,vectors=np.linalg.eigh((point[0]+point[0].T)/2)
    Gamma=(vectors*np.maximum(values,0.))@vectors.T
    return (Gamma+Gamma.T)/2,max(0.,float(point[1])),max(0.,float(point[2]))


@dataclass(frozen=True,eq=False,kw_only=True)
class SourceMomentModel:
    source_group: str
    Gamma: np.ndarray
    nu: float
    omega: float
    sigma: float
    zero_contrast: bool
    feature_names: tuple[str,...]
    feature_identity: str
    feature_contract: str
    input_ancestry: tuple[InputAncestry,...]
    fitting_records: tuple
    fit_info: Mapping
    implementation_sha256: str

    def __post_init__(self):
        _text(self.source_group,'source_group');_text(self.feature_identity,'feature_identity')
        names=_ids(self.feature_names,'feature_names');Gamma=_real(self.Gamma,'Gamma')
        if Gamma.shape!=(len(names),len(names)) or not np.allclose(Gamma,Gamma.T,atol=1e-12,rtol=0):
            raise ValueError('Gamma shape/symmetry mismatch')
        minimum=float(np.linalg.eigvalsh(Gamma)[0])
        if minimum < -_PSD_TOL*max(1.,float(np.max(np.abs(Gamma)))) or not np.isfinite([self.nu,self.omega,self.sigma]).all() or min(self.nu,self.omega)<0 or self.sigma<=0:
            raise ValueError('Moment parameters must be PSD/nonnegative with positive source scale')
        if type(self.zero_contrast) is not bool or (self.zero_contrast and (np.any(Gamma!=0) or self.nu!=0 or self.omega!=0 or self.sigma!=1)):
            raise ValueError('Zero-contrast source must record exact zero parameters and unit fallback scale')
        if self.feature_contract not in ('actual_52','constructed_tiny') or (self.feature_contract=='actual_52' and len(names)!=52):
            raise ValueError('Fitted feature contract mismatch')
        ancestry=tuple(self.input_ancestry)
        if not ancestry or any(not isinstance(a,InputAncestry) or a.source_group!=self.source_group for a in ancestry):
            raise ValueError('Source model needs exact typed fitting ancestry')
        if {a.modality for a in ancestry}!={'h_only','training_truth'}:
            raise ValueError('Source model requires H and training truth provenance')
        info=dict(self.fit_info)
        if (info.get('status') not in ('converged','zero_contrast_source','max_steps','time_limit','backtracking_exhausted')
                or not 0<=info.get('accepted_steps',-1)<=2000
                or any(not np.isfinite(info.get(k,np.nan)) or info[k]<0 for k in ('loss','gap_bound','relative_gap','elapsed_seconds'))):
            raise ValueError('Explicit valid finite fitting status/certificate/cost required')
        if info['relative_gap']!=info['gap_bound']/max(1.,abs(info['loss'])):
            raise ValueError('Relative fitting certificate mismatch')
        if not self.fitting_records or any(r['source_group']!=self.source_group for r in self.fitting_records):
            raise ValueError('Original variable-geometry fitting records required')
        object.__setattr__(self,'Gamma',_array(Gamma));object.__setattr__(self,'feature_names',names)
        object.__setattr__(self,'input_ancestry',ancestry);object.__setattr__(self,'fitting_records',_freeze(self.fitting_records))
        object.__setattr__(self,'fit_info',_freeze(info))

    def metadata(self):
        return {'source_group':self.source_group,'nu':self.nu,'omega':self.omega,'sigma':self.sigma,
            'zero_contrast':self.zero_contrast,'feature_names':self.feature_names,'feature_identity':self.feature_identity,
            'feature_contract':self.feature_contract,'input_ancestry':[asdict(a) for a in self.input_ancestry],
            'fitting_records':self.fitting_records,'fit_info':self.fit_info,'implementation_sha256':self.implementation_sha256,
            'Gamma_hash':_array_hash(self.Gamma)}

    @property
    def identity(self):
        return _hash(self.metadata())


@dataclass(frozen=True,eq=False,kw_only=True)
class MomentState:
    models: Mapping[str,SourceMomentModel]
    allowed_fit_sources: tuple[str,...]
    held_sources: tuple[str,...]
    evidence_kind: str
    options: MomentFitOptions
    total_seconds: float

    def __post_init__(self):
        allowed=_ids(self.allowed_fit_sources,'allowed_fit_sources');held=_ids(self.held_sources,'held_sources',empty=True)
        models=dict(self.models)
        if set(allowed)&set(held) or set(models)!=set(allowed) or any(not isinstance(m,SourceMomentModel) or m.source_group!=s for s,m in models.items()):
            raise ValueError('One fitted model for EVERY declared source, disjoint from held sources, required')
        if self.evidence_kind not in ('constructed','scientific') or not isinstance(self.options,MomentFitOptions) or not np.isfinite(self.total_seconds) or self.total_seconds<0:
            raise ValueError('Explicit evidence/options/cost required')
        first=next(iter(models.values()))
        if any((m.feature_names,m.feature_identity,m.feature_contract)!=(first.feature_names,first.feature_identity,first.feature_contract) for m in models.values()):
            raise ValueError('All source models must use one exact H feature contract')
        if self.evidence_kind=='scientific' and (first.feature_contract!='actual_52' or self.options!=MomentFitOptions()):
            raise ValueError('Actual fitting fixes52 features and the full prescribed finite defaults')
        object.__setattr__(self,'models',MappingProxyType(dict(sorted(models.items()))))
        object.__setattr__(self,'allowed_fit_sources',allowed);object.__setattr__(self,'held_sources',held)

    @property
    def cost(self):
        return {'fitting_objects':len(self.models),'learned_components':2*len(self.models),
            'component_definition':'one training-source scale and one PSD/scalar moment regressor per source',
            'scientific_fitting_objects':len(self.models) if self.evidence_kind=='scientific' else 0,
            'accepted_projected_steps':sum(m.fit_info['accepted_steps'] for m in self.models.values()),
            'trial_steps':sum(m.fit_info['trial_steps'] for m in self.models.values()),
            'optimizer_type':'projected_gradient_majorization; not AdamW/FW','total_seconds':self.total_seconds}

    def metadata(self):
        return {'schema':_SCHEMA,'allowed_fit_sources':self.allowed_fit_sources,'held_sources':self.held_sources,
            'evidence_kind':self.evidence_kind,'options':asdict(self.options),'total_seconds':self.total_seconds,
            'models':[model.metadata() for model in self.models.values()]}

    @property
    def identity(self):
        return _hash(self.metadata())

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        arrays=directory/'moments.npz'
        with arrays.open('xb') as stream:
            np.savez(stream,**{f'Gamma_{i}':m.Gamma for i,m in enumerate(self.models.values())})
        record=self.metadata();record.update(identity=self.identity,arrays_sha256=sha256(arrays.read_bytes()).hexdigest())
        record['metadata_hash']=_hash(record)
        path=directory/'model.json'
        with path.open('x',encoding='utf-8') as stream:
            json.dump(_plain(record),stream,sort_keys=True,allow_nan=False)
        loaded=load_moment_state(directory)
        if loaded.identity!=self.identity:
            raise RuntimeError('Moment persistence changed the actual fitted state')
        return path


def _fit_source(rois,options,evidence_kind):
    started=perf_counter();d=len(rois[0].image.feature_names)
    sigma,zero,contrasts=_source_scale(rois)
    point=(np.zeros((d,d)),0.,0.);trials=rejected=eigen=fg=accepted=0;trace=[]
    if zero:
        loss=gap=relative=0.;status='zero_contrast_source';Lbound=2.
    else:
        prepared,Lbound=_prepare(rois,sigma)
        loss,gradient=_objective_gradient(prepared,*point);fg+=1
        gap=_norm2(gradient)/4.;relative=gap/max(1.,abs(loss));step=1./Lbound
        status='max_steps'
        while True:
            if relative<=options.relative_gap_tolerance:
                status='converged';break
            if accepted>=options.max_steps:
                status='max_steps';break
            if perf_counter()-started>=options.max_seconds:
                status='time_limit';break
            trial_step=min(2.*step,.5);found=False
            for h in range(options.max_halvings+1):
                if perf_counter()-started>=options.max_seconds:
                    status='time_limit';break
                trial=_project((point[0]-trial_step*gradient[0],point[1]-trial_step*gradient[1],point[2]-trial_step*gradient[2]))
                eigen+=1;trials+=1
                trial_loss,trial_gradient=_objective_gradient(prepared,*trial);fg+=1
                if perf_counter()-started>=options.max_seconds:
                    status='time_limit';break
                delta=_subtract(trial,point)
                bound=loss+_inner(gradient,delta)+_norm2(delta)/(2*trial_step)
                slack=1e-12*max(1.,abs(loss),abs(bound))
                if trial_loss<=bound+slack and trial_loss<=loss+slack:
                    L=1./trial_step
                    v=(trial_gradient[0]-gradient[0]+L*(point[0]-trial[0]),
                       trial_gradient[1]-gradient[1]+L*(point[1]-trial[1]),
                       trial_gradient[2]-gradient[2]+L*(point[2]-trial[2]))
                    point,loss,gradient=trial,trial_loss,trial_gradient
                    gap=_norm2(v)/4.;relative=gap/max(1.,abs(loss));accepted+=1;step=trial_step
                    trace.append((accepted,loss,gap,step));found=True;break
                rejected+=1;trial_step*=.5
            if not found:
                if status!='time_limit':
                    status='backtracking_exhausted'
                break
    records=tuple({'source_group':r.source_group,'roi_id':r.roi_id,'geometry_fingerprint':r.image.geometry.fingerprint,
        'actual_edge_ids':r.image.geometry.edge_ids,'n_edges':len(r.full_t),'H_fingerprint':r.image.fingerprint,
        'truth_hash':_array_hash(r.full_t),'risk_weight':1./len(rois)} for r in rois)
    ancestry={a.input_id:a for r in rois for a in r.input_ancestry}
    return SourceMomentModel(source_group=rois[0].source_group,Gamma=point[0],nu=point[1],omega=point[2],
        sigma=sigma,zero_contrast=zero,feature_names=rois[0].image.feature_names,
        feature_identity=rois[0].image.feature_identity,feature_contract=rois[0].image.feature_contract,
        input_ancestry=tuple(ancestry[k] for k in sorted(ancestry)),fitting_records=records,
        fit_info={'status':status,'accepted_steps':accepted,'trial_steps':trials,'rejected_trials':rejected,
            'eigendecompositions':eigen,'objective_gradient_evaluations':fg,'loss':loss,'gap_bound':gap,'relative_gap':relative,
            'initial_safe_Lipschitz_bound':Lbound,'elapsed_seconds':perf_counter()-started,'trace':trace,
            'time_boundary':'source preparation/trials, checked between finite native operations; state total also charges final validation',
            'source_scale_definition':'mean_ROI ||P t||²/max(1,N-1); sigma1 only for exactlyzero contrast',
            'gap_boundary':'floating-point projected-gradient normal-cone residual bound, not interval-certified arithmetic'},
        implementation_sha256=_source_hash())


def fit_moment_shapes(rois,*,allowed_fit_sources,held_sources,evidence_kind,options=None):
    started=perf_counter();options=MomentFitOptions() if options is None else options
    if not isinstance(options,MomentFitOptions):
        raise TypeError('Typed finite fitting options required')
    allowed=_ids(allowed_fit_sources,'allowed_fit_sources');held=_ids(held_sources,'held_sources',empty=True)
    rois=tuple(rois)
    if evidence_kind not in ('constructed','scientific') or not rois or any(not isinstance(r,MomentTrainingROI) for r in rois):
        raise ValueError('Explicit evidence kind and typed complete fitting ROIs required')
    if set(allowed)&set(held) or {r.source_group for r in rois}!=set(allowed) or any(r.source_group in held for r in rois):
        raise ValueError('Every declared fitting source must be present and separated from held RNA')
    if len({r.roi_id for r in rois})!=len(rois):
        raise ValueError('Fitting ROI identities must be globally unique')
    first=rois[0].image;ancestry={}
    for roi in rois:
        if (roi.image.feature_names,roi.image.feature_identity,roi.image.feature_contract)!=(first.feature_names,first.feature_identity,first.feature_contract):
            raise ValueError('Every source uses the identical frozen H compiler/scaler')
        for a in roi.input_ancestry:
            if a.source_group not in allowed or a.source_group in held or (a.input_id in ancestry and ancestry[a.input_id]!=a):
                raise ValueError('Held or inconsistent fitting ancestry is forbidden')
            ancestry[a.input_id]=a
    if evidence_kind=='scientific' and (first.feature_contract!='actual_52' or options!=MomentFitOptions()):
        raise ValueError('Actual fitting uses52 H features and prescribed finite defaults')
    models={s:_fit_source(tuple(sorted((r for r in rois if r.source_group==s),key=lambda r:r.roi_id)),options,evidence_kind) for s in sorted(allowed)}
    return MomentState(models=models,allowed_fit_sources=allowed,held_sources=held,evidence_kind=evidence_kind,
        options=options,total_seconds=perf_counter()-started)


def predict_moment_shapes(state,image,*,diagonal_control=False):
    """No t argument: diagonalize UNPROJECTED(4) before P for the matched control."""
    if not isinstance(state,MomentState) or not isinstance(image,MomentImageROI) or type(diagonal_control) is not bool:
        raise TypeError('Fitted state and distinct H-only ROI required for prediction')
    first=next(iter(state.models.values()))
    if (image.feature_names,image.feature_identity,image.feature_contract)!=(first.feature_names,first.feature_identity,first.feature_contract):
        raise ValueError('Prediction H compiler/scaler differs from fitting identity')
    Z,Knu,Komega,P=_operators(image)
    output={}
    for source,model in state.models.items():
        if not image.geometry.n_edges:
            M=np.empty((0,0))
        elif diagonal_control:
            diagonal=np.einsum('ni,ij,nj->n',image.X,model.Gamma,image.X)
            diagonal+=model.nu*(1+np.sum(image.X*image.X,axis=1)/image.X.shape[1])+model.omega
            M=(P*diagonal[None,:])@P
        else:
            M=Z@model.Gamma@Z.T+model.nu*Knu+model.omega*Komega
        M=(M+M.T)/2
        if not np.isfinite(M).all():
            raise ValueError('Predicted moment exceeds finite numerical domain')
        output[source]=_array(M)
    return MappingProxyType(output)


def load_moment_state(directory):
    directory=Path(directory);path=directory/'model.json';arrays=directory/'moments.npz'
    if path.stat().st_size>4*1024**2 or arrays.stat().st_size>8*1024**2:
        raise ValueError('Moment artifact exceeds bounded source/parameter allocation')
    record=json.loads(path.read_text(encoding='utf-8'))
    if record.pop('metadata_hash',None)!=_hash(record) or record.get('schema')!=_SCHEMA:
        raise ValueError('Moment metadata integrity/schema failure')
    identity=record.pop('identity');digest=record.pop('arrays_sha256');record.pop('schema')
    if sha256(arrays.read_bytes()).hexdigest()!=digest:
        raise ValueError('Moment arrays byte integrity failure')
    if not 1<=len(record['models'])<=64:
        raise ValueError('Bounded nonempty source models required')
    expected={f'Gamma_{i}' for i in range(len(record['models']))}
    with zipfile.ZipFile(arrays) as archive:
        info=archive.infolist()
        if len(info)!=len(expected) or {x.filename for x in info}!={k+'.npy' for k in expected} or sum(x.file_size for x in info)>8*1024**2:
            raise ValueError('Moment archive members/allocation mismatch')
    models={}
    with np.load(arrays,allow_pickle=False,max_header_size=16384) as saved:
        for i,metadata in enumerate(record['models']):
            metadata=dict(metadata);Gamma=saved[f'Gamma_{i}'];expected_hash=metadata.pop('Gamma_hash')
            if Gamma.dtype!=np.float64 or Gamma.shape!=(len(metadata['feature_names']),)*2 or Gamma.size>52**2 or _array_hash(Gamma)!=expected_hash:
                raise ValueError('Moment Gamma content/dtype/shape mismatch')
            if metadata['implementation_sha256']!=_source_hash():
                raise ValueError('Moment implementation source hash changed')
            metadata['input_ancestry']=tuple(InputAncestry(**a) for a in metadata['input_ancestry'])
            model=SourceMomentModel(Gamma=Gamma,**metadata)
            if model.source_group in models:
                raise ValueError('Duplicate source model')
            models[model.source_group]=model
    record['options']=MomentFitOptions(**record['options']);record['models']=models
    state=MomentState(**record)
    if state.identity!=identity:
        raise ValueError('Moment state identity changed on reload')
    return state
