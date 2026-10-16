"""Same-input363-column conditional ridge under the candidate's actual law.

This is a matched control, not an unbiased estimator. Census loss is zero with
original weights; its deployment wrapper must return the observed known query.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
from types import MappingProxyType
import numpy as np

from ..query_sampling_v001.learning import InputAncestry
from .optimizer import _ro,_hash,_array_id,_plain,_freeze,validate_joint_solution
from .population import JointPopulation


@dataclass(frozen=True)
class JointDirectROI:
    population:JointPopulation
    solution:object
    Z:np.ndarray
    target_T:float
    feature_names:tuple
    feature_identity:str
    input_ancestry:tuple
    role:str='fitting'

    def __post_init__(self):
        validate_joint_solution(self.population,self.solution)
        Z=_ro(self.Z)
        if Z.shape!=(self.population.n_states,363) or not np.isfinite(Z).all() or not np.all(Z[:,0]==1):raise ValueError('Finite363column features with explicit intercept required')
        if len(self.feature_names)!=363 or len(set(self.feature_names))!=363 or not self.feature_identity:raise ValueError('Fixed named direct schema required')
        if not np.isfinite(self.target_T) or self.target_T<0 or self.role!='fitting':raise ValueError('Fitting-only nonnegative captured-query target required')
        ancestry=tuple(self.input_ancestry)
        if (not ancestry or any(not isinstance(x,InputAncestry) or x.source_group!=self.population.source_group for x in ancestry)
                or {x.modality for x in ancestry}!={'h_only','training_truth'}):raise ValueError('Explicit same-source H/count fitting ancestry required')
        object.__setattr__(self,'Z',Z);object.__setattr__(self,'feature_names',tuple(self.feature_names));object.__setattr__(self,'input_ancestry',ancestry)


@dataclass(frozen=True)
class JointDirectModel:
    mean:np.ndarray
    scale:np.ndarray
    coefficients:np.ndarray
    feature_names:tuple
    feature_identity:str
    metadata:dict
    identity:str=''

    def __post_init__(self):
        for name in ('mean','scale','coefficients'):
            array=_ro(getattr(self,name))
            if array.shape!=(363,) or not np.isfinite(array).all():raise ValueError('Finite direct model shape required')
            object.__setattr__(self,name,array)
        if np.any(self.scale<=0) or self.mean[0]!=0 or self.scale[0]!=1:raise ValueError('Positive training scales and unscaled intercept required')
        if len(self.feature_names)!=363 or len(set(self.feature_names))!=363 or not isinstance(self.feature_identity,str) or not self.feature_identity:raise ValueError('Fixed direct feature schema required')
        object.__setattr__(self,'feature_names',tuple(self.feature_names));object.__setattr__(self,'metadata',_freeze(_plain(self.metadata)))
        payload={'arrays':{k:_array_id(getattr(self,k)) for k in ('mean','scale','coefficients')},
            'feature_names':self.feature_names,'feature_identity':self.feature_identity,'metadata':self.metadata}
        identity=_hash(payload)
        if self.identity and self.identity!=identity:raise ValueError('Direct model identity changed')
        object.__setattr__(self,'identity',identity)

    def predict_features(self,Z,*,feature_identity):
        if feature_identity!=self.feature_identity:raise ValueError('Direct feature contract differs')
        if np.iscomplexobj(Z):raise ValueError('Real direct features required')
        Z=np.asarray(Z,dtype=np.float64)
        if Z.shape[-1:]!=(363,) or not np.isfinite(Z).all() or not np.all(Z[...,0]==1):raise ValueError('Direct finite features/intercept required')
        return ((Z-self.mean)/self.scale)@self.coefficients

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        with (directory/'arrays.npz').open('xb') as f:np.savez(f,mean=self.mean,scale=self.scale,coefficients=self.coefficients)
        from hashlib import sha256
        data={'schema':'virtualst.joint_query_direct.v1','feature_names':self.feature_names,'feature_identity':self.feature_identity,
            'metadata':_plain(self.metadata),'identity':self.identity,'arrays_sha256':sha256((directory/'arrays.npz').read_bytes()).hexdigest()}
        (directory/'model.json').write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        return directory/'model.json',directory/'arrays.npz'


def fit_joint_direct_ridge(records,*,allowed_fit_sources,held_sources,evidence_kind='constructed'):
    started=perf_counter();records=tuple(records);allowed=tuple(allowed_fit_sources);held=tuple(held_sources)
    if evidence_kind not in ('constructed','scientific') or not records or len(set(allowed))!=len(allowed) or not allowed or set(allowed)&set(held):raise ValueError('Explicit disjoint nonempty direct fitting boundary required')
    if any(not isinstance(r,JointDirectROI) for r in records) or {r.population.source_group for r in records}!=set(allowed):raise ValueError('Every declared source must supply typed direct fitting rows')
    names=records[0].feature_names;identity=records[0].feature_identity
    if any((r.feature_names,r.feature_identity)!=(names,identity) for r in records):raise ValueError('Shared direct schema required')
    keys=[(r.population.source_group,r.population.query_id) for r in records]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate direct ROI is not another independent record')
    counts=Counter(r.population.source_group for r in records)
    weight={s:1/(len(allowed)*counts[s]) for s in allowed}
    mean=sum(weight[r.population.source_group]*(r.solution.p@r.Z) for r in records)
    minimum=np.minimum.reduce([r.Z.min(axis=0) for r in records]);maximum=np.maximum.reduce([r.Z.max(axis=0) for r in records])
    constant=minimum==maximum;mean[constant]=minimum[constant];mean[0]=0.
    variance=sum(weight[r.population.source_group]*(r.solution.p@((r.Z-mean)**2)) for r in records)
    scale=np.sqrt(variance);scale[(scale==0)|constant]=1.;scale[0]=1.
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():raise FloatingPointError('Direct scaler exceeded finite domain')
    gram=np.eye(363);gram[0,0]=0.;rhs=np.zeros(363);loss_mass=0.;n_rows=0
    for r in records:
        n_rows+=r.population.n_states
        if r.population.n_states==1:continue
        Z=(r.Z-mean)/scale;w=weight[r.population.source_group]*r.solution.p
        gram+=Z.T@(w[:,None]*Z);rhs+=r.target_T*(w@Z);loss_mass+=float(w.sum())
    if loss_mass==0:beta=np.zeros(363);residual=0.;closed=0
    else:
        beta=np.linalg.solve(gram,rhs);closed=1
        denominator=max(1.,float(np.linalg.norm(gram,np.inf)*np.linalg.norm(beta,np.inf)+np.linalg.norm(rhs,np.inf)))
        residual=float(np.linalg.norm(gram@beta-rhs,np.inf)/denominator)
        if not np.isfinite(beta).all() or not np.isfinite(residual) or residual>1e-8:raise ArithmeticError('Direct normal equation residual failed at fixedlambda1')
    metadata={'allowed_fit_sources':allowed,'held_sources':held,'evidence_kind':evidence_kind,
        'source_ROI_counts':dict(counts),'ROI_ids':keys,'law_identities':[r.solution.fingerprint for r in records],
        'input_ancestry':[[{'input_identity':a.input_id,'source_group':a.source_group,'modality':a.modality} for a in r.input_ancestry] for r in records],
        'lambda':1.,'intercept':'unscaled/unpenalized','census':'zero_loss_original_source_ROI_mass_scaler_all_rows',
        'stacking':'candidate moment/policy trained on same fittingROIs; not cross-fitted',
        'cost':{'fitting_objects':1,'learned_components':2,'closed_solves':closed,'optimizer_updates':0,
            'normal_relative_residual':residual,'state_rows':n_rows,'loss_mass':loss_mass,'seconds':perf_counter()-started},
        'prediction_scope':'feature-level ridge; query deployment must bypass active census with observedknownT'}
    return JointDirectModel(mean,scale,beta,names,identity,metadata)


def load_joint_direct_model(directory):
    from hashlib import sha256
    import zipfile
    directory=Path(directory);meta=directory/'model.json';path=directory/'arrays.npz'
    if meta.stat().st_size>4*1024**2 or path.stat().st_size>32768:raise ValueError('Direct snapshot exceeds finite cap')
    data=json.loads(meta.read_text(encoding='utf-8'))
    if data.pop('schema',None)!='virtualst.joint_query_direct.v1' or data.pop('arrays_sha256',None)!=sha256(path.read_bytes()).hexdigest():raise ValueError('Direct snapshot differs')
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist())!=3 or sum(x.file_size for x in archive.infolist())>32768:raise ValueError('Expanded direct snapshot exceeds finite cap')
    with np.load(path,allow_pickle=False,max_header_size=16384) as arrays:
        if set(arrays.files)!={'mean','scale','coefficients'}:raise ValueError('Unexpected direct snapshot array')
        return JointDirectModel(**data,**{k:arrays[k] for k in arrays.files})


def estimate_direct_joint_query(population,solution,request,observation,image_context,model):
    """Matched direct prediction with the same typed S and a known-census bypass."""
    from .inference import direct_features,estimate_joint_query,JointPrediction
    if not isinstance(model,JointDirectModel) or request.direct_model_identity!=model.identity:
        raise ValueError('The exact direct model must be bound before acquiring RNA')
    z,names,identity=direct_features(population,solution,request,observation,image_context)
    if names!=model.feature_names:raise ValueError('Matched direct columns differ from fitted schema')
    if population.n_states==1:return estimate_joint_query(population,solution,request,observation)
    value=float(model.predict_features(z,feature_identity=identity))
    if not np.isfinite(value):raise FloatingPointError('Direct prediction exceeds finite domain')
    return JointPrediction(True,value,'same_input363_conditional_direct',population.query_id,population.source_group,
        population.fingerprint,solution.fingerprint,request.fingerprint,request.endpoint_ids,
        population.endpoint_budget,6*population.endpoint_budget,False,str(solution.certificate['status']))
