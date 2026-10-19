"""Native H-only full-slide observations, separate count supervision and finite recipes."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import ast
import json
import math
from pathlib import Path
import time
import torch
from virtualst.native_query_v001.contracts import NativeHOnlyBatch, NativeTrainingCase, canonical, identity
from virtualst.native_query_v001.encoder import NativeImageEncoder, _digest

SOURCE_NAMES = {'__init__.py','contracts.py','geometry.py','observations.py',
    'preprocessing.py','operator.py','solver.py','model.py','training.py','persistence.py'}
SCHEMA = 'virtualst.native_response.v002'

def checked_ids(values, name, *, empty=False):
    if type(values) not in (tuple,list) or any(type(x) is not str or not x or len(x)>512 for x in values):
        raise ValueError('Ordered plain '+name+' IDs required')
    if (not values and not empty) or len(set(values)) != len(values):
        raise ValueError('Nonempty unique '+name+' IDs required')
    return tuple(values)

def plain(value):
    return json.loads(canonical(value))

def deadline_check(deadline):
    if type(deadline) not in (int,float) or math.isnan(deadline):
        raise ValueError('Numeric cooperative deadline required')
    if time.monotonic() >= deadline: raise TimeoutError('Native response cooperative deadline')

def tensor_identity(value):
    return dict(dtype=str(value.dtype).removeprefix('torch.'),shape=list(value.shape),sha256=_digest(value))

@dataclass(frozen=True)
class ResponseConfig:
    rank: int=2
    morphotypes: int=3
    fixed_channels: int=4
    learned_channels: int=4
    width: int=16
    seed: int=41
    radius: float=2.5
    max_edges: int=100000
    axis_steps: int=4
    inventory_steps: int=4
    axis_ridge: float=.1
    lambda_min: float=.001
    lambda_max: float=10.
    gamma_min: float=.001
    gamma_max: float=10.
    weight_min: float=.1
    weight_max: float=10.
    mode: str='inverse'
    solver_iterations: int=64
    solver_rtol: float=1e-9
    solver_atol: float=1e-10

    def __post_init__(self):
        for name in ('rank','morphotypes','fixed_channels','learned_channels','width',
                'max_edges','axis_steps','inventory_steps','solver_iterations'):
            v=getattr(self,name)
            if type(v) is not int or not 1<=v<=1000000: raise ValueError('Positive bounded '+name+' required')
        if type(self.seed) is not int or not 0<=self.seed<2**63: raise ValueError('Explicit bounded seed required')
        for name in ('radius','axis_ridge','lambda_min','lambda_max','gamma_min','gamma_max',
                'weight_min','weight_max','solver_rtol','solver_atol'):
            v=getattr(self,name)
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0:
                raise ValueError('Finite positive '+name+' required')
        if any(getattr(self,a)>=getattr(self,b) for a,b in
                (('lambda_min','lambda_max'),('gamma_min','gamma_max'),('weight_min','weight_max'))):
            raise ValueError('Strict positive numeric bounds required')
        if self.mode not in ('inverse','direct','eco'): raise ValueError('Closed response mode required')
        if self.rank>256 or self.morphotypes>64 or self.fixed_channels+self.learned_channels>256:
            raise ValueError('Explicit finite response dimensions exceeded')

@dataclass(frozen=True)
class ResponseFitConfig:
    warmup_steps: int=2
    initializer_steps: int=2
    joint_steps: int=2
    learning_rate: float=.01
    weight_decay: float=0.
    seconds: float=90.

    def __post_init__(self):
        for name in ('warmup_steps','initializer_steps','joint_steps'):
            if type(getattr(self,name)) is not int or not 0<=getattr(self,name)<=100000:
                raise ValueError('Finite nonnegative stage steps required')
        if self.warmup_steps+self.joint_steps<1: raise ValueError('At least one neural step required')
        for name in ('learning_rate','seconds'):
            if type(getattr(self,name)) not in (int,float) or not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError('Finite positive learning rate/time required')
        if type(self.weight_decay) not in (int,float) or not math.isfinite(self.weight_decay) or self.weight_decay<0:
            raise ValueError('Finite nonnegative weight decay required')

@dataclass(frozen=True)
class ResponseFitResult:
    model: object | None
    report: dict
    checkpoint: object | None=None

class NativeResponseSlide:
    def __init__(self,image,centers_xy,component_ids,*,source_id=None,
            reported_patient_id=None,alias_ids=(),coordinate_recipe='pitch_normalized_image_v001'):
        if type(image) is not NativeHOnlyBatch: raise TypeError('Exact H-only batch required')
        image.validate(); n=image.n_supports
        if (type(centers_xy) is not torch.Tensor or centers_xy.dtype!=torch.float64
                or centers_xy.device.type!='cpu' or tuple(centers_xy.shape)!=(n,2)
                or centers_xy.requires_grad or not bool(torch.isfinite(centers_xy).all())):
            raise ValueError('Finite fixed CPU64 global centers[N,2] required')
        if type(component_ids) not in (tuple,list) or len(component_ids)!=n or any(
                type(x) is not str or not x or len(x)>512 for x in component_ids):
            raise ValueError('One declared component ID per original support required')
        for value in (source_id,reported_patient_id):
            if value is not None and (type(value) is not str or not value or value=='UNKNOWN'):
                raise ValueError('Unknown source/patient remains None')
        if coordinate_recipe!='pitch_normalized_image_v001':
            raise ValueError('Explicit supported pitch-normalized global image coordinates required')
        self.image=image; self._centers=centers_xy.clone().contiguous()
        self._components=tuple(component_ids); self.source_id=source_id
        self.reported_patient_id=reported_patient_id; self.alias_ids=checked_ids(alias_ids,'alias',empty=True)
        self.coordinate_recipe=coordinate_recipe; self._versions=self._input_versions()
        self._metadata=self._make_metadata()

    def _input_versions(self):
        return tuple((name,id(getattr(self.image,name)),getattr(self.image,name)._version)
            for name in ('local_views','context_views','native_weights','token_positions','geometry'))

    def _make_metadata(self):
        return dict(schema=SCHEMA+'.slide',case_id=self.case_id,model_patient_id=self.patient_id,
            reported_patient_id=self.reported_patient_id,source_id=self.source_id,
            patient_status='UNKNOWN' if self.reported_patient_id is None else 'DECLARED',
            source_status='UNKNOWN' if self.source_id is None else 'DECLARED',alias_ids=list(self.alias_ids),
            support_ids=list(self.support_ids),centers=tensor_identity(self._centers),
            component_ids=list(self._components),coordinate_recipe=self.coordinate_recipe,
            input_recipe_id=self.image.input_recipe_id,geometry_feature_names=list(self.image.geometry_feature_names),
            image={name:tensor_identity(getattr(self.image,name)) for name in
                ('local_views','context_views','native_weights','token_positions','geometry')})

    def validate(self):
        if self._versions!=self._input_versions(): raise ValueError('Original H-only slide tensor changed')
        self.image.validate()
        if self._make_metadata()!=self._metadata: raise ValueError('Full slide identity changed')
        return self

    @property
    def case_id(self): return self.image.case_id
    @property
    def patient_id(self): return self.image.patient_id
    @property
    def support_ids(self): return self.image.support_ids
    @property
    def centers_xy(self): return self._centers.clone()
    @property
    def component_ids(self): return self._components
    def metadata(self): self.validate(); return plain(self._metadata)
    @property
    def identity(self): return identity(self.metadata())

class ResponseTrainingCase:
    def __init__(self,slide,gene_ids,counts,observed):
        if type(slide) is not NativeResponseSlide: raise TypeError('Separate native H-only slide required')
        self.slide=slide; self.gene_ids=checked_ids(gene_ids,'gene')
        if type(counts) is not torch.Tensor or type(observed) is not torch.Tensor:
            raise TypeError('CPU tensor counts/mask required')
        self._counts=counts.detach().clone();self._observed=observed.detach().clone()
        if counts.requires_grad or observed.requires_grad: raise ValueError('Fixed count observations required')
        self.validate()
        self._count_identity=(tensor_identity(self._counts),tensor_identity(self._observed))

    def validate(self):
        self.slide.validate();native=self.as_native_case(_validating=True);native.validate()
        if not bool((self._counts[self._observed]==self._counts[self._observed].round()).all()):
            raise ValueError('Original observed captured integer counts required')
        if hasattr(self,'_count_identity') and self._count_identity!=(tensor_identity(self._counts),tensor_identity(self._observed)):
            raise ValueError('Original count/mask identity changed')
        return self

    def as_native_case(self,_validating=False):
        if not _validating: self.validate()
        return NativeTrainingCase(self.slide.image,self.gene_ids,self._counts.clone(),self._observed.clone())
    @property
    def counts(self): return self._counts.clone()
    @property
    def observed(self): return self._observed.clone()
    @property
    def case_id(self): return self.slide.case_id
    @property
    def patient_id(self): return self.slide.patient_id

def source_pins():
    package=Path(__file__).absolute().parent;root=package.parents[2]
    if {p.relative_to(package).as_posix() for p in package.rglob('*.py')}!=SOURCE_NAMES:
        raise ValueError('Exact complete TEN response sources required; no nested Python extras')
    pending=list(package.glob('*.py'));seen={}
    def enqueue(module):
        if not module or module.split('.')[0]!='virtualst': return
        parts=module.split('.')
        for i in range(1,len(parts)+1):
            p=root.joinpath('src',*parts[:i],'__init__.py')
            if p.is_file() and p not in seen:pending.append(p)
        p=root.joinpath('src',*parts).with_suffix('.py')
        if p.is_file() and p not in seen:pending.append(p)
    while pending:
        p=pending.pop()
        if p in seen:continue
        if p.is_symlink():raise ValueError('Plain source required')
        raw=p.read_bytes()
        if len(raw)>16*1024**2:raise ValueError('Source size bound')
        seen[p]=dict(bytes=len(raw),sha256=sha256(raw).hexdigest())
        parts=p.relative_to(root/'src').with_suffix('').parts[:-1]
        for node in ast.walk(ast.parse(raw,filename=str(p))):
            if isinstance(node,ast.Import):
                for alias in node.names:enqueue(alias.name)
            elif isinstance(node,ast.ImportFrom):
                module='.'.join((*parts[:len(parts)-node.level+1],*((node.module or '').split('.') if node.module else ()))) if node.level else node.module or ''
                enqueue(module)
                for alias in node.names:enqueue(module+'.'+alias.name)
        if len(seen)>160:raise ValueError('Source closure bound')
    return {p.relative_to(root).as_posix():seen[p] for p in sorted(seen)}
