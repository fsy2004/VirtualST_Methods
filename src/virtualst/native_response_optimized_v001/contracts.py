"""Shared contracts for the owned residual-native source/capsule route."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import torch

SCHEMA='virtualst.native_response_optimized.h_only.v001'
IMAGE_RECIPE='OWN_SHARED_FROZEN_PREFIX_DISTINCT_ROLE_TAILS_v001'
ARMS=('optimized_inverse','full_F_native_direct','same_B_native_direct','independent_residual_eco')

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()

def stable_id(value): return sha256(canonical(value)).hexdigest()

def tensor_record(value):
    if type(value) not in (torch.Tensor,torch.nn.Parameter): raise TypeError('Owned tensor/parameter required')
    v=value.detach().cpu().contiguous()
    return dict(dtype=str(v.dtype).removeprefix('torch.'),shape=list(v.shape),sha256=sha256(v.numpy().tobytes()).hexdigest())

def file_record(path):
    p=Path(path); h=sha256(); size=0
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''): h.update(b);size+=len(b)
    return dict(path=str(p.resolve()),bytes=size,sha256=h.hexdigest())

def checked_ids(values,name='axis'):
    values=tuple(values)
    if not values or any(type(v) is not str or not v or len(v)>512 for v in values) or len(set(values))!=len(values):
        raise ValueError('Unique bounded nonempty '+name+' IDs required')
    return values

def check_deadline(deadline):
    if type(deadline) not in (int,float) or math.isnan(deadline): raise ValueError('Explicit deadline required')
    if time.monotonic()>=deadline: raise TimeoutError('Optimized native deadline')

class IncompleteFit(RuntimeError):
    def __init__(self,reason,receipt=None):
        super().__init__(reason); self.receipt=receipt or {};self.reason=reason

@dataclass(frozen=True)
class Limits:
    row_block:int=4
    gene_block:int=32
    max_supports:int=100000
    max_genes:int=100000
    max_edges:int=1000000
    max_candidates:int=10000000
    max_view_bytes:int=134217728
    max_array_bytes:int=1073741824
    max_artifact_bytes:int=2147483648
    max_store_bytes:int=34359738368
    max_assay_leaf_cache_bytes:int=8388608
    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in asdict(self).values()): raise ValueError('Positive integer limits required')
        if self.max_assay_leaf_cache_bytes>8388608: raise ValueError('Assay leaf cache limit cannot exceed 8MiB per reader')
    def to_dict(self):return asdict(self)

@dataclass(frozen=True)
class FitConfig:
    panel_size:int=128
    rank:int=2
    morphotypes:int=3
    fixed_channels:int=4
    learned_channels:int=4
    width:int=16
    inventory_steps:int=2
    axis_steps:int=2
    warm_steps:int=2
    initializer_steps:int=2
    joint_steps:int=2
    seed:int=41
    axis_ridge:float=.1
    radius:float=1.6
    learning_rate:float=.001
    frame_learning_rate:float=.001
    operator_learning_rate:float=.001
    weight_decay:float=0.
    pcg_iterations:int=100
    pcg_rtol:float=1e-8
    pcg_atol:float=1e-10
    def __post_init__(self):
        ints=('panel_size','rank','morphotypes','fixed_channels','learned_channels','width','inventory_steps','axis_steps','pcg_iterations')
        if any(type(getattr(self,k)) is not int or getattr(self,k)<1 for k in ints):raise ValueError('Positive integer model dimensions/iterations required')
        if self.rank>self.panel_size:raise ValueError('Rank cannot exceed gene panel')
        if type(self.seed) is not int or not 0<=self.seed<2**63:raise ValueError('Bounded seed required')
        if any(type(getattr(self,k)) is not int or getattr(self,k)<0 for k in ('warm_steps','initializer_steps','joint_steps')):raise ValueError('Finite nonnegative stage steps required')
        for k in ('axis_ridge','radius','learning_rate','frame_learning_rate','operator_learning_rate','pcg_rtol','pcg_atol'):
            v=getattr(self,k)
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0:raise ValueError('Positive finite '+k+' required')
        if type(self.weight_decay) not in (int,float) or not math.isfinite(self.weight_decay) or self.weight_decay<0:raise ValueError('Finite nonnegative decay required')
    @property
    def m(self):return self.fixed_channels+self.learned_channels
    def to_dict(self):return asdict(self)

class Ledger:
    def __init__(self):self.counts={};self.events=[];self.unknown=[]
    def add(self,key,value=1):
        if type(key) is not str or type(value) not in (int,float) or not math.isfinite(value) or value<0:raise ValueError('Finite nonnegative counter increment required')
        self.counts[key]=self.counts.get(key,0)+value
    def event(self,phase,**fields):
        event=dict(phase=phase,monotonic=time.monotonic(),**fields)
        canonical(event);self.events.append(event)
    def snapshot(self):return json.loads(canonical(dict(counts=self.counts,events=self.events,unknown=self.unknown)))
