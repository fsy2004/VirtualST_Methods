"""Owned shape/bound contract for the positive local-frame operation only."""
from dataclasses import dataclass,asdict
import math
import torch

@dataclass(frozen=True)
class FieldSpec:
    gene_count:int
    global_dim:int
    local_dim:int
    morphotypes:int
    channels:int
    beta:float=1.
    max_array_bytes:int=1073741824
    def __post_init__(self):
        for key in ('gene_count','global_dim','local_dim','morphotypes','channels','max_array_bytes'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:raise ValueError('Positive integer field '+key+' required')
        if not self.local_dim<self.global_dim<=self.gene_count:raise ValueError('Field dimensions require K<D<=G')
        if type(self.beta) not in (int,float) or not math.isfinite(self.beta) or self.beta<=0:raise ValueError('Positive finite chart bound required')
    def to_dict(self):return asdict(self)

def cpu64(value,shape,name):
    if (type(value) not in (torch.Tensor,torch.nn.Parameter) or value.dtype!=torch.float64 or value.device.type!='cpu'
            or tuple(value.shape)!=tuple(shape) or not bool(torch.isfinite(value.detach()).all())):
        raise ValueError('Finite owned CPU64 '+name+' shape required')
    return value

def bounded(shape,spec,name,itemsize=8):
    if type(spec) is not FieldSpec:raise TypeError('Owned FieldSpec required')
    if math.prod(shape)*itemsize>spec.max_array_bytes:raise MemoryError('Field array bound before '+name)


@dataclass(frozen=True)
class FieldTrainingConfig:
    atlas_steps:int
    atlas_frame_learning_rate:float
    atlas_chart_learning_rate:float
    axis_ridge:float
    chart_ridge:float
    chart_seed_scale:float
    def __post_init__(self):
        if type(self.atlas_steps) is not int or self.atlas_steps<1:
            raise ValueError('Positive finite atlas step count required')
        for key in ('atlas_frame_learning_rate','atlas_chart_learning_rate','axis_ridge','chart_seed_scale'):
            value=getattr(self,key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('Positive finite field training '+key+' required')
        if type(self.chart_ridge) not in (int,float) or not math.isfinite(self.chart_ridge) or self.chart_ridge<0:
            raise ValueError('Finite nonnegative chart penalty required')
        if self.chart_seed_scale>1:raise ValueError('Chart seed scale must be in(0,1]')
    def to_dict(self):return asdict(self)
