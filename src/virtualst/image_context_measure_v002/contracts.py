"""Native support image contracts."""
from dataclasses import dataclass
import torch
from ..native_context_measure_v001.contracts import MeasureSpec

@dataclass(frozen=True)
class Graph:
    indices: torch.Tensor
    weights: torch.Tensor
    def validate(self,n):
        i,w=self.indices,self.weights
        if i.device.type!='cpu' or i.dtype!=torch.int64 or i.ndim!=2 or i.shape[0]!=n or i.shape!=w.shape or w.dtype!=torch.float64 or w.device.type!='cpu': raise ValueError('Graph shape/dtype')
        if i.numel()==0 or bool((i<0).any()) or bool((i>=n).any()) or w.requires_grad or not bool(torch.isfinite(w).all()) or bool((w<0).any()) or not torch.allclose(w.sum(1),torch.ones(n,dtype=torch.float64)): raise ValueError('Graph values')
        return self

@dataclass(frozen=True)
class Scene:
    bank: object
    case_id: str
    graph: Graph
    support_ids: tuple
    def validate(self):
        if not self.support_ids or len(set(self.support_ids))!=len(self.support_ids): raise ValueError('Support IDs')
        self.graph.validate(len(self.support_ids))
        if self.case_id not in self.bank.case_ids: raise ValueError('Bank case')
        with self.bank._source.lease([self.case_id]):
            hcase=self.bank._source.require_lease(self.case_id)
            if tuple(hcase.support_ids)!=self.support_ids: raise ValueError('Exact native support order required')
        return self

@dataclass(frozen=True)
class FitScene:
    scene: Scene
    counts: torch.Tensor
    observed: torch.Tensor
    patient_id: str
    def validate(self,spec):
        self.scene.validate(); shape=(len(self.scene.support_ids),len(spec.genes))
        with self.scene.bank._source.lease([self.scene.case_id]):
            hcase=self.scene.bank._source.require_lease(self.scene.case_id)
            if self.patient_id!=hcase.patient_id: raise ValueError('Exact source patient identity required')
        if self.counts.shape!=shape or self.counts.dtype!=torch.float64 or self.counts.device.type!='cpu' or self.observed.shape!=shape or self.observed.dtype!=torch.bool or self.observed.device.type!='cpu' or not self.patient_id: raise ValueError('Fit axes')
        y=self.counts[self.observed]
        if not bool(torch.isfinite(y).all()) or bool((y<0).any()) or bool((y!=y.round()).any()): raise ValueError('Native counts')
        return self


