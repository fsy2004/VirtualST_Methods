"""Dense reference contracts; no image or WSI integration is implied."""
from dataclasses import dataclass
import torch


def tensor(x, shape, name):
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64 or x.device.type != 'cpu' or tuple(x.shape) != tuple(shape):
        raise ValueError(name + ' requires CPU float64 and declared shape')
    if not bool(torch.isfinite(x).all()):
        raise ValueError(name + ' must be finite')


@dataclass(frozen=True)
class MeasureSpec:
    feature_dim: int
    genes: tuple
    programs: int = 4
    rank: int = 2
    width: int = 16
    mode: str = 'dynamic'
    seed: int = 0
    assay_id: str = 'declared'
    feature_provenance: str = 'user-declared reference features'
    area_unit: str = 'declared tissue area'

    def __post_init__(self):
        for v in (self.feature_dim, self.programs, self.rank, self.width):
            if type(v) is not int or v < 1:
                raise ValueError('Dimensions must be positive integers')
        if type(self.genes) is not tuple or not self.genes or len(set(self.genes)) != len(self.genes) or any(not isinstance(g,str) or not g for g in self.genes):
            raise ValueError('Unique ordered nonempty gene IDs required')
        if self.mode not in ('dynamic','fixed','local','direct') or type(self.seed) is not int:
            raise ValueError('Invalid model mode or seed')
        if any(not isinstance(v,str) or not v.strip() for v in (self.assay_id,self.feature_provenance,self.area_unit)):
            raise ValueError('Explicit assay, feature provenance and area unit required')


@dataclass(frozen=True)
class HOnlyCase:
    features: torch.Tensor
    overlap: torch.Tensor
    neighbors: torch.Tensor
    support_ids: tuple
    assay_id: str
    feature_provenance: str
    area_unit: str

    def validate(self, spec):
        if self.features.ndim != 2 or self.overlap.ndim != 2:
            raise ValueError('Matrix inputs required')
        t=self.features.shape[0]; n=self.overlap.shape[0]
        if min(t,n)<1: raise ValueError('Empty scene')
        tensor(self.features,(t,spec.feature_dim),'features')
        tensor(self.overlap,(n,t),'overlap'); tensor(self.neighbors,(t,t),'neighbors')
        if bool((self.overlap<0).any()) or bool((self.overlap.sum(1)<=0).any()):
            raise ValueError('Nonnegative overlap and nonempty supports required')
        if bool((self.neighbors<0).any()) or not torch.allclose(self.neighbors.sum(1),torch.ones(t,dtype=torch.float64),atol=1e-10,rtol=1e-10):
            raise ValueError('Full-scene row-stochastic neighborhood required')
        if self.overlap.requires_grad or self.neighbors.requires_grad: raise ValueError('Geometry must be fixed')
        if type(self.support_ids) is not tuple or len(self.support_ids)!=n or len(set(self.support_ids))!=n or any(not isinstance(s,str) or not s for s in self.support_ids):
            raise ValueError('Unique support IDs required')
        if (self.assay_id,self.feature_provenance,self.area_unit)!=(spec.assay_id,spec.feature_provenance,spec.area_unit):
            raise ValueError('Inference regime/provenance mismatch')


@dataclass(frozen=True)
class TrainingCase:
    image: HOnlyCase
    counts: torch.Tensor
    observed: torch.Tensor
    patient_id: str

    def validate(self,spec):
        if type(self.image) is not HOnlyCase: raise TypeError('H-only image required')
        self.image.validate(spec)
        shape=(len(self.image.support_ids),len(spec.genes))
        if not isinstance(self.counts,torch.Tensor) or self.counts.dtype!=torch.float64 or self.counts.device.type!='cpu' or tuple(self.counts.shape)!=shape:
            raise ValueError('Count shape/dtype mismatch')
        if not isinstance(self.observed,torch.Tensor) or self.observed.dtype!=torch.bool or self.observed.device.type!='cpu' or tuple(self.observed.shape)!=shape:
            raise ValueError('Boolean observation mask required')
        y=self.counts[self.observed]
        if not bool(torch.isfinite(y).all()) or bool((y<0).any()) or bool((y!=y.round()).any()):
            raise ValueError('Observed native counts must be finite nonnegative integers')
        if not isinstance(self.patient_id,str) or not self.patient_id: raise ValueError('Patient ID required')
