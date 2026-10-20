"""Prepared H-only slides, separate native targets and bounded replay controls."""
from dataclasses import dataclass
from collections import defaultdict
import math
import torch
from virtualst.native_response_v002.contracts import (canonical,identity,plain,tensor_identity,
    NativeResponseSlide,deadline_check)
from virtualst.native_response_v002.geometry import build_graph

check_deadline=deadline_check

@dataclass(frozen=True)
class StreamLimits:
    support_block:int=2
    gene_block:int=2
    max_prefix_bytes:int=256*1024**2
    max_work_bytes:int=256*1024**2
    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in self.__dict__.values()):
            raise ValueError('Positive exact integer stream blocks/byte limits required')

def _fixed(value,shape,name):
    if (type(value) is not torch.Tensor or value.device.type!='cpu' or value.dtype!=torch.float64
            or tuple(value.shape)!=tuple(shape) or value.requires_grad or value.grad_fn is not None
            or not bool(torch.isfinite(value).all())):raise ValueError('Detached finite CPU64 '+name+' required')
    return value.detach().clone().contiguous()

def _ids(values,name):
    values=tuple(values)
    if not values or len(set(values))!=len(values) or any(type(x) is not str or not x for x in values):
        raise ValueError('Nonempty distinct '+name+' required')
    return values

class PreparedSlide:
    def __init__(self,source,*,fixed,inventory,stain,graph,preparation_identity,original_slide_identity=None):
        meta=plain(source.describe());source.validate()
        required=('case_id','patient_id','support_ids','input_recipe_id','geometry_feature_names','identity')
        if any(k not in meta for k in required):raise ValueError('Complete original H-only source metadata required')
        n=len(_ids(meta['support_ids'],'support IDs'))
        if type(preparation_identity) is not str or len(preparation_identity)!=64:raise ValueError('Preparation identity required')
        if fixed.ndim!=2 or inventory.ndim!=2 or inventory.shape[1]<1:raise ValueError('Native observation matrices required')
        self.fixed=_fixed(fixed,(n,fixed.shape[1]),'fixed observations')
        self.inventory=_fixed(inventory,(n,inventory.shape[1]),'inventory')
        self.stain=_fixed(stain,(n,3),'stain')
        if bool((self.inventory<0).any()) or not torch.allclose(self.inventory.sum(1),torch.ones(n,dtype=torch.float64),atol=1e-10,rtol=1e-10):
            raise ValueError('Frozen inventory simplex required')
        if type(graph) is not dict or graph.get('n_supports')!=n:raise ValueError('Complete original graph required')
        self.graph={k:v.detach().clone().contiguous() if type(v) is torch.Tensor else plain(v) for k,v in graph.items()}
        rr,ss=self.graph['receiver'],self.graph['sender'];kk=self.graph['kernels']
        if (rr.dtype!=torch.int64 or ss.dtype!=torch.int64 or rr.ndim!=1 or rr.shape!=ss.shape
                or kk.dtype!=torch.float64 or kk.shape!=(len(rr),3) or not bool(torch.isfinite(kk).all())
                or any(v.device.type!='cpu' or v.requires_grad for v in (rr,ss,kk))
                or len(rr) and (bool((rr<0).any()) or bool((rr>=n).any()) or bool((ss<0).any()) or bool((ss>=n).any()) or bool((rr==ss).any()))):
            raise ValueError('Bounded full-case graph indices/kernels required')
        self.source=source;self.metadata=meta;self.preparation_identity=preparation_identity
        self.original_slide_identity=original_slide_identity
        self.case_id=meta['case_id'];self.patient_id=meta['patient_id'];self.support_ids=tuple(meta['support_ids'])
        self._tensors=(self.fixed,self.inventory,self.stain,self.graph['receiver'],self.graph['sender'],self.graph['kernels'])
        self._versions=tuple((id(v),v._version) for v in self._tensors)
        self._hashes=tuple(tensor_identity(v) for v in self._tensors)
        self._binding=(preparation_identity,original_slide_identity,canonical(meta))
        self._graph_metadata=canonical({k:v for k,v in self.graph.items() if type(v) is not torch.Tensor})
        self.identity=identity(dict(source=meta,preparation=preparation_identity,
            observations=[tensor_identity(v) for v in self._tensors]))
    @classmethod
    def from_slide(cls,slide,model,*,source=None):
        from .regions import ResidentViewSource
        if type(slide) is not NativeResponseSlide:raise TypeError('Exact native response H-only slide required')
        model._validate(slide)
        if source is not None:
            metadata=source.describe()
            if (metadata['case_id']!=slide.case_id or metadata['patient_id']!=slide.patient_id
                    or tuple(metadata['support_ids'])!=tuple(slide.support_ids)
                    or metadata['input_recipe_id']!=slide.image.input_recipe_id):
                raise ValueError('Custom source must bind the complete original H-only slide')
            for start in range(0,len(slide.support_ids),2):
                stop=min(start+2,len(slide.support_ids));actual=source.read_batch(start,stop)
                expected=slide.image.select(range(start,stop))
                if any(not torch.equal(getattr(actual,k),getattr(expected,k)) for k in
                        ('local_views','context_views','native_weights','token_positions','geometry')):
                    raise ValueError('Custom source pixels/geometry differ from original full-slide recipe')
        with torch.no_grad():obs=model.preparation.observation_state.transform(slide,model.reference_encoder)
        graph=build_graph(slide,radius=model.config.radius,max_edges=model.config.max_edges)
        return cls(ResidentViewSource(slide.image) if source is None else source,fixed=obs['fixed'],
            inventory=obs['inventory'],stain=obs['stain'],graph=graph,preparation_identity=model.preparation.identity,
            original_slide_identity=slide.identity)
    def validate(self):
        self.source.validate()
        current=(self.fixed,self.inventory,self.stain,self.graph['receiver'],self.graph['sender'],self.graph['kernels'])
        if (self.source.describe()!=self.metadata or tuple((id(v),v._version) for v in current)!=self._versions
                or tuple(tensor_identity(v) for v in current)!=self._hashes
                or (self.preparation_identity,self.original_slide_identity,canonical(self.metadata))!=self._binding
                or (self.case_id,self.patient_id,self.support_ids)!=(self.metadata['case_id'],self.metadata['patient_id'],tuple(self.metadata['support_ids']))
                or canonical({k:v for k,v in self.graph.items() if type(v) is not torch.Tensor})!=self._graph_metadata):
            raise ValueError('Prepared complete-case state/source changed')
        return self

class StreamTrainingCase:
    def __init__(self,prepared,gene_ids,counts,observed):
        if type(prepared) is not PreparedSlide:raise TypeError('Separate prepared H-only slide required')
        self.prepared=prepared;self.gene_ids=_ids(gene_ids,'assay genes')
        shape=(len(prepared.support_ids),len(self.gene_ids))
        if (type(counts) is not torch.Tensor or counts.dtype!=torch.float64 or counts.device.type!='cpu'
                or tuple(counts.shape)!=shape or counts.requires_grad or counts.grad_fn is not None
                or type(observed) is not torch.Tensor or observed.dtype!=torch.bool or observed.device.type!='cpu'
                or tuple(observed.shape)!=shape or observed.requires_grad
                or not torch.equal(torch.isnan(counts),~observed)
                or not bool(torch.isfinite(counts[observed]).all()) or bool((counts[observed]<0).any())):
            raise ValueError('Separate CPU64 native counts/actual bool mask and missing NaNs required')
        self.counts=counts.detach().clone().contiguous();self.observed=observed.detach().clone().contiguous()
        self._versions=((id(self.counts),self.counts._version),(id(self.observed),self.observed._version))
        self.case_id=prepared.case_id;self.patient_id=prepared.patient_id
        self._binding=(self.case_id,self.patient_id,self.gene_ids)
        self._hashes=(tensor_identity(self.counts),tensor_identity(self.observed))
        self.identity=identity(dict(prepared=prepared.identity,genes=list(self.gene_ids),counts=tensor_identity(self.counts),observed=tensor_identity(self.observed)))
    def validate(self):
        self.prepared.validate()
        if (((id(self.counts),self.counts._version),(id(self.observed),self.observed._version))!=self._versions
                or (tensor_identity(self.counts),tensor_identity(self.observed))!=self._hashes
                or (self.case_id,self.patient_id,self.gene_ids)!=self._binding
                or (self.case_id,self.patient_id)!=(self.prepared.case_id,self.prepared.patient_id)):
            raise ValueError('Original fitting target changed')
        return self
    def block(self,start,stop,gene_ids):
        self.validate();n=len(self.prepared.support_ids)
        if type(start) is not int or type(stop) is not int or not 0<=start<stop<=n:raise ValueError('Contiguous support block required')
        genes=_ids(gene_ids,'panel block');Y=torch.full((stop-start,len(genes)),float('nan'),dtype=torch.float64)
        M=torch.zeros_like(Y,dtype=torch.bool);lookup={g:i for i,g in enumerate(self.gene_ids)}
        for j,g in enumerate(genes):
            if g in lookup:Y[:,j]=self.counts[start:stop,lookup[g]];M[:,j]=self.observed[start:stop,lookup[g]]
        return Y,M

def denominators(cases,panel,limits):
    if type(limits) is not StreamLimits or not cases:raise ValueError('Cases and finite stream limits required')
    if len({c.case_id for c in cases})!=len(cases):raise ValueError('Distinct original B cases required')
    result=defaultdict(int)
    for c in cases:
        c.validate();result[c.patient_id]+=0
        for s in range(0,len(c.prepared.support_ids),limits.support_block):
            for g in range(0,len(panel),limits.gene_block):
                _,M=c.block(s,min(s+limits.support_block,len(c.prepared.support_ids)),panel[g:g+limits.gene_block])
                result[c.patient_id]+=int(M.sum())
    if any(n==0 for n in result.values()):raise ValueError('Empty complete B patient panel observations')
    return dict(result)
