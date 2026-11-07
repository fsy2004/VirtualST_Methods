"""Native molecular dictionary learned first, then H-only program inference.

A complete reconstruction after observed state collapse; standard NMF is a
component, not a novelty claim. All targets and preprocessing are fitting-only.
"""
from dataclasses import dataclass,asdict
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from .model import ImageCase,TrainingCase,mlp

@dataclass(frozen=True)
class ProgramConfig:
    features:int
    genes:int
    rank:int=8
    hidden:int=16
    seed:int=405
    mode:str='anchored'
    teacher_weight:float=.1
    image_weight:float=.1

def factorize(y,mask,weights,rank,steps,seed):
    generator=torch.Generator().manual_seed(seed)
    a=torch.rand(y.shape[0],rank,generator=generator,dtype=y.dtype)+.1
    b=torch.rand(rank,y.shape[1],generator=generator,dtype=y.dtype)+.1
    w=mask.to(y.dtype)*weights[:,None];clean=torch.where(mask,y,torch.zeros_like(y));history=[]
    for _ in range(steps):
        a*=((w*clean)@b.T)/(((w*(a@b))@b.T).clamp_min(1e-12))
        b*=(a.T@(w*clean))/((a.T@(w*(a@b))).clamp_min(1e-12))
        norm=b.norm(dim=1).clamp_min(1e-12);b=b/norm[:,None];a=a*norm
        history.append(float((w*(a@b-clean).square()).sum()))
    # Fix positive scale so coefficient supervision has a common finite unit.
    mean=a.mean(0).clamp_min(1e-8);return a/mean,b*mean[:,None],history

class ProgramModel(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        self.register_buffer('center',torch.zeros(cfg.features));self.register_buffer('scale',torch.ones(cfg.features))
        self.encoder=mlp(cfg.features,cfg.rank,cfg.hidden)
        self.register_buffer('basis',torch.zeros(cfg.rank,cfg.genes))
        self.raw_basis=nn.Parameter(torch.zeros(cfg.rank,cfg.genes),requires_grad=cfg.mode=='direct')
    def coefficients(self,x):return F.softplus(self.encoder((x-self.center)/self.scale))
    def dictionary(self):return F.softplus(self.raw_basis) if self.cfg.mode=='direct' else self.basis
    def forward(self,x):return self.coefficients(x)@self.dictionary()

class ProgramPredictor:
    def __init__(self,model,panel,provenance):self.model=model.eval();self.panel=tuple(panel);self.provenance=provenance
    @torch.no_grad()
    def predict(self,image,*,indices=None,**unused):
        answer=self.model(image.features);return answer if indices is None else answer[indices]
    def save(self,path):torch.save(dict(config=asdict(self.model.cfg),panel=self.panel,provenance=self.provenance,state={k:v.detach().cpu() for k,v in self.model.state_dict().items()}),path)
    @classmethod
    def load(cls,path):
        p=torch.load(path,map_location='cpu',weights_only=True);m=ProgramModel(ProgramConfig(**p['config'])).to(dtype=p['state']['center'].dtype);m.load_state_dict(p['state']);return cls(m,p['panel'],p['provenance'])

class ProgramLearner:
    def __init__(self,cfg):self.cfg=cfg
    def fit(self,cases,*,panel,total_steps=100,learning_rate=.003,progress=None):
        cfg=self.cfg;groups=defaultdict(list)
        for case in cases:groups[case.patient].append(case)
        x=torch.cat([c.image.features for c in cases]);y=torch.cat([c.counts for c in cases]);mask=torch.cat([c.mask for c in cases]);clean=torch.where(mask,y,torch.zeros_like(y))
        obs={p:sum(int(c.mask.sum()) for c in cs) for p,cs in groups.items()}
        row_weights=torch.cat([torch.full((len(c.image.ids),),1/(len(groups)*obs[c.patient]),dtype=x.dtype) for c in cases])
        w=row_weights[:,None]*mask
        means=[];seconds=[]
        for cs in groups.values():
            values=torch.cat([c.image.features for c in cs]);means.append(values.mean(0));seconds.append(values.square().mean(0))
        center=torch.stack(means).mean(0);var=(torch.stack(seconds).mean(0)-center.square()).clamp_min(0);scale=torch.where(var>0,var.sqrt(),torch.ones_like(var))
        nmf_steps=0 if cfg.mode=='direct' else total_steps//2
        if nmf_steps:a,b,nmf_history=factorize(clean,mask,row_weights,cfg.rank,nmf_steps,cfg.seed)
        else:a=b=None;nmf_history=[]
        with torch.random.fork_rng():
            torch.manual_seed(cfg.seed);model=ProgramModel(cfg).to(dtype=x.dtype);image_decoder=mlp(cfg.rank,cfg.features,cfg.hidden).to(dtype=x.dtype)
        with torch.no_grad():
            model.center.copy_(center);model.scale.copy_(scale)
            model.encoder[-1].weight.mul_(.01);model.encoder[-1].bias.fill_(.5413248546) # inverse softplus(1)
            if b is not None:model.basis.copy_(b)
            else:
                gene_mean=(w*clean).sum(0)/w.sum(0)
                g=torch.Generator().manual_seed(cfg.seed);initial=gene_mean[None,:]/cfg.rank*(.95+.1*torch.rand(cfg.rank,cfg.genes,generator=g,dtype=x.dtype));initial=initial.clamp_min(1e-6)
                model.raw_basis.copy_(initial+torch.log(-torch.expm1(-initial)))
        opt=torch.optim.Adam(list(model.parameters())+list(image_decoder.parameters()),lr=learning_rate,weight_decay=.01)
        normalized=(x-center)/scale;history=[]
        teacher_weights=row_weights*mask.sum(1);teacher_weights=teacher_weights/teacher_weights.sum()
        for step in range(total_steps-nmf_steps):
            opt.zero_grad();coef=model.coefficients(x);prediction=coef@model.dictionary();native=(w*(prediction-clean).square()).sum()
            image=(teacher_weights*(image_decoder(coef)-normalized).square().mean(-1)).sum()
            teaching=native.new_zeros(()) if a is None else (teacher_weights*(coef-a).square().mean(-1)).sum()
            loss=native+cfg.image_weight*image+cfg.teacher_weight*teaching
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite anchored-program objective')
            loss.backward();opt.step();history.append(dict(step=step+1,native=float(native.detach()),teacher=float(teaching.detach()),image=float(image.detach()),total=float(loss.detach())))
            if progress:progress(nmf_steps+step+1,float(loss.detach()))
        return ProgramPredictor(model,panel,dict(patients=sorted(groups),nmf_steps=nmf_steps,image_steps=len(history),mode=cfg.mode)),dict(nmf=nmf_history,image=history)
