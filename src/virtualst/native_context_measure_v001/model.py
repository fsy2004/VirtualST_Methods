"""Positive context-conditioned molecular measure, dense reference implementation."""
import torch
from torch import nn
from torch.nn import functional as F
from .contracts import HOnlyCase


class MolecularMeasure(nn.Module):
    def __init__(self,spec):
        super().__init__(); self.spec=spec
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            self.encoder=nn.Sequential(nn.Linear(spec.feature_dim,spec.width,dtype=torch.float64),nn.SiLU())
            self.amplitude=nn.Linear(3*spec.width,spec.programs,dtype=torch.float64)
            self.modulation=nn.Linear(3*spec.width,spec.rank,dtype=torch.float64)
            self.V=nn.Parameter(torch.randn(spec.programs,len(spec.genes),dtype=torch.float64)*.1)
            self.S=nn.Parameter(torch.randn(spec.programs,spec.rank,dtype=torch.float64)*.1)
            self.D=nn.Parameter(torch.randn(spec.rank,len(spec.genes),dtype=torch.float64)*.1)
            self.direct=nn.Sequential(nn.Linear(3*spec.width,spec.width,dtype=torch.float64),nn.SiLU(),nn.Linear(spec.width,len(spec.genes),dtype=torch.float64))
        if spec.mode=='direct':
            for p in (self.V,self.S,self.D): p.requires_grad_(False)
            for module in (self.amplitude,self.modulation): module.requires_grad_(False)
        else:
            self.direct.requires_grad_(False)
            if spec.mode=='fixed':
                self.S.requires_grad_(False);self.D.requires_grad_(False);self.modulation.requires_grad_(False)

    def components(self,case):
        if type(case) is not HOnlyCase: raise TypeError('Prediction accepts HOnlyCase only')
        case.validate(self.spec)
        local=self.encoder(case.features)
        context=case.neighbors@local if self.spec.mode!='local' else torch.zeros_like(local)
        h=torch.cat((local,context,local*context),dim=1)
        if self.spec.mode=='direct':
            return {'field':F.softplus(self.direct(h))+1e-12}
        a=F.softplus(self.amplitude(h))+1e-12
        q=torch.tanh(self.modulation(h))
        d=self.D-self.D.mean(dim=1,keepdim=True)
        logits=self.V.unsqueeze(0).expand(len(local),-1,-1)
        if self.spec.mode!='fixed': logits=logits+torch.einsum('tr,kr,rg->tkg',q,self.S,d)
        b=torch.softmax(logits,dim=-1)
        return {'a':a,'B':b,'q':q,'logits':logits,'field':torch.einsum('tk,tkg->tg',a,b)}

    def field_mean(self,case):
        return self.components(case)['field']

    def native_mean(self,case,support_indices=None,gene_indices=None):
        mu=case.overlap@self.field_mean(case)
        if not bool(torch.isfinite(mu).all()) or not bool((mu>0).all()): raise FloatingPointError('Invalid native mean')
        if support_indices is not None: mu=mu[support_indices,:]
        if gene_indices is not None: mu=mu[:,gene_indices]
        return mu

    forward=native_mean
