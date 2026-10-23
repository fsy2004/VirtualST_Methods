"""Composition of frozen molecular modules with sparse identity-native evaluation."""
import torch
from torch import nn
from torch.nn import functional as F
from ..native_context_measure_v001.model import MolecularMeasure

class ImageNativeMeasure(nn.Module):
    def __init__(self,spec,tail):
        super().__init__(); self.spec=spec; self.tail=tail; self.core=MolecularMeasure(spec)
        # Balanced response coordinates replace the tiny bilinear initialization.
        # Helmert contrasts span the identifiable gene simplex when rank permits.
        with torch.no_grad():
            self.core.S.fill_(1.)
            self.core.D.zero_()
            g=len(spec.genes)
            for row in range(spec.rank if g>1 else 0):
                j=row % (g-1)
                scale=((j+1)*(j+2))**-.5
                self.core.D[row,:j+1]=scale
                self.core.D[row,j+1]=-(j+1)*scale
    def rows(self,features,graph,start,stop):
        z=self.core.encoder(features); local=z[start:stop]
        context=(z[graph.indices[start:stop]]*graph.weights[start:stop,:,None]).sum(1)
        if self.spec.mode=='local': context=torch.zeros_like(local)
        h=torch.cat((local,context,local*context),1)
        if self.spec.mode=='direct': return F.softplus(self.core.direct(h))+1e-12
        a=F.softplus(self.core.amplitude(h))+1e-12
        logits=self.core.V[None].expand(stop-start,-1,-1)
        if self.spec.mode!='fixed':
            q=self.core.modulation(h); d=self.core.D-self.core.D.mean(1,keepdim=True)
            logits=logits+torch.einsum('tr,kr,rg->tkg',q,self.core.S,d)
        return torch.einsum('tk,tkg->tg',a,torch.softmax(logits,-1))
    def features(self,scene,row_block,detach_chunks=False):
        scene.validate(); rows=[]
        for start in range(0,len(scene.support_ids),row_block):
            with torch.enable_grad():
                value=self.tail(scene.bank.rows(scene.case_id,start,min(start+row_block,len(scene.support_ids))))
            rows.append(value.detach() if detach_chunks else value)
            del value
        return torch.cat(rows)
    def predict(self,scene,row_block=32,support_indices=None,gene_indices=None):
        with scene.bank.lease([scene.case_id]),torch.no_grad():
            features=self.features(scene,row_block,detach_chunks=True)
            value=torch.cat([self.rows(features,scene.graph,s,min(s+row_block,len(features))) for s in range(0,len(features),row_block)])
        if not bool(torch.isfinite(value).all()): raise FloatingPointError('Prediction')
        if support_indices is not None: value=value[support_indices]
        if gene_indices is not None: value=value[:,gene_indices]
        return value



