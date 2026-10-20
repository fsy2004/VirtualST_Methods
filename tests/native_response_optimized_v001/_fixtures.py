"""Invented RGB/native-count inputs; never real biological evidence."""
from pathlib import Path
import os
import numpy as np
from PIL import Image
import torch
from torch import nn

from virtualst.native_response_optimized_v001.contracts import FitConfig,Limits,Ledger
from virtualst.native_response_optimized_v001.source import HCase,SourceSession,write_assay

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('VIRTUALST_OPT_TEST_OUTPUT',str(ROOT/'work/research_hub_20261016/native_response_optimized_v001/unassigned')))
BASE=dict(kind='constructed_fake',model='invented_8dim_retained_token_backbone',scientific_data=False)

class Patch(nn.Module):
    num_patches=196
    def __init__(self):super().__init__();self.proj=nn.Conv2d(3,8,16,16)
    def forward(self,x):return self.proj(x).flatten(2).transpose(1,2)

class Block(nn.Module):
    def __init__(self):super().__init__();self.norm=nn.LayerNorm(8);self.fc=nn.Linear(8,8)
    def forward(self,x):return x+.05*torch.tanh(self.fc(self.norm(x)+.1*x.mean(1,keepdim=True)))

class Backbone(nn.Module):
    embed_dim=8
    num_prefix_tokens=1
    constructed_fake=True
    def __init__(self):
        super().__init__();self.patch_embed=Patch();self.patch_drop=nn.Identity();self.norm_pre=nn.Identity()
        self.cls_token=nn.Parameter(torch.zeros(1,1,8));self.pos_embed=nn.Parameter(torch.randn(1,197,8)*.01)
        self.blocks=nn.ModuleList([Block() for _ in range(12)]);self.norm=nn.LayerNorm(8)
    def _pos_embed(self,x):return torch.cat((self.cls_token.expand(len(x),-1,-1),x),1)+self.pos_embed

def factory():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61020);return Backbone()

def configs(**changes):
    values=dict(panel_size=3,rank=1,morphotypes=2,fixed_channels=2,learned_channels=2,width=4,inventory_steps=1,
        axis_steps=1,warm_steps=1,initializer_steps=1,joint_steps=1,pcg_iterations=60,pcg_rtol=1e-10,pcg_atol=1e-12)
    values.update(changes)
    return FitConfig(**values),Limits(row_block=2,gene_block=2,max_edges=1000,max_candidates=10000)

def make_session(name,**config_changes):
    directory=OUT/name;directory.mkdir(parents=True,exist_ok=False)
    config,limits=configs(**config_changes);ledger=Ledger();cases={};stores={}
    roster=[('b0','p0',3),('b1','p0',2),('b2','p1',4),('c0','p2',3),('h0','p3',3),('h1','p4',2)]
    for ci,(cid,patient,n) in enumerate(roster):
        yy,xx=np.meshgrid(np.arange(40),np.arange(40),indexing='ij')
        rgb=np.stack(((xx*5+ci*17+yy)%256,(yy*6+ci*31+xx)%256,((xx//4+yy//5)*21+ci*11)%256),axis=2).astype(np.uint8)
        image_path=directory/(cid+'.png');Image.fromarray(rgb).save(image_path)
        supports=tuple(cid+'_s'+str(i) for i in range(n));centers=torch.tensor([[8.+8.*(i%3),8.+8.*(i//3)] for i in range(n)],dtype=torch.float64)
        cases[cid]=HCase(case_id=cid,patient_id=patient,support_ids=supports,centers_xy=centers,component_ids=torch.zeros(n,dtype=torch.int64),image_path=image_path,side_pixels=8,
            source_id='invented_source',alias_ids=(),reported_patient_id=None)
        genes=('g2','g0','g1') if ci%2 else ('g0','g1','g2')
        original=torch.tensor([[2.+(i+ci)%4,1.+(2*i+ci)%5,3.+(i+2*ci)%3] for i in range(n)],dtype=torch.float64)
        natural={g:original[:,i] for i,g in enumerate(('g0','g1','g2'))};Y=torch.stack([natural[g] for g in genes],1)
        M=torch.ones_like(Y,dtype=torch.bool)
        if cid=='b1':M[-1]=False
        if cid=='h0':M[0,1]=False
        Y=torch.where(M,Y,torch.full_like(Y,float('nan')))
        stores[cid]=write_assay(directory/(cid+'_assay'),Y,M,supports,genes,limits,ledger)
    fitting={cid:stores[cid] for cid in ('b0','b1','b2','c0')}
    return directory,SourceSession(cases,fitting,limits=limits,ledger=ledger),stores,config,limits,ledger
