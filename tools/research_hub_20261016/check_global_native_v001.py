"""NEW literal full-backbone/dense versus cache/two-pass gradient check.

Uses an independently written tiny complete197-token fake backbone. No weight
load, optimizer, trajectory, biological input or old probe is involved. Run once
after learner ALLSTOP and pin intake. This is computational fidelity only.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.he_st_native_geometry_v001 import build_geometry
from virtualst.he_st_native_learner_v001.contracts import ImageInput, Example, GlobalBatch, LearnerBudget
from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001.render import render_window
from virtualst.he_st_native_learner_v001.streaming import two_pass_gradients
from virtualst.he_st_native_learner_v001.training import references

torch.set_num_threads(1)
R=Path(__file__).resolve().parents[2]

class Patch(nn.Module):
    num_patches=196
    def forward(self, x):
        return F.adaptive_avg_pool2d(x[:, :2], (14, 14)).flatten(2).transpose(1, 2)

class Block(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.linear=nn.Linear(2, 2)
        self.mix=nn.Parameter(torch.tensor([.01*(index+1)], dtype=torch.float32))
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[.02, -.01], [.015, .025]]))
            self.linear.bias.copy_(torch.tensor([.001*index, -.002*index]))
    def forward(self, x):
        # All197 positions participate in the shared sequence mean. Gathering
        # atoms before this block would change both forward and gradients.
        return x + self.linear(x)*.1 + self.mix*x.mean(1, keepdim=True)

class Backbone(nn.Module):
    constructed_fake=True
    fake_id='root_literal_complete197_meanmix_D2_v001'
    num_prefix_tokens=1
    embed_dim=2
    def __init__(self):
        super().__init__()
        self.patch_embed=Patch()
        self.patch_drop=nn.Identity()
        self.norm_pre=nn.Identity()
        self.cls_token=nn.Parameter(torch.tensor([[[.2, -.1]]]))
        self.blocks=nn.ModuleList([Block(i) for i in range(12)])
        self.norm=nn.Linear(2, 2)
        with torch.no_grad():
            self.norm.weight.copy_(torch.tensor([[1., .15], [-.1, .9]]))
            self.norm.bias.copy_(torch.tensor([.03, -.02]))
        self.full_forwards=0
    def _pos_embed(self, x):
        seq=torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        return seq + torch.linspace(-.1, .1, 197, dtype=x.dtype, device=x.device)[None, :, None]
    def forward_features(self, x):
        self.full_forwards+=1
        x=self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(x))))
        for block in self.blocks:x=block(x)
        return self.norm(x)

def image(width, height, centers, label):
    gy,gx=np.mgrid[:height, :width]
    rgb=np.stack(((gx*29+gy*7)%256, (gy*37+gx*11)%256, (gx*13+gy*19)%256), axis=2).astype(np.uint8)
    geom=build_geometry(source_id='root_constructed_'+label,image_id=label,
        image_width=width,image_height=height,support_ids=tuple(label+str(i) for i in range(len(centers))),
        centers_xy=centers,window_side=4,tokens_per_side=14)
    return ImageInput(rgb,geom)

i1=image(7,6,[[1.2,1.1],[4.1,2.8],[5.9,4.8]],'one')
i2=image(6,5,[[.7,3.8],[4.7,1.4]],'two')
y1=np.array([[0.,3.,1.],[2.,np.nan,0.],[np.nan,np.nan,np.nan]])
y2=np.array([[1.,0.,np.nan],[2.,1.,4.]])
batch=GlobalBatch((Example(i1,y1,np.isfinite(y1),np.array([.15,.2,.15])),
                   Example(i2,y2,np.isfinite(y2),np.array([.2,.3]))),('gA','gB','gC'))
kappa,beta,ir,hr=1.7,.025,.03,.02

def dense_reference(learner, anchor):
    h=torch.zeros((batch.operator.n_atoms,learner.encoder.feature_width),dtype=torch.float64)
    for example,(_,offset) in zip(batch.examples,batch.offsets):
        for w in example.image.geometry.windows:
            seq=learner.encoder.backbone.forward_features(render_window(example.image,w))
            local=seq[0,torch.tensor(w.local_token_indices)+1]
            context=seq[1,torch.tensor(w.context_token_indices)+1]
            fused=learner.encoder.fusion(torch.cat((local,context),dim=1)).to(torch.float64)
            value=torch.cat((fused,torch.ones((len(w.global_cols),1),dtype=torch.float64)),dim=1)
            cols=torch.tensor(w.global_cols,dtype=torch.int64)+offset
            h=h.index_copy(0,cols,value)
    A=torch.tensor(batch.operator.to_dense())
    if learner.arm=='profile':
        B=learner.head.eta.softmax(1)
        V=(h@learner.head.alpha).exp()[:,None]*(h@learner.head.W).softmax(1)
        mu=A@V@B
        prior=-beta*B.log().sum()
    else:
        mu=A@(h@learner.head.D).exp()
        prior=torch.zeros((),dtype=torch.float64)
    m=torch.tensor(batch.observed.copy())
    y=torch.tensor(np.where(batch.observed,batch.targets,0.))
    t=torch.where(m,mu,torch.zeros_like(mu)).sum(1)
    row=(kappa+y.sum(1))*torch.log(kappa+t)-(y*mu.log()).sum(1)
    loss=(torch.tensor(batch.weights.copy())*torch.where(m.any(1),row,torch.zeros_like(row))).sum()+prior
    for name,p in learner.named_parameters():
        if not p.requires_grad:continue
        coefficient=ir if name.startswith('encoder.') else hr if name in ('head.alpha','head.W','head.D') else 0.
        if coefficient:loss=loss+coefficient*(p.to(torch.float64)-anchor[name].to(torch.float64)).square().sum()
    return loss,mu

results=[]
for arm in ('profile','mil'):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        base=Backbone()
        learner=NativeLearner(WindowEncoder(base,hidden=3,device='cpu',seed=41),batch.gene_ids,arm=arm,K=2,seed=97)
    anchor=references(learner)
    # A fixed displacement makes the once-only ridge check nontrivial.
    with torch.no_grad():
        for name,p in learner.named_parameters():
            if p.requires_grad:p.add_(.013 if name.startswith('encoder.') else .021)
    loss,mu=dense_reference(learner,anchor)
    loss.backward()
    expected={n:(torch.zeros_like(p) if p.grad is None else p.grad.detach().clone())
              for n,p in learner.named_parameters() if p.requires_grad}
    direct_forwards=base.full_forwards
    budget=LearnerBudget(seconds=45,max_bytes=512*1024**2,max_prefix_calls=100,max_late_calls=200,
        max_backwards=200,max_updates=0,max_trials=0,max_outer=0,max_head=0,max_root=0,max_cg=0,
        replay_atol=1e-7,replay_rtol=1e-7)
    ledger={}
    got=two_pass_gradients(learner,batch,budget=budget,ledger=ledger,kappa=kappa,beta=beta,
        image_ridge=ir,head_ridge=hr,references=anchor,gene_chunk=2)
    errors={name:float((expected[name]-(torch.zeros_like(p) if p.grad is None else p.grad)).abs().max())
            for name,p in learner.named_parameters() if p.requires_grad}
    maximum=max(errors.values())
    assert maximum<3e-6,(arm,maximum,errors)
    assert abs(got['objective']-float(loss.detach()))<1e-10
    assert np.max(np.abs(got['forward'].mu.numpy()-mu.detach().numpy()))<1e-10
    assert all(p.grad is None for name,p in learner.encoder.backbone.named_parameters()
               if not name.startswith(('blocks.11.','norm.')))
    assert ledger['global_penalty_terms']==1
    assert budget.counts['updates']==0
    results.append(dict(arm=arm,max_gradient_abs_error=maximum,parameter_errors=errors,
        objective_abs_error=abs(got['objective']-float(loss.detach())),
        native_mean_abs_error=float(np.max(np.abs(got['forward'].mu.numpy()-mu.detach().numpy()))),
        direct_full_fake_forwards=direct_forwards,direct_reference_backwards=1,
        source_primitive_counts=budget.report()['counts'],source_ledger=ledger))

out=dict(schema='virtualst.root_global_native_independent.v001',status='PASS_CONSTRUCTED_FIDELITY_ONLY',
    images=2,native_supports=batch.operator.n_supports,atoms=batch.operator.n_atoms,
    windows=sum(len(e.image.geometry.windows) for e in batch.examples),results=results,
    fake_backbone_constructions=2,window_encoder_constructions=2,native_learner_constructions=2,
    actual_pretrained_loads_or_forwards=0,optimizer_constructors_or_updates=0,learner_fits=0,biological_reads=0,
    interpretation='One new literal full-backbone/dense versus prefix/two-pass derivative check for two matched information arms; no learning trajectory or biological efficacy')
(R/'knowledge/research_hub_20261016/global_native_independent_v001.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
