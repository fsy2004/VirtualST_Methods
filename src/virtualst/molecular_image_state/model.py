"""Complete molecular-supervised image/state learner; CPU construction implementation.

Feature and optical-density observation modes share one native deployment path.
Query uses image features only. Dataset acquisition/encoding belongs to the caller.
"""
from dataclasses import dataclass, asdict
from collections import defaultdict
import torch
from torch import nn, Tensor
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    features: int
    genes: int
    states: int = 4
    nuisance: int = 2
    hidden: int = 16
    observation: str = 'features'
    pixels: int = 1
    stains: int = 2
    draws: int = 4
    seed: int = 405
    molecular_weight: float = 1.0
    image_weight: float = 1.0
    distill_weight: float = 1.0
    native_weight: float = 1.0

@dataclass(frozen=True)
class ImageCase:
    features: Tensor
    ids: tuple[str, ...]

@dataclass(frozen=True)
class TrainingCase:
    image: ImageCase
    counts: Tensor
    mask: Tensor
    patient: str
    observation: Tensor | None = None

def mlp(a, b, hidden):
    return nn.Sequential(nn.Linear(a, hidden), nn.SiLU(), nn.Linear(hidden, b))

def normal(raw):
    mean, scale = raw.chunk(2, -1)
    return mean, F.softplus(scale) + 1e-4

def draw(distribution, n, generator):
    mean, scale = distribution
    eps = torch.randn((n,) + mean.shape, generator=generator, dtype=mean.dtype, device=mean.device)
    return mean + scale * eps

def kl(q, p):
    qm, qs = q; pm, ps = p
    return (torch.log(ps/qs) + (qs.square()+(qm-pm).square())/(2*ps.square()) - .5).sum(-1)

def observed_mean(value, mask):
    return value[..., mask].mean()

class Deployment(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg
        self.register_buffer('center', torch.zeros(cfg.features))
        self.register_buffer('scale', torch.ones(cfg.features))
        self.case_encoder = mlp(cfg.features, 2*cfg.nuisance, cfg.hidden)
        self.state_encoder = mlp(2*cfg.features+cfg.nuisance, 2*cfg.states, cfg.hidden)
        self.native = nn.Linear(cfg.states+cfg.features, cfg.genes)

    def image_context(self, image):
        x = (image.features-self.center)/self.scale
        return x, x.mean(0)

    def states(self, x, context, v):
        n = x.shape[0]; l = v.shape[0]
        inp = torch.cat((x.expand(l,n,-1), context.expand(l,n,-1), v[:,None,:].expand(l,n,-1)), -1)
        return normal(self.state_encoder(inp))

    def rates(self, s, context):
        c = context.expand(*s.shape[:-1], -1)
        return F.softplus(self.native(torch.cat((s,c),-1)))

    def samples(self, image, n, generator):
        x,c = self.image_context(image)
        v = draw(normal(self.case_encoder(c)),n,generator)
        mean,scale = self.states(x,c,v)
        eps = torch.randn(mean.shape,generator=generator,dtype=mean.dtype,device=mean.device)
        return self.rates(mean+scale*eps,c)

class Predictor:
    def __init__(self, model, panel, provenance):
        self.model = model.eval(); self.panel = tuple(panel); self.provenance = provenance

    @torch.no_grad()
    def predict(self, image, *, indices=None, draws=None, seed=None):
        cfg=self.model.cfg
        generator=torch.Generator(device=image.features.device).manual_seed(cfg.seed if seed is None else seed)
        values=self.model.samples(image,cfg.draws if draws is None else draws,generator).mean(0)
        return values if indices is None else values[indices]

    def save(self, path):
        torch.save(dict(config=asdict(self.model.cfg),panel=self.panel,provenance=self.provenance,
                        state={k:v.detach().cpu() for k,v in self.model.state_dict().items()}),path)

    @classmethod
    def load(cls,path):
        payload=torch.load(path,map_location='cpu',weights_only=True)
        state=payload['state']; model=Deployment(Config(**payload['config'])).to(dtype=state['center'].dtype)
        model.load_state_dict(state)
        return cls(model,payload['panel'],payload['provenance'])

class Learner(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        if cfg.observation not in ('features','optical_density','optical_generic'): raise ValueError('unknown observation mode')
        if cfg.draws < 1: raise ValueError('draws must be positive')
        with torch.random.fork_rng():
            torch.manual_seed(cfg.seed)
            self.deployment=Deployment(cfg)
            self.prior=mlp(2*cfg.genes,2*cfg.states,cfg.hidden)
            self.posterior=mlp(cfg.features+2*cfg.genes+cfg.nuisance,2*cfg.states,cfg.hidden)
            if cfg.observation in ('features','optical_generic'):
                width=cfg.features if cfg.observation=='features' else cfg.pixels*3
                self.image_decoder=mlp(cfg.states+cfg.nuisance,width,cfg.hidden)
            else:
                self.content=mlp(cfg.states,cfg.pixels*cfg.stains,cfg.hidden)
                self.color=nn.Linear(cfg.nuisance,3*cfg.stains)

    def decode_image(self,s,v):
        cfg=self.cfg
        if cfg.observation in ('features','optical_generic'):
            decoded=self.image_decoder(torch.cat((s,v[:,None,:].expand(*s.shape[:-1],-1)),-1))
            return decoded if cfg.observation=='features' else decoded.reshape(*s.shape[:-1],cfg.pixels,3)
        concentration=F.softplus(self.content(s)).reshape(*s.shape[:-1],cfg.pixels,cfg.stains)
        color=F.normalize(F.softplus(self.color(v)).reshape(-1,3,cfg.stains),dim=-2)
        return torch.einsum('lnpk,lck->lnpc',concentration,color)

    def objective(self,case,generator):
        cfg=self.cfg; x,c=self.deployment.image_context(case.image)
        y=torch.where(case.mask,case.counts,torch.zeros_like(case.counts))
        # Missing entries cannot enter either the RNA features or native loss.
        u=torch.cat((torch.log1p(y),case.mask.to(y.dtype)),-1)
        if cfg.molecular_weight==0:u=torch.zeros_like(u)
        qv=normal(self.deployment.case_encoder(c));v=draw(qv,cfg.draws,generator)
        inp=torch.cat((x.expand(cfg.draws,-1,-1),u.expand(cfg.draws,-1,-1),v[:,None,:].expand(-1,x.shape[0],-1)),-1)
        qs=normal(self.posterior(inp));s=draw(qs,1,generator)[0]
        prior=normal(self.prior(u))
        native=self.deployment.rates(s,c)
        reconstruction=observed_mean(native-y*torch.log(native)+torch.lgamma(y+1),case.mask)
        target=x if cfg.observation=='features' else case.observation
        image_error=(self.decode_image(s,v)-target).square().mean()
        state_kl=kl(qs,prior).mean()
        nuisance_kl=kl(qv,(torch.zeros_like(qv[0]),torch.ones_like(qv[1]))).mean()
        rs=self.deployment.states(x,c,v)
        # Teacher targets are fixed for this directed distillation gradient.
        distill=kl(tuple(t.detach() for t in qs),rs).mean()
        a=self.deployment.samples(case.image,cfg.draws,generator).mean(0)
        b=self.deployment.samples(case.image,cfg.draws,generator).mean(0)
        native_risk=observed_mean((a-y)*(b-y),case.mask)
        terms=dict(image=image_error,state_kl=state_kl,nuisance_kl=nuisance_kl,
                   reconstruction=reconstruction,distill=distill,native=native_risk)
        total=cfg.image_weight*image_error+state_kl+nuisance_kl+cfg.molecular_weight*reconstruction+cfg.distill_weight*distill+cfg.native_weight*native_risk
        return total,terms

    def fit(self,cases,*,panel,steps=100,learning_rate=1e-3,progress=None):
        cfg=self.cfg;groups=defaultdict(list)
        if steps<0 or learning_rate<=0:raise ValueError('finite nonnegative steps and positive learning rate required')
        if len(panel)!=cfg.genes or len(set(panel))!=len(panel):raise ValueError('ordered unique panel required')
        for case in cases:
            if not case.patient:raise ValueError('patient grouping required')
            n=case.image.features.shape[0]
            if case.image.features.shape!=(n,cfg.features) or len(case.image.ids)!=n:raise ValueError('image shape/ID mismatch')
            if case.counts.shape!=(n,cfg.genes) or case.mask.shape!=case.counts.shape or case.mask.dtype!=torch.bool:raise ValueError('count/mask contract')
            if not case.mask.any() or not torch.isfinite(case.counts[case.mask]).all() or (case.counts[case.mask]<0).any():raise ValueError('observed native counts required')
            if cfg.observation!='features' and (case.observation is None or case.observation.shape!=(n,cfg.pixels,3)):raise ValueError('explicit optical density observation required')
            groups[case.patient].append(case)
        if not groups:raise ValueError('fitting patients required')
        # Patient-balanced feature moments, with all supports per patient pooled.
        means=[];seconds=[]
        for group in groups.values():
            x=torch.cat([case.image.features for case in group]);means.append(x.mean(0));seconds.append(x.square().mean(0))
        center=torch.stack(means).mean(0);variance=(torch.stack(seconds).mean(0)-center.square()).clamp_min(0)
        with torch.no_grad():
            self.deployment.center.copy_(center);self.deployment.scale.copy_(torch.where(variance>0,variance.sqrt(),torch.ones_like(variance)))
        optimizer=torch.optim.Adam(self.parameters(),lr=learning_rate)
        generator=torch.Generator(device=center.device).manual_seed(cfg.seed)
        history=[]
        for step in range(steps):
            optimizer.zero_grad();patient_losses=[]
            for group in groups.values():
                # Native entry counts weight slides within a patient.
                weights=[int(case.mask.sum()) for case in group];denom=sum(weights)
                patient_losses.append(sum(self.objective(case,generator)[0]*(w/denom) for case,w in zip(group,weights)))
            loss=torch.stack(patient_losses).mean()
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite joint objective')
            loss.backward();optimizer.step();history.append(float(loss.detach()))
            if progress is not None:progress(step+1,history[-1])
        if not all(torch.isfinite(p).all() for p in self.deployment.parameters()):
            raise FloatingPointError('nonfinite fitted predictor')
        # A separate deployment object prevents retained teachers/optimizers.
        state=Deployment(cfg).to(dtype=center.dtype,device=center.device)
        state.load_state_dict(self.deployment.state_dict())
        return Predictor(state,panel,dict(patients=sorted(groups),steps=steps,seed=cfg.seed,observation=cfg.observation)),history
