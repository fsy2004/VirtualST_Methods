"""Source-heterogeneous Gamma-Poisson means with native H allocation.

Training genes share empirical hyperparameters; patient groups remain the
outer statistical units. A saved predictor uses fitted coefficients and H only.
"""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import gammaln,logsumexp
from scipy.spatial.distance import cdist
from .model import ImageCase

@dataclass(frozen=True)
class HierarchyConfig:
 features:int
 genes:int
 seed:int=405
 hierarchy:bool=True
 spatial:bool=True
 ridge:float=.01
 nodes:int=512

def posterior_mean(totals,exposures,logs,grid,hierarchy=True):
 a,b,k=np.exp(logs)
 if not hierarchy:return (a+totals.sum(0))/(b+exposures.sum(0))
 mu=grid[:,None]
 prior=a*np.log(b)-gammaln(a)+(a-1)*np.log(mu)-b*mu+np.log(mu)
 prior=prior-logsumexp(prior,axis=0)
 likelihood=np.zeros((len(grid),totals.shape[1]))
 for y,n in zip(totals,exposures):
  mean=n[None,:]*mu
  if hierarchy:
   likelihood+=gammaln(y+k)-gammaln(k)-gammaln(y+1)+k*(np.log(k)-np.log(k+mean))+y[None,:]*(np.log(np.maximum(mean,1e-300))-np.log(k+mean))
  else:likelihood+=y[None,:]*np.log(np.maximum(mean,1e-300))-mean-gammaln(y+1)
 posterior=prior+likelihood;posterior-=logsumexp(posterior,axis=0)
 return np.exp(posterior).T@grid

class HierarchyPredictor:
 def __init__(self,state,panel,config):self.state=state;self.panel=tuple(panel);self.config=config
 def predict(self,image,**unused):
  x=image.features.detach().cpu().numpy();s=self.state
  if self.config.spatial:
   z=(x-s['center'])/s['scale'];K=np.exp(-cdist(z,s['train_x'],'sqeuclidean')/(2*s['bandwidth']))
   shape=np.maximum(1+K@s['alpha'],0)+1e-6;shape/=shape.mean(0)
  else:shape=np.ones((len(x),len(self.panel)))
  return torch.from_numpy(shape*s['mean'])
 def save(self,path):torch.save(dict(config=asdict(self.config),panel=self.panel,state={k:torch.as_tensor(v) for k,v in self.state.items()}),path)
 @classmethod
 def load(cls,path):
  p=torch.load(path,weights_only=True,map_location='cpu');return cls({k:v.numpy() for k,v in p['state'].items()},p['panel'],HierarchyConfig(**p['config']))

class HierarchyLearner:
 def __init__(self,cfg):self.cfg=cfg
 def fit(self,cases,*,panel,total_steps=100,learning_rate=None,progress=None):
  cfg=self.cfg;groups=sorted(set(c.patient for c in cases));X=[];Y=[];M=[];patients=[]
  for patient in groups:
   cs=[c for c in cases if c.patient==patient];X.append(np.concatenate([c.image.features.numpy() for c in cs]));Y.append(np.concatenate([c.counts.numpy() for c in cs]));M.append(np.concatenate([c.mask.numpy() for c in cs]))
  totals=np.stack([np.where(m,y,0).sum(0) for y,m in zip(Y,M)]);exposure=np.stack([m.sum(0) for m in M]);observed_mean=totals/np.maximum(exposure,1)
  grid=np.exp(np.linspace(np.log(1e-6),np.log(max(float(observed_mean.max())*10,10)),cfg.nodes))
  y=torch.from_numpy(totals).double();n=torch.from_numpy(exposure).double();mu=torch.from_numpy(grid[:,None]).double();logmu=mu.log();history=[];calls=0
  def value(v):
   nonlocal calls
   calls+=1;z=torch.tensor(v,dtype=torch.float64,requires_grad=True);a,b,k=z.exp();lp=a*b.log()-torch.lgamma(a)+(a-1)*logmu-b*mu+logmu;lp=lp-torch.logsumexp(lp,dim=0)
   if cfg.hierarchy:
    ll=torch.zeros((cfg.nodes,cfg.genes),dtype=torch.float64)
    for yd,nd in zip(y,n):
     rate=mu*nd
     ll=ll+torch.lgamma(yd+k)-torch.lgamma(k)-torch.lgamma(yd+1)+k*(k.log()-(k+rate).log())+yd*(rate.clamp_min(1e-300).log()-(k+rate).log())
    objective=-torch.logsumexp(lp+ll,dim=0).mean()
   else:
    total=y.sum(0);exposure=n.sum(0)
    log_evidence=torch.lgamma(a+total)-torch.lgamma(a)+a*b.log()-(a+total)*(b+exposure).log()
    objective=-log_evidence.mean()
   objective.backward()
   if progress:progress(calls,float(objective.detach()))
   return float(objective.detach()),z.grad.numpy()
  mean=max(float(observed_mean.mean()),1e-4);initial=np.log([1.,1/mean,1.])
  def accepted(v):history.append(value(v)[0])
  result=minimize(value,initial,jac=True,method='L-BFGS-B',bounds=[(-4,8),(-10,12),(-4,8)],callback=accepted,options=dict(maxiter=total_steps-1,maxls=12,ftol=1e-10,gtol=1e-6))
  means=posterior_mean(totals,exposure,result.x,grid,cfg.hierarchy)
  center=np.stack([x.mean(0) for x in X]).mean(0);variance=np.maximum(np.stack([(x*x).mean(0) for x in X]).mean(0)-center*center,0);scale=np.where(variance>0,np.sqrt(variance),1.)
  x=np.concatenate(X);z=(x-center)/scale;distance=cdist(z,z,'sqeuclidean');positive=distance[distance>0];bandwidth=float(np.median(positive)) if len(positive) else 1.;K=np.exp(-distance/(2*bandwidth))
  alpha=np.zeros((len(x),cfg.genes));yall=np.concatenate(Y);mall=np.concatenate(M);source_mean=np.concatenate([np.broadcast_to(avg,(len(xd),cfg.genes)) for avg,xd in zip(observed_mean,X)]);weights=np.concatenate([np.full(len(xd),1/(len(groups)*m.sum())) for xd,m in zip(X,M)])
  if cfg.spatial:
   for g in range(cfg.genes):
    sqrtw=np.sqrt(weights*mall[:,g]);d=sqrtw*source_mean[:,g];target=sqrtw*(np.where(mall[:,g],yall[:,g],0)-source_mean[:,g]);beta=np.linalg.solve(d[:,None]*K*d[None,:]+cfg.ridge*np.eye(len(x)),target);alpha[:,g]=d*beta
  state=dict(mean=means,center=center,scale=scale,train_x=z,bandwidth=np.asarray(bandwidth),alpha=alpha,hyper=np.exp(result.x))
  return HierarchyPredictor(state,panel,cfg),dict(hyper=history,objective=float(result.fun),accepted=int(result.nit),calls=calls,optimizer_success=bool(result.success),optimizer_message=str(result.message),hyperparameters=np.exp(result.x).tolist(),spatial_solves=cfg.genes if cfg.spatial else 0)
