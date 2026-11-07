"""Joint H-predicted native amount and within-spot molecular composition.

No query RNA total. Feature fitting, initialization and all losses use sources.
"""
from dataclasses import dataclass,asdict
import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from .tissue_measure import MeasureConfig,encode

@dataclass(frozen=True)
class AmountConfig:
 mode:str='joint'
 rank:int=16
 penalty:float=.01
 count_weight:float=.1
 seed:int=405
 max_steps:int=100

def fit_basis(bank,fields,rank,progress=None):
 rows=[r for f in fields for r in f['rows']];mass=np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields]);example=bank.get(rows[0])[0];mean=np.zeros((2,example.shape[-1]))
 for row,q in zip(rows,mass):
  t,w,_=bank.get(row);mean+=q*np.einsum('rt,rtd->rd',w,t)
  if progress:progress('H_moments')
 variance=np.zeros_like(mean)
 for row,q in zip(rows,mass):
  t,w,_=bank.get(row);variance+=q*np.einsum('rt,rtd->rd',w,(t-mean[:,None,:])**2)
 active=variance>=1e-12;state=dict(token_mean=mean,token_scale=np.sqrt(np.where(active,variance,1.)),active=active)
 z=np.stack([encode(bank,row,state,MeasureConfig(mode='moments')) for row in rows]);center=mass@z
 _,singular,v=np.linalg.svd((z-center)*np.sqrt(mass[:,None]),full_matrices=False);k=min(rank,int(np.count_nonzero(singular>1e-10)))
 state.update(feature_center=center,components=v[:k],component_scale=singular[:k]);design=np.column_stack((np.ones(len(z)),((z-center)@v[:k].T)/singular[:k]))
 return state,design

def query_design(bank,rows,state):
 z=np.stack([encode(bank,row,state,MeasureConfig(mode='moments')) for row in rows]);pc=((z-state['feature_center'])@state['components'].T)/state['component_scale'];return np.column_stack((np.ones(len(z)),pc))

def means_from_parameters(parameter,design,baseline,mode):
 d=design.shape[1];g=len(baseline);total=baseline.sum()
 if mode=='independent':return baseline*F.softplus(design@parameter.reshape(d,g))
 if mode=='joint':
  amount=total*F.softplus(design@parameter[:d]);coef=parameter[d:].reshape(d,g)
 elif mode=='constant_amount':
  amount=total.expand(design.shape[0]);coef=parameter.reshape(d,g)
 else:raise ValueError('unknown native amount operation')
 coef=coef-coef.mean(-1,keepdim=True)
 log_profile=(baseline/total).log()+design@coef
 return amount[:,None]*torch.softmax(log_profile,dim=-1)

def loss_and_parts(parameter,design,y,weights,baseline,cfg):
 mu=means_from_parameters(parameter,design,baseline,cfg.mode);clean=torch.where(weights>0,y,torch.zeros_like(y));native=(weights*(mu-clean).square()).sum();count=(weights*(mu-clean*mu.log())).sum();d=design.shape[1];g=len(baseline)
 if cfg.mode=='joint':
  beta=parameter[:d];coef=parameter[d:].reshape(d,g);penalty=beta[1:].square().sum()+coef[1:].square().sum()/g
 else:penalty=parameter.reshape(d,g)[1:].square().sum()/g
 objective=native+cfg.count_weight*count+cfg.penalty*penalty
 return objective,dict(native=native,count=count,penalty=penalty)

class AmountPredictor:
 def __init__(self,state,panel,cfg):self.state=state;self.panel=tuple(panel);self.cfg=cfg
 @torch.no_grad()
 def predict(self,bank,rows):
  x=torch.from_numpy(query_design(bank,rows,self.state));p=torch.from_numpy(self.state['parameter']);base=torch.from_numpy(self.state['baseline']);return means_from_parameters(p,x,base,self.cfg.mode).numpy()
 def save(self,path):np.savez(path,**self.state,metadata=np.asarray(json.dumps(dict(config=asdict(self.cfg),panel=self.panel))))
 @classmethod
 def load(cls,path):
  with np.load(path,allow_pickle=False) as z:
   meta=json.loads(str(z['metadata']));state={k:z[k].copy() for k in z.files if k!='metadata'}
  return cls(state,meta['panel'],AmountConfig(**meta['config']))

class AmountLearner:
 def __init__(self,cfg):self.cfg=cfg
 def fit(self,bank,fields,panel,progress=None):
  cfg=self.cfg;state,design=fit_basis(bank,fields,cfg.rank,progress);y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]);w=np.concatenate([f['mask'].astype(float)/(len(fields)*f['mask'].sum()) for f in fields]);base=np.maximum((w*y).sum(0)/w.sum(0),1e-4)
  d=design.shape[1];g=len(base);initial=np.zeros(d*(g+1) if cfg.mode=='joint' else d*g)
  if cfg.mode=='joint':initial[0]=.541324854612918
  elif cfg.mode=='independent':initial.reshape(d,g)[0,:]=.541324854612918
  x=torch.from_numpy(design);yt=torch.from_numpy(y);wt=torch.from_numpy(w);bt=torch.from_numpy(base);trace=[];calls=0
  def fun(p):
   nonlocal calls
   calls+=1;t=torch.tensor(p,dtype=torch.float64,requires_grad=True);value,parts=loss_and_parts(t,x,yt,wt,bt,cfg)
   if not torch.isfinite(value):raise FloatingPointError('nonfinite joint native objective')
   value.backward()
   if progress:progress('joint_objective')
   return float(value.detach()),t.grad.numpy()
  first=fun(initial)[0]
  def accepted(p):trace.append(fun(p)[0])
  result=minimize(fun,initial,jac=True,method='L-BFGS-B',callback=accepted,options=dict(maxiter=cfg.max_steps,maxls=12,maxcor=16,ftol=1e-11,gtol=1e-6))
  final,gradient=fun(result.x);param=torch.from_numpy(result.x);_,parts=loss_and_parts(param,x,yt,wt,bt,cfg);state.update(parameter=result.x.copy(),baseline=base)
  report=dict(mode=cfg.mode,source_rows=len(design),rank=d-1,parameters=len(initial),accepted=int(result.nit),calls=calls,first_objective=first,last_objective=final,parts={k:float(v) for k,v in parts.items()},maximum_gradient=float(np.max(np.abs(gradient))),optimizer_success=bool(result.success),optimizer_message=str(result.message),trace=trace)
  return AmountPredictor(state,panel,cfg),report
