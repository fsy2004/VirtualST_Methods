"""Weighted full-token distribution regression with a native count decoder.

Finite sliced-quantile representation; all fitting statistics are source-only.
All original768 channels enter fixed directions. CLS is a separate small block.
"""
from dataclasses import dataclass,asdict
import json
import numpy as np
from scipy.spatial.distance import cdist

@dataclass(frozen=True)
class MeasureConfig:
 mode:str='sliced'
 directions:int=64
 quantiles:int=128
 fraction:float=.2
 seed:int=405

class TokenBank:
 def __init__(self,tokens,weights,case_ids,ids):
  self.tokens=tokens;self.weights=weights;self.lookup={(c,i):r for r,(c,i) in enumerate(zip(case_ids,ids))}
 def rows(self,case,ids):return [self.lookup[(case,i)] for i in ids]
 def get(self,row):
  t=np.asarray(self.tokens[row],dtype=np.float64);w=np.asarray(self.weights[row],dtype=np.float64)
  return t[:,1:],np.stack((w/w.sum(),np.full(len(w),1/len(w)))),t[:,0]

def weighted_quantiles(values,weights,probabilities):
 order=np.argsort(values,kind='stable');ordered=values[order];mass=weights[order];cdf=np.cumsum(mass);cdf=cdf/cdf[-1]
 return ordered[np.searchsorted(cdf,probabilities,side='left')]

def encode(bank,row,state,cfg):
 token,mass,cls=bank.get(row);z=(token-state['token_mean'][:,None,:])/state['token_scale'][:,None,:];z=z*state['active'][:,None,:]
 cls=((cls-state['token_mean'])/state['token_scale'])*state['active'];blocks=[];channels=z.shape[-1]
 for role in range(2):
  if cfg.mode=='sliced':
   projected=z[role]@state['directions'].T
   quantile=np.stack([weighted_quantiles(projected[:,j],mass[role],state['probabilities']) for j in range(cfg.directions)])
   blocks.append(quantile.ravel()/np.sqrt(2*cfg.directions*cfg.quantiles))
  elif cfg.mode=='mean':blocks.append((mass[role]@z[role]@state['directions'].T)/np.sqrt(2*cfg.directions))
  elif cfg.mode=='moments':
   mean=mass[role]@z[role];variance=np.maximum(mass[role]@(z[role]**2)-mean**2,0)
   blocks.extend((mean/np.sqrt(4*channels),np.sqrt(variance)/np.sqrt(4*channels)))
  else:raise ValueError('unknown tissue measure')
  blocks.append(cls[role]/np.sqrt(2*channels*token.shape[1]))
 return np.concatenate(blocks)

class MeasurePredictor:
 def __init__(self,state,panel,config):self.state=state;self.panel=tuple(panel);self.config=config
 def predict(self,bank,rows):
  z=np.stack([encode(bank,row,self.state,self.config) for row in rows]);K=np.exp(-cdist(z,self.state['train_embedding'],'sqeuclidean')/(2*self.state['bandwidth']))
  return np.maximum(self.state['baseline']+K@self.state['alpha'],0.)
 def save(self,path):
  np.savez(path,**self.state,metadata=np.asarray(json.dumps(dict(config=asdict(self.config),panel=self.panel))))
 @classmethod
 def load(cls,path):
  with np.load(path,allow_pickle=False) as z:
   meta=json.loads(str(z['metadata']));state={k:z[k].copy() for k in z.files if k!='metadata'}
  return cls(state,meta['panel'],MeasureConfig(**meta['config']))

class MeasureLearner:
 def __init__(self,cfg):self.cfg=cfg
 def fit(self,bank,fields,panel,progress=None):
  cfg=self.cfg;rows=[r for f in fields for r in f['rows']];mass=np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields])
  example=bank.get(rows[0])[0];mean=np.zeros((2,example.shape[-1]))
  for row,q in zip(rows,mass):
   x,w,_=bank.get(row);mean+=q*np.einsum('rt,rtd->rd',w,x)
   if progress:progress('source_mean')
  variance=np.zeros_like(mean)
  for row,q in zip(rows,mass):
   x,w,_=bank.get(row);variance+=q*np.einsum('rt,rtd->rd',w,(x-mean[:,None,:])**2)
  active=variance>=1e-12;scale=np.sqrt(np.where(active,variance,1))
  rng=np.random.default_rng(cfg.seed);directions=rng.standard_normal((cfg.directions,example.shape[-1]));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
  state=dict(token_mean=mean,token_scale=scale,active=active,directions=directions,probabilities=(np.arange(cfg.quantiles)+.5)/cfg.quantiles)
  embedding=[]
  for row in rows:
   embedding.append(encode(bank,row,state,cfg))
   if progress:progress('source_embedding')
  z=np.stack(embedding);dist=cdist(z,z,'sqeuclidean');positive=dist[dist>1e-12];bandwidth=float(np.median(positive)) if len(positive) else 1.;K=np.exp(-dist/(2*bandwidth))
  y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]);w=np.concatenate([f['mask'].astype(float)/(len(fields)*f['mask'].sum()) for f in fields]);baseline=(w*y).sum(0)/w.sum(0)
  ridge=cfg.fraction*float(w.max())*float(np.linalg.eigvalsh(K)[-1]);alpha=np.zeros_like(y);maximum_residual=0.
  for g in range(y.shape[1]):
   root=np.sqrt(w[:,g]);A=root[:,None]*K*root[None,:]+ridge*np.eye(len(rows));rhs=root*(y[:,g]-baseline[g]);sol=np.linalg.solve(A,rhs);alpha[:,g]=root*sol
   maximum_residual=max(maximum_residual,float(np.linalg.norm(A@sol-rhs)/max(1.,np.linalg.norm(rhs))))
   if progress:progress('native_solve')
  state.update(train_embedding=z,alpha=alpha,baseline=baseline,bandwidth=np.asarray(bandwidth))
  return MeasurePredictor(state,panel,cfg),dict(mode=cfg.mode,source_rows=len(rows),genes=y.shape[1],feature_width=z.shape[1],native_solves=y.shape[1],maximum_relative_residual=maximum_residual,ridge=ridge,bandwidth=bandwidth)
