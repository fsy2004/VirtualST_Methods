"""Preconditioned Fisher/Gauss-Newton solver for the unchanged amount objective."""
import numpy as np
from scipy.special import expit,logsumexp
from .amount_composition import AmountPredictor,fit_basis,loss_and_parts
import torch

class Geometry:
 def __init__(self,p,x,y,w,base,cfg):
  self.p=p;self.x=x;self.w=w;self.cfg=cfg;self.d=x.shape[1];self.g=len(base);d=self.d;g=self.g;mode=cfg.mode
  self.reg=np.zeros_like(p)
  if mode=='independent':
   eta=x@p.reshape(d,g);sp=np.where(eta>20,eta,np.logaddexp(0,eta));self.ratio=np.divide(np.where(eta>20,1.,expit(eta)),sp,out=np.ones_like(sp),where=sp>0)
   self.logmu=np.log(base)+np.log(np.maximum(sp,np.finfo(float).tiny));self.logmu=np.where(eta<-700,np.log(base)+eta,self.logmu);self.reg.reshape(d,g)[1:]=2*cfg.penalty/g
  else:
   coef=p[d:].reshape(d,g) if mode=='joint' else p.reshape(d,g);logits=np.log(base/base.sum())+x@(coef-coef.mean(-1,keepdims=True));logpi=logits-logsumexp(logits,axis=1,keepdims=True);self.pi=np.exp(logpi)
   if mode=='joint':
    eta=x@p[:d];sp=np.where(eta>20,eta,np.logaddexp(0,eta));self.ratio=np.divide(np.where(eta>20,1.,expit(eta)),sp,out=np.ones_like(sp),where=sp>0);logamount=np.log(base.sum())+np.log(np.maximum(sp,np.finfo(float).tiny));logamount=np.where(eta<-700,np.log(base.sum())+eta,logamount)
    self.reg[1:d]=2*cfg.penalty;self.reg[d:].reshape(d,g)[1:]=2*cfg.penalty/g
   else:logamount=np.full(len(x),np.log(base.sum()));self.reg.reshape(d,g)[1:]=2*cfg.penalty/g
   self.logmu=logamount[:,None]+logpi
  with np.errstate(over='ignore',invalid='ignore'):
   self.mu=np.exp(self.logmu);clean=np.where(w>0,y,0);self.native=float(np.sum(w*(self.mu-clean)**2));self.count=float(np.sum(w*(self.mu-clean*self.logmu)));self.value=self.native+cfg.count_weight*self.count+.5*float(np.sum(self.reg*p*p))
   self.h=w*(2*self.mu*self.mu+cfg.count_weight*self.mu);self.gradient=self.vjp(w*(self.mu-clean)*(2*self.mu+cfg.count_weight))+self.reg*p
 def jvp(self,v):
  d=self.d;g=self.g
  if self.cfg.mode=='independent':return self.ratio*(self.x@v.reshape(d,g))
  delta=self.x@(v[d:].reshape(d,g) if self.cfg.mode=='joint' else v.reshape(d,g));out=delta-np.sum(self.pi*delta,axis=1,keepdims=True)
  if self.cfg.mode=='joint':out=out+(self.ratio*(self.x@v[:d]))[:,None]
  return out
 def vjp(self,u):
  if self.cfg.mode=='independent':return (self.x.T@(u*self.ratio)).ravel()
  profile=(self.x.T@(u-self.pi*u.sum(axis=1,keepdims=True))).ravel()
  if self.cfg.mode=='joint':return np.concatenate((self.x.T@(self.ratio*u.sum(axis=1)),profile))
  return profile
 def product(self,v):return self.vjp(self.h*self.jvp(v))+self.reg*v
 def diagonal(self):
  xx=self.x*self.x
  if self.cfg.mode=='independent':diag=(xx.T@(self.h*self.ratio*self.ratio)).ravel()
  else:
   local=self.h*(1-2*self.pi)+self.pi*self.pi*self.h.sum(axis=1,keepdims=True);profile=(xx.T@np.maximum(local,0)).ravel()
   diag=np.concatenate((xx.T@(self.h.sum(axis=1)*self.ratio*self.ratio),profile)) if self.cfg.mode=='joint' else profile
  return diag+self.reg

def cg_step(geometry,damping,max_steps=64):
 diag=np.maximum(geometry.diagonal(),1e-10);pre=diag*(1+damping)
 def product(v):return geometry.product(v)+damping*diag*v
 b=-geometry.gradient;step=np.zeros_like(b);res=b.copy();z=res/pre;direction=z.copy();rz=float(res@z);initial=np.sqrt(rz);iterations=0
 for iterations in range(1,max_steps+1):
  hv=product(direction);den=float(direction@hv)
  if den<=0:raise ArithmeticError('nonpositive Fisher system curvature')
  alpha=rz/den;step+=alpha*direction;res-=alpha*hv;z=res/pre;new=float(res@z)
  if np.sqrt(max(new,0))<=1e-4*initial:rz=new;break
  direction=z+(new/rz)*direction;rz=new
 return step,dict(iterations=iterations,relative_residual=np.sqrt(max(rz,0))/max(initial,1e-30))

class AmountFisherLearner:
 def __init__(self,cfg):self.cfg=cfg
 def fit(self,bank,fields,panel,progress=None):
  cfg=self.cfg;state,x=fit_basis(bank,fields,cfg.rank,progress);y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]);w=np.concatenate([f['mask'].astype(float)/(len(fields)*f['mask'].sum()) for f in fields]);base=np.maximum((w*y).sum(0)/w.sum(0),1e-4);d=x.shape[1];g=len(base)
  p=np.zeros(d*(g+1) if cfg.mode=='joint' else d*g)
  if cfg.mode=='joint':p[0]=.541324854612918
  elif cfg.mode=='independent':p.reshape(d,g)[0]=.541324854612918
  current=Geometry(p,x,y,w,base,cfg);first=current.value;damping=.1;trace=[];calls=1;cg_calls=0;reason='MAX_ACCEPTED_UPDATES';nonfinite_trials=0
  for iteration in range(cfg.max_steps):
   if np.max(np.abs(current.gradient))<=1e-6:reason='GRADIENT_CONVERGED';break
   step,inner=cg_step(current,damping);cg_calls+=inner['iterations'];slope=float(current.gradient@step)
   if slope>=0:raise ArithmeticError('Fisher proposal is not a descent direction')
   accepted=False
   for trial in range(12):
    scale=2.**(-trial);proposal=Geometry(p+scale*step,x,y,w,base,cfg);calls+=1
    if progress:progress('FISHER_TRIAL')
    if not np.isfinite(proposal.value):nonfinite_trials+=1;continue
    if proposal.value<=current.value+1e-4*scale*slope:
     p=p+scale*step;current=proposal;accepted=True;trace.append(dict(step=len(trace)+1,objective=current.value,gradient=float(np.max(np.abs(current.gradient))),line_trials=trial+1,cg=inner));damping=max(1e-6,damping*.7) if trial==0 else min(1e6,damping*2);break
   if not accepted:reason='LINE_SEARCH_INCOMPLETE';break
  if np.max(np.abs(current.gradient))<=1e-6:reason='GRADIENT_CONVERGED'
  with torch.no_grad():
   original,_=loss_and_parts(torch.from_numpy(p),torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(w),torch.from_numpy(base),cfg)
  discrepancy=abs(float(original)-current.value)
  if discrepancy>1e-8*max(1.,abs(current.value)):raise ArithmeticError("original objective disagreement")
  state.update(parameter=p,baseline=base)
  report=dict(mode=cfg.mode,source_rows=len(x),rank=d-1,parameters=len(p),accepted=len(trace),calls=calls,cg_iterations=cg_calls,nonfinite_trials=nonfinite_trials,first_objective=first,last_objective=current.value,parts=dict(native=current.native,count=current.count),maximum_gradient=float(np.max(np.abs(current.gradient))),optimizer_success=reason=='GRADIENT_CONVERGED',optimizer_message=reason,trace=trace,solver='PRECONDITIONED_FISHER_GAUSS_NEWTON_EXACT_ORIGINAL_OBJECTIVE',original_objective_discrepancy=discrepancy)
  return AmountPredictor(state,panel,cfg),report
