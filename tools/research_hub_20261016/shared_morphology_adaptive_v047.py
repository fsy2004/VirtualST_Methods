"""Exact blocked posterior scope averaging for the same morphology/count law.

A finite prior over none/shared/gene activity is integrated, not selected with
held outcomes. All model-dependent Gamma normalizers are retained.
"""
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.integrate import quad
from scipy.optimize import brentq
from tools.research_hub_20261016.shared_morphology_construction_v047 import source_arrays,rescale_parameters

def model_prior(kappas=(.25,1.,4.,16.)):
 models=[dict(scope='none',kappa=None,prior=1/3)]
 for scope in ['shared','gene']:
  models.extend(dict(scope=scope,kappa=k,prior=1/(3*len(kappas))) for k in kappas)
 return models

def activity_log_factor(total,intensity,model):
 if model['scope']=='none':return -float(intensity.sum())
 if model['scope']=='shared':total=total.sum(1,keepdims=True);intensity=intensity.sum(1,keepdims=True)
 k=model['kappa']
 return float(np.sum(k*np.log(k)-gammaln(k)+gammaln(k+total)-(k+total)*np.log(k+intensity)))

def conditional_model_weights(qs,theta,clean,masks,models):
 total=np.stack([y.sum(0) for y in clean]);intensity=np.stack([(m*(q@theta)).sum(0) for q,m in zip(qs,masks)])
 logw=np.array([np.log(m['prior'])+activity_log_factor(total,intensity,m) for m in models]);return np.exp(logw-logsumexp(logw)),total,intensity

def sample_average(qs,ys,masks,prior_mean,*,shape=1.,burn=500,draws=3000,seed=405,models=None):
 models=model_prior() if models is None else models;K=qs[0].shape[1];G=ys[0].shape[1];a0=np.full((K,G),shape);b0=a0/np.broadcast_to(prior_mean,(K,G));clean,_,exposure=source_arrays(qs,ys,masks,'gene');rng=np.random.default_rng(seed);theta=np.broadcast_to(prior_mean,(K,G)).copy();kept=[];labels=[];rb=np.zeros(len(models))
 for iteration in range(burn+draws):
  count=np.zeros_like(theta)
  for q,y,m in zip(qs,clean,masks):
   rates=q[:,:,None]*theta[None,:,:];prob=rates/rates.sum(1,keepdims=True)
   for i,g in zip(*np.nonzero(m & (y>0))):count[:,g]+=rng.multinomial(int(y[i,g]),prob[i,:,g])
  probabilities,total,intensity=conditional_model_weights(qs,theta,clean,masks,models);index=int(rng.choice(len(models),p=probabilities));model=models[index];scope=model['scope']
  if scope=='none':activity=np.ones((len(qs),G))
  else:
   if scope=='shared':total=total.sum(1,keepdims=True);intensity=intensity.sum(1,keepdims=True)
   k=model['kappa'];activity=rng.gamma(k+total,1/(k+intensity))
  theta=rng.gamma(a0+count,1/(b0+sum(exposure[d]*activity[d] for d in range(len(qs)))))
  if scope!='none':theta,activity=rescale_parameters(theta,activity,a0,b0,model['kappa'],rng,scope)
  if iteration>=burn:
   kept.append(theta.copy());labels.append(index);rb+=probabilities
 values=np.stack(kept)
 return dict(theta_mean=values.mean(0),theta_samples=values,model_frequency=np.bincount(labels,minlength=len(models))/draws,model_probability_rb=rb/draws,models=models)

def exact_scalar_average(totals,exposures,prior_mean,*,shape=1.,models=None):
 models=model_prior() if models is None else models;T=np.asarray(totals);S=np.asarray(exposures);b0=shape/prior_mean;means=[];logevidence=[];errors=[]
 for model in models:
  if model['scope']=='none':
   posterior_shape=shape+T.sum();posterior_rate=b0+S.sum()
   logevidence.append(shape*np.log(b0)-gammaln(shape)+gammaln(posterior_shape)-posterior_shape*np.log(posterior_rate));means.append(posterior_shape/posterior_rate);errors.append([0.,0.]);continue
  k=model['kappa']
  def density(t):return shape*np.log(b0)-gammaln(shape)+(shape+T.sum())*t-b0*np.exp(t)+np.sum(k*np.log(k)-gammaln(k)+gammaln(k+T)-(k+T)*np.logaddexp(np.log(k),t+np.log(S)))
  def derivative(t):return shape+T.sum()-b0*np.exp(t)-np.sum((k+T)/(1+np.exp(np.log(k)-t-np.log(S))))
  mode=brentq(derivative,-30,30);shift=density(mode)
  z,err=quad(lambda t:np.exp(density(t)-shift),-30,30,points=[mode],epsabs=1e-10,epsrel=1e-10,limit=300);first,e1=quad(lambda t:np.exp(density(t)-shift+t),-30,30,points=[mode],epsabs=1e-10,epsrel=1e-10,limit=300)
  logevidence.append(shift+np.log(z));means.append(first/z);errors.append([err,e1])
 logw=np.log([m['prior'] for m in models])+logevidence;prob=np.exp(logw-logsumexp(logw));return dict(mean=float(prob@means),model_probabilities=prob.tolist(),component_means=means,log_evidence_up_to_common_count_constant=logevidence,quadrature_errors=errors)
