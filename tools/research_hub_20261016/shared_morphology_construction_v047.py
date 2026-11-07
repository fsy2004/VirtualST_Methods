"""Mathematical construction only: fixed invented H-mixture inputs, no real IO.

Shared Gamma molecular profiles, source Gamma activity, latent Poisson counts.
Includes exact conditional-scale move and quadrature oracle for one component.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import digamma,gammaln,logsumexp,xlogy
from scipy.integrate import quad
from scipy.stats import geninvgauss

@dataclass
class Posterior:
 shape:np.ndarray
 rate:np.ndarray
 source_shape:np.ndarray
 source_rate:np.ndarray
 scope:str
 kappa:float
 trace:list
 @property
 def mean(self):return self.shape/self.rate
 @property
 def variance(self):return self.shape/self.rate**2

def gamma_kl(a,b,a0,b0):
 return (a-a0)*digamma(a)-gammaln(a)+gammaln(a0)+a0*(np.log(b)-np.log(b0))+a*(b0/b-1)

def allocations(q,elog_theta):
 q=np.asarray(q,dtype=float)
 logq=np.full_like(q,-np.inf);np.log(q,out=logq,where=q>0)
 logits=logq[:,:,None]+elog_theta[None,:,:];normalizer=logsumexp(logits,axis=1)
 return np.exp(logits-normalizer[:,None,:]),normalizer

def source_arrays(qs,ys,masks,scope):
 clean=[np.where(m,y,0.) for y,m in zip(ys,masks)]
 totals=np.stack([y.sum(0) for y in clean])
 if scope=='shared':totals=totals.sum(1,keepdims=True)
 exposure=[q.T@m.astype(float) for q,m in zip(qs,masks)]
 return clean,totals,exposure

def variational_bound(qs,ys,masks,post,a0,b0):
 mean=post.mean;elog=digamma(post.shape)-np.log(post.rate);answer=-gamma_kl(post.shape,post.rate,a0,b0).sum()
 if post.scope=='none':emean=np.ones_like(post.source_shape);elog_e=np.zeros_like(emean)
 else:
  emean=post.source_shape/post.source_rate;elog_e=digamma(post.source_shape)-np.log(post.source_rate)
  answer-=gamma_kl(post.source_shape,post.source_rate,post.kappa,post.kappa).sum()
 for d,(q,y,m) in enumerate(zip(qs,ys,masks)):
  clean=np.where(m,y,0.);_,lognormalizer=allocations(q,elog)
  answer+=(clean*(lognormalizer+elog_e[d])).sum()-(m*(q@mean)*emean[d]).sum()-gammaln(clean[m]+1).sum()
 return float(answer)

def fit_variational(qs,ys,masks,prior_mean,*,shape=1.,kappa=1.,scope='shared',steps=500):
 K=qs[0].shape[1];G=ys[0].shape[1];a0=np.full((K,G),shape);b0=a0/np.broadcast_to(prior_mean,(K,G));clean,totals,exposure=source_arrays(qs,ys,masks,scope)
 eshape=np.full((len(qs),1 if scope=='shared' else G),kappa);erate=eshape.copy();a=a0.copy();b=b0.copy();trace=[]
 for _ in range(steps):
  elog=digamma(a)-np.log(b);count=np.zeros_like(a)
  for q,y in zip(qs,clean):r,_=allocations(q,elog);count+=(y[:,None,:]*r).sum(0)
  e=np.ones_like(eshape) if scope=='none' else eshape/erate
  a=a0+count;b=b0+sum(exposure[d]*e[d] for d in range(len(qs)))
  if scope!='none':
   intensity=np.stack([(m*(q@(a/b))).sum(0) for q,m in zip(qs,masks)])
   if scope=='shared':intensity=intensity.sum(1,keepdims=True)
   eshape=kappa+totals;erate=kappa+intensity
  post=Posterior(a,b,eshape,erate,scope,kappa,trace);trace.append(variational_bound(qs,ys,masks,post,a0,b0))
 return post

def predict_mean(q,post):return q@post.mean

def conditional_probabilities(qs,theta,scope='shared'):
 result=[]
 for q in qs:
  v=q@theta;normalizer=v.sum() if scope=='shared' else v.sum(0,keepdims=True);result.append(v/normalizer)
 return result

def conditional_jacobian(qs,theta):
 K,G=theta.shape;blocks=[]
 for q in qs:
  A=np.zeros((len(q)*G,K*G))
  for i in range(len(q)):
   for g in range(G):A[i*G+g,g::G]=q[i]
  v=(q@theta).ravel();s=A.sum(0);V=v.sum();blocks.append(A/V-v[:,None]*s[None,:]/V**2)
 return np.concatenate(blocks)

def scalar_exact_posterior(totals,exposures,prior_mean,*,shape=1.,kappa=1.):
 T=np.asarray(totals);S=np.asarray(exposures);b0=shape/prior_mean
 def log_density(t):return (shape+T.sum())*t-b0*np.exp(t)-np.sum((kappa+T)*np.logaddexp(np.log(kappa),t+np.log(S)))
 shift=max(log_density(t) for t in np.linspace(-20,20,1001))
 integrals=[quad(lambda t:np.exp(log_density(t)-shift+j*t),-30,30,epsabs=1e-10,epsrel=1e-10,limit=300) for j in range(3)]
 norm=integrals[0][0];mean=integrals[1][0]/norm;variance=integrals[2][0]/norm-mean**2
 return dict(mean=mean,variance=variance,quadrature_errors=[p[1] for p in integrals],log_interval=[-30,30])

def rescale_parameters(theta,e,a0,b0,kappa,rng,scope='shared'):
 if scope=='gene':
  next_theta=theta.copy();next_e=e.copy()
  for g in range(theta.shape[1]):
   tg,eg=rescale_parameters(theta[:,g:g+1],e[:,g:g+1],a0[:,g:g+1],b0[:,g:g+1],kappa,rng,'shared')
   next_theta[:,g:g+1]=tg;next_e[:,g:g+1]=eg
  return next_theta,next_e
 total=theta.sum();psi=theta/total;rate=e*total
 A=float((b0*psi).sum());B=float(kappa*rate.sum());order=float(a0.sum()-kappa*e.size)
 new=float(geninvgauss.rvs(order,2*np.sqrt(A*B),scale=np.sqrt(B/A),random_state=rng))
 return psi*new,rate/new

def sample_posterior(qs,ys,masks,prior_mean,*,shape=1.,kappa=1.,scope='shared',burn=500,draws=3000,seed=405,rescale=True):
 K=qs[0].shape[1];G=ys[0].shape[1];a0=np.full((K,G),shape);b0=a0/np.broadcast_to(prior_mean,(K,G));clean,totals,exposure=source_arrays(qs,ys,masks,scope);rng=np.random.default_rng(seed);theta=np.broadcast_to(prior_mean,(K,G)).copy();e=np.ones((len(qs),1 if scope=='shared' else G));kept=[]
 for iteration in range(burn+draws):
  count=np.zeros_like(theta)
  for q,y,m in zip(qs,clean,masks):
   rates=q[:,:,None]*theta[None,:,:];r=rates/rates.sum(1,keepdims=True)
   for i,g in zip(*np.nonzero(m & (y>0))):count[:,g]+=rng.multinomial(int(y[i,g]),r[i,:,g])
  theta=rng.gamma(a0+count,1/(b0+sum(exposure[d]*e[d] for d in range(len(qs)))))
  if scope!='none':
   intensity=np.stack([(m*(q@theta)).sum(0) for q,m in zip(qs,masks)])
   if scope=='shared':intensity=intensity.sum(1,keepdims=True)
   e=rng.gamma(kappa+totals,1/(kappa+intensity))
   if rescale:theta,e=rescale_parameters(theta,e,a0,b0,kappa,rng,scope)
  if iteration>=burn:kept.append(theta.copy())
 return np.stack(kept)
