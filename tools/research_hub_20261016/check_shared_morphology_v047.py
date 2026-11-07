"""Prespecified constructed mechanism checks, not a VirtualST data study."""
from pathlib import Path
import sys,json,hashlib,itertools,time
import numpy as np
from scipy.special import gammaln
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016.shared_morphology_construction_v047 import *

def main():
 started=time.monotonic();qs=[np.array([[.9,.1],[.7,.3],[.5,.5]]),np.array([[.5,.5],[.3,.7],[.1,.9]])];theta=np.array([[20.,100.],[100.,20.]]);query=np.column_stack((np.linspace(0,1,5),np.linspace(1,0,5)));truth=query@theta
 scenarios={'shared_activity':[np.array([1.5,1.5]),np.array([.5,.5])],'no_activity':[np.ones(2),np.ones(2)],'gene_activity':[np.array([1.5,.5]),np.array([.5,1.5])]}
 results={};sampling_results={};bound_changes=[]
 for name,effect in scenarios.items():
  ys=[np.rint((q@theta)*e).astype(float) for q,e in zip(qs,effect)];masks=[np.ones_like(y,dtype=bool) for y in ys];prior=np.mean([y.mean(0) for y in ys],axis=0);rows={}
  for scope in ['none','shared','gene']:
   post=fit_variational(qs,ys,masks,prior,scope=scope,steps=500);delta=np.diff(post.trace);assert delta.min()>-1e-8
   value=predict_mean(query,post);rows[scope]=dict(profile_mean=post.mean.tolist(),constructed_mean_MSE=float(np.mean((value-truth)**2)),source_activity=(post.source_shape/post.source_rate).tolist(),ELBO_first=post.trace[0],ELBO_last=post.trace[-1],smallest_bound_change=float(delta.min()))
   # A new-source mean must not copy the posterior activity of a fitting source.
   before=predict_mean(query,post);post.source_shape*=100;np.testing.assert_array_equal(before,predict_mean(query,post))
  results[name]=rows
  sampling_results[name]={}
  for scope in ['none','shared','gene']:
   samples=sample_posterior(qs,ys,masks,prior,scope=scope,burn=300,draws=1500,seed=405,rescale=True)
   expected=samples.mean(0);sampling_results[name][scope]=dict(profile_mean=expected.tolist(),constructed_mean_MSE=float(np.mean((query@expected-truth)**2)),posterior_total_lag1=float(np.corrcoef(samples.sum((1,2))[:-1],samples.sum((1,2))[1:])[0,1]))
 # Conditional shape identifiability: full overlap versus disconnected profiles.
 disconnected=[np.array([[1.,0.],[1.,0.]]),np.array([[0.,1.],[0.,1.]])];alt=theta*np.array([[1.5],[.5]])
 for a,b in zip(conditional_probabilities(disconnected,theta),conditional_probabilities(disconnected,alt)):np.testing.assert_allclose(a,b,rtol=1e-13)
 fullJ=conditional_jacobian(qs,theta);disJ=conditional_jacobian(disconnected,theta);np.testing.assert_allclose(fullJ@theta.ravel(),0,atol=1e-14)
 ranks=dict(overlapping=int(np.linalg.matrix_rank(fullJ,tol=1e-12)),disconnected=int(np.linalg.matrix_rank(disJ,tol=1e-12)),parameters=theta.size,global_scale_nullity=1,query_difference=float(np.linalg.norm(query@theta-query@alt)),meaning='Conditional shape ambiguity only; proper marginal priors can assign different probabilities.')
 assert ranks['overlapping']==theta.size-1 and ranks['disconnected']<theta.size-1
 # Missingness: masked values may not change inferred profiles.
 ys=[np.rint(q@theta) for q in qs];masks=[np.ones_like(y,dtype=bool) for y in ys];masks[0][0,0]=False;ys[0][0,0]=np.nan
 a=fit_variational(qs,ys,masks,np.array([60.,60.]),steps=100);ys[0][0,0]=1e9;b=fit_variational(qs,ys,masks,np.array([60.,60.]),steps=100);np.testing.assert_array_equal(a.mean,b.mean)
 # Scalar exact integration reveals approximation error; it is not tuned away.
 scalar_q=[np.array([[1.],[1.5]]),np.array([[.5],[1.5]])];scalar_y=[np.array([[80.],[120.]]),np.array([[10.],[30.]])];scalar_m=[np.ones_like(y,dtype=bool) for y in scalar_y];prior=np.array([50.])
 exact=scalar_exact_posterior([200,40],[2.5,2.],50.);vb=fit_variational(scalar_q,scalar_y,scalar_m,prior,steps=500)
 samples={}
 for enabled in [False,True]:
  draws=sample_posterior(scalar_q,scalar_y,scalar_m,prior,burn=500,draws=3000,seed=405,rescale=enabled)[:,0,0];samples[str(enabled)]=dict(mean=float(draws.mean()),variance=float(draws.var()),lag1=float(np.corrcoef(draws[:-1],draws[1:])[0,1]),mean_relative_error=float((draws.mean()-exact['mean'])/exact['mean']))
 oracle=dict(exact=exact,variational_mean=float(vb.mean[0,0]),variational_variance=float(vb.variance[0,0]),variational_relative_mean_error=float((vb.mean[0,0]-exact['mean'])/exact['mean']),gibbs=samples,interpretation='One fixed constructed oracle and seed; not a general mixing theorem or real-data gain.')
 # Independent change-of-variables check of the global scale conditional.
 a0=np.ones_like(theta);b0=np.ones_like(theta)/60;source_e=np.array([[1.5],[.5]]);mass=theta.sum();psi=theta/mass;rates=source_e*mass;order=a0.sum()-source_e.size;A=(b0*psi).sum();B=rates.sum();constants=[]
 for radius in [100.,240.,500.]:
  t=psi*radius;e=rates/radius
  for q in qs:np.testing.assert_allclose((q@t)[None,:,:]*e[:,:,None],(q@theta)[None,:,:]*source_e[:,:,None],rtol=1e-13)
  prior_log=((a0-1)*np.log(t)-b0*t).sum()-e.sum();jacobian=(theta.size-1-source_e.size)*np.log(radius);gig=(order-1)*np.log(radius)-A*radius-B/radius;constants.append(float(prior_log+jacobian-gig))
 assert np.ptp(constants)<1e-10
 # General positive Gamma shapes and source shape, not only the exponential case.
 general=[];a0=np.full_like(theta,.7);b0=np.ones_like(theta)/40;kappa=2.3;order=a0.sum()-kappa*source_e.size;A=(b0*psi).sum();B=kappa*rates.sum()
 for radius in [100.,240.,500.]:
  tt=psi*radius;ee=rates/radius
  lp=((a0-1)*np.log(tt)-b0*tt).sum()+((kappa-1)*np.log(ee)-kappa*ee).sum();jac=(theta.size-1-source_e.size)*np.log(radius);gig=(order-1)*np.log(radius)-A*radius-B/radius;general.append(float(lp+jac-gig))
 assert np.ptp(general)<1e-10
 # Gene-specific scales require independent per-gene interweaving moves.
 gene_y=[np.column_stack((y[:,0],y[:,0]/2)) for y in scalar_y];gene_m=[np.ones_like(y,dtype=bool) for y in gene_y]
 gene_samples=sample_posterior(scalar_q,gene_y,gene_m,np.array([50.,25.]),scope='gene',burn=500,draws=3000,seed=405,rescale=True)
 gene_exact=[scalar_exact_posterior([200,40],[2.5,2.],50.)['mean'],scalar_exact_posterior([100,20],[2.5,2.],25.)['mean']]
 gene_oracle=dict(exact_means=gene_exact,sample_means=gene_samples[:,0,:].mean(0).tolist(),scope='independent per-gene exact scale conditionals',seed=405,draws=3000)
 result=dict(status='CONSTRUCTED_MECHANISM_AND_INFERENCE_CHECKS',synthetic=True,real_dataset_reads=0,real_fits=0,scope='Fixed invented morphology matrices, positive prior, conditional mean targets; not full H-to-mixture identification.',scenarios=results,sampling_scenarios=sampling_results,gene_scale_oracle=gene_oracle,conditional_information=ranks,scalar_posterior_oracle=oracle,rescaling_density_constant_range=float(np.ptp(constants)),masked_value_invariance='PASS',new_source_activity_separation='PASS',seconds=time.monotonic()-started,source_pins=[])
 for path in [Path(__file__),ROOT/'tools/research_hub_20261016/shared_morphology_construction_v047.py']:
  b=path.read_bytes();result['source_pins'].append(dict(path=path.relative_to(ROOT).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
 destination=ROOT/'work/research_hub_20261016/shared_morphology_construction_v047_checks.json';destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(dict(status=result['status'],scenario_MSE={k:{s:v['constructed_mean_MSE'] for s,v in a.items()} for k,a in results.items()},sampling_MSE={k:{s:v['constructed_mean_MSE'] for s,v in a.items()} for k,a in sampling_results.items()},gene_scale_oracle=gene_oracle,ranks=ranks,oracle=oracle,seconds=result['seconds']),indent=2))
if __name__=='__main__':main()
