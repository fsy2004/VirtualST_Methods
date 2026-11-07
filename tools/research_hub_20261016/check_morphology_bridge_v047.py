"""End-to-end constructed H-to-native checks and exact scope posterior oracle."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016.shared_morphology_adaptive_v047 import *
from tools.research_hub_20261016.morphology_bridge_v047 import *

def bags_from_fraction(fractions,style,tokens=20):
 bags=[]
 for p in fractions:
  n=int(round(p*tokens));x=np.zeros((tokens,2));x[:n,0]=2.;x[:,1]=style;bags.append(x)
 return np.stack(bags)

def scope_summary(result):
 return {s:float(sum(p for p,m in zip(result['model_probability_rb'],result['models']) if m['scope']==s)) for s in ['none','shared','gene']}

def main():
 start=time.monotonic();models=model_prior();record=dict(synthetic=True,real_data_reads=0,real_fits=0,prior=models,seed=405)
 # Conditional model probabilities independently integrated over source activity.
 q=[np.array([[1.],[1.5]]),np.array([[.5],[1.5]])];y=[np.array([[8.],[12.]]),np.array([[1.],[3.]])];m=[np.ones_like(a,dtype=bool) for a in y];theta=np.array([[5.]])
 probabilities,T,V=conditional_model_weights(q,theta,y,m,models);independent=[]
 for model in models:
  if model['scope']=='none':independent.append(-float(V.sum()));continue
  k=model['kappa'];value=0.
  for td,vd in zip(T.ravel(),V.ravel()):
   mode=np.log((k+td)/(k+vd));offset=(k+td)*mode-(k+vd)*np.exp(mode)
   z,err=quad(lambda u:np.exp((k+td)*u-(k+vd)*np.exp(u)-offset),-40,30,epsabs=1e-11,epsrel=1e-11)
   value+=k*np.log(k)-gammaln(k)+offset+np.log(z)
  independent.append(value)
 logw=np.log([m['prior'] for m in models])+independent;reference=np.exp(logw-logsumexp(logw));np.testing.assert_allclose(probabilities,reference,rtol=1e-9,atol=1e-12)
 record['conditional_model_probability_error']=float(np.max(np.abs(probabilities-reference)))
 # Full scalar evidence: includes Gamma normalizers and the no-activity atom.
 scalar={}
 for name,counts in [('varying',([80,120],[10,30])),('constant',([80,120],[40,120]))]:
  ys=[np.asarray(a,dtype=float)[:,None] for a in counts];exact=exact_scalar_average([sum(a) for a in counts],[2.5,2.],50.,models=models);result=sample_average(q,ys,m,np.array([50.]),burn=500,draws=3000,seed=405,models=models)
  scalar[name]=dict(exact_mean=exact['mean'],sample_mean=float(result['theta_mean'][0,0]),relative_mean_error=float(result['theta_mean'][0,0]/exact['mean']-1),maximum_model_probability_error=float(np.max(np.abs(result['model_probability_rb']-exact['model_probabilities']))),exact_probabilities=exact['model_probabilities'],sample_probabilities=result['model_probability_rb'].tolist())
 record['scalar_oracles']=scalar
 # Same fixed morphology witnesses, now source-only averaging rather than known scope.
 qs=[np.array([[.9,.1],[.7,.3],[.5,.5]]),np.array([[.5,.5],[.3,.7],[.1,.9]])];theta_true=np.array([[20.,100.],[100.,20.]]);query=np.column_stack((np.linspace(0,1,5),np.linspace(1,0,5)));truth=query@theta_true;scenarios={}
 for name,effect in [('shared',[[1.5,1.5],[.5,.5]]),('none',[[1,1],[1,1]]),('gene',[[1.5,.5],[.5,1.5]])]:
  ys=[np.rint((qq@theta_true)*ee) for qq,ee in zip(qs,effect)];masks=[np.ones_like(a,dtype=bool) for a in ys];prior=np.mean([a.mean(0) for a in ys],axis=0);result=sample_average(qs,ys,masks,prior,burn=500,draws=3000,seed=405,models=models)
  scenarios[name]=dict(constructed_mean_MSE=float(np.mean((query@result['theta_mean']-truth)**2)),scope_posterior=scope_summary(result),profile_mean=result['theta_mean'].tolist())
 record['adaptive_mechanism_witnesses']=scenarios
 # Convex projection oracle and its Frank-Wolfe dual gap.
 vertices=np.array([[0.,0.],[2.,0.],[0.,2.]]);points=np.array([[.5,.5],[2.,2.],[-1.,-1.]])
 weights,cert=simplex_coordinates(points,vertices);np.testing.assert_allclose(weights,np.array([[.5,.25,.25],[0,.5,.5],[1,0,0]]),atol=1e-12);assert cert['maximum_dual_gap']<1e-10;record['simplex_projection']=cert
 # End-to-end image bridge: only image tokens, source labels and source counts given.
 bags=[bags_from_fraction([.1,.3,.5],-10),bags_from_fraction([.5,.7,.9],10)];bw=[np.ones(b.shape[:2]) for b in bags]
 query_bags=[bags_from_fraction([0,0,0],7),bags_from_fraction([1,1,1],7)];query_w=[np.ones(b.shape[:2]) for b in query_bags];expected=np.concatenate([np.tile(theta_true[0],(3,1)),np.tile(theta_true[1],(3,1))]);ys=[np.rint(qq@theta_true*e) for qq,e in zip(qs,[1.5,.5])];masks=[np.ones_like(a,dtype=bool) for a in ys];prior=np.mean([a.mean(0) for a in ys],axis=0);bridge_results={}
 for mode in ['within_raw','pooled','case_centered']:
  bridge=fit_bridge(bags,bw,rank=1,mode=mode);fitting=[transform_bridge(b,w,bridge)[0] for b,w in zip(bags,bw)];queries=[transform_bridge(b,w,bridge)[0] for b,w in zip(query_bags,query_w)]
  result=sample_average(fitting,ys,masks,prior,burn=500,draws=3000,seed=405,models=models);prediction=np.concatenate([qq@result['theta_mean'] for qq in queries]);bridge_results[mode]=dict(constructed_mean_MSE=float(np.mean((prediction-expected)**2)),subspace=bridge.subspace.tolist(),fitting_weights=[a.tolist() for a in fitting],query_weights=[a.tolist() for a in queries],scope_posterior=scope_summary(result))
  if mode=='within_raw':
   candidates=[np.array([0,1]),np.array([1,0])];perm=min(candidates,key=lambda order:sum(np.linalg.norm(a[:,order]-b)**2 for a,b in zip(fitting,qs)))
   np.testing.assert_allclose([a[:,perm] for a in fitting],qs,atol=1e-12);np.testing.assert_allclose(queries[0][:,perm],np.tile([1,0],(3,1)),atol=1e-12);np.testing.assert_allclose(queries[1][:,perm],np.tile([0,1],(3,1)),atol=1e-12)
   np.testing.assert_allclose(queries[0]@result['theta_mean'],queries[0][:,perm]@result['theta_mean'][perm],rtol=1e-12)
   bridge_results[mode]['diagnostic_only_label_permutation']=perm.tolist()
   shifted=query_bags[0].copy();shifted[:,:,1]+=100;np.testing.assert_allclose(transform_bridge(shifted,query_w[0],bridge)[0],queries[0],atol=1e-12)
  if mode=='case_centered':np.testing.assert_allclose(queries[0],queries[1],atol=1e-12)
 record['image_to_native_witnesses']=bridge_results;record.update(status='CONSTRUCTED_SCOPE_AND_IMAGE_BRIDGE_CHECKS_COMPLETE',seconds=time.monotonic()-start,constructed_sampling_calls=8,limitations=['Finite model prior and one seed','Known separable geometry and orthogonal source appearance in image witness','Not actual encoder-token validation or real-data gain'],source_pins=[])
 for path in [Path(__file__),ROOT/'tools/research_hub_20261016/shared_morphology_adaptive_v047.py',ROOT/'tools/research_hub_20261016/morphology_bridge_v047.py',ROOT/'tools/research_hub_20261016/shared_morphology_construction_v047.py']:
  b=path.read_bytes();record['source_pins'].append(dict(path=path.relative_to(ROOT).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
 (ROOT/'work/research_hub_20261016/morphology_bridge_v047_checks.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(dict(status=record['status'],conditional_probability_error=record['conditional_model_probability_error'],scalar_oracles={k:{a:b for a,b in v.items() if 'probabilities' not in a} for k,v in scalar.items()},adaptive_witnesses=scenarios,image_to_native_MSE={k:v['constructed_mean_MSE'] for k,v in bridge_results.items()},seconds=record['seconds']),indent=2))
if __name__=='__main__':main()
