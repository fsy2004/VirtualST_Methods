"""Narrow cached-native/profile/atomic checks on constructed data only."""
import hashlib,json,time
from pathlib import Path
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016.d406_fit_control_v041 import FitControl,FitStopped
from work.research_hub_20261016.d407_native_profile_solver_v042 import NativeCache,fit_native_profile,original_probe

def fields_fixture():
    torch.manual_seed(131);fields=[]
    for j,n in enumerate((3,4)):
        h=C.CoreH(tuple('p%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.arange(n)%2),1).double(),torch.randn(n,3,dtype=torch.float64));y=(torch.arange(n*3).reshape(n,3).double()*13+j*7)%31;mask=torch.ones_like(y,dtype=torch.bool);mask[0,1]=False;y[~mask]=float('nan');fields.append(C.CoreCounts(h,'p'+str(j),y,mask,'a'+str(j)))
    return fields

def run():
    start=time.monotonic();torch.set_num_threads(1);fields=fields_fixture();spec=C.CountFieldSpec(states=2,theta_ridge=.37,native_steps=12,native_qp_steps=4096,backtracks=10)
    support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,support,spec);theta,_=C.initial_parameters(fields,spec,prior,support);cache=NativeCache(C,fields,spec,trees,weights,FitControl());c,cert=cache.head(cache.priors(theta))
    old={k:v.detach().requires_grad_() for k,v in theta.items()};loss=C.native_objective(fields,old,c,spec,trees,weights);gg=torch.autograd.grad(loss,tuple(old.values()),allow_unused=True);value,g,parts=cache.gradient(theta,c);err=max(float((g[k]-(q if q is not None else torch.zeros_like(old[k]))).abs().max()) for k,q in zip(old,gg));assert abs(float(loss)-value)<1e-10 and err<1e-10
    reference=[C.detached(C.prior_field(f.h,theta,spec,t)) for f,t in zip(fields,trees)];candidate=C.project_theta({k:v+.001 for k,v in theta.items()},spec);expected=sum(a*C.augmented_prior_kl(ref,f.h,candidate,spec,t) for a,ref,f,t in zip(support,reference,fields,trees));got=cache.KL(reference,cache.priors(candidate),support);assert abs(float(expected)-got)<1e-11
    class Interrupted(FitControl):
        def check(self,phase,work=None):
            if phase=='native.profile.trial.before_accept':self.stop('BUDGET_EXHAUSTED',phase)
            return super().check(phase,work)
    ctrl=Interrupted()
    try:fit_native_profile(C,fields,['g0','g1','g2'],spec=spec,teacher_enabled=False,control=ctrl)
    except FitStopped as e:
        assert e.terminal=='BUDGET_EXHAUSTED' and e.accepted_state['outer']==-1
        assert all(torch.equal(e.accepted_state['theta'][k],theta[k]) for k in theta)
        assert torch.allclose(e.accepted_state['cN'],c,atol=1e-10,rtol=1e-10)
    else:raise AssertionError('atomic candidate publication injection not reached')
    out=fit_native_profile(C,fields,['g0','g1','g2'],spec=spec,teacher_enabled=False,control=FitControl());events=out['report']['native']['events'];assert out['report']['native']['final']<=out['report']['native']['initial'];assert all(e['after']<=e['trials'][-1]['held']+1e-10 for e in events if e['accepted']);assert not out['state']['provenance']['teacher_enabled']
    p=C.CountFieldNative(out['state']).predict(fields[0].h);assert p.shape==(3,3) and (p>=0).all()
    result=dict(status='PASS',seconds=time.monotonic()-start,max_cached_native_gradient_error=err,no_theta_penalty_exact=True,KL_error=abs(float(expected)-got),atomic_pair_retained=True,clean_teacher_ancestry_absent=True,native_initial=out['report']['native']['initial'],native_final=out['report']['native']['final'],source_sha256=hashlib.sha256(Path(__file__).with_name('d407_native_profile_solver_v042.py').read_bytes()).hexdigest(),Count_model_sha=C.producer_sha(),real_data_reads=0,real_fits=0,goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d407_native_profile_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
