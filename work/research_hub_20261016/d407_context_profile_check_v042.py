"""Tiny context native cache/cold composition/atomic metadata regression."""
import hashlib,json,time
from pathlib import Path
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d405_countfield_context_v040 as G
from work.research_hub_20261016.d406_fit_control_v041 import FitControl,FitStopped
from work.research_hub_20261016.d407_context_profile_solver_v042 import ContextCache,fit_context_profile
from work.research_hub_20261016.d407_safe_metadata_v042 import safe_metadata

def run():
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(72);fields=[]
    for j,n in enumerate((3,4)):
        h=C.CoreH(tuple('p%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.arange(n)%2),1).double(),torch.randn(n,3,dtype=torch.float64));y=(torch.arange(n*3).reshape(n,3).double()*13+j)%31;fields.append(C.CoreCounts(h,'p'+str(j),y,torch.ones_like(y,dtype=torch.bool),'a'+str(j)))
    ts=C.CountFieldSpec(states=2);spec=G.ContextSpec(width=4,heads=1,distill_steps=2,native_steps=6,native_qp_steps=4096);support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,ts) for f in fields];net=G.ContextNet(3,2,len(ts.metrics),spec);cache=ContextCache(C,net,fields,trees,weights,spec,FitControl());c,cert=cache.head(cache.features(),None)
    value=G.native_objective(net,c,fields,trees,weights,spec);expected=torch.autograd.grad(value,tuple(net.parameters()),allow_unused=True);got,g,_=cache.gradient(c);err=max(float((v-(e if e is not None else torch.zeros_like(v))).abs().max()) for v,e in zip(g,expected));assert abs(float(value)-got)<1e-10 and err<1e-10
    assert list(net.state_dict())==[n for n,_ in net.named_parameters()]
    class Interrupted(FitControl):
        def check(self,phase,work=None):
            if phase=='context.profile.trial.before_accept':self.stop('BUDGET_EXHAUSTED',phase)
            return super().check(phase,work)
    try:fit_context_profile(C,G,fields,['g0','g1','g2'],teacher_spec=ts,spec=spec,mode='clean',control=Interrupted())
    except FitStopped as e:
        assert e.terminal=='BUDGET_EXHAUSTED' and e.accepted_state['kind']=='context_native';saved=e.accepted_state;check=G.ContextNet(3,2,len(ts.metrics),spec);check.load_state_dict(saved['weights']);objective=G.native_objective(check,saved['cN'],fields,trees,weights,spec);assert abs(float(objective)-saved['objective'])<1e-10
    else:raise AssertionError('profile atomic injection not reached')
    out=fit_context_profile(C,G,fields,['g0','g1','g2'],teacher_spec=ts,spec=spec,mode='clean',control=FitControl());assert out['report']['optimizer']['native_attempts']<=6;assert out['state']['provenance']['teacher_bundle_identity'] is None;assert out['state']['provenance']['prefix_native_attempts']==1 and out['state']['spec']['native_steps']==6;assert out['report']['native']['final']<=out['report']['native']['initial']
    metadata=safe_metadata({'trust':float('inf'),'negative':-float('inf'),'bad':float('nan'),'value':.05});json.dumps(metadata,allow_nan=False);assert metadata['trust']=={'__nonfinite_float__':'+inf'} and metadata['value']==.05
    root=Path(__file__).parent;result=dict(status='PASS',seconds=time.monotonic()-start,cached_native_gradient_error=err,cold_prefix1_plus_profile_cap=True,atomic_pair_objective_coherent=True,clean_teacher_ancestry_absent=True,tagged_inf_preserved_without_model_change=True,source_sha256=hashlib.sha256((root/'d407_context_profile_solver_v042.py').read_bytes()).hexdigest(),safe_metadata_sha256=hashlib.sha256((root/'d407_safe_metadata_v042.py').read_bytes()).hexdigest(),real_data_reads=0,real_fits=0,goals='BOTH_ACTIVE_UNPROVEN');(root/'d407_context_profile_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
