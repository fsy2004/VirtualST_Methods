"""Constructed integrated new-mode atomic publication/rollback check."""
import hashlib,json,time
from pathlib import Path
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
from work.research_hub_20261016.d406_fit_control_v041 import FitControl,FitStopped

def run():
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(913)
    spec=C.CountFieldSpec(states=2,teacher_h_solver='gram_metric_moments',teacher_steps=2,teacher_h_inner_steps=3)
    fields=[]
    for j,n in enumerate((3,4)):
        h=C.CoreH(tuple('p%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.zeros(n)),1).double(),torch.randn(n,3,dtype=torch.float64))
        fields.append(C.CoreCounts(h,'p'+str(j),(torch.arange(n*3).reshape(n,3).double()+j)%7,torch.ones(n,3,dtype=torch.bool),'a'+str(j)))
    weights,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,weights,spec);theta,c=C.initial_parameters(fields,spec,prior,weights)
    class Interrupted(FitControl):
        def check(self,phase,work=None):
            if phase=='teacher.pqn.atomic.before_accept':self.stop('BUDGET_EXHAUSTED',phase)
            return super().check(phase,work)
    control=Interrupted()
    try:H.fit_teacher_atomic(C,fields,theta,c,spec,trees,weights,prior,control)
    except FitStopped as e:
        assert e.terminal=='BUDGET_EXHAUSTED' and e.accepted_state['iteration']==-1
        assert all(torch.equal(e.accepted_state['theta'][k],theta[k]) for k in theta) and torch.equal(e.accepted_state['cT'],c)
    else:raise AssertionError('injection did not exercise atomic outer publication')
    out_theta,out_c,report=H.fit_teacher_atomic(C,fields,theta,c,spec,trees,weights,prior,FitControl())
    assert report['final']<=report['initial'] and all(e['after']<=report['initial'] for e in report['events'])
    assert report['optimizer']['mode']=='gram_metric_moments' and spec.teacher_h_solver=='gram_metric_moments'
    assert C.teacher_relevant_spec(spec)['d407_gram_h_solver_v042.py_sha256']
    root=Path(__file__).parent
    result=dict(status='PASS',seconds=time.monotonic()-start,source_sha256=hashlib.sha256((root/'d406_teacher_H_solver_v041.py').read_bytes()).hexdigest(),count_sha256=hashlib.sha256((root/'d405_countfield_whole_v040.py').read_bytes()).hexdigest(),atomic_interruption='initial_theta_and_emission_retained',report=report,real_data_reads=0,real_fits=0,goals='BOTH_ACTIVE_UNPROVEN')
    # Reports contain only scalar metadata here.
    (root/'d407_metric_atomic_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='report'}))
if __name__=='__main__':run()
