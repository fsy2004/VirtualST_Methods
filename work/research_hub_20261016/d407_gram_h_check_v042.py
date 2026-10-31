"""Tiny Gram solves, original-box QP and exact objective decrease; no real data."""
import hashlib,json,time,types
from pathlib import Path
import torch
import itertools
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH
from work.research_hub_20261016.d407_gram_h_solver_v042 import GramMetric,solve_H_metric

def run():
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(92)
    X=torch.randn(4,5,dtype=torch.float64);X[3]=X[0];spec=C.CountFieldSpec(states=3,teacher_h_inner_steps=8)
    metric=GramMetric(types.SimpleNamespace(parts=[(X,[])]),[.25],spec);rhs=torch.randn(5,3,dtype=torch.float64)
    M=metric.delta*torch.eye(5,dtype=torch.float64)+.25*X.T@X
    got=metric.shifted_solve(rhs);ref=torch.linalg.solve(M+metric.rho*torch.eye(5,dtype=torch.float64),rhs)
    assert torch.allclose(got,ref,atol=1e-10,rtol=1e-10)
    x=torch.zeros(5,3,dtype=torch.float64);grad=torch.randn_like(x);z,info=metric.proposal(x,grad,1.,2.,sweeps=256)
    # Strong same-original-coordinate box QP comparator, not a reduced-box proxy.
    expected=[]
    for j in range(3):
        best=None;best_value=float('inf');g=grad[:,j]
        for status in itertools.product((-1,0,1),repeat=5):
            free=[i for i,v in enumerate(status) if v==0];active=[i for i,v in enumerate(status) if v!=0];v=torch.tensor([2.*q for q in status],dtype=torch.float64)
            if free:
                A=M[free][:,free];rhs=-g[free]
                if active:rhs=rhs-M[free][:,active]@v[active]
                v[free]=torch.linalg.solve(A,rhs)
            if v.abs().max()>2.+1e-8:continue
            val=float(g@v+.5*v@M@v)
            if val<best_value:best=v;best_value=val
        expected.append(best)
    expected=torch.stack(expected,1);objective=lambda v:float((grad*v).sum()+.5*(v*(M@v)).sum())
    err=objective(z)-objective(expected);assert (z.abs()<=2).all() and err<2e-5,(err,info)
    truncated,tinfo=metric.proposal(x,grad,1.,2.,sweeps=1);assert (truncated.abs()<=2).all() and tinfo['sweeps']==1 and not tinfo['converged']
    # Actual tree objective and original constraints for finite proposals.
    fields=[]
    for j,n in enumerate((3,4)):
        h=C.CoreH(tuple('a%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.arange(n)%2),1).double(),torch.randn(n,4,dtype=torch.float64))
        fields.append(C.CoreCounts(h,'p'+str(j),torch.arange(n*3).reshape(n,3).double()%3,torch.ones(n,3,dtype=torch.bool),'a'+str(j)))
    weights,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,weights,spec);theta,c=C.initial_parameters(fields,spec,prior,weights)
    stats=H.compress_posterior([C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)],trees)
    old,before=H.solve_H(C,fields,stats,theta,spec,trees,weights,H.Budget(spec));new,report=solve_H_metric(C,fields,stats,theta,spec,trees,weights,H.Budget(spec))
    assert report['final']<=report['initial'] and all(e['after']<=e['before'] for e in report['events'])
    assert torch.allclose(new['edge'],C.project_interactions(new['edge'],spec),atol=1e-12,rtol=1e-12) and new['unary'].abs().max()<=spec.theta_bound
    result=dict(status='PASS',seconds=time.monotonic()-start,woodbury_max_error=float((got-ref).abs().max()),box_QP_objective_excess=err,truncated_ADMM_converged=tinfo['converged'],old_H_final=before['final'],metric_H_final=report['final'],old_H_gap=before['gap']['gap'],metric_H_gap=report['gap']['gap'],source_sha256=hashlib.sha256(Path(__file__).with_name('d407_gram_h_solver_v042.py').read_bytes()).hexdigest(),real_data_reads=0,real_fits=0,scope='TINY_LINEAR_SOLVE_BOX_QP_AND_FINITE_TREE_OBJECTIVE',goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d407_gram_h_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
