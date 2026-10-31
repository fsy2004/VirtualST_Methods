"""State-curvature matrix, original box and capped full-objective checks."""
import hashlib,itertools,json,time,types
from pathlib import Path
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016.d407_gram_h_solver_v042 import StateVarianceMetric

def run():
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(413)
    spec=C.CountFieldSpec(states=3);X=torch.randn(3,3,dtype=torch.float64);prob=torch.tensor([[.001,.899,.1],[.9,.099,.001],[.499,.5,.001]],dtype=torch.float64)
    compiled=types.SimpleNamespace(parts=[(X,[])],last_prior_nodes=[[prob]])
    metric=StateVarianceMetric(compiled,[[dict(mass=torch.tensor(1.,dtype=torch.float64))]],[1.],spec)
    rhs=torch.randn(3,3,dtype=torch.float64);got=metric.shifted_solve(rhs);errors=[];objectives=[]
    x=torch.zeros_like(rhs);grad=torch.randn_like(rhs);z,info=metric.proposal(x,grad,1.,2.,sweeps=256)
    for k in range(3):
        M=metric.delta[k]*torch.eye(3,dtype=torch.float64)+metric.U[k].T@metric.U[k];expected=torch.linalg.solve(M+metric.rho[k]*torch.eye(3,dtype=torch.float64),rhs[:,k]);errors.append(float((got[:,k]-expected).abs().max()))
        best=float('inf')
        for status in itertools.product((-1,0,1),repeat=3):
            v=torch.tensor([2.*s for s in status],dtype=torch.float64);free=[i for i,s in enumerate(status) if s==0];active=[i for i,s in enumerate(status) if s!=0]
            if free:
                b=-grad[free,k]
                if active:b=b-M[free][:,active]@v[active]
                v[free]=torch.linalg.solve(M[free][:,free],b)
            if v.abs().max()>2.+1e-8:continue
            best=min(best,float(grad[:,k]@v+.5*v@M@v))
        excess=float(grad[:,k]@z[:,k]+.5*z[:,k]@M@z[:,k])-best;objectives.append(excess)
    assert max(errors)<1e-10 and max(objectives)<2e-5,(errors,objectives,info)
    assert z.abs().max()<=2
    # Actual independent-node log partition categorical Hessian exhibits omitted gauge/contrast coupling.
    u=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    Hess=torch.autograd.functional.hessian(lambda v:C.tree_sum_product(v[None],torch.empty(0,2,2,dtype=torch.float64),[])['logZ'],u)
    contrast=torch.tensor([1.,-1.],dtype=torch.float64);gauge=torch.ones(2,dtype=torch.float64);D=torch.diag(torch.diag(Hess))
    assert abs(float(contrast@Hess@contrast)-2*float(contrast@D@contrast))<1e-12 and abs(float(gauge@Hess@gauge))<1e-12 and float(gauge@D@gauge)>0
    # Original boxes are not invariant to unary gauge centering.
    original=torch.tensor([2.,-2.,-2.]);assert original.abs().max()<=2 and (original-original.mean()).abs().max()>2
    h0=2*spec.theta_ridge/(3*spec.states);assert (metric.delta>=h0).all() and not torch.allclose(metric.U[0],metric.U[1])
    result=dict(status='PASS',seconds=time.monotonic()-start,max_shifted_solve_error=max(errors),max_box_QP_excess=max(objectives),categorical_cross_state_and_gauge_counterexample=True,original_box_gauge_counterexample=True,source_sha256=hashlib.sha256(Path(__file__).with_name('d407_gram_h_solver_v042.py').read_bytes()).hexdigest(),real_fits=0,real_data_reads=0,goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d407_state_metric_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
