"""Tiny constructed CPU checks only; no model, original weights or real data."""
import hashlib
import json
from pathlib import Path
import time
import torch
from work.research_hub_20261016 import d405_conditional_gate_solver_v040 as S

T=lambda x:torch.tensor(x,dtype=torch.float64)


def main():
    torch.set_num_threads(1);started=time.perf_counter();checks=[]
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,FloatingPointError):ck(name,True)
        else:raise AssertionError(name)
    hidden=T([[.2,-.1],[1.,2.],[-1.,.4]])
    q=T([[.7,.2,.1],[.1,.8,.1],[.2,.3,.5]])
    weights=T([.1,.05,.4]);C=T([[.2,-.1,.1],[-.2,.3,-.1],[.1,.2,.3]])
    problem=S.prepare_gate_problem(hidden,q,weights,ridge=.03)
    c=C.clone().requires_grad_();logp=torch.log_softmax(problem['x']@c.T,1)
    direct=-(weights[:,None]*q*logp).sum()+.03*c.square().sum()
    oracle=torch.autograd.grad(direct,c,create_graph=True)[0]
    value,g,p=S.gate_value_gradient(C,problem)
    ck('exact_objective_and_gradient_against_independent_autograd',torch.allclose(value,direct,atol=1e-15,rtol=1e-15) and torch.allclose(g,oracle,atol=1e-15,rtol=1e-15))
    V=T([[.4,-.1,.3],[.1,.2,-.2],[-.3,.1,.2]])
    oracle_hvp=torch.autograd.grad((oracle*V).sum(),c)[0]
    hvp=S.gate_hvp(V,p,problem)
    ck('exact_matrix_free_Hessian_against_autograd',torch.allclose(hvp,oracle_hvp,atol=1e-14,rtol=1e-14) and float((V*hvp).sum())>=0)
    ck('trace_Lipschitz_bounds_direction_curvature',float((V*hvp).sum())<=float(problem['L']*V.square().sum())+1e-14)
    gauge=S.prepare_gate_problem(hidden,q,weights,ridge=0.)
    _,_,gp=S.gate_value_gradient(C,gauge); common=T([[.3,-.2,.1]]).repeat(3,1)
    ck('zero_ridge_softmax_common_logit_gauge_is_singular',float(S.gate_hvp(common,gp,gauge).abs().max())<1e-14)
    # Exact two-class intercept solution (common softmax gauge fixed by initial0).
    spec=S.GateSolveSpec(outer_steps=24,qp_steps=32,normalized_tolerance=1e-10)
    two=S.solve_conditional_gate(T([[0.],[0.]]),T([[.8,.2],[.8,.2]]),T([.1,.7]),
        T([[0.],[0.]]),T([0.,0.]),parameter_bound=3.,ridge=0.,spec=spec)
    ck('two_class_analytic_soft_label_intercept_optimum',torch.allclose(two['b'],T([.5*torch.log(T([4.]))[0],-.5*torch.log(T([4.]))[0]]),atol=1e-7,rtol=1e-7) and two['receipt']['after']<two['receipt']['before'])
    boundary=S.solve_conditional_gate(T([[0.]]),T([[1.,0.]]),T([.3]),T([[0.],[0.]]),T([0.,0.]),parameter_bound=.2,ridge=0.,spec=spec)
    ck('box_boundary_optimum_nonzero_unconstrained_gradient',torch.allclose(boundary['b'],T([.2,-.2]),atol=1e-12,rtol=0) and boundary['receipt']['residual']['box_linear_residual']<1e-12)
    # N0 omission does not reweight positive rows or change caller tensors.
    mask=torch.tensor([True,False,True]);qcopy=q.clone();wcopy=weights.clone()
    collapsed=S.prepare_gate_problem(hidden,q,weights,ridge=.03,positive_N=mask)
    explicit=S.prepare_gate_problem(hidden,q,weights*mask,ridge=.03)
    cv,cg,cp=S.gate_value_gradient(C,collapsed);ev,eg,ep=S.gate_value_gradient(C,explicit)
    ck('N0_omission_keeps_original_weights_no_renormalization',torch.equal(collapsed['weights'],T([.1,0.,.4])) and torch.equal(cv,ev) and torch.equal(cg,eg) and torch.equal(q,qcopy) and torch.equal(weights,wcopy))
    out=S.solve_conditional_gate(hidden,q,weights,C[:,:-1],C[:,-1],parameter_bound=2.,ridge=.03,positive_N=mask,spec=S.GateSolveSpec(outer_steps=6,qp_steps=16))
    ck('actual_ideal_CE_plus_weight_and_bias_ridge_monotone_finite_work',out['receipt']['after']<=out['receipt']['before'] and all(h['objective_after']<=h['objective_before'] for h in out['receipt']['history']) and out['receipt']['work']['hessian_vector_products']<=6*16*2)
    ck('FP64_candidate_is_not_claimed_actual_FP32_teacher_acceptance',out['receipt']['actual_FP32_full_teacher_acceptance']=='REQUIRED_NOT_EXECUTED' and out['W'].dtype==torch.float64)
    zero=S.solve_conditional_gate(hidden,q,torch.zeros(3,dtype=torch.float64),C[:,:-1],C[:,-1],parameter_bound=2.,ridge=0.)
    ck('all_zero_weights_no_division_or_fabricated_information',torch.equal(zero['C'],C) and zero['receipt']['status']=='NO_CONDITIONAL_INFORMATION' and zero['receipt']['reference_energy']==0.)
    prior=S.solve_conditional_gate(hidden,q,torch.zeros(3,dtype=torch.float64),C[:,:-1],C[:,-1],parameter_bound=2.,ridge=.03)
    ck('all_zero_weights_positive_ridge_prior_only',prior['receipt']['status'].startswith('PRIOR_ONLY_') and float(prior['C'].abs().max())<1e-6)
    empty=S.solve_conditional_gate(torch.empty(0,2,dtype=torch.float64),torch.empty(0,3,dtype=torch.float64),torch.empty(0,dtype=torch.float64),C[:,:-1],C[:,-1],parameter_bound=2.,ridge=0.)
    ck('empty_N_has_explicit_constant_objective',torch.equal(empty['C'],C) and empty['receipt']['rows']==0)
    huge=S.solve_conditional_gate(T([[1000.,1000.],[1000.,1000.]]),T([[.9,.05,.05],[.9,.05,.05]]),T([.01,.3]),torch.zeros(3,2,dtype=torch.float64),torch.zeros(3,dtype=torch.float64),parameter_bound=2.,ridge=0.,spec=S.GateSolveSpec(outer_steps=6,qp_steps=16))
    ck('large_degenerate_hidden_curvature_scaled_feasible_descent',huge['receipt']['after']<huge['receipt']['before'] and huge['receipt']['lipschitz_trace_bound']>1e5 and bool((huge['C'].abs()<=2.).all()))
    reject('invalid_q_fail_closed',lambda:S.prepare_gate_problem(hidden,q*2,weights,ridge=0.))
    reject('negative_weights_fail_closed',lambda:S.prepare_gate_problem(hidden,q,-weights,ridge=0.))
    reject('nonfinite_hidden_fail_closed',lambda:S.prepare_gate_problem(hidden*float('nan'),q,weights,ridge=0.))
    reject('invalid_box_incumbent_fail_closed',lambda:S.solve_conditional_gate(hidden,q,weights,C[:,:-1],C[:,-1],parameter_bound=.01,ridge=0.))
    paths=[Path(__file__),Path(__file__).with_name('d405_conditional_gate_solver_v040.py')]
    result=dict(schema='d405.conditional_gate_solver_constructed.v040',status='PASS',count=len(checks),checks=checks,
        elapsed_seconds=time.perf_counter()-started,model_loads=False,real_arrays=False,real_fits=False,
        prior_attempts=[dict(status='FAILED_BOUNDARY_RESIDUAL',reason='torch.where with scalar bounds used default FP32; fixed explicit full_like FP64 bounds in residual')],
        full_H_integration=False,actual_FP32_acceptance=False,scientific_status='Both full goals ACTIVE_UNPROVEN',
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    Path(__file__).with_name('d405_conditional_gate_solver_v040_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
