"""Bounded invented float64 CPU contracts only; no real data/fits or scores."""
import hashlib
import itertools
import json
from pathlib import Path
import torch
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate as qc, local_box_certificate as lc

T=lambda x: torch.tensor(x,dtype=torch.float64)


def value(a,H,r,c): return torch.einsum('gi,gij,gj->g',a,H,a)-2*(a*r).sum(1)+c


def exact_box(H,r,lo,hi):
    """Independent exhaustive active-set solution for tiny positive definite QP."""
    best=float('inf')
    D=len(r)
    for state in itertools.product((-1,0,1),repeat=D):
        free=[i for i,s in enumerate(state) if s==0]
        fixed=[i for i,s in enumerate(state) if s!=0]
        a=torch.zeros(D,dtype=torch.float64)
        for i in fixed: a[i]=lo[i] if state[i]<0 else hi[i]
        if free:
            a[free]=torch.linalg.solve(H[free][:,free],r[free]-H[free][:,fixed]@a[fixed])
        if bool(((a>=lo-1e-12)&(a<=hi+1e-12)).all()):
            best=min(best,float(a@H@a-2*r@a))
    return best


def main():
    torch.set_num_threads(1)
    checks=[]
    def done(name): checks.append(name)
    H=T([[[2.,.3],[.3,1.]]]); r=T([[1.,4.]]); c=T([20.]); a=T([[.2,.7]])
    kw=dict(reference_amplitude=1.,observed_entries=torch.tensor([3]))
    cert=qc(a,H,r,c,0.,1.,**kw)
    optimum=exact_box(H[0],r[0],T([0.,0.]),T([1.,1.]))+float(c[0])
    excess=float(value(a,H,r,c)[0])-optimum
    assert 0<=excess<=float(cert['guarded_excess_upper_bound'][0])
    done('independent_active_set_exact_constrained_excess_upper_bound')
    # Analytic boundary KKT optimum: unconstrained root lies outside box.
    b=qc(T([[0.,1.]]),T([[[1.,0.],[0.,1.]]]),T([[-2.,3.]]),T([13.]),0.,1.,reference_amplitude=1.)
    assert float(b['gap'][0])==0.
    done('boundary_nonzero_gradient_exact_stationarity')
    tight=qc(T([[1.]]),T([[[1.]]]),T([[2.]]),T([4.]),0.,100000.,
             reference_amplitude=1.,ridge_lower_bound=T([1.]))
    assert float(tight['guarded_excess_upper_bound'][0])>=1.
    assert float(tight['guarded_excess_upper_bound'][0])<1.000001
    assert float(tight['guarded_FW_upper_bound'][0])>100000.
    for candidate in (T([[.2,.7]]),T([[0.,1.]]),T([[1.,0.]])):
        tight=qc(candidate,H,r,c,0.,1.,reference_amplitude=1.,ridge_lower_bound=T([.5]))
        ex=float(value(candidate,H,r,c)[0])-optimum
        assert ex<=float(tight['guarded_excess_upper_bound'][0])+1e-14
    done('guaranteed_positive_ridge_box_minorant_removes_large_U_conservatism')
    # Original unequal source entry weights, missing values ignored, ridge once.
    X=T([[1.,0.],[.4,.6],[0.,1.]])
    Y=T([[0.,2.],[4.,float('nan')],[1.,5.]])
    mask=torch.isfinite(Y); W=mask*T([[.125],[.125],[.25]])
    yy=torch.where(mask,Y,torch.zeros_like(Y)); lam=.03
    hm=torch.einsum('ng,ni,nj->gij',W,X,X)+lam*torch.eye(2,dtype=torch.float64)[None]
    rm=torch.einsum('ng,ni->gi',W*yy,X); cm=(W*yy.square()).sum(0)
    am=T([[.3,.5],[1.,.9]]).requires_grad_()
    direct=(W*(X@am.T-yy).square()).sum()+lam*am.square().sum()
    grad=torch.autograd.grad(direct,am)[0]
    masked=qc(am.detach(),hm,rm,cm,0.,6.,reference_amplitude=1.,observed_entries=mask.sum(0))
    assert torch.allclose(grad,masked['gradient'],atol=1e-15,rtol=1e-15)
    assert torch.allclose(value(am.detach(),hm,rm,cm).sum(),direct)
    assert int(masked['summary']['observed_entries_sum'])==5
    done('original_masks_unequal_source_weights_and_ridge_units')
    zero=qc(T([[.8,.2]]),H,torch.zeros_like(r),T([0.]),0.,1.,reference_amplitude=1.)
    assert float(zero['reference_energy'][0])>0 and float(zero['summary']['normalized_sum'])>0
    done('all_zero_counts_nonzero_incumbent_is_not_converged')
    flat=qc(T([[.8,.2]]),torch.zeros_like(H),torch.zeros_like(r),T([0.]),0.,1.,reference_amplitude=1.)
    assert float(flat['summary']['normalized_sum'])==0
    rank=qc(T([[.2,.7]]),T([[[1.,1.],[1.,1.]]]),T([[1.,1.]]),T([1.]),0.,1.,reference_amplitude=1.)
    rank_excess=(.9-1.)**2
    assert float(rank['guarded_excess_upper_bound'][0])>=rank_excess
    done('rank_deficient_and_identically_flat_without_positive_ridge')
    for scale in (1e-12,1e-5,13.,1e12):
        q=qc(a,H*scale,r*scale,c*scale,0.,1.,**kw)
        assert torch.allclose(q['summary']['normalized_sum'],cert['summary']['normalized_sum'],rtol=1e-13,atol=0)
    for copies in (2,257):
        q=qc(a.repeat(copies,1),H.repeat(copies,1,1)/copies,r.repeat(copies,1)/copies,c.repeat(copies)/copies,0.,1.,reference_amplitude=1.)
        assert torch.allclose(q['summary']['normalized_sum'],cert['summary']['normalized_sum'],rtol=1e-13,atol=0)
        assert torch.allclose(q['summary']['maximum_output_normalized'],cert['summary']['maximum_output_normalized'],rtol=1e-13,atol=0)
    done('objective_scaling_and_257_output_replication_no_1_over_G_false_convergence')
    # Near-perfect large-count expanded quadratic is cancellation sensitive;
    # denominator is independently positive, numerical gap guard is explicit.
    cancellation=qc(T([[1e8+1.]]),T([[[1.]]]),T([[1e8]]),T([1e16]),0.,2e8,reference_amplitude=1.)
    assert float(cancellation['numerical_gap_guard'][0])>0
    assert float(cancellation['reference_energy'][0])>=1e16
    done('large_count_cancellation_guard_and_loss_independent_scale')
    # exp native Walsh scalar toy, exact local derivative; caller chooses scale.
    theta=T([[.3]]).requires_grad_(); loss=(theta.exp()-2.).square().sum()
    g=torch.autograd.grad(loss,theta)[0]
    local=lc(theta.detach(),g,-1.,1.,step=T([.1]),reference_energy=T([4.]),objective_unit=T([1.]))
    assert 'NO_global' in local['scope'] and float(local['feasible_linear_descent'][0])>0
    assert float(((theta.detach()+local['projected_delta']).exp()-2.).square())<float(loss)
    for copies in (1,257):
        q=lc(theta.detach().repeat(copies,1),g.repeat(copies,1)/copies,-1.,1.,step=T([.1*copies]).repeat(copies),reference_energy=T([4./copies]).repeat(copies),objective_unit=T([1./copies]).repeat(copies))
        assert torch.allclose(q['summary']['normalized_sum'],local['summary']['normalized_sum'],rtol=1e-13,atol=0)
        assert torch.allclose(q['summary']['maximum_relative_projected_step'],local['summary']['maximum_relative_projected_step'],rtol=1e-13,atol=0)
    at_zero=lc(T([[0.]]),T([[0.]]),-1.,1.,step=T([1.]),reference_energy=T([0.]),objective_unit=T([1.]))
    assert float(at_zero['summary']['reference_energy_sum'])==1.
    # Negative curvature stationary maximum: honest first-order residual is zero.
    maximum=lc(T([[0.]]),T([[0.]]),-1.,1.,step=T([1.]),reference_energy=T([0.]),objective_unit=T([1.]))
    assert float(maximum['summary']['normalized_sum'])==0 and 'NO_global' in maximum['scope']
    done('nonlinear_feasible_descent_zero_loss_scale_replication_and_stationary_maximum_scope')
    invalid=[lambda:qc(a,T([[[-1.,0.],[0.,1.]]]),r,c,0.,1.,**kw),
             lambda:qc(a,T([[[1.,2.],[0.,1.]]]),r,c,0.,1.,**kw),
             lambda:qc(a,H,r,T([float('nan')]),0.,1.,**kw),
             lambda:qc(a,H,r,c,.5,1.,**kw),
             lambda:qc(a,H,r,c,0.,1.,reference_amplitude=0.),
             lambda:qc(a,torch.zeros_like(H),r,T([0.]),0.,1.,reference_amplitude=1.),
             lambda:qc(a,H,r,c,0.,1.,reference_amplitude=1.,ridge_lower_bound=T([3.])),
             lambda:lc(a,r,0.,1.,step=0.,reference_energy=c,objective_unit=T([1.])),
             lambda:lc(a,r,0.,1.,step=1.,reference_energy=c,objective_unit=T([0.]))]
    for f in invalid:
        try: f()
        except ValueError: pass
        else: raise AssertionError('invalid input accepted')
    done('indefinite_asymmetric_nonfinite_infeasible_zero_scale_invalid_inputs_rejected')
    paths=[Path(__file__),Path(__file__).with_name('d405_native_certificates_v040.py')]
    result=dict(schema='d405.native_certificate_constructed_checks.v040',status='PASS',
        checks=checks,count=len(checks),real_data=False,real_fits=False,held_scores=False,
        scientific_status='Both full goals ACTIVE_UNPROVEN; numerical enabler only',
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    Path(__file__).with_name('d405_native_certificates_v040_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
