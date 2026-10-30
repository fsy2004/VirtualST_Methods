"""D404 executable mathematical construction; float64 CPU, no real-data fit.

This is a finite field-correspondence mean, not a production fitter or study.
Only run_named_math_checks() executes below. Reference RNA is bank state;
query RNA occurs exclusively inside the named synthetic training-loss check.
"""
from pathlib import Path
import hashlib
import json
import math
import platform

import torch

DTYPE = torch.float64
SEED = 404
ROOT_TOL = 2e-13
WIDTH_TOL = 2e-13
D_MIN = 1e-8
LOGIT_BOUND = 12.0
STEPS = 4
ETA = 0.12


def tensor(value):
    return torch.tensor(value, dtype=DTYPE, device="cpu")


class _ImplicitRoot(torch.autograd.Function):
    """Backward of defining equation, NOT branchwise autodiff of bisection.

    a and m are fixed design constants. Forward is bounded and approximate.
    Caller qualifies residual/width/D before consuming any gradient.
    """
    @staticmethod
    def forward(ctx, delta, a, m, max_iter):
        logit_m = math.log(m / (1.0 - m))
        lo = logit_m - delta.max()
        hi = logit_m - delta.min()
        for _ in range(max_iter):
            mid = (lo + hi) / 2
            residual = (a * torch.sigmoid(mid + delta)).sum() - m
            if residual > 0:
                hi = mid
            else:
                lo = mid
        zeta = (lo + hi) / 2
        p = torch.sigmoid(zeta + delta)
        w = a * p * (1 - p)
        ctx.save_for_backward(w)
        width = hi - lo
        ctx.mark_non_differentiable(width)
        return zeta, width

    @staticmethod
    def backward(ctx, grad_zeta, grad_width):
        (w,) = ctx.saved_tensors
        return -grad_zeta * w / w.sum(), None, None, None


def project(relative_logits, a, prior, overlap, max_iter=96):
    """Return (P or None, qualification); all rows, null in column zero.

    P is a qualified approximation to the exact KL projection. Failed state
    is omitted by the caller, with its prior transferred to fallback.
    Split a reference column by splitting its prior, not changing its logit.
    """
    if not (0 <= overlap <= 1):
        raise ValueError("overlap must be in [0,1]")
    if a.requires_grad or prior.requires_grad:
        raise ValueError("a and prior are fixed design masses")
    if not torch.all(a > 0) or not torch.all(prior > 0):
        raise ValueError("positive design masses required")
    if abs(float(a.sum()) - 1) > 1e-12 or abs(float(prior.sum()) - 1) > 1e-12:
        raise ValueError("a and prior must each sum to one")
    z = relative_logits.clamp(-LOGIT_BOUND, LOGIT_BOUND)
    logk = z + prior.log()[None, :]
    real_cond = torch.softmax(logk[:, 1:], dim=1)
    if overlap in (0, 1):
        p = torch.full_like(a, overlap)
        return torch.cat((a[:, None] * (1-p[:, None]),
                          a[:, None] * p[:, None] * real_cond), dim=1), {
            "qualified": True, "endpoint": overlap, "residual": 0.0,
            "width": 0.0, "D": None}
    delta = torch.logsumexp(logk[:, 1:], dim=1) - logk[:, 0]
    zeta, width = _ImplicitRoot.apply(delta, a, overlap, max_iter)
    p = torch.sigmoid(zeta + delta)
    residual = (a*p).sum() - overlap
    d = (a*p*(1-p)).sum()
    qualified = (abs(float(residual.detach())) <= ROOT_TOL and
                 float(width) <= WIDTH_TOL and float(d.detach()) >= D_MIN)
    info = {"qualified": qualified, "endpoint": None,
            "residual": float(residual.detach()), "width": float(width),
            "D": float(d.detach())}
    if not qualified:
        return None, info
    return torch.cat((a[:, None]*(1-p[:, None]),
                      a[:, None]*p[:, None]*real_cond), dim=1), info


def q_and_gradient(P, cq, cr):
    """Symmetric real-only distortion and unconstrained full-P derivative."""
    real = P[:, 1:]
    r, c = real.sum(1), real.sum(0)
    q = r @ cq.square() @ r + c @ cr.square() @ c - 2*(real*(cq@real@cr.T)).sum()
    grad_real = (2*(cq.square()@r)[:, None] +
                 2*(cr.square()@c)[None, :] - 4*cq@real@cr.T)
    return q, torch.cat((torch.zeros_like(P[:, :1]), grad_real), dim=1)


def energy_and_gradient(P, U, cq, cr, a, prior, lam, rho, eps, null_cost=0.3):
    q, grad_q = q_and_gradient(P, cq, cr)
    c = P[:, 1:].sum(0)
    b = prior[1:]
    unary = torch.cat((torch.full_like(P[:, :1], null_cost), U), dim=1)
    # On endpoint faces 0*log(0) is zero, not NaN. The arbitrary zero
    # entropy derivative at absent coordinates is discarded by projection;
    # it is NOT an unconstrained derivative extending off that face.
    active = P > 0
    logratio = torch.where(active,
        P.clamp_min(torch.finfo(DTYPE).tiny).log()-a.log()[:, None]-prior.log()[None, :],
        torch.zeros_like(P))
    pearson = ((c-b).square()/b).sum()
    energy = (unary*P).sum() + lam*q + rho*pearson + eps*(P*logratio).sum()
    column_grad = torch.cat((torch.zeros_like(P[:, :1]),
                            (2*rho*(c-b)/b)[None, :].expand(P.shape[0], -1)), 1)
    entropy_grad = torch.where(active, logratio+1, torch.zeros_like(P))
    grad = unary + lam*grad_q + column_grad + eps*entropy_grad
    return energy, grad


def finite_coupling(U, cq, cr, a, prior, lam, rho, eps, overlap,
                    anchor_cost=None, max_iter=96):
    """Four prior-relative mirror steps; schedule is part of finite map."""
    cost = U if anchor_cost is None else U + anchor_cost
    z = -torch.cat((torch.full_like(U[:, :1], .3), cost), 1)/eps
    z = z.clamp(-LOGIT_BOUND, LOGIT_BOUND)
    P, info = project(z, a, prior, overlap, max_iter)
    records = [info]
    if P is None:
        return None, records
    if overlap == 0:
        return P, records
    for k in range(STEPS):
        _, grad = energy_and_gradient(P, U, cq, cr, a, prior,
                                      lam*((k+1)/STEPS), rho, eps)
        z = (z - ETA*grad).clamp(-LOGIT_BOUND, LOGIT_BOUND)
        P, info = project(z, a, prior, overlap, max_iter)
        records.append(info)
        if P is None:
            return None, records
    return P, records


def masked_transfer(P, a, bank_counts, bank_mask, fallback):
    """No renormalization of tiny observed mass; NaN missing values ignored."""
    values = torch.where(bank_mask, bank_counts, torch.zeros_like(bank_counts))
    q = P[:, 1:]/a[:, None]
    mask = bank_mask.to(DTYPE)
    observed_mass = q@mask
    return fallback*(1-observed_mass) + q@values


def relation(h, weight):
    differences = (h[:, None, :]-h[None, :, :]).abs().sum(-1)
    return torch.nn.functional.softplus(weight*differences).clamp(max=8)


def query_branches(query_h, bank, theta, fallback, overlap=.72, max_iter=96):
    """Lawful query API: H, saved count-bearing bank, theta and fallback.

    One bank scene and one H-only anchor start isolate the mathematical core.
    Scene/overlap/start priors are explicit; failed state mass stays fallback.
    No query RNA, target total or capture efficiency is accepted.
    """
    ref_h, counts, mask, prior = (bank[k] for k in ("h", "counts", "mask", "prior"))
    a = torch.full((query_h.shape[0],), 1/query_h.shape[0], dtype=DTYPE)
    U = theta[0]*(query_h[:, None, :]-ref_h[None, :, :]).square().sum(-1)
    cq, cr = relation(query_h, theta[4]), relation(ref_h, theta[4])
    # Unique H anchor in named fixtures; deterministic first-index ties only.
    iq = int(query_h[:, 0].argmin())
    ir = int(ref_h[:, 0].argmin())
    anchor_cost = (cq[:, iq, None]-cr[None, :, ir]).square()
    P, records = finite_coupling(U, cq, cr, a, prior, theta[1], theta[2],
                                 theta[3], overlap, anchor_cost, max_iter)
    local_P = a[:, None]*torch.softmax(torch.cat((torch.full_like(U[:, :1], -.3), -U), 1)
                                      /theta[3] + prior.log()[None, :], 1)
    local = masked_transfer(local_P, a, counts, mask, fallback)
    state_prior, fallback_prior = .7, .3
    if P is None or overlap == 0:
        # Failure branch does not differentiate failed solve/energy.
        return fallback, local, {"projection": records, "state_prior": 0.0,
                                 "fallback_prior": 1.0, "failed_state": P is None,
                                 "zero_overlap_fallback": overlap == 0}
    v = masked_transfer(P, a, counts, mask, fallback)
    q, _ = q_and_gradient(P, cq, cr)
    unary = (U*P[:, 1:]).sum()
    logit = -theta[5]*unary/overlap - theta[6]*q/(overlap**2) + .2*overlap
    logits = torch.stack((logit+math.log(state_prior),
                          theta[7]+math.log(fallback_prior)))
    weights = torch.softmax(logits, 0)
    joint = weights[0]*v + weights[1]*fallback
    return joint, local, {"projection": records, "failed_state": False,
                          "weights": weights.detach().tolist(),
                          "state_prior": state_prior, "fallback_prior": fallback_prior}


def query_mean(query_h, bank, theta, fallback, saved_gamma, overlap=.72):
    """Deployment mean; gamma must be a saved fitting-only scalar."""
    joint, local, _ = query_branches(query_h, bank, theta, fallback, overlap)
    return local + saved_gamma*(joint-local)


def profile_gamma(joint, local, training_counts, training_mask, W, ridge):
    """Exact bounded scalar minimizer for one prespecified all-gene group.

    W: declared dimensionless native weights (sum 1 over observed entries).
    ridge>0 is count^2, not an extra variance penalty. Danskin derivative
    holds ONLY for the returned full profiled penalized objective.
    """
    if ridge <= 0:
        raise ValueError("positive count-squared ridge required")
    observed = training_mask.to(DTYPE)
    weights = W*observed
    if bool((weights < 0).any()):
        raise ValueError("nonnegative risk weights required")
    y = torch.where(training_mask, training_counts, torch.zeros_like(training_counts))
    delta = joint-local
    gamma = ((weights*delta*(y-local)).sum()/
             ((weights*delta.square()).sum()+ridge)).clamp(0, 1)
    gamma = gamma.detach()  # Exact profile envelope; finite maps stay attached.
    mu = local+gamma*delta
    risk = (weights*(mu-y).square()).sum()
    return risk+ridge*gamma.square(), gamma, risk


def finite_difference(function, x, step=1e-5):
    out = torch.empty_like(x)
    for k in range(x.numel()):
        plus, minus = x.detach().clone(), x.detach().clone()
        plus.reshape(-1)[k] += step
        minus.reshape(-1)[k] -= step
        out.reshape(-1)[k] = (function(plus)-function(minus))/(2*step)
    return out


def error_pair(g, fd):
    return {"max_abs_error": float((g-fd).abs().max()),
            "max_scaled_error": float(((g-fd).abs()/(1+fd.abs())).max()),
            "analytic": g.detach().tolist(), "central_fd": fd.detach().tolist()}


def fixture():
    hq = tensor([[0., .1], [.9, .3], [1.2, 1.1]])
    bank = {"h": tensor([[0., 0.], [.8, .4], [1.3, 1.]]),
            "counts": tensor([[1., float('nan')], [10., 4.], [20., 8.]]),
            "mask": torch.tensor([[True, False], [True, True], [True, True]]),
            "prior": tensor([.2, .2, .3, .3])}
    theta = tensor([.8, .4, .12, .9, .7, .6, .4, -.2])
    fallback = tensor([[5., 3.], [5., 3.], [5., 3.]])
    return hq, bank, theta, fallback


def run_named_math_checks():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    results = {}
    hq, bank, theta, fallback = fixture()
    a = tensor([1/3]*3)
    prior = bank["prior"]
    U = theta[0]*(hq[:, None, :]-bank['h'][None, :, :]).square().sum(-1)
    cq, cr = relation(hq, theta[4]), relation(bank['h'], theta[4])
    P, records = finite_coupling(U, cq, cr, a, prior, *theta[1:4], .72)

    # 1. All native rows and split prior mass, including derivatives.
    ids = torch.tensor([0, 1, 1, 2])  # split original real column 1
    split_prior = tensor([.2, .2, .15, .15, .3])
    Ps, rs = finite_coupling(U[:, ids], cq, cr[ids][:, ids], a, split_prior,
                            *theta[1:4], .72)
    aggregated = torch.stack((Ps[:, 0], Ps[:, 1], Ps[:, 2]+Ps[:, 3], Ps[:, 4]), 1)
    v = masked_transfer(P, a, bank['counts'], bank['mask'], fallback)
    vs = masked_transfer(Ps, a, bank['counts'][ids], bank['mask'][ids], fallback)
    e, _ = energy_and_gradient(P, U, cq, cr, a, prior, *theta[1:4])
    es, _ = energy_and_gradient(Ps, U[:, ids], cq, cr[ids][:, ids], a,
                               split_prior, *theta[1:4])
    results['mass_and_split'] = {
        'row_mass_error': float((P.sum(1)-a).abs().max()),
        'overlap_error': abs(float(P[:, 1:].sum())-.72),
        'coupling_split_error': float((P-aggregated).abs().max()),
        'energy_split_error': abs(float(e-es)),
        'masked_transfer_split_error': float((v-vs).abs().max()),
        'qualification': records, 'split_qualification': rs}
    pvar = P.detach().clone().requires_grad_()
    q, dq = q_and_gradient(pvar, cq, cr)
    real = pvar[:, 1:]
    direct = (((cq[:, :, None, None]-cr[None, None, :, :]).square()) *
              real[:, None, :, None]*real[None, :, None, :]).sum()
    direct_grad = torch.autograd.grad(direct, pvar)[0]
    eg, analytic = energy_and_gradient(pvar, U, cq, cr, a, prior, *theta[1:4])
    autodiff_grad = torch.autograd.grad(eg, pvar)[0]
    results['analytic_P_gradient'] = {
        'Q_four_sum_error': abs(float(q-direct)),
        'Q_gradient_error': float((dq-direct_grad).abs().max()),
        'energy_gradient_error': float((analytic-autodiff_grad).abs().max()),
        'null_Q_gradient_max': float(dq[:, 0].abs().max()),
        'real_row_mass_diff_from_full_a': float((real.sum(1)-a).abs().max())}

    # 3. Named central-FD checks away from clipping/admission/profile ties.
    z = tensor([[.1,-.2,.4,.3],[-.3,.2,.5,-.1],[.4,.1,-.2,.6]]).requires_grad_()
    probe = tensor([[.3,-.4,.2,.1],[.2,.7,-.5,.6],[-.1,.4,.3,-.8]])
    def projection_scalar(t):
        p, _ = project(t, a, prior, .72)
        return (p*probe).sum()
    ag = torch.autograd.grad(projection_scalar(z), z)[0]
    results['projection_implicit_gradient'] = error_pair(ag, finite_difference(projection_scalar,z))
    tv = theta.clone().requires_grad_()
    def finite_scalar(t):
        u = t[0]*(hq[:,None,:]-bank['h'][None,:,:]).square().sum(-1)
        c1, c2 = relation(hq,t[4]), relation(bank['h'],t[4])
        p,_ = finite_coupling(u,c1,c2,a,prior,*t[1:4],.72)
        return (masked_transfer(p,a,bank['counts'],bank['mask'],fallback)*
                tensor([[.1,.4],[-.3,.6],[.8,-.2]])).sum()
    ag = torch.autograd.grad(finite_scalar(tv),tv)[0]
    results['finite_coupling_gradient'] = error_pair(ag,finite_difference(finite_scalar,tv))
    joint, local, _ = query_branches(hq,bank,theta,fallback)
    # Synthetic fitting label chooses a genuinely interior profiled solution.
    # It is fixed once from this baseline; never used to build correspondence.
    labels = (local+.55*(joint-local)+tensor([[.2,-.1],[.1,.2],[-.1,.1]])).detach()
    training_mask = torch.tensor([[True,False],[True,True],[True,True]])
    W = training_mask.to(DTYPE)/training_mask.sum()
    ridge = .08
    def profiled_scalar(t):
        j,l,_ = query_branches(hq,bank,t,fallback)
        return profile_gamma(j,l,labels,training_mask,W,ridge)[0]
    ag = torch.autograd.grad(profiled_scalar(tv),tv)[0]
    results['profiled_loss_gradient'] = error_pair(ag, finite_difference(profiled_scalar,tv))
    loss,gamma,risk = profile_gamma(joint,local,labels,training_mask,W,ridge)
    local_risk = (W*(local-labels).square()).sum()
    results['profiled_loss_gradient'].update({'gamma':float(gamma), 'loss':float(loss),
       'data_risk':float(risk),'local_data_risk':float(local_risk), 'ridge_count_squared':ridge})

    # Endpoint, missingness, failed qualification and split-gradient cases.
    forced_j,_,failure = query_branches(hq,bank,theta,fallback,max_iter=0)
    p0,_ = project(z,a,prior,0)
    p1,_ = project(z,a,prior,1)
    all_missing = masked_transfer(P,a,torch.full((3,2),float('nan'),dtype=DTYPE),
                                 torch.zeros((3,2),dtype=torch.bool),fallback)
    endpoint_checks=[]
    for mass in (0.,1.):
        pe, _ = finite_coupling(U,cq,cr,a,prior,*theta[1:4],mass)
        ee,_ = energy_and_gradient(pe,U,cq,cr,a,prior,*theta[1:4])
        je,le,_ = query_branches(hq,bank,theta,fallback,overlap=mass)
        endpoint_checks.append({'overlap':mass,'energy_finite':bool(torch.isfinite(ee)),
          'coupling_finite':bool(torch.isfinite(pe).all()),
          'query_branch_finite':bool(torch.isfinite(je).all() and torch.isfinite(le).all()),
          'finite_map_overlap_error':abs(float(pe[:,1:].sum())-mass)})
    # Count-unit rescaling requires the ridge to scale by c^2.
    _,scaled_gamma,_ = profile_gamma(3*joint,3*local,3*labels,training_mask,W,9*ridge)
    _,zero_gamma,_ = profile_gamma(local,local,labels,training_mask,W,ridge)
    def split_scalar(t, split):
        u=t[0]*(hq[:,None,:]-bank['h'][None,:,:]).square().sum(-1)
        c1,c2=relation(hq,t[4]),relation(bank['h'],t[4])
        if split:
            p,_=finite_coupling(u[:,ids],c1,c2[ids][:,ids],a,split_prior,*t[1:4],.72)
            return masked_transfer(p,a,bank['counts'][ids],bank['mask'][ids],fallback).square().sum()
        p,_=finite_coupling(u,c1,c2,a,prior,*t[1:4],.72)
        return masked_transfer(p,a,bank['counts'],bank['mask'],fallback).square().sum()
    gs=torch.autograd.grad(split_scalar(tv,True),tv)[0]
    go=torch.autograd.grad(split_scalar(tv,False),tv)[0]
    results['fallback_masks_endpoints']={
        'forced_failed_state':failure,'forced_fallback_error':float((forced_j-fallback).abs().max()),
        'all_missing_fallback_error':float((all_missing-fallback).abs().max()),
        'm0_real_mass':float(p0[:,1:].sum()),'m1_real_mass':float(p1[:,1:].sum()),
        'scaled_gamma_error':abs(float(gamma-scaled_gamma)), 'zero_contrast_gamma':float(zero_gamma),
        'split_gradient_error':float((gs-go).abs().max()),'endpoint_finite_maps':endpoint_checks}

    # 4. Observed-count risk: independent Poisson reference/query construction.
    # Exact first-two-moment linear-estimator calculation, no mean-only toy.
    def risk_from_moments(aa,bb,p,g):
        means=tensor([aa,bb]); total=0.
        eye=torch.eye(2,dtype=DTYPE); flip=eye.flip(0)
        for probability,assignment in ((1-p,eye),(p,flip)):
            A=(1-g)*torch.full((2,2),.5,dtype=DTYPE)+g*assignment
            bias=A@means-means
            reference_variance=A.square()@means
            total += probability*float((means+reference_variance+bias.square()).mean())
        return total
    cases=[]
    for aa,bb,p in ((10.,20.,0.),(10.,20.,.1),(10.,20.,.6),(2.,3.,0.)):
        S=aa+bb; D=(aa-bb)**2
        g=max(0.,min(1.,D*(1-2*p)/(S+D)))
        def formula(x):
            return .75*S+.25*S*x*x+.25*D*((1-p)*(1-x)**2+p*(1+x)**2)
        for candidate in (0.,1.,g):
            direct_risk=risk_from_moments(aa,bb,p,candidate)
            cases.append({'a':aa,'b':bb,'reversal_probability':p,'gamma':candidate,
                          'observed_count_risk':formula(candidate),'moment_risk':direct_risk,
                          'formula_error':abs(formula(candidate)-direct_risk)})
    results['observed_count_risk']={'independent_poisson_only':True,'cases':cases,
          'chain_local_risk':(2/3)*risk_from_moments(10.,20.,0.,0.),
          'chain_hard_correct_risk':(2/3)*risk_from_moments(10.,20.,0.,1.),
          'chain_oracle_shrinkage_risk':(2/3)*risk_from_moments(10.,20.,0.,10/13),
          'not_assay_estimate':True}
    tolerances={'invariance':2e-11,'P_derivative':2e-11,'FD_scaled':2e-7}
    passed=(max(results['mass_and_split'][k] for k in (
           'row_mass_error','overlap_error','coupling_split_error','energy_split_error',
           'masked_transfer_split_error'))<tolerances['invariance']
       and max(results['analytic_P_gradient'][k] for k in (
           'Q_four_sum_error','Q_gradient_error','energy_gradient_error','null_Q_gradient_max'))<tolerances['P_derivative']
       and all(results[k]['max_scaled_error']<tolerances['FD_scaled'] for k in (
           'projection_implicit_gradient','finite_coupling_gradient','profiled_loss_gradient'))
       and 0<float(gamma)<1
       and float(loss)<=float(local_risk)+1e-12
       and failure['failed_state'] and torch.equal(forced_j,fallback)
       and results['fallback_masks_endpoints']['split_gradient_error']<2e-10
       and results['fallback_masks_endpoints']['all_missing_fallback_error']==0
       and results['fallback_masks_endpoints']['scaled_gamma_error']<1e-12
       and results['fallback_masks_endpoints']['zero_contrast_gamma']==0
       and all(c['energy_finite'] and c['coupling_finite'] and c['query_branch_finite']
               and c['finite_map_overlap_error']<1e-12 for c in endpoint_checks)
       and all(c['formula_error']<1e-11 for c in cases))
    return {'schema':'d404.math_scene.v1','status':'SMALL_NAMED_MATH_CHECKS_ONLY',
            'seed':SEED,'torch':torch.__version__,'python':platform.python_version(),
            'dtype':'float64','device':'CPU','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'parameters':{'theta':theta.tolist(),'overlap':.72,'steps':STEPS,'eta':ETA,
                          'root_tolerance':ROOT_TOL,'width_tolerance':WIDTH_TOL,
                          'D_min':D_MIN,'logit_bound':LOGIT_BOUND,'max_bisections':96,
                          'central_fd_step':1e-5,'tolerances':tolerances},
            'named_checks_passed':passed,'checks':results,
            'construction_execution_history':[
                'Initial four named interior/mask/risk check families passed.',
                'Inspection identified endpoint entropy 0*log(0) and undefined off-face derivatives; made entropy face-aware.',
                'Expanded endpoint check then failed with TypeError: NoneType object is not subscriptable; zero-overlap early return accidentally returned failure instead of exact null coupling.',
                'Repaired zero-overlap return and distinguished exact endpoint fallback from failed qualification; final named check families passed.'],
            'scientific_completion':False,'real_data_used':False,'real_20_percent_claim':False,
            'limits':['No estimator fitting, grouped generalization or scientific utility tested.',
                      'No production interfaces, benchmark, source imports or real data.',
                      'Root backward is exact-equation derivative at qualified approximate root.',
                      'D_min is a qualification threshold, not a proven lower bound over all allowed clipped logits.',
                      'Discrete admission, anchor selection and clipping are piecewise operations.',
                      'One bank scene, one H-only anchor start and one fixed overlap isolate core.',
                      'No covariance preservation, calibrated posterior or physical mass claim.']}


if __name__ == '__main__':
    report=run_named_math_checks()
    destination=Path(__file__).with_name('d404_math_scene_result.json')
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'named_checks_passed':report['named_checks_passed'],
                      'result':str(destination),'source_sha256':report['source_sha256']}))
