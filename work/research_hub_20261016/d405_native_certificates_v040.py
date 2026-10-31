"""Fixed-H native-head certificates; pure tensors, no I/O or fitting.

A uses F_g(a)=a'H_g a-2r_g'a+c_g, H=sum w*x*x'+lambda I,
r=sum w*y*x, c=sum w*y^2. w is the ORIGINAL source-entry weight
times the gene mask, without per-gene normalization. Gradient=2(Ha-r).
For convex F, F(a)-min_box F <= <grad,a-z>, z=argmin_box <grad,z>.
The sum bounds conditional native-A excess only, not joint H/head excess.

The normalization c+sum diag(H)*reference_amplitude^2 has objective units;
reference_amplitude is an explicit fitting-only physical coefficient scale.
It scales with weights, ridge and output replication. This is relative to a
declared reference energy, NOT a relative error on the unknown optimum.
Zero reference energy is allowed only for an identically flat quadratic.

Float64 guards cover cancellation in Ha-r and gap reductions under ordinary
IEEE round-to-nearest arithmetic; they are conservative numerical diagnostics,
not interval arithmetic. A small accepted negative eigenvalue adds an explicit
weak-convexity diameter correction instead of silently assuming convexity.
Loss is optional/direct: expanded quadratic loss is deliberately NOT used as
the denominator because large counts and near-perfect fit cancel its terms.
"""
import torch


def _finite(name, x):
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
        raise ValueError(name + ' must be a float64 tensor')
    if not bool(torch.isfinite(x).all()):
        raise ValueError(name + ' must be finite')


def _layout(a, lower, upper):
    _finite('coefficients', a)
    if a.ndim != 2 or min(a.shape) < 1:
        raise ValueError('nonempty [genes, coefficients] required')
    bounds=[]
    for name, value in [('lower', lower), ('upper', upper)]:
        value=torch.as_tensor(value, dtype=a.dtype, device=a.device)
        _finite(name, value)
        try: value=torch.broadcast_to(value, a.shape)
        except RuntimeError as exc: raise ValueError('bounds shape') from exc
        bounds.append(value)
    lo, hi=bounds
    if bool((lo > hi).any()) or bool(((a < lo) | (a > hi)).any()):
        raise ValueError('invalid box or infeasible incumbent')
    return lo, hi


def _vector(name, value, a, nonnegative=False):
    _finite(name, value)
    if value.shape != a.shape[:1] or value.device != a.device:
        raise ValueError(name + ' needs one entry per gene on same device')
    if nonnegative and bool((value < 0).any()):
        raise ValueError(name + ' must be nonnegative')
    return value


def _aggregate(numerator, denominator, observed_entries):
    if not bool(torch.isfinite(numerator).all() & torch.isfinite(denominator).all()):
        raise ValueError('nonfinite certificate arithmetic')
    if bool(((denominator == 0) & (numerator != 0)).any()):
        raise ValueError('zero reference energy for nonflat output')
    ratio=numerator / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    total=denominator.sum()
    numerator_sum=numerator.sum()
    if not bool(torch.isfinite(total) & torch.isfinite(numerator_sum) & torch.isfinite(ratio).all()):
        raise ValueError('overflow in certificate aggregation')
    result=dict(outputs=denominator.numel(), numerator_sum=numerator_sum,
                reference_energy_sum=total,
                normalized_sum=numerator_sum/torch.where(total > 0,total,torch.ones_like(total)),
                maximum_output_normalized=ratio.max(), zero_reference_outputs=(denominator == 0).sum())
    if observed_entries is not None:
        if observed_entries.shape != denominator.shape or observed_entries.dtype not in (torch.int32, torch.int64) or bool((observed_entries < 0).any()):
            raise ValueError('observed_entries must be nonnegative integer [genes]')
        result.update(observed_entries_sum=observed_entries.sum(), observed_outputs=(observed_entries > 0).sum())
    return result


@torch.no_grad()
def quadratic_box_certificate(a, H, rhs, constant, lower, upper, *,
                              reference_amplitude, observed_entries=None,
                              ridge_lower_bound=None):
    """All outputs covered; compact aggregate plus reusable per-output tensors.

    No stopping threshold is embedded. Caller declares normalized aggregate AND
    worst-output tolerance, counts all blocks, and measures the retained state.
    H already includes ridge; do not add a factor 1/2 or re-normalize masks.
    Invalid/nonfinite inputs raise; semidefinite/rank-deficient H is supported.
    Optional ridge_lower_bound [genes] is a caller-guaranteed lower bound on
    lambda_min(H), e.g. the exact included nonnegative native ridge. It is
    eigen-consistency checked and reduced by the floating matrix margin before
    use. Positive values enable a tighter box-restricted strong-convex bound.
    """
    lo,hi=_layout(a, lower, upper)
    _finite('H', H); _finite('rhs', rhs)
    G,D=a.shape
    if H.shape != (G,D,D) or rhs.shape != a.shape or H.device != a.device or rhs.device != a.device:
        raise ValueError('H/rhs shapes or device')
    c=_vector('constant', constant, a, True)
    ref=torch.as_tensor(reference_amplitude,dtype=a.dtype,device=a.device)
    _finite('reference_amplitude',ref)
    try: ref=torch.broadcast_to(ref,a.shape)
    except RuntimeError as exc: raise ValueError('reference_amplitude shape') from exc
    if bool((ref <= 0).any()): raise ValueError('positive physical amplitude reference required')
    eps=torch.finfo(a.dtype).eps
    magnitude=H.abs().sum(2).amax(1)
    tolerance=64*eps*(D+1)*magnitude
    if bool(((H-H.transpose(1,2)).abs().amax((1,2)) > tolerance).any()):
        raise ValueError('H is asymmetric')
    H=(H+H.transpose(1,2))/2
    eigen=torch.linalg.eigvalsh(H)
    if bool((eigen[:,0] < -tolerance).any()): raise ValueError('H is indefinite')
    if bool((H.diagonal(dim1=1,dim2=2) < 0).any()): raise ValueError('negative quadratic diagonal')
    gradient=2*(torch.einsum('gij,gj->gi',H,a)-rhs)
    z=torch.where(gradient >= 0, lo, hi)
    gap_terms=gradient*(a-z)
    raw=gap_terms.sum(1)
    grad_guard=64*eps*(D+1)*2*(torch.einsum('gij,gj->gi',H.abs(),a.abs())+rhs.abs())
    round_guard=(grad_guard*torch.maximum(a-lo,hi-a)).sum(1)+64*eps*(D+1)*gap_terms.abs().sum(1)
    # eigensolver backwards margin: also states the limitation of floating PSD.
    defect=(-eigen[:,0]).clamp_min(0)+tolerance
    defect_correction=defect*((hi-lo).square().sum(1))
    upper_bound=raw+round_guard+defect_correction
    fw_bound=upper_bound.clone()
    strong_bound=torch.full_like(raw,float('inf'))
    if ridge_lower_bound is not None:
        ridge=_vector('ridge_lower_bound',ridge_lower_bound,a,True)
        if bool((ridge > eigen[:,0]+tolerance).any()):
            raise ValueError('claimed ridge lower bound exceeds H curvature')
        mu=(ridge-tolerance).clamp_min(0)
        enabled=mu>0
        safe_mu=torch.where(enabled,mu,torch.ones_like(mu))[:,None]
        # min F >= F(a)+g*d+mu||d||². Maximize its negative over
        # box displacements, allowing coordinatewise gradient uncertainty.
        pos=(-gradient+grad_guard).clamp_min(0)
        neg=(gradient+grad_guard).clamp_min(0)
        tp=torch.minimum(hi-a,pos/(2*safe_mu))
        tn=torch.minimum(a-lo,neg/(2*safe_mu))
        vp=tp*(pos-safe_mu*tp); vn=tn*(neg-safe_mu*tn)
        robust=torch.maximum(vp,vn).sum(1)*(1+128*eps*(D+1))
        strong_bound=torch.where(enabled,robust,strong_bound)
        upper_bound=torch.minimum(upper_bound,strong_bound)
    denominator=c+(H.diagonal(dim1=1,dim2=2)*ref.square()).sum(1)
    flat=(H.abs().amax((1,2)) == 0)&(rhs.abs().amax(1) == 0)
    if bool(((denominator == 0)&~flat).any()): raise ValueError('zero scale for nonflat objective')
    summary=_aggregate(upper_bound,denominator,observed_entries)
    return dict(scope='fixed_H_conditional_quadratic_excess', summary=summary,
                gap=raw, guarded_excess_upper_bound=upper_bound, gradient=gradient,
                gradient_roundoff_guard=grad_guard, numerical_gap_guard=round_guard,
                weak_convexity_correction=defect_correction, reference_energy=denominator,
                guarded_FW_upper_bound=fw_bound, guarded_strong_convex_upper_bound=strong_bound)


@torch.no_grad()
def local_box_certificate(a, gradient, lower, upper, *, step, reference_energy,
                          objective_unit, observed_entries=None):
    """Nonconvex logWalsh local first-order certificate, NEVER a global gap.

    step is a caller-declared positive scalar/[genes] in coefficient^2/loss
    units, e.g. inverse GN row-sum curvature. GN is NOT the exact Hessian.
    reference_energy >= 0 and objective_unit > 0 have original loss units and
    scale with original weights/penalties (e.g. weighted one-count energy).
    denominator=reference_energy+objective_unit stays meaningful at zero loss.
    Reporting normalized feasible linear descent plus relative projected step
    prevents a small 1/G gradient alone being called convergence. Finite
    backtracking of actual F is still required to demonstrate actual descent.
    """
    lo,hi=_layout(a,lower,upper); _finite('gradient',gradient)
    if gradient.shape != a.shape or gradient.device != a.device: raise ValueError('gradient shape/device')
    energy=_vector('reference_energy',reference_energy,a,True)
    unit=_vector('objective_unit',objective_unit,a)
    if bool((unit <= 0).any()): raise ValueError('strictly positive objective_unit required')
    alpha=torch.as_tensor(step,dtype=a.dtype,device=a.device)
    _finite('step',alpha)
    try: alpha=torch.broadcast_to(alpha,a.shape[:1])
    except RuntimeError as exc: raise ValueError('step shape') from exc
    if bool((alpha <= 0).any()): raise ValueError('positive step required')
    projected=torch.maximum(lo,torch.minimum(hi,a-alpha[:,None]*gradient))
    delta=projected-a
    linear_descent=-(gradient*delta).sum(1)
    linear_box_residual=(gradient*(a-torch.where(gradient>=0,lo,hi))).sum(1)
    width=hi-lo
    relative_step=(delta.abs()/torch.where(width>0,width,torch.ones_like(width))).amax(1)
    denominator=energy+unit
    summary=_aggregate(linear_box_residual,denominator,observed_entries)
    summary.update(projected_linear_descent_sum=linear_descent.sum(),
                   projected_linear_descent_normalized=linear_descent.sum()/denominator.sum(),
                   maximum_relative_projected_step=relative_step.max())
    return dict(scope='local_first_order_only_NO_global_excess_bound',summary=summary,
                local_box_linear_residual=linear_box_residual, reference_energy=denominator,
                projected_delta=delta, feasible_linear_descent=linear_descent,
                relative_projected_step=relative_step)
