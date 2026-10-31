"""Bounded convex fixed-hidden FINAL-affine soft-label teacher head solver.

Pure CPU float64 tensors; no I/O/model loads, hidden extraction or fitting on
import. Q(C)=-sum_i a_i q_i logsoftmax(C xaug_i)+ridge*||C||².
Both final weights and biases have the explicitly supplied same ridge. Caller
must supply the original normalized per-parameter ridge contribution, not a new
head-count normalization. Row weights are never renormalized. Positive-N mask
sets weights to zero but preserves complete-A source denominators.

This is ONLY the continuous fixed-hidden ideal affine objective. The actual
FP32 final-affine candidate must be cast and tested in the actual source full
teacher objective before GEM acceptance. No global frontend/teacher claim.
"""
from dataclasses import dataclass,asdict
import math
import torch


@dataclass(frozen=True)
class GateSolveSpec:
    outer_steps: int = 12
    qp_steps: int = 48
    backtracks: int = 16
    damping_floor: float = 1e-10
    damping_relative: float = 1e-6
    armijo: float = 1e-4
    normalized_tolerance: float = 1e-8

    def validate(self):
        for name in ('outer_steps','qp_steps','backtracks'):
            if type(getattr(self,name))!=int or not 1<=getattr(self,name)<=10000:
                raise ValueError('finite positive integer '+name)
        for name in ('damping_floor','damping_relative','normalized_tolerance'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<0:
                raise ValueError('finite nonnegative '+name)
        if self.damping_floor<=0 or not 0<self.armijo<1:
            raise ValueError('positive damping floor and Armijo in (0,1)')


def _tensor(name,x):
    if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float64 or not bool(torch.isfinite(x).all()):
        raise ValueError(name+' must be finite CPU float64')


def prepare_gate_problem(hidden,q,rowweights,*,ridge,positive_N=None):
    """Validate and augment hidden. Supports empty N, but requires K,D>=1."""
    for n,x in [('hidden',hidden),('q',q),('rowweights',rowweights)]:_tensor(n,x)
    if hidden.ndim!=2 or q.ndim!=2 or hidden.shape[1]<1 or q.shape[1]<1 or q.shape[0]!=hidden.shape[0] or rowweights.shape!=hidden.shape[:1]:
        raise ValueError('hidden[N,D], q[N,K], weights[N] required')
    if bool((q<0).any()) or not torch.allclose(q.sum(1),torch.ones(len(q),dtype=q.dtype),atol=1e-12,rtol=1e-12) or bool((rowweights<0).any()):
        raise ValueError('normalized nonnegative soft labels and nonnegative weights')
    if type(ridge) not in (float,int) or not math.isfinite(ridge) or ridge<0:
        raise ValueError('explicit finite nonnegative ridge')
    weights=rowweights.detach().clone()
    if positive_N is not None:
        if not isinstance(positive_N,torch.Tensor) or positive_N.device.type!='cpu' or positive_N.dtype!=torch.bool or positive_N.shape!=weights.shape:
            raise ValueError('positive_N must be CPU bool[N]')
        weights*=positive_N
    x=torch.cat((hidden.detach(),torch.ones(len(hidden),1,dtype=hidden.dtype)),1)
    qmass=q.sum(1)
    L=.5*((weights*qmass)[:,None]*x.square()).sum()+2*ridge
    if not bool(torch.isfinite(L)): raise ValueError('overflow in Lipschitz bound')
    return dict(x=x,q=q.detach().clone(),qmass=qmass,weights=weights,ridge=float(ridge),L=L,
                original_weight_sum=rowweights.sum(),original_positive_rows=int((rowweights>0).sum()),
                informative_rows=int((weights>0).sum()),omitted_weight_sum=(rowweights-weights).sum())


def _validate_C(C,problem):
    _tensor('C',C)
    if C.shape!=(problem['q'].shape[1],problem['x'].shape[1]):raise ValueError('C[K,D+1] shape')


def gate_value_gradient(C,problem):
    """Exact Q, gradient and p; differentiable for independent autograd oracles."""
    _validate_C(C,problem)
    logits=problem['x']@C.T
    logp=torch.log_softmax(logits,1); p=logp.exp()
    weighted=problem['weights'][:,None]
    value=-(weighted*problem['q']*logp).sum()+problem['ridge']*C.square().sum()
    gradient=(weighted*(p*problem['qmass'][:,None]-problem['q'])).T@problem['x']+2*problem['ridge']*C
    if not bool(torch.isfinite(value)&torch.isfinite(gradient).all()&torch.isfinite(p).all()):
        raise FloatingPointError('nonfinite ideal affine objective/gradient')
    return value,gradient,p


def gate_hvp(V,p,problem):
    """Exact CE Hessian action, no dense (K*(D+1)) squared matrix."""
    _validate_C(V,problem)
    _tensor('p',p)
    if p.shape!=problem['q'].shape or bool((p<0).any()) or not torch.allclose(p.sum(1),torch.ones(len(p),dtype=p.dtype),atol=1e-12,rtol=1e-12):raise ValueError('probability shape or normalization')
    logits_v=problem['x']@V.T
    covariance=problem['qmass'][:,None]*p*(logits_v-(p*logits_v).sum(1,keepdim=True))
    result=(problem['weights'][:,None]*covariance).T@problem['x']+2*problem['ridge']*V
    if not bool(torch.isfinite(result).all()):raise FloatingPointError('nonfinite Hessian action')
    return result


def _residual(C,g,bound,L,scale):
    z=torch.where(g>=0,torch.full_like(C,-bound),torch.full_like(C,bound))
    linear=(g*(C-z)).sum()
    if not bool(torch.isfinite(linear)):raise FloatingPointError('nonfinite box residual')
    alpha=torch.where(L>0,1/torch.where(L>0,L,torch.ones_like(L)),torch.ones_like(L))
    projected=(C-alpha*g).clamp(-bound,bound)
    mapping=(C-projected)/alpha
    return dict(box_linear_residual=float(linear),
        normalized_box_linear_residual=float(linear/scale) if float(scale)>0 else 0.,
        projected_KKT_max=float(mapping.abs().max()),
        relative_projected_step_max=float((C-projected).abs().max()/(2*bound)),
        bound_coordinates=int((C.abs()>=bound).sum()),coordinates=C.numel())


@torch.no_grad()
def solve_conditional_gate(hidden,q,rowweights,W,b,*,parameter_bound,ridge,
                           positive_N=None,spec=None):
    """Returns W,b,C FP64 candidate and finite-work receipt, without source edits.

    At fixed p solve bounded damped Newton quadratic by matrix-free projected
    iterations initialized at zero. Every retained inner step is nonincreasing
    in the actual quadratic; negative model value supplies a descent direction.
    Exact original ideal CE+ridge Armijo guards the outer step. If QP stalls,
    use the declared safe Lipschitz projected-gradient direction, not a LR grid.
    The numerical damping addresses softmax gauge; it is not objective ridge.
    """
    spec=spec or GateSolveSpec();spec.validate()
    problem=prepare_gate_problem(hidden,q,rowweights,ridge=ridge,positive_N=positive_N)
    _tensor('W',W);_tensor('b',b)
    if W.shape!=(q.shape[1],hidden.shape[1]) or b.shape!=(q.shape[1],):raise ValueError('W/b shapes')
    if type(parameter_bound) not in (float,int) or not math.isfinite(parameter_bound) or parameter_bound<=0:
        raise ValueError('positive finite scalar parameter_bound')
    bound=float(parameter_bound);C=torch.cat((W,b[:,None]),1).detach().clone()
    if bool((C.abs()>bound).any()):raise ValueError('infeasible initial affine box')
    before,g,p=gate_value_gradient(C,problem);initial=float(before);loss=before
    L=problem['L']; damping=spec.damping_floor+spec.damping_relative*float(L)
    scale=problem['weights'].sum()*max(1.,math.log(q.shape[1]))+ridge*C.numel()*bound**2
    if not bool(torch.isfinite(scale)):raise ValueError('nonfinite reference energy')
    evaluations=1;hvps=0;trials=0;inner=0;history=[];reason='FINITE_BUDGET'
    prior_only=problem['informative_rows']==0
    for outer in range(spec.outer_steps):
        residual=_residual(C,g,bound,L,scale)
        if float(L)==0:
            reason='NO_CONDITIONAL_INFORMATION';break
        if residual['normalized_box_linear_residual']<=spec.normalized_tolerance:
            reason='IDEAL_HEAD_FIRST_ORDER_TOLERANCE';break
        direction=torch.zeros_like(C);quad=torch.zeros((),dtype=C.dtype)
        lower=-bound-C;upper=bound-C;alpha=1/(L+damping)
        for iteration in range(spec.qp_steps):
            hd=gate_hvp(direction,p,problem)+damping*direction;hvps+=1
            proposal=torch.maximum(lower,torch.minimum(upper,direction-alpha*(g+hd)))
            hp=gate_hvp(proposal,p,problem)+damping*proposal;hvps+=1
            next_quad=(g*proposal).sum()+.5*(proposal*hp).sum();inner+=1
            if not bool(torch.isfinite(next_quad)) or float(next_quad)>float(quad):break
            direction=proposal;quad=next_quad
        dot=(g*direction).sum();fallback=not (float(quad)<0 and float(dot)<0)
        if fallback:
            direction=(C-g/L).clamp(-bound,bound)-C;dot=(g*direction).sum()
        if not bool(torch.isfinite(direction).all()) or float(dot)>=0:
            reason='NO_REPRESENTABLE_DESCENT';break
        accepted=False;old=float(loss);step=0.
        for trial in range(spec.backtracks):
            step=.5**trial;candidate=(C+step*direction).clamp(-bound,bound)
            candidate_loss,candidate_g,candidate_p=gate_value_gradient(candidate,problem)
            evaluations+=1;trials+=1
            # Use the ACTUAL feasible displacement (including rounding/clamp).
            actual_dot=(g*(candidate-C)).sum()
            if float(actual_dot)<0 and float(candidate_loss)<=old+spec.armijo*float(actual_dot):
                C=candidate;loss=candidate_loss;g=candidate_g;p=candidate_p;accepted=True;break
        history.append(dict(iteration=outer,accepted=accepted,objective_before=old,
            objective_after=float(loss),actual_decrease=old-float(loss),step=step,
            predicted_damped_quadratic_decrease=-float(quad),fallback=fallback,
            line_search_trials=trial+1,direction_linear_derivative=float(dot)))
        if not accepted:reason='FINITE_ARMIJO_EXHAUSTED';break
    final=_residual(C,g,bound,L,scale)
    if prior_only: reason='PRIOR_ONLY_'+reason if ridge>0 else 'NO_CONDITIONAL_INFORMATION'
    receipt=dict(scope='FP64_IDEAL_FIXED_HIDDEN_FINAL_AFFINE_ONLY',
        actual_FP32_full_teacher_acceptance='REQUIRED_NOT_EXECUTED',
        before=initial,after=float(loss),decrease=initial-float(loss),status=reason,
        conditional_information_rows=problem['informative_rows'],rows=len(hidden),classes=q.shape[1],hidden_width=hidden.shape[1],
        original_weight_sum=float(problem['original_weight_sum']),active_weight_sum=float(problem['weights'].sum()),
        omitted_N0_weight_sum=float(problem['omitted_weight_sum']),rowweights_renormalized=False,
        explicit_head_weight_and_bias_ridge=float(ridge),damping=damping,lipschitz_trace_bound=float(L),
        reference_energy=float(scale),residual=final,spec=asdict(spec),history=history,
        work=dict(objective_evaluations=evaluations,hessian_vector_products=hvps,
            quadratic_iterations=inner,armijo_trials=trials,dense_head_Hessian_constructed=False,
            workspace='O(N*D + N*K + K*D); no (K*D)^2 Hessian'))
    return dict(W=C[:,:-1].clone(),b=C[:,-1].clone(),C=C,receipt=receipt)
