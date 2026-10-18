"""Finite convex PSD native-mean head; no claim about an outer representation optimum.

Solve .5*sum(w*(<S,Q>-y)^2)+.5*ridge*||Q-anchor||_F^2+trace*tr(Q),
with one PSD Q per gene. A proximal subgradient supplies a conditional global
gap bound when ridge>0. No optimizer/training state is persisted here.
"""
from dataclasses import dataclass
import math
import time
import torch


@dataclass
class PSDResult:
    Q: torch.Tensor
    report: dict


def _sym(x):
    return .5*(x+x.transpose(-1,-2))


def project_psd(x):
    values,vectors=torch.linalg.eigh(_sym(x))
    return _sym((vectors*values.clamp_min(0).unsqueeze(-2))@vectors.transpose(-1,-2))


def solve_psd(stats,targets,weights,anchor,*,ridge,trace=0.,penalty=None,initial=None,max_steps=256,
              absolute_gap=1e-7,relative_gap=1e-6,normalizer=1.,seconds=30.,clock=time.perf_counter):
    """stats [G,N,d,d] (or shared[N,d,d]); targets/weights [N,G].

    A compact operator may instead expose shape=(G,N,d,d), dtype/device,
    validate(), predict(Q)->[G,N], adjoint(residual)->[G,d,d] and
    frobenius_squared()->[G,N]. This avoids resident per-gene native Gram copies.

    Zero-weight missing entries may contain NaN targets; they never enter math.
    Returned Q is detached. For an envelope derivative, the caller evaluates its
    own differentiable statistics with Q held fixed and reports head gap/error.
    """
    started=clock()
    if not all(math.isfinite(v) and v>=0 for v in (trace,absolute_gap,relative_gap)):
        raise ValueError('Finite nonnegative trace/tolerances required')
    if not math.isfinite(normalizer) or normalizer<=0:raise ValueError('Positive objective normalizer required')
    if isinstance(max_steps,bool) or not isinstance(max_steps,int) or max_steps<0 or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('Finite positive seconds and nonnegative integer steps required')
    dense=isinstance(stats,torch.Tensor)
    if getattr(stats,'dtype',None) not in (torch.float32,torch.float64):
        raise TypeError('Floating Torch statistics required')
    if targets.ndim!=2 or weights.shape!=targets.shape or anchor.ndim!=3:
        raise ValueError('Head target/weight/anchor shape')
    N,G=targets.shape;d=anchor.shape[-1]
    if anchor.shape!=(G,d,d) or d<1 or N<1 or G<1:
        raise ValueError('Positive native dimensions required')
    if dense and stats.ndim==3:
        if stats.shape!=(N,d,d):raise ValueError('Shared statistic dimensions')
        stats=stats.unsqueeze(0).expand(G,-1,-1,-1)
    if stats.shape!=(G,N,d,d):raise ValueError('Gene statistic dimensions')
    for x in (targets,weights,anchor):
        if x.dtype!=stats.dtype or x.device!=stats.device:raise ValueError('Common numeric dtype/device required')
    if not bool(torch.isfinite(anchor).all()) or not bool(torch.isfinite(weights).all()) or bool((weights<0).any()):
        raise ValueError('Finite statistics/anchor and nonnegative weights required')
    observed=weights>0
    if bool((observed.sum(0)==0).any()) or not bool(torch.isfinite(targets[observed]).all()):
        raise ValueError('Each gene requires finite weighted observations')
    tolerance=1e-6 if stats.dtype==torch.float32 else 1e-11
    if dense:
        if not bool(torch.isfinite(stats).all()) or not torch.allclose(stats,stats.transpose(-1,-2),atol=tolerance,rtol=tolerance):raise ValueError('Finite symmetric statistics required')
    else:
        for name in ('validate','predict','adjoint','frobenius_squared'):
            if not callable(getattr(stats,name,None)):raise TypeError('Compact symmetric operator protocol')
        stats.validate()
    if not torch.allclose(anchor,anchor.transpose(-1,-2),atol=tolerance,rtol=tolerance):raise ValueError('Symmetric anchor required')
    with torch.no_grad():
        if isinstance(ridge,bool):raise ValueError('Positive ridge required')
        rho=torch.as_tensor(ridge,dtype=stats.dtype,device=stats.device).detach()
        if rho.ndim==0:rho=rho.expand(G).clone()
        if rho.shape!=(G,) or not bool(torch.isfinite(rho).all()) or bool((rho<=0).any()):raise ValueError('Positive ridge per gene required')
        rho_matrix=rho[:,None,None]
        if penalty is None:
            T=trace*torch.eye(d,dtype=stats.dtype,device=stats.device).expand(G,-1,-1)
        else:
            if trace!=0.:raise ValueError('Choose trace scalar or linear penalty matrix')
            if penalty.shape!=(G,d,d) or penalty.dtype!=stats.dtype or penalty.device!=stats.device:raise ValueError('Penalty matrix dimensions/dtype/device')
            if not bool(torch.isfinite(penalty).all()) or not torch.allclose(penalty,penalty.transpose(-1,-2),atol=tolerance,rtol=tolerance):raise ValueError('Finite symmetric penalty matrix required')
            T=_sym(penalty.detach())
            if bool((torch.linalg.eigvalsh(T)<-tolerance).any()):raise ValueError('PSD linear penalty required')
        if dense:
            B=_sym(stats.detach()).reshape(G,N,d*d)
            def predict(x):return torch.bmm(B,x.reshape(G,d*d,1)).squeeze(-1)
            def adjoint(x):return torch.bmm(B.transpose(1,2),x.unsqueeze(-1)).reshape(G,d,d)
            norm_squared=B.square().sum(-1)
        else:
            predict,adjoint=stats.predict,stats.adjoint
            norm_squared=stats.frobenius_squared()
            if norm_squared.shape!=(G,N) or norm_squared.dtype!=stats.dtype or norm_squared.device!=stats.device or not bool(torch.isfinite(norm_squared).all()) or bool((norm_squared<0).any()):raise ValueError('Compact operator Frobenius bounds')
        y=torch.where(observed,targets,torch.zeros_like(targets)).detach().T.contiguous()
        w=weights.detach().T.contiguous();a=_sym(anchor.detach()).clone()
        if bool((torch.linalg.eigvalsh(a)<-tolerance).any()):raise ValueError('PSD anchor required')
        if initial is not None:
            if initial.shape!=a.shape or initial.dtype!=a.dtype or initial.device!=a.device or not bool(torch.isfinite(initial).all()):raise ValueError('Finite initial head dimensions/dtype/device')
            if not torch.allclose(initial,initial.transpose(-1,-2),atol=tolerance,rtol=tolerance) or bool((torch.linalg.eigvalsh(initial)<-tolerance).any()):raise ValueError('PSD initial head required')
        Q=project_psd(a if initial is None else initial.detach());Y=Q.clone();momentum=1.
        # An upper bound on every block Hessian norm; a safe shared step.
        lipschitz=float(((w*norm_squared).sum(-1)+rho).max())
        if not math.isfinite(lipschitz) or lipschitz<=0:raise ValueError('Finite positive head Lipschitz bound required')
        def evaluate(x):
            prediction=predict(x)
            if prediction.shape!=(G,N):raise ValueError('Compact operator prediction dimensions')
            residual=prediction-y
            smooth=.5*(w*residual.square()).sum()+.5*(rho_matrix*(x-a).square()).sum()
            objective=smooth+(T*x).sum()
            gradient=adjoint(w*residual)+rho_matrix*(x-a)
            if gradient.shape!=(G,d,d):raise ValueError('Compact operator adjoint dimensions')
            return objective,_sym(gradient),float((w*residual.square()).sum())
        initial,gradient,raw=evaluate(Q)
        if not bool(torch.isfinite(initial)) or not bool(torch.isfinite(gradient).all()):raise ValueError('Finite initial head required')
        current=float(initial);initial_value=current;history=[];attempted=executed=committed=restarts=0
        status='max_steps';gap=None;subgradient_norm=None;latest_raw=raw
        for step in range(max_steps):
            if clock()-started>=seconds:status='time_cap';break
            attempted+=1
            _,gY,_=evaluate(Y)
            Z=project_psd(Y-(gY+T)/lipschitz);executed+=1
            value,gZ,raw=evaluate(Z)
            if not bool(torch.isfinite(value)) or not bool(torch.isfinite(gZ).all()) or not bool(torch.isfinite(Z).all()):
                status='nonfinite_proposal';break
            restarted=False
            if float(value)>current+1e-12*max(1.,abs(current)):
                # Monotone FISTA restart, not a hidden extra fit.
                Y=Q.clone();momentum=1.;restarts+=1;restarted=True
                _,gY,_=evaluate(Y)
                Z=project_psd(Y-(gY+T)/lipschitz);executed+=1
                value,gZ,raw=evaluate(Z)
            if not bool(torch.isfinite(value)) or not bool(torch.isfinite(gZ).all()):status='nonfinite_proposal';break
            # e belongs to the full (smooth+trace+normal-cone) subdifferential at Z.
            e=gZ-gY+lipschitz*(Y-Z)
            proposed_norm=float(torch.linalg.vector_norm(e))
            proposed_gap=float((e.square().sum((-2,-1))/(2*rho)).sum())
            if not math.isfinite(proposed_gap):status='nonfinite_certificate';break
            if clock()-started>=seconds:status='time_cap';break
            if float(value)>current+1e-10*max(1.,abs(current)):
                status='numerical_non_descent';break
            old=Q;Q=Z;current=float(value);latest_raw=raw;committed+=1
            gap=proposed_gap;subgradient_norm=proposed_norm
            history.append(dict(step=step,objective=current,weighted_raw_mse=raw,
                global_head_gap_upper=gap,subgradient_norm=subgradient_norm,restarted=restarted,
                elapsed_seconds=clock()-started))
            if gap/normalizer<=absolute_gap+relative_gap*max(1.,abs(initial_value)/normalizer):
                status='certified_gap';break
            next_momentum=.5*(1+math.sqrt(1+4*momentum**2))
            Y=Q+((momentum-1)/next_momentum)*(Q-old);momentum=next_momentum
        report=dict(status=status,initial_objective=initial_value,objective=current,
            weighted_raw_mse=latest_raw,global_head_gap_upper=gap,subgradient_norm=subgradient_norm,
            ridge_per_gene=rho.tolist(),linear_penalty='trace_I' if penalty is None else 'explicit_PSD_matrix',
            trace=trace,lipschitz_upper=lipschitz,attempted_iterations=attempted,
            executed_spectral_proposals=executed,committed_iterations=committed,restarts=restarts,
            max_steps=max_steps,elapsed_seconds=clock()-started,seconds_limit=seconds,history=history,
            objective_normalizer=normalizer,normalized_head_gap_upper=None if gap is None else gap/normalizer,
            certificate='Conditional convex PSD head only: F(Q)-Fstar<=sum_g ||e_g||F^2/(2*ridge_g); finite precision residual.',
            outer_or_scientific_optimum_claim=False)
        return PSDResult(Q.clone(),report)
