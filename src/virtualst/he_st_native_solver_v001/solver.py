"""Finite CPU64 roots/PCG and transactional full-objective head updates.

Deadlines are cooperative checks before/after primitive NumPy calls, not hard
process interruption. Rejected/failed proposals never mutate accepted states.
"""
from dataclasses import dataclass, field
import math
import time
import numpy as np

from .core import HeadState, HeadProblem, NumericalFailure


@dataclass
class WorkLedger:
    counts: dict = field(default_factory=dict)

    def add(self, name, amount=1):
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def snapshot(self):
        return dict(self.counts)


@dataclass(frozen=True)
class SolverBudget:
    # Explicit defaults for primitive checks; a scientific caller freezes its own.
    time_limit_seconds: float = 30.
    max_root_evaluations: int = 64
    max_root_expansions: int = 12
    max_root_iterations: int = 40
    max_cg_iterations: int = 64
    max_damping_attempts: int = 3
    max_line_trials: int = 8
    max_head_steps: int = 1
    root_gradient_tolerance: float = 1e-10
    root_bracket_tolerance: float = 1e-12
    gradient_tolerance: float = 1e-10
    cg_rtol: float = 1e-8
    cg_atol: float = 1e-12
    initial_tau: float = .1
    tau_multiplier: float = 10.
    initial_step: float = 1.
    backtrack: float = .5
    armijo: float = 1e-4
    loss_atol: float = 1e-12
    loss_rtol: float = 1e-14
    fallback_gradient: bool = False

    def __post_init__(self):
        for name in ("max_root_evaluations","max_root_expansions","max_root_iterations",
                     "max_cg_iterations","max_damping_attempts","max_line_trials","max_head_steps"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("time_limit_seconds","root_gradient_tolerance","root_bracket_tolerance",
                     "gradient_tolerance","cg_rtol","cg_atol","loss_atol","loss_rtol"):
            value=getattr(self,name)
            if not math.isfinite(value) or value<0: raise ValueError(f"invalid {name}")
        for name in ("initial_tau","initial_step"):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0: raise ValueError(f"invalid {name}")
        if not math.isfinite(self.tau_multiplier) or self.tau_multiplier<=1: raise ValueError("tau_multiplier must exceed one")
        if not 0<self.backtrack<1 or not 0<self.armijo<1: raise ValueError("invalid Armijo schedule")


class _TimeLimit(RuntimeError): pass


class _Run:
    def __init__(self,budget,ledger,clock):
        self.budget,self.ledger,self.clock=budget,ledger,clock
        self.start=clock(); self.deadline=self.start+budget.time_limit_seconds

    def check(self):
        if self.clock()>=self.deadline: raise _TimeLimit()

    def evaluation(self,problem,state):
        self.check(); self.ledger.add("head_forwards"); self.ledger.add("objective_evaluations")
        e=problem.evaluate(state); self.check(); return e


@dataclass(frozen=True)
class StepResult:
    state: HeadState
    status: str
    objective: object
    history: tuple
    ledger: dict
    evaluation: object = None
    damping: object = None
    accepted: bool = False


@dataclass(frozen=True)
class LinearResult:
    direction: np.ndarray
    status: str
    iterations: int
    explicit_residual: float
    relative_residual: float
    descent_inner_product: float
    ledger: dict


def _finish(state,status,e,history,run,damping=None,accepted=False):
    return StepResult(state,status,None if e is None else e.objective,tuple(history),
                      run.ledger.snapshot(),e,damping,accepted)


def _tolerance(budget,value):
    return budget.loss_atol+budget.loss_rtol*abs(value)


def profile_bias(problem,state,*,budget,ledger=None,clock=time.monotonic,_run=None,_evaluation=None):
    """Profile alpha[-1] only, against its actual original ridge/reference.

    A budget-limited candidate may be accepted only after full-objective decrease;
    its ROOT_BUDGET status is retained. No finite zero-count root is fabricated.
    """
    run=_run or _Run(budget,ledger if ledger is not None else WorkLedger(),clock)
    history=[]; e=_evaluation; evaluations=0; candidate=state; best=0.
    try:
        run.check()
        if e is None: e=run.evaluation(problem,state)
        else: problem._cache(state,e)
        ra,_=problem._check(state); lam=float(ra[-1]); b=float(state.alpha[-1])
        ref=0. if problem.reference is None else float(problem.reference.alpha[-1])
        valid=np.any(problem.M,axis=1)&(problem.weights>0)
        n,t,omega=e.n[valid],e.t[valid],problem.weights[valid]
        if not np.any(valid) and lam==0:
            return _finish(state,"SCALE_UNIDENTIFIED",e,history,run)
        if lam==0 and not np.any(n>0):
            return _finish(state,"SCALE_BOUNDARY_NO_FINITE_ROOT",e,history,run)
        logt=np.log(t); logk=math.log(problem.kappa)

        def scalar(c):
            nonlocal evaluations
            run.check()
            if evaluations>=budget.max_root_evaluations: return None
            evaluations+=1; run.ledger.add("root_evaluations")
            z=logt+c-logk
            with np.errstate(over="raise",invalid="raise",under="ignore"):
                p=np.exp(-np.logaddexp(0.,-z)); q=np.exp(-np.logaddexp(0.,z))
                val=math.fsum((omega*((problem.kappa+n)*np.logaddexp(logk,logt+c)-n*c)).tolist())+lam*(b+c-ref)**2
                grad=math.fsum((omega*(problem.kappa*p-n*q)).tolist())+2*lam*(b+c-ref)
                curvature=math.fsum((omega*(problem.kappa+n)*p*q).tolist())+2*lam
            if not all(math.isfinite(v) for v in (val,grad,curvature)) or curvature<=0:
                raise NumericalFailure("invalid scalar root derivative")
            history.append(dict(stage="bias_root",evaluation=evaluations,c=float(c),value=val,gradient=grad,curvature=curvature))
            run.check(); return val,grad,curvature

        start=scalar(0.)
        if start is None: return _finish(state,"ROOT_BUDGET",e,history,run)
        val0,g0,_=start
        if abs(g0)<=budget.root_gradient_tolerance:
            return _finish(state,"ROOT_TOLERANCE_REACHED",e,history,run)
        lo=hi=0.; glo=ghi=g0; edge=1. if g0<0 else -1.; bracket=False; best_grad=abs(g0)
        status="ROOT_BUDGET"
        for _ in range(budget.max_root_expansions):
            out=scalar(edge)
            if out is None: break
            val,g,curv=out
            if abs(g)<best_grad: best,best_grad=edge,abs(g)
            if g<0: lo,glo=edge,g
            else: hi,ghi=edge,g
            if glo<=0<=ghi and lo<hi: bracket=True; break
            edge*=2.
        if bracket:
            x=best if lo<best<hi else (lo+hi)/2.
            for _ in range(budget.max_root_iterations):
                out=scalar(x)
                if out is None: break
                run.ledger.add("root_iterations")
                val,g,curv=out
                if abs(g)<best_grad: best,best_grad=x,abs(g)
                if abs(g)<=budget.root_gradient_tolerance or hi-lo<=budget.root_bracket_tolerance:
                    best=x; status="ROOT_TOLERANCE_REACHED"; break
                if g<0: lo,glo=x,g
                else: hi,ghi=x,g
                newton=x-g/curv
                x=newton if lo<newton<hi and math.isfinite(newton) else (lo+hi)/2.
        if not bracket:
            history.append(dict(stage="bias_transaction",status="ROOT_BUDGET",accepted=False,reason="NO_BRACKET"))
            return _finish(state,"ROOT_BUDGET",e,history,run)
        if best==0.: return _finish(state,status,e,history,run)
        alpha=state.alpha.copy(); alpha[-1]+=best
        candidate=HeadState(alpha,state.W,state.eta)
        run.ledger.add("root_full_objective_trials")
        trial=run.evaluation(problem,candidate)
        tol=_tolerance(budget,e.objective)
        accepted=trial.objective<=e.objective+tol
        plateau=accepted and trial.objective>=e.objective
        history.append(dict(stage="bias_transaction",status=status,accepted=accepted,
                            numerical_plateau=plateau,objective=trial.objective,shift=float(best)))
        if accepted:
            run.ledger.add("accepted_bias_updates")
            return _finish(candidate,status,trial,history,run,accepted=True)
        run.ledger.add("rejected_bias_trials")
        return _finish(state,"ROOT_DECREASE_FAILED",e,history,run)
    except _TimeLimit:
        history.append(dict(stage="bias_transaction",status="TIME_LIMIT",accepted=False))
        return _finish(state,"TIME_LIMIT",e,history,run)
    except (NumericalFailure,FloatingPointError,OverflowError) as exc:
        history.append(dict(stage="bias_transaction",status="NONFINITE",accepted=False,reason=str(exc)))
        return _finish(state,"NONFINITE",e,history,run)


def pcg(matvec,gradient,*,scale,budget,ledger=None,clock=time.monotonic,_run=None):
    """Zero-start bounded PCG for H d=-gradient; verifies residual and descent.

    scale is the positive preconditioner diagonal (apply its reciprocal). An
    exhausted iteration cap is not success unless the explicit residual passes.
    """
    run=_run or _Run(budget,ledger if ledger is not None else WorkLedger(),clock)
    g=np.asarray(gradient,dtype=np.float64); scale=np.asarray(scale,dtype=np.float64)
    if g.ndim!=1 or scale.shape!=g.shape or not np.isfinite(g).all() or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError("PCG requires finite vectors and positive diagonal scale")
    x=np.zeros_like(g); r=-g.copy(); bnorm=float(np.linalg.norm(g)); iterations=0
    threshold=budget.cg_atol+budget.cg_rtol*bnorm; residual=math.inf; status="MAX_CG"
    try:
        run.check()
        if not math.isfinite(bnorm): raise NumericalFailure("PCG norm overflow")
        if bnorm==0:
            return LinearResult(x,"ZERO_GRADIENT",0,0.,0.,0.,run.ledger.snapshot())
        z=r/scale; p=z.copy(); rz=float(r@z)
        for _ in range(budget.max_cg_iterations):
            run.check(); run.ledger.add("cg_matvecs")
            hp=np.asarray(matvec(p),dtype=np.float64); run.check()
            if hp.shape!=g.shape or not np.isfinite(hp).all(): raise NumericalFailure("nonfinite/wrong PCG matvec")
            php=float(p@hp)
            if not math.isfinite(php) or php<=0: status="LINEAR_NOT_POSITIVE"; break
            alpha=rz/php; x+=alpha*p; r-=alpha*hp
            iterations+=1; run.ledger.add("cg_iterations")
            if not np.isfinite(x).all() or not np.isfinite(r).all(): raise NumericalFailure("nonfinite PCG state")
            if np.linalg.norm(r)<=threshold: break
            z=r/scale; new=float(r@z)
            if not math.isfinite(new) or new<=0: status="LINEAR_NOT_POSITIVE"; break
            p=z+(new/rz)*p; rz=new
        run.check(); run.ledger.add("cg_matvecs"); run.ledger.add("explicit_residual_matvecs")
        explicit=np.asarray(matvec(x),dtype=np.float64)+g; run.check()
        residual=float(np.linalg.norm(explicit)); descent=float(g@x)
        if not math.isfinite(residual) or not math.isfinite(descent) or not np.isfinite(x).all():
            status="NONFINITE"
        elif status!="LINEAR_NOT_POSITIVE" and residual<=threshold and descent<0:
            status="CG_TOLERANCE_REACHED"
        elif status!="LINEAR_NOT_POSITIVE" and residual<=threshold and descent>=0:
            status="LINEAR_NOT_DESCENT"
        return LinearResult(x,status,iterations,residual,residual/bnorm,descent,run.ledger.snapshot())
    except _TimeLimit:
        return LinearResult(x,"TIME_LIMIT",iterations,residual,residual/bnorm,float(g@x),run.ledger.snapshot())
    except (NumericalFailure,FloatingPointError,OverflowError):
        return LinearResult(x,"NONFINITE",iterations,residual,residual/bnorm,float(g@x),run.ledger.snapshot())


def armijo_step(problem,state,direction,*,budget,ledger=None,clock=time.monotonic,
                _run=None,_evaluation=None,_gradient=None,damping=None):
    """One bounded transaction on exact current CPU64 head and full objective."""
    run=_run or _Run(budget,ledger if ledger is not None else WorkLedger(),clock)
    e=_evaluation; history=[]
    try:
        run.check()
        if e is None: e=run.evaluation(problem,state)
        else: problem._cache(state,e)
        run.check()
        if _gradient is None:
            run.ledger.add("head_gradient_evaluations"); gradient=problem.gradient(state,e)
        else: gradient=_gradient
        slope=float(gradient.pack()@direction.pack())
        if not math.isfinite(slope) or slope>=0:
            return _finish(state,"LINEAR_NOT_DESCENT",e,history,run,damping)
        for index in range(budget.max_line_trials):
            run.check(); run.ledger.add("armijo_trials"); step=budget.initial_step*budget.backtrack**index
            try:
                candidate=state.add(direction,step); trial=run.evaluation(problem,candidate)
                bound=e.objective+budget.armijo*step*slope
                accepted=trial.objective<=bound+_tolerance(budget,e.objective)
                record=dict(stage="head_armijo",trial=index+1,step=step,objective=trial.objective,
                            armijo_bound=bound,accepted=accepted,
                            numerical_plateau=accepted and trial.objective>=e.objective)
            except (NumericalFailure,FloatingPointError,OverflowError) as exc:
                trial=None; accepted=False
                record=dict(stage="head_armijo",trial=index+1,step=step,accepted=False,status="NONFINITE",reason=str(exc))
            history.append(record)
            if accepted:
                run.ledger.add("accepted_head_updates")
                return _finish(candidate,"NUMERICAL_PLATEAU" if record["numerical_plateau"] else "ACCEPTED",
                               trial,history,run,damping,True)
            run.ledger.add("rejected_armijo_trials")
        return _finish(state,"STALLED_LINE_SEARCH",e,history,run,damping)
    except _TimeLimit:
        # Last started trial may be interrupted before it can be judged.
        run.ledger.add("interrupted_armijo_transactions")
        history.append(dict(stage="head_armijo",status="TIME_LIMIT",accepted=False))
        return _finish(state,"TIME_LIMIT",e,history,run,damping)
    except (NumericalFailure,FloatingPointError,OverflowError) as exc:
        history.append(dict(stage="head_armijo",status="NONFINITE",accepted=False,reason=str(exc)))
        return _finish(state,"NONFINITE",e,history,run,damping)


def solve_head(problem,state,*,budget,scale=None,ledger=None,clock=time.monotonic,calibrate_bias=True):
    """Sequential bias root then at most max_head_steps observed-GGN blocks.

    It returns the latest COMPLETE accepted q/evaluation and accepted damping.
    Failed damping retries never replace that state. No first-order certificate
    is issued: image gradients and objective-change stopping belong to caller.
    """
    run=_Run(budget,ledger if ledger is not None else WorkLedger(),clock)
    current=state; e=None; history=[]; tau=budget.initial_tau; any_accept=False
    scale=np.ones(problem.parameter_count(state),dtype=np.float64) if scale is None else np.asarray(scale,dtype=np.float64).copy()
    if scale.shape!=(problem.parameter_count(state),) or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError("scale must be a fixed positive finite head diagonal")
    try:
        e=run.evaluation(problem,current)
        if calibrate_bias:
            root=profile_bias(problem,current,budget=budget,_run=run,_evaluation=e)
            current,e=root.state,root.evaluation; history.extend(root.history); any_accept|=root.accepted
            if root.status in ("TIME_LIMIT","NONFINITE","SCALE_BOUNDARY_NO_FINITE_ROOT","SCALE_UNIDENTIFIED","ROOT_DECREASE_FAILED"):
                return _finish(current,root.status,e,history,run,tau,any_accept)
        for head_index in range(budget.max_head_steps):
            run.check(); run.ledger.add("head_gradient_evaluations"); grad=problem.gradient(current,e); g=grad.pack(); run.check()
            if np.linalg.norm(g)<=budget.gradient_tolerance:
                return _finish(current,"HEAD_GRADIENT_TOLERANCE_REACHED",e,history,run,tau,any_accept)
            direction=None; trial_tau=tau
            for attempt in range(budget.max_damping_attempts):
                run.check(); run.ledger.add("damping_attempts")
                def product(v):
                    run.ledger.add("normal_operator_actions")
                    return problem.normal_action(current,current.with_vector(v),tau=trial_tau,scale=scale,evaluation=e).pack()
                linear=pcg(product,g,scale=scale,budget=budget,_run=run)
                history.append(dict(stage="head_linear",head=head_index+1,attempt=attempt+1,tau=trial_tau,
                                    status=linear.status,iterations=linear.iterations,residual=linear.explicit_residual,
                                    relative_residual=linear.relative_residual,descent=linear.descent_inner_product))
                if linear.status=="TIME_LIMIT": return _finish(current,"TIME_LIMIT",e,history,run,tau,any_accept)
                if linear.status=="CG_TOLERANCE_REACHED":
                    direction=current.with_vector(linear.direction); break
                trial_tau*=budget.tau_multiplier
                if not math.isfinite(trial_tau): break
            if direction is None:
                if not budget.fallback_gradient:
                    return _finish(current,"LINEAR_SOLVE_FAILED",e,history,run,tau,any_accept)
                direction=current.with_vector(-g/scale); trial_tau=tau
                run.ledger.add("fallback_gradient_directions")
            step=armijo_step(problem,current,direction,budget=budget,_run=run,_evaluation=e,_gradient=grad,damping=tau)
            history.extend(step.history)
            if not step.accepted: return _finish(current,step.status,e,history,run,tau,any_accept)
            current,e=step.state,step.evaluation; tau=trial_tau; any_accept=True
            if step.status=="NUMERICAL_PLATEAU": return _finish(current,"NUMERICAL_PLATEAU",e,history,run,tau,any_accept)
        return _finish(current,"MAX_HEAD",e,history,run,tau,any_accept)
    except _TimeLimit:
        history.append(dict(stage="head_solver",status="TIME_LIMIT",accepted=False))
        return _finish(current,"TIME_LIMIT",e,history,run,tau,any_accept)
    except (NumericalFailure,FloatingPointError,OverflowError) as exc:
        history.append(dict(stage="head_solver",status="NONFINITE",accepted=False,reason=str(exc)))
        return _finish(current,"NONFINITE",e,history,run,tau,any_accept)
