"""Same-law conditional compact PQN/SPG with atomic original weighted GEM.

No import-time fitting/input I/O. All inner states are provisional. Existing FW
and emission stopping thresholds remain authoritative; no step quota is a pass.
"""
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import torch


def source_sha():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class WorkLimit(RuntimeError):pass


class Budget:
    def __init__(self,spec,control=None):self.limit=spec.teacher_h_max_calls;self.control=control;self.work={};self.total=0
    def tick(self,name,n=1):
        if self.control is not None:self.control.check('teacher.pqn.'+name)
        if self.total+n>self.limit:raise WorkLimit('total optimizer call ceiling')
        self.total+=n;self.work[name]=self.work.get(name,0)+n


def compress_posterior(posts,trees):
    """Joint D-marginal moments, never entropy of an averaged mixture."""
    result=[]
    for p,topologies in zip(posts,trees):
        masses=p['weights'].sum(1);rows=[]
        for r,edges in enumerate(topologies):
            nodes=sum(w*v['nodes'] for w,v in zip(p['weights'][r],p['components'][r]))
            pairs=sum(w*v['edges'] for w,v in zip(p['weights'][r],p['components'][r]))
            mass=masses[r]
            if not bool(torch.isfinite(nodes).all()&torch.isfinite(pairs).all()) or float(mass)<0:raise ValueError('invalid posterior moments')
            if not torch.allclose(nodes.sum(1),mass.expand(len(nodes)),atol=1e-10,rtol=1e-10):raise ValueError('node/tree mass consistency')
            for j,(a,b) in enumerate(edges):
                if not torch.allclose(pairs[j].sum(1),nodes[a],atol=1e-10,rtol=1e-10) or not torch.allclose(pairs[j].sum(0),nodes[b],atol=1e-10,rtol=1e-10):raise ValueError('pair/node consistency')
            rows.append(dict(mass=mass.detach().clone(),nodes=nodes.detach().clone(),pairs=pairs.detach().clone()))
        if abs(float(masses.sum())-1)>1e-10:raise ValueError('posterior tree mass')
        result.append(rows)
    return result


def compressed_surrogate(C,fields,stats,theta,spec,trees,weights,budget=None):
    if spec.teacher_h_solver=='gram_metric_moments':
        from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH
        compiled=getattr(budget,'compiled_moment_h',None) if budget is not None else None
        if compiled is None:
            compiled=CompiledH(C,fields,spec,trees)
            if budget is not None:budget.compiled_moment_h=compiled
        # This caller already charged its scalar value call.
        if budget:budget.tick('prior_tree_inferences',sum(len(t) for t in trees))
        return compiled.evaluate(theta,stats,weights,None,gradient=False)[0]
    value=C.theta_penalty(theta,spec)
    for f,rows,t,a in zip(fields,stats,trees,weights):
        if budget:budget.tick('prior_tree_inferences',len(t))
        prior=C.prior_field(f.h,theta,spec,t)
        for r,(mom,part) in enumerate(zip(rows,prior['parts'])):
            value=value+a*(mom['mass']*(part['logZ']-prior['alpha'][r].log())-(mom['nodes']*part['unary']).sum()-(mom['pairs']*part['pair']).sum())
    return value


def compressed_value_gradient(C,fields,stats,theta,spec,trees,weights,budget=None):
    """Exact additive gradient with at most ONE live field autograd tape.

    Global penalty is differentiated once. Each field's graph is consumed and
    leaves its function scope before the next field; only detached values and
    gradients survive. Logical evaluation/work caps match the all-field path.
    """
    if spec.teacher_h_solver=='gram_metric_moments':
        from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH
        compiled=getattr(budget,'compiled_moment_h',None) if budget is not None else None
        if compiled is None:
            compiled=CompiledH(C,fields,spec,trees)
            if budget is not None:budget.compiled_moment_h=compiled
        return compiled.evaluate(theta,stats,weights,budget)
    if budget:budget.tick('surrogate_value_calls');budget.tick('surrogate_gradient_calls')
    keys=tuple(theta)
    def component(field=None,rows=None,topology=None,weight=None):
        active={k:v.detach().requires_grad_() for k,v in theta.items()}
        with torch.enable_grad():
            if field is None:loss=C.theta_penalty(active,spec)
            else:
                if budget:budget.tick('prior_tree_inferences',len(topology))
                prior=C.prior_field(field.h,active,spec,topology);loss=active['mix'].new_zeros(())
                for r,(mom,part) in enumerate(zip(rows,prior['parts'])):
                    loss=loss+weight*(mom['mass']*(part['logZ']-prior['alpha'][r].log())-(mom['nodes']*part['unary']).sum()-(mom['pairs']*part['pair']).sum())
            if not math.isfinite(float(loss)):raise FloatingPointError('streamed H surrogate')
            gs=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
        gradient={k:torch.zeros_like(active[k]) if g is None else g.detach() for k,g in zip(keys,gs)}
        if any(not bool(torch.isfinite(v).all()) for v in gradient.values()):raise FloatingPointError('streamed H gradient')
        return loss.detach(),gradient
    value,gradient=component()
    for f,rows,t,a in zip(fields,stats,trees,weights):
        contribution,part_gradient=component(f,rows,t,a)
        value=value+contribution
        for k in keys:gradient[k]=gradient[k]+part_gradient[k]
    if not math.isfinite(float(value)) or any(not bool(torch.isfinite(g).all()) for g in gradient.values()):raise FloatingPointError('streamed H accumulated value/gradient')
    return value,gradient


class Coordinates:
    def __init__(self,theta):self.keys=tuple(theta);self.shapes={k:theta[k].shape for k in theta};self.sizes={k:theta[k].numel() for k in theta}
    def pack(self,theta):return torch.cat([theta[k].reshape(-1) for k in self.keys])
    def unpack(self,x):
        out={};start=0
        for k in self.keys:out[k]=x[start:start+self.sizes[k]].reshape(self.shapes[k]);start+=self.sizes[k]
        return out


def compact_bfgs(pairs,budget=None):
    """Hessian action from <=8 rank-two updates, no D-by-D matrix."""
    gamma=1.
    if pairs:
        s,y=pairs[-1];gamma=max(1e-6,min(1e6,float(y@y)/float(s@y)))
    terms=[]
    def apply(v):
        if budget:budget.tick('quadratic_matvecs')
        out=gamma*v
        for Bs,sBs,y,sy in terms:out=out-Bs*((Bs@v)/sBs)+y*((y@v)/sy)
        return out
    for s,y in pairs:
        Bs=apply(s);sBs=float(s@Bs);sy=float(s@y)
        if sBs>0 and sy>0:terms.append((Bs,sBs,y,sy))
    return apply,gamma


def solve_H(C,fields,stats,theta,spec,trees,weights,budget,*,force_spg=False,step_scale=1.):
    if spec.teacher_h_solver=='gram_metric_moments':
        from work.research_hub_20261016.d407_gram_h_solver_v042 import solve_H_metric
        return solve_H_metric(C,fields,stats,theta,spec,trees,weights,budget,force_spg=force_spg,step_scale=step_scale)
    coord=Coordinates(theta);x=coord.pack(theta).detach();history=[];events=[];accepted_steps=0
    def project(v):budget.tick('projections');return coord.pack(C.project_theta(coord.unpack(v),spec)).detach()
    def evaluate(v,gradient=False):
        if gradient:
            value,gs=compressed_value_gradient(C,fields,stats,coord.unpack(v),spec,trees,weights,budget)
            return float(value),coord.pack(gs)
        budget.tick('surrogate_value_calls')
        active=v.detach()
        value=compressed_surrogate(C,fields,stats,coord.unpack(active),spec,trees,weights,budget)
        if not math.isfinite(float(value)):raise FloatingPointError('H surrogate')
        return float(value)
    value,g=evaluate(x,True);initial=value;status='INNER_CAP_INCOMPLETE'
    for inner in range(spec.teacher_h_inner_steps):
        gap=C.h_support_gap(coord.unpack(x),coord.unpack(g),spec)
        if gap['gap']/max(1.,abs(value))<=1e-3:status='FIXED_Q_FW_TOLERANCE';break
        alpha=1.
        if history:
            s,y=history[-1];sy=float(s@y)
            if sy>1e-12*float(s.norm()*y.norm()):alpha=max(1e-8,min(1e4,float(s@s)/sy))
        direction=None;kind='SPG';pairs_used=0
        if not force_spg and accepted_steps>=2 and history:
            B,scale=compact_bfgs(history,budget);z=x.clone();model=0.;cheap_alpha=1/max(scale,1e-6)
            for _ in range(spec.teacher_h_quadratic_steps):
                delta=z-x;mg=g+B(delta);candidate=project(z-cheap_alpha*mg);d=candidate-x
                trial=float(g@d+.5*(d@B(d)))
                if math.isfinite(trial) and trial<model:z=candidate;model=trial;cheap_alpha=min(cheap_alpha*1.5,1e8)
                else:cheap_alpha*=.5
            d=z-x
            if model<0 and -float(g@d)>=1e-12*float(g.norm()*d.norm()):direction=d;kind='PQN';pairs_used=len(history)
        choices=[]
        if direction is not None:choices.append((kind,direction))
        choices.append(('SPG',project(x-step_scale*alpha*g)-x))
        choices.append(('SPG_CONSERVATIVE',project(x-step_scale*alpha*.01*g)-x))
        accepted=False
        for route,d in choices:
            dot=float(g@d)
            if not dot<0:continue
            for trial in range(spec.teacher_h_armijo_trials):
                # Convex interpolation is feasible in exact arithmetic; project
                # again to remove floating box overshoot before strict bundles.
                candidate=project(x+(.5**trial)*d);actual_dot=float(g@(candidate-x))
                if not actual_dot<0:continue
                after=evaluate(candidate)
                if after<=value+1e-4*actual_dot:
                    new_value,new_g=evaluate(candidate,True);s=candidate-x;y=new_g-g
                    curvature=float(s@y)
                    if route!='PQN' and kind=='PQN':history=[]
                    if curvature>1e-12*float(s.norm()*y.norm()):history=(history+[(s.detach(),y.detach())])[-spec.teacher_h_memory:]
                    events.append(dict(inner=inner,route=route,pairs_used=pairs_used if route=='PQN' else 0,
                        before=value,after=new_value,armijo_trial=trial,directional_derivative=dot,provisional=True))
                    x=candidate.detach();value=new_value;g=new_g;accepted=True;accepted_steps+=1;break
            if accepted:break
            if route=='PQN':history=[]
        if not accepted:status='LINESEARCH_INCOMPLETE';break
    return coord.unpack(x),dict(initial=initial,final=value,events=events,status=status,
        gap=C.h_support_gap(coord.unpack(x),coord.unpack(g),spec),memory_pairs=len(history),dense_hessian=False)


def objective_and_posts(C,fields,theta,c,spec,trees,weights,prior,budget):
    budget.tick('original_objective_calls');value=C.gamma_penalty(c,spec,prior)+C.theta_penalty(theta,spec);posts=[]
    for f,t,a in zip(fields,trees,weights):
        budget.tick('posterior_field_inferences');budget.tick('count_tree_sum_products',len(t)*(1+len(spec.dgrid)))
        p=C.count_posterior(f,theta,c,spec,t);value=value-a*p['loglike'];posts.append(C.detached(p))
    if not math.isfinite(float(value)):raise FloatingPointError('original teacher objective')
    return float(value),posts


def emission_statistics(fields,posts,weights,c,spec,budget):
    numerator=torch.zeros_like(c);denominator=torch.zeros_like(c);d=c.new_tensor(spec.dgrid)
    for f,p,a in zip(fields,posts,weights):
        budget.tick('emission_statistic_fields')
        r=sum(p['weights'][j,:,None,None]*torch.stack([v['nodes'] for v in row]) for j,row in enumerate(p['components']))
        numerator+=a*r.sum(0).T@torch.where(f.mask,f.y,0.)
        denominator+=a*(r*d[:,None,None]).sum(0).T@f.mask.double()
    return numerator,denominator


def emission_value(c,numerator,denominator,prior):
    return ((denominator+prior['tau'][None])*c-(numerator+prior['log_power'][None])*c.log()).sum()


def fresh_diagnostics(C,fields,stats,theta,c,spec,trees,weights,prior,original,emission,budget):
    loss,gradient=compressed_value_gradient(C,fields,stats,theta,spec,trees,weights,budget)
    result=C.h_support_gap(theta,gradient,spec);num,den=emission
    proposed=((num+prior['log_power'][None])/(den+prior['tau'][None])).clamp(spec.emission_lower,spec.emission_upper)
    gain=max(0.,float(emission_value(c,num,den,prior)-emission_value(proposed,num,den,prior)))
    result.update(normalized_gap=result['gap']/max(1.,abs(float(loss))),fresh_q=True,emission_surrogate_gain=gain,
        emission_relative_gain=gain/max(1.,abs(original)),emission_max_displacement=float((proposed-c).abs().max()),outer_GEM_nonconvex=True,
        criterion='unchanged_FW1e-3_and_emission1e-4',additional_bound_used=False)
    return result,proposed


def fit_teacher_atomic(C,fields,theta,c,spec,trees,weights,prior,control=None):
    """ONE exact q per accepted state, atomic theta+cT original-J transaction."""
    budget=Budget(spec,control);theta=C.detached(theta);c=c.detach().clone();start=C.detached(theta);events=[]
    objective,posts=objective_and_posts(C,fields,theta,c,spec,trees,weights,prior,budget);initial=objective
    stats=compress_posterior(posts,trees);emission=emission_statistics(fields,posts,weights,c,spec,budget)
    diagnostics,proposal=fresh_diagnostics(C,fields,stats,theta,c,spec,trees,weights,prior,objective,emission,budget)
    def adequate(d):return d['normalized_gap']<=1e-3 and d['emission_relative_gain']<=1e-4
    def accept(iteration):
        if control is not None:control.accept(dict(kind='teacher',theta=theta,cT=c,prior=prior,spec=asdict(spec),objective=objective,
            iteration=iteration,diagnostics=diagnostics,optimizer_source_sha=source_sha()),phase='teacher.accepted',work=dict(iteration=iteration,**budget.work))
    accept(-1);status='SUPPORTED_STATIONARY_INITIALIZATION' if adequate(diagnostics) else 'OPTIMIZATION_INCOMPLETE'
    for outer in range(spec.teacher_steps):
        if adequate(diagnostics):break
        old_objective=objective;num,den=emission;old_em=float(emission_value(c,num,den,prior));attempts=[];committed=False
        try:
            for fallback in range(2):
                budget.tick('emission_proposals');candidate_c=(proposal if fallback==0 else c+.5*(proposal-c)).detach()
                candidate_em=float(emission_value(candidate_c,num,den,prior))
                if not math.isfinite(candidate_em) or candidate_em>old_em:
                    attempts.append(dict(block='outer_guard',fallback=fallback,accepted=False,reason='EMISSION_SURROGATE_INCREASE'));continue
                candidate_theta,h_report=solve_H(C,fields,stats,theta,spec,trees,weights,budget,force_spg=bool(fallback),step_scale=.5 if fallback else 1.)
                candidate_j,candidate_posts=objective_and_posts(C,fields,candidate_theta,candidate_c,spec,trees,weights,prior,budget)
                ok=math.isfinite(candidate_j) and candidate_j<=old_objective and h_report['final']<=h_report['initial']
                attempts.append(dict(block='outer_guard',fallback=fallback,accepted=ok,objective=candidate_j,
                    frozen_q_surrogate_change=h_report['final']-h_report['initial']+candidate_em-old_em))
                if ok:
                    # Compute fresh exact diagnostics before publishing either block.
                    new_stats=compress_posterior(candidate_posts,trees)
                    new_emission=emission_statistics(fields,candidate_posts,weights,candidate_c,spec,budget)
                    new_diagnostics,new_proposal=fresh_diagnostics(C,fields,new_stats,candidate_theta,candidate_c,spec,trees,weights,prior,candidate_j,new_emission,budget)
                    if control is not None:control.check('teacher.pqn.atomic.before_accept')
                    # Published acceptance precedes assigning local transaction state.
                    if control is not None:control.accept(dict(kind='teacher',theta=candidate_theta,cT=candidate_c,prior=prior,spec=asdict(spec),
                        objective=candidate_j,iteration=outer,diagnostics=new_diagnostics,optimizer_source_sha=source_sha()),
                        phase='teacher.accepted',work=dict(iteration=outer,**budget.work))
                    theta=C.detached(candidate_theta);c=candidate_c.clone();objective=candidate_j;stats=new_stats;emission=new_emission;diagnostics=new_diagnostics;proposal=new_proposal
                    trials=[dict(block='emission',accepted=True,original_outer_commit=True)]+[dict(block='H',accepted=True,original_outer_commit=True,**e) for e in h_report['events']]
                    events.append(dict(iteration=outer,after=objective,trials=trials,attempts=attempts,H=h_report,diagnostics=diagnostics));committed=True;break
            if not committed:
                events.append(dict(iteration=outer,after=objective,trials=[],attempts=attempts,diagnostics=diagnostics))
                status='NUMERICAL_TRANSACTION_FAILURE';break
        except WorkLimit:
            status='CALL_BUDGET_EXHAUSTED';break
        status='LOCAL_STATIONARY_DIAGNOSTICS' if adequate(diagnostics) else 'OPTIMIZATION_INCOMPLETE'
    diagnostics['H_movement_squared']=sum(float((theta[k]-start[k]).square().sum()) for k in theta)
    diagnostics['supported_stationary_initialization']=status=='SUPPORTED_STATIONARY_INITIALIZATION'
    return theta,c,dict(initial=initial,final=objective,events=events,diagnostics=diagnostics,status=status,
        weighting='same fixed source/support weights for BOTH teacher GEM blocks; H never divided by G',fixed_scale_prior=True,
        optimizer=dict(mode=spec.teacher_h_solver,source_sha256=source_sha(),max_pairs=spec.teacher_h_memory,max_quadratic_steps=spec.teacher_h_quadratic_steps,
            atomic_original_commits=True,old_initializer_supported=False,trainer_resume=False),solver_work=dict(budget.work,total_budgeted_calls=budget.total),
        cost_scope='explicit algorithm call counts; count_tree_sum_products includes R*(1+Q) per original field inference; no kernel FLOP claim')
