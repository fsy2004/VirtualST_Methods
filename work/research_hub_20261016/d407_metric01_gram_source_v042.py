"""Original-coordinate feature-metric proximal H solver; same-law finite proposal.
Gram is a conditioning metric, NOT exact tree Fisher or objective regularization.
"""
import math
import torch
from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH

class GramMetric:
    def __init__(self,compiled,weights,spec,budget=None):
        self.budget=budget
        if budget:budget.tick('gram_factorizations')
        self.U=torch.cat([math.sqrt(float(a))*X for (X,_),a in zip(compiled.parts,weights)])
        self.delta=max(2*spec.theta_ridge/(self.U.shape[1]*spec.states),1e-8)
        self.rho=max(self.delta+float(self.U.square().sum()/self.U.shape[1]),1e-8)
        self.c=self.delta+self.rho
        self.factor=torch.linalg.cholesky(torch.eye(len(self.U),dtype=torch.float64)+(self.U@self.U.T)/self.c)
    def apply(self,W):
        if self.budget:self.budget.tick('gram_matvecs')
        return self.delta*W+self.U.T@(self.U@W)
    def shifted_solve(self,rhs):
        if self.budget:self.budget.tick('metric_linear_solves')
        return rhs/self.c-self.U.T@torch.cholesky_solve(self.U@rhs,self.factor)/(self.c*self.c)
    def proposal(self,x,g,eta,bound,budget=None,sweeps=64):
        z=x.clone();u=torch.zeros_like(x);Mx=self.apply(x);info={};n=x.numel()
        for j in range(sweeps):
            if budget:budget.tick('projections')
            rhs=Mx-eta*g+self.rho*(z-u);v=self.shifted_solve(rhs)
            residual=float((self.apply(v)+self.rho*v-rhs).norm())/max(1.,float(rhs.norm()))
            if not math.isfinite(residual) or residual>1e-10:raise ArithmeticError('Gram Woodbury residual')
            old=z;z=(v+u).clamp(-bound,bound);u=u+v-z
            primal=float((v-z).norm());dual=self.rho*float((z-old).norm());ep=math.sqrt(n)*1e-8+1e-4*max(float(v.norm()),float(z.norm()));ed=math.sqrt(n)*1e-8+1e-4*float((self.rho*u).norm())
            info=dict(sweeps=j+1,primal=primal,dual=dual,primal_tolerance=ep,dual_tolerance=ed,linear_residual=residual,converged=primal<=ep and dual<=ed)
            if info['converged']:break
        info['cap_hit']=not info['converged'];return z,info


def solve_H_metric(C,fields,stats,theta,spec,trees,weights,budget,*,force_spg=False,step_scale=1.):
    compiled=getattr(budget,'compiled_moment_h',None)
    if compiled is None:
        compiled=CompiledH(C,fields,spec,trees);budget.compiled_moment_h=compiled
    metric=getattr(budget,'gram_metric',None)
    if metric is None:metric=GramMetric(compiled,weights,spec,budget);budget.gram_metric=metric
    x=C.detached(theta);value,g=compiled.evaluate(x,stats,weights,budget);value=float(value);initial=value;events=[];eta=1.;status='INNER_CAP_INCOMPLETE'
    dot=lambda a,b:sum(float((a[k]*b[k]).sum()) for k in a)
    for inner in range(spec.teacher_h_inner_steps):
        gap=C.h_support_gap(x,g,spec)
        if gap['gap']/max(1.,abs(value))<=1e-3:status='FIXED_Q_FW_TOLERANCE';break
        accepted=False;proposals=[]
        if not force_spg:
            for trial in range(12):
                budget.tick('metric_proposals');step=step_scale*eta*(.5**trial)
                try:
                    unary,info=metric.proposal(x['unary'],g['unary'],step,spec.theta_bound,budget)
                    budget.tick('projections');candidate=C.project_theta(dict(unary=unary,edge=x['edge']-step*g['edge'],mix=x['mix']-step*g['mix']),spec)
                    d={k:candidate[k]-x[k] for k in x};linear=dot(g,d);quadratic=float((d['unary']*metric.apply(d['unary'])).sum())+float(d['edge'].square().sum()+d['mix'].square().sum());model=linear+.5*quadratic/step
                    if not (math.isfinite(model) and linear<0 and model<=-.01*quadratic/step):continue
                    after,_=compiled.evaluate(candidate,stats,weights,budget,gradient=False);after=float(after)
                    if after<=value+1e-4*linear:
                        new_value,new_g=compiled.evaluate(candidate,stats,weights,budget)
                        events.append(dict(inner=inner,route='GRAM_ADMM_ORIGINAL_BOX',before=value,after=float(new_value),armijo_trial=trial,eta=step,ADMM=info,provisional=True))
                        x=C.detached(candidate);value=float(new_value);g=new_g;eta=min(1.,step*1.5);accepted=True;break
                except ArithmeticError:break
        if not accepted:
            # Exact original-coordinate Euclidean SPG direction, bounded Armijo.
            alpha=min(1.,eta)*step_scale;budget.tick('projections');candidate=C.project_theta({k:x[k]-alpha*g[k] for k in x},spec);d={k:candidate[k]-x[k] for k in x};linear=dot(g,d)
            if linear<0:
                for trial in range(spec.teacher_h_armijo_trials):
                    budget.tick('projections');candidate=C.project_theta({k:x[k]+(.5**trial)*d[k] for k in x},spec);actual=dot(g,{k:candidate[k]-x[k] for k in x});after,_=compiled.evaluate(candidate,stats,weights,budget,gradient=False)
                    if actual<0 and float(after)<=value+1e-4*actual:
                        new_value,new_g=compiled.evaluate(candidate,stats,weights,budget);events.append(dict(inner=inner,route='EUCLIDEAN_SPG_FALLBACK',before=value,after=float(new_value),armijo_trial=trial,provisional=True));x=C.detached(candidate);value=float(new_value);g=new_g;accepted=True;break
        if not accepted:status='LINESEARCH_INCOMPLETE';break
    return x,dict(initial=initial,final=value,events=events,status=status,gap=C.h_support_gap(x,g,spec),memory_pairs=0,dense_hessian=False,metric='deltaI+weighted_XtX; original-coordinate boxes, Woodbury linear solve only',metric_delta=metric.delta,metric_rho=metric.rho)
