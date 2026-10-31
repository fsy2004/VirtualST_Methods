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


class StateVarianceMetric:
    """Diagonal-node/state curvature surrogate, NOT exact correlated-tree Fisher."""
    def __init__(self,compiled,stats,weights,spec,budget=None):
        self.budget=budget;X=torch.cat([x for x,_ in compiled.parts]);variance=[]
        for (x,_),rows,priors,a in zip(compiled.parts,stats,compiled.last_prior_nodes,weights):
            v=torch.zeros(len(x),spec.states,dtype=torch.float64)
            for mom,p in zip(rows,priors):v+=float(a)*mom['mass']*(p*(1-p))
            if v.min() < -1e-12:raise ArithmeticError('negative categorical variance')
            variance.append(v.clamp_min(0)) # roundoff clipping of metric only, never probability/loss.
        b=torch.cat(variance).T;self.U=b.sqrt()[:,:,None]*X[None]
        h0=2*spec.theta_ridge/(X.shape[1]*spec.states);diagmean=self.U.square().sum((1,2))/X.shape[1]
        self.delta=torch.maximum(torch.full_like(diagmean,h0),1e-8*torch.maximum(torch.ones_like(diagmean),diagmean));self.rho=(self.delta+diagmean).clamp_min(1e-8);self.c=self.delta+self.rho
        if budget:budget.tick('state_metric_factorizations',spec.states)
        self.factor=torch.linalg.cholesky(torch.eye(len(X),dtype=torch.float64)[None]+(self.U@self.U.transpose(1,2))/self.c[:,None,None])
    def apply(self,W):
        if self.budget:self.budget.tick('state_gram_matvecs',W.shape[1])
        v=W.T[:,:,None];return (self.delta[:,None,None]*v+self.U.transpose(1,2)@(self.U@v)).squeeze(-1).T
    def shifted_solve(self,rhs):
        if self.budget:self.budget.tick('state_metric_linear_solves',rhs.shape[1])
        v=rhs.T[:,:,None];solved=torch.cholesky_solve(self.U@v,self.factor)
        return (v/self.c[:,None,None]-self.U.transpose(1,2)@solved/(self.c[:,None,None]**2)).squeeze(-1).T
    def proposal(self,x,g,eta,bound,budget=None,sweeps=64):
        z=x.clone();u=torch.zeros_like(x);Mx=self.apply(x);rho=self.rho[None,:];n=x.numel()
        for j in range(sweeps):
            if budget:budget.tick('projections')
            rhs=Mx-eta*g+rho*(z-u);v=self.shifted_solve(rhs);error=self.apply(v)+rho*v-rhs
            residual=float((error.norm(dim=0)/rhs.norm(dim=0).clamp_min(1)).max())
            if not math.isfinite(residual) or residual>1e-10:raise ArithmeticError('statewise Woodbury residual')
            old=z;z=(v+u).clamp(-bound,bound);u=u+v-z;primal=float((v-z).norm());dual=float((rho*(z-old)).norm());ep=math.sqrt(n)*1e-8+1e-4*max(float(v.norm()),float(z.norm()));ed=math.sqrt(n)*1e-8+1e-4*float((rho*u).norm())
            info=dict(sweeps=j+1,primal=primal,dual=dual,converged=primal<=ep and dual<=ed,linear_residual=residual)
            if info['converged']:break
        info['cap_hit']=not info['converged'];return z,info


def solve_H_metric(C,fields,stats,theta,spec,trees,weights,budget,*,force_spg=False,step_scale=1.):
    compiled=getattr(budget,'compiled_moment_h',None)
    if compiled is None:compiled=CompiledH(C,fields,spec,trees);budget.compiled_moment_h=compiled
    x=C.detached(theta);value,g=compiled.evaluate(x,stats,weights,budget);value=float(value);initial=value;events=[];status='INNER_CAP_INCOMPLETE';metric=None;unary_since_refresh=0;eta={'unary':1.,'edge_mix':1.};last={'unary':-1,'edge_mix':-1};refreshes=0
    for inner in range(spec.teacher_h_inner_steps):
        gap=C.h_support_gap(x,g,spec);tolerance=1e-3*max(1.,abs(value))
        if gap['gap']<=tolerance:status='FIXED_Q_FW_TOLERANCE';break
        parts={'unary':max(0.,gap['parts']['unary']),'edge_mix':max(0.,gap['parts']['edge']+gap['parts']['mix'])}
        block=max(parts,key=parts.get)
        for other in parts:
            if inner-last[other]>=8 and parts[other]>tolerance/3:block=other;break
        accepted=False
        for block in (block,'edge_mix' if block=='unary' else 'unary'):
            keys=('unary',) if block=='unary' else ('edge','mix')
            if not force_spg:
                if block=='unary' and (metric is None or unary_since_refresh>=4):
                    try:metric=StateVarianceMetric(compiled,stats,weights,spec,budget)
                    except (ArithmeticError,torch.linalg.LinAlgError):metric=None
                    unary_since_refresh=0;eta['unary']=1.;refreshes+=1
                for trial in range(12 if block!='unary' or metric is not None else 0):
                    budget.tick('state_metric_proposals');step=step_scale*eta[block]*(.5**trial)
                    try:
                        candidate=C.detached(x);info={}
                        if block=='unary':candidate['unary'],info=metric.proposal(x['unary'],g['unary'],step,spec.theta_bound,budget)
                        else:
                            candidate['edge']=x['edge']-step*g['edge'];candidate['mix']=x['mix']-step*g['mix']
                        budget.tick('projections');candidate=C.project_theta(candidate,spec);d={k:candidate[k]-x[k] for k in keys};linear=sum(float((g[k]*d[k]).sum()) for k in keys)
                        quadratic=float((d['unary']*metric.apply(d['unary'])).sum()) if block=='unary' else sum(float(d[k].square().sum()) for k in keys)
                        if not (math.isfinite(linear) and linear<0 and linear+.5*quadratic/step<=-.01*quadratic/step):continue
                        after,_=compiled.evaluate(candidate,stats,weights,budget,gradient=False)
                        if float(after)>value+1e-4*linear:continue
                        new_value,new_g=compiled.evaluate(candidate,stats,weights,budget);events.append(dict(inner=inner,route='STATE_VARIANCE_ORIGINAL_BLOCK',parameter_block=block,before=value,after=float(new_value),armijo_trial=trial,eta=step,ADMM=info,provisional=True))
                        if block=='edge_mix':
                            sy=sum(float(d[k].mul(new_g[k]-g[k]).sum()) for k in keys);ss=sum(float(d[k].square().sum()) for k in keys);yn=sum(float((new_g[k]-g[k]).square().sum()) for k in keys)
                            eta[block]=max(1e-8,min(1e4,ss/sy)) if sy>1e-12*math.sqrt(ss*yn) else 1.
                        else:eta[block]=min(16.,step*1.5);unary_since_refresh+=1
                        x=C.detached(candidate);value=float(new_value);g=new_g;last[block]=inner;accepted=True;break
                    except ArithmeticError:break
            if not accepted:
                budget.tick('projections');candidate=C.project_theta({k:x[k]-g[k] if k in keys else x[k] for k in x},spec);d={k:candidate[k]-x[k] for k in keys};linear=sum(float((g[k]*d[k]).sum()) for k in keys)
                if linear<0:
                    for trial in range(spec.teacher_h_armijo_trials):
                        candidate=C.project_theta({k:x[k]+(.5**trial)*d[k] if k in keys else x[k] for k in x},spec);budget.tick('projections');actual=sum(float((g[k]*(candidate[k]-x[k])).sum()) for k in keys);after,_=compiled.evaluate(candidate,stats,weights,budget,gradient=False)
                        if actual<0 and float(after)<=value+1e-4*actual:
                            nv,ng=compiled.evaluate(candidate,stats,weights,budget);events.append(dict(inner=inner,route='EUCLIDEAN_BLOCK_FALLBACK',parameter_block=block,before=value,after=float(nv),armijo_trial=trial,provisional=True));x=C.detached(candidate);value=float(nv);g=ng;last[block]=inner;accepted=True;metric=None;break
            if accepted:break
        if not accepted:status='LINESEARCH_INCOMPLETE';break
    return x,dict(initial=initial,final=value,events=events,status=status,gap=C.h_support_gap(x,g,spec),memory_pairs=0,dense_hessian=False,metric='per-state diagonal-node categorical-variance Gram; NOT full tree Fisher; original boxes',metric_refreshes=refreshes,schedule='largest original block FW gap with8-step significant-block starvation guard',accepted_steps=len(events))
