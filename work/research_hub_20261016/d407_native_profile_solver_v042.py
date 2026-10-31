"""Composed same-model native learner: cached exact mean, spectral profile proposals.
Count/teacher producers are unchanged. No theta penalty or new statistical term.
"""
from dataclasses import asdict
import hashlib,math
from pathlib import Path
import torch
from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH
from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head
from work.research_hub_20261016.d406_fit_control_v041 import controlled_fit

def source_sha():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class NativeCache:
    def __init__(self,C,fields,spec,trees,weights,control=None):
        self.C=C;self.fields=fields;self.spec=spec;self.weights=weights;self.control=control;self.compiled=CompiledH(C,fields,spec,trees)
    def check(self,phase):
        if self.control is not None:self.control.check('native.profile.'+phase)
    def priors(self,theta):
        C=self.C;spec=self.spec;alpha=torch.softmax(theta['mix'],0);result=[]
        for X,rows in self.compiled.parts:
            self.check('prior.field');unary=X@theta['unary'];parts=[]
            for edges,F in rows:
                pair=(F@theta['edge'])[:,None,None]*self.compiled.center[None] if spec.interaction_family=='potts' else torch.einsum('eh,hkl->ekl',F,theta['edge'])
                part=C.tree_sum_product(unary,pair,edges);parts.append(dict(part,unary=unary,pair=pair,topology=edges))
            result.append(dict(alpha=alpha,parts=parts,gamma=sum(a*p['nodes'] for a,p in zip(alpha,parts))))
        return result
    def value(self,c,priors):
        value=c.new_zeros(())
        for f,p in zip(self.fields,priors):
            for start in range(0,c.shape[1],self.spec.gene_block):
                self.check('objective.gene');end=start+self.spec.gene_block;mask=f.mask[:,start:end];error=(p['gamma']@c[:,start:end]-torch.where(mask,f.y[:,start:end],0.))[mask];value=value+self.weights[f.source]*error.square().sum()
        return value+(self.spec.native_ridge/c.shape[1])*c.square().sum()
    def gradient(self,theta,c):
        active={k:v.detach().requires_grad_() for k,v in theta.items()};priors=self.priors(active);loss=self.value(c.detach(),priors);grads=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
        g={k:torch.zeros_like(active[k]) if v is None else v.detach() for k,v in zip(active,grads)}
        if any(not torch.isfinite(v).all() for v in g.values()):raise FloatingPointError('native profile gradient')
        return float(loss.detach()),g,self.C.detached(priors)
    def head(self,priors,warm=None):
        self.check('head.before');c,cert=refit_native_head([p['gamma'].detach() for p in priors],[f.y for f in self.fields],[f.mask for f in self.fields],[f.source for f in self.fields],self.weights,ridge=self.spec.native_ridge,upper=self.spec.native_upper,gene_block=self.spec.gene_block,warm=warm,max_sweeps=4096,control=self.control)
        cert['backend']='same_adaptive_native_head_v041_cached_features';self.check('head.after')
        if self.control is not None and cert.get('status')!='HEAD_ADEQUATE':self.control.stop('HEAD_INCOMPLETE','native.profile.head',cert)
        return c,cert
    def KL(self,reference,priors,support):
        total=priors[0]['alpha'].new_zeros(())
        for weight,ref,p in zip(support,reference,priors):
            self.check('KL.field');value=(ref['alpha']*(ref['alpha'].log()-p['alpha'].log())).sum()
            for a,old,new in zip(ref['alpha'],ref['parts'],p['parts']):value=value+a*((old['nodes']*(old['unary']-new['unary'])).sum()+(old['edges']*(old['pair']-new['pair'])).sum()-old['logZ']+new['logZ'])
            total=total+weight*value
        return float(total)


def original_probe(cache,theta,c,g,value,rawscale,support,reference,teacher_enabled):
    C=cache.C;spec=cache.spec;best=0.;feasible=0
    with torch.no_grad():
        for trial in range(spec.backtracks):
            candidate=C.project_theta({k:theta[k]-spec.native_h_step*(.5**trial)*g[k] for k in theta},spec);priors=cache.priors(candidate)
            if teacher_enabled and cache.KL(reference,priors,support)>spec.native_kl_delta:continue
            after=float(cache.value(c,priors));feasible+=1;best=max(best,value-after)
    return dict(scope='UNCHANGED fixed-head original .05/backtrack feasible decrease diagnostic; no global KKT',feasible_trials=feasible,maximum_raw_risk_scaled_decrease=best/rawscale)


@controlled_fit
def fit_native_profile(C,fields,panel,*,spec,teacher_enabled=True,teacher_bundle=None,control=None):
    fields=C._validate_fitting_fields(fields,panel,spec);support,weights=C.source_weights(fields)
    if teacher_enabled:
        if teacher_bundle is None:raise ValueError('explicit already-qualified shared teacher required')
        bundle=C.validate_teacher_bundle(teacher_bundle,fields,panel,spec)
        if bundle['teacher_report'].get('status') not in ('LOCAL_STATIONARY_DIAGNOSTICS','SUPPORTED_STATIONARY_INITIALIZATION'):raise ValueError('teacher must qualify before native consumption')
        theta=C.detached(bundle['theta']);trees=bundle['trees'];reference=bundle['full_H_prior']
    else:
        if teacher_bundle is not None:raise ValueError('clean removal forbids teacher ancestry')
        bundle=None;trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,support,spec,control=control);theta,_=C.initial_parameters(fields,spec,prior,support);reference=None
    cache=NativeCache(C,fields,spec,trees,weights,control);cache.check('start');priors=cache.priors(theta);c,certificate=cache.head(priors);value,g,priors=cache.gradient(theta,c);initial=value;rawscale=C.native_raw_risk_scale(fields,weights,control);events=[];alpha=spec.native_h_step;probe=None;status='OPTIMIZATION_INCOMPLETE'
    def publish(outer,theta,c,value,certificate,probe):
        cache.check('before_accept')
        if control is not None:control.accept(dict(kind='native',theta=theta,cN=c,spec=asdict(spec),panel=tuple(panel),objective=value,certificate=certificate,outer=outer,probe=probe,composed_optimizer_sha=source_sha()),phase='native.profile.accepted',work=dict(outer=outer))
    publish(-1,theta,c,value,certificate,None)
    for outer in range(spec.native_steps+1):
        if outer%5==0 or outer==spec.native_steps:
            probe=original_probe(cache,theta,c,g,value,rawscale,support,reference,teacher_enabled)
            if certificate.get('status')=='HEAD_ADEQUATE' and probe['feasible_trials']>0 and probe['maximum_raw_risk_scaled_decrease']<=1e-4:status='LOCAL_FINITE_DIAGNOSTICS_QUALIFIED';break
        if outer==spec.native_steps:break
        committed=False;old=C.detached(theta);oldg=C.detached(g);trials=[]
        for route,step in [('SPECTRAL_PROFILE_PROPOSAL',alpha),('ORIGINAL_PROJECTED_FALLBACK',spec.native_h_step)]:
            z=C.project_theta({k:theta[k]-step*g[k] for k in theta},spec);d={k:z[k]-theta[k] for k in theta};dot=sum(float((g[k]*d[k]).sum()) for k in theta)
            if not dot<0:continue
            for trial in range(spec.backtracks):
                cache.check('trial.before');candidate=C.project_theta({k:theta[k]+(.5**trial)*d[k] for k in theta},spec);actual=sum(float((g[k]*(candidate[k]-theta[k])).sum()) for k in theta)
                if not actual<0:continue
                with torch.no_grad():
                    cp=cache.priors(candidate);kl=cache.KL(reference,cp,support) if teacher_enabled else 0.;held=float(cache.value(c,cp))
                if (teacher_enabled and kl>spec.native_kl_delta) or not math.isfinite(held) or held>value+1e-4*actual:continue
                cc,ccert=cache.head(cp,warm=c);after=float(cache.value(cc,cp));accepted=math.isfinite(after) and after<=value+1e-4*actual and after<=held+32*torch.finfo(torch.float64).eps*max(1.,abs(held))
                trials.append(dict(route=route,trial=trial,held=held,after=after,KL=kl,accepted=accepted))
                if not accepted:continue
                cache.check('trial.before_accept');publish(outer,candidate,cc,after,ccert,None)
                theta=C.detached(candidate);c=cc.detach();certificate=ccert;value,g,priors=cache.gradient(theta,c);committed=True;break
            if committed:break
        events.append(dict(outer=outer,accepted=committed,after=value,trials=trials,alpha=alpha))
        if not committed:status='LINESEARCH_INCOMPLETE';break
        s={k:theta[k]-old[k] for k in theta};y={k:g[k]-oldg[k] for k in theta};ss=sum(float(v.square().sum()) for v in s.values());yy=sum(float(v.square().sum()) for v in y.values());sy=sum(float((s[k]*y[k]).sum()) for k in s)
        if sy>1e-12*math.sqrt(ss*yy) and ss>0 and yy>0:alpha=max(1e-6,min(100.,ss/sy if len(events)%2 else sy/yy))
        else:alpha=spec.native_h_step
    if probe is None or status!='LOCAL_FINITE_DIAGNOSTICS_QUALIFIED':probe=original_probe(cache,theta,c,g,value,rawscale,support,reference,teacher_enabled)
    qualified=certificate.get('status')=='HEAD_ADEQUATE' and probe['feasible_trials']>0 and probe['maximum_raw_risk_scaled_decrease']<=1e-4
    status='LOCAL_FINITE_DIAGNOSTICS_QUALIFIED' if qualified else status
    schema='d405.poisson_countfield_native_fullpair.v040' if spec.interaction_family=='full_symmetric_centered' else 'd405.poisson_countfield_native_potts.v040'
    state=dict(schema=schema,panel=tuple(panel),theta=C.detached(theta),cN=c.detach(),spec=asdict(spec),adapter=None,provenance=dict(teacher_enabled=teacher_enabled,teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,teacher_fitting_identity=bundle['fitting_identity'] if bundle else None,model_source_sha=C.producer_sha(),composed_native_optimizer_sha=source_sha(),numeric_operation='MONOTONE_SPECTRAL_PROJECTED_ALTERNATING_PROFILE',no_theta_penalty=True))
    return dict(state=state,model=C.CountFieldNative(state),report=dict(teacher=dict(status='QUALIFIED_SHARED_TEACHER_REUSED' if bundle else 'DIRECT_NATIVE_REMOVAL_NO_TEACHER',bundle_identity=bundle['bundle_identity'] if bundle else None),native=dict(initial=initial,final=value,events=events,certificate=certificate,minimum_local_probe=probe,status=status),optimizer=dict(source_sha=source_sha(),secant='heuristic_inexact_profile_NOT_exact_Hessian',probe_every5=True,outer_cap=spec.native_steps,alpha_min=1e-6,alpha_max=100.,original_objective_Armijo=True,original_head_criteria=True),scientific_status='BOTH_ACTIVE_UNPROVEN'))
