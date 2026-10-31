"""Fresh original context prefix + spectral native profile, same model/objective."""
from dataclasses import asdict,replace
import copy,hashlib,math
from pathlib import Path
import torch
from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head
from work.research_hub_20261016.d406_fit_control_v041 import controlled_fit

def source_sha():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class ContextCache:
    def __init__(self,C,net,fields,trees,weights,spec,control):self.C=C;self.net=net;self.fields=fields;self.trees=trees;self.weights=weights;self.spec=spec;self.control=control
    def check(self,s):
        if self.control is not None:self.control.check('context.profile.'+s)
    def features(self):return [self.net(f.h,t,native_only=True,control=self.control) for f,t in zip(self.fields,self.trees)]
    def value(self,c,features):
        value=c.new_zeros(())
        for field,z in zip(self.fields,features):
            for b in range(0,c.shape[1],self.spec.gene_block):
                self.check('objective.gene');end=b+self.spec.gene_block;m=field.mask[:,b:end];value=value+self.weights[field.source]*(z@c[:,b:end]-torch.where(m,field.y[:,b:end],0.))[m].square().sum()
        return value+self.spec.native_ridge/c.shape[1]*c.square().sum()
    def gradient(self,c):
        features=self.features();loss=self.value(c.detach(),features);params=tuple(self.net.parameters());raw=torch.autograd.grad(loss,params,allow_unused=True);g=[torch.zeros_like(p) if v is None else v.detach() for p,v in zip(params,raw)]
        if any(not torch.isfinite(v).all() for v in g):raise FloatingPointError('native context profile gradient')
        return float(loss.detach()),g,[v.detach() for v in features]
    def head(self,features,warm):
        self.check('head.before');c,cert=refit_native_head([v.detach() for v in features],[f.y for f in self.fields],[f.mask for f in self.fields],[f.source for f in self.fields],self.weights,ridge=self.spec.native_ridge,upper=self.spec.native_upper,gene_block=self.spec.gene_block,warm=warm,max_sweeps=4096,control=self.control);self.check('head.after')
        if self.control is not None and cert.get('status')!='HEAD_ADEQUATE':self.control.stop('HEAD_INCOMPLETE','context.profile.head',cert)
        return c,cert


@controlled_fit
def fit_context_profile(C,G,fields,panel,*,teacher_spec,spec,mode,bundle=None,control=None):
    if mode not in ('unconstrained','clean'):raise ValueError('only exactly unbounded/clean native constraints supported')
    if mode=='clean' and bundle is not None:raise ValueError('clean mode has no teacher ancestry')
    if mode=='unconstrained':
        if bundle is None:raise ValueError('explicit qualified canonical teacher required')
        bundle=C.validate_teacher_bundle(bundle,fields,panel,teacher_spec)
        if bundle['teacher_report'].get('status') not in ('LOCAL_STATIONARY_DIAGNOSTICS','SUPPORTED_STATIONARY_INITIALIZATION'):raise ValueError('teacher not qualified')
    # Fresh seed405 construction and unchanged full distillation; never an old predictor initializer.
    prefix_spec=replace(spec,native_steps=1);prefix=G.fit_core(fields,panel,teacher_spec=teacher_spec,spec=prefix_spec,mode=mode,bundle=bundle,control=control)
    state0=prefix['state'];model=G.ContextNative(state0);net=model.net;net.spec=spec;fields=C._validate_fitting_fields(fields,panel,teacher_spec);support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,teacher_spec) for f in fields];cache=ContextCache(C,net,fields,trees,weights,spec,control);c=state0['cN'].clone();certificate=prefix['report']['native']['certificate'];rawscale=C.native_raw_risk_scale(fields,weights,control);value,g,features=cache.gradient(c);initial=prefix['report']['native']['initial'];prefix_attempts=len(prefix['report']['native']['events']);remaining=max(0,spec.native_steps-prefix_attempts);events=[];alpha=spec.step;previous_change=None;status='OPTIMIZATION_INCOMPLETE';diag=None
    params=tuple(net.parameters())
    def publish(outer):
        cache.check('before_accept')
        if control is not None:control.accept(dict(kind='context_native',weights=net.state_dict(),cN=c,objective=value,certificate=certificate,panel=tuple(panel),D=fields[0].h.x.shape[1],spec=asdict(spec),teacher_spec=asdict(teacher_spec),teacher_bundle_identity=state0['provenance']['teacher_bundle_identity'],work=dict(outer=outer,prefix_attempts=prefix_attempts,composed_source=source_sha())),phase='context.profile.accepted',work=dict(outer=outer))
    publish(-1)
    for outer in range(remaining+1):
        if outer%5==0 or outer==remaining:
            diag=G.local_projected_diagnostic(net,g,spec,rawscale)
            if certificate.get('status')=='HEAD_ADEQUATE' and diag['raw_risk_scaled_descent']<=1e-4:status='COMPOSED_MINIMUM_DIAGNOSTICS_QUALIFIED';break
        if outer==remaining:break
        old={k:v.detach().clone() for k,v in net.state_dict().items()};oldg=[v.clone() for v in g];committed=False;trials=[];oldvalue=value
        try:
            # Combined spectral/fallback allowance is original10 trials, retaining total2000 including distillation.
            spectral_trials=min(3,max(1,spec.backtracks//2));routes=[('PROFILE_BB',alpha,spectral_trials),('ORIGINAL_PROJECTED_FALLBACK',spec.step,spec.backtracks-spectral_trials)]
            for route,step,limit in routes:
                if limit<=0:continue
                with torch.no_grad():
                    net.load_state_dict(old);direction=[(p-step*grad).clamp(-spec.parameter_bound,spec.parameter_bound)-p for p,grad in zip(params,g)]
                if sum(float((grad*d).sum()) for grad,d in zip(g,direction))>=0:continue
                for trial in range(limit):
                    cache.check('trial.before')
                    with torch.no_grad():
                        net.load_state_dict(old)
                        for p,x,d in zip(params,old.values(),direction):p.copy_(x+(.5**trial)*d)
                        net.project();actual=sum(float((grad*(p-old[name])).sum()) for (name,p),grad in zip(net.named_parameters(),g));cf=cache.features();held=float(cache.value(c,cf))
                    if actual>=0 or not math.isfinite(held) or held>value+1e-4*actual:continue
                    cc,cert=cache.head(cf,c);after=float(cache.value(cc,cf));okay=math.isfinite(after) and after<=value+1e-4*actual and after<=held+32*torch.finfo(torch.float64).eps*max(1.,abs(held));trials.append(dict(route=route,trial=trial,accepted=okay,held=held,after=after))
                    if not okay:continue
                    cache.check('trial.before_accept')
                    if control is not None:control.accept(dict(kind='context_native',weights=net.state_dict(),cN=cc,objective=after,certificate=cert,panel=tuple(panel),D=fields[0].h.x.shape[1],spec=asdict(spec),teacher_spec=asdict(teacher_spec),teacher_bundle_identity=state0['provenance']['teacher_bundle_identity'],work=dict(outer=outer,prefix_attempts=prefix_attempts,composed_source=source_sha())),phase='context.profile.accepted',work=dict(outer=outer))
                    c=cc.detach();certificate=cert;value=after;committed=True;previous_change=oldvalue-value;value,g,features=cache.gradient(c);break
                if committed:break
        finally:
            if not committed:net.load_state_dict(old)
        events.append(dict(outer=outer,accepted=committed,after=value,trials=trials,alpha=alpha))
        if not committed:status='LINESEARCH_INCOMPLETE';break
        s=[p.detach()-old[name] for name,p in net.named_parameters()];y=[a-b for a,b in zip(g,oldg)];ss=sum(float(v.square().sum()) for v in s);yy=sum(float(v.square().sum()) for v in y);sy=sum(float(a.mul(b).sum()) for a,b in zip(s,y));alpha=max(1e-6,min(100.,ss/sy if len(events)%2 else sy/yy)) if sy>1e-12*math.sqrt(ss*yy) and ss>0 and yy>0 else spec.step
    diag=G.local_projected_diagnostic(net,g,spec,rawscale);qualified=certificate.get('status')=='HEAD_ADEQUATE' and diag['raw_risk_scaled_descent']<=1e-4;status='COMPOSED_MINIMUM_DIAGNOSTICS_QUALIFIED' if qualified else status
    saved=copy.deepcopy(state0);saved.update(spec=asdict(spec),weights=C.detached(net.state_dict()),cN=c.detach());saved['provenance'].update(composed_context_native_source_sha=source_sha(),prefix_spec=asdict(prefix_spec),prefix_native_attempts=prefix_attempts,aggregate_native_attempt_cap=spec.native_steps,cold_original_seed405=True,old_predictor_initialization=False)
    return dict(state=saved,model=G.ContextNative(saved),report=dict(mode=mode,teacher_bundle_identity=state0['provenance']['teacher_bundle_identity'],prefix=dict(spec=asdict(prefix_spec),distillation_steps_returned=len(prefix['report']['distill']),native_attempts=prefix_attempts,original_source='UNCHANGED_CONTEXT_PRODUCER'),native=dict(initial=initial,final=value,certificate=certificate,local_diagnostic=diag,status=status,events=events,original_G_last_change_extra_condition_met=bool(previous_change is not None and previous_change<=1e-4*rawscale and qualified)),optimizer=dict(source_sha=source_sha(),secant='heuristic_inexact_profile_NOT_exact_Hessian',native_attempts=prefix_attempts+len(events),native_attempt_cap=spec.native_steps,maximum_native_trials=spec.native_steps*spec.backtracks,metadata_unconstrained_trust='positive_infinity'),scientific_status='BOTH_ACTIVE_UNPROVEN'))
