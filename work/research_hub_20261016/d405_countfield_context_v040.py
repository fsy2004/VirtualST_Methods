"""Distinct F64 contextual native learner; teacher privileged ONLY in fitting.

Pure import; frozen ORIGINAL14/full2314 adapter is lazy and explicit. Composite
marginal KL is not joint KL and its delta is not the countfield delta.
"""
from dataclasses import dataclass,asdict,replace
import copy,hashlib,json,math
from pathlib import Path
import torch
from torch import nn
from work.research_hub_20261016.d406_fit_control_v041 import controlled_fit
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate


# Authoritative COUNT owns all teacher/data/spec identities and immutable bundles.
fingerprint=C.fingerprint
digest=C.digest
producer_sha=C.producer_sha
teacher_relevant_spec=C.teacher_relevant_spec
fitting_identity=C.fitting_identity

def prepare_teacher_bundle(fields,panel,*,spec=C.CountFieldSpec(states=8),control=None):
    return C.prepare_teacher_bundle(fields,panel,spec=spec,control=control)

def validate_bundle(bundle,fields,panel,spec):
    return C.validate_teacher_bundle(bundle,fields,panel,spec)


@dataclass(frozen=True)
class ContextSpec:
    width:int=64
    heads:int=4
    query_chunk:int=64
    key_chunk:int=128
    distill_steps:int=8
    native_steps:int=8
    backtracks:int=10
    step:float=.02
    parameter_bound:float=8.
    native_upper:float=10000.
    native_ridge:float=.01
    native_qp_steps:int=256
    gene_block:int=64
    trust_delta:float=.05
    seed:int=405
    def validate(self):
        for k in ('width','heads','query_chunk','key_chunk','distill_steps','native_steps','backtracks','native_qp_steps','gene_block'):
            if type(getattr(self,k))is not int or not 1<=getattr(self,k)<=10000:raise ValueError('finite budget '+k)
        if self.width%self.heads:raise ValueError('attention width/heads')
        for k in ('step','parameter_bound','native_upper','native_ridge'):
            if not math.isfinite(getattr(self,k)) or getattr(self,k)<=0:raise ValueError('positive '+k)
        if self.trust_delta<0 or math.isnan(self.trust_delta):raise ValueError('trust delta')


class ContextBlock(nn.Module):
    def __init__(self,w,heads):
        super().__init__();self.heads=heads
        self.qkv=nn.Linear(w,3*w);self.attn_out=nn.Linear(w,w)
        self.relative=nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,heads))
        self.message=nn.Sequential(nn.Linear(2*w+10,w),nn.GELU(),nn.Linear(w,w))
        self.merge=nn.Linear(2*w,w);self.norm1=nn.LayerNorm(w);self.norm2=nn.LayerNorm(w)
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
    def forward(self,h,pos,trees,types,spec,control=None):
        n,w=h.shape;d=w//self.heads;q,k,v=self.qkv(h).chunk(3,-1)
        q,k,v=[x.reshape(n,self.heads,d) for x in (q,k,v)];out=[]
        for begin in range(0,n,spec.query_chunk):
            C._check(control,'context.attention.query.before')
            end=min(n,begin+spec.query_chunk);maximum=h.new_full((end-begin,self.heads),-float('inf'))
            denominator=torch.zeros_like(maximum);numerator=h.new_zeros(end-begin,self.heads,d)
            for j in range(0,n,spec.key_chunk):
                C._check(control,'context.attention.key.before')
                stop=min(n,j+spec.key_chunk);delta=pos[begin:end,None]-pos[None,j:stop]
                score=torch.einsum('ihd,jhd->ihj',q[begin:end],k[j:stop])/math.sqrt(d)+self.relative(delta).permute(0,2,1)
                m=torch.maximum(maximum,score.max(-1).values);scale=(maximum-m).exp();e=(score-m[...,None]).exp()
                numerator=numerator*scale[...,None]+torch.einsum('ihj,jhd->ihd',e,v[j:stop]);denominator=denominator*scale+e.sum(-1);maximum=m
                C._check(control,"context.attention.key.after")
            out.append((numerator/denominator[...,None]).reshape(end-begin,w))
            C._check(control,'context.attention.query.after')
        messages=h.new_zeros(n,w);degree=h.new_zeros(n,1)
        for r,edges in enumerate(trees):
            C._check(control,'context.message.tree.before')
            if not edges:continue
            ij=torch.tensor(edges,dtype=torch.long);i=torch.cat((ij[:,0],ij[:,1]));j=torch.cat((ij[:,1],ij[:,0]))
            x=torch.cat((h[i],h[j],pos[i]-pos[j],types[r].expand(len(i),-1)),1)
            messages=messages.index_add(0,i,self.message(x));degree=degree.index_add(0,i,torch.ones(len(i),1,dtype=h.dtype))
            C._check(control,"context.message.tree.after")
        mixed=self.norm1(h+self.merge(torch.cat((self.attn_out(torch.cat(out)),messages/degree.clamp_min(1)),1)))
        return self.norm2(mixed+self.ff(mixed))


class ContextNet(nn.Module):
    def __init__(self,D,K,R,spec):
        super().__init__();self.spec=spec;w=spec.width;self.K=K
        self.input=nn.Linear(D,w);self.types=nn.Parameter(torch.empty(R,8))
        self.blocks=nn.ModuleList([ContextBlock(w,spec.heads) for _ in range(2)])
        self.f=nn.Linear(w,K);self.conditional=nn.Linear(w+8,K);self.tree=nn.Linear(w,R)
        self.pair=nn.Sequential(nn.Linear(2*w+10,w),nn.GELU(),nn.Linear(w,K*K))
        nn.init.normal_(self.types,0,.02);self.double()
    def forward(self,h,trees,native_only=False,control=None):
        C._check(control,"context.network.before")
        pos=h.positions-h.positions.mean(0);scale=pos.square().sum(1).mean().sqrt().clamp_min(1e-8);pos=pos/scale
        x=torch.nn.functional.gelu(self.input(h.x))
        for block in self.blocks:x=C._checked(control,"context.block",block,x,pos,trees,self.types,self.spec,control=control)
        f=self.f(x).softmax(1)
        C._check(control,"context.network.after")
        if native_only:return f
        conditional=torch.stack([self.conditional(torch.cat((x,t.expand(len(x),-1)),1)).softmax(1) for t in self.types])
        pairs=[]
        for r,edges in enumerate(trees):
            if not edges:pairs.append(x.new_empty(0,self.K,self.K));continue
            ij=torch.tensor(edges,dtype=torch.long);i,j=ij[:,0],ij[:,1];e=self.types[r].expand(len(i),-1)
            forward=self.pair(torch.cat((x[i],x[j],pos[i]-pos[j],e),1)).reshape(-1,self.K,self.K)
            reverse=self.pair(torch.cat((x[j],x[i],pos[j]-pos[i],e),1)).reshape(-1,self.K,self.K).transpose(1,2)
            pairs.append(((forward+reverse)/2).reshape(-1,self.K*self.K).softmax(1).reshape(-1,self.K,self.K))
        return dict(node=f,conditional_nodes=conditional,pairs=pairs,tree=self.tree(x.mean(0)).softmax(0))
    @torch.no_grad()
    def project(self):
        for p in self.parameters():p.clamp_(-self.spec.parameter_bound,self.spec.parameter_bound)


def composite_kl(net,fields,trees,targets,support,control=None):
    channels={k:fields[0].h.x.new_zeros(()) for k in ('node','conditional_node','pair','tree')}
    def kl(p,q):return torch.special.xlogy(p,p).sum()-torch.special.xlogy(p,q.clamp_min(1e-300)).sum()
    for field,t,label,a in zip(fields,trees,targets,support):
        out=C._checked(control,"context.composite.field",net,field.h,t,control=control);n=len(field.h.ids)
        channels['node']=channels['node']+a*kl(label['node'],out['node'])  # native f MUST receive teacher information
        channels['tree']=channels['tree']+a*n*kl(label['tree'],out['tree'])
        for r,edges in enumerate(t):
            channels['conditional_node']=channels['conditional_node']+a*label['tree'][r]*kl(label['conditional_nodes'][r],out['conditional_nodes'][r])
            if edges:channels['pair']=channels['pair']+a*label['tree'][r]*n/len(edges)*kl(label['pairs'][r],out['pairs'][r])
    C._check(control,"context.composite.after")
    return sum(channels.values()),channels


def native_objective(net,c,fields,trees,weights,spec,control=None):
    value=c.new_zeros(())
    for field,t in zip(fields,trees):
        f=C._checked(control,"context.native.field",net,field.h,t,native_only=True,control=control)
        for b in range(0,c.shape[1],spec.gene_block):
            C._check(control,"context.native.gene.before")
            end=b+spec.gene_block;m=field.mask[:,b:end]
            value=value+weights[field.source]*(f@c[:,b:end]-torch.where(m,field.y[:,b:end],0.))[m].square().sum()
            C._check(control,'context.native.gene.after')
    return value+spec.native_ridge/c.shape[1]*c.square().sum()


@controlled_fit
@torch.no_grad()
def refit_native(net,fields,trees,weights,spec,warm=None,control=None):
    if control is not None:
        if spec.native_qp_steps>4096:raise ValueError('controlled head declared cap4096')
        from work.research_hub_20261016.d406_adaptive_native_head_v041 import refit_native_head
        features=[C._checked(control,'context.head.field',net,f.h,t,native_only=True,control=control) for f,t in zip(fields,trees)]
        coefficients,summary=refit_native_head(features,[f.y for f in fields],[f.mask for f in fields],
            [f.source for f in fields],weights,ridge=spec.native_ridge,upper=spec.native_upper,
            gene_block=spec.gene_block,warm=warm,max_sweeps=4096,control=control)
        summary.update(backend='adaptive_native_head_v041',guarded_excess=summary['guarded_excess_upper_bound'],
            normalized_sum=summary['aggregate_normalized'],worst_output=summary['maximum_output_normalized'],
            effective_ridge=summary['effective_penalty'])
        return coefficients,summary
    K=net.K;G=fields[0].y.shape[1];lam=spec.native_ridge/G
    features=[C._checked(control,"context.head.field",net,f.h,t,native_only=True,control=control) for f,t in zip(fields,trees)]
    coefficients=torch.zeros(K,G,dtype=torch.float64) if warm is None else warm.clone();reports=[]
    raw_scale=C.native_raw_risk_scale(fields,weights,control) if control is not None else None
    sweep_counts=[];worst=[]
    if control is not None and spec.native_qp_steps>4096:raise ValueError('controlled head declared cap4096')
    for begin in range(0,G,spec.gene_block):
        C._check(control,'context.head.gene.before')
        end=min(G,begin+spec.gene_block);B=end-begin;H=lam*torch.eye(K,dtype=torch.float64).repeat(B,1,1)
        rhs=torch.zeros(B,K,dtype=torch.float64);constant=torch.zeros(B,dtype=torch.float64);observed=torch.zeros(B,dtype=torch.long)
        for field,f in zip(fields,features):
            mask=field.mask[:,begin:end];y=torch.where(mask,field.y[:,begin:end],0.);w=mask.double()*weights[field.source]
            H+=torch.einsum('ng,ni,nj->gij',w,f,f);rhs+=torch.einsum('ng,ni->gi',w*y,f);constant+=(w*y.square()).sum(0);observed+=mask.sum(0)
        if bool((observed==0).any()):raise ValueError('unsupported native gene')
        def quad(a):return torch.einsum('gi,gij,gj->g',a,H,a)-2*(rhs*a).sum(1)+constant
        a=coefficients[:,begin:end].T.clone();initial=quad(a)
        exact=torch.linalg.solve(H,rhs[:,:,None]).squeeze(-1);take=(exact>=0).all(1)&(exact<=spec.native_upper).all(1)&(quad(exact)<=initial)
        a=torch.where(take[:,None],exact,a);alpha=1/(2*torch.linalg.eigvalsh(H)[:,-1])
        cap=4096 if control is not None else spec.native_qp_steps
        for sweep in range(cap):
            C._check(control,'context.head.sweep.before')
            gradient=2*(torch.einsum('gij,gj->gi',H,a)-rhs);proposal=(a-alpha[:,None]*gradient).clamp(0,spec.native_upper)
            a=torch.where((quad(proposal)<=quad(a))[:,None],proposal,a)
            C._check(control,'context.head.sweep.after')
            if control is not None and ((sweep+1)%min(spec.native_qp_steps,256)==0 or sweep+1==cap):
                probe=quadratic_box_certificate(a,H,rhs,constant,0.,spec.native_upper,reference_amplitude=1.,observed_entries=observed,ridge_lower_bound=torch.full((B,),lam,dtype=torch.float64))['summary']
                if float(probe['normalized_sum'])<=1e-4 and float(probe['maximum_output_normalized'])<=1e-3 and float(probe['numerator_sum'])<=1e-3*raw_scale*B/G:break
        sweep_counts.append(sweep+1)
        cert=quadratic_box_certificate(a,H,rhs,constant,0.,spec.native_upper,reference_amplitude=1.,observed_entries=observed,ridge_lower_bound=torch.full((B,),lam,dtype=torch.float64))
        if control is not None:
            ratio=cert['guarded_excess_upper_bound']/cert['reference_energy'].clamp_min(torch.finfo(torch.float64).tiny)
            worst.append(dict(gene_index=begin+int(ratio.argmax()),ratio=float(ratio.max())))
        C._check(control,'context.head.gene.after')
        reports.append({k:float(v) if isinstance(v,torch.Tensor) else v for k,v in cert['summary'].items()});coefficients[:,begin:end]=a.T
    gap=sum(r['numerator_sum'] for r in reports);energy=sum(r['reference_energy_sum'] for r in reports)
    report=dict(outputs=G,guarded_excess=gap,reference_energy=energy,normalized_sum=gap/energy if energy else 0.,worst_output=max(r['maximum_output_normalized'] for r in reports),effective_ridge=lam)
    if control is not None:
        okay=report['normalized_sum']<=1e-4 and report['worst_output']<=1e-3 and gap<=1e-3*raw_scale
        report.update(raw_risk_scale=raw_scale,worst_blocks=worst,sweeps=sweep_counts,declared_sweep_cap=4096,status='HEAD_ADEQUATE' if okay else 'HEAD_INCOMPLETE')
        if not okay:control.stop('HEAD_INCOMPLETE','context.head',report)
    return coefficients,report


@controlled_fit
def fit_core(fields,panel,*,teacher_spec=C.CountFieldSpec(states=8),spec=ContextSpec(),mode='anchored',bundle=None,control=None):
    if control is not None:return _fit_core_controlled(fields,panel,teacher_spec,spec,mode,bundle,control)
    fields=tuple(fields);spec.validate();teacher_spec.validate();identity=fitting_identity(fields,panel,teacher_spec)
    if spec.native_upper!=teacher_spec.native_upper or spec.native_ridge!=teacher_spec.native_ridge:
        raise ValueError('candidate/generic native cap and lambda/G must match explicitly')
    if mode not in ('clean','warm_only','unconstrained','anchored'):raise ValueError('explicit context mode')
    if mode=='clean' and bundle is not None:raise ValueError('clean route forbids teacher bundle ancestry')
    prepared=False
    if mode!='clean':
        if bundle is None:bundle=prepare_teacher_bundle(fields,panel,spec=teacher_spec);prepared=True
        bundle=validate_bundle(bundle,fields,panel,teacher_spec)
    support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,teacher_spec) for f in fields]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed);net=ContextNet(fields[0].h.x.shape[1],teacher_spec.states,len(teacher_spec.metrics),spec)
    net.project()
    initial_identity=digest(net.state_dict());distill=[]
    if bundle is not None:
        for step in range(spec.distill_steps):
            old=copy.deepcopy(net.state_dict());value,parts=composite_kl(net,fields,trees,bundle['qY'],support)
            gradients=torch.autograd.grad(value,tuple(net.parameters()),allow_unused=True);trials=[];accepted=False
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('distillation gradient')
            for trial in range(spec.backtracks):
                with torch.no_grad():
                    for p,x,g in zip(net.parameters(),old.values(),gradients):p.copy_(x if g is None else x-spec.step*2**(-trial)*g)
                    net.project();after,_=composite_kl(net,fields,trees,bundle['qY'],support)
                accepted=bool(torch.isfinite(after)) and float(after)<=float(value)
                trials.append(dict(accepted=accepted,after=float(after)))
                if accepted:break
            if not accepted:net.load_state_dict(old)
            distill.append(dict(before=float(value),accepted=accepted,trials=trials,channels={k:float(v) for k,v in parts.items()},
                gradient_norm=sum(float(g.square().sum()) for g in gradients if g is not None)**.5,
                parameter_delta_L2=sum(float((v-old[k]).square().sum()) for k,v in net.state_dict().items())**.5))
    baseline=float(composite_kl(net,fields,trees,bundle['pT0'],support)[0]) if bundle else 0.
    delta=spec.trust_delta if mode=='anchored' else float('inf')
    c,certificate=refit_native(net,fields,trees,weights,spec);refits=1;value=float(native_objective(net,c,fields,trees,weights,spec));initial=value;events=[]
    for outer in range(spec.native_steps):
        old=copy.deepcopy(net.state_dict());loss=native_objective(net,c.detach(),fields,trees,weights,spec)
        gradients=torch.autograd.grad(loss,tuple(net.parameters()),allow_unused=True)
        if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('native contextual gradient')
        trials=[];accepted=False
        for trial in range(spec.backtracks):
            with torch.no_grad():
                for p,x,g in zip(net.parameters(),old.values(),gradients):p.copy_(x if g is None else x-spec.step*2**(-trial)*g)
                net.project();trust=float(composite_kl(net,fields,trees,bundle['pT0'],support)[0]) if bundle else 0.
            if trust<=baseline+delta+1e-12:
                proposed,cert=refit_native(net,fields,trees,weights,spec,warm=c)
                refits+=1
                after=float(native_objective(net,proposed,fields,trees,weights,spec));accepted=math.isfinite(after) and after<=value
            else:after=value;accepted=False
            trials.append(dict(accepted=accepted,objective=after,composite_H_prior_KL=trust))
            if accepted:c=proposed;certificate=cert;value=after;break
        if not accepted:net.load_state_dict(old)
        events.append(dict(outer=outer,accepted=accepted,after=value,trials=trials,
            gradient_norm=sum(float(g.square().sum()) for g in gradients if g is not None)**.5,
            parameter_delta_L2=sum(float((v-old[k]).square().sum()) for k,v in net.state_dict().items())**.5))
        if not accepted:break
    state=dict(schema='d405.context.native.v040',panel=tuple(panel),D=fields[0].h.x.shape[1],teacher_spec=asdict(teacher_spec),spec=asdict(spec),weights=C.detached(net.state_dict()),cN=c.detach(),adapter=None,
        provenance=dict(mode=mode,initial_clean_identity=initial_identity,teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,query='TWO full-field attention/typed-message blocks; no teacher inference',teacher_cost_charged=bool(bundle)))
    final_gradient=torch.autograd.grad(native_objective(net,c.detach(),fields,trees,weights,spec),tuple(net.parameters()),allow_unused=True)
    return dict(state=state,model=ContextNative(state),report=dict(mode=mode,distill=distill,native=dict(initial=initial,final=value,events=events,certificate=certificate,head_refits=refits,
        final_partial_gradient_norm=sum(float(g.square().sum()) for g in final_gradient if g is not None)**.5,gradient_scope='fixed-current-head partial gradient, not convergence proof'),
        trust=dict(kind='marginal COMPOSITE KL, NOT full joint',baseline=baseline,delta=delta),parameters=sum(p.numel() for p in net.parameters())+c.numel(),network_parameters={name:p.numel() for name,p in net.named_parameters()},
        teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,teacher_prepared_here=prepared,teacher_cost_charged=bool(bundle),
        native_active_parameters=sum(p.numel() for name,p in net.named_parameters() if not name.startswith(('conditional.','pair.','tree.')))+c.numel(),
        normalization=dict(source_support_weights=support,source_entry_weights=weights,observed_entries=sum(int(f.mask.sum()) for f in fields),observed_zeros=sum(int((f.y[f.mask]==0).sum()) for f in fields)),
        candidate_shared_consumer='Count fit_core teacher_bundle interface available; actual shared identity must be proven in executed evidence',teacher_shared_cost=bundle['teacher_work'] if bundle else None,scientific_status='ACTIVE_UNPROVEN'))


class ContextNative:
    def __init__(self,state):
        keys={'schema','panel','D','teacher_spec','spec','weights','cN','adapter','provenance'}
        if set(state)!=keys or state['schema']!='d405.context.native.v040':raise ValueError('strict H-only context state; private fields forbidden')
        if not state['panel'] or len(set(state['panel']))!=len(state['panel']) or type(state['D'])is not int or state['D']<1:raise ValueError('panel/input dimension')
        self.state=copy.deepcopy(state);self.spec=ContextSpec(**state['spec']);self.spec.validate();self.teacher_spec=C.CountFieldSpec(**state['teacher_spec']);self.teacher_spec.validate()
        with torch.random.fork_rng(devices=[]):self.net=ContextNet(state['D'],self.teacher_spec.states,len(self.teacher_spec.metrics),self.spec)
        for k,v in state['weights'].items():
            C.finite64(k,v)
            if bool((v.abs()>self.spec.parameter_bound).any()):raise ValueError('network box')
        self.net.load_state_dict(state['weights'],strict=True);C.finite64('cN',state['cN'])
        if state['cN'].shape!=(self.teacher_spec.states,len(state['panel'])) or bool((state['cN']<0).any()|(state['cN']>self.spec.native_upper).any()):raise ValueError('native head')
        self.front=None
    @torch.no_grad()
    def predict(self,h,target_ids=None):
        if self.state['adapter'] is not None:
            from work.research_hub_20261016.d405_full_h_v039 import FullHField
            from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features
            if type(h)is not FullHField:raise ValueError('actual FullHField adapter query')
            if self.front is None:self.front=C._restore_adapter(self.state['adapter'])
            h=C.CoreH(h.support_ids,h.positions,_features(self.front,h,'whole_field_relative_xy'))
        if type(h)is not C.CoreH:raise ValueError('H-only CoreH; no teacher/count query input')
        h.validate()
        if h.x.shape[1]!=self.state['D']:raise ValueError('saved descriptor dimension')
        f=self.net(h,C.geometry_trees(h,self.teacher_spec),native_only=True);prediction=f@self.state['cN'];C.finite64('prediction',prediction)
        ids=h.ids if target_ids is None else tuple(target_ids);lookup={s:i for i,s in enumerate(h.ids)}
        if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(lookup):raise ValueError('full-context ID subset')
        return prediction[[lookup[s] for s in ids]]


@controlled_fit
def fit_full_context(fields,contract,original_shared_front,*,teacher_spec=C.CountFieldSpec(states=8),spec=ContextSpec(),mode='anchored',bundle=None,control=None):
    """Explicit frozen ORIGINAL14 -> qualified original2314 adapter; not auto-run."""
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features,_check_original
    fields=tuple(fields);contract.validate(fields);front=copy.deepcopy(original_shared_front)
    front.full_config=replace(front.full_config,tail_trainable=False,checkpoint_tail=False);front.tail.requires_grad_(False);_check_original(front)
    if front.scaler_fitting_fields!=tuple(f.h.field_id for f in fields) or front.scaler_fitting_raw_signatures!=tuple(f.h.signature() for f in fields):raise ValueError('frozen adapter fitting identity')
    converted=[]
    with torch.no_grad():
        for f in fields:
            C._check(control,'context.adapter.field.before')
            converted.append(C.CoreCounts(C.CoreH(f.h.support_ids,f.h.positions,_features(front,f.h,'whole_field_relative_xy')),f.source_id,f.counts,f.observed,assay_id=f.h.field_id))
            C._check(control,'context.adapter.field.after')
    out=fit_core(converted,contract.panel,teacher_spec=teacher_spec,spec=spec,mode=mode,bundle=bundle,control=control)
    out['state']['adapter']=C._adapter_state(front);out['model']=ContextNative(out['state']);out['report']['actual_adapter_executed']=True
    return out


@torch.no_grad()
def local_projected_diagnostic(net,gradients,spec,raw_risk_scale,*,objective_units="raw_count_MSE"):
    """Feasible local descent at ONE declared step; no global neural certificate."""
    linear=0.;norm=0.;maximum=0.;native_f=0.;aux=0.
    for (name,p),g in zip(net.named_parameters(),gradients):
        if g is None:continue
        d=(p-spec.step*g).clamp(-spec.parameter_bound,spec.parameter_bound)-p
        linear-=float((g*d).sum());norm+=float(d.square().sum())
        maximum=max(maximum,float(d.abs().max())/(2*spec.parameter_bound))
        if name.startswith('f.'):native_f+=float(g.square().sum())
        if name.startswith(('conditional.','pair.','tree.')):aux+=float(g.square().sum())
    result=dict(scope='local_projected_fixed_head_NO_global_neural_convergence',step=spec.step,
        objective_units=objective_units,objective_scale=raw_risk_scale,feasible_linear_descent=max(0.,linear),
        projected_delta_L2=math.sqrt(norm),maximum_relative_box_step=maximum,
        native_f_gradient_norm=math.sqrt(native_f),auxiliary_gradient_norm=math.sqrt(aux))
    if objective_units=='raw_count_MSE':result['raw_risk_scaled_descent']=max(0.,linear)/raw_risk_scale
    elif objective_units=='composite_KL':result['objective_scaled_descent']=max(0.,linear)/raw_risk_scale
    else:raise ValueError('explicit local objective units')
    return result


def _restore_accepted(net,control,old):
    saved=control.accepted_state
    weights=saved.get('weights') if isinstance(saved,dict) and saved.get('kind') in ('context_distill','context_native') else None
    net.load_state_dict(weights if weights is not None else old)


def _fit_core_controlled(fields,panel,teacher_spec,spec,mode,bundle,control):
    fields=C._validate_fitting_fields(fields,panel,teacher_spec);spec.validate();teacher_spec.validate()
    if spec.native_upper!=teacher_spec.native_upper or spec.native_ridge!=teacher_spec.native_ridge:raise ValueError('candidate/generic native cap and lambda/G must match explicitly')
    if mode not in ('clean','warm_only','unconstrained','anchored'):raise ValueError('explicit context mode')
    if mode=='clean' and bundle is not None:raise ValueError('clean route forbids teacher bundle ancestry')
    prepared=False
    if mode!='clean':
        if bundle is None:bundle=prepare_teacher_bundle(fields,panel,spec=teacher_spec,control=control);prepared=True
        bundle=validate_bundle(bundle,fields,panel,teacher_spec)
    support,weights=C.source_weights(fields)
    trees=[C._checked(control,'context.geometry.field',C.geometry_trees,f.h,teacher_spec) for f in fields]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed);net=ContextNet(fields[0].h.x.shape[1],teacher_spec.states,len(teacher_spec.metrics),spec)
    net.project();initial_identity=digest(net.state_dict());distill=[]
    control.identity.update(context_source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        count_source_sha=producer_sha(),fitting_identity=fitting_identity(fields,panel,teacher_spec),spec_identity=digest(asdict(spec)),teacher_bundle_identity=bundle['bundle_identity'] if bundle else None)
    raw_scale=C.native_raw_risk_scale(fields,weights,control)
    def state(kind,c=None,objective=None,certificate=None,work=None):
        return dict(kind=kind,weights=net.state_dict(),cN=c,objective=objective,certificate=certificate,
            panel=tuple(panel),D=fields[0].h.x.shape[1],spec=asdict(spec),teacher_spec=asdict(teacher_spec),
            teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,work=work)
    first,firstparts=composite_kl(net,fields,trees,bundle['qY'],support,control=control) if bundle else (None,{})
    if first is not None and not math.isfinite(float(first)):raise FloatingPointError('initial distillation')
    control.accept(state('context_distill',objective=float(first) if first is not None else None,work=dict(step=-1,clean=not bool(bundle))),phase='context.distill.accepted')
    if bundle is not None:
        for step in range(spec.distill_steps):
            old=copy.deepcopy(net.state_dict());committed=False
            try:
                value,parts=composite_kl(net,fields,trees,bundle['qY'],support,control=control)
                C._check(control,'context.distill.gradient.before')
                gradients=torch.autograd.grad(value,tuple(net.parameters()),allow_unused=True)
                C._check(control,'context.distill.gradient.after')
                if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('distillation gradient')
                diagnostic=local_projected_diagnostic(net,gradients,spec,max(1.,abs(float(value))),objective_units='composite_KL');trials=[];accepted=False;afterparts=parts
                for trial in range(spec.backtracks):
                    C._check(control,'context.distill.trial.before')
                    with torch.no_grad():
                        for p,x,g in zip(net.parameters(),old.values(),gradients):p.copy_(x if g is None else x-spec.step*2**(-trial)*g)
                        net.project();after,afterparts=composite_kl(net,fields,trees,bundle['qY'],support,control=control)
                    C._check(control,'context.distill.trial.before_accept')
                    accepted=bool(torch.isfinite(after)) and float(after)<=float(value)
                    trials.append(dict(accepted=accepted,after=float(after) if math.isfinite(float(after)) else None,reason=None if math.isfinite(float(after)) else 'NONFINITE'))
                    control.emit(dict(phase='context.distill.trial',trial=trial,accepted=accepted))
                    if accepted:
                        control.accept(state('context_distill',objective=float(after),work=dict(step=step)),phase='context.distill.accepted');committed=True;break
                if not accepted:net.load_state_dict(old);afterparts=parts
                distill.append(dict(before=float(value),accepted=accepted,trials=trials,channels={k:float(v) for k,v in parts.items()},
                    channels_after={k:float(v) for k,v in afterparts.items()},native_f_channel_improvement=float(parts['node']-afterparts['node']),
                    diagnostic=diagnostic,parameter_delta_L2=sum(float((v-old[k]).square().sum()) for k,v in net.state_dict().items())**.5,
                    status='ACCEPTED_LOCAL_STEP' if accepted else 'LINESEARCH_STALLED'))
            finally:
                if not committed:_restore_accepted(net,control,old)
            if not accepted:break
    baseline=float(composite_kl(net,fields,trees,bundle['pT0'],support,control=control)[0]) if bundle else 0.
    delta=spec.trust_delta if mode=='anchored' else float('inf')
    c,certificate=refit_native(net,fields,trees,weights,spec,control=control);refits=1
    value=float(native_objective(net,c,fields,trees,weights,spec,control=control));initial=value;events=[]
    if not math.isfinite(value):raise FloatingPointError('initial native objective')
    control.accept(state('context_native',c,value,certificate,dict(outer=-1)),phase='context.native.accepted')
    previous_change=None;terminal='OPTIMIZATION_INCOMPLETE'
    for outer in range(spec.native_steps):
        old=copy.deepcopy(net.state_dict());committed=False
        try:
            loss=native_objective(net,c.detach(),fields,trees,weights,spec,control=control)
            C._check(control,'context.native.gradient.before')
            gradients=torch.autograd.grad(loss,tuple(net.parameters()),allow_unused=True)
            C._check(control,'context.native.gradient.after')
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('native contextual gradient')
            diagnostic=local_projected_diagnostic(net,gradients,spec,raw_scale)
            trials=[];accepted=False;oldvalue=value;trust_rejects=0
            for trial in range(spec.backtracks):
                C._check(control,'context.native.trial.before')
                with torch.no_grad():
                    for p,x,g in zip(net.parameters(),old.values(),gradients):p.copy_(x if g is None else x-spec.step*2**(-trial)*g)
                    net.project();trust=float(composite_kl(net,fields,trees,bundle['pT0'],support,control=control)[0]) if bundle else 0.
                C._check(control,'context.native.trial.after_trust')
                trust_ok=math.isfinite(trust) and trust<=baseline+delta+1e-12
                if trust_ok:
                    proposed,cert=refit_native(net,fields,trees,weights,spec,warm=c,control=control);refits+=1
                    after=float(native_objective(net,proposed,fields,trees,weights,spec,control=control));accepted=math.isfinite(after) and after<=value
                else:after=value;accepted=False;trust_rejects+=1
                C._check(control,'context.native.trial.before_accept')
                trials.append(dict(accepted=accepted,objective=after if math.isfinite(after) else None,composite_H_prior_KL=trust if math.isfinite(trust) else None,trust_feasible=trust_ok))
                control.emit(dict(phase='context.native.trial',trial=trial,accepted=accepted,trust_feasible=trust_ok))
                if accepted:
                    control.accept(state('context_native',proposed,after,cert,dict(outer=outer)),phase='context.native.accepted')
                    c=proposed;certificate=cert;value=after;committed=True;break
            if not accepted:net.load_state_dict(old)
            previous_change=oldvalue-value
            terminal='TRUST_LIMITED' if not accepted and trust_rejects==len(trials) else 'LINESEARCH_STALLED' if not accepted else 'OPTIMIZATION_INCOMPLETE'
            events.append(dict(outer=outer,accepted=accepted,after=value,trials=trials,diagnostic=diagnostic,
                objective_change=previous_change,raw_risk_scaled_change=previous_change/raw_scale,trust_rejections=trust_rejects,
                parameter_delta_L2=sum(float((v-old[k]).square().sum()) for k,v in net.state_dict().items())**.5,status=terminal))
        finally:
            if not committed:_restore_accepted(net,control,old)
        if not accepted:break
    final_loss=native_objective(net,c.detach(),fields,trees,weights,spec,control=control)
    final_gradient=torch.autograd.grad(final_loss,tuple(net.parameters()),allow_unused=True)
    C._check(control,'context.final_diagnostic.after')
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in final_gradient):raise FloatingPointError('final native gradient')
    diagnostic=local_projected_diagnostic(net,final_gradient,spec,raw_scale)
    diagnostic.update(raw_risk_scale=raw_scale,last_objective_change=previous_change,native_f_only_query=True,auxiliary_channels_are_not_native_convergence=True)
    if events and events[-1]['accepted'] and diagnostic['raw_risk_scaled_descent']<=1e-4 and previous_change is not None and previous_change<=1e-4*raw_scale:terminal='LOCAL_STATIONARY_DIAGNOSTICS'
    saved=dict(schema='d405.context.native.v040',panel=tuple(panel),D=fields[0].h.x.shape[1],teacher_spec=asdict(teacher_spec),spec=asdict(spec),weights=C.detached(net.state_dict()),cN=c.detach(),adapter=None,
        provenance=dict(mode=mode,initial_clean_identity=initial_identity,teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,query='TWO full-field attention/typed-message blocks; no teacher inference',teacher_cost_charged=bool(bundle)))
    return dict(state=saved,model=ContextNative(saved),report=dict(mode=mode,distill=distill,
        native=dict(initial=initial,final=value,events=events,certificate=certificate,head_refits=refits,status=terminal,local_diagnostic=diagnostic,
            final_partial_gradient_norm=sum(float(g.square().sum()) for g in final_gradient if g is not None)**.5,gradient_scope='fixed-current-head partial local gradient, NO global neural convergence'),
        trust=dict(kind='marginal COMPOSITE KL, NOT full joint',baseline=baseline,delta=delta,policy='bounded' if math.isfinite(delta) else 'unrestricted',unrestricted_counterpart_required=mode=='anchored'),
        parameters=sum(p.numel() for p in net.parameters())+c.numel(),network_parameters={name:p.numel() for name,p in net.named_parameters()},
        teacher_bundle_identity=bundle['bundle_identity'] if bundle else None,teacher_prepared_here=prepared,teacher_cost_charged=bool(bundle),
        native_active_parameters=sum(p.numel() for name,p in net.named_parameters() if not name.startswith(('conditional.','pair.','tree.')))+c.numel(),
        normalization=dict(source_support_weights=support,source_entry_weights=weights,observed_entries=sum(int(f.mask.sum()) for f in fields),observed_zeros=sum(int((f.y[f.mask]==0).sum()) for f in fields)),
        candidate_shared_consumer='canonical Count immutable teacher, same identity and native head tolerances',teacher_shared_cost=bundle['teacher_work'] if bundle else None,scientific_status='ACTIVE_UNPROVEN'))
