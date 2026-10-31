"""Distinct F64 contextual native learner; teacher privileged ONLY in fitting.

Pure import; frozen ORIGINAL14/full2314 adapter is lazy and explicit. Composite
marginal KL is not joint KL and its delta is not the countfield delta.
"""
from dataclasses import dataclass,asdict,replace
import copy,hashlib,json,math
from pathlib import Path
import torch
from torch import nn
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate


def fingerprint(x):
    if isinstance(x,torch.Tensor):
        x=x.detach().cpu().contiguous();return hashlib.sha256(repr((str(x.dtype),tuple(x.shape))).encode()+x.numpy().tobytes()).hexdigest()
    if isinstance(x,dict):return {str(k):fingerprint(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [fingerprint(v) for v in x]
    return x
def digest(x):return hashlib.sha256(json.dumps(fingerprint(x),sort_keys=True,allow_nan=False).encode()).hexdigest()
def producer_sha():return hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()
def teacher_relevant_spec(spec):return {k:v for k,v in asdict(spec).items() if not k.startswith('native_') and k!='gene_block'}
def fitting_identity(fields,panel,spec):
    if not fields:raise ValueError('fitting fields required')
    for f in fields:f.validate()
    if len({f.assay_id for f in fields})!=len(fields):raise ValueError('complete unique assay fields required')
    if not panel or len(set(panel))!=len(panel) or any(f.y.shape[1]!=len(panel) or f.h.x.shape[1]!=fields[0].h.x.shape[1] for f in fields):raise ValueError('ordered full panel/descriptor dimension')
    return digest(dict(panel=panel,teacher_spec=teacher_relevant_spec(spec),producer=producer_sha(),fields=[dict(
        H=f.h.x,positions=f.h.positions,ids=f.h.ids,source=f.source,assay=f.assay_id,mask=f.mask,
        observed_values=f.y[f.mask]) for f in fields]))
def _targets(prior=None,post=None):
    if post is None:
        mass=prior['alpha'];nodes=[p['nodes'] for p in prior['parts']];pairs=[p['edges'] for p in prior['parts']]
    else:
        mass=post['weights'].sum(1);nodes=[];pairs=[]
        for r,row in enumerate(post['components']):
            weights=post['weights'][r]/mass[r].clamp_min(1e-300)
            nodes.append(sum(a*p['nodes'] for a,p in zip(weights,row)))
            pairs.append(sum(a*p['edges'] for a,p in zip(weights,row)))
    return C.detached(dict(tree=mass,conditional_nodes=torch.stack(nodes),pairs=pairs,
        node=sum(a*n for a,n in zip(mass,nodes))))


def prepare_teacher_bundle(fields,panel,*,spec=C.CountFieldSpec(states=8)):
    fields=tuple(fields);spec.validate();identity=fitting_identity(fields,panel,spec)
    support,entry=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields]
    prior=C.prepare_gamma_prior(fields,support,spec);prior['panel']=tuple(panel)
    theta,c=C.initial_parameters(fields,spec,prior,support)
    theta,c,report=C.fit_teacher(fields,theta,c,spec,trees,support,prior)
    qY=[_targets(post=C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)]
    p0=[_targets(prior=C.prior_field(f.h,theta,spec,t)) for f,t in zip(fields,trees)]
    bundle=dict(schema='d405.context.teacher_bundle.v040',fitting_identity=identity,producer_sha=producer_sha(),
        teacher_spec=asdict(spec),theta=C.detached(theta),cT=c.detach().clone(),qY=qY,pT0=p0,trees=trees,
        teacher_report=report,teacher_cost_charged=True,prior=C.detached(prior))
    bundle['bundle_identity']=digest(bundle);return bundle
def validate_bundle(bundle,fields,panel,spec):
    if (bundle.get('schema')!='d405.context.teacher_bundle.v040' or bundle['producer_sha']!=producer_sha()
            or bundle['fitting_identity']!=fitting_identity(fields,panel,spec)
            or bundle['bundle_identity']!=digest({k:v for k,v in bundle.items() if k!='bundle_identity'})):
        raise ValueError('teacher bundle producer/data/panel/spec/state/targets identity mismatch')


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
    def forward(self,h,pos,trees,types,spec):
        n,w=h.shape;d=w//self.heads;q,k,v=self.qkv(h).chunk(3,-1)
        q,k,v=[x.reshape(n,self.heads,d) for x in (q,k,v)];out=[]
        for begin in range(0,n,spec.query_chunk):
            end=min(n,begin+spec.query_chunk);maximum=h.new_full((end-begin,self.heads),-float('inf'))
            denominator=torch.zeros_like(maximum);numerator=h.new_zeros(end-begin,self.heads,d)
            for j in range(0,n,spec.key_chunk):
                stop=min(n,j+spec.key_chunk);delta=pos[begin:end,None]-pos[None,j:stop]
                score=torch.einsum('ihd,jhd->ihj',q[begin:end],k[j:stop])/math.sqrt(d)+self.relative(delta).permute(0,2,1)
                m=torch.maximum(maximum,score.max(-1).values);scale=(maximum-m).exp();e=(score-m[...,None]).exp()
                numerator=numerator*scale[...,None]+torch.einsum('ihj,jhd->ihd',e,v[j:stop]);denominator=denominator*scale+e.sum(-1);maximum=m
            out.append((numerator/denominator[...,None]).reshape(end-begin,w))
        messages=h.new_zeros(n,w);degree=h.new_zeros(n,1)
        for r,edges in enumerate(trees):
            if not edges:continue
            ij=torch.tensor(edges,dtype=torch.long);i=torch.cat((ij[:,0],ij[:,1]));j=torch.cat((ij[:,1],ij[:,0]))
            x=torch.cat((h[i],h[j],pos[i]-pos[j],types[r].expand(len(i),-1)),1)
            messages=messages.index_add(0,i,self.message(x));degree=degree.index_add(0,i,torch.ones(len(i),1,dtype=h.dtype))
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
    def forward(self,h,trees,native_only=False):
        pos=h.positions-h.positions.mean(0);scale=pos.square().sum(1).mean().sqrt().clamp_min(1e-8);pos=pos/scale
        x=torch.nn.functional.gelu(self.input(h.x))
        for block in self.blocks:x=block(x,pos,trees,self.types,self.spec)
        f=self.f(x).softmax(1)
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


def composite_kl(net,fields,trees,targets,support):
    channels={k:fields[0].h.x.new_zeros(()) for k in ('node','conditional_node','pair','tree')}
    def kl(p,q):return torch.special.xlogy(p,p).sum()-torch.special.xlogy(p,q.clamp_min(1e-300)).sum()
    for field,t,label,a in zip(fields,trees,targets,support):
        out=net(field.h,t);n=len(field.h.ids)
        channels['node']=channels['node']+a*kl(label['node'],out['node'])  # native f MUST receive teacher information
        channels['tree']=channels['tree']+a*n*kl(label['tree'],out['tree'])
        for r,edges in enumerate(t):
            channels['conditional_node']=channels['conditional_node']+a*label['tree'][r]*kl(label['conditional_nodes'][r],out['conditional_nodes'][r])
            if edges:channels['pair']=channels['pair']+a*label['tree'][r]*n/len(edges)*kl(label['pairs'][r],out['pairs'][r])
    return sum(channels.values()),channels


def native_objective(net,c,fields,trees,weights,spec):
    value=c.new_zeros(())
    for field,t in zip(fields,trees):
        f=net(field.h,t,native_only=True)
        for b in range(0,c.shape[1],spec.gene_block):
            end=b+spec.gene_block;m=field.mask[:,b:end]
            value=value+weights[field.source]*(f@c[:,b:end]-torch.where(m,field.y[:,b:end],0.))[m].square().sum()
    return value+spec.native_ridge/c.shape[1]*c.square().sum()


@torch.no_grad()
def refit_native(net,fields,trees,weights,spec,warm=None):
    K=net.K;G=fields[0].y.shape[1];lam=spec.native_ridge/G
    features=[net(f.h,t,native_only=True) for f,t in zip(fields,trees)]
    coefficients=torch.zeros(K,G,dtype=torch.float64) if warm is None else warm.clone();reports=[]
    for begin in range(0,G,spec.gene_block):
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
        for _ in range(spec.native_qp_steps):
            gradient=2*(torch.einsum('gij,gj->gi',H,a)-rhs);proposal=(a-alpha[:,None]*gradient).clamp(0,spec.native_upper)
            a=torch.where((quad(proposal)<=quad(a))[:,None],proposal,a)
        cert=quadratic_box_certificate(a,H,rhs,constant,0.,spec.native_upper,reference_amplitude=1.,observed_entries=observed,ridge_lower_bound=torch.full((B,),lam,dtype=torch.float64))
        reports.append({k:float(v) if isinstance(v,torch.Tensor) else v for k,v in cert['summary'].items()});coefficients[:,begin:end]=a.T
    gap=sum(r['numerator_sum'] for r in reports);energy=sum(r['reference_energy_sum'] for r in reports)
    return coefficients,dict(outputs=G,guarded_excess=gap,reference_energy=energy,normalized_sum=gap/energy if energy else 0.,worst_output=max(r['maximum_output_normalized'] for r in reports),effective_ridge=lam)


def fit_core(fields,panel,*,teacher_spec=C.CountFieldSpec(states=8),spec=ContextSpec(),mode='anchored',bundle=None):
    fields=tuple(fields);spec.validate();teacher_spec.validate();identity=fitting_identity(fields,panel,teacher_spec)
    if spec.native_upper!=teacher_spec.native_upper or spec.native_ridge!=teacher_spec.native_ridge:
        raise ValueError('candidate/generic native cap and lambda/G must match explicitly')
    if mode not in ('clean','warm_only','unconstrained','anchored'):raise ValueError('explicit context mode')
    if mode=='clean' and bundle is not None:raise ValueError('clean route forbids teacher bundle ancestry')
    prepared=False
    if mode!='clean':
        if bundle is None:bundle=prepare_teacher_bundle(fields,panel,spec=teacher_spec);prepared=True
        validate_bundle(bundle,fields,panel,teacher_spec)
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
        candidate_reuse_blocker='Count fit_core currently lacks bundle input; no claim candidate actually consumed this SAME frozen bundle',scientific_status='ACTIVE_UNPROVEN'))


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


def fit_full_context(fields,contract,original_shared_front,*,teacher_spec=C.CountFieldSpec(states=8),spec=ContextSpec(),mode='anchored',bundle=None):
    """Explicit frozen ORIGINAL14 -> qualified original2314 adapter; not auto-run."""
    from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import _features,_check_original
    fields=tuple(fields);contract.validate(fields);front=copy.deepcopy(original_shared_front)
    front.full_config=replace(front.full_config,tail_trainable=False,checkpoint_tail=False);front.tail.requires_grad_(False);_check_original(front)
    if front.scaler_fitting_fields!=tuple(f.h.field_id for f in fields) or front.scaler_fitting_raw_signatures!=tuple(f.h.signature() for f in fields):raise ValueError('frozen adapter fitting identity')
    with torch.no_grad():converted=[C.CoreCounts(C.CoreH(f.h.support_ids,f.h.positions,_features(front,f.h,'whole_field_relative_xy')),f.source_id,f.counts,f.observed,assay_id=f.h.field_id) for f in fields]
    out=fit_core(converted,contract.panel,teacher_spec=teacher_spec,spec=spec,mode=mode,bundle=bundle)
    out['state']['adapter']=C._adapter_state(front);out['model']=ContextNative(out['state']);out['report']['actual_adapter_executed']=True
    return out
