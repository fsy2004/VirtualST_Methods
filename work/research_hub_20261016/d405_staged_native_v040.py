"""Finite staged conditional teacher + full-ridge native complement.

No import-time I/O. Native route is frozen clean full197 H, not learned reduced
rank; projection is coordinates, with an explicit directional ridge penalty.
"""
from dataclasses import dataclass, asdict
import copy
import math
import torch
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate


@dataclass(frozen=True)
class StagedSpec:
    teacher_steps: int = 2
    h_steps: int = 1
    backtracks: int = 8
    h_step: float = .05
    emission_eta: float = 1e-4
    start_perturbation: float = .7
    teacher_front_ridge: float = 0.
    projection_ridge: float = 1e-6
    lambda_teacher: float = .001
    lambda_residual: float = .01
    native_penalty_normalization: str = 'per_output'
    coefficient_bound: float = 1000.
    native_steps: int = 128
    native_gene_block: int = 64
    native_tolerance: float = 1e-8

    def validate(self):
        if self.native_penalty_normalization not in ('per_output','raw'):
            raise ValueError('explicit native penalty normalization')
        for name in ('teacher_steps','h_steps','backtracks','native_steps','native_gene_block'):
            if type(getattr(self,name)) is not int or not 1 <= getattr(self,name) <= 10000:
                raise ValueError('finite positive work budget '+name)
        for name in ('h_step','emission_eta','start_perturbation','projection_ridge',
                     'lambda_teacher','lambda_residual','coefficient_bound','native_tolerance'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError('positive finite '+name)
        if not math.isfinite(self.teacher_front_ridge) or self.teacher_front_ridge < 0:
            raise ValueError('nonnegative teacher front ridge')


def _front_state(front, ancestry):
    # Existing strict original14/provenance/tensor persistence validation.
    carrier=H.FullPGFPredictor(ModelConfig(K=front.full_config.representation),('__front_carrier__',),front)
    with torch.no_grad(): carrier.A.zero_()
    return H.prediction_state(carrier, ancestry)


def _restore_front(state):
    model=H.predictor_from_state(state)
    if model.panel != ('__front_carrier__',) or bool(model.A.any()):
        raise ValueError('strict zero-head full197 frontend carrier')
    return model.encoder


def _h_weights(fields):
    sources=sorted({t.source_id for t in fields})
    sizes={s:sum(len(t.h.support_ids) for t in fields if t.source_id==s) for s in sources}
    return [torch.full((len(t.h.support_ids),),1/(len(sources)*sizes[t.source_id]),dtype=torch.float64) for t in fields]


def _teacher_rows(fields, auxiliary):
    ix=[fields[0].panel.index(g) for g in auxiliary]
    sources=sorted({t.source_id for t in fields})
    masks=[t.observed[:,ix].all(1) for t in fields]
    sizes={s:sum(int(m.sum()) for t,m in zip(fields,masks) if t.source_id==s) for s in sources}
    if any(n == 0 for n in sizes.values()):
        raise ValueError('teacher requires complete-A support in every fitting source')
    return [(m,t.counts[m][:,ix],1/(len(sources)*sizes[t.source_id])) for t,m in zip(fields,masks)]


def _front_penalty(front,spec):
    if spec.teacher_front_ridge == 0:
        return front.derived_mean.new_zeros(())
    tail=adapter=front.derived_mean.new_zeros(());nt=na=0
    for name,p in front.named_parameters():
        if name.startswith('tail.'):
            tail=tail+(p.double()-front.original_state[name[5:]].double()).square().sum();nt+=p.numel()
        else:
            adapter=adapter+p.double().square().sum();na+=p.numel()
    return spec.teacher_front_ridge*(tail/max(nt,1)+adapter/max(na,1))


def fit_teacher_conditional(fields,contract,shared,auxiliary,*,spec=StagedSpec(),guard=lambda:None):
    """One fixed nonsymmetric start; exact E and pseudocount emission M.

    Allocation NLL omits parameter-independent multinomial coefficient. Complete
    A rows (including N0) have source-equal row weights. No spectral retry/panel
    selection. Original teacher objective guards each whole EM transaction.
    """
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if len(auxiliary)<2 or len(set(auxiliary))!=len(auxiliary) or not set(auxiliary)<=set(contract.panel):
        raise ValueError('ordered unique full-A block inside panel')
    front=copy.deepcopy(shared['front']);K=front.full_config.representation
    if K<2:raise ValueError('staged teacher requires at least two states')
    rows=_teacher_rows(fields,auxiliary)
    with torch.no_grad():
        pooled=sum(w*y.sum(0) for _,y,w in rows)+spec.emission_eta
        a=torch.arange(len(auxiliary),dtype=torch.float64)[:,None]+1
        k=torch.arange(K,dtype=torch.float64)[None,:]+1
        logits=pooled.log()[:,None]+spec.start_perturbation*torch.sin(a*k)
        pi=logits.softmax(0)
        front.context.gate[-1].bias.add_(torch.linspace(-.02,.02,K))
        front.project_()
    def objective():
        value=-spec.emission_eta*pi.log().sum()+_front_penalty(front,spec)
        for t,(mask,y,w) in zip(fields,rows):
            lp=front(t.h)[mask]
            value=value-w*torch.logsumexp(lp+y@pi.log(),1).sum()
        return value
    trace=[]
    initial=float(objective().detach())
    for iteration in range(spec.teacher_steps):
        guard();old={k:v.detach().clone() for k,v in front.state_dict().items()};oldpi=pi.clone()
        before=float(objective().detach())
        with torch.no_grad():
            qs=[torch.softmax(front(t.h)[m]+y@pi.log(),1) for t,(m,y,w) in zip(fields,rows)]
            numerator=sum(w*(y.T@q) for (m,y,w),q in zip(rows,qs))+spec.emission_eta
            # exact maximizer for matching -eta sum log pi penalty
            pi=numerator/numerator.sum(0,keepdim=True)
        def soft_objective():
            value=_front_penalty(front,spec)
            for t,(mask,y,w),q in zip(fields,rows,qs):
                value=value-w*(q*front(t.h)[mask]).sum()
            return value
        steps=[]
        params=tuple(p for p in front.parameters() if p.requires_grad)
        for _ in range(spec.h_steps):
            guard();value=soft_objective();grad=torch.autograd.grad(value,params,allow_unused=True)
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in grad):
                raise FloatingPointError('teacher H gradient nonfinite')
            baseline=float(value.detach());oldp=[p.detach().clone() for p in params]
            accepted=False;trials=[]
            for b in range(spec.backtracks):
                guard();step=spec.h_step*2**(-b)
                with torch.no_grad():
                    for p,x,g in zip(params,oldp,grad):p.copy_(x if g is None else x-step*g)
                    front.project_();trial=float(soft_objective())
                changed=any(not torch.equal(p,x) for p,x in zip(params,oldp))
                trials.append(dict(step=step,objective=trial))
                if math.isfinite(trial) and trial<=baseline and changed:
                    accepted=True;break
            if not accepted:
                with torch.no_grad():
                    for p,x in zip(params,oldp):p.copy_(x)
            steps.append(dict(accepted=accepted,before=baseline,after=trial if accepted else baseline,
                gradient_norm=math.sqrt(sum(float(g.double().square().sum()) for g in grad if g is not None)),trials=trials))
        with torch.no_grad():after=float(objective())
        accepted=math.isfinite(after) and after<=before
        if not accepted:front.load_state_dict(old);pi=oldpi
        trace.append(dict(iteration=iteration,before=before,after=after if accepted else before,accepted=accepted,h_steps=steps))
    guard()
    final_value=objective();final_gradient=torch.autograd.grad(final_value,params,allow_unused=True)
    terminal=[p.detach().clone() for p in params]
    with torch.no_grad():
        for p,x,g in zip(params,terminal,final_gradient):p.copy_(x if g is None else x-spec.h_step*g)
        front.project_()
        final_mapping=max(float(((x-p)/spec.h_step).abs().max()) for p,x in zip(params,terminal))
        for p,x in zip(params,terminal):p.copy_(x)
        occupancy={}
        for name,p in front.named_parameters():
            group='tail' if name.startswith('tail.') else 'projection_context'
            row=occupancy.setdefault(group,dict(bound_hits=0,denominator=0))
            if group=='tail':hit=(p-front.original_state[name[5:]]).abs()>=front.full_config.tail_delta_bound-1e-7
            else:hit=p.abs()>=front.full_config.parameter_bound-1e-7
            row['bound_hits']+=int(hit.sum());row['denominator']+=p.numel()
    ancestry=F._ancestry(shared,fields,contract,spec,'conditional_unknown_emission_saturated_K_teacher_v040')
    ancestry['auxiliary']=list(auxiliary)
    return dict(front=front,emissions=pi.detach(),report=dict(initial=initial,final=float(objective().detach()),events=trace,
        initialization='fixed pooled molecule composition + nonsymmetric count-independent logit perturbation; one start, no spectral/panel retries',
        objective='source-equal complete-A allocation NLL, multinomial constant omitted, -eta sum log pi + declared frontend ridge',
        spectral_recovery_claim=False,tail_trainable=front.full_config.tail_trainable,
        final_front_projected_mapping_max=final_mapping,mapping_step=spec.h_step,
        final_front_bound_occupancy=occupancy,
        certificate_scope='local raw frontend projected mapping only, emissions held fixed; finite EM budget not joint convergence',
        ridge_recipe='lambdaH*(mean squared delta-to-originaltail + mean squared projection/context parameters)'),ancestry=ancestry)


def _features(teacher_front,native_front,fields):
    with torch.no_grad():
        ts=[];xs=[]
        for t in fields:
            p=teacher_front(t.h).exp();x=native_front(t.h).exp()
            ts.append(torch.cat((torch.ones((len(p),1),dtype=torch.float64),p[:,:-1]),1))
            xs.append(x[:,:-1])  # exact redundant simplex coordinate removed
    return ts,xs


def _projection(ts,xs,weights,epsilon):
    K=ts[0].shape[1]
    gram=sum(t.T@(w[:,None]*t) for t,w in zip(ts,weights))
    rhs=sum(t.T@(w[:,None]*x) for t,x,w in zip(ts,xs,weights))
    return torch.linalg.solve(gram+epsilon*torch.eye(K,dtype=torch.float64),rhs)


def fit_native_complement(fields,contract,shared,*,teacher=None,spec=StagedSpec(),guard=lambda:None):
    """All genes, frozen two full197 feature routes, full-rank ridge C.

    Removal has the identical dimensions/solver/masks and TWO clean clones. It
    never inherits the conditional teacher's fitted tail or teacher-selected start.
    """
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if shared['front'].full_config.representation<2:
        raise ValueError('at least two native simplex coordinates required')
    if teacher is not None:
        a=teacher.get('ancestry',{})
        if (a.get('partition')!=asdict(contract)
                or a.get('raw_full_training_signatures')!=[F.training_signature(t) for t in fields]
                or a.get('initial_full_front_signature')!=shared['initial_front_signature']
                or teacher['front'].full_config.representation!=shared['front'].full_config.representation):
            raise ValueError('teacher fitting/source/input/shared-initial-front binding differs')
    native_front=copy.deepcopy(shared['front'])
    teacher_front=copy.deepcopy(shared['front']) if teacher is None else copy.deepcopy(teacher['front'])
    ts,xs=_features(teacher_front,native_front,fields)
    hweights=_h_weights(fields)
    mean_t=sum((w[:,None]*t[:,1:]).sum(0) for t,w in zip(ts,hweights))
    mean_x=sum((w[:,None]*x).sum(0) for x,w in zip(xs,hweights))
    tcs=[t[:,1:]-mean_t for t in ts];xcs=[x-mean_x for x in xs]
    A=_projection(tcs,xcs,hweights,spec.projection_ridge)
    designs=[torch.cat((t[:,:1],tc,xc-tc@A),1) for t,tc,xc in zip(ts,tcs,xcs)]
    K,D=ts[0].shape[1],xs[0].shape[1];G=len(contract.panel);L=K+D
    divisor=G if spec.native_penalty_normalization=='per_output' else 1
    penalty=torch.tensor([0.]+[spec.lambda_teacher/divisor]*(K-1)+[spec.lambda_residual/divisor]*D,dtype=torch.float64)
    sources=sorted({t.source_id for t in fields})
    entries={s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    if any(n<=0 for n in entries.values()):raise ValueError('every native source needs observed entries')
    weights={s:1/(len(sources)*entries[s]) for s in sources}
    coef=torch.zeros((G,L),dtype=torch.float64);blocks=[]
    for start in range(0,G,spec.native_gene_block):
        guard();stop=min(G,start+spec.native_gene_block);n=stop-start
        gram=torch.diag(penalty).expand(n,L,L).clone();rhs=torch.zeros(n,L,dtype=torch.float64)
        constant=torch.zeros(n,dtype=torch.float64);observed=torch.zeros(n,dtype=torch.long)
        for t,z in zip(fields,designs):
            mask=t.observed[:,start:stop];y=torch.where(mask,t.counts[:,start:stop],0.)
            w=mask.double()*weights[t.source_id]
            gram+=torch.einsum('ng,ni,nj->gij',w,z,z)
            rhs+=torch.einsum('ng,ni->gi',w*y,z);constant+=(w*y.square()).sum(0);observed+=mask.sum(0)
        if not bool((observed>0).all()):
            missing=[contract.panel[start+j] for j in range(n) if observed[j]==0]
            raise ValueError('unsupported native genes have no observed fitting counts: '+repr(missing))
        def quad(c):return torch.einsum('gi,gij,gj->g',c,gram,c)-2*(rhs*c).sum(1)+constant
        c=torch.zeros((n,L),dtype=torch.float64);loss=quad(c);initial=loss.clone()
        proposal=torch.linalg.solve(gram,rhs[:,:,None]).squeeze(-1)
        feasible=torch.isfinite(proposal).all(1)&(proposal.abs()<=spec.coefficient_bound).all(1)
        candidate=quad(torch.where(feasible[:,None],proposal,c))
        take=feasible&torch.isfinite(candidate)&(candidate<=loss)
        c=torch.where(take[:,None],proposal,c);loss=torch.where(take,candidate,loss)
        alpha=1/(2*torch.linalg.eigvalsh(gram)[:,-1])
        iterations=torch.zeros(n,dtype=torch.long)
        for _ in range(spec.native_steps):
            guard();gradient=2*(torch.einsum('gij,gj->gi',gram,c)-rhs)
            proposal=(c-alpha[:,None]*gradient).clamp(-spec.coefficient_bound,spec.coefficient_bound)
            trial=quad(proposal);keep=torch.isfinite(trial)&(trial<=loss)
            mapping=((c-proposal)/alpha[:,None]).abs().amax(1)
            active=mapping>spec.native_tolerance
            c=torch.where((keep&active)[:,None],proposal,c);loss=torch.where(keep&active,trial,loss)
            iterations+=(keep&active).long()
            if not bool((active&keep).any()):break
        gradient=2*(torch.einsum('gij,gj->gi',gram,c)-rhs)
        pg=(c-alpha[:,None]*gradient).clamp(-spec.coefficient_bound,spec.coefficient_bound)
        kkt=((c-pg)/alpha[:,None]).abs().amax(1)
        if not bool((loss<=initial).all()):raise RuntimeError('native monotonicity defect')
        cert=quadratic_box_certificate(c,gram,rhs,constant,-spec.coefficient_bound,spec.coefficient_bound,
            reference_amplitude=1.,observed_entries=observed)
        coef[start:stop]=c
        blocks.append(dict(begin=start,stop=stop,initial=float(initial.sum()),final=float(loss.sum()),
            direct_solves=int(take.sum()),max_iterations=int(iterations.max()),max_projected_KKT=float(kkt.max()),
            failing_genes=int((kkt>spec.native_tolerance).sum()),bound_hits=int((c.abs()>=spec.coefficient_bound-1e-12).sum()),
            bound_denominator=n*L,certificate={k:float(v) if isinstance(v,torch.Tensor) else v for k,v in cert['summary'].items()}))
    beforeclip=afterclip=0.
    for t,z in zip(fields,designs):
        for start in range(0,G,spec.native_gene_block):
            stop=min(G,start+spec.native_gene_block);m=z@coef[start:stop].T;mask=t.observed[:,start:stop]
            y=t.counts[:,start:stop][mask]
            beforeclip+=float((m[mask]-y).square().sum())*weights[t.source_id]
            afterclip+=float((m.clamp_min(0)[mask]-y).square().sum())*weights[t.source_id]
    ancestry=F._ancestry(shared,fields,contract,spec,'staged_teacher_directional_fullridge_v040' if teacher else 'clean_removal_frozen_fullridge_v040')
    ancestry['teacher_fitting_ancestry']=copy.deepcopy(teacher['ancestry']) if teacher else 'EXCLUDED_CLEAN_INITIAL_FRONT'
    state=dict(schema='d405.staged_native.v040',panel=list(contract.panel),K=K,D=D,
        teacher_front=_front_state(teacher_front,ancestry),native_front=_front_state(native_front,ancestry),
        projection=A,teacher_mean=mean_t,native_mean=mean_x,
        coefficients=coef,spec=asdict(spec),teacher_enabled=teacher is not None,
        ancestry=ancestry,route='two full197 routes; clean native route frozen; full-ridge C, no reduced-rank/bilinear claim',
        projection_weighting='equal source; equal ALL H supports within source; epsilon ridge',
        target_weighting='equal source; original observed native entries within source, no per-gene renormalization',
        query='full H domain -> centered Tc=p[:-1]-savedmean, Xc=p_clean[:-1]-savedmean -> [1,Tc,Xc-Tc@A] coefficients -> max(0,.) -> ID subset')
    return dict(state=state,report=dict(blocks=blocks,native_preclip_risk=beforeclip,native_deployed_risk=afterclip,
        penalty=float((coef.square()*penalty).sum()),objective=beforeclip+float((coef.square()*penalty).sum()),
        effective_teacher_penalty=spec.lambda_teacher/divisor,effective_residual_penalty=spec.lambda_residual/divisor,
        native_penalty_normalization=spec.native_penalty_normalization,
        intercept='unpenalized but bounded by coefficient_bound, not unconstrained ordinary ridge when box active',
        fitting_scope='STAGED_FIXED_NATIVE_X; clean native route frozen; teacher stage separate; clean frozen removal is not strongest native-trained two-route generic',
        parameter_dimensions=dict(teacher_K=K,native_X=D,fullridge_coefficients=G*L,projection=(K-1)*D,two_fullfronts=True)))


def fit_staged(fields,contract,shared,auxiliary,*,spec=StagedSpec(),teacher_enabled=True,guard=lambda:None):
    teacher=fit_teacher_conditional(fields,contract,shared,auxiliary,spec=spec,guard=guard) if teacher_enabled else None
    result=fit_native_complement(fields,contract,shared,teacher=teacher,spec=spec,guard=guard)
    result['teacher_report']=teacher['report'] if teacher else {'conditional_fitting':'EXCLUDED_CLEAN_REMOVAL'}
    # Fitting-only unknown global emissions, not a deployment dependency.
    result['teacher_emissions_fitting_only']=teacher['emissions'] if teacher else None
    return result


def equivalent_generic_parameters(state):
    """Exact same estimator in unprojected coordinates; preserve coupled box.

    Generic theta=[b,D,C], original B=D+A*C. Feasible bounds must be imposed on
    [b,D+A*C,C]; independent box bounds on generic coordinates are NOT equivalent.
    """
    spec=StagedSpec(**state['spec']);spec.validate()
    K,D=state['K'],state['D'];G=len(state['panel']);A=state['projection']
    divisor=G if spec.native_penalty_normalization=='per_output' else 1
    lt,lr=spec.lambda_teacher/divisor,spec.lambda_residual/divisor
    coefficients=state['coefficients'].clone()
    coefficients[:,1:K]-=coefficients[:,K:]@A.T
    transform=torch.eye(K+D,dtype=torch.float64);transform[1:K,K:]=A
    penalties=torch.tensor([0.]+[lt]*(K-1)+[lr]*D,dtype=torch.float64)
    P=transform.T@torch.diag(penalties)@transform
    return dict(coefficients=coefficients,penalty_matrix=P,original_coordinates_from_generic=transform,
                constraint='abs(transform @ [b,D,C]) <= coefficient_bound; gene-wise column coordinates')


class SavedNative:
    def __init__(self,state):
        keys={'schema','panel','K','D','teacher_front','native_front','projection','teacher_mean','native_mean','coefficients','spec',
              'teacher_enabled','ancestry','route','projection_weighting','target_weighting','query'}
        if not isinstance(state,dict) or set(state)!=keys or state['schema']!='d405.staged_native.v040':
            raise ValueError('strict saved native schema excludes training/private arrays')
        self.spec=StagedSpec(**state['spec']);self.spec.validate();self.state=state
        self.teacher=_restore_front(state['teacher_front']);self.native=_restore_front(state['native_front'])
        K,D=state['K'],state['D'];G=len(state['panel'])
        if (K!=self.teacher.full_config.representation or D!=self.native.full_config.representation-1
                or len(set(state['panel']))!=G or G<1 or type(state['teacher_enabled']) is not bool):
            raise ValueError('saved dimensions/panel/routes')
        for key,shape in [('projection',(K-1,D)),('teacher_mean',(K-1,)),('native_mean',(D,)),('coefficients',(G,K+D))]:
            x=state[key]
            if type(x)is not torch.Tensor or x.dtype!=torch.float64 or x.device.type!='cpu' or x.shape!=shape or not bool(torch.isfinite(x).all()):
                raise ValueError('saved tensor '+key)
        if bool((state['coefficients'].abs()>self.spec.coefficient_bound).any()):raise ValueError('coefficient box')
        if not state['ancestry'] or self.teacher.raw_recipe_hash!=self.native.raw_recipe_hash:
            raise ValueError('complete shared input ancestry')

    @torch.no_grad()
    def predict(self,field,target_ids=None):
        if type(field)is not H.FullHField:raise ValueError('H-only FullHField query')
        p=self.teacher(field).exp();x=self.native(field).exp()[:,:-1]-self.state['native_mean']
        tc=p[:,:-1]-self.state['teacher_mean']
        z=torch.cat((torch.ones((len(p),1),dtype=torch.float64),tc,x-tc@self.state['projection']),1)
        prediction=(z@self.state['coefficients'].T).clamp_min(0)
        if target_ids is None:return prediction
        ids=tuple(target_ids);lookup={s:i for i,s in enumerate(field.support_ids)}
        if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(lookup):raise ValueError('full-domain query subset')
        return prediction[[lookup[s] for s in ids]]


def save_prediction(destination,state):
    SavedNative(state)
    if hasattr(destination,'write'):
        torch.save(state,destination)
    else:
        import os
        import uuid
        from pathlib import Path
        target=Path(destination)
        if target.exists():raise FileExistsError('immutable prediction artifact exists')
        temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
        with temporary.open('xb') as handle:
            torch.save(state,handle);handle.flush();os.fsync(handle.fileno())
        os.rename(temporary,target)


def load_prediction(source,*,maximum_bytes=256*1024**2):
    if hasattr(source,'getbuffer'):
        if source.getbuffer().nbytes>maximum_bytes:raise ValueError('saved state byte cap')
    else:
        from pathlib import Path
        if Path(source).stat().st_size>maximum_bytes:raise ValueError('saved state byte cap')
    state=torch.load(source,map_location='cpu',weights_only=True)
    return SavedNative(state)
