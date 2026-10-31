"""Finite conditional teacher/full-ridge native learning on TWO full197 routes.

No import-time I/O. Supports frozen native ablation, staged learned native X and
two-route direct native profile learning. Projection is coordinates with explicit
directional ridge; no learned reduced-rank or exact-envelope claim.
"""
from dataclasses import dataclass, asdict
from contextlib import contextmanager,nullcontext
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
    profile_steps: int = 1
    profile_initial_step: float = .001
    profile_gradient_cap: float = 10.
    teacher_route_seed: int = 405
    native_route_seed: int = 406
    teacher_h_policy: str = 'profiled_affine_gate'
    teacher_head_outer_steps: int = 12
    teacher_head_qp_steps: int = 48
    teacher_head_backtracks: int = 16

    def validate(self):
        if self.teacher_h_policy not in ('profiled_affine_gate','legacy_full_gradient'):
            raise ValueError('explicit conditional H optimizer policy')
        if self.native_penalty_normalization not in ('per_output','raw'):
            raise ValueError('explicit native penalty normalization')
        for name in ('teacher_steps','h_steps','backtracks','native_steps','native_gene_block','profile_steps',
                     'teacher_head_outer_steps','teacher_head_qp_steps','teacher_head_backtracks'):
            if type(getattr(self,name)) is not int or not 1 <= getattr(self,name) <= 10000:
                raise ValueError('finite positive work budget '+name)
        for name in ('h_step','emission_eta','start_perturbation','projection_ridge',
                     'lambda_teacher','lambda_residual','coefficient_bound','native_tolerance',
                     'profile_initial_step','profile_gradient_cap'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError('positive finite '+name)
        if not math.isfinite(self.teacher_front_ridge) or self.teacher_front_ridge < 0:
            raise ValueError('nonnegative teacher front ridge')
        if any(type(s)is not int or not 0<=s<2**63 for s in (self.teacher_route_seed,self.native_route_seed)) or self.teacher_route_seed==self.native_route_seed:
            raise ValueError('distinct declared H-only route seeds')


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


def _callback_source_identity():
    from pathlib import Path
    base=Path(__file__).parent
    names=('d405_staged_native_v040.py','d405_full_h_v039.py','d405_full_h_fit_v039.py',
           'd405_native_certificates_v040.py','d405_conditional_gate_solver_v040.py')
    return dict(producer_and_direct_dependencies={n:H.file_hash(base/n) for n in names},
                complete_execution_closure='caller frozen invocation remains authoritative')


def _accepted_payload(kind,index,contract,ancestry,state,report,*,state_kind,owned_state=False):
    # No raw fields/providers, q/targets, counts or optimizer/resume state.
    return dict(schema='d405.accepted_state_callback.v040',kind=kind,accepted_index=index,
        scientific_acceptance=True,state_kind=state_kind,source_identity=_callback_source_identity(),
        partition=asdict(contract),ancestry=copy.deepcopy(ancestry),state=state if owned_state else copy.deepcopy(state),
        report=copy.deepcopy(report),checkpoint_contract='accepted-state snapshot only; NOT trainer resume',
        publication_contract='postaccept administrative callback; prior durable file preservation belongs to publisher')


def _teacher_accepted_payload(index,contract,ancestry,front,pi,auxiliary,event,policy):
    state=dict(schema='d405.accepted_teacher_private.v040',front=_front_state(front,ancestry),
        emissions=pi.detach().cpu().clone(),auxiliary=list(auxiliary),
        role='private global unknown-emission fitting state; no source-private targets or raw inputs')
    return _accepted_payload('teacher_gem',index,contract,ancestry,state,
        dict(accepted_event=event,teacher_h_policy=policy),state_kind='teacher_private_fit',owned_state=True)


def _notify_accepted(callback,kind,index,payload_factory):
    """AFTER commitment only: callback/publication failure cannot reject a model.

    Normal callback return acknowledges callback completion, not independent disk
    verification. Publishers raise TimeoutError for incomplete drain, other
    Exceptions for failure; source records these and never rolls back acceptance.
    No deadline check occurs in this postaccept administrative operation.
    """
    if callback is None:return None
    receipt=dict(kind=kind,accepted_index=index,scientific_acceptance_retained=True,
        administrative_only=True,durable_publication='caller responsibility')
    try:
        payload=payload_factory()
        callback(kind,payload)
        receipt['status']='CALLBACK_COMPLETED'
    except TimeoutError as exc:
        receipt.update(status='CALLBACK_INCOMPLETE',error_type=type(exc).__name__,error=str(exc)[:500])
    except Exception as exc:
        receipt.update(status='CALLBACK_FAILED',error_type=type(exc).__name__,error=str(exc)[:500])
    return receipt


def _callback_report(receipts):
    return dict(attempted=len(receipts),completed=sum(r['status']=='CALLBACK_COMPLETED' for r in receipts),
        incomplete=sum(r['status']=='CALLBACK_INCOMPLETE' for r in receipts),
        failed=sum(r['status']=='CALLBACK_FAILED' for r in receipts),receipts=receipts,
        semantics='postaccept administration; no callback is emitted for uncommitted/rejected/expired proposals')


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


def _fit_teacher_legacy(fields,contract,shared,auxiliary,*,spec=StagedSpec(),guard=lambda:None,prior_start_prepared=False,on_accept=None):
    """One fixed nonsymmetric start; exact E and pseudocount emission M.

    Allocation NLL omits parameter-independent multinomial coefficient. Complete
    A rows (including N0) have source-equal row weights. No spectral retry/panel
    selection. Original teacher objective guards each whole EM transaction.
    """
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if len(auxiliary)<2 or len(set(auxiliary))!=len(auxiliary) or not set(auxiliary)<=set(contract.panel):
        raise ValueError('ordered unique full-A block inside panel')
    front=copy.deepcopy(shared['front']);K=front.full_config.representation
    front.work={k:0 for k in front.work}
    if K<2:raise ValueError('staged teacher requires at least two states')
    rows=_teacher_rows(fields,auxiliary)
    with torch.no_grad():
        pooled=sum(w*y.sum(0) for _,y,w in rows)+spec.emission_eta
        a=torch.arange(len(auxiliary),dtype=torch.float64)[:,None]+1
        k=torch.arange(K,dtype=torch.float64)[None,:]+1
        logits=pooled.log()[:,None]+spec.start_perturbation*torch.sin(a*k)
        pi=logits.softmax(0)
        if not prior_start_prepared:front.context.gate[-1].bias.add_(torch.linspace(-.02,.02,K))
        front.project_()
    def objective():
        value=-spec.emission_eta*pi.log().sum()+_front_penalty(front,spec)
        for t,(mask,y,w) in zip(fields,rows):
            lp=front(t.h)[mask]
            value=value-w*torch.logsumexp(lp+y@pi.log(),1).sum()
        return value
    trace=[];publications=[]
    callback_ancestry=F._ancestry(shared,fields,contract,spec,'conditional_unknown_emission_saturated_K_teacher_v040') if on_accept is not None else None
    if callback_ancestry is not None:callback_ancestry['auxiliary']=list(auxiliary)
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
        if accepted:
            receipt=_notify_accepted(on_accept,'teacher_gem',iteration,
                lambda:_teacher_accepted_payload(iteration,contract,callback_ancestry,front,pi,auxiliary,trace[-1],spec.teacher_h_policy))
            if receipt is not None:publications.append(receipt)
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
        frontend_work=copy.deepcopy(front.work),
        acceptance_callbacks=_callback_report(publications),
        certificate_scope='local raw frontend projected mapping only, emissions held fixed; finite EM budget not joint convergence',
        ridge_recipe='lambdaH*(mean squared delta-to-originaltail + mean squared projection/context parameters)'),ancestry=ancestry)


def _gate_cache_signature(front,fields):
    head_ids={id(p) for p in front.context.gate[-1].parameters()}
    return (tuple((name,id(p),p._version) for name,p in front.named_parameters() if id(p) not in head_ids),
        tuple((name,id(b),b._version) for name,b in front.named_buffers()),
        tuple(H._FullCacheMixin._field_versions(t.h) for t in fields))


@torch.no_grad()
def capture_gate_hidden(front,fields,rows,qs):
    """Capture the actual final Linear input on each COMPLETE H domain.

    Full field hidden matrices are retained for actual FP32 GEMM batch shape;
    complete-A selected rows feed only the FP64 ideal subproblem. Cache lifetime
    ends on ANY upstream/scaler/raw/context change, including rollback versions.
    """
    gate=front.context.gate[-1]
    if not isinstance(gate,torch.nn.Linear) or gate.weight.dtype!=torch.float32 or gate.bias is None:
        raise ValueError('actual FP32 final affine gate with bias required')
    chunks=[];hidden=[];labels=[];weights=[];positives=[];source_rows=[]
    for field,(mask,y,w),q in zip(fields,rows,qs):
        captured=[]
        def hook(module,args):
            value=args[0]
            if value.dtype!=torch.float32 or value.device.type!='cpu':raise ValueError('CPU32 actual gate hidden')
            captured.append(value.detach().clone())
        handle=gate.register_forward_pre_hook(hook)
        try:full_logp=front(field.h)
        finally:handle.remove()
        if len(captured)!=1 or captured[0].shape!=(len(field.h.support_ids),gate.in_features):
            raise RuntimeError('one complete-domain affine invocation expected')
        h=captured[0];cached=torch.log_softmax(gate(h).double(),1)
        if not torch.equal(cached,full_logp):raise RuntimeError('cached FP32 affine replay differs from actual full197 source')
        positive=y.sum(1)>0
        chunks.append(dict(hidden=h,mask=mask,q=q.detach(),weight=w,positive=positive))
        hidden.append(h[mask].double());labels.append(q.detach());weights.append(torch.full((len(y),),w,dtype=torch.float64));positives.append(positive)
        source_rows.append(dict(source=field.source_id,complete_A_rows=len(y),positive_N_rows=int(positive.sum()),
            zero_N_rows=int((~positive).sum()),original_row_weight=w))
    return dict(chunks=chunks,hidden=torch.cat(hidden),q=torch.cat(labels),rowweights=torch.cat(weights),
        positive_N=torch.cat(positives),signature=_gate_cache_signature(front,fields),source_rows=source_rows)


def _cached_soft_objective(front,fields,cache,spec):
    if cache['signature']!=_gate_cache_signature(front,fields):
        raise ValueError('stale conditional hidden cache after upstream/raw/scaler change')
    value=_front_penalty(front,spec)
    for chunk in cache['chunks']:
        logp=torch.log_softmax(front.context.gate[-1](chunk['hidden']).double(),1)[chunk['mask']]
        positive=chunk['positive']
        value=value-chunk['weight']*(chunk['q'][positive]*logp[positive]).sum()
    return value


def _profile_gate(front,fields,rows,qs,spec,guard):
    """Pure FP64 convex proposal -> rounded actual FP32 cached-CE transaction."""
    from work.research_hub_20261016.d405_conditional_gate_solver_v040 import solve_conditional_gate,GateSolveSpec
    guard();cache=capture_gate_hidden(front,fields,rows,qs);gate=front.context.gate[-1]
    oldW=gate.weight.detach().clone();oldb=gate.bias.detach().clone()
    denominator=sum(p.numel() for name,p in front.named_parameters() if not name.startswith('tail.'))
    ridge=spec.teacher_front_ridge/denominator
    before=float(_cached_soft_objective(front,fields,cache,spec).detach());committed=False;trials=[]
    try:
        solved=solve_conditional_gate(cache['hidden'],cache['q'],cache['rowweights'],oldW.double(),oldb.double(),
            parameter_bound=front.full_config.parameter_bound,ridge=ridge,positive_N=cache['positive_N'],
            spec=GateSolveSpec(outer_steps=spec.teacher_head_outer_steps,qp_steps=spec.teacher_head_qp_steps,
                               backtracks=spec.teacher_head_backtracks))
        guard()
        for trial in range(spec.teacher_head_backtracks):
            step=2**(-trial)
            with torch.no_grad():
                gate.weight.copy_((oldW.double()+step*(solved['W']-oldW.double())).float())
                gate.bias.copy_((oldb.double()+step*(solved['b']-oldb.double())).float())
                actual=float(_cached_soft_objective(front,fields,cache,spec))
            changed=not torch.equal(oldW,gate.weight) or not torch.equal(oldb,gate.bias)
            guard();accept=math.isfinite(actual) and actual<=before and changed
            trials.append(dict(step=step,actual_FP32_surrogate=actual,accepted=accept))
            if accept:committed=True;break
        receipt=dict(accepted=committed,before=before,after=actual if committed else before,
            actual_FP32_decrease=before-actual if committed else 0.,rounding_trials=trials,
            ideal_FP64_solver=solved['receipt'],head_ridge=ridge,head_ridge_denominator=denominator,
            source_rows=cache['source_rows'],positive_N_weights_renormalized=False,
            cache_scope='complete-domain actual FP32 hidden, frozen upstream only; no fullH per QP iteration',
            full_teacher_original_guard='performed by enclosing GEM/upstream transaction')
        return receipt
    finally:
        if not committed:
            with torch.no_grad():gate.weight.copy_(oldW);gate.bias.copy_(oldb)


def _fit_teacher_profiled(fields,contract,shared,auxiliary,*,spec,guard,prior_start_prepared,on_accept=None):
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if len(auxiliary)<2 or len(set(auxiliary))!=len(auxiliary) or not set(auxiliary)<=set(contract.panel):
        raise ValueError('ordered unique full-A block inside panel')
    front=copy.deepcopy(shared['front']);front.work={k:0 for k in front.work}
    K=front.full_config.representation
    if K<2:raise ValueError('at least two teacher states')
    rows=_teacher_rows(fields,auxiliary)
    with torch.no_grad():
        pooled=sum(w*y.sum(0) for _,y,w in rows)+spec.emission_eta
        a=torch.arange(len(auxiliary),dtype=torch.float64)[:,None]+1;k=torch.arange(K,dtype=torch.float64)[None,:]+1
        pi=(pooled.log()[:,None]+spec.start_perturbation*torch.sin(a*k)).softmax(0)
        if not prior_start_prepared:front.context.gate[-1].bias.add_(torch.linspace(-.02,.02,K))
        front.project_()
    def objective():
        value=-spec.emission_eta*pi.log().sum()+_front_penalty(front,spec)
        for t,(mask,y,w) in zip(fields,rows):value=value-w*torch.logsumexp(front(t.h)[mask]+y@pi.log(),1).sum()
        return value
    def soft_objective(qs):
        value=_front_penalty(front,spec)
        for t,(mask,y,w),q in zip(fields,rows,qs):
            positive=y.sum(1)>0
            value=value-w*(q[positive]*front(t.h)[mask][positive]).sum()
        return value
    guard();initial=float(objective().detach());events=[];head_receipts=[];publications=[]
    callback_ancestry=F._ancestry(shared,fields,contract,spec,'profiled_affine_conditional_teacher_v040') if on_accept is not None else None
    if callback_ancestry is not None:callback_ancestry['auxiliary']=list(auxiliary)
    head_attempted=head_completed=up_attempted=up_completed=0
    has_information=any(bool((y.sum(1)>0).any()) for m,y,w in rows)
    status='FINITE_GEM_BUDGET' if has_information else ('PRIOR_ONLY_NO_CONDITIONAL_INFORMATION' if spec.teacher_front_ridge else 'NO_CONDITIONAL_INFORMATION')
    for iteration in range(spec.teacher_steps):
        try:guard()
        except TimeoutError as exc:
            status='BUDGET_STOPPED_LAST_ACCEPTED_GEM_RETAINED'
            retained=events[-1]['after'] if events else initial
            events.append(dict(iteration=iteration,accepted=False,before=retained,after=retained,reason=str(exc)))
            break
        old={k:v.detach().clone() for k,v in front.state_dict().items()};oldpi=pi.clone()
        before=float(objective().detach());committed=False
        try:
            guard()
            with torch.no_grad():
                qs=[torch.softmax(front(t.h)[m]+y@pi.log(),1) for t,(m,y,w) in zip(fields,rows)]
                numerator=sum(w*(y.T@q) for (m,y,w),q in zip(rows,qs))+spec.emission_eta
                pi=numerator/numerator.sum(0,keepdim=True)
            steps=[]
            for inner in range(spec.h_steps if has_information or spec.teacher_front_ridge else 0):
                # Convex head profiling changes classifier even if upstream stalls.
                guard();head_before={k:v.detach().clone() for k,v in front.context.gate[-1].state_dict().items()}
                full_before=float(objective().detach());head_attempted+=1
                hr=_profile_gate(front,fields,rows,qs,spec,guard);head_completed+=1
                full_after=float(objective().detach());guard()
                full_accepted=math.isfinite(full_after) and full_after<=full_before
                if not full_accepted:front.context.gate[-1].load_state_dict(head_before)
                hr.update(original_before=full_before,original_after=full_after if full_accepted else full_before,
                    actual_full_teacher_guard=full_accepted,accepted=hr['accepted'] and full_accepted,
                    phase='fixed_upstream_head',iteration=iteration,inner=inner)
                head_receipts.append(hr)
                # Finite upstream GD is retained; full GGN is NOT implemented.
                head_ids={id(p) for p in front.context.gate[-1].parameters()}
                params=tuple(p for p in front.parameters() if p.requires_grad and id(p) not in head_ids)
                up_old={k:v.detach().clone() for k,v in front.state_dict().items()}
                value=soft_objective(qs);baseline=float(value.detach());original=float(objective().detach())
                gradients=torch.autograd.grad(value,params,allow_unused=True)
                if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('conditional upstream gradient')
                oldp=[p.detach().clone() for p in params];accepted=False;trials=[]
                norm=math.sqrt(sum(float(g.double().square().sum()) for g in gradients if g is not None))
                for backtrack in range(spec.backtracks):
                    guard();up_attempted+=1;step=spec.h_step*2**(-backtrack)
                    front.load_state_dict(up_old)
                    with torch.no_grad():
                        for p,x,g in zip(params,oldp,gradients):p.copy_(x if g is None else x-step*g)
                        front.project_()
                    head_attempted+=1;trial_head=_profile_gate(front,fields,rows,qs,spec,guard);head_completed+=1
                    with torch.no_grad():actual=float(soft_objective(qs));actual_original=float(objective())
                    up_completed+=1;guard()
                    changed=any(not torch.equal(p,x) for p,x in zip(params,oldp))
                    accepted=changed and math.isfinite(actual) and actual<=baseline and math.isfinite(actual_original) and actual_original<=original
                    trial_head.update(phase='upstream_trial_head',iteration=iteration,inner=inner,trial=backtrack,
                        upstream_transaction_accepted=accepted)
                    head_receipts.append(trial_head)
                    trials.append(dict(step=step,surrogate=actual,original_objective=actual_original,accepted=accepted))
                    if accepted:break
                if not accepted:front.load_state_dict(up_old)
                steps.append(dict(accepted=accepted,kind='upstream_GD_with_refitted_affine_head',before=baseline,
                    after=actual if accepted else baseline,gradient_norm=norm,trials=trials))
            guard();after=float(objective().detach());guard();committed=math.isfinite(after) and after<=before
            events.append(dict(iteration=iteration,before=before,after=after if committed else before,accepted=committed,h_steps=steps))
            if committed:
                receipt=_notify_accepted(on_accept,'teacher_gem',iteration,
                    lambda:_teacher_accepted_payload(iteration,contract,callback_ancestry,front,pi,auxiliary,events[-1],spec.teacher_h_policy))
                if receipt is not None:publications.append(receipt)
        except TimeoutError as exc:
            status='BUDGET_STOPPED_LAST_ACCEPTED_GEM_RETAINED';events.append(dict(iteration=iteration,accepted=False,before=before,after=before,reason=str(exc)))
        finally:
            if not committed:front.load_state_dict(old);pi=oldpi
        if status.startswith('BUDGET_STOPPED'):break
    final_mapping=None
    if not status.startswith('BUDGET_STOPPED'):
        try:
            guard();params=tuple(p for p in front.parameters() if p.requires_grad)
            final=objective();gradients=torch.autograd.grad(final,params,allow_unused=True);guard()
            saved=[p.detach().clone() for p in params]
            try:
                with torch.no_grad():
                    for p,x,g in zip(params,saved,gradients):p.copy_(x if g is None else x-spec.h_step*g)
                    front.project_();final_mapping=max(float(((x-p)/spec.h_step).abs().max()) for p,x in zip(params,saved))
            finally:
                with torch.no_grad():
                    for p,x in zip(params,saved):p.copy_(x)
            guard()
        except TimeoutError:
            status='BUDGET_STOPPED_LAST_ACCEPTED_GEM_RETAINED';final_mapping=None
    ancestry=F._ancestry(shared,fields,contract,spec,'profiled_affine_conditional_teacher_v040');ancestry['auxiliary']=list(auxiliary)
    informative=[dict(source=t.source_id,complete_rows=len(y),positive_N_rows=int((y.sum(1)>0).sum()),
        zero_N_rows=int((y.sum(1)==0).sum()),original_complete_row_weight=w) for t,(m,y,w) in zip(fields,rows)]
    return dict(front=front,emissions=pi.detach(),ancestry=ancestry,report=dict(initial=initial,
        final=events[-1]['after'] if events else initial,events=events,status=status,teacher_h_policy=spec.teacher_h_policy,
        head_receipts=head_receipts,head_attempted=head_attempted,head_completed=head_completed,
        head_locally_accepted=sum(r['accepted'] for r in head_receipts),
        head_committed=sum(r['accepted'] and events[r['iteration']]['accepted'] and
            (r['phase']=='fixed_upstream_head' or r.get('upstream_transaction_accepted',False)) for r in head_receipts),
        upstream_attempted=up_attempted,upstream_completed=up_completed,
        upstream_committed=sum(s['accepted'] for e in events if e['accepted'] for s in e['h_steps']),
        conditional_head_committed=sum(r['accepted'] and r['phase']=='fixed_upstream_head' and events[r['iteration']]['accepted'] for r in head_receipts),
        informative_source_rows=informative,all_zero_sources=[r['source'] for r in informative if r['positive_N_rows']==0],
        zero_N_policy='integrated latent Z: omit N0 H CE with ORIGINAL complete-row denominator; no renormalization',
        final_front_projected_mapping_max=final_mapping,mapping_step=spec.h_step,
        frontend_work=copy.deepcopy(front.work),tail_trainable=front.full_config.tail_trainable,
        acceptance_callbacks=_callback_report(publications),
        initialization='same frozen single pooled/nonsymmetric start, no spectral/panel retry',
        objective='original source-equal complete-A NLL + unchanged emission/front penalties',
        certificate_scope='FP64 fixed-hidden ideal head receipt plus actual FP32 head/full original GEM acceptance; no continuous FP32 or joint convergence claim',
        upstream_policy='finite raw-gradient steps excluding final affine; reprofile head with FIXED q every trial; full GGN NOT IMPLEMENTED'))


def fit_teacher_conditional(fields,contract,shared,auxiliary,*,spec=StagedSpec(),guard=lambda:None,prior_start_prepared=False,on_accept=None):
    spec.validate()
    if on_accept is not None and not callable(on_accept):raise TypeError('on_accept must be callable or None')
    operation=_fit_teacher_legacy if spec.teacher_h_policy=='legacy_full_gradient' else _fit_teacher_profiled
    return operation(fields,contract,shared,auxiliary,spec=spec,guard=guard,prior_start_prepared=prior_start_prepared,on_accept=on_accept)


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


def _feature_geometry(tcs,xcs,weights):
    """Numerical rank on the actual source-equal centered fitting H design."""
    def describe(pieces):
        matrix=torch.cat([w.sqrt()[:,None]*x for w,x in zip(weights,pieces)])
        singular=torch.linalg.svdvals(matrix)
        largest=float(singular.max()) if singular.numel() else 0.
        tolerance=1e-10*max(1.,largest)
        return dict(rows=matrix.shape[0],columns=matrix.shape[1],numerical_rank=int((singular>tolerance).sum()),
            largest_singular=largest,smallest_singular=float(singular.min()) if singular.numel() else 0.,
            absolute_rank_tolerance=tolerance,recipe='singular > 1e-10*max(1,largest); source-equal ALL-H sqrt weights')
    return dict(teacher_centered=describe(tcs),native_centered=describe(xcs),
                joint_centered=describe([torch.cat((t,x),1) for t,x in zip(tcs,xcs)]))


def fit_native_complement(fields,contract,shared,*,teacher=None,spec=StagedSpec(),guard=lambda:None,
                          native_front_override=None,initial_coefficients=None,on_accept=None):
    """All genes, frozen two full197 feature routes, full-rank ridge C.

    Removal has the identical dimensions/solver/masks and TWO clean clones. It
    never inherits the conditional teacher's fitted tail or teacher-selected start.
    """
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if on_accept is not None and not callable(on_accept):raise TypeError('on_accept must be callable or None')
    if shared['front'].full_config.representation<2:
        raise ValueError('at least two native simplex coordinates required')
    if teacher is not None:
        a=teacher.get('ancestry',{})
        if (a.get('partition')!=asdict(contract)
                or a.get('raw_full_training_signatures')!=[F.training_signature(t) for t in fields]
                or a.get('initial_full_front_signature')!=shared['initial_front_signature']
                or teacher['front'].full_config.representation!=shared['front'].full_config.representation):
            raise ValueError('teacher fitting/source/input/shared-initial-front binding differs')
    native_front=copy.deepcopy(shared['front'] if native_front_override is None else native_front_override)
    teacher_front=copy.deepcopy(shared['front']) if teacher is None else copy.deepcopy(teacher['front'])
    native_front.work={k:0 for k in native_front.work};teacher_front.work={k:0 for k in teacher_front.work}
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
        if initial_coefficients is not None:
            if (initial_coefficients.shape!=(G,L) or initial_coefficients.dtype!=torch.float64
                    or not bool(torch.isfinite(initial_coefficients).all())
                    or bool((initial_coefficients.abs()>spec.coefficient_bound).any())):
                raise ValueError('feasible warm native coefficients')
            c=initial_coefficients[start:stop].detach().clone()
        else:c=torch.zeros((n,L),dtype=torch.float64)
        loss=quad(c);initial=loss.clone()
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
    result=dict(state=state,report=dict(blocks=blocks,native_preclip_risk=beforeclip,native_deployed_risk=afterclip,
        penalty=float((coef.square()*penalty).sum()),objective=beforeclip+float((coef.square()*penalty).sum()),
        effective_teacher_penalty=spec.lambda_teacher/divisor,effective_residual_penalty=spec.lambda_residual/divisor,
        native_penalty_normalization=spec.native_penalty_normalization,
        intercept='unpenalized but bounded by coefficient_bound, not unconstrained ordinary ridge when box active',
        frontend_work=dict(teacher=copy.deepcopy(teacher_front.work),native=copy.deepcopy(native_front.work)),
        feature_geometry=_feature_geometry(tcs,xcs,hweights),
        fitting_scope='STAGED_FIXED_NATIVE_X; clean native route frozen; teacher stage separate; clean frozen removal is not strongest native-trained two-route generic',
        parameter_dimensions=dict(teacher_K=K,native_X=D,fullridge_coefficients=G*L,projection=(K-1)*D,two_fullfronts=True)))
    publications=[]
    if on_accept is not None:
        guard()  # final scientific decision BEFORE postaccept publication
        receipt=_notify_accepted(on_accept,'native_initial',-1,
            lambda:_accepted_payload('native_initial',-1,contract,ancestry,state,result['report'],state_kind='native_h_only_prediction'))
        publications.append(receipt)
    result['report']['acceptance_callbacks']=_callback_report(publications)
    return result


def fit_staged(fields,contract,shared,auxiliary,*,spec=StagedSpec(),teacher_enabled=True,guard=lambda:None,on_accept=None):
    teacher=fit_teacher_conditional(fields,contract,shared,auxiliary,spec=spec,guard=guard,on_accept=on_accept) if teacher_enabled else None
    result=fit_native_complement(fields,contract,shared,teacher=teacher,spec=spec,guard=guard,on_accept=on_accept)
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


def initialize_route_pair(fields,contract,shared,*,spec=StagedSpec()):
    """Same original tail/scalers, distinct frozen-seed projection/context starts.

    Both candidates and direct controls call this same constructor. Native slopes
    are fitted only after these H-only starts; no identical-route rank collapse.
    """
    spec.validate();fields=tuple(fields)
    routes=[]
    for seed in (spec.teacher_route_seed,spec.native_route_seed):
        front=F._clone_front(shared,fields,contract)
        front.tail.initialize_original(front.original_state,front.origin)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            front.projection=torch.nn.Linear(2312,768,dtype=torch.float32)
            front.context=H.FullWholeContext(ModelConfig(K=front.full_config.representation,
                parameter_bound=front.full_config.parameter_bound)).float()
        front.project_();front.work={k:0 for k in front.work}
        item=dict(shared,front=front,seed=seed,initial_front_signature=F.front_signature(front),
                  initial_work=copy.deepcopy(front.work))
        routes.append(item)
    return tuple(routes)


def _paired_input_signature(field,front_t,front_x):
    return (H._FullCacheMixin._field_versions(field),tuple(
        (H.plain_hash(asdict(f.full_config)),f.raw_recipe_hash,
         tuple((name,id(p),p._version) for name,p in f.named_parameters()),
         tuple((name,id(b),b._version) for name,b in f.named_buffers()),
         tuple((name,id(x),x._version) for name,x in f.original_state.items()))
        for f in (front_t,front_x)))


def _role_tensor_versions(values):
    return tuple((name,id(x),x._version,tuple(x.shape),str(x.dtype)) for name,x in sorted(values.items()))


def new_input_sharing_ledger():
    return dict(scope='paired full-tail autograd forward reads only; outside reads excluded; no hardware IO or peak-allocation claim',
        enabled_field_pairs=0,logical_reads=0,logical_returns=0,
        underlying_provider_reads=0,underlying_provider_returns=0,reused_reads=0,
        logical_tensor_payload_bytes=0,underlying_returned_tensor_payload_bytes=0,
        reused_tensor_payload_bytes=0,phase_unique_storages=0,phase_storage_bytes=0,
        phase_entries_cleared=0,active_entries_after_context=0,mutation_rejections=0,
        storage_semantics='unique underlying role storages WITHIN each field pair, summed across phases; TensorRoleProvider views can include whole resident backing storage')


@contextmanager
def paired_role_inputs(field,front_t,front_x,*,ledger=None,guard=lambda:None):
    """Ephemeral exact raw-role sharing; no feature/parameter/query cache.

    Public provider type/signature is unchanged. Every first verified original
    read is returned unchanged to BOTH full197 routes; independent parameters
    and graphs remain separate. The dictionary clears after paired forwards;
    checkpoint autograd can retain those same input objects for backward replay.
    """
    ledger=ledger if ledger is not None else new_input_sharing_ledger()
    provider=field.provider
    if getattr(provider,'_d405_paired_input_scope',False):raise ValueError('nested paired raw-input scope')
    had_override='read_rows' in provider.__dict__;previous=provider.__dict__.get('read_rows')
    original=provider.read_rows;signature=_paired_input_signature(field,front_t,front_x)
    cache={};versions={};storages=set();provider._d405_paired_input_scope=True
    ledger['enabled_field_pairs']+=1
    def unchanged():
        if provider.read_rows is not wrapped or signature!=_paired_input_signature(field,front_t,front_x):
            raise RuntimeError('paired raw-input scope upstream/H/provider mutation')
    def account(values,reused):
        size=sum(x.numel()*x.element_size() for x in values.values())
        ledger['logical_tensor_payload_bytes']+=size
        ledger['reused_tensor_payload_bytes' if reused else 'underlying_returned_tensor_payload_bytes']+=size
        for x in values.values():
            storage=x.untyped_storage();key=(str(x.device),storage.data_ptr(),storage.nbytes())
            if key not in storages:
                storages.add(key);ledger['phase_unique_storages']+=1;ledger['phase_storage_bytes']+=storage.nbytes()
    def wrapped(start,stop):
        guard();unchanged();ledger['logical_reads']+=1;key=(start,stop)
        if key in cache:
            values=cache[key]
            if versions[key]!=_role_tensor_versions(values):raise RuntimeError('immutable shared raw-role tensor mutated')
            ledger['reused_reads']+=1;account(values,True)
        else:
            ledger['underlying_provider_reads']+=1
            values=original(start,stop);ledger['underlying_provider_returns']+=1
            H._raw_roles(values,stop-start);guard();unchanged()
            cache[key]=values;versions[key]=_role_tensor_versions(values);account(values,False)
        ledger['logical_returns']+=1
        return values
    provider.read_rows=wrapped
    try:
        yield ledger
    finally:
        import sys
        existing_exception=sys.exc_info()[0] is not None
        invalid=None
        try:
            unchanged()
            for key,values in cache.items():
                if versions[key]!=_role_tensor_versions(values):raise RuntimeError('immutable shared raw-role tensor mutated')
        except BaseException as exc:invalid=exc;ledger['mutation_rejections']+=1
        finally:
            ledger['phase_entries_cleared']+=len(cache);cache.clear();versions.clear();storages.clear()
            ledger['active_entries_after_context']=len(cache)
            if had_override:provider.read_rows=previous
            else:del provider.read_rows
            del provider._d405_paired_input_scope
        if invalid is not None and not existing_exception:raise invalid


def _profile_partial(front_t,front_x,fields,coefficient,spec,*,train_teacher,
                     share_inputs=True,input_ledger=None,guard=lambda:None):
    """Differentiate means AND projection solve in fixed candidate coordinates.

    The head is detached. This is an approximate variable-projection direction
    when the inner solve has nonzero residual; it is not an exact envelope claim.
    """
    ts=[];xs=[];ambient_grad=torch.is_grad_enabled()
    enabled=(share_inputs and train_teacher and ambient_grad
        and front_t.full_config.tail_trainable and front_x.full_config.tail_trainable
        and any(p.requires_grad for p in front_t.tail.parameters())
        and any(p.requires_grad for p in front_x.tail.parameters())
        and front_t.full_config.unit_batch==front_x.full_config.unit_batch)
    for field in fields:
        context=paired_role_inputs(field.h,front_t,front_x,ledger=input_ledger,guard=guard) if enabled else nullcontext()
        with context:
            with torch.set_grad_enabled(ambient_grad and train_teacher):p=front_t(field.h).exp()
            t=p[:,:-1];x=front_x(field.h).exp()[:,:-1]
        ts.append(t);xs.append(x)
    wh=_h_weights(fields)
    mt=sum((w[:,None]*t).sum(0) for t,w in zip(ts,wh))
    mx=sum((w[:,None]*x).sum(0) for x,w in zip(xs,wh))
    tc=[t-mt for t in ts];xc=[x-mx for x in xs]
    A=_projection(tc,xc,wh,spec.projection_ridge)
    sources=sorted({t.source_id for t in fields})
    entries={s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    value=A.new_zeros(())
    for field,t,x in zip(fields,tc,xc):
        z=torch.cat((torch.ones((len(t),1),dtype=torch.float64),t,x-t@A),1)
        for begin in range(0,len(field.panel),spec.native_gene_block):
            stop=min(len(field.panel),begin+spec.native_gene_block);mask=field.observed[:,begin:stop]
            prediction=z@coefficient[begin:stop].T
            value=value+(prediction[mask]-field.counts[:,begin:stop][mask]).square().sum()/(len(sources)*entries[field.source_id])
    K=front_t.full_config.representation;divisor=len(fields[0].panel) if spec.native_penalty_normalization=='per_output' else 1
    return value+(spec.lambda_teacher*coefficient[:,1:K].square().sum()+spec.lambda_residual*coefficient[:,K:].square().sum())/divisor


def fit_profiled_native(fields,contract,shared,auxiliary,*,mode='STAGED_LEARNED_NATIVE_X',
                        spec=StagedSpec(),guard=lambda:None,on_accept=None):
    """Complete finite profiled native learning with atomic refit transactions.

    STAGED fixes the conditionally fitted route T and native-trains route X.
    DIRECT starts the SAME clean seeded pair and native-trains BOTH routes. Every
    trial refits the bounded native head; actual profiled loss and conditional
    gap budgets govern acceptance. Rejected/expired proposals restore all route
    parameters and retain the last accepted saved head/means/projection together.
    """
    if mode not in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'):
        raise ValueError('explicit learned-native learning mode')
    if on_accept is not None and not callable(on_accept):raise TypeError('on_accept must be callable or None')
    from work.research_hub_20261016.d405_fit_only_qualification_v039 import host_memory
    fields=tuple(fields);contract.validate(fields);spec.validate();guard();memory_start=host_memory()
    shared_t,shared_x=initialize_route_pair(fields,contract,shared,spec=spec)
    with torch.no_grad():
        ts,xs=_features(shared_t['front'],shared_x['front'],fields)
        initial_function_difference=max(float((t[:,1:]-x).abs().max()) for t,x in zip(ts,xs))
        wh=_h_weights(fields)
        tm=sum((w[:,None]*t[:,1:]).sum(0) for t,w in zip(ts,wh))
        xm=sum((w[:,None]*x).sum(0) for x,w in zip(xs,wh))
        initial_geometry=_feature_geometry([t[:,1:]-tm for t in ts],[x-xm for x in xs],wh)
    initialization=dict(teacher_seed=spec.teacher_route_seed,native_seed=spec.native_route_seed,
        teacher_initial_front_signature=shared_t['initial_front_signature'],
        native_initial_front_signature=shared_x['initial_front_signature'],
        original_tail_identity=shared_t['front'].origin.initial_tail_identity,
        policy='same original14 tail/scalers; independent projection/context seeds; SAME clean pair before conditional/native learning',
        original_normalization_work=shared['initial_work'],
        actual_initial_max_probability_difference=initial_function_difference,initial_feature_geometry=initial_geometry,
        initialization_frontend_work=dict(teacher=copy.deepcopy(shared_t['front'].work),native=copy.deepcopy(shared_x['front'].work)))
    teacher=(fit_teacher_conditional(fields,contract,shared_t,auxiliary,spec=spec,guard=guard,prior_start_prepared=True,on_accept=on_accept)
             if mode=='STAGED_LEARNED_NATIVE_X' else None)
    ft=teacher['front'] if teacher else copy.deepcopy(shared_t['front'])
    fx=copy.deepcopy(shared_x['front']);ft.work={k:0 for k in ft.work};fx.work={k:0 for k in fx.work}
    train_t=mode=='DIRECT_NATIVE_TWO_ROUTES'
    parameters=tuple(p for f in ((ft,fx) if train_t else (fx,)) for p in f.parameters() if p.requires_grad)
    ancestry=F._ancestry(shared_t,fields,contract,spec,'profiled_native_current_route_T')
    refits=[];refit_attempts=0;gradient_attempts=0;gradient_returns=0
    input_sharing=new_input_sharing_ledger()
    def refit(warm=None):
        nonlocal refit_attempts
        guard()
        refit_attempts+=1
        wrapper=dict(front=ft,ancestry=ancestry)
        result=fit_native_complement(fields,contract,shared_t,teacher=wrapper,spec=spec,guard=guard,
            native_front_override=fx,initial_coefficients=warm)
        blocks=result['report']['blocks']
        summary=dict(objective=result['report']['objective'],
            guarded_conditional_gap=sum(b['certificate']['numerator_sum'] for b in blocks),
            failing_native_genes=sum(b['failing_genes'] for b in blocks),
            max_native_KKT=max(b['max_projected_KKT'] for b in blocks),
            frontend_work=result['report']['frontend_work'])
        refits.append(summary)
        guard()  # counted returned work, but no commit of expired proposal
        return result,summary
    def seal(result):
        result['state'].update(learning_mode=mode,route_initialization=initialization,
            teacher_enabled=not train_t,route='two distinct initialized full197 routes; conditional T fixed + learned native X' if not train_t else 'two clean distinct full197 routes BOTH native-trained')
        if train_t:result['state']['ancestry']['teacher_fitting_ancestry']='EXCLUDED_DIRECT_NATIVE_TWO_ROUTES'
        result['report']['fitting_scope']=mode
        return result
    publications=[]
    incumbent,certificate=refit();seal(incumbent);events=[];status='FINITE_PROFILE_BUDGET_EXHAUSTED'
    receipt=_notify_accepted(on_accept,'native_initial',-1,
        lambda:_accepted_payload('native_initial',-1,contract,incumbent['state']['ancestry'],incumbent['state'],
            dict(native=incumbent['report'],conditional_certificate=certificate),state_kind='native_h_only_prediction'))
    if receipt is not None:publications.append(receipt)
    for outer in range(spec.profile_steps):
        old=[p.detach().clone() for p in parameters];before=incumbent['report']['objective'];trials=[]
        committed=False
        try:
            guard();coefficient=incumbent['state']['coefficients'].detach();gradient_attempts+=1
            value=_profile_partial(ft,fx,fields,coefficient,spec,train_teacher=train_t,input_ledger=input_sharing,guard=guard)
            gradients=torch.autograd.grad(value,parameters,allow_unused=True)
            gradient_returns+=1
            if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError('nonfinite profiled native partial gradient')
            norm=math.sqrt(sum(float(g.double().square().sum()) for g in gradients if g is not None))
            factor=min(1.,spec.profile_gradient_cap/max(norm,1e-300))
            for backtrack in range(spec.backtracks):
                guard();step=spec.profile_initial_step*2**(-backtrack)
                with torch.no_grad():
                    for p,x,g in zip(parameters,old,gradients):p.copy_(x if g is None else x-step*factor*g)
                    if train_t:ft.project_()
                    fx.project_()
                proposed,proposed_certificate=refit(coefficient)
                after=proposed['report']['objective'];gain=before-after
                uncertainty=certificate['guarded_conditional_gap']+proposed_certificate['guarded_conditional_gap']
                changed=any(not torch.equal(p,x) for p,x in zip(parameters,old))
                acceptable=math.isfinite(after) and changed and gain>=uncertainty
                trials.append(dict(step=step,objective=after,gain=gain,
                    conditional_gap_uncertainty=uncertainty,accepted=acceptable))
                guard()  # atomic decision AFTER actual head refit and all work
                if acceptable:
                    incumbent,certificate=seal(proposed),proposed_certificate;committed=True;break
            events.append(dict(outer=outer,before=before,after=incumbent['report']['objective'],
                accepted=committed,gradient_norm=norm,gradient_factor=factor,trials=trials))
            if committed:
                receipt=_notify_accepted(on_accept,'native_outer',outer,
                    lambda:_accepted_payload('native_outer',outer,contract,incumbent['state']['ancestry'],incumbent['state'],
                        dict(accepted_event=events[-1],native=incumbent['report'],conditional_certificate=certificate),
                        state_kind='native_h_only_prediction'))
                if receipt is not None:publications.append(receipt)
        except TimeoutError as exc:
            status='BUDGET_STOPPED_LAST_ACCEPTED_STATE_RETAINED'
            events.append(dict(outer=outer,accepted=False,before=before,after=before,reason=str(exc),
                trials=trials,interrupted_work_unmeasured=(refit_attempts>len(refits) or gradient_attempts>gradient_returns)));break
        finally:
            if not committed:
                with torch.no_grad():
                    for p,x in zip(parameters,old):p.copy_(x)
        if not committed:
            status='PROFILE_LINE_SEARCH_STALLED_LAST_ACCEPTED_STATE_RETAINED';break
    final_mapping=None;final_norm=None
    try:
        if status.startswith('BUDGET_STOPPED'):raise TimeoutError('no post-budget gradient work')
        guard();gradient_attempts+=1;value=_profile_partial(ft,fx,fields,incumbent['state']['coefficients'].detach(),spec,train_teacher=train_t,input_ledger=input_sharing,guard=guard)
        gradients=torch.autograd.grad(value,parameters,allow_unused=True)
        gradient_returns+=1
        final_norm=math.sqrt(sum(float(g.double().square().sum()) for g in gradients if g is not None))
        terminal=[p.detach().clone() for p in parameters]
        try:
            with torch.no_grad():
                for p,x,g in zip(parameters,terminal,gradients):p.copy_(x if g is None else x-spec.profile_initial_step*g)
                if train_t:ft.project_()
                fx.project_()
                final_mapping=max(float(((x-p)/spec.profile_initial_step).abs().max()) for p,x in zip(parameters,terminal))
        finally:
            with torch.no_grad():
                for p,x in zip(parameters,terminal):p.copy_(x)
        guard()
    except TimeoutError:
        status='BUDGET_STOPPED_LAST_ACCEPTED_STATE_RETAINED'
    incumbent['profile_report']=dict(status=status,events=events,refits=refits,
        route_initialization=initialization,final_partial_gradient_norm=final_norm,
        final_projected_mapping_max=final_mapping,mapping_step=spec.profile_initial_step,
        partial_gradient_semantics='fixed candidate coefficient box; differentiate full-H features, global means and projection solve; detached head approximate envelope only',
        final_certificate=certificate,outer_frontend_work=dict(teacher=copy.deepcopy(ft.work),native=copy.deepcopy(fx.work)),
        head_refit_attempts=refit_attempts,head_refit_returned=len(refits),
        head_refit_committed=1+sum(e['accepted'] for e in events),gradient_attempts=gradient_attempts,gradient_returned=gradient_returns,
        process_memory=dict(start=memory_start,end=host_memory(),scope='OS process peak includes prior activity in this process; not isolated model allocation'),
        paired_input_sharing=input_sharing,
        acceptance_callbacks=_callback_report(publications),
        full_parameter_count=sum(p.numel() for f in (ft,fx) for p in f.parameters()),
        trainable_native_parameter_count=sum(p.numel() for p in parameters))
    incumbent['teacher_report']=teacher['report'] if teacher else {'conditional_fitting':'EXCLUDED_CLEAN_NATIVE_TWO_ROUTES'}
    return incumbent


class SavedNative:
    def __init__(self,state):
        keys={'schema','panel','K','D','teacher_front','native_front','projection','teacher_mean','native_mean','coefficients','spec',
              'teacher_enabled','ancestry','route','projection_weighting','target_weighting','query'}
        optional={'route_initialization','learning_mode'}
        if not isinstance(state,dict) or set(state)-optional!=keys or state['schema']!='d405.staged_native.v040':
            raise ValueError('strict saved native schema excludes training/private arrays')
        state=copy.deepcopy(state)  # own immutable snapshot, never alias caller arrays
        self.spec=StagedSpec(**state['spec']);self.spec.validate();self.state=state
        self.teacher=_restore_front(state['teacher_front']);self.native=_restore_front(state['native_front'])
        if set(state)&optional:
            if not optional<=set(state) or state['learning_mode'] not in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'):
                raise ValueError('complete profiled route identity required')
            initialization=state['route_initialization']
            if (initialization['teacher_seed']!=self.spec.teacher_route_seed
                    or initialization['native_seed']!=self.spec.native_route_seed
                    or initialization['teacher_initial_front_signature']==initialization['native_initial_front_signature']
                    or initialization['original_tail_identity']!=self.teacher.origin.initial_tail_identity
                    or initialization['original_tail_identity']!=self.native.origin.initial_tail_identity):
                raise ValueError('profiled original-tail/independent-route identity')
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
        if not bool(torch.isfinite(prediction).all()):raise FloatingPointError('nonfinite saved native prediction')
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
