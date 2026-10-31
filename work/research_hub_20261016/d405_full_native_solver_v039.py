"""Bounded full-panel probes and native block solvers. No import-time I/O.

All genes/masks/original source-entry weights are retained. Probe rank sampling
has no count argument. Batched native proposals accept original separable gene
objectives, followed by an actual full-composite guard/rollback.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
import torch
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate, local_box_certificate
from work.research_hub_20261016.d405_joint_teacher_fit import FitSpec, fixed_probe_bank
from work.research_hub_20261016.d405_overlap_fit_v039 import OverlapFitSpec


def _solver_validate(spec):
    if spec.native_solver not in ('legacy','batched'):
        raise ValueError('explicit legacy or batched native solver')
    for name in ('native_gene_block','native_row_block','native_qp_steps'):
        if type(getattr(spec,name)) is not int or not 1<=getattr(spec,name)<=10000:
            raise ValueError('bounded positive block/QP counts')
    if not math.isfinite(spec.native_guard_tolerance) or spec.native_guard_tolerance<=0:
        raise ValueError('positive finite original-objective guard tolerance')


@dataclass(frozen=True)
class FullFitSpec(FitSpec):
    native_solver: str = 'legacy'
    native_gene_block: int = 64
    native_row_block: int = 128
    native_qp_steps: int = 64
    native_guard_tolerance: float = 1e-9
    native_A_penalty: float | None = None
    encoder_penalty: float | None = None
    native_A_normalization: str = 'none'
    probe_recipe: str = 'auto'

    def validate(self):
        super().validate(); _solver_validate(self)
        if self.native_A_normalization not in ('none','per_output') or self.probe_recipe not in ('auto','legacy','rank_unrank_v1'):
            raise ValueError('declared head normalization/probe recipe')
        for value in (self.native_A_penalty,self.encoder_penalty):
            if value is not None and (not math.isfinite(value) or value<0):
                raise ValueError('optional nonnegative finite independent head/encoder ridge')


@dataclass(frozen=True)
class FullWalshFitSpec(OverlapFitSpec):
    native_solver: str = 'legacy'
    native_gene_block: int = 64
    native_row_block: int = 128
    native_qp_steps: int = 64
    native_guard_tolerance: float = 1e-9
    native_coef_normalization: str = 'none'

    def validate(self):
        super().validate(); _solver_validate(self)
        if self.native_coef_normalization not in ('none','per_output'):
            raise ValueError('declared Walsh native coefficient normalization')


def effective_A_penalty(spec, outputs):
    value=getattr(spec,'native_A_penalty',None)
    value=spec.predictor_penalty if value is None else value
    return value/(outputs if getattr(spec,'native_A_normalization','none')=='per_output' else 1)


def effective_encoder_penalty(spec):
    value=getattr(spec,'encoder_penalty',None)
    return spec.predictor_penalty if value is None else value


def scaled_walsh_spec(spec, outputs):
    if getattr(spec,'native_coef_normalization','none')!='per_output': return spec
    return replace(spec,native_constant_penalty=spec.native_constant_penalty/outputs,
        native_single_penalty=spec.native_single_penalty/outputs,native_high_penalty=spec.native_high_penalty/outputs,
        native_coef_normalization='none')


def combination_unrank(n, degree, rank):
    """Lexicographic combination unranking, O(degree*log(n)) integer work."""
    if not 0<=rank<math.comb(n,degree): raise ValueError('combination rank outside finite family')
    result=[]; low=0
    for remaining in range(degree,0,-1):
        baseline=math.comb(n-low,remaining)
        left,right=low,n-remaining
        while left<right:
            middle=(left+right+1)//2
            skipped=baseline-math.comb(n-middle,remaining)
            if skipped<=rank: left=middle
            else: right=middle-1
        rank-=baseline-math.comb(n-left,remaining)
        result.append(left);low=left+1
    return tuple(result)


def bounded_probe_bank(panel, spec):
    """Small families EXACT legacy; large families fixed affine rank samples.

    Coprime modular traversal samples unique ranks without enumeration/rejection.
    Directions/bandwidths depend only on frozen ordered IDs and declared seed.
    """
    spec.validate()
    orders=[1,2]+([3] if spec.include_triples else [])
    candidates=sum(math.comb(len(panel),r) for r in orders if r<=len(panel))
    recipe=getattr(spec,'probe_recipe','auto')
    if recipe=='legacy' or recipe=='auto' and candidates<=spec.probe_candidate_cap:
        return fixed_probe_bank(panel,spec)
    raw=json.dumps(list(panel),ensure_ascii=False,separators=(',',':')).encode()
    panel_sha=hashlib.sha256(raw).hexdigest()
    probes=[];families=[];grid=(.001,.01,.1,1.)
    for degree in orders:
        if degree>len(panel): continue
        total=math.comb(len(panel),degree)
        quota=min(total,max(1,spec.maximum_probes//len(orders)))
        h=hashlib.sha256(repr((spec.seed,panel_sha,degree,'rank_unrank_v1')).encode()).digest()
        offset=int.from_bytes(h[:16],'big')%total
        stride=max(1,int.from_bytes(h[16:],'big')%total)
        attempts=0
        while math.gcd(stride,total)!=1 and attempts<1024:
            stride=(stride+1)%total or 1;attempts+=1
        if math.gcd(stride,total)!=1: stride=1
        ranks=[(offset+j*stride)%total for j in range(quota)]
        for rank in ranks:
            indices=combination_unrank(len(panel),degree,rank)
            digest=hashlib.sha256(repr((spec.seed,tuple(panel[g] for g in indices))).encode()).digest()
            probes.append(dict(genes=list(indices),bandwidth=[grid[digest[j]%4] for j in range(degree)],degree=degree))
        families.append(dict(degree=degree,candidates=total,quota=quota,offset=offset,stride=stride,
                             coprime_search_steps=attempts,ranks=ranks))
    return dict(panel=list(panel),seed=spec.seed,probes=probes,bandwidth_grid=list(grid),
                selected_before_count_values=True,schema='d405.rank_sampled_pgf_bank.v039',
                recipe='rank_unrank_v1',ordered_panel_sha256=panel_sha,families=families,
                enumeration='NONE; integer coprime rank traversal and lexicographic binary-search unranking')


def _source_weights(fields):
    sources=sorted({t.source_id for t in fields})
    entries={s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    return {s:1./(len(sources)*entries[s]) for s in sources}


def _certificate_numbers(summary):
    """Keep compact diagnostics in original objective units, never state arrays."""
    return {k:v.item() if isinstance(v,torch.Tensor) else v for k,v in summary.items()}


def _certificate_total(blocks, retained, scope):
    summaries=[b['native_certificate'] for b in blocks]
    return dict(scope=scope,applies_to_retained_state=retained,
        outputs=sum(s['outputs'] for s in summaries),
        numerator_sum=sum(s['numerator_sum'] for s in summaries),
        reference_energy_sum=sum(s['reference_energy_sum'] for s in summaries),
        maximum_output_normalized=max((s['maximum_output_normalized'] for s in summaries),default=0.),
        normalized_sum=sum(s['numerator_sum'] for s in summaries)/max(sum(s['reference_energy_sum'] for s in summaries),1e-300),
        interpretation='conditional fixed-H bound for A; local first-order evidence only for nonlinear B; no whole-model convergence or scientific efficacy')


@torch.no_grad()
def _walsh_layout(model, spec):
    P=model.config.programmes
    basis=model.walsh_basis if model.flat_lograte is not None else model.walsh_basis[:,:P+1]
    bounds=model.b.new_tensor([model.config.b_bound]+[model.config.w_bound]*P+
                             ([model.config.residual_bound]*model.Dr if model.flat_lograte is not None else []))
    s=scaled_walsh_spec(spec,len(model.panel))
    penalty=model.b.new_tensor([s.native_constant_penalty]+[s.native_single_penalty]*P+
                              ([s.native_high_penalty]*model.Dr if model.flat_lograte is not None else []))
    return basis,bounds,penalty


@torch.no_grad()
def _theta(model,begin,stop):
    pieces=[model.b[begin:stop,None],model.W[begin:stop]]
    if model.flat_lograte is not None: pieces.append(model.flat_lograte[:,begin:stop].T)
    return torch.cat(pieces,1).clone()


@torch.no_grad()
def _put_theta(model,begin,stop,theta):
    P=model.config.programmes
    model.b[begin:stop].copy_(theta[:,0]);model.W[begin:stop].copy_(theta[:,1:P+1])
    if model.flat_lograte is not None:model.flat_lograte[:,begin:stop].copy_(theta[:,P+1:].T)


@torch.no_grad()
def _B_statistics(model,fields,probabilities,weights,basis,penalty,theta,begin,row_block,with_matrix=True):
    rates=torch.exp(basis@theta.T)
    G,D=theta.shape
    loss=(penalty[None,:]*theta.square()).sum(1)
    gradient=2*penalty[None,:]*theta
    matrix=2*torch.diag(penalty).expand(G,D,D).clone()
    observed=torch.zeros(G,dtype=torch.long)
    for field,p in zip(fields,probabilities):
        genes=list(model.B[begin:begin+G])
        for start in range(0,len(p),row_block):
            stop=start+row_block;mask=field.observed[start:stop,genes]
            y=torch.where(mask,field.counts[start:stop,genes],torch.zeros_like(field.counts[start:stop,genes]))
            mean=p[start:stop]@rates
            w=mask.to(torch.float64)*weights[field.source_id]
            error=mean-y
            loss+=(w*error.square()).sum(0);observed+=mask.sum(0)
            if with_matrix:
                J=torch.einsum('nk,kg,kd->ngd',p[start:stop],rates,basis)
                gradient+=2*torch.einsum('ng,ngd->gd',w*error,J)
                matrix+=2*torch.einsum('ng,ngd,nge->gde',w,J,J)
    return loss,gradient,matrix,observed


@torch.no_grad()
def _safe_eigenvalues(matrix):
    finite=torch.isfinite(matrix).all((1,2))
    identity=torch.eye(matrix.shape[-1],dtype=matrix.dtype)[None]
    safe=torch.where(finite[:,None,None],(matrix+matrix.transpose(1,2))/2,identity)
    try:
        values=torch.linalg.eigvalsh(safe)
    except RuntimeError:
        return torch.ones(matrix.shape[:2],dtype=matrix.dtype),torch.zeros(len(matrix),dtype=torch.bool)
    return values,finite&torch.isfinite(values).all(1)


@torch.no_grad()
def _batched_qp(gradient,matrix,lower,upper,steps,tolerance):
    eigen,finite=_safe_eigenvalues(matrix)
    valid=finite&(eigen[:,0]>0)&torch.isfinite(gradient).all(1)
    alpha=torch.where(valid,1/eigen[:,-1].clamp_min(1e-300),torch.ones_like(eigen[:,0]))
    direction=torch.zeros_like(gradient);value=torch.zeros(len(gradient),dtype=torch.float64)
    active=valid.clone();iterations=torch.zeros(len(gradient),dtype=torch.long)
    for _ in range(steps):
        qgrad=gradient+torch.einsum('gde,ge->gd',matrix,direction)
        proposal=torch.maximum(lower,torch.minimum(upper,direction-alpha[:,None]*qgrad))
        q=(gradient*proposal).sum(1)+.5*torch.einsum('gd,gde,ge->g',proposal,matrix,proposal)
        retained=active&torch.isfinite(q)&(q<=value)
        change=((direction-proposal)/alpha[:,None]).abs().amax(1)
        direction=torch.where(retained[:,None],proposal,direction)
        value=torch.where(retained,q,value);iterations+=retained.to(torch.long)
        active=retained&(change>tolerance)
        if not bool(active.any()):break
    qgrad=gradient+torch.einsum('gde,ge->gd',matrix,direction)
    projection=torch.maximum(lower,torch.minimum(upper,direction-alpha[:,None]*qgrad))
    residual=((direction-projection)/alpha[:,None]).abs().amax(1)
    return direction,dict(projected_KKT=residual,quadratic=value,iterations=iterations,valid=valid,scalar_step=alpha)


@torch.no_grad()
def native_B_batched(model,fields,spec,objective):
    """All B genes, original per-gene Fg Armijo, two whole-F evaluations only.

    Caller holds H fixed, normally via model.fixed_H_cache. The matrices/J are
    row/gene blocked; no selection or gene-specific weight renormalization.
    """
    if not model.B:return dict(kind='batched_B_GN',accepted=True,blocks=[],genes=0)
    basis,bounds,penalty=_walsh_layout(model,spec)
    probabilities=[model.maps(t.h)[1].exp() for t in fields]
    weights=_source_weights(fields)
    old={name:getattr(model,name).detach().clone() for name in ('b','W','flat_lograte') if getattr(model,name) is not None}
    before=float(objective());expected=before;blocks=[]
    if not math.isfinite(before):raise FloatingPointError('nonfinite accepted native-B incumbent')
    block=getattr(spec,'native_gene_block',64);rows=getattr(spec,'native_row_block',128)
    qp_steps=getattr(spec,'native_qp_steps',spec.qp_steps)
    for begin in range(0,len(model.B),block):
        stop=min(begin+block,len(model.B));theta=_theta(model,begin,stop)
        loss,gradient,curvature,observed=_B_statistics(model,fields,probabilities,weights,basis,penalty,theta,begin,rows)
        damping0=spec.native_damping_floor+spec.native_damping_relative*curvature.diagonal(dim1=1,dim2=2).sum(1)/theta.shape[1]
        accepted=torch.zeros(len(theta),dtype=torch.bool);chosen=theta.clone();chosen_loss=loss.clone()
        retries=[]
        for retry in range(spec.native_damping_retries):
            damping=damping0*(10.**retry)
            matrix=curvature+damping[:,None,None]*torch.eye(theta.shape[1],dtype=torch.float64)[None]
            direction,qp=_batched_qp(gradient,matrix,-bounds[None]-theta,bounds[None]-theta,qp_steps,spec.native_kkt_tolerance)
            dot=(gradient*direction).sum(1)
            fallback=(~qp['valid'])|(~torch.isfinite(dot))|(dot>=0)|(qp['quadratic']>=0)
            alpha=1/matrix.abs().sum(2).amax(1).clamp_min(1e-300)
            pg=torch.maximum(-bounds,torch.minimum(bounds,theta-alpha[:,None]*gradient))-theta
            direction=torch.where(fallback[:,None],pg,direction);dot=(gradient*direction).sum(1)
            pending=(~accepted)&torch.isfinite(direction).all(1)&(dot<0)
            trial_counts=torch.zeros(len(theta),dtype=torch.long)
            steps=torch.zeros(len(theta),dtype=torch.float64)
            for trial in range(spec.backtracks):
                if not bool(pending.any()):break
                step=.5**trial
                proposal=theta+step*direction
                proposal_loss,_,_,_=_B_statistics(model,fields,probabilities,weights,basis,penalty,proposal,begin,rows,False)
                trial_counts+=pending.to(torch.long)
                ok=pending&torch.isfinite(proposal_loss)&(proposal_loss<=loss+spec.native_armijo*step*dot)
                chosen=torch.where(ok[:,None],proposal,chosen)
                chosen_loss=torch.where(ok,proposal_loss,chosen_loss);steps=torch.where(ok,torch.full_like(steps,step),steps)
                accepted|=ok;pending&=~ok
            retries.append(dict(damping=damping.tolist(),QP_KKT=qp['projected_KKT'].tolist(),
                QP_iterations=qp['iterations'].tolist(),QP_valid=qp['valid'].tolist(),
                projected_gradient_fallback=fallback.tolist(),line_search_trials=trial_counts.tolist(),accepted_steps=steps.tolist()))
            if bool(accepted.all()):break
        _put_theta(model,begin,stop,chosen)
        expected+=float((chosen_loss-loss).sum())
        _,retained_gradient,retained_matrix,_=_B_statistics(model,fields,probabilities,weights,basis,penalty,chosen,begin,rows)
        alpha=1/(retained_matrix.abs().sum(2).amax(1)+damping0).clamp_min(1e-300)
        projected=torch.maximum(-bounds,torch.minimum(bounds,chosen-alpha[:,None]*retained_gradient))
        kkt=((chosen-projected)/alpha[:,None]).abs().amax(1)
        unit=torch.zeros(len(chosen),dtype=torch.float64)
        for field in fields:
            unit+=weights[field.source_id]*field.observed[:,list(model.B[begin:stop])].sum(0)
        certificate=local_box_certificate(chosen,retained_gradient,-bounds,bounds,
            step=alpha,reference_energy=chosen_loss,objective_unit=unit,observed_entries=observed)
        blocks.append(dict(begin=begin,stop=stop,dimension=theta.shape[1],observed_entries=observed.tolist(),
            accepted=accepted.tolist(),original_Fg_before=loss.tolist(),original_Fg_after=chosen_loss.tolist(),
            retained_projected_KKT=kkt.tolist(),approximate_stationarity=(kkt<=spec.native_kkt_tolerance).tolist(),
            bound_hits=(chosen.abs()>=bounds[None]-1e-12).sum(1).tolist(),retries=retries,
            native_certificate=_certificate_numbers(certificate['summary'])))
    after=float(objective())
    guard=getattr(spec,'native_guard_tolerance',1e-9)*(1+abs(before))
    accepted_global=math.isfinite(after) and after<=before and abs(after-expected)<=guard
    if not accepted_global:
        for name,value in old.items():getattr(model,name).copy_(value)
    return dict(kind='batched_B_GN_original_gene_objectives',accepted=accepted_global,before=before,
        native_certificate=_certificate_total(blocks,accepted_global,'local_first_order_only_NO_global_excess_bound'),
        after=after if accepted_global else before,proposed_after=after if math.isfinite(after) else None,
        predicted_separable_after=expected,full_guard_tolerance=guard,blocks=blocks,genes=len(model.B),
        effective_penalty_by_allowed_direction=penalty.tolist(),
        work=dict(gene_block=block,row_block=rows,full_composite_evaluations=2,
            transient_J='row_block*gene_block*D float64',matrix='gene_block*D*D float64',
            actual_H_prior_cache_fields=len(fields),no_gene_selection=True),
        status='finite block budgets; per-gene original-Fg acceptance then full-F guard, not convergence guarantee')


@torch.no_grad()
def update_A_batched(model,fields,spec,objective):
    """Batched bounded native quadratic, exact masked Hessian/rhs and same lambda.

    Simultaneous scalar-step projected NNLS iterations are monotone per gene;
    no cyclic Python axis/gene coordinate solver or full-H-per-gene evaluation.
    """
    cache=[model.gate_logprob(t.h).exp() for t in fields];weights=_source_weights(fields)
    old=model.A.detach().clone();before=float(objective());expected=before;blocks=[]
    if not math.isfinite(before):raise FloatingPointError('nonfinite accepted native-A incumbent')
    block=getattr(spec,'native_gene_block',64);rows=getattr(spec,'native_row_block',128)
    steps=getattr(spec,'native_qp_steps',spec.nnls_sweeps);lam=effective_A_penalty(spec,len(model.panel))
    K=model.config.K
    for begin in range(0,len(model.panel),block):
        stop=min(begin+block,len(model.panel));G=stop-begin
        H=lam*torch.eye(K,dtype=torch.float64).expand(G,K,K).clone()
        rhs=torch.zeros(G,K,dtype=torch.float64);constant=torch.zeros(G,dtype=torch.float64)
        observed=torch.zeros(G,dtype=torch.long)
        for field,f in zip(fields,cache):
            for start in range(0,len(f),rows):
                end=start+rows;mask=field.observed[start:end,begin:stop]
                y=torch.where(mask,field.counts[start:end,begin:stop],torch.zeros_like(field.counts[start:end,begin:stop]))
                w=mask.to(torch.float64)*weights[field.source_id];x=f[start:end]
                H+=torch.einsum('ng,nk,nl->gkl',w,x,x)
                rhs+=torch.einsum('ng,nk->gk',w*y,x);constant+=(w*y.square()).sum(0);observed+=mask.sum(0)
        def quadratic(a):return torch.einsum('gk,gkl,gl->g',a,H,a)-2*(rhs*a).sum(1)+constant
        a=model.A[begin:stop].clone();loss=quadratic(a);initial=loss.clone()
        eig,finite=_safe_eigenvalues(H)
        L=(2*eig[:,-1]).clamp_min(1e-300);alpha=1/L
        valid=finite&torch.isfinite(rhs).all(1)&torch.isfinite(loss)
        active=valid.clone();iterations=torch.zeros(G,dtype=torch.long)
        for iteration in range(steps):
            gradient=2*(torch.einsum('gkl,gl->gk',H,a)-rhs)
            proposal=(a-alpha[:,None]*gradient).clamp(0.,model.config.A_upper)
            next_loss=quadratic(proposal)
            keep=active&torch.isfinite(next_loss)&(next_loss<=loss)
            kkt=((a-proposal)/alpha[:,None]).abs().amax(1)
            a=torch.where(keep[:,None],proposal,a);loss=torch.where(keep,next_loss,loss);iterations+=keep.to(torch.long)
            active=keep&(kkt>spec.nnls_kkt_tolerance)
            if not bool(active.any()):break
        gradient=2*(torch.einsum('gkl,gl->gk',H,a)-rhs)
        projected=(a-alpha[:,None]*gradient).clamp(0.,model.config.A_upper)
        kkt=((a-projected)/alpha[:,None]).abs().amax(1)
        certificate=quadratic_box_certificate(a,H,rhs,constant,0.,model.config.A_upper,
            reference_amplitude=1.,observed_entries=observed,
            ridge_lower_bound=torch.full((G,),lam,dtype=torch.float64))
        model.A[begin:stop].copy_(a);expected+=float((loss-initial).sum())
        blocks.append(dict(begin=begin,stop=stop,valid=valid.tolist(),observed_entries=observed.tolist(),
            original_Fg_before=initial.tolist(),original_Fg_after=loss.tolist(),iterations=iterations.tolist(),
            projected_KKT=kkt.tolist(),approximate_stationarity=(kkt<=spec.nnls_kkt_tolerance).tolist(),
            bound_hits=((a<=1e-12)|(a>=model.config.A_upper-1e-12)).sum(1).tolist(),
            native_certificate=_certificate_numbers(certificate['summary'])))
    after=float(objective());guard=getattr(spec,'native_guard_tolerance',1e-9)*(1+abs(before))
    accepted=math.isfinite(after) and after<=before and abs(after-expected)<=guard
    if not accepted:model.A.copy_(old)
    return dict(kind='batched_masked_native_A_projected_NNLS',accepted=accepted,before=before,
        native_certificate=_certificate_total(blocks,accepted,'fixed_H_conditional_quadratic_excess'),
        after=after if accepted else before,proposed_after=after if math.isfinite(after) else None,
        predicted_separable_after=expected,effective_A_penalty=lam,full_guard_tolerance=guard,blocks=blocks,
        work=dict(gene_block=block,row_block=rows,full_composite_evaluations=2,
            transient='gene_block*K*K + row_block*gene_block + row_block*K, float64',
            actual_H_cache_fields=len(fields),Python_gene_coordinate_loops=0),
        status='finite monotone per-gene quadratic budgets with full-F rollback guard, not exact NNLS convergence')
