"""Generic full-H conditional-moment/native reference; UNSELECTED.

The SAME fitting-selected auxiliary block teaches generic C_source f(H), with
an independent ALL-panel native A f(H). No programme/cube geometry is supplied.
Binary-subset without-replacement moments are bounded; observed auxiliary total
is a fitting target construction input only, never a query input.
"""
from dataclasses import asdict,dataclass,replace
import copy
import hashlib
import itertools
import math

import torch
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016 import d405_full_native_solver_v039 as S
from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
from work.research_hub_20261016.d405_joint_teacher_fit import PrivatePGFTeacher,denominators
from work.research_hub_20261016.d405_pgf_gmm_v039 import WeightingSpec,precision_from_targets


@dataclass(frozen=True)
class DirectionSpec:
    seed: int = 405039
    maximum_directions: int = 64
    maximum_subset_candidates: int = 4096
    native_initialization_gene_block: int = 256

    def validate(self):
        if type(self.seed) is not int or not 0<=self.seed<2**63:
            raise ValueError('saved RNA-independent direction seed')
        for name,cap in (('maximum_directions',64),('maximum_subset_candidates',65536),('native_initialization_gene_block',65536)):
            value=getattr(self,name)
            if type(value) is not int or not 1<=value<=cap:
                raise ValueError('finite positive cap '+name)


def fixed_direction_bank(auxiliary,spec=DirectionSpec()):
    """All informative singletons/pairs, then saved hash-ranked proper subsets.

    Only ordered auxiliary gene IDs/seed are accepted, never counts/H/latents.
    One direction is reused for orders1,2,3; budget64 is DIRECTIONS, not192
    separately selected outcomes. Empty/full subsets are omitted as constants.
    """
    spec.validate()
    auxiliary=tuple(auxiliary)
    if len(auxiliary)<2 or len(set(auxiliary))!=len(auxiliary) or any(not isinstance(g,str) or not g for g in auxiliary):
        raise ValueError('fixed ordered distinct auxiliary genes')
    A=len(auxiliary)
    if A>16 or 2**A-2>spec.maximum_subset_candidates:
        raise ValueError('finite proper-subset enumeration cap exceeded')
    mandatory=[tuple(ix) for degree in (1,2) if degree<A for ix in itertools.combinations(range(A),degree)]
    if len(mandatory)>spec.maximum_directions:
        raise ValueError('direction budget must retain EVERY informative singleton/pair')
    candidates=[]
    for degree in range(3,A):
        for indices in itertools.combinations(range(A),degree):
            key=repr((spec.seed,auxiliary,indices)).encode()
            candidates.append((hashlib.sha256(key).digest(),indices))
    chosen=mandatory+[row[1] for row in sorted(candidates)[:spec.maximum_directions-len(mandatory)]]
    probes=[dict(order=order,direction=j,indices=list(indices)) for order in (1,2,3) for j,indices in enumerate(chosen)]
    return dict(schema='d405.conditional_binary_directions.v039',auxiliary=list(auxiliary),seed=spec.seed,
                directions=[list(ix) for ix in chosen],orders=[1,2,3],probes=probes,
                specification=asdict(spec),selection='RNA-independent complete singleton/pair plus hash-ranked proper subsets')


def falling_ratio(subset,total,order):
    """(subset)_r/(total)_r, using stable factors, never cubic subtraction."""
    if (type(order) is not int or order not in (1,2,3) or not isinstance(subset,torch.Tensor)
            or not isinstance(total,torch.Tensor) or subset.dtype!=torch.float64 or total.dtype!=torch.float64
            or subset.device.type!='cpu' or total.device.type!='cpu' or subset.shape!=total.shape):
        raise ValueError('CPU64 matching counts and order1/2/3')
    if (not bool(torch.isfinite(subset).all()) or not bool(torch.isfinite(total).all())
            or not bool(((subset>=0)&(subset<=total)&(total>=order)&(total<=2**53-1)).all())
            or not bool((subset==subset.floor()).all()) or not bool((total==total.floor()).all())):
        raise ValueError('exact finite nonnegative counts, valid order and total<=2^53-1')
    output=torch.zeros_like(subset)
    valid=subset>=order
    value=torch.ones_like(subset[valid])
    for k in range(order):
        value=value*((subset[valid]-k)/(total[valid]-k))
    output[valid]=value
    return output


def conditional_targets(field,bank):
    """Full fixed auxiliary mask and N>=r; missing slots remain NaN/false."""
    field.validate()
    ix=[field.panel.index(g) for g in bank['auxiliary']]
    complete=field.observed[:,ix].all(1)
    # No arithmetic at partial/missing rows, including nonfinite sentinels.
    y=field.counts[:,ix][complete]
    total=y.sum(1)
    if not bool(torch.isfinite(total).all()) or not bool((total<=2**53-1).all()):
        raise ValueError('finite exactly representable auxiliary totals')
    rows=torch.nonzero(complete,as_tuple=False).flatten()
    targets=torch.full((len(field.counts),len(bank['probes'])),float('nan'),dtype=torch.float64)
    observed=torch.zeros_like(targets,dtype=torch.bool)
    for p,probe in enumerate(bank['probes']):
        order=probe['order'];valid=total>=order
        subset=y[valid][:,probe['indices']].sum(1)
        targets[rows[valid],p]=falling_ratio(subset,total[valid],order)
        observed[rows[valid],p]=True
    return targets,observed


def make_weighting(fields,contract,bank,spec=WeightingSpec()):
    fields=tuple(fields);contract.validate(fields);spec.validate()
    if not set(bank['auxiliary']).issubset(contract.panel):
        raise ValueError('same fitting-selected auxiliary block must belong to full panel')
    targets={t.h.field_id:conditional_targets(t,bank) for t in fields}
    blocks={}
    for source in sorted(contract.fitting_sources):
        blocks[source]=[]
        for order in bank['orders']:
            indices=[j for j,p in enumerate(bank['probes']) if p['order']==order]
            values=torch.cat([targets[t.h.field_id][0][:,indices] for t in fields if t.source_id==source])
            mask=torch.cat([targets[t.h.field_id][1][:,indices] for t in fields if t.source_id==source])
            omega,report=precision_from_targets(values,mask,spec)
            blocks[source].append(dict(order=order,indices=indices,omega=omega,report=report))
    return dict(schema='d405.conditional_moment_precision.v039',bank=copy.deepcopy(bank),source_blocks=blocks,
                orders=bank['orders'],weighting_spec=asdict(spec)),targets


@torch.no_grad()
def native_initial_means(fields,contract,gene_block=256):
    """Original source-entry risk optimal constants, with bounded G-block work."""
    contract.validate(fields)
    sources,_,entries=denominators(fields)
    result=torch.empty(len(contract.panel),dtype=torch.float64)
    for begin in range(0,len(result),gene_block):
        stop=min(begin+gene_block,len(result))
        numerator=torch.zeros(stop-begin,dtype=torch.float64);denominator=numerator.clone()
        for t in fields:
            y=t.counts[:,begin:stop];mask=t.observed[:,begin:stop]
            present=torch.zeros_like(y);present[mask]=y[mask]
            coefficient=1./(len(sources)*entries[t.source_id])
            numerator+=coefficient*present.sum(0)
            denominator+=coefficient*mask.sum(0)
        if not bool((denominator>0).all()):
            raise ValueError('reported native gene has no observed fitting entries')
        result[begin:stop]=numerator/denominator
    return result


def full_objective(model,teacher,fields,targets,weighting,spec,components=False):
    """All-panel native risk plus masked source/order fixed-precision moments."""
    sources,vectors,entries=denominators(fields)
    if tuple(sources)!=tuple(teacher.sources) or set(weighting['source_blocks'])!=set(sources):
        raise ValueError('actual fitting patient/source maps differ')
    native=model.A.new_zeros(());moment=native.clone()
    for t in fields:
        f=model.gate_logprob(t.h).exp()
        prediction=f@model.A.T
        native+=((prediction[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*entries[t.source_id])
        teacher_prediction=teacher(f,t.source_id)
        values,mask=targets[t.h.field_id]
        for block in weighting['source_blocks'][t.source_id]:
            ix=block['indices'];present=mask[:,ix]
            pred=teacher_prediction[:,ix];target=values[:,ix]
            residual=torch.zeros_like(pred);residual[present]=pred[present]-target[present]
            moment+=((residual@block['omega'])*residual).sum()/(len(sources)*len(weighting['orders'])*vectors[t.source_id]*len(ix))
    penalty=F.predictor_penalty(model,spec)+spec.private_penalty*(teacher.C**2).mean()
    value=native+spec.pgf_weight*moment+penalty
    if components:
        return value,dict(native_risk=float(native.detach()),conditional_moment_loss=float(moment.detach()),
                          penalty=float(penalty.detach()),native_A_penalty=S.effective_A_penalty(spec,len(model.panel)),
                          encoder_penalty=S.effective_encoder_penalty(spec))
    return value


def _warm_signature(warm):
    return H.plain_hash(dict(state=F._state_signature(warm['prediction_state']),bank=warm['bank'],
        partition=warm['partition'],signatures=warm['training_signatures'],fit_spec=warm['initializer_spec'],
        sources=warm['sources'],C={k:H.tensor_hash(v) for k,v in warm['C_training_only'].items()}))


def make_warm_start(fields,contract,shared,auxiliary,*,config=None,spec=None,direction_spec=DirectionSpec()):
    """Actual identity-moment initializer_steps, full197 front and native solver."""
    fields=tuple(fields);spec=spec or S.FullFitSpec(native_solver='batched');spec.validate()
    direction_spec.validate()
    bank=fixed_direction_bank(auxiliary,direction_spec)
    if not set(auxiliary).issubset(contract.panel):
        raise ValueError('fixed auxiliary block must be inside original full panel')
    front=F._clone_front(shared,fields,contract)
    config=config or ModelConfig(K=front.full_config.representation)
    config.validate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed);model=H.FullPGFPredictor(config,contract.panel,front)
    with torch.no_grad():
        means=native_initial_means(fields,contract,direction_spec.native_initialization_gene_block)
        model.A.copy_(means[:,None].expand_as(model.A).clamp(0.,config.A_upper))
    sources=tuple(sorted(contract.fitting_sources))
    teacher=PrivatePGFTeacher(sources,len(bank['probes']),config.K,spec.seed+1)
    weighting,targets=make_weighting(fields,contract,bank,WeightingSpec(mode='identity'))
    signatures=[F.training_signature(t) for t in fields]
    objective=lambda:full_objective(model,teacher,fields,targets,weighting,spec)
    initial=float(objective().detach());events=[]
    def project():
        model.project_();teacher.project_()
    for step in range(spec.initializer_steps):
        events.append(dict(initializer_iteration=step,**F._gradient_step(tuple(model.parameters())+tuple(teacher.parameters()),objective,project,spec)))
    with model.fixed_H_cache(fields):
        head=F.update_A_nnls(model,fields,spec,objective)
    final=float(objective().detach())
    if signatures!=[F.training_signature(t) for t in fields]:
        raise RuntimeError('raw/count input mutated during conditional warm')
    report=dict(initial_objective=initial,final_objective=final,initializer_steps=spec.initializer_steps,
                events=events,native_head=head,frontend_work=copy.deepcopy(front.work),
                teaching='conditional moment RNA warm; later beta0 is WARMSTART_ONLY_TEACHING',
                auxiliary=list(auxiliary),directions=len(bank['directions']),targets=len(bank['probes']))
    ancestry=F._ancestry(shared,fields,contract,spec,'generic_full197_conditional_moment_initializer')
    ancestry.update(auxiliary_selection=list(auxiliary),direction_bank_sha256=H.plain_hash(bank),initialization=copy.deepcopy(report))
    warm=dict(schema='d405.full197.conditional_moment.warm.v039',prediction_state=H.prediction_state(model,ancestry),
              partition=asdict(contract),training_signatures=signatures,initializer_spec=asdict(spec),bank=bank,
              sources=list(sources),C_training_only={k:v.detach().clone() for k,v in teacher.state_dict().items()},report=report)
    warm['signature']=_warm_signature(warm)
    return warm


def restore_warm(warm,fields,contract):
    contract.validate(fields)
    if (warm.get('schema')!='d405.full197.conditional_moment.warm.v039' or warm['partition']!=asdict(contract)
            or warm['training_signatures']!=[F.training_signature(t) for t in fields]
            or warm['signature']!=_warm_signature(warm)
            or warm['bank']!=fixed_direction_bank(warm['bank']['auxiliary'],DirectionSpec(**warm['bank']['specification']))
            or tuple(warm['sources'])!=tuple(sorted(contract.fitting_sources))):
        raise ValueError('strict conditional warm/raw/count/bank/source identity mismatch')
    model=H.predictor_from_state(warm['prediction_state'])
    teacher=PrivatePGFTeacher(tuple(warm['sources']),len(warm['bank']['probes']),model.config.K,0)
    teacher.load_state_dict(copy.deepcopy(warm['C_training_only']),strict=True)
    if not bool(torch.isfinite(teacher.C).all()) or not bool(((teacher.C>=0)&(teacher.C<=1)).all()):
        raise ValueError('fixed bounded conditional moment C head')
    return model,teacher,copy.deepcopy(warm['bank'])


def fit_conditional_moment(fields,contract,*,shared=None,auxiliary=None,warm=None,config=None,
                           spec=None,direction_spec=DirectionSpec(),weighting_spec=WeightingSpec()):
    """Complete warm -> fixed target precision -> native/H/C finite continuation.

    Same identity warm bundle can be passed to full/diagonal/identity controls.
    Common scalar/programme independence and full-A observation are assumptions;
    this reference neither fixes MNAR/gene-private capture nor identifies states.
    """
    fields=tuple(fields)
    if warm is None:
        if shared is None or auxiliary is None:
            raise ValueError('same full frontend/selected auxiliary block or existing warm required')
        warm=make_warm_start(fields,contract,shared,auxiliary,config=config,spec=spec,direction_spec=direction_spec)
    spec=spec or S.FullFitSpec(**warm['initializer_spec']);spec.validate();weighting_spec.validate()
    model,teacher,bank=restore_warm(warm,fields,contract)
    if config is not None and asdict(config)!=asdict(model.config):
        raise ValueError('native architecture differs from shared conditional warm')
    if auxiliary is not None and list(auxiliary)!=bank['auxiliary']:
        raise ValueError('same auxiliary selection required')
    front=model.encoder
    front.work=dict(raw_batches=0,tail_role_rows=0,current_front_forwards=0,functional_tail_state_copy_bytes=0,tail_input_transfer_bytes=0)
    weighting,targets=make_weighting(fields,contract,bank,weighting_spec)
    objective=lambda:full_objective(model,teacher,fields,targets,weighting,spec)
    initial=float(objective().detach());events=[]
    def project():
        model.project_();teacher.project_()
    for outer in range(spec.outer_steps):
        before=float(objective().detach())
        previous={k:v.detach().clone() for k,v in model.state_dict().items()};oldC=teacher.C.detach().clone()
        steps=[F._gradient_step(tuple(model.parameters())+tuple(teacher.parameters()),objective,project,spec) for _ in range(spec.inner_steps)]
        with model.fixed_H_cache(fields):
            head=F.update_A_nnls(model,fields,spec,objective)
        proposed=float(objective().detach());accepted=math.isfinite(proposed) and proposed<=before
        if not accepted:
            model.load_state_dict(previous,strict=True)
            with torch.no_grad():teacher.C.copy_(oldC)
        events.append(dict(outer=outer,before=before,after=proposed if accepted else before,
                           proposed=proposed if math.isfinite(proposed) else None,accepted=accepted,joint_steps=steps,native_head=head))
    final,parts=full_objective(model,teacher,fields,targets,weighting,spec,components=True)
    if warm['training_signatures']!=[F.training_signature(t) for t in fields]:
        raise RuntimeError('conditional continuation raw/count ancestors mutated')
    ancestry=copy.deepcopy(warm['prediction_state']['ancestry'])
    ancestry.update(fit_spec=asdict(spec),warm_signature=warm['signature'],
                    teaching_scope='WARMSTART_ONLY_TEACHING' if not spec.pgf_weight else 'CONDITIONAL_MOMENT_TEACHING')
    return dict(prediction_state=H.prediction_state(model,ancestry),report=dict(initial_objective=initial,
        final_objective=float(final.detach()),components=parts,events=events,initializer=copy.deepcopy(warm['report']),
        frontend_work=copy.deepcopy(front.work),teaching_scope=ancestry['teaching_scope'],
        targets_eligibility='full fixed auxiliary observed,N>=order;N0 excluded, observed zeros retained',
        private_training_state=dict(weighting=weighting,C={k:v.detach().clone() for k,v in teacher.state_dict().items()}),
        scientific_status='UNSELECTED generic reference; no programme geometry or efficacy claim'))


def fit_full(fields,contract,**kwargs):
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='full')
    return fit_conditional_moment(fields,contract,**kwargs)


def fit_diagonal(fields,contract,**kwargs):
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='diagonal')
    return fit_conditional_moment(fields,contract,**kwargs)


def fit_identity(fields,contract,**kwargs):
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='identity')
    return fit_conditional_moment(fields,contract,**kwargs)
