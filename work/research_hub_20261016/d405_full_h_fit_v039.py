"""Complete explicit full197 frontend -> Walsh or distinct native/PGF fit APIs.

No fitting/data/weights execute on import. Caller supplies admitted full raw
fields and original14 tensors. Source-equal objectives reuse frozen bodies.
"""
from dataclasses import asdict, dataclass
import copy
import hashlib
import math
import torch

from work.research_hub_20261016.d405_full_h_v039 import (
    FullHField, FullHConfig, FullHEncoder, FullWalshPredictor, FullPGFPredictor,
    prediction_state, predictor_from_state, plain_hash, tensor_hash,
)
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig
from work.research_hub_20261016.d405_overlap_fit_v039 import (
    OverlapFitSpec, full_objective as legacy_walsh_objective, exact_posteriors, native_gn_blocks as legacy_B_GN, conditional_logjoint,
    denominators as walsh_denominators, parameter_penalty as legacy_walsh_penalty,
)
from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
from work.research_hub_20261016.d405_joint_teacher_fit import (
    PartitionContract, FitSpec, PrivatePGFTeacher,
    equal_source_gene_mean, update_A_nnls as legacy_A_nnls, native_risk, predictor_penalty as legacy_predictor_penalty,
    probe_targets, pgf_composite as legacy_pgf_composite,
)
from work.research_hub_20261016.d405_pgf_gmm_v039 import WeightingSpec, make_weighting, weighted_composite as legacy_weighted_composite
from work.research_hub_20261016.d405_overlap_initialization_v039 import (
    SpectralSpec, factorial_row, saved_contractions, recover_spectral, reconstruct_cube,
)
from work.research_hub_20261016.d405_full_native_solver_v039 import (
    FullFitSpec, FullWalshFitSpec, bounded_probe_bank, effective_A_penalty,
    effective_encoder_penalty, scaled_walsh_spec, native_B_batched, update_A_batched,
)


def _pgf_spec(value):
    return FullFitSpec(**value) if set(value)-set(FitSpec.__dataclass_fields__) else FitSpec(**value)


def _walsh_spec(value):
    return FullWalshFitSpec(**value) if set(value)-set(OverlapFitSpec.__dataclass_fields__) else OverlapFitSpec(**value)


def fixed_probe_bank(panel,spec):
    return bounded_probe_bank(panel,spec)


def predictor_penalty(model,spec):
    # Exact legacy value/path if no new independent ridge is requested.
    if (getattr(spec,'native_A_penalty',None) is None and getattr(spec,'encoder_penalty',None) is None
            and getattr(spec,'native_A_normalization','none')=='none'):
        return legacy_predictor_penalty(model,spec)
    lam_A=effective_A_penalty(spec,len(model.panel));lam_H=effective_encoder_penalty(spec)
    return lam_A*model.A.square().sum()+lam_H*sum(p.to(torch.float64).square().sum()
        for name,p in model.named_parameters() if name!='A')


def _legacy_head_metric(spec):
    return (getattr(spec,'native_A_penalty',None) is None and getattr(spec,'encoder_penalty',None) is None
            and getattr(spec,'native_A_normalization','none')=='none')


def pgf_composite(model,teacher,fields,targets,spec):
    if _legacy_head_metric(spec):return legacy_pgf_composite(model,teacher,fields,targets,spec)
    from dataclasses import replace
    # Construct data/private loss with ZERO old predictor ridge, then add the
    # actual independent H/A penalties. No subtractive gradient cancellation.
    return legacy_pgf_composite(model,teacher,fields,targets,replace(spec,predictor_penalty=0.))+predictor_penalty(model,spec)


def weighted_composite(model,teacher,fields,targets,weighting,spec,components=False):
    if _legacy_head_metric(spec):return legacy_weighted_composite(model,teacher,fields,targets,weighting,spec,components=components)
    from dataclasses import replace
    value,parts=legacy_weighted_composite(model,teacher,fields,targets,weighting,replace(spec,predictor_penalty=0.),components=True)
    penalty=predictor_penalty(model,spec);value=value+penalty
    parts['penalty']+=float(penalty.detach())
    parts['effective_A_penalty']=effective_A_penalty(spec,len(model.panel))
    parts['effective_encoder_penalty']=effective_encoder_penalty(spec)
    return (value,parts) if components else value


def parameter_penalty(model,spec):
    return legacy_walsh_penalty(model,scaled_walsh_spec(spec,len(model.panel)))


def full_objective(model,fields,spec,posterior=None,components=False):
    return legacy_walsh_objective(model,fields,scaled_walsh_spec(spec,len(model.panel)),posterior,components)


def native_gn_blocks(model,fields,spec):
    if getattr(spec,'native_solver','legacy')=='batched':
        return [native_B_batched(model,fields,spec,lambda:full_objective(model,fields,spec))]
    return legacy_B_GN(model,fields,scaled_walsh_spec(spec,len(model.panel)))


def update_A_nnls(model,fields,spec,objective):
    if getattr(spec,'native_solver','legacy')=='batched':
        return update_A_batched(model,fields,spec,objective)
    from dataclasses import replace
    return legacy_A_nnls(model,fields,replace(spec,predictor_penalty=effective_A_penalty(spec,len(model.panel))),objective)


@dataclass(frozen=True)
class FullTrainingField:
    h: FullHField
    source_id: str
    panel: tuple[str, ...]
    counts: torch.Tensor
    observed: torch.Tensor
    count_ancestry: dict

    def validate(self):
        if type(self.h) is not FullHField:
            raise ValueError('full raw H field, never pooled TrainingField')
        self.h.validate()
        if self.h.provider.material_scope == 'EXACT_RETAINED_F_PREFIX':
            expected_source = 'HER2ST_2021_'+self.h.provider.ancestry['case_id'][0]
            if self.source_id != expected_source:
                raise ValueError('actual F patient isolation key differs; catalogue ID cannot replace patient')
        if (not isinstance(self.source_id, str) or not self.source_id or not self.panel
                or any(not isinstance(g, str) or not g for g in self.panel)
                or len(set(self.panel)) != len(self.panel) or not self.count_ancestry):
            raise ValueError('explicit independent-source/panel/count provenance')
        shape = (len(self.h.support_ids), len(self.panel))
        if (self.counts.dtype != torch.float64 or self.counts.device.type != 'cpu' or self.counts.shape != shape
                or self.counts.requires_grad or self.observed.dtype != torch.bool or self.observed.device.type != 'cpu' or self.observed.shape != shape):
            raise ValueError('fixed CPU64 counts/bool masks over ALL full-H supports')
        y = self.counts[self.observed]
        if not bool(torch.isfinite(y).all()) or not bool((y >= 0).all()) or not bool((y == y.floor()).all()):
            raise ValueError('observed native nonnegative integer counts; zeros observed')

    @classmethod
    def align_counts(cls, h, source_id, panel, count_support_ids, count_panel, values, observed, count_ancestry):
        """Exact keyed left join; all raw H nodes retained and no missing->zero."""
        h.validate()
        if (len(set(count_support_ids)) != len(count_support_ids) or len(set(count_panel)) != len(count_panel)
                or not set(count_support_ids).issubset(h.support_ids)
                or values.dtype != torch.float64 or values.device.type != 'cpu'
                or values.shape != (len(count_support_ids), len(count_panel))
                or observed.dtype != torch.bool or observed.device.type != 'cpu' or observed.shape != values.shape):
            raise ValueError('unique actual count keys and CPU64/bool matrix')
        rows, genes = {s:i for i,s in enumerate(count_support_ids)}, {g:i for i,g in enumerate(count_panel)}
        y = torch.full((len(h.support_ids), len(panel)), float('nan'), dtype=torch.float64)
        mask = torch.zeros_like(y, dtype=torch.bool)
        for i, key in enumerate(h.support_ids):
            if key not in rows:
                continue
            for j, gene in enumerate(panel):
                if gene in genes and bool(observed[rows[key], genes[gene]]):
                    y[i,j] = values[rows[key], genes[gene]]
                    mask[i,j] = True
        result = cls(h, source_id, tuple(panel), y, mask, copy.deepcopy(count_ancestry))
        result.validate()
        return result


@dataclass(frozen=True)
class FullPartitionContract(PartitionContract):
    """Full raw-input partition, no static descriptor feature facade."""
    def validate(self, fields):
        fields = tuple(fields)
        if not fields or not self.grouping_provenance or not self.panel or not self.feature_identity:
            raise ValueError('explicit full raw fitting partition')
        if any(not isinstance(s, str) or not s for s in self.fitting_sources+self.excluded_sources):
            raise ValueError('explicit nonempty patient isolation keys')
        if (len(set(self.panel)) != len(self.panel) or len(set(self.fitting_sources)) != len(self.fitting_sources)
                or set(self.fitting_sources) & set(self.excluded_sources)
                or {t.source_id for t in fields} != set(self.fitting_sources)
                or len({t.h.field_id for t in fields}) != len(fields)):
            raise ValueError('unique full field/patient keys and fitting/excluded isolation')
        for t in fields:
            if type(t) is not FullTrainingField:
                raise ValueError('FullTrainingField only')
            t.validate()
            if t.panel != self.panel:
                raise ValueError('full original ordered panel differs')
        for s in self.fitting_sources:
            if sum(int(t.observed.sum()) for t in fields if t.source_id == s) <= 0:
                raise ValueError('each independent fitting source needs observed entries')
        for g in range(len(self.panel)):
            if not any(bool(t.observed[:, g].any()) for t in fields):
                raise ValueError('reported gene has no fitting measurements')
        recipes = {plain_hash(t.h.provider.recipe) for t in fields}
        if len(recipes) != 1:
            raise ValueError('incompatible actual full-prefix recipes')
        if self.feature_identity != 'full197:'+next(iter(recipes)):
            raise ValueError('contract feature_identity must bind actual full raw recipe')


def training_signature(t):
    t.validate()
    return plain_hash(dict(raw_full_H=t.h.signature(), source=t.source_id, panel=list(t.panel),
                           observed=tensor_hash(t.observed), observed_values=tensor_hash(t.counts[t.observed]),
                           count_ancestry=t.count_ancestry))


def front_signature(front):
    return plain_hash(dict(config=asdict(front.full_config), origin=front.origin.to_dict(),
        raw_recipe_hash=front.raw_recipe_hash, scaler_fields=list(front.scaler_fitting_fields),
        original_state={k:tensor_hash(v) for k,v in front.original_state.items()},
        tensors={k:tensor_hash(v) for k,v in front.state_dict().items()}))


def make_shared_front(fields, contract, original_tail_state, original_provenance, *, config=None, seed=405):
    """Explicitly invoked initial-original-tail H-only normalization, then clone.

    This traverses fitting full raw H when called. It is not executed by source
    authoring and does not accept a held field or a precomputed pooled scaler.
    """
    fields = tuple(fields)
    contract.validate(fields)
    config = config or FullHConfig()
    config.validate()
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('finite shared frontend seed')
    signatures = [training_signature(t) for t in fields]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        front = FullHEncoder(config, original_tail_state, original_provenance)
        front.fit_normalization(fields)
        front.project_()
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('full initial normalization ancestors changed')
    return dict(front=front, partition=asdict(contract), signatures=signatures, seed=seed,
                initial_front_signature=front_signature(front),
                interpretation='initial-original-tail full2312 source-equal H-only normalization; common clone for every arm',
                initial_work=copy.deepcopy(front.work))


def _clone_front(shared, fields, contract):
    contract.validate(fields)
    if (shared['partition'] != asdict(contract) or shared['signatures'] != [training_signature(t) for t in fields]
            or shared['initial_front_signature'] != front_signature(shared['front'])):
        raise ValueError('full shared frontend fitting/RNA/raw ancestor mismatch')
    front = copy.deepcopy(shared['front'])
    front.work = dict(raw_batches=0, tail_role_rows=0, current_front_forwards=0,
                      functional_tail_state_copy_bytes=0, tail_input_transfer_bytes=0)
    return front


def _gradient_step(parameters, objective, project, spec):
    params = tuple(p for p in parameters if p.requires_grad)
    value = objective()
    before = float(value.detach())
    if not math.isfinite(before):
        raise FloatingPointError('nonfinite accepted full-input incumbent')
    gradients = torch.autograd.grad(value, params, allow_unused=True)
    old = [p.detach().clone() for p in params]
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):
        return dict(accepted=False, before=before, after=before, reason='nonfinite_full_front_gradient', trials=[])
    norm = math.sqrt(sum(float(g.to(torch.float64).square().sum()) for g in gradients if g is not None))
    if not math.isfinite(norm):
        return dict(accepted=False, before=before, after=before, reason='nonfinite_full_front_gradient_norm', trials=[])
    factor = min(1., spec.gradient_cap/max(norm, 1e-300)) if hasattr(spec, 'gradient_cap') else 1.
    trials = []
    for backtrack in range(spec.backtracks):
        step = spec.initial_step*(.5**backtrack)
        with torch.no_grad():
            for p, x, gradient in zip(params, old, gradients):
                p.copy_(x if gradient is None else x-step*factor*gradient)
            project()
            actual = float(objective())
        changed = any(not torch.equal(p.detach(), x) for p, x in zip(params, old))
        trials.append(dict(step=step, objective=actual if math.isfinite(actual) else None))
        if math.isfinite(actual) and actual <= before and changed:
            return dict(accepted=True, before=before, after=actual, trials=trials, gradient_norm=norm, gradient_factor=factor)
    with torch.no_grad():
        for p, x in zip(params, old):
            p.copy_(x)
    return dict(accepted=False, before=before, after=before, trials=trials, gradient_norm=norm, gradient_factor=factor, reason='finite_full_front_line_search_stalled')


def _ancestry(shared, fields, contract, spec, kind):
    return dict(kind=kind, partition=asdict(contract), fit_spec=asdict(spec),
                shared_front_seed=shared['seed'], shared_initial_work=shared['initial_work'],
                initial_full_front_signature=shared['initial_front_signature'],
                raw_full_training_signatures=[training_signature(t) for t in fields],
                field_ids=[t.h.field_id for t in fields],
                input_contract='full197 local+context shared ORIGINAL tail before pooling/scaling; no pooled fallback',
                scientific_status='UNSELECTED and gain UNMEASURED; no resource qualification')


def _full_moments(fields, contract, auxiliary, spectral_spec, contractions=None):
    """Typed full-H accumulator; pure existing factorial/recovery algebra reused.

    Legacy factorial_moments itself invokes a pooled .features signature and
    cannot represent FullHField. This wrapper keeps the SAME rows/weights and
    calls its exact factorial_row; no descriptor facade or module monkeypatch.
    """
    contract.validate(fields)
    A = len(auxiliary)
    eta = saved_contractions(A, spectral_spec) if contractions is None else contractions.detach().clone()
    if eta.dtype != torch.float64 or eta.ndim != 2 or eta.shape[1] != A or not 1 <= len(eta) <= 64 or not bool(torch.isfinite(eta).all()):
        raise ValueError('finite declared float64 moment contractions')
    ix = [contract.panel.index(g) for g in auxiliary]
    sources = sorted(contract.fitting_sources)
    sums = {s:[torch.zeros(A,dtype=torch.float64),torch.zeros(A,A,dtype=torch.float64),torch.zeros(len(eta),A,A,dtype=torch.float64)] for s in sources}
    counts, complete = dict.fromkeys(sources,0), dict.fromkeys(sources,0)
    for t in fields:
        y = t.counts[:,ix][t.observed[:,ix].all(1)]
        complete[t.source_id] += len(y)
        for row in y[y.sum(1)>=3]:
            for dest,value in zip(sums[t.source_id],factorial_row(row,eta)):
                dest.add_(value)
            counts[t.source_id] += 1
    active = [s for s in sources if counts[s]]
    orders = [torch.zeros_like(x) for x in sums[sources[0]]]
    for s in active:
        for dest,value in zip(orders,sums[s]):
            dest.add_(value/(len(active)*counts[s]))
    return dict(M1=orders[0],M2=orders[1],M3=orders[2],contractions=eta,
        metadata=dict(active_sources=active,eligible_rows=sum(counts.values()),eligible_N3_by_source=counts,
                      complete_A_by_source=complete,zero_eligible_sources=[s for s in sources if not counts[s]],
                      signatures=[training_signature(t) for t in fields],
                      weighting='same fullA/N>=3 rows all orders, source-equal ACTIVE source row means'))


def _state_signature(state):
    return plain_hash(dict(metadata={k:v for k,v in state.items() if k not in ('predictor_tensors','original_tail_tensors')},
        original={k:tensor_hash(v) for k,v in state['original_tail_tensors'].items()},
        tensors={k:tensor_hash(v) for k,v in state['predictor_tensors'].items()}))


def make_full_walsh_warm(fields, contract, shared, auxiliary, *, config=None, spec=None,
                         spectral_spec=None, contractions=None, assignment_index=0, init_policy='spectral'):
    from dataclasses import replace
    fields = tuple(fields)
    config = config or OverlapConfig(representation=shared['front'].full_config.representation)
    spec = spec or FullWalshFitSpec()
    spectral_spec = spectral_spec or SpectralSpec()
    config.validate(); spec.validate()
    spectral_spec.validate()
    if init_policy not in ('spectral','native_first_moment_seed'):
        raise ValueError('explicit complete spectral or clean native first-moment seed policy')
    front = _clone_front(shared, fields, contract)
    signatures = [training_signature(t) for t in fields]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        model = FullWalshPredictor(replace(config,free_flat=False), contract.panel, auxiliary, front)
        with torch.no_grad():
            for head in (model.node_head, model.edge_head):
                if head is not None:
                    head.weight.normal_(0., spec.initialization_scale); head.bias.zero_()
            model.U.normal_(0., spec.initialization_scale)
            model.W.normal_(0., spec.initialization_scale)
            eligible = [t.counts[:, list(model.A)][t.observed[:, list(model.A)].all(1)] for t in fields]
            y = torch.cat(eligible)
            totals = y.sum(1)
            mass = y.sum(0).clamp_min(spec.initialization_floor) if len(y) else model.v.new_ones(len(model.A))
            model.v.copy_(mass[1:].log()-mass[0].log())
            mean_total = float(totals.mean()) if len(totals) else spec.fallback_total
            fraction = min(max((mean_total-config.total_lower)/(config.total_upper-config.total_lower), 1e-6), 1-1e-6)
            model.total_head.weight.zero_(); model.total_head.bias.fill_(math.log(fraction/(1-fraction)))
            for j, g in enumerate(model.B):
                values = torch.cat([t.counts[:, g][t.observed[:, g]] for t in fields])
                model.b[j] = values.mean().clamp_min(spec.initialization_floor).log()
            model.project_()
    report = dict(status='SEEDED_FALLBACK', reason=None, spectral_spec=asdict(spectral_spec),init_policy=init_policy,
                  warm_events=[], actual_h_steps=0, actual_B_passes=0, actual_total_steps=0,
                  RNA_consumption='fitting-only factorial moments, completeA conditional warm, observed nativeB/total; no oracle',
                  alpha0_semantics='any moment/H warm ancestry remains auxiliary teaching even if later alpha0')
    if init_policy=='native_first_moment_seed':
        if contractions is not None or assignment_index!=0:
            raise ValueError('clean native-first seed has no spectral contraction/assignment selection')
        report.update(status='NATIVE_FIRST_MOMENT_SEED',reason='explicit clean policy, not spectral failure',
            RNA_consumption='native first moments only for A composition/total and B rates; no factorial or H conditional teacher warm',
            alpha0_semantics='CLEAN_NATIVE_NO_CONDITIONAL_OR_SPECTRAL_TEACHING')
    elif config.programmes>3 or len(auxiliary)<2**config.programmes or len(auxiliary)>spectral_spec.auxiliary_cap:
        report['reason']='spectral_P_rank_or_auxiliary_cap_unsupported'
    else:
        moments=_full_moments(fields,contract,auxiliary,spectral_spec,contractions)
        recovered=recover_spectral(moments,2**config.programmes,spectral_spec)
        report['moments_metadata']=moments['metadata']
        report['saved_contractions']=moments['contractions'].tolist()
        report['spectral']={k:v for k,v in recovered.items() if k not in ('pi','weights','whitening')}
        if not recovered['admitted']:
            report['reason']=recovered['reason']
        else:
            cube=reconstruct_cube(recovered['pi'],config.programmes,config.auxiliary_bound,spectral_spec)
            report['cube']={k:v for k,v in cube.items() if k!='ties'}
            if not cube['admitted']:
                report['reason']=cube['reason']
            else:
                if type(assignment_index) is not int or not 0<=assignment_index<len(cube['ties']):
                    raise ValueError('retained gauge-distinct full cube assignment index')
                chosen=cube['ties'][assignment_index]
                with torch.no_grad():
                    model.v.copy_(chosen['v']); model.U.copy_(chosen['U'])
                    for head in (model.node_head,model.edge_head):
                        if head is not None: head.weight.zero_(); head.bias.zero_()
                    model.project_()
                report.update(status='SPECTRAL_CUBE_ADMITTED',reason='admitted',assignment_index=assignment_index,
                    assignment=list(chosen['assignment']),spin_projection_displacement=chosen['projection_displacement'],
                    functional_projection_displacement=chosen['functional_projection_displacement'])
                def h_objective():
                    sources,_,complete=walsh_denominators(model,fields)
                    loss=model.v.new_zeros(())
                    for t in fields:
                        if complete[t.source_id]:
                            loss-=torch.logsumexp(conditional_logjoint(model,t),1).sum()/(len(sources)*complete[t.source_id])
                    return loss+parameter_penalty(model,spec)
                params=tuple(model.encoder.parameters())+tuple(model.node_head.parameters())+(tuple(model.edge_head.parameters()) if model.edge_head is not None else ())
                for step in range(spectral_spec.h_steps if spec.alpha else 0):
                    report['warm_events'].append(dict(phase='full_H_conditional_U_fixed',phase_iteration=step,
                        **_gradient_step(params,h_objective,model.project_,spec)))
                    report['actual_h_steps']+=1
                native_spec=replace(spec,alpha=0.)
                for step in range(spectral_spec.b_steps if model.B else 0):
                    with model.fixed_H_cache(fields):
                        report['warm_events'].extend(dict(warm_stage='full_B_GN',phase_iteration=step,**e)
                            for e in native_gn_blocks(model,fields,native_spec))
                    report['actual_B_passes']+=1
                for step in range(spectral_spec.total_steps):
                    # Total changes d: NEVER enter a fixed_H_cache here.
                    objective=lambda:full_objective(model,fields,native_spec)
                    report['warm_events'].append(dict(phase='full_total_native',phase_iteration=step,
                        **_gradient_step(model.total_head.parameters(),objective,model.project_,spec)))
                    report['actual_total_steps']+=1
    if signatures!=[training_signature(t) for t in fields]:
        raise RuntimeError('full spectral/warm ancestors changed')
    ancestry=_ancestry(shared,fields,contract,spec,'full197_Walsh_initializer')
    ancestry['initialization_report']=report
    state=prediction_state(model,ancestry)
    warm=dict(schema='d405.full197.walsh.warm.v039',prediction_state=state,partition=asdict(contract),
              training_signatures=signatures,initializer_spec=asdict(spec),initialization_report=report,
              initial_front_signature=shared['initial_front_signature'],frontend_work=copy.deepcopy(front.work))
    warm['state_signature']=_state_signature(state)
    return paired_full_flat_warm(warm,flat_prior=config.flat_prior) if config.free_flat else warm


def paired_full_flat_warm(warm, *, flat_prior=True):
    from dataclasses import replace
    if warm.get('schema')!='d405.full197.walsh.warm.v039' or _state_signature(warm['prediction_state'])!=warm['state_signature']:
        raise ValueError('unchanged complete full Walsh warm state required')
    model=predictor_from_state(warm['prediction_state'])
    if model.config.free_flat:
        raise ValueError('structured warm required before zero-HIGH reference release')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        flat=FullWalshPredictor(replace(model.config,free_flat=True,flat_prior=flat_prior),model.panel,model.auxiliary,copy.deepcopy(model.encoder))
    tensors=flat.state_dict()
    tensors.update({k:v.detach().clone() for k,v in model.state_dict().items()})
    flat.load_state_dict(tensors,strict=True)
    result=copy.deepcopy(warm)
    result['initialization_report']['flat_reference']='ALL learned shared fullfront/LOW copied; HIGH0; entire spectral/warm work charged to both'
    ancestry=copy.deepcopy(warm['prediction_state']['ancestry'])
    ancestry['initialization_report']=copy.deepcopy(result['initialization_report'])
    result['prediction_state']=prediction_state(flat,ancestry)
    result['state_signature']=_state_signature(result['prediction_state'])
    return result


def fit_full_walsh_from_warm(warm, fields, contract, *, spec=None):
    fields=tuple(fields); contract.validate(fields)
    spec=spec or _walsh_spec(warm['initializer_spec']); spec.validate()
    signatures=[training_signature(t) for t in fields]
    if (warm.get('schema')!='d405.full197.walsh.warm.v039' or warm['partition']!=asdict(contract)
            or signatures!=warm['training_signatures'] or _state_signature(warm['prediction_state'])!=warm['state_signature']):
        raise ValueError('strict FULL warm/partition/raw/count identity mismatch')
    model=predictor_from_state(warm['prediction_state']); front=model.encoder
    front.work=dict(raw_batches=0,tail_role_rows=0,current_front_forwards=0,functional_tail_state_copy_bytes=0,tail_input_transfer_bytes=0)
    initial = float(full_objective(model, fields, spec).detach())
    events = []
    for outer in range(spec.outer_steps):
        for step in range(spec.m_steps):
            posterior = exact_posteriors(model, fields) if spec.alpha else None
            objective = lambda: full_objective(model, fields, spec, posterior)
            actual_before = float(full_objective(model, fields, spec).detach())
            previous = {k: v.detach().clone() for k, v in model.state_dict().items()}
            parameters = [p for name, p in model.named_parameters() if name not in ('b','W','flat_lograte')]
            event = _gradient_step(parameters, objective, model.project_, spec)
            actual_after = float(full_objective(model, fields, spec).detach())
            if not math.isfinite(actual_after) or actual_after > actual_before:
                model.load_state_dict(previous, strict=True)
                event['accepted'] = False
                event['reason'] = 'original_full_composite_check_failed'
            events.append(dict(outer=outer, joint_step=step, **event))
        for visit in range(spec.native_steps):
            # Only within this context H/prior are fixed. No graph is cached;
            # full native coefficients/penalties are recomputed at each trial.
            with model.fixed_H_cache(fields):
                events.extend(dict(outer=outer, native_visit=visit, **event) for event in native_gn_blocks(model, fields, spec))
    final, parts = full_objective(model, fields, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('full raw/count ancestors changed during fit')
    ancestry=copy.deepcopy(warm['prediction_state']['ancestry']); ancestry['fit_spec']=asdict(spec)
    ancestry['warm_signature']=warm['state_signature']
    return dict(prediction_state=prediction_state(model, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()), components=parts,
                            events=events, frontend_work=copy.deepcopy(front.work),
                            initialization=copy.deepcopy(warm['initialization_report']), initializer_frontend_work=warm['frontend_work'],
                            alpha0_semantics=('CLEAN_NATIVE_NO_CONDITIONAL_OR_SPECTRAL_TEACHING'
                                if warm['initialization_report'].get('init_policy')=='native_first_moment_seed' else
                                'WARMSTART_ONLY_TEACHING if spectral/H warm consumed auxiliary RNA') if not spec.alpha else 'full conditional GEM',
                            status='finite budget exhausted; actual scientific benefit UNMEASURED'))


def fit_full_walsh(fields, contract, shared, auxiliary, *, config=None, spec=None, spectral_spec=None, contractions=None, assignment_index=0, init_policy='spectral'):
    warm=make_full_walsh_warm(fields,contract,shared,auxiliary,config=config,spec=spec,
        spectral_spec=spectral_spec,contractions=contractions,assignment_index=assignment_index,init_policy=init_policy)
    return fit_full_walsh_from_warm(warm,fields,contract,spec=spec)


def make_full_walsh_seeded(fields,contract,shared,auxiliary,**kwargs):
    return make_full_walsh_warm(fields,contract,shared,auxiliary,init_policy='native_first_moment_seed',**kwargs)


def _pgf_warm_signature(warm):
    return plain_hash(dict(state=_state_signature(warm['prediction_state']),bank=warm['bank'],
        partition=warm['partition'],training_signatures=warm['training_signatures'],
        initializer_spec=warm['initializer_spec'],sources=warm['source_map_training_only'],
        C={k:tensor_hash(v) for k,v in warm['private_PGF_tensors_training_only'].items()}))


def make_full_pgf_warm(fields, contract, shared, *, config=None, spec=None):
    """Actual initializer_steps identity-PGF/native warm, full raw frontend.

    Shared learned front/A/C are then frozen as a reusable bundle for all
    full/diagonal/identity covariance variants. Not a clean native-only start.
    """
    fields=tuple(fields)
    config=config or ModelConfig(K=shared['front'].full_config.representation)
    spec=spec or FullFitSpec(); spec.validate(); config.validate()
    bank=fixed_probe_bank(contract.panel,spec)
    front=_clone_front(shared,fields,contract)
    signatures=[training_signature(t) for t in fields]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        model=FullPGFPredictor(config,contract.panel,front)
    with torch.no_grad():
        model.A.copy_(equal_source_gene_mean(fields)[:,None].expand_as(model.A).clamp(0.,config.A_upper))
    sources=tuple(sorted(contract.fitting_sources))
    teacher=PrivatePGFTeacher(sources,len(bank['probes']),config.K,spec.seed+1)
    targets={'bank':bank,**{t.h.field_id:probe_targets(t,bank) for t in fields}}
    objective=lambda:pgf_composite(model,teacher,fields,targets,spec)
    initial=float(objective().detach()); trace=[]
    def project():
        model.project_(); teacher.project_()
    for iteration in range(spec.initializer_steps):
        trace.append(dict(initializer_iteration=iteration,**_gradient_step(
            tuple(model.parameters())+tuple(teacher.parameters()),objective,project,spec)))
    with model.fixed_H_cache(fields):
        native_head=update_A_nnls(model,fields,spec,objective)
    final=float(objective().detach())
    if signatures!=[training_signature(t) for t in fields]:
        raise RuntimeError('full PGF warm raw/count ancestors changed')
    report=dict(kind='full197_identity_PGF_native_shared_warm',initializer_steps=spec.initializer_steps,
        initial_objective=initial,final_objective=final,trace=trace,native_head=native_head,
        frontend_work=copy.deepcopy(front.work),RNA_teaching=True,
        inheritance='native loss after this warm is WARMSTART_ONLY_TEACHING, not overall native-only')
    ancestry=_ancestry(shared,fields,contract,spec,'full197_PGF_initializer')
    ancestry['initialization_report']=copy.deepcopy(report)
    warm=dict(schema='d405.full197.pgf.warm.v039',prediction_state=prediction_state(model,ancestry),
        partition=asdict(contract),training_signatures=signatures,initializer_spec=asdict(spec),
        bank=copy.deepcopy(bank),source_map_training_only=list(sources),initialization_report=report,
        private_PGF_tensors_training_only={k:v.detach().clone() for k,v in teacher.state_dict().items()})
    warm['warm_signature']=_pgf_warm_signature(warm)
    return warm


def _restore_full_pgf_warm(warm,fields,contract):
    contract.validate(fields)
    if (warm.get('schema')!='d405.full197.pgf.warm.v039' or warm['partition']!=asdict(contract)
            or warm['training_signatures']!=[training_signature(t) for t in fields]
            or warm['warm_signature']!=_pgf_warm_signature(warm)
            or warm['bank']!=fixed_probe_bank(contract.panel,_pgf_spec(warm['initializer_spec']))
            or tuple(warm['source_map_training_only'])!=tuple(sorted(contract.fitting_sources))):
        raise ValueError('strict shared full PGF warm C/front/A/raw/partition identity differs')
    model=predictor_from_state(warm['prediction_state'])
    teacher=PrivatePGFTeacher(tuple(warm['source_map_training_only']),len(warm['bank']['probes']),model.config.K,0)
    teacher.load_state_dict(copy.deepcopy(warm['private_PGF_tensors_training_only']),strict=True)
    if not bool(((teacher.C>=0)&(teacher.C<=1)).all()):
        raise ValueError('saved private PGF warm head outside bounds')
    return model,teacher,copy.deepcopy(warm['bank'])


def fit_full_pgf(fields, contract, shared=None, *, config=None, spec=None, weighting_spec=None, native_only=False, warm=None):
    """Distinct free native A*f + covariance-PGF reference, same complete front.

    No Walsh native response, old calibration, RNA-adapted reference encoder or
    private PGF state enters query. native_only=True sets final PGF weight0.
    """
    from dataclasses import replace
    fields = tuple(fields)
    if warm is None and not native_only:
        if shared is None: raise ValueError('full shared original frontend or existing PGF warm required')
        warm=make_full_pgf_warm(fields,contract,shared,config=config,spec=spec)
    spec = spec or (_pgf_spec(warm['initializer_spec']) if warm is not None else FullFitSpec())
    weighting_spec = weighting_spec or WeightingSpec()
    spec.validate(); weighting_spec.validate()
    if native_only:
        spec = replace(spec, pgf_weight=0.)
    signatures = [training_signature(t) for t in fields]
    if warm is not None:
        model,teacher,bank=_restore_full_pgf_warm(warm,fields,contract)
        if config is not None and asdict(config)!=asdict(model.config):
            raise ValueError('continued full PGF native architecture differs from warm')
        init_record=copy.deepcopy(warm['initialization_report'])
        ancestry=copy.deepcopy(warm['prediction_state']['ancestry'])
        ancestry.update(fit_spec=asdict(spec),PGF_warm_signature=warm['warm_signature'])
        if native_only: teacher=None
    else:
        if shared is None: raise ValueError('clean native start needs shared H-only original frontend')
        config=config or ModelConfig(K=shared['front'].full_config.representation); config.validate()
        front=_clone_front(shared,fields,contract)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed); model=FullPGFPredictor(config,contract.panel,front)
        with torch.no_grad():
            model.A.copy_(equal_source_gene_mean(fields)[:,None].expand_as(model.A).clamp(0.,config.A_upper))
        teacher,bank=None,None
        init_record=dict(kind='CLEAN_H_ONLY_FRONT_NATIVE_COUNT_MEAN_START',PGF_steps=0,
                         initializer_steps_scope='PGF initializer not invoked for clean native baseline')
        ancestry=_ancestry(shared,fields,contract,spec,'full197_clean_native')
    front=model.encoder
    front.work=dict(raw_batches=0,tail_role_rows=0,current_front_forwards=0,functional_tail_state_copy_bytes=0,tail_input_transfer_bytes=0)
    weighting, targets = (None, None) if native_only else make_weighting(fields, contract, bank, weighting_spec)
    objective = (lambda: native_risk(model, fields)+predictor_penalty(model, spec)) if native_only else (
        lambda: weighted_composite(model, teacher, fields, targets, weighting, spec))
    initial = float(objective().detach())
    events = []
    def project():
        model.project_()
        if teacher is not None:
            teacher.project_()
    for outer in range(spec.outer_steps):
        for step in range(spec.inner_steps):
            events.append(dict(outer=outer, joint_step=step, **_gradient_step(
                tuple(model.parameters())+(() if teacher is None else tuple(teacher.parameters())), objective, project, spec)))
        with model.fixed_H_cache(fields):
            events.append(dict(outer=outer, native_head=update_A_nnls(model, fields, spec, objective)))
    if native_only:
        final = objective()
        parts = dict(native_risk=float(native_risk(model, fields).detach()), penalty=float(predictor_penalty(model, spec).detach()))
    else:
        final, parts = weighted_composite(model, teacher, fields, targets, weighting, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('full raw/count ancestors changed during PGF reference fit')
    teaching_label=('WARMSTART_ONLY_TEACHING' if warm is not None and (native_only or not spec.pgf_weight) else
                    'CLEAN_NATIVE_NO_PGF_WARM' if native_only else 'FULL_PGF_TEACHING')
    ancestry['teaching_scope']=teaching_label
    return dict(prediction_state=prediction_state(model, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()), components=parts,
                            events=events, frontend_work=copy.deepcopy(front.work),
                            initialization=init_record,teaching_scope=teaching_label,
                            inherited_initializer_spec=copy.deepcopy(warm['initializer_spec']) if warm is not None else None,
                            private_PGF_weighting_training_only=weighting,
                            interpretation='unconditional fitting target covariance precision, not efficient residual-GMM; no ranking claimed'))


def fit_full_native(fields, contract, shared, **kwargs):
    return fit_full_pgf(fields, contract, shared, native_only=True, **kwargs)


def fit_full_pgf_full(fields,contract,shared=None,**kwargs):
    from dataclasses import replace
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='full')
    return fit_full_pgf(fields,contract,shared,**kwargs)


def fit_full_pgf_diagonal(fields,contract,shared=None,**kwargs):
    from dataclasses import replace
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='diagonal')
    return fit_full_pgf(fields,contract,shared,**kwargs)


def fit_full_pgf_identity(fields,contract,shared=None,**kwargs):
    from dataclasses import replace
    kwargs['weighting_spec']=replace(kwargs.get('weighting_spec',WeightingSpec()),mode='identity')
    return fit_full_pgf(fields,contract,shared,**kwargs)
