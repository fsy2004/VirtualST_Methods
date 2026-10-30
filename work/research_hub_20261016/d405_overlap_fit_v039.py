"""UNEXECUTED finite exact-configuration conditional EM/native learner."""
from dataclasses import asdict, dataclass
import math
import torch
from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract, training_signature, field_identity
from work.research_hub_20261016.d405_overlap_model_v039 import (
    OverlapConfig, OverlapPredictor, FeatureScaler, prediction_state,
)


@dataclass(frozen=True)
class OverlapFitSpec:
    seed: int = 405
    outer_steps: int = 20
    m_steps: int = 1
    backtracks: int = 12
    initial_step: float = .01
    alpha: float = .1
    ridge: float = 1e-6
    initialization_scale: float = .02
    initialization_floor: float = 1e-6
    fallback_total: float = 10.

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('saved nonnegative finite seed')
        for name in ('outer_steps', 'm_steps', 'backtracks'):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 10000:
                raise ValueError('finite positive work caps')
        if self.backtracks > 32:
            raise ValueError('maximum32 backtracks')
        for name in ('initial_step', 'initialization_scale', 'initialization_floor', 'fallback_total'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('positive finite optimization constants')
        for name in ('alpha', 'ridge'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError('finite nonnegative loss weights')


def eligibility(field, auxiliary_indices):
    return field.observed[:, list(auxiliary_indices)].all(dim=1)


def conditional_logjoint(predictor, field, logprior=None):
    eligible = eligibility(field, predictor.A)
    prior = predictor.maps(field.h)[1] if logprior is None else logprior
    y = field.counts[:, list(predictor.A)][eligible]
    total = y.sum(dim=1)
    factorial = torch.lgamma(total+1)-torch.lgamma(y+1).sum(dim=1)
    return prior[eligible]+factorial[:, None]+y@predictor.auxiliary_logprob().T


@torch.no_grad()
def exact_posteriors(predictor, fields):
    return tuple(torch.softmax(conditional_logjoint(predictor, t), dim=1).detach() for t in fields)


def denominators(predictor, fields):
    sources = sorted({t.source_id for t in fields})
    native = {s: sum(int(t.observed.sum()) for t in fields if t.source_id == s) for s in sources}
    complete = {s: sum(int(eligibility(t, predictor.A).sum()) for t in fields if t.source_id == s) for s in sources}
    return sources, native, complete


def full_objective(predictor, fields, spec, posterior=None, components=False):
    sources, entries, complete = denominators(predictor, fields)
    if not sources or any(n <= 0 for n in entries.values()) or (posterior is not None and len(posterior) != len(fields)):
        raise ValueError('nonempty native source and posterior contract')
    native, teacher = predictor.v.new_zeros(()), predictor.v.new_zeros(())
    for j, t in enumerate(fields):
        maps = predictor.maps(t.h)
        m = predictor.native_from_maps(*maps)
        native = native+((m[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*entries[t.source_id])
        if spec.alpha > 0 and complete[t.source_id] > 0:
            joint = conditional_logjoint(predictor, t, maps[1])
            if posterior is None:
                loss = -torch.logsumexp(joint, dim=1).sum()
            else:
                q = posterior[j]
                if (q.requires_grad or q.dtype != torch.float64 or q.shape != joint.shape
                        or not bool(torch.isfinite(q).all()) or not bool((q >= 0).all())
                        or not torch.allclose(q.sum(1), torch.ones(len(q), dtype=torch.float64), atol=1e-10, rtol=0)):
                    raise ValueError('fixed exact normalized responsibilities')
                loss = (torch.special.xlogy(q, q)-q*joint).sum()
            teacher = teacher+loss/(len(sources)*complete[t.source_id])
    ridge = spec.ridge*sum((p.to(torch.float64)**2).sum() for p in predictor.parameters())
    value = native+spec.alpha*teacher+ridge
    return ((value, dict(native_risk=float(native.detach()), conditional_loss=float(teacher.detach()), ridge=float(ridge.detach())))
            if components else value)


def initialize(fields, contract, auxiliary, config, spec):
    contract.validate(fields)
    config.validate()
    spec.validate()
    if any(t.h.features.device.type != 'cpu' or t.counts.device.type != 'cpu' for t in fields):
        raise ValueError('local CPU only')
    scaler = FeatureScaler.fit(fields)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        model = OverlapPredictor(config, contract.panel, auxiliary, scaler)
        with torch.no_grad():
            for head in (model.node_head, model.edge_head):
                if head is not None:
                    head.weight.normal_(0., spec.initialization_scale)
                    head.bias.zero_()
            model.U.normal_(0., spec.initialization_scale)
            model.W.normal_(0., spec.initialization_scale)
            ys = torch.cat([t.counts[:, list(model.A)][eligibility(t, model.A)] for t in fields])
            total = ys.sum(1)
            proportions = ys.sum(0).clamp_min(spec.initialization_floor) if len(ys) else torch.ones(len(model.A), dtype=torch.float64)
            model.v.copy_(torch.log(proportions[1:])-torch.log(proportions[0]))
            mean_total = float(total.mean()) if len(total) else spec.fallback_total
            frac = min(max((mean_total-config.total_lower)/(config.total_upper-config.total_lower), 1e-6), 1-1e-6)
            model.total_head.weight.zero_()
            model.total_head.bias.fill_(math.log(frac/(1-frac)))
            for j, g in enumerate(model.B):
                y = torch.cat([t.counts[:, g][t.observed[:, g]] for t in fields])
                model.b[j] = torch.log(y.mean().clamp_min(spec.initialization_floor))
            model.project_()
    return model, dict(complete_auxiliary_rows=len(ys), total_initializer='fitting complete-A total' if len(ys) else 'declared fallback',
                       emission_initializer='complete-A pooled logratios; floor; uniform fallback',
                       latent_initializer='seeded small nonzero U/W and node/edge weights; no known latent states',
                       flat_initializer='all optional residuals0; shared RNG restored; paired complete objective',
                       unsupported_genes=[], panel_support='inherited contract requires fitting observations for every gene')


def _step(model, fields, spec, posterior):
    surrogate = full_objective(model, fields, spec, posterior)
    before = float(surrogate.detach())
    actual_before = float(full_objective(model, fields, spec).detach())
    if not math.isfinite(before) or not math.isfinite(actual_before):
        raise FloatingPointError('nonfinite accepted incumbent')
    params = tuple(model.parameters())
    grads = torch.autograd.grad(surrogate, params, allow_unused=True)
    old = [p.detach().clone() for p in params]
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in grads):
        return dict(accepted=False, before=actual_before, after=actual_before, trials=0, reason='nonfinite_gradient')
    proposals = []
    for trial in range(spec.backtracks):
        step = spec.initial_step*(.5**trial)
        with torch.no_grad():
            for p, value, grad in zip(params, old, grads):
                p.copy_(value if grad is None else value-step*grad)
            model.project_()
            bound = float(full_objective(model, fields, spec, posterior))
            actual = float(full_objective(model, fields, spec))
        proposals.append(dict(surrogate=bound if math.isfinite(bound) else None, actual=actual if math.isfinite(actual) else None))
        changed = any(not torch.equal(p.detach(), value) for p, value in zip(params, old))
        if math.isfinite(bound) and math.isfinite(actual) and bound <= before and actual <= actual_before and changed:
            return dict(accepted=True, before=actual_before, after=actual, surrogate_before=before, surrogate_after=bound,
                        trials=trial+1, step=step, proposals=proposals)
    with torch.no_grad():
        for p, value in zip(params, old):
            p.copy_(value)
    return dict(accepted=False, before=actual_before, after=actual_before, trials=spec.backtracks,
                proposals=proposals, reason='finite_line_search_stalled')


def fit_overlap(fields, contract, auxiliary, config=None, spec=None):
    """Whole finite fit; no files/data discovery/selection or entry-point execution.

    alpha=0 is native-only removal; edge_zero removes tree edges (flat gate can
    still express interactions when explicitly enabled). free_flat keeps the
    structured family and releases state emissions plus optional H energies.
    """
    config, spec = config or OverlapConfig(), spec or OverlapFitSpec()
    fields = tuple(fields)
    model, init = initialize(fields, contract, auxiliary, config, spec)
    signatures = [training_signature(t) for t in fields]
    initial = float(full_objective(model, fields, spec).detach())
    if not math.isfinite(initial):
        raise FloatingPointError('nonfinite initialized objective')
    events = []
    for outer in range(spec.outer_steps):
        for m in range(spec.m_steps):
            q = exact_posteriors(model, fields) if spec.alpha > 0 else None
            events.append(dict(outer=outer, m_step=m, **_step(model, fields, spec, q)))
    final, parts = full_objective(model, fields, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('fitting inputs mutated')
    sources, entries, complete = denominators(model, fields)
    ancestry = dict(partition=asdict(contract), fit_spec=asdict(spec), initialization=init,
                    fitting_H=[field_identity(t) for t in fields],
                    implementation='d405_overlap_model_v039.py+d405_overlap_fit_v039.py',
                    status='UNSELECTED; nuisance independence, latent geometry and source transport unproven')
    return dict(prediction_state=prediction_state(model, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()), components=parts, events=events,
                            training_signatures=signatures, initialization=init, native_entries_by_source=entries,
                            eligible_by_source=complete, no_eligible_teacher_sources=[s for s in sources if complete[s] == 0],
                            configurations=2**config.programmes, flat_extra_parameters=model.extra_flat_parameters(),
                            computation='exact K enumeration for A AND B; O(nK(P+|A|+|B|)) plus H encoder per pass',
                            status='finite budget exhausted; no scientific gain or global optimum claimed'))
