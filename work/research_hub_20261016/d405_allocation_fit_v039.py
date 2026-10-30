"""Complete finite conditional-allocation EM/native learner; no entry-point run."""
from dataclasses import asdict, dataclass
import math
import torch

from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract, training_signature, field_identity
from work.research_hub_20261016.d405_allocation_model_v039 import (
    AllocationConfig, AllocationPredictor, FeatureScaler, prediction_state,
)


@dataclass(frozen=True)
class AllocationFitSpec:
    seed: int = 405
    outer_steps: int = 20
    m_steps: int = 1
    backtracks: int = 12
    initial_step: float = .01
    alpha: float = .1
    ridge: float = 1e-6
    initialization_scale: float = .02
    fallback_total: float = 10.
    fallback_mean: float = 1.

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('saved nonnegative seed required')
        for k in ('outer_steps', 'm_steps', 'backtracks'):
            if type(getattr(self, k)) is not int or not 1 <= getattr(self, k) <= 10000:
                raise ValueError('positive bounded finite work counts')
        if self.backtracks > 32:
            raise ValueError('maximum 32 backtracking trials')
        for k in ('initial_step', 'initialization_scale', 'fallback_total', 'fallback_mean'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError('positive finite optimization/initialization constants')
        for k in ('alpha', 'ridge'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) < 0:
                raise ValueError('nonnegative finite objective weights')


def eligibility(field, auxiliary_indices):
    return field.observed[:, list(auxiliary_indices)].all(dim=1)


def conditional_logjoint(predictor, field, activity=None):
    """Exact binary conditional binomial mixture, complete A masks only.

    N=0 gives zero conditional log probability. Partial blocks supply no
    conditional teacher; their actually observed genes still supply native MSE.
    """
    eligible = eligibility(field, predictor.A)
    a = predictor.maps(field.h)[1] if activity is None else activity
    y = field.counts[:, list(predictor.A)][eligible]
    N = y.sum(dim=1)
    p = predictor.emissions()
    logbinom = torch.lgamma(N+1)-torch.lgamma(y[:, 0]+1)-torch.lgamma(y[:, 1]+1)
    logpmf = logbinom[:, None]+y[:, :1]*torch.log(p)[None, :]+y[:, 1:]*torch.log1p(-p)[None, :]
    weights = torch.stack((torch.log1p(-a[eligible]), torch.log(a[eligible])), dim=1)
    return weights+logpmf


@torch.no_grad()
def exact_posteriors(predictor, fields):
    return tuple(torch.softmax(conditional_logjoint(predictor, t), dim=1).detach() for t in fields)


def denominators(predictor, fields):
    sources = sorted({t.source_id for t in fields})
    entries = {s: sum(int(t.observed.sum()) for t in fields if t.source_id == s) for s in sources}
    eligible = {s: sum(int(eligibility(t, predictor.A).sum()) for t in fields if t.source_id == s) for s in sources}
    return sources, entries, eligible


def full_objective(predictor, fields, spec, posterior=None, components=False):
    """Observed FULL PANEL native MSE + conditional NLL + declared ridge.

    With fixed exact responsibilities, use tight negative-EM bound including
    entropy constant, not likelihood-only p updates. No-eligible source teacher
    is exactly zero by fixed convention; native source weight is unchanged.
    """
    sources, entries, eligible = denominators(predictor, fields)
    if any(n <= 0 for n in entries.values()) or (posterior is not None and len(posterior) != len(fields)):
        raise ValueError('nonempty native sources and matching posterior fields')
    native = predictor.emission_raw.new_zeros(())
    teacher = native.clone()
    for j, t in enumerate(fields):
        f, a, d = predictor.maps(t.h)
        m = predictor.native_from_maps(f, a, d)
        native = native+((m[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*entries[t.source_id])
        if spec.alpha > 0 and eligible[t.source_id] > 0:
            joint = conditional_logjoint(predictor, t, a)
            if posterior is None:
                loss = -torch.logsumexp(joint, dim=1).sum()
            else:
                q = posterior[j]
                if (q.requires_grad or q.dtype != torch.float64 or q.shape != joint.shape
                        or not bool(torch.isfinite(q).all()) or not bool((q >= 0).all())
                        or not torch.allclose(q.sum(dim=1), torch.ones(len(q), dtype=torch.float64), atol=1e-10, rtol=0)):
                    raise ValueError('fixed normalized exact posterior contract')
                loss = (torch.special.xlogy(q, q)-q*joint).sum()
            teacher = teacher+loss/(len(sources)*eligible[t.source_id])
    penalty = spec.ridge*sum((p.to(torch.float64)**2).sum() for p in predictor.parameters())
    value = native+spec.alpha*teacher+penalty
    if components:
        return value, dict(native_risk=float(native.detach()), conditional_loss=float(teacher.detach()), ridge=float(penalty.detach()))
    return value


def _logit_fraction(value, lower, upper):
    # Initializer only: map bounded fitting mean to a finite head intercept.
    fraction = min(max((value-lower)/(upper-lower), 1e-6), 1-1e-6)
    return math.log(fraction/(1-fraction))


def initialize(fields, contract, auxiliary, config, spec):
    contract.validate(fields)
    config.validate()
    spec.validate()
    if any(t.h.features.device.type != 'cpu' or t.counts.device.type != 'cpu' for t in fields):
        raise ValueError('local CPU prototype only')
    scaler = FeatureScaler.fit(fields)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        predictor = AllocationPredictor(config, contract.panel, auxiliary, scaler)
        with torch.no_grad():
            predictor.activity_head.weight.normal_(0., spec.initialization_scale)
            predictor.activity_head.bias.zero_()
            predictor.emission_raw.copy_(torch.tensor([-.5, .5], dtype=torch.float64)+torch.randn(2, dtype=torch.float64)*spec.initialization_scale)
            complete = [t.counts[:, list(predictor.A)][eligibility(t, predictor.A)].sum(1) for t in fields]
            totals = torch.cat(complete)
            mean_total = float(totals.mean()) if len(totals) else spec.fallback_total
            predictor.total_head.weight.zero_()
            predictor.total_head.bias.fill_(_logit_fraction(mean_total, config.total_lower, config.total_upper))
            means = []
            for g in predictor.B:
                ys = torch.cat([t.counts[:, g][t.observed[:, g]] for t in fields])
                means.append(float(ys.mean()) if len(ys) else spec.fallback_mean)
            # Exact paired common state and constant initial B functions. The
            # finite raw-head box can restrict attainable constant means; use
            # its projected fitting-mean intercept in BOTH controls. This is
            # an initializer/model restriction, never held-data calibration.
            initial_bias = torch.tensor([_logit_fraction(m, config.mean_lower, config.mean_upper) for m in means], dtype=torch.float64)
            initial_bias.clamp_(-config.parameter_bound, config.parameter_bound)
            initial_means = config.mean_lower+(config.mean_upper-config.mean_lower)*torch.sigmoid(initial_bias)
            if config.free_B and predictor.free_B_head is not None:
                predictor.free_B_head.weight.zero_()
                predictor.free_B_head.bias.copy_(initial_bias)
            elif predictor.c is not None:
                predictor.c.copy_(initial_means[:, None].expand(-1, 2))
            predictor.project_()
    return predictor, dict(complete_auxiliary_initialization_rows=len(totals),
                           total_initializer='fitting complete-block mean' if len(totals) else 'declared fallback',
                           unsupported_genes=[], eligibility='full fixed A pair observed; N=0 included',
                           B_initializer='paired constant fitting means mapped through projected free-head intercept; c0=c1',
                           paired_shared_initialization='exact identical H/activity/total/emission tensors at same seed across free_B modes',
                           nested_residual_initialization='zero affine weights and biases; common H/a/d/p/c tensors unchanged',
                           panel_support='inherited PartitionContract requires some fitting observations per gene')


def _step(predictor, fields, spec, posterior):
    incumbent = full_objective(predictor, fields, spec, posterior)
    before = float(incumbent.detach())
    actual_before = float(full_objective(predictor, fields, spec).detach())
    if not math.isfinite(before) or not math.isfinite(actual_before):
        raise FloatingPointError('nonfinite incumbent')
    params = tuple(predictor.parameters())
    grads = torch.autograd.grad(incumbent, params, allow_unused=True)
    old = [p.detach().clone() for p in params]
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in grads):
        return dict(accepted=False, before=actual_before, after=actual_before, trials=0, reason='nonfinite_gradient')
    attempts = []
    for trial in range(spec.backtracks):
        step = spec.initial_step*(.5**trial)
        with torch.no_grad():
            for p, x, grad in zip(params, old, grads):
                p.copy_(x if grad is None else x-step*grad)
            predictor.project_()
            bound = float(full_objective(predictor, fields, spec, posterior))
            actual = float(full_objective(predictor, fields, spec))
        attempts.append(dict(surrogate=bound if math.isfinite(bound) else None,
                             actual=actual if math.isfinite(actual) else None))
        changed = any(not torch.equal(p.detach(), x) for p, x in zip(params, old))
        if math.isfinite(bound) and math.isfinite(actual) and bound <= before and actual <= actual_before and changed:
            return dict(accepted=True, before=actual_before, after=actual, surrogate_before=before,
                        surrogate_after=bound, trials=trial+1, step=step, proposals=attempts)
    with torch.no_grad():
        for p, x in zip(params, old):
            p.copy_(x)
    return dict(accepted=False, before=actual_before, after=actual_before,
                trials=spec.backtracks, proposals=attempts, reason='finite_line_search_stalled')


def fit_allocation(fields, contract, auxiliary, config=None, spec=None):
    """Finite exact conditional EM + full native-risk projected M steps.

    alpha=0 is native-only removal. free_B=True supplies actual free positive
    B-head distinct NONNESTED rival with shared H/activity/total/A teacher.
    nested_B=True instead retains c and adds a zero-initialized bounded affine
    residual on (f,a), nesting the candidate at EXACTLY zero extra ridge.
    No data selection, external IO, scientific run or source inference occurs.
    """
    config, spec = config or AllocationConfig(), spec or AllocationFitSpec()
    fields = tuple(fields)
    predictor, init = initialize(fields, contract, auxiliary, config, spec)
    signatures = [training_signature(t) for t in fields]
    initial = float(full_objective(predictor, fields, spec).detach())
    if not math.isfinite(initial):
        raise FloatingPointError('nonfinite initialized objective')
    events = []
    for outer in range(spec.outer_steps):
        posterior = exact_posteriors(predictor, fields) if spec.alpha > 0 else None
        for m in range(spec.m_steps):
            events.append(dict(outer=outer, m_step=m, **_step(predictor, fields, spec, posterior)))
            # Refresh after every accepted or rejected finite step: at each next
            # step the conditional surrogate is tight at the actual incumbent.
            posterior = exact_posteriors(predictor, fields) if spec.alpha > 0 else None
    final, parts = full_objective(predictor, fields, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('fitting input mutated during finite transaction')
    sources, entries, eligible = denominators(predictor, fields)
    ancestry = dict(partition=asdict(contract), fit_spec=asdict(spec), initialization=init,
                    fitting_H=[field_identity(t) for t in fields],
                    implementation='d405_allocation_model_v039.py+d405_allocation_fit_v039.py',
                    status='UNSELECTED; auxiliary cancellation and target transport assumptions unproven')
    return dict(prediction_state=prediction_state(predictor, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()),
                            components=parts, events=events, training_signatures=signatures,
                            eligible_by_source=eligible, native_entries_by_source=entries,
                            no_eligible_teacher_sources=[s for s in sources if eligible[s] == 0],
                            p= predictor.emissions().detach().tolist(), initialization=init,
                            response_control=('nested_B' if config.nested_B else 'independent_free_B' if config.free_B else 'tied_B'),
                            nested_extra_parameters=(len(predictor.B)*(config.representation+2) if config.nested_B else 0),
                            nested_residual_absolute_upper_bound=(config.residual_parameter_bound*(3-config.probability_floor) if config.nested_B else 0.),
                            nested_extra_work='O(n*|B|*(representation+1)) per pass; same H/teacher plus finite backtracking',
                            status='finite budget exhausted; no global optimum/scientific utility claimed'))
