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
    prior_single_penalty: float = 1e-6
    prior_pair_penalty: float = 1e-6
    auxiliary_constant_penalty: float = 1e-6
    auxiliary_single_penalty: float = 1e-6
    native_constant_penalty: float = 1e-6
    native_single_penalty: float = 1e-6
    prior_high_penalty: float = 0.
    auxiliary_high_penalty: float = 0.
    native_high_penalty: float = 0.
    native_steps: int = 1
    qp_steps: int = 32
    native_damping_floor: float = 1e-6
    native_damping_relative: float = .001
    native_damping_retries: int = 3
    native_kkt_tolerance: float = 1e-6
    native_armijo: float = .0001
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
        if type(self.native_steps) is not int or not 0 <= self.native_steps <= 10000:
            raise ValueError('finite nonnegative native block count')
        for name in ('qp_steps', 'native_damping_retries'):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 10000:
                raise ValueError('finite positive QP/retry counts')
        if self.native_damping_retries > 16:
            raise ValueError('at most16 damping retries')
        for name in ('native_damping_floor', 'native_damping_relative', 'native_kkt_tolerance', 'native_armijo'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('finite positive native solver knobs')
        if self.native_armijo >= .5:
            raise ValueError('native Armijo constant in (0,.5)')
        for name in ('initial_step', 'initialization_scale', 'initialization_floor', 'fallback_total'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('positive finite optimization constants')
        for name in ('alpha', 'ridge', 'prior_single_penalty', 'prior_pair_penalty',
                     'auxiliary_constant_penalty', 'auxiliary_single_penalty',
                     'native_constant_penalty', 'native_single_penalty', 'prior_high_penalty',
                     'auxiliary_high_penalty', 'native_high_penalty'):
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


def parameter_penalty(model, spec):
    """Degree-symmetric coefficient/head-parameter L2, NOT observed-H norm.

    LOW weights match both arms. HIGH is disjoint and has explicit configurable
    weights, including0. Common encoder/total ridge never penalizes HIGH twice.
    Signed permutations only sign/permute rows within the same degree.
    """
    result = model.v.new_zeros(())
    for name, parameter in model.named_parameters():
        if name == 'v':
            weight = spec.auxiliary_constant_penalty
        elif name == 'U':
            weight = spec.auxiliary_single_penalty
        elif name == 'b':
            weight = spec.native_constant_penalty
        elif name == 'W':
            weight = spec.native_single_penalty
        elif name.startswith('node_head.'):
            weight = spec.prior_single_penalty
        elif name.startswith('edge_head.'):
            weight = spec.prior_pair_penalty
        elif name == 'flat_auxiliary':
            weight = spec.auxiliary_high_penalty
        elif name == 'flat_lograte':
            weight = spec.native_high_penalty
        elif name.startswith('flat_gate.'):
            weight = spec.prior_high_penalty
        else:
            weight = spec.ridge
        result = result+weight*(parameter.to(torch.float64)**2).sum()
    return result


def _native_basis_and_coefficients(model, gene, spec):
    P = model.config.programmes
    columns = list(range(P+1))
    theta = [model.b[gene].detach().reshape(1), model.W[gene].detach()]
    bounds = [model.b.new_tensor([model.config.b_bound]), model.W.new_full((P,), model.config.w_bound)]
    penalties = [model.b.new_tensor([spec.native_constant_penalty]), model.W.new_full((P,), spec.native_single_penalty)]
    if model.flat_lograte is not None:
        columns += list(range(P+1, len(model.walsh_degrees)))
        theta.append(model.flat_lograte[:, gene].detach())
        bounds.append(model.b.new_full((model.Dr,), model.config.residual_bound))
        penalties.append(model.b.new_full((model.Dr,), spec.native_high_penalty))
    return model.walsh_basis[:, columns], torch.cat(theta), torch.cat(bounds), torch.cat(penalties)


@torch.no_grad()
def _set_native_coefficients(model, gene, theta):
    P = model.config.programmes
    model.b[gene].copy_(theta[0])
    model.W[gene].copy_(theta[1:P+1])
    if model.flat_lograte is not None:
        model.flat_lograte[:, gene].copy_(theta[P+1:])


@torch.no_grad()
def native_gene_statistics(model, fields, gene, spec, prior_cache=None):
    """Exact source-weighted native gradient/Jacobian Gram, no n*d storage.

    gene indexes the ordered B list, not the original full panel. Every H
    probability comes from the actual full-field encoder. A cache is valid only
    while H/prior parameters remain fixed inside a native-block call.
    """
    if type(gene) is not int or not 0 <= gene < len(model.B):
        raise ValueError('native B gene index')
    basis, theta, bounds, penalties = _native_basis_and_coefficients(model, gene, spec)
    sources, entries, _ = denominators(model, fields)
    probabilities = [model.maps(t.h)[1].exp() for t in fields] if prior_cache is None else prior_cache
    if len(probabilities) != len(fields):
        raise ValueError('native prior-cache field mismatch')
    rate = torch.exp(basis@theta)
    gradient = 2*penalties*theta
    gram = torch.zeros(len(theta), len(theta), dtype=torch.float64)
    loss = (penalties*theta**2).sum()
    observed = 0
    for field, probability in zip(fields, probabilities):
        if probability.shape != (len(field.h.support_ids), len(rate)):
            raise ValueError('native prior-cache support/configuration mismatch')
        mask = field.observed[:, model.B[gene]]
        indices = torch.nonzero(mask, as_tuple=False).flatten()
        coefficient = 1./(len(sources)*entries[field.source_id])
        for index in indices:
            weighted_rate = probability[index]*rate
            mean = weighted_rate.sum()
            J = weighted_rate@basis  # exactly m*E_tilt[chi], constant included
            error = mean-field.counts[index, model.B[gene]]
            gradient.add_(2*coefficient*error*J)
            gram.add_(coefficient*torch.outer(J, J))
            loss.add_(coefficient*error**2)
            observed += 1
    curvature = 2*gram+2*torch.diag(penalties)
    return dict(theta=theta, bounds=bounds, penalties=penalties, basis=basis,
                gradient=gradient, curvature=curvature, jacobian_gram=gram,
                native_gene_objective=loss, observed_entries=observed,
                source_weight='1/(number_of_sources * original_allpanel_observed_entries_in_source)')


@torch.no_grad()
def simultaneous_box_qp(gradient, matrix, lower, upper, steps, tolerance):
    """Finite simultaneous projected QP iterations, NOT coordinate descent.

    Start d=0; scalar step1/lambda_max is invariant under signed permutations.
    The actual quadratic must nonincrease at every retained inner step.
    """
    if not bool(torch.isfinite(matrix).all()) or not bool(torch.isfinite(gradient).all()):
        return dict(status='nonfinite_QP_statistics', direction=torch.zeros_like(gradient), iterations=0)
    try:
        eigenvalues = torch.linalg.eigvalsh((matrix+matrix.T)/2)
    except RuntimeError:
        return dict(status='QP_eigendecomposition_numerical_failure', direction=torch.zeros_like(gradient), iterations=0)
    if not bool(torch.isfinite(eigenvalues).all()) or float(eigenvalues[0]) <= 0:
        return dict(status='nonpositive_or_nonfinite_QP_matrix', direction=torch.zeros_like(gradient), iterations=0)
    scalar_step = 1./float(eigenvalues[-1])
    direction = torch.zeros_like(gradient)
    quadratic = gradient.new_zeros(())
    status = 'finite_QP_budget_exhausted'
    history = []
    for iteration in range(steps):
        q_gradient = gradient+matrix@direction
        proposed = torch.maximum(lower, torch.minimum(upper, direction-scalar_step*q_gradient))
        proposed_q = gradient@proposed+.5*proposed@matrix@proposed
        if not bool(torch.isfinite(proposed_q)) or float(proposed_q) > float(quadratic):
            status = 'quadratic_trial_rejected'
            break
        mapping = (direction-proposed)/scalar_step
        direction, quadratic = proposed, proposed_q
        history.append(float(quadratic))
        if float(mapping.abs().max()) <= tolerance:
            status = 'approximate_QP_box_stationarity'
            break
    q_gradient = gradient+matrix@direction
    projected = torch.maximum(lower, torch.minimum(upper, direction-scalar_step*q_gradient))
    residual = float(((direction-projected)/scalar_step).abs().max())
    return dict(status=status, direction=direction, iterations=len(history), scalar_step=scalar_step,
                projected_KKT=residual, quadratic=float(quadratic), history=history,
                matrix_eigenvalue_min=float(eigenvalues[0]), matrix_eigenvalue_max=float(eigenvalues[-1]))


def native_gn_blocks(model, fields, spec):
    """One finite native GN/QP visit per B gene, BOTH pooled and flat arms.

    Only B coefficients change; auxiliary teacher, A means and H are constant.
    Original composite objective and exact degree penalties determine acceptance.
    Cached probabilities are recomputed from actual full H for this call only.
    """
    spec.validate()
    if not model.B:
        return []
    with torch.no_grad():
        cache = [model.maps(t.h)[1].exp() for t in fields]
    events = []
    for gene in range(len(model.B)):
        stats = native_gene_statistics(model, fields, gene, spec, cache)
        theta, bounds, gradient, base_matrix = (stats[key] for key in ('theta', 'bounds', 'gradient', 'curvature'))
        before = float(full_objective(model, fields, spec).detach())
        event = dict(phase='native_B_GN_QP', B_gene_index=gene, panel_gene=model.panel[model.B[gene]],
                     before=before, after=before, accepted=False, dimension=len(theta),
                     observed_entries=stats['observed_entries'], retries=[],
                     work=dict(full_H_cache_fields=len(fields), K=len(model.configurations),
                               QP_matrix_dimension=len(theta), accumulation='streamed supports, no n*d Jacobian persisted'))
        if (not math.isfinite(before) or not bool(torch.isfinite(gradient).all())
                or not bool(torch.isfinite(base_matrix).all())):
            event['reason'] = 'nonfinite_native_statistics'
            events.append(event)
            continue
        spectral_scale = max(float(torch.trace(base_matrix))/len(theta), 0.)
        damping0 = spec.native_damping_floor+spec.native_damping_relative*spectral_scale
        for retry in range(spec.native_damping_retries):
            damping = damping0*(10.**retry)
            matrix = base_matrix+damping*torch.eye(len(theta), dtype=torch.float64)
            qp = simultaneous_box_qp(gradient, matrix, -bounds-theta, bounds-theta,
                                      spec.qp_steps, spec.native_kkt_tolerance)
            direction = qp.pop('direction')
            g_dot_d = float(gradient@direction)
            method = 'simultaneous_box_QP'
            if qp.get('quadratic', 0.) >= 0. or not math.isfinite(g_dot_d) or g_dot_d >= 0.:
                # Gauge-invariant projected-gradient fallback. Unlike clipping
                # an unconstrained non-diagonal GN solve, this is a true
                # descent direction unless its box-gradient mapping is zero.
                maximum = float(matrix.abs().sum(1).max())
                scalar = 1./maximum
                direction = torch.clamp(theta-scalar*gradient, -bounds, bounds)-theta
                g_dot_d = float(gradient@direction)
                method = 'simultaneous_native_projected_gradient_fallback'
            trial_record = dict(retry=retry, damping=damping, QP=qp, direction_method=method,
                                g_dot_d=g_dot_d, proposals=[])
            event['retries'].append(trial_record)
            if not bool(torch.isfinite(direction).all()) or g_dot_d >= 0. or not bool((direction != 0).any()):
                trial_record['status'] = 'zero_or_non_descent_direction'
                continue
            for trial in range(spec.backtracks):
                step = .5**trial
                with torch.no_grad():
                    _set_native_coefficients(model, gene, theta+step*direction)
                    model.project_()
                    actual = float(full_objective(model, fields, spec))
                trial_record['proposals'].append(actual if math.isfinite(actual) else None)
                if math.isfinite(actual) and actual <= before+spec.native_armijo*step*g_dot_d:
                    event.update(accepted=True, after=actual, accepted_step=step,
                                 relative_decrease=(before-actual)/max(abs(before), 1e-12), reason='original_full_objective_Armijo_accepted')
                    trial_record['status'] = 'accepted'
                    break
            if event['accepted']:
                break
            with torch.no_grad():
                _set_native_coefficients(model, gene, theta)
            trial_record.setdefault('status', 'finite_original_objective_line_search_stalled')
        if not event['accepted']:
            with torch.no_grad():
                _set_native_coefficients(model, gene, theta)
            event['reason'] = 'finite_native_retry_budget_exhausted_incumbent_retained'
        retained = native_gene_statistics(model, fields, gene, spec, cache)
        with torch.no_grad():
            # Maximum absolute row sum is an invariant scalar upper spectral
            # bound under signed permutations; no coordinate-specific scale.
            max_curvature = float(retained['curvature'].abs().sum(1).max())
            pg_step = 1./(max(max_curvature, 0.)+damping0)
            projected = torch.clamp(retained['theta']-pg_step*retained['gradient'], -bounds, bounds)
            mapping_norm = float(((retained['theta']-projected)/pg_step).abs().max())
            try:
                gram_eigenvalues = torch.linalg.eigvalsh(retained['jacobian_gram']).tolist()
            except RuntimeError:
                gram_eigenvalues = None
                event['gram_diagnostic_status'] = 'eigendecomposition_numerical_failure'
            event.update(retained_native_projected_gradient_norm=mapping_norm, retained_mapping_step=pg_step,
                         approximate_native_box_stationarity=mapping_norm <= spec.native_kkt_tolerance,
                         retained_bound_hits=int((retained['theta'].abs() >= bounds-1e-12).sum()),
                         jacobian_gram_eigenvalues=gram_eigenvalues)
            _, event['retained_components'] = full_objective(model, fields, spec, components=True)
        events.append(event)
    return events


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
    ridge = parameter_penalty(predictor, spec)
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
                       latent_initializer='NEW spin-law small nonzero singleton U/W and all-single/all-pair H heads; no known latent states',
                       flat_initializer='disjoint HIGH Walsh coefficients0; shared RNG restored; paired complete objective',
                       unsupported_genes=[], panel_support='inherited contract requires fitting observations for every gene')


def _step(model, fields, spec, posterior):
    surrogate = full_objective(model, fields, spec, posterior)
    before = float(surrogate.detach())
    actual_before = float(full_objective(model, fields, spec).detach())
    if not math.isfinite(before) or not math.isfinite(actual_before):
        raise FloatingPointError('nonfinite accepted incumbent')
    # Joint H/prior/A/total step; native coefficients have their explicit
    # GN/QP block below rather than an assumed-adequate raw-scale GD update.
    params = tuple(p for name, p in model.named_parameters() if name not in ('b', 'W', 'flat_lograte'))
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

    alpha=0 removes the fitting teacher. edge_zero removes ALL low pair H heads;
    higher-degree gates if enabled remain. free_flat enables only HIGH Walsh
    coefficients, not duplicate LOW blocks. This is a NEW bounded spin law.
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
        for native_step in range(spec.native_steps):
            events.extend(dict(outer=outer, native_step=native_step, **event) for event in native_gn_blocks(model, fields, spec))
    final, parts = full_objective(model, fields, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('fitting inputs mutated')
    sources, entries, complete = denominators(model, fields)
    ancestry = dict(partition=asdict(contract), fit_spec=asdict(spec), initialization=init,
                    fitting_H=[field_identity(t) for t in fields],
                    implementation='d405_overlap_model_v039.py+d405_overlap_fit_v039.py',
                    coordinate_law='all-pair SPIN LOW/HIGH Walsh; not immutable old binary-chain law',
                    status='UNSELECTED; nuisance independence, latent geometry and source transport unproven')
    return dict(prediction_state=prediction_state(model, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()), components=parts, events=events,
                            training_signatures=signatures, initialization=init, native_entries_by_source=entries,
                            eligible_by_source=complete, no_eligible_teacher_sources=[s for s in sources if complete[s] == 0],
                            configurations=2**config.programmes, flat_extra_parameters=model.extra_flat_parameters(),
                            response_high_dimensions=model.Dr, prior_high_dimensions=model.Dp,
                            penalty_metric='actual signed head parameters for H prior; Walsh coefficient L2 for emissions/native, common encoder/total ridge',
                            computation='exact K enumeration including all pairs/HIGH; O(nK(P^2+A+B)) LOW, HIGH matrices charged separately',
                            status='finite budget exhausted; no scientific gain or global optimum claimed'))
