"""Matched neural objectives for N1, not reproductions of official competitors.

All modes share the exact B06 field components and seeded initialization. Point
Poisson/NB baselines train the full interaction field: they do not inherit the
protected head's detach. Conditional and product-only modes have no fitted
absolute readout. NB adds G dispersion parameters, separately counted.

The modes target different objects. Conditional NLL is a working conditional
distribution objective; product moments target mean odds only under their
cross-product assumptions. Poisson/NB are point distribution objectives.
Do not compare their raw training loss values as a common scientific endpoint.
"""
import hashlib
import time

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .method_contract import audit_contract, fit_row_groups
    from .method_training import FeatureSection, _feature_support, _ids, _patient_mean, _positive
    from .n1_conditional_field import (ConditionalInteractionField, cartesian_quads,
        conditional_composite_loss, point_poisson_loss, quad_log_odds)
    from .n1_product_moment import product_moment_loss
else:
    from method_contract import audit_contract, fit_row_groups
    from method_training import FeatureSection, _feature_support, _ids, _patient_mean, _positive
    from n1_conditional_field import (ConditionalInteractionField, cartesian_quads,
        conditional_composite_loss, point_poisson_loss, quad_log_odds)
    from n1_product_moment import product_moment_loss


DEFAULT_MODES = ('conditional', 'poisson', 'nb', 'product_moment', 'protected', 'joint')
MODES = DEFAULT_MODES + ('product_protected',)
CONDITIONAL = {'conditional', 'protected', 'joint'}
PRODUCT = {'product_moment', 'product_protected'}
PROTECTED = {'protected', 'product_protected'}
POINT = {'poisson', 'nb', 'protected', 'joint', 'product_protected'}
OBJECTIVES = {
    'conditional': 'exact four-cell composite conditional NLL; interaction only',
    'poisson': 'full-field point Poisson NLL',
    'nb': 'full-field point NB NLL; one learned inverse dispersion per gene',
    'product_moment': 'unconditional cross-product risk; interaction only',
    'protected': 'conditional NLL plus point Poisson, point gradient blocked from interactions',
    'joint': 'conditional NLL plus point Poisson, both update interactions',
    'product_protected': 'cross-product risk plus point Poisson, point gradient blocked from interactions',
}


class MatchedField(nn.Module):
    """Same components in every mode; only loss/routing and NB dispersion differ."""
    def __init__(self, feature_dim, context_dim, gene_ids, *, mode, rank=8, hidden_dim=32):
        super().__init__()
        if mode not in MODES: raise ValueError('unknown benchmark mode')
        self.mode = mode
        self.field = ConditionalInteractionField(feature_dim, context_dim, gene_ids,
            rank=rank, hidden_dim=hidden_dim)
        self.gene_ids = self.field.gene_ids
        # Saved with the state_dict so zero-step budget exits cannot be silently
        # published as fitted predictions after loading a checkpoint.
        self.register_buffer('_completed_steps', torch.zeros((), dtype=torch.int64))
        if mode == 'nb':
            # Deterministic allocation after the common field; no extra RNG draws.
            self.raw_inverse_dispersion = nn.Parameter(torch.zeros(len(self.gene_ids)))

    def relation_parameters(self): return self.field.relation_parameters()

    def level_parameters(self): return self.field.level_parameters()

    def dispersion_parameters(self):
        return (self.raw_inverse_dispersion,) if self.mode == 'nb' else ()

    def forward(self, image_features, image_context, *, support_ids, complete_support):
        output = self.field(image_features, image_context, support_ids=support_ids,
            complete_support=complete_support)
        q = output['conditional_interaction']
        output['empirical_log_mean'] = (q.detach() if self.mode in PROTECTED else q) + \
            output['spot_level'] + output['gene_level']
        output['mode'] = self.mode
        output['point_status'] = 'empirical_readout_check_fit_status' if self.mode in POINT else 'untrained_do_not_release'
        if self.mode == 'nb':
            output['inverse_dispersion'] = F.softplus(self.raw_inverse_dispersion) + 1e-8
        return output


def _counts(counts, shape):
    if not isinstance(counts, torch.Tensor) or counts.shape != shape or counts.dtype == torch.bool or counts.is_complex():
        raise ValueError('counts must be a real integer tensor matching labeled support')
    if not torch.isfinite(counts).all() or (counts < 0).any() or (counts > 2**50).any() or (counts != counts.round()).any():
        raise ValueError('finite nonnegative exact integer counts within 2**50 required')


def point_nb_loss(log_mean, counts, inverse_dispersion):
    """Mean NB NLL; Var(Y)=mu+mu^2/r. r is learned from train data only."""
    if not isinstance(log_mean, torch.Tensor) or log_mean.ndim != 2 or not log_mean.is_floating_point() or not log_mean.numel() or not torch.isfinite(log_mean).all():
        raise ValueError('finite floating [spot,gene] log means required')
    _counts(counts, log_mean.shape)
    r = inverse_dispersion
    if not isinstance(r, torch.Tensor) or r.shape != (log_mean.shape[1],) or not r.is_floating_point() or not torch.isfinite(r).all() or (r <= 0).any():
        raise ValueError('positive finite inverse dispersion per gene required')
    y = counts.detach().to(device=log_mean.device, dtype=torch.float64)
    eta = log_mean.to(torch.float64)
    r = r.to(device=eta.device, dtype=torch.float64)
    log_denominator = torch.logaddexp(r.log()[None, :], eta)
    log_probability = torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1) + \
        r * (r.log() - log_denominator) + y * (eta - log_denominator)
    if not torch.isfinite(log_probability).all(): raise ValueError('NB arithmetic overflow; no clipping')
    return -log_probability.mean()


def _prepare(sections, contract, artifact_id, device, max_quartets):
    audit = audit_contract(contract)
    nodes = {a['artifact_id']: a for a in contract['artifacts']}
    if artifact_id != contract['prediction_artifact'] or artifact_id not in nodes or nodes[artifact_id]['kind'] != 'train_fit':
        raise ValueError('exact predictor train_fit artifact required')
    if not isinstance(sections, (list, tuple)) or not sections or not all(isinstance(s, FeatureSection) for s in sections):
        raise ValueError('nonempty FeatureSection sequence required')
    if len({s.record_id for s in sections}) != len(sections): raise ValueError('duplicate numeric record')
    for s in sections:
        for value, name in ((s.feature_spot_ids, 'feature_spot_ids'), (s.count_spot_ids, 'count_spot_ids'),
                            (s.gene_ids, 'gene_ids'), (s.count_gene_ids, 'count_gene_ids')): _ids(value, name)
    groups = fit_row_groups(contract, artifact_id, [s.record_id for s in sections for _ in s.feature_spot_ids])
    records = {r['record_id']: r for r in contract['records']}
    prepared, support, cursor = [], {}, 0
    first = sections[0]
    for s in sections:
        record = records[s.record_id]
        if record['role'] != 'train' or record['section_id'] != s.section_id:
            raise ValueError('numeric section differs from its training record')
        if tuple(s.feature_spot_ids) != tuple(s.count_spot_ids) or tuple(s.gene_ids) != tuple(s.count_gene_ids):
            raise ValueError('feature/count ID order mismatch')
        if tuple(s.gene_ids) != tuple(first.gene_ids): raise ValueError('different fixed gene panels')
        if not isinstance(s.spot_edges, torch.Tensor) or not isinstance(s.gene_edges, torch.Tensor):
            raise ValueError('explicit tensor comparison graphs required')
        support[s.record_id] = _feature_support(s.features, s.context, record,
            s.feature_spot_ids, s.gene_ids, s.spot_edges, s.gene_edges)
        if s.features.shape[1] != first.features.shape[1] or s.context.shape != first.context.shape:
            raise ValueError('feature/context dimensions differ across sections')
        _counts(s.counts, (len(s.feature_spot_ids), len(s.gene_ids)))
        if s.design_origin not in {'preregistered', 'image_geometry_fixed_gene_graph'}:
            raise ValueError('RNA-adaptive quartet selection is forbidden')
        quads = cartesian_quads(s.spot_edges.to(device), s.gene_edges.to(device), max_quartets=max_quartets)
        patient = groups[cursor]; cursor += len(s.feature_spot_ids)
        prepared.append((s, patient, s.features.detach().to(device, torch.float64),
            s.context.detach().to(device, torch.float64), s.counts.detach().to(device, torch.float64), quads))
    return prepared, support, audit


def _common_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.field.state_dict().items():
        digest.update(name.encode()); digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _parameter_counts(model):
    relation = sum(p.numel() for p in model.relation_parameters())
    level = sum(p.numel() for p in model.level_parameters())
    extra = sum(p.numel() for p in model.dispersion_parameters())
    return {'common': relation + level, 'relation_active': relation,
        'level_active': level if model.mode in POINT else 0,
        'dispersion_extra': extra, 'allocated_total': relation + level + extra,
        'active_total': relation + (level if model.mode in POINT else 0) + extra}


def _mode_support(support, mode, has_fit):
    result = dict(support)
    connected = result.pop('point_release_allowed')
    result['connected_cartesian_design'] = connected
    result['point_release_allowed'] = has_fit and mode in POINT and (mode not in PROTECTED or connected)
    return result


def fit_n1_mode(sections, contract, artifact_id, *, mode, max_steps, max_wall_seconds,
                seed, device='cpu', rank=8, hidden_dim=32, learning_rate=.001,
                relation_weight=1., max_quartets=100_000, max_support=4096,
                max_total_support=262144):
    """One fixed fit, with no tuning or held-out-label access.

    Whole sections and fixed Cartesian quartets; patient-equal outer mean.
    Within patients, quartet-count and spot*gene-count weighting respectively.
    Zero-information quartets are retained. Separate relation/level Adam states
    use the same learning rate in every mode. CUDA is supported but unverified
    on this workstation. Wall limits are cooperative between tensor operations.
    """
    start = time.monotonic()
    if mode not in MODES: raise ValueError('unknown benchmark mode')
    for value, label, integer in ((max_steps, 'max_steps', True), (max_wall_seconds, 'max_wall_seconds', False),
        (learning_rate, 'learning_rate', False), (relation_weight, 'relation_weight', False),
        (max_quartets, 'max_quartets', True), (max_support, 'max_support', True),
        (max_total_support, 'max_total_support', True)):
        _positive(value, label, integer)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError('seed must be an integer in [0,2**63)')
    target = torch.device(device)
    if target.type not in {'cpu', 'cuda'} or (target.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested CPU/CUDA unavailable; no fallback')
    prepared, support, audit = _prepare(sections, contract, artifact_id, target, max_quartets)
    first = sections[0]
    cuda_devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == 'cuda' else []
    trace = []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = MatchedField(first.features.shape[1], first.context.numel(), first.gene_ids,
            mode=mode, rank=rank, hidden_dim=hidden_dim).double().to(target)
        initial_hash = _common_hash(model)
        relation_parameters = list(model.relation_parameters())
        level_parameters = list(model.level_parameters()) + list(model.dispersion_parameters())
        rel_optimizer = torch.optim.Adam(relation_parameters, lr=learning_rate)
        level_optimizer = torch.optim.Adam(level_parameters, lr=learning_rate)
        patients = sorted({p for _, p, *_ in prepared})
        for step in range(max_steps):
            if time.monotonic() - start >= max_wall_seconds: break
            rel_optimizer.zero_grad(set_to_none=True); level_optimizer.zero_grad(set_to_none=True)
            relation_items, point_items, zero_information = [], [], 0
            aborted = False
            for s, patient, features, context, counts, quads in prepared:
                if time.monotonic() - start >= max_wall_seconds:
                    aborted = True; break
                out = model(features, context, support_ids=s.feature_spot_ids, complete_support=True)
                if mode in CONDITIONAL:
                    result = conditional_composite_loss(out['interaction_scores'], counts, quads,
                        [patient] * len(features), [s.section_id] * len(features), design_origin=s.design_origin,
                        max_support=max_support, max_total_support=max_total_support)
                    relation_items.append((patient, result['loss'], len(quads)))
                    zero_information += result['n_zero_information']
                elif mode in PRODUCT:
                    i, j, g, k = quads.unbind(dim=1)
                    four = torch.stack((counts[i, g], counts[i, k], counts[j, g], counts[j, k]), dim=1).reshape(-1, 2, 2)
                    result = product_moment_loss(quad_log_odds(out['interaction_scores'], quads), four)
                    relation_items.append((patient, result['loss_per_quad'].mean(), len(quads)))
                    zero_information += int(result['both_products_zero'].sum())
                if mode in POINT:
                    point = point_nb_loss(out['empirical_log_mean'], counts, out['inverse_dispersion']) if mode == 'nb' else \
                        point_poisson_loss(out['empirical_log_mean'], counts, [patient] * len(features))
                    point_items.append((patient, point, counts.numel()))
            if aborted: break
            relation_loss = _patient_mean(relation_items) if relation_items else None
            point_loss = _patient_mean(point_items) if point_items else None
            total = (relation_weight * relation_loss if relation_loss is not None else 0) + \
                (point_loss if point_loss is not None else 0)
            if not torch.isfinite(total): raise ValueError('nonfinite objective')
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('nonfinite gradient; update refused')
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if time.monotonic() - start >= max_wall_seconds: break
            rel_optimizer.step(); level_optimizer.step()
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('nonfinite parameter after update; model refused')
            model._completed_steps.fill_(step + 1)
            trace.append({'step': step + 1, 'objective': float(total.detach().cpu()),
                'relation_loss': float(relation_loss.detach().cpu()) if relation_loss is not None else None,
                'point_loss': float(point_loss.detach().cpu()) if point_loss is not None else None,
                'n_zero_information': zero_information if relation_items else None,
                'patient_weights': {p: 1 / len(patients) for p in patients},
                'elapsed_seconds': time.monotonic() - start})
    model.zero_grad(set_to_none=True)
    return {'model': model, 'mode': mode, 'objective_definition': OBJECTIVES[mode], 'trace': trace,
        'status': 'completed' if len(trace) == max_steps else 'budget_exhausted', 'steps_completed': len(trace),
        'common_initial_sha256': initial_hash, 'parameter_counts': _parameter_counts(model),
        'support_audit': {rid: _mode_support(value, mode, bool(trace)) for rid, value in support.items()},
        'contract_audit': audit, 'elapsed_seconds': time.monotonic() - start,
        'configuration': dict(mode=mode, max_steps=max_steps, max_wall_seconds=max_wall_seconds,
            seed=seed, device=str(target), rank=rank, hidden_dim=hidden_dim, learning_rate=learning_rate,
            relation_weight=relation_weight, max_quartets=max_quartets, max_support=max_support,
            max_total_support=max_total_support),
        'weighting': 'patients equal; within patient fixed quartet count and spot-gene cell count',
        'limits': ['cooperative wall limit; active operations may overrun',
            'support hash proves declaration consistency only', 'not an official competitor reproduction',
            'no scientific validity, novelty, or cross-hardware determinism claimed']}


def run_n1_comparison(sections, contract, artifact_id, *, modes=DEFAULT_MODES,
                      max_steps, max_wall_seconds, seed, max_total_wall_seconds=None, **kwargs):
    """One shared fixed configuration per mode; no adaptive tuning or ranking.

    max_wall_seconds is per mode; the total defaults to its product with mode
    count. Partial/shortened fits are disclosed and cannot imply a fair winner.
    """
    start = time.monotonic()
    if not isinstance(modes, (tuple, list)) or not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError('unique explicit supported modes required')
    _positive(max_wall_seconds, 'max_wall_seconds')
    total_budget = max_wall_seconds * len(modes) if max_total_wall_seconds is None else max_total_wall_seconds
    _positive(total_budget, 'max_total_wall_seconds')
    fits, skipped = {}, []
    for mode in modes:
        remaining = total_budget - (time.monotonic() - start)
        if remaining <= 0:
            skipped.append(mode); continue
        fits[mode] = fit_n1_mode(sections, contract, artifact_id, mode=mode, max_steps=max_steps,
            max_wall_seconds=min(max_wall_seconds, remaining), seed=seed, **kwargs)
    initialization_matched = len({r['common_initial_sha256'] for r in fits.values()}) <= 1
    complete = not skipped and all(r['status'] == 'completed' for r in fits.values())
    return {'fits': fits, 'skipped_modes': skipped, 'status': 'completed' if complete else 'budget_exhausted',
        'common_initialization_matched': initialization_matched,
        'all_requested_steps_completed': complete, 'elapsed_seconds': time.monotonic() - start,
        'max_total_wall_seconds': total_budget, 'scope': 'matched implementation comparison; no scientific winner inferred'}


@torch.no_grad()
def predict_n1_mode(model, image_features, image_context, *, record, spot_ids,
                    gene_ids, spot_edges, gene_edges):
    """Feature-only output; relation-only modes never release untrained levels.

    Protected levels additionally require connected comparison support. Fully
    point-supervised Poisson/NB/joint fields do not require comparison-graph
    connectivity: their point objective supervises all cells directly.
    """
    if not isinstance(model, MatchedField): raise ValueError('MatchedField required')
    if int(model._completed_steps) < 1:
        raise ValueError('model has no completed optimizer step; initialization is not a fitted prediction')
    support = _feature_support(image_features, image_context, record, spot_ids, gene_ids,
        spot_edges, gene_edges)
    if tuple(gene_ids) != model.gene_ids: raise ValueError('prediction gene order differs')
    parameter = next(model.parameters())
    output = model(image_features.to(parameter.device, torch.float64),
        image_context.to(parameter.device, torch.float64), support_ids=spot_ids, complete_support=True)
    release = model.mode in POINT and (model.mode not in PROTECTED or support['point_release_allowed'])
    if not release:
        for key in ('empirical_log_mean', 'spot_level', 'gene_level'): output.pop(key)
        output['point_status'] = 'withheld_untrained_or_disconnected_protected_readout'
    else:
        output['point_status'] = 'empirical_fitted_readout_no_absolute_truth_guarantee'
    output['point_release_conditions'] = {'mode_has_point_supervision': model.mode in POINT,
        'protected_requires_connected_design': model.mode in PROTECTED, 'released': release,
        'absolute_truth_identified': False}
    output['support_audit'] = _mode_support(support, model.mode, True)
    return output
