"""Bounded whole-section N1 feature fitting, not a scientific experiment runner.

No downloads, learned preprocessing, encoder, calibration, or RNA at inference.
Support hashes check ordered declarations, NOT the completeness/identity of a
physical slide or actual H&E-only feature provenance. Those require source audit.
Wall time is cooperative: an already running tensor operation cannot be aborted.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import time

import torch

if __package__:
    from .method_contract import UNKNOWN, audit_contract, fit_row_groups
    from .n1_conditional_field import (ConditionalInteractionField, cartesian_quads,
        conditional_composite_loss, point_poisson_loss)
else:
    from method_contract import UNKNOWN, audit_contract, fit_row_groups
    from n1_conditional_field import (ConditionalInteractionField, cartesian_quads,
        conditional_composite_loss, point_poisson_loss)


@dataclass
class FeatureSection:
    record_id: str
    section_id: str
    features: torch.Tensor
    context: torch.Tensor
    counts: torch.Tensor
    feature_spot_ids: tuple
    count_spot_ids: tuple
    gene_ids: tuple
    count_gene_ids: tuple
    spot_edges: torch.Tensor
    gene_edges: torch.Tensor
    design_origin: str = 'image_geometry_fixed_gene_graph'


def _ids(values, label):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f'{label} requires an ordered nonempty ID sequence')
    if any(not isinstance(v, str) or v != v.strip() or v.lower() in UNKNOWN for v in values):
        raise ValueError(f'{label} contains unknown/empty IDs')
    if len(values) != len(set(values)):
        raise ValueError(f'{label} contains duplicate IDs')
    return tuple(values)


def support_sha256(record_id, section_id, spot_ids, gene_ids):
    """Ordered support identity hash; not a hash of image content or raw RNA."""
    _ids([record_id], 'record_id'); _ids([section_id], 'section_id')
    payload = [record_id, section_id, _ids(spot_ids, 'spot_ids'), _ids(gene_ids, 'gene_ids')]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def _connected(size, edges):
    if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges):
        raise ValueError('nonempty [E,2] edge tensor required')
    if edges.dtype not in (torch.int32, torch.int64):
        raise ValueError('edges must contain integer indices')
    adjacent = [set() for _ in range(size)]
    for a, b in edges.detach().cpu().tolist():
        if min(a, b) < 0 or max(a, b) >= size or a == b or b in adjacent[a]:
            raise ValueError('invalid, self, or duplicate/reverse edge')
        adjacent[a].add(b); adjacent[b].add(a)
    seen, pending = {0}, [0]
    while pending:
        for node in adjacent[pending.pop()] - seen:
            seen.add(node); pending.append(node)
    return len(seen) == size


def _feature_support(features, context, record, spot_ids, gene_ids, spot_edges, gene_edges):
    spots, genes = _ids(spot_ids, 'spot_ids'), _ids(gene_ids, 'gene_ids')
    if record.get('complete_support') is not True:
        raise ValueError('complete fixed support must be explicitly declared')
    actual = support_sha256(record['record_id'], record['section_id'], spots, genes)
    if record.get('support_sha256') != actual:
        raise ValueError('ordered support differs from the record support_sha256')
    if not isinstance(features, torch.Tensor) or not isinstance(context, torch.Tensor):
        raise ValueError('features and context must be tensors')
    if features.ndim != 2 or features.shape[0] != len(spots) or len(spots) < 2 or features.shape[1] < 1:
        raise ValueError('feature rows and complete spot IDs differ')
    if context.ndim != 1 or context.numel() < 1 or len(genes) < 2:
        raise ValueError('nonempty image context and at least two genes required')
    if not torch.is_floating_point(features) or not torch.is_floating_point(context):
        raise ValueError('features and context must be floating tensors')
    if not torch.isfinite(features).all() or not torch.isfinite(context).all():
        raise ValueError('nonfinite features/context')
    spatial, genetic = _connected(len(spots), spot_edges), _connected(len(genes), gene_edges)
    if not isinstance(record.get('connected_design'), bool):
        raise ValueError('connected_design must explicitly declare True or False')
    connected = spatial and genetic
    if record['connected_design'] != connected:
        raise ValueError('declared connectivity differs from the full Cartesian graph design')
    return {'support_sha256': actual, 'point_release_allowed': connected,
        'n_spots': len(spots), 'n_genes': len(genes),
        'geometric_rank': (len(spots) - 1) * (len(genes) - 1) if connected else None,
        'scope': 'ordered declarations and geometric connectivity; not physical coverage, count information, or provenance proof'}


def _positive(value, label, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} must be finite and positive')
    if integer and not isinstance(value, int):
        raise ValueError(f'{label} must be an integer')
    return value


def _patient_mean(items):
    """Items are (canonical patient, section mean, predetermined mass)."""
    groups = defaultdict(list)
    for patient, mean, mass in items: groups[patient].append((mean, mass))
    return torch.stack([sum(value * (mass / sum(m for _, m in group)) for value, mass in group)
        for group in groups.values()]).mean()


def fit_n1_sections(sections, contract, artifact_id, *, max_steps, max_wall_seconds,
                    seed, device='cpu', rank=8, hidden_dim=32, relation_lr=.001,
                    level_lr=.001, max_quartets=100_000, max_support=4096,
                    max_total_support=262144):
    """Fit declared training records on complete section supports in float64.

    Equal patients; within patient equal fixed quartets for relation loss and
    equal spot-gene cells for point loss, including zero-information quartets.
    Independent Adam optimizers; point loss cannot update relation parameters.
    Initialization is seeded; bitwise equivalence across hardware is not claimed.
    Returns model, trace, actual steps/status, support audit, contract audit.
    The returned model is low-level; use predict_n1_features for gated release.
    """
    start = time.monotonic()
    for value, name, integer in [(max_steps, 'max_steps', True),
        (max_wall_seconds, 'max_wall_seconds', False), (relation_lr, 'relation_lr', False),
        (level_lr, 'level_lr', False), (max_quartets, 'max_quartets', True),
        (max_support, 'max_support', True), (max_total_support, 'max_total_support', True)]:
        _positive(value, name, integer)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63)')
    audit = audit_contract(contract)
    nodes = {a['artifact_id']: a for a in contract['artifacts']}
    if artifact_id not in nodes or nodes[artifact_id]['kind'] != 'train_fit':
        raise ValueError('this entry accepts train_fit only, never calibration/selection/test')
    if artifact_id != contract['prediction_artifact']:
        raise ValueError('artifact_id must be this contract exact prediction artifact')
    if not isinstance(sections, (tuple, list)) or not sections or not all(isinstance(s, FeatureSection) for s in sections):
        raise ValueError('nonempty FeatureSection sequence required')
    if len({s.record_id for s in sections}) != len(sections):
        raise ValueError('each source record must appear exactly once')
    rows = [s.record_id for s in sections for _ in s.feature_spot_ids]
    groups = fit_row_groups(contract, artifact_id, rows)
    records = {r['record_id']: r for r in contract['records']}
    target = torch.device(device)
    if target.type not in {'cpu', 'cuda'} or (target.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested CPU/CUDA device unavailable; no silent fallback')
    prepared, support_audit, cursor = [], {}, 0
    first = sections[0]
    for s in sections:
        record = records[s.record_id]
        if record['role'] != 'train' or record['section_id'] != s.section_id:
            raise ValueError('numeric section does not match its train record')
        feature_ids = _ids(s.feature_spot_ids, 'feature_spot_ids')
        count_ids = _ids(s.count_spot_ids, 'count_spot_ids')
        gene_ids = _ids(s.gene_ids, 'gene_ids')
        count_gene_ids = _ids(s.count_gene_ids, 'count_gene_ids')
        if feature_ids != count_ids or gene_ids != count_gene_ids:
            raise ValueError('feature/count spot or gene order differs')
        if tuple(s.gene_ids) != tuple(first.gene_ids):
            raise ValueError('all sections must share the ordered fixed gene panel')
        support_audit[s.record_id] = _feature_support(s.features, s.context, record,
            s.feature_spot_ids, s.gene_ids, s.spot_edges, s.gene_edges)
        if s.features.shape[1] != first.features.shape[1] or s.context.shape != first.context.shape:
            raise ValueError('feature/context dimensions must agree across sections')
        if not isinstance(s.counts, torch.Tensor) or s.counts.shape != (len(s.feature_spot_ids), len(s.gene_ids)):
            raise ValueError('counts shape differs from labeled support')
        if s.counts.dtype == torch.bool or s.counts.is_complex():
            raise ValueError('counts must be real integers, not Boolean or complex')
        if not torch.isfinite(s.counts).all() or (s.counts < 0).any() or (s.counts != s.counts.round()).any() or (s.counts > 2**50).any():
            raise ValueError('counts must be finite nonnegative exact integers within budget')
        if s.design_origin not in {'preregistered', 'image_geometry_fixed_gene_graph'}:
            raise ValueError('RNA-adaptive quartet selection is not permitted')
        q = cartesian_quads(s.spot_edges.to(target), s.gene_edges.to(target), max_quartets=max_quartets)
        patient = groups[cursor]; cursor += len(s.feature_spot_ids)
        prepared.append((s, patient, s.features.detach().to(target, torch.float64),
            s.context.detach().to(target, torch.float64), s.counts.detach().to(target, torch.float64), q))
    cuda_devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == 'cuda' else []
    trace = []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = ConditionalInteractionField(first.features.shape[1], first.context.numel(),
            first.gene_ids, rank=rank, hidden_dim=hidden_dim).double().to(target)
        relation_parameters, level_parameters = list(model.relation_parameters()), list(model.level_parameters())
        if {id(p) for p in relation_parameters} & {id(p) for p in level_parameters}:
            raise RuntimeError('relation and level parameters overlap')
        rel_opt = torch.optim.Adam(relation_parameters, lr=relation_lr)
        lvl_opt = torch.optim.Adam(level_parameters, lr=level_lr)
        patients = sorted(set(groups))
        for step in range(max_steps):
            if time.monotonic() - start >= max_wall_seconds: break
            rel_opt.zero_grad(set_to_none=True); lvl_opt.zero_grad(set_to_none=True)
            relation, point, zero_info, exhausted = [], [], 0, False
            for s, patient, features, context, counts, quads in prepared:
                if time.monotonic() - start >= max_wall_seconds:
                    exhausted = True; break
                output = model(features, context, support_ids=s.feature_spot_ids, complete_support=True)
                rel = conditional_composite_loss(output['interaction_scores'], counts, quads,
                    [patient] * len(features), [s.section_id] * len(features), design_origin=s.design_origin,
                    max_support=max_support, max_total_support=max_total_support)
                relation.append((patient, rel['loss'], len(quads)))
                point.append((patient, point_poisson_loss(output['empirical_log_mean'], counts,
                    [patient] * len(features)), counts.numel()))
                zero_info += rel['n_zero_information']
            if exhausted: break
            relation_loss, point_loss = _patient_mean(relation), _patient_mean(point)
            relation_loss.backward(); point_loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('nonfinite gradient; optimizer update refused')
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if time.monotonic() - start >= max_wall_seconds: break
            rel_opt.step(); lvl_opt.step()
            if target.type == 'cuda': torch.cuda.synchronize(target)
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('nonfinite parameter after optimizer update; invalid model not returned')
            trace.append({'step': step + 1, 'relation_loss': float(relation_loss.detach().cpu()),
                'point_loss': float(point_loss.detach().cpu()), 'n_zero_information': zero_info,
                'patient_weights': {p: 1 / len(patients) for p in patients},
                'elapsed_seconds': time.monotonic() - start})
    model.zero_grad(set_to_none=True)
    return {'model': model, 'trace': trace, 'steps_completed': len(trace),
        'status': 'completed' if len(trace) == max_steps else 'budget_exhausted',
        'elapsed_seconds': time.monotonic() - start, 'max_steps': max_steps,
        'max_wall_seconds': max_wall_seconds, 'seed': seed, 'device': str(target),
        'support_audit': support_audit, 'contract_audit': audit,
        'weighting': 'patient equal; within patient fixed quartet count / spot-gene cell count',
        'budget_scope': 'cooperative total-call wall time; initialization and active tensor operations may overrun',
        'evidence_scope': 'implementation only; declaration checks do not prove provenance or scientific validity'}


@torch.no_grad()
def predict_n1_features(model, image_features, image_context, *, record, spot_ids,
                        gene_ids, spot_edges, gene_edges):
    """H&E-feature-only release gate; no target counts or measured margins accepted.

    A disconnected design withholds every row/column/point head output. Even a
    connected design only permits empirical points, not identified absolute truth.
    """
    support = _feature_support(image_features, image_context, record, spot_ids, gene_ids,
        spot_edges, gene_edges)
    if tuple(gene_ids) != model.gene_ids:
        raise ValueError('prediction gene order differs from the trained panel')
    parameter = next(model.parameters())
    output = model(image_features.to(parameter.device, torch.float64),
        image_context.to(parameter.device, torch.float64), support_ids=spot_ids, complete_support=True)
    if not support['point_release_allowed']:
        for key in ('empirical_log_mean', 'spot_level', 'gene_level'): output.pop(key)
        output['point_status'] = 'withheld_disconnected_design'
    output['support_audit'] = support
    return output
