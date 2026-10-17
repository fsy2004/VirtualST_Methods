"""Finite raw full-table score with frozen population margins and exact adjoints.

This constructed-only interface releases no scientific invocation.  A completed
finite schedule does not certify global optimization or independent evidence.
"""
from collections import Counter
from dataclasses import asdict, dataclass, field
from time import perf_counter
import numpy as np
import torch

from .balance import BalanceOptions, BalanceError, balanced_log_probability
from .contract import RawMomentSection, ExpectedMomentSection, FrozenMargins
from .model import (CenteredKernelNet, EndpointTransposeDirectNet,
                    LearnedConstantAssociation, pair_logits)
from .scaler import HScaler
from ..h_only_arrangement_v001.kernel import prepare_overlap_kernel
from ..h_only_arrangement_v001.utils import plain


@dataclass(frozen=True)
class FitOptions:
    max_steps: int = 300
    max_seconds: float = 30.
    learning_rate: float = .02
    penalty: float = .0001
    width: int = 16
    rank: int = 2
    seed: int = 20261017
    balance_options: BalanceOptions = field(default_factory=BalanceOptions)

    def __post_init__(self):
        if (type(self.max_steps) is not int or not 0 <= self.max_steps <= 300
                or type(self.max_seconds) not in (int, float)
                or not np.isfinite(self.max_seconds) or not 0 <= self.max_seconds <= 30
                or self.learning_rate != .02 or self.penalty != .0001
                or self.width != 16 or self.rank != 2 or self.seed != 20261017
                or type(self.balance_options) is not BalanceOptions):
            raise ValueError('Fixed prospective finite optimizer contract required')


@dataclass
class AssociationFit:
    network: object
    scaler: HScaler
    status: str
    fit_info: dict
    cost: dict

    @property
    def resolved(self):
        return self.status == 'MAX_STEPS'

    def to_kernel(self, programs):
        if not self.resolved:
            raise ValueError('Unresolved finite fit cannot produce a deployment model')
        from .deployment import KernelModel
        deployment_info = {key: self.fit_info[key] for key in ('options', 'cost', 'status', 'evidence_kind')}
        deployment_info['source_boundary'] = {key: self.fit_info[key]
            for key in ('allowed_fit_sources', 'held_sources', 'H_identities')}
        deployment_info['input_ancestry'] = plain(self.scaler.metadata['input_ancestry'])
        deployment_info['fold_policy'] = [{
            **{key: value for key, value in p.items() if key in ('policy_id', 'fold_plan_identity',
                'edge_fold_ids', 'independence_kind', 'independence_statement')},
            'folds': [{key: value for key, value in f.items() if key in ('fold_id', 'score_refs',
                'train_refs', 'excluded_support_ids', 'independence_kind', 'independence_statement')}
                for f in p.get('fold_receipts', ())]}
            for p in self.fit_info.get('fold_policies', ())]
        return KernelModel(self.network, self.scaler, tuple(programs), deployment_info)


def fit_association(records, margins, *, scaler, kind='field', allowed_fit_sources,
                    held_sources=(), evidence_kind='constructed_oracle', options=None):
    started = perf_counter()
    options = FitOptions() if options is None else options
    if type(options) is not FitOptions or kind not in ('field', 'direct', 'constant'):
        raise ValueError('Explicit prospective model and FitOptions required')
    if type(scaler) is not HScaler:
        raise TypeError('Exact previously fitted H-only scaler required')
    scaler.validate_binding()
    records = tuple(records)
    allowed, held = tuple(allowed_fit_sources), tuple(held_sources)
    if (not records or set(allowed) & set(held) or not allowed
            or len(set(allowed)) != len(allowed)
            or len({r.section_id for r in records}) != len(records)
            or {r.source_group for r in records} != set(allowed)):
        raise ValueError('Exact nonempty disjoint fitting-source population required')
    target_type = ExpectedMomentSection if evidence_kind == 'constructed_oracle' else RawMomentSection
    if evidence_kind not in ('constructed_oracle', 'constructed') or any(type(r) is not target_type for r in records):
        raise TypeError('Constructed expected moments and empirical products have distinct evidence types')
    expected = {(r.section_id, r.image.identity) for r in records}
    supplied = {(r['section_id'], r['H_identity']) for r in scaler.metadata['fitting_records']}
    if (expected != supplied or set(allowed) != set(scaler.metadata['allowed_fit_sources'])
            or set(held) != set(scaler.metadata['held_sources'])
            or evidence_kind != scaler.metadata['evidence_kind']):
        raise ValueError('Scaler differs from exact fitting H population/boundary')
    if isinstance(margins, dict):
        if set(margins) != {r.section_id for r in records}:
            raise ValueError('Frozen margins must cover the original section population exactly')
        margins = tuple(margins[r.section_id] for r in records)
    else:
        margins = tuple(margins)
    if len(margins) != len(records):
        raise ValueError('One complete frozen margin object per original section required')
    sources = Counter(r.source_group for r in records)
    prepared = []
    information = 0.
    missing = 0
    original_edges = 0
    for record, margin in zip(records, margins):
        record.validate_binding()
        if type(margin) is not FrozenMargins:
            raise TypeError('Resolved typed frozen population margins required')
        margin.validate_for(record)
        if margin.evidence_kind != ('constructed_oracle' if target_type is ExpectedMomentSection else 'cross_fitted'):
            raise ValueError('Association score requires the matching frozen nuisance evidence type')
        kernel = prepare_overlap_kernel(record.image)
        X = torch.tensor(np.array(scaler.transform(record.image, kernel)), dtype=torch.float64)
        e = torch.tensor(np.array(record.edge_pairs), dtype=torch.long)
        k = torch.tensor(np.array(kernel.values(record.edge_pairs[:, 0], record.edge_pairs[:, 1])), dtype=torch.float64)
        table = torch.tensor(np.array(record.tables), dtype=torch.float64)
        weight = 1 / (len(sources) * sources[record.source_group] * len(e)) if len(e) else 0.
        missing += int(np.sum(~record.eligible)); original_edges += len(e)
        information += float(record.tables[record.eligible].sum())
        prepared.append((X, e, k, table, torch.tensor(np.array(margin.row), dtype=torch.float64),
                         torch.tensor(np.array(margin.column), dtype=torch.float64), weight))
    cost = {'association_fit_attempts': 1, 'initialized_models': 0, 'AdamW_updates': 0,
            'gradient_evaluations': 0, 'balancing': {}, 'seconds': 0., 'scaler_fits': 0}
    info = {'schema': 'relative_finite_association_fit.v1', 'kind': kind,
            'evidence_kind': evidence_kind, 'status': None, 'options': asdict(options),
            'allowed_fit_sources': list(allowed), 'held_sources': list(held),
            'H_identities': [r.image.identity for r in records],
            'margin_evidence': [m.evidence_kind for m in margins],
            'fold_policies': [plain(m.provenance) for m in margins if m.evidence_kind == 'cross_fitted'],
            'original_declared_edges': original_edges, 'missing_required_tables': missing,
            'score_weight_policy': 'source_equal_section_equal_original_edge_uniform',
            'explicit_L2': 'penalty*sum(theta**2)/2; AdamW weight_decay=0',
            'scientific_fit': False, 'finite_schedule_is_global_optimum': False}
    status = 'MISSING_REQUIRED_TABLE_UNRESOLVED' if missing else (
        'EMPTY_ORIGINAL_EDGE_POPULATION' if not original_edges else
        'ZERO_PRODUCT_INFORMATION_UNRESOLVED' if information <= 0 else None)
    if status:
        cost['seconds'] = perf_counter() - started
        info.update(status=status, cost=cost)
        return AssociationFit(None, scaler, status, info, cost)
    kwargs = dict(input_dim=scaler.descriptor_dim, n_genes=records[0].image.n_genes,
                  width=options.width, seed=options.seed)
    if kind == 'field':
        network = CenteredKernelNet(**kwargs, rank=options.rank)
    elif kind == 'direct':
        network = EndpointTransposeDirectNet(**kwargs)
    else:
        network = LearnedConstantAssociation(n_genes=records[0].image.n_genes, seed=options.seed)
    cost['initialized_models'] = 1
    optimizer = torch.optim.AdamW(network.parameters(), lr=options.learning_rate, weight_decay=0.)
    history = []

    def objective():
        loss = next(network.parameters()).sum() * 0.
        for X, edges, k, table, row, column, weight in prepared:
            if not len(edges):
                continue
            B = pair_logits(network, X, edges, k)
            logP = balanced_log_probability(B, row, column, options=options.balance_options,
                                            ledger=cost['balancing'])
            loss = loss - weight * (table * logP).sum()
        penalty = options.penalty * sum(p.square().sum() for p in network.parameters()) / 2.
        return loss + penalty, loss

    status = 'MAX_STEPS'
    try:
        for _ in range(options.max_steps):
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            optimizer.zero_grad(set_to_none=True)
            loss, raw = objective()
            if not torch.isfinite(loss):
                status = 'NONFINITE_OBJECTIVE_UNRESOLVED'; break
            loss.backward(); cost['gradient_evaluations'] += 1
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in network.parameters()):
                status = 'NONFINITE_GRADIENT_UNRESOLVED'; break
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            optimizer.step(); cost['AdamW_updates'] += 1
            if any(not torch.isfinite(p).all() for p in network.parameters()):
                status = 'NONFINITE_UPDATE_UNRESOLVED'; break
            history.append({'update': cost['AdamW_updates'], 'pre_update_raw_score': float(raw.detach()),
                            'pre_update_objective': float(loss.detach())})
        if status == 'MAX_STEPS':
            with torch.no_grad():
                final, raw = objective()
            if not torch.isfinite(final):
                status = 'NONFINITE_FINAL_UNRESOLVED'
            else:
                info['final_objective'] = float(final); info['final_raw_score'] = float(raw)
    except (BalanceError, FloatingPointError, RuntimeError) as exc:
        status = 'NUMERICAL_UNRESOLVED'
        info['failure'] = {'type': type(exc).__name__, 'message': str(exc),
                           'receipt': getattr(exc, 'receipt', None)}
    cost['seconds'] = perf_counter() - started
    if cost['seconds'] > options.max_seconds:
        status = 'TIME_CAP_UNRESOLVED'
    info.update(status=status, cost=cost, history=history,
                parameter_count=sum(p.numel() for p in network.parameters()))
    return AssociationFit(network, scaler, status, info, cost)
