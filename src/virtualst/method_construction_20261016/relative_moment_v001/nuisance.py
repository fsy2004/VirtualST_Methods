"""Predetermined complementary-field raw pair-margin regression.

These models and predictions are fitting/evaluation artifacts. They are never
part of the H-only deployment kernel. Independence is a caller declaration,
checked against identities and excluded supports, not inferred from a buffer.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from ..h_only_arrangement_v001.kernel import prepare_overlap_kernel
from ..h_only_arrangement_v001.scaler import HScaler
from ..h_only_arrangement_v001.utils import digest, frozen, plain, readonly
from .contract import (RawMomentSection, FrozenMargins, _edges, _read_archive,
                       _write_archive, cross_fitted_margins)


def _text(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError('Exact nonempty trimmed identity required')
    return value


def _refs(values):
    result = tuple(tuple(v) for v in values)
    if (any(len(v) != 2 or not isinstance(v[0], str) or type(v[1]) is not int or v[1] < 0 for v in result)
            or len(set(result)) != len(result)):
        raise ValueError('Unique (section_id, exact integer edge_index) references required')
    return result


@dataclass(frozen=True, slots=True)
class FoldSpec:
    fold_id: str
    score_refs: tuple
    train_refs: tuple
    independence_kind: str = 'independent_fields'
    independent_field_ids: tuple = ()
    excluded_support_ids: tuple = ()
    independence_statement: str = ''

    def __post_init__(self):
        _text(self.fold_id); _text(self.independence_statement)
        score, train = _refs(self.score_refs), _refs(self.train_refs)
        fields = tuple(tuple(v) for v in self.independent_field_ids)
        excluded = tuple(tuple(v) for v in self.excluded_support_ids)
        if (not score or set(score) & set(train)
                or self.independence_kind not in ('independent_fields', 'buffer_support_exclusion')
                or any(len(v) != 2 or any(not isinstance(x, str) or not x or x != x.strip() for x in v)
                       for v in fields + excluded)
                or len(set(fields)) != len(fields) or len({v[0] for v in fields}) != len(fields)
                or len(set(excluded)) != len(excluded)):
            raise ValueError('Explicit disjoint fold references, field labels and dependence declaration required')
        object.__setattr__(self, 'score_refs', score); object.__setattr__(self, 'train_refs', train)
        object.__setattr__(self, 'independent_field_ids', fields)
        object.__setattr__(self, 'excluded_support_ids', excluded)


@dataclass(frozen=True, slots=True, eq=False)
class PredeterminedFoldPlan:
    images: Mapping
    edge_pairs: Mapping
    folds: tuple[FoldSpec, ...]
    policy_id: str
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        _text(self.policy_id)
        if not isinstance(self.images, Mapping) or not isinstance(self.edge_pairs, Mapping):
            raise TypeError('H-only section and edge mappings required before RNA')
        images, edges = dict(self.images), {}
        if not images or set(images) != set(self.edge_pairs):
            raise ValueError('Same nonempty exact H section and edge keys required')
        for key, image in images.items():
            if type(image) is not HOnlySection:
                raise TypeError('Fold plans consume exact count-free HOnlySection objects only')
            if key != image.section_id:
                raise ValueError('Plan keys must equal section identities')
            edges[key], _ = _edges(image, self.edge_pairs[key])
        first = next(iter(images.values()))
        if any((v.gene_ids, v.assay, v.feature_producer_id, v.features.shape[1], v.graph_rule) !=
               (first.gene_ids, first.assay, first.feature_producer_id, first.features.shape[1], first.graph_rule)
               for v in images.values()):
            raise ValueError('Common feature/gene/assay/graph schema required')
        folds = tuple(self.folds)
        if (not folds or len(folds) > 2 or any(type(f) is not FoldSpec for f in folds)
                or len({f.fold_id for f in folds}) != len(folds)):
            raise ValueError('One or two unique predetermined finite FoldSpec objects required')
        population = {(key, i) for key, value in edges.items() for i in range(len(value))}
        scored = []
        for fold in folds:
            if not set(fold.score_refs + fold.train_refs) <= population:
                raise ValueError('Every fold reference must belong to the original edge catalogue')
            scored.extend(fold.score_refs)
            def endpoints(refs):
                return {(key, images[key].support_ids[int(i)]) for key, e in refs for i in edges[key][e]}
            score_supports, train_supports = endpoints(fold.score_refs), endpoints(fold.train_refs)
            excluded = set(fold.excluded_support_ids)
            if any(k not in images or s not in images[k].support_ids for k, s in excluded):
                raise ValueError('Every declared buffer support must exist in the H-only plan')
            if train_supports & (score_supports | excluded):
                raise ValueError('Nuisance RNA training intersects scored endpoints or declared dependence buffer')
            # Reused H input/support identities cannot evade support exclusion by
            # being relabelled as another section.
            def physical(supports):
                return {(images[k].input_identity, s) for k, s in supports}
            if physical(train_supports) & physical(score_supports | excluded):
                raise ValueError('Aliased H/support identities cross the RNA exclusion boundary')
            if fold.independence_kind == 'independent_fields':
                labels = dict(fold.independent_field_ids)
                involved = {k for k, _ in fold.score_refs + fold.train_refs}
                if not involved <= set(labels) or not set(labels) <= set(images):
                    raise ValueError('Independent-field labels required for every involved section')
                score_fields = {labels[k] for k, _ in fold.score_refs}
                train_fields = {labels[k] for k, _ in fold.train_refs}
                score_inputs = {images[k].input_identity for k, _ in fold.score_refs}
                train_inputs = {images[k].input_identity for k, _ in fold.train_refs}
                if score_fields & train_fields or score_inputs & train_inputs:
                    raise ValueError('Scoring/training fields or H input identities overlap')
        if len(scored) != len(set(scored)) or set(scored) != population:
            raise ValueError('Every original edge must keep exactly one score-fold assignment')
        object.__setattr__(self, 'images', frozen(images)); object.__setattr__(self, 'edge_pairs', frozen(edges))
        object.__setattr__(self, 'folds', folds)
        object.__setattr__(self, 'identity', digest(self.metadata()))
        names = ('images', 'edge_pairs', 'folds', 'policy_id', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def metadata(self):
        return {'schema': 'relative_predetermined_H_ID_fold_plan.v1', 'policy_id': self.policy_id,
            'sections': {k: {'H_identity': v.identity, 'edge_pairs': self.edge_pairs[k].tolist()}
                         for k, v in self.images.items()}, 'folds': [asdict(f) for f in self.folds]}

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Predetermined fold plan replaced after H-only binding')
        for image in self.images.values():
            image.validate_binding()


@dataclass(frozen=True, slots=True)
class CrossfitOptions:
    max_steps: int = 40
    max_seconds: float = 30.
    lr: float = .02
    penalty: float = .0001
    width: int = 8
    seed: int = 20261017
    source_intercepts: bool = False

    def __post_init__(self):
        if (type(self.max_steps) is not int or not 1 <= self.max_steps <= 40
                or type(self.width) is not int or not 1 <= self.width <= 64
                or type(self.seed) is not int or type(self.source_intercepts) is not bool
                or not np.isfinite([self.max_seconds, self.lr, self.penalty]).all()
                or not 0 < self.max_seconds <= 30 or self.lr <= 0 or self.penalty < 0):
            raise ValueError('Finite nuisance budget: at most forty fixed updates per fold, no tuning')


class DirectionalPairNet(nn.Module):
    """One shared pair softmax evaluated in both endpoint orders."""
    def __init__(self, input_dim, n_genes, *, width=8, seed=20261017, source_ids=()):
        super().__init__()
        if (type(input_dim) is not int or not 1 <= input_dim <= 4096
                or type(n_genes) is not int or not 1 <= n_genes <= 1024
                or type(width) is not int or not 1 <= width <= 64
                or len(source_ids) > 1024 or len(set(source_ids)) != len(source_ids)):
            raise ValueError('Bounded explicit directional pair architecture required')
        for source in source_ids:
            _text(source)
        self.input_dim, self.n_genes, self.width = input_dim, n_genes, width
        self.source_ids = tuple(source_ids)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(2 * input_dim, width, dtype=torch.float64), nn.SiLU(),
                nn.Linear(width, width, dtype=torch.float64), nn.SiLU(),
                nn.Linear(width, n_genes, dtype=torch.float64))
        self.source_bias = nn.Parameter(torch.zeros((len(self.source_ids), n_genes), dtype=torch.float64))

    def forward(self, left, right, source_indices=None):
        logits = self.net(torch.cat((left, right), dim=-1))
        if self.source_ids:
            if source_indices is None:
                raise ValueError('Declared fitting-source intercept indices required')
            logits = logits + self.source_bias[source_indices]
        return logits

    def snapshot(self):
        return {'architecture': {'input_dim': self.input_dim, 'n_genes': self.n_genes,
                'width': self.width, 'source_ids': self.source_ids},
                'state': {key: readonly(value.detach().cpu().numpy()) for key, value in self.state_dict().items()}}


def raw_margin_ce(logits, reverse_logits, row_targets, column_targets, weights):
    """No observed-total normalization: gradients are T*q minus raw targets."""
    tensors = (logits, reverse_logits, row_targets, column_targets, weights)
    if any(v.device.type != 'cpu' or v.dtype != torch.float64 for v in tensors):
        raise ValueError('CPU float64 raw marginal objective required')
    if (logits.ndim != 2 or logits.shape != reverse_logits.shape
            or logits.shape != row_targets.shape or logits.shape != column_targets.shape
            or weights.shape != logits.shape[:1] or row_targets.requires_grad or column_targets.requires_grad
            or weights.requires_grad or any(not torch.isfinite(v).all() for v in tensors)
            or torch.any(row_targets < 0) or torch.any(column_targets < 0) or torch.any(weights <= 0)
            or not torch.equal(row_targets.sum(-1), column_targets.sum(-1))):
        raise ValueError('Finite raw row/column product targets and fixed positive edge weights required')
    return -(weights[:, None] * (row_targets * torch.log_softmax(logits, dim=-1)
            + column_targets * torch.log_softmax(reverse_logits, dim=-1))).sum()


@dataclass(frozen=True, slots=True, eq=False)
class PairMarginArtifact:
    status: str
    margins: Mapping
    models: Mapping
    cost: Mapping
    fit_info: Mapping

    def __post_init__(self):
        if self.status != 'RESOLVED' and self.margins:
            raise ValueError('Unresolved nuisance fitting cannot expose fallback or partial frozen margins')
        for name in ('margins', 'models', 'cost', 'fit_info'):
            object.__setattr__(self, name, frozen(getattr(self, name)))

    costs = property(lambda self: self.cost)

    def save(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        arrays, models = {}, []
        for index, (fold_id, snapshot) in enumerate(self.models.items()):
            keys = {}
            for number, (key, value) in enumerate(snapshot['state'].items()):
                member = f'model_{index}_{number}'; arrays[member] = value; keys[key] = member
            models.append({'fold_id': fold_id, 'architecture': plain(snapshot['architecture']), 'state_keys': keys})
        metadata = {'schema': 'relative_separate_nuisance_artifact.v1', 'status': self.status,
            'cost': plain(self.cost), 'fit_info': plain(self.fit_info), 'models': models, 'predictions': []}
        if arrays:
            path = directory / 'nuisance_models.npz'
            metadata['arrays'] = _write_archive(path, arrays)
            metadata['archive_sha256'] = sha256(path.read_bytes()).hexdigest()
        for index, (key, margin) in enumerate(self.margins.items()):
            member = f'prediction_{index}'; margin.save(directory / member)
            metadata['predictions'].append({'section_id': key, 'directory': member, 'identity': margin.identity})
        metadata['metadata_hash'] = digest(metadata)
        path = directory / 'nuisance.json'
        path.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False), encoding='utf-8')
        return path

    @classmethod
    def load(cls, directory):
        directory = Path(directory); path = directory / 'nuisance.json'
        if path.stat().st_size > 8 * 1024 ** 2:
            raise ValueError('Nuisance metadata cap exceeded before parsing')
        record = json.loads(path.read_text(encoding='utf-8'))
        if (record.pop('metadata_hash', None) != digest(record)
                or record.pop('schema', None) != 'relative_separate_nuisance_artifact.v1'):
            raise ValueError('Separate nuisance metadata integrity/schema mismatch')
        arrays = {}
        if 'arrays' in record:
            archive = directory / 'nuisance_models.npz'
            if archive.stat().st_size > 64 * 1024 ** 2:
                raise ValueError('Nuisance archive cap exceeded before hashing')
            if sha256(archive.read_bytes()).hexdigest() != record.pop('archive_sha256'):
                raise ValueError('Nuisance archive integrity mismatch')
            arrays = _read_archive(archive, record.pop('arrays'))
        models = {}
        used_members = []
        for entry in record.pop('models'):
            if entry['fold_id'] in models:
                raise ValueError('Duplicate nuisance fold model identity')
            state = {key: arrays[member] for key, member in entry['state_keys'].items()}
            used_members.extend(entry['state_keys'].values())
            architecture = entry['architecture']
            probe = DirectionalPairNet(**architecture)
            expected = probe.state_dict()
            if set(state) != set(expected) or any(state[k].shape != tuple(expected[k].shape)
                    or not np.isfinite(state[k]).all() for k in state):
                raise ValueError('Nuisance model architecture/state mismatch')
            models[entry['fold_id']] = {'architecture': architecture, 'state': state}
        if len(set(used_members)) != len(used_members) or set(used_members) != set(arrays):
            raise ValueError('Nuisance archive contains missing, reused or extra state members')
        margins = {}
        for index, entry in enumerate(record.pop('predictions')):
            if entry['directory'] != f'prediction_{index}' or entry['section_id'] in margins:
                raise ValueError('Nuisance prediction member/identity mismatch')
            margin = FrozenMargins.load(directory / entry['directory'])
            if margin.identity != entry['identity'] or margin.section_id != entry['section_id']:
                raise ValueError('Nuisance prediction binding mismatch')
            margins[entry['section_id']] = margin
        return cls(margins=margins, models=models, **record)


def fit_nuisance(records, plan, *, scaler, allowed_fit_sources, held_sources=(), options=None,
                 evidence_kind='constructed'):
    """Fit every declared complementary fold once; failures preserve the population."""
    if type(plan) is not PredeterminedFoldPlan or type(scaler) is not HScaler:
        raise TypeError('Exact predetermined H-only plan and fit-only HScaler required')
    plan.validate_binding(); scaler.validate_binding()
    options = CrossfitOptions() if options is None else options
    if type(options) is not CrossfitOptions:
        raise TypeError('Exact fixed CrossfitOptions required')
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Explicit source sequences required')
    allowed, held = tuple(allowed_fit_sources), tuple(held_sources)
    records = tuple(records)
    if (evidence_kind != 'constructed' or not records or len(set(allowed)) != len(allowed)
            or not allowed or len(set(held)) != len(held) or set(allowed) & set(held)
            or any(type(r) is not RawMomentSection for r in records)):
        raise ValueError('Constructed raw sections and disjoint explicit fitting/held source boundary required')
    bank = {r.section_id: r for r in records}
    if (len(bank) != len(records) or set(bank) != set(plan.images)
            or {r.source_group for r in records} != set(allowed)
            or set(scaler.metadata['allowed_fit_sources']) != set(allowed)
            or set(scaler.metadata['held_sources']) != set(held)
            or scaler.metadata['evidence_kind'] != evidence_kind
            or {(v['section_id'], v['H_identity']) for v in scaler.metadata['fitting_records']} !=
               {(r.section_id, r.image.identity) for r in records}):
        raise ValueError('Exact complete raw section bank and fit-only scaler source boundary required')
    for key, record in bank.items():
        record.validate_binding()
        if (record.image.identity != plan.images[key].identity
                or not np.array_equal(record.edge_pairs, plan.edge_pairs[key])):
            raise ValueError('Raw section H/edge identity differs from predetermined plan')
    # One truth input can contain explicit mixing blocks, but cannot masquerade
    # as independent fields merely by changing section labels.
    for fold in plan.folds:
        if fold.independence_kind == 'independent_fields':
            def truth_ids(refs):
                return {a.input_id for key, _ in refs for a in bank[key].input_ancestry
                        if a.modality == 'training_truth'}
            if truth_ids(fold.score_refs) & truth_ids(fold.train_refs):
                raise ValueError('Independent-field fold aliases the scored RNA input identity')
    cost = {'nuisance_fit_attempts': 0, 'nuisance_models': 0, 'nuisance_optimizer_updates': 0,
            'fit_seconds': 0., 'prediction_seconds': 0., 'fold_receipts': []}
    info = {'schema': 'relative_raw_crossfit_pair_margin_fit.v1', 'scientific_result': False,
        'evidence_kind': evidence_kind, 'plan_identity': plan.identity, 'plan': plan.metadata(),
        'scaler_identity': scaler.identity, 'options': asdict(options),
        'allowed_fit_sources': allowed, 'held_sources': held,
        'objective': 'raw_weighted_row_Yi_times_Nj_and_reverse_Ni_times_Yj_CE_plus_explicit_L2',
        'weight_policy': 'fold_source_equal_section_equal_original_edge_uniform',
        'numerical_resolution_is_not_optimizer_optimality': True}
    started = perf_counter(); models = {}; predictions = {}; ancestors = {}; edge_folds = {}
    def result(status, reason=None):
        cost['fit_seconds'] = perf_counter() - started - cost['prediction_seconds']
        if reason is not None:
            info['failure_reason'] = reason
        return PairMarginArtifact(status, {}, models, cost, info)
    if any(not len(r.edge_pairs) or not r.eligible.all() for r in records):
        return result('UNRESOLVED', 'Empty catalogue or missing required full-G table; no subset or imputation')
    descriptors = {key: scaler.transform(image, prepare_overlap_kernel(image)) for key, image in plan.images.items()}
    for number, fold in enumerate(plan.folds):
        receipt = {'fold_id': fold.fold_id, 'status': 'NOT_STARTED', 'updates': 0,
            'train_refs': fold.train_refs, 'score_refs': fold.score_refs,
            'excluded_support_ids': fold.excluded_support_ids,
            'independence_kind': fold.independence_kind,
            'independence_statement': fold.independence_statement}
        cost['fold_receipts'].append(receipt)
        if not fold.train_refs:
            receipt['status'] = 'EMPTY_COMPLEMENT'
            return result('UNRESOLVED', 'Empty complementary RNA information; no fallback')
        if any(not bank[key].eligible[index] for key, index in fold.train_refs + fold.score_refs):
            receipt['status'] = 'MISSING_FULL_TABLE'
            return result('UNRESOLVED', 'Missing required full-G table; no subset or imputation')
        left, right, row_targets, column_targets, weights = [], [], [], [], []
        section_counts = Counter(key for key, _ in fold.train_refs)
        source_sections = Counter(bank[key].source_group for key in section_counts)
        for key, index in fold.train_refs:
            record = bank[key]; i, j = record.edge_pairs[index]
            left.append(descriptors[key][i]); right.append(descriptors[key][j])
            row_targets.append(record.counts[i] * record.counts[j].sum())
            column_targets.append(record.counts[i].sum() * record.counts[j])
            weights.append(1 / (len(source_sections) * source_sections[record.source_group] * section_counts[key]))
        row_targets, column_targets, weights = np.asarray(row_targets), np.asarray(column_targets), np.asarray(weights)
        if not np.isfinite(row_targets).all() or not np.isfinite(column_targets).all():
            receipt['status'] = 'NONFINITE_RAW_TARGET'
            return result('UNRESOLVED', 'Nonfinite raw product information')
        receipt['training_raw_pair_mass'] = float(weights @ row_targets.sum(axis=1))
        receipt['n_train_edges'] = len(fold.train_refs)
        receipt['zero_mass_train_edges'] = int(np.count_nonzero(row_targets.sum(axis=1) == 0))
        if receipt['training_raw_pair_mass'] <= 0 or np.any(weights @ row_targets <= 0) or np.any(weights @ column_targets <= 0):
            receipt['status'] = 'ZERO_INFORMATION'
            return result('UNRESOLVED', 'Zero population-cell marginal information; no floor or uniform fallback')
        source_ids = tuple(sorted(source_sections)) if options.source_intercepts else ()
        score_sources = {bank[key].source_group for key, _ in fold.score_refs}
        if options.source_intercepts and not score_sources <= set(source_ids):
            receipt['status'] = 'UNSUPPORTED_SOURCE_INTERCEPT'
            return result('UNRESOLVED', 'Scored source has no complementary fitting intercept')
        cost['nuisance_fit_attempts'] += 1
        model = DirectionalPairNet(scaler.descriptor_dim, records[0].image.n_genes, width=options.width,
                                   seed=options.seed + number, source_ids=source_ids)
        cost['nuisance_models'] += 1
        optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=0.)
        L, R, A, B, W = [torch.tensor(v, dtype=torch.float64) for v in (left, right, row_targets, column_targets, weights)]
        source_index = torch.tensor([source_ids.index(bank[key].source_group) for key, _ in fold.train_refs], dtype=torch.long) if source_ids else None
        begin = perf_counter()
        receipt['parameter_count'] = sum(p.numel() for p in model.parameters())
        for step in range(options.max_steps):
            if perf_counter() - begin >= options.max_seconds:
                receipt['status'] = 'TIME_LIMIT'; receipt['seconds'] = perf_counter() - begin
                models[fold.fold_id] = model.snapshot()
                return result('UNRESOLVED', 'Fixed nuisance fold time limit exhausted')
            optimizer.zero_grad(set_to_none=True)
            loss = raw_margin_ce(model(L, R, source_index), model(R, L, source_index), A, B, W)
            loss = loss + options.penalty / 2 * sum(p.square().sum() for p in model.parameters())
            if not torch.isfinite(loss):
                receipt['status'] = 'NONFINITE_OBJECTIVE'
                return result('UNRESOLVED', 'Nonfinite nuisance objective; no rescue')
            if step == 0:
                receipt['initial_objective'] = float(loss.detach())
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                receipt['status'] = 'NONFINITE_GRADIENT'
                return result('UNRESOLVED', 'Nonfinite nuisance gradient; no rescue')
            optimizer.step(); cost['nuisance_optimizer_updates'] += 1; receipt['updates'] += 1
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                receipt['status'] = 'NONFINITE_UPDATE'
                return result('UNRESOLVED', 'Nonfinite nuisance update; no rescue')
        receipt['seconds'] = perf_counter() - begin
        if receipt['seconds'] >= options.max_seconds:
            receipt['status'] = 'TIME_LIMIT'; models[fold.fold_id] = model.snapshot()
            return result('UNRESOLVED', 'Fixed nuisance fold time limit exhausted')
        with torch.no_grad():
            receipt['final_objective'] = float(raw_margin_ce(model(L, R, source_index), model(R, L, source_index), A, B, W)
                + options.penalty / 2 * sum(p.square().sum() for p in model.parameters()))
        receipt['status'] = 'MAX_STEPS'
        models[fold.fold_id] = model.snapshot()
        prediction_start = perf_counter()
        train_ancestry = { (a.input_id, a.modality): a for key, _ in fold.train_refs for a in bank[key].input_ancestry }
        for key, index in fold.score_refs:
            i, j = bank[key].edge_pairs[index]
            l, r = [torch.tensor(descriptors[key][[v]], dtype=torch.float64) for v in (i, j)]
            source = torch.tensor([source_ids.index(bank[key].source_group)], dtype=torch.long) if source_ids else None
            with torch.no_grad():
                row = torch.softmax(model(l, r, source), -1).numpy()[0]
                column = torch.softmax(model(r, l, source), -1).numpy()[0]
            if (not np.isfinite(row).all() or not np.isfinite(column).all()
                    or np.any(row <= 0) or np.any(column <= 0)):
                receipt['status'] = 'INVALID_MARGIN_PREDICTION'
                cost['prediction_seconds'] += perf_counter() - prediction_start
                return result('UNRESOLVED', 'Nonpositive/nonfinite softmax; no floor or fallback')
            predictions[key, index] = (row, column); edge_folds[key, index] = fold.fold_id
            ancestors.setdefault(key, {}).update(train_ancestry)
            for entry in scaler.metadata['input_ancestry']:
                a = InputAncestry(**plain(entry))
                ancestors[key][a.input_id, a.modality] = a
            for a in bank[key].input_ancestry:
                if a.modality == 'h_only':
                    ancestors[key][a.input_id, a.modality] = a
        cost['prediction_seconds'] += perf_counter() - prediction_start
    margins = {}
    for key, record in bank.items():
        used = [f for f in plan.folds if any(k == key for k, _ in f.score_refs)]
        provenance = {'fold_plan_identity': plan.identity, 'edge_fold_ids': [edge_folds[key, i] for i in range(len(record.edge_pairs))],
            'fold_receipts': [r for r in cost['fold_receipts'] if r['fold_id'] in {f.fold_id for f in used}],
            'independence_kind': 'independent_fields' if all(f.independence_kind == 'independent_fields' for f in used) else 'buffer_support_exclusion',
            'scaler_identity': scaler.identity, 'no_scored_RNA_as_target_or_feature': True}
        margins[key] = cross_fitted_margins(record,
            np.asarray([predictions[key, i][0] for i in range(len(record.edge_pairs))]),
            np.asarray([predictions[key, i][1] for i in range(len(record.edge_pairs))]),
            input_ancestry=tuple(ancestors[key].values()), provenance=provenance)
    cost['fit_seconds'] = perf_counter() - started - cost['prediction_seconds']
    return PairMarginArtifact('RESOLVED', margins, models, cost, info)
