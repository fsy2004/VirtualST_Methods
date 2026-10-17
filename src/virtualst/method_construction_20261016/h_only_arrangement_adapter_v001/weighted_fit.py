"""Original-ROI-balanced fits using the frozen H-only arrangement primitives.

The ledger contains only the predeclared legacy-AVAILABLE ROI population.  It
is never rebuilt from count values or from the current observation mask.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..h_only_arrangement_v001.contract import TrainingSection, validate_training_sections
from ..h_only_arrangement_v001.deployment import DeploymentModel
from ..h_only_arrangement_v001.kernel import prepare_overlap_kernel
from ..h_only_arrangement_v001.learning import FitOptions
from ..h_only_arrangement_v001.model import (
    ArrangementNet, AntisymmetricDirectNet, quartet_scores, product_profile_loss)
from ..h_only_arrangement_v001.scaler import HScaler
from ..h_only_arrangement_v001.utils import array_hash, digest, frozen, plain, readonly


WEIGHT_POLICY = 'source_equal_original_eligible_ROI_equal_all_declared_quartets_equal_no_mask_renormalization'


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class WeightedTrainingSection:
    record: TrainingSection
    quartet_weights: np.ndarray
    design_identity: str
    roi_metadata: tuple
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.record) is not TrainingSection:
            raise TypeError('Frozen core TrainingSection required')
        self.record.validate_binding()
        if (not isinstance(self.design_identity, str) or not self.design_identity
                or self.design_identity != self.design_identity.strip()):
            raise ValueError('Exact original design identity required')
        weights = np.asarray(self.quartet_weights)
        if (weights.dtype.kind not in 'iuf' or weights.shape != (len(self.record.quartets),)
                or not len(weights) or not np.isfinite(weights).all() or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)):
            raise ValueError('One finite original-population weight per unique quartet, summing one')
        ledger = tuple(self.roi_metadata)
        if not ledger or any(not isinstance(item, Mapping) for item in ledger):
            raise ValueError('Nonempty original eligible-ROI ledger required')
        expected = np.zeros(len(weights), dtype=np.float64)
        normalized = []
        seen = set()
        gene_pairs = comb(self.record.image.n_genes, 2)
        for item in ledger:
            item = plain(item)
            roi_id = item.get('roi_id')
            if (not isinstance(roi_id, str) or not roi_id or roi_id != roi_id.strip()
                    or roi_id in seen):
                raise ValueError('Unique exact original ROI identities required')
            seen.add(roi_id)
            indices = item.get('quartet_indices')
            if (not isinstance(indices, (tuple, list)) or not indices
                    or any(type(i) is not int or not 0 <= i < len(weights) for i in indices)
                    or len(set(indices)) != len(indices)):
                raise ValueError('Each eligible ROI needs distinct indices into the unique quartet union')
            n_declared, n_edges = item.get('n_declared_quartets'), item.get('n_edges')
            if (type(n_declared) is not int or n_declared != len(indices)
                    or type(n_edges) is not int or n_edges < 1
                    or n_declared != n_edges * gene_pairs):
                raise ValueError('ROI ledger must retain every unordered gene pair on each original edge')
            pairs_by_edge = {}
            for index in indices:
                i, j, g, h = (int(v) for v in self.record.quartet_indices[index])
                pairs_by_edge.setdefault(tuple(sorted((i, j))), set()).add(tuple(sorted((g, h))))
            if len(pairs_by_edge) != n_edges or any(len(pairs) != gene_pairs for pairs in pairs_by_edge.values()):
                raise ValueError('Each original edge must carry the complete distinct gene-pair catalogue')
            expected[list(indices)] += 1. / (len(ledger) * n_declared)
            normalized.append(item)
        if np.any(expected == 0) or not np.allclose(weights, expected, atol=1e-14, rtol=1e-12):
            raise ValueError('Quartet weights differ from the original eligible-ROI ledger')
        object.__setattr__(self, 'quartet_weights', readonly(weights))
        object.__setattr__(self, 'roi_metadata', frozen(normalized))
        object.__setattr__(self, 'identity', digest({'schema': 'weighted_training_section.v1',
            'training': self.record.identity, 'design': self.design_identity,
            'quartet_weights': array_hash(self.quartet_weights), 'roi_metadata': self.roi_metadata}))
        names = ('record', 'quartet_weights', 'design_identity', 'roi_metadata', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def validate_binding(self):
        if any(getattr(self, name) is not value for name, value in zip(*self._binding)):
            raise ValueError('Weighted training population replaced after binding')
        self.record.validate_binding()


class WeightedFitError(FloatingPointError):
    """An initial objective has no finite returned state; retain its work ledger."""
    def __init__(self, message, fit_info):
        super().__init__(message)
        self.fit_info = frozen(fit_info)


def fit_weighted(records, *, allowed_fit_sources, held_sources, scaler,
                 evidence_kind='constructed', mode='field', options=None):
    """Fit the full-H field, rank-zero control, or free antisymmetric control.

Within a source each original eligible ROI has equal mass, including ROIs
whose current declared count mask supplies no complete quartet.  A shared
fit-only scaler is mandatory; no target image/count input is accepted here.
"""
    started = perf_counter()
    options = FitOptions() if options is None else options
    if type(options) is not FitOptions or mode not in ('field', 'mean_only', 'direct_pair'):
        raise ValueError('Frozen finite FitOptions and declared model mode required')
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Exact fitting/held source identity sequences required')
    allowed_fit_sources, held_sources = tuple(allowed_fit_sources), tuple(held_sources)
    weighted = tuple(records)
    if not weighted or any(type(r) is not WeightedTrainingSection for r in weighted):
        raise TypeError('Original typed weighted fitting sections required')
    for item in weighted:
        item.validate_binding()
    core_records = validate_training_sections([r.record for r in weighted],
        allowed_fit_sources=allowed_fit_sources, held_sources=held_sources, evidence_kind=evidence_kind)
    by_key = {(r.record.source_group, r.record.section_id): r for r in weighted}
    weighted = tuple(by_key[(r.source_group, r.section_id)] for r in core_records)
    if type(scaler) is not HScaler:
        raise TypeError('The shared fitting-only HScaler is mandatory')
    scaler.validate_binding()
    expected = {(r.source_group, r.section_id, r.image.identity) for r in core_records}
    supplied = {(r['source_group'], r['section_id'], r['H_identity'])
                for r in scaler.metadata['fitting_records']}
    if (expected != supplied or set(allowed_fit_sources) != set(scaler.metadata['allowed_fit_sources'])
            or set(held_sources) != set(scaler.metadata['held_sources'])
            or evidence_kind != scaler.metadata['evidence_kind']):
        raise ValueError('Shared scaler must bind the exact complete fitting H population and boundary')
    roi_counts = Counter()
    for item in weighted:
        roi_counts[item.record.source_group] += len(item.roi_metadata)
    summaries, scalar = [], []
    for item in weighted:
        record = item.record
        mass = len(item.roi_metadata) / (len(roi_counts) * roi_counts[record.source_group])
        keep = np.flatnonzero(record.eligible)
        A, B = record.products()
        A, B = np.asarray(A)[keep], np.asarray(B)[keep]
        weights = np.asarray(item.quartet_weights)[keep]
        roi_ledger = []
        for entry in item.roi_metadata:
            indices = list(entry['quartet_indices'])
            roi_ledger.append(plain(entry) | {
                'original_source_risk_weight': 1. / (len(roi_counts) * roi_counts[record.source_group]),
                'n_current_eligible_quartets': int(np.count_nonzero(record.eligible[indices]))})
        scalar.append((item, keep, A, B, mass * weights))
        summaries.append({'source_group': record.source_group, 'section_id': record.section_id,
            'patient_id': record.image.patient_id, 'assay': record.image.assay,
            'H_identity': record.image.identity, 'training_identity': record.identity,
            'weighted_training_identity': item.identity, 'design_identity': item.design_identity,
            'count_units': record.count_units, 'count_transform': record.count_transform,
            'counts_hash': array_hash(record.counts), 'observed_hash': array_hash(record.observed),
            'quartet_indices_hash': array_hash(record.quartet_indices),
            'quartets': [asdict(q) for q in record.quartets],
            'quartet_weights': item.quartet_weights.tolist(),
            'quartet_weights_hash': array_hash(item.quartet_weights), 'roi_metadata': roi_ledger,
            'n_original_rois': len(item.roi_metadata), 'n_declared': len(record.quartets),
            'n_eligible': len(keep), 'n_zero_product': int(np.sum((A == 0) & (B == 0))),
            'original_section_weight': mass, 'eligible_original_weight_mass': float(mass * weights.sum()),
            'missing_original_weight_mass': float(mass * (1 - weights.sum())),
            'positive_product_mass': float(np.sum(mass * weights * (A + B)))})
    kwargs = {'input_dim': scaler.descriptor_dim, 'n_genes': core_records[0].image.n_genes,
              'width': options.width, 'seed': options.seed}
    network = AntisymmetricDirectNet(**kwargs) if mode == 'direct_pair' else ArrangementNet(
        **kwargs, rank=options.rank if mode == 'field' else 0)
    architecture = kwargs | {'mode': mode, 'rank': options.rank if mode == 'field' else 0}
    attempted = accepted = gradients = evaluations = 0
    prepared, trace, failures = [], [], []
    information = sum(r['positive_product_mass'] for r in summaries)
    eligible = sum(r['n_eligible'] for r in summaries)
    status = 'MAX_STEPS'
    null_reason = None

    def zero_parameters(reason):
        nonlocal null_reason
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
        null_reason = reason

    # Zero parameters exactly minimize the remaining quadratic penalty when
    # every raw product term is zero/absent.  At a preparation deadline they
    # also give a finite known full-population risk without a partial-bank fit.
    if not eligible:
        status = 'NO_ELIGIBLE_QUARTETS'; zero_parameters('no_observed_complete_quartets')
    elif information == 0:
        status = 'ZERO_PRODUCT_INFORMATION'; zero_parameters('zero_product_information')
    else:
        for item, keep, A, B, weights in scalar:
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; zero_parameters('preparation_time_cap'); break
            record = item.record
            kernel = prepare_overlap_kernel(record.image)
            X = torch.tensor(np.array(scaler.transform(record.image, kernel)), dtype=torch.float64)
            indices = np.asarray(record.quartet_indices)[keep]
            k = kernel.values(indices[:, 0], indices[:, 1])
            prepared.append((X, torch.tensor(indices, dtype=torch.long),
                torch.tensor(np.array(k), dtype=torch.float64), torch.tensor(A, dtype=torch.float64),
                torch.tensor(B, dtype=torch.float64), torch.tensor(weights, dtype=torch.float64)))
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; zero_parameters('preparation_time_cap'); break

    def objective():
        nonlocal evaluations
        evaluations += 1
        raw = next(network.parameters()).sum() * 0
        for X, indices, k, A, B, weights in prepared:
            if not len(indices):
                continue
            if mode == 'direct_pair':
                T, _ = network(X, indices, k)
            else:
                a, u = network(X)
                T, _ = quartet_scores(a, u, indices, k)
            raw = raw + product_profile_loss(T, A, B, weights)
        penalty = options.penalty * sum(p.square().sum() for p in network.parameters()) / 2
        loss = raw + penalty
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite complete original-weight objective')
        return loss, raw

    final_loss = final_raw = None
    if null_reason is not None:
        final_loss = final_raw = float(np.log(2.) * information)
    else:
        optimizer = torch.optim.AdamW(network.parameters(), lr=options.learning_rate, weight_decay=0.)
        try:
            with torch.no_grad():
                loss, raw = objective()
                final_loss, final_raw = float(loss), float(raw)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            raise WeightedFitError('No finite initial original-weight objective', {
                'schema': 'h_only_arrangement_weighted_fit_failure.v1', 'evidence_kind': evidence_kind,
                'allowed_fit_sources': sorted(allowed_fit_sources), 'held_sources': sorted(held_sources),
                'options': asdict(options), 'mode': mode, 'weight_policy': WEIGHT_POLICY,
                'section_records': summaries, 'shared_scaler_identity': scaler.identity,
                'input_ancestry': [asdict(entry) for record in core_records for entry in record.input_ancestry],
                'status': 'NONFINITE_INITIAL_OBJECTIVE', 'failures': [{'stage': 'initial_objective', 'message': str(exc)}],
                'cost': {'fitting_objects': 1, 'scaler_fits': 0, 'optimizer_updates': 0,
                         'accepted_updates': 0, 'parameters': network.parameter_count,
                         'objective_gradient_evaluations': 0, 'objective_evaluations': evaluations,
                         'n_original_sections': len(weighted), 'n_original_rois': sum(len(r.roi_metadata) for r in weighted),
                         'n_unique_quartets': sum(s['n_declared'] for s in summaries),
                         'n_declared_quartets': sum(entry['n_declared_quartets'] for s in summaries for entry in s['roi_metadata']),
                         'n_eligible_quartets': eligible, 'n_prepared_sections': len(prepared),
                         'total_seconds': perf_counter() - started}}) from exc
        while attempted < options.max_steps:
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            optimizer.zero_grad(set_to_none=True)
            try:
                loss, raw = objective()
                gradients += 1; loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in network.parameters()):
                    raise FloatingPointError('Nonfinite original-weight gradient')
            except (FloatingPointError, RuntimeError, ValueError) as exc:
                status = 'NONFINITE_GRADIENT_STOPPED'
                failures.append({'stage': 'objective_backward', 'message': str(exc)}); break
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            before = float(loss)
            previous = {k: v.detach().clone() for k, v in network.state_dict().items()}
            attempted += 1
            try:
                optimizer.step()
                if any(not bool(torch.isfinite(p).all()) for p in network.parameters()):
                    raise FloatingPointError('Nonfinite updated parameters')
                with torch.no_grad():
                    updated_loss, updated_raw = objective()
            except (FloatingPointError, RuntimeError, ValueError) as exc:
                network.load_state_dict(previous)
                status = 'NONFINITE_UPDATE_STOPPED'
                failures.append({'stage': 'optimizer_update_or_after_objective', 'message': str(exc)}); break
            accepted += 1
            final_loss, final_raw = float(updated_loss), float(updated_raw)
            trace.append({'update': attempted, 'objective_before': before,
                          'objective_after': final_loss, 'raw_product_risk_after': final_raw})
    ancestry = {}
    for record in core_records:
        for entry in record.input_ancestry:
            ancestry[entry.input_id] = asdict(entry)
    metadata = {'schema': 'h_only_arrangement_weighted_fit.v1', 'evidence_kind': evidence_kind,
        'allowed_fit_sources': sorted(allowed_fit_sources), 'held_sources': sorted(held_sources),
        'options': asdict(options), 'optimizer': 'AdamW weight_decay=0; explicit lambda||theta||^2/2',
        'status': status, 'objective': final_loss, 'raw_product_risk': final_raw,
        'weight_policy': WEIGHT_POLICY, 'section_records': summaries,
        'input_ancestry': [ancestry[k] for k in sorted(ancestry)], 'shared_scaler_identity': scaler.identity,
        'trace': trace, 'failures': failures, 'zero_parameter_reason': null_reason,
        'actual_scientific_fits': int(evidence_kind == 'scientific'),
        'implementation_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'time_boundary': 'Complete validation/scalar ledger and each full-H preparation/pass charged; checks between finite operations, not a hard realtime guarantee; deployment state validation separate',
        'cost': {'fitting_objects': 1, 'scaler_fits': 0, 'parameters': network.parameter_count,
            'optimizer_updates': attempted, 'accepted_updates': accepted,
            'objective_gradient_evaluations': gradients, 'objective_evaluations': evaluations,
            'total_seconds': perf_counter() - started, 'n_prepared_sections': len(prepared),
            'n_original_sections': len(weighted), 'n_original_rois': sum(len(r.roi_metadata) for r in weighted),
            'n_unique_quartets': sum(s['n_declared'] for s in summaries),
            'n_declared_quartets': sum(entry['n_declared_quartets'] for s in summaries for entry in s['roi_metadata']),
            'n_eligible_unique_quartets': eligible, 'n_eligible_quartets': eligible,
            'quartet_count_units': 'declared includes original ROI multiplicity; unique/evaluated labels counted separately',
            'n_zero_product_quartets': sum(s['n_zero_product'] for s in summaries),
            'missing_original_weight_mass': sum(s['missing_original_weight_mass'] for s in summaries),
            'no_eligible_original_mass': sum(s['original_section_weight'] for s in summaries if not s['n_eligible'])},
        'limits': ['Quartets are dependent labels, not independent patients.',
            'Masked terms are absent; original declared weights are never redistributed.',
            'Raw product risk remains product-mass weighted; no efficacy or source-invariance claim.']}
    return DeploymentModel.from_network(network, architecture, scaler, metadata)
