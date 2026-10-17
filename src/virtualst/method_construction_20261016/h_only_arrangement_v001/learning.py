"""Finite, source/section-balanced product-score fits on declared fitting inputs."""
from collections import Counter
from dataclasses import dataclass, asdict
from time import perf_counter
import numpy as np
import torch

from .contract import validate_training_sections
from .kernel import prepare_overlap_kernel
from .model import ArrangementNet, AntisymmetricDirectNet, quartet_scores, product_profile_loss
from .scaler import fit_scaler, HScaler
from .utils import array_hash, plain


@dataclass(frozen=True)
class FitOptions:
    max_steps: int = 100
    max_seconds: float = 60.
    learning_rate: float = .001
    penalty: float = .001
    width: int = 64
    rank: int = 4
    seed: int = 20261017

    def __post_init__(self):
        if type(self.max_steps) is not int or not 0 <= self.max_steps <= 100:
            raise ValueError('Finite source-only defaults permit at most100 updates')
        if type(self.max_seconds) not in (float, int) or not np.isfinite(self.max_seconds) or not 0 <= self.max_seconds <= 60:
            raise ValueError('At most60s, checked between complete finite fitting operations')
        if (self.learning_rate != .001 or self.penalty != .001 or self.width != 64
                or self.rank != 4 or type(self.seed) is not int or not 0 <= self.seed < 2 ** 63):
            raise ValueError('Declared source-only optimizer/width/rank/seed contract required')


def fit_arrangement(records, *, allowed_fit_sources, held_sources, evidence_kind='constructed',
                    mode='field', scaler=None, options=None):
    """Fit field, rank0 mean-only, or stronger free antisymmetric pair control.

    Quartets are dependent within sections.  Empty eligible sections keep their
    original source/section mass and contribute zero raw risk.  No scientific
    authorization or independent-field evidence follows from calling this API.
    """
    started = perf_counter(); options = FitOptions() if options is None else options
    if type(options) is not FitOptions or mode not in ('field', 'mean_only', 'direct_pair'):
        raise ValueError('Declared model mode and finite fitting options required')
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Explicit source identity sequences required')
    allowed_fit_sources, held_sources = tuple(allowed_fit_sources), tuple(held_sources)
    records = validate_training_sections(records, allowed_fit_sources=allowed_fit_sources,
        held_sources=held_sources, evidence_kind=evidence_kind)
    if scaler is None:
        scaler = fit_scaler(records, allowed_fit_sources=allowed_fit_sources,
                             held_sources=held_sources, evidence_kind=evidence_kind)
        scaler_fits = 1
    else:
        scaler_fits = 0
        if type(scaler) is not HScaler:
            raise TypeError('Typed fit-only scaler required')
        expected = {(r.source_group, r.section_id, r.image.identity) for r in records}
        supplied = {(r['source_group'], r['section_id'], r['H_identity']) for r in scaler.metadata['fitting_records']}
        if (expected != supplied or set(allowed_fit_sources) != set(scaler.metadata['allowed_fit_sources'])
                or set(held_sources) != set(scaler.metadata['held_sources'])
                or evidence_kind != scaler.metadata['evidence_kind']):
            raise ValueError('Shared scaler must use the exact fitting H population/boundary')
    sources = Counter(r.source_group for r in records)
    prepared, summaries = [], []
    for record in records:
        image = record.image; kernel = prepare_overlap_kernel(image)
        X = torch.tensor(np.array(scaler.transform(image, kernel)), dtype=torch.float64)
        keep = np.flatnonzero(record.eligible)
        indices = np.asarray(record.quartet_indices)[keep]
        A, B = record.products()
        A, B = np.asarray(A)[keep], np.asarray(B)[keep]
        k = kernel.values(indices[:, 0], indices[:, 1])
        mass = 1 / (len(sources) * sources[record.source_group])
        prepared.append((X, torch.tensor(indices, dtype=torch.long),
            torch.tensor(np.array(k), dtype=torch.float64), torch.tensor(A, dtype=torch.float64),
            torch.tensor(B, dtype=torch.float64), mass / len(keep) if len(keep) else 0.))
        summaries.append({'source_group': record.source_group, 'section_id': record.section_id,
            'patient_id': image.patient_id, 'assay': image.assay, 'H_identity': image.identity,
            'training_identity': record.identity, 'quartet_ids': [q.identity for q in record.quartets],
            'count_units': record.count_units, 'count_transform': record.count_transform,
            'quartet_indices_hash': array_hash(record.quartet_indices),
            'counts_hash': array_hash(record.counts), 'observed_hash': array_hash(record.observed),
            'n_declared': len(record.quartets), 'n_eligible': len(keep),
            'n_zero_product': int(np.sum((A == 0) & (B == 0))),
            'positive_product_mass': float(np.sum(A + B)), 'original_section_weight': mass,
            'kernel_identity': kernel.identity})
    kwargs = {'input_dim': scaler.descriptor_dim, 'n_genes': len(records[0].image.gene_ids),
              'width': options.width, 'seed': options.seed}
    network = AntisymmetricDirectNet(**kwargs) if mode == 'direct_pair' else ArrangementNet(
        **kwargs, rank=options.rank if mode == 'field' else 0)
    optimizer = torch.optim.AdamW(network.parameters(), lr=options.learning_rate, weight_decay=0.)

    def objective():
        raw = next(network.parameters()).sum() * 0
        for X, indices, k, A, B, weight in prepared:
            if not len(indices):
                continue
            if mode == 'direct_pair':
                T, _ = network(X, indices, k)
            else:
                a, u = network(X); T, _ = quartet_scores(a, u, indices, k)
            raw = raw + weight * product_profile_loss(T, A, B)
        penalty = options.penalty * sum(p.square().sum() for p in network.parameters()) / 2
        return raw + penalty, raw

    history, accepted, gradient_evaluations = [], 0, 0
    eligible = sum(s['n_eligible'] for s in summaries)
    information = sum(s['positive_product_mass'] for s in summaries)
    status = 'MAX_STEPS'
    if not eligible:
        status = 'NO_ELIGIBLE_QUARTETS'
    elif information == 0:
        status = 'ZERO_PRODUCT_INFORMATION'
    else:
        while accepted < options.max_steps:
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            optimizer.zero_grad(set_to_none=True)
            loss, raw = objective()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite original product objective; no clipping/retry')
            loss.backward(); gradient_evaluations += 1
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                raise FloatingPointError('Nonfinite raw-score gradient; no clipping/retry')
            if perf_counter() - started >= options.max_seconds:
                status = 'TIME_CAP_UNRESOLVED'; break
            previous = {k: v.detach().clone() for k, v in network.state_dict().items()}
            optimizer.step()
            with torch.no_grad():
                updated_loss, updated_raw = objective()
            if not torch.isfinite(updated_loss):
                network.load_state_dict(previous)
                status = 'NONFINITE_UPDATE_STOPPED'; break
            accepted += 1
            history.append({'update': accepted, 'objective': float(updated_loss), 'raw_product_risk': float(updated_raw)})
    with torch.no_grad():
        final_loss, final_raw = objective()
    if not torch.isfinite(final_loss):
        raise FloatingPointError('No finite returned fitting state')
    architecture = kwargs | {'mode': mode, 'rank': options.rank if mode == 'field' else 0}
    ancestry = {}
    for record in records:
        for entry in record.input_ancestry:
            ancestry[entry.input_id] = asdict(entry)
    metadata = {'schema': 'h_only_arrangement_fit.v1', 'evidence_kind': evidence_kind,
        'allowed_fit_sources': sorted(allowed_fit_sources), 'held_sources': sorted(held_sources),
        'options': asdict(options), 'optimizer': 'AdamW, weight_decay=0; explicit lambda||theta||^2/2',
        'status': status, 'objective': float(final_loss), 'raw_product_risk': float(final_raw),
        'weight_policy': 'source_equal_section_equal_eligible_quartet_uniform; original empty-section mass retained',
        'section_records': summaries, 'input_ancestry': [ancestry[k] for k in sorted(ancestry)],
        'trace': history, 'actual_scientific_fits': int(evidence_kind == 'scientific'),
        'time_boundary': 'Preparation and full finite objective/backward/update passes charged; checks between passes, not a hard realtime guarantee; final metric/state validation separate',
        'cost': {'fitting_objects': 1, 'scaler_fits': scaler_fits,
            'parameters': network.parameter_count, 'optimizer_updates': accepted,
            'objective_gradient_evaluations': gradient_evaluations,
            'total_seconds': perf_counter() - started,
            'n_original_sections': len(records), 'n_declared_quartets': sum(s['n_declared'] for s in summaries),
            'n_eligible_quartets': eligible, 'n_zero_product_quartets': sum(s['n_zero_product'] for s in summaries),
            'no_eligible_original_mass': sum(s['original_section_weight'] for s in summaries if not s['n_eligible'])},
        'limits': ['Source identities are not proved independent patients.',
            'Quartets inside a section are dependent; raw risk remains product-mass weighted.',
            'A and u are ratio representatives, not identified count means/latent coordinates.',
            'No scientific efficacy, new estimand selection or count-restoration claim.']}
    from .deployment import DeploymentModel
    return DeploymentModel.from_network(network, architecture, scaler, metadata)
