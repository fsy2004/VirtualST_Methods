"""Prospective finite expected-law discriminator, separate from empirical RNA.

The only learning entry point is ``run_discriminator``. Importing this module,
enumerating its four states, and running mathematical tests perform no fitting.
The fixture is deterministic ``constructed_oracle`` evidence, never cross-fit
or independent-patient validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .contract import ExpectedMomentSection, FixedBalancedProgram, FrozenMargins, oracle_margins
from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from ..h_only_arrangement_v001.utils import plain, readonly


CONTEXTS = (1., -1., 0.)
GENES = ('g1', 'g2')
PERTURBED_Q = .6


@dataclass(frozen=True)
class FiniteCountLaw:
    context: float
    kappa: float
    latent_states: np.ndarray
    probabilities: np.ndarray
    counts: np.ndarray
    first_moments: np.ndarray
    expected_table: np.ndarray


def enumerate_law(context):
    """Enumerate the fixed four-state integer-count law without RNG or fitting."""
    if isinstance(context, bool) or context not in CONTEXTS:
        raise ValueError('Only prospective contexts +1,-1,0 are declared')
    context = float(context); kappa = .8 * context
    states = np.asarray([(-1, -1), (-1, 1), (1, -1), (1, 1)], dtype=np.int64)
    # Exact rational enumeration preserves the declared equal margins before
    # the one float64 conversion; no empirical or numerical margin repair.
    rational_kappa = Fraction(4 * int(context), 5)
    probabilities = tuple((1 + rational_kappa * int(a) * int(b)) / 4 for a, b in states)
    probability = np.array([float(p) for p in probabilities])
    counts = np.stack((2 + states, 2 - states), axis=-1)
    means = np.array([[float(sum(p * int(y[i, g]) for p, y in zip(probabilities, counts)))
                       for g in range(2)] for i in range(2)])
    moments = np.array([[float(sum(p * int(y[0, g]) * int(y[1, h]) for p, y in zip(probabilities, counts)))
                         for h in range(2)] for g in range(2)])
    return FiniteCountLaw(context, kappa, readonly(states, dtype=np.int64), readonly(probability),
                         readonly(counts, dtype=np.int64), readonly(means), readonly(moments))


def interaction_from_moments(table):
    """Elementwise-log interaction quotient; no floor or pseudocount."""
    value = np.asarray(table, dtype=np.float64)
    if (value.ndim < 2 or value.shape[-1] != value.shape[-2] or value.shape[-1] < 2
            or not np.isfinite(value).all() or np.any(value <= 0)):
        raise ValueError('Strictly positive finite square population moment table required')
    log = np.log(value)
    return log - log.mean(axis=-1, keepdims=True) - log.mean(axis=-2, keepdims=True) + log.mean(axis=(-2, -1), keepdims=True)


def program_association(table, w=(1., -1.), v=(1., -1.)):
    D = interaction_from_moments(table)
    w, v = np.asarray(w, dtype=float), np.asarray(v, dtype=float)
    if (w.shape != (D.shape[-2],) or v.shape != (D.shape[-1],)
            or not np.isfinite(w).all() or not np.isfinite(v).all()
            or abs(float(w.sum())) > 1e-12 or abs(float(v.sum())) > 1e-12):
        raise ValueError('Finite gene-aligned sum-zero program weights required')
    return np.einsum('g,...gh,h->...', w, D, v)


def build_known_law():
    """Return ``(tuple[ExpectedMomentSection], tuple[program], plain metadata)``.

    The order is positive, negative, null. Distinct endpoint role descriptors
    were fixed before learning so a PSD kernel may express negative edge S.
    """
    records, laws = [], []
    for context, label in zip(CONTEXTS, ('positive', 'negative', 'null')):
        law = enumerate_law(context)
        section_id = 'known_law_' + label
        source_group = 'invented_context_' + label
        image = HOnlySection(support_ids=('i', 'j'), native_xy=np.array([[0, 0], [1, 0]], dtype=np.int64),
            gene_ids=GENES, features=np.array([[1., 0., context], [0., 1., context]]),
            edges=np.array([[0, 1]], dtype=np.int64), feature_producer_id='prospective_known_law_role_context_v001',
            input_identity=section_id + '_H', source_group=source_group, section_id=section_id,
            assay='invented_integer_native_support_counts')
        ancestry = (InputAncestry(image.input_identity, source_group),
                    InputAncestry(section_id + '_exact_four_state_expectation', source_group, modality='training_truth'))
        records.append(ExpectedMomentSection(image, np.array([[0, 1]], dtype=np.int64), law.expected_table[None], ancestry))
        laws.append({'context': context, 'label': label, 'section_id': section_id, 'source_group': source_group,
            'kappa': law.kappa, 'latent_states': law.latent_states.tolist(), 'probabilities': law.probabilities.tolist(),
            'counts': law.counts.tolist(), 'first_moments': law.first_moments.tolist(),
            'expected_table': law.expected_table.tolist(), 'tau': float(law.expected_table.sum()),
            'oracle_S': float(program_association(law.expected_table)), 'old_orientation_probability': .5})
    programs = (FixedBalancedProgram(GENES, np.array([1., -1.]), 'g1_vs_g2'),)
    metadata = {'schema': 'relative_known_law_fixture.v1', 'evidence_kind': 'constructed_oracle',
        'cross_fitted': False, 'scientific_result': False, 'laws': laws,
        'moment_order': 'E[Y_i Y_j.T], never products of mean counts or mean realized fractions',
        'H_rule': 'endpoint role onehots and common context, fixed before learning',
        'margin_conditions': [{'name': 'true', 'row': [.5, .5], 'column': [.5, .5]},
                              {'name': 'perturbed', 'row': [.6, .4], 'column': [.6, .4]}]}
    return tuple(records), programs, metadata


def wrong_margin_counterexample(q):
    """Analytic uniform-truth CE optimum under two incorrect (q,1-q) margins."""
    if isinstance(q, bool) or not np.isfinite(q) or not 0 < q < 1:
        raise ValueError('Positive interior margin required')
    x = (8 * q - 3 + np.sqrt(32 * q * q - 32 * q + 9)) / 8
    table = np.array([[x, q - x], [q - x, 1 - 2 * q + x]])
    return {'q': float(q), 'x': float(x), 'independence_x': float(q * q),
            'table': table, 'S': float(program_association(table)),
            'CE_derivative_at_independence': -(1 - 2 * q) ** 2 / (4 * q * q * (1 - q) ** 2)}


def report_metrics(records, logits_by_model, margins, *, programs):
    """Score sealed H-only logits with common evaluator margins, without fitting.

    ``logits_by_model`` maps names to section-aligned E-by-G-by-G arrays or
    None for unresolved fits. Oracle and fixed-zero references are always added.
    The oracle is its TRUE relative kernel; perturbed evaluator margins can
    prevent even that kernel from reproducing the true moment probability.
    """
    from .balance import balance_log
    records, programs = tuple(records), tuple(programs)
    if not records or len(programs) != 1 or any(type(r) is not ExpectedMomentSection for r in records):
        raise TypeError('Explicit constructed expected records and one fixed program required')
    margins = tuple(margins[r.section_id] for r in records) if isinstance(margins, dict) else tuple(margins)
    if len(margins) != len(records):
        raise ValueError('One common complete margin object per declared section required')
    models = dict(logits_by_model)
    if set(models) & {'oracle', 'fixed_zero'}:
        raise ValueError('Oracle and zero references are derived internally')
    for record, margin in zip(records, margins):
        if type(margin) is not FrozenMargins:
            raise TypeError('Typed fixed evaluator margins required')
        margin.validate_for(record)
        if margin.evidence_kind != 'constructed_oracle':
            raise ValueError('Exact fixture evaluation cannot masquerade as empirical cross-fitting')
    models['oracle'] = tuple(interaction_from_moments(r.tables) for r in records)
    models['fixed_zero'] = tuple(np.zeros_like(r.tables) for r in records)
    for name, arrays in models.items():
        if arrays is not None and len(arrays) != len(records):
            raise ValueError('Model logits must cover the full original section population')
    rows, ledger = [], {}
    for index, (record, margin) in enumerate(zip(records, margins)):
        record.validate_binding()
        table = record.tables
        tau = table.sum(axis=(1, 2)); truth = table / tau[:, None, None]
        true_log = np.log(truth)
        entropy = -(truth * true_log).sum(axis=(1, 2))
        null_log = np.log(margin.row[:, :, None] * margin.column[:, None, :])
        null_ce = -(table * null_log).sum(axis=(1, 2))
        for name, arrays in models.items():
            base = {'section_id': record.section_id, 'context': float(record.image.features[0, 2]),
                    'model': name, 'evidence_kind': 'constructed_oracle', 'margin_identity': margin.identity}
            if arrays is None:
                rows.append(base | {'status': 'FIT_UNRESOLVED', 'metrics': None}); continue
            B = np.asarray(arrays[index], dtype=np.float64)
            if B.shape != table.shape or not np.isfinite(B).all():
                raise ValueError('Finite full-table logits must retain every original edge and cell')
            balanced = balance_log(B, margin.row, margin.column, ledger=ledger)
            logQ = balanced.logP.numpy(); Q = balanced.P.numpy()
            kl = (truth * (true_log - logQ)).sum(axis=(1, 2))
            ce = -(table * logQ).sum(axis=(1, 2))
            w = programs[0].weights
            predicted_s = np.einsum('g,egh,h->e', w, B, w)
            oracle_s = np.einsum('g,egh,h->e', w, interaction_from_moments(table), w)
            rows.append(base | {'status': 'SCORED', 'metrics': {
                'tau': tau.tolist(), 'KL_true_to_balanced_prediction': kl.tolist(),
                'raw_expected_CE': ce.tolist(), 'entropy': entropy.tolist(),
                'expected_excess_CE_tau_KL': (tau * kl).tolist(),
                'improvement_over_common_fixed_zero_CE': (null_ce - ce).tolist(),
                'S': predicted_s.tolist(), 'oracle_S': oracle_s.tolist(),
                'S_error': (predicted_s - oracle_s).tolist(),
                'signed_S_recovered': (np.sign(predicted_s) == np.sign(oracle_s)).tolist(),
                'balanced_P': Q.tolist(), 'margin_max_residual': float(balanced.residual)}})
    return {'schema': 'relative_known_law_metrics.v1', 'rows': rows,
            'evaluation_balancing_cost': ledger, 'inference_unit': 'three invented conditional contexts, no patient inference'}


def run_discriminator(*, output_dir, options=None):
    """Execute exactly six prospective association fits once; never retry.

    ``output_dir`` must not already exist. Every finite fit receipt is saved,
    including unresolved outcomes. Resolved H-only D/S are persisted before
    common-margin evaluation; reload verification adds no fitting. The caller
    owns execution authorization. Mathematical tests do not call this function.
    """
    import torch
    from .contract import perturbed_oracle_margins
    from .deployment import KernelModel
    from .learning import FitOptions, fit_association
    from .scaler import fit_feature_scaler

    started = perf_counter()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    options = FitOptions() if options is None else options
    if type(options) is not FitOptions or options != FitOptions():
        raise ValueError('The discriminator has exactly its prospectively fixed finite options')
    records, programs, fixture = build_known_law()
    sources = tuple(r.source_group for r in records)
    scaler_started = perf_counter()
    scaler = fit_feature_scaler(tuple(r.image for r in records), allowed_fit_sources=sources,
                                evidence_kind='constructed_oracle')
    scaler_seconds = perf_counter() - scaler_started

    def json_value(value):
        if is_dataclass(value):
            return json_value(asdict(value))
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        value = plain(value)
        if isinstance(value, dict):
            return {k: json_value(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [json_value(v) for v in value]
        return value

    def save_json(path, value):
        path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')

    save_json(destination / 'fixture.json', fixture)
    conditions, pending_evaluation = [], []
    totals = {'scaler_fits': 1, 'association_fit_attempts': 0, 'initialized_models': 0,
              'AdamW_updates': 0, 'gradient_evaluations': 0, 'association_seconds': 0.,
              'scaler_seconds': scaler_seconds, 'scientific_fits': 0, 'nuisance_fits': 0}
    true_margins = tuple(oracle_margins(r) for r in records)
    for condition in ('true', 'perturbed'):
        directory = destination / condition; directory.mkdir()
        margins = true_margins if condition == 'true' else tuple(
            perturbed_oracle_margins(r, row=np.tile([.6, .4], (len(r.edge_pairs), 1)),
                                    column=np.tile([.6, .4], (len(r.edge_pairs), 1)),
                                    provenance={'perturbation_id': 'prospective_common_q_0.6_v001',
                                                'q': .6, 'fixed_before_learning': True}) for r in records)
        for record, margin in zip(records, margins):
            margin.save(directory / (record.section_id + '_evaluator_margins'))
        sealed, receipts = {}, []
        for kind in ('field', 'direct', 'constant'):
            arm = directory / kind; arm.mkdir()
            fit = fit_association(records, margins, scaler=scaler, kind=kind,
                                  allowed_fit_sources=sources, evidence_kind='constructed_oracle', options=options)
            totals['association_fit_attempts'] += 1
            for key in ('initialized_models', 'AdamW_updates', 'gradient_evaluations'):
                totals[key] += fit.cost[key]
            totals['association_seconds'] += fit.cost['seconds']
            save_json(arm / 'fit_receipt.json', {'status': fit.status, 'fit_info': fit.fit_info, 'cost': fit.cost})
            receipt = {'kind': kind, 'status': fit.status, 'cost': fit.cost, 'deployment_status': None}
            receipts.append(receipt)
            if not fit.resolved:
                sealed[kind] = None
                receipt['deployment_status'] = 'NOT_RELEASED_UNRESOLVED_FIT'
                save_json(arm / 'deployment_receipt.json', receipt)
                continue
            try:
                model = fit.to_kernel(programs)
                predictions = tuple(model.query(model.prepare(r.image), r.edge_ids, programs[0].program_id) for r in records)
                model.save(arm / 'H_only_model')
                save_json(arm / 'sealed_H_only_predictions.json', [
                    {'section_id': record.section_id, 'D': p['D'], 'S': p['S'],
                     'input': 'H_only', 'before_evaluator_scoring': True}
                    for record, p in zip(records, predictions)])
                reloaded = KernelModel.load(arm / 'H_only_model')
                again = tuple(reloaded.query(reloaded.prepare(r.image), r.edge_ids, programs[0].program_id) for r in records)
                exact = all(np.array_equal(a['D'], b['D']) and np.array_equal(a['S'], b['S'])
                            for a, b in zip(predictions, again))
                if not exact:
                    raise ValueError('H-only save/reload changed exact D/S')
                sealed[kind] = tuple(p['D'] for p in predictions)
                receipt['deployment_status'] = 'EXACT_RELOAD_VERIFIED'
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                sealed[kind] = None
                receipt['deployment_status'] = 'DEPLOYMENT_UNRESOLVED'
                receipt['deployment_failure'] = {'type': type(exc).__name__, 'message': str(exc)}
            save_json(arm / 'deployment_receipt.json', receipt)
        pending_evaluation.append((condition, directory, receipts, sealed, margins))
    # All six model values and finite receipts are sealed before any evaluator
    # likelihood/KL is computed. No outcomes alter the remaining fixed fits.
    for condition, directory, receipts, sealed, margins in pending_evaluation:
        metrics = report_metrics(records, sealed, margins, programs=programs)
        conditions.append({'condition': condition, 'fit_receipts': receipts, 'metrics': metrics})
        save_json(directory / 'metrics.json', conditions[-1])
    totals['total_seconds_before_final_report_save'] = perf_counter() - started
    result = {'schema': 'relative_known_law_discriminator.v1', 'evidence_kind': 'constructed_oracle',
        'scientific_result': False, 'cross_fitted': False, 'fixture': fixture, 'options': options,
        'fit_order': ['true/field', 'true/direct', 'true/constant', 'perturbed/field', 'perturbed/direct', 'perturbed/constant'],
        'conditions': conditions, 'totals': totals,
        'interpretation': 'Finite deterministic expected-table learning; no global optimum or scientific validation claim'}
    save_json(destination / 'report.json', result)
    return json_value(result)

