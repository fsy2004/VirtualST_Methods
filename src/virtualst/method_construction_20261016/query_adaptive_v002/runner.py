"""One NEW finite RNA-adaptive development invocation.

Source construction and invented disk fixtures do not authorize scientific data
intake.  The public entry requires the separate exact-byte prospective release.
The old eight arms are immutable scored controls, never learners in this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..query_pilot_v001.barrier import PredictionBarrier
from ..query_pilot_v001.contract import (
    ALL_CASE_IDS, EVAL_CASE_IDS, FIT_CASE_IDS, SIX_GENE_IDS,
    build_tile_queries, metadata_query_eligibility,
)
from ..query_pilot_v001.runner import (
    PilotBudget, _commit_result, _plain, _validate_counts, _validate_inputs,
)
from ..query_sampling_v001.features import compile_h_context
from ..query_sampling_v001.geometry import compile_geometry
from ..query_sampling_v001.learning import InputAncestry
from .contract import AdaptiveCounts, PreparedContext, PROTOCOL_RULE
from .direct import AdaptiveDirectROI, DirectState, compile_direct_features, fit_direct
from .features import ContrastTrainingROI, FeatureScaler, fit_feature_scaler, raw_edge_targets
from .inference import final_endpoint_sets, reconstruct_final
from .learning import MomentFitOptions, MomentState, fit_conditional_contrast
from .real_adapter import INTEGRITY_POLICY, MODEL_IDS, PREDICTION_STATUS
from .release import ARMS, CACHED_ARMS, FIXED_OPTIONS, FIXED_SCREEN, NEW_ARMS


@dataclass(frozen=True)
class AdaptiveRunOptions:
    execution_kind: str = 'actual_scientific'
    feature_width: int = 768
    n_components: int = 8
    conditional_feature_width: int = 260
    direct_feature_width: int = 387
    tile_width: int = 4
    tile_origin: tuple = (0, 0)
    endpoint_budget: int = 4
    moment_lambda: float = .001
    moment_radius: float = 10.
    moment_max_steps: int = 500
    moment_max_seconds: float = 60.
    moment_max_halvings: int = 40
    moment_gap_relative_tolerance: float = 1e-6
    direct_lambda: float = 1.
    seed: int = 20261017
    primary_output_policy: str = 'positive_convex_RB_unclipped'
    max_stage_seconds: float = 360.
    max_total_seconds: float = 3000.
    max_rss_bytes: int = 3 * 1024 ** 3
    max_output_bytes: int = 256 * 1024 ** 2
    cpu_threads: int = 1

    def __post_init__(self):
        from .release import _options
        _options(_plain(asdict(self)))


def _write(path, value):
    """Every newly produced artifact is exclusive; a failure never overwrites."""
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(_plain(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def _files(path):
    return tuple(sorted(p for p in Path(path).rglob('*') if p.is_file()))


def _pin(path, root):
    path = Path(path)
    return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
            'sha256': sha256(path.read_bytes()).hexdigest()}


def _identity(value):
    return sha256(json.dumps(_plain(value), sort_keys=True,
                            separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _account_fit(budget, name, model, seconds):
    # Charge the returned object before any persistence or post-stage cap check.
    detail = _plain(model.cost)
    if detail.get('fitting_objects') != 1:
        raise ValueError('A returned scaler/regressor must declare its actual fitting object')
    updates = detail.get('accepted_projected_steps', detail.get('optimizer_updates', 0))
    components = detail.get('learned_components', detail.get('learned_transform_components', 1))
    budget.fit(name, seconds, components=components, updates=updates, detail=detail)


def _costs(budget, genuine, projection=None):
    costs = budget.report(enforce=False)
    costs['closed_solves'] = sum(f['detail'].get('closed_form_solves',
                                      f['detail'].get('closed_solves', 0)) for f in budget.fits)
    costs['projected_gradient_accepted_steps'] = sum(
        f['detail'].get('accepted_projected_steps', 0) for f in budget.fits)
    costs['objective_gradient_evaluations'] = sum(
        f['detail'].get('objective_gradient_evaluations', 0) for f in budget.fits)
    costs['scientific_fit_count'] = costs['fit_object_count'] if genuine else 0
    costs['scientific_optimizer_updates'] = costs['optimizer_updates'] if genuine else 0
    costs['genuine_scientific_fitting_objects'] = costs['scientific_fit_count']
    costs['scientific_calls'] = int(genuine)
    costs['new_AdamW_updates'] = costs['new_mean_Armijo_steps'] = 0
    costs['new_training_FW_iterations'] = costs['new_deployment_FW_iterations'] = 0
    costs['optimizer_update_kind'] = 'conditional_moment_projected_gradient_only'
    costs['cached_controls'] = {'new_fits': 0, 'new_optimizer_steps': 0,
        'historical_scientific_invocations': 9, 'historical_fitting_objects': 47,
        'boundary': 'separate inherited historical ledger; never added as new work'}
    if projection is not None:
        costs['inherited_projection_fitting_objects'] = 2
        costs['inherited_projection_costs'] = _plain(projection.fit_costs)
    if not genuine:
        costs['scope'] = 'invented disk fixture computations only; zero scientific calls/fits'
    return costs


def run_adaptive_development(release, *, invocation_started=None):
    """Consume one new lease, including failures; no retry, resume or old fits."""
    from .release import VerifiedAdaptiveRelease
    entered = perf_counter()
    if type(release) is not VerifiedAdaptiveRelease:
        raise TypeError('NEW exact VerifiedAdaptiveRelease required')
    if invocation_started is not None and (
            isinstance(invocation_started, bool) or not isinstance(invocation_started, (int, float))
            or not np.isfinite(invocation_started) or invocation_started > entered):
        raise ValueError('Observed monotonic invocation start required')
    release.assert_claimed()
    release.begin_invocation()
    options = AdaptiveRunOptions(**dict(release.options))
    budget = PilotBudget(options, release.output_dir,
        started=entered if invocation_started is None else invocation_started,
        start_boundary='adaptive API entry excludes caller preflight/imports' if invocation_started is None
        else 'CLI after argument parsing includes verifier/lease/numerical imports; interpreter startup excluded')
    try:
        import torch
        from threadpoolctl import threadpool_limits
        torch.set_num_threads(1)
        from .real_adapter import load_adaptive_inputs
        with threadpool_limits(limits=1):
            inputs = budget.stage('H_and_inherited_PCA8_loading', lambda: load_adaptive_inputs(release))
            return _run(inputs, release, options, budget)
    except Exception as error:
        path = release.output_dir / 'failure.json'
        if not path.exists():
            _write(path, {'status': 'ADAPTIVE_FAILURE_NO_RETRY', 'error_type': type(error).__name__,
                'message': str(error)[:4096], 'costs': _costs(budget, not release.is_fixture),
                'scientific_evidence': False, 'complete_primary_saved': False})
        raise


def _score(prepared, state):
    # Explicit H/scaler/model preparation; no target RNA is retained here.
    return state.prepare_policy(prepared)


def _uniform(prepared):
    def score(i, pilot):
        values = np.ones(prepared.design.n_edges)
        values[i] = 0.
        return values
    return score


def _compatible_history(prepared, endpoints):
    """Select one replay history using geometry alone, never RNA or scores."""
    if prepared.is_census:
        return None
    selected = set(endpoints)
    edges = [i for i, ids in enumerate(prepared.design.edge_ids) if set(ids) <= selected]
    i, f = edges[:2]
    union = set(prepared.design.edge_ids[i]) | set(prepared.design.edge_ids[f])
    return i, f, tuple(v for v in endpoints if v not in union)


def _training_rows(prepared, counts):
    native = counts.aligned(prepared.design.support_ids)
    active = set(prepared.active_endpoint_ids)
    required = np.asarray([v in active for v in prepared.design.support_ids])
    if not native.observed[required].all():
        raise ValueError('Original active fitting population cannot shrink for missing RNA')
    # Preserve missing isolated RNA as missing, retaining the complete H
    # catalogue and original ROI mass. No edge/scaler/target reads these rows.
    missing_inactive = ~native.observed & ~required[:, None]
    return native.values, native.observed, int(missing_inactive.sum())


def _fitting_final(prepared, counts, endpoints, ordinal):
    selected = counts.aligned(endpoints)
    if not selected.observed.all():
        raise ValueError('Every fitting final-S endpoint must have the fixed six genes')
    return AdaptiveCounts(prepared.design.fingerprint, endpoints, SIX_GENE_IDS,
        selected.values, prepared.identity, 'fitting-final:' + prepared.identity + ':' + str(ordinal), 'final')


def _run(inputs, release, options, budget):
    output = release.output_dir
    genuine = not release.is_fixture
    evidence = 'scientific' if genuine else 'constructed'
    entries, coverage_record, events, opened = {}, {}, [], []
    projection = None
    try:
        for name in ('models', 'fields', 'plans', 'predictions'):
            (output / name).mkdir(exist_ok=False)
        images, coverage, projection = inputs.images, inputs.coverage, inputs.projection
        _validate_inputs(images, coverage, options)
        if (projection.identity != release.projection['expected_identity']
                or projection.n_components != 8):
            raise ValueError('The original training-only frozen PCA8 must be inherited exactly')
        projection.save(output / 'models/projection')
        fit_sources = tuple(images[c].source_group for c in FIT_CASE_IDS)
        held_sources = tuple(images[c].source_group for c in EVAL_CASE_IDS)

        def prepare_H():
            for case in ALL_CASE_IDS:
                image = images[case]
                plan = build_tile_queries(image, tile_width=4, tile_origin=(0, 0))
                eligible = metadata_query_eligibility(plan, coverage[case])
                entries[case] = []
                coverage_record[case] = {'case_id': case, 'source_group': image.source_group,
                    'query_ids': plan.query_ids, 'eligible': eligible.available,
                    'reasons': eligible.reasons, 'n_occupied': len(plan.queries),
                    'n_eligible': int(eligible.available.sum())}
                for index, unit in enumerate(plan.queries):
                    if not eligible.available[index]:
                        continue
                    take = list(unit.native_indices)
                    design = compile_geometry(tuple(image.support_ids[i] for i in take),
                        image.native_grid_xy[take], query_id=unit.query_id,
                        source_group=image.source_group, geometry_input_id=image.input_identity)
                    context = compile_h_context(design, image, projection,
                        expected_projection_identity=projection.identity)
                    prepared = PreparedContext(design, context)
                    states = final_endpoint_sets(prepared)
                    entries[case].append({'index': index, 'prepared': prepared, 'states': states,
                        'histories': tuple(_compatible_history(prepared, s) for s in states)})
            if entries['A1'] or any(not entries[c] for c in FIT_CASE_IDS + EVAL_CASE_IDS):
                raise ValueError('The fixed source population cannot shrink; A1 remains unavailable')
            bank = (sum(x['n_occupied'] for x in coverage_record.values()),
                sum(coverage_record[c]['n_eligible'] for c in FIT_CASE_IDS),
                sum(coverage_record[c]['n_eligible'] for c in EVAL_CASE_IDS))
            if genuine and bank != (304, 67, 189):
                raise ValueError('The frozen original304/67/189ROI bank changed')
        budget.stage('all_eight_H_geometry_and_support_before_counts', prepare_H)
        _write(output / 'coverage_before_counts.json', coverage_record)
        _write(output / 'options.json', asdict(options))
        events.append('ALL_EIGHT_H_GEOMETRY_AND_ELIGIBILITY_BEFORE_COUNTS')

        training, fit_counts, inactive_placeholders = [], {}, {}
        for case in FIT_CASE_IDS:
            counts = budget.stage('fitting_count_loading:' + case,
                                  lambda c=case: inputs.load_fitting_counts(c))
            _validate_counts(images[case], coverage[case], counts, options.execution_kind)
            fit_counts[case] = counts
            for entry in entries[case]:
                prepared = entry['prepared']
                rows, observed, inactive = _training_rows(prepared, counts)
                ancestry = (InputAncestry(images[case].input_identity, images[case].source_group),
                    InputAncestry(counts.input_identity, images[case].source_group, modality='training_truth'))
                training.append(ContrastTrainingROI(prepared.design, prepared.image_context, rows, ancestry,
                                                     observed=observed))
                entry['ancestry'] = ancestry
                entry['training_T'] = float(raw_edge_targets(prepared.design, rows, observed=observed).mean())
                inactive_placeholders[prepared.design.query_id] = inactive
            events.append('fitting_counts:' + case)

        boundary = dict(allowed_fit_sources=fit_sources, held_sources=held_sources, evidence_kind=evidence)
        scaler = budget.stage('fit:shared_H16_RNA13_scaler',
            lambda: fit_feature_scaler(training, **boundary),
            on_complete=lambda m, s: _account_fit(budget, 'feature_scaler', m, s))
        scaler.save(output / 'models/feature_scaler')
        scaler = FeatureScaler.load(output / 'models/feature_scaler')
        fit_options = MomentFitOptions(max_steps=options.moment_max_steps,
            max_seconds=options.moment_max_seconds, max_halvings=options.moment_max_halvings,
            relative_gap_tolerance=options.moment_gap_relative_tolerance,
            lambda_m=options.moment_lambda, radius=options.moment_radius)
        models = {}
        for name, no_rna in (('moment_adaptive', False), ('moment_no_rna', True)):
            state = budget.stage('fit:' + name, lambda no_rna=no_rna:
                fit_conditional_contrast(training, scaler, no_rna=no_rna, options=fit_options, **boundary),
                on_complete=lambda m, s, name=name: _account_fit(budget, name, m, s))
            state.save(output / 'models' / name)
            models[name] = MomentState.load(output / 'models' / name)
        adaptive, no_rna = models['moment_adaptive'], models['moment_no_rna']
        uniform_id = _identity({'rule': PROTOCOL_RULE, 'policy': 'uniform_second_original_edge',
                                'PCA8': projection.identity})
        policy_ids = (adaptive.identity, no_rna.identity, uniform_id)
        if len(set(policy_ids)) != 3:
            raise ArithmeticError('The three frozen policy identities must be distinct')

        def prepare_policy_bundles():
            for case in ALL_CASE_IDS:
                for entry in entries[case]:
                    prepared = entry['prepared']
                    entry['prepared_adaptive_policy'] = _score(prepared, adaptive)
                    entry['prepared_no_rna_policy'] = _score(prepared, no_rna)
        budget.stage('prepare_frozen_H_only_policy_bundles_before_held_RNA',
                     prepare_policy_bundles)

        direct_records = []
        def direct_training():
            for case in FIT_CASE_IDS:
                for entry in entries[case]:
                    prepared = entry['prepared']
                    score_a = entry['prepared_adaptive_policy']
                    score_n = entry['prepared_no_rna_policy']
                    Z, p = [], []
                    for ordinal, endpoints in enumerate(entry['states']):
                        observation = _fitting_final(prepared, fit_counts[case], endpoints, ordinal)
                        a = reconstruct_final(prepared, observation, score_a)
                        n = reconstruct_final(prepared, observation, score_n)
                        z, _, _ = compile_direct_features(prepared, observation, a, n, score_a)
                        Z.append(z); p.append(a.probability)
                    direct_records.append(AdaptiveDirectROI(prepared, np.asarray(Z), np.asarray(p),
                        entry['training_T'], entry['ancestry'], policy_identity=adaptive.identity))
        budget.stage('direct_training_all_supported_S_actual_adaptive_p', direct_training)
        direct = budget.stage('fit:adaptive_direct', lambda: fit_direct(direct_records, **boundary),
            on_complete=lambda m, s: _account_fit(budget, 'adaptive_direct', m, s))
        direct.save(output / 'models/adaptive_direct')
        direct = DirectState.load(output / 'models/adaptive_direct')
        # Fitting-only RNA and feature rows are deliberately absent from held
        # score closures; no target-dependent learner update is possible here.
        del training, direct_records, fit_counts

        barrier = PredictionBarrier(output, MODEL_IDS, tuple('case_plan:' + c for c in ALL_CASE_IDS))
        barrier.register_model('projection', (output / 'models/projection.json', output / 'models/projection.npz'))
        for name in MODEL_IDS[1:]:
            barrier.register_model(name, _files(output / 'models' / name))
        contexts = {}
        def persist_H_and_policies():
            for case in ALL_CASE_IDS:
                contexts[case] = {}
                files, records = [], []
                folder = output / 'fields' / case
                folder.mkdir()
                for entry in entries[case]:
                    prepared = entry['prepared']; design = prepared.design
                    contexts[case][prepared.identity] = prepared
                    stem = folder / str(entry['index'])
                    path = stem.with_suffix('.npz')
                    with path.open('xb') as stream:
                        np.savez_compressed(stream, H=prepared.image_context.features,
                            support_ids=np.asarray(design.support_ids), native_grid_xy=design.native_grid_xy,
                            edges=design.edges, final_endpoint_sets=np.asarray(entry['states']))
                    files.append(path)
                    records.append({'index': entry['index'], 'query_id': design.query_id,
                        'source_group': design.source_group, 'geometry_fingerprint': design.fingerprint,
                        'geometry_input_id': design.geometry_input_id, 'prepared_identity': prepared.identity,
                        'H_identity': prepared.image_context.identity, 'H_feature_identity': prepared.image_context.feature_identity,
                        'n_edges': design.n_edges, 'support_budget': prepared.support_budget,
                        'is_census': prepared.is_census, 'n_final_sets': len(entry['states']),
                        'pilot': 'uniform_original_edge', 'padding': 'uniform_active_remaining',
                        'field': _pin(path, output)})
                plan = output / 'plans' / (case + '_case_plan.json')
                _write(plan, {'case_id': case, 'source_group': images[case].source_group,
                    'coverage': coverage_record[case], 'allowed_prepared_context_identities': sorted(contexts[case]),
                    'allowed_policy_identities': sorted(policy_ids), 'records': records,
                    'adaptive_state_identity': adaptive.identity, 'no_rna_state_identity': no_rna.identity,
                    'direct_state_identity': direct.identity, 'protocol': PROTOCOL_RULE,
                    'complete_RNA_dependent_laws': 'not available before each pilot; frozen definitions only'})
                barrier.register_field('case_plan:' + case, (plan, *files))
        budget.stage('persist_all_H_geometry_models_and_policy_definitions', persist_H_and_policies)
        budget.stage('all_H_model_policy_barrier', barrier.seal)
        events.append('ALL_H_MODELS_POLICIES_AND_EIGHT_PLANS_SEALED_BEFORE_HELD_DECODE')
        manifests, banks = {}, {}
        for case in EVAL_CASE_IDS:
            banks[case] = budget.stage('held_simulator_decode_once:' + case,
                lambda c=case: inputs.open_held_case(c, barrier, contexts[c]))
            opened.append(case); events.append('isolated_held_simulator:' + case)
            manifests[case] = _case_predictions(case, entries[case], banks[case], adaptive, no_rna,
                direct, uniform_id, barrier, release, budget)
            events.append('case_predictions_persisted:' + case)
        events.append('ALL_CASE_PREDICTIONS_AND_ACTUAL_LAWS_PERSISTED_BEFORE_ANY_TRUTH_OR_BASELINE_SCORE')
        source_risks, diagnostics = {}, []
        # No cached numerical outcome is imported into a training/policy path.
        cached = budget.stage('postprediction_cached_fixed_control_validation',
            lambda: _load_cached_controls(release, coverage_record))
        events.append('cached_fixed_control_JSON_first_numeric_access_after_all_predictions')
        for case in EVAL_CASE_IDS:
            risks, rows = budget.stage('separate_full_truth_scoring:' + case,
                lambda c=case: _score_case(c, manifests[c], banks[c], cached, output))
            source_risks[case] = risks; diagnostics.extend(rows)
        barrier.verify(); release.assert_claimed(); budget.check('all_scores_complete')
        primary = {a: float(np.mean([source_risks[c][a] for c in EVAL_CASE_IDS])) for a in ARMS}
        result = {'status': 'ADAPTIVE_ACTUAL_COMPLETE', 'scientific_evidence': genuine,
            'input_material_kind': 'declared_actual_data' if genuine else 'invented_disk_fixture',
            'execution_kind': options.execution_kind, 'release_identity': release.identity,
            'primary_source_equal_design_MSE': primary, 'source_risks': source_risks,
            'screen': _screen(primary, source_risks), 'ROI_diagnostics': diagnostics,
            'coverage': coverage_record, 'inactive_missing_fitting_entries_ignored_by_all_edges': inactive_placeholders,
            'events': events, 'held_simulator_decoded_once_cases': opened,
            'costs': _costs(budget, genuine, projection), 'preassay_barrier_audit': barrier.audit_snapshot(),
            'frozen_model_identities': {**{k: v.identity for k, v in models.items()},
                'feature_scaler': scaler.identity, 'adaptive_direct': direct.identity, 'projection': projection.identity},
            'cached_control_pins': release.configuration['baseline'], 'new_arms': NEW_ARMS,
            'raw_unclipped_RB': True, 'raw_direct_preserved_with_separate_range_control': True,
            'information_contract': 'H plus fixed six raw genes at B=min4 unique active native endpoints; two RNA rounds',
            'budget_contract': '6B entries PER hypothetical acquisition; full enumeration cumulatively accesses the field',
            'integrity_policy': INTEGRITY_POLICY,
            'limits': 'all8cases remain adaptive; unknown patient/QC/encoder aliases; no physical-turnaround equivalence, significance, untouched confirmation or universal risk claim'}
        _commit_result(output, result, budget)
        return result
    except Exception as error:
        _write(output / 'failure.json', {'status': 'ADAPTIVE_FAILURE_NO_RETRY',
            'scientific_evidence': False, 'error_type': type(error).__name__, 'message': str(error)[:4096],
            'events': events, 'held_simulator_open_cases': opened, 'costs': _costs(budget, genuine, projection),
            'complete_primary_saved': (output / 'result.json').exists(),
            'computed_primary_before_failure': result.get('primary_source_equal_design_MSE') if 'result' in locals() else None,
            'partial_fitting_limit': 'returned objects and their steps charged; a solver raising before return has unknown partial work'})
        raise


def _case_predictions(case, entries, bank, adaptive, no_rna, direct, uniform_id, barrier, release, budget):
    output = release.output_dir
    barrier.verify(); release.assert_claimed()
    archive, arrays = output / 'predictions' / (case + '.npz'), {}
    rng = np.random.default_rng(FIXED_OPTIONS['seed'])
    rng_before = _plain(rng.bit_generator.state)
    journal_path = output / 'predictions' / (case + '_acquisitions.jsonl.gz')
    buffers = {e['index']: {'entry': e,
        'values': {a: [] for a in NEW_ARMS}, 'probabilities': {a: [] for a in NEW_ARMS},
        'parent_mean': [], 'parent_second': [], 'negative': [], 'q_movement': [],
        'residuals': [], 'coefficients': [], 'counts': [],
        'noRNA_companion': [], 'uniform_companion': [],
        'q_audit': [np.zeros((e['prepared'].design.n_edges, e['prepared'].design.n_edges)) for _ in range(2)],
        'q_seen': [set(), set()]} for e in entries}

    def predict_law(policy_index, journal):
        policy_name = NEW_ARMS[policy_index]
        identity = (adaptive.identity, no_rna.identity, uniform_id)[policy_index]
        for entry in entries:
            prepared = entry['prepared']; design = prepared.design
            buf = buffers[entry['index']]
            score = (entry['prepared_adaptive_policy'],
                     entry['prepared_no_rna_policy'], _uniform(prepared))[policy_index]
            for ordinal, (endpoints, history) in enumerate(zip(entry['states'], entry['histories'])):
                acquisition_id = _identity({'release': release.config_sha256, 'case': case,
                    'prepared': prepared.identity, 'policy': identity, 'final_S_ordinal': ordinal})
                broker = bank.new_acquisition(prepared, score, policy_identity=identity,
                                              acquisition_identity=acquisition_id)
                acquisition = broker.run(rng, exact_history=history)
                observation, prediction = acquisition.observation, acquisition.prediction
                if set(observation.endpoint_ids) != set(endpoints):
                    raise ArithmeticError('H-only exact replay produced a different final S')
                buf['values'][policy_name].append(prediction.value)
                buf['probabilities'][policy_name].append(prediction.probability)
                journal.write((json.dumps(_plain({'query_id': design.query_id, 'S_ordinal': ordinal,
                    'arm': policy_name, 'acquisition_identity': acquisition_id,
                    'final_counts_identity': observation.identity,
                    'final_request_identity': observation.request_identity,
                    'mode': acquisition.mode, 'policy_identity': identity,
                    'unique_endpoint_count': acquisition.unique_endpoints_observed,
                    'replayed_history_probability': acquisition.history_probability,
                    'probability_used_for_risk': 'actual final-S probability, not replay history probability',
                    'events': acquisition.events, 'conditional_scores': prediction.conditional_scores,
                    'compatible_histories': prediction.compatible_histories,
                    'diagnostic_residuals': prediction.diagnostics}), separators=(',', ':'),
                    allow_nan=False) + '\n').encode())
                # These compact matrices collect evidence AFTER fresh S-only
                # acquisitions. No inference callback ever reads them.
                if policy_index < 2:
                    for pilot, q in prediction.conditional_probabilities.items():
                        if pilot in buf['q_seen'][policy_index] and not np.allclose(
                                buf['q_audit'][policy_index][pilot], q, rtol=2e-13, atol=2e-14):
                            raise ArithmeticError('Pilot-only q differs across final-S acquisitions')
                        buf['q_audit'][policy_index][pilot] = q
                        buf['q_seen'][policy_index].add(pilot)
                if policy_index == 0:
                    a = prediction
                    # Direct features receive a new lawful readout compiled from
                    # this SAME S and the frozen noRNA state. It is not scored as
                    # unbiased under the adaptive law. Its own-law acquisitions
                    # below are fresh, never supplied these companion outputs.
                    n = reconstruct_final(prepared, observation, entry['prepared_no_rna_policy'])
                    u = reconstruct_final(prepared, observation, _uniform(prepared))
                    raw_value = direct.predict(prepared, observation, a, n,
                                               entry['prepared_adaptive_policy'])
                    t_observed = raw_edge_targets_for_final(prepared, observation)
                    range_value = float(np.clip(raw_value, min(t_observed), max(t_observed)))
                    for arm, value in (('adaptive_direct_raw', raw_value), ('adaptive_direct_range', range_value)):
                        buf['values'][arm].append(value)
                        buf['probabilities'][arm].append(a.probability)
                    buf['noRNA_companion'].append((n.value, n.probability))
                    buf['uniform_companion'].append((u.value, u.probability))
                    buf['coefficients'].append(a.coefficients)
                    buf['counts'].append(observation.counts)
                    buf['parent_mean'].append(a.parent_conditional_mean)
                    buf['parent_second'].append(a.parent_conditional_second_moment)
                    buf['negative'].append(sum(h.conditional_probability for h in a.compatible_histories if h.parent_value < 0))
                    buf['q_movement'].append((sum(np.abs(a.conditional_probabilities[i] - n.conditional_probabilities[i]).sum()
                        for i in a.conditional_probabilities), sum(np.abs(a.conditional_probabilities[i]
                        - u.conditional_probabilities[i]).sum() for i in a.conditional_probabilities)))
                    buf['residuals'].append(max(abs(v) for v in a.diagnostics.values()))
                else:
                    companion = buf['noRNA_companion' if policy_index == 1 else 'uniform_companion'][ordinal]
                    if (prediction.value, prediction.probability) != companion:
                        raise ArithmeticError('Fresh own-law acquisition differs from frozen same-S companion readout')
                if ordinal % 32 == 0:
                    budget.check('exact_S:' + case + ':' + policy_name + ':' + str(entry['index']) + ':' + str(ordinal))

    with journal_path.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as journal:
        # One prospective cap per named SOURCE-LAW; adaptive includes its paired
        # direct output and same-S diagnostic companions. No combined-three-law
        # stage can silently consume a different interpretation of that ceiling.
        for policy_index, name in enumerate(NEW_ARMS[:3]):
            budget.stage('sparse_' + name + '_predictions:' + case,
                lambda i=policy_index: predict_law(i, journal))

    rows = []
    def persist_predictions():
        for entry in entries:
            prepared = entry['prepared']; design = prepared.design
            buf = buffers[entry['index']]
            values = {k: np.asarray(v) for k, v in buf['values'].items()}
            probabilities = {k: np.asarray(v) for k, v in buf['probabilities'].items()}
            for p in probabilities.values():
                if not np.isfinite(p).all() or np.any(p <= 0) or abs(float(p.sum()) - 1) > 2e-11:
                    raise ArithmeticError('Actual adaptive/noRNA/uniform final-S law lost positive normalized support')
            prefix = 'ROI' + str(entry['index']) + '_'
            for arm in NEW_ARMS:
                arrays[prefix + arm] = values[arm]
                arrays[prefix + arm + '_actual_p'] = probabilities[arm]
            arrays[prefix + 'final_endpoint_ids'] = np.asarray(entry['states'])
            arrays[prefix + 'final_counts'] = np.asarray(buf['counts'])
            arrays[prefix + 'adaptive_coefficients'] = np.asarray(buf['coefficients'])
            arrays[prefix + 'native_edge_ids'] = np.asarray(design.edge_ids)
            for i, name in enumerate(('adaptive', 'no_rna')):
                if not prepared.is_census and buf['q_seen'][i] != set(range(design.n_edges)):
                    raise ArithmeticError('Every original pilot must occur in the postobservation q audit')
                arrays[prefix + name + '_q_by_pilot'] = buf['q_audit'][i]
            for name, data in (('parent_mean', buf['parent_mean']), ('parent_second', buf['parent_second']),
                               ('parent_negative_conditional_mass', buf['negative']), ('q_movement_L1', buf['q_movement']),
                               ('maximum_identity_residual', buf['residuals'])):
                arrays[prefix + name] = np.asarray(data)
            rows.append({'entry': entry, 'values': values, 'probabilities': probabilities,
                'parent_mean': np.asarray(buf['parent_mean']), 'parent_second': np.asarray(buf['parent_second']),
                'negative': np.asarray(buf['negative']), 'q_movement': np.asarray(buf['q_movement']),
                'max_residual': max(buf['residuals'])})
        with archive.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
    budget.stage('persist_all_source_law_predictions:' + case, persist_predictions)
    barrier.verify(); release.assert_claimed()
    receipt = output / 'predictions' / (case + '_predictions.json')
    _write(receipt, {'case_id': case, 'source_group': entries[0]['prepared'].design.source_group,
        'status': PREDICTION_STATUS,
        'allowed_prepared_context_identities': sorted(e['prepared'].identity for e in entries),
        'allowed_policy_identities': sorted((adaptive.identity, no_rna.identity, uniform_id)),
        'predictions': _pin(archive, output), 'acquisition_journal': _pin(journal_path, output),
        'arrays': sorted(arrays), 'rng_before': rng_before, 'rng_after': rng.bit_generator.state,
        'mode': 'exact_history_replay; actual final-S law used for risk; no history probability substitution'})
    return {'rows': rows, 'receipt': receipt, 'receipt_sha256': sha256(receipt.read_bytes()).hexdigest()}


def raw_edge_targets_for_final(prepared, observation):
    rows = {v: x for v, x in zip(observation.endpoint_ids, observation.counts)}
    return [(float(rows[u][:2].sum()) * float(rows[v][2:].sum())
        + float(rows[v][:2].sum()) * float(rows[u][2:].sum())) / 2
        for u, v in prepared.design.edge_ids if u in rows and v in rows]


def _load_cached_controls(release, coverage_record):
    """Called only after all current predictions; the sole old-outcome reader."""
    from .release import _guard
    baseline = release.configuration['baseline']
    records = {}
    for name in ('config', 'result', 'independent_check', 'summary'):
        pin = _guard._pin(_plain(baseline[name]), release.input_root, _guard._CONFIG_CAP)
        pin.verify()
        records[name] = json.loads(pin.path.read_text(encoding='utf-8'))
    config, result = records['config'], records['result']
    expected = baseline['expected_config_sha256']
    if (result.get('status') != 'JOINT_ACTUAL_COMPLETE' or result.get('scientific_evidence') is not True
            or result.get('execution_kind') != 'actual_scientific'
            or result.get('release_identity', {}).get('config_sha256') != expected):
        raise ValueError('Cached controls require the exact completed scientific ninth invocation')
    for key in ('genes', 'programs', 'query'):
        if _plain(config.get(key)) != _plain(release.configuration[key]):
            raise ValueError('Cached control changed native target/gene/program identity')
    for case in ALL_CASE_IDS:
        old = result.get('coverage', {}).get(case, {})
        current = _plain(coverage_record[case])
        for key in ('case_id', 'source_group', 'query_ids', 'eligible', 'n_occupied', 'n_eligible'):
            if _plain(old.get(key)) != current[key]:
                raise ValueError('Cached control changed original case/source/ROI population: ' + case + ':' + key)
        # Numeric input pins must match exactly, not only the case labels.
        if _plain(config.get('cases', {}).get(case)) != _plain(release.cases[case]):
            raise ValueError('Cached controls require the same exact operational input bank')
    if _plain(config.get('projection')) != _plain(release.projection):
        raise ValueError('Cached controls require the same inherited PCA state')
    _validate_cached_attestations(records, expected, baseline)
    rows = result.get('ROI_diagnostics')
    if not isinstance(rows, list):
        raise ValueError('Cached control requires exact original ROI diagnostics')
    cached = {}
    for row in rows:
        key = (row.get('case_id'), row.get('query_id'))
        if key in cached or key[0] not in EVAL_CASE_IDS or set(row.get('arms', {})) != set(CACHED_ARMS):
            raise ValueError('Cached controls cannot duplicate/select/add original ROI outcomes')
        cached[key] = row
    expected_keys = {(c, q) for c in EVAL_CASE_IDS for q, eligible in
        zip(coverage_record[c]['query_ids'], coverage_record[c]['eligible']) if eligible}
    if set(cached) != expected_keys:
        raise ValueError('All original held ROIs must match the complete cached controls')
    for case in EVAL_CASE_IDS:
        for arm in CACHED_ARMS:
            values = [float(row['arms'][arm]['design_expected_mse'])
                      for key, row in cached.items() if key[0] == case]
            reported = result.get('source_risks', {}).get(case, {}).get(arm)
            if reported is None or not np.isclose(np.mean(values), reported, rtol=2e-11, atol=2e-12):
                raise ValueError('Cached source/ROI control risk aggregation differs')
    return cached


def _validate_cached_attestations(records, expected, baseline):
    # The frozen independent check/summary are validated by exact byte pins
    # first. Their explicit identity/status fields are checked here as well.
    check, summary = records['independent_check'], records['summary']
    if (check.get('status') != 'INDEPENDENT_JOINT_CHECK_PASSED'
            or check.get('scientific_evidence') is not True):
        raise ValueError('Cached control independent check must have a completed PASS status')
    check_config = check.get('config_sha256', check.get('configuration_sha256'))
    if check_config != expected:
        raise ValueError('Cached independent check refers to a different configuration')
    if (summary.get('schema') != 'virtualst.query_joint_design.actual_summary.v1'
            or summary.get('status') != 'COMPLETE_INDEPENDENTLY_VERIFIED'
            or summary.get('scientific_evidence') is not True
            or summary.get('actual_config', {}).get('sha256') != expected
            or summary.get('source_result', {}).get('sha256') != baseline['result']['sha256']
            or summary.get('independent_check', {}).get('sha256') != baseline['independent_check']['sha256']
            or summary.get('fixed_object_expansion') != 'STOP_FIXED_OBJECT_EXPANSION_BY_PROSPECTIVE_SCREEN'):
        raise ValueError('Cached summary must bind the exact completed independent check/result/config')
    for key in ('result_sha256',):
        if key in check and check[key] != baseline['result']['sha256']:
            raise ValueError('Cached independent check does not bind the pinned result bytes')
    # Independent re-computation may round scalars; compare by the frozen
    # checker tolerance rather than demand identical decimal encodings.
    result = records['result']
    for record in (check, summary):
        for arm in CACHED_ARMS:
            if not np.isclose(record.get('primary_source_equal_design_MSE', {}).get(arm, np.nan),
                    result['primary_source_equal_design_MSE'][arm], rtol=2e-10, atol=1e-8):
                raise ValueError('Cached independent primary risk differs from pinned result')
            for case in EVAL_CASE_IDS:
                if not np.isclose(record.get('source_risks', {}).get(case, {}).get(arm, np.nan),
                        result['source_risks'][case][arm], rtol=2e-10, atol=1e-8):
                    raise ValueError('Cached independent source risk differs from pinned result')


def _score_case(case, manifest, bank, cached, output):
    risks, rows = {a: [] for a in ARMS}, []
    for item in manifest['rows']:
        prepared = item['entry']['prepared']; design = prepared.design
        t = bank.truth_for_evaluation(prepared, predictions_path=manifest['receipt'],
                                     expected_sha256=manifest['receipt_sha256'])
        target = float(t.mean())
        old = cached[(case, design.query_id)]
        if (old['n_edges'] != design.n_edges or old['endpoint_budget'] != prepared.support_budget
                or not np.isclose(old['target'], target, rtol=2e-12, atol=2e-12)):
            raise ValueError('Cached controls differ in exact ROI target/edge population/endpoint budget')
        row = {'case_id': case, 'source_group': design.source_group, 'query_id': design.query_id,
            'geometry_fingerprint': design.fingerprint, 'prepared_identity': prepared.identity,
            'n_edges': design.n_edges, 'endpoint_budget': prepared.support_budget,
            'census': prepared.is_census, 'target': target, 'arms': {}}
        for arm in NEW_ARMS:
            values, p = item['values'][arm], item['probabilities'][arm]
            mean = float(p @ values)
            mse, variance = float(p @ ((values - target) ** 2)), float(p @ ((values - mean) ** 2))
            if not np.isfinite([mean, mse, variance]).all():
                raise FloatingPointError('Nonfinite actual-law exact ROI risk')
            if arm in NEW_ARMS[:3] and abs(mean - target) > 2e-9 * (1 + abs(target)):
                raise ArithmeticError('Own actual adaptive/noRNA/uniform law lost finite-design unbiasedness')
            row['arms'][arm] = {'design_expected_mse': mse, 'design_bias': mean - target,
                                'design_variance': variance}
            risks[arm].append(mse)
        for arm in CACHED_ARMS:
            record = old['arms'][arm]
            if not np.isfinite([record['design_expected_mse'], record['design_bias'], record['design_variance']]).all():
                raise ValueError('Cached fixed control contains nonfinite risk')
            row['arms'][arm] = {**record, 'origin': 'immutable_cached_ninth_actual_same_ROI_target_B'}
            risks[arm].append(float(record['design_expected_mse']))
        p = item['probabilities']['adaptive_rb']
        parent_mse = float(p @ (item['parent_second'] - 2 * target * item['parent_mean'] + target * target))
        row['parent_RB'] = {'same_history_zero_extra_fit': True, 'parent_expected_mse': parent_mse,
            'RB_expected_mse': row['arms']['adaptive_rb']['design_expected_mse'],
            'parent_negative_output_probability': float(p @ item['negative']),
            'final_negative_output_probability': float(p @ (item['values']['adaptive_rb'] < 0)),
            'mean_sum_induced_pilot_q_L1_vs_noRNA_uniform': (p @ item['q_movement']).tolist(),
            'maximum_finite_identity_residual': item['max_residual']}
        if parent_mse + 2e-8 * (1 + parent_mse) < row['arms']['adaptive_rb']['design_expected_mse']:
            raise ArithmeticError('Parent-to-RB variance identity failed')
        rows.append(row)
    return {arm: float(np.mean(values)) for arm, values in risks.items()}, rows


def _screen(primary, source_risks):
    comparisons = {}
    candidate = primary['adaptive_rb']
    for arm in FIXED_SCREEN['comparators']:
        other = primary[arm]
        relative = None if other == 0 else 1 - candidate / other
        all_sources = all(source_risks[c]['adaptive_rb'] < source_risks[c][arm] for c in EVAL_CASE_IDS)
        comparisons[arm] = {'absolute_mse_reduction': other - candidate,
            'relative_mse_reduction': relative, 'strictly_lower_all_four_sources': all_sources,
            'passes': bool(other > 0 and candidate <= .8 * other and all_sources)}
    return {'definition': _plain(FIXED_SCREEN), 'comparisons': comparisons,
        'passes_each_of_twelve': all(x['passes'] for x in comparisons.values()),
        'interpretation': 'fixed prospective operational development screen; no significance claim'}
