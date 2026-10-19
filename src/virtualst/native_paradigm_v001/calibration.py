"""One genuine patient/block calibration recipe for three frozen dictionaries.

No neural fitting occurs here. Original B/theta and patient denominators remain
fixed in sensitivity scenarios; C supplies coefficients only after all H reads.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch

from virtualst.native_joint_operator_v001.model import (
    NativeJointOperatorModel, NativeJointOperatorPredictor, _model_check,
    decompose_joint_batch,
)
from virtualst.native_joint_operator_v001.dictionary import JointScenarioBank, _check_B_cases
from virtualst.native_joint_operator_v001.training import (
    compile_joint_codes, _add_costs, _costed_call,
)
from virtualst.native_joint_operator_v001.moments import compile_contrast_moments
from virtualst.native_joint_operator_v001.operator import solve_joint
from virtualst.native_joint_operator_v001.basis import fit_h_basis, basis_values
from virtualst.native_joint_operator_v001.calibration import JointCalibrationCase, _operator_report
from virtualst.native_joint_controls_v001.controls import (
    ControlDictionary, NativeExplanationPredictor, compile_control_dictionary,
    decompose_control_batch,
)
from virtualst.native_joint_controls_v001.calibration import (
    ControlScenarioBank, ControlCalibrationCase, fit_control_basis,
)
from virtualst.native_relation_v002.preprocessing import align_case
from virtualst.native_envelope_v001.risk import fit_coefficients
from virtualst.native_envelope_v001.certificate import repair_and_certify
from .contracts import (
    REFERENCE_ARMS, SCENARIO_RECIPE, COMPOSITION_RECIPE, ArmFitResult,
    NativeTrainingCase, SolverConfig, checked_arm, checked_ids, identity,
    array_identity, deadline_check, source_pins,
)


def _reference_arm(arm_id):
    checked_arm(arm_id)
    if arm_id not in REFERENCE_ARMS:
        raise ValueError('Only the three B/C reference arms use common calibration')
    return arm_id


def _dictionary(arm_id, dictionary):
    _reference_arm(arm_id)
    if arm_id == 'joint_regression':
        if type(dictionary) is not ControlDictionary or dictionary.kind != 'joint_regression':
            raise TypeError('Exact own joint_regression ControlDictionary required')
        dictionary._check()
        return dictionary.base_model, dictionary
    if type(dictionary) is not NativeJointOperatorModel:
        raise TypeError('Exact genuine compiled JCO dictionary required')
    if dictionary.config.mode != ('query' if arm_id == 'jco_query' else 'readout'):
        raise ValueError('JCO arm and actual dictionary mode disagree')
    state = _model_check(dictionary)
    if not state.operator_ids or len(state.training_patient_ids) < 2:
        raise ValueError('Nonempty genuine joint operator with original B>=2 required')
    return dictionary, state


def _cases(values, name, *, empty=False):
    values = tuple(values)
    if (not values and not empty) or any(type(case) is not NativeTrainingCase for case in values):
        raise TypeError('Exact fitting-only NativeTrainingCase ' + name + ' required')
    checked_ids(tuple(case.case_id for case in values), name + ' cases', empty=empty)
    return tuple(sorted(values, key=lambda case: (case.patient_id, case.case_id)))


def scenario_declarations(B_cases, block_manifest):
    """H/ID-only declarations: canonical, then each patient and its blocks."""
    cases = _cases(B_cases, 'B')
    if type(block_manifest) is not dict or set(block_manifest) != {case.case_id for case in cases}:
        raise ValueError('Predeclared block manifest must map exactly original B cases')
    manifest = {}
    for case in cases:
        case.image.validate()
        labels = block_manifest[case.case_id]
        if (type(labels) not in (list, tuple) or len(labels) != case.image.n_supports
                or any(type(label) is not str or not label or len(label) > 512 for label in labels)):
            raise ValueError('Nonempty geometric blocks must align original B support IDs')
        manifest[case.case_id] = tuple(labels)
    declarations = [dict(kind='canonical', patient_id=None, block_id=None, excluded_supports={})]
    ids = ['canonical']
    for patient in sorted({case.patient_id for case in cases}):
        own = tuple(case for case in cases if case.patient_id == patient)
        declarations.append(dict(kind='patient', patient_id=patient, block_id=None,
            excluded_supports={case.case_id: list(case.image.support_ids) for case in own}))
        ids.append('delete:' + identity(dict(kind='patient', patient_id=patient, block_id=None)))
        for block in sorted({label for case in own for label in manifest[case.case_id]}):
            excluded = {case.case_id: [support for support, label in
                zip(case.image.support_ids, manifest[case.case_id]) if label == block] for case in own}
            declarations.append(dict(kind='block', patient_id=patient, block_id=block,
                excluded_supports={case_id: supports for case_id, supports in excluded.items() if supports}))
            ids.append('delete:' + identity(dict(kind='block', patient_id=patient, block_id=block)))
    return tuple(ids), tuple(declarations)


def _declaration_identity(ids, declarations):
    return identity(dict(scenario_recipe=SCENARIO_RECIPE,
        scenario_ids=list(ids), declarations=list(declarations)))


def _unchanged(arm_id, dictionary, versions, bound):
    base, frozen = _dictionary(arm_id, dictionary)
    if base._versions() != versions or frozen.identity != bound:
        raise ValueError('Original dictionary/theta/flags changed during common calibration')


def _canonical_replay(arm_id, dictionary, cases, caches, *, deadline, costs, prefix):
    base, frozen = _dictionary(arm_id, dictionary)
    bound = frozen.identity
    if arm_id == 'joint_regression':
        replay = _costed_call(compile_control_dictionary, costs, prefix, base, cases,
            base.preprocessing, caches, kind='joint_regression', deadline=deadline)
        _add_costs(costs, replay.costs, prefix)
        if replay.identity != bound:
            raise ValueError('Canonical raw-beta replay differs from frozen dictionary')
        return replay
    # A failed or unequal canonical replay cannot replace the old complete state.
    previous = (base._compiled_state, base._compiled_versions, base._compiled_code_versions)
    before = dict(base.costs)
    try:
        replay = _costed_call(compile_joint_codes, costs, prefix, base, cases,
            base.preprocessing, caches, deadline=deadline)
        if replay.identity != bound:
            raise ValueError('Canonical JCO replay differs from frozen compiled identity')
        return replay
    except BaseException:
        base._compiled_state, base._compiled_versions, base._compiled_code_versions = previous
        raise
    finally:
        _add_costs(costs, {key: value - before.get(key, 0) for key, value in base.costs.items()
            if type(value) in (int, float)}, prefix + 'model_')


def compile_common_scenarios(arm_id, dictionary, B_cases, block_manifest, *, caches=None,
                             deadline=math.inf):
    """Genuine banks with identical declarations and original-B denominators."""
    started = time.monotonic(); costs = dict(canonical_recompilations=0,
        patient_deletion_compilations=0, block_deletion_compilations=0,
        declaration_count=0, code_conversions=0, code_cpu_bridge_bytes=0)
    try:
        deadline_check(deadline)
        base, frozen = _dictionary(arm_id, dictionary)
        cases = _cases(B_cases, 'B')
        versions, bound = base._versions(), frozen.identity
        patients = frozen.training_patient_ids
        if caches is None:
            caches = {}
            for case in cases:
                deadline_check(deadline)
                caches[case.case_id] = _costed_call(base.encoder.prefix_cache, costs,
                    'prefix_', case.image)
            costs['prefix_cache_bytes'] = sum(value.nbytes for value in caches.values())
        cases = _check_B_cases(base, cases, caches)
        for case in cases:
            observed_counts = case.counts[case.observed]
            if bool((observed_counts != observed_counts.floor()).any()):
                raise ValueError('Original B supervision must be native integer captured counts')
        ids, declarations = scenario_declarations(cases, block_manifest)
        costs['declaration_count'] = len(declarations)
        costs['canonical_recompilations'] += 1
        _canonical_replay(arm_id, dictionary, cases, caches, deadline=deadline,
            costs=costs, prefix='canonical_')
        values = [dictionary.beta] if arm_id == 'joint_regression' else [frozen.codes.numpy()]
        availability = [] if arm_id == 'joint_regression' else [frozen.available.numpy()]
        records = []
        with torch.no_grad():
            for scenario_id, declaration in zip(ids[1:], declarations[1:]):
                deadline_check(deadline)
                _unchanged(arm_id, dictionary, versions, bound)
                moments = _costed_call(compile_contrast_moments, costs, 'moment_', base,
                    cases, base.preprocessing, caches, deadline=deadline,
                    excluded_supports=declaration['excluded_supports'])
                _add_costs(costs, moments.costs, 'moment_')
                if moments.patient_ids != patients:
                    raise ValueError('Sensitivity deletion changed original B patient denominator')
                solved = _costed_call(solve_joint, costs, 'solve_', moments, patients,
                    config=base.config, deadline=deadline)
                _add_costs(costs, solved.costs, 'solve_')
                if arm_id == 'joint_regression':
                    value = solved.beta.detach().cpu().numpy().copy()
                else:
                    value = base.codes_from_beta(solved.beta.to(base.encoder.compute_device)).detach().cpu().numpy().copy()
                    valid = moments.available.any(dim=0).numpy()[None, :]
                    value = np.where(valid[..., None], value, 0.)
                    availability.append(valid)
                    costs['code_conversions'] += 1; costs['code_cpu_bridge_bytes'] += value.nbytes
                if not np.isfinite(value).all(): raise FloatingPointError('Nonfinite scenario response')
                values.append(value)
                costs[declaration['kind'] + '_deletion_compilations'] += 1
                records.append(dict(scenario_id=scenario_id, declaration=declaration,
                    moments_identity=moments.identity, solve_identity=solved.identity,
                    moments_costs=moments.costs, solve_costs=solved.costs))
        deadline_check(deadline); _unchanged(arm_id, dictionary, versions, bound)
        costs['seconds'] = time.monotonic() - started
        costs['owned_scenario_array_bytes'] = sum(value.nbytes for value in values + availability)
        metadata = dict(schema='virtualst.native_paradigm.scenarios.v001',
            composition_recipe=COMPOSITION_RECIPE, scenario_recipe=SCENARIO_RECIPE,
            dictionary_identity=bound, B_patient_ids=list(patients),
            B_case_ids=[case.case_id for case in cases], scenario_ids=list(ids),
            declarations=list(declarations), declaration_identity=_declaration_identity(ids, declarations),
            block_manifest={case.case_id: list(block_manifest[case.case_id]) for case in cases},
            scenarios=records, costs=costs,
            interpretation='FIXED_THETA_SENSITIVITY_ORIGINAL_B_DENOMINATOR_NOT_OOF')
        model_identity = base.prediction_identity()
        if arm_id == 'joint_regression':
            return ControlScenarioBank(np.stack(values), ids, dictionary.gene_ids,
                model_identity, bound, patients, metadata)
        return JointScenarioBank(np.stack(values), np.stack(availability), ids,
            frozen.operator_ids, frozen.gene_ids, model_identity, bound, patients, metadata)
    except BaseException as error:
        costs['seconds'] = time.monotonic() - started
        error.costs = dict(costs)
        raise


@dataclass(frozen=True)
class CalibrationCheckpoint:
    """Fitting-only resident objects; not portable trainer-resume state."""
    dictionary: object
    stage: str
    basis: object | None = None
    scenario_bank: object | None = None
    coefficient_fit: object | None = None


def calibrate_native_arm(arm_id, dictionary, *, B_cases, C_cases, block_manifest,
                         basis_anchors, solver_config, deadline=math.inf):
    _reference_arm(arm_id)
    if type(basis_anchors) is not int or not 1 <= basis_anchors <= 256:
        raise ValueError('Prospective full-z anchor count in [1,256] required')
    if type(solver_config) is not SolverConfig: raise TypeError('Exact finite SolverConfig required')
    B, C = _cases(B_cases, 'B'), _cases(C_cases, 'C', empty=True)
    checked_ids(tuple(case.case_id for case in B + C), 'disjoint B/C cases')
    Bpatients = tuple(sorted({case.patient_id for case in B}))
    Cpatients = tuple(sorted({case.patient_id for case in C}))
    if len(Bpatients) < 2 or set(Bpatients) & set(Cpatients):
        raise ValueError('Original B>=2 and whole-patient B/C disjointness required')
    started = time.monotonic(); stage = 'entry'
    basis = bank = coefficient_fit = predictor = base = None
    model_before, encoder_before = {}, {}
    report = dict(schema='virtualst.native_paradigm.calibration.v001', arm_id=arm_id,
        status='NO_COMPLETE_PREDICTOR', complete_predictor=False, mode='REFERENCE_ENVELOPE',
        composition_recipe=COMPOSITION_RECIPE, scenario_recipe=SCENARIO_RECIPE,
        B_patient_ids=list(Bpatients), C_patient_ids=list(Cpatients),
        F_patient_ids=sorted(set(Bpatients) | set(Cpatients)),
        B_case_ids=[case.case_id for case in B], C_case_ids=[case.case_id for case in C],
        F_case_ids=[case.case_id for case in sorted(B + C, key=lambda case: (case.patient_id, case.case_id))],
        dictionary_frozen_before_C=False, C_prediction_pass_completed=False,
        phases=[], costs=dict(neural_fit_calls=0, C_case_forwards=0, C_target_alignments=0,
            coefficient_stage_calls=0, strict_rescore_calls=0, final_code_replays=0,
            source_guard_calls=0, source_bytes_hashed=0), C_forward_costs={},
        calibration=dict(status='UNFINISHED', strict=False, complete=False),
        independence='B_THETA_IS_NOT_OOF_C_IS_COEFFICIENT_SUPERVISION',
        work_accounting='OBSERVED_RETURNED_COUNTERS_AND_EXPOSED_ERROR_COSTS; UNEXPOSED_INTERRUPTED_WORK_UNKNOWN',
        scientific_validation=False, optimization_certified=False)
    costs = report['costs']
    def finish(status, complete=False):
        report.update(status=status, complete_predictor=complete, stopped_stage=stage,
            elapsed_seconds=time.monotonic() - started)
        if base is not None:
            report['base_counter_delta'] = {key: value - model_before.get(key, 0)
                for key, value in base.costs.items() if type(value) in (int, float)}
            report['encoder_counter_delta'] = {key: value - encoder_before.get(key, 0)
                for key, value in base.encoder.costs.items() if type(value) in (int, float)}
            report['counter_scope'] = 'THIS_CALIBRATION_CALL_ONLY; DO_NOT_ADD_TO_NESTED_ALIAS_COUNTERS'
        checkpoint = CalibrationCheckpoint(dictionary, stage, basis, bank, coefficient_fit)
        return ArmFitResult(predictor if complete else None, report, checkpoint)
    def read_sources():
        costs['source_guard_calls'] += 1
        pins = source_pins()
        costs['source_bytes_hashed'] += sum(row['bytes'] for row in pins.values())
        return pins
    try:
        deadline_check(deadline)
        sources = read_sources(); report['composition_source_identity'] = identity(sources)
        base, frozen = _dictionary(arm_id, dictionary)
        model_before, encoder_before = dict(base.costs), dict(base.encoder.costs)
        bound, versions = frozen.identity, base._versions()
        if tuple(frozen.training_patient_ids) != Bpatients:
            raise ValueError('Dictionary population differs from declared original B')
        caches = {}
        stage = 'B_prefix_and_ancestry'; report['phases'].append(stage)
        for case in B:
            deadline_check(deadline)
            caches[case.case_id] = _costed_call(base.encoder.prefix_cache, costs, 'B_prefix_', case.image)
        _check_B_cases(base, B, caches)
        report['B_prefix_cache_bytes'] = sum(cache.nbytes for cache in caches.values())
        report['dictionary_identity'] = bound; report['base_preprocessing_identity'] = base.preprocessing.identity
        report['dictionary_frozen_before_C'] = True; report['panel_gene_ids'] = list(base.gene_ids)
        report['B_input_identities'] = base.preprocessing.metadata['training_cases']
        stage = 'B_common_scenarios'; report['phases'].append(stage)
        bank = _costed_call(compile_common_scenarios, costs, 'scenario_', arm_id,
            dictionary, B, block_manifest, caches=caches, deadline=deadline)
        _add_costs(costs, bank.metadata['costs'], 'scenario_')
        ids, declarations = scenario_declarations(B, block_manifest)
        declaration_id = _declaration_identity(ids, declarations)
        if (bank.canonical_identity != bound or bank.scenario_ids != ids
                or bank.metadata.get('declaration_identity') != declaration_id
                or bank.metadata.get('declarations') != list(declarations)):
            raise ValueError('Scenario bank differs from common original-B declaration')
        report.update(scenario_ids=list(ids), declarations=list(declarations),
            declaration_identity=declaration_id, scenario_metadata=bank.metadata)
        stage = 'B_full_z_basis'; report['phases'].append(stage)
        basis = _costed_call(fit_control_basis if arm_id == 'joint_regression' else fit_h_basis,
            costs, 'basis_', dictionary, [case.image for case in B],
            anchors=basis_anchors, caches=caches, deadline=deadline)
        report['basis_identity'] = basis.identity; report['basis_costs'] = basis.metadata['costs']
        _add_costs(costs, basis.metadata['costs'], 'basis_')
        _unchanged(arm_id, dictionary, versions, bound)
        stage = 'C_H_only_predictions'; report['phases'].append(stage); predictions = []
        for case in C:
            deadline_check(deadline)
            if arm_id == 'joint_regression':
                direct, branches, z, work = _costed_call(decompose_control_batch, costs,
                    'C_forward_', dictionary, case.image, bank.payloads, deadline=deadline)
                pi = basis_values(basis, z)
            else:
                direct, branches, pi, work = _costed_call(decompose_joint_batch, costs,
                    'C_forward_', dictionary, case.image, bank, basis, deadline=deadline)
            predictions.append((case, direct, branches, pi))
            costs['C_case_forwards'] += 1; _add_costs(report['C_forward_costs'], work, '')
        report['C_prediction_pass_completed'] = True
        _unchanged(arm_id, dictionary, versions, bound)
        stage = 'C_native_target_alignment'; report['phases'].append(stage)
        calibration, unusable, identities = [], [], []
        patient_n_obs = {patient: 0 for patient in Cpatients}
        case_type = ControlCalibrationCase if arm_id == 'joint_regression' else JointCalibrationCase
        for case, direct, branches, pi in predictions:
            deadline_check(deadline)
            y, observed = _costed_call(align_case, costs, 'C_alignment_', case, base.preprocessing)
            costs['C_target_alignments'] += 1; patient_n_obs[case.patient_id] += int(observed.sum())
            identities.append(dict(case_id=case.case_id, patient_id=case.patient_id,
                support_ids=list(case.image.support_ids), panel_gene_ids=list(base.gene_ids),
                aligned_counts=array_identity(y.numpy()), observed=array_identity(observed.numpy())))
            if not bool(observed.any()): unusable.append(case.case_id); continue
            calibration.append(case_type(case.case_id, case.patient_id, direct, branches, pi,
                y.numpy(), observed.numpy(), bank.scenario_ids, bank.gene_ids, bank.operator_ids,
                metadata=dict(dictionary_identity=bound, declaration_identity=declaration_id)))
        report.update(C_input_identities=identities, C_patient_n_obs=patient_n_obs,
            unusable_C_case_ids=unusable, excluded_empty_C_patient_ids=[p for p, n in patient_n_obs.items() if n == 0],
            calibration_case_identities=[case.identity for case in calibration])
        if calibration:
            numeric = tuple(case.numeric_adapter() for case in calibration)
            stage = 'C_operator_coefficient_fit'; report['phases'].append(stage)
            costs['coefficient_stage_calls'] += 1
            coefficient_fit = _costed_call(fit_coefficients, costs, 'coefficient_', numeric,
                scale_squared=base.global_scale_squared, config=solver_config, deadline=deadline)
            report['coefficient_solver'] = _operator_report(coefficient_fit.report)
            _add_costs(costs, coefficient_fit.report.get('costs', {}), 'coefficient_')
            if coefficient_fit.report.get('finite_search_completed') is not True:
                report['calibration'] = dict(status='INCOMPLETE_COEFFICIENT_SEARCH', strict=False, complete=False)
                return finish('NO_COMPLETE_PREDICTOR')
            stage = 'strict_saved_float_calibration_rescore'; report['phases'].append(stage)
            costs['strict_rescore_calls'] += 1
            certificate = _costed_call(repair_and_certify, costs, 'certificate_', numeric,
                coefficient_fit.coefficients, scale_squared=base.global_scale_squared,
                ridge=solver_config.ridge, max_shrinks=solver_config.certificate_shrinks, deadline=deadline)
            report['calibration'] = _operator_report(certificate.report)
            _add_costs(costs, certificate.report.get('total_rescore_costs', certificate.report.get('costs', {})), 'certificate_')
            if not (certificate.report.get('strict') is True and certificate.report.get('complete') is True):
                return finish('NO_COMPLETE_PREDICTOR')
            coefficients = certificate.coefficients
        else:
            coefficients = np.zeros((basis.K, 1, len(base.gene_ids)), dtype=np.float64)
            report['mode'] = 'DIRECT_NO_CALIBRATION_MODE'
            report['calibration'] = dict(status='STRUCTURAL_ZERO_NO_USABLE_C', strict=True, complete=True,
                certificate='STRUCTURAL_EXACT_DIRECT_ONLY_NO_C_GENERALIZATION_CLAIM')
        stage = 'canonical_dictionary_identity_replay'; report['phases'].append(stage)
        deadline_check(deadline); costs['final_code_replays'] += 1
        _canonical_replay(arm_id, dictionary, B, caches, deadline=deadline, costs=costs, prefix='final_replay_')
        _unchanged(arm_id, dictionary, versions, bound)
        if basis.metadata.get('dictionary_identity') != bound:
            raise ValueError('Final full-z basis differs from frozen dictionary')
        receipt = identity(dict(composition_recipe=COMPOSITION_RECIPE, scenario_recipe=SCENARIO_RECIPE,
            declaration_identity=declaration_id, dictionary_identity=bound, basis_identity=basis.identity,
            coefficients=array_identity(coefficients), mode=report['mode'], calibration=report['calibration']))
        provenance = dict(mode=report['mode'], B_patient_ids=list(Bpatients), C_patient_ids=list(Cpatients),
            B_case_ids=report['B_case_ids'], C_case_ids=report['C_case_ids'], calibration_receipt_id=receipt)
        if arm_id == 'joint_regression':
            provenance.update(F_patient_ids=report['F_patient_ids'], F_case_ids=report['F_case_ids'],
                panel_gene_ids=list(base.gene_ids), panel_B_patient_ids=list(Bpatients))
        predictor = (NativeExplanationPredictor if arm_id == 'joint_regression' else NativeJointOperatorPredictor)(
            dictionary, basis, coefficients, provenance=provenance)
        report.update(prediction_identity=predictor.prediction_identity(), calibration_receipt_id=receipt,
            coefficient_identity=array_identity(coefficients), calibrated_zero=not bool(np.any(coefficients)))
        if read_sources() != sources: raise ValueError('Paradigm composition source changed during calibration')
        _unchanged(arm_id, dictionary, versions, bound)
        if predictor.prediction_identity() != report['prediction_identity']:
            raise ValueError('Completed native predictor changed before return')
        deadline_check(deadline); stage = 'native_arm_calibration_complete'
        return finish('COMPLETE' if report['mode'] == 'REFERENCE_ENVELOPE' else report['mode'], True)
    except (TimeoutError, ValueError, TypeError, FloatingPointError, RuntimeError, OSError) as error:
        report['failure'] = dict(type=type(error).__name__, message=str(error)[:1024],
            costs_exposed=bool(getattr(error, 'costs', None)),
            unexposed_interrupted_work='UNKNOWN')
        return finish('NO_COMPLETE_PREDICTOR')
