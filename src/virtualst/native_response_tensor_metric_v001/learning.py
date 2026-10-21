"""Complete tensor-native learning, composing the frozen local-field estimator.

The finite orchestration reuses the inspected v001 workflow; the new tensor
builder, proof, stage and provenance are called explicitly. No old trainer
execution is relabeled. All underlying accepted modules remain unchanged."""
from pathlib import Path
import time
import torch

from .contracts import TensorMetricConfig
from .metric import build_tensor_proposal, validate_tensor_proof, preflight_tensor_resources
from virtualst.native_response_field_v001.contracts import FieldSpec, FieldTrainingConfig
from virtualst.native_response_field_v001.atlas import project_charts
from virtualst.native_response_field_v001.model import FieldResidualPredictor, check_field_contract
from virtualst.native_response_field_v001.teachers import initialize_field
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, IncompleteFit, canonical, check_deadline, tensor_record)
from virtualst.native_response_optimized_v001.preparation import prepare_native, prepare_H
from virtualst.native_response_optimized_v001.model import DirectPredictor
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.learning import (
    _optimizer, _warm, _initialize, _transaction, _risk, native_backward,
    _calibrate, _write_fit_report)


def joint_tensor_metric(model, prepared, bank, session, config, limits, ledger, deadline,
                 *, tensor_config, failure_hook=None, updates=None, proofs=None):
    """Old-state geometry/manifold proposals precede inherited AdamW.step.

    Optional collectors retain already committed work when a later step fails.
    A proof is published only after the entire inherited transaction commits.
    """
    if type(model) is not FieldResidualPredictor or type(tensor_config) is not TensorMetricConfig:
        raise TypeError('Owned field model and metric configuration required')
    if (type(config) is not FitConfig or type(limits) is not Limits
            or type(ledger) is not Ledger):
        raise TypeError('Owned original native execution contracts required')
    if config.to_dict() != model.config.to_dict():
        raise ValueError('Original native fit configuration changed')
    updates = [] if updates is None else updates
    proofs = [] if proofs is None else proofs
    if type(updates) is not list or type(proofs) is not list:
        raise TypeError('Owned explicit committed-work collectors required')
    # _transaction snapshots before entering its try block. Admission therefore
    # must precede that call and even the ordinary optimizer construction.
    preflight_tensor_resources(model, prepared, tensor_config=tensor_config,
        config=config, limits=limits, ledger=ledger, deadline=deadline)
    optimizer = _optimizer(model, config)
    excluded = {id(model.W), id(model.S), id(model.U)}
    if any(id(p) in excluded for group in optimizer.param_groups for p in group['params']):
        raise ValueError('Metric manifold parameters cannot acquire Adam moments')
    cached = {}

    def backward():
        cached.clear()
        value, reports = native_backward(model, prepared, bank, session,
            limits=limits, ledger=ledger, deadline=deadline)
        # The original transaction also checks gradients. Do so before proposal
        # arithmetic, while every state value still belongs to that backward.
        for name, p in model.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise FloatingPointError('Nonfinite native metric gradient '+name)
        with torch.no_grad():
            U, proof = build_tensor_proposal(model, prepared,
                tensor_config=tensor_config, config=config, limits=limits,
                ledger=ledger, deadline=deadline)
            validate_tensor_proof(proof, tensor_config=tensor_config,
                config=config, field_spec=model.field_spec,
                ledger=ledger, deadline=deadline)
            gw = torch.zeros_like(model.W) if model.W.grad is None else model.W.grad
            gs = torch.zeros_like(model.S) if model.S.grad is None else model.S.grad
            W = project_frame(model.W, gw, config.frame_learning_rate)
            S = project_charts(model.S, gs,
                model.field_config.atlas_chart_learning_rate, spec=model.field_spec)
            # Detached, independently owned cached tensors; proposal() never
            # evaluates the metric using Adam-updated context/image parameters.
            cached.update(W=W.detach().clone(), S=S.detach().clone(),
                U=U.detach().clone(), proof=proof)
        check_deadline(deadline)
        return value

    def proposal():
        if set(cached) != {'W', 'S', 'U', 'proof'}:
            raise RuntimeError('Missing immutable old-state metric proposal')
        with torch.no_grad():
            model.W.copy_(cached['W'])
            model.S.copy_(cached['S'])
            model.U.copy_(cached['U'])

    def verify():
        model._field_guard()
        return _risk(model, prepared, bank, session, limits, ledger, deadline)[0]

    for index in range(config.joint_steps):
        preflight_tensor_resources(model, prepared, tensor_config=tensor_config,
            config=config, limits=limits, ledger=ledger, deadline=deadline)
        try:
            row = _transaction(model, optimizer, prepared, bank, session,
                config, limits, ledger, deadline, stage='native_tensor_metric_joint',
                index=index, backward=backward, verify=verify,
                proposal=proposal, failure_hook=failure_hook)
            updates.append(row)
            proofs.append(dict(stage='native_tensor_metric_joint', index=index,
                proof=cached['proof']))
        finally:
            cached.clear()
    return updates, proofs


def fit_native_tensor_metric(session, bank, B_case_ids, C_case_ids, *, engine, config,
                      field_spec, field_config, tensor_config, limits, ledger,
                      deadline, directory, panel_set=None, failure_hook=None):
    """One finite independent fit; no teacher/metric is needed for new-H use."""
    from .persistence import current_source_pins, seal_fit_result
    if (type(config) is not FitConfig or type(limits) is not Limits
            or type(ledger) is not Ledger or type(field_spec) is not FieldSpec
            or type(field_config) is not FieldTrainingConfig
            or type(tensor_config) is not TensorMetricConfig):
        raise TypeError('Owned complete metric fit configuration required')
    if limits.to_dict() != engine.limits.to_dict():
        raise ValueError('Metric and image execution limits differ')
    if tensor_config.external_reserved_bytes <= 0:
        raise ValueError('Positive opaque native/image/allocator reservation required before fitting')
    B, C = tuple(sorted(B_case_ids)), tuple(sorted(C_case_ids))
    session.check_roles(B, C, ())
    if len({session.case(cid).patient_id for cid in B}) < 2:
        raise ValueError('At least two conservative B patient groups required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    ledger.add('fit_entries'); ledger.add('tensor_fit_entries')
    receipt = dict(schema='virtualst.tensor_metric.full_fit.v001',
        mode='native_tensor_metric_field_inverse', complete=False, stages=[],
        started=time.monotonic(), B_case_ids=list(B), C_case_ids=list(C),
        field_spec=field_spec.to_dict(), field_config=field_config.to_dict(),
        tensor_config=tensor_config.to_dict(), tensor_proofs=[],
        tensor_source_pins=[],
        optimizer_meaning='Finite complete-patient schedule, not optimum',
        inverse_unknown_width=field_spec.local_dim,
        global_dictionary_width=field_spec.global_dim)
    phase = 'cold_preparation'; baseline = None
    try:
        phase = 'source_admission'
        receipt['tensor_source_pins'] = current_source_pins(ledger=ledger, deadline=deadline)
        phase = 'cold_preparation'
        with bank.lease(B+C), session.lease(B+C, include_assays=True):
            prep = prepare_native(session, bank, B, config=config, limits=limits,
                ledger=ledger, deadline=deadline, panel_set=panel_set)
            check_field_contract(prep, config, field_spec, field_config, limits)
            prepared = {cid: prepare_H(session.case(cid), bank, prep,
                config=config, limits=limits, ledger=ledger, deadline=deadline) for cid in B}
            phase = 'direct_warm'; baseline = DirectPredictor(prep, config, engine)
            receipt['stages'] += _warm(baseline, prepared, bank, session, config,
                limits, ledger, deadline, config.warm_steps, failure_hook=failure_hook)
            baseline.freeze(); baseline.validate_frozen()
            phase = 'field_residual_teachers'
            W, S, teachers, s_Z, axis_receipt = initialize_field(session, B,
                prepared, bank, baseline, config=config, field_spec=field_spec,
                field_config=field_config, limits=limits, ledger=ledger, deadline=deadline)
            receipt['field_coordinates'] = axis_receipt
            model = FieldResidualPredictor(prep, config, engine, baseline, W, S,
                s_Z, field_spec=field_spec, field_config=field_config)
            phase = 'U_only_initializer'
            receipt['stages'] += _initialize(model, teachers, prepared, bank,
                session, config, limits, ledger, deadline, failure_hook=failure_hook)
            del teachers
            phase = 'native_tensor_metric_joint'
            joint_tensor_metric(model, prepared, bank, session, config, limits, ledger,
                deadline, tensor_config=tensor_config, failure_hook=failure_hook,
                updates=receipt['stages'], proofs=receipt['tensor_proofs'])
            phase = 'B_finalize'; model._field_guard()
            finalrisk, _ = _risk(model, prepared, bank, session, limits, ledger, deadline)
            with torch.no_grad():
                nu = float(model.scale(prepared))
            receipt['energy'] = dict(complete=True, B_case_ids=list(B), value=nu,
                preparation_identity=prep.identity, field_spec=field_spec.to_dict(),
                S=tensor_record(model.S), U=tensor_record(model.U),
                context_weight=tensor_record(model.context_weight),
                context_bias=tensor_record(model.context_bias))
            prepared_C = {cid: prepare_H(session.case(cid), bank, prep,
                config=config, limits=limits, ledger=ledger, deadline=deadline) for cid in C}
            phase = 'C_scalar_mixing'
            alpha, calibration = _calibrate(model, prepared_C, bank, session,
                config, limits, ledger, deadline, directory/'C_seals', nu)
            receipt.update(complete=True, final_scaled_risk=finalrisk,
                calibration=calibration, s_Z=float(s_Z), c_R=float(prep.c_B)*float(s_Z),
                no_final_F_refit=True, teachers_in_deployment=False,
                preparation_identity=prep.identity, final_B_verified=True)
            bank.validate(); check_deadline(deadline)
        receipt['elapsed_seconds'] = time.monotonic()-receipt['started']
        receipt['elapsed_scope'] = 'Before final report persistence; TENSOR_METRIC_FIT_RETURN includes sealing and persistence'
        phase = 'completion_admission'
        result = seal_fit_result(model, prep, alpha, nu, receipt,
            tensor_config=tensor_config, ledger=ledger, deadline=deadline)
        phase = 'fit_report'; _write_fit_report(directory, receipt); check_deadline(deadline)
        ledger.add('fit_predictors_returned'); ledger.add('tensor_fit_predictors_returned')
        ledger.event('TENSOR_METRIC_FIT_RETURN', full_elapsed_seconds=time.monotonic()-receipt['started'])
        return result
    except BaseException as error:
        receipt.update(complete=False, failure_phase=phase,
            failure=dict(type=type(error).__name__, message=str(error)[:1000]),
            elapsed_seconds=time.monotonic()-receipt['started'],
            work_at_failure=ledger.snapshot())
        if isinstance(error, IncompleteFit):
            receipt['nested_failure'] = error.receipt
        success = directory/'fit_report.json'
        if success.exists():
            try:
                success.rename(directory/'fit_report.uncommitted.json')
            except BaseException as rename_error:
                error.add_note('Metric uncommitted report rename error: '+repr(rename_error))
        try:
            with (directory/'FAILED.json').open('xb') as stream:
                stream.write(canonical(receipt)+b'\n')
        except BaseException as record_error:
            error.add_note('Metric fit failure recording error: '+repr(record_error))
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        failure = IncompleteFit('Native tensor metric fit incomplete at '+phase, receipt)
        if baseline is not None:
            failure.baseline_predictor = baseline
        raise failure from error
