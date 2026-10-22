"""Owned A1 native energy replay with actual frozen tensor geometry."""
from pathlib import Path
import time
import torch

from .contracts import EnergyReplayConfig
from .backward import native_backward_replay,preflight_energy_resources,validate_replay_proof
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_tensor_metric_v001.metric import build_tensor_proposal,validate_tensor_proof
from virtualst.native_response_field_v001.contracts import FieldSpec,FieldTrainingConfig
from virtualst.native_response_field_v001.atlas import project_charts
from virtualst.native_response_field_v001.model import FieldResidualPredictor,check_field_contract
from virtualst.native_response_field_v001.teachers import initialize_field
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig,Limits,Ledger,IncompleteFit,canonical,check_deadline,tensor_record)
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H
from virtualst.native_response_optimized_v001.model import DirectPredictor
from virtualst.native_response_optimized_v001.operator import project_frame
from virtualst.native_response_optimized_v001.learning import (
    _optimizer,_warm,_initialize,_transaction,_risk,_calibrate,_write_fit_report)

STAGE='native_energy_replay_joint'


def joint_energy_replay(model,prepared,bank,session,config,limits,ledger,deadline,
        *,tensor_config,energy_config,failure_hook=None,replay_hook=None,
        updates=None,tensor_proofs=None,energy_proofs=None):
    """Complete old-state replay and ALL manifold proposals before Adam."""
    if (type(model) is not FieldResidualPredictor or type(config) is not FitConfig
            or type(limits) is not Limits or type(ledger) is not Ledger
            or type(tensor_config) is not TensorMetricConfig
            or type(energy_config) is not EnergyReplayConfig):
        raise TypeError('Owned complete energy-replay execution contracts required')
    if config.to_dict()!=model.config.to_dict():
        raise ValueError('Original native fit configuration changed')
    updates=[] if updates is None else updates
    tensor_proofs=[] if tensor_proofs is None else tensor_proofs
    energy_proofs=[] if energy_proofs is None else energy_proofs
    if any(type(x) is not list for x in (updates,tensor_proofs,energy_proofs)):
        raise TypeError('Owned committed-work collectors required')
    args=dict(tensor_config=tensor_config,energy_config=energy_config,
        config=config,limits=limits,ledger=ledger,deadline=deadline)
    preflight_energy_resources(model,prepared,**args)
    optimizer=_optimizer(model,config)
    excluded={id(model.W),id(model.S),id(model.U)}
    if any(id(p) in excluded for group in optimizer.param_groups for p in group['params']):
        raise ValueError('Manifold parameters cannot acquire Adam moments')
    cached={}

    def backward():
        cached.clear()
        value,reports,energy_proof=native_backward_replay(
            model,prepared,bank,session,**args,replay_hook=replay_hook)
        validate_replay_proof(energy_proof,tensor_config=tensor_config,
            energy_config=energy_config,config=config,field_spec=model.field_spec,
            ledger=ledger,deadline=deadline)
        for name,p in model.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise FloatingPointError('Nonfinite complete energy-replay gradient '+name)
        with torch.no_grad():
            U,tensor_proof=build_tensor_proposal(model,prepared,
                tensor_config=tensor_config,config=config,limits=limits,ledger=ledger,deadline=deadline)
            validate_tensor_proof(tensor_proof,tensor_config=tensor_config,
                config=config,field_spec=model.field_spec,ledger=ledger,deadline=deadline)
            if energy_proof['gradient_records']['U']!=tensor_proof['old_state']['native_covector']:
                raise ValueError('Energy and tensor complete native covectors differ')
            gw=torch.zeros_like(model.W) if model.W.grad is None else model.W.grad
            gs=torch.zeros_like(model.S) if model.S.grad is None else model.S.grad
            W=project_frame(model.W,gw,config.frame_learning_rate)
            S=project_charts(model.S,gs,model.field_config.atlas_chart_learning_rate,spec=model.field_spec)
            cached.update(W=W.detach().clone(),S=S.detach().clone(),U=U.detach().clone(),
                tensor_proof=tensor_proof,energy_proof=energy_proof)
        check_deadline(deadline)
        return value

    def proposal():
        if set(cached)!={'W','S','U','tensor_proof','energy_proof'}:
            raise RuntimeError('Complete old-state replay proposals required')
        with torch.no_grad():
            for key in ('W','S','U'):
                getattr(model,key).copy_(cached[key])

    def verify():
        model._field_guard()
        return _risk(model,prepared,bank,session,limits,ledger,deadline)[0]

    for index in range(config.joint_steps):
        preflight_energy_resources(model,prepared,**args)
        try:
            row=_transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,
                stage=STAGE,index=index,backward=backward,verify=verify,proposal=proposal,
                failure_hook=failure_hook)
            updates.append(row)
            tensor_proofs.append(dict(stage=STAGE,index=index,proof=cached['tensor_proof']))
            energy_proofs.append(dict(stage=STAGE,index=index,proof=cached['energy_proof']))
        finally:
            cached.clear()
    return updates,tensor_proofs,energy_proofs


def fit_native_energy_replay(session,bank,B_case_ids,C_case_ids,*,engine,config,
        field_spec,field_config,tensor_config,energy_config,limits,ledger,deadline,
        directory,panel_set=None,failure_hook=None,replay_hook=None):
    """Complete finite public fit; own report and mandatory outer provenance."""
    from .persistence import current_source_pins,seal_fit_result
    if (type(config) is not FitConfig or type(field_spec) is not FieldSpec
            or type(field_config) is not FieldTrainingConfig or type(limits) is not Limits
            or type(ledger) is not Ledger or type(tensor_config) is not TensorMetricConfig
            or type(energy_config) is not EnergyReplayConfig):
        raise TypeError('Owned complete public energy-replay fit contracts required')
    if limits.to_dict()!=engine.limits.to_dict():
        raise ValueError('Image and energy execution limits differ')
    if tensor_config.external_reserved_bytes<=0:
        raise ValueError('Positive opaque native/image/allocator reservation required before fitting')
    B,C=tuple(sorted(B_case_ids)),tuple(sorted(C_case_ids))
    session.check_roles(B,C,())
    if len(B)>energy_config.max_cases:
        raise ValueError('B case count exceeds explicit scalar-tape bound before fitting')
    if len({session.case(cid).patient_id for cid in B})<2:
        raise ValueError('At least two conservative B patient groups required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    ledger.add('fit_entries');ledger.add('energy_replay_fit_entries')
    report=dict(schema='virtualst.energy_replay.full_fit.v001',
        mode='native_energy_replay_tensor_field_inverse',complete=False,stages=[],
        started=time.monotonic(),B_case_ids=list(B),C_case_ids=list(C),
        field_spec=field_spec.to_dict(),field_config=field_config.to_dict(),
        tensor_config=tensor_config.to_dict(),energy_config=energy_config.to_dict(),
        tensor_proofs=[],energy_proofs=[],replay_source_pins=[],
        optimizer_meaning='Finite complete-patient schedule, not optimum',
        inverse_unknown_width=field_spec.local_dim,global_dictionary_width=field_spec.global_dim)
    phase='source_admission';baseline=None
    try:
        report['replay_source_pins']=current_source_pins(ledger=ledger,deadline=deadline)
        phase='cold_preparation'
        with bank.lease(B+C),session.lease(B+C,include_assays=True):
            prep=prepare_native(session,bank,B,config=config,limits=limits,
                ledger=ledger,deadline=deadline,panel_set=panel_set)
            check_field_contract(prep,config,field_spec,field_config,limits)
            prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,
                limits=limits,ledger=ledger,deadline=deadline) for cid in B}
            phase='direct_warm'
            baseline=DirectPredictor(prep,config,engine)
            report['stages']+=_warm(baseline,prepared,bank,session,config,limits,
                ledger,deadline,config.warm_steps,failure_hook=failure_hook)
            baseline.freeze();baseline.validate_frozen()
            phase='field_residual_teachers'
            W,S,teachers,s_Z,axis_receipt=initialize_field(session,B,prepared,bank,
                baseline,config=config,field_spec=field_spec,field_config=field_config,
                limits=limits,ledger=ledger,deadline=deadline)
            report['field_coordinates']=axis_receipt
            model=FieldResidualPredictor(prep,config,engine,baseline,W,S,s_Z,
                field_spec=field_spec,field_config=field_config)
            phase='U_only_initializer'
            report['stages']+=_initialize(model,teachers,prepared,bank,session,config,
                limits,ledger,deadline,failure_hook=failure_hook)
            del teachers
            phase=STAGE
            joint_energy_replay(model,prepared,bank,session,config,limits,ledger,deadline,
                tensor_config=tensor_config,energy_config=energy_config,
                failure_hook=failure_hook,replay_hook=replay_hook,updates=report['stages'],
                tensor_proofs=report['tensor_proofs'],energy_proofs=report['energy_proofs'])
            phase='B_finalize';model._field_guard()
            finalrisk,_=_risk(model,prepared,bank,session,limits,ledger,deadline)
            with torch.no_grad():
                nu=float(model.scale(prepared))
            report['energy']=dict(complete=True,B_case_ids=list(B),value=nu,
                preparation_identity=prep.identity,field_spec=field_spec.to_dict(),
                S=tensor_record(model.S),U=tensor_record(model.U),
                context_weight=tensor_record(model.context_weight),context_bias=tensor_record(model.context_bias))
            prepared_C={cid:prepare_H(session.case(cid),bank,prep,config=config,
                limits=limits,ledger=ledger,deadline=deadline) for cid in C}
            phase='C_scalar_mixing'
            alpha,calibration=_calibrate(model,prepared_C,bank,session,config,limits,
                ledger,deadline,directory/'C_seals',nu)
            report.update(complete=True,final_scaled_risk=finalrisk,calibration=calibration,
                s_Z=float(s_Z),c_R=float(prep.c_B)*float(s_Z),no_final_F_refit=True,
                teachers_in_deployment=False,preparation_identity=prep.identity,final_B_verified=True)
            bank.validate();check_deadline(deadline)
        report['elapsed_seconds']=time.monotonic()-report['started']
        report['elapsed_scope']='Before final report persistence; ENERGY_REPLAY_FIT_RETURN includes sealing and persistence'
        phase='completion_admission'
        result=seal_fit_result(model,prep,alpha,nu,report,tensor_config=tensor_config,
            energy_config=energy_config,ledger=ledger,deadline=deadline)
        phase='fit_report';_write_fit_report(directory,report);check_deadline(deadline)
        ledger.add('fit_predictors_returned');ledger.add('energy_replay_fit_predictors_returned')
        ledger.event('ENERGY_REPLAY_FIT_RETURN',
            full_elapsed_seconds=time.monotonic()-report['started'])
        return result
    except BaseException as error:
        report.update(complete=False,failure_phase=phase,
            failure=dict(type=type(error).__name__,message=str(error)[:1000]),
            elapsed_seconds=time.monotonic()-report['started'],work_at_failure=ledger.snapshot())
        if isinstance(error,IncompleteFit):
            report['nested_failure']=error.receipt
        success=directory/'fit_report.json'
        if success.exists():
            try:
                success.rename(directory/'fit_report.uncommitted.json')
            except BaseException as rename_error:
                error.add_note('Uncommitted replay report rename error: '+repr(rename_error))
        try:
            with (directory/'FAILED.json').open('xb') as stream:
                stream.write(canonical(report)+b'\n')
        except BaseException as record_error:
            error.add_note('Energy replay failure record error: '+repr(record_error))
        if isinstance(error,(KeyboardInterrupt,SystemExit)):
            raise
        failure=IncompleteFit('Native energy replay fit incomplete at '+phase,report)
        if baseline is not None:
            failure.baseline_predictor=baseline
        raise failure from error
