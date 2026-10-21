"""Unexecuted complete B learning and C scalar fitting of the local-field model.

Reuses immutable full-case image replay, source leases, finite solver adjoints
and parameter/optimizer/flag/RNG rollback. The changed joint proposal and both
S paths belong to this NEW source. No actual-study runner is released here.
"""
from pathlib import Path
import time
import torch

from .contracts import FieldSpec,FieldTrainingConfig
from .atlas import project_charts
from .model import FieldResidualPredictor,FieldPredictor,check_field_contract
from .teachers import initialize_field
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig,Limits,Ledger,IncompleteFit,canonical,check_deadline,tensor_record)
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H
from virtualst.native_response_optimized_v001.model import DirectPredictor
from virtualst.native_response_optimized_v001.operator import project_frame,project_sphere
from virtualst.native_response_optimized_v001.learning import (
    _optimizer,_warm,_initialize,_transaction,_risk,native_backward,_calibrate,_write_fit_report)


def joint_field(model,prepared,bank,session,config,limits,ledger,deadline,*,failure_hook=None):
    if type(model) is not FieldResidualPredictor:raise TypeError('Owned local-field model required')
    optimizer=_optimizer(model,config)
    # Ordinary Adam is restricted to Euclidean response/image/precision state.
    excluded={id(model.W),id(model.S),id(model.U)}
    if any(id(p) in excluded for group in optimizer.param_groups for p in group['params']):
        raise ValueError('Field manifold parameters cannot acquire Adam moments')
    updates=[]
    def proposal():
        gw=torch.zeros_like(model.W) if model.W.grad is None else model.W.grad
        gs=torch.zeros_like(model.S) if model.S.grad is None else model.S.grad
        gu=torch.zeros_like(model.U) if model.U.grad is None else model.U.grad
        # All three proposals are computed at one immutable old state before
        # copying any parameter. Complete B reversal already included scale S.
        with torch.no_grad():
            W=project_frame(model.W,gw,config.frame_learning_rate)
            S=project_charts(model.S,gs,model.field_config.atlas_chart_learning_rate,spec=model.field_spec)
            U=project_sphere(model.U,gu,config.operator_learning_rate)
            model.W.copy_(W);model.S.copy_(S);model.U.copy_(U)
    def verify():
        model._field_guard()
        return _risk(model,prepared,bank,session,limits,ledger,deadline)[0]
    for index in range(config.joint_steps):
        updates.append(_transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,
            stage='field_native_joint',index=index,
            backward=lambda:native_backward(model,prepared,bank,session,limits=limits,ledger=ledger,deadline=deadline)[0],
            verify=verify,proposal=proposal,failure_hook=failure_hook))
    return updates


def fit_native_field(session,bank,B_case_ids,C_case_ids,*,engine,config,field_spec,
                     field_config,limits,ledger,deadline,directory,panel_set=None,failure_hook=None):
    """One finite independently owned field fit. Teachers never reach inference.

    This callable is source-only until ROOT admission after the other actual
    job is terminal. A new source revision alone never authorizes real fitting.
    """
    if (type(config) is not FitConfig or type(limits) is not Limits or type(ledger) is not Ledger
            or type(field_spec) is not FieldSpec or type(field_config) is not FieldTrainingConfig):
        raise TypeError('Owned complete field fit configuration required')
    if limits.to_dict()!=engine.limits.to_dict():raise ValueError('Field/image execution limits differ')
    B=tuple(sorted(B_case_ids));C=tuple(sorted(C_case_ids));session.check_roles(B,C,())
    if len({session.case(cid).patient_id for cid in B})<2:raise ValueError('At least two conservative B patient groups required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    ledger.add('fit_entries');ledger.add('field_fit_entries')
    receipt=dict(schema='virtualst.local_field.fit.v001',mode='local_field_inverse',complete=False,
        stages=[],started=time.monotonic(),B_case_ids=list(B),C_case_ids=list(C),
        field_spec=field_spec.to_dict(),field_config=field_config.to_dict(),
        optimizer_meaning='Finite complete-patient schedule, not optimum',
        inverse_unknown_width=field_spec.local_dim,global_dictionary_width=field_spec.global_dim)
    phase='cold_preparation';baseline=None
    try:
        with bank.lease(B+C),session.lease(B+C,include_assays=True):
            prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=deadline,panel_set=panel_set)
            check_field_contract(prep,config,field_spec,field_config,limits)
            prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in B}
            phase='direct_warm';baseline=DirectPredictor(prep,config,engine)
            receipt['stages']+=_warm(baseline,prepared,bank,session,config,limits,ledger,deadline,config.warm_steps,failure_hook=failure_hook)
            baseline.freeze();baseline.validate_frozen()
            phase='field_residual_teachers'
            W,S,teachers,s_Z,axis_receipt=initialize_field(session,B,prepared,bank,baseline,
                config=config,field_spec=field_spec,field_config=field_config,limits=limits,ledger=ledger,deadline=deadline)
            receipt['field_coordinates']=axis_receipt
            model=FieldResidualPredictor(prep,config,engine,baseline,W,S,s_Z,field_spec=field_spec,field_config=field_config)
            phase='U_only_initializer'
            receipt['stages']+=_initialize(model,teachers,prepared,bank,session,config,limits,ledger,deadline,failure_hook=failure_hook)
            del teachers
            phase='field_native_joint'
            receipt['stages']+=joint_field(model,prepared,bank,session,config,limits,ledger,deadline,failure_hook=failure_hook)
            phase='B_finalize';model._field_guard()
            finalrisk,_=_risk(model,prepared,bank,session,limits,ledger,deadline)
            with torch.no_grad():nu=float(model.scale(prepared))
            receipt['energy']=dict(complete=True,B_case_ids=list(B),value=nu,preparation_identity=prep.identity,
                field_spec=field_spec.to_dict(),S=tensor_record(model.S),U=tensor_record(model.U),
                context_weight=tensor_record(model.context_weight),context_bias=tensor_record(model.context_bias))
            prepared_C={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in C}
            phase='C_scalar_mixing'
            alpha,calibration=_calibrate(model,prepared_C,bank,session,config,limits,ledger,deadline,directory/'C_seals',nu)
            receipt.update(complete=True,final_scaled_risk=finalrisk,calibration=calibration,
                s_Z=float(s_Z),c_R=float(prep.c_B)*float(s_Z),no_final_F_refit=True,
                teachers_in_deployment=False,preparation_identity=prep.identity,final_B_verified=True)
            bank.validate();check_deadline(deadline)
        receipt['elapsed_seconds']=time.monotonic()-receipt['started']
        receipt['elapsed_scope']='Before final report persistence; FIELD_FIT_RETURN event includes persistence'
        phase='fit_report';_write_fit_report(directory,receipt);check_deadline(deadline)
        predictor=FieldPredictor(model,prep,alpha,nu,receipt)
        ledger.add('fit_predictors_returned');ledger.add('field_fit_predictors_returned')
        ledger.event('FIELD_FIT_RETURN',full_elapsed_seconds=time.monotonic()-receipt['started'])
        return predictor,receipt
    except BaseException as error:
        receipt.update(complete=False,failure_phase=phase,
            failure=dict(type=type(error).__name__,message=str(error)[:1000]),elapsed_seconds=time.monotonic()-receipt['started'])
        if isinstance(error,IncompleteFit):receipt['nested_failure']=error.receipt
        success=directory/'fit_report.json'
        if success.exists():
            try:success.rename(directory/'fit_report.uncommitted.json')
            except BaseException as rename_error:error.add_note('Field uncommitted report rename error: '+repr(rename_error))
        try:(directory/'FAILED.json').write_bytes(canonical(receipt)+b'\n')
        except BaseException as record_error:error.add_note('Field fit failure recording error: '+repr(record_error))
        if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
        failure=IncompleteFit('Local field fit incomplete at '+phase,receipt)
        if baseline is not None:failure.baseline_predictor=baseline
        raise failure from error
