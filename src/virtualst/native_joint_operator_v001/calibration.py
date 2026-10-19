"""Complete fixed-B dictionary -> C coefficient -> bound H-only predictor fit."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import math
import time

import numpy as np

from .contracts import JointOperatorConfig
from virtualst.native_relation_v002.training import FitConfig as BaseFitConfig
from .training import fit_joint_dictionary, compile_joint_codes, FitResult as BaseFitResult
from virtualst.native_relation_v002.preprocessing import align_case

from .contracts import (
    NativeTrainingCase, SolverConfig, checked_ids, identity, OPERATOR_ID,
    array_identity, deadline_check,
)
from virtualst.native_envelope_v001.contracts import CalibrationCase as _NumericCase
from .basis import fit_h_basis
from .dictionary import compile_joint_scenarios
from .model import NativeJointOperatorPredictor, decompose_joint_batch
from virtualst.native_envelope_v001.risk import fit_coefficients
from virtualst.native_envelope_v001.certificate import repair_and_certify


class JointCalibrationCase:
    """One-operator calibration type, independent of B-patient ancestry.

    The old exact solver accepts only its own numeric case. Its reference_ids
    field is used solely as a numerical axis inside numeric_adapter(); it is
    never a public patient-reference field of the new method.
    """
    def __init__(self,case_id,patient_id,direct,branches,basis,counts,observed,
                 scenario_ids,gene_ids,operator_ids,metadata=None):
        self.operator_ids=checked_ids(operator_ids,'calibration operator axis')
        if self.operator_ids!=(OPERATOR_ID,):
            raise ValueError('Calibration requires exactly the shared joint operator')
        self._numeric=_NumericCase(case_id,patient_id,direct,branches,basis,counts,observed,
            scenario_ids,gene_ids,self.operator_ids,metadata=metadata)
        self.case_id=self._numeric.case_id;self.patient_id=self._numeric.patient_id
        self.scenario_ids=self._numeric.scenario_ids;self.gene_ids=self._numeric.gene_ids

    @property
    def identity(self):
        return identity(dict(schema='virtualst.native_joint_operator.calibration_case.v001',
            operator_ids=self.operator_ids,numeric_identity=self._numeric.identity))

    def numeric_adapter(self):
        arrays=self._numeric.snapshot()
        return _NumericCase(self.case_id,self.patient_id,arrays['direct'],arrays['branches'],
            arrays['basis'],arrays['counts'],arrays['observed'],self.scenario_ids,
            self.gene_ids,self.operator_ids,metadata=dict(self._numeric.metadata,
                numerical_axis_kind='JOINT_OPERATOR_NOT_REFERENCE_PATIENT'))


def _operator_report(value):
    """Relabel the generic numerical solver axis in all public fit receipts."""
    if isinstance(value,dict):
        return {('operator_ids' if key=='reference_ids' else key):_operator_report(child)
                for key,child in value.items()}
    if isinstance(value,(list,tuple)):return [_operator_report(child) for child in value]
    return value


@dataclass(frozen=True)
class JointEnvelopeFitConfig:
    seconds: float
    base_config: BaseFitConfig
    solver_config: SolverConfig = field(default_factory=SolverConfig)
    basis_anchors: int = 1
    finalization_fraction: float = .2
    base_fraction: float = .6

    def __post_init__(self):
        if (type(self.seconds) not in (int,float) or not math.isfinite(self.seconds)
                or self.seconds<=0 or not isinstance(self.base_config,BaseFitConfig)
                or not isinstance(self.solver_config,SolverConfig)):
            raise ValueError("Explicit finite envelope/base/solver budgets required")
        if type(self.basis_anchors) is not int or not 1<=self.basis_anchors<=256:
            raise ValueError("Prospective bounded positive H-basis size required")
        for name in ("finalization_fraction","base_fraction"):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<1:
                raise ValueError("Prospective fraction in(0,1) required")


@dataclass(frozen=True)
class JointEnvelopeTrainingCheckpoint:
    """Fitting-only objects; no persistent trainer-resume claim."""
    base_result: object
    stage: str
    coefficient_fit: object | None = None


@dataclass(frozen=True)
class JointEnvelopeFitResult:
    model: NativeJointOperatorPredictor | None
    report: dict
    checkpoint: JointEnvelopeTrainingCheckpoint | None = None


def _add_costs(target,increment):
    for key,value in increment.items():
        if type(value) in (int,float) and math.isfinite(value):
            target[key]=target.get(key,0)+value


def fit_joint_direct_control(cases, *, panel_gene_ids, backbone_factory,base_reference,
                       joint_config,config,device="cpu"):
    """Independent full-F probe-matched direct control on the common B panel.

    The panel is supplied from the candidate's B-only rule. The direct learner
    fits its own weights/scales on all usable F labels. Existing strict frozen
    preprocessing requires each requested gene in every fitting patient; if the
    declared assay cannot supply this, report an unsupported comparison instead
    of silently changing the endpoint/panel or weakening the control.
    """
    if not isinstance(config,BaseFitConfig) or not isinstance(joint_config,JointOperatorConfig):
        raise TypeError("Explicit independent direct fitting recipe required")
    cases=tuple(cases);genes=checked_ids(panel_gene_ids,"common evaluation panel")
    if not cases or any(not isinstance(case,NativeTrainingCase) for case in cases):
        raise TypeError("Independent full-F fitting cases required")
    checked_ids(tuple(case.case_id for case in cases),"unique full-F cases")
    import torch
    restricted=[];originals=[];patient_seen={}
    for case in cases:
        case.validate()
        lookup={gene:index for index,gene in enumerate(case.gene_ids)}
        y=torch.full((case.image.n_supports,len(genes)),float("nan"),dtype=torch.float64)
        observed=torch.zeros_like(y,dtype=torch.bool)
        for column,gene in enumerate(genes):
            if gene in lookup:
                index=lookup[gene];y[:,column]=case.counts[:,index]
                observed[:,column]=case.observed[:,index]
        if bool((y[observed]!=y[observed].floor()).any()):
            raise ValueError("Direct native supervision must be integer-valued")
        patient_seen.setdefault(case.patient_id,torch.zeros(len(genes),dtype=torch.int64))
        patient_seen[case.patient_id]+=observed.sum(0)
        restricted.append(NativeTrainingCase(case.image,genes,y,observed))
        originals.append(dict(case_id=case.case_id,patient_id=case.patient_id,
            gene_ids=list(case.gene_ids),counts=array_identity(case.counts.numpy()),
            observed=array_identity(case.observed.numpy())))
    control=dict(schema="virtualst.native_joint_operator.full_F_direct_control.v001",
        independent=True,fitting_patient_ids=sorted(patient_seen),common_panel=list(genes),
        original_fitting_inputs=originals,information="ALL_F_NATIVE_LABELS_FOR_OWN_WEIGHTS_AND_SCALES",
        panel_ancestry="CALLER_SUPPLIED_CANDIDATE_B_ONLY_PANEL",scientific_validation=False)
    if any(bool((seen==0).any()) for seen in patient_seen.values()):
        return BaseFitResult(None,dict(status="UNSUPPORTED_COMMON_PANEL",complete_predictor=False,
            control=control,reason="Frozen direct preprocessor cannot retain every declared panel gene across F patients"))
    result=fit_joint_dictionary(restricted,backbone_factory=backbone_factory,base_reference=base_reference,
        joint_config=replace(joint_config,mode="direct"),panel_size=len(genes),
        config=config,device=device)
    report=dict(result.report,control=control)
    if result.model is not None and set(result.model.gene_ids)!=set(genes):
        raise ValueError("Direct control changed the prospective common panel")
    return BaseFitResult(result.model,report,result.checkpoint)


def fit_joint_envelope(cases, *, B_patient_ids, block_manifest, backbone_factory,
                 base_reference, joint_config, panel_size, config,
                 device="cpu", export_directory=None):
    """Fit on declared F only; C never changes the frozen B dictionary or basis.

    The optional exclusive export is included in the total deadline. Without a
    directory, completion means an in-memory H-only predictor and export is
    reported NOT_REQUESTED. A failed/expired export is kept inspectable.
    """
    if not isinstance(config,JointEnvelopeFitConfig) or not isinstance(joint_config,JointOperatorConfig):
        raise TypeError("Explicit finite envelope/joint-operator configs required")
    cases=tuple(cases)
    if not cases or any(not isinstance(case,NativeTrainingCase) for case in cases):
        raise TypeError("Nonempty fitting NativeTrainingCase objects required")
    checked_ids(tuple(case.case_id for case in cases),"unique fitting cases")
    declared=checked_ids(B_patient_ids,"declared B patients")
    patients={case.patient_id for case in cases}
    if not set(declared)<=patients:
        raise ValueError("Declared B patient missing from fitting pool")
    cases=tuple(sorted(cases,key=lambda c:(c.patient_id,c.case_id)))
    if not callable(backbone_factory):
        raise TypeError("Explicit caller-supplied backbone required")
    if export_directory is not None and Path(export_directory).exists():
        raise FileExistsError("Envelope export must use an exclusive NEW directory")
    started=time.monotonic();deadline=started+config.seconds
    main_deadline=started+config.seconds*(1-config.finalization_fraction)
    base_seconds=min(config.base_config.seconds,
                     config.seconds*(1-config.finalization_fraction)*config.base_fraction)
    effective_base=replace(config.base_config,seconds=base_seconds)
    low_patient=len(patients)<3
    if not low_patient and len(declared)<2:
        raise ValueError("Reference envelope requires at least two B patients")
    B=cases if low_patient else tuple(c for c in cases if c.patient_id in set(declared))
    C=() if low_patient else tuple(c for c in cases if c.patient_id not in set(declared))
    mode="DIRECT_LOW_PATIENT_MODE" if low_patient else "REFERENCE_ENVELOPE"
    actual_joint=replace(joint_config,mode="direct") if low_patient else joint_config
    if not low_patient and actual_joint.mode not in ("query","readout"):
        raise ValueError("Envelope needs explicit query/readout induction; low-patient direct is separate")
    report=dict(schema="virtualst.native_joint_operator.fit.v001",status="NO_COMPLETE_PREDICTOR",
        complete_predictor=False,config=asdict(config),joint_config=asdict(actual_joint),
        requested_B_patient_ids=list(declared),B_patient_ids=sorted({c.patient_id for c in B}),
        C_patient_ids=sorted({c.patient_id for c in C}),B_case_ids=[c.case_id for c in B],
        C_case_ids=[c.case_id for c in C],mode=mode,effective_base_seconds=base_seconds,
        dictionary_frozen_before_C=False,C_prediction_pass_completed=False,
        costs=dict(C_case_forwards=0,C_target_alignments=0,final_code_replays=0,export_calls=0),
        C_forward_costs={},phases=[],scientific_fits=0,export="NOT_REQUESTED",
        scope="Internal complete-method construction; no study release or efficacy",
        precision="Frozen image32/head64; native mixture/risk CPU64; exact stored-float calibration rescore",
        capacity="Independent full-F probe-matched direct/output-only controls and total-work comparisons required",
        independence="B episodes are not OOF; C is coefficient supervision, not completed-algorithm evaluation")
    base_result=coefficient_fit=None;base_model=bank=basis=predictor=None
    stage="entry"

    def finish(status,complete=False):
        report.update(status=status,complete_predictor=complete,
            stopped_stage=stage,elapsed_seconds=time.monotonic()-started)
        if base_model is not None:
            report["base_model_costs"]=dict(base_model.costs)
            report["base_encoder_costs"]=dict(base_model.encoder.costs)
        checkpoint=None if base_result is None else JointEnvelopeTrainingCheckpoint(base_result,stage,coefficient_fit)
        return JointEnvelopeFitResult(predictor if complete else None,report,checkpoint)

    try:
        stage="B_dictionary_fit";report["phases"].append(stage)
        deadline_check(main_deadline)
        for case in B:
            case.validate()
            observed_counts=case.counts[case.observed]
            if bool((observed_counts!=observed_counts.floor()).any()):
                raise ValueError("Native captured-count dictionary supervision must be integer-valued")
        base_result=fit_joint_dictionary(B,backbone_factory=backbone_factory,base_reference=base_reference,
            joint_config=actual_joint,panel_size=panel_size,config=effective_base,device=device)
        report["base_fit"]=base_result.report
        if base_result.model is None or not base_result.report["complete_predictor"]:
            return finish("NO_COMPLETE_PREDICTOR")
        base_model=base_result.model;base_model.eval()
        # Freeze the fitted dictionary through no optimizer/no-grad forwards and
        # state checks. Changing requires_grad here can change floating kernels
        # after code compilation, and the frozen loader reconstructs the original
        # flags. Preserve that exact training/deployment execution recipe.
        bound=base_model.compiled_state.identity
        report['operator_ids']=list(base_model.compiled_state.operator_ids)
        report["calibrated_dictionary_identity"]=bound
        report["base_preprocessing_identity"]=base_model.preprocessing.identity
        report["dictionary_frozen_before_C"]=True
        deadline_check(main_deadline)
        caches={case.case_id:base_model.encoder.prefix_cache(case.image) for case in B}
        report["B_frozen_prefix_cache_bytes"]=sum(cache.nbytes for cache in caches.values())
        stage="B_basis_and_scenarios";report["phases"].append(stage)
        basis=fit_h_basis(base_model,[case.image for case in B],
            anchors=1 if low_patient else config.basis_anchors,caches=caches,deadline=main_deadline)
        report["basis_identity"]=basis.identity
        if low_patient:
            coefficients=np.zeros((basis.K,0,len(base_model.gene_ids)),dtype=np.float64)
            report["calibration"]={"status":"NOT_APPLICABLE_LOW_PATIENT_MODE","strict":False}
        else:
            bank=compile_joint_scenarios(base_model,B,block_manifest,caches=caches,deadline=main_deadline)
            if bank.canonical_identity!=bound:
                raise ValueError("Scenario bank is not the fitted canonical dictionary")
            report["scenario_ids"]=list(bank.scenario_ids)
            report["scenario_metadata"]=bank.metadata
            # No C targets/panel/scales are arguments to this complete forward pass.
            stage="C_H_only_predictions";report["phases"].append(stage)
            predictions=[]
            for case in C:
                deadline_check(main_deadline)
                direct,branches,pi,costs=decompose_joint_batch(base_model,case.image,bank,basis,deadline=main_deadline)
                predictions.append((case,direct,branches,pi))
                report["costs"]["C_case_forwards"]+=1
                _add_costs(report["C_forward_costs"],costs)
            report["C_prediction_pass_completed"]=True
            if base_model.compiled_state.identity!=bound:
                raise ValueError("Frozen dictionary changed during C prediction")
            stage="C_native_target_alignment";report["phases"].append(stage)
            calibration=[];unusable=[];patient_n_obs={p:0 for p in report['C_patient_ids']}
            for case,direct,branches,pi in predictions:
                deadline_check(main_deadline)
                y,mask=align_case(case,base_model.preprocessing)
                report["costs"]["C_target_alignments"]+=1
                patient_n_obs[case.patient_id]+=int(mask.sum())
                if not bool(mask.any()):
                    unusable.append(case.case_id);continue
                calibration.append(JointCalibrationCase(case.case_id,case.patient_id,direct,branches,pi,
                    y.detach().cpu().numpy(),mask.detach().cpu().numpy(),bank.scenario_ids,
                    bank.gene_ids,bank.operator_ids,metadata={"dictionary_identity":bound}))
            report["unusable_C_case_ids"]=unusable
            report['C_patient_n_obs']=patient_n_obs
            report['excluded_empty_C_patient_ids']=[p for p,n in patient_n_obs.items() if n==0]
            report['operator_ids']=list(bank.operator_ids)
            report["calibration_case_identities"]=[case.identity for case in calibration]
            stage="C_operator_coefficient_fit";report["phases"].append(stage)
            if calibration:
                numeric_cases=tuple(case.numeric_adapter() for case in calibration)
                coefficient_fit=fit_coefficients(numeric_cases,scale_squared=base_model.global_scale_squared,
                    config=config.solver_config,deadline=main_deadline)
                report["coefficient_solver"]=_operator_report(coefficient_fit.report)
                stage="strict_saved_float_calibration_rescore";report["phases"].append(stage)
                certificate=repair_and_certify(numeric_cases,coefficient_fit.coefficients,
                    scale_squared=base_model.global_scale_squared,ridge=config.solver_config.ridge,
                    max_shrinks=config.solver_config.certificate_shrinks,deadline=deadline)
                coefficients=certificate.coefficients
                report["calibration"]=_operator_report(certificate.report)
                if not certificate.report.get("strict",False):
                    return finish("NO_COMPLETE_PREDICTOR")
                report["calibrated_zero"]=not bool(np.any(coefficients))
            else:
                coefficients=np.zeros((basis.K,len(bank.operator_ids),len(bank.gene_ids)),dtype=np.float64)
                mode="DIRECT_NO_CALIBRATION_MODE";report["mode"]=mode
                report["calibration"]={"status":"STRUCTURAL_ZERO_NO_USABLE_C","strict":True}
        deadline_check(deadline)
        stage="canonical_dictionary_identity_replay";report["phases"].append(stage)
        report["costs"]["final_code_replays"]+=1
        replay=compile_joint_codes(base_model,B,base_model.preprocessing,caches,deadline=deadline)
        if replay.identity!=bound or basis.metadata.get("dictionary_identity")!=bound:
            raise ValueError("Final code/basis differs from calibrated frozen dictionary")
        receipt=identity(dict(dictionary_identity=bound,basis_identity=basis.identity,
            coefficient=array_identity(coefficients),mode=mode,calibration=report["calibration"]))
        provenance=dict(mode=mode,B_patient_ids=report["B_patient_ids"],C_patient_ids=report["C_patient_ids"],
            B_case_ids=report["B_case_ids"],C_case_ids=report["C_case_ids"],calibration_receipt_id=receipt)
        predictor=NativeJointOperatorPredictor(base_model,basis,coefficients,provenance=provenance)
        report["prediction_identity"]=predictor.prediction_identity()
        report["coefficient_identity"]=array_identity(coefficients)
        report["calibration_receipt_id"]=receipt
        deadline_check(deadline)
        if export_directory is not None:
            stage="exclusive_H_only_export";report["phases"].append(stage)
            from .persistence import save_h_only
            report["costs"]["export_calls"]+=1
            save_h_only(predictor,export_directory,deadline=deadline)
            report["export"]="COMPLETE_EXCLUSIVE_H_ONLY"
            deadline_check(deadline)
        stage="joint_predictor_complete"
        return finish("COMPLETE" if mode=="REFERENCE_ENVELOPE" else mode,True)
    except TimeoutError as error:
        if export_directory is not None:
            from .persistence import mark_export_failure
            mark_export_failure(export_directory,error,phase='total_fit_deadline')
        return finish("NO_COMPLETE_PREDICTOR")
    except (ValueError,FloatingPointError,RuntimeError,OSError) as error:
        if export_directory is not None and stage=='exclusive_H_only_export':
            from .persistence import mark_export_failure
            mark_export_failure(export_directory,error)
        report["failure"]={"type":type(error).__name__,"message":str(error)[:1024]}
        return finish("NO_COMPLETE_PREDICTOR")
