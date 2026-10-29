"""Single adaptive F-side innovation pilot. No scientific imports/I/O on import.

Only root-frozen supervisor mode pilot may execute. No H input access and no
automatic second-stage study. saved_audit reads saved arrays/receipts only.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from supervise_native_e0 import read_json,inside,source_pins
from qualify_native_e0 import active_supervisor,Allocator,metadata_pin,original_tail_loader,build_inputs


FIT=("B1","C1","D1")
EVAL="A1"
FAMILIES=("S0","G0","M0","constant")
SPEC=dict(seed=41,fit_cases=list(FIT),evaluation_case=EVAL,panel_size=128,
    outer_steps=200,coordinate_sweeps=20,learning_rate=.001,theta_penalty=1e-6,
    coefficient_penalty=.01,tail_direction_multiplier=.01,profile_gene_chunk=128,
    scaler_mode="identity",acceptance="strict_decrease",per_fit_seconds=21600,
    interpretation="ADAPTIVE_DEVELOPMENT_SINGLE_GROUP")


def file_record(path):
    path=Path(path)
    h=hashlib.sha256()
    with path.open("rb") as stream:
        while chunk:=stream.read(1024**2):
            h.update(chunk)
    return dict(bytes=path.stat().st_size,sha256=h.hexdigest())


def checked_file(root,record):
    path=inside(root,record["path"])
    if file_record(path)!={k:record[k] for k in ("bytes","sha256")}:
        raise ValueError("pinned baseline artifact differs: "+record["path"])
    return path


def saved_audit(output):
    """Independent saved-only arithmetic; no model/input imports, opens or fits."""
    output=Path(output).resolve(strict=True)
    seal=read_json(output/"predictions_seal.json")
    if seal["families"]!=list(FAMILIES) or seal["evaluation_case"]!=EVAL:
        raise ValueError("pilot seal family/case union mismatch")
    for relative,record in seal["artifacts"].items():
        path=inside(output,relative)
        if file_record(path)!=record:
            raise ValueError("sealed pilot artifact changed")
    truth=read_json(output/"evaluation_truth.json")
    receipt=truth["source_read_receipt"]
    if receipt.get("phase")!="fitting" or receipt.get("actual_sha256_verified") is not True or receipt.get("transformation")!="none_raw_captured_integer_counts":
        raise ValueError("A1 native raw-count qualification missing")
    qualification=read_json(output/"input_qualification.json")
    if receipt["source_pin"]!=qualification["A1_count_plan"]["counts"] or receipt["admission_digest"]!=qualification["A1_admission_digest"]:
        raise ValueError("saved source proof is not the sealed A1 raw-count plan")
    if qualification["prefix_cases"]!=["B1","C1","D1","A1"] or not all(row["actual_hashes_verified"] for row in qualification["prefix_reads"]):
        raise ValueError("full selected F4 prefix integrity proof absent")
    identity=truth["identity"]
    if identity["case_id"]!=EVAL or identity["source_kind"]!="native_index" or len(identity["gene_ids"])!=128:
        raise ValueError("evaluation native axes/units differ")
    y,mask=truth["counts"],truth["observed"]
    n,g=len(identity["native_ids"]),len(identity["gene_ids"])
    if len(set(identity["native_ids"]))!=n or len(set(identity["gene_ids"]))!=g or len(y)!=n or len(mask)!=n:
        raise ValueError("saved evaluation axis mismatch")
    for row,flags in zip(y,mask):
        if len(row)!=g or len(flags)!=g:
            raise ValueError("saved truth dimensions differ")
        for value,observed in zip(row,flags):
            if type(observed) is not bool or not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<0 or value!=int(value) or (not observed and value!=0):
                raise ValueError("raw observed-zero/missing contract differs")
    risks={}
    baseline_proof=read_json(output/"baseline_eligibility.json")
    if baseline_proof.get("eligible") is not True or baseline_proof.get("optimization_steps_committed")!=200 or baseline_proof["schedule"]["steps"]!=200 or len(baseline_proof["loaded_state_sha256"])!=64:
        raise ValueError("saved baseline eligibility/state proof incomplete")
    for family in FAMILIES:
        prediction=read_json(output/"predictions"/(family+".json"))
        if prediction["identity"]!=identity or prediction["family"]!=family:
            raise ValueError("saved prediction/truth identities disagree")
        mean=prediction["mean"]
        if len(mean)!=n or any(len(row)!=g for row in mean):
            raise ValueError("prediction dimensions differ")
        values=[]
        for row,target,flags in zip(mean,y,mask):
            for p,t,observed in zip(row,target,flags):
                if not isinstance(p,(int,float)) or isinstance(p,bool) or not math.isfinite(p) or p<0:
                    raise ValueError("invalid saved native mean")
                if observed:
                    values.append((float(p)-float(t))**2)
        if not values:
            raise ValueError("no observed A1 entries")
        risks[family]=dict(mean_squared_error=math.fsum(values)/len(values),
            sum_squared_error=math.fsum(values),observed_entries=len(values))
    receipts={f:read_json(output/"fits"/f/"receipt.json") for f in ("S0","G0")}
    complete=all(r["status"]=="COMPLETE_FINITE" and r["work"]["outer_attempts"]==200 and r["work"]["accepted_updates"]==200 and not r.get("failure") for r in receipts.values())
    if not complete:
        status="OPTIMIZATION_INCOMPLETE"
    elif risks["S0"]["mean_squared_error"]>=min(risks[f]["mean_squared_error"] for f in ("G0","M0","constant")):
        status="NO_DEMONSTRATED_S0_INCREMENT_IN_THIS_FOLD"
    else:
        status="REFERENCE_RANKING_PENDING"
    return dict(status=status,risks=risks,arithmetic="binary64_squared_residual_then_math_fsum",
        interpretation="ADAPTIVE_DEVELOPMENT_SINGLE_GROUP",strongest_reference_known=False,
        goal_20percent_achieved=False,H_truth_accesses=0,
        next_stage_launched=False,structural_veto=False)


def identity_of(evidence,design):
    return dict(case_id=EVAL,group_id=design["cohort"]["reported_groups"][EVAL],
        native_ids=list(evidence.geometry.native_ids),gene_ids=list(design["panel"]["gene_ids"]),
        source_kind=evidence.geometry.source_kind,full_domain_id=evidence.geometry.full_domain_id,
        canonical_C0_id=evidence.geometry.canonical_C0_id,coordinate_id=evidence.geometry.coordinate_id,
        observation_contract=design["observation_contract"])


def eligible_baseline(root,config,design,evidence,fit_groups,device,output):
    from virtualst.native_image_learning.native_fit import NativePredictor,_model_fingerprint
    from virtualst.native_image_learning.study_controller import atomic_json
    spec=config["pilot_baseline"]
    receipt_path=checked_file(root,spec["receipt"])
    checkpoint=checked_file(root,spec["checkpoint"])
    record=read_json(receipt_path)
    r=record["receipt"]
    if (record["family"]!="M" or record["config"]!=0 or record["seed"]!=41 or tuple(record["fit_cases"])!=FIT or
        record["schedule"]["steps"]!=200 or r["status"]!="completed_finite_schedule" or r.get("failure") or
        r["work"]["steps_committed"]!=200 or len(r["history"])!=200):
        raise ValueError("M0/A1200-step baseline receipt is incomplete/ineligible")
    p=NativePredictor.load(checkpoint,device=device)
    if json.loads(json.dumps(p.receipt))!=r or list(p.scaler.fit_group_ids)!=list(fit_groups) or p.initialization.seed!=41 or p.initialization.supervision_ancestry!="image_only":
        raise ValueError("loaded M baseline receipt/groups/seed/ancestry differs")
    if tuple(r["fit_scene_ids"])!=FIT or tuple(p.scaler.fit_scene_ids)!=FIT:
        raise ValueError("baseline actual fitted scene identities differ from B1C1D1")
    if p.identity["source_identity"]!=spec["source_identity"] or tuple(p.gene_ids)!=tuple(design["panel"]["gene_ids"]) or p.observation_contract.to_dict()!=design["observation_contract"]:
        raise ValueError("baseline source/panel/observation identity differs")
    encoder=p._model.encoder.config
    expected=dict(mode="native_prefix",input_width=778,hidden=64,heads=4,local_layers=2,context_layers=2,
        use_halo=True,prefix_backbone="kaiko_block11",context_policy="shared_tail")
    if any(encoder.get(k)!=v for k,v in expected.items()) or p._model.head.kind!="generic":
        raise ValueError("baseline complete same-information M0 architecture differs")
    if p.schedule.learning_rate!=.001 or p.schedule.tail_lr_factor!=.01 or p.schedule.parameter_l2!=1e-6 or p.schedule.objective!="native_mse" or p.schedule.normalization!="identity":
        raise ValueError("baseline strong fitting schedule differs")
    p._model.encoder.require_material_ready()
    prediction=p.predict(evidence,requested_contract=design["observation_contract"])
    proof=dict(eligible=True,source_identity=p.identity,receipt_pin=spec["receipt"],checkpoint_pin=spec["checkpoint"],
        loaded_state_sha256=_model_fingerprint(p._model),schedule=asdict(p.schedule),
        fit_group_ids=list(p.scaler.fit_group_ids),initialization=asdict(p.initialization),
        source_pins=p.source_pins,information=expected,optimization_steps_committed=200)
    atomic_json(output/"baseline_eligibility.json",proof)
    return prediction


def run_pilot(root,config,design,run_root,pins,union,allocator,device):
    import torch
    from virtualst.native_image_learning.study_controller import atomic_json,_constant
    from virtualst.native_image_learning.study_identity import identity_digest
    from virtualst.native_image_learning.native_contextual import (
        MODEL_FAMILY,GENERIC_FAMILY,NativeContextTrainingScene,prepare_native_production,fit_native_contextual)
    from virtualst.native_image_learning.profile_fit import ProfileSchedule
    if config.get("pilot_contract")!=SPEC or len(design["panel"]["gene_ids"])!=128:
        raise ValueError("exact prospectively frozen pilot required")
    batch=config["pilot_unit_batch_size"]
    if type(batch) is not int or not 1<=batch<=8:
        raise ValueError("explicit qualified local prefix batch required")
    output=run_root/"pilot"
    output.mkdir(exist_ok=False)
    admission=run_root/"admission"
    admission.mkdir(exist_ok=False)
    source_id=identity_digest(pins)
    atomic_json(output/"design.json",dict(pilot=SPEC,source_design=design,baseline=config["pilot_baseline"]))
    atomic_json(output/"source_pins.json",pins)
    def phase(name):
        atomic_json(output/"state.json",dict(phase=name,pid=os.getpid(),H_truth_accesses=0),replace=True)
        allocator.sample(name)
    tail=original_tail_loader(root,config,design,source_id,admission)
    inputs,reads=build_inputs(root=root,config=config,design=design,source_id=source_id,
        output=admission,study_output=output,tail_loader=tail)
    sealed=False
    evaluation_read=False
    requested_evidence=[]
    requested_supervision=[]
    def evidence(case):
        if case not in (*FIT,EVAL):
            raise ValueError("pilot cannot load any H evidence")
        if case not in requested_evidence:
            requested_evidence.append(case)
        return inputs.evidence(case)
    def supervision(case):
        nonlocal evaluation_read
        if case in FIT:
            requested_supervision.append(case)
            return inputs.supervision(case)
        if case==EVAL and sealed and not evaluation_read:
            evaluation_read=True
            requested_supervision.append(case)
            return inputs.supervision(case)
        raise ValueError("A1 evaluation supervision forbidden before complete prediction seal")
    try:
        phase("admission_F3_training")
        training=[]
        for case in FIT:
            h,y=evidence(case),supervision(case)
            training.append(NativeContextTrainingScene(h,y.counts,y.observed,y.group_id,y.gene_ids,y.native_ids,y.observation_contract))
        groups=tuple(s.group_id for s in training)
        eval_h=evidence(EVAL)
        ident=identity_of(eval_h,design)
        atomic_json(output/"evaluation_identity.json",ident)
        plans=read_json(admission/"count_plans.json")
        plan_digest=next(p.split("=",1)[1] for p in eval_h.identity.provenance if p.startswith("plan="))
        atomic_json(output/"input_qualification.json",dict(A1_count_plan=plans[EVAL],A1_admission_digest=plan_digest,
            A1_evidence_identity=asdict(eval_h.identity),prefix_cases=requested_evidence[:],prefix_reads=reads[:],
            H_prefix_accesses=0,H_truth_accesses=0,full_original_panel=True))
        prediction_files=[]
        def save_prediction(family,prediction=None,mean=None):
            if prediction is not None:
                if (prediction.native_ids!=tuple(ident["native_ids"]) or prediction.gene_ids!=tuple(ident["gene_ids"]) or
                    prediction.scene_id!=EVAL or prediction.full_domain_id!=ident["full_domain_id"] or
                    prediction.canonical_C0_id!=ident["canonical_C0_id"] or prediction.observation_contract.to_dict()!=ident["observation_contract"]):
                    raise ValueError("pilot prediction native axes/domain/assay differ")
                mean=prediction.mean.detach().cpu().double().tolist()
            relative="predictions/"+family+".json"
            atomic_json(output/relative,dict(family=family,identity=ident,mean=mean))
            prediction_files.append(relative)
        phase("baseline_reuse_M0_A1")
        baseline=eligible_baseline(root,config,design,eval_h,groups,device,output)
        save_prediction("M0",baseline)
        del baseline
        constant=_constant(training)
        save_prediction("constant",mean=[constant[:] for _ in ident["native_ids"]])
        state,provenance=inputs.original_tail()
        fits_complete=True
        for label,family in (("S0",MODEL_FAMILY),("G0",GENERIC_FAMILY)):
            phase("fit/"+label)
            encoder=dict(mode="native_prefix",input_width=778,hidden=64,heads=4,local_layers=2,context_layers=2,
                use_halo=True,unit_batch_size=batch,checkpoint_local=True,input_staging=True,max_staged_bytes=268435456,
                prefix_backbone="kaiko_block11",context_policy="shared_tail",proper_tail_origin=None,tail_attention_backend="sdpa")
            model_config=dict(model_family=family,encoder=encoder,n_genes=128,components=3,basis_count=4,
                n_states=3,n_channels=3,component_width=4,hidden=32,recurrence_steps=3,response_rank=4,
                gene_chunk=128,native_chunk=128,graph_recipe_id="HER2ST_symmetric8NN_literal_native_ID_ties_v1")
            atomic_json(output/"fits"/label/"config.json",model_config)
            model=prepare_native_production(seed=41,config=model_config,original_state=state,provenance=provenance,
                fit_group_ids=groups,source_identity=source_id+":"+label+":B1_C1_D1",device=device)
            from virtualst.native_image_learning.native_fit import _atomic_new_save
            _atomic_new_save(output/"fits"/label/"initial_state.pt",dict(
                schema="native_increment_initial_state_not_predictor_v1",config=model.config,
                state=model.state_dict(),initialization=asdict(model.initialization_binding),
                clean_construction=model.clean_initialization_receipt,fit_groups=groups))
            schedule=ProfileSchedule(outer_steps=200,coordinate_sweeps=20,learning_rate=.001,
                theta_penalty=1e-6,coefficient_penalty=.01,profile_gene_chunk=128,scaler_mode="identity",
                max_seconds=21600,tail_direction_multiplier=.01)
            result=fit_native_contextual(model,training,schedule=schedule,
                identity=dict(source_identity=source_id,git=union["git_head"],observation_contract=design["observation_contract"]))
            atomic_json(output/"fits"/label/"receipt.json",result.receipt)
            fits_complete=fits_complete and result.receipt["status"]=="COMPLETE_FINITE" and result.receipt["work"]["accepted_updates"]==200 and not result.receipt.get("failure")
            if result.predictor is None:
                atomic_json(output/"optimization_incomplete.json",dict(family=label,receipt=result.receipt))
                return dict(status="OPTIMIZATION_INCOMPLETE",H_truth_accesses=0,A1_evaluation_RNA_read=False)
            checkpoint=output/"fits"/label/"predictor.pt"
            result.predictor.save(checkpoint)
            cls=type(result.predictor)
            del result,model
            gc.collect()
            torch.cuda.empty_cache()
            phase("reload_query/"+label)
            predictor=cls.load(checkpoint,device=device)
            save_prediction(label,predictor.predict(eval_h,requested_contract=design["observation_contract"]))
            del predictor
            gc.collect()
            torch.cuda.empty_cache()
        phase("seal_all_four_predictions")
        artifacts=prediction_files+["baseline_eligibility.json","evaluation_identity.json","source_pins.json","input_qualification.json",
            "fits/S0/receipt.json","fits/G0/receipt.json","fits/S0/config.json","fits/G0/config.json"]
        seal=dict(families=list(FAMILIES),evaluation_case=EVAL,artifacts={p:file_record(output/p) for p in artifacts},
            source_id=source_id,source_design_digest=identity_digest(design),H_truth_accesses=0)
        atomic_json(output/"predictions_seal.json",seal)
        for relative,record in seal["artifacts"].items():
            if file_record(output/relative)!=record:
                raise ValueError("prediction seal readback mismatch before evaluation RNA")
        sealed=True
        if not fits_complete:
            phase("complete/OPTIMIZATION_INCOMPLETE")
            return dict(status="OPTIMIZATION_INCOMPLETE",H_truth_accesses=0,A1_evaluation_RNA_read=False,
                predictions_sealed=True,goal_20percent_achieved=False)
        phase("A1_fitting_side_evaluation_after_seal")
        truth=supervision(EVAL)
        if truth.native_ids!=tuple(ident["native_ids"]) or truth.gene_ids!=tuple(ident["gene_ids"]) or truth.group_id!=ident["group_id"] or truth.observation_contract.to_dict()!=ident["observation_contract"]:
            raise ValueError("A1 evaluation supervision identity differs")
        atomic_json(output/"evaluation_truth.json",dict(identity=ident,counts=truth.counts.cpu().double().tolist(),
            observed=truth.observed.cpu().tolist(),source_read_receipt=json.loads(truth.receipt_json)))
        result=saved_audit(output)
        atomic_json(output/"saved_audit.json",result)
        phase("complete/"+result["status"])
        return result
    finally:
        atomic_json(admission/"count_read_attempts.json",list(inputs.attempt_receipts))
        atomic_json(admission/"pilot_requests.json",dict(evidence=requested_evidence,supervision=requested_supervision,H_truth_release_calls=0))
        if any(json.loads(row).get("case_id") not in (None,*FIT,EVAL) for row in inputs.attempt_receipts):
            raise ValueError("pilot touched prohibited H supervision")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","config","run-root"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--mode",choices=("pilot",),required=True)
    args=parser.parse_args(argv)
    root=Path(args.repo).resolve(strict=True)
    run_root=Path(args.run_root).resolve(strict=True)
    launch=active_supervisor(run_root,args.mode)
    config=read_json(args.config)
    union=read_json(inside(root,config["source_union"]))
    pins=source_pins(root,union)
    if str(Path(__file__).resolve()) not in pins:
        raise ValueError("pilot entrypoint absent from root frozen source map")
    if Path(sys.executable).resolve()!=Path(union["runtime"]["executable"]).resolve() or sys.version!=union["runtime"]["version"]:
        raise ValueError("frozen interpreter mismatch")
    runtime={name:importlib.metadata.version(name) for name in ("torch","numpy","psutil")}
    if runtime!=config["runtime_versions"]:
        raise ValueError("frozen runtime distributions differ")
    metadata_pin(root,config,config["design"])
    design=read_json(inside(root,config["design"]))
    sys.path.insert(0,str(root/"src"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("local qualified CUDA required; no fallback")
    from virtualst.native_image_learning.study_controller import atomic_json
    device="cuda:"+str(config.get("gpu_device_index",0))
    allocator=Allocator(run_root,launch,device)
    atomic_json(run_root/"runtime.json",dict(runtime,executable=sys.executable,version=sys.version,
        cuda_runtime=torch.version.cuda,device_name=torch.cuda.get_device_name(device)))
    try:
        allocator.start_polling()
        result=run_pilot(root,config,design,run_root,pins,union,allocator,device)
        source_pins(root,union)
        atomic_json(run_root/"child_result.json",dict(status="COMPLETE",mode="pilot",launch_id=launch["launch_id"],source_pins=pins,result=result))
        return 0
    except BaseException as exc:
        atomic_json(run_root/"child_failure.json",dict(status="FAILED",mode="pilot",launch_id=launch["launch_id"],
            error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),allocator_events=allocator.events))
        raise
    finally:
        allocator.stop_polling()


if __name__=="__main__":
    raise SystemExit(main())
