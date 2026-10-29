"""Frozen selected E0 admission, compound qualifier and study child entrypoint.

No scientific imports or payload I/O at import. Must run under the companion
owned-process supervisor, following the root's collective execution release.
"""
from __future__ import annotations
from dataclasses import asdict, replace
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import threading
import traceback

# Script directory imports only stdlib definitions from the companion launcher.
from supervise_native_e0 import read_json, inside, source_pins, GIB, GPU_CAP


def active_supervisor(run_root, mode):
    import psutil
    marker = Path(os.environ.get("NATIVE_E0_SUPERVISOR", ""))
    expected = run_root/"supervisor_active.json"
    if marker.absolute() != expected.absolute():
        raise ValueError("explicit active supervisor marker required")
    deadline = time.monotonic()+5
    while not marker.is_file() and time.monotonic() < deadline:
        time.sleep(.05)
    value = read_json(marker)
    current = psutil.Process()
    parent = psutil.Process(value["supervisor_pid"])
    if (value["mode"] != mode or value["child_pid"] != current.pid or
            value["child_create_time"] != current.create_time() or
            current.ppid() != parent.pid or parent.create_time() != value["supervisor_create_time"] or
            Path(value["run_root"]).resolve() != run_root):
        raise ValueError("supervisor PID/create-time/parent/mode binding failed")
    return value


def metadata_pin(root, config, relative):
    record = config["metadata_pins"][relative]
    path = inside(root, relative)
    if path.suffix != ".json" and not path.name.endswith(".json.gz"):
        raise ValueError("selected metadata pin must be JSON or JSON.gz, never an array/count/image")
    if path.stat().st_size != record["bytes"] or record["bytes"] > 32*1024**2:
        raise ValueError("selected metadata byte/stat bound")
    with path.open("rb") as stream:
        raw = stream.read(32*1024**2+1)
    if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("selected metadata hash differs: "+relative)
    return path


def prior_result(root, config, relative, *, mode):
    """Authenticate the exact child result committed by a successful supervisor."""
    path = metadata_pin(root, config, relative)
    terminal = read_json(path)
    folder = path.parent
    if terminal.get("status") != "COMPLETE" or terminal.get("launch", {}).get("mode") != mode or (folder/"terminal_failure.json").exists():
        raise ValueError("completed "+mode+" supervisor evidence required")
    child = folder/"child_result.json"
    with child.open("rb") as stream:
        raw = stream.read(16*1024**2+1)
    if len(raw) > 16*1024**2 or hashlib.sha256(raw).hexdigest() != terminal.get("child_result_sha256"):
        raise ValueError("previous supervisor child-result bytes changed")
    payload = read_json(child)
    if payload.get("launch_id") != terminal["launch"]["launch_id"] or payload.get("mode") != mode or payload.get("status") != "COMPLETE":
        raise ValueError("previous child mode/launch identity mismatch")
    return payload["result"]


class Allocator:
    """Observed torch peaks at explicit boundaries, never continuous coverage."""
    def __init__(self, run_root, launch, device):
        self.root, self.launch, self.device = run_root, launch, device
        self.events = []
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self, phase):
        import torch
        from virtualst.native_image_learning.study_controller import atomic_json
        torch.cuda.synchronize(self.device)
        event = dict(phase=phase, monotonic=time.monotonic(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
            current_allocated_bytes=torch.cuda.memory_allocated(self.device),
            current_reserved_bytes=torch.cuda.memory_reserved(self.device))
        self.events.append(event)
        atomic_json(self.root/"allocator.json", dict(event, pid=os.getpid(), launch_id=self.launch["launch_id"]), replace=True)
        if max(event["peak_allocated_bytes"], event["peak_reserved_bytes"]) > GPU_CAP:
            raise MemoryError("actual torch allocated/reserved peak exceeds6.5GiB")
        return event

    def start_polling(self):
        """Sample real child allocator counters without synchronizing model work.

        The telemetry is sampled, not an allocator interception or OS quota.
        A witnessed violation ends only this owned child after preserving receipt.
        """
        def loop():
            import torch
            from virtualst.native_image_learning.study_controller import atomic_json
            while not self.stop_event.wait(.25):
                try:
                    event = dict(phase="allocator_poll", monotonic=time.monotonic(), pid=os.getpid(),
                        launch_id=self.launch["launch_id"],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                        current_allocated_bytes=torch.cuda.memory_allocated(self.device),
                        current_reserved_bytes=torch.cuda.memory_reserved(self.device))
                    atomic_json(self.root/"allocator.json", event, replace=True)
                    if max(event["peak_allocated_bytes"], event["peak_reserved_bytes"]) > GPU_CAP:
                        atomic_json(self.root/"allocator_violation.json", dict(event, status="FAILED_GPU_CAP"))
                        os._exit(71)
                except BaseException as exc:
                    # Losing the allocator monitor cannot silently qualify a run.
                    atomic_json(self.root/"allocator_monitor_failure.json", dict(status="FAILED", error=str(exc)))
                    os._exit(72)
        self.thread = threading.Thread(target=loop, name="native-e0-allocator-monitor", daemon=True)
        self.thread.start()

    def stop_polling(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("allocator polling thread failed to stop")


def original_tail_loader(root, config, design, source_id, output):
    from virtualst.native_image_learning.cache_io import (plan_original_tail,
        CacheLoadAuthorization, load_original_tail_state)
    from virtualst.native_image_learning.study_controller import atomic_json
    metadata_pin(root, config, config["ancestry_bundle"])
    metadata_pin(root, config, config["prefix_bank_metadata"])
    plan = plan_original_tail(repository_root=root, ancestry_bundle=config["ancestry_bundle"],
        prefix_bank_metadata=config["prefix_bank_metadata"],
        expected_prefix_identity=design["information"]["prefix_identity"],
        expected_initial_tail_identity="49d56553767d448045ff70a678b7e1ef99856da07c1300e22824325a8dd663e0",
        source_identity=source_id)
    atomic_json(output/"original_tail_plan.json", asdict(plan))
    loaded = False
    def load():
        nonlocal loaded
        if loaded:
            raise RuntimeError("selected original14 already attempted")
        loaded = True
        auth = CacheLoadAuthorization("original14:"+source_id, source_id, plan.admission_digest,
            ("original_image_only",), ("original_ancestry_tail",), 14, 64*1024**2,
            8_000_000, 256*1024**2, True)
        state, origin, receipt = load_original_tail_state(plan, auth)
        atomic_json(output/"original_tail_read.json", receipt)
        return state, origin.to_dict()
    return load


def build_inputs(*, root, config, design, source_id, output, study_output, tail_loader):
    """Actual selected-material bridge; F cached, H evidence one case at a time."""
    import torch
    from virtualst.native_image_learning.cache_io import plan_prefix_admission, CacheLoadAuthorization, iter_prefix_evidence
    from virtualst.native_image_learning.evidence import EvidenceIdentity, EvidenceLimits
    from virtualst.native_image_learning.study_inputs import (plan_case_inputs, read_native_geometry,
        CountReadAuthorization, StudyInputs, F_CASES, H_CASES)
    from virtualst.native_image_learning.study_controller import atomic_json
    from virtualst.native_image_learning.saved_scoring import verify_prediction_seal
    for name in ("prefix_bank_metadata", "prefix_study_plan", "retained_catalogue", "interfaces_metadata"):
        metadata_pin(root, config, config[name])
    prefix = plan_prefix_admission(repository_root=root, bank_metadata=config["prefix_bank_metadata"],
        study_plan=config["prefix_study_plan"], catalogue=config["retained_catalogue"],
        case_ids=F_CASES+H_CASES, roles=("local", "context", "weights", "geometry", "rgb"),
        expected_bank_identity=design["information"]["bank_identity"],
        expected_prefix_identity=design["information"]["prefix_identity"], source_identity=source_id)
    plans = plan_case_inputs(repository_root=root, interfaces_metadata=config["interfaces_metadata"], native_ids=dict(prefix.native_ids))
    if any(p.gene_ids != tuple(design["panel"]["gene_ids"]) or p.group_id != design["cohort"]["reported_groups"][case]
           for case, p in plans.items()):
        raise ValueError("source plan differs from frozen prospective panel/groups")
    limits = design["admission_limits"]
    bound = EvidenceLimits(max_units=1000, max_native=1000, max_values=260_000_000,
                          max_tokens_per_unit=197, max_degree=64)
    geometries, identities = {}, {}
    for case, plan in plans.items():
        record = read_native_geometry(plan)
        geometry = replace(record.as_scene_geometry(), limits=bound).to(device="cpu", dtype=torch.float32)
        geometries[case] = geometry
        atomic_json(output/("geometry_"+case+".json"), asdict(record))
        identities[case] = EvidenceIdentity(case, plan.source_id,
            "original_native_local_context_197_with_all_declared_H_aux", "retained_Kaiko_original_prefix_before_block11",
            "Kaiko_image_only_pretraining_overlap_UNKNOWN", "identity_base768_auxiliary_no_held_fit",
            "all_prefix_tokens_present_clip_weight_is_feature",
            "HER2ST_selection_pixels_CPUfloat32__original_lattice_nominal_pitch_round_ties_even__symmetric8NN_v1",
            ("plan="+plan.admission_digest, "H_identity="+dict(prefix.case_h_identities)[case],
             "pixel_centers_cast_from_authenticated_source_float64_to_evidence_float32", "physical_capture_mpp_registration_UNKNOWN"),
            view_bank_id=prefix.bank_identity, patient_id=plan.group_id, token_layout="cls_then_row_major",
            supervision_ancestry="image_only")
    atomic_json(output/"prefix_plan.json", asdict(prefix))
    atomic_json(output/"count_plans.json", {c: asdict(p) for c, p in plans.items()})
    cache, supervision_cache, reads = {}, {}, []
    def evidence(case):
        if case in cache:
            return cache[case]
        subset = replace(prefix, case_ids=(case,), native_ids=((case, plans[case].native_ids),),
            case_h_identities=((case, dict(prefix.case_h_identities)[case]),), members=tuple(m for m in prefix.members if m.case_id == case))
        auth = CacheLoadAuthorization("prefix:"+case+":"+source_id, source_id, subset.admission_digest,
            (case,), subset.roles, limits["max_members"], limits["max_file_bytes"],
            limits["max_tensor_elements"], limits["per_case_max_resident_bytes"], True)
        started = time.monotonic()
        loader = iter_prefix_evidence(subset, auth, geometries={case: geometries[case]}, identities={case: identities[case]})
        result = next(loader)
        try:
            next(loader)
        except StopIteration:
            pass
        else:
            raise ValueError("selected case generator returned extra scenes")
        reads.append(dict(case_id=case, elapsed_seconds=time.monotonic()-started,
            selected_file_bytes=sum(m.expected_bytes for m in subset.members),
            payload_hash_bytes=sum(m.expected_bytes for m in subset.members), source_identity=source_id,
            admission_digest=subset.admission_digest, actual_hashes_verified=True))
        atomic_json(output/"prefix_reads.json", reads, replace=True)
        if case in F_CASES:
            cache[case] = result
        return result
    authorization = lambda cases, phase: CountReadAuthorization("counts:"+source_id+":"+phase,
        tuple((case, plans[case].admission_digest) for case in cases), phase)
    base = StudyInputs(plans=plans, fitting_authorization=authorization(F_CASES, "fitting"),
        truth_authorization=authorization(H_CASES, "sealed_truth"), evidence_loader=evidence,
        tail_loader=tail_loader, seal_verifier=lambda seal: verify_prediction_seal(study_output, seal))
    class CachedInputs:
        @property
        def attempt_receipts(self):
            return base.attempt_receipts
        def evidence(self, case):
            return base.evidence(case)
        def supervision(self, case):
            if case not in F_CASES:
                raise ValueError("F-only cached supervision")
            if case not in supervision_cache:
                supervision_cache[case] = base.supervision(case)
            return supervision_cache[case]
        def original_tail(self):
            return base.original_tail()
        def release_truth_once(self, seal):
            return base.release_truth_once(seal)
    return CachedInputs(), reads


class CommitTimer:
    """Narrow trace of the actual accepted complete-update counter.

    Traces only the two fit frames; actual tensor/scientific operations unchanged.
    Measures transitions after accepted snapshots and postupdate objectives.
    CUDA synchronization/telemetry overhead is included in observed intervals.
    """
    def __init__(self, allocator):
        from virtualst.native_image_learning.native_fit import fit_native
        from virtualst.native_image_learning.function_fit import fit_function
        self.codes = {fit_native.__code__, fit_function.__code__}
        self.allocator, self.times, self.seen = allocator, [], 0
    def trace(self, frame, event, arg):
        if frame.f_code not in self.codes:
            return None
        if event in ("line", "return"):
            count = frame.f_locals.get("work", {}).get("steps_committed", 0)
            if count > self.seen:
                self.allocator.sample("accepted_update_"+str(count))
                self.times.append(time.monotonic())
                self.seen = count
        return self.trace
    def __enter__(self):
        if sys.gettrace() is not None:
            raise RuntimeError("existing debugger/trace cannot be overwritten")
        sys.settrace(self.trace)
        return self
    def __exit__(self, *args):
        sys.settrace(None)


def qualify(*, design, inputs, identity, source_pins_map, output, allocator, device, launch):
    import torch
    from virtualst.native_image_learning.study_controller import ActualLearners, atomic_json
    from virtualst.native_image_learning.study_identity import StudySceneIdentity, prediction_identity
    from virtualst.native_image_learning.study_inputs import F_CASES
    updates=design['resources'].get('qualification_updates')
    policy=design['resources'].get('qualification_policy_id')
    if updates!=12 or policy!='family_max11_margin2_v1':
        raise ValueError('prospectively fixed twelve-update family pricing policy required')
    started = time.monotonic()
    preparation = time.monotonic()
    for case in F_CASES:
        inputs.evidence(case)
        inputs.supervision(case)
    # Largest H scene F1 images only; no call to held supervision/truth provider.
    held = inputs.evidence("F1")
    preparation = time.monotonic()-preparation
    admission = dict(unit_batch_size=design['resources']['unit_batch_size'], inner_fit_seconds=3600, final_fit_seconds=3600)
    learner = ActualLearners(inputs, identity, design, admission, device=device)
    observations = []
    for family, config in (("M", 0), ("F", 0), ("Q", 0), ("K7", 1)):
        torch.cuda.reset_peak_memory_stats(device)
        fit_start = time.monotonic()
        with CommitTimer(allocator) as timer:
            result, schedule = learner.fit(family, config, 41, F_CASES, updates)
        fit_elapsed = time.monotonic()-fit_start
        folder = output/family
        folder.mkdir(exist_ok=False)
        receipt = result.receipt
        atomic_json(folder/"fit_receipt.json", receipt)
        if (receipt.get("status") != "completed_finite_schedule" or receipt.get("failure") or
                receipt["work"]["steps_committed"] != updates or len(timer.times) != updates):
            # Preserve failed predictor/optimizer when the actual API returned one.
            result.predictor.save(folder/"failed_predictor.pt")
            result.save_training(folder/"failed_training.pt")
            raise RuntimeError("qualification requires all twelve accepted updates for "+family)
        export_start = time.monotonic()
        result.predictor.save(folder/"predictor.pt")
        result.save_training(folder/"training.pt")
        del result
        gc.collect()
        torch.cuda.empty_cache()
        export_elapsed = time.monotonic()-export_start
        reload_start = time.monotonic()
        predictor = learner.reload(family, folder/"predictor.pt")
        prediction = predictor.predict(held, requested_contract=design["observation_contract"])
        axis = StudySceneIdentity.from_evidence(held, group_id=design["cohort"]["reported_groups"]["F1"],
            gene_ids=tuple(design["panel"]["gene_ids"]), observation_contract=design["observation_contract"])
        envelope = prediction_identity(prediction, held, axis, family=family)
        torch.cuda.synchronize(device)
        reload_query = time.monotonic()-reload_start
        event = allocator.sample(family+"_reload_query_complete")
        timing = dict(family=family, config=config, schedule=schedule, seed=41,
            fit_elapsed_seconds=fit_elapsed, export_seconds=export_elapsed, reload_query_seconds=reload_query,
            first_commit_from_fit_start_seconds=timer.times[0]-fit_start,
            complete_update2_seconds=timer.times[1]-timer.times[0], complete_update3_seconds=timer.times[2]-timer.times[1],
            steady_complete_update_seconds=[b-a for a,b in zip(timer.times,timer.times[1:])],
            complete_updates=updates,
            terminal_packaging_seconds=fit_start+fit_elapsed-timer.times[-1], allocator=event,
            retained_prediction_shape=list(envelope.mean.shape), H_count_reads=0,
            interpretation="eleven complete steady observations; maximum is finite pricing, not a timing quantile or convergence result")
        observations.append(timing)
        atomic_json(folder/"timing.json", timing)
        del predictor, prediction, envelope
        gc.collect()
        torch.cuda.empty_cache()
    # This NEW policy is frozen before outcomes. Previous global4x/3update
    # qualifier failures remain failures. All families retain200/600 updates;
    # only the finite estimator of their different wall costs changes.
    prices={}
    for x in observations:
        sf=max(x['steady_complete_update_seconds'])
        af=preparation+x['first_commit_from_fit_start_seconds']+x['terminal_packaging_seconds']+x['export_seconds']
        prices[x['family']]={phase:max(1800.,2*n*sf+2*af+600.) for phase,n in [('inner',200),('final',600)]}
    steady=max(max(x['steady_complete_update_seconds']) for x in observations)
    setup=preparation+max(x['first_commit_from_fit_start_seconds']+x['terminal_packaging_seconds']+x['export_seconds'] for x in observations)
    inner=max(x['inner'] for x in prices.values())
    final=max(x['final'] for x in prices.values())
    projected=sum(8*x['inner']+3*x['final'] for x in prices.values())+48*max(x['reload_query_seconds'] for x in observations)+4*preparation+600
    atomic_json(output/'resource_projection.json',dict(qualification_policy_id=policy,
        complete_updates_per_family=updates,steady_samples_per_family=updates-1,
        update_margin=2.,family_fit_seconds=prices,projected_total_seconds=projected,
        unchanged_hard_limits=dict(per_fit_seconds=21600,total_seconds=259200),
        observed_maximum_not_quantile=True,previous_global4x_failures_reclassified=False))
    if max(inner, final) > 21600 or projected > 259200:
        raise RuntimeError("full200/600-update comparison does not fit prospective caps")
    if any(json.loads(r).get("phase") == "sealed_truth" for r in inputs.attempt_receipts):
        raise ValueError("qualification accessed H truth")
    result = dict(schema="virtualst.native_e0.qualification.v1", status="QUALIFIED",
        source_pins=source_pins_map, H_truth_accesses=0, owned_process_tree_supervisor="ACTIVE",
        supervisor_launch_id=launch["launch_id"], unit_batch_size=design['resources']['unit_batch_size'],
        max_retained_encoder_scenes=design['resources'].get('max_retained_encoder_scenes',0),
        qualification_policy_id=policy,family_fit_seconds=prices,
        inner_fit_seconds=inner, final_fit_seconds=final, projected_total_seconds=projected,
        preparation_seconds=preparation, tsteady_seconds=steady, tsetup_seconds=setup,
        observations=observations, elapsed_seconds=time.monotonic()-started,
        fitting_cases=list(F_CASES), H_image_case="F1", G=128, qualified_state_reused_for_fitting=False,
        limitations=["resource qualification only, no scientific efficacy", "sampled external caps",
                     "torch retained peaks at boundaries plus sampled allocator polling, not continuous interception", "no reliable timing quantile"])
    atomic_json(output/"qualification.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "config", "run-root", "mode"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args(argv)
    root, run_root = Path(args.repo).resolve(strict=True), Path(args.run_root).resolve(strict=True)
    launch = active_supervisor(run_root, args.mode)
    config = read_json(args.config)
    union = read_json(inside(root, config["source_union"]))
    pins = source_pins(root, union)
    if Path(sys.executable).resolve() != Path(union["runtime"]["executable"]).resolve() or sys.version != union["runtime"]["version"]:
        raise ValueError("frozen interpreter mismatch")
    runtime = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "psutil")}
    for name, expected in config["runtime_versions"].items():
        if runtime.get(name) != expected:
            raise ValueError("runtime distribution mismatch: "+name)
    metadata_pin(root, config, config["design"])
    design = read_json(inside(root, config["design"]))
    sys.path.insert(0, str(root/"src"))
    # All families share deterministic CUDA reductions. The actual neighbor
    # replay discriminator found float32 index_add atomics varied at fixed H
    # and parameters; do not hide this by widening F/Q replay tolerances.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True)
    from virtualst.native_image_learning.study_controller import atomic_json, run_study
    from virtualst.native_image_learning.study_identity import StudySourceIdentity, identity_digest
    device = "cuda:"+str(config.get("gpu_device_index", 0))
    if not torch.cuda.is_available():
        raise RuntimeError("prospective local CUDA runtime unavailable; no CPU fallback")
    source_id = identity_digest(pins)
    identity = StudySourceIdentity(source_id, "E0-selected-original:"+source_id,
        ("native_index_no_physical_capture_kernel", "mpp_UNKNOWN", "registration_UNKNOWN", "donor_overlap_UNKNOWN"),
        design["observation_contract"], git=union["git_head"])
    admission = run_root/"admission"
    admission.mkdir(exist_ok=False)
    allocator = Allocator(run_root, launch, device)
    atomic_json(run_root/"runtime.json", dict(runtime, executable=sys.executable, version=sys.version,
        cuda_runtime=torch.version.cuda, device_name=torch.cuda.get_device_name(device), launch_id=launch["launch_id"],
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"]))
    inputs = None
    try:
        allocator.start_polling()
        tail = original_tail_loader(root, config, design, source_id, admission)
        if args.mode == "invented":
            # Explicit path in the frozen union; no arbitrary module plugin.
            import tempfile
            from contextlib import redirect_stdout
            joint_scratch = run_root/"invented_joint_scratch"
            joint_scratch.mkdir(exist_ok=False)
            # Process-local scratch for every selected mathematical fixture.
            tempfile.tempdir = str(joint_scratch)
            for name in ("check_evidence_validation", "check_native_contextual",
                         "check_native_graph_reuse", "check_function_graph_reuse"):
                selected = inside(root, "work/research_hub_20261016/d396_project_reorganization/"+name+".py")
                if str(selected) not in pins:
                    raise ValueError("selected computational joint missing from source union: "+name)
                spec = importlib.util.spec_from_file_location("native_e0_"+name, selected)
                selected_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(selected_module)
                selected_started = time.monotonic()
                with (run_root/(name+".log")).open("x", encoding="utf-8") as log:
                    with redirect_stdout(log):
                        selected_result = (selected_module.run_check(output=run_root/name)
                                           if name=="check_function_graph_reuse" else selected_module.run_check())
                atomic_json(run_root/(name+"_result.json"), dict(
                    status="COMPLETED_NO_EXCEPTION", result=selected_result,
                    checker_sha256=pins[str(selected)], elapsed_seconds=time.monotonic()-selected_started,
                    scope="INVENTED_COMPUTATIONAL_ONLY_NO_EFFICACY"))
            contextual = inside(root, "work/research_hub_20261016/d396_project_reorganization/check_contextual_response.py")
            if str(contextual) not in pins:
                raise ValueError("contextual response checker missing from frozen union")
            spec = importlib.util.spec_from_file_location("native_e0_contextual_check", contextual)
            contextual_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(contextual_module)
            scratch = run_root/"contextual_scratch"
            scratch.mkdir(exist_ok=False)
            previous_temp = tempfile.tempdir
            contextual_started = time.monotonic()
            try:
                # Checker-created temporary artifacts stay within measured output.
                tempfile.tempdir = str(scratch)
                with (run_root/"contextual_response.log").open("x", encoding="utf-8") as log:
                    with redirect_stdout(log):
                        contextual_return = contextual_module.main()
            finally:
                tempfile.tempdir = previous_temp
            contextual_receipt = dict(status="COMPLETED_NO_EXCEPTION", checker=str(contextual),
                checker_sha256=pins[str(contextual)], entrypoint="main", scalar_return=contextual_return,
                elapsed_seconds=time.monotonic()-contextual_started,
                scope="INVENTED_CPU_DERIVATIVES_PERSISTENCE_ONLY", scientific_efficacy="UNMEASURED")
            atomic_json(run_root/"contextual_response_result.json", contextual_receipt)
            # One independent retained-fullgraph oracle for the actual streamed
            # F and separately indefinite-Q gradients; no old main/test suite.
            joint = inside(root, "work/research_hub_20261016/paradigm_evolution_20261026/check_shared_function.py")
            if str(joint) not in pins:
                raise ValueError("selected F/Q derivative oracle missing from source union")
            spec = importlib.util.spec_from_file_location("native_e0_function_joint", joint)
            joint_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(joint_module)
            joint_started = time.monotonic()
            with (run_root/"function_joint.log").open("x", encoding="utf-8") as log:
                with redirect_stdout(log):
                    joint_module.math_and_streaming_check()
                    joint_module.independent_quadratic_check()
            atomic_json(run_root/"function_joint_result.json", dict(
                status="COMPLETED_NO_EXCEPTION", checker_sha256=pins[str(joint)],
                functions=["math_and_streaming_check", "independent_quadratic_check"],
                elapsed_seconds=time.monotonic()-joint_started,
                scope="INVENTED_FULLGRAPH_GRADIENT_ORACLE_ONLY_NO_EFFICACY"))
            checker = inside(root, "work/research_hub_20261016/d396_project_reorganization/check_study_controller.py")
            if str(checker) not in pins:
                raise ValueError("invented checker missing from frozen union")
            spec = importlib.util.spec_from_file_location("native_e0_invented_check", checker)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result = module.run_check(design=design, root=run_root/"invented", original_tail_loader=tail,
                source_pins=pins, device=device, owned_process_tree_supervisor="ACTIVE")
            if result.get("status") != "INVENTED_COMPUTATIONAL_INTERFACE_CHECK_COMPLETE":
                raise ValueError("invented whole-interface check incomplete")
            result = dict(result, source_pins=pins, supervisor_launch_id=launch["launch_id"], contextual_response=contextual_receipt)
            atomic_json(run_root/"invented_result.json", result)
        else:
            invented = prior_result(root, config, config["invented_supervisor_result"], mode="invented")
            if invented.get("status") != "INVENTED_COMPUTATIONAL_INTERFACE_CHECK_COMPLETE" or invented.get("source_pins") != pins:
                raise ValueError("invented computational evidence source mismatch")
            inputs, reads = build_inputs(root=root, config=config, design=design, source_id=source_id,
                output=admission, study_output=run_root/"study", tail_loader=tail)
            if args.mode == "qualification":
                output = run_root/"qualification"
                output.mkdir(exist_ok=False)
                result = qualify(design=design, inputs=inputs, identity=identity, source_pins_map=pins,
                    output=output, allocator=allocator, device=device, launch=launch)
            elif args.mode == "study":
                qualified = prior_result(root, config, config["qualification_supervisor_result"], mode="qualification")
                if qualified.get("source_pins") != pins or qualified.get("status") != "QUALIFIED":
                    raise ValueError("qualification source/phase mismatch")
                result = run_study(design, inputs, identity, run_root/"study", source_pins=pins,
                    qualification=qualified, device=device, mode="REAL_ADAPTIVE")
            else:
                raise ValueError("unknown execution mode")
        allocator.sample("terminal")
        source_pins(root, union)
        atomic_json(run_root/"child_result.json", dict(status="COMPLETE", mode=args.mode,
            launch_id=launch["launch_id"], source_pins=pins, result=result))
        return 0
    except BaseException as exc:
        atomic_json(run_root/"child_failure.json", dict(status="FAILED", mode=args.mode,
            launch_id=launch["launch_id"], error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
            input_attempts=[] if inputs is None else list(inputs.attempt_receipts), allocator_events=allocator.events))
        raise
    finally:
        allocator.stop_polling()
        if inputs is not None:
            atomic_json(admission/"count_read_attempts.json", list(inputs.attempt_receipts))


if __name__ == "__main__":
    raise SystemExit(main())
