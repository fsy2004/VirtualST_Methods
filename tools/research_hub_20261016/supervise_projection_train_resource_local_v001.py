"""Exclusive launcher and sampled hard caps for one NEW LOCAL Honly qualifier.

The single outer monotonic clock starts before plan/hash/runtime/source imports.
Only this supervisor and its explicitly launched, create-time-bound child tree
are measured. Caps end scientific work; subsequent activity is kill/wait/receipt
collection only. ROOT freezes the plan and both programs before any release.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import time
import traceback
import uuid


SCHEMA = "virtualst.projection_train_resource.local.plan.v001"
SOLE_REPO = Path("C:/Users/fsy/Desktop/VirtualST_Methods")
PROFILE = "tools/research_hub_20261016/profile_projection_train_resource_local_v001.py"
SUPERVISOR = "tools/research_hub_20261016/supervise_projection_train_resource_local_v001.py"
CAPS = {"total_seconds": 1800, "max_process_RSS_bytes": 3758096384,
        "max_gpu_allocator_bytes": 4294967296, "max_output_bytes": 8589934592}


def _plain(path, present=False):
    path = Path(path).absolute()
    for candidate in (path, *path.parents):
        if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()):
            raise ValueError("Plain supervisor path required")
    result = path.resolve(strict=present)
    if result != path:
        raise ValueError("Noncanonical supervisor path alias")
    return result


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate plan key")
            value[key] = item
        return value
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("utf-8")


def _write(path, value, *, replace=False, io=None):
    raw = _bytes(value)
    if replace:
        pending = path.with_name(path.name + ".pending")
        with pending.open("wb") as stream:
            stream.write(raw)
            stream.flush()
        os.replace(pending, path)
    else:
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
    if io is not None:
        io["metadata_write_bytes"] += len(raw)
        io["metadata_write_returns"] += 1


def _commit_terminal_record(path, terminal, *, deadline, max_output_bytes,
                            output_bytes, io=None, clock=time.monotonic,
                            writer=_write, tail_reserve_bytes=16384):
    """Admit serialization/write itself; retain an invalid success as uncommitted.

    The small final stdout event is reserved separately. The terminal file's
    elapsed field is a pre-serialization snapshot; the stdout admission event
    carries the measured post-write/post-scan boundary, without another large
    serialization that could invalidate its own measurement.
    """
    terminal["terminal_persistence_scope"] = (
        "Complete requires post-write wall/disk admission; post-write timing is in "
        "HONLY_SUPERVISOR_TERMINAL. File elapsed is before final serialization.")
    admission = {"tail_stdout_reserved_bytes": tail_reserve_bytes}
    if terminal["complete"]:
        try:
            required = len(_bytes(terminal))
            if clock() >= deadline:
                raise TimeoutError("FINAL_TERMINAL_COMMON_DEADLINE")
            if output_bytes() + required + tail_reserve_bytes > max_output_bytes:
                raise MemoryError("FINAL_TERMINAL_PROJECTED_DISK_CAP")
            writer(path, terminal, io=io)
            if clock() >= deadline:
                raise TimeoutError("FINAL_TERMINAL_POST_WRITE_COMMON_DEADLINE")
            final_bytes = output_bytes()
            if final_bytes + tail_reserve_bytes > max_output_bytes:
                raise MemoryError("FINAL_TERMINAL_POST_WRITE_DISK_CAP")
            verified = clock()
            if verified >= deadline:
                raise TimeoutError("FINAL_TERMINAL_POST_SCAN_COMMON_DEADLINE")
            admission.update(post_write_verified_monotonic=verified,
                post_write_output_bytes=final_bytes, success=True)
            return True, None, admission
        except BaseException as error:
            terminal["complete"] = False
            terminal["termination_reason"] = str(error) or type(error).__name__
            terminal["terminal_admission_failure"] = dict(
                error_type=type(error).__name__, message=str(error),
                observed_monotonic=clock(), reporting_after_cap_only=True)
            if path.exists():
                uncommitted = path.with_name(path.stem + ".uncommitted" + path.suffix)
                if uncommitted.exists():
                    raise FileExistsError("Exclusive uncommitted terminal required") from error
                path.rename(uncommitted)
                terminal["uncommitted_success_receipt"] = uncommitted.name
    writer(path, terminal, io=io)
    admission.update(success=False, reporting_monotonic=clock())
    return False, terminal["termination_reason"], admission


def _bootstrap_pin(repo, pin, guard, io):
    if (type(pin) is not dict or set(pin) != {"path", "bytes", "sha256"}
            or pin["path"] not in (PROFILE, SUPERVISOR) or type(pin["bytes"]) is not int
            or pin["bytes"] < 1 or type(pin["sha256"]) is not str or len(pin["sha256"]) != 64):
        raise ValueError("Exact frozen NEW bootstrap source pin required")
    path = _plain(repo / pin["path"], present=True)
    before = path.stat()
    if not path.is_file() or before.st_size != pin["bytes"]:
        raise ValueError("Bootstrap source size changed")
    io["raw_pin_hash_attempts"] += 1
    amount, digest = 0, hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while True:
                guard()
                block = stream.read(1024*1024)
                if not block:
                    break
                amount += len(block)
                io["raw_pin_hash_read_bytes"] += len(block)
                digest.update(block)
        after = path.stat()
        guard()
        if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino)
                or amount != pin["bytes"] or digest.hexdigest() != pin["sha256"]):
            raise ValueError("Frozen NEW bootstrap raw source changed")
    except BaseException:
        io["raw_pin_hash_failures"] += 1
        raise
    io["raw_pin_hash_returns"] += 1
    return path


def main(argv=None):
    started = time.monotonic()  # One clock, before plan, import, source or payload work.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--record")
    parser.add_argument("--script")
    parser.add_argument("--validate-plan-only", action="store_true")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    deadline = started + CAPS["total_seconds"]
    launch_id = uuid.uuid4().hex
    io = dict(metadata_read_bytes=0, metadata_read_returns=0,
        raw_pin_hash_attempts=0, raw_pin_hash_returns=0, raw_pin_hash_failures=0,
        raw_pin_hash_read_bytes=0, metadata_write_bytes=0, metadata_write_returns=0,
        disk_scan_attempts=0, disk_scan_returns=0, disk_scan_entries=0,
        disk_scan_elapsed_seconds=0., process_samples=0)
    pin_evidence = dict(before=None, after=None, matched=False)
    child, psutil = None, None
    out, record = None, None
    owns_output = False
    owned = {}
    process_snapshots = []
    reason, error_receipt = None, None
    latest_child = "UNKNOWN"
    gauges = dict(sampled_aggregate_RSS_peak_bytes="UNKNOWN", sampled_output_disk_peak_bytes="UNKNOWN",
        last_aggregate_RSS_bytes="UNKNOWN", last_output_disk_bytes="UNKNOWN",
        sampling_started_monotonic="UNKNOWN", last_process_sample_monotonic="UNKNOWN",
        last_disk_scan_monotonic="UNKNOWN")
    stage = "prospective_plan_bootstrap"

    def emit(name, **fields):
        value = dict(phase=name, elapsed_seconds=time.monotonic()-started)
        value.update(fields)
        print(json.dumps(value, allow_nan=False), flush=True)

    def wall():
        if time.monotonic() >= deadline:
            raise TimeoutError("Common end-to-end supervisor wall cap")

    def terminal_child_file(name):
        path = out / name
        if not path.exists():
            return "UNKNOWN"
        if path.stat().st_size > 16*1024**2 or path.is_symlink():
            return dict(status="UNKNOWN", reason="Unsafe/oversized child metadata")
        raw = path.read_bytes()
        io["metadata_read_bytes"] += len(raw)
        io["metadata_read_returns"] += 1
        try:
            return _json(raw)
        except BaseException as error:
            return dict(status="UNKNOWN", reason="Partial child metadata", error_type=type(error).__name__)

    def key_for(proc):
        return str(proc.pid) + ":" + repr(proc.create_time())

    def track(proc, parent_key, kind):
        key = key_for(proc)
        if key not in owned:
            owned[key] = dict(pid=proc.pid, create_time=proc.create_time(),
                parent_identity=parent_key, kind=kind, first_seen_monotonic=time.monotonic(),
                last_seen_monotonic=time.monotonic(), last_RSS_bytes="UNKNOWN")
        return key

    def alive(row):
        try:
            proc = psutil.Process(row["pid"])
            if proc.create_time() != row["create_time"]:
                row["status"] = "PID_REUSED_NOT_OWNED"
                return None
            return proc
        except psutil.NoSuchProcess:
            row["status"] = "EXITED"
            return None

    def discover():
        root = next((row for row in owned.values() if row["kind"] == "launched_child"), None)
        if root is None:
            return
        proc = alive(root)
        if proc is None:
            return
        root_key = str(root["pid"]) + ":" + repr(root["create_time"])
        try:
            descendants = proc.children(recursive=True)
        except psutil.NoSuchProcess:
            # The bound child can exit after alive() and before enumeration.
            root["status"] = "EXITED_DURING_DESCENDANT_DISCOVERY"
            return
        for descendant in descendants:
            try:
                parent_pid = descendant.ppid()
                parent_key = next((key for key, row in owned.items() if row["pid"] == parent_pid), "UNKNOWN_parent_within_observed_tree")
                child_key = track(descendant, parent_key, "observed_owned_descendant")
                owned[child_key].update(observed_ancestor_identity=root_key, observed_parent_pid=parent_pid)
            except psutil.NoSuchProcess:
                continue

    def sample_processes():
        discover()
        total, rows = 0, []
        for key, row in list(owned.items()):
            proc = alive(row)
            if proc is None:
                continue
            try:
                rss = proc.memory_info().rss
            except psutil.NoSuchProcess:
                row["status"] = "EXITED_BETWEEN_SAMPLE"
                continue
            total += rss
            row.update(last_seen_monotonic=time.monotonic(), last_RSS_bytes=rss, status="LIVE_SAMPLED")
            rows.append(dict(identity=key, RSS_bytes=rss))
        gauges["last_aggregate_RSS_bytes"] = total
        gauges["sampled_aggregate_RSS_peak_bytes"] = max(total,
            gauges["sampled_aggregate_RSS_peak_bytes"] if type(gauges["sampled_aggregate_RSS_peak_bytes"]) is int else 0)
        gauges["last_process_sample_monotonic"] = time.monotonic()
        io["process_samples"] += 1
        return dict(monotonic=time.monotonic(), aggregate_RSS_bytes=total, processes=rows)

    def scan_output(*, active=False):
        active_writer = active and child is not None and child.poll() is None
        def transient_missing(path):
            relative = Path(path).relative_to(out)
            owned_transient = any((part.startswith("trained_bundle.") and part.endswith(".partial") and
                len(part) == len("trained_bundle.")+32+len(".partial") and
                all(c in "0123456789abcdef" for c in part[len("trained_bundle."):-len(".partial")])) or
                part.endswith(".pending") or
                (".partial-" in part and len(part.rsplit(".partial-", 1)[1]) == 32 and
                 all(c in "0123456789abcdef" for c in part.rsplit(".partial-", 1)[1]))
                for part in relative.parts)
            if not active_writer or not owned_transient:
                return False
            io["disk_scan_disappearing_owned_paths"] = io.get("disk_scan_disappearing_owned_paths", 0) + 1
            return True
        scan_start = time.monotonic()
        io["disk_scan_attempts"] += 1
        total, entries, stack = 0, 0, [out]
        try:
            while stack:
                wall()
                directory = stack.pop()
                try:
                    iterator = os.scandir(directory)
                except FileNotFoundError:
                    if transient_missing(directory):
                        continue
                    raise
                with iterator:
                    for entry in iterator:
                        wall()
                        entries += 1
                        if entry.is_symlink() or (hasattr(Path(entry.path), "is_junction") and Path(entry.path).is_junction()):
                            raise ValueError("Output symlink/junction breaks owned disk coverage")
                        try:
                            info = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            if transient_missing(entry.path):
                                continue
                            raise
                        if stat.S_ISDIR(info.st_mode):
                            stack.append(Path(entry.path))
                        elif stat.S_ISREG(info.st_mode):
                            total += info.st_size
                            if total > plan["max_output_bytes"]:
                                raise MemoryError("OUTPUT_DISK_CAP")
                        else:
                            raise ValueError("Nonregular output member breaks disk coverage")
            io["disk_scan_returns"] += 1
            gauges["last_output_disk_bytes"] = total
            gauges["sampled_output_disk_peak_bytes"] = max(total,
                gauges["sampled_output_disk_peak_bytes"] if type(gauges["sampled_output_disk_peak_bytes"]) is int else 0)
            gauges["last_disk_scan_monotonic"] = time.monotonic()
            return total
        finally:
            io["disk_scan_entries"] += entries
            io["disk_scan_elapsed_seconds"] += time.monotonic()-scan_start

    def kill_owned():
        """Every kill rechecks creation time; never select an old/unrelated PID."""
        if psutil is None:
            return []
        actions = []
        try:
            discover()
        except BaseException as error:
            actions.append(dict(action="discovery_partial", error_type=type(error).__name__, message=str(error)))
        rows = sorted(owned.values(), key=lambda row: row["kind"] == "launched_child")
        for row in rows:
            if row["kind"] == "supervisor":
                continue
            try:
                proc = alive(row)
                if proc is not None:
                    proc.kill()
                    actions.append(dict(action="killed_owned_identity", pid=row["pid"], create_time=row["create_time"]))
            except BaseException as error:
                actions.append(dict(action="kill_failure", pid=row["pid"], create_time=row["create_time"],
                    error_type=type(error).__name__, message=str(error)))
        return actions

    try:
        repo = _plain(args.repo, present=True)
        if repo != SOLE_REPO.resolve(strict=True):
            raise ValueError("Sole repository mismatch")
        plan_path = _plain(args.plan, present=True)
        if not plan_path.is_relative_to(repo) or plan_path.stat().st_size > 16*1024**2:
            raise ValueError("Bounded prospective plan in repository required")
        plan_raw = plan_path.read_bytes()
        io["metadata_read_bytes"] += len(plan_raw)
        io["metadata_read_returns"] += 1
        plan = _json(plan_raw)
        mode = plan.get("mode")
        if mode != "projection_train_resource":
            raise ValueError("Explicit study mode")
        caps = dict(CAPS, fit_cutoff_seconds=1200, export_reserve_seconds=600)
        deadline = started + caps["total_seconds"]
        if plan.get("schema") != SCHEMA or any(plan.get(key) != value for key, value in caps.items()):
            raise ValueError("Exact finite NEW resource-only plan/caps required")
        out = _plain(args.output)
        frozen_output = Path(plan["output_directory"])
        allowed = repo / "work/research_hub_20261016"
        if (frozen_output.is_absolute() or ".." in frozen_output.parts
                or out != _plain(repo / frozen_output) or out == allowed or not out.is_relative_to(allowed)):
            raise ValueError("Exact exclusive NEW output path required")
        rel = out.relative_to(allowed)
        if not rel.parts or rel.parts[0].startswith(("native_response_optimized_local_actual", "native_response_optimized_assay")):
            raise ValueError("Historical output remains read-only")
        if not args.validate_plan_only:
            out.mkdir(parents=True, exist_ok=False)
            owns_output = True
        scripts = plan["execution_scripts"]
        if type(scripts) is not list or len(scripts) != 2 or {row.get("path") for row in scripts} != {PROFILE, SUPERVISOR}:
            raise ValueError("Frozen NEW profile and supervisor pins required")
        paths = {row["path"]: _bootstrap_pin(repo, row, wall, io) for row in scripts}
        if _plain(__file__, present=True) != paths[SUPERVISOR]:
            raise ValueError("Supervisor source location differs from frozen bootstrap")
        chosen_script = paths[PROFILE] if args.script is None else _plain(args.script, present=True)
        if chosen_script != paths[PROFILE]:
            raise ValueError("Only the frozen prospective Honly profile may launch")
        spec = importlib.util.spec_from_file_location("_virtualst_projection_train_resource_profile_v001", chosen_script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # stdlib-only helpers; no program main or project imports
        plan, plan_pin = module.validate_plan(repo, plan_path, out, guard=wall, io=io)
        pin_fields = ('source_pins', 'execution_scripts', 'external_source_pins', 'runtime_metadata_pins')
        pin_evidence['before'] = {key: plan[key] for key in pin_fields}
        if args.validate_plan_only:
            emit("PLAN_VALID", plan=plan_pin,
                scope="Pure plan/path/raw-source/runtime identity pins; no project/runtime imports, output or payload")
            return 0
        proposed_record = out / "supervisor_terminal.json" if args.record is None else _plain(args.record)
        if proposed_record.parent != out or proposed_record.suffix != ".json" or proposed_record.name in {
                "supervisor_launch.json", "supervisor_progress.json", "child_progress.json", "FAILED.json", "result.json"}:
            raise ValueError("Optional exclusive terminal --record must be a separate JSON directly in NEW output")
        record = proposed_record
        if record.exists():
            raise FileExistsError("Exclusive supervisor terminal record required")
        python = plan["python"]
        if (list(sys.version_info[:3]) != python["version"] or platform.python_implementation() != python["implementation"]
                or _plain(sys.executable, present=True) != _plain(python["executable"], present=True)):
            raise RuntimeError("Exact frozen CPython312 executable required; no fallback")
        stage = "supervisor_runtime_measurement_import"
        import psutil as psutil_module
        psutil = psutil_module
        expected = plan["runtime"]["packages"]["psutil"]
        if str(psutil.__version__) != expected["version"] or _plain(psutil.__file__, present=True) != _plain(expected["origin"], present=True):
            raise RuntimeError("Supervisor psutil version/origin changed")
        self_proc = psutil.Process(os.getpid())
        supervisor_key = track(self_proc, None, "supervisor")
        gauges["sampling_started_monotonic"] = time.monotonic()
        first = sample_processes()
        process_snapshots.append(first)
        if first["aggregate_RSS_bytes"] > plan["max_process_RSS_bytes"]:
            raise MemoryError("AGGREGATE_OWNED_TREE_RSS_CAP")
        scan_output()
        wall()
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
            PYTHONPATH=str(repo / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        launch = dict(schema=SCHEMA + ".launch", launch_id=launch_id, plan=plan_pin,
            ledger_id=launch_id + ":supervisor", child_ledger_id=launch_id + ":qualifier",
            supervisor_pid=os.getpid(), supervisor_create_time=self_proc.create_time(),
            started_monotonic=started, deadline_monotonic=deadline, output=str(out),
            script=str(chosen_script), python=str(sys.executable),
            environment_overrides={key: env[key] for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONPATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")})
        _write(out / "supervisor_launch.json", launch, io=io)
        stage = "exclusive_child_launch"
        stdout_path, stderr_path = record.with_suffix(".stdout.txt"), record.with_suffix(".stderr.txt")
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            wall()
            child = subprocess.Popen([sys.executable, str(chosen_script), "--repo", str(repo), "--plan", str(plan_path),
                "--output", str(out), "--started-monotonic", repr(started), "--deadline-monotonic", repr(deadline),
                "--launch-id", launch_id, "--supervisor-pid", str(os.getpid()),
                "--supervisor-create-time", repr(self_proc.create_time())], cwd=repo, env=env,
                stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                proc = psutil.Process(child.pid)
                child_key = track(proc, supervisor_key, "launched_child")
                launch.update(child_pid=child.pid, child_create_time=proc.create_time(), child_identity=child_key)
            except psutil.NoSuchProcess:
                launch.update(child_pid=child.pid, child_create_time="UNKNOWN", child_identity="UNKNOWN_exited_before_first_lease")
            _write(out / "supervisor_launch.json", launch, replace=True, io=io)
            emit("OWNED_CHILD_LAUNCHED", pid=child.pid, create_time=launch["child_create_time"], launch_id=launch_id)
            last_disk = time.monotonic()
            last_progress = -math.inf
            stage = "owned_child_resource_work"
            while child.poll() is None:
                wall()
                sample = sample_processes()
                if sample["aggregate_RSS_bytes"] > plan["max_process_RSS_bytes"]:
                    raise MemoryError("AGGREGATE_OWNED_TREE_RSS_CAP")
                now = time.monotonic()
                if now-last_disk >= plan["monitor"]["disk_scan_interval_seconds"]:
                    scan_output(active=True)
                    last_disk = time.monotonic()
                if now-last_progress >= plan["monitor"]["progress_interval_seconds"]:
                    latest_child = terminal_child_file("child_progress.json")
                    if type(latest_child) is dict and latest_child.get("violation"):
                        raise MemoryError("CHILD_REPORTED_" + str(latest_child["violation"]))
                    progress = dict(schema=SCHEMA + ".supervisor_progress", launch_id=launch_id,
                        ledger_id=launch_id + ":supervisor", parent_ledger_id=None,
                        elapsed_seconds=time.monotonic()-started, stage=stage,
                        child_stage=latest_child.get("stage", "UNKNOWN") if type(latest_child) is dict else "UNKNOWN",
                        latest_child_snapshot=latest_child, sampled_caps=dict(gauges), latest_process_snapshot=sample,
                        owned_process_identities=list(owned.values()), supervisor_IO=dict(io))
                    _write(out / "supervisor_progress.json", progress, replace=True, io=io)
                    emit("SUPERVISOR_HEARTBEAT", child_stage=progress["child_stage"], sampled_caps=dict(gauges))
                    process_snapshots.append(sample)
                    last_progress = now
                time.sleep(max(0., min(plan["monitor"]["sample_interval_seconds"], deadline-time.monotonic())))
            code = child.wait()
            wall()
            sample = sample_processes()
            process_snapshots.append(sample)
            if sample["aggregate_RSS_bytes"] > plan["max_process_RSS_bytes"]:
                raise MemoryError("AGGREGATE_OWNED_TREE_RSS_CAP")
            scan_output()
            wall()
            verified_plan, verified_plan_pin = module.validate_plan(repo, plan_path, out, guard=wall, io=io)
            pin_evidence['after'] = {key: verified_plan[key] for key in pin_fields}
            pin_evidence['matched'] = (pin_evidence['before'] == pin_evidence['after'] and verified_plan_pin == plan_pin)
            if not pin_evidence['matched']: raise ValueError('Post-child source/runtime/plan identity changed')
            if code != 0:
                reason = "CHILD_NONZERO_EXIT"
            live_descendants = [row for row in owned.values()
                if row["kind"] == "observed_owned_descendant" and alive(row) is not None]
            if live_descendants:
                reason = "OWNED_DESCENDANTS_REMAIN_AFTER_CHILD_EXIT"
    except BaseException as error:
        reason = reason or ("WALL_CAP" if isinstance(error, TimeoutError) else str(error) if isinstance(error, MemoryError) else "SUPERVISOR_FAILURE")
        error_receipt = dict(error_type=type(error).__name__, message=str(error), failure_phase=stage,
            elapsed_seconds=time.monotonic()-started)
        traceback.print_exc()
    finally:
        if not args.validate_plan_only and owns_output:
            stage = "terminal_kill_wait_and_receipt_collection_only"
            kills = kill_owned() if reason is not None else []
            exit_code = "UNKNOWN_NOT_LAUNCHED"
            if child is not None:
                try:
                    exit_code = child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    reason = reason or "OWNED_CHILD_TERMINATION_PENDING"
                    kills.extend(kill_owned())
                    exit_code = "UNKNOWN_TERMINATION_PENDING"
            # No source/payload/model work or cap extension is performed below.
            latest_child = terminal_child_file("child_progress.json")
            child_failure = terminal_child_file("FAILED.json")
            child_result = terminal_child_file("result.json")
            complete = (reason is None and pin_evidence["matched"] and exit_code == 0 and type(child_result) is dict
                and child_result.get("complete") is True and child_failure == "UNKNOWN"
                and time.monotonic() < deadline)
            if not complete:
                reason = reason or "INCOMPLETE_CHILD_TERMINAL_OR_COMMON_DEADLINE"
            terminal = dict(schema=SCHEMA + ".supervisor_terminal", complete=complete,
                launch_id=launch_id, ledger_id=launch_id + ":supervisor", parent_ledger_id=None,
                source_runtime_pin_evidence=pin_evidence,
                actual_runtime_import_inventory=terminal_child_file('actual_runtime_import_inventory.json'),
                child_pid=child.pid if child is not None else "UNKNOWN_NOT_LAUNCHED",
                exit_code=exit_code, termination_reason=reason, supervisor_error=error_receipt,
                elapsed_seconds=time.monotonic()-started, started_monotonic=started, deadline_monotonic=deadline,
                sampled_caps=dict(gauges), process_identity_ledger=list(owned.values()),
                process_snapshots=process_snapshots, supervisor_IO=dict(io), kill_actions=kills,
                latest_child_snapshot=latest_child, child_failure=child_failure,
                child_result=child_result if complete else dict(status="UNCOMMITTED_OR_INCOMPLETE", snapshot=child_result),
                measurement_scope=dict(RSS="Sum of simultaneously sampled supervisor + its bound child/observed descendants; never sum individual peak RSS",
                    disk="Aggregate regular file lengths below exclusive output, including raw streams; sampled every5s plus boundaries; allocated physical disk UNKNOWN",
                    GPU="Child torch CUDA allocator allocated and reserved high-water marks, no total-device or descendant allocator claim",
                    startup_RSS="UNKNOWN before sampling_started_monotonic; wall includes all bootstrap/import/hash work",
                    post_last_snapshot_work="UNKNOWN if child killed or measurement interrupted",
                    terminal_after_cap="Only identity-checked kills, wait and partial metadata collection; no work grace or renewed deadline"),
                scientific_scope="RESOURCE_ONLY_NO_HELD_TRUTH_OR_EFFICACY",
                truth_access_started=(out / "study" / "truth_access_started.json").exists(),
                truth_consumed=(True if (out / "study" / "truth_sealed.json").exists() else
                    ("UNKNOWN_AFTER_ACCESS_STARTED" if (out / "study" / "truth_access_started.json").exists() else False)))
            try:
                final_record = record if record is not None else out / "supervisor_terminal.json"
                complete, final_reason, final_admission = _commit_terminal_record(
                    final_record, terminal, deadline=deadline,
                    max_output_bytes=plan["max_output_bytes"], output_bytes=scan_output,
                    io=io)
                if not complete:
                    reason = reason or final_reason
                if not complete and not (out / "FAILED.json").exists():
                    _write(out / "FAILED.json", dict(complete=False, origin="supervisor", termination_reason=reason,
                        latest_child_snapshot=latest_child, supervisor_error=error_receipt,
                        actual_work_after_last_child_snapshot="UNKNOWN"), io=io)
                emit("HONLY_SUPERVISOR_TERMINAL", complete=complete, exit_code=exit_code,
                    termination_reason=reason, sampled_caps=dict(gauges),
                    terminal_admission=final_admission)
            except BaseException as error:
                reason = reason or "SUPERVISOR_TERMINAL_PERSISTENCE_FAILURE"
                print("Terminal persistence failure: " + repr(error), file=sys.stderr, flush=True)
    if args.validate_plan_only:
        return 1 if reason is not None else 0
    return 0 if reason is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
