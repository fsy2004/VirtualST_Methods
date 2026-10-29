"""Exclusive E0 child launcher: create-time-bound owned tree, sampled caps.

No research imports on import. Run only against a collectively frozen source
union. Sampling bounds are not continuous OS memory quotas. Failures persist.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
import stat
import subprocess
import sys
import time
import traceback
import uuid

GIB = 1024**3
CAPS = {"invented": (3600, 8*GIB), "qualification": (3600, 512*1024**2),
        "study": (72*3600, 8*GIB), "pilot": (12*3600, 8*GIB)}
GPU_CAP = int(6.5*GIB)


def write_json(path, value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    with Path(path).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path, cap=16*1024**2):
    # A live telemetry reader must allow the writer's atomic rename/delete.
    # Python's ordinary Windows open does not request FILE_SHARE_DELETE.
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        create = kernel.CreateFileW
        create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        create.restype = wintypes.HANDLE
        deadline = time.monotonic()+1.
        while True:
            handle = create(str(Path(path)), 0x80000000, 0x1|0x2|0x4, None, 3, 0x80, None)
            if handle != ctypes.c_void_p(-1).value:
                break
            code = ctypes.get_last_error()
            if code not in (5,32,33) or time.monotonic()>=deadline:
                raise ctypes.WinError(code)
            time.sleep(.005)
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY|os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(handle)
            raise
        stream = os.fdopen(fd, "rb")
    else:
        stream = Path(path).open("rb")
    with stream:
        raw = stream.read(cap+1)
    if len(raw) > cap:
        raise ValueError("metadata byte cap")
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate metadata key")
            result[k] = v
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def inside(root, relative):
    if Path(relative).is_absolute():
        raise ValueError("repository-relative path required")
    path = (root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path outside repository")
    return path


def source_pins(root, union):
    pins = {}
    for name, record in union["sources"].items():
        path = inside(root, name)
        if path.suffix != ".py":
            raise ValueError("source union admits Python source only, never materials")
        raw = path.read_bytes()
        if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("source union changed: " + name)
        pins[str(path)] = record["sha256"]
    if not pins:
        raise ValueError("empty source union")
    for name in ("tools/research_hub_20261016/supervise_native_e0.py", "tools/research_hub_20261016/qualify_native_e0.py"):
        if str(inside(root, name)) not in pins:
            raise ValueError("launcher missing from explicit frozen union")
    return pins


def output_bytes(root):
    """Sample owned output lengths; tolerate only declared publication races.

    A UUID temporary can vanish after enumeration when its writer atomically
    publishes it. Immutable artifacts disappearing remain an integrity error.
    A final scan after child exit still admits the actual complete file set.
    """
    root=Path(root)
    def transient(path):
        relative=path.relative_to(root)
        return (bool(re.fullmatch(r'.+\.(?:json|pt)\.[0-9a-f]{32}\.(?:tmp|partial)',path.name))
                or bool(relative.parts and relative.parts[0] in ('invented_joint_scratch','contextual_scratch')))
    total = 0
    pending=[root]
    while pending:
        directory=pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    path=Path(entry.path)
                    try:
                        info=entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        if transient(path):
                            continue
                        raise
                    if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
                        raise ValueError("output aliases forbidden")
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode):
                        total+=info.st_size
                    else:
                        raise ValueError("nonregular output member forbidden")
        except FileNotFoundError:
            if not transient(directory):
                raise
    return total


def gpu_total(device=0):
    # Windows WDDM often lacks process memory. Total device usage is deliberately
    # conservative, includes unrelated allocations, and is labeled separately.
    reply = subprocess.run(["nvidia-smi", f"--id={device}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    return int(reply.stdout.strip())*1024**2


def supervise(*, repository_root, config_path, output, mode):
    started = time.monotonic()
    seconds, disk_cap = CAPS[mode]
    deadline = started + seconds
    root, output = Path(repository_root).resolve(strict=True), Path(output).absolute()
    if not output.resolve().is_relative_to(root) or output.exists():
        raise ValueError("exclusive new repository output required")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 16*GIB:
        raise ValueError("minimum16GiB free required")
    output.mkdir(exist_ok=False)
    import psutil
    own = psutil.Process()
    launch = dict(schema="virtualst.native_e0.supervisor_active.v1", launch_id=uuid.uuid4().hex,
                  supervisor_pid=own.pid, supervisor_create_time=own.create_time(), mode=mode,
                  run_root=str(output), caps=dict(wall_seconds=seconds, output_bytes=disk_cap,
                  aggregate_RSS_bytes=10*GIB, gpu_bytes=GPU_CAP), started_unix=time.time())
    owned = {(own.pid, own.create_time()): dict(pid=own.pid, create_time=own.create_time(), kind="supervisor")}
    child, error, status = None, None, "FAILED"
    child_result_sha256 = None
    samples, peak_rss, peak_disk, peak_gpu = 0, 0, 0, 0
    kills, failures = [], []
    fit_phase, fit_started = None, None

    def alive(key):
        try:
            process = psutil.Process(key[0])
            return process if process.create_time() == key[1] else None
        except psutil.NoSuchProcess:
            return None

    def discover():
        # Traverse only previously bound owned processes, including descendants
        # that survived a parent's exit. Never enumerate all system processes.
        for key, row in list(owned.items()):
            if row["kind"] == "supervisor":
                continue
            process = alive(key)
            if process is None:
                continue
            try:
                for descendant in process.children(recursive=True):
                    k = (descendant.pid, descendant.create_time())
                    owned.setdefault(k, dict(pid=k[0], create_time=k[1], kind="observed_descendant", ancestor=list(key)))
            except psutil.NoSuchProcess:
                continue

    def terminate():
        discover()
        # Creation identity is checked immediately before every kill.
        for key, row in reversed(list(owned.items())):
            if row["kind"] == "supervisor":
                continue
            process = alive(key)
            if process is not None:
                try:
                    process.kill()
                    kills.append(dict(pid=key[0], create_time=key[1], action="kill"))
                except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                    failures.append(dict(pid=key[0], action="kill", error=type(exc).__name__))
        if child is not None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                failures.append(dict(action="wait", error="child_still_running"))

    try:
        config = read_json(config_path)
        if config.get("schema") != "virtualst.native_e0.launch.v1":
            raise ValueError("unknown E0 launch config")
        union = read_json(inside(root, config["source_union"]))
        pins = source_pins(root, union)
        executable = Path(union["runtime"]["executable"]).resolve(strict=True)
        if executable != Path(sys.executable).resolve():
            raise ValueError("supervisor must use frozen Python runtime")
        write_json(output/"launch_config.json", config)
        write_json(output/"source_pins.json", pins)
        launch["config_sha256"] = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        baseline_gpu = gpu_total(config.get("gpu_device_index", 0))
        launch["device_total_baseline_bytes"] = baseline_gpu
        if baseline_gpu > GPU_CAP:
            raise MemoryError("conservative device-total GPU bound before child")
        if time.monotonic() >= deadline:
            raise TimeoutError("bootstrap wall cap")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NATIVE_E0_SUPERVISOR=str(output/"supervisor_active.json"))
        with (output/"child.log").open("xb") as log, (output/"samples.jsonl").open("xb") as sample_file:
            entry=("tools/research_hub_20261016/native_increment_pilot.py" if mode=="pilot"
                   else "tools/research_hub_20261016/qualify_native_e0.py")
            if str(inside(root,entry)) not in pins:
                raise ValueError("fixed mode entrypoint missing from source union")
            command = [str(executable), "-B", str(inside(root, entry)),
                       "--repo", str(root), "--config", str(output/"launch_config.json"), "--run-root", str(output), "--mode", mode]
            child = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            process = psutil.Process(child.pid)
            key = (process.pid, process.create_time())
            owned[key] = dict(pid=key[0], create_time=key[1], kind="launched_child")
            launch.update(child_pid=key[0], child_create_time=key[1])
            write_json(output/"supervisor_active.json", launch)
            while True:
                discover()
                rss = 0
                for k in list(owned):
                    p = alive(k)
                    if p is not None:
                        try:
                            rss += p.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                disk = output_bytes(output)
                total_gpu = gpu_total(config.get("gpu_device_index", 0))
                peak_rss, peak_disk, peak_gpu = max(peak_rss, rss), max(peak_disk, disk), max(peak_gpu, total_gpu)
                samples += 1
                sample = dict(elapsed=time.monotonic()-started, aggregate_RSS_bytes=rss, output_bytes=disk,
                              device_total_GPU_bytes=total_gpu, processes=len(owned))
                sample_file.write((json.dumps(sample)+"\n").encode())
                sample_file.flush()
                state_directory="pilot" if mode=="pilot" else "study"
                if mode in ("study","pilot") and (output/state_directory/"state.json").exists():
                    phase = read_json(output/state_directory/"state.json").get("phase", "")
                    if phase.startswith("fit/"):
                        if phase != fit_phase:
                            fit_phase, fit_started = phase, time.monotonic()
                        if time.monotonic()-fit_started > 21600:
                            raise TimeoutError("sampled complete per-fit6h cap")
                    else:
                        fit_phase, fit_started = None, None
                telemetry = output/"allocator.json"
                if telemetry.exists():
                    allocator = read_json(telemetry)
                    if allocator.get("launch_id") != launch["launch_id"] or allocator.get("pid") != child.pid:
                        raise ValueError("allocator telemetry owner mismatch")
                    if max(allocator["peak_allocated_bytes"], allocator["peak_reserved_bytes"]) > GPU_CAP:
                        raise MemoryError("child-reported allocator GPU cap")
                if time.monotonic() >= deadline:
                    raise TimeoutError("common wall cap")
                if rss > 10*GIB or disk + 64*1024 > disk_cap or total_gpu > GPU_CAP:
                    raise MemoryError("sampled RSS/output/conservative device-total cap")
                if child.poll() is not None:
                    if child.returncode != 0:
                        raise RuntimeError("child failed exit="+str(child.returncode))
                    if any(alive(k) is not None for k, row in owned.items() if row["kind"] == "observed_descendant"):
                        raise RuntimeError("child exit left owned descendants")
                    receipt = read_json(output/"child_result.json")
                    if receipt.get("status") != "COMPLETE" or receipt.get("launch_id") != launch["launch_id"]:
                        raise ValueError("missing complete matching child result")
                    child_result_sha256 = hashlib.sha256((output/"child_result.json").read_bytes()).hexdigest()
                    source_pins(root, union)
                    status = "COMPLETE"
                    break
                time.sleep(.25)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        terminate()
    terminal = dict(schema="virtualst.native_e0.supervisor.v1", status=status, launch=launch,
        error=error, elapsed_seconds=time.monotonic()-started, samples=samples,
        peak_sampled_RSS_bytes=peak_rss, peak_sampled_output_bytes=peak_disk,
        peak_sampled_device_total_GPU_bytes=peak_gpu, owned_processes=list(owned.values()),
        child_result_sha256=child_result_sha256,
        kills=kills, kill_failures=failures,
        limitations=["sampled caps can overshoot between polls", "device total includes unrelated allocations",
                     "allocator peaks read from child at phase/commit boundaries and sampled child polling; no continuous allocator interception",
                     "unobserved short-lived/reparented descendants may evade discovery; no unrelated processes killed"])
    if status == "COMPLETE" and (time.monotonic() >= deadline or output_bytes(output)+len(json.dumps(terminal).encode())+16384 > disk_cap):
        terminal["status"] = status = "FAILED"
        terminal["terminal_admission_error"] = "wall/output cap at final receipt boundary"
    write_json(output/"supervisor_result.json", terminal)
    if status == "COMPLETE" and (time.monotonic() >= deadline or output_bytes(output) > disk_cap):
        # Preserve the original terminal file, but this independent marker wins.
        write_json(output/"terminal_failure.json", dict(status="FAILED", reason="post-terminal wall/output cap"))
        status = "FAILED"
    return 0 if status == "COMPLETE" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "config", "output"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--mode", choices=tuple(CAPS), required=True)
    args = parser.parse_args()
    return supervise(repository_root=args.repo, config_path=args.config, output=args.output, mode=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
