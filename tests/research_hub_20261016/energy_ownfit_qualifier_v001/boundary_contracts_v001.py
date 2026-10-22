"""NEW terminal/lease behavior only; no scientific imports or fitting."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path("C:/Users/fsy/Desktop/VirtualST_Methods")
PROFILE = ROOT / "tools/research_hub_20261016/profile_energy_ownfit_local_v001.py"
SUPERVISOR = ROOT / "tools/research_hub_20261016/supervise_energy_ownfit_local_v001.py"
OUT = ROOT / "work/research_hub_20261016/hub026_qualifier_boundaries_v001"
CHANGED = False


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid

    def is_running(self):
        return not CHANGED

    def create_time(self):
        return 42.0

    def status(self):
        return "running"

    def memory_info(self):
        return SimpleNamespace(rss=4096)


FAKE_PSUTIL = SimpleNamespace(Process=FakeProcess, STATUS_ZOMBIE="zombie")


def context(profile, out):
    ctx = profile.Context(ROOT, out, time.monotonic(), time.monotonic() + 20, "fake-test-only")
    ctx.supervisor_pid = os.getppid()
    ctx.supervisor_create_time = 42.0
    ctx.plan = {"monitor": {"sample_interval_seconds": .01, "progress_interval_seconds": 20.},
                "max_gpu_allocator_bytes": 4294967296, "device": "cuda:0"}
    ctx.bind_supervisor(FAKE_PSUTIL)
    return ctx


def opaque_worker():
    global CHANGED
    ctx = context(module(PROFILE, "lease_worker_profile"), OUT / "opaque_parent_loss")
    ctx.start_monitor(FAKE_PSUTIL)
    CHANGED = True
    time.sleep(10)  # Model-free opaque stand-in: monitor must terminate this process.
    raise AssertionError("Lost supervision allowed opaque work to continue")


def main():
    global CHANGED
    OUT.mkdir(exist_ok=False)
    supervisor = module(SUPERVISOR, "terminal_contract_supervisor")
    profile = module(PROFILE, "lease_contract_profile")
    results = []
    for name in ["success", "write_crosses_deadline", "projected_disk_reject", "postwrite_disk_reject"]:
        directory = OUT / name
        directory.mkdir()
        clock = SimpleNamespace(value=1.0)
        terminal = {"complete": True, "termination_reason": None, "elapsed_seconds": 0.0}

        def scan():
            return sum(f.stat().st_size for f in directory.iterdir() if f.is_file())

        def writer(path, value, **kwargs):
            supervisor._write(path, value, **kwargs)
            if value["complete"] and name == "write_crosses_deadline":
                clock.value = 20.0
            if value["complete"] and name == "postwrite_disk_reject":
                (directory / "concurrent_tail.bin").write_bytes(b"0" * 20000)

        limit = 50 if name == "projected_disk_reject" else 8000 if name == "postwrite_disk_reject" else 1048576
        complete, reason, admission = supervisor._commit_terminal_record(
            directory / "terminal.json", terminal, deadline=10.0,
            max_output_bytes=limit, output_bytes=scan, clock=lambda: clock.value,
            writer=writer, tail_reserve_bytes=0 if name != "success" else 16384)
        saved = json.loads((directory / "terminal.json").read_bytes())
        assert complete is (name == "success") and saved["complete"] is complete
        if name in {"write_crosses_deadline", "postwrite_disk_reject"}:
            assert (directory / "terminal.uncommitted.json").exists()
        if name == "write_crosses_deadline":
            assert "POST_WRITE_COMMON_DEADLINE" in reason
        if name == "projected_disk_reject":
            assert "PROJECTED_DISK_CAP" in reason
        if name == "postwrite_disk_reject":
            assert "POST_WRITE_DISK_CAP" in reason
        results.append({"contract": name, "PASS": True, "complete": complete, "reason": reason,
                        "postwrite_admission": admission})
    directory = OUT / "boundary_parent_loss"
    directory.mkdir()
    ctx = context(profile, directory)
    ctx.guard()
    CHANGED = True
    try:
        ctx.guard()
    except ValueError as error:
        assert "LEASE_LOST" in str(error)
    else:
        raise AssertionError("Boundary did not reject a lost supervisor")
    CHANGED = False
    results.append({"contract": "continuous_boundary_parent_lease", "PASS": True})
    (OUT / "opaque_parent_loss").mkdir()
    started = time.monotonic()
    with (OUT / "opaque_worker.stdout.txt").open("xb") as stdout, (OUT / "opaque_worker.stderr.txt").open("xb") as stderr:
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", __file__, "--opaque-worker"],
                                stdout=stdout, stderr=stderr, timeout=3,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    elapsed = time.monotonic() - started
    failure = json.loads((OUT / "opaque_parent_loss/child_monitor_failure.json").read_bytes())
    assert result.returncode == 98 and elapsed < 3 and "LEASE_LOST" in failure["message"]
    results.append({"contract": "lost_parent_terminates_opaque_model_free_child", "PASS": True,
                    "exit_code": result.returncode, "elapsed_seconds": elapsed})
    assert not any(x.split(".")[0] in {"torch", "torchvision", "numpy", "PIL", "timm", "virtualst"} for x in sys.modules)
    pins = []
    for file in [PROFILE, SUPERVISOR, Path(__file__)]:
        raw = file.read_bytes()
        pins.append({"path": str(file), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    report = {"schema": "virtualst.ownfit_qualifier.boundary_regressions.v001", "results": results,
              "source_pins": pins, "scientific_imports": 0, "data_weight_reads": 0,
              "real_fits": 0, "model_free_test_child_invocations": 1}
    (OUT / "receipt.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({"new_boundary_contracts_PASS": len(results), "real_fits": 0, "receipt": str(OUT / "receipt.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--opaque-worker", action="store_true")
    if parser.parse_args().opaque_worker:
        opaque_worker()
    else:
        main()
