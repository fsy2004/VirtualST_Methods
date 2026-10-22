"""One prospective LOCAL resource-only own energy fit, export and H-only reload.

Importing this module loads only the Python standard library.  ROOT owns the
prospective plan and release.  Use --validate-plan-only for source/schema checks;
real work requires the matching NEW supervisor launch lease and common clock.
No truth callback, held assay, score, retry or budget extension exists here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
from email.parser import BytesParser
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import site
import stat
import sys
import threading
import time
import traceback


SCHEMA = "virtualst.energy_ownfit.local_qualification.plan.v002"
SOLE_REPO = Path("C:/Users/fsy/Desktop/VirtualST_Methods")
PROFILE = "tools/research_hub_20261016/profile_energy_ownfit_local_v002.py"
SUPERVISOR = "tools/research_hub_20261016/supervise_energy_ownfit_local_v002.py"
B_IDS = ("B1", "C1", "D1")
C_IDS = ("A1",)
IDS = B_IDS + C_IDS
SUPPORTS = {"B1": 295, "C1": 177, "D1": 309, "A1": 348}
ASSAY_ROOT = "work/research_hub_20261016/native_response_optimized_local_actual_v001/run01/original_assays"
CAPS = {"total_seconds": 1200, "max_process_RSS_bytes": 3758096384,
        "max_gpu_allocator_bytes": 4294967296, "max_output_bytes": 8589934592}
MODEL = dict(panel_size=128, rank=2, morphotypes=3, fixed_channels=4,
    learned_channels=4, width=16, inventory_steps=2, axis_steps=1, warm_steps=1,
    initializer_steps=1, joint_steps=1, seed=41, axis_ridge=.1, radius=1.6,
    learning_rate=.001, frame_learning_rate=.001, operator_learning_rate=.001,
    weight_decay=0., pcg_iterations=100, pcg_rtol=1e-8, pcg_atol=1e-10)
LIMIT_KEYS = {"row_block", "gene_block", "max_supports", "max_genes", "max_edges",
    "max_candidates", "max_view_bytes", "max_array_bytes", "max_artifact_bytes",
    "max_store_bytes", "max_assay_leaf_cache_bytes"}
FIELD_CONFIG = dict(atlas_steps=1, atlas_frame_learning_rate=.01,
    atlas_chart_learning_rate=.01, axis_ridge=.1, chart_ridge=.01, chart_seed_scale=.1)
TENSOR = dict(max_resident_bytes=3758096384, max_operations=1000000000,
    external_reserved_bytes=536870912, tau=1., metric_rtol=1e-10,
    tangent_rtol=1e-10, stationary_atol=1e-12, stationary_rtol=1e-10)
ENERGY = dict(max_extra_bytes=268435456, max_cases=3)
PACKAGES = ("torch", "torchvision", "numpy", "PIL", "psutil", "timm")
MAX_JSON = 16 * 1024**2


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def plain_path(path, *, present=False):
    """Check lexical ancestors before resolving, including Windows junctions."""
    path = Path(path).absolute()
    for candidate in (path, *path.parents):
        if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()):
            raise ValueError("Symlink/junction path prohibited: " + str(candidate))
    resolved = path.resolve(strict=present)
    if resolved != path:
        # Case normalization alone is harmless on Windows; path equality uses it.
        raise ValueError("Noncanonical path alias prohibited")
    return resolved


def repo_path(repo, value, *, present=False):
    if type(value) is not str or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError("Repository-relative path required")
    path = plain_path(repo / value, present=present)
    if not path.is_relative_to(repo):
        raise ValueError("Repository path escape")
    return path


def read_json(path, *, io=None):
    path = plain_path(path, present=True)
    if not path.is_file() or path.stat().st_size > MAX_JSON:
        raise ValueError("Bounded regular JSON required")
    raw = path.read_bytes()
    if io is not None:
        io["metadata_read_bytes"] += len(raw)
        io["metadata_read_returns"] += 1
    return strict_json(raw), raw


def pin_shape(pin):
    if (type(pin) is not dict or set(pin) != {"path", "bytes", "sha256"}
            or type(pin["path"]) is not str or type(pin["bytes"]) is not int
            or pin["bytes"] < 1 or type(pin["sha256"]) is not str
            or len(pin["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in pin["sha256"])):
        raise ValueError("Exact path/positive bytes/lowercase SHA256 pin required")


def signature(path):
    value = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(value.st_mode):
        raise ValueError("Regular pinned file required")
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def pinned(repo, pin, *, guard=lambda: None, io=None, python_root=None):
    pin_shape(pin)
    rawpath = Path(pin["path"])
    if rawpath.is_absolute():
        path = plain_path(rawpath, present=True)
        roots = python_root if isinstance(python_root, tuple) else (python_root,)
        if not any(root is not None and path.is_relative_to(root) for root in roots):
            raise ValueError("Absolute runtime identity pin outside declared Python installation")
    else:
        path = repo_path(repo, pin["path"], present=True)
    before = signature(path)
    if before[2] != pin["bytes"]:
        raise ValueError("Pinned byte length changed: " + pin["path"])
    if io is not None:
        io["raw_pin_hash_attempts"] += 1
    digest = hashlib.sha256()
    amount = 0
    try:
        with path.open("rb") as stream:
            while True:
                guard()
                block = stream.read(1024 * 1024)
                if not block:
                    break
                amount += len(block)
                digest.update(block)
                if io is not None:
                    io["raw_pin_hash_read_bytes"] += len(block)
        guard()
        if (signature(path) != before or amount != pin["bytes"]
                or digest.hexdigest() != pin["sha256"]):
            raise ValueError("Pinned raw source/identity changed: " + pin["path"])
    except BaseException:
        if io is not None:
            io["raw_pin_hash_failures"] += 1
        raise
    if io is not None:
        io["raw_pin_hash_returns"] += 1
    return path


def _pin_list(value, name):
    if type(value) is not list or not value:
        raise ValueError("Nonempty " + name + " required")
    for pin in value:
        pin_shape(pin)
    if len({pin["path"] for pin in value}) != len(value):
        raise ValueError("Unique paths in " + name + " required")
    return value


def validate_plan(repo, plan_path, output, *, guard=lambda: None, io=None):
    """Pure JSON/path/raw-source validator; no project/runtime imports or writes.

    Deliberately does not open input_manifest, original data, converted numeric
    members or weights. Runtime-source metadata pins may include the frozen
    interpreter executable, under its declared installation subtree only.
    """
    guard()
    repo = plain_path(repo, present=True)
    if repo != SOLE_REPO.resolve(strict=True):
        raise ValueError("Sole repository mismatch")
    plan_path = plain_path(plan_path, present=True)
    if not plan_path.is_relative_to(repo):
        raise ValueError("Prospective plan must be in the sole repository")
    plan, raw = read_json(plan_path, io=io)
    if type(plan) is not dict or plan.get("schema") != SCHEMA:
        raise ValueError("NEW ownfit prospective plan schema required")
    if type(plan.get("qualification_id")) is not str or not plan["qualification_id"]:
        raise ValueError("Stable qualification_id required")
    for key, value in CAPS.items():
        if type(plan.get(key)) not in (int, float) or isinstance(plan.get(key), bool) or plan[key] != value:
            raise ValueError("Exact prospective cap required: " + key)
    expected_out = repo_path(repo, plan["output_directory"])
    out = plain_path(output)
    allowed = repo / "work/research_hub_20261016"
    if out != expected_out or out == allowed or not out.is_relative_to(allowed):
        raise ValueError("Exact NEW qualification output under work/research_hub_20261016 required")
    relative = out.relative_to(allowed)
    if not relative.parts or relative.parts[0].startswith(("native_response_optimized_local_actual", "native_response_optimized_assay")):
        raise ValueError("Historical output ancestors are read-only")
    monitor = plan["monitor"]
    if (type(monitor) is not dict or set(monitor) != {"sample_interval_seconds", "disk_scan_interval_seconds", "progress_interval_seconds"}
            or monitor != dict(sample_interval_seconds=.2, disk_scan_interval_seconds=5., progress_interval_seconds=20.)):
        raise ValueError("Frozen .2s sample/5s disk-scan/20s progress intervals required")
    if plan.get("device") != "cuda:0":
        raise ValueError("Frozen indexed CUDA device required; no fallback")
    python = plan["python"]
    if (type(python) is not dict or set(python) != {"executable", "version", "implementation"}
            or python["version"] != [3, 12, 5] or python["implementation"] != "CPython"
            or not Path(python["executable"]).is_absolute()):
        raise ValueError("Exact CPython 3.12.5 executable identity required")
    python_path = plain_path(python["executable"], present=True)
    if not python_path.is_file():
        raise ValueError("Frozen Python executable absent")
    pyroot = python_path.parent
    sources = _pin_list(plan["source_pins"], "source_pins")
    if len(sources) != 39 or any(not p["path"].startswith("src/virtualst/") or not p["path"].endswith(".py") for p in sources):
        raise ValueError("Exact 39-source native closure required")
    scripts = _pin_list(plan["execution_scripts"], "execution_scripts")
    if {p["path"] for p in scripts} != {PROFILE, SUPERVISOR}:
        raise ValueError("Both exact NEW execution programs required")
    external = _pin_list(plan["external_source_pins"], "external_source_pins")
    ref = plan["base_reference"]
    if type(ref) is not dict or ref.get("schema") != "virtualst.he_st_tokens.base_reference.v001":
        raise ValueError("Exact retained base_reference required")
    required_external = {"src/virtualst/native_response_optimized_v001/adapters.py",
        "src/virtualst/he_st_tokens_v001/loader.py", "src/virtualst/he_st_tokens_v001/__init__.py",
        ref["runtime_path"] + "/timm/models/vision_transformer.py", ref["license_path"]}
    if required_external != {p["path"] for p in external}:
        raise ValueError("Adapter/loader/namespace/vision/license source closure incomplete")
    weight = plan["weight_pin"]
    pin_shape(weight)
    if weight != dict(path=ref["weight_path"], bytes=ref["weight_bytes"], sha256=ref["weight_sha256"]):
        raise ValueError("Weight pin and base reference differ")
    repo_path(repo, weight["path"], present=True)  # metadata only in pure validation
    bypath = {p["path"]: p for p in external}
    if (bypath[ref["license_path"]]["sha256"] != ref["license_sha256"]
            or bypath[ref["runtime_path"] + "/timm/models/vision_transformer.py"]["sha256"] != ref["vision_transformer_sha256"]):
        raise ValueError("External source pins and base_reference differ")
    runtime = plan["runtime"]
    if type(runtime) is not dict or not {"packages", "torch_cuda", "isolated_timm_root"} <= set(runtime):
        raise ValueError("Frozen runtime metadata/origin closure required")
    isolated = repo_path(repo, runtime["isolated_timm_root"], present=True)
    if runtime["isolated_timm_root"] != ref["runtime_path"] or not isolated.is_dir():
        raise ValueError("Exact isolated timm directory required")
    if type(runtime["torch_cuda"]) is not str or not runtime["torch_cuda"]:
        raise ValueError("Frozen CUDA build version required")
    if type(runtime["packages"]) is not dict or set(runtime["packages"]) != set(PACKAGES):
        raise ValueError("Six exact package metadata/origin records required")
    for name in PACKAGES:
        row = runtime["packages"][name]
        if type(row) is not dict or not {"version", "origin"} <= set(row) or type(row["version"]) is not str or not row["version"]:
            raise ValueError("Version/origin required for " + name)
        origin = plain_path(row["origin"], present=True)
        if not Path(row["origin"]).is_absolute() or not origin.is_file() or not origin.is_relative_to(isolated if name == "timm" else pyroot):
            raise ValueError("Package origin outside frozen install: " + name)
    runtime_pins = _pin_list(plan["runtime_metadata_pins"], "runtime_metadata_pins")
    declared_user_site = plain_path(runtime["declared_user_site"], present=True)
    if (not Path(runtime["declared_user_site"]).is_absolute()
            or declared_user_site != plain_path(site.getusersitepackages(), present=True)
            or runtime.get("dependency_binding_policy") != "EXPLICIT_APPEND_WITH_AUTOMATIC_USER_SITE_DISABLED"):
        raise ValueError("Exact declared existing user dependency root/policy required")
    dependencies = runtime.get("dependencies")
    if (type(dependencies) is not dict
            or not {"typing_extensions", "filelock", "fsspec"} <= set(dependencies)):
        raise ValueError("Complete declared existing dependency origins required")
    frozen_runtime_paths = {
        plain_path(Path(p["path"]) if Path(p["path"]).is_absolute() else repo / p["path"], present=True)
        for p in runtime_pins}
    for name, row in dependencies.items():
        if (not name.isidentifier() or type(row) is not dict
                or not {"origin", "distribution", "version"} <= set(row)
                or not all(type(row[key]) is str and row[key] for key in ("origin", "distribution", "version"))):
            raise ValueError("Closed top-level dependency name/version/origin required")
        origin = plain_path(row["origin"], present=True)
        if (not origin.is_file() or origin not in frozen_runtime_paths
                or not any(origin.is_relative_to(root) for root in (pyroot, declared_user_site, isolated))):
            raise ValueError("Dependency entry source must have a frozen declared-root pin")
    if str(python_path).casefold() not in {str(Path(p["path"])).casefold() for p in runtime_pins if Path(p["path"]).is_absolute()}:
        raise ValueError("Runtime metadata pins must include the interpreter")
    for pin in runtime_pins:
        identity_path = Path(pin["path"])
        if identity_path.is_absolute():
            admitted = plain_path(identity_path, present=True)
            if (not any(admitted.is_relative_to(root) for root in (pyroot, declared_user_site)) or (admitted != python_path
                    and identity_path.suffix != ".py" and identity_path.name != "METADATA")):
                raise ValueError("Runtime identity pins admit only interpreter/source/METADATA")
        else:
            admitted = repo_path(repo, pin["path"], present=True)
            if (not admitted.is_relative_to(isolated) or
                    (identity_path.suffix != ".py" and identity_path.name != "METADATA")):
                raise ValueError("Relative runtime identity pins must be isolated timm source/METADATA")
    if plan.get("B_case_ids") != list(B_IDS) or plan.get("C_case_ids") != list(C_IDS) or plan.get("held_case_ids") != []:
        raise ValueError("Exact B1/C1/D1 B, A1 C and empty held roster required")
    if plan.get("original_support_counts") != SUPPORTS or sum(SUPPORTS.values()) != 1129:
        raise ValueError("Full 1129 original supports required")
    if plan.get("model_config") != MODEL:
        raise ValueError("Original finite fit rates/seed/PCG with one warm/axis/init/joint required")
    limits = plan["limits"]
    if type(limits) is not dict or set(limits) != LIMIT_KEYS or any(type(v) is not int or v < 1 for v in limits.values()) or limits["max_assay_leaf_cache_bytes"] > 8388608:
        raise ValueError("All original positive execution limits required")
    fs = plan["field_spec"]
    if (type(fs) is not dict or set(fs) != {"gene_count", "global_dim", "local_dim", "morphotypes", "channels", "beta", "max_array_bytes"}
            or fs != dict(gene_count=128, global_dim=4, local_dim=2, morphotypes=3, channels=8, beta=1., max_array_bytes=limits["max_array_bytes"])):
        raise ValueError("Frozen G128/D4/K2/C3/m8 FieldSpec required")
    if plan.get("field_config") != FIELD_CONFIG or plan.get("tensor_config") != TENSOR or plan.get("energy_config") != ENERGY:
        raise ValueError("Exact prospective field/tensor/energy configurations required")
    prediction = plan["prediction"]
    if type(prediction) is not dict or set(prediction) != {"case_id", "requested_gene_indices"} or prediction["case_id"] != "A1":
        raise ValueError("A1 H-only deployment request required")
    indices = prediction["requested_gene_indices"]
    if (type(indices) is not list or not indices or len(indices) >= 128
            or any(type(i) is not int or not 0 <= i < 128 for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Prespecified unique proper output gene-index subset required")
    pin_shape(plan["input_manifest"])
    repo_path(repo, plan["input_manifest"]["path"], present=True)
    converted = plan["converted_assays"]
    if type(converted) is not dict or set(converted) != set(IDS):
        raise ValueError("Only B+C converted original assays admitted")
    for cid in IDS:
        row = converted[cid]
        if type(row) is not dict or not {"directory", "identity", "source_manifest_pin", "members"} <= set(row):
            raise ValueError("Converted-ancestor identity record required; descriptive metadata permitted")
        directory = ASSAY_ROOT + "/" + cid
        if row["directory"] != directory or type(row["identity"]) is not str or len(row["identity"]) != 64:
            raise ValueError("Exact read-only original conversion ancestor required")
        repo_path(repo, directory, present=True)
        pin_shape(row["source_manifest_pin"])
        if row["source_manifest_pin"]["path"] != directory + "/assay.json":
            raise ValueError("Converted manifest path mismatch")
        members = _pin_list(row["members"], "converted members")
        if {p["path"] for p in members} != {directory + "/counts.npy", directory + "/observed.npy"}:
            raise ValueError("Exact converted counts/mask pins required")
        for pin in [row["source_manifest_pin"], *members]:
            repo_path(repo, pin["path"], present=True)  # do not open data here
    for rows in (sources, scripts, external):
        for pin in rows:
            pinned(repo, pin, guard=guard, io=io)
    metadata_versions = {}
    for pin in runtime_pins:
        identity_path = pinned(repo, pin, guard=guard, io=io, python_root=(pyroot, declared_user_site))
        if identity_path.name == "METADATA":
            metadata_raw = identity_path.read_bytes()
            if io is not None:
                io["metadata_read_bytes"] += len(metadata_raw)
                io["metadata_read_returns"] += 1
            headers = BytesParser().parsebytes(metadata_raw, headersonly=True)
            name, version = headers.get("Name"), headers.get("Version")
            if not name or not version:
                raise ValueError("Frozen distribution METADATA requires Name/Version")
            key = re.sub(r"[-_.]+", "-", name).casefold()
            if key in metadata_versions and metadata_versions[key] != version:
                raise ValueError("Ambiguous frozen distribution versions")
            metadata_versions[key] = version
    for row in dependencies.values():
        key = re.sub(r"[-_.]+", "-", row["distribution"]).casefold()
        if metadata_versions.get(key) != row["version"]:
            raise ValueError("Declared dependency version differs from frozen METADATA")
    guard()
    return plan, dict(path=str(plan_path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def is_gauge(key):
    return ("peak" in key.lower() or "resident" in key.lower() or "quota" in key.lower()
        or key.startswith(("max_", "assay_max_")))


class Context:
    def __init__(self, repo, out, started, deadline, launch_id):
        self.repo, self.out = repo, out
        self.started, self.deadline, self.launch_id = started, deadline, launch_id
        self.stage = "schema_and_raw_source_admission"
        self.native = None
        self.torch = None
        self.plan = None
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.violation = None
        self.supervisor_probe = None
        self.monitor_thread = None
        self.phases = []
        self.io = dict(metadata_read_bytes=0, metadata_read_returns=0,
            raw_pin_hash_attempts=0, raw_pin_hash_returns=0, raw_pin_hash_failures=0,
            raw_pin_hash_read_bytes=0, metadata_write_bytes=0, metadata_write_returns=0)
        self.peaks = dict(child_RSS_sampled_peak_bytes="UNKNOWN", cuda_peak_allocated_bytes="UNKNOWN",
            cuda_peak_reserved_bytes="UNKNOWN", samples=0, sampling_failures=0)

    def emit(self, name, **fields):
        # fields update deliberately prevents the historical duplicate elapsed keyword bug.
        value = dict(phase=name, elapsed_seconds=time.monotonic() - self.started)
        value.update(fields)
        print(json.dumps(value, allow_nan=False), flush=True)

    def write(self, name, value, *, replace=False):
        if Path(name).name != name:
            raise ValueError("Flat owned metadata filename required")
        raw = encoded(value)
        target = self.out / name
        with self.lock:
            if replace:
                pending = self.out / (name + ".pending")
                with pending.open("wb") as stream:
                    stream.write(raw)
                    stream.flush()
                os.replace(pending, target)
            else:
                with target.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
            self.io["metadata_write_bytes"] += len(raw)
            self.io["metadata_write_returns"] += 1

    def counts(self):
        return {} if self.native is None else dict(self.native.counts)

    def resources(self):
        """Unique node IDs; snapshots include descendants without double summing."""
        root_id = self.launch_id + ":qualifier"
        nodes = [dict(ledger_id=root_id, parent_ledger_id=self.launch_id + ":supervisor", kind="qualifier_IO",
            counts=dict(self.io), coverage="Cumulative returned bytes and actual partial raw-hash reads")]
        if self.native is not None:
            native_id = self.launch_id + ":native"
            events = list(self.native.events)
            counts = dict(self.native.counts)
            nodes.append(dict(ledger_id=native_id, parent_ledger_id=root_id,
                kind="public_native_Ledger", counts=counts, events=events,
                unknown=list(self.native.unknown), gauges={k: v for k, v in counts.items() if is_gauge(k)},
                coverage=dict(events_through_index=len(events)-1, snapshot_monotonic=time.monotonic())))
            for index, event in enumerate(events):
                if type(event.get("loader")) is dict:
                    nodes.append(dict(ledger_id=native_id + ":loader:" + str(index),
                        parent_ledger_id=native_id, kind="retained_loader_details",
                        snapshot=event["loader"], coverage="Embedded exact retained_factory event; ancestor event reference only",
                        parent_event_index=index))
        return dict(nodes=nodes, additive_policy="Do not sum snapshots, gauges, ancestors or embedded descendant events",
            missing_opaque_work="UNKNOWN; native ledger unknown entries retained",
            latest_native_counts=self.counts())

    def check_supervisor(self):
        """Keep the identity-bound aggregate supervisor alive at every boundary."""
        if getattr(self, "supervisor_pid", None) is not None:
            if os.getppid() != self.supervisor_pid:
                raise ValueError("SUPERVISOR_PARENT_LEASE_LOST")
            if self.supervisor_probe is not None:
                self.supervisor_probe()

    def bind_supervisor(self, psutil):
        def probe():
            parent = psutil.Process(self.supervisor_pid)
            if (not parent.is_running() or parent.create_time() != self.supervisor_create_time
                    or parent.status() == psutil.STATUS_ZOMBIE):
                raise ValueError("SUPERVISOR_IDENTITY_OR_LIVENESS_LEASE_LOST")
        self.supervisor_probe = probe
        self.check_supervisor()

    def guard(self):
        self.check_supervisor()
        if self.violation is not None:
            raise RuntimeError("Sampled resource failure: " + self.violation)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Common supervisor-started end-to-end deadline")
        if self.torch is not None:
            allocated, reserved = self.capture_cuda_peaks()
            if max(allocated, reserved) > self.plan["max_gpu_allocator_bytes"]:
                raise MemoryError("Frozen child CUDA allocated/reserved allocator cap")

    def capture_cuda_peaks(self):
        allocated = self.torch.cuda.max_memory_allocated(self.plan["device"])
        reserved = self.torch.cuda.max_memory_reserved(self.plan["device"])
        self.peaks["cuda_peak_allocated_bytes"] = allocated
        self.peaks["cuda_peak_reserved_bytes"] = reserved
        return allocated, reserved

    def progress(self):
        return dict(schema=SCHEMA + ".progress", launch_id=self.launch_id,
            stage=self.stage, elapsed_seconds=time.monotonic()-self.started,
            deadline_monotonic=self.deadline, actual_work=self.resources(), sampled_child_gauges=dict(self.peaks),
            sampled_aggregate_caps="Supervisor owns aggregate process-tree RSS and output-disk samples",
            violation=self.violation, scientific_scope="RESOURCE_ONLY_NO_HELD_TRUTH_OR_EFFICACY")

    def start_monitor(self, psutil):
        if self.monitor_thread is not None:
            raise RuntimeError("One continuous child lease/resource monitor required")
        proc = psutil.Process(os.getpid())
        def monitor():
            last_progress = -math.inf
            while not self.stop.wait(self.plan["monitor"]["sample_interval_seconds"]):
                try:
                    self.check_supervisor()
                    if time.monotonic() >= self.deadline:
                        self.violation = "COMMON_DEADLINE"
                    rss = proc.memory_info().rss
                    self.peaks["child_RSS_sampled_peak_bytes"] = max(rss,
                        self.peaks["child_RSS_sampled_peak_bytes"] if type(self.peaks["child_RSS_sampled_peak_bytes"]) is int else 0)
                    if self.torch is not None:
                        for key, getter in (("cuda_peak_allocated_bytes", self.torch.cuda.max_memory_allocated),
                                            ("cuda_peak_reserved_bytes", self.torch.cuda.max_memory_reserved)):
                            value = getter(self.plan["device"])
                            self.peaks[key] = value
                            if value > self.plan["max_gpu_allocator_bytes"]:
                                self.violation = "CUDA_ALLOCATOR_CAP"
                    self.peaks["samples"] += 1
                    now = time.monotonic()
                    if now-last_progress >= self.plan["monitor"]["progress_interval_seconds"] or self.violation:
                        self.write("child_progress.json", self.progress(), replace=True)
                        self.emit("HEARTBEAT", stage=self.stage, counts=self.counts(), sampled_child_gauges=dict(self.peaks))
                        last_progress = now
                    if self.violation:
                        self.write("FAILED.json", dict(complete=False, failure_phase=self.stage,
                            error_type="MemoryError", reason=self.violation, snapshot=self.progress()))
                        # Administrative receipt only; do not let opaque work continue after a sampled GPU breach.
                        os._exit(97)
                except BaseException as error:
                    self.peaks["sampling_failures"] += 1
                    self.violation = "CHILD_MONITOR_COVERAGE_FAILURE:" + type(error).__name__
                    try:
                        self.write("child_monitor_failure.json", dict(complete=False, stage=self.stage,
                            error_type=type(error).__name__, message=str(error), elapsed_seconds=time.monotonic()-self.started))
                    finally:
                        os._exit(98)
        thread = threading.Thread(target=monitor, name="ownfit-child-measurement", daemon=True)
        self.monitor_thread = thread
        thread.start()
        return thread

    @contextmanager
    def measured(self, name):
        self.stage = name
        before, io_before = self.counts(), dict(self.io)
        entered = time.monotonic()
        self.emit("PHASE_ENTRY", stage=name)
        ok = False
        try:
            self.guard()
            yield
            self.guard()
            ok = True
        finally:
            after = self.counts()
            receipt = dict(stage=name, returned=ok, elapsed_seconds=time.monotonic()-entered,
                cumulative_elapsed_seconds=time.monotonic()-self.started,
                native_additive_delta={k: after.get(k, 0)-before.get(k, 0) for k in set(before)|set(after) if not is_gauge(k)},
                native_gauges_before={k: v for k, v in before.items() if is_gauge(k)},
                native_gauges_after={k: v for k, v in after.items() if is_gauge(k)},
                qualifier_IO_delta={k: self.io[k]-io_before[k] for k in self.io}, latest_native_counts=after)
            self.phases.append(receipt)
            self.write("child_phase_" + str(len(self.phases)).zfill(2) + ".json", receipt)
            self.emit("PHASE_RETURN" if ok else "PHASE_FAILED", stage=name)


def bind_declared_dependency_path(repo, runtime):
    """Admit existing dependency sources explicitly; never execute user .pth files."""
    if site.ENABLE_USER_SITE is not False or sys.flags.no_user_site != 1:
        raise RuntimeError("Automatic user site must remain disabled")
    user_root = plain_path(runtime["declared_user_site"], present=True)
    if user_root != plain_path(site.getusersitepackages(), present=True):
        raise RuntimeError("Declared user dependency root changed")
    if str(user_root) not in sys.path:
        sys.path.append(str(user_root))
    isolated = str(repo_path(repo, runtime["isolated_timm_root"], present=True))
    sys.path.insert(0, isolated)
    try:
        origins = {}
        for name, row in runtime["dependencies"].items():
            spec = importlib.util.find_spec(name)  # top-level resolution only, no scientific import
            if spec is None or spec.origin is None or plain_path(spec.origin, present=True) != plain_path(row["origin"], present=True):
                raise RuntimeError("Declared dependency origin unavailable/changed: " + name)
            origins[name] = str(plain_path(spec.origin, present=True))
        return origins
    finally:
        sys.path.remove(isolated)


def admit_runtime(ctx):
    plan = ctx.plan
    python = plan["python"]
    if (plain_path(sys.executable, present=True) != plain_path(python["executable"], present=True)
            or list(sys.version_info[:3]) != python["version"] or platform.python_implementation() != python["implementation"]):
        raise RuntimeError("Exact frozen Python312 interpreter required; no fallback")
    origins = bind_declared_dependency_path(ctx.repo, plan["runtime"])
    ctx.emit("DECLARED_EXISTING_DEPENDENCIES_BOUND", root=plan["runtime"]["declared_user_site"],
        origin_count=len(origins), automatic_user_site=site.ENABLE_USER_SITE,
        policy="Explicit path append; .pth not executed; exact expected origins, no fallback")
    # Establish parent liveness before opaque scientific imports, not after Torch.
    psutil = importlib.import_module("psutil")
    expected_psutil = plan["runtime"]["packages"]["psutil"]
    if (str(psutil.__version__) != expected_psutil["version"]
            or plain_path(psutil.__file__, present=True) != plain_path(expected_psutil["origin"], present=True)):
        raise RuntimeError("Frozen psutil version/origin mismatch")
    ctx.bind_supervisor(psutil)
    ctx.start_monitor(psutil)
    modules = {"psutil": psutil}
    for name in PACKAGES:
        if name == "psutil":
            continue
        ctx.guard()
        if name == "timm":
            isolated = str(repo_path(ctx.repo, plan["runtime"]["isolated_timm_root"], present=True))
            sys.path.insert(0, isolated)
            try:
                module = importlib.import_module(name)
            finally:
                sys.path.remove(isolated)
        else:
            module = importlib.import_module(name)
        expected = plan["runtime"]["packages"][name]
        if (str(getattr(module, "__version__", "")) != expected["version"]
                or plain_path(module.__file__, present=True) != plain_path(expected["origin"], present=True)):
            raise RuntimeError("Frozen package version/origin mismatch: " + name)
        modules[name] = module
    ctx.check_supervisor()
    for name, row in plan["runtime"]["dependencies"].items():
        loaded = sys.modules.get(name)
        if loaded is not None and plain_path(loaded.__file__, present=True) != plain_path(row["origin"], present=True):
            raise RuntimeError("Imported declared dependency origin changed: " + name)
    ctx.write("child_process_identity.json", dict(launch_id=ctx.launch_id, pid=os.getpid(),
        create_time=modules["psutil"].Process(os.getpid()).create_time(),
        supervisor_pid=ctx.supervisor_pid, supervisor_create_time=ctx.supervisor_create_time))
    torch = modules["torch"]
    if str(torch.version.cuda) != plan["runtime"]["torch_cuda"]:
        raise RuntimeError("Frozen torch CUDA build changed")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen CUDA unavailable; no CPU/device fallback")
    device = torch.device(plan["device"])
    torch.cuda.init()
    torch.cuda.set_device(device)
    torch.cuda.synchronize(device)
    # Reset once, before any factory/payload/model; never reset for fit/reload.
    torch.cuda.reset_peak_memory_stats(device)
    ctx.torch = torch
    ctx.guard()
    return modules


def input_specs(ctx):
    plan = ctx.plan
    path = pinned(ctx.repo, plan["input_manifest"], guard=ctx.guard, io=ctx.io)
    manifest, _ = read_json(path, io=ctx.io)
    if type(manifest) is not dict or type(manifest.get("cases")) is not list:
        raise ValueError("Original input manifest cases required")
    specs = {}
    for row in manifest["cases"]:
        # The full frozen manifest may include held cases. Never resolve/open their files.
        if row.get("case_id") not in IDS:
            continue
        cid = row["case_id"]
        if cid in specs:
            raise ValueError("Duplicate B+C case in original manifest")
        spec = {key: row[key] for key in ("case_id", "patient_id", "reported_patient_id", "source_id", "alias_ids")}
        for kind in ("image", "selection", "counts"):
            pin = row["files"][kind]
            pin_shape(pin)
            spec[kind] = dict(pin, path=str(repo_path(ctx.repo, pin["path"], present=True)))
        specs[cid] = spec
    if set(specs) != set(IDS):
        raise ValueError("Exact B+C original input roster absent")
    return specs


def checked_assay(ctx, cid, specs, limits, ledger, DirectoryAssay):
    frozen = ctx.plan["converted_assays"][cid]
    path = pinned(ctx.repo, frozen["source_manifest_pin"], guard=ctx.guard, io=ctx.io)
    meta, _ = read_json(path, io=ctx.io)
    if meta.get("identity") != frozen["identity"]:
        raise ValueError("Converted assay identity differs from prospective freeze")
    for kind in ("image", "selection", "counts"):
        ancestor = meta["provenance"][kind]
        expected = specs[cid][kind]
        if ancestor["bytes"] != expected["bytes"] or ancestor["sha256"] != expected["sha256"]:
            raise ValueError("Original raw ancestor and input manifest disagree")
        # Paths may be distinct immutable aliases; DirectoryAssay authenticates its own raw path.
        plain_path(ancestor["path"], present=True)
    for pin in frozen["members"]:
        member = meta["members"][Path(pin["path"]).stem]
        if pin["bytes"] != member["bytes"] or pin["sha256"] != member["sha256"]:
            raise ValueError("Frozen numeric member pins differ from original assay manifest")
    # Constructor validates complete raw ancestors + manifest + member hashes through native Ledger.
    assay = DirectoryAssay(repo_path(ctx.repo, frozen["directory"], present=True), limits=limits, ledger=ledger)
    if assay.identity != frozen["identity"]:
        raise ValueError("Admitted converted assay changed")
    return assay


def fit_save_scope(ctx, cases, specs, api):
    """Function boundary releases every fit/model/preparation/assay/bank reference."""
    plan, ledger = ctx.plan, ctx.native
    limits = api["Limits"](**plan["limits"])
    engine = None
    try:
        with ctx.measured("read_only_converted_assay_authentication"):
            assays = {cid: checked_assay(ctx, cid, specs, limits, ledger, api["DirectoryAssay"]) for cid in IDS}
            session = api["SourceSession"](cases, assays, limits=limits, ledger=ledger)
            session.check_roles(B_IDS, C_IDS, ())
        factory0 = api["retained_kaiko_factory"](ctx.repo, device="cpu", ledger=ledger)
        def factory():
            ctx.guard()
            ctx.emit("STRICT_FACTORY_ENTRY", stage=ctx.stage)
            value = factory0()
            ctx.guard()
            ctx.emit("STRICT_FACTORY_RETURN", stage=ctx.stage)
            return value
        with ctx.measured("genuine_NEW_B_plus_C_Hbank"):
            engine = api["ImageEngine"](factory, device=plan["device"], base_reference=plan["base_reference"], limits=limits, ledger=ledger)
            bank = engine.prepare(session.H_only(), IDS, ctx.out / "ownfit" / "image_bank", ctx.deadline)
            if set(bank.case_ids) != set(IDS):
                raise ValueError("Complete B+C genuine bank roster changed")
        with ctx.measured("one_public_energy_fit_all_early_and_late_work"):
            result = api["fit_native_energy_replay"](session, bank, B_IDS, C_IDS, engine=engine,
                config=api["FitConfig"](**plan["model_config"]), field_spec=api["FieldSpec"](**plan["field_spec"]),
                field_config=api["FieldTrainingConfig"](**plan["field_config"]),
                tensor_config=api["TensorMetricConfig"](**plan["tensor_config"]),
                energy_config=api["EnergyReplayConfig"](**plan["energy_config"]),
                limits=limits, ledger=ledger, deadline=ctx.deadline, directory=ctx.out / "ownfit" / "fit")
        with ctx.measured("own_outer_export_with_actual_paired_proofs"):
            saved = api["save_h_only"](result, ctx.out / "ownfit" / "deployment", limits=limits,
                ledger=ledger, deadline=ctx.deadline, source_pins=plan["source_pins"])
            summary = dict(fit_identity=result.identity, alpha=result.predictor.alpha,
                gene_ids=list(result.predictor.gene_ids), save_receipt=saved,
                paired_tensor_proof_count=len(result.report["tensor_proofs"]),
                paired_energy_proof_count=len(result.report["energy_proofs"]))
            if summary["paired_tensor_proof_count"] != 1 or summary["paired_energy_proof_count"] != 1:
                raise ValueError("One committed actual paired tensor/energy proof required")
        with ctx.measured("fit_ancestor_end_authentication"):
            for cid in IDS:
                ctx.guard()
                pinned(ctx.repo, plan["converted_assays"][cid]["source_manifest_pin"], guard=ctx.guard, io=ctx.io)
                assays[cid].validate()
        return summary
    finally:
        if engine is not None:
            engine.close()
        # No fitted object is returned. Locals, nested factory and training SourceSession die here.


def execute(ctx):
    plan = ctx.plan
    with ctx.measured("strict_runtime_import_and_CUDA_admission"):
        modules = admit_runtime(ctx)
    sys.path.insert(0, str(ctx.repo / "src"))
    with ctx.measured("project_import_source_and_base_authentication"):
        from virtualst.native_response_optimized_v001.contracts import FitConfig, Limits, Ledger
        from virtualst.native_response_optimized_v001.adapters import hcase_her2st, retained_kaiko_factory
        from virtualst.native_response_optimized_v001.source import DirectoryAssay, SourceSession, HOnlySession
        from virtualst.native_response_optimized_v001.imaging import ImageEngine
        from virtualst.native_response_optimized_v001.study import predict_native
        from virtualst.native_response_field_v001.contracts import FieldSpec, FieldTrainingConfig
        from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
        from virtualst.native_response_energy_replay_v001.contracts import EnergyReplayConfig
        from virtualst.native_response_energy_replay_v001.learning import fit_native_energy_replay
        from virtualst.native_response_energy_replay_v001.persistence import current_source_pins, save_h_only, preflight_h_only, load_h_only
        from virtualst.he_st_tokens_v001.loader import base_reference
        ctx.native = Ledger()
        ctx.native.event("OWNFIT_QUALIFIER_ENTRY", parent_ledger_id=ctx.launch_id + ":qualifier",
            ledger_id=ctx.launch_id + ":native", started_monotonic=ctx.started, deadline_monotonic=ctx.deadline)
        if current_source_pins(ledger=ctx.native, deadline=ctx.deadline) != plan["source_pins"]:
            raise ValueError("Actual public source39 differs from prospective freeze")
        if base_reference() != plan["base_reference"]:
            raise ValueError("Actual retained base_reference changed")
        pinned(ctx.repo, plan["weight_pin"], guard=ctx.guard, io=ctx.io)
    api = {name: value for name, value in locals().copy().items() if name in {
        "FitConfig", "Limits", "DirectoryAssay", "SourceSession", "ImageEngine", "FieldSpec", "FieldTrainingConfig",
        "TensorMetricConfig", "EnergyReplayConfig", "fit_native_energy_replay", "save_h_only", "retained_kaiko_factory"}}
    limits = Limits(**plan["limits"])
    with ctx.measured("original_B_plus_C_H_only_intake"):
        specs = input_specs(ctx)
        cases = {}
        for cid in IDS:
            ctx.guard()
            cases[cid] = hcase_her2st(specs[cid], limits=limits, ledger=ctx.native, deadline=ctx.deadline)
            if cases[cid].n_supports != SUPPORTS[cid]:
                raise ValueError("Original complete native H roster changed")
    summary = fit_save_scope(ctx, cases, specs, api)
    with ctx.measured("drop_all_fit_prepared_training_references"):
        del specs, api
        collected = gc.collect()
        ctx.native.add("ownfit_explicit_gc_calls")
        ctx.native.event("OWNFIT_FIT_SCOPE_RELEASED", collected_objects=collected,
            model_prepared_training_references="Function scope exited; only JSON summary and H cases retained")
    reload_engine = None
    try:
        with ctx.measured("own_two_layer_preflight_before_factory"):
            checked = preflight_h_only(ctx.out / "ownfit" / "deployment", limits=limits,
                source_pins=plan["source_pins"], ledger=ctx.native, deadline=ctx.deadline)
        factory0 = retained_kaiko_factory(ctx.repo, device="cpu", ledger=ctx.native)
        def reload_factory():
            ctx.guard()
            ctx.emit("STRICT_RELOAD_FACTORY_ENTRY")
            value = factory0()
            ctx.guard()
            ctx.emit("STRICT_RELOAD_FACTORY_RETURN")
            return value
        with ctx.measured("own_two_layer_load_and_genuine_factory"):
            predictor, reload_engine, provenance = load_h_only(checked, factory=reload_factory,
                device=plan["device"], limits=limits, ledger=ctx.native, deadline=ctx.deadline)
            if list(predictor.gene_ids) != summary["gene_ids"] or predictor.alpha != summary["alpha"]:
                raise ValueError("Own reload prediction identity changed")
        with ctx.measured("A1_H_only_full_context_full_prediction_then_gene_subset"):
            H_source = HOnlySession({"A1": cases["A1"]}, limits=limits, ledger=ctx.native)
            requested = tuple(predictor.gene_ids[i] for i in plan["prediction"]["requested_gene_indices"])
            prediction = predict_native(predictor, reload_engine, H_source, "A1", limits=limits,
                ledger=ctx.native, deadline=ctx.deadline, directory=ctx.out / "ownfit" / "A1_prediction",
                gene_ids=requested)
            if not prediction["complete"] or not prediction["subset_after_complete_context_and_solve"]:
                raise ValueError("Incomplete deployment prediction seal")
            deployment = dict(outer_identity=provenance["identity"], prediction=prediction,
                alpha=float(predictor.alpha), branch="baseline_alpha_zero" if predictor.alpha == 0 else "field_residual_full_native_solve",
                residual_solve_performed=bool(predictor.alpha != 0),
                branch_basis="Exact accepted FieldPredictor.iter_predictions alpha branch; alpha0 performs no residual solve")
    finally:
        if reload_engine is not None:
            reload_engine.close()
    with ctx.measured("terminal_source_runtime_identity_recheck"):
        validate_plan(ctx.repo, ctx.plan_path, ctx.out, guard=ctx.guard, io=ctx.io)
        pinned(ctx.repo, plan["input_manifest"], guard=ctx.guard, io=ctx.io)
        if current_source_pins(ledger=ctx.native, deadline=ctx.deadline) != plan["source_pins"]:
            raise ValueError("Terminal source39 changed")
    return dict(fit=summary, deployment=deployment,
        H_identities={cid: case.identity for cid, case in cases.items()}, original_support_counts=SUPPORTS,
        held_case_ids=[], held_RNA_reads=0, truth_callback_invocations=0, efficacy_score="NOT_REQUESTED_NOT_COMPUTED")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validate-plan-only", action="store_true")
    parser.add_argument("--started-monotonic", type=float)
    parser.add_argument("--deadline-monotonic", type=float)
    parser.add_argument("--launch-id")
    parser.add_argument("--supervisor-pid", type=int)
    parser.add_argument("--supervisor-create-time", type=float)
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    if args.validate_plan_only:
        plan, record = validate_plan(args.repo, args.plan, args.output)
        print(json.dumps(dict(valid=True, plan=record, qualification_id=plan["qualification_id"],
            scope="Pure plan/path/raw-source/runtime-identity pins only; no scientific imports/data/weight/output/GPU/fit")), flush=True)
        return 0
    if any(value is None for value in (args.started_monotonic, args.deadline_monotonic,
            args.launch_id, args.supervisor_pid, args.supervisor_create_time)):
        raise ValueError("Real ownfit requires the NEW supervisor's common-clock launch lease")
    started, deadline = args.started_monotonic, args.deadline_monotonic
    if not all(math.isfinite(v) for v in (started, deadline)) or not 0 < deadline-started <= CAPS["total_seconds"] or time.monotonic() < started:
        raise ValueError("Invalid supervisor monotonic clock")
    repo, out = plain_path(args.repo, present=True), plain_path(args.output, present=True)
    ctx = Context(repo, out, started, deadline, args.launch_id)
    ctx.supervisor_pid, ctx.supervisor_create_time = args.supervisor_pid, args.supervisor_create_time
    ctx.plan_path = plain_path(args.plan, present=True)
    try:
        ctx.guard()
        launch, _ = read_json(out / "supervisor_launch.json", io=ctx.io)
        if (launch.get("launch_id") != args.launch_id or launch.get("supervisor_pid") != args.supervisor_pid
                or launch.get("supervisor_create_time") != args.supervisor_create_time
                or launch.get("started_monotonic") != started or launch.get("deadline_monotonic") != deadline
                or launch.get("output") != str(out) or os.getppid() != args.supervisor_pid):
            raise ValueError("Supervisor launch ownership/clock lease changed")
        ctx.plan, plan_pin = validate_plan(repo, ctx.plan_path, out, guard=ctx.guard, io=ctx.io)
        if launch["plan"] != plan_pin or deadline != started+ctx.plan["total_seconds"]:
            raise ValueError("Prospective plan or common deadline differs from launch")
        (out / "ownfit").mkdir(exist_ok=False)
        ctx.write("child_progress.json", ctx.progress(), replace=True)
        result = execute(ctx)
        ctx.guard()
        ctx.stage = "terminal_receipt"
        report = dict(schema=SCHEMA + ".result", complete=True, qualification_id=ctx.plan["qualification_id"],
            launch_id=args.launch_id, plan=plan_pin, started_monotonic=started, deadline_monotonic=deadline,
            elapsed_seconds=time.monotonic()-started, result=result, phases=ctx.phases,
            actual_work=ctx.resources(), child_sampled_gauges=dict(ctx.peaks),
            measurement_limits="Sampled parent-owned tree RSS/disk and child allocator peaks; opaque/OS physical disk work UNKNOWN",
            scientific_scope="One real RESOURCE_ONLY ownfit/export/reload/prediction, no efficacy or sufficient-budget claim")
        ctx.write("result.json", report)
        ctx.guard()
        ctx.write("child_progress.json", ctx.progress(), replace=True)
        ctx.guard()
        ctx.emit("OWNFIT_RESOURCE_WORK_COMPLETE", counts=ctx.counts(), alpha=result["deployment"]["alpha"])
        return 0
    except BaseException as error:
        # No scientific work follows a failed boundary. Terminal writes preserve actual partial work.
        ctx.stop.set()
        if ctx.torch is not None:
            try:
                ctx.capture_cuda_peaks()
            except BaseException as peak_error:
                ctx.peaks["terminal_cuda_peak_read"] = "UNKNOWN:" + type(peak_error).__name__
        failure = dict(schema=SCHEMA + ".failure", complete=False, launch_id=args.launch_id,
            failure_phase=ctx.stage, error_type=type(error).__name__, message=str(error),
            elapsed_seconds=time.monotonic()-started, deadline_monotonic=deadline,
            actual_work=ctx.resources(), phases=ctx.phases, child_sampled_gauges=dict(ctx.peaks),
            nested_failure=getattr(error, "receipt", "UNKNOWN"), post_last_snapshot_work="UNKNOWN_if_abruptly_killed")
        if (out / "result.json").exists():
            (out / "result.json").rename(out / "result.uncommitted.json")
        try:
            ctx.write("FAILED.json" if not (out / "FAILED.json").exists() else "FAILED.main.json", failure)
            ctx.write("child_progress.json", ctx.progress(), replace=True)
        except BaseException as receipt_error:
            error.add_note("Partial failure persistence error: " + repr(receipt_error))
        ctx.emit("OWNFIT_RESOURCE_FAILED", stage=ctx.stage, error_type=type(error).__name__, message=str(error))
        traceback.print_exc()
        return 1
    finally:
        ctx.stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
