"""Prospective finite LOCAL v002 projection training resource qualifier.

Importing this module loads only the Python standard library.  ROOT owns the
prospective plan and release.  Use --validate-plan-only for source/schema checks;
real work requires the matching NEW supervisor launch lease and common clock.
Source credit: stdlib admission/monitor/identity infrastructure adapted from profile_image_study_local_v003; scientific execute replaced completely. No held truth.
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


SCHEMA = "virtualst.projection_train_resource.local.plan.v001"
SOLE_REPO = Path("C:/Users/fsy/Desktop/VirtualST_Methods")
PROFILE = "tools/research_hub_20261016/profile_projection_train_resource_local_v002.py"
SUPERVISOR = "tools/research_hub_20261016/supervise_projection_train_resource_local_v002.py"
CAPS = {"total_seconds": 1800, "max_process_RSS_bytes": 3758096384,
        "max_gpu_allocator_bytes": 4294967296, "max_output_bytes": 8589934592}
LIMIT_KEYS = {"row_block", "gene_block", "max_supports", "max_genes", "max_edges",
    "max_candidates", "max_view_bytes", "max_array_bytes", "max_artifact_bytes",
    "max_store_bytes", "max_assay_leaf_cache_bytes"}
PACKAGES = ("torch", "torchvision", "numpy", "PIL", "psutil", "timm")
MAX_JSON = 16 * 1024**2
# Explicit transitive static closure, including eager package initializers.
SOURCE_PATHS = frozenset((
    "src/virtualst/__init__.py",
    "src/virtualst/image_context_measure_v002/__init__.py",
    "src/virtualst/image_context_measure_v002/adapters.py",
    "src/virtualst/image_context_measure_v002/contracts.py",
    "src/virtualst/image_context_measure_v002/geometry.py",
    "src/virtualst/image_context_measure_v002/layout.py",
    "src/virtualst/image_context_measure_v002/model.py",
    "src/virtualst/image_context_measure_v002/persistence.py",
    "src/virtualst/image_context_measure_v002/training.py",
    "src/virtualst/native_context_measure_v001/__init__.py",
    "src/virtualst/native_context_measure_v001/contracts.py",
    "src/virtualst/native_context_measure_v001/learning.py",
    "src/virtualst/native_context_measure_v001/model.py",
    "src/virtualst/native_context_measure_v001/objective.py",
    "src/virtualst/native_context_measure_v001/persistence.py",
    "src/virtualst/native_response_optimized_v001/__init__.py",
    "src/virtualst/native_response_optimized_v001/assay_cache.py",
    "src/virtualst/native_response_optimized_v001/contracts.py",
    "src/virtualst/native_response_optimized_v001/imaging.py",
    "src/virtualst/native_response_optimized_v001/learning.py",
    "src/virtualst/native_response_optimized_v001/model.py",
    "src/virtualst/native_response_optimized_v001/operator.py",
    "src/virtualst/native_response_optimized_v001/persistence.py",
    "src/virtualst/native_response_optimized_v001/preparation.py",
    "src/virtualst/native_response_optimized_v001/source.py",
    "src/virtualst/native_response_optimized_v001/study.py",
    "src/virtualst/native_response_v002/__init__.py",
    "src/virtualst/native_response_v002/operator.py",
    "src/virtualst/native_response_v002/solver.py",
))

SOURCE_PATHS = SOURCE_PATHS | frozenset(
    "src/virtualst/image_context_study_v001/" + name + ".py"
    for name in ("__init__", "data")
)
MODEL_CONFIG = dict(embedding_dim=768, frozen_width=8, learned_width=8, seed=41,
    epsilon=1e-8, ridge=1e-3, scale_floor=1e-4, trust=1e-4,
    head_steps=16, head_backtracks=8, head_tolerance=1e-6,
    outer_steps=1, outer_backtracks=4, step_size=1e-3, max_step_norm=.1, row_block=4)
SOURCE_PATHS = SOURCE_PATHS | frozenset(
    "src/virtualst/image_native_projection_v001/"+name+".py"
    for name in ("__init__","contracts","features","training","head","adapters","persistence")
) | frozenset(
    "src/virtualst/image_native_projection_v002/"+name+".py"
    for name in ("__init__","stats","head","replay","dictionary","training","fit","public")
) | frozenset(("src/virtualst/native_response_optimized_v001/adapters.py",
    "src/virtualst/he_st_tokens_v001/loader.py","src/virtualst/he_st_tokens_v001/__init__.py"))

EXPECTED_BASE_REFERENCE = {
    "schema": "virtualst.he_st_tokens.base_reference.v001",
    "weight_path": "data/encoders/kaiko-vitb16/0.0.1/vitb16.pth",
    "weight_bytes": 343240902,
    "weight_sha256": "a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78",
    "runtime_path": "data/runtime/b13_pkgs", "timm_version": "1.0.30",
    "vision_transformer_sha256": "88891e4af894a7797b2d625db1be93c85c9843110d8491fd6aba927320b06df7",
    "license_path": "data/encoders/kaiko-vitb16/0.0.1/LICENSE.original.txt",
    "license_sha256": "58d29a8cbffdf401be211864482425bcb5023eeeecf20e0218d883fdd9bd83d2",
    "constructor": {"model_name": "vit_base_patch16_224", "num_classes": 0,
                    "dynamic_img_size": True, "pretrained": False},
}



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


def authenticate_input_metadata(repo, plan, *, guard=lambda: None, io=None):
    """Authenticate small upstream JSON only; never open numeric members."""
    documents = {}
    for name in ("input_manifest", "panel_metadata_pin", "data_interfaces_pin"):
        pin = plan[name]
        pin_shape(pin)
        if pin["bytes"] > 4 * 1024 * 1024:
            raise ValueError("Upstream metadata exceeds small JSON bound")
        documents[name], _ = read_json(pinned(repo, pin, guard=guard, io=io), io=io)
    interfaces = documents["data_interfaces_pin"]
    panel = interfaces["panel"]
    if panel["pin"] != plan["panel_metadata_pin"] or panel["key"] != plan["panel_genes_key_path"]:
        raise ValueError("Upstream panel provenance mismatch")
    genes = documents["panel_metadata_pin"]
    for key in plan["panel_genes_key_path"]:
        genes = genes[key]
    if genes != plan["genes"] or panel["genes"] != genes:
        raise ValueError("Upstream ordered panel genes mismatch")
    pin = plan["input_manifest"]
    matches = [p for p in interfaces["inputsSHA"] if p["path"] == pin["path"]]
    if len(matches) != 1 or matches[0]["sha256"].lower() != pin["sha256"].lower():
        raise ValueError("Upstream input manifest provenance mismatch")
    sources = documents["input_manifest"]["cases"]
    rows = [row["source"] for row in interfaces["cases"]]
    if len({r["case_id"] for r in sources}) != len(sources) or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate upstream case identity")
    upstream = {r["case_id"]: r for r in sources}
    for row in rows:
        source = upstream[row["case_id"]]
        for key in ("case_id", "patient_id", "reported_patient_id", "source_id", "alias_ids", "files"):
            if row[key] != source[key]:
                raise ValueError("Upstream case metadata mismatch: " + key)
    return interfaces


def scientific_receipt(mode, out):
    return dict(scientific_scope="RESOURCE_ONLY_NO_HELD_TRUTH_OR_EFFICACY", truth_access_started=False, truth_consumed=False)

def validate_plan(repo, plan_path, output, *, guard=lambda: None, io=None):
    """Pure JSON/path/raw-source validator; no project/runtime imports or writes.

    Authenticates small input/panel metadata; does not open original data, converted numeric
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
        raise ValueError("NEW Honly prospective plan schema required")
    if type(plan.get("qualification_id")) is not str or not plan["qualification_id"]:
        raise ValueError("Stable qualification_id required")
    mode = plan.get("mode")
    if mode != "projection_train_resource": raise ValueError("Exact projection resource mode")
    caps = dict(CAPS)
    for key, value in caps.items():
        if type(plan.get(key)) not in (int, float) or isinstance(plan.get(key), bool) or plan[key] != value:
            raise ValueError("Exact prospective cap required: " + key)
    if plan.get("export_reserve_seconds") != 600 or plan.get("fit_cutoff_seconds") != 1200:
        raise ValueError("Exact absolute fit cutoff/reserve required")
    pin_shape(plan["data_interfaces_pin"])
    repo_path(repo,plan["data_interfaces_pin"]["path"],present=True)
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
    if any(not p["path"].startswith("src/virtualst/") or not p["path"].endswith(".py") for p in sources):
        raise ValueError("Source closure required")
    if {p["path"] for p in sources} != SOURCE_PATHS:
        raise ValueError("Exact named NEW transitive source closure required")
    scripts = _pin_list(plan["execution_scripts"], "execution_scripts")
    if {p["path"] for p in scripts} != {PROFILE, SUPERVISOR}:
        raise ValueError("Both exact NEW execution programs required")
    external = _pin_list(plan["external_source_pins"], "external_source_pins")
    ref = plan["base_reference"]
    if type(ref) is not dict or ref.get("schema") != "virtualst.he_st_tokens.base_reference.v001":
        raise ValueError("Exact retained base_reference required")
    if encoded(ref) != encoded(EXPECTED_BASE_REFERENCE):
        raise ValueError("Complete retained base reference differs from pinned loader identity")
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
    if plan.get("fit_ids") != ["A1","B1","C1","D1"] or plan.get("support_count") != 1129:
        raise ValueError("Full A1 H-only roster required")
    if plan.get("model_config") != MODEL_CONFIG or plan.get("graph_k") != 8:
        raise ValueError("Exact projection config and graph required")
    genes=plan.get("genes")
    if type(genes) is not list or len(genes)!=128 or len(set(genes))!=128 or any(type(g) is not str or not g for g in genes):
        raise ValueError("Frozen B-only inherited ordered G128 required")
    if type(plan.get("panel_genes_key_path")) is not list or not plan["panel_genes_key_path"] or any(type(k) is not str or not k for k in plan["panel_genes_key_path"]):
        raise ValueError("Explicit panel metadata gene key path required")
    if plan.get("requested_gene_indices") != [0,127] or plan.get("requested_support_indices") != [0,347]:
        raise ValueError("Fixed A1 endpoints subset required")
    limits=plan["limits"]
    if type(limits) is not dict or set(limits)!=LIMIT_KEYS or any(type(v) is not int or v<1 for v in limits.values()):
        raise ValueError("Positive closed limits required")
    if limits["row_block"] != 4 or limits["gene_block"] != 32 or limits["max_assay_leaf_cache_bytes"] > 8388608:
        raise ValueError("Frozen row/gene/cache limits required")
    for name in ("input_manifest","panel_metadata_pin"):
        pin_shape(plan[name]); repo_path(repo,plan[name]["path"],present=True)
    authenticate_input_metadata(repo, plan, guard=guard, io=io)
    if len(runtime_pins) != plan.get("runtime_pin_count") or len(dependencies) != plan.get("dependency_count"):
        raise ValueError("Exact prospectively declared runtime/dependency closure counts required")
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
            violation=self.violation, **scientific_receipt(self.plan["mode"], self.out))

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
        thread = threading.Thread(target=monitor, name="Honly-child-measurement", daemon=True)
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


def authenticate_converted_pair(ctx, manifest_path, source, support_ids):
    """Bind the selected raw source to converted metadata before any factory."""
    manifest,_ = read_json(manifest_path,io=ctx.io)
    provenance = manifest.get("provenance")
    if type(provenance) is not dict or provenance.get("kind") != "HER2ST_original_gzip_TSV_conversion":
        raise ValueError("Exact HER2ST converted ancestry required")
    if (manifest.get("support_ids") != list(support_ids)
            or manifest.get("measurement") != "author_retained_catalogue_native_captured_integer_counts"
            or manifest.get("missing") != "NaN_iff_unobserved_explicit_stored_zero_is_observed"):
        raise ValueError("Converted support/native observation contract mismatch")
    for kind in ("image","selection","counts"):
        ancestor=provenance.get(kind)
        pin_shape(ancestor)
        selected=source["files"][kind]
        pin_shape(selected)
        expected=repo_path(ctx.repo,selected["path"],present=True)
        actual=plain_path(ancestor["path"],present=True)
        if (not Path(ancestor["path"]).is_absolute() or actual != expected
                or ancestor["bytes"] != selected["bytes"] or ancestor["sha256"] != selected["sha256"]):
            raise ValueError("Converted/raw source pairing mismatch: "+kind)
        pinned(ctx.repo,selected,guard=ctx.guard,io=ctx.io)
    return manifest


def failure_status(stage,error):
    if "DEGENERATE_NO_TRANSACTION" in str(error): return "DEGENERATE_NO_TRANSACTION"
    if stage in {"pre_export_A1_full_and_subset","own_save_drop_public_load",
                 "public_loaded_A1_full_and_subset","final_source_runtime_identity","terminal_receipt"}:
        return "INCOMPLETE_DEPLOYMENT_RESOURCE"
    return "INCOMPLETE_TRAIN_RESOURCE"


def verify_loaded_project(ctx):
    allowed = {str(repo_path(ctx.repo,p["path"],present=True)):p for p in ctx.plan["source_pins"]}
    runtime = {str(plain_path(Path(p["path"]) if Path(p["path"]).is_absolute() else ctx.repo/p["path"],present=True)) for p in ctx.plan["runtime_metadata_pins"]}
    inventory = {}
    for name,module in sorted(sys.modules.items()):
        origin = getattr(module,"__file__",None)
        if not origin: continue
        path = plain_path(origin,present=True)
        inventory[name] = str(path)
        if name == "virtualst" or name.startswith("virtualst."):
            if str(path) not in allowed: raise RuntimeError("Unpinned project import: "+name)
        elif path.suffix == ".py" and ("site-packages" in path.parts or path.is_relative_to(ctx.repo/"data/runtime")):
            if str(path) not in runtime: raise RuntimeError("Unpinned runtime source import: "+name)
    ctx.write("actual_runtime_import_inventory.json",inventory,replace=True)
    return inventory


def execute(ctx):
    interfaces = authenticate_input_metadata(ctx.repo,ctx.plan,guard=ctx.guard,io=ctx.io)
    with ctx.measured("runtime_and_source_admission"):
        modules = admit_runtime(ctx)
        sys.path.insert(0,str(ctx.repo/"src"))
        from virtualst.native_response_optimized_v001.contracts import Limits, Ledger
        from virtualst.native_response_optimized_v001.adapters import hcase_her2st, retained_kaiko_factory
        from virtualst.native_response_optimized_v001.source import HOnlySession
        from virtualst.native_response_optimized_v001.imaging import ImageEngine
        from virtualst.image_context_study_v001.data import fit_scenes
        from virtualst.image_context_measure_v002.adapters import architecture_factory
        from virtualst.image_native_projection_v001.contracts import ProjectionConfig
        from virtualst.image_native_projection_v002.public import System, load_system
        from virtualst.he_st_tokens_v001 import loader
        verify_loaded_project(ctx)
        reference = loader.base_reference()
        if encoded(reference) != encoded(ctx.plan["base_reference"]): raise ValueError("Actual loader reference changed")
        if {k:reference["weight_"+k] for k in ("path","bytes","sha256")} != ctx.plan["weight_pin"]:
            raise ValueError("Actual weight binding changed")
        ctx.write("actual_loader_binding.json",reference)
        torch,np = modules["torch"],modules["numpy"]
        limits,ledger = Limits(**ctx.plan["limits"]),Ledger()
        if limits.row_block != 4: raise ValueError("Exact engine row block required")
        ctx.native = ledger
    ids = ctx.plan["fit_ids"]
    rows = {r["source"]["case_id"]:r for r in interfaces["cases"]}
    with ctx.measured("F_only_H_geometry_and_assay_identity"):
        hcases=[]; directories={}; identities={}
        for cid in ids:
            row=rows[cid]["source"]
            hspec={k:row[k] for k in ("case_id","patient_id","reported_patient_id","source_id","alias_ids")}
            for kind in ("image","selection"):
                pin=row["files"][kind]
                hspec[kind]=dict(pin,path=str(pinned(ctx.repo,pin,guard=ctx.guard,io=ctx.io)))
            h=hcase_her2st(hspec,limits=limits,ledger=ledger,deadline=ctx.deadline)
            hcases.append(h)
            identities[cid]=dict(hspec,support_ids=list(h.support_ids))
            meta=rows[cid]["converted"]
            pin={k:meta[k] for k in ("path","bytes","sha256")}
            manifest_path=pinned(ctx.repo,pin,guard=ctx.guard,io=ctx.io)
            authenticate_converted_pair(ctx,manifest_path,row,h.support_ids)
            directories[cid]=manifest_path.parent
        if sum(h.n_supports for h in hcases)!=ctx.plan["support_count"]: raise ValueError("Full F support roster changed")
        if len({rows[c]["source"]["reported_patient_id"] for c in ids})!=4:
            raise ValueError("Four distinct reported groups required")
        if len({rows[c]["source"]["patient_id"] for c in ids})!=4:
            raise ValueError("Four canonical groups required")
        ctx.write("F_source_identity.json",identities)
        session=HOnlySession({h.case_id:h for h in hcases},limits=limits,ledger=ledger)
        config=ProjectionConfig(genes=tuple(ctx.plan["genes"]),**ctx.plan["model_config"])
    with ctx.measured("cold_factory_and_NEW_shared_prefix"):
        pinned(ctx.repo,ctx.plan["weight_pin"],guard=ctx.guard,io=ctx.io)
        engine=ImageEngine(retained_kaiko_factory(ctx.repo,device=ctx.plan["device"],ledger=ledger,seed=41),
            device=ctx.plan["device"],base_reference=reference,limits=limits,ledger=ledger)
        system=System(engine,config)
        image_spec=system.image_spec
        scenes=system.prepare(session,ids,ctx.out/"shared_bank",ctx.deadline,k=8)
        byid={s.case_id:s for s in scenes}
        del engine
    with ctx.measured("F_only_panel_materialization"):
        cases=fit_scenes(scenes,hcases,directories,tuple(ctx.plan["genes"]),limits=limits,ledger=ledger)
        if [c.patient_id for c in cases] != [rows[c]["source"]["patient_id"] for c in ids]:
            raise ValueError("Fit group identity mismatch")
        ctx.write("fit_information.json",dict(assay="native_original_counts",genes=ctx.plan["genes"],
            case_ids=ids,support_count=ctx.plan["support_count"],groups=[c.patient_id for c in cases],
            observations=[int(c.observed.sum()) for c in cases],panel_pin=ctx.plan["panel_metadata_pin"],
            data_interfaces_pin=ctx.plan["data_interfaces_pin"]))
    def param_digest(features):
        digest=hashlib.sha256()
        for name,p in features.named_parameters():
            if p.requires_grad:
                ctx.guard(); digest.update(name.encode()); digest.update(p.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    def admit_fit():
        ctx.guard()
        if time.monotonic() >= ctx.started + ctx.plan["fit_cutoff_seconds"]:
            raise TimeoutError("INCOMPLETE_TRAIN_RESOURCE: absolute fit cutoff; no fit entry")
    with ctx.measured("one_outer_transaction_and_final_allF_head"):
        admit_fit()
        before=param_digest(system.features)
        admit_fit()
        predictor=system.fit(cases,deadline=ctx.started+ctx.plan["fit_cutoff_seconds"],frozen_representation=False)
        receipt=predictor.receipt
        ctx.write("training_receipt.json",receipt)
        after=param_digest(system.features)
        accepted=[r for r in receipt["trials"] if r["step"]==0 and r["margin"]>0]
        if receipt["status"]!="SUCCESS" or not accepted or before==after:
            raise RuntimeError("DEGENERATE_NO_TRANSACTION or incomplete fit")
        if receipt["final_head"]["status"] not in ("CONVERGED","MAX_STEPS"):
            raise RuntimeError("Final all-F head incomplete")
        ctx.write("transaction_identity.json",dict(before=before,after=after,accepted=accepted,
            tail_dtype=str(next(system.features.tail_block.parameters()).dtype),
            tail_device=str(next(system.features.tail_block.parameters()).device),
            head_dtype=str(predictor.B.dtype),head_device=str(predictor.B.device)))
        del predictor,cases
    ri,gi=ctx.plan["requested_support_indices"],ctx.plan["requested_gene_indices"]
    expected_shape=(next(h.n_supports for h in hcases if h.case_id == "A1"),len(ctx.plan["genes"]))
    if any(type(i) is not int or not 0 <= i < expected_shape[0] for i in ri) or any(type(i) is not int or not 0 <= i < expected_shape[1] for i in gi):
        raise ValueError("Subset outside live declared axes")
    with ctx.measured("pre_export_A1_full_and_subset"):
        original=system.predict(byid["A1"]).detach().cpu().numpy().copy()
        subset=system.predict(byid["A1"],support_indices=ri,gene_indices=gi).detach().cpu().numpy().copy()
        if original.shape!=expected_shape or not np.isfinite(original).all() or not (original>0).all():
            raise ValueError("Invalid A1 prediction")
        if not np.allclose(subset,original[np.ix_(ri,gi)],rtol=1e-10,atol=1e-12):
            raise ValueError("Pre-export subset mismatch")
    with ctx.measured("own_save_drop_public_load"):
        bundle=system.save(ctx.out/"trained_bundle",provenance=dict(plan=ctx.plan,
            training_receipt=receipt,transaction_before=before,transaction_after=after),deadline=ctx.deadline)
        del system
        gc.collect();torch.cuda.empty_cache()
        raw_factory=architecture_factory(ctx.repo,reference)
        def counted_factory():
            ctx.guard();ledger.add("qualification_backbone_factory_attempts")
            model=raw_factory()
            ledger.add("qualification_backbone_factory_returns");ctx.guard()
            return model
        restored=load_system(bundle,backbone_factory=counted_factory,expected_image_spec=image_spec,
            limits=limits,ledger=ledger,device=ctx.plan["device"],architecture="retained_kaiko")
    with ctx.measured("public_loaded_A1_full_and_subset"):
        full=restored.predict(byid["A1"]).detach().cpu().numpy()
        sub=restored.predict(byid["A1"],support_indices=ri,gene_indices=gi).detach().cpu().numpy()
        if full.shape != expected_shape or sub.shape != (len(ri),len(gi)) or not np.isfinite(full).all() or not (full>0).all(): raise ValueError("Invalid loaded prediction")
        if not np.allclose(full,original,rtol=1e-10,atol=1e-12) or not np.allclose(sub,full[np.ix_(ri,gi)],rtol=1e-10,atol=1e-12):
            raise ValueError("Public restore/subset mismatch")
        agreement=dict(max_absolute_error=float(np.max(np.abs(full-original))),rtol=1e-10,atol=1e-12)
        np.save(ctx.out/"A1_trainingcase_H_prediction.npy",full,allow_pickle=False)
        ctx.write("reload_agreement.json",agreement)
        del restored
    with ctx.measured("final_source_runtime_identity"):
        validate_plan(ctx.repo,ctx.plan_path,ctx.out,guard=ctx.guard,io=ctx.io)
        verify_loaded_project(ctx)
    return dict(mode="projection_train_resource",status="COMPLETE_RESOURCE_QUALIFIED",
        outer_transactions=1,held_truth_consumed=False,efficacy="NOT_EVALUATED",fit=receipt,reload=agreement)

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
        raise ValueError("Real Honly requires the NEW supervisor's common-clock launch lease")
    started, deadline = args.started_monotonic, args.deadline_monotonic
    if not all(math.isfinite(v) for v in (started, deadline)) or not started < deadline == started+1800 or time.monotonic() < started:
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
        # Output directory is owned exclusively by the supervisor.
        ctx.write("child_progress.json", ctx.progress(), replace=True)
        result = execute(ctx)
        ctx.guard()
        ctx.stage = "terminal_receipt"
        report = dict(schema=SCHEMA + ".result", complete=True, qualification_id=ctx.plan["qualification_id"],
            launch_id=args.launch_id, plan=plan_pin, started_monotonic=started, deadline_monotonic=deadline,
            elapsed_seconds=time.monotonic()-started, result=result, phases=ctx.phases,
            actual_work=ctx.resources(), child_sampled_gauges=dict(ctx.peaks),
            measurement_limits="Sampled parent-owned tree RSS/disk and child allocator peaks; opaque/OS physical disk work UNKNOWN",
            **scientific_receipt(ctx.plan["mode"], ctx.out))
        ctx.write("result.json", report)
        ctx.guard()
        ctx.write("child_progress.json", ctx.progress(), replace=True)
        ctx.guard()
        ctx.emit("HONLY_RESOURCE_WORK_COMPLETE", counts=ctx.counts())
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
            failure_phase=ctx.stage, status=failure_status(ctx.stage,error), error_type=type(error).__name__, message=str(error),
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
        ctx.emit("HONLY_RESOURCE_FAILED", stage=ctx.stage, error_type=type(error).__name__, message=str(error))
        traceback.print_exc()
        return 1
    finally:
        ctx.stop.set()


if __name__ == "__main__":
    raise SystemExit(main())






