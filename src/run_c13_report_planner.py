"""C13-B1 literal preflight and hash-gated known-law comparison.

Scientific context construction is unavailable without a frozen source receipt
and a context-specific hub release. The first release is exactly the already
observed SUPPORTIVE 62001/m16/c00 adaptive development context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Callable

PROCESS_WALL_START = time.perf_counter()
PROCESS_CPU_START = time.process_time()
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import c12_report_planner as c12
from src import c13_report_planner as c13
from src import c13_common_preparation as common_preparation
from src import run_c12_report_planner as old_runner

OUT = ROOT / "experiments" / "C13_REPORT_PLANNING"
CONFIG_PATH = OUT / "config_v001.json"
PREFLIGHT_PATH = OUT / "preflight_v001.json"
FREEZE_PATH = OUT / "source_freeze_v001.json"
SNAPSHOT_DIR = OUT / "source_snapshot_v001"
EXECUTION_PATH = OUT / "execution_v001.json"
EXTERNAL_WALL_PATH = OUT / "external_wall_receipts_v001.json"
SOURCE_PATHS = (
    "src/c13_report_planner.py", "src/run_c13_report_planner.py",
    "tests/test_c13_report_planner.py", "experiments/C13_REPORT_PLANNING/config_v001.json",
)
DEPENDENCY_PATHS = (
    "src/c12_report_planner.py", "src/run_c12_report_planner.py",
    "src/c13_common_preparation.py",
    "workstreams/method_innovation/C13_OPERATIONAL_REVISION_v001.md",
    "experiments/C12_REPORT_PLANNING/config_v002.json",
)
ARM_ORDER = ("completed_mask_dp", "milp", "completed_set_dp", "greedy",
             "root_only_mask_dp")
PRIMARY = c12.EPSILONS[1]
MAX_PEAK = 512 * 1024**2
MAX_OUTPUT = 64 * 1024**2


def file_sha256(path: Path) -> str:
    return old_runner.file_sha256(path)


def file_receipt(path: Path) -> dict[str, object]:
    return old_runner.file_receipt(path)


def write_json(path: Path, payload: object) -> None:
    old_runner.write_json(path, payload)


def config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg["schema"] != "C13-B1/config-v001" or tuple(cfg["arms"]) != ARM_ORDER:
        raise RuntimeError("unknown C13-B1 config or arm order")
    identity = {
        "base_config_path": "base_config_sha256",
        "method_path": "method_sha256",
        "retained_native_file_path": "retained_native_file_sha256",
        "retained_reference_result_path": "retained_reference_result_sha256",
    }
    for path_key, hash_key in identity.items():
        if file_sha256(ROOT / cfg[path_key]) != cfg[hash_key]:
            raise RuntimeError(f"C13 config dependency hash mismatch: {path_key}")
    for path_key, hash_key in (
        ("src/c12_report_planner.py", "frozen_c12_planner_sha256"),
        ("src/run_c12_report_planner.py", "frozen_c12_runner_sha256"),
        ("src/c13_common_preparation.py", "frozen_common_preparation_sha256"),
    ):
        if file_sha256(ROOT / path_key) != cfg[hash_key]:
            raise RuntimeError(f"frozen dependency changed: {path_key}")
    return cfg


def rotated_arms(rotation: int) -> tuple[str, ...]:
    offset = rotation % len(ARM_ORDER)
    return ARM_ORDER[offset:] + ARM_ORDER[:offset]


def run_arms(builder: Callable[[], tuple[c12.NativeScenarios, dict]], m: int,
             budget: int, rotation: int, cap_s: float = 1.0) -> tuple[
                 c12.Problem | None, dict, dict[str, c12.SolveResult], dict]:
    """Give every arm the same charged builder, compiler and completed greedy."""
    start = time.perf_counter()
    common_clock = c12.WorkClock(start + cap_s, max_peak_bytes=MAX_PEAK)
    law, descriptors = builder()  # original C12 generator executes inside clock
    try:
        problem = c12.compile_problem(m, law, budget, clock=common_clock)
        greedy = common_preparation.joint_greedy_fast(problem, common_clock)
    except TimeoutError:
        problem = None
        greedy = None
    baseline = dict(law._mass_cache)  # copy is charged to common
    baseline_sha = old_runner.mass_cache_sha256(baseline)
    common_s = time.perf_counter() - start
    order = rotated_arms(rotation)
    context = {
        "rotation": rotation, "arm_order": list(order), "common_wall_s": common_s,
        "common_exhausted": (problem is None or greedy is None
                             or not greedy.complete or common_s >= cap_s),
        "common_stop_reason": common_clock.stop_reason,
        "mass_cache_policy": "common-baseline-reset-per-nongreedy-arm-C13B1",
        "mass_cache_common_entries": len(baseline),
        "mass_cache_common_sha256": baseline_sha,
        "native": descriptors, "law": law, "_baseline": baseline,
        "common_incumbent": greedy,
    }
    if context["common_exhausted"]:
        return problem, context, {}, {}
    assert problem is not None and greedy is not None
    results: dict[str, c12.SolveResult] = {}
    records: dict[str, dict] = {}
    reuse: dict[str, object] = {}
    milp_post_cache = None
    for arm in order:
        solver_start = time.perf_counter()
        if arm == "greedy":
            result = greedy
            solver_s = 0.0
            cache_record = {"source": "shared-common", "reset_wall_s": 0.0,
                            "common_baseline_entries": len(baseline),
                            "after_solve_entries": len(baseline),
                            "after_solve_sha256": baseline_sha}
        else:
            before_entries = len(law._mass_cache)
            reset_start = time.perf_counter()
            law._mass_cache.clear()
            law._mass_cache.update(baseline)
            reset_s = time.perf_counter() - reset_start
            if law._mass_cache != baseline:
                raise RuntimeError("C13 arm did not receive identical mass cache")
            cache_record = {"source": "common-baseline", "reset_wall_s": reset_s,
                            "before_reset_entries": before_entries,
                            "common_baseline_entries": len(baseline),
                            "after_reset_entries": len(law._mass_cache),
                            "after_reset_sha256": old_runner.mass_cache_sha256(law._mass_cache)}
            deadline = solver_start + max(0.0, cap_s - common_s)
            timer = c12.WorkClock(deadline, max_peak_bytes=MAX_PEAK)
            if arm == "completed_mask_dp":
                result = c13.completed_mask_dp(problem, timer, greedy.proposals)
            elif arm == "milp":
                result = c12.cached_highs_milp(problem, timer, greedy.proposals, reuse=reuse)
            elif arm == "completed_set_dp":
                result = c13.completed_set_dp(problem, timer, greedy.proposals)
            elif arm == "root_only_mask_dp":
                result = c13.root_only_mask_dp(problem, timer, greedy.proposals)
            else:
                raise AssertionError(arm)
            if arm == "milp":
                milp_post_cache = dict(law._mass_cache)
            cache_record["after_solve_entries"] = len(law._mass_cache)
            cache_record["after_solve_sha256"] = old_runner.mass_cache_sha256(law._mass_cache)
            solver_s = time.perf_counter() - solver_start
        guard_start = time.perf_counter()
        record = old_runner.solve_record(problem, result, common_s, solver_s, 0.0)
        record["timing"]["post_return_guard_wall_s"] = time.perf_counter() - guard_start
        for event in record["diagnostics"].get("first_strict_verified_improvement", {}).values():
            event["verified_report_elapsed_s"] = (
                common_s + event["verified_perf_counter_s"] - solver_start)
        record["mass_cache"] = cache_record
        records[arm] = record
        results[arm] = result
    context["_milp_reuse"] = reuse
    context["_milp_post_cache"] = milp_post_cache
    return problem, context, results, records


def output_bytes() -> int:
    return sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())


def cumulative_output_bytes() -> int:
    """The original 64 MiB science cap covers old C12 and new C13 outputs."""
    old = ROOT / "experiments" / "C12_REPORT_PLANNING"
    return (output_bytes() + sum(path.stat().st_size for path in old.rglob("*")
                                 if path.is_file()))


def checked_external_wall(ledger: dict) -> float:
    """Block subsequent contexts until executor wall for every run is saved."""
    if EXTERNAL_WALL_PATH.exists():
        receipt = json.loads(EXTERNAL_WALL_PATH.read_text(encoding="utf-8"))
    else:
        receipt = {"schema": "C13-B1/external-wall-v001", "attempts": []}
    if receipt.get("schema") != "C13-B1/external-wall-v001":
        raise RuntimeError("unknown external wall receipt schema")
    by_id = {}
    for row in receipt["attempts"]:
        run_id = row["run_id"]
        if run_id in by_id or row["external_wall_s"] < 0:
            raise RuntimeError("duplicate or negative executor wall charge")
        by_id[run_id] = row["external_wall_s"]
    total = 0.0
    for attempt in ledger["attempts"]:
        elapsed = by_id.get(attempt["run_id"])
        if elapsed is None:
            raise RuntimeError("prior C13 run lacks durable executor wall receipt")
        if elapsed + 1e-6 < attempt["process_wall_since_module_start_s"]:
            raise RuntimeError("executor wall is shorter than internal process wall")
        total += elapsed
    if set(by_id) != {row["run_id"] for row in ledger["attempts"]}:
        raise RuntimeError("external wall receipt refers to unknown attempts")
    return total


def preflight() -> dict:
    """One literal five-arm fixture; no generated C12 scientific context."""
    config()
    started = time.perf_counter()
    problem, context, results, records = run_arms(old_runner.literal_witness, 2, 4, 0)
    if problem is None or context["common_exhausted"] or set(results) != set(ARM_ORDER):
        raise RuntimeError("literal five-arm preflight incomplete")
    truth = c12.exhaustive_tiny(problem)
    for arm, result in results.items():
        for eps in c12.EPSILONS:
            c12.validate_state(problem, result.proposals[eps], eps)
            if result.proposals[eps].value_num != truth[eps].value_num:
                raise RuntimeError(f"literal objective mismatch: {arm}, {eps}")
    if not all(records[arm]["mass_cache"]["after_reset_sha256"] ==
               context["mass_cache_common_sha256"] for arm in ARM_ORDER
               if arm != "greedy"):
        raise RuntimeError("literal unequal cache baseline")
    context.pop("law")
    context.pop("_baseline")
    context.pop("_milp_reuse", None)
    context.pop("_milp_post_cache", None)
    context.pop("common_incumbent", None)
    payload = {
        "schema": "C13-B1/preflight-v001", "scope": "literal-four-pair-only",
        "scientific_contexts_constructed": 0,
        "context": context, "arms": records,
        "whole_process_cpu_s": time.process_time(),
        "process_wall_since_module_start_s": time.perf_counter() - PROCESS_WALL_START,
        "preflight_loop_wall_s": time.perf_counter() - started,
        "process_peak_resident_bytes": c12.process_peak_bytes(),
        "files": {item: file_receipt(ROOT / item) for item in SOURCE_PATHS},
        "dependencies": {item: file_receipt(ROOT / item) for item in DEPENDENCY_PATHS},
        "runtime": {"python": sys.version, "numpy": np.__version__,
                    "scipy": scipy.__version__, "platform": platform.platform()},
    }
    write_json(PREFLIGHT_PATH, payload)
    if payload["whole_process_cpu_s"] > 30 or output_bytes() > 8 * 1024**2:
        raise RuntimeError("C13B deterministic cap exceeded")
    return payload


def freeze_sources() -> dict:
    """Call only after hub source review; never overwrite a prior freeze."""
    config()
    if FREEZE_PATH.exists() or SNAPSHOT_DIR.exists():
        raise RuntimeError("C13 freeze already exists")
    receipt = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    if (receipt.get("schema") != "C13-B1/preflight-v001"
            or receipt.get("scientific_contexts_constructed") != 0):
        raise RuntimeError("accepted deterministic preflight missing")
    for item in SOURCE_PATHS:
        if receipt["files"].get(item) != file_receipt(ROOT / item):
            raise RuntimeError(f"stale C13 preflight source: {item}")
    for item in DEPENDENCY_PATHS:
        if receipt["dependencies"].get(item) != file_receipt(ROOT / item):
            raise RuntimeError(f"stale C13 preflight dependency: {item}")
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=False)
    snapshots = {}
    for item in (*SOURCE_PATHS, *DEPENDENCY_PATHS):
        destination = SNAPSHOT_DIR / item.replace("/", "__")
        destination.write_bytes((ROOT / item).read_bytes())
        snapshots[item] = file_receipt(destination)
        if snapshots[item]["sha256"] != file_sha256(ROOT / item):
            raise RuntimeError(f"C13 snapshot mismatch: {item}")
    freeze = {"schema": "C13-B1/source-freeze-v001",
              "sources": receipt["files"], "dependencies": receipt["dependencies"],
              "byte_snapshots": snapshots, "preflight": file_receipt(PREFLIGHT_PATH),
              "science_status_at_freeze": "unopened"}
    write_json(FREEZE_PATH, freeze)
    return freeze


def verify_release(path: Path, context_key: str) -> dict:
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError("C13 release receipt must be inside sole repository") from exc
    if not FREEZE_PATH.exists():
        raise RuntimeError("C13 source freeze missing")
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    for group in ("sources", "dependencies"):
        for item, recorded in freeze[group].items():
            if file_receipt(ROOT / item) != recorded:
                raise RuntimeError(f"C13 frozen file changed: {item}")
            if file_receipt(ROOT / freeze["byte_snapshots"][item]["path"]) != freeze["byte_snapshots"][item]:
                raise RuntimeError(f"C13 frozen snapshot changed: {item}")
    release = json.loads(path.read_text(encoding="utf-8"))
    if (release.get("approved") is not True
            or release.get("freeze_sha256") != file_sha256(FREEZE_PATH)
            or context_key not in release.get("released_context_keys", [])):
        raise RuntimeError("hash-bound C13 context release missing")
    if context_key != "SUPPORTIVE_62001_m16_c00":
        if (release.get("scope") != "C13-B1-campaign"
                or not release.get("first_context_accepted")
                or not (OUT / "C13B1_SUPPORTIVE_62001_m16_c00_a1_result.json").exists()):
            raise RuntimeError("C13 campaign requires root first-context continuation")
    elif release.get("scope") not in ("C13-B1-first-context", "C13-B1-campaign"):
        raise RuntimeError("C13 release scope invalid")
    return release


def _context_key(process: str, seed: int | None, m: int, index: int) -> str:
    return old_runner._context_key(process, seed, m, index)


def _check_grid(process: str, seed: int | None, m: int, index: int) -> int:
    if seed == 72001:
        raise ValueError("reserved seed 72001 remains unopened")
    base = json.loads((ROOT / config()["base_config_path"]).read_text(encoding="utf-8"))
    if process == "NULL":
        if (seed, m, index) != (None, 16, 0):
            raise ValueError("unregistered NULL context")
        return 0
    if (process not in ("SUPPORTIVE", "ADVERSE") or seed not in base["seeds"]
            or m not in base["processes"][process]["m"]
            or index not in base["context_indices"]):
        raise ValueError("unregistered C13 development context")
    return (base["seed_indices"][str(seed)] + index
            + base["scale_indices"][str(m)]) % len(ARM_ORDER)


def run_science_context(process: str, seed: int | None, m: int,
                        index: int, release_path: Path) -> dict:
    rotation = _check_grid(process, seed, m, index)
    key = _context_key(process, seed, m, index)
    release_path = release_path.resolve()
    verify_release(release_path, key)
    cfg = config()
    seen = key == "SUPPORTIVE_62001_m16_c00"
    if seen and file_sha256(ROOT / cfg["retained_native_file_path"]) != cfg["retained_native_file_sha256"]:
        raise RuntimeError("retained native file hash mismatch before attempt")
    if EXECUTION_PATH.exists():
        ledger = json.loads(EXECUTION_PATH.read_text(encoding="utf-8"))
    else:
        ledger = {"schema": "C13-B1/execution-v001", "attempts": [],
                  "c12_prior_cpu_conservative_s": cfg["c12_science_charge_before_c13"]["cpu_conservative_s"],
                  "c12_prior_external_wall_s": cfg["c12_science_charge_before_c13"]["external_wall_s"],
                  "c13_whole_process_cpu_s": 0.0,
                  "c13_internal_process_wall_s": 0.0,
                  "external_wall_s_pending_executor_receipt": True}
    prior_c13_external_wall = checked_external_wall(ledger)
    if any(row["context_key"] == key for row in ledger["attempts"]):
        raise RuntimeError("context already attempted; preserve and seek prospective repair")
    if (ledger["c12_prior_cpu_conservative_s"] + ledger["c13_whole_process_cpu_s"] >= 885
            or ledger["c12_prior_external_wall_s"] + prior_c13_external_wall >= 1785
            or c12.process_peak_bytes() > MAX_PEAK
            or cumulative_output_bytes() > MAX_OUTPUT):
        raise RuntimeError("C13 cumulative resource guard reached")
    attempt_id = len(ledger["attempts"]) + 1
    run_id = f"C13B1_{key}_a{attempt_id}"
    attempt = {"run_id": run_id, "context_key": key, "status": "running",
               "release": file_receipt(release_path)}
    ledger["attempts"].append(attempt)
    write_json(EXECUTION_PATH, ledger)
    result_path = OUT / f"{run_id}_result.json"
    context_start_cpu = time.process_time()
    context_start_wall = time.perf_counter()
    try:
        problem, context, results, arms = run_arms(
            lambda: old_runner.development_context(process, seed, m, index),
            m, m * m // 2, rotation)
        law = context.pop("law")
        native_meta = context.pop("native")
        descriptors = native_meta.pop("descriptors")
        baseline = context.pop("_baseline")
        reuse = context.pop("_milp_reuse", {})
        milp_post_cache = context.pop("_milp_post_cache", None)
        context.pop("common_incumbent", None)
        array_sha = hashlib.sha256(law.y.tobytes(order="C")).hexdigest()
        if seen:
            if array_sha != cfg["retained_native_y_sha256_c_order"]:
                raise RuntimeError("reconstructed native array hash mismatch")
            native_receipt = file_receipt(ROOT / cfg["retained_native_file_path"])
        else:
            native_path = OUT / f"{run_id}_native.npz"
            np.savez_compressed(native_path, y=law.y,
                                mass_num=np.asarray(law.mass_num, dtype=np.int64),
                                denominator=np.asarray(law.denominator),
                                areas=law.areas, **descriptors)
            native_receipt = file_receipt(native_path)
        payload = {
            "schema": "C13-B1/context-v001", "run_id": run_id,
            "context_key": key, "process": process, "seed": seed,
            "m": m, "context_index": index, "rotation": rotation,
            "adaptive_seen_context": seen, "common": context, "arms": arms,
            "native_metadata": native_meta, "native_file": native_receipt,
            "native_y_sha256_c_order": array_sha,
            "mass_num": list(law.mass_num), "mass_denominator": law.denominator,
            "source_freeze": file_receipt(FREEZE_PATH),
            "release": file_receipt(release_path), "reference": None,
            "runtime": {"python": sys.version, "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform()},
        }
        if problem is not None and not seen:
            option_path = OUT / f"{run_id}_options.npz"
            np.savez_compressed(option_path, **old_runner.option_arrays(problem))
            payload["option_file"] = file_receipt(option_path)
        if seen:
            old_result_path = ROOT / cfg["retained_reference_result_path"]
            old_result = json.loads(old_result_path.read_text(encoding="utf-8"))
            payload["reference"] = dict(old_result["reference"])
            payload["reference"]["provenance"] = {
                "source_result": file_receipt(old_result_path),
                "reused_only_under_identical_native_file_and_array_hashes": True,
                "previous_reference_wall_s": old_result["reference"].get("wall_s"),
                "new_reference_cpu_s": 0.0,
            }
        elif process == "SUPPORTIVE" and problem is not None:
            best = c12.EMPTY
            for result in results.values():
                candidate = result.proposals[PRIMARY]
                if c12.better(candidate, best, problem):
                    best = candidate
            ref_start = time.perf_counter()
            ref_cache = milp_post_cache if milp_post_cache is not None else baseline
            law._mass_cache.clear()
            law._mass_cache.update(ref_cache)
            ref_clock = c12.WorkClock(ref_start + 10.0, max_peak_bytes=MAX_PEAK)
            reference = c12.cached_highs_milp(problem, ref_clock,
                                               {PRIMARY: best}, (PRIMARY,), reuse=reuse)
            ref_state = reference.proposals[PRIMARY]
            c12.validate_state(problem, ref_state, PRIMARY)
            payload["reference"] = {
                "available": True, "complete": reference.complete,
                "status": reference.status,
                "incumbent": old_runner.state_record(problem, ref_state, PRIMARY),
                "lower_bound_num": ref_state.value_num,
                "upper_bound_num": reference.upper_bounds_num[PRIMARY],
                "numerically_optimal": (
                    reference.complete and reference.status == "optimal"
                    and reference.upper_bounds_num[PRIMARY] == ref_state.value_num
                    and bool(reference.diagnostics.get("solves"))
                    and all(row.get("primal_feasible") for row in
                            reference.diagnostics["solves"])),
                "wall_s": time.perf_counter() - ref_start,
                "diagnostics": reference.diagnostics,
                "mass_cache_source": ("timed-milp-post-arm" if milp_post_cache is not None
                                      else "common-baseline-no-timed-milp"),
            }
        elif process == "SUPPORTIVE":
            payload["reference"] = {"available": False,
                                    "reason": "common-compiler-incomplete"}
        if c12.process_peak_bytes() > MAX_PEAK or cumulative_output_bytes() > MAX_OUTPUT:
            raise RuntimeError("C13 cumulative memory/output cap reached after reference")
        if problem is not None:
            for arm in arms.values():
                for eps in c12.EPSILONS:
                    item = arm["proposals"][str(eps)]
                    if item["cost_native_supports"] > problem.budget:
                        raise RuntimeError("arm reported excess cost")
            upper = payload["reference"].get("upper_bound_num") if payload["reference"] else None
            if upper is not None and any(result.proposals[PRIMARY].value_num > upper
                                         for result in results.values()):
                raise RuntimeError("new feasible result contradicts retained reference bound")
        payload["common"]["solver_entry_status"] = (
            "all-five-entered" if len(arms) == len(ARM_ORDER) else "none-common-exhausted")
        payload["context_cpu_s"] = time.process_time() - context_start_cpu
        payload["context_wall_s"] = time.perf_counter() - context_start_wall
        payload["whole_process_cpu_s"] = time.process_time()
        payload["process_wall_since_module_start_s"] = time.perf_counter() - PROCESS_WALL_START
        payload["process_peak_resident_bytes"] = c12.process_peak_bytes()
        write_json(result_path, payload)
        attempt["status"] = "complete"
        attempt["result"] = file_receipt(result_path)
        attempt["native"] = native_receipt
        return payload
    except BaseException as exc:
        attempt["status"] = "failed"
        attempt["error_type"] = type(exc).__name__
        attempt["error"] = str(exc)
        failure_path = OUT / f"{run_id}_failure.json"
        write_json(failure_path, {"run_id": run_id, "error_type": type(exc).__name__,
                                  "error": str(exc), "traceback": traceback.format_exc()})
        attempt["failure"] = file_receipt(failure_path)
        raise
    finally:
        attempt["whole_process_cpu_s"] = time.process_time()
        attempt["process_wall_since_module_start_s"] = time.perf_counter() - PROCESS_WALL_START
        attempt["peak_process_resident_bytes"] = c12.process_peak_bytes()
        ledger["c13_whole_process_cpu_s"] += attempt["whole_process_cpu_s"]
        ledger["c13_internal_process_wall_s"] += attempt["process_wall_since_module_start_s"]
        ledger["cumulative_cpu_conservative_s"] = (
            ledger["c12_prior_cpu_conservative_s"] + ledger["c13_whole_process_cpu_s"])
        ledger["output_bytes"] = output_bytes()
        ledger["cumulative_c12_c13_output_bytes"] = cumulative_output_bytes()
        ledger["c13_external_wall_s_verified"] = prior_c13_external_wall
        ledger["cumulative_external_wall_s_verified_before_current"] = (
            ledger["c12_prior_external_wall_s"] + prior_c13_external_wall)
        ledger["external_wall_s_pending_executor_receipt"] = True
        ledger["checkpoint_due"] = (seen or ledger["c13_whole_process_cpu_s"] >= 90)
        attempt["caps_exhausted"] = (
            ledger["cumulative_cpu_conservative_s"] > 900
            or attempt["peak_process_resident_bytes"] > MAX_PEAK
            or ledger["cumulative_c12_c13_output_bytes"] > MAX_OUTPUT)
        write_json(EXECUTION_PATH, ledger)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--context", nargs=4,
                        metavar=("PROCESS", "SEED_OR_NONE", "M", "INDEX"))
    parser.add_argument("--release-receipt", type=Path)
    args = parser.parse_args()
    if args.preflight:
        result = preflight()
        print(json.dumps({"status": "literal-preflight-passed",
                          "preflight": file_receipt(PREFLIGHT_PATH),
                          "whole_process_cpu_s": result["whole_process_cpu_s"],
                          "process_peak_resident_bytes": result["process_peak_resident_bytes"]},
                         sort_keys=True, allow_nan=False))
    elif args.freeze:
        print(json.dumps(freeze_sources(), sort_keys=True, allow_nan=False))
    else:
        if args.release_receipt is None:
            parser.error("--context requires --release-receipt")
        process, seed_text, m_text, index_text = args.context
        seed = None if seed_text == "none" else int(seed_text)
        result = run_science_context(process, seed, int(m_text), int(index_text),
                                     args.release_receipt)
        print(json.dumps({"run_id": result["run_id"],
                          "common_exhausted": result["common"]["common_exhausted"],
                          "arms_completed": list(result["arms"]),
                          "first_context_checkpoint": result["adaptive_seen_context"]},
                         sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
