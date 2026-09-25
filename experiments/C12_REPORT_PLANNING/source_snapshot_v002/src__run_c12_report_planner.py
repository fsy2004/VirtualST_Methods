"""C12-P1 known-law report-planning runner.

Only --preflight constructs the literal four-pair desk witness. Generated
development contexts require a hash-bound hub release receipt and are run
one at a time so the first-context checkpoint cannot be skipped.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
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
from scipy.optimize._highspy import _core as _bundled_highs_core  # import outside report-layer timing

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import c12_report_planner as planner

OUT = ROOT / "experiments" / "C12_REPORT_PLANNING"
CONFIG_PATH = OUT / "config_v002.json"
FREEZE_PATH = OUT / "source_freeze_v002.json"
SNAPSHOT_DIR = OUT / "source_snapshot_v002"
PREFLIGHT_PATH = OUT / "preflight_v002.json"
EXECUTION_PATH = OUT / "execution_v002.json"
SOURCE_PATHS = (
    "src/c12_report_planner.py", "src/run_c12_report_planner.py",
    "tests/test_c12_report_planner.py", "experiments/C12_REPORT_PLANNING/config_v002.json",
)
ARM_ORDER = ("mask_dp", "milp", "set_dp", "greedy")
PRIMARY = Fraction(1, 20)
MAX_PEAK = 512 * 1024**2
MAX_OUTPUT = 64 * 1024**2


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_receipt(path: Path) -> dict[str, object]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(path), "bytes": path.stat().st_size}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def config() -> dict:
    result = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if result["schema"] != "C12-P1/config-v002":
        raise RuntimeError("unknown C12 config schema")
    path = ROOT / result["method_path"]
    if file_sha256(path) != result["method_sha256"]:
        raise RuntimeError("frozen C12 method hash mismatch")
    return result


def freeze_sources() -> dict:
    """Snapshot implementation hashes after deterministic acceptance only."""
    cfg = config()
    if FREEZE_PATH.exists() or SNAPSHOT_DIR.exists():
        raise RuntimeError("source freeze or snapshot already exists; never overwrite it")
    preflight_path = PREFLIGHT_PATH
    if not preflight_path.exists():
        raise RuntimeError("three-rotation literal preflight must pass before freeze")
    preflight_receipt = json.loads(preflight_path.read_text(encoding="utf-8"))
    if (preflight_receipt.get("schema") != "C12-P1/preflight-v002"
            or preflight_receipt.get("science_contexts_constructed") != 0
            or len(preflight_receipt.get("timing_repetitions", [])) != 3
            or preflight_receipt.get("process_cpu_s", float("inf")) > 60):
        raise RuntimeError("literal preflight receipt is incomplete")
    for item in SOURCE_PATHS:
        if preflight_receipt["files"].get(item) != file_receipt(ROOT / item):
            raise RuntimeError(f"preflight is stale for {item}; rerun it before freeze")
    snapshot_paths = (cfg["method_path"], cfg["clarification_path"], *SOURCE_PATHS)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=False)
    snapshots: dict[str, dict[str, object]] = {}
    for item in snapshot_paths:
        source = ROOT / item
        destination = SNAPSHOT_DIR / item.replace("/", "__")
        destination.write_bytes(source.read_bytes())
        snapshot = file_receipt(destination)
        if snapshot["sha256"] != file_sha256(source):
            raise RuntimeError(f"byte snapshot differs from source: {item}")
        snapshots[item] = snapshot
    receipt = {
        "schema": "C12-P1/source-freeze-v002",
        "method": file_receipt(ROOT / cfg["method_path"]),
        "clarification": file_receipt(ROOT / cfg["clarification_path"]),
        "sources": {item: file_receipt(ROOT / item) for item in SOURCE_PATHS},
        "byte_snapshots": snapshots,
        "preflight": file_receipt(preflight_path),
        "science_status_at_freeze": "unopened",
    }
    write_json(FREEZE_PATH, receipt)
    return receipt


def verify_release(release_path: Path) -> dict:
    try:
        release_path.resolve().relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError("hub release receipt must be inside this repository") from exc
    if not FREEZE_PATH.exists():
        raise RuntimeError("source freeze missing")
    receipt = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    for item, recorded in receipt["sources"].items():
        if file_receipt(ROOT / item) != recorded:
            raise RuntimeError(f"source changed after freeze: {item}")
    for item, recorded in receipt["byte_snapshots"].items():
        if file_receipt(ROOT / recorded["path"]) != recorded:
            raise RuntimeError(f"frozen byte snapshot changed: {item}")
        if file_sha256(ROOT / item) != recorded["sha256"]:
            raise RuntimeError(f"source differs from frozen byte snapshot: {item}")
    cfg = config()
    if file_receipt(ROOT / cfg["method_path"]) != receipt["method"]:
        raise RuntimeError("method changed after freeze")
    if file_receipt(ROOT / cfg["clarification_path"]) != receipt["clarification"]:
        raise RuntimeError("clarification changed after freeze")
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if (release.get("approved") is not True
            or release.get("scope") != "C12-P1-development"
            or release.get("freeze_sha256") != file_sha256(FREEZE_PATH)):
        raise RuntimeError("explicit hash-bound C12 hub science release missing")
    return release


def literal_witness() -> tuple[planner.NativeScenarios, dict]:
    """The public 4-pair .94/.03/.03 witness, with no RNG or development seed."""
    a = np.ones((3, 4), dtype=np.float64)
    b = np.full((3, 4), 1.5, dtype=np.float64)
    a[1, :2] = a[2, 2:] = 0.25
    b[1, :2] = b[2, 2:] = 0.25
    y = native_from_amplitudes(a, b)
    law = planner.NativeScenarios(y, (94, 3, 3), 100,
                                  np.ones(8, dtype=np.int64))
    return law, {"kind": "literal-four-pair", "rng": None}


def native_from_amplitudes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("amplitude arrays must be world-by-pair matched")
    y = np.empty((a.shape[0], 2 * a.shape[1], 2), dtype=np.float64)
    y[:, 0::2, 0], y[:, 1::2, 0] = 2 + a, 2 - a
    y[:, 0::2, 1], y[:, 1::2, 1] = 3 + b, 3 - b
    return y


def development_context(process: str, seed: int | None, m: int,
                        context_index: int) -> tuple[planner.NativeScenarios, dict]:
    """Prospective frozen generator. Call only after verify_release.

    The caller checks the fixed process/seed/m/index grid. The descriptor
    arrays are saved with Y so every draw and native truth can be replayed.
    """
    n = m * m
    if process == "NULL":
        if (seed, m, context_index) != (None, 16, 0):
            raise ValueError("NULL is one exact image-independent m=16 law")
        a = np.array([[1.0] * n, [0.25] * n], dtype=np.float64)
        b = np.array([[1.5] * n, [0.25] * n], dtype=np.float64)
        return (planner.NativeScenarios(native_from_amplitudes(a, b),
                                        (1, 1), 2, np.ones(2 * n, dtype=np.int64)),
                {"process": "NULL", "seed_sequence": None,
                 "draws": "none", "descriptors": {}})
    process_id = {"SUPPORTIVE": 0, "ADVERSE": 1}.get(process)
    if process_id is None or seed not in (62001, 62002):
        raise ValueError("unregistered development process or seed")
    if m not in ((16, 32) if process == "SUPPORTIVE" else (32,)):
        raise ValueError("unregistered process scale")
    if context_index not in range(8):
        raise ValueError("context index must be 0..7")
    entropy = [seed, process_id, m, context_index]
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    k = 16 if process == "SUPPORTIVE" else 32
    a = np.ones((k + 1, n), dtype=np.float64)
    b = np.full((k + 1, n), 1.5, dtype=np.float64)
    descriptors: dict[str, object] = {}
    if process == "SUPPORTIVE":
        radii = (m / 8, m / 4, 3 * m / 8)
        x, y = np.indices((m, m), dtype=np.int32)
        draws = np.empty((k, 3), dtype=np.int32)
        for s in range(1, k + 1):
            cx = int(generator.integers(0, m))
            cy = int(generator.integers(0, m))
            radius_index = int(generator.integers(0, 3))
            draws[s - 1] = (cx, cy, radius_index)
        # Freeze every X descriptor before constructing any native world.
        for s in range(1, k + 1):
            cx, cy, radius_index = (int(value) for value in draws[s - 1])
            radius_sq = radii[radius_index] ** 2
            c_affected = (x - cx) ** 2 + (y - cy) ** 2 <= radius_sq
            h_affected = (x - (m - 1 - cx)) ** 2 + (y - cy) ** 2 <= radius_sq
            a[s, c_affected.reshape(-1, order="C")] = 0.25
            b[s, h_affected.reshape(-1, order="C")] = 0.25
        descriptors = {"supportive_centers_radius_indices": draws,
                       "radii": np.asarray(radii, dtype=np.float64)}
    else:
        c_masks = np.empty((k, n), dtype=np.uint8)
        h_masks = np.empty((k, n), dtype=np.uint8)
        for s in range(1, k + 1):
            c_affected = generator.random((m, m)) < 0.25
            h_affected = generator.random((m, m)) < 0.25
            c_masks[s - 1] = c_affected.reshape(-1, order="C")
            h_masks[s - 1] = h_affected.reshape(-1, order="C")
            a[s, c_masks[s - 1].astype(bool)] = 0.25
            b[s, h_masks[s - 1].astype(bool)] = 0.25
        descriptors = {"adverse_C_affected": c_masks,
                       "adverse_H_affected": h_masks}
    masses = (7 * (40 if k == 16 else 80),) + tuple(
        3 * (1 + ((s - 1) % 4)) for s in range(1, k + 1))
    denominator = 400 if k == 16 else 800
    law = planner.NativeScenarios(native_from_amplitudes(a, b), masses,
                                  denominator, np.ones(2 * n, dtype=np.int64))
    return law, {"process": process, "seed_sequence": entropy,
                 "bit_generator": "PCG64", "draws": "saved descriptors",
                 "descriptors": descriptors}


def rotated_arms(rotation: int) -> tuple[str, ...]:
    offset = rotation % len(ARM_ORDER)
    return ARM_ORDER[offset:] + ARM_ORDER[:offset]


def state_record(problem: planner.Problem, state: planner.State,
                 epsilon: Fraction) -> dict:
    planner.validate_state(problem, state, epsilon)
    law = problem.law
    type_num = {"C": 0, "H": 0}
    nonleaf_num = 0
    selected = []
    for path, kind in state.selected:
        option = problem.option(path, kind)
        node = problem.nodes[path]
        if kind == "CH":
            type_num["C"] += problem.option(path, "C").value_num
            type_num["H"] += problem.option(path, "H").value_num
        else:
            type_num[kind] += option.value_num
        if not node.leaf:
            nonleaf_num += option.value_num
        selected.append({"path": path, "bounds_half_open": list(node.bounds),
                         "kind": kind, "question_ids": list(option.question_ids),
                         "native_supports": [slot for j in node.columns
                                             for slot in (2 * j, 2 * j + 1)]})
    question_count = sum(2 if row["kind"] == "CH" else 1 for row in selected)
    risk_num = law.mask_mass(state.mask)
    return {
        "epsilon_num_den": [epsilon.numerator, epsilon.denominator],
        "selected": selected, "report_code": problem.report_code(state.selected),
        "cost_native_supports": state.cost, "joint_failure_mask": state.mask,
        "joint_failure_mass_num": risk_num,
        "joint_failure_mass_den": law.denominator,
        "completely_correct_mass_num": law.denominator - risk_num,
        "expected_correct_questions_num": state.value_num,
        "expected_correct_questions_den": law.denominator,
        "expected_false_questions_num": question_count * law.denominator - state.value_num,
        "expected_false_questions_den": law.denominator,
        "distinct_question_count": question_count,
        "expected_C_num": type_num["C"], "expected_H_num": type_num["H"],
        "expected_nonleaf_num": nonleaf_num,
    }


def solve_record(problem: planner.Problem, result: planner.SolveResult,
                 common_s: float, solver_s: float, guard_s: float) -> dict:
    proposals = {str(epsilon): state_record(problem, result.proposals[epsilon], epsilon)
                 for epsilon in planner.EPSILONS}
    return {
        "complete": result.complete, "status": result.status,
        "proposals": proposals, "states": result.states,
        "transitions": result.transitions, "cache_hits": result.cache_hits,
        "upper_bounds_num": {str(k): v for k, v in result.upper_bounds_num.items()},
        "diagnostics": result.diagnostics,
        "timing": {"common_charged_wall_s": common_s,
                   "solver_specific_wall_s": solver_s,
                   "total_report_layer_charged_wall_s": common_s + solver_s,
                   "post_return_guard_wall_s": guard_s,
                   "overrun_s": max(0.0, common_s + solver_s - 1.0)},
        "peak_process_resident_bytes": planner.process_peak_bytes(),
    }


def mass_cache_sha256(cache: dict[int, int]) -> str:
    encoded = json.dumps(sorted(cache.items()), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def run_arms(builder: Callable[[], tuple[planner.NativeScenarios, dict]],
             m: int, budget: int, rotation: int,
             cap_s: float = 1.0) -> tuple[planner.Problem | None, dict,
                                          dict[str, planner.SolveResult], dict]:
    """Charge the same common time to all four independent arm deadlines."""
    start = time.perf_counter()
    common_clock = planner.WorkClock(start + cap_s, max_peak_bytes=MAX_PEAK)
    law, descriptors = builder()
    try:
        problem = planner.compile_problem(m, law, budget, clock=common_clock)
        common = planner.joint_greedy(problem, common_clock)
    except TimeoutError:
        problem = None
        common = None
    # The copy itself is part of common preprocessing. Every timed arm sees
    # this identical lookup baseline, irrespective of Latin rotation.
    mass_cache_baseline = dict(law._mass_cache)
    baseline_sha = mass_cache_sha256(mass_cache_baseline)
    common_s = time.perf_counter() - start
    order = rotated_arms(rotation)
    context = {"rotation": rotation, "arm_order": list(order),
               "common_wall_s": common_s,
               "common_exhausted": problem is None or common is None
               or not common.complete or common_s >= cap_s,
               "common_stop_reason": common_clock.stop_reason,
               "mass_cache_policy": "common-baseline-reset-per-nongreedy-arm-v002",
               "mass_cache_common_entries": len(mass_cache_baseline),
               "mass_cache_common_sha256": baseline_sha,
               "native": descriptors, "law": law}
    context["_mass_cache_baseline"] = mass_cache_baseline
    if context["common_exhausted"]:
        context["common_incumbent"] = common
        return problem, context, {}, {}
    assert problem is not None and common is not None
    initial = common.proposals
    results: dict[str, planner.SolveResult] = {}
    records: dict = {}
    milp_reuse: dict[str, object] = {}
    milp_post_cache: dict[int, int] | None = None
    for arm in order:
        solver_start = time.perf_counter()
        if arm == "greedy":
            result = common
            specific_s = 0.0
            cache_receipt = {"source": "shared-common", "reset_wall_s": 0.0,
                             "common_baseline_entries": len(mass_cache_baseline),
                             "after_solve_entries": len(mass_cache_baseline),
                             "after_solve_sha256": baseline_sha}
        else:
            pre_reset_entries = len(law._mass_cache)
            reset_start = time.perf_counter()
            law._mass_cache.clear()
            law._mass_cache.update(mass_cache_baseline)
            reset_s = time.perf_counter() - reset_start
            if law._mass_cache != mass_cache_baseline:
                raise RuntimeError("mass lookup failed identical arm reset")
            cache_receipt = {"source": "common-baseline",
                             "reset_wall_s": reset_s,
                             "before_reset_entries": pre_reset_entries,
                             "common_baseline_entries": len(mass_cache_baseline),
                             "after_reset_entries": len(law._mass_cache),
                             "after_reset_sha256": mass_cache_sha256(law._mass_cache)}
            deadline = solver_start + max(0.0, cap_s - common_s)
            clock = planner.WorkClock(deadline, max_peak_bytes=MAX_PEAK)
            if arm == "mask_dp":
                result = planner.sparse_mask_dp(problem, clock, initial)
            elif arm == "milp":
                result = planner.cached_highs_milp(problem, clock, initial,
                                                   reuse=milp_reuse)
            elif arm == "set_dp":
                result = planner.scenario_envelope_dp(problem, clock, initial)
            else:
                raise AssertionError(arm)
            if arm == "milp":
                # Count the reference cache capture against timed MILP.
                milp_post_cache = dict(law._mass_cache)
            cache_receipt["after_solve_entries"] = len(law._mass_cache)
            cache_receipt["after_solve_sha256"] = mass_cache_sha256(law._mass_cache)
            specific_s = time.perf_counter() - solver_start
        guard_start = time.perf_counter()
        record = solve_record(problem, result, common_s, specific_s, 0.0)
        guard_s = time.perf_counter() - guard_start
        record["timing"]["post_return_guard_wall_s"] = guard_s
        record["mass_cache"] = cache_receipt
        records[arm] = record
        results[arm] = result
    context["milp_reuse"] = milp_reuse
    context["_mass_cache_milp_post"] = milp_post_cache
    return problem, context, results, records


def option_arrays(problem: planner.Problem) -> dict[str, np.ndarray]:
    options = sorted(problem.all_options(),
                     key=lambda o: problem.option_bits[(o.node_path, o.kind)])
    return {
        "option_path": np.asarray([o.node_path for o in options], dtype="U24"),
        "option_kind": np.asarray([o.kind for o in options], dtype="U2"),
        "option_bounds": np.asarray([problem.nodes[o.node_path].bounds for o in options],
                                    dtype=np.int32),
        "option_cost": np.asarray([o.cost for o in options], dtype=np.int32),
        "option_failure_mask": np.asarray([o.fail_mask for o in options], dtype=np.uint64),
        "option_value_num": np.asarray([o.value_num for o in options], dtype=np.int64),
    }


def output_bytes() -> int:
    return sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())


def preflight() -> dict:
    config()
    started = time.perf_counter()
    cpu_start = time.process_time()
    rotations = []
    for rotation in (0, 1, 2):
        problem, context, results, records = run_arms(literal_witness, 2, 4, rotation)
        if problem is None or context["common_exhausted"]:
            raise RuntimeError(f"literal preflight common exhaustion in rotation {rotation}")
        witness = planner.State(4, 0b010, 388,
                                (("00", "CH"), ("01", "CH")))
        planner.validate_state(problem, witness, PRIMARY)
        if set(results) != set(ARM_ORDER):
            raise RuntimeError("literal preflight missing an arm")
        starts = records["milp"]["diagnostics"].get("starts", [])
        if len(starts) != 4 or not all(item.get("accepted") for item in starts):
            raise RuntimeError("literal preflight did not submit four accepted MIP starts")
        if not all(result.proposals[PRIMARY].value_num == 388
                   for result in results.values()):
            raise RuntimeError("literal preflight failed exact shared-risk optimum")
        for arm in ("mask_dp", "milp", "set_dp"):
            receipt = records[arm]["mass_cache"]
            if (receipt["source"] != "common-baseline"
                    or receipt["after_reset_entries"] !=
                    context["mass_cache_common_entries"]
                    or receipt["after_reset_sha256"] !=
                    context["mass_cache_common_sha256"]):
                raise RuntimeError("literal preflight mass-cache fairness failed")
        context.pop("milp_reuse", None)
        context.pop("_mass_cache_baseline", None)
        context.pop("_mass_cache_milp_post", None)
        context.pop("law", None)
        rotations.append({"rotation": rotation, "context": context, "arms": records})
        if time.process_time() - cpu_start > 60:
            raise RuntimeError("preflight exceeds 60 process-CPU seconds")
    payload = {
        "schema": "C12-P1/preflight-v002", "scope": "literal-four-pair-only",
        "science_contexts_constructed": 0, "timing_repetitions": rotations,
        "process_cpu_s": time.process_time() - PROCESS_CPU_START,
        "preflight_loop_cpu_s": time.process_time() - cpu_start,
        "process_wall_s": time.perf_counter() - PROCESS_WALL_START,
        "preflight_loop_wall_s": time.perf_counter() - started,
        "process_peak_resident_bytes": planner.process_peak_bytes(),
        "runtime": {"python": sys.version, "numpy": np.__version__,
                    "scipy": scipy.__version__, "platform": platform.platform()},
        "files": {item: file_receipt(ROOT / item) for item in SOURCE_PATHS},
    }
    if payload["process_cpu_s"] > 60:
        raise RuntimeError("preflight exceeds 60 process-CPU seconds including startup")
    write_json(PREFLIGHT_PATH, payload)
    if output_bytes() > MAX_OUTPUT:
        raise RuntimeError("C12 output cap exceeded by preflight")
    return payload


def _context_key(process: str, seed: int | None, m: int, index: int) -> str:
    return ("NULL_exact_m16" if process == "NULL" else
            f"{process}_{seed}_m{m}_c{index:02d}")


def _check_grid(process: str, seed: int | None, m: int, index: int) -> int:
    cfg = config()
    if process == "NULL":
        if (seed, m, index) != (None, 16, 0):
            raise ValueError("unregistered NULL context")
        return 0
    if seed not in cfg["seeds"] or process not in ("SUPPORTIVE", "ADVERSE"):
        raise ValueError("unregistered development seed/process")
    if m not in cfg["processes"][process]["m"] or index not in cfg["context_indices"]:
        raise ValueError("unregistered scale/context")
    return (cfg["seed_indices"][str(seed)] + index
            + cfg["scale_indices"][str(m)]) % 4


def _best_primary(problem: planner.Problem,
                  results: dict[str, planner.SolveResult]) -> planner.State:
    best = planner.EMPTY
    for result in results.values():
        candidate = result.proposals[PRIMARY]
        if planner.better(candidate, best, problem):
            best = candidate
    planner.validate_state(problem, best, PRIMARY)
    return best


def run_science_context(process: str, seed: int | None, m: int,
                        index: int, release_path: Path) -> dict:
    release_path = release_path.resolve()
    verify_release(release_path)
    if seed == 72001:
        raise ValueError("72001 is reserved and unopened in C12-P1 development")
    rotation = _check_grid(process, seed, m, index)
    key = _context_key(process, seed, m, index)
    if EXECUTION_PATH.exists():
        ledger = json.loads(EXECUTION_PATH.read_text(encoding="utf-8"))
        if ledger["release"] != file_receipt(release_path):
            raise RuntimeError("science release changed within one execution ledger")
    else:
        ledger = {"schema": "C12-P1/execution-v002", "attempts": [],
                  "science_cpu_s": 0.0, "science_wall_s": 0.0,
                  "peak_process_resident_bytes": 0,
                  "output_bytes": output_bytes(),
                  "release": file_receipt(release_path)}
    if any(row["context_key"] == key for row in ledger["attempts"]):
        raise RuntimeError("context already attempted; explicit repair lineage required")
    # A fresh invocation can consume startup, three arm searches and a
    # separate ten-second reference. Stop conservatively near the totals.
    if (ledger["science_cpu_s"] >= 885 or ledger["science_wall_s"] >= 1785
            or ledger["peak_process_resident_bytes"] > MAX_PEAK
            or ledger["output_bytes"] > MAX_OUTPUT):
        raise RuntimeError("scientific resource cap already exhausted")
    attempt_id = len(ledger["attempts"]) + 1
    attempt = {"attempt_id": attempt_id, "context_key": key,
               "status": "running", "release_sha256": file_sha256(release_path)}
    ledger["attempts"].append(attempt)
    write_json(EXECUTION_PATH, ledger)
    context_start_wall = time.perf_counter()
    context_start_cpu = time.process_time()
    result_path = OUT / f"{key}_a{attempt_id}_result.json"
    try:
        problem, common, arm_results, arms = run_arms(
            lambda: development_context(process, seed, m, index),
            m, m * m // 2, rotation)
        law = common.pop("law")
        reuse = common.pop("milp_reuse", {})
        baseline_cache = common.pop("_mass_cache_baseline")
        milp_post_cache = common.pop("_mass_cache_milp_post", None)
        common_incumbent = common.pop("common_incumbent", None)
        native_meta = common.pop("native")
        descriptors = native_meta.pop("descriptors")
        native_path = OUT / f"{key}_a{attempt_id}_native.npz"
        np.savez_compressed(native_path, y=law.y, mass_num=np.asarray(law.mass_num,
                            dtype=np.int64), denominator=np.asarray(law.denominator),
                            areas=law.areas, **descriptors)
        payload = {
            "schema": "C12-P1/context-v002", "context_key": key,
            "process": process, "seed": seed, "m": m, "context_index": index,
            "rotation": rotation, "common": common,
            "runtime": {"python": sys.version, "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform(),
                        "numerical_thread_environment": {
                            name: os.environ[name] for name in (
                                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}},
            "native_metadata": native_meta,
            "native_file": file_receipt(native_path),
            "native_y_sha256_c_order": hashlib.sha256(
                law.y.tobytes(order="C")).hexdigest(),
            "mass_num": list(law.mass_num), "mass_denominator": law.denominator,
            "arms": arms, "reference": None,
            "source_freeze": file_receipt(FREEZE_PATH),
            "release": file_receipt(release_path),
        }
        if problem is not None:
            options_path = OUT / f"{key}_a{attempt_id}_options.npz"
            np.savez_compressed(options_path, **option_arrays(problem))
            payload["option_file"] = file_receipt(options_path)
        if planner.process_peak_bytes() > MAX_PEAK or output_bytes() > MAX_OUTPUT:
            raise RuntimeError("C12 memory or output cap reached before reference")
        if process == "SUPPORTIVE" and problem is None:
            payload["reference"] = {"available": False,
                                    "reason": "common-compiler-incomplete"}
        elif process == "SUPPORTIVE":
            assert problem is not None
            # The reference remains required even if common greedy exhausted
            # the one-second arm quota. A partial common incumbent is usable
            # only if the planner verified it before its own deadline.
            reference_seeds = dict(arm_results)
            if (common_incumbent is not None
                    and common_incumbent.proposals.get(PRIMARY) is not None):
                reference_seeds["common_partial"] = common_incumbent
            best = _best_primary(problem, reference_seeds)
            reference_start = time.perf_counter()
            reference_cache = (milp_post_cache if milp_post_cache is not None
                               else baseline_cache)
            reference_cache_source = ("timed-milp-post-arm" if milp_post_cache is not None
                                      else "common-baseline-no-timed-milp")
            pre_reset_entries = len(law._mass_cache)
            reset_start = time.perf_counter()
            law._mass_cache.clear()
            law._mass_cache.update(reference_cache)
            reset_s = time.perf_counter() - reset_start
            if law._mass_cache != reference_cache:
                raise RuntimeError("reference mass lookup reset failed")
            reference_cache_sha = mass_cache_sha256(law._mass_cache)
            reference_clock = planner.WorkClock(reference_start + 10.0,
                                                max_peak_bytes=MAX_PEAK)
            reference = planner.cached_highs_milp(
                problem, reference_clock, {PRIMARY: best}, epsilons=(PRIMARY,),
                reuse=reuse)
            reference_s = time.perf_counter() - reference_start
            candidate = reference.proposals[PRIMARY]
            planner.validate_state(problem, candidate, PRIMARY)
            bounds = reference.upper_bounds_num.get(PRIMARY)
            payload["reference"] = {
                "available": True,
                "complete": reference.complete,
                "status": reference.status,
                "incumbent": state_record(problem, candidate, PRIMARY),
                "lower_bound_num": candidate.value_num,
                "upper_bound_num": bounds,
                "numerically_optimal": (reference.complete and
                                        bounds == candidate.value_num and
                                        reference.status == "optimal"),
                "wall_s": reference_s,
                "diagnostics": reference.diagnostics,
                "reused_milp_template": bool(reference.diagnostics.get("model_reused")),
                "timed_arm_comparisons_complete": len(arm_results) == 4,
                "mass_cache": {"source": reference_cache_source,
                               "reset_wall_s": reset_s,
                               "before_reset_entries": pre_reset_entries,
                               "after_reset_entries": len(reference_cache),
                               "after_reset_sha256": reference_cache_sha,
                               "after_solve_entries": len(law._mass_cache)},
            }
        payload["process_cpu_s"] = time.process_time() - PROCESS_CPU_START
        payload["context_cpu_s"] = time.process_time() - context_start_cpu
        payload["context_wall_s"] = time.perf_counter() - context_start_wall
        payload["process_peak_resident_bytes"] = planner.process_peak_bytes()
        write_json(result_path, payload)
        attempt["status"] = "complete"
        attempt["result"] = file_receipt(result_path)
        attempt["native"] = file_receipt(native_path)
        return payload
    except BaseException as exc:
        attempt["status"] = "failed"
        attempt["error_type"] = type(exc).__name__
        attempt["error"] = str(exc)
        failure_path = OUT / f"{key}_a{attempt_id}_failure.json"
        write_json(failure_path, {"context_key": key, "attempt_id": attempt_id,
                                  "error_type": type(exc).__name__, "error": str(exc),
                                  "traceback": traceback.format_exc()})
        attempt["failure"] = file_receipt(failure_path)
        raise
    finally:
        attempt["process_cpu_s"] = time.process_time() - PROCESS_CPU_START
        attempt["process_wall_s"] = time.perf_counter() - PROCESS_WALL_START
        attempt["peak_process_resident_bytes"] = planner.process_peak_bytes()
        ledger["science_cpu_s"] += attempt["process_cpu_s"]
        ledger["science_wall_s"] += attempt["process_wall_s"]
        ledger["peak_process_resident_bytes"] = max(
            ledger["peak_process_resident_bytes"],
            attempt["peak_process_resident_bytes"])
        ledger["output_bytes"] = output_bytes()
        attempt["checkpoint_due"] = (attempt_id == 1 or
                                      ledger["science_cpu_s"] >= 90)
        attempt["caps_exhausted"] = (
            ledger["science_cpu_s"] > 900 or ledger["science_wall_s"] > 1800
            or ledger["peak_process_resident_bytes"] > MAX_PEAK
            or ledger["output_bytes"] > MAX_OUTPUT)
        write_json(EXECUTION_PATH, ledger)
        # Include the final ledger bytes in the output total itself. The
        # decimal width can change once at a digit boundary.
        for _ in range(3):
            actual_bytes = output_bytes()
            if ledger["output_bytes"] == actual_bytes:
                break
            ledger["output_bytes"] = actual_bytes
            attempt["caps_exhausted"] = (
                ledger["science_cpu_s"] > 900 or ledger["science_wall_s"] > 1800
                or ledger["peak_process_resident_bytes"] > MAX_PEAK
                or actual_bytes > MAX_OUTPUT)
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
        report = preflight()
        print(json.dumps({"status": "literal-preflight-passed",
                          "report": file_receipt(PREFLIGHT_PATH),
                          "process_cpu_s": report["process_cpu_s"],
                          "process_wall_s": report["process_wall_s"],
                          "process_peak_resident_bytes": report[
                              "process_peak_resident_bytes"],
                          "rotations": [row["rotation"] for row in report[
                              "timing_repetitions"]]}, sort_keys=True,
                         allow_nan=False))
    elif args.freeze:
        print(json.dumps(freeze_sources(), sort_keys=True, allow_nan=False))
    else:
        if args.release_receipt is None:
            parser.error("--context requires explicit --release-receipt")
        process, seed_text, m_text, index_text = args.context
        seed = None if seed_text == "none" else int(seed_text)
        result = run_science_context(process, seed, int(m_text),
                                     int(index_text), args.release_receipt)
        print(json.dumps({"context_key": result["context_key"],
                          "common_exhausted": result["common"]["common_exhausted"],
                          "primary_value_num": {arm: row["proposals"][str(PRIMARY)][
                              "expected_correct_questions_num"]
                              for arm, row in result["arms"].items()},
                          "checkpoint_due": len(json.loads(EXECUTION_PATH.read_text(
                              encoding="utf-8"))["attempts"]) == 1},
                         sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
