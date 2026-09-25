"""One authorized profile of saved C12 first-context common preparation."""

import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import sys
import time

ROOT = Path(r"C:\Users\fsy\Desktop\VirtualST_Methods")
sys.path.insert(0, str(ROOT))

import numpy as np
from src import c12_report_planner as planner

OUT = ROOT / "experiments" / "C12_REPORT_PLANNING"
INPUT = OUT / "SUPPORTIVE_62001_m16_c00_a1_native.npz"
RESULT = OUT / "first_context_diagnosis_v001.json"
REPORT = OUT / "first_context_diagnosis_v001.md"

if RESULT.exists() or REPORT.exists():
    raise RuntimeError("one-pass profile already exists; do not rerun")

with np.load(INPUT, allow_pickle=False) as saved:
    y = saved["y"].copy()
    masses = tuple(int(value) for value in saved["mass_num"])
    denominator = int(saved["denominator"])
    areas = saved["areas"].copy()

profile = cProfile.Profile()
start_wall = time.perf_counter()
start_cpu = time.process_time()
clock = planner.WorkClock(start_wall + 1.0, max_peak_bytes=512 * 1024**2)
native_wall = compile_wall = greedy_wall = None
native_cpu = compile_cpu = greedy_cpu = None
problem = common = None
error = None
profile.enable()
try:
    law = planner.NativeScenarios(y, masses, denominator, areas)
    after_native_wall = time.perf_counter()
    after_native_cpu = time.process_time()
    native_wall = after_native_wall - start_wall
    native_cpu = after_native_cpu - start_cpu
    problem = planner.compile_problem(16, law, 128, clock=clock)
    after_compile_wall = time.perf_counter()
    after_compile_cpu = time.process_time()
    compile_wall = after_compile_wall - after_native_wall
    compile_cpu = after_compile_cpu - after_native_cpu
    common = planner.joint_greedy(problem, clock)
    after_greedy_wall = time.perf_counter()
    after_greedy_cpu = time.process_time()
    greedy_wall = after_greedy_wall - after_compile_wall
    greedy_cpu = after_greedy_cpu - after_compile_cpu
except BaseException as exc:
    error = {"type": type(exc).__name__, "message": str(exc)}
finally:
    profile.disable()

common_end_wall = time.perf_counter()
common_end_cpu = time.process_time()
stats = pstats.Stats(profile)
top = []
for (filename, line, function), (primitive_calls, total_calls,
                                  own_cpu, cumulative_cpu, callers) in sorted(
        stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:30]:
    top.append({"file": filename, "line": line, "function": function,
                "primitive_calls": primitive_calls, "total_calls": total_calls,
                "own_profile_s": own_cpu, "cumulative_profile_s": cumulative_cpu})

receipt = {
    "schema": "C12-P1/first-context-diagnosis-v001",
    "scope": "one cProfile pass on saved first-context native array; no RNG/new worlds",
    "scientific_efficacy_timing": False,
    "input_npz": str(INPUT.relative_to(ROOT)).replace("\\", "/"),
    "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
    "frozen_planner_sha256": hashlib.sha256(
        (ROOT / "src/c12_report_planner.py").read_bytes()).hexdigest(),
    "clock_seconds": 1.0,
    "native_object_wall_s": native_wall,
    "native_object_cpu_s": native_cpu,
    "compile_wall_s": compile_wall,
    "compile_cpu_s": compile_cpu,
    "greedy_wall_s": greedy_wall,
    "greedy_cpu_s": greedy_cpu,
    "profiled_common_wall_s": common_end_wall - start_wall,
    "profiled_common_cpu_s": common_end_cpu - start_cpu,
    "clock_stop_reason": clock.stop_reason,
    "clock_checks": clock.checks,
    "problem_compiled": problem is not None,
    "greedy_complete": None if common is None else common.complete,
    "greedy_status": None if common is None else common.status,
    "greedy_transitions": None if common is None else common.transitions,
    "verified_partial_value_num_primary": (None if common is None else
                                            common.proposals[planner.EPSILONS[1]].value_num),
    "error": error,
    "profile_top_by_cumulative": top,
    "process_cpu_before_receipt_write_s": time.process_time(),
    "peak_process_resident_bytes": planner.process_peak_bytes(),
    "limit": "cProfile adds execution overhead, so this pass locates hotspots and is not a replacement one-second efficacy result. Saved NPZ loading and interpreter imports preceded the diagnostic one-second clock; total process resource accounting includes them.",
}
RESULT.write_text(json.dumps(receipt, indent=2, sort_keys=True,
                             allow_nan=False) + "\n", encoding="utf-8")

leaders = top[:8]
lines = [
    "# C12 first-context common-preparation diagnosis",
    "",
    "One cProfile pass reused the saved SUPPORTIVE 62001/m16/c00 native array. No new world or context was generated. This is diagnostic timing; cProfile overhead prevents using it as an efficacy result.",
    "",
    f"- Native object: {native_wall!r} wall s; compiler: {compile_wall!r} wall s; greedy: {greedy_wall!r} wall s.",
    f"- One-second clock: {clock.stop_reason}; compiled={problem is not None}; greedy complete={None if common is None else common.complete}; transitions={None if common is None else common.transitions}.",
    f"- Profiled common elapsed: {common_end_wall - start_wall:.6f} wall s, {common_end_cpu - start_cpu:.6f} CPU s.",
    "",
    "## Largest cumulative Python-profile entries",
    "",
]
for item in leaders:
    lines.append(f"- `{Path(item['file']).name}:{item['line']} {item['function']}`: "
                 f"{item['cumulative_profile_s']:.6f} cumulative profile s; "
                 f"{item['total_calls']} calls.")
lines += ["", "The frozen first-context efficacy record remains unchanged. See the JSON for all timings, source/input hashes and the complete top-30 profile list.", ""]
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"result": str(RESULT), "report": str(REPORT),
                  "total_process_cpu_s": time.process_time(),
                  "profiled_common_wall_s": receipt["profiled_common_wall_s"],
                  "compile_wall_s": compile_wall, "greedy_wall_s": greedy_wall,
                  "greedy_transitions": receipt["greedy_transitions"],
                  "clock_stop_reason": clock.stop_reason}, allow_nan=False))
