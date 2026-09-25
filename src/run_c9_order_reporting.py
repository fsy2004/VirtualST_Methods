"""C9C frozen artificial development runner. Run --preflight before --block.

This script owns only experiments/C9_ORDER_REPORTS. It does not open seed 41001.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import time
import traceback

PROCESS_WALL_START = time.perf_counter()

for _thread_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_key] = "1"

import numpy as np
import scipy

import c9_order_reporting as c9


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "C9_ORDER_REPORTS"
LINEAGE_V1 = OUT / "lineage_v1"
CONFIG = OUT / "config.json"
EXECUTION = OUT / "execution.json"
SOURCE_PATHS = (
    "src/c9_order_reporting.py", "src/run_c9_order_reporting.py",
    "tests/test_c9_order_reporting.py",
)
PROTOCOL_PATHS = (
    "workstreams/method_innovation/C9_METHOD_REVISION_v001.md",
    "workstreams/validation_design/C9_INITIAL_GATE_CONTRACT_v001.md",
    "coordination/hub/C9_ORDER_MATH_CHECK.md",
    "coordination/hub/C9_EXECUTION_PROMPT.md",
)
SIZES = (128, 512, 999, 4096)
ALLOWED = {(seed, process) for seed in (31001, 31002)
           for process in ("SUPPORTIVE", "NULL", "HOSTILE")}


def sha(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: pathlib.Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def file_receipt(path: pathlib.Path) -> dict:
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(path),
            "bytes": path.stat().st_size}


def peak_working_set() -> int:
    """Windows PeakWorkingSetSize with explicit 64-bit ctypes signatures."""
    if sys.platform != "win32":
        return 0
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    value = PMC()
    value.cb = ctypes.sizeof(PMC)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    return int(value.PeakWorkingSetSize)


def config_value() -> dict:
    pairs = [[i + 1, j + 1] for i, j in c9.PAIRS]
    banks = {"optimization_directed_pairs": [[i, j] for i in c9.REGIONS for j in c9.REGIONS if i != j],
             "tuning_actions": [list(c9.ACTIONS[i]) for i in c9.TUNE_ACTIONS],
             "evaluation_actions": [list(c9.ACTIONS[i]) for i in c9.EVAL_ACTIONS]}
    bank_bytes = json.dumps(banks, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": "C9C/1", "frozen_before_outcomes": True,
        "repair_lineage": {
            "v1_execution_sha256": sha(LINEAGE_V1 / "execution.json"),
            "v1_config_sha256": sha(LINEAGE_V1 / "config.json"),
            "v1_file_hashes_sha256": sha(LINEAGE_V1 / "file_hashes.json"),
            "reason": "global action order, exact uniform support, extreme-mean Gaussian quadrature fidelity",
            "scientific_choices_and_gate_unchanged": True,
        },
        "project": "VirtualST_Methods", "stage": "six development blocks only",
        "role_sizes": dict(zip(("fit", "tune", "calibration", "evaluation"), SIZES)),
        "role_indices": {"fit": 0, "tune": 1, "calibration": 2, "evaluation": 3},
        "seed_sequence": "numpy.random.SeedSequence([seed, process_index, role_index])",
        "process_indices": {"SUPPORTIVE": 0, "NULL": 1, "HOSTILE": 2},
        "development_seeds": [31001, 31002], "sealed_seed_unopened": 41001,
        "context_grid": c9.GRID.tolist(), "context_draw": "one rng.integers(0,81) per patient; x1 outer, x2 inner",
        "draw_order": "context, U sampled by rng.uniform(low=1e-12,high=1-1e-12,size=n) then a=8*tan(pi*(U-.5)), independent normal then b=exp(1.25*N), latent Gumbel; HOSTILE E normal array then V normal vector",
        "native_supports": [[i - 1, i, 0, 1] for i in c9.REGIONS],
        "t": c9.T.tolist(), "g": c9.G.tolist(), "beta_star": c9.BETA_STAR.tolist(),
        "native_field": "Y=a+bZ, common patient a and positive b; exact tie stops block",
        "processes": {"SUPPORTIVE": "Z=h beta_star + independent standard Gumbel",
                      "NULL": "Z=independent standard Gumbel",
                      "HOSTILE": "Z=h beta_star + independent unit normal E_i + 3*g_i*V"},
        "all_orders": [list(o) for o in c9.ORDERS],
        "all_actions": [list(a) for a in c9.ACTIONS], "banks": banks,
        "bank_sha256": hashlib.sha256(bank_bytes).hexdigest(),
        "h": "(t_i,x1*t_i,x2*g_i)",
        "phi": "[1,x1,x2,x1^2,x1*x2,x2^2] plus 9 RBFs centered {-1,0,1}^2 with exp(-distance^2/2)",
        "learning_settings": {arm: [[None if math.isinf(v) else v for v in setting]
                                   for setting in settings] for arm, settings in c9.SETTINGS.items()},
        "softmax_penalty": "lambda*sum(all 23x15 free coefficients squared)/2 including intercepts",
        "gaussian_penalty": "ridge D diagonal, D00=0; residual covariance divided by n",
        "optimizer": {"method": "L-BFGS-B", "initial": "zero", "maxiter": 1000,
                      "ftol": 1e-12, "gtol": 1e-7, "beta_box": [-12, 12]},
        "gaussian_quadrature": {"method": "conditional-normal 1D", "epsabs": 1e-9,
                                "epsrel": 1e-9, "limit": 200, "max_estimated_error": 1e-8},
        "tuning": "mean per patient over two tuning triples of -log observed restricted-order probability; log clip only 1e-12; loss tie <=1e-12 then larger regularization/shrinkage then lex, kernel larger h then larger rho",
        "policy": "max exact joint good probability, then exact two-marginal sum, then lex action; frozen before calibration",
        "calibration": {"alpha": 0.05, "n": 999, "ascending_rank": 950,
                        "T": "selected confidence if any atom false else -infinity",
                        "release": "confidence > q; no post-q action switch"},
        "cost": {"unit": "one unit-area ROI verification footprint", "budget": 3,
                 "emitted": 3, "abstain": 0},
        "gate": {"supportive_min_gap_each_control_each_seed": 0.05,
                 "paired_bootstrap_draws": 10000, "alpha_bonferroni": 0.05 / 6,
                 "null_max_nonempty": 0.01, "oracle_min_correct_nonempty_supportive": 0.10},
        "resource_caps": {"scientific_cpu_seconds_nine_blocks": 900,
                          "scientific_wall_seconds_nine_blocks": 1800,
                          "peak_working_set_bytes": 512 * 1024 ** 2,
                          "outputs_bytes": 64 * 1024 ** 2,
                          "deterministic_cpu_seconds": 120},
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform(),
                    "numpy": np.__version__, "scipy": scipy.__version__,
                    "blas_threads": {key: os.environ[key] for key in (
                        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}},
        "source_hashes": {path: sha(ROOT / path) for path in SOURCE_PATHS},
        "protocol_hashes": {path: sha(ROOT / path) for path in PROTOCOL_PATHS},
    }


def preflight() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if CONFIG.exists() or EXECUTION.exists():
        raise RuntimeError("preflight/config already exists; preserve lineage")
    start = time.perf_counter()
    cpu0 = time.process_time()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"),
               "-p", "test_c9_order_reporting.py", "-v"]
    tested = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env,
                            timeout=120, check=False)
    cpu = time.process_time() - cpu0
    # Child process CPU on Windows is not included in parent's process_time;
    # conservatively charge its observed wall time to the deterministic cap.
    wall = time.perf_counter() - start
    receipt = {"command": command, "exit_code": tested.returncode,
               "stdout": tested.stdout, "stderr": tested.stderr,
               "deterministic_cpu_upper_seconds": wall + cpu,
               "deterministic_wall_seconds": wall,
               "parent_peak_working_set_bytes": peak_working_set(),
               "runtime": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__}}
    write_json(OUT / "preflight.json", receipt)
    if tested.returncode or receipt["deterministic_cpu_upper_seconds"] > 120:
        raise RuntimeError(f"preflight failed or exceeded CPU cap: {tested.returncode}")
    config = config_value()
    write_json(CONFIG, config)
    old = json.loads((LINEAGE_V1 / "execution.json").read_text(encoding="utf-8"))
    if len(old["attempts"]) != 3 or len(old["completed_blocks"]) != 3:
        raise RuntimeError("v1 attempt lineage changed unexpectedly")
    # Prior process CPU is measured; 50 s is a conservative wall charge for
    # three old shell commands whose external wall was not separately saved.
    old_wall_charge = 50.0
    write_json(EXECUTION, {"config_sha256": sha(CONFIG), "attempts": [],
                           "prior_invalidated_attempts": {"count": 3,
                              "execution_file": file_receipt(LINEAGE_V1 / "execution.json"),
                              "measured_cpu_seconds": old["scientific_cpu_seconds"],
                              "recorded_process_wall_seconds": old["scientific_wall_seconds"],
                              "conservative_external_wall_charge_seconds": old_wall_charge,
                              "reason": "pre-outcome protocol-fidelity/numerical repair"},
                           "scientific_cpu_seconds": old["scientific_cpu_seconds"],
                           "scientific_wall_seconds": old_wall_charge,
                           "peak_working_set_bytes": old["peak_working_set_bytes"],
                           "completed_blocks": [],
                           "preflight": file_receipt(OUT / "preflight.json")})
    print(json.dumps({"preflight_pass": True, "config_sha256": sha(CONFIG),
                      "test_output": receipt["stderr"],
                      "deterministic_cpu_upper_seconds": receipt["deterministic_cpu_upper_seconds"]}))


def verify_freeze() -> tuple[dict, dict]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    execution = json.loads(EXECUTION.read_text(encoding="utf-8"))
    if execution["config_sha256"] != sha(CONFIG):
        raise RuntimeError("config changed after freeze")
    for path, expected in {**config["source_hashes"], **config["protocol_hashes"]}.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"frozen source/protocol changed: {path}")
    if config["runtime"]["numpy"] != np.__version__ or config["runtime"]["scipy"] != scipy.__version__:
        raise RuntimeError("dependency versions changed")
    return config, execution


def parameter_arrays(prefix: str, parameter, arrays: dict) -> None:
    if parameter is None:
        return
    if isinstance(parameter, dict):
        for key, value in parameter.items():
            arrays[f"{prefix}_parameter_{key}"] = np.asarray(value)
    else:
        arrays[f"{prefix}_parameter"] = np.asarray(parameter)


def summarize(evaluation: dict) -> dict:
    n = len(evaluation["emitted"])
    bad_count = int(evaluation["bad"].sum())
    return {"n_evaluation_patients": n,
            "mean_correct_atomic_claims": float(evaluation["utility"].mean()),
            "total_correct_atomic_claims": int(evaluation["utility"].sum()),
            "total_wrong_atomic_claims": int(evaluation["wrong"].sum()),
            "fully_correct_emitted": int((evaluation["emitted"] & ~evaluation["bad"]).sum()),
            "nonempty": int(evaluation["emitted"].sum()),
            "nonempty_fraction": float(evaluation["emitted"].mean()),
            "abstain": int((~evaluation["emitted"]).sum()),
            "any_wrong_count": bad_count, "any_wrong_fraction": bad_count / n,
            "any_wrong_exact_binomial": c9.binomial_intervals(bad_count, n),
            "mean_footprint": float(evaluation["cost"].mean()),
            "max_footprint": int(evaluation["cost"].max()),
            "q": float(evaluation["q"]) if math.isfinite(evaluation["q"]) else str(evaluation["q"])}


def run_block(seed: int, process: str) -> None:
    if (seed, process) not in ALLOWED:
        raise ValueError("only six development blocks are authorized; sealed seed unopened")
    _, execution = verify_freeze()
    block = f"{process}_{seed}"
    if block in execution["completed_blocks"]:
        raise RuntimeError("block already complete; no unregistered rerun")
    if (execution["scientific_cpu_seconds"] >= 900 or execution["scientific_wall_seconds"] >= 1800
            or execution["peak_working_set_bytes"] > 512 * 1024 ** 2
            or execution.get("output_bytes", 0) > 64 * 1024 ** 2):
        raise RuntimeError("scientific resource cap exhausted")
    start_wall = time.perf_counter()
    attempt = {"block": block, "status": "running", "attempt_number": 4 + len(execution["attempts"]),
               "config_sha256": sha(CONFIG)}
    execution["attempts"].append(attempt)
    write_json(EXECUTION, execution)
    results = {}
    fit_progress = {}
    try:
        roles = {name: c9.role_arrays(seed, process, index, SIZES[index])
                 for index, name in enumerate(("fit", "tune", "calibration", "evaluation"))}
        arrays = {}
        for role_name, role in roles.items():
            for field, value in role.items():
                arrays[f"{role_name}_{field}"] = value
        role_path = OUT / f"{block}_roles.npz"
        np.savez_compressed(role_path, **arrays)
        attempt["roles_file"] = file_receipt(role_path)
        write_json(EXECUTION, execution)
        results = {"schema": "C9C/block/1", "block": block, "seed": seed,
                   "process": process, "role_sizes": dict(zip(("fit", "tune", "calibration", "evaluation"), SIZES)),
                   "arms": {}, "comparisons": {}}
        arrays = {}
        evaluation_cache = {}
        for arm in c9.ALL_ARMS:
            if execution["scientific_cpu_seconds"] + time.process_time() >= 900:
                raise RuntimeError("scientific CPU cap reached during block")
            if execution["scientific_wall_seconds"] + (time.perf_counter() - PROCESS_WALL_START) + 5 >= 1800:
                raise RuntimeError("scientific wall cap reached during block")
            if peak_working_set() > 512 * 1024 ** 2:
                raise RuntimeError("peak working-set cap reached during block")
            if sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) > 64 * 1024 ** 2:
                raise RuntimeError("output cap reached during block")
            fit_progress[arm] = []
            model = (c9.oracle_model(process) if arm == "ORACLE" else
                     c9.fit_arm(arm, roles["fit"], roles["tune"], fit_progress[arm]))
            cal, ev = c9.apply_policy(model, roles["calibration"], roles["evaluation"])
            prefix = arm.lower().replace("-", "_")
            parameter_arrays(prefix, model["parameter"], arrays)
            arrays[f"{prefix}_context_pgood"] = model["pgood"]
            arrays[f"{prefix}_context_secondary"] = model["secondary"]
            arrays[f"{prefix}_context_action"] = ev["context_action"]
            arrays[f"{prefix}_context_score"] = ev["context_score"]
            for field, value in cal.items():
                if field != "q":
                    arrays[f"{prefix}_cal_{field}"] = value
            for field, value in ev.items():
                if field not in ("q", "context_action", "context_score"):
                    arrays[f"{prefix}_eval_{field}"] = value
            results["arms"][arm] = {"selected_setting": [None if math.isinf(v) else v for v in model["setting"]],
                                    "diagnostics": model["diagnostics"], "summary": summarize(ev)}
            evaluation_cache[arm] = ev
        if process == "SUPPORTIVE":
            candidate = evaluation_cache["ORDER-PL"]["utility"]
            for control_index, arm in enumerate(c9.LEARNED[1:], start=1):
                results["comparisons"][arm] = c9.paired_bootstrap(
                    candidate, evaluation_cache[arm]["utility"], seed, control_index)
        results["supportive_oracle_informativeness"] = (
            results["arms"]["ORACLE"]["summary"]["fully_correct_emitted"] / SIZES[3]
            if process == "SUPPORTIVE" else None
        )
        result_path = OUT / f"{block}_result.json"
        npz_path = OUT / f"{block}_artifacts.npz"
        np.savez_compressed(npz_path, **arrays)
        results["files"] = {"roles": file_receipt(role_path), "artifacts": file_receipt(npz_path)}
        write_json(result_path, results)
        attempt["result_file"] = file_receipt(result_path)
        attempt["status"] = "complete"
        execution["completed_blocks"].append(block)
        print(json.dumps({"block": block, "status": "complete",
                          "candidate": results["arms"]["ORDER-PL"]["summary"],
                          "comparisons": results["comparisons"]}, allow_nan=False))
    except BaseException as error:
        attempt["status"] = "failed"
        attempt["error_type"] = type(error).__name__
        attempt["error"] = str(error)
        attempt["traceback"] = traceback.format_exc()
        partial_path = OUT / f"{block}_attempt{attempt['attempt_number']}_partial.json"
        write_json(partial_path, {"block": block, "attempt_number": attempt["attempt_number"],
                                  "completed_arm_results": results.get("arms", {}),
                                  "fit_setting_diagnostics": fit_progress,
                                  "error": attempt["error"], "traceback": attempt["traceback"]})
        attempt["partial_file"] = file_receipt(partial_path)
        raise
    finally:
        # time.process_time includes interpreter startup/import and this entire process.
        cpu = time.process_time()
        wall_subtotal = time.perf_counter() - PROCESS_WALL_START
        wall_charge = wall_subtotal + 5.0  # provisional until external command wall is reconciled
        peak = peak_working_set()
        attempt.update({"scientific_cpu_seconds": cpu, "process_wall_subtotal_seconds": wall_subtotal,
                        "provisional_wall_charge_seconds": wall_charge,
                        "external_wall_seconds": None,
                        "peak_working_set_bytes": peak})
        execution["scientific_cpu_seconds"] += cpu
        execution["scientific_wall_seconds"] += wall_charge
        execution["peak_working_set_bytes"] = max(execution["peak_working_set_bytes"], peak)
        execution["output_bytes"] = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
        write_json(EXECUTION, execution)
        if peak > 512 * 1024 ** 2 or execution["output_bytes"] > 64 * 1024 ** 2:
            print("RESOURCE CAP EXCEEDED; stop further blocks", file=sys.stderr)


def reconcile_block(block: str, external_wall_seconds: float) -> None:
    _, execution = verify_freeze()
    if not math.isfinite(external_wall_seconds) or external_wall_seconds <= 0:
        raise ValueError("external command wall must be positive and finite")
    matches = [a for a in execution["attempts"] if a["block"] == block]
    if len(matches) != 1 or matches[0]["status"] == "running":
        raise RuntimeError("reconcile one final attempt only")
    attempt = matches[0]
    if attempt["external_wall_seconds"] is not None:
        raise RuntimeError("external wall already reconciled")
    attempt["external_wall_seconds"] = external_wall_seconds
    execution["scientific_wall_seconds"] = execution["prior_invalidated_attempts"]["conservative_external_wall_charge_seconds"] + sum(
        a["external_wall_seconds"] if a["external_wall_seconds"] is not None else a["provisional_wall_charge_seconds"]
        for a in execution["attempts"]
    )
    write_json(EXECUTION, execution)
    print(json.dumps({"block": block, "external_wall_seconds": external_wall_seconds,
                      "scientific_wall_total": execution["scientific_wall_seconds"]}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--block", nargs=2, metavar=("PROCESS", "SEED"))
    parser.add_argument("--reconcile", nargs=2, metavar=("BLOCK", "EXTERNAL_WALL_SECONDS"))
    args = parser.parse_args()
    if sum((args.preflight, bool(args.block), bool(args.reconcile))) != 1:
        parser.error("choose exactly one of --preflight, --block, or --reconcile")
    if args.preflight:
        preflight()
    elif args.reconcile:
        reconcile_block(args.reconcile[0], float(args.reconcile[1]))
    else:
        run_block(int(args.block[1]), args.block[0])


if __name__ == "__main__":
    main()
