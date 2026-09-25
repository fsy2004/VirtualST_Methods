"""C15-H1: population LP bound from frozen C7 probabilities; no draws or fits."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/C15_HEADROOM"
EXPECTED = {
    "experiments/C14_C7_LEARNED/integration_objects_v001.jsonl":
        "06866c9a515e64043c864ebdc7a3848e403c3a4f7e917d06c1fae01ab05391c6",
    "experiments/C14_C7_LEARNED/table_checkpoint_v001.json":
        "945d9ad20d925f9218f9565036137116b2672f0aa9d78e33f56f1b2f404e6d31",
    "src/c7b_native_query_comparison.py":
        "5e1ae7e87cea8e98f9ac91b40bdadc7be604d80c7f5998ba9c6939a968f1c4ac",
    "experiments/C7_NATIVE_QUERY/config.json":
        "35af166e90365f450005f157e34add027b9e49e29ae3d335ea853ad0bd060aad",
}
SUPPORTS = {"Q1": {1}, "Q2": {2}, "Q3": {3}, "Q4": {1, 2},
            "Q5": {2, 3}, "Q7": {2}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def solve_bound(utility, risk, alpha=.05):
    """Return primal and independently reconstructed dual certificates."""
    utility, risk = np.asarray(utility), np.asarray(risk)
    ncontext, naction = utility.shape
    weights = np.full(ncontext, 1 / ncontext)
    equality = np.zeros((ncontext, ncontext * naction))
    for c in range(ncontext):
        equality[c, c * naction:(c + 1) * naction] = 1
    result = linprog(-(weights[:, None] * utility).ravel(),
                     A_ub=(weights[:, None] * risk).reshape(1, -1),
                     b_ub=[alpha], A_eq=equality, b_eq=np.ones(ncontext),
                     bounds=(0, None), method="highs", options={"threads": 1})
    if not result.success:
        raise RuntimeError(f"LP solver failed: {result.message}")
    z = result.x.reshape(ncontext, naction)
    multiplier = max(0., -float(result.ineqlin.marginals[0]))
    dual_t = (utility - multiplier * risk).max(axis=1)
    primal = float(np.sum(weights[:, None] * utility * z))
    used_risk = float(np.sum(weights[:, None] * risk * z))
    dual = float(alpha * multiplier + weights @ dual_t)
    violation = max(0., float(-z.min()), float(np.max(np.abs(z.sum(axis=1) - 1))),
                    used_risk - alpha)
    if violation > 1e-8 or abs(dual - primal) > 1e-7:
        raise AssertionError("LP certificate failed")
    return {"upper_bound": dual, "primal_utility": primal, "population_risk": used_risk,
            "primal_residual": violation, "dual_gap": dual - primal,
            "dual_lambda": multiplier, "dual_context_intercepts": dual_t.tolist(),
            "action_probabilities": z.tolist(), "iterations": int(result.nit)}


def main():
    started = time.perf_counter()
    if (OUT / "result_v001.json").exists():
        raise FileExistsError("Preserve completed result; no repeat invocation")
    for relative, expected in EXPECTED.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Input identity mismatch: {relative}")
    fixture = solve_bound([[0., 2.]], [[0., .2]])
    if abs(fixture["upper_bound"] - .5) > 1e-10:
        raise AssertionError("Literal exact LP witness failed")
    reports = []
    for size in range(1, 7):
        for chosen in itertools.combinations(SUPPORTS, size):
            if len(set.union(*(SUPPORTS[q] for q in chosen))) <= 2:
                reports.append(",".join(chosen))
    reports.sort()
    if len(reports) != 28 or max(len(x.split(",")) for x in reports) != 4:
        raise AssertionError("Unchanged task library failed")
    entries = {}
    journal = ROOT / "experiments/C14_C7_LEARNED/integration_objects_v001.jsonl"
    for line in journal.read_text(encoding="utf-8-sig").splitlines():
        entry = json.loads(line)
        key = entry["key"]
        if key in entries:
            raise ValueError("Duplicate saved probability key")
        entries[key] = entry
    if len(entries) != 4928:
        raise AssertionError("Incomplete frozen table")
    contexts = np.array(list(itertools.product((-1, 1), repeat=2)))
    beta = np.array([[-.5, .8, -.6], [0., 0., 0.], [-.5, -.8, .6]])
    pi = softmax(np.c_[np.ones(4), contexts] @ beta.T, axis=1)
    joint = np.ones((4, 29))
    for c in range(4):
        for j, report in enumerate(reports):
            values = []
            for kind, gamma in (("minus", 8), ("center", 0), ("plus", 8)):
                entry = entries[f"{kind}/{gamma:02d}/{c}/{j:02d}"]
                if entry["report_id"] != report or entry["context"] != c:
                    raise ValueError("Saved report/context identity mismatch")
                values.append(entry["probability"])
            joint[c, j + 1] = pi[c] @ values
    all_reports = ["EMPTY"] + reports
    risk = 1 - joint
    utility = np.zeros_like(joint)
    for j, report in enumerate(reports, 1):
        utility[:, j] = sum(joint[:, all_reports.index(q)] for q in report.split(","))
    if not np.all((joint >= 0) & (joint <= 1)):
        raise ValueError("Invalid probability")
    nominal = solve_bound(utility, risk)
    counts = np.array([0] + [len(r.split(",")) for r in reports])
    optimistic_risk = np.maximum(0., risk - 1e-6)
    optimistic_utility = np.minimum(counts[None, :], utility + counts[None, :] * 1e-6)
    envelope = solve_bound(optimistic_utility, optimistic_risk)
    result = {
        "schema": "virtualst.c15.population-headroom.v001", "status": "COMPLETED_DIAGNOSTIC",
        "source_sha256": sha(__file__), "inputs_sha256": EXPECTED,
        "runtime": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
        "literal_fixture": fixture, "context_weights": [.25] * 4,
        "context_features": contexts.tolist(), "mixture_weights": pi.tolist(),
        "report_ids": all_reports, "risk": risk.tolist(), "utility": utility.tolist(),
        "cost": [0] + [len(set.union(*(SUPPORTS[q] for q in r.split(",")))) for r in reports],
        "nominal": nominal, "optimistic_error_1e_6": envelope,
        "structural_slack_to_four_nominal": 4 - nominal["upper_bound"],
        "maximum_reference_population_utility_compatible_with_plus_one": nominal["upper_bound"] - 1,
        "limits": ["Population bound, not a bound on a realized64-patient sample.",
                   "Exact-law oracle input is diagnostic, not a fitted competing method.",
                   "Numerical envelope assumes event errors<=1e-6; quadrature diagnostics do not prove it.",
                   "Calibration-randomized policy included only after averaging calibration randomness at marginal risk<=.05.",
                   "Narrow residual-tolerance task has no nonlinear heterogeneity; no N3/realS5 pass."],
        "elapsed_inside_seconds": time.perf_counter() - started,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "result_v001.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "nominal_upper": nominal["upper_bound"],
                      "conditional_envelope_upper": envelope["upper_bound"]}))


if __name__ == "__main__":
    main()
