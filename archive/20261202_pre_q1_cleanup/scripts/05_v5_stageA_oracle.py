"""Run the five FP64 witnesses and write the V5 Stage A certification evidence."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
import torch

from tests.test_v5_synthetic_oracle import SEEDS, StageAWitnesses

CORE_LIMITS = {"dictionary.py": 250, "spatial_solver.py": 350,
               "joint_pgf.py": 350, "identifiability.py": 250}

CHOICES = {
    "Inputs and scope": "FP64 synthetic witnesses with pre-calibrated reference arrays. "
    "Gene categories, reference folds and compartments are specified by each witness. "
    "No cohort filtering, model fit, gene selection, library normalization, or data split.",
    "Dictionary and mass units": "Source-visible area divided by reference area. "
    "Mass has independent source caps. Synthetic baselines are given in reference RNA units. "
    "Reference provenance and held-out IDs are synthetic. Baseline pool ties use minimum L2 load.",
    "Spatial objective": "Source-major flattening, R0 = identity, edge orientation 0 to 1, TV = 0.5, "
    "ell = 1, and cap = 5 in A2. Start at projected F, dual zero, or use seeds "
    f"{', '.join(map(str, SEEDS))} for uniform [-8, 8] proposals. A2 solves at relative KKT "
    "1e-12 and compares central and five-point differences at step 1e-5.",
    "Capture": "The A3 2 µm design uses frozen mass 40, identity noise, fixed compartment "
    "allocations, and a constant nuisance. Contrast is 0.20 with minimum SNR 3. "
    "Native sizes at least 55 µm use the reference footprint. Window and gene bins are window-major.",
    "Joint counting law": "Independent Gamma shape–rate pairs with globally indexed field atoms. "
    "The three input parameters and library fractions are explicit in A4. "
    "CPM uses C0 = 10,000 and conditions on a positive library.",
    "Quadrature and rounding": "Geometric panels with adaptive 3-node Gauss–Legendre lower and "
    "3-node left Gauss–Radau upper brackets. Each tail uses up to one quarter of the 1e-6 budget. "
    "Arithmetic uses outward FP64 rounding, with an error bound for disjoint-tile accumulation. "
    "The elementary-function envelope assumes at most "
    "8 ulps on the runtime, as in the V4 replay. A separate NB count enumeration checks coverage.",
    "Identifiability and bounds": "Compact SVD uses max(m,d) × machine epsilon × largest "
    "singular value. Numerical pass uses affine parameter residual 1e-9 × (1 + norm(v)). "
    "HiGHS verifies endpoint feasibility and dual gaps using row-wise absolute budgets.",
}


def fmt(value):
    return format(value, ".15g")


def evidence_summary(key, m):
    if key == "V5-A1":
        return (f"Means {m['means']}. Pool {m['pool']}. Form B determinants "
                f"{m['form_B_determinants']}. Maximum absolute error {fmt(m['max_abs_error'])}. "
                "Bitwise structural zeros and comparator rejection verified.")
    if key == "V5-A2":
        return (f"KKT {fmt(m['kkt'])}. Gradient {list(map(fmt, m['gradient']))}. "
                f"Central and five-point maximum errors {fmt(m['gradient_central_max_abs_error'])} "
                f"and {fmt(m['gradient_five_point_max_abs_error'])}. Threshold {m['threshold']}.")
    if key == "V5-A3":
        return (f"SNR {fmt(m['snr'])}. Fine gate {m['fine_mode']}. "
                f"Maximum conservation error {fmt(m['conservation_max_abs_error'])}. "
                "Both coarse sizes and all invalid fine designs used mass-only capture.")
    if key == "V5-A4":
        direct = m["count_oracles"][0]
        lo, hi = direct["cpm_interval"]
        return (f"Zero probabilities {list(map(fmt, m['between_scale_zero_rates']))}. "
                f"Variance and covariance differences {fmt(m['variance_difference'])} and "
                f"{fmt(m['cross_window_covariance_difference'])}. q {fmt(direct['q'])}. "
                f"Positive log-CPM [{fmt(lo)}, {fmt(hi)}]. "
                f"Tiled covariance error {fmt(m['tiled_covariance_abs_error'])}.")
    return (f"Minimum-norm weights {list(map(fmt, m['q_star']))}. "
            f"Amplification {fmt(m['q_norm'])}. HiGHS endpoints {m['lp']}. "
            f"Near-singular amplification {fmt(m['near_singular_amplification'])}. "
            f"Cross-anchor determinant {fmt(m['anchor_determinant'])}.")


def _markdown(report):
    records = report["witnesses"]
    lines = [
        "# BioMech-ST V5 Stage A math oracle", "",
        f"**{report['status']}** · {report['passed']}/{len(records)} witnesses · "
        f"{report['total_witness_seconds']:.3f} s", "",
        "The suite uses FP64 synthetic math fixtures and independent numerical references.", "",
        "| Witness | Result | Seconds | Evidence |",
        "|---|---|---:|---|",
    ]
    for key, record in records.items():
        metrics = record["metrics"]
        detail = (evidence_summary(key, metrics) if record["status"] == "PASS"
                  else "See failure traceback in the JSON record.")
        lines.append(f"| {key} | {record['status']} | {metrics.get('wall_seconds', 0.):.3f} | {detail} |")
    lines.extend(["", "## Core line budgets", "", "| Module | Lines | Limit |", "|---|---:|---:|"])
    for name, count in report["core_lines"].items():
        lines.append(f"| `{name}` | {count} | {CORE_LIMITS.get(name, 1200)} |")
    lines.extend([
        "", "## Assumptions & Choices", "", "| Item | Choice |", "|---|---|",
        *(f"| {key} | {value} |" for key, value in report["assumptions_and_choices"].items()),
        "", "## Reproduction", "",
        "Run `python scripts/05_v5_stageA_oracle.py` or "
        "`python -m unittest tests/test_v5_synthetic_oracle.py -v` with Python 3.12. "
        "The [JSON evidence](v5_stageA_math_oracle.json) includes numerical results, "
        "runtime versions, and SHA-256 source hashes.", "",
    ])
    return "\n".join(lines)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StageAWitnesses)
    tests = list(suite)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    failures = {test.id(): traceback for test, traceback in result.failures + result.errors}
    records = {}
    for test in tests:
        key = "V5-" + test._testMethodName.split("_")[1]
        record = dict(id=key, test=test._testMethodName, status="PASS", metrics=test.evidence)
        if test.id() in failures:
            record.update(status="FAIL", traceback=failures[test.id()])
        records[key] = record

    core = ROOT / "src/virtualst/v5"
    core_lines = {name: len((core / name).read_bytes().splitlines()) for name in CORE_LIMITS}
    core_lines["Total"] = sum(core_lines.values())
    budgets_met = all(count <= CORE_LIMITS.get(name, 1200) for name, count in core_lines.items())
    sources = [
        ROOT / "ARCHITECTURE_V5.md", *sorted(core.glob("*.py")),
        ROOT / "src/virtualst/v4/geometry.py", ROOT / "src/virtualst/v4/transport.py",
        ROOT / "tests/test_v5_synthetic_oracle.py", Path(__file__).resolve(),
    ]
    passed = result.testsRun - len(failures)
    success = result.wasSuccessful() and passed == 5 and budgets_met
    report = dict(
        status="PASS" if success else "FAIL", passed=passed, failure_count=len(failures),
        core_lines=core_lines, budgets_met=budgets_met,
        total_witness_seconds=sum(record["metrics"].get("wall_seconds", 0.) for record in records.values()),
        witnesses=records, assumptions_and_choices=CHOICES,
        runtime=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                     torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__),
        source_sha256={path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
    )
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / "v5_stageA_math_oracle.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "v5_stageA_math_oracle.md").write_text(_markdown(report), encoding="utf-8")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
