"""Run all five synthetic math witnesses and write the Stage A evidence."""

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

from tests.test_v4_synthetic_oracle import SEED, StageAWitnesses


CHOICES = {
    "Inputs and scope": "Closed-form finite tensors and NB–DM laws. No real cohort, panel selection, filtering, train/test split, or fitted normalization.",
    "Geometry and assay": "Reference units ell_0=A_0=1 unless explicitly varied by the adjoint fixture. Capture and barriers fixed. Contact uses per-unit sender ability. Fixed assay efficiency is 1 unless supplied.",
    "Local pixel and lineage": "Integer CHW half-open square with constant padding. Synthetic crop encoder uses local log transform, bilinear interpolation and mean pooling.",
    "Contraction": "Input rows are rescaled independently and feedback is uniformly rescaled to the tighter dual-norm bound. A3 uses fixed feedback 0.2 and anchored TF loads 0.8.",
    "Gain refit": "Three deterministic interior starts. Fit two gains on [0,1], two bounded private log-loads, and five basal terms on [-1,1] for both graphs.",
    "Risk": "Poisson mean deviance averaged over windows, with a matched slide term when enabled. A3 uses frozen (mean+1)^(-nu) weights, no aggregate term, and no regularization.",
    "NB–DM": "Shape kappa=3, concentration alpha=4, CPM multiplier 10,000, canonical max depth 35,768. Log CPM is undefined at zero depth.",
    "Table accuracy": "V3 analytic log-t and Lobatto bounds, per-tile FP64 replay and rounding envelope assuming elementary functions within 8 ulps, and Gauss–Jacobi/left-Radau bounds. Independent count enumeration covers the prescribed finite depth grid.",
    "Precision and seed": f"FP64 across A1–A5. A4 also checks FP32. Tensor fixtures use local seed {SEED}. PCG checks CPU and CUDA when available.",
}


def fmt(value):
    return format(value, ".15g")


def _markdown(report):
    records = report["witnesses"]
    lines = [
        "# BioMech-ST V4 Stage A math oracle", "",
        f"**{report['status']}** · {report['passed']}/{len(records)} witnesses · "
        f"{report['total_witness_seconds']:.3f} s", "",
        "The suite uses synthetic math fixtures and independent numerical references.", "",
        "| Witness | Result | Seconds | Evidence |",
        "|---|---|---:|---|",
    ]
    for record in records.values():
        metrics = record["metrics"]
        key = record["id"]
        detail = "See failure traceback in the JSON record."
        if record["status"] == "PASS":
            if key == "A1":
                detail = (f"Crop max difference {fmt(metrics['crop_max_abs_diff'])}. "
                          f"Broken attention {fmt(metrics['broken_attention_max_abs_diff'])}. "
                          f"Orthogonality error {fmt(metrics['orthogonality_abs_error'])}. "
                          f"Cut finite difference and gradient both zero. "
                          f"Uncut response {fmt(metrics['uncut_finite_difference'])}.")
            elif key == "A2":
                full = max(metrics["full_gradient_relative_errors"])
                worst = max(metrics["worst_coordinate_errors"])
                pcg = ", ".join(f"{name} {fmt(value)}" for name, value
                                in metrics["pcg_true_residual_max_abs"].items())
                detail = (f"Self-kernel {fmt(metrics['projected_self_kernel'])}. "
                          f"True PCG residual {pcg}. Gated joint exposure "
                          f"{fmt(metrics['gated_joint_autocrine'])}. "
                          f"Full gradient relative error {fmt(full)} "
                          f"(worst coordinate {fmt(worst)}).")
            elif key == "A3":
                lower = min(metrics["shuffled_global_risk_lower_bound"].values())
                risks = ", ".join(fmt(v) for v in metrics["shuffled_excess_risk"].values())
                detail = (f"Recovered (0.6, 0.85) and boundary-trap gain "
                          f"{fmt(metrics['recovered_boundary_gain'])}. Shuffled excess risks "
                          f"{risks} with lower bound {fmt(lower)} across weights. "
                          f"Collinear risk {fmt(metrics['collinear_excess_risk'])}.")
            elif key == "A4":
                errors = [max(c["gradient_error"] for c in chunks)
                          for chunks in metrics["chunk_parity"].values()]
                detail = (f"Mixed abundance {fmt(metrics['cosh_mixture'][0])}. "
                          f"Exact sender mean {fmt(metrics['exact_correlated_sender_mean'])}, "
                          f"plug-in {fmt(metrics['deterministic_sender_mean'])}. "
                          f"FP64 and FP32 maximum gradient errors {fmt(errors[0])} and {fmt(errors[1])}.")
            elif key == "A5":
                detail = (f"{metrics['enumeration_cases']} count enumerations with maximum oracle "
                          f"error {fmt(metrics['max_exact_vs_enumeration_error'])}. "
                          f"{metrics['table_query_count']} table queries with maximum error "
                          f"{fmt(metrics['table_max_abs_error'])} and maximum radius "
                          f"{fmt(metrics['table_max_error_radius'])}.")
        lines.append(f"| {key} | {record['status']} | {metrics.get('wall_seconds', 0.):.3f} | {detail} |")
    if records["A5"]["status"] == "PASS":
        a5 = records["A5"]["metrics"]
        lines.extend([
            "", f"The two coefficient arrays occupy **{a5['coefficient_bytes']:,} bytes**. "
            f"Including tile intervals, the table uses **{a5['table_array_bytes']:,} bytes** "
            f"(**{fmt(a5['table_megabytes'])} MB**) and built in "
            f"**{a5['table_build_seconds']:.6f} s**.",
            f"The per-tile rounding envelope peaked at {fmt(a5['max_tile_rounding_envelope'])}. "
            f"The table's maximum discrepancy against direct count enumeration was "
            f"{fmt(a5['max_table_vs_enumeration_error'])}.",
        ])
    lines.extend([
        "", "## Assumptions & Choices", "", "| Item | Choice |", "|---|---|",
        *(f"| {key} | {value} |" for key, value in report["assumptions_and_choices"].items()),
        "", "With positive gene weights, each population mean-risk difference is a sum "
        "of nonnegative Poisson divergences, and any changed scored mean gives a strictly "
        "positive term. The matched slide term is nonnegative and leaves the same optimum.",
        "", "## Reproduction", "",
        "Run `python scripts/04_v4_stageA_oracle.py` or "
        "`python -m unittest tests/test_v4_synthetic_oracle.py -v` with the specified Python 3.12 "
        "interpreter. The [JSON evidence](v4_stageA_math_oracle.json) includes complete numerical "
        "results, the 48-point PGF grid, runtime versions, and SHA-256 source hashes.",
        "",
    ])
    return "\n".join(lines)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StageAWitnesses)
    tests = list(suite)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    failures = {test.id(): traceback for test, traceback in result.failures + result.errors}
    records = {}
    for test in tests:
        witness_id = test._testMethodName.split("_")[1]
        record = dict(id=witness_id, test=test._testMethodName, status="PASS",
                      metrics=test.evidence)
        if test.id() in failures:
            record.update(status="FAIL", traceback=failures[test.id()])
        records[witness_id] = record
    sources = [
        ROOT / "ARCHITECTURE_V4.md",
        *sorted((ROOT / "src/virtualst/v4").glob("*.py")),
        ROOT / "tests/test_v4_synthetic_oracle.py",
        Path(__file__).resolve(),
    ]
    report = dict(
        status="PASS" if result.wasSuccessful() else "FAIL",
        passed=result.testsRun-len(failures),
        total_witness_seconds=sum(r["metrics"].get("wall_seconds", 0.) for r in records.values()),
        witnesses=records,
        assumptions_and_choices=CHOICES,
        runtime=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                     torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__,
                     cuda=torch.cuda.get_device_name() if torch.cuda.is_available() else None),
        source_sha256={path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
    )
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / "v4_stageA_math_oracle.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8",
    )
    (output / "v4_stageA_math_oracle.md").write_text(_markdown(report), encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())

