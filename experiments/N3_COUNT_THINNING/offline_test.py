"""Artificial D054 arithmetic checks. This file never accesses project data arrays."""

import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("d054_runner", "run_thinning.py")
verifier = load("d054_verifier", "verify_saved_results.py")

assert runner.labels(np.array([-0.5000001, -0.5, 0.0, 0.5, 0.5000001])).tolist() == [-1, 0, 0, 0, 1]
categories = np.array([[3, 1, 0, 0, 0, 0, 0, 0, 5],
                       [0, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.int64)
rng = np.random.Generator(np.random.PCG64(20260925))
a = rng.binomial(categories, 0.5)
b = categories - a
assert np.array_equal(a + b, categories)
assert np.array_equal(a.sum(axis=1) + b.sum(axis=1), categories.sum(axis=1))
assert np.array_equal(runner.normalized(categories[:, :8], categories.sum(axis=1)),
                      runner.normalized(categories[:, :8] / 2, categories.sum(axis=1) / 2))

region = np.repeat(np.arange(4), 8)
panel = np.ones((32, 8), dtype=np.int64)
library = np.full(32, 10, dtype=np.int64)
library[8] = 0
panel[8] = 0
delta = runner.contrasts(panel, library, region, np.ones(8))
variance = runner.paired_variance(panel, library, region, np.ones(8))
assert np.isnan(delta[0]).all() and np.isfinite(delta[1:]).all()
assert np.isnan(variance[0]).all() and np.isfinite(variance[1:]).all()

records = []
for patient_index in range(23):
    n_sections = 2 if patient_index < 2 else 3
    for section_index in range(n_sections):
        x = 0.6 if patient_index == 0 else 0.0
        aa = np.full((32, 3, 8), x, dtype=float)
        bb = np.full((32, 3, 8), -x, dtype=float)
        full = np.full((3, 8), 0.7, dtype=float)
        if patient_index == 1:
            aa[0, 0, 0] = np.nan
        record = {"section": f"S{patient_index:02d}_{section_index}",
                  "patient": f"P{patient_index:02d}", "fold": 0,
                  "gene_ids": [f"G{i}" for i in range(8)],
                  "full_delta": runner.finite_json(full),
                  "half_a_delta": runner.finite_json(aa),
                  "half_b_delta": runner.finite_json(bb)}
        records.append(record)
ours = runner.aggregate(records)
theirs_sections = [verifier.section_summary(row) for row in records]
_, theirs = verifier.aggregate_sections(theirs_sections)
assert len(records) == 67 and ours["cohort"]["all"]["requested"] == 67 * 32 * 24
for subset in ("all", "full_above_threshold"):
    for endpoint in ("opposing", "discordant", "threshold_to_zero"):
        for key in ("available_rate", "lower", "upper"):
            x = ours["cohort"][subset][endpoint][key]
            y = theirs[subset][endpoint][key]
            assert (x is None and y is None) or abs(x-y) < 1e-14
    for key in ("absolute_pair_difference", "absolute_half_a_full",
                "absolute_half_b_full", "mean_half_bias"):
        x, y = ours["cohort"][subset][key], theirs[subset][key]
        assert (x is None and y is None) or abs(x-y) < 1e-14
assert abs(ours["cohort"]["all"]["opposing"]["lower"] - 1/23) < 1e-14
assert ours["cohort"]["all"]["opposing"]["upper"] > ours["cohort"]["all"]["opposing"]["lower"]
assert ours["cohort"]["any_conflict"] == theirs["any_conflict"]
print("PASS labels/ties, complementary categories, proportional half, region-specific unknown, 67-section/23-patient summaries vs independent verifier")
