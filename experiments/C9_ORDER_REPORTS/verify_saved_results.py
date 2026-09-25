"""Post-run read-only replay of saved C9C development arrays.

This verifier was written after the six registered outcomes. It changes no
learner, selector, generator, threshold, gate, or stored outcome artifact.
"""

import hashlib
import itertools
import json
import pathlib
import sys

import numpy as np
from scipy.stats import beta as beta_dist

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import c9_order_reporting as c9

ACTIONS = tuple(sorted(a for triple in itertools.combinations((1, 2, 3, 4), 3)
                       for a in itertools.permutations(triple)))
EVAL_ACTIONS = np.array([k for k, action in enumerate(ACTIONS)
                         if tuple(sorted(action)) in ((1, 3, 4), (2, 3, 4))])


def independent_choice(pgood, secondary):
    selected = np.empty(len(pgood), dtype=np.int8)
    score = np.empty(len(pgood))
    for row in range(len(pgood)):
        values = pgood[row, EVAL_ACTIONS]
        tied = EVAL_ACTIONS[values == np.max(values)]
        second = secondary[row, tied]
        chosen = int(np.min(tied[second == np.max(second)]))
        selected[row] = chosen
        score[row] = pgood[row, chosen]
    return selected, score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(result, expected, label):
    if not np.array_equal(result, expected):
        raise AssertionError(label)


def close(result, expected, label, tol=1e-12):
    if not np.allclose(result, expected, atol=tol, rtol=0, equal_nan=True):
        raise AssertionError(f"{label}: {result} != {expected}")


def truth(y, ids):
    a = np.array([ACTIONS[int(k)] for k in ids]) - 1
    row = np.arange(len(y))
    return np.stack((y[row, a[:, 0]] > y[row, a[:, 1]],
                     y[row, a[:, 1]] > y[row, a[:, 2]]), axis=1)


def verify():
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    execution = json.loads((OUT / "execution.json").read_text(encoding="utf-8"))
    assert sha(OUT / "config.json") == execution["config_sha256"]
    for path, expected in {**config["source_hashes"], **config["protocol_hashes"]}.items():
        assert sha(ROOT / path) == expected, path
    assert config["sealed_seed_unopened"] == 41001
    assert set(execution["completed_blocks"]) == {f"{p}_{s}" for p in ("SUPPORTIVE", "NULL", "HOSTILE") for s in (31001, 31002)}
    assert len(execution["attempts"]) == 6
    assert all(a["status"] == "complete" and a["external_wall_seconds"] for a in execution["attempts"])
    assert execution["scientific_cpu_seconds"] <= 900
    assert execution["scientific_wall_seconds"] <= 1800
    assert execution["peak_working_set_bytes"] <= 512 * 1024 ** 2
    assert execution["output_bytes"] <= 64 * 1024 ** 2
    assert ACTIONS == c9.ACTIONS
    old = OUT / "lineage_v1"
    for record in json.loads((old / "file_hashes.json").read_text(encoding="utf-8-sig")):
        assert sha(old / record["name"]) == record["sha256"]
        assert (old / record["name"]).stat().st_size == record["bytes"]
    aggregate = {"schema": "C9C/postrun-audit/1", "config_sha256": execution["config_sha256"],
                 "blocks": {}, "gate": {}, "resource": {
                     "scientific_cpu_seconds_all_attempts": execution["scientific_cpu_seconds"],
                     "scientific_external_wall_seconds_with_v1_conservative_charge": execution["scientific_wall_seconds"],
                     "peak_working_set_bytes": execution["peak_working_set_bytes"],
                     "output_bytes": execution["output_bytes"]}}
    for block in execution["completed_blocks"]:
        record = json.loads((OUT / f"{block}_result.json").read_text(encoding="utf-8"))
        for info in record["files"].values():
            path = ROOT / info["path"]
            assert sha(path) == info["sha256"] and path.stat().st_size == info["bytes"]
        with np.load(OUT / f"{block}_roles.npz") as roles, np.load(OUT / f"{block}_artifacts.npz") as arr:
            for role_index, role_name in enumerate(("fit", "tune", "calibration", "evaluation")):
                y = roles[f"{role_name}_y"]
                order = np.argsort(-y, axis=1) + 1
                exact(order, roles[f"{role_name}_order"], f"{block}/{role_name} order")
                assert np.all(np.diff(np.sort(y, axis=1), axis=1) != 0)
                exact(np.full(len(y), role_index), roles[f"{role_name}_role_id"], "role id")
                exact(np.arange(len(y)), roles[f"{role_name}_patient_id"], "patient id")
                close(c9.GRID[roles[f"{role_name}_context"]], roles[f"{role_name}_x"], "context grid")
            cal_y = roles["calibration_y"]
            cal_ctx = roles["calibration_context"]
            eval_y = roles["evaluation_y"]
            eval_ctx = roles["evaluation_context"]
            block_audit = {"process": record["process"], "seed": record["seed"],
                           "arms": {}, "supportive_comparisons": record["comparisons"]}
            utility = {}
            for arm in c9.ALL_ARMS:
                prefix = arm.lower().replace("-", "_")
                pgood = arr[f"{prefix}_context_pgood"]
                secondary = arr[f"{prefix}_context_secondary"]
                assert pgood.shape == (81, 24) and secondary.shape == (81, 24)
                assert np.isfinite(pgood).all() and np.min(pgood) >= -1e-10 and np.max(pgood) <= 1 + 1e-10
                selected, score = independent_choice(pgood, secondary)
                exact(selected, arr[f"{prefix}_context_action"], "context action")
                close(score, arr[f"{prefix}_context_score"], "context score")
                cal_action = selected[cal_ctx]
                cal_score = score[cal_ctx]
                cal_truth = truth(cal_y, cal_action)
                bad = ~np.all(cal_truth, axis=1)
                t = np.where(bad, cal_score, -np.inf)
                q = float(np.sort(t)[949])
                exact(cal_action, arr[f"{prefix}_cal_action"], "calibration action")
                close(cal_score, arr[f"{prefix}_cal_score"], "calibration score")
                exact(cal_truth, arr[f"{prefix}_cal_truth"], "calibration truth")
                exact(bad, arr[f"{prefix}_cal_bad"], "calibration bad")
                exact(t, arr[f"{prefix}_cal_T"], "calibration T")
                pre = selected[eval_ctx]
                score_e = score[eval_ctx]
                emitted = score_e > q
                chosen = np.where(emitted, pre, -1)
                atom = truth(eval_y, pre)
                useful = emitted * atom.sum(axis=1)
                wrong = emitted * (2 - atom.sum(axis=1))
                any_wrong = emitted & ~np.all(atom, axis=1)
                mask = np.array([sum(1 << (v - 1) for v in ACTIONS[int(k)]) if yes else 0
                                 for k, yes in zip(pre, emitted)], dtype=np.uint8)
                exact(pre, arr[f"{prefix}_eval_prethreshold_action"], "prethreshold action")
                exact(chosen, arr[f"{prefix}_eval_action"], "emitted action")
                close(score_e, arr[f"{prefix}_eval_score"], "evaluation score")
                exact(atom, arr[f"{prefix}_eval_truth"], "atomic truth")
                exact(emitted, arr[f"{prefix}_eval_emitted"], "emission")
                exact(useful, arr[f"{prefix}_eval_utility"], "utility")
                exact(wrong, arr[f"{prefix}_eval_wrong"], "wrong atom")
                exact(any_wrong, arr[f"{prefix}_eval_bad"], "any wrong")
                exact(mask, arr[f"{prefix}_eval_support_mask"], "support mask")
                exact(3 * emitted, arr[f"{prefix}_eval_cost"], "cost")
                summary = record["arms"][arm]["summary"]
                close(summary["mean_correct_atomic_claims"], useful.mean(), "mean utility")
                close(summary["any_wrong_fraction"], any_wrong.mean(), "risk")
                close(summary["nonempty_fraction"], emitted.mean(), "nonempty")
                close(summary["mean_footprint"], 3 * emitted.mean(), "footprint")
                assert summary["total_wrong_atomic_claims"] == int(wrong.sum())
                assert summary["fully_correct_emitted"] == int((emitted & ~any_wrong).sum())
                assert summary["q"] == (q if np.isfinite(q) else str(q))
                k = int(any_wrong.sum())
                exact_ci = [0.0 if k == 0 else beta_dist.ppf(0.025, k, len(any_wrong)-k+1),
                            1.0 if k == len(any_wrong) else beta_dist.ppf(0.975, k+1, len(any_wrong)-k)]
                close(summary["any_wrong_exact_binomial"]["two_sided_95"], exact_ci, "binomial CI")
                assert all(d.get("success", False) and np.isfinite(d["tune_loss"])
                           and d.get("quad_max_error", 0) <= 1e-8
                           for d in record["arms"][arm]["diagnostics"])
                utility[arm] = useful
                block_audit["arms"][arm] = {"utility": float(useful.mean()),
                                             "risk": float(any_wrong.mean()),
                                             "nonempty": float(emitted.mean()),
                                             "mean_footprint": float(3 * emitted.mean()),
                                             "risk_99_lower": summary["any_wrong_exact_binomial"]["one_sided_99_lower"],
                                             "mean_abs_pgood_error_vs_oracle": float(np.mean(np.abs(pgood - arr["oracle_context_pgood"]))) }
            if record["process"] == "SUPPORTIVE":
                for control_index, arm in enumerate(c9.LEARNED[1:], start=1):
                    diff = utility["ORDER-PL"] - utility[arm]
                    comparison = record["comparisons"][arm]
                    exact(np.bincount(diff.astype(int) + 2, minlength=5), comparison["counts_minus2_to_plus2"], "difference counts")
                    close(diff.mean(), comparison["mean"], "paired mean")
                    assert comparison["analysis_seed"] == record["seed"] + 700000 + control_index
                    rng = np.random.default_rng(comparison["analysis_seed"])
                    draws = rng.multinomial(len(diff), np.bincount(diff.astype(int)+2, minlength=5)/len(diff), size=10000)
                    lower = np.quantile(draws @ np.arange(-2, 3) / len(diff), 0.05/6, method="linear")
                    close(lower, comparison["lower_bonferroni"], "bootstrap lower")
            aggregate["blocks"][block] = block_audit
    supportive = [aggregate["blocks"][f"SUPPORTIVE_{seed}"] for seed in (31001, 31002)]
    null = [aggregate["blocks"][f"NULL_{seed}"] for seed in (31001, 31002)]
    gate = {
        "supportive_min_utility_gap_each_control_each_seed": all(
            b["supportive_comparisons"][a]["mean"] >= 0.05
            for b in supportive for a in c9.LEARNED[1:]),
        "supportive_positive_bonferroni_lower_each_control_each_seed": all(
            b["supportive_comparisons"][a]["lower_bonferroni"] > 0
            for b in supportive for a in c9.LEARNED[1:]),
        "null_nonempty_at_most_0_01_each_seed": all(
            b["arms"]["ORDER-PL"]["nonempty"] <= 0.01 for b in null),
        "supportive_oracle_at_least_0_10_correct_nonempty_each_seed": all(
            json.loads((OUT / f"SUPPORTIVE_{seed}_result.json").read_text())["supportive_oracle_informativeness"] >= 0.10
            for seed in (31001, 31002)),
        "risk_99_lower_diagnostic_any_arm_above_0_05": any(
            v["risk_99_lower"] > 0.05 for b in aggregate["blocks"].values() for v in b["arms"].values()),
        "evaluation_footprint_le_3": all(v["mean_footprint"] <= 3 for b in aggregate["blocks"].values() for v in b["arms"].values()),
    }
    gate["development_pass"] = (gate["supportive_min_utility_gap_each_control_each_seed"]
                                and gate["supportive_positive_bonferroni_lower_each_control_each_seed"]
                                and gate["null_nonempty_at_most_0_01_each_seed"]
                                and gate["supportive_oracle_at_least_0_10_correct_nonempty_each_seed"]
                                and not gate["risk_99_lower_diagnostic_any_arm_above_0_05"]
                                and gate["evaluation_footprint_le_3"])
    aggregate["gate"] = gate
    aggregate["verification"] = "all six saved blocks independently replayed from native Y/context and per-arm frozen context tables; file/source hashes verified"
    path = OUT / "postrun_audit.json"
    path.write_text(json.dumps(aggregate, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit_sha256": sha(path), "gate": gate,
                      "resource": aggregate["resource"]}, sort_keys=True))


if __name__ == "__main__":
    verify()
