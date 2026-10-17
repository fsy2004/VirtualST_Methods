"""Small constructed learning checks; no real data or efficacy conclusions."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001 import training


DT = torch.float64
GENES = ("g0", "g1")
SMALL = {"hidden": 3, "shared_rank": 2, "latent_dim": 1}
FIT_REPORTS = []
ASSERT = unittest.TestCase()


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)


def case(name, patient, y, *, requires_grad=False):
    y = torch.tensor(y, dtype=DT)
    n = y.shape[0]
    features = torch.stack((torch.arange(n, dtype=DT) + 0.2,
                            torch.arange(n, dtype=DT) * 0.1 + 0.7), dim=1)
    features.requires_grad_(requires_grad)
    return AtomicCase(
        name, patient, features, torch.arange(n), torch.arange(n),
        torch.ones(n, dtype=DT), n, y, ~torch.isnan(y),
        feature_identity="invented-two-feature",
    )


def unequal_cases():
    return (
        case("a0", "a", [[0, float("nan")]]),
        case("a1", "a", [[2, 2], [2, float("nan")]]),
        case("b0", "b", [[4, float("nan")]]),
    )


def recorded_fit(*args, **kwargs):
    result = training.fit_model(*args, **kwargs)
    FIT_REPORTS.append(result.report)
    return result


class UnitMean:
    def predict_mean(self, query, bank, **kwargs):
        assert query.targets is None and query.observed is None
        return query.aggregate(torch.ones(query.features.shape[0], 2, dtype=DT))

    def fields(self, query, bank, **kwargs):
        assert query.targets is None and query.observed is None
        return SimpleNamespace(m=torch.ones(query.features.shape[0], 2, dtype=DT),
                               L=torch.zeros(query.features.shape[0], 2, 1, dtype=DT))

    def regularization(self, fields, **kwargs):
        return fields.m.new_zeros(())


def test_pooled_patient_normalization_and_once_complete_case_bound():
    cases = unequal_cases()
    model = UnitMean()
    assert close(float(training.patient_mse(model, cases, None)), 5.0)
    calls = []
    bounds = {"a0": -2.0, "a1": -6.0, "b0": -10.0}

    def bound(c, m, L, location, logsd):
        calls.append(c.case_id)
        return m.new_tensor(bounds[c.case_id])

    q = {c.case_id: SimpleNamespace(location=torch.zeros(1), logsd=torch.zeros(1)) for c in cases}
    with patch.object(training, "jensen_elbo_bound", bound):
        objective, metrics = training._objective(
            model, None, cases, training.Control(gamma=0.5), q,
            {c.case_id: False for c in cases}, training._normalizers(cases))
    # [(2+6)/4 + 10/1]/2 = 6; each complete bound, including one KL,
    # uses total patient entries. This differs from per-case normalized means.
    assert close(metrics["patient_normalized_negative_bound"], 6.0)
    assert close(float(objective), 8.0)
    assert calls == ["a0", "a1", "b0"]


def test_empty_patient_is_explicit_and_control_is_fixed():
    empty = case("missing", "missing_patient", [[float("nan"), float("nan")]])
    with ASSERT.assertRaisesRegex(ValueError, "no observed"):
        training.patient_mse(UnitMean(), [empty], None)
    control = training.Control(gamma=0.2)
    with ASSERT.assertRaises(Exception):
        control.gamma = 0
    for kwargs in ({"gamma": -1}, {"gamma": float("nan")}, {"reference_dropout": 1.1}):
        with ASSERT.assertRaises(ValueError):
            training.Control(**kwargs)


def test_joint_fit_true_dropout_graph_and_training_only_posteriors():
    cases = list(unequal_cases())
    cases[0] = replace(cases[0], features=cases[0].features.clone().requires_grad_(True))
    result = recorded_fit(
        cases, GENES, training.Control(gamma=0.03, reference_dropout=1.0),
        model_kwargs=SMALL, max_steps=2, seconds=15, lr=0.01,
    )
    r = result.report
    assert r["status"] == "max_steps", r
    assert r["optimizer_attempts"] == r["optimizer_executed"] == r["optimizer_committed"] == 2
    assert r["model_constructions"] == r["bank_constructions"] == 1
    assert r["posterior_constructions"] == r["posterior_count"] == 3
    assert r["loading_initialization"] == 0.01
    assert all(not mode for item in r["history"] for mode in item["reference_enabled_by_case"].values())
    assert all("posterior" not in name and "raw_logsd" not in name for name in result.model.state_dict())
    assert cases[0].features.grad is not None
    assert bool(torch.isfinite(cases[0].features.grad).all())
    assert r["final_patient_mse_status"] == "measured_at_latest_finite_state"
    json.dumps(r, allow_nan=False)


def _rollback(throws, optimizer_poison=False):
    captured = []

    def bad_step(optimizer, *args, **kwargs):
        captured.append(optimizer)
        if optimizer_poison:
            # Parameters and forward objective stay finite. A nonfinite Adam
            # moment still invalidates the complete proposed optimizer state.
            parameter = optimizer.param_groups[0]["params"][0]
            optimizer.state[parameter]["exp_avg"] = torch.full_like(parameter, float("nan"))
        else:
            with torch.no_grad():
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        parameter.fill_(float("inf"))
        if throws:
            raise RuntimeError("invented optimizer failure")

    with patch.object(torch.optim.AdamW, "step", bad_step):
        result = recorded_fit(
            unequal_cases(), GENES, training.Control(gamma=0.02), model_kwargs=SMALL,
            max_steps=1, seconds=15,
        )
    r = result.report
    assert r["optimizer_attempts"] == 1
    assert r["optimizer_executed"] == (0 if throws else 1)
    assert r["optimizer_committed"] == 0
    assert r["status"] == ("optimizer_exception_rollback" if throws else "nonfinite_post_step_rollback")
    assert all(bool(torch.isfinite(p).all()) for p in result.model.parameters())
    assert close(r["final_patient_mse"], r["initial_metrics"]["native_raw_mse"])
    assert r["latest_finite_state"]
    assert captured and not captured[0].state
    assert all(bool(torch.isfinite(parameter).all())
               for group in captured[0].param_groups for parameter in group["params"])


def test_optimizer_costs_survive_nonfinite_rollback():
    _rollback(False)


def test_optimizer_costs_survive_exception_rollback():
    _rollback(True)


def test_optimizer_costs_survive_nonfinite_optimizer_state_rollback():
    _rollback(False, optimizer_poison=True)


def test_deadline_after_step_rolls_back_without_new_forward():
    now = [0.0]
    original_step, original_objective = torch.optim.AdamW.step, training._objective
    calls = []

    def step(optimizer, *args, **kwargs):
        original_step(optimizer, *args, **kwargs)
        now[0] = 2.0

    def objective(*args, **kwargs):
        assert now[0] == 0.0, "a fresh objective pass started after the synthetic deadline"
        calls.append(True)
        return original_objective(*args, **kwargs)

    with (patch.object(training.time, "perf_counter", lambda: now[0]),
          patch.object(torch.optim.AdamW, "step", step),
          patch.object(training, "_objective", objective)):
        result = recorded_fit(
            unequal_cases(), GENES, training.Control(gamma=0.02),
            model_kwargs=SMALL, max_steps=2, seconds=1,
        )
    r = result.report
    assert len(calls) == 2  # initial + pre-step, with no expired post-step pass
    assert r["status"] == "time_cap" and r["latest_finite_state"]
    assert r["optimizer_attempts"] == r["optimizer_executed"] == 1
    assert r["optimizer_committed"] == 0
    assert r["final_patient_mse"] is None
    assert r["final_patient_mse_status"] == "UNKNOWN_time_cap_no_extra_forward"
    assert close(float(training.patient_mse(result.model, unequal_cases(), result.bank)),
                 r["initial_metrics"]["native_raw_mse"])


def test_deadline_crossed_by_post_step_objective_restores_complete_transaction():
    now, snapshots, captured, calls = [0.0], [], {}, []
    original_step = torch.optim.AdamW.step
    original_objective, original_snapshot = training._objective, training._snapshot

    def snapshot(*args):
        value = original_snapshot(*args)
        snapshots.append(value)
        return value

    def step(optimizer, *args, **kwargs):
        captured["optimizer"] = optimizer
        result = original_step(optimizer, *args, **kwargs)
        assert optimizer.state, "the proposed optimizer transaction must actually execute"
        return result

    def objective(*args, **kwargs):
        assert now[0] == 0.0, "fresh objective started after the synthetic deadline"
        calls.append(True)
        captured["posteriors"] = args[4]
        value = original_objective(*args, **kwargs)
        if len(calls) == 3:  # initial, pre-step, then post-step verification
            now[0] = 2.0
        return value

    with (patch.object(training.time, "perf_counter", lambda: now[0]),
          patch.object(torch.optim.AdamW, "step", step),
          patch.object(training, "_snapshot", snapshot),
          patch.object(training, "_objective", objective)):
        result = recorded_fit(
            unequal_cases(), GENES, training.Control(gamma=0.02),
            model_kwargs=SMALL, max_steps=1, seconds=1,
        )
    report = result.report
    assert len(calls) == 3 and len(snapshots) == 2
    assert report["status"] == "time_cap" and report["latest_finite_state"]
    assert report["optimizer_attempts"] == report["optimizer_executed"] == 1
    assert report["optimizer_committed"] == 0
    assert report["history"][0]["cap_phase"] == "post_step_objective; proposal_rolled_back"
    assert report["history"][0]["committed"] is False
    assert report["latest_metrics"] == report["initial_metrics"]
    assert report["final_patient_mse"] is None
    assert report["final_patient_mse_status"] == "UNKNOWN_time_cap_no_extra_forward"
    actual = original_snapshot(result.model, captured["posteriors"], captured["optimizer"])

    def exact(left, right):
        if isinstance(left, torch.Tensor):
            assert isinstance(right, torch.Tensor) and torch.equal(left, right)
        elif isinstance(left, dict):
            assert isinstance(right, dict) and left.keys() == right.keys()
            for key in left:
                exact(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            assert type(left) is type(right) and len(left) == len(right)
            for first, second in zip(left, right):
                exact(first, second)
        else:
            assert left == right

    exact(actual, snapshots[-1])  # model, every q and full optimizer state
    assert not captured["optimizer"].state


def test_boundary_audits_reject_held_identity_and_changed_raw_count():
    cases = unequal_cases()

    def bad_ids(inner, genes):
        return inner, genes, lambda c: c, {
            "fitted_case_ids": [c.case_id for c in inner] + ["held"],
            "fitted_patient_ids": sorted({c.patient_id for c in inner}),
        }

    with ASSERT.assertRaisesRegex(ValueError, "fitted_case_ids"):
        training._boundary(cases, GENES, bad_ids)

    def bad_counts(inner, genes):
        changed = list(inner)
        changed[0] = replace(changed[0], targets=changed[0].targets + 1)
        return changed, genes, lambda c: c, {
            "fitted_case_ids": [c.case_id for c in inner],
            "fitted_patient_ids": sorted({c.patient_id for c in inner}),
        }

    with ASSERT.assertRaisesRegex(ValueError, "raw observed counts"):
        training._boundary(cases, GENES, bad_counts)


def test_one_invented_lopo_selection_new_final_boundary_and_panel_slicing():
    # This is the sole selection/refit invocation in this file: 2 controls x
    # 2 held patients + 1 final fit, each a single small optimizer step.
    cases = (case("a", "patient_a", [[0, 6], [1, 8]]),
             case("b", "patient_b", [[2, 4], [3, 7]]))
    boundaries = []
    queries = []
    original_fit = training.fit_model

    def count_fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        FIT_REPORTS.append(result.report)
        return result

    def builder(inner, requested):
        ids = tuple(c.case_id for c in inner)
        boundaries.append(ids)
        # Reverse and subset the caller panel. Held targets must use g1, not g0.
        prepared = tuple(replace(c, targets=c.targets[:, [1]], observed=c.observed[:, [1]],
                                 features=c.features * 2, feature_identity="twice-H") for c in inner)

        def transform(query):
            assert query.targets is None and query.observed is None
            queries.append((ids, query.case_id))
            return replace(query, features=query.features * 2, feature_identity="twice-H")

        return prepared, ("g1",), transform, {
            "fitted_case_ids": list(ids),
            "fitted_patient_ids": sorted({c.patient_id for c in inner}),
            "panel_mode": "invented_fit_boundary_subset", "panel_learning": True,
        }

    with patch.object(training, "fit_model", count_fit):
        result = training.select_and_refit(
            cases, GENES, [training.Control(gamma=0, reference_enabled=False),
                          training.Control(gamma=0.03, reference_dropout=0)],
            model_kwargs=SMALL, max_steps=1, seconds_per_fit=10, total_seconds=30,
            boundary_builder=builder,
        )
    r = result.report
    assert r["status"] == "complete", r
    assert boundaries == [("b",), ("a",), ("b",), ("a",), ("a", "b")]
    assert queries == [(("b",), "a"), (("a",), "b"), (("b",), "a"), (("a",), "b")]
    assert result.bank.fitted_case_ids == ("a", "b")
    assert tuple(result.model.gene_ids) == ("g1",)
    assert result.transform_query is not None
    assert r["costs"]["inner_fit_count"] == 4 and r["costs"]["final_fit_count"] == 1
    assert r["costs"]["optimizer_attempts"] == r["costs"]["optimizer_executed"] == r["costs"]["optimizer_committed"] == 5
    assert r["costs"]["model_constructions"] == r["costs"]["bank_constructions"] == 5
    for receipt in r["inner_fits"]:
        assert receipt["held_patient_id"] not in receipt["fit"]["patient_ids"]
        assert receipt["gene_ids"] == ["g1"]
    json.dumps(r, allow_nan=False)
    summary = {
        "fixture_kind": "invented_computational_only", "selection_invocations": 1,
        "fit_count": len(FIT_REPORTS),
        **{name: sum(report[name] for report in FIT_REPORTS) for name in (
            "model_constructions", "bank_constructions", "posterior_constructions",
            "optimizer_attempts", "optimizer_executed", "optimizer_committed")},
        "fit_elapsed_seconds": sum(report["elapsed_seconds"] for report in FIT_REPORTS),
    }
    print("CONSTRUCTED_FIT_WORK " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    torch.set_num_threads(1)
    suite = unittest.TestSuite(unittest.FunctionTestCase(value, description=name)
                               for name, value in tuple(globals().items())
                               if name.startswith("test_") and callable(value))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
