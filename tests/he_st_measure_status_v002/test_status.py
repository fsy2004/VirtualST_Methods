"""Five constructed metadata fault seams through the real immutable v001 GEM.

This suite never invokes an initializer, teacher, optimizer or scientific fit.
Each test uses one fresh CPU64 tiny model, one real GEM control-flow invocation,
an identity profile stub and rejecting frozen-Q fault injection. Temporary neural
trial writes and one backward pass are charged; every final parameter is exact.
"""
from contextlib import ExitStack
import copy
import inspect
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.model import MeasureModel
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_status_v002 import learning as wrapper
from virtualst import he_st_measure_status_v002 as package


AUDIT = {
    "evidence_kind": "constructed_status_metadata_fault_seams_not_scientific",
    "budget": {"planned_real_base_fit_calls": 5, "absolute_fit_call_cap": 6,
               "planned_nn_constructions": 5, "absolute_nn_construction_cap": 8},
    "real_v001_fit_gem_controlflow_calls": 0, "nn_constructions": 0,
    "teacher_learning_calls": 0, "scientific_fits": 0,
    "adamw_calls": 0, "accepted_neural_updates": 0,
    "cases": [],
}


def _fresh_record(name):
    """Hand-written invented pixels/counts; no saved fixture or fitted teacher."""
    op = SupportOperator.from_dense(
        np.array([[1.0, 0.4], [0.25, 1.0]], dtype=np.float64),
        support_ids=("status-support-0", "status-support-1"),
        atom_ids=("status-atom-0", "status-atom-1"),
        convention="invented_status_fault_only")
    pixels = np.arange(24, dtype=np.float64).reshape(2, 3, 2, 2) / 24.0
    image = ImageInputs(pixels, op, ("status-gene-0", "status-gene-1"),
                        "invented-status-fit", "invented-status-section", name)
    return TrainingRecord(image, np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float64),
                          np.ones((2, 2), dtype=np.bool_), np.ones(2, dtype=np.float64),
                          "constructed_integer", "hand-written-status-targets")


def _clock_plan(mode, candidates):
    if mode == "outer_timeout":
        return [("start", 0.0, 0), ("outer_check", 2.0, 0), ("finish", 2.0, 0)]
    checks = candidates if candidates == 8 else candidates + 1
    values = [("start", 0.0, 0), ("outer_check", 0.0, 0)]
    for index in range(checks):
        expired = candidates < 8 and index == candidates
        values.append((f"trial_check_{index + 1}", 2.0 if expired else 0.0, index))
    expired = mode in {"before_first", "after_two", "after_last"}
    values.extend([("post_nonaccepted_decision", 2.0 if expired else 0.0, candidates),
                   ("finish", 2.0 if expired else 0.0, candidates)])
    return values


class TestTerminalStatusFaultSeams(unittest.TestCase):
    """Exactly five real base calls in the intended single fail-fast invocation."""

    def _run_seam(self, mode, trials, raw_status, final_status):
        base = wrapper._base
        # Alias and public signature checks consume no model or fit budget.
        self.assertIs(package.FitOptions, base.FitOptions)
        self.assertIs(package.FitResult, base.FitResult)
        self.assertIs(wrapper.FitOptions, base.FitOptions)
        self.assertIs(wrapper.FitResult, base.FitResult)
        self.assertEqual(inspect.signature(wrapper.fit_gem), inspect.signature(base.fit_gem))
        self.assertLess(AUDIT["nn_constructions"], 8)
        record = _fresh_record(mode)
        AUDIT["nn_constructions"] += 1
        model = MeasureModel(n_genes=2, n_profiles=2, hidden=2, seed=20261017)
        self.assertTrue(all(p.device.type == "cpu" and p.dtype == torch.float64
                            for p in model.parameters()))
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        before_profiles = model.get_profiles()
        opts = wrapper.FitOptions(gem_max_steps=1, max_line_trials=8, max_seconds=1.0)
        expected_clock = _clock_plan(mode, trials)
        evidence = {"case": mode, "candidate_q_calls": 0, "gradient_q_calls": 0,
                    "actual_backward_hooks": 0, "temporary_trial_parameter_sets": 0,
                    "clock_calls": [], "nn_constructions": 1,
                    "real_v001_fit_gem_controlflow_calls": 0,
                    "profile_stub_calls": 0, "set_profiles_identity_noop_calls": 0,
                    "actual_wall_seconds": None, "passed": False}
        AUDIT["cases"].append(evidence)
        captured = {}

        def clock():
            position = len(evidence["clock_calls"])
            self.assertLess(position, len(expected_clock), "unexpected monotonic call")
            label, value, expected_candidates = expected_clock[position]
            self.assertEqual(evidence["candidate_q_calls"], expected_candidates,
                             f"clock/candidate ordering at {label}")
            evidence["clock_calls"].append({"position": position + 1, "label": label,
                                            "value": value,
                                            "candidates_completed": expected_candidates})
            return value

        def profile_identity(C, D, **kwargs):
            evidence["profile_stub_calls"] += 1
            self.assertEqual(C.shape, (2, 2))
            self.assertEqual(D.shape, (2, 2))
            return SimpleNamespace(B=before_profiles, status="CONVERGED", kkt_residual=0.0,
                                   iterations=0, cost={"root_evaluations": 0,
                                   "numerical_optimization_calls": 0, "learning_updates": 0})

        def set_profiles_identity(values):
            evidence["set_profiles_identity_noop_calls"] += 1
            self.assertIs(values, before_profiles)
            self.assertTrue(np.array_equal(values, model.get_profiles()))

        def rejecting_q(current, pixels, T, E, reference, lambda_R):
            self.assertIs(current, model)
            if torch.is_grad_enabled():
                evidence["gradient_q_calls"] += 1
                self.assertEqual(evidence["gradient_q_calls"], 1)
                q = sum(parameter.sum() for parameter in current.neural_parameters())

                def count_backward(gradient):
                    evidence["actual_backward_hooks"] += 1
                    return gradient

                q.register_hook(count_backward)
                return q
            evidence["candidate_q_calls"] += 1
            evidence["temporary_trial_parameter_sets"] += 1
            self.assertTrue(all(not torch.equal(parameter.detach(), before[name])
                                for name, parameter in base._named_neural(current)))
            self.assertTrue(torch.equal(current.profile_logits.detach(), before["profile_logits"]))
            return torch.tensor(-1e12, dtype=torch.float64)

        original_fit = base.fit_gem

        def real_fit_spy(*args, **kwargs):
            self.assertLess(AUDIT["real_v001_fit_gem_controlflow_calls"], 6)
            AUDIT["real_v001_fit_gem_controlflow_calls"] += 1
            evidence["real_v001_fit_gem_controlflow_calls"] += 1
            raw = original_fit(*args, **kwargs)
            captured.update(result=raw, history=copy.deepcopy(raw.history),
                            cost=copy.deepcopy(raw.cost), info=copy.deepcopy(raw.fit_info))
            evidence["raw_status"] = raw.status
            evidence["raw_history_statuses"] = [row["status"] for row in raw.history]
            evidence["raw_fit_info_status"] = raw.fit_info["status"]
            evidence["raw_cost"] = copy.deepcopy(raw.cost)
            return raw

        def forbidden_adamw(*args, **kwargs):
            AUDIT["adamw_calls"] += 1
            raise AssertionError("AdamW is outside these status-only seams")

        wall_start = time.perf_counter()
        try:
            with ExitStack() as stack:
                spy = stack.enter_context(patch.object(base, "fit_gem", side_effect=real_fit_spy))
                stack.enter_context(patch.object(base.time, "monotonic", side_effect=clock))
                profiles = stack.enter_context(patch.object(base, "solve_profiles", side_effect=profile_identity))
                set_profiles = stack.enter_context(patch.object(model, "set_profiles", side_effect=set_profiles_identity))
                stack.enter_context(patch.object(base, "frozen_neural_q", side_effect=rejecting_q))
                allocations = stack.enter_context(patch.object(base, "stream_allocations", wraps=base.stream_allocations))
                exposures = stack.enter_context(patch.object(base, "neural_exposures", wraps=base.neural_exposures))
                forwards = stack.enter_context(patch.object(model, "forward", wraps=model.forward))
                components = stack.enter_context(patch.object(model, "components", wraps=model.components))
                restores = stack.enter_context(patch.object(base, "_restore_neural", wraps=base._restore_neural))
                rollbacks = stack.enter_context(patch.object(model, "load_state_dict", wraps=model.load_state_dict))
                stack.enter_context(patch.object(torch.optim, "AdamW", side_effect=forbidden_adamw))
                result = wrapper.fit_gem(record, model, options=opts,
                                         allowed_fit_sources=("invented-status-fit",),
                                         held_sources=("invented-status-held",))
                spy.assert_called_once_with(record, model, initial_neural_state=None, options=opts,
                                            allowed_fit_sources=("invented-status-fit",),
                                            held_sources=("invented-status-held",))
                evidence.update(actual_model_forward_calls=forwards.call_count,
                                actual_components_calls=components.call_count,
                                allocation_primitive_calls=allocations.call_count,
                                exposure_primitive_calls=exposures.call_count,
                                profile_stub_calls=profiles.call_count,
                                set_profiles_identity_noop_calls=set_profiles.call_count,
                                neural_restore_calls=restores.call_count,
                                full_state_rollback_calls=rollbacks.call_count)
            raw = captured["result"]
            self.assertEqual(raw.status, raw_status)
            self.assertEqual(result.status, final_status)
            self.assertEqual(result.fit_info["status"], final_status)
            self.assertIs(result.model, raw.model)
            self.assertIs(result.model, model)
            self.assertIs(result.cost, raw.cost)
            self.assertIs(result.fit_info["cost"], raw.cost)
            self.assertIs(result.fit_info["history"], result.history)
            self.assertIs(type(raw), base.FitResult)
            self.assertIs(type(result), base.FitResult)
            self.assertEqual(raw.history, captured["history"], "raw historical rows mutated")
            self.assertEqual(raw.cost, captured["cost"], "cost counters changed")
            self.assertEqual(raw.fit_info, captured["info"], "raw fit metadata mutated")
            self.assertEqual(result.cost["accepted_line_trials"], 0)
            self.assertEqual(result.cost["neural_updates"], 0)
            self.assertEqual(result.cost["bp_optimizer_steps"], 0)
            self.assertEqual(result.cost["initializer_calls"], 0)
            self.assertEqual(result.cost["profile_iterations"], 0)
            self.assertEqual(result.cost["line_trials"], trials)
            self.assertEqual(result.cost["rejected_line_trials"], trials)
            self.assertEqual(evidence["candidate_q_calls"], trials)
            self.assertEqual(len(evidence["clock_calls"]), len(expected_clock))
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), f"changed final parameter: {name}")
            evidence["all_final_parameters_bitwise_unchanged"] = True
            if mode == "outer_timeout":
                self.assertIs(result, raw)
                self.assertEqual(result.history, [{"step": 0, "objective": result.history[0]["objective"],
                                                  "status": "INITIAL"}])
                self.assertEqual(evidence["gradient_q_calls"], 0)
                self.assertEqual(evidence["actual_backward_hooks"], 0)
                self.assertEqual(evidence["actual_model_forward_calls"], 1)
                self.assertEqual(evidence["actual_components_calls"], 1)
                for key in ("allocation_primitive_calls", "exposure_primitive_calls", "profile_stub_calls",
                            "set_profiles_identity_noop_calls", "neural_restore_calls"):
                    self.assertEqual(evidence[key], 0, key)
                self.assertEqual(result.cost["neural_forward_calls"], 1)
                self.assertEqual(result.cost["q_evaluations"], 0)
                self.assertEqual(result.cost["backward_calls"], 0)
                self.assertEqual(result.cost["objective_evaluations"], 1)
                evidence["raw_mismatch_reproduced"] = False
            else:
                self.assertEqual(raw.history[-1]["status"], "STALLED_LINE_SEARCH")
                self.assertEqual(raw.history[-1]["line_trials"], trials)
                self.assertEqual(result.history[-1]["status"], final_status)
                self.assertEqual(result.history[:-1], raw.history[:-1])
                self.assertIs(result.history[0], raw.history[0])
                self.assertEqual({key: value for key, value in result.history[-1].items() if key != "status"},
                                 {key: value for key, value in raw.history[-1].items() if key != "status"})
                if final_status == raw_status and raw.history[-1]["status"] == final_status:
                    self.assertIs(result, raw)
                else:
                    self.assertIsNot(result, raw)
                    self.assertIsNot(result.history, raw.history)
                    self.assertIsNot(result.history[-1], raw.history[-1])
                    self.assertIsNot(result.fit_info, raw.fit_info)
                self.assertEqual(evidence["gradient_q_calls"], 1)
                self.assertEqual(evidence["actual_backward_hooks"], 1)
                self.assertEqual(evidence["actual_model_forward_calls"], 2)
                self.assertEqual(evidence["actual_components_calls"], 3)
                for key in ("allocation_primitive_calls", "exposure_primitive_calls", "profile_stub_calls",
                            "set_profiles_identity_noop_calls", "neural_restore_calls"):
                    self.assertEqual(evidence[key], 1, key)
                self.assertEqual(result.cost["neural_forward_calls"], trials + 4)
                self.assertEqual(result.cost["q_evaluations"], trials + 1)
                self.assertEqual(result.cost["backward_calls"], 1)
                self.assertEqual(result.cost["objective_evaluations"], 2)
                self.assertEqual(result.cost["profile_cost"]["root_evaluations"], 0.0)
                self.assertEqual(result.cost["allocation_cost"]["learning_updates"], 0.0)
                self.assertEqual(result.cost["allocation_cost"]["numerical_optimization_calls"], 0.0)
                evidence["raw_mismatch_reproduced"] = raw.status != raw.history[-1]["status"]
            self.assertEqual(evidence["full_state_rollback_calls"], 0)
            self.assertEqual({key: value for key, value in result.fit_info.items()
                              if key not in {"status", "history"}},
                             {key: value for key, value in raw.fit_info.items()
                              if key not in {"status", "history"}})
            self.assertEqual(result.fit_info["objective_initial"], result.fit_info["objective_final"])
            evidence.update(final_status=result.status,
                            final_history_statuses=[row["status"] for row in result.history],
                            final_cost=copy.deepcopy(result.cost),
                            injected_cost_seconds=result.cost["seconds"],
                            returned_same_fit_result_object=result is raw,
                            retained_model_object=result.model is raw.model,
                            retained_cost_object=result.cost is raw.cost,
                            passed=True)
            AUDIT["accepted_neural_updates"] += result.cost["neural_updates"]
        finally:
            evidence["actual_wall_seconds"] = time.perf_counter() - wall_start

    def test_01_deadline_before_first_trial(self):
        self._run_seam("before_first", 0, "TIME_LIMIT", "TIME_LIMIT")

    def test_02_deadline_after_two_rejected_candidates(self):
        self._run_seam("after_two", 2, "TIME_LIMIT", "TIME_LIMIT")

    def test_03_all_eight_rejected_without_expiry(self):
        self._run_seam("full_rejection", 8, "STALLED_LINE_SEARCH", "STALLED_LINE_SEARCH")

    def test_04_deadline_after_final_rejected_candidate(self):
        self._run_seam("after_last", 8, "TIME_LIMIT", "STALLED_LINE_SEARCH")

    def test_05_outer_timeout_before_q(self):
        self._run_seam("outer_timeout", 0, "TIME_LIMIT", "TIME_LIMIT")
