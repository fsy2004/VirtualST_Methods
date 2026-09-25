"""Literal C13-B1 correctness checks; no development context is generated."""

from fractions import Fraction
import time
import unittest
from unittest.mock import patch

import numpy as np

from src import c12_report_planner as c12
from src import c13_report_planner as c13


EPS = Fraction(1, 20)


def fixture(mixed: bool = False) -> c12.Problem:
    worlds = 5 if mixed else 3
    a = np.ones((worlds, 4), dtype=np.float64)
    b = np.full((worlds, 4), 1.5, dtype=np.float64)
    if mixed:
        a[1, 0] = a[3, 2] = .25
        b[2, 1] = b[4, 3] = .25
        masses = (92, 2, 2, 2, 2)
    else:
        a[1, :2] = a[2, 2:] = .25
        b[1, :2] = b[2, 2:] = .25
        masses = (94, 3, 3)
    y = np.empty((worlds, 8, 2), dtype=np.float64)
    y[:, 0::2, 0], y[:, 1::2, 0] = 2 + a, 2 - a
    y[:, 0::2, 1], y[:, 1::2, 1] = 3 + b, 3 - b
    return c12.compile_problem(2, c12.NativeScenarios(y, masses, 100,
                                                        np.ones(8, dtype=int)), 4)


def clock(seconds: float = 15) -> c12.WorkClock:
    return c12.WorkClock(time.perf_counter() + seconds)


def state(problem: c12.Problem, *items: tuple[str, str]) -> c12.State:
    return c12._as_state([problem.option(path, kind) for path, kind in items])


def test_ancestor_removal_loses_all_parent_credit() -> None:
    problem = fixture()
    parent = state(problem, ("0", "CH"))
    tracker = c13.CompletionTracker(problem, clock(), {EPS: parent}, (EPS,))
    outside = tracker._outside(EPS, "00")
    assert outside == c12.EMPTY
    child = state(problem, ("00", "CH"))
    completed = tracker._candidate(outside, child)
    assert completed == child
    assert completed.value_num == child.value_num
    assert completed.cost == child.cost
    tracker.emit("00", child, "literal-ancestor")
    assert tracker.best[EPS] == child  # tie is resolved by lower physical cost


def test_shared_world_failure_survives_removal() -> None:
    problem = fixture()
    initial = state(problem, ("00", "C"), ("01", "C"))
    c12.validate_state(problem, initial, EPS)
    assert problem.option("00", "C").fail_mask == problem.option("01", "C").fail_mask
    tracker = c13.CompletionTracker(problem, clock(), {EPS: initial}, (EPS,))
    outside = tracker._outside(EPS, "00")
    assert outside.selected == (("01", "C"),)
    assert outside.mask == problem.option("01", "C").fail_mask
    completed = tracker._candidate(outside, state(problem, ("00", "H")))
    assert completed.mask == outside.mask
    c12.validate_state(problem, completed, EPS)


def test_full_report_canonical_tie() -> None:
    problem = fixture()
    old = state(problem, ("01", "CH"))
    new = state(problem, ("00", "CH"))
    assert old.value_num == new.value_num and old.cost == new.cost and old.mask == new.mask
    assert problem.report_code(new.selected) < problem.report_code(old.selected)
    tracker = c13.CompletionTracker(problem, clock(), {EPS: old}, (EPS,))
    tracker.emit("", new, "root-tie")
    assert tracker.best[EPS] == new
    assert tracker.accepted_updates == 1 and tracker.strict_updates == 0


def test_before_and_after_validation_deadlines_preserve_incumbent() -> None:
    problem = fixture()
    candidate = state(problem, ("00", "CH"))
    now = [0.0]
    timer = c12.WorkClock(1.0, now=lambda: now[0])
    tracker = c13.CompletionTracker(problem, timer, {EPS: c12.EMPTY}, (EPS,))
    now[0] = 1.0
    with unittest.TestCase().assertRaises(TimeoutError):
        tracker.emit("", candidate, "expired-before")
    assert tracker.best[EPS] == c12.EMPTY

    now = [0.0]
    timer = c12.WorkClock(1.0, now=lambda: now[0])
    tracker = c13.CompletionTracker(problem, timer, {EPS: c12.EMPTY}, (EPS,))
    real_validation = c12.validate_state

    def crossing(*args, **kwargs):
        result = real_validation(*args, **kwargs)
        now[0] = 1.0
        return result

    with patch.object(c12, "validate_state", side_effect=crossing):
        with unittest.TestCase().assertRaises(TimeoutError):
            tracker.emit("", candidate, "expired-after")
    assert tracker.best[EPS] == c12.EMPTY

    expired = c12.WorkClock(time.perf_counter() - 1)
    for solver in (c13.completed_mask_dp, c13.completed_set_dp):
        result = solver(problem, expired, {EPS: c12.EMPTY}, (EPS,))
        assert result.proposals[EPS] == c12.EMPTY and not result.complete


def test_both_full_searches_equal_exhaustive_utility() -> None:
    for problem in (fixture(), fixture(mixed=True)):
        truth = c12.exhaustive_tiny(problem)
        for solver in (c13.completed_mask_dp, c13.completed_set_dp):
            result = solver(problem, clock())
            assert result.complete, (solver.__name__, result.status)
            assert result.diagnostics["root_completed"]
            for eps in c12.EPSILONS:
                report = result.proposals[eps]
                c12.validate_state(problem, report, eps)
                assert report.value_num == truth[eps].value_num
                if solver is c13.completed_mask_dp:
                    assert report == truth[eps]


def test_valid_early_local_improvement_before_root_completion() -> None:
    problem = fixture()
    parent = state(problem, ("0", "CH"))
    pair = state(problem, ("00", "CH"), ("01", "CH"))
    assert pair.value_num > parent.value_num
    original = c13.CompletionTracker.emit
    triggered = [False]
    timer = clock()

    def stop_after_pair(self, path, local, source):
        original(self, path, local, source)
        if path == "0" and local == pair and source == "generated-join":
            triggered[0] = True
            timer.stop_reason = "deadline"

    with patch.object(c13.CompletionTracker, "emit", stop_after_pair):
        result = c13.completed_mask_dp(problem, timer, {EPS: parent}, (EPS,))
    assert triggered[0]
    assert not result.complete and not result.diagnostics["root_completed"]
    assert result.proposals[EPS] == pair
    first = result.diagnostics["first_strict_verified_improvement"][str(EPS)]
    assert first["path"] != "" and first["to_value_num"] > first["from_value_num"]
    assert first["transition_index"] < result.transitions
    c12.validate_state(problem, result.proposals[EPS], EPS)


def test_cache_hit_emissions_use_current_location() -> None:
    problem = fixture()
    result = c13.completed_mask_dp(problem, clock())
    assert result.complete and result.cache_hits > 0
    assert result.diagnostics["completion_proposals"] > 0
    for eps, report in result.proposals.items():
        c12.validate_state(problem, report, eps)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            suite.addTest(unittest.FunctionTestCase(function, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
