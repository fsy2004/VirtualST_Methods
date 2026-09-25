"""Deterministic C12 contract tests; no development seeds are constructed."""

from fractions import Fraction
import json
import time
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np

from src.c12_report_planner import (
    EMPTY, NativeScenarios, State, WorkClock, cached_highs_milp,
    compile_problem, exhaustive_tiny, feasible, joint_greedy, pareto_prune,
    scenario_envelope_dp, sparse_mask_dp, validate_state,
)
from src import c12_report_planner as planner


def literal_witness() -> object:
    """Four pairs A,B,C,D; one shared .03 failure per adjacent pair."""
    amplitudes_c = np.ones((3, 4), dtype=np.float64)
    amplitudes_h = np.full((3, 4), 1.5)
    amplitudes_c[1, :2] = amplitudes_c[2, 2:] = 0.25
    amplitudes_h[1, :2] = amplitudes_h[2, 2:] = 0.25
    y = np.empty((3, 8, 2), dtype=np.float64)
    y[:, 0::2, 0], y[:, 1::2, 0] = 2 + amplitudes_c, 2 - amplitudes_c
    y[:, 0::2, 1], y[:, 1::2, 1] = 3 + amplitudes_h, 3 - amplitudes_h
    return compile_problem(2, NativeScenarios(y, (94, 3, 3), 100,
                                               np.ones(8, dtype=int)), 4)


def literal_mixed_operator_fixture() -> object:
    """A second small native law with nonidentical C/H failure masks."""
    amplitudes_c = np.ones((5, 4), dtype=np.float64)
    amplitudes_h = np.full((5, 4), 1.5)
    amplitudes_c[1, 0] = amplitudes_c[3, 2] = 0.25
    amplitudes_h[2, 1] = amplitudes_h[4, 3] = 0.25
    y = np.empty((5, 8, 2), dtype=np.float64)
    y[:, 0::2, 0], y[:, 1::2, 0] = 2 + amplitudes_c, 2 - amplitudes_c
    y[:, 0::2, 1], y[:, 1::2, 1] = 3 + amplitudes_h, 3 - amplitudes_h
    return compile_problem(2, NativeScenarios(y, (92, 2, 2, 2, 2), 100,
                                               np.ones(8, dtype=int)), 4)


def long_clock() -> WorkClock:
    return WorkClock(time.perf_counter() + 15)


@contextmanager
def expect_error(fragment: str):
    try:
        yield
    except ValueError as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f"expected ValueError containing {fragment!r}")


@contextmanager
def expect_timeout():
    try:
        yield
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected TimeoutError")


def test_native_truth_joint_risk_and_antichain() -> None:
    problem = literal_witness()
    a = problem.option("00", "CH")
    b = problem.option("01", "CH")
    c = problem.option("10", "CH")
    assert a.fail_mask == b.fail_mask == 0b010
    assert problem.option("00", "C").fail_mask == problem.option("00", "H").fail_mask
    assert problem.option("00", "C").question_ids != problem.option("00", "H").question_ids
    assert set(a.question_ids) == set(problem.option("00", "C").question_ids
                                      + problem.option("00", "H").question_ids)
    assert c.fail_mask == 0b100
    assert a.value_num == 194
    assert a.cost == 2
    same_failure = State(4, 0b010, 388, (("00", "CH"), ("01", "CH")))
    validate_state(problem, same_failure, Fraction(1, 20))
    assert not feasible(problem, State(4, 0b110, 388,
                                       (("00", "CH"), ("10", "CH"))),
                        Fraction(1, 20))
    with expect_error("antichain"):
        validate_state(problem, State(4, 0b010, 291,
                                      (("0", "C"), ("00", "CH"))))
    with expect_error("cost"):
        validate_state(problem, State(2, 0b010, 388,
                                      (("00", "CH"), ("01", "CH"))))


def test_native_operators_recompute_weighted_variance() -> None:
    problem = literal_witness()
    # Leaf amplitude b=1.5 yields population variance 2.25; low b=.25
    # yields .0625. Contrast is 2 and .5 respectively.
    assert problem.option("00", "C").fail_mask == 0b010
    assert problem.option("00", "H").fail_mask == 0b010
    law = problem.law
    y = law.y.copy()
    # Unequal support areas change the weighted native variance; the result
    # must derive from the native support values, not a hidden amplitude flag.
    areas = np.ones(8, dtype=int)
    areas[0] = 2
    weighted = compile_problem(2, NativeScenarios(y, law.mass_num,
                                                   law.denominator, areas), 5)
    values = y[0, :2, 1]
    weights = areas[:2]
    mean = np.average(values, weights=weights)
    var = np.average((values - mean) ** 2, weights=weights)
    assert var > float(weighted.tau_h)
    assert weighted.option("00", "CH").cost == 3

    # A manual crossing fixture: the error world's unweighted variance is
    # 2.25, while weights 6:1 make its population variance 54/49 < 37/32.
    a = np.ones((2, 4), dtype=np.float64)
    b = np.asarray([[2.0] * 4, [1.5] * 4], dtype=np.float64)
    field = np.empty((2, 8, 2), dtype=np.float64)
    field[:, 0::2, 0], field[:, 1::2, 0] = 2 + a, 2 - a
    field[:, 0::2, 1], field[:, 1::2, 1] = 3 + b, 3 - b
    unequal = np.ones(8, dtype=int)
    unequal[0] = 6
    crossing = compile_problem(2, NativeScenarios(field, (90, 10), 100,
                                                    unequal), 20)
    assert Fraction(54, 49) < crossing.tau_h < Fraction(9, 4)
    assert crossing.option("00", "C").fail_mask == 0
    assert crossing.option("00", "H").fail_mask == 0b10
    assert crossing.option("00", "CH").fail_mask == 0b10
    assert crossing.option("00", "CH").value_num == 190


def test_empty_null_and_uniform_degeneracy() -> None:
    base = literal_witness().law.y.copy()
    low = np.empty_like(base[0])
    low[0::2, 0], low[1::2, 0] = 2.25, 1.75
    low[0::2, 1], low[1::2, 1] = 3.25, 2.75
    y = np.stack((base[0], low))
    null = compile_problem(2, NativeScenarios(y, (1, 1), 2, np.ones(8, int)), 4)
    for solver in (sparse_mask_dp, scenario_envelope_dp, joint_greedy,
                   cached_highs_milp):
        result = solver(null, long_clock())
        assert result.proposals[Fraction(1, 20)] == EMPTY
    uniform = compile_problem(2, NativeScenarios(base, (1, 1, 1), 3,
                                                   np.ones(8, int)), 4)
    optimum = exhaustive_tiny(uniform, (Fraction(1, 20),))
    assert optimum[Fraction(1, 20)].mask == 0
    zero_budget = compile_problem(2, literal_witness().law, 0)
    assert joint_greedy(zero_budget, long_clock()).proposals[Fraction(1, 20)] == EMPTY


def test_small_exact_optima_agree_with_independent_enumerator() -> None:
    for fixture_index, problem in enumerate(
            (literal_witness(), literal_mixed_operator_fixture())):
        expected = exhaustive_tiny(problem)
        warm = joint_greedy(problem, long_clock()).proposals
        for solver in (sparse_mask_dp, scenario_envelope_dp, cached_highs_milp):
            result = solver(problem, long_clock(), warm)
            assert result.complete, (solver.__name__, result.status, result.diagnostics)
            if fixture_index == 0 and solver in (sparse_mask_dp, scenario_envelope_dp):
                assert result.cache_hits > 0
            for epsilon, target in expected.items():
                found = result.proposals[epsilon]
                validate_state(problem, found, epsilon)
                assert found.value_num == target.value_num
                if solver is sparse_mask_dp:
                    assert found == target
    assert exhaustive_tiny(literal_witness())[Fraction(1, 20)].value_num == 388


def test_dominance_keeps_merge_stable_code_tie() -> None:
    problem = literal_witness()
    # Equal value/cost and a strict mask subset do not justify dropping the
    # lower-code state when a disjoint external mask can equalize union risk.
    a = State(2, 0b010, 194, (("01", "CH"),))
    b = State(2, 0b110, 194, (("00", "CH"),))
    assert problem.report_code(b.selected) < problem.report_code(a.selected)
    retained = pareto_prune((a, b), problem)
    assert a in retained and b in retained


def test_clock_returns_only_predeadline_valid_incumbents() -> None:
    problem = literal_witness()
    expired = WorkClock(time.perf_counter() - 1)
    for solver in (sparse_mask_dp, scenario_envelope_dp, joint_greedy,
                   cached_highs_milp):
        result = solver(problem, expired)
        assert not result.complete or solver is joint_greedy
        for epsilon, state in result.proposals.items():
            validate_state(problem, state, epsilon)
    candidate = State(4, 0b010, 388, (("00", "CH"), ("01", "CH")))
    best = {Fraction(1, 20): EMPTY}
    crossing_clock = WorkClock(3, now=iter((0, 4)).__next__)
    with expect_timeout():
        planner._best_update(best, candidate, problem, (Fraction(1, 20),),
                             crossing_clock)
    assert best[Fraction(1, 20)] == EMPTY
    warm = joint_greedy(problem, long_clock()).proposals
    with patch.object(planner, "_best_update", side_effect=TimeoutError("late replay")):
        result = cached_highs_milp(problem, long_clock(), warm)
    assert not result.complete
    assert result.status == "deadline-during-incumbent-validation"
    assert result.proposals == warm
    memory_clock = WorkClock(time.perf_counter() + 10, max_peak_bytes=1)
    assert memory_clock.expired()
    assert memory_clock.stop_reason == "memory-limit"


def test_mip_start_is_submitted_and_retained() -> None:
    problem = literal_witness()
    warm = joint_greedy(problem, long_clock()).proposals
    reuse = {}
    result = cached_highs_milp(problem, long_clock(), warm, reuse=reuse)
    assert result.complete
    assert len(result.diagnostics["starts"]) == 4
    assert all(row["accepted"] for row in result.diagnostics["starts"])
    assert all(row["primal_feasible"] for row in result.diagnostics["solves"])
    reference = cached_highs_milp(problem, long_clock(), result.proposals,
                                  (Fraction(1, 20),), reuse=reuse)
    assert reference.complete
    assert reference.diagnostics["model_reused"]
    assert reference.proposals[Fraction(1, 20)].value_num == 388
    assert reference.upper_bounds_num[Fraction(1, 20)] == 388
    for number in (float("inf"), float("-inf"), float("nan")):
        safe, label = planner._diagnostic_number(number)
        assert safe is None and label is not None
        json.dumps({"bound": safe, "nonfinite": label}, allow_nan=False)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            suite.addTest(unittest.FunctionTestCase(function, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
