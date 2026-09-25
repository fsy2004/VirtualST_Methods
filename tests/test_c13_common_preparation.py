"""Literal-only equivalence checks for the shared C13A preparation tool."""

from fractions import Fraction
import time
import unittest
from unittest.mock import patch

import numpy as np

from src import c12_report_planner as c12
from src.c13_common_preparation import joint_greedy_fast, build_option_table


def _native(amplitude_c: np.ndarray, amplitude_h: np.ndarray) -> np.ndarray:
    y = np.empty((len(amplitude_c), 2 * amplitude_c.shape[1], 2), dtype=np.float64)
    y[:, 0::2, 0], y[:, 1::2, 0] = 2 + amplitude_c, 2 - amplitude_c
    y[:, 0::2, 1], y[:, 1::2, 1] = 3 + amplitude_h, 3 - amplitude_h
    return y


def literal_problems() -> tuple[c12.Problem, ...]:
    c = np.ones((3, 4), dtype=np.float64)
    h = np.full((3, 4), 1.5)
    c[1, :2] = c[2, 2:] = 0.25
    h[1, :2] = h[2, 2:] = 0.25
    witness_y = _native(c, h)
    witness = c12.compile_problem(2, c12.NativeScenarios(
        witness_y, (94, 3, 3), 100, np.ones(8, dtype=int)), 4)

    c = np.ones((5, 4), dtype=np.float64)
    h = np.full((5, 4), 1.5)
    c[1, 0] = c[3, 2] = 0.25
    h[2, 1] = h[4, 3] = 0.25
    mixed = c12.compile_problem(2, c12.NativeScenarios(
        _native(c, h), (92, 2, 2, 2, 2), 100, np.ones(8, dtype=int)), 4)

    areas = np.ones(8, dtype=int)
    areas[0] = 2
    weighted = c12.compile_problem(2, c12.NativeScenarios(
        witness_y, (94, 3, 3), 100, areas), 5)

    low_c = np.full((1, 4), 0.25)
    low_h = np.full((1, 4), 0.25)
    null_y = np.concatenate((witness_y[:1], _native(low_c, low_h)), axis=0)
    null = c12.compile_problem(2, c12.NativeScenarios(
        null_y, (1, 1), 2, np.ones(8, dtype=int)), 4)
    return witness, mixed, weighted, null


def _clock() -> c12.WorkClock:
    return c12.WorkClock(time.perf_counter() + 10)


class CommonPreparationTests(unittest.TestCase):
    def test_full_exact_equivalence_on_registered_literal_fixtures(self) -> None:
        for problem in literal_problems():
            with self.subTest(masses=problem.law.mass_num, areas=tuple(problem.law.areas)):
                original = c12.joint_greedy(problem, _clock())
                accelerated = joint_greedy_fast(problem, _clock())
                self.assertTrue(original.complete)
                self.assertTrue(accelerated.complete)
                self.assertEqual(accelerated.status, original.status)
                self.assertEqual(accelerated.transitions, original.transitions)
                self.assertEqual(accelerated.proposals, original.proposals)
                self.assertEqual(tuple(accelerated.proposals), c12.EPSILONS)
                for epsilon, state in accelerated.proposals.items():
                    self.assertEqual(c12.validate_state(problem, state, epsilon), state)

    def test_stable_option_identity_and_exact_ancestry(self) -> None:
        problem = literal_problems()[1]
        table = build_option_table(problem, _clock())
        self.assertIsNotNone(table)
        assert table is not None
        expected = tuple(sorted(problem.all_options(),
                                key=lambda o: problem.option_bits[(o.node_path, o.kind)]))
        self.assertEqual(table.options, expected)
        for i, option in enumerate(table.options):
            conflicts = table.conflicts_with(i)
            for j, other in enumerate(table.options):
                self.assertEqual(bool(conflicts[j]), c12._conflict(option.node_path,
                                                                    other.node_path))
        masks = np.asarray([o.fail_mask for o in table.options], dtype=np.uint64)
        self.assertEqual(tuple(map(int, table.masses(masks))),
                         tuple(problem.law.mask_mass(o.fail_mask) for o in table.options))

    def test_deadline_never_donates_late_table_or_incumbent(self) -> None:
        problem = literal_problems()[0]
        clock = c12.WorkClock(3, now=iter((0, 4)).__next__)
        result = joint_greedy_fast(problem, clock)
        self.assertFalse(result.complete)
        self.assertEqual(clock.stop_reason, "deadline")
        self.assertEqual(result.proposals, {eps: c12.EMPTY for eps in c12.EPSILONS})
        for epsilon, state in result.proposals.items():
            c12.validate_state(problem, state, epsilon)

        current_time = [0]
        late_clock = c12.WorkClock(1, now=lambda: current_time[0])
        original_validate = c12.validate_state

        def crossing_validate(*args, **kwargs):
            validated = original_validate(*args, **kwargs)
            if validated.selected:
                current_time[0] = 2
            return validated

        with patch.object(c12, "validate_state", side_effect=crossing_validate):
            late = joint_greedy_fast(problem, late_clock)
        self.assertFalse(late.complete)
        self.assertEqual(late_clock.stop_reason, "deadline")
        self.assertEqual(late.proposals, {eps: c12.EMPTY for eps in c12.EPSILONS})

    def test_integer_overflow_uses_original_exact_fallback(self) -> None:
        witness = literal_problems()[0]
        multiplier = 10**17
        law = c12.NativeScenarios(witness.law.y,
                                  tuple(m * multiplier for m in witness.law.mass_num),
                                  witness.law.denominator * multiplier,
                                  witness.law.areas)
        large = c12.compile_problem(2, law, witness.budget)
        self.assertIsNone(build_option_table(large, _clock()))
        self.assertEqual(joint_greedy_fast(large, _clock()).proposals,
                         c12.joint_greedy(large, _clock()).proposals)


if __name__ == "__main__":
    unittest.main()
