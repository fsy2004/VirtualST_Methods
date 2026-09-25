"""Offline artificial boundary checks for mode_kernel; no scientific inputs."""

from fractions import Fraction as F
from itertools import product
import inspect
import math
import unittest

from mode_kernel import (ModeSystem, all_reports, attack_energy,
                         attack_energy_for_mode, calibration_score,
                         component_score, deploy, report_score,
                         split_quantile, strict_bad_count)


def independent_score(system: ModeSystem, report: tuple[int, ...]) -> F:
    """Alternative exact oracle: choose cheapest required coordinates per mode."""
    needed = len(report) // 3 + 1
    return min(sum(sorted(max(F(0), system.margins[j] - mode[j]) ** 2
                          for j in report)[:needed], F(0))
               for mode in system.means)


def independent_t(system: ModeSystem, error: tuple[F, F, F]) -> F:
    bad = []
    for report in all_reports():
        failures = sum(error[j] >= system.margins[j] for j in report)
        if 3 * failures > len(report):
            bad.append(independent_score(system, report))
    return max(bad, default=F(0))


class ModeKernelTests(unittest.TestCase):
    def test_full_family_and_strict_eta_boundary(self) -> None:
        system = ModeSystem(((0, 0, 0),), (1, 1, 1))
        self.assertEqual(len(all_reports()), 7)
        self.assertEqual(tuple(map(strict_bad_count, all_reports())),
                         (1, 1, 1, 1, 1, 1, 2))
        self.assertEqual(report_score(system, (0,)), 1)
        self.assertEqual(report_score(system, (0, 1)), 1)
        self.assertEqual(report_score(system, (0, 1, 2)), 2)
        self.assertEqual(calibration_score(system, (0, 0, 0)), 0)
        self.assertEqual(calibration_score(system, (1, 0, 0)), 1)
        self.assertEqual(calibration_score(system, (1, 1, 0)), 2)
        self.assertEqual(calibration_score(system, (1, 1, 1)), 2)

    def test_union_modes_avoid_convex_center_phantom(self) -> None:
        union = ModeSystem(((2, -2, 0), (-2, 2, 0)), (1, 1, 10))
        center = ModeSystem(((0, 0, 0),), (1, 1, 10))
        self.assertEqual(attack_energy_for_mode(union, 0, (0, 1)), 9)
        self.assertEqual(attack_energy_for_mode(union, 1, (0, 1)), 9)
        self.assertEqual(attack_energy(union, (0, 1)), 9)
        self.assertEqual(report_score(union, (0, 1, 2)), 9)
        self.assertEqual(report_score(center, (0, 1, 2)), 2)
        self.assertEqual(component_score(union, (0, 0, 0)), 8)
        self.assertEqual(component_score(center, (0, 0, 0)), 0)

    def test_one_mode_governs_each_entire_counterfactual(self) -> None:
        system = ModeSystem(((1, 0, 0), (0, 1, 0)), (1, 1, 10))
        # Mixing the best coordinate of each mode would incorrectly cost zero.
        self.assertEqual(attack_energy_for_mode(system, 0, (0, 1)), 1)
        self.assertEqual(attack_energy_for_mode(system, 1, (0, 1)), 1)
        self.assertEqual(attack_energy(system, (0, 1)), 1)

    def test_t_max_and_mode_min_do_not_commute(self) -> None:
        system = ModeSystem(((0, -2, 2), (-2, 0, 2)), (1, 1, 1))
        error = (F(1), F(1), F(0))  # claims 0,1 wrong; claim 2 correct
        self.assertEqual(report_score(system, (0, 1, 2)), 1)
        self.assertEqual(calibration_score(system, error), 1)
        # The wrong order min_k max_{bad S} J_k(S) equals nine here.
        per_mode_t = []
        for k in range(len(system.means)):
            one_mode = ModeSystem((system.means[k],), system.margins)
            per_mode_t.append(calibration_score(one_mode, error))
        self.assertEqual(min(per_mode_t), 9)
        # Restricting the full report's attack E to observed wrong {0,1}
        # would give ten; its true J attacks {0,2} under mode 0 instead.
        self.assertEqual(attack_energy(system, (0, 1)), 10)
        self.assertEqual(attack_energy_for_mode(system, 0, (0, 2)), 1)

    def test_duplicate_modes_and_permutation_are_invariant(self) -> None:
        modes = ((0, -2, 2), (-2, 0, 2))
        original = ModeSystem(modes, (1, 1, 1))
        reversed_modes = ModeSystem(tuple(reversed(modes)), (1, 1, 1))
        duplicated = ModeSystem((modes[0], modes[1], modes[0]), (1, 1, 1))
        errors = tuple(product((F(0), F(1), F(2)), repeat=3))
        for report in all_reports():
            expected = report_score(original, report)
            self.assertEqual(report_score(reversed_modes, report), expected)
            self.assertEqual(report_score(duplicated, report), expected)
        for error in errors:
            expected = calibration_score(original, error)
            self.assertEqual(calibration_score(reversed_modes, error), expected)
            self.assertEqual(calibration_score(duplicated, error), expected)
        for system in (reversed_modes, duplicated):
            self.assertEqual(split_quantile(
                tuple(calibration_score(system, e) for e in errors), F(1, 4)),
                split_quantile(
                    tuple(calibration_score(original, e) for e in errors), F(1, 4)))
        singleton = ModeSystem((modes[0],), (1, 1, 1))
        twin = ModeSystem((modes[0], modes[0]), (1, 1, 1))
        for report in all_reports():
            self.assertEqual(report_score(singleton, report), report_score(twin, report))

    def test_independent_exhaustive_score_and_t_oracle(self) -> None:
        system = ModeSystem(((0, 0, 0), (2, -1, F(1, 2)),
                             (-2, F(3, 2), -1), (1, 1, 1)),
                            (F(3, 2), 1, 2))
        for report in all_reports():
            self.assertEqual(report_score(system, report),
                             independent_score(system, report))
        for error in product((F(0), F(1), F(2)), repeat=3):
            self.assertEqual(calibration_score(system, error),
                             independent_t(system, error))

    def test_quantile_rank_and_strict_release_tie(self) -> None:
        alpha = F(1, 20)
        self.assertEqual(split_quantile(tuple(range(19)), alpha), 18)
        self.assertEqual(split_quantile(tuple(range(20)), alpha), 19)
        self.assertEqual(split_quantile(tuple(range(18)), alpha), math.inf)
        self.assertEqual(split_quantile((), alpha), math.inf)
        system = ModeSystem(((0, 0, 0),), (1, 1, 1))
        supports = (("R", "A"), ("R", "B"), ("R", "C"))
        costs = {"R": 5, "A": 1, "B": 1, "C": 1}
        self.assertIsNone(deploy(system, 2, supports, costs, 8).report)
        self.assertIsNone(deploy(system, math.inf, supports, costs, 8).report)

    def test_shared_support_charged_once_and_fixed_ties(self) -> None:
        system = ModeSystem(((0, 0, 0),), (1, 1, 1))
        supports = (("R", "A"), ("R", "B"), ("R", "C"))
        costs = {"R": 5, "A": 1, "B": 1, "C": 1}
        selected = deploy(system, 0, supports, costs, 7)
        self.assertEqual(selected.report, (0, 1))
        self.assertEqual(selected.union_cost, 7)
        self.assertEqual(selected.utility, 2)
        self.assertEqual(selected.score, 1)
        self.assertEqual(deploy(system, 0, supports, costs, 8).report,
                         (0, 1, 2))
        self.assertEqual(deploy(system, 0, supports, costs, 5).report, None)

    def test_deployment_interface_has_no_observed_error(self) -> None:
        self.assertNotIn("observed_error", inspect.signature(deploy).parameters)
        system = ModeSystem(((0, 0, 0),), (1, 1, 1))
        supports = (("R", "A"), ("R", "B"), ("R", "C"))
        costs = {"R": 1, "A": 1, "B": 1, "C": 1}
        with self.assertRaises(TypeError):
            deploy(system, 0, supports, costs, 4, observed_error=(2, 2, 2))

    def test_invalid_input_rejected_before_scoring(self) -> None:
        with self.assertRaises(ValueError):
            ModeSystem(((0, 0, 0),) * 5, (1, 1, 1))
        with self.assertRaises(TypeError):
            ModeSystem(((0.0, 0, 0),), (1, 1, 1))
        with self.assertRaises(ValueError):
            ModeSystem(((0, 0, 0),), (1, 0, 1))
        system = ModeSystem(((0, 0, 0),), (1, 1, 1))
        with self.assertRaises(ValueError):
            report_score(system, (1, 0))
        with self.assertRaises(ValueError):
            split_quantile((0, -1), F(1, 2))
        with self.assertRaises(ValueError):
            deploy(system, 0, (("A",), ("B",), ("C",)),
                   {"A": 1, "B": 1}, 2)


if __name__ == "__main__":
    unittest.main()
