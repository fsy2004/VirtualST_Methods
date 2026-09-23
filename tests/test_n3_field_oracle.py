"""Independent analytic fixtures for the tiny exact field oracle; no ST data."""
from fractions import Fraction as F
from itertools import combinations
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n3_field_oracle import exact_attack, exact_report, exact_family_score


class FieldOracleTests(unittest.TestCase):
    def check_kkt(self, B, margins, result):
        self.assertIsNotNone(result.witness)
        self.assertIsNotNone(result.dual)
        x, dual, indices = result.witness, result.dual, result.indices
        self.assertEqual(result.energy, sum(v * v for v in x))
        self.assertTrue(all(v >= 0 for v in dual))
        for i, lam in zip(indices, dual):
            slack = sum(F(a) * b for a, b in zip(B[i], x)) - F(margins[i])
            self.assertGreaterEqual(slack, 0)
            self.assertEqual(lam * slack, 0)
        for j in range(len(x)):
            self.assertEqual(x[j], sum(F(B[i][j]) * lam for i, lam in zip(indices, dual)))
        # Weak duality plus equality proves the reported primal minimum.
        self.assertEqual(result.energy,
                         2 * sum(F(margins[i]) * lam for i, lam in zip(indices, dual))
                         - sum(v * v for v in x))

    def test_one_halfspace_has_cauchy_schwarz_energy(self):
        result = exact_attack([[3, 4]], [5], [0])
        self.assertEqual(result.energy, F(1))
        self.assertEqual(result.witness, (F(3, 5), F(4, 5)))
        self.check_kkt([[3, 4]], [5], result)

    def test_orthogonal_halfspaces_and_nonpositive_margins(self):
        B, m = [[2, 0, 0], [0, -3, 0], [0, 0, 1]], [3, 2, -9]
        result = exact_attack(B, m, [0, 1, 2])
        self.assertEqual(result.energy, F(9, 4) + F(4, 9))
        self.assertEqual(result.witness, (F(3, 2), F(-2, 3), F(0)))
        self.check_kkt(B, m, result)

    def test_oblique_intersection_matches_analytic_projection(self):
        B, m = [[1, 0], [1, 1]], [2, 3]
        result = exact_attack(B, m, [0, 1])
        self.assertEqual(result.witness, (F(2), F(1)))
        self.assertEqual(result.energy, F(5))
        self.check_kkt(B, m, result)

    def test_singular_positive_duplicates_keep_strongest_constraint(self):
        B, m = [[1, 2], [2, 4], [3, 6]], [1, 4, 3]
        result = exact_attack(B, m, [0, 1, 2])
        self.assertEqual(result.energy, F(4, 5))
        self.assertEqual(result.witness, (F(2, 5), F(4, 5)))
        self.check_kkt(B, m, result)

    def test_degenerate_feasible_equality_does_not_need_slater(self):
        B, m = [[1], [-1], [2]], [1, -1, 2]
        result = exact_attack(B, m, [0, 1, 2])
        self.assertEqual(result.energy, F(1))
        self.check_kkt(B, m, result)

    def test_low_rank_infeasibility_is_infinity_without_fake_witness(self):
        result = exact_attack([[1], [-1]], [1, 1], [0, 1])
        self.assertEqual(result.energy, math.inf)
        self.assertIsNone(result.witness)
        self.assertIsNone(result.dual)
        self.assertGreater(result.active_sets_checked, 0)

    def test_zero_row_distinguishes_impossible_from_tie_failure(self):
        self.assertEqual(exact_attack([[0, 0]], [1], [0]).energy, math.inf)
        zero = exact_attack([[0, 0]], [0], [0])
        self.assertEqual(zero.energy, 0)
        self.assertEqual(zero.witness, (F(0), F(0)))

    def test_negative_margin_can_bind_when_another_constraint_moves_field(self):
        B, m = [[1, 0], [-1, 1]], [2, -1]
        result = exact_attack(B, m, [0, 1])
        self.assertEqual(result.witness, (F(2), F(1)))
        self.assertEqual(result.energy, F(5))
        self.check_kkt(B, m, result)

    def test_empty_attack_is_zero_but_empty_report_is_infinity(self):
        attack = exact_attack([[1, 2]], [1], [])
        self.assertEqual(attack.energy, F(0))
        self.assertEqual(attack.witness, (F(0), F(0)))
        report = exact_report([[1, 2]], [1], [1], F(0), [])
        self.assertEqual(report.energy, math.inf)
        self.assertIsNone(report.witness)
        self.assertEqual(exact_family_score([[1, 2]], [1], [1], F(0), [[]], [True]), F(0))

    def test_binary_float_is_exact_and_not_decimal_rounded(self):
        result = exact_attack([[1.0]], [0.1], [0])
        self.assertEqual(result.energy, F.from_float(0.1) ** 2)
        self.assertNotEqual(result.energy, F(1, 100))

    def test_strict_equal_weight_threshold_requires_two_failures(self):
        B, m = [[1, 0], [0, 1]], [1, 2]
        result = exact_report(B, m, [1, 1], F(1, 2), [0, 1])
        self.assertEqual(result.energy, F(5))
        self.assertEqual(result.failed_indices, (0, 1))

    def test_noninteger_weight_just_above_threshold_cannot_be_lost_to_epsilon(self):
        delta = F(1, 10**12)
        result = exact_report([[1, 0], [0, 1]], [1, 2],
                              [F(1, 2) + delta, F(1, 2) - delta], F(1, 2), [0, 1])
        self.assertEqual(result.energy, F(1))
        self.assertEqual(result.failed_indices, (0,))

    def test_report_can_be_zero_when_already_failing_at_margin_tie(self):
        result = exact_report([[1, 0], [0, 1]], [0, 2], [2, 1], F(1, 2), [0, 1])
        self.assertEqual(result.energy, F(0))

    def test_eta_one_has_no_bad_subset_and_family_score_zero(self):
        args = ([[1]], [1], [1], F(1))
        self.assertEqual(exact_report(*args, [0]).energy, math.inf)
        self.assertEqual(exact_family_score(*args, [[0]], [True]), F(0))

    def test_family_max_only_over_truly_bad_reports(self):
        B, m, w = [[1, 0], [0, 1]], [1, 2], [1, 1]
        family = [[], [0], [1], [0, 1]]
        self.assertEqual(exact_family_score(B, m, w, F(1, 2), family, [True, False]), F(1))
        self.assertEqual(exact_family_score(B, m, w, F(1, 2), family, [True, True]), F(5))
        self.assertEqual(exact_family_score(B, m, w, F(1, 2), family, [False, False]), F(0))

    def test_impossible_joint_attack_can_give_infinite_family_score(self):
        self.assertEqual(exact_family_score([[1], [-1]], [1, 1], [1, 1], F(1, 2),
                                            [[0, 1]], [True, True]), math.inf)

    def test_reports_match_independent_diagonal_knapsack_calculation(self):
        B = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
        m, w, eta = [F(1), F(2), F(3), F(4)], [F(1, 3), F(2, 5), F(4, 7), F(1)], F(2, 5)
        for size in range(1, 5):
            for report in combinations(range(4), size):
                threshold = eta * sum(w[i] for i in report)
                expected = min(sum(m[i]**2 for i in subset)
                               for k in range(1, size + 1)
                               for subset in combinations(report, k)
                               if sum(w[i] for i in subset) > threshold)
                self.assertEqual(exact_report(B, m, w, eta, report).energy, expected)

    def test_invalid_nonfinite_inputs_fail_instead_of_certifying(self):
        for value in (math.nan, math.inf, -math.inf, True, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                exact_attack([[1]], [value], [0])
        for weights, eta in (([0], 0), ([-1], 0), ([1], -1), ([1], 2)):
            with self.subTest(weights=weights, eta=eta), self.assertRaises(ValueError):
                exact_report([[1]], [1], weights, eta, [0])

    def test_explicit_size_and_index_errors_are_not_infeasibility(self):
        for B, m, indices in (([[1]] * 11, [1] * 11, list(range(11))),
                               ([[1] * 17], [1], [0]),
                               ([[1]], [1], [0, 0]), ([[1]], [1], [-1]),
                               ([[1]], [1], [True]), ([[1], [1, 2]], [1, 1], [0])):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                exact_attack(B, m, indices)
        with self.assertRaises(ValueError):
            exact_family_score([[1]], [1], [1], 0, [[0]], [1])

    def test_ten_seeded_rational_systems_bound_and_release_safety(self):
        # Independent exact oracle checks the separate floating-proposal path.
        # Seeds define arithmetic fixtures, not simulated biological evidence.
        from n3_joint_field import (QuerySystem, ReportFamily, propose_attack_bounds,
                                    conflict_bank, certify_report)
        released_count = 0
        unreachable_count = 0
        for seed in range(10):
            rng = random.Random(915000 + seed)
            n, dimension = 2 + seed % 4, 1 + seed % 3
            B = [[F(rng.randrange(-2, 3), rng.randrange(1, 4)) for _ in range(dimension)]
                 for _ in range(n)]
            margins = [F(rng.randrange(-1, 4), rng.randrange(1, 4)) for _ in range(n)]
            weights = [F(rng.randrange(1, 5), rng.randrange(1, 5)) for _ in range(n)]
            if seed == 0:
                B, margins = [[F(1)], [F(-1)]], [F(1), F(1)]
            system = QuerySystem(tuple(map(tuple, B)), tuple(margins), tuple(weights),
                                 tuple(f"q{i}" for i in range(n)), "b" * 64)
            reports = tuple((i,) for i in range(n)) + (tuple(range(n)),)
            family = ReportFamily(reports, tuple((f"a{i}", "reference") for i in range(n)),
                                  tuple((f"a{i}", 1) for i in range(n)) + (("reference", 1),),
                                  F(n + 1), "b" * 64)
            subsets = ((), (0,), tuple(range(n // 2)), tuple(range(n)))
            for subset in subsets:
                exact = exact_attack(B, margins, subset)
                proposed = propose_attack_bounds(system, subset, max_iterations=30)
                with self.subTest(seed=seed, attack=subset):
                    self.assertLessEqual(proposed.lower, exact.energy)
                    self.assertLessEqual(exact.energy, proposed.upper)
                    if exact.energy == math.inf:
                        unreachable_count += 1
                        self.assertEqual(proposed.upper, math.inf)
                        self.assertIsNone(proposed.witness)
                    elif proposed.witness is not None:
                        self.assertTrue(all(sum(a * x for a, x in zip(B[i], proposed.witness))
                                            >= margins[i] for i in subset))
            eta = F(1, 2)
            for q in (F(0), F(1, 2)):
                bank = conflict_bank(system, q, max_order=2, max_subsets=16, max_iterations=30)
                for report in reports:
                    exact = exact_report(B, margins, weights, eta, report)
                    result = certify_report(system, family, report, eta, q, bank=bank)
                    with self.subTest(seed=seed, report=report, q=q):
                        if result.released:
                            released_count += 1
                            self.assertGreater(exact.energy, q)
            # Exact attack-radius equality must never become a safe release.
            exact_full = exact_report(B, margins, weights, eta, reports[-1])
            if exact_full.energy != math.inf:
                tied = certify_report(system, family, reports[-1], eta, exact_full.energy)
                with self.subTest(seed=seed, radius_tie=True):
                    self.assertFalse(tied.released)
        self.assertGreater(released_count, 0, "Fixtures must exercise actual releases")
        self.assertGreater(unreachable_count, 0, "Fixtures must preserve unreachable attacks")


if __name__ == "__main__":
    unittest.main()
