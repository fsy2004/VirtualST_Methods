"""Independent finite-history references on explicitly invented tiny fields."""
from collections import defaultdict
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations, product
from math import fsum, sqrt
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry, UnavailableDesignError
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_adaptive_v002.contract import AdaptiveCounts, PreparedContext
from virtualst.method_construction_20261016.query_adaptive_v002.inference import (
    final_endpoint_sets, padding_probability, raw_parent_value, reconstruct_final, water_filling)


def prepare(points):
    points = tuple(points)
    xy = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    design = compile_geometry(tuple(f"{x}x{y}" for x, y in xy), xy,
        query_id="invented-query", source_group="invented-source", geometry_input_id="invented-catalogue")
    H = np.asarray([[x + 2 * y + j / 8 for j in range(8)] for x, y in points], float).reshape(-1, 8)
    image = HOnlyQueryContext(design.fingerprint, design.support_ids, H, "invented-PCA8", "invented-H")
    return PreparedContext(design, image)


def observe(p, field, ids, stage="final"):
    return AdaptiveCounts(p.design.fingerprint, tuple(ids), SIX_GENE_IDS,
        np.asarray([field[v] for v in ids], float).reshape(-1, 6), p.identity, "invented-request", stage)


def edge_value(rows):
    u, v = rows
    return (sum(u[:2]) * sum(v[2:]) + sum(v[:2]) * sum(u[2:])) / 2


def q_reference(i, rows, N):
    # This direct probability rule already satisfies the half-uniform floor;
    # its squared entries are valid scores with this exact water-filling q.
    k = N - 1
    mass = {f: 1 + ((i + 2 * f + int(np.sum(rows))) % 5) for f in range(N) if f != i}
    return {f: Fraction(1, 2 * k) + Fraction(mass[f], 2 * sum(mass.values())) for f in mass}


def scores_for(p, probability_rule=q_reference, calls=None):
    def score(i, pilot):
        if calls is not None:
            calls.append((i, pilot))
        q = probability_rule(i, pilot.counts, p.design.n_edges)
        result = np.zeros(p.design.n_edges)
        for f, value in q.items():
            result[f] = float(value) ** 2
        return result
    return score


def independent_histories(p, field, rule=q_reference):
    """Construct labelled cardinal graph and every history without core helpers.

    Fractions supply exact history mass.  No core final-set, padding, q, parent
    or estimator operation enters this oracle.
    """
    points = {name: tuple(int(x) for x in name.split("x")) for name in p.design.support_ids}
    edges = tuple((a, b) for a, b in combinations(sorted(points), 2)
                  if sum(abs(x - y) for x, y in zip(points[a], points[b])) == 1)
    active = sorted({v for edge in edges for v in edge})
    N = len(edges)
    grouped = defaultdict(list)
    t = [edge_value([field[v] for v in edge]) for edge in edges]
    for i, edge in enumerate(edges):
        rows = np.asarray([field[v] for v in edge])
        q = rule(i, rows, N)
        for f in range(N):
            if f == i:
                continue
            union = set(edge) | set(edges[f])
            remaining = [v for v in active if v not in union]
            paddings = list(combinations(remaining, 4 - len(union)))
            for pad in paddings:
                S = frozenset(union | set(pad))
                weight = Fraction(1, N) * q[f] / len(paddings)
                parent = t[i] + (t[f] - t[i]) / (N * float(q[f]))
                grouped[S].append((weight, parent, i, f, Fraction(1, len(paddings))))
    return t, grouped


def field_for(p, values):
    return {v: np.array([2, 0, values[j], 0, 0, 0], float)
            for j, v in enumerate(p.design.support_ids)}


MATCHING = ((0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1))


def matching_field(p, values):
    result = {v: np.zeros(6) for v in p.design.support_ids}
    for (a, b), value in zip(p.design.edge_ids, values):
        result[a][0] = 2
        result[b][2] = value
    return result


def toy_rule(i, rows, N):
    assert N == 3
    t = edge_value(rows)
    other = [f for f in range(3) if f != i]
    if i == 0 or t == 0:
        return {f: Fraction(1, 2) for f in other}
    if t == 1:
        return {f: Fraction(1, 4) if f == 0 else Fraction(3, 4) for f in other}
    if t == 4:
        return {f: Fraction(4, 7) if f == 0 else Fraction(3, 7) for f in other}
    raise AssertionError("toy specifies only pilot values 0/1/4")


class WaterFillingChecks(unittest.TestCase):
    def test_known_active_solution_KKT_and_unchanged_effective_probabilities(self):
        q = water_filling([0, 0, 1, 100], 0)
        np.testing.assert_allclose(q, [0, 1 / 6, 1 / 6, 2 / 3], atol=2e-16, rtol=0)
        lower = 1 / 6
        m = np.array([0, 0, 1, 100.])
        free = [j for j in (1, 2, 3) if q[j] > lower]
        lagrange = m[free[0]] / q[free[0]] ** 2
        for j in (1, 2, 3):
            if q[j] > lower:
                self.assertAlmostEqual(m[j] / q[j] ** 2, lagrange)
            else:
                self.assertLessEqual(m[j] / lower ** 2, lagrange)
        self.assertFalse(q.flags.writeable)
        with self.assertRaises(ValueError):
            q.setflags(write=True)

    def test_equal_allzero_singlealternative_and_extreme_finite_scale(self):
        for vector in ([0, 7, 7, 7], [0, 0, 0, 0]):
            np.testing.assert_array_equal(water_filling(vector, 0), [0, 1 / 3, 1 / 3, 1 / 3])
        np.testing.assert_array_equal(water_filling([8, 0], 1), [1, 0])
        q = water_filling([0, np.nextafter(0., 1.), 1, np.finfo(float).max], 0)
        self.assertAlmostEqual(fsum(q), 1)
        self.assertGreaterEqual(q[1], 1 / 6)
        np.testing.assert_allclose(water_filling([0, 1e-250, 4e-250, 9e-250], 0),
                                   water_filling([0, 1e250, 4e250, 9e250], 0), atol=2e-16, rtol=0)

    def test_invalid_policy_scores_are_errors(self):
        for values, i in (([1, 2], 0), ([0, -1], 0), ([0, np.nan], 0),
                          ([0, np.inf], 0), ([0, 1j], 0), ([[0, 1]], 0), ([0], 0),
                          ([0, 1], True), ([0, 1], 2), (["0", "1"], 0)):
            with self.subTest(values=values, i=i), self.assertRaises(ValueError):
                water_filling(values, i)

    def test_solution_beats_independent_feasible_grid_for_small_simplex(self):
        for scores in ([0, 1, 9, 36], [0, 0, 4, 4], [0, 2, 3, 5]):
            q = water_filling(scores, 0)
            optimum = sum(scores[j] / q[j] for j in (1, 2, 3))
            # Independent exhaustive feasible grid is a behavioral optimality
            # check, not a second implementation of the active-set algorithm.
            for a in np.linspace(1 / 6, 2 / 3, 45):
                for b in np.linspace(1 / 6, 5 / 6 - a, 45):
                    c = 1 - a - b
                    if c >= 1 / 6 - 1e-14:
                        value = scores[1] / a + scores[2] / b + scores[3] / c
                        self.assertLessEqual(optimum, value + 1e-10)


class AdaptiveInferenceChecks(unittest.TestCase):
    def assert_independent_reference(self, p, field, rule=q_reference):
        t, grouped = independent_histories(p, field, rule)
        self.assertEqual({frozenset(s) for s in final_endpoint_sets(p)}, set(grouped))
        self.assertEqual(sum(sum(h[0] for h in group) for group in grouped.values()), 1)
        estimates, masses, parent_second = [], [], 0.0
        mean_coefficients = np.zeros(p.design.n_edges)
        for S, histories in grouped.items():
            mass = sum(h[0] for h in histories)
            ref = fsum(float(h[0] / mass) * h[1] for h in histories)
            second = fsum(float(h[0] / mass) * h[1] ** 2 for h in histories)
            pred = reconstruct_final(p, observe(p, field, sorted(S)), scores_for(p, rule))
            self.assertAlmostEqual(pred.probability, float(mass), places=13)
            self.assertAlmostEqual(pred.value, ref, places=11)
            self.assertAlmostEqual(pred.parent_conditional_second_moment, second, places=9)
            self.assertAlmostEqual(pred.parent_conditional_mean, ref, places=11)
            self.assertEqual(len(pred.compatible_histories), len(histories))
            self.assertTrue(np.all(pred.coefficients >= 0))
            self.assertAlmostEqual(fsum(pred.coefficients), 1)
            self.assertGreaterEqual(pred.value, min(t[j] for j in pred.observed_edge_indices) - 1e-12)
            self.assertLessEqual(pred.value, max(t[j] for j in pred.observed_edge_indices) + 1e-12)
            mean_coefficients += pred.probability * pred.coefficients
            estimates.append(pred.value)
            masses.append(pred.probability)
            parent_second += float(mass) * second
        target = fsum(t) / len(t)
        self.assertAlmostEqual(fsum(p * z for p, z in zip(masses, estimates)), target, places=11)
        variance = fsum(p * (z - target) ** 2 for p, z in zip(masses, estimates))
        self.assertLessEqual(variance, parent_second - target ** 2 + 1e-9)
        self.assertLessEqual(variance, fsum((v - target) ** 2 for v in t) / len(t) + 1e-9)
        np.testing.assert_allclose(mean_coefficients, np.full(len(t), 1 / len(t)), atol=2e-14, rtol=0)
        return variance

    def test_exhaustive_243_tiny_finite_fields_unbiasedness_and_two_RB_variance_bounds(self):
        p = prepare(((0, 0), (1, 0), (2, 0), (3, 0), (3, 1)))
        for values in product(range(3), repeat=5):
            self.assert_independent_reference(p, field_for(p, values))

    def test_disconnected_and_extra_induced_edges_use_unequal_padding_history_weights(self):
        p = prepare(((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 3)))
        # Last row is isolated and is never in the assay/padding catalogue.
        field = field_for(p, [1, 2, 4, 3, 7, 999])
        self.assert_independent_reference(p, field)
        S = ("0x0", "1x0", "0x1", "1x1")
        pred = reconstruct_final(p, observe(p, field, S), scores_for(p))
        self.assertEqual(len(pred.observed_edge_indices), 4)
        self.assertEqual(len(pred.compatible_histories), 12)
        self.assertEqual({h.padding_probability for h in pred.compatible_histories}, {1., .5})
        self.assertGreater(np.ptp([h.conditional_probability for h in pred.compatible_histories]), 0)
        uniform_history_mean = np.mean([h.parent_value for h in pred.compatible_histories])
        self.assertGreater(abs(uniform_history_mean - pred.value), 1e-3)
        self.assert_independent_reference(prepare(MATCHING), matching_field(prepare(MATCHING), (0, 2, 7)))

    def test_exact_three_disjoint_edge_benefit_and_losing_field(self):
        p = prepare(MATCHING)
        for values in ((0, 1, 4), (0, 4, 1)):
            risk = self.assert_independent_reference(p, matching_field(p, values), toy_rule)
            self.assertAlmostEqual(risk, 587 / 990, places=12)
            self.assertLess(risk, sqrt(17 / 2) - 79 / 36)
        field = matching_field(p, (0, 1, 4))
        expected = [((0, 1), Fraction(1, 4), Fraction(1, 3)),
                    ((0, 2), Fraction(5, 14), Fraction(32, 15)),
                    ((1, 2), Fraction(11, 28), Fraction(23, 11))]
        for edges, mass, value in expected:
            S = sorted({v for e in edges for v in p.design.edge_ids[e]})
            pred = reconstruct_final(p, observe(p, field, S), scores_for(p, toy_rule))
            self.assertAlmostEqual(pred.probability, float(mass), places=14)
            self.assertAlmostEqual(pred.value, float(value), places=14)
        loss = self.assert_independent_reference(p, matching_field(p, (0, 1, 0)), toy_rule)
        uniform = lambda i, rows, N: {f: Fraction(1, N - 1) for f in range(N) if f != i}
        baseline = self.assert_independent_reference(p, matching_field(p, (0, 1, 0)), uniform)
        self.assertAlmostEqual(loss, 1 / 15, places=14)
        self.assertAlmostEqual(baseline, 1 / 18, places=14)
        self.assertAlmostEqual(loss / baseline, 1.2, places=14)

    def test_raw_negative_parent_and_nonnegative_final_with_original_N(self):
        self.assertAlmostEqual(raw_parent_value(1, 0, 3, .25), -1 / 3)
        p = prepare(MATCHING)
        field = matching_field(p, (1, 0, 0))
        rule = lambda i, rows, N: {f: Fraction(1, 4) if f == (i + 1) % N else Fraction(3, 4)
                                  for f in range(N) if f != i}
        S = sorted({v for e in (0, 1) for v in p.design.edge_ids[e]})
        pred = reconstruct_final(p, observe(p, field, S), scores_for(p, rule))
        self.assertTrue(any(h.parent_value < 0 for h in pred.compatible_histories))
        self.assertGreaterEqual(pred.value, 0)
        self.assertAlmostEqual(pred.parent_conditional_mean, pred.value, places=14)
        self.assertEqual(p.design.n_edges, 3)
        self.assertEqual(len(pred.observed_edge_indices), 2)

    def test_only_two_pilot_rows_enter_callback_and_final_is_outside_S_invariant(self):
        p = prepare(((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)))
        field = field_for(p, range(1, 7))
        S = final_endpoint_sets(p)[0]
        calls = []
        a = reconstruct_final(p, observe(p, field, S), scores_for(p, calls=calls))
        self.assertLessEqual(len(calls), 4)
        for i, pilot in calls:
            self.assertEqual(pilot.endpoint_ids, p.design.edge_ids[i])
            self.assertEqual(pilot.counts.shape, (2, 6))
            self.assertEqual(pilot.stage, "pilot")
            self.assertTrue(set(pilot.endpoint_ids).issubset(S))
        mutated = {v: (row if v in S else np.full(6, 99999)) for v, row in field.items()}
        b = reconstruct_final(p, observe(p, mutated, S), scores_for(p))
        self.assertEqual(a.value, b.value)
        self.assertEqual(a.probability, b.probability)
        np.testing.assert_array_equal(a.coefficients, b.coefficients)
        for i in a.conditional_probabilities:
            self.assertEqual(a.conditional_probabilities[i].shape, (p.design.n_edges,))
            np.testing.assert_array_equal(a.conditional_probabilities[i], b.conditional_probabilities[i])
            outside = set(range(p.design.n_edges)) - set(a.observed_edge_indices)
            self.assertTrue(all(a.conditional_probabilities[i][j] > 0 for j in outside))

    def test_same_S_probability_moves_with_observed_RNA(self):
        p = prepare(MATCHING)
        S = sorted({v for e in (0, 1) for v in p.design.edge_ids[e]})
        a = reconstruct_final(p, observe(p, matching_field(p, (0, 1, 4)), S), scores_for(p, toy_rule))
        b = reconstruct_final(p, observe(p, matching_field(p, (0, 4, 1)), S), scores_for(p, toy_rule))
        self.assertAlmostEqual(a.probability, 1 / 4)
        self.assertAlmostEqual(b.probability, 5 / 14)

    def test_constants_zero_and_census_bypass_even_invalid_policy(self):
        p = prepare(MATCHING)
        for constant in (0, 7):
            field = matching_field(p, (constant,) * 3)
            for S in final_endpoint_sets(p):
                pred = reconstruct_final(p, observe(p, field, S), scores_for(p))
                self.assertAlmostEqual(pred.value, constant)
                self.assertAlmostEqual(pred.parent_conditional_second_moment, constant ** 2)
        for points in (((0, 0), (1, 0)), ((0, 0), (1, 0), (2, 0), (3, 3)),
                       ((0, 0), (1, 0), (0, 1), (1, 1))):
            p = prepare(points)
            field = field_for(p, range(1, len(points) + 1))
            def forbidden(*args):
                raise AssertionError("census may not invoke policy")
            pred = reconstruct_final(p, observe(p, field, p.active_endpoint_ids), forbidden)
            target = np.mean([edge_value([field[v] for v in e]) for e in p.design.edge_ids])
            self.assertEqual(pred.probability, 1)
            self.assertAlmostEqual(pred.value, target)
            self.assertFalse(pred.conditional_probabilities)
            self.assertFalse(pred.compatible_histories)
            self.assertEqual(final_endpoint_sets(p), (p.active_endpoint_ids,))

    def test_empty_is_unavailable_and_unsupported_final_S_is_error(self):
        p = prepare(((0, 0), (3, 3)))
        with self.assertRaises(UnavailableDesignError):
            final_endpoint_sets(p)
        with self.assertRaises(UnavailableDesignError):
            reconstruct_final(p, observe(p, {}, ()), None)
        p = prepare(MATCHING)
        S = (p.design.edge_ids[0][0], p.design.edge_ids[0][1],
             p.design.edge_ids[1][0], p.design.edge_ids[2][0])
        with self.assertRaisesRegex(ValueError, "unsupported final S"):
            reconstruct_final(p, observe(p, matching_field(p, (1, 2, 3)), S), scores_for(p))
        with self.assertRaises(TypeError):
            reconstruct_final(p, np.zeros((4, 6)), None)
        S = final_endpoint_sets(p)[0]
        with self.assertRaisesRegex(ValueError, "entire ORIGINAL"):
            reconstruct_final(p, observe(p, matching_field(p, (1, 2, 3)), S), lambda i, obs: np.zeros(2))

    def test_native_permutation_preserves_numerical_answer_and_arrays_are_immutable(self):
        p, reverse = prepare(MATCHING), prepare(MATCHING[::-1])
        field = matching_field(p, (0, 1, 4))
        S = final_endpoint_sets(p)[0]
        a = reconstruct_final(p, observe(p, field, S), scores_for(p, toy_rule))
        b = reconstruct_final(reverse, observe(reverse, field, S[::-1]), scores_for(reverse, toy_rule))
        self.assertEqual(a.value, b.value)
        self.assertEqual(a.probability, b.probability)
        for array in (a.coefficients, *a.conditional_scores.values(), *a.conditional_probabilities.values()):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            a.conditional_scores[0] = np.zeros(3)
        with self.assertRaises(TypeError):
            a.diagnostics["changed"] = 1
        with self.assertRaises(FrozenInstanceError):
            a.value = 5

    def test_full4x4_support_647_sets_1800_histories_and_at_most_4_pilots_12_histories(self):
        p = prepare((x, y) for y in range(4) for x in range(4))
        sets = final_endpoint_sets(p)
        self.assertEqual(len(sets), 647)
        field = field_for(p, range(16))
        _, histories = independent_histories(p, field)
        self.assertEqual(sum(len(v) for v in histories.values()), 1800)
        # This remains source-only constructed enumeration, not runtime or
        # scientific efficacy evidence for the real ROI bank.
        for S in sets:
            calls = []
            pred = reconstruct_final(p, observe(p, field, S), scores_for(p, calls=calls))
            self.assertLessEqual(len(calls), 4)
            self.assertLessEqual(len(pred.compatible_histories), 12)
            self.assertAlmostEqual(pred.probability, float(sum(h[0] for h in histories[frozenset(S)])), places=14)


if __name__ == "__main__":
    unittest.main()
