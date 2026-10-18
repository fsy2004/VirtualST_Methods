"""Constructed arithmetic/gradient contracts; ROOT runs the settled suite."""
import math
import unittest

import torch

from fixture import make_batch
from virtualst.native_query_v001.contracts import (
    FittedPreprocessing, NativeTrainingCase, QueryOutput,
)
from virtualst.native_query_v001.losses import loss_terms
from virtualst.native_query_v001.preprocessing import (
    _average_linkage, _patient_pair_correlations, align_case, fit_preprocessing,
)


def make_case(values, genes, *, case_id="case", patient_id="patient"):
    counts = torch.tensor(values, dtype=torch.float64)
    return NativeTrainingCase(make_batch(case_id=case_id, patient_id=patient_id,
        n=counts.shape[0]), tuple(genes), counts, ~torch.isnan(counts))


def fitted(genes=("a", "b", "c"), groups=(0, 0, 1), scales=(2., 3., 4.)):
    return FittedPreprocessing(tuple(genes), torch.tensor(groups, dtype=torch.int64),
        torch.tensor(scales, dtype=torch.float64),
        torch.zeros(len(genes), dtype=torch.float64), 1., {"gene_ids": list(genes)})


def output_from_leaves(mean, initial, groups=(0, 0, 1)):
    # Construct B*mu independently of the loss module's scatter implementation.
    group_mean = torch.stack([mean[:, [i for i, value in enumerate(groups) if value == group]].sum(1)
        for group in range(max(groups) + 1)], dim=1)
    return QueryOutput(mean, initial, group_mean)


def scalar_pair_reference(counts, observed):
    """Pearson's definition, scalar fsum/hypot, independently per common subset."""
    genes = counts.shape[1]
    result = torch.zeros((genes, genes), dtype=torch.float64)
    insufficient = torch.zeros((genes, genes), dtype=torch.bool)
    constant = torch.zeros((genes, genes), dtype=torch.bool)
    for left in range(genes):
        for right in range(genes):
            pairs = [(math.log1p(float(counts[row, left])), math.log1p(float(counts[row, right])))
                for row in range(counts.shape[0]) if observed[row, left] and observed[row, right]]
            if len(pairs) < 2:
                insufficient[left, right] = True
                continue
            # A rounded sum divided by n need not reproduce a repeated value.
            # Decide exact zero variance from the common observations themselves,
            # before a rounded mean can create a spurious nonzero centered norm.
            if (all(x == pairs[0][0] for x, _ in pairs)
                    or all(y == pairs[0][1] for _, y in pairs)):
                constant[left, right] = True
                continue
            mean_x = math.fsum(x for x, _ in pairs) / len(pairs)
            mean_y = math.fsum(y for _, y in pairs) / len(pairs)
            dx = [x - mean_x for x, _ in pairs]
            dy = [y - mean_y for _, y in pairs]
            nx, ny = math.hypot(*dx), math.hypot(*dy)
            if nx == 0 or ny == 0:
                constant[left, right] = True
                continue
            value = math.fsum((x / nx) * (y / ny) for x, y in zip(dx, dy))
            result[left, right] = min(1., max(-1., value))
    return result, insufficient, constant


class PreprocessingArithmeticTests(unittest.TestCase):
    def patient_cases(self):
        return (
            make_case([[0, 10, 1000], [2, math.nan, 1000]],
                ("a", "b", "only_p1"), case_id="a", patient_id="p1"),
            make_case([[20, 4]], ("b", "a"), case_id="b", patient_id="p1"),
            make_case([[8, 0, 1000], [10, 2, 1000]],
                ("a", "b", "only_p2"), case_id="c", patient_id="p2"),
        )

    def test_patient_equal_panel_q_and_global_moment_across_cases(self):
        cases = self.patient_cases()
        value = fit_preprocessing(cases, panel_size=2)
        self.assertEqual(value.gene_ids, ("b", "a"))
        # Ranking uses per-gene patient means: b=(15+1)/2; a=(2+9)/2.
        ranking = value.metadata["panel_provenance"]["ranking"]
        self.assertEqual([(row["gene_id"], row["patient_equal_raw_mean"]) for row in ranking],
                         [("b", 8.), ("a", 5.5)])
        # q_b=(30/5+2/4)/(2/5+2/4); q_a=(6/5+18/4)/(3/5+2/4).
        torch.testing.assert_close(value.initial_means,
            torch.tensor([65 / 9, 57 / 11], dtype=torch.float64), rtol=1e-14, atol=0)
        torch.testing.assert_close(value.scales, value.initial_means)
        self.assertAlmostEqual(value.global_scale_squared, (520 / 5 + 168 / 4) / 2, places=12)
        statistics = value.metadata["patient_statistics"]
        self.assertEqual([(row["patient_id"], row["supports"], row["observed_entries_panel"])
                          for row in statistics], [("p1", 3, 5), ("p2", 2, 4)])
        self.assertEqual(statistics[0]["case_ids"], ["a", "b"])
        self.assertEqual(statistics[0]["original_entry_weight"], 1 / 5)
        self.assertEqual(value.metadata["training_case_ids"], ["a", "b", "c"])
        self.assertEqual(value.metadata["training_patient_ids"], ["p1", "p2"])
        self.assertEqual(fit_preprocessing(reversed(cases), panel_size=2).identity, value.identity)

    def test_repacking_cases_does_not_reweight_a_patient(self):
        cases = self.patient_cases()
        split = fit_preprocessing(cases, panel_size=2)
        combined = make_case([[1000, 10, 0], [1000, math.nan, 2], [math.nan, 20, 4]],
            ("only_p1", "b", "a"), case_id="combined", patient_id="p1")
        packed = fit_preprocessing((combined, cases[2]), panel_size=2)
        self.assertEqual(split.gene_ids, packed.gene_ids)
        torch.testing.assert_close(split.initial_means, packed.initial_means)
        torch.testing.assert_close(split.group_index, packed.group_index)
        self.assertEqual(split.metadata["grouping"]["pair_flags"],
                         packed.metadata["grouping"]["pair_flags"])
        self.assertAlmostEqual(split.global_scale_squared, packed.global_scale_squared, places=12)

    def test_alignment_keeps_observed_zero_missingness_and_owned_copies(self):
        case = make_case([[math.nan, 0], [5, 2]], ("b", "a"))
        prep = fitted()
        identity = prep.identity
        counts, observed = align_case(case, prep)
        torch.testing.assert_close(counts,
            torch.tensor([[0, math.nan, math.nan], [2, 5, math.nan]], dtype=torch.float64), equal_nan=True)
        torch.testing.assert_close(observed, torch.tensor([[True, False, False], [True, True, False]]))
        self.assertFalse(counts.requires_grad)
        counts[0, 0] = 99
        observed[0, 0] = False
        self.assertEqual(float(case.counts[0, 1]), 0.)
        self.assertTrue(bool(case.observed[0, 1]))
        scales = prep.scales
        scales.zero_()
        metadata = prep.metadata
        metadata["gene_ids"][0] = "changed"
        self.assertEqual(prep.identity, identity)

    def test_lexical_ties_zero_means_and_single_gene_boundary(self):
        case = make_case([[0] * 5, [0] * 5], ("e", "d", "c", "b", "a"))
        value = fit_preprocessing((case,), panel_size=5)
        self.assertEqual(value.gene_ids, ("a", "b", "c", "d", "e"))
        self.assertEqual(value.group_count, 3)
        self.assertEqual(value.group_index.tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(value.metadata["grouping"]["groups"], [["a", "b", "c"], ["d"], ["e"]])
        self.assertEqual([row["merged"] for row in value.metadata["grouping"]["merges"]],
                         [["a", "b"], ["a", "b", "c"]])
        self.assertTrue(bool((value.initial_means == 0).all()))
        self.assertTrue(bool((value.scales == 1).all()))
        self.assertEqual(value.global_scale_squared, 1.)
        only = fit_preprocessing((case,), panel_size=1)
        self.assertEqual(only.gene_ids, ("a",))
        self.assertEqual(only.group_index.tolist(), [0])
        self.assertEqual(only.metadata["grouping"]["merges"], [])
        self.assertEqual(only.metadata["grouping"]["pair_flags"][0]["nonpositive_variance_hex"], "")

    def test_average_linkage_uses_all_member_pairs(self):
        distances = torch.tensor([
            [0, .1, .2, .3, .42], [.1, 0, .2, .3, .42],
            [.2, .2, 0, .6, .42], [.3, .3, .6, 0, .8],
            [.42, .42, .42, .8, 0]], dtype=torch.float64)
        index, groups, merges = _average_linkage(tuple("abcde"), 1 - distances, 2)
        self.assertEqual(groups, [["a", "b", "c", "d"], ["e"]])
        self.assertEqual(index.tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(merges[2]["merged"], ["a", "b", "c", "d"])
        self.assertAlmostEqual(merges[2]["distance"], (.3 + .3 + .6) / 3, places=14)

    def test_pair_correlations_match_scalar_common_row_reference(self):
        counts = torch.tensor([[0, 1, 5, math.nan, 1e-200],
            [1, 3, 5, 7, 2e-200], [3, math.nan, 5, math.nan, 4e-200],
            [7, 15, 5, math.nan, 8e-200]], dtype=torch.float64)
        observed = ~torch.isnan(counts)
        actual = _patient_pair_correlations(counts, observed)
        reference = scalar_pair_reference(counts, observed)
        torch.testing.assert_close(actual[0], reference[0], rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.equal(actual[1], reference[1]))
        self.assertTrue(torch.equal(actual[2], reference[2]))
        self.assertAlmostEqual(float(actual[0][0, 1]), 1., places=12)
        self.assertTrue(bool(actual[1][0, 3]))
        self.assertTrue(bool(actual[2][0, 2]))
        self.assertFalse(bool(actual[1][0, 2]))

    def test_common_subset_variance_survives_distant_patient_mean(self):
        for tiny, constant in ((1e-12, False), (0., True)):
            with self.subTest(tiny=tiny):
                counts = torch.tensor([[0, 0], [tiny, 1], [math.expm1(700), math.nan]],
                                      dtype=torch.float64)
                actual = _patient_pair_correlations(counts, ~torch.isnan(counts))
                self.assertFalse(bool(actual[1][0, 1]))
                self.assertEqual(bool(actual[2][0, 1]), constant)
                self.assertAlmostEqual(float(actual[0][0, 1]), 0. if constant else 1., places=12)

    def test_unavailable_patient_pairs_keep_the_full_patient_denominator(self):
        first = make_case([[0, 0, 0], [1, 1, 1]], tuple("abc"), case_id="a", patient_id="p1")
        second = make_case([[1, math.nan, math.nan], [math.nan, 1, math.nan],
            [math.nan, math.nan, 1]], tuple("abc"), case_id="b", patient_id="p2")
        value = fit_preprocessing((first, second), panel_size=3)
        grouping = value.metadata["grouping"]
        self.assertEqual(grouping["patient_denominator"], 2)
        self.assertAlmostEqual(grouping["merges"][0]["distance"], .5, places=14)
        self.assertEqual(grouping["merges"][0]["merged"], ["a", "b"])
        self.assertEqual(grouping["pair_flags"][1]["insufficient_joint_rows_hex"], "07")
        self.assertEqual(grouping["pair_flags"][1]["available_pairs"], 0)

    def test_representable_global_second_moment_avoids_intermediate_overflow(self):
        case = make_case([[1e154], [1e154]], ("a",))
        value = fit_preprocessing((case,), panel_size=1)
        self.assertTrue(math.isfinite(value.global_scale_squared))
        self.assertAlmostEqual(value.global_scale_squared / 1e308, 1., places=14)
        self.assertAlmostEqual(float(value.initial_means[0]) / 1e154, 1., places=14)
        unsupported = make_case([[1e200]], ("a",))
        with self.assertRaisesRegex(ValueError, "Nonfinite fitted moments"):
            fit_preprocessing((unsupported,), panel_size=1)

    def test_invalid_fit_panel_boundary_rejected(self):
        cases = self.patient_cases()
        with self.assertRaisesRegex(ValueError, "observed in every fitting patient"):
            fit_preprocessing(cases, panel_size=3)
        with self.assertRaisesRegex(ValueError, "case IDs must be unique"):
            fit_preprocessing((cases[0], cases[0]), panel_size=1)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            fit_preprocessing(cases, panel_size=True)


class MaskedLossArithmeticTests(unittest.TestCase):
    def test_exact_raw_group_sums_and_analytic_gradients(self):
        counts = torch.tensor([[0, 3, 4], [1, math.nan, 0],
            [math.nan, 5, math.nan]], dtype=torch.float64)
        observed = ~torch.isnan(counts)
        mean = torch.tensor([[2, 5, 7], [4, 9, 2], [6, 8, 1]], dtype=torch.float64, requires_grad=True)
        initial = torch.tensor([[1, 1, 1], [2, 3, 4], [5, 6, 7]], dtype=torch.float64, requires_grad=True)
        terms = loss_terms(output_from_leaves(mean, initial), counts, observed, fitted())
        self.assertEqual(terms["observed_entries"], 6)
        self.assertEqual(terms["complete_group_rows"], 3)
        self.assertEqual(float(terms["final_sse"].detach()), 39.)
        self.assertEqual(float(terms["initial_sse"].detach()), 32.)
        expected_group = ((4 / 5) ** 2 + (3 / 4) ** 2 + (2 / 4) ** 2) / 2
        self.assertAlmostEqual(float(terms["group_sse"].detach()), expected_group, places=14)
        (terms["final_sse"] + .3 * terms["initial_sse"] + .7 * terms["group_sse"]).backward()
        torch.testing.assert_close(mean.grad, torch.tensor([
            [4 + .7 * 4 / 25, 4 + .7 * 4 / 25, 6 + .7 * 3 / 16],
            [6, 0, 4 + .7 * 2 / 16], [0, 6, 0]], dtype=torch.float64), rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(initial.grad, torch.tensor([
            [.6, -1.2, -1.8], [.6, 0, 2.4], [0, .6, 0]], dtype=torch.float64), rtol=1e-14, atol=1e-14)

    def test_no_observations_retains_zero_gradient_paths(self):
        counts = torch.full((2, 3), math.nan, dtype=torch.float64)
        mean = torch.ones((2, 3), dtype=torch.float64, requires_grad=True)
        initial = torch.full((2, 3), 2., dtype=torch.float64, requires_grad=True)
        terms = loss_terms(output_from_leaves(mean, initial), counts, torch.zeros_like(counts, dtype=torch.bool), fitted())
        total = terms["final_sse"] + terms["initial_sse"] + terms["group_sse"]
        self.assertEqual(float(total.detach()), 0.)
        self.assertEqual((terms["observed_entries"], terms["complete_group_rows"]), (0, 0))
        total.backward()
        self.assertTrue(torch.equal(mean.grad, torch.zeros_like(mean)))
        self.assertTrue(torch.equal(initial.grad, torch.zeros_like(initial)))

    def test_squared_error_overflow_and_group_scale_overflow_rejected(self):
        prep = fitted(("a",), (0,), (1.,))
        for final, initial, target in ((0., 0., 1e200), (0., 1e200, 0.)):
            with self.subTest(final=final, initial=initial, target=target):
                mean = torch.tensor([[final]], dtype=torch.float64, requires_grad=True)
                first = torch.tensor([[initial]], dtype=torch.float64, requires_grad=True)
                with self.assertRaisesRegex(ValueError, "Nonfinite raw squared-error"):
                    loss_terms(output_from_leaves(mean, first, (0,)),
                        torch.tensor([[target]], dtype=torch.float64), torch.ones((1, 1), dtype=torch.bool), prep)
        huge_scales = fitted(("a", "b"), (0, 0), (3e38, 3e38))
        mean = torch.ones((1, 2), dtype=torch.float32, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "Nonfinite group scales"):
            loss_terms(output_from_leaves(mean, mean, (0, 0)), torch.zeros((1, 2), dtype=torch.float64),
                       torch.ones((1, 2), dtype=torch.bool), huge_scales)

    def test_invalid_mask_and_inconsistent_reported_group_mean_rejected(self):
        mean = torch.ones((1, 3), dtype=torch.float64, requires_grad=True)
        counts = torch.zeros((1, 3), dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "NaN exactly at missing"):
            loss_terms(output_from_leaves(mean, mean), counts, torch.zeros_like(counts, dtype=torch.bool), fitted())
        with self.assertRaisesRegex(ValueError, "group_mean must equal"):
            loss_terms(QueryOutput(mean, mean, torch.zeros((1, 2), dtype=torch.float64)),
                       counts, torch.ones_like(counts, dtype=torch.bool), fitted())


if __name__ == "__main__":
    unittest.main()
