"""N3 finite mathematical fixtures; no scientific performance evidence."""
import inspect
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n3_reporting import (Comparison, Region, ReportPolicy, calibrate_ltt,
                          evaluate_report, generate_report)


class SpatialReportingTests(unittest.TestCase):
    def setUp(self):
        self.areas = {"a": 1., "b": 1., "c": 2., "r": 1.}
        self.regions = [Region("A", ("a",), "AB"), Region("B", ("b",), "AB"),
                        Region("AB", ("a", "b")), Region("C", ("c",)),
                        Region("R", ("r",))]
        self.comparisons = [Comparison("a-r", "A", "R"), Comparison("b-r", "B", "R"),
                            Comparison("ab-c", "AB", "C")]

    def report(self, values, order=("a-r", "b-r"), threshold=0., tau=0., reject=False):
        return generate_report(values, self.areas, self.regions, self.comparisons,
                               ReportPolicy("fixed", order, threshold, reject),
                               tau=tau, area_unit="fixture_area")

    def test_inference_has_no_truth_parameter_and_strict_prediction_tie_abstains(self):
        self.assertNotIn("true_values", inspect.signature(generate_report).parameters)
        r = self.report({"a": 1., "b": -1., "c": 0., "r": 0.}, tau=1.)
        self.assertEqual(r.claims, ())

    def test_effect_claim_is_false_when_correct_sign_does_not_exceed_tau(self):
        r = self.report({"a": 2., "b": -2., "c": 0., "r": 0.}, tau=1.)
        e = evaluate_report(r, {"a": 1., "b": -0.5, "c": 0., "r": 0.})
        self.assertEqual(e["fdp"], 1.)
        self.assertEqual(e["false_claim_ids"], ["a-r", "b-r"])

    def test_negative_direction_and_threshold_equality(self):
        r = self.report({"a": -3., "b": -2., "c": 0., "r": 0.}, threshold=2., tau=1.)
        self.assertEqual([c.comparison_id for c in r.claims], ["a-r"])
        self.assertEqual(r.claims[0].direction, -1)
        self.assertEqual(evaluate_report(r, {"a": -2., "b": 0., "c": 0., "r": 0.})["fdp"], 0.)

    def test_parent_and_child_cannot_be_reported_together(self):
        r = self.report({"a": 6., "b": 0., "c": 1., "r": 0.}, ("ab-c", "a-r"))
        self.assertEqual([c.comparison_id for c in r.claims], ["ab-c"])
        self.assertEqual(r.rejections["a-r"], "overlapping_report_support")
        self.assertEqual(r.claims[0].predicted_delta, 2.)
        e = evaluate_report(r, {"a": 6., "b": 0., "c": 4., "r": 0.})
        self.assertEqual(e["fdp"], 1.)  # Parent uses C, not the child's R reference.

    def test_shared_reference_and_target_support_use_unions(self):
        r = self.report({"a": 4., "b": 2., "c": 0., "r": 0.})
        e = evaluate_report(r, {"a": 4., "b": 2., "c": 0., "r": 0.})
        self.assertEqual(e["reported_support_area"], 3.)  # A + B + R once.
        self.assertEqual(e["target_union_area"], 2.)
        self.assertEqual(e["target_area_fraction"], 0.4)
        self.assertEqual(e["target_area_weighted_mean_region_area"], 1.)

    def test_weighted_merge_and_area_limit_are_explicit_not_diameter(self):
        values = {"a": 6., "b": 0., "c": 0., "r": 0.}
        weighted_areas = {**self.areas, "b": 3.}
        r = generate_report(values, weighted_areas, self.regions, self.comparisons,
                            ReportPolicy("merged", ("ab-c",)), tau=0., area_unit="um2")
        self.assertEqual(r.claims[0].predicted_delta, 1.5)
        limited = generate_report(values, weighted_areas, self.regions, self.comparisons,
                                  ReportPolicy("limited", ("ab-c",), max_region_area=3.),
                                  tau=0., area_unit="um2")
        self.assertEqual(limited.claims, ())
        self.assertEqual(limited.rejections["ab-c"], "region_area_exceeds_limit")
        self.assertNotIn("diameter", evaluate_report(r, values))

    def test_repeated_comparisons_cannot_inflate_discoveries(self):
        values = {"a": 4., "b": 2., "c": 0., "r": 0.}
        with self.assertRaises(ValueError):
            self.report(values, ("a-r", "a-r"))
        with self.assertRaises(ValueError):
            generate_report(values, self.areas, self.regions,
                            self.comparisons + [self.comparisons[0]],
                            ReportPolicy("p", ("a-r",)), tau=0., area_unit="test")
        for duplicate in (Comparison("renamed", "A", "R"), Comparison("reversed", "R", "A")):
            with self.assertRaises(ValueError):
                generate_report(values, self.areas, self.regions,
                                self.comparisons + [duplicate],
                                ReportPolicy("p", ("a-r", duplicate.comparison_id)),
                                tau=0., area_unit="test")

    def test_more_rejection_can_increase_fdp(self):
        prediction = {"a": 0.9, "b": 0.7, "c": 0., "r": 0.}
        truth = {"a": -1., "b": 1., "c": 0., "r": 0.}
        loose = evaluate_report(self.report(prediction), truth)
        strict = evaluate_report(self.report(prediction, threshold=0.8), truth)
        self.assertEqual((loose["fdp"], strict["fdp"]), (0.5, 1.))

    def test_reject_all_has_zero_risk_and_zero_utility(self):
        e = evaluate_report(self.report({"a": 4., "b": 2., "c": 0., "r": 0.}, reject=True),
                            {"a": -4., "b": -2., "c": 0., "r": 0.})
        self.assertEqual((e["fdp"], e["target_union_area"], e["reported_support_area"]), (0., 0., 0.))

    def test_invalid_geometry_values_and_tau_fail_closed(self):
        values = {"a": 4., "b": 2., "c": 0., "r": 0.}
        for tau in (-1., float("nan")):
            with self.assertRaises(ValueError):
                self.report(values, tau=tau)
        with self.assertRaises(ValueError):
            self.report({**values, "a": float("nan")})
        with self.assertRaises(ValueError):
            generate_report(values, self.areas,
                            self.regions + [Region("overlap", ("a", "c"))],
                            self.comparisons, ReportPolicy("p", ("a-r",)), tau=0., area_unit="test")
        with self.assertRaises(ValueError):
            evaluate_report(self.report(values), {"a": 1.})

    def test_corrupted_public_report_cannot_silently_score_zero_errors(self):
        truth = {"a": 4., "b": 2., "c": 0., "r": 0.}
        report = self.report(truth)
        first = report.claims[0]
        for changed in (replace(first, direction=0), replace(first, tau=float("nan")),
                        replace(first, tau=-1.), replace(first, predicted_delta=float("nan")),
                        replace(first, target_id="missing"), replace(first, reference_id="A")):
            with self.subTest(claim=changed), self.assertRaises(ValueError):
                evaluate_report(replace(report, claims=(changed,)), truth)
        with self.assertRaises(ValueError):
            evaluate_report(replace(report, claims=(first, first)), truth)
        parent = self.report(truth, ("ab-c",)).claims[0]
        with self.assertRaises(ValueError):
            evaluate_report(replace(report, claims=(first, parent)), truth)

    def test_arithmetic_overflow_is_rejected(self):
        with self.assertRaises(ValueError):
            self.report({"a": 1e308, "b": 1., "c": 0., "r": -1e308})
        report = self.report({"a": 4., "b": 2., "c": 0., "r": 0.})
        with self.assertRaises(ValueError):
            evaluate_report(report, {"a": 1e308, "b": 1., "c": 0., "r": -1e308})


class PatientLTTTests(unittest.TestCase):
    def calibrate(self, losses, **overrides):
        losses = np.asarray(losses, dtype=float)
        kwargs = dict(patient_ids=tuple(f"P{i}" for i in range(losses.shape[0])),
                      strategy_ids=tuple(f"S{j}" for j in range(losses.shape[1])),
                      preregistered_strategy_ids=tuple(f"S{j}" for j in range(losses.shape[1])),
                      strategy_rank=tuple(f"S{j}" for j in range(losses.shape[1])),
                      alpha=0.1, delta=0.05, patients_iid=True,
                      policies_fixed_before_calibration=True,
                      calibration_disjoint_from_training=True)
        kwargs.update(overrides)
        return calibrate_ltt(losses, **kwargs)

    def test_eight_patients_with_zero_empirical_loss_cannot_certify(self):
        r = self.calibrate(np.zeros((8, 1)))
        self.assertEqual(r.n_patients, 8)
        self.assertEqual(r.passing_strategy_ids, ())
        self.assertIsNone(r.selected_strategy_id)
        self.assertGreater(r.p_values[0], 0.8)

    def test_more_strategies_have_a_real_multiplicity_cost(self):
        one = self.calibrate(np.zeros((150, 1)))
        two = self.calibrate(np.zeros((150, 2)))
        self.assertEqual(one.selected_strategy_id, "S0")
        self.assertIsNone(two.selected_strategy_id)

    def test_only_passing_set_can_supply_the_pre_ranked_choice(self):
        losses = np.zeros((300, 3))
        losses[:, 0] = 0.9
        r = self.calibrate(losses, strategy_rank=("S0", "S2", "S1"))
        self.assertEqual(r.passing_strategy_ids, ("S1", "S2"))
        self.assertEqual(r.selected_strategy_id, "S2")
        self.assertEqual(r.p_values[0], 1.)

    def test_patient_identity_completeness_and_predefinition_are_mandatory(self):
        for override in ({"patient_ids": ("P1", "P1")}, {"patient_ids": ("P1", "unknown")},
                         {"patients_iid": False}, {"policies_fixed_before_calibration": False},
                         {"calibration_disjoint_from_training": False},
                         {"preregistered_strategy_ids": ("extra", "S0")},
                         {"strategy_rank": ()}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.calibrate(np.zeros((2, 1)), **override)
        for losses in ([[np.nan]], [[1.1]], [[-0.1]]):
            with self.assertRaises(ValueError):
                self.calibrate(losses)

    def test_missing_patients_cannot_be_silently_dropped(self):
        with self.assertRaises(ValueError):
            self.calibrate(np.zeros((3, 1)), patient_ids=("P1", "P2"))
        with self.assertRaises(ValueError):
            self.calibrate(np.zeros((3, 2)), strategy_ids=("S0",),
                           preregistered_strategy_ids=("S0",), strategy_rank=("S0",))


if __name__ == "__main__":
    unittest.main()
