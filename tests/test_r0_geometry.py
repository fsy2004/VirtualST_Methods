"""Small exact-oracle and leakage-boundary fixtures for R0 geometry."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from src import r0_geometry as geometry


def _output(section: str, patient: str, role: str, errors: np.ndarray,
            predicted: np.ndarray | None = None, observed: np.ndarray | None = None):
    genes = errors.shape[1]
    return SimpleNamespace(
        fold=0, arm="local_plus_section_mean", role=role,
        section_id=section, patient_id=patient,
        gene_ids=tuple(f"g{index}" for index in range(genes)),
        regional_error_standardized=errors,
        predicted_contrast=np.zeros((3, genes)) if predicted is None else predicted,
        observed_contrast=np.zeros((3, genes)) if observed is None else observed,
    )


def _fold() -> SimpleNamespace:
    p1a = _output("p1a", "p1", "residual", np.zeros((4, 2)))
    p1b = _output("p1b", "p1", "residual", np.full((4, 2), 2.0))
    p2a = _output("p2a", "p2", "residual", np.full((4, 2), 4.0))
    predicted = np.array([[1.5, 0.0], [1.5, 0.0], [1.5, 0.0]])
    observed = np.array([[1.5, np.nan], [1.5, 0.0], [0.0, 0.0]])
    evaluation = _output("p3a", "p3", "evaluation", np.zeros((4, 2)), predicted, observed)
    return SimpleNamespace(
        roles=SimpleNamespace(fold=0, residual=("p1", "p2"), evaluation=("p3",)),
        selected_gene_ids=("g0", "g1"),
        outputs=(p1a, p1b, p2a, evaluation),
    )


def _cost_table() -> dict[int, geometry.SupportCost]:
    return {mask: geometry.SupportCost(mask.bit_count() * 10,
                                        mask.bit_count() * 0.2,
                                        mask.bit_count() * 100.0)
            for mask in range(16)}


def _report(gene: str, targets: tuple[int, ...], score: float,
            status: str = "good", outcomes: tuple[str, ...] | None = None) -> geometry.Report:
    if outcomes is None:
        outcomes = tuple("correct" for _ in targets)
    return geometry.Report("p3", "section", gene, 0, targets,
                           tuple(1 for _ in targets), tuple(1.0 for _ in targets),
                           1 | sum(1 << target for target in targets),
                           score, status, outcomes)


class R0GeometryTests(unittest.TestCase):
    def test_patient_section_balanced_second_moment_and_bias_only(self):
        fold = _fold()
        fit = geometry.fit_error_shapes(fold)
        self.assertAlmostEqual(fit.bias[0, 0], 2.5)  # (mean(0,2) + 4)/2
        self.assertAlmostEqual(fit.regional_second_moment[0, 0, 0], 9.0)  # (mean(0,4)+16)/2
        self.assertAlmostEqual(fit.regional_covariance[0, 0, 0], 2.75)
        self.assertAlmostEqual(fit.diagonal_floor[0], 9e-6)
        self.assertAlmostEqual(fit.query_shapes["propagated_diagonal_regional"][0, 0, 1], 9.0 + 9e-6)
        centered = geometry.bias_only_shape_fit(fit)
        self.assertEqual(centered.variant, "bias_only")
        self.assertAlmostEqual(centered.regional_second_moment[0, 0, 0], 2.75)
        self.assertAlmostEqual(centered.diagonal_floor[0], 2.75e-6)

    def test_incomplete_section_excluded_as_whole_and_missing_patient_fails(self):
        fold = _fold()
        incomplete = _output("p1c", "p1", "residual", np.zeros((4, 2)))
        incomplete.regional_error_standardized[0, 1] = np.nan
        fold.outputs = fold.outputs + (incomplete,)
        fit = geometry.fit_error_shapes(fold)
        self.assertEqual(fit.complete_sections_per_gene_patient["g0"]["p1"], 2)
        self.assertEqual(fit.incomplete_sections_per_gene_patient["g1"]["p1"], 1)
        p2 = next(o for o in fold.outputs if o.patient_id == "p2")
        p2.regional_error_standardized[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "no complete"):
            geometry.fit_error_shapes(fold)

    def test_one_two_attack_active_sets_and_correlated_signs(self):
        self.assertAlmostEqual(geometry.minimum_attack_energy(np.array([[1.0]]), [2.0]), 4.0)
        # Constraint 2 is automatically satisfied when constraint 1 is active.
        self.assertAlmostEqual(geometry.minimum_attack_energy(
            np.array([[1.0, 0.9], [0.9, 1.0]]), [1.0, 0.1]), 1.0)
        shape = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
        # For 3 unit claims, strict eta=1/3 requires TWO attacks, never one.
        self.assertAlmostEqual(geometry.report_score(shape, (1, 2, 3), (1, 1, 1), (1, 1, 1)), 4 / 3)
        self.assertAlmostEqual(geometry.report_score(shape, (1, 2, 3), (1, -1, 1), (1, 1, 1)), 2.0)
        self.assertAlmostEqual(geometry.report_score(np.eye(3), (1, 2), (1, 1), (1, 1)), 1.0)

    def test_scaled_covariance_cannot_relax_primal_feasibility(self):
        # Before repair, a covariance-scaled tolerance of 100 admitted x=(0,1)
        # for the first matrix, falsely returning 1e-12 instead of 4+1e-12.
        for large in (1e6, 1e12):
            k = np.diag([1.0, large])
            observed = geometry.minimum_attack_energy(k, (2.0, 1.0))
            self.assertAlmostEqual(observed, 4.0 + 1.0 / large, places=11)
        # Independent rational inverse for an SPD, both-binding pair.
        rational_oracle = Fraction(4, 3)
        self.assertAlmostEqual(geometry.minimum_attack_energy(
            np.array([[1.0, 0.5], [0.5, 1.0]]), (1.0, 1.0)),
            float(rational_oracle))

    def test_unknown_truth_remains_unknown_in_family_and_patient_t(self):
        fold = _fold()
        fit = geometry.fit_error_shapes(fold)
        output = next(o for o in fold.outputs if o.role == "evaluation")
        reports = geometry.enumerate_reports(output, fit, "diagonal_query")
        full = next(r for r in reports if r.gene_id == "g0" and r.targets == (1, 2, 3))
        self.assertEqual(full.claim_outcomes, ("correct", "correct", "wrong"))
        # Alter one contrast truth to missing: report eligibility/J stay fixed.
        output.observed_contrast[0, 0] = np.nan
        unknown_reports = geometry.enumerate_reports(output, fit, "diagonal_query")
        full_unknown = next(r for r in unknown_reports if r.gene_id == "g0" and r.targets == (1, 2, 3))
        self.assertEqual(full_unknown.truth_status, "unknown")
        self.assertAlmostEqual(full_unknown.score_j, full.score_j)
        t = geometry.patient_t("p3", unknown_reports)
        self.assertEqual(t.status, "unknown")
        self.assertIsNone(t.exact_t)
        self.assertGreater(t.known_bad_lower_bound, 0.0)

    def test_any_unknown_claim_makes_primary_report_status_unknown(self):
        fold = _fold()
        fit = geometry.fit_error_shapes(fold)
        output = next(o for o in fold.outputs if o.role == "evaluation")
        output.observed_contrast[:, 0] = (1.5, 1.5, np.nan)
        family = geometry.enumerate_reports(output, fit, "diagonal_query")
        triple = next(r for r in family if r.gene_id == "g0" and r.targets == (1, 2, 3))
        self.assertEqual(triple.claim_outcomes, ("correct", "correct", "unknown"))
        self.assertEqual(triple.truth_status, "unknown")
        output.observed_contrast[:, 0] = (0.0, np.nan, 1.5)
        family = geometry.enumerate_reports(output, fit, "diagonal_query")
        pair = next(r for r in family if r.gene_id == "g0" and r.targets == (1, 2))
        self.assertEqual(pair.claim_outcomes, ("wrong", "unknown"))
        self.assertEqual(pair.truth_status, "unknown")

    def test_shared_union_cost_across_genes_and_q_tie_abstains(self):
        table = _cost_table()
        reports = (
            _report("g1", (1,), 2.0),
            _report("g2", (1,), 2.0),
            _report("g3", (2,), 2.0),
        )
        choice = geometry.select_reports(reports, table, section_id="section", patient_id="p3",
                                         shape_name="diagonal_query", q=1.0, cost_fraction=0.5)
        self.assertEqual(choice.claim_count, 2)  # same R0+R1 support paid once
        self.assertEqual(choice.union_mask, 3)
        self.assertAlmostEqual(choice.union_cost.pixel_area, 0.4)
        ties = (_report("g1", (1,), 1.0),)
        choice_tie = geometry.select_reports(ties, table, section_id="section", patient_id="p3",
                                             shape_name="diagonal_query", q=1.0, cost_fraction=0.5)
        self.assertEqual(choice_tie.claim_count, 0)
        malformed = (_report("g1", (1,), float("nan")),)
        with self.assertRaisesRegex(ValueError, "malformed report"):
            geometry.select_reports(malformed, table, section_id="section", patient_id="p3",
                                    shape_name="diagonal_query", q=1.0, cost_fraction=0.5)

    def test_cost_matched_inversion_availability_and_strict_score_order(self):
        reports = (
            _report("g1", (1,), 2.0, "bad", ("wrong",)),
            _report("g1", (2,), 1.0, "good", ("correct",)),
        )
        half = geometry.audit_inversions(reports, _cost_table(), section_id="section",
                                         patient_id="p3", shape_name="diagonal_query",
                                         cost_fraction=0.5)
        self.assertEqual(half.feasible_matched_pair_count, 0)
        self.assertIsNone(half.inversion_fraction)
        full = geometry.audit_inversions(reports, _cost_table(), section_id="section",
                                         patient_id="p3", shape_name="diagonal_query",
                                         cost_fraction=1.0)
        self.assertEqual(full.feasible_matched_pair_count, 1)
        self.assertEqual(full.inversion_count, 1)
        self.assertEqual(full.inversions[0].common_support_mask, 7)

    def test_fold_evaluation_uses_residual_shape_and_explicit_cost_table(self):
        fold = _fold()
        result = geometry.evaluate_fold(fold, {"p3a": _cost_table()})
        self.assertEqual(result.fold, 0)
        self.assertEqual(len(result.selections), 3 * 4 * 2)
        self.assertEqual(len(result.inversion_audits), 3 * 2)
        self.assertEqual(set(result.patient_t), set(geometry.SHAPE_NAMES))
        self.assertEqual(result.shape_fit.residual_patient_ids, ("p1", "p2"))
        bias = geometry.evaluate_fold(fold, {"p3a": _cost_table()}, variant="bias_only")
        self.assertEqual(bias.shape_fit.variant, "bias_only")
        with self.assertRaisesRegex(ValueError, "capture-cost tables"):
            geometry.evaluate_fold(fold, {})


if __name__ == "__main__":
    unittest.main()
