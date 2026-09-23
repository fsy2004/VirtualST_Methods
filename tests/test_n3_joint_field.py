"""Independent B09 certificate, measurement-cost and patient-role checks.

All fixtures are artificial arithmetic problems, not scientific ST evidence.
"""
from dataclasses import replace
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from n3_field_oracle import exact_attack, exact_report, exact_family_score
from n3_joint_field import (
    QuerySystem, ReportFamily, from_field, verified_dual, verified_primal,
    propose_attack_bounds, conflict_bank, spectral_capacity, certify_report,
    calibration_upper, calibrate_patients, deploy_calibrated,
)


DESIGN = 'a' * 64


def system(B, margins=None, weights=None, design=DESIGN):
    n = len(B)
    return QuerySystem(tuple(map(tuple, B)), tuple(margins or [1] * n),
                       tuple(weights or [1] * n), tuple(f'q{i}' for i in range(n)), design)


def family(n, reports=None, design=DESIGN):
    return ReportFamily(tuple(reports if reports is not None else [tuple(range(n))]),
                        tuple((f't{i}', 'ref') for i in range(n)),
                        tuple([(f't{i}', 1) for i in range(n)] + [('ref', 1)]),
                        F(n + 1), design)


def diagonal(n, first=1):
    return [[(first if i == 0 else 1) if i == j else 0 for j in range(n)] for i in range(n)]


class JointFieldTests(unittest.TestCase):
    def test_field_compilation_keeps_direction_threshold_and_binary_input(self):
        s = from_field([3, 1], [[1, 0], [0, 1]], [[1, -1], [-1, 1]],
                       [1, -1], [F(1, 2), 0.1], [1, 2], ['ab', 'ba'], DESIGN)
        self.assertEqual(s.B, ((F(-1), F(1)), (F(-1), F(1))))
        self.assertEqual(s.margins, (F(3, 2), F(2) - F.from_float(0.1)))

    def test_shared_reference_cost_is_charged_once_and_not_omitted(self):
        ok = family(2)
        self.assertEqual(ok.max_cost, 3)
        with self.assertRaises(ValueError):
            replace(ok, max_cost=F(2))

    def test_unknown_support_and_outside_report_are_rejected(self):
        with self.assertRaises(ValueError):
            replace(family(1), supports=(('missing', 'ref'),))
        with self.assertRaises(ValueError):
            certify_report(system(diagonal(2)), family(2, [(0,)]), (1,), 0, 0)

    def test_dual_and_primal_prove_original_exact_binary_problem(self):
        s = system([[0.1, 1], [1, -1]], [F(1, 3), 2])
        exact = exact_attack(s.B, s.margins, [0, 1])
        bounds = propose_attack_bounds(s, [0, 1], max_iterations=30)
        self.assertLessEqual(bounds.lower, exact.energy)
        self.assertLessEqual(exact.energy, bounds.upper)
        self.assertEqual(bounds.lower, max(F(0), verified_dual(s, [0, 1], bounds.dual)))
        if bounds.witness is not None:
            self.assertEqual(bounds.upper, verified_primal(s, [0, 1], bounds.witness))

    def test_projected_or_infeasible_residual_never_becomes_finite_upper(self):
        s = system([[1], [-1]])
        self.assertEqual(verified_primal(s, [0, 1], [0]), math.inf)
        self.assertEqual(propose_attack_bounds(s, [0, 1], max_iterations=0).upper, math.inf)

    def test_nonfinite_input_rejected_and_nonfinite_radius_never_releases(self):
        for bad in (math.nan, math.inf, -math.inf, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                system([[bad]])
        for q in (math.nan, math.inf, -math.inf):
            result = certify_report(system([[1]]), family(1), (0,), 0, q)
            self.assertFalse(result.released)
            self.assertEqual(result.status, 'invalid_or_infinite_q')

    def test_margin_tie_negative_margin_and_radius_tie_are_not_released(self):
        for margin, q in ((0, 0), (-1, 0), (1, 1)):
            with self.subTest(margin=margin, q=q):
                self.assertFalse(certify_report(system([[1]], [margin]), family(1),
                                                (0,), 0, q).released)

    def test_empty_report_has_no_nonempty_publication_certificate(self):
        result = certify_report(system([[1]]), family(1, [()]), (), 0, math.inf)
        self.assertFalse(result.released)
        self.assertEqual(result.status, 'empty')

    def test_changed_geometry_or_radius_invalidates_conflict_bank(self):
        s = system([[1]])
        bank = conflict_bank(s, 0, max_order=1, max_iterations=0)
        with self.assertRaises(ValueError):
            certify_report(system([[2]]), family(1), (0,), 0, 0, bank=bank)
        with self.assertRaises(ValueError):
            certify_report(s, family(1), (0,), 0, F(1, 2), bank=bank)

    def test_tampered_dual_conflict_is_rejected(self):
        s = system([[1]])
        bank = conflict_bank(s, 0, max_order=1, max_iterations=0)
        cut = replace(bank.cuts[0], dual=(F(0),))
        with self.assertRaises(ValueError):
            certify_report(s, family(1), (0,), 0, 0, bank=replace(bank, cuts=(cut,)))

    def test_v1_pair_conflicts_fail_on_orthogonal_triple(self):
        s, f, q, eta = system(diagonal(3)), family(3), F(2), F(2, 3)
        bank = conflict_bank(s, q, max_order=2, max_iterations=0)
        result = certify_report(s, f, (0, 1, 2), eta, q, bank=bank, use_spectral=False)
        self.assertEqual(exact_report(s.B, s.margins, s.weights, eta, (0, 1, 2)).energy, 3)
        self.assertEqual(result.status, 'undecided')
        self.assertFalse(result.released)

    def test_v2_energy_capacity_certifies_identity_six(self):
        s, f, q, eta = system(diagonal(6)), family(6), F(2), F(1, 3)
        result = certify_report(s, f, tuple(range(6)), eta, q)
        self.assertTrue(result.released)
        self.assertEqual(result.error_weight_upper, 2)
        self.assertEqual(exact_report(s.B, s.margins, s.weights, eta, tuple(range(6))).energy, 3)

    def test_v2_heteroscedastic_six_remains_conservative_and_undecided(self):
        s, f, q, eta = system(diagonal(6, first=2)), family(6), F(2), F(1, 3)
        bank = conflict_bank(s, q, max_order=6, max_subsets=1000, max_iterations=30)
        result = certify_report(s, f, tuple(range(6)), eta, q, bank=bank)
        self.assertEqual(exact_report(s.B, s.margins, s.weights, eta, tuple(range(6))).energy,
                         F(9, 4))
        self.assertFalse(result.released)
        self.assertEqual(result.status, 'undecided')
        self.assertEqual(result.error_weight_upper, 4)

    def test_strict_rational_weight_threshold_is_not_shifted_by_epsilon(self):
        delta = F(1, 10**12)
        s = system(diagonal(2), [1, 2], [F(1, 2) + delta, F(1, 2) - delta])
        result = certify_report(s, family(2), (0, 1), F(1, 2), 1)
        self.assertFalse(result.released)
        self.assertEqual(exact_report(s.B, s.margins, s.weights, F(1, 2), (0, 1)).energy, 1)

    def test_calibration_union_bounds_cover_exact_family_score_under_node_budget(self):
        s = system([[1, 0], [0, 1], [1, 1]], [1, 2, 3])
        f = family(3, [(), (0,), (1,), (0, 1), (0, 1, 2)])
        for mask in ((True, False, True), (True, True, True), (False, False, False)):
            for budget in (1, 3, 9):
                with self.subTest(mask=mask, budget=budget):
                    bound = calibration_upper(s, f, mask, F(1, 2), max_nodes=budget,
                                              max_iterations=10)
                    exact = exact_family_score(s.B, s.margins, s.weights, F(1, 2), f.reports, mask)
                    self.assertGreaterEqual(bound.upper, exact)
                    self.assertLessEqual(bound.nodes_evaluated, budget)

    def test_finite_95_percent_quantile_requires_19_distinct_calibration_patients(self):
        s, f = system([[1]]), family(1)
        b = calibration_upper(s, f, [True], 0, max_iterations=0)
        for n, expected in ((18, math.inf), (19, F(1))):
            calibration = calibrate_patients([b] * n, [f'p{i}' for i in range(n)], ['fit'], F(1, 20))
            self.assertEqual(calibration.q, expected)
            self.assertFalse(deploy_calibrated(s, f, (0,), calibration, patient_id='eval').released)

    def test_duplicate_unknown_and_fit_overlap_patients_rejected(self):
        b = calibration_upper(system([[1]]), family(1), [False], 0, max_iterations=0)
        cases = [(['p', 'p'], []), (['unknown'], []), (['p'], ['p'])]
        for ids, fit in cases:
            with self.subTest(ids=ids, fit=fit), self.assertRaises(ValueError):
                calibrate_patients([b] * len(ids), ids, fit, F(1, 20))

    def test_calibration_cannot_mix_eta_or_design(self):
        s, f = system([[1]]), family(1)
        b = calibration_upper(s, f, [False], 0, max_iterations=0)
        for other in (replace(b, eta=F(1, 2)), replace(b, design_id='b' * 64)):
            with self.assertRaises(ValueError):
                calibrate_patients([b, other], ['p1', 'p2'], ['fit'], F(1, 20))

    def test_changed_query_semantics_or_order_cannot_reuse_calibration(self):
        s, f = system(diagonal(2)), family(2)
        b = calibration_upper(s, f, [False, False], 0, max_iterations=0)
        changed = replace(s, query_ids=tuple(reversed(s.query_ids)))
        other = calibration_upper(changed, f, [False, False], 0, max_iterations=0)
        with self.assertRaises(ValueError):
            calibrate_patients([b, other], ['p0', 'p1'], ['fit'], F(1, 20))
        calibration = calibrate_patients([b] * 19, [f'p{i}' for i in range(19)], ['fit'], F(1, 20))
        with self.assertRaises(ValueError):
            deploy_calibrated(changed, f, (0, 1), calibration, patient_id='eval')

    def test_calibration_mixed_explicit_families_with_same_design_rejected(self):
        s = system([[1]])
        b0 = calibration_upper(s, family(1, [()]), [True], 0, max_iterations=0)
        b1 = calibration_upper(s, family(1, [(0,)]), [True], 0, max_iterations=0)
        with self.assertRaises(ValueError):
            calibrate_patients([b0, b1], ['p0', 'p1'], ['fit'], F(1, 20))

    def test_calibration_from_empty_family_cannot_authorize_expanded_family(self):
        s = system([[1]])
        b = calibration_upper(s, family(1, [()]), [True], 0, max_iterations=0)
        calibration = calibrate_patients([b] * 19, [f'p{i}' for i in range(19)], ['fit'], F(1, 20))
        with self.assertRaises(ValueError):
            deploy_calibrated(s, family(1, [(0,)]), (0,), calibration, patient_id='eval')

    def test_duplicate_fit_ids_and_evaluation_role_overlap_rejected(self):
        s, f = system([[1]]), family(1)
        b = calibration_upper(s, f, [False], 0, max_iterations=0)
        with self.assertRaises(ValueError):
            calibrate_patients([b], ['p'], ['fit', 'fit'], F(1, 20))
        calibration = calibrate_patients([b] * 19, [f'p{i}' for i in range(19)], ['fit'], F(1, 20))
        for patient_id in ('fit', 'p0', 'unknown'):
            with self.subTest(patient_id=patient_id), self.assertRaises(ValueError):
                deploy_calibrated(s, f, (0,), calibration, patient_id=patient_id)


if __name__ == '__main__':
    unittest.main()
