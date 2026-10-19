"""Specific unresolved native-envelope math contracts; ROOT executes after ALLSTOP.

These small invented laws test the new operator/search/exact-rescore boundary.
They are not scientific efficacy experiments or a hyperparameter/seed search.
"""
from fractions import Fraction
import math
import time
import unittest

import numpy as np

from virtualst.native_envelope_v001.contracts import CalibrationCase, SolverConfig, mix_native
from virtualst.native_envelope_v001.risk import (
    build_gene_operators, fit_coefficients, project_capped_simplex,
    weak_affine_lower_bound,
)
from virtualst.native_envelope_v001.certificate import certify_coefficients, repair_and_certify


def scalar_case(case_id="c", patient_id="q", *, target=3., increments=(1.,), empty_scenario=False):
    direct = np.array([[2.]], dtype=np.float64)
    canonical = np.array(increments, dtype=np.float64).reshape(-1, 1, 1)+direct
    banks = [canonical]
    scenarios = ["canonical"]
    if empty_scenario:
        banks.append(np.broadcast_to(direct, canonical.shape).copy())
        scenarios.append("delete-all")
    return CalibrationCase(case_id, patient_id, direct, np.stack(banks),
        np.ones((1, 1)), np.array([[target]]), np.ones((1, 1), dtype=np.bool_),
        tuple(scenarios), ("g",), tuple("r"+str(i) for i in range(len(increments))))


def rational(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


class RiskCertificateContracts(unittest.TestCase):
    def test_empty_deletion_preserves_canonical_closed_form(self):
        case = scalar_case(empty_scenario=True)
        config = SolverConfig(ridge=1., outer_steps=2, inner_steps=2)
        fit = fit_coefficients((case,), scale_squared=1., config=config)
        self.assertEqual(fit.coefficients.shape, (1, 1, 1))
        self.assertEqual(float(fit.coefficients[0, 0, 0]), .5)  # 1/(1+lambda)
        self.assertFalse(fit.report["strict"])
        result = repair_and_certify((case,), fit.coefficients, scale_squared=1., ridge=1., max_shrinks=0)
        self.assertTrue(result.report["strict"])
        self.assertEqual(rational(result.report["per_gene"][0]["canonical_penalized_objective"]), Fraction(-1, 2))
        self.assertEqual(rational(result.report["per_gene"][0]["maximum_excess"]), 0)

    def test_conflicting_patient_constraints_force_zero(self):
        cases = (scalar_case("a", "positive", target=3.), scalar_case("b", "negative", target=1.))
        fit = fit_coefficients(cases, scale_squared=1., config=SolverConfig(ridge=1.))
        np.testing.assert_array_equal(fit.coefficients, np.zeros((1, 1, 1)))
        report = certify_coefficients(cases, fit.coefficients, scale_squared=1., ridge=1.)
        self.assertTrue(report["strict"])
        self.assertEqual(report["status"], "STRICT_STRUCTURAL_ZERO")
        unsafe = certify_coefficients(cases, np.array([[[.25]]]), scale_squared=1., ridge=1.)
        self.assertFalse(unsafe["strict"])
        self.assertEqual(unsafe["per_gene"][0]["worst_patient_id"], "negative")

    def test_full_cross_terms_and_same_patient_all_gene_denominator(self):
        direct = np.array([[2., 3.]])
        bank = np.array([[[[3., 3.]], [[4., 3.]]]])
        a = CalibrationCase("a", "patient", direct, bank, np.array([[.25, .75]]),
            np.array([[3., math.nan]]), np.array([[True, False]]),
            ("canonical",), ("g0", "g1"), ("r0", "r1"))
        b = CalibrationCase("b", "patient", direct, bank, np.array([[.25, .75]]),
            np.array([[math.nan, 4.]]), np.array([[False, True]]),
            ("canonical",), ("g0", "g1"), ("r0", "r1"))
        c = CalibrationCase("c", "other", direct, bank, np.array([[.25, .75]]),
            np.array([[math.nan, 4.]]), np.array([[False, True]]),
            ("canonical",), ("g0", "g1"), ("r0", "r1"))
        operator = build_gene_operators((a, b, c), 0, scale_squared=1.)
        q = operator.patient_ids.index("patient")
        z = np.array([.25, .5, .75, 1.5])
        np.testing.assert_array_equal(operator.G[q, 0], np.outer(z, z)/2)
        np.testing.assert_array_equal(operator.b[q, 0], z/2)
        np.testing.assert_array_equal(operator.canonical_G, np.outer(z, z)/4)
        self.assertNotEqual(float(operator.G[q, 0, 0, 3]), 0.)
        self.assertEqual(operator.patient_n_obs[q], 2)
        self.assertEqual(int(operator.nonempty.sum()), 1)

    def test_weak_bound_and_finite_search_uncertainty(self):
        # A convex quadratic over [0,1]^2 with a per-row cap; its exact minimum
        # is -1/2.  The affine tangent at x=0 supplies the weaker bound -2.
        Q, c, x = np.eye(2), np.array([.5, .5]), np.zeros(2)
        bound = weak_affine_lower_bound(Q, c, x, K=2, P=1)
        self.assertEqual(bound, -2.)
        self.assertLessEqual(bound, -.5)
        case = scalar_case(increments=(1., 2.))
        fit = fit_coefficients((case,), scale_squared=1.,
            config=SolverConfig(ridge=1., outer_steps=1, inner_steps=1, gap_tolerance=0.))
        self.assertEqual(fit.report["status"], "MAX_STEPS")
        self.assertGreater(fit.report["per_gene"][0]["numerical_gap"], 0.)
        self.assertFalse(fit.report["optimization_certified"])
        self.assertEqual(fit.report["per_gene"][0]["gap_classification"], "NUMERICAL_DIAGNOSTIC")
        with self.assertRaises(TimeoutError):
            fit_coefficients((case,), scale_squared=1., config=SolverConfig(), deadline=time.monotonic()-1.)

    def test_exact_simplex_and_positive_unsafe_excess_have_no_tolerance(self):
        case = scalar_case(increments=(0., 0.))
        overshoot = np.array([[[.5], [np.nextafter(.5, 1.)]]])
        report = certify_coefficients((case,), overshoot, scale_squared=1., ridge=1.)
        self.assertFalse(report["strict"])
        self.assertEqual(report["status"], "EXACT_SIMPLEX_VIOLATION")
        harmful = scalar_case(target=1.)
        coefficient = np.array([[[2.**-40]]])
        report = certify_coefficients((harmful,), coefficient, scale_squared=1., ridge=.1)
        self.assertFalse(report["strict"])
        self.assertGreater(rational(report["per_gene"][0]["maximum_excess"]), 0)
        repaired = repair_and_certify((harmful,), coefficient, scale_squared=1., ridge=.1, max_shrinks=0)
        self.assertTrue(repaired.report["strict"])
        self.assertTrue(repaired.report["repair"]["structural_zero_fallback"])
        np.testing.assert_array_equal(repaired.coefficients, np.zeros((1, 1, 1)))
        with self.assertRaises(ValueError):
            certify_coefficients((harmful,), -coefficient, scale_squared=1., ridge=.1)
        with self.assertRaises(TimeoutError):
            repair_and_certify((harmful,), coefficient, scale_squared=1., ridge=.1,
                               deadline=time.monotonic()-1.)

    def test_actual_forward_cancellation_and_missing_targets_are_authoritative(self):
        direct = np.array([[2.**53], [2.], [2.]])
        branches = np.array([[[[2.**53+2.], [3.], [1.e100]]]])
        counts = np.array([[2.**53], [3.], [math.nan]])
        case = CalibrationCase("cancel", "q", direct, branches, np.ones((3, 1)),
            counts, np.array([[True], [True], [False]]), ("canonical",), ("g",), ("r",))
        coefficient = np.array([[[.25]]])
        output = mix_native(case.direct, case.branches[0], case.basis, coefficient)
        # Convex-mean CPU64 rounding loses the half-unit correction at 2**53.
        self.assertEqual(output[0, 0], direct[0, 0])
        expected = sum(((Fraction.from_float(float(output[i, 0]))-Fraction.from_float(float(counts[i, 0])))**2
            -(Fraction.from_float(float(direct[i, 0]))-Fraction.from_float(float(counts[i, 0])))**2
            for i in (0, 1)), Fraction(0))/2
        report = certify_coefficients((case,), coefficient, scale_squared=1., ridge=.1)
        self.assertTrue(report["strict"])
        self.assertEqual(rational(report["per_gene"][0]["maximum_excess"]), expected)
        operator = build_gene_operators((case,), 0, scale_squared=1.)
        w = coefficient[:, :, 0].reshape(-1)
        gram_excess = float(w @ operator.G[0, 0] @ w-2*operator.b[0, 0] @ w)
        self.assertNotEqual(gram_excess, float(expected))
        self.assertEqual(report["patient_n_obs"], [dict(patient_id="q", n_obs=2)])
        self.assertTrue(np.isnan(case.counts[2, 0]))

    def test_projection_and_result_accessors_own_their_values(self):
        projected = project_capped_simplex(np.array([[2., 1.], [-2., .25]]))
        np.testing.assert_array_equal(projected, np.array([[1., 0.], [0., .25]]))
        for row in projected:
            self.assertLessEqual(sum((Fraction.from_float(float(x)) for x in row), Fraction(0)), 1)
        case = scalar_case()
        fit = fit_coefficients((case,), scale_squared=1., config=SolverConfig(ridge=1.))
        changed = fit.coefficients
        changed[:] = 0.
        self.assertEqual(float(fit.coefficients[0, 0, 0]), .5)
        report = fit.report
        report["strict"] = True
        self.assertFalse(fit.report["strict"])


if __name__ == "__main__":
    unittest.main()
