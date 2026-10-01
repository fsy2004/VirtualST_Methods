"""One D133 registered author correctness package, not synthetic efficacy.

Run once as a script with python -B. Every fit/oracle attempt is journaled;
gradient-only checks are separate. The author budget is a maximum, not a quota.
"""
from dataclasses import replace
import json
import sys
import unittest
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from src.m1_soft_reference_learner import ImagePatient, FitTruth
from src.m1_relative_risk_learner import (
    FeatureMap, FittingPreparation, NumericalFailure, DIMENSION, ARMS,
    prepare_fitting, fit_correction, predict_correction, model_snapshot,
    _objective, _dual_eval,
)

FIT_JOURNAL = []
GRADIENT_ONLY = []
ACTIVE_ARMS = ARMS


def registered_fit(label, callback):
    if len(FIT_JOURNAL) >= 16:
        raise AssertionError("author fit callback ceiling")
    item = {"index": len(FIT_JOURNAL)+1, "label": label, "state": "STARTED"}
    FIT_JOURNAL.append(item)
    try:
        answer = callback()
        item["state"] = "RETURNED"
        if hasattr(answer, "diagnostics"):
            item["diagnostics"] = answer.diagnostics
        return answer
    except Exception as exc:
        item.update(state="RAISED", exception=type(exc).__name__, message=str(exc))
        if hasattr(exc, "diagnostics"):
            item["diagnostics"] = exc.diagnostics
        raise


def image(p, rows=3, offset=0.):
    depth = np.linspace(0., 1., rows)
    x = np.zeros((rows, 768))
    x[:, 0] = depth+offset
    x[:, 1] = np.arange(rows) % 2
    mask = np.ones(rows, dtype=bool)
    a = np.zeros(rows)
    a[0], a[-1] = -1., 1.
    return ImagePatient(p, x, depth, mask, mask, ~mask, mask, a)


def common_preparation():
    images = {p: image(p) for p in ("P1", "P2", "P3", "P4")}
    fractions = np.array([.45, .5, .55])
    truths = {p: FitTruth(p, fractions, np.ones(3, dtype=bool), z.operator, True)
              for p, z in images.items()}
    baseline = {p: np.full(3, .5) for p in images}
    return images, truths, baseline, prepare_fitting(images, truths, baseline)


def manual_stats(prep, h=(.02, .05), r=(1., -.3, .5), bad_null=False):
    # Explicit two-coordinate convex problem embedded without whitening in773.
    H = np.zeros((DIMENSION, DIMENSION))
    H[1, 1], H[2, 2] = 1., 2.
    native_h = np.zeros(DIMENSION)
    native_h[1:3] = h
    T = np.zeros((3, DIMENSION))
    T[:, 1:3] = [[1., 0.], [0., 1.], [1., 1.]]
    if bad_null:
        T[0, 3] = 1.
    return replace(prep, H=H, h=native_h, N0=.3, T=T,
                   r=np.array(r), report_patients=prep.patients[:3])


class LearnerCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.truths, cls.baseline, cls.prep = common_preparation()
        cls.small = manual_stats(cls.prep)

    def test_features_patient_equal_and_statistics_units(self):
        varied = {"A": image("A", 3, 0.), "B": image("B", 5, 2.)}
        fmap = FeatureMap.fit(varied)
        self.assertEqual(fmap.transform(varied["A"]).shape, (3, 773))
        self.assertEqual(fmap.mean[1], 1.5)
        self.assertEqual(fmap.mean[0], 0.)
        self.assertEqual(fmap.sd[0], 1.)
        self.assertTrue(np.all(fmap.sd[3:769] == 1.))
        with self.assertRaises(TypeError):
            fmap.transform(self.truths["P1"])
        w = np.zeros(DIMENSION)
        w[1], w[769], w[0] = .04, -.01, .02
        native_direct, report_direct = [], []
        for p in self.prep.patients:
            z = self.prep.feature_map.transform(self.images[p])
            truth = self.truths[p]
            raw = self.baseline[p]+self.prep.sigma*(z @ w)
            baseline_error = (truth.fraction-self.baseline[p])/self.prep.sigma
            native_direct.append(np.mean(((truth.fraction-raw)/self.prep.sigma)**2-baseline_error**2))
            a = truth.operator
            # Explicit5000 units cancel after dividing by5000² sigma² c_F.
            report_direct.append(((5000*a @ (raw-truth.fraction))**2
                                  -(5000*a @ (self.baseline[p]-truth.fraction))**2)
                                 /(5000**2*self.prep.sigma**2*self.prep.c_F))
        np.testing.assert_allclose(np.mean(native_direct), w @ self.prep.H @ w-2*self.prep.h @ w, atol=2e-14)
        np.testing.assert_allclose(report_direct, (self.prep.T @ w)**2-2*self.prep.r*(self.prep.T @ w), atol=2e-14)
        self.assertFalse(self.prep.H.flags.writeable)
        self.assertEqual(self.prep.native_counts, (3, 3, 3, 3))
        bad = dict(self.baseline)
        bad["P1"] = np.array([1.1, .5, .5])
        with self.assertRaises(ValueError):
            prepare_fitting(self.images, self.truths, bad)
        truths = dict(self.truths)
        truths["P1"] = FitTruth("P1", [.45, np.nan, .55], [True, False, True], self.images["P1"].operator, True)
        with self.assertRaises(ValueError):
            prepare_fitting(self.images, truths, self.baseline)

    def test_gradient_only_primal_and_dual(self):
        w = np.zeros(DIMENSION)
        w[1:3] = [.02, -.04]
        step = 1e-6
        for arm in ARMS:
            tau = None if arm == ARMS[1] else .1
            _, analytic, _, _, _ = _objective(self.small, w, arm, .01, tau)
            for j in (0, 1, 2, 3):
                d = np.zeros(DIMENSION)
                d[j] = step
                fd = (_objective(self.small, w+d, arm, .01, tau)[0]
                      -_objective(self.small, w-d, arm, .01, tau)[0])/(2*step)
                self.assertAlmostEqual(fd, analytic[j], delta=2e-8)
            GRADIENT_ONLY.append({"type": "primal_central_difference", "arm": arm, "coordinates": 4})
        pi = np.array([.2, .3, .5])
        mu = .7
        for arm in (ARMS[0], ARMS[2]):
            d, dpi, q, rotated_w = _dual_eval(self.small, pi, mu, arm, .01, .1)
            direction = np.array([1., -1., 0.])
            fd = (_dual_eval(self.small, pi+step*direction, mu, arm, .01, .1)[0]
                  -_dual_eval(self.small, pi-step*direction, mu, arm, .01, .1)[0])/(2*step)
            self.assertAlmostEqual(fd, dpi @ direction, delta=2e-8)
            fd_mu = (_dual_eval(self.small, pi, mu+step, arm, .01, .1)[0]
                     -_dual_eval(self.small, pi, mu-step, arm, .01, .1)[0])/(2*step)
            self.assertAlmostEqual(fd_mu, q, delta=2e-8)
            K = .01*np.eye(DIMENSION)+(self.small.T.T*pi) @ self.small.T+mu*self.small.H
            b = self.small.T.T @ (pi*self.small.r)+mu*self.small.h
            original_w = self.small.eigenvectors @ rotated_w
            np.testing.assert_allclose(K @ original_w, b, atol=2e-14)
            GRADIENT_ONLY.append({"type": "dual_simplex_and_multiplier_difference", "arm": arm})

    def test_three_arms_identical_losses_and_closed_form(self):
        fitted = []
        for arm in ARMS:
            tau = None if arm == ARMS[1] else .1
            model = registered_fit("identical_reports_"+arm, lambda: fit_correction(self.prep, arm, .01, tau))
            self.assertEqual(model.status, "CONVERGED")
            self.assertTrue(model.diagnostics["certificate"]["accepted"])
            fitted.append(model)
        K = .01*np.eye(DIMENSION)+self.prep.T.T @ self.prep.T/len(self.prep.r)
        expected = np.linalg.solve(K, self.prep.T.T @ self.prep.r/len(self.prep.r))
        self.assertLess(float(expected @ self.prep.H @ expected-2*self.prep.h @ expected), 0.)
        for model in fitted:
            np.testing.assert_allclose(model.coef, expected, atol=2e-9, rtol=2e-9)
            np.testing.assert_allclose(model.diagnostics["certificate"]["patient_weights"], [.25]*4, atol=1e-12)
        outside = image("QUERY")
        packet = {"field": np.array([.99, .02, .5]), "raw_field": np.full(3, -.7)}
        prediction = predict_correction(fitted[0], outside, packet, alpha=.5)
        np.testing.assert_array_equal(prediction["baseline"], packet["field"])
        np.testing.assert_allclose(prediction["raw"], packet["field"]+.5*prediction["correction"])
        np.testing.assert_array_equal(prediction["field"], np.clip(prediction["raw"], 0, 1))
        np.testing.assert_array_equal(predict_correction(fitted[0], outside, packet, alpha=0)["field"], packet["field"])
        # No target truth exists in the prediction signature or deployment state.
        altered_query_truth = FitTruth("QUERY", [.1, .2, .3], [True]*3, outside.operator, True)
        self.assertEqual(altered_query_truth.patient, outside.patient)
        np.testing.assert_array_equal(prediction["field"], predict_correction(fitted[0], outside, packet, alpha=.5)["field"])
        snapshot = model_snapshot(fitted[0])
        self.assertFalse(set(snapshot) & {"H", "h", "T", "r", "truths", "baseline_fields", "valid_native"})
        json.dumps(snapshot, allow_nan=False)
        with self.assertRaises(ValueError):
            predict_correction(fitted[0], self.images["P1"], packet)
        with self.assertRaises(TypeError):
            predict_correction(fitted[0], altered_query_truth, packet)
        with self.assertRaises(ValueError):
            predict_correction(fitted[0], outside, {"field": [.1, .2]})

    def test_active_manual_convex_primal_dual_oracles(self):
        # Independent small primal implementation, not learner objective calls.
        A = np.array([[1., 0.], [0., 1.], [1., 1.]])
        r = np.array([1., -.3, .5])
        H, h = np.diag([1., 2.]), np.array([.02, .05])
        for arm in ACTIVE_ARMS:
            tau = None if arm == ARMS[1] else .1
            model = registered_fit("active_manual_"+arm, lambda: fit_correction(self.small, arm, .01, tau))
            def primal(v):
                z = A @ v
                loss = (z-r)**2 if arm == ARMS[2] else z*z-2*r*z
                if arm == ARMS[1]:
                    weights, value = np.ones(3)/3, np.mean(loss)
                else:
                    weights = softmax(loss/.1)
                    value = .1*(logsumexp(loss/.1)-np.log(3))
                return value+.01*(v @ v), 2*A.T @ (weights*(z-r))+.02*v
            oracle = registered_fit("independent_2D_primal_oracle_"+arm,
                lambda: minimize(primal, np.zeros(2), jac=True, method="SLSQP",
                    constraints={"type": "ineq", "fun": lambda v: 2*h @ v-v @ H @ v,
                                 "jac": lambda v: 2*h-2*H @ v},
                    options={"maxiter": 100, "ftol": 1e-13}))
            self.assertTrue(oracle.success)
            self.assertLess(abs(model.diagnostics["certificate"]["native_q"]), 1e-8)
            self.assertGreater(model.diagnostics["certificate"]["native_multiplier"], 0.)
            self.assertAlmostEqual(model.diagnostics["certificate"]["primal"], primal(oracle.x)[0], delta=2e-8)
            np.testing.assert_allclose(model.coef[1:3], oracle.x, atol=2e-6, rtol=2e-6)
            # Fresh expected softmax, not optimizer simplex values.
            z = A @ model.coef[1:3]
            loss = (z-r)**2 if arm == ARMS[2] else z*z-2*r*z
            weights = np.ones(3)/3 if arm == ARMS[1] else softmax(loss/.1)
            np.testing.assert_allclose(model.diagnostics["certificate"]["patient_weights"], weights, atol=2e-14)
            cert = model.diagnostics["certificate"]
            self.assertLessEqual(cert["gap"], cert["gap_tolerance"])
            self.assertGreaterEqual(cert["roundoff_allowance"], 0.)

    def test_zero_near_zero_and_invalid_calls(self):
        zero = manual_stats(self.prep, h=(0., 0.))
        model = registered_fit("exact_zero_h_non_Slater", lambda: fit_correction(zero, ARMS[0], .01, .1))
        self.assertEqual(model.status, "ZERO_CORRECTION")
        self.assertEqual(model.diagnostics["certificate"]["certificate_type"], "EXACT_ZERO_H_NULLSPACE")
        self.assertIsNone(model.diagnostics["certificate"]["native_multiplier"])
        np.testing.assert_array_equal(model.coef, np.zeros(DIMENSION))
        near = manual_stats(self.prep, h=(1e-18, -1e-18), r=(0., 0., 0.))
        model = registered_fit("near_zero_h_ordinary_path", lambda: fit_correction(near, ARMS[0], .01, .1))
        self.assertEqual(model.status, "CONVERGED")
        self.assertEqual(model.diagnostics["certificate"]["certificate_type"], "FRESH_FULL_CHOLESKY_PRIMAL_DUAL")
        with self.assertRaises(NumericalFailure) as caught:
            registered_fit("deliberate_invalid_arm", lambda: fit_correction(self.prep, "WRONG", .01, .1))
        self.assertEqual(caught.exception.diagnostics["counters"]["fit_calls"], 1)
        with self.assertRaises(NumericalFailure):
            registered_fit("deliberate_invalid_lambda", lambda: fit_correction(self.prep, ARMS[0], .02, .1))
        bad = manual_stats(self.prep, h=(0., 0.), bad_null=True)
        with self.assertRaises(NumericalFailure) as caught:
            registered_fit("deliberate_non_Slater_nullspace_violation", lambda: fit_correction(bad, ARMS[0], .01, .1))
        self.assertEqual(caught.exception.code, "NON_SLATER_NULLSPACE_CERTIFICATE_REJECTED")


if __name__ == "__main__":
    if "--repair-targeted" in sys.argv:
        ACTIVE_ARMS = (ARMS[1], ARMS[2])
        suite = unittest.TestSuite([LearnerCorrectness("test_active_manual_convex_primal_dual_oracles")])
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(LearnerCorrectness)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    print("REGISTERED_AUTHOR_PACKAGE="+json.dumps({"fit_callback_count": len(FIT_JOURNAL),
          "fit_journal": FIT_JOURNAL, "gradient_only": GRADIENT_ONLY,
          "tests_run": outcome.testsRun, "passed": outcome.wasSuccessful()}, allow_nan=False))
    sys.exit(0 if outcome.wasSuccessful() else 1)
