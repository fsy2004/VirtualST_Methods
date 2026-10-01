"""D135 one registered directed callback; direct arithmetic is separate.

No saved/real input, synthetic teacher, fitting menu, fixture or suite replay.
The sole learner call uses a deterministic manual optimizer proposal and does
not execute SLSQP. Its purpose is the before-certificate restoration contract.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np

import src.m1_relative_risk_learner_v2 as learner

FIT_JOURNAL = []
ARITHMETIC_JOURNAL = []


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return repr(float(value))
    return value


def counters():
    return {"native_restoration_checks": 0, "native_restoration_applications": 0,
            "native_restoration_matvecs": 0}


def arithmetic(label, operation):
    item = {"label": label, "state": "STARTED"}
    ARITHMETIC_JOURNAL.append(item)
    try:
        result = operation()
        item.update(state="RETURNED", result=clean(result))
        return result
    except Exception as exc:
        item.update(state="RAISED", code=getattr(exc, "code", type(exc).__name__), message=str(exc))
        raise


def manual_preparation():
    d = learner.DIMENSION
    keys = ("M1", "M2", "M3", "M4")
    fmap = learner.FeatureMap(keys, np.zeros(d), np.ones(d))
    H = np.zeros((d, d))
    H[0, 0] = H[1, 1] = 1.
    h = np.zeros(d)
    h[1] = 1.
    T = np.zeros((3, d))
    T[:, 1] = 1.
    # Explicit convex sufficient-statistic oracle; no claim of real data.
    return learner.FittingPreparation(fmap, 1., 1., H, h, 2., T,
                                     np.full(3, 6.), keys, keys[:3], (3,)*4)


class Repair2Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = manual_preparation()

    def vector(self, value):
        w = np.zeros(learner.DIMENSION)
        w[1] = value
        return w

    def helper(self, label, prep, w, expected_code=None):
        count, info = counters(), {}
        def call():
            try:
                restored, result = learner._restore_native_feasibility(prep, w, count, info)
                post_q = float(restored @ prep.H @ restored-2*prep.h @ restored)
                result["post_q"] = post_q
                return {"diagnostics": result, "counters": count}
            finally:
                # Preserve failed arithmetic diagnostics without a second call.
                ARITHMETIC_JOURNAL[-1]["diagnostics"] = clean(info)
                ARITHMETIC_JOURNAL[-1]["counters"] = count.copy()
        if expected_code:
            with self.assertRaises(learner.NumericalFailure) as caught:
                arithmetic(label, call)
            self.assertEqual(caught.exception.code, expected_code)
        else:
            return arithmetic(label, call)

    def test_one_registered_overshoot_restores_then_certifies(self):
        mu = 2.-1e-7
        proposed = self.vector((6.+mu)/(2.+mu))
        before = arithmetic("unchanged_certificate_before_restoration",
            lambda: learner._fresh_certificate(self.prep, proposed, mu, "RELATIVE_REPORT_DRO", 1., .1))
        self.assertFalse(before["accepted"])
        self.assertGreater(before["native_q"], before["native_feasibility_tolerance"])
        self.assertLessEqual(abs(before["gap"]), before["gap_tolerance"])
        self.assertLessEqual(before["linear_residual"], before["linear_residual_tolerance"])
        self.assertEqual(len(FIT_JOURNAL), 0)
        entry = {"index": 16, "label": "D135_registered_manual_proposal_overshoot_regression",
                 "state": "STARTED", "kind": "one learner invocation; internal optimizer mocked"}
        FIT_JOURNAL.append(entry)
        answer = SimpleNamespace(x=np.r_[np.full(3, 1/3), mu], success=True, status=0,
                                 message="manual proposal; SLSQP not executed")
        try:
            with patch.object(learner, "minimize", return_value=answer) as mocked:
                model = learner.fit_correction(self.prep, "RELATIVE_REPORT_DRO", 1., .1)
            entry.update(state="RETURNED", optimizer_mock_calls=mocked.call_count,
                         diagnostics=clean(model.diagnostics))
        except Exception as exc:
            entry.update(state="RAISED", code=getattr(exc, "code", type(exc).__name__),
                         diagnostics=clean(getattr(exc, "diagnostics", {})))
            raise
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(model.status, "CONVERGED")
        count = model.diagnostics["counters"]
        self.assertEqual(count["fit_calls"], 1)
        self.assertEqual(count["optimizer_iterations"], 0)
        self.assertEqual(count["joint_evaluations"], 1)
        self.assertEqual(count["fresh_certificates"], 1)
        self.assertEqual(count["native_restoration_checks"], 1)
        self.assertEqual(count["native_restoration_applications"], 1)
        self.assertEqual(count["native_restoration_matvecs"], 1)
        info, cert = model.diagnostics["native_restoration"], model.diagnostics["certificate"]
        self.assertGreater(info["pre_q"], cert["native_feasibility_tolerance"])
        self.assertTrue(0 < info["theta"] < 1)
        self.assertGreater(info["coefficient_norm_motion"], 0.)
        self.assertEqual(info["post_q"], cert["native_q"])
        self.assertTrue(cert["accepted"])
        self.assertAlmostEqual(model.coef[1], 2., delta=1e-14)
        self.assertEqual(len(FIT_JOURNAL), 1)

    def test_direct_identity_small_positive_and_large_gap(self):
        identity = self.helper("identity_q_negative", self.prep, self.vector(1.))
        self.assertEqual(identity["diagnostics"]["theta"], 1.)
        self.assertEqual(identity["counters"]["native_restoration_applications"], 0)
        small = self.helper("positive_q_inside_old_tolerance_still_restores",
                            self.prep, self.vector(2.+2e-10))
        self.assertTrue(0 < small["diagnostics"]["pre_q"] < 3e-9)
        self.assertTrue(small["diagnostics"]["theta"] < 1)
        large_w = self.vector(3.)
        count, info = counters(), {}
        restored, _ = learner._restore_native_feasibility(self.prep, large_w, count, info)
        ARITHMETIC_JOURNAL.append({"label": "large_restoration_helper", "state": "RETURNED",
                                   "diagnostics": clean(info), "counters": count})
        rejected = arithmetic("large_restoration_unchanged_certificate_rejects",
            lambda: learner._fresh_certificate(self.prep, restored, 0., "RELATIVE_REPORT_DRO", 1., .1))
        self.assertFalse(rejected["accepted"])
        self.assertLessEqual(rejected["native_q"], rejected["native_feasibility_tolerance"])
        self.assertGreater(rejected["gap"], rejected["gap_tolerance"])
        self.assertGreater(rejected["gap"], 1.)

    def test_direct_invalid_and_underflow_branches(self):
        self.helper("reject_nonpositive_a", self.prep, self.vector(-1.), "INVALID_NATIVE_RESTORATION_RAY")
        badH = np.zeros_like(self.prep.H)
        badH[1, 1] = -1.
        badh = np.zeros_like(self.prep.h)
        badh[1] = -2.
        bad = SimpleNamespace(H=badH, h=badh)
        self.helper("reject_nonpositive_s_on_invalid_direct_geometry", bad, self.vector(1.), "INVALID_NATIVE_RESTORATION_RAY")
        hugeH = np.zeros_like(self.prep.H)
        hugeH[1, 1] = 1e308
        tinyh = np.zeros_like(self.prep.h)
        tinyh[1] = 1e-308
        self.helper("reject_ratio_underflow", SimpleNamespace(H=hugeH, h=tinyh), self.vector(1.),
                    "INVALID_OR_UNDERFLOW_NATIVE_RESTORATION_RATIO")
        nonfinite = self.vector(np.nan)
        self.helper("reject_nonfinite_input", self.prep, nonfinite, "NONFINITE_NATIVE_RESTORATION_INPUT")
        tinyH = np.zeros_like(self.prep.H)
        tinyH[1, 1] = 1e-300
        motionh = np.zeros_like(self.prep.h)
        motionh[1] = 1e-150
        self.helper("reject_nonfinite_computed_motion", SimpleNamespace(H=tinyH, h=motionh), self.vector(1e200),
                    "NONFINITE_NATIVE_RESTORATION_MOTION")
        underh = np.zeros_like(self.prep.h)
        underh[1] = 1e-320
        underw = self.vector(1.)
        underw[2] = np.nextafter(0., 1.)
        self.helper("reject_coefficient_underflow", SimpleNamespace(H=self.prep.H, h=underh), underw,
                    "NATIVE_RESTORATION_COEFFICIENT_UNDERFLOW")

    def test_original_bytes_and_unchanged_functions(self):
        base = Path(__file__).resolve().parents[1]
        old_path = base/"src/m1_relative_risk_learner.py"
        old_bytes = old_path.read_bytes()
        self.assertEqual(hashlib.sha256(old_bytes).hexdigest(),
                         "aaf68ef71bc9ac5d3087366139cdb1140b8b6d4b85ce9fe8237525df58148494")
        old = ast.parse(old_bytes.decode())
        new = ast.parse((base/"src/m1_relative_risk_learner_v2.py").read_text(encoding="utf-8"))
        old_nodes = {node.name: node for node in old.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        new_nodes = {node.name: node for node in new.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for name, node in old_nodes.items():
            if name != "fit_correction":
                self.assertEqual(ast.dump(node), ast.dump(new_nodes[name]), name)
        old_fit, new_fit = old_nodes["fit_correction"], new_nodes["fit_correction"]
        def zero_branch(node):
            return next(part for part in ast.walk(node) if isinstance(part, ast.If)
                        and ast.unparse(part.test) == "np.all(prep.h == 0)").body
        self.assertEqual([ast.dump(x) for x in zero_branch(old_fit)],
                         [ast.dump(x) for x in zero_branch(new_fit)])
        ARITHMETIC_JOURNAL.append({"label": "source_AST_and_frozen_V1_bytes", "state": "RETURNED",
                                   "unchanged_original_named_nodes": len(old_nodes)-1,
                                   "exact_zero_h_branch_unchanged": True})


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Repair2Regression))
    print("REGISTERED_REPAIR2_AUTHOR="+json.dumps(clean({"fit_callbacks": len(FIT_JOURNAL),
        "prior_author_callbacks": 15, "cumulative_author_callbacks": 15+len(FIT_JOURNAL),
        "fit_journal": FIT_JOURNAL, "direct_arithmetic": ARITHMETIC_JOURNAL,
        "tests_run": result.testsRun, "passed": result.wasSuccessful()}), allow_nan=False))
    raise SystemExit(0 if result.wasSuccessful() else 1)
