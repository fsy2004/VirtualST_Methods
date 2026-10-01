"""D125 repair2/2: four mocked solve callbacks, zero numerical model fits.

Run this file once as the affected regression package; no real inputs or fixture.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch
import numpy as np
from src import m1_bounded_partition_learner as original
from src import m1_bounded_partition_learner_v2 as repaired


class RoundoffRepairTests(unittest.TestCase):
    registered_solve_callbacks = 0

    def invoke(self, module, coefficient, target=None):
        # Fully constructed augmented LS; the numerical solver is always mocked.
        design = np.vstack((np.eye(16), .2*np.eye(16)))
        target = design @ coefficient if target is None else target
        result = SimpleNamespace(x=coefficient.copy(), success=True, status=1, nit=1)
        counters = {}
        RoundoffRepairTests.registered_solve_callbacks += 1
        with patch.object(module, "lsq_linear", return_value=result) as solver:
            try:
                return module._box_solve(design, target, counters)
            finally:
                solver.assert_called_once()
                np.testing.assert_array_equal(solver.call_args.args[0], design)
                np.testing.assert_array_equal(solver.call_args.args[1], target)
                self.assertEqual(solver.call_args.kwargs,
                                 {"bounds": (0., 1.), "method": "bvls",
                                  "tol": 1e-12, "max_iter": 1000})
                self.assertEqual(counters, {"box_solver_calls": 1, "box_iterations": 1,
                                            "box_fresh_validations": 1})

    def test_v1_reproduces_conflicting_strict_rejection(self):
        coefficient = np.full(16, .25); coefficient[0] = -1e-20
        with self.assertRaises(original.NumericalFailure) as caught:
            self.invoke(original, coefficient)
        self.assertEqual(caught.exception.status, "BOX_FRESH_OPTIMALITY_FAILED")
        self.assertEqual(caught.exception.diagnostics["relative_feasibility"], 1e-20)
        self.assertEqual(caught.exception.diagnostics["relative_kkt"], 0.)

    def test_sub_roundoff_negative_is_accepted_unchanged(self):
        coefficient = np.full(16, .25); coefficient[0] = -1e-20
        returned, diagnostics = self.invoke(repaired, coefficient)
        self.assertEqual(returned.tobytes(), coefficient.tobytes())
        self.assertLess(returned[0], 0.)
        self.assertFalse(returned.flags.writeable)
        self.assertEqual(diagnostics["relative_feasibility"], 1e-20)
        self.assertEqual(diagnostics["relative_kkt"], 0.)
        self.assertEqual(diagnostics["objective"], 0.)
        self.assertEqual(diagnostics["solver_status"], 1)

    def test_material_infeasibility_is_rejected(self):
        coefficient = np.full(16, .25); coefficient[0] = -1e-4
        with self.assertRaises(repaired.NumericalFailure) as caught:
            self.invoke(repaired, coefficient)
        self.assertEqual(caught.exception.status, "BOX_FRESH_OPTIMALITY_FAILED")
        self.assertEqual(caught.exception.diagnostics["relative_feasibility"], 1e-4)
        self.assertEqual(caught.exception.diagnostics["relative_kkt"], 0.)

    def test_bad_fresh_kkt_is_rejected(self):
        coefficient = np.full(16, .25)
        with self.assertRaises(repaired.NumericalFailure) as caught:
            self.invoke(repaired, coefficient, np.zeros(32))
        self.assertEqual(caught.exception.status, "BOX_FRESH_OPTIMALITY_FAILED")
        self.assertEqual(caught.exception.diagnostics["relative_feasibility"], 0.)
        self.assertGreater(caught.exception.diagnostics["relative_kkt"], 1e-8)

    def test_v2_is_exact_original_except_two_predicates(self):
        before = Path(original.__file__).read_bytes()
        after = Path(repaired.__file__).read_bytes()
        removed = b" or np.any(coefficient < 0) or np.any(coefficient > 1)"
        self.assertEqual(before.count(removed), 1)
        self.assertEqual(after, before.replace(removed, b"", 1))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RoundoffRepairTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({"checks": result.testsRun,
                      "registered_solve_callbacks": RoundoffRepairTests.registered_solve_callbacks,
                      "mocked_solve_callbacks": RoundoffRepairTests.registered_solve_callbacks,
                      "fit_arm_invocations": 0, "numerical_solver_invocations": 0,
                      "real_input_reads": 0, "resource_fixture_replays": 0}))
    raise SystemExit(0 if result.wasSuccessful() and
                     RoundoffRepairTests.registered_solve_callbacks == 4 else 1)
