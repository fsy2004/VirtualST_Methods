import unittest
import numpy as np
from virtualst.he_st_measure_v001.profiles import solve_profiles


class ProfileChecks(unittest.TestCase):
    def test_masked_root_simplex_kkt_and_objective_vs_initial(self):
        c = np.array([[1., 3., .5], [.2, 2., 1.]])
        d = np.array([[2., .3, 4.], [.4, 3., 1.]])
        result = solve_profiles(c, d, beta=.01)
        self.assertEqual(result.status, "CONVERGED")
        self.assertLess(result.kkt_residual, 1e-9)
        np.testing.assert_allclose(result.B.sum(axis=1), 1., atol=1e-10)
        gradient = d - (c + .01) / result.B
        np.testing.assert_allclose(gradient, gradient[:, :1] * np.ones_like(gradient), atol=1e-10)
        naive = (c + .01) / (c + .01).sum(axis=1, keepdims=True)
        objective = lambda b: float(np.sum(d * b - (c + .01) * np.log(b)))
        self.assertLess(objective(result.B), objective(naive) - .01)
        self.assertEqual(result.cost["numerical_optimization_calls"], 1)
        self.assertEqual(result.cost["learning_updates"], 0)

    def test_complete_panel_exact_shortcut(self):
        c = np.array([[1., 0., 3.], [2., 1., .2]])
        d = np.array([[2., 2., 2.], [4., 4., 4.]])
        result = solve_profiles(c, d, beta=.02)
        np.testing.assert_allclose(result.B, (c + .02) / (c + .02).sum(axis=1, keepdims=True), atol=0., rtol=0.)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.cost["constant_exposure_rows"], 2)
        self.assertEqual(result.status, "CONVERGED")

    def test_zero_allocation_profiles_have_declared_prior_and_are_reported_inactive(self):
        result = solve_profiles(np.zeros((1, 3)), np.zeros((1, 3)), beta=.001)
        np.testing.assert_allclose(result.B, [[1 / 3, 1 / 3, 1 / 3]])
        self.assertEqual(result.inactive_profiles, (0,))
        with self.assertRaises(ValueError):
            result.B.flags.writeable = True
        with self.assertRaises(TypeError):
            result.cost["learning_updates"] = 1

    def test_unresolved_budget_is_explicit(self):
        result = solve_profiles(np.array([[1., 2., 3.]]), np.array([[.2, 5., 1.]]), max_iterations=0)
        self.assertEqual(result.status, "MAX_ITERATIONS")
        self.assertEqual(result.row_status, ("MAX_ITERATIONS",))
        self.assertEqual(result.iterations, 0)
        self.assertGreater(result.simplex_residual, 1e-5)

    def test_nonfinite_negative_and_no_positive_prior_rejected(self):
        c, d = np.ones((1, 3)), np.ones((1, 3))
        for kwargs in ({"C": np.array([[np.nan, 1., 1.]])}, {"D": -d}, {"beta": 0.}, {"tolerance": 0.}, {"max_iterations": -1}):
            args = dict(C=c, D=d)
            args.update(kwargs)
            with self.assertRaises(ValueError):
                solve_profiles(**args)


if __name__ == "__main__":
    unittest.main()
