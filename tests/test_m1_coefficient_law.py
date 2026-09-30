import unittest
import numpy as np
from src.m1_coefficient_law import fit_coefficient_bank, predict_law, expected_quadratic, empirical_report


class CoefficientLawBehavior(unittest.TestCase):
    def test_new_support_and_linear_mean_null(self):
        bases = [np.array([[1., -1.], [1., 1.]]),
                 np.array([[1., -2.], [1., 0.], [1., 2.]])]
        targets = [bases[0] @ [0., 1.], bases[1] @ [1., -1.]]
        bank = fit_coefficient_bank([[0.], [1.]], bases, targets)
        b_new = np.array([[1., -.7], [1., .2], [1., .3], [1., 1.]])
        law = predict_law(bank, [.5], b_new)
        self.assertEqual(law["native_fields"].shape, (2, 4))
        a = np.array([.5, -.5, .5, -.5])
        self.assertAlmostEqual(empirical_report(law, lambda f: a @ f), a @ law["mean"])
        order = [2, 0, 3, 1]
        np.testing.assert_allclose(predict_law(bank, [.5], b_new[order])["mean"], law["mean"][order])

    def test_quadratic_gaussian_moments_absorb_law(self):
        law = {"weights": np.array([.2, .3, .5]),
               "native_fields": np.array([[1., 0.], [-1., 2.], [2., 3.]])}
        law["mean"] = law["weights"] @ law["native_fields"]
        residual = law["native_fields"] - law["mean"]
        law["covariance"] = (residual.T * law["weights"]) @ residual
        m = np.array([[1., -.3], [-.3, .5]])
        self.assertAlmostEqual(empirical_report(law, lambda f: f @ m @ f), expected_quadratic(law, m))

    def test_same_moments_do_not_determine_nonlinear_tail(self):
        # Two exact discrete laws, same mean/variance, different exceedance.
        first = {"weights": np.array([.5, .5]), "native_fields": np.array([[-1.], [1.]])}
        second = {"weights": np.array([.125, .75, .125]), "native_fields": np.array([[-2.], [0.], [2.]])}
        for law in (first, second):
            self.assertAlmostEqual(empirical_report(law, lambda f: f[0]), 0.)
            self.assertAlmostEqual(empirical_report(law, lambda f: f[0] ** 2), 1.)
        self.assertEqual(empirical_report(first, lambda f: abs(f[0]) > 1.5), 0.)
        self.assertEqual(empirical_report(second, lambda f: abs(f[0]) > 1.5), .25)


if __name__ == "__main__":
    unittest.main()
