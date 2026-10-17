import unittest
import numpy as np
import torch
from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.score import masked_score, masked_score_gradient


def record(y, weights=None, kind="constructed_expected"):
    y = np.asarray(y, dtype=np.float64)
    image = ImageInputs(np.full((len(y), 3, 1, 2), .5), SupportOperator.from_dense(np.eye(len(y))),
                        tuple(f"g{i}" for i in range(y.shape[1])), "synthetic", "s", "H")
    return TrainingRecord(image, y, np.isfinite(y), np.ones(len(y)) if weights is None else weights, kind, "separate_truth")


class ScoreChecks(unittest.TestCase):
    def test_dense_formula_preserves_zero_exposure_and_allmissing_zero(self):
        r = record([[0., 0., np.nan], [2., np.nan, 1.], [np.nan, np.nan, np.nan]], np.array([.2, .3, .5]))
        mu = np.array([[1., 2., 7.], [3., 8., 4.], [8., 9., 10.]])
        expected = .2 * 2. * np.log(5.) + .3 * (5. * np.log(9.) - 2. * np.log(3.) - np.log(4.))
        self.assertAlmostEqual(masked_score(mu, r), expected, places=13)
        altered = mu.copy()
        altered[~r.observed] = 1e5
        self.assertEqual(masked_score(altered, r), masked_score(mu, r))
        self.assertGreater(masked_score(mu, record([[0., 0., 0.]] * 3)), 0.)

    def test_analytic_autograd_and_finite_difference_complete_gradient(self):
        r = record([[0., 2., np.nan], [1., .5, 3.]], np.array([.4, .6]))
        mu = np.array([[1., 1.5, 2.], [2.5, .7, 2.2]])
        tensor = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
        masked_score(tensor, r).backward()
        analytic = masked_score_gradient(mu, r)
        np.testing.assert_allclose(tensor.grad.numpy(), analytic, atol=1e-13, rtol=1e-13)
        finite = np.zeros_like(mu)
        h = 1e-5
        for index in np.ndindex(mu.shape):
            plus, minus = mu.copy(), mu.copy()
            plus[index] += h
            minus[index] -= h
            finite[index] = (masked_score(plus, r) - masked_score(minus, r)) / (2 * h)
        np.testing.assert_allclose(finite, analytic, atol=2e-10, rtol=1e-8)

    def test_expected_risk_is_stationary_at_true_masked_mean(self):
        y = np.array([[1.3, 2.1, 4.2], [2., np.nan, .4]])
        r = record(y)
        mu = np.where(r.observed, y, 9.)
        np.testing.assert_allclose(masked_score_gradient(mu, r), 0., atol=1e-15)
        for scale in (.5, 1.6):
            self.assertGreater(masked_score(mu * scale, r), masked_score(mu, r))

    def test_total_derivative_matches_proper_mean_identity(self):
        truth = np.array([[1., 2., 3.]])
        r = record(truth)
        total, M0 = 9., float(truth.sum())
        q = truth / M0
        actual = float(np.sum(masked_score_gradient(total * q, r) * q))
        self.assertAlmostEqual(actual, 2. * (total - M0) / (total * (2. + total)), places=14)

    def test_allmissing_torch_is_differentiable_zero(self):
        r = record([[np.nan, np.nan]])
        mu = torch.tensor([[2., 3.]], dtype=torch.float64, requires_grad=True)
        value = masked_score(mu, r)
        self.assertEqual(value.item(), 0.)
        value.backward()
        np.testing.assert_array_equal(mu.grad.numpy(), [[0., 0.]])

    def test_profile_prior_and_neural_penalty_gradients(self):
        r = record([[2., 1.]])
        mu = torch.tensor([[2.5, 1.5]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[.3, .7]], dtype=torch.float64, requires_grad=True)
        theta = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
        value = masked_score(mu, r, beta=.01, B=b, neural_penalty=theta.square())
        value.backward()
        np.testing.assert_allclose(b.grad.numpy(), -.01 / b.detach().numpy(), atol=1e-15)
        self.assertAlmostEqual(theta.grad.item(), .8)
        self.assertAlmostEqual(value.item(), masked_score(mu.detach().numpy(), r, beta=.01, B=b.detach().numpy(), neural_penalty=.16), places=13)

    def test_nonfinite_nonpositive_and_bad_hyperparameters_rejected(self):
        r = record([[1., 0.]])
        for mu in (np.array([[0., 1.]]), np.array([[np.nan, 1.]]), np.array([[-1., 1.]])):
            with self.assertRaises(ValueError):
                masked_score(mu, r)
        for kw in ({"kappa": 0.}, {"beta": -.1}, {"beta": .1}, {"neural_penalty": -1.}):
            with self.assertRaises(ValueError):
                masked_score(np.ones((1, 2)), r, **kw)


if __name__ == "__main__":
    unittest.main()
