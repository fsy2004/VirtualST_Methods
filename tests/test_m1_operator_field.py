import unittest
import numpy as np
from src.m1_operator_field import support_modes, field_design, fit_field, predict_field, bounded_fraction


class OperatorFieldBehavior(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[-1., 0.2], [0.1, -0.2], [1., 0.6], [0.5, 1.]])
        self.mass = np.array([1., 2., 1., 3.])

    def test_permutation_and_mass_preserving_refinement(self):
        x = field_design(self.q, self.mass)
        order = [2, 0, 3, 1]
        np.testing.assert_allclose(field_design(self.q[order], self.mass[order]), x[order], atol=1e-12)
        q2 = np.vstack((self.q, self.q[1]))
        m2 = np.r_[self.mass, self.mass[1] / 2]
        m2[1] /= 2
        np.testing.assert_allclose(field_design(q2, m2)[:4], x, atol=1e-12)

    def test_query_independent_field_and_probability(self):
        x = field_design(self.q, self.mass)
        b = np.linspace(-1, 1, x.shape[1])
        f = predict_field(self.q, b, self.mass)
        a = np.array([[.5, .5, -.5, -.5], [1., 0., 0., -1.]])
        np.testing.assert_allclose(a @ f, (a @ x) @ b, atol=1e-12)
        f[0] += 100
        np.testing.assert_allclose(predict_field(self.q, b, self.mass), x @ b)
        p = bounded_fraction(self.q, b * 1000, self.mass)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_symmetric_degree_and_exact_ridge_identity(self):
        phi, u, m = support_modes(self.q, self.mass)
        k = np.exp(-((self.q[:, None] - self.q[None, :]) ** 2).sum(2) / (2 * .75 ** 2))
        d = k @ m
        g = np.column_stack((self.q, -self.q.sum(1)))
        np.testing.assert_allclose(u, (k / np.sqrt(d[:, None] * d[None, :])) @ (m[:, None] * g))
        np.testing.assert_allclose(phi.sum(1), 1.)
        x = field_design(self.q, self.mass)
        y = np.arange(4.)
        actual = fit_field([x], [y], ridge=.01)
        expected = np.linalg.solve(x.T @ x / 4 + .01 * np.eye(x.shape[1]), x.T @ y / 4)
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_patient_equal_and_report_loss_exact_normal_equations(self):
        x1 = np.array([[1., -1.], [1., 1.]])
        x2 = np.array([[1., 0.], [1., 2.], [1., 3.]])
        y1, y2 = np.array([0., 1.]), np.array([2., 1., 4.])
        a1, a2 = np.array([[1., -1.]]), np.array([[1., -.5, -.5]])
        gram, rhs = .2 * np.eye(2), np.zeros(2)
        for x, y, a in [(x1, y1, a1), (x2, y2, a2)]:
            gram += x.T @ x / (2 * len(y)) + (a @ x).T @ (a @ x) / 2
            rhs += x.T @ y / (2 * len(y)) + (a @ x).T @ (a @ y) / 2
        actual = fit_field([x1, x2], [y1, y2], ridge=.2,
                           operators=[a1, a2], report_weight=1.)
        np.testing.assert_allclose(actual, np.linalg.solve(gram, rhs), atol=1e-12)
        # Replicating native rows and dividing report mass preserves each patient.
        np.testing.assert_allclose(fit_field([np.repeat(x1, 2, axis=0), x2],
            [np.repeat(y1, 2), y2], ridge=.2,
            operators=[np.repeat(a1, 2, axis=1) / 2, a2], report_weight=1.), actual)


if __name__ == "__main__":
    unittest.main()
