"""Deterministic mathematical-contract checks for the C7 native lift law."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from src.c7_lift_mixture import NativeGaussianMixture, from_lift


def fixture() -> dict:
    # One native-invisible Euclidean coordinate and two fixed warp components.
    return {
        "H": np.array([[1., 0., 0.], [0., 1., 0.]]),
        "L0": np.array([[1., 0.], [0., 1.], [0., 0.]]),
        "N": np.array([[0.], [0.], [1.]]),
        "warps": np.array([
            np.eye(3),
            [[1.2, 0.1, 0.5], [0., 0.8, -0.25], [0.4, 0.2, 1.]],
        ]),
        "mu": np.array([1., -0.5]),
        "probabilities": np.array([0.25, 0.75]),
        "gamma": 0.7,
        "omega": np.array([[0.5, 0.1], [0.1, 0.3]]),
    }


class LiftMixtureTests(unittest.TestCase):
    def test_lift_identities_shapes_and_finite_inputs(self) -> None:
        inputs = fixture()
        self.assertEqual(from_lift(**inputs).component_means.shape, (2, 2))
        for name, index, message in (("L0", (0, 0), "H L0"),
                                     ("N", (0, 0), "H N")):
            bad = fixture()
            bad[name][index] += 0.1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                from_lift(**bad)
        bad = fixture()
        bad["N"][2, 0] = 2.
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            from_lift(**bad)
        bad = fixture()
        bad["warps"] = bad["warps"][:, :2, :]
        with self.assertRaisesRegex(ValueError, "shape"):
            from_lift(**bad)
        bad = fixture()
        bad["mu"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            from_lift(**bad)
        bad = fixture()
        bad["H"] = bad["H"].astype(complex)
        bad["H"][0, 0] += 1j
        with self.assertRaisesRegex(ValueError, "real"):
            from_lift(**bad)

    def test_probabilities_gamma_and_covariance_rejection(self) -> None:
        for weights in ([-0.1, 1.1], [0.2, 0.2]):
            bad = fixture()
            bad["probabilities"] = weights
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "probabilities"):
                from_lift(**bad)
        bad = fixture()
        bad["gamma"] = -1.
        with self.assertRaisesRegex(ValueError, "gamma"):
            from_lift(**bad)
        bad = fixture()
        bad["omega"] = np.array([[1., 0.], [0., 0.]])
        with self.assertRaisesRegex(ValueError, "positive definite"):
            from_lift(**bad)
        bad = fixture()
        bad["omega"][0, 1] += 0.01
        with self.assertRaisesRegex(ValueError, "symmetric"):
            from_lift(**bad)

    def test_formula_and_native_mean_centering(self) -> None:
        data = fixture()
        law = from_lift(**data)
        shifts = np.stack([data["H"] @ w @ data["L0"] @ data["mu"]
                           for w in data["warps"]])
        expected_means = data["mu"] + shifts - data["probabilities"] @ shifts
        projected = np.stack([data["H"] @ w @ data["N"] for w in data["warps"]])
        expected_cov = data["omega"] + data["gamma"] ** 2 * np.matmul(
            projected, projected.transpose(0, 2, 1))
        np.testing.assert_allclose(law.component_means, expected_means, rtol=0, atol=1e-14)
        np.testing.assert_allclose(law.covariances, expected_cov, rtol=0, atol=1e-14)
        np.testing.assert_allclose(law.mean, data["mu"], rtol=0, atol=1e-14)

    def test_gamma_zero_and_direct_native_mixture(self) -> None:
        data = fixture()
        data["gamma"] = 0.
        derived = from_lift(**data)
        np.testing.assert_allclose(derived.covariances,
                                   np.broadcast_to(data["omega"], (2, 2, 2)))
        direct = NativeGaussianMixture.from_native_parameters(
            data["mu"], data["probabilities"], derived.component_means,
            derived.covariances)
        values = np.array([[1., -0.5], [0., 1.], [3., -2.]])
        np.testing.assert_allclose(derived.logpdf(values), direct.logpdf(values),
                                   rtol=0, atol=1e-14)
        self.assertAlmostEqual(derived.margin_tail_probability([1., -0.4], 0.3),
                               direct.margin_tail_probability([1., -0.4], 0.3), places=14)

    def test_identity_warp_makes_null_coordinate_invisible(self) -> None:
        data = fixture()
        data["warps"] = np.repeat(np.eye(3)[None], 2, axis=0)
        law = from_lift(**data)
        np.testing.assert_allclose(law.component_means, np.repeat(data["mu"][None], 2, axis=0))
        np.testing.assert_allclose(law.covariances,
                                   np.broadcast_to(data["omega"], (2, 2, 2)))
        self.assertAlmostEqual(law.margin_tail_probability([1., 0.], 0.2),
                               2 * norm.sf(0.2 / np.sqrt(data["omega"][0, 0])), places=14)

    def test_log_likelihood_against_independent_scipy_density(self) -> None:
        law = from_lift(**fixture())
        values = np.array([[1., -0.5], [0., 1.], [3., -2.]])
        expected = logsumexp(np.stack([
            np.log(law.probabilities[k]) + multivariate_normal.logpdf(
                values, mean=law.component_means[k], cov=law.covariances[k])
            for k in range(2)]), axis=0)
        np.testing.assert_allclose(law.logpdf(values), expected, rtol=0, atol=2e-14)
        with self.assertRaisesRegex(ValueError, "dimension"):
            law.logpdf(np.zeros((2, 3)))

    def test_nontrivial_query_pushforward_and_exact_tail(self) -> None:
        law = from_lift(**fixture())
        row = np.array([1., -0.4])
        means, variances = law.pushforward(row)
        np.testing.assert_allclose(means, law.component_means @ row)
        np.testing.assert_allclose(variances,
                                   np.einsum("i,kij,j->k", row, law.covariances, row))
        tau = 0.35
        centered_means = means - row @ law.mu
        expected = sum(law.probabilities[k] * (
            norm.cdf((-tau - centered_means[k]) / np.sqrt(variances[k])) +
            norm.sf((tau - centered_means[k]) / np.sqrt(variances[k])))
            for k in range(2))
        self.assertAlmostEqual(law.margin_tail_probability(row, tau), expected, places=14)
        with self.assertRaisesRegex(ValueError, "dimension"):
            law.pushforward([1., 2., 3.])
        with self.assertRaisesRegex(ValueError, "tau"):
            law.margin_tail_probability(row, -0.1)

    def test_orthogonal_null_basis_invariance(self) -> None:
        base = fixture()
        base["H"] = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        base["L0"] = np.array([[1., 0.], [0., 1.], [0., 0.], [0., 0.]])
        base["N"] = np.array([[0., 0.], [0., 0.], [1., 0.], [0., 1.]])
        base["warps"] = np.array([
            np.eye(4),
            [[1.2, 0.1, 0.5, 0.2], [0., 0.8, -0.25, 0.6],
             [0., 0., 1., 0.], [0., 0., 0., 1.]],
        ])
        original = from_lift(**base)
        rotated = dict(base)
        rotated["N"] = base["N"] @ np.array([[0., -1.], [1., 0.]])
        changed = from_lift(**rotated)
        np.testing.assert_allclose(original.component_means, changed.component_means)
        np.testing.assert_allclose(original.covariances, changed.covariances, atol=1e-14)
        np.testing.assert_allclose(original.logpdf([[1., 0.]]), changed.logpdf([[1., 0.]]))
        self.assertAlmostEqual(original.margin_tail_probability([1., 1.], 0.5),
                               changed.margin_tail_probability([1., 1.], 0.5), places=14)

    def test_no_null_space_and_zero_query(self) -> None:
        data = fixture()
        data["N"] = np.zeros((3, 0))
        law = from_lift(**data)
        np.testing.assert_allclose(law.covariances,
                                   np.broadcast_to(data["omega"], (2, 2, 2)))
        means, variances = law.pushforward([0., 0.])
        np.testing.assert_array_equal(means, np.zeros(2))
        np.testing.assert_array_equal(variances, np.zeros(2))
        self.assertEqual(law.margin_tail_probability([0., 0.], 0.), 0.)

    def test_declared_physical_to_euclidean_scale_conversion(self) -> None:
        # C6's three native supports each contain two equal half-cells.
        # N_phys.T @ (I/2) @ N_phys=I, while C7 requires N_euc.T N_euc=I.
        h = np.zeros((3, 6))
        lift = np.zeros((6, 3))
        n_phys = np.zeros((6, 3))
        for j in range(3):
            h[j, 2*j:2*j+2] = 0.5
            lift[2*j:2*j+2, j] = 1.
            n_phys[2*j:2*j+2, j] = [1., -1.]
        np.testing.assert_allclose(n_phys.T @ (0.5*np.eye(6)) @ n_phys, np.eye(3))
        warp = np.eye(6)
        warp[0, 2] = 0.2
        warp[0, 0] = 0.8
        inputs = dict(H=h, L0=lift, N=n_phys / np.sqrt(2.),
                      warps=np.stack([np.eye(6), warp]), mu=np.array([1., 2., -1.]),
                      probabilities=np.array([0.4, 0.6]), gamma=np.sqrt(2.)*0.7,
                      omega=0.3*np.eye(3))
        law = from_lift(**inputs)
        physical_projected = h @ warp @ n_phys
        physical_cov = inputs["omega"] + 0.7**2 * physical_projected @ physical_projected.T
        np.testing.assert_allclose(law.covariances[1], physical_cov, rtol=0, atol=2e-16)
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            from_lift(**{**inputs, "N": n_phys, "gamma": 0.7})


if __name__ == "__main__":
    unittest.main()
