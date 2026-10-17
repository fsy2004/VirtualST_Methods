import unittest
import numpy as np
import torch
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.allocation import stream_allocations, neural_exposures
from virtualst.he_st_measure_v001.score import masked_score


class AllocationChecks(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[.7, .3, 0.], [0., .4, 1.2]])
        op = SupportOperator.from_dense(self.A)
        self.image = ImageInputs(np.full((3, 3, 2, 2), .5), op, ("x", "y", "z"), "synthetic", "s", "H")
        y = np.array([[2., 0., 1.], [.5, np.nan, 2.]])
        self.r = TrainingRecord(self.image, y, np.isfinite(y), np.array([.25, .75]), "constructed_expected", "truth")
        self.V = np.array([[1.2, .2], [.4, 1.1], [1.7, .6]])
        self.B = np.array([[.6, .3, .1], [.2, .3, .5]])

    def test_streamed_stats_match_independent_dense_latent_enumeration(self):
        stats = stream_allocations(self.r, self.V, self.B, gene_chunk=1)
        mu = self.A @ self.V @ self.B
        C, T, D = np.zeros_like(self.B), np.zeros_like(self.V), np.zeros_like(self.B)
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    for g in range(3):
                        if self.r.observed[i, g]:
                            z = self.r.weights[i] * self.r.targets[i, g] * self.A[i, j] * self.V[j, k] * self.B[k, g] / mu[i, g]
                            C[k, g] += z
                            T[j, k] += z
                            D[k, g] += self.A[i, j] * self.V[j, k] * self.r.weights[i] * stats.ehat[i]
        np.testing.assert_allclose(stats.C, C, atol=1e-14)
        np.testing.assert_allclose(stats.T, T, atol=1e-14)
        np.testing.assert_allclose(stats.D, D, atol=1e-14)
        np.testing.assert_allclose(stats.mu, mu, atol=1e-14)
        self.assertAlmostEqual(float(stats.C.sum()), float(np.nansum(self.r.weights[:, None] * self.r.targets)), places=13)
        self.assertAlmostEqual(float(stats.T.sum()), float(stats.C.sum()), places=13)
        self.assertFalse(stats.cost["latent_tensor_materialized"])

    def test_chunk_invariance_frozen_stats_and_zero_learning_cost(self):
        a, b = stream_allocations(self.r, self.V, self.B, gene_chunk=1), stream_allocations(self.r, self.V, self.B, gene_chunk=3)
        for name in ("C", "T", "D", "ehat", "mu", "S"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-14)
            with self.assertRaises(ValueError):
                getattr(a, name).flags.writeable = True
        with self.assertRaises(TypeError):
            a.cost["learning_updates"] = 5
        self.assertEqual(a.cost["learning_updates"], 0)

    def test_neural_exposure_uses_new_profiles_and_old_ehat(self):
        stats = stream_allocations(self.r, self.V, self.B)
        newB = np.array([[.2, .2, .6], [.4, .1, .5]])
        expected = self.A.T @ (((self.r.weights * stats.ehat)[:, None] * self.r.observed) @ newB.T)
        actual = neural_exposures(self.r, newB, stats.ehat, gene_chunk=1)
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_fisher_identity_for_entire_logV_gradient(self):
        stats = stream_allocations(self.r, self.V, self.B)
        E = neural_exposures(self.r, self.B, stats.ehat)
        logv = torch.tensor(np.log(self.V), dtype=torch.float64, requires_grad=True)
        b = torch.tensor(self.B, dtype=torch.float64)
        observed_loss = masked_score(self.image.operator.forward(torch.exp(logv)) @ b, self.r)
        observed_gradient = torch.autograd.grad(observed_loss, logv)[0]
        Q = (torch.tensor(stats.T.copy()) * logv - torch.tensor(E.copy()) * torch.exp(logv)).sum()
        q_gradient = torch.autograd.grad(Q, logv)[0]
        np.testing.assert_allclose(observed_gradient.numpy(), -q_gradient.numpy(), atol=1e-13, rtol=1e-13)

    def test_allmissing_and_invalid_profile_or_chunk(self):
        r = TrainingRecord(self.image, np.full((2, 3), np.nan), np.zeros((2, 3), dtype=bool), np.array([.2, .8]), "constructed_expected", "allmissing")
        stats = stream_allocations(r, self.V, self.B)
        np.testing.assert_array_equal(stats.C, np.zeros_like(self.B))
        np.testing.assert_array_equal(stats.T, np.zeros_like(self.V))
        np.testing.assert_array_equal(stats.D, np.zeros_like(self.B))
        np.testing.assert_array_equal(stats.ehat, np.ones(2))
        for kw in ({"gene_chunk": 0}, {"kappa": 0.}, {"B": self.B * 2.}):
            args = dict(record=self.r, V=self.V, B=self.B)
            args.update(kw)
            with self.assertRaises(ValueError):
                stream_allocations(**args)


if __name__ == "__main__":
    unittest.main()
