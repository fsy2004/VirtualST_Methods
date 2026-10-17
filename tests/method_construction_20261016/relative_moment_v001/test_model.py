"""Constructed algebra/capacity checks only; no optimizer or scientific fit."""
import unittest

import numpy as np
import torch

from virtualst.method_construction_20261016.relative_moment_v001.model import (
    CenteredKernelNet, EndpointTransposeDirectNet, LearnedConstantAssociation,
    FixedZeroAssociation, center_gene_loadings, double_center, pair_logits, parameter_count)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X = torch.tensor(np.arange(27).reshape(3, 9) / 20., dtype=torch.float64)
        self.edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
        self.k = torch.tensor([0.5, 0.7], dtype=torch.float64)

    def test_private_seed_preserves_global_rng_and_is_reproducible(self):
        before = torch.random.get_rng_state().clone()
        np_before = np.random.get_state()
        a = CenteredKernelNet(9, 2); b = CenteredKernelNet(9, 2)
        EndpointTransposeDirectNet(9, 2); LearnedConstantAssociation(2); FixedZeroAssociation(2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(np.array_equal(np_before[1], np.random.get_state()[1]))
        for key, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[key]))

    def test_exact_capacity_and_initial_nonzero_centered_head(self):
        models = [CenteredKernelNet(9, 2), EndpointTransposeDirectNet(9, 2),
                  LearnedConstantAssociation(2), FixedZeroAssociation(2)]
        self.assertEqual([parameter_count(m) for m in models], [500, 1044, 4, 0])
        self.assertEqual([m.parameter_count for m in models], [500, 1044, 4, 0])
        U = models[0](self.X)
        self.assertEqual(U.shape, (3, 2, 2))
        self.assertTrue(torch.allclose(U.sum(1), torch.zeros((3, 2), dtype=torch.float64), atol=1e-15))
        self.assertGreater(float(U.square().sum()), 0.)

    def test_full_table_and_endpoint_transpose(self):
        for model in (CenteredKernelNet(9, 3), EndpointTransposeDirectNet(9, 3)):
            D = pair_logits(model, self.X, self.edges, self.k)
            reverse = pair_logits(model, self.X, self.edges.flip(1), self.k)
            self.assertEqual(D.shape, (2, 3, 3))
            self.assertTrue(torch.allclose(D, reverse.transpose(1, 2), atol=1e-15))
            self.assertTrue(torch.allclose(D.sum(1), torch.zeros((2, 3), dtype=torch.float64), atol=1e-15))
            self.assertTrue(torch.allclose(D.sum(2), torch.zeros((2, 3), dtype=torch.float64), atol=1e-15))
            self.assertGreater(float(D.diagonal(dim1=1, dim2=2).abs().sum()), 0.)

    def test_direct_is_not_an_antisymmetric_gene_head(self):
        direct = EndpointTransposeDirectNet(9, 3)
        D = direct(self.X, self.edges, self.k)
        self.assertGreater(float((D + D.transpose(1, 2)).abs().max()), 1e-9)
        self.assertGreater(float(D.diagonal(dim1=1, dim2=2).abs().max()), 1e-9)
        self.assertGreater(float((D - D.transpose(1, 2)).abs().max()), 1e-9)

    def test_common_loading_gauge_and_log_potential_quotient(self):
        U = torch.tensor([[[1., 2.], [-1., 0.], [3., -2.]],
                          [[2., 1.], [0., -1.], [-2., 3.]]], dtype=torch.float64)
        shift = torch.tensor([[[10., -7.]], [[-3., 9.]]], dtype=torch.float64)
        model = CenteredKernelNet(9, 3)
        edge = torch.tensor([[0, 1]], dtype=torch.int64); k = torch.tensor([0.4], dtype=torch.float64)
        self.assertTrue(torch.allclose(model.edge_logits(U, edge, k),
                                       model.edge_logits(U + shift, edge, k), atol=1e-14))
        raw = U[0] @ U[1].T
        self.assertTrue(torch.allclose(double_center(raw),
                                       center_gene_loadings(U)[0] @ center_gene_loadings(U)[1].T))
        row = torch.tensor([1., -3., 4.], dtype=torch.float64)[:, None]
        col = torch.tensor([2., 7., -5.], dtype=torch.float64)[None, :]
        self.assertTrue(torch.allclose(double_center(raw), double_center(raw + row + col), atol=1e-14))

    def test_full_block_psd_does_not_prevent_negative_edge_program_score(self):
        U = torch.tensor([[[1.], [-1.]], [[-2.], [2.]], [[0.5], [-0.5]]], dtype=torch.float64)
        S = torch.tensor([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]], dtype=torch.float64)
        S = S / S.square().sum(1).sqrt()[:, None]; K = S @ S.T
        edges = torch.cartesian_prod(torch.arange(3), torch.arange(3))
        k = K[edges[:, 0], edges[:, 1]]
        D = CenteredKernelNet(9, 2, rank=1).edge_logits(U, edges, k)
        block = D.reshape(3, 3, 2, 2).permute(0, 2, 1, 3).reshape(6, 6)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(block).min()), -1e-13)
        w = torch.tensor([1., -1.], dtype=torch.float64)
        scores = torch.einsum('g,egh,h->e', w, D, w)
        self.assertLess(float(scores[1]), 0.)

    def test_stationary_orientation_null_but_new_program_nonzero(self):
        a, kappa = 0.7, 0.4
        U = torch.tensor([[[a], [-a]], [[a], [-a]]], dtype=torch.float64)
        D = CenteredKernelNet(9, 2, rank=1).edge_logits(U,
            torch.tensor([[0, 1]]), torch.tensor([kappa], dtype=torch.float64))[0]
        old_orientation = D[0, 1] - D[1, 0]
        w = torch.tensor([1., -1.], dtype=torch.float64)
        self.assertEqual(float(old_orientation), 0.)
        self.assertAlmostEqual(float(w @ D @ w), 4 * kappa * a * a, places=14)

    def test_constant_full_symmetric_centering_and_zero_unfitted(self):
        constant = LearnedConstantAssociation(3)
        with torch.no_grad():
            constant.raw.copy_(torch.arange(9, dtype=torch.float64).reshape(3, 3).square())
        D = constant(2)
        self.assertTrue(torch.equal(D[0], D[1]))
        self.assertTrue(torch.allclose(D, D.transpose(1, 2)))
        self.assertTrue(torch.allclose(D.sum(1), torch.zeros((2, 3), dtype=torch.float64), atol=1e-14))
        zero = FixedZeroAssociation(3)
        self.assertEqual(len(zero.state_dict()), 0)
        self.assertEqual(tuple(zero.parameters()), ())
        self.assertTrue(torch.equal(zero(2), torch.zeros((2, 3, 3), dtype=torch.float64)))

    def test_pair_dispatch_gradients_and_invalid_contracts(self):
        for model in (CenteredKernelNet(9, 2), EndpointTransposeDirectNet(9, 2), LearnedConstantAssociation(2)):
            weights = torch.tensor([[[1., -1.], [-1., 1.]]], dtype=torch.float64)
            (pair_logits(model, self.X, self.edges, self.k) * weights).sum().backward()
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()), 0.)
        with self.assertRaises(ValueError):
            CenteredKernelNet(9, 2)(self.X.float())
        with self.assertRaises(ValueError):
            pair_logits(CenteredKernelNet(9, 2), self.X, self.edges.double(), self.k)
        with self.assertRaises(TypeError):
            pair_logits(object(), self.X, self.edges, self.k)

    def test_architecture_allocation_failclosed(self):
        for factory, args in ((CenteredKernelNet, (9, 2, 10 ** 9)),
                              (EndpointTransposeDirectNet, (9, 10 ** 6)),
                              (LearnedConstantAssociation, (10 ** 6,))):
            with self.assertRaises(ValueError):
                factory(*args)


if __name__ == '__main__':
    unittest.main()
