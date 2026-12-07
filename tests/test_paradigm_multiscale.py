"""Regressions for bilateral boundaries, descriptor queries and root protection."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.eval.v4_metrics import corr, graph_ssim, physical_edges
from virtualst.paradigm import BilateralMultiscaleGeneField, ProtectedFineToCoarseRoot
from virtualst.paradigm.multiscale_bilateral_field import build_bilateral_morphology_kernel


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class BilateralTests(unittest.TestCase):
    def test_donor_weights_equalize_uneven_spot_counts(self):
        pattern = torch.tensor([-1., 1.], dtype=torch.float64)

        def slide(n, shift, slope, intercept):
            signal = pattern.repeat(n // 2)[:, None]
            features = signal + shift
            _, kernel2 = build_bilateral_morphology_kernel(features, features, k=0)
            return features, slope * signal + intercept, kernel2

        def fit(slides, **weights):
            return BilateralMultiscaleGeneField(1, n_genes=1).double().fit_ridge(
                slides, ridge_low=1e-8, **weights,
            )

        small, large = slide(10, 0., 2., 1.), slide(500, 2., 6., 3.)
        donors = fit([small, large], slide_donors=["small", "large"])
        unweighted = fit([small, large])
        slope = lambda field: (field.low.weight / field.feature_scale).item()
        self.assertAlmostEqual(slope(donors), 4., places=8)
        self.assertGreater(slope(unweighted), 5.9)
        self.assertAlmostEqual(donors.feature_mean.item(), 1.)
        self.assertAlmostEqual(donors.feature_scale.item(), 2. ** .5)
        self.assertAlmostEqual(donors.low.bias.item(), 2.)

        second = slide(10, 2., 6., 3.)
        equal_spots = fit([small, second], slide_donors=["small", "large"])
        explicit = fit([small, large], slide_weights=[2., 2.])
        repeated = fit([small, large, second], slide_donors=["small", "large", "large"])
        for reference, weighted, atol in (
            (fit([small, second]), equal_spots, 1e-12), (donors, explicit, 1e-12), (donors, repeated, 1e-8),
        ):
            torch.testing.assert_close(reference(small[0], small[2]), weighted(small[0], small[2]), atol=atol, rtol=0)
        with self.assertRaises(ValueError):
            fit([small, large], slide_weights=[1., 1.], slide_donors=["small", "large"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_kernel_weighted_fit_and_forward_match_cpu(self):
        coords = torch.arange(8, dtype=torch.float64)[:, None]
        features = torch.cat((coords.sin(), coords.cos()), dim=1)
        targets = torch.cat((coords.cos(), (coords / 2).sin()), dim=1)
        descriptors = torch.eye(2, dtype=torch.float64)
        seen = torch.arange(2)

        def evaluate(device):
            x, y = features.to(device), targets.to(device)
            kernel, kernel2 = build_bilateral_morphology_kernel(coords, x, k=3)
            self.assertEqual(kernel.device, x.device)
            self.assertEqual(kernel2.device, x.device)
            field = BilateralMultiscaleGeneField(2, n_genes=2, descriptor_dim=2, seen_residual=True)
            field.to(device=device, dtype=x.dtype).fit_ridge(
                [(x, y, kernel2)], slide_weights=[1.], gene_descriptors=descriptors,
            )
            prediction = field(x, kernel2, descriptors, seen_gene_index=seen)
            return kernel.to_dense().cpu(), kernel2.to_dense().cpu(), prediction.cpu()

        for actual, expected in zip(evaluate("cuda:0"), evaluate("cpu")):
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)

    def test_bilateral_kernel_suppresses_cross_boundary_edges_and_composes(self):
        coords = torch.arange(6, dtype=torch.float64)[:, None]
        features = torch.tensor([[0.], [.1], [0.], [4.], [4.05], [4.1]], dtype=torch.float64, requires_grad=True)
        kernel, kernel2 = build_bilateral_morphology_kernel(coords, features, k=3, sigma_feat=.4)
        k1, k2 = kernel.to_dense(), kernel2.to_dense()
        self.assertLess(k1[2, 3].item(), 1e-12 * k1[2, 1].item())
        torch.testing.assert_close(k2, k1 @ k1, atol=1e-15, rtol=1e-14)
        torch.testing.assert_close(k1.sum(1), torch.ones_like(coords[:, 0]))
        torch.testing.assert_close(k2.sum(1), torch.ones_like(coords[:, 0]))
        morphology_grad, = torch.autograd.grad((kernel2 @ features).square().sum(), features)
        self.assertTrue(morphology_grad.isfinite().all())

        constant_compartments = (coords >= 3).double() * 4
        default_kernel, _ = build_bilateral_morphology_kernel(coords, constant_compartments, k=2)
        self.assertLess(default_kernel.to_dense()[2, 3].item(), 1e-12)
        isolated, _ = build_bilateral_morphology_kernel(coords, features.detach(), max_radius=.5)
        self.assertTrue(torch.equal(isolated.to_dense(), torch.eye(6, dtype=torch.float64)))

    def test_multiscale_improves_mse_and_structure_and_queries_unseen_genes(self):
        # Deterministic source and shifted test slides. On each slide the
        # same H&E channel carries compartment identity and independent detail.
        def slide(labels, detail_sign, shift):
            detail = torch.tensor([-.35, 0., .35], dtype=torch.float64).repeat(labels.numel()) * detail_sign
            labels = labels.repeat_interleave(3)
            x = (3 * labels + detail + shift)[:, None]
            y = labels[:, None] * x.new_tensor([2., -1.]) + detail[:, None] * x.new_tensor([3., 4.])
            coords = (5 * torch.arange(labels.numel() // 3)[:, None] + torch.arange(3)).flatten()[:, None]
            _, kernel2 = build_bilateral_morphology_kernel(coords, x, k=2, max_radius=2.1, sigma_feat=1.5)
            return x, y, kernel2

        labels = torch.tensor([-1, -1, -1, 1, 1, 1, -1, -1, 1, 1], dtype=torch.float64)
        source_x, source_y, source_k2 = slide(labels, 1, 0.)
        query_x, truth, query_k2 = slide(labels.roll(1), -1, 8.)
        ridge = 1e-5
        field = BilateralMultiscaleGeneField(1, n_genes=2).double().fit_ridge(
            [(source_x, source_y, source_k2)], ridge_low=ridge, ridge_high=ridge,
        )
        prediction = field(query_x, query_k2)

        # Controls use the same targets, source scaling and slide centering.
        train = (source_x - source_x.mean(0)) / field.feature_scale
        test = (query_x - query_x.mean(0)) / field.feature_scale
        weight = torch.linalg.solve(train.mT @ train + ridge * torch.eye(1, dtype=torch.float64),
                                    train.mT @ (source_y - source_y.mean(0)))
        naive = test @ weight + source_y.mean(0)
        oversmoothed = query_k2 @ naive

        nodes = torch.arange(truth.size(0))
        neighbors = torch.stack((nodes - 1, nodes + 1), dim=1)
        neighbors[0, 0], neighbors[-1, 1] = 2, truth.size(0) - 3
        graph = physical_edges(neighbors.numpy(), query_x.numpy())
        dynamic_range = np.ptp(source_y.numpy(), axis=0)
        left, right = graph.boundary.T
        target = truth.numpy()

        def metrics(values):
            pred = values.detach().numpy()
            edge = corr(pred[left] - pred[right], target[left] - target[right], centered=False).mean()
            return np.square(pred - target).mean(), graph_ssim(pred, target, graph.windows, dynamic_range).mean(), edge

        mse, ssim, edge = metrics(prediction)
        for baseline in (naive, oversmoothed):
            base_mse, base_ssim, base_edge = metrics(baseline)
            self.assertLess(mse, base_mse)
            self.assertGreater(ssim, base_ssim)
            self.assertGreater(edge, base_edge)
        torch.testing.assert_close(prediction, field(query_x - 8., query_k2), atol=1e-13, rtol=0)

        fit_descriptors = torch.eye(2, dtype=torch.float64)
        e3 = torch.tensor([[.7, -.4]], dtype=torch.float64)
        queries = torch.cat((fit_descriptors, e3))
        coupled = BilateralMultiscaleGeneField(1, n_genes=2, descriptor_dim=2, seen_residual=True).double()
        coupled.fit_ridge([(source_x, source_y, source_k2)], gene_descriptors=fit_descriptors,
                          ridge_low=ridge, ridge_high=ridge)
        descriptor_only = coupled(query_x, query_k2, queries)
        torch.testing.assert_close(descriptor_only[:, 2:], prediction @ e3.mT, atol=1e-5, rtol=0)
        with torch.no_grad():
            coupled.low_residual.bias.add_(.5)
        calibrated = coupled(query_x, query_k2, queries, seen_gene_index=torch.tensor([0, 1, -1]))
        seen_only = coupled(query_x, query_k2, fit_descriptors, seen_gene_index=torch.arange(2))
        self.assertTrue(torch.equal(calibrated[:, :2], seen_only))
        self.assertTrue(torch.equal(calibrated[:, 2], descriptor_only[:, 2]))
        self.assertGreater((calibrated[:, :2] - descriptor_only[:, :2]).abs().max().item(), .4)
        x_grad, = torch.autograd.grad(coupled(query_x.requires_grad_(), query_k2, queries).square().sum(), query_x)
        self.assertTrue(x_grad.isfinite().all() and x_grad.count_nonzero())

    def test_protected_root_has_exact_zero_gate_and_fine_derivatives(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(24)
            root = ProtectedFineToCoarseRoot(2, 1, 2).double()
        dtype = torch.float64
        m0 = torch.tensor([[1., 3.], [4., 2.]], dtype=dtype)
        h = torch.tensor([[.2, .6], [.8, -1.]], dtype=dtype)
        phi = torch.tensor([[.5], [.1], [1.2]], dtype=dtype, requires_grad=True)
        area = torch.tensor([1., 3., 2.], dtype=dtype)
        parent_id = torch.tensor([0, 0, 1])
        v = root.aggregate_fine(phi, area, parent_id, n_parents=2)
        torch.testing.assert_close(v, torch.tensor([[.2], [1.2]], dtype=dtype))
        self.assertIs(root(m0, h, v, lambda_gate=0.0), m0)
        self.assertTrue(torch.equal(root(m0, h, v, lambda_gate=torch.tensor(0.)), m0))
        candidate = root(m0, h, v, lambda_gate=.4)
        context = root.context(torch.cat((h, v), dim=-1))
        total = m0.sum(1) * (.4 * root.amount(context).squeeze(1)).exp()
        torch.testing.assert_close(candidate.sum(1), total)
        gradcheck_input = v.detach().clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda summary: root(m0, h, summary, lambda_gate=.4),
                                                 (gradcheck_input,)))
        grad, = torch.autograd.grad(candidate[:, 0].sum(), phi)
        self.assertTrue(grad.isfinite().all() and grad.count_nonzero() == phi.numel())

        descriptors = torch.eye(2, dtype=dtype)
        anchors = torch.ones(2, dtype=torch.bool)
        anchor_prediction = root(m0, h, v, .4, anchor_mask=anchors, gene_descriptors=descriptors)
        e3 = torch.cat((descriptors, torch.tensor([[.2, .8]], dtype=dtype)))
        extended = root(torch.cat((m0, m0[:, :1]), dim=1), h, v, .4,
                        anchor_mask=torch.tensor([True, True, False]), gene_descriptors=e3)
        torch.testing.assert_close(extended[:, :2], anchor_prediction, atol=1e-14, rtol=0)

    def test_separable_descriptor_ridge_preserves_subtle_gene_program(self):
        dtype = torch.float64
        coords = torch.arange(32, dtype=dtype)[:, None]
        x = torch.randn((32, 3), generator=torch.Generator().manual_seed(7), dtype=dtype)
        _, k2 = build_bilateral_morphology_kernel(coords, x, k=2, sigma_feat=1.0)
        # Descriptor mode 0 has 100x larger norm than subtle biological program mode 1.
        u = torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=dtype)
        true_w = torch.tensor([[0.5, 1.0], [-0.3, -0.8], [0.2, 0.6]], dtype=dtype)
        y = x @ true_w @ u.mT
        kronecker = BilateralMultiscaleGeneField(3, descriptor_dim=2, adaptive_low_shrinkage=0.0).double().fit_ridge(
            [(x, y, k2)], gene_descriptors=u, ridge_low=50.0, ridge_high=50.0,
        )
        separable = BilateralMultiscaleGeneField(3, descriptor_dim=2, adaptive_low_shrinkage=0.0).double().fit_ridge(
            [(x, y, k2)], gene_descriptors=u, ridge_low=1.0, ridge_high=1.0, descriptor_ridge=0.1,
        )
        e3 = torch.tensor([[0.0, 1.0]], dtype=dtype)
        target_e3 = x @ true_w @ e3.mT
        mse_kron = (kronecker(x, k2, e3) - target_e3).square().mean().item()
        mse_sep = (separable(x, k2, e3) - target_e3).square().mean().item()
        self.assertLess(mse_sep, 0.2 * mse_kron)


if __name__ == "__main__":
    unittest.main()
