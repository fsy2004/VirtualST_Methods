"""Regressions for bilateral boundaries, descriptor queries and root protection."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.eval.v4_metrics import corr, graph_ssim, physical_edges
from virtualst.paradigm import BilateralMultiscaleGeneField, ProtectedFineToCoarseRoot
from virtualst.paradigm import build_physical_bilateral_kernel
from virtualst.paradigm.multiscale_bilateral_field import build_bilateral_morphology_kernel


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class BilateralTests(unittest.TestCase):
    def test_physical_bilateral_kernel_matches_radius_across_100um_and_200um_grids(self):
        dtype = torch.float64
        for spacing in (100, 200):
            with self.subTest(spacing=spacing):
                axis = torch.arange(0, 1601, spacing, dtype=dtype)
                coords = torch.cartesian_prod(axis, axis)
                right = coords[:, 0] >= 800
                features = torch.stack((right * .75, coords[:, 1] / 1600), dim=1).to(dtype)
                distances = torch.cdist(coords, coords)
                cross_boundary = right[:, None] != right[None, :]
                in_radius = distances <= 450
                off_diagonal = distances > 0
                interior = (coords == coords.new_tensor([400, 800])).all(dim=1)

                def evaluate(device):
                    x = features.to(device).detach().requires_grad_()
                    operators = build_physical_bilateral_kernel(coords, x)
                    for operator in operators:
                        self.assertEqual(operator.layout, torch.sparse_coo)
                        self.assertEqual(operator.device, x.device)
                        self.assertEqual(operator.dtype, dtype)
                        self.assertTrue(operator.is_coalesced())
                    gradients = tuple(
                        torch.autograd.grad(operator.values().square().sum(), x, retain_graph=index == 0)[0]
                        for index, operator in enumerate(operators)
                    )
                    for gradient in gradients:
                        self.assertTrue(gradient.isfinite().all())
                        self.assertGreater(gradient.abs().max().item(), 0.)
                    return tuple(operator.to_dense().detach().cpu() for operator in operators), gradients

                (k1, k2), gradients = evaluate("cpu")
                self.assertEqual(int((k1[interior] > 0).sum()) - 1, 18)
                self.assertFalse(k1[~in_radius].any())
                boundary = (cross_boundary & (k1 > 0)).any(dim=1)
                self.assertTrue(boundary.any())
                leakage = k1.masked_fill(~cross_boundary, 0.).sum(1)
                within = k1.masked_fill(cross_boundary | ~off_diagonal, 0.).sum(1)
                self.assertTrue((leakage[boundary] < .05 * within[boundary]).all())
                torch.testing.assert_close(k2, k1 @ k1, atol=1e-12, rtol=0)

                shifted = build_physical_bilateral_kernel(coords, features + features.new_tensor([8., -4.]))
                for dense, translated in zip((k1, k2), shifted):
                    torch.testing.assert_close(dense, translated.to_dense(), atol=1e-12, rtol=0)
                    torch.testing.assert_close(dense.sum(1), torch.ones_like(coords[:, 0]), atol=1e-12, rtol=0)

                # Remove the neighbor cap's effect to check the full radial support.
                flat = torch.zeros_like(features)
                radial, _ = build_physical_bilateral_kernel(coords, flat, max_k=68)
                radial = radial.to_dense()
                self.assertTrue(torch.equal(radial > 0, in_radius))
                self.assertAlmostEqual(distances[interior][radial[interior] > 0].max().item(), 200 * 5**.5)
                expected = (-.5 * (distances[interior] / 250).square()).exp() * in_radius[interior]
                torch.testing.assert_close(radial[interior], expected / expected.sum(), atol=1e-12, rtol=0)

                if torch.cuda.is_available():
                    cuda_operators, cuda_gradients = evaluate("cuda:0")
                    for actual, expected in zip((*cuda_operators, *cuda_gradients), (k1, k2, *gradients)):
                        torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=0)

    def test_physical_bilateral_kernel_falls_back_only_for_isolated_rows(self):
        coords = torch.tensor([[0.], [100.], [200.], [700.]])
        kernel, kernel2 = build_physical_bilateral_kernel(coords, torch.zeros_like(coords), max_radius=100, min_k=2)
        dense = kernel.to_dense()
        expected_support = torch.tensor([
            [True, True, False, False],
            [True, True, True, False],
            [False, True, True, False],
            [False, True, True, True],
        ])
        self.assertTrue(torch.equal(dense > 0, expected_support))
        for operator in (kernel, kernel2):
            torch.testing.assert_close(operator.to_dense().sum(1), torch.ones(4), atol=1e-6, rtol=0)
        for points, kwargs in ((coords, {"max_k": 0}), (coords[:1], {})):
            for operator in build_physical_bilateral_kernel(points, torch.zeros_like(points), **kwargs):
                self.assertTrue(torch.equal(operator.to_dense(), torch.eye(len(points))))

    def test_physical_bilateral_kernel_rescales_outside_physical_spacing_range(self):
        coords = torch.arange(7, dtype=torch.float64)[:, None]
        expected = (-.5 * ((coords[:, 0] - 3) / 1.25).square()).exp()
        expected[[0, 6]] = 0.
        for spacing in (1., 1000.):
            with self.subTest(spacing=spacing):
                kernel, _ = build_physical_bilateral_kernel(coords * spacing, torch.zeros_like(coords))
                torch.testing.assert_close(kernel.to_dense()[3], expected / expected.sum(), atol=1e-12, rtol=0)

    def test_physical_bilateral_kernel_excludes_self_among_tied_neighbors(self):
        coords = torch.tensor([[0.], [0.], [0.], [0.], [100.]], dtype=torch.float64)
        kernel, _ = build_physical_bilateral_kernel(coords, torch.zeros_like(coords), max_k=2, max_radius=0)
        dense = kernel.to_dense()
        torch.testing.assert_close(dense.diagonal()[:4], coords.new_full((4,), 1 / 3), atol=1e-12, rtol=0)
        self.assertTrue(torch.equal((dense[:4] > 0).sum(1), torch.full((4,), 3)))
        self.assertFalse(dense[:4, 4].any())

    def test_physical_bilateral_kernel_rejects_invalid_inputs(self):
        coords = torch.tensor([[0.], [100.]])
        for kwargs in ({"max_k": -1}, {"min_k": -1}, {"max_radius": -1.}, {"sigma_phys": 0.},
                       {"sigma_feat": 0.}, {"self_weight": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_physical_bilateral_kernel(coords, coords, **kwargs)
        for points, features in ((coords * float("nan"), coords), (coords, coords.long()),
                                 (coords, coords * float("inf")), (coords[:0], coords[:0])):
            with self.assertRaises(ValueError):
                build_physical_bilateral_kernel(points, features)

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
