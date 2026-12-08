"""Numerical contracts for MOSAIC Operator 3 on CPU and available CUDA."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from virtualst.eval.v4_metrics import physical_edges, slide_metrics
from virtualst.models.physical_bands import (
    CellMaskNiche,
    OctaveScaleEvaluator,
    PhysicalBandOperator,
    ProtectedSpotLevel,
    SpotResidualSlide,
    fit_multiband_spot_residual,
)


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))


def tearDownModule():
    torch.set_num_threads(previous_threads)


class Operator3Contracts:
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def tensor(self, value):
        return torch.as_tensor(np.asarray(value), device=self.device)

    def normal(self, *shape):
        return self.tensor(self.rng.standard_normal(shape))

    def mesh(self, columns=15, rows=10):
        grid = np.stack(np.meshgrid(np.arange(columns), np.arange(rows)), axis=-1).reshape(-1, 2)
        n = len(grid)
        coords = 8 * grid + self.rng.uniform(-1, 1, (n, 2))
        return self.tensor(coords), self.tensor(self.rng.uniform(32, 95, n)), self.normal(n, 4)

    def test_conservation_psd_telescoping_and_sparse_agreement(self):
        coords, areas, optical = self.mesh()
        exact = PhysicalBandOperator(coords, areas, optical, sigma_opt=1.8)
        sparse = PhysicalBandOperator(coords, areas, optical, sigma_opt=1.8, exact_max_nodes=20)
        self.assertEqual(exact.method, "exact")
        self.assertEqual(sparse.method, "chebyshev")
        laplacian, symmetric = exact.L.to_dense(), exact.L_sym.to_dense()
        torch.testing.assert_close(symmetric, symmetric.T, atol=0, rtol=0)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(symmetric).min()), -1e-14)
        self.assertLessEqual(float(laplacian.sum(1).abs().max()), 1e-14)
        self.assertLessEqual(float((areas @ laplacian).abs().max()), 1e-13)
        torch.testing.assert_close(symmetric, areas.sqrt()[:, None] * laplacian / areas.sqrt(), atol=1e-14, rtol=0)

        values = self.normal(len(coords), 6)
        widths = (0., 4., 8., 16., 32., 64., 128., 512.)
        bands = exact.apply(values, widths)
        approximate = sparse.apply(values, widths)
        max_error = float((approximate - bands).abs().max())
        max_dc = max(float((areas @ component).abs().max()) for component in approximate)
        print(f"\n  {self.device} heat: max error={max_error:.3e}, band DC={max_dc:.3e}", flush=True)
        self.assertLessEqual(max_error, 1e-5)
        self.assertLessEqual(max_dc, 1e-10)
        for operator, result in ((exact, bands), (sparse, approximate)):
            expected = operator.smooth(values, widths[0]) - operator.smooth(values, widths[-1])
            torch.testing.assert_close(result.sum(0), expected, atol=1e-11, rtol=0)
            torch.testing.assert_close(areas @ operator.smooth(values, 16.), areas @ values, atol=1e-10, rtol=0)
        ones = torch.ones_like(areas)
        torch.testing.assert_close(sparse.smooth(ones, 128.), ones, rtol=0, atol=0)

    def test_explicit_contact_geometry_and_disconnected_constant_fields(self):
        coords = self.tensor([[0., 0.], [4., 0.], [8., 0.], [70., 5.]]).double()
        areas = self.tensor([4., 9., 5., 1.]).double()
        optical = self.tensor([[0.], [0.], [2.], [3.]]).double()
        contacts = self.tensor([[1, 0], [1, 2]])
        graph = PhysicalBandOperator(coords, areas, optical, sigma_opt=1., edges=contacts,
                                     shared_boundary_um=[2., 4.])
        self.assertAlmostEqual(float(graph.C.to_dense()[0, 1]), .5)
        self.assertAlmostEqual(float(graph.C.to_dense()[1, 2]), np.exp(-2.))
        constant_by_component = self.tensor([2., 2., 2., -9.]).double()
        torch.testing.assert_close(graph.smooth(constant_by_component, 512), constant_by_component, atol=1e-12, rtol=0)
        scaled = PhysicalBandOperator(2 * coords, 4 * areas, optical, sigma_opt=1., edges=contacts,
                                      shared_boundary_um=[4., 8.])
        values = self.normal(4, 3)
        torch.testing.assert_close(graph.apply(values, (0., 4., 8.)), scaled.apply(values, (0., 8., 16.)))

    def test_chebyshev_backward_agrees_with_exact(self):
        coords, areas, _ = self.mesh(6, 5)
        values = self.normal(len(coords), 3).requires_grad_()
        probe = self.normal(len(coords), 3)
        gradients = []
        for method in ("exact", "chebyshev"):
            graph = PhysicalBandOperator(coords, areas, method=method)
            loss = (graph.apply(values, (0., 8., 32.))[0] * probe).sum()
            gradients.append(torch.autograd.grad(loss, values)[0])
        torch.testing.assert_close(*gradients, atol=1e-10, rtol=0)

    def test_p08_shift_keeps_v4_bias_and_custom_weighted_level(self):
        coords, areas, optical = self.mesh()
        n = len(coords)
        band_graph = PhysicalBandOperator(coords, areas)
        neighbors = cKDTree(coords.cpu().numpy()).query(coords.cpu().numpy(), k=5)[1][:, 1:]
        metric_graph = physical_edges(neighbors, optical.cpu().numpy())
        head = self.normal(n, 9) * 100
        widths = (0., 8., 16., 32.)
        fields = band_graph.apply(head, widths)
        truth = self.normal(n, 9) + 2.
        level = self.normal(9) - .2

        def bias(pred):
            scores, _ = slide_metrics(pred.cpu().numpy(), truth.cpu().numpy(), metric_graph,
                                      np.zeros(9), np.ones(9), np.ones(9, dtype=bool))
            return scores["bias_mse"]

        baseline = bias(level.expand_as(truth))
        changes = []
        for modified in (fields, -18.2 * fields, fields + self.normal(3, n, 9) * 80 + 500):
            pred = ProtectedSpotLevel().predict(level, modified)
            changes.append(abs(bias(pred) - baseline))
            self.assertLessEqual(changes[-1], 1e-12)
        print(f"\n  {self.device} P08-like shift: max bias-MSE delta={max(changes):.3e}", flush=True)

        weights = areas.clone()
        weights[::4] = 0
        weighted = ProtectedSpotLevel(weights).predict(level, fields)
        torch.testing.assert_close(weights @ weighted / weights.sum(), level, atol=1e-12, rtol=0)

    def test_ridge_source_cv_and_held_inference(self):
        graph = PhysicalBandOperator(*self.mesh(8, 6)[:2])
        widths = (0., 8., 24.)
        coefficients = self.normal(2, 3, 2)
        weights = graph.areas.roll(2)

        def record(patient):
            x = self.normal(graph.n, 3)
            fields = [band @ coef for band, coef in zip(graph.apply(x, widths), coefficients)]
            target = ProtectedSpotLevel(weights).predict(8 * self.normal(2), fields)
            return SpotResidualSlide(patient, graph, x, target, weights)

        source = [record(patient) for patient in ("A", "A", "B", "C")]
        shifted = [SpotResidualSlide(s.patient, graph, s.features, s.target + 20 + i, weights)
                   for i, s in enumerate(source)]
        fit = fit_multiband_spot_residual(source, widths, penalties=(1e-7, .01, 10.))
        alternative = fit_multiband_spot_residual(shifted, widths, penalties=(1e-7, .01, 10.))
        self.assertEqual(fit.penalty, 1e-7)
        self.assertLess(fit.cv_mse[1e-7], 1e-8)
        self.assertEqual(alternative.penalty, fit.penalty)
        torch.testing.assert_close(alternative.coefficients, fit.coefficients, atol=1e-10, rtol=0)
        held = record("held")
        level = self.normal(2)
        prediction = fit.predict(graph, held.features, level, weights)
        torch.testing.assert_close(weights @ prediction / weights.sum(), level, atol=1e-12, rtol=0)
        error = ProtectedSpotLevel(weights).project(prediction - held.target)
        self.assertLess(float(error.square().mean()), 1e-8)
        with self.assertRaisesRegex(ValueError, "two identified source patients"):
            fit_multiband_spot_residual(source[:2], widths)

    def test_native_mask_pooling_resolves_cells_sharing_a_55_um_tile(self):
        affine = self.tensor([[0., -55., 55.], [55., 0., 0.], [0., 0., 1.]]).double()
        cities = self.tensor([[25., 19.], [25., 25.]]).double()
        for width in (14, 16):
            y, x = torch.meshgrid(torch.arange(width, device=self.device),
                                  torch.arange(width, device=self.device), indexing="ij")
            tokens = torch.stack((x, y), dim=-1).float()
            features = CellMaskNiche.pool_native_tokens_to_cell_masks(tokens, affine, cities, [(2., 3.)] * 2)
            self.assertEqual(features.shape, (2, 8))
            self.assertGreater(float(torch.linalg.vector_norm(features[0, :4] - features[1, :4])), 1.)
            torch.testing.assert_close(features[0, 4:], features[1, 4:], rtol=0, atol=1e-12)
        tokens = self.tensor([[0., 2.], [0., 2.]])
        inner = [(20., 20.), (40., 20.), (40., 30.), (20., 30.)]
        outer = [(10., 10.), (40., 10.), (40., 40.), (10., 40.)]
        pooled = CellMaskNiche.pool_native_tokens_to_cell_masks(
            tokens, [[55., 0., 0.], [0., 55., 0.]], [[30., 25.]], [(inner, outer)])
        torch.testing.assert_close(pooled[0, :4], self.tensor([1.25, 0.7142857142857143, 200., 900.]).double())

        constant = torch.full_like(tokens, 3.)
        parts = [CellMaskNiche.pool_native_tokens_to_cell_masks(
            constant, [[27.5, 0., offset], [0., 55., 0.]], [[30., 25.]], [(inner, outer)])
                 for offset in (0., 27.5)]
        torch.testing.assert_close(parts[0][0, :2] + parts[1][0, :2], self.tensor([3., 3.]), atol=1e-12, rtol=0)

    def test_fragmentation_preserves_incoming_outgoing_and_blocks_same_origin(self):
        areas = self.tensor([4., 3., 7.]).double()
        states = self.normal(3, 4)
        kernel = self.tensor([[0., .2, .9], [.3, 0., .1], [.2, .4, 0.]]).double()
        src, dst = torch.where(kernel > 0)
        base = CellMaskNiche.exposure(states, areas, (src, dst, kernel[src, dst]))
        origins = self.tensor([0, 1, 2, 0])
        split = self.tensor([1.5, 3., 7., 2.5]).double()
        new = kernel[origins[:, None], origins[None, :]]
        new[0, 3], new[3, 0] = 10000, 10000
        src, dst = torch.where(new > 0)
        full = CellMaskNiche.exposure(states[origins], split, (src, dst, new[src, dst]), origin_id=origins)
        distinct = origins[src] != origins[dst]
        valid_src, valid_dst = src[distinct], dst[distinct]
        filtered = CellMaskNiche.exposure(states[origins], split,
                                         (valid_src, valid_dst, new[valid_src, valid_dst]), origin_id=origins)
        torch.testing.assert_close(full, filtered, atol=0, rtol=0)
        same_origin_self_edges = int((origins[valid_src] == origins[valid_dst]).sum())
        self.assertEqual(same_origin_self_edges, 0)
        merged_mass = torch.zeros_like(states).index_add(0, origins, full * split[:, None])
        fragmentation_max_error = max(float((full - base[origins]).abs().max()),
                                      float((merged_mass - base * areas[:, None]).abs().max()))
        self.assertLessEqual(fragmentation_max_error, 1e-10)
        print(f"\n  {self.device} fragmentation: max error={fragmentation_max_error:.3e}, "
              f"same-origin edges={same_origin_self_edges}", flush=True)

    def test_weighted_orthogonalization_with_rank_deficient_confounders(self):
        n = 200
        areas = self.tensor(self.rng.uniform(.2, 3, n))
        intrinsic = self.normal(n, 6)
        nuisance = torch.cat((intrinsic, intrinsic[:, :1], torch.ones_like(areas[:, None])), dim=1)
        exposure = nuisance @ self.normal(8, 3) + self.normal(n, 3)
        residual = CellMaskNiche.orthogonalize(exposure, nuisance, areas)
        orthogonality = float(torch.linalg.vector_norm(nuisance.T @ (areas[:, None] * residual)))
        print(f"\n  {self.device} nuisance: ||Nᵀ W n||={orthogonality:.3e}", flush=True)
        self.assertLessEqual(orthogonality, 1e-10)
        self.assertGreater(float(torch.linalg.vector_norm(residual)), 1.)
        torch.testing.assert_close(CellMaskNiche.orthogonalize(residual, nuisance, areas), residual,
                                   atol=1e-12, rtol=0)

        dst = torch.arange(n, device=self.device)
        src = dst.roll(1)
        kernel = torch.ones_like(areas) * .25
        compartment = dst % 3
        density = self.normal(n).abs()
        zeros = torch.eye(3, device=self.device, dtype=torch.float64)[compartment]
        degree = kernel * areas[src]
        design = torch.cat((torch.ones_like(areas[:, None]), intrinsic, areas[:, None],
                            density[:, None], degree[:, None], zeros), dim=1)
        niche = CellMaskNiche.encode(intrinsic, areas, (src, dst, kernel),
                                    nuclear_density=density, compartment=compartment)
        self.assertLessEqual(float(torch.linalg.vector_norm(design.T @ (areas[:, None] * niche))), 1e-10)

    def test_rewire_dense_tissue_preserves_physical_buckets_and_directed_degrees(self):
        n = 1000
        coords, _, _ = self.mesh(40, 25)
        points = coords.cpu().numpy()
        # A jittered section with variable density and finite-range paracrine
        # neighbors. Prefer nearby senders when sampling 12 contacts per cell.
        points = points.copy()
        points[:, 0] += 6 * np.sin(points[:, 0] / 21.)
        coords = self.tensor(points)
        distance, candidates = cKDTree(points).query(points, k=21)
        contacts = []
        for distances, senders in zip(distance[:, 1:], candidates[:, 1:]):
            probability = np.exp(-distances / 12.)
            contacts.extend(self.rng.choice(senders, 12, replace=False, p=probability / probability.sum()))
        src = self.tensor(contacts)
        dst = torch.arange(n, device=self.device).repeat_interleave(12)
        original_distances = torch.linalg.vector_norm(coords[src] - coords[dst], dim=1)
        weights = (-original_distances / 24).exp()
        states = self.normal(n, 8)
        areas = self.tensor(self.rng.uniform(20., 70., n))
        boundaries = self.tensor([10., 16., 22., 32., 45.]).double()
        compartment = (coords[:, 0] > 156).long()
        (new_src, new_dst, new_weight), stats = CellMaskNiche.local_constrained_rewire(
            coords, (src, dst, weights), states, areas, distance_bins_um=boundaries,
            decay_length_um=24., compartment=compartment)
        new_distance = torch.linalg.vector_norm(coords[new_src] - coords[new_dst], dim=1)
        self.assertEqual(len(src), 12_000)
        self.assertEqual(len(set(zip(new_src.tolist(), new_dst.tolist()))), len(src))
        self.assertFalse(bool((new_src == new_dst).any()))
        self.assertTrue(torch.equal(dst, new_dst))
        self.assertTrue(torch.equal(compartment[src], compartment[new_src]))
        self.assertTrue(torch.equal(torch.bucketize(original_distances, boundaries),
                                    torch.bucketize(new_distance, boundaries)))
        torch.testing.assert_close(new_weight, (-new_distance / 24).exp(), atol=1e-14, rtol=0)
        print(f"\n  {self.device} rewire: {stats}", flush=True)
        self.assertGreaterEqual(stats["rewire_changed_fraction"], .35)
        self.assertGreaterEqual(stats["delta_exposure_rms"], .25)
        self.assertGreater(stats["acceptance_rate"], .2)
        self.assertEqual(stats["degree_l1_drift"], 0)
        self.assertTrue(torch.equal(torch.bincount(src), torch.bincount(new_src)))

    def test_sender_permutation_respects_origins_and_nuisance_strata(self):
        identity = torch.arange(12, device=self.device)
        origins = torch.cat((identity, identity[:2]))
        area, density, compartment = identity // 6, identity % 2, identity // 6
        shuffled = CellMaskNiche.stratified_sender_permutation(
            origins[:, None], area[origins], density[origins], compartment[origins], origin_id=origins)[:, 0]
        self.assertFalse(torch.equal(shuffled, origins))
        self.assertTrue(torch.equal(shuffled[:2], shuffled[-2:]))
        self.assertTrue(torch.equal(shuffled[:12].sort().values, identity))
        for labels in (area, density, compartment):
            self.assertTrue(torch.equal(labels[shuffled], labels[origins]))

    def test_octave_distinguishes_domain_oracle_from_fine_boundary_prediction(self):
        x, y = self.tensor(np.indices((40, 24))).reshape(2, -1)
        xy = torch.stack((x, y), dim=1).double() * 8
        domains = (x >= 20).long()
        coarse = 4 * (2 * domains - 1).double()
        fine = 3 * ((-1.) ** y) * (x - 19.5).abs().lt(5)
        truth = (coarse + fine + 7)[:, None]
        model = (coarse + .9 * fine + 6.5)[:, None]
        areas = torch.full_like(coarse, 64)
        nodes = torch.arange(len(x), device=self.device)
        horizontal, vertical = nodes[x < 39], nodes[y < 23]
        edges = torch.cat((torch.stack((horizontal, horizontal + 24), dim=1),
                           torch.stack((vertical, vertical + 1), dim=1)))
        # A strong but finite H&E boundary keeps leakage into the fine band
        # small while preserving a connected physical graph.
        evaluator = OctaveScaleEvaluator(xy, areas, 3. * domains[:, None], sigma_opt=.8,
                                        cutoffs_um=(32., 128., 512.), edges=edges, method="chebyshev")
        scores = evaluator.evaluate(model, truth, domains=domains)
        oracle, predicted = scores["domain_oracle"], scores["prediction"]
        oracle_global = float(oracle["global"]["pcc"][0])
        oracle_fine = float(oracle["0-32um"]["pcc"][0])
        model_fine = float(predicted["0-32um"]["pcc"][0])
        print(f"\n  {self.device} Octave: oracle global={oracle_global:.6f}, "
              f"oracle fine={oracle_fine:.6f}, model fine={model_fine:.6f}", flush=True)
        self.assertGreater(oracle_global, .8)
        self.assertLess(abs(oracle_fine), .05)
        self.assertGreater(model_fine, .99)
        self.assertAlmostEqual(float(predicted["0-32um"]["amplitude_ratio"][0]), .9, places=3)
        self.assertAlmostEqual(float(predicted["global_dc"]["bias_mse"][0]), .25, places=12)
        self.assertIn("512+um", predicted)


class TestOperator3CPU(Operator3Contracts, unittest.TestCase):
    device = "cpu"

    def test_100k_mesh_stays_sparse(self):
        nx, ny = 400, 250
        xy = 8 * np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), axis=-1).reshape(-1, 2)
        graph = PhysicalBandOperator(xy, np.full(len(xy), 64.))
        self.assertEqual(graph.method, "chebyshev")
        self.assertLess(graph.L_sym._nnz(), 7 * len(xy))
        signal = torch.from_numpy(np.cos(xy[:, 0] * .03))
        band = graph.apply(signal, (0., 8., 32.))
        self.assertEqual(band.shape, (2, 100_000))
        self.assertTrue(bool(band.isfinite().all()))
        self.assertLess(float((band @ (graph.areas / graph.areas.sum())).abs().max()), 1e-12)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable in this PyTorch runtime")
class TestOperator3CUDA(Operator3Contracts, unittest.TestCase):
    device = "cuda"


if __name__ == "__main__":
    unittest.main()
