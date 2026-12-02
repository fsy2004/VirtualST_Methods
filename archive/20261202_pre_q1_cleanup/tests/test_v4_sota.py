"""Round 1 data, cross-fit, and metric identities."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from virtualst.baselines.v4_ridge import crossfit_groups
from virtualst.data.loaders import read_json
from virtualst.data.v4_inputs import area_weights, geometry_inputs
from virtualst.eval.v4_metrics import graph_ssim, moran_i, physical_edges, slide_metrics
from virtualst.losses.v4_multi_metric import native_halves, v4_multi_metric_loss
from virtualst.models.v4_sota_arch import zero_mean_refine
from virtualst.models.v4_training import patient_splits, ridge_oof, validation_risk


class V4ShowdownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.blas = threadpool_limits(limits=2)

    @classmethod
    def tearDownClass(cls):
        cls.blas.restore_original_limits()

    def test_outer_real_inventory_and_disjoint_patient_folds(self):
        sets = read_json(ROOT / 'DATA_MANIFEST.json')['datasets']
        directory = ROOT / sets['STNet']['counts_dir']
        slides = [SimpleNamespace(name=p.parent.name, **read_json(p))
                  for p in sorted(directory.glob('*/counts.json'))]
        self.assertEqual((len(slides), sum(s.shape[0] for s in slides)), (67, 30187))
        self.assertEqual(len({s.patient for s in slides}), 23)
        held_donors = Counter()
        for fit, validation, held in patient_splits(slides, 42):
            a, b, c = (set(s.patient for s in group) for group in (fit, validation, held))
            self.assertEqual((len(b), len(a | b | c)), (3, 23))
            self.assertFalse(a & b or b & c or a & c)
            held_donors.update(c)
        self.assertEqual(set(held_donors.values()), {1})

    def test_cross_fit_anchor_does_not_read_recipient_outcomes_or_fit_moments(self):
        rng = np.random.default_rng(26)
        slides = [SimpleNamespace(name=f's{i}', patient=f'p{i}',
                                  xy=rng.normal(size=(12, 2)),
                                  embeddings=rng.normal(size=(12, 36)).astype('float32')) for i in range(9)]
        train, val = slides[:6], slides[6:]
        own = next(crossfit_groups(train, 11))[1]
        pool = {s.name: rng.normal(size=(12, 16, 36)).astype('float16') for s in slides}
        stats = {s.patient: (torch.zeros(36), torch.diag(torch.arange(1, 37.).float())) for s in slides}
        targets = {s.name: (torch.as_tensor(rng.normal(size=(12, 4))).float(),) for s in slides}
        geom = geometry_inputs(slides, 'cpu')
        orig, parents = ridge_oof(train, val, targets, pool, stats, geom, 11)
        for s in own:
            targets[s.name] = (100 * targets[s.name][0],)
            stats[s.patient] = (torch.ones(36) * 100, torch.eye(36) * 1e6)
        changed, other = ridge_oof(train, val, targets, pool, stats, geom, 11)
        self.assertEqual(parents[0], other[0])
        self.assertEqual(set(orig), {s.name for s in train})
        for pair in parents:
            self.assertFalse(set(pair['held']) & (set(pair['fit']) | set(pair['validation'])))
        for s in own:
            torch.testing.assert_close(orig[s.name], changed[s.name], rtol=0, atol=0)

    def test_finite_loss_gradient_and_anchor_conservation(self):
        rng = torch.Generator().manual_seed(42)
        anchor = torch.randn(8, 5, generator=rng)
        delta = torch.randn(8, 5, generator=rng, requires_grad=True)
        target = torch.randn(8, 5, generator=rng)
        target[:, -1] = 0
        pred = zero_mean_refine(anchor, delta, .7)
        torch.testing.assert_close(pred.mean(0), anchor.mean(0), atol=1e-7, rtol=0)
        edges = torch.stack((torch.arange(8), torch.arange(8).roll(1)), -1)
        loss = v4_multi_metric_loss(pred, target, target.mean(0), edges, torch.ones(8, 5))
        loss.backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertGreater(delta.grad.abs().sum(), 0)
        torch.testing.assert_close(zero_mean_refine(anchor, delta, 0.), anchor)

    def test_spatial_and_residual_metric_identities(self):
        neighbors = np.array([[1], [0], [3], [2]])
        truth = np.array([[1., 3, 0], [1., 3, 0], [0., 0, 4], [0., 0, 6]])
        graph = physical_edges(neighbors, truth)
        train_mean, scales = np.array([.4, .5, 2]), np.ones(3)
        np.testing.assert_allclose(graph_ssim(truth, truth, graph.windows, scales), 1)
        np.testing.assert_allclose(moran_i(truth[:, :2], graph.edges), [1, 1])
        np.testing.assert_allclose(moran_i(12 * truth + 4, graph.edges), moran_i(truth, graph.edges))
        metrics, _ = slide_metrics(truth, truth, graph, train_mean, scales, np.ones(3, dtype=bool))
        self.assertAlmostEqual(metrics['residual_spot_pcc'], 1)
        self.assertEqual(metrics['moran_abs_err'], 0)
        estimates = np.broadcast_to(train_mean, truth.shape)
        metrics, _ = slide_metrics(estimates, truth, graph, train_mean, scales, np.ones(3, dtype=bool))
        self.assertEqual(metrics['residual_spot_pcc'], 0)
        self.assertAlmostEqual(metrics['total_mse'], metrics['within_mse'] + metrics['bias_mse'])
        pred = -truth
        metrics, _ = slide_metrics(pred, truth, graph, train_mean, scales, np.ones(3, dtype=bool))
        self.assertEqual(metrics['signed_edge_r'], -1)

    def test_molecular_partition_and_area_pool(self):
        count, depth = torch.tensor([[0., 3., 15.], [3., 1., 0.]]), torch.tensor([22., 16.])
        a, la, b, lb = native_halves(count, depth, np.random.default_rng(21))
        torch.testing.assert_close(a + b, count)
        torch.testing.assert_close(la + lb, depth)
        self.assertTrue(((la >= a.sum(1)) & (lb >= b.sum(1))).all())
        weight = area_weights('cpu')
        self.assertEqual(weight.shape, (16, 196))
        torch.testing.assert_close(weight.sum(1), torch.ones(16))

    def test_validation_risk_batches_alphas_with_missing_genes(self):
        rng = torch.Generator().manual_seed(18)
        truth = torch.randn(12, 5, generator=rng)
        mask = torch.tensor([True, True, False, True, True])
        edges = torch.stack((torch.arange(12), torch.arange(12).roll(1)), 1)
        forecasts = torch.stack((truth, torch.zeros_like(truth)))[:, :, mask]
        risk = validation_risk(forecasts, truth[:, mask], torch.zeros(4), edges)
        self.assertEqual(risk.shape, (2,))
        torch.testing.assert_close(risk[0], torch.tensor(0.), atol=1e-6, rtol=0)
        self.assertGreater(risk[1], 0)


if __name__ == '__main__':
    unittest.main()
