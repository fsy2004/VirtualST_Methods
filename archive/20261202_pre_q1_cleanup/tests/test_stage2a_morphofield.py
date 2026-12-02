"""CUDA PDE, calibration, and real-data fold contracts for Stage 2A."""
import inspect
import json
import os
import sys
import unittest
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.baselines.models import grouped_folds, import_cuda
from virtualst.baselines.strong import LinearHead, SlideRidge
from virtualst.data.loaders import ROOT, load_stnet, read_json
from virtualst.models.morphofield import MorphoField, SpatialContrast, allocation, conditional_loss
from virtualst.models.paracrine_pde import Graph, solve

torch = import_cuda()
torch.use_deterministic_algorithms(True)


def tensor(x):
    return torch.tensor(x, device="cuda", dtype=torch.float64)


class Stage2AContracts(unittest.TestCase):
    def setUp(self):
        self.edges = torch.tensor([[0, 1, 2], [1, 2, 3]], device="cuda")
        self.source = tensor([[3.], [0.], [0.], [0.]])
        self.receptor = tensor([[.2], [.2], [.2], [2.]])
        self.weights = tensor([[.2], [.2], [.2]])

    def test_pde_nonnegativity_convergence_and_gradient(self):
        source = self.source.requires_grad_()
        weights = self.weights.requires_grad_()
        for no_sink in (False, True):
            field, occupied, residual = solve(source, self.receptor, self.edges, weights,
                                              no_sink=no_sink, diagnostics=True)
            self.assertGreaterEqual(field.min().item(), 0)
            self.assertGreaterEqual(occupied.min().item(), 0)
            self.assertLess(residual.max().item(), 1e-4)
            grad = torch.autograd.grad(occupied.sum(), (source, weights))
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grad))
            reversed_field, _, _ = solve(source, self.receptor, self.edges.flip(0), weights,
                                         no_sink=no_sink)
            torch.testing.assert_close(field, reversed_field)

    def test_barrier_cuts_cross_edge_transport(self):
        _, opened, _ = solve(self.source, self.receptor, self.edges, self.weights)
        closed = self.weights.clone()
        closed[1] = 0
        field, blocked, _ = solve(self.source, self.receptor, self.edges, closed)
        self.assertGreater(opened[-1].item(), 0)
        self.assertEqual(field[2:].abs().max().item(), 0)
        self.assertEqual(blocked[2:].abs().max().item(), 0)

    def test_intermediate_receptor_sink_lowers_distal_occupation(self):
        high = self.receptor.clone()
        high[1] = 3.
        for no_sink in (False, True):
            _, low_occ, _ = solve(self.source, self.receptor, self.edges, self.weights, no_sink=no_sink)
            _, high_occ, _ = solve(self.source, high, self.edges, self.weights, no_sink=no_sink)
            if no_sink:
                self.assertEqual(high_occ[-1].item(), low_occ[-1].item())
            else:
                self.assertLess(high_occ[-1].item(), low_occ[-1].item())

    def test_conditional_allocation_scale_invariance_given_exposure_and_reliability(self):
        counts = tensor([[0., 7., 0.], [3., 1., 0.], [9., 0., 0.]])
        delta = tensor([[.2, 1., .3], [.9, -.8, 0.], [-.1, -.7, 0.]]).requires_grad_()
        offset = tensor([1., 9., 2.]).log()
        p, w = allocation(counts)
        loss = conditional_loss(delta, offset, p, w)
        scaled_p, scaled_w = allocation(counts * tensor([1e-100, 1000., 1.7]))
        scaled_loss = conditional_loss(delta, offset, scaled_p, w)
        torch.testing.assert_close(loss, scaled_loss, rtol=0, atol=1e-14)
        torch.testing.assert_close(torch.autograd.grad(loss, delta)[0],
                                   torch.autograd.grad(scaled_loss, delta)[0], rtol=0, atol=1e-14)
        reweighted = conditional_loss(delta, offset, scaled_p, scaled_w)
        self.assertGreater(abs(loss.item() - reweighted.item()), .01)
        torch.testing.assert_close(loss, conditional_loss(delta + tensor([10., -5., 13.]), offset, p, w))

    def test_allocation_preserves_integer_training_behavior(self):
        counts = tensor([[0., 7., 0.], [3., 1., 0.], [9., 0., 0.]]).float()
        p, w = allocation(counts)
        totals = counts.sum(dim=0)
        self.assertTrue(torch.equal(p, counts / totals.clamp_min(1e-30)))
        self.assertTrue(torch.equal(w, totals / (totals + 10)))

    def test_real_slide_histology_only_predict_and_raw_mean_calibration(self):
        s, = load_stnet(sections=("BC23209_C1",))
        args = s.embeddings, s.xy
        width, genes = args[0].shape[1], 3
        baseline = LinearHead("slide", np.zeros((2 * width, 3 * genes)), np.arange(1., 10.))
        depth = LinearHead("depth_spatial", np.ones((width, 1)), np.array([8.]))
        for mode in ("full", "isotropic", "no_sink", "context"):
            spatial = SpatialContrast(width, genes, mode).cuda().eval()
            instance = MorphoField(spatial, baseline, depth, np.ones(genes),
                                   np.ones(genes), np.full(genes, .1))
            self.assertEqual(tuple(inspect.signature(instance.predict).parameters), ("embeddings", "xy"))
            with self.assertRaises(TypeError):
                instance.predict(*args, library_size=s.library)
            pred = instance.predict(*args)
            for values in pred.values():
                self.assertEqual(values.shape, (len(args[0]), genes))
                self.assertTrue(np.isfinite(values).all())
            self.assertGreaterEqual(pred["raw"].min(), 0)
            np.testing.assert_allclose(pred["raw"].mean(axis=0), [7., 8., 9.], atol=1e-9)
            np.testing.assert_allclose(pred["log1p_cpm"].mean(axis=0), [1., 2., 3.], atol=1e-6)
        graph = Graph.from_xy(s.xy, "cuda")
        edges = {tuple(e) for e in graph.edges.T.tolist()}
        self.assertTrue(all(i < j for i, j in edges))
        self.assertTrue(all(tuple(sorted((i, j))) in edges for i, ns in enumerate(graph.near.tolist())
                            for j in ns))

    def test_folds_match_stage1_and_exclude_held_out_patients(self):
        stage1 = json.loads((ROOT / "results/stage1_audit_and_baselines.json").read_text(encoding="utf-8"))
        spec = read_json(ROOT / "DATA_MANIFEST.json")["datasets"]["STNet"]
        patients = [read_json(p)["patient"] for p in (ROOT / spec["counts_dir"]).glob("*/counts.json")]
        for cohort, groups, n in (("STNet", patients, 5),
                                   ("HER2ST", list(stage1["audit"]["HER2ST"]["patients"]), 8)):
            seen = []
            for f, (train, test) in enumerate(grouped_folds(groups, n, 42), 1):
                original = stage1[cohort]["folds"][f - 1]
                self.assertEqual(list(test), original["test_patients"])
                self.assertEqual(list(train), original["train_patients"])
                self.assertFalse(set(train).intersection(test))
                seen.extend(test)
                inner = grouped_folds(train, 3, 42 + f)
                self.assertEqual([[list(a), list(b)] for a, b in inner], original["inner_patient_folds"])
                for a, b in inner:
                    self.assertFalse(set(a).intersection(b))
                    self.assertEqual(set(train), set(a).union(b))
            self.assertEqual(sorted(seen), sorted(set(groups)))

    def test_slide_ridge_equal_patient_weight(self):
        x = np.array([[1., 0.], [3., 1.], [5., 2.], [9., 3.]])
        y = np.array([[3.], [4.], [2.], [8.]])
        patients = ["a", "a", "a", "b"]
        ridge = SlideRidge(x, patients, torch)
        _, coef, bias = next(ridge.path(y, (1.,)))
        self.assertAlmostEqual(ridge.weight[:3].sum(), ridge.weight[3])
        z = (x - ridge.mean) / ridge.scale
        wz = ridge.weight[:, None] * z
        expected = np.linalg.solve(z.T @ wz + np.eye(2), wz.T @ y)
        np.testing.assert_allclose(coef, expected / ridge.scale[:, None], atol=1e-7)
        np.testing.assert_allclose(ridge.weight @ (x @ coef + bias), ridge.weight @ y, atol=1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
