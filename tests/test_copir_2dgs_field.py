"""CPU regression tests for aperture integration and the Job 4 entry point."""
import itertools
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from shapely.geometry import box
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtualst.models.copir_2dgs_field import (
    AnisotropicTissueGaussianField, assay_fraction, grouped_conditional_odds_loss,
    log_cp10k, metacell_dictionary, wald_consistency_loss,
)
from virtualst.models.copir_apertures import disjoint_union, disk, polygon, square


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


def make_field(*, residual=False):
    torch.manual_seed(42)
    dictionary = torch.tensor([[.4, .6, .1], [.9, .1, .3]], dtype=torch.float64)
    basis = [[1., -1., 0.]] if residual else None
    model = AnisotropicTissueGaussianField((4, 6), dictionary, [True, True, False],
                                          width=12, seen_residual_basis=basis)
    center = torch.tensor([[-4., -2.], [1., 3.], [4., -1.], [6., 3.]], dtype=torch.float64)
    views = (torch.randn(4, 4), torch.randn(4, 6))
    area = torch.tensor([1.1, .9, 2.1, 1.6], dtype=torch.float64)
    tangent = torch.tensor([-.3, .3, .9, 1.1])
    return model, views, center, area, tangent


class FieldTests(unittest.TestCase):
    def test_linear_mass_conservation_disk_square_and_polygon(self):
        model, views, xy, area, tangent = make_field()
        atoms = model(views, xy, area, tangent=tangent)
        # Physical partitions of the actual disk keep the curved edges exact.
        whole_disk = disk([0, 0], 55.)
        disk_halves = [disk([0, 0], 55., tissue=box(left, -30, right, 30))
                       for left, right in ((-30, 0), (0, 30))]
        square_parts = [square([x, y], 8.) for y, x in itertools.product((-4., 4.), repeat=2)]
        cell = polygon([[-6, -4], [10, -3], [9, 10], [-6, 9]])
        cell_left = polygon([[-6, -4], [2, -3.5], [1.5, 9.5], [-6, 9]])
        cell_right = polygon([[2, -3.5], [10, -3], [9, 10], [1.5, 9.5]])
        cases = [(whole_disk, disk_halves), (square([0, 0], 16.), square_parts),
                 (cell, [cell_left, cell_right])]
        for parent, children in cases:
            all_mass = model.integrate(atoms, [parent, disjoint_union(children), *children])
            self.assertTrue((all_mass > 0).all())
            torch.testing.assert_close(all_mass[0], all_mass[1], rtol=0, atol=1e-12)
            torch.testing.assert_close(all_mass[0], all_mass[2:].sum(0), rtol=0, atol=1e-12)
        # A large enclosing capture recovers the normalized atom inventory.
        all_mass = model.integrate(atoms, [square([0, 0], 600.)])[0]
        torch.testing.assert_close(all_mass[:2].sum(), area.sum(), rtol=0, atol=1e-12)

    def test_exact_grouped_probability_and_multiplicative_invariance(self):
        counts = np.array([[1, 1], [2, 2], [1, 2], [1, 4]])
        groups = [0, 0, 1, 1]
        mean = torch.tensor([[.2, 1], [3., 1], [.7, 1], [2.7, 1]], dtype=torch.float64)
        r = counts.sum(1)
        support = itertools.product(*(range(int(n) + 1) for n in r))
        numerator = denominator = 0.
        for table in support:
            if sum(table) == counts[:, 0].sum():
                weight = np.prod([comb(int(n), k) * float(o)**k for n, k, o in zip(r, table, mean[:, 0])])
                denominator += weight
                if sum(table[:2]) == counts[:2, 0].sum():
                    numerator += weight
        nll = grouped_conditional_odds_loss(mean, counts, groups)
        self.assertAlmostEqual(float(nll.exp().reciprocal()), numerator / denominator, places=14)
        self.assertAlmostEqual(numerator / denominator, .2785488791341536, places=14)
        depth = mean.new_tensor([.01, 31., .3, 2500.])[:, None]
        efficiency = mean.new_tensor([37., .091])[None, :]
        for obs, model in ((counts, mean), (counts[:, ::-1].copy(), mean.flip(1))):
            baseline = grouped_conditional_odds_loss(model, obs, groups)
            transformed = grouped_conditional_odds_loss(model * depth * efficiency, obs, groups)
            self.assertLess(float((baseline - transformed).abs()), 1e-12)
            self.assertLess(float((baseline - nll).abs()), 1e-12)
        self.assertEqual(float(grouped_conditional_odds_loss(mean, counts, [0] * 4)), 0.)

    def test_gradients_through_geometry_wald_and_residual(self):
        model, views, xy, area, tangent = make_field(residual=True)
        local = tuple(x.requires_grad_() for x in views)
        context = tuple(torch.zeros_like(x) for x in views)
        atoms = model(local, xy, area, tangent=tangent, coarse_views=context)
        apertures = [square([x, y], 8.) for x, y in itertools.product((-4, 4), repeat=2)]
        mass = model.integrate(atoms, apertures, max_pair_nodes=40, recompute=True)
        torch.testing.assert_close(atoms.residual.sum(1), torch.zeros(4, dtype=torch.float64))
        e3 = model.read_e3(atoms, apertures, [2])
        torch.testing.assert_close(e3[:, 0], mass[:, 2], rtol=0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "outside"):
            model.read_e3(atoms, apertures, [0])
        counts = [[1, 3], [4, 0], [0, 3], [2, 1]]
        nll = grouped_conditional_odds_loss(mass[:, :2], counts, [0, 0, 1, 1])
        fractions = assay_fraction(mass[:, :2])
        desired = fractions.new_tensor([[.1, .9], [.9, .1]])
        wald = wald_consistency_loss(fractions, torch.tensor([0, 0, 1, 1]), torch.tensor([8, 8]),
                                     fractions.new_ones(4), desired, fractions.new_ones(2))
        self.assertGreater(float(wald), 0.)
        loss = nll + wald + log_cp10k(mass[:, :2]).square().mean()
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(model.geometry.weight.grad.norm().item(), 0.)
        self.assertGreater(model.detail.weight.grad.norm().item(), 0.)
        for view in local:
            self.assertTrue(torch.isfinite(view.grad).all())

    def test_donor_balanced_atlas_normalizes_only_seen(self):
        raw = np.array([[9, 1, 99], [900, 100, 1], [1, 9, 5], [4, 6, 100]])
        model, labels = metacell_dictionary(raw, ["x", "x", "y", "x"], ["A", "A", "A", "B"],
                                            [True, True, False], min_cells=1)
        self.assertEqual(labels, ("A", "B"))
        expected = torch.tensor([[.5, .5, .5 * (100 / 1010 + .5)], [.4, .6, 10.]],
                                dtype=torch.float64)
        torch.testing.assert_close(model, expected, rtol=0, atol=1e-14)

    def test_runner_synthetic_cpu_smoke(self):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with TemporaryDirectory(prefix="job4-test-", dir=ROOT / "work" / "tmp") as temp:
            path = Path(temp) / "server_job4_copir_field"
            checkpoint = Path(temp) / "frozen.pt"
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts" / "28_server_job4_copir_field.py"),
                 "--dry-run-synthetic", "--out", str(path), "--checkpoint", str(checkpoint)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual((report["status"], report["mode"], report["device"]),
                             ("complete", "synthetic_cpu_smoke", "cpu"))
            self.assertFalse(set(report["fit_donors"]) & set(report["held_donors"]))
            self.assertGreater(report["trace"][0]["events"], 0)
            self.assertTrue(np.isfinite(report["trace"][0]["loss"]))
            self.assertIn("mse", report["measurements"][0])
            self.assertIn("Assumptions & Choices", path.with_suffix(".md").read_text(encoding="utf-8"))
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(saved["fit_donors"], report["fit_donors"])
            self.assertEqual(saved["seen"].count(False), 2)
            self.assertTrue(all(torch.isfinite(t).all() for t in saved["state"].values()))


if __name__ == "__main__":
    unittest.main()
