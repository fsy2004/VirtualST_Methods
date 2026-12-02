"""Numerical, observation-law and patient-boundary tests for the P0 probe."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.pilots.p5_deft_fission import (
    WithinDesign, cw_gains, deft_readout, fission_moments, full_library_split,
    latent_ratios, latent_scores, native_panel_splits, validate_folds,
)


def pmf(mean, size, n=150):
    p = np.empty(n)
    p[0] = np.exp(-mean) if np.isinf(size) else (1 + mean / size)**-size
    for k in range(1, n):
        a = mean if np.isinf(size) else (size + k - 1) * mean / (size + mean)
        p[k] = p[k - 1] * a / k
    return p


class ProbeTests(unittest.TestCase):
    def test_derivative(self):
        p = np.array([.001, .04, .38, .579])
        phi = np.array([.3, 1., 91., np.inf])
        x = np.array([-2., 1.5, 5., 8., 10.])
        a = deft_readout(x, p, phi)[1]
        h = 1e-4
        fd = (deft_readout(x + h, p, phi)[0] - deft_readout(x - h, p, phi)[0]) / (2 * h)
        self.assertLess(np.max(np.abs(a - fd)), 1e-7)

    def test_discrete_frullani_pgf(self):
        p = np.array([.2, .31, .49])
        phi = np.array([.75, 2.5, np.inf])
        k = np.arange(150)
        denominator = np.maximum(k[:, None, None] + k[None, :, None] + k[None, None, :], 1)
        for depth in (.03, .7, 5.5):
            a, b, c = [pmf(depth * x, z) for x, z in zip(p, phi)]
            joint = a[:, None, None] * b[None, :, None] * c[None, None, :]
            truth = [(joint * np.log1p(1e4 * count / denominator)).sum()
                     for count in (k[:, None, None], k[None, :, None])]
            self.assertLess(np.max(np.abs(deft_readout(np.log(depth), p, phi)[0] - truth)), 1e-7)

    def test_poisson_fission_nonlinear_latent_risk(self):
        # A nonlinear log-CPM estimand, including the independently thinned other channel.
        rate = np.tile([2., 6., 10.], 120_000)
        other = np.full_like(rate, 30.)
        law = np.column_stack((rate, other))
        rng = np.random.default_rng(141)
        left, right = [], []
        for _ in range(5):
            y = rng.poisson(law)
            a, la, b, lb = full_library_split(y[:, :1], y.sum(1), rng)
            self.assertTrue(np.array_equal(a + b, y[:, :1]))
            self.assertTrue(np.array_equal(la + lb, y.sum(1)))
            self.assertLess(abs(np.corrcoef((a[:, 0] - rate / 2), (b[:, 0] - rate / 2))[0, 1]), .007)
            left.append(np.log1p(1e4 * a / np.maximum(la[:, None], 1)))
            right.append(np.log1p(1e4 * b / np.maximum(lb[:, None], 1)))
        truth = np.tile([deft_readout(np.log((q + 30) / 2), [q / (q + 30), 30 / (q + 30)],
                                      [np.inf, np.inf])[0][0] for q in [2., 6., 10.]], 120_000)[:, None]
        prediction = .7 * truth
        moments = latent_scores(prediction, fission_moments(left, right))
        true_risk = np.var(truth - prediction)
        self.assertAlmostEqual(moments['risk'][0], true_risk, delta=.012)
        self.assertAlmostEqual(latent_ratios(moments)['feve'][0], 1 - true_risk / np.var(truth), delta=.008)

    def test_noise_shrinkers_improve_seeded_low_rank_ridge(self):
        scores = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            n, d, g = 240, 45, 35
            coefficient = rng.normal(size=(d, 2)) @ rng.normal(size=(2, g)) * .095
            x = rng.normal(size=(n + 300, d)).astype(np.float32)
            y = x @ coefficient
            fit = WithinDesign([x[:n]], [y[:n] + rng.normal(size=(n, g)) * 2.5])
            noise = np.full(g, 2.5**2)
            ridge = x[n:] @ fit.ridge(.12)
            enc, dec, gain, _ = fit.gd(noise)
            rrr = ((ridge @ enc) * gain) @ dec
            enc, dec, c2 = fit.cw(.12)
            cw = ((ridge @ enc) * cw_gains(c2, .25)) @ dec
            scores.append([np.mean((p - y[n:])**2) for p in (ridge, rrr, cw)])
        errors = np.array(scores)
        self.assertTrue(np.all(errors[:, 1:] < .92 * errors[:, :1]), errors)

    def test_patient_splits(self):
        donors = ('a', 'b', 'c', 'd')
        folds = [(('a', 'b'), ('c', 'd')), (('c', 'd'), ('a', 'b'))]
        inner = [[(('a',), ('b',)), (('b',), ('a',))], [(('c',), ('d',)), (('d',), ('c',))]]
        validate_folds(folds, donors, inner)
        with self.assertRaisesRegex(ValueError, 'leakage'):
            validate_folds(folds, donors, [[(('a', 'c'), ('b',)), (('b',), ('a',))], inner[1]])
        with self.assertRaisesRegex(ValueError, 'leakage'):
            validate_folds([(('a', 'b', 'c'), ('c', 'd')), folds[1]], donors, inner)

    def test_native_thinning_is_invariant_to_panel(self):
        y = np.array([[0, 1, 3], [5, 4, 2], [0, 0, 0]], dtype=np.uint32)
        for full, reduced in zip(native_panel_splits(y, [0, 1, 2], [41, 42]),
                                 native_panel_splits(y, [2, 0], [41, 42])):
            for side in (0, 2):
                np.testing.assert_array_equal(full[side][:, [2, 0]], reduced[side])
                np.testing.assert_array_equal(full[side + 1], reduced[side + 1])


if __name__ == '__main__':
    unittest.main()
