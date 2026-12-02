"""Numerical and patient-boundary contracts for the P8 pilot."""

import os
import pickle
import py_compile
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/13_pilot_p8_bare_sana.py'
WORK = ROOT / 'work/tmp'

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from virtualst.pilots import p8_bare_sana as p8


class P8Tests(unittest.TestCase):
    def test_nested_bare_beats_linear_and_fixed_additive(self):
        rng = np.random.default_rng(4201)
        patient = np.repeat(np.arange(18), 120)
        slide = np.repeat(np.arange(36), 60)
        x = rng.normal(size=(len(slide), 32))
        x[:, 0] *= 3
        slope = 1 + .20 * rng.normal(size=18)
        saturation = np.clip(x[:, 0], -2, 2)
        y = (4 * slope[patient] * saturation + .5 * x[:, 1] +
             rng.normal(scale=.2, size=len(slide)))[:, None]
        for s in np.unique(slide):
            y[slide == s] = p8.center(y[slide == s])
        loss = {}
        for name, kind, rank, search in (
            ('linear', 'linear', 0, False), ('weak', 'additive', 0, False),
            ('full', 'additive', 8, True), ('compact', 'compact', 4, True),
        ):
            grid = (.01, .1, 1., 10., 100.) if search else (.1,)
            cv = {a: [] for a in grid}
            for valid in (np.arange(0, 3), np.arange(3, 6), np.arange(6, 9)):
                t = (patient < 12) & ~np.isin(patient, valid)
                v = np.isin(patient, valid)
                p8.patient_split(patient, np.flatnonzero(t), np.flatnonzero(v))
                models = p8.fit_readouts(x[t], y[t], patient[t], slide[t], kind, (rank,), grid)
                for a in grid:
                    cv[a].extend(p8.patient_mse(y[v], models[rank, a].predict(x[v], slide[v]),
                                               patient[v]).values())
            a = min(grid, key=lambda value: np.mean(cv[value]))
            t, v = patient < 12, patient >= 12
            fitted = p8.fit_readouts(x[t], y[t], patient[t], slide[t], kind, (rank,), (a,))[rank, a]
            loss[name] = np.mean(list(p8.patient_mse(y[v], fitted.predict(x[v], slide[v]),
                                                   patient[v]).values()))
            if kind == 'compact':
                self.assertEqual(fitted.beta.shape, (256, 1))
        for name in ('full', 'compact'):
            for ref in ('linear', 'weak'):
                self.assertLess(loss[name], loss[ref], loss)

    def test_blockwise_float64_cg_matches_exact_ridge(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(2190, 52))
        y = rng.normal(size=(len(x), 3))
        y[:, -1] = 0
        w = np.full(len(x), 1 / len(x))
        grid = (.01, 1., 100.)
        expected = p8.ridge_path(x, y, w, grid)
        calculated = p8.ridge_path(x, y, w, grid, iterative=True)
        for a in grid:
            np.testing.assert_allclose(calculated[a], expected[a], atol=2e-9, rtol=2e-8)

    def test_procrustes_recovers_rotation_and_slope_transfer(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(6, 4))
        rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        source = x @ rotation
        for eta in p8.ETAS:
            recovered = p8.procrustes(source, x, eta)
            self.assertLess(np.linalg.norm(recovered.T @ recovered - np.eye(4)), 1e-12)
        np.testing.assert_allclose(recovered, rotation.T, atol=1e-12)
        z, beta = rng.normal(size=(100, 4)), rng.normal(size=(4, 2))
        self.assertGreater(np.linalg.norm(z @ rotation @ beta - z @ beta), 1.)
        np.testing.assert_allclose(z @ rotation @ recovered @ beta, z @ beta, atol=1e-12)
        degenerate = p8.procrustes(np.pad(source, ((0, 0), (0, 28))),
                                   np.pad(x, ((0, 0), (0, 28))), 1.)
        np.testing.assert_allclose(degenerate[4:, 4:], np.eye(28), atol=1e-12)

    def test_beer_lambert_and_stain_null(self):
        rng = np.random.default_rng(125)
        rgb = rng.integers(0, 256, size=(8, 11, 3))
        np.testing.assert_allclose(p8.od_to_rgb(p8.rgb_to_od(rgb)), rgb, atol=1e-6)
        self.assertEqual(len(list(p8.stain_perturbations(rgb))), 4)
        d = .03
        raw = rng.normal(size=(30, 4, 8))
        jac = p8.central_difference(2 + d * raw, 2 - d * raw, d)
        np.testing.assert_allclose(jac, raw, atol=1e-14)
        basis = p8.stain_axes(jac, 4)
        complement = p8.null_coordinates(basis)
        self.assertLess(np.linalg.norm(basis.T @ basis - np.eye(4)), 1e-12)
        self.assertLess(np.linalg.norm(basis.T @ complement), 1e-12)
        beta = rng.normal(size=(9, 4, 3))
        result = p8.stain_energy(basis @ beta, basis)
        self.assertAlmostEqual(result['fraction'], 1.)
        self.assertEqual(result['expected'], .5)
        self.assertLess(result['p'], .05)

    def test_factorial_nesting_rejects_partial_patients_and_held_rows(self):
        p = np.repeat(np.arange(15), 2)
        for v in np.array_split(np.arange(10), 5):
            t = np.flatnonzero((p < 10) & ~np.isin(p, v))
            test = np.flatnonzero(np.isin(p, v))
            for name in list(p8.CELLS)[:4]:
                with self.subTest(name=name, patients=v):
                    p8.patient_split(p, t, test)
                    with self.assertRaises(ValueError):
                        p8.patient_split(p, np.r_[t, test[0]], test)
                    with self.assertRaises(ValueError):
                        p8.patient_split(p, (t[1:]), test)
                    held_outer = np.flatnonzero(p >= 10)
                    with self.assertRaises(ValueError):
                        p8.patient_split(p, np.r_[t, held_outer], np.r_[test, held_outer])
        self.assertEqual(len(p8.sister_pairs(p, np.arange(len(p)))), len(p))

    def test_full_fold_contract_and_stain_null_readout(self):
        runner = runpy.run_path(str(SCRIPT))
        p7, p5 = runner['P7'], runner['P5']
        rng = np.random.default_rng(4205)
        genes = [f'g{i}' for i in range(10)]
        n = 24
        train, test, ext = list(range(16)), list(range(16, 20)), list(range(20, 24))
        slides, jacobian = [], {}
        with TemporaryDirectory(prefix='p8_fold_test_', dir=WORK) as tmp:
            scratch = Path(tmp)
            for i in train + test + ext:
                x = rng.normal(size=(n, 40)).astype(np.float32)
                y = (x[:, :len(genes)] + .3 * rng.normal(size=(n, len(genes)))).astype(np.float32)
                name = f'S{i}' if i < ext[0] else runner['EXTERNAL'][i - ext[0]]
                slides.append(p5.Slide(name, f'P{i//2}' if i < ext[0] else f'EXT{i}',
                                      tuple(genes), None, x, rng.normal(size=(n, 2)),
                                      np.arange(n), None, {}))
                if i < ext[0]:
                    h = (y + .2 * rng.normal(size=(5, 2, *y.shape))).astype(np.float32)
                    assay = (dict(zip(genes, range(len(genes)))), np.zeros_like(y), y, h,
                             np.zeros((2, len(genes))), np.zeros((2, len(genes))), np.zeros(len(genes)))
                    with (scratch / f'assay_{i}.pkl').open('wb') as f:
                        pickle.dump(assay, f)
                    jacobian[i] = rng.normal(size=(5, 4, 40)).astype(np.float32)
            for name, value in (('slides', slides), ('stain', jacobian)):
                with (scratch / f'{name}.pkl').open('wb') as f:
                    pickle.dump(value, f)
            donors = [slides[i].patient for i in train]
            ids = lambda p: [i for i in train if slides[i].patient in p]
            fold = dict(fold=1, train=train, test=test, genes=genes, cgl=(8, 10),
                        slide_alpha=1000, spatial_alpha=10, matched=(8, 10),
                        inner=[(ids(a), ids(b), genes) for a, b in p5.patient_folds(donors, 3, 43)],
                        ensemble=[(ids(a), ids(b)) for a, b in p5.patient_folds(donors, 5, 43)])
            fields = {k: rng.normal(size=(len(slides) * n, width)).astype(np.float32)
                      for k, width in (('moments', 128), ('projected_mean', 64),
                                       ('quantile', 320), ('grid', 1))}
            for name, t, q, _, uses_probe in p7.partitions(fold, ext):
                rows = (len(t) + len(q)) * n
                fields[f'f1_{name}_hist'] = rng.integers(0, 10, (rows, 64), dtype=np.uint8)
                if uses_probe:
                    fields[f'f1_{name}_rff'] = rng.normal(size=(rows, 48)).astype(np.float32)
            p7.CACHE = scratch / 'compact.npz'
            np.savez(p7.CACHE, **fields)
            result = runner['worker'](scratch, fold, True)
        self.assertTrue(set(p8.CELLS) <= result['rows'].keys())
        self.assertEqual(len(result['ensemble']), 5)
        held = {slides[i].patient for i in test}
        for row in result['ensemble']:
            self.assertTrue(held.isdisjoint(row['train']))
            self.assertTrue(set(row['train']).isdisjoint(row['omitted']))
        self.assertEqual(len(result['pairs']), 4)
        self.assertEqual(set(result['external']), set(ext))
        self.assertIn(runner['STAIN_NULL'], result['external'][ext[0]])
        self.assertEqual(result['stain']['energy']['32D_d4']['expected'], .125)

    def test_pycompile_and_dry_run(self):
        with TemporaryDirectory(prefix='p8_compile_', dir=WORK) as tmp:
            for path in (SCRIPT, Path(p8.__file__), Path(__file__)):
                py_compile.compile(path, cfile=str(Path(tmp) / (path.stem + '.pyc')), doraise=True)
        run = subprocess.run([sys.executable, '-B', str(SCRIPT), '--dry-run'], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('30,187+1,129 H&E spots', run.stdout)
        self.assertIn('spawn workers=5', run.stdout)


if __name__ == '__main__':
    unittest.main()
