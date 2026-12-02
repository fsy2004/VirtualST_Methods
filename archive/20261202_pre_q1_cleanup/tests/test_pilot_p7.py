"""P7 mathematical identities and patient-boundary tests."""

import os
from pathlib import Path
import pickle
import py_compile
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / '12_pilot_p7_slope_shift.py'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from virtualst.pilots import p7_slope_shift as P7
from virtualst.data.loaders import Slide

SCRATCH = ROOT / 'work/tmp'


class TestFissionIdentities(unittest.TestCase):
    def test_amplitude_direction_identity(self):
        rng = np.random.default_rng(4201)
        signal = rng.uniform(.1, 10, (23, 8))
        variance = signal * rng.uniform(0, 4, signal.shape)
        covariance = rng.uniform(-.9, .9, signal.shape) * np.sqrt(signal * variance)
        result = P7.amplitude(signal, variance, covariance)
        assert_allclose(result['feve'], result['direction_ceiling'] - result['amplitude_loss'],
                        atol=1e-12, rtol=0)
        self.assertTrue(np.any(result['amplitude_mismatch']))
        self.assertTrue(np.any(result['direction_mismatch']))
        degenerate = P7.amplitude(np.array([1., -1.]), np.zeros(2), np.zeros(2))
        assert_allclose(degenerate['feve'], [0, np.nan])
        self.assertTrue(np.isnan(degenerate['alpha']).all())

    def test_astra_projection_identity_and_patient_terms(self):
        rng = np.random.default_rng(1729)
        n = 96
        x = rng.normal(size=(n, 8))
        reference = rng.normal(size=(8, 8))
        a, b, h = (rng.normal(size=(n, 5, 8)) + (x @ reference)[:, None, :] for _ in range(3))
        labels = np.repeat(np.array(['A', 'B', 'C', 'D']), 24)
        weights = rng.uniform(.2, 2, n)
        result = P7.projection_decomposition(x, a, b, h, weights, labels, reference)
        for observed, algebra in (
            (result['q'] - result['actual'], result['mismatch'] - result['outside']),
            (result['q'], result['patient_terms'].sum(axis=(0, 1))),
            (result['q'], result['diagonal'] + result['cross']),
            (result['q'], result['parallel'] + result['orthogonal']),
        ):
            assert_allclose(observed, algebra, atol=1e-12, rtol=0)
        for p, observed in zip(result['patients'], result['leave_one_out']):
            keep = labels != p
            refit = P7.projection_decomposition(x[keep], a[keep], b[keep], h[keep], weights[keep])
            assert_allclose(observed, refit['q'], atol=1e-12, rtol=0)


class TestAlgorithmMechanisms(unittest.TestCase):
    def test_support_preserves_centers_labels_and_protected_coordinates(self):
        rng = np.random.default_rng(419)
        composition = np.array([[-5., -3.], [0., 4.], [5., -3.]])
        training = [np.column_stack((np.repeat(composition, 60, axis=0),
                                     rng.normal(size=(180, 5)) * (1 + i/3))) for i in range(5)]
        w = np.full(sum(map(len, training)), 1 / sum(map(len, training)))
        fit = P7.fit_support(training, w, seed=419)
        x = np.column_stack((np.repeat(composition, [80, 45, 12], axis=0),
                             rng.normal(size=(137, 5)) * 30))
        transformed, labels = fit.transform(x)
        recomputed = P7.assign_anchors(transformed, fit.centers)
        assert_array_equal(labels, recomputed)
        assert_array_equal(np.bincount(labels), np.bincount(recomputed))
        for k in range(3):
            mask = labels == k
            assert_allclose(x[mask].mean(0), transformed[mask].mean(0), atol=1e-12, rtol=0)
            if mask.sum() < 32:
                assert_array_equal(x[mask], transformed[mask])
        assert_allclose(x @ fit.protected, transformed @ fit.protected, atol=1e-12, rtol=0)
        self.assertGreater(np.linalg.norm(transformed - x), 5)

    def test_stable_slopes_and_rema_lower_worst_held_patient_risk(self):
        rng = np.random.default_rng(4202)
        x, y, labels = [], [], []
        for donor in range(10):
            high_support = donor < 6
            beta = np.array([[1.], [1.5 if high_support else -1.5]])
            for _ in range(3):
                z = P7.center(rng.normal(size=(440, 2))) * [1, 3 if high_support else 1]
                x.append(z)
                y.append(z @ beta + P7.center(.15 * rng.normal(size=(len(z), 1))))
                labels.append(donor)
        gram, cross, groups = P7.patient_moments(x, y, labels)
        pooled, _ = P7.stable_slopes(gram, cross, groups, .1, 0)
        stable, penalty = P7.stable_slopes(gram, cross, groups, .1, 5)
        meta, heterogeneity, _, _ = P7.rema(x, y, labels, .1)
        self.assertGreater(penalty[1, 0], penalty[0, 0])
        self.assertGreaterEqual(np.linalg.eigvalsh(heterogeneity).min(), -1e-12)
        held = [P7.center(rng.normal(size=(1600, 2))) for _ in range(4)]
        truth = [z @ np.array([[1.], [b]]) for z, b in zip(held, (-1., .9, -1.1, 1.))]
        risk = lambda beta: max(np.mean((z @ beta - t)**2) for z, t in zip(held, truth))
        self.assertLess(risk(stable), risk(pooled))
        self.assertLess(risk(meta), risk(pooled))

    def test_effective_neighbor_floor(self):
        distances = np.r_[0., np.geomspace(.01, 100, 16)]
        w = P7.shape_weights(distances)
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertGreaterEqual(1 / (w @ w), 8.)
        self.assertGreater(w[0], w[-1])


class TestPatientBoundaries(unittest.TestCase):
    def test_sisters_and_grouped_partitions(self):
        labels = np.repeat(np.arange(23), [3] * 21 + [2, 2])
        pairs = P7.sister_pairs(labels)
        self.assertEqual(len(pairs), 65)
        self.assertEqual(len(set(pairs)), 65)
        self.assertTrue(all(a < b and labels[a] == labels[b] for a, b in pairs))
        runner = runpy.run_path(str(SCRIPT))
        folds = runner['P5'].patient_folds(labels, 5, 42)
        held = []
        for train, test in folds:
            a = np.flatnonzero(np.isin(labels, train))
            b = np.flatnonzero(np.isin(labels, test))
            runner['training_rows'](labels, a, b)
            self.assertFalse(set(train) & set(test))
            self.assertTrue(all((i in a and j in a) or (i in b and j in b) for i, j in pairs))
            held.extend(test)
        assert_array_equal(sorted(held), np.arange(23))

    def test_mantel_patient_permutation_excludes_diagonal_and_moves_whole_patients(self):
        rng = np.random.default_rng(419)
        n = 12
        points = rng.normal(size=(n, 3))
        distance = np.linalg.norm(points[:, None] - points[None], axis=2)
        transfer = -.6 * distance + rng.normal(size=(n, n))
        result = P7.mantel(distance, transfer, 999, 1729)
        ij = np.triu_indices(n, k=1)
        sym = (transfer + transfer.T) / 2
        statistic = lambda p: np.corrcoef(distance[ij], sym[p[ij[0]], p[ij[1]]])[0, 1]
        observed = statistic(np.arange(n))
        perm = np.random.default_rng(1729)
        expected = (1 + sum(abs(statistic(perm.permutation(n))) >= abs(observed) for _ in range(999))) / 1000
        self.assertAlmostEqual(result['r'], observed, places=14)
        self.assertEqual(result['p'], expected)
        np.fill_diagonal(transfer, 1e9)
        self.assertEqual(P7.mantel(distance, transfer, 999, 1729), result)

    def test_spatial_null_preserves_graph_autocorrelation_and_marginal_covariance(self):
        xy = np.column_stack(np.unravel_index(np.arange(81), (9, 9)))
        d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, :4]
        x = P7.center(np.column_stack((xy, np.sin(xy[:, 0]))))
        spectrum = P7.spatial_spectrum(x, nn)
        rng = np.random.default_rng(2)
        z, = P7.spatial_null([spectrum], rng)
        q, eigenvalues, coefficients = spectrum
        new = q.T @ z
        assert_allclose(new.T @ new, x.T @ x, atol=1e-11, rtol=0)
        assert_allclose((new.T * eigenvalues) @ new, (coefficients.T * eigenvalues) @ coefficients,
                        atol=1e-11, rtol=0)
        assert_allclose(z.mean(0), 0, atol=1e-12, rtol=0)
        self.assertGreater(np.linalg.norm(x - z), 1)

    def test_sister_audit_uses_independent_matched_control(self):
        runner = runpy.run_path(str(SCRIPT))
        rng = np.random.default_rng(1729)
        slides = [SimpleNamespace(name=f'S{i}', patient=f'P{i//2}', xy=np.zeros((50, 2))) for i in range(8)]
        features = {i: P7.center(rng.normal(size=(50, 8))) for i in range(8)}
        clouds = {i: rng.normal(size=8) for i in range(8)}
        true = {i: x[:, :2] for i, x in features.items()}
        assays = {i: SimpleNamespace(halves=a + .02 * rng.normal(size=(5, 2, *a.shape)),
                                    columns=lambda _: np.arange(2)) for i, a in true.items()}
        base = {i: np.zeros_like(a) for i, a in true.items()}
        result = runner['sister_audit'](slides, assays, [0, 1, 2, 3], [4, 5, 6, 7], ['g1', 'g2'],
                                        np.eye(2), base, features, clouds, 1729)
        self.assertEqual(len(result['pairs']), 4)
        for r in result['pairs']:
            self.assertNotEqual(r['source'], r['target'])
            self.assertIn(r['patient'], ('P2', 'P3'))
            self.assertIn(r['pool_patient'], ('P0', 'P1'))
            self.assertEqual(r['source_spots'], 50)
            self.assertFalse(r['replacement'])
        self.assertEqual(set(result['matrix']), {'P2', 'P3'})


class TestHeadAttribution(unittest.TestCase):
    def test_additive_ridge_agrees_with_explicit_weighted_ridge(self):
        runner = runpy.run_path(str(SCRIPT))
        rng = np.random.default_rng(419)
        for width in (5, 270):
            with self.subTest(width=width):
                x = rng.normal(size=(200, width)).astype(np.float32)
                q = rng.normal(size=(20, width)).astype(np.float32)
                y = np.column_stack((x[:, 0]**2, x[:, 2] - x[:, 3]**2))
                w = rng.uniform(.1, 2, len(x))
                w /= w.sum()
                knots = np.quantile(x, (.25, .5, .75), axis=0).astype(np.float32)
                tx, tq = (runner['additive_basis'](z, knots) for z in (x, q))
                mu = w @ tx
                expected = (tq - mu) @ runner['one_ridge'](tx - mu, y, w)
                # The wide solver retains a float32 design to bound per-worker memory.
                assert_allclose(runner['additive_ridge'](x, y, w, q), expected, atol=5e-5, rtol=1e-5)

    def test_ensemble_variance_exactly_explains_single_head_risk_gap(self):
        runner = runpy.run_path(str(SCRIPT))
        rng = np.random.default_rng(4201)
        y = rng.normal(size=(60, 8))
        assay = SimpleNamespace(columns=lambda genes: np.arange(len(genes)),
                                halves=y + .1 * rng.normal(size=(5, 2, *y.shape)))
        slide = SimpleNamespace(patient='P1', paired_rows=lambda x: x)
        p = [y + .3 * rng.normal(size=y.shape) for _ in range(5)]
        row = runner['bonus_row'](slide, assay, list(range(8)), np.eye(8), p)
        stats = runner['bonus_summary']([row])
        self.assertAlmostEqual(stats['ensemble'] - stats['single_mean'], stats['ensemble_bonus'], places=12)


class TestEntrypoint(unittest.TestCase):
    def test_pycompile_and_dependency_free_dry_run(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='p7_compile_', dir=SCRATCH) as tmp:
            for p in (SCRIPT, Path(P7.__file__), Path(__file__)):
                py_compile.compile(p, cfile=str(Path(tmp) / (p.stem + '.pyc')), doraise=True)
        completed = subprocess.run([sys.executable, '-B', str(SCRIPT), '--dry-run'], cwd=ROOT,
                                   env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                   capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn('H&E spots [30187, 1129]', completed.stdout)

    def test_full_fold_contract_with_standalone_tree_stub(self):
        runner = runpy.run_path(str(SCRIPT))
        rng = np.random.default_rng(4201)
        genes = [f'g{i}' for i in range(12)]
        slide_size = 24
        train, test, external = list(range(20)), list(range(20, 26)), list(range(26, 30))
        slides, assays = [], []
        for i in train + test + external:
            name = runner['EXTERNAL'][i - 26] if i in external else f'S{i}'
            patient = f'EXT{i}' if i in external else f'P{i//2}'
            x = rng.normal(size=(slide_size, 40)).astype(np.float32)
            y = (x[:, :12] + .3 * rng.normal(size=(slide_size, 12))).astype(np.float32)
            h = (y + .4 * rng.normal(size=(5, 2, *y.shape))).astype(np.float32)
            slides.append(Slide(name, patient, tuple(genes), None, x,
                                rng.normal(size=(slide_size, 2)), np.arange(slide_size), None, {}))
            assays.append((dict(zip(genes, range(12))), np.zeros_like(y), y, h,
                           np.zeros((2, 12)), np.zeros((2, 12)), np.zeros(12)))
        donors = [slides[i].patient for i in train]
        split_ids = lambda p: [i for i in train if slides[i].patient in p]
        inner = runner['P5'].patient_folds(donors, 3, 43)
        ens = runner['P5'].patient_folds(donors, 5, 43)
        fold = dict(fold=1, train=train, test=test, genes=genes, cgl=(8, 10),
                    slide_alpha=1000, spatial_alpha=10, matched=(8, 10),
                    inner=[(split_ids(a), split_ids(b), genes) for a, b in inner],
                    ensemble=[(split_ids(a), split_ids(b)) for a, b in ens])
        fields = {k: rng.normal(size=(len(slides) * slide_size, width)).astype(np.float32)
                  for k, width in [('moments', 128), ('projected_mean', 64), ('quantile', 320), ('grid', 1)]}
        for name, ti, vi, _, probe in runner['partitions'](fold, external):
            n = (len(ti) + len(vi)) * slide_size
            fields[f'f1_{name}_hist'] = rng.integers(0, 10, (n, 64), dtype=np.uint8)
            if probe:
                fields[f'f1_{name}_rff'] = rng.normal(size=(n, 48)).astype(np.float32)

        def tree_stub(x, y, w, query, stages, seed):
            return {step: query @ runner['one_ridge'](x, y, w) for step in stages}

        SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='p7_fold_', dir=SCRATCH) as tmp:
            scratch = Path(tmp)
            with (scratch / 'slides.pkl').open('wb') as f:
                pickle.dump(slides, f)
            for i in train + test:
                with (scratch / f'assay_{i}.pkl').open('wb') as f:
                    pickle.dump(assays[i], f)
            cache = scratch / 'compact.npz'
            np.savez(cache, **fields)
            worker = runner['worker']
            with patch.dict(worker.__globals__, CACHE=cache, hist_predictions=tree_stub):
                result = worker(scratch, fold)
        self.assertEqual(len(result['rows']), 27)
        self.assertEqual(len(result['a3']['pairs']), 6)
        self.assertEqual(len(result['a4_bonus']), 8)
        self.assertEqual(list(result['external']), external)
        for key in ('q', 'actual', 'iid', 'spatial'):
            self.assertTrue(np.isfinite(result['a2'][key]).all())


if __name__ == '__main__':
    unittest.main()

