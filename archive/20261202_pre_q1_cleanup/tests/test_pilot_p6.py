import os
import io
import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from virtualst.pilots.p6_token_paradigms import (
    count_composition, grid_energy, multiplicative_deconvolution, nested_quantiles,
    projection_energy, spot_quantiles, training_rows,
)


class P6Contracts(unittest.TestCase):
    def test_single_stream_fixture(self):
        root = Path(__file__).resolve().parents[1]
        driver = runpy.run_path(str(root / 'scripts/11_pilot_p6_token_paradigms.py'))
        stream = driver['stream_tokens']
        with TemporaryDirectory(prefix='p6_test_', dir=root / 'work/tmp') as directory:
            tmp = Path(directory)
            paths = (tmp / 'st.npz', tmp / 'her.npz')
            stream.__globals__['TOKEN_PATHS'] = paths
            rng = np.random.default_rng(419)
            slides = []
            arrays = {}
            for path, names in zip(paths, (('test',), driver['EXTERNAL'])):
                with ZipFile(path, 'w') as archive:
                    for name in names:
                        ids, xy = np.array(['a', 'b']), np.array([[0, 0], [1, 0]])
                        slides.append(SimpleNamespace(name=name, xy=xy, spot_ids=ids,
                                                     audit={'encoder_weight_sha256':'fixture'}))
                        identity = np.array(json.dumps(dict(spots=ids.tolist(), xy=xy.tolist(), weight='fixture')))
                        arrays[name] = rng.normal(size=(2, 196, 768)).astype(np.float16)
                        for member, array in (('tokens', arrays[name]), ('identity', identity)):
                            data = io.BytesIO()
                            np.save(data, array, allow_pickle=False)
                            archive.writestr(f'{name}/{member}.npy', data.getvalue())
            keys, audit = stream(slides, tmp)
            actual = np.load(tmp / 'moments.npy')
            for slide in slides:
                z = arrays[slide.name].astype(np.float32)
                np.testing.assert_array_equal(actual[keys[slide.name]], np.c_[z.mean(1), z.std(1)])
            self.assertEqual([v['archive_opens'] for v in audit['archives'].values()], [1, 1])
            self.assertEqual([v['token_member_reads'] for v in audit['archives'].values()], [1, 4])

    def test_multiplicative_likelihood_and_identifiable_rates(self):
        cases = ((np.array([[.2, .3, .5], [.4, .5, 1.1], [.3, .15, .05]]) / (3.5 / 3), False),
                 (np.array([[.2, .3, .5], [.2, .25, .55], [.6, .3, .1]]), True))
        h = np.vstack((np.eye(3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5], [.25, .5, .25]]))
        for theta, equal in cases:
            with self.subTest(equal_rates=equal):
                library = 1_000_000 * np.ones((len(h), 1))
                y = np.round(library * count_composition(h, theta)).astype(int)
                learned, ll = multiplicative_deconvolution(h, y, iterations=4000, equal_rates=equal)
                self.assertTrue(np.all(np.diff(ll[:15]) > 0))
                self.assertGreater(ll[-1], ll[0])
                self.assertTrue(np.all(np.diff(ll) >= -1e-12))
                np.testing.assert_allclose(learned, theta, atol=2e-6)

    def test_grid_energy(self):
        rng = np.random.default_rng(91)
        layout = np.repeat((np.indices((14, 14))[1] >= 7).reshape(1, 196, 1), 4, axis=2).astype(float)
        ordered = grid_energy(layout)
        np.testing.assert_allclose(ordered, grid_energy(7 * layout + 13), atol=1e-12)
        self.assertGreater(grid_energy(layout[:, rng.permutation(196)])[0], 5 * ordered[0])
        np.testing.assert_array_equal(grid_energy(np.zeros_like(layout)), [0.])

    def test_nested_quantiles(self):
        rng = np.random.default_rng(42)
        spots = np.zeros((20, 196, 32))
        spots[10:] = 2
        mixture = spots.transpose(1, 0, 2).copy().reshape(spots.shape)
        original = nested_quantiles(spot_quantiles(spots))
        np.testing.assert_array_equal(original, nested_quantiles(spot_quantiles(spots[:, rng.permutation(196)])))
        self.assertGreater(np.linalg.norm(original - nested_quantiles(spot_quantiles(mixture))), 2)

    def test_independent_fission_cross_projection(self):
        rng = np.random.default_rng(4201)
        design = rng.normal(size=(30, 3))
        weight = rng.uniform(.5, 2, len(design))
        signal = design @ np.array([[.5], [-1.], [2.]])
        z = np.repeat(signal, 3000, axis=1)
        total = rng.poisson(2 * (10 + z))
        split = rng.binomial(total, .5)
        a, b = split - 10, total - split - 10
        gain = projection_energy(design, a, b, weight)
        truth = np.average(signal[:, 0] ** 2, weights=weight)
        self.assertAlmostEqual(gain.mean(), truth, delta=.03 * truth)
        self.assertGreater(projection_energy(design, a, a, weight).mean(), gain.mean() + .05)

    def test_patient_boundary(self):
        patients = ('p1', 'p1', 'p2', 'p3')
        np.testing.assert_array_equal(training_rows(patients, [0, 1], [2, 3]), [0, 1])
        with self.assertRaisesRegex(ValueError, 'patient overlap'):
            training_rows(patients, [0, 2], [1, 3])
        with self.assertRaises(ValueError):
            training_rows(patients, [0, 0], [2])


if __name__ == '__main__':
    unittest.main()
