"""Invented raw-table facial support, envelope and PPML-control checks only."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import (
    HOnlySection, InputAncestry, Quartet, TrainingSection)
from virtualst.method_construction_20261016.h_only_arrangement_v001.deployment import DeploymentModel
from virtualst.method_construction_20261016.h_only_arrangement_v001 import ppml
from virtualst.method_construction_20261016.h_only_arrangement_v001.ppml import (
    PPMLFitOptions, ProfileOptions, fit_ppml_mean, profile_table)
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import plain

WORK = Path(__file__).resolve().parents[3] / 'work/method_construction_20261016/h_only_arrangement_v001/ppml'


def record(*, source='fitA', name='s1', counts=None, observed=None):
    values = np.asarray([[2., 1.], [1., 3.]]) if counts is None else np.asarray(counts, dtype=float)
    mask = np.ones(values.shape, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    n, G = values.shape
    image = HOnlySection(support_ids=tuple('s' + str(i) for i in range(n)),
        native_xy=np.column_stack((np.arange(n), np.zeros(n, dtype=int))),
        gene_ids=tuple('g' + str(i) for i in range(G)), features=np.arange(n * 3).reshape(n, 3) / 5,
        edges=np.asarray([(i, i + 1) for i in range(n - 1)], dtype=int).reshape(-1, 2),
        feature_producer_id='invented-encoder3', input_identity='invented-H:' + source + ':' + name,
        source_group=source, section_id=name, assay='invented-raw-native')
    ancestry = (InputAncestry(image.input_identity, source),
                InputAncestry('invented-RNA:' + source + ':' + name, source, modality='training_truth'))
    return TrainingSection(image, values, mask, (Quartet('s0', 's1', 'g0', 'g1'),), ancestry)


def fit(records, **options):
    return fit_ppml_mean(records, allowed_fit_sources=tuple(sorted({r.source_group for r in records})),
                         held_sources=('heldE',), options=PPMLFitOptions(**options))


class PPMLControlChecks(unittest.TestCase):
    def test_full_mask_independence_and_diagonal_positive_face_keeps_all_cells(self):
        Y = np.asarray([[2., 0., 1.], [1., 3., 0.], [0., 1., 2.]])
        result = profile_table(np.zeros_like(Y), Y, np.ones_like(Y, dtype=bool))
        self.assertEqual(result.status, 'RESOLVED'); self.assertEqual(result.shape_rank, 4)
        np.testing.assert_allclose(result.mu, np.outer(Y.sum(1), Y.sum(0)) / Y.sum(), atol=1e-14)
        self.assertFalse(result.forced_zero.any()); self.assertTrue(result.active.all())
        diagonal = profile_table(np.zeros((2, 2)), np.eye(2), np.ones((2, 2), dtype=bool))
        np.testing.assert_allclose(diagonal.mu, .5, atol=1e-15)
        self.assertTrue(diagonal.active.all()); self.assertFalse(diagonal.forced_zero.any())
        self.assertEqual(diagonal.receipt['n_observed'], 4)

    def test_triangular_extended_boundary_zero_margins_and_all_zero(self):
        mask = np.asarray([[True, True], [False, True]])
        triangular = profile_table(np.zeros((2, 2)), np.asarray([[1., 0.], [np.nan, 1.]]), mask)
        self.assertEqual(triangular.status, 'NO_SHAPE_INFORMATION'); self.assertEqual(triangular.shape_rank, 0)
        np.testing.assert_array_equal(triangular.forced_zero, [[False, True], [False, False]])
        np.testing.assert_array_equal(triangular.active, [[True, False], [False, True]])
        np.testing.assert_allclose(triangular.mu[mask], [1., 0., 1.], atol=1e-15)
        self.assertEqual(triangular.gradient[0, 1], 0); self.assertEqual(triangular.receipt['n_observed'], 3)
        Y = np.asarray([[0., 0., 0.], [0., 4., 2.], [0., 2., 3.]])
        result = profile_table(np.zeros_like(Y), Y, np.ones_like(Y, dtype=bool))
        np.testing.assert_array_equal(result.mu[0], 0.); np.testing.assert_array_equal(result.mu[:, 0], 0.)
        self.assertEqual(result.shape_rank, 1); self.assertEqual(result.status, 'RESOLVED')
        empty = profile_table(np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2), dtype=bool))
        self.assertEqual(empty.status, 'NO_SHAPE_INFORMATION'); self.assertEqual(empty.loss, 0.)
        self.assertTrue(empty.forced_zero.all()); np.testing.assert_array_equal(empty.mu, 0.)
        self.assertTrue(np.isnan(empty.row_effects).all()); self.assertEqual(empty.receipt['sweeps'], 0)

    def test_profile_finite_difference_matches_envelope_and_component_gauge(self):
        Y = np.asarray([[2., 1., 4.], [1., 3., 2.], [4., 2., 1.]])
        f = np.asarray([[.1, -.2, .3], [.4, -.1, .2], [-.3, .2, .1]])
        direction = np.arange(9).reshape(3, 3) / 7 - .5; mask = np.ones_like(Y, dtype=bool)
        result = profile_table(f, Y, mask); step = 1e-5
        plus, minus = profile_table(f + step * direction, Y, mask), profile_table(f - step * direction, Y, mask)
        self.assertEqual(result.status, 'RESOLVED')
        self.assertAlmostEqual((plus.loss - minus.loss) / (2 * step), np.sum(result.gradient * direction), places=7)
        self.assertLessEqual(result.row_margin_error, 1e-10); self.assertLessEqual(result.column_margin_error, 1e-10)
        self.assertLess(result.gauge_residual, 1e-14)
        np.testing.assert_allclose(result.gradient.sum(0), 0, atol=1e-9)
        np.testing.assert_allclose(result.gradient.sum(1), 0, atol=1e-9)
        gauge_f = f + np.asarray([1000., -300., 20.])[:, None] + np.asarray([40., -70., 200.])[None, :]
        np.testing.assert_allclose(profile_table(gauge_f, Y, mask).mu, result.mu, rtol=0, atol=2e-10)

    def test_unknown_mask_placeholders_do_not_change_face_profile_or_loss(self):
        mask = np.asarray([[True, True, False], [True, True, False]])
        first = np.asarray([[2., 1., np.nan], [3., 4., np.nan]])
        second = first.copy(); second[~mask] = [-12345., np.inf]
        f = np.zeros_like(first)
        a, b = profile_table(f, first, mask), profile_table(f, second, mask)
        self.assertEqual(a.status, 'RESOLVED'); self.assertEqual(a.loss, b.loss)
        for name in ('mu', 'gradient', 'active', 'forced_zero', 'row_effects', 'gene_effects'):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertTrue(np.isnan(a.mu[~mask]).all()); np.testing.assert_array_equal(a.gradient[~mask], 0.)
        for values in (a.mu, a.gradient, a.active, a.forced_zero, a.row_effects):
            with self.assertRaises(ValueError):
                values.setflags(write=True)

    def test_profile_caps_nonfinite_and_noninteger_fail_explicitly(self):
        Y = np.asarray([[2., 1.], [1., 3.]]); mask = np.ones((2, 2), dtype=bool)
        self.assertEqual(profile_table(np.zeros_like(Y), Y, mask, ProfileOptions(max_sweeps=0)).status, 'UNRESOLVED')
        self.assertEqual(profile_table(np.zeros_like(Y), Y, mask, ProfileOptions(max_seconds=0)).status, 'UNRESOLVED')
        self.assertEqual(profile_table(np.full_like(Y, np.inf), Y, mask).status, 'NONFINITE')
        for values in (Y + .1, -Y, np.full_like(Y, np.nan)):
            with self.assertRaises(ValueError):
                profile_table(np.zeros_like(Y), values, mask)
        for kwargs in ({'max_sweeps': 1001}, {'max_seconds': 6}, {'margin_tolerance': 1e-6}):
            with self.assertRaises(ValueError):
                ProfileOptions(**kwargs)
        training = record()
        for allowed, held in (('fitA', ('heldE',)), (('fitA',), 'heldE'), (b'fitA', ('heldE',))):
            with self.assertRaises(ValueError):
                fit_ppml_mean((training,), allowed_fit_sources=allowed, held_sources=held)

    def test_fit_fresh_profiles_exact_raw_denominators_and_source_section_weights(self):
        records = (record(name='a1'), record(name='a2', counts=[[1., 0.], [np.nan, 1.]],
            observed=[[True, True], [False, True]]),
            record(name='a3-empty', counts=np.full((2, 2), np.nan), observed=np.zeros((2, 2), dtype=bool)),
            record(source='fitB', name='b1'))
        result = fit(records, max_steps=2)
        self.assertEqual(result.status, 'RESOLVED'); self.assertIsNotNone(result.deployment)
        self.assertEqual(result.cost['optimizer_updates'], 2); self.assertEqual(result.cost['profile_calls'], 12)
        self.assertEqual(result.cost['objective_gradient_evaluations'], 2)
        self.assertTrue(result.fit_info['final_profiles_recomputed'])
        sections, profiles = result.fit_info['section_records'], result.fit_info['final_profile_receipts']
        self.assertEqual([s['original_section_weight'] for s in sections], [1 / 6, 1 / 6, 1 / 6, .5])
        self.assertEqual([s['n_observed'] for s in sections], [4, 3, 0, 4])
        self.assertEqual(result.cost['empty_observed_original_mass'], 1 / 6)
        self.assertEqual(profiles[2]['status'], 'NO_SHAPE_INFORMATION')
        expected = sum(s['observed_cell_weight'] * p['loss'] for s, p in zip(sections, profiles))
        self.assertAlmostEqual(expected, result.fit_info['raw_ppml_risk'], places=13)
        self.assertEqual(profiles[1]['n_forced_zero'], 1); self.assertEqual(result.cost['n_original_observed_cells'], 11)
        self.assertEqual(result.deployment.architecture['rank'], 0)
        self.assertEqual(result.deployment.architecture['width'], 64)

    def test_fail_closed_for_tree_only_zero_unresolved_nonfinite_and_time_cap(self):
        tree = record(counts=[[1., 0.], [np.nan, 1.]], observed=[[True, True], [False, True]])
        for records, kwargs, status in (((tree,), {}, 'ALL_NO_SHAPE_INFORMATION'),
            ((record(counts=np.zeros((2, 2))),), {}, 'ALL_NO_SHAPE_INFORMATION'),
            ((record(),), {'profile': ProfileOptions(max_sweeps=0)}, 'UNRESOLVED'),
            ((record(),), {'max_seconds': 0}, 'UNRESOLVED')):
            result = fit(records, **kwargs)
            self.assertEqual(result.status, status); self.assertIsNone(result.deployment)
            self.assertEqual(result.cost['optimizer_updates'], 0)
        with patch.object(ppml.ArrangementNet, 'forward', side_effect=FloatingPointError('constructed nonfinite field')):
            result = fit((record(),), max_steps=1)
        self.assertEqual(result.status, 'NONFINITE'); self.assertIsNone(result.deployment)

    def test_resolved_h_only_orientation_and_no_pickle_persistence(self):
        training = record(); result = fit((training,), max_steps=1); model = result.deployment
        self.assertEqual(result.status, 'RESOLVED')
        self.assertEqual(list(inspect.signature(model.prepare).parameters), ['image'])
        with self.assertRaises(TypeError):
            model.prepare(training)
        context = model.prepare(training.image)
        qs = (Quartet('s0', 's1', 'g0', 'g1'), Quartet('s1', 's0', 'g0', 'g1'),
              Quartet('s0', 's1', 'g1', 'g0'), Quartet('s1', 's0', 'g1', 'g0'))
        prediction = model.query(context, qs)
        np.testing.assert_allclose(prediction.T, [prediction.T[0], -prediction.T[0], -prediction.T[0], prediction.T[0]], atol=1e-16)
        np.testing.assert_allclose(prediction.p[[0, 3]] + prediction.p[[1, 2]], 1., atol=1e-15)
        self.assertNotIn('row_effects', json.dumps(plain(model.fit_info)))
        self.assertNotIn('gene_effects', json.dumps(plain(model.fit_info)))
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            model.save(Path(temporary) / 'model'); restored = DeploymentModel.load(Path(temporary) / 'model')
            self.assertEqual(restored.identity, model.identity)
            second = restored.query(restored.prepare(training.image), qs)
            np.testing.assert_array_equal(second.T, prediction.T); np.testing.assert_array_equal(second.p, prediction.p)

    def test_true_nuisance_nb_population_score_differs_from_small_section_profile(self):
        # All four means are1. True-nuisance score E[1-Y11]=0 holds under NB
        # dispersion, whereas the exact finite2x2 profile has positive bias.
        k = np.arange(50)
        geometric = .5 ** (k + 1)
        nb2 = (k + 1) * (4 / 9) * (1 / 3) ** k
        self.assertAlmostEqual(1 - float(k @ geometric), 0., places=11)
        self.assertAlmostEqual(1 - float(k @ nb2), 0., places=11)
        z = (np.arange(20000) + .5) / 20000
        L1, Lr = 2 - z, 1 + (1 - z) / 2
        finite_profile_score = np.mean(z / L1 * Lr ** -6 * (L1 - Lr) / (L1 * Lr ** 2))
        self.assertAlmostEqual(float(finite_profile_score), .011041106774588668, places=9)
        self.assertGreater(finite_profile_score, .01)


if __name__ == '__main__':
    unittest.main()
