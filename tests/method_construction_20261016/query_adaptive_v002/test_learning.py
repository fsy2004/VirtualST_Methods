"""Focused conditional-moment behavior checks on invented integer count fields."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_adaptive_v002.contract import AdaptiveCounts, PreparedContext
from virtualst.method_construction_20261016.query_adaptive_v002.inference import water_filling
from virtualst.method_construction_20261016.query_adaptive_v002.features import ContrastTrainingROI, fit_feature_scaler
from virtualst.method_construction_20261016.query_adaptive_v002 import learning
from virtualst.method_construction_20261016.query_adaptive_v002.learning import (
    MomentFitOptions, fit_conditional_contrast, load_moment_state, contrast_objective_and_gradient)

WORK = Path(__file__).resolve().parents[3] / 'work/method_construction_20261016/query_adaptive_v002/learning'


def roi(*, source='fitA', name='A:matching', values=(0, 1, 4)):
    points = ((0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1))[:2 * len(values)]
    xy = np.asarray(points, dtype=np.int64)
    design = compile_geometry(tuple(f'{x}x{y}' for x, y in xy), xy,
        query_id=name, source_group=source, geometry_input_id='invented-catalogue:' + name)
    H = np.arange(len(points) * 8, dtype=float).reshape(len(points), 8) / 11
    image = HOnlyQueryContext(design.fingerprint, design.support_ids, H,
        'invented-fixed-PCA8', 'invented-H:' + source)
    counts = np.zeros((len(points), 6), dtype=np.int64)
    for edge, value in enumerate(values):
        u, v = design.edges[edge]
        counts[u, 0] = 2; counts[v, 2] = value
    return ContrastTrainingROI(design=design, image_context=image, counts=counts,
        input_ancestry=(InputAncestry(image.input_identity, source),
            InputAncestry('invented-RNA:' + source, source, modality='training_truth')))


def scaler(records):
    return fit_feature_scaler(records, allowed_fit_sources=tuple(sorted({r.source_group for r in records})),
                               held_sources=('heldE',), evidence_kind='constructed')


def fit(records, shared=None, no_rna=False, **options):
    shared = scaler(records) if shared is None else shared
    return fit_conditional_contrast(records, shared,
        allowed_fit_sources=shared.allowed_fit_sources, held_sources=shared.held_sources,
        evidence_kind='constructed', no_rna=no_rna, options=MomentFitOptions(**options))


def pilot(record, index=0, *, counts=None):
    prepared = PreparedContext(record.design, record.image_context)
    ids = record.design.edge_ids[index]
    positions = [record.design.support_ids.index(v) for v in ids]
    return AdaptiveCounts(record.design.fingerprint, ids, SIX_GENE_IDS,
        record.counts[positions] if counts is None else counts, prepared.identity,
        'invented-request:' + str(index), 'pilot')


class ConditionalContrastChecks(unittest.TestCase):
    def test_prepared_policy_exact_scores_q_and_no_context_rebuild(self):
        record = roi(); state = fit((record,))
        no_rna = fit((record,), state.scaler, no_rna=True)
        prepared = PreparedContext(record.design, record.image_context)
        pilots = [pilot(record, i) for i in range(record.design.n_edges)]
        for model in (state, no_rna):
            raw = [model.conditional_scores(prepared.design, prepared.image_context, i, obs)
                   for i, obs in enumerate(pilots)]
            policy = model.prepare_policy(prepared)
            self.assertEqual(policy.identity, model.identity)
            self.assertIs(policy.scaler, model.scaler)
            self.assertEqual(policy.no_rna, model.no_rna)
            with patch.object(PreparedContext, '__post_init__', side_effect=AssertionError('recompiled context')), \
                    patch.object(learning, '_hash', side_effect=AssertionError('rehashed policy')):
                for i, obs in enumerate(pilots):
                    scores = policy(i, obs)
                    np.testing.assert_array_equal(scores, raw[i])
                    np.testing.assert_array_equal(scores, policy.conditional_scores(
                        prepared.design, prepared.image_context, i, obs))
                    np.testing.assert_array_equal(water_filling(scores, i), water_filling(raw[i], i))
            with self.assertRaises(ValueError):
                scores.setflags(write=True)

    def test_prepared_policy_rejects_equal_but_distinct_context_and_tamper(self):
        def objects():
            record = roi(); state = fit((record,))
            prepared = PreparedContext(record.design, record.image_context)
            return record, state, prepared, state.prepare_policy(prepared)
        record, state, prepared, policy = objects()
        other = PreparedContext(record.design, record.image_context)
        self.assertEqual(other.identity, prepared.identity)
        with self.assertRaises(ValueError):
            policy.conditional_scores(other.design, other.image_context, 0, pilot(record))
        for obj_name, field_name, value in (
                ('state', 'theta', np.zeros(260)),
                ('scaler', 'h_mean', np.zeros(16)),
                ('prepared', 'identity', 'replaced-prepared-identity'),
                ('policy', 'identity', 'replaced-policy-identity')):
            record, state, prepared, policy = objects()
            obj = {'state': state, 'scaler': state.scaler, 'prepared': prepared, 'policy': policy}[obj_name]
            object.__setattr__(obj, field_name, value)
            with self.assertRaises(ValueError):
                policy(0, pilot(record))

    def test_gradient_matches_independent_finite_difference(self):
        rng = np.random.default_rng(93)
        X = rng.normal(size=(7, 260)); X /= np.linalg.norm(X, axis=1)[:, None]
        y = np.asarray([0., .3, 1., 4., 8., .2, 2.])
        weights = np.arange(1, 8, dtype=float); weights /= weights.sum()
        theta = rng.normal(size=260) / 20
        direction = rng.normal(size=260); direction /= np.linalg.norm(direction)
        value, gradient = contrast_objective_and_gradient(X, y, weights, theta)
        eps = 1e-5
        plus = contrast_objective_and_gradient(X, y, weights, theta + eps * direction)[0]
        minus = contrast_objective_and_gradient(X, y, weights, theta - eps * direction)[0]
        self.assertAlmostEqual((plus - minus) / (2 * eps), gradient @ direction, places=9)
        self.assertTrue(np.isfinite(value))

    def test_strong_gap_for_known_interior_and_ball_boundary_optima(self):
        X = np.zeros((1, 260)); X[0, 0] = 1
        for y in (4., 1e12):
            point, info = learning._solve(X, np.asarray([y]), np.ones(1), MomentFitOptions(), perf_counter())
            low, high = 0., 10.
            for _ in range(100):
                mid = (low + high) / 2
                if 1 - y * np.exp(-mid) + .001 * mid < 0:
                    low = mid
                else:
                    high = mid
            optimum = (low + high) / 2
            best = y * np.exp(-optimum) + optimum + .001 * optimum ** 2 / 2
            self.assertGreaterEqual(info['gap_bound'] + 1e-5, info['loss'] - best)
            self.assertLessEqual(np.linalg.norm(point), 10.)
            self.assertEqual(info['status'], 'CONVERGED')
            self.assertAlmostEqual(point[0], optimum, delta=2e-3)
            self.assertEqual(info['trial_steps'], info['accepted_steps'] + info['rejected_trials'])

    def test_original_source_roi_mass_zero_pair_and_census_training_retained(self):
        records = (roi(values=(0, 2), name='A:two'), roi(values=(7,), name='A:one'),
                   roi(source='fitB', values=(0, 4), name='B:two'))
        state = fit(records, max_steps=0)
        self.assertAlmostEqual(state.sigma2, 12.)
        self.assertAlmostEqual(state.fit_info['original_zero_pair_mass'], .25)
        self.assertAlmostEqual(state.fit_info['original_nonempty_pair_mass'], .75)
        self.assertEqual(state.fit_info['n_original_rois'], 3)
        self.assertEqual(state.fit_info['n_pairs'], 4)
        self.assertEqual(len(state.fitting_records), 3)
        by_roi = {r['roi_id']: r for r in state.fitting_records}
        self.assertEqual(by_roi['A:one']['n_pairs'], 0)
        self.assertEqual(by_roi['B:two']['original_risk_weight'], .5)
        self.assertEqual(state.cost['scientific_fitting_objects'], 0)
        # Source order is metadata canonicalization, not a changed fitting bank.
        reordered = fit_conditional_contrast(records, state.scaler,
            allowed_fit_sources=('fitB', 'fitA'), held_sources=('heldE',),
            evidence_kind='constructed', options=MomentFitOptions(max_steps=0))
        self.assertEqual(reordered.allowed_fit_sources, ('fitA', 'fitB'))
        self.assertEqual(reordered.sigma2, state.sigma2)

    def test_zero_contrast_and_no_pair_models_are_explicit_uniform(self):
        for record in (roi(values=(3, 3, 3)), roi(values=(7,))):
            state = fit((record,))
            self.assertEqual(state.fit_info['status'], 'ZERO_CONTRAST_MODEL')
            self.assertEqual(state.sigma2, 0.)
            np.testing.assert_array_equal(state.theta, 0.)
            scores = state.conditional_scores(record.design, record.image_context, 0, pilot(record))
            np.testing.assert_array_equal(scores, [0.] + [1.] * (record.design.n_edges - 1))
            self.assertEqual(state.fit_info['accepted_steps'], 0)

    def test_refitted_no_rna_uses_same_scaler_and_scores_use_only_typed_pilot(self):
        records = (roi(), roi(values=(4, 0, 1), name='A:other'))
        shared = scaler(records)
        adaptive = fit(records, shared); no_rna = fit(records, shared, no_rna=True)
        self.assertEqual(adaptive.scaler.identity, no_rna.scaler.identity)
        self.assertNotEqual(adaptive.identity, no_rna.identity)
        self.assertTrue(no_rna.no_rna)
        self.assertGreater(no_rna.fit_info['accepted_steps'], 0)
        np.testing.assert_array_equal(no_rna.theta[39:], 0.)
        a = adaptive.conditional_scores(records[0].design, records[0].image_context, 1, pilot(records[0], 1))
        b = no_rna.conditional_scores(records[0].design, records[0].image_context, 1, pilot(records[0], 1))
        self.assertTrue(np.all(a[np.arange(len(a)) != 1] > 0)); self.assertEqual(a[1], 0.)
        self.assertLessEqual(np.max(a), np.exp(10.))
        self.assertFalse(np.array_equal(adaptive.theta, no_rna.theta))
        self.assertEqual(b[1], 0.)
        with self.assertRaises(ValueError):
            a.setflags(write=True)
        with self.assertRaises(ValueError):
            adaptive.theta.setflags(write=True)
        invalid = replace(pilot(records[0]), context_identity=records[0].image_context.identity)
        with self.assertRaises(ValueError):
            adaptive.conditional_scores(records[0].design, records[0].image_context, 0, invalid)

    def test_fixed_resource_stops_return_feasible_unresolved_state(self):
        record = roi()
        for options, status in (({'max_steps': 0}, 'MAX_STEPS_UNRESOLVED'),
                                ({'max_seconds': 0}, 'TIME_CAP_UNRESOLVED')):
            state = fit((record,), **options)
            self.assertEqual(state.fit_info['status'], status)
            np.testing.assert_array_equal(state.theta, 0.)
            self.assertTrue(np.isfinite(state.fit_info['gap_bound']))
            self.assertEqual(state.fit_info['accepted_steps'], 0)
        for args in ({'max_steps': 501}, {'max_halvings': 41}, {'max_seconds': 61},
                     {'lambda_m': .002}, {'radius': 11}):
            with self.assertRaises(ValueError):
                MomentFitOptions(**args)

    def test_prepared_training_cap_uses_full_bank_uniform_bound_without_partial_fit(self):
        records = (roi(), roi(name='A:second', values=(4, 0, 1)))
        shared = scaler(records)
        original = learning.features.PreparedPairFeatures.compile
        calls = []

        def compile_once(bundle, *args, **kwargs):
            calls.append(args[0])
            return original(bundle, *args, **kwargs)

        # The first completed pilot advances the artificial clock beyond60s.
        # All scalar normalization was already computed on both full ROIs.
        def clock():
            return 61. if calls else 0.

        with patch.object(learning, 'perf_counter', side_effect=clock), \
                patch.object(learning.features.PreparedPairFeatures, 'compile', autospec=True,
                             side_effect=compile_once):
            state = fit(records, shared)
        self.assertEqual(calls, [0])
        self.assertEqual(state.fit_info['n_pairs'], 12)
        self.assertEqual(state.fit_info['n_compiled_pairs'], 2)
        self.assertEqual(state.fit_info['status'], 'TIME_CAP_UNRESOLVED')
        self.assertEqual(state.fit_info['objective_gradient_evaluations'], 0)
        self.assertIsNone(state.fit_info['normal_cone_residual'])
        self.assertEqual(state.fit_info['certificate_kind'],
                         'complete_bank_bounded_feature_gradient_at_uniform_theta0')
        self.assertAlmostEqual(state.fit_info['loss'], 1.)
        self.assertAlmostEqual(state.fit_info['gap_bound'],
            state.fit_info['gradient_norm_upper_bound'] ** 2 / .002)
        full = fit(records, shared)
        self.assertGreaterEqual(state.fit_info['gap_bound'] + 1e-12,
                                state.fit_info['loss'] - full.fit_info['loss'])
        self.assertEqual(state.sigma2, full.sigma2)
        np.testing.assert_array_equal(state.theta, 0.)

    def test_prepared_training_builds_one_h_bundle_per_roi(self):
        records = (roi(), roi(name='A:second', values=(4, 0, 1)))
        shared = scaler(records)
        original = PreparedContext.__post_init__
        constructors = []

        def prepare(context):
            constructors.append(context)
            return original(context)

        with patch.object(PreparedContext, '__post_init__', autospec=True, side_effect=prepare), \
                patch.object(learning.features, 'prepare_pair_features',
                             wraps=learning.features.prepare_pair_features) as factory:
            state = fit(records, shared, max_steps=0)
        self.assertEqual(len(constructors), len(records))
        self.assertEqual(factory.call_count, len(records))
        self.assertEqual(state.fit_info['n_compiled_pairs'], state.fit_info['n_pairs'])

    def test_shared_scaler_population_boundary_cannot_be_silently_changed(self):
        record = roi(); shared = scaler((record,))
        changed = replace(record, counts=record.counts + 1)
        with self.assertRaises(ValueError):
            fit((changed,), shared)
        with self.assertRaises(ValueError):
            fit_conditional_contrast((record,), shared, allowed_fit_sources=('fitA',),
                held_sources=('fitA',), evidence_kind='constructed')
        with self.assertRaises(ValueError):
            fit_conditional_contrast((record,), shared, allowed_fit_sources=('fitA',),
                held_sources=('heldE',), evidence_kind='scientific', options=MomentFitOptions(max_steps=1))

    def test_missing_isolated_rna_retains_mask_and_never_enters_labels(self):
        base = roi()
        points = np.vstack((base.design.native_grid_xy, [2, 2]))
        design = compile_geometry(base.design.support_ids + ('2x2',), points,
            query_id=base.roi_id, source_group=base.source_group,
            geometry_input_id='invented-with-isolated-row')
        image = HOnlyQueryContext(design.fingerprint, design.support_ids,
            np.vstack((base.image_context.features, np.full((1, 8), 77.))),
            base.image_context.feature_identity, base.image_context.input_identity)
        counts = np.vstack((base.counts, np.full((1, 6), np.nan)))
        observed = np.ones(counts.shape, dtype=bool); observed[-1] = False
        unknown = ContrastTrainingROI(design, image, counts, base.input_ancestry, observed=observed)
        a, b = fit((base,)), fit((unknown,))
        self.assertEqual(a.sigma2, b.sigma2)
        np.testing.assert_array_equal(a.theta, b.theta)
        self.assertEqual(b.fitting_records[0]['n_unobserved_inactive_entries'], 6)
        self.assertIn('observed_mask_hash', b.fitting_records[0])
        self.assertTrue(np.isnan(unknown.counts[-1]).all())
        self.assertFalse(unknown.observed[-1].any())

    def test_no_pickle_exact_recovery_and_tamper_rejection(self):
        WORK.mkdir(parents=True, exist_ok=True)
        record = roi(); state = fit((record,))
        before = state.conditional_scores(record.design, record.image_context, 1, pilot(record, 1))
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            directory = Path(temporary) / 'model'; state.save(directory)
            restored = load_moment_state(directory)
            self.assertEqual(restored.identity, state.identity)
            self.assertEqual(restored.cost, state.cost)
            np.testing.assert_array_equal(restored.theta, state.theta)
            np.testing.assert_array_equal(restored.conditional_scores(record.design,
                record.image_context, 1, pilot(record, 1)), before)
            path = directory / 'model.json'; data = json.loads(path.read_text())
            data['no_rna'] = True; path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_moment_state(directory)
        with self.assertRaises(ValueError):
            object.__setattr__(state, 'theta', np.zeros(260)); state.validate_binding()


if __name__ == '__main__':
    unittest.main()
