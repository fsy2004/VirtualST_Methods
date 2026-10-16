"""Invented-data checks for bounded pilot-only construction and fitting boundary."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_adaptive_v002.contract import AdaptiveCounts, PreparedContext
from virtualst.method_construction_20261016.query_adaptive_v002 import features
from virtualst.method_construction_20261016.query_adaptive_v002.features import (
    ContrastTrainingROI, FeatureScaler, compile_pair_features, edge_h16,
    fit_feature_scaler, pilot_rna13, raw_edge_targets, validate_training_records)

WORK = Path(__file__).resolve().parents[3] / 'work/method_construction_20261016/query_adaptive_v002/features'


def roi(*, source='fitA', name='A:tile', points=None, H=None, counts=None, permutation=None):
    points = ((0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1), (3, 3)) if points is None else points
    xy = np.asarray(points, dtype=np.int64)
    H = np.arange(len(xy) * 8, dtype=float).reshape(len(xy), 8) / 7 if H is None else np.asarray(H)
    counts = np.arange(len(xy) * 6, dtype=np.int64).reshape(len(xy), 6) % 7 if counts is None else np.asarray(counts)
    if permutation is not None:
        xy, H, counts = xy[permutation], H[permutation], counts[permutation]
    design = compile_geometry(tuple(f'{x}x{y}' for x, y in xy), xy,
        query_id=name, source_group=source, geometry_input_id='invented-catalogue:' + name)
    context = HOnlyQueryContext(design.fingerprint, design.support_ids, H,
                               'invented-frozen-PCA8', 'invented-H:' + source)
    ancestry = (InputAncestry(context.input_identity, source),
                InputAncestry('invented-counts:' + source, source, modality='training_truth'))
    return ContrastTrainingROI(design, context, counts, ancestry)


def fit(records):
    return fit_feature_scaler(records, allowed_fit_sources=tuple(sorted({r.source_group for r in records})),
                              held_sources=('heldE',), evidence_kind='constructed')


def pilot(record, index=0, *, values=None):
    prepared = PreparedContext(record.design, record.image_context)
    ids = record.design.edge_ids[index]
    positions = [record.design.support_ids.index(v) for v in ids]
    return AdaptiveCounts(record.design.fingerprint, ids, SIX_GENE_IDS,
        record.counts[positions] if values is None else values,
        prepared.identity, 'invented-request:' + str(index), 'pilot')


class AdaptiveFeatureChecks(unittest.TestCase):
    def test_prepared_pair_matches_raw_all_pilots_native_permutation_and_modes(self):
        records = (roi(), roi(points=tuple((r, c) for r in range(4) for c in range(4))))
        for record in records:
            state = fit((record,)); prepared = PreparedContext(record.design, record.image_context)
            bundle = features.prepare_pair_features(prepared, state)
            self.assertIs(bundle.prepared, prepared); self.assertIs(bundle.scaler, state)
            for index in range(record.design.n_edges):
                for no_rna in (False, True):
                    observation = pilot(record, index)
                    raw = compile_pair_features(record.design, record.image_context, index,
                                                observation, state, no_rna=no_rna)
                    compiled = bundle.compile(index, observation, no_rna=no_rna)
                    np.testing.assert_array_equal(raw[0], compiled[0]); self.assertEqual(raw[1:], compiled[1:])
        original = records[0]
        permuted = roi(permutation=np.asarray([6, 4, 2, 0, 5, 3, 1])); state = fit((original,))
        first = features.prepare_pair_features(PreparedContext(original.design, original.image_context), state)
        second = features.prepare_pair_features(PreparedContext(permuted.design, permuted.image_context), state)
        for index in range(original.design.n_edges):
            np.testing.assert_array_equal(first.compile(index, pilot(original, index))[0],
                                          second.compile(index, pilot(permuted, index))[0])

    def test_prepared_pair_repeated_calls_need_no_context_constructor_or_full_hash(self):
        record = roi(); state = fit((record,)); observation = pilot(record)
        bundle = features.prepare_pair_features(PreparedContext(record.design, record.image_context), state)
        expected = compile_pair_features(record.design, record.image_context, 0, observation, state)
        with patch.object(features, 'PreparedContext', side_effect=AssertionError('reprepared context')), \
                patch.object(features, '_hash', side_effect=AssertionError('rehashed state')):
            for no_rna in (False, True):
                result = bundle.compile(0, observation, no_rna=no_rna)
                self.assertEqual(result[0].shape, (record.design.n_edges, 260))
            np.testing.assert_array_equal(bundle.compile(0, observation)[0], expected[0])
            self.assertEqual(bundle.compile(0, observation)[1:], expected[1:])
            with self.assertRaisesRegex(AssertionError, 'reprepared context'):
                compile_pair_features(record.design, record.image_context, 0, observation, state)

    def test_prepared_pair_binding_immutability_and_exact_typed_pilot_checks(self):
        record = roi(); state = fit((record,)); observation = pilot(record)
        for name in ('_bounded_h', '_geometry'):
            bundle = features.prepare_pair_features(PreparedContext(record.design, record.image_context), state)
            value = getattr(bundle, name)
            with self.assertRaises(ValueError):
                value.setflags(write=True)
            object.__setattr__(bundle, name, value.copy())
            with self.assertRaises(ValueError):
                bundle.compile(0, observation)
        bundle = features.prepare_pair_features(PreparedContext(record.design, record.image_context), state)
        wrong = replace(observation, context_identity=record.image_context.identity)
        with self.assertRaises(ValueError):
            bundle.compile(0, wrong)
        with self.assertRaises(ValueError):
            bundle.compile(True, observation)
        with self.assertRaises(TypeError):
            bundle.compile(0, record.counts)
        object.__setattr__(bundle.prepared.image_context, 'features', bundle.prepared.image_context.features.copy())
        with self.assertRaises(ValueError):
            bundle.compile(0, observation)
        # The public raw route keeps the fresh full identity check at ingress.
        object.__setattr__(record.image_context, 'features', record.image_context.features + 1)
        with self.assertRaises(ValueError):
            compile_pair_features(record.design, record.image_context, 0, observation, state)

    def test_prepared_pair_current_pilot_only_no_rna_and_inactive_unknowns(self):
        original = roi(); observed = original.observed.copy(); counts = original.counts.copy()
        isolated = original.design.support_ids.index('3x3'); observed[isolated] = False; counts[isolated] = np.nan
        record = replace(original, counts=counts, observed=observed); state = fit((record,))
        bundle = features.prepare_pair_features(PreparedContext(record.design, record.image_context), state)
        first = pilot(record); second = pilot(record, values=np.full((2, 6), 54321))
        adaptive1 = bundle.compile(0, first); adaptive2 = bundle.compile(0, second)
        self.assertTrue(np.any(adaptive1[0][:, 39:] != adaptive2[0][:, 39:]))
        np.testing.assert_array_equal(adaptive1[0][:, :39], adaptive2[0][:, :39])
        no_rna1 = bundle.compile(0, first, no_rna=True); no_rna2 = bundle.compile(0, second, no_rna=True)
        np.testing.assert_array_equal(no_rna1[0], no_rna2[0]); np.testing.assert_array_equal(no_rna1[0][:, 39:], 0)
        np.testing.assert_array_equal(bundle.compile(0, first)[0], adaptive1[0])
        self.assertTrue(np.isnan(record.counts[isolated]).all())

    def test_raw_count_target_and_symmetric_molecular_features(self):
        record = roi()
        u, v = record.design.edges.T
        A = record.counts[:, 0] + record.counts[:, 1]
        B = record.counts[:, 2] + record.counts[:, 3] + record.counts[:, 4] + record.counts[:, 5]
        np.testing.assert_array_equal(raw_edge_targets(record.design, record.counts),
                                      (A[u] * B[v] + A[v] * B[u]) / 2)
        p = pilot(record)
        expected = np.r_[np.log1p(p.counts.sum(axis=0)),
                         np.log1p(np.abs(p.counts[0] - p.counts[1])),
                         np.log1p(raw_edge_targets(record.design, record.counts)[0])]
        np.testing.assert_allclose(pilot_rna13(p), expected, rtol=0, atol=1e-15)
        swapped = replace(p, endpoint_ids=p.endpoint_ids[::-1], counts=p.counts[::-1])
        np.testing.assert_array_equal(pilot_rna13(swapped), pilot_rna13(p))

    def test_train_scaling_uses_source_equal_roi_uniform_edges_not_pooling(self):
        records = (roi(name='A:one', points=((0, 0), (0, 1)), H=np.full((2, 8), 0.),
                       counts=np.ones((2, 6), dtype=int)),
                   roi(name='A:many', H=np.full((7, 8), 4.), counts=np.full((7, 6), 3)),
                   roi(source='fitB', name='B:one', points=((0, 0), (0, 1)),
                       H=np.full((2, 8), 10.), counts=np.full((2, 6), 7)))
        state = fit(records)
        np.testing.assert_allclose(state.h_mean[:8], 6., rtol=0, atol=1e-14)
        np.testing.assert_allclose(state.h_scale[:8], np.sqrt(18.), rtol=0, atol=1e-14)
        self.assertEqual(state.h_zero_columns, tuple(range(8, 16)))
        np.testing.assert_array_equal(state.h_scale[8:], 1.)
        expected_rna = .25 * np.log1p(2) + .25 * np.log1p(6) + .5 * np.log1p(14)
        np.testing.assert_allclose(state.rna_mean[:6], expected_rna, rtol=0, atol=1e-14)
        self.assertEqual(state.rna_zero_columns, tuple(range(6, 12)))
        self.assertEqual([r['original_risk_weight'] for r in state.fitting_records], [.25, .25, .5])
        self.assertEqual(len(state.fitting_records), 3)

    def test_equation260_geometry_interaction_and_norm(self):
        record = roi(); state = fit((record,)); index = 1
        X, names, identity = compile_pair_features(record.design, record.image_context, index,
                                                  pilot(record, index), state)
        values = X * np.sqrt(260)
        self.assertEqual(X.shape, (3, 260)); self.assertEqual(len(set(names)), 260)
        self.assertTrue(identity); np.testing.assert_allclose(values[:, 0], 1.)
        h_raw = edge_h16(record.design, record.image_context)
        standardized = (h_raw - state.h_mean) / state.h_scale
        h = standardized / np.sqrt(1 + standardized ** 2)
        np.testing.assert_allclose(values[:, 1:17], np.broadcast_to(h[index], (3, 16)))
        np.testing.assert_allclose(values[:, 17:33], h)
        np.testing.assert_allclose(values[:, 33], [0, 1, 0])
        np.testing.assert_allclose(values[:, 37], 6 / 16)  # isolated catalogue vertex excluded
        np.testing.assert_allclose(values[:, 38], 3 / 24)
        np.testing.assert_allclose(values[:, 52:].reshape(3, 16, 13),
                                   h[:, :, None] * values[:, 39:52, None].transpose(0, 2, 1))
        self.assertTrue(np.all(np.linalg.norm(X, axis=1) <= 1))
        for value in (X, state.h_mean, state.h_scale, state.rna_mean, state.rna_scale, record.counts):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_no_rna_zeros_all221_columns_and_ignores_pilot_values(self):
        record = roi(); state = fit((record,))
        p1 = pilot(record); p2 = pilot(record, values=np.full((2, 6), 9000))
        X1, names1, identity1 = compile_pair_features(record.design, record.image_context, 0, p1, state, no_rna=True)
        X2, names2, identity2 = compile_pair_features(record.design, record.image_context, 0, p2, state, no_rna=True)
        np.testing.assert_array_equal(X1, X2); np.testing.assert_array_equal(X1[:, 39:], 0.)
        self.assertEqual(names1, names2); self.assertEqual(identity1, identity2)
        adaptive = compile_pair_features(record.design, record.image_context, 0, p2, state)[0]
        np.testing.assert_array_equal(adaptive[:, :39], X1[:, :39])
        self.assertTrue(np.any(adaptive[:, 39:] != 0))

    def test_nonpilot_count_changes_never_enter_deployment_features(self):
        original = roi(); state = fit((original,)); counts = original.counts.copy()
        outside = [i for i, v in enumerate(original.design.support_ids)
                   if v not in original.design.edge_ids[0]]
        counts[outside] = 17000
        changed = replace(original, counts=counts)
        self.assertFalse(np.array_equal(raw_edge_targets(original.design, original.counts),
                                        raw_edge_targets(changed.design, changed.counts)))
        first = compile_pair_features(original.design, original.image_context, 0, pilot(original), state)
        second = compile_pair_features(changed.design, changed.image_context, 0, pilot(changed), state)
        np.testing.assert_array_equal(first[0], second[0]); self.assertEqual(first[1:], second[1:])

    def test_native_support_permutation_and_endpoint_order_invariance(self):
        original = roi(); permuted = roi(permutation=np.asarray([6, 4, 2, 0, 5, 3, 1]))
        state = fit((original,))
        self.assertEqual(original.design.edge_ids, permuted.design.edge_ids)
        for index in range(original.design.n_edges):
            a = compile_pair_features(original.design, original.image_context, index, pilot(original, index), state)[0]
            b = compile_pair_features(permuted.design, permuted.image_context, index, pilot(permuted, index), state)[0]
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(raw_edge_targets(original.design, original.counts),
                                      raw_edge_targets(permuted.design, permuted.counts))

    def test_only_typed_exact_pilot_and_frozen_pca_schema_are_accepted(self):
        record = roi(); state = fit((record,)); p = pilot(record)
        malformed = (replace(p, context_identity=record.image_context.identity),
                     replace(p, request_identity='invented-other', stage='final'),
                     replace(p, endpoint_ids=p.endpoint_ids[::-1], counts=p.counts[::-1]))
        for bad in malformed:
            with self.assertRaises(ValueError):
                compile_pair_features(record.design, record.image_context, 0, bad, state)
        with self.assertRaises(TypeError):
            compile_pair_features(record.design, record.image_context, 0, record.counts, state)
        changed_h = replace(record.image_context, feature_identity='different-PCA')
        changed = replace(record, image_context=changed_h)
        with self.assertRaises(ValueError):
            compile_pair_features(changed.design, changed.image_context, 0, pilot(changed), state)

    def test_training_rejects_missing_wrong_counts_ancestry_roles_and_empty_edges(self):
        record = roi()
        for values in (record.counts[:-1], record.counts[:, :-1], record.counts + .5,
                       record.counts.astype(complex), -np.ones_like(record.counts),
                       np.full_like(record.counts, np.inf, dtype=float)):
            with self.assertRaises(ValueError):
                replace(record, counts=values)
        for changes in ({'role': 'evaluation'}, {'input_ancestry': record.input_ancestry[:1]},
                        {'input_ancestry': (InputAncestry('other-H', 'fitA'), record.input_ancestry[1])},
                        {'input_ancestry': (InputAncestry(record.image_context.input_identity, 'heldE'), record.input_ancestry[1])}):
            with self.assertRaises(ValueError):
                replace(record, **changes)
        with self.assertRaises(ValueError):
            roi(points=((0, 0), (3, 3)))

    def test_isolated_unknowns_preserve_original_catalogue_mask_and_raw_state(self):
        original = roi(); counts = original.counts.copy()
        observed = np.ones_like(counts, dtype=bool)
        isolated = original.design.support_ids.index('3x3')
        counts[isolated] = np.nan; observed[isolated] = False
        unknown = replace(original, counts=counts, observed=observed)
        self.assertEqual(unknown.design.support_ids, original.design.support_ids)
        self.assertEqual(unknown.design.fingerprint, original.design.fingerprint)
        self.assertEqual(unknown.image_context.features.shape, (7, 8))
        self.assertTrue(np.isnan(unknown.counts[isolated]).all())
        self.assertFalse(unknown.observed[isolated].any())
        np.testing.assert_array_equal(unknown.observed[:isolated], True)
        np.testing.assert_array_equal(raw_edge_targets(unknown.design, unknown.counts),
                                      raw_edge_targets(original.design, original.counts))
        np.testing.assert_array_equal(raw_edge_targets(unknown.design, unknown.counts, unknown.observed),
                                      raw_edge_targets(original.design, original.counts))
        with self.assertRaises(ValueError):
            unknown.observed.setflags(write=True)

    def test_missing_active_entry_or_undeclared_unknown_hard_fails(self):
        original = roi(); counts = original.counts.copy()
        isolated = original.design.support_ids.index('3x3')
        counts[isolated] = np.nan
        with self.assertRaises(ValueError):
            replace(original, counts=counts)
        for column in range(6):
            observed = original.observed.copy(); observed[0, column] = False
            with self.assertRaises(ValueError):
                replace(original, observed=observed)
            with self.assertRaises(ValueError):
                raw_edge_targets(original.design, original.counts, observed)
            invalid = original.counts.copy(); invalid[0, column] = np.nan
            with self.assertRaises(ValueError):
                raw_edge_targets(original.design, invalid)
        for observed in (np.ones((7, 6), dtype=int), np.ones((7, 5), dtype=bool)):
            with self.assertRaises(ValueError):
                replace(original, observed=observed)
        observed = original.observed.copy(); observed[isolated] = False
        counts[isolated] = np.inf
        with self.assertRaises(ValueError):
            replace(original, counts=counts, observed=observed)

    def test_isolated_unknown_values_never_enter_scalers_or_pilot_features(self):
        original = roi(); counts = original.counts.copy(); observed = original.observed.copy()
        isolated = original.design.support_ids.index('3x3')
        counts[isolated] = np.nan; observed[isolated] = False
        unknown = replace(original, counts=counts, observed=observed)
        placeholder = unknown.counts.copy(); placeholder[isolated] = 123456
        changed = replace(unknown, counts=placeholder)
        first, second = fit((unknown,)), fit((changed,))
        for name in ('h_mean', 'h_scale', 'rna_mean', 'rna_scale'):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertNotEqual(unknown.identity, changed.identity)
        self.assertNotEqual(first.identity, second.identity)
        a = compile_pair_features(unknown.design, unknown.image_context, 0, pilot(unknown), first)
        b = compile_pair_features(changed.design, changed.image_context, 0, pilot(changed), first)
        np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1:], b[1:])

    def test_observed_mask_hash_is_persisted_and_binds_exact_fitting_population(self):
        original = roi(); observed = original.observed.copy()
        isolated = original.design.support_ids.index('3x3'); observed[isolated] = False
        masked = replace(original, observed=observed); state = fit((masked,))
        common = dict(allowed_fit_sources=('fitA',), held_sources=('heldE',), evidence_kind='constructed')
        self.assertNotEqual(masked.identity, original.identity)
        self.assertNotEqual(state.fitting_records[0]['observed_hash'],
                            fit((original,)).fitting_records[0]['observed_hash'])
        with self.assertRaises(ValueError):
            state.validate_records((original,), **common)
        counts = masked.counts.copy(); counts[isolated] = np.nan
        unknown = replace(masked, counts=counts); unknown_state = fit((unknown,))
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            path = unknown_state.save(Path(temporary) / 'masked-scaler')
            restored = FeatureScaler.load(path.parent)
            self.assertEqual(restored.identity, unknown_state.identity)
            self.assertEqual(restored.fitting_records[0]['observed_hash'],
                             unknown_state.fitting_records[0]['observed_hash'])
            restored.validate_records((unknown,), **common)
            with self.assertRaises(ValueError):
                restored.validate_records((masked,), **common)

    def test_training_boundary_duplicate_and_exact_bank_scaler_binding(self):
        record = roi(); state = fit((record,))
        common = dict(allowed_fit_sources=('fitA',), held_sources=('heldE',), evidence_kind='constructed')
        self.assertEqual(validate_training_records((record,), **common), (record,))
        for records, boundary in (((record, record), common),
            ((record,), dict(common, held_sources=('fitA',))),
            ((record,), dict(common, allowed_fit_sources=('fitA', 'fitB'))),
            ((record,), dict(common, evidence_kind='unreported'))):
            with self.assertRaises(ValueError):
                validate_training_records(records, **boundary)
        changed = replace(record, counts=record.counts + 1)
        with self.assertRaises(ValueError):
            state.validate_records((changed,), **common)
        object.__setattr__(state, 'allowed_fit_sources', ('heldE',))
        with self.assertRaises(ValueError):
            state.validate_binding()

    def test_zero_columns_are_exact_and_large_deployment_features_stay_bounded(self):
        record = roi(H=np.ones((7, 8)), counts=np.zeros((7, 6), dtype=int))
        state = fit((record,))
        self.assertEqual(state.h_zero_columns, tuple(range(16)))
        self.assertEqual(state.rna_zero_columns, tuple(range(13)))
        np.testing.assert_array_equal(state.h_scale, 1.)
        changed = replace(record, image_context=replace(record.image_context, features=np.full((7, 8), 1e200)))
        X = compile_pair_features(changed.design, changed.image_context, 0, pilot(changed), state)[0]
        self.assertTrue(np.isfinite(X).all()); self.assertLessEqual(np.max(np.linalg.norm(X, axis=1)), 1)

    def test_no_pickle_roundtrip_reproduces_features_and_detects_tampering(self):
        record = roi(); state = fit((record,)); WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            directory = Path(temporary) / 'state'; path = state.save(directory)
            restored = FeatureScaler.load(directory)
            self.assertEqual(state.identity, restored.identity)
            a = compile_pair_features(record.design, record.image_context, 0, pilot(record), state)
            b = compile_pair_features(record.design, record.image_context, 0, pilot(record), restored)
            np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1:], b[1:])
            metadata = json.loads(path.read_text(encoding='utf-8')); metadata['held_sources'] = ['fitA']
            path.write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaises(ValueError):
                FeatureScaler.load(directory)
            other = Path(temporary) / 'other'; state.save(other)
            arrays = other / 'scaler.npz'; raw = bytearray(arrays.read_bytes()); raw[-1] ^= 1
            arrays.write_bytes(raw)
            with self.assertRaises(ValueError):
                FeatureScaler.load(other)


if __name__ == '__main__':
    unittest.main()
