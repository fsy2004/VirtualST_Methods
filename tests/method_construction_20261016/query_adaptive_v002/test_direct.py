"""Lawful invented native H/count fields; no scientific inputs or fitting."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_adaptive_v002.contract import AdaptiveCounts, PreparedContext
from virtualst.method_construction_20261016.query_adaptive_v002.features import (
    ContrastTrainingROI, fit_feature_scaler, raw_edge_targets)
from virtualst.method_construction_20261016.query_adaptive_v002.learning import (
    MomentFitOptions, fit_conditional_contrast)
from virtualst.method_construction_20261016.query_adaptive_v002.inference import (
    final_endpoint_sets, reconstruct_final)
from virtualst.method_construction_20261016.query_adaptive_v002.direct import (
    AdaptiveDirectROI, DirectState, DIRECT_FEATURE_NAMES, compile_direct_features,
    fit_direct, load_direct_state)


WORK = Path(__file__).resolve().parents[3] / 'work/method_construction_20261016/query_adaptive_v002/direct'


def training(name, source='A', level=1, *, kind='matching', permutation=None):
    points = ((0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1), (2, 2))
    if kind == 'census':
        points = ((0, 0), (1, 0), (2, 0), (3, 0))
    if kind == 'single':
        points = ((0, 0), (1, 0))
    xy = np.asarray(points, dtype=np.int64)
    H = np.asarray([[x + y / 3 + k / 7 + (x * y + 1) * k / 19
                     for k in range(8)] for x, y in xy])
    counts = (np.arange(len(points) * 6).reshape(-1, 6) + level) % (5 + level)
    if permutation is not None:
        xy, H, counts = xy[permutation], H[permutation], counts[permutation]
    design = compile_geometry(tuple(f'{x}x{y}' for x, y in xy), xy,
        query_id=name, source_group=source, geometry_input_id='invented-catalogue:' + name)
    image = HOnlyQueryContext(design.fingerprint, design.support_ids, H,
        'invented-frozen-PCA8', 'invented-H:' + name)
    return ContrastTrainingROI(design=design, image_context=image, counts=counts,
        input_ancestry=(InputAncestry(image.input_identity, source),
            InputAncestry('invented-counts:' + name, source, modality='training_truth')))


def observation(record, prepared, ids):
    positions = {v: row for row, v in enumerate(record.design.support_ids)}
    return AdaptiveCounts(record.design.fingerprint, tuple(ids), SIX_GENE_IDS,
        record.counts[[positions[v] for v in ids]], prepared.identity,
        'invented-final:' + record.roi_id, 'final')


def predictions(record, policy, no_rna, ids=None):
    p = PreparedContext(record.design, record.image_context)
    ids = final_endpoint_sets(p)[0] if ids is None else tuple(ids)
    counts = observation(record, p, ids)
    adaptive = reconstruct_final(p, counts, lambda i, pilot:
        policy.conditional_scores(p.design, p.image_context, i, pilot))
    reference = reconstruct_final(p, counts, lambda i, pilot:
        no_rna.conditional_scores(p.design, p.image_context, i, pilot))
    return p, counts, adaptive, reference


def direct_record(record, policy, no_rna):
    p = PreparedContext(record.design, record.image_context)
    Z, probabilities = [], []
    for ids in final_endpoint_sets(p):
        context, counts, adaptive, reference = predictions(record, policy, no_rna, ids)
        z, _, _ = compile_direct_features(context, counts, adaptive, reference, policy)
        Z.append(z); probabilities.append(adaptive.probability)
    return AdaptiveDirectROI(p, np.asarray(Z), np.asarray(probabilities),
        float(raw_edge_targets(record.design, record.counts).mean()), record.input_ancestry,
        policy_identity=policy.identity)


class AdaptiveDirectChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training_rows = (training('A1', level=1), training('A2', level=3),
                             training('B1', 'B', 5))
        shared = fit_feature_scaler(cls.training_rows, allowed_fit_sources=('A', 'B'),
            held_sources=('held',), evidence_kind='constructed')
        state = fit_conditional_contrast(cls.training_rows, shared,
            allowed_fit_sources=('A', 'B'), held_sources=('held',),
            evidence_kind='constructed', options=MomentFitOptions(max_steps=0))
        theta = np.zeros(260); theta[17] = 5.; theta[70] = 7.
        cls.policy = replace(state, theta=theta)
        cls.no_rna = fit_conditional_contrast(cls.training_rows, shared,
            allowed_fit_sources=('A', 'B'), held_sources=('held',),
            evidence_kind='constructed', no_rna=True, options=MomentFitOptions(max_steps=0))
        cls.rows = tuple(direct_record(r, cls.policy, cls.no_rna) for r in cls.training_rows)

    def fit(self, rows=None, **kwargs):
        rows = self.rows if rows is None else rows
        return fit_direct(rows, allowed_fit_sources=tuple(sorted({
            r.prepared.design.source_group for r in rows})), held_sources=('held',), **kwargs)

    def test_native387_layout_raw_six_genes_masks_products_and_actual_p(self):
        record = self.training_rows[0]
        p, counts, adaptive, reference = predictions(record, self.policy, self.no_rna)
        z, names, identity = compile_direct_features(p, counts, adaptive, reference, self.policy)
        self.assertEqual(len(names), 387); self.assertEqual(len(set(names)), 387)
        self.assertEqual(names, DIRECT_FEATURE_NAMES); self.assertEqual(z[362], adaptive.probability)
        self.assertEqual(identity, self.rows[0].feature_identity)
        self.assertFalse(z.flags.writeable)
        with self.assertRaises(ValueError):
            z.setflags(write=True)
        # Fixed native slots preserve every raw gene, including the sixth gene.
        slots = {v: 4 * int(v.split('x')[1]) + int(v.split('x')[0]) for v in record.design.support_ids}
        for row, v in enumerate(counts.endpoint_ids):
            np.testing.assert_array_equal(z[161:257].reshape(16, 6)[slots[v]], counts.counts[row])
        self.assertEqual(z[129 + slots['2x2']], 1.)  # isolated catalogue vertex retained
        self.assertEqual(z[145 + slots['2x2']], 0.)  # never an assay/padding choice
        values = raw_edge_targets(record.design, record.counts)
        for e, (u, v) in enumerate(record.design.edge_ids):
            x1, y1 = (int(a) for a in u.split('x')); x2, y2 = (int(a) for a in v.split('x'))
            slot = 3 * y1 + min(x1, x2) if y1 == y2 else 12 + 4 * min(y1, y2) + x1
            self.assertEqual(z[257 + slot], 1.)
            self.assertEqual(z[336 + slot], adaptive.coefficients[e])
            self.assertEqual(z[305 + slot], values[e] if e in adaptive.observed_edge_indices else 0.)
            wanted = np.mean([adaptive.conditional_scores[i][e]
                              for i in adaptive.observed_edge_indices if i != e])
            self.assertAlmostEqual(z[363 + slot], wanted, places=14)
        self.assertEqual(z[329], adaptive.value); self.assertEqual(z[330], reference.value)
        self.assertGreater(np.ptp(self.rows[0].p), 1e-5)

    def test_native_row_permutation_and_unobserved_count_invariance(self):
        record = self.training_rows[0]
        args = predictions(record, self.policy, self.no_rna)
        z = compile_direct_features(*args, self.policy)[0]
        changed = record.counts.copy()
        for row, v in enumerate(record.design.support_ids):
            if v not in args[1].endpoint_ids:
                changed[row] = 1234
        other = replace(record, counts=changed)
        np.testing.assert_array_equal(compile_direct_features(
            *predictions(other, self.policy, self.no_rna, args[1].endpoint_ids), self.policy)[0], z)
        permuted = training('A1-permuted', permutation=np.asarray([6, 3, 1, 5, 0, 4, 2]))
        pz = compile_direct_features(*predictions(permuted, self.policy, self.no_rna,
            args[1].endpoint_ids), self.policy)[0]
        np.testing.assert_array_equal(pz, z)

    def test_supplied_scores_coefficients_probability_and_observation_are_checked(self):
        p, counts, adaptive, reference = predictions(self.training_rows[0], self.policy, self.no_rna)
        wrong_scores = dict(adaptive.conditional_scores)
        first = adaptive.observed_edge_indices[0]
        wrong_scores[first] = wrong_scores[first].copy()
        wrong_scores[first][(first + 1) % p.design.n_edges] *= 2
        for wrong in (replace(adaptive, probability=adaptive.probability * .9),
                      replace(adaptive, conditional_scores=wrong_scores),
                      replace(adaptive, coefficients=adaptive.coefficients[::-1])):
            with self.assertRaises(ValueError):
                compile_direct_features(p, counts, wrong, reference, self.policy)
        with self.assertRaises(ValueError):
            compile_direct_features(p, counts, adaptive, replace(reference, value=reference.value + 1), self.policy)
        with self.assertRaises(ValueError):
            compile_direct_features(p, counts, adaptive, reference, self.no_rna)
        with self.assertRaises(ValueError):
            compile_direct_features(p, replace(counts, context_identity='wrong-H'), adaptive, reference, self.policy)

    def test_normal_equation_gradient_uses_actual_nonuniform_p_source_and_ROI_weights(self):
        model = self.fit(block_size=1)
        expected_mean = sum(w * (r.p @ r.Z) for r, w in zip(self.rows, (.25, .25, .5)))
        expected_mean[0] = 0.
        np.testing.assert_allclose(model.mean, expected_mean, rtol=1e-14, atol=1e-13)
        uniform_mean = sum(w * r.Z.mean(axis=0) for r, w in zip(self.rows, (.25, .25, .5)))
        self.assertGreater(np.max(np.abs(model.mean[1:] - uniform_mean[1:])), .001)
        gradient = model.coefficients.copy(); gradient[0] = 0.
        for r, w in zip(self.rows, (.25, .25, .5)):
            X = (r.Z - model.mean) / model.scale
            gradient += X.T @ (w * r.p * (X @ model.coefficients - r.target_T))
        np.testing.assert_allclose(gradient, 0., atol=1e-9)
        other = self.fit(block_size=128)
        np.testing.assert_allclose(model.coefficients, other.coefficients, rtol=1e-9, atol=1e-9)
        self.assertEqual(model.cost['closed_solves'], 1)
        self.assertAlmostEqual(model.cost['loss_mass'], 1.)
        self.assertEqual(model.metadata['policy_identities'], (self.policy.identity,))
        np.testing.assert_array_equal(model.metadata['fitting_records'][0]['actual_p'], self.rows[0].p)

    def test_census_original_scaler_mass_zero_loss_and_defined_moment_features(self):
        census = training('B-census', 'B', 80, kind='census')
        row = direct_record(census, self.policy, self.no_rna)
        model = self.fit((self.rows[0], row))
        expected_mean = .5 * (self.rows[0].p @ self.rows[0].Z) + .5 * row.Z[0]
        expected_mean[0] = 0.
        np.testing.assert_allclose(model.mean, expected_mean, atol=1e-13)
        self.assertEqual(model.cost['loss_mass'], .5); self.assertEqual(model.cost['census_mass'], .5)
        self.assertGreater(np.count_nonzero(row.Z[0, 363:]), 0)
        X = (self.rows[0].Z - model.mean) / model.scale
        gradient = model.coefficients.copy(); gradient[0] = 0.
        gradient += X.T @ (.5 * self.rows[0].p * (X @ model.coefficients - self.rows[0].target_T))
        np.testing.assert_allclose(gradient, 0., atol=1e-9)

    def test_all_census_no_solve_N1_empty_mean_and_policy_independent_knownT(self):
        training_row = training('single', 'A', 2, kind='single')
        row = direct_record(training_row, self.policy, self.no_rna)
        model = self.fit((row,))
        np.testing.assert_array_equal(row.Z[:, 363:], 0.)
        np.testing.assert_array_equal(model.coefficients, np.zeros(387))
        self.assertEqual(model.cost['closed_solves'], 0); self.assertEqual(model.cost['loss_mass'], 0)
        p, counts, _, _ = predictions(training_row, self.policy, self.no_rna)
        # Neither supplied predictions nor the policy are touched by census wrappers.
        self.assertEqual(model.predict(p, counts, object(), object(), object()), row.target_T)
        self.assertEqual(model.predict_range(p, counts, object(), object(), object()), row.target_T)

    def test_raw_regression_and_optional_projection_are_separate_zero_fit_outputs(self):
        model = self.fit()
        args = predictions(self.training_rows[0], self.policy, self.no_rna)
        observed_values = raw_edge_targets(self.training_rows[0].design,
            self.training_rows[0].counts)[list(args[2].observed_edge_indices)]
        for value, projected in ((-50., min(observed_values)), (1e6, max(observed_values))):
            beta = np.zeros(387); beta[0] = value
            modified = replace(model, coefficients=beta)
            self.assertEqual(modified.predict(*args, self.policy), value)
            self.assertEqual(modified.predict_range(*args, self.policy), projected)
            self.assertEqual(modified.cost, model.cost)

    def test_record_probability_support_order_ancestry_and_fit_boundaries(self):
        r = self.rows[0]
        wrong = r.p.copy(); wrong[0] += .01
        with self.assertRaises(ValueError):
            replace(r, p=wrong)
        with self.assertRaises(ValueError):
            replace(r, Z=r.Z[::-1], p=r.p[::-1])
        with self.assertRaises(ValueError):
            replace(r, input_ancestry=(r.input_ancestry[1],))
        for records, allowed, held in (([r], ('A',), ('A',)), ([r, r], ('A',), ()),
                ([r], ('B',), ()), ([r], ('A', 'B'), ()), ([r], 'A', ())):
            with self.assertRaises(ValueError):
                fit_direct(records, allowed_fit_sources=allowed, held_sources=held)
        with self.assertRaises(ValueError):
            fit_direct([replace(r, policy_identity='')], allowed_fit_sources=('A',),
                held_sources=(), evidence_kind='scientific')
        model = self.fit()
        with self.assertRaises(ValueError):
            model.predict_features(r.Z, feature_identity='wrong-schema')
        with self.assertRaises(ValueError):
            model.predict(*predictions(self.training_rows[0], self.policy, self.no_rna),
                replace(self.policy, theta=np.zeros(260)))

    def test_no_pickle_roundtrip_exact_identity_cost_ancestry_and_tamper(self):
        model = self.fit()
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            folder = Path(temp) / 'state'; model.save(folder)
            other = load_direct_state(folder)
            self.assertEqual(other.identity, model.identity)
            self.assertEqual(other.metadata, model.metadata)
            np.testing.assert_array_equal(other.predict_features(self.rows[0].Z,
                feature_identity=self.rows[0].feature_identity), model.predict_features(self.rows[0].Z,
                feature_identity=self.rows[0].feature_identity))
            np.testing.assert_array_equal(other.scale, model.scale)
            self.assertEqual(DirectState.load(folder).identity, model.identity)
            meta = folder / 'model.json'; data = json.loads(meta.read_text(encoding='utf-8'))
            data['metadata']['lambda'] = .5
            meta.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_direct_state(folder)
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            folder = Path(temp) / 'state'; model.save(folder)
            path = folder / 'arrays.npz'; blob = bytearray(path.read_bytes()); blob[-1] ^= 1
            path.write_bytes(blob)
            with self.assertRaises(ValueError):
                load_direct_state(folder)

    def test_bound_record_and_state_replacements_are_detected(self):
        r = replace(self.rows[0])
        with self.assertRaises(ValueError):
            r.p.setflags(write=True)
        object.__setattr__(r, 'p', r.p.copy())
        with self.assertRaises(ValueError):
            self.fit((r,))
        r = replace(self.rows[0], input_ancestry=tuple(replace(a) for a in self.rows[0].input_ancestry))
        object.__setattr__(r.input_ancestry[1], 'source_group', 'held')
        with self.assertRaises(ValueError):
            self.fit((r,))
        model = self.fit()
        with self.assertRaises(ValueError):
            model.scale.setflags(write=True)
        with self.assertRaises(TypeError):
            model.metadata['cost']['closed_solves'] = 100
        object.__setattr__(model, 'coefficients', np.zeros(387))
        with self.assertRaises(ValueError):
            model.predict_features(self.rows[0].Z, feature_identity=self.rows[0].feature_identity)

    def test_prepared_policy_matches_raw_direct_without_repreparation(self):
        model = self.fit()
        records = (self.training_rows[0], training('prepared-census', 'A', 5, kind='census'),
                   training('prepared-N1', 'A', 2, kind='single'))
        for record in records:
            prepared = PreparedContext(record.design, record.image_context)
            # Raw numerical baselines precede preparation and the constructor guard.
            baseline = []
            for ids in final_endpoint_sets(prepared):
                counts = observation(record, prepared, ids)
                adaptive = reconstruct_final(prepared, counts, lambda i, pilot:
                    self.policy.conditional_scores(prepared.design, prepared.image_context, i, pilot))
                reference = reconstruct_final(prepared, counts, lambda i, pilot:
                    self.no_rna.conditional_scores(prepared.design, prepared.image_context, i, pilot))
                args = (prepared, counts, adaptive, reference)
                compiled = compile_direct_features(*args, self.policy)
                baseline.append((counts, adaptive, reference, compiled,
                    model.predict(*args, self.policy), model.predict_range(*args, self.policy)))
            policy = self.policy.prepare_policy(prepared)
            no_rna = self.no_rna.prepare_policy(prepared)
            self.assertEqual(policy.identity, self.policy.identity)
            self.assertIs(policy.prepared, prepared)
            with mock.patch.object(PreparedContext, '__post_init__',
                    side_effect=AssertionError('PreparedContext must not be reconstructed')):
                for counts, raw, raw_reference, raw_compiled, raw_value, raw_range in baseline:
                    adaptive = reconstruct_final(prepared, counts, policy)
                    reference = reconstruct_final(prepared, counts, no_rna)
                    self.assertEqual(adaptive.probability, raw.probability)
                    self.assertEqual(adaptive.value, raw.value)
                    np.testing.assert_array_equal(adaptive.coefficients, raw.coefficients)
                    self.assertEqual(reference.value, raw_reference.value)
                    for i in raw.conditional_probabilities:
                        np.testing.assert_array_equal(adaptive.conditional_probabilities[i],
                                                      raw.conditional_probabilities[i])
                        np.testing.assert_array_equal(adaptive.conditional_scores[i], raw.conditional_scores[i])
                    args = (prepared, counts, adaptive, reference)
                    z, names, identity = compile_direct_features(*args, policy)
                    np.testing.assert_array_equal(z, raw_compiled[0])
                    self.assertEqual((names, identity), raw_compiled[1:])
                    self.assertEqual(model.predict(*args, policy), raw_value)
                    self.assertEqual(model.predict_range(*args, policy), raw_range)
                    if prepared.is_census:
                        self.assertEqual(model.predict(prepared, counts, object(), object(), object()), raw_value)
                        self.assertEqual(model.predict_range(prepared, counts, object(), object(), object()), raw_range)

    def test_prepared_policy_exact_context_and_tamper_rejection(self):
        record = self.training_rows[0]
        prepared, counts, adaptive, reference = predictions(record, self.policy, self.no_rna)
        policy = self.policy.prepare_policy(prepared)
        clone = PreparedContext(prepared.design, prepared.image_context)
        self.assertEqual(clone.identity, prepared.identity)
        with self.assertRaises(ValueError):
            compile_direct_features(clone, counts, adaptive, reference, policy)
        with self.assertRaises(ValueError):
            self.fit().predict(clone, counts, adaptive, reference, policy)
        # A valid wrapper must also bind the original source state and H objects.
        with self.assertRaises(ValueError):
            policy.conditional_scores(clone.design, clone.image_context,
                adaptive.observed_edge_indices[0], object())
        wrong = self.policy.prepare_policy(prepared)
        object.__setattr__(wrong, 'prepared', clone)
        with self.assertRaises(ValueError):
            compile_direct_features(prepared, counts, adaptive, reference, wrong)
        state_copy = replace(self.policy, theta=self.policy.theta.copy())
        wrong = state_copy.prepare_policy(prepared)
        object.__setattr__(state_copy, 'theta', np.zeros(260))
        with self.assertRaises(ValueError):
            compile_direct_features(prepared, counts, adaptive, reference, wrong)
        context_copy = PreparedContext(record.design, record.image_context)
        wrong = self.policy.prepare_policy(context_copy)
        object.__setattr__(context_copy.image_context, 'features', context_copy.image_context.features.copy())
        with self.assertRaises(ValueError):
            compile_direct_features(context_copy, counts, adaptive, reference, wrong)


if __name__ == '__main__':
    unittest.main()
