"""Invented fields check original-ROI risk and complete-context deployment."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import (
    HOnlySection, InputAncestry, Quartet, TrainingSection)
from virtualst.method_construction_20261016.h_only_arrangement_v001.deployment import DeploymentModel
from virtualst.method_construction_20261016.h_only_arrangement_v001.learning import FitOptions
from virtualst.method_construction_20261016.h_only_arrangement_v001.scaler import fit_scaler
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import weighted_fit
from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.weighted_fit import (
    WeightedTrainingSection, WeightedFitError, fit_weighted)

WORK = Path(__file__).resolve().parents[3] / 'work/weighted_fit'


def section(name='A1', source='A', *, missing=False, zero=False, rois=((0,), (0, 1))):
    image = HOnlySection(support_ids=('n0', 'n1', 'n2', 'n3', 'context'),
        native_xy=np.asarray([[0, 0], [1, 0], [2, 0], [3, 0], [8, 8]]),
        gene_ids=('g', 'h', 'k'),
        features=np.asarray([[0., 1.], [1., 1.], [2., 3.], [3., 2.], [20., -9.]]),
        edges=np.asarray([[0, 1], [1, 2], [2, 3]]), feature_producer_id='invented-full-H2',
        input_identity='H:' + name, source_group=source, section_id=name, assay='invented-native')
    edge_numbers = sorted(set(edge for roi in rois for edge in roi))
    quartets = tuple(Quartet('n' + str(edge), 'n' + str(edge + 1), g, h)
        for edge in edge_numbers for g, h in combinations(image.gene_ids, 2))
    edge_to_q = {edge: tuple(i for i, q in enumerate(quartets) if q.i == 'n' + str(edge))
                 for edge in edge_numbers}
    ledger = tuple({'roi_id': name + ':ROI' + str(j),
        'quartet_indices': tuple(i for edge in edges for i in edge_to_q[edge]),
        'n_declared_quartets': 3 * len(edges), 'n_edges': len(edges)} for j, edges in enumerate(rois))
    weights = np.zeros(len(quartets))
    for roi in ledger:
        weights[list(roi['quartet_indices'])] += 1 / (len(ledger) * roi['n_declared_quartets'])
    counts = np.asarray([[1, 4, 2], [3, 1, 0], [4, 2, 3], [2, 5, 1], [0, 0, 0]], dtype=float)
    if zero:
        counts[:] = 0
    observed = np.ones(counts.shape, dtype=bool)
    if missing:
        observed[:] = False; counts[:] = np.nan
    record = TrainingSection(image, counts, observed, quartets,
        (InputAncestry(image.input_identity, source), InputAncestry('RNA:' + name, source, modality='training_truth')))
    return WeightedTrainingSection(record=record, quartet_weights=weights,
        design_identity='original-design:' + name, roi_metadata=ledger)


def shared(records):
    return fit_scaler([r.record for r in records],
        allowed_fit_sources=tuple(sorted({r.record.source_group for r in records})),
        held_sources=('held',), evidence_kind='constructed')


def fit(records, *, mode='field', scaler=None, **options):
    return fit_weighted(records, allowed_fit_sources=tuple(sorted({r.record.source_group for r in records})),
        held_sources=('held',), scaler=shared(records) if scaler is None else scaler,
        evidence_kind='constructed', mode=mode, options=FitOptions(**options))


def losses(model, item):
    record = item.record
    T = model.query(model.prepare(record.image), record.quartets).T
    A, B = record.products(); keep = np.asarray(record.eligible)
    return keep, np.asarray(A)[keep] * np.logaddexp(0, -T[keep]) + np.asarray(B)[keep] * np.logaddexp(0, T[keep])


class WeightedFitChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_unequal_edges_duplicate_union_uses_roi_risk_not_uniform_quartets(self):
        item = section()
        np.testing.assert_allclose(item.quartet_weights, [1 / 4] * 3 + [1 / 12] * 3)
        model = fit((item,), max_steps=0)
        keep, values = losses(model, item)
        expected = item.quartet_weights[keep] @ values
        self.assertAlmostEqual(model.fit_info['raw_product_risk'], expected, places=12)
        self.assertGreater(abs(expected - values.mean()), 1e-3)
        self.assertEqual(model.cost['n_original_rois'], 2)
        self.assertEqual(model.cost['n_declared_quartets'], 9)
        self.assertEqual(model.cost['n_unique_quartets'], 6)
        with self.assertRaises(ValueError):
            replace(item, quartet_weights=np.ones(6) / 6)
        with self.assertRaises(ValueError):
            item.quartet_weights.setflags(write=True)

    def test_source_and_original_roi_mass_across_sections(self):
        records = (section('A1'), section('A2', rois=((1,),)), section('B1', 'B', rois=((0,),)))
        model = fit(records, max_steps=0)
        manual = 0.
        for item, mass in zip(records, (1 / 3, 1 / 6, 1 / 2)):
            keep, values = losses(model, item)
            manual += mass * (item.quartet_weights[keep] @ values)
        self.assertAlmostEqual(model.fit_info['raw_product_risk'], manual, places=12)
        np.testing.assert_allclose([r['original_section_weight'] for r in model.fit_info['section_records']],
                                   [1 / 3, 1 / 6, 1 / 2])

    def test_missing_terms_absent_without_redistributing_original_mass(self):
        item = section()
        counts, mask = np.array(item.record.counts), np.array(item.record.observed)
        counts[0, 0] = np.nan; mask[0, 0] = False
        item = replace(item, record=replace(item.record, counts=counts, observed=mask))
        absent = section('B1', 'B', missing=True)
        model = fit((item, absent), max_steps=0)
        keep, values = losses(model, item)
        expected = .5 * (item.quartet_weights[keep] @ values)
        self.assertAlmostEqual(model.fit_info['raw_product_risk'], expected, places=12)
        self.assertEqual(model.cost['no_eligible_original_mass'], .5)
        self.assertAlmostEqual(model.cost['missing_original_weight_mass'], .75)
        self.assertEqual(model.cost['n_original_rois'], 4)
        self.assertEqual(model.fit_info['section_records'][1]['n_eligible'], 0)

    def test_zero_and_all_missing_return_explicit_finite_null_models(self):
        for item, status in ((section(zero=True), 'ZERO_PRODUCT_INFORMATION'),
                             (section(missing=True), 'NO_ELIGIBLE_QUARTETS')):
            model = fit((item,), max_steps=2)
            self.assertEqual(model.fit_info['status'], status)
            self.assertEqual(model.cost['optimizer_updates'], 0)
            self.assertEqual(model.fit_info['raw_product_risk'], 0.)
            prediction = model.query(model.prepare(item.record.image), item.record.quartets)
            np.testing.assert_array_equal(prediction.T, 0.)
            np.testing.assert_array_equal(prediction.p, .5)

    def test_complete_context_three_modes_fixed_updates_and_exact_persistence(self):
        item = section(); scaler = shared((item,)); seen = []
        original = weighted_fit.ArrangementNet.forward

        def record_context(network, X):
            seen.append(tuple(X.shape)); return original(network, X)

        with patch.object(weighted_fit.ArrangementNet, 'forward', new=record_context):
            field = fit((item,), scaler=scaler, max_steps=2)
        self.assertTrue(seen); self.assertTrue(all(shape == (5, 6) for shape in seen))
        WORK.mkdir(parents=True, exist_ok=True)
        for mode in ('field', 'mean_only', 'direct_pair'):
            model = field if mode == 'field' else fit((item,), scaler=scaler, mode=mode, max_steps=2)
            self.assertEqual(model.cost['optimizer_updates'], 2)
            self.assertEqual(model.cost['accepted_updates'], 2)
            self.assertEqual(model.cost['objective_gradient_evaluations'], 2)
            self.assertEqual(model.cost['scaler_fits'], 0)
            self.assertEqual(model.scaler.identity, scaler.identity)
            self.assertEqual(model.fit_info['trace'][0]['update'], 1)
            before = model.query(model.prepare(item.record.image), item.record.quartets)
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                path = Path(tmp) / 'model'; model.save(path)
                restored = DeploymentModel.load(path)
                after = restored.query(restored.prepare(item.record.image), item.record.quartets)
                self.assertEqual(restored.identity, model.identity)
                self.assertEqual(restored.fit_info, model.fit_info)
                np.testing.assert_array_equal(before.T, after.T)
                np.testing.assert_array_equal(before.p, after.p)
            with self.assertRaises(TypeError):
                model.prepare(item.record)

    def test_deadline_returns_full_population_null_without_partial_fit(self):
        item = section(); model = fit((item,), max_seconds=0)
        self.assertEqual(model.fit_info['status'], 'TIME_CAP_UNRESOLVED')
        self.assertEqual(model.cost['optimizer_updates'], 0)
        self.assertEqual(model.cost['n_prepared_sections'], 0)
        keep, values = losses(model, item)
        self.assertAlmostEqual(model.fit_info['raw_product_risk'], item.quartet_weights[keep] @ values)
        self.assertEqual(model.cost['n_original_rois'], 2)

    def test_preparation_cap_after_first_case_keeps_complete_original_risk(self):
        records = (section(), section('B1', 'B'))
        scaler = shared(records)
        calls = []
        original = weighted_fit.HScaler.transform

        def transform_once(instance, *args):
            result = original(instance, *args); calls.append(1); return result

        with patch.object(weighted_fit, 'perf_counter', side_effect=lambda: 61. if calls else 0.), \
                patch.object(weighted_fit.HScaler, 'transform', new=transform_once):
            model = fit(records, scaler=scaler)
        self.assertEqual(len(calls), 1)
        self.assertEqual(model.cost['n_prepared_sections'], 1)
        self.assertEqual(model.cost['n_original_sections'], 2)
        self.assertEqual(model.cost['optimizer_updates'], 0)
        manual = 0.
        for item in records:
            keep, values = losses(model, item)
            manual += .5 * (item.quartet_weights[keep] @ values)
        self.assertAlmostEqual(model.fit_info['raw_product_risk'], manual, places=12)

    def test_strict_scaler_source_and_ledger_bindings(self):
        item = section(); scaler = shared((item,))
        changed_image = replace(item.record.image, features=item.record.image.features + 1)
        changed = replace(item, record=replace(item.record, image=changed_image))
        with self.assertRaises(ValueError):
            fit((changed,), scaler=scaler, max_steps=0)
        with self.assertRaises(ValueError):
            fit_weighted((item,), allowed_fit_sources=('A',), held_sources=('A',), scaler=scaler)
        with self.assertRaises(ValueError):
            fit_weighted((item,), allowed_fit_sources=('A',), held_sources=('held',), scaler=scaler, evidence_kind='scientific')
        bad_ledger = [dict(r) for r in item.roi_metadata]; bad_ledger[0]['n_edges'] = 2
        with self.assertRaises(ValueError):
            replace(item, roi_metadata=bad_ledger)
        with self.assertRaises(ValueError):
            object.__setattr__(item, 'design_identity', 'changed'); item.validate_binding()

    def test_nonfinite_update_restores_before_state_and_records_attempt(self):
        item = section(); baseline = fit((item,), max_steps=0)

        def broken_step(optimizer, *args, **kwargs):
            with torch.no_grad():
                optimizer.param_groups[0]['params'][0].fill_(float('inf'))

        with patch.object(weighted_fit.torch.optim.AdamW, 'step', new=broken_step):
            result = fit((item,), max_steps=2)
        self.assertEqual(result.fit_info['status'], 'NONFINITE_UPDATE_STOPPED')
        self.assertEqual(result.cost['optimizer_updates'], 1)
        self.assertEqual(result.cost['accepted_updates'], 0)
        self.assertEqual(result.cost['objective_gradient_evaluations'], 1)
        self.assertEqual(len(result.fit_info['failures']), 1)
        for key in baseline.parameters:
            np.testing.assert_array_equal(result.parameters[key], baseline.parameters[key])

    def test_initial_numeric_failure_exposes_complete_population_work_ledger(self):
        item = section()
        with patch.object(weighted_fit, 'product_profile_loss', side_effect=FloatingPointError('invented nonfinite')):
            with self.assertRaises(WeightedFitError) as raised:
                fit((item,), max_steps=2)
        info = raised.exception.fit_info
        self.assertEqual(info['status'], 'NONFINITE_INITIAL_OBJECTIVE')
        self.assertEqual(info['cost']['objective_evaluations'], 1)
        self.assertEqual(info['cost']['optimizer_updates'], 0)
        self.assertEqual(info['cost']['n_original_rois'], 2)
        self.assertEqual(len(info['section_records'][0]['roi_metadata']), 2)


if __name__ == '__main__':
    unittest.main()
