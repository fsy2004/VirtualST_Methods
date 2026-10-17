"""Complete source-only fitting/deployment checks on invented independent fields."""
from dataclasses import replace
import inspect
import io
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import (
    HOnlySection, Quartet, TrainingSection, InputAncestry)
from virtualst.method_construction_20261016.h_only_arrangement_v001.kernel import prepare_overlap_kernel
from virtualst.method_construction_20261016.h_only_arrangement_v001.scaler import fit_scaler
from virtualst.method_construction_20261016.h_only_arrangement_v001.learning import FitOptions, fit_arrangement
from virtualst.method_construction_20261016.h_only_arrangement_v001.deployment import DeploymentModel
from virtualst.method_construction_20261016.h_only_arrangement_v001 import deployment
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import digest

WORK = Path(__file__).resolve().parents[3] / 'work/method_construction_20261016/h_only_arrangement_v001/learning'


def section(name='A1', source='A', shift=0., *, missing=False, zero=False):
    image = HOnlySection(support_ids=('n0', 'n1', 'n2', 'n3'),
        native_xy=np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]]), gene_ids=('g', 'h', 'k'),
        features=np.asarray([[0., 1., 2.], [1., 1., 0.], [2., 1., 1.], [3., 1., 3.]]) + np.asarray([shift, 0, shift]),
        edges=np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]]),
        feature_producer_id='invented-full-H3', input_identity='H:' + name,
        source_group=source, section_id=name, assay='invented-native-ST')
    counts = np.asarray([[0, 3, 1], [2, 1, 3], [4, 0, 2], [1, 5, 0]], dtype=float)
    if zero:
        counts[:] = 0
    observed = np.full(counts.shape, not missing, dtype=bool)
    if missing:
        counts[:] = np.nan
    quartets = tuple(Quartet('n' + str(i), 'n' + str(j), 'g', 'h') for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)))
    return TrainingSection(image, counts, observed, quartets,
        (InputAncestry(image.input_identity, source), InputAncestry('RNA:' + name, source, modality='training_truth')))


def fit(records, mode='field', **options):
    return fit_arrangement(records, allowed_fit_sources=tuple(sorted({r.source_group for r in records})),
        held_sources=('held',), evidence_kind='constructed', mode=mode, options=FitOptions(**options))


class CompleteArrangementChecks(unittest.TestCase):
    def test_fit_only_full_coordinate_scaler_source_section_weights(self):
        records = (section('A1', shift=0), section('A2', shift=10), section('B1', 'B', -4))
        scaler = fit_scaler(records, allowed_fit_sources=('A', 'B'), held_sources=('held',))
        expected = .25 * records[0].image.features.mean(axis=0) + .25 * records[1].image.features.mean(axis=0) + .5 * records[2].image.features.mean(axis=0)
        np.testing.assert_allclose(scaler.mean, expected)
        self.assertEqual(scaler.scale[1], 1.)
        self.assertEqual(scaler.metadata['zero_scale_columns'], (1,))
        x = scaler.transform(records[0].image, prepare_overlap_kernel(records[0].image))
        self.assertEqual(x.shape, (4, 9))
        np.testing.assert_array_equal(x[:, 3:6], np.broadcast_to(x[:, :3].mean(axis=0), (4, 3)))
        with self.assertRaises(ValueError):
            scaler.mean.setflags(write=True)

    def test_all_three_finite_controls_share_information_and_disclose_capacity(self):
        records = (section(), section('B1', 'B', 2))
        scaler = fit_scaler(records, allowed_fit_sources=('A', 'B'), held_sources=('held',))
        models = [fit_arrangement(records, allowed_fit_sources=('A', 'B'), held_sources=('held',),
            scaler=scaler, mode=mode, options=FitOptions(max_steps=3)) for mode in ('field', 'mean_only', 'direct_pair')]
        for model in models:
            self.assertEqual(model.scaler.identity, scaler.identity)
            self.assertEqual(model.cost['optimizer_updates'], 3)
            self.assertEqual(model.cost['scaler_fits'], 0)
            self.assertEqual(model.fit_info['actual_scientific_fits'], 0)
            self.assertTrue(np.isfinite(model.fit_info['objective']))
            self.assertEqual(model.cost['n_declared_quartets'], 8)
        self.assertEqual(models[1].architecture['rank'], 0)
        self.assertGreater(models[0].cost['parameters'], models[1].cost['parameters'])
        self.assertGreater(models[2].cost['parameters'], models[1].cost['parameters'])
        self.assertIsNone(models[0].fit_info['section_records'][0]['patient_id'])

    def test_raw_section_risk_retains_empty_sections_and_zero_information(self):
        records = (section(), section('A2', missing=True), section('B1', 'B'))
        model = fit(records, max_steps=0)
        manual = 0.
        for record, weight in zip(records, (.25, .25, .5)):
            if record.n_eligible:
                pred = model.query(model.prepare(record.image), record.quartets)
                A, B = record.products()
                manual += weight * np.mean(A * np.logaddexp(0, -pred.T) + B * np.logaddexp(0, pred.T))
        self.assertAlmostEqual(manual, model.fit_info['raw_product_risk'], places=12)
        self.assertEqual(model.cost['no_eligible_original_mass'], .25)
        self.assertEqual(model.cost['n_original_sections'], 3)
        self.assertEqual(fit((section(zero=True),), max_steps=3).fit_info['status'], 'ZERO_PRODUCT_INFORMATION')
        self.assertEqual(fit((section(missing=True),), max_steps=3).fit_info['status'], 'NO_ELIGIBLE_QUARTETS')

    def test_h_only_prepare_query_batching_orientation_and_identity(self):
        record = section(); model = fit((record,), max_steps=2)
        prepared = model.prepare(record.image)
        whole = model.query(prepared, record.quartets)
        split = [model.query(prepared, (q,)).T for q in record.quartets]
        np.testing.assert_array_equal(np.concatenate(split), whole.T)
        q = record.quartets[0]
        reverse = model.query(prepared, (Quartet(q.j, q.i, q.g, q.h), Quartet(q.i, q.j, q.h, q.g)))
        np.testing.assert_allclose(reverse.T, [-whole.T[0]] * 2, atol=1e-14)
        np.testing.assert_allclose(reverse.p, [1 - whole.p[0]] * 2, atol=1e-14)
        self.assertNotIn('counts', inspect.signature(model.prepare).parameters)
        self.assertNotIn('counts', inspect.signature(model.query).parameters)
        with self.assertRaises(TypeError):
            model.prepare(record)
        with self.assertRaises(TypeError):
            model.prepare(record.image, counts=record.counts)
        with self.assertRaises(ValueError):
            model.query(prepared, (Quartet('unknown', 'n1', 'g', 'h'),))
        held = section('E1', 'held', 7).image
        self.assertTrue(np.isfinite(model.query(model.prepare(held), record.quartets).T).all())

    def test_finite_deadline_and_fitting_boundary_rejection(self):
        record = section(); model = fit((record,), max_seconds=0)
        self.assertEqual(model.fit_info['status'], 'TIME_CAP_UNRESOLVED')
        self.assertEqual(model.cost['optimizer_updates'], 0)
        for options in ({'max_steps': 101}, {'max_seconds': 61}, {'penalty': 0}, {'rank': 8}):
            with self.assertRaises(ValueError):
                FitOptions(**options)
        with self.assertRaises(ValueError):
            fit_arrangement((record,), allowed_fit_sources=('A',), held_sources=('A',))
        shared = fit_scaler((record,), allowed_fit_sources=('A',), held_sources=('held',))
        with self.assertRaises(ValueError):
            fit_arrangement((section('A1', shift=1),), allowed_fit_sources=('A',), held_sources=('held',), scaler=shared)
        for change in ({'assay': 'different-assay'}, {'graph_rule': 'different-graph-construction'}):
            with self.assertRaises(ValueError):
                model.prepare(replace(record.image, **change))

    def test_exact_no_pickle_recovery_for_field_and_direct_and_tamper(self):
        WORK.mkdir(parents=True, exist_ok=True)
        record = section()
        for mode in ('field', 'direct_pair'):
            model = fit((record,), mode=mode, max_steps=2)
            before = model.query(model.prepare(record.image), record.quartets)
            with tempfile.TemporaryDirectory(dir=WORK) as temporary:
                directory = Path(temporary) / 'model'; model.save(directory)
                restored = DeploymentModel.load(directory)
                self.assertEqual(restored.identity, model.identity)
                self.assertEqual(restored.cost, model.cost)
                after = restored.query(restored.prepare(record.image), record.quartets)
                np.testing.assert_array_equal(before.T, after.T)
                np.testing.assert_array_equal(before.p, after.p)
                path = directory / 'model.json'; data = json.loads(path.read_text())
                data['architecture']['width'] = 128; path.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError):
                    DeploymentModel.load(directory)
        prepared = model.prepare(record.image)
        object.__setattr__(prepared, 'encoded', np.zeros_like(prepared.encoded))
        with self.assertRaises(ValueError):
            model.query(prepared, record.quartets)

    def test_malformed_numeric_headers_and_architecture_rejected_before_allocation(self):
        WORK.mkdir(parents=True, exist_ok=True)
        model = fit((section(),), max_steps=0)
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            directory = Path(temporary) / 'model'; model.save(directory)
            meta = directory / 'model.json'; original = json.loads(meta.read_text())
            data = dict(original); data['architecture'] = dict(original['architecture'], width=10 ** 9)
            data.pop('metadata_hash'); data['metadata_hash'] = digest(data)
            meta.write_text(json.dumps(data), encoding='utf-8')
            with patch.object(deployment, '_network', side_effect=AssertionError('allocated untrusted network')):
                with self.assertRaises(ValueError):
                    DeploymentModel.load(directory)
            archive = directory / 'state.npz'
            with zipfile.ZipFile(archive) as z:
                members = {name: z.read(name) for name in z.namelist()}
            buffer = io.BytesIO()
            np.lib.format.write_array_header_1_0(buffer,
                {'descr': '<f8', 'fortran_order': False, 'shape': (10 ** 12,)})
            members['parameter_0.npy'] = buffer.getvalue()
            with zipfile.ZipFile(archive, 'w') as z:
                for name, value in members.items():
                    z.writestr(name, value)
            original['npz_sha256'] = sha256(archive.read_bytes()).hexdigest()
            original.pop('metadata_hash'); original['metadata_hash'] = digest(original)
            meta.write_text(json.dumps(original), encoding='utf-8')
            with patch.object(np, 'load', side_effect=AssertionError('allocated untrusted array')):
                with self.assertRaises(ValueError):
                    DeploymentModel.load(directory)


if __name__ == '__main__':
    unittest.main()
