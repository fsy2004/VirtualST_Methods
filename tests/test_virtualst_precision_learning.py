"""Four tiny covariance-learning checks; no scientific cohort intake."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from virtualst.molecular_field import MolecularField, MolecularFieldOptions
from virtualst.observation import ImageCase, CountObservation
from virtualst.precision_learning import (
    PrecisionField, prepare_crossfit_geometry, _content_digest)


def examples():
    pairs = []
    for case, group, values in [('A1', 'A', [[0., 3.], [4., 1.]]),
                                ('B1', 'B', [[1., 2.], [2., 5.]])]:
        image = ImageCase(case, group, (case+':0', case+':1'),
            torch.tensor([[-1., .5], [1., -.5]], dtype=torch.float64),
            torch.tensor([[0, 1]]), 'constructed assay', 'native supports', 'constructed H&E')
        observed = torch.tensor([[True, False], [True, True]])
        counts = torch.tensor(values, dtype=torch.float64)
        counts[~observed] = float('nan')
        pairs.append((image, CountObservation(image.support_ids, ('GA', 'GB'), counts,
            observed, image.assay, image.support, 'constructed native integers')))
    return tuple(pairs)


class PrecisionLearningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.options = MolecularFieldOptions(states=2, hidden_width=3, fourier_width=1,
            teacher_steps=1, student_steps=2, learning_rate=.002)
        cls.pairs = examples()
        cls.geometry = prepare_crossfit_geometry(cls.pairs, options=cls.options)

    def test_source_exclusion_and_geometry_has_no_current_case_rna(self):
        geometry = self.geometry
        self.assertEqual(geometry.cost['teacher_fits'], 2)
        self.assertEqual(geometry.cost['teacher_updates'], 2)
        for image, observation in self.pairs:
            binding = geometry.bindings[image.case_id]
            self.assertNotIn(image.case_id, binding['teacher_fit_cases'])
            self.assertNotIn(image.source_group, binding['teacher_fit_groups'])
            self.assertTrue(torch.equal(geometry[image.case_id].mask, observation.observed))
            self.assertFalse(geometry[image.case_id].mean.requires_grad)
        altered = list(self.pairs)
        image, observation = altered[0]
        changed = observation.counts.clone()
        changed[observation.observed] += 19.
        altered[0] = (image, replace(observation, counts=changed))
        inspected_teachers = []
        original_infer = MolecularField.infer
        def inspect(teacher, img):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
            inspected_teachers.append(teacher)
            return original_infer(teacher, img)
        with patch.object(MolecularField, 'infer', autospec=True, side_effect=inspect):
            second = prepare_crossfit_geometry(altered, options=self.options)
        self.assertEqual(_content_digest(geometry['A1']), _content_digest(second['A1']))
        self.assertTrue(inspected_teachers)
        # Changed A counts can legitimately change the teacher used on B.
        self.assertNotEqual(_content_digest(geometry['B1']), _content_digest(second['B1']))

    def test_full_diagonal_native_fits_have_mean_gradients_and_shared_teacher_cost(self):
        initial = PrecisionField._initialized(self.pairs, self.options)
        diagonal_reference = []
        for image, observation, phi, tree in initial._prepare(self.pairs):
            _, mean = initial._mean(initial._circuit(phi, tree))
            mask = observation.observed
            diagonal_reference.append(.5*((mean[mask]-observation.counts[mask]).square()
                /self.geometry[image.case_id].diagonal[mask]).mean())
        for risk in ('full', 'diagonal', 'native'):
            with self.subTest(risk=risk), patch.object(MolecularField, '_optimize',
                    side_effect=AssertionError('shared geometry must not refit a teacher')):
                model = PrecisionField.fit(self.pairs, options=self.options,
                    geometry=self.geometry if risk != 'native' else None, risk=risk)
            self.assertEqual(model.report['risk'], risk)
            self.assertTrue(model.report['mean_only'])
            self.assertFalse(model.report['joint_student_term'])
            self.assertFalse(model.report['generated_soft_labels'])
            self.assertEqual(model.report['cost']['new_teacher_fits'], 0)
            self.assertGreater(model.report['training']['history'][0]['gradient_norm'], 0.)
            self.assertTrue(any(not torch.equal(value, initial.state_dict()[name])
                for name, value in model.state_dict().items()))
            if risk == 'diagonal':
                self.assertAlmostEqual(model.report['training']['history'][0]['objective_before_update'],
                    float(torch.stack(diagonal_reference).mean().detach()), places=12)
            if risk == 'native':
                self.assertEqual(model.report['teacher_folds'], [])
                self.assertEqual(model.report['cost']['nuisance']['teacher_fits'], 0)
            else:
                self.assertEqual(model.report['geometry_sha256'], self.geometry.sha256)
        residual = torch.ones_like(self.geometry['A1'].mean, requires_grad=True)
        gradient = torch.autograd.grad(self.geometry['A1'].quadratic(residual), residual)[0]
        self.assertTrue(torch.isfinite(gradient).all())

    def test_mask_nan_and_wrong_case_panel_producer_binding_fail(self):
        geometry = self.geometry
        for regularization in (dict(diagonal_floor=0.), dict(innovation_ridge=-1.)):
            with self.assertRaises(ValueError), patch.object(MolecularField, '_optimize',
                    side_effect=AssertionError('invalid geometry must fail before fitting')):
                prepare_crossfit_geometry(self.pairs, options=self.options, **regularization)
        altered = list(self.pairs)
        image, observation = altered[0]
        changed = observation.counts.clone(); changed[~observation.observed] = 999.
        altered[0] = (image, replace(observation, counts=changed))
        geometry.validate(altered, self.options)
        for bad_pair in [(replace(image, case_id='wrong'), observation),
                         (replace(image, feature_source='different producer'), observation),
                         (image, replace(observation, gene_ids=('GB', 'GA'))),
                         (image, replace(observation, observed=~observation.observed))]:
            with self.subTest(binding=bad_pair[0].case_id), self.assertRaises(ValueError):
                geometry.validate((bad_pair, self.pairs[1]), self.options)
        invalid = observation.counts.clone(); invalid[0, 0] = .5
        with self.assertRaises(ValueError):
            PrecisionField.fit(((image, replace(observation, counts=invalid)), self.pairs[1]),
                options=self.options, geometry=geometry, risk='full')
        residual = torch.full_like(observation.counts, float('nan'))
        residual[observation.observed] = 1.
        self.assertTrue(torch.isfinite(geometry['A1'].quadratic(residual)))

    def test_no_pickle_mean_only_ordered_query_roundtrip(self):
        model = PrecisionField.fit(self.pairs, options=self.options,
            geometry=self.geometry, risk='full')
        image, observation = self.pairs[0]
        before = model.predict(image, observation.gene_ids)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'mean.npz'
            identity = model.save(path)
            restored = PrecisionField.load(path, expected_sha256=identity)
            self.assertEqual(restored.schema, PrecisionField.schema)
            self.assertEqual(restored.model_id, model.model_id)
            self.assertEqual(restored.configuration(), model.configuration())
            after = restored.predict(image, ('GB', 'GA'))
            self.assertTrue(torch.equal(after.mean, before.mean[:, [1, 0]]))
            self.assertTrue(torch.equal(after.log_mean, before.log_mean[:, [1, 0]]))
            self.assertEqual(after.support_ids, image.support_ids)
            with self.assertRaises(ValueError):
                MolecularField.load(path, expected_sha256=identity)


if __name__ == '__main__':
    unittest.main(verbosity=2)
