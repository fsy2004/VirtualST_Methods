"""Artificial role, freeze and numerical pipeline checks; no scientific evidence."""
import dataclasses
import inspect
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from n3_pipeline import (N3Plan, N3Episode, N3Labels, fit_geometry,
    calibrate_pipeline, predict_episode, evaluate_prediction, audit_plan,
    export_pipeline, restore_pipeline)
from n3_semantic_budget import SemanticCandidate
import n3_pipeline


def fixture():
    plan = N3Plan(('M0',), ('G0', 'G1'), ('C0', 'C1'), ('E0',),
        '1'*64, '2'*64, '3'*64, 0., .5, .25, 2)
    def episode(patient):
        return N3Episode(patient, 'episode_'+patient, ('A0', 'A1'), ('R0',),
            torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64),
            torch.tensor([[.5, .5]], dtype=torch.float64), (1., 2.), (1., 1.),
            (SemanticCandidate('pair', ('A0', 'A1')),), ('pair',),
            '1'*64, '2'*64, '3'*64)
    episodes = {p: episode(p) for p in ('G0', 'G1', 'C0', 'C1', 'E0')}
    labels = {p: N3Labels(p, e.episode_id, e.atom_ids, (1., 2.)) for p, e in episodes.items()}
    return plan, episodes, labels


def fitted(plan, episodes, labels):
    return fit_geometry([episodes[p] for p in plan.geometry_fit_patients],
        [labels[p] for p in plan.geometry_fit_patients], plan, max_steps=1,
        max_wall_seconds=10, seed=11, hidden_dim=3, quadrature_points=5)


def calibrated(fit, plan, episodes, labels):
    return calibrate_pipeline(fit, [episodes[p] for p in plan.calibration_patients],
        [labels[p] for p in plan.calibration_patients], plan, patients_exchangeable=True)


class PipelineTests(unittest.TestCase):
    def test_four_families_share_geometry_and_separate_evaluation(self):
        p, e, y = fixture(); f = fitted(p, e, y); c = calibrated(f, p, e, y)
        pred = predict_episode(f, c, e['E0'], p)
        self.assertEqual(set(dict(pred.reports)),
            {'shared_reference', 'marginal_max', 'marginal_sum', 'residual_shared_reference'})
        self.assertEqual(len({b.n_patients for _, b in c.budgets}), 1)
        self.assertTrue(all(b.n_patients == 2 and b.q == 0 for _, b in c.budgets))
        self.assertTrue(all(r.atom_ids == ('A0', 'A1') for _, r in pred.reports))
        measured = dataclasses.replace(y['E0'], observed_contrasts=(0., 0.))
        result = evaluate_prediction(pred, measured, p)
        self.assertTrue(all(r['fdp'] == 1 and r['tail_exceeded'] for r in result['families'].values()))
        self.assertTrue(all(r['reported_area'] == 2 for r in result['families'].values()))
        self.assertNotIn('labels', inspect.signature(predict_episode).parameters)
        with self.assertRaises(TypeError): predict_episode(f, c, e['E0'], p, labels=measured)

    def test_role_overlap_unknown_and_duplicate_patients_rejected(self):
        p, e, y = fixture()
        for changes in ({'geometry_fit_patients': ('M0',)}, {'evaluation_patients': ('C0',)},
            {'mean_fit_patients': 'M0'}, {'mean_fit_patients': ('N/A',)},
            {'calibration_patients': ('C0', 'C0')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit_plan(dataclasses.replace(p, **changes))
        with self.assertRaises(ValueError):
            fit_geometry([e['C0']], [y['C0']], p, max_steps=1,
                max_wall_seconds=10, seed=1)

    def test_label_alignment_and_episode_scope_rejected(self):
        p, e, y = fixture()
        for defect in ('labels', 'mean_hash', 'ref_overlap', 'unequal_areas', 'margin'):
            ep, lab = e['G0'], y['G0']
            if defect == 'labels': lab = dataclasses.replace(lab, atom_ids=('A1', 'A0'))
            if defect == 'mean_hash': ep = dataclasses.replace(ep, mean_model_sha256='4'*64)
            if defect == 'ref_overlap': ep = dataclasses.replace(ep, reference_atom_ids=('A0',))
            if defect == 'unequal_areas': ep = dataclasses.replace(ep, atom_areas=(1., 2.))
            if defect == 'margin': ep = dataclasses.replace(ep, predicted_contrasts=(0., 2.))
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                fit_geometry([ep, e['G1']], [lab, y['G1']], p,
                    max_steps=1, max_wall_seconds=10, seed=1)

    def test_model_and_score_family_mutation_rejected(self):
        p, e, y = fixture(); f = fitted(p, e, y); c = calibrated(f, p, e, y)
        family, budget = c.budgets[0]
        corrupted = dataclasses.replace(c, budgets=((family,
            dataclasses.replace(budget, score_family='marginal_sum')),)+c.budgets[1:])
        with self.assertRaises(ValueError): predict_episode(f, corrupted, e['E0'], p)
        with torch.no_grad(): next(f.model.parameters()).add_(.1)
        with self.assertRaises(ValueError): predict_episode(f, c, e['E0'], p)

    def test_calibration_cannot_be_repeated_or_target_adapted(self):
        p, e, y = fixture(); f = fitted(p, e, y); c = calibrated(f, p, e, y)
        with self.assertRaises(ValueError): calibrated(f, p, e, y)
        with self.assertRaises(ValueError): predict_episode(f, c, e['C0'], p)
        with self.assertRaises(ValueError):
            predict_episode(f, c, e['E0'], dataclasses.replace(p, eta=.5))
        pred = predict_episode(f, c, e['E0'], p)
        with self.assertRaises(ValueError): evaluate_prediction(pred, y['G0'], p)
        tampered = dataclasses.replace(pred, predicted_contrasts=(9., 9.))
        with self.assertRaises(ValueError): evaluate_prediction(tampered, y['E0'], p)

    def test_budget_failure_cannot_be_calibrated(self):
        p, e, y = fixture()
        ticks = iter([0., 1., 1.])
        with patch.object(n3_pipeline, 'time', SimpleNamespace(monotonic=lambda: next(ticks))):
            f = fit_geometry([e['G0'], e['G1']], [y['G0'], y['G1']], p,
                max_steps=2, max_wall_seconds=.5, seed=1, hidden_dim=3)
        self.assertEqual(f.status, 'budget_exhausted')
        self.assertEqual(f.steps_completed, 0)
        with self.assertRaises(ValueError): calibrated(f, p, e, y)

    def test_small_k_all_rejection_evaluation_zero(self):
        p, e, y = fixture(); p = dataclasses.replace(p, alpha=.01)
        f = fitted(p, e, y); c = calibrated(f, p, e, y)
        pred = predict_episode(f, c, e['E0'], p)
        self.assertTrue(all(not r.atom_ids for _, r in pred.reports))
        result = evaluate_prediction(pred, y['E0'], p)
        self.assertTrue(all(r['fdp'] == 0 and r['reported_area'] == 0
            for r in result['families'].values()))

    def test_empty_episode_keeps_patient_in_calibration(self):
        p, e, y = fixture()
        for patient in ('G0', 'C0', 'E0'):
            e[patient] = dataclasses.replace(e[patient], atom_ids=(),
                atom_features=torch.empty((0, 2), dtype=torch.float64),
                predicted_contrasts=(), atom_areas=(), candidates=(), candidate_order=())
            y[patient] = dataclasses.replace(y[patient], atom_ids=(), observed_contrasts=())
        f = fitted(p, e, y); c = calibrated(f, p, e, y)
        self.assertTrue(all(b.n_patients == 2 for _, b in c.budgets))
        pred = predict_episode(f, c, e['E0'], p)
        result = evaluate_prediction(pred, y['E0'], p)
        self.assertTrue(all(r['fdp'] == 0 and r['reported_area'] == 0 for r in result['families'].values()))

    def test_repeated_patient_cannot_change_image_episode(self):
        p, e, y = fixture(); f = fitted(p, e, y); c = calibrated(f, p, e, y)
        first = predict_episode(f, c, e['E0'], p)
        self.assertEqual(first.signature, predict_episode(f, c, e['E0'], p).signature)
        changed = dataclasses.replace(e['E0'], predicted_contrasts=(10., 20.))
        with self.assertRaises(ValueError): predict_episode(f, c, changed, p)

    def test_json_weights_roundtrip_preserves_prediction_lock_and_rejects_mutation(self):
        p, e, y = fixture(); f = fitted(p, e, y); c = calibrated(f, p, e, y)
        pred = predict_episode(f, c, e['E0'], p)
        metadata = json.loads(json.dumps(export_pipeline(f, c, p), allow_nan=False))
        state = {k: v.clone() for k, v in f.model.state_dict().items()}
        loaded, budget = restore_pipeline(metadata, state, p)
        self.assertEqual(pred.signature, predict_episode(loaded, budget, e['E0'], p).signature)
        changed = dataclasses.replace(e['E0'], predicted_contrasts=(10., 20.))
        with self.assertRaises(ValueError): predict_episode(loaded, budget, changed, p)
        bad = json.loads(json.dumps(metadata)); bad['calibration']['scores'][0][1][0] = {'fraction': [999, 1]}
        with self.assertRaises(ValueError): restore_pipeline(bad, state, p)
        next(iter(state.values())).add_(1.)
        with self.assertRaises(ValueError): restore_pipeline(metadata, state, p)

    def test_infinite_budget_safe_json_roundtrip(self):
        p, e, y = fixture(); p = dataclasses.replace(p, alpha=.01)
        f = fitted(p, e, y); c = calibrated(f, p, e, y)
        metadata = json.loads(json.dumps(export_pipeline(f, c, p), allow_nan=False))
        restored, budget = restore_pipeline(metadata, f.model.state_dict(), p)
        pred = predict_episode(restored, budget, e['E0'], p)
        self.assertTrue(all(not report.atom_ids for _, report in pred.reports))

    def test_explicit_candidate_and_reference_budget_rejects_without_truncation(self):
        for defect in ('candidates', 'reference'):
            p, e, y = fixture()
            if defect == 'candidates':
                atoms = tuple('A'+str(i) for i in range(9))
                candidates = tuple(SemanticCandidate('Q'+str(mask),
                    tuple(atoms[i] for i in range(9) if mask & (1 << i))) for mask in range(1, 258))
                e['G0'] = dataclasses.replace(e['G0'], atom_ids=atoms,
                    atom_features=torch.zeros((9, 2), dtype=torch.float64),
                    predicted_contrasts=(1.,)*9, atom_areas=(1.,)*9,
                    candidates=candidates, candidate_order=tuple(c.candidate_id for c in candidates))
                y['G0'] = dataclasses.replace(y['G0'], atom_ids=atoms, observed_contrasts=(1.,)*9)
            else:
                e['G0'] = dataclasses.replace(e['G0'],
                    reference_atom_ids=tuple('R'+str(i) for i in range(4097)),
                    reference_features=torch.zeros((4097, 2), dtype=torch.float64))
            with self.subTest(defect=defect), self.assertRaises(ValueError): fitted(p, e, y)


if __name__ == '__main__': unittest.main()
