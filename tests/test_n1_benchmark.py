"""Artificial matched-objective checks, not real-data benchmark results."""
import copy
import inspect
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from method_training import FeatureSection, support_sha256
from n1_benchmark import (MatchedField, fit_n1_mode, run_n1_comparison,
    predict_n1_mode, point_nb_loss)
import n1_benchmark


def fixture():
    sections, records = [], []
    for k in range(2):
        rid, sid, spots, genes = f'r{k}', f's{k}', ('a', 'b', 'c'), ('g0', 'g1')
        sections.append(FeatureSection(rid, sid,
            torch.tensor([[0., 1.], [1., 0.], [1., 1.]]), torch.tensor([.2]),
            torch.tensor([[2, 1], [1, 3], [3, 2]]) + k, spots, spots, genes, genes,
            torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1]])))
        records.append(dict(record_id=rid, section_id=sid, source_patient=f'p{k}',
            source_group=f'p{k}', source_accession='fixture', identity_evidence='artificial',
            role='train', complete_support=True, connected_design=True,
            support_sha256=support_sha256(rid, sid, spots, genes)))
    return sections, dict(records=records, prediction_artifact='model', artifacts=[dict(
        artifact_id='model', kind='train_fit', fit_record_ids=['r0', 'r1'],
        dependencies=[], inference_inputs=['image_features', 'image_context'])])


class BenchmarkTests(unittest.TestCase):
    def fit(self, sections, contract, mode='protected', **kwargs):
        return fit_n1_mode(sections, contract, 'model', mode=mode, max_steps=2,
            max_wall_seconds=15, seed=9, rank=2, hidden_dim=3, **kwargs)

    def test_same_seed_initial_capacity_and_nb_extra_parameters(self):
        sections, contract = fixture()
        result = run_n1_comparison(sections, contract, 'model', max_steps=1,
            max_wall_seconds=15, seed=9, rank=2, hidden_dim=3)
        fitted = result['fits']
        self.assertEqual(len({r['common_initial_sha256'] for r in fitted.values()}), 1)
        self.assertEqual(len({r['parameter_counts']['common'] for r in fitted.values()}), 1)
        self.assertEqual(fitted['nb']['parameter_counts']['dispersion_extra'], 2)
        self.assertEqual(fitted['conditional']['parameter_counts']['level_active'], 0)
        self.assertTrue(all(r['steps_completed'] == 1 for r in fitted.values()))

    def test_poisson_nb_and_joint_point_gradients_reach_interactions(self):
        for mode in ('poisson', 'nb', 'joint', 'protected'):
            with self.subTest(mode=mode):
                torch.manual_seed(2)
                model = MatchedField(2, 1, ('g0', 'g1'), mode=mode, rank=2, hidden_dim=3).double()
                sections, _ = fixture(); s = sections[0]
                out = model(s.features.double(), s.context.double(), support_ids=s.feature_spot_ids,
                    complete_support=True)
                out['empirical_log_mean'][0, 0].backward()
                norm = sum(float(p.grad.abs().sum()) for p in model.relation_parameters() if p.grad is not None)
                self.assertEqual(norm == 0, mode == 'protected')

    def test_protected_relation_equals_conditional_and_joint_differs(self):
        sections, contract = fixture()
        direct, protected, joint = [self.fit(sections, contract, mode=m) for m in ('conditional', 'protected', 'joint')]
        for a, b in zip(direct['model'].relation_parameters(), protected['model'].relation_parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(
            direct['model'].relation_parameters(), joint['model'].relation_parameters())))

    def test_nb_matches_native_distribution_and_has_finite_gradient(self):
        mean = torch.tensor([[.2, -.3], [.8, .4]], dtype=torch.float64, requires_grad=True)
        counts = torch.tensor([[0, 2], [3, 1]])
        dispersion = torch.tensor([1.5, 2.3], dtype=torch.float64, requires_grad=True)
        loss = point_nb_loss(mean, counts, dispersion)
        # Native lgamma(value+1) on integer value uses default float32; give the
        # reference float64 values too, so this checks the formula at one dtype.
        expected = -torch.distributions.NegativeBinomial(total_count=dispersion,
            logits=mean - dispersion.log()).log_prob(counts.double()).mean()
        torch.testing.assert_close(loss, expected, atol=1e-12, rtol=1e-12)
        loss.backward()
        self.assertTrue(torch.isfinite(mean.grad).all() and torch.isfinite(dispersion.grad).all())

    def test_patient_weighting_and_section_replication(self):
        sections, contract = fixture(); original = self.fit(sections, contract, mode='poisson')
        extra = copy.deepcopy(sections[0]); extra.record_id = 'r2'; extra.section_id = 's2'
        sections.append(extra)
        contract['records'].append(dict(contract['records'][0], record_id='r2', section_id='s2',
            support_sha256=support_sha256('r2', 's2', extra.feature_spot_ids, extra.gene_ids)))
        contract['artifacts'][0]['fit_record_ids'].append('r2')
        replicated = self.fit(sections, contract, mode='poisson')
        self.assertEqual(replicated['trace'][-1]['patient_weights'], {'p0': .5, 'p1': .5})
        for key, value in original['model'].state_dict().items():
            torch.testing.assert_close(value, replicated['model'].state_dict()[key], rtol=1e-12, atol=1e-12)

    def test_roles_count_types_labels_support_and_mode_rejected(self):
        for defect in ('role', 'counts', 'spot_order', 'gene_order', 'hash', 'mode', 'unknown_id'):
            with self.subTest(defect=defect):
                sections, contract = fixture(); mode = 'poisson'
                if defect == 'role': contract['records'][0]['role'] = 'calibration'
                if defect == 'counts': sections[0].counts = sections[0].counts.bool()
                if defect == 'spot_order': sections[0].count_spot_ids = ('b', 'a', 'c')
                if defect == 'gene_order': sections[0].count_gene_ids = ('g1', 'g0')
                if defect == 'hash': contract['records'][0]['support_sha256'] = '0' * 64
                if defect == 'mode': mode = 'made_up'
                if defect == 'unknown_id': sections[0].feature_spot_ids = ('unknown', 'b', 'c')
                with self.assertRaises(ValueError): self.fit(sections, contract, mode=mode)

    def test_relation_only_and_disconnected_point_release_withheld(self):
        for mode in ('conditional', 'product_moment', 'poisson'):
            sections, contract = fixture()
            sections[0].spot_edges = torch.tensor([[0, 1]])
            contract['records'][0]['connected_design'] = False
            result = self.fit(sections, contract, mode=mode)
            s = sections[0]
            out = predict_n1_mode(result['model'], s.features, s.context,
                record=contract['records'][0], spot_ids=s.feature_spot_ids, gene_ids=s.gene_ids,
                spot_edges=s.spot_edges, gene_edges=s.gene_edges)
            if mode in ('conditional', 'product_moment'):
                self.assertNotIn('empirical_log_mean', out)
            else:
                # Full point supervision identifies the fitted field even if the
                # comparison graph is disconnected; do not unfairly gate baseline.
                self.assertIn('empirical_log_mean', out)
        self.assertNotIn('counts', inspect.signature(predict_n1_mode).parameters)

    def test_budget_exhaustion_and_reproducibility(self):
        sections, contract = fixture()
        # Windows monotonic may not tick during a tiny fit. A controlled elapsed
        # clock tests the gate itself, not an unsupported sub-tick wall promise.
        ticks = iter([0., 1., 1., 1.])
        with patch.object(n1_benchmark, 'time', SimpleNamespace(monotonic=lambda: next(ticks))):
            stopped = fit_n1_mode(sections, contract, 'model', mode='poisson', max_steps=2,
                max_wall_seconds=.5, seed=0)
        self.assertEqual((stopped['status'], stopped['steps_completed']), ('budget_exhausted', 0))
        s = sections[0]
        with self.assertRaises(ValueError):
            predict_n1_mode(stopped['model'], s.features, s.context, record=contract['records'][0],
                spot_ids=s.feature_spot_ids, gene_ids=s.gene_ids,
                spot_edges=s.spot_edges, gene_edges=s.gene_edges)
        a, b = self.fit(sections, contract), self.fit(sections, contract)
        self.assertEqual(a['common_initial_sha256'], b['common_initial_sha256'])
        for key, value in a['model'].state_dict().items():
            torch.testing.assert_close(value, b['model'].state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
