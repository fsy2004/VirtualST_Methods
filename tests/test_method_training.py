"""Artificial integration and leakage checks; no scientific performance evidence."""
import copy
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from method_training import FeatureSection, fit_n1_sections, support_sha256, predict_n1_features


def fixture():
    sections, records = [], []
    for k in range(2):
        rid, sid, patient = f'r{k}', f's{k}', f'p{k}'
        spots, genes = ('a', 'b', 'c'), ('g0', 'g1')
        sections.append(FeatureSection(rid, sid, torch.tensor([[0., 1.], [1., 0.], [1., 1.]]),
            torch.tensor([.2]), torch.tensor([[2, 1], [1, 3], [3, 2]]), spots, spots, genes,
            genes, torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1]])))
        records.append(dict(record_id=rid, section_id=sid, source_patient=patient,
            source_group=patient, source_accession='fixture', identity_evidence='artificial',
            role='train', complete_support=True, connected_design=True,
            support_sha256=support_sha256(rid, sid, spots, genes)))
    contract = dict(records=records, prediction_artifact='model', artifacts=[dict(
        artifact_id='model', kind='train_fit', fit_record_ids=['r0', 'r1'],
        dependencies=[], inference_inputs=['image_features', 'image_context'])])
    return sections, contract


class MethodTrainingTests(unittest.TestCase):
    def test_optimizer_overflow_cannot_return_completed(self):
        sections, contract = fixture()
        with self.assertRaisesRegex(ValueError, 'nonfinite parameter'):
            fit_n1_sections(sections, contract, 'model', max_steps=1, max_wall_seconds=15,
                seed=7, rank=2, hidden_dim=3, relation_lr=1e308, level_lr=1e308)

    def test_import_from_project_root_without_sys_path_injection(self):
        result = subprocess.run([sys.executable, '-c', 'from src.method_training import fit_n1_sections'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_count_dtype_and_id_container_rejected(self):
        for defect in ('bool', 'complex', 'spot_string', 'gene_string'):
            with self.subTest(defect=defect):
                sections, contract = fixture()
                if defect == 'bool': sections[0].counts = sections[0].counts.bool()
                if defect == 'complex': sections[0].counts = sections[0].counts.to(torch.complex128)
                if defect == 'spot_string': sections[0].count_spot_ids = 'abc'
                if defect == 'gene_string':
                    for s,r in zip(sections,contract['records']):
                        s.gene_ids=('x','y'); s.count_gene_ids='xy'
                        r['support_sha256']=support_sha256(s.record_id,s.section_id,s.feature_spot_ids,s.gene_ids)
                with self.assertRaises(ValueError): self.fit(sections, contract)

    def fit(self, sections, contract, **kwargs):
        return fit_n1_sections(sections, contract, 'model', max_steps=2,
            max_wall_seconds=15, seed=7, rank=2, hidden_dim=3, **kwargs)

    def test_fit_reproducible_bounded_and_input_unchanged(self):
        sections, contract = fixture()
        before = sections[0].features.clone()
        a, b = self.fit(sections, contract), self.fit(sections, contract)
        self.assertEqual(a['status'], 'completed')
        self.assertEqual(a['steps_completed'], 2)
        self.assertEqual(a['trace'][-1]['patient_weights'], {'p0': .5, 'p1': .5})
        self.assertEqual(next(a['model'].parameters()).dtype, torch.float64)
        for key, value in a['model'].state_dict().items():
            torch.testing.assert_close(value, b['model'].state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(before, sections[0].features)

    def test_reject_misalignment_hash_missing_fit_and_wrong_section(self):
        for defect in ('spot_order', 'gene_order', 'hash', 'missing_record', 'section'):
            with self.subTest(defect=defect):
                sections, contract = fixture()
                if defect == 'spot_order': sections[0].count_spot_ids = ('b', 'a', 'c')
                if defect == 'gene_order': sections[0].count_gene_ids = ('g1', 'g0')
                if defect == 'hash': contract['records'][0]['support_sha256'] = '0' * 64
                if defect == 'missing_record': sections.pop()
                if defect == 'section': sections[0].section_id = 'wrong'
                with self.assertRaises(ValueError): self.fit(sections, contract)

    def test_nontraining_fit_rejected(self):
        for role in ('calibration', 'development_test', 'sealed_confirmation'):
            sections, contract = fixture()
            contract['records'][0]['role'] = role
            with self.assertRaises(ValueError): self.fit(sections, contract)
        sections, contract = fixture()
        for r in contract['records']: r['role'] = 'selection'
        contract['artifacts'][0]['kind'] = 'selection_fit'
        with self.assertRaises(ValueError): self.fit(sections, contract)

    def test_patient_weights_do_not_depend_on_section_count(self):
        sections, contract = fixture()
        extra = copy.deepcopy(sections[0]); extra.record_id = 'r2'; extra.section_id = 's2'
        sections.append(extra)
        record = dict(contract['records'][0], record_id='r2', section_id='s2',
            support_sha256=support_sha256('r2', 's2', extra.feature_spot_ids, extra.gene_ids))
        contract['records'].append(record); contract['artifacts'][0]['fit_record_ids'].append('r2')
        result = self.fit(sections, contract)
        self.assertEqual(result['trace'][-1]['patient_weights'], {'p0': .5, 'p1': .5})
        original, original_contract = fixture()
        baseline = self.fit(original, original_contract)
        for key, value in baseline['model'].state_dict().items():
            torch.testing.assert_close(value, result['model'].state_dict()[key], atol=1e-12, rtol=1e-12)

    def test_disconnected_relationship_only_and_false_connected_rejected(self):
        sections, contract = fixture()
        sections[0].spot_edges = torch.tensor([[0, 1]])
        with self.assertRaises(ValueError): self.fit(sections, contract)
        contract['records'][0]['connected_design'] = False
        result = self.fit(sections, contract)
        s = sections[0]
        prediction = predict_n1_features(result['model'], s.features, s.context,
            record=contract['records'][0], spot_ids=s.feature_spot_ids, gene_ids=s.gene_ids,
            spot_edges=s.spot_edges, gene_edges=s.gene_edges)
        self.assertNotIn('empirical_log_mean', prediction)
        self.assertEqual(prediction['point_status'], 'withheld_disconnected_design')

    def test_time_budget_is_not_reported_completed(self):
        sections, contract = fixture()
        result = fit_n1_sections(sections, contract, 'model', max_steps=2,
            max_wall_seconds=1e-12, seed=0)
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual(result['steps_completed'], 0)

    def test_invalid_numbers_and_noncomplete_support_rejected(self):
        for defect in ('nan', 'fraction', 'incomplete'):
            sections, contract = fixture()
            if defect == 'nan': sections[0].features[0, 0] = float('nan')
            if defect == 'fraction': sections[0].counts = sections[0].counts.double() + .5
            if defect == 'incomplete': contract['records'][0]['complete_support'] = False
            with self.assertRaises(ValueError): self.fit(sections, contract)


if __name__ == '__main__': unittest.main()
