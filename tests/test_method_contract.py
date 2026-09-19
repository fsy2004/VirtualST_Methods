"""Adversarial lineage/role checks, not evidence of actual source independence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from method_contract import audit_contract, validate_inference_payload, fit_row_groups


def record(rid, patient, role, accession='SOURCE'):
    return dict(record_id=rid, source_accession=accession,
                source_patient=patient, source_group='canonical:'+patient if patient else 'unresolved',
                section_id=rid, role=role, identity_evidence='fixture only')


def contract():
    return dict(records=[record('t','A','train'),record('c','B','calibration'),record('v','C','development_test')],
                artifacts=[
                    dict(artifact_id='rules',kind='fixed_rule',fit_record_ids=[],dependencies=[],inference_inputs=['coordinates_um']),
                    dict(artifact_id='model',kind='train_fit',fit_record_ids=['t'],dependencies=['rules'],inference_inputs=['image_features']),
                    dict(artifact_id='cal',kind='calibration_fit',fit_record_ids=['c'],dependencies=['model'],inference_inputs=[])],
                prediction_artifact='model',calibration_artifact='cal')


class MethodContractTests(unittest.TestCase):
    def test_valid_nested_contract_does_not_mutate_input(self):
        c=contract();saved=deepcopy(c);r=audit_contract(c)
        self.assertEqual(r['source_groups_by_role']['calibration'],['canonical:B'])
        self.assertEqual(c,saved)

    def test_same_patient_republished_under_another_accession_cannot_cross_roles(self):
        c=contract();c['records'][1].update(source_accession='REPUBLICATION',source_patient='aliasA',source_group='canonical:A')
        with self.assertRaisesRegex(ValueError,'source group'):audit_contract(c)

    def test_same_source_patient_cannot_be_laundered_into_two_groups(self):
        c=contract();c['records'][1].update(source_patient='A',source_group='renamed:A')
        with self.assertRaisesRegex(ValueError,'mapping'):audit_contract(c)

    def test_unknown_patient_is_not_replaced_with_section(self):
        c=contract();c['records'][1]['source_patient']=None
        with self.assertRaisesRegex(ValueError,'unknown patient'):audit_contract(c)

    def test_common_missing_patient_tokens_are_rejected(self):
        for token in ['NA','N/A','UNK','?','unknown']:
            c=contract();c['records'][1]['source_patient']=token
            with self.subTest(token=token), self.assertRaises(ValueError):audit_contract(c)

    def test_same_source_section_cannot_enter_twice_under_record_aliases(self):
        c=contract();alias=deepcopy(c['records'][0]);alias['record_id']='t_alias'
        c['records'].append(alias);c['artifacts'][1]['fit_record_ids'].append('t_alias')
        with self.assertRaisesRegex(ValueError,'duplicate source section'):audit_contract(c)

    def test_duplicate_record_and_conflicting_section_fail(self):
        for field in ['record_id','section_id']:
            c=contract();c['records'][1][field]='t'
            with self.assertRaises(ValueError):audit_contract(c)

    def test_test_data_cannot_fit_gene_selection_or_normalization(self):
        c=contract();c['artifacts'][1]['fit_record_ids']=['t','v']
        with self.assertRaisesRegex(ValueError,'fit role'):audit_contract(c)

    def test_inner_fold_nuisance_must_refit_within_that_training_role(self):
        c=contract();c['records'][0]['role']='selection'
        with self.assertRaisesRegex(ValueError,'fit role'):audit_contract(c)

    def test_calibration_cannot_be_a_hidden_predictor_dependency(self):
        c=contract();c['artifacts'].append(dict(artifact_id='proxy',kind='calibration_fit',fit_record_ids=['c'],dependencies=[],inference_inputs=[]))
        c['artifacts'][0]['dependencies']=['proxy']
        with self.assertRaisesRegex(ValueError,'calibration dependency'):audit_contract(c)

    def test_dependency_cycles_and_unknown_dependencies_fail(self):
        for dep in ['model','missing']:
            c=contract();c['artifacts'][0]['dependencies']=[dep]
            with self.assertRaises(ValueError):audit_contract(c)

    def test_fixed_rule_cannot_silently_fit_on_labels(self):
        c=contract();c['artifacts'][0]['fit_record_ids']=['t']
        with self.assertRaisesRegex(ValueError,'fixed'):audit_contract(c)

    def test_sealed_confirmation_labels_cannot_calibrate(self):
        c=contract();c['records'][1]['role']='sealed_confirmation'
        with self.assertRaisesRegex(ValueError,'fit role'):audit_contract(c)

    def test_external_encoder_requires_version_and_overlap_status(self):
        c=contract();c['artifacts'][0]['kind']='external'
        with self.assertRaises(ValueError):audit_contract(c)
        c['artifacts'][0].update(external_source_version='official:commit-fixture',pretraining_overlap='unknown')
        r=audit_contract(c)
        self.assertEqual(r['external_overlap']['rules'],'unknown')

    def test_target_rna_and_rna_derived_inputs_are_rejected(self):
        for key in ['target_rna','composition_from_target_rna','unexpected']:
            with self.assertRaises(ValueError):validate_inference_payload({'image_features':[[1]],key:[]})
        c=contract();c['artifacts'][0]['inference_inputs']=['target_rna']
        with self.assertRaises(ValueError):audit_contract(c)

    def test_prediction_requires_explicit_features_and_no_unknown_keys(self):
        validate_inference_payload({'image_features':[[1]],'record_ids':['v']})
        with self.assertRaises(ValueError):validate_inference_payload({'coordinates_um':[[0,0]]})

    def test_numerical_rows_must_match_the_declared_artifact_fit_records(self):
        self.assertEqual(fit_row_groups(contract(),'model',['t','t']),['canonical:A','canonical:A'])
        with self.assertRaises(ValueError):fit_row_groups(contract(),'model',['t','v'])
        with self.assertRaises(ValueError):fit_row_groups(contract(),'model',[])

    def test_rows_cannot_omit_a_declared_fit_section(self):
        c=contract();c['records'].append(record('t2','A','train'));c['artifacts'][1]['fit_record_ids'].append('t2')
        with self.assertRaises(ValueError):fit_row_groups(c,'model',['t'])


if __name__=='__main__':unittest.main()
