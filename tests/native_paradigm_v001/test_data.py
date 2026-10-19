"""NEW deterministic identity/admission/panel/truth contracts; no real inputs."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from virtualst.native_paradigm_v001.contracts import NativeHOnlyBatch, NativeTrainingCase
from virtualst.native_paradigm_v001.data import (CaseIdentity, NativeStudyPlan,
    NativeTruth, admit_fitting_cases, admit_held_inputs, bind_training_population,
    validate_native_truth)
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe


def protocol(**changes):
    result = dict(assessment_kind='CONSTRUCTED', aggregation='PATIENT',
        primary_arm='jco_query', comparator_arm='full_F_direct',
        primary_contrast='RELATIVE_OF_AGGREGATE', allow_unknown_independence=True)
    result.update(changes); return result


def case(case_id, patient_id, role, **extra):
    options = dict(role=role, assay_id='literal_native_capture',
        native_support_convention='PITCH_SQUARE_CLIPPED_IMAGE_BAG',
        support_ids=('s0', 's1'), input_recipe_id=NativeViewRecipe(4).identity)
    options.update(extra)
    return CaseIdentity(case_id, patient_id, 'one_reported_source', **options)


def cases():
    return (case('B1', 'p1', 'B'), case('B2', 'p2', 'B'), case('C1', 'p3', 'C'),
        case('H1', 'q1', 'HELD'), case('H2', 'q2', 'HELD'))


def plan(records=None, **changes):
    return NativeStudyPlan(cases() if records is None else records,
        study_id='literal_constructed_study', protocol=protocol(**changes))


def H(record):
    weights = torch.full((2, 196), 1/196, dtype=torch.float64)
    geometry = torch.stack((weights.sum(1).log(), torch.ones(2, dtype=torch.float64)), dim=1)
    return NativeHOnlyBatch(record.case_id, record.model_patient_id, record.support_ids,
        torch.zeros((2, 3, 224, 224), dtype=torch.float32),
        torch.zeros((2, 3, 224, 224), dtype=torch.float32), weights,
        torch.zeros((2, 196, 2), dtype=torch.float64), geometry,
        record.input_recipe_id, ('log_native_mass', 'valid_fraction'))


def fitting(study):
    values = {'B1': [[0., 10., 1.], [0., 8., 1.]],
        'B2': [[0., 6., 1.], [0., 4., 1.]],
        'C1': [[99999., 0., 0.], [99999., 0., 0.]]}
    result = []
    for ident in study.F_case_ids:
        y = torch.tensor(values[ident], dtype=torch.float64)
        result.append(NativeTrainingCase(H(study.case(ident)), ('g0', 'g1', 'g2'), y,
            torch.ones_like(y, dtype=torch.bool)))
    return tuple(result)


class NativeDataTests(unittest.TestCase):
    def test_case_relative_primary_requires_case_aggregation(self):
        for aggregation in ('PATIENT', 'SOURCE'):
            with self.subTest(aggregation=aggregation), self.assertRaisesRegex(ValueError, 'CASE aggregation'):
                plan(aggregation=aggregation, primary_contrast='MEAN_CASE_RELATIVE')
        self.assertEqual(plan(aggregation='CASE', primary_contrast='MEAN_CASE_RELATIVE').protocol['aggregation'], 'CASE')

    def test_owned_metadata_unknown_source_and_conservative_unknown_patient_are_explicit(self):
        unknown = CaseIdentity('B1', None, None, role='B', assay_id='capture',
            native_support_convention='pitch', support_ids=('s0', 's1'),
            input_recipe_id=NativeViewRecipe(4).identity, split_group_id='conservative_p1')
        self.assertIsNone(unknown.patient_id); self.assertIsNone(unknown.source_id)
        self.assertEqual(unknown.model_patient_id, 'conservative_p1')
        changed = unknown.metadata(); changed['patient_id'] = 'fabricated'
        self.assertIsNone(unknown.patient_id)
        self.assertEqual(CaseIdentity.from_metadata(unknown.metadata()).identity, unknown.identity)
        for arguments in ((None, None, {}), ('UNKNOWN', None, {}),
                (None, None, dict(split_group_id='p', patient_identity_status='VERIFIED'))):
            patient, source, extra = arguments
            with self.assertRaises(ValueError):
                CaseIdentity('x', patient, source, role='B', assay_id='capture',
                    native_support_convention='pitch', **extra)

    def test_plan_exact_original_role_and_patient_rosters(self):
        study = plan()
        self.assertEqual(study.F_case_ids, ('B1', 'B2', 'C1'))
        self.assertEqual(study.B_patient_ids, ('p1', 'p2'))
        self.assertEqual(study.C_patient_ids, ('p3',))
        self.assertEqual(study.held_patient_ids, ('q1', 'q2'))
        self.assertEqual(study.input_recipe_id, NativeViewRecipe(4).identity)
        metadata = study.metadata(); metadata['cases'][0]['source_id'] = 'other'
        self.assertEqual(study.case('B1').source_id, 'one_reported_source')

    def test_minimum_core_five_groups_and_duplicate_or_incomplete_case_metadata_reject(self):
        with self.assertRaises(ValueError): plan((cases()[0], cases()[2]))
        with self.assertRaises(ValueError): plan(cases() + (cases()[0],))
        incomplete = case('B1', 'p1', 'B', support_ids=())
        with self.assertRaises(ValueError): plan((incomplete,) + cases()[1:])
        wrong_recipe = case('H2', 'q2', 'HELD', input_recipe_id=NativeViewRecipe(8).identity)
        with self.assertRaises(ValueError): plan(cases()[:-1] + (wrong_recipe,))

    def test_known_patient_slide_alias_and_split_components_never_cross_roles(self):
        for field, value in (('slide_id', 'same_slide'), ('alias_ids', ('same_alias',)),
                ('split_group_id', 'same_split')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'crosses'):
                records = list(cases())
                records[0] = case('B1', 'p1', 'B', **{field: value})
                records[3] = case('H1', 'q1', 'HELD', **{field: value})
                plan(tuple(records))
        records = list(cases()); records[3] = case('H1', 'p1', 'HELD')
        with self.assertRaises(ValueError): plan(tuple(records))

    def test_known_alias_within_role_cannot_create_different_model_patients(self):
        records = list(cases())
        records[0] = case('B1', 'p1', 'B', alias_ids=('same_original_patient',))
        records[1] = case('B2', 'p2', 'B', alias_ids=('same_original_patient',))
        with self.assertRaisesRegex(ValueError, 'COMMON model_patient_id'): plan(tuple(records))
        extra = case('B1_slide2', 'p1', 'B', slide_id='slide2')
        valid = plan(cases() + (extra,))
        self.assertEqual(valid.B_patient_ids, ('p1', 'p2'))

    def test_explicit_protocol_has_no_defaults_or_inferred_confirmation(self):
        with self.assertRaises(ValueError): NativeStudyPlan(cases(), study_id='x')
        missing = protocol(); missing.pop('aggregation')
        with self.assertRaises(ValueError): NativeStudyPlan(cases(), study_id='x', protocol=missing)
        with self.assertRaises(ValueError): plan(primary_arm='full_F_direct')
        with self.assertRaises(ValueError): plan(allow_unknown_independence=False)
        with self.assertRaises(ValueError): plan(assessment_kind='CONFIRMATION')
        records = tuple(case(row.case_id, row.patient_id, row.role,
            patient_identity_status='VERIFIED', source_identity_status='VERIFIED',
            global_donor_alias_status='VERIFIED', pretraining_overlap_status='VERIFIED_NO_OVERLAP',
            adaptive_history_status='REUSED_ADAPTIVE') for row in cases())
        with self.assertRaisesRegex(ValueError, 'adaptively reused'):
            plan(records, assessment_kind='CONFIRMATION', allow_unknown_independence=False)

    def test_F_and_held_admission_preserves_exact_original_axis_and_recipe(self):
        study = plan(); F = fitting(study)
        self.assertEqual(tuple(row.case_id for row in admit_fitting_cases(study, tuple(reversed(F)))), study.F_case_ids)
        held = tuple(H(study.case(key)) for key in study.held_case_ids)
        self.assertEqual(tuple(row.case_id for row in admit_held_inputs(study, dict(zip(study.held_case_ids, held)))), study.held_case_ids)
        with self.assertRaises(ValueError): admit_fitting_cases(study, F[:-1])
        with self.assertRaises(ValueError): admit_held_inputs(study, (held[0], held[0]))
        wrong = replace(held[0], patient_id='false_patient')
        with self.assertRaises(ValueError): admit_held_inputs(study, (wrong, held[1]))
        with self.assertRaises((ValueError, TypeError)): admit_held_inputs(study, F)
        wrong_recipe = replace(held[0], input_recipe_id=NativeViewRecipe(7).identity)
        with self.assertRaises(ValueError): admit_held_inputs(study, (wrong_recipe, held[1]))
        old_geometry = replace(held[0], geometry=held[0].geometry[:, :1],
            geometry_feature_names=('log_native_mass',))
        with self.assertRaisesRegex(ValueError, 'geometry names'):
            admit_held_inputs(study, (old_geometry, held[1]))
        unknown = case('B1', None, 'B', split_group_id='explicit_conservative_group')
        unknown_study = plan((unknown,) + cases()[1:])
        admitted = admit_fitting_cases(unknown_study, fitting(unknown_study))
        self.assertEqual(admitted[0].patient_id, 'explicit_conservative_group')
        self.assertIsNone(unknown_study.case('B1').patient_id)

    def test_original_integer_domain_rejects_fractional_labels_before_panel_fit(self):
        study = plan(); F = list(fitting(study))
        y = F[0].counts.clone(); y[0, 0] = .25
        F[0] = replace(F[0], counts=y)
        with self.assertRaisesRegex(ValueError, 'integer'): bind_training_population(study, tuple(F), panel_size=2)

    def test_common_panel_is_original_B_only_with_C_high_expression_and_order_preserved(self):
        study = plan(); bound = bind_training_population(study, fitting(study), panel_size=2)
        self.assertEqual(bound.panel_gene_ids, ('g1', 'g2'))
        self.assertEqual(bound.panel_metadata['panel_B_case_ids'], ['B1', 'B2'])
        self.assertEqual(bound.panel_metadata['preprocessing_metadata']['training_patient_ids'], ['p1', 'p2'])
        self.assertEqual(tuple(row.case_id for row in bound.B_cases), study.B_case_ids)
        self.assertEqual(tuple(row.case_id for row in bound.C_cases), study.C_case_ids)
        metadata = bound.panel_metadata; metadata['gene_ids'].reverse()
        self.assertEqual(bound.panel_gene_ids, ('g1', 'g2'))

    def test_original_fitting_hash_receipt_guards_later_mutation(self):
        study = plan(); F = fitting(study)
        bound = bind_training_population(study, F, panel_size=2); before = bound.identity
        records = bound.original_F_records; records[0]['case_id'] = 'fake'
        self.assertEqual(bound.identity, before)
        F[0].counts[0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'changed'): bound.identity

    def test_native_truth_owned_zero_missing_and_unknown_source_identity(self):
        Y = np.array([[0., np.nan], [2., 0.]], dtype=np.float64)
        M = np.array([[True, False], [True, True]], dtype=np.bool_)
        truth = NativeTruth(Y, M, case_id='held', support_ids=('s0', 's1'), gene_ids=('g0', 'g1'))
        before = truth.identity; Y[0, 0] = 999
        self.assertEqual(truth.Y[0, 0], 0.); self.assertIsNone(truth.source_id)
        copied = truth.M; copied[:] = False
        self.assertTrue(truth.M[0, 0]); self.assertEqual(truth.identity, before)
        self.assertTrue(np.isnan(truth.Y[0, 1]))

    def test_native_truth_rejects_wrong_axes_noninteger_mask_and_empty_domain(self):
        Y = np.array([[0., 1.]], dtype=np.float64); M = np.ones((1, 2), dtype=np.bool_)
        for bad in (Y.astype(np.float32), np.array([[0., .5]]), np.array([[0., -1.]]), np.array([[0., np.inf]])):
            with self.subTest(value=str(bad)), self.assertRaises(ValueError):
                validate_native_truth(bad, M, support_ids=('s',), gene_ids=('a', 'b'))
        with self.assertRaises(ValueError):
            validate_native_truth(Y, np.zeros_like(M), support_ids=('s',), gene_ids=('a', 'b'))
        with self.assertRaises(ValueError):
            validate_native_truth(np.full_like(Y, np.nan), np.zeros_like(M), support_ids=('s',), gene_ids=('a', 'b'))


if __name__ == '__main__': unittest.main()
