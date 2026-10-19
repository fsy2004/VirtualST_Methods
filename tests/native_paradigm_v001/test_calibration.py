"""Focused invented common-calibration contracts; ROOT executes after ALLSTOP."""
from dataclasses import replace
from types import SimpleNamespace
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from paradigm_fixture import (make_dictionary, make_cases, cases_three_patients,
    make_batch, block_manifest)
from virtualst.native_paradigm_v001.contracts import REFERENCE_ARMS, SCENARIO_RECIPE, SolverConfig, identity
from virtualst.native_paradigm_v001.calibration import (
    scenario_declarations, compile_common_scenarios, calibrate_native_arm,
)
import virtualst.native_paradigm_v001.calibration as engine
from virtualst.native_joint_operator_v001.contracts import CompiledJointState, NativeTrainingCase
from virtualst.native_joint_operator_v001.dictionary import JointScenarioBank
from virtualst.native_joint_controls_v001.calibration import ControlScenarioBank


def split_cases():
    cases = tuple(sorted(cases_three_patients(), key=lambda case: (case.patient_id, case.case_id)))
    return (tuple(case for case in cases if case.patient_id in ('p1', 'p2')),
        tuple(case for case in cases if case.patient_id == 'p3'))


def solver_config():
    return SolverConfig(outer_steps=2, inner_steps=2, certificate_shrinks=2)


def _identity(arm, dictionary):
    return dictionary.identity if arm == 'joint_regression' else dictionary.compiled_state.identity


def _base(arm, dictionary):
    return dictionary.base_model if arm == 'joint_regression' else dictionary


def call_calibration(arm, dictionary, B, C):
    return calibrate_native_arm(arm, dictionary, B_cases=B, C_cases=C,
        block_manifest=block_manifest(B), basis_anchors=1, solver_config=solver_config())


class CommonCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse actual constructed banks between checks; no repeated old suites
        # and no neural optimization is hidden in this fixture preparation.
        cls.B, cls.C = split_cases()
        cls.dictionaries, cls.banks, cls.original = {}, {}, {}
        for arm in REFERENCE_ARMS:
            dictionary = make_dictionary(arm, cases=cls.B)
            cls.dictionaries[arm] = dictionary
            cls.original[arm] = (_identity(arm, dictionary), _base(arm, dictionary)._versions())
            cls.banks[arm] = compile_common_scenarios(arm, dictionary, cls.B, block_manifest(cls.B))

    def cached_bank(self, arm, dictionary, B, manifest, **kwargs):
        self.assertIs(dictionary, self.dictionaries[arm])
        self.assertEqual(tuple(case.case_id for case in B), tuple(case.case_id for case in self.B))
        return self.banks[arm]

    def test_declarations_are_H_only_ordered_and_own_original_support_exclusions(self):
        ids, declarations = scenario_declarations(tuple(reversed(self.B)), block_manifest(self.B))
        self.assertEqual(ids, self.banks['jco_query'].scenario_ids)
        self.assertEqual(declarations[0], dict(kind='canonical', patient_id=None,
            block_id=None, excluded_supports={}))
        cursor = 1
        for patient in ('p1', 'p2'):
            own = [case for case in self.B if case.patient_id == patient]
            whole = declarations[cursor]
            self.assertEqual(whole['kind'], 'patient')
            self.assertEqual(whole['excluded_supports'],
                {case.case_id: list(case.image.support_ids) for case in own})
            self.assertEqual(ids[cursor], 'delete:' + identity(dict(kind='patient',
                patient_id=patient, block_id=None)))
            blocks = sorted({label for case in own for label in block_manifest(self.B)[case.case_id]})
            self.assertEqual([row['block_id'] for row in declarations[cursor + 1:cursor + 1 + len(blocks)]], blocks)
            cursor += 1 + len(blocks)
        self.assertEqual(cursor, len(ids))
        declarations[1]['excluded_supports'].clear()
        fresh = scenario_declarations(self.B, block_manifest(self.B))[1]
        self.assertTrue(fresh[1]['excluded_supports'])
        with self.assertRaises(ValueError): scenario_declarations(self.B, {})

    def test_genuine_all_three_banks_share_exact_scenarios_and_preserve_original_dictionary(self):
        expected_ids, expected = scenario_declarations(self.B, block_manifest(self.B))
        for arm in REFERENCE_ARMS:
            with self.subTest(arm=arm):
                dictionary, bank = self.dictionaries[arm], self.banks[arm]
                self.assertIs(type(bank), ControlScenarioBank if arm == 'joint_regression' else JointScenarioBank)
                self.assertEqual(bank.scenario_ids, expected_ids)
                self.assertEqual(bank.metadata['declarations'], list(expected))
                self.assertEqual(bank.metadata['scenario_recipe'], SCENARIO_RECIPE)
                self.assertEqual(bank.training_patient_ids, ('p1', 'p2'))
                self.assertEqual(bank.metadata['costs']['patient_deletion_compilations'], 2)
                self.assertEqual((_identity(arm, dictionary), _base(arm, dictionary)._versions()), self.original[arm])
                if arm == 'joint_regression':
                    np.testing.assert_array_equal(bank.betas[0], dictionary.beta)
                    self.assertIsNone(dictionary.base_model._compiled_state)
                else:
                    np.testing.assert_array_equal(bank.codes[0], dictionary.compiled_state.codes.numpy())
                    np.testing.assert_array_equal(bank.available[0], dictionary.compiled_state.available.numpy())

    def test_whole_patient_deletion_keeps_original_denominator_and_empty_gene_exact_null(self):
        cases = make_cases()
        counts, observed = cases[1].counts.clone(), cases[1].observed.clone()
        # g0 remains eligible for preprocessing, but has only one observation in
        # p2; deleting p1 leaves no estimable contrast for this native gene.
        counts[1:, 0] = float('nan'); observed[1:, 0] = False
        B = (cases[0], NativeTrainingCase(cases[1].image, cases[1].gene_ids, counts, observed))
        original_solve = engine.solve_joint
        for arm in ('jco_query', 'joint_regression'):
            with self.subTest(arm=arm):
                dictionary = make_dictionary(arm, cases=B)
                selected = []
                def solve(moments, references, **kwargs):
                    selected.append(tuple(references))
                    self.assertEqual(moments.patient_ids, ('p1', 'p2'))
                    return original_solve(moments, references, **kwargs)
                with patch.object(engine, 'solve_joint', side_effect=solve):
                    bank = compile_common_scenarios(arm, dictionary, B, block_manifest(B))
                self.assertTrue(selected)
                self.assertTrue(all(value == ('p1', 'p2') for value in selected))
                scenario = next(i for i, row in enumerate(bank.metadata['declarations'])
                    if row['kind'] == 'patient' and row['patient_id'] == 'p1')
                gene = bank.gene_ids.index('g0')
                if arm == 'joint_regression':
                    np.testing.assert_array_equal(bank.betas[scenario, gene], np.zeros(_base(arm, dictionary).config.dimension))
                else:
                    self.assertFalse(bank.available[scenario, 0, gene])
                    np.testing.assert_array_equal(bank.codes[scenario, 0, gene], np.zeros(dictionary.config.code_width))

    def test_all_C_H_is_sealed_before_alignment_with_same_patient_total_denominator_and_missing_gene(self):
        original = self.C[0]
        counts, observed = original.counts.clone(), original.observed.clone()
        counts[:, 0] = float('nan'); observed[:, 0] = False
        first = NativeTrainingCase(original.image, original.gene_ids, counts, observed)
        second = NativeTrainingCase(make_batch('second_C', 'p3', n=first.image.n_supports, offset=.31),
            first.gene_ids, counts.clone(), observed.clone())
        C = (first, second)
        original_joint, original_control, original_align = (engine.decompose_joint_batch,
            engine.decompose_control_batch, engine.align_case)
        for arm in REFERENCE_ARMS:
            with self.subTest(arm=arm):
                predicted = set()
                def joint(dictionary, image, *args, **kwargs):
                    predicted.add(image.case_id); return original_joint(dictionary, image, *args, **kwargs)
                def control(dictionary, image, *args, **kwargs):
                    predicted.add(image.case_id); return original_control(dictionary, image, *args, **kwargs)
                def align(case, *args, **kwargs):
                    self.assertEqual(predicted, {value.case_id for value in C})
                    return original_align(case, *args, **kwargs)
                with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                        patch.object(engine, 'decompose_joint_batch', side_effect=joint), \
                        patch.object(engine, 'decompose_control_batch', side_effect=control), \
                        patch.object(engine, 'align_case', side_effect=align):
                    result = call_calibration(arm, self.dictionaries[arm], self.B, C)
                self.assertTrue(result.report['complete_predictor'], result.report)
                self.assertTrue(result.report['calibration']['strict'])
                self.assertTrue(result.report['calibration']['complete'])
                self.assertTrue(result.report['coefficient_solver']['finite_search_completed'])
                expected_n_obs = sum(int(case.observed.sum()) for case in C)
                self.assertEqual(result.report['C_patient_n_obs'], {'p3': expected_n_obs})
                self.assertEqual(result.report['coefficient_solver']['patient_n_obs'],
                    [dict(patient_id='p3', n_obs=expected_n_obs)])
                gene = result.model.gene_ids.index('g0')
                np.testing.assert_array_equal(result.model.coefficients[:, :, gene], np.zeros((1, 1)))
                self.assertEqual(result.report['costs']['neural_fit_calls'], 0)
                self.assertEqual(result.report['costs']['C_case_forwards'], 2)
                self.assertEqual(result.report['costs']['C_target_alignments'], 2)
                self.assertEqual(len(result.model.provenance), 10 if arm == 'joint_regression' else 6)
                self.assertEqual(result.report['declaration_identity'], self.banks[arm].metadata['declaration_identity'])

    def test_incomplete_search_or_strict_but_incomplete_certificate_never_returns_zero_predictor(self):
        arm = 'joint_regression'; dictionary = self.dictionaries[arm]
        zero = np.zeros((1, 1, len(dictionary.gene_ids)))
        pending = SimpleNamespace(coefficients=zero, report=dict(finite_search_completed=False))
        with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                patch.object(engine, 'fit_coefficients', return_value=pending), \
                patch.object(engine, 'repair_and_certify', side_effect=AssertionError('pending cannot certify')):
            result = call_calibration(arm, dictionary, self.B, self.C)
        self.assertIsNone(result.model)
        self.assertFalse(result.report['complete_predictor'])
        self.assertEqual(result.report['calibration']['status'], 'INCOMPLETE_COEFFICIENT_SEARCH')
        complete_search = SimpleNamespace(coefficients=zero, report=dict(finite_search_completed=True))
        incomplete_certificate = SimpleNamespace(coefficients=zero, report=dict(strict=True, complete=False))
        with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                patch.object(engine, 'fit_coefficients', return_value=complete_search), \
                patch.object(engine, 'repair_and_certify', return_value=incomplete_certificate):
            result = call_calibration(arm, dictionary, self.B, self.C)
        self.assertIsNone(result.model)
        self.assertFalse(result.report['complete_predictor'])
        self.assertEqual(result.report['costs']['final_code_replays'], 0)

    def test_returned_partial_solver_work_is_retained_and_expired_entry_is_incomplete(self):
        arm = 'joint_regression'; dictionary = self.dictionaries[arm]
        error = TimeoutError('injected finite-search interruption'); error.costs = dict(partial_units=3)
        with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                patch.object(engine, 'fit_coefficients', side_effect=error):
            result = call_calibration(arm, dictionary, self.B, self.C)
        self.assertIsNone(result.model)
        self.assertEqual(result.report['costs']['coefficient_calls_attempted'], 1)
        self.assertEqual(result.report['costs']['coefficient_calls_failed'], 1)
        self.assertEqual(result.report['costs']['coefficient_interrupted_partial_units'], 3)
        result = calibrate_native_arm(arm, dictionary, B_cases=self.B, C_cases=self.C,
            block_manifest=block_manifest(self.B), basis_anchors=1, solver_config=solver_config(), deadline=-math.inf)
        self.assertIsNone(result.model)
        self.assertFalse(result.report['calibration']['complete'])
        self.assertEqual(result.report['costs']['source_guard_calls'], 0)

    def test_unusable_C_is_explicit_direct_only_after_successful_final_replay(self):
        arm = 'joint_regression'; dictionary = self.dictionaries[arm]
        empty = NativeTrainingCase(self.C[0].image, self.C[0].gene_ids,
            torch.full_like(self.C[0].counts, float('nan')), torch.zeros_like(self.C[0].observed))
        with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                patch.object(engine, 'fit_coefficients', side_effect=AssertionError('no C target')):
            result = call_calibration(arm, dictionary, self.B, (empty,))
        self.assertTrue(result.report['complete_predictor'], result.report)
        self.assertEqual(result.report['status'], 'DIRECT_NO_CALIBRATION_MODE')
        self.assertEqual(result.report['costs']['final_code_replays'], 1)
        self.assertTrue(result.report['calibration']['complete'])
        np.testing.assert_array_equal(result.model.coefficients, np.zeros((1, 1, len(dictionary.gene_ids))))
        with patch.object(engine, 'compile_common_scenarios', side_effect=self.cached_bank), \
                patch.object(engine, '_canonical_replay', side_effect=ValueError('final replay mismatched')):
            failed = call_calibration(arm, dictionary, self.B, (empty,))
        self.assertIsNone(failed.model)
        self.assertFalse(failed.report['complete_predictor'])
        self.assertEqual(failed.report['stopped_stage'], 'canonical_dictionary_identity_replay')

    def test_unequal_canonical_JCO_replay_cannot_replace_original_complete_state(self):
        arm = 'jco_query'; dictionary = make_dictionary(arm, cases=self.B)
        state = dictionary.compiled_state; bound = state.identity
        original_compile = engine.compile_joint_codes
        def unequal(*args, **kwargs):
            actual = original_compile(*args, **kwargs)
            codes = actual.codes; codes[0, -1, 0] += .125
            changed = CompiledJointState(actual.operator_ids, actual.training_patient_ids,
                actual.gene_ids, codes, actual.available, actual.model_identity, actual.metadata)
            dictionary.install_codes(changed)
            return changed
        with patch.object(engine, 'compile_joint_codes', side_effect=unequal), self.assertRaisesRegex(ValueError, 'Canonical'):
            compile_common_scenarios(arm, dictionary, self.B, block_manifest(self.B))
        self.assertEqual(dictionary.compiled_state.identity, bound)
        np.testing.assert_array_equal(dictionary.compiled_state.codes.numpy(), state.codes.numpy())

    def test_changed_original_B_or_wrong_family_rejects_without_sensitivity_solves(self):
        arm = 'jco_query'; dictionary = self.dictionaries[arm]
        values = self.B[0].counts.clone(); index = torch.nonzero(self.B[0].observed)[0]
        values[index[0], index[1]] += 1.
        changed = (replace(self.B[0], counts=values),) + self.B[1:]
        with patch.object(engine, 'compile_contrast_moments', side_effect=AssertionError('reject ancestry first')):
            with self.assertRaises(ValueError):
                compile_common_scenarios(arm, dictionary, changed, block_manifest(self.B))
        with self.assertRaises(ValueError):
            compile_common_scenarios('jco_readout', dictionary, self.B, block_manifest(self.B))
        with self.assertRaises(ValueError):
            calibrate_native_arm('fixed_extra_read', dictionary, B_cases=self.B, C_cases=self.C,
                block_manifest=block_manifest(self.B), basis_anchors=1, solver_config=solver_config())


if __name__ == '__main__':
    unittest.main()
