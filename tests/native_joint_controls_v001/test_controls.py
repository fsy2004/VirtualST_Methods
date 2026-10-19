"""Invented control behavior contracts; only ROOT executes after ALLSTOP.

These checks establish computational behavior, not scientific usefulness. ROOT's
test_fit.py independently checks regression full-graph gradients and real fitting.
"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from control_fixture import (BASE_REFERENCE, backbone_factory, make_batch,
    make_cases, cases_three_patients, make_control, make_control_predictor,
    joint_config)
from virtualst.native_joint_controls_v001.contracts import ControlFitConfig
from virtualst.native_joint_controls_v001.controls import (
    ControlDictionary, NativeExplanationPredictor, accumulate_control_gradients,
    compile_control_dictionary, decompose_control_batch, dictionary_state_spec,
    dictionary_identity_from_state, fit_control_dictionary, initialize_fixed_codes,
    predictor_state_spec, predictor_identity_from_state, regression_mean,
)
import virtualst.native_joint_controls_v001.controls as engine
from virtualst.native_joint_operator_v001.basis import BasisState
from virtualst.native_joint_operator_v001.model import canonical_flags_check
from virtualst.native_relation_v002.preprocessing import align_case


def _caches(base, cases):
    return {case.case_id: base.encoder.prefix_cache(case.image) for case in cases}


def _fit_config():
    return ControlFitConfig(seconds=60, warmup_steps=1, joint_steps=1,
        terminal_steps=1, weight_decay=0.)


def _fit_arguments(cases, kind='fixed_extra_read'):
    return dict(cases=cases, kind=kind, backbone_factory=backbone_factory,
        base_reference=BASE_REFERENCE, joint_config=joint_config(), panel_size=4,
        config=_fit_config())


class ControlBehaviorTests(unittest.TestCase):
    def test_native_regression_exact_zero_boundary_derivative(self):
        direct = torch.ones((1, 3), dtype=torch.float64, requires_grad=True)
        z = torch.tensor([[1., 0., 0.]], dtype=torch.float64, requires_grad=True)
        beta = torch.tensor([[-1., 0., 0.], [-2., 0., 0.], [2., 0., 0.]],
            dtype=torch.float64, requires_grad=True)
        mean = regression_mean(SimpleNamespace(z=z), direct, beta)
        torch.testing.assert_close(mean, torch.tensor([[0., 0., 3.]], dtype=torch.float64),
            rtol=0, atol=0)
        mean.sum().backward()
        torch.testing.assert_close(direct.grad, torch.tensor([[0., 0., 1.]], dtype=torch.float64),
            rtol=0, atol=0)
        torch.testing.assert_close(beta.grad, torch.tensor([[0., 0., 0.], [0., 0., 0.],
            [1., 0., 0.]], dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(z.grad, torch.tensor([[2., 0., 0.]], dtype=torch.float64),
            rtol=0, atol=0)

    def test_dictionary_has_own_kind_state_axis_and_owned_accessors(self):
        for kind in ('joint_regression', 'fixed_extra_read'):
            with self.subTest(kind=kind):
                dictionary = make_control(kind)
                base = dictionary.base_model
                self.assertIsNone(base._compiled_state)
                self.assertEqual(dictionary.operator_ids, (kind,))
                self.assertNotEqual(dictionary.operator_ids, dictionary.training_patient_ids)
                self.assertEqual(dictionary.provenance['fitting_population'],
                    'B' if kind == 'joint_regression' else 'F')
                name = 'beta' if kind == 'joint_regression' else 'fixed_codes'
                architecture = dictionary.architecture()
                self.assertEqual(set(dictionary_state_spec(architecture)), {name})
                dimension = base.config.dimension if kind == 'joint_regression' else base.config.code_width
                self.assertEqual(dictionary_state_spec(architecture)[name],
                    dict(shape=[len(base.gene_ids), dimension], dtype='float64'))
                self.assertEqual(dictionary_identity_from_state(architecture, dictionary.payload),
                    dictionary.identity)
                original = dictionary.payload
                external = getattr(dictionary, name)
                external.fill(127.)
                np.testing.assert_array_equal(dictionary.payload, original)
                provenance = dictionary.provenance
                provenance['training_patient_ids'].append('foreign')
                self.assertNotIn('foreign', dictionary.provenance['training_patient_ids'])
                bad = dictionary.architecture()
                bad['operator_ids'] = list(dictionary.training_patient_ids)
                with self.assertRaises(ValueError): dictionary_state_spec(bad)
                with self.assertRaises(ValueError):
                    dictionary_identity_from_state(architecture, original + 1.)

    def test_dictionary_guards_uncompiled_exact_base_flags_and_version(self):
        dictionary = make_control('fixed_extra_read')
        base = dictionary.base_model
        with self.assertRaises(TypeError):
            ControlDictionary(object(), kind=dictionary.kind,
                fixed_codes=dictionary.fixed_codes, provenance=dictionary.provenance)
        base._compiled_state = object()
        with self.assertRaisesRegex(ValueError, 'UNCOMPILED'): dictionary._check()
        base._compiled_state = None
        base.context_probe.bias.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, 'flags'): dictionary._check()
        base.context_probe.bias.requires_grad_(True)
        dictionary._check()
        copied = dictionary.copy()
        with self.assertRaises(ValueError): copied._payload.flat[0] += 1.
        tampered = copied.payload
        tampered.flat[0] += 1.
        tampered.flags.writeable = False
        copied._payload = tampered
        with self.assertRaises(ValueError): copied._check()
        dictionary._check()
        with torch.no_grad(): base.context_probe.bias.add_(.1)
        with self.assertRaisesRegex(ValueError, 'Stale'): dictionary._check()

    def test_regression_decomposition_encodes_once_and_keeps_complete_gene_axis(self):
        dictionary = make_control()
        base = dictionary.base_model
        image = make_batch('new_regression', 'new_patient', offset=.19)
        payloads = np.stack((dictionary.beta, dictionary.beta * .5,
            np.zeros_like(dictionary.beta)))
        with patch.object(base, 'encode', wraps=base.encode) as encode, \
                patch.object(base, 'codes_from_beta', side_effect=AssertionError('no Phi')), \
                patch.object(base, 'means_from_codes', side_effect=AssertionError('native response only')):
            direct, branches, z, costs = decompose_control_batch(dictionary, image, payloads)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(direct.shape, (image.n_supports, len(dictionary.gene_ids)))
        self.assertEqual(branches.shape, (3, 1, image.n_supports, len(dictionary.gene_ids)))
        self.assertEqual(z.shape, (image.n_supports, base.config.dimension))
        for scenario in range(3):
            expected = torch.relu(torch.from_numpy(direct) +
                torch.from_numpy(z) @ torch.from_numpy(payloads[scenario]).T).numpy()
            np.testing.assert_array_equal(branches[scenario, 0], expected)
        self.assertEqual(costs['regression_matrix_products'], 2)
        self.assertEqual(costs['conditional_reads'], 0)
        self.assertEqual(costs['null_reads'], 0)
        self.assertEqual(costs['skipped_conditional_branches'], 1)
        self.assertIsNone(base._compiled_state)

    def test_public_predictor_h_only_rejects_wrong_recipe_axes_and_finite_values(self):
        predictor = make_control_predictor('fixed_extra_read')
        image = make_batch('lawful_H', 'new_patient', offset=.21)
        with self.assertRaises(TypeError): predictor.predict_mean(make_cases()[0])
        with self.assertRaises(TypeError): predictor.predict_mean(np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            predictor.predict_mean(replace(image, input_recipe_id=image.input_recipe_id + '_different'))
        # Reverse both values and feature names to remain a valid H object; the
        # fitted model must still reject the changed ordered geometry contract.
        reverse = torch.arange(len(image.geometry_feature_names) - 1, -1, -1)
        with self.assertRaises(ValueError):
            predictor.predict_mean(replace(image,
                geometry=image.geometry.index_select(1, reverse),
                geometry_feature_names=tuple(reversed(image.geometry_feature_names))))
        bad = make_batch('bad_H', 'new_patient', offset=.21)
        bad.local_views[0, 0, 0, 0] = float('nan')
        with self.assertRaises(ValueError): predictor.predict_mean(bad)
        with self.assertRaises(ValueError): predictor.predict_mean(image, gene_ids=('unknown_gene',))

    def test_predictor_exact_full_branch_zero_direct_and_subset_recipe(self):
        fixed = make_control_predictor('fixed_extra_read')
        image = make_batch('mixture_H', 'new_patient', offset=.23)
        base = fixed.dictionary.base_model
        with patch.object(base, 'forward', side_effect=AssertionError('no compiled forward')), \
                patch.object(base, 'predict_mean', side_effect=AssertionError('no compiled prediction')):
            mean = fixed.predict_mean(image)
            _, branches, _, _ = fixed.dictionary.predict_parts(image)
        np.testing.assert_array_equal(mean.numpy(), branches[0])
        self.assertEqual(mean.dtype, torch.float64)
        self.assertEqual(mean.device.type, 'cpu')
        subset = tuple(reversed(fixed.gene_ids[:2]))
        indices = [fixed.gene_ids.index(gene) for gene in subset]
        torch.testing.assert_close(fixed.predict_mean(image, gene_ids=subset), mean[:, indices], rtol=0, atol=0)
        regression = make_control_predictor()
        provenance = regression.provenance
        provenance['mode'] = 'DIRECT_NO_CALIBRATION_MODE'
        zero = NativeExplanationPredictor(regression.dictionary, regression.basis,
            np.zeros_like(regression.coefficients), provenance=provenance)
        expected, _, _, _ = zero.dictionary.predict_parts(image)
        np.testing.assert_array_equal(zero.predict_mean(image).numpy(), expected)
        self.assertEqual(zero.costs['last_prediction']['regression_matrix_products'], 0)
        self.assertEqual(zero.costs['last_prediction']['skipped_conditional_branches'], 1)

    def test_predictor_own_spec_identity_copies_and_exact_P10(self):
        predictor = make_control_predictor('fixed_extra_read')
        architecture = predictor.architecture()
        spec = predictor_state_spec(architecture)
        self.assertEqual(set(spec), {'coefficients', 'basis.mean', 'basis.scale', 'basis.anchors'})
        self.assertEqual(spec['coefficients']['shape'], [1, 1, len(predictor.gene_ids)])
        self.assertEqual(predictor_identity_from_state(architecture, predictor.basis,
            predictor.coefficients), predictor.prediction_identity())
        coefficients = predictor.coefficients
        coefficients.fill(0.)
        self.assertTrue(bool((predictor.coefficients == 1.).all()))
        basis = predictor.basis
        tampered_mean = basis.mean
        tampered_mean.fill(2.)
        tampered_mean.flags.writeable = False
        basis._mean = tampered_mean
        with self.assertRaises(ValueError): basis.validate()
        self.assertTrue(bool((predictor.basis.mean == 0.).all()))
        missing = predictor.provenance
        missing.pop('panel_B_patient_ids')
        with self.assertRaisesRegex(ValueError, 'P10'):
            NativeExplanationPredictor(predictor.dictionary, predictor.basis,
                predictor.coefficients, provenance=missing)
        wrong = predictor.provenance
        wrong['B_case_ids'] = wrong['F_case_ids']
        with self.assertRaisesRegex(ValueError, 'panel-B'):
            NativeExplanationPredictor(predictor.dictionary, predictor.basis,
                predictor.coefficients, provenance=wrong)
        with self.assertRaises(ValueError):
            NativeExplanationPredictor(predictor.dictionary, predictor.basis,
                np.zeros_like(predictor.coefficients), provenance=predictor.provenance)

    def test_fixed_rejects_reduced_K1_nonconstant_basis(self):
        predictor = make_control_predictor('fixed_extra_read')
        basis = predictor.basis
        metadata = basis.metadata
        metadata['requested_anchors'] = 2
        image = metadata['B_images'][0]
        metadata['selected_anchor_ids'] = [dict(patient_id=image['patient_id'],
            case_id=image['case_id'], support_id=image['support_ids'][0])]
        reduced = BasisState(basis.mean + .25, basis.scale * 2.,
            basis.anchors + .5, metadata)
        with self.assertRaisesRegex(ValueError, 'K1'):
            NativeExplanationPredictor(predictor.dictionary, reduced,
                predictor.coefficients, provenance=predictor.provenance)

    def test_independent_private_fanin_code_is_live_outer_parameter(self):
        dictionary = make_control('fixed_extra_read')
        base = dictionary.base_model
        names = tuple(base.named_parameters())
        before = base.prediction_identity()
        rng = torch.random.get_rng_state().clone()
        first, second = initialize_fixed_codes(base), initialize_fixed_codes(base)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first, second))
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertTrue(first.is_leaf and first.requires_grad)
        self.assertEqual(first.shape, (len(base.gene_ids), base.config.code_width))
        self.assertGreater(float(first.detach().square().sum()), 0.)
        self.assertLessEqual(float(first.detach().abs().max()), 1 / math.sqrt(base.config.code_width))
        self.assertNotIn(id(first), {id(parameter) for parameter in base.parameters()})
        self.assertEqual(tuple(name for name, _ in names), tuple(name for name, _ in base.named_parameters()))
        self.assertEqual(base.prediction_identity(), before)

    def test_fixed_dense_live_code_gradient_matches_streamed_and_has_zero_operator_work(self):
        cases = tuple(sorted(cases_three_patients(), key=lambda case: (case.patient_id, case.case_id)))
        dictionary = make_control('fixed_extra_read', cases)
        base = dictionary.base_model
        fixed = initialize_fixed_codes(base)
        aligned = {case.case_id: align_case(case, base.preprocessing) for case in cases}
        patients = tuple(sorted({case.patient_id for case in cases}))
        denominators = {patient: sum(int(aligned[case.case_id][1].sum())
            for case in cases if case.patient_id == patient) for patient in patients}
        expected = fixed.new_zeros(())
        for case in cases:
            encoded = base.encode(case.image)
            mean, direct = base.means_from_codes(encoded, fixed.unsqueeze(0))
            y, observed = aligned[case.case_id]
            expected = expected + ((mean[observed] - y[observed]).square().sum()
                + .3 * (direct[observed] - y[observed]).square().sum()) / (
                    len(patients) * denominators[case.patient_id] * base.global_scale_squared)
        expected.backward()
        expected_value = float(expected.detach())
        expected_fixed = fixed.grad.clone()
        expected_gradients = {name: None if parameter.grad is None else parameter.grad.clone()
            for name, parameter in base.named_parameters()}
        base.zero_grad(set_to_none=True)
        fixed.grad = None
        costs = {}
        with patch.object(engine, 'compile_contrast_moments', side_effect=AssertionError('no moments')), \
                patch.object(engine, 'solve_joint', side_effect=AssertionError('no solve')), \
                patch.object(engine, 'joint_adjoint', side_effect=AssertionError('no adjoint')), \
                patch.object(engine, 'reference_vjp', side_effect=AssertionError('no reference')), \
                patch.object(base, 'codes_from_beta', side_effect=AssertionError('no Phi')):
            actual = accumulate_control_gradients(base, cases, base.preprocessing,
                _caches(base, cases), kind='fixed_extra_read', fixed_codes=fixed,
                direct_weight=.3, costs=costs)
            self.assertAlmostEqual(actual['objective'], expected_value, places=11)
            self.assertFalse(actual['reference_pass'])
            self.assertEqual(actual['denominators'], denominators)
            self.assertEqual(actual['extra_free_code_active_parameters'], fixed.numel())
            torch.testing.assert_close(fixed.grad, expected_fixed, rtol=3e-6, atol=3e-9)
            self.assertGreater(float(fixed.grad.abs().sum()), 0.)
            for name, parameter in base.named_parameters():
                gradient = expected_gradients[name]
                if gradient is None:
                    self.assertTrue(parameter.grad is None or not bool(parameter.grad.any()), name)
                else:
                    self.assertIsNotNone(parameter.grad, name)
                    torch.testing.assert_close(parameter.grad, gradient, rtol=3e-6, atol=3e-9, msg=name)
            initial = fixed.detach().clone()
            torch.optim.SGD((fixed,), lr=.01).step()
            self.assertFalse(torch.equal(initial, fixed))
            final = compile_control_dictionary(base, cases, kind='fixed_extra_read', fixed_codes=fixed)
        np.testing.assert_array_equal(final.fixed_codes, fixed.detach().numpy())
        self.assertEqual(costs['live_free_code_case_reads'], len(cases))
        for name in ('moments_calls_attempted', 'solve_calls_attempted', 'adjoint_calls_attempted',
                'reference_calls_attempted', 'episode_joint_solves', 'complete_reference_vjps'):
            self.assertEqual(costs.get(name, 0), 0, name)

    def test_fixed_rejects_detached_wrong_shape_nonfinite_or_base_owned_codes(self):
        cases = make_cases()
        base = make_control('fixed_extra_read', cases).base_model
        caches = _caches(base, cases)
        fixed = initialize_fixed_codes(base)
        wrong = torch.nn.Parameter(torch.ones((len(base.gene_ids), base.config.code_width + 1), dtype=torch.float64))
        nonfinite = initialize_fixed_codes(base)
        with torch.no_grad(): nonfinite[0, 0] = float('nan')
        for invalid in (fixed.detach(), wrong, nonfinite, base.gene_embedding.weight):
            with self.subTest(shape=tuple(invalid.shape)), self.assertRaises(ValueError):
                accumulate_control_gradients(base, cases, base.preprocessing, caches,
                    kind='fixed_extra_read', fixed_codes=invalid)
        fixed.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, 'live'):
            accumulate_control_gradients(base, cases, base.preprocessing, caches,
                kind='fixed_extra_read', fixed_codes=fixed)

    def test_warmup_freezes_both_probes_image_and_extra_code_without_operator_work(self):
        cases = make_cases()
        base = make_control('fixed_extra_read', cases).base_model
        fixed = initialize_fixed_codes(base)
        base.set_image_adaptation(False)
        base.set_relation_learning(False)
        fixed.requires_grad_(False)
        costs = {}
        with patch.object(engine, 'compile_contrast_moments', side_effect=AssertionError('no moments')), \
                patch.object(base, 'means_from_codes', side_effect=AssertionError('direct warmup')):
            actual = accumulate_control_gradients(base, cases, base.preprocessing,
                _caches(base, cases), kind='fixed_extra_read', fixed_codes=fixed,
                warmup=True, costs=costs)
        self.assertFalse(actual['reference_pass'])
        self.assertIsNone(fixed.grad)
        self.assertEqual(costs.get('live_free_code_case_reads', 0), 0)
        self.assertTrue(all(parameter.grad is None for parameter in base.image_parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in base.probe_output.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in base.context_probe.parameters()))
        self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
            for parameter in base.direct_adapter.parameters()))

    def test_interrupted_regression_primitive_work_is_retained(self):
        cases = make_cases()
        base = make_control(cases=cases).base_model
        caches = _caches(base, cases)
        for name, prefix in (('compile_contrast_moments', 'moments_'), ('solve_joint', 'solve_'),
                ('joint_adjoint', 'adjoint_'), ('reference_vjp', 'reference_')):
            with self.subTest(stage=name):
                base.zero_grad(set_to_none=True)
                costs = {}
                error = FloatingPointError('injected completed partial kernel work')
                error.costs = dict(partial_units=2)
                with patch.object(engine, name, side_effect=error), self.assertRaises(FloatingPointError):
                    accumulate_control_gradients(base, cases, base.preprocessing, caches,
                        kind='joint_regression', costs=costs)
                self.assertEqual(costs[prefix + 'calls_attempted'], 1)
                self.assertEqual(costs[prefix + 'calls_failed'], 1)
                self.assertEqual(costs[prefix + 'interrupted_partial_units'], 2)

    def test_public_fit_rejects_noninteger_labels_and_low_patient_regression_before_factory(self):
        cases = make_cases()
        one_patient = tuple(case for case in cases if case.patient_id == cases[0].patient_id)
        with patch.object(engine, 'NativeImageEncoder', side_effect=AssertionError('must reject before model')):
            arguments = _fit_arguments(cases)
            arguments['joint_config'] = replace(joint_config(), mode='readout')
            with self.assertRaisesRegex(ValueError, 'query'):
                fit_control_dictionary(**arguments)
            with self.assertRaisesRegex(ValueError, 'patients'):
                fit_control_dictionary(**_fit_arguments(one_patient, 'joint_regression'))
            values = cases[0].counts.clone()
            values[cases[0].observed] += .5
            fractional = (replace(cases[0], counts=values),) + tuple(cases[1:])
            with self.assertRaisesRegex(ValueError, 'integer'):
                fit_control_dictionary(**_fit_arguments(fractional))

    def test_fit_uses_final_learned_outer_code_warmup_flags_and_capacity_receipt(self):
        cases = make_cases()
        one_patient = tuple(case for case in cases if case.patient_id == cases[0].patient_id)
        original_initialize = engine.initialize_fixed_codes
        saved = {}
        phases = []
        def initialize(base):
            value = original_initialize(base)
            saved['initial'] = value.detach().clone()
            return value
        def gradient(base, actual_cases, preprocessing, caches, **kwargs):
            fixed = kwargs['fixed_codes']
            warmup = kwargs['warmup']
            phases.append(warmup)
            self.assertEqual(fixed.requires_grad, not warmup)
            self.assertTrue(all(parameter.requires_grad == (not warmup)
                for parameter in base.context_probe.parameters()))
            self.assertTrue(all(parameter.requires_grad == (not warmup)
                for parameter in base.probe_output.parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in base.direct_adapter.parameters()))
            self.assertTrue(all(parameter.requires_grad == (not warmup)
                for parameter in base.image_parameters()))
            if not warmup: fixed.grad = torch.ones_like(fixed)
            return dict(objective=1., denominators={one_patient[0].patient_id: 1},
                fixed_code_gradient_norm=None if warmup else float(fixed.grad.norm()))
        with patch.object(engine, 'initialize_fixed_codes', side_effect=initialize), \
                patch.object(engine, 'accumulate_control_gradients', side_effect=gradient), \
                patch.object(engine, 'compile_contrast_moments', side_effect=AssertionError('no moments')), \
                patch.object(engine, 'solve_joint', side_effect=AssertionError('no solve')):
            result = fit_control_dictionary(**_fit_arguments(one_patient))
        self.assertTrue(result.report['complete_predictor'], result.report)
        self.assertEqual(phases, [True, False, False])
        self.assertEqual(result.report['costs']['committed_steps'], 3)
        self.assertEqual(result.report['costs']['optimizer_attempts'], 3)
        self.assertFalse(torch.equal(saved['initial'], result.checkpoint.fixed_codes))
        np.testing.assert_array_equal(result.model.fixed_codes, result.checkpoint.fixed_codes.detach().numpy())
        self.assertEqual(result.report['extra_free_code_active_parameters'], result.checkpoint.fixed_codes.numel())
        self.assertFalse(result.report['equal_active_capacity_claim'])
        self.assertIsNone(result.model.base_model._compiled_state)
        canonical_flags_check(result.model.base_model)

    def test_failed_optimizer_proposal_rolls_back_code_and_returns_honest_current_state(self):
        cases = make_cases()
        one_patient = tuple(case for case in cases if case.patient_id == cases[0].patient_id)
        original_initialize = engine.initialize_fixed_codes
        original_step = torch.optim.AdamW.step
        saved = {}
        def initialize(base):
            value = original_initialize(base)
            saved['initial'] = value.detach().clone()
            return value
        def gradient(base, actual_cases, preprocessing, caches, **kwargs):
            fixed = kwargs['fixed_codes']
            fixed.grad = torch.ones_like(fixed)
            return dict(objective=1., denominators={one_patient[0].patient_id: 1},
                fixed_code_gradient_norm=float(fixed.grad.norm()))
        def fail_after_step(optimizer, *args, **kwargs):
            original_step(optimizer, *args, **kwargs)
            raise RuntimeError('injected after actual proposal')
        with patch.object(engine, 'initialize_fixed_codes', side_effect=initialize), \
                patch.object(engine, '_schedule', return_value=iter((('joint', 0, 0.),))), \
                patch.object(engine, 'accumulate_control_gradients', side_effect=gradient), \
                patch.object(torch.optim.AdamW, 'step', fail_after_step):
            result = fit_control_dictionary(**_fit_arguments(one_patient))
        self.assertEqual(result.report['status'], 'ERROR_REJECTED')
        self.assertTrue(result.report['complete_predictor'])
        self.assertEqual(result.report['costs']['optimizer_executed'], 1)
        self.assertEqual(result.report['costs']['optimizer_returned'], 0)
        self.assertEqual(result.report['costs']['committed_steps'], 0)
        self.assertEqual(result.report['costs']['rejected_steps'], 1)
        self.assertEqual(result.checkpoint.optimizer.state_dict()['state'], {})
        torch.testing.assert_close(result.checkpoint.fixed_codes, saved['initial'], rtol=0, atol=0)
        np.testing.assert_array_equal(result.model.fixed_codes, saved['initial'].numpy())
        canonical_flags_check(result.model.base_model)


if __name__ == '__main__':
    unittest.main()
