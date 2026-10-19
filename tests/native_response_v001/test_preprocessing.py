"""Essential masked native preparation/state contracts; source only until ALLSTOP."""
import copy
import math

import unittest
import torch

from response_fixture import config, make_cases, make_preparation, make_slide
from virtualst.native_response_v001.contracts import ResponseTrainingCase, tensor_identity
from virtualst.native_response_v001.preprocessing import (
    ResponsePreparation, align_case, fit_preparation)


class PreparationTests(unittest.TestCase):
    def test_native_panel_scalar_scale_and_fixed_numerical_coordinates(self):
        cases = make_cases()[:2]; _, prep = make_preparation(cases)
        assert prep.gene_ids == ('g3', 'g2', 'g1', 'g0')
        assert prep.c_B.shape == () and prep.c_B.dtype == torch.float64 and float(prep.c_B) >= 1
        torch.testing.assert_close(prep.V.T@prep.V, torch.eye(2, dtype=torch.float64), atol=1e-10, rtol=1e-10)
        second = 0.
        numerator = torch.zeros(4, dtype=torch.float64); denominator = numerator.clone()
        for case in cases:
            y, mask = align_case(case, prep); number = int(mask.sum())
            safe = torch.where(mask, y, torch.zeros_like(y))
            second += float(safe.square().sum())/number/len(cases)
            numerator += safe.sum(0)/number; denominator += mask.sum(0)/number
        assert math.isclose(float(prep.c_B), math.sqrt(max(1., second)), rel_tol=1e-14)
        torch.testing.assert_close(prep.initial_means, numerator/denominator)
        axes = prep.metadata()['axes']
        assert axes['steps'] == 2 and len(axes['objectives']) == 2
        assert axes['interpretation'] == 'fixed_saved_numerical_coordinates_not_identified_biological_programs'


    def test_alignment_extra_reordered_missing_and_observed_zero(self):
        _, prep = make_preparation()
        counts = torch.tensor([[99., 0., 4.], [99., float('nan'), 2.], [99., 3., 0.]], dtype=torch.float64)
        case = ResponseTrainingCase(make_slide('align', 'new'), ('extra', 'g3', 'g1'), counts, ~torch.isnan(counts))
        aligned, mask = align_case(case, prep)
        for gene in ('g0', 'g2'):
            column = prep.gene_ids.index(gene)
            assert bool(torch.isnan(aligned[:, column]).all()) and not bool(mask[:, column].any())
        g3 = prep.gene_ids.index('g3'); g1 = prep.gene_ids.index('g1')
        assert mask[0, g3] and float(aligned[0, g3]) == 0
        assert not mask[1, g3] and torch.isnan(aligned[1, g3])
        assert mask[2, g1] and float(aligned[2, g1]) == 0
        aligned[0, g3] = 80
        assert float(case.counts[0, 1]) == 0


    def test_patient_denominator_spans_all_cases_with_unequal_supports(self):
        first = ResponseTrainingCase(make_slide('a', 'p1', n=1), ('x', 'y'),
            torch.tensor([[0., 4.]], dtype=torch.float64), torch.ones((1, 2), dtype=torch.bool))
        second = ResponseTrainingCase(make_slide('b', 'p1', n=3), ('y', 'x'),
            torch.tensor([[2., 1.], [float('nan'), 3.], [0., 2.]], dtype=torch.float64),
            torch.tensor([[True, True], [False, True], [True, True]]))
        third = ResponseTrainingCase(make_slide('c', 'p2', n=2), ('x', 'y'),
            torch.tensor([[8., 0.], [2., 2.]], dtype=torch.float64), torch.ones((2, 2), dtype=torch.bool))
        from fixture import BASE_REFERENCE, backbone_factory
        from virtualst.native_response_v001.contracts import NativeImageEncoder
        reference = NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE, adapt_late=False)
        prep = fit_preparation((first, second, third), reference, config=config(), panel_size=2)
        stats = prep.metadata()['axes']['patient_statistics']
        assert stats[0]['case_ids'] == ['a', 'b'] and stats[0]['supports'] == 4 and stats[0]['observed_entries'] == 7
        assert stats[1]['supports'] == 2 and stats[1]['observed_entries'] == 4
        assert prep.metadata()['axes']['costs']['row_ridge_solves'] == config().axis_steps*6
        num = torch.zeros(2, dtype=torch.float64); den = num.clone()
        for patient_cases in ((first, second), (third,)):
            aligned = [align_case(case, prep) for case in patient_cases]
            y = torch.cat([item[0] for item in aligned]); mask = torch.cat([item[1] for item in aligned])
            nobs = int(mask.sum()); num += torch.where(mask, y, torch.zeros_like(y)).sum(0)/nobs
            den += mask.sum(0)/nobs
        torch.testing.assert_close(prep.initial_means, num/den)


    def test_common_panel_uses_original_gene_set_and_retains_full_ancestors(self):
        cases = make_cases(); reference, base = make_preparation(cases[:2])
        prep = fit_preparation(cases, reference, config=config(), panel_size=2, panel_gene_ids=('g0', 'g1'))
        assert set(prep.gene_ids) == {'g0', 'g1'}
        metadata = prep.metadata()
        assert metadata['panel_restriction']['kind'] == 'explicit_common_panel_gene_set'
        assert metadata['original_inputs'][0]['gene_ids'] == ['g0', 'g1', 'g2', 'g3']
        assert metadata['original_inputs'][0]['counts'] == tensor_identity(cases[0].counts)
        assert len(base.gene_ids) == 4
        with self.assertRaisesRegex(ValueError, 'observed in every'):
            fit_preparation(cases, reference, config=config(), panel_size=2, panel_gene_ids=('g0', 'not_available'))


    def test_preparation_restores_exact_owned_flat_prediction_state(self):
        _, prep = make_preparation(); state = prep.state_dict(); metadata = prep.metadata()
        restored = ResponsePreparation.from_state(state, metadata)
        assert restored.identity == prep.identity
        assert all(value.device.type == 'cpu' and not value.requires_grad for value in state.values())
        assert all(not any(word in key.lower() for word in ('counts', 'teacher', 'rgb', 'latent')) for key in state)
        state['V'].zero_(); metadata['gene_ids'].reverse()
        assert restored.identity == prep.identity
        returned = restored.V; returned.zero_()
        assert bool((restored.V != 0).any())
        selected = restored.reference_selected
        for value in selected.values(): value.zero_()
        assert restored.identity == prep.identity


    def test_preparation_pre_factory_rejects_state_domain_and_binding_damage(self):
        for damage in ('extra', 'shape', 'dtype', 'hash', 'config', 'selected'):
            with self.subTest(damage=damage):
                _, prep = make_preparation(); state = prep.state_dict(); metadata = copy.deepcopy(prep.metadata())
                if damage == 'extra': state['unexpected'] = torch.tensor(0.)
                if damage == 'shape': state['c_B'] = state['c_B'].reshape(1)
                if damage == 'dtype': state['V'] = state['V'].float()
                if damage == 'hash': metadata['tensor_specs']['V']['sha256'] = '0'*64
                if damage == 'config': metadata['config']['seed'] += 1
                if damage == 'selected':
                    key = next(name for name in state if name.startswith('reference_selected.'))
                    state[key] = state[key]+.01
                with self.assertRaises((ValueError, TypeError)):
                    ResponsePreparation.from_state(state, metadata)


    def test_empty_selected_patient_fails_and_zero_counts_are_legal(self):
        cases = make_cases()[:2]; reference, _ = make_preparation(cases)
        zero = torch.zeros((3, 4), dtype=torch.float64)
        zero_case = ResponseTrainingCase(make_slide('zero', 'z'), ('g0', 'g1', 'g2', 'g3'), zero, torch.ones_like(zero, dtype=torch.bool))
        fitted = fit_preparation((zero_case,), reference, config=config(), panel_size=4)
        assert float(fitted.c_B) == 1 and bool((fitted.initial_means == 0).all())
        missing = torch.full((3, 4), float('nan'), dtype=torch.float64)
        empty = ResponseTrainingCase(make_slide('empty', 'e'), ('g0', 'g1', 'g2', 'g3'), missing, torch.zeros_like(missing, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, 'observed in every'):
            fit_preparation((zero_case, empty), reference, config=config(), panel_size=4)
