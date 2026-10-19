"""Behavior contracts on invented RGB; ROOT alone executes after source ALLSTOP."""
import unittest

import torch

from response_fixture import (BASE_REFERENCE,backbone_factory,config,make_cases,
    make_model,make_preparation,make_slide)
from virtualst.native_response_v001.contracts import NativeImageEncoder
from virtualst.native_response_v001.model import NativeResponseModel


class NativeResponseModelTests(unittest.TestCase):
    def test_distinct_reference_is_required_and_parameter_alias_is_rejected(self):
        reference,preparation=make_preparation()
        with self.assertRaises((TypeError,ValueError)):
            NativeResponseModel(reference,reference,preparation,config=config())
        adaptive=NativeImageEncoder(reference.backbone,base_reference=BASE_REFERENCE,adapt_late=True)
        with self.assertRaises(ValueError):
            NativeResponseModel(adaptive,reference,preparation,config=config())

    def test_fixed_inventory_does_not_follow_adaptive_reader_and_A_uses_only_fixed_context(self):
        model=make_model();slide=make_slide(offset=.07)
        before=model.response_parts(slide)
        reference_identity=model.reference_encoder.selected_identity()
        with torch.no_grad():
            model.encoder.selected_parameters()[0].add_(.03)
            model.reader_output.weight.add_(.07)
        after=model.response_parts(slide)
        self.assertTrue(torch.equal(before['inventory'],after['inventory']))
        self.assertTrue(torch.equal(before['self_blocks'],after['self_blocks']))
        self.assertTrue(torch.equal(before['edge_blocks'],after['edge_blocks']))
        self.assertFalse(torch.equal(before['response'],after['response']))
        self.assertEqual(reference_identity,model.reference_encoder.selected_identity())

    def test_response_parts_dtype_device_shapes_and_inverse_gradients(self):
        model=make_model();slide=make_slide(offset=.09)
        details=model(slide,return_details=True)
        parts=details['parts']
        self.assertEqual(set(parts),{'direct','response','inventory','graph','self_blocks',
            'edge_blocks','omega','nuisance','lambda_','gamma','features'})
        self.assertTrue(details['solver_report']['complete'])
        self.assertEqual(parts['response'].shape,(3,5))
        self.assertEqual(parts['self_blocks'].shape,(3,5,2))
        self.assertEqual(parts['nuisance'].shape,(3,5,8))
        self.assertTrue(all(p.dtype==torch.float32 for p in model.encoder.parameters()))
        self.assertTrue(all(p.dtype==torch.float64 for name,p in model.named_parameters()
            if not name.startswith(('encoder.','reference_encoder.'))))
        details['mean'].square().mean().backward()
        for name,p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(bool(torch.isfinite(p.grad).all()),name)
            elif name.startswith('reference_encoder.'):
                self.assertIsNone(p.grad,name)
        self.assertEqual(model.architecture()['active_parameter_counts']['active'],
            sum(p.numel() for p in model.parameters() if p.requires_grad))

    def test_independent_direct_and_eco_modes_have_all_active_gradients(self):
        slide=make_slide(offset=.05)
        direct=make_model('direct');eco=make_model('eco')
        self.assertFalse({id(p) for p in direct.parameters()}&{id(p) for p in eco.parameters()})
        for model in (direct,eco):
            details=model(slide,return_details=True)
            self.assertIsNone(details['solver_report'])
            self.assertEqual(details['effective_branch'],model.config.mode)
            details['mean'].sum().backward()
            for name,p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad,name)
                    self.assertTrue(bool(torch.isfinite(p.grad).all()),name)
            self.assertEqual(model.architecture()['active_parameter_counts']['active'],
                sum(p.numel() for p in model.parameters() if p.requires_grad))

    def test_full_context_precedes_support_and_gene_subsets(self):
        model=make_model();slide=make_slide(offset=.13)
        full=model.predict_mean(slide)
        subset=model.predict_mean(slide,support_ids=('s2','s0'),gene_ids=(model.gene_ids[2],model.gene_ids[0]))
        expected=full[[2,0]][:,[2,0]]
        self.assertTrue(torch.equal(subset,expected))
        self.assertEqual(subset.dtype,torch.float64)
        self.assertEqual(subset.device.type,'cpu')
        subset.zero_()
        self.assertTrue(torch.equal(model.predict_mean(slide),full))

    def test_scalar_alpha_zero_keeps_direct_with_complete_inverse_report(self):
        model=make_model();slide=make_slide(offset=.04)
        with torch.no_grad():model.alpha.fill_(0.)
        details=model(slide,return_details=True)
        self.assertTrue(details['solver_report']['complete'])
        self.assertTrue(torch.equal(details['mean'],details['direct']))
        self.assertEqual(model.alpha.ndim,0)

    def test_cache_ephemeral_parts_cannot_mutate_private_frozen_context(self):
        model=make_model();slide=make_slide(offset=.17)
        before=model.predict_mean(slide)
        parts=model.response_parts(slide)
        parts['inventory'].zero_();parts['graph']['kernels'].zero_()
        self.assertTrue(torch.equal(before,model.predict_mean(slide)))
        model.clear_caches()
        self.assertEqual(model._frozen_cache,{})
        self.assertTrue(torch.equal(before,model.predict_mean(slide)))

    def test_rng_and_canonical_flags_and_separate_supervision_boundary(self):
        reference,preparation=make_preparation()
        encoder=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=True)
        before=torch.get_rng_state().clone()
        model=NativeResponseModel(encoder,reference,preparation,config=config())
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        with self.assertRaises(TypeError):model(make_cases()[0])
        model.direct_output.weight.requires_grad_(False)
        with self.assertRaises(ValueError):model.architecture()

    def test_reference_selected_mutation_is_detected_even_when_frozen(self):
        model=make_model()
        with torch.no_grad():model.reference_encoder.selected_parameters()[0].add_(1e-3)
        with self.assertRaises(ValueError):model.predict_mean(make_slide())


if __name__=='__main__':unittest.main()
