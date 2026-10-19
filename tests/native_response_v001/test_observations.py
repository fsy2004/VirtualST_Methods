"""Essential invented image-only observation contracts; executed by ROOT only."""
import copy

import unittest
import torch

from fixture import BASE_REFERENCE, backbone_factory
from response_fixture import config, make_cases, make_slide
from virtualst.native_response_v001.contracts import NativeImageEncoder
from virtualst.native_response_v001.observations import (
    ObservationState, fit_observation_state, raw_descriptors)


def reference_encoder():
    return NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE, adapt_late=False)


class ObservationTests(unittest.TestCase):
    def test_actual_native_descriptor_layout_and_frozen_reference(self):
        slide = make_slide(); reference = reference_encoder()
        raw, receipt = raw_descriptors(slide, reference)
        with torch.no_grad():
            encoded = reference(slide.image)
            local = encoded.local.to(torch.float64)
            weights = slide.image.native_weights/slide.image.native_weights.sum(1, keepdim=True)
            mean = (local*weights[:, :, None]).sum(1)
            std = (((local-mean[:, None]).square()*weights[:, :, None]).sum(1).clamp_min(0)+1e-12).sqrt()
            expected = torch.cat((mean, std, encoded.context[:, 0].to(torch.float64),
                slide.image.local_views.to(torch.float64).mean((2, 3)),
                slide.image.context_views.to(torch.float64).mean((2, 3)), slide.image.geometry), 1)
        assert raw.dtype == torch.float64 and raw.device.type == 'cpu' and not raw.requires_grad
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)
        assert receipt['costs']['prefix_view_forwards'] == 2*slide.image.n_supports
        assert receipt['costs']['late_view_forwards'] == slide.image.n_supports
        assert raw.shape == (slide.image.n_supports, 3*reference.embedding_dim+8)
        reference.set_adapt_late(True)
        with self.assertRaisesRegex(ValueError, 'all frozen'):
            raw_descriptors(slide, reference)


    def test_population_scale_patient_equal_across_unequal_multiple_cases(self):
        slides = (make_slide('a', 'p1', n=1), make_slide('b', 'p1', n=3, offset=.2),
                  make_slide('c', 'p2', n=2, offset=.6))
        reference = reference_encoder()
        raw = torch.cat([raw_descriptors(slide, reference)[0] for slide in slides])
        weights = torch.tensor([1/8]*4+[1/4]*2, dtype=torch.float64)
        mean = (raw*weights[:, None]).sum(0)
        scale = ((raw-mean).square()*weights[:, None]).sum(0).sqrt().clamp_min(1e-6)
        fitted = fit_observation_state(slides, reference, config=config())
        torch.testing.assert_close(fitted.state_dict()['mean'], mean, rtol=0, atol=0)
        torch.testing.assert_close(fitted.state_dict()['scale'], scale, rtol=0, atol=0)
        assert fitted.metadata()['fit']['patient_supports'] == {'p1': 4, 'p2': 2}


    def test_inventory_frozen_deterministic_and_no_RNA_input(self):
        slides = tuple(case.slide for case in make_cases()[:2]); reference = reference_encoder()
        rng = torch.random.get_rng_state().clone()
        first = fit_observation_state(slides, reference, config=config())
        second = fit_observation_state(tuple(reversed(slides)), reference, config=config())
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert first.identity == second.identity
        new_slide = make_slide('fresh', 'fresh_patient', offset=.7)
        transformed = first.transform(new_slide, reference)
        torch.testing.assert_close(transformed['inventory'].sum(1), torch.ones(3, dtype=torch.float64))
        assert bool((transformed['inventory'] >= 0).all())
        assert transformed['fixed'].shape == (3, config().fixed_channels)
        assert transformed['stain'].shape == (3, 3)
        assert all(not transformed[key].requires_grad for key in ('fixed', 'inventory', 'stain'))
        with self.assertRaises(TypeError):
            first.transform(make_cases()[0], reference)


    def test_observation_restore_owned_state_and_reference_selected_guard(self):
        reference = reference_encoder(); slides = tuple(case.slide for case in make_cases()[:2])
        fitted = fit_observation_state(slides, reference, config=config())
        restored = ObservationState.from_state(fitted.state_dict(), fitted.metadata())
        assert restored.identity == fitted.identity
        copied = fitted.state_dict(); copied['mean'].add_(1)
        assert restored.identity == fitted.identity
        with self.assertRaisesRegex(ValueError, 'hash'):
            ObservationState.from_state(copied, fitted.metadata())
        metadata = copy.deepcopy(fitted.metadata()); metadata['fixed_channels'] += 1
        with self.assertRaises(ValueError):
            ObservationState.from_state(fitted.state_dict(), metadata)
        with torch.no_grad():
            reference.selected_parameters()[0].add_(.01)
        with self.assertRaisesRegex(ValueError, 'binding'):
            fitted.transform(make_slide('fresh2', 'new'), reference)


    def test_inventory_rejects_insufficient_rows_and_descriptor_dimensions(self):
        reference = reference_encoder(); slides = (make_slide(n=1),)
        with self.assertRaisesRegex(ValueError, 'Enough B rows'):
            fit_observation_state(slides, reference, config=config(morphotypes=2))
        with self.assertRaisesRegex(ValueError, 'Enough B rows'):
            fit_observation_state((make_slide(),), reference,
                                  config=config(fixed_channels=3*reference.embedding_dim+9))
