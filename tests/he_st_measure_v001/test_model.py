"""Unfit raw-pixel family checks; no optimizer, fitted model or scientific data."""

import unittest

import numpy as np
import torch

from virtualst.he_st_measure_v001.model import MeasureModel, TinyRawImageEncoder, state_shapes
from virtualst.he_st_measure_v001.operator import SupportOperator


PRIMITIVE_COUNTS = {"measure_model_initializations": 0, "direct_encoder_initializations": 0,
                    "profile_initializer_writes": 0, "amplitude_initializer_writes": 0,
                    "profile_initializer_rejected_calls": 0, "rejected_model_initializations": 0,
                    "state_initialization_copies": 0, "optimizer_calls": 0, "learning_updates": 0}


def new_model(**kwargs):
    PRIMITIVE_COUNTS["measure_model_initializations"] += 1
    return MeasureModel(**kwargs)


def pattern_pixels():
    horizontal = np.array([[0.0, 0.0], [1.0, 1.0]])
    vertical = horizontal.T
    return torch.tensor(np.stack([np.tile(x, (3, 1, 1)) for x in (horizontal, vertical, horizontal)]), dtype=torch.float64)


class ModelTests(unittest.TestCase):
    def test_seed_private_repeatable_and_small_capacity(self):
        before = torch.random.get_rng_state().clone()
        first, second = new_model(), new_model()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in first.parameters()), 345)
        self.assertEqual(sum(p.numel() for p in first.neural_parameters()), 339)
        self.assertTrue(all(p.dtype == torch.float64 and p.device.type == "cpu" for p in first.parameters()))
        for name, tensor in first.state_dict().items():
            self.assertTrue(torch.equal(tensor, second.state_dict()[name]))
        self.assertEqual({name: tuple(value.shape) for name, value in first.state_dict().items()}, state_shapes(first.architecture))
        self.assertNotIn(id(first.profile_logits), {id(p) for p in first.neural_parameters()})

    def test_encoder_pixels_and_trainable_weights_receive_gradient(self):
        PRIMITIVE_COUNTS["direct_encoder_initializations"] += 1
        encoder = TinyRawImageEncoder()
        pixels = pattern_pixels().requires_grad_(True)
        encoder(pixels).square().sum().backward()
        self.assertGreater(float(pixels.grad.abs().sum()), 0.0)
        for parameter in encoder.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_native_forward_exact_positive_and_backprop(self):
        model = new_model()
        pixels = pattern_pixels().requires_grad_(True)
        operator = SupportOperator.from_dense(np.array([[0.25, 0.75, 0.0], [0.0, 0.4, 0.6]]))
        parts = model.components(pixels)
        self.assertEqual(set(parts), {"a", "w", "V", "B"})
        self.assertTrue(torch.allclose(parts["w"].sum(dim=1), torch.ones(3, dtype=torch.float64), rtol=0.0, atol=2e-16))
        self.assertTrue(torch.allclose(parts["B"].sum(dim=1), torch.ones(2, dtype=torch.float64), rtol=0.0, atol=2e-16))
        mu = model(pixels, operator)
        self.assertTrue(torch.equal(mu, operator.forward(parts["V"]) @ parts["B"]))
        self.assertTrue(bool((mu > 0).all()))
        mu.square().sum().backward()
        self.assertGreater(float(pixels.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.encoder.local1.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.profile_logits.grad.abs().sum()), 0.0)

    def test_pooling_collapses_equal_rgb_means_with_identical_capacity(self):
        unpooled = new_model()
        pooled = new_model(pooling="destructive_spatial_mean")
        pooled.load_state_dict(unpooled.state_dict())
        PRIMITIVE_COUNTS["state_initialization_copies"] += 1
        pixels = pattern_pixels()
        self.assertEqual(list(unpooled.state_dict()), list(pooled.state_dict()))
        self.assertEqual(sum(p.numel() for p in pooled.parameters()), 345)
        unpooled_v, pooled_v = unpooled.components(pixels)["V"], pooled.components(pixels)["V"]
        self.assertFalse(torch.equal(unpooled_v[0], unpooled_v[1]))
        self.assertTrue(torch.equal(pooled_v[0], pooled_v[1]))
        self.assertTrue(torch.equal(pooled_v[1], pooled_v[2]))

    def test_deterministic_train_eval_and_whole_field_context(self):
        model = new_model()
        pixels = pattern_pixels()
        first = model.components(pixels)["V"].detach().clone()
        model.eval()
        self.assertTrue(torch.equal(first, model.components(pixels)["V"]))
        model.train()
        self.assertTrue(torch.equal(first, model.components(pixels)["V"]))
        changed = pixels.clone()
        changed[1] = 0.0
        self.assertFalse(torch.equal(model.encoder(pixels)[0], model.encoder(changed)[0]))

    def test_profile_set_roundoff_and_amplitude_bias_only(self):
        model = new_model()
        profiles = np.array([[0.7, 0.2, 0.1], [0.1, 0.25, 0.65]])
        model.set_profiles(profiles)
        PRIMITIVE_COUNTS["profile_initializer_writes"] += 1
        np.testing.assert_allclose(model.get_profiles(), profiles, rtol=0.0, atol=2 * np.finfo(np.float64).eps)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        model.set_amplitude_bias(1.5)
        PRIMITIVE_COUNTS["amplitude_initializer_writes"] += 1
        for name, value in model.state_dict().items():
            if name == "amplitude_head.bias":
                self.assertEqual(float(value[0]), 1.5)
            else:
                self.assertTrue(torch.equal(before[name], value))
        for invalid in (np.zeros((2, 3)), np.ones((2, 3)), np.array([[0.0, 0.5, 0.5], [0.1, 0.2, 0.7]])):
            with self.assertRaises(ValueError):
                model.set_profiles(invalid)
            PRIMITIVE_COUNTS["profile_initializer_rejected_calls"] += 1

    def test_invalid_pixels_and_configuration_rejected(self):
        model = new_model()
        with self.assertRaises(ValueError):
            model.components(pattern_pixels().float())
        invalid = pattern_pixels()
        invalid[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model.components(invalid)
        with self.assertRaises(ValueError):
            model.components(torch.ones((2, 3, 3, 2), dtype=torch.float64))
        # Invalid constructor is still reported as a primitive initialization attempt.
        with self.assertRaises(ValueError):
            new_model(pooling="unregistered")
        PRIMITIVE_COUNTS["rejected_model_initializations"] += 1


if __name__ == "__main__":
    unittest.main()
