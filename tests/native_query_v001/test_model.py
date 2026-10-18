"""Bounded constructed contracts for CMQR; no scientific data or model fits here.

ROOT executes this file with the settled shared fixture in the integrated set.
The nonzero-readout fixture changes initialized head values without an optimizer
step, so upstream-gradient assertions exercise actual differentiable image reads.
"""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest import mock

import torch

from fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases, make_preprocessing
from virtualst.native_query_v001.contracts import NativeHOnlyBatch
from virtualst.native_query_v001.encoder import NativeImageEncoder
from virtualst.native_query_v001.model import NativeQueryModel, QueryConfig, prediction_state_spec


def _model(*, feedback=True, seed=29, activate=True):
    encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE, adapt_late=True, device="cpu")
    model = NativeQueryModel(encoder, make_preprocessing(),
        config=QueryConfig(width=8, heads=2, seed=seed, feedback=feedback))
    if activate:
        # Both readouts are exactly zero by design at initialization. Populate
        # them directly to test the post-warmup graph without fitting anything.
        with torch.no_grad():
            model.initial_readout.weight.copy_(
                torch.linspace(-.31, .43, 8, dtype=torch.float64).unsqueeze(0))
            model.final_readout.weight.copy_(
                torch.tensor([[.19, -.27, .41, -.13, .23, -.37, .11, .29]],
                             dtype=torch.float64))
    return model


def _heads_state(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            if not name.startswith("encoder.")}


class NativeQueryModelTests(unittest.TestCase):
    def assert_nonzero_finite(self, value):
        self.assertIsNotNone(value)
        self.assertTrue(bool(torch.isfinite(value).all()))
        self.assertGreater(float(value.detach().abs().sum()), 0.)

    def test_late_block_and_norm_receive_genuine_task_gradient(self):
        model, batch = _model(), make_batch()
        self.assertTrue(bool((model.gene_skip == 0).all()))
        output = model(batch)
        coefficient = torch.arange(1, 1 + output.mean.numel(), dtype=torch.float64).reshape_as(output.mean)
        (output.mean * coefficient).sum().backward()
        selected = dict(model.encoder.selected_named_parameters())
        for prefix in ("blocks.11.", "norm."):
            gradients = [parameter.grad for name, parameter in selected.items()
                         if name.startswith(prefix)]
            self.assertTrue(gradients)
            self.assert_nonzero_finite(torch.cat([gradient.reshape(-1) for gradient in gradients
                                                  if gradient is not None]))
        for name, parameter in model.encoder.backbone.named_parameters():
            self.assertEqual(parameter.dtype, torch.float32)
            if not name.startswith(("blocks.11.", "norm.")):
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
        context_gradients = [p.grad.reshape(-1) for p in model.context_encoder.parameters()
                             if p.grad is not None]
        self.assertTrue(context_gradients)
        self.assert_nonzero_finite(torch.cat(context_gradients))

    def test_final_loss_differentiates_predicted_group_counts_without_self_path(self):
        model, batch, captured = _model(), make_batch(), {}
        # Remove the direct self-count route. The gradient on initial_mean must
        # then traverse the predicted group sums and the actual group image read.
        with torch.no_grad():
            model.self_count.weight.zero_()

        def capture_group_input(module, arguments):
            captured["count_feature"] = arguments[0]
            arguments[0].retain_grad()

        def capture_group_read(module, arguments, result):
            captured["reread"] = result
            result.retain_grad()

        handles = (model.group_count.register_forward_pre_hook(capture_group_input),
                   model.group_read.register_forward_hook(capture_group_read))
        try:
            output = model(batch)
            output.initial_mean.retain_grad()
            groups = model.preprocessing.group_count
            expected_counts = torch.stack([
                output.initial_mean[:, model.group_index == group].sum(1)
                for group in range(groups)], 1)
            expected_scales = torch.stack([
                model.scales[model.group_index == group].sum()
                for group in range(groups)])
            torch.testing.assert_close(captured["count_feature"].squeeze(-1),
                torch.log1p(expected_counts / expected_scales), rtol=1e-13, atol=1e-13)
            # No initial/auxiliary output contributes to this scalar.
            output.mean.square().sum().backward()
            for gradient in (output.initial_mean.grad, captured["count_feature"].grad,
                             captured["reread"].grad, model.group_count.weight.grad,
                             model.initial_readout.weight.grad):
                self.assert_nonzero_finite(gradient)
        finally:
            for handle in handles:
                handle.remove()

    def test_feedback_false_keeps_two_leaf_reads_and_omits_count_messages(self):
        model, batch, captured = _model(), make_batch(), {}

        def first_read(module, arguments, result):
            captured["initial"] = result.detach().clone()
            captured["first_calls"] = captured.get("first_calls", 0) + 1

        def second_read(module, arguments):
            captured["final_query"] = arguments[0].detach().clone()
            captured["second_calls"] = captured.get("second_calls", 0) + 1

        handles = (model.initial_read.register_forward_hook(first_read),
                   model.final_read.register_forward_pre_hook(second_read))
        try:
            with mock.patch.object(model.group_read, "forward", side_effect=AssertionError("group read")), \
                 mock.patch.object(model.group_count, "forward", side_effect=AssertionError("group count")), \
                 mock.patch.object(model.self_count, "forward", side_effect=AssertionError("self count")):
                output = model(batch, feedback=False)
            self.assertEqual(captured["first_calls"], 1)
            self.assertEqual(captured["second_calls"], 1)
            torch.testing.assert_close(captured["final_query"], captured["initial"], rtol=0., atol=0.)
            configured_direct = _model(feedback=False)
            torch.testing.assert_close(output.mean, configured_direct(batch).mean, rtol=0., atol=0.)
        finally:
            for handle in handles:
                handle.remove()

    def test_gene_order_and_support_subset_keep_full_group_state_and_fixed_context(self):
        model, batch, widths = _model(), make_batch(), []
        full = model.predict_mean(batch)
        handle = model.initial_read.register_forward_pre_hook(
            lambda module, arguments: widths.append(arguments[0].shape[1]))
        try:
            requested = (model.gene_ids[-1], model.gene_ids[0])
            queried = model.predict_mean(batch, gene_ids=requested)
        finally:
            handle.remove()
        self.assertEqual(widths, [len(model.gene_ids)])
        torch.testing.assert_close(queried, full[:, [-1, 0]], rtol=0., atol=0.)
        for indices in ([1], [1, 0]):
            selected = batch.select(indices)
            self.assertTrue(torch.equal(selected.context_views, batch.context_views[indices]))
            torch.testing.assert_close(model.predict_mean(selected), full[indices], rtol=1e-10, atol=1e-10)
        for bad in ((model.gene_ids[0], model.gene_ids[0]), ("absent_gene",)):
            with self.assertRaises(ValueError):
                model.predict_mean(batch, gene_ids=bad)

    def test_local_only_context_omission_is_independent_of_context_pixels(self):
        model, batch = _model(), make_batch()
        changed = replace(batch, context_views=(batch.context_views + 2.).contiguous())
        with mock.patch.object(model.context_encoder, "forward",
                               side_effect=AssertionError("context read in local-only mode")):
            local = model(batch, local_only=True)
            other = model(changed, local_only=True)
        torch.testing.assert_close(local.mean, other.mean, rtol=0., atol=0.)
        torch.testing.assert_close(local.initial_mean, other.initial_mean, rtol=0., atol=0.)

    def test_cached_forward_skips_pixel_validation_but_rejects_mutated_input(self):
        model, batch = _model(), make_batch()
        expected = model.predict_mean(batch)
        cache = model.encoder.prefix_cache(batch)
        with mock.patch.object(NativeHOnlyBatch, "validate",
                               side_effect=AssertionError("repeated full pixel validation")):
            replay = model.predict_mean(batch, prefix_cache=cache)
            torch.testing.assert_close(replay, expected, rtol=0., atol=0.)
            # Uncached inputs still follow the full validation route.
            with self.assertRaises(AssertionError):
                model(batch)
            with torch.no_grad():
                batch.local_views.add_(.25)
            with self.assertRaises(ValueError):
                model(batch, prefix_cache=cache)

    def test_prediction_state_spec_is_exact_and_constructs_no_modules(self):
        model = _model()
        architecture = model.architecture()
        before = torch.random.get_rng_state().clone()
        with mock.patch("torch.nn.Linear", side_effect=AssertionError("module constructed")), \
             mock.patch("torch.nn.Embedding", side_effect=AssertionError("module constructed")), \
             mock.patch("torch.nn.LayerNorm", side_effect=AssertionError("module constructed")):
            spec = prediction_state_spec(architecture)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        state = _heads_state(model)
        self.assertEqual(set(spec), set(state))
        for name, tensor in state.items():
            self.assertEqual(spec[name], {"shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch.")})
        for mutation in ("extra", "recipe", "geometry", "dtype"):
            bad = deepcopy(architecture)
            if mutation == "extra":
                bad["extra"] = True
            elif mutation == "recipe":
                bad["input_recipe_id"] += "_changed"
            elif mutation == "geometry":
                bad["geometry_feature_names"].reverse()
            else:
                bad["config"]["head_dtype"] = "float32"
            with self.assertRaises(ValueError):
                prediction_state_spec(bad)

    def test_head_construction_preserves_caller_rng_and_reproduces_saved_seed(self):
        preprocessing = make_preprocessing()
        encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(716)
            before = torch.random.get_rng_state().clone()
            first = NativeQueryModel(encoder, preprocessing,
                config=QueryConfig(width=8, heads=2, seed=47))
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            torch.default_generator.manual_seed(903)
            other_encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE)
            before = torch.random.get_rng_state().clone()
            second = NativeQueryModel(other_encoder, preprocessing,
                config=QueryConfig(width=8, heads=2, seed=47))
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        second_state = _heads_state(second)
        for name, value in _heads_state(first).items():
            self.assertTrue(torch.equal(value, second_state[name]), name)
        self.assertTrue(bool((first.initial_readout.weight == 0).all()))
        self.assertTrue(bool((first.final_readout.weight == 0).all()))

    def test_prediction_preserves_learned_state_modes_and_native_group_definition(self):
        model, batch = _model(), make_batch()
        model.train()
        model.context_encoder.feedforward.eval()
        before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        modes = [(module, module.training) for module in model.modules()]
        predicted = model.predict_mean(batch)
        self.assertFalse(predicted.requires_grad)
        for module, mode in modes:
            self.assertEqual(module.training, mode)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)
        output = model(batch)
        for group in range(model.preprocessing.group_count):
            torch.testing.assert_close(output.group_mean[:, group],
                output.mean[:, model.group_index == group].sum(1), rtol=1e-13, atol=1e-13)
        self.assertEqual(output.mean.dtype, torch.float64)
        self.assertTrue(bool((output.mean > 0).all()))

    def test_fitting_case_and_incompatible_recipe_are_rejected(self):
        model, batch = _model(), make_batch()
        with self.assertRaises(TypeError):
            model(make_cases()[0])
        with self.assertRaises(ValueError):
            model(replace(batch, input_recipe_id=batch.input_recipe_id + "_other"))
        with self.assertRaises(ValueError):
            model(replace(batch, geometry_feature_names=tuple(reversed(batch.geometry_feature_names)),
                          geometry=batch.geometry.flip(1)))


if __name__ == "__main__":
    unittest.main()
