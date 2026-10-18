"""Focused invented PMRI model contracts; ROOT alone runs the integrated set.

No data, fitting or base-weight loading occurs here. Nonzero relation readout
weights are assigned directly to inspect the genuine graph after initialization.
"""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest import mock

import torch

from relation_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases, make_preprocessing
from virtualst.native_relation_v001.contracts import CompiledRelationState, NativeHOnlyBatch, NativeImageEncoder
from virtualst.native_relation_v001.model import (
    NativeRelationModel, RelationConfig, prediction_identity_from_state, prediction_state_spec,
)


def _model(*, mode="query", seed=37, activate=True):
    encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE, adapt_late=True, device="cpu")
    model = NativeRelationModel(encoder, make_preprocessing(),
        config=RelationConfig(width=8, heads=2, probe_width=3, code_width=4, seed=seed, mode=mode))
    if activate:
        with torch.no_grad():
            model.relation_readout.weight.copy_(
                torch.tensor([[.19, -.27, .41, -.13, .23, -.37, .11, .29]], dtype=torch.float64))
    return model


def _codes(model, patients=3):
    return torch.linspace(-1.3, 1.7, patients*len(model.gene_ids)*model.config.code_width,
        dtype=torch.float64).reshape(patients, len(model.gene_ids), model.config.code_width)


def _install(model, codes=None, *, patient_ids=None):
    patients = (() if model.config.mode == "direct" else
                tuple(model.preprocessing.metadata["training_patient_ids"])) if patient_ids is None else patient_ids
    codes = _codes(model, patients=len(patients)) if codes is None else codes
    state = CompiledRelationState(patients, model.gene_ids, codes.detach(),
        torch.ones(codes.shape[:2], dtype=torch.bool), model.prediction_identity(),
        dict(kind="constructed", preprocessing_identity=model.preprocessing.identity))
    model.install_codes(state)
    return state


def _heads(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            if not name.startswith("encoder.")}


class NativeRelationModelTests(unittest.TestCase):
    def assert_nonzero_finite(self, value):
        self.assertIsNotNone(value)
        self.assertTrue(bool(torch.isfinite(value).all()))
        self.assertGreater(float(value.detach().abs().sum()), 0.)

    def test_probe_is_image_only_deterministic_square_features_and_avoids_gene_reads(self):
        model, batch = _model(), make_batch()
        with mock.patch.object(model.initial_read, "forward", side_effect=AssertionError("gene Read0")), \
             mock.patch.object(model.direct_read, "forward", side_effect=AssertionError("gene ReadD")):
            model.train()
            first = model.probe(batch)
            second = model.probe(replace(batch, patient_id="unseen_identity"))
            model.eval()
            third = model.probe(batch)
        self.assertEqual(tuple(first.shape), (batch.n_supports, 6))
        self.assertEqual(first.dtype, torch.float64)
        torch.testing.assert_close(first[:, 3:], first[:, :3].square(), rtol=0., atol=0.)
        torch.testing.assert_close(first, second, rtol=0., atol=0.)
        torch.testing.assert_close(first, third, rtol=0., atol=0.)
        self.assertEqual(model.costs.get("initial_reads", 0), 0)
        self.assertEqual(model.costs.get("direct_reads", 0), 0)
        self.assertEqual(model.costs["probe_reads"], 3)
        first.square().sum().backward()
        self.assert_nonzero_finite(model.probe_query.grad)
        self.assert_nonzero_finite(model.probe_read.attention.query.weight.grad)

    def test_centered_relation_codes_are_exact_null_and_unavailable(self):
        model = _model()
        a = torch.arange(48, dtype=torch.float64).reshape(2, 4, 6)/13
        v, C = torch.ones_like(a), torch.zeros_like(a)
        available = torch.ones(2, 4, dtype=torch.bool)
        model.train()
        self.assertTrue(torch.equal(model.codes_from_moments(a, v, C, available), torch.zeros(2, 4, 4)))
        C = (a+.3).requires_grad_()
        available[0, 1] = False
        codes = model.codes_from_moments(a, v, C, available)
        self.assertTrue(torch.equal(codes[0, 1], torch.zeros(4)))
        self.assert_nonzero_finite(codes[available])
        codes.square().sum().backward()
        self.assertTrue(torch.equal(C.grad[0, 1], torch.zeros(6)))
        self.assert_nonzero_finite(C.grad[available])
        with self.assertRaises(ValueError):
            model.codes_from_moments(a, -v, C.detach(), available)

    def test_initial_wR_and_all_null_references_have_exact_direct_fallback(self):
        for mode in ("query", "readout"):
            model, batch = _model(mode=mode, activate=False), make_batch()
            self.assertTrue(bool((model.relation_readout.weight == 0).all()))
            encoded = model.encode(batch)
            conditioned, direct = model.means_from_codes(encoded, _codes(model))
            self.assertTrue(torch.equal(conditioned, direct))
            with torch.no_grad():
                model.relation_readout.weight.copy_(torch.linspace(-.23, .31, 8, dtype=torch.float64).unsqueeze(0))
            zero = torch.zeros(3, 4, 4, dtype=torch.float64, requires_grad=True)
            conditioned, direct = model.means_from_codes(model.encode(batch), zero)
            self.assertTrue(torch.equal(conditioned, direct))
            conditioned.square().sum().backward()
            self.assert_nonzero_finite(zero.grad)
            fitting_count = len(model.preprocessing.metadata["training_patient_ids"])
            _install(model, zero[:fitting_count])
            self.assertTrue(torch.equal(model(batch), model.direct_mean(model.encode(batch))))

    def test_conditional_means_keep_reference_axis_through_nonlinearity(self):
        for mode in ("query", "readout"):
            model = _model(mode=mode)
            encoded, codes = model.encode(make_batch()), _codes(model)
            combined, direct = model.means_from_codes(encoded, codes)
            branches = torch.stack([model.means_from_codes(encoded, code.unsqueeze(0))[0] for code in codes])
            torch.testing.assert_close(combined, branches.mean(0), rtol=1e-13, atol=1e-13)
            wrong = model.means_from_codes(encoded, codes.mean(0, keepdim=True))[0]
            self.assertGreater(float((combined-wrong).detach().abs().max()), 1e-10)
            self.assertEqual(combined.dtype, torch.float64)
            self.assertTrue(bool((combined > 0).all()))
            torch.testing.assert_close(direct, model.direct_mean(encoded), rtol=0., atol=0.)

    def test_query_and_reference_paths_reach_real_selected_tail_and_Phi(self):
        model = _model()
        reference = model.probe(make_batch("ref", "ref_patient", n=3, offset=.09))
        reference.retain_grad()
        a = reference.mean(0)
        centered = reference-a
        v = centered.square().mean(0)
        C = (centered*torch.tensor([[-1.], [.2], [.8]], dtype=torch.float64)).mean(0)
        moments = [value.reshape(1, 1, 6).expand(2, 4, 6) for value in (a, v, C)]
        codes = model.codes_from_moments(*moments, torch.ones(2, 4, dtype=torch.bool))
        encoded = model.encode(make_batch("query", "query_patient", offset=.02))
        mean, _ = model.means_from_codes(encoded, codes)
        coefficient = torch.arange(1, 1+mean.numel(), dtype=torch.float64).reshape_as(mean)
        (mean*coefficient).sum().backward()
        for gradient in (reference.grad, model.phi[0].weight.grad, model.probe_output.weight.grad,
                         model.relation_projection.weight.grad, model.relation_read.attention.query.weight.grad,
                         model.direct_read.attention.query.weight.grad):
            self.assert_nonzero_finite(gradient)
        selected = dict(model.encoder.selected_named_parameters())
        for prefix in ("blocks.11.", "norm."):
            gradients = [p.grad.reshape(-1) for name, p in selected.items()
                         if name.startswith(prefix) and p.grad is not None]
            self.assertTrue(gradients)
            self.assert_nonzero_finite(torch.cat(gradients))
        for name, parameter in model.encoder.backbone.named_parameters():
            self.assertEqual(parameter.dtype, torch.float32)
            if not name.startswith(("blocks.11.", "norm.")):
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)

    def test_readout_control_uses_same_codes_without_conditional_image_read(self):
        model = _model(mode="readout")
        encoded = model.encode(make_batch())
        codes = _codes(model).requires_grad_()
        with mock.patch.object(model.relation_read, "forward", side_effect=AssertionError("conditional image read")):
            mean, _ = model.means_from_codes(encoded, codes)
            mean.square().sum().backward()
        self.assert_nonzero_finite(codes.grad)
        self.assert_nonzero_finite(model.readout_adapter[0].weight.grad)
        self.assertEqual(model.costs.get("conditional_reads", 0), 0)
        self.assertEqual(model.costs["readout_conditional_calls"], 3)

    def test_explicit_direct_mode_accepts_empty_compiled_reference_state(self):
        model, batch = _model(mode="direct"), make_batch()
        empty = torch.empty(0, 4, 4, dtype=torch.float64)
        conditional = _model()
        with self.assertRaises(ValueError):
            conditional.means_from_codes(conditional.encode(batch), empty)
        encoded = model.encode(batch)
        with mock.patch.object(model.relation_read, "forward", side_effect=AssertionError("relation read")):
            mean, direct = model.means_from_codes(encoded, empty)
            self.assertTrue(torch.equal(mean, direct))
            _install(model, empty)
            torch.testing.assert_close(model.predict_mean(batch), direct, rtol=0., atol=0.)
        with self.assertRaises(ValueError):
            _install(model, _codes(model, patients=1), patient_ids=("p1",))

    def test_compilation_owns_copies_and_guards_weight_code_and_buffer_versions(self):
        for mutation in ("head", "image", "buffer", "code", "availability"):
            model, batch = _model(), make_batch()
            original = _install(model)
            expected = model.predict_mean(batch)
            # Neither a caller state nor a returned snapshot aliases deployment.
            original._codes.add_(2)
            snapshot = model.compiled_state
            snapshot._codes.add_(3)
            snapshot._available.logical_not_()
            torch.testing.assert_close(model.predict_mean(batch), expected, rtol=0., atol=0.)
            with torch.no_grad():
                if mutation == "head":
                    model.count_bias.add_(.1)
                elif mutation == "image":
                    next(iter(model.image_parameters())).add_(.1)
                elif mutation == "buffer":
                    model.scales.add_(.1)
                elif mutation == "code":
                    model._compiled_state._codes.add_(.1)
                else:
                    model._compiled_state._available.logical_not_()
            with self.assertRaises(ValueError):
                model.predict_mean(batch)
            with self.assertRaises(ValueError):
                _ = model.compiled_state
        model = _model()
        stale = _install(model)
        with torch.no_grad():
            model.count_bias.add_(.1)
        with self.assertRaises(ValueError):
            model.install_codes(stale)
        fresh = _model()
        with self.assertRaises(ValueError):
            _install(fresh, _codes(fresh, patients=1), patient_ids=("p1",))
        for mode in ("query", "readout"):
            fresh = _model(mode=mode)
            expected = tuple(fresh.preprocessing.metadata["training_patient_ids"])
            for wrong in (tuple(reversed(expected)), (expected[0], "held_patient")):
                with self.assertRaises(ValueError):
                    _install(fresh, patient_ids=wrong)

    def test_compiled_prediction_uses_only_H_order_subset_identity_and_stable_modes(self):
        model, batch = _model(), make_batch()
        with self.assertRaises(ValueError):
            model.predict_mean(batch)
        _install(model)
        model.train()
        model.context_encoder.feedforward.eval()
        modes = [(module, module.training) for module in model.modules()]
        weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        full = model.predict_mean(batch)
        self.assertFalse(full.requires_grad)
        for module, mode in modes:
            self.assertEqual(module.training, mode)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(weights[name], value), name)
        requested = (model.gene_ids[-1], model.gene_ids[0])
        torch.testing.assert_close(model.predict_mean(batch, gene_ids=requested), full[:, [-1, 0]], rtol=0., atol=0.)
        torch.testing.assert_close(model.predict_mean(replace(batch, patient_id="arbitrary")), full, rtol=0., atol=0.)
        for indices in ([1], [1, 0]):
            torch.testing.assert_close(model.predict_mean(batch.select(indices)), full[indices], rtol=1e-10, atol=1e-10)
        with self.assertRaises(TypeError):
            model(make_cases()[0])
        for requested in (("absent",), (model.gene_ids[0], model.gene_ids[0])):
            with self.assertRaises(ValueError):
                model.predict_mean(batch, gene_ids=requested)

    def test_cached_input_guards_and_probe_replay_do_not_revalidate_pixels(self):
        model, batch = _model(), make_batch()
        _install(model)
        expected = model.predict_mean(batch)
        cache = model.encoder.prefix_cache(batch)
        with mock.patch.object(NativeHOnlyBatch, "validate", side_effect=AssertionError("pixel rescan")):
            torch.testing.assert_close(model.predict_mean(batch, prefix_cache=cache), expected, rtol=0., atol=0.)
            model.probe(batch, prefix_cache=cache)
            with torch.no_grad():
                batch.local_views.add_(.1)
            with self.assertRaises(ValueError):
                model.predict_mean(batch, prefix_cache=cache)

    def test_bankfree_pure_schema_identity_and_private_rng(self):
        preprocessing = make_preprocessing()
        before = torch.random.get_rng_state().clone()
        first = _model(seed=17)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        second = _model(seed=17)
        for name, tensor in _heads(first).items():
            self.assertTrue(torch.equal(tensor, _heads(second)[name]), name)
        architecture = first.architecture()
        self.assertNotIn("patient_ids", architecture)
        self.assertNotIn("codes", architecture)
        with mock.patch("torch.nn.Linear", side_effect=AssertionError("module construction")), \
             mock.patch("torch.nn.Embedding", side_effect=AssertionError("module construction")), \
             mock.patch("torch.nn.LayerNorm", side_effect=AssertionError("module construction")):
            spec = prediction_state_spec(architecture)
            identity = prediction_identity_from_state(architecture, _heads(first), first.encoder.selected_state_dict())
        self.assertEqual(identity, first.prediction_identity())
        heads = _heads(first)
        self.assertEqual(set(spec), set(heads))
        for name, value in heads.items():
            self.assertEqual(spec[name], dict(shape=list(value.shape), dtype=str(value.dtype).removeprefix("torch.")))
        for key in ("config", "input_recipe_id", "geometry_feature_names", "extra"):
            bad = deepcopy(architecture)
            if key == "config":
                bad[key]["mode"] = "unknown"
            elif key == "input_recipe_id":
                bad[key] += "_wrong"
            elif key == "geometry_feature_names":
                bad[key].reverse()
            else:
                bad[key] = True
            with self.assertRaises(ValueError):
                prediction_state_spec(bad)
        self.assertEqual(preprocessing.gene_ids, first.gene_ids)

    def test_relation_freeze_is_disjoint_from_direct_and_selected_image_parameters(self):
        model = _model()
        relation = tuple(model.relation_parameters())
        self.assertEqual(len({id(p) for p in relation}), len(relation))
        self.assertTrue({id(p) for p in relation}.isdisjoint({id(p) for p in model.image_parameters()}))
        model.set_relation_learning(False)
        self.assertTrue(all(not p.requires_grad for p in relation))
        self.assertTrue(all(p.requires_grad for p in model.direct_read.parameters()))
        self.assertTrue(model.direct_readout.weight.requires_grad)
        model.set_image_adaptation(False)
        self.assertTrue(all(not p.requires_grad for p in model.image_parameters()))
        model.set_relation_learning(True)
        self.assertTrue(all(p.requires_grad for p in relation))
        self.assertTrue(all(not p.requires_grad for p in model.image_parameters()))


if __name__ == "__main__":
    unittest.main()
