"""NEW PMRI learning/control contracts on invented H-only inputs.

ROOT alone executes this focused file after all source writers stop. These
checks inspect gradients and deployment behavior; they establish no fitted gain.
CUDA state is inspected only when CUDA was initialized before the check.
"""
from copy import deepcopy
import math
import unittest
from unittest import mock

import torch

from v002_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases, make_preprocessing
from virtualst.native_relation_v001.model import NativeRelationModel as FrozenRelationModel
from virtualst.native_relation_v002.contracts import CompiledRelationState, NativeImageEncoder
from virtualst.native_relation_v002.model import (
    LEARNING_RECIPE, MODEL_SCHEMA, NativeRelationModel, RelationConfig,
    prediction_identity_from_state, prediction_state_spec,
)


def _model(mode="query", *, seed=37, model_type=NativeRelationModel):
    encoder = NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE, adapt_late=True, device="cpu")
    return model_type(encoder, make_preprocessing(),
        config=RelationConfig(width=8, heads=2, probe_width=3, code_width=4,
                              seed=seed, mode=mode))


def _heads(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()
            if not name.startswith("encoder.")}


def _codes(model, patients=3):
    return torch.linspace(-1.3, 1.7, patients*len(model.gene_ids)*model.config.code_width,
        dtype=torch.float64).reshape(patients, len(model.gene_ids), model.config.code_width)


def _state(model, *, patient_ids=None, gene_ids=None, model_identity=None):
    if patient_ids is None:
        patient_ids = (() if model.config.mode == "direct" else
                       tuple(model.preprocessing.metadata["training_patient_ids"]))
    codes = _codes(model, len(patient_ids))
    return CompiledRelationState(patient_ids, model.gene_ids if gene_ids is None else gene_ids,
        codes, torch.ones(codes.shape[:2], dtype=torch.bool),
        model.prediction_identity() if model_identity is None else model_identity,
        dict(kind="constructed_only", compiler="no_fit"))


class ModelV002Tests(unittest.TestCase):
    def assert_nonzero_finite(self, value, name="gradient"):
        self.assertIsNotNone(value, name)
        self.assertTrue(bool(torch.isfinite(value).all()), name)
        self.assertGreater(float(value.detach().abs().sum()), 1e-14, name)

    def test_common_initial_state_private_cpu_rng_and_existing_cuda_rng(self):
        before = torch.random.get_rng_state().clone()
        cuda_initialized = torch.cuda.is_initialized()
        # Reading already-created generators avoids initializing CUDA or opening
        # an otherwise unused device just to test a CPU-only constructor.
        cuda_before = ([generator.get_state().clone() for generator in torch.cuda.default_generators]
                       if cuda_initialized else None)
        models = {mode: _model(mode, seed=17) for mode in ("query", "direct", "readout")}
        repeat, other_seed = _model(seed=17), _model(seed=18)
        frozen = _model(seed=17, model_type=FrozenRelationModel)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(torch.cuda.is_initialized(), cuda_initialized)
        if cuda_before is not None:
            self.assertEqual(len(cuda_before), len(torch.cuda.default_generators))
            for expected, generator in zip(cuda_before, torch.cuda.default_generators):
                self.assertTrue(torch.equal(expected, generator.get_state()))
        common = models["query"].state_dict()
        for mode, model in models.items():
            self.assertEqual(set(model.state_dict()), set(common), mode)
            for name, value in common.items():
                torch.testing.assert_close(model.state_dict()[name], value, rtol=0., atol=0., msg=mode+"/"+name)
            weight = model.relation_readout.weight.detach()
            self.assert_nonzero_finite(weight, mode+"/wR")
            self.assertLessEqual(float(weight.abs().max()), 1/math.sqrt(model.config.width))
            self.assert_nonzero_finite(model.direct_adapter[2].weight, mode+"/direct_adapter final")
        for name, value in common.items():
            torch.testing.assert_close(repeat.state_dict()[name], value, rtol=0., atol=0., msg=name)
        self.assertFalse(torch.equal(repeat.relation_readout.weight, other_seed.relation_readout.weight))
        for name, value in frozen.state_dict().items():
            if name == "relation_readout.weight" or name.startswith("readout_adapter."):
                continue
            torch.testing.assert_close(common[name], value, rtol=0., atol=0., msg=name)
        # Equal common arrays do not erase the different declared computations.
        self.assertEqual(len({model.prediction_identity() for model in models.values()}), 3)

    def test_nonzero_readout_null_value_keeps_live_code_derivative(self):
        batch = make_batch()
        for mode in ("query", "readout"):
            model = _model(mode)
            for state in ("initial", "changed_weights"):
                with self.subTest(mode=mode, state=state):
                    if state == "changed_weights":
                        with torch.no_grad():
                            model.relation_readout.weight.add_(.11)
                            model.count_bias.add_(.07)
                    zeros = torch.zeros(3, len(model.gene_ids), model.config.code_width,
                                        dtype=torch.float64, requires_grad=True)
                    mean, direct = model.means_from_codes(model.encode(batch), zeros)
                    self.assertTrue(torch.equal(mean, direct))
                    coefficient = torch.arange(1, 1+mean.numel(), dtype=torch.float64).reshape_as(mean)
                    gradient, = torch.autograd.grad((mean*coefficient).sum(), zeros)
                    self.assert_nonzero_finite(gradient, mode+"/null code derivative")
            with self.assertRaises(ValueError):
                model.means_from_codes(model.encode(batch), _codes(model, 0))

    def test_controls_learn_their_own_probe_and_query_has_no_extra_direct_path(self):
        batch = make_batch()
        controls = {mode: _model(mode) for mode in ("direct", "readout")}
        for mode, model in controls.items():
            encoded = model.encode(batch)
            self.assertEqual(tuple(encoded.zeta.shape), (batch.n_supports, 6))
            torch.testing.assert_close(encoded.zeta[:, 3:], encoded.zeta[:, :3].square(), rtol=0., atol=0.)
            model.direct_mean(encoded).square().sum().backward()
            self.assert_nonzero_finite(model.probe_output.weight.grad, mode+"/own probe")
            self.assert_nonzero_finite(model.direct_adapter[0].weight.grad, mode+"/direct adapter")
            self.assertIsNone(model.readout_adapter[0].weight.grad)
        direct, readout = controls["direct"], controls["readout"]
        self.assertNotEqual(direct.probe_output.weight.data_ptr(), readout.probe_output.weight.data_ptr())
        readout_before = readout.probe(batch).detach().clone()
        direct_before = direct.probe(batch).detach().clone()
        with torch.no_grad():
            direct.probe_output.bias.add_(.25)
        self.assertFalse(torch.equal(direct.probe(batch), direct_before))
        torch.testing.assert_close(readout.probe(batch), readout_before, rtol=0., atol=0.)
        candidate = _model("query")
        encoded = candidate.encode(batch)
        self.assertIsNone(encoded.zeta)
        candidate.direct_mean(encoded).square().sum().backward()
        self.assertIsNone(candidate.probe_output.weight.grad)
        self.assertIsNone(candidate.direct_adapter[0].weight.grad)
        self.assertEqual(candidate.costs.get("control_direct_adapter_calls", 0), 0)

    def test_control_warmup_freezes_probe_and_image_but_trains_direct_adapter(self):
        batch = make_batch()
        for mode in ("direct", "readout"):
            with self.subTest(mode=mode):
                model = _model(mode)
                model.set_relation_learning(False)
                model.set_image_adaptation(False)
                probe = [model.probe_query]
                for name in ("probe_context", "probe_geometry", "probe_read", "probe_output"):
                    probe.extend(getattr(model, name).parameters())
                image = tuple(model.image_parameters())
                self.assertTrue(all(not parameter.requires_grad for parameter in probe+list(image)))
                self.assertTrue(all(parameter.requires_grad for parameter in model.direct_adapter.parameters()))
                self.assertFalse(model.relation_readout.weight.requires_grad)
                self.assertFalse(model.readout_adapter[0].weight.requires_grad)
                model.direct_mean(model.encode(batch)).square().sum().backward()
                self.assert_nonzero_finite(model.direct_adapter[0].weight.grad)
                self.assert_nonzero_finite(model.direct_adapter[2].weight.grad)
                self.assert_nonzero_finite(model.direct_readout.weight.grad)
                self.assertTrue(all(parameter.grad is None for parameter in probe+list(image)))
                model.zero_grad(set_to_none=True)
                model.set_relation_learning(True)
                model.set_image_adaptation(True)
                self.assertTrue(all(parameter.requires_grad for parameter in probe+list(image)))
                self.assertTrue(model.relation_readout.weight.requires_grad)
                self.assertTrue(model.readout_adapter[0].weight.requires_grad)
                mean, _ = model.means_from_codes(model.encode(batch), _codes(model, 0 if mode == "direct" else 2))
                mean.square().sum().backward()
                self.assert_nonzero_finite(model.probe_output.weight.grad)
                selected_gradients = [parameter.grad.reshape(-1) for parameter in image if parameter.grad is not None]
                self.assertTrue(selected_gradients)
                self.assert_nonzero_finite(torch.cat(selected_gradients), mode+"/joint image gradient")
                if mode == "readout":
                    self.assert_nonzero_finite(model.readout_adapter[0].weight.grad)
                for name, parameter in model.encoder.backbone.named_parameters():
                    if not name.startswith(("blocks.11.", "norm.")):
                        self.assertFalse(parameter.requires_grad, name)
                        self.assertIsNone(parameter.grad, name)

    def test_controls_reuse_one_image_state_and_readout_changes_only_output(self):
        batch = make_batch()
        for mode in ("direct", "readout"):
            model = _model(mode)
            with mock.patch.object(model.encoder, "forward", wraps=model.encoder.forward) as image_forward, \
                 mock.patch.object(model.relation_read, "forward", side_effect=AssertionError("conditional image read")):
                encoded = model.encode(batch)
                codes = _codes(model, 0 if mode == "direct" else 3).requires_grad_()
                mean, direct = model.means_from_codes(encoded, codes)
                # Both heads consume this same encoded image and probe. Codes
                # must neither trigger encoder replay nor read local tokens.
                self.assertEqual(image_forward.call_count, 1)
                self.assertEqual(model.encoder.costs["late_batch_calls"], 1)
                self.assertTrue(bool(torch.isfinite(mean).all()))
                self.assertTrue(bool((mean > 0).all()))
                if mode == "readout":
                    null, _ = model.means_from_codes(encoded, torch.zeros_like(codes))
                    self.assertTrue(torch.equal(null, direct))
                    self.assertGreater(float((mean-null).detach().abs().max()), 1e-12)
                    mean.square().sum().backward()
                    self.assert_nonzero_finite(codes.grad)
                    self.assert_nonzero_finite(model.readout_adapter[0].weight.grad)
                else:
                    self.assertTrue(torch.equal(mean, direct))
            self.assertEqual(model.costs.get("conditional_reads", 0), 0)
            self.assertEqual(model.costs.get("null_reads", 0), 0)

    def test_readout_averages_complete_native_means(self):
        model = _model("readout")
        encoded, codes = model.encode(make_batch()), _codes(model)
        combined, direct = model.means_from_codes(encoded, codes)
        branches = torch.stack([model.means_from_codes(encoded, code.unsqueeze(0))[0] for code in codes])
        torch.testing.assert_close(combined, branches.mean(0), rtol=1e-13, atol=1e-13)
        code_average = model.means_from_codes(encoded, codes.mean(0, keepdim=True))[0]
        logit_average = torch.nn.functional.softplus(
            (branches+torch.log(-torch.expm1(-branches))).mean(0))
        self.assertGreater(float((combined-code_average).detach().abs().max()), 1e-12)
        self.assertGreater(float((combined-logit_average).detach().abs().max()), 1e-12)
        torch.testing.assert_close(direct, model.direct_mean(encoded), rtol=0., atol=0.)

    def test_pure_v2_spec_identity_recipe_and_caller_metadata(self):
        model = _model()
        architecture = model.architecture()
        original = deepcopy(architecture)
        heads, selected = _heads(model), model.encoder.selected_state_dict()
        self.assertEqual(architecture["schema"], MODEL_SCHEMA)
        self.assertEqual(architecture["learning_recipe"], LEARNING_RECIPE)
        self.assertNotIn("codes", architecture)
        self.assertNotIn("patient_ids", architecture)
        with mock.patch("torch.nn.Linear", side_effect=AssertionError("module construction")), \
             mock.patch("torch.nn.Embedding", side_effect=AssertionError("module construction")), \
             mock.patch("torch.nn.LayerNorm", side_effect=AssertionError("module construction")), \
             mock.patch.object(NativeImageEncoder, "__init__", side_effect=AssertionError("encoder construction")), \
             mock.patch.object(NativeRelationModel, "__init__", side_effect=AssertionError("model construction")):
            spec = prediction_state_spec(architecture)
            identity = prediction_identity_from_state(architecture, heads, selected)
        self.assertEqual(architecture, original)
        self.assertEqual(identity, model.prediction_identity())
        self.assertEqual(set(spec), set(heads))
        self.assertEqual(spec["direct_adapter.0.weight"]["shape"], [8, 14])
        self.assertEqual(spec["direct_adapter.2.weight"]["shape"], [1, 8])
        self.assertEqual(spec["readout_adapter.0.weight"]["shape"], [8, 18])
        for name, value in heads.items():
            self.assertEqual(spec[name], dict(shape=list(value.shape), dtype=str(value.dtype).removeprefix("torch.")))
        changed = deepcopy(architecture)
        changed["config"]["mode"] = "direct"
        self.assertNotEqual(prediction_identity_from_state(changed, heads, selected), identity)
        for kind in ("missing_recipe", "wrong_recipe", "old_schema", "extra_key"):
            bad = deepcopy(architecture)
            if kind == "missing_recipe":
                del bad["learning_recipe"]
            elif kind == "wrong_recipe":
                bad["learning_recipe"] += "_unknown"
            elif kind == "old_schema":
                bad["schema"] = "virtualst.native_relation_model.v1"
            else:
                bad["extra"] = True
            unchanged = deepcopy(bad)
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    prediction_state_spec(bad)
                with self.assertRaises(ValueError):
                    prediction_identity_from_state(bad, heads, selected)
                self.assertEqual(bad, unchanged)

    def test_compiled_patient_gene_axes_and_prediction_gene_order(self):
        batch = make_batch("new_H", "new_patient", offset=.13)
        for mode in ("query", "readout", "direct"):
            with self.subTest(mode=mode):
                model = _model(mode)
                with self.assertRaises(ValueError):
                    model.predict_mean(batch)
                expected_patients = tuple(model.preprocessing.metadata["training_patient_ids"])
                wrong_axes = ([expected_patients] if mode == "direct" else
                    [(), expected_patients[:1], tuple(reversed(expected_patients)),
                     (expected_patients[0], "outside_fitting")])
                for patients in wrong_axes:
                    with self.assertRaises(ValueError):
                        model.install_codes(_state(model, patient_ids=patients))
                with self.assertRaises(ValueError):
                    model.install_codes(_state(model, gene_ids=tuple(reversed(model.gene_ids))))
                with self.assertRaises(ValueError):
                    model.install_codes(_state(model, model_identity="0"*64))
                source = _state(model)
                model.install_codes(source)
                self.assertEqual(model.compiled_state.patient_ids, () if mode == "direct" else expected_patients)
                full = model.predict_mean(batch)
                source._codes.add_(1.)
                snapshot = model.compiled_state
                snapshot._codes.add_(2.)
                torch.testing.assert_close(model.predict_mean(batch), full, rtol=0., atol=0.)
                requested = (model.gene_ids[-1], model.gene_ids[0])
                torch.testing.assert_close(model.predict_mean(batch, gene_ids=requested), full[:, [-1, 0]], rtol=0., atol=0.)
                for genes in (("absent_gene",), (model.gene_ids[0], model.gene_ids[0])):
                    with self.assertRaises(ValueError):
                        model.predict_mean(batch, gene_ids=genes)
                with self.assertRaises(TypeError):
                    model.predict_mean(make_cases()[0])

    def test_new_adapter_changes_invalidate_compiled_predictions(self):
        for mode, adapter in (("query", "direct_adapter"), ("direct", "direct_adapter"),
                              ("readout", "readout_adapter")):
            with self.subTest(mode=mode, adapter=adapter):
                model = _model(mode)
                state = _state(model)
                model.install_codes(state)
                model.predict_mean(make_batch())
                with torch.no_grad():
                    getattr(model, adapter)[0].weight.add_(.01)
                with self.assertRaises(ValueError):
                    model.predict_mean(make_batch())
                with self.assertRaises(ValueError):
                    _ = model.compiled_state
                with self.assertRaises(ValueError):
                    model.install_codes(state)


if __name__ == "__main__":
    unittest.main()
