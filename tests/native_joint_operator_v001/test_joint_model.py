"""NEW invented-input model, ancestry and full-G frozen inference contracts.

Only ROOT executes these after all package writers explicitly stop.
"""
import math

import numpy as np
import unittest
import torch

from joint_fixture import (make_joint_model, make_compiled_joint, make_joint_envelope,
    make_cases, make_batch, block_manifest)
from virtualst.native_joint_operator_v001.contracts import CompiledJointState, OPERATOR_ID
from virtualst.native_joint_operator_v001.model import (
    NativeJointOperatorPredictor, prediction_state_spec, prediction_identity_from_state,
    architecture_state_spec, canonical_flags_check, decompose_joint_batch,
)
from virtualst.native_joint_operator_v001.basis import fit_h_basis, basis_values, BasisState
from virtualst.native_joint_operator_v001.dictionary import compile_joint_scenarios
from virtualst.native_joint_operator_v001.moments import compile_contrast_moments
from virtualst.native_joint_operator_v001.operator import solve_joint


class TestJointModel(unittest.TestCase):
    def _check_bounded_product_probe_and_shared_direct_adapter(self, mode):
        model = make_joint_model(mode)
        encoded = model.encode(make_cases()[0].image)
        r = model.config.probe_width
        assert encoded.z.shape == (encoded.hD.shape[0], 3 * r)
        local, square, product = encoded.z.split(r, dim=-1)
        context = torch.tanh(model.context_probe(torch.cat((encoded.context, encoded.geometry), dim=-1)))
        assert torch.equal(square, local.square())
        assert torch.equal(product, local * context)
        assert bool((encoded.z.abs() <= 1).all())
        assert model.costs["direct_adapter_calls"] == 1
        assert torch.equal(model.probe_from_encoded(encoded), encoded.z)
    
    def test_bounded_product_probe_and_shared_direct_adapter_query(self):
        self._check_bounded_product_probe_and_shared_direct_adapter('query')

    def test_bounded_product_probe_and_shared_direct_adapter_readout(self):
        self._check_bounded_product_probe_and_shared_direct_adapter('readout')

    def test_bounded_product_probe_and_shared_direct_adapter_direct(self):
        self._check_bounded_product_probe_and_shared_direct_adapter('direct')

    def test_common_named_initialization_and_caller_rng(self):
        before = torch.random.get_rng_state().clone()
        models = [make_joint_model(mode) for mode in ("query", "readout", "direct")]
        assert torch.equal(before, torch.random.get_rng_state())
        common = [{name: value for name, value in model.state_dict().items() if not name.startswith("encoder.")}
                  for model in models]
        assert common[0].keys() == common[1].keys() == common[2].keys()
        for name in common[0]:
            assert torch.equal(common[0][name], common[1][name]), name
            assert torch.equal(common[0][name], common[2][name]), name
        assert float(models[0].relation_readout.weight.square().sum()) > 0
        assert float(models[0].direct_adapter[2].weight.square().sum()) > 0
    
    def _check_one_operator_full_gene_axis_exact_null_with_live_beta_derivative(self, mode):
        model = make_joint_model(mode)
        encoded = model.encode(make_cases()[0].image)
        beta = torch.zeros((len(model.gene_ids), model.config.dimension), dtype=torch.float64, requires_grad=True)
        codes = model.codes_from_beta(beta)
        assert codes.shape == (1, len(model.gene_ids), model.config.code_width)
        assert torch.equal(codes, torch.zeros_like(codes))
        mean, direct = model.means_from_codes(encoded, codes)
        assert torch.equal(mean, direct)
        mean.sum().backward()
        assert beta.grad is not None and torch.isfinite(beta.grad).all()
        assert float(beta.grad.abs().sum()) > 0
        with self.assertRaisesRegex(ValueError, "axis"):
            model.means_from_codes(encoded, codes.expand(2, -1, -1))
    
    def test_one_operator_full_gene_axis_exact_null_with_live_beta_derivative_query(self):
        self._check_one_operator_full_gene_axis_exact_null_with_live_beta_derivative('query')

    def test_one_operator_full_gene_axis_exact_null_with_live_beta_derivative_readout(self):
        self._check_one_operator_full_gene_axis_exact_null_with_live_beta_derivative('readout')

    def test_all_modes_are_h_only_and_direct_has_empty_operator_axis(self):
        cases = make_cases()
        for mode in ("query", "readout", "direct"):
            model = make_compiled_joint(mode, cases)
            with self.assertRaises(TypeError): model.encode(cases[0])
            state = model.compiled_state
            assert state.training_patient_ids == tuple(model.preprocessing.metadata["training_patient_ids"])
            assert state.operator_ids == (() if mode == "direct" else (OPERATOR_ID,))
            assert state.codes.shape == (len(state.operator_ids), len(model.gene_ids), model.config.code_width)
            assert not hasattr(state, "patient_ids")
            mean = model.predict_mean(cases[0].image)
            assert mean.shape == (cases[0].image.n_supports, len(model.gene_ids))
            assert mean.dtype == torch.float64 and torch.isfinite(mean).all() and bool((mean >= 0).all())
    
    def test_pure_new_state_inventory_and_identity_reject_missing_head(self):
        model = make_joint_model()
        architecture = model.architecture()
        spec = prediction_state_spec(architecture)
        heads = {name: value for name, value in model.state_dict().items() if not name.startswith("encoder.")}
        assert set(spec) == set(heads)
        assert spec["phi.0.weight"]["shape"] == [model.config.width, model.config.dimension]
        assert spec["context_probe.weight"]["shape"] == [model.config.probe_width,
            model.config.width + len(model.geometry_feature_names)]
        assert prediction_identity_from_state(architecture, heads,
            model.encoder.selected_state_dict()) == model.prediction_identity()
        heads.pop("context_probe.bias")
        with self.assertRaisesRegex(ValueError, "names"):
            prediction_identity_from_state(architecture, heads, model.encoder.selected_state_dict())
        broken = dict(architecture, schema="virtualst.native_relation_model.v2")
        with self.assertRaises(ValueError): prediction_state_spec(broken)
    
    def test_warmup_flags_include_both_probe_streams_and_keep_direct_adapter_live(self):
        model = make_joint_model()
        canonical_flags_check(model)
        model.set_relation_learning(False)
        assert all(not p.requires_grad for p in model.probe_output.parameters())
        assert all(not p.requires_grad for p in model.context_probe.parameters())
        assert all(p.requires_grad for p in model.direct_adapter.parameters())
        with self.assertRaisesRegex(ValueError, "flags"): canonical_flags_check(model)
        model.set_relation_learning(True)
        canonical_flags_check(model)
    
    def test_compiled_flags_and_code_mutation_are_stale(self):
        model = make_compiled_joint()
        model.context_probe.bias.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "Stale"): model._check_compiled()
        model.context_probe.bias.requires_grad_(True)
        model._check_compiled()
        external = model.compiled_state.codes
        external.add_(1)
        assert not torch.equal(external, model.compiled_state.codes)
        with torch.no_grad(): model._compiled_state._codes.add_(1)
        with self.assertRaisesRegex(ValueError, "Stale"): model._check_compiled()
    
    def test_compiled_state_cannot_disguise_operator_as_patient(self):
        model = make_compiled_joint()
        state = model.compiled_state
        with self.assertRaises(ValueError):
            CompiledJointState(state.training_patient_ids, state.training_patient_ids, state.gene_ids,
                state.codes, state.available, state.model_identity, state.metadata)
        wrong = CompiledJointState(state.operator_ids, ("different_B",), state.gene_ids,
            state.codes, state.available, state.model_identity, state.metadata)
        with self.assertRaisesRegex(ValueError, "ancestry"): model.install_codes(wrong)
    
    def test_basis_uses_full_frozen_z_stable_B_anchors_and_exact_K1(self):
        cases = make_cases(); model = make_compiled_joint(cases=cases)
        versions = model._versions()
        basis = fit_h_basis(model, [case.image for case in reversed(cases)], anchors=3)
        assert basis.dimension == model.config.dimension
        assert versions == model._versions()
        repeated = fit_h_basis(model, [case.image for case in cases], anchors=3)
        assert np.array_equal(basis.mean, repeated.mean)
        assert np.array_equal(basis.anchors, repeated.anchors)
        assert basis.metadata["selected_anchor_ids"] == repeated.metadata["selected_anchor_ids"]
        constant = fit_h_basis(model, [case.image for case in cases], anchors=1)
        assert np.array_equal(constant.mean, np.zeros(model.config.dimension))
        assert np.array_equal(constant.scale, np.ones(model.config.dimension))
        assert np.array_equal(basis_values(constant, np.ones((5, model.config.dimension))), np.ones((5, 1)))
        with self.assertRaises(ValueError): fit_h_basis(model, [make_batch()], anchors=1)
        mean = basis.mean; mean += 100
        assert not np.array_equal(mean, basis.mean)
    
    def test_deletion_recomputes_entire_joint_code_and_retains_theta_B_ancestry(self):
        cases = make_cases(); model = make_compiled_joint(cases=cases)
        installed = model.compiled_state; versions = model._versions()
        manifest = block_manifest(cases)
        bank = compile_joint_scenarios(model, cases, manifest)
        assert bank.codes.shape[1:] == (1, len(model.gene_ids), model.config.code_width)
        assert bank.operator_ids == (OPERATOR_ID,)
        assert bank.training_patient_ids == installed.training_patient_ids
        assert np.array_equal(bank.codes[0], installed.codes.numpy())
        assert model.compiled_state.identity == installed.identity and model._versions() == versions
        first = bank.metadata["scenarios"][0]
        moments = compile_contrast_moments(model, cases, model.preprocessing,
            excluded_supports=first["excluded_supports"])
        assert moments.patient_ids == installed.training_patient_ids
        solved = solve_joint(moments, installed.training_patient_ids, config=model.config)
        with torch.no_grad(): expected = model.codes_from_beta(solved.beta).detach().cpu().numpy()
        assert np.array_equal(bank.codes[1], expected)
        assert "original B" in bank.metadata["interpretation"]
    
    def test_whole_patient_block_empty_gene_keeps_full_patient_denominator(self):
        cases = make_cases(); model = make_compiled_joint(cases=cases)
        manifest = {case.case_id: ["whole_patient"] * case.image.n_supports for case in cases}
        bank = compile_joint_scenarios(model, cases, manifest)
        for scenario in bank.metadata["scenarios"]:
            moments = compile_contrast_moments(model, cases, model.preprocessing,
                excluded_supports=scenario["excluded_supports"])
            p = moments.patient_ids.index(scenario["patient_id"])
            assert torch.equal(moments.n[p], torch.zeros_like(moments.n[p]))
            assert torch.equal(moments.operator_gram[p], torch.zeros_like(moments.operator_gram[p]))
            assert moments.patient_ids == model.compiled_state.training_patient_ids
    
    def _check_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning(self, mode):
        cases = make_cases(); predictor = make_joint_envelope(mode)
        model, basis = predictor.base_model, predictor.basis
        bank = compile_joint_scenarios(model, cases, block_manifest(cases))
        direct, branches, pi, costs = decompose_joint_batch(model, cases[0].image, bank, basis)
        assert branches.shape == (len(bank.scenario_ids), len(model.operator_ids), len(direct), len(model.gene_ids))
        assert pi.shape == (len(direct), basis.K)
        assert costs["base_encode_calls"] == 1
        zero = NativeJointOperatorPredictor(model, basis, np.zeros_like(predictor.coefficients),
            provenance=predictor.provenance)
        result = zero.predict_mean(cases[0].image)
        assert np.array_equal(result.numpy(), direct)
        assert zero.costs["last_prediction"]["conditional_reads"] == 0
        assert zero.costs["last_prediction"]["readout_conditional_calls"] == 0
        assert result.device.type == "cpu" and result.dtype == torch.float64
        architecture = zero.architecture()
        assert architecture["operator_ids"] == list(model.compiled_state.operator_ids)
        assert architecture["training_patient_ids"] == list(model.compiled_state.training_patient_ids)
        assert "reference_ids" not in architecture
        assert architecture_state_spec(architecture)["coefficients"]["shape"] == list(zero.coefficients.shape)
        owned = predictor.coefficients
        if owned.size:
            owned.fill(1)
            assert not np.array_equal(owned, predictor.coefficients)
        else:
            original_shape = owned.shape
            owned.resize((basis.K, 1, len(model.gene_ids)), refcheck=False)
            owned.fill(1)
            assert predictor.coefficients.shape == original_shape
            assert predictor.coefficients.size == 0
        all_genes = predictor.predict_mean(cases[0].image)
        subset = predictor.predict_mean(cases[0].image, gene_ids=tuple(reversed(model.gene_ids)))
        assert torch.equal(subset, all_genes.flip(1))
        with self.assertRaises(TypeError): predictor.predict_mean(cases[0])
    
    def test_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning_query(self):
        self._check_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning('query')

    def test_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning_readout(self):
        self._check_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning('readout')

    def test_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning_direct(self):
        self._check_predictor_decomposition_full_gene_chain_owned_state_and_zero_pruning('direct')

    def test_basis_and_scenarios_require_exact_current_B_input_and_deadline(self):
        model = make_compiled_joint(); cases = make_cases()
        with self.assertRaises(TimeoutError):
            fit_h_basis(model, [case.image for case in cases], anchors=1, deadline=-math.inf)
        with self.assertRaises(ValueError): compile_joint_scenarios(model, cases[:-1], block_manifest(cases))
        with self.assertRaises(ValueError): compile_joint_scenarios(model, cases, {})
        basis = fit_h_basis(model, [case.image for case in cases], anchors=1)
        bad = basis.metadata; bad["probe_width"] = model.config.probe_width
        with self.assertRaises(ValueError): BasisState(basis.mean, basis.scale, basis.anchors, bad)
    

if __name__ == '__main__':
    unittest.main()
