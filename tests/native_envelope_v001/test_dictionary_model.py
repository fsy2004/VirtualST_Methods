"""Unexecuted NEW dictionary/basis/deployment contracts; ROOT runs after ALLSTOP."""
from copy import deepcopy
import math
import unittest
from unittest import mock

import numpy as np
import torch

from envelope_fixture import (block_manifest, make_batch, make_cases,
                              make_compiled_base, make_envelope)
from virtualst.native_envelope_v001.basis import BasisState, basis_values, fit_basis
from virtualst.native_envelope_v001.contracts import NativeTrainingCase, mix_native
from virtualst.native_envelope_v001.dictionary import compile_scenarios, _stable_moments
from virtualst.native_envelope_v001.model import (NativeEnvelopePredictor,
    architecture_state_spec, decompose_batch, prediction_identity_from_state)


class DictionaryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=make_cases()
        cls.model=make_compiled_base()
        cls.manifest=block_manifest(cls.cases)
        cls.bank=compile_scenarios(cls.model,cls.cases,cls.manifest)
        cls.basis=fit_basis(cls.model,[case.image for case in cls.cases],anchors=1)

    def test_canonical_exact_and_each_deletion_changes_only_its_reference(self):
        state=self.model.compiled_state
        np.testing.assert_array_equal(self.bank.codes[0],state.codes.numpy())
        np.testing.assert_array_equal(self.bank.available[0],state.available.numpy())
        self.assertEqual(self.bank.canonical_identity,state.identity)
        self.assertEqual(self.bank.scenario_ids[0],"canonical")
        self.assertEqual(len(self.bank.scenario_ids),1+sum(len(set(x)) for x in self.manifest.values()))
        for scenario in self.bank.codes[1:]:
            changed=[p for p in range(len(state.patient_ids)) if not np.array_equal(scenario[p],self.bank.codes[0,p])]
            self.assertEqual(len(changed),1)
            # Fixture has two supports per patient; deleting either block leaves
            # at most one observed support for every gene, hence exact zero.
            np.testing.assert_array_equal(scenario[changed[0]],0.)
        external=self.bank.codes; external.fill(88.)
        self.assertFalse(np.any(self.bank.codes==88.))

    def test_original_full_assay_ancestry_is_checked_before_deletion(self):
        case=self.cases[0]
        y=case.counts.clone(); y[0,0]+=1
        changed=NativeTrainingCase(case.image,case.gene_ids,y,case.observed.clone())
        with self.assertRaisesRegex(ValueError,"count/mask ancestry"):
            compile_scenarios(self.model,(changed,)+self.cases[1:],self.manifest)
        bad=deepcopy(self.manifest); bad[case.case_id]=["only_one"]
        with self.assertRaises(ValueError): compile_scenarios(self.model,self.cases,bad)
        image=make_batch(case.case_id,case.patient_id,n=case.image.n_supports,offset=.9)
        changed=NativeTrainingCase(image,case.gene_ids,case.counts.clone(),case.observed.clone())
        with self.assertRaisesRegex(ValueError,"image/geometry ancestry"):
            compile_scenarios(self.model,(changed,)+self.cases[1:],self.manifest)

    def test_new_observed_sets_use_stable_centering_and_true_nulls(self):
        x=np.array([[2.**50,7.],[2.**50+1,7.],[2.**50+2,7.]])
        y=np.array([[10.,3.],[12.,np.nan],[14.,3.]])
        mask=np.isfinite(y)
        a,v,c,available=_stable_moments(x,y,mask)
        np.testing.assert_array_equal(available,[[True,True]])
        self.assertEqual(c[0,0,0],4/3)
        self.assertEqual(v[0,0,0],2/3)
        np.testing.assert_array_equal(c[0,1],0.)
        np.testing.assert_array_equal(v[0,:,1],0.)
        _,_,c,available=_stable_moments(x[:1],y[:1],mask[:1])
        self.assertFalse(available.any());np.testing.assert_array_equal(c,0.)

    def test_constant_basis_has_no_probe_and_binds_only_original_B(self):
        with mock.patch.object(self.model,"probe",side_effect=AssertionError("K1 must not probe")):
            state=fit_basis(self.model,[case.image for case in self.cases],anchors=1)
        self.assertEqual(state.K,1);self.assertEqual(state.dimension,self.model.config.probe_width)
        self.assertEqual(state.metadata["dictionary_identity"],self.model.compiled_state.identity)
        np.testing.assert_array_equal(basis_values(state,np.zeros((3,state.dimension))),np.ones((3,1)))
        with self.assertRaises(ValueError):
            fit_basis(self.model,[make_batch("C","calibration")],anchors=1)
        metadata=state.metadata;metadata["B_images"].clear()
        self.assertTrue(state.metadata["B_images"])

    def test_farthest_basis_is_deterministic_and_uses_probe_u_half(self):
        def fake_probe(batch,**_):
            offset=0 if batch.patient_id==self.cases[0].patient_id else 10
            u=torch.tensor([[offset,0.],[offset+2,0.]],dtype=torch.float64)
            return torch.cat((u,u.square()),dim=1)
        with mock.patch.object(self.model,"probe",side_effect=fake_probe):
            a=fit_basis(self.model,[case.image for case in self.cases],anchors=8)
            b=fit_basis(self.model,[case.image for case in reversed(self.cases)],anchors=8)
        self.assertEqual(a.K,4);self.assertEqual(a.dimension,2)
        np.testing.assert_array_equal(a.mean,[6.,0.])
        np.testing.assert_array_equal(a.anchors,b.anchors)
        self.assertEqual(a.metadata["selected_anchor_ids"],b.metadata["selected_anchor_ids"])
        np.testing.assert_allclose(basis_values(a,np.array([[0.,0.],[12.,0.]])).sum(1),1.)

    def test_decomposition_one_encode_complete_native_branches_and_null_fallback(self):
        image=make_batch("new_H","new_patient",offset=.13)
        with mock.patch.object(self.model,"encode",wraps=self.model.encode) as encode:
            d,f,pi,costs=decompose_batch(self.model,image,self.bank,self.basis)
        self.assertEqual(encode.call_count,1)
        self.assertEqual(f.shape,(len(self.bank.scenario_ids),len(self.bank.reference_ids),2,len(self.bank.gene_ids)))
        np.testing.assert_array_equal(pi,np.ones((2,1)))
        self.assertEqual(costs["basis_probe_calls"],0)
        self.assertGreater(costs["dense_key_projection_rows"],0)
        self.assertGreater(costs["cpu_bridge_bytes"],0)
        with torch.no_grad():
            encoded=self.model.encode(image)
            for p in range(len(self.bank.reference_ids)):
                expected=self.model.means_from_codes(encoded,torch.from_numpy(self.bank.codes[0,p:p+1]))[0].numpy()
                np.testing.assert_allclose(f[0,p],expected,rtol=2e-14,atol=2e-14)
        for scenario in range(len(self.bank.scenario_ids)):
            for p in range(len(self.bank.reference_ids)):
                null=np.all(self.bank.codes[scenario,p]==0,axis=1)
                np.testing.assert_array_equal(f[scenario,p][:,null],d[:,null])

    def test_nonconstant_probe_reuses_encoded_image_state(self):
        state=fit_basis(self.model,[case.image for case in self.cases],anchors=2)
        image=make_batch("new_H2","new_patient2",offset=.21)
        with mock.patch.object(self.model,"encode",wraps=self.model.encode) as encode, \
             mock.patch.object(self.model,"probe",side_effect=AssertionError("no image probe replay")):
            _,_,pi,costs=decompose_batch(self.model,image,self.bank,state)
        self.assertEqual(encode.call_count,1)
        self.assertEqual(costs["basis_probe_calls"],int(state.K>1))
        np.testing.assert_allclose(pi.sum(1),1.)

    def test_canonical_uniform_matches_actual_frozen_query_and_readout_forward(self):
        image=make_batch("actual_base_comparison","outer",offset=.27)
        for mode in ("query","readout"):
            model=self.model if mode=="query" else make_compiled_base(mode)
            bank=self.bank if mode=="query" else compile_scenarios(model,make_cases(),block_manifest(make_cases()))
            basis=self.basis if mode=="query" else fit_basis(model,[case.image for case in make_cases()],anchors=1)
            _,branches,_,costs=decompose_batch(model,image,bank,basis)
            # Use the immutable base's real public prediction interface as the
            # comparator, rather than reimplementing its conditional formula.
            actual=model.predict_mean(image).detach().cpu().numpy()
            np.testing.assert_allclose(branches[0].mean(axis=0),actual,rtol=2e-14,atol=2e-14)
            self.assertEqual(costs["base_encode_calls"],1)

    def test_predictor_native_mixture_order_owned_state_and_H_only(self):
        predictor=make_envelope()
        image=make_batch("fresh","outer",offset=.17)
        base=predictor.base_model
        bank=compile_scenarios(base,make_cases(),block_manifest(make_cases()))
        d,f,pi,_=decompose_batch(base,image,bank,predictor.basis)
        expected=mix_native(d,f[0],pi,predictor.coefficients)
        order=list(reversed(predictor.gene_ids))
        value=predictor.predict_mean(image,gene_ids=order)
        self.assertEqual(value.device.type,"cpu");self.assertEqual(value.dtype,torch.float64)
        np.testing.assert_array_equal(value.numpy(),expected[:,::-1])
        coef=predictor.coefficients;coef.fill(0.)
        self.assertTrue(np.any(predictor.coefficients))
        arch=predictor.architecture();arch["provenance"]["B_case_ids"].clear()
        self.assertTrue(predictor.architecture()["provenance"]["B_case_ids"])
        self.assertEqual(prediction_identity_from_state(predictor.architecture(),predictor.coefficients,predictor.basis),predictor.prediction_identity())
        self.assertEqual(set(architecture_state_spec(predictor.architecture())),{"coefficients","basis.mean","basis.scale","basis.anchors"})
        with self.assertRaises(TypeError): predictor.predict_mean(make_cases()[0])
        with self.assertRaises(ValueError): predictor.predict_mean(image,gene_ids=["unknown"])

    def test_exact_zero_skips_conditional_reads_and_returns_exact_direct(self):
        base=make_compiled_base()
        basis=fit_basis(base,[case.image for case in make_cases()],anchors=1)
        example=make_envelope()
        predictor=NativeEnvelopePredictor(base,basis,np.zeros((1,len(base.compiled_state.patient_ids),len(base.gene_ids))),provenance=example.provenance)
        image=make_batch("zero","outer",offset=.31)
        with torch.no_grad(): direct=base.direct_mean(base.encode(image)).numpy()
        with mock.patch.object(base.relation_read,"forward",side_effect=AssertionError("zero branch must skip")), \
             mock.patch.object(base,"_probe_from_state",side_effect=AssertionError("K1 no probe")):
            value=predictor.predict_mean(image).numpy()
        np.testing.assert_array_equal(value,direct)
        self.assertEqual(predictor.costs["conditional_reads"],0)

    def test_joint_state_rejects_mutation_and_target_payload_provenance(self):
        predictor=make_envelope()
        with torch.no_grad(): predictor.base_model.count_bias.add_(.1)
        with self.assertRaises(ValueError): predictor.predict_mean(make_batch("stale","outer"))
        base=make_compiled_base(); basis=fit_basis(base,[case.image for case in make_cases()],anchors=1)
        prov=make_envelope().provenance;prov["counts"]=[[1]]
        with self.assertRaises(ValueError):
            NativeEnvelopePredictor(base,basis,np.zeros((1,2,4)),provenance=prov)
        expired=0.
        with self.assertRaises(TimeoutError): compile_scenarios(self.model,self.cases,self.manifest,deadline=expired)
        with self.assertRaises(TimeoutError): fit_basis(self.model,[case.image for case in self.cases],anchors=1,deadline=expired)

    def test_execution_flags_reject_mutated_and_unrestorable_dictionary_states(self):
        # These flags survive neither tensor hashes nor the old parameter-version
        # guard. Exercise the public predictor and initial construction seams.
        for name in ("count_bias", "encoder.backbone.blocks.11.linear.weight",
                     "encoder.backbone.blocks.0.linear.weight"):
            with self.subTest(parameter=name):
                predictor=make_envelope()
                base=predictor.base_model
                basis,coefficients,provenance=(predictor.basis,predictor.coefficients,
                                               predictor.provenance)
                parameter=dict(base.named_parameters())[name]
                parameter.requires_grad_(not parameter.requires_grad)
                with self.assertRaisesRegex(ValueError,"execution flags"):
                    predictor.predict_mean(make_batch("changed_flags","outer"))
                with self.assertRaisesRegex(ValueError,"execution flags"):
                    NativeEnvelopePredictor(base,basis,coefficients,provenance=provenance)


if __name__=="__main__": unittest.main()
