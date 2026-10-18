"""Actual PMRI dense-versus-streamed gradient and joint finalization contracts."""
from pathlib import Path
from dataclasses import replace
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from relation_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases
from virtualst.native_relation_v001.contracts import NativeImageEncoder, NativeTrainingCase
from virtualst.native_relation_v001.model import NativeRelationModel, RelationConfig
from virtualst.native_relation_v001.preprocessing import fit_preprocessing, align_case
from virtualst.native_relation_v001.training import (
    FitConfig, fit_model, compile_codes, accumulate_gradients,
)
from virtualst.native_relation_v001.persistence import save_h_only, load_h_only


def cases_three_patients():
    original = make_cases()
    genes = original[0].gene_ids
    extra = (("c3", "p3", [[2., 4., 0., 6.], [5., 0., 3., 1.]]),
             ("c4", "p1", [[0., 8., 1., 2.]]))
    return original + tuple(NativeTrainingCase(make_batch(case, patient, n=len(y), offset=.13),
        genes, torch.tensor(y, dtype=torch.float64), torch.ones(len(y), 4, dtype=torch.bool))
        for case, patient, y in extra)


def model_for(preprocessing, mode="query", activate=True):
    model = NativeRelationModel(NativeImageEncoder(backbone_factory(BASE_REFERENCE),
        base_reference=BASE_REFERENCE), preprocessing,
        config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4, seed=31, mode=mode))
    if activate:
        with torch.no_grad():
            model.relation_readout.weight.copy_(torch.linspace(-.3, .4,
                model.relation_readout.weight.numel(), dtype=torch.float64).reshape_as(model.relation_readout.weight))
    return model


def dense_objective(model, cases, preprocessing, beta):
    """Independent full autograd reference; retains all small reference graphs."""
    patient_ids = tuple(sorted({case.patient_id for case in cases}))
    genes = len(preprocessing.gene_ids)
    zetas = {case.case_id: model.probe(case.image) for case in cases}
    for value in zetas.values():
        value.retain_grad()
    aa, vv, cc, available = [], [], [], []
    aligned = {case.case_id: align_case(case, preprocessing) for case in cases}
    denominators = {}
    for patient in patient_ids:
        selected = [case for case in cases if case.patient_id == patient]
        x = torch.cat([zetas[case.case_id] for case in selected])
        y = torch.cat([aligned[case.case_id][0] for case in selected])
        mask = torch.cat([aligned[case.case_id][1] for case in selected])
        denominators[patient] = int(mask.sum())
        a, v, c, flags = [], [], [], []
        for gene in range(genes):
            observed = mask[:, gene]
            if int(observed.sum()) < 2:
                zero = x.sum(0)*0
                a.append(zero); v.append(zero); c.append(zero); flags.append(False)
                continue
            features = x[observed]
            values = y[observed, gene].to(features.device)
            dx, dy = features-features[0], values-values[0]
            mean_dx = dx.mean(0)
            centered_x, centered_y = dx-mean_dx, dy-dy.mean()
            a.append(features[0]+mean_dx)
            v.append(centered_x.square().mean(0))
            c.append((centered_x*centered_y[:, None]).mean(0))
            flags.append(True)
        aa.append(torch.stack(a)); vv.append(torch.stack(v)); cc.append(torch.stack(c))
        available.append(flags)
    codes = model.codes_from_moments(torch.stack(aa), torch.stack(vv), torch.stack(cc),
        torch.tensor(available, dtype=torch.bool, device=model.encoder.compute_device))
    total = torch.zeros((), dtype=torch.float64)
    for case in cases:
        refs = [index for index, patient in enumerate(patient_ids) if patient != case.patient_id]
        full, direct = model.means_from_codes(model.encode(case.image), codes[refs])
        y, mask = aligned[case.case_id]
        errors = (full[mask]-y[mask]).square().sum()+beta*(direct[mask]-y[mask]).square().sum()
        total = total + errors/(len(patient_ids)*denominators[case.patient_id])/preprocessing.global_scale_squared
    return total, zetas


class TrainingTests(unittest.TestCase):
    def test_complete_streamed_gradient_matches_dense_reference(self):
        cases = cases_three_patients()
        pp = fit_preprocessing(cases, panel_size=4)
        dense, streamed = model_for(pp), model_for(pp)
        objective, zetas = dense_objective(dense, cases, pp, beta=.37)
        objective.backward()
        self.assertGreater(sum(float(value.grad.abs().sum()) for value in zetas.values()), 0.)
        caches = {case.case_id: streamed.encoder.prefix_cache(case.image) for case in cases}
        cost = {}
        info = accumulate_gradients(streamed, cases, pp, caches, beta=.37,
                                    deadline=time.monotonic()+30, costs=cost)
        self.assertAlmostEqual(info["objective"], float(objective.detach()), places=12)
        self.assertEqual(cost["query_case_backwards"], len(cases))
        self.assertEqual(cost["reference_vjp_case_backwards"], len(cases))
        dense_params = dict(dense.named_parameters())
        for name, parameter in streamed.named_parameters():
            expected = dense_params[name].grad
            if expected is None:
                self.assertIsNone(parameter.grad, name)
                continue
            self.assertIsNotNone(parameter.grad, name)
            if expected.dtype == torch.float32:
                torch.testing.assert_close(parameter.grad, expected, rtol=2e-4, atol=2e-9, msg=name)
            else:
                torch.testing.assert_close(parameter.grad, expected, rtol=1e-7, atol=2e-10, msg=name)
        selected = [p.grad for _, p in streamed.encoder.selected_named_parameters() if p.grad is not None]
        self.assertGreater(sum(float(g.abs().sum()) for g in selected), 0.)

    def test_one_finite_fit_compiles_same_state_and_roundtrips_new_h(self):
        cases = cases_three_patients()
        rng = torch.random.get_rng_state().clone()
        result = fit_model(cases, backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
            relation_config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4, seed=14),
            panel_size=4, config=FitConfig(seconds=60, warmup_steps=1, joint_steps=1, terminal_steps=1,
                                           weight_decay=0))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(result.report["status"], "MAX_STEPS", result.report)
        self.assertTrue(result.report["complete_predictor"])
        self.assertEqual(result.report["costs"]["committed_steps"], 3)
        self.assertEqual(result.report["costs"]["reference_vjp_case_backwards"], 2*len(cases))
        self.assertEqual(result.report["costs"]["final_code_compilations"], 1)
        state = result.model.compiled_state
        self.assertEqual(state.model_identity, result.model.prediction_identity())
        self.assertEqual(state.patient_ids, ("p1", "p2", "p3"))
        new_h = make_batch("new", "new_patient", offset=.29)
        expected = result.model.predict_mean(new_h)
        with tempfile.TemporaryDirectory(prefix="pmri_fitted_") as temporary:
            path = Path(temporary)/"predictor"
            save_h_only(result.model, path)
            loaded, _ = load_h_only(path, backbone_factory=backbone_factory)
            torch.testing.assert_close(loaded.predict_mean(new_h), expected, rtol=0, atol=0)
        self.assertEqual(result.report["steps"][-1]["direct_weight"], 0)

    def test_failed_final_compilation_returns_no_complete_predictor(self):
        # This is a finalization failure path, not a second training campaign.
        with patch("virtualst.native_relation_v001.training._schedule", return_value=iter(())), \
             patch("virtualst.native_relation_v001.training.compile_codes", side_effect=TimeoutError):
            result = fit_model(make_cases(), backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
                relation_config=RelationConfig(width=8, heads=2, probe_width=2, code_width=4), panel_size=4,
                config=FitConfig(seconds=30, warmup_steps=1, joint_steps=1, terminal_steps=1))
        self.assertIsNone(result.model)
        self.assertEqual(result.report["status"], "NO_COMPLETE_PREDICTOR")
        self.assertEqual(result.report["costs"]["committed_steps"], 0)
        self.assertIsNotNone(result.checkpoint)
        self.assertEqual(result.report["stopped_stage"], "final_code_compilation_deadline")

    def test_compiler_rejects_fitting_substitution_and_restores_failed_install(self):
        cases = make_cases()
        pp = fit_preprocessing(cases, panel_size=4)
        model = model_for(pp)
        caches = {case.case_id: model.encoder.prefix_cache(case.image) for case in cases}
        wrong = cases[0].counts.clone()
        wrong[0, 0] += 1
        changed = (replace(cases[0], counts=wrong), cases[1])
        with self.assertRaisesRegex(ValueError, "ancestry"):
            compile_codes(model, changed, pp, caches, deadline=time.monotonic()+30)
        image = replace(cases[0].image, local_views=cases[0].image.local_views+.2)
        changed = (replace(cases[0], image=image), cases[1])
        changed_caches = dict(caches)
        changed_caches[cases[0].case_id] = model.encoder.prefix_cache(image)
        with self.assertRaisesRegex(ValueError, "ancestry"):
            compile_codes(model, changed, pp, changed_caches, deadline=time.monotonic()+30)
        real_install = model.install_codes

        def expired_install(state):
            real_install(state)
            raise TimeoutError("Constructed post-install expiry")

        with patch.object(model, "install_codes", expired_install):
            with self.assertRaises(TimeoutError):
                compile_codes(model, cases, pp, caches, deadline=time.monotonic()+30)
        with self.assertRaisesRegex(ValueError, "No complete"):
            model.predict_mean(make_batch("new", "new_patient"))


if __name__ == "__main__":
    unittest.main()
