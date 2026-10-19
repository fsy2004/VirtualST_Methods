"""Independent dense gradients and actual invented control train/export contracts."""
from dataclasses import replace
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from control_fixture import (BASE_REFERENCE, backbone_factory, make_batch, make_cases,
    cases_three_patients, block_manifest, make_joint_model, joint_config)
from virtualst.native_joint_controls_v001.controls import (
    accumulate_control_gradients, initialize_fixed_codes)
from virtualst.native_joint_controls_v001.contracts import ControlFitConfig, SolverConfig
from virtualst.native_joint_controls_v001.calibration import ControlEnvelopeFitConfig, fit_control
from virtualst.native_joint_controls_v001.persistence import load_h_only
from virtualst.native_relation_v002.preprocessing import align_case
import virtualst.native_joint_controls_v001.calibration as calibration


def finite_config():
    return ControlEnvelopeFitConfig(seconds=150, base_config=ControlFitConfig(seconds=55,
        warmup_steps=1, joint_steps=1, terminal_steps=1, weight_decay=0.),
        solver_config=SolverConfig(ridge=.1, outer_steps=8, inner_steps=8, certificate_shrinks=4),
        basis_anchors=1)


def dense_objective(base, cases, kind, direct_weight, fixed=None):
    """Full autograd graph with independent BLOCK normal equations, no JCO solve/VJP."""
    patients = tuple(sorted({c.patient_id for c in cases})); P = len(patients)
    aligned = {c.case_id: align_case(c, base.preprocessing) for c in cases}
    denom = {p: sum(int(aligned[c.case_id][1].sum()) for c in cases if c.patient_id == p)
             for p in patients}
    grams = {}; crosses = {}; D = base.config.dimension
    if kind == 'joint_regression':
        probes = {c.case_id: base.probe(c.image) for c in cases}
        for p in patients:
            own = [c for c in cases if c.patient_id == p]
            z = torch.cat([probes[c.case_id] for c in own])
            y = torch.cat([aligned[c.case_id][0] for c in own])
            mask = torch.cat([aligned[c.case_id][1] for c in own])
            rows_G = []; rows_c = []
            for g in range(len(base.gene_ids)):
                selected = z[mask[:, g]]; target = y[mask[:, g], g]
                if len(selected) < 2:
                    rows_G.append(z.new_zeros((D, D)) + z.sum() * 0)
                    rows_c.append(z.new_zeros(D) + z.sum() * 0)
                else:
                    x = selected - selected[0]; x = x - x.mean(0)
                    e = target - target[0]; e = e - e.mean()
                    rows_G.append(x.T @ x / len(x)); rows_c.append((x * e[:, None]).sum(0) / len(x))
            grams[p] = torch.stack(rows_G); crosses[p] = torch.stack(rows_c)
    total = next(base.parameters()).new_zeros((), dtype=torch.float64)
    for p in patients:
        if kind == 'joint_regression':
            refs = [q for q in patients if q != p]; omega = 1 / len(refs)
            eye = torch.eye(D, dtype=torch.float64); zero = torch.zeros_like(eye)
            lam, tau = base.config.operator_ridge, base.config.operator_pooling
            betas = []
            for g in range(len(base.gene_ids)):
                blocks = [[(lam + tau) * eye] + [-omega * tau * eye for q in refs]]
                for i, q in enumerate(refs):
                    blocks.append([-omega * tau * eye] + [
                        omega * (grams[q][g] + tau * eye) if j == i else zero for j in range(len(refs))])
                normal = torch.cat([torch.cat(row, dim=1) for row in blocks], dim=0)
                rhs = torch.cat([torch.zeros(D, dtype=torch.float64)] + [omega * crosses[q][g] for q in refs])
                betas.append(torch.linalg.solve(normal, rhs)[:D])
            beta = torch.stack(betas)
        for case in [c for c in cases if c.patient_id == p]:
            encoded = base.encode(case.image); direct = base.direct_mean(encoded)
            if kind == 'joint_regression':
                mean = torch.relu(direct + encoded.z @ beta.T)
            else:
                mean = base.means_from_codes(encoded, fixed.unsqueeze(0))[0]
            y, mask = aligned[case.case_id]
            total = total + ((mean[mask] - y[mask]).square().sum()
                + direct_weight * (direct[mask] - y[mask]).square().sum()) / (P * denom[p] * base.global_scale_squared)
    return total


class ControlFitTests(unittest.TestCase):
    def test_full_model_and_live_fixed_code_gradients_match_independent_dense_graph(self):
        cases = tuple(sorted(cases_three_patients(), key=lambda c: (c.patient_id, c.case_id)))
        for kind in ('joint_regression', 'fixed_extra_read'):
            with self.subTest(kind=kind):
                dense = make_joint_model(cases=cases); streamed = make_joint_model(cases=cases)
                dense.eval(); streamed.eval()
                fixed_a = initialize_fixed_codes(dense) if kind == 'fixed_extra_read' else None
                fixed_b = initialize_fixed_codes(streamed) if kind == 'fixed_extra_read' else None
                expected = dense_objective(dense, cases, kind, .3, fixed_a); expected.backward()
                caches = {c.case_id: streamed.encoder.prefix_cache(c.image) for c in cases}; costs = {}
                actual = accumulate_control_gradients(streamed, cases, streamed.preprocessing, caches,
                    kind=kind, fixed_codes=fixed_b, direct_weight=.3, costs=costs)
                self.assertAlmostEqual(float(expected.detach()), actual['objective'], places=11)
                gradients = {name: p.grad for name, p in dense.named_parameters()}
                nonzero = 0
                for name, p in streamed.named_parameters():
                    reference = gradients[name]
                    if reference is None:
                        self.assertTrue(p.grad is None or not bool(p.grad.any()), name)
                    else:
                        self.assertIsNotNone(p.grad, name)
                        torch.testing.assert_close(p.grad, reference, rtol=3e-6, atol=3e-9, msg=name)
                        nonzero += int(bool(reference.abs().sum() > 0))
                self.assertGreater(nonzero, 10)
                if fixed_a is not None:
                    torch.testing.assert_close(fixed_a.grad, fixed_b.grad, rtol=3e-6, atol=3e-9)
                    self.assertGreater(float(fixed_b.grad.norm()), 0)
                    self.assertEqual(costs.get('episode_joint_solves', 0), 0)
                    self.assertEqual(costs.get('complete_reference_vjps', 0), 0)
                else:
                    self.assertEqual(costs['episode_joint_solves'], 3)
                    self.assertEqual(costs['complete_reference_vjps'], 1)

    def test_actual_three_step_regression_and_fixed_fits_export_same_and_fresh_H(self):
        cases = tuple(sorted(cases_three_patients(), key=lambda c: (c.patient_id, c.case_id)))
        B = tuple(c for c in cases if c.patient_id in ('p1', 'p2'))
        C = tuple(c for c in cases if c.patient_id == 'p3')
        # Common panel is defined from B, and supplied to independently fitted full-F control.
        from virtualst.native_relation_v002.preprocessing import fit_preprocessing
        panel = tuple(fit_preprocessing(B, panel_size=4).gene_ids)
        rng = torch.random.get_rng_state().clone()
        for kind in ('joint_regression', 'fixed_extra_read'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix='native_control_fit_') as tmp:
                destination = Path(tmp) / 'predictor'; predicted = set()
                original_forward = calibration.decompose_control_batch
                original_align = calibration.align_case
                def forward(dictionary, H, *args, **kwargs):
                    if H.case_id in {c.case_id for c in C}: predicted.add(H.case_id)
                    return original_forward(dictionary, H, *args, **kwargs)
                def align(case, *args, **kwargs):
                    if kind == 'joint_regression' and case.case_id in {c.case_id for c in C}:
                        self.assertEqual(predicted, {c.case_id for c in C})
                    return original_align(case, *args, **kwargs)
                with patch.object(calibration, 'decompose_control_batch', side_effect=forward), \
                        patch.object(calibration, 'align_case', side_effect=align):
                    result = fit_control(kind, cases, B_patient_ids=('p1', 'p2'), block_manifest=block_manifest(B),
                        backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
                        joint_config=joint_config(), panel_size=4, config=finite_config(),
                        panel_gene_ids=panel, export_directory=destination)
                self.assertTrue(result.report['complete_predictor'], result.report)
                self.assertEqual(result.report['base_fit']['costs']['committed_steps'], 3)
                dictionary = result.model.dictionary; base = dictionary.base_model
                self.assertIsNone(base._compiled_state)
                provenance = result.model.provenance
                self.assertEqual(provenance['B_patient_ids'], ['p1', 'p2'])
                self.assertEqual(provenance['F_patient_ids'], ['p1', 'p2', 'p3'])
                self.assertEqual(set(provenance['panel_gene_ids']), set(panel))
                if kind == 'joint_regression':
                    self.assertTrue(result.report['calibration']['strict'])
                    self.assertEqual(dictionary.training_patient_ids, ('p1', 'p2'))
                    self.assertEqual(provenance['C_patient_ids'], ['p3'])
                else:
                    self.assertEqual(dictionary.training_patient_ids, ('p1', 'p2', 'p3'))
                    self.assertEqual(provenance['C_patient_ids'], [])
                    self.assertTrue(np.all(result.model.coefficients == 1))
                    self.assertEqual(result.model.basis.K, 1)
                    costs = result.report['base_fit']['costs']
                    self.assertEqual(costs.get('episode_joint_solves', 0), 0)
                    self.assertEqual(costs.get('complete_reference_vjps', 0), 0)
                    self.assertEqual(result.report['base_fit']['extra_free_code_active_parameters'],
                        len(base.gene_ids) * base.config.code_width)
                    self.assertTrue(any(row.get('fixed_code_gradient_norm', 0) > 0
                        for row in result.report['base_fit']['steps'] if row['phase'] != 'warmup'))
                image = make_batch('fresh_control_H', 'never_fit', offset=.27)
                expected = result.model.predict_mean(image)
                restored, metadata = load_h_only(destination, backbone_factory=backbone_factory)
                torch.testing.assert_close(restored.predict_mean(image), expected, rtol=0, atol=0)
                self.assertEqual(restored.prediction_identity(), result.model.prediction_identity())
                output = Path(tmp) / 'fresh.npy'
                child = """
import sys,numpy as np,torch
torch.set_num_threads(1)
from control_fixture import backbone_factory,make_batch
from virtualst.native_joint_controls_v001.persistence import load_h_only
model,_=load_h_only(sys.argv[1],backbone_factory=backbone_factory)
np.save(sys.argv[2],model.predict_mean(make_batch('fresh_control_H','never_fit',offset=.27)).numpy(),allow_pickle=False)
"""
                fresh = subprocess.run([sys.executable, '-B', '-c', child, str(destination), str(output)],
                    env=os.environ.copy(), capture_output=True, text=True, timeout=60)
                self.assertEqual(fresh.returncode, 0, (fresh.stdout + fresh.stderr)[-6000:])
                np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected.numpy())
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))


if __name__ == '__main__': unittest.main()
