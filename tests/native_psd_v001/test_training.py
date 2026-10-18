"""Constructed finite-fit contracts; these arrays are not scientific data."""
from dataclasses import FrozenInstanceError
import inspect
import json
import unittest
from unittest.mock import patch

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_psd_v001 import training


CHECK_RECEIPTS = []


def _cases(zero_first_gene=False):
    data = [
        ("a", "pA", [[1., -.4], [.2, .8], [-.6, .1]], [0, 0, 1], [0, 1, 2], [.3, .7, 2.], 2,
         [[0., 3.], [4., float("nan")]]),
        ("a2", "pA", [[-.8, .5], [.7, -.2]], [0, 0], [0, 1], [.2, .3], 1, [[2., 0.]]),
        ("b", "pB", [[.1, -.9], [.9, .4]], [0, 0], [0, 1], [1., 2.], 1, [[6., 9.]]),
    ]
    cases = []
    for case_id, patient, H, row, col, weight, n, values in data:
        target = torch.tensor(values, dtype=torch.float64)
        if zero_first_gene:
            target[:, 0] = 0
        cases.append(AtomicCase(case_id, patient, torch.tensor(H, dtype=torch.float64),
            torch.tensor(row), torch.tensor(col), torch.tensor(weight, dtype=torch.float64),
            n, target, ~torch.isnan(target), feature_identity="constructed_training_basis_v001"))
    return cases


def _risk(cases, model, bank, enabled):
    sums, counts = {}, {}
    for case in cases:
        prediction = model.predict_mean(case.without_truth(), bank, reference_enabled=enabled)
        sums[case.patient_id] = sums.get(case.patient_id, 0.) + float((prediction[case.observed]-case.targets[case.observed]).square().sum())
        counts[case.patient_id] = counts.get(case.patient_id, 0) + int(case.observed.sum())
    return sum(sums[p] / counts[p] for p in counts) / len(counts)


class _VerificationClock:
    """Expire exactly after the second full candidate verification, before commit."""
    def __init__(self, stage="after_candidate_verification"):
        self.stage = stage
        self.verifications = 0
        self.expired = False

    def __call__(self):
        frame = inspect.currentframe().f_back
        if frame.f_code.co_name == "check" and frame.f_locals.get("stage") == self.stage:
            self.verifications += 1
            if self.verifications == 2:
                self.expired = True
        return 2. if self.expired else 0.


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fit(self, cases=None, expect_failure=False, **kwargs):
        options = dict(model_kwargs={"hidden": 2}, max_steps=0, outer_steps=0,
                       head_steps=0, seconds=10., head_seconds=2., seed=19)
        options.update(kwargs)
        result = training.fit_model(cases or _cases(), ("g0", "g1"), training.PSDControl(rho=.1), **options)
        CHECK_RECEIPTS.append(dict(test=self.id(), report=result.report))
        if not expect_failure:
            self.assertNotEqual(result.report["status"], "failed", result.report["failure"])
        return result

    def test_control_frozen_and_validation(self):
        control = training.PSDControl()
        with self.assertRaises(FrozenInstanceError):
            control.rho = 2.
        for values in ({"rho": 0.}, {"epsilon_rank": 0.}, {"nu": float("nan")}, {"reference_on_weight": 1.}):
            with self.assertRaises(ValueError):
                training.PSDControl(**values)
        json.dumps(control.__dict__, allow_nan=False)

    def test_original_patient_denominators_and_raw_mixture(self):
        cases = _cases()
        result = self.fit(cases, solver="factor_bp", reference_enabled=True)
        report, model = result.report, result.model
        self.assertEqual(report["original_observed_per_patient"], {"pA": 5, "pB": 2})
        self.assertEqual(report["original_observed_entries"], 7)
        self.assertEqual(report["anchor_density"], [2., 2.25])
        self.assertEqual(report["moment_compilations"], 6)
        self.assertEqual(report["adapter_forwards"], 3)
        self.assertEqual(report["reference_cache_builds"], 3)
        on = _risk(cases, model, result.bank, True)
        off = _risk(cases, model, result.bank, False)
        diag = report["last_diagnostics"]
        self.assertAlmostEqual(diag["on_native_raw_mse"], on, places=11)
        self.assertAlmostEqual(diag["off_native_raw_mse"], off, places=11)
        self.assertAlmostEqual(diag["mixture_native_raw_mse"], .8*on+.2*off, places=11)
        Q0 = torch.zeros_like(model.Q)
        Q0[:, 0, 0] = torch.tensor(report["anchor_density"])
        T = torch.diag_embed(torch.tensor(report["penalty_diagonal"], dtype=model.Q.dtype))
        regularizer = float((.5*.1*(model.Q-Q0).square().sum()+(T*model.Q).sum())/2)
        self.assertAlmostEqual(diag["objective"], .5*(.8*on+.2*off)+regularizer, places=11)
        self.assertTrue(all(row[0] == 0 for row in report["penalty_diagonal"]))
        self.assertEqual(report["head_solve_calls"], 0)
        self.assertIsNone(diag["mean_head_gap"])
        self.assertNotIn("anchor_density", model.fit_metadata)

    def test_unfloored_zero_anchor_and_common_full_rank_initialization(self):
        cases = _cases(zero_first_gene=True)
        profile = self.fit(cases, solver="profile", reference_enabled=False)
        factor = self.fit(cases, solver="factor_bp", reference_enabled=False)
        self.assertEqual(profile.report["anchor_density"][0], 0.)
        self.assertEqual(profile.report["initialization"], factor.report["initialization"])
        for left, right in zip(profile.model.adapter.parameters(), factor.model.adapter.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertTrue(torch.allclose(profile.model.Q, factor.model.Q, atol=1e-15, rtol=1e-15))
        self.assertTrue(bool((torch.linalg.eigvalsh(factor.model.Q) > 0).all()))
        for fit in (profile, factor):
            self.assertEqual(fit.report["bank_constructions"], 1)
            self.assertEqual(fit.report["reference_cache_builds"], 0)
            self.assertEqual(fit.report["posterior_count"], 0)

    def test_actual_tiny_profile_and_square_factor_updates(self):
        profile = self.fit(solver="profile", reference_enabled=True, head_steps=48, outer_steps=1)
        factor = self.fit(solver="factor_bp", reference_enabled=True, max_steps=2, head_steps=48)
        self.assertGreaterEqual(profile.report["head_solve_calls"], 2)
        self.assertGreater(profile.report["head_spectral_proposals"], 0)
        self.assertIsNotNone(profile.report["last_diagnostics"]["mean_head_gap"])
        self.assertEqual(profile.report["optimizer_constructions"], 0)
        self.assertEqual(profile.report["optimizer_attempts"], 0)
        self.assertEqual(factor.report["optimizer_attempts"], 2)
        self.assertEqual(factor.report["optimizer_executed"], 2)
        self.assertEqual(factor.report["optimizer_committed"], 2)
        self.assertEqual(factor.report["head_solve_calls"], 0)
        for entry in profile.report["outer_history"]:
            if entry["accepted"]:
                self.assertLessEqual(entry["candidate_objective"], entry["acceptance_threshold"])
        self.assertLessEqual(profile.report["old_head_refinements"], 1)
        self.assertLessEqual(profile.report["outer_attempts"], 6)
        json.dumps(profile.report, allow_nan=False)
        json.dumps(factor.report, allow_nan=False)

    def test_bp_candidate_verification_deadline_rolls_back_every_state(self):
        baseline = self.fit(solver="factor_bp", reference_enabled=False)
        captured = []
        AdamW = torch.optim.AdamW

        def optimizer(*args, **kwargs):
            created = AdamW(*args, **kwargs)
            captured.append(created)
            return created

        clock = _VerificationClock()
        with patch.object(training, "_clock", clock), patch.object(training.torch.optim, "AdamW", optimizer):
            result = self.fit(solver="factor_bp", reference_enabled=False, max_steps=1, seconds=1.)
        self.assertEqual(result.report["status"], "time_cap")
        self.assertEqual(result.report["expired_stage"], "after_candidate_verification")
        self.assertEqual(result.report["optimizer_attempts"], 1)
        self.assertEqual(result.report["optimizer_executed"], 1)
        self.assertEqual(result.report["optimizer_committed"], 0)
        self.assertEqual(clock.verifications, 2)
        self.assertTrue(all(result.report["optimizer_rollback_verified"].values()))
        self.assertEqual(captured[0].state_dict()["state"], {})
        for key, tensor in baseline.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, result.model.state_dict()[key]), key)
        self.assertEqual(result.report["last_diagnostics"], baseline.report["last_diagnostics"])
        self.assertEqual(result.report["latest_state"]["state_id"], 0)

    def test_profile_candidate_verification_deadline_preserves_saved_head(self):
        baseline = self.fit(solver="profile", reference_enabled=False, head_steps=12)
        clock = _VerificationClock()
        with patch.object(training, "_clock", clock):
            result = self.fit(solver="profile", reference_enabled=False, head_steps=12, outer_steps=1, seconds=1.)
        self.assertEqual(result.report["status"], "time_cap")
        self.assertEqual(result.report["expired_stage"], "after_candidate_verification")
        self.assertEqual(result.report["head_solve_calls"], 2)
        self.assertEqual(result.report["outer_attempts"], 1)
        self.assertEqual(result.report["outer_accepted"], 0)
        self.assertEqual(clock.verifications, 2)
        for key, tensor in baseline.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, result.model.state_dict()[key]), key)
        self.assertEqual(result.report["last_diagnostics"], baseline.report["last_diagnostics"])

    def test_nonfinite_adam_state_rolls_back_finite_parameter_proposal(self):
        captured, snapshots = [], []
        AdamW = torch.optim.AdamW

        def optimizer(*args, **kwargs):
            created = AdamW(*args, **kwargs)
            captured.append(created)
            snapshots.extend(p.detach().clone() for p in created.param_groups[0]["params"])
            original_step = created.step

            def poisoned_step(*step_args, **step_kwargs):
                returned = original_step(*step_args, **step_kwargs)
                self.assertTrue(all(bool(torch.isfinite(p).all()) for p in created.param_groups[0]["params"]))
                for state in created.state.values():
                    state["exp_avg_sq"].fill_(float("inf"))
                return returned

            created.step = poisoned_step
            return created

        with patch.object(training.torch.optim, "AdamW", optimizer):
            result = self.fit(solver="factor_bp", reference_enabled=False, max_steps=1, expect_failure=True)
        self.assertEqual(result.report["status"], "failed")
        self.assertIn("nonfinite Adam optimizer state", result.report["failure"])
        self.assertEqual(result.report["optimizer_transaction_starts"], 1)
        self.assertEqual(result.report["optimizer_attempts"], 1)
        self.assertEqual(result.report["optimizer_executed"], 1)
        self.assertEqual(result.report["optimizer_committed"], 0)
        self.assertTrue(all(result.report["optimizer_rollback_verified"].values()))
        self.assertEqual(captured[0].state_dict()["state"], {})
        for parameter, saved in zip(captured[0].param_groups[0]["params"], snapshots):
            self.assertTrue(torch.equal(parameter, saved))
            self.assertIsNone(parameter.grad)
        B0 = snapshots[-1]
        self.assertTrue(torch.equal(result.model.Q, B0 @ B0.transpose(-1, -2)))
        self.assertEqual(result.report["latest_state"]["state_id"], 0)


if __name__ == "__main__":
    unittest.main()
