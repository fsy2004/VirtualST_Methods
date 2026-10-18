"""One finite expected-teacher head-learning discriminator, fixed lawful phi.

The fractional targets are working-score expected means, never AtomicCase count
observations. This NEW check runs exactly one convex solve and one full-square
factor Adam head run. No adapter/model/bank/scientific fit is constructed.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import unittest

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_psd_v001.moments import compile_moments
from virtualst.native_psd_v001.psd_solver import solve_psd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/method_construction_20261016/native_psd_v001/teacher_learning"
CONFIG = {
    "constructed_only": True, "fixed_phi": [[1., .25], [1., -.25], [1., .75], [1., -.75]],
    "working_score_expected_means": [1.25, 3.25],
    "teacher_Q_diagonal": [1., 4.], "best_pooled_native_mse": 1.,
    "weights": [.5, .5], "rho": .001, "c_trace": .1, "epsilon_anchor": .01,
    "epsilon_rank": 1e-6, "convex_max_steps": 512, "convex_seconds": 4.,
    "absolute_gap": 1e-9, "relative_gap": 1e-8,
    "factor_max_steps": 256, "factor_seconds": 4., "factor_lr": .05,
    "criterion": "Convex head improves both the fixed best-pooled MSE1.0 and its initial MSE; factor learning is UNKNOWN when no Adam update commits; factors themselves are not compared",
    "cpu_threads": 1,
}


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _pin(path):
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class TeacherLearningCheck(unittest.TestCase):
    def test_one_fixed_phi_expected_teacher_discriminator(self):
        torch.set_num_threads(1)
        OUT.mkdir(parents=True, exist_ok=True)
        result_path, ledger_path = OUT / "result_v001.json", OUT / "optimization_ledger_v001.jsonl"
        if result_path.exists() or ledger_path.exists():
            self.fail("This finite discriminator already has output; do not replay or overwrite it")
        started = time.perf_counter()
        def record(event):
            with ledger_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
        source_pins = [_pin(ROOT / "src/virtualst/native_psd_v001/moments.py"),
                       _pin(ROOT / "src/virtualst/native_psd_v001/psd_solver.py"), _pin(Path(__file__))]
        record({"event": "prospective_discriminator_start", "utc": datetime.now(timezone.utc).isoformat(),
                "config": CONFIG, "source_pins": source_pins})
        phi = torch.tensor(CONFIG["fixed_phi"], dtype=torch.float64)
        case = AtomicCase("expected-teacher", "invented-patient", phi.clone(),
                          torch.tensor([0, 0, 1, 1], dtype=torch.int64),
                          torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                          torch.full((4,), .5, dtype=phi.dtype), 2,
                          feature_identity="invented-lawful-bounded-phi")
        stats = compile_moments(case, phi, gene_count=1, reference_enabled=False)
        y = torch.tensor(CONFIG["working_score_expected_means"], dtype=phi.dtype).unsqueeze(-1)
        w = torch.full_like(y, .5)
        q = float(y.mean())
        rho = CONFIG["rho"]
        anchor = torch.diag(torch.tensor([q, 0.], dtype=phi.dtype)).unsqueeze(0)
        T = torch.diag(torch.tensor([0., .1*rho*(q+.01)], dtype=phi.dtype)).unsqueeze(0)
        initial = anchor + 1e-6*(q+.01)*torch.eye(2, dtype=phi.dtype).unsqueeze(0)
        teacher = torch.diag(torch.tensor([1., 4.], dtype=phi.dtype)).unsqueeze(0)
        torch.testing.assert_close(case.aggregate(phi)[0], case.aggregate(phi)[1], atol=0., rtol=0.)
        torch.testing.assert_close(stats.predict(teacher).T, y, atol=0., rtol=0.)
        self.assertIsNone(case.targets)
        self.assertEqual(float((y-y.mean()).square().mean()), 1.)
        def objective(Q):
            residual = stats.predict(Q).T - y
            return (.5*(w*residual.square()).sum() + .5*rho*(Q-anchor).square().sum() + (T*Q).sum())
        def diagnostics(Q):
            with torch.no_grad():
                value = objective(Q)
                prediction = stats.predict(Q).T
                if not bool(torch.isfinite(value)) or not bool(torch.isfinite(Q).all()):
                    return None
                return {"objective": float(value), "native_mse": float((prediction-y).square().mean()),
                        "Q": Q.detach().tolist(), "prediction": prediction.detach().tolist(),
                        "min_eigenvalue": float(torch.linalg.eigvalsh(Q).min())}
        initial_diagnostics = diagnostics(initial)
        record({"event": "initial_state", "q": q, "Q0": anchor.tolist(), "T": T.tolist(),
                "Qinit": initial.tolist(), "diagnostics": initial_diagnostics})
        record({"event": "convex_head_start", "max_steps": 512, "seconds": 4.})
        try:
            convex = solve_psd(stats, y, w, anchor, ridge=rho, penalty=T, initial=initial,
                               max_steps=512, seconds=4., absolute_gap=1e-9, relative_gap=1e-8,
                               normalizer=1.)
        except Exception as error:
            record({"event": "convex_head_exception", "type": type(error).__name__, "message": str(error)})
            raise
        # With exactly two weights .5 and G=1, saved weighted_raw_mse equals
        # native MSE. Reuse saved diagnostics, with no post-cap forward/eigensolve.
        convex_diag = {"objective": convex.report["objective"],
                       "native_mse": convex.report["weighted_raw_mse"],
                       "Q": convex.Q.tolist(), "prediction": None, "min_eigenvalue": None,
                       "diagnostic_source": "saved core report; unknown prediction/eigenvalue retained unknown"}
        record({"event": "convex_head_complete", "report": convex.report, "diagnostics": convex_diag})
        factor_started = time.perf_counter()
        B = torch.nn.Parameter(torch.linalg.cholesky(initial))
        optimizer = torch.optim.Adam([B], lr=.05, weight_decay=0.)
        with torch.no_grad():
            torch.testing.assert_close(B @ B.transpose(-1, -2), initial, atol=1e-15, rtol=1e-15)
        counters = {"optimizer_attempts": 0, "optimizer_executed": 0, "optimizer_committed": 0,
                    "rejections": 0, "deadline_rejections": 0, "nonfinite_rejections": 0}
        factor_history = []
        factor_status = "max_steps"
        latest = initial_diagnostics
        record({"event": "factor_head_start", "max_steps": 256, "seconds": 4., "lr": .05,
                "initial_diagnostics": latest, "full_square_factor": True, "regularizer_on_Q": True})
        for step in range(256):
            if time.perf_counter()-factor_started >= 4.:
                factor_status = "time_cap"
                break
            counters["optimizer_attempts"] += 1
            old_B = B.detach().clone()
            old_optimizer = copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            loss = objective(B @ B.transpose(-1, -2))
            loss.backward()
            if not bool(torch.isfinite(B.grad).all()) or not bool(torch.isfinite(loss)):
                counters["rejections"] += 1
                counters["nonfinite_rejections"] += 1
                factor_status = "nonfinite_gradient"
                break
            if time.perf_counter()-factor_started >= 4.:
                counters["rejections"] += 1
                counters["deadline_rejections"] += 1
                factor_status = "time_cap"
                break
            optimizer.step()
            counters["optimizer_executed"] += 1
            candidate = diagnostics(B @ B.transpose(-1, -2))
            expired = time.perf_counter()-factor_started >= 4.
            if candidate is None or expired:
                with torch.no_grad():
                    B.copy_(old_B)
                optimizer.load_state_dict(old_optimizer)
                counters["rejections"] += 1
                counters["deadline_rejections" if expired else "nonfinite_rejections"] += 1
                factor_status = "time_cap" if expired else "nonfinite_proposal"
                record({"event": "factor_proposal_rejected", "step": step, "status": factor_status,
                        "candidate_diagnostics": None if expired else candidate})
                break
            counters["optimizer_committed"] += 1
            latest = candidate
            entry = {"step": step, "elapsed_seconds": time.perf_counter()-factor_started,
                     "objective": latest["objective"], "native_mse": latest["native_mse"]}
            factor_history.append(entry)
            record({"event": "factor_commit", **entry})
        factor_elapsed = time.perf_counter()-factor_started
        factor_report = {"status": factor_status, **counters, "max_steps": 256, "lr": .05,
                         "seconds_limit": 4., "elapsed_seconds": factor_elapsed,
                         "initial_diagnostics": initial_diagnostics, "latest_complete_diagnostics": latest,
                         "history": factor_history, "gap": None,
                         "gap_qualification": "No convex certificate is claimed for the finite full-square factor Adam trajectory"}
        record({"event": "factor_head_complete", "report": factor_report})
        comparisons = {"convex_beats_best_pooled": convex_diag["native_mse"] < 1.,
                       "convex_improves_initial": convex_diag["native_mse"] < initial_diagnostics["native_mse"],
                       "factor_beats_best_pooled": latest["native_mse"] < 1.,
                       "factor_learning_status": ("UNKNOWN_no_committed_Adam_update" if not counters["optimizer_committed"]
                                                  else "learned" if latest["native_mse"] < initial_diagnostics["native_mse"]
                                                  else "no_observed_improvement"),
                       "convex_native_mse_reduction_vs_pooled": 1.-convex_diag["native_mse"],
                       "factor_native_mse_reduction_vs_pooled": 1.-latest["native_mse"]}
        result = {"schema": "virtualst.native_psd_teacher_learning.v001", "status": "COMPLETE_STOPPED",
                  "checks_passed": bool(comparisons["convex_beats_best_pooled"] and comparisons["convex_improves_initial"]),
                  "utc": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
                  "source_pins": source_pins, "initial_diagnostics": initial_diagnostics,
                  "convex": {"report": convex.report, "final_diagnostics": convex_diag},
                  "factor": factor_report, "comparisons": comparisons,
                  "accounting": {"head_optimization_objects": 2, "convex_solve_invocations": 1,
                                 "factor_Adam_runs": 1, "Adam_optimizer_constructions": 1,
                                 "Adam_optimizer_standalone_startup_seconds": None,
                                 "Adam_startup_timing_qualification": "Factor timer includes initialization, optimizer construction and control; separate constructor timing was not instrumented",
                                 "scientific_fits": 0, "neural_fits": 0,
                                 "fit_model_calls": 0, "model_constructions": 0, "bank_constructions": 0,
                                 "theta_adaptations": 0, "moment_compilations": 1,
                                 "original_input_reads": 0, "old_test_replays": 0,
                                 "elapsed_total_seconds": time.perf_counter()-started},
                  "qualification": "Fixed-phi working-score expected-teacher head learnability only; fractional means are not integer observations; no adapter, generalization or scientific utility claim; no tuning/rescue/replay"}
        _json(result_path, result)
        print(json.dumps({"result": str(result_path), "comparisons": comparisons,
                          "convex_status": convex.report["status"], "factor_status": factor_status,
                          "Adam": counters}, sort_keys=True))
        self.assertTrue(comparisons["convex_beats_best_pooled"])
        self.assertTrue(comparisons["convex_improves_initial"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
