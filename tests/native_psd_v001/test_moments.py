"""NEW constructed moments checks; no original inputs or scientific fitting.

Every actual convex-head invocation is persisted immediately in an owned JSONL
ledger. Run this file with unittest/runpy and canonical PYTHONPATH=src.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import unittest

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_psd_v001.moments import (
    NativeMoments, compile_moments, concatenate_moments, native_cotangent,
)
from virtualst.native_psd_v001.psd_solver import solve_psd


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "work/method_construction_20261016/native_psd_v001/moments"
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
LEDGER = EVIDENCE / f"checks_{STAMP}_solver_calls.jsonl"
SOLVES = []


def _record(record):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")


def setUpModule():
    torch.set_num_threads(1)
    paths = [Path(__file__), ROOT / "src/virtualst/native_psd_v001/moments.py",
             ROOT / "src/virtualst/native_psd_v001/psd_solver.py"]
    _record({"event": "suite_start", "constructed_only": True, "cpu_threads": torch.get_num_threads(),
             "pins": [{"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "bytes": path.stat().st_size} for path in paths]})


def tearDownModule():
    _record({"event": "suite_end", "actual_head_calls": len(SOLVES),
             "attempted_iterations": sum(row["attempted_iterations"] for row in SOLVES),
             "executed_spectral_proposals": sum(row["executed_spectral_proposals"] for row in SOLVES),
             "committed_iterations": sum(row["committed_iterations"] for row in SOLVES),
             "restarts": sum(row["restarts"] for row in SOLVES)})
    print(f"MOMENTS_SOLVER_LEDGER={LEDGER}")


def _solve(name, stats, targets, weights, anchor, rho, penalty):
    _record({"event": "head_start", "name": name, "max_steps": 2500, "seconds_limit": 4.0,
             "absolute_gap": 1e-13, "relative_gap": 0.0, "normalizer": targets.shape[1]})
    started = time.perf_counter()
    try:
        result = solve_psd(stats, targets, weights, anchor, ridge=rho, penalty=penalty,
                           max_steps=2500, seconds=4.0, absolute_gap=1e-13,
                           relative_gap=0.0, normalizer=targets.shape[1])
    except Exception as error:
        _record({"event": "head_exception", "name": name, "type": type(error).__name__,
                 "message": str(error), "elapsed_seconds": time.perf_counter() - started})
        raise
    SOLVES.append(result.report)
    _record({"event": "head_complete", "name": name, "report": result.report})
    return result


def _case(phi, row, col, weight, n, targets=None, observed=None, label="fixture"):
    return AtomicCase(label, "invented-patient", phi.detach().clone(),
                      torch.tensor(row, dtype=torch.int64), torch.tensor(col, dtype=torch.int64),
                      torch.tensor(weight, dtype=phi.dtype), n, targets, observed,
                      feature_identity="invented-common-basis")


def _explicit(case, phi, v, ref):
    G = 2 if v is None else v.shape[1]
    blocks = []
    for g in range(G):
        z = phi if not ref else torch.cat((phi, torch.zeros_like(phi[:, :1]) if v is None else v[:, g:g+1]), dim=1)
        blocks.append(case.aggregate(z[:, :, None] * z[:, None, :]))
    return torch.stack(blocks)


def _objective(stats, Q, y, w, anchor, rho, T):
    e = stats.predict(Q).T - y
    return .5 * (w * e.square()).sum() + .5 * rho * (Q - anchor).square().sum() + (T * Q).sum()


def _dual_gap(stats, Q, y, w, anchor, rho, T):
    alpha = (w * (stats.predict(Q).T - y)).T
    matrix = anchor - (stats.adjoint(alpha) + T) / rho
    values, vectors = torch.linalg.eigh(matrix)
    positive = (vectors * values.clamp_min(0).unsqueeze(-2)) @ vectors.transpose(-1, -2)
    dual = (-(y.T * alpha).sum() - .5 * (alpha.square() / w.T).sum()
            - .5 * rho * positive.square().sum() + .5 * rho * anchor.square().sum())
    return _objective(stats, Q, y, w, anchor, rho, T) - dual


class NativeMomentTests(unittest.TestCase):
    def fixture(self):
        phi = torch.tensor([[1., -.6, .2], [1., .3, -.4], [1., .7, .1], [1., -.2, .5]], dtype=torch.float64)
        y = torch.tensor([[0., float("nan")], [5., 2.], [float("nan"), 0.]], dtype=phi.dtype)
        observed = torch.isfinite(y)
        case = _case(phi, [0, 0, 1, 1, 1, 2, 2], [0, 1, 1, 2, 3, 0, 3],
                     [.2, 1.1, .7, .1, .9, 2.0, .3], 3, y, observed)
        v = torch.tensor([[.1, .8], [.5, .3], [.9, .4], [.2, .7]], dtype=phi.dtype)
        return case, phi, v

    def test_native_atomic_equivalence_overlap_unequal_masks_and_off_dimension(self):
        case, phi, v = self.fixture()
        phi.requires_grad_(True)
        on = compile_moments(case, phi, v, gene_count=2, reference_enabled=True, gene_chunk=1, edge_chunk=2)
        explicit = _explicit(case, phi, v, True)
        B = torch.arange(1., 33., dtype=phi.dtype).reshape(2, 4, 4) / 13
        Q = B @ B.transpose(-1, -2)
        torch.testing.assert_close(on.predict(Q), torch.einsum("gnab,gab->gn", explicit, Q))
        atom_means = []
        for g in range(2):
            z = torch.cat((phi, v[:, g:g+1]), dim=1)
            atom_means.append(1e-8 + torch.einsum("ja,ab,jb->j", z, Q[g], z))
        native = case.aggregate(torch.stack(atom_means, dim=1))
        torch.testing.assert_close(native, on.predict(Q).T + 1e-8 * case.row_mass[:, None])
        self.assertTrue(bool((native > 0).all()))
        self.assertEqual(int(case.observed.sum()), 4)
        self.assertEqual(float(case.targets[0, 0]), 0.)
        self.assertTrue(bool(torch.isnan(case.targets[~case.observed]).all()))
        self.assertFalse(on.C.requires_grad or on.t.requires_grad or on.u.requires_grad)
        off = compile_moments(case, phi, None, gene_count=2, reference_enabled=True, edge_chunk=1)
        direct = compile_moments(case, phi, object(), gene_count=2, reference_enabled=False, edge_chunk=3)
        self.assertEqual(off.shape, (2, 3, 4, 4))
        self.assertTrue(bool((off.t == 0).all() and (off.u == 0).all()))
        torch.testing.assert_close(off.predict(Q), direct.predict(Q[:, :3, :3]))
        joined = concatenate_moments((on, off))
        torch.testing.assert_close(joined.predict(Q), torch.cat((on.predict(Q), off.predict(Q)), dim=1))
        C = on.C.clone()
        detached_copy = NativeMoments(C, on.t, on.u, gene_count=2, reference_enabled=True)
        C.zero_()
        torch.testing.assert_close(detached_copy.C, on.C)

    def test_operator_adjoint_norm_and_no_iteration_revalidation(self):
        case, phi, v = self.fixture()
        generator = torch.Generator().manual_seed(19)
        for ref in (False, True):
            operator = compile_moments(case, phi, v, gene_count=2, reference_enabled=ref, gene_chunk=1, edge_chunk=1)
            S = _explicit(case, phi, v, ref)
            Q = torch.randn((2, operator.shape[-1], operator.shape[-1]), generator=generator, dtype=phi.dtype)
            R = torch.randn((2, 3), generator=generator, dtype=phi.dtype)
            operator.validate = lambda: (_ for _ in ()).throw(AssertionError("head product revalidated state"))
            torch.testing.assert_close(operator.predict(Q), (S * Q[:, None]).sum((-2, -1)))
            torch.testing.assert_close(operator.adjoint(R), (S * R[:, :, None, None]).sum(1))
            torch.testing.assert_close((operator.predict(Q) * R).sum(), (Q * operator.adjoint(R)).sum())
            torch.testing.assert_close(operator.frobenius_squared(), S.square().sum((-2, -1)))
        with self.assertRaises(ValueError):
            concatenate_moments(())
        with self.assertRaises(ValueError):
            NativeMoments(torch.ones((2, 2, 3)), gene_count=2)

    def test_cotangent_autograd_finite_difference_and_boundary_Q(self):
        case, original, v = self.fixture()
        coefficients = torch.tensor([[.3, -.2], [.4, .1], [-.7, .5]], dtype=original.dtype)
        for ref, off in ((False, False), (True, False), (True, True)):
            phi = original.clone().requires_grad_(True)
            k = phi.shape[1] + int(ref)
            # Deliberately singular PSD heads test the boundary derivative too.
            B = torch.arange(1., 2*k*2+1, dtype=phi.dtype).reshape(2, k, 2) / 10
            Q = B @ B.transpose(-1, -2)
            ref_values = None if off or not ref else v
            S = _explicit(case, phi, ref_values, ref)
            loss = (coefficients.T * (S * Q[:, None]).sum((-2, -1))).sum()
            expected, = torch.autograd.grad(loss, phi)
            actual = native_cotangent(case, phi, ref_values, Q, coefficients, gene_chunk=1, edge_chunk=2)
            torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
            self.assertFalse(actual.requires_grad)
            direction = torch.arange(1., phi.numel()+1, dtype=phi.dtype).reshape_as(phi) / phi.numel()
            def value(candidate):
                stats = compile_moments(case, candidate, ref_values, gene_count=2, reference_enabled=ref,
                                        gene_chunk=1, edge_chunk=2)
                return (coefficients.T * stats.predict(Q)).sum()
            h = 1e-6
            difference = (value(phi.detach()+h*direction) - value(phi.detach()-h*direction))/(2*h)
            torch.testing.assert_close((actual * direction).sum(), difference, atol=2e-8, rtol=2e-8)

    def test_tiny_interior_head_independent_normal_equations_and_dual_gap(self):
        X = torch.tensor([[1., 1.], [1., 4.]], dtype=torch.float64)
        stats = NativeMoments(torch.diag_embed(X), gene_count=1)
        y = torch.tensor([[2.], [5.]], dtype=X.dtype)
        w = torch.tensor([[.4], [.6]], dtype=X.dtype)
        anchor = torch.diag(torch.tensor([3.5, 0.], dtype=X.dtype)).unsqueeze(0)
        T = torch.diag(torch.tensor([0., .13], dtype=X.dtype)).unsqueeze(0)
        rho = .7
        diagonal = torch.linalg.solve(X.T @ (w * X) + rho * torch.eye(2, dtype=X.dtype),
                                     X.T @ (w * y).squeeze(-1) + rho * anchor[0].diagonal() - T[0].diagonal())
        self.assertTrue(bool((diagonal > 0).all()))
        optimum = torch.diag(diagonal).unsqueeze(0)
        solved = _solve("interior_diagonal_independent_normal_equations", stats, y, w, anchor, rho, T)
        self.assertEqual(solved.report["status"], "certified_gap")
        torch.testing.assert_close(solved.Q, optimum, atol=4e-7, rtol=4e-7)
        error = float(_objective(stats, solved.Q, y, w, anchor, rho, T) - _objective(stats, optimum, y, w, anchor, rho, T))
        dual_gap = float(_dual_gap(stats, solved.Q, y, w, anchor, rho, T))
        self.assertGreaterEqual(error, -1e-12)
        self.assertLessEqual(error, solved.report["global_head_gap_upper"] + 1e-12)
        self.assertGreaterEqual(dual_gap, -1e-12)
        self.assertLessEqual(error, dual_gap + 1e-12)

    def test_psd_boundary_head_and_envelope_partial_independent_closed_form(self):
        base = torch.tensor([[1., 1.], [1., -1.], [1., 2.], [1., -2.]], dtype=torch.float64)
        case = _case(base, [0, 0, 1, 1], [0, 1, 2, 3], [.5, .5, .5, .5], 2, label="boundary")
        y = torch.tensor([[0.], [8.]], dtype=base.dtype)
        w = torch.ones_like(y)
        anchor = torch.diag(torch.tensor([4., 0.], dtype=base.dtype)).unsqueeze(0)
        T = torch.diag(torch.tensor([0., .1], dtype=base.dtype)).unsqueeze(0)
        rho = .2
        theta = torch.tensor(1., dtype=base.dtype, requires_grad=True)
        phi = torch.stack((base[:, 0], theta * base[:, 1]), dim=1)
        stats = compile_moments(case, phi, gene_count=1)
        def exact(candidate):
            s = candidate.square() * torch.tensor([1., 4.], dtype=base.dtype)
            q = ((s * y[:, 0]).sum() - .1)/(s.square().sum() + rho)
            # KKT at diag(0,q): positive intercept gradient and zero slope gradient.
            g0 = (s*q-y[:, 0]).sum() - rho*4
            self.assertGreater(float(g0), 0.)
            self.assertGreater(float(q), 0.)
            Q = torch.diag(torch.stack((q*0, q))).unsqueeze(0)
            trial_phi = torch.stack((base[:, 0], candidate * base[:, 1]), dim=1)
            trial_stats = compile_moments(case, trial_phi, gene_count=1)
            return Q, _objective(trial_stats, Q, y, w, anchor, rho, T)
        optimum, optimum_value = exact(theta.detach())
        solved = _solve("PSD_boundary_closed_form_and_envelope", stats, y, w, anchor, rho, T)
        self.assertEqual(solved.report["status"], "certified_gap")
        torch.testing.assert_close(solved.Q, optimum, atol=3e-7, rtol=3e-7)
        self.assertAlmostEqual(float(torch.linalg.eigvalsh(solved.Q)[0, 0]), 0., places=12)
        error = float(_objective(stats, solved.Q, y, w, anchor, rho, T) - optimum_value)
        gap = float(_dual_gap(stats, solved.Q, y, w, anchor, rho, T))
        self.assertLessEqual(error, solved.report["global_head_gap_upper"] + 1e-12)
        self.assertLessEqual(error, gap + 1e-12)
        coefficients = w * (stats.predict(solved.Q).T - y)
        cotangent = native_cotangent(case, phi, None, solved.Q, coefficients, edge_chunk=1)
        partial, = torch.autograd.grad(phi, theta, grad_outputs=cotangent)
        h = 1e-5
        finite_difference = (exact(theta.detach()+h)[1]-exact(theta.detach()-h)[1])/(2*h)
        torch.testing.assert_close(partial, finite_difference, atol=3e-6, rtol=3e-6)
        _record({"event": "boundary_envelope_check", "partial": float(partial),
                 "exact_profile_finite_difference": float(finite_difference),
                 "head_gap": solved.report["global_head_gap_upper"],
                 "qualification": "partial at the actual saved approximate head; independently checked closed-form PSD-boundary optimum"})

    def test_same_pool_covariance_teacher_and_higher_order_losing_regime(self):
        phi = torch.tensor([[1., 1.], [1., -1.], [1., 2.], [1., -2.]], dtype=torch.float64)
        case = _case(phi, [0, 0, 1, 1], [0, 1, 2, 3], [.5, .5, .5, .5], 2, label="covariance")
        stats = compile_moments(case, phi, gene_count=1)
        pooled = case.aggregate(phi) / case.row_mass[:, None]
        torch.testing.assert_close(pooled[0], pooled[1])
        Q = torch.diag(torch.tensor([1., 2.], dtype=phi.dtype)).unsqueeze(0)
        y = case.aggregate(1 + 2*phi[:, 1].square())
        torch.testing.assert_close(stats.predict(Q)[0], y)
        # Full square B represents exactly the same forward family.
        B = torch.diag(torch.tensor([1., 2.**.5], dtype=phi.dtype)).unsqueeze(0)
        torch.testing.assert_close(stats.predict(B @ B.transpose(-1, -2))[0], y)
        best_pooled_mse = float((y - y.mean()).square().mean())
        self.assertEqual(best_pooled_mse, 9.)
        root2 = 2.**.5
        higher = torch.tensor([[1., 1.], [1., -1.], [1., root2], [1., 0.], [1., 0.], [1., -root2]], dtype=phi.dtype)
        losing_case = _case(higher, [0, 0, 1, 1, 1, 1], list(range(6)), [.5, .5, .25, .25, .25, .25], 2, label="higher-order")
        losing = compile_moments(losing_case, higher, gene_count=1)
        torch.testing.assert_close(losing.C[0], losing.C[1])
        higher_y = losing_case.aggregate(1 + higher[:, 1].pow(4))
        torch.testing.assert_close(higher_y, torch.tensor([2., 3.], dtype=phi.dtype))
        self.assertAlmostEqual(float((higher_y-higher_y.mean()).square().mean()), .25)
        _record({"event": "constructed_representation_discriminator", "quadratic_native_mse": 0.,
                 "same_pool_best_constant_mse": best_pooled_mse,
                 "same_second_moments_fourth_order_teacher_irreducible_mse": .25,
                 "qualification": "algebraic family discriminator and same-forward factor representation, not a trained scientific utility result"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
