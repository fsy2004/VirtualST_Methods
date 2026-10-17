"""Constructed-only numerical contracts; no data or scientific fit."""
import math
import unittest
from unittest.mock import patch

import torch

from virtualst.method_construction_20261016.relative_moment_v001 import balance as module
from virtualst.method_construction_20261016.relative_moment_v001.balance import (
    BalanceError, BalanceOptions, balance_log, balanced_log_probability, implicit_project,
)


def tensor(value, **kwargs):
    return torch.tensor(value, dtype=torch.float64, **kwargs)


class BalanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.B = tensor([[.4, -.7, .2], [-.1, .6, -.4]])
        self.r, self.s = tensor([.35, .65]), tensor([.2, .45, .35])
        self.tight = BalanceOptions(tolerance=1e-13, solve_tolerance=1e-10)

    def test_rectangular_probability_margins_and_gauge(self):
        ledger = {}
        result = balance_log(self.B, self.r, self.s, self.tight, ledger)
        self.assertEqual(result.status, "CONVERGED")
        self.assertTrue(bool((result.P > 0).all()))
        torch.testing.assert_close(result.P.sum(1), self.r, atol=1e-13, rtol=0)
        torch.testing.assert_close(result.P.sum(0), self.s, atol=1e-13, rtol=0)
        shifted = self.B + tensor([3., -2.])[:, None] + tensor([1.1, -.4, 2.])[None, :]
        other = balance_log(shifted, self.r, self.s, self.tight)
        torch.testing.assert_close(result.logP, other.logP, atol=1e-12, rtol=0)
        self.assertFalse(result.P.requires_grad)
        self.assertEqual(ledger["balanced_calls"], 1)
        self.assertEqual(ledger["balancing_sweeps"], result.sweeps)
        self.assertEqual(set(result.cost), set(ledger))

    def test_arbitrary_upstream_gradient_finite_difference(self):
        B = self.B.clone().requires_grad_()
        F = tensor([[.3, -1.7, .6], [2.1, -.2, -.4]])
        ledger = {}
        (balanced_log_probability(B, self.r, self.s, self.tight, ledger) * F).sum().backward()
        numerical = torch.zeros_like(B)
        step = 1e-5
        for i in range(2):
            for j in range(3):
                perturbation = torch.zeros_like(B)
                perturbation[i, j] = step
                plus = balance_log(self.B + perturbation, self.r, self.s, self.tight).logP
                minus = balance_log(self.B - perturbation, self.r, self.s, self.tight).logP
                numerical[i, j] = ((plus - minus) * F).sum() / (2 * step)
        torch.testing.assert_close(B.grad, numerical, atol=3e-9, rtol=2e-8)
        self.assertEqual(ledger["adjoint_solves"], 1)
        torch.testing.assert_close(B.grad.sum(0), torch.zeros(3, dtype=torch.float64), atol=1e-10, rtol=0)
        torch.testing.assert_close(B.grad.sum(1), torch.zeros(2, dtype=torch.float64), atol=1e-10, rtol=0)

    def test_independent_two_by_two_odds_derivative(self):
        # x is fixed independently by row/column margins and the scalar odds.
        r, s = tensor([.4, .6]), tensor([.65, .35])
        theta = .7
        lo, hi = max(0., .4 + .65 - 1), min(.4, .65)
        for _ in range(100):
            x = (lo + hi) / 2
            odds = x * (1 - .4 - .65 + x) / ((.4 - x) * (.65 - x))
            if odds < math.exp(theta):
                lo = x
            else:
                hi = x
        x = (lo + hi) / 2
        expected = tensor([[x, .4 - x], [.65 - x, 1 - .4 - .65 + x]])
        B = tensor([[theta, 0], [0, 0]], requires_grad=True)
        F = tensor([[.9, -.3], [.2, 1.4]])
        logP = balanced_log_probability(B, r, s, self.tight)
        torch.testing.assert_close(logP.exp(), expected, atol=1e-12, rtol=0)
        (F * logP).sum().backward()
        dx = 1 / (1 / x + 1 / expected[1, 1] + 1 / (.4 - x) + 1 / (.65 - x))
        analytic = dx * (F[0, 0] / x - F[0, 1] / (.4 - x)
                         - F[1, 0] / (.65 - x) + F[1, 1] / expected[1, 1])
        self.assertAlmostEqual(float(B.grad[0, 0]), float(analytic), places=10)

    def test_batch_gradient_and_zero_information_edge_retained(self):
        B = torch.stack((self.B, -.6 * self.B)).requires_grad_()
        rs = torch.stack((self.r, tensor([.7, .3])))
        ss = torch.stack((self.s, tensor([.4, .2, .4])))
        F = torch.stack((tensor([[1., -.2, .8], [-.5, .4, .3]]), torch.zeros_like(self.B)))
        ledger = {}
        (balanced_log_probability(B, rs, ss, self.tight, ledger) * F).sum().backward()
        expected = implicit_project(balance_log(self.B, self.r, self.s, self.tight).P,
                                    F[0], self.r, self.s, self.tight)
        torch.testing.assert_close(B.grad[0], expected, atol=1e-12, rtol=0)
        self.assertTrue(torch.equal(B.grad[1], torch.zeros_like(self.B)))
        self.assertEqual(B.grad.shape, B.shape)
        self.assertEqual(ledger["balanced_calls"], 2)
        self.assertEqual(ledger["adjoint_solves"], 1)
        shared = balance_log(B, self.r, self.s, self.tight)
        torch.testing.assert_close(shared.P.sum(2), self.r.expand(2, -1), atol=1e-13, rtol=0)

    def test_true_margin_score_and_local_nuisance_orthogonality(self):
        true = balance_log(self.B, self.r, self.s, self.tight).P
        zero = implicit_project(true, -true, self.r, self.s, self.tight)
        self.assertLess(float(zero.abs().max()), 1e-12)
        errors = []
        for eps in (1e-3, 5e-4):
            r = self.r + eps * tensor([1., -1.])
            s = self.s + eps * tensor([.5, -.8, .3])
            P = balance_log(self.B, r, s, self.tight).P
            errors.append(float(implicit_project(P, -true, r, s, self.tight).norm()))
        self.assertGreater(errors[1], 1e-10)
        self.assertGreater(errors[0] / errors[1], 3.8)
        self.assertLess(errors[0] / errors[1], 4.2)

    def test_wrong_uniform_margin_bias_is_retained(self):
        q = .6
        r = s = tensor([q, 1 - q])
        B = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
        (-.25 * balanced_log_probability(B, r, s, self.tight)).sum().backward()
        self.assertAlmostEqual(float(B.grad[0, 0]), -.01, places=11)
        xstar = (8 * q - 3 + math.sqrt(32 * q * q - 32 * q + 9)) / 8
        Sstar = math.log(xstar * (1 - 2 * q + xstar) / (q - xstar) ** 2)
        self.assertGreater(Sstar, 0)
        result = balance_log(tensor([[Sstar, 0], [0, 0]]), r, s, self.tight)
        self.assertAlmostEqual(float(result.P[0, 0]), xstar, places=11)
        optimum = implicit_project(result.P, torch.full((2, 2), -.25, dtype=torch.float64), r, s, self.tight)
        self.assertLess(float(optimum.abs().max()), 1e-11)

    def test_rank_one_empirical_margin_collapse(self):
        y, z = tensor([2., 5.]), tensor([1., 3., 2.])
        X = y[:, None] * z[None, :]
        r, s = y / y.sum(), z / z.sum()
        P = balance_log(torch.zeros_like(X), r, s, self.tight).P
        torch.testing.assert_close(P, X / X.sum(), atol=1e-13, rtol=0)
        projected = implicit_project(P, -X, r, s, self.tight)
        self.assertLess(float(projected.abs().max()), 1e-11)

    def test_zero_upstream_is_exact_zero(self):
        ledger = {}
        P = balance_log(self.B, self.r, self.s, self.tight).P
        result = implicit_project(P, torch.zeros_like(P), self.r, self.s, self.tight, ledger)
        self.assertTrue(torch.equal(result, torch.zeros_like(P)))
        self.assertEqual(ledger["adjoint_solves"], 0)

    def test_invalid_nonfinite_zero_margin_and_no_renormalization(self):
        invalid = (tensor([0., 1.]), tensor([-.2, 1.2]), tensor([.4, .7]),
                   tensor([float("nan"), .5]), tensor([float("inf"), .5]))
        for r in invalid:
            with self.subTest(r=r):
                ledger = {}
                with self.assertRaises(BalanceError) as caught:
                    balance_log(self.B, r, self.s, ledger=ledger)
                self.assertEqual(caught.exception.receipt["status"], "FAILED_CLOSED")
                self.assertEqual(ledger["errors"], 1)
        with self.assertRaises(BalanceError):
            balance_log(self.B, tensor([.35001, .65]), self.s,
                        BalanceOptions(tolerance=.01))

    def test_margins_cannot_receive_gradient(self):
        for r, s in ((self.r.clone().requires_grad_(), self.s),
                     (self.r, self.s.clone().requires_grad_())):
            with self.assertRaises(BalanceError):
                balanced_log_probability(self.B.clone().requires_grad_(), r, s)

    def test_iteration_cap_is_explicit_and_no_fallback(self):
        ledger = {}
        with self.assertRaisesRegex(BalanceError, "Iteration cap") as caught:
            balance_log(self.B, self.r, self.s,
                        BalanceOptions(max_iterations=1, tolerance=1e-15), ledger)
        self.assertEqual(ledger["balancing_sweeps"], 1)
        self.assertGreater(caught.exception.receipt["residual"], 1e-15)

    def test_time_cap_checks_completed_operation(self):
        # Expiry at the check after the last table has been assembled must fail.
        with patch.object(module.time, "perf_counter", side_effect=[0., 0., 0., 0., 2., 2.]):
            with self.assertRaisesRegex(BalanceError, "Time cap"):
                balance_log(torch.zeros((2, 2), dtype=torch.float64),
                            tensor([.5, .5]), tensor([.5, .5]))

    def test_underflow_nonfinite_affinity_and_float32_fail_closed(self):
        for B in (tensor([[1000., -1000.], [-1000., 1000.]]),
                  tensor([[float("nan"), 0.], [0., 0.]]),
                  tensor([[float("inf"), 0.], [0., 0.]]),
                  torch.zeros((2, 2), dtype=torch.float32)):
            with self.subTest(B=B):
                with self.assertRaises(BalanceError):
                    balance_log(B, tensor([.5, .5]), tensor([.5, .5]))

    def test_adjoint_rejects_unresolved_nonpositive_or_nonfinite_inputs(self):
        good = balance_log(self.B, self.r, self.s, self.tight).P
        for P in (good * .9, torch.zeros_like(good), good * float("nan")):
            with self.assertRaises(BalanceError):
                implicit_project(P, torch.ones_like(P), self.r, self.s)
        with self.assertRaises(BalanceError):
            implicit_project(good, torch.full_like(good, float("nan")), self.r, self.s)

    def test_ill_conditioned_adjoint_has_no_regularized_rescue(self):
        P = tensor([[.5 - 1e-12, 1e-12], [1e-12, .5 - 1e-12]])
        ledger = {}
        with self.assertRaisesRegex(BalanceError, "Ill-conditioned"):
            implicit_project(P, tensor([[1., 0.], [0., 0.]]),
                             tensor([.5, .5]), tensor([.5, .5]), ledger=ledger)
        self.assertEqual(ledger["adjoint_solves"], 1)
        self.assertEqual(ledger["errors"], 1)

    def test_inaccurate_adjoint_is_rejected(self):
        P = balance_log(self.B, self.r, self.s, self.tight).P
        with patch.object(module.torch.linalg, "solve", return_value=torch.zeros(4, dtype=torch.float64)):
            with self.assertRaisesRegex(BalanceError, "Inaccurate"):
                implicit_project(P, torch.ones_like(P), self.r, self.s, self.tight)

    def test_margin_snapshot_survives_caller_mutation(self):
        B = self.B.clone().requires_grad_()
        r, s = self.r.clone(), self.s.clone()
        F = tensor([[.3, -.2, .1], [.6, .4, -.3]])
        logP = balanced_log_probability(B, r, s, self.tight)
        r[:] = tensor([.1, .9])
        s[:] = tensor([.5, .25, .25])
        (logP * F).sum().backward()
        expected = implicit_project(balance_log(self.B, self.r, self.s, self.tight).P,
                                    F, self.r, self.s, self.tight)
        torch.testing.assert_close(B.grad, expected, atol=1e-12, rtol=0)

    def test_shape_and_option_contracts(self):
        for B in (tensor([]), torch.zeros((0, 2, 3), dtype=torch.float64), tensor([1., 2.])):
            with self.assertRaises(BalanceError):
                balance_log(B, self.r, self.s)
        with self.assertRaises(BalanceError):
            balance_log(self.B, tensor([[.35, .65]]), self.s)
        for kwargs in ({"max_iterations": 0}, {"max_iterations": True},
                       {"max_seconds": float("inf")}, {"tolerance": 0.},
                       {"solve_tolerance": float("nan")}):
            with self.assertRaises(ValueError):
                BalanceOptions(**kwargs)

    def test_single_axis_has_no_association_gradient(self):
        B = tensor([[.3], [-1.]], requires_grad=True)
        (balanced_log_probability(B, tensor([.3, .7]), tensor([1.]), self.tight)
         * tensor([[2.], [-3.]])).sum().backward()
        torch.testing.assert_close(B.grad, torch.zeros_like(B), atol=1e-11, rtol=0)


if __name__ == "__main__":
    unittest.main()
