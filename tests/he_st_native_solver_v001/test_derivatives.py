"""Literal CPU64 head checks; no biological inputs, optimizer, or fitting loop.

The dense NumPy/torch references below do not call solver derivative helpers.
REFERENCE_WORK counts explicit torch reverse calls when this module is run;
these checks perform no dense linear solve, scalar root, or CG solve.
"""
from dataclasses import FrozenInstanceError
import unittest

import numpy as np
import torch

from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_native_solver_v001.core import (
    HeadProblem, HeadState, NumericalFailure,
)


REFERENCE_WORK = {"torch_autograd_grad_calls": 0, "dense_linear_solves": 0}


def _reverse(output, inputs, **kwargs):
    REFERENCE_WORK["torch_autograd_grad_calls"] += 1
    return torch.autograd.grad(output, inputs, **kwargs)


def _fixture():
    """One overlapping 3-support, 3-atom, 2-profile, 3-gene literal."""
    return dict(
        h=np.array([[.2, -.4, 1.], [.9, .3, 1.], [-.5, .8, 1.]]),
        A=np.array([[.6, .4, 0.], [0., .25, .75], [.2, 0., .8]]),
        Y=np.array([[0., np.nan, 4.], [np.nan, 2., 1.],
                    [np.nan, np.nan, np.nan]]),
        M=np.array([[True, False, True], [False, True, True],
                    [False, False, False]]),
        weights=np.array([.7, 1.3, .9]), kappa=.8, beta=.17,
        alpha=np.array([.15, -.22, .35]),
        W=np.array([[.2, -.1], [-.25, .3], [.12, -.18]]),
        eta=np.array([[.2, -.4, .1], [-.15, .35, -.1]]),
        ref_alpha=np.array([-.05, .1, .2]),
        ref_W=np.array([[.05, -.2], [.1, .1], [-.1, .15]]),
        ridge_alpha=np.array([.02, .03, .04]),
        ridge_W=np.array([[.01, .04], [.02, .03], [.05, .06]]),
        direction=np.array([-.2, .1, .3, .15, -.12, .04, .18, -.09,
                            .08, .22, -.13, .05, -.16, .11, .07]),
    )


def _problem(f, **overrides):
    fields = dict(h=f["h"], A=SupportOperator.from_dense(f["A"]),
                  Y=f["Y"], M=f["M"], weights=f["weights"],
                  kappa=f["kappa"], beta=f["beta"],
                  ridge_alpha=f["ridge_alpha"], ridge_W=f["ridge_W"],
                  reference=HeadState(f["ref_alpha"], f["ref_W"],
                                      np.zeros((2, 3))))
    fields.update(overrides)
    return HeadProblem(**fields)


def _unpack(vector):
    # Literal fixture dimensions; deliberately independent of HeadState.pack.
    return vector[:3], vector[3:9].reshape(3, 2), vector[9:].reshape(2, 3)


def _softmax_rows(x):
    shifted = x - np.max(x, axis=1, keepdims=True)
    numerator = np.exp(shifted)
    return numerator / numerator.sum(axis=1, keepdims=True)


def _dense_reference(f, vector, h=None):
    h = f["h"] if h is None else h
    alpha, W, eta = _unpack(vector)
    a = np.exp(h @ alpha)
    w = _softmax_rows(h @ W)
    V = a[:, None] * w
    B = _softmax_rows(eta)
    S = f["A"] @ V
    mu = S @ B
    clean_y = np.where(f["M"], f["Y"], 0.)
    t = np.where(f["M"], mu, 0.).sum(axis=1)
    n = clean_y.sum(axis=1)
    data_loss = 0.
    g_mu = np.zeros_like(mu)
    for i in range(3):
        observed = f["M"][i]
        if not observed.any() or f["weights"][i] == 0.:
            continue
        data_loss += f["weights"][i] * (
            (f["kappa"] + n[i]) * np.log(f["kappa"] + t[i])
            - np.dot(clean_y[i, observed], np.log(mu[i, observed])))
        g_mu[i, observed] = f["weights"][i] * (
            (f["kappa"] + n[i]) / (f["kappa"] + t[i])
            - clean_y[i, observed] / mu[i, observed])
    profile_penalty = -f["beta"] * np.log(B).sum()
    ridge_penalty = np.sum(f["ridge_alpha"] * (alpha-f["ref_alpha"])**2)
    ridge_penalty += np.sum(f["ridge_W"] * (W-f["ref_W"])**2)
    return dict(a=a, w=w, V=V, B=B, S=S, mu=mu, t=t, n=n, g_mu=g_mu,
                data_loss=data_loss, profile_penalty=profile_penalty,
                ridge_penalty=ridge_penalty,
                objective=data_loss+profile_penalty+ridge_penalty)


def _torch_reference(f, vector, h=None):
    h = torch.tensor(f["h"], dtype=torch.float64) if h is None else h
    alpha, W, eta = _unpack(vector)
    a = torch.exp(h @ alpha)
    w = torch.softmax(h @ W, dim=1)
    B = torch.softmax(eta, dim=1)
    V = a[:, None] * w
    S = torch.tensor(f["A"], dtype=torch.float64) @ V
    mu = S @ B
    mask = torch.tensor(f["M"], dtype=torch.bool)
    raw_y = torch.tensor(f["Y"], dtype=torch.float64)
    clean_y = torch.where(mask, raw_y, torch.zeros_like(raw_y))
    weights = torch.tensor(f["weights"], dtype=torch.float64)
    t = torch.where(mask, mu, torch.zeros_like(mu)).sum(dim=1)
    n = clean_y.sum(dim=1)
    active = mask.any(dim=1) & (weights > 0)
    row_loss = ((f["kappa"]+n)*torch.log(f["kappa"]+t)
                - (clean_y*torch.log(mu)).sum(dim=1))
    data = (weights[active]*row_loss[active]).sum()
    profile = -f["beta"]*torch.log(B).sum()
    ridge = (torch.tensor(f["ridge_alpha"])*(alpha-torch.tensor(f["ref_alpha"]))**2).sum()
    ridge = ridge + (torch.tensor(f["ridge_W"])*(W-torch.tensor(f["ref_W"]))**2).sum()
    return dict(a=a, w=w, V=V, B=B, S=S, mu=mu, t=t, n=n,
                data_loss=data, profile_penalty=profile, ridge_penalty=ridge,
                objective=data+profile+ridge)


def _explicit_jacobian(f, vector):
    """Full (N*G)-by-P Jacobian, including every unobserved output."""
    e = _dense_reference(f, vector)
    h, A, V, w, B, S = (f["h"], f["A"], e["V"], e["w"], e["B"], e["S"])
    jacobian = np.zeros((3, 3, 15))
    for ell in range(3):
        jacobian[:, :, ell] = (A @ (V*h[:, ell, None])) @ B
        for k in range(2):
            contrast = np.eye(2)[k][None, :] - w[:, k, None]
            dV = V*h[:, ell, None]*contrast
            jacobian[:, :, 3+2*ell+k] = (A @ dV) @ B
    for k in range(2):
        for ell in range(3):
            dB = np.zeros((2, 3))
            dB[k] = B[k]*(np.eye(3)[ell] - B[k, ell])
            jacobian[:, :, 9+3*k+ell] = S @ dB
    return jacobian.reshape(9, 15)


def _explicit_curvature(f, vector):
    e = _dense_reference(f, vector)
    curvature = np.zeros((9, 9))
    for i in range(3):
        genes = np.flatnonzero(f["M"][i])
        if not len(genes) or f["weights"][i] == 0.:
            continue
        indices = 3*i+genes
        r = (f["kappa"]+e["n"][i])/(f["kappa"]+e["t"][i])
        block = r*f["weights"][i]*(
            np.diag(1./e["mu"][i, genes])
            - np.ones((len(genes), len(genes)))/(f["kappa"]+e["t"][i]))
        curvature[np.ix_(indices, indices)] = block
    return curvature


def _explicit_prior_hessian(f, vector):
    B = _dense_reference(f, vector)["B"]
    hessian = np.zeros((15, 15))
    hessian[:3, :3] = np.diag(2*f["ridge_alpha"])
    hessian[3:9, 3:9] = np.diag(2*f["ridge_W"].ravel())
    for k in range(2):
        indices = np.arange(9+3*k, 12+3*k)
        hessian[np.ix_(indices, indices)] = 3*f["beta"]*(
            np.diag(B[k])-np.outer(B[k], B[k]))
    return hessian


class HeadDerivativeTests(unittest.TestCase):
    def setUp(self):
        self.f = _fixture()
        self.q = HeadState(self.f["alpha"], self.f["W"], self.f["eta"])
        self.p = _problem(self.f)
        self.vector = np.concatenate((self.f["alpha"], self.f["W"].ravel(),
                                      self.f["eta"].ravel()))
        self.direction = self.q.with_vector(self.f["direction"])

    def assertClose(self, actual, expected, rtol=2e-12, atol=2e-12):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)

    def test_state_is_float64_immutable_and_defensively_copied(self):
        inputs = [self.f[name].astype(np.float32) for name in ("alpha", "W", "eta")]
        state = HeadState(*inputs)
        originals = [a.astype(np.float64) for a in inputs]
        for original, source, actual in zip(originals, inputs, (state.alpha, state.W, state.eta)):
            self.assertEqual(actual.dtype, np.float64)
            source.fill(77.)
            self.assertClose(actual, original, rtol=0., atol=0.)
            with self.assertRaises(ValueError):
                actual.setflags(write=True)
            with self.assertRaises(ValueError):
                actual.flat[0] = 2.
        with self.assertRaises(FrozenInstanceError):
            state.alpha = np.zeros(3)

    def test_state_pack_order_roundtrip_and_shape_validation(self):
        self.assertClose(self.q.pack(), self.vector, rtol=0., atol=0.)
        self.assertEqual(self.p.parameter_count(self.q), 15)
        packed = self.q.pack()
        restored = self.q.with_vector(packed)
        self.assertIsNot(restored, self.q)
        self.assertEqual(restored.identity, self.q.identity)
        packed[:] = 4.
        self.assertClose(self.q.pack(), self.vector, rtol=0., atol=0.)
        self.assertClose(restored.pack(), self.vector, rtol=0., atol=0.)
        for bad in (np.zeros(14), np.zeros((1, 15)), np.full(15, np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                self.q.with_vector(bad)
        with self.assertRaises(ValueError):
            HeadState(np.zeros(2), np.zeros((3, 2)), np.zeros((2, 3)))

    def test_evaluation_matches_independent_dense_and_torch_equations(self):
        evaluation = self.p.evaluate(self.q)
        dense = _dense_reference(self.f, self.vector)
        torch_ref = _torch_reference(self.f, torch.tensor(self.vector))
        for name, expected in dense.items():
            with self.subTest(field=name):
                self.assertClose(getattr(evaluation, name), expected)
                if name in torch_ref:
                    self.assertClose(getattr(evaluation, name), torch_ref[name].detach().numpy())
        for field in (evaluation.a, evaluation.w, evaluation.V, evaluation.B,
                      evaluation.S, evaluation.mu, evaluation.t, evaluation.n, evaluation.g_mu):
            self.assertEqual(field.dtype, np.float64)
            self.assertFalse(field.flags.writeable)

    def test_missing_nan_observed_zero_and_all_missing_row(self):
        evaluation = self.p.evaluate(self.q)
        replacement = _problem(self.f, Y=np.where(self.f["M"], self.f["Y"], 0.))
        clean = replacement.evaluate(self.q)
        self.assertClose(evaluation.objective, clean.objective, rtol=0., atol=0.)
        self.assertClose(self.p.gradient(self.q, evaluation).pack(),
                         replacement.gradient(self.q, clean).pack(), rtol=0., atol=0.)
        self.assertGreater(evaluation.g_mu[0, 0], 0.)
        self.assertEqual(evaluation.t[2], 0.)
        self.assertEqual(evaluation.n[2], 0.)
        self.assertClose(evaluation.g_mu[~self.f["M"]], 0., rtol=0., atol=0.)
        self.assertTrue(np.isfinite(evaluation.objective))

    def test_gradient_matches_torch_and_objective_finite_difference(self):
        vector = torch.tensor(self.vector, requires_grad=True)
        expected, = _reverse(_torch_reference(self.f, vector)["objective"], vector)
        gradient = self.p.gradient(self.q).pack()
        self.assertClose(gradient, expected.detach().numpy(), rtol=3e-12, atol=3e-12)
        step = 1e-6
        plus = self.q.with_vector(self.vector+step*self.f["direction"])
        minus = self.q.with_vector(self.vector-step*self.f["direction"])
        difference = (self.p.evaluate(plus).objective-self.p.evaluate(minus).objective)/(2*step)
        self.assertClose(np.dot(gradient, self.f["direction"]), difference, rtol=2e-8, atol=2e-9)

    def test_jvp_matches_full_explicit_jacobian_and_mean_difference(self):
        actual = self.p.jvp(self.q, self.direction)
        expected = (_explicit_jacobian(self.f, self.vector) @ self.f["direction"]).reshape(3, 3)
        self.assertClose(actual, expected)
        step = 1e-6
        plus = self.p.evaluate(self.q.with_vector(self.vector+step*self.f["direction"])).mu
        minus = self.p.evaluate(self.q.with_vector(self.vector-step*self.f["direction"])).mu
        self.assertClose(actual, (plus-minus)/(2*step), rtol=2e-8, atol=2e-10)
        self.assertGreater(np.max(np.abs(actual[~self.f["M"]])), 1e-4)
        self.assertGreater(np.max(np.abs(actual[2])), 1e-4)

    def test_adjoint_matches_explicit_jacobian_and_torch_with_nan_mask(self):
        Z = np.array([[.4, np.nan, -.3], [np.nan, -.2, .25],
                      [np.nan, np.nan, np.nan]])
        masked = np.where(self.f["M"], Z, 0.)
        actual = self.p.adjoint(self.q, Z).pack()
        expected = _explicit_jacobian(self.f, self.vector).T @ masked.ravel()
        vector = torch.tensor(self.vector, requires_grad=True)
        mean = _torch_reference(self.f, vector)["mu"]
        torch_expected, = _reverse((mean*torch.tensor(masked)).sum(), vector)
        self.assertClose(actual, expected)
        self.assertClose(actual, torch_expected.detach().numpy())
        self.assertClose(actual, self.p.adjoint(self.q, masked).pack(), rtol=0., atol=0.)
        Z[0, 0] = np.nan
        with self.assertRaises(NumericalFailure):
            self.p.adjoint(self.q, Z)

    def test_jvp_adjoint_inner_product_on_observed_entries(self):
        Z = np.array([[.4, 17., -.3], [-12., -.2, .25], [7., 8., 9.]])
        masked = np.where(self.f["M"], Z, 0.)
        lhs = np.sum(masked*self.p.jvp(self.q, self.direction))
        rhs = np.dot(self.f["direction"], self.p.adjoint(self.q, Z).pack())
        self.assertClose(lhs, rhs, rtol=2e-13, atol=2e-13)

    def test_image_cotangent_matches_torch_and_feature_difference(self):
        h = torch.tensor(self.f["h"], requires_grad=True)
        objective = _torch_reference(self.f, torch.tensor(self.vector), h=h)["objective"]
        raw, = _reverse(objective, h)
        expected = raw.detach().numpy().copy()
        expected[:, -1] = 0.
        actual = self.p.image_cotangent(self.q)
        self.assertClose(actual, expected, rtol=4e-12, atol=4e-12)
        self.assertClose(actual[:, -1], 0., rtol=0., atol=0.)
        direction = np.array([[.15, -.2, 0.], [-.1, .4, 0.], [.3, .1, 0.]])
        step = 1e-6
        plus = _problem(self.f, h=self.f["h"]+step*direction).evaluate(self.q).objective
        minus = _problem(self.f, h=self.f["h"]-step*direction).evaluate(self.q).objective
        self.assertClose(np.sum(actual*direction), (plus-minus)/(2*step), rtol=3e-8, atol=2e-9)

    def test_prior_hvp_matches_dense_prior_hessian_and_torch(self):
        vector = torch.tensor(self.vector, requires_grad=True)
        ref = _torch_reference(self.f, vector)
        prior_gradient, = _reverse(ref["profile_penalty"]+ref["ridge_penalty"],
                                   vector, create_graph=True)
        torch_hvp, = _reverse((prior_gradient*torch.tensor(self.f["direction"])).sum(), vector)
        actual = self.p.prior_hvp(self.q, self.direction).pack()
        self.assertClose(actual, _explicit_prior_hessian(self.f, self.vector)@self.f["direction"])
        self.assertClose(actual, torch_hvp.detach().numpy())
        eta_shift = np.zeros(15)
        eta_shift[9:12] = 1.
        null_action = self.p.prior_hvp(self.q, self.q.with_vector(eta_shift)).pack()
        self.assertClose(null_action, 0., atol=2e-16)

    def test_curvature_matches_masked_dense_positive_blocks(self):
        evaluation = self.p.evaluate(self.q)
        v = np.array([[-.3, np.nan, .8], [np.nan, .5, -.2],
                      [np.nan, np.nan, np.nan]])
        clean = np.where(self.f["M"], v, 0.)
        dense = _explicit_curvature(self.f, self.vector)
        actual = self.p.curvature_action(evaluation, v)
        self.assertClose(actual.ravel(), dense@clean.ravel())
        self.assertClose(actual[~self.f["M"]], 0., rtol=0., atol=0.)
        observed = np.flatnonzero(self.f["M"].ravel())
        self.assertGreater(np.linalg.eigvalsh(dense[np.ix_(observed, observed)]).min(), 0.)
        self.assertClose(dense, dense.T, rtol=0., atol=0.)
        v[0, 0] = np.nan
        with self.assertRaises(NumericalFailure):
            self.p.curvature_action(evaluation, v)

    def test_curvature_is_log_mean_hessian_pullback(self):
        dense = _dense_reference(self.f, self.vector)
        z = torch.tensor(np.log(dense["mu"]), requires_grad=True)
        mask = torch.tensor(self.f["M"])
        y = torch.tensor(np.where(self.f["M"], self.f["Y"], 0.))
        mean = torch.exp(z)
        total = torch.where(mask, mean, torch.zeros_like(mean)).sum(dim=1)
        counts = y.sum(dim=1)
        active = mask.any(dim=1)
        weights = torch.tensor(self.f["weights"])
        rows = (self.f["kappa"]+counts)*torch.log(self.f["kappa"]+total)-(y*z).sum(dim=1)
        loss = (weights[active]*rows[active]).sum()
        gradient, = _reverse(loss, z, create_graph=True)
        v = np.array([[-.3, .7, .8], [.1, .5, -.2], [.2, .3, .4]])
        # C = D^-1 H_z D^-1; include off-mask nonzero input explicitly.
        tangent_z = torch.tensor(v/dense["mu"])
        hessian_z_v, = _reverse((gradient*tangent_z).sum(), z)
        expected = hessian_z_v.detach().numpy()/dense["mu"]
        actual = self.p.curvature_action(self.p.evaluate(self.q), v)
        self.assertClose(actual, expected, rtol=4e-12, atol=4e-12)

    def test_normal_action_matches_explicit_spd_matrix(self):
        jacobian = _explicit_jacobian(self.f, self.vector)
        C = _explicit_curvature(self.f, self.vector)
        prior = _explicit_prior_hessian(self.f, self.vector)
        scale = np.array([.7, 1.1, .9, 1.2, .8, 1.3, .6, .95, 1.05,
                          1.4, .75, 1.15, .85, 1.25, .65])
        tau = .13
        matrix = jacobian.T@C@jacobian+prior+tau*np.diag(scale)
        actual = self.p.normal_action(self.q, self.direction, tau=tau, scale=scale).pack()
        self.assertClose(actual, matrix@self.f["direction"], rtol=4e-12, atol=4e-12)
        self.assertClose(matrix, matrix.T, rtol=2e-13, atol=2e-13)
        self.assertGreater(np.linalg.eigvalsh(matrix).min(), tau*scale.min()*.999999)

    def test_all_missing_and_zero_weight_rows_keep_global_priors_once(self):
        all_missing = _problem(self.f, M=np.zeros((3, 3), dtype=bool), Y=np.full((3, 3), np.nan))
        evaluation = all_missing.evaluate(self.q)
        self.assertEqual(evaluation.data_loss, 0.)
        self.assertClose(evaluation.objective, evaluation.profile_penalty+evaluation.ridge_penalty)
        vector = self.vector
        dense = _dense_reference(self.f, vector)
        expected = np.concatenate((2*self.f["ridge_alpha"]*(self.f["alpha"]-self.f["ref_alpha"]),
                                   (2*self.f["ridge_W"]*(self.f["W"]-self.f["ref_W"])).ravel(),
                                   (self.f["beta"]*(3*dense["B"]-1.)).ravel()))
        self.assertClose(all_missing.gradient(self.q, evaluation).pack(), expected)
        self.assertClose(all_missing.curvature_action(evaluation, np.full((3, 3), np.nan)), 0., atol=0.)
        weights = self.f["weights"].copy()
        weights[1] = 0.
        weighted = _problem(self.f, weights=weights)
        weighted_e = weighted.evaluate(self.q)
        self.assertClose(weighted_e.g_mu[1], 0., atol=0.)
        self.assertClose(weighted.curvature_action(weighted_e, np.ones((3, 3)))[1], 0., atol=0.)
        self.assertClose(weighted_e.profile_penalty, evaluation.profile_penalty, rtol=0., atol=0.)
        self.assertClose(weighted_e.ridge_penalty, evaluation.ridge_penalty, rtol=0., atol=0.)

    def test_stale_or_foreign_evaluation_is_rejected(self):
        evaluation = self.p.evaluate(self.q)
        changed = self.q.with_vector(self.vector+.01*self.f["direction"])
        with self.assertRaises(ValueError):
            self.p.gradient(changed, evaluation)
        foreign = _problem(self.f)
        with self.assertRaises(ValueError):
            foreign.jvp(self.q, self.direction, evaluation)
        with self.assertRaises(ValueError):
            foreign.curvature_action(evaluation, np.ones((3, 3)))

    def test_underflow_overflow_intercept_and_nonfinite_observations_rejected(self):
        for bias in (-1000., 1000.):
            alpha = self.f["alpha"].copy()
            alpha[-1] = bias
            with self.subTest(amplitude_bias=bias), self.assertRaises(NumericalFailure):
                self.p.evaluate(HeadState(alpha, self.f["W"], self.f["eta"]))
        W = np.zeros((3, 2))
        W[-1] = [1000., -1000.]
        with self.assertRaises(NumericalFailure):
            self.p.evaluate(HeadState(self.f["alpha"], W, self.f["eta"]))
        eta = np.array([[1000., -1000., 0.], [0., 0., 0.]])
        with self.assertRaises(NumericalFailure):
            self.p.evaluate(HeadState(self.f["alpha"], self.f["W"], eta))
        bad_h = self.f["h"].copy()
        bad_h[1, -1] = np.nextafter(1., 2.)
        with self.assertRaises(ValueError):
            _problem(self.f, h=bad_h)
        bad_y = self.f["Y"].copy()
        bad_y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            _problem(self.f, Y=bad_y)
        with self.assertRaises(ValueError):
            _problem(self.f, M=self.f["M"].astype(np.int64))


if __name__ == "__main__":
    unittest.main()
