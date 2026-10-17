"""Invented fields only: moment algebra, raw risk, symmetries and gradients."""
import unittest
from unittest import mock

import torch

from virtualst.method_construction_20261016.h_only_arrangement_v001.model import (
    ArrangementNet, AntisymmetricDirectNet, quartet_scores, product_profile_loss,
    product_profile_derivative, quartet_output_gradients)


DTYPE = torch.float64


def values(data, *, grad=False):
    return torch.tensor(data, dtype=DTYPE, requires_grad=grad)


def queries(data):
    return torch.tensor(data, dtype=torch.int64).reshape(-1, 4)


def random(shape, seed=17, *, grad=False):
    return torch.randn(shape, dtype=DTYPE, generator=torch.Generator().manual_seed(seed), requires_grad=grad)


class ArrangementModelChecks(unittest.TestCase):
    def test_seeded_nonzero_u_CPU_float64_exact_capacity_and_rng_preservation(self):
        state = torch.get_rng_state().clone()
        model = ArrangementNet(5, 3, width=8, rank=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        repeat = ArrangementNet(5, 3, width=8, rank=2)
        other = ArrangementNet(5, 3, width=8, rank=2, seed=7)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, repeat.state_dict()[name]))
            self.assertEqual(tensor.dtype, DTYPE); self.assertEqual(tensor.device.type, 'cpu')
        self.assertFalse(torch.equal(model.u_head.weight, other.u_head.weight))
        a, u = model(random((4, 5)))
        self.assertEqual(a.shape, (4, 3)); self.assertEqual(u.shape, (4, 3, 2))
        self.assertGreater(float(u.detach().abs().sum()), 0.)
        self.assertLess(float(model.u_head.weight.detach().std()), .02)
        encoder = (5 + 1) * 8 + (8 + 1) * 8
        self.assertEqual(model.parameter_count, encoder + (8 + 1) * 3 * (1 + 2))
        direct = AntisymmetricDirectNet(5, 3, width=8)
        pair_input = 2 * 8 + 2 * 3 + 1
        self.assertEqual(direct.parameter_count, encoder + (pair_input + 1) * 8 + 8 + 1)
        for a_param, b_param in zip(model.encoder.parameters(), direct.encoder.parameters()):
            self.assertTrue(torch.equal(a_param, b_param))

    def test_rank0_exact_mean_control_has_no_loading_head_and_zero_cycle(self):
        model = ArrangementNet(5, 2, width=7, rank=0)
        a, u = model(random((3, 5)))
        self.assertIsNone(model.u_head); self.assertEqual(u.shape, (3, 2, 0))
        idx = queries(((0, 1, 0, 1), (1, 2, 0, 1), (2, 0, 0, 1)))
        T, p = quartet_scores(a, u, idx, torch.ones(3, dtype=DTYPE))
        i, j, g, h = idx.unbind(1)
        expected = a[i, g] + a[j, h] - a[i, h] - a[j, g]
        self.assertTrue(torch.equal(T, expected))
        self.assertAlmostEqual(float(T.detach().sum()), 0., places=14)
        self.assertTrue(torch.equal(p, torch.sigmoid(expected)))
        self.assertEqual(model.parameter_count, (5 + 1) * 7 + (7 + 1) * 7 + (7 + 1) * 2)

    def test_nonfactorizing_three_support_cycle_is_two_with_all_means_one(self):
        a = torch.zeros((3, 2), dtype=DTYPE)
        u = values((((1.,), (0.,)), ((0.,), (1.,)), ((-1.,), (0.,))))
        idx = queries(((0, 1, 0, 1), (1, 2, 0, 1), (2, 0, 0, 1)))
        T, _ = quartet_scores(a, u, idx, torch.ones(3, dtype=DTYPE))
        torch.testing.assert_close(T, values((1., 1., 0.)), rtol=0., atol=0.)
        self.assertEqual(float(T.sum()), 2.)
        torch.testing.assert_close(torch.exp(a), torch.ones((3, 2), dtype=DTYPE), rtol=0., atol=0.)
        # A single positive realized table still has a zero log product cycle.
        Y = values(((2., 3.), (4., 7.), (5., 11.)))
        i, j, g, h = idx.unbind(1)
        realized = torch.log(Y[i, g] * Y[j, h]) - torch.log(Y[i, h] * Y[j, g])
        self.assertAlmostEqual(float(realized.sum()), 0., places=14)

    def test_gaussian_mgf_independently_recovers_field_moment_ratio(self):
        a, u = random((3, 2), 13), random((3, 2, 2), 22) / 3
        S = values(((1., 1., 0.), (1., 1., 1.), (0., 1., 1.)))
        S = S / torch.linalg.vector_norm(S, dim=1)[:, None]
        K = S @ S.T
        idx = queries(((0, 1, 0, 1), (1, 2, 1, 0), (0, 2, 0, 1)))
        k = K[idx[:, 0], idx[:, 1]]
        T, _ = quartet_scores(a, u, idx, k)
        def log_moment(i, g, j, h):
            # Flatten the independent node/channel Gaussian coefficients.
            left = (u[i, g][:, None] * S[i][None, :]).reshape(-1)
            right = (u[j, h][:, None] * S[j][None, :]).reshape(-1)
            return (a[i, g] + a[j, h] - (u[i, g].square().sum() + u[j, h].square().sum()) / 2
                    + (left + right).square().sum() / 2)
        expected = torch.stack([log_moment(i, g, j, h) - log_moment(i, h, j, g)
                                for i, j, g, h in idx.tolist()])
        torch.testing.assert_close(T, expected, rtol=1e-14, atol=1e-14)

    def test_location_constant_gene_loadings_cancel_arrangement_contribution(self):
        a = random((4, 3), 105)
        gene_loadings = random((3, 4), 106)
        u = gene_loadings[None, :, :].expand(4, -1, -1).clone()
        idx = queries(((0, 1, 0, 2), (2, 3, 1, 2), (0, 3, 0, 1)))
        k = values((.2, .75, 1.))
        T, p = quartet_scores(a, u, idx, k)
        mean_T, mean_p = quartet_scores(a, torch.empty((4, 3, 0), dtype=DTYPE), idx, k)
        # v_g dot v_h == v_h dot v_g, so stationary loadings alone do not
        # change this arrangement target at any supplied common K_ij.
        torch.testing.assert_close(T, mean_T, rtol=0., atol=0.)
        torch.testing.assert_close(p, mean_p, rtol=0., atol=0.)

    def test_orientation_complements_and_native_support_gene_permutation(self):
        a, u = random((4, 3), 23), random((4, 3, 2), 42)
        idx = queries(((0, 1, 0, 2), (2, 3, 1, 2), (0, 3, 0, 1)))
        k = values((.2, 1., .75))
        base, p = quartet_scores(a, u, idx, k)
        for columns, sign in (((1, 0, 2, 3), -1), ((0, 1, 3, 2), -1), ((1, 0, 3, 2), 1)):
            T, probability = quartet_scores(a, u, idx[:, columns], k)
            torch.testing.assert_close(T, sign * base, rtol=1e-14, atol=1e-14)
            torch.testing.assert_close(probability, p if sign == 1 else 1 - p, rtol=1e-14, atol=1e-14)
        support_order = torch.tensor((2, 0, 3, 1)); gene_order = torch.tensor((1, 2, 0))
        inverse_s, inverse_g = torch.argsort(support_order), torch.argsort(gene_order)
        moved = idx.clone(); moved[:, :2] = inverse_s[idx[:, :2]]; moved[:, 2:] = inverse_g[idx[:, 2:]]
        moved_T, _ = quartet_scores(a[support_order][:, gene_order], u[support_order][:, gene_order], moved, k)
        torch.testing.assert_close(moved_T, base, rtol=0., atol=0.)

    def test_profile_raw_mass_weighting_extreme_scores_and_zero_rows(self):
        T = values((1000., -1000., 0., 3.), grad=True)
        A, B, w = values((2., 3., 0., 8.)), values((4., 5., 0., 1.)), values((.1, .2, 7., .3))
        loss = product_profile_loss(T, A, B, w)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        torch.testing.assert_close(T.grad, product_profile_derivative(T.detach(), A, B, w), rtol=1e-14, atol=1e-14)
        self.assertEqual(float(T.grad[2]), 0.)
        plain = product_profile_loss(T.detach(), A, B)
        torch.testing.assert_close(product_profile_loss(T.detach(), 10 * A, 10 * B), 10 * plain)
        torch.testing.assert_close(product_profile_loss(T.detach(), A, B, 5 * w), 5 * loss.detach())
        zero_scores = values((-1e300, 0., 1e300), grad=True)
        zero = torch.zeros(3, dtype=DTYPE)
        zero_loss = product_profile_loss(zero_scores, zero, zero)
        self.assertEqual(float(zero_loss.detach()), 0.)
        zero_loss.backward(); torch.testing.assert_close(zero_scores.grad, zero, rtol=0., atol=0.)

    def test_pointwise_optimum_and_independent_geometric_six_over_six(self):
        A, B = values((2., 6.)), values((3., 6.))
        optimum = torch.log(A / B)
        torch.testing.assert_close(product_profile_derivative(optimum, A, B), torch.zeros(2, dtype=DTYPE), atol=1e-15, rtol=0.)
        self.assertLess(float(product_profile_loss(optimum, A, B)), float(product_profile_loss(optimum + .7, A, B)))
        geometric_means = values(((1., 2.), (3., 6.)))
        plus = geometric_means[0, 0] * geometric_means[1, 1]
        minus = geometric_means[0, 1] * geometric_means[1, 0]
        self.assertEqual(float(plus), 6.); self.assertEqual(float(minus), 6.)
        self.assertEqual(float(optimum[1]), 0.)

    def test_analytic_scatter_matches_autograd_and_finite_directional_gradient(self):
        a, u = random((4, 3), 33, grad=True), random((4, 3, 2), 34, grad=True)
        idx = queries(((0, 1, 0, 1), (1, 0, 1, 0), (0, 1, 0, 1),
                       (2, 3, 2, 0), (0, 3, 1, 2), (3, 2, 0, 1)))
        k = values((.8, .8, .8, .5, 0., .5))
        A, B, w = values((2., 3., 0., 7., 1., 5.)), values((4., 1., 0., 2., 3., 4.)), values((.1, .2, .1, .3, .2, .1))
        T, _ = quartet_scores(a, u, idx, k)
        T.retain_grad(); product_profile_loss(T, A, B, w).backward()
        e = product_profile_derivative(T.detach(), A, B, w)
        da, du = quartet_output_gradients(a.detach(), u.detach(), idx, k, e)
        self.assertFalse(da.requires_grad); self.assertFalse(du.requires_grad)
        torch.testing.assert_close(T.grad, e, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(a.grad, da, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(u.grad, du, rtol=1e-13, atol=1e-13)
        direction_a, direction_u = random(a.shape, 63), random(u.shape, 65)
        eps = 1e-5
        def risk(sign):
            scores, _ = quartet_scores(a.detach() + sign * eps * direction_a,
                u.detach() + sign * eps * direction_u, idx, k)
            return product_profile_loss(scores, A, B, w)
        finite = (risk(1) - risk(-1)) / (2 * eps)
        analytic = (da * direction_a).sum() + (du * direction_u).sum()
        torch.testing.assert_close(finite, analytic, rtol=1e-8, atol=1e-8)

    def test_nonzero_loading_initialization_has_first_order_learning_signal(self):
        model = ArrangementNet(4, 2, width=8, rank=2)
        a, u = model(random((3, 4), 44))
        T, _ = quartet_scores(a, u, queries(((0, 1, 0, 1),)), values((1.,)))
        product_profile_loss(T, values((3.,)), values((1.,))).backward()
        self.assertTrue(bool(torch.isfinite(model.u_head.weight.grad).all()))
        self.assertGreater(float(model.u_head.weight.grad.abs().sum()), 0.)

    def test_direct_network_antisymmetry_prepared_encoding_and_query_batching(self):
        model = AntisymmetricDirectNet(5, 3, width=8)
        H = random((4, 5), 77)
        idx = queries(((0, 1, 0, 2), (2, 3, 1, 2), (0, 3, 0, 1)))
        k = values((.2, 1., .75))
        base, p = model(H, idx, k)
        for columns, sign in (((1, 0, 2, 3), -1), ((0, 1, 3, 2), -1), ((1, 0, 3, 2), 1)):
            T, probability = model(H, idx[:, columns], k)
            torch.testing.assert_close(T, sign * base, rtol=1e-13, atol=1e-14)
            torch.testing.assert_close(probability, p if sign == 1 else 1 - p, rtol=1e-13, atol=1e-14)
        encoded = model.encode(H)
        with mock.patch.object(model, 'encode', side_effect=AssertionError('Prepared query must not encode again')):
            T, probability = model.scores_from_encoded(encoded, idx, k)
            torch.testing.assert_close(T, base, rtol=0., atol=0.)
            torch.testing.assert_close(probability, p, rtol=0., atol=0.)
            chunks = [model.scores_from_encoded(encoded, idx[:1], k[:1])[0],
                      model.scores_from_encoded(encoded, idx[1:], k[1:])[0]]
            torch.testing.assert_close(torch.cat(chunks), base, rtol=1e-13, atol=1e-14)
        product_profile_loss(base, values((2., 3., 1.)), values((1., 2., 4.))).backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))

    def test_empty_quartets_and_rank0_scatter(self):
        a, u = torch.zeros((2, 2), dtype=DTYPE), torch.empty((2, 2, 0), dtype=DTYPE)
        idx, k = queries(()), torch.empty(0, dtype=DTYPE)
        T, p = quartet_scores(a, u, idx, k)
        self.assertEqual(T.shape, (0,)); self.assertEqual(p.shape, (0,))
        self.assertEqual(float(product_profile_loss(T, T, T)), 0.)
        da, du = quartet_output_gradients(a, u, idx, k, T)
        self.assertEqual(du.shape, (2, 2, 0)); self.assertEqual(float(da.sum()), 0.)
        direct = AntisymmetricDirectNet(3, 2, width=4)
        self.assertEqual(direct(torch.ones((2, 3), dtype=DTYPE), idx, k)[0].shape, (0,))

    def test_invalid_dtype_indices_shapes_and_nonfinite_risk_are_explicit(self):
        a, u = torch.zeros((2, 2), dtype=DTYPE), torch.zeros((2, 2, 1), dtype=DTYPE)
        for invalid in (((0, 0, 0, 1),), ((0, 1, 0, 0),), ((0, 2, 0, 1),), ((0, 1, 0, 2),)):
            with self.assertRaises(ValueError):
                quartet_scores(a, u, queries(invalid), values((1.,)))
        with self.assertRaises(ValueError):
            quartet_scores(a.float(), u, queries(((0, 1, 0, 1),)), values((1.,)))
        with self.assertRaises(ValueError):
            product_profile_loss(values((0.,)), values((-1.,)), values((2.,)))
        with self.assertRaises(ValueError):
            product_profile_loss(values((0.,)), values((1.,)), values((2.,)), values((float('nan'),)))
        with self.assertRaises(FloatingPointError):
            product_profile_loss(values((1e308,)), values((1.,)), values((1e308,)))
        for args in ((0, 2), (2, 1)):
            with self.assertRaises(ValueError):
                ArrangementNet(*args)
        with self.assertRaises(ValueError):
            ArrangementNet(3, 2, rank=-1)


if __name__ == '__main__':
    unittest.main()
