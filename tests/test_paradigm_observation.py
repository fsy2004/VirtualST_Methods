"""CPU checks for the physical measurement and source identifiability contract."""
from math import lgamma, log, pi
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import multinomial, nbinom, nchypergeom_fisher, poisson
from shapely.affinity import rotate
from shapely.geometry import Polygon, box
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.paradigm.alpha_balanced_field import ConservativeGeneAllocationField
from virtualst.paradigm.observation_and_geometry import (
    ApertureIntegrator, UnifiedObservationLoss, compute_unit_normalized_loss, donor_supported_subspace,
    inverse_rms_loss_weights, joint_subspace_identifiability, profiled_fisher_information,
    sample_informative_odds_tables, schur_profiled_fisher,
)


def fp64(value):
    return torch.tensor(value, dtype=torch.float64, device="cpu")


class ApertureTests(unittest.TestCase):
    def test_disk_square_polygon_mass_conservation_across_both_partitions(self):
        make = ApertureIntegrator
        tissue = box(-35, -30, 35, 34).difference(box(-4, -5, 3, 1))
        first, second = box(-60, -60, 1, 60), box(1, -60, 60, 60)
        coarse = make([first, second], tissue=tissue)
        pieces = [box(x0, y0, x1, y1) for x0, x1 in [(-60, -10), (-10, 1), (1, 19), (19, 60)]
                  for y0, y1 in [(-60, 2), (2, 60)]]
        fine = make(pieces, tissue=tissue)
        density = fp64([[.003, .015], [.007, .005]])
        coarse_mass = density * fp64(coarse.areas)[:, None]
        fine_mass = density.repeat_interleave(4, dim=0) * fp64(fine.areas)[:, None]
        circle = make.disk([2, -1], 55)
        disk_halves = [make.disk([2, -1], 55, tissue=part) for part in [first, second]]
        center, angle = (6, 3), .61
        big_square = make.square(center, 16, angle=angle)
        small_squares = [rotate(make.square((center[0] + x, center[1] + y), 8), angle,
                                origin=center, use_radians=True) for x in (-4, 4) for y in (-4, 4)]
        cell = Polygon([(-8, -2), (8, -3), (12, 5), (1, 14), (-5, 9)],
                       holes=[[(-2, 5), (.5, 5), (0, 7)]])
        for parent, children in [(circle, disk_halves), (big_square, small_squares),
                                 (cell, [cell.intersection(first), cell.intersection(second)])]:
            queries = [parent, *children]
            weights, a = coarse(queries, coarse_mass)
            _, b = fine(queries, fine_mass)
            self.assertTrue(weights.is_sparse)
            self.assertEqual(weights.dtype, torch.float64)
            self.assertTrue((a > 0).all())
            torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
            torch.testing.assert_close(a[0], a[1:].sum(0), rtol=0, atol=1e-12)
        _, inventory = coarse([box(-80, -80, 80, 80), box(-3, -4, 2, 0)], coarse_mass)
        torch.testing.assert_close(inventory[0], coarse_mass.sum(0), rtol=0, atol=1e-12)
        torch.testing.assert_close(inventory[1], fp64([0, 0]), rtol=0, atol=0)

    def test_exact_disk_and_tangent_geometry_at_translated_coordinates(self):
        x, y = 32000., 27000.
        r = 27.5
        left = box(x - r, y - 30, x, y + 30)
        right = box(x, y - 30, x + 30, y + 30)
        tangent = box(x - 40, y - 30, x - r, y + 30)
        integrator = ApertureIntegrator([left, right, tangent])
        weights = integrator.weights([integrator.disk([x, y])]).to_dense()[0]
        expected = fp64([pi * r**2 / (2 * left.area), pi * r**2 / (2 * right.area), 0.])
        torch.testing.assert_close(weights, expected, rtol=0, atol=1e-12)


class ObservationTests(unittest.TestCase):
    def test_nb2_at_large_sizes_matches_poisson_score_and_mean_gradient(self):
        counts = torch.tensor([[3]])
        expected = 2 - 3 * log(2) + lgamma(4)
        for dtype in (torch.float32, torch.float64):
            prediction = torch.tensor([[2.]], dtype=dtype, requires_grad=True)
            for size in (1e14, 1e16):
                with self.subTest(dtype=dtype, size=size):
                    score = UnifiedObservationLoss()(counts, prediction, dispersion=size)
                    self.assertAlmostEqual(score.item(), expected, delta=1e-6)
                    gradient, = torch.autograd.grad(score, prediction)
                    torch.testing.assert_close(gradient, torch.full_like(prediction, -.5))

    def test_per_kind_units_reduce_shared_gradient_disparity(self):
        theta = fp64(0.).requires_grad_()
        calibrated = torch.zeros(2, 64, dtype=torch.long)
        allocation = torch.cat((torch.tensor([[0, 2]]).expand(24, -1), torch.zeros(48, 2, dtype=torch.long)))
        odds = torch.cat((torch.tensor([[[0, 1], [1, 0]]]).expand(4, -1, -1),
                          torch.zeros(4, 2, 2, dtype=torch.long)))
        allocations = torch.stack((theta.exp(), theta.new_ones(()))).expand_as(allocation)

        def gradient_norms(loss):
            scores = (
                loss(calibrated, theta.exp().expand_as(calibrated)),
                loss(allocation, allocations, kind="multinomial"),
                loss(odds, None, kind="conditional_odds", log_odds=theta),
            )
            return torch.stack([torch.autograd.grad(score.sum(), theta, retain_graph=True)[0].abs()
                                for score in scores])

        raw = gradient_norms(UnifiedObservationLoss())
        normalized = gradient_norms(UnifiedObservationLoss(unit_normalize=True))
        torch.testing.assert_close(normalized, fp64([1., 1., .25]))
        self.assertGreater(((raw.max() / raw.min()) / (normalized.max() / normalized.min())).item(), 10)
        weights = inverse_rms_loss_weights(torch.stack((normalized, normalized)).requires_grad_())
        self.assertFalse(weights.requires_grad)
        torch.testing.assert_close(weights * normalized, fp64([1., 1., 1.]))

    def test_unit_normalized_risk_is_equal_by_donor(self):
        prediction = fp64([1., 3., 7.]).reshape(-1, 1, 1).requires_grad_()
        calibrated = UnifiedObservationLoss(unit_normalize=True)(
            torch.zeros_like(prediction), prediction, observation_donor_ids=[0, 0, 1],
        )
        self.assertEqual(calibrated.item(), 4.5)
        gradient, = torch.autograd.grad(calibrated, prediction)
        torch.testing.assert_close(gradient.flatten(), fp64([.25, .25, .5]))
        counts = torch.tensor([[2, 0], [0, 0], [2, 0], [3, 0], [0, 0]])
        got = compute_unit_normalized_loss(counts, fp64([1, 1]).expand_as(counts),
                                           kind="multinomial", donor_ids=[0, 0, 1, 1, 2])
        self.assertAlmostEqual(got.item(), 2.25 * log(2), delta=1e-12)

    def test_informative_sampling_is_unbiased_and_reduces_sparse_odds_variance(self):
        a, b = torch.zeros(80, dtype=torch.long), torch.zeros(80, dtype=torch.long)
        a[:4], b[4:8] = torch.tensor([1, 1, 1, 2]), 1
        candidate_pairs = torch.triu_indices(80, 80, 1).T
        counts = torch.stack((a, b))
        tables = counts[:, candidate_pairs].transpose(0, 1)
        exact = UnifiedObservationLoss.conditional_odds(tables, log_odds=fp64(0.))
        full, full_weight = sample_informative_odds_tables(a, b)
        self.assertTrue(torch.equal(full, candidate_pairs[exact.valid]))
        self.assertEqual((full.size(0), full_weight), (16, 1.))
        gen = torch.Generator().manual_seed(133)
        selected, weight = sample_informative_odds_tables(a, b, candidate_pairs, max_tables=1, generator=gen)
        self.assertTrue((full == selected).all(-1).any())
        self.assertEqual(weight, 16.)

        # Enumerate both single-table sampling distributions, including the
        # empty-gradient draws when sampling uniformly from all declared pairs.
        gradient = -exact.score_gradient
        naive = candidate_pairs.size(0) * gradient
        stratified = weight * gradient[exact.valid]
        torch.testing.assert_close(stratified.mean(), gradient.sum(), rtol=0, atol=1e-12)
        torch.testing.assert_close(stratified.mean(), naive.mean(), rtol=0, atol=1e-12)
        self.assertGreater((naive.var(unbiased=False) / stratified.var(unbiased=False)).item(), 180)
        torch.testing.assert_close(weight * exact.nll[exact.valid].mean(), exact.nll.sum())
        empty, empty_weight = sample_informative_odds_tables(a * 0, b)
        self.assertEqual((empty.shape, empty_weight), ((0, 2), 0.))

    def test_direct_call_retains_prediction_gradient(self):
        loss = UnifiedObservationLoss()
        counts = torch.tensor([[1, 3], [2, 4]])
        prediction = torch.ones_like(counts, dtype=torch.float32, requires_grad=True)
        nll = loss(counts, prediction)
        torch.testing.assert_close(nll, loss.calibrated(counts, prediction))
        nll.backward()
        torch.testing.assert_close(prediction.grad, 1 - counts.to(prediction))
        with self.assertRaisesRegex(ValueError, "integer donor ID"):
            loss.donor_mean(nll, prediction)

    def test_efficiency_axis_is_explicit_when_blocks_equal_supports(self):
        loss = UnifiedObservationLoss()
        counts = torch.zeros(2, 2, 2)
        prediction = torch.ones_like(counts)
        efficiency = fp64([[1, 2], [4, 8]])
        with self.assertRaisesRegex(ValueError, "gene efficiencies"):
            loss(counts, prediction, efficiency=efficiency)
        torch.testing.assert_close(loss(counts, prediction, efficiency=efficiency[:, None]), fp64([6, 24]))
        torch.testing.assert_close(loss(counts, prediction, efficiency=efficiency[0]), fp64([6, 6]))
        with self.assertRaisesRegex(ValueError, "explicit"):
            loss.calibrated(counts[..., 0].flatten(), prediction[..., 0].flatten())

    def test_empty_support_and_positive_off_support_counts(self):
        loss = UnifiedObservationLoss()
        empty = torch.zeros(2, 2, requires_grad=True)
        counts = torch.zeros_like(empty)
        combined = loss(counts, empty) + loss.multinomial(counts, empty).sum()
        self.assertEqual(combined.item(), 0.)
        gradient, = torch.autograd.grad(combined, empty)
        self.assertTrue(torch.isfinite(gradient).all())
        for observed, predicted in (([1, 0], [0., 0.]), ([1, 0], [0., 2.])):
            with self.assertRaisesRegex(ValueError, "positive support"):
                loss.multinomial(torch.tensor(observed), fp64(predicted))
            with self.assertRaisesRegex(ValueError, "positive support"):
                loss(torch.tensor([observed]), fp64([predicted]))
        with self.assertRaisesRegex(ValueError, "positive support"):
            loss.multinomial(torch.tensor([1, 0]), fp64([1, 2]), capture=fp64([0, 1]))

    def test_sparse_high_depth_calibrated_and_odds_gradients(self):
        loss = UnifiedObservationLoss()
        counts = torch.zeros(2, 4, 250, dtype=torch.int64)
        counts[0, 0, 0], counts[1, 3, 200] = 5000, 3
        prediction = torch.full(counts.shape, .01, dtype=torch.float32)
        prediction[0, 0, 0], prediction[1, 3, 200] = 5000., 1.
        prediction.requires_grad_()
        poisson_nll = loss(counts, prediction)
        reference = -poisson.logpmf(counts.numpy(), prediction.detach().double().numpy()).sum((1, 2))
        torch.testing.assert_close(poisson_nll, fp64(reference), atol=1e-10, rtol=0)
        gradient, = torch.autograd.grad(poisson_nll.sum(), prediction)
        torch.testing.assert_close(gradient, 1. - counts / prediction)

        odds = fp64([-30., -5., 0., 5., 30.]).requires_grad_()
        y = torch.tensor([[2700, 2300], [2300, 2700]]).expand(5, -1, -1)
        result = loss.conditional_odds(y, log_odds=odds)
        grad, = torch.autograd.grad(result.nll.sum(), odds)
        support = np.arange(5001.)
        shift = support - 2700
        log_weight = -2 * (gammaln(support + 1) + gammaln(5001 - support))
        log_weight = log_weight - log_weight[2700] + odds.detach().numpy()[:, None] * shift
        normalizer = logsumexp(log_weight, axis=1)
        torch.testing.assert_close(result.nll, fp64(normalizer), rtol=0, atol=1e-10)
        torch.testing.assert_close(grad, fp64(np.exp(log_weight - normalizer[:, None]) @ shift),
                                   rtol=0, atol=1e-7)

    def test_two_by_two_odds_cancel_budget_but_fine_count_terms_supervise_it(self):
        loss = UnifiedObservationLoss()
        field = ConservativeGeneAllocationField(1, 1, 1, learn_budgets=True).double()
        with torch.no_grad():
            field.child_program.weight.fill_(.4)
        children = fp64([[[1.], [-1.]]])
        counts = torch.tensor([[[0, 4], [3, 2]]])
        areas = fp64([[1., 1.]])
        descriptors = fp64([[1.], [-1.]])
        support = torch.ones(1, dtype=torch.bool)
        anchors = torch.ones(2, dtype=torch.bool)
        budget_weight = field.budget_head.weight

        def allocate(weight):
            with torch.no_grad():
                budget_weight.fill_(weight)
            return field.allocate_children(fp64([[3., 6.]]), children, areas, descriptors, anchors, support)

        before = allocate(0.)
        before_odds = loss.conditional_odds(counts, before).nll.detach()
        after = allocate(.65)
        self.assertGreater((after - before).abs().max().item(), .1)
        odds = loss.conditional_odds(counts, after).nll
        torch.testing.assert_close(odds, before_odds, rtol=0, atol=1e-12)
        budget_gradient, = torch.autograd.grad(odds.sum(), budget_weight, retain_graph=True)
        self.assertLess(budget_gradient.abs().item(), 1e-12)
        for budget_nll in (loss.multinomial(counts.mT, after.mT), loss(counts, after)):
            gradient, = torch.autograd.grad(budget_nll.sum(), budget_weight, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().item(), .1)
        with self.assertRaisesRegex(ValueError, "cannot supervise"):
            loss.conditional_odds(counts, after, supervise_budgets=True)

    def test_exact_conditional_odds_invariance_and_gradient(self):
        y = torch.tensor([[[3, 5], [4, 2]], [[0, 4], [3, 2]], [[0, 0], [0, 0]], [[0, 0], [0, 7]]])
        f = fp64([[[1.1, 3.2], [2.4, 1.3]], [[1.7, 4.1], [.8, 5.7]],
                  [[0, 0], [0, 0]], [[0, 0], [0, 0]]])
        loss = UnifiedObservationLoss()
        result = loss.conditional_odds(y, f)
        for extent in [1., 200.]:
            rng = np.random.default_rng(808)
            d = fp64(rng.uniform(-extent, extent, (4, 2, 1))).exp()
            q = fp64(rng.uniform(-extent, extent, (4, 1, 2))).exp()
            scaled = loss.conditional_odds(y, d * f * q)
            torch.testing.assert_close(scaled.nll, result.nll, rtol=0, atol=1e-12)
            torch.testing.assert_close(scaled.score_gradient, result.score_gradient, rtol=0, atol=1e-12)
        self.assertEqual(result.valid.tolist(), [True, True, False, False])
        torch.testing.assert_close(result.nll[2:], fp64([0, 0]), rtol=0, atol=0)
        chosen = f[:2]
        delta = ((chosen[:, 0, 0] * chosen[:, 1, 1]) / (chosen[:, 0, 1] * chosen[:, 1, 0])).log()
        delta.requires_grad_()
        result = loss.conditional_odds(y[:2], log_odds=delta)
        (gradient,) = torch.autograd.grad(result.nll.sum(), delta)
        for i, table in enumerate(y[:2].numpy()):
            distribution = nchypergeom_fisher(table.sum(), table[:, 0].sum(), table[0].sum(),
                                             np.exp(delta[i].item()))
            k = table[0, 0]
            support = np.arange(distribution.support()[0], distribution.support()[1] + 1)
            independent_grad = np.dot(support, distribution.pmf(support)) - k
            self.assertAlmostEqual(result.nll[i].item(), -distribution.logpmf(k), delta=1e-12)
            self.assertAlmostEqual(gradient[i].item(), independent_grad, delta=1e-10)
        torch.testing.assert_close(gradient, -result.score_gradient, rtol=0, atol=1e-12)
        h = .001

        def nll_at(step):
            return loss.conditional_odds(y[:2], log_odds=delta.detach() + step).nll

        finite_diff = (-nll_at(2*h) + 8*nll_at(h) - 8*nll_at(-h) + nll_at(-2*h)) / (12*h)
        torch.testing.assert_close(gradient, finite_diff, rtol=0, atol=1e-10)

    def test_calibrated_and_multinomial_against_scipy(self):
        loss = UnifiedObservationLoss()
        y, f = fp64([[0, 3], [2, 1]]), fp64([[0, 2], [1, 3]])
        d, q, b = fp64([2, 3]), fp64([.5, 1.2]), fp64([[0, .3], [.4, .7]])
        mu = (d[:, None] * q * f + b).numpy()
        args = dict(exposure=d, efficiency=q, background=b)
        self.assertAlmostEqual(loss.calibrated(y, f, **args).item(), -poisson.logpmf(y, mu).sum(), delta=1e-12)
        size = 2.5
        want_nb = -nbinom.logpmf(y, size, size / (size + mu)).sum()
        self.assertAlmostEqual(loss.calibrated(y, f, dispersion=size, **args).item(), want_nb, delta=1e-12)
        children = fp64([[4, 0, 3], [0, 0, 0]])
        pred, capture = fp64([[2, 0, 6], [0, 0, 0]]), fp64([1, .2, .5])
        want = -multinomial.logpmf([4, 0, 3], n=7, p=[.4, 0., .6])
        torch.testing.assert_close(loss.multinomial(children, pred, capture=capture), fp64([want, 0.]),
                                   rtol=0, atol=1e-12)
        allocation = loss.multinomial(children, pred * 7, capture=capture)
        torch.testing.assert_close(allocation, fp64([want, 0.]), rtol=0, atol=1e-12)
        balanced = loss(fp64([1., 3., 6., 99., 50.]), [10, 10, 28, 28, 122], [True, True, True, False, False])
        self.assertEqual(balanced.item(), 4.)

    def test_fp32_end_to_end_with_invalid_and_extreme_tables(self):
        integrator = ApertureIntegrator([box(-1, 0, 0, 1), box(0, 0, 1, 1)])
        logits = torch.tensor([[.2, 1.], [-.3, .9]], dtype=torch.float32, requires_grad=True)
        weights, integrated = integrator([box(-1, 0, 0, 1), box(0, 0, 1, 1)], logits.exp())
        loss = UnifiedObservationLoss()
        y = torch.tensor([[0, 4], [3, 2]])
        odds = loss.conditional_odds(torch.stack([y, torch.zeros_like(y)]), integrated.expand(2, -1, -1))
        nll = torch.cat([loss.calibrated(y, integrated).view(1), loss.multinomial(y[:, 0], integrated[:, 0]).view(1),
                         odds.nll])
        total = loss(nll, [3, 3, 9, 10], torch.cat([torch.ones(2, dtype=torch.bool), odds.valid]))
        total.backward()
        self.assertEqual(integrated.dtype, torch.float32)
        self.assertEqual(weights.dtype, torch.float64)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        extreme = fp64([-1000, 1000]).requires_grad_()
        odds = loss.conditional_odds(y.expand(2, -1, -1), log_odds=extreme)
        (gradient,) = torch.autograd.grad(odds.nll.sum(), extreme)
        torch.testing.assert_close(gradient, fp64([0, 3]), rtol=0, atol=1e-12)
        self.assertTrue(torch.isfinite(odds.nll).all())
        zeros = torch.zeros((2, 2), requires_grad=True)
        odds = loss.conditional_odds(torch.zeros_like(y), zeros)
        loss(odds.nll, [0], odds.valid).backward()
        torch.testing.assert_close(zeros.grad, torch.zeros_like(zeros), rtol=0, atol=0)


class GeometryInformationTests(unittest.TestCase):
    def test_schur_uses_unsquared_nuisance_rank(self):
        target = fp64([[0., 0.], [1., 0.], [0., 1.]])
        nuisance = fp64([[1., 0.], [0., 1.], [0., 0.]])
        weight = fp64([1., 1., 1.])
        expected = fp64([[0., 0.], [0., 1.]])
        for scale in (1., 1e-7):
            rescaled = nuisance * fp64([1., scale])
            result = schur_profiled_fisher(target, rescaled, weight)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertEqual(profiled_fisher_information(target[:, 0], rescaled, weight).item(), 0.)

    def test_joint_identifiability_is_rotation_invariant(self):
        axis_information = torch.diag_embed(fp64([[1., 0.], [0., 1.]]))
        rotation = fp64([[1., -1.], [1., 1.]]) / 2**.5
        identity = torch.eye(2, dtype=torch.float64)
        for basis in (identity, rotation):
            self.assertFalse(joint_subspace_identifiability(axis_information, basis))
            self.assertFalse(joint_subspace_identifiability(rotation.T @ axis_information @ rotation, basis))
            self.assertTrue(joint_subspace_identifiability(axis_information + .2 * identity, basis))

    def test_schur_rejects_translation_and_preserves_orthogonal_interface(self):
        translation = fp64([1, -1, 0, 0])
        interface = fp64([0, 0, 2, -2])
        j = torch.stack([translation, interface]).requires_grad_()
        J = torch.stack([translation, 2 * translation], dim=-1).requires_grad_()
        W = fp64([2, 2, 3, 3])
        info = profiled_fisher_information(j, J, W)
        self.assertLess(info[0].item(), 1e-10)
        self.assertGreater(info[1].item(), 0.)
        torch.testing.assert_close(info[1], (W * interface.square()).sum(), rtol=0, atol=1e-12)
        prior = fp64([[.4, .1], [.1, .7]])
        dense = torch.diag(W) + .1
        got = profiled_fisher_information(j, J, dense, prior, ridge=.01)
        A, weight = J.detach().numpy(), dense.numpy()
        rhs = j.detach().numpy() @ weight @ A
        gram = A.T @ weight @ A + prior.numpy() + .01 * np.eye(2)
        expected = ((j.detach().numpy() @ weight) * j.detach().numpy()).sum(-1)
        expected -= (rhs * np.linalg.solve(gram, rhs.T).T).sum(-1)
        torch.testing.assert_close(got, fp64(expected), rtol=0, atol=1e-12)
        gradients = torch.autograd.grad(info.sum() + got.sum(), (j, J))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_donor_spectrum_rejects_single_donor_and_null_directions(self):
        donor_grams = torch.diag_embed(fp64([[3., 30., 0.], [4., 0., 0.], [2., 0., 0.]]))
        basis = donor_supported_subspace(donor_grams, min_information=.1)
        torch.testing.assert_close(basis @ basis.T, torch.diag(fp64([1, 0, 0])), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
