"""Regression contracts for conservative KL-semi-relaxed allocation."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.baselines.models import neighbors
from virtualst.paradigm import (
    BalancedAllocationField,
    calibrate_allocation_hyperparams,
    calibrate_allocation_temperature,
)
from virtualst.paradigm.alpha_balanced_field import BalancedChildPriceSolver


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class ParadigmV22Tests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(224)
        self.raw = torch.tensor(
            [[[1.1, .3, -.2, .5], [-.6, .9, .2, -.4], [.2, -.5, .6, 1.]]],
            dtype=torch.float64,
        )
        self.area = self.raw.new_tensor([[1.2, .7, 1.6]])
        self.mass = self.raw.new_tensor([[2.1, 1.8, .9, 1.5]])
        self.anchors = torch.tensor([True, False, True, True])
        self.support = torch.tensor([True])

    def draw(self, *shape):
        return torch.randn(shape, generator=self.generator, dtype=torch.float64)

    def solver_prices(self, raw, area, mass, gamma):
        anchor_mass = mass[:, self.anchors]
        budget = area / area.sum(1, keepdim=True) * anchor_mass.sum(1, keepdim=True)
        return BalancedChildPriceSolver.solve(raw[:, :, self.anchors], budget, anchor_mass, gamma)

    def solver_allocation(self, raw, area, mass, gamma):
        prices = self.solver_prices(raw, area, mass, gamma)
        scores = raw if gamma == 1 else raw + area.log().log_softmax(1)[..., None]
        return (scores + prices[..., None]).softmax(1) * mass[:, None], prices

    @staticmethod
    def local_logit_field():
        field = BalancedAllocationField(2, 2, 2).double()
        field.child_program.weight.requires_grad_(False).zero_()
        return field

    def test_integer_pixel_neighbors(self):
        for dtype, offset in ((np.int32, 50_000), (np.int64, 5_000_000_000)):
            with self.subTest(dtype=dtype):
                xy = np.array([[0, 0], [offset, 0], [offset + 1, 0], [0, 1]], dtype=dtype)
                expected = np.array([[3, 1], [2, 0], [1, 0], [0, 1]])
                np.testing.assert_array_equal(neighbors(xy, k=2), expected)

    def test_conservation_and_kl_stationarity(self):
        field = self.local_logit_field()
        children, genes = self.draw(1, 3, 2), self.draw(4, 2)
        prior = self.area / self.area.sum(1, keepdim=True)
        budget = prior * self.mass[:, self.anchors].sum(1, keepdim=True)
        for gamma in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(gamma=gamma):
                actual, prices = field(
                    self.mass, children, self.area, genes, self.anchors, self.support,
                    local_prior_logits=self.raw, return_prices=True, row_relaxation=gamma,
                )
                reference, solver_prices = self.solver_allocation(self.raw, self.area, self.mass, gamma)
                for output in (actual, reference):
                    self.assertLess((output.sum(1) - self.mass).abs().max().item(), 1e-12)
                torch.testing.assert_close(actual, reference, atol=1e-12, rtol=0)
                torch.testing.assert_close(prices, solver_prices, atol=1e-12, rtol=0)

                if gamma == 0:
                    self.assertEqual(prices.count_nonzero().item(), 0)
                    expected = (self.raw + prior.log()[..., None]).softmax(1) * self.mass[:, None]
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
                else:
                    expected = budget if gamma == 1 else budget * (-prices * (1 - gamma) / gamma).exp()
                    torch.testing.assert_close(actual[:, :, self.anchors].sum(2), expected, atol=1e-12, rtol=2e-12)

    def test_primal_continuity_at_both_endpoints(self):
        field = self.local_logit_field()
        inputs = self.mass, self.draw(1, 3, 2), self.area, self.draw(4, 2), self.anchors, self.support
        for endpoint, nearby in ((0.0, 1e-8), (1.0, 1 - 1e-8)):
            with self.subTest(endpoint=endpoint):
                for allocate in (
                    lambda gamma: self.solver_allocation(self.raw, self.area, self.mass, gamma)[0],
                    lambda gamma: field(*inputs, local_prior_logits=self.raw, row_relaxation=gamma),
                ):
                    torch.testing.assert_close(allocate(nearby), allocate(endpoint), atol=2e-8, rtol=0)

    def test_unseen_insertion_leaves_prices_and_anchor_allocations_bitwise_equal(self):
        field = BalancedAllocationField(2, 2, 2, hidden_dim=64).double()
        children, genes = self.draw(1, 3, 2), self.draw(17, 2)
        anchors = torch.arange(17) % 2 == 0
        masses = self.draw(1, 17).exp()
        extended_genes = torch.cat((genes, self.draw(50, 2)))
        extended_masses = torch.cat((masses, self.draw(1, 50).exp()), dim=1)
        extended_anchors = torch.cat((anchors, torch.zeros(50, dtype=torch.bool)))
        for gamma in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(gamma=gamma):
                opts = dict(return_prices=True, row_relaxation=gamma)
                base, base_price = field(masses, children, self.area, genes, anchors, self.support, **opts)
                extended, extended_price = field(
                    extended_masses, children, self.area, extended_genes, extended_anchors, self.support, **opts,
                )
                self.assertTrue(torch.equal(base_price, extended_price))
                self.assertTrue(torch.equal(base, extended[:, :, :genes.size(0)]))
                torch.testing.assert_close(extended.sum(1), extended_masses, atol=1e-12, rtol=0)

    def test_float64_gradcheck_prices_and_field(self):
        field = self.local_logit_field()
        children, genes = self.draw(1, 3, 2), self.draw(4, 2)
        arguments = tuple(x.clone().requires_grad_() for x in (self.raw, self.area, self.mass))
        for gamma in (0.0, 0.3, 0.7, 1.0):
            with self.subTest(gamma=gamma):
                def prices(raw, area, mass):
                    return self.solver_prices(raw, area, mass, gamma)

                def allocate(raw, area, mass):
                    return field(
                        mass, children, area, genes, self.anchors, self.support,
                        local_prior_logits=raw, row_relaxation=gamma,
                    )

                for evaluate in (prices, allocate):
                    self.assertTrue(torch.autograd.gradcheck(evaluate, arguments, eps=1e-5, atol=1e-10, rtol=1e-8))

    def test_zero_relaxation_has_no_cross_gene_gradient(self):
        raw, area, mass = (x.clone().requires_grad_() for x in (self.raw, self.area, self.mass))
        output, _ = self.solver_allocation(raw, area, mass, 0.0)
        d_raw, d_area, d_mass = torch.autograd.grad(output[0, 0, 0], (raw, area, mass))
        self.assertEqual(d_raw[:, :, 1:].count_nonzero().item(), 0)
        self.assertEqual(d_mass[:, 1:].count_nonzero().item(), 0)
        self.assertGreater(d_area.abs().sum().item(), 0)

    def test_nonlinear_child_program_and_ragged_batches(self):
        field = BalancedAllocationField(3, 2, 4, program_dim=3, hidden_dim=64, row_relaxation=0.5).double()
        self.assertIsInstance(BalancedAllocationField(3, 2, 4).child_program, nn.Linear)
        self.assertEqual(tuple(type(layer) for layer in field.child_program),
                         (nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear))
        self.assertEqual(field.child_program(self.draw(2, 3, 4, 2)).shape, (2, 3, 4, 3))
        children = self.draw(6, 2).requires_grad_()
        genes, area, mass = self.draw(4, 3), self.draw(6).exp(), self.draw(3, 4).exp()
        parent_id = torch.tensor([1, 0, 2, 2, 1, 2])
        support = self.support.expand(3)
        output, prices = field.forward_packed(
            mass, children, area, genes, self.anchors, support, parent_id, return_prices=True,
        )
        full_mass = output.new_zeros(mass.shape).index_add(0, parent_id, output)
        torch.testing.assert_close(full_mass, mass, atol=1e-12, rtol=0)
        for parent in range(3):
            rows = parent_id == parent
            dense, dense_prices = field.allocate_children(
                mass[parent:parent + 1], children[rows][None], area[rows][None], genes,
                self.anchors, self.support, return_prices=True, row_relaxation=0.5,
            )
            torch.testing.assert_close(output[rows], dense[0], atol=1e-12, rtol=0)
            torch.testing.assert_close(prices[rows], dense_prices[0], atol=1e-12, rtol=0)
        raw = field.child_program(children) @ genes.T
        mass_anchor = mass[:, self.anchors]
        block_area = torch.zeros(3, dtype=area.dtype).index_add(0, parent_id, area)
        budget = area / block_area[parent_id] * mass_anchor.sum(1)[parent_id]
        packed_prices = BalancedChildPriceSolver.forward_packed(
            raw[:, self.anchors], mass_anchor, budget, parent_id, row_relaxation=0.5,
        )
        torch.testing.assert_close(prices, packed_prices, atol=1e-12, rtol=0)

        overridden, zero_prices = field.forward_packed(
            mass, children, area, genes, self.anchors, support, parent_id,
            return_prices=True, row_relaxation=0.0,
        )
        self.assertEqual(zero_prices.count_nonzero().item(), 0)
        self.assertGreater((output - overridden).abs().max().item(), 1e-6)
        (output * self.draw(6, 4)).sum().backward()
        for parameter in (*field.child_program.parameters(), children):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_nonlinear_budget_head_initializes_to_area_and_learns(self):
        legacy = BalancedAllocationField(2, 2, 2, learn_budgets=True)
        self.assertIsInstance(legacy.budget_head, nn.Linear)
        self.assertIsNone(legacy.budget_head.bias)
        field = BalancedAllocationField(2, 2, 2, learn_budgets=True, hidden_dim=64).double()
        head = field.budget_head
        self.assertEqual(tuple(type(layer) for layer in head), (nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear))
        self.assertEqual(head[0].out_features, 64)
        self.assertEqual(head[-1].weight.count_nonzero().item(), 0)
        self.assertEqual(head[-1].bias.count_nonzero().item(), 0)
        leading = head(self.draw(2, 3, 4, 2))
        self.assertEqual(leading.shape, (2, 3, 4, 1))
        self.assertEqual(leading.count_nonzero().item(), 0)

        children, genes = self.draw(1, 3, 2), self.draw(4, 2)
        allocation = field(self.mass, children, self.area, genes, self.anchors, self.support)
        anchor_budget = allocation[..., self.anchors].sum(-1)
        expected = self.area / self.area.sum(1, keepdim=True)
        expected = expected * self.mass[..., self.anchors].sum(-1, keepdim=True)
        torch.testing.assert_close(anchor_budget, expected, atol=1e-12, rtol=0)
        anchor_budget[0, 0].backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters()))
        self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)

    def test_seen_residual_learns_and_leaves_fifty_unseen_genes_isolated(self):
        field = BalancedAllocationField(2, 2, 2, hidden_dim=64, seen_genes=8).double()
        children, genes = self.draw(1, 3, 2), self.draw(8, 2)
        anchors = torch.arange(8) % 2 == 0
        masses = self.draw(1, 8).exp()
        query = torch.arange(8)
        mapping = query.roll(3)
        prior = self.draw(1, 3, 8)
        head = field.seen_residual_head
        self.assertEqual(tuple(type(layer) for layer in head), (nn.Linear, nn.LayerNorm, nn.GELU, nn.Linear))
        self.assertEqual(head[-1].weight.count_nonzero().item(), 0)
        self.assertEqual(head[-1].bias.count_nonzero().item(), 0)
        linear = BalancedAllocationField(2, 2, 2, seen_genes=8).seen_residual_head
        self.assertIsInstance(linear, nn.Linear)
        self.assertEqual(linear.weight.count_nonzero().item(), 0)
        self.assertEqual(linear.bias.count_nonzero().item(), 0)
        zero_residual = field.compute_raw_logits(children, genes, anchors, prior, torch.full_like(query, -1))
        self.assertTrue(torch.equal(field.compute_raw_logits(children, genes, anchors, prior), zero_residual))

        opts = dict(local_prior_logits=prior, seen_gene_index=mapping)
        base = field(masses, children, self.area, genes, anchors, self.support, **opts)
        (base[..., anchors] * self.draw(1, 3, 4)).sum().backward()
        self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            head[-1].weight.copy_(.2 * self.draw(8, 64))

        default = field.compute_raw_logits(children, genes, anchors, prior)
        explicit = field.compute_raw_logits(children, genes, anchors, prior, query)
        self.assertTrue(torch.equal(default, explicit))
        extended_genes = torch.cat((genes, self.draw(50, 2)))
        extended_masses = torch.cat((masses, self.draw(1, 50).exp()), dim=1)
        extended_anchors = torch.cat((anchors, torch.zeros(50, dtype=torch.bool)))
        extended_mapping = torch.cat((mapping, torch.full((50,), -1)))
        extended_prior = torch.cat((prior, self.draw(1, 3, 50)), dim=-1)
        raw = field.compute_raw_logits(children, extended_genes, extended_anchors, extended_prior, extended_mapping)
        descriptor_only = field.compute_raw_logits(children, extended_genes, extended_anchors, extended_prior)
        self.assertTrue(torch.equal(raw[..., 8:], descriptor_only[..., 8:]))
        self.assertGreater((raw[..., :8] - descriptor_only[..., :8]).abs().max().item(), 0)

        for gamma in (0., .25, .5, 1.):
            with self.subTest(gamma=gamma):
                opts = dict(return_prices=True, row_relaxation=gamma, temperature=.8)
                base, prices = field(
                    masses, children, self.area, genes, anchors, self.support,
                    local_prior_logits=prior, seen_gene_index=mapping, **opts,
                )
                extended, extended_prices = field(
                    extended_masses, children, self.area, extended_genes, extended_anchors, self.support,
                    local_prior_logits=extended_prior, seen_gene_index=extended_mapping, **opts,
                )
                self.assertTrue(torch.equal(prices.view(torch.int64), extended_prices.view(torch.int64)))
                self.assertTrue(torch.equal(base.contiguous().view(torch.int64),
                                            extended[..., :8].contiguous().view(torch.int64)))
                packed, packed_prices = field.forward_packed(
                    extended_masses, children[0], self.area[0], extended_genes, extended_anchors, self.support,
                    torch.zeros(3, dtype=torch.long), local_prior_logits=extended_prior[0],
                    seen_gene_index=extended_mapping, **opts,
                )
                self.assertTrue(torch.equal(extended[0], packed))
                self.assertTrue(torch.equal(extended_prices[0], packed_prices))

    @torch.no_grad()
    def test_temperature_scales_density_and_matches_calibration_nll(self):
        field = self.local_logit_field()
        field.budget_head = nn.Linear(2, 1, bias=False, dtype=torch.float64)
        field.budget_head.weight.copy_(self.raw.new_tensor([[4., -3.]]))
        children = self.raw.new_tensor([[[2., 0.], [0., 0.], [-2., 0.]]])
        area = self.raw.new_tensor([[20., 0.5, 0.125]])
        genes = self.draw(4, 2)
        counts = self.raw.new_tensor([[[4., 6., 8., 4.], [4., 6., 8., 4.], [4., 6., 8., 4.]]])
        mass = counts.sum(1)
        raw = field.compute_raw_logits(children, genes, self.anchors, self.raw)
        effective_area = area * field.budget_head(children).squeeze(-1).exp()
        self.assertGreater((effective_area.max() / effective_area.min()).item(), 1e9)
        uniform = (mass[:, None] / children.size(1)).expand_as(counts)
        for t in (0., .25, .8, 1.):
            for gamma in (0., .25, .5, 1.):
                with self.subTest(temperature=t, relaxation=gamma):
                    predicted, prices = field(
                        mass, children, area, genes, self.anchors, self.support, local_prior_logits=self.raw,
                        temperature=t, row_relaxation=gamma, return_prices=True,
                    )
                    if t == 0.:
                        self.assertLess((predicted - uniform).abs().max().item(), 1e-13)
                        self.assertEqual(prices.count_nonzero().item(), 0)
                    probabilities = predicted / mass[:, None]
                    multinomial = torch.distributions.Multinomial(probs=probabilities.mT, validate_args=False)
                    expected_nll = -multinomial.log_prob(counts.mT).sum(1).mean().item()
                    _, _, nll = calibrate_allocation_hyperparams(
                        counts, mass, raw, effective_area, self.anchors, temp_grid=(t,), relaxation_grid=(gamma,),
                    )
                    self.assertLess(abs(nll - expected_nll), 1e-12)
        t, gamma, nll = calibrate_allocation_hyperparams(counts, mass, raw, effective_area, self.anchors)
        self.assertEqual((t, gamma), (0., 0.))
        _, legacy_nll = calibrate_allocation_temperature(counts, mass, raw, effective_area, self.anchors, grid=(0.,))
        self.assertGreater(legacy_nll, nll)
        self.assertEqual((0., 1., legacy_nll), calibrate_allocation_hyperparams(
            counts, mass, raw, effective_area, self.anchors, (0.,), (1.,), scale_area_with_temp=False,
        ))

    def test_calibration_zero_temperature_uniform_over_active_children(self):
        counts = self.raw.new_tensor([[[7., 4.], [0., 0.], [7., 4.]], [[0., 0.], [12., 8.], [0., 0.]]])
        area = self.raw.new_tensor([[100., 0., 1.], [0., 8., 0.]])
        raw = self.draw(2, 3, 2)
        anchors = torch.ones(2, dtype=torch.bool)
        uniform = torch.distributions.Multinomial(probs=area.new_tensor([.5, .5]), validate_args=False)
        expected = -uniform.log_prob(counts[0, [0, 2]].T).sum().item() / 2
        for mask in (area > 0, area[..., None] > 0):
            t, gamma, nll = calibrate_allocation_hyperparams(
                counts, counts.sum(1), raw, area, anchors, active_mask=mask,
            )
            self.assertEqual((t, gamma), (0., 0.))
            self.assertLess(abs(nll - expected), 1e-12)

    def test_calibration_selects_relaxed_and_hard_density(self):
        anchor_mask = torch.tensor([True, True])
        counts = self.raw.new_tensor([[[85., 70.], [15., 30.]]])
        mass = counts.sum(1)
        area = self.raw.new_tensor([[3., 2.]])
        probability = counts / mass[:, None]
        heterogeneous = (probability / (area / area.sum(1, keepdim=True))[..., None]).log()
        alpha, gamma, nll = calibrate_allocation_hyperparams(counts, mass, heterogeneous, area, anchor_mask)
        self.assertEqual((alpha, gamma), (1.0, 0.0))
        _, hard_nll = calibrate_allocation_temperature(counts, mass, heterogeneous, area, anchor_mask)
        self.assertLess(nll, hard_nll)

        counts = self.raw.new_tensor([[[80., 20.], [20., 80.]]])
        mass = counts.sum(1)
        area = torch.ones_like(area)
        hard = (counts / mass[:, None]).log() + self.raw.new_tensor([[[1.5], [-1.5]]])
        alpha, gamma, nll = calibrate_allocation_hyperparams(
            counts, mass, hard, area, anchor_mask, active_mask=self.support,
        )
        self.assertEqual((alpha, gamma), (1.0, 1.0))
        self.assertEqual((alpha, nll), calibrate_allocation_temperature(
            counts, mass, hard, area, anchor_mask,
            grid=(0.0, 0.25, 0.5, 0.8, 1.0), parent_supported=self.support,
        ))


if __name__ == "__main__":
    unittest.main()
