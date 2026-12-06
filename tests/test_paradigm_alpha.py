"""CPU contracts for Alpha's solver, query isolation, and protected roots."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.paradigm import NonlinearGeneQueryScorer
from virtualst.paradigm.alpha_balanced_field import (
    BalancedChildPriceSolver,
    ConservativeGeneAllocationField,
    sibling_cross_ratio,
)


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class AlphaTests(unittest.TestCase):
    """All fixtures use CPU FP64, and use seeded draws only where indicated."""

    def setUp(self):
        self.generator = torch.Generator(device="cpu").manual_seed(314159)

    def draw(self, *shape):
        return torch.randn(*shape, generator=self.generator, dtype=torch.float64, device="cpu")

    def near(self, first, second, tolerance):
        self.assertLess((first - second).abs().max().item(), tolerance)

    def test_p1_conserves_parent_masses_and_learned_anchor_budgets(self):
        field = ConservativeGeneAllocationField(3, 2, 3, learn_budgets=True).double()
        with torch.no_grad():
            field.budget_head.weight.copy_(torch.tensor([[0.3, -0.4]], dtype=torch.float64))
        parent = self.draw(3, 7).exp()
        child = self.draw(3, 4, 2)
        areas = self.draw(3, 4).exp()
        genes = self.draw(7, 3)
        anchors = torch.tensor([1, 0, 1, 1, 0, 1, 0], dtype=torch.bool)
        budget_score = 0.3 * child[..., 0] - 0.4 * child[..., 1]
        budget_weight = areas * budget_score.exp()
        tau = budget_weight / budget_weight.sum(1, keepdim=True) * parent[:, anchors].sum(1, keepdim=True)

        allocated, prices = field.allocate_children(
            parent, child, areas, genes, anchors, torch.ones(3, dtype=torch.bool), return_prices=True
        )
        self.near(allocated.sum(1), parent, 1e-12)
        self.near(allocated[:, :, anchors].sum(2), tau, 1e-12)
        self.near(prices.sum(1), torch.zeros(3, dtype=torch.float64), 1e-12)

    def test_prices_have_exact_implicit_gradients(self):
        logits = self.draw(2, 3, 4)
        mass = self.draw(2, 4).exp()
        tau = self.draw(2, 3).softmax(1) * mass.sum(1, keepdim=True)
        arguments = tuple(x.requires_grad_() for x in (logits, tau, mass))
        self.assertTrue(torch.autograd.gradcheck(BalancedChildPriceSolver.apply, arguments))

    def test_solver_recovers_budgets_from_sharp_logits(self):
        logits = torch.tensor([[[1000., -1000.], [-1000., 1000.]]], dtype=torch.float64)
        tau = torch.tensor([[2.25, 2.75]], dtype=torch.float64)
        mass = torch.tensor([[3., 2.]], dtype=torch.float64)
        price = BalancedChildPriceSolver.apply(logits, tau, mass)
        allocated = (logits + price[..., None]).softmax(1) * mass[:, None]
        self.near(allocated.sum(-1), tau, 1e-12)
        self.near(price.sum(1), torch.zeros(1, dtype=torch.float64), 1e-12)

    def test_stress_a_price_solver_120_cases(self):
        # Audit A uses 16 children, 250 anchors, and seeds 100–107 per regime and dtype.
        gene_index = torch.arange(250)
        for dtype in (torch.float64, torch.float32, torch.bfloat16):
            for regime in ("random", "separated", "tiny_budget", "mixed_mass", "large_total"):
                for seed in range(100, 108):
                    with self.subTest(dtype=dtype, regime=regime, seed=seed):
                        generator = torch.Generator(device="cpu").manual_seed(seed)
                        logits = torch.rand((1, 16, 250), generator=generator, dtype=torch.float64) * 30 - 15
                        logits[0, 0, 0], logits[0, -1, -1] = -15, 15
                        mass = torch.full((1, 250), 1e-6, dtype=torch.float64)
                        shares = torch.linspace(.6, 1.4, 16, dtype=torch.float64)
                        if regime == "separated":
                            logits.fill_(-15)
                            logits[0, gene_index % 16, gene_index] = 15
                            shares = torch.bincount(gene_index % 16, minlength=16).double()
                        if regime == "tiny_budget":
                            shares[0] = 1e-9
                        if regime in ("mixed_mass", "large_total"):
                            width, offset = (6, -6) if regime == "mixed_mass" else (5, -1)
                            mass = 10 ** (torch.rand(mass.shape, generator=generator, dtype=mass.dtype) * width + offset)
                        mass, logits = (x.to(dtype).requires_grad_() for x in (mass, logits))
                        total = mass.detach().double().sum()
                        tau = (shares[None] / shares.sum() * total).to(dtype).requires_grad_()
                        price = BalancedChildPriceSolver.apply(logits, tau, mass)
                        self.assertEqual(price.dtype, torch.float64)
                        allocated = (logits.double() + price[..., None]).softmax(1) * mass[:, None].double()
                        # Quantized totals can disagree. Check the proportional margins.
                        target = tau.double() / tau.double().sum() * total
                        torch.testing.assert_close(allocated.sum(-1), target, rtol=1e-10, atol=0)
                        torch.testing.assert_close(allocated.sum(1), mass.double(), rtol=1e-12, atol=0)
                        upstream = torch.randn(price.shape, generator=generator)
                        price_grad = torch.autograd.grad(
                            (price * upstream / upstream.norm()).sum(), (logits, tau, mass), retain_graph=True
                        )
                        weights = torch.randn(allocated.shape, generator=generator, dtype=torch.float64)
                        mass_grad = torch.autograd.grad((allocated * weights).sum(), (logits, tau, mass))
                        self.assertTrue(all(torch.isfinite(g).all() for g in (*price_grad, *mass_grad)))
                        self.assertLess(price_grad[1].double().abs().max().item() * total.item(), 2e8)
                        self.assertGreater(mass_grad[0].abs().max().item(), 0.)

    def test_stress_b_high_depth_preserves_prices_and_relative_budgets(self):
        logits = (.3 * self.draw(4, 16, 2)).requires_grad_()
        shares = self.draw(4, 16).softmax(1)
        proportion = torch.tensor([[.42, .58], [.55, .45], [.33, .67], [.51, .49]], dtype=torch.float64)
        # Totals from the STNet stress report, with deterministic fixture margins.
        totals = torch.tensor([28834, 35018, 43499, 119388], dtype=torch.float64)[:, None]
        mass = (proportion * totals).requires_grad_()
        tau = (shares * totals).requires_grad_()
        prices = BalancedChildPriceSolver.apply(logits, tau, mass)
        self.near(prices, BalancedChildPriceSolver.apply(logits, shares, proportion), 1e-12)
        allocated = (logits + prices[..., None]).softmax(1) * mass[:, None]
        torch.testing.assert_close(allocated.sum(-1), tau, rtol=2e-12, atol=0)
        gradients = torch.autograd.grad((allocated * self.draw(4, 16, 2)).sum(), (logits, tau, mass))
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().max().item(), 0.)
        with self.assertRaisesRegex(ValueError, "totals"):
            BalancedChildPriceSolver.apply(logits, tau * 1.2, mass)

    def test_near_disconnected_and_singular_price_adjoint(self):
        mass = torch.full((3, 2), 1e-6, dtype=torch.float64, requires_grad=True)
        tau = mass.detach().clone().requires_grad_()
        logits = torch.tensor([[[15., -15.], [-15., 15.]], [[500., -500.], [-500., 500.]],
                               [[.25, -.25], [-.25, .25]]], dtype=torch.float64, requires_grad=True)
        price = BalancedChildPriceSolver.apply(logits, tau, mass)
        for gradient in torch.autograd.grad(price[:, 0].sum(), (logits, tau, mass)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertEqual(gradient[:2].count_nonzero().item(), 0)
            self.assertGreater(gradient[2].abs().max().item(), 0.)

    def test_low_precision_allocation_preserves_both_margins(self):
        field = ConservativeGeneAllocationField(3, 3, 3).bfloat16()
        mass = self.draw(2, 20).exp().bfloat16()
        children = self.draw(2, 8, 3).bfloat16()
        descriptors = self.draw(20, 3).bfloat16()
        areas = self.draw(2, 8).exp().bfloat16()
        anchors = torch.ones(20, dtype=torch.bool)
        allocated = field.allocate_children(mass, children, areas, descriptors, anchors, torch.ones(2, dtype=torch.bool))
        self.assertEqual(allocated.dtype, torch.float32)
        torch.testing.assert_close(allocated.sum(1).double(), mass.double(), rtol=1e-6, atol=0)
        tau = (areas.double() / areas.double().sum(1, keepdim=True)) * mass.double().sum(1, keepdim=True)
        torch.testing.assert_close(allocated.sum(-1).double(), tau, rtol=1e-6, atol=0)

    def test_root_query_mass_avoids_intermediate_exponential_overflow(self):
        field = ConservativeGeneAllocationField(1, 1, 1)
        with torch.no_grad():
            field.root_program.weight.fill_(1.)
            field.root_program.bias.zero_()
            field.root_total.weight.zero_()
            field.root_total.bias.fill_(-46.)
        query_mass = field.predict_root(torch.ones(1, 1), torch.tensor([[0.], [100.]]),
                                        torch.tensor([True, False]))[0, 1]
        gradient, = torch.autograd.grad(query_mass, field.root_total.bias)
        expected = torch.tensor(54.).exp()
        torch.testing.assert_close(query_mass, expected)
        torch.testing.assert_close(gradient[0], expected)

    def test_nonlinear_head_shares_projection_query_isolation_and_frozen_roots(self):
        scorer = NonlinearGeneQueryScorer(3, hidden_dim=5)
        field = ConservativeGeneAllocationField(3, 2, 3, query_scorer=scorer).double()
        roots, children, genes = self.draw(2, 3), self.draw(2, 3, 2), self.draw(37, 3)
        areas = self.draw(2, 3).exp()
        anchors = torch.arange(37) % 3 == 0
        supported = torch.ones(2, dtype=torch.bool)
        field.freeze_root()
        root_mass = field.predict_root(roots, genes, anchors)
        nonlinear, prices = field.allocate_children(root_mass, children, areas, genes, anchors, supported,
                                                     return_prices=True)
        logits = scorer(field.child_program(children), genes)
        side = logits[:, 0] - logits[:, 1]
        self.near(sibling_cross_ratio(nonlinear), side[:, :, None] - side[:, None, :], 1e-12)
        field.query_scorer = None
        linear = field.allocate_children(root_mass, children, areas, genes, anchors, supported)
        self.assertGreater((nonlinear - linear).abs().max().item(), 1e-5)
        field.query_scorer = scorer
        target = areas / areas.sum(1, keepdim=True) * root_mass[:, anchors].sum(1, keepdim=True)
        for allocated in (linear, nonlinear):
            self.near(allocated.sum(1), root_mass, 1e-12)
            self.near(allocated[:, :, anchors].sum(-1), target, 1e-12)

        extended_genes = torch.cat((genes, self.draw(50, 3)))
        extended_anchors = torch.cat((anchors, torch.zeros(50, dtype=torch.bool)))
        extended_root = field.predict_root(roots, extended_genes, extended_anchors)
        extended, extended_prices = field.allocate_children(
            extended_root, children, areas, extended_genes, extended_anchors, supported, return_prices=True
        )
        self.assertTrue(torch.equal(extended_root[:, :37], root_mass))
        self.assertTrue(torch.equal(extended_prices, prices))
        self.assertTrue(torch.equal(extended[:, :, :37], nonlinear))
        optimizer = torch.optim.SGD(field.parameters(), lr=.1)
        (nonlinear * self.draw(2, 3, 37)).sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
                            for p in scorer.parameters()))
        optimizer.step()
        self.assertTrue(torch.equal(field.predict_root(roots, genes, anchors), root_mass))

    def test_p2_cross_ratios_and_fifty_unseen_queries(self):
        field = ConservativeGeneAllocationField(5, 3, 7).double()
        with torch.no_grad():
            field.child_program.weight.copy_(self.draw(7, 3) * 0.4)
        parent_features = self.draw(4, 5)
        child_features = self.draw(4, 3, 3)
        areas = self.draw(4, 3).exp()
        descriptors = self.draw(37, 7)
        anchors = torch.arange(37) % 5 == 0
        support = torch.ones((4, 37), dtype=torch.bool)
        parent = field.predict_root(parent_features, descriptors, anchors)
        allocation, prices = field.allocate_children(
            parent, child_features, areas, descriptors, anchors, support, return_prices=True
        )
        for left, right in ((0, 1), (0, 2), (1, 2)):
            optical_difference = field.child_program(child_features[:, left] - child_features[:, right])
            gene_difference = descriptors[:, None] - descriptors[None, :]
            identity = torch.einsum("pd,ghd->pgh", optical_difference, gene_difference)
            self.near(sibling_cross_ratio(allocation, left, right), identity, 1e-12)

        extended_descriptors = torch.cat((descriptors, self.draw(50, 7)))
        extended_anchors = torch.cat((anchors, torch.zeros(50, dtype=torch.bool)))
        extended_support = torch.cat((support, torch.ones((4, 50), dtype=torch.bool)), dim=1)
        extended_parent = field.predict_root(parent_features, extended_descriptors, extended_anchors)
        extended, extended_prices = field.allocate_children(
            extended_parent, child_features, areas, extended_descriptors,
            extended_anchors, extended_support, return_prices=True
        )
        self.near(extended_parent[:, :37], parent, 1e-14)
        self.near(extended_prices, prices, 1e-14)
        self.near(extended[:, :, :37], allocation, 1e-14)
        self.near(extended.sum(1), extended_parent, 1e-12)

    def test_parent_query_and_anchor_support_bypass_the_prices(self):
        field = ConservativeGeneAllocationField(2, 2, 3).double()
        with torch.no_grad():
            field.child_program.weight.copy_(self.draw(3, 2))
        parent = 0.3 + self.draw(4, 5).exp()
        child = self.draw(4, 3, 2)
        areas = self.draw(4, 3).exp()
        genes = self.draw(5, 3)
        anchors = torch.tensor([True, True, True, False, False])
        support = torch.tensor([[False, False, False, False, False],
                                [True, True, True, False, True],
                                [False, True, True, True, False],
                                [False, False, False, True, True]])
        share = areas / areas.sum(1, keepdim=True)
        baseline = parent[:, None] * share[..., None]
        allocated, prices = field.allocate_children(parent, child, areas, genes, anchors, support, return_prices=True)
        for row, gene in ((0, slice(None)), (1, 3), (2, 0), (2, 4), (3, slice(None))):
            self.near(allocated[row, :, gene], baseline[row, :, gene], 1e-12)
        self.assertGreater(prices[1].abs().max().item(), 1e-5)
        self.assertGreater((allocated[2, :, 3] - baseline[2, :, 3]).abs().max().item(), 1e-5)
        self.near(allocated.sum(1), parent, 1e-12)
        self.near(allocated[:, :, anchors].sum(2), share * parent[:, anchors].sum(1, keepdim=True), 1e-12)
        parent_mask = field.allocate_children(parent, child, areas, genes, anchors, support.any(1))
        self.near(parent_mask[0], baseline[0], 1e-12)

    def test_one_child_inherits_every_gene_and_has_zero_price_gradient(self):
        field = ConservativeGeneAllocationField(2, 2, 3).double()
        parent = self.draw(2, 3).exp()
        allocated, prices = field.allocate_children(
            parent, self.draw(2, 1, 2), self.draw(2, 1).exp(), self.draw(3, 3),
            torch.tensor([True, False, True]), torch.tensor([True, False]), return_prices=True
        )
        self.assertTrue(torch.equal(allocated[:, 0], parent))
        self.assertEqual(prices.count_nonzero().item(), 0)
        logits = self.draw(2, 1, 3).requires_grad_()
        mass = self.draw(2, 3).exp().requires_grad_()
        tau = mass.detach().sum(1, keepdim=True).requires_grad_()
        price = BalancedChildPriceSolver.apply(logits, tau, mass)
        self.assertTrue(all(g.count_nonzero() == 0 for g in torch.autograd.grad(price.sum(), (logits, tau, mass))))

    def test_p3_protected_roots_and_fine_polarity_after_training(self):
        field = ConservativeGeneAllocationField(1, 1, 1).double()
        with torch.no_grad():
            field.root_total.weight.fill_(0.7)
            field.root_total.bias.fill_(2.0)
            field.root_program.weight.zero_()
            field.root_program.bias.zero_()
            field.child_program.weight.zero_()
        roots = torch.tensor([[-0.8], [-0.3], [0.2], [0.9]], dtype=torch.float64, requires_grad=True)
        side = torch.tensor([1.1, -0.9, 0.8, -1.3], dtype=torch.float64)
        children = torch.stack((side, -side), dim=1)[..., None]
        areas = torch.ones(4, 2, dtype=torch.float64)
        genes = torch.tensor([[1.], [-1.], [0.]], dtype=torch.float64)
        anchors = torch.tensor([True, True, False])
        support = torch.ones(4, dtype=torch.bool)

        field.freeze_root()
        coarse_before = field.predict_root(roots, genes, anchors)
        self.assertFalse(coarse_before.requires_grad)
        fine_before = field.allocate_children(coarse_before, children, areas, genes, anchors, support).detach()
        coarse_target = coarse_before * torch.tensor([[1.05], [0.92], [1.03], [0.97]], dtype=torch.float64)
        # A matched two-sided fixture with separately specified polarity and
        # gene-specific fractions. The third gene has no directional signal.
        left = 0.5 + 0.30 * side.sign()[:, None] * genes.T
        fine_target = coarse_target[:, None] * torch.stack((left, 1 - left), dim=1)
        optimizer = torch.optim.SGD(field.parameters(), lr=0.25)
        for _ in range(60):
            optimizer.zero_grad()
            coarse = field.predict_root(roots, genes, anchors)
            fine = field.allocate_children(coarse, children, areas, genes, anchors, support)
            (fine - fine_target).square().mean().backward()
            optimizer.step()

        coarse_after = field.predict_root(roots, genes, anchors)
        fine_after = field.allocate_children(coarse_after, children, areas, genes, anchors, support)
        mse = lambda predicted, target: (predicted - target).square().mean().item()
        pcc = lambda predicted, target: torch.corrcoef(torch.stack((predicted.flatten(), target.flatten())))[0, 1].item()
        self.assertEqual(mse(coarse_after, coarse_target) - mse(coarse_before, coarse_target), 0.0)
        self.assertEqual(pcc(coarse_after, coarse_target) - pcc(coarse_before, coarse_target), 0.0)
        self.assertTrue(torch.equal(coarse_after, coarse_before))
        self.near(fine_after.sum(1), coarse_after, 1e-12)
        self.assertLess(mse(fine_after, fine_target), mse(fine_before, fine_target))

        polarity = (fine_target[:, 0, :2] - fine_target[:, 1, :2]).sign()
        contrast_before = (polarity * (fine_before[:, 0, :2] - fine_before[:, 1, :2])).mean()
        contrast_after = (polarity * (fine_after[:, 0, :2] - fine_after[:, 1, :2])).mean()
        self.assertGreater(contrast_after.item(), contrast_before.item())


if __name__ == "__main__":
    unittest.main()
