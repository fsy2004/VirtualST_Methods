"""CPU contracts for Alpha's solver, query isolation, and protected roots."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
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
