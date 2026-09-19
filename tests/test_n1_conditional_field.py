"""Exact conditional-count and gradient contracts on artificial tensors only."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n1_conditional_field import (
    ConditionalInteractionField, cartesian_quads, conditional_composite_loss,
    conditional_quad_nll, contrast_design_rank, point_poisson_loss, quad_log_odds,
)


class ConditionalFieldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.model = ConditionalInteractionField(3, 2, ["g1", "g2", "g3"], rank=2, hidden_dim=5).double()
        self.x = torch.tensor([[1., 0., 2.], [0., 1., 2.], [1., 1., 0.]], dtype=torch.double)
        self.context = torch.tensor([.5, 1.], dtype=torch.double)
        self.ids = ["s1:1", "s1:2", "s1:3"]

    def forward(self):
        return self.model(self.x, self.context, support_ids=self.ids, complete_support=True)

    def test_exact_two_table_case_and_gradcheck(self):
        counts = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        delta = torch.tensor([.7, -.4], dtype=torch.double, requires_grad=True)
        output = conditional_quad_nll(delta, counts)
        expected = torch.stack([torch.nn.functional.softplus(-delta[0]), torch.nn.functional.softplus(delta[1])])
        torch.testing.assert_close(output["nll"], expected)
        expected_score = delta.sigmoid() - torch.tensor([1., 0.], dtype=torch.double)
        torch.testing.assert_close(output["score"], expected_score)
        torch.testing.assert_close(output["curvature"], delta.sigmoid() * (-delta).sigmoid())
        self.assertTrue(torch.autograd.gradcheck(lambda d: conditional_quad_nll(d, counts)["nll"], (delta,)))

    def test_row_column_nuisance_cancel_in_distribution_not_rescaled_counts(self):
        log_mu = torch.tensor([[.1, .7], [-.3, .8]], dtype=torch.double)
        nuisance = torch.tensor([[1.], [-2.]]) + torch.tensor([[.2, -1.]])
        q = torch.tensor([[0, 1, 0, 1]])
        first = quad_log_odds(log_mu, q)
        second = quad_log_odds(log_mu + nuisance, q)
        torch.testing.assert_close(first, second)
        counts = torch.tensor([[[2, 1], [1, 3]]])
        torch.testing.assert_close(conditional_quad_nll(first, counts)["nll"],
                                   conditional_quad_nll(second, counts)["nll"])

    def test_zero_information_has_zero_loss_score_curvature_and_is_reported(self):
        delta = torch.tensor([1000., -1000.], dtype=torch.double, requires_grad=True)
        counts = torch.tensor([[[0, 0], [0, 0]], [[0, 0], [2, 3]]])
        result = conditional_quad_nll(delta, counts)
        for key in ("nll", "score", "curvature"):
            torch.testing.assert_close(result[key], torch.zeros_like(delta))
        self.assertFalse(result["informative"].any())
        self.assertEqual(result["support_width"].tolist(), [1, 1])
        result["nll"].sum().backward()
        torch.testing.assert_close(delta.grad, torch.zeros_like(delta))

    def test_extreme_finite_odds_do_not_create_negative_nll(self):
        for count in (10, 1000, 1000001):
            result = conditional_quad_nll(torch.tensor([1000.], dtype=torch.double),
                                          torch.tensor([[[count, 0], [1, 1]]]))
            self.assertGreaterEqual(result["nll"].item(), 0)
            self.assertLess(result["nll"].item(), 1e-12)

    def test_exact_support_budget_rejects_instead_of_truncating(self):
        counts = torch.tensor([[[5, 5], [5, 5]], [[2, 2], [2, 2]]])
        with self.assertRaises(ValueError):
            conditional_quad_nll(torch.zeros(2), counts, max_support=10)
        with self.assertRaises(ValueError):
            conditional_quad_nll(torch.zeros(2), counts, max_total_support=15)

    def test_negative_noninteger_or_nonfinite_input_rejected(self):
        for counts in (torch.tensor([[[-1, 1], [1, 1]]]),
                       torch.tensor([[[.5, 1.], [1., 1.]]]),
                       torch.tensor([[[float("nan"), 1.], [1., 1.]]])):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                conditional_quad_nll(torch.zeros(1), counts)
        with self.assertRaises(ValueError):
            conditional_quad_nll(torch.tensor([float("inf")]), torch.ones(1, 2, 2))

    def test_row_and_gene_swap_preserve_conditional_nll(self):
        counts = torch.tensor([[[3, 1], [2, 4]]])
        delta = torch.tensor([.8], dtype=torch.double)
        first = conditional_quad_nll(delta, counts)["nll"]
        torch.testing.assert_close(first, conditional_quad_nll(-delta, counts.flip(1))["nll"])
        torch.testing.assert_close(first, conditional_quad_nll(-delta, counts.flip(2))["nll"])

    def test_cartesian_tree_rank_and_disconnected_rank(self):
        s, g = torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1], [1, 2]])
        q = cartesian_quads(s, g)
        self.assertEqual(tuple(q.shape), (4, 4))
        result = contrast_design_rank(3, 3, s, g)
        self.assertEqual(result["rank"], 4)
        self.assertEqual(result["nullity"], 5)
        disconnected = contrast_design_rank(3, 3, s[:1], g)
        self.assertEqual(disconnected["rank"], 2)
        with self.assertRaises(ValueError):
            contrast_design_rank(100, 100, s, g, max_entries=20)

    def test_level_reconstruction_preserves_all_double_contrasts(self):
        output = self.forward()
        q = cartesian_quads(torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1], [1, 2]]))
        torch.testing.assert_close(quad_log_odds(output["interaction_scores"], q),
                                   quad_log_odds(output["conditional_interaction"], q))
        torch.testing.assert_close(quad_log_odds(output["conditional_interaction"], q),
                                   quad_log_odds(output["empirical_log_mean"], q))

    def test_point_loss_cannot_update_relation_parameters(self):
        relation_before = [p.detach().clone() for p in self.model.relation_parameters()]
        before = self.forward()["conditional_interaction"].detach().clone()
        optimizer = torch.optim.SGD(self.model.level_parameters(), lr=.01)
        counts = torch.tensor([[1, 2, 1], [2, 1, 1], [1, 1, 2]])
        loss = point_poisson_loss(self.forward()["empirical_log_mean"], counts, ["p1"] * 3)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.model.relation_parameters()))
        self.assertTrue(any(p.grad is not None for p in self.model.level_parameters()))
        optimizer.step()
        torch.testing.assert_close(before, self.forward()["conditional_interaction"])
        for expected, actual in zip(relation_before, self.model.relation_parameters()):
            torch.testing.assert_close(expected, actual)

    def test_relation_loss_does_not_train_level_heads_or_input_encoder(self):
        x = self.x.detach().clone().requires_grad_(True)
        output = self.model(x, self.context, support_ids=self.ids, complete_support=True)
        counts = torch.tensor([[1, 2, 1], [2, 1, 1], [1, 1, 2]])
        result = conditional_composite_loss(output["conditional_interaction"], counts,
            cartesian_quads(torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1], [1, 2]])),
            ["p1"] * 3, ["s1"] * 3, design_origin="preregistered")
        result["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in self.model.relation_parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.level_parameters()))
        self.assertIsNone(x.grad)

    def test_patient_equal_composite_and_zero_support_diagnostics(self):
        h = torch.tensor([[.8, 0.], [0., 0.], [.8, 0.], [0., 0.], [.8, 0.], [0., 0.]], dtype=torch.double)
        counts = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1], [0, 1], [1, 0]])
        p, s = ["p1"] * 4 + ["p2"] * 2, ["s1"] * 4 + ["s2"] * 2
        q = torch.tensor([[0, 1, 0, 1], [2, 3, 0, 1], [4, 5, 0, 1]])
        result = conditional_composite_loss(h, counts, q, p, s, design_origin="preregistered")
        expected = (torch.nn.functional.softplus(torch.tensor(-.8, dtype=torch.double))
                    + torch.nn.functional.softplus(torch.tensor(.8, dtype=torch.double))) / 2
        torch.testing.assert_close(result["loss"], expected)
        counts[4:] = 0
        result = conditional_composite_loss(h, counts, q, p, s, design_origin="preregistered")
        self.assertEqual(result["per_patient"]["p2"]["n_informative"], 0)
        self.assertEqual(result["n_zero_information"], 1)
        self.assertEqual(result["n_patients"], 2)

    def test_no_rna_adaptive_design_unknown_ids_or_cross_section_quads(self):
        h, y, q = torch.zeros(2, 2), torch.ones(2, 2), torch.tensor([[0, 1, 0, 1]])
        for p, s, design in ((["p1", "p1"], ["s1", "s1"], "rna_high_difference"),
                             (["unknown", "unknown"], ["s1", "s1"], "preregistered"),
                             (["p1", "p1"], ["s1", "s2"], "preregistered"),
                             (["p1", "p2"], ["s1", "s1"], "preregistered")):
            with self.subTest(p=p, s=s, design=design), self.assertRaises(ValueError):
                conditional_composite_loss(h, y, q, p, s, design_origin=design)
        with self.assertRaises(ValueError):
            conditional_composite_loss(h, y, torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]]),
                                       ["p1"] * 2, ["s1"] * 2, design_origin="preregistered")

    def test_complete_support_required_and_inference_has_no_rna_argument(self):
        with self.assertRaises(ValueError):
            self.model(self.x, self.context, support_ids=self.ids, complete_support=False)
        with self.assertRaises(ValueError):
            self.model(self.x, self.context, support_ids=["a", "a", "b"], complete_support=True)
        with self.assertRaises(TypeError):
            self.model(self.x, self.context, support_ids=self.ids, complete_support=True, counts=torch.ones(3, 3))

    def test_nb_counterexample_is_not_poisson_invariance(self):
        mu = torch.tensor([[1., 2.], [3., 6.]], dtype=torch.double)
        poisson_odds = mu[0, 0] * mu[1, 1] / (mu[0, 1] * mu[1, 0])
        geometric_q = mu / (1 + mu)
        conditional_odds = geometric_q[0, 0] * geometric_q[1, 1] / (geometric_q[0, 1] * geometric_q[1, 0])
        self.assertEqual(poisson_odds.item(), 1.)
        self.assertAlmostEqual(conditional_odds.item(), 6 / 7)


if __name__ == "__main__":
    unittest.main()
