"""Exact numerical/identity fixtures only; no scientific learner fit."""
import math
import unittest
import numpy as np
from src.m1_count_field import build_hierarchy, feasible_detail, predict_count_field, binomial_objective


class CountFieldBehavior(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-1., .1], [-.2, .3], [.4, -.1], [1., .7]])
        self.g = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
        self.m = np.array([1., 2., 1., 3.])
        self.model = {"root_parameter": np.array([-.5, .1, -.2, .05, -.1]),
                      "detail_parameter": np.arange(40.).reshape(4, 10) / 40 - .5,
                      "feature_center": np.zeros(2), "feature_scale": np.ones(2), "max_depth": 4}

    def test_probability_and_all_ancestor_mass_conservation(self):
        f, tree, values = predict_count_field(self.model, self.x, self.g, self.m, return_nodes=True)
        self.assertTrue(np.all((f > 0) & (f < 1)))
        for node_index, node in enumerate(tree["nodes"]):
            ids = node["ids"]
            self.assertAlmostEqual(float(self.m[ids] @ f[ids] / self.m[ids].sum()), values[node_index], places=12)

    def test_permutation_and_mass_preserving_duplicate(self):
        f = predict_count_field(self.model, self.x, self.g, self.m)
        order = [3, 1, 0, 2]
        np.testing.assert_allclose(predict_count_field(self.model, self.x[order], self.g[order], self.m[order]), f[order], atol=1e-12)
        mass = np.r_[self.m, self.m[1] / 2]; mass[1] /= 2
        refined = predict_count_field(self.model, np.vstack((self.x, self.x[1])),
                                     np.vstack((self.g, self.g[1])), mass)
        np.testing.assert_allclose(refined[:4], f, atol=1e-12)
        self.assertAlmostEqual(refined[4], f[1])

    def test_zero_detail_and_bounds_cover_child_pair(self):
        model = dict(self.model, detail_parameter=np.zeros((4, 10)))
        f = predict_count_field(model, self.x, self.g, self.m)
        np.testing.assert_allclose(f, f[0], atol=1e-12)
        left, right, ratio = .02, .7, .23
        parent = ratio * left + (1 - ratio) * right
        detail = left - right
        lower, upper = feasible_detail(parent, ratio)
        self.assertTrue(lower < detail < upper)
        self.assertAlmostEqual(parent + (1 - ratio) * detail, left)
        self.assertAlmostEqual(parent - ratio * detail, right)

    def test_binomial_score_expectation_and_library_not_spatial_mass(self):
        true, candidate, library = .3, .4, 4
        value = sum(math.comb(library, c) * true ** c * (1 - true) ** (library - c)
                    * binomial_objective([candidate], [c], [library]) for c in range(library + 1))
        self.assertAlmostEqual(value, -true * math.log(candidate) - (1 - true) * math.log(1 - candidate))
        f = predict_count_field(self.model, self.x, self.g, self.m)
        # Neither query nor L is accepted by deployment API.
        self.assertEqual(f.shape, (4,))
        self.assertEqual(build_hierarchy(self.x, self.g, self.m)["native_sites"], 4)

    def test_parent_spatial_mean_is_not_pooled_count_probability(self):
        probability = np.array([.9, .1])
        library = np.array([10, 100])
        spatial = np.array([.5, .5])
        self.assertAlmostEqual(spatial @ probability, .5)
        self.assertAlmostEqual(library @ probability / library.sum(), 19 / 110)
        self.assertGreater(abs(spatial @ probability - library @ probability / library.sum()), .3)
        for counts, depths in [([.5], [2]), ([3], [2]), ([0], [0]), ([np.nan], [2])]:
            with self.assertRaises(ValueError):
                binomial_objective([.3], counts, depths)
        with self.assertRaises(ValueError):
            build_hierarchy(self.x, self.g, [1, 0, 1, 1])

    def test_decode_objective_autograd_matches_local_numeric_derivative(self):
        import torch
        from src.m1_count_field import _decode_torch
        tree = build_hierarchy(self.x, self.g, self.m, max_depth=4)
        parameter = torch.tensor(self.model["root_parameter"], dtype=torch.float64, requires_grad=True)
        detail = torch.tensor(self.model["detail_parameter"], dtype=torch.float64)
        c = torch.tensor([0., 1., 1., 6.], dtype=torch.float64)
        l = torch.tensor([3., 4., 2., 10.], dtype=torch.float64)
        def value(root):
            p, _ = _decode_torch(tree, root, detail)
            return -(c * torch.log(p) + (l - c) * torch.log1p(-p)).sum() / l.sum()
        loss = value(parameter)
        loss.backward()
        for j in range(len(parameter)):
            step = torch.zeros_like(parameter); step[j] = 1e-6
            numeric = float((value(parameter.detach() + step) - value(parameter.detach() - step)) / 2e-6)
            self.assertAlmostEqual(float(parameter.grad[j]), numeric, places=6)


if __name__ == "__main__":
    unittest.main()
