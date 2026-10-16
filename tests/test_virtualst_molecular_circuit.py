"""Independent finite-enumeration references for hidden-tree count inference."""
from dataclasses import replace
import itertools
import unittest

import torch

from virtualst.molecular_circuit import (
    CircuitState, conditional_mean, masked_log_prob, mean, posterior,
    prior_marginals, validate_state,
)


torch.set_num_threads(1)
DTYPE = torch.float64


def tensor(value):
    return torch.tensor(value, dtype=DTYPE)


def example(requires_grad=False):
    root = tensor([.2, -.4]).requires_grad_(requires_grad)
    transition = tensor([
        [[.4, -.2], [-.5, .1]], [[-.3, .7], [.2, -.6]],
        [[.1, -.1], [.5, -.4]], [[-.2, .3], [.8, -.1]],
    ]).requires_grad_(requires_grad)
    eta = tensor([
        [[-.3, .2, .8], [.6, -.2, .1]],
        [[.5, -.4, .2], [-.1, .7, -.5]],
        [[.2, -.6, .4], [.9, .1, -.2]],
    ]).requires_grad_(requires_grad)
    state = CircuitState(
        root.log_softmax(-1), transition.log_softmax(-1), eta,
        torch.tensor([-1, 0, 0, 1, 1]), torch.tensor([4, 2, 3]),
    )
    return state, (root, transition, eta)


def enumerate_tree(state, counts, observed):
    """Sum the joint probability over every hidden assignment, without messages."""
    v, k = len(state.parent), len(state.log_root)
    assignments = list(itertools.product(range(k), repeat=v))
    weights = []
    for z in assignments:
        weight = state.log_root[z[0]].exp()
        for child in range(1, v):
            weight = weight * state.log_transition[
                child - 1, z[int(state.parent[child])], z[child]].exp()
        for row, node in enumerate(state.leaf_nodes.tolist()):
            for gene in range(counts.shape[1]):
                if observed[row, gene]:
                    y = counts[row, gene]
                    eta = state.log_rate[row, z[node], gene]
                    weight = weight * (y * eta - eta.exp() -
                                       torch.lgamma(y + 1)).exp()
        weights.append(weight)
    weights = torch.stack(weights)
    total = weights.sum()
    q = weights / total
    nodes = torch.stack([torch.stack([
        q[tensor([z[node] == label for z in assignments]).bool()].sum()
        for label in range(k)]) for node in range(v)])
    edges = []
    for child in range(1, v):
        p = int(state.parent[child])
        edges.append(torch.stack([torch.stack([
            q[tensor([z[p] == a and z[child] == b
                      for z in assignments]).bool()].sum()
            for b in range(k)]) for a in range(k)]))
    edges = torch.stack(edges) if edges else state.log_transition.clone()
    expected = torch.stack([
        torch.stack([sum(q[j] * state.log_rate[row, z[node], gene].exp()
                         for j, z in enumerate(assignments))
                     for gene in range(counts.shape[1])])
        for row, node in enumerate(state.leaf_nodes.tolist())])
    return total.log(), nodes, edges, expected


class MolecularCircuitTests(unittest.TestCase):
    def test_log_probability_and_both_marginals_match_independent_enumeration(self):
        state, _ = example()
        counts = tensor([[0, 2, float('nan')], [1, 0, 3],
                         [float('nan'), 1, 0]])
        mask = torch.isfinite(counts)
        ref_log, ref_node, ref_edge, _ = enumerate_tree(state, counts, mask)
        result = posterior(state, counts, mask)
        torch.testing.assert_close(result.log_prob, ref_log, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(masked_log_prob(state, counts, mask), ref_log)
        torch.testing.assert_close(result.node_marginals, ref_node,
                                   rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(result.edge_marginals, ref_edge,
                                   rtol=1e-12, atol=1e-12)
        for child in range(1, len(state.parent)):
            edge = result.edge_marginals[child - 1]
            torch.testing.assert_close(edge.sum(1), result.node_marginals[
                int(state.parent[child])])
            torch.testing.assert_close(edge.sum(0), result.node_marginals[child])

    def test_autograd_matches_analytic_root_edge_and_poisson_scores(self):
        state, parameters = example(True)
        counts = tensor([[0, 2, float('nan')], [1, 0, 3], [2, 1, 0]])
        mask = torch.isfinite(counts)
        result = posterior(state, counts, mask)
        actual = torch.autograd.grad(-result.log_prob, parameters)
        q = result.node_marginals.detach()
        expected_root = state.log_root.detach().exp() - q[0]
        expected_edge = torch.stack([
            q[int(state.parent[child]), :, None] *
            state.log_transition[child - 1].detach().exp() -
            result.edge_marginals[child - 1].detach()
            for child in range(1, len(state.parent))])
        expected_rate = torch.zeros_like(state.log_rate)
        for row, node in enumerate(state.leaf_nodes.tolist()):
            for gene in range(counts.shape[1]):
                if mask[row, gene]:
                    expected_rate[row, :, gene] = q[node] * (
                        state.log_rate[row, :, gene].detach().exp() -
                        counts[row, gene])
        for got, want in zip(actual, (expected_root, expected_edge, expected_rate)):
            torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-11)

    def test_all_missing_is_exactly_normalized_prior_and_gene_queries_reorder(self):
        state, parameters = example(True)
        counts = torch.full((3, 3), float('nan'), dtype=DTYPE)
        mask = torch.zeros((3, 3), dtype=torch.bool)
        result = posterior(state, counts, mask)
        self.assertEqual(float(result.log_prob), 0.)
        torch.testing.assert_close(result.node_marginals, prior_marginals(state),
                                   rtol=0, atol=0)
        _, ref_node, ref_edge, ref_mean = enumerate_tree(state, counts, mask)
        torch.testing.assert_close(result.node_marginals, ref_node)
        torch.testing.assert_close(result.edge_marginals, ref_edge)
        torch.testing.assert_close(mean(state), ref_mean)
        torch.testing.assert_close(mean(state, [2, 0, 2]), ref_mean[:, [2, 0, 2]])
        for grad in torch.autograd.grad(result.log_prob, parameters):
            torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)
        single = CircuitState(tensor([.3, .7]).log(),
                              torch.empty((0, 2, 2), dtype=DTYPE),
                              tensor([[[.1], [.8]]]), torch.tensor([-1]),
                              torch.tensor([0]))
        one = posterior(single, tensor([[0]]), torch.tensor([[True]]))
        ref = enumerate_tree(single, tensor([[0]]), torch.tensor([[True]]))
        torch.testing.assert_close(one.log_prob, ref[0])
        self.assertEqual(tuple(one.edge_marginals.shape), (0, 2, 2))

    def test_masks_ignore_missing_nan_but_keep_zero_and_reject_invalid_contracts(self):
        state, _ = example()
        counts = tensor([[0, float('nan'), -2.5], [1, 2, 3], [2, 1, 0]])
        mask = torch.tensor([[True, False, False], [True, True, True],
                             [True, True, True]])
        first = masked_log_prob(state, counts, mask)
        changed = counts.clone()
        changed[0, 1:] = tensor([1e20, float('nan')])
        torch.testing.assert_close(first, masked_log_prob(state, changed, mask),
                                   rtol=0, atol=0)
        removed = mask.clone()
        removed[0, 0] = False
        self.assertGreater(abs(float(first - masked_log_prob(state, counts, removed))),
                           1e-5)
        for invalid in (-1., .5, float('nan'), float('inf')):
            bad = counts.clone()
            bad[0, 0] = invalid
            with self.assertRaises(ValueError):
                masked_log_prob(state, bad, mask)
        invalid_states = [
            replace(state, log_root=state.log_root + .1),
            replace(state, log_transition=state.log_transition + .1),
            replace(state, parent=torch.tensor([-1, 0, 0, 3, 1])),
            replace(state, leaf_nodes=torch.tensor([4, 2, 2])),
            replace(state, leaf_nodes=torch.tensor([4, 2, 1])),
            replace(state, log_rate=state.log_rate.float()),
            replace(state, log_rate=torch.full_like(state.log_rate, 1000.)),
        ]
        for bad in invalid_states:
            with self.assertRaises(ValueError):
                validate_state(bad)
        with self.assertRaises(ValueError):
            masked_log_prob(state, counts, mask.double())

    def test_conditional_mean_matches_enumeration_and_rejects_cell_overlap(self):
        state, _ = example()
        counts = tensor([[2, float('nan'), float('nan')],
                         [float('nan'), 0, float('nan')],
                         [float('nan'), float('nan'), float('nan')]])
        evidence = torch.isfinite(counts)
        query = ~evidence
        actual = conditional_mean(state, counts, evidence, query)
        ref = enumerate_tree(state, counts, evidence)[3]
        torch.testing.assert_close(actual[query], ref[query], rtol=1e-12, atol=1e-12)
        self.assertTrue(bool(torch.isnan(actual[~query]).all()))
        # Evidence for one support can condition the same gene at another support.
        self.assertTrue(torch.isfinite(actual[2, 0]))
        with self.assertRaises(ValueError):
            conditional_mean(state, counts, evidence, torch.ones_like(evidence))


if __name__ == '__main__':
    unittest.main()
