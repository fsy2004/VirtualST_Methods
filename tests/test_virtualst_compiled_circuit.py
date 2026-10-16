"""Independent enumeration checks for depth-batched exact Poisson inference."""
from dataclasses import replace
import itertools
import unittest

import torch

from virtualst.compiled_circuit import (
    compile_tree, log_prob, posterior_logs, prior_logs,
)
from virtualst.molecular_circuit import CircuitState


torch.set_num_threads(1)
DTYPE = torch.float64


def fixture(parent, leaves=None, grad=False, k=2):
    parent = torch.tensor(parent, dtype=torch.long)
    if leaves is None:
        leaves = sorted(set(range(len(parent))) - set(parent[1:].tolist()),
                        reverse=True)
    leaves = torch.tensor(leaves, dtype=torch.long)
    generator = torch.Generator().manual_seed(402)
    root = torch.randn(k, dtype=DTYPE, generator=generator).requires_grad_(grad)
    transitions = torch.randn(len(parent) - 1, k, k, dtype=DTYPE,
                              generator=generator).requires_grad_(grad)
    rate = (torch.randn(len(leaves), k, 3, dtype=DTYPE, generator=generator)
            * .4).requires_grad_(grad)
    state = CircuitState(root.log_softmax(-1), transitions.log_softmax(-1),
                         rate, parent, leaves)
    counts = torch.arange(len(leaves) * 3, dtype=DTYPE).reshape(-1, 3) % 4
    counts[0, 1] = float('nan')
    return state, counts, torch.isfinite(counts), (root, transitions, rate)


def enumeration(state, counts, mask):
    """Enumerate joint assignments directly, independently of message passing."""
    v, k = len(state.parent), len(state.log_root)
    assignments = list(itertools.product(range(k), repeat=v))
    weights = []
    for labels in assignments:
        terms = [state.log_root[labels[0]]]
        for child in range(1, v):
            terms.append(state.log_transition[child - 1,
                         labels[int(state.parent[child])], labels[child]])
        for row, node in enumerate(state.leaf_nodes.tolist()):
            for gene in range(counts.shape[1]):
                if bool(mask[row, gene]):
                    y = counts[row, gene]
                    eta = state.log_rate[row, labels[node], gene]
                    terms.append(y * eta - eta.exp() - torch.lgamma(y + 1))
        weights.append(torch.stack(terms).sum())
    weights = torch.stack(weights)
    log_evidence = weights.logsumexp(0)
    probabilities = weights.softmax(0)
    labels = torch.tensor(assignments)
    nodes = torch.stack([torch.stack([
        probabilities[labels[:, node] == label].sum() for label in range(k)
    ]) for node in range(v)])
    edges = [torch.stack([torch.stack([
        probabilities[(labels[:, int(state.parent[child])] == a) &
                      (labels[:, child] == b)].sum() for b in range(k)
    ]) for a in range(k)]) for child in range(1, v)]
    edge = torch.stack(edges) if edges else state.log_transition.exp()
    expected = torch.stack([torch.stack([
        sum(probabilities[j] * state.log_rate[row, z[node], gene].exp()
            for j, z in enumerate(assignments))
        for gene in range(counts.shape[1])
    ]) for row, node in enumerate(state.leaf_nodes.tolist())])
    return log_evidence, nodes, edge, expected


class CompiledCircuitTests(unittest.TestCase):
    def test_exact_law_marginals_and_means_across_tree_shapes(self):
        # Includes interleaved topological/depth order, singleton and star trees.
        parents = [[-1], [-1, 0, 1, 2], [-1, 0, 0, 1, 1, 2, 2],
                   [-1, 0, 0, 0, 0, 0], [-1, 0, 1, 0, 2, 3, 3],
                   [-1, 0, 0, 1, 1, 2]]
        for parent in parents:
            for k in (1, 2):
                with self.subTest(parent=parent, k=k):
                    state, counts, mask, _ = fixture(parent, k=k)
                    topology = compile_tree(state.parent, state.leaf_nodes)
                    actual, nodes, edges = posterior_logs(state, counts, mask,
                                                         topology)
                    reference = enumeration(state, counts, mask)
                    torch.testing.assert_close(actual, reference[0],
                                               rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(log_prob(state, counts, mask,
                                                        topology), reference[0])
                    torch.testing.assert_close(nodes.exp(), reference[1])
                    torch.testing.assert_close(edges, reference[2])
                    expected = torch.logsumexp(
                        nodes[state.leaf_nodes, :, None] + state.log_rate, 1).exp()
                    torch.testing.assert_close(expected, reference[3])
                    empty = torch.zeros_like(mask)
                    prior_ref = enumeration(state, counts, empty)
                    prior = prior_logs(state, topology)
                    torch.testing.assert_close(prior.exp(), prior_ref[1])
                    prior_mean = torch.logsumexp(
                        prior[state.leaf_nodes, :, None] + state.log_rate, 1).exp()
                    torch.testing.assert_close(prior_mean, prior_ref[3])
                    for child in range(1, len(parent)):
                        torch.testing.assert_close(edges[child - 1].sum(1),
                                                   nodes[parent[child]].exp())
                        torch.testing.assert_close(edges[child - 1].sum(0),
                                                   nodes[child].exp())

    def test_likelihood_and_posterior_autograd_match_enumeration(self):
        state, counts, mask, parameters = fixture([-1, 0, 1, 0, 2, 3, 3], grad=True)
        topology = compile_tree(state.parent, state.leaf_nodes)
        actual, nodes, edges = posterior_logs(state, counts, mask, topology)
        reference = enumeration(state, counts, mask)
        actual_loss = actual + .17 * nodes.exp().square().sum() + .09 * edges.square().sum()
        ref_loss = reference[0] + .17 * reference[1].square().sum() + .09 * reference[2].square().sum()
        got = torch.autograd.grad(actual_loss, parameters, retain_graph=True)
        want = torch.autograd.grad(ref_loss, parameters, retain_graph=True)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)
        got = torch.autograd.grad(log_prob(state, counts, mask, topology), parameters,
                                  retain_graph=True)
        want = torch.autograd.grad(reference[0], parameters, retain_graph=True)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)
        prior = prior_logs(state, topology)
        mean = torch.logsumexp(prior[state.leaf_nodes, :, None] + state.log_rate, 1).exp()
        prior_reference = enumeration(state, counts, torch.zeros_like(mask))[3]
        got = torch.autograd.grad(mean.square().sum(), parameters, retain_graph=True)
        want = torch.autograd.grad(prior_reference.square().sum(), parameters)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)

    def test_missing_nan_zero_and_exact_empty_evidence_gradients(self):
        state, counts, mask, parameters = fixture([-1, 0, 0, 1, 1], grad=True)
        topology = compile_tree(state.parent, state.leaf_nodes)
        baseline = log_prob(state, counts, mask, topology)
        altered = counts.clone()
        altered[~mask] = float('inf')
        torch.testing.assert_close(log_prob(state, altered, mask, topology), baseline,
                                   rtol=0, atol=0)
        drop_zero = mask.clone()
        drop_zero[0, 0] = False
        self.assertGreater(abs(float(log_prob(state, counts, drop_zero, topology)
                                     - baseline)), 1e-5)
        empty = torch.zeros_like(mask)
        counts = torch.full_like(counts, float('nan'))
        value, nodes, edges = posterior_logs(state, counts, empty, topology)
        self.assertEqual(value.item(), 0.)
        self.assertEqual(log_prob(state, counts, empty, topology).item(), 0.)
        torch.testing.assert_close(nodes, prior_logs(state, topology), rtol=0, atol=0)
        torch.testing.assert_close(edges, enumeration(state, counts, empty)[2])
        for gradient in torch.autograd.grad(value, parameters):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient),
                                       rtol=0, atol=0)

    def test_zero_mass_states_and_extreme_sibling_sums(self):
        state, counts, mask, _ = fixture([-1, 0, 0, 1, 1], grad=True)
        root = torch.tensor([0., -torch.inf], dtype=DTYPE, requires_grad=True)
        transitions = torch.tensor([[[0., -torch.inf], [-torch.inf, 0.]]]
                                   * 4, dtype=DTYPE, requires_grad=True)
        state = replace(state, log_root=root, log_transition=transitions)
        topology = compile_tree(state.parent, state.leaf_nodes)
        value, nodes, edges = posterior_logs(state, counts, mask, topology)
        reference = enumeration(state, counts, mask)
        torch.testing.assert_close(value, reference[0])
        torch.testing.assert_close(nodes.exp(), reference[1])
        torch.testing.assert_close(edges, reference[2])
        for derivative in torch.autograd.grad(value + nodes.exp().sum() + edges.sum(),
                                              (root, transitions, state.log_rate)):
            self.assertTrue(bool(torch.isfinite(derivative).all()))
        empty = torch.zeros_like(mask)
        _, empty_nodes, empty_edges = posterior_logs(state, counts, empty, topology)
        empty_reference = enumeration(state, counts, empty)
        torch.testing.assert_close(empty_nodes.exp(), empty_reference[1])
        torch.testing.assert_close(empty_edges, empty_reference[2])
        tiny = CircuitState(
            torch.tensor([-1000., 0.], dtype=DTYPE),
            torch.empty((0, 2, 2), dtype=DTYPE),
            torch.tensor([[[700.], [-700.]]], dtype=DTYPE),
            torch.tensor([-1]), torch.tensor([0]),
        )
        tiny_prior = prior_logs(tiny, compile_tree(tiny.parent, tiny.leaf_nodes))
        tiny_mean = torch.logsumexp(tiny_prior[:, :, None] + tiny.log_rate, 1).exp()
        torch.testing.assert_close(tiny_mean,
                                   torch.tensor([[-300.]], dtype=DTYPE).exp(),
                                   rtol=1e-12, atol=0)
        # A cavity computed as sum-minus-child would lose the small other term.
        state, counts, mask, _ = fixture([-1, 0, 0])
        eta = state.log_rate.clone()
        eta[0] = 35.
        state = replace(state, log_rate=eta)
        value, nodes, edges = posterior_logs(state, counts, mask,
                                             compile_tree(state.parent, state.leaf_nodes))
        self.assertTrue(bool(torch.isfinite(value)))
        self.assertTrue(bool(torch.isfinite(nodes).all()))
        torch.testing.assert_close(edges.sum((1, 2)), torch.ones(2, dtype=DTYPE))

    def test_topology_reuse_validation_and_linear_star_storage(self):
        state, counts, mask, _ = fixture([-1, 0, 0, 1, 1])
        topology = compile_tree(state.parent, state.leaf_nodes)
        changed = replace(state, leaf_nodes=state.leaf_nodes.flip(0))
        for operation in (lambda s: prior_logs(s, topology),
                          lambda s: log_prob(s, counts, mask, topology),
                          lambda s: posterior_logs(s, counts, mask, topology)):
            with self.assertRaisesRegex(ValueError, 'topology'):
                operation(changed)
            with self.assertRaisesRegex(ValueError, 'topology'):
                operation(replace(state, parent=torch.tensor([-1, 0, 1, 1, 1])))
        for parent, leaves in [([-1, -1], [0, 1]), ([-1, 2, 0], [1]),
                               ([-1, 0, 1], [0, 2]), ([-1, 0, 0], [1, 1]),
                               ([-1, 0, 0], [1]), ([], [])]:
            with self.subTest(parent=parent, leaves=leaves), self.assertRaises(ValueError):
                compile_tree(torch.tensor(parent, dtype=torch.long),
                             torch.tensor(leaves, dtype=torch.long))
        for parent, leaves in [(torch.tensor([-1., 0.]), torch.tensor([1])),
                               (torch.tensor([-1, 0]), torch.tensor([[1]]))]:
            with self.assertRaises(ValueError):
                compile_tree(parent, leaves)
        star = compile_tree(torch.tensor([-1] + [0] * 2048),
                            torch.arange(1, 2049))
        self.assertEqual(len(star.nodes_by_depth), 2)
        self.assertEqual(sum(bucket.children_positions.numel()
                             for depth in star.child_buckets for bucket in depth), 2048)
        # Compilation snapshots metadata, so mutating the caller cannot silently
        # reuse an old plan for a different state topology.
        state.parent[4] = 2
        with self.assertRaisesRegex(ValueError, 'topology'):
            prior_logs(state, topology)


if __name__ == '__main__':
    unittest.main()
