"""Invented small operator oracles; source authored without execution by helper."""
import unittest
import torch

from virtualst.native_response_v001.operator import (
    response_blocks, construction_costs, apply_response, adjoint_response)


def graph(n, receiver=(), sender=(), kernels=None):
    e = len(receiver)
    return dict(n_supports=n, receiver=torch.tensor(receiver, dtype=torch.int64),
        sender=torch.tensor(sender, dtype=torch.int64),
        kernels=torch.zeros((e, 3), dtype=torch.float64) if kernels is None else kernels)


def dense_operator(self_blocks, edge_blocks, edges):
    """Independent block placement; no operator apply/adjoint is used."""
    n, m, k = self_blocks.shape
    rows = []
    for receiver in range(n):
        blocks = []
        for sender in range(n):
            block = self_blocks[receiver] if receiver == sender else self_blocks.new_zeros((m, k))
            for e, (rr, ss) in enumerate(zip(edges['receiver'].tolist(), edges['sender'].tolist())):
                if rr == receiver and ss == sender:
                    block = block + edge_blocks[e]
            blocks.append(block)
        rows.append(torch.cat(blocks, dim=1))
    return torch.cat(rows, dim=0)


def loop_blocks(inventory, edges, self_coeff, edge_coeff, scale):
    """Literal equation (3), independent of the staged tensor contraction."""
    n, c = inventory.shape
    _, m, k = self_coeff.shape
    own = []
    for i in range(n):
        own.append(sum((inventory[i, a]*self_coeff[a] for a in range(c)),
            self_coeff.new_zeros((m, k))))
    cross = []
    for e, (i, j) in enumerate(zip(edges['receiver'].tolist(), edges['sender'].tolist())):
        value = edge_coeff.new_zeros((m, k))
        for a in range(c):
            for b in range(c):
                for ell in range(3):
                    value = value + inventory[i, a]*inventory[j, b]*edges['kernels'][e, ell]*edge_coeff[a, b, ell]
        cross.append(value*scale)
    return torch.stack(own), torch.stack(cross) if cross else edge_coeff.new_zeros((0, m, k))


class ResponseOperatorTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device='cpu').manual_seed(277)

    def rand(self, *shape):
        return torch.randn(shape, dtype=torch.float64, generator=self.generator)

    def test_signed_rectangular_contraction_and_truthful_storage(self):
        inventory = torch.tensor([[.2, .8], [.7, .3], [.4, .6]], dtype=torch.float64)
        edges = graph(3, (0, 1, 1), (1, 0, 2),
            torch.tensor([[.5, -.2, .1], [1., .3, -.4], [.6, -.1, -.2]], dtype=torch.float64))
        own, cross = self.rand(2, 3, 2), self.rand(2, 2, 3, 3, 2)
        actual = response_blocks(inventory, edges, own, cross, .85)
        expected = loop_blocks(inventory, edges, own, cross, .85)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=2e-14, rtol=2e-14)
        self.assertTrue(bool((actual[1] < 0).any()))
        costs = construction_costs(inventory, edges, own, cross)
        self.assertEqual(costs['cached_edge_block_elements'], 3*3*2)
        self.assertEqual(costs['edge_coefficient_multiply_terms'], 3*2*2*3*3*2)
        self.assertEqual(costs['inventory_pair_intermediate_elements'], 3*2*2)
        self.assertEqual(costs['coefficient_intermediate_elements'], 3*3*3*2)

    def test_both_inventory_roles_and_all_coefficients_are_differentiable(self):
        inventory = torch.tensor([[.2, .8], [.7, .3]], dtype=torch.float64)
        edges = graph(2, (0, 1), (1, 0), self.rand(2, 3))
        values = [inventory, self.rand(2, 3, 2), self.rand(2, 2, 3, 3, 2), torch.tensor(.9, dtype=torch.float64)]
        expected_grads = []
        for implementation in (response_blocks, loop_blocks):
            c, own, cross, scale = [v.clone().requires_grad_() for v in values]
            a, b = implementation(c, edges, own, cross, scale)
            loss = (a.square()).sum() + (b*torch.arange(1, 13, dtype=torch.float64).reshape(2, 3, 2)).sum()
            expected_grads.append(torch.autograd.grad(loss, (c, own, cross, scale)))
        for a, b in zip(*expected_grads):
            torch.testing.assert_close(a, b, atol=5e-13, rtol=5e-13)
        self.assertGreater(float(expected_grads[0][0][0].abs().sum()), 0.)
        self.assertGreater(float(expected_grads[0][0][1].abs().sum()), 0.)

    def test_full_block_forward_adjoint_and_inner_product_with_isolated_supports(self):
        edges = graph(4, (0, 1), (1, 0))
        own, cross = self.rand(4, 3, 2), self.rand(2, 3, 2)
        z, v = self.rand(4, 2), self.rand(4, 3)
        a = dense_operator(own, cross, edges)
        forward = apply_response(own, cross, edges, z)
        adjoint = adjoint_response(own, cross, edges, v)
        torch.testing.assert_close(forward.reshape(-1), a@z.reshape(-1))
        torch.testing.assert_close(adjoint.reshape(-1), a.T@v.reshape(-1))
        torch.testing.assert_close((forward*v).sum(), (z*adjoint).sum())
        # Supports 2 and 3 are isolated: their self responses remain valid.
        torch.testing.assert_close(forward[2], own[2]@z[2])
        torch.testing.assert_close(adjoint[3], own[3].T@v[3])

    def test_empty_edges_forward_adjoint_and_zero_operator_are_legal(self):
        edges = graph(3)
        own = self.rand(3, 4, 2)
        cross = torch.empty((0, 4, 2), dtype=torch.float64, requires_grad=True)
        z, v = self.rand(3, 2), self.rand(3, 4)
        a = dense_operator(own, cross, edges)
        torch.testing.assert_close(apply_response(own, cross, edges, z).reshape(-1), a@z.reshape(-1))
        torch.testing.assert_close(adjoint_response(own, cross, edges, v).reshape(-1), a.T@v.reshape(-1))
        zero = torch.zeros_like(own)
        torch.testing.assert_close(apply_response(zero, cross, edges, z), torch.zeros_like(v))
        inventory = torch.ones((3, 1), dtype=torch.float64)
        blocks = response_blocks(inventory, edges, self.rand(1, 4, 2), self.rand(1, 1, 3, 4, 2))
        self.assertEqual(tuple(blocks[1].shape), (0, 4, 2))

    def test_apply_and_adjoint_gradients_match_independent_block_placement(self):
        edges = graph(3, (0, 1, 2, 0), (1, 0, 0, 2))
        originals = [self.rand(3, 3, 2), self.rand(4, 3, 2), self.rand(3, 2), self.rand(3, 3)]
        gradients = []
        for dense in (False, True):
            own, cross, z, v = [x.clone().requires_grad_() for x in originals]
            if dense:
                a = dense_operator(own, cross, edges)
                loss = (a@z.reshape(-1)).square().sum() + (a.T@v.reshape(-1)).square().sum()
            else:
                loss = apply_response(own, cross, edges, z).square().sum() + adjoint_response(own, cross, edges, v).square().sum()
            gradients.append(torch.autograd.grad(loss, (own, cross, z, v)))
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-12)

    def test_receiver_sender_are_distinct_signed_roles(self):
        inventory = torch.eye(2, dtype=torch.float64)
        edges = graph(2, (0, 1), (1, 0), torch.tensor([[1., 0., 0.], [1., 0., 0.]], dtype=torch.float64))
        own = torch.zeros((2, 1, 1), dtype=torch.float64)
        cross = torch.zeros((2, 2, 3, 1, 1), dtype=torch.float64)
        cross[0, 1, 0, 0, 0], cross[1, 0, 0, 0, 0] = -2., 3.
        _, blocks = response_blocks(inventory, edges, own, cross)
        torch.testing.assert_close(blocks[:, 0, 0], torch.tensor([-2., 3.], dtype=torch.float64))

    def test_invalid_domains_rejected_without_input_mutation(self):
        inventory = torch.tensor([[.2, .8], [.7, .3]], dtype=torch.float64)
        own, cross = self.rand(2, 3, 2), self.rand(2, 2, 3, 3, 2)
        edges = graph(2, (0,), (1,), self.rand(1, 3))
        snapshots = [inventory.clone(), own.clone(), cross.clone(), edges['kernels'].clone()]
        response_blocks(inventory, edges, own, cross)
        for actual, previous in zip((inventory, own, cross, edges['kernels']), snapshots):
            self.assertTrue(torch.equal(actual, previous))
        for invalid in (inventory.float(), inventory*.5, inventory+float('nan')):
            with self.assertRaises(ValueError):
                response_blocks(invalid, edges, own, cross)
        with self.assertRaises(ValueError):
            response_blocks(inventory, edges, own, cross, torch.ones(1, dtype=torch.float64))
        with self.assertRaises(ValueError):
            response_blocks(inventory, graph(2, (0,), (0,)), own, cross)
        with self.assertRaises(ValueError):
            response_blocks(inventory, graph(2, (0,), (2,)), own, cross)
        a, b = response_blocks(inventory, edges, own, cross)
        with self.assertRaises(ValueError):
            apply_response(a, b, edges, self.rand(1, 2))
        with self.assertRaises(ValueError):
            adjoint_response(a, b, edges, self.rand(2, 2))


if __name__ == '__main__':
    unittest.main()
