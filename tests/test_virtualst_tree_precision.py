"""Tiny independent count-covariance references for fixed tree precision."""
from dataclasses import replace
import itertools
import unittest

import torch

from virtualst.molecular_circuit import CircuitState
from virtualst.tree_precision import compile_precision


torch.set_num_threads(1)
DTYPE = torch.float64


def fixture(parent=(-1, 0, 0, 1, 1), k=3, grad=False):
    parent = torch.tensor(parent, dtype=torch.long)
    leaves = torch.tensor(sorted(set(range(len(parent))) - set(parent[1:].tolist()),
                                 reverse=True))
    generator = torch.Generator().manual_seed(1632)
    root = torch.randn(k, generator=generator, dtype=DTYPE).requires_grad_(grad)
    transition = torch.randn(len(parent) - 1, k, k, generator=generator,
                             dtype=DTYPE).requires_grad_(grad)
    rate = (.35 * torch.randn(len(leaves), k, 3, generator=generator,
                              dtype=DTYPE)).requires_grad_(grad)
    state = CircuitState(root.log_softmax(-1), transition.log_softmax(-1), rate,
                         parent, leaves)
    mask = torch.ones(len(leaves), 3, dtype=torch.bool)
    mask[0, 1] = False
    return state, mask, (root, transition, rate)


def covariance_enumeration(state):
    """Enumerate only categorical states and use the Poisson total covariance."""
    vectors, weights = [], []
    k, v = state.log_root.numel(), state.parent.numel()
    for labels in itertools.product(range(k), repeat=v):
        log_weight = state.log_root[labels[0]]
        for child in range(1, v):
            log_weight = log_weight + state.log_transition[
                child - 1, labels[int(state.parent[child])], labels[child]]
        weights.append(log_weight.exp())
        vectors.append(torch.stack([state.log_rate[row, labels[node]].exp()
                                    for row, node in enumerate(state.leaf_nodes.tolist())]).flatten())
    vectors, weights = torch.stack(vectors), torch.stack(weights)
    mean = (weights[:, None] * vectors).sum(0)
    centered = vectors - mean
    covariance = centered.T @ (weights[:, None] * centered) + torch.diag(mean)
    return mean.reshape(state.log_rate.shape[0], -1), covariance


class TreePrecisionTests(unittest.TestCase):
    def test_exact_enumerated_count_covariance_precision_and_diagonal(self):
        shapes = ((-1,), (-1, 0, 0, 1, 1), (-1, 0, 0, 1, 1, 2))
        for parent, k in itertools.product(shapes, (2, 3)):
            with self.subTest(parent=parent, k=k):
                state, mask, _ = fixture(parent, k=k)
                operator = compile_precision(state, mask)
                mean, dense = covariance_enumeration(state)
                torch.testing.assert_close(operator.mean, mean)
                torch.testing.assert_close(operator.diagonal.flatten(), dense.diagonal())
                torch.testing.assert_close(operator.noise_diagonal, mean)
                residual = torch.arange(mask.numel(), dtype=DTYPE).reshape_as(mask) / 7 - .4
                reference = torch.linalg.solve(dense[mask.flatten()][:, mask.flatten()],
                                               residual[mask])
                actual = operator.apply(residual)
                torch.testing.assert_close(actual[mask], reference, rtol=1e-10, atol=1e-11)
                torch.testing.assert_close(actual[~mask], torch.zeros_like(actual[~mask]))
                torch.testing.assert_close(operator.quadratic(residual),
                                           .5 * residual[mask] @ reference / mask.sum())

    def test_masks_ignore_nan_keep_zero_and_handle_no_observations(self):
        state, mask, _ = fixture(k=2)
        operator = compile_precision(state, mask)
        residual = torch.zeros_like(operator.mean)
        residual[0, 0] = 2.
        residual[~mask] = float('nan')
        actual = operator.apply(residual)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        clean = residual.nan_to_num()
        torch.testing.assert_close(actual, operator.apply(clean), rtol=0, atol=0)
        # A zero residual is still an observed coordinate coupled to other cells.
        self.assertGreater(float(actual[mask][1:].abs().max()), 1e-6)
        empty = compile_precision(state, torch.zeros_like(mask))
        missing = torch.full_like(empty.mean, float('nan'), requires_grad=True)
        value = empty.quadratic(missing)
        self.assertEqual(value.item(), 0.)
        torch.testing.assert_close(empty.apply(missing), torch.zeros_like(missing))
        gradient, = torch.autograd.grad(value, (missing,))
        torch.testing.assert_close(gradient, torch.zeros_like(missing))

    def test_fixed_linearity_symmetry_spd_autograd_and_teacher_snapshot(self):
        state, mask, teacher_parameters = fixture(k=3, grad=True)
        operator = compile_precision(state, mask)
        generator = torch.Generator().manual_seed(503)
        a = torch.randn(mask.shape, generator=generator, dtype=DTYPE)
        b = torch.randn(mask.shape, generator=generator, dtype=DTYPE)
        torch.testing.assert_close(operator.apply(2.3 * a - .7 * b),
                                   2.3 * operator.apply(a) - .7 * operator.apply(b))
        torch.testing.assert_close((a * operator.apply(b)).sum(),
                                   (b * operator.apply(a)).sum())
        self.assertGreater(float((a * operator.apply(a)).sum()), 0.)
        residual = a.clone().requires_grad_()
        gradient, *teacher_gradients = torch.autograd.grad(
            operator.quadratic(residual), (residual, *teacher_parameters), allow_unused=True)
        torch.testing.assert_close(gradient, operator.apply(a) / mask.sum())
        self.assertEqual(teacher_gradients, [None, None, None])
        baseline = operator.apply(a).clone()
        with torch.no_grad():
            state.log_rate.add_(2.)
            state.log_root.fill_(-100.)
            mask.fill_(False)
        torch.testing.assert_close(operator.apply(a), baseline, rtol=0, atol=0)
        self.assertFalse(operator.mean.requires_grad)
        self.assertFalse(operator.diagonal.requires_grad)

    def test_k_one_floor_ridge_and_invalid_contracts(self):
        state, mask, _ = fixture(k=1)
        operator = compile_precision(state, mask)
        residual = torch.ones_like(operator.mean)
        torch.testing.assert_close(operator.apply(residual)[mask], 1 / operator.mean[mask])
        torch.testing.assert_close(operator.diagonal, operator.mean)
        self.assertEqual(operator.metadata['latent_dimension'], 0)
        floored = compile_precision(state, mask, diagonal_floor=10.)
        torch.testing.assert_close(floored.noise_diagonal,
                                   torch.full_like(operator.mean, 10.))
        self.assertGreater(floored.metadata['floor_count'], 0)
        state, mask, _ = fixture(k=2)
        ridge = compile_precision(state, mask, innovation_ridge=.03)
        exact = compile_precision(state, mask)
        self.assertEqual(ridge.metadata['innovation_ridge'], .03)
        self.assertTrue(bool((ridge.diagonal >= exact.diagonal).all()))
        structural_transition = state.log_transition.clone()
        structural_transition[0, 0] = torch.tensor([0., -torch.inf], dtype=DTYPE)
        invalid = [replace(state, log_root=state.log_root + .1),
                   replace(state, log_root=torch.tensor([0., -torch.inf], dtype=DTYPE)),
                   replace(state, log_transition=structural_transition),
                   replace(state, parent=torch.tensor([-1, -1, 0, 1, 1]))]
        for value in invalid:
            with self.assertRaises(ValueError):
                compile_precision(value, mask)
        for kwargs in ({'diagonal_floor': 0.}, {'diagonal_floor': float('nan')},
                       {'innovation_ridge': -.1}, {'innovation_ridge': float('inf')}):
            with self.assertRaises(ValueError):
                compile_precision(state, mask, **kwargs)
        with self.assertRaises(ValueError):
            compile_precision(state, mask.double())
        with self.assertRaises(ValueError):
            compile_precision(state, mask[:1])
        for residual in (torch.ones_like(exact.mean).float(),
                         torch.ones(1, 1, dtype=DTYPE),
                         torch.full_like(exact.mean, float('nan'))):
            with self.assertRaises(ValueError):
                exact.apply(residual)
        self.assertGreaterEqual(exact.metadata['negative_eigenvalue_clip_count'], 0)
        self.assertGreater(exact.metadata['maximum_roundoff_tolerance'], 0.)

    def test_irregular_tree_gene_replication_and_covariance_marginalization(self):
        state, mask, _ = fixture((-1, 0, 1, 0, 2, 3, 3), k=2)
        # Repeated rate columns still have independent shot noise conditional on z.
        state = replace(state, log_rate=state.log_rate[:, :, [0, 2, 0]])
        mask[:] = True
        operator = compile_precision(state, mask)
        _, dense = covariance_enumeration(state)
        residual = torch.linspace(-.8, .9, mask.numel(), dtype=DTYPE).reshape_as(mask)
        torch.testing.assert_close(operator.apply(residual).flatten(),
                                   torch.linalg.solve(dense, residual.flatten()))
        subset = mask.clone()
        subset[:, 1] = False
        subset[0, 2] = False
        reduced = compile_precision(state, subset)
        reference = torch.linalg.solve(dense[subset.flatten()][:, subset.flatten()],
                                       residual[subset])
        torch.testing.assert_close(reduced.apply(residual)[subset], reference)
        # This is inverse of the marginal covariance, not a principal block of P.
        wrong = torch.linalg.inv(dense)[subset.flatten()][:, subset.flatten()] @ residual[subset]
        self.assertGreater(float((reference - wrong).abs().max()), 1e-6)


if __name__ == '__main__':
    unittest.main()
