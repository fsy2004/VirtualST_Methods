"""Constructed same-base residual controls; no real arrays or fitted outcomes."""
from pathlib import Path
import tempfile
import unittest

import torch

from src.virtualst.development import save_model, load_model
from src.virtualst.model import CountQueryEstimator
from src.virtualst.observation import ImageCase
from src.virtualst.solver import SolverOptions


torch.set_num_threads(1)
FAMILIES = ('residual_explicit', 'residual_tangent', 'residual_state')
DTYPE = torch.float64


def fixture():
    torch.manual_seed(25)
    image = ImageCase('constructed', 'source', ('i0', 'i1', 'i2'),
        torch.tensor([[.2, .6], [.5, -.1], [-.4, .3]], dtype=DTYPE),
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        'constructed', 'native', 'constructed H&E')
    descriptors = torch.tensor([[.6, -.1], [.2, .5], [-.3, .7]], dtype=DTYPE)
    kwargs = dict(assay=image.assay, support=image.support, prior_source='fixed constructed q',
        prior_fit_groups=('source',), hidden_width=2,
        options=SolverOptions(atol=1e-12, rtol=1e-10, linear_rtol=1e-11, linear_atol=1e-14))
    base = CountQueryEstimator(2, ('g0', 'g1', 'g2'), descriptors, ('g0', 'g2'),
                               family='direct_mlp', **kwargs)
    base.fit_preprocessing((image,))
    with torch.no_grad():
        base.explicit[-1].weight.copy_(torch.tensor([[.4, -.2], [.1, .3]], dtype=DTYPE))
        base.explicit[-1].bias.copy_(torch.tensor([.2, -.15], dtype=DTYPE))
        base.intercept.copy_(torch.tensor([.1, -.2, .3], dtype=DTYPE))
        base.drive_transform.copy_(torch.tensor([[1.3, .2], [.2, 1.1]], dtype=DTYPE))
    return image, base, descriptors, kwargs


def control(base, descriptors, kwargs, family):
    model = CountQueryEstimator(2, base.gene_ids, descriptors, base.anchor_genes,
                                family=family, **kwargs)
    model.anchor_to_direct(base)
    return model


def activate_drive(model):
    with torch.no_grad():
        model.residual_drive.weight.copy_(torch.tensor(
            [[.08, -.06, .02, .01, .07, -.03], [-.04, .09, .02, -.05, .01, .06]], dtype=DTYPE))
        model.residual_drive.bias.copy_(torch.tensor([.05, -.03], dtype=DTYPE))


class ResidualControlChecks(unittest.TestCase):
    def test_three_zero_maps_preserve_same_base_and_use_only_relevant_parameters(self):
        image, base, descriptors, kwargs = fixture()
        expected = base(image)
        for family in FAMILIES:
            with self.subTest(family=family):
                model = control(base, descriptors, kwargs, family)
                actual = model(image)
                torch.testing.assert_close(actual.log_mean, expected.log_mean, atol=0, rtol=0)
                torch.testing.assert_close(actual.state, expected.state, atol=0, rtol=0)
                torch.testing.assert_close(model.drive_transform, base.drive_transform, atol=0, rtol=0)
                self.assertEqual(actual.diagnostics['solver']['correction_state_norm'], 0.)
                names = set(dict(model.named_parameters()))
                self.assertEqual('edge_logit' in names, family != 'residual_explicit')
                self.assertEqual('skew_raw' in names, family == 'residual_state')
                if family != 'residual_state':
                    self.assertFalse(actual.diagnostics['solver']['numerical_root'])
                    self.assertNotIn('max_log_mean_numerical_error_bound', actual.diagnostics)

    def test_tangent_matches_independent_local_matrices_not_full_graph_tangent(self):
        image, base, descriptors, kwargs = fixture()
        model = control(base, descriptors, kwargs, 'residual_tangent')
        activate_drive(model)
        actual = model(image)
        h, context, neighbor, _, loading, beta = model._image_terms(image)
        a = model.explicit(torch.cat((h, context.expand_as(h), neighbor), 1))
        base_neighbor = torch.stack((a[1], (a[0] + a[2]) / 2, a[1]))
        features = torch.cat((a, a.mean(0, keepdim=True).expand_as(a), base_neighbor), 1)
        drive = model.residual_drive(features) @ base.drive_transform.T
        q = loading[model.anchor_index]
        offset = beta[:, model.anchor_index] + a @ q.T
        curvature = torch.stack([q.T @ torch.diag(model.alpha * x.exp()) @ q for x in offset])
        i, j = image.edges.unbind(1)
        weights = model.spatial_bound * model.edge_logit.sigmoid() * torch.exp(-((h[i] - h[j])**2).mean(1))
        degree = torch.stack((weights[0], weights.sum(), weights[1]))
        matrices = curvature + (model.mu + degree)[:, None, None] * torch.eye(2, dtype=DTYPE)
        expected = torch.stack([torch.linalg.solve(matrix, d) for matrix, d in zip(matrices, drive)])
        torch.testing.assert_close(actual.state - a, expected, atol=2e-14, rtol=2e-14)
        full = torch.block_diag(*matrices.unbind())
        for (left, right), weight in zip(image.edges.tolist(), weights):
            for coordinate in range(2):
                full[2*left+coordinate, 2*right+coordinate] = -weight
                full[2*right+coordinate, 2*left+coordinate] = -weight
        global_tangent = torch.linalg.solve(full, drive.flatten()).reshape_as(drive)
        self.assertGreater(float((expected - global_tangent).norm().detach()), 1e-6)
        self.assertFalse(actual.diagnostics['solver']['full_graph_tangent'])

    def test_tangent_parameter_gradients_through_current_base_and_local_cholesky(self):
        image, base, descriptors, kwargs = fixture()
        model = control(base, descriptors, kwargs, 'residual_tangent')
        activate_drive(model)
        loss = model(image).log_mean.square().sum()
        params = (model.residual_drive.bias, model.edge_logit, model.intercept,
                  model.explicit[-1].weight)
        gradients = torch.autograd.grad(loss, params)
        generator = torch.Generator().manual_seed(102)
        for parameter, gradient in zip(params, gradients):
            direction = torch.randn(parameter.shape, dtype=DTYPE, generator=generator)
            direction /= direction.norm()
            with torch.no_grad():
                original = parameter.clone()
                parameter.copy_(original + 1e-5 * direction)
                plus = model(image).log_mean.square().sum()
                parameter.copy_(original - 1e-5 * direction)
                minus = model(image).log_mean.square().sum()
                parameter.copy_(original)
            torch.testing.assert_close((gradient * direction).sum(), (plus-minus)/2e-5,
                                       atol=2e-8, rtol=2e-6)

    def test_residual_only_update_keeps_inherited_base_values_fixed(self):
        image, base, descriptors, kwargs = fixture()
        for family in FAMILIES:
            with self.subTest(family=family):
                model = control(base, descriptors, kwargs, family)
                names = model.configure_residual_training()
                expected = {'residual_drive.weight', 'residual_drive.bias'}
                if family != 'residual_explicit':
                    expected.add('edge_logit')
                if family == 'residual_state':
                    expected.add('skew_raw')
                self.assertEqual(set(names), expected)
                snapshots = {name: p.detach().clone() for name, p in model.named_parameters()
                             if name not in expected}
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
                model(image).log_mean.square().sum().backward()
                self.assertTrue(all(p.grad is None for name, p in model.named_parameters()
                                    if name not in expected))
                optimizer.step()
                for name, p in model.named_parameters():
                    if name in snapshots:
                        torch.testing.assert_close(p, snapshots[name], atol=0, rtol=0)
                self.assertGreater(float(model.residual_drive.bias.detach().norm()), 0.)
                torch.testing.assert_close(model.drive_transform, base.drive_transform, atol=0, rtol=0)

    def test_all_three_no_pickle_roundtrips_and_restore_training_scope_explicitly(self):
        image, base, descriptors, kwargs = fixture()
        with tempfile.TemporaryDirectory() as directory:
            for family in FAMILIES:
                with self.subTest(family=family):
                    model = control(base, descriptors, kwargs, family)
                    activate_drive(model)
                    names = model.configure_residual_training()
                    path = Path(directory) / (family + '.npz')
                    identity = save_model(model, path)
                    restored = load_model(path, expected_sha256=identity)
                    self.assertEqual(restored.configure_residual_training(), names)
                    torch.testing.assert_close(restored.predict(image).log_mean,
                                               model.predict(image).log_mean, atol=2e-11, rtol=2e-11)
                    self.assertEqual(restored.scaler.fit_groups, base.scaler.fit_groups)
                    self.assertEqual(restored.configuration()['trainable_parameters'],
                                     model.configuration()['trainable_parameters'])

    def test_incompatible_anchor_copy_is_rejected_before_mutation(self):
        image, base, descriptors, kwargs = fixture()
        model = control(base, descriptors, kwargs, 'residual_explicit')
        activate_drive(model)
        before = {name: value.clone() for name, value in model.state_dict().items()
                  if isinstance(value, torch.Tensor)}
        incompatible = CountQueryEstimator(2, base.gene_ids, torch.eye(3, dtype=DTYPE),
            base.anchor_genes, family='direct_mlp', **kwargs)
        incompatible.fit_preprocessing((image,))
        with self.assertRaises(ValueError):
            model.anchor_to_direct(incompatible)
        base.to(dtype=torch.float32)
        with self.assertRaises(ValueError):
            model.anchor_to_direct(base)
        for name, value in model.state_dict().items():
            if name in before:
                torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        with self.assertRaises(ValueError):
            base.configure_residual_training()


if __name__ == '__main__':
    unittest.main(verbosity=2)
