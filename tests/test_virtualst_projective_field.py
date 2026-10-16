"""Constructed canonical-frontier checks; no scientific arrays or data intake."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtualst.data import persist_prediction
from virtualst.observation import ImageCase
from virtualst.projective_field import (
    CanonicalTree, FrontierCountObservation, ProjectiveField,
    ProjectiveFieldOptions, ProjectiveImageCase, _active_bands)


BANDS = ('constructed root-to-coarse band; geometry only',
         'constructed coarse-to-finest band; geometry only')
GENES = ('GA', 'GB', 'GC')


def case(name='A', group='sourceA', features=None):
    features = features if features is not None else [[-1, 0], [1, 2], [0, -1], [2, 1]]
    x = torch.tensor(features, dtype=torch.float64)
    image = ImageCase(name, group, tuple(f'{name}:atom{i}' for i in range(len(x))), x,
        torch.tensor([[i, i+1] for i in range(len(x)-1)], dtype=torch.long).reshape(-1, 2),
        'constructed native assay', 'constructed canonical finest atoms', 'constructed H-only producer')
    if len(x) == 1:
        parent, leaves, bands = [-1], [0], (-1,)
    elif len(x) == 4:
        parent, leaves, bands = [-1, 0, 0, 1, 1, 2, 2], [6, 3, 5, 4], (0, 1, 1, -1, -1, -1, -1)
    else:
        raise ValueError('constructed helper supports four atoms or singleton')
    tree = CanonicalTree(torch.tensor(parent), torch.tensor(leaves),
        tuple(f'{name}:node{i}' for i in range(len(parent))), image.support_ids,
        bands, BANDS, 'constructed immutable image-defined canonical geometry; no physical claim')
    return ProjectiveImageCase(image, tree)


def observation(image_case, nodes, counts, mask=None):
    y = torch.tensor(counts, dtype=torch.float64)
    mask = torch.ones_like(y, dtype=torch.bool) if mask is None else torch.tensor(mask, dtype=torch.bool)
    y[~mask] = float('nan')
    image = image_case.image
    return FrontierCountObservation(image.case_id, image.source_group, image_case.tree.identity(),
        tuple(image_case.tree.node_ids[node] for node in nodes), GENES, y, mask,
        image.assay, image.support, 'constructed native integer frontier counts')


def pairs():
    a, b = case(), case('B', 'sourceB', [[3, 1], [0, 2], [1, -2], [-1, 1]])
    first = observation(a, a.tree.leaf_nodes.tolist(), [[1, 6, 0], [8, 0, 2], [0, 2, 4], [5, 1, 3]])
    second = observation(b, [1, 2], [[4, 0, 3], [1, 8, 5]],
                         [[True, False, True], [True, True, True]])
    return ((a, first), (b, second))


class CanonicalFrontierChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_prefix_free_partial_coverage_masks_and_binding(self):
        image_case = case()
        valid = observation(image_case, [1, 6], [[13, 1, 5], [0, 0, 0]],
                            [[True, True, True], [False, False, False]])
        layout = image_case.validate()
        rows = valid.validate(image_case)
        self.assertEqual(_active_bands(layout, valid, rows), (0,))
        self.assertEqual(layout.sizes.tolist(), [4., 2., 2., 1., 1., 1., 1.])
        self.assertEqual(layout.support_ids, image_case.image.support_ids)
        nested = observation(image_case, [0, 3], [[14, 9, 9], [8, 0, 2]])
        with self.assertRaisesRegex(ValueError, 'prefix-free'):
            nested.validate(image_case)
        for invalid in (replace(valid, case_id='other'), replace(valid, source_group='other'),
                        replace(valid, tree_id='0'*64), replace(valid, assay='other'),
                        replace(valid, support='other'), replace(valid, node_ids=('unknown', valid.node_ids[1])),
                        replace(valid, node_ids=(valid.node_ids[0],)*2)):
            with self.assertRaises(ValueError):
                invalid.validate(image_case)
        fractional = valid.counts.clone()
        fractional[0, 0] = .5
        with self.assertRaises(ValueError):
            replace(valid, counts=fractional).validate(image_case)

    def test_explicit_band_contract_not_tree_depth_and_invalid_order(self):
        image_case = case()
        # Explicit bands may skip a declared scale; they are never compacted.
        expanded = replace(image_case.tree,
            node_band=(0, 2, 2, -1, -1, -1, -1),
            band_definitions=(BANDS[0], 'explicit unused middle physical band', BANDS[1]))
        self.assertEqual(expanded.compile(image_case.image).node_band[1], 2)
        self.assertNotEqual(expanded.identity(), image_case.tree.identity())
        for invalid in (replace(image_case.tree, node_band=(1, 0, 0, -1, -1, -1, -1)),
                        replace(image_case.tree, node_band=(0, 1, 1, 0, -1, -1, -1)),
                        replace(image_case.tree, leaf_support_ids=tuple(reversed(image_case.image.support_ids)))):
            with self.assertRaises(ValueError):
                invalid.compile(image_case.image)


class ProjectiveFieldChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.options = ProjectiveFieldOptions(programs=2, hidden_width=5, fourier_width=3,
            steps=3, learning_rate=.01, weight_decay=.2, seed=20261016)
        cls.pairs = pairs()
        cls.model = ProjectiveField.fit(cls.pairs, options=cls.options)

    def test_exact_conservation_fine_and_ordered_node_query_without_renormalization(self):
        image_case, _ = self.pairs[0]
        state = self.model.infer(image_case)
        native = self.model.query(state, GENES)
        subset = self.model.query(state, ('GC', 'GA'))
        torch.testing.assert_close(subset.mean, native.mean[:, [2, 0]], atol=0, rtol=0)
        self.assertEqual(native.support_ids, image_case.image.support_ids)
        self.assertEqual(native.state.shape, (4, self.options.programs))
        means = state.node_log_mean.exp()
        for node, children in ((0, [1, 2]), (1, [3, 4]), (2, [5, 6])):
            torch.testing.assert_close(means[children].sum(0), means[node], atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(native.mean.sum(0), state.log_total.exp(), atol=1e-14, rtol=1e-14)
        selected_ids = (image_case.tree.node_ids[2], image_case.tree.node_ids[0])
        selected = self.model.query(state, ('GB', 'GA'), node_queries=selected_ids)
        torch.testing.assert_close(selected.mean, means[[2, 0]][:, [1, 0]], atol=0, rtol=0)
        self.assertEqual(selected.support_ids, selected_ids)
        self.assertEqual(selected.state.shape, (2, self.options.programs))
        for bad in (('unknown',), (), ('GA', 'GA'), {'GA', 'GB'}):
            with self.assertRaises(ValueError):
                self.model.query(state, bad)

    def test_frontier_native_score_geometry_denominator_and_masked_gradient(self):
        model = ProjectiveField._initialized(self.pairs, self.options)
        manual = 0.
        for image_case, obs, phi, layout, rows, _, denominator in model._prepare(self.pairs):
            total, flow, node_eta, _ = model._field(phi, layout)
            eta = node_eta[list(rows)]
            mask = obs.observed
            expected_denominator = float((mask.to(torch.float64)*layout.sizes[list(rows), None]).sum())
            self.assertEqual(denominator, expected_denominator)
            score = (eta[mask].exp()-obs.counts[mask]*eta[mask]).sum()/denominator
            manual += float(score.detach())/2
            gradient, = torch.autograd.grad(score, total, retain_graph=True)
            expected = torch.zeros(3, dtype=torch.float64)
            for column in range(3):
                selected = mask[:, column]
                expected[column] = (eta[selected, column].detach().exp()-obs.counts[selected, column]).sum()/denominator
            torch.testing.assert_close(gradient, expected, atol=1e-15, rtol=1e-14)
        first = self.model.report['training']['history'][0]['objective_before_update']
        self.assertAlmostEqual(first, manual, places=14)
        self.assertEqual(self.model.report['training']['section_denominators'], {'A': 12., 'B': 10.})
        # Complete coarsening keeps total gradients fixed because atom mass is conserved.
        image_case, fine = self.pairs[0]
        coarse = observation(image_case, [1, 2], [[13, 1, 5], [1, 8, 4]])
        layout = image_case.validate()
        total, flow, node_eta, _ = model._field(model.dictionary(image_case.image), layout)
        gradients = []
        for obs in (fine, coarse):
            rows = obs.validate(image_case, layout=layout)
            denominator = float((obs.observed.to(torch.float64)*layout.sizes[list(rows), None]).sum())
            selected_eta = node_eta[list(rows)][obs.observed]
            loss = (selected_eta.exp()-obs.counts[obs.observed]*selected_eta).sum()/denominator
            gradients.append(torch.autograd.grad(loss, total, retain_graph=True)[0])
        torch.testing.assert_close(*gradients, atol=1e-15, rtol=1e-14)

    def test_coarse_stage_preserves_fine_parameters_momentum_and_unseen_H_conditionals(self):
        image_case, fine = self.pairs[0]
        model = ProjectiveField._initialized(((image_case, fine),), self.options)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.4)
        model._optimize(((image_case, fine),), steps=3, optimizer=optimizer)
        fine_parameters = tuple(model.bands[1].parameters())
        self.assertTrue(any(float(optimizer.state[p]['exp_avg'].abs().max()) > 0 for p in fine_parameters))
        protected_values = [p.detach().clone() for p in fine_parameters]
        protected_state = [deepcopy(optimizer.state[p]) for p in fine_parameters]
        dictionary = {name: value.clone() for name, value in model.dictionary.state_dict().items()}
        offset = model.offset.clone()
        unseen = case('unseen', 'new_source', [[8, -3], [-2, 4], [0, 9], [5, 6]])
        layout = unseen.validate()
        before = model._field(model.dictionary(unseen.image), layout)
        before_probability = before[1].log_child_probability.detach().clone()
        before_mean = before[2].detach().clone()
        coarse = observation(image_case, [1, 2], [[13, 1, 5], [1, 8, 4]])
        trace = model._optimize(((image_case, coarse),), steps=3, optimizer=optimizer)
        self.assertEqual(trace['active_bands'], [0])
        self.assertEqual(trace['inactive_bands'], [1])
        for parameter, value, state in zip(fine_parameters, protected_values, protected_state):
            self.assertIsNone(parameter.grad)
            torch.testing.assert_close(parameter, value, atol=0, rtol=0)
            for name, tensor in state.items():
                torch.testing.assert_close(optimizer.state[parameter][name], tensor, atol=0, rtol=0)
        after = model._field(model.dictionary(unseen.image), layout)
        # The child edges under band1 are nodes3..6, hence edge indices2..5.
        torch.testing.assert_close(after[1].log_child_probability[2:], before_probability[2:], atol=0, rtol=0)
        self.assertGreater(float((after[2].detach()-before_mean).abs().max()), 1e-8)
        for name, tensor in model.dictionary.state_dict().items():
            torch.testing.assert_close(tensor, dictionary[name], atol=0, rtol=0)
        torch.testing.assert_close(model.offset, offset, atol=0, rtol=0)
        model._optimize(((image_case, fine),), steps=1, optimizer=optimizer)
        self.assertTrue(any(not torch.equal(parameter, value) for parameter, value in zip(fine_parameters, protected_values)))

    def test_root_only_and_unobserved_placeholder_do_not_activate_finer_bands(self):
        image_case, fine = self.pairs[0]
        model = ProjectiveField._initialized(((image_case, fine),), self.options)
        before = {name: value.detach().clone() for name, value in model.bands.state_dict().items()}
        root = observation(image_case, [0], [[14, 9, 9]])
        trace = model._optimize(((image_case, root),), steps=2)
        self.assertEqual(trace['active_bands'], [])
        for name, value in model.bands.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        partial = observation(image_case, [1, 6], [[13, 1, 5], [0, 0, 0]],
                              [[True, True, True], [False, False, False]])
        trace = model._optimize(((image_case, partial),), steps=1)
        self.assertEqual(trace['active_bands'], [0])

    def test_shared_trainable_path_control_changes_unseen_fine_conditionals(self):
        image_case, fine = self.pairs[0]
        options = replace(self.options, sharing='shared')
        model = ProjectiveField._initialized(((image_case, fine),), options)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.4)
        model._optimize(((image_case, fine),), steps=3, optimizer=optimizer)
        shared_parameters = tuple(model.shared_hidden.parameters())
        shared_values = [parameter.detach().clone() for parameter in shared_parameters]
        shared_states = [deepcopy(optimizer.state[parameter]) for parameter in shared_parameters]
        root = observation(image_case, [0], [[14, 9, 9]])
        root_trace = model._optimize(((image_case, root),), steps=1, optimizer=optimizer)
        self.assertEqual(root_trace['active_bands'], [])
        for parameter, value, state in zip(shared_parameters, shared_values, shared_states):
            self.assertIsNone(parameter.grad)
            torch.testing.assert_close(parameter, value, atol=0, rtol=0)
            for name, tensor in state.items():
                torch.testing.assert_close(optimizer.state[parameter][name], tensor, atol=0, rtol=0)
        unseen = case('unseen_shared', 'new_source', [[8, -3], [-2, 4], [0, 9], [5, 6]])
        layout = unseen.validate()
        before = model._field(model.dictionary(unseen.image), layout)[1].log_child_probability.detach().clone()
        fine_parameters = [parameter.detach().clone() for parameter in model.bands[1].parameters()]
        coarse = observation(image_case, [1, 2], [[13, 1, 5], [1, 8, 4]])
        trace = model._optimize(((image_case, coarse),), steps=3, optimizer=optimizer)
        self.assertFalse(trace['global_fine_conditional_protection'])
        self.assertTrue(any(parameter.grad is not None and float(parameter.grad.abs().max()) > 1e-12
                            for parameter in model.shared_hidden.parameters()))
        for parameter, value in zip(model.bands[1].parameters(), fine_parameters):
            torch.testing.assert_close(parameter, value, atol=0, rtol=0)
        after = model._field(model.dictionary(unseen.image), layout)[1].log_child_probability
        self.assertGreater(float((after[2:].detach()-before[2:]).abs().max()), 1e-10)
        # Sharing has an actual model path, not only an optimizer-decay artifact.
        self.assertEqual(model.shared_hidden[0].out_features, len(BANDS)*options.hidden_width)
        fitted = ProjectiveField.fit(((image_case, fine),), options=replace(options, steps=1))
        self.assertEqual(fitted.report['parameter_count'], sum(p.numel() for p in fitted.parameters()))
        self.assertIn('shared image path', fitted.report['protection'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'shared.npz'
            digest = fitted.save(path)
            loaded = ProjectiveField.load(path, expected_sha256=digest)
            torch.testing.assert_close(loaded.predict(image_case, GENES).mean,
                                       fitted.predict(image_case, GENES).mean, atol=0, rtol=0)

    def test_fit_only_frontier_offset_and_no_missing_zero_labels(self):
        model = ProjectiveField._initialized(self.pairs, self.options)
        numerator, denominator = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
        for image_case, obs in self.pairs:
            layout = image_case.validate()
            rows = obs.validate(image_case, layout=layout)
            measure = float((obs.observed.to(torch.float64)*layout.sizes[list(rows), None]).sum())
            weight = .5/measure
            for j in range(3):
                mask = obs.observed[:, j]
                numerator[j] += weight*obs.counts[mask, j].sum()
                denominator[j] += weight*layout.sizes[list(rows)][mask].sum()
        torch.testing.assert_close(model.offset.exp(), numerator/denominator, atol=1e-15, rtol=1e-14)
        changed = []
        for image_case, obs in self.pairs:
            y = obs.counts.clone()
            y[~obs.observed] = -1e200
            changed.append((image_case, replace(obs, counts=y)))
        second = ProjectiveField.fit(changed, options=self.options)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(second.state_dict()[name], value, atol=0, rtol=0)
        center = (self.pairs[0][0].image.features.mean(0)+self.pairs[1][0].image.features.mean(0))/2
        torch.testing.assert_close(model.dictionary.scaler.center, center, atol=0, rtol=0)

    def test_exact_no_pickle_model_and_prediction_persistence_with_contract_failures(self):
        model = self.model
        image_case = self.pairs[0][0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.npz'
            digest = model.save(path)
            self.assertEqual(digest, sha256(path.read_bytes()).hexdigest())
            restored = ProjectiveField.load(path, expected_sha256=digest)
            self.assertEqual(restored.model_id, model.model_id)
            self.assertEqual(restored.configuration(), model.configuration())
            for nodes in (None, (image_case.tree.node_ids[2], image_case.tree.node_ids[0])):
                prediction = restored.predict(image_case, ('GC', 'GA'), node_queries=nodes)
                reference = model.predict(image_case, ('GC', 'GA'), node_queries=nodes)
                torch.testing.assert_close(prediction.mean, reference.mean, atol=0, rtol=0)
                out = Path(directory)/('fine.npz' if nodes is None else 'node.npz')
                persist_prediction(prediction, out, model_id=restored.model_id)
                with np.load(out, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['mean'], prediction.mean.numpy())
                    np.testing.assert_array_equal(saved['support_ids'], prediction.support_ids)
            with self.assertRaises(ValueError):
                ProjectiveField.load(path, expected_sha256='0'*64)
            restored.bands[1].gene_contrasts.data.add_(.1)
            with self.assertRaises(ValueError):
                restored.infer(image_case)
        changed = replace(image_case, image=replace(image_case.image, feature_source='other producer'))
        with self.assertRaises(ValueError):
            model.infer(changed)
        changed = replace(image_case, tree=replace(image_case.tree, band_definitions=('other root scale', BANDS[1])))
        with self.assertRaises(ValueError):
            model.infer(changed)
        changed = replace(image_case, tree=replace(image_case.tree, geometry_source='changed canonical geometry'))
        with self.assertRaises(ValueError):
            model.infer(changed)
        changed = replace(image_case, image=replace(image_case.image, source_group='relabeled source'))
        with self.assertRaises(ValueError):
            model.infer(changed)

    def test_singleton_and_all_genes_need_fitting_coverage(self):
        single = case('one', 'single_source', [[2, 4]])
        obs = observation(single, [0], [[1, 0, 3]])
        model = ProjectiveField.fit(((single, obs),), options=replace(self.options, steps=1))
        prediction = model.predict(single, ('GC', 'GB'))
        self.assertEqual(prediction.state.shape, (1, self.options.programs))
        torch.testing.assert_close(prediction.state, torch.zeros_like(prediction.state), atol=0, rtol=0)
        self.assertEqual(model.report['training']['active_bands'], [])
        missing = obs.observed.clone()
        missing[:, 2] = False
        with self.assertRaises(ValueError):
            ProjectiveField.fit(((single, replace(obs, observed=missing)),), options=self.options)


if __name__ == '__main__':
    unittest.main()
