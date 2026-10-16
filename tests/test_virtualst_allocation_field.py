"""Constructed conserved-flow and complete-estimator checks; no scientific data."""
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtualst.allocation_field import (
    AllocationField, AllocationFieldOptions, conserved_tree_flow,
    masked_total_allocation_terms)
from virtualst.data import persist_prediction
from virtualst.feature_identity import bind_feature_producer
from virtualst.molecular_field import image_region_tree
from virtualst.observation import CountObservation, ImageCase, native_count_score


def pair(name, group, features, counts, mask=None):
    x = torch.tensor(features, dtype=torch.float64)
    image = ImageCase(name, group, tuple(f'{name}:{i}' for i in range(len(x))), x,
        torch.tensor([[i, i+1] for i in range(len(x)-1)], dtype=torch.long).reshape(-1, 2),
        'constructed native assay', 'constructed native supports', 'constructed image producer')
    y = torch.tensor(counts, dtype=torch.float64)
    observed = torch.ones_like(y, dtype=torch.bool) if mask is None else torch.tensor(mask, dtype=torch.bool)
    y[~observed] = float('nan')
    observation = CountObservation(image.support_ids, ('GA', 'GB', 'GC'), y, observed,
                                  image.assay, image.support, 'constructed integer observations')
    return image, observation


def examples():
    return (
        pair('A1', 'A', [[-1, 0], [0, 1], [1, 0]], [[0, 4, 1], [2, 2, 2], [5, 0, 3]]),
        pair('A2', 'A', [[2, -1]], [[3, 1, 0]]),
        pair('B1', 'B', [[-1, 1], [1, 2]], [[0, 3, 2], [4, 1, 4]],
             [[True, True, False], [True, True, True]]))


class ConservedFlowChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.parent = torch.tensor([-1, 0, 0, 1, 1, 2, 2])
        # Native order deliberately differs from topological leaf order.
        self.leaves = torch.tensor([6, 3, 5, 4])
        self.scores = torch.tensor([[.4, -.7], [-.2, .3], [.8, -.1],
                                    [-.4, .6], [.1, -.9], [-.6, .2]], dtype=torch.float64)

    def test_independent_path_reference_mass_conservation_and_gauge(self):
        flow = conserved_tree_flow(self.parent, self.leaves, self.scores)
        reference = np.zeros((7, 2))
        reference[0] = 1
        scores = self.scores.numpy()
        for parent, children in ((0, [1, 2]), (1, [3, 4]), (2, [5, 6])):
            weights = np.exp(scores[np.asarray(children)-1])
            probabilities = weights/weights.sum(0)
            reference[children] = reference[parent]*probabilities
        torch.testing.assert_close(flow.node_log_mass.exp(), torch.from_numpy(reference), atol=1e-15, rtol=1e-14)
        torch.testing.assert_close(flow.log_allocation.exp(), torch.from_numpy(reference[self.leaves]), atol=1e-15, rtol=1e-14)
        torch.testing.assert_close(flow.log_allocation.exp().sum(0), torch.ones(2, dtype=torch.float64), atol=1e-15, rtol=0)
        for parent, children in ((0, [1, 2]), (1, [3, 4]), (2, [5, 6])):
            torch.testing.assert_close(flow.node_log_mass[children].exp().sum(0),
                flow.node_log_mass[parent].exp(), atol=1e-15, rtol=1e-14)
        # Gene-wise common additive split drives cancel within every sibling set.
        shifted = conserved_tree_flow(self.parent, self.leaves, self.scores+torch.tensor([1.3, -2.]))
        torch.testing.assert_close(shifted.log_allocation, flow.log_allocation, atol=1e-15, rtol=1e-14)

    def test_native_size_baseline_irregular_degree_and_singleton(self):
        parent = torch.tensor([-1, 0, 0, 1, 1, 1, 2])
        leaves = torch.tensor([5, 6, 3, 4])
        sizes = torch.tensor([3., 1., 1., 1., 1., 1.], dtype=torch.float64)
        flow = conserved_tree_flow(parent, leaves, sizes.log()[:, None].expand(-1, 3))
        torch.testing.assert_close(flow.log_allocation.exp(),
            torch.full((4, 3), .25, dtype=torch.float64), atol=1e-15, rtol=0)
        singleton = conserved_tree_flow(torch.tensor([-1]), torch.tensor([0]),
                                        torch.empty((0, 3), dtype=torch.float64))
        self.assertEqual(singleton.log_child_probability.shape, (0, 3))
        torch.testing.assert_close(singleton.log_allocation, torch.zeros((1, 3), dtype=torch.float64))
        with self.assertRaises(ValueError):
            conserved_tree_flow(torch.tensor([-1, 0]), torch.tensor([0]), self.scores[:1])

    def test_masked_analytic_branch_and_total_gradients(self):
        scores = self.scores.clone().requires_grad_()
        log_total = torch.tensor([math.log(8), math.log(5)], dtype=torch.float64, requires_grad=True)
        flow = conserved_tree_flow(self.parent, self.leaves, scores)
        mask = torch.tensor([[True, False], [True, True], [False, True], [True, True]])
        y = torch.tensor([[0., float('nan')], [3., 0.], [float('nan'), 4.], [1., 2.]], dtype=torch.float64)
        log_mean = log_total+flow.log_allocation
        loss = (log_mean[mask].exp()-y[mask]*log_mean[mask]).sum()
        score_gradient, total_gradient = torch.autograd.grad(loss, (scores, log_total))
        # Independent subtree residual accumulation gives dL/dz_c=R_c-p_c*R_parent.
        residual = torch.zeros_like(log_mean)
        residual[mask] = log_mean[mask].detach().exp()-y[mask]
        subtree = torch.zeros((7, 2), dtype=torch.float64)
        for row, leaf in enumerate(self.leaves.tolist()):
            node = leaf
            while node >= 0:
                subtree[node] += residual[row]
                node = int(self.parent[node])
        expected = torch.stack([subtree[child]-flow.log_child_probability[child-1].detach().exp()*subtree[int(self.parent[child])]
                                for child in range(1, 7)])
        torch.testing.assert_close(score_gradient, expected, atol=2e-15, rtol=1e-13)
        torch.testing.assert_close(total_gradient, subtree[0], atol=2e-15, rtol=1e-13)
        self.assertTrue(torch.isfinite(score_gradient).all())

    def test_exact_mask_score_terms_and_absent_gene(self):
        image, observation = pair('mask', 'S', [[0, 0], [1, 0], [2, 1]],
            [[0, 3, 0], [2, 0, 0], [1, 2, 0]],
            [[True, True, False], [True, False, False], [True, True, False]])
        tree = image_region_tree(image)
        scores = torch.arange((len(tree.parent)-1)*3, dtype=torch.float64).reshape(-1, 3)/7
        flow = conserved_tree_flow(tree.parent, tree.leaf_nodes, scores)
        log_total = torch.tensor([1.3, 1.1, .7], dtype=torch.float64, requires_grad=True)
        terms = masked_total_allocation_terms(log_total, flow.log_allocation, observation)
        direct = native_count_score(log_total+flow.log_allocation, observation)
        reference = (terms['total_score']+terms['allocation_score']).sum()/int(observation.observed.sum())
        torch.testing.assert_close(reference, direct, atol=1e-15, rtol=1e-14)
        self.assertEqual(terms['complete_genes'].tolist(), [True, False, False])
        torch.testing.assert_close(terms['observed_mass'][0], torch.tensor(1., dtype=torch.float64), atol=1e-15, rtol=0)
        self.assertLess(float(terms['observed_mass'][1]), 1.)
        self.assertEqual(float(terms['total_score'][2]+terms['allocation_score'][2]), 0.)
        self.assertEqual(float(torch.autograd.grad(reference, log_total)[0][2]), 0.)
        changed = observation.counts.clone()
        changed[~observation.observed] = -999999
        second = masked_total_allocation_terms(log_total, flow.log_allocation, replace(observation, counts=changed))
        for name in ('total_score', 'allocation_score', 'observed_mass', 'observed_counts'):
            torch.testing.assert_close(terms[name], second[name], atol=0, rtol=0)


class AllocationFieldChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.options = AllocationFieldOptions(programs=2, hidden_width=5, fourier_width=3,
                                             steps=3, learning_rate=.01, seed=20261016)
        cls.pairs = examples()
        cls.model = AllocationField.fit(cls.pairs, options=cls.options)

    def test_complete_fit_source_weighting_and_no_teacher(self):
        model = self.model
        self.assertEqual(model.fit_groups, ('A', 'B'))
        self.assertEqual(model.fit_case_ids, ('A1', 'A2', 'B1'))
        self.assertEqual(model.dictionary.fit_case_ids, model.fit_case_ids)
        self.assertEqual(model.report['training']['steps'], 3)
        self.assertEqual(len(model.report['training']['history']), 3)
        self.assertFalse(model.report['teaching'])
        self.assertFalse(model.report['joint_term'])
        self.assertFalse(model.report['soft_targets'])
        self.assertEqual(model.report['teacher_folds'], [])
        self.assertIn('not applicable', model.report['source_exclusion'])
        initialized = AllocationField._initialized(self.pairs, self.options)
        manual = 0.
        for image, observation, phi, tree in initialized._prepare(self.pairs):
            eta = initialized._field(phi, tree)[3]
            mask = observation.observed
            manual += float((eta[mask].exp()-observation.counts[mask]*eta[mask]).mean())/(4 if image.source_group == 'A' else 2)
        self.assertAlmostEqual(model.report['training']['history'][0]['objective_before_update'], manual, places=14)
        # One declared source is legal: this learner has no out-of-source teacher.
        one = AllocationField.fit((self.pairs[0],), options=replace(self.options, steps=1))
        self.assertEqual(one.fit_groups, ('A',))

    def test_h_only_ordered_query_manual_expectation_and_mass(self):
        image, observation = self.pairs[0]
        state = self.model.infer(image)
        all_genes = self.model.query(state, observation.gene_ids)
        subset = self.model.query(state, ('GC', 'GA'))
        torch.testing.assert_close(subset.mean, all_genes.mean[:, [2, 0]], atol=0, rtol=0)
        torch.testing.assert_close(subset.mean,
            (state.log_total[None, [2, 0]]+state.log_allocation[:, [2, 0]]).exp(), atol=0, rtol=0)
        torch.testing.assert_close(all_genes.mean.sum(0), state.log_total.exp(), atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(state.node_log_mass[0], torch.zeros(3, dtype=torch.float64), atol=0, rtol=0)
        self.assertEqual(subset.support_ids, image.support_ids)
        self.assertEqual(subset.gene_ids, ('GC', 'GA'))
        self.assertEqual(subset.units, 'native captured-count mean')
        # Target RNA can be changed outside inference without affecting its graph.
        second_observation = replace(observation, counts=observation.counts+100)
        second_observation.validate(image)
        torch.testing.assert_close(self.model.predict(image, ('GA',)).mean, all_genes.mean[:, :1], atol=0, rtol=0)
        for bad in ((), ('GA', 'GA'), ('unknown',), 'GA'):
            with self.assertRaises(ValueError):
                self.model.query(state, bad)

    def test_fit_only_scaler_offsets_and_initial_uniform_field(self):
        model = AllocationField._initialized(self.pairs, self.options)
        mean_a = (self.pairs[0][0].features.mean(0)+self.pairs[1][0].features.mean(0))/2
        mean_b = self.pairs[2][0].features.mean(0)
        torch.testing.assert_close(model.dictionary.scaler.center, (mean_a+mean_b)/2, atol=0, rtol=0)
        numerator = torch.zeros(3, dtype=torch.float64)
        denominator = torch.zeros_like(numerator)
        for image, obs in self.pairs:
            safe = torch.zeros_like(obs.counts)
            safe[obs.observed] = obs.counts[obs.observed]
            weight = 1/((4 if image.source_group == 'A' else 2)*int(obs.observed.sum()))
            numerator += weight*safe.sum(0)
            denominator += weight*obs.observed.sum(0).to(torch.float64)
        torch.testing.assert_close(model.offset.exp(), numerator/denominator, atol=1e-15, rtol=1e-14)
        before = {name: tensor.clone() for name, tensor in model.dictionary.state_dict().items()}
        image = self.pairs[0][0]
        held = replace(image, case_id='held', source_group='new_source', features=image.features*100+500)
        for candidate in (image, held, self.pairs[1][0]):
            total, flow, programs, log_mean = model._field(model.dictionary(candidate), image_region_tree(candidate))
            torch.testing.assert_close(flow.log_allocation.exp(),
                torch.full_like(flow.log_allocation, 1/len(candidate.support_ids)), atol=1e-15, rtol=1e-14)
            torch.testing.assert_close(log_mean.exp(), model.offset.exp().expand(len(candidate.support_ids), -1), atol=1e-14, rtol=1e-14)
            self.assertTrue(torch.isfinite(total).all())
            self.assertEqual(programs.shape[1], self.options.programs)
        for name, tensor in model.dictionary.state_dict().items():
            torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)

    def test_disjoint_total_allocation_gradients_and_nonzero_program_start(self):
        model = AllocationField._initialized(self.pairs, self.options)
        image, observation = self.pairs[0]
        total, flow, _, eta = model._field(model.dictionary(image), image_region_tree(image))
        total_parameters = tuple(model.total_encoder.parameters())+tuple(model.total_readout.parameters())
        allocation_parameters = tuple(model.allocation_encoder.parameters())+tuple(model.split_program.parameters())+(model.gene_contrasts,)
        self.assertFalse({id(x) for x in total_parameters} & {id(x) for x in allocation_parameters})
        total_grads = torch.autograd.grad(total.sum(), allocation_parameters, allow_unused=True, retain_graph=True)
        self.assertTrue(all(gradient is None for gradient in total_grads))
        flow_grads = torch.autograd.grad(flow.log_allocation.sum(), total_parameters, allow_unused=True, retain_graph=True)
        self.assertTrue(all(gradient is None for gradient in flow_grads))
        objective = native_count_score(eta, observation)
        split_gradient, contrast_gradient = torch.autograd.grad(objective,
            (model.split_program[-1].weight, model.gene_contrasts))
        self.assertGreater(float(split_gradient.abs().max()), 1e-10)
        torch.testing.assert_close(contrast_gradient, torch.zeros_like(contrast_gradient), atol=0, rtol=0)
        # With complete masks the total derivative is independent of allocation.
        log_total = total.detach().clone().requires_grad_()
        other_shape = (flow.log_allocation.detach()+torch.arange(len(image.support_ids), dtype=torch.float64)[:, None]).log_softmax(0)
        a = native_count_score(log_total+flow.log_allocation.detach(), observation)
        b = native_count_score(log_total+other_shape, observation)
        ga, = torch.autograd.grad(a, log_total, retain_graph=True)
        gb, = torch.autograd.grad(b, log_total)
        torch.testing.assert_close(ga, gb, atol=1e-15, rtol=1e-14)

    def test_flat_control_matched_parameters_initialization_and_totals(self):
        tree = AllocationField._initialized(self.pairs, self.options)
        flat = AllocationField._initialized(self.pairs, replace(self.options, mode='flat'))
        self.assertEqual(set(tree.state_dict()), set(flat.state_dict()))
        self.assertEqual(sum(x.numel() for x in tree.parameters()), sum(x.numel() for x in flat.parameters()))
        for name, value in tree.state_dict().items():
            torch.testing.assert_close(value, flat.state_dict()[name], atol=0, rtol=0)
        for image, _ in self.pairs:
            a = tree._field(tree.dictionary(image), image_region_tree(image))
            b = flat._field(flat.dictionary(image), image_region_tree(image))
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
            torch.testing.assert_close(a[3], b[3], atol=1e-15, rtol=1e-14)
        fitted = AllocationField.fit(self.pairs, options=replace(self.options, mode='flat'))
        state = fitted.infer(self.pairs[0][0])
        torch.testing.assert_close(state.log_allocation.exp().sum(0), torch.ones(3, dtype=torch.float64), atol=1e-15, rtol=0)
        self.assertEqual(fitted.report['mode'], 'flat')
        self.assertIn('couples', fitted.report['partial_mask'])

    def test_producer_contract_and_wrong_model_query(self):
        producer = dict(name='constructed frozen H producer', feature_width=2, source_sha256='a'*64)
        bound = tuple((bind_feature_producer(image, producer), observation) for image, observation in self.pairs)
        model = AllocationField.fit(bound, options=replace(self.options, steps=1))
        first = bound[0][0]
        held = replace(first, case_id='held_case', source_group='unseen_source',
                       feature_source='different held image provenance')
        held = bind_feature_producer(held, producer)
        self.assertTrue(torch.isfinite(model.predict(held, ('GB',)).mean).all())
        with self.assertRaises(ValueError):
            model.predict(replace(held, feature_source='different producer'), ('GA',))
        with self.assertRaises(ValueError):
            model.query(self.model.infer(self.pairs[0][0]), ('GA',))
        with self.assertRaises(ValueError):
            model.predict(replace(held, assay='different assay'), ('GA',))

    def test_no_pickle_full_roundtrip_hash_and_mutation_failures(self):
        for mode in ('tree', 'flat'):
            model = self.model if mode == 'tree' else AllocationField.fit(self.pairs,
                options=replace(self.options, mode='flat', steps=1))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'field.npz'
                digest = model.save(path)
                self.assertEqual(digest, sha256(path.read_bytes()).hexdigest())
                with np.load(path, allow_pickle=False) as archive:
                    self.assertTrue(all(archive[name].dtype != object for name in archive.files))
                restored = AllocationField.load(path, expected_sha256=digest)
                self.assertEqual(restored.model_id, model.model_id)
                self.assertEqual(restored.configuration(), model.configuration())
                image = self.pairs[2][0]
                torch.testing.assert_close(restored.predict(image, ('GB', 'GA')).log_mean,
                    model.predict(image, ('GB', 'GA')).log_mean, atol=0, rtol=0)
                with self.assertRaises(ValueError):
                    AllocationField.load(path, expected_sha256='0'*64)
                with self.assertRaises(FileExistsError):
                    model.save(path)
                restored.gene_contrasts.data.add_(.1)
                with self.assertRaises(ValueError):
                    restored.infer(image)

    def test_prediction_persistence_native_rows_irregular_tree_and_singleton(self):
        image, _ = pair('irregular', 'new_source', [[0, 1], [1, 3], [2, -1], [4, 0], [3, 2]],
                        [[0, 0, 0]]*5)
        singleton = self.pairs[1][0]
        for candidate in (image, singleton):
            prediction = self.model.predict(candidate, ('GC', 'GA'))
            self.assertEqual(prediction.state.shape, (len(candidate.support_ids), self.options.programs))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'prediction.npz'
                persist_prediction(prediction, path, model_id=self.model.model_id)
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['support_ids'], candidate.support_ids)
                    np.testing.assert_array_equal(saved['gene_ids'], ('GC', 'GA'))
                    np.testing.assert_array_equal(saved['mean'], prediction.mean.numpy())
                    np.testing.assert_array_equal(saved['state'], prediction.state.numpy())

    def test_missing_nan_native_contract_seed_and_option_failures(self):
        changed = []
        for image, observation in self.pairs:
            counts = observation.counts.clone()
            counts[~observation.observed] = 1e200
            changed.append((image, replace(observation, counts=counts)))
        equivalent = AllocationField.fit(changed, options=self.options)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, equivalent.state_dict()[name], atol=0, rtol=0)
        image, obs = self.pairs[0]
        fractional = obs.counts.clone()
        fractional[0, 0] = .5
        with self.assertRaises(ValueError):
            AllocationField.fit(((image, replace(obs, counts=fractional)),), options=self.options)
        mask = obs.observed.clone()
        mask[:, 2] = False
        with self.assertRaises(ValueError):
            AllocationField.fit(((image, replace(obs, observed=mask)),), options=self.options)
        for options in (replace(self.options, mode='mixture'), replace(self.options, programs=0),
                        replace(self.options, steps=True), replace(self.options, weight_decay=True)):
            with self.assertRaises(ValueError):
                options.validate()


if __name__ == '__main__':
    unittest.main()
