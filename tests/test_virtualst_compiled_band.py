"""Constructed cached/basis learners; no scientific-array intake."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from virtualst.allocation_field import conserved_tree_flow
from virtualst.compiled_band import CompiledBandField, fit_compiled, initialize_compiled, _raw_inputs
from virtualst.observation import ImageCase, native_count_score
from virtualst.projective_field import CanonicalTree, FrontierCountObservation, ProjectiveFieldOptions, ProjectiveImageCase
from virtualst.projective_staged import fork_stage, initialize_fine, parameter_sha256


GENES = ('GA', 'GB', 'GC')


def case(name, group, values):
    image = ImageCase(name, group, tuple(f'{name}:{i}' for i in range(4)),
        torch.tensor(values, dtype=torch.float64), torch.empty((0, 2), dtype=torch.long),
        'constructed native assay', 'constructed retained atoms', 'constructed shared H producer')
    tree = CanonicalTree(torch.tensor([-1, 0, 0, 1, 1, 2, 2]), torch.tensor([6, 3, 5, 4]),
        tuple(f'{name}:node{i}' for i in range(7)), image.support_ids,
        (0, 1, 1, -1, -1, -1, -1), ('constructed coarse band', 'constructed fine band'),
        'constructed H-only grouping; no physical resolution claim')
    return ProjectiveImageCase(image, tree)


def observation(image_case, nodes, values, mask=None):
    y = torch.tensor(values, dtype=torch.float64)
    mask = torch.ones_like(y, dtype=torch.bool) if mask is None else torch.tensor(mask, dtype=torch.bool)
    y[~mask] = float('nan')
    image = image_case.image
    return FrontierCountObservation(image.case_id, image.source_group, image_case.tree.identity(),
        tuple(image_case.tree.node_ids[i] for i in nodes), GENES, y, mask,
        image.assay, image.support, 'constructed native frontier counts')


class CompiledBandChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.a = case('A', 'sourceA', [[-1, 0], [1, 2], [0, -1], [2, 1]])
        cls.c = case('C', 'sourceC', [[3, -1], [0, 4], [-2, 2], [1, 5]])
        cls.unseen = case('unseen', 'sourceE', [[8, -3], [-2, 4], [0, 9], [5, 6]])
        fine = observation(cls.a, [6, 3, 5, 4], [[1, 6, 0], [8, 0, 2], [0, 2, 4], [5, 1, 3]],
                           [[True, False, True], [True, True, True], [True, True, True], [True, True, True]])
        cls.fine = ((cls.a, fine),)
        cls.options = ProjectiveFieldOptions(programs=2, hidden_width=4, fourier_width=2,
            steps=5, learning_rate=.01, weight_decay=0., seed=20261016)
        cls.base = initialize_fine(cls.fine, image_cases=(cls.a, cls.c), options=cls.options, fine_steps=3)

    def test_complete_thin_SVD_reconstruction_initial_field_and_no_rank_threshold(self):
        base = self.base
        model = initialize_compiled(base, parameterization='basis', diagnostic_cases=(self.a, self.c, self.unseen))
        rows = min(2*self.options.hidden_width, base.bands[0].program[0].in_features)
        self.assertEqual(model.row_basis.shape, (rows, model.input_width))
        torch.testing.assert_close(model.row_basis@model.row_basis.T,
            torch.eye(rows, dtype=torch.float64), atol=2e-15, rtol=1e-13)
        for old, new in zip(base.bands, model.bands):
            torch.testing.assert_close(new.program[0].weight@model.row_basis, old.program[0].weight, atol=1e-14, rtol=1e-13)
            torch.testing.assert_close(new.program[0].bias, old.program[0].bias, atol=0, rtol=0)
            torch.testing.assert_close(new.program[2].weight, old.program[2].weight, atol=0, rtol=0)
        for mode in ('full', 'basis'):
            fitted = initialize_compiled(base, parameterization=mode, diagnostic_cases=(self.a, self.c, self.unseen))
            for candidate in (self.a, self.c, self.unseen):
                torch.testing.assert_close(fitted.infer(candidate).node_log_mean,
                    base.infer(candidate).node_log_mean, atol=1e-12, rtol=0)
        degenerate = deepcopy(base)
        with torch.no_grad():
            for module in degenerate.bands:
                module.program[0].weight.zero_()
        report = dict(degenerate.report, fine_checkpoint_parameter_sha256=parameter_sha256(degenerate))
        degenerate._seal(report)
        zero = initialize_compiled(degenerate, parameterization='basis', diagnostic_cases=(self.a,))
        self.assertEqual(zero.basis_rows, rows)  # Zero singular values do not remove rows.

    def test_cached_full_native_gradient_and_actual_fit_match_uncached_control(self):
        model = initialize_compiled(self.base, parameterization='full')
        cache = model.cache_image(self.a)
        obs = self.fine[0][1]
        rows = obs.validate(self.a)
        cached = model._cached_field(cache)[2][list(rows)]
        raw = model._field(model.dictionary(self.a.image), self.a.validate())[2][list(rows)]
        a, b = native_count_score(cached, obs), native_count_score(raw, obs)
        parameters = tuple(model.parameters())
        ga = torch.autograd.grad(a, parameters)
        gb = torch.autograd.grad(b, parameters)
        for left, right in zip(ga, gb):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        actual = fit_compiled(self.base, self.fine, parameterization='full', steps=2,
                              diagnostic_cases=(self.a, self.c, self.unseen))
        expected = fork_stage(self.base, self.fine, sharing='isolated', steps=2, stage='fine_only')
        for (name, left), (other, right) in zip(actual.named_parameters(), expected.named_parameters()):
            self.assertEqual(name, other)
            torch.testing.assert_close(left, right, atol=1e-14, rtol=1e-13)
        for candidate in (self.a, self.c, self.unseen):
            torch.testing.assert_close(actual.predict(candidate, GENES).log_mean,
                                       expected.predict(candidate, GENES).log_mean, atol=1e-13, rtol=0)

    def test_basis_native_gradient_chain_partial_geometry_and_H_only_cache_binding(self):
        model = initialize_compiled(self.base, parameterization='basis')
        layout = self.a.validate()
        cache = model.cache_image(self.a)
        partial = observation(self.a, [1, 6], [[13, 1, 5], [1, 2, 0]],
                              [[True, False, True], [False, True, True]])
        rows = partial.validate(self.a)
        measure = float((partial.observed.to(torch.float64)*layout.sizes[list(rows), None]).sum())
        self.assertEqual(measure, 6.)
        eta = model._cached_field(cache)[2][list(rows)]
        loss = native_count_score(eta, partial)*int(partial.observed.sum())/measure
        coefficient = model.bands[0].program[0].weight
        gc, = torch.autograd.grad(loss, coefficient)
        root, children, raw = _raw_inputs(model.dictionary(self.a.image), layout)
        independent_W = (coefficient.detach()@model.row_basis).requires_grad_()
        scores = torch.zeros((6, 3), dtype=torch.float64)
        for band, module in enumerate(model.bands):
            weight = independent_W if band == 0 else module.program[0].weight.detach()@model.row_basis
            hidden = F.silu(F.linear(raw[band], weight, module.program[0].bias.detach()))
            program = F.linear(hidden, module.program[2].weight.detach())
            logits = layout.sizes[children[band], None].log()+program@module.gene_contrasts.detach().T
            scores = scores.index_copy(0, children[band]-1, logits)
        flow = conserved_tree_flow(layout.topology.parent, layout.topology.leaf_nodes, scores)
        total = (model.offset+model.total_head(root)).detach()+np.log(4.)
        reference_eta = (total+flow.node_log_mass)[list(rows)]
        reference_loss = native_count_score(reference_eta, partial)*int(partial.observed.sum())/measure
        gw, = torch.autograd.grad(reference_loss, independent_W)
        torch.testing.assert_close(gc, gw@model.row_basis.T, atol=1e-14, rtol=1e-11)
        self.assertFalse(cache.root_input.requires_grad)
        self.assertFalse(any(value.requires_grad for value in cache.band_inputs))
        damaged = deepcopy(cache)
        damaged.band_inputs[0].add_(.1)
        with self.assertRaises(ValueError):
            model._validate_cache(damaged, self.a)
        damaged = deepcopy(cache)
        damaged.layout.sizes[0] += 1
        with self.assertRaises(ValueError):
            model._validate_cache(damaged, self.a)
        changed = replace(self.a, image=replace(self.a.image, feature_source='wrong producer'))
        with self.assertRaises(ValueError):
            model._validate_cache(cache, changed)

    def test_fixed_basis_inactive_band_parameters_optimizer_and_unseen_conditionals(self):
        model = initialize_compiled(self.base, parameterization='basis')
        cache = model.cache_image(self.a)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.3)
        model._optimize_cached(self.fine, steps=2, caches=(cache,), optimizer=optimizer)
        parameters = tuple(model.bands[1].parameters())
        before = [value.detach().clone() for value in parameters]
        state = [deepcopy(optimizer.state[value]) for value in parameters]
        basis = model.row_basis.clone()
        old = model._field(model.dictionary(self.unseen.image), self.unseen.validate())[1].log_child_probability.detach().clone()
        coarse = observation(self.a, [1, 2], [[13, 1, 5], [1, 2, 4]])
        trace = model._optimize_cached(((self.a, coarse),), steps=2, caches=(cache,), optimizer=optimizer)
        self.assertEqual(trace['active_bands'], [0])
        for value, previous, optimizer_state in zip(parameters, before, state):
            self.assertIsNone(value.grad)
            torch.testing.assert_close(value, previous, atol=0, rtol=0)
            for name, tensor in optimizer_state.items():
                torch.testing.assert_close(optimizer.state[value][name], tensor, atol=0, rtol=0)
        torch.testing.assert_close(model.row_basis, basis, atol=0, rtol=0)
        new = model._field(model.dictionary(self.unseen.image), self.unseen.validate())[1].log_child_probability
        torch.testing.assert_close(new[2:], old[2:], atol=0, rtol=0)

    def test_complete_persistence_precomposed_inference_and_unambiguous_costs(self):
        for mode in ('full', 'basis'):
            model = fit_compiled(self.base, self.fine, parameterization=mode, steps=1,
                                 diagnostic_cases=(self.a, self.c, self.unseen))
            self.assertEqual(model.report['new_optimizer_updates'], 1)
            self.assertEqual(model.report['ancestry_optimizer_updates'], 4)
            self.assertFalse(model.report['cache']['RNA_values'])
            self.assertEqual(model.report['costs']['trainable_parameters'], sum(p.numel() for p in model.parameters()))
            self.assertEqual(model.report['costs']['fixed_basis_elements'], model.row_basis.numel())
            self.assertTrue(all('precomposed' not in name for name in model.state_dict()))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'compiled.npz'
                digest = model.save(path)
                restored = CompiledBandField.load(path, expected_sha256=digest)
                self.assertIsNone(restored._inference_cache)
                torch.testing.assert_close(restored.predict(self.unseen, ('GC', 'GA')).mean,
                                           model.predict(self.unseen, ('GC', 'GA')).mean, atol=0, rtol=0)
                if mode == 'basis':
                    self.assertEqual(restored._inference_cache[0], restored.model_id)
                    self.assertEqual(restored._inference_cache[1][0].shape[1], restored.input_width)
                with np.load(path, allow_pickle=False) as saved:
                    self.assertEqual(saved['row_basis'].shape, tuple(model.row_basis.shape))
                    self.assertEqual(saved['bands.0.program.0.weight'].shape, tuple(model.bands[0].program[0].weight.shape))
                restored.bands[0].program[0].weight.data.add_(.1)
                with self.assertRaises(ValueError):
                    restored.infer(self.unseen)
            with self.assertRaises(ValueError):
                model.predict(self.unseen, {'GA', 'GB'})


if __name__ == '__main__':
    unittest.main()
