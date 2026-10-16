"""Constructed common-checkpoint/staging contracts; no scientific data."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from virtualst.observation import ImageCase
from virtualst.projective_field import CanonicalTree, FrontierCountObservation, ProjectiveFieldOptions, ProjectiveImageCase
from virtualst.projective_staged import (
    StagedProjectiveField, embed_shared, fork_stage, initialize_fine, parameter_sha256)


GENES = ('GA', 'GB', 'GC')


def case(name, group, values):
    features = torch.tensor(values, dtype=torch.float64)
    image = ImageCase(name, group, tuple(f'{name}:{i}' for i in range(4)), features,
        torch.empty((0, 2), dtype=torch.long), 'constructed native assay',
        'constructed retained atoms', 'constructed shared image producer')
    tree = CanonicalTree(torch.tensor([-1, 0, 0, 1, 1, 2, 2]), torch.tensor([6, 3, 5, 4]),
        tuple(f'{name}:node{i}' for i in range(7)), image.support_ids,
        (0, 1, 1, -1, -1, -1, -1), ('constructed coarse band', 'constructed fine band'),
        'constructed H-only canonical grouping; no physical resolution claim')
    return ProjectiveImageCase(image, tree)


def obs(image_case, nodes, values):
    y = torch.tensor(values, dtype=torch.float64)
    image = image_case.image
    return FrontierCountObservation(image.case_id, image.source_group, image_case.tree.identity(),
        tuple(image_case.tree.node_ids[i] for i in nodes), GENES, y, torch.ones_like(y, dtype=torch.bool),
        image.assay, image.support, 'constructed native count supervision')


class ProjectiveStagedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.a = case('A', 'sourceA', [[-1, 0], [1, 2], [0, -1], [2, 1]])
        cls.c = case('C', 'sourceC', [[3, -1], [0, 4], [-2, 2], [1, 5]])
        cls.unseen = case('unseen', 'sourceE', [[8, -3], [-2, 4], [0, 9], [5, 6]])
        cls.fine = ((cls.a, obs(cls.a, [6, 3, 5, 4], [[1, 6, 0], [8, 0, 2], [0, 2, 4], [5, 1, 3]])),)
        cls.coarse = ((cls.c, obs(cls.c, [1, 2], [[2, 12, 1], [18, 1, 7]])),)
        cls.options = ProjectiveFieldOptions(programs=2, hidden_width=5, fourier_width=2,
            steps=5, learning_rate=.02, weight_decay=0., seed=20261016)
        cls.base = initialize_fine(cls.fine, image_cases=(cls.a, cls.c), options=cls.options, fine_steps=3)

    def test_all_declared_H_transform_fine_only_offset_and_split_ancestry_reload(self):
        model = self.base
        self.assertEqual(model.fit_case_ids, ('A',))
        self.assertEqual(model.fit_groups, ('sourceA',))
        self.assertEqual(model.offset_fit_case_ids, ('A',))
        self.assertEqual(model.image_fit_case_ids, ('A', 'C'))
        self.assertEqual(model.dictionary.fit_groups, ('sourceA', 'sourceC'))
        self.assertEqual(model.dictionary.fit_case_ids, ('A', 'C'))
        center = (self.a.image.features.mean(0)+self.c.image.features.mean(0))/2
        torch.testing.assert_close(model.dictionary.scaler.center, center, atol=0, rtol=0)
        torch.testing.assert_close(model.offset.exp(), self.fine[0][1].counts.mean(0), atol=1e-15, rtol=1e-14)
        self.assertEqual(model.report['fine_checkpoint_parameter_sha256'], parameter_sha256(model))
        self.assertEqual(model.report['training']['steps'], 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fine.npz'
            digest = model.save(path)
            restored = StagedProjectiveField.load(path, expected_sha256=digest)
            self.assertEqual(restored.configuration(), model.configuration())
            for image_case in (self.a, self.c, self.unseen):
                torch.testing.assert_close(restored.predict(image_case, ('GC', 'GA')).mean,
                                           model.predict(image_case, ('GC', 'GA')).mean, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(fork_stage(restored, self.fine, stage='fine_only', steps=1).predict(self.unseen, GENES).mean).all())

    def test_shared_algebraic_embedding_all_H_without_transform_refitting(self):
        base = self.base
        before_id = base.model_id
        shared = embed_shared(base, diagnostic_cases=(self.a, self.c, self.unseen))
        self.assertLessEqual(shared.report['embedding']['max_abs_log_mean_error'], 1e-12)
        self.assertLessEqual(shared.report['embedding']['max_abs_log_split_error'], 1e-12)
        self.assertEqual(shared.report['new_optimizer_updates'], 0)
        self.assertEqual(shared.image_fit_case_ids, ('A', 'C'))
        self.assertEqual(shared.fit_case_ids, ('A',))
        self.assertEqual(base.model_id, before_id)
        for image_case in (self.a, self.c, self.unseen):
            old, new = base.infer(image_case), shared.infer(image_case)
            torch.testing.assert_close(new.node_log_mean, old.node_log_mean, atol=1e-12, rtol=0)
            torch.testing.assert_close(new.log_child_probability, old.log_child_probability, atol=1e-12, rtol=0)
        width = base.options.hidden_width
        for band in range(2):
            rows = slice(band*width, (band+1)*width)
            torch.testing.assert_close(shared.shared_hidden[0].weight[rows], base.bands[band].program[0].weight, atol=0, rtol=0)
            torch.testing.assert_close(shared.bands[band].program.weight[:, rows], base.bands[band].program[2].weight, atol=0, rtol=0)
            other = slice((1-band)*width, (2-band)*width)
            torch.testing.assert_close(shared.bands[band].program.weight[:, other],
                                       torch.zeros_like(shared.bands[band].program.weight[:, other]), atol=0, rtol=0)

    def test_four_fresh_branches_actual_RNA_ancestry_base_immutable_and_persistence(self):
        base = self.base
        before_parameters, before_id = parameter_sha256(base), base.model_id
        for sharing in ('isolated', 'shared'):
            for stage, pairs in (('fine_only', self.fine), ('coarse', self.coarse)):
                model = fork_stage(base, pairs, sharing=sharing, stage=stage, steps=2)
                self.assertEqual(model.report['common_fine_checkpoint_parameter_sha256'], before_parameters)
                self.assertTrue(model.report['optimizer_reset'])
                self.assertEqual(model.report['first_stage']['steps'], 3)
                self.assertEqual(model.report['second_stage']['steps'], 2)
                self.assertEqual(model.report['training']['steps'], 2)
                self.assertEqual(model.report['ancestry_optimizer_updates'], 5)
                self.assertEqual(model.options.weight_decay, 0.)
                self.assertEqual(model.offset_fit_case_ids, ('A',))
                self.assertEqual(model.image_fit_case_ids, ('A', 'C'))
                self.assertEqual(model.fit_case_ids, ('A',) if stage == 'fine_only' else ('A', 'C'))
                self.assertTrue(all(item['exact_equal'] for item in model.report['inactive_band_parameter_preservation'].values()))
                self.assertEqual(model.report['fixed_transforms_sha256'], base.report['fixed_transforms_sha256'])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)/'branch.npz'
                    digest = model.save(path)
                    loaded = StagedProjectiveField.load(path, expected_sha256=digest)
                    torch.testing.assert_close(loaded.predict(self.unseen, GENES).mean,
                                               model.predict(self.unseen, GENES).mean, atol=0, rtol=0)
        self.assertEqual(parameter_sha256(base), before_parameters)
        self.assertEqual(base.model_id, before_id)
        altered = self.fine[0][1].counts.clone()
        altered[0, 0] += 1
        with self.assertRaises(ValueError):
            fork_stage(base, ((self.a, replace(self.fine[0][1], counts=altered)),), stage='fine_only', steps=1)
        with self.assertRaises(ValueError):
            fork_stage(base, self.fine, stage='coarse', steps=1)
        with self.assertRaises(ValueError):
            initialize_fine(self.fine, image_cases=(self.a,), options=replace(self.options, weight_decay=.01), fine_steps=1)

    def test_zero_decay_gradient_crossover_and_global_isolated_protection(self):
        base = self.base
        isolated = fork_stage(base, self.coarse, sharing='isolated', steps=2, stage='coarse')
        old = base.infer(self.unseen)
        torch.testing.assert_close(isolated.infer(self.unseen).log_child_probability[2:],
                                   old.log_child_probability[2:], atol=0, rtol=0)
        shared_one = fork_stage(base, self.coarse, sharing='shared', steps=1, stage='coarse')
        shared_two = fork_stage(base, self.coarse, sharing='shared', steps=2, stage='coarse')
        width = base.options.hidden_width
        # Initially the active coarse head has zero off-block weights, so the
        # first fresh zero-decay step cannot move the fine hidden block.
        torch.testing.assert_close(shared_one.shared_hidden[0].weight[width:],
                                   base.bands[1].program[0].weight, atol=0, rtol=0)
        torch.testing.assert_close(shared_one.shared_hidden[0].bias[width:],
                                   base.bands[1].program[0].bias, atol=0, rtol=0)
        self.assertGreater(float(shared_one.bands[0].program.weight[:, width:].detach().abs().max()), 1e-10)
        # Learned off-block coarse weights create a genuine gradient into the
        # fine hidden block on the second step, with no weight-decay movement.
        self.assertGreater(float((shared_two.shared_hidden[0].weight[width:]-base.bands[1].program[0].weight).detach().abs().max()), 1e-10)
        self.assertGreater(float((shared_two.infer(self.unseen).log_child_probability[2:]-old.log_child_probability[2:]).abs().max()), 1e-10)
        for name, tensor in base.bands[1].state_dict().items():
            torch.testing.assert_close(isolated.bands[1].state_dict()[name], tensor, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
