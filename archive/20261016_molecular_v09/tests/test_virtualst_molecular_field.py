"""Constructed complete-field/cross-fit checks; no scientific data intake."""
from dataclasses import replace
from pathlib import Path
import math
import tempfile
import unittest

import torch

from virtualst.molecular_field import (
    MolecularField, MolecularFieldOptions, image_region_tree, make_soft_targets)
from virtualst.observation import ImageCase, CountObservation
from virtualst.molecular_circuit import CircuitState, conditional_mean, mean as circuit_mean


def pair(name, group, features, counts, mask=None):
    features = torch.tensor(features, dtype=torch.float64)
    n = len(features)
    image = ImageCase(name, group, tuple(f'{name}:{i}' for i in range(n)), features,
        torch.tensor([[i, i+1] for i in range(n-1)], dtype=torch.long).reshape(-1, 2),
        'constructed native assay', 'constructed native supports', 'constructed image producer')
    y = torch.tensor(counts, dtype=torch.float64)
    observed = torch.ones_like(y, dtype=torch.bool) if mask is None else torch.tensor(mask)
    y[~observed] = float('nan')
    observation = CountObservation(image.support_ids, ('GA', 'GB', 'GC'), y, observed,
                                  image.assay, image.support, 'constructed raw counts')
    return image, observation


def examples():
    return (
        pair('A1','A',[[-1,0],[0,1],[1,0]],[[0,4,1],[2,2,2],[5,0,3]]),
        pair('B1','B',[[-1,1],[1,2]],[[0,3,2],[4,1,4]],
             [[True,True,False],[True,True,True]]))


class MolecularFieldChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.options = MolecularFieldOptions(states=2, hidden_width=4,
            fourier_width=3, teacher_steps=2, student_steps=2, seed=20261016)
        cls.pairs = examples()
        cls.model = MolecularField.fit(cls.pairs, options=cls.options, teaching=True)

    def test_complete_out_of_source_fitting_and_image_only_ordered_queries(self):
        model = self.model
        self.assertEqual(model.fit_groups, ('A','B'))
        self.assertTrue(model.report['teaching'])
        for fold in model.report['teacher_folds']:
            self.assertNotIn(fold['excluded_source'], fold['teacher_fit_groups'])
            self.assertEqual(fold['training']['steps'], 2)
        image, observation = self.pairs[0]
        state = model.infer(image)  # No observation supplied here or at query.
        all_genes = model.query(state, observation.gene_ids)
        subset = model.query(state, ('GC','GA'))
        torch.testing.assert_close(subset.mean, all_genes.mean[:,[2,0]], atol=0, rtol=0)
        self.assertEqual(subset.support_ids, image.support_ids)
        self.assertTrue(torch.isfinite(subset.mean).all())
        self.assertEqual(model.report['training']['steps'], 2)

    def test_complement_excludes_query_values_and_soft_targets_keep_missing_nan(self):
        teacher = MolecularField._initialized((self.pairs[0],), self.options)
        teacher._optimize((self.pairs[0],), steps=2, joint_only=True)
        teacher._seal({'kind':'constructed teacher'})
        image, observation = self.pairs[1]
        target = make_soft_targets(teacher, image, observation,
            raw_fraction=.5, blocks=2, seed=self.options.seed)
        changed = observation.counts.clone()
        changed[:,0] += 7
        altered = replace(observation, counts=changed)
        second = make_soft_targets(teacher, image, altered,
            raw_fraction=.5, blocks=2, seed=self.options.seed)
        # The conditional teacher for GA cannot see GA at any spot. The only
        # resulting GA target change is its declared .5 raw-count anchor.
        torch.testing.assert_close(second.values[:,0]-target.values[:,0],
                                  torch.full((2,),3.5,dtype=torch.float64), atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.isnan(target.values[~observation.observed]).all())
        self.assertFalse(target.values.requires_grad)
        self.assertNotIn(image.source_group, target.teacher_fit_groups)
        with self.assertRaises(ValueError):
            make_soft_targets(teacher, *self.pairs[0], raw_fraction=.5)

    def test_raw_anchor_one_is_exact_same_capacity_raw_target_control(self):
        options = replace(self.options, raw_fraction=1)
        taught = MolecularField.fit(self.pairs, options=options, teaching=True)
        raw = MolecularField.fit(self.pairs, options=options, teaching=False)
        for name, value in taught.state_dict().items():
            torch.testing.assert_close(value, raw.state_dict()[name], atol=0, rtol=0)

    def test_tree_native_support_coverage_and_singleton(self):
        image = self.pairs[0][0]
        tree = image_region_tree(image)
        self.assertEqual(len(tree.parent), 2*len(image.support_ids)-1)
        self.assertEqual(sorted(len(tree.members[i]) for i in tree.leaf_nodes), [1,1,1])
        for child in range(1,len(tree.parent)):
            self.assertLess(int(tree.parent[child]), child)
            self.assertTrue(set(tree.members[child]) <= set(tree.members[int(tree.parent[child])]))
        single = replace(image, support_ids=('one',), features=image.features[:1],
                         edges=torch.empty((0,2),dtype=torch.long))
        self.assertEqual(image_region_tree(single).leaf_nodes.tolist(), [0])
        self.assertEqual(image_region_tree(single).parent.tolist(), [-1])

    def test_tiny_state_mass_retains_finite_mean_and_gradients(self):
        logits = torch.tensor([0.,-1000.], dtype=torch.float64, requires_grad=True)
        rates = torch.tensor([[[-700.],[700.]]], dtype=torch.float64, requires_grad=True)
        state = CircuitState(logits.log_softmax(0),
            torch.empty((0,2,2),dtype=torch.float64), rates,
            torch.tensor([-1]), torch.tensor([0]))
        log_mean, value = MolecularField._mean(state)
        # exp(-1000) underflows, but its product with exp(700) is exp(-300).
        reference = torch.tensor([[math.exp(-700)+math.exp(-300)]],
                                 dtype=torch.float64)
        torch.testing.assert_close(value, reference, atol=0, rtol=1e-12)
        gradients = torch.autograd.grad((value-2*log_mean).sum(), (logits,rates))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        torch.testing.assert_close(circuit_mean(state), reference, atol=0, rtol=1e-12)
        missing = torch.zeros((1,1),dtype=torch.bool)
        expectation = conditional_mean(state, torch.full((1,1),float('nan'),dtype=torch.float64),
                                       missing, ~missing)
        torch.testing.assert_close(expectation, reference, atol=0, rtol=1e-12)

    def test_no_pickle_roundtrip_identity_and_contract_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'field.npz'
            digest = self.model.save(path)
            restored = MolecularField.load(path, expected_sha256=digest)
            self.assertEqual(restored.model_id, self.model.model_id)
            self.assertEqual(restored.configuration(), self.model.configuration())
            image = self.pairs[1][0]
            torch.testing.assert_close(restored.predict(image, ('GB','GA')).mean,
                self.model.predict(image, ('GB','GA')).mean, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                MolecularField.load(path, expected_sha256='0'*64)
            with self.assertRaises(ValueError):
                restored.predict(image, ('new_gene',))
            with self.assertRaises(ValueError):
                restored.predict(replace(image, feature_source='other'), ('GA',))
            restored.state_offsets.data.add_(.1)
            with self.assertRaises(ValueError):
                restored.infer(image)
        with self.assertRaises(ValueError):
            MolecularField.fit((self.pairs[0],), options=self.options, teaching=True)


if __name__ == '__main__':
    unittest.main()
