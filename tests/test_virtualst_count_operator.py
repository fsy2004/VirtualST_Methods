"""Necessary whole-estimator checks on constructed native-count cases only."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from virtualst.count_operator import OperatorOptions, SourceRegretCountOperator
from virtualst.observation import ImageCase, CountObservation


def pair(case, group, features, counts, mask=None):
    features = torch.tensor(features, dtype=torch.float64)
    n = len(features)
    image = ImageCase(case, group, tuple(f'{case}:{i}' for i in range(n)), features,
        torch.tensor([[i, i+1] for i in range(n-1)], dtype=torch.long).reshape(-1, 2),
        'constructed native counts', 'constructed supports', 'constructed full-image encoder')
    values = torch.tensor(counts, dtype=torch.float64)
    observed = torch.ones_like(values, dtype=torch.bool) if mask is None else torch.tensor(mask)
    values[~observed] = float('nan')
    return image, CountObservation(image.support_ids, ('G1', 'G2'), values, observed,
                                  image.assay, image.support, 'constructed training counts')


def training():
    return (
        pair('A1', 'A', [[-2, 1, 0], [-1, 2, 1], [1, 0, 2]], [[0, 2], [1, 3], [6, 0]]),
        pair('A2', 'A', [[-1, 0, 1], [2, 1, 2]], [[1, 3], [8, 0]]),
        pair('B1', 'B', [[-2, 2, 1], [0, 1, 3], [2, 0, 2]], [[0, 3], [3, 1], [7, 0]],
             [[True, True], [False, True], [True, True]]))


class CompleteOperatorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pairs = training()
        cls.options = OperatorOptions(radius=3, steps=4, temperature=.5,
            fourier_width=5, correction_steps=1, inner_steps=4)
        cls.model = SourceRegretCountOperator.fit(cls.pairs, options=cls.options)

    def test_training_mean_offset_with_missing_entries_and_source_weights(self):
        zero = SourceRegretCountOperator.fit(self.pairs,
            options=replace(self.options, steps=0))
        # Source A has two equal sections; B has five observed cells.
        # Mean is the per-gene minimizer of that declared observed-cell risk.
        num1 = .5 * ((7 / 6 + 9 / 4) / 2) + .5 * (7 / 5)
        den1 = .5 * ((3 / 6 + 2 / 4) / 2) + .5 * (2 / 5)
        num2 = .5 * ((5 / 6 + 3 / 4) / 2) + .5 * (4 / 5)
        den2 = .5 * ((3 / 6 + 2 / 4) / 2) + .5 * (3 / 5)
        torch.testing.assert_close(zero.intercept.exp(),
            torch.tensor([num1 / den1, num2 / den2], dtype=torch.float64))
        self.assertEqual(zero.fit_source_groups, ('A', 'B'))
        self.assertEqual(zero.dictionary.output_width, 1 + 3 * 3 + 5)
        self.assertEqual(len(zero.coefficients), 0)
        torch.testing.assert_close(zero.predict(self.pairs[0][0], ('G2',)).mean[:, 0],
                                  zero.intercept[1].exp().expand(3))

    def test_complete_fit_and_shared_query_match_dense_coefficient_prediction(self):
        model, image = self.model, self.pairs[0][0]
        state = model.infer(image)
        dense = model.intercept + model.dictionary(image) @ model.coefficient_matrix
        reordered = model.query(state, ('G2', 'G1'))
        torch.testing.assert_close(reordered.log_mean, dense[:, [1, 0]], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(model.query(state, ('G1',)).log_mean[:, 0], dense[:, 0])
        self.assertLessEqual(len(model.coefficients), self.options.steps)
        self.assertLess(float(torch.linalg.matrix_norm(model.coefficient_matrix, ord='nuc')),
                        self.options.radius + 1e-9)
        # Actual observed native excess risk, independently recomputed.
        excess = {}
        for img, obs in self.pairs:
            eta = model.predict(img, obs.gene_ids).log_mean
            base = model.intercept.expand_as(eta)[obs.observed]
            y = obs.counts[obs.observed]
            value = (eta[obs.observed].exp() - base.exp()
                     - y * (eta[obs.observed] - base)).mean()
            excess.setdefault(img.source_group, []).append(value)
        deltas = torch.stack([torch.stack(values).mean() for values in excess.values()])
        objective = self.options.temperature * (torch.logsumexp(deltas / self.options.temperature, 0)
                                                - torch.log(torch.tensor(2.0)))
        self.assertLess(float(objective), -1e-4)
        self.assertLessEqual(float(deltas.max()), self.options.temperature * torch.log(torch.tensor(2.0)) + 1e-8)

    def test_no_pickle_roundtrip_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'operator.npz'
            digest = self.model.save(path)
            restored = SourceRegretCountOperator.load(path, expected_sha256=digest)
            self.assertEqual(restored.model_id, self.model.model_id)
            self.assertEqual(restored.configuration(), self.model.configuration())
            image = self.pairs[2][0]
            torch.testing.assert_close(restored.predict(image, ('G2', 'G1')).log_mean,
                self.model.predict(image, ('G2', 'G1')).log_mean, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                SourceRegretCountOperator.load(path, expected_sha256='0' * 64)
            with self.assertRaises(FileExistsError):
                self.model.save(path)

    def test_panel_contract_and_changed_fitted_state_rejected(self):
        image = self.pairs[0][0]
        with self.assertRaises(ValueError):
            self.model.predict(image, ('G1', 'G1'))
        with self.assertRaises(ValueError):
            self.model.predict(image, ('new_gene',))
        with self.assertRaises(ValueError):
            self.model.predict(replace(image, feature_source='another encoder'), ('G1',))
        with self.assertRaises(ValueError):
            SourceRegretCountOperator.fit((self.pairs[0], self.pairs[0]), options=self.options)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'operator.npz'
            changed = SourceRegretCountOperator.load(path, expected_sha256=self.model.save(path))
            changed.intercept.add_(.1)
            with self.assertRaises(ValueError):
                changed.predict(image, ('G1',))


if __name__ == '__main__':
    unittest.main()
