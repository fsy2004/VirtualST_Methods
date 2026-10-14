"""Tiny constructed quadratic problems; no scientific arrays or fits."""
from dataclasses import replace
import math
import unittest

import numpy as np
import torch

from src.virtualst.observation import ImageCase, CountObservation
from src.virtualst.score_residual_prior import fit_score_residual_prior


torch.set_num_threads(1)
DTYPE = torch.float64


def case(name, source, phi, counts, means, mask=None):
    phi = torch.tensor(phi, dtype=DTYPE)
    counts = torch.tensor(counts, dtype=DTYPE)
    means = torch.tensor(means, dtype=DTYPE)
    n, g = counts.shape
    ids = tuple(name + '_' + str(i) for i in range(n))
    image = ImageCase(name, source, ids, torch.zeros((n, 1), dtype=DTYPE),
                      torch.empty((0, 2), dtype=torch.long), 'constructed', 'native', 'constructed H&E')
    observed = torch.isfinite(counts) if mask is None else torch.tensor(mask, dtype=torch.bool)
    obs = CountObservation(ids, tuple('G'+str(i) for i in range(g)), counts, observed,
                           image.assay, image.support, 'constructed counts:'+name)
    return image, obs, phi, means.log()


def examples():
    return [case('a', 'sourceA', [[1., .2], [-.3, .8]],
                 [[0., 2., float('nan')], [3., 1., 0.]], [[.7, 1.5, .9], [1.2, .8, 2.]]),
            case('b', 'sourceB', [[.7, -.4], [1.2, .6], [-.2, .3]],
                 [[2., 0., 4.], [1., 3., 0.], [0., 1., 2.]],
                 [[1.4, .5, 2.], [.8, 1.1, .6], [.9, 1.2, 1.5]])]


def weights(cases):
    sources = {c[0].source_group for c in cases}
    return {c[0].case_id: 1 / (len(sources) * sum(x[0].source_group == c[0].source_group for x in cases)
                              * int(c[1].observed.sum())) for c in cases}


def dense_qr_reference(cases, initial, ridge):
    """Explicit observed-cell design + augmented QR/SVD least squares, no Kronecker/statistic accumulation."""
    v = initial.numpy()
    p, k = cases[0][2].shape[1], v.shape[1]
    w = weights(cases)
    design, target = [], []
    for image, obs, phi, eta0 in cases:
        for i, g in obs.observed.nonzero().tolist():
            mu = math.exp(float(eta0[i, g]))
            scale = math.sqrt(w[image.case_id] * mu)
            design.append([scale * float(phi[i, j]) * float(v[g, h]) for h in range(k) for j in range(p)])
            target.append(scale * (float(obs.counts[i, g])-mu) / mu)
    x = np.vstack((np.array(design), math.sqrt(ridge)*np.eye(p*k)))
    y = np.concatenate((target, np.zeros(p*k)))
    u = np.linalg.lstsq(x, y, rcond=None)[0].reshape((p, k), order='F')
    new_v = []
    for g in range(len(v)):
        design, target = [], []
        for image, obs, phi, eta0 in cases:
            for i in range(len(phi)):
                if not obs.observed[i, g]:
                    continue
                mu = math.exp(float(eta0[i, g]))
                scale = math.sqrt(w[image.case_id] * mu)
                design.append(scale * (phi[i].numpy() @ u))
                target.append(scale * (float(obs.counts[i, g])-mu) / mu)
        x = np.vstack((np.array(design), math.sqrt(ridge)*np.eye(k)))
        y = np.concatenate((target, np.zeros(k)))
        new_v.append(np.linalg.lstsq(x, y, rcond=None)[0])
    return u, np.array(new_v)


def direct_objective(cases, u, v, ridge):
    value = ridge * (float((u*u).sum()) + float((v*v).sum())) / 2
    w = weights(cases)
    for image, obs, phi, eta0 in cases:
        correction = phi @ u @ v.T
        for i, g in obs.observed.nonzero().tolist():
            mu = math.exp(float(eta0[i, g]))
            t = float(correction[i, g])
            value += w[image.case_id] * (.5*mu*t*t - (float(obs.counts[i, g])-mu)*t)
    return value


class ScoreResidualPriorChecks(unittest.TestCase):
    def initial(self):
        return torch.tensor([[.4, -.2], [.3, .5], [-.6, .1]], dtype=DTYPE)

    def test_one_alternation_matches_independent_dense_qr_and_column_order(self):
        training = examples()
        initial = self.initial()
        before = initial.clone()
        base_before = [c[3].clone() for c in training]
        expected_u, expected_v = dense_qr_reference(training, initial, .3)
        result = fit_score_residual_prior(training, initial, rank=2, steps=1, ridge=.3, base_id='frozen-base')
        np.testing.assert_allclose(result.image_factor.numpy(), expected_u, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(result.gene_loadings.numpy(), expected_v, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(result.predict(training[0][2]),
                                   training[0][2] @ result.image_factor @ result.gene_loadings.T)
        torch.testing.assert_close(initial, before, atol=0, rtol=0)
        for old, item in zip(base_before, training):
            torch.testing.assert_close(old, item[3], atol=0, rtol=0)
        self.assertFalse(result.image_factor.requires_grad)

    def test_fixed_block_history_decreases_and_matches_direct_quadratic(self):
        training = examples()
        result = fit_score_residual_prior(training, self.initial(), rank=2, steps=3, ridge=.3, base_id='base-sha')
        self.assertEqual([(x['step'], x['block']) for x in result.history],
                         [(0, 'initial'), (1, 'image'), (1, 'gene'), (2, 'image'), (2, 'gene'), (3, 'image'), (3, 'gene')])
        values = [x['objective'] for x in result.history]
        self.assertTrue(all(b <= a+1e-12 for a, b in zip(values, values[1:])))
        self.assertAlmostEqual(values[0], .3*float((self.initial()**2).sum())/2, places=13)
        self.assertAlmostEqual(values[-1], direct_objective(training, result.image_factor, result.gene_loadings, .3), places=12)
        self.assertEqual(result.fit_groups, ('sourceA', 'sourceB'))
        self.assertEqual(result.fit_case_ids, ('a', 'b'))
        self.assertEqual(result.base_id, 'base-sha')
        self.assertEqual(result.gene_ids, ('G0', 'G1', 'G2'))
        self.assertEqual(result.steps, 3)
        self.assertEqual(result.ridge, .3)

    def test_missing_nan_ignored_and_observed_zero_is_real_supervision(self):
        initial = torch.ones((1, 1), dtype=DTYPE)
        full = case('a', 'A', [[1.], [1.]], [[0.], [2.]], [[1.], [1.]])
        missing = case('a', 'A', [[1.], [1.]], [[float('nan')], [2.]], [[1.], [1.]])
        zero_fit = fit_score_residual_prior([full], initial, rank=1, steps=1, ridge=1., base_id='base')
        missing_fit = fit_score_residual_prior([missing], initial, rank=1, steps=1, ridge=1., base_id='base')
        self.assertEqual(float(zero_fit.predict(full[2])[0, 0]), 0.)
        self.assertAlmostEqual(float(missing_fit.predict(missing[2])[0, 0]), .2)
        different_placeholder = replace(missing[1], counts=torch.tensor([[999.], [2.]], dtype=DTYPE))
        other = fit_score_residual_prior([(missing[0], different_placeholder, missing[2], missing[3])],
                                         initial, rank=1, steps=1, ridge=1., base_id='base')
        torch.testing.assert_close(other.gene_loadings, missing_fit.gene_loadings)
        self.assertEqual(missing_fit.section_weights[0]['observed_cells'], 1)

    def test_source_section_and_observed_cell_weighting_has_analytic_answer(self):
        training = [case('a1', 'A', [[1.], [1.]], [[0.], [2.]], [[1.], [1.]]),
                    case('a2', 'A', [[1.], [1.]], [[4.], [4.]], [[1.], [1.]]),
                    case('b1', 'B', [[1.]], [[6.]], [[1.]])]
        initial = torch.ones((1, 1), dtype=DTYPE)
        result = fit_score_residual_prior(training, initial, rank=1, steps=1, ridge=1., base_id='base')
        # Source A's score mean=(0+3)/2, source B's=5; balanced score=13/4, curvature=1.
        self.assertAlmostEqual(float(result.image_factor[0, 0]), 13/8)
        self.assertAlmostEqual(float(result.gene_loadings[0, 0]), 338/233)
        self.assertEqual([x['section_mass'] for x in result.section_weights], [.25, .25, .5])
        replicated = case('a1', 'A', [[1.]]*4, [[0.], [2.], [0.], [2.]], [[1.]]*4)
        other = fit_score_residual_prior([replicated, *training[1:]], initial, rank=1, steps=1, ridge=1., base_id='base')
        torch.testing.assert_close(other.image_factor, result.image_factor, atol=0, rtol=0)
        torch.testing.assert_close(other.gene_loadings, result.gene_loadings, atol=0, rtol=0)

    def test_metadata_dimension_and_finite_failures_are_explicit(self):
        training = examples()
        for options in ({'rank': 0}, {'rank': 1}, {'steps': 0}, {'steps': True},
                        {'ridge': 0.}, {'ridge': -1.}, {'ridge': float('inf')}, {'ridge': float('nan')},
                        {'base_id': ''}):
            args = dict(rank=2, steps=1, ridge=.3, base_id='base')
            args.update(options)
            with self.subTest(options=options), self.assertRaises((ValueError, FloatingPointError)):
                fit_score_residual_prior(training, self.initial(), **args)
        invalid = [training[0], training[0]]
        with self.assertRaises(ValueError):
            fit_score_residual_prior(invalid, self.initial(), rank=2, ridge=.3, base_id='base')
        mismatched = replace(training[1][1], gene_ids=('G1', 'G0', 'G2'))
        with self.assertRaises(ValueError):
            fit_score_residual_prior([training[0], (training[1][0], mismatched, *training[1][2:])],
                                     self.initial(), rank=2, ridge=.3, base_id='base')
        for field in ('assay', 'support'):
            changed_image = replace(training[1][0], **{field: 'other'})
            changed_obs = replace(training[1][1], **{field: 'other'})
            with self.subTest(field=field), self.assertRaises(ValueError):
                fit_score_residual_prior([training[0], (changed_image, changed_obs, *training[1][2:])],
                                         self.initial(), rank=2, ridge=.3, base_id='base')
        bad_phi = training[0][2].clone(); bad_phi[0, 0] = float('nan')
        huge_eta = training[0][3].clone(); huge_eta[0, 0] = 1000.
        for phi, eta in ((bad_phi, training[0][3]), (training[0][2], huge_eta)):
            with self.subTest(), self.assertRaises((ValueError, FloatingPointError)):
                fit_score_residual_prior([(training[0][0], training[0][1], phi, eta)],
                                         self.initial(), rank=2, ridge=.3, base_id='base')
        with self.assertRaises(ValueError):
            fit_score_residual_prior(training, torch.zeros_like(self.initial()), rank=2, ridge=.3, base_id='base')
        result = fit_score_residual_prior(training, self.initial(), rank=2, steps=1, ridge=.3, base_id='base')
        with self.assertRaises(ValueError):
            result.predict(torch.ones((1, 3), dtype=DTYPE))


if __name__ == '__main__':
    unittest.main()
