import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from virtualst.models.v3_spatial_alloc import (
    EmpiricalBayesLogCPMCalibrator, PaperMISTBackbone, e3_krr_readout,
    paper_mist_loss, plain_multinomial_kl, v3_spatial_alloc_kl,
)


class SpatialAllocationTests(unittest.TestCase):
    def test_chain_rule_and_gradient(self):
        rng = torch.Generator().manual_seed(12)
        logits = torch.randn(19, 13, generator=rng, requires_grad=True)
        counts = torch.randint(0, 80, logits.shape, generator=rng).float()
        counts[::7] = 0
        counts[:, -1] = 0
        totals = counts.sum(0)
        joint = plain_multinomial_kl(logits, counts)
        factored = v3_spatial_alloc_kl(logits, counts, gene_weights=totals / totals.sum())
        torch.testing.assert_close(joint, factored, atol=1e-6, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(joint, logits)[0],
                                   torch.autograd.grad(factored, logits)[0], atol=1e-6, rtol=0)

    def test_reliability_weighted_objective(self):
        logits = torch.tensor([[2., 1.], [0., 1.], [1., -1.]], dtype=torch.float64)
        counts = torch.tensor([[10., 0.], [4., 1.], [2., 3.]], dtype=torch.float64)
        observed_gene = counts.sum(0)
        modeled_joint = logits.softmax(1) * counts.sum(1, keepdim=True)
        modeled_gene = modeled_joint.sum(0)
        q, pi = counts / observed_gene, modeled_joint / modeled_gene
        spatial = (torch.special.xlogy(q, q) - q * pi.log()).sum(0)
        weight = observed_gene / (observed_gene + 20)
        expected = spatial @ weight / weight.sum()
        expected += (observed_gene * (observed_gene / modeled_gene).log()).sum() / counts.sum()
        torch.testing.assert_close(v3_spatial_alloc_kl(logits, counts), expected)

    def test_zero_depth_has_no_value_or_gradient_effect(self):
        for loss in (plain_multinomial_kl, v3_spatial_alloc_kl):
            for counts in (torch.tensor([[0., 0.], [2., 1.], [1., 4.]]), torch.zeros(3, 2)):
                logits = torch.randn_like(counts, requires_grad=True)
                full = loss(logits, counts)
                grad, = torch.autograd.grad(full, logits)
                selected = counts.sum(1) > 0
                self.assertTrue(torch.isfinite(full) and torch.isfinite(grad).all())
                self.assertTrue(torch.equal(grad[~selected], torch.zeros_like(grad[~selected])))
                if selected.any():
                    sliced = loss(logits[selected], counts[selected])
                    torch.testing.assert_close(full, sliced)
                    torch.testing.assert_close(grad, torch.autograd.grad(sliced, logits)[0])
                else:
                    self.assertEqual(full.item(), 0.)

    def test_eb_exact_binomial_accuracy_and_monotonicity(self):
        first = np.array([0, 19, 19, 19, 19, 19, 19, 40, 40, 40])
        second = np.array([140, 140])
        eb = EmpiricalBayesLogCPMCalibrator({'fit-a': first, 'fit-b': second})
        duplicated = EmpiricalBayesLogCPMCalibrator({'fit-a': np.tile(first, 100), 'fit-b': second})
        np.testing.assert_array_equal(eb.depths, [19, 19, 19, 40, 40, 140, 140, 140, 140])
        np.testing.assert_array_equal(eb.depths, duplicated.depths)
        p = torch.tensor([0., 1e-5, .000234, .009123, .051234, .3921, .82, 1.], dtype=torch.float64)
        result = eb(p)
        expectation = np.mean([binom.pmf(np.arange(n + 1), n, p.numpy()[:, None])
                               @ np.log1p(1e4 * np.arange(n + 1) / n) for n in eb.depths], axis=0)
        np.testing.assert_allclose(result.numpy(), expectation, atol=4e-6, rtol=0)
        self.assertTrue((eb(torch.linspace(0, 1, 5001)).diff() > 0).all())
        self.assertTrue((result <= eb.raw_logcpm(p) + 1e-12).all())
        probability = p.repeat(2, 1)
        torch.testing.assert_close(eb(probability)[0], eb(probability[1:])[0])
        torch.testing.assert_close(eb(probability.flip(0)).flip(0), eb(probability))

    def test_paper_mist_gradients_and_coordinate_invariance(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)
        model = PaperMISTBackbone(12, 5).eval()
        x = torch.randn(17, 12, requires_grad=True)
        xy = torch.randn(17, 2)
        pred = model(x, xy)
        self.assertEqual(pred.shape, (17, 5))
        torch.testing.assert_close(model(x, xy[:, [1, 0]] + 3), pred)
        y = torch.randn_like(pred)
        y[:, -1] = 1
        paper_mist_loss(pred, y).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().max().item(), 0., name)
        self.assertGreater(x.grad.abs().max().item(), 0.)

    def test_shared_e3_closed_form(self):
        z = np.array([[2., 1.], [1., 3.]])
        k_ss = np.array([[1., .5], [.5, 1.]])
        k_su = np.array([[1.], [.5]])
        np.testing.assert_allclose(e3_krr_readout(z, k_ss, k_su), [[1.0666666667], [.8666666667]])


if __name__ == '__main__':
    unittest.main()
