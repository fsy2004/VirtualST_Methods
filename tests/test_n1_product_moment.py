import unittest
import torch
from src.n1_product_moment import product_moment_loss


class ProductMomentTests(unittest.TestCase):
    def test_independent_mean_product_target_and_convexity(self):
        # Means [1,2;3,6] give EA=EB=6 for independent Poisson OR NB.
        # Check expected-risk derivative, not sampled data or NB likelihood.
        d=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        risk=6*torch.exp(-d/2)+6*torch.exp(d/2)
        score=torch.autograd.grad(risk,d,create_graph=True)[0]
        self.assertEqual(float(score.detach()),0.)
        self.assertEqual(float(torch.autograd.grad(score,d)[0]),3.)

    def test_observed_zeros_gradcheck_and_no_normalization(self):
        counts=torch.tensor([[[3,2],[1,4]],[[0,0],[4,2]]])
        d=torch.tensor([.2,.3],dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x:product_moment_loss(x,counts)['loss_per_quad'],(d,)))
        r=product_moment_loss(d,counts)
        self.assertEqual(r['both_products_zero'].tolist(),[False,True])
        self.assertAlmostEqual(float(r['loss_per_quad'][0].detach()),12*torch.exp(torch.tensor(-.1)).item()+2*torch.exp(torch.tensor(.1)).item(),places=5)

    def test_correlated_cells_change_target(self):
        # Same means but Cov(a,d)=2 and Cov(b,c)=0 changes EA/EB.
        target=torch.log(torch.tensor(8./6.,dtype=torch.float64))
        self.assertGreater(float(target),0.)
        self.assertAlmostEqual(float(-4*torch.exp(-target/2)+3*torch.exp(target/2)),0.,places=12)

    def test_reject_normalized_counts_and_overflow(self):
        with self.assertRaises(ValueError):
            product_moment_loss(torch.tensor([0.]),torch.tensor([[[1.2,2],[3,4]]]))
        with self.assertRaises(ValueError):
            product_moment_loss(torch.tensor([10000.]),torch.ones(1,2,2))


if __name__=='__main__':unittest.main()
