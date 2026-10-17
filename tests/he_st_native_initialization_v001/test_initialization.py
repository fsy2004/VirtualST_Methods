"""Literal head tensors only: no encoder, optimizer, learning or biological input."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from virtualst.he_st_native_initialization_v001 import initialize_fit_means


def learner(arm='profile',G=4,K=3):
    p=lambda shape:torch.nn.Parameter(torch.full(shape,.12,dtype=torch.float64))
    head=(SimpleNamespace(alpha=p((3,)),W=p((3,K)),eta=p((K,G))) if arm=='profile'
          else SimpleNamespace(D=p((3,G))))
    return SimpleNamespace(arm=arm,gene_ids=tuple('g'+str(i) for i in range(G)),head=head)


class InitializationChecks(unittest.TestCase):
    def test_common_constant_mean_and_unequal_profiles(self):
        means=np.array([0.,2.,.5,9.],dtype=np.float64)
        a,b=learner(),learner('mil')
        initialize_fit_means(a,means);initialize_fit_means(b,means)
        h=torch.tensor([[.2,-.5,1.],[2.,.7,1.],[-1.,3.,1.]],dtype=torch.float64)
        B=a.head.eta.softmax(1)
        mu=(h@a.head.alpha).exp()[:,None]*(h@a.head.W).softmax(1)@B
        other=(h@b.head.D).exp()
        torch.testing.assert_close(mu,other,atol=1e-13,rtol=1e-13)
        np.testing.assert_allclose(other.detach().numpy(),np.tile(means+.01,(3,1)),atol=1e-13,rtol=1e-13)
        self.assertGreater(float((B[0]-B[1]).abs().max().detach()),0.)
        self.assertTrue(bool((B>0).all()))
        torch.testing.assert_close(B.sum(1),torch.ones(3,dtype=torch.float64))

    def test_rng_and_seed_determinism(self):
        state=np.random.get_state();torchstate=torch.random.get_rng_state().clone()
        a,b=learner(),learner()
        values=np.array([1.,3.,0.,2.])
        initialize_fit_means(a,values,seed=19);initialize_fit_means(b,values,seed=19)
        torch.testing.assert_close(a.head.eta,b.head.eta,atol=0,rtol=0)
        self.assertTrue(torch.equal(torchstate,torch.random.get_rng_state()))
        current=np.random.get_state()
        self.assertEqual(state[0],current[0]);np.testing.assert_array_equal(state[1],current[1]);self.assertEqual(state[2:],current[2:])

    def test_bad_late_tensor_is_atomic(self):
        a=learner();old=a.head.alpha.detach().clone();a.head.eta=torch.nn.Parameter(a.head.eta.detach().float())
        with self.assertRaises(ValueError):initialize_fit_means(a,np.ones(4,dtype=np.float64))
        torch.testing.assert_close(old,a.head.alpha,atol=0,rtol=0)

    def test_existing_gradient_rejected_before_mutation(self):
        a=learner('mil');old=a.head.D.detach().clone();a.head.D.grad=torch.ones_like(a.head.D)
        with self.assertRaises(ValueError):initialize_fit_means(a,np.ones(4,dtype=np.float64))
        torch.testing.assert_close(old,a.head.D,atol=0,rtol=0)

    def test_invalid_mean_and_options(self):
        a=learner()
        for values in (np.ones(4,dtype=np.float32),np.array([0.,-1.,2.,3.]),np.array([0.,np.nan,2.,3.])):
            with self.assertRaises(ValueError):initialize_fit_means(a,values)
        for options in ({'epsilon':0.},{'seed':True},{'profile_perturbation':1.}):
            with self.assertRaises(ValueError):initialize_fit_means(a,np.ones(4,dtype=np.float64),**options)

    def test_single_gene_single_profile_limit(self):
        a=learner(G=1,K=1);initialize_fit_means(a,np.zeros(1,dtype=np.float64))
        h=torch.tensor([[.4,.2,1.]],dtype=torch.float64)
        mu=(h@a.head.alpha).exp()[:,None]*(h@a.head.W).softmax(1)@a.head.eta.softmax(1)
        torch.testing.assert_close(mu,torch.tensor([[.01]],dtype=torch.float64),atol=1e-15,rtol=1e-15)


if __name__=='__main__':unittest.main()
