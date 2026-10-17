"""Tiny deterministic formula/gradient checks, no scientific data or fitting."""
import math
import unittest

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.joint import (DiagonalPosterior, expected_intensity,
    gaussian_kl, jensen_elbo_bound, prior_covariance)


def case(*, y=None, identity=False):
    if y is None:
        y = torch.tensor([[0., 3.], [1., float('nan')]], dtype=torch.float64)
    return AtomicCase('joint_case', 'patient_A', torch.tensor([[.1], [.2]], dtype=torch.float64),
        torch.tensor([0, 1] if identity else [0, 0, 1]), torch.tensor([0, 1] if identity else [0, 1, 1]),
        torch.tensor([1., 1.] if identity else [.4, .6, 1.], dtype=torch.float64),
        2, y, torch.isfinite(y), support_ids=('s0', 's1'))


def fields():
    return torch.tensor([[.8, 1.5], [2., .7]], dtype=torch.float64), \
        torch.tensor([[[.2], [.4]], [[.7], [-.1]]], dtype=torch.float64)


def quadrature_elbo(c, m, L, a, t):
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    result = 0.
    for node, weight in zip(nodes, weights):
        z = a+math.sqrt(2.)*torch.exp(t)*float(node)
        intensity = m*torch.exp((L*z).sum(-1)-.5*L.square().sum(-1))
        rate = c.aggregate(intensity)
        mask = c.observed; y = c.targets[mask]
        result += float(weight/math.sqrt(math.pi))*float((y*torch.log(rate[mask])-rate[mask]-torch.lgamma(y+1)).sum())
    return result-float(gaussian_kl(a, t))


class JointChecks(unittest.TestCase):
    def test_mean_normalization_and_covariance(self):
        c = case(); m, L = fields(); zero = torch.zeros(1, dtype=torch.float64)
        torch.testing.assert_close(expected_intensity(m, L, zero, zero), m, rtol=0, atol=0)
        covariance = prior_covariance(c, m, L)
        W = np.array([[.4, .6], [0., 1.]])
        expected = np.diag(c.aggregate(m).numpy().reshape(-1))
        for i in range(2):
            for g in range(2):
                for k in range(2):
                    for h in range(2):
                        for j in range(2):
                            for l in range(2):
                                expected[i*2+g, k*2+h] += W[i,j]*W[k,l]*float(m[j,g]*m[l,h])*math.expm1(float(L[j,g]@L[l,h]))
        np.testing.assert_allclose(covariance.numpy(), expected, rtol=1e-13, atol=1e-13)
        with self.assertRaises(ValueError):
            prior_covariance(c, m, L, max_entries=1)

    def test_l_zero_reduces_poisson_and_kl_once(self):
        c = case(); m, L = fields(); L.zero_()
        a = torch.tensor([.2], dtype=torch.float64); t = torch.tensor([-.3], dtype=torch.float64)
        rate = c.aggregate(m); y = c.targets[c.observed]
        expected = (y*rate[c.observed].log()-rate[c.observed]-torch.lgamma(y+1)).sum()-gaussian_kl(a,t)
        torch.testing.assert_close(jensen_elbo_bound(c,m,L,a,t,gene_chunk=1), expected, atol=1e-13,rtol=1e-13)

    def test_literal_analytic_gradients_and_finite_difference(self):
        c = case(); m, L = fields()
        h = m.log().requires_grad_(); load = L.clone().requires_grad_()
        a = torch.tensor([.1],dtype=torch.float64,requires_grad=True)
        t = torch.tensor([-.2],dtype=torch.float64,requires_grad=True)
        bound = jensen_elbo_bound(c,h.exp(),load,a,t,gene_chunk=1)
        actual = torch.autograd.grad(bound,(h,load,a,t))
        v = (h+(load*a).sum(-1)-.5*load.square().sum(-1)).detach().numpy()
        e = np.exp(v+.5*(load.square()*torch.exp(2*t)).sum(-1).detach().numpy())
        R = np.zeros_like(e); C = np.zeros_like(e)
        for i in range(c.n_supports):
            edges = torch.nonzero(c.row == i).flatten().tolist()
            for g in range(2):
                if not c.observed[i,g]: continue
                terms = np.array([float(c.weight[k])*math.exp(v[int(c.col[k]),g]) for k in edges])
                rho = terms/terms.sum()
                for k, r in zip(edges,rho):
                    j = int(c.col[k]); R[j,g] += float(c.targets[i,g])*r; C[j,g] += float(c.weight[k])
        Q=C*e; ln=load.detach().numpy(); an=a.detach().numpy(); s2=np.exp(2*t.detach().numpy())
        expected=(R-Q, R[...,None]*(an-ln)-Q[...,None]*(an+ln*(s2-1)),
            ((R-Q)[...,None]*ln).sum((0,1))-an,
            1-s2-s2*(Q[...,None]*ln**2).sum((0,1)))
        for left,right in zip(actual,expected): np.testing.assert_allclose(left.numpy(),right,atol=1e-12,rtol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(lambda hh,ll,aa,tt: jensen_elbo_bound(c,hh.exp(),ll,aa,tt),
            (h,load,a,t),eps=1e-6,atol=2e-5,rtol=2e-4))

    def test_jensen_gap_direction_and_exact_special_cases(self):
        m,L=fields(); a=torch.tensor([.15],dtype=torch.float64); t=torch.tensor([-.2],dtype=torch.float64)
        c=case(y=torch.tensor([[2.,3.],[1.,0.]],dtype=torch.float64))
        bound=float(jensen_elbo_bound(c,m,L,a,t)); exact=quadrature_elbo(c,m,L,a,t)
        self.assertGreater(exact-bound,1e-3)
        single=case(y=c.targets,identity=True)
        self.assertAlmostEqual(float(jensen_elbo_bound(single,m,L,a,t)),quadrature_elbo(single,m,L,a,t),places=11)
        common=L.clone();common[1]=common[0]
        self.assertAlmostEqual(float(jensen_elbo_bound(c,m,common,a,t)),quadrature_elbo(c,m,common,a,t),places=11)
        zeros=case(y=torch.zeros((2,2),dtype=torch.float64))
        self.assertAlmostEqual(float(jensen_elbo_bound(zeros,m,L,a,t)),quadrature_elbo(zeros,m,L,a,t),places=11)

    def test_zero_stationarity_and_nonzero_start(self):
        c=case();m,L=fields()
        zero=L.zeros_like() if hasattr(L,'zeros_like') else torch.zeros_like(L)
        for loading, should_start in ((zero,False),(L,True)):
            loading=loading.clone().requires_grad_();a=torch.zeros(1,dtype=torch.float64,requires_grad=True)
            t=torch.zeros(1,dtype=torch.float64,requires_grad=True)
            grad=torch.autograd.grad(jensen_elbo_bound(c,m,loading,a,t),(loading,a,t))
            norm=sum(float(value.abs().sum()) for value in grad)
            self.assertGreater(norm,0) if should_start else self.assertEqual(norm,0.)

    def test_missing_mask_and_finite_domain(self):
        c=case(y=torch.full((2,2),float('nan'),dtype=torch.float64));m,L=fields()
        a=torch.tensor([.2],dtype=torch.float64);t=torch.tensor([-.3],dtype=torch.float64)
        self.assertEqual(float(jensen_elbo_bound(c,m,L,a,t)),float(-gaussian_kl(a,t)))
        with self.assertRaises(ValueError):
            jensen_elbo_bound(case(),m,L,torch.tensor([1e4],dtype=torch.float64),t)
        posterior=DiagonalPosterior(1)
        torch.testing.assert_close(posterior.location,torch.zeros(1,dtype=torch.float64),atol=0,rtol=0)
        torch.testing.assert_close(posterior.logsd,torch.zeros(1,dtype=torch.float64),atol=0,rtol=0)


if __name__ == '__main__': unittest.main(verbosity=2)
