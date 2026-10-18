"""Analytic convex heads, active PSD boundary, missingness and expired proposals."""
import math
import unittest
import torch
from virtualst.native_psd_v001.psd_solver import solve_psd


class SolverTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.S=torch.zeros(2,2,2,dtype=torch.float64)
        self.S[0,0,0]=1.;self.S[1,1,1]=1.
        self.y=torch.tensor([[0.,5.],[3.,1.]],dtype=torch.float64)
        self.w=torch.tensor([[1.,2.],[.5,1.5]],dtype=torch.float64)
        self.a=torch.diag_embed(torch.tensor([[2.,2.],[1.,3.]],dtype=torch.float64))
        self.rho=torch.tensor([.2,.3],dtype=torch.float64)
        self.T=torch.diag_embed(torch.tensor([[.4,.1],[.2,.8]],dtype=torch.float64))

    def exact(self,weights=None,targets=None):
        w=self.w if weights is None else weights;y=self.y if targets is None else targets
        y=torch.where(w>0,y,torch.zeros_like(y))
        diagonal=((w.T*y.T+self.rho[:,None]*self.a.diagonal(dim1=-2,dim2=-1)-self.T.diagonal(dim1=-2,dim2=-1))/(w.T+self.rho[:,None])).clamp_min(0)
        return torch.diag_embed(diagonal)

    def solve(self,S=None,a=None,T=None,weights=None,targets=None):
        return solve_psd(self.S if S is None else S,self.y if targets is None else targets,
            self.w if weights is None else weights,self.a if a is None else a,
            ridge=self.rho,penalty=self.T if T is None else T,max_steps=512,
            absolute_gap=1e-14,relative_gap=1e-14,seconds=10.)

    def test_analytic_active_boundary_and_certificate(self):
        fit=self.solve();expected=self.exact()
        self.assertTrue(torch.allclose(fit.Q,expected,atol=3e-6,rtol=1e-6))
        self.assertEqual(fit.report['status'],'certified_gap')
        def objective(Q):
            prediction=torch.stack((Q[:,0,0],Q[:,1,1]))
            return float(.5*(self.w*(prediction-self.y).square()).sum()+.5*(self.rho[:,None,None]*(Q-self.a).square()).sum()+(self.T*Q).sum())
        actual_gap=objective(fit.Q)-objective(expected)
        self.assertGreaterEqual(fit.report['global_head_gap_upper']+1e-10,actual_gap)
        self.assertLessEqual(fit.report['objective'],fit.report['initial_objective'])

    def test_rotated_operator_is_not_elementwise_clipping(self):
        c,s=math.cos(.37),math.sin(.37)
        R=torch.tensor([[c,-s],[s,c]],dtype=torch.float64)
        rotated=self.solve(S=R@self.S@R.T,a=R@self.a@R.T,T=R@self.T@R.T)
        self.assertTrue(torch.allclose(rotated.Q,R@self.exact()@R.T,atol=3e-6,rtol=1e-6))
        self.assertTrue(bool((torch.linalg.eigvalsh(rotated.Q)>=-1e-12).all()))

    def test_nan_only_at_zero_weight(self):
        w=self.w.clone();w[1,0]=0.;y=self.y.clone();y[1,0]=float('nan')
        fit=self.solve(weights=w,targets=y)
        self.assertTrue(torch.allclose(fit.Q,self.exact(w,y),atol=3e-6,rtol=1e-6))
        y[0,0]=float('nan')
        with self.assertRaises(ValueError):self.solve(weights=w,targets=y)

    def test_post_objective_deadline_keeps_prior_state(self):
        ticks=iter([0.,0.,2.,2.])
        fit=solve_psd(self.S,self.y,self.w,self.a,ridge=self.rho,penalty=self.T,
            seconds=1.,max_steps=5,clock=lambda:next(ticks))
        self.assertEqual(fit.report['status'],'time_cap')
        self.assertEqual(fit.report['attempted_iterations'],1)
        self.assertEqual(fit.report['executed_spectral_proposals'],1)
        self.assertEqual(fit.report['committed_iterations'],0)
        self.assertTrue(torch.equal(fit.Q,self.a))

    def test_compact_operator_matches_analytic_reference(self):
        class Operator:
            shape=(2,2,2,2)
            dtype=torch.float64
            device=torch.device('cpu')
            def validate(self):pass
            def predict(self,Q):return Q.diagonal(dim1=-2,dim2=-1)
            def adjoint(self,R):return torch.diag_embed(R)
            def frobenius_squared(self):return torch.ones(2,2,dtype=self.dtype)
        fit=self.solve(S=Operator())
        self.assertTrue(torch.allclose(fit.Q,self.exact(),atol=3e-6,rtol=1e-6))
        self.assertEqual(fit.report['status'],'certified_gap')


if __name__=='__main__':unittest.main()
