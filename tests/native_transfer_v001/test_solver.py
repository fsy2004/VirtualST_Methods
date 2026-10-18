"""Independent dense reference and mathematical derivative contracts."""
import torch
import unittest

from virtualst.native_transfer_v001.solver import solve_hierarchical


def fixture():
    generator = torch.Generator().manual_seed(914)
    X = torch.randn(7, 3, generator=generator, dtype=torch.float64)
    Y = torch.randn(7, 4, generator=generator, dtype=torch.float64)
    W = torch.rand(7, 4, generator=generator, dtype=torch.float64)
    W[1, 2] = W[4, 0] = 0
    Y[1, 2] = Y[4, 0] = torch.nan
    L = .2 * torch.randn(4, 2, generator=generator, dtype=torch.float64)
    Z = torch.nn.functional.one_hot(torch.tensor([0, 0, 0, 1, 1, 1, 1]), 2).double()
    return X, Y, W, L, Z


def dense_reference(X, Y, W, L, Z, lam, gamma):
    n, k = X.shape
    g, r = L.shape
    p = Z.shape[1]
    # A separately assembled full coefficient design; no Schur formulas reused.
    width = k*g+k*r+p*g
    rows = []
    for i in range(n):
        for j in range(g):
            row = X.new_zeros(width)
            for a in range(k):
                row[a*g+j] = X[i, a]
                for b in range(r):
                    row[k*g+a*r+b] = X[i,a] * L[j,b]
            for a in range(p):
                row[k*g+k*r+a*g+j] = Z[i,a]
            rows.append(row)
    A = torch.stack(rows)
    w = W.reshape(-1)
    y = torch.nan_to_num(Y).reshape(-1)
    penalty = X.new_full((width,), lam)
    penalty[k*g+k*r:] = gamma
    b = torch.linalg.solve(A.T @ (w[:, None]*A)+torch.diag(penalty), A.T @ (w*y))
    C=b[:k*g].reshape(k,g);V=b[k*g:k*g+k*r].reshape(k,r);D=b[k*g+k*r:].reshape(p,g)
    return C,V,D


class SolverChecks(unittest.TestCase):
    def test_masked_schur_matches_independent_dense_reference_and_gap(self):
        X,Y,W,L,Z=fixture()
        result=solve_hierarchical(X,Y,W,L,Z,ridge=.7,nuisance_ridge=.4)
        C,V,D=dense_reference(X,Y,W,L,Z,.7,.4)
        torch.testing.assert_close(result.residual_coefficients,C,atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(result.program_coefficients,V,atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(result.nuisance_coefficients,D,atol=2e-12,rtol=2e-12)
        assert result.report['conditional_signed_objective_gap_upper'] < 1e-22


    def test_differentiation_through_both_schur_levels_matches_finite_difference(self):
        X,Y,W,L,Z=fixture()
        X.requires_grad_();L.requires_grad_()
        def loss(a,b):
            q=solve_hierarchical(a,Y,W,b,Z,ridge=.7,nuisance_ridge=.4)
            # Query receives the transferable B only, never fitted D.
            return (torch.tensor([[.3,-.2,.8]],dtype=X.dtype)@q.coefficients).square().sum()
        value=loss(X,L)
        dX,dL=torch.autograd.grad(value,(X,L))
        for variable,derivative,position in ((X,dX,(2,1)),(L,dL,(1,0))):
            plus=variable.detach().clone();minus=plus.clone();eps=1e-5
            plus[position]+=eps;minus[position]-=eps
            if variable is X:
                numerical=(loss(plus,L.detach())-loss(minus,L.detach()))/(2*eps)
            else:
                numerical=(loss(X.detach(),plus)-loss(X.detach(),minus))/(2*eps)
            torch.testing.assert_close(derivative[position],numerical,atol=2e-8,rtol=2e-6)


    def test_no_program_no_nuisance_reduces_to_masked_independent_ridge(self):
        X,Y,W,_,_=fixture();L=X.new_empty((4,0))
        result=solve_hierarchical(X,Y,W,L,ridge=.7)
        for g in range(4):
            reference=torch.linalg.solve(X.T@(W[:,g,None]*X)+.7*torch.eye(3,dtype=X.dtype),X.T@(W[:,g]*torch.nan_to_num(Y[:,g])))
            torch.testing.assert_close(result.coefficients[:,g],reference,atol=2e-12,rtol=2e-12)
        assert result.nuisance_coefficients.shape==(0,4)


    def test_all_missing_gene_is_well_defined_by_full_rank_coupled_penalty(self):
        X,Y,W,L,Z=fixture();Y[:,2]=torch.nan;W[:,2]=0
        result=solve_hierarchical(X,Y,W,L,Z,ridge=.7,nuisance_ridge=.4)
        C,V,D=dense_reference(X,Y,W,L,Z,.7,.4)
        torch.testing.assert_close(result.coefficients,C+V@L.T,atol=2e-12,rtol=2e-12)
        torch.testing.assert_close(result.nuisance_coefficients,D,atol=2e-12,rtol=2e-12)


    def test_invalid_curvature_rejected(self):
        X,Y,W,L,Z=fixture()
        for ridge,gamma in [(0.,1.),(1.,0.),(float('nan'),1.),(True,1.)]:
            with self.subTest(ridge=ridge,gamma=gamma):
                with self.assertRaises(ValueError):
                    solve_hierarchical(X,Y,W,L,Z,ridge=ridge,nuisance_ridge=gamma)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
