"""Masked hierarchical ridge via an exact small Schur system.

Fixed-design signed working risk only. Native nonnegative prediction and the
excluded-patient outer objective belong to the caller. No original data IO.
"""
from dataclasses import dataclass
import math
import time

import torch


@dataclass
class HierarchicalResult:
    coefficients: torch.Tensor
    residual_coefficients: torch.Tensor
    program_coefficients: torch.Tensor
    nuisance_coefficients: torch.Tensor
    report: dict


def _sym(value):
    return .5 * (value + value.transpose(-1, -2))


def solve_hierarchical(X, targets, weights, loadings, nuisance=None, *,
                       ridge=1., nuisance_ridge=1.):
    """Minimize weighted signed residual risk + positive quadratic penalties.

    X[N,k], targets/weights[N,G], loadings[G,r], nuisance[N,P].
    B=C+V L^T, with C[k,G], V[k,r] and D[P,G]. The objective is
    .5 sum(w*(X B+Z D-y)^2)+.5 ridge*(||C||²+||V||²)
    +.5 nuisance_ridge*||D||². Missing targets may be NaN only at zero weight.
    All fitting operations retain autograd through X/L and tensor penalties.
    A full-rank C residual remains even when r<G. No low-rank head constraint.
    """
    began = time.perf_counter()
    if not isinstance(X, torch.Tensor) or X.dtype not in (torch.float32, torch.float64):
        raise TypeError('X must be float32/float64 Tensor')
    if X.ndim != 2 or min(X.shape) < 1:
        raise ValueError('X must be nonempty [N,k]')
    N, k = X.shape
    if targets.ndim != 2 or targets.shape[0] != N or targets.shape[1] < 1:
        raise ValueError('targets must be [N,G]')
    G = targets.shape[1]
    if weights.shape != targets.shape or loadings.ndim != 2 or loadings.shape[0] != G:
        raise ValueError('weights/target/loadings shape mismatch')
    r = loadings.shape[1]
    if nuisance is None:
        nuisance = X.new_empty((N, 0))
    if nuisance.ndim != 2 or nuisance.shape[0] != N:
        raise ValueError('nuisance must be [N,P]')
    P = nuisance.shape[1]
    for value in (targets, weights, loadings, nuisance):
        if value.dtype != X.dtype or value.device != X.device:
            raise ValueError('common dtype/device required')
    for value in (X, weights, loadings, nuisance):
        if not bool(torch.isfinite(value).all()):
            raise ValueError('finite design/weight/loading/nuisance required')
    if bool((weights < 0).any()) or not bool((weights > 0).any()):
        raise ValueError('nonnegative weights and an observed entry required')
    if not bool(torch.isfinite(targets[weights > 0]).all()):
        raise ValueError('observed targets must be finite')
    if k * r > 1024:
        raise ValueError('shared Schur dimension exceeds explicit1024 bound')

    def positive_scalar(value, name):
        if isinstance(value, bool):
            raise ValueError(name + ' must be positive finite scalar')
        result = torch.as_tensor(value, dtype=X.dtype, device=X.device)
        if result.ndim or not bool(torch.isfinite(result)) or float(result.detach()) <= 0:
            raise ValueError(name + ' must be positive finite scalar')
        return result

    lam = positive_scalar(ridge, 'ridge')
    gamma = positive_scalar(nuisance_ridge, 'nuisance_ridge')
    y = torch.where(weights > 0, targets, torch.zeros_like(targets))
    A = torch.cat((X, nuisance), dim=1)
    d = k + P
    penalty = torch.cat((lam.expand(k), gamma.expand(P)))
    H = torch.einsum('nd,ng,ne->gde', A, weights, A)
    H = _sym(H) + torch.diag_embed(penalty.expand(G, d))
    ay = torch.einsum('nd,ng,ng->gd', A, weights, y)
    ax = torch.einsum('nd,ng,nk->gdk', A, weights, X)
    # One batched factorization of G independent (k+P) systems.
    factor = torch.linalg.cholesky(H)
    solved = torch.cholesky_solve(torch.cat((ay[:, :, None], ax), dim=-1), factor)
    h_y, h_x = solved[:, :, 0], solved[:, :, 1:]
    if r:
        K = _sym(torch.einsum('ni,ng,nj->gij', X, weights, X)
                 - torch.einsum('gdi,gdj->gij', ax, h_x))
        q = torch.einsum('ni,ng,ng->gi', X, weights, y) - torch.einsum('gdi,gd->gi', ax, h_y)
        shared = torch.einsum('gr,gs,gij->irjs', loadings, loadings, K).reshape(k*r, k*r)
        shared = _sym(shared) + lam * torch.eye(k*r, dtype=X.dtype, device=X.device)
        rhs = torch.einsum('gi,gr->ir', q, loadings).reshape(k*r, 1)
        # No hidden numerical jitter, rank truncation or iterative solve.
        shared_factor = torch.linalg.cholesky(shared)
        V = torch.cholesky_solve(rhs, shared_factor).reshape(k, r)
        program = V @ loadings.T
        local = h_y - torch.einsum('gdi,ig->gd', h_x, program)
    else:
        V = X.new_empty((k, 0))
        program = X.new_zeros((k, G))
        local = h_y
    C, D = local[:, :k].T, local[:, k:].T
    B = C + program
    residual = X @ B + nuisance @ D - y
    weighted = weights * residual
    objective = (.5 * (weighted * residual).sum() + .5 * lam * (C.square().sum() + V.square().sum())
                 + .5 * gamma * D.square().sum())
    gradient_C = X.T @ weighted + lam * C
    gradient_V = X.T @ weighted @ loadings + lam * V
    gradient_D = nuisance.T @ weighted + gamma * D
    gradient_norm_squared = gradient_C.square().sum() + gradient_V.square().sum() + gradient_D.square().sum()
    curvature = torch.minimum(lam, gamma) if P else lam
    gap = gradient_norm_squared / (2 * curvature)
    if not all(bool(torch.isfinite(a).all()) for a in (B, C, V, D, objective, gap)):
        raise FloatingPointError('nonfinite hierarchical solve')
    return HierarchicalResult(B, C, V, D, dict(
        schema='virtualst.native_transfer.hierarchical_solve.v001',
        objective=float(objective.detach()),
        stationarity_residual_norm=math.sqrt(float(gradient_norm_squared.detach())),
        conditional_signed_objective_gap_upper=float(gap.detach()),
        normalized_signed_gap_upper=float(gap.detach()) / G,
        gene_count=G, rows=N, features=k, nuisance_columns=P, program_columns=r,
        local_factorizations=G, local_dimension=d,
        shared_factorizations=int(r > 0), shared_dimension=k*r,
        exact_linear_system_solves=True, iterative_optimizer_steps=0,
        elapsed_seconds=time.perf_counter()-began,
        certificate_scope='Fixed X/L/weights/positive penalties, signed inner quadratic C/V/D only; finite-precision stationarity bound. Not rectified training optimum, outer neural/meta optimum or held-risk guarantee.',
    ))
