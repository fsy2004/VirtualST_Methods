"""Weighted bilinear kernel regression with an inductive atlas query.

K(h,g;h',g') = a(h) a(h')^T * v(h,g) v(h',g')^T.
Store only fitted coefficients; all source rows, weights and labels are fit-only.
"""
import torch


def fit_fisher_kernel(blocks, width, directions, *, penalty=0.01, tol=1e-7, steps=400):
    """blocks() streams (a[B,L], v[B,G,R], y[B,G], w[B,G]) for identical source roles.

    y is a residual after the frozen common base. w carries fixed donor, section
    and precision weights. All blocks use the same global normalization.
    """
    if min(width, directions, penalty, tol, steps) <= 0:
        raise ValueError("invalid kernel fit configuration")
    rhs = None
    for a, v, y, w in blocks():
        if (w < 0).any() or not torch.isfinite(w).all():
            raise ValueError("invalid Fisher weights")
        term = a.double().T @ ((w * y).double().unsqueeze(-1) * v.double()).sum(1)
        rhs = term if rhs is None else rhs + term
    if rhs is None or rhs.shape != (width, directions):
        raise ValueError("empty or inconsistent fit scope")
    coef = torch.zeros_like(rhs)
    r, p = rhs, rhs
    square = r.square().sum()
    threshold = tol**2 * square
    for _ in range(steps):
        if square <= threshold:
            return coef
        hp = penalty * p
        for a, v, _, w in blocks():
            a, v = a.double(), v.double()
            pred = ((a @ p)[:, None, :] * v).sum(-1)
            hp = hp + a.T @ ((w * pred)[:, :, None] * v).sum(1)
        curvature = (p * hp).sum()
        if not torch.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("nonpositive kernel curvature")
        step = square / curvature
        coef = coef + step * p
        r = r - step * hp
        new_square = r.square().sum()
        p = r + (new_square / square) * p
        square = new_square
    if square > threshold:
        raise RuntimeError("weighted kernel solve did not converge")
    return coef
