"""Ordered CPU float64 statistics; first-order primitive replay."""
import math
import torch


def _validate(p, y, m, w, block, eps):
    if p.ndim != 2 or y.ndim != 2 or m.shape != y.shape or p.shape[0] != y.shape[0] or y.shape[1] == 0:
        raise ValueError('invalid shapes')
    if m.dtype != torch.bool or m.device.type != 'cpu':
        raise ValueError('CPU bool mask required')
    for x in (p, y, w):
        if x.dtype != torch.float64 or x.device.type != 'cpu':
            raise ValueError('CPU float64 required')
    if not isinstance(block, int) or block <= 0 or not math.isfinite(eps):
        raise ValueError('invalid block or epsilon')
    if not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError('invalid phi')
    w = torch.broadcast_to(w[:, None] if w.ndim == 1 else w, y.shape)
    if not torch.isfinite(y[m]).all() or not torch.isfinite(w[m]).all() or (w[m] <= 0).any():
        raise ValueError('invalid observed target or weight')
    return w


def _blocks(p, y, m, block, charge, kind):
    for start in range(0, len(p), block):
        if charge is not None:
            charge(kind)
        for g in range(y.shape[1]):
            ix = torch.nonzero(m[start:start + block, g], as_tuple=True)[0] + start
            yield g, ix


def _primitive(p, y, w, eps):
    t = y - eps
    return p.T @ (w[:, None] * p), p.T @ (w * t), .5 * torch.sum(w * (t * t))


class _Stats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, y, m, w, eps, block, charge):
        ctx.save_for_backward(p, y, m, w)
        ctx.options = eps, block, charge
        k, genes = p.shape[1], y.shape[1]
        hs = [p.new_zeros(k, k) for _ in range(genes)]
        rs = [p.new_zeros(k) for _ in range(genes)]
        cs = [p.new_zeros(()) for _ in range(genes)]
        for g, ix in _blocks(p, y, m, block, charge, 'stats_forward_block'):
            h, r, c = _primitive(p[ix], y[ix, g], w[ix, g], eps)
            hs[g], rs[g], cs[g] = hs[g] + h, rs[g] + r, cs[g] + c
        result = torch.stack(hs), torch.stack(rs, 1), torch.stack(cs)
        if any(not torch.isfinite(x).all() for x in result):
            raise FloatingPointError('nonfinite statistics')
        return result

    @staticmethod
    def backward(ctx, bh, br, bc):
        p, y, m, w = ctx.saved_tensors
        eps, block, charge = ctx.options
        dp, dy, dw = torch.zeros_like(p), torch.zeros_like(y), torch.zeros_like(w)
        for g, ix in _blocks(p, y, m, block, charge, 'stats_reverse_block'):
            with torch.enable_grad():
                lp = p[ix].detach().requires_grad_(True)
                ly = y[ix, g].detach().requires_grad_(True)
                lw = w[ix, g].detach().requires_grad_(True)
                gp, gy, gw = torch.autograd.grad(_primitive(lp, ly, lw, eps), (lp, ly, lw), (bh[g], br[:, g], bc[g]))
            dp[ix] = dp[ix] + gp
            dy[ix, g] = dy[ix, g] + gy
            dw[ix, g] = dw[ix, g] + gw
        return dp, dy, None, dw, None, None, None


def compile_stats(phi, y, mask, weights, *, epsilon=1e-8, row_block=32, charge=None):
    weights = _validate(phi, y, mask, weights, row_block, epsilon)
    return _Stats.apply(phi, y, mask, weights, epsilon, row_block, charge)


def native_evaluate(phi, y, mask, weights, B, *, epsilon, ridge, row_block=32, charge=None):
    weights = _validate(phi, y, mask, weights, row_block, epsilon)
    if B.shape != (phi.shape[1], y.shape[1]) or B.dtype != torch.float64 or B.device.type != 'cpu':
        raise ValueError('invalid B')
    if not torch.isfinite(B).all() or not math.isfinite(ridge) or ridge < 0:
        raise ValueError('invalid B or ridge')
    q = phi.new_zeros(())
    gs = [phi.new_zeros(phi.shape[1]) for _ in range(y.shape[1])]
    for g, ix in _blocks(phi, y, mask, row_block, charge, 'native_evaluate_block'):
        p, w = phi[ix], weights[ix, g]
        pred = torch.sum(p * B[:, g], dim=1) + epsilon
        error = pred - y[ix, g]
        q = q + .5 * torch.sum(w * (error * error))
        gs[g] = gs[g] + p.T @ (w * error)
    q = q + .5 * ridge * torch.sum(B * B)
    gradient = torch.stack(gs, 1) + ridge * B
    if not torch.isfinite(q) or not torch.isfinite(gradient).all():
        raise FloatingPointError('nonfinite native evaluation')
    return q, gradient
