"""First-order block-local dictionary replay in CPU float64."""
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


def _global(X, indices, weights, mean, scale):
    u = (X - mean) / scale
    c = (u[indices] * weights[..., None]).sum(1)
    if not torch.isfinite(u).all() or not torch.isfinite(c).all():
        raise ValueError('Nonfinite scaled descriptors')
    return u, c, u.mean(0), u.square().mean(0)


def _local(u, c, m, q, E, b, C, d):
    ones = torch.ones((len(u), 1), dtype=u.dtype, device=u.device)
    v = torch.cat((ones, u, c, u-c, u*c, m.expand_as(u), q.expand_as(u)), 1)
    phi = torch.cat((ones, F.softplus(v @ C.T + d), F.softplus(v @ E.T + b)), 1)
    if not torch.isfinite(v).all() or not torch.isfinite(phi).all():
        raise ValueError('Nonfinite basis')
    return phi


def _charge(charge, kind, n):
    if charge is None:
        return
    if isinstance(charge, dict):
        charge[kind] = charge.get(kind, 0) + n
    elif callable(charge):
        charge(kind, n)
    else:
        charge.add(kind, n)


class _Dictionary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, E, b, C, d, indices, weights, mean, scale, block, charge):
        ctx.save_for_backward(X, E, b, C, d, indices, weights, mean, scale)
        ctx.block, ctx.charge = block, charge
        u, c, m, q = _global(X, indices, weights, mean, scale)
        parts = []
        for start in range(0, len(X), block):
            end = min(start + block, len(X))
            _charge(charge, 'dictionary_forward_rows', end-start)
            parts.append(_local(u[start:end], c[start:end], m, q, E, b, C, d))
        return torch.cat(parts, 0)

    @staticmethod
    @once_differentiable
    def backward(ctx, bar):
        X, E, b, C, d, indices, weights, mean, scale = ctx.saved_tensors
        if not torch.isfinite(bar).all():
            raise ValueError('Nonfinite dictionary covector')
        with torch.no_grad():
            u, c, m, q = _global(X, indices, weights, mean, scale)
            bu, bc = torch.zeros_like(u), torch.zeros_like(c)
            bm, bq = torch.zeros_like(m), torch.zeros_like(q)
            bE, bb = torch.zeros_like(E), torch.zeros_like(b)
        for start in range(0, len(X), ctx.block):
            end = min(start + ctx.block, len(X))
            _charge(ctx.charge, 'dictionary_replay_rows', end-start)
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_(True) for t in
                          (u[start:end], c[start:end], m, q, E, b)]
                phi = _local(*leaves, C.detach(), d.detach())
                grads = torch.autograd.grad(phi, leaves, bar[start:end], create_graph=False)
            with torch.no_grad():
                bu[start:end].add_(grads[0]); bc[start:end].add_(grads[1])
                bm.add_(grads[2]); bq.add_(grads[3])
                bE.add_(grads[4]); bb.add_(grads[5])
            del phi, leaves, grads
        with torch.enable_grad():
            xleaf = X.detach().requires_grad_(True)
            outputs = _global(xleaf, indices, weights.detach(), mean.detach(), scale.detach())
            dx, = torch.autograd.grad(outputs, xleaf, (bu, bc, bm, bq), create_graph=False)
        if not all(torch.isfinite(g).all() for g in (dx, bE, bb)):
            raise ValueError('Nonfinite dictionary gradient')
        return dx, bE, bb, None, None, None, None, None, None, None, None


def basis_from_values(features, scene, X, scaler, *, charge=None):
    scene.graph.validate(len(scene.support_ids))
    mean, scale = scaler
    if X.shape != (len(scene.support_ids), features.feature_dim) or X.dtype != torch.float64 or X.device.type != 'cpu' or len(X) == 0:
        raise ValueError('Invalid descriptor axes')
    if mean.shape != (features.feature_dim,) or scale.shape != mean.shape or mean.requires_grad or scale.requires_grad:
        raise ValueError('Invalid fixed scaler')
    tensors = (features.E, features.b, features.C, features.d, mean, scale, scene.graph.weights)
    if any(t.dtype != torch.float64 or t.device.type != 'cpu' for t in tensors):
        raise ValueError('Dictionary requires CPU float64')
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale < features.config.scale_floor).any():
        raise ValueError('Invalid scaler values')
    block = features.config.row_block
    if not isinstance(block, int) or isinstance(block, bool) or block < 1:
        raise ValueError('Invalid dictionary row block')
    return _Dictionary.apply(X, features.E, features.b, features.C, features.d,
                             scene.graph.indices, scene.graph.weights, mean, scale, block, charge)
