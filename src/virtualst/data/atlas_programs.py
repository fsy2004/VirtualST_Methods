"""Inductive, non-negative atlas archetypes. Fit only on permitted atlas columns."""
from dataclasses import dataclass

import torch


@dataclass
class AtlasPrograms:
    coefficients: torch.Tensor
    row_weights: torch.Tensor
    projection: torch.Tensor
    scale: torch.Tensor
    singular_values: torch.Tensor

    @torch.no_grad()
    def query(self, profiles, state_bank, anchor):
        # Same donor-state rows, order and permitted reference exposures as at fit.
        mu = (self.row_weights @ profiles).clamp_min(1e-12)
        archetypes = self.coefficients @ profiles
        design = torch.cat([torch.ones_like(mu[None]), state_bank / mu], 0)
        residual = archetypes / mu - self.projection @ design
        phi = (residual / self.scale).clamp(-1, 1)
        return phi.masked_fill(anchor[None], 0)


def fit_programs(profiles, state_bank, row_weights, anchors, rank=64, steps=200):
    """profiles[row,gene] are nonnegative raw pseudobulk / fixed allowed exposure."""
    x, e, w = profiles.detach().double(), state_bank.detach().double(), row_weights.detach().double()
    if (x.ndim != 2 or rank > len(x) or rank < 1 or min(x.shape) == 0 or
            e.ndim != 2 or e.shape[1] != x.shape[1] or anchors.shape != x.shape[1:] or
            w.shape != x.shape[:1] or (w <= 0).any() or (x < 0).any() or (e < 0).any()):
        raise ValueError("invalid atlas dimensions, support or mass")
    w = w / w.sum()
    mu = w @ x
    valid = (mu > 1e-12) & ~anchors
    if not valid.any():
        raise ValueError("empty seen atlas design")
    p = mu[valid] / mu[valid].sum()
    features = (x[:, valid] / mu[valid]) * p.sqrt()
    # Small row Gram avoids materializing program x gene intermediates per iteration.
    gram = features @ features.T
    distance = (gram.diag()[:, None] + gram.diag()[None] - 2 * gram).clamp_min(0)
    chosen = [int((gram.diag() - 2 * (gram @ w)).argmax())]
    nearest = distance[chosen[0]].clone()
    for _ in range(1, rank):
        nearest[chosen] = -1
        chosen.append(int(nearest.argmax()))
        nearest = torch.minimum(nearest, distance[chosen[-1]])
    start = torch.full((rank, len(w)), -4., dtype=x.dtype, device=x.device)
    start[torch.arange(rank, device=x.device), chosen] = 4.
    a = torch.nn.Parameter(start)
    b = torch.nn.Parameter(-distance[:, chosen] / distance.mean().clamp_min(1e-12))
    opt = torch.optim.Adam((a, b), lr=0.05)
    identity = torch.eye(len(w), device=x.device, dtype=x.dtype)
    for _ in range(steps):
        err = b.softmax(1) @ a.softmax(1) - identity
        loss = (w[:, None] * (err @ gram) * err).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        coefficients = a.softmax(1)
        targets = (coefficients @ x[:, valid]) / mu[valid]
        design = torch.cat([torch.ones_like(mu[None, valid]), e[:, valid] / mu[valid]], 0)
        projection = (targets * p.sqrt()) @ torch.linalg.pinv(design * p.sqrt(), rtol=1e-8)
        scale = (targets - projection @ design).abs().amax(1, keepdim=True).clamp_min(1)
        obj = AtlasPrograms(coefficients.float(), w.float(), projection.float(), scale.float(), None)
        phi = obj.query(profiles.float(), state_bank.float(), anchors)
        obj.singular_values = torch.linalg.svdvals(phi[:, valid].double() * p.sqrt())
        return obj


def denominator(state_bank, phi):
    """Compile one fixed native seen inventory, including its allocated remainder."""
    return torch.cat([state_bank.sum(1, keepdim=True), state_bank @ phi.T], 1)


def swap_renal_bank(source, target, measured, donors):
    """target is donor-balanced ccRCC, already closed on ordered measured columns."""
    donors = donors.to(source.device)
    eligible = donors >= 2
    if (target.shape != source[:, measured].shape or donors.shape != source.shape[:1] or
            not torch.isfinite(target).all() or (target < 0).any() or (donors < 0).any() or
            not torch.allclose(target[eligible].sum(1), torch.ones_like(donors[eligible]).to(source))):
        raise ValueError("renal state support, mass or inventory mismatch")
    base = source[:, measured]
    w = torch.where(eligible, donors / (donors + 2), 0).to(source)[:, None]
    out = source.clone()
    out[:, measured] = (1 - w) * base + w * base.sum(1, keepdim=True) * target
    return out
