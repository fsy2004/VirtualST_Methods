"""Positive finite resident/mobile tracer-compartment update for RNA programs."""
from __future__ import annotations

import torch
from torch import Tensor


def resident_mobile_step(resident: Tensor, mobile: Tensor, birth: Tensor,
                         resident_decay: Tensor, mobile_decay: Tensor,
                         release: Tensor, duration: float) -> tuple[Tensor, Tensor]:
    """Backward-Euler solve R'=b-(d_R+k)R; M'=kR-d_M M.

    The triangular implicit solve is positive, first-order accurate in time,
    and uses no rate-difference division or dense matrix exponential. Equal
    rates, zero rates, zero release and stationary states share this operation.
    Its discrete mass balance is exactly
      (R_new+M_new)-(R+M)=dt*b-dt*d_R*R_new-dt*d_M*M_new.
    Thus release transfers mass internally; only explicit decay removes RNA.
    """
    next_resident = (resident + duration * birth) / (1 + duration * (resident_decay + release))
    next_mobile = (mobile + duration * release * next_resident) / (1 + duration * mobile_decay)
    return next_resident, next_mobile


def tissue_step(position: Tensor, proposed: Tensor, tissue: Tensor) -> Tensor:
    """Accept a <=0.5-pixel segment only if its pixel supercover is tissue.

    Pixel centers have integer coordinates; each cell extends +/-0.5. At most
    one row/column boundary is crossed. Testing the four endpoint-cell corner
    combinations is conservative at diagonal crossings and prevents even a
    one-pixel hole from being jumped. Rejected steps stay at the last location.
    Tissue is an explicit Boolean geometric support, not a learned threshold.
    """
    h, w = tissue.shape
    start = torch.floor(position + .5).long()
    end = torch.floor(proposed + .5).long()
    valid = torch.ones(position.shape[:-1], dtype=torch.bool, device=position.device)
    for x in (start[..., 0], end[..., 0]):
        for y in (start[..., 1], end[..., 1]):
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            valid = valid & inside & tissue[y.clamp(0, h - 1), x.clamp(0, w - 1)].bool()
    return torch.where(valid[..., None], proposed, position)
