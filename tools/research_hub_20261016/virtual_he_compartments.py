"""Positive finite resident/mobile tracer-compartment update for RNA programs."""
from __future__ import annotations

import torch
from torch import Tensor


def arrival_state_fractions(binding: Tensor, unbinding: Tensor, free_loss: Tensor,
                           bound_loss: Tensor, mean_age: float, stages: int = 1) -> Tensor:
    """Free/bound probabilities among surviving deposits at an independent Erlang age.

    All deposits start free. One exponential observation stage gives the
    resolvent (I-dt*Q)^-1 of the killed two-state chain. Repeating it gives
    the Erlang law. Its positive scalar determinant cancels upon conditioning.
    Keep both fractions directly so the rare state survives rounding.
    """
    if type(stages) is not int or stages < 1 or not 0 <= mean_age < float("inf"):
        raise ValueError("Arrival age requires a finite nonnegative mean and positive integer stages")
    dt = mean_age/stages
    free, bound = torch.ones_like(binding), torch.zeros_like(binding)
    for _ in range(stages):
        next_free = (1 + dt*(bound_loss+unbinding))*free + dt*unbinding*bound
        next_bound = dt*binding*free + (1 + dt*(free_loss+binding))*bound
        surviving = next_free + next_bound
        free, bound = next_free/surviving, next_bound/surviving
    return torch.stack((free,bound))


def lifecycle_step(pools: Tensor, birth: Tensor, decay: Tensor,
                   maturation: Tensor, export: Tensor, binding: Tensor,
                   unbinding: Tensor, duration: float) -> Tensor:
    """Positive implicit U -> N -> F <-> B molecular lifecycle step.

    pools/decay: [4,...] precursor, mature nuclear, free cytosolic, bound.
    Rates are nonnegative in relative history-time units. Bound is a coarse
    anchoring state, not an identified organelle or protein. Transfer cancels
    exactly in sum(new-old)=dt*(birth-sum(decay*new)). Only F is routable.
    """
    u,n,f,b = pools.unbind(0)
    du,dn,df,db = decay.unbind(0)
    dt = duration
    u = (u+dt*birth)/(1+dt*(du+maturation))
    n = (n+dt*maturation*u)/(1+dt*(dn+export))
    rhs_f = f+dt*export*n
    # Expanded positive determinant avoids cancellation of binding*unbinding.
    det = (1+dt*df)*(1+dt*db) + dt*binding*(1+dt*db) + dt*unbinding*(1+dt*df)
    f_new = ((1+dt*(db+unbinding))*rhs_f + dt*unbinding*b)/det
    b_new = ((1+dt*(df+binding))*b + dt*binding*rhs_f)/det
    return torch.stack((u,n,f_new,b_new))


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
