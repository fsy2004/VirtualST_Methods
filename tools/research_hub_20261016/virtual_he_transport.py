"""Conservative finite-volume molecular transport on a registered physical grid.

Each origin/program proposes at most four nonnegative bilinear destination
requests. A digital supercover traverses the entire center-to-center path to each
destination; void and zero permeability block that request. Permeability is a
dimensionless bottleneck transmission, the minimum on the path, rather than a
per-step survival probability whose meaning would change with grid refinement.
Corner crossings include both side cells: diagonally touching tissue islands do
not exchange mass. This is a finite straight-path model, not obstacle routing.

All origins AND programs compete for each destination's incoming capacity.
Default saturable acceptance capacity/(capacity+demand) preserves relative
requests while retaining capacity competition and gradients at low occupancy.
Optional hard-cap acceptance min(1, capacity/demand) uses capacity fully but
loses capacity gradients below saturation. Boundary, path and capacity rejection
return to the exact originating pixel. Capacity limits incoming deposition; it
does not constrain source retention or the final field's total concentration.

Budgets and outputs are molecule amounts per pixel; capacity is amount / um^2.
Offsets are um and signed along the supplied H-only polarity. Polarity's norm
already expresses confidence and is not renormalized here. This tissue-level
model permits inter-territory movement when no barrier separates the origins;
it does not assert intracellular localization or identified RNA trajectories.

Unlike A0's source-by-program-by-all-pixels Gaussian kernels, memory is linear
in programs times pixels, with four outgoing edges per origin and no dense
source/destination matrix. Program groups share ONE global capacity competition.
Piecewise gradients flow through bilinear weights, budgets, fractions,
permeability and capacity; integer path/topology decisions have no derivative.
"""
from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def _path_bottleneck(x0: Tensor, y0: Tensor, x1: Tensor, y1: Tensor,
                     permeability: Tensor, tissue: Tensor) -> tuple[Tensor, Tensor]:
    """Exact integer supercover, including side cells at diagonal corner ties."""
    height, width = tissue.shape
    inside = (x1 >= 0) & (x1 < width) & (y1 >= 0) & (y1 < height)
    # Exterior destinations are wholly rejected, so need no exterior traversal.
    x1 = torch.where(inside, x1, x0)
    y1 = torch.where(inside, y1, y0)
    dx, dy = x1 - x0, y1 - y0
    ax, ay = dx.abs(), dy.abs()
    sx, sy = dx.sign(), dy.sign()
    x, y = x0.expand_as(x1), y0.expand_as(y1)
    nx, ny = torch.zeros_like(dx), torch.zeros_like(dy)
    bottleneck = y * width + x
    transmission = permeability[y, x] * tissue[y, x].to(permeability.dtype)
    # Each iteration crosses >=1 grid face, so this is a finite upper bound.
    steps = int((ax + ay).max().item())
    for _ in range(steps):
        active = (nx < ax) | (ny < ay)
        # Rational DDA comparisons avoid floating-point ambiguity at corners.
        tx, ty = (2 * nx + 1) * ay, (2 * ny + 1) * ax
        cross_x = active & (nx < ax) & ((ny == ay) | (tx <= ty))
        cross_y = active & (ny < ay) & ((nx == ax) | (ty <= tx))
        next_x, next_y = x + sx * cross_x, y + sy * cross_y
        # At a corner both side neighbors are visited, then the diagonal cell.
        for cx, cy in ((next_x, y), (x, next_y), (next_x, next_y)):
            value = permeability[cy, cx] * tissue[cy, cx]
            smaller = value < transmission
            bottleneck = torch.where(smaller, cy * width + cx, bottleneck)
            transmission = torch.minimum(transmission, value)
        x, y = next_x, next_y
        nx, ny = nx + cross_x, ny + cross_y
    return bottleneck, inside


def route_program_mass(budgets: Tensor, fractions: Tensor, offsets_um: Tensor,
                       polarity: Tensor, permeability: Tensor,
                       capacity_density: Tensor, tissue: Tensor,
                       pixel_size_um: float | Tensor, *,
                       group_size: int | None = None,
                       capacity_rule: str = "saturable",
                       transit_survival: Tensor | None = None) -> dict[str, Tensor]:
    """Push [P,H,W] molecule budgets and return field/retained/deposited.

    Contract: budgets >=0; fractions, permeability in [0,1]; capacity_density
    >=0; tissue [H,W] Boolean; offsets_um [P]; polarity [2,H,W] (x,y) has norm
    <=1; isotropic pixel_size_um >0. Floating tensors share dtype/device.
    Tissue disables transport; any supplied outside-tissue budget stays at origin.
    ``group_size`` streams geometry program groups without changing competition.

    For request q[p,i,j], D[j]=sum_(p,i) q[p,i,j], C[j]=density[j]*spacing^2,
    a[p,i,j]=q[p,i,j]*C[j]/(C[j]+D[j]) by default (zero when C=D=0).
    Set capacity_rule='hard' for q*min(1,C/D). With optional transit_survival,
    feasible outgoing requests lose their nonsurviving part before competition;
    blocked requests never depart. Retained=B-sum(accepted)-sum(lost), and
    field=retained+deposited. Every program conserves field+lost; incoming <=C. Zero
    offsets still permit same-pixel deposition (a bookkeeping split only).

    Work is O(P*H*W*(1+L)), L the longest in-grid Manhattan path. Storage is
    O(P*H*W), including outputs; temporary geometry is O(group_size*H*W).
    Path construction records one bottleneck index per edge; gathering its live
    permeability gives a minimum subgradient (first minimum at ties) without
    retaining every traversal step in autograd. No source-by-destination tensor
    or data-dependent iterative convergence is required.
    """
    programs, height, width = budgets.shape
    pixels = height * width
    group_size = programs if group_size is None else group_size
    spacing = torch.as_tensor(pixel_size_um, dtype=budgets.dtype, device=budgets.device)
    yy, xx = torch.meshgrid(torch.arange(height, device=budgets.device),
                            torch.arange(width, device=budgets.device), indexing="ij")
    x0, y0 = xx.flatten()[None, None], yy.flatten()[None, None]
    px, py = polarity.reshape(2, pixels)
    flat_budget = budgets.reshape(programs, pixels)
    export = (budgets * fractions).reshape(programs, pixels)

    def requests(start: int, stop: int) -> tuple[Tensor, Tensor, Tensor]:
        distance = offsets_um[start:stop, None] / spacing
        target_x = x0[:, 0] + distance * px
        target_y = y0[:, 0] + distance * py
        left, top = target_x.floor(), target_y.floor()
        fx, fy = target_x - left, target_y - top
        corner_x = torch.stack((left, left + 1, left, left + 1), 1).long()
        corner_y = torch.stack((top, top, top + 1, top + 1), 1).long()
        weights = torch.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy), 1)
        bottleneck, inside = _path_bottleneck(x0, y0, corner_x, corner_y,
                                             permeability, tissue)
        transmission = (permeability.flatten()[bottleneck]
                        * tissue.flatten()[bottleneck] * inside)
        indices = (corner_y.clamp(0, height - 1) * width
                   + corner_x.clamp(0, width - 1))
        departing = export[start:stop, None] * weights * transmission
        survival = (1. if transit_survival is None else
                    transit_survival.reshape(programs,pixels)[start:stop,None])
        return indices, departing*survival, departing*(1-survival)

    # First pass combines every program/upstream source into a common demand.
    demand = budgets.new_zeros(pixels)
    for start in range(0, programs, group_size):
        index, request, loss = requests(start, min(start + group_size, programs))
        demand = demand.scatter_add(0, index.flatten(), request.flatten())
    capacity = capacity_density.flatten() * spacing.square()
    if capacity_rule == "saturable":
        total = capacity + demand
        denominator = torch.where(total > 0, total, torch.ones_like(total))
        acceptance = capacity / denominator
    elif capacity_rule == "hard":
        denominator = torch.where(demand > 0, demand, torch.ones_like(demand))
        acceptance = (capacity / denominator).clamp(max=1)
    else:
        raise ValueError("capacity_rule must be 'saturable' or 'hard'")

    # Recompute local geometry instead of retaining a dense edge bank. Acceptance
    # gradients still include competition from all upstream groups in pass one.
    retained_groups, deposited_groups, loss_groups = [], [], []
    for start in range(0, programs, group_size):
        stop = min(start + group_size, programs)
        index, request, loss = requests(start, stop)
        accepted = request * acceptance[index]
        retained_groups.append(flat_budget[start:stop] - accepted.sum(1) - loss.sum(1))
        loss_groups.append(loss.sum(1))
        deposited_groups.append(budgets.new_zeros(stop-start, pixels).scatter_add(
            1, index.reshape(stop-start, -1), accepted.reshape(stop-start, -1)))
    retained = torch.cat(retained_groups).reshape_as(budgets)
    deposited = torch.cat(deposited_groups).reshape_as(budgets)
    return {"field": retained + deposited, "retained": retained,
            "deposited": deposited, "lost": torch.cat(loss_groups).reshape_as(budgets)}
