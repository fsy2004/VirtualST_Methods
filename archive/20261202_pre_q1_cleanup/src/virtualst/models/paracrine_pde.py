"""Symmetric histology-gated reaction–diffusion on physical spot graphs."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.baselines.models import neighbors

CHANNELS, SWEEPS = 16, 12


class Graph(NamedTuple):
    near: torch.Tensor
    edges: torch.Tensor
    geometry: torch.Tensor

    @classmethod
    def from_xy(cls, xy, device):
        near = neighbors(xy, 6)
        node = np.repeat(np.arange(len(xy)), near.shape[1])
        pairs = np.sort(np.stack([node, near.ravel()], axis=1), axis=1)
        edges = np.unique(pairs, axis=0).T
        distance = np.linalg.norm(xy[edges[0]] - xy[edges[1]], axis=1)
        weight = 1 / (distance / np.median(distance) + .25) if len(distance) else distance
        return cls(torch.as_tensor(near, device=device), torch.as_tensor(edges, device=device),
                   torch.as_tensor(weight, dtype=torch.float32, device=device))

    @classmethod
    def join(cls, graphs, sizes):
        offsets = np.cumsum([0, *sizes[:-1]])
        return cls(torch.cat([g.near + i for g, i in zip(graphs, offsets)]),
                   torch.cat([g.edges + i for g, i in zip(graphs, offsets)], dim=1),
                   torch.cat([g.geometry for g in graphs]))


def solve(secretion, receptor, edges, conductance, sweeps=SWEEPS, *, no_sink=False,
          diagnostics=False):
    """Differentiate through synchronous exact local solves, from zero field."""
    i, j = edges
    destination = torch.cat((i, j))
    source = torch.cat((j, i))
    weights = torch.cat((conductance, conductance))
    a = torch.ones_like(secretion).index_add(0, destination, weights)

    def rhs(field):
        return secretion.index_add(0, destination, weights * field[source])

    field = torch.zeros_like(secretion)
    for _ in range(sweeps):
        b = rhs(field)
        if no_sink:
            field = b / a
        else:
            q = a + receptor - b
            disc = torch.sqrt(q.square() + 4 * a * b)
            # The unused rationalized branch also needs a finite denominator.
            field = torch.where(q >= 0, (2 * b) / (q.clamp_min(0) + disc),
                                (disc - q) / (2 * a))
    occupied = receptor * field / (1 + field)
    residual = None
    if diagnostics:
        residual = (a * field - rhs(field) + (0 if no_sink else occupied)).abs()
    return field, occupied, residual


class ParacrinePDE(nn.Module):
    def __init__(self, width, programs, mode):
        super().__init__()
        if mode not in ("full", "isotropic", "no_sink"):
            raise ValueError(f"Unknown PDE mode {mode}")
        self.mode = mode
        self.secretion = nn.Linear(width, CHANNELS)
        self.receptor = nn.Linear(width, CHANNELS)
        self.permeability = nn.Linear(2 * width, CHANNELS)
        self.permeability.requires_grad_(mode != "isotropic")
        self.log_len = nn.Parameter(torch.full((CHANNELS,), np.log(.25)))
        self.modulation = nn.Linear(CHANNELS, programs, bias=False)

    def forward(self, z, graph, diagnostics=False):
        i, j = graph.edges
        length = self.log_len.exp()
        if self.mode == "isotropic":
            p = z.new_ones((len(i), CHANNELS))
        else:
            p = self.permeability(torch.cat(((z[i] - z[j]).abs(), (z[i] + z[j]) * .5), 1))
            p = torch.sigmoid(p)
        w = (length * graph.geometry[:, None] * p).float()
        field, occupied, residual = solve(F.softplus(self.secretion(z)).float(),
                                          F.softplus(self.receptor(z)).float(),
                                          graph.edges, w, no_sink=self.mode == "no_sink",
                                          diagnostics=diagnostics)
        details = dict(field=field, occupied=occupied, residual=residual,
                       permeability=p, length=length) if diagnostics else None
        return self.modulation(torch.log1p(occupied)), details


def field_statistics(d):
    a, b, c = (d[k].item() for k in ("intrinsic_ss", "paracrine_ss", "cross_ss"))
    r, p = d["residual"], d["permeability"].cpu().numpy().ravel()
    return dict(residual_count=r.numel(), residual_mean=r.mean().item(), residual_max=r.max().item(),
                intrinsic_ss=a, paracrine_ss=b, cross_ss=c, paracrine_fraction=(b + c) / (a + b + 2 * c),
                length=d["length"].cpu().tolist(), permeability=p)


def summarize_pde(rows):
    p = np.concatenate([r.pop("permeability") for r in rows])
    a, b, c = (sum(r[k] for r in rows) for k in ("intrinsic_ss", "paracrine_ss", "cross_ss"))
    lengths = np.array([r["length"] for r in rows])
    return dict(residual_mean=float(np.average([r["residual_mean"] for r in rows],
                                              weights=[r["residual_count"] for r in rows])),
                residual_max=max(r["residual_max"] for r in rows),
                slides_above_1e_4=sum(r["residual_max"] >= 1e-4 for r in rows),
                permeability=dict(mean=float(p.mean()), std=float(p.std()),
                                  p10=float(np.quantile(p, .1)), p90=float(np.quantile(p, .9))),
                length=dict(min=float(lengths.min()), median=float(np.median(lengths)),
                            max=float(lengths.max())),
                paracrine_fraction=(b + c) / (a + b + 2 * c),
                intrinsic_fraction=(a + c) / (a + b + 2 * c), slides=rows)
