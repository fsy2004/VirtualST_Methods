"""Donor-context slope updates that leave the anchor's signed boundary jumps intact."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

from virtualst.baselines.dualfm_bilateral import validation_pcc
from virtualst.baselines.dualfm_ridge import slide_weights


@dataclass(frozen=True)
class ContextSpec:
    support: int
    mix: float


def protected_components(n, edges, device):
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    return torch.as_tensor(labels, dtype=torch.long, device=device)


def protect(update, groups):
    counts = torch.bincount(groups)
    value = update.new_zeros(len(counts), update.shape[1]).index_add_(0, groups, update)
    return (value / counts[:, None])[groups]


@torch.no_grad()
def context_slopes(z, eigenvalues, neighbors, graphs, anchor, y, fit, val=(), fixed=None):
    """Same donor-moment conditional solve as Card 13, anchored to the bilateral field."""
    a = {k: v[:, :64] / eigenvalues[:64].clamp_min(1e-6).sqrt() for k, v in z.items()}
    raw = {k: torch.cat((v, v[neighbors[k][:, :6]].mean(1)), dim=1) for k, v in a.items()}
    weights = slide_weights(fit)
    mean = sum(w * raw[s.name].mean(0) for s, w in zip(fit, weights))
    var = sum(w * (raw[s.name] - mean).square().mean(0) for s, w in zip(fit, weights))
    std = var.clamp_min(1e-5).sqrt()
    design = {k: torch.cat((v.new_ones((len(v), 1)), (v - mean) / std), dim=1)
              for k, v in raw.items()}
    by_donor = defaultdict(list)
    for s in fit:
        d = design[s.name]
        by_donor[s.patient].append((a[s.name].mean(0), d.T @ d / len(d),
                                    d.T @ (y[s.name] - anchor[s.name]) / len(d)))
    moment = []
    for donor in sorted(by_donor):
        moment.append(tuple(torch.stack(x).mean(0) for x in zip(*by_donor[donor])))
    desc, cov, cross = (torch.stack(v) for v in zip(*moment))
    reg = torch.eye(cov.shape[1], device=desc.device) * .35
    reg[0, 0] = .25
    groups = {k: protected_components(len(v), graphs[k].boundary, desc.device) for k, v in a.items()}
    descriptors = {k: (desc - v.mean(0)).square().mean(1) for k, v in a.items()}

    def update(k, supporters):
        dist = descriptors[k]
        ix = dist.argsort(stable=True)[:min(supporters, len(desc))]
        w = (-dist[ix] / .25).softmax(0)
        fit_cov = torch.einsum("p,pij->ij", w, cov[ix])
        fit_cross = torch.einsum("p,pig->ig", w, cross[ix])
        shift = design[k] @ torch.linalg.solve(fit_cov + reg, fit_cross)
        low = .5 * (shift + shift[neighbors[k][:, :6]].mean(1))
        return protect(low, groups[k])

    if fixed is None:
        options = []
        for k in (3, 6, 12):
            changes = {s.name: update(s.name, k) for s in val}
            for mix in (0., .25, .5, .75, 1.):
                p = {s.name: anchor[s.name] + mix * changes[s.name] for s in val}
                options.append((validation_pcc(p, y, val), ContextSpec(k, mix)))
        _, fixed = max(options, key=lambda item: (item[0], -item[1].mix, -item[1].support))
    out = {name: value + fixed.mix * update(name, fixed.support) for name, value in anchor.items()}
    max_error = 0.
    for name, value in out.items():
        i, j = graphs[name].boundary.T
        old = anchor[name]
        error = float(((value[i] - value[j]) - (old[i] - old[j])).abs().max())
        max_error = max(max_error, error)
    if max_error > 5e-6:
        raise FloatingPointError(f"Protected signed edge changed by {max_error}")
    return out, fixed, max_error
