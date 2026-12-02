"""Patient-crossed visual and molecular U-statistics for spatial ridge slopes."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch

from virtualst.baselines.dualfm_ridge import slide_weights


def center(x):
    return x - x.mean(0)


def pcc(x, y, dim=0, centered=True):
    if centered:
        x = x - x.mean(dim, keepdim=True)
        y = y - y.mean(dim, keepdim=True)
    energy = y.square().sum(dim)
    valid = energy > 1e-10
    value = (x * y).sum(dim) * (x.square().sum(dim) * energy).clamp_min(1e-12).rsqrt()
    return (value.clamp(-1, 1) * valid).sum() / valid.sum().clamp_min(1)


def validation_pcc(pred, truth, slides):
    return float(sum(w * pcc(pred[s.name], truth[s.name]) for s, w in zip(slides, slide_weights(slides))))


def spatial_design(slides, z, neighbors):
    design = {}
    for s in slides:
        a = z[s.name]
        nn = neighbors[s.name]
        near = nn[:, :6]
        xy = torch.as_tensor(s.xy, device=a.device, dtype=torch.float32)
        distance = (xy[:, None] - xy[near]).norm(dim=2)
        affinity = (-.5 * (distance / distance[:, 0].median().clamp_min(1e-3)).square()
                    -.5 * (a[:, None] - a[near]).square().mean(2)).softmax(1)
        parts = (a, a[near].mean(1), a[nn].mean(1), (affinity[:, :, None] * a[near]).sum(1))
        design[s.name] = (center(torch.cat(parts, 1)), a.mean(0) / math.sqrt(a.shape[1]))
    return design


def donor_cross(x, y, fit):
    out = defaultdict(list)
    for s in fit:
        key = s.name
        out[s.patient].append(x[key].T @ y[key] / len(x[key]))
    return torch.stack([torch.stack(v).mean(0) for _, v in sorted(out.items())])


def u_stat(moments):
    """Signed ordered distinct-donor average of cross products."""
    total = moments.sum(0)
    n = len(moments)
    u = (total @ total.T - (moments @ moments.mT).sum(0)) / (n * (n - 1))
    return .5 * (u + u.T)


def _positive_projection(matrix, rank):
    ev, basis = torch.linalg.eigh(matrix)
    axes = basis[:, -rank:] * (ev[-rank:] > 0)
    return axes @ axes.T, int((ev[-rank:] > 0).sum())


@dataclass(frozen=True)
class BilateralSpec:
    penalty: float
    ratio: float
    gene_alpha: float


def _mean_map(design, y, fit):
    w = torch.as_tensor(slide_weights(fit), device="cuda")
    m = torch.stack([design[s.name][1] for s in fit])
    t = torch.stack([y[s.name].mean(0) for s in fit])
    am, ym = w @ m, w @ t
    a = (m - am) * w.sqrt()[:, None]
    b = (t - ym) * w.sqrt()[:, None]
    beta = a.T @ torch.linalg.solve(a @ a.T + .1 * torch.eye(len(a), device="cuda"), b)
    return {k: (part[1] - am) @ beta + ym for k, part in design.items()}


@torch.no_grad()
def fit_bilateral(design, y, teacher, fit, val=(), fixed=None):
    within = {k: v[0] for k, v in design.items()}
    truth = {s.name: center(y[s.name]) for s in fit}
    means = _mean_map(design, y, fit)
    weights = slide_weights(fit)
    x = torch.cat([within[s.name] for s in fit])
    target = torch.cat([truth[s.name] for s in fit])
    w = torch.cat([x.new_full((len(s.ids), 1), mass / len(s.ids)) for s, mass in zip(fit, weights)])
    gram, cross = x.T @ (w * x), x.T @ (w * target)
    penalty_scale = gram.diag().mean().clamp_min(1e-8)
    scale_y = (w * target.square()).sum(0).sqrt().clamp_min(.25)
    r = {k: v / scale_y for k, v in truth.items()}
    auxiliary = {s.name: torch.cat((r[s.name] / math.sqrt(len(scale_y)),
                                   teacher[s.name] * math.sqrt(.5 / teacher[s.name].shape[1])), dim=1)
                 for s in fit}
    pv, vrank = _positive_projection(u_stat(donor_cross(within, auxiliary, fit)), 32)
    pg, grank = _positive_projection(u_stat(donor_cross(within, r, fit).mT), 24)
    ident = torch.eye(len(gram), device="cuda")

    def evaluate(coef):
        predicted = {s.name: means[s.name] + within[s.name] @ coef for s in val}
        return validation_pcc(predicted, y, val)

    def solve(penalty, ratio):
        regularizer = ratio * ident - (ratio - 1) * pv
        return torch.linalg.solve(gram + penalty_scale * penalty * regularizer, cross)

    if fixed is None:
        options = []
        for ratio in (3., 10., 30.):
            for penalty in (.1, .3, 1., 3., 10., 30., 100.):
                b = solve(penalty, ratio)
                options.append((evaluate(b), penalty, ratio, b))
        _, penalty, ratio, b = max(options, key=lambda option: option[0])
        projected = b @ pg
        alpha = max((0., .25, .5, .75, 1.), key=lambda a: evaluate((1 - a) * b + a * projected))
        fixed = BilateralSpec(penalty, ratio, alpha)
    else:
        b = solve(fixed.penalty, fixed.ratio)
        projected = b @ pg
    coeff = (1 - fixed.gene_alpha) * b + fixed.gene_alpha * projected
    return {k: means[k] + v @ coeff for k, v in within.items()}, fixed, {
        "visual_supported_modes": vrank, "gene_supported_modes": grank,
    }
