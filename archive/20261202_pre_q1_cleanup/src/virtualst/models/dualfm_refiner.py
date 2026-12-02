"""Card 05 M4, with the PURE molecular teacher and a frozen contextual anchor."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.baselines.dualfm_bilateral import center, donor_cross, pcc, u_stat, validation_pcc
from virtualst.models.v3_spatial_alloc import PaperMISTBackbone, paper_mist_loss


class M4Refiner(PaperMISTBackbone):
    def __init__(self, dim, genes):
        super().__init__(dim, genes, dropout=.1)
        self.aux = nn.Linear(256, 128)
        self.anchor_in = nn.Linear(genes, 256, bias=False)
        self.step = nn.Sequential(nn.Linear(256 + 2 * genes, 256), nn.GELU(), nn.Linear(256, genes))
        for head in (self.head[-1], self.step[-1]):
            nn.init.normal_(head.weight, std=.001)
            nn.init.zeros_(head.bias)

    def forward(self, x, neighbors, anchor):
        h = self.input(x) + self.anchor_in(center(anchor))
        for layer in self.layers:
            h = layer(h, neighbors[:, :8])
        p = anchor + .5 * self.head(h).float()
        delta = self.step(torch.cat((h, p, p[neighbors[:, :6]].mean(1) - p), dim=1))
        return p + .5 * delta.float(), self.aux(h).float()


def gene_laplacian(panel, profiles):
    ids = [i for i, gene in enumerate(panel) if gene in profiles]
    if len(ids) < 9:
        raise ValueError("Insufficient mapped GSE96583 genes for the 8-neighbor Laplacian")
    z = np.asarray([profiles[panel[i]] for i in ids])
    sim = np.maximum(z @ z.T, 0)
    np.fill_diagonal(sim, 0)
    near = np.argsort(-sim, axis=1, kind="stable")[:, :8]
    adj = np.zeros_like(sim)
    row = np.arange(len(ids))[:, None]
    adj[row, near] = sim[row, near]
    adj = np.maximum(adj, adj.T)
    matrix = np.zeros((len(panel), len(panel)), dtype=np.float32)
    matrix[np.ix_(ids, ids)] = adj
    if matrix.sum() <= 0:
        raise ValueError("scRNA gene graph has no positive edges")
    lap = (np.diag(matrix.sum(1)) - matrix) / matrix.sum()
    return torch.as_tensor(lap, device="cuda"), {
        "mapped": len(ids), "edges": int(np.count_nonzero(adj) // 2), "genes": [panel[i] for i in ids],
    }


def stable_auxiliary(z, teacher, fit):
    c = donor_cross({s.name: center(z[s.name]) for s in fit}, teacher, fit)
    eig, basis = torch.linalg.eigh(u_stat(c.mT))
    valid = eig > 0
    if not bool(valid.any()):
        raise ValueError("No positive cross-donor molecular auxiliary modes")
    return {k: t @ basis for k, t in teacher.items()}, valid


def reference_geometry(truth, graph, scale):
    window = torch.as_tensor(graph.windows.toarray(), device=truth.device, dtype=truth.dtype)
    edges = torch.as_tensor(graph.boundary, device=truth.device)
    i, j = edges.T
    my, my2 = (window @ torch.cat((truth, truth.square()), 1)).chunk(2, dim=1)
    return window, edges, my, (my2 - my.square()).clamp_min(0), truth[i] - truth[j], +        (.01 * scale).square(), (.03 * scale).square()


def geometry_loss(p, y, mean, geometry, lap):
    window, edges, my, vy, dy, c1, c2 = geometry
    mx, mx2, mxy = (window @ torch.cat((p, p.square(), p * y), 1)).chunk(3, dim=1)
    vx = (mx2 - mx.square()).clamp_min(0)
    cov = mxy - mx * my
    ssim = (((2 * mx * my + c1) / (mx.square() + my.square() + c1)) *
            ((2 * cov + c2) / (vx + vy + c2))).mean()
    i, j = edges.T
    edge = pcc(p[i] - p[j], dy, centered=False)
    residual = pcc(p - mean, y - mean, dim=1)
    field = center(p)
    gene_energy = ((field @ lap) * field).sum(1).mean()
    return .15 * (3 - ssim - edge - residual) + .02 * gene_energy


def fit_refiner(z, anchor_oof, anchor, neighbors, graphs, raw, soft, aux, auxmask, fit, val,
                mean, scale, lap, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    genes = len(mean)
    net = M4Refiner(next(iter(z.values())).shape[1], genes).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01, fused=True)
    donors = defaultdict(list)
    for s in fit:
        donors[s.patient].append(s.name)
    groups = [v for _, v in sorted(donors.items())]
    geometry = {s.name: reference_geometry(raw[s.name], graphs[s.name], scale) for s in fit}

    def forward(name, from_oof=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return net(z[name], neighbors[name], (anchor_oof if from_oof else anchor)[name])

    best_score, best_epoch, best_state = -float("inf"), 0, None
    trace = []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for batch in np.array_split(rng.permutation(len(groups)), len(groups) // 2):
            optimizer.zero_grad(set_to_none=True)
            donor_risk, extras = [], []
            for idx in batch:
                risks, regularizers = [], []
                for name in groups[idx]:
                    prediction, auxiliary = forward(name, from_oof=True)
                    risks.append(paper_mist_loss(prediction, soft[name]))
                    molecular = (auxiliary[:, auxmask] - aux[name][:, auxmask]).square().mean()
                    regularizers.append(.25 * molecular +
                                        geometry_loss(prediction, raw[name], mean, geometry[name], lap))
                donor_risk.append(torch.stack(risks).mean())
                extras.append(torch.stack(regularizers).mean())
            risk = torch.stack(donor_risk)
            loss = risk.mean() + torch.stack(extras).mean()
            loss = loss + .10 * F.smooth_l1_loss(risk, risk.mean().expand_as(risk), beta=.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        net.eval()
        row = {"epoch": epoch, "mean_objective": float(np.mean(losses))}
        if not np.isfinite(row["mean_objective"]):
            raise FloatingPointError(f"M4 nonfinite loss in epoch {epoch}")
        if val:
            with torch.inference_mode():
                p = {s.name: forward(s.name)[0] for s in val}
                score = validation_pcc(p, raw, val)
            row["validation_top250_pcc"] = score
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        trace.append(row)
        print(f"M4 epoch {epoch}/{epochs} {row}", flush=True)
    if val:
        net.load_state_dict(best_state)
    return lambda name: forward(name)[0], best_epoch if val else epochs, trace
