"""Matched frozen three-view TRIPLEX and DeepSpot readouts."""
from collections import defaultdict
import math

import numpy as np
import torch
from torch import nn

from virtualst.models.dualfm_mist import fit_standardization
from virtualst.models.v3_spatial_alloc import paper_mist_loss


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.GELU(),
                         nn.Linear(outputs, outputs))


class ThreeViewEncoder(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.projections = nn.ModuleList(mlp(width, hidden) for _ in range(3))

    def forward(self, x):
        midnight, phikon = x.split((3 * 36 * 1536, 3 * 36 * 1024), dim=1)
        views = torch.cat((midnight.reshape(len(x), 3, -1), phikon.reshape(len(x), 3, -1)), dim=2)
        return tuple(layer(views[:, i]) for i, layer in enumerate(self.projections))


class TriplexDualFM(nn.Module):
    def __init__(self, genes, hidden=128):
        super().__init__()
        self.encode = ThreeViewEncoder(36 * (1536 + 1024), hidden)
        self.local = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.global_view = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.coarse_xy = mlp(2, hidden)
        self.relative_xy = mlp(2, hidden)
        self.aux = nn.ModuleList(nn.Linear(hidden, genes) for _ in range(3))
        self.fuse = nn.Sequential(mlp(3 * hidden, hidden), nn.Linear(hidden, genes))

    def forward(self, x, neighbors, xy):
        spot, local, glob = self.encode(x)
        local = local[neighbors] + self.relative_xy(xy[neighbors] - xy[:, None])
        local = self.local(spot[:, None], local, local, need_weights=False)[0][:, 0]
        glob = glob + self.coarse_xy(xy)
        glob = self.global_view(spot[None], glob[None], glob[None], need_weights=False)[0][0]
        views = (spot, local, glob)
        output = self.fuse(torch.cat(views, dim=1))
        return output, tuple(head(view) for head, view in zip(self.aux, views)) if self.training else ()


class DeepSpotDualFM(nn.Module):
    def __init__(self, genes, hidden=128):
        super().__init__()
        self.encode = ThreeViewEncoder(36 * (1536 + 1024), hidden)
        self.phi = mlp(3 * hidden, hidden)
        self.local = mlp(hidden, hidden)
        self.global_view = mlp(hidden, hidden)
        self.head = nn.Sequential(mlp(3 * hidden, hidden), nn.Linear(hidden, genes))

    def forward(self, x, neighbors, xy):
        spot = self.phi(torch.cat(self.encode(x), dim=1))
        local = self.local(spot)[neighbors].mean(1)
        global_view = self.global_view(spot).mean(0).expand_as(spot)
        return self.head(torch.cat((spot, local, global_view), dim=1)), ()


def fit_multiview(kind, bank, fit, targets, seed, epochs=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = fit_standardization(bank.dual, fit)
    model = kind(targets[fit[0].name].shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
    groups = defaultdict(list)
    for s in fit:
        groups[s.patient].append(s)

    def forward(slide, train_x=None):
        key = slide.name
        if train_x is None:
            train_x = ((bank.dual(key).float() - mean) / std).bfloat16()
        xy = torch.as_tensor(slide.xy, device="cuda").float()
        xy = (xy - xy.mean(0)) / xy.std(0, correction=0).clamp_min(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(train_x, bank.neighbors[key][:, :8], xy)

    norm = {s.name: ((bank.dual(s.name).float() - mean) / std).bfloat16() for s in fit}
    trace = []
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = .001 * (.5 + .5 * math.cos(math.pi * epoch / epochs))
        values = []
        for patient in rng.permutation(sorted(groups)):
            slides = groups[patient]
            opt.zero_grad(set_to_none=True)
            losses = []
            for slide in slides:
                out, aux = forward(slide, norm[slide.name])
                y = targets[slide.name]
                loss = paper_mist_loss(out.float(), y)
                if aux:
                    aux = [a.float() for a in aux]
                    loss = loss + .25 * torch.stack([paper_mist_loss(a, y) for a in aux]).mean()
                    loss = loss + .10 * torch.stack([(a - out.float()).square().mean() for a in aux]).mean()
                (loss / len(slides)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            values.append(torch.stack(losses).mean())
        trace.append(float(torch.stack(values).mean()))
        print(f"{kind.__name__} epoch {epoch + 1}/{epochs}: {trace[-1]:.6f}", flush=True)
    model.eval()

    @torch.inference_mode()
    def predict(slide):
        return forward(slide)[0].float()

    return predict, trace
