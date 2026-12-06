"""Conditional state transfer and inductive atlas gene queries."""
import torch
from torch import nn
from torch.nn import functional as F

def odds_nll(delta, tables):
    a, b, c, d = tables.to(torch.float64).unbind(1)
    r, s, t = a + b, c + d, a + c
    lo, hi = (t - s).clamp_min(0), torch.minimum(r, t)
    x = lo[:, None] + torch.arange(int((hi - lo).max()) + 1, device=a.device)
    cells = torch.stack((x, r[:, None]-x, t[:, None]-x, s[:, None]-t[:, None]+x))
    logw = -(cells.clamp_min(0) + 1).lgamma().sum(0)
    observed = -torch.lgamma(tables.double() + 1).sum(1)
    rel = logw - observed[:, None] + (x - a[:, None]) * delta.double()[:, None]
    return torch.logsumexp(rel.masked_fill(x > hi[:, None], -torch.inf), 1).mean()

def gene_alignment(keys, prediction, other_keys, other_truth):
    def signatures(key, value):
        return F.normalize((value - value.mean(0)).T @ (key - key.mean(0)), dim=1)
    logits = signatures(keys, prediction) @ signatures(other_keys, other_truth).T / 0.10
    labels = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

class CandidateArm(nn.Module):
    def __init__(self, in_dim, states=6, programs=64):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, states + 1))
        self.program = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, programs + 1))
        for name in ("bank", "phi", "denom"):
            self.register_buffer(name, None, persistent=False)

    def mixture(self, h, area):
        tokens = h.float()[:, None] if h.ndim == 2 else h.float()
        raw = self.state(tokens)
        prob = raw[..., :-1].softmax(-1)
        weight = F.softplus(raw[..., -1]) + 1e-6
        weight = weight if area is None else weight * area.reshape_as(weight)
        if area is not None and ((area < 0).any() or (weight.sum(1) <= 0).any()):
            raise ValueError("invalid empty or negative image aperture")
        weight = weight / weight.sum(1, keepdim=True)
        return (weight[..., None] * prob).sum(1), (weight[..., None] * tokens).sum(1), prob

    def latent(self, h, area=None):
        pi, pooled, _ = self.mixture(h, area)
        return pi, self.program(pooled.detach()).softmax(-1)[:, 1:]

    @staticmethod
    def read(pi, z, bank, phi, denom):
        mass = (pi @ bank) * (1 + 0.25 * (z @ phi))
        norm = pi @ denom
        return mass / (norm[:, :1] + 0.25 * (norm[:, 1:] * z).sum(1, keepdim=True))

    def forward(self, h, bank, phi, denom, area=None):
        return self.read(*self.latent(h, area), bank, phi, denom)

    def fit_fold(self, fit):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=0.01)
        self.train()
        for b in fit.batches:
            if b.donor not in fit.fit_donors:
                raise ValueError("donor outside fit")
            pi, pooled, prob = self.mixture(b.h, b.area)
            if b.stage == "state":
                i, j, g, h = b.indices.T
                raw = (pi @ b.bank).clamp_min(1e-30).log()
                loss = odds_nll(raw[i,g] - raw[i,h] - raw[j,g] + raw[j,h], b.tables)
                if b.cell is not None:
                    loss = loss + F.nll_loss(prob[b.cell_mask].clamp_min(1e-30).log(), b.cell)
                if b.mass is not None:
                    loss = loss + F.kl_div(pi.clamp_min(1e-30).log(), b.mass, reduction="batchmean")
            elif b.stage == "program":
                z = self.program(pooled.detach()).softmax(-1)[:, 1:]
                pred = self.read(pi.detach(), z, b.bank, b.phi, b.denom)
                loss = (b.precision * ((pred - b.truth) / b.q).square()).mean()
                if b.other is not None:
                    donor, keys, truth = b.other
                    if donor == b.donor or donor not in fit.fit_donors:
                        raise ValueError("contrast requires distinct fitting donors")
                    loss = loss + 0.05 * gene_alignment(b.keys, pred, keys, truth)
            else:
                raise ValueError("unknown fitting stage")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        self.eval()

    def bind(self, bank, phi, denom, log_cp10k=False):
        device = next(self.parameters()).device
        self.bank, self.phi, self.denom = (v.detach().to(device, torch.float32).clone() for v in (bank, phi, denom))
        self.log_cp10k = log_cp10k

    @torch.no_grad()
    def predict_slide(self, he):
        h, area = he.z, getattr(he, "area", None)
        pred = torch.cat([self(x.to(self.bank), self.bank, self.phi, self.denom,
                              None if area is None else area[i:i+256].to(self.bank))
                          for i, x in zip(range(0, len(h), 256), h.split(256))])
        return torch.log1p(10000 * pred) if self.log_cp10k else pred
