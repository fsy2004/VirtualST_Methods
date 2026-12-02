"""Matched MIST objectives and a training-depth-only log-CPM readout."""
from collections import Counter

import numpy as np
import torch
from scipy.special import gammaln
from torch import nn
from torch.nn import functional as F


class MISTLayer(nn.Module):
    """Parallel pre-norm context paths and the pre-norm GELU FFN (MIST §2.3)."""

    def __init__(self, dropout):
        super().__init__()
        self.context_norm = nn.LayerNorm(256)
        self.local_qkv = nn.Linear(256, 3 * 256)
        self.local_out = nn.Linear(256, 256)
        self.global_qkv = nn.Linear(256, 3 * 256)
        self.global_out = nn.Linear(256, 256)
        self.pool_score = nn.Linear(256, 1, bias=False)
        self.pool_out = nn.Linear(256, 256)
        self.ffn = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1024), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(1024, 256), nn.Dropout(dropout))
        self.dropout = dropout

    def forward(self, x, neighbors):
        h = self.context_norm(x)
        n = len(h)
        dropout = self.dropout if self.training else 0.0
        q, k, v = self.local_qkv(h).reshape(n, 3, 4, 64).unbind(1)
        # Gather key/value projections after projecting each spot once.
        k, v = k[neighbors], v[neighbors]
        scores = (q[:, None] * k).sum(-1) * (64 ** -0.5)
        attn = F.dropout(scores.softmax(dim=1), p=self.dropout, training=self.training)
        local = self.local_out((attn[..., None] * v).sum(1).reshape(n, 256))
        q, k, v = self.global_qkv(h).reshape(n, 3, 4, 64).permute(1, 2, 0, 3).unbind(0)
        full = F.scaled_dot_product_attention(q[None], k[None], v[None], dropout_p=dropout)
        full = self.global_out(full[0].transpose(0, 1).reshape(n, 256))
        pool = self.pool_out((self.pool_score(h).softmax(dim=0) * h).sum(0))
        x = x + local + full + pool
        return x + self.ffn(x)


class PaperMISTBackbone(nn.Module):
    """Four 256-wide, four-head MIST layers; see arXiv:2610.18769v1, §2 and App. B."""

    def __init__(self, input_dim, n_genes, dropout=0.1):
        super().__init__()
        self.input = nn.Linear(input_dim, 256)
        self.layers = nn.ModuleList(MISTLayer(dropout) for _ in range(4))
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, n_genes))

    def forward(self, features, xy=None, *, neighbors=None):
        if neighbors is None:
            distances = torch.cdist(xy, xy).fill_diagonal_(float('inf'))
            neighbors = distances.argsort(dim=1, stable=True)[:, :min(8, len(xy) - 1)]
        x = self.input(features)
        for layer in self.layers:
            x = layer(x, neighbors)
        return self.head(x)


def paper_mist_loss(pred, target):
    """MSE plus half the mean PCC deficit, omitting constant target genes."""
    pred_centered, target_centered = pred - pred.mean(0), target - target.mean(0)
    pred_norm = torch.linalg.vector_norm(pred_centered, dim=0)
    target_norm = torch.linalg.vector_norm(target_centered, dim=0)
    valid = target.amax(0) > target.amin(0)
    pcc = (pred_centered * target_centered).sum(0) / (pred_norm * target_norm).clamp_min(1e-8)
    deficit = ((1 - pcc) * valid).sum() / valid.sum().clamp_min(1)
    return F.mse_loss(pred, target) + 0.5 * deficit


def plain_multinomial_kl(logits, counts):
    """Per-molecule CE, minus the empirical entropy common to every model."""
    depth = counts.sum(1, keepdim=True)
    log_q = counts.clamp_min(1).log() - depth.clamp_min(1).log()
    return (counts * (log_q - logits.log_softmax(dim=1))).sum() / depth.sum().clamp_min(1)


def v3_spatial_alloc_kl(logits, counts, reliability_c=20.0, *, gene_weights=None):
    """Reliability-weighted spot-given-gene KL plus the slide gene-mass KL."""
    depth = counts.sum(1, keepdim=True)
    totals = counts.sum(0)
    log_totals = totals.clamp_min(1).log()
    log_mass = (logits.log_softmax(dim=1) + depth.clamp_min(1).log())
    # A finite log-zero keeps logsumexp's backward defined on an empty slide.
    log_mass = log_mass.masked_fill(depth == 0, torch.finfo(log_mass.dtype).min)
    log_modeled_totals = torch.logsumexp(log_mass, dim=0)
    log_pi = log_mass - log_modeled_totals
    log_q = counts.clamp_min(1).log() - log_totals
    spatial = (counts * (log_q - log_pi)).sum(0) / totals.clamp_min(1)
    weights = totals / (totals + reliability_c) if gene_weights is None else gene_weights
    weights = weights * (totals > 0)
    mass = (totals * (log_totals - log_modeled_totals)).sum() / depth.sum().clamp_min(1)
    return (spatial * weights).sum() / weights.sum().clamp_min(1e-12) + mass


class EmpiricalBayesLogCPMCalibrator:
    """Exact binomial means on a log-CPM-spaced probability grid, linearly interpolated."""

    def __init__(self, training_depth_by_patient, grid_size=8193):
        values, weights = [], []
        for library in training_depth_by_patient.values():
            positive = np.asarray(library)
            positive = positive[positive > 0]
            if not len(positive):
                raise ValueError('Each training patient needs positive seen-panel library depths')
            depth, frequency = np.unique(positive, return_counts=True)
            values.append(depth)
            weights.append(frequency / len(positive))
        depth, weight = np.concatenate(values), np.concatenate(weights)
        order = np.argsort(depth, kind='stable')
        cdf = np.cumsum(weight[order]) / len(values)
        quantiles = (np.arange(9) + .5) / 9 - 1e-12
        self.depths = depth[order[np.searchsorted(cdf, quantiles)]].astype(np.int64)
        self.log_max = np.log1p(10_000.)
        p = np.expm1(np.linspace(0, self.log_max, grid_size)).clip(0, 10_000) / 10_000
        p[-1] = 1.
        table = np.zeros_like(p)
        for n, multiplicity in Counter(self.depths).items():
            k = np.arange(n + 1, dtype=np.float64)
            log_choose = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            response = np.log1p(10_000 * k / n)
            for start in range(1, grid_size - 1, 128):
                part = slice(start, min(start + 128, grid_size - 1))
                prob = p[part, None]
                pmf = np.exp(log_choose + np.log(prob) * k + np.log1p(-prob) * (n - k))
                table[part] += (multiplicity / 9) * ((pmf * response).sum(1) / pmf.sum(1))
        table[-1] = self.log_max
        self.table = torch.from_numpy(np.maximum.accumulate(table))

    @staticmethod
    def raw_logcpm(probability):
        return torch.log1p(10_000 * probability)

    def to(self, device, dtype=torch.float32):
        self.table = self.table.to(device=device, dtype=dtype)
        return self

    def __call__(self, probability):
        table = self.table.to(probability)
        location = self.raw_logcpm(probability) * ((len(table) - 1) / self.log_max)
        index = location.long().clamp(0, len(table) - 2)
        return torch.lerp(table[index], table[index + 1], (location - index).clamp(0, 1))


def e3_krr_readout(z_seen, k_ss, k_su):
    """Shared closed-form unseen-gene projection on slide-relative seen maps."""
    return z_seen @ np.linalg.solve(k_ss + np.eye(len(k_ss), dtype=k_ss.dtype), k_su)
