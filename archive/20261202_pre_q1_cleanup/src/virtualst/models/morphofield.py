"""Conditional spatial contrast, fold-fitted calibration and H&E-only inference."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from virtualst.models.paracrine_pde import Graph, ParacrinePDE

WIDTH, PROGRAMS, CONTEXT_HIDDEN = 128, 32, 21
RELIABILITY, LR, DECAY = 10., 1e-3, 1e-4
MAX_EPOCHS, PATIENCE, SLIDE_BATCH = 24, 4, 6
SCALES = ("log1p_cpm", "log1p_raw", "raw")
NEURAL_ARMS = {"DecoupledContextMLP": "context", "MorphoField-Isotropic": "isotropic",
               "MorphoField-NoSink": "no_sink", "MorphoField-ST": "full"}


def center(x):
    return x - x.mean(axis=0)


def allocation(counts):
    totals = counts.sum(dim=0)
    return counts / totals.masked_fill(totals == 0, 1), totals / (totals + RELIABILITY)


def conditional_loss(delta, log_exposure, observed, reliability):
    log_q = torch.log_softmax(log_exposure[:, None] + delta, dim=0)
    return (-(observed * log_q).sum(dim=0) * reliability).sum() / (
        reliability.count_nonzero().clamp_min(1))


class SpatialContrast(nn.Module):
    def __init__(self, features, genes, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.LayerNorm(2 * features), nn.Linear(2 * features, WIDTH),
                                     nn.GELU())
        self.intrinsic = nn.Linear(WIDTH, PROGRAMS)
        self.decoder = nn.Linear(PROGRAMS, genes, bias=False)
        if mode == "context":
            self.context = nn.Sequential(nn.Linear(3 * WIDTH, CONTEXT_HIDDEN), nn.GELU(),
                                         nn.Linear(CONTEXT_HIDDEN, PROGRAMS))
        else:
            self.pde = ParacrinePDE(WIDTH, PROGRAMS, mode)

    def forward(self, h, graph, sizes, diagnostics=False):
        relative = torch.cat([center(x) for x in h.split(sizes)])
        z = self.encoder(torch.cat((h, relative), dim=1))
        intrinsic = self.intrinsic(z)
        if self.mode == "context":
            near = z[graph.near].mean(dim=1) if graph.near.shape[1] else z
            context = self.context(torch.cat((z, near, z - near), dim=1))
            details = None
        else:
            context, details = self.pde(z, graph, diagnostics)
        delta = [center(x) for x in self.decoder(intrinsic + context).split(sizes)]
        if details is not None:
            # Shapley allocation of variance for the two additive decoded components.
            a, b = center(self.decoder(intrinsic)), center(self.decoder(context))
            va, vb, cov = a.square().sum(), b.square().sum(), (a * b).sum()
            details.update(paracrine_ss=vb, intrinsic_ss=va, cross_ss=cov)
        return delta, details

    @torch.inference_mode()
    def query(self, embeddings, xy, diagnostics=False):
        device = self.decoder.weight.device
        h = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        delta, details = self(h, Graph.from_xy(xy, device), (len(h),), diagnostics)
        return delta[0].cpu().numpy().astype(np.float64), details


class SpatialData:
    """Keep graph inputs and fold-restricted RNA supervision as separate tensors."""
    def __init__(self, slides, device):
        self.h = [torch.as_tensor(s.embeddings, dtype=torch.float32, device=device)
                  for s in slides]
        self.graph = [Graph.from_xy(s.xy, device) for s in slides]
        self.paired = [slice(None) if s.paired is None else torch.as_tensor(s.paired, device=device)
                       for s in slides]
        self.log_exposure = [torch.as_tensor(np.log(np.maximum(s.library, 1)),
                                             dtype=torch.float32, device=device) for s in slides]
        self.patients = np.array([s.patient for s in slides])
        self.device = device

    def supervision(self, counts):
        return {i: allocation(torch.as_tensor(np.nan_to_num(y), dtype=torch.float32,
                                               device=self.device)) for i, y in counts.items()}

    def batch(self, idx):
        h = [self.h[i] for i in idx]
        sizes = tuple(map(len, h))
        return torch.cat(h), Graph.join([self.graph[i] for i in idx], sizes), sizes

    def losses(self, model, idx, supervision):
        delta, _ = model(*self.batch(idx))
        return torch.stack([conditional_loss(d[self.paired[i]], self.log_exposure[i],
                                             *supervision[i]) for i, d in zip(idx, delta)])

    def fit(self, mode, train, train_counts, seed, *, validation=None, epochs=MAX_EPOCHS):
        torch.manual_seed(seed)
        shuffle = np.random.default_rng(seed)
        genes = next(iter(train_counts.values())).shape[1]
        model = SpatialContrast(self.h[0].shape[1], genes, mode).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
        supervision = self.supervision(train_counts)
        if validation is not None:
            val_idx, val_counts = validation
            val_supervision = self.supervision(val_counts)
            val_groups = self.patients[val_idx]
        best, best_epoch, history = np.inf, 0, []
        for epoch in range(1, epochs + 1):
            model.train()
            order = shuffle.permutation(train)
            for start in range(0, len(order), SLIDE_BATCH):
                idx = order[start:start + SLIDE_BATCH]
                opt.zero_grad(set_to_none=True)
                self.losses(model, idx, supervision).mean().backward()
                opt.step()
            if validation is not None:
                model.eval()
                with torch.inference_mode():
                    values = torch.cat([self.losses(model, val_idx[i:i + SLIDE_BATCH],
                                                    val_supervision)
                                        for i in range(0, len(val_idx), SLIDE_BATCH)]).cpu().numpy()
                score = float(np.mean([values[val_groups == g].mean()
                                       for g in np.unique(val_groups)]))
                history.append(score)
                if score < best:
                    best, best_epoch = score, epoch
                if epoch - best_epoch >= PATIENCE:
                    break
        if validation is not None:
            if not np.isfinite(history).all() or best_epoch == 0:
                raise FloatingPointError("Non-finite conditional validation trajectory")
            return best_epoch, history
        return model.eval()


def slopes(delta, truth, exposure=None):
    """Per-gene least squares with a nonnegative contrast coefficient."""
    x2 = np.einsum("ij,ij->j", delta, delta)
    xy = np.einsum("ij,ij->j", delta, truth)
    if exposure is None:
        return np.maximum(0, np.divide(xy, x2, out=np.zeros_like(xy), where=x2 > 1e-12)), None
    e = exposure.ravel()
    e2, ey, ex = e @ e, e @ truth, e @ delta
    if e2 <= 1e-12:
        return slopes(delta, truth)[0], np.zeros_like(xy)
    denom, num = x2 - ex**2 / e2, xy - ex * ey / e2
    gamma = np.maximum(0, np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12))
    return gamma, (ey - ex * gamma) / e2


@dataclass
class MorphoField:
    spatial: SpatialContrast
    baseline: object
    exposure: object
    gamma_cpm: np.ndarray
    gamma_raw: np.ndarray
    beta_depth: np.ndarray

    @classmethod
    def calibrate(cls, spatial, baseline, exposure, slides, targets):
        deltas, exposures = [], []
        for s in slides:
            delta, _ = spatial.query(s.embeddings, s.xy)
            deltas.append(center(s.paired_rows(delta)))
            log_depth = exposure.predict(s.embeddings, s.xy).astype(np.float64)
            exposures.append(center(s.paired_rows(log_depth)))
        delta, depth = np.concatenate(deltas), np.concatenate(exposures)
        cpm, lograw = (np.concatenate([center(y[scale].astype(np.float64)) for y in targets])
                       for scale in ("log1p_cpm", "log1p_raw"))
        gamma_cpm, _ = slopes(delta, cpm)
        gamma_raw, beta = slopes(delta, lograw, depth)
        return cls(spatial, baseline, exposure, gamma_cpm, gamma_raw, beta)

    def predict(self, embeddings, xy):
        delta, _ = self.spatial.query(embeddings, xy)
        base = self.baseline.predict(embeddings, xy).reshape(3, -1).astype(np.float64)
        depth = center(self.exposure.predict(embeddings, xy).astype(np.float64))
        contrast = delta * self.gamma_raw + depth * self.beta_depth
        rate = np.exp(contrast - contrast.max(axis=0))
        return {"log1p_cpm": base[0] + delta * self.gamma_cpm,
                "log1p_raw": base[1] + contrast,
                "raw": np.maximum(base[2], 0) * rate / rate.mean(axis=0)}
