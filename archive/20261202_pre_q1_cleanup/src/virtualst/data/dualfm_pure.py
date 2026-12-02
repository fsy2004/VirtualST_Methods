"""Training-only paired-count denoising and exact single-UMI PURE."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from virtualst.baselines.dualfm_ridge import slide_weights
from virtualst.data.dualfm_assays import gene_positions


def panel_counts(assays, slides, panel):
    counts, depths = {}, {}
    for s in slides:
        a = assays[s.name]
        pos, available = gene_positions(a, panel)
        if not available.all():
            raise ValueError(f"{s.name}: PURE requires a complete training panel")
        counts[s.name] = torch.as_tensor(a.counts[:, pos].toarray(), dtype=torch.float32, device="cuda")
        depths[s.name] = torch.as_tensor(a.depth, dtype=torch.float32, device="cuda")
    return counts, depths


@dataclass(frozen=True)
class PairTeacher:
    left: torch.Tensor
    right: torch.Tensor
    q: torch.Tensor
    weight: torch.Tensor

    def _pair(self, a, b, tau):
        n = a + b
        d = a - self.q * n
        t = tau * (n * self.q * (1 - self.q) + .25).sqrt()
        firm = d.sign() * torch.minimum(d.abs(), 2 * (d.abs() - t).relu())
        fa = a + firm - d
        return fa, n - fa

    def denoise(self, c, tau):
        a, b = c[:, self.left], c[:, self.right]
        fa, fb = self._pair(a, b, tau)
        if not torch.allclose(fa + fb, a + b, atol=1e-5, rtol=1e-6):
            raise FloatingPointError("PURE changes a paired count total")
        out = c.clone()
        out[:, self.left], out[:, self.right] = fa, fb
        return out.clamp_min_(0)

    def risk(self, c, tau):
        a, b = c[:, self.left], c[:, self.right]
        fa, fb = self._pair(a, b, tau)
        da, _ = self._pair((a - 1).clamp_min(0), b, tau)
        _, db = self._pair(a, (b - 1).clamp_min(0), tau)
        ra = (fa - a).square() + 2 * a * (fa - da) - a
        rb = (fb - b).square() + 2 * b * (fb - db) - b
        return .5 * (ra * self.weight[self.left] + rb * self.weight[self.right]).mean()


@torch.no_grad()
def fit_pairs(fit, y, counts):
    weights = slide_weights(fit)
    mean = sum(w * counts[s.name].mean(0) for s, w in zip(fit, weights))
    corr = []
    for s, weight in zip(fit, weights):
        v = y[s.name] - y[s.name].mean(0)
        v = v / v.norm(dim=0).clamp_min(1e-8)
        corr.append(weight * (v.T @ v))
    score = torch.stack(corr).sum(0).cpu().numpy()
    left, right = np.triu_indices(len(mean), 1)
    order = np.argsort(-score[left, right], kind="stable")
    used, pairs = set(), []
    for i in order:
        a, b = int(left[i]), int(right[i])
        if score[a, b] <= 0:
            break
        if a not in used and b not in used:
            pairs.append((a, b))
            used.update((a, b))
    if not pairs:
        raise ValueError("No positively correlated fitting gene pairs for PURE")
    l, r = torch.as_tensor(pairs, dtype=torch.long, device="cuda").T
    return PairTeacher(l, r, mean[l] / (mean[l] + mean[r]).clamp_min(1e-8), 1 / (1 + mean))


def select_tau(teacher, validation, counts):
    weights = slide_weights(validation)
    risks = {tau: float(sum(w * teacher.risk(counts[s.name], tau)
                            for s, w in zip(validation, weights)))
             for tau in (0., .5, 1., 2.)}
    return min(risks, key=risks.get), risks


def soft_targets(teacher, slides, count, depth, tau):
    return {s.name: torch.log1p(1e4 * teacher.denoise(count[s.name], tau) /
                                depth[s.name].clamp_min(1)[:, None]) for s in slides}
