"""Fit-only molecular teacher and donor-balanced objectives for CoPIR."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def gene_pairs(log_targets, panel_counts):
    """Greedy positive correlations, balanced across donors and their sections."""
    corr, levels = [], []
    for ys, cs in zip(log_targets, panel_counts, strict=True):
        slides = []
        for target in ys:
            y = target - target.mean(0)
            y = y / y.norm(dim=0).clamp_min(1e-8)
            slides.append(y.T @ y)
        corr.append(torch.stack(slides).mean(0))
        levels.append(torch.stack([c.float().mean(0) for c in cs]).mean(0))
    score = torch.stack(corr).mean(0).detach().cpu().numpy()
    mean = torch.stack(levels).mean(0)
    a, b = np.triu_indices(len(mean), 1)
    used, pairs = set(), []
    for i in np.argsort(-score[a, b], kind="stable"):
        u, v = int(a[i]), int(b[i])
        if score[u, v] <= 0:
            break
        if u not in used and v not in used:
            pairs.append((u, v))
            used.update((u, v))
    ij = torch.tensor(pairs, device=mean.device, dtype=torch.long).reshape(-1, 2)
    u, v = ij.T
    return ij, mean[u] / (mean[u] + mean[v]).clamp_min(1e-8), (1 + mean).reciprocal()


def pure_teacher(counts, pairs, share, mix):
    """Firm-threshold pair shrinkage and exact one-UMI excess PURE over identity."""
    if not counts.is_floating_point():
        counts = counts.float()
    u, v = pairs.T
    a, b = counts[:, u], counts[:, v]

    def shrink(a, b):
        n = a + b
        d = a - share * n
        threshold = (n * share * (1 - share) + .25).sqrt()
        firm = d.sign() * torch.minimum(d.abs(), 2 * (d.abs() - threshold).relu())
        move = mix * (firm - d)
        return a + move, b - move

    fa, fb = shrink(a, b)
    da, _ = shrink((a - 1).clamp_min(0), b)
    _, db = shrink(a, (b - 1).clamp_min(0))
    clean, excess = counts.clone(), torch.zeros_like(counts)
    clean[:, u], clean[:, v] = fa, fb
    excess[:, u] = (fa - a).square() + 2 * a * (fa - da - 1)
    excess[:, v] = (fb - b).square() + 2 * b * (fb - db - 1)
    return clean, excess


def _cosine(a, b, valid):
    values = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-12)
    return torch.where(valid, values, 0).sum() / valid.sum().clamp_min(1)


def score_map(pred, target, edge, windows, span, top):
    """Return MSE, PCC50, PCC250, graph SSIM, signed edge cosine, and endpoint mask."""
    yc, pc = target - target.mean(0), pred - pred.mean(0)
    valid = target.amax(0) > target.amin(0)
    i, j = edge.T
    de, dt = pred[i] - pred[j], target[i] - target[j]
    edge_valid = dt.ne(0).any(0)
    means = windows @ torch.cat((pred, target, pred.square(), target.square(), pred * target), dim=1)
    m, n, pp, yy, py = means.chunk(5, dim=1)
    vp, vy = (pp - m.square()).clamp_min(0), (yy - n.square()).clamp_min(0)
    c1, c2 = (.01 * span.clamp_min(.1)).square(), (.03 * span.clamp_min(.1)).square()
    ssim = ((2 * m * n + c1) / (m.square() + n.square() + c1)
            * (2 * (py - m * n) + c2) / (vp + vy + c2)).mean()
    scores = torch.stack(((pred - target).square().mean(), _cosine(pc, yc, valid & top),
                          _cosine(pc, yc, valid), ssim, _cosine(de, dt, edge_valid)))
    present = torch.stack((valid.new_ones(()), (valid & top).any(), valid.any(),
                           valid.new_ones(()), edge_valid.any()))
    return scores, present


@dataclass(frozen=True)
class Episode:
    support: dict
    query_donor: str
    query: tuple
    pair: tuple


@dataclass(frozen=True)
class GateScore:
    alpha: float
    gamma: float
    mse: float
    pcc50: float
    pcc250: float
    graph_ssim: float
    signed_edge: float
    feasible: bool

    @property
    def utility(self):
        return .25 * (self.pcc50 + self.pcc250) + .5 * self.graph_ssim


@dataclass(frozen=True)
class CopirObjective:
    """Per-fold ranges, top-50 panel mask, mapped gene Laplacian and variance."""

    span: torch.Tensor
    top50: torch.Tensor
    laplacian: torch.Tensor
    fit_variance: float

    def scores(self, prediction, image, counts, depth, available):
        dtype = torch.float64 if image.z.dtype == torch.float64 else torch.float32
        if available is None:
            available = torch.ones_like(self.top50)
        if not available.any():
            raise ValueError("Query section has no measured panel genes")
        target = torch.log1p(1e4 * counts[:, available].to(dtype) / depth.to(dtype).clamp_min(1)[:, None])
        return score_map(prediction[:, available].to(dtype), target, image.edge,
                         image.window.to(dtype), self.span[available].to(dtype), self.top50[available])

    def section(self, model, bank, pair, image, counts, depth, available):
        with torch.autocast(image.z.device.type, enabled=False):
            return self._section(model, bank, pair, image, counts, depth, available)

    def _section(self, model, bank, pair, image, counts, depth, available):
        if available is None:
            available = torch.ones_like(self.top50)
        pred = model(image, bank)
        s, observed = self.scores(pred, image, counts, depth, available)
        with torch.no_grad():
            ref, _ = self.scores(image.anchor, image, counts, depth, available)
        ij, share, weight = pair
        active = available[ij].all(1)
        _, excess = pure_teacher(counts.to(s.dtype), ij[active], share[active].to(s.dtype),
                                 model.mix_logit.sigmoid())
        pure = (excess[:, available] * weight[available]).mean()
        z = (pred - image.anchor).to(s.dtype)
        centered = z - z.mean(0)
        prior = ((centered @ self.laplacian.to(s.dtype)) * centered).sum(1).mean()
        variance = max(1e-4, self.fit_variance)
        losses = torch.stack((s[0] / variance, 1 - s[1], 1 - s[2], 1 - s[3],
                              1 - s[4], pure, prior, ref[4] - s[4], (s[0] - ref[0]) / variance))
        active = observed[[0, 1, 2, 3, 4, 0, 0, 4, 0]]
        return torch.where(active, losses, 0), active

    def saddle(self, model, episodes, dual):
        """Build fresh differentiable banks and average sections within each query donor."""
        patients = {}
        for episode in episodes:
            donor = episode.query_donor
            if donor in patients or donor in episode.support or not episode.query:
                raise ValueError("An update needs distinct, nonempty query donors disjoint from their support")
            bank = model.make_bank(episode.support, episode.pair)
            slides = []
            for image, counts, depth, available in episode.query:
                if image.donor_id != donor:
                    raise ValueError("Query image donor does not match the episode")
                slides.append(self.section(model, bank, episode.pair, image, counts, depth, available))
            terms, active = map(torch.stack, zip(*slides))
            observed = active.sum(0)
            patients[donor] = terms.sum(0) / observed.clamp_min(1), observed > 0
        patient_terms, observed = map(torch.stack, zip(*patients.values()))
        macro = patient_terms.sum(0) / observed.sum(0).clamp_min(1)
        risk = patient_terms[:, 0] + .25 * patient_terms[:, 1:3].sum(1)
        violation = macro[-2:]
        main = macro[:7] @ macro.new_tensor([1., .25, .25, .15, .15, .10, .02])
        loss = main + .10 * risk.var(unbiased=False) + dual.detach().to(violation.dtype) @ violation
        return loss, violation.detach()

    def fit_step(self, model, optimizer, episodes, dual, grad_params=None):
        optimizer.zero_grad(set_to_none=True)
        loss, violation = self.saddle(model, episodes, dual)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters() if grad_params is None else grad_params, 1.,
                                      error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            dual.add_(.05 * violation).clamp_(0, 10)
        return loss.detach()

    @torch.no_grad()
    def select_gates(self, model, bank, validation):
        """Score a fixed grid on independent validation donors, returning gates and receipts."""
        def macro(alpha, gamma):
            donors = []
            for donor, slides in validation.items():
                rows, masks = [], []
                for image, counts, depth, available in slides:
                    if donor != image.donor_id:
                        raise ValueError("Validation image donor does not match its key")
                    s, ok = self.scores(model(image, bank, alpha, gamma), image, counts, depth, available)
                    rows.append(s)
                    masks.append(ok)
                observed = torch.stack(masks).sum(0)
                donors.append((torch.stack(rows).sum(0) / observed.clamp_min(1), observed > 0))
            scores, observed = map(torch.stack, zip(*donors))
            return (scores.sum(0) / observed.sum(0).clamp_min(1)).tolist()

        base = macro(0., 0.)
        grid = []
        for alpha in (0., .5, 1.):
            for gamma in (0., .25, .5, 1.):
                mse, p50, p250, ssim, edge = macro(alpha, gamma)
                grid.append(GateScore(alpha, gamma, mse, p50, p250, ssim, edge,
                                      mse <= base[0] + 1e-7 and edge >= base[4] - 1e-7))
        chosen = max((point for point in grid if point.feasible),
                     key=lambda point: (point.utility, -point.gamma, -point.alpha))
        return chosen, tuple(grid)
