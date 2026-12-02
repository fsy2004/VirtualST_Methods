"""Train-only molecular split calibration and raw-scale v4 objectives."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch


def _corr(x, y, axis):
    numerator = (x * y).sum(axis)
    denom = (x.square().sum(axis) * y.square().sum(axis)).clamp_min(1e-12).sqrt()
    return (numerator / denom).clamp(-1, 1)


def _mean_valid(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def v4_multi_metric_loss(pred, target, train_mean, edges, edge_weights,
                         coefficients=(.5, .15, .15)):
    pred, target = pred.float(), target.float()
    dp, dy = pred - pred.mean(0), target - target.mean(0)
    gene = _mean_valid(1 - _corr(dp, dy, 0), dy.square().sum(0) > 1e-10)
    rp, ry = pred - train_mean, target - train_mean
    rp, ry = rp - rp.mean(1, keepdim=True), ry - ry.mean(1, keepdim=True)
    spot = _mean_valid(1 - _corr(rp, ry, 1), ry.square().sum(1) > 1e-10)
    i, j = edges.T
    dx, de = (pred[i] - pred[j]), (target[i] - target[j])
    weights = edge_weights * (de.square().sum(0) > 1e-10)[None]
    # Symmetric directions have zero mean. Weighted cosine does both directions at once.
    root = weights.sqrt()
    edge = _mean_valid(1 - _corr(dx * root, de * root, 0), weights.sum(0) > 0)
    mse = (pred - target).square().mean()
    return mse + coefficients[0] * gene + coefficients[1] * spot + coefficients[2] * edge


def native_halves(count, depth, rng):
    counts = count.cpu().numpy().astype(np.int64)
    library = depth.cpu().numpy().astype(np.int64)
    left = rng.binomial(counts, .5)
    extra = rng.binomial(library - counts.sum(1), .5)
    left_depth = left.sum(1) + extra
    a = torch.as_tensor(left, dtype=torch.float32, device=count.device)
    la = torch.as_tensor(left_depth, dtype=torch.float32, device=count.device)
    return a, la, count - a, depth - la


def neighbor_prior(count, depth, nearest, weight):
    n = (weight[..., None] * count[nearest]).sum(1)
    exposure = (weight * depth[nearest]).sum(1)
    return (n / exposure.clamp_min(1)[:, None]).clamp(1e-7, 1 - 1e-7)


def _posterior(c, l, prior, concentration):
    return (c + concentration * prior) / (l[:, None] + concentration)


@dataclass(frozen=True)
class MoleculeFit:
    soft: dict
    edge_weights: dict
    basis: torch.Tensor
    concentration: float
    edge_reliability: torch.Tensor


@torch.no_grad()
def fit_molecular_split(slides, targets, spatial, graphs, seed, n_programs=24):
    """Estimate posterior concentration on held molecular halves and split covariance."""
    rng = np.random.default_rng(seed)
    multiplicity = Counter(s.patient for s in slides)
    sample = targets[slides[0].name][1]
    device, genes = sample.device, sample.shape[1]
    concentration = torch.tensor([0., 32., 128., 512., 2048.], device=device)
    risks = torch.zeros_like(concentration)
    gram = torch.zeros(genes, genes, device=device)
    edge_cross = torch.zeros(4, genes, device=device)
    edge_power = torch.zeros_like(edge_cross)
    prior_inputs, bins = {}, {}
    for slide in slides:
        name = slide.name
        _, counts, library = targets[name]
        nn = spatial[name][2][:, :6]
        cls = torch.as_tensor(slide.embeddings, device=device)
        distance = (cls[:, None] - cls[nn]).square().mean(-1)
        morph_weight = (-distance / distance.median().clamp_min(1e-8)).softmax(1)
        a, la, b, lb = native_halves(counts, library, rng)
        pa = neighbor_prior(a, la, nn, morph_weight)
        pb = neighbor_prior(b, lb, nn, morph_weight)
        prior_inputs[name] = (nn, morph_weight)
        weight = 1 / (len(multiplicity) * multiplicity[slide.patient])
        for k, strength in enumerate(concentration):
            p = _posterior(a, la.clamp_min(1), pa, strength).clamp(1e-7, 1 - 1e-7)
            q = _posterior(b, lb.clamp_min(1), pb, strength).clamp(1e-7, 1 - 1e-7)
            loss = (-b * p.log() - (lb[:, None] - b) * torch.log1p(-p)
                    -a * q.log() - (la[:, None] - a) * torch.log1p(-q))
            risks[k] += weight * loss.sum() / library.sum().clamp_min(1)
        ya = torch.log1p(1e4 * a / la.clamp_min(1)[:, None])
        yb = torch.log1p(1e4 * b / lb.clamp_min(1)[:, None])
        z1, z2 = ya - ya.mean(0), yb - yb.mean(0)
        gram.addmm_(z1.T, z2, alpha=weight / len(z1))
        i, j = torch.as_tensor(graphs[name].edges, device=device).T
        jump = (cls[i] - cls[j]).square().mean(1)
        bin_id = torch.empty_like(i)
        bin_id[jump.argsort(stable=True)] = 4 * torch.arange(len(i), device=device) // len(i)
        bins[name] = bin_id
        da, db = ya[i] - ya[j], yb[i] - yb[j]
        for h in range(4):
            mask = (bin_id == h).float()[:, None]
            mass = mask.sum().clamp_min(1)
            edge_cross[h] += weight * (mask * da * db).sum(0) / mass
            edge_power[h] += weight * (mask * (da.square() + db.square()) * .5).sum(0) / mass
    reliability = (edge_cross / edge_power.clamp_min(1e-8)).clamp(0, 1)
    strength = float(concentration[risks.argmin()])
    covariance = ((gram + gram.T) * .5).cpu()
    _, basis = torch.linalg.eigh(covariance)
    basis = basis[:, -n_programs:].flip(1).to(device)
    soft, edge_weights = {}, {}
    for name, (_, counts, library) in targets.items():
        if name in prior_inputs:
            nn, morphology = prior_inputs[name]
            prior = neighbor_prior(counts, library, nn, morphology)
            soft[name] = torch.log1p(1e4 * _posterior(counts, library.clamp_min(1), prior, strength))
            edge_weights[name] = reliability[bins[name]]
    return MoleculeFit(soft, edge_weights, basis, strength, reliability)
