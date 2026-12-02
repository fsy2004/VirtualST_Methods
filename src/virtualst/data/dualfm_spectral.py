"""Training-only full-width morphology and transcriptome spectral bases."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch

from virtualst.baselines.dualfm_ridge import slide_weights
from virtualst.data.dualfm_assays import gene_positions
from virtualst.models.dualfm_mist import fit_standardization


@torch.no_grad()
def morphology_basis(images, fit, query, rank=256):
    """Leading patient-weighted PCs, using deterministic DCT block iteration."""
    mean, std = fit_standardization(images, fit)
    n = sum(len(s.ids) for s in fit)
    a = torch.empty((n, len(mean)), device="cuda", dtype=torch.float16)
    off = 0
    for s, mass in zip(fit, slide_weights(fit)):
        count = len(s.ids)
        a[off:off+count].copy_((images(s.name).float() - mean).div_(std).mul_(math.sqrt(mass / count)))
        off += count
    i = (torch.arange(n, device="cuda").float() + .5)[:, None]
    j = torch.arange(1, rank + 17, device="cuda")[None, :]
    q = (i * j * (math.pi / n)).cos_().mul_(math.sqrt(2 / n))
    for _ in range(2):
        b = torch.mm(a.T, q.half(), out_dtype=torch.float32)
        q = torch.linalg.qr(torch.mm(a, b.half(), out_dtype=torch.float32)).Q
    b = torch.mm(a.T, q.half(), out_dtype=torch.float32)
    eigen, vec = torch.linalg.eigh(b.T @ b)
    eigen, vec = eigen[-rank:].flip(0), vec[:, -rank:].flip(1)
    if float(eigen[-1]) <= 0:
        raise FloatingPointError("Fewer than 256 positive morphology modes")
    basis = (b @ vec) / eigen.sqrt()
    del a, b, q
    result = {}
    for s in [*fit, *query]:
        x = images(s.name)
        z = torch.empty((len(x), rank), device="cuda", dtype=torch.float32)
        for start in range(0, len(x), 512):
            chunk = x[start:start+512].float()
            chunk.sub_(mean).div_(std)
            z[start:start+len(chunk)] = chunk @ basis
        result[s.name] = z
    return result, eigen


def _moments(assay, columns):
    x = assay.counts[:, columns].astype(np.float64)
    m = np.asarray(x.mean(0)).ravel()
    return m, np.maximum(0, np.asarray(x.power(2).mean(0)).ravel() - m * m)


@torch.no_grad()
def transcriptome_basis(fit, assays, panel):
    """Exactly 2,048 fit-only nonpanel inputs and a 128-mode Pearson SVD teacher."""
    common = sorted(set.intersection(*(set(assays[s.name].genes) for s in fit)) - set(panel))
    columns = {s.name: gene_positions(assays[s.name], common)[0] for s in fit}
    weights = slide_weights(fit)
    detection = defaultdict(list)
    avg = np.zeros(len(common))
    var = np.zeros(len(common))
    depth = 0.
    for s, weight in zip(fit, weights):
        assay = assays[s.name]
        m, v = _moments(assay, columns[s.name])
        detection[s.patient].append(m > 0)
        avg += weight * m
        var += weight * v
        depth += weight * assay.depth.mean()
    seen = np.sum([np.any(d, axis=0) for d in detection.values()], axis=0)
    eligible = np.flatnonzero((seen >= 5) & (var > 0))
    ix = eligible[np.argsort(-var[eligible], kind="stable")[:2048]]
    if len(ix) != 2048:
        raise ValueError("Fewer than 2,048 nonpanel genes expressed in five fitting donors")
    pi = torch.as_tensor(avg[ix] / depth, device="cuda", dtype=torch.float32)
    blocks, weighted = {}, []
    for s, mass in zip(fit, weights):
        assay = assays[s.name]
        expected = torch.as_tensor(assay.depth, device="cuda", dtype=torch.float32)[:, None] * pi
        c = torch.as_tensor(assay.counts[:, columns[s.name][ix]].toarray(),
                            device="cuda", dtype=torch.float32)
        r = ((c - expected) * (expected + expected.square() / 100).clamp_min(1e-8).rsqrt()).clamp_(-10, 10)
        r.sub_(r.mean(0))
        blocks[s.name] = r
        weighted.append(r * math.sqrt(mass / len(r)))
    cov = torch.cat(weighted)
    eig, vec = torch.linalg.eigh(cov.T @ cov)
    sv = eig[-128:].flip(0).clamp_min(0).sqrt()
    axes = vec[:, -128:].flip(1) / sv.clamp_min(sv[0] / 10)
    return {k: r @ axes for k, r in blocks.items()}, np.asarray(common)[ix].tolist(), sv.tolist()
