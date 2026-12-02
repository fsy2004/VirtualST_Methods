"""Frozen Kaiko regional inputs and training-fold native count targets."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import gzip
import json

import numpy as np
import torch
from scipy.linalg import eigh
from skmisc.loess import loess

from virtualst.baselines.models import neighbors
from virtualst.data.v3_inputs import panel_counts, logcpm
from virtualst.eval.v4_metrics import physical_edges


def area_weights(device):
    edges = torch.linspace(0, 14, 5, device=device)
    patch = torch.arange(14, device=device)
    overlap = (torch.minimum(edges[1:, None], patch + 1)
               - torch.maximum(edges[:-1, None], patch)).clamp_min(0) / 3.5
    return (overlap[:, None, :, None] * overlap[None, :, None, :]).reshape(16, 196)


@torch.inference_mode()
def pool_frozen(slides, archive_path, device):
    """Integrate full patch cells by area, with no learned or random compression."""
    area = area_weights(device)
    pooled = {}
    with ZipFile(archive_path) as archive:
        for slide in slides:
            with archive.open(f'{slide.name}/identity.npy') as stream:
                identity = json.loads(np.lib.format.read_array(stream, allow_pickle=False).item())
            if identity['spots'] != slide.spot_ids.tolist() or identity['xy'] != slide.xy.tolist():
                raise ValueError(f'{slide.name}: token coordinates or spot order mismatch')
            with archive.open(f'{slide.name}/tokens.npy') as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, fortran, dtype = header(stream)
                if fortran or shape != (len(slide.xy), 196, 768) or dtype != np.dtype('<f2'):
                    raise ValueError(f'{slide.name}: unexpected Kaiko token layout')
                out = np.empty((len(slide.xy), 16, 768), dtype=np.float16)
                for start in range(0, len(out), 96):
                    count = min(96, len(out) - start)
                    raw = bytearray(stream.read(count * 196 * 768 * 2))
                    tokens = torch.from_numpy(np.frombuffer(raw, '<f2').reshape(count, 196, 768))
                    out[start:start + count] = (area @ tokens.to(device).float()).half().cpu().numpy()
            pooled[slide.name] = out
    return pooled


def pca_moments(slides, pooled, device):
    """Accumulate equal-slide raw moments per patient, so donor deletion is exact."""
    multiplicity = Counter(s.patient for s in slides)
    moments = {}
    for slide in slides:
        mean = torch.zeros(768, device=device)
        second = torch.zeros(768, 768, device=device)
        cls = torch.as_tensor(slide.embeddings, device=device)
        for x, mass in ((cls, .5), (pooled[slide.name].reshape(-1, 768), .5)):
            chunks = x.split(8192) if torch.is_tensor(x) else np.array_split(x, max(1, len(x) // 8192 + 1))
            for chunk in chunks:
                z = torch.as_tensor(chunk, device=device).float()
                weight = mass / (len(x) * multiplicity[slide.patient])
                mean += weight * z.sum(0)
                second.addmm_(z.T, z, alpha=weight)
        a, b = moments.get(slide.patient, (0, 0))
        moments[slide.patient] = a + mean, b + second
    return moments


def fit_pca(moments, patients, width=32):
    patients = sorted(patients)
    mean, second = (torch.stack(items).mean(0) for items in zip(*(moments[p] for p in patients)))
    cov = (second - mean[:, None] * mean).cpu().numpy().astype(np.float64)
    values, vectors = eigh(cov, subset_by_index=(len(cov) - width, len(cov) - 1))
    vectors *= np.sign(vectors[np.abs(vectors).argmax(0), np.arange(width)])
    axes = vectors[:, ::-1].copy() / np.sqrt(np.maximum(values[::-1], 1e-5))
    return mean, torch.as_tensor(axes, dtype=torch.float32, device=mean.device)


def spatial_inputs(slides, pooled, pca, geometry):
    """Project CLS and all regional tokens through the same fitted PCA."""
    mean, axes = pca
    output = {}
    for s in slides:
        cls = (torch.as_tensor(s.embeddings, device=mean.device) - mean) @ axes
        regions = (torch.as_tensor(pooled[s.name], device=mean.device).float() - mean) @ axes
        nn, facing = geometry[s.name]
        output[s.name] = (cls, regions, nn, facing)
    return output


def geometry_inputs(slides, device):
    grid = np.stack(np.meshgrid(np.arange(4) - 1.5, np.arange(4) - 1.5), -1).reshape(16, 2)
    result = {}
    for slide in slides:
        nn = neighbors(slide.xy, 8)
        direction = slide.xy[nn[:, :6]] - slide.xy[:, None]
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(1e-8)
        facing = np.maximum(0, direction @ grid.T) ** 4
        facing /= facing.sum(-1, keepdims=True)
        result[slide.name] = (torch.as_tensor(nn, device=device),
                              torch.as_tensor(facing, dtype=torch.float32, device=device))
    return result


def slide_graph(slide):
    mask = np.ones(len(slide.xy), dtype=bool) if slide.paired is None else slide.paired
    return physical_edges(neighbors(slide.xy[mask], 6), slide.embeddings[mask])


def hvg_moments(slide):
    x = slide.counts
    return x.sum(0, dtype=np.float64), np.einsum('ij,ij->j', x, x, dtype=np.float64)


def rank_hvg(slides, moments, device, size=250):
    """Seurat v3 VST on raw training counts, with degree-2 LOESS and upper clip."""
    genes = np.array(sorted(set.intersection(*(set(s.genes) for s in slides))))
    n = sum(len(s.counts) for s in slides)
    sums, squares = np.zeros(len(genes)), np.zeros(len(genes))
    columns = {}
    for s in slides:
        index = {g: i for i, g in enumerate(s.genes)}
        cols = np.array([index[g] for g in genes])
        columns[s.name] = cols
        m1, m2 = moments[s.name]
        sums += m1[cols]
        squares += m2[cols]
    mean = sums / n
    variance = (squares - sums * mean) / (n - 1)
    keep = variance > 0
    trend = loess(np.log10(mean[keep]), np.log10(variance[keep]), span=.3, degree=2)
    trend.fit()
    expected = np.ones(len(genes))
    expected[keep] = 10 ** trend.outputs.fitted_values
    avg = torch.as_tensor(mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(expected ** .5, dtype=torch.float32, device=device)
    score = torch.zeros_like(avg)
    for s in slides:
        x = torch.as_tensor(s.counts[:, columns[s.name]].astype(np.float32), device=device)
        score += ((x - avg) / std).clamp_max(n ** .5).square().sum(0)
    order = np.lexsort((genes, -np.where(keep, score.cpu().numpy(), -np.inf)))
    if keep.sum() < size:
        raise ValueError('Insufficient variable genes in the training patients')
    return genes[order[:size]].tolist()


def symbol_map(folder: Path):
    with gzip.open(folder / 'GSE96583_batch2.genes.tsv.gz', 'rt', encoding='utf-8') as stream:
        pairs = [line.rstrip('\n').split('\t') for line in stream]
    ids, symbols = (Counter(values) for values in zip(*pairs))
    return {g: s for g, s in pairs if s and ids[g] == symbols[s] == 1}


def native_targets(slides, panel, device, *, training=True):
    values = {}
    for slide in slides:
        counts, available = panel_counts(slide, panel)
        if training and not available.all():
            raise ValueError(f'{slide.name}: training panel is incomplete')
        depth = torch.as_tensor(slide.library.astype(np.float32), device=device)
        count = torch.as_tensor(counts, device=device)
        truth = torch.log1p(1e4 * count / depth.clamp_min(1)[:, None])
        mask = torch.as_tensor(available, device=device)
        if not available.all():
            full = truth.new_full((len(truth), len(panel)), float('nan'))
            full[:, mask] = truth
            truth = full
        values[slide.name] = (truth, count, depth) if training else (truth, mask)
    return values


def assay_truth(slide, panel, symbols):
    mapping = None
    if slide.paired is not None:
        measured = set(slide.genes)
        mapping = {g: g if g in measured else symbols.get(g.split('.')[0]) for g in panel}
        used = Counter(mapping.values())
        mapping = {g: s for g, s in mapping.items() if used[s] == 1}
    counts, available = panel_counts(slide, panel, mapping)
    return logcpm(counts, slide.library), available
