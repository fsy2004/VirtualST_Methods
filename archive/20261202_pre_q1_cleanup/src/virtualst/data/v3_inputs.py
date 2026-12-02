"""Read-only local feature, panel, and independent reference inputs for V3 Step 1."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from itertools import chain
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import mmread
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from virtualst.data.loaders import Slide, read_json, read_tsv_counts, require


def load_step1_cohorts(root, datasets):
    """Open the aligned caches and the four previously identified disjoint donors."""
    spec = datasets['STNet']
    counts_dir, embeddings = (root / spec[k] for k in ('counts_dir', 'kaiko_embeddings_dir'))
    stnet = []
    for path in sorted(counts_dir.glob('*/counts.json')):
        row, name = read_json(path), path.parent.name
        counts = np.load(path.with_suffix('.npy'), mmap_mode='r', allow_pickle=False)
        with np.load(embeddings / f'{name}.npz', allow_pickle=False) as cache:
            ids, xy, x = (cache[k] for k in ('spot_ids', 'xy', 'embeddings'))
            identity = str(cache['patient_id'].item()), str(cache['section_id'].item())
            encoder = json.loads(cache['provenance_json'].item())['model_weight_local_sha256']
        genes = tuple(row['gene_ids'])
        require(identity == (row['patient'], name) and ids.tolist() == row['retained_spot_ids']
                and counts.shape == (len(ids), len(genes)) and counts.dtype == np.uint32,
                f'{name}: aligned frozen counts and H&E')
        stnet.append(Slide(name, identity[0], genes, counts, x, xy, ids,
                           counts.sum(axis=1, dtype=np.int64), {'encoder_weight_sha256': encoder}))

    spec = datasets['HER2ST']
    embeddings = root / spec['kaiko_embeddings_dir']
    encoder = read_json(embeddings / 'receipt.json')['weight_sha256']
    external = []
    for name in ('A1', 'B1', 'C1', 'D1'):
        folder = root / spec['b1_raw_dir'] if name == 'B1' else root / spec['raw_sections_dir'] / name
        image, = folder.glob('*.jpg')
        donor = re.search(r'\d{4,}', image.name).group()
        genes, count_ids, counts = read_tsv_counts(folder / f'{name}.tsv.gz')
        with np.load(embeddings / f'{name}.npz', allow_pickle=False) as cache:
            ids, xy, x = (cache[k] for k in ('spot_ids', 'pixel_xy', 'embeddings'))
        lookup = {key: i for i, key in enumerate(count_ids)}
        paired = np.isin(ids, count_ids)
        require(paired.sum() == len(count_ids), f'{name}: counts without matching H&E')
        counts = counts[[lookup[key] for key in ids[paired]]]
        external.append(Slide(name, donor, genes, counts, x, xy, ids,
                              counts.sum(axis=1, dtype=np.int64),
                              {'encoder_weight_sha256': encoder, 'image': image.name}, paired))
    return stnet, external


def frozen_moments(slides, path, device):
    """Reduce the cached, full 14x14 Kaiko patch-token grid in native feature space."""
    # Fractional overlap with the middle half on each axis gives the central four
    # equal-area cells of a 4x4 grid, including half patches at the boundaries.
    i = np.arange(14)
    inside = np.maximum(0, np.minimum(i + 1, 10.5) - np.maximum(i, 3.5))
    center_weight = torch.as_tensor(np.outer(inside, inside).ravel() / 49,
                                    device=device, dtype=torch.float32)
    features, provenance = {}, {}
    with ZipFile(path) as archive, torch.inference_mode():
        for slide in slides:
            with archive.open(f'{slide.name}/identity.npy') as stream:
                identity = json.loads(np.lib.format.read_array(stream, allow_pickle=False).item())
            require(identity['spots'] == slide.spot_ids.tolist() and identity['xy'] == slide.xy.tolist()
                    and identity['weight'] == slide.audit['encoder_weight_sha256'],
                    f'{slide.name}: frozen feature alignment')
            with archive.open(f'{slide.name}/tokens.npy') as stream:
                version = np.lib.format.read_magic(stream)
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = reader(stream)
                require(not fortran and dtype == np.dtype('<f2') and shape == (len(slide.xy), 196, 768),
                        f'{slide.name}: frozen token shape/type')
                local, contrast = [], []
                for start in range(0, shape[0], 96):
                    rows = min(96, shape[0] - start)
                    chunk = bytearray(stream.read(rows * 196 * 768 * dtype.itemsize))
                    tokens = torch.from_numpy(np.frombuffer(chunk, dtype).reshape(rows, 196, 768))
                    tokens = tokens.to(device=device, dtype=torch.float32)
                    variance, mean = torch.var_mean(tokens, dim=1, correction=0)
                    center = center_weight @ tokens
                    local.append(torch.cat((mean, variance.sqrt()), dim=1).cpu().numpy())
                    contrast.append(((4 / 3) * (center - mean)).cpu().numpy())
                require(not stream.read(1), f'{slide.name}: extra token values')
            blocks = (slide.embeddings, np.concatenate(local), np.concatenate(contrast))
            require(all(np.isfinite(block).all() for block in blocks), f'{slide.name}: frozen feature values')
            features[slide.name] = blocks
            provenance[slide.name] = dict(crop_pixels=identity['crop'])
    return features, provenance


def fold_pca(features, fit, query, device):
    """Patient-equal weighted, centered covariance PCA in three full-channel blocks."""
    patient_size = Counter(s.patient for s in fit for _ in s.xy)
    weight = np.concatenate([np.full(len(s.xy), 1 / (len(patient_size) * patient_size[s.patient]))
                             for s in fit]).astype(np.float32)
    weight = torch.as_tensor(weight, device=device)
    answer = defaultdict(list)
    for block, width in enumerate((128, 128, 64)):
        matrix = np.concatenate([features[s.name][block] for s in fit])
        x = torch.as_tensor(matrix, device=device)
        mean = weight @ x
        z = (x - mean) * weight.sqrt()[:, None]
        cov = (z.T @ z).cpu().numpy().astype(np.float64)
        with threadpool_limits(limits=4, user_api='blas'):
            _, vectors = eigh(cov, subset_by_index=(len(cov) - width, len(cov) - 1))
        vectors = vectors[:, ::-1].copy()
        vectors *= np.sign(vectors[np.abs(vectors).argmax(0), np.arange(width)])
        axes = torch.as_tensor(vectors, device=device, dtype=torch.float32)
        for slide in chain(fit, query):
            features_t = torch.as_tensor(features[slide.name][block], device=device)
            answer[slide.name].append(((features_t - mean) @ axes).cpu().numpy())
    return {name: np.concatenate(blocks, axis=1) for name, blocks in answer.items()}


def rank_panel(fit, totals):
    common = set.intersection(*(set(s.genes) for s in fit))
    summed = Counter()
    for slide in fit:
        summed.update(totals[slide.name])
    return sorted(common, key=lambda gene: (-summed[gene], gene))


def panel_counts(slide, panel, symbols=None):
    lookup = {gene: i for i, gene in enumerate(slide.genes)}
    genes = panel if symbols is None else [symbols.get(gene) for gene in panel]
    available = np.array([gene in lookup for gene in genes], dtype=bool)
    columns = [lookup[gene] for gene in genes if gene in lookup]
    return slide.counts[:, columns].astype(np.float32), available


def logcpm(counts, depth):
    return np.log1p(counts * (10_000 / np.maximum(depth, 1))[:, None])


def gse96583_profiles(folder):
    """Build unit-norm public gene profiles across patient-by-cell-type-by-condition groups."""
    with gzip.open(folder / 'GSE96583_batch2.genes.tsv.gz', 'rt', encoding='utf-8') as stream:
        genes, symbols = zip(*(line.rstrip('\n').split('\t') for line in stream))
    gene_frequency, symbol_frequency = Counter(genes), Counter(symbols)
    crosswalk = {g: s for g, s in zip(genes, symbols)
                 if s and gene_frequency[g] == symbol_frequency[s] == 1}
    with gzip.open(folder / 'GSE96583_batch2.total.tsne.df.tsv.gz', 'rt', encoding='utf-8') as stream:
        require(next(stream).strip().split('\t') == ['tsne1', 'tsne2', 'ind', 'stim', 'cluster', 'cell', 'multiplets'],
                'GSE96583 annotation schema')
        labels = {r[0]: (r[3], r[6], r[4], r[7]) for r in (line.rstrip('\n').split('\t') for line in stream)}
    map_path = folder / 'declared_stim_barcode_map.tsv'
    with map_path.open(encoding='utf-8', newline='') as stream:
        stim_map = {r['raw_barcode']: r['annotation_barcode']
                    for r in csv.DictReader(stream, delimiter='\t') if r['condition'] == 'stim'}
    profiles, strata, assigned = [], [], []
    for index, (sample, condition) in enumerate((('GSM2560248', 'ctrl'), ('GSM2560249', 'stim')), 1):
        with gzip.open(folder / f'{sample}_barcodes.tsv.gz', 'rt', encoding='utf-8') as stream:
            barcodes = stream.read().splitlines()
        if condition == 'stim':
            barcodes = [stim_map[b] for b in barcodes]
        assigned.extend(barcodes)
        descriptors = [labels[b] for b in barcodes]
        require(all(r[2] == condition for r in descriptors), 'GSE96583 condition alignment')
        groups = sorted({r[:3] for r in descriptors if r[3] == 'singlet' and 'NA' not in r[:2]})
        lookup = {r: i for i, r in enumerate(groups)}
        keep = [(i, lookup[r[:3]]) for i, r in enumerate(descriptors) if r[3] == 'singlet' and r[:3] in lookup]
        row, column = np.array(keep).T
        groups_matrix = csr_matrix((np.ones(len(row)), (row, column)), shape=(len(barcodes), len(groups)))
        with threadpool_limits(limits=4), gzip.open(folder / f'{sample}_2.{index}.mtx.gz', 'rb') as stream:
            matrix = mmread(stream).tocsr()
        require(matrix.shape == (len(genes), len(barcodes)), 'GSE96583 matrix dimensions')
        bulk = (matrix @ groups_matrix).toarray().T
        profiles.append(logcpm(bulk, bulk.sum(axis=1)))
        strata.extend(groups)
    require(assigned == list(labels), 'GSE96583 verified barcode order')
    z = np.concatenate(profiles).T
    donor_counts = Counter(r[0] for r in strata)
    weights = np.array([1 / (len(donor_counts) * donor_counts[r[0]]) for r in strata])
    z = (z - (z @ weights)[:, None]) * np.sqrt(weights)
    norm = np.linalg.norm(z, axis=1)
    z /= np.maximum(norm, 1e-12)[:, None]
    vectors = {g: z[i] for i, g in enumerate(genes) if gene_frequency[g] == 1 and norm[i] > 1e-12}
    return vectors, crosswalk, dict(donors=sorted(donor_counts), strata=len(strata), varying_genes=len(vectors))
