"""Run P7 with frozen STNet folds and A1–D1 HER2ST transfer."""

import os

THREAD_KEYS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
os.environ.update(dict.fromkeys(THREAD_KEYS, '1'))

import argparse
import hashlib
import json
import multiprocessing as mp
import pickle
import runpy
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from virtualst.data.loaders import distribution, read_json
from virtualst.pilots import p7_slope_shift as P7
from virtualst.pilots.p4_poststrat_count import EXTERNAL, WeightedRidge, bootstrap, slide_weights
from virtualst.pilots.p6_token_paradigms import (
    fit_pca, grid_energy, median_bandwidth, neighborhood, rff_embedding, spot_quantiles,
    token_histograms, training_rows,
)

P6 = SimpleNamespace(**runpy.run_path(str(ROOT / 'scripts/11_pilot_p6_token_paradigms.py')))
P5 = P6.P5
os.environ.update(dict.fromkeys(THREAD_KEYS, '1'))

BASE, L1 = P6.BASE, P6.L1
TAIL = ('BC23270', 'BC23895', 'BC23506', 'BC23269', 'BC23450', 'BC23288')
A4 = ('Linear_Ridge', 'Clipped_Ridge', 'Bounded_Additive', 'HistGBM_GroupES')
B = ('B1a_StableSlope', 'B1b_REMA', 'B2_SUPPORT', 'B2_ClipOnly', 'B3_AMP', 'B4_VC_EB')
RIDGE = (.01, .1, 1., 10.)
STABLE = [(rank, lam, reg) for rank in (8, 32) for lam in RIDGE for reg in (0., .5, 1., 2., 5.)]
OUTPUT = ROOT / 'results/pilot_p7_slope_shift'
WORK = ROOT / 'work/tmp'
CACHE = WORK / 'p7_compact_tokens_cache.npz'
CAP = 3_500_000_000
PROBE_STEPS = (20, 50, 100)
INNER_BASE = dict(cgl=(8., 10.), slide_alpha=1000., spatial_alpha=10.)
ASSUMPTIONS = {
    'Assay and scoring': 'P5/P6 native log1p CPM, masked top250_mean panels, 5 fissions, ordered Top-8 axes and patient moment aggregation. P5 transfer uses the first-fold loading restricted to 125 genes.',
    'Folds and seed': 'P5 outer 5 at 42, with 18–19 source patients; historical 3 inner at 42+fold for L1 replay and StableSlope; an additional 5-way split at 42+fold for ensembles and amplitude. Token projection uses 419; per-fold diagnostics use 419+100×fold; patient bootstrap and Mantel use 1729.',
    'Shared level': 'Each outer CGL prediction supplies the slide mean for every P7 arm. The historical 0.41083 is the STNet between-slide MSE, not a per-slide offset. External models are averaged after gene alignment.',
    'Token storage': 'The on-disk float16 64D per-token projection is transient. Cache stores float32 768D mean/SD, projected mean and quantiles, grid roughness, fold histograms as uint8 counts, and float32 frozen probe RFF axes.',
    'A1': 'Within-section moments are spot×observed-gene weighted inside patient. Polar stretch is from the raw cross-covariance. Report proper plane angles and the reflection flag separately.',
    'A2': 'Twenty iid Gaussian and twenty within-section graph spectral sign randomizations per fold on identical spots, weights and rank. The spatial null preserves every Laplacian spectral cross-moment. Use the larger mean null for the pivot.',
    'A3': 'Use all 65 unordered pairs in both directions, training half-A residual ridge, lambda 0.1, with patient-first averaging. Each control uses one morphology-matched training section and the paired source spot count, sampling with replacement only if no training section is large enough. Use 999 two-sided joint patient permutations of symmetric raw transfer FEVE.',
    'A4': 'Direct half-A program heads with penalty 0.1; additive uses three interior hinges per feature. Tree rounds 20/50/100 selected on the first frozen grouped inner holdout with train-only axes and features. Constituent heads use the outer fold’s fixed probe and program coordinates after tuning.',
    'B1': 'StableSlope tunes shared rank 8/32, ridge and variance penalty by grouped residual MSE. REMA uses 32D, lambda 0.01, and per-program multivariate random effects with section-cluster sampling covariance.',
    'B2': '32D training CLS PCA for unlabeled hard anchors, three tail axes, patient-balanced 2/98% support and 32-spot minimum. ClipOnly is the clipped probe head with 0.5/99.5% feature and response support.',
    'B3': 'Five OOF L1 fits estimate patient fission alpha. Two nonnegative slopes on dispersion and regularized Mahalanobis distance, fixed alpha=1 at the training median, clipped to [0.2, 1.5].',
    'B4': 'Fixed seed-419 token coordinates, local ridge 0.1, empirical Bayes shrinkage, eta=0.5 and effective neighbors ≥8. Fold-local Mantel or LOPO superiority over both controls gates deployment. Gated-Off folds use Base. Global A3 is descriptive.',
    'Decision endpoints': 'Compare against L1 except A4 rescue against its same-input linear head. Tail rescue requires D1 ≥2 pp, all other external patients nonnegative and ≥2 fewer negative STNet patients. Encoder admission requires ≥3 pp on the same fixed 2,000 spots.',
}


def read_references():
    return tuple(read_json(ROOT / path) for path in (
        'results/pilot_p1_enrichment.json', 'results/probe_deft_fission.json',
        'results/stage2a_morphofield.json', 'DATA_MANIFEST.json'))


def token_paths(manifest):
    return [ROOT / manifest['datasets'][c].get('patch_moments', path)
            for c, path in zip(('STNet', 'HER2ST'), P6.TOKEN_PATHS)]


def preflight(paths, p1):
    """Inspect only ZIP directories and NPY headers, with no token payload pass."""
    expected = [{s for fold in p1['folds'] for s in fold['test_slides']}, set(EXTERNAL)]
    sizes = []
    for path, names in zip(paths, expected):
        with ZipFile(path) as arc:
            infos = [x for x in arc.infolist() if x.filename.endswith('/tokens.npy')]
            if len(infos) != len(names) or {x.filename.split('/')[0] for x in infos} != names:
                raise ValueError(f'{path.name}: frozen token inventory mismatch')
            total = 0
            for info in infos:
                with arc.open(info) as f:
                    shape, fortran, dtype = token_header(f)
                    if shape[1:] != (196, 768) or fortran or dtype != np.dtype('<f2'):
                        raise ValueError(f'{info.filename}: token schema mismatch')
                    total += shape[0]
            sizes.append(total)
    if sizes != [30187, 1129]:
        raise ValueError(f'Unexpected H&E spot inventory: {sizes}')
    return sizes


def token_header(f):
    version = np.lib.format.read_magic(f)
    read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    return read[version](f)


def layouts(slides):
    end = np.r_[0, np.cumsum([len(s.xy) for s in slides])]
    return [slice(int(a), int(b)) for a, b in zip(end[:-1], end[1:])]


def peak(label):
    value = P5.peak_bytes()
    if value >= CAP:
        raise MemoryError(f'{label}: main peak working set {value / 1e9:.3f} GB exceeds cap')
    return value


def prepare_stnet(p1, prior, stage, manifest, scratch):
    st, ext = P5.load_slides(p1, manifest)
    plan = P5.make_plan(st, p1, stage['STNet'])
    for fold, old in zip(plan, prior['folds']):
        fold['matched'] = old['choices'][P5.MATCHED]
        patients = np.asarray([s.patient for s in st])
        fold['ensemble'] = [
            (np.flatnonzero(np.isin(patients, a)).tolist(), np.flatnonzero(np.isin(patients, b)).tolist())
            for a, b in P5.patient_folds(fold['train_patients'], 5, 42 + fold['fold'])
        ]
    gene_union = sorted(set().union(*(set(f['genes']) | set().union(*(set(g) for _, _, g in f['inner']))
                                       for f in plan)))
    native, libraries = {}, defaultdict(list)
    for i, s in enumerate(st):
        native[s.name] = dict(patient=s.patient, shape=s.counts.shape,
                              zero_fraction=1 - np.count_nonzero(s.counts) / s.counts.size,
                              library=distribution(s.library))
        libraries[s.patient].append(s.library)
        assay = P5.prepare_assay(s, gene_union)
        with (scratch / f'assay_{i}.pkl').open('wb') as f:
            pickle.dump(tuple(vars(assay).values()), f, protocol=5)
        s.counts = None
        peak('STNet fission')
    with (scratch / 'slides.pkl').open('wb') as f:
        pickle.dump(st + ext, f, protocol=5)
    return st + ext, plan, dict(panel_union=gene_union, native=native,
                               patient_library={p: distribution(np.concatenate(v)) for p, v in libraries.items()})


def fingerprint(paths, slides, plan):
    provenance = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    identity = [(s.name, s.patient, s.spot_ids.tolist(), s.xy.tolist(),
                 s.audit['encoder_weight_sha256']) for s in slides]
    sources = [Path(__file__), ROOT / 'scripts/11_pilot_p6_token_paradigms.py',
               ROOT / 'src/virtualst/pilots/p6_token_paradigms.py']
    abi = [np.__version__, __import__('sklearn').__version__]
    value = hashlib.sha256(json.dumps([provenance, identity, plan, abi]).encode())
    for source in sources:
        value.update(source.read_bytes())
    return value.hexdigest()


def stream_tokens(paths, slides, scratch):
    """One archive-order decode, at most 32 raw spots at a time."""
    blocks = layouts(slides)
    n = blocks[-1].stop
    shapes = dict(projected=(n, 196, 64), moments=(n, 1536), projected_mean=(n, 64),
                  quantile=(n, 320), grid=(n, 1))
    arrays = {k: np.lib.format.open_memmap(scratch / f'{k}.npy', mode='w+', shape=shape,
                                          dtype=np.float16 if k == 'projected' else np.float32)
              for k, shape in shapes.items()}
    projection = np.linalg.qr(np.random.default_rng(419).normal(size=(768, 64)))[0].astype(np.float32)
    lookup = {s.name: (s, b) for s, b in zip(slides, blocks)}
    audit = {}
    for path, group in zip(paths, (slides[:-len(EXTERNAL)], slides[-len(EXTERNAL):])):
        names = {s.name for s in group}
        with ZipFile(path) as archive:
            entries = [r for r in archive.infolist() if r.filename.endswith('/tokens.npy')]
            if len(entries) != len(names) or {r.filename.split('/')[0] for r in entries} != names:
                raise ValueError(f'{path.name}: unexpected frozen token members')
            for entry in sorted(entries, key=lambda r: r.header_offset):
                name = entry.filename.split('/')[0]
                slide, block = lookup[name]
                with archive.open(entry) as f:
                    shape, order, dtype = token_header(f)
                    if shape != (len(slide.xy), 196, 768) or order or dtype != np.dtype('<f2'):
                        raise ValueError(f'{name}: unexpected frozen token schema')
                    for offset in range(0, shape[0], 32):
                        size = min(32, shape[0] - offset)
                        rows = slice(block.start + offset, block.start + offset + size)
                        z = np.frombuffer(f.read(size * 196 * 768 * dtype.itemsize), dtype)
                        z = z.astype(np.float32).reshape(size, 196, 768)
                        if not np.isfinite(z).all():
                            raise ValueError(f'{name}: nonfinite token')
                        low = (z.reshape(-1, 768) @ projection).reshape(size, 196, 64)
                        arrays['projected'][rows] = low
                        low = arrays['projected'][rows].astype(np.float32)
                        arrays['moments'][rows] = np.column_stack((z.mean(1), z.std(1)))
                        arrays['projected_mean'][rows] = low.mean(1)
                        arrays['quantile'][rows] = spot_quantiles(low)
                        arrays['grid'][rows, 0] = grid_energy(low)
                    if f.read(1):
                        raise ValueError(f'{name}: trailing token bytes')
                with archive.open(f'{name}/identity.npy') as f:
                    identity = json.loads(np.lib.format.read_array(f, allow_pickle=False).item())
                if (identity['spots'] != slide.spot_ids.tolist() or identity['xy'] != slide.xy.tolist()
                        or identity['weight'] != slide.audit['encoder_weight_sha256']):
                    raise ValueError(f'{name}: token identity mismatch')
        audit[path.name] = dict(member_reads=len(entries), raw_bytes=sum(x.file_size for x in entries))
        peak(f'Token archive {path.name}')
        print(f'P7 streamed {path.name}', flush=True)
    for a in arrays.values():
        a.flush()
    return audit


def partitions(fold, external):
    train, test = fold['train'], fold['test']
    seed = 419 + 100 * fold['fold']
    yield 'outer', train, test + external, seed, True
    for j, (ti, vi, _) in enumerate(fold['inner'], 1):
        yield f'tune{j}', ti, vi, seed + j, j == 1
    for j, (ti, vi) in enumerate(fold['ensemble'], 1):
        yield f'ens{j}', ti, vi + test + external, seed + 10 + j, False


def fold_cache(scratch, fold):
    """Reproduce fold-specific dictionary/RFF maps, fit exclusively on admitted H&E."""
    from sklearn.cluster import MiniBatchKMeans

    with (scratch / 'slides.pkl').open('rb') as f:
        slides = pickle.load(f)
    external = list(range(len(slides) - len(EXTERNAL), len(slides)))
    blocks = layouts(slides)
    slices = {s.name: b for s, b in zip(slides, blocks)}
    tokens = np.load(scratch / 'projected.npy', mmap_mode='r', allow_pickle=False)
    stem = f'f{fold["fold"]}'
    for name, train, query, seed, probe in partitions(fold, external):
        training_rows([s.patient for s in slides], train, query)
        rng = np.random.default_rng(seed)
        sample = P6.sample_tokens(tokens, slices, slides, train, rng)
        centers = P6.fit_dictionary(sample, seed, MiniBatchKMeans)
        sigma = median_bandwidth(sample, rng) if probe else None
        if probe:
            frequency = np.random.default_rng(419).standard_normal((64, 512), dtype=np.float32) / sigma
            phase = np.random.default_rng(420).uniform(0, 2*np.pi, size=512).astype(np.float32)
        selected = train + query
        selected_blocks = layouts([slides[i] for i in selected])
        n = selected_blocks[-1].stop
        hist = np.empty((n, 64), dtype=np.uint8)
        rff = np.empty((n, 512), dtype=np.float32) if probe else None
        for i, output in zip(selected, selected_blocks):
            block = tokens[blocks[i]]
            for a in range(0, len(block), 32):
                z = block[a:a+32].astype(np.float32)
                rows = slice(output.start + a, output.start + a + len(z))
                hist[rows] = np.rint(token_histograms(z, centers) * 196).astype(np.uint8)
                if probe:
                    rff[rows] = rff_embedding(z, frequency, phase)
        np.save(scratch / f'{stem}_{name}_hist.npy', hist, allow_pickle=False)
        if probe:
            _, weights = P6.slide_and_spot_weights(slides, train)
            pca = fit_pca(rff[:len(weights)], weights, 96)
            np.save(scratch / f'{stem}_{name}_rff.npy', pca(rff)[:, :48].copy(), allow_pickle=False)
    return fold['fold']


def prepare_cache(pool, paths, slides, plan, scratch):
    key = fingerprint(paths, slides, plan)
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as previous:
            if previous['fingerprint'].item() == key:
                return dict(hit=True, bytes=CACHE.stat().st_size, fingerprint=key)
    audit = stream_tokens(paths, slides, scratch)
    for task in as_completed([pool.submit(fold_cache, scratch, fold) for fold in plan]):
        print(f'P7 compact feature fold {task.result()}/5 ready', flush=True)
    files = [p for p in scratch.glob('*.npy') if p.name != 'projected.npy']
    sources = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False) for p in files}
    partial = scratch / CACHE.name
    np.savez_compressed(partial, fingerprint=key, **sources)
    sources.clear()
    partial.replace(CACHE)
    (scratch / 'projected.npy').unlink()
    peak('Compact cache publication')
    return dict(hit=False, bytes=CACHE.stat().st_size, fingerprint=key, archives=audit)


def features(slides, train, query, geometry, primitive, bank, stem, use_probe=False):
    """P6 L1 and optional probe features reconstructed from compact statistics."""
    ids = train + query
    blocks = layouts([slides[i] for i in ids])
    all_blocks = primitive['blocks']
    hist = bank[stem + '_hist'].astype(np.float32) / 196
    _, w = P6.slide_and_spot_weights(slides, train)
    neighbors = geometry[-1]
    moment = primitive['moments']
    pca = fit_pca(np.concatenate([moment[all_blocks[i]] for i in train]), w, 96)
    within = {i: P7.center(np.column_stack((P7.center(neighborhood(hist[b], neighbors[i])),
                                           neighborhood(pca(moment[all_blocks[i]]), neighbors[i]))))
              for i, b in zip(ids, blocks)}
    means = {i: {L1: np.r_[hist[b].mean(0), moment[all_blocks[i]].mean(0)]}
             for i, b in zip(ids, blocks)}
    probe = {}
    if use_probe:
        cls_fit = fit_pca(np.concatenate([slides[i].embeddings for i in train]), w, 48)
        quant = primitive['quantile'][:, :160]
        quant_fit = fit_pca(np.concatenate([quant[all_blocks[i]] for i in train]), w, 32)
        morph = primitive['projected_mean']
        morph_fit = fit_pca(np.concatenate([morph[all_blocks[i]] for i in train]), w, 4, False)
        rr = bank[stem + '_rff']
        for i, b in zip(ids, blocks):
            source = all_blocks[i]
            xy = morph_fit(morph[source])
            percentile = (P5.ranks(xy[neighbors[i]].mean(1)[:, 0]) - .5) / len(xy) - .5
            probe[i] = np.column_stack((P7.center(cls_fit(slides[i].embeddings)), P7.center(hist[b]),
                                        P7.center(rr[b]), P7.center(quant_fit(quant[source])),
                                        P7.center(primitive['grid'][source]), percentile)).astype(np.float32)
    return SimpleNamespace(mean=means, within={i: {L1: v} for i, v in within.items()}, probe=probe)


def base_model(slides, train, query, y, geometry, choices, include_matched=False):
    """Use P6 weights and exact CGL slide level with one shared design factorization."""
    context, means, _, _, _ = geometry
    weights = slide_weights([slides[i].patient for i in train])
    means_y = np.stack([v.mean(0) for v in y])
    fit = P5.WithinDesign([context[i] for i in train], [P7.center(v) for v in y])
    # P5 exact CGL has a distinct full-slide standardization and is needed only for levels.
    levels = P5.exact_cgl(slides, train, query, y, weights, choices['cgl'])
    b = fit.ridge(choices['spatial_alpha'])
    base = {i: levels[i].mean(0) + P7.center(context[i] @ b) for i in query}
    matched = {}
    if include_matched:
        beta, bias = fit.cgl(means[train], means_y, weights, *choices['matched'])
        matched = {i: levels[i].mean(0) + P7.center(context[i] @ beta) for i in query}
    return base, matched


def half_program(assay, genes, axes, seed=0):
    cols = assay.columns(genes)
    keep = cols >= 0
    return P7.center(assay.halves[seed, 0][:, cols[keep]] @ axes[keep])


def validation_loss(slides, ids, target, pred):
    errors = defaultdict(lambda: np.zeros(2))
    for i in ids:
        err = target[i] - pred[i]
        finite = np.isfinite(err)
        errors[slides[i].patient] += [np.sum(err[finite] ** 2), finite.sum()]
    return sum(a / b for a, b in errors.values())


def pca_blocks(blocks, train, ids, weights, rank):
    fit = fit_pca(np.concatenate([blocks[i] for i in train]), weights, rank)
    return {i: fit(blocks[i]).astype(float) for i in ids}


def low_token(primitive, slides, train, query):
    _, w = P6.slide_and_spot_weights(slides, train)
    blocks = {i: primitive['projected_mean'][primitive['blocks'][i]] for i in train + query}
    low = pca_blocks(blocks, train, train + query, w, 32)
    return {i: P7.center(x) for i, x in low.items()}


def base_program(base, assays, ids, genes, axes):
    return {i: P7.center(base[i][:, (keep := assays[i].columns(genes) >= 0)]) @ axes[keep]
            for i in ids}


def one_ridge(x, y, w, alpha=.1):
    return next(WeightedRidge(x, y, w, intercept=False).path((alpha,)))[0]


def hist_predictions(x, y, weights, query, stages, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor

    results = {s: np.empty((len(query), y.shape[1])) for s in stages}
    for pc in range(y.shape[1]):
        model = HistGradientBoostingRegressor(
            max_iter=max(stages), learning_rate=.075, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1., early_stopping=False, random_state=seed)
        model.fit(x, y[:, pc], sample_weight=weights * len(weights))
        for step, p in enumerate(model.staged_predict(query), 1):
            if step in results:
                results[step][:, pc] = p
    return results


def additive_basis(x, knots):
    d = x.shape[1]
    basis = np.empty((len(x), d * (1 + len(knots))), dtype=np.float32)
    basis[:, :d] = x
    for j, knot in enumerate(knots, 1):
        destination = basis[:, j*d:(j+1)*d]
        np.subtract(x, knot, out=destination)
        np.maximum(destination, 0, out=destination)
    return basis


def additive_ridge(x, y, weights, query, penalty=.1):
    """Bounded hinge basis with a matrix-free weighted ridge solve for wide designs."""
    knots = np.quantile(x, (.25, .5, .75), axis=0).astype(np.float32)
    design = additive_basis(x, knots)
    w = np.asarray(weights, dtype=np.float32)
    mu = w @ design
    design -= mu
    scale = np.sqrt(np.einsum('n,nd,nd->d', w, design, design))
    scale[scale < 1e-8] = 1
    design /= scale
    design *= np.sqrt(w[:, None])
    rhs = (design.T @ (y.astype(np.float32) * np.sqrt(w[:, None]))).astype(np.float64)
    if design.shape[1] <= 1024:
        gram = (design.T @ design).astype(np.float64)
        gram.flat[::len(gram)+1] += penalty
        beta = np.linalg.solve(gram, rhs).astype(np.float32)
    else:
        beta = np.zeros_like(rhs, dtype=np.float64)
        residual = rhs.copy()
        direction = residual.copy()
        norm = np.sum(residual**2, axis=0)
        init_norm = np.maximum(norm, 1e-12)
        threshold = 1e-12 * init_norm

        def matvec(v):
            out = penalty * v
            for i in range(0, len(design), 2048):
                block = design[i:i+2048].astype(np.float64)
                out += block.T @ (block @ v)
            return out

        for _ in range(400):
            active = norm > threshold
            if not active.any():
                break
            gradient = matvec(direction)
            denom = np.sum(direction * gradient, axis=0)
            valid = active & (denom > 1e-30)
            if not valid.any():
                break
            step = np.divide(norm, denom, out=np.zeros_like(norm), where=valid)
            beta += direction * step
            residual -= gradient * step
            updated = np.sum(residual**2, axis=0)
            direction = residual + direction * np.divide(updated, norm, out=np.zeros_like(norm), where=valid)
            norm = updated
        error = rhs - matvec(beta)
        if np.any(np.sum(error**2, axis=0) > 1e-8 * init_norm):
            raise ArithmeticError('Bounded additive ridge did not converge')
    del design
    return np.concatenate([(additive_basis(query[i:i+256], knots) - mu) @ (beta / scale[:, None])
                           for i in range(0, len(query), 256)])


def a4_heads(blocks, slides, train, query, y, rounds, seed):
    _, w = P6.slide_and_spot_weights(slides, train)
    x, target = (np.concatenate([b[i] for i in train]) for b in (blocks, y))
    test = np.concatenate([blocks[i] for i in query])
    limits = np.quantile(x, (.005, .995), axis=0).astype(x.dtype)
    response = (target.min(0), target.max(0))
    train_clipped, test_clipped = np.clip(x, *limits), np.clip(test, *limits)
    pred = [test @ one_ridge(x, target, w),
            np.clip(test_clipped @ one_ridge(train_clipped, target, w), *response),
            additive_ridge(train_clipped, target, w, test_clipped)]
    del train_clipped, test_clipped
    pred.append(hist_predictions(x, target, w, test, (rounds,), seed)[rounds])
    edges = np.cumsum([len(blocks[i]) for i in query])[:-1]
    return {name: {i: P7.center(p) for i, p in zip(query, np.split(a, edges))}
            for name, a in zip(A4, pred)}



def morphology(slides, primitive):
    rng = np.random.default_rng(419)
    projection = np.linalg.qr(rng.normal(size=(slides[0].embeddings.shape[1], 32)))[0].astype(np.float32)
    cloud = [np.column_stack((s.embeddings @ projection, primitive['projected_mean'][b]))
             for s, b in zip(slides, primitive['blocks'])]
    return {i: np.r_[x.mean(0), x.std(0)].astype(float) for i, x in enumerate(cloud)}


def cloud_fit(cloud, slides, train, ids):
    z = np.stack([cloud[i] for i in train])
    w = slide_weights([slides[i].patient for i in train])
    mu = w @ z
    sd = np.sqrt(w @ (z - mu)**2)
    sd = np.where(sd > 1e-8, sd, 1)
    fitted = {i: (cloud[i] - mu) / sd for i in ids}
    reference = (z - mu) / sd
    root = np.linalg.cholesky((reference.T * w) @ reference + .2 * np.eye(z.shape[1]))
    u = np.linalg.solve(root, np.stack([fitted[i] for i in ids]).T).T
    shape = {i: np.array([np.log1p(np.mean(cloud[i][len(mu)//2:])), np.log1p(np.linalg.norm(v))])
             for i, v in zip(ids, u)}
    return fitted, shape


def fit_amplitude(summary, alpha):
    """Two-parameter nonincreasing amplitude with the training-median anchor."""
    z = np.stack(summary)
    median = np.median(z, axis=0)
    z = (z - median) / np.maximum(np.std(z, axis=0), 1e-8)
    t = 1 - np.clip(alpha, .2, 1.5)
    gram = z.T @ z + .1 * np.eye(2)
    rhs = z.T @ t
    candidates = np.array([[0, 0], [max(rhs[0] / gram[0, 0], 0), 0],
                           [0, max(rhs[1] / gram[1, 1], 0)], np.linalg.solve(gram, rhs)])
    candidates = candidates[np.all(candidates >= 0, axis=1)]
    w = min(candidates, key=lambda a: a @ gram @ a - 2 * a @ rhs)
    return median, w / np.maximum(np.std(np.stack(summary), axis=0), 1e-8)


def apply_program(base, pred, axes):
    return {i: b + (P7.center(pred[i]) - P7.center(b) @ axes) @ axes.T
            for i, b in base.items() if i in pred}


def ensemble(slides, assays, fold, query, geometry, primitive, bank, stem, strength,
             clouds, base, axes, full_probe, rounds, seed):
    genes = fold['genes']
    arms = defaultdict(list)
    amp = defaultdict(list)
    for j, (train, valid) in enumerate(fold['ensemble'], 1):
        ids = valid + query
        y = P5.train_responses(assays, train, genes)
        b, _ = base_model(slides, train, train + ids, y, geometry, fold)
        f = features(slides, train, ids, geometry, primitive, bank, f'{stem}_ens{j}')
        _, within, _ = P6.residual_heads(slides, train, ids, y, b, f, axes, strength, (L1,))
        correction = within[L1][strength[L1]['within']]
        fit = {i: b[i] + correction[i] for i in ids}
        arms['Base_Ens5'].append({i: b[i] for i in query})
        arms['L1_Ens5'].append({i: fit[i] for i in query})
        _, covariates = cloud_fit(clouds, slides, train, ids + train)
        inner_axes = P5.axes_for_programs(y, slide_weights([slides[i].patient for i in train]))
        for i in valid:
            assay = assays[i]
            cols = assay.columns(genes)
            keep = cols >= 0
            h = assay.halves[..., cols[keep]] @ inner_axes[keep]
            p = P7.center(fit[i][:, keep] @ inner_axes[keep])
            _, variance, covariance = flip_moments(p, h)
            amp[slides[i].patient].append((len(p) * keep.sum(), variance, covariance, covariates[i]))
        half = {i: half_program(assays[i], genes, axes) for i in train}
        for label, blocks in (('Base', {i: geometry[0][i] for i in train + query}),
                              ('Probe', full_probe)):
            fitted = a4_heads(blocks, slides, train, query, half, rounds[label], seed + j)
            for head, pred in fitted.items():
                arms[f'A4_{label}_{head}_Ens5'].append(apply_program(b, pred, axes))
    predictions = {k: {i: base[i].mean(0) + P7.center(np.mean([a[i] for a in v], axis=0)) for i in query}
                   for k, v in arms.items()}
    summaries, alpha = [], []
    for records in amp.values():
        ns, v, c, z = zip(*records)
        value = P7.ratio(np.average(c, weights=ns, axis=0).sum(), np.average(v, weights=ns, axis=0).sum())
        if np.isfinite(value):
            alpha.append(value)
            summaries.append(np.average(z, weights=ns, axis=0))
    mu, slope = fit_amplitude(summaries, np.array(alpha))
    _, covariates = cloud_fit(clouds, slides, fold['train'], query)
    scales = {i: float(np.clip(1 - (z - mu) @ slope, .2, 1.5)) for i, z in covariates.items()}
    attribution = {k: [bonus_row(slides[i], assays[i], genes, axes, [a[i] for a in v])
                       for i in fold['test']] for k, v in arms.items() if k.startswith('A4_')}
    return predictions, scales, dict(slopes=slope, median=mu, training_alpha=alpha), attribution


def flip_moments(pred, half):
    h = P7.center(np.asarray(half, dtype=float))
    return (np.mean(h[:, 0] * h[:, 1], axis=(0, 1)),
            np.mean(pred**2, axis=0), np.mean(pred * h.mean(axis=(0, 1)), axis=0))


def tune_fold(slides, assays, fold, geometry, primitive, bank, stem):
    l1_cost, stable_cost = defaultdict(float), defaultdict(float)
    rounds = {}
    for j, (train, valid, genes) in enumerate(fold['inner'], 1):
        seed = 419 + 100 * fold['fold'] + j
        ids = train + valid
        response = P5.train_responses(assays, train, genes)
        w, _ = P6.slide_and_spot_weights(slides, train)
        axes = P5.axes_for_programs(response, w)
        base, _ = base_model(slides, train, ids, response, geometry, INNER_BASE)
        f = features(slides, train, valid, geometry, primitive, bank, f'{stem}_tune{j}', j == 1)
        means, within, _ = P6.residual_heads(slides, train, valid, response, base, f, axes, arms=(L1,))
        truth = P5.held_responses(assays, valid, genes)
        for choice, pred in means[L1].items():
            l1_cost['mean', choice] += P6.held_loss(
                slides, valid, truth, {i: base[i] + p for i, p in zip(valid, pred)}, 'mean')
        for choice, pred in within[L1].items():
            l1_cost['within', choice] += P6.held_loss(
                slides, valid, truth, {i: base[i] + pred[i] for i in valid}, 'within')
        low = low_token(primitive, slides, train, valid)
        half = {i: half_program(assays[i], genes, axes) for i in ids}
        base_pc = base_program(base, assays, ids, genes, axes)
        residual = {i: half[i] - base_pc[i] for i in ids}
        donors = [slides[i].patient for i in train]
        for rank in (8, 32):
            g, c, groups = P7.patient_moments([low[i][:, :rank] for i in train],
                                               [residual[i] for i in train], donors)
            for _, lam, reg in (choice for choice in STABLE if choice[0] == rank):
                beta, _ = P7.stable_slopes(g, c, groups, lam, reg)
                predictions = {i: low[i][:, :rank] @ beta for i in valid}
                stable_cost[rank, lam, reg] += validation_loss(slides, valid, residual, predictions)
        if j == 1:
            _, ws = P6.slide_and_spot_weights(slides, train)
            for label, blocks in (('Base', {i: geometry[0][i] for i in ids}), ('Probe', f.probe)):
                x, y, q = (np.concatenate([arr[i] for i in selected]) for arr, selected in
                           ((blocks, train), (half, train), (blocks, valid)))
                candidates = hist_predictions(x, y, ws, q, PROBE_STEPS, seed)
                edges = np.cumsum([len(half[i]) for i in valid])[:-1]
                rounds[label] = min(candidates, key=lambda step: validation_loss(
                    slides, valid, half, {i: P7.center(a) for i, a in zip(valid, np.split(candidates[step], edges))}))
    best = lambda component: min((v, str(k), k) for (p, k), v in l1_cost.items() if p == component)[2]
    return {L1: {p: best(p) for p in ('mean', 'within')}}, min(stable_cost, key=stable_cost.get), rounds


def a1_slide(slide, assay, genes, axes, p):
    cols = assay.columns(genes)
    keep = cols >= 0
    h = assay.halves[..., cols[keep]] @ axes[keep]
    p = P7.center(slide.paired_rows(p)[:, keep].astype(float) @ axes[keep])
    s, v, c = flip_moments(p, h)
    latent = P7.center(h.astype(float)).mean(axis=(0, 1))
    return dict(patient=slide.patient, mass=len(p)*keep.sum(), signal=s, variance=v, covariance=c,
                pc_cross=p.T @ latent / len(p))


def a1_reduce(rows):
    patients = {}
    for p in sorted({r['patient'] for r in rows}):
        group = [r for r in rows if r['patient'] == p]
        def moment(key):
            return np.average([r[key] for r in group], axis=0, weights=[r['mass'] for r in group])
        moments = [moment(k) for k in ('signal', 'variance', 'covariance')]
        vals = P7.amplitude(*moments)
        vals['pooled_programs'] = P7.amplitude(*(a.sum() for a in moments))
        vals.update(P7.procrustes(moment('pc_cross')))
        patients[p] = vals
    return patients


def a2_audit(slides, assays, train, test, genes, axes, base, l1, features, cls_within, geometry, seed):
    ids = train + test
    _, ws = P6.slide_and_spot_weights(slides, train)
    designs = {i: features.within[i][L1] for i in ids}
    fit = fit_pca(np.concatenate([designs[i] for i in train]), ws, 8)
    z = {i: P7.center(fit(designs[i])) for i in ids}
    train_h = np.concatenate([P7.center(l1[i] - base[i]) @ axes for i in train])
    ref = one_ridge(np.concatenate([z[i] for i in train]), train_h, ws)
    a, b, h, signal, counts = [], [], [], [], []
    for i in test:
        cols = assays[i].columns(genes)
        keep = cols >= 0
        y = assays[i].halves[..., cols[keep]]
        p = base[i][:, keep]
        a.append(P7.center((y[:, 0].astype(float) - p) @ axes[keep]).transpose(1, 0, 2))
        b.append(P7.center((y[:, 1].astype(float) - p) @ axes[keep]).transpose(1, 0, 2))
        h.append(P7.center((l1[i][:, keep] - p) @ axes[keep]))
        halves = y @ axes[keep]
        signal.append(np.mean(P7.center(halves[:, 0]) * P7.center(halves[:, 1]), axis=(0, 1)))
        counts.append(len(p) * keep.sum())
    patients = np.array([slides[i].patient for i in test])
    sizes = np.array([len(slides[i].xy) for i in test])
    donors = np.unique(patients)
    mass = np.array([v / np.sum(np.asarray(counts)[patients == p]) / len(donors)
                     for v, p in zip(counts, patients)])
    weights = np.repeat(mass / sizes, sizes)
    aa, bb = np.concatenate(a), np.concatenate(b)
    hh = np.broadcast_to(np.concatenate(h)[:, None, :], aa.shape)
    f = np.concatenate([z[i] for i in test])
    P7.projector(f, weights, rank=8)
    result = P7.projection_decomposition(f, aa, bb, hh, weights, np.repeat(patients, sizes), ref)
    if np.max(np.abs(result['q'] - result['actual'] - result['mismatch'] + result['outside'])) > 1e-12:
        raise ArithmeticError('A2 projection identity failed')
    flat_a = (aa * np.sqrt(weights[:, None, None])).reshape(len(aa), -1)
    flat_b = (bb * np.sqrt(weights[:, None, None])).reshape(len(bb), -1)

    def projection(x, rank=None):
        q = P7.projector(x, weights, rank=rank)
        return np.mean(((q.T @ flat_a) * (q.T @ flat_b)).reshape(-1, aa.shape[1], aa.shape[2]).sum(0), axis=0)

    cls_pca = fit_pca(np.concatenate([cls_within[i] for i in train]), ws, 8)
    cls = np.concatenate([P7.center(cls_pca(cls_within[i])) for i in test])
    result['nested_cls_increment'] = projection(np.column_stack((cls, f))) - projection(cls)
    rng = np.random.default_rng(seed)
    real = [z[i] for i in test]
    nn = geometry[-1]
    spectra = [P7.spatial_spectrum(x, nn[i][:, :6]) for i, x in zip(test, real)]
    coherence = lambda parts: np.average([P7.spatial_coherence(x, nn[i][:, 0])
                                           for i, x in zip(test, parts)], weights=mass)
    iid, spatial, iid_coherence, spatial_coherence = [], [], [], []
    for _ in range(20):
        random = [P7.center(rng.normal(size=x.shape)) for x in real]
        scrambled = P7.spatial_null(spectra, rng)
        iid.append(projection(np.concatenate(random), 8))
        spatial.append(projection(np.concatenate(scrambled), 8))
        iid_coherence.append(coherence(random))
        spatial_coherence.append(coherence(scrambled))
    sig = np.stack(signal)
    result.update(signal=mass @ sig, iid=np.stack(iid), spatial=np.stack(spatial),
                  patient_signal=np.stack([np.average(sig[patients == p], axis=0, weights=mass[patients == p])
                                           for p in donors]),
                  coherence=dict(observed=coherence(real), iid=iid_coherence, spatial=spatial_coherence))
    return result, z


def a2_reduce(folds):
    packets = [f['a2'] for f in folds]
    w = np.array([len(a['patients']) for a in packets])
    agg = lambda key: np.average([a[key] for a in packets], axis=0, weights=w)
    signal = agg('signal')
    energy = lambda key: P5.safe_mean(P7.ratio(agg(key).mean(0), signal))
    result = {k: energy(k) for k in ('q', 'actual', 'mismatch', 'outside', 'diagonal', 'cross',
                                      'parallel', 'orthogonal', 'iid', 'spatial')}
    result['corrected_iid'] = result['q'] - result['iid']
    result['corrected_spatial'] = result['q'] - result['spatial']
    result['corrected_conservative'] = min(result['corrected_iid'], result['corrected_spatial'])
    result['nested_cls_increment'] = P5.safe_mean(P7.ratio(agg('nested_cls_increment'), signal))
    result['null_replicates'] = {k: P5.safe_mean(P7.ratio(agg(k), signal), axis=1) for k in ('iid', 'spatial')}
    leave_one = {}
    q_total = agg('q').mean(0)*w.sum()
    s_total = signal*w.sum()
    for size, a in zip(w, packets):
        q0 = q_total - a['q'].mean(0)*size
        for p, qp, sp in zip(a['patients'], a['leave_one_out'], a['patient_signal']):
            leave_one[p] = P5.safe_mean(P7.ratio(q0 + qp.mean(0)*(size - 1), s_total - sp))
    result.update(leave_one_out=leave_one, leave_one_out_range=[min(leave_one.values()), max(leave_one.values())],
                  folds=packets)
    for k, expected in (('q', .07505), ('actual', .00376)):
        if not np.isfinite(result[k]) or abs(result[k] - expected) > .0005:
            raise ArithmeticError(f'P6 {k} replay mismatch: observed {result[k]:.8f}, expected {expected:.5f}')
    return result



def section_feve(pred, halves):
    s, v, c = flip_moments(P7.center(pred), halves)
    return P5.safe_mean(P7.ratio(2 * c - v, s))


def sister_audit(slides, assays, train, test, genes, axes, base, x, cloud, seed):
    """All within-donor bidirectional pairs and hold-section cross-donor transfers."""
    ids = train + test
    patients = {i: slides[i].patient for i in ids}
    cohorts = {p: [i for i in ids if patients[i] == p] for p in sorted(set(patients.values()))}
    half = {i: half_program(assays[i], genes, axes) for i in ids}
    base_pc = base_program(base, assays, ids, genes, axes)
    residual = {i: half[i] - base_pc[i] for i in ids}
    bank = {i: assays[i].halves[..., (c := assays[i].columns(genes))[c >= 0]] @ axes[c >= 0] for i in test}
    location, _ = cloud_fit(cloud, slides, train, ids)
    rng = np.random.default_rng(seed)
    slopes = {i: one_ridge(x[i], residual[i], np.ones(len(x[i]))) for i in ids}
    pooled = {}
    for p, group in cohorts.items():
        _, w = P6.slide_and_spot_weights(slides, group)
        pooled[p] = one_ridge(np.concatenate([x[i] for i in group]),
                              np.concatenate([residual[i] for i in group]), w)
    rows, matrix, references = [], {}, {}
    sister_sources = defaultdict(list)
    for a, b in P7.sister_pairs([patients[i] for i in test]):
        sister_sources[test[a]].append(test[b])
        sister_sources[test[b]].append(test[a])
    for p in sorted({patients[i] for i in test}):
        targets = cohorts[p]
        matrix[p] = {q: [] for q in cohorts}
        references[p] = []
        for t in targets:
            def evaluate(beta):
                return section_feve(base_pc[t] + x[t] @ beta, bank[t])
            references[p].append(section_feve(base_pc[t], bank[t]))
            for q in cohorts:
                if q != p:
                    matrix[p][q].append(evaluate(pooled[q]))
            for s in sister_sources[t]:
                self_score = evaluate(slopes[s])
                matrix[p][p].append(self_score)
                # Point count, section count and target are matched; source patient is independent.
                eligible = [i for i in train if len(x[i]) >= len(x[s])]
                candidates = eligible or train
                source = min(candidates, key=lambda i: (np.linalg.norm(location[i] - location[s]), i))
                draw = rng.choice(len(x[source]), len(x[s]), replace=not bool(eligible))
                b = one_ridge(P7.center(x[source][draw]), P7.center(residual[source][draw]), np.ones(len(draw)))
                rows.append(dict(patient=p, source=slides[s].name, target=slides[t].name,
                                 pool_source=slides[source].name, pool_patient=patients[source],
                                 source_spots=len(draw), replacement=not bool(eligible),
                                 feve_self=self_score, feve_pool_matched=evaluate(b)))
    return dict(pairs=rows, matrix={a: {b: P5.safe_mean(v) for b, v in q.items()} for a, q in matrix.items()},
                reference={a: P5.safe_mean(v) for a, v in references.items()})


def sister_reduce(folds, cloud, slides):
    records = [r for fold in folds for r in fold['a3']['pairs']]
    donors = sorted({r['patient'] for r in records})
    n_pairs = len({tuple(sorted((r['source'], r['target']))) for r in records})
    if len(donors) != 23 or n_pairs != 65 or len(records) != 130:
        raise ValueError(f'A3 inventory mismatch: {len(donors)} patients and {n_pairs} unordered pairs')
    means = {p: {k: P5.safe_mean([r[k] for r in records if r['patient'] == p])
                 for k in ('feve_self', 'feve_pool_matched')} for p in donors}
    h = np.array([a['feve_self'] - a['feve_pool_matched'] for a in means.values()])
    transfer = {p: row for f in folds for p, row in f['a3']['matrix'].items()}
    base = {p: v for f in folds for p, v in f['a3']['reference'].items()}
    m = np.array([[transfer[a][b] for a in donors] for b in donors])
    pooled = np.stack([np.mean([cloud[i] for i, s in enumerate(slides) if s.patient == p], axis=0) for p in donors])
    pooled /= np.maximum(pooled.std(0), 1e-8)
    d = np.linalg.norm(pooled[:, None] - pooled[None, :], axis=2)
    averages = {key: P5.safe_mean([v[key] for v in means.values()]) for key in ('feve_self', 'feve_pool_matched')}
    return dict(**averages, h=h.mean(), h_ci95=bootstrap(h), patients=means, patient_order=donors, pairs=records,
                unordered_pairs=n_pairs, matched_controls_with_replacement=sum(r['replacement'] for r in records),
                transfer=m, morphology_distance=d, mantel=P7.mantel(d, m),
                mantel_gain=P7.mantel(d, m - np.array([base[p] for p in donors])[None]))


def vc_bank(x, y, labels):
    """Estimate local slopes, noise and coefficientwise empirical-Bayes shrinkage."""
    g, c, groups = P7.patient_moments(x, y, labels)
    cross = np.stack([c[i].mean(0) for i in groups])
    eye = np.eye(g.shape[-1])
    beta = np.linalg.solve(g + .1 * eye, cross)
    common = np.linalg.solve(g.mean(0) + .1 * eye, cross.mean(0))
    local_noise = []
    for j, idx in enumerate(groups):
        residual = np.concatenate([y[i] - x[i] @ beta[j] for i in idx])
        inverse = np.linalg.inv(g[j] + .1 * eye)
        local_noise.append(np.diag(inverse @ g[j] @ inverse)[:, None] * np.mean(residual**2, axis=0) / len(residual))
    noise = np.stack(local_noise)
    tau = np.maximum(np.var(beta, axis=0, ddof=1) - noise.mean(0), 0)
    gain = np.divide(tau, noise + tau, out=np.zeros_like(noise), where=(noise + tau) > 0)
    return common, gain * (beta - common), beta


def patient_cloud(cloud, slides, ids, donors):
    return np.stack([np.mean([cloud[i] for i in ids if slides[i].patient == p], axis=0) for p in donors])


def vc_fit(slides, assays, fold, query, axes, primitive, clouds, seed):
    train, genes = fold['train'], fold['genes']
    donors = sorted({slides[i].patient for i in train})
    labels = np.array([slides[i].patient for i in train])
    x = {i: P7.center(primitive['projected_mean'][primitive['blocks'][i], :32].astype(float))
         for i in train + query}
    response = dict(zip(train, P5.train_responses(assays, train, genes)))
    scores = []
    transfer = np.zeros((len(donors), len(donors)))
    rng = np.random.default_rng(seed)
    for j, p in enumerate(donors):
        ti = [i for i in train if slides[i].patient != p]
        vi = [i for i in train if slides[i].patient == p]
        other = [q for q in donors if q != p]
        weights, ws = P6.slide_and_spot_weights(slides, ti)
        local_axes = P5.axes_for_programs([response[i] for i in ti], weights)
        targets = {i: half_program(assays[i], genes, local_axes) for i in ti + vi}
        z = np.sqrt(ws @ np.concatenate([x[i]**2 for i in ti]))
        z = np.maximum(z, 1e-8)
        common, deviations, beta = vc_bank([x[i]/z for i in ti], [targets[i] for i in ti],
                                           [slides[i].patient for i in ti])
        matched = cloud_fit(clouds, slides, ti, ti + vi)[0]
        references = patient_cloud(matched, slides, ti, other)
        permutations = np.stack([rng.permutation(len(other)) for _ in range(20)])
        block_scores, source_scores = [], []
        for i in vi:
            cols = assays[i].columns(genes)
            h = assays[i].halves[..., cols] @ local_axes
            w = P7.shape_weights(np.linalg.norm(references - matched[i], axis=1))
            design = x[i]/z
            conditional = common + .5 * np.einsum('p,pdk->dk', w, deviations)
            uniform = common + .5 * deviations.mean(0)
            shuffled = common + .5 * np.einsum('rp,pdk->rdk', w[permutations], deviations)
            block_scores.append([section_feve(design @ conditional, h), section_feve(design @ uniform, h),
                                 np.mean([section_feve(design @ b, h) for b in shuffled])])
            source_scores.append([section_feve(design @ b, h) for b in beta])
        scores.append(np.mean(block_scores, axis=0))
        transfer[np.arange(len(donors)) != j, j] = np.mean(source_scores, axis=0)

    all_cloud, _ = cloud_fit(clouds, slides, train, train + query)
    reference = patient_cloud(all_cloud, slides, train, donors)
    d = np.linalg.norm(reference[:, None] - reference[None, :], axis=2)
    mantel = P7.mantel(d, transfer)
    loo = np.array(scores)
    mean = loo.mean(0)
    go = (np.isfinite(mantel['p']) and mantel['p'] < .05) or bool(np.all(mean[0] > mean[1:]))
    result = dict(status='Enabled' if go else 'Gated-Off', patient_order=donors, loo=loo, means=mean, mantel=mantel)
    if not go:
        return {}, result
    _, ws = P6.slide_and_spot_weights(slides, train)
    z = np.maximum(np.sqrt(ws @ np.concatenate([x[i]**2 for i in train])), 1e-8)
    common, deviations, _ = vc_bank([x[i]/z for i in train],
                                   [half_program(assays[i], genes, axes) for i in train], labels)
    out, neighbors = {}, {}
    for i in query:
        weights = P7.shape_weights(np.linalg.norm(reference - all_cloud[i], axis=1))
        neighbors[slides[i].name] = float(1 / np.sum(weights**2))
        beta = common + .5 * np.einsum('p,pdk->dk', weights, deviations)
        out[i] = (x[i]/z) @ beta
    result['effective_neighbors'] = neighbors
    return out, result


def b_candidates(slides, assays, fold, query, genes, axes, base, l1, probe, primitive, stable,
                 clouds, scales, seed):
    train = fold['train']
    donors = [slides[i].patient for i in train]
    _, weights = P6.slide_and_spot_weights(slides, train)
    low = low_token(primitive, slides, train, query)
    half = {i: half_program(assays[i], genes, axes) for i in train}
    base_pc = base_program(base, assays, train, genes, axes)
    residual = [half[i] - base_pc[i] for i in train]
    rank, strength, reg = stable
    g, c, group = P7.patient_moments([low[i][:, :rank] for i in train], residual, donors)
    a, variance = P7.stable_slopes(g, c, group, strength, reg)
    b, heterogeneity, _, _ = P7.rema([low[i] for i in train], residual, donors, .01)
    arms = {
        B[0]: {i: base[i] + (low[i][:, :rank] @ a) @ axes.T for i in query},
        B[1]: {i: base[i] + (low[i] @ b) @ axes.T for i in query},
    }
    morph = pca_blocks({i: slides[i].embeddings for i in train + query}, train, train + query, weights, 32)
    support = P7.fit_support([morph[i] for i in train], weights, seed)
    transformed = {i: P7.center(support.transform(morph[i])[0]) for i in train + query}
    k = one_ridge(np.concatenate([transformed[i] for i in train]), np.concatenate(list(half.values())), weights)
    arms[B[2]] = apply_program(base, {i: transformed[i] @ k for i in query}, axes)
    x = np.concatenate([probe[i] for i in train])
    y = np.concatenate(list(half.values()))
    limits = np.quantile(x, (.005, .995), axis=0)
    ylimits = np.quantile(y, (.005, .995), axis=0)
    beta = one_ridge(np.clip(x, *limits), y, weights)
    arms[B[3]] = apply_program(base, {i: np.clip(np.clip(probe[i], *limits) @ beta, *ylimits)
                                      for i in query}, axes)
    arms[B[4]] = {i: base[i].mean(0) + scales[i] * P7.center(l1[i]) for i in query}
    vc, receipt = vc_fit(slides, assays, fold, query, axes, primitive, clouds, seed)
    arms[B[5]] = apply_program(base, vc, axes) if vc else {i: base[i] for i in query}
    return arms, dict(stable_penalty=variance, rema_covariance=heterogeneity,
                      support_axes=support.axes, constraints=support.protected, vc=receipt)



def bonus_row(slide, assay, genes, axes, predictions):
    cols = assay.columns(genes)
    keep = cols >= 0
    half = assay.halves[..., cols[keep]] @ axes[keep]
    p = np.stack([P7.center(slide.paired_rows(v)[:, keep].astype(float) @ axes[keep]) for v in predictions])
    avg = p.mean(0)
    s, v, cov = flip_moments(avg, half)
    variance = np.mean((p - avg)**2, axis=(0, 1))
    individual_risk = np.array([pv - 2 * pc + ps for ps, pv, pc in (flip_moments(a, half) for a in p)])
    ensemble_risk = v - 2 * cov + s
    if not np.allclose(individual_risk.mean(0) - ensemble_risk, variance, atol=1e-12, rtol=0):
        raise ArithmeticError('A4 ensemble variance identity failed')
    return dict(patient=slide.patient, mass=len(avg)*keep.sum(), signal=s, variance=variance,
                risk=ensemble_risk, single_risk=individual_risk)


def bonus_summary(rows):
    groups = {p: [r for r in rows if r['patient'] == p] for p in sorted({r['patient'] for r in rows})}
    keys = ('signal', 'variance', 'risk', 'single_risk')
    by_patient = {
        p: {k: np.average([r[k] for r in blocks], axis=0, weights=[r['mass'] for r in blocks]) for k in keys}
        for p, blocks in groups.items()
    }

    def fmt(m):
        s = m['signal']
        single = 1 - P7.ratio(m['single_risk'], s)
        return dict(ensemble=P5.safe_mean(1 - P7.ratio(m['risk'], s)),
                    single_per_model=P5.safe_mean(single, axis=1),
                    single_mean=P5.safe_mean(single),
                    ensemble_bonus=P5.safe_mean(P7.ratio(m['variance'], s)))

    result = fmt({k: np.mean([r[k] for r in by_patient.values()], axis=0) for k in keys})
    result['patients'] = {p: fmt(m) for p, m in by_patient.items()}
    return result


def worker(scratch, fold):
    start = perf_counter()
    if any(os.environ[k] != '1' for k in THREAD_KEYS):
        raise RuntimeError('Worker thread settings changed')
    with (scratch / 'slides.pkl').open('rb') as f:
        slides = pickle.load(f)
    external = list(range(len(slides) - len(EXTERNAL), len(slides)))
    assays = {}
    for i in range(external[0]):
        with (scratch / f'assay_{i}.pkl').open('rb') as f:
            assays[i] = P5.Assay(*pickle.load(f))
    train, test, genes = (fold[k] for k in ('train', 'test', 'genes'))
    query = test + external
    ids = train + query
    training_rows([s.patient for s in slides], train, query)
    stem, seed = f'f{fold["fold"]}', 419 + 100 * fold['fold']
    geometry = P6.phase_setup(slides)
    print(f'P7 fold {fold["fold"]} tuning', flush=True)
    with np.load(CACHE, allow_pickle=False) as bank:
        primitive = {k: bank[k] for k in ('moments', 'projected_mean', 'quantile', 'grid')}
        primitive['blocks'] = layouts(slides)
        strength, stable, rounds = tune_fold(slides, assays, fold, geometry, primitive, bank, stem)
        y = P5.train_responses(assays, train, genes)
        w, ws = P6.slide_and_spot_weights(slides, train)
        axes = P5.axes_for_programs(y, w)
        base, matched = base_model(slides, train, ids, y, geometry, fold, True)
        features0 = features(slides, train, query, geometry, primitive, bank, stem + '_outer', True)
        means, within, _ = P6.residual_heads(slides, train, ids, y, base, features0, axes, strength, (L1,))
        correction = within[L1][strength[L1]['within']]
        l1 = {i: base[i] + correction[i] for i in ids}
        a2_l1 = {i: l1[i] + p for i, p in zip(ids, means[L1][tuple(strength[L1]['mean'])])}
        _, _, cls = P6.cls_distribution(slides, train, ids, ws, geometry[-1])
        a2, slope_design = a2_audit(slides, assays, train, test, genes, axes, base, a2_l1,
                                    features0, cls, geometry, seed)
        clouds = morphology(slides, primitive)
        a3 = sister_audit(slides, assays, train, test, genes, axes, base, slope_design, clouds, seed)
        predictions, amp_scales, amp, internal_bonus = ensemble(
            slides, assays, fold, query, geometry, primitive, bank, stem, strength,
            clouds, base, axes, features0.probe, rounds, seed)
        predictions.update({BASE: base, L1: l1, P5.MATCHED: matched})
        half = {i: half_program(assays[i], genes, axes) for i in train}
        for label, blocks in (('Base', {i: geometry[0][i] for i in ids}), ('Probe', features0.probe)):
            fitted = a4_heads(blocks, slides, train, query, half, rounds[label], seed)
            predictions.update({f'A4_{label}_{head}': apply_program(base, pred, axes)
                                for head, pred in fitted.items()})
        other, receipts = b_candidates(slides, assays, fold, query, genes, axes, base, l1,
                                       features0.probe, primitive, stable, clouds, amp_scales, seed)
        predictions.update(other)

    rows, a1 = defaultdict(list), defaultdict(list)
    for i in test:
        p = {name: pred[i] for name, pred in predictions.items()}
        P5.score_slide(rows, slides[i], assays[i], genes, p, axes)
        for name in (BASE, L1):
            a1[name].append(a1_slide(slides[i], assays[i], genes, axes, p[name]))
    results = {i: {name: pred[i].astype(np.float32) for name, pred in predictions.items()} for i in external}
    return dict(fold=fold['fold'], rows=dict(rows), axes=axes, genes=genes, external=results,
                a1=dict(a1), a2=a2, a3=a3, clouds=clouds, a4_bonus=internal_bonus,
                choices=dict(l1=strength, stable=stable, rounds=rounds, **receipts, amplitude=amp),
                runtime=dict(pid=os.getpid(), seconds=perf_counter()-start, peak_bytes=P5.peak_bytes(),
                             thread_env={k: os.environ[k] for k in THREAD_KEYS}))


def external_transfer(slides, folds, p1, manifest):
    external = folds[0]['external']
    truth = {i: P5.external_truth(slides[i], manifest) for i in external}
    mapping = P5.frozen_crosswalk(p1)
    intersection = set.intersection(*(set(f['genes']) for f in folds))
    common = sorted(g for g in intersection if all(mapping.get(g) in x.genes for x in truth.values()))
    if (len(common), sum(len(v.library) for v in truth.values())) != (125, 1123):
        raise ValueError('HER2ST did not match frozen 125-gene, 1,123-spot cohort')
    columns = [[f['genes'].index(g) for g in common] for f in folds]
    axes = folds[0]['axes'][columns[0]]
    rows, a1, bonuses, sections = (defaultdict(list) for _ in range(4))
    for i, s in truth.items():
        assay = P5.prepare_assay(s, common, mapping)
        names = list(external[i])
        singles = {a: [f['external'][i][a][:, c] for f, c in zip(folds, columns)] for a in names}
        pred = {a: np.mean(p, axis=0) for a, p in singles.items()}
        P5.score_slide(rows, s, assay, common, pred, axes)
        for a in (BASE, L1, 'A4_Probe_HistGBM_GroupES'):
            a1[a].append(a1_slide(s, assay, common, axes, pred[a]))
        for a in names:
            if a.startswith('A4_') and not a.endswith('_Ens5'):
                bonuses[a].append(bonus_row(s, assay, common, axes, singles[a]))
        sections[s.name] = dict(patient=s.patient, spots=len(s.library), he_spots=len(slides[i].xy),
                                library=distribution(s.library), shape=s.counts.shape,
                                zero_fraction=1 - np.count_nonzero(s.counts) / s.counts.size)
    return dict(genes=common, sections=dict(sections), rows=dict(rows),
                a1={a: a1_reduce(r) for a, r in a1.items()},
                a4_bonus={a: bonus_summary(r) for a, r in bonuses.items()})


def patient_moment_rows(rows, labels):
    result = []
    for p in labels:
        records = [r for r in rows if r['patient'] == p]
        result.append(np.average([[r['program'][k] for k in ('risk', 'signal')] for r in records],
                                 axis=0, weights=[r['spots'] * len(r['genes']) for r in records]))
    return np.stack(result)


def summarize(rows, external=False):
    result = {k: P5.summarize(v) for k, v in rows.items()}
    ids = sorted(result[L1]['patient'])
    ref = patient_moment_rows(rows[L1], ids)
    fixed = np.isin(ids, TAIL)
    for name, summary in result.items():
        patient = np.array([summary['patient'][p]['program']['feve'] for p in ids])
        reference = np.array([result[L1]['patient'][p]['program']['feve'] for p in ids])
        delta = patient - reference
        values = np.stack((patient_moment_rows(rows[name], ids), ref), axis=1)
        measure = lambda a: P5.safe_mean(P7.ratio(a[:, 1, 0], a[:, 1, 1])
                                         - P7.ratio(a[:, 0, 0], a[:, 0, 1]), axis=1)
        summary.update(patient_macro=P5.safe_mean(patient), negative_patients=int(np.sum(patient < 0)),
                       patient_gain_vs_l1=dict(zip(ids, delta)),
                       vs_l1=dict(gain=float(measure(values.mean(0, keepdims=True))[0]),
                                  ci95=bootstrap(values, measure), wins=int(np.sum(delta > 0)),
                                  win_rate=float(np.mean(delta > 0)), win_rate_ci95=bootstrap(delta > 0),
                                  macro_ci95=bootstrap(delta)))
        if not external:
            summary.update(fixed_tail=P5.safe_mean(patient[fixed]),
                           self_tail=P5.safe_mean(np.sort(patient)[:6]),
                           fixed_tail_gain=P5.safe_mean(delta[fixed]),
                           fixed_tail_gain_ci95=bootstrap(delta[fixed]))
    return result


def a1_groups(patients, ids):
    keys = ('direction_ceiling', 'amplitude_loss', 'alpha')
    return dict(**{k: P5.safe_mean([p[k] for name, p in patients.items() if name in ids]) for k in keys},
                amplitude_mismatch_axes=sum(np.count_nonzero(p['amplitude_mismatch']) for name, p in patients.items() if name in ids),
                direction_mismatch_axes=sum(np.count_nonzero(p['direction_mismatch']) for name, p in patients.items() if name in ids))


def decisions(st, external, sections, a2, a3, folds):
    judgments = {}
    d1 = sections['D1']['patient']
    for name in B:
        m, e = st[name], external[name]
        ext = e['patient_gain_vs_l1']
        deployed = name != B[-1] or any(f['choices']['vc']['status'] == 'Enabled' for f in folds)
        gates = dict(gain=m['vs_l1']['gain'] >= .015, aggregate_ci=m['vs_l1']['ci95'][0] > 0,
                     wins=m['vs_l1']['wins'] >= 15, negatives=m['negative_patients'] <= 2,
                     tail=m['fixed_tail_gain'] >= .02, within_mse=m['within_slide_mse'] <= .71153,
                     external=e['vs_l1']['wins'] >= 3)
        tail = (m['vs_l1']['gain'] < .015 and m['fixed_tail_gain'] >= .025
                and m['fixed_tail_gain_ci95'][0] > 0
                and st[L1]['negative_patients'] - m['negative_patients'] >= 2
                and ext[d1] >= .02 and all(v >= 0 for p, v in ext.items() if p != d1))
        judgments[name] = dict(eligible=deployed, go_checks=gates,
                               algorithm_go=deployed and all(gates.values()), tail_win=deployed and tail)
    go = any(a['algorithm_go'] for a in judgments.values())
    tail = any(a['tail_win'] for a in judgments.values())
    pivot = a2['corrected_conservative'] <= .02 and a3['h'] <= .01 and not go
    return dict(arms=judgments, algorithm_go=go, robustness_win=tail, encoder_ceiling_pivot=pivot,
                encoder_prescreen=dict(spots=2000, encoders=['UNI2-h', 'Virchow2', 'H-optimus-1'],
                    protocol='Use identical existing patient folds and paired section/spot IDs for Kaiko and each frozen candidate. Select the 2,000 spots by seeded patient/section-stratified sampling at seed 1729 before looking at RNA. Keep preprocessing H&E-only, projection rank 8, W, panel, five fissions and both 20-replicate nulls fixed.',
                    admission='Advance a candidate to full frozen feature extraction only once its conservative null-corrected projection FEVE exceeds Kaiko by at least 3 pp on those same spots.'))


def render(result):
    pct = lambda v: f'{100*v:.3f}%' if np.isfinite(v) else 'NA'
    pp = lambda v: f'{100*v:+.3f} pp' if np.isfinite(v) else 'NA'
    st, ext = result['STNet'], result['HER2ST']
    patients = [ext['sections'][section]['patient'] for section in EXTERNAL]
    lines = ['# P7 — Cross-patient slope shift', '', '## Assumptions & Choices', '',
             '| Item | Choice |', '|---|---|',
             *[f'| {k} | {v} |' for k, v in ASSUMPTIONS.items()],
             '', '## STNet and frozen HER2ST', '',
             '| Arm | STNet Top-8 | Patient macro | Fixed six | Own worst six | Negative | Within MSE | Gene FEVE | Δ vs L1 (95% CI) | Wins | HER2ST Top-8 | A1 | B1 | C1 | D1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for name, m in st.items():
        e, b = ext['metrics'][name], m['vs_l1']
        ci = ' to '.join(map(pp, b['ci95']))
        scores = ' | '.join(pct(e['patient'][p]['program']['feve']) for p in patients)
        lines.append(f"| {name} | {pct(m['program_macro']['feve'])} | {pct(m['patient_macro'])} | "
                     f"{pct(m['fixed_tail'])} | {pct(m['self_tail'])} | {m['negative_patients']} | "
                     f"{m['within_slide_mse']:.5f} | {pct(m['gene_macro']['feve'])} | "
                     f"{pp(b['gain'])} ({ci}) | {b['wins']}/23 | {pct(e['program_macro']['feve'])} | {scores} |")
    lines.extend(['', 'Frozen HER2ST references. Base 16.415%, MatchedCLS 21.405%, historical HistGBM 21.959%.',
                  '', '## A1 · Direction and amplitude', '',
                  '| Cohort, arm and patient | Direction ceiling | Amplitude loss | Optimal scale | Amplitude axes | Direction axes |',
                  '|---|---:|---:|---:|---:|---:|'])
    for cohort, study in (('STNet', result['A1']['STNet']), ('HER2ST', result['A1']['HER2ST'])):
        for arm, values in study.items():
            groups = {p: a1_groups(values, [p]) for p in values}
            groups = {'All': a1_groups(values, values), **groups}
            if cohort == 'STNet':
                groups['Base fixed six'] = a1_groups(values, TAIL)
            for p, a in groups.items():
                lines.append(f"| {cohort} {arm} / {p} | {pct(a['direction_ceiling'])} | "
                             f"{pct(a['amplitude_loss'])} | {a['alpha']:.3f} | "
                             f"{a['amplitude_mismatch_axes']} | {a['direction_mismatch_axes']} |")
    lines.extend(['', 'The JSON contains the eight program axes, each patient’s orthogonal decomposition, and principal stretches.',
                  '', '## A2 · Projection and rank-matched nulls', '',
                  '| Quantity | Top-8 FEVE equivalent |', '|---|---:|'])
    for k in ('q', 'actual', 'mismatch', 'outside', 'diagonal', 'cross', 'parallel', 'orthogonal',
              'iid', 'spatial', 'corrected_iid', 'corrected_spatial', 'nested_cls_increment'):
        lines.append(f"| {k} | {pp(result['A2'][k])} |")
    a3 = result['A3']
    r, p = a3['mantel']['r'], a3['mantel']['p']
    lines.extend(['', f"One-patient deletion range {', '.join(map(pp, result['A2']['leave_one_out_range']))}.",
                  '', '## A3 · Sister-section transfer', '',
                  f"65 unordered pairs, 130 directions. Sister FEVE {pct(a3['feve_self'])}; "
                  f"matched-pool FEVE {pct(a3['feve_pool_matched'])}. Difference {pp(a3['h'])} with a paired "
                  f"95% CI of {' to '.join(map(pp, a3['h_ci95']))}. Mantel r={r:.6f}, p={p:.3f} (999 permutations).",
                  '', '## A4 · Same-input ladder and ensemble attribution', '',
                  '| Input and head | STNet single outer | STNet mean inner single | STNet inner ensemble | STNet ensemble variance gain | HER2ST mean single | HER2ST five-fold ensemble | HER2ST ensemble variance gain |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name, m in result['A4']['HER2ST'].items():
        a = result['A4']['STNet'][name + '_Ens5']
        lines.append(f"| {name} | {pct(st[name]['program_macro']['feve'])} | {pct(a['single_mean'])} | "
                     f"{pct(a['ensemble'])} | {pp(a['ensemble_bonus'])} | {pct(m['single_mean'])} | "
                     f"{pct(m['ensemble'])} | {pp(m['ensemble_bonus'])} |")
    lines.extend(['', 'Historical D1 Base 9.42%, HistGBM 20.94%.', ''])
    for label, a in result['A4']['D1_recovery'].items():
        lines.append(f"- {label} clipped ridge plus five-fold ensemble recovers {pct(a['recovered_fraction'])} "
                     f"of the same-input tree gain over mean single ridge, with a {pp(a['clipped_gain'])} improvement.")
    lines.extend(['', '## B4 · Fold-local deployment gates', '',
                  '| Fold | Status | Mantel p | Matched LOPO | Uniform LOPO | Shuffled LOPO |',
                  '|---|---|---:|---:|---:|---:|'])
    for f in result['folds']:
        v = f['choices']['vc']
        lines.append(f"| {f['fold']} | {v['status']} | {v['mantel']['p']:.3f} | "
                     + ' | '.join(map(pct, v['means'])) + ' |')
    lines.extend(['', '## Prespecified decisions', '',
                  '| Decision | Gate | Result |', '|---|---|---|',
                  f"| Algorithm Go | Δ≥1.5 pp vs L1; lower CI >0; ≥15/23 wins; ≤2 negative patients; fixed six Δ≥2 pp; Within MSE ≤0.71153; ≥3/4 external wins | {result['decision']['algorithm_go']} |",
                  f"| Tail/Robustness Win | Δ<1.5 pp; fixed six Δ≥2.5 pp and lower CI >0; ≥2 fewer negatives; D1 Δ≥2 pp; A1/B1/C1 Δ≥0 | {result['decision']['robustness_win']} |",
                  f"| Encoder-Ceiling Pivot | Corrected A2≤2 pp, A3 H≤1 pp and no Algorithm Go | {result['decision']['encoder_ceiling_pivot']} |",
                  '', '### Frozen encoder prescreen', '',
                  *[result['decision']['encoder_prescreen'][k] for k in ('protocol', 'admission')],
                  '', 'The pivot is an operational decision for this tested backbone and protocol.'])
    return '\n'.join(lines) + '\n'


def d1_recovery(transfer, sections):
    result = {}
    patient = sections['D1']['patient']
    for label in ('Base', 'Probe'):
        linear = transfer[f'A4_{label}_Linear_Ridge']['patients'][patient]
        clipped = transfer[f'A4_{label}_Clipped_Ridge']['patients'][patient]
        trees = transfer[f'A4_{label}_HistGBM_GroupES']['patients'][patient]
        clip_gain = clipped['ensemble'] - linear['single_mean']
        tree_gain = trees['ensemble'] - linear['single_mean']
        result[label] = dict(clipped_gain=clip_gain, tree_gain=tree_gain,
                             recovered_fraction=float(P7.ratio(clip_gain, tree_gain)),
                             clipped_same_size_gain=clipped['ensemble'] - linear['ensemble'],
                             clipped_vs_historical_d1_gain=float(P7.ratio(clipped['ensemble'] - .0942, .2094 - .0942)))
    return result


def baseline_checks(st, external, prior):
    values = {
        'STNet_Base_Top8': (st[BASE]['program_macro']['feve'], .18886),
        'STNet_L1_Top8': (st[L1]['program_macro']['feve'], .19262),
        'STNet_Base_patient_macro': (st[BASE]['patient_macro'], .14614),
        'STNet_Base_fixed_six': (st[BASE]['fixed_tail'], .02821),
        'STNet_Base_between_MSE': (st[BASE]['between_slide_bias_mse'], .41083),
        'HER2ST_Base_Top8': (external[BASE]['program_macro']['feve'], .16415),
        'HER2ST_MatchedCLS_Top8': (external[P5.MATCHED]['program_macro']['feve'],
                                  prior['HER2ST']['metrics'][P5.MATCHED]['program_macro']['feve']),
    }
    report = {k: dict(observed=a, frozen=b, absolute_error=abs(a - b)) for k, (a, b) in values.items()}
    if any(not np.isfinite(x['absolute_error']) or x['absolute_error'] > .0005 for x in report.values()):
        raise ArithmeticError(f'Frozen baseline replay mismatch: {report}')
    return report


def run():
    start = perf_counter()
    p1, prior, stage, manifest = read_references()
    paths = token_paths(manifest)
    WORK.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='p7_', dir=WORK) as d:
        scratch = Path(d)
        slides, plan, audit = prepare_stnet(p1, prior, stage, manifest, scratch)
        with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context('spawn')) as pool:
            cache = prepare_cache(pool, paths, slides, plan, scratch)
            futures = [pool.submit(worker, scratch, fold) for fold in plan]
            folds = []
            for future in as_completed(futures):
                f = future.result()
                folds.append(f)
                peak('Fold collection')
                print(f"P7 completed fold {f['fold']}/5 at {perf_counter()-start:.1f}s", flush=True)
        folds.sort(key=lambda f: f['fold'])
        rows, a1, bonus = defaultdict(list), defaultdict(list), defaultdict(list)
        for f in folds:
            for key, target in (('rows', rows), ('a1', a1), ('a4_bonus', bonus)):
                for arm, r in f.pop(key).items():
                    target[arm].extend(r)
        st = summarize(rows)
        ext = external_transfer(slides, folds, p1, manifest)
        ext['metrics'] = summarize(ext.pop('rows'), external=True)
        replay = baseline_checks(st, ext['metrics'], prior)
        a2 = a2_reduce(folds)
        value = st[L1]['program_macro']['feve'] - st[BASE]['program_macro']['feve']
        if abs(value - a2['actual']) > 1e-6:
            raise ArithmeticError(f'A2 observed moment replay differs from scored L1 gain: {value}')
        a2['score_replay'] = value
        a3 = sister_reduce(folds, folds[0]['clouds'], slides)
        a4 = dict(STNet={k: bonus_summary(v) for k, v in bonus.items()}, HER2ST=ext.pop('a4_bonus'))
        a4['D1_recovery'] = d1_recovery(a4['HER2ST'], ext['sections'])
        result = dict(status='complete', assumptions=ASSUMPTIONS, STNet=st, HER2ST=ext,
                      A1=dict(STNet={k: a1_reduce(v) for k, v in a1.items()}, HER2ST=ext.pop('a1')),
                      A2=a2, A3=a3, A4=a4, data_audit=audit, split_plan=plan, baseline_replay=replay,
                      folds=[dict(fold=f['fold'], choices=f['choices'], runtime=f['runtime']) for f in folds],
                      decision=decisions(st, ext['metrics'], ext['sections'], a2, a3, folds),
                      runtime=dict(seconds=perf_counter()-start, peak_main_bytes=peak('Reporting'),
                                   workers=5, python=sys.executable, cache=cache))
        for suffix, content in (('.json', json.dumps(P5.clean_json(result), indent=2, allow_nan=False) + '\n'),
                                ('.md', render(result))):
            tmp = scratch / (OUTPUT.name + suffix)
            tmp.write_text(content, encoding='utf-8')
        peak('Final report')
        for suffix in ('.json', '.md'):
            (scratch / (OUTPUT.name + suffix)).replace(OUTPUT.with_suffix(suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Check frozen references and token headers without fitting')
    args = parser.parse_args()
    if args.dry_run:
        p1, prior, stage, manifest = read_references()
        patients = sorted({p for f in p1['folds'] for p in f['test_patients']})
        outer = P5.patient_folds(patients, 5, 42)
        if len(patients) != 23 or len(p1['folds']) != len(prior['folds']) or len(outer) != len(stage['STNet']['folds']):
            raise ValueError('Frozen fold inventory mismatch')
        for j, ((train, test), f) in enumerate(zip(outer, p1['folds']), 1):
            if train != f['train_patients'] or test != f['test_patients'] or len(f['genes']) != 250:
                raise ValueError(f'Frozen fold {j} mismatch')
            if [[a, b] for a, b in P5.patient_folds(train, 3, 42 + j)] != f['inner_patient_folds']:
                raise ValueError(f'Frozen inner fold {j} mismatch')
        sizes = preflight(token_paths(manifest), p1)
        frozen = prior['HER2ST']
        if (tuple(frozen['sections']) != EXTERNAL or len(frozen['genes']) != 125 or
                sum(x['spots'] for x in frozen['sections'].values()) != 1123):
            raise ValueError('Frozen HER2ST RNA pairing receipt mismatch')
        print(f'P7 dry-run OK: 5 patient folds, 67+4 sections, H&E spots {sizes}, '
              'frozen HER2ST receipt 1123 paired spots / 125 genes, spawn workers=5.')
        return
    try:
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as error:
        parser.exit(2, f'P7 requires scikit-learn for P6 feature replay and A4. {error}\n')
    run()


if __name__ == '__main__':
    mp.freeze_support()
    main()




