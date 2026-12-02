"""Run the DEFT and FISSION-FEVE P0 probe on frozen H&E features."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import ctypes
import json
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.data.loaders import ROOT, Slide, distribution, read_json, read_tsv_counts, sha256, target
from virtualst.pilots.p4_poststrat_count import (
    EXTERNAL, WeightedRidge, bootstrap, poisson_difference_bounds, slide_weights, validate_cohorts,
)
from virtualst.pilots.p5_deft_fission import (
    FISSION_SEEDS, WithinDesign, center, cw_gains, deft_readout, divide, fission_moments,
    latent_ratios, latent_scores, native_panel_splits, validate_folds,
)

STRONG = 'StrongDecoupledRidge'
CGL = 'CGL'
MATCHED = 'CGL_MatchedCLS'
GD = 'Fission_RRR_GD'
CW = 'Fission_CurdsAndWhey'
FIXED = 'FixedEffectPoisson + V_i (P1 receipt)'
SCALAR = 'Depth_1Scalar_Privileged'
EXACT = 'Depth_Exact_Privileged'
LINEAR = 'DEFT_Linear'
PLUGIN = 'DEFT_PlugIn'
POST = 'DEFT_Posterior'
DELTA = 'DEFT_Posterior_Delta'
COMBINED = 'DEFT_Plus_CW'
DEPTH_GRID = (.1, 1., 10., 100., 1000., 10000.)
RIDGE_GRID = (.1, 1., 10., 100., 1000., 10000., 100000.)
HEAD_GRID = (.1, 1., 10., 100.)
CGL_GRID = [(m, a) for m in (2., 8.) for a in (.1, 1., 10.)]
GD_RANKS = (8, 32, 128, 250)
CW_MULTIPLIERS = (.25, 1., 4., 16., 64.)
COHORT = 'STNet'
OUTPUT = ROOT / 'results/probe_deft_fission'


def peak_bytes():
    if sys.platform != 'win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('page_faults', wintypes.DWORD),
                    ('peak_working_set', ctypes.c_size_t), ('working_set', ctypes.c_size_t),
                    *((name, ctypes.c_size_t) for name in ('peak_paged', 'paged', 'peak_nonpaged',
                                                           'nonpaged', 'pagefile', 'peak_pagefile'))]

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    counters = ProcessMemory()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(process()), ctypes.byref(counters), counters.cb):
        raise OSError('GetProcessMemoryInfo failed')
    return counters.peak_working_set


def checkpoint(label, start):
    peak = peak_bytes()
    print(f'{label} | {perf_counter() - start:.1f}s | peak working set {peak / 1e9:.3f} GB', flush=True)
    if peak >= 4_000_000_000:
        raise MemoryError('Probe exceeded the 4 GB peak working-set limit')


def load_slides(p1, manifest):
    """Read derived STNet data and the four admitted external frozen H&E arrays."""
    st, her = manifest['datasets']['STNet'], manifest['datasets']['HER2ST']
    folders = sorted((ROOT / st['counts_dir']).glob('*/counts.json'))
    train, external = [], []
    for path in folders:
        receipt = read_json(path)
        name = path.parent.name
        counts_path = path.with_suffix('.npy')
        counts = np.load(counts_path, mmap_mode='r', allow_pickle=False)
        with np.load(ROOT / st['kaiko_embeddings_dir'] / f'{name}.npz', allow_pickle=False) as f:
            x, xy, ids = (f[k] for k in ('embeddings', 'xy', 'spot_ids'))
            patient, section = f['patient_id'].item(), f['section_id'].item()
            encoder = json.loads(f['provenance_json'].item())['model_weight_local_sha256']
        genes = tuple(receipt['gene_ids'])
        if (name != section or patient != receipt['patient'] or ids.tolist() != receipt['retained_spot_ids']
                or counts.shape != (len(ids), len(genes)) or counts.dtype != np.uint32
                or sha256(counts_path) != receipt['npy_sha256']):
            raise ValueError(f'{name}: derived STNet count/embedding identity mismatch')
        train.append(Slide(name, patient, genes, counts, x, xy, ids, counts.sum(1, dtype=np.int64),
                           dict(encoder_weight_sha256=encoder, count_sha256=receipt['npy_sha256'])))
    base = ROOT / her['kaiko_embeddings_dir']
    frozen = read_json(base / 'receipt.json')
    records = {r['section']: r for r in frozen['sections']}
    audited = p1['cohort_audit']['HER2ST_A1_D1']['slides']
    for name in EXTERNAL:
        record, audit = records[name], audited[name]
        path = base / f'{name}.npz'
        if (sha256(path) != record['array_sha256'] or audit['image_sha256'] != record['image_sha256']
                or audit['encoder_weight_sha256'] != frozen['weight_sha256']):
            raise ValueError(f'{name}: frozen HER2ST receipt mismatch')
        with np.load(path, allow_pickle=False) as f:
            x, xy, ids = (f[k] for k in ('embeddings', 'pixel_xy', 'spot_ids'))
        external.append(Slide(name, audit['local_donor_code'], (), None, x, xy, ids, None, audit))
    validate_cohorts(train, external)
    if (len(train), len({s.patient for s in train}), sum(len(s.library) for s in train)) != (67, 23, 30187):
        raise ValueError('Unexpected STNet slide, patient or spot inventory')
    return train, external


def external_truth(slide, manifest):
    spec = manifest['datasets']['HER2ST']
    folder = ROOT / (spec['b1_raw_dir'] if slide.name == 'B1' else spec['raw_sections_dir'] + '/' + slide.name)
    genes, ids, counts = read_tsv_counts(folder / f'{slide.name}.tsv.gz')
    lookup = {spot: i for i, spot in enumerate(ids)}
    paired = np.isin(slide.spot_ids, ids)
    if len(lookup) != len(ids) or paired.sum() != len(ids):
        raise ValueError(f'{slide.name}: RNA/H&E row alignment')
    counts = counts[[lookup[s] for s in slide.spot_ids[paired]]]
    return replace(slide, genes=genes, counts=counts, paired=paired, library=counts.sum(1, dtype=np.int64))


def patient_folds(patients, n, seed):
    names = np.unique(patients)
    return [(sorted(set(names) - set(v)), sorted(v))
            for v in np.array_split(np.random.default_rng(seed).permutation(names), n)]


def make_plan(slides, p1, stage):
    patients = np.array([s.patient for s in slides])
    outer = patient_folds(patients, 5, 42)
    inner = [patient_folds(t, 3, 42 + f) for f, (t, _) in enumerate(outer, 1)]
    validate_folds(outer, patients, inner)
    totals = [{g: int(v) for g, v in zip(s.genes, s.counts.sum(0, dtype=np.int64))} for s in slides]

    def convert(names):
        return np.flatnonzero(np.isin(patients, names)).tolist()

    def panel(ids):
        eligible = set.intersection(*(set(totals[i]) for i in ids))
        return sorted(eligible, key=lambda g: (-sum(totals[i][g] for i in ids), g))[:250]

    plan = []
    for f, ((t, v), folds) in enumerate(zip(outer, inner)):
        ti, vi = convert(t), convert(v)
        receipt = p1['folds'][f]
        choices = stage['folds'][f]
        genes = panel(ti)
        expected = dict(train_patients=t, test_patients=v, inner_patient_folds=[[a, b] for a, b in folds],
                        train_slides=[slides[i].name for i in ti], test_slides=[slides[i].name for i in vi])
        if (any(receipt[k] != x or choices[k] != x for k, x in expected.items())
                or genes != receipt['genes'] or genes != choices['genes']['top250_mean']):
            raise ValueError(f'P1/Stage 2A split or gene-panel mismatch at fold {f + 1}')
        plan.append(dict(fold=f + 1, train=ti, test=vi, genes=genes, **expected,
                         inner=[(convert(a), convert(b), panel(convert(a))) for a, b in folds],
                         cgl=receipt['cgl_choice'][0], slide_alpha=choices['ridge_alpha']['slide'][0],
                         spatial_alpha=choices['ridge_alpha']['spatial'][0]))
    return plan


def frozen_crosswalk(p1):
    identifiers, symbols = defaultdict(set), defaultdict(set)
    for fold in p1['folds']:
        for gene, symbol in fold['external_gene_map'].items():
            if symbol:
                identifiers[gene].add(symbol)
                symbols[symbol].add(gene)
    return {g: next(iter(v)) for g, v in identifiers.items()
            if len(v) == 1 and len(symbols[next(iter(v))]) == 1}


def he_features(slides):
    context, raw_means, summaries, geometry = [], [], [], []
    for s in slides:
        x = s.embeddings
        d2 = ((s.xy[:, None] - s.xy[None, :])**2).sum(axis=-1)
        np.fill_diagonal(d2, np.inf)
        nn = np.argsort(d2, axis=1, kind='stable')[:, :18]
        xc = center(x)
        small, large = xc[nn[:, :6]].mean(1), xc[nn].mean(1)
        context.append(np.column_stack((xc, center(small), center(large))))
        mean = x.mean(0)
        raw_means.append(np.r_[mean, mean + small.mean(0), mean + large.mean(0)])
        summaries.append(np.r_[mean, x.std(0)])
        density = 6 / (np.pi * np.maximum(d2[np.arange(len(nn)), nn[:, 5]], 1))
        geometry.append([np.log(len(x)), np.log(np.median(density))])
    return context, np.stack(raw_means), np.stack(summaries), np.asarray(geometry)


def streamed_spd(st, her):
    """Use at most one cached token slice and a fixed, low-dimensional covariance sketch."""
    projection = np.linalg.qr(np.random.default_rng(419).normal(size=(768, 12)))[0].astype(np.float32)
    rows = []
    for name, slides in (('stnet', st), ('her2st', her)):
        with ZipFile(ROOT / f'data/derived/{name}_kaiko_patch_moments.npz') as archive:
            for s in slides:
                with archive.open(f'{s.name}/identity.npy') as stream:
                    identity = json.loads(np.lib.format.read_array(stream, allow_pickle=False).item())
                if (identity['spots'] != s.spot_ids.tolist() or identity['xy'] != s.xy.tolist()
                        or identity['weight'] != s.audit['encoder_weight_sha256']):
                    raise ValueError(f'{s.name}: token/CLS identity mismatch')
                with archive.open(f'{s.name}/tokens.npy') as stream:
                    tokens = np.lib.format.read_array(stream, allow_pickle=False)
                if tokens.dtype != np.float16 or tokens.shape != (len(s.xy), 196, 768):
                    raise ValueError(f'{s.name}: frozen token shape mismatch')
                sampled = np.linspace(0, len(tokens) - 1, min(len(tokens), 48)).astype(int)
                z = center(tokens[sampled].astype(np.float32) @ projection)
                del tokens
                eig = np.linalg.eigvalsh(z.transpose(0, 2, 1) @ z / (z.shape[1] - 1))
                logged = np.log(np.maximum(eig, 0) + 1e-4)
                values = np.column_stack((logged.sum(1), logged[:, -3:]))
                rows.append(np.r_[values.mean(0), values.std(0), np.quantile(values, [.1, .9], axis=0).ravel()])
    return np.stack(rows)


@dataclass
class Assay:
    genes: dict
    counts: np.ndarray
    truth: np.ndarray
    halves: np.ndarray
    full_bounds: np.ndarray
    half_bounds: np.ndarray
    half_noise: np.ndarray

    def columns(self, genes):
        return np.array([self.genes.get(g, -1) for g in genes])


def prepare_assay(slide, genes, symbols=None):
    lookup = {g: j for j, g in enumerate(slide.genes)}
    columns = [lookup.get(g if symbols is None else symbols.get(g, ''), -1) for g in genes]
    keep = np.flatnonzero(np.asarray(columns) >= 0)
    genes = {genes[j]: k for k, j in enumerate(keep)}
    native_columns = [columns[j] for j in keep]
    y = slide.counts[:, native_columns]
    full = target(y, slide.library, 'log1p_cpm')
    halves = np.empty((len(FISSION_SEEDS), 2, *y.shape), dtype=np.float32)
    half_bound = np.zeros((2, y.shape[1]))
    factor = (1 - 1 / len(y))
    seeds = [[seed, zlib.crc32(slide.name.encode())] for seed in FISSION_SEEDS]
    for j, (a, la, b, lb) in enumerate(native_panel_splits(slide.counts, native_columns, seeds)):
        for k, (counts, library) in enumerate(((a, la), (b, lb))):
            halves[j, k] = target(counts, library, 'log1p_cpm')
            half_bound += np.mean(poisson_difference_bounds(counts, library), axis=1)
    full_bound = factor * np.mean(poisson_difference_bounds(y, slide.library), axis=1)
    _, _, noise = fission_moments(halves[:, 0], halves[:, 1])
    return Assay(genes, y, full, halves, full_bound, factor * half_bound / (2 * len(FISSION_SEEDS)), noise)


def train_responses(assays, train, genes):
    responses = []
    for i in train:
        cols = assays[i].columns(genes)
        if np.any(cols < 0):
            raise ValueError('Training panel must be measured on every training slide')
        responses.append(assays[i].truth[:, cols])
    return responses


def loss_pool(slides, valid, actual, prediction, within=False):
    """Sum patient-macro MSE over this inner held-patient partition."""
    patients = defaultdict(lambda: np.zeros(2))
    for i, y, p in zip(valid, actual, prediction):
        error = (center(y) - center(p)) if within else y - p
        finite = np.isfinite(error)
        patients[slides[i].patient] += [np.square(error[finite]).sum(), finite.sum()]
    return sum(a / b for a, b in patients.values())


def held_responses(assays, valid, genes):
    rows = []
    for i in valid:
        cols = assays[i].columns(genes)
        y = np.full((len(assays[i].truth), len(genes)), np.nan, dtype=np.float32)
        y[:, cols >= 0] = assays[i].truth[:, cols[cols >= 0]]
        rows.append(y)
    return rows


def noise_for_fit(assays, train, genes):
    sizes = np.array([len(assays[i].truth) for i in train], dtype=float)
    entries = [(assays[i].half_noise[c], assays[i].full_bounds[:, c].mean(0),
                assays[i].half_bounds[:, c].mean(0)) for i in train for c in [assays[i].columns(genes)]]
    half, lf, lh = np.average(np.stack(entries), axis=0, weights=sizes)
    # Match the full-depth training response units by the channelwise LP midpoint ratio.
    return half * np.where(lh > 1e-8, lf / np.maximum(lh, 1e-8), 1.), half


def ridge_predict(train_x, train_y, weight, query_x, penalties):
    fit = WeightedRidge(train_x, train_y, weight)
    return {alpha: query_x @ beta + bias for alpha, (beta, bias) in zip(penalties, fit.path(penalties))}


def exact_cgl(slides, train, query, response, weight, choice):
    """CPU reimplementation of the P1 float32 CLS normal equations."""
    x = np.concatenate([slides[i].embeddings for i in train])
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1e-7, sd, 1)
    z = [(slides[i].embeddings - mu) / sd for i in train]
    means = np.stack([a.mean(0) for a in z]).astype(np.float64)
    ym = np.stack([a.mean(0) for a in response])
    xm, y0 = weight @ means, weight @ ym
    means -= xm
    wx = np.concatenate([center(a) * np.sqrt(w / len(a)) for a, w in zip(z, weight)]).astype(np.float32)
    wy = np.concatenate([center(a) * np.sqrt(w / len(a)) for a, w in zip(response, weight)]).astype(np.float32)
    between = (means.T @ (weight[:, None] * means)).astype(np.float32)
    rhs = (means.T @ (weight[:, None] * (ym - y0))).astype(np.float32)
    m, a = choice
    beta = np.linalg.solve(between + m * (wx.T @ wx) + a * np.eye(len(mu), dtype=np.float32),
                           rhs + m * (wx.T @ wy))
    return {i: (((slides[i].embeddings - mu) / sd) - xm) @ beta + y0 for i in query}


def depth_targets(slides):
    logged = [np.log(np.maximum(s.library, 1))[:, None] for s in slides]
    levels = np.array([[np.log(max(np.median(s.library), 1)), log.mean()] for s, log in zip(slides, logged)])
    return levels, [center(a) for a in logged]


def depth_losses(slides, valid, truth, prediction):
    weights = slide_weights([slides[i].patient for i in valid]) * len({slides[i].patient for i in valid})
    return weights @ (truth - prediction)**2


def cw_leverage(fit, alpha, n_eff, multiplier):
    df_fraction = np.mean(fit.eig / (fit.eig + alpha))
    return float(min(.8, multiplier * df_fraction / n_eff))


def tune(slides, assays, context, means, depth_x, level, relative, fold):
    costs = defaultdict(float)
    depth_cost = np.zeros((len(depth_x), len(DEPTH_GRID), 2))
    depth_oof = []
    for inner_no, (train, valid, genes) in enumerate(fold['inner'], 1):
        weight = slide_weights([slides[i].patient for i in train])
        n_eff = len({slides[i].patient for i in train})
        y = train_responses(assays, train, genes)
        actual = held_responses(assays, valid, genes)
        fit = WithinDesign([context[i] for i in train], [center(a) for a in y])
        enc, dec, gain, _ = fit.gd(noise_for_fit(assays, train, genes)[0])
        for alpha in RIDGE_GRID:
            b = fit.ridge(alpha)
            base = [context[i] @ b for i in valid]
            costs[STRONG, alpha] += loss_pool(slides, valid, actual, base, within=True)
            if alpha not in HEAD_GRID:
                continue
            for rank in GD_RANKS:
                p = [((a @ enc[:, :rank]) * gain[:rank]) @ dec[:rank] for a in base]
                costs[GD, alpha, rank] += loss_pool(slides, valid, actual, p, within=True)
            e, d, c2 = fit.cw(alpha)
            can = [a @ e for a in base]
            for mult in CW_MULTIPLIERS:
                g = cw_gains(c2, cw_leverage(fit, alpha, n_eff, mult))
                p = [(a * g) @ d for a in can]
                costs[CW, alpha, mult] += loss_pool(slides, valid, actual, p, within=True)
        response = np.stack([a.mean(0) for a in y])
        for mult, alpha in CGL_GRID:
            b, _ = fit.cgl(means[train], response, weight, mult, alpha)
            costs[MATCHED, mult, alpha] += loss_pool(slides, valid, actual, [context[i] @ b for i in valid], True)
        # The spatial depth target shares the exact H&E feature bank and training Gram.
        depth_fit = WithinDesign.__new__(WithinDesign)
        depth_fit.__dict__.update(fit.__dict__)
        d = np.concatenate([relative[i] for i in train]).astype(np.float32)
        cross = np.zeros((len(fit.scale), 1), np.float32)
        for i in train:
            cross += ((context[i] - fit.mean) / fit.scale).T @ relative[i].astype(np.float32)
        depth_fit.cross = fit.axis.T @ (cross / len(d))
        for alpha in DEPTH_GRID:
            b = depth_fit.ridge(alpha)
            costs['delta', alpha] += loss_pool(slides, valid, [relative[i] for i in valid],
                                              [context[i] @ b for i in valid], True)
        pred = []
        for j, x in enumerate(depth_x):
            choices = ridge_predict(x[train], level[train], weight, x[valid], DEPTH_GRID)
            pred.append(choices)
            for a, alpha in enumerate(DEPTH_GRID):
                depth_cost[j, a] += depth_losses(slides, valid, level[valid], choices[alpha])
        depth_oof.append((valid, pred))
        print(f"  fold {fold['fold']} inner {inner_no}/3 | {n_eff} fitting patients", flush=True)
    chosen = {}
    for name in (STRONG, GD, CW, MATCHED, 'delta'):
        chosen[name] = min((key[1:] for key in costs if key[0] == name), key=lambda key: (costs[(name, *key)], key))
    # Each feature block selects its own penalties. The primary chooses nested block and alpha.
    by_design = [np.argmin(m, axis=0) for m in depth_cost]
    primary = [tuple(int(a) for a in np.unravel_index(np.argmin(depth_cost[:, :, j]), depth_cost.shape[:2]))
               for j in range(2)]
    residuals = np.empty((len(slides), 2))
    for ids, choices in depth_oof:
        for j, (design, a) in enumerate(primary):
            residuals[ids, j] = level[ids, j] - choices[design][DEPTH_GRID[a]][:, j]
    dweights = slide_weights([slides[i].patient for i in fold['train']])
    var = dweights @ (residuals[fold['train']]**2)
    return chosen, by_design, primary, var, {str(k): float(v) for k, v in costs.items()}


def fit_composition(slides, assays, train, query, genes, summary, weight):
    """Train log-ratio slide composition and independent NB sizes, including other."""
    observed = []
    for i in train:
        x = assays[i].counts[:, assays[i].columns(genes)]
        observed.append(np.c_[x, slides[i].library - x.sum(1)])
    raw = np.stack([a.sum(0) for a in observed]).astype(float) + .5
    logratio = np.log(raw[:, :-1] / raw[:, -1:])
    forecast = ridge_predict(summary[train], logratio, weight, summary[query], (100.,))[100.]
    q = np.c_[forecast, np.zeros(len(query))]
    q = np.exp(q - q.max(1, keepdims=True))
    proportions = q / q.sum(1, keepdims=True)
    numerator, denominator = np.zeros(len(genes) + 1), np.zeros(len(genes) + 1)
    for i, y, p, w in zip(train, observed, raw / raw.sum(1, keepdims=True), weight):
        mu = slides[i].library[:, None] * p
        numerator += w * np.mean((y - mu)**2 - y, axis=0)
        denominator += w * np.mean(mu**2, axis=0)
    phi = np.clip(denominator / np.maximum(numerator, 1e-12), .05, 1e5)
    return dict(zip(query, proportions)), phi


def fit_depth(slides, train, query, context, depth_x, level, relative, fit, chosen, by_design, primary):
    weight = slide_weights([slides[i].patient for i in train])
    forecasts = []
    for x, choice in zip(depth_x, by_design):
        alpha = [DEPTH_GRID[j] for j in choice]
        pair = ridge_predict(x[train], level[train], weight, x[query], sorted(set(alpha)))
        forecasts.append(np.column_stack([pair[a][:, j] for j, a in enumerate(alpha)]))
    for j, (design, a) in enumerate(primary):
        if by_design[design][j] != a:
            raise ArithmeticError('Depth feature/penalty selection mismatch')
    point = np.column_stack([forecasts[design][:, j] for j, (design, _) in enumerate(primary)])
    cross = sum(((context[i] - fit.mean) / fit.scale).T @ relative[i].astype(np.float32) for i in train)
    eig = fit.eig[:, None] + chosen['delta'][0]
    beta = fit.axis @ ((fit.axis.T @ cross / fit.n) / eig) / fit.scale[:, None]
    delta = {i: center(context[i] @ beta)[:, 0] for i in query}
    return dict(zip(query, point)), dict(zip(query, np.stack(forecasts, axis=1))), delta


def depth_shifts(reference, point, delta, var, p, phi):
    nodes, weights = np.polynomial.hermite.hermgauss(7)
    grid = np.linspace(delta.min(), delta.max(), 21)
    eval_at = np.r_[reference, point[0], point[0] + np.sqrt(2 * var[0]) * nodes, point[1] + grid]
    value, derivative = deft_readout(eval_at, p, phi)
    anchor, a = value[0], derivative[0]
    posterior = (weights / np.sqrt(np.pi)) @ value[2:9] - anchor
    if grid[0] == grid[-1]:
        spatial = np.zeros((len(delta), len(a)))
    else:
        j = np.clip(np.searchsorted(grid, delta) - 1, 0, len(grid) - 2)
        fraction = (delta - grid[j]) / (grid[j + 1] - grid[j])
        lookup = value[9:]
        spatial = center(lookup[j] + fraction[:, None] * (lookup[j + 1] - lookup[j]))
    return {LINEAR: (point[0] - reference) * a, PLUGIN: value[1] - anchor, POST: posterior,
            DELTA: posterior + spatial}, anchor, a


def safe_mean(a, axis=None):
    finite = np.isfinite(a)
    return divide(np.sum(np.where(finite, a, 0), axis=axis), finite.sum(axis=axis))


def corr(x, y, axis=0):
    x, y = x - x.mean(axis=axis, keepdims=True), y - y.mean(axis=axis, keepdims=True)
    return np.clip(divide(np.sum(x * y, axis=axis), np.sqrt(np.sum(x*x, axis=axis) * np.sum(y*y, axis=axis))), -1, 1)


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def obs_scores(y, pred):
    delta = y - pred
    return np.vstack(((delta**2).mean(0), delta.mean(0)**2, (center(delta)**2).mean(0), corr(y, pred)))


OBS = ('total_mse', 'between_slide_bias_mse', 'within_slide_mse', 'within_pearson')
GROUPS = ('gene', 'program')
LATENT = ('risk', 'signal', 'noise', 'predicted_variance', 'covariance')


def score_slide(rows, slide, assay, genes, prediction, axes):
    cols = assay.columns(genes)
    keep = cols >= 0
    cols = cols[keep]
    y = assay.truth[:, cols]
    half = assay.halves[..., cols]
    pca = axes[keep]
    m = [fission_moments(half[:, 0], half[:, 1]), fission_moments(half[:, 0] @ pca, half[:, 1] @ pca)]
    yf = y @ pca
    lp = assay.full_bounds[:, cols]
    for name, pred in prediction.items():
        p = slide.paired_rows(pred)[:, keep].astype(float, copy=False)
        obs = obs_scores(y, p)
        row = dict(slide=slide.name, patient=slide.patient, spots=len(y), genes=np.asarray(genes)[keep],
                   observed=obs, observed_program=obs_scores(yf, p @ pca),
                   full_risk_bounds=obs[2][None, :] - lp[::-1],
                   gene=latent_scores(p, m[0]), program=latent_scores(p @ pca, m[1]))
        rows[name].append(row)
    return dict(patient=slide.patient, slide=slide.name, cells=y.size, genes=tuple(np.asarray(genes)[keep]),
                fission_half=assay.half_noise[cols].mean(), half_lower=assay.half_bounds[0, cols].mean(),
                half_upper=assay.half_bounds[1, cols].mean(), full_lower=lp[0].mean(), full_upper=lp[1].mean())


def summarize(rows):
    """P1 error weighting and patient-macro fission moment summaries."""
    names = sorted(set.union(*(set(r['genes']) for r in rows)))
    patient, gene, programs = {}, defaultdict(list), []
    slide = {}
    for p in sorted({r['patient'] for r in rows}):
        group = [r for r in rows if r['patient'] == p]
        sizes = np.array([r['spots'] * len(r['genes']) for r in group])
        agg = lambda values: np.average(values, axis=0, weights=sizes)
        x = np.full((len(group), len(names)), np.nan)
        per_gene = defaultdict(list)
        prog = {k: agg([r['program'][k] for r in group]) for k in LATENT}
        for j, row in enumerate(group):
            r = row['observed']
            columns = np.searchsorted(names, row['genes'])
            x[j, columns] = r[3]
            for c, g in enumerate(row['genes']):
                per_gene[g].append(np.r_[row['spots'], r[:, c], [row['gene'][k][c] for k in LATENT]])
            slide[row['slide']] = dict(patient=p, spots=row['spots'], **dict(zip(OBS, safe_mean(r, axis=1))))
        gm = {}
        for g, records in per_gene.items():
            a = np.stack(records)
            value = np.average(a[:, 1:], weights=a[:, 0], axis=0)
            value[3] = safe_mean(a[:, 4])
            gm[g] = dict(zip((*OBS, *LATENT), value))
            gene[g].append(value)
        patient[p] = dict(zip(OBS, np.r_[agg([r['observed'][:3].mean(axis=1) for r in group]), safe_mean(safe_mean(x, axis=0))]))
        patient[p]['full_risk_bounds'] = agg([r['full_risk_bounds'].mean(1) for r in group])
        patient[p]['gene'] = {k: safe_mean([g[k] for g in gm.values()]) for k in LATENT}
        pr = latent_ratios(prog)
        patient[p]['program'] = {k: safe_mean(v) for k, v in {**prog, **pr}.items()}
        program_r = safe_mean([r['observed_program'][3] for r in group], axis=0)
        programs.append(dict(**prog, observed_r=program_r))
    gene_values = {g: dict(zip((*OBS, *LATENT), safe_mean(a, axis=0))) for g, a in gene.items()}
    for m in gene_values.values():
        m.update(latent_ratios(m))
    field = lambda k: safe_mean([v[k] for v in patient.values()])
    gm = {k: safe_mean([v[k] for v in gene_values.values()]) for k in (*LATENT, 'feve', 'r_disatt', 'ceiling')}
    pc = {k: safe_mean([r[k] for r in programs], axis=0) for k in (*LATENT, 'observed_r')}
    pc.update(latent_ratios(pc))
    return dict(**{k: field(k) for k in OBS}, patient=patient, slide=slide,
                gene_macro=gm, per_gene=gene_values, program_macro={k: safe_mean(v) for k, v in pc.items()},
                program_by_pc=pc, full_depth_risk_bounds=np.mean([v['full_risk_bounds'] for v in patient.values()], axis=0))


def paired(candidate, baseline, key, program=False, higher=False):
    ids = sorted(baseline['patient'])
    def vec(result):
        return np.array([(result['patient'][p]['program'] if program else result['patient'][p])[key] for p in ids], dtype=float)
    a, b = vec(candidate), vec(baseline)
    delta = a - b if higher else b - a
    valid = np.isfinite(delta)
    delta, b = delta[valid], b[valid]
    if not len(delta):
        return dict(gain=np.nan, ci95=[np.nan, np.nan], wins=0, patients=0, relative_gain=np.nan,
                    win_rate_ci95=[np.nan, np.nan], relative_gain_ci95=[np.nan, np.nan])
    relative = lambda m: np.divide(m[:, 0], m[:, 1], out=np.full(len(m), np.nan), where=m[:, 1] != 0)
    return dict(gain=float(delta.mean()), ci95=bootstrap(delta), wins=int((delta > 0).sum()), patients=len(delta),
                win_rate_ci95=bootstrap(delta > 0), relative_gain=float(delta.mean() / b.mean()),
                relative_gain_ci95=bootstrap(np.column_stack((delta, b)), relative))


def comparisons(summary, baseline):
    return {name: {**{k: paired(arm, summary[baseline], k, higher=k == 'within_pearson') for k in OBS},
                   'program_feve': paired(arm, summary[baseline], 'feve', program=True, higher=True)}
            for name, arm in summary.items() if name != baseline}


def axes_for_programs(response, weight):
    cov = sum(w * (z.T @ z) / len(z) for a, w in zip(response, weight) for z in [center(a)])
    return np.linalg.eigh(cov)[1][:, -8:][:, ::-1]


def fold_study(slides, assays, fold, feats, level, relative, rows, noises, svd_rows, depths, ext):
    context, means, summary, depth_x = feats
    chosen, by_design, primary, variances, costs = tune(slides, assays, context, means, depth_x, level, relative, fold)
    train, valid, genes = (fold[k] for k in ('train', 'test', 'genes'))
    query = valid + list(ext)
    weights = slide_weights([slides[i].patient for i in train])
    y = train_responses(assays, train, genes)
    ym = np.stack([a.mean(0) for a in y])
    fit = WithinDesign([context[i] for i in train], [center(a) for a in y])
    if chosen[STRONG][0] != fold['spatial_alpha']:
        print(f"  Replayed Ridge tuning selected {chosen[STRONG][0]}; Stage 2A used {fold['spatial_alpha']}", flush=True)
    slide_mu = ridge_predict(summary[train], ym, weights, summary[query], (fold['slide_alpha'],))[fold['slide_alpha']]
    ridge_b = fit.ridge(fold['spatial_alpha'])
    matched_b, bias = fit.cgl(means[train], ym, weights, *chosen[MATCHED])
    replay = exact_cgl(slides, train, query, y, weights, fold['cgl'])

    noise, half = noise_for_fit(assays, train, genes)
    e, d, gain, singular = fit.gd(noise)
    alpha, rank = chosen[GD]
    gd_b = ((fit.ridge(alpha) @ e[:, :rank]) * gain[:rank]) @ d[:rank]
    alpha, mult = chosen[CW]
    e, d, c2 = fit.cw(alpha)
    leverage = cw_leverage(fit, alpha, len(fold['train_patients']), mult)
    cw = cw_gains(c2, leverage)
    cw_b = ((fit.ridge(alpha) @ e) * cw) @ d
    point, designs, delta = fit_depth(slides, train, query, context, depth_x, level, relative, fit,
                                      chosen, by_design, primary)
    p, phi = fit_composition(slides, assays, train, query, genes, summary, weights)
    reference = float(weights @ level[train, 0])
    axes = axes_for_programs(y, weights)
    for j, i in enumerate(query):
        slide = slides[i]
        cgl = replay[i]
        shifts, anchor, a = depth_shifts(reference, point[i], delta[i], variances, p[i], phi)
        cw_within = context[i] @ cw_b
        arms = {CGL: cgl, STRONG: slide_mu[j] + context[i] @ ridge_b,
                MATCHED: means[i] @ matched_b + bias + context[i] @ matched_b,
                GD: slide_mu[j] + context[i] @ gd_b, CW: slide_mu[j] + cw_within,
                **{name: cgl + offset for name, offset in shifts.items()},
                COMBINED: cgl.mean(0) + shifts[POST] + cw_within}
        if i in ext:
            ext[i].append((genes, arms, point[i], delta[i]))
            continue
        cols = assays[i].columns(genes)
        observed = cols >= 0
        error = assays[i].truth[:, cols[observed]].mean(0) - cgl[:, observed].mean(0)
        a_o = a[observed]
        kappa = float(error @ a_o / (a_o @ a_o)) if a_o @ a_o > 0 else 0.
        arms[SCALAR] = cgl + kappa * a
        arms[EXACT] = cgl + (deft_readout(level[i, 0], p[i], phi)[0] - anchor)
        noises.append(score_slide(rows, slide, assays[i], genes, arms, axes))
        svd_rows.append(dict(slide=slide.name, patient=slide.patient, observed=np.array(genes)[observed],
                             residual=error, direction=a_o, log_median_library=level[i, 0], scalar=kappa))
        depths.append(dict(slide=slide.name, patient=slide.patient, truth=level[i], point=point[i],
                           designs=designs[i], spots=len(delta[i]), within_r=corr(relative[i][:, 0], delta[i]),
                           sse=float(np.sum((relative[i][:, 0] - delta[i])**2)), tss=float(np.sum(relative[i]**2))))
    fold.update(choices=chosen, inner_patient_loss_sums=costs, depth_choices=by_design,
                primary_depth=primary, depth_oof_variance=variances, reference_log_median=reference,
                nb_size_quantiles=np.quantile(phi, [0, .25, .5, .75, 1]), nb_other_size=phi[-1],
                gd_nonzero=int((gain > 0).sum()), gd_selected_nonzero=int((gain[:rank] > 0).sum()),
                gd_top_singular_values=singular[:8], gd_noise_sd=distribution(np.sqrt(noise)),
                half_noise_sd=distribution(np.sqrt(half)), cw_leverage=leverage,
                cw_nonzero=int((cw > 0).sum()), cw_top_canonical_r2=c2[:8])
    return axes


def svd_summary(rows):
    common = sorted(set.intersection(*(set(r['observed']) for r in rows)))
    matrices = []
    for row in rows:
        lookup = {g: j for j, g in enumerate(row['observed'])}
        columns = [lookup[g] for g in common]
        matrices.append(np.vstack([row[k][columns] for k in ('residual', 'direction')]))
    x, direction = np.stack(matrices).transpose(1, 0, 2)
    depth = np.array([r['log_median_library'] for r in rows])
    patients = np.array([r['patient'] for r in rows])

    def decompose(residual, a, ell):
        u, s, vt = np.linalg.svd(center(residual), full_matrices=False)
        align = vt[0] @ a.mean(0)
        leading = u[:, 0] * (1 if align >= 0 else -1)
        shares = s[:3]**2 / np.sum(s**2)
        return dict(shape=list(residual.shape), variance_shares=shares, variance_cumulative=np.cumsum(shares),
                    abs_cosine=abs(align) / np.linalg.norm(a.mean(0)), pearson_r=corr(leading, ell),
                    spearman_rho=corr(ranks(leading), ranks(ell)))

    groups = [patients == p for p in np.unique(patients)]
    return dict(genes=common, slides=decompose(x, direction, depth),
                patients=decompose(*[np.array([z[m].mean(0) for m in groups]) for z in (x, direction, depth)]),
                per_slide={r['slide']: {k: r[k] for k in ('patient', 'log_median_library', 'scalar')} for r in rows})


def depth_summary(rows):
    patients = np.array([r['patient'] for r in rows])
    groups = [patients == p for p in np.unique(patients)]
    group_means = lambda x: np.array([np.asarray(x)[m].mean(0) for m in groups])
    actual = group_means([r['truth'] for r in rows])
    scores = {}
    for label, pred in [('nested_choice', [r['point'] for r in rows]),
                        *[(name, [r['designs'][j] for r in rows]) for j, name in
                          enumerate(('cls_geometry', 'cls_geometry_spd'))]]:
        fitted = group_means(pred)
        scores[label] = {key: dict(r2=1 - np.sum((y - x)**2) / np.sum((y - y.mean())**2),
                                  pearson_r=corr(y, x), spearman_rho=corr(ranks(y), ranks(x)))
                         for key, y, x in zip(('median', 'mean_log'), actual.T, fitted.T)}
    rr, sse, tss = (np.array([v[k] for v in rows]) for k in ('within_r', 'sse', 'tss'))
    scores['within'] = dict(r=safe_mean(group_means(rr)), r2=np.mean([1 - sse[m].sum() / tss[m].sum() for m in groups]))
    return dict(scores=scores, slides=rows)


def noise_summary(rows):
    variables = ('fission_half', 'half_lower', 'half_upper', 'full_lower', 'full_upper')
    by_patient = defaultdict(list)
    for row in rows:
        raw = np.array([row[k] for k in variables])
        f, lo, hi, lf, hf = raw
        by_patient[row['patient']].append((row['cells'], np.r_[raw, f / 2, f * (lf + hf) / (lo + hi),
                                                                  (lf + hf) / (lo + hi)]))
    fields = (*variables, 'naive_half_variance', 'lp_scaled_fission_full', 'full_half_ratio')
    patients = {p: np.average([a for _, a in group], weights=[w for w, _ in group], axis=0)
                for p, group in sorted(by_patient.items())}
    values = np.stack(list(patients.values()))
    ci = bootstrap(values)
    comparison = {k: dict(estimate=x, ci95=ci[:, j]) for j, (k, x) in enumerate(zip(fields, values.mean(0)))}
    gaps = dict(half_minus_lower=values[:, 0] - values[:, 1], upper_minus_half=values[:, 2] - values[:, 0],
                scaled_minus_full_lower=values[:, 6] - values[:, 3], full_upper_minus_scaled=values[:, 4] - values[:, 6])
    return dict(estimates=comparison, paired_gaps={k: dict(estimate=v.mean(), ci95=bootstrap(v)) for k, v in gaps.items()},
                patients={p: dict(zip(fields, v)) for p, v in patients.items()})


def fixed_effect_summary(reference, noise):
    """Recover full-depth LP moment bounds from the P1 patient receipt."""
    if set(reference['patients']) != set(noise['patients']):
        raise ValueError('Fixed-effect receipt does not cover the same 23 STNet patients')
    observed, lower, upper = [], [], []
    for patient, metrics in sorted(reference['patients'].items()):
        mse = metrics['within_slide_mse']
        variance = mse / (1 - metrics['within_r2'])
        observed.append([mse, variance])
        lower.append(noise['patients'][patient]['full_lower'])
        upper.append(noise['patients'][patient]['full_upper'])
    mse, variance = np.mean(observed, axis=0)
    ell, u = np.mean(lower), np.mean(upper)
    feve = sorted(divide(variance - mse, [variance - u, variance - ell]))
    return {**{k: reference[k] for k in OBS}, 'full_depth_risk_bounds': [mse - u, mse - ell],
            'full_depth_pooled_feve_bounds': feve}


def transfer(slides, ext, p1, manifest, first_axes, union):
    truth = {i: external_truth(slides[i], manifest) for i in ext}
    mapping = frozen_crosswalk(p1)
    enabled = set.intersection(*(set(g) for g, *_ in next(iter(ext.values()))))
    common = sorted(enabled & {g for g in union if all(mapping.get(g) in s.genes for s in truth.values())})
    if not common:
        raise ValueError('No common measured genes for frozen transfer')
    # First-fold training PC loadings restricted to the shared transfer panel.
    axes = first_axes[[p1['folds'][0]['genes'].index(g) for g in common]]
    rows, noises, meta = defaultdict(list), [], {}
    for i, results in ext.items():
        indices = [[g.index(symbol) for symbol in common] for g, *_ in results]
        pred = {name: np.mean([arms[name][:, c] for (_, arms, _, _), c in zip(results, indices)], axis=0)
                for name in results[0][1]}
        assay = prepare_assay(truth[i], common, mapping)
        noises.append(score_slide(rows, truth[i], assay, common, pred, axes))
        meta[truth[i].name] = dict(patient=truth[i].patient, spots=len(truth[i].library), he_spots=len(slides[i].xy),
                                  library=distribution(truth[i].library), native_zero_fraction=1 - np.count_nonzero(truth[i].counts) / truth[i].counts.size,
                                  predicted_depth=np.mean([a for _, _, a, _ in results], axis=0),
                                  observed_depth=depth_targets([truth[i]])[0][0])
    return dict(genes=common, gene_map={g: mapping[g] for g in common}, sections=meta,
                metrics={k: summarize(v) for k, v in rows.items()}, noise=noise_summary(noises))


def verdict(result):
    patient = result[COHORT]['metrics']
    cgl = patient[CGL]['between_slide_bias_mse']
    privileged = patient[SCALAR]['between_slide_bias_mse']
    reduction = (cgl - privileged) / cgl
    cosine = result['T1_svd']['slides']['abs_cosine']
    r2 = result['T1_depth']['scores']['nested_choice']['median']['r2']
    if reduction >= .3 and cosine >= .6 and r2 >= .3:
        t1 = 'Go'
    elif reduction >= .3 and cosine >= .6:
        t1 = 'Partial / Mechanistic'
    elif reduction < .1:
        t1 = 'Kill'
    else:
        t1 = 'Intermediate / criteria unmet'
    gates = {}
    transfer_metrics = result['HER2ST']['metrics']
    for name in (GD, CW):
        basis = patient[STRONG]['program_macro']['feve']
        gain = (patient[name]['program_macro']['feve'] - basis) / basis if basis > 0 else None
        ci = result[COHORT]['vs_ridge'][name]['within_slide_mse']
        ext = transfer_metrics[STRONG]['within_slide_mse'] - transfer_metrics[name]['within_slide_mse']
        gates[name] = dict(ci95=ci['ci95'], relative_ci95=ci['relative_gain_ci95'],
                           within_r=patient[name]['within_pearson'], program_feve_relative_gain=gain,
                           wins=ci['wins'], external_within_mse_gain=ext, relative_within_mse_gain=ci['relative_gain'],
                           passed=bool(ci['ci95'][0] > 0 and patient[name]['within_pearson'] >= .16
                                       and gain is not None and gain >= .25 and ci['wins'] >= 16 and ext > 0))
    no_material_gain = all(a['relative_ci95'][1] < .01 for a in gates.values())
    t2 = ('Go' if any(a['passed'] for a in gates.values()) else
          'Kill' if no_material_gain else 'Intermediate / criteria unmet')
    return dict(T1=dict(decision=t1, reduction=reduction, mse=privileged, cosine=cosine, depth_r2=r2,
                        beats_reported_convex_hull=bool(privileged < .2725)),
                T2=dict(decision=t2, arms=gates, material_within_mse_gain=.01))


ASSUMPTIONS = {
    'Assay and panels': 'Native integer counts and all available spots. Denominator sums every native column and clamps at one. top250_mean uses pooled training spots and stable Ensembl tie-breaking. Every inner and outer training partition ranks its own panel.',
    'Patient independence': 'STNet outer seed 42 and inner seed 42 + one-based fold. P1 and Stage 2A split and panel receipts are checked. OOF losses weight observed cells within patients and then patients equally. Paired bootstrap resamples patients 10,000 times with seed 1729.',
    'P1 replay': 'Original CLS-only CGL and Stage 2A StrongDecoupledRidge refit from the same training partitions and stored nested penalties using NumPy. Matched CGL uses patient-weighted slide means, spot-weighted within loss, multipliers 2 and 8, and penalties 0.1, 1 and 10. The Strong spatial penalty search replays the Stage 2A 0.1 to 1e5 decade grid.',
    'H&E features': 'All 768 frozen Kaiko CLS channels at local, Euclidean 6-NN and 18-NN scales. Center each spatial block over the section and fit scales on training data. Slide depth uses CLS mean/SD and log spot count plus median log 6-NN density. The SPD arm adds means, SD and 10/90% quantiles of log covariance trace in log-matrix coordinates and leading three logged eigenvalues in a 12-dimensional fixed projection, ridge 1e-4, at up to 48 equally spaced spots per slice. Projection seed 419. T2 uses the common CLS-only bank.',
    'DEFT NB': 'Predict native count log ratios relative to other from H&E CLS mean/SD by weighted Ridge (alpha 100, pseudocount 0.5). Fit one NB size per gene and other from training-only within-section moment residuals with size bounds 0.05 and 1e5. The independent NB model fixes composition within each section. The exponential of log depth sets expected total intensity and the PGF uses the random total for normalization.',
    'Depth calibration': 'Center at the equal-patient training log median. Select slide block and Ridge penalty and spot Ridge penalty in grouped CV over 0.1, 1, 10, 100, 1e3, 1e4. Posterior uses a Gaussian centered at H&E log-median prediction with variance from cross-fitted residual MSE and seven Gauss–Hermite nodes. The centered spatial plug-in around predicted mean log depth uses 21 interpolation knots.',
    'Alignment': 'SVD uses the intersection across all outer panels and test-slide observation masks. Center residual columns across rows. Equal weight per slide within patient. Align the singular-pair sign to the averaged analytic direction. Depth correlations use the matching slide or patient log median.',
    'Fission estimand': 'Five fixed seeds 4201–4205 with slide-specific CRC32. Thin the full native integer table before extracting any panel. Sum each native half library separately. Retained panel counts and half libraries are invariant to panel selection. Conditional independence requires fixed-intensity independent Poisson sampling.',
    'Variance bridge': 'Compute half-depth variance directly by half disagreement. Compare against half-depth S4/S3. Calculate full-depth S4/S3 independently. The fission-to-full bridge multiplies by the ratio of full and half LP midpoints. The bridge is LP-calibrated and shares information with the resulting full-depth check. Use an unscaled full-depth LP interval for latent risk on the full target.',
    'Programs and FEVE': 'Use eight training-only PCs of patient-weighted centered log-CPM covariance. Restrict rows of the training loadings to observed genes. Aggregate moment numerators and denominators before taking ratios. FEVE and deattenuated r are plug-in ratios with undefined cases omitted and finite estimates kept unclipped. r ceiling is the estimated reliability square root on half-depth observations.',
    'GD RRR': 'On an orthonormal training feature projection, whiten genes by channelwise fission SD calibrated to full depth. Use the known-noise rectangular Gavish–Donoho Frobenius shrinker and apply its response contraction to the base Ridge prediction. Train-only CV selects Ridge alpha in 0.1, 1, 10, 100 and rank cap in 8, 32, 128, 250. Diagonal whitening gives an approximate spiked-noise model under heteroscedastic spatial counts.',
    'Curds & Whey': 'Use eigencoordinates of regularized CCA between the fitted Ridge responses and training responses. Apply positive-part C&W-GCV factors. Grouped CV selects Ridge alpha over 0.1, 1, 10, 100 and effective df multiplier over 0.25, 1, 4, 16, 64. Leverage is multiplier times mean Ridge smoother eigenvalue divided by distinct training patients, capped at 0.8.',
    'External': 'Only HER2ST A1, B1, C1 and D1. Average five STNet-only frozen predictions and score the intersection of all five fold panels and four measured external panels after reciprocal unique offline HGNC mapping from P1. Use the first STNet fold PC loadings restricted to this intersection. Full H&E nodes enter prediction and RNA rows are paired after prediction.',
    'Decisions': 'T1 shares use centered SVD. T2 gate uses the change in the macro of eight half-depth program FEVE ratios, relative to a positive Ridge FEVE. For the qualitative practical-gain criterion, use a 1% relative within-MSE margin and require both upper 95% confidence limits to fall below it. This operational margin was supplied when interpreting the results.',
}


def fmt(x):
    if x is None or not np.isfinite(x):
        return 'NA'
    return f'{x:.5f}'


def interval(ci):
    return '[' + ', '.join(map(fmt, ci)) + ']'


def render(r):
    st, her = r[COHORT], r['HER2ST']
    t1, t2 = r['decision']['T1'], r['decision']['T2']
    out = ['# P0 DEFT and FISSION-FEVE', '',
           f"STNet includes 23 patients, 67 sections and 30,187 spots. HER2ST includes A1, B1, C1 and D1 and "
           f"{len(her['genes'])} common scored genes. Runtime was {r['runtime']['seconds']:.1f} s and "
           f"peak process working set was {r['runtime']['peak_bytes'] / 1e9:.3f} GB.", '',
           '## Assumptions & Choices', '', '| Choice | Implementation |', '|---|---|',
           *[f'| {k} | {v} |' for k, v in r['assumptions'].items()], '',
           '## T1.1 P1 replay and residual spectrum', '',
           '| P1 arm | Mean MSE | Total MSE | Within MSE | Within r | Largest absolute replay discrepancy |',
           '|---|---:|---:|---:|---:|---:|']
    for name, error in st['p1_replay_error'].items():
        a = st['metrics'][name]
        out.append(f"| {name} | {fmt(a[OBS[1]])} | {fmt(a[OBS[0]])} | {fmt(a[OBS[2]])} | {fmt(a[OBS[3]])} | {max(error.values()):.3g} |")
    out += ['', '| Residual matrix | PC1 / PC2 / PC3 variance | Cumulative 1 / 2 / 3 | Absolute cosine | Pearson r | Spearman rho |',
            '|---|---:|---:|---:|---:|---:|']
    for label in ('slides', 'patients'):
        a = r['T1_svd'][label]
        shares = [' / '.join(f'{v:.2%}' for v in a[k]) for k in ('variance_shares', 'variance_cumulative')]
        out.append(f"| {label} {a['shape'][0]} x {a['shape'][1]} | {' | '.join(shares)} | {fmt(a['abs_cosine'])} | {fmt(a['pearson_r'])} | {fmt(a['spearman_rho'])} |")
    out += ['', '## T1.2 Privileged diagnostics', '',
            'The scalar uses exactly one fitted coefficient on each test section. Both diagnostics use training/H&E-derived proportions and dispersions. They consume held-out RNA during diagnosis.', '',
            '| Arm | Slide-mean MSE | Reduction | Paired gain 95% CI | Relative reduction 95% CI | Patient wins | Below 0.2725 |',
            '|---|---:|---:|---:|---:|---:|---|']
    for name in (SCALAR, EXACT):
        a, b = st['metrics'][name], st['vs_cgl'][name][OBS[1]]
        relative_ci = '[' + ', '.join(f'{x:.2%}' for x in b['relative_gain_ci95']) + ']'
        out.append(f"| {name} | {fmt(a[OBS[1]])} | {b['relative_gain']:.2%} | {interval(b['ci95'])} | {relative_ci} | {b['wins']}/23 | {a[OBS[1]] < .2725} |")
    out += ['', '## T1.3 Held-out depth prediction', '',
            '| H&E features | Target | Patient R² | Pearson r | Spearman rho |', '|---|---|---:|---:|---:|']
    for mode, a in r['T1_depth']['scores'].items():
        if mode == 'within':
            out.append(f"| Centered CLS local + 6-NN + 18-NN | Within log depth | {fmt(a['r2'])} | {fmt(a['r'])} | NA |")
            continue
        for label, v in a.items():
            out.append(f"| {mode} | {label} | {fmt(v['r2'])} | {fmt(v['pearson_r'])} | {fmt(v['spearman_rho'])} |")
    out += ['', '## T1.4 H&E-only deployment and frozen transfer', '',
            '| Cohort / arm | Slide-mean MSE | Total MSE | Within r | Paired mean-MSE gain CI | Paired total-MSE gain CI | Paired within-r gain CI |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for cohort, s in ((COHORT, st), ('HER2ST', her)):
        for name in (CGL, LINEAR, PLUGIN, POST, DELTA, COMBINED):
            a = s['metrics'][name]
            c = s['vs_cgl'].get(name)
            ci = [interval(c[k]['ci95']) if c else '—' for k in (OBS[1], OBS[0], OBS[3])]
            out.append(f"| {cohort} / {name} | {fmt(a[OBS[1]])} | {fmt(a[OBS[0]])} | {fmt(a[OBS[3]])} | {' | '.join(ci)} |")
    out += ['', '## T2.1 Fission and Last–Penrose', '',
            'For half-depth transforms A and B and within-slide centering P, the conditional expectation of '
            'mean[(Pp−PA)(Pp−PB)] equals mean[(Pp−Pm½)²] under independent Poisson thinning. '
            'The expected half disagreement mean[(PA−PB)²]/2 is the observation variance after centering. '
            'For each gene, split the native library into its count and the complementary count. The order-k Poisson difference term sums '
            'squared mixed backward differences of log-CPM weighted by the corresponding binomial count coefficients. '
            'The alternating series through orders 4 and 3 gives S4 and S3, which bracket expected noise. '
            'The within-centering multiplier is 1−1/n. Full-depth latent risk is bracketed by observed within MSE minus S3 and minus S4. '
            'The log transform and the changing denominator affect the depth ratio, especially at small counts. The linear variance rule Vfull=Vhalf/2 is checked as a separate approximation.', '',
            '| STNet variance diagnostic | Estimate | Patient bootstrap 95% CI |', '|---|---:|---:|']
    for k, a in st['noise']['estimates'].items():
        out.append(f"| {k} | {fmt(a['estimate'])} | {interval(a['ci95'])} |")
    out += ['', 'The previous project endpoints were 0.545242 and 0.573377. The JSON gives paired half-depth disagreement checks, full-depth bridge gaps and patient-level full-depth risk bounds.', '',
            '## T2.2 Same-feature response heads', '',
            '| Cohort / arm | Within MSE | Within r | Half risk gene / PC | Half FEVE gene / PC | Deattenuated r gene / PC | Ceiling gene / PC | Observed PC r | Full-depth latent risk interval |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cohort, s in ((COHORT, st), ('HER2ST', her)):
        for name in (STRONG, CGL, MATCHED, GD, CW, COMBINED):
            a = s['metrics'][name]
            f = [' / '.join(fmt(a[k][v]) for k in ('gene_macro', 'program_macro')) for v in ('risk', 'feve', 'r_disatt', 'ceiling')]
            out.append(f"| {cohort} / {name} | {fmt(a[OBS[2]])} | {fmt(a[OBS[3]])} | {' | '.join(f)} | "
                       f"{fmt(a['program_macro']['observed_r'])} | {interval(a['full_depth_risk_bounds'])} |")
    a = st['fixed_effect_receipt']
    out += ['', f"The archived P1 FixedEffectPoisson + V_i observed within MSE is {fmt(a[OBS[2]])} and within r is {fmt(a[OBS[3]])}. "
            f"The same-patient full-depth risk bracket is {interval(a['full_depth_risk_bounds'])} and pooled FEVE bracket is {interval(a['full_depth_pooled_feve_bounds'])}. "
            'The P1 receipt stores aggregate errors. Half-depth, gene-wise and program-wise scores for this arm require aligned spot predictions.', '',
            '| STNet vs same-feature Ridge | Within MSE gain | Paired 95% CI | Wins | Relative program FEVE gain | External within MSE gain |',
            '|---|---:|---:|---:|---:|---:|']
    for name in (MATCHED, GD, CW, COMBINED):
        a = st['vs_ridge'][name][OBS[2]]
        b = her['vs_ridge'][name][OBS[2]]
        base = st['metrics'][STRONG]['program_macro']['feve']
        effect = divide(st['metrics'][name]['program_macro']['feve'] - base, base)
        out.append(f"| {name} | {fmt(a['gain'])} | {interval(a['ci95'])} | {a['wins']}/23 | {fmt(100 * effect)}% | {fmt(b['gain'])} |")
    out += ['', 'Primary method references', '',
            '- [Last and Penrose, Lectures on the Poisson Process](https://stoch.math.kit.edu/img/Last/lastpenrose2017.pdf)',
            '- [Gavish and Donoho, Optimal Shrinkage of Singular Values](https://arxiv.org/abs/1405.7511)',
            '- [Breiman and Friedman, Predicting Multivariate Responses in Multiple Linear Regression](https://www.stat.berkeley.edu/users/breiman/curds-whey-all.pdf)', '',
            '## Prespecified Go / Kill decisions', '',
            '| Probe | Go | Partial / Kill | Observed | Decision |', '|---|---|---|---|---|',
            f"| T1 DEFT | Scalar reduction ≥30% and MSE ≤0.2876, cosine ≥0.60, patient depth R² ≥0.30 | "
            f"Partial / Mechanistic requires reduction ≥30% and cosine ≥0.60 with R² <0.30. Kill if reduction <10%. | "
            f"Reduction {t1['reduction']:.2%}, MSE {fmt(t1['mse'])}, cosine {fmt(t1['cosine'])}, R² {fmt(t1['depth_r2'])} | {t1['decision']} |",
            f"| T2 FISSION-FEVE + spectral shrinkage | Positive paired 95% CI, r ≥0.16, program FEVE gain ≥25%, ≥16/23 wins, HER2ST same direction | "
            f"Kill if both matched shrinkage heads show no material within-MSE gain | Relative-gain CI upper ends "
            f"{t2['arms'][GD]['relative_ci95'][1]:.2%} (GD), {t2['arms'][CW]['relative_ci95'][1]:.2%} (C&W) | {t2['decision']} |", '']
    if t1['decision'] == 'Kill':
        out += ['The tested scalar depth direction accounts for less than 10% of section-mean error. Residual biological and other technical variation remain possible.']
    if t1['decision'] == 'Partial / Mechanistic':
        out += ['The analytic depth direction explains substantial residual error using privileged alignment. The held-patient H&E depth fit falls below the deployment criterion.']
    if t2['decision'] == 'Kill':
        out += ['These shrinkage heads leave the within-section bottleneck largely intact with the tested frozen H&E representation. The conditional-Poisson half-depth fission estimand remains available for evaluating new representations.']
    return '\n'.join(out) + '\n'


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    start = perf_counter()
    p1 = read_json(ROOT / 'results/pilot_p1_enrichment.json')
    stage = read_json(ROOT / 'results/stage2a_morphofield.json')[COHORT]
    manifest = read_json(ROOT / 'DATA_MANIFEST.json')
    st, her = load_slides(p1, manifest)
    slides = st + her
    plan = make_plan(st, p1, stage)
    union = sorted(set().union(*(set(f['genes']) | set().union(*(set(g) for _, _, g in f['inner'])) for f in plan)))
    checkpoint(f'Derived STNet and frozen HER2ST loaded | gene union {len(union)}', start)
    depth, relative = depth_targets(st)
    native = dict(library=distribution(np.concatenate([s.library for s in st])),
                  slides={s.name: dict(patient=s.patient, spots=len(s.library), library=distribution(s.library),
                                       shape=s.counts.shape, zero_fraction=1 - np.count_nonzero(s.counts) / s.counts.size)
                          for s in st})
    native['negative_library'] = sum(int(np.any(s.library < 0)) for s in st)
    native['patient_library'] = {p: distribution(np.concatenate([s.library for s in st if s.patient == p]))
                                 for p in sorted({s.patient for s in st})}
    assays = {}
    for i, s in enumerate(st):
        assays[i] = prepare_assay(s, union)
        s.counts = None  # Release each native mmap after the fixed gene-union pass.
        if (i + 1) % 15 == 0:
            checkpoint(f'Prepared count fission {i + 1}/{len(st)}', start)
    checkpoint('Native fission ready', start)
    context, means, summary, geo = he_features(slides)
    spd = streamed_spd(st, her)
    checkpoint('Frozen H&E context and slice-streamed SPD ready', start)
    basics = np.column_stack((summary, geo))
    feats = context, means, summary, (basics, np.column_stack((basics, spd)))
    rows, noises, svd_rows, depths = defaultdict(list), [], [], []
    external = {i: [] for i in range(len(st), len(slides))}
    first_axes = None
    for fold in plan:
        axes = fold_study(slides, assays, fold, feats, depth, relative, rows, noises, svd_rows, depths, external)
        if first_axes is None:
            first_axes = axes
        checkpoint(f"Outer fold {fold['fold']}/5 complete", start)
    summaries = {k: summarize(v) for k, v in rows.items()}
    ref = p1['references']['log1p_cpm']
    errors = {k: {o: abs(summaries[k][o] - ref[k][o]) for o in OBS} for k in (CGL, STRONG)}
    if any(max(v.values()) > 2e-5 for v in errors.values()):
        raise ArithmeticError(f'P1 replay tolerance exceeded: {errors}')
    fixed = p1[COHORT]['FixedEffectPoisson_Realloc (mean + V_i)']['secondary']['log1p_cpm']
    her2st = transfer(slides, external, p1, manifest, first_axes, union)
    her2st.update(vs_cgl=comparisons(her2st['metrics'], CGL), vs_ridge=comparisons(her2st['metrics'], STRONG),
                  crosswalk_sha256=p1['HER2ST']['crosswalk_sha256'])
    st_noise = noise_summary(noises)
    result = dict(status='complete', assumptions=ASSUMPTIONS, folds=plan, T1_svd=svd_summary(svd_rows),
                  T1_depth=depth_summary(depths), HER2ST=her2st,
                  STNet=dict(audit=native, metrics=summaries, noise=st_noise,
                             p1_replay_error=errors, p1_reference=ref, vs_cgl=comparisons(summaries, CGL),
                             vs_ridge=comparisons(summaries, STRONG), fixed_effect_receipt=fixed_effect_summary(fixed, st_noise)),
                  runtime=dict(seconds=perf_counter() - start, peak_bytes=peak_bytes(), python=sys.executable,
                               python_version=sys.version.split()[0], numpy_version=np.__version__,
                               blas_threads={v: os.environ[v] for v in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                                         'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}))
    result['decision'] = verdict(result)
    json_payload = json.dumps(clean_json(result), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    markdown = render(result)
    checkpoint('Reports verified for publication to results', start)
    OUTPUT.with_suffix('.md').write_text(markdown, encoding='utf-8')
    OUTPUT.with_suffix('.json').write_text(json_payload, encoding='utf-8')
    checkpoint('Probe complete', start)


if __name__ == '__main__':
    main()
