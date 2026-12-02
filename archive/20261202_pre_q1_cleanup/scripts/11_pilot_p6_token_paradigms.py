"""Execute the patient-held-out P6 comparison and frozen HER2ST transfer."""

import os

THREAD_KEYS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
os.environ.update(dict.fromkeys(THREAD_KEYS, '1'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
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
from virtualst.pilots.p4_poststrat_count import EXTERNAL, WeightedRidge, bootstrap, nb_readouts, slide_weights
from virtualst.pilots.p6_token_paradigms import (
    count_composition, fit_pca, grid_energy, marker_attribution, median_bandwidth,
    multiplicative_deconvolution, neighborhood, nested_quantiles, projection_energy,
    rff_embedding, scrambled_energy, spot_quantiles, token_histograms, training_rows,
)

try:
    P5 = SimpleNamespace(**runpy.run_path(str(ROOT / 'scripts/10_probe_deft_fission.py')))
finally:
    os.environ.update(dict.fromkeys(THREAD_KEYS, '1'))

BASE = 'Base_CGL_Ridge'
CLS = 'CLS_Dist_Control'
L1 = 'Token_Linear_L1'
Q = 'TwoLevel_Quantiles'
TAPD = 'TAPD_RateDeconv'
EB = 'TAPD_EB_Context'
K1 = 'K1_RFF_DistReg'
VC = 'VC_SpatialGrid'
NOINT = 'VC_NoInteraction'
SHUFFLED = 'VC_ShuffledGrid'
PROBE = 'G_inf_NonlinearProbe'
COMBINED = 'Combined_BestMean_BestWithin'
ARMS = (CLS, L1, Q, K1, VC, NOINT, SHUFFLED)
HEAD_ALPHA = (.01, .1, 1., 10.)
MEAN_RANK = (3, 10, 24)
EB_ALPHA = (None, 1., 10., 100.)
STEPS = (20, 50, 100)
TOKEN_PATHS = ('data/derived/stnet_kaiko_patch_moments.npz', 'data/derived/her2st_kaiko_patch_moments.npz')
OUTPUT = ROOT / 'results/pilot_p6_token_paradigms'


def stream_tokens(slides, scratch):
    """Single sequential payload read, in archive order, with no raw staging copy."""
    slices, cursor = {}, 0
    for slide in slides:
        slices[slide.name] = slice(cursor, cursor + len(slide.xy))
        cursor += len(slide.xy)
    shapes = dict(tokens=(cursor, 196, 64), moments=(cursor, 1536), quantile=(cursor, 160), grid=(cursor, 2))
    size = sum(int(np.prod(shape)) * (2 if name == 'tokens' else 4) for name, shape in shapes.items())
    if size >= 1_500_000_000:
        raise MemoryError('compact feature budget exceeded')
    arrays = {name: np.lib.format.open_memmap(scratch / f'{name}.npy', mode='w+',
              dtype=np.float16 if name == 'tokens' else np.float32, shape=shape) for name, shape in shapes.items()}
    projection = np.linalg.qr(np.random.default_rng(419).normal(size=(768, 64)))[0].astype(np.float32)
    rng = np.random.default_rng(41901)
    slide_by_name = {s.name: s for s in slides}
    audit, sizes = {}, {}
    for path, group in zip(TOKEN_PATHS, (slides[:-len(EXTERNAL)], slides[-len(EXTERNAL):])):
        start = perf_counter()
        names = {s.name for s in group}
        with ZipFile(ROOT / path) as archive:
            entries = [r for r in archive.infolist() if r.filename.endswith('/tokens.npy')]
            if len(entries) != len(names) or {r.filename.split('/')[0] for r in entries} != names:
                raise ValueError(f'{path}: unexpected frozen token inventory')
            for info in sorted(entries, key=lambda entry: entry.header_offset):
                name = info.filename.split('/')[0]
                slide, block = slide_by_name[name], slices[name]
                with archive.open(info) as source:
                    version = np.lib.format.read_magic(source)
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(source) if version == (1, 0) else (
                        np.lib.format.read_array_header_2_0(source))
                    if shape != (len(slide.xy), 196, 768) or dtype != np.dtype('<f2') or fortran:
                        raise ValueError(f'{name}: invalid token shape, storage order or dtype')
                    for offset in range(0, shape[0], 32):
                        count = min(32, shape[0] - offset)
                        raw = source.read(count * 196 * 768 * dtype.itemsize)
                        z = np.frombuffer(raw, dtype).astype(np.float32).reshape(count, 196, 768)
                        if not np.all(np.isfinite(z)):
                            raise ValueError(f'{name}: nonfinite tokens')
                        rows = slice(block.start + offset, block.start + offset + count)
                        reduced = (z.reshape(-1, 768) @ projection).reshape(count, 196, 64)
                        arrays['tokens'][rows] = reduced
                        arrays['moments'][rows] = np.column_stack((z.mean(1), z.std(1)))
                        projected = arrays['tokens'][rows].astype(np.float32)
                        arrays['quantile'][rows] = spot_quantiles(projected[..., :32])
                        arrays['grid'][rows] = np.column_stack((grid_energy(projected), scrambled_energy(projected, rng)))
                    if source.read(1):
                        raise ValueError(f'{name}: trailing bytes in token member')
                with archive.open(f'{name}/identity.npy') as source:
                    identity = json.loads(np.lib.format.read_array(source, allow_pickle=False).item())
                if (identity['spots'] != slide.spot_ids.tolist() or identity['xy'] != slide.xy.tolist()
                        or identity['weight'] != slide.audit['encoder_weight_sha256']):
                    raise ValueError(f'{name}: frozen token identity mismatch')
                sizes[name] = shape
        audit[path] = dict(archive_opens=1, token_member_reads=len(entries), bytes=sum(x.file_size for x in entries),
                           seconds=perf_counter()-start)
        print(f'P6 token stream {Path(path).name} closed in {audit[path]["seconds"]:.1f}s', flush=True)
    for array in arrays.values():
        array.flush()
    return slices, dict(archives=audit, compact_bytes=size, slide_token_shapes=sizes)


def fit_backends():
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_info
    return MiniBatchKMeans, HistGradientBoostingRegressor, threadpool_info


def phase_setup(slides):
    context, means, summary, geometry = P5.he_features(slides)
    neighbors = []
    for s in slides:
        delta = np.sum((s.xy[:, None] - s.xy[None, :])**2, axis=2)
        np.fill_diagonal(delta, np.inf)
        neighbors.append(np.argsort(delta, axis=1, kind='stable')[:, :18])
    return context, means, summary, np.column_stack((summary, geometry)), neighbors


def slide_and_spot_weights(slides, ids):
    w = slide_weights([slides[i].patient for i in ids])
    return w, np.repeat(w / np.array([len(slides[i].xy) for i in ids]), [len(slides[i].xy) for i in ids])


def sample_tokens(bank, slices, slides, train, rng):
    patients = defaultdict(list)
    for i in train:
        block = slices[slides[i].name]
        patients[slides[i].patient].append(np.arange(block.start, block.stop))
    samples = []
    for donor in sorted(patients):
        pool = np.concatenate(patients[donor])
        idx = rng.choice(pool, size=4096)
        samples.append(bank[idx, rng.integers(196, size=len(idx))].astype(np.float32))
    return np.concatenate(samples)


def fit_dictionary(sample, seed, cls):
    return cls(64, batch_size=2048, n_init=3, max_iter=40, max_no_improvement=18,
               random_state=seed).fit(sample).cluster_centers_


def cls_distribution(slides, train, ids, spot_weights, neighbors):
    pca = fit_pca(np.concatenate([slides[i].embeddings for i in train]), spot_weights, 48)
    compressed = {i: pca(slides[i].embeddings) for i in ids}
    mean = {i: nested_quantiles(x) for i, x in compressed.items()}
    within = {i: P5.center(neighborhood(x, neighbors[i], quantiles=True)) for i, x in compressed.items()}
    return compressed, mean, within


def fit_features(slides, train, query, store, slices, geometry, seed, dictionary_cls):
    """Learn each representation on explicitly admitted patients before applying it."""
    train = training_rows([s.patient for s in slides], train, query).tolist()
    ids = train + list(query)
    _, _, _, _, nn = geometry
    _, wspot = slide_and_spot_weights(slides, train)
    blocks = {i: slices[slides[i].name] for i in ids}
    rng = np.random.default_rng(seed)
    sample = sample_tokens(store['tokens'], slices, slides, train, rng)
    centers = fit_dictionary(sample, seed, dictionary_cls)
    sigma = median_bandwidth(sample, rng)
    frequency = (np.random.default_rng(419).standard_normal((64, 512), dtype=np.float32) / sigma)
    phase = np.random.default_rng(420).uniform(0, 2*np.pi, size=512).astype(np.float32)
    hist, rff, morph, moments = {}, {}, {}, {}
    for i, block in blocks.items():
        hist_parts, rff_parts, morph_parts = [], [], []
        tokens = store['tokens'][block]
        for a in range(0, len(tokens), 32):
            z = tokens[a:a+32].astype(np.float32)
            hist_parts.append(token_histograms(z, centers))
            rff_parts.append(rff_embedding(z, frequency, phase))
            morph_parts.append(z.mean(1))
        hist[i] = np.concatenate(hist_parts)
        rff[i] = np.concatenate(rff_parts)
        morph[i] = np.concatenate(morph_parts)
        moments[i] = store['moments'][block]

    def compress(rows, dims, scale=True):
        pca = fit_pca(np.concatenate([rows[i] for i in train]), wspot, dims, scale)
        return {i: pca(rows[i]) for i in ids}

    low_cls, cls_mean, cls_within = cls_distribution(slides, train, ids, wspot, nn)
    low_moments = compress(moments, 96)
    low_rff = compress(rff, 96)
    quant = {i: store['quantile'][blocks[i]] for i in ids}
    low_q = compress(quant, 32)
    hist_context = {i: P5.center(neighborhood(hist[i], nn[i])) for i in ids}
    eb_context = compress(hist_context, 4, False)
    projection = fit_pca(np.concatenate([morph[i] for i in train]), wspot, 4, False)
    mean, within, probe = {}, {}, {}
    for i in ids:
        topo = store['grid'][blocks[i]]
        n = nn[i]
        cls = low_cls[i]
        xy = projection(morph[i])
        x = (xy + xy[n[:, :6]].mean(1)) / 2
        percentile = (P5.ranks(xy[n].mean(1)[:, 0]) - .5) / len(x) - .5
        x = P5.center(x)
        choices = {}
        for arm, a in ((VC, topo[:, 0]), (NOINT, topo[:, 0]), (SHUFFLED, topo[:, 1])):
            rough = P5.center(a[:, None])
            main = np.column_stack((x, rough, percentile))
            raw = main if arm == NOINT else np.column_stack((main, rough*x, percentile[:, None]*x))
            choices[arm] = P5.center(raw)
        linear = np.column_stack((hist_context[i], neighborhood(low_moments[i], n)))
        within[i] = {CLS: cls_within[i], L1: P5.center(linear),
                     K1: P5.center(np.column_stack((linear, neighborhood(low_rff[i], n)))),
                     Q: P5.center(neighborhood(quant[i], n)), **choices}
        linear_mean = np.r_[hist[i].mean(0), moments[i].mean(0)]
        mean[i] = {CLS: cls_mean[i], L1: linear_mean, K1: np.r_[linear_mean, rff[i].mean(0)],
                   Q: nested_quantiles(quant[i])}
        for arm, col in ((VC, 0), (SHUFFLED, 1), (NOINT, 0)):
            mean[i][arm] = np.r_[xy.mean(0), xy.std(0), np.quantile(topo[:, col], (.1,.25,.5,.75,.9))]
        probe[i] = np.column_stack((P5.center(cls), P5.center(hist[i]), P5.center(low_rff[i][:, :48]),
                                    P5.center(low_q[i]), P5.center(topo[:, :1]), percentile)).astype(np.float32)
    return SimpleNamespace(mean=mean, within=within, hist=hist, eb=eb_context, probe=probe,
                           bandwidth=sigma, train_tokens=len(sample))


def baseline(slides, train, query, y, geometry, spec, include_matched=False):
    context, means, summary, _, _ = geometry
    weight, _ = slide_and_spot_weights(slides, train)
    ym = np.stack([a.mean(0) for a in y])
    fit = P5.WithinDesign([context[i] for i in train], [P5.center(a) for a in y])
    original = P5.exact_cgl(slides, train, query, y, weight, spec['cgl'])
    alpha = spec['slide_alpha']
    sm = P5.ridge_predict(summary[train], ym, weight, summary[query], (alpha,))[alpha]
    b = fit.ridge(spec['spatial_alpha'])
    strong = {i: m + context[i] @ b for i, m in zip(query, sm)}
    combined = {i: original[i].mean(0) + P5.center(strong[i]) for i in query}
    out = {BASE: combined, P5.CGL: original, P5.STRONG: strong}
    if include_matched:
        beta, bias = fit.cgl(means[train], ym, weight, *spec['matched'])
        out[P5.MATCHED] = {i: means[i] @ beta + bias + context[i] @ beta for i in query}
    return out


def residual_heads(slides, train, query, y, base, features, axes, choices=None, arms=ARMS):
    """Shared signed residual heads, with grouped tuning of mean rank and both penalties."""
    w, ws = slide_and_spot_weights(slides, train)
    y_delta = [a - base[i] for i, a in zip(train, y)]
    ym = np.stack([a.mean(0) for a in y_delta])
    within = np.concatenate([P5.center(a) for a in y_delta])
    mean_pred, within_pred, representations = {}, {}, {}
    for arm in arms:
        x0 = np.stack([features.mean[i][arm] for i in train])
        xq = np.stack([features.mean[i][arm] for i in query])
        pca = fit_pca(x0, w, max(MEAN_RANK))
        m0, mq = pca(x0), pca(xq)
        mean_pred[arm] = {}
        ranks = MEAN_RANK if choices is None else (choices[arm]['mean'][0],)
        for rank in ranks:
            fit = WeightedRidge(m0[:, :rank], ym, w)
            penalties = HEAD_ALPHA if choices is None else (choices[arm]['mean'][1],)
            for alpha, (coef, bias) in zip(penalties, fit.path(penalties)):
                mean_pred[arm][rank, alpha] = mq[:, :rank] @ coef + bias
        x = np.concatenate([features.within[i][arm] for i in train])
        program_only = arm in (Q, VC, NOINT, SHUFFLED)
        fit = WeightedRidge(x, within @ axes if program_only else within, ws, intercept=False)
        within_pred[arm] = {}
        penalties = HEAD_ALPHA if choices is None else (choices[arm]['within'],)
        for alpha, (coef, _) in zip(penalties, fit.path(penalties)):
            within_pred[arm][alpha] = {i: P5.center((features.within[i][arm] @ coef) @ axes.T if program_only
                                                  else features.within[i][arm] @ coef) for i in query}
        if choices is not None:
            w_axis = fit_pca(x, ws, 8)
            representations[arm] = ({i: a for i, a in zip(query, mq[:, :3])},
                                    {i: P5.center(w_axis(features.within[i][arm])) for i in query})
    return mean_pred, within_pred, representations


def tapd_fit(slides, assays, train, query, genes, features, geometry, equal_rates):
    w, ws = slide_and_spot_weights(slides, train)
    _, _, _, depth_x, _ = geometry
    depth_target = np.array([[np.log(np.maximum(slides[i].library, 1)).mean()] for i in train])
    depth = P5.ridge_predict(depth_x[train], depth_target, w, depth_x[query], (100.,))[100.]
    counts = []
    for i in train:
        col = assays[i].columns(genes)
        c = assays[i].counts[:, col]
        counts.append(np.c_[c, slides[i].library - c.sum(1)])
    y = np.concatenate(counts)
    h = np.concatenate([features.hist[i] for i in train])
    theta, trace = multiplicative_deconvolution(h, y, weights=ws, equal_rates=equal_rates)
    p = count_composition(h, theta)
    mu = p * y.sum(1, keepdims=True)
    phi = np.clip((ws @ (mu*mu)) / np.maximum(ws @ ((y-mu)**2-y), 1e-12), .05, 1e5)
    return SimpleNamespace(theta=theta, trace=trace, phi=phi, depth=dict(zip(query, np.exp(depth[:, 0]))),
                           y=y, p=p, wspot=ws)


def pgf(mean, phi):
    return nb_readouts(mean, phi, panel=len(phi) - 1, order=8, chunk=80,
                       scales=('log1p_cpm',))['log1p_cpm']


def tapd_eb_fit(slides, train, features, fit):
    """Patient-level empirical-Bayes moment estimate for one local rate-score update."""
    z = np.concatenate([P5.center(features.eb[i]) for i in train]).astype(float)
    lib = fit.y.sum(1, keepdims=True)
    expected = fit.p * lib
    score = fit.y - expected
    info = expected * (1 - fit.p)
    patients = np.repeat([slides[i].patient for i in train], [len(slides[i].xy) for i in train])
    coeff, var, precision, scores = [], [], [], []
    for patient in np.unique(patients):
        mask = patients == patient
        x = z[mask]
        j = np.einsum('ni,nj,ng->gij', x, x, info[mask], optimize=True)
        j += .1 * np.eye(x.shape[1])[None, ...]
        g = (x.T @ score[mask]).T
        inv = np.linalg.inv(j)
        coeff.append(np.einsum('gij,gj->gi', inv, g))
        var.append(np.diagonal(inv, axis1=1, axis2=2))
        precision.append(j)
        scores.append(g)
    tau2 = np.maximum(np.mean(np.square(coeff) - var, axis=(0, 2)), 0)
    return np.sum(precision, 0), np.sum(scores, 0), tau2


def tapd_forecast(features, fit, query, eb_stats=None, penalty=None, means_only=False):
    beta = None
    if penalty is not None:
        j, g, tau2 = eb_stats
        j = j + (penalty / np.maximum(tau2, 1e-12))[:, None, None] * np.eye(j.shape[-1])
        beta = np.linalg.solve(j, g[..., None])[..., 0].T
        beta[:, tau2 == 0] = 0
    h = np.stack([features.hist[i].mean(0) for i in query])
    depths = np.array([fit.depth[i] for i in query])
    means = pgf(count_composition(h, fit.theta) * depths[:, None], fit.phi)
    if means_only:
        return means
    out = {}
    for i, mean in zip(query, means):
        z = None if beta is None else np.clip(P5.center(features.eb[i]) @ beta, -2, 2)
        p = count_composition(features.hist[i], fit.theta, z)
        out[i] = mean + P5.center(pgf(fit.depth[i] * p, fit.phi))
    return out


def probe_predictions(slides, assays, train, query, genes, features, axes, base, learner, seed, rounds=None):
    _, ws = slide_and_spot_weights(slides, train)
    x = np.concatenate([features.probe[i] for i in train])
    y = np.concatenate([P5.center(assays[i].halves[0, 0][:, assays[i].columns(genes)]) @ axes
                        for i in train])
    test = np.concatenate([features.probe[i] for i in query])
    splits = np.cumsum([len(features.probe[i]) for i in query])[:-1]
    checkpoints = STEPS if rounds is None else (rounds,)
    out = {k: np.empty((len(test), axes.shape[1])) for k in checkpoints}
    for pc in range(axes.shape[1]):
        model = learner(max_iter=max(checkpoints), learning_rate=.075, max_leaf_nodes=15, min_samples_leaf=40,
                        l2_regularization=1., early_stopping=False, random_state=seed)
        model.fit(x, y[:, pc], sample_weight=ws * len(ws))
        for step, prediction in enumerate(model.staged_predict(test), 1):
            if step in out:
                out[step][:, pc] = prediction
    return {step: {i: base[i] + (P5.center(block) - P5.center(base[i]) @ axes) @ axes.T
                   for i, block in zip(query, np.split(pred, splits))}
            for step, pred in out.items()}


def held_loss(slides, valid, actual, preds, part):
    rows = defaultdict(lambda: np.zeros(2))
    for i, y in zip(valid, actual):
        keep = np.isfinite(y).all(axis=0)
        e = y[:, keep] - preds[i][:, keep]
        d = e.mean(0)**2 if part == 'mean' else P5.center(e)**2
        rows[slides[i].patient] += [d.sum()*(len(y) if part == 'mean' else 1), e.size]
    return sum(v[0]/v[1] for v in rows.values())


def tune_partition(slides, assays, train, valid, genes, bank, slices, geometry, spec, backends, mode, seed):
    train = training_rows([s.patient for s in slides], train, valid).tolist()
    features = fit_features(slides, train, valid, bank, slices, geometry, seed, backends[0])
    y = P5.train_responses(assays, train, genes)
    w, _ = slide_and_spot_weights(slides, train)
    axes = P5.axes_for_programs(y, w)
    base = baseline(slides, train, train + valid, y, geometry, spec)[BASE]
    means, within, _ = residual_heads(slides, train, valid, y, base, features, axes)
    truth = P5.held_responses(assays, valid, genes)
    cost = {}
    for arm in ARMS:
        for key, preds in means[arm].items():
            p = {i: base[i] + d for i, d in zip(valid, preds)}
            cost[arm, 'mean', key] = held_loss(slides, valid, truth, p, 'mean')
        for key, preds in within[arm].items():
            p = {i: base[i] + preds[i] for i in valid}
            cost[arm, 'within', key] = held_loss(slides, valid, truth, p, 'within')
    for label, equal in mode.items():
        fit = tapd_fit(slides, assays, train, valid, genes, features, geometry, equal)
        j = tapd_eb_fit(slides, train, features, fit)
        for alpha in EB_ALPHA:
            p = tapd_forecast(features, fit, valid, j, alpha)
            cost[label, 'eb', alpha] = held_loss(slides, valid, truth, p, 'within')
            if alpha is None:
                cost[label, 'mean', 0] = held_loss(slides, valid, truth, p, 'mean')
                cost[label, 'within', 0] = cost[label, 'eb', None]
    half = []
    for i in valid:
        c = assays[i].columns(genes)
        y0 = np.full((len(assays[i].truth), len(genes)), np.nan, dtype=np.float32)
        y0[:, c >= 0] = assays[i].halves[0, 0][:, c[c >= 0]]
        half.append(y0)
    prog = probe_predictions(slides, assays, train, valid, genes, features, axes, base, backends[1], seed)
    for step, pred in prog.items():
        target, preds = [], {}
        for i, a in zip(valid, half):
            keep = np.isfinite(a).all(axis=0)
            target.append(a[:, keep] @ axes[keep])
            preds[i] = pred[i][:, keep] @ axes[keep]
        cost[PROBE, 'within', step] = held_loss(slides, valid, target, preds, 'within')
    return cost


def select_hyperparameters(costs, modes):
    def best(arm, part):
        pairs = [(v, key) for (name, component, key), v in costs.items()
                 if arm == name and component == part]
        return min(pairs, key=lambda pair: (pair[0], str(pair[1])))

    choices = {arm: {p: best(arm, p)[1] for p in ('mean', 'within')} for arm in ARMS}
    for arm in modes:
        choices[arm] = {'eb': best(arm, 'eb')[1]}
    choices[PROBE] = {'stages': best(PROBE, 'within')[1]}
    choices[COMBINED] = {
        'mean': min((Q, *modes), key=lambda a: best(a, 'mean')[0]),
        'within': min((K1, VC, *modes), key=lambda a: best(a, 'within')[0]),
    }
    return choices


def patient_weighted_features(slides, train, query, means, within):
    sw, ws = slide_and_spot_weights(slides, train)
    mean_axis = fit_pca(np.stack([means[i] for i in train]), sw, 3)
    spot_axis = fit_pca(np.concatenate([within[i] for i in train]), ws, 8)
    return ({i: mean_axis(means[i]) for i in query},
            {i: P5.center(spot_axis(within[i])) for i in query})


def projection_audit(slides, assays, valid, genes, axes, prediction, bank):
    patients = [slides[i].patient for i in valid]
    sizes = [len(slides[i].xy) for i in valid]
    cells = [n*np.count_nonzero(assays[i].columns(genes) >= 0) for n, i in zip(sizes, valid)]
    totals = {p: sum(c for q, c in zip(patients, cells) if q == p) for p in set(patients)}
    weight = np.array([c / totals[p] / len(totals) for c, p in zip(cells, patients)])
    spots = np.repeat(weight / sizes, sizes)
    observed, mean_residual, half_a, half_b = [], [], [], []
    for i in valid:
        cols = assays[i].columns(genes)
        keep = cols >= 0
        observed.append(keep)
        h = assays[i].halves[..., cols[keep]].astype(float)
        p = prediction[i][:, keep]
        e = (assays[i].truth[:, cols[keep]] - p).mean(0)
        mean_residual.append(e)
        half_a.append(P5.center((h[:, 0] - p) @ axes[keep]))
        half_b.append(P5.center((h[:, 1] - p) @ axes[keep]))
    a, b = (np.concatenate(parts, axis=1).transpose(1, 0, 2) for parts in (half_a, half_b))
    signal_rows = []
    for i, keep in zip(valid, observed):
        cols = assays[i].columns(genes)[keep]
        h = assays[i].halves[..., cols] @ axes[keep]
        signal_rows.append((P5.center(h[:, 0]) * P5.center(h[:, 1])).mean(axis=(0, 1)))
    signal = weight @ np.stack(signal_rows)
    examples = []
    for j in range(len(genes)):
        idx = [k for k, keep in enumerate(observed) if keep[j]]
        if idx:
            residual = [mean_residual[k][np.count_nonzero(observed[k][:j])] for k in idx]
            mass = weight[idx] / np.asarray([np.count_nonzero(observed[k]) for k in idx])
            examples.append((idx, residual, mass))
    result = {}
    for arm, (mean, within) in bank.items():
        f_mu = np.stack([mean[i] for i in valid])
        f_z = np.concatenate([within[i] for i in valid])
        vals = [projection_energy(f_mu[idx], r, r, m) for idx, r, m in examples]
        mean_mse = np.average(vals, weights=[m.sum() for _, _, m in examples])
        g = np.mean(projection_energy(f_z, a.reshape(len(a), -1), b.reshape(len(b), -1), spots)
                    .reshape(len(P5.FISSION_SEEDS), -1), axis=0)
        result[arm] = dict(mean_mse_gain=mean_mse, within_cross_energy=g, signal=signal,
                           mean_rank=f_mu.shape[1], within_rank=f_z.shape[1])
    return result


def second_half_probe(slides, assay, genes, pred, axes):
    """Seed-4201 B-only program risk with a split-disagreement variance correction."""
    col = assay.columns(genes)
    keep = col >= 0
    a, b = (P5.center(h @ axes[keep]) for h in assay.halves[0][..., col[keep]])
    p = P5.center(slides.paired_rows(pred)[:, keep] @ axes[keep])
    signal = (a*b).mean(0)
    risk = ((p-b)**2).mean(0) - ((a-b)**2).mean(0)/2
    return (slides.patient, len(a)*int(keep.sum()), signal, risk)


def summarize_second_half(records):
    groups = defaultdict(list)
    for p, n, s, r in records:
        groups[p].append((n, s, r))
    patient = {p: np.average([(s, r) for _, s, r in values], axis=0,
                             weights=[n for n, _, _ in values]) for p, values in groups.items()}
    values = np.stack(list(patient.values()))
    feve = lambda a: 1 - P5.divide(a[:, 1], a[:, 0])
    pooled = feve(values.mean(0, keepdims=True))[0]
    return dict(feve_by_pc=pooled, feve=P5.safe_mean(pooled),
                ci95=bootstrap(values, lambda a: P5.safe_mean(feve(a), axis=1)),
                patient={p: feve(v[None, ...])[0] for p, v in patient.items()})


def fold_markers(slides, assays, train, valid, genes, y, base, crosswalk):
    w, _ = slide_and_spot_weights(slides, train)
    names = [crosswalk.get(g, '') for g in genes]
    mean = np.stack([a.mean(0) for a in y])
    zero = np.stack([(assays[i].counts[:, assays[i].columns(genes)] == 0).mean(0) for i in train])
    residual = np.stack([a.mean(0) - base[i].mean(0) for i, a in zip(train, y)])
    _, singular, axes = np.linalg.svd(np.sqrt(w[:, None]) * (residual - w @ residual), full_matrices=False)
    marker = marker_attribution(axes[:5].T, names, w @ mean, w @ zero)
    marker.update(variance_share=singular[:5]**2 / (singular @ singular), symbols=names)
    mean_axis = fit_pca(mean, w, 10, False)
    out = defaultdict(list)
    for i in valid:
        col = assays[i].columns(genes)
        keep = col >= 0
        actual = assays[i].truth[:, col[keep]].mean(0)
        for rank in (3, 5, 10):
            a = mean_axis.axes[keep, :rank]
            r = actual - mean_axis.mean[keep]
            remaining = r - a @ np.linalg.lstsq(a, r, rcond=None)[0]
            out[rank].append((slides[i].patient, float(remaining @ remaining)*len(slides[i].xy), len(r)*len(slides[i].xy)))
    return dict(markers=marker, pc_residual=dict(out))


def curve_plan(slides, fold, totals):
    train = fold['train']
    patients = np.unique([slides[i].patient for i in train])
    plan = []
    for seed in range(6501, 6506):
        order = np.random.default_rng(seed).permutation(patients)
        same_seed = []
        for m in (6, 12, 18):
            subset = [i for i in train if slides[i].patient in order[:m]]
            eligible = set.intersection(*(set(totals[i]) for i in subset))
            genes = sorted(eligible, key=lambda g: (-sum(totals[i][g] for i in subset), g))[:250]
            same_seed.append(dict(m=m, seed=seed, train_patients=order[:m].tolist(), genes=genes, train=subset))
        shared = sorted(set.intersection(*(set(s['genes']) for s in same_seed)))
        for spec in same_seed:
            spec['scoring_genes'] = shared
        plan.extend(same_seed)
    return plan


def learning_curve(slides, assays, fold, bank, slices, geometry, dictionary_cls, modes):
    train0, valid = fold['train'], fold['test']
    quant = {i: nested_quantiles(bank['quantile'][slices[slides[i].name]]) for i in train0 + valid}
    rows = []
    for spec in fold['curve']:
        seed, genes = spec['seed'], spec['genes']
        train = training_rows([s.patient for s in slides], spec['train'], valid).tolist()
        y = P5.train_responses(assays, train, genes)
        w, _ = slide_and_spot_weights(slides, train)
        ids = train + valid
        base = P5.exact_cgl(slides, train, ids, y, w, (8., 10.))
        x0 = np.stack([quant[i] for i in train])
        pca = fit_pca(x0, w, 10)
        r = np.stack([a.mean(0) - base[i].mean(0) for i, a in zip(train, y)])
        offset = P5.ridge_predict(pca(x0), r, w, pca(np.stack([quant[i] for i in valid])), (1.,))[1.]
        preds = {P5.CGL: base, Q: {i: base[i] + a for i, a in zip(valid, offset)}}
        rng = np.random.default_rng(seed)
        centers = fit_dictionary(sample_tokens(bank['tokens'], slices, slides, train, rng), seed, dictionary_cls)
        h = {}
        for i in ids:
            z = bank['tokens'][slices[slides[i].name]]
            h[i] = np.concatenate([token_histograms(z[k:k+64], centers) for k in range(0, len(z), 64)])
        feat = SimpleNamespace(hist=h)
        for arm, equal in modes.items():
            fit = tapd_fit(slides, assays, train, valid, genes, feat, geometry, equal)
            p = tapd_forecast(feat, fit, valid, means_only=True)
            preds[arm] = {i: np.broadcast_to(a, base[i].shape) for i, a in zip(valid, p)}
        truth = P5.held_responses(assays, valid, genes)
        scored = np.isin(genes, spec['scoring_genes'])
        for name, predictions in preds.items():
            group = defaultdict(list)
            for i, actual in zip(valid, truth):
                keep = np.isfinite(actual).all(0) & scored
                error = actual[:, keep].mean(0) - predictions[i][:, keep].mean(0)
                group[slides[i].patient].append((len(actual)*float(error @ error), actual[:, keep].size))
            rows.append(dict(m=spec['m'], seed=seed, arm=name,
                             patient_mse={p: sum(n for n, _ in v)/sum(d for _, d in v) for p, v in group.items()}))
    return rows


def worker(scratch, fold, modes):
    start = perf_counter()
    if any(os.environ[k] != '1' for k in THREAD_KEYS):
        raise RuntimeError('Worker BLAS thread environment changed')
    backends = fit_backends()
    pools = backends[2]()
    if any(p['num_threads'] != 1 for p in pools):
        raise RuntimeError(f'Unexpected native worker thread pools {pools}')
    with (scratch / 'inputs.pkl').open('rb') as file:
        slides, slices, crosswalk = pickle.load(file)
    assays = {}
    for i in range(len(slides) - len(EXTERNAL)):
        with (scratch / f'assay_{i:02}.pkl').open('rb') as file:
            assays[i] = P5.Assay(*pickle.load(file))
    bank = {name: np.load(scratch / f'{name}.npy', mmap_mode='r', allow_pickle=False)
            for name in ('tokens', 'moments', 'quantile', 'grid')}
    train, valid, genes = (fold[key] for key in ('train', 'test', 'genes'))
    ext = list(range(len(slides) - len(EXTERNAL), len(slides)))
    query = valid + ext
    train = training_rows([s.patient for s in slides], train, query).tolist()
    geometry = phase_setup(slides)
    seed = 419 + 100*fold['fold']
    costs = defaultdict(float)
    # Frozen choices common to all P5 folds, committed before P6 candidate tuning.
    inner_spec = dict(cgl=(8., 10.), slide_alpha=1000., spatial_alpha=10.)
    for j, (ti, vi, panel) in enumerate(fold['inner'], 1):
        for key, loss in tune_partition(slides, assays, ti, vi, panel, bank, slices, geometry, inner_spec,
                                        backends, modes, seed + j).items():
            costs[key] += loss
        print(f'P6 fold {fold["fold"]} inner {j}/3 at {perf_counter()-start:.1f}s', flush=True)
    choices = select_hyperparameters(costs, modes)
    y = P5.train_responses(assays, train, genes)
    w, _ = slide_and_spot_weights(slides, train)
    axes = P5.axes_for_programs(y, w)
    ids = train + query
    features = fit_features(slides, train, query, bank, slices, geometry, seed, backends[0])
    out = baseline(slides, train, ids, y, geometry, fold, True)
    base = out[BASE]
    mean, within, rank_bank = residual_heads(slides, train, query, y, base, features, axes, choices)
    for name in ARMS:
        out[name] = {i: base[i] + a + within[name][choices[name]['within']][i]
                     for i, a in zip(query, mean[name][choices[name]['mean']])}
    tapd_receipts = {}
    hmean = {i: features.hist[i].mean(0) for i in ids}
    for name, equal in modes.items():
        fit = tapd_fit(slides, assays, train, query, genes, features, geometry, equal)
        eb_stats = tapd_eb_fit(slides, train, features, fit)
        alpha = choices[name]['eb']
        out[name] = tapd_forecast(features, fit, query)
        eb_name = EB if name == TAPD else name + '_EB_Context'
        out[eb_name] = out[name] if alpha is None else tapd_forecast(features, fit, query, eb_stats, alpha)
        tapd_receipts[name] = dict(log_likelihood_per_count=fit.trace, nb_size=fit.phi,
                                   row_totals=fit.theta.sum(1), eb_tau2=eb_stats[-1], eb_penalty=alpha,
                                   predicted_depth={slides[i].name: v for i, v in fit.depth.items()})
        rank_bank[name] = patient_weighted_features(slides, train, query, hmean, features.hist)
        eb_design = {i: np.column_stack((features.hist[i], features.eb[i])) for i in ids}
        rank_bank[eb_name] = patient_weighted_features(slides, train, query, hmean, eb_design)
    rounds = choices[PROBE]['stages']
    out[PROBE] = probe_predictions(slides, assays, train, query, genes, features, axes, base,
                                  backends[1], seed, rounds)[rounds]
    rank_bank[PROBE] = patient_weighted_features(slides, train, query, hmean, features.probe)
    chosen = choices[COMBINED]
    mu_arm, z_arm = chosen['mean'], chosen['within']
    out[COMBINED] = {i: out[mu_arm][i].mean(0) + P5.center(out[z_arm][i]) for i in query}
    rank_bank[COMBINED] = (rank_bank[mu_arm][0], rank_bank[z_arm][1])
    diagnostics = dict(D1=projection_audit(slides, assays, valid, genes, axes, base, rank_bank),
                       D2=fold_markers(slides, assays, train, valid, genes, y, base, crosswalk))
    diagnostics['probe_half_B'] = [second_half_probe(slides[i], assays[i], genes, out[PROBE][i], axes) for i in valid]
    rows, noises = defaultdict(list), []
    for i in valid:
        noises.append(P5.score_slide(rows, slides[i], assays[i], genes, {k: v[i] for k, v in out.items()}, axes))
    external = {i: (genes, {k: v[i].astype(np.float32) for k, v in out.items()}, np.log(fit.depth[i]), None)
                for i in ext}
    features_sigma = features.bandwidth
    del features, base, mean, within, out
    diagnostics['D2']['curve'] = learning_curve(slides, assays, fold, bank, slices, geometry, backends[0], modes)
    return dict(fold=fold['fold'], rows=dict(rows), noise=noises, external=external, axes=axes,
                choices=choices, costs=dict(costs), diagnostics=diagnostics, tapd=tapd_receipts,
                feature_fit=dict(sampled_tokens=4096*len(fold['train_patients']), bandwidth=features_sigma),
                runtime=dict(pid=os.getpid(), seconds=perf_counter()-start, peak_bytes=P5.peak_bytes(),
                             thread_env={k: os.environ[k] for k in THREAD_KEYS},
                             native_pools=[dict(api=p['internal_api'], threads=p['num_threads']) for p in pools]))


def reduce_diagnostics(folds, metrics):
    weights = np.array([len({r['patient'] for r in f['rows'][BASE]}) for f in folds])
    d1 = {}
    for name in folds[0]['diagnostics']['D1']:
        rows = [f['diagnostics']['D1'][name] for f in folds]
        agg = lambda key: np.average([r[key] for r in rows], axis=0, weights=weights)
        gain = P5.divide(agg('within_cross_energy'), agg('signal'))
        observed = metrics[name]['program_by_pc']['feve'] - metrics[BASE]['program_by_pc']['feve']
        d1[name] = dict(projectable_mean_mse=agg('mean_mse_gain'), projectable_feve_by_pc=gain,
                        projectable_feve=P5.safe_mean(gain), observed_feve_by_pc=observed,
                        observed_feve=P5.safe_mean(observed),
                        observed_mean_gain=metrics[BASE]['between_slide_bias_mse']-metrics[name]['between_slide_bias_mse'],
                        by_fold=rows)
    curve = [r for f in folds for r in f['diagnostics']['D2']['curve']]
    learning = {}
    for name in sorted({r['arm'] for r in curve}):
        by_size, patient_size = {}, {}
        for m in (6, 12, 18):
            by_patient = defaultdict(list)
            for row in curve:
                if row['m'] == m and row['arm'] == name:
                    for p, mse in row['patient_mse'].items():
                        by_patient[p].append(mse)
            patient_size[m] = {p: np.mean(v) for p, v in sorted(by_patient.items())}
            by_size[m] = np.mean(list(patient_size[m].values()))
        rows = np.array([[patient_size[m][p] for m in (12, 18)] for p in patient_size[12]])
        drop = 1 - by_size[18] / by_size[12]
        learning[name] = dict(mse=by_size, patient_mse=patient_size, relative_drop_12_to_18=drop,
                              relative_drop_ci95=bootstrap(rows, lambda a: 1 - a[:, 1]/a[:, 0]),
                              ten_percent_reduction=bool(drop >= .1))
    pc = {}
    for rank in (3, 5, 10):
        by_patient = defaultdict(lambda: np.zeros(2))
        for f in folds:
            for p, num, den in f['diagnostics']['D2']['pc_residual'][rank]:
                by_patient[p] += [num, den]
        v = np.array([num/den for num, den in by_patient.values()])
        pc[rank] = dict(mse=v.mean(), patient_mse=dict(zip(by_patient, v)), ci95=bootstrap(v))
    marker = [f['diagnostics']['D2']['markers'] for f in folds]
    marker_fields = ('technical_r2', 'biological_r2', 'joint_r2', 'technical_partial_r2',
                     'biological_partial_r2', 'variance_share')
    return d1, dict(learning_curve=learning, learning_curve_rows=curve, mean_pc_projection=pc,
                    marker_mean={k: np.mean([r[k] for r in marker], axis=0) for k in marker_fields},
                    marker_by_fold=marker)


def program_bootstrap(rows, summary, baseline):
    """Same patient resamples for all PCs, on ratios of patient-aggregated moments."""
    def moments(name):
        groups = defaultdict(list)
        for r in rows[name]:
            groups[r['patient']].append(r)
        return {p: np.average([[r['program'][k] for k in ('risk', 'signal')] for r in group],
                              axis=0, weights=[r['spots']*len(r['genes']) for r in group])
                for p, group in sorted(groups.items())}

    base = moments(baseline)
    pairs = {}
    for name in rows:
        if name == baseline:
            continue
        arm = moments(name)
        m = np.stack([[arm[p], base[p]] for p in base])

        def gain(a):
            ratios = 1 - P5.divide(a[:, :, 0], a[:, :, 1])
            return ratios[:, 0] - ratios[:, 1]

        single = gain(m)
        pc = gain(m.mean(0, keepdims=True))[0]
        arm_patients = summary[name]['patient']
        base_patients = summary[baseline]['patient']
        direction = {p: arm_patients[p]['program']['feve'] - base_patients[p]['program']['feve'] for p in base}
        pairs[name] = dict(gain_by_pc=pc, gain=P5.safe_mean(pc), ci95_by_pc=bootstrap(m, gain),
                           ci95=bootstrap(m, lambda a: P5.safe_mean(gain(a), axis=1)),
                           wins=sum(float(v)>0 for v in direction.values()), patients=len(direction),
                           patient_gain=direction,
                           patient_gain_by_pc={p: v for p, v in zip(base, single)})
    return pairs


def adjudicate(st, ext, d1, modes):
    sm, em = st['metrics'], ext['metrics']
    alg, mean = {}, {}
    for name in (*modes, K1, VC):
        p = st['program_vs_l1'][name]
        e = ext['program_vs_matched'][name]
        flags = dict(st_feve=sm[name]['program_macro']['feve'] >= .2389, ci_positive=p['ci95'][0] > 0,
                     wins=p['wins'] >= 16, within_mse=sm[name]['within_slide_mse'] <= .71153,
                     external_feve=em[name]['program_macro']['feve'] > .21405, external_wins=e['wins'] >= 3)
        alg[name] = dict(**flags, go=all(flags.values()))
    for name in (Q, *modes):
        p = st['vs_base'][name]['between_slide_bias_mse']
        ex = ext['vs_base'][name]['between_slide_bias_mse']
        v = sm[name]['between_slide_bias_mse']
        flags = dict(mean_mse=v <= .3698, ci_positive=p['ci95'][0] > 0, wins=p['wins'] >= 16,
                     beats_l1=v < sm[L1]['between_slide_bias_mse'], external_wins=ex['wins'] >= 3)
        mean[name] = dict(**flags, go=all(flags.values()), moderate=bool(v <= .39 and not all(flags.values())),
                          below_convex_reference=v < .27251)
    l1_gain = st['program_vs_base'][L1]
    controls = [st['program_vs_l1'][name] for name in (*modes, K1, VC)]
    feature = (l1_gain['gain'] >= .01 and l1_gain['ci95'][0] > 0
               and all(p['gain'] <= .01 and p['ci95'][0] <= 0 for p in controls))
    max_feve = max(float(m['program_macro']['feve']) for m in sm.values())
    probe_gain = float(st['program_vs_l1'][PROBE]['gain'])
    max_projection = max(float(v['projectable_feve']) for v in d1.values())
    info = max_feve <= .22 and probe_gain < .01 and max_projection <= .01
    return dict(algorithm_go=alg, mean_go=mean, feature_only=feature, info_limit_pivot=info,
                maximum_stnet_program_feve=max_feve, probe_gain_vs_l1=probe_gain,
                maximum_additional_projectable_feve=max_projection)


ASSUMPTIONS = {
    'Input and target': 'Native UMI panel plus native-library other. log1p(10000 * gene / max(1, full library)). '
                        'STNet outer 42 and inner 42 + one-based fold, with independent top250_mean training panels.',
    'P5 comparators': 'Replay CGL and StrongDecoupledRidge with frozen P5 choices. Base uses CGL section means '
                       'and centered StrongDecoupledRidge. CGL_MatchedCLS uses its frozen P5 choice (8, 10) in all folds.',
    'One-pass token representation': 'Seed 419 QR orthonormal 768-to-64 projection, FP16 storage. '
                                     'Compression preserves projected geometry and approximates original-space geometry. '
                                     'Store full 768D mean and SD, 32 direction quantiles, and two grid energies. '
                                     'Seed 41901 independently permutes positions within each spot.',
    'Training maps': 'Patient-equal sampling of 4,096 spot-token pairs per fit patient. 64 MiniBatchKMeans clusters, '
                     '2,048 batch, three initializations, up to 40 epochs, partition seeds 419 + 100*fold + inner index. '
                     'RFF 512 cosine features, positive-distance pair median over 8,192 training pairs, seeds 419 and 420. '
                     'Use exact weighted SVD when either dimension is at most 128. Larger matrices use a fixed '
                     'randomized range finder with seed 419.',
    'Feature heads': 'CLS distribution control uses 48 training CLS PCs. L1 uses histograms and 96 PCs of the full '
                     'token moments for spatial heads. K1 augments L1 with 512 RFF means at slide level and 96 training '
                     'RFF PCs at spot level. Quantiles use fixed levels .1, .25, .5, .75, .9. '
                     'All signed mean heads fit the CGL residual with ranks 3, 10, 24 and Ridge penalties .01, .1, 1, 10. '
                     'Spatial heads fit centered Base residuals with the same penalties. Quantiles and VC use Top-8 score '
                     'residuals and backproject. Each training patient and its slides receive equal total weight.',
    'VC construction': 'Use the 364 row-major four-neighbor edges on the projected token grid. Unit-RMS centering '
                       'places the 1e-6 floor on dimensionless variance, preserving exact scale invariance. One 4-D '
                       'train covariance PCA maps each local and neighbor mean. Average local and 6NN scores. '
                       'Center the 18NN PC1 percentile, roughness, and feature interaction blocks within section.',
    'TAPD': '180 multiplicative steps with weighted per-read conditional log likelihood traced. Mean readout uses '
            'slide-average histograms and the same rates as each spot. Train CLS mean/SD and geometry Ridge with alpha '
            '100 estimates section log mean molecular depth. Query depth is H&E-derived. Per-gene and other NB sizes '
            'use training moment residuals with observed training depth, clipped to [.05, 1e5]. '
            'Use deterministic Frullani–PGF composite Gauss–Legendre quadrature, order 8.',
    'EB context': 'First 4 training PCs of centered local, 6NN and 18NN histograms. Patient-wise coefficients and '
                  'variance estimates give nonnegative empirical prior variances. Tune common prior penalty multipliers '
                  '1, 10, 100 and the all-zero branch via grouped validation. Clip gene log-rate modulation to [-2, 2].',
    'Nonlinear probe': 'Eight HistGradientBoostingRegressor heads on centered CLS, histogram, RFF, quantile and grid '
                       'features. Learn direct program scores on seed 4201 half A and replace the Base program component. '
                       'Inner held patients on half A choose '
                       '20, 50 or 100 stages. Outer B is scored independently of that choice, with A/B cross moments '
                       'for the primary P5-comparable FEVE and a separate B-only loss corrected by split disagreement. '
                       'Fixed learning rate .075, 15 leaves, leaf size 40 and L2 1.',
    'Combined': 'Within each outer fold, grouped inner component MSE selects a mean arm from quantiles/TAPD and a '
                'within arm from VC/TAPD/K1. Keep those fits and choices for the frozen external ensemble.',
    'Fission and bounds': 'Reuse native-column P5 binomial half-splits at seeds 4201–4205 (CRC32 by section), '
                          'patient-weighted training program PCs, half-depth cross moment FEVE, and Last–Penrose '
                          'order 4/3 lower/upper variance bounds. Fission independence is conditional on the Poisson '
                          'intensity. Resample patients 10,000 times at seed 1729. '
                          'FEVE CIs resample moment numerators and denominators jointly. Wins use patientwise FEVE.',
    'D1': 'Weight held donors equally and compute projectable energy over fixed fold feature subspaces with at most '
          '3 mean and 8 spatial columns. Within fission energy uses the A/B residual cross term. Held outcome projection '
          'is a diagnostic privilege. The estimate is scoped to each finite feature span.',
    'D2': 'Seeds 6501–6505 form nested training subsets of 6, 12 and 18 outer-training patients. '
          'Fit each subset separately, with fixed CGL and quantile penalties and a training-only panel. Score the '
          'shared measured subset within each seed. Train-only residual SVD loadings regress on frozen HGNC-reconciled '
          'symbols and training expression covariates. Marker R2 describes fold loading variation.',
    'External': 'Freeze all five STNet fits. Mean their predictions on full A1–D1 H&E nodes, then align 1,123 RNA rows '
                'over the 125-gene intersection with P5’s reciprocal unique HGNC map and fold-1 program basis.',
    'Qualitative gates': 'Operationalize Feature-Only as L1 gain >=1 percentage point with positive lower CI, '
                         'and each structured gain <=1 point with lower CI <=0. Operationalize low D1 headroom for '
                         'Info-Limit Pivot as <=1 point for the largest fold-aggregated additional program FEVE.',
}


def render(result):
    table = ['# P6 Sub-Spot 196-Token Showdown', '', '## Assumptions & Choices', '',
             '| Choice | Implementation |', '|---|---|']
    table += [f'| {k} | {v} |' for k, v in result['assumptions'].items()]
    for cohort in ('STNet', 'HER2ST'):
        payload = result[cohort]
        table += ['', f'## {cohort} held-out comparison', '',
                  '| Arm | Mean MSE | Within MSE | Gene FEVE | Top-8 FEVE |', '|---|---:|---:|---:|---:|']
        for name, m in payload['metrics'].items():
            table.append(f'| {name} | {m["between_slide_bias_mse"]:.5f} | {m["within_slide_mse"]:.5f} | '
                         f'{m["gene_macro"]["feve"]:.3%} | {m["program_macro"]["feve"]:.3%} |')
    table += ['', '## D1 Held-feature projection', '',
              '| Arm | Mean MSE projectable | Mean MSE actual gain | Program FEVE projectable | Program FEVE actual gain |',
              '|---|---:|---:|---:|---:|']
    for name, a in result['D1'].items():
        table.append(f'| {name} | {a["projectable_mean_mse"]:.5f} | {a["observed_mean_gain"]:.5f} | '
                     f'{a["projectable_feve"]:.3%} | {a["observed_feve"]:.3%} |')
    table += ['', '## D2 Mean error attribution', '',
              '| Arm | 6 patients | 12 patients | 18 patients | Drop 12 → 18 | 95% CI | ≥10% |',
              '|---|---:|---:|---:|---:|---:|---|']
    d2 = result['D2']
    for name, a in d2['learning_curve'].items():
        lo, hi = a['relative_drop_ci95']
        table.append(f'| {name} | {a["mse"][6]:.5f} | {a["mse"][12]:.5f} | {a["mse"][18]:.5f} | '
                     f'{a["relative_drop_12_to_18"]:.2%} | [{lo:.2%}, {hi:.2%}] | {a["ten_percent_reduction"]} |')
    table += ['', '| Training mean PC rank | Held-out projection residual MSE | 95% CI |', '|---:|---:|---:|']
    for rank, item in d2['mean_pc_projection'].items():
        lo, hi = item['ci95']
        table.append(f'| {rank} | {item["mse"]:.5f} | [{lo:.5f}, {hi:.5f}] |')
    table += ['', '| Residual PC | Share | Technical R² | Marker R² | Joint R² | Partial technical R² | Partial marker R² |',
              '|---|---:|---:|---:|---:|---:|---:|']
    fields = ('variance_share', 'technical_r2', 'biological_r2', 'joint_r2',
              'technical_partial_r2', 'biological_partial_r2')
    for j in range(5):
        table.append(f'| PC{j+1} | ' + ' | '.join(f'{d2["marker_mean"][k][j]:.2%}' for k in fields) + ' |')
    for cohort in ('STNet', 'HER2ST'):
        payload = result[cohort]
        base = 'program_vs_l1' if cohort == 'STNet' else 'program_vs_matched'
        table += ['', f'## D3 {cohort} programs and patient-level directions', '',
                  '| Arm | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | Paired FEVE gain [95% CI] | Wins |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, m in payload['metrics'].items():
            p = payload[base].get(name)
            pair = '— | —' if p is None else (f'{p["gain"]:.3%} [{p["ci95"][0]:.3%}, {p["ci95"][1]:.3%}]'
                                              f' | {p["wins"]}/{p["patients"]}')
            table.append(f'| {name} | ' + ' | '.join(f'{x:.3%}' for x in m['program_by_pc']['feve']) + f' | {pair} |')
        metrics = payload['metrics']
        patients = sorted(metrics[BASE]['patient'])
        labels = patients
        if cohort == 'HER2ST':
            labels = [next(s for s, row in payload['sections'].items() if row['patient'] == p) for p in patients]
        table += ['', '| Arm | ' + ' | '.join(labels) + ' |', '|---|' + '---:|'*len(patients)]
        for name, m in metrics.items():
            table.append(f'| {name} | ' + ' | '.join(f'{m["patient"][p]["program"]["feve"]:.2%}' for p in patients) + ' |')
    half = result['STNet']['probe_half_B']
    lo, hi = half['ci95']
    table += ['', f'G_inf seed-4201 half-B variance-corrected program FEVE {half["feve"]:.3%} '
              f'with patient bootstrap 95% CI [{lo:.3%}, {hi:.3%}].']
    runtime = result['runtime']
    table += ['', '## Execution audit', '',
              f'- Wall time {runtime["seconds"]:.1f} s. Main peak working set {runtime["main_peak_bytes"]/1e9:.3f} GB.',
              f'- Compact bank {runtime["tokens"]["compact_bytes"]/1e9:.3f} GB. The main process read each token archive once.',
              '- Worker configurations and native thread counters are recorded in JSON.',
              '- Per-gene, per-patient and per-section errors, Last–Penrose bounds, fission estimates and all paired '
              'comparison statistics are recorded in JSON.', '',
              '## Prespecified Go / Pivot decisions', '',
              '| Gate | Arm | Passed | Component gates |', '|---|---|---|---|']
    decision = result['decision']
    for key, label in (('algorithm_go', 'Algorithm Go'), ('mean_go', 'Mean Go')):
        for arm, flags in decision[key].items():
            detail = ', '.join(f'{k}={v}' for k, v in flags.items() if k != 'go')
            table.append(f'| {label} | {arm} | {flags["go"]} | {detail} |')
    for key, label in (('feature_only', 'Feature-Only'), ('info_limit_pivot', 'Info-Limit Pivot')):
        table.append(f'| {label} | Comparison matrix | {decision[key]} | See the registered thresholds below. |')
    table += ['', '- Algorithm Go requires ≥23.89% STNet FEVE, positive L1 paired CI lower bound, ≥16/23 L1 wins, '
              'within MSE ≤0.71153, >21.405% external FEVE and ≥3/4 external wins versus CGL_MatchedCLS.',
              '- Mean Go requires MSE ≤0.3698, positive lower paired CI and ≥16/23 wins versus Base, '
              'lower MSE than L1, and ≥3/4 external wins versus Base. The secondary 0.39 and reference 0.27251 are reported.',
              '- Info-Limit Pivot uses maximum FEVE ≤22%, probe gain versus L1 <1 pp and maximum D1 value ≤1 pp.']
    if decision['info_limit_pivot']:
        table += [f'- Observed maxima were {decision["maximum_stnet_program_feve"]:.3%} FEVE and '
                  f'{decision["maximum_additional_projectable_feve"]:.3%} D1, with a '
                  f'{decision["probe_gain_vs_l1"]:.3%} probe gain. These support testing stronger frozen H&E encoders '
                  'or a training-only TCGA bridge on matched patient splits.']
    return '\n'.join(table) + '\n'


def prepare_inputs(p1, prior, stage, manifest, scratch):
    st, external = P5.load_slides(p1, manifest)
    plan = P5.make_plan(st, p1, stage)
    totals = [{g: int(v) for g, v in zip(s.genes, s.counts.sum(0, dtype=np.int64))} for s in st]
    union = set()
    for fold, old in zip(plan, prior['folds']):
        fold['matched'] = old['choices'][P5.MATCHED]
        fold['curve'] = curve_plan(st, fold, totals)
        union.update(fold['genes'])
        for _, _, genes in fold['inner']:
            union.update(genes)
        for spec in fold['curve']:
            union.update(spec['genes'])
    del totals
    union = sorted(union)
    audit = dict(native={}, patient_library={}, panel_union=union)
    for i, s in enumerate(st):
        audit['native'][s.name] = dict(patient=s.patient, shape=s.counts.shape, spots=len(s.xy),
            zero_fraction=1-np.count_nonzero(s.counts)/s.counts.size, library=distribution(s.library))
        assay = P5.prepare_assay(s, union)
        with (scratch / f'assay_{i:02}.pkl').open('wb') as f:
            pickle.dump(tuple(vars(assay).values()), f, protocol=5)
        s.counts = None
    for p in sorted({s.patient for s in st}):
        audit['patient_library'][p] = distribution(np.concatenate([s.library for s in st if s.patient == p]))
    audit['library'] = distribution(np.concatenate([s.library for s in st]))
    return st + external, plan, audit


def publish(result, scratch):
    paths = (OUTPUT.with_suffix('.json'), OUTPUT.with_suffix('.md'))
    partial = (scratch / paths[0].name, scratch / paths[1].name)
    partial[0].write_text(json.dumps(P5.clean_json(result), allow_nan=False, indent=2) + '\n', encoding='utf-8')
    partial[1].write_text(render(result), encoding='utf-8')
    for source, destination in zip(partial, paths):
        source.replace(destination)


def run(mode):
    start = perf_counter()
    p1 = read_json(ROOT / 'results/pilot_p1_enrichment.json')
    prior = read_json(ROOT / 'results/probe_deft_fission.json')
    stage = read_json(ROOT / 'results/stage2a_morphofield.json')['STNet']
    manifest = read_json(ROOT / 'DATA_MANIFEST.json')
    modes = ({TAPD: False, TAPD + '_EqualRate': True} if mode == 'both' else {TAPD: mode == 'equal'})
    rate_choice = {
        'variable': 'Variable type totals. Fix the global mean active row total at one. The conditional likelihood '
                    'uses monotone EM/MM on a nonconvex parameterization.',
        'equal': 'Equal type totals. Use one simplex per type and a convex conditional negative log likelihood.',
        'both': 'Primary variable totals with a global scale constraint and a separate equal-total convex arm.',
    }[mode]
    work = ROOT / 'work/tmp'
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='p6_', dir=work) as directory:
        scratch = Path(directory)
        slides, plan, audit = prepare_inputs(p1, prior, stage, manifest, scratch)
        print(f'P6 native fission ready at {perf_counter()-start:.1f}s', flush=True)
        slices, token_audit = stream_tokens(slides, scratch)
        with (scratch / 'inputs.pkl').open('wb') as f:
            pickle.dump((slides, slices, P5.frozen_crosswalk(p1)), f, protocol=5)
        print(f'P6 spawning five fold workers with compact bank {token_audit["compact_bytes"]/1e9:.3f} GB', flush=True)
        if P5.peak_bytes() > 5_000_000_000:
            raise MemoryError('main peak exceeds 5 GB before fitting')
        with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context('spawn')) as pool:
            state = [pool.submit(worker, scratch, fold, modes) for fold in plan]
            completed = []
            for future in as_completed(state):
                f = future.result()
                completed.append(f)
                print(f'P6 outer fold {f["fold"]}/5 finished at {perf_counter()-start:.1f}s', flush=True)
        completed.sort(key=lambda f: f['fold'])
        if len({f['runtime']['pid'] for f in completed}) != 5:
            raise RuntimeError('expected one dedicated process for each outer fold')
        rows, ext_rows = defaultdict(list), defaultdict(list)
        for f in completed:
            for arm, records in f['rows'].items():
                rows[arm].extend(records)
            for i, pred in f['external'].items():
                ext_rows[i].append(pred)
        summaries = {arm: P5.summarize(r) for arm, r in rows.items()}
        st = dict(metrics=summaries, audit=audit, noise=P5.noise_summary([n for f in completed for n in f['noise']]),
                  vs_base=P5.comparisons(summaries, BASE), program_vs_base=program_bootstrap(rows, summaries, BASE),
                  program_vs_l1=program_bootstrap(rows, summaries, L1),
                  probe_half_B=summarize_second_half([x for f in completed for x in f['diagnostics']['probe_half_B']]))
        external = P5.transfer(slides, ext_rows, p1, manifest, completed[0]['axes'], audit['panel_union'])
        em = external['metrics']
        external.update(vs_base=P5.comparisons(em, BASE),
                        program_vs_matched={name: P5.paired(a, em[P5.MATCHED], 'feve', program=True, higher=True)
                                            for name, a in em.items() if name != P5.MATCHED})
        if len(external['genes']) != 125 or sum(x['spots'] for x in external['sections'].values()) != 1123:
            raise ValueError('Frozen external cohort did not match P5')
        refs = {(c, a, k): abs(metrics[a][k] - prior[c]['metrics'][a][k])
                for c, metrics in (('STNet', summaries), ('HER2ST', em))
                for a in (P5.CGL, P5.STRONG, P5.MATCHED) for k in P5.OBS}
        refs['STNet_Strong_program'] = abs(summaries[P5.STRONG]['program_macro']['feve'] -
                                          prior['STNet']['metrics'][P5.STRONG]['program_macro']['feve'])
        refs['HER2ST_Matched_program'] = abs(em[P5.MATCHED]['program_macro']['feve'] -
                                            prior['HER2ST']['metrics'][P5.MATCHED]['program_macro']['feve'])
        if max(refs.values()) > 2e-5:
            raise ArithmeticError(f'P5 baseline replay discrepancy {refs}')
        d1, d2 = reduce_diagnostics(completed, summaries)
        runtime = dict(seconds=perf_counter()-start, main_peak_bytes=P5.peak_bytes(), tokens=token_audit,
                       process_pool_size=5, interpreter=sys.executable, workers=[f['runtime'] for f in completed])
        if runtime['main_peak_bytes'] > 5_000_000_000:
            raise MemoryError('main peak exceeds 5 GB')
        frozen = [{k: v for k, v in f.items() if k not in ('rows', 'external', 'noise', 'diagnostics', 'runtime')}
                  for f in completed]
        result = dict(status='complete', assumptions={**ASSUMPTIONS, 'TAPD model': rate_choice},
                      STNet=st, HER2ST=external, D1=d1, D2=d2, folds=plan, frozen=frozen,
                      p5_replay=refs, runtime=runtime, decision=adjudicate(st, external, d1, modes))
        publish(result, scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tapd', choices=('variable', 'equal', 'both'), default=os.environ.get('VIRTUALST_P6_TAPD'))
    args = parser.parse_args()
    try:
        fit_backends()
    except ImportError as err:
        parser.exit(2, f'P6 dependency preflight failed on {sys.executable}. {err}\n')
    if args.tapd not in ('variable', 'equal', 'both'):
        parser.error('Choose the TAPD rate constraint with --tapd or VIRTUALST_P6_TAPD.')
    run(args.tapd)


if __name__ == '__main__':
    mp.freeze_support()
    main()
