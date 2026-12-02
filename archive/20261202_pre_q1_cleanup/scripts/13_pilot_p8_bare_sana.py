"""Run P8 on the frozen STNet and HER2ST cohorts."""

import os

THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
os.environ.update(dict.fromkeys(THREADS, '1'))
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

from virtualst.pilots import p8_bare_sana as P8
from virtualst.pilots.p4_poststrat_count import EXTERNAL, bootstrap, slide_weights
from virtualst.pilots.p6_token_paradigms import fit_pca

P7 = SimpleNamespace(**runpy.run_path(str(ROOT / 'scripts/12_pilot_p7_slope_shift.py')))
P5, P6 = P7.P5, P7.P6
BASE, L1 = P7.BASE, P7.L1
L1_ENS = 'L1_Ens5'
ANCHOR = 'SANA_AnchorProcrustes'
ANCHOR_L1 = ANCHOR + '_L1'
STAIN_CONTROL = 'Stain_32D_Control'
STAIN_NULL = 'SANA_StainNull'
OUTPUT = ROOT / 'results/pilot_p8_bare_sana'
GRID = P8.PENALTIES


def partitions(slides, train, valid):
    P8.patient_split(np.asarray([s.patient for s in slides]), np.asarray(train), np.asarray(valid))


def labels(slides, ids):
    counts = [len(slides[i].xy) for i in ids]
    return np.repeat([slides[i].patient for i in ids], counts), np.repeat(ids, counts)


def fit_family(slides, features, target, train, kind, ranks, penalties):
    return P8.fit_readouts(np.concatenate([features[i] for i in train]),
                           np.concatenate([target[i] for i in train]),
                           *labels(slides, train), kind, ranks, penalties)


def predict(slides, readout, features, ids):
    return {i: readout.predict(features[i], np.full(len(slides[i].xy), i)) for i in ids}


def loss(slides, ids, target, predicted, assay=None, genes=None, axes=None, base=None):
    """The same masked program comparison for all direct readout arms."""
    total = defaultdict(lambda: np.zeros(2))
    for i in ids:
        y = target[i]
        p = P8.center(predicted[i])
        if assay is not None:
            keep = assay[i].columns(genes) >= 0
            if not keep.all():
                shared = P8.center(base[i])
                p = shared[:, keep] @ axes[keep] + (p - shared @ axes) @ (axes[keep].T @ axes[keep])
        total[slides[i].patient] += [(np.square(y - p)).sum(), y.size]
    return {p: float(a / b) for p, (a, b) in total.items()}


def choose(grid, evaluate):
    losses = {a: evaluate(a) for a in grid}
    score = lambda a: np.mean(list(losses[a].values()))
    best = min(losses, key=score)
    edge = {.1: .01, 100.: 1000.}.get(best)
    if edge is not None and edge not in losses:
        losses[edge] = evaluate(edge)
        best = min(losses, key=score)
    return best, losses


def aligned(blocks, slides, train, eta, seed):
    anchors = P8.fit_anchors(np.concatenate([blocks[i] for i in train]), *labels(slides, train), seed)
    return ({i: P8.center(anchors.align(x, eta)) for i, x in blocks.items()}, anchors.coverage)


def l1_prediction(slides, train, ids, y, base, feature, blocks, axes, choices):
    mapped = SimpleNamespace(mean=feature.mean, within={i: {L1: blocks[i]} for i in train + ids})
    _, correction, _ = P6.residual_heads(slides, train, ids, y, base, mapped, axes, choices, (L1,))
    part = correction[L1][choices[L1]['within']]
    return {i: base[i] + part[i] for i in ids}


def tune_l1(slides, assays, fold, geometry, primitive, bank, stem):
    costs = defaultdict(float)
    for j, (train, valid, genes) in enumerate(fold['inner'], 1):
        partitions(slides, train, valid)
        y = P5.train_responses(assays, train, genes)
        axes = P5.axes_for_programs(y, slide_weights([slides[i].patient for i in train]))
        base, _ = P7.base_model(slides, train, train + valid, y, geometry, P7.INNER_BASE)
        f = P7.features(slides, train, valid, geometry, primitive, bank, f'{stem}_tune{j}')
        means, within, _ = P6.residual_heads(slides, train, valid, y, base, f, axes, arms=(L1,))
        truth = P5.held_responses(assays, valid, genes)
        for c, values in means[L1].items():
            costs['mean', c] += P6.held_loss(slides, valid, truth,
                                             {i: base[i] + p for i, p in zip(valid, values)}, 'mean')
        for c, values in within[L1].items():
            costs['within', c] += P6.held_loss(slides, valid, truth,
                                               {i: base[i] + values[i] for i in valid}, 'within')
    return {L1: {part: min((v, str(c), c) for (k, c), v in costs.items() if k == part)[2]
                 for part in ('mean', 'within')}}


def tune(slides, assays, fold, geometry, primitive, bank, stem, seed, strength):
    train, valid, genes = fold['inner'][0]
    partitions(slides, train, valid)
    y = P5.train_responses(assays, train, genes)
    axes = P5.axes_for_programs(y, slide_weights([slides[i].patient for i in train]))
    f = P7.features(slides, train, valid, geometry, primitive, bank, stem + '_tune1', True)
    base, _ = P7.base_model(slides, train, train + valid, y, geometry, P7.INNER_BASE)
    actual = {i: P7.half_program(assays[i], genes, axes) for i in train + valid}
    control = lambda ids, pred: loss(slides, ids, actual, pred, assays, genes, axes, base)
    chosen, receipts = {}, {}
    for kind in ('linear', 'additive'):
        path = fit_family(slides, f.probe, actual, train, kind, (0, 8), GRID)
        for name, (basis, rank) in P8.CELLS.items():
            if basis != kind:
                continue

            def evaluate(a):
                fit = path.get((rank, a))
                if fit is None:
                    fit = fit_family(slides, f.probe, actual, train, kind, (rank,), (a,))[rank, a]
                return control(valid, predict(slides, fit, f.probe, valid))

            chosen[name], receipts[name] = choose(GRID, evaluate)

    # All validation patients were held out of the frozen tune1 H&E feature fit.
    lopo = []
    patient = np.asarray([s.patient for s in slides])
    for donor in np.unique(patient[valid]):
        t = [i for i in fold['train'] if patient[i] != donor]
        v = [i for i in valid if patient[i] == donor]
        partitions(slides, t, v)
        keep = np.all([assays[i].columns(genes) >= 0 for i in t], axis=0)
        local_genes = np.asarray(genes)[keep].tolist()
        u, _, vt = np.linalg.svd(axes[keep], full_matrices=False)
        local_axes = u @ vt
        local_target = {i: P7.half_program(assays[i], local_genes, local_axes) for i in t + v}
        path = fit_family(slides, f.probe, local_target, t, 'compact', (4,), GRID)
        lopo.append((t, v, local_genes, local_axes, local_target, path))

    def compact(a):
        result = {}
        for t, v, g, axes0, target0, path in lopo:
            fit = path.get((4, a))
            if fit is None:
                fit = fit_family(slides, f.probe, target0, t, 'compact', (4,), (a,))[4, a]
            columns = np.isin(genes, g)
            result.update(loss(slides, v, target0, predict(slides, fit, f.probe, v), assays, g, axes0,
                               {i: base[i][:, columns] for i in v}))
        return result

    chosen['BARE_Compact256'], compact_losses = choose(GRID, compact)
    receipts['BARE_Compact256'] = dict(loss=compact_losses, lopo=[
        dict(held=slides[v[0]].patient, train=sorted(set(patient[t])), genes=len(g))
        for t, v, g, _, _, _ in lopo])
    l1 = {i: block[L1] for i, block in f.within.items()}
    for name, blocks in ((ANCHOR, f.probe), (ANCHOR_L1, l1)):
        costs = {}
        anchor = P8.fit_anchors(np.concatenate([blocks[i] for i in train]),
                                *labels(slides, train), seed)
        for eta in P8.ETAS:
            z = blocks if eta == 0 else {i: P8.center(anchor.align(x, eta)) for i, x in blocks.items()}
            if name == ANCHOR:
                a = chosen['BARE_FullWidth']
                fitted = fit_family(slides, z, actual, train, 'additive', (8,), (a,))[8, a]
                costs[eta] = control(valid, predict(slides, fitted, z, valid))
            else:
                pred = l1_prediction(slides, train, valid, y, base, f, z, axes, strength)
                pc = P7.base_program(pred, assays, valid, genes, axes)
                costs[eta] = loss(slides, valid, actual, pc)
        chosen[name] = min(costs, key=lambda a: np.mean(list(costs[a].values())))
        receipts[name] = dict(loss=costs, coverage=anchor.coverage)
    return chosen, receipts


def fold_ensemble(slides, assays, fold, geometry, bank, primitive, feature, base, query,
                  axes, chosen, strength, stem, seed):
    genes = fold['genes']
    target = {i: P7.half_program(assays[i], genes, axes) for i in fold['train']}
    sums, audits = {}, []
    for j, (train, valid) in enumerate(fold['ensemble'], 1):
        partitions(slides, train, valid + query)
        prediction, coverage = {}, {}
        for kind in ('linear', 'additive', 'compact'):
            arms = {a: r for a, (k, r) in P8.CELLS.items() if k == kind}
            path = fit_family(slides, feature.probe, target, train, kind,
                              tuple(arms.values()), tuple(sorted({chosen[a] for a in arms})))
            for a, r in arms.items():
                prediction[a] = predict(slides, path[r, chosen[a]], feature.probe, query)
        source = {i: feature.probe[i] for i in train + query}
        if chosen[ANCHOR] == 0:
            prediction[ANCHOR] = prediction['BARE_FullWidth']
        else:
            z, coverage[ANCHOR] = aligned(source, slides, train, chosen[ANCHOR], seed + j)
            a = chosen['BARE_FullWidth']
            fit = fit_family(slides, z, target, train, 'additive', (8,), (a,))[8, a]
            prediction[ANCHOR] = predict(slides, fit, z, query)
        prediction = {a: P7.apply_program(base, values, axes) for a, values in prediction.items()}
        y = P5.train_responses(assays, train, genes)
        b, _ = P7.base_model(slides, train, train + query, y, geometry, fold)
        # Cache rows are positional: keep the original validation prefix.
        f = P7.features(slides, train, valid + query, geometry, primitive, bank, f'{stem}_ens{j}')
        blocks = {i: f.within[i][L1] for i in train + query}
        prediction[L1_ENS] = l1_prediction(slides, train, query, y, b, f, blocks, axes, strength)
        if chosen[ANCHOR_L1] == 0:
            prediction[ANCHOR_L1] = prediction[L1_ENS]
        else:
            z, coverage[ANCHOR_L1] = aligned(blocks, slides, train, chosen[ANCHOR_L1], seed + j)
            prediction[ANCHOR_L1] = l1_prediction(slides, train, query, y, b, f, z, axes, strength)
        for a, values in prediction.items():
            if a not in sums:
                sums[a] = {i: np.zeros_like(v, dtype=float) for i, v in values.items()}
            for i, value in values.items():
                sums[a][i] += value / len(fold['ensemble'])
        audits.append(dict(train=sorted({slides[i].patient for i in train}),
                           omitted=sorted({slides[i].patient for i in valid}), coverage=coverage))
    return {a: {i: base[i].mean(0) + P8.center(p) for i, p in v.items()}
            for a, v in sums.items()}, audits


def sister(slides, assays, train, test, genes, axes, base, designs, location, seed):
    ids = train + test
    patients = np.asarray([s.patient for s in slides])
    pc = P7.base_program(base, assays, ids, genes, axes)
    residual = {i: P7.half_program(assays[i], genes, axes) - pc[i] for i in ids}
    halves = {}
    for i in test:
        c = assays[i].columns(genes)
        halves[i] = assays[i].halves[..., c[c >= 0]] @ axes[c >= 0]
    rng = np.random.default_rng(seed)
    fit = lambda x, y: P7.one_ridge(P8.center(x), P8.center(y), np.ones(len(x)))
    models = {name: {i: fit(z[i], residual[i]) for i in test} for name, z in designs.items()}
    pairs = []
    # Target-first order and source draw match the P7 random stream.
    order = sorted(P8.sister_pairs(patients, test), key=lambda st: (patients[st[1]], st[1], st[0]))
    for s, t in order:
        eligible = [i for i in train if len(residual[i]) >= len(residual[s])]
        source = min(eligible or train, key=lambda i: (np.linalg.norm(location[i] - location[s]), i))
        draw = rng.choice(len(residual[source]), len(residual[s]), replace=not bool(eligible))
        scores = {}
        for name, z in designs.items():
            matched = fit(z[source][draw], residual[source][draw])
            scores[name] = [P8.section_feve(pc[t] + z[t] @ b, halves[t])
                            for b in (models[name][s], matched)]
        pairs.append(dict(patient=patients[t], source=slides[s].name, target=slides[t].name,
                          matched=slides[source].name, matched_patient=patients[source],
                          source_spots=len(draw), replacement=not bool(eligible), by_design=scores))
    return pairs


def signed_loadings(genes, axes, mapping):
    result = []
    for j, beta in enumerate(axes.T, 1):
        b = beta * np.sign(beta[np.abs(beta).argmax()])
        def rows(indices):
            return [dict(id=genes[i], symbol=mapping.get(genes[i]), loading=float(b[i])) for i in indices]
        order = np.argsort(b, kind='stable')
        result.append(dict(pc=j, positive=rows(order[b[order] > 0][-10:][::-1]),
                           negative=rows(order[b[order] < 0][:10])))
    return result


def stratified_patches(slides, total=2000):
    groups = defaultdict(list)
    for i, slide in enumerate(slides):
        groups[slide.patient].append(i)
    mass = np.zeros(len(slides))
    for ids in groups.values():
        mass[ids] = total / (len(groups) * len(ids))
    n = mass.astype(int)
    rng = np.random.default_rng(1729)
    order = np.lexsort((rng.random(len(slides)), -(mass - n)))
    n[order[:total - n.sum()]] += 1
    if np.any(n > [len(s.xy) for s in slides]):
        raise ValueError('Stratified quota exceeds section capacity')
    return {i: np.sort(rng.choice(len(s.xy), n[i], replace=False)) for i, s in enumerate(slides)}


def stain_probe(scratch, manifest):
    """Load torch inside an isolated process and keep only frozen CLS derivatives."""
    try:
        import torch
        sys.path.insert(0, str(ROOT / 'data/runtime/b13_pkgs'))
        try:
            import timm
        finally:
            sys.path.pop(0)
    except (ImportError, OSError) as error:
        return dict(status='unavailable', reason=str(error))
    from PIL import Image
    import warnings

    with (scratch / 'slides.pkl').open('rb') as f:
        slides = pickle.load(f)[:-len(EXTERNAL)]
    weight = ROOT / manifest['encoders']['kaiko_vitb16']['weights']
    digest = P5.sha256(weight)
    if {s.audit['encoder_weight_sha256'] for s in slides} != {digest}:
        raise ValueError('The stain-probe encoder differs from the frozen STNet inputs')
    if timm.__version__ != '1.0.30':
        raise ValueError('Stain probe requires the frozen timm 1.0.30 implementation')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    dtype = torch.float16 if device == 'cuda' else torch.float32
    model = timm.create_model('vit_base_patch16_224', num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).to(device=device, dtype=dtype)
    batch = 16 if device == 'cuda' else 8
    delta = .03
    spec = manifest['datasets']['STNet']
    sample = stratified_patches(slides)
    derivatives, parity = {}, {}

    def encode(rgb):
        image = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2)
        tokens = model.forward_features(image.to(dtype).div_(127.5).sub_(1))
        if tokens.shape[1:] != (197, 768):
            raise ValueError(f'Unexpected Kaiko token shape {tokens.shape}')
        return tokens[:, 0].float().cpu().numpy()

    with torch.inference_mode():
        for i, index in sample.items():
            slide = slides[i]
            receipt = P5.read_json(ROOT / spec['counts_dir'] / slide.name / 'counts.json')
            image, = (v for v in receipt['raw_source_files'] if v['role'] == 'histology_image')
            path = ROOT / image['destination']
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', Image.DecompressionBombWarning)
                with Image.open(path) as stream:
                    source = stream.convert('RGB')
            values = []
            for a in range(0, len(index), batch):
                rows = index[a:a + batch]
                crops = []
                for x, y in np.rint(slide.xy[rows]).astype(int):
                    box = (x - 112, y - 112, x + 112, y + 112)
                    if box[0] < 0 or box[1] < 0 or box[2] > source.width or box[3] > source.height:
                        raise ValueError(f'{slide.name}: frozen crop is outside the source image')
                    crops.append(np.asarray(source.crop(box)))
                rgb = np.stack(crops)
                if a == 0:
                    z, frozen = encode(rgb), slide.embeddings[rows]
                    cosine = (z * frozen).sum(1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(frozen, axis=1))
                    if np.min(cosine) < .99 or not np.isfinite(cosine).all():
                        raise ArithmeticError(f'{slide.name}: Kaiko crop/preprocess parity failed')
                    parity[slide.name] = float(cosine.min())
                values.append(np.stack([P8.central_difference(encode(plus), encode(minus), delta)
                                        for plus, minus in P8.stain_perturbations(rgb, delta)], axis=1))
            derivatives[i] = np.concatenate(values).astype(np.float32)
            source.close()
    with (scratch / 'stain.pkl').open('wb') as f:
        pickle.dump(derivatives, f, protocol=5)
    return dict(status='complete', device=device, dtype=str(dtype), delta=delta, weight_sha256=digest,
                crops={slides[i].name: slides[i].spot_ids[idx].tolist() for i, idx in sample.items()},
                count=sum(map(len, sample.values())), parity_min=parity)


def stain_features(slides, train, ids, jacobian):
    _, w = P6.slide_and_spot_weights(slides, train)
    fit = fit_pca(np.concatenate([slides[i].embeddings for i in train]), w, 32)
    z = {i: P8.center(fit(slides[i].embeddings).astype(float)) for i in ids}
    # Equal patient then section mass in the Gram matrix of the derivatives.
    j = np.concatenate([jacobian[i] for i in train]).astype(float) / fit.scale
    groups = np.repeat([slides[i].patient for i in train], [len(jacobian[i]) for i in train])
    sections = np.repeat(train, [len(jacobian[i]) for i in train])
    j *= np.sqrt(P8.weights(groups, sections))[:, None, None]
    return z, j @ fit.axes


def stain_arm(slides, assays, fold, query, axes, base, jacobian):
    train, test, genes = (fold[k] for k in ('train', 'test', 'genes'))
    alpha, tuning = {}, {}
    for d in (0, 2, 4):
        name = {0: STAIN_CONTROL, 2: STAIN_NULL + '_d2', 4: STAIN_NULL}[d]
        tuning[name] = defaultdict(dict)
    for ti, vi, g in fold['inner']:
        partitions(slides, ti, vi)
        y = P5.train_responses(assays, ti, g)
        a = P5.axes_for_programs(y, slide_weights([slides[i].patient for i in ti]))
        actual = {i: P7.half_program(assays[i], g, a) for i in ti + vi}
        z, j = stain_features(slides, ti, ti + vi, jacobian)
        for d, name in ((0, STAIN_CONTROL), (2, STAIN_NULL + '_d2'), (4, STAIN_NULL)):
            transform = np.eye(32) if d == 0 else P8.null_coordinates(P8.stain_axes(j, d))
            design = {i: x @ transform for i, x in z.items()}
            # A linear null-space fit preserves the equality after training.
            for penalty in GRID:
                predicted = stain_predict(slides, ti, vi, design, actual, penalty)
                tuning[name][penalty].update(loss(slides, vi, actual, predicted))
    # Share the control's tuned regularization to isolate the null constraint.
    selected = min(GRID, key=lambda a: np.mean(list(tuning[STAIN_CONTROL][a].values())))
    alpha[STAIN_CONTROL] = alpha[STAIN_NULL + '_d2'] = alpha[STAIN_NULL] = selected
    target = {i: P7.half_program(assays[i], genes, axes) for i in train}
    z0, j = stain_features(slides, train, train + query, jacobian)
    designs = {STAIN_CONTROL: z0}
    for d, name in ((2, STAIN_NULL + '_d2'), (4, STAIN_NULL)):
        basis = P8.stain_axes(j, d)
        complement = P8.null_coordinates(basis)
        designs[name] = {i: x @ complement for i, x in z0.items()}
        if np.linalg.norm(basis.T @ complement) > 1e-12:
            raise ArithmeticError('Stain-null coefficient coordinates are not orthogonal')
    preds = {}
    for name, z in designs.items():
        preds[name] = P7.apply_program(base, stain_predict(slides, train, query, z, target, selected), axes)
    # Test outcomes enter this diagnostic after all stain-arm predictions are sealed.
    pc = P7.base_program(base, assays, train + test, genes, axes)
    residual = {i: P7.half_program(assays[i], genes, axes) - pc[i] for i in train + test}
    patients, sections = labels(slides, test)
    energy = {}
    for rank in (8, 32):
        x, y, p, s = blocks_for_fit(slides, train, z0, residual, rank)
        reference = P8.ridge_path(x, y, P8.weights(p, s), (.1,))[.1]
        beta, _ = P8.local_slopes(np.concatenate([z0[i][:, :rank] for i in test]),
                                  np.concatenate([residual[i] for i in test]), patients, sections, .1)
        for d in (2, 4):
            basis = P8.stain_axes(j[..., :rank], d)
            energy[f'{rank}D_d{d}'] = P8.stain_energy(beta - reference, basis,
                                                     seed=1729 + fold['fold'], return_null=True)
    return preds, designs, dict(alpha=alpha, tuning=tuning, energy=energy, patients=sorted(set(patients)))


def blocks_for_fit(slides, ids, blocks, target, rank):
    return (np.concatenate([blocks[i][:, :rank] for i in ids]),
            np.concatenate([target[i] for i in ids]), *labels(slides, ids))


def stain_predict(slides, train, query, design, actual, penalty):
    x, y, p, s = blocks_for_fit(slides, train, design, actual, 32)
    beta = P8.ridge_path(x, y, P8.weights(p, s), (penalty,))[penalty]
    return {i: design[i] @ beta for i in query}


def worker(scratch, fold, with_stain):
    start = perf_counter()
    if any(os.environ.get(k) != '1' for k in THREADS):
        raise RuntimeError('Invalid spawn worker thread configuration')
    with (scratch / 'slides.pkl').open('rb') as f:
        slides = pickle.load(f)
    external = list(range(len(slides) - len(EXTERNAL), len(slides)))
    assays = {}
    for i in range(external[0]):
        with (scratch / f'assay_{i}.pkl').open('rb') as f:
            assays[i] = P5.Assay(*pickle.load(f))
    train, test, genes = (fold[k] for k in ('train', 'test', 'genes'))
    query = test + external
    partitions(slides, train, query)
    stem, seed = f'f{fold["fold"]}', 419 + 100 * fold['fold']
    geometry = P6.phase_setup(slides)
    with np.load(P7.CACHE, allow_pickle=False) as bank:
        primitive = {k: bank[k] for k in ('moments', 'projected_mean', 'quantile', 'grid')}
        primitive['blocks'] = P7.layouts(slides)
        strength = tune_l1(slides, assays, fold, geometry, primitive, bank, stem)
        choice, costs = tune(slides, assays, fold, geometry, primitive, bank, stem, seed, strength)
        print(f'P8 fold {fold["fold"]}: selected {choice}', flush=True)
        y = P5.train_responses(assays, train, genes)
        w, ws = P6.slide_and_spot_weights(slides, train)
        axes = P5.axes_for_programs(y, w)
        base, matched = P7.base_model(slides, train, train + query, y, geometry, fold, True)
        feature = P7.features(slides, train, query, geometry, primitive, bank, stem + '_outer', True)
        block = {i: a[L1] for i, a in feature.within.items()}
        l1 = l1_prediction(slides, train, query, y, base, feature, block, axes, strength)
        preds, ens = fold_ensemble(slides, assays, fold, geometry, bank, primitive, feature,
                                  base, query, axes, choice, strength, stem, seed)
        preds.update({BASE: base, L1: l1, P5.MATCHED: matched})
        cloud = P7.morphology(slides, primitive)
        location, _ = P7.cloud_fit(cloud, slides, train, train + test)
        fit = fit_pca(np.concatenate([block[i] for i in train]), ws, 8)
        x = {i: P8.center(fit(block[i]).astype(float)) for i in train + test}
        aligned_l1, coverage = aligned({i: block[i] for i in train + test}, slides, train,
                                       choice[ANCHOR_L1], seed)
        xa = {i: P8.center(fit(z).astype(float)) for i, z in aligned_l1.items()}
        designs = {'P7_A3': x, ANCHOR_L1: xa}
        probe = {i: feature.probe[i] for i in train + test}
        fit_probe = fit_pca(np.concatenate([probe[i] for i in train]), ws, 8)
        probe_aligned, probe_coverage = aligned(probe, slides, train, choice[ANCHOR], seed)
        designs['Probe_A3'] = {i: P8.center(fit_probe(z).astype(float)) for i, z in probe.items()}
        designs[ANCHOR] = {i: P8.center(fit_probe(z).astype(float)) for i, z in probe_aligned.items()}
    stain = None
    if with_stain:
        with (scratch / 'stain.pkl').open('rb') as f:
            jacobian = pickle.load(f)
        extra, stain_designs, stain = stain_arm(slides, assays, fold, query, axes, base, jacobian)
        preds.update(extra)
        designs.update(stain_designs)
    pairs = sister(slides, assays, train, test, genes, axes, base, designs, location, seed)
    rows = defaultdict(list)
    for i in test:
        P5.score_slide(rows, slides[i], assays[i], genes, {a: v[i] for a, v in preds.items()}, axes)
    return dict(fold=fold['fold'], genes=genes, axes=axes, choices=choice, tuning=costs,
                L1_tuning=strength, ensemble=ens, pairs=pairs, rows=dict(rows), stain=stain,
                a3_anchor_coverage={ANCHOR_L1: coverage, ANCHOR: probe_coverage},
                external={i: {a: v[i].astype(np.float32)
                                                          for a, v in preds.items()} for i in external},
                runtime=dict(pid=os.getpid(), seconds=perf_counter() - start, peak_bytes=P5.peak_bytes(),
                             threads={k: os.environ[k] for k in THREADS}))


HISTORY = {
    'Base_CGL_Ridge': (18.886, 16.415),
    'Token_Linear_L1': (19.262, 18.304),
    'L1_Ens5': (19.458, None),
    'B1a_StableSlope': (19.491, 19.514),
    'B1b_REMA': (19.414, 19.899),
    'P7_A4_Additive_0.1': (15.591, 22.980),
    'CGL_MatchedCLS': (None, 21.405),
}
ASSUMPTIONS = {
    'Cohorts': 'STNet 23 patients, 67 sections and 30,187 spots. HER2ST A1–D1 only; 1,129 H&E spots, 1,123 RNA pairs and 125 shared genes. Predictions are made for every H&E row before applying observed RNA masks.',
    'Targets and scoring': 'P5/P7 log1p CPM, native counts, training top250_mean panel, seed-4201 half-A for direct Top-8 targets, all five fissions for FEVE. PCs are trained within the relevant outer or tuning partition. All paired intervals use patient bootstrap, 10,000 draws, seed 1729.',
    'Cache and nesting': 'The exact P7 probe is available for each outer fold and tune1. The 2×2 uses that first frozen inner holdout for every cell; the other two cached inner partitions have histograms only. Compact LOPO uses each tune1-held donor in turn, fitting the compact head on all other outer-training donors with the tune1-frozen feature map. Its tune1 panel is restricted to genes measured throughout the LOPO fitting set, with the loading matrix orthonormalized on those genes. The five final BARE members share the outer-trained probe and program coordinates, as in P7 A4, and fit their heads only on their member training patients. L1 tuning uses all three historical inner partitions.',
    'BARE basis and readback': 'Equal weight per patient, then per section. Input clips and response clips use training 0.5/99.5 percentile limits. Linear uses clipped inputs. Full-width uses the linear coordinate and 3 training quartile hinges. Compact uses eight interior quantile hinges per 32 patient-balanced PC coordinates. All basis columns are centered within section and scaled by training weighted RMS. The ensemble replaces the same outer Base program component for all five arms; each member clips outputs before recentering and averaging.',
    'Penalties and random effects': 'Start at 0.1, 1, 10, 100; extend once to 0.01 or 1000 if the corresponding starting edge wins. Full-width and linear REMA use rank 8, compact rank 4. Patient residual slopes use the selected penalty with section-cluster covariance, diagonal DerSimonian–Laird T and full precision GLS. The updated coefficient is the common deployed curve.',
    'Sister pairs and loadings': 'P7 A3 uses 65 pairs in two directions, identical matched training sections and sampled spots for all transforms, alpha 0.1, patient-level means and paired bootstrap. PC labels refer to within-fold eigenvalue order. Loading signs are pinned by the largest absolute coefficient; frozen HGNC names and unresolved Ensembl IDs are retained.',
    'Anchors': 'Training patient-balanced PCA-32 and six hard k-means anchors. Each supported anchor covers a majority of training patients and has at least four spots and 1% of the query section. Align when at least two anchors have support; use minimum-motion completion for unsupported rotations. Tune eta on tune1 separately for L1 and BARE, with a matched eta=0 control. Seed 419 + 100 × outer fold, plus member index for member anchor fits.',
    'Stain probe': 'Seed 1729, equal quota by patient then by section via largest remainder, 2,000 native 224-pixel H&E crops. Log-concentration and plane-tangent angular steps are ±0.03. Frozen CLS derivatives only, projected through training-only standardized PCA-32 and its first 8 coordinates. Stain rank 4 in 32D is primary; stain rank 2 and the 8D space are sensitivity analyses. Haar random subspaces use 1,000 draws. The paired linear stain-null control shares its nested alpha. Half-A test residual slopes enter the descriptive energy calculation after predictions are sealed.',
    'Mechanistic gates': 'Primary enrichment uses a one-sided Haar tail probability. Anchor and null deployment gain use their paired matched-arm intervals. H recovery requires a positive lower interval for pooled transfer gain and gap attenuation, a nonnegative sister point estimate and a positive baseline gap. Near-random and tumor-intrinsic concentration are interpreted jointly from the estimates and fold loading tables.',
}


def external(slides, folds, p1, manifest):
    ids = list(folds[0]['external'])
    if tuple(slides[i].name for i in ids) != EXTERNAL:
        raise ValueError('External H&E cohort must be A1–D1')
    truth = {i: P5.external_truth(slides[i], manifest) for i in ids}
    mapping = P5.frozen_crosswalk(p1)
    intersection = set.intersection(*(set(f['genes']) for f in folds))
    common = sorted(g for g in intersection if all(mapping.get(g) in s.genes for s in truth.values()))
    if (len(common), sum(len(s.library) for s in truth.values())) != (125, 1123):
        raise ValueError('Frozen HER2ST gene or spot pairing mismatch')
    columns = [[f['genes'].index(g) for g in common] for f in folds]
    axes = folds[0]['axes'][columns[0]]
    rows, info = defaultdict(list), {}
    for i, slide in truth.items():
        assay = P5.prepare_assay(slide, common, mapping)
        pred = {a: np.mean([f['external'][i][a][:, c] for f, c in zip(folds, columns)], axis=0)
                for a in folds[0]['external'][i]}
        P5.score_slide(rows, slide, assay, common, pred, axes)
        info[slide.name] = dict(patient=slide.patient, paired=len(slide.library),
                                he_spots=len(slides[i].xy), shape=slide.counts.shape,
                                zero_fraction=1 - np.count_nonzero(slide.counts) / slide.counts.size,
                                library=P7.distribution(slide.library))
    return dict(genes=common, sections=info, metrics=P7.summarize(rows, external=True))


def pair_summary(pairs):
    donors = sorted({r['patient'] for r in pairs})
    n = len({tuple(sorted((r['source'], r['target']))) for r in pairs})
    if (len(donors), n, len(pairs)) != (23, 65, 130):
        raise ValueError(f'Invalid A3 patient/pair/direction inventory: {len(donors)}, {n}, {len(pairs)}')
    values = {a: np.stack([P5.safe_mean([r['by_design'][a] for r in pairs if r['patient'] == p], axis=0)
                           for p in donors]) for a in pairs[0]['by_design']}
    result = {}
    for a, v in values.items():
        sister, matched = v.transpose(1, 0, 2)
        valid = np.isfinite(sister) & np.isfinite(matched)
        sister, matched = np.where(valid, sister, np.nan), np.where(valid, matched, np.nan)
        h = sister - matched
        hp = P5.safe_mean(h, axis=1)
        row = dict(sister=P5.safe_mean(sister, axis=0), matched=P5.safe_mean(matched, axis=0),
                   h=P5.safe_mean(h, axis=0), h_ci95=axis_bootstrap(h), sister_ci95=axis_bootstrap(sister),
                   matched_ci95=axis_bootstrap(matched), mean_h=P5.safe_mean(hp),
                   mean_h_ci95=axis_bootstrap(hp), patient_h=dict(zip(donors, h)),
                   paired_patient_count=valid.sum(axis=0),
                   patient_sister=sister, patient_matched=matched)
        reference = {ANCHOR_L1: 'P7_A3', ANCHOR: 'Probe_A3',
                     STAIN_NULL: STAIN_CONTROL, STAIN_NULL + '_d2': STAIN_CONTROL}.get(a)
        if reference is not None:
            ref = values[reference]
            ds = P5.safe_mean(sister - ref[:, 0], axis=1)
            dm = P5.safe_mean(matched - ref[:, 1], axis=1)
            recovered = dm - ds
            row['recovery'] = {k: dict(gain=P5.safe_mean(v), ci95=axis_bootstrap(v))
                               for k, v in (('sister', ds), ('matched', dm), ('gap_attenuated', recovered))}
        result[a] = row
    return dict(pairs=pairs, patients=donors, unordered_pairs=n, directions=len(pairs), by_design=result)


def axis_bootstrap(values):
    values = np.asarray(values)
    if values.ndim == 2:
        return np.stack([axis_bootstrap(column) for column in values.T], axis=1)
    valid = values[np.isfinite(values)]
    return bootstrap(valid) if len(valid) else np.full(2, np.nan)


def paired(st, candidate, baseline):
    ids = sorted(st[baseline]['patient'])
    x = np.array([[st[a]['patient'][p]['program']['feve'] for p in ids]
                  for a in (candidate, baseline)])
    delta = x[0] - x[1]
    fixed = np.isin(ids, P7.TAIL)
    return dict(gain=float(P5.safe_mean(delta)), ci95=axis_bootstrap(delta),
                fixed_tail_gain=float(P5.safe_mean(delta[fixed])),
                fixed_tail_ci95=axis_bootstrap(delta[fixed]), patients=dict(zip(ids, delta)))


def verdict(st, ext, pairs, stain):
    go = {}
    for name in ('BARE_FullWidth', 'BARE_Compact256'):
        s, e = st[name], ext[name]
        pc, gene = s['program_macro']['feve'], s['gene_macro']['feve']
        gates = dict(program=bool(pc > .1949), gene=bool(gene > .0988),
                     negative_patients=bool(s['negative_patients'] <= 1),
                     external=bool(e['program_macro']['feve'] > .2298))
        go[name] = dict(go=all(gates.values()), gates=gates,
                        advanced_program=bool(pc >= .20), advanced_gene=bool(gene >= .10))
    linear = paired(st, 'Clipped_Linear_REMA', 'Clipped_Linear_Pooled')
    additive = paired(st, 'BARE_FullWidth', 'Bounded_Additive_Pooled')
    basis = paired(st, 'Bounded_Additive_Pooled', 'Clipped_Linear_Pooled')
    interaction = np.array([additive['patients'][p] - linear['patients'][p] for p in additive['patients']])
    lo, hi = additive['ci95']
    attribution = ('Independent REMA gain supported' if lo > 0 else
                   'Pooled additive outperformed REMA' if hi < 0 else
                   'Incremental REMA benefit unresolved; the paired interval includes zero')
    contrasts = {a: paired(st, a, b) for a, b in ((ANCHOR, 'BARE_FullWidth'), (ANCHOR_L1, L1_ENS),
                                                 (STAIN_NULL, STAIN_CONTROL),
                                                 (STAIN_NULL + '_d2', STAIN_CONTROL)) if a in st}

    def recovery(a, baseline):
        data = pairs['by_design'][a]['recovery']
        return bool(pairs['by_design'][baseline]['mean_h'] > 0 and data['sister']['gain'] >= 0
                    and data['matched']['ci95'][0] > 0 and data['gap_attenuated']['ci95'][0] > 0)

    primary = stain.get('energy', {}).get('32D_d4')
    enrich = None if primary is None else bool(primary['fraction'] > primary['expected'] and primary['p'] < .05)
    anchor_recovery = {a: recovery(a, b) for a, b in ((ANCHOR_L1, 'P7_A3'), (ANCHOR, 'Probe_A3'))}
    anchor_supported = any(gain and contrasts[a]['ci95'][0] > 0 for a, gain in anchor_recovery.items())
    null_recovery = recovery(STAIN_NULL, STAIN_CONTROL) if STAIN_NULL in st else None
    null_supported = (bool(enrich and null_recovery and contrasts[STAIN_NULL]['ci95'][0] > 0)
                      if STAIN_NULL in st else None)
    return dict(dual_cohort_go=go, additive_rema=additive, linear_rema=linear, pooled_basis=basis,
                interaction=dict(gain=P5.safe_mean(interaction), ci95=bootstrap(interaction)),
                attribution=attribution, sana=contrasts,
                rotation=dict(stain_enriched=enrich, anchor_gap_recovered=anchor_recovery,
                              null_gap_recovered=null_recovery,
                              repairable_stain_supported=null_supported,
                              repairable_anchor_shift_supported=anchor_supported))


def stain_summary(probe, folds):
    if probe['status'] != 'complete':
        return probe
    rows = [f['stain']['energy'] for f in folds]
    energy = {}
    for key in rows[0]:
        r = [a[key] for a in rows]
        patients = np.concatenate([a['per_patient'] for a in r])
        null = np.average([a.pop('null') for a in r], axis=0, weights=[len(a['per_patient']) for a in r])
        observed = patients.mean()
        energy[key] = dict(fraction=observed, ci95=bootstrap(patients), expected=r[0]['expected'],
                           p=(1 + np.count_nonzero(null >= observed)) / (1 + len(null)))
    return dict(**probe, energy=energy)


def cache_headers(plan=None):
    with ZipFile(P7.CACHE) as archive:
        required = {'fingerprint', 'moments', 'projected_mean', 'quantile', 'grid'}
        for f in range(1, 6):
            required.update(f'f{f}_{tag}_hist' for tag in ('outer', *(f'tune{j}' for j in range(1, 4)),
                                                           *(f'ens{j}' for j in range(1, 6))))
            required.update((f'f{f}_outer_rff', f'f{f}_tune1_rff'))
        paths = {name.removesuffix('.npy') for name in archive.namelist()}
        if not required <= paths:
            raise ValueError(f'Compact P7 cache lacks entries: {sorted(required - paths)}')
        if plan is not None:
            shapes = dict(moments=(31316, 1536), projected_mean=(31316, 64),
                          quantile=(31316, 320), grid=(31316, 1))
            for f in plan:
                for tag, train, query, _, probe in P7.partitions(f, f['external_ids']):
                    n = sum(f['he_sizes'][i] for i in train + query)
                    shapes[f'f{f["fold"]}_{tag}_hist'] = (n, 64)
                    if probe:
                        shapes[f'f{f["fold"]}_{tag}_rff'] = (n, 48)
            for key, shape in shapes.items():
                with archive.open(key + '.npy') as stream:
                    actual, fortran, dtype = P7.token_header(stream)
                expected = np.dtype('uint8' if key.endswith('_hist') else 'float32')
                if actual != shape or fortran or dtype != expected:
                    raise ValueError(f'Compact P7 cache schema mismatch for {key}: {actual}, {dtype}')
        return dict(status='headers_verified', entries=len(paths), bytes=P7.CACHE.stat().st_size)


def preflight():
    p1, prior, stage, manifest = P7.read_references()
    patients = sorted({p for f in p1['folds'] for p in f['test_patients']})
    outer = P5.patient_folds(patients, 5, 42)
    if (len(patients), len(p1['folds']), len(outer), len(prior['folds'])) != (23, 5, 5, 5):
        raise ValueError('Frozen outer patient or fold inventory mismatch')
    for j, ((train, test), receipt) in enumerate(zip(outer, p1['folds']), 1):
        inner = [[a, b] for a, b in P5.patient_folds(train, 3, 42 + j)]
        ref = stage['STNet']['folds'][j - 1]
        if (train != receipt['train_patients'] or test != receipt['test_patients']
                or inner != receipt['inner_patient_folds'] or len(receipt['genes']) != 250
                or ref['genes']['top250_mean'] != receipt['genes']):
            raise ValueError(f'Frozen P5–P7 fold mismatch at {j}')
    frozen = prior['HER2ST']
    if (tuple(frozen['sections']) != EXTERNAL or len(frozen['genes']) != 125
            or sum(x['spots'] for x in frozen['sections'].values()) != 1123):
        raise ValueError('P5 frozen HER2ST receipt mismatch')
    sizes = P7.preflight(P7.token_paths(manifest), p1)
    try:
        cache = cache_headers()
    except (PermissionError, FileNotFoundError) as error:
        cache = dict(status='unavailable', reason=str(error), present=P7.CACHE.is_file())
    audit = p1['cohort_audit']
    return dict(status='preflight_only', assumptions=ASSUMPTIONS, historical=HISTORY,
                preflight=dict(stnet_patients=len(patients), stnet_sections=sum(len(f['test_slides'])
                               for f in p1['folds']), he_spots=sizes, her2st_paired=1123,
                               her2st_shared_genes=125, cache=cache, raw_token_payload_bytes=0,
                               cohorts={k: {a: b for a, b in v.items()
                                            if a in ('spots', 'zero_fraction', 'library', 'patient_mean_library')}
                                        for k, v in audit.items()}))


def fmt(x):
    return '—' if x is None or not np.isfinite(x) else f'{100*x:.3f}%'


def pp(x):
    return '—' if x is None or not np.isfinite(x) else f'{100*x:+.3f} pp'


def interval(x):
    return f'[{pp(x[0])}, {pp(x[1])}]'


def render(result):
    lines = ['# P8 BARE and SANA', '', f'**Execution status** — `{result["status"]}`', '',
             '## Assumptions & Choices', '', '| Item | Specification |', '|---|---|']
    lines += [f'| {key} | {val} |' for key, val in result['assumptions'].items()]
    lines += ['', '## Prespecified decision table', '', '| Decision | Criteria |', '|---|---|',
              '| BARE dual-cohort go | Either BARE arm clears STNet Top-8 >19.49%, STNet Gene FEVE >9.88%, '
              'at most one negative patient, and HER2ST Top-8 >22.98%. Advanced STNet targets are ≥20% and ≥10%. |',
              '| Incremental REMA | Pair Cell (2,2) with Cell (2,1) by patient. A positive 95% interval supports '
              'an incremental REMA claim. Interpret the additive–linear contrast alongside the paired REMA interval. |',
              '| Repairable technical rotation | Enrichment above d/p with p<0.05, significant matched-control '
              'deployment gain and partial H recovery support a stain contribution. Anchor alignment separately '
              'tests repairable morphology shift. |',
              '| Biological rotation prior for encoder S1 | Near-random stain overlap together with H concentrated '
              'on tumor-intrinsic axes supports prioritizing the cross-encoder invariance experiment. Use the '
              'PC estimates, intervals and fold-specific signed HGNC loadings. |',
              '', '## Historical controls', '', '| Arm | STNet Top-8 | HER2ST Top-8 |', '|---|---:|---:|']
    lines += [f'| {name} | {fmt(a / 100 if a is not None else None)} | {fmt(b / 100 if b is not None else None)} |'
              for name, (a, b) in HISTORY.items()]
    if result['status'] != 'complete':
        pre = result['preflight']
        lines += ['', '## Preflight', '',
                  'Frozen patient folds, training panels, raw token headers and HER2ST pairing receipt verified.',
                  f'Compact-cache status — `{pre["cache"]["status"]}`. No token arrays were read.',
                  'The historical P7 A3 mean H is +21.64 pp. All P8 decision endpoints are pending host execution.']
        return '\n'.join(lines) + '\n'
    st, ext, d = result['STNet'], result['HER2ST']['metrics'], result['decision']
    lines += ['', '## Held-cohort performance', '',
              '| Arm | STNet Top-8 | STNet Gene FEVE | Negative patients | Fixed worst six | HER2ST Top-8 |',
              '|---|---:|---:|---:|---:|---:|']
    for name, s in st.items():
        lines.append(f'| {name} | {fmt(s["program_macro"]["feve"])} | {fmt(s["gene_macro"]["feve"])} | '
                     f'{s["negative_patients"]} | {fmt(s["fixed_tail"])} | {fmt(ext[name]["program_macro"]["feve"])} |')
    lines += ['', '## Paired contrasts and decision', '',
              '| Contrast | STNet patient means | 95% CI | Fixed-tail gain | Fixed-tail 95% CI |',
              '|---|---:|---:|---:|---:|']
    comparisons = {'REMA within full-width additive': d['additive_rema'],
                   'REMA within linear': d['linear_rema'], 'Additive within pooled': d['pooled_basis'], **d['sana']}
    for name, row in comparisons.items():
        lines.append(f'| {name} | {pp(row["gain"])} | {interval(row["ci95"])} | '
                     f'{pp(row["fixed_tail_gain"])} | {interval(row["fixed_tail_ci95"])} |')
    i = d['interaction']
    lines += ['', f'Factorial interaction {pp(i["gain"])} (95% CI {interval(i["ci95"])}).',
              f'{d["attribution"]}.']
    for name, row in d['dual_cohort_go'].items():
        gates = ', '.join(f'{k}={v}' for k, v in row['gates'].items())
        lines.append(f'- **{name}** — {"Go" if row["go"] else "No-go"} ({gates}).')
    lines += ['', '## Sister-section H by program', '', 'Historical P7 A3 mean H — +21.64 pp.', '',
              '| Design | Program | Sister FEVE | Matched-pool FEVE | H | 95% CI |',
              '|---|---|---:|---:|---:|---:|']
    for name, row in result['A3']['by_design'].items():
        for j, (s, m, h) in enumerate(zip(row['sister'], row['matched'], row['h']), 1):
            lines.append(f'| {name} | PC{j} | {fmt(s)} | {fmt(m)} | {pp(h)} | {interval(row["h_ci95"][:, j-1])} |')
    lines += ['', '| Design | Mean H | 95% CI | Sister change | Matched-pool change | Gap attenuated |',
              '|---|---:|---:|---:|---:|---:|']
    for name, row in result['A3']['by_design'].items():
        rec = row.get('recovery', {})
        shifts = [f'{pp(rec[k]["gain"])} {interval(rec[k]["ci95"])}' if k in rec else '—'
                  for k in ('sister', 'matched', 'gap_attenuated')]
        lines.append(f'| {name} | {pp(row["mean_h"])} | {interval(row["mean_h_ci95"])} | ' + ' | '.join(shifts) + ' |')
    lines += ['', '## Stain perturbation', '', f'Probe status — `{result["stain"]["status"]}`.']
    for label, row in result['stain'].get('energy', {}).items():
        lines.append(f'- **{label}** — fT {fmt(row["fraction"])} vs {fmt(row["expected"])} expected, '
                     f'Haar p={row["p"]:.4f}.')
    lines.extend(f'- **{key.replace("_", " ")}** — {value}.' for key, value in d['rotation'].items())
    lines += ['', '## Signed loading genes', '', '| Outer fold | Program | Positive | Negative |',
              '|---:|---|---|---|']
    for f in result['folds']:
        for row in f['loadings']:
            names = [', '.join(g['symbol'] or g['id'] for g in row[key]) for key in ('positive', 'negative')]
            lines.append(f'| {f["fold"]} | PC{row["pc"]} | {names[0]} | {names[1]} |')
    return '\n'.join(lines) + '\n'


def publish(result, scratch):
    targets = {'.md': render(result), '.json': json.dumps(P5.clean_json(result), indent=2, allow_nan=False) + '\n'}
    for suffix, content in targets.items():
        (scratch / (OUTPUT.name + suffix)).write_text(content, encoding='utf-8')
    P7.peak('P8 report publication')
    for suffix in targets:
        (scratch / (OUTPUT.name + suffix)).replace(OUTPUT.with_suffix(suffix))


def run(args):
    start = perf_counter()
    p1, prior, stage, manifest = P7.read_references()
    P7.WORK.mkdir(exist_ok=True, parents=True)
    ctx = mp.get_context('spawn')
    with TemporaryDirectory(prefix='p8_', dir=P7.WORK) as path:
        scratch = Path(path)
        slides, plan, audit = P7.prepare_stnet(p1, prior, stage, manifest, scratch)
        paths = P7.token_paths(manifest)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            cache = P7.prepare_cache(pool, paths, slides, plan, scratch)
        size = [len(s.xy) for s in slides]
        external_ids = list(range(len(slides) - len(EXTERNAL), len(slides)))
        cache.update(cache_headers([{**f, 'he_sizes': size, 'external_ids': external_ids} for f in plan]))
        print(f'P8 cache hit={cache["hit"]}; compact bytes={cache["bytes"]}', flush=True)
        probe = dict(status='skipped')
        if not args.skip_stain_probe:
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                probe = pool.submit(stain_probe, scratch, manifest).result()
            print(f'P8 stain probe: {probe["status"]}', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            tasks = [pool.submit(worker, scratch, f, probe['status'] == 'complete') for f in plan]
            folds = []
            for task in as_completed(tasks):
                folds.append(task.result())
                P7.peak('P8 fold collection')
                print(f'P8 fold {folds[-1]["fold"]}/5 complete at {perf_counter()-start:.1f}s', flush=True)
        folds.sort(key=lambda f: f['fold'])
        rows = defaultdict(list)
        for f in folds:
            for arm, values in f.pop('rows').items():
                rows[arm].extend(values)
        st = P7.summarize(rows)
        ext = external(slides, folds, p1, manifest)
        a3 = pair_summary([row for f in folds for row in f.pop('pairs')])
        stain = stain_summary(probe, folds)
        crosswalk = P5.frozen_crosswalk(p1)
        for f in folds:
            f['loadings'] = signed_loadings(f['genes'], f['axes'], crosswalk)
            f.pop('external')
        result = dict(status='complete', assumptions=ASSUMPTIONS, historical=HISTORY, STNet=st,
                      HER2ST=ext, A3=a3, stain=stain, folds=folds, data_audit=audit, split_plan=plan,
                      decision=verdict(st, ext['metrics'], a3, stain),
                      runtime=dict(seconds=perf_counter()-start, peak_main_bytes=P7.peak('P8 reporting'),
                                   python=sys.executable, workers=args.workers, start_method='spawn', cache=cache))
        publish(result, scratch)
        print(f'P8 wrote {OUTPUT.with_suffix(".md")} and {OUTPUT.with_suffix(".json")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Validate frozen inventories and lightweight headers')
    parser.add_argument('--write-preflight', action='store_true',
                        help='Publish an initial preflight report when both result paths are absent')
    parser.add_argument('--skip-stain-probe', action='store_true', help='Run the BARE, A3 and anchor modules only')
    parser.add_argument('--workers', type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.write_preflight and not args.dry_run:
        parser.error('--write-preflight requires --dry-run')
    if args.dry_run:
        result = preflight()
        print('P8 dry-run OK: 5 outer folds, 23 STNet patients, 67+4 sections, 30,187+1,129 H&E spots, '
              f'1,123 HER2ST RNA pairs / 125 genes, spawn workers={args.workers}.')
        print(f'Compact P7 cache: {result["preflight"]["cache"]}')
        if args.write_preflight:
            if any(OUTPUT.with_suffix(suffix).exists() for suffix in ('.md', '.json')):
                parser.error('At least one P8 report already exists')
            with TemporaryDirectory(prefix='p8_preflight_', dir=P7.WORK) as path:
                publish(result, Path(path))
        return
    run(args)


if __name__ == '__main__':
    mp.freeze_support()
    main()
