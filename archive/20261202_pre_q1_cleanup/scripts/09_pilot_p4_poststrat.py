"""Run P4 using read-only frozen Kaiko arrays and patient-disjoint RNA assays."""

import argparse
import hashlib
import inspect
import json
import os
import pickle
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

THREADS = 32
os.environ.update(PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS=str(THREADS),
                  MKL_NUM_THREADS=str(THREADS), OMP_NUM_THREADS=str(THREADS))
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from virtualst.data.loaders import (
    ROOT, Slide, audit_cohort, load_stnet, read_json, read_tsv_counts, sha256, target,
)
from virtualst.pilots import p4_poststrat_count as p4

SCALES = ("log1p_cpm", "log1p_raw", "raw")
FIXED = "PostStrat_FixedDict"
ECO = "PostStrat_EcoMod"
WITHIN = "PostStrat_EcoMod_Plus_WithinFE"
MATCH = "Matched_Feature_Ridge"
MATCH_FE = "Matched_Feature_Ridge_Plus_WithinFE"
SHUFFLE = "Shuffle_q_Sanity"
CGL = "CGL"
STRONG = "StrongDecoupledRidge"
UNIFIED = "Unified_PostStrat_FullLib_Count"
INDEPENDENT = "Unified_FullLib_SameMarginal_IndependentPair"
POISSON = "SameMean_IndependentPoisson"
NB = "SameMean_GeneSpecificNB"
PLN = "Original_P2_SignedLowRank_PLN"
OUTPUT = ROOT / "results/pilot_p4_poststrat"
CHECKPOINT = ROOT / "work/tmp/p4_count_execution.pkl"
MARKERS = {
    "epithelial": ("EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "TACSTD2"),
    "stromal": ("COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "SPARC", "FN1"),
    "immune": ("PTPRC", "CD3D", "CD3E", "CD74", "HLA-DRA", "LST1", "CCL5"),
    "proliferation": ("MKI67", "TOP2A", "PCNA", "UBE2C", "CCNB1", "CDK1", "TYMS"),
}
ASSUMPTIONS = {
    "Assay": "Native counts, all spots and full library including other. CPM is log1p(10000 × Y / max(L,1)). Unobserved genes are masked; other is re-aggregated only for conditional diagnostics when needed.",
    "Splits and units": "Outer donor folds seed 42 and inner seed 42 + one-based outer fold; top250_mean re-ranked per training split. Patient-macro metrics and paired percentile bootstrap, 10,000 draws, seed 1729.",
    "Morphology": "Fold-only 32 CLS PCs, 16 token PCs (four deterministic tokens sampled per training spot for PCA), 32 log-SPD PCs. All 196 frozen tokens contribute sample covariance and mean. CLS neighborhoods use 6/18 nearest nonself spots. Standardization is fit inside each split.",
    "Dictionary": "K = 8/16, ranks 2/4/8, L2 = .001/.01/.1, weighted k-means seeded 42. Slide ecology is centered and RMS-scaled using patient-balanced training slides. Algebraically absorb the RMS scale and stratum factor K into fitted loadings when predicting. Softmax bandwidth is the median training minimum Euclidean distance.",
    "Fixed effect": "Within-slide fixed effects project local 0/6/18-neighbor CLS, token mean and log-SPD against the full soft-stratum design. Design blocks are scaled using training data. Group L2 candidates are recorded per fold, including the zero branch.",
    "Count model": "Stratum is independently drawn per spot. Two symmetric depth states are shared by the slide; pair signs are conditionally independent between disjoint pairs and have symmetric Rademacher marginals, with edge-specific signed correlation. The gene program and all dispersion parameters are training estimates.",
    "Regional readouts": "Deterministic nonoverlapping local groups are made from nearby P2 pairs (unmatched spots form singleton units before grouping). Region mean scores use aggregated expected counts; probability is assessed as well because coupled and independent expected totals are identical.",
    "External transfer": "Exactly A1/B1/C1/D1; train on STNet only. Average five frozen predictions before scoring. Point and full-mixture endpoints use common measured genes across the five folds and four patients. Pair mixture NLL averages probabilities before taking the logarithm.",
    "External mapping": "Frozen P1 HGNC crosswalk receipts are reconciled by stable ID and filtered for reciprocal uniqueness on the union of available fold mappings. A symbol absent from that offline support is treated as unmapped.",
    "Program panels": "Four fixed curated breast tissue marker sets, intersected with the supported panel. Report independently named program coverage and scores for every available group, including a coverage check for the program gate.",
    "Poisson bounds": "S4/S3 are sample estimates of expectation inequalities under conditional independent full-depth Poisson sampling. Bootstrap intervals apply to the endpoint estimators separately.",
    "Probe C": "Use outer-fold panel inventory for a fixed 251-channel score. Mean regressions train separately on each inner training partition and never consume its held patient RNA. Fit independent NB and one shared-spot PLN on the resulting training OOF means. Shared-spot PLN and Poisson have identical multinomial composition given the full library. NB conditioning uses tilted Fourier coefficients with Chernoff and spectral tail bounds of 2e-15 on the tilted probability scale.",
    "Optimization and quadrature": "24 CP alternating ridge sweeps, 16 patient-weighted count epochs, Adam learning rate .012 and NumPy seed 42 + outer fold. Count loss is pair NLL per count channel plus equally weighted CPM MSE. CPU uses at most 192 pairs per batch and two randomly drawn CPM spots for the FE arm. CUDA uses 96 pairs and six CPM spots. The no-FE arm draws 48 CPM spots. Composite Frullani Gauss-Legendre order 10 per segment in fitting, order 16 in scoring, and 32 in convergence audits.",
    "Pair receipts": "Use P2's canonical cardinal geometry and CSR-order maximum matching. The NumPy implementation reproduces SciPy 1.16.3 traversal and verifies held-out pair counts, single/merged zero rates, and per-gene count means against P2 receipts.",
}


def grouped_folds(patients, n, seed):
    ids = np.unique(patients)
    return [(tuple(sorted(set(ids) - set(v))), tuple(sorted(v)))
            for v in np.array_split(np.random.default_rng(seed).permutation(ids), n)]


def neighbors(xy, k):
    d = np.square(xy[:, None] - xy[None, :]).sum(axis=-1)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :min(k, len(xy) - 1)]


class Panel:
    def __init__(self, slides):
        self.index = [{gene: i for i, gene in enumerate(s.genes)} for s in slides]
        self.totals = [s.counts.sum(axis=0, dtype=np.int64) for s in slides]

    def rank(self, train, n=250):
        eligible = sorted(set.intersection(*(set(self.index[i]) for i in train)))
        total = sum(self.totals[i][[self.index[i][g] for g in eligible]] for i in train)
        order = np.lexsort((eligible, -total))[:n]
        return np.asarray(eligible)[order]

    def counts(self, i, slide, genes, crosswalk=None):
        names = genes if crosswalk is None else [crosswalk.get(g) for g in genes]
        lookup = self.index[i]
        valid = np.array([g in lookup for g in names])
        out = np.full((len(slide.library), len(genes)), np.nan, dtype=np.float64)
        out[:, valid] = slide.counts[:, [lookup[g] for g in np.asarray(names, dtype=object)[valid]]]
        return out


def plans(slides, panel):
    patients = np.array([s.patient for s in slides])
    outer = grouped_folds(patients, 5, p4.SEED)
    inner = [grouped_folds(t, 3, p4.SEED + f) for f, (t, _) in enumerate(outer, 1)]
    p4.validate_folds(outer, patients, inner)
    p1 = read_json(ROOT / "results/pilot_p1_enrichment.json")
    stage = read_json(ROOT / "results/stage2a_morphofield.json")["STNet"]
    ids = lambda names: tuple(np.flatnonzero(np.isin(patients, names)).tolist())
    splits = []
    for f, ((t, v), inn) in enumerate(zip(outer, inner)):
        it, iv = ids(t), ids(v)
        genes = panel.rank(it)
        receipt = p1["folds"][f]
        manifest = dict(train_patients=list(t), test_patients=list(v),
                        train_slides=[slides[i].name for i in it], test_slides=[slides[i].name for i in iv],
                        inner_patient_folds=[[list(a), list(b)] for a, b in inn])
        if (any(receipt[k] != v or stage["folds"][f][k] != v for k, v in manifest.items())
                or receipt["genes"] != genes.tolist()):
            raise ValueError(f"P1 split/panel receipt mismatch in outer fold {f + 1}")
        splits.append((it, iv, [(ids(a), ids(b)) for a, b in inn], genes))
    return splits, p1, stage


def weighted_metric(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return np.nansum(rows, axis=0)


def programs(slides, train, expression):
    weight = p4.slide_weights([slides[i].patient for i in train])
    z = [expression[i] - expression[i].mean(axis=0) for i in train]
    cov = sum(w * (x.T @ x) / len(x) for w, x in zip(weight, z))
    return np.linalg.eigh(cov)[1][:, -8:][:, ::-1].copy()


def phase0(slides, panel, splits, adjacency):
    rows = defaultdict(list)
    for f, (train, valid, _, genes) in enumerate(splits, 1):
        counts = {i: panel.counts(i, slides[i], genes) for i in (*train, *valid)}
        x = {i: target(y, slides[i].library, "log1p_cpm") for i, y in counts.items()}
        axes = programs(slides, train, x)
        bank = np.stack([x[i].mean(axis=0) for i in train])
        for i in valid:
            s, y = slides[i], counts[i]
            mask = np.isfinite(y).all(axis=0)
            lo, hi = p4.poisson_difference_bounds(y[:, mask], s.library)
            n = len(lo)
            truth = x[i][:, mask]
            mean = truth.mean(axis=0)
            sibling = np.stack([x[j][:, mask].mean(axis=0) for j in valid
                                if j != i and slides[j].patient == s.patient])
            sibling_mean = np.nanmean(sibling, axis=0)
            available = np.isfinite(sibling_mean)
            mse, gap = p4.convex_reference(bank[:, mask], mean)
            near = truth[adjacency[i][:, :6]].mean(axis=1)
            r, r2 = p4.correlations(truth, near)
            center = truth - mean
            prog = center @ axes[mask]
            pr, pr2 = p4.correlations(prog, prog[adjacency[i][:, :6]].mean(axis=1))
            rows[s.patient].append(dict(
                fold=f, slide=s.name, spots=n, cells=int(lo.size), lower=float(lo.mean()),
                upper=float(hi.mean()), within_lower=float(lo.mean() * (1 - 1/n)),
                within_upper=float(hi.mean() * (1 - 1/n)), slide_lower=float(lo.mean() / n),
                slide_upper=float(hi.mean() / n), sibling_mse=float(np.mean((sibling_mean[available] - mean[available])**2)),
                convex_mse=mse, convex_dual_gap=gap, neighbor_gene_r=float(np.nanmean(r)),
                neighbor_gene_r2=float(np.nanmean(r2)), neighbor_program_r=float(np.nanmean(pr)),
                neighbor_program_r2=float(np.nanmean(pr2))))
        print(f"Phase 0 finite differences and privileged references, fold {f}/5", flush=True)
    fields = list(next(iter(rows.values()))[0])[4:]
    patient = {p: {k: float(np.average([r[k] for r in values], weights=[r["cells"] for r in values]))
                   for k in fields} for p, values in sorted(rows.items())}
    values = np.array([[a[k] for k in fields] for a in patient.values()])
    ci = p4.bootstrap(values)
    return dict(patients=patient, slides=rows, estimates={k: dict(estimate=float(values[:, j].mean()),
                ci95=ci[:, j].tolist()) for j, k in enumerate(fields)})


def frozen_crosswalk(reference):
    by_id, by_symbol = defaultdict(set), defaultdict(set)
    for fold in reference["folds"]:
        for gene, symbol in fold["external_gene_map"].items():
            if symbol:
                by_id[gene].add(symbol)
                by_symbol[symbol].add(gene)
    return {g: next(iter(v)) for g, v in by_id.items()
            if len(v) == 1 and len(by_symbol[next(iter(v))]) == 1}


def external_he(reference):
    """Open only the four permitted frozen sections. RNA access is deferred to scoring."""
    manifest = read_json(ROOT / "DATA_MANIFEST.json")["datasets"]
    folder = ROOT / manifest["HER2ST"]["kaiko_embeddings_dir"]
    weights = read_json(folder / "receipt.json")
    index = {r["section"]: r for r in weights["sections"]}
    audit = reference["cohort_audit"]["HER2ST_A1_D1"]["slides"]
    slides = []
    for name in p4.EXTERNAL:
        a = audit[name]
        source = external_folder(name)
        path = folder / f"{name}.npz"
        if (sha256(path) != index[name]["array_sha256"]
                or sha256(source / a["source_image"]) != index[name]["image_sha256"]
                or a["encoder_weight_sha256"] != weights["weight_sha256"]):
            raise ValueError(f"{name}: frozen HER2ST provenance differs from its audit")
        with np.load(path, allow_pickle=False) as file:
            x, xy, ids = (file[key] for key in ("embeddings", "pixel_xy", "spot_ids"))
        slides.append(Slide(name, a["local_donor_code"], (), None, x, xy, ids, None, a))
    return slides


def external_folder(name):
    spec = read_json(ROOT / "DATA_MANIFEST.json")["datasets"]["HER2ST"]
    return ROOT / spec["b1_raw_dir"] if name == "B1" else ROOT / spec["raw_sections_dir"] / name


def external_truth(he):
    genes, ids, y = read_tsv_counts(external_folder(he.name) / f"{he.name}.tsv.gz")
    lookup = {spot: i for i, spot in enumerate(ids)}
    paired = np.isin(he.spot_ids, ids)
    if len(lookup) != len(ids) or paired.sum() != len(ids):
        raise ValueError(f"{he.name}: count to H&E spot alignment")
    y = y[[lookup[q] for q in he.spot_ids[paired]]]
    return replace(he, genes=genes, counts=y, library=y.sum(axis=1, dtype=np.int64), paired=paired)


def patch_token_blocks(slides, nst, partitions, torch=None):
    """Transform the exact cache using 20 fitted subspaces in one pass after sampling."""
    nsplit = len(partitions)
    paths = [ROOT / f"data/derived/{name}_kaiko_patch_moments.npz" for name in ("stnet", "her2st")]
    files = [ZipFile(path, "r") for path in paths]

    def read(i, key):
        with files[int(i >= nst)].open(f"{slides[i].name}/{key}.npy", "r") as stream:
            return np.lib.format.read_array(stream, allow_pickle=False)

    try:
        train_moments = []
        for i, s in enumerate(slides[:nst]):
            info = json.loads(read(i, "identity").item())
            if (info["format"] != "kaiko-vitb16-224-patch-fp16-v1"
                    or info["spots"] != s.spot_ids.tolist() or info["weight"] != s.audit["encoder_weight_sha256"]
                    or not np.allclose(info["xy"], s.xy, rtol=0, atol=1e-6)):
                raise ValueError(f"{s.name}: token-cache identity mismatch")
            x = read(i, "tokens")
            rng = np.random.default_rng([p4.SEED, zlib.crc32(s.name.encode())])
            idx = rng.integers(0, 196, (len(x), 4))
            train_moments.append(p4.moments(x[np.arange(len(x))[:, None], idx].reshape(-1, 768).astype(np.float64)))
        h, cov = zip(*train_moments)
        bases = [p4.weighted_pca([h[i] for i in tr], [cov[i] for i in tr],
                                np.array([len(slides[i].spot_ids) for i in tr])
                                / sum(len(slides[i].spot_ids) for i in tr), 16) for tr in partitions]
        axes = np.concatenate([b for _, b in bases], axis=1)
        center = np.concatenate([a @ b for a, b in bases])
        device = None
        if torch is not None and torch.cuda.is_available():
            device = torch.as_tensor(axes, device="cuda")
        models = [[] for _ in partitions]
        for i, s in enumerate(slides):
            if i >= nst:
                info = json.loads(read(i, "identity").item())
                if (info["spots"] != s.spot_ids.tolist() or info["weight"] != s.audit["encoder_weight_sha256"]
                        or info["image"] != s.audit["image_sha256"]
                        or not np.allclose(info["xy"], s.xy, rtol=0, atol=1e-6)):
                    raise ValueError(f"{s.name}: external token identity mismatch")
            x = read(i, "tokens")
            if x.shape != (len(s.spot_ids), 196, 768) or x.dtype != np.float16:
                raise ValueError(f"{s.name}: invalid frozen patch tensor")
            features = np.empty((nsplit, len(x), 152), dtype=np.float32)
            for start in range(0, len(x), 32):
                stop = min(start + 32, len(x))
                chunk = x[start:stop].reshape(-1, x.shape[-1])
                if device is None:
                    projected = chunk.astype(np.float32) @ axes
                else:
                    projected = (torch.as_tensor(chunk, device="cuda").float() @ device).cpu().numpy()
                z = (projected - center).reshape(stop-start, 196, nsplit, 16).transpose(2, 0, 1, 3)
                m = z.mean(axis=-2)
                z = z - m[..., None, :]
                v = z.swapaxes(-1, -2) @ z / 195
                features[:, start:stop, :16] = m
                features[:, start:stop, 16:] = p4.svec(p4.log_spd(v))
            for j, target_list in enumerate(models):
                target_list.append(features[j].copy())
            if (i + 1) % 10 == 0 or i == len(slides) - 1:
                print(f"  Patch moments {i+1}/{len(slides)} from read-only tokens", flush=True)
        return models
    finally:
        for file in files:
            file.close()


def morphology(slides, adjacency, patch, train, cls_moments):
    weights = p4.slide_weights([slides[i].patient for i in train])
    h, v = zip(*(cls_moments[i] for i in train))
    center, pca = p4.weighted_pca(h, v, weights, 32)
    logged_stats = [p4.moments(patch[i][:, 16:]) for i in train]
    center_v, pca_v = p4.weighted_pca(*zip(*logged_stats), weights, 32)
    cls = [(s.embeddings - center) @ pca for s in slides]
    near = [x[n[:, :6]].mean(axis=1) for x, n in zip(cls, adjacency)]
    far = [x[n].mean(axis=1) for x, n in zip(cls, adjacency)]
    shape = [np.column_stack((x[:, :16], (x[:, 16:] - center_v) @ pca_v)) for x in patch]
    features = p4.standardize([np.column_stack((x, y, a, b)) for x, y, a, b in zip(cls, near, shape, far)],
                              train, weights)
    return features


def strata(features, train, weights, k, query=None):
    x = np.concatenate([features[i][:, :-32] for i in train])
    w = np.concatenate([np.full(len(features[i]), w / len(features[i])) for i, w in zip(train, weights)])
    c, tau = p4.morphology_clusters(x, w, k)
    query = range(len(features)) if query is None else query
    q = {i: p4.assign(features[i][:, :-32].astype(np.float64), c, tau) for i in query}
    local = {i: p4.within_design(q[i], features[i].astype(np.float64)) for i in q}
    center = weights @ np.stack([q[i].mean(axis=0) for i in train])
    return q, local, center, tau


def packed_targets(slides, panel, indices, genes):
    return {i: np.column_stack([target(panel.counts(i, slides[i], genes), slides[i].library, scale)
                                for scale in SCALES]).astype(np.float32) for i in indices}


def component_ridge(slides, design, train, y, penalties, within=False):
    weights = p4.slide_weights([slides[i].patient for i in train])
    if not within:
        x = np.stack([design[i].mean(axis=0, dtype=np.float64) for i in train])
        truth = np.stack([y[i].mean(axis=0, dtype=np.float64) for i in train])
        return list(p4.WeightedRidge(x, truth, weights).path(penalties))
    x = np.concatenate([design[i] - design[i].mean(axis=0, dtype=np.float64) for i in train])
    truth = np.concatenate([y[i] - y[i].mean(axis=0, dtype=np.float64) for i in train])
    w = np.concatenate([np.full(len(y[i]), a / len(y[i])) for i, a in zip(train, weights)])
    return list(p4.WeightedRidge(x, truth, w, intercept=False).path(penalties))


def residual_heads(local, q, y, train, weights, eco, penalties):
    residual = np.concatenate([y[i] - eco.predict(q[i]) for i in train])
    x = np.concatenate([local[i] for i in train])
    w = np.concatenate([np.full(len(local[i]), a / len(local[i])) for i, a in zip(train, weights)])
    ridge = p4.WeightedRidge(x, residual, w, intercept=False)
    # CLS (local and 6NN), token mean, log-SPD, and 18NN CLS.
    multiplier = np.repeat([1., 1., 2., .5, 1.], [32, 32, 16, 32, 32])
    return {a: (np.zeros((x.shape[1], residual.shape[1])) if a is None
                else ridge.grouped(float(a) * multiplier)[0]) for a in penalties}


def patient_loss(slides, valid, y, prediction, part="total"):
    """Score candidates by patient, per scale. All missing assay genes remain masked."""
    rows = defaultdict(list)
    for i in valid:
        diff = y[i] - prediction(i)
        mask = np.isfinite(diff).all(axis=0)
        mean = np.zeros(diff.shape[1])
        mean[mask] = diff[:, mask].mean(axis=0)
        if part == "between":
            weight = len(diff)
            err = np.where(mask, mean, np.nan)[None, :]
        elif part == "within":
            weight = 1
            err = diff - mean
        else:
            weight = 1
            err = diff
        cells = np.isfinite(err).reshape(len(err), 3, -1).sum(axis=(0, 2)) * weight
        rss = np.nansum(np.square(err).reshape(len(err), 3, -1), axis=(0, 2)) * weight
        rows[slides[i].patient].append((rss, cells))
    return sum(np.divide(*np.asarray(values).sum(axis=0)) for values in rows.values())


ECO_GRID = [(r, a) for r in (2, 4, 8) for a in (.001, .01, .1)]
RIDGE_GRID = (.001, .01, .1, 1., 10., 100.)
FE_GRID = (None, .01, .1, 1., 10.)


def tune_point(slides, panel, splits, features):
    losses, cached = defaultdict(lambda: np.zeros(3)), []
    for (train, valid), block in zip(splits, features):
        genes = panel.rank(train)
        y = packed_targets(slides, panel, (*train, *valid), genes)
        weights = p4.slide_weights([slides[i].patient for i in train])
        designs = {}
        for k in (8, 16):
            q, local, center, _ = strata(block, train, weights, k, (*train, *valid))
            estimator = p4.EcoFit([q[i] for i in train], [y[i] for i in train], weights, center)
            models = {(r, a): estimator.fit(r, a) for r, a in [(0, 0.), *ECO_GRID]}
            for choice, model in models.items():
                losses[k, *choice] += patient_loss(slides, valid, y, lambda i: model.predict(q[i]))
            designs[k] = (q, local, center, models)
        cached.append((train, valid, y, weights, designs))
    k, rank, penalty = min((key for key in losses if key[1] > 0), key=lambda key: losses[key][0])
    fixed_k = k
    reg = defaultdict(lambda: np.zeros(3))
    for train, valid, y, weight, designs in cached:
        q, local, center, models = designs[k]
        eco = models[rank, penalty]
        for a, beta in residual_heads(local, q, y, train, weight, eco, FE_GRID).items():
            reg[WITHIN, a] += patient_loss(slides, valid, y, lambda i: eco.predict(q[i], local[i], beta))
        base = {i: p4.matched_design(q[i], center) for i in q}
        for arm in (MATCH, MATCH_FE):
            x = base if arm == MATCH else {i: np.column_stack((base[i], local[i])) for i in q}
            for part in ("between", "within"):
                path = component_ridge(slides, x, train, y, RIDGE_GRID, part == "within")
                for a, (beta, offset) in zip(RIDGE_GRID, path):
                    def predict(i, b=beta, c=offset):
                        z = x[i] - x[i].mean(axis=0) if part == "within" else x[i]
                        return z @ b + c
                    reg[arm, part, a] += patient_loss(slides, valid, y, predict, part)
    fe = min(FE_GRID, key=lambda a: reg[WITHIN, a][0])
    match = {arm: {part: [min(RIDGE_GRID, key=lambda a: reg[arm, part, a][j])
                          for j in range(3)] for part in ("between", "within")} for arm in (MATCH, MATCH_FE)}
    return dict(k=k, rank=rank, penalty=penalty, fixed_k=fixed_k, fe_penalty=fe, matched=match,
                eco_validation={str(key): v.tolist() for key, v in losses.items()},
                residual_and_matched_validation={str(key): v.tolist() for key, v in reg.items()})


def choice_heads(slides, design, train, y, choice, within):
    penalties = sorted(set(choice))
    path = dict(zip(penalties, component_ridge(slides, design, train, y, penalties, within)))
    width = y[train[0]].shape[1] // 3
    columns = [slice(j*width, (j+1)*width) for j in range(3)]
    return (np.column_stack([path[a][0][:, c] for a, c in zip(choice, columns)]),
            np.concatenate([path[a][1][c] for a, c in zip(choice, columns)]))


def cgl_predictions(slides, train, query, y, choice):
    x = p4.standardize([s.embeddings for s in slides], train)
    w = p4.slide_weights([slides[i].patient for i in train])
    p = np.stack([x[i].mean(axis=0) for i in train]).astype(np.float64)
    xm = w @ p
    p -= xm
    ys = np.stack([y[i].mean(axis=0) for i in train])
    ym = w @ ys
    dx = np.concatenate([(x[i] - x[i].mean(axis=0)) * np.sqrt(wgt / len(x[i]))
                         for i, wgt in zip(train, w)]).astype(np.float32)
    dy = np.concatenate([(y[i] - y[i].mean(axis=0)) * np.sqrt(wgt / len(y[i]))
                         for i, wgt in zip(train, w)]).astype(np.float32)
    between = (p.T @ (w[:, None] * p)).astype(np.float32)
    pb = (p.T @ (w[:, None] * (ys - ym))).astype(np.float32)
    within, cb = dx.T @ dx, dx.T @ dy
    eye = np.eye(dx.shape[1], dtype=np.float32)
    unique = {(m, a): np.linalg.solve(between + m * within + a * eye, pb + m * cb)
              for m, a in choice}
    width = y[train[0]].shape[1] // 3
    coef = np.column_stack([unique[tuple(key)][:, j*width:(j+1)*width] for j, key in enumerate(choice)])
    return {i: (x[i] - xm) @ coef + ym for i in query}


def strong_predictions(slides, adjacency, train, query, y, ridge_alpha, design):
    """Reproduce Stage 2A with its frozen per-component penalties and spatial spot weights."""
    ys = np.stack([y[i].mean(axis=0) for i in train])
    weight = p4.slide_weights([slides[i].patient for i in train])
    summary = [np.r_[s.embeddings.mean(axis=0), s.embeddings.std(axis=0)] for s in slides]
    between = p4.WeightedRidge(np.stack([summary[i] for i in train]), ys, weight)
    a = ridge_alpha["slide"][:3]
    w = ridge_alpha["spatial"][:3]
    x = np.concatenate([design[i] for i in train])
    sy = np.concatenate([y[i] - y[i].mean(axis=0) for i in train])
    within = p4.WeightedRidge(x, sy, np.ones(len(x)))
    sb = dict(zip(sorted(set(a)), between.path(sorted(set(a)))))
    sw = dict(zip(sorted(set(w)), within.path(sorted(set(w)))))
    width = y[train[0]].shape[1] // 3
    cols = [slice(j*width, (j+1)*width) for j in range(3)]
    b = np.column_stack([sb[alpha][0][:, c] for alpha, c in zip(a, cols)])
    c = np.concatenate([sb[alpha][1][col] for alpha, col in zip(a, cols)])
    d = np.column_stack([sw[alpha][0][:, col] for alpha, col in zip(w, cols)])
    return {i: summary[i] @ b + c + design[i] @ d for i in query}


def cls_context(slide, adjacency):
    x = slide.embeddings - slide.embeddings.mean(axis=0)
    blocks = (x, x[adjacency[:, :6]].mean(axis=1), x[adjacency].mean(axis=1))
    return np.column_stack([a - a.mean(axis=0) for a in blocks])


def refit_point(slides, train, query, y, features, choice, f):
    weights = p4.slide_weights([slides[i].patient for i in train])
    design = {k: strata(features, train, weights, k, (*train, *query))
              for k in set((choice["k"], choice["fixed_k"]))}
    q, local, center, tau = design[choice["k"]]
    q0, _, center0, tau0 = design[choice["fixed_k"]]
    get = lambda z, c: p4.EcoFit([z[i] for i in train], [y[i] for i in train], weights, c)
    eco = get(q, center).fit(choice["rank"], choice["penalty"])
    fixed = get(q0, center0).fit(0, 0.)
    penalty = choice["fe_penalty"]
    coef = residual_heads(local, q, y, train, weights, eco, [penalty])[penalty]
    result = {FIXED: {}, ECO: {}, WITHIN: {}, SHUFFLE: {}, MATCH: {}, MATCH_FE: {}}
    shuffles, decomposition, fixed_effect, ecology = [], [], [], []
    rng = np.random.default_rng([p4.SEED, f, 821])
    for i in query:
        m = eco.dictionary(q[i])
        ecology.append(float(np.linalg.norm(m-eco.alpha)/np.sqrt(m.size)))
        raw, mean, within = p4.poststratify(q[i], m)
        shuffle, smean, _ = p4.poststratify(q[i][rng.permutation(len(q[i]))], m)
        result[FIXED][i], result[ECO][i], result[SHUFFLE][i] = fixed.predict(q0[i]), raw, shuffle
        result[WITHIN][i] = eco.predict(q[i], local[i], coef)
        shuffles.append(max(np.max(np.abs(smean - mean)), np.max(np.abs(raw.mean(0) - shuffle.mean(0)))))
        decomposition.append(np.max(np.abs(raw - mean - within)))
        fixed_effect.append(np.max(np.abs(result[WITHIN][i].mean(0) - raw.mean(0))))
    for arm in (MATCH, MATCH_FE):
        x = {i: p4.matched_design(q[i], center) for i in q}
        if arm == MATCH_FE:
            x = {i: np.column_stack((x[i], local[i])) for i in q}
        setup = choice["matched"][arm]
        b, c = choice_heads(slides, x, train, y, setup["between"], False)
        d, _ = choice_heads(slides, x, train, y, setup["within"], True)
        for i in query:
            mean = x[i].mean(axis=0)
            result[arm][i] = mean @ b + c + (x[i] - mean) @ d
    audits = dict(tau=float(tau), fixed_tau=float(tau0), shuffle_max=float(max(shuffles)),
                  identity_max=float(max(decomposition)), residual_mean_max=float(max(fixed_effect)),
                  ecology_rms_query=dict(min=min(ecology), max=max(ecology)))
    if max(audits[k] for k in ("shuffle_max", "identity_max", "residual_mean_max")) >= 1e-12:
        raise ArithmeticError(f"Poststratification invariant violated: {audits}")
    return result, (q, local, center), audits


def point_record(slide, names, raw, estimate):
    observed = np.isfinite(raw).all(axis=0)
    y = raw[:, observed]
    names = names[observed]
    values = {}
    for scale in SCALES:
        t, p = target(y, slide.library, scale), estimate[scale][:, observed]
        delta = t - p
        mean = delta.mean(axis=0)
        r, _ = p4.correlations(t, p)
        record = dict(total_mse=(delta**2).mean(axis=0), between_mse=mean**2,
                      within_mse=((delta-mean)**2).mean(axis=0), within_r=r)
        if scale == "raw":
            p = np.maximum(p, 1e-12)
            logy = np.log(np.maximum(y, 1))
            d = 2 * (p - y + y * (logy - np.log(p)))
            for key, mask in (("all", np.ones(len(y), dtype=bool)),
                              ("depth_1_500", (slide.library >= 1) & (slide.library <= 500)),
                              ("depth_gt3440", slide.library > 3440)):
                record[key] = dict(cells=int(mask.sum() * len(names)),
                                   deviance=float(d[mask].sum()), squared_error=float((delta[mask]**2).sum()))
        values[scale] = record
    return dict(patient=slide.patient, slide=slide.name, genes=names, spots=len(y), scales=values)


def point_summary(rows):
    groups = defaultdict(list)
    for a in rows:
        groups[a["patient"]].append(a)
    result = {}
    for scale in SCALES:
        patients, gene_records = {}, defaultdict(list)
        for patient, subset in sorted(groups.items()):
            genes = sorted(set.union(*(set(a["genes"]) for a in subset)))
            gene_rows = {g: j for j, g in enumerate(genes)}
            w = np.array([a["spots"] for a in subset])
            n = w @ np.array([len(a["genes"]) for a in subset])
            metrics = ("total_mse", "between_mse", "within_mse", "within_r")
            m = {key: np.full((len(subset), len(genes)), np.nan) for key in metrics}
            for j, a in enumerate(subset):
                columns = [gene_rows[g] for g in a["genes"]]
                for key, data in m.items():
                    data[j, columns] = a["scales"][scale][key]
            dst = {key: float(np.nansum(m[key] * w[:, None]) / n) for key in metrics[:-1]}
            r = np.divide(np.nansum(m["within_r"], axis=0), np.isfinite(m["within_r"]).sum(axis=0),
                          out=np.full(len(genes), np.nan), where=np.isfinite(m["within_r"]).any(axis=0))
            dst["within_r"] = float(np.nanmean(r)) if np.isfinite(r).any() else None
            observed = np.isfinite(m["total_mse"]).T @ w
            mse = m["total_mse"].T @ w if np.isfinite(m["total_mse"]).all() else np.nansum(m["total_mse"] * w[:, None], axis=0)
            for j, g in enumerate(genes):
                gene_records[g].append([patient, float(mse[j] / observed[j]), float(r[j]) if np.isfinite(r[j]) else None])
            if scale == "raw":
                for key in ("all", "depth_1_500", "depth_gt3440"):
                    entries = [a["scales"][scale][key] for a in subset]
                    cells = sum(a["cells"] for a in entries)
                    dst[key] = dict(cells=cells,
                                    **{m: sum(a[m] for a in entries) / cells if cells else None
                                       for m in ("deviance", "squared_error")})
            patients[patient] = dst
        result[scale] = dict(patients=patients, patient_gene=gene_records,
                             macro={key: mean_available([v[key] for v in patients.values()]) for key in metrics})
        if scale == "raw":
            result[scale]["deviance_depth"] = {key: {m: mean_available([v[key][m] for v in patients.values()])
                                                    for m in ("deviance", "squared_error")}
                                              for key in ("all", "depth_1_500", "depth_gt3440")}
    return result


def mean_available(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def paired_comparison(candidate, competitors, key="total_mse", relative=False):
    names = sorted(competitors)
    ids = sorted(candidate)
    matrix = np.array([[candidate[i][key], *[competitors[n][i][key] for n in names]] for i in ids])
    index = int(matrix[:, 1:].mean(axis=0).argmin()) + 1
    score = matrix[:, index] - matrix[:, 0]
    statistic = (lambda m: m[:, 1:].min(axis=1) - m[:, 0])
    if relative:
        statistic = (lambda m: (m[:, 1:].min(axis=1) - m[:, 0]) / m[:, 1:].min(axis=1))
    return dict(rival=names[index-1], gain=float(score.mean()), wins=int((score > 0).sum()),
                patients=len(ids), ci95=p4.bootstrap(matrix, statistic).tolist(),
                by_patient=dict(zip(ids, score.tolist())))


def run_point(result, slides, panel, splits, adjacency, p1, stage, probability=None,
              checkpoint=None, restored=None):
    her = external_he(p1)
    p4.validate_cohorts(slides, her)
    nst = len(slides)
    all_slides = slides + her
    adjacency = adjacency + [neighbors(s.xy, 18) for s in her]
    ext = tuple(range(nst, len(all_slides)))
    partition = [p for train, _, inner, _ in splits for p in (train, *(t for t, _ in inner))]
    try:
        import torch
    except ImportError:
        torch = None
    result["environment"]["torch"] = None if torch is None else torch.__version__
    result["environment"]["cuda"] = bool(torch is not None and torch.cuda.is_available())
    point_rows, frozen, receipts = restored or (defaultdict(list), [], [])
    if len(receipts) < len(splits):
        tick = perf_counter()
        patch = patch_token_blocks(all_slides, nst, partition, torch)
        result["patch_seconds"] = result.get("patch_seconds", 0) + perf_counter() - tick
        cls_moments = [p4.moments(s.embeddings.astype(np.float64)) for s in all_slides]
        context = [cls_context(s, nn) for s, nn in zip(all_slides, adjacency)]
    crosswalk = frozen_crosswalk(p1)
    for f, (train, valid, inner, genes) in enumerate(splits, 1):
        if f <= len(receipts):
            continue
        tick = perf_counter()
        offset = 4 * (f - 1)
        features = [morphology(all_slides, adjacency, patch[offset+j], partition[offset+j], cls_moments)
                    for j in range(4)]
        print(f"STNet fold {f}/5, nested point-model selection", flush=True)
        choice = tune_point(all_slides, panel, inner, features[1:])
        y = packed_targets(slides, panel, train, genes)
        query = (*valid, *ext)
        predictions, design, provenance = refit_point(all_slides, train, query, y, features[0], choice, f)
        predictions[CGL] = cgl_predictions(all_slides, train, query, y, p1["folds"][f-1]["cgl_choice"])
        predictions[STRONG] = strong_predictions(all_slides, adjacency, train, query, y,
                                                  stage["folds"][f-1]["ridge_alpha"], context)
        for i in valid:
            raw = panel.counts(i, slides[i], genes)
            for arm, pred in predictions.items():
                values = dict(zip(SCALES, np.split(pred[i], 3, axis=1)))
                point_rows[arm].append(point_record(slides[i], genes, raw, values))
        frozen.append((genes, {arm: {i: np.split(v[i], 3, axis=1) for i in ext}
                               for arm, v in predictions.items()}))
        info = dict(fold=f, genes=genes.tolist(), splits={k: p1["folds"][f-1][k] for k in
                    ("train_patients", "test_patients", "train_slides", "test_slides", "inner_patient_folds")},
                    selection=choice, invariants=provenance, seconds=perf_counter()-tick)
        if probability is not None:
            probability.fold(f, train, valid, inner, genes, choice, design, predictions, all_slides, adjacency)
        receipts.append(info)
        if checkpoint is not None:
            checkpoint((point_rows, frozen, receipts))
        print(f"STNet fold {f}/5 point and requested fits finished in {perf_counter() - tick:.1f} s", flush=True)
    point = {arm: point_summary(rows) for arm, rows in point_rows.items()}
    cpm = "log1p_cpm"
    select = lambda arm: point[arm][cpm]["patients"]
    comp = paired_comparison(select(WITHIN), {arm: select(arm) for arm in (MATCH, MATCH_FE)})
    prior_cgl = p1["references"][cpm][CGL]["total_mse"]
    baseline_error = abs(point[CGL][cpm]["macro"]["total_mse"] - prior_cgl)
    if baseline_error > 5e-5:
        raise ArithmeticError(f"CGL parity with the frozen P1 reference failed: {baseline_error:.8g}")
    strong_error = abs(point[STRONG][cpm]["macro"]["total_mse"] -
                       p1["references"][cpm][STRONG]["total_mse"])
    if strong_error > 5e-5:
        raise ArithmeticError(f"StrongDecoupledRidge parity with P1 reference failed: {strong_error:.8g}")
    result["point"] = dict(arms=point, matched_comparison=comp, cgl_reference_max_mse_delta=baseline_error,
                           strong_reference_max_mse_delta=strong_error, headline={
                               arm: f"{m[cpm]['macro']['total_mse']:.6f} MSE, r={m[cpm]['macro']['within_r']:.6f}"
                               for arm, m in point.items()})
    result["folds"] = receipts
    # RNA is first opened here, after all requested outer fits and external predictions.
    truth = [external_truth(s) for s in her]
    inventory = Panel(truth)
    measurable = set.intersection(*(set(s.genes) for s in truth))
    genes = np.array(sorted(g for g in set.intersection(*(set(a) for a, _ in frozen))
                            if crosswalk.get(g) in measurable))
    if len(genes) == 0:
        raise ValueError("Empty frozen five-fold external mapped gene intersection")
    ext_rows, ext_program = defaultdict(list), defaultdict(list)
    if probability is not None:
        ext_regions = [np.unique(probability.regions[i][s.paired], return_inverse=True)[1]
                       for i, s in zip(ext, truth)]
        ext_pc = programs(slides, range(nst), {i: target(panel.counts(i, s, genes), s.library, "log1p_cpm")
                                              for i, s in enumerate(slides)})
    for j, s in enumerate(truth):
        raw = inventory.counts(j, s, genes, crosswalk)
        i = ext[j]
        for arm in point:
            member = [pred[arm][i] for _, pred in frozen]
            arrays = [np.stack([s.paired_rows(v[g][:, [list(g0).index(h) for h in genes]])
                                for (g0, _), v in zip(frozen, member)]) for g in range(3)]
            estimate = {scale: a.mean(axis=0) for scale, a in zip(SCALES, arrays)}
            ext_rows[arm].append(point_record(s, genes, raw, estimate))
            if probability is not None:
                total = np.mean([s.paired_rows(np.maximum(a[2], 0).sum(axis=1))*(1+d[3])
                                 for a, d in zip(member, probability.models)], axis=0)
                pr, _ = expression_programs(raw, np.maximum(estimate["raw"], 0), s.library, total,
                                            estimate["log1p_cpm"], ext_pc, genes, crosswalk, ext_regions[j])
                ext_program[arm].append((s.patient, pr))
    ext_summary = {arm: point_summary(rows) for arm, rows in ext_rows.items()}
    ext_comp = paired_comparison(ext_summary[WITHIN][cpm]["patients"],
                                 {comp["rival"]: ext_summary[comp["rival"]][cpm]["patients"]})
    result["external"] = dict(arms=ext_summary, mapped_genes=dict(zip(genes.tolist(), [crosswalk[g] for g in genes])),
                              point_comparison=ext_comp, crosswalk_sha256=p1["HER2ST"]["crosswalk_sha256"],
                              headline={"Patients": ", ".join(p4.EXTERNAL), "Mapped genes": len(genes),
                                        "Point direction": f"{ext_comp['wins']}/4 versus {comp['rival']}"})
    result["audit"]["HER2ST_A1_D1"] = audit_cohort(truth)
    result["gates"] = verdict(result)
    if probability is not None:
        probability.finish(result, truth, inventory, genes, crosswalk, ext_pc, ext_regions, ext_program)


def verdict(result):
    point_checks, prob_checks = {}, {}
    if "point" in result:
        pt = result["point"]
        metric = pt["arms"][WITHIN]["log1p_cpm"]["macro"]
        rival = pt["matched_comparison"]
        point_checks = {
            "STNet CPM MSE ≤ 0.9583": metric["total_mse"] <= .9583,
            "STNet within r ≥ 0.18": metric["within_r"] >= .18,
            "Matched-input wins ≥ 16/23": rival["wins"] >= 16,
            "Matched-input paired CI lower > 0": rival["ci95"][0] > 0,
            "HER2ST wins ≥ 3/4": result["external"]["point_comparison"]["wins"] >= 3,
        }
    if "probability" in result:
        prob_checks = result["probability"]["checks"]
    p = "Pending" if not point_checks else "Pass" if all(point_checks.values()) else "Fail"
    q = "Pending" if not prob_checks else "Pass" if all(prob_checks.values()) else "Fail"
    outcome = ("Undetermined" if "Pending" in (p, q) else "Dual Go" if p == q == "Pass" else
               "Point Go" if p == "Pass" else "Probability & Program Go" if q == "Pass" else "Pivot")
    return dict(point=point_checks, probability=prob_checks,
                headline={"Point Go": p, "Probability & Program Go": q, "Dual Go / Pivot": outcome})


def full_counts(panel, slides, i, genes):
    raw = panel.counts(i, slides[i], genes)
    remain = slides[i].library - np.nansum(raw, axis=1)
    if np.any(remain < 0):
        raise ValueError(f"{slides[i].name}: panel counts exceed physical library")
    return np.column_stack((raw, remain))


def native_fields(slides, adjacency, train, query, count, cls_moments):
    """Patient-balanced frozen H&E mean fields on the full outer calibration panel."""
    w = p4.slide_weights([slides[i].patient for i in train])
    h, v = zip(*(cls_moments[i] for i in train))
    center, axes = p4.weighted_pca(h, v, w, 32)
    local, summary = {}, {}
    for i in set((*train, *query)):
        z = (slides[i].embeddings - center) @ axes
        nn = adjacency[i]
        summary[i] = np.r_[z.mean(axis=0), z.std(axis=0)]
        parts = (z, z[nn[:, :6]].mean(axis=1), z[nn].mean(axis=1))
        local[i] = np.column_stack([x - x.mean(axis=0) for x in parts])
    raw = np.stack([count[i].mean(axis=0) for i in train])
    sm = np.stack([summary[i] for i in train])
    (a, b), = p4.WeightedRidge(sm, np.log(raw + .05), w).path([2.])
    correction = (w @ raw + 1e-6) / (w @ np.exp(sm @ a + b) + 1e-6)
    y = [np.log1p(count[i]) for i in train]
    wc = np.concatenate([np.full(len(t), sw/len(t)) for t, sw in zip(y, w)])
    (coef, _), = p4.WeightedRidge(np.concatenate([local[i] for i in train]),
                                 np.concatenate([t - t.mean(axis=0) for t in y]), wc,
                                 intercept=False).path([.5])
    mu = {}
    for i in query:
        delta = np.exp(np.clip(local[i] @ coef, -10, 10))
        mu[i] = correction * np.exp(summary[i] @ a + b) * delta / delta.mean(axis=0)
    return mu


def weights_for_cells(slides, ids, arrays):
    w = p4.slide_weights([slides[i].patient for i in ids])
    return np.concatenate([np.full(len(arrays[i]), a/len(arrays[i])) for i, a in zip(ids, w)])


def conditional_scores(count, mu, library, phi):
    present = np.isfinite(count).all(axis=0)
    present[-1] = False
    y, other = count[:, present], count[:, -1]
    m, total = mu[:, present], mu.sum(axis=1)
    poiss = (p4.poisson_log_prob(y, m).sum(axis=1)
             + p4.poisson_log_prob(other, mu[:, ~present].sum(axis=1))
             - p4.poisson_log_prob(library, total))
    other_ll = (p4.nb_log_prob(other, mu[:, -1], phi[-1]) if (~present).sum() == 1 else
                p4.nb_total_log_prob(other.astype(int), mu[:, ~present], phi[~present]))
    nb = (p4.nb_log_prob(y, m, phi[present]).sum(axis=1) + other_ll
          - p4.nb_total_log_prob(library, mu, phi))
    return {POISSON: poiss, "SameMean_SharedSpot_PLN": poiss, NB: nb}


def probe_c(slides, panel, splits, adjacency):
    """Native fixed-mean OOF experiment, before any P4 count optimization."""
    records, folds = defaultdict(list), []
    cls_moments = [p4.moments(s.embeddings.astype(np.float64)) for s in slides]
    for f, (train, valid, inner, genes) in enumerate(splits, 1):
        count = {i: full_counts(panel, slides, i, genes) for i in (*train, *valid)}
        # The outer training panel is fixed before the conditional calibration fits.
        # Each held inner label enters only dispersion estimation, never its mean fit.
        oof = {}
        for tr, va in inner:
            oof.update(native_fields(slides, adjacency, tr, va, count, cls_moments))
        y, mu = (np.concatenate([a[i] for i in train]) for a in (count, oof))
        w = weights_for_cells(slides, train, count)
        phi = p4.fit_nb_dispersion(y, mu, w)
        sigma = p4.fit_pln_sigma(y.sum(axis=1), mu.sum(axis=1), w)
        held = native_fields(slides, adjacency, train, valid, count, cls_moments)
        def score_slide(i):
            obs, m = count[i], held[i]
            score = conditional_scores(obs, m, slides[i].library, phi)
            zero = {POISSON: np.exp(-m), "SameMean_SharedSpot_PLN": p4.pln_zero(m, sigma),
                    NB: np.exp(-phi*np.log1p(m/phi))}
            names = np.concatenate((genes, ["other"]))
            mask = np.isfinite(obs).all(axis=0)
            # A missing panel gene changes the definition of the observed other bucket.
            mask[-1] = mask.all()
            rows = []
            for arm, zz in zero.items():
                rec = dict(slide=slides[i].name, spots=len(obs), genes=names[mask].tolist(),
                           observed_zero=(obs[:, mask] == 0).sum(axis=0),
                           predicted_zero=zz[:, mask].sum(axis=0),
                           composition_log_likelihood=float(score[arm].sum()))
                rows.append((arm, slides[i].patient, rec))
            return rows

        with ThreadPoolExecutor(max_workers=min(8, len(valid))) as executor:
            for rows in executor.map(score_slide, valid):
                for arm, patient, record in rows:
                    records[arm, patient].append(record)
        folds.append(dict(fold=f, phi=dict(zip(np.concatenate((genes, ["other"])).tolist(), phi.tolist())),
                          shared_spot_pln_sigma=float(sigma)))
        print(f"Phase 0 Probe C fixed-mean compositional scores, fold {f}/5", flush=True)
    by_arm = defaultdict(dict)
    for (arm, patient), rs in records.items():
        e = defaultdict(lambda: np.zeros(3))
        for r in rs:
            for g, obs, pred in zip(r["genes"], r["observed_zero"], r["predicted_zero"]):
                e[g] += [obs, pred, r["spots"]]
        aa = {g: dict(observed=float(a/n), predicted=float(b/n), absolute_error=float(abs(a-b)/n))
              for g, (a, b, n) in e.items()}
        by_arm[arm][patient] = dict(genes=aa,
            panel_mean_absolute_error=float(np.mean([a["absolute_error"] for g, a in aa.items() if g != "other"])),
            mean_composition_log_likelihood=sum(r["composition_log_likelihood"] for r in rs)/sum(r["spots"] for r in rs))
    metrics = ("panel_mean_absolute_error", "mean_composition_log_likelihood")
    return dict(folds=folds, arms=by_arm, macro={arm: {k: mean_available([a[k] for a in vals.values()])
                for k in metrics} for arm, vals in by_arm.items()})


def region_ids(xy, pairs, units_per_region=4):
    """Group the four nearest still-unassigned units around a deterministic anchor."""
    used = np.ones(len(xy), dtype=bool)
    used[pairs.ravel()] = False
    units = [*pairs, *np.flatnonzero(used)[:, None]]
    centroid = np.stack([xy[u].mean(axis=0) for u in units])
    order = np.lexsort((centroid[:, 1], centroid[:, 0]))
    dist = np.square(centroid[:, None, :] - centroid[None, :, :]).sum(axis=2)
    region = np.empty(len(xy), dtype=int)
    keep = np.ones(len(units), dtype=bool)
    n = 0
    for i in order:
        if keep[i]:
            members = np.flatnonzero(keep)
            chosen = members[np.argsort(dist[i, members], kind="stable")[:units_per_region]]
            keep[chosen] = False
            for j in chosen:
                region[units[j]] = n
            n += 1
    return region


def blocks_sum(x, region):
    out = np.zeros((int(region.max())+1, *x.shape[1:]), dtype=np.float64)
    np.add.at(out, region, x)
    return out


def program_metric(t, p):
    if t.ndim == 1:
        t, p = t[:, None], p[:, None]
    r, _ = p4.correlations(t, p)
    return dict(n=len(t), mse=float(np.square(t-p).mean()),
                r=float(np.nanmean(r)) if np.isfinite(r).any() else None)


def expression_programs(raw, pred, library, total, cpm, axes, genes, crosswalk, region):
    measured = np.isfinite(raw).all(axis=0)
    raw, pred, cpm = raw[:, measured], pred[:, measured], cpm[:, measured]
    t = target(raw, library, "log1p_cpm")
    t_reg = target(blocks_sum(raw, region), blocks_sum(library, region), "log1p_cpm")
    p_reg = target(blocks_sum(pred, region), blocks_sum(total, region), "log1p_cpm")
    center = lambda x: x - x.mean(axis=0)
    pc = axes[measured]
    result = {"PC8_spot": program_metric(center(t) @ pc, center(cpm) @ pc),
              "PC8_region": program_metric(center(t_reg) @ pc, center(p_reg) @ pc)}
    coverage = {}
    symbols = [crosswalk.get(g) for g in genes[measured]]
    for name, panel in MARKERS.items():
        cols = np.isin(symbols, panel)
        coverage[name] = [g for g, has in zip(symbols, cols) if has]
        if cols.sum() >= 2:
            result[name] = program_metric(t_reg[:, cols].mean(axis=1), p_reg[:, cols].mean(axis=1))
    return result, coverage


def summarize_programs(rows):
    out = {}
    for arm, data in rows.items():
        patient = defaultdict(lambda: defaultdict(list))
        for p, programs in data:
            for program, values in programs.items():
                patient[p][program].append(values)
        for p, scores in patient.items():
            patient[p] = {k: dict(
                rmse=float(np.sqrt(np.average([r["mse"] for r in v], weights=[r["n"] for r in v]))),
                r=mean_available([r["r"] for r in v])) for k, v in scores.items()}
            patient[p]["marker_macro"] = dict(rmse=mean_available([a["rmse"] for k, a in patient[p].items() if k in MARKERS]),
                                              r=mean_available([a["r"] for k, a in patient[p].items() if k in MARKERS]))
        programs = sorted(set.union(*(set(a) for a in patient.values())))
        macro = {k: {v: mean_available([a[k][v] for a in patient.values() if k in a])
                     for v in ("rmse", "r")} for k in programs}
        out[arm] = dict(patients=patient, macro=macro)
    return out


def summarize_zero(rows, p2_genes):
    result = defaultdict(dict)
    for (arm, pat), entries in rows.items():
        data = defaultdict(lambda: np.zeros(3))
        for names, observed, predicted, n in entries:
            for g, y, mu in zip(names, observed, predicted):
                data[g] += [y, mu, n]
        per = {g: dict(observed=a/n, predicted=b/n, absolute_error=abs(a-b)/n)
               for g, (a, b, n) in data.items()}
        sub = set(p2_genes[pat])
        result[arm][pat] = dict(per_gene=per,
            panel_mean_absolute_error=mean_available([a["absolute_error"] for a in per.values()]),
            p2_mean_absolute_error=mean_available([a["absolute_error"] for g, a in per.items() if g in sub]))
    return {arm: dict(patients=pats, macro={k: mean_available([p[k] for p in pats.values()]) for k in
                 ("panel_mean_absolute_error", "p2_mean_absolute_error")}) for arm, pats in result.items()}


def geometry(slides):
    try:
        from virtualst.pilots.p2_joint_shift_counts import adjacent_pairs
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        adjacent_pairs = p4.cardinal_pairs

    pairs, cosine, regions = [], [], []
    for s in slides:
        grid = np.array([tuple(map(int, spot.split("x"))) for spot in s.spot_ids])
        pi = adjacent_pairs(grid)
        x = s.embeddings.astype(np.float64)[pi]
        sim = np.einsum("ni,ni->n", x[:, 0], x[:, 1])
        dis = 1 - sim/np.maximum(np.linalg.norm(x[:, 0], axis=1)*np.linalg.norm(x[:, 1], axis=1), 1e-15)
        pairs.append(pi)
        cosine.append(dis)
        regions.append(region_ids(s.xy, pi))
    return pairs, cosine, regions


def log_pair_scores(prediction, raw, pair, index_pair, columns):
    model, q, base, read, native, rho, phi = prediction
    y = raw[pair][..., columns]
    m = native[pair][..., columns]
    b = base[pair] if base.ndim == 3 else base
    single = model.law.single_ll(y, b, q[pair], columns)
    return {UNIFIED: p4.pair_log_prob(single, rho[index_pair]),
            INDEPENDENT: p4.pair_log_prob(single, rho[index_pair], independent=True),
            POISSON: p4.poisson_log_prob(y, m).sum(axis=(1, 2)),
            NB: p4.nb_log_prob(y, m, phi[columns]).sum(axis=(1, 2))}


def audit_pair_receipt(y, genes, reference):
    observed = np.array([(y == 0).mean(), (y.sum(axis=1) == 0).mean(), (y.sum(axis=2) == 0).mean(),
                         (y.sum(axis=(1, 2)) == 0).mean(), y.mean()])
    zeros = reference["zero_calibration"]
    expected = np.array([*np.asarray(zeros["gene"])[0, :, 0], *np.asarray(zeros["panel"])[0, :, 0],
                         reference["paired_count"]["mean"]])
    means = [reference["by_gene"][g]["count"]["mean"] for g in genes]
    err = max(np.max(np.abs(observed-expected)), np.max(np.abs(y.mean(axis=(0, 1))-means)))
    if len(y) != reference["pairs"] or err > 1e-12:
        raise ArithmeticError(f"P2 pair receipt mismatch: count {len(y)}, expected {reference['pairs']}, error {err}")
    return float(err)


class ProbabilityStudy:
    def __init__(self, torch, slides, panel, p1):
        self.torch = torch
        self.slides, self.panel = slides, panel
        self.crosswalk = frozen_crosswalk(p1)
        self.p2 = read_json(ROOT / "results/pilot_p2_joint_counts.json")
        self.zero, self.nll, self.program, self.region_score = (defaultdict(list) for _ in range(4))
        self.models, self.pt, self.folds = [], [], []
        self.quadrature = {s: 0. for s in ("log1p_cpm", "log1p_raw", "zero")}
        self.mean_conservation = 0.
        self.p2_support = {}
        self.p2_fingerprint_max = 0.
        self.held_pairs = defaultdict(list)
        self.pairs = self.cosine = self.regions = None

    def predict(self, model, q, local, i, phi):
        base = model.base(q, local)
        read = p4.count_readout(model, base, q, self.torch)
        raw = p4.mean_native(base, q)
        expected = q @ np.exp(np.clip(model.dictionary.dictionary(q), -10, 12))
        self.mean_conservation = max(self.mean_conservation,
            float(np.max(np.abs(raw.mean(axis=0)-expected.mean(axis=0)) / np.maximum(expected.mean(axis=0), 1))))
        idx = np.unique(np.r_[0, len(q)//2, len(q)-1, raw.sum(axis=1).argmin(), raw.sum(axis=1).argmax()])
        check_base = base[idx] if base.ndim == 3 else base
        a = p4.count_readout(model, check_base, q[idx], self.torch, order=16)
        b = p4.count_readout(model, check_base, q[idx], self.torch, order=32)
        for key in self.quadrature:
            err = np.max(np.abs(a[key]-b[key])/np.maximum(np.abs(b[key]), 1e-14))
            self.quadrature[key] = max(self.quadrature[key], float(err))
            if err >= 1e-8:
                raise ArithmeticError(f"Frullani quadrature did not reach 1e-8 on section {i}: {key} {err}")
        rho = model.correlation(raw, self.pairs[i], self.cosine[i])
        return model, q, base, read, raw, rho, phi

    def fold(self, f, train, valid, inner, genes, choice, design, predictions, slides, adjacency):
        if self.pairs is None:
            self.pairs, self.cosine, self.regions = geometry(slides)
        q, local, center = design
        ext = range(len(self.slides), len(slides))
        y = {i: full_counts(self.panel, slides, i, genes) for i in (*train, *valid)}
        if any(not np.isfinite(y[i]).all() for i in train):
            raise ValueError("Training panel includes absent genes")
        train_data = [dict(patient=slides[i].patient, q=q[i], local=local[i], counts=y[i],
                           pairs=self.pairs[i], cosine=self.cosine[i]) for i in train]
        kwargs = dict(data=train_data, center=center, rank=choice["rank"], penalty=choice["penalty"],
                      fe_penalty=choice["fe_penalty"], seed=p4.SEED+f)
        if self.torch is not None and self.torch.cuda.is_available():
            model, trace = p4.fit_count_law(self.torch, **kwargs)
        else:
            model, trace = p4.fit_count_cpu(**kwargs)
        native = {i: p4.mean_native(model.base(q[i], local[i]), q[i]) for i in train}
        phi = p4.fit_nb_dispersion(np.concatenate([y[i] for i in train]), np.concatenate([native[i] for i in train]),
                                    weights_for_cells(slides, train, y))
        fold_p2 = self.p2["folds"][f-1]
        p2 = np.asarray(fold_p2["genes"])
        indices = [list(genes).index(g) for g in p2]
        if fold_p2["train_patients"] != sorted({slides[i].patient for i in train}):
            raise ValueError("Historical P2 receipt is not on the same STNet outer folds")
        source_sigma = np.exp(fold_p2["pln_log_sigma_and_correlation_coefficients"][0])
        truth = {i: target(y[i][:, :-1], slides[i].library, "log1p_cpm") for i in train}
        pc = programs(slides, train, truth)
        mean_obs = p4.slide_weights([slides[i].patient for i in train]) @ np.stack([y[i].mean(axis=0) for i in train])
        other_ratio = float(mean_obs[-1]/mean_obs[:-1].sum())
        freeze = {}
        coverage = {}
        for i in (*valid, *ext):
            save = self.predict(model, q[i], local[i], i, phi)
            if i in ext:
                freeze[i] = save
            else:
                row = self.score_stnet(slides[i], i, y[i], genes, indices, p2, pc, other_ratio,
                                       {a: m[i] for a, m in predictions.items()}, save, source_sigma)
                coverage[slides[i].name] = row
        self.models.append((genes, freeze, source_sigma, other_ratio))
        self.folds.append(dict(fold=f, epochs=trace, depth=float(model.law.depth),
                               gamma=model.law.gamma.tolist(), shape=model.law.phi.tolist(),
                               same_mean_shape=phi.tolist(), correlation=model.law.coupling.tolist(),
                               p2_genes=p2.tolist(), marker_coverage=coverage))

    def score_stnet(self, slide, i, count, genes, indices, p2, pc, other_ratio, point, prediction, sigma):
        model, q, base, read, native, rho, phi = prediction
        pair, region = self.pairs[i], self.regions[i]
        if not np.isfinite(count[:, indices]).all():
            raise ValueError("P2 requires all eight count genes in every STNet OOF section")
        arms = log_pair_scores(prediction, count, pair, np.arange(len(pair)), indices)
        self.held_pairs[slide.patient].append(count[pair][..., indices])
        for arm, ll in arms.items():
            self.nll[arm, slide.patient].append((len(pair), -float(ll.sum())))
        self.p2_support[slide.patient] = p2.tolist()
        self.pt.append(point_record(slide, genes, count[:, :-1], read))
        for arm, zero in self.zero_forecasts(read, native, phi, sigma).items():
            self.collect_zero(self.zero, slide.patient, arm, genes, count[:, :-1], zero)
        expected_depth = native.sum(axis=1)
        coverage = None
        for arm, arrays in point.items():
            cpm, _, raw = np.split(arrays, 3, axis=1)
            positive = np.maximum(raw, 0)
            pr, _ = expression_programs(count[:, :-1], positive, slide.library,
                (1 + other_ratio)*positive.sum(axis=1), cpm, pc, genes, self.crosswalk, region)
            self.program[arm].append((slide.patient, pr))
        results, coverage = expression_programs(count[:, :-1], native[:, :-1], slide.library, expected_depth,
                                                read["log1p_cpm"], pc, genes, self.crosswalk, region)
        for arm in (UNIFIED, INDEPENDENT):
            self.program[arm].append((slide.patient, results))
        measured = np.isfinite(count[:, :-1]).all(axis=0)
        projection = np.column_stack((np.ones(len(native.T)), np.vstack((pc*measured[:, None], np.zeros((1, 8))))))
        mean, coupled, independent = p4.regional_moments(model.law, base, q, pair, rho, region, projection)
        observed = blocks_sum(np.nan_to_num(count) @ projection, region)
        delta = (observed-mean)**2
        for arm, var in ((UNIFIED, coupled), (INDEPENDENT, independent)):
            score = delta/var + np.log(var)
            self.region_score[arm, slide.patient].append((len(observed), score.sum(axis=0)))
        return coverage

    @staticmethod
    def zero_forecasts(read, native, phi, sigma):
        return {UNIFIED: read["zero"], INDEPENDENT: read["zero"], POISSON: np.exp(-native[:, :-1]),
                NB: np.exp(-phi[:-1]*np.log1p(native[:, :-1]/phi[:-1])),
                "SameMean_P2_PLN_Marginal": p4.pln_zero(native[:, :-1], sigma)}

    @staticmethod
    def collect_zero(store, patient, arm, genes, y, pred):
        mask = np.isfinite(y).all(axis=0)
        store[arm, patient].append((genes[mask], (y[:, mask] == 0).sum(axis=0),
                                   pred[:, mask].sum(axis=0), len(y)))

    def finish(self, result, truth, inventory, common, crosswalk, pc, regions, ext_program):
        probability = self.summarize(result["point"])
        result["probability"] = probability
        result["numeric"] = dict(fine_vs_standard_relative_error=self.quadrature,
                                 raw_mean_conservation_max_relative=self.mean_conservation,
                                 headline={**{f"{s} 16 → 32 relative max": f"{e:.3e}" for s, e in self.quadrature.items()},
                                           "Raw within-FE conservation": f"{self.mean_conservation:.3e}"})
        self.external(result["external"], truth, inventory, common, crosswalk, pc, regions, ext_program)
        result["numeric"]["p2_pair_receipt_max_delta"] = self.p2_fingerprint_max
        result["gates"] = verdict(result)

    def summarize(self, point):
        group = defaultdict(dict)
        original = self.p2["STNet"]["patients"]
        for patient, data in self.held_pairs.items():
            err = audit_pair_receipt(np.concatenate(data), self.p2_support[patient], original[patient])
            self.p2_fingerprint_max = max(self.p2_fingerprint_max, err)
        for (arm, patient), rows in self.nll.items():
            pairs = sum(n for n, _ in rows)
            if pairs != original[patient]["pairs"]:
                raise ValueError(f"{patient}: P2 pair-count receipt mismatch")
            group[arm][patient] = dict(nll=sum(s for _, s in rows)/pairs, pairs=pairs)
            group[PLN][patient] = dict(nll=original[patient]["nll"]["SignedLowRank_PoissonLognormal"], pairs=pairs)
        rival = paired_comparison(group[UNIFIED], {a: b for a, b in group.items() if a != UNIFIED}, "nll")
        coupling = paired_comparison(group[UNIFIED], {INDEPENDENT: group[INDEPENDENT]}, "nll")
        zero = summarize_zero(self.zero, self.p2_support)
        zero_key = "panel_mean_absolute_error"
        zero_gain = paired_comparison(zero[UNIFIED]["patients"],
            {a: z["patients"] for a, z in zero.items() if a not in (UNIFIED, INDEPENDENT)}, zero_key, relative=True)
        zero_relative = zero_gain["gain"]/zero[zero_gain["rival"]]["macro"][zero_key]
        programs = summarize_programs(self.program)
        mark = {a: {p: values["marker_macro"] for p, values in d["patients"].items()} for a, d in programs.items()}
        marker_gain = paired_comparison(mark[UNIFIED], {a: v for a, v in mark.items() if a not in
                                            (UNIFIED, INDEPENDENT, SHUFFLE)}, "rmse", relative=True)
        mark_relative = marker_gain["gain"]/programs[marker_gain["rival"]]["macro"]["marker_macro"]["rmse"]
        pt = point_summary(self.pt)
        cpm = "log1p_cpm"
        point_delta = paired_comparison(pt[cpm]["patients"], {CGL: point["arms"][CGL][cpm]["patients"]}, relative=True)
        dss = defaultdict(dict)
        for (arm, p), rows in self.region_score.items():
            scores = sum(v for n, v in rows)/sum(n for n, v in rows)
            dss[arm][p] = dict(total=float(scores[0]), projected_program_mean=float(scores[1:].mean()))
        dss_compare = {k: paired_comparison(dss[UNIFIED], {INDEPENDENT: dss[INDEPENDENT]}, k)
                       for k in ("total", "projected_program_mean")}
        checks = {
            "CPM MSE degradation CI upper ≤ 2%": -point_delta["ci95"][0] <= .02,
            "Joint NLL gain ≥ 1.0 nat/pair": rival["gain"] >= 1.,
            "Joint NLL paired CI lower > 0": rival["ci95"][0] > 0,
            "Zero calibration error reduction ≥ 50%": zero_relative >= .5,
            "Regional marker RMSE reduction ≥ 20%": mark_relative >= .2,
            "Same-marginal independent pair loses joint NLL gain": coupling["ci95"][0] > 0,
        }
        nll = {a: mean_available([r["nll"] for r in p.values()]) for a, p in group.items()}
        return dict(headline={**{a: f"{v:.5f} nat/pair" for a, v in nll.items()},
                             "Primary NLL gain": f"{rival['gain']:.5f} versus {rival['rival']}",
                             "Panel zero error reduction": f"{zero_relative:.2%}",
                             "Regional marker RMSE reduction": f"{mark_relative:.2%}"},
                    count_point=pt, folds=self.folds, nll=nll, nll_patient=group, nll_primary=rival,
                    nll_same_marginal=coupling, zero=zero, zero_reduction=zero_relative,
                    zero_comparison=zero_gain, programs=programs, regional_marker_comparison=marker_gain,
                    regional_marker_reduction=mark_relative, regional_distribution_dss=dss,
                    regional_dss_comparison=dss_compare, point_noninferiority=point_delta, checks=checks)

    def external(self, result, truth, inventory, common, crosswalk, pc, regions, ext_program):
        extzero, extpoint, nll = defaultdict(list), [], defaultdict(dict)
        pairs_genes = self.p2["external_fit"]["scored_genes"]
        original = self.p2["HER2ST_A1_D1"]["patients"]
        dss = {}
        for j, s in enumerate(truth):
            i = len(self.slides)+j
            member, zeros, ll = defaultdict(list), defaultdict(list), defaultdict(list)
            assay = np.cumsum(s.paired)-1
            geometry_pairs = self.pairs[i]
            keep = np.flatnonzero(s.paired[geometry_pairs].all(axis=1))
            pair_for_count = assay[geometry_pairs[keep]]
            y3 = inventory.counts(j, s, np.array(pairs_genes), crosswalk)
            err = audit_pair_receipt(y3[pair_for_count], pairs_genes, original[s.patient])
            self.p2_fingerprint_max = max(self.p2_fingerprint_max, err)
            ext_native, ext_state = [], []
            for genes, prediction, sigma, _ in self.models:
                save = prediction[i]
                fit, q, base, read, native, rho, phi = save
                col = [list(genes).index(g) for g in common]
                ext_native.append(s.paired_rows(native.sum(axis=1)))
                project = np.zeros((native.shape[1], 9))
                project[:, 0], project[col, 1:] = 1, pc
                ext_state.append(p4.regional_moments(fit.law, s.paired_rows(base) if base.ndim == 3 else base,
                    q[s.paired], pair_for_count, rho[keep], regions[j], project))
                for t in SCALES:
                    member[t].append(s.paired_rows(read[t])[:, col])
                for arm, a in self.zero_forecasts(read, native, phi, sigma).items():
                    zeros[arm].append(s.paired_rows(a)[:, col])
                pos = [list(genes).index(g) for g in pairs_genes]
                padded = np.zeros((len(s.spot_ids), len(genes)))
                padded[np.ix_(np.flatnonzero(s.paired), pos)] = y3
                for arm, log in log_pair_scores(save, padded, geometry_pairs[keep], keep, pos).items():
                    ll[arm].append(log)
            y = inventory.counts(j, s, common, crosswalk)
            estimate = {t: np.mean(a, axis=0) for t, a in member.items()}
            extpoint.append(point_record(s, common, y, estimate))
            progs, coverage = expression_programs(y, estimate["raw"], s.library, np.mean(ext_native, axis=0),
                                                 estimate["log1p_cpm"], pc, common, crosswalk, regions[j])
            for arm in (UNIFIED, INDEPENDENT):
                ext_program[arm].append((s.patient, progs))
            ex = np.array(ext_state)
            region_mean = ex[:, 0].mean(axis=0)
            region_var = (ex[:, 1:] + ex[:, 0, None]**2).mean(axis=0) - region_mean**2
            region_var = np.maximum(region_var, 1e-10)
            observed = blocks_sum(np.column_stack((s.library, y @ pc)), regions[j])
            values = ((observed-region_mean)**2/region_var + np.log(region_var)).mean(axis=1)
            dss[s.patient] = {arm: dict(total=float(v[0]), projected_program_mean=float(v[1:].mean()))
                              for arm, v in zip((UNIFIED, INDEPENDENT), values)}
            for arm, group in zeros.items():
                self.collect_zero(extzero, s.patient, arm, common, y, np.mean(group, axis=0))
            for arm, log in ll.items():
                mix = p4.logsumexp(np.array(log), axis=0)-np.log(len(log))
                nll[arm][s.patient] = dict(nll=-float(mix.mean()), pairs=len(pair_for_count))
            nll[PLN][s.patient] = dict(nll=original[s.patient]["nll"]["SignedLowRank_PoissonLognormal"],
                                       pairs=len(pair_for_count))
        result.update(probability_point=point_summary(extpoint), probability_nll=nll,
                      probability_zero=summarize_zero(extzero, {s.patient: pairs_genes for s in truth}),
                      programs=summarize_programs(ext_program), regional_distribution_dss=dss,
                      marker_coverage=coverage,
                      probability_nll_comparison=paired_comparison(nll[UNIFIED],
                                {a: b for a, b in nll.items() if a != UNIFIED}, "nll"))
        result["headline"]["P2 common NLL panel"] = ", ".join(crosswalk[g] for g in pairs_genes)


def execution_key(slides):
    f = hashlib.sha256()
    f.update(Path(p4.__file__).read_bytes())
    for unit in (probe_c, native_fields, patch_token_blocks, morphology, tune_point, refit_point,
                 cgl_predictions, strong_predictions, point_record, geometry, ProbabilityStudy.fold,
                 ProbabilityStudy.score_stnet, ProbabilityStudy.predict):
        f.update(inspect.getsource(unit).encode())
    for source in ("DATA_MANIFEST.json", "results/pilot_p1_enrichment.json", "results/stage2a_morphofield.json",
                   "results/pilot_p2_joint_counts.json"):
        f.update(bytes.fromhex(sha256(ROOT/source)))
    for path in (ROOT/"data/derived").glob("*kaiko_patch_moments.npz"):
        f.update(f"{path.name}|{path.stat().st_size}|{path.stat().st_mtime_ns}".encode())
    for slide in slides:
        f.update(slide.audit["count_payload_sha256"].encode())
    return f.hexdigest().encode()


def write_checkpoint(key, contents):
    CHECKPOINT.parent.mkdir(exist_ok=True)
    staging = CHECKPOINT.with_suffix(f".{os.getpid()}.tmp")
    try:
        with staging.open("wb") as stream:
            stream.write(key)
            pickle.dump(contents, stream, protocol=5)
        staging.replace(CHECKPOINT)
    finally:
        staging.unlink(missing_ok=True)


def run_full(result, slides, panel, splits, adjacency, p1, stage, resume, start):
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        torch = None
    if torch is not None and torch.cuda.is_available():
        torch.set_num_threads(THREADS)
        torch.backends.cuda.matmul.allow_tf32 = False
    cuda = bool(torch is not None and torch.cuda.is_available())
    result["environment"]["count_backend"] = "torch_cuda" if cuda else "numpy_cpu"
    if not cuda and os.name == "nt":
        override = os.environ.get("P4_CXX")
        compilers = [Path(override)] if override else [
            Path(f"C:/rtools{version}/x86_64-w64-mingw32.static.posix/bin/g++.exe")
            for version in (45, 44)]
        compiler = next((path for path in compilers if path.is_file()), None)
        if compiler is not None:
            p4.start_native_pgf(compiler, CHECKPOINT.parent, THREADS)
            print(f"Native {THREADS}-thread Frullani CPU kernel compiled with {compiler}", flush=True)
            result["environment"].update(count_backend="numpy_threaded_native_pgf", pgf_compiler=str(compiler))
    study = ProbabilityStudy(torch, slides, panel, p1)
    key = execution_key(slides)
    restored, prior_seconds = None, 0.
    if resume:
        with CHECKPOINT.open("rb") as stream:
            if stream.read(len(key)) != key:
                raise ValueError("The checkpoint training source or data identity differs")
            saved = pickle.load(stream)
        result["phase0"]["probe_c"] = saved["probe"]
        result["patch_seconds"] = saved["patch_seconds"]
        restored, prior_seconds = saved["point_state"], saved["seconds"]
        study.__dict__.update(saved["probability_state"])
        result["previous_process_seconds"] = prior_seconds
        print(f"Resumed verified P4 checkpoint with {len(restored[2]) if restored else 0} completed outer folds",
              flush=True)
    else:
        if CHECKPOINT.exists():
            raise FileExistsError(f"Existing P4 checkpoint at {CHECKPOINT}. Use --resume to continue it.")
        result["phase0"]["probe_c"] = probe_c(slides, panel, splits, adjacency)

    def checkpoint(point_state):
        state = {k: v for k, v in study.__dict__.items() if k not in ("torch", "slides", "panel", "p2", "crosswalk")}
        write_checkpoint(key, dict(probe=result["phase0"]["probe_c"], patch_seconds=result.get("patch_seconds", 0),
                                   point_state=point_state, probability_state=state,
                                   seconds=prior_seconds+perf_counter()-start))

    if not resume:
        checkpoint(None)
    run_point(result, slides, panel, splits, adjacency, p1, stage, probability=study,
              checkpoint=checkpoint, restored=restored)
    result["status"] = "complete"


def render(result):
    lines = ["# P4 morphology-stratified count pilot", "", f"Status: **{result['status']}**.", ""]
    if "blocking_reason" in result:
        lines += [result["blocking_reason"], ""]
    if "phase0" in result:
        lines += ["## Phase 0 full-depth Poisson sampling and privileged diagnostics", "",
                  "Sister-section, convex and neighbor RNA comparisons are privileged diagnostics (特权诊断，非部署指标).",
                  "", "| Endpoint | Estimate | Patient bootstrap 95% CI |", "|---|---:|---:|"]
        for k, value in result["phase0"]["estimates"].items():
            a, b = value["ci95"]
            lines.append(f"| {k} | {value['estimate']:.6f} | [{a:.6f}, {b:.6f}] |")
        if "probe_c" in result["phase0"]:
            lines += ["", "### Probe C at the same held-out H&E mean", "",
                      "| Arm | Patient-macro gene zero MAE | Conditional composition log likelihood (nat/spot) |",
                      "|---|---:|---:|"]
            for arm, row in result["phase0"]["probe_c"]["macro"].items():
                lines.append(f"| {arm} | {row['panel_mean_absolute_error']:.6f} | "
                             f"{row['mean_composition_log_likelihood']:.6f} |")
        lines.append("")
    for section in ("point", "probability", "external", "numeric"):
        if section not in result:
            continue
        lines += [f"## {section.title()}", "",
                  "| Endpoint | Value |", "|---|---|"]
        lines.extend(f"| {k} | {v} |" for k, v in result[section].get("headline", {}).items())
        lines.append("")
        if section == "point":
            lines += ["| Arm | Scale | Total MSE | Slide mean MSE | Within MSE | Within r |",
                      "|---|---|---:|---:|---:|---:|"]
            for arm, rows in result[section]["arms"].items():
                for scale, entry in rows.items():
                    m = entry["macro"]
                    lines.append(f"| {arm} | {scale} | {m['total_mse']:.6f} | {m['between_mse']:.6f} | "
                                 f"{m['within_mse']:.6f} | {m['within_r']:.6f} |")
            c = result[section]["matched_comparison"]
            a, b = c["ci95"]
            lines += ["", f"CPM gain against {c['rival']} was {c['gain']:+.6f} MSE "
                      f"with paired 95% CI [{a:+.6f}, {b:+.6f}] and {c['wins']}/{c['patients']} wins.", ""]
        if section == "probability":
            pr = result[section]
            lines += ["| Arm | All-panel zero MAE | Eight-gene zero MAE |",
                      "|---|---:|---:|"]
            for arm, row in pr["zero"].items():
                z = row["macro"]
                lines.append(f"| {arm} | {z['panel_mean_absolute_error']:.6f} | {z['p2_mean_absolute_error']:.6f} |")
            lines += ["", "| Arm | PC8 spot RMSE | PC8 region RMSE | Marker region RMSE |",
                      "|---|---:|---:|---:|"]
            for arm, rows in pr["programs"].items():
                m = rows["macro"]
                lines.append(f"| {arm} | {m['PC8_spot']['rmse']:.6f} | {m['PC8_region']['rmse']:.6f} | "
                             f"{m['marker_macro']['rmse']:.6f} |")
            lines += ["", "The independent ablation shares the same expected program and regional totals. "
                      "Regional distributional gains are assessed with the Dawid–Sebastiani score.", ""]
        if section == "external":
            e = result["external"]
            candidate = e["arms"][WITHIN]["log1p_cpm"]["patients"]
            opponent = e["arms"][e["point_comparison"]["rival"]]["log1p_cpm"]["patients"]
            lines += ["| Section | P4 point CPM MSE | Matched Ridge CPM MSE | P4 count CPM MSE | Three-gene pair NLL |",
                      "|---|---:|---:|---:|---:|"]
            for n in p4.EXTERNAL:
                pid = result["audit"]["HER2ST_A1_D1"]["slides"][n]["patient"]
                cp = e.get("probability_point", {}).get("log1p_cpm", {}).get("patients", {}).get(pid, {})
                nb = e.get("probability_nll", {}).get(UNIFIED, {}).get(pid, {})
                describe = lambda x: f"{x:.6f}" if x is not None else "Pending"
                lines.append(f"| {n} | {candidate[pid]['total_mse']:.6f} | {opponent[pid]['total_mse']:.6f} | "
                             f"{describe(cp.get('total_mse'))} | {describe(nb.get('nll'))} |")
            lines += ["", "Per-patient and per-gene scores, native deviance by depth, program correlations, "
                      "and assay coverage are available in the JSON companion.", ""]
    lines += ["## Assumptions & Choices", "", "| Item | Choice |", "|---|---|"]
    lines.extend(f"| {key} | {value} |" for key, value in result["assumptions"].items())
    lines += ["", f"Elapsed wall time: {result['seconds']:.1f} s.", ""]
    if "gates" in result:
        lines += ["## Dual Go / Pivot", "", "| Gate | Check | Verdict |", "|---|---|---|"]
        gates = result["gates"]
        for key, name in (("point", "Point Go"), ("probability", "Probability & Program Go")):
            checks = gates.get(key, {})
            for item, value in checks.items():
                lines.append(f"| {name} | {item} | {'Pass' if value else 'Fail'} |")
            lines.append(f"| **{name}** | **All required checks** | **{gates['headline'][name]}** |")
        lines += [f"| **Dual Go / Pivot** | **Decision** | **{gates['headline']['Dual Go / Pivot']}** |", ""]
    return "\n".join(lines)


def write_results(result):
    files = {".json": json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
             ".md": render(result)}
    scratch = ROOT / "work/tmp"
    scratch.mkdir(exist_ok=True)
    for suffix, content in files.items():
        path = OUTPUT.with_suffix(suffix)
        tmp = scratch / f"{OUTPUT.name}.{os.getpid()}{suffix}"
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase0-only", action="store_true", help="Run the CPU-only Phase 0 diagnostics")
    parser.add_argument("--point-only", action="store_true", help="Run Phase 0 and the full point comparison")
    parser.add_argument("--resume", action="store_true", help="Continue the same verified full-study checkpoint")
    args = parser.parse_args()
    start = perf_counter()
    print(f"P4 runtime {sys.executable}, {THREADS} BLAS threads", flush=True)
    slides = load_stnet()
    panel = Panel(slides)
    splits, p1, stage = plans(slides, panel)
    adjacency = [neighbors(s.xy, 18) for s in slides]
    result = dict(schema="virtualst.p4.v1", status="partial", assumptions=ASSUMPTIONS,
                  environment=dict(python=sys.executable, numpy=np.__version__, threads=THREADS),
                  phase0=phase0(slides, panel, splits, adjacency), audit={"STNet": audit_cohort(slides)})
    try:
        if args.phase0_only:
            result["blocking_reason"] = "Phase 0 diagnostic run. Point and probability evaluation are pending."
        elif args.point_only:
            run_point(result, slides, panel, splits, adjacency, p1, stage)
            result["blocking_reason"] = "Point and Phase 0 diagnostics complete. Probability evaluation is pending."
        else:
            run_full(result, slides, panel, splits, adjacency, p1, stage, args.resume, start)
    except Exception as exc:
        result["status"] = "partial"
        result["blocking_reason"] = f"{type(exc).__name__}: {exc}"
        result["seconds"] = result.get("previous_process_seconds", 0) + perf_counter() - start
        result["gates"] = verdict(result) if "external" in result else verdict({})
        write_results(result)
        raise
    result.setdefault("gates", verdict({}))
    result["seconds"] = result.get("previous_process_seconds", 0) + perf_counter() - start
    write_results(result)
    if result["status"] == "complete":
        CHECKPOINT.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        p4.stop_native_pgf()
