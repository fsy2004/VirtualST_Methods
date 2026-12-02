"""Run the matched Paradigm I nested patient pilot and frozen external check."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import warnings
import zlib
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

os.environ.update(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
from scipy.linalg import eigh
from scipy.stats import spearmanr

from virtualst.baselines.models import grouped_folds, import_cuda, neighbors
from virtualst.data.loaders import (ROOT, GeneMoments, audit_cohort, distribution, load_her2st,
                                    load_stnet, read_json, sha256, target)
from virtualst.eval.metrics import MSE_KEYS, aggregate, record
from virtualst.pilots.p1_conditional_enrichment import (
    CountBatch, CudaFisher, FisherObjective, attention_model, covariance, fit_count, fit_fisher,
    ipf, minimize_count, oracle, paired_gain, poisson_cells, svec)

EXTERNAL = {"A1", "B1", "C1", "D1"}
TOKEN_FORMAT = "kaiko-vitb16-224-patch-fp16-v1"
HGNC = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
SEED = 42
BASELINE = "PositiveBaseline_mu0"
ORACLE = "SameMarginalOracle"
PROXY = "IPF_Y_plus_epsilon"
STANDARD = "StandardPoisson_Realloc"
FIXED = "FixedEffectPoisson_Realloc"
COND = "ParadigmI_Cond2x2_NuclearNorm"
MIL = "Matched_DynamicMIL_Realloc"
VARIANTS = (" (mean)", " (mean + V_i)")
SCALES = ("log1p_cpm", "log1p_raw", "raw")
FAMILIES = (STANDARD, FIXED, COND, MIL)
GRID = {STANDARD: (.015, .15), FIXED: (.015, .15), COND: ((.003, .006), (.015, .04)),
        MIL: (.001, .01)}
CGL_GRID = [(weight, alpha) for weight in (2., 8.) for alpha in (.1, 1., 10.)]
OUTPUT = ROOT / "results/pilot_p1_enrichment"


def image_sources(slides, cohort, manifest):
    spec = manifest["datasets"][cohort]
    if cohort == "STNet":
        for slide in slides:
            receipt = read_json(ROOT / spec["counts_dir"] / slide.name / "counts.json")
            image, = (x for x in receipt["raw_source_files"] if x["role"] == "histology_image")
            yield ROOT / image["destination"], 224, image["sha256"]
    else:
        receipt = read_json(ROOT / spec["kaiko_embeddings_dir"] / "receipt.json")
        by_section = {r["section"]: r for r in receipt["sections"]}
        for slide in slides:
            folder = spec["b1_raw_dir"] if slide.name == "B1" else spec["raw_sections_dir"] + "/" + slide.name
            row = by_section[slide.name]
            yield ROOT / folder / slide.audit["source_image"], row["crop_side_pixels"], row["image_sha256"]


def encoder(torch, weight):
    sys.path.insert(0, str(ROOT / "data/runtime/b13_pkgs"))
    try:
        import timm
    finally:
        sys.path.pop(0)
    if timm.__version__ != "1.0.30":
        raise ValueError("Expected the existing frozen-cache timm 1.0.30 runtime")
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False).cuda().half()


def extract_slide(slide, image, side, model, torch):
    n = len(slide.xy)
    tokens = np.empty((n, 196, 768), np.float16)
    rgb_variance = np.empty(n, np.float32)
    frozen = []
    with warnings.catch_warnings(), Image.open(image) as source, torch.inference_mode():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        source = source.convert("RGB")
        for start in range(0, n, 64):
            crops = []
            for x, y in np.rint(slide.xy[start:start + 64]).astype(int):
                left, top = x - side // 2, y - side // 2
                if left < 0 or top < 0 or left + side > source.width or top + side > source.height:
                    raise ValueError(f"{slide.name}: crop outside original image")
                crop = source.crop((left, top, left + side, top + side))
                if side != 224:
                    crop = crop.resize((224, 224), Image.Resampling.BICUBIC)
                crops.append(np.asarray(crop))
            rgb = torch.as_tensor(np.stack(crops), device="cuda")
            x = rgb.permute(0, 3, 1, 2).half().div_(127.5).sub_(1)
            patch_rgb = torch.nn.functional.avg_pool2d(x.float(), 16)
            rgb_variance[start:start + len(x)] = patch_rgb.var(dim=(2, 3), correction=0).sum(1).cpu().numpy()
            block = model.forward_features(x)
            if block.shape[1:] != (197, 768):
                raise ValueError(f"Unexpected Kaiko features {block.shape}")
            frozen.append(block[:, 0].float().cpu().numpy())
            tokens[start:start + len(x)] = block[:, 1:].cpu().numpy()
    cls = np.concatenate(frozen)
    cosine = np.sum(cls * slide.embeddings, 1) / np.linalg.norm(cls, axis=1) / np.linalg.norm(slide.embeddings, axis=1)
    if not np.isfinite(tokens).all() or np.min(cosine) < .99:
        raise ArithmeticError(f"{slide.name}: crop/encoder parity check {np.min(cosine)}")
    return tokens, rgb_variance, np.array([cosine.min(), cosine.mean()])


def cache_tokens(slides, cohort, manifest, torch):
    directory = ROOT / "data/derived"
    file = directory / f"{cohort.lower()}_kaiko_patch_moments.npz"
    weight = ROOT / manifest["encoders"]["kaiko_vitb16"]["weights"]
    weight_hash = sha256(weight)
    model = None
    for slide, (image, side, image_hash) in zip(slides, image_sources(slides, cohort, manifest)):
        prefix = slide.name + "/"
        if weight_hash != slide.audit["encoder_weight_sha256"]:
            raise ValueError(f"{slide.name}: Kaiko weight checksum mismatch")
        identity = dict(format=TOKEN_FORMAT, crop=side, image=image_hash, weight=weight_hash,
                        spots=slide.spot_ids.tolist(), xy=slide.xy.tolist())
        with ZipFile(file, "a", allowZip64=True) as archive:
            names = archive.namelist()
            key = prefix + "identity.npy"
            if key in names:
                with archive.open(key) as stream:
                    if json.loads(np.lib.format.read_array(stream).item()) != identity:
                        raise ValueError(f"{slide.name}: stale token cache identity")
                continue
            if any(name.startswith(prefix) for name in names):
                raise ValueError(f"{slide.name}: incomplete token-cache entry")
            if sha256(image) != image_hash:
                raise ValueError(f"{slide.name}: image checksum mismatch")
            if model is None:
                model = encoder(torch, weight)
            arrays = extract_slide(slide, image, side, model, torch)
            for name, values in zip(("tokens", "rgb_variance", "cls_parity", "identity"),
                                    (*arrays, np.array(json.dumps(identity)))):
                with archive.open(prefix + name + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, values, allow_pickle=False)
            print(f"{cohort} tokens {slide.name}: {len(slide.xy)} crops, CLS cosine min {arrays[2][0]:.6f}", flush=True)
            del arrays
    return file


def load_inputs(torch):
    manifest = read_json(ROOT / "DATA_MANIFEST.json")
    st = load_stnet()
    her = [s for s in load_her2st() if s.name in EXTERNAL]
    if {s.name for s in her} != EXTERNAL or any(s.audit["stnet_same_donor_images"] for s in her):
        raise ValueError("HER2ST A1-D1 donor disjointness failed")
    paths = [cache_tokens(ss, name, manifest, torch) for ss, name in ((st, "STNet"), (her, "HER2ST"))]
    return st, her, paths


def basis(x, dimensions):
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(0)
    z = x - center
    _, axes = eigh(z.T @ z, subset_by_index=(x.shape[1] - dimensions, x.shape[1] - 1))
    axes = axes[:, ::-1].copy()
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(dimensions)])
    return center.astype(np.float32), axes.astype(np.float32)


def token_basis(blocks, dimensions):
    n = sum(count for count, _, _ in blocks)
    center = sum(x for _, x, _ in blocks) / n
    cov = sum(g for _, _, g in blocks) / n - np.outer(center, center)
    _, axes = eigh(cov, subset_by_index=(len(center) - dimensions, len(center) - 1))
    axes = axes[:, ::-1].copy()
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(dimensions)])
    return center.astype(np.float32), axes.astype(np.float32)


def standardize(blocks, train):
    x = np.concatenate([blocks[i] for i in train])
    mean, std = x.mean(0), x.std(0)
    return [(z - mean) / np.where(std > 1e-7, std, 1) for z in blocks]


def token_features(slides, paths, splits, torch):
    """All 196 tokens enter the spot moments. Only sampled training tokens fit PCA."""
    nst = sum(s.name not in EXTERNAL for s in slides)
    sources = [np.load(p, allow_pickle=False) for p in paths]
    samples = []
    for s in slides[:nst]:
        rng = np.random.default_rng([SEED, zlib.crc32(s.name.encode())])
        z = sources[0][s.name + "/tokens"]
        indices = rng.integers(0, 196, (len(z), 4))
        x = z[np.arange(len(z))[:, None], indices].reshape(-1, 768).astype(np.float64)
        samples.append((len(x), x.sum(0), x.T @ x))
    transforms = [token_basis([samples[i] for i in train], 16) for train in splits]
    del samples
    print(f"Fitted {len(transforms)} training-only token PCA bases", flush=True)
    weights = torch.as_tensor(np.concatenate([a for _, a in transforms], axis=1), device="cuda")
    centers = torch.as_tensor(np.concatenate([c @ a for c, a in transforms]), device="cuda")
    projected = [[] for _ in splits]
    audit = {}
    for i, s in enumerate(slides):
        f = sources[int(i >= nst)]
        rgb = f[s.name + "/rgb_variance"]
        parity = f[s.name + "/cls_parity"]
        blocks = f[s.name + "/tokens"]
        values = [[] for _ in splits]
        for z in np.array_split(blocks, (len(blocks) + 31) // 32):
            local = torch.as_tensor(z, device="cuda").float() @ weights - centers
            local = local.reshape(len(z), 196, len(splits), 16).permute(2, 0, 1, 3)
            means = local.mean(dim=-2)
            cov = covariance(local)
            for j, (m, v) in enumerate(zip(means.cpu().numpy(), cov.cpu().numpy())):
                values[j].append((m, v))
        for j, v in enumerate(values):
            m, v = (np.concatenate(a) for a in zip(*v))
            trace = np.trace(v, axis1=1, axis2=2)
            if np.any(trace <= 0):
                raise ArithmeticError("Invalid real spot covariance")
            projected[j].append(np.concatenate((m, svec(v)), axis=1, dtype=np.float32))
            if j == 0:
                ev = np.linalg.eigvalsh(v)
                if ev.min() < -2e-5:
                    raise ArithmeticError("Invalid covariance spectrum")
                qlo, qhi = np.quantile(rgb, [.1, .9])
                audit[s.name] = dict(spots=len(trace), trace=distribution(trace), min_eigenvalue=float(ev.min()),
                                     cls_min_cosine=float(parity[0]), cls_mean_cosine=float(parity[1]),
                                     rgb_trace_spearman=float(spearmanr(rgb, trace).statistic),
                                     lower_rgb_decile_trace=float(np.median(trace[rgb <= qlo])),
                                     upper_rgb_decile_trace=float(np.median(trace[rgb >= qhi])))
    for s in sources:
        s.close()
    return [standardize(blocks, train) for blocks, train in zip(projected, splits)], audit


def count_maps(slides, genes):
    result = {}
    for i, s in enumerate(slides):
        lookup = {g: c for c, g in enumerate(s.genes)}
        observed = np.array([g in lookup for g in genes])
        y = np.full((len(s.library), len(genes)), np.nan, dtype=np.float32)
        y[:, observed] = s.counts[:, [lookup[g] for g in genes[observed]]]
        result[i] = y
    return result


def slide_weights(patients):
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    weight = 1. / counts[inverse]
    return weight / weight.sum()


def positive_baseline(slides, adjacency, train, y, torch):
    """Decoupled positive slide-mean and spatial within-slide Poisson estimates."""
    patients = [slides[i].patient for i in train]
    hm, axis = basis(np.concatenate([slides[i].embeddings for i in train]), 32)
    local = [(s.embeddings - hm) @ axis for s in slides]
    sm = standardize([np.stack((x.mean(0), x.std(0))).reshape(1, -1) for x in local], train)
    ds = np.concatenate([sm[i] for i in train]).astype(np.float64)
    truth = np.stack([y[i].mean(0, dtype=np.float64) for i in train])
    logged = np.log(truth + .05)
    w = slide_weights(patients)
    intercept = w @ logged
    fit = np.linalg.solve(ds.T @ (w[:, None] * ds) + 4 * np.eye(ds.shape[1]),
                          ds.T @ (w[:, None] * (logged - intercept)))
    exp_train = np.exp(intercept + ds @ fit)
    calibrate = (w @ truth + .002) / (w @ exp_train + .002)
    spatial = []
    for x, nn in zip(local, adjacency):
        blocks = [x, x[nn[:, :6]].mean(1), x[nn].mean(1)]
        spatial.append(np.concatenate([a - a.mean(0) for a in blocks], axis=1))
    spatial = standardize(spatial, train)
    batch = CountBatch(torch, [spatial[i] for i in train], [y[i] for i in train], patients)
    beta, diagnostics = fit_count(torch, batch, "column", .035)
    base = []
    for xd, x in zip(sm, spatial):
        log_mean = intercept + (xd @ fit)[0] + np.log(calibrate)
        delta = (x @ beta).astype(np.float64)
        profile = np.exp(delta - delta.max(0))
        base.append(np.exp(log_mean) * profile / profile.mean(0))
    return base, diagnostics


def allocate(base, score):
    score = score.astype(np.float64)
    matrix, error = ipf(base * np.exp(score - score.max()), base.sum(1), base.sum(0))
    log_scale = np.log(matrix) - np.log(base) - score
    cross_error = np.max(np.abs(log_scale - log_scale[:, :1] - log_scale[:1, :] + log_scale[0, 0]))
    if cross_error > 1e-9:
        raise ArithmeticError(f"Cross-ratio residual {cross_error}")
    return matrix, [error, float(cross_error)]


def connected_edges(nn):
    left = np.repeat(np.arange(len(nn)), 6)
    return np.unique(np.sort(np.c_[left, nn[:, :6].ravel()], axis=1), axis=0)


def fit_controls(slides, adjacency, train, x, y, base, torch, fisher, seed, choices=None):
    """Yield full refits or candidate paths from the same fold data."""
    ng = base[0].shape[1]
    log_base = [np.log(base[i]).astype(np.float32) for i in train]
    xs = [x[i] for i in train]
    ys = [y[i] for i in train]
    patients = [slides[i].patient for i in train]
    offsets = np.r_[0, np.cumsum([len(y) for y in ys])]
    edge_blocks = [connected_edges(adjacency[i]) + offsets[j] for j, i in enumerate(train)]
    groups = np.repeat(patients, [len(e) for e in edge_blocks])
    objective = FisherObjective(fisher, np.concatenate(ys), np.concatenate(log_base),
                                np.concatenate(edge_blocks), groups, seed)
    full = torch.as_tensor(np.concatenate(xs), device="cuda")
    for suffix, dims in zip(VARIANTS, (16, 152)):
        batch = CountBatch(torch, [z[:, :dims] for z in xs], ys, patients)
        for name, mode in ((STANDARD, "plain"), (FIXED, "fixed")):
            arm = name + suffix
            for penalty in GRID[name] if choices is None else [choices[arm]]:
                beta, diagnostics = fit_count(torch, batch, mode, penalty, log_base)
                yield arm, penalty, lambda i, b=beta: x[i][:, :len(b)] @ b, diagnostics
        del batch
        obj = objective.bind(full[:, :dims])
        arm = COND + suffix
        grid = GRID[COND] if choices is None else [choices[arm]]
        beta = full.new_zeros((dims, ng))
        for penalty in reversed(grid):
            beta, diagnostics = fit_fisher(obj, beta, *penalty)
            b = beta.cpu().numpy()
            yield arm, penalty, lambda i, b=b: x[i][:, :len(b)] @ b, diagnostics

    batch = CountBatch(torch, xs, ys, patients)
    adj = torch.as_tensor(np.concatenate([adjacency[i][:, :6] + offsets[j]
                                         for j, i in enumerate(train)]), device="cuda")
    off = batch.pack(log_base)
    padded = np.stack([np.r_[np.arange(a, b), np.full(batch.feature.shape[1] - b + a, len(full))]
                       for a, b in zip(offsets[:-1], offsets[1:])])
    padded = torch.as_tensor(padded, device="cuda")

    def predict(i, model, dims):
        with torch.no_grad():
            return model(torch.as_tensor(x[i][:, :dims], device="cuda"),
                         torch.as_tensor(adjacency[i][:, :6].copy(), device="cuda")).cpu().numpy()

    for suffix, dims in zip(VARIANTS, (16, 152)):
        arm = MIL + suffix
        for penalty in GRID[MIL] if choices is None else [choices[arm]]:
            model = attention_model(torch, dims, ng, seed)

            def mil_loss():
                z = model(full[:, :dims], adj)
                z = torch.cat((z, z.new_zeros((1, ng))))[padded]
                return batch.loss("fixed", off + z) + penalty * sum(p.square().mean() for p in model.parameters())

            diagnostics = minimize_count(torch, list(model.parameters()), mil_loss, 55)
            diagnostics["max_profile_relative_error"] = batch.profile_error
            yield arm, penalty, lambda i, model=model, dims=dims: predict(i, model, dims), diagnostics


def cgl_path(slides, train, y, torch, selected=None):
    """Solve the shared affine CGL normal equations over frozen CLS vectors."""
    x = standardize([s.embeddings for s in slides], train)
    weight = slide_weights([slides[i].patient for i in train])
    p = np.stack([x[i].mean(0) for i in train]).astype(np.float64)
    xmean = weight @ p
    p -= xmean
    yy = [np.concatenate([target(y[i], slides[i].library, scale) for scale in SCALES], axis=1)
          for i in train]
    means = np.stack([a.mean(0) for a in yy])
    ymean = weight @ means
    dx = np.concatenate([(x[i] - x[i].mean(0)) * np.sqrt(w / len(x[i]))
                         for w, i in zip(weight, train)])
    dy = np.concatenate([(a - a.mean(0)) * np.sqrt(w / len(a)) for a, w in zip(yy, weight)])
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device="cuda")
    dx, dy = t(dx), t(dy)
    between, within = t(p.T @ (p * weight[:, None])), dx.T @ dx
    pb, cb = t(p.T @ ((means - ymean) * weight[:, None])), dx.T @ dy
    eye = torch.eye(len(xmean), device="cuda")
    for pair in CGL_GRID if selected is None else sorted(set(selected)):
        mult, alpha = pair
        beta = torch.linalg.solve(between + mult * within + alpha * eye, pb + mult * cb).cpu().numpy()
        yield pair, lambda i, b=beta: (x[i] - xmean) @ b + ymean


def gene_crosswalk():
    with urlopen(HGNC, timeout=30) as response:
        payload = response.read()
    by_id = defaultdict(set)
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), delimiter="\t"):
        if row["ensembl_gene_id"]:
            by_id[row["ensembl_gene_id"]].add(row["symbol"])
    mapping = {gene: next(iter(symbols)) for gene, symbols in by_id.items() if len(symbols) == 1}
    return mapping, hashlib.sha256(payload).hexdigest()


def split_plan(slides, moments):
    patients = np.array([s.patient for s in slides])
    reference = read_json(ROOT / "results/stage2a_morphofield.json")["STNet"]
    arrangements = []
    fold_specs = []
    for fold, (a, b) in enumerate(grouped_folds(patients, 5, SEED), 1):
        inner = grouped_folds(a, 3, SEED + fold)
        convert = lambda keys: np.flatnonzero(np.isin(patients, keys))
        train, val = convert(a), convert(b)
        genes = moments.rank(train, "top250_mean")
        check = dict(train_patients=list(a), test_patients=list(b),
                     train_slides=[slides[i].name for i in train], test_slides=[slides[i].name for i in val],
                     inner_patient_folds=[[list(t), list(v)] for t, v in inner])
        receipt = reference["folds"][fold - 1]
        if any(receipt[k] != v for k, v in check.items()) or receipt["genes"]["top250_mean"] != genes.tolist():
            raise ValueError(f"Stage 2A contract mismatch on outer fold {fold}")
        fold_specs.append(dict(fold=fold, **check, genes=genes.tolist()))
        arrangements.extend([(train, val), *[(convert(t), convert(v)) for t, v in inner]])
    return arrangements, fold_specs, reference


def library_ratio(slides, y, train):
    w = slide_weights([slides[i].patient for i in train])
    return float((w @ [slides[i].library.mean() for i in train]) /
                 (w @ [y[i].sum(1, dtype=np.float64).mean() for i in train]))


def deviance_by_patient(slides, ids, y, mu):
    totals = defaultdict(lambda: np.zeros(2))
    for i in ids:
        selected = np.isfinite(y[i]).all(axis=0)
        truth = y[i][:, selected]
        d = poisson_cells(truth, slides[i].paired_rows(mu[i])[:, selected])
        totals[slides[i].patient] += [d.sum(), d.size]
    return {p: float(a / b) for p, (a, b) in totals.items()}


class Scores:
    def __init__(self):
        self.rows = defaultdict(list)
        self.secondary = defaultdict(list)
        self.oracle_gap = {}

    def add(self, name, slide, genes, y, mu, predicted_library, audit=None):
        mask = np.isfinite(y).all(0)
        yr, mr = y[:, mask], slide.paired_rows(mu)[:, mask]
        cells = poisson_cells(yr, mr)
        parts = {}
        for label, use in (("all", np.ones(len(yr), bool)), ("1-500", (slide.library >= 1) & (slide.library <= 500)),
                           (">3440", slide.library > 3440)):
            parts[label] = [float(cells[use].sum()), int(cells[use].size)]
        self.rows[name].append(dict(patient=slide.patient, slide=slide.name, parts=parts,
                                    genes=genes[mask].tolist(), gene_sum=cells.sum(0).tolist(),
                                    spots=len(yr), audit=audit))
        yp = slide.paired_rows(predicted_library)
        for scale in SCALES:
            p = target(mr, yp, scale)
            self.secondary[name, scale].append(record(slide, genes[mask], target(yr, slide.library, scale), p))

    def bound(self, slide, y, base):
        observed = np.isfinite(y).all(0)
        rows, cols = base.sum(1), base.sum(0)
        filled = np.nan_to_num(y).astype(np.float64)
        upper, lower = oracle(filled, rows, cols)
        missing_term = 2 * cols[~observed].sum()
        n = y[:, observed].size
        upper, lower = [(v * filled.size - missing_term) / n for v in (upper, lower)]
        proxy, error = ipf(filled + 1e-6, rows, cols)
        self.oracle_gap[slide.name] = dict(patient=slide.patient, upper=upper, lower=lower,
                                          cells=n, gap=upper-lower,
                                          proxy=float(poisson_cells(y[:, observed], proxy[:, observed]).mean()),
                                          proxy_marginal_error=error)

    def summarize(self):
        metrics = {}
        for arm, rr in self.rows.items():
            by_patient = {}
            for label in ("all", "1-500", ">3440"):
                totals = defaultdict(lambda: np.zeros(2))
                for r in rr:
                    totals[r["patient"]] += r["parts"][label]
                by_patient[label] = {p: float(a / b) for p, (a, b) in totals.items() if b}
            by_gene = defaultdict(lambda: np.zeros(2))
            for r in rr:
                for g, s in zip(r["genes"], r["gene_sum"]):
                    by_gene[g, r["patient"]] += [s, r["spots"]]
            gene_groups = defaultdict(list)
            for (g, _), (a, b) in by_gene.items():
                gene_groups[g].append(a / b)
            metrics[arm] = dict(
                patients=by_patient, deviance={k: float(np.mean(list(v.values()))) if v else None
                                               for k, v in by_patient.items()},
                gene_deviance={g: float(np.mean(v)) for g, v in gene_groups.items()},
                secondary={scale: aggregate(self.secondary[arm, scale]) for scale in SCALES},
                slides={r["slide"]: {k: v for k, v in r.items() if k not in ("genes", "gene_sum")} for r in rr})
        return metrics


def collect_score(scores, arm, slides, indices, y, genes, base, ratio, predict=None):
    for i in indices:
        m, diagnostics = (base[i], None) if predict is None else allocate(base[i], predict(i))
        scores.add(arm, slides[i], genes, y[i], m, base[i].sum(1) * ratio, diagnostics)


def cgl_truth(slides, i, y, genes, predict):
    present = np.isfinite(y[i]).all(0)
    matrices = np.split(slides[i].paired_rows(predict(i)), len(SCALES), axis=1)
    return [record(slides[i], genes[present], target(y[i][:, present], slides[i].library, scale),
                   m[:, present]) for scale, m in zip(SCALES, matrices)]


def tune(slides, adjacency, data, moments, features, torch, fisher, seed):
    linear_scores, cgl_scores = defaultdict(list), defaultdict(lambda: [[] for _ in SCALES])
    inner_audit = []
    for j, ((train, val), x) in enumerate(zip(data, features), 1):
        tick = perf_counter()
        genes = moments.rank(train, "top250_mean")
        y = count_maps(slides, genes)
        base, base_fit = positive_baseline(slides, adjacency, train, y, torch)
        audit = dict(genes=genes.tolist(), baseline=base_fit, arms={})
        for arm, penalty, predictor, diagnostics in fit_controls(slides, adjacency, train, x, y, base,
                                                                torch, fisher, seed+j):
            means = {i: allocate(base[i], predictor(i))[0] for i in val}
            p = deviance_by_patient(slides, val, y, means)
            linear_scores[arm, penalty].extend(p.values())
            audit["arms"].setdefault(arm, []).append(dict(choice=penalty, diagnostics=diagnostics, patients=p))
            print(f"    inner {j} {arm} {penalty}: {np.mean(list(p.values())):.6f} ({perf_counter()-tick:.0f}s)", flush=True)
        for choices, predict in cgl_path(slides, train, y, torch):
            for i in val:
                for rows, p in zip(cgl_scores[choices], cgl_truth(slides, i, y, genes, predict)):
                    rows.append(p)
        inner_audit.append(audit)
    choices = {arm: min((k for a, k in linear_scores if a == arm),
                        key=lambda k: (np.mean(linear_scores[arm, k]), k)) for arm, _ in linear_scores}
    cgl_validation = {k: [aggregate(rows)["total_mse"] for rows in cgl_scores[k]] for k in cgl_scores}
    selected = [min(cgl_validation, key=lambda c: (cgl_validation[c][j], c)) for j in range(len(SCALES))]
    return choices, selected, inner_audit, [{"choice": k, "mse": v} for k, v in cgl_validation.items()]


def external_counts(slides, indices, genes, crosswalk):
    from collections import Counter
    symbols = np.array([crosswalk.get(g, "") for g in genes])
    counts = Counter(symbols)
    result = {}
    for i in indices:
        s = slides[i]
        columns = {g: j for j, g in enumerate(s.genes)}
        mask = np.array([g in columns and counts[g] == 1 for g in symbols])
        y = np.full((len(s.library), len(symbols)), np.nan, np.float32)
        y[:, mask] = s.counts[:, [columns[g] for g in symbols[mask]]]
        result[i] = y
    return result, dict(zip(genes.tolist(), symbols.tolist()))


def headroom(score, baseline):
    results = {}
    for field in ("lower", "upper", "proxy"):
        pools = defaultdict(lambda: np.zeros(2))
        for r in score.oracle_gap.values():
            pools[r["patient"]] += [r[field] * r["cells"], r["cells"]]
        p = {k: float(u / n) for k, (u, n) in pools.items()}
        results[field] = dict(macro=float(np.mean(list(p.values()))), patients=p,
                              reduction=paired_gain(p, baseline))
    return dict(**results, slides=score.oracle_gap)


def compare(metrics):
    a = {k: v["patients"]["all"] for k, v in metrics.items()}
    strong = min((k for k in a if not k.startswith(COND)), key=lambda k: metrics[k]["deviance"]["all"])
    candidate = COND + VARIANTS[1]
    versus = {k: paired_gain(a[candidate], a[k]) for k in a if k != candidate}
    variance = {name: paired_gain(a[name + VARIANTS[1]], a[name + VARIANTS[0]]) for name in FAMILIES}
    genes = {k: metrics[k]["gene_deviance"] for k in metrics}
    gene_delta = {name: {g: genes[left][g] - genes[right][g] for g in genes[right]}
                  for name, left, right in [("candidate_vs_strongest", strong, candidate),
                      *[(n + "_covariance", n + VARIANTS[0], n + VARIANTS[1]) for n in FAMILIES]]}
    pass_gate = (versus[strong]["relative_percent"] >= 5 and versus[strong]["wins"] >= 15
                 and versus[strong]["ci95"][0] > 0 and versus[strong]["n"] == 23)
    return dict(candidate=candidate, strongest=strong, versus=versus, covariance=variance,
                gene_delta=gene_delta, advance=pass_gate)


def study(st, her, paths, torch):
    moment = GeneMoments(st)
    splits, fold_specs, reference = split_plan(st, moment)
    all_slides = st + her
    adjacency = [neighbors(s.xy, 18) for s in all_slides]
    external_indices = range(len(st), len(all_slides))
    features, morphology = token_features(all_slides, paths, [t for t, _ in splits], torch)
    print("Fold-safe token features ready", flush=True)
    crosswalk, hg_hash = gene_crosswalk()
    scores = Scores()
    transfer = {}
    cgl = {scale: [] for scale in SCALES}
    fisher = CudaFisher(torch)
    for f, receipt in enumerate(fold_specs):
        tick = perf_counter()
        print(f"Outer fold {f+1}/5", flush=True)
        offset = f * 4
        train, test = splits[offset]
        genes = moment.rank(train, "top250_mean")
        y = count_maps(st, genes)
        base, diagnosis = positive_baseline(all_slides, adjacency, train, y, torch)
        ratio = library_ratio(st, y, train)
        collect_score(scores, BASELINE, st, test, y, genes, base, ratio)
        for i in test:
            scores.bound(st[i], y[i], base[i])
        print(f"  Baseline and oracle ready ({perf_counter()-tick:.0f}s)", flush=True)
        choices, cgl_choices, inner, cgl_validation = tune(
            st, adjacency[:len(st)], splits[offset+1:offset+4], moment,
            [a[:len(st)] for a in features[offset+1:offset+4]], torch, fisher, 42+100*(f+1))
        yext, cross = external_counts(all_slides, external_indices, genes, crosswalk)
        ext = Scores()
        collect_score(ext, BASELINE, all_slides, external_indices, yext, genes, base, ratio)
        receipt.update(baseline=diagnosis, library_ratio=ratio, inner=inner, choice=choices,
                       cgl_choice=cgl_choices, cgl_validation=cgl_validation, fits={},
                       unobserved={st[i].name: genes[~np.isfinite(y[i]).all(0)].tolist() for i in test},
                       external_gene_map=cross, external_panel_sizes={all_slides[i].name:
                           int(np.isfinite(yext[i]).all(0).sum()) for i in external_indices})
        for arm, penalty, predict, info in fit_controls(all_slides, adjacency, train, features[offset], y,
                                                       base, torch, fisher, 42+100*(f+1), choices):
            collect_score(scores, arm, st, test, y, genes, base, ratio, predict)
            collect_score(ext, arm, all_slides, external_indices, yext, genes, base, ratio, predict)
            receipt["fits"][arm] = info
            print(f"  outer {f+1} {arm}: {perf_counter()-tick:.0f}s", flush=True)
        for choice, predict in cgl_path(st, train, y, torch, cgl_choices):
            for i in test:
                for j, score in enumerate(cgl_truth(st, i, y, genes, predict)):
                    if cgl_choices[j] == choice:
                        cgl[SCALES[j]].append(score)
        receipt["seconds"] = perf_counter() - tick
        transfer[str(f+1)] = ext.summarize()
        print(f"Outer fold {f+1} completed in {receipt['seconds']:.1f}s", flush=True)
    metrics = scores.summarize()
    comparison = compare(metrics)
    directional = {arm: {p: float(np.mean([r[arm]["patients"]["all"][p] for r in transfer.values()]))
                         for p in transfer["1"][arm]["patients"]["all"]} for arm in metrics}
    ext_comparison = {arm: paired_gain(directional[comparison["candidate"]], directional[arm])
                      for arm in metrics if arm != comparison["candidate"]}
    def reference_values(v):
        return {k: v[k] for k in (*MSE_KEYS, "within_pearson")}
    return dict(status="complete", folds=fold_specs, morphology=morphology, STNet=metrics,
                oracle=headroom(scores, metrics[BASELINE]["patients"]["all"]), compare=comparison,
                HER2ST=dict(crosswalk_source=HGNC, crosswalk_sha256=hg_hash, folds=transfer,
                            patient_deviance=directional, compare=ext_comparison),
                references={scale: dict(
                    CGL=reference_values(aggregate(cgl[scale])),
                    StrongDecoupledRidge=reference_values(
                        reference["metrics"][f"top250_mean/{scale}"]["StrongDecoupledRidge"]["all"]))
                    for scale in SCALES},
                cohort_audit={"STNet": audit_cohort(st), "HER2ST_A1_D1": audit_cohort(her)})


ASSUMPTIONS = {
    "Patients and panels": "Stage 2A STNet five donor folds at seed 42. Three inner donor folds at 42 + outer fold. Rank eligible genes by pooled native spot mean inside each training split. Score observed genes only, preserving every predicted marginal and spot. HER2ST A1–D1 is assessed by the five individually frozen STNet outer refits, averaging fold-specific scores per donor.",
    "Native targets": "No count smoothing, library offsets or transformations enter training labels. CPM diagnostics use the repository's 10,000-count convention. Truth uses observed native libraries after prediction. Prediction uses the H&E panel row total times a training patient-weighted native-to-panel mass ratio.",
    "Kaiko token support": "The frozen ViT-B/16 checkpoint uses 224×224 inputs and outputs 196 final-layer spatial tokens. Match each cohort's frozen crop convention and RGB 0.5/0.5 preprocessing. Use all patches with equal square-area weights. Cache per-crop FP16 activations without cohort-level fitted statistics.",
    "Feature preprocessing": "For each fit, learn orthonormal 16D PCA from four patch tokens per training crop sampled with replacement using independent slide seeds derived from 42 and the section ID. Covariance uses all 196 projected tokens. Use svec with √2 on off-diagonal elements and training spot mean and SD scaling. Covariance ablation differs by the 136 covariance features.",
    "Positive baseline": "Train-only 32D Kaiko CLS PCA. Log slide gene mean with 0.05 pseudocount, patient-weighted Ridge penalty 4, and multiplicative train-only mean calibration smoothed by 0.002. Within-slide exact column-profile Poisson with centered local, 6-NN and 18-NN means, L2 0.035. Normalize each predicted gene profile to mean one on query H&E.",
    "Oracle": "Reverse-KL minimization at fixed H&E marginals with a primal-dual interval ≤5e-7 count deviance per cell. Separately score the requested IPF of Y + 1e-6. One absent STNet gene contributes only its fixed column mass to the solver and that constant is removed before scoring.",
    "Reallocation": "Positive float64 IPF relative marginal tolerance 2e-11. No clipping. Exact row and column effects for the fixed-effect training objective are profiled to 4e-6 relative row residual. Absorb all-zero observed rows/columns at the boundary. Equal train patient mass for all count arms.",
    "Composite likelihood": "Use every undirected 6-NN union edge and one seeded randomized spanning gene path of 249 pairs on each edge. Outer path seed 42 + 100 × outer fold. Inner path adds the one-based inner fold. Fixed-margin cells have zero score and remain in the denominator. Sum the full Fisher support using centered adjacent PMF ratios.",
    "Tuning and optimization": f"Select each arm independently by pooled inner patient-macro native deviance and deterministic grid-order tie break. Grid {GRID}. Nuclear norm plus L2 by accelerated proximal gradient with backtracking. Poisson arms use full-map L-BFGS. Dynamic MIL uses a 48-unit residual network with a learned 6-neighbor attention head and the fixed-effect Poisson objective.",
    "External gene alignment": "Strict one-to-one HGNC-approved symbol matching from STNet Ensembl identifiers to exact HER2ST columns. Fit on STNet alone and transform every external H&E spot and all 250 genes before applying observed scoring masks. No HER2ST recalibration.",
    "References": "StrongDecoupledRidge is the audited Stage 2A OOF reference. Refit the CGL-Linear shared affine objective using frozen CLS and equal patient/slide weights. Select within-loss multipliers {2, 8} and L2 {0.1, 1, 10} per scale by nested patient-macro MSE. References retain their own output scales.",
    "Inference and gates": "Pool spot-gene deviance within donor, average donors equally, and use 10,000 paired donor bootstrap resamples at seed 1729. Use empirical strongest matched non-Paradigm arm as comparator. Advance requires ≥5% reduction, ≥15/23 wins and a positive 95% interval lower limit. The external check is directional.",
}


def write_report(result):
    def table(headers, lines):
        fmt = lambda x: f"{x:.8g}" if isinstance(x, float) else ("—" if x is None else str(x))
        return ["| " + " | ".join(map(fmt, r)) + " |" for r in (headers, ["---"] * len(headers), *lines)]

    def comparison_row(name, v):
        return [name, v["delta"], *v["ci95"], v["relative_percent"], f'{v["wins"]}/{v["n"]}']

    st, comparisons = result["STNet"], result["compare"]
    primary = ["Arm", "Native deviance", "1–500 UMI", ">3440 UMI", "CPM within r",
               "CPM total MSE", "CPM mean-bias MSE", "CPM within MSE", "Log raw within r"]
    pair = ["Contrast", "Native deviance reduction", "95% CI lower", "95% CI upper", "Reduction %", "Wins"]
    winner = comparisons["versus"][comparisons["strongest"]]
    a = result["cohort_audit"]["STNet"]
    morph = result["morphology"]
    bounds = result["oracle"]
    candidate, strongest = comparisons["candidate"], comparisons["strongest"]
    margins = np.max([s["audit"] for r in st.values() for s in r["slides"].values()
                      if s["audit"] is not None], axis=0)
    fit_residual = max(v["proximal_residual"] for f in result["folds"]
                       for k, v in f["fits"].items() if k.startswith(COND))
    baseline_gain = comparisons["versus"][BASELINE]
    positive_v = [k for k, v in comparisons["covariance"].items() if v["ci95"][0] > 0]
    negative_v = [k for k, v in comparisons["covariance"].items() if v["ci95"][1] < 0]
    uncertain_v = [k for k in comparisons["covariance"] if k not in (*positive_v, *negative_v)]
    external = {arm: float(np.mean(list(v.values()))) for arm, v in result["HER2ST"]["patient_deviance"].items()}
    external_best = min(external, key=external.get)
    transfer = result["HER2ST"]["compare"][strongest]
    out = ["# Paradigm I minimal discriminative pilot", "",
           f"Completed on {result['gpu']} in {result['seconds']:.1f} seconds.",
           f"STNet includes {len(a['patients'])} patients, {len(a['slides'])} slides and {a['spots']:,} RNA spots. "
           f"Native zero fraction is {a['zero_fraction']:.2%} and the median library range across donors is "
           f"{a['patient_median_library']['fold_range']:.2f}×.", "",
           f"**Decision: {'advance' if comparisons['advance'] else 'do not advance'}.** "
           f"{comparisons['candidate']} achieved {winner['relative_percent']:.4f}% deviance reduction "
           f"against {comparisons['strongest']} with {winner['wins']}/23 patient wins "
           f"and a 95% paired delta interval [{winner['ci95'][0]:.6f}, {winner['ci95'][1]:.6f}].",
           f"The 5% reduction gate {'passed' if winner['relative_percent'] >= 5 else 'failed'}, "
           f"the 15/23 gate {'passed' if winner['wins'] >= 15 else 'failed'}, and the positive CI gate "
           f"{'passed' if winner['ci95'][0] > 0 else 'failed'}.", "",
           f"The conditional arm improved on the positive baseline by {baseline_gain['relative_percent']:.4f}% "
           f"with {baseline_gain['wins']}/23 wins. That gain used "
           f"{100 * baseline_gain['relative_percent'] / bounds['upper']['reduction']['relative_percent']:.3f}% "
           f"of the certified same-marginal headroom. The conditional arm's deviance was "
           f"{st[candidate]['deviance']['1-500']:.6f} versus {st[strongest]['deviance']['1-500']:.6f} "
           "at 1–500 UMI and "
           f"{st[candidate]['deviance']['>3440']:.6f} versus {st[strongest]['deviance']['>3440']:.6f} above 3440 UMI.",
           f"Adding covariance reduced deviance with positive paired intervals for {', '.join(positive_v) or 'no arm'}. "
           f"The interval favored mean-only inputs for {', '.join(negative_v) or 'no arm'} and included zero for "
           f"{', '.join(uncertain_v) or 'no arm'}.", "",
           "## Same-marginal headroom", "",
           *table(["Quantity", "Macro deviance", "Recoverable %"], [
                   ["Positive baseline", st[BASELINE]["deviance"]["all"], 0.],
                   ["Certified optimum lower endpoint", bounds["lower"]["macro"], bounds["lower"]["reduction"]["relative_percent"]],
                   ["Certified optimum feasible endpoint", bounds["upper"]["macro"], bounds["upper"]["reduction"]["relative_percent"]],
                   ["IPF of Y + ε", bounds["proxy"]["macro"], bounds["proxy"]["reduction"]["relative_percent"]]]),
           "", f"Maximum slide certificate width {max(v['gap'] for v in bounds['slides'].values()):.4g}. "
           f"Maximum held-out scaling residual {margins[0]:.4g}. Maximum log cross-ratio residual {margins[1]:.4g}. "
           f"Maximum outer-fit Fisher proximal residual {fit_residual:.4g}, with a stopping target of 1.5e-4.",
           "", "## STNet arm metrics", "",
           *table(primary, [[name, *r["deviance"].values(), r["secondary"]["log1p_cpm"]["within_pearson"],
                             *[r["secondary"]["log1p_cpm"][k] for k in MSE_KEYS],
                             r["secondary"]["log1p_raw"]["within_pearson"]] for name, r in st.items()]),
           "", "## Paired patient comparisons", "",
           *table(pair, [comparison_row(k, v) for k, v in comparisons["versus"].items()]),
           "", "### Covariance-only feature increment", "",
           *table(pair, [comparison_row(k, v) for k, v in comparisons["covariance"].items()]),
           "", "### Per-gene deviance gains", "",
           *table(["Contrast", "Genes", "Positive", "P10", "Median", "P90"], [
               [k, len(v), sum(x > 0 for x in v.values()), *np.quantile(list(v.values()), [.1, .5, .9]).tolist()]
               for k, v in comparisons["gene_delta"].items()]),
           "", "## Real image covariance", "",
           f"First outer PCA basis minimum trace {min(r['trace']['min'] for r in morph.values()):.6f}. "
           f"Minimum covariance eigenvalue {min(r['min_eigenvalue'] for r in morph.values()):.6g}. "
           f"Minimum frozen CLS cosine {min(r['cls_min_cosine'] for r in morph.values()):.6f}. "
           "The matrix is the weighted Gram of centered patch tokens and is positive semidefinite. "
           "Its trace is the mean squared patch-token distance to the spot mean.",
           f"First outer PCA basis median across STNet slides of within-slide RGB variation–trace Spearman "
           f"ρ is {np.median([morph[s]['rgb_trace_spearman'] for s in a['slides']]):.4f}. "
           f"High RGB variance decile exceeds low decile median trace in "
           f"{sum(morph[s]['upper_rgb_decile_trace'] > morph[s]['lower_rgb_decile_trace'] for s in a['slides'])}/67 slides. "
           "The RGB measure is an image-level heterogeneity witness.", "",
           "## Strong non-count references", "",
           *table(["Scale", "Arm", "Total MSE", "Mean-bias MSE", "Within MSE", "Within r"],
                  [[scale, arm, *v.values()] for scale, refs in result["references"].items() for arm, v in refs.items()]),
           "", "## Frozen HER2ST A1–D1 directional check", "",
           f"{external_best} had the lowest external macro deviance ({external[external_best]:.6f}). "
           f"The conditional arm won {transfer['wins']}/4 against the strongest STNet comparator.",
           "", *table(["Arm", "4-donor macro deviance"], [[arm, v] for arm, v in external.items()]),
           "", *table(pair, [comparison_row(k, v) for k, v in result["HER2ST"]["compare"].items()]),
           "", "## Assumptions & Choices", "",
           *table(["Item", "Choice"], list(ASSUMPTIONS.items())), "",
           "[Component-guided loss](https://arxiv.org/abs/2609.32857) · "
           "[HGNC complete set documentation](https://www.genenames.org/download/archive/)", ""]
    result["assumptions"] = ASSUMPTIONS
    OUTPUT.with_suffix(".json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    OUTPUT.with_suffix(".md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    torch = import_cuda()
    torch.set_float32_matmul_precision("highest")
    inputs = load_inputs(torch)
    if not args.extract_only:
        result = study(*inputs, torch)
        result.update(seconds=perf_counter()-started, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
        write_report(result)
