"""Run the local HELIX B ∘ A lock-in experiments and real-data preflight."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from virtualst.data.loaders import distribution, read_json, read_tsv_counts, sha256
from virtualst.models import helix_ba_unified as ba
from virtualst.models.helix_b import (
    CoarseRidgeBaseline, coarse_targets, fit_amplitude, fixed_groups, negative_binomial,
)


SEED = 42
EXTERNAL = ("A1", "B1", "C1", "D1")
A_ARMS = ("DeepSpot_Style_SubSpot", "HELIX_A_v3_Dropout0",
          "HELIX_A_v3_Dropout02", "HELIX_A_IdentityMaps")
LINEAR = "P3_Linear_DoubleContrast"
FCGR = "FCGR3A+ Monocytes"
TARGET = "CD14+ Monocytes"
REGIONS = 24
STEPS = 600
SPOTS = 8
ASSUMPTIONS = {
    "Panels": "E5 rankings exclude all P3 sentinels before scoring eligible genes. Equal patient weight over complete coarse groups. E2 uses the cohort-fixed top 250 shared breast assay genes, ranked on all STNet, and A v3's stratified 200/50 split. E2 STNet OOF results are conditional on this cohort-wide panel choice.",
    "Morphology": "Seed-42 QR projection, token RMS 1, FP16 storage; full frozen CLS to a distinct learned 64d linear map per E5 arm. Absolute physical Fourier coordinates use 16 fixed random frequencies. The two Sheaf updates each use one edge hop, requiring a two-hop receptive field when tiled. Full-section max degree fixes the diffusion step across tiles.",
    "E5 objective": "10 epochs of coarse negative binomial with identical count-only supervision, AdamW lr .002, weight decay 1e-4, clip 5, cosine schedule, dispersion initialized at 5. One short inner patient holdout (20%, 6 epochs); No_2A uses inner spatial cross-fit across two disjoint sets of quadrants. Predicted parent totals provide the only calibration mass.",
    "E5 anchor fit": "Eight NMF components from positive training-coarse RNA fractions, with 1e-6 positivity floor; use original v2 orthogonal decoder with FP32 training and FP64 evaluation. All neural controls use the same 32d Fourier coordinates.",
    "E5 output": "Relative FP64 capture error uses max(1, abs(parent counts)). Uniform / tau=0 is reported per model with its predicted totals; the Ridge Uniform_Split is an additional matched-input ridge control. STNet confidence intervals use 10,000 paired patient bootstraps with seed 42.",
    "E2 objective": "30 epochs, A v3 frozen 64d token projection, cosine schedule and patient batches at lr .0015. A v3 training retains its original TTT, structural loss and open-gene transfer. DeepSpot uses CGL for seen genes and the same public prior through weight-space KRR for unseen genes. CV ensembles average aligned log-CPM predictions.",
    "E6 optimization": "All four neural arms see identical 24 x 4 x 8 batches for 600 cosine AdamW steps at lr .002, decay 1e-4, clip 5, three state members. Shared loss weights are absolute state 1, abundance invariance 2, state delta 1, clean-spectrum CE .25, and target share .5. A shared donor-balanced mixture bank includes real N=10/N=20 count mixtures and Dirichlet-multinomial augmentation. Factor assignments supply the training state, and finite-cell mixtures supervise share from realized RNA mass.",
    "E6 basis": "32 PCA directions or 12 generalized target-SNR directions in the FP64 nuisance kernel. SNR uses the target second moment and diagonal variance estimated from training target cells. Conditional exact decoder uses fast FP32 during fitting and FP64 for numerical audit. Raw and exponential controls use the same input spectra.",
    "E6 queries": "32 paired held-donor regions per condition. Standard and FCGR stress use real-cell endpoint pools combined by design-panel RNA share. Single-spot N=10 and N=20 sum integer counts of cells sampled with replacement and use realized target-stim RNA share as truth. State scoring uses the intersection of all arms' support and truth support, with denominator floor .025.",
    "Cascade": "Add paired, patient-balanced, whole-vector STNet OOF compositional residuals at scales .25, .5 and 1; use identical perturbations for every arm and across factorial conditions. Clip nonnegative and close on the same panel. Reconstructed pure-RNA mixture and H&E residual are measured on different tissues.",
}


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def legacy_protocol(script):
    # These entrypoints have import-time environment settings and no top-level fit.
    keys = ("CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    old = {key: os.environ.get(key) for key in keys}
    paths = sys.path[:]
    try:
        return runpy.run_path(str(ROOT / "scripts" / script))
    finally:
        sys.path[:] = paths
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass
class Section:
    name: str
    patient: str
    genes: tuple
    counts: np.ndarray
    xy: np.ndarray
    grid: np.ndarray
    cls: np.ndarray | None
    source: object = None
    hexagonal: bool = False
    crop: float = 224.
    diameter: float | None = None
    tokens: np.ndarray | None = None

    @property
    def unit(self):
        return self.name if self.hexagonal else self.patient

    def prepare_capture(self):
        self.groups = fixed_groups(self.grid, self.hexagonal)
        offsets = (np.arange(14) + .5) / 14 - .5
        self.offsets = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
        weight = np.ones(196)
        if self.diameter is not None:
            sub = ((np.arange(8) + .5) / 8 - .5) / 14
            delta = np.stack(np.meshgrid(sub, sub), -1).reshape(-1, 2)
            weight = (np.linalg.norm(self.offsets[:, None] + delta, axis=-1)
                      <= self.diameter / (2 * self.crop)).mean(1)
        self.quadrature = weight / weight.sum()


@dataclass(frozen=True)
class Fold:
    name: str
    train: tuple
    held: tuple

    def __post_init__(self):
        require(self.train and self.held and
                {s.unit for s in self.train}.isdisjoint(s.unit for s in self.held),
                f"{self.name}: leaked or empty split")


def breast_sources(manifest, a, b):
    st, her = a["load_cohort"](manifest)
    crosswalk, _ = b["breast_crosswalk"](manifest)
    datasets = manifest["datasets"]
    result = []
    for s in st + her:
        external = s.name in EXTERNAL
        embed = ROOT / datasets["HER2ST" if external else "STNet"]["kaiko_embeddings_dir"]
        with np.load(embed / f"{s.name}.npz", allow_pickle=False) as npz:
            grid = npz["grid_xy" if external else "grid_row_col"]
        if external:
            header, ids, matrix = read_tsv_counts(s.counts_path)
            mapping = {key: i for i, key in enumerate(s.spot_ids)}
            require(len(set(ids)) == len(ids) and set(ids) <= set(mapping), f"{s.name}: HER2ST barcode join")
            genes = tuple(crosswalk.get(g, f"HER2ST_SYMBOL:{g}") for g in header)
            counts = np.full((len(mapping), len(header)), -1, dtype=np.int32)
            counts[[mapping[k] for k in ids]] = matrix
        else:
            genes, counts = tuple(s.genes), s.counts
        require(len(set(genes)) == len(genes), f"{s.name}: ambiguous gene IDs")
        section = Section(s.name, s.patient, genes, counts, s.xy, grid,
                          s.embeddings.astype(np.float32), s)
        section.prepare_capture()
        result.append(section)
    return result[:-4], result[-4:]


def open_breast_tokens(sections, archives, widths, a, dry):
    axes = {width: (ba.sketch_axes() if width == 32 else a["projection64"]()) for width in widths}
    audit = {}
    for archive_path, cohort in zip(archives, (sections[:-4], sections[-4:]), strict=True):
        with ZipFile(archive_path) as archive:
            for s in cohort:
                prefix = s.name + "/"
                with archive.open(prefix + "identity.npy") as stream:
                    identity = json.loads(np.lib.format.read_array(stream, allow_pickle=False).item())
                require(identity["spots"] == s.source.spot_ids.tolist() and identity["xy"] == s.xy.tolist()
                        and identity["weight"] == s.source.weight, f"{s.name}: patch/CLS identity")
                s.crop = identity["crop"]
                with archive.open(prefix + "tokens.npy") as stream:
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1, 0), (2, 0)), f"{s.name}: NPY header version")
                    header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = header(stream)
                    require(shape == (len(s.xy), 196, 768) and not fortran and dtype == np.dtype("<f2"),
                            f"{s.name}: frozen token layout")
                    count = min(len(s.xy), 4) if dry else len(s.xy)
                    output = {w: np.empty((count, 196, w), dtype=np.float16) for w in widths}
                    for start in range(0, count, 32):
                        end = min(start + 32, count)
                        raw = np.frombuffer(stream.read((end - start) * 196 * 768 * 2), dtype=dtype)
                        require(raw.size == (end - start) * 196 * 768, f"{s.name}: truncated tokens")
                        raw = raw.reshape(-1, 196, 768)
                        for width, basis in axes.items():
                            if width == 32:
                                output[width][start:end] = ba.sketch_tokens(raw, basis)
                            else:
                                output[width][start:end] = raw.astype("f") @ basis
                    if dry:
                        audit[s.name] = {"shapes": {str(w): list(x.shape) for w, x in output.items()},
                                         "cls_shape": list(s.cls.shape)}
                        if 32 in output:
                            audit[s.name]["max_RMS_error"] = float(
                                np.max(np.abs(np.sqrt((output[32].astype("f") ** 2).mean(-1)) - 1)))
                    else:
                        require(not stream.read(1), f"{s.name}: trailing token bytes")
                        s.tokens = output.get(32)
                        s.tokens64 = output.get(64)
    return audit


def load_no2a(manifest, b, device, dry):
    import h5py
    spec = manifest["datasets"].get("No_2A", {})
    if spec:
        files = {key: ROOT / spec[key] for key in b["LUAD_FILES"]}
        for key, path in files.items():
            require(sha256(path) == b["LUAD_FILES"][key][1], f"No_2A {key}: checksum")
    else:
        # Live v2 lists checksums for the four raw files absent from DATA_MANIFEST.
        files, audit = b["no2a_paths"]()
        require(files, f"No_2A raw inputs: {audit}")
    with h5py.File(files["matrix"], "r") as handle:
        matrix = handle["matrix"]
        shape = tuple(matrix["shape"][:])
        features = matrix["features"]
        genes = features["id"].asstr()[:]
        barcodes = matrix["barcodes"].asstr()[:].tolist()
        valid = features["feature_type"].asstr()[:] == "Gene Expression"
        data = matrix["data"][:]
        require(np.issubdtype(data.dtype, np.integer) and (data >= 0).all(), "No_2A integer counts")
        col_index = matrix["indices"][:]
        ptr = matrix["indptr"][:]
        require(shape == (17943, 2575) and len(ptr) == len(barcodes) + 1
                and ptr[-1] == len(data) == len(col_index), "No_2A sparse count layout")
    multiplicity = Counter(genes[valid])
    cols = np.flatnonzero(valid & np.array([multiplicity[g] == 1 for g in genes]))
    dense = np.zeros((len(barcodes), len(cols)), dtype=np.int32)
    reindex = np.full(len(genes), -1)
    reindex[cols] = np.arange(len(cols))
    col = reindex[col_index]
    row = np.repeat(np.arange(len(barcodes)), np.diff(ptr))
    keep = col >= 0
    np.add.at(dense, (row[keep], col[keep]), data[keep])
    with files["coordinates"].open(encoding="utf-8", newline="") as handle:
        lookup = {r[0]: [int(v) for v in r[1:]] for r in csv.reader(handle)}
    aligned = np.asarray([lookup[key] for key in barcodes])
    require((aligned[:, 0] == 1).all() and len(set(barcodes)) == len(barcodes), "No_2A barcode join")
    scales = read_json(files["scale"])
    diameter = scales["spot_diameter_fullres"] * scales["tissue_hires_scalef"]
    xy = aligned[:, [4, 3]] * scales["tissue_hires_scalef"]
    crop = round(2 * diameter)
    tokens, cls = (None, None) if dry else encode_no2a(manifest, files["image"], xy, crop, device)
    code = (xy[:, 0] >= np.median(xy[:, 0])) + 2 * (xy[:, 1] >= np.median(xy[:, 1]))
    output = []
    for q in range(4):
        rows = np.flatnonzero(q == code)
        s = Section(f"No_2A_Q{q+1}", "No_2A", tuple(genes[cols]), dense[rows],
                    xy[rows], aligned[rows, 1:3], None if dry else cls[rows],
                    hexagonal=True, crop=crop, diameter=diameter, tokens=None if dry else tokens[rows])
        s.prepare_capture()
        output.append(s)
    return output


def encode_no2a(manifest, image, xy, crop, device):
    from PIL import Image

    torch = ba.torch
    sys.path.insert(0, str(ROOT / "data/runtime/b13_pkgs"))
    try:
        import timm
    finally:
        sys.path.pop(0)
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    path = ROOT / manifest["encoders"]["kaiko_vitb16"]["weights"]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    axes = torch.as_tensor(ba.sketch_axes(), device=device)
    compact, cls = [], []
    with Image.open(image) as opened, torch.inference_mode():
        im = opened.convert("RGB")
        for start in range(0, len(xy), 24):
            crops = []
            for x, y in xy[start:start + 24]:
                left, top = round(x) - crop // 2, round(y) - crop // 2
                right, bottom = left + crop, top + crop
                patch = np.asarray(im.crop((max(0, left), max(0, top), min(im.width, right), min(im.height, bottom))))
                pad = ((max(0, -top), max(0, bottom - im.height)),
                       (max(0, -left), max(0, right - im.width)), (0, 0))
                patch = Image.fromarray(np.pad(patch, pad, mode="edge"))
                crops.append(np.asarray(patch.resize((224, 224), Image.Resampling.BICUBIC)))
            rgb = torch.as_tensor(np.stack(crops), device=device).permute(0, 3, 1, 2).to(dtype)
            frozen = model.forward_features(rgb.div_(127.5).sub_(1)).float()
            require(tuple(frozen.shape[1:]) == (197, 768), "No_2A frozen ViT layout")
            z = frozen[:, 1:] @ axes
            compact.append((z / z.square().mean(-1, keepdim=True).sqrt()).half().cpu().numpy())
            cls.append(frozen[:, 0].cpu().numpy())
    return np.concatenate(compact), np.concatenate(cls)


def outer_folds(st, ext):
    ids = np.asarray(sorted({s.patient for s in st}))
    splits = np.array_split(np.random.default_rng(SEED).permutation(ids), 5)
    folds = [Fold(f"STNet_{i}", tuple(s for s in st if s.patient not in held),
                  tuple(s for s in st if s.patient in held)) for i, held in enumerate(splits, 1)]
    return folds + [Fold("HER2ST_A1_D1", tuple(st), tuple(ext))]


def inner_folds(fold):
    units = sorted({s.unit for s in fold.train})
    rng = np.random.default_rng(SEED)
    ordered = rng.permutation(units)
    if fold.train[0].hexagonal:
        sets = np.array_split(ordered, 2)
    else:
        sets = [ordered[:max(1, round(len(units) * .2))]]
    return [Fold(f"{fold.name}_cal{i}", tuple(s for s in fold.train if s.unit not in val),
                 tuple(s for s in fold.train if s.unit in val)) for i, val in enumerate(sets, 1)]


def panel_columns(section, genes):
    lookup = {g: i for i, g in enumerate(section.genes)}
    return np.asarray([lookup[g] for g in genes])


def ranked_panel(training, eligible, sentinels, cache, limit=250):
    columns = sorted(set.intersection(eligible - sentinels, *(set(s.genes) for s in training)))
    sums, sizes = defaultdict(float), Counter()
    for section in training:
        key = section.name, tuple(columns)
        if key not in cache:
            idx = panel_columns(section, columns)
            cache[key] = np.concatenate([
                coarse_targets(section.counts, section.groups, batch).sum(0, dtype=np.float64)
                for batch in np.array_split(idx, 24)
            ])
        sums[section.patient] += cache[key]
        sizes[section.patient] += section.groups.size
    means = np.mean([sums[k] / sizes[k] for k in sorted(sums)], axis=0)
    return ba.sentinel_free_rank(columns, means, eligible, sentinels, limit)


def panel_diagnostics(section, genes):
    y = section.counts[:, panel_columns(section, genes)]
    y = y[(y >= 0).all(1)]
    return dict(shape=list(y.shape), zero_fraction=float(np.mean(y == 0)),
                library=distribution(y.sum(1)), max_count=int(y.max()), unpaired=len(section.xy) - len(y))


def e5_geometry(section, a):
    offsets = ((0, 2), (1, 1), (1, -1)) if section.hexagonal else ((0, 1), (1, 0))
    lookup = {tuple(g): i for i, g in enumerate(section.grid)}
    adjacency = [[] for _ in section.grid]
    pairs = []
    for i, (r, c) in enumerate(section.grid):
        for dr, dc in offsets:
            j = lookup.get((r + dr, c + dc))
            if j is not None:
                adjacency[i].append(j)
                adjacency[j].append(i)
                pairs.append((i, j))
    edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    i, j = edges
    delta = section.xy[j] - section.xy[i]
    length = np.linalg.norm(delta, axis=1)
    spacing = np.median(length) if len(length) else section.crop
    require(spacing > 0 and (length > 0).all(), f"{section.name}: duplicated physical coordinates")
    left, right = a["strips"](section.tokens, edges, delta / length[:, None])
    norm = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cosine = (left * right).sum(-1) / np.maximum(norm, 1e-12)
    jump = (1 - np.clip(cosine, -1, 1)).mean(1)
    freq = np.random.default_rng(SEED).normal(size=(32, 16)).astype("f") / 8
    summary = []
    for chunk in np.array_split(section.tokens, max(1, math.ceil(len(section.tokens) / 64))):
        phase = chunk.astype("f") @ freq
        summary.append(np.column_stack((np.cos(phase).mean(1), np.sin(phase).mean(1))))
    z = np.concatenate(summary)
    mmd = 2 * ((z[i] - z[j]) ** 2).mean(1)
    distance = (length / spacing).astype("f")
    padded = [np.pad(v, ((0, 0), (0, 0), (0, 32))) for v in (left, right)]
    section.edges = edges
    section.adjacency = adjacency
    section.edge_data = (*padded, jump, mmd, distance)
    section.max_degree = max(map(len, adjacency))
    frequencies = np.random.default_rng(SEED).normal(size=(2, 16)).astype("f")
    xy = (section.xy[:, None] - np.median(section.xy, axis=0) + section.offsets * section.crop) / spacing
    phase = (xy.astype("f") @ frequencies) * (2 * np.pi)
    section.fourier = np.concatenate((np.sin(phase), np.cos(phase)), axis=-1).astype("f")


def e5_tile(model, section, selected, device):
    from virtualst.models.helix_a import TissueGraph

    torch = ba.torch
    kept = selected
    graph = None
    if model.contextual:
        core = set(selected.tolist())
        halo = core.copy()
        for _ in range(2):
            halo.update({j for i in halo for j in section.adjacency[i]})
        kept = np.r_[selected, sorted(halo - core)].astype(np.int64)
        local = np.full(len(section.xy), -1)
        local[kept] = np.arange(len(kept))
        edges = local[section.edges]
        valid = (edges >= 0).all(0)
        graph = TissueGraph(torch.as_tensor(edges[:, valid], device=device),
                            *(torch.as_tensor(x[valid], device=device) for x in section.edge_data),
                            torch.zeros(len(kept), device=device), section.max_degree)
    return (torch.as_tensor(section.tokens[kept], device=device),
            torch.as_tensor(section.cls[kept], device=device),
            torch.as_tensor(section.fourier[selected], device=device), graph, len(selected))


def fit_e5(arm, rows, scale, prototypes, epochs, batch, device):
    torch = ba.torch
    torch.manual_seed(SEED)
    model = ba.SpatialRateField(arm, scale, prototypes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(SEED)
    sizes = Counter()
    for section, groups, _ in rows:
        sizes[section.patient] += len(groups)
    schedule = [(s, group[start:start+batch], counts[start:start+batch])
                for s, group, counts in rows for start in range(0, len(group), batch)]
    for _ in range(epochs):
        for i in rng.permutation(len(schedule)):
            section, groups, observed = schedule[i]
            opt.zero_grad(set_to_none=True)
            tile = e5_tile(model, section, groups.ravel(), device)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                rates = model(*tile)
            native = ba.capture_counts(rates, rates.new_tensor(section.quadrature))
            aggregate = native.reshape(*groups.shape, -1).sum(1)
            y = torch.as_tensor(observed, device=device, dtype=torch.float32)
            phi = model.log_phi.clamp(-4, 8).exp()
            weight = len(groups) * sum(sizes.values()) / (batch * len(sizes) * sizes[section.patient])
            (weight * negative_binomial(y, aggregate, phi)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        decay.step()
    return model.eval()


def e5_training(sections, panel, protocol):
    rows = [(s, s.groups, coarse_targets(s.counts, s.groups, panel_columns(s, panel)))
            for s in sections if len(s.groups)]
    labels = np.concatenate([r[2] for r in rows])
    patients = Counter()
    for s, groups, _ in rows:
        patients[s.patient] += len(groups)
    weight = np.concatenate([np.full(len(g), 1 / patients[s.patient]) for s, g, _ in rows])
    scale = (np.average(labels, axis=0, weights=weight) / rows[0][1].shape[1]).clip(1e-3)
    return rows, labels, weight, scale, protocol["reference_dictionary"](labels, SEED)


def predict_e5(model, section, groups, batch, device, taus=None):
    """Same native prediction path for calibration, raw scoring, and token-field reallocation."""
    torch = ba.torch
    result = defaultdict(list)
    errors = defaultdict(float)
    with torch.inference_mode():
        for start in range(0, len(groups), batch):
            part = groups[start:start+batch]
            rates = model(*e5_tile(model, section, part.ravel(), device)).cpu().numpy()
            if taus is None:
                result["coarse"].append(ba.capture_counts(rates, section.quadrature)
                                        .reshape(*part.shape, -1).sum(1))
                continue
            for label, tau in taus.items():
                _, native, error = ba.calibrate_rates(rates, section.quadrature, part.shape[1], tau)
                result[label].append(native)
                errors[label] = max(errors[label], error)
    return {key: np.concatenate(value) for key, value in result.items()}, dict(errors)


def fit_crossfit(arm, fold, inner, panel, batch, device, protocol):
    estimates, areas, truth = [], [], []
    for split, training in inner:
        require({s.unit for s in split.train + split.held} <= {s.unit for s in fold.train},
                f"{split.name}: calibration crossed the outer training boundary")
        rows, _, _, scale, (prototypes, _) = training
        model = fit_e5(arm, rows, scale, prototypes, 6, batch, device)
        for s in split.held:
            parents = protocol["super_coarse_groups"](s, s.groups)
            if not len(parents):
                continue
            groups = s.groups[parents.ravel()]
            pred, _ = predict_e5(model, s, groups, batch, device)
            estimates.append(pred["coarse"].reshape(*parents.shape, -1))
            areas.append(np.full(parents.shape, groups.shape[1] * s.quadrature.sum()))
            observed = coarse_targets(s.counts, groups, panel_columns(s, panel))
            truth.append(observed.reshape(*parents.shape, -1))
        del model
    require(estimates, f"{fold.name}: no disjoint calibration parents")
    tau, loss = fit_amplitude(*map(np.concatenate, (estimates, areas, truth)))
    return dict(tau=tau, centered_log1p_mse=loss, parents=sum(map(len, estimates)))


def predict_section_e5(model, section, batch, device, tau):
    groups = section.groups
    single = np.setdiff1d(np.arange(len(section.xy)), groups.ravel())[:, None]
    result, audit = {}, {}
    for part in (groups, single):
        values, errors = predict_e5(model, section, part, batch, device,
                                    {"raw": 1., "calibrated": tau, "tau0_uniform": 0.})
        for variant, y in values.items():
            if variant not in result:
                result[variant] = np.empty((len(section.xy), y.shape[1]), dtype=np.float64)
                audit[variant] = 0.
            result[variant][part.ravel()] = y
            audit[variant] = max(audit[variant], errors[variant])
    return result, audit


def paired_e5(aggregate):
    rng = np.random.default_rng(SEED)
    by_patient = aggregate["by_unit"]
    require(len(by_patient) == 23, "STNet paired bootstrap needs 23 held patients")
    out = {}
    for candidate in ba.E5_NEURAL[2:]:
        for baseline in ba.E5_NEURAL[:2]:
            for metric in ("within_pcc", "within_rmse"):
                differences = []
                for patient, models in sorted(by_patient.items()):
                    left = models[candidate + "/calibrated"][metric]
                    right = models[baseline + "/calibrated"][metric]
                    if left is not None and right is not None:
                        differences.append((patient, left - right))
                delta = np.asarray([d for _, d in differences])
                boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1) if len(delta) else None
                out[f"{candidate} vs {baseline} / {metric}"] = dict(
                    n_patients=len(delta), delta_by_patient=dict(differences),
                    mean_delta=float(delta.mean()) if len(delta) else None,
                    ci95=np.quantile(boot, [.025, .975]).tolist() if boot is not None else None)
    return out


def run_e5(plans, panels, args, device, b):
    residuals, outputs = defaultdict(dict), []
    for fold in plans:
        if args.test == "3" and not fold.name.startswith("STNet"):
            continue
        print(f"E5 {fold.name}", flush=True)
        panel = panels[fold.name]
        rows, labels, weight, scale, (prototypes, dictionary) = e5_training(fold.train, panel, b)
        inner = [(split, e5_training(split.train, panel, b)) for split in inner_folds(fold)]
        programs = b["spectral_programs"](labels, rows[0][1].shape[1])
        predictions = defaultdict(dict)
        calibrations = {}
        if args.test != "3":
            # Uniform Ridge uses the same compact tokens and the full CLS.
            morph = {s.name: np.column_stack((s.tokens.mean(1, dtype=np.float32), s.cls))
                     for s in fold.train + fold.held}
            design = np.concatenate([morph[s.name][g] for s, g, _ in rows])
            uniform = CoarseRidgeBaseline(True).fit(design, labels, weight)
            for s in fold.held:
                native = uniform.predict(morph[s.name], s.groups)
                predictions[s.name]["Uniform_Split"] = (native, 0.)
        arms = ba.E5_NEURAL if args.test != "3" else (ba.E5_NEURAL[2],)
        for arm in arms:
            print(f"  {arm}", flush=True)
            cal = fit_crossfit(arm, fold, inner, panel, args.batch_groups, device, b)
            calibrations[arm] = cal
            model = fit_e5(arm, rows, scale, prototypes, args.e5_epochs, args.batch_groups, device)
            for s in fold.held:
                values, audits = predict_section_e5(model, s, args.batch_groups, device, cal["tau"])
                predictions[s.name].update({f"{arm}/{k}": (v, audits[k]) for k, v in values.items()})
            del model
        held = []
        for s in fold.held:
            truth = s.counts[:, panel_columns(s, panel)]
            by_arm = predictions[s.name]
            if fold.name.startswith("STNet"):
                prediction = by_arm[f"{ba.E5_NEURAL[2]}/calibrated"][0]
                valid = (truth >= 0).all(1) & (truth.sum(1) > 0) & (prediction.sum(1) > 0)
                residuals[fold.name][s.name] = (s.patient, prediction[valid], truth[valid])
            held.append(dict(section=s.name, patient=s.patient, assay=panel_diagnostics(s, panel),
                             models={k: b["score_spatial"](v, truth, s.groups, programs, panel, error)
                                     for k, (v, error) in by_arm.items()}))
        outputs.append(dict(name=fold.name, panel=panel, train_patients=sorted({s.unit for s in fold.train}),
                            calibration=calibrations, dictionary=dictionary,
                            inner=[dict(name=p.name, train=sorted({s.unit for s in p.train}),
                                        validation=sorted({s.unit for s in p.held})) for p, _ in inner],
                            training_coarse=dict(shape=list(labels.shape), zero_fraction=float((labels == 0).mean()),
                                                 library=distribution(labels.sum(1)), max_count=int(labels.max())),
                            held=held))
    report = {"folds": outputs}
    if args.test != "3":
        for key, name, unit in (("STNet", "STNet", "patient"), ("HER2ST", "HER2ST", "section"),
                                ("No_2A", "No_2A", "section")):
            relevant = [f for f in outputs if f["name"].startswith(name)]
            if relevant:
                report[key] = b["macro_e5"](relevant, unit)
        report["STNet"]["paired_bootstrap"] = paired_e5(report["STNet"])
    return report, dict(residuals)


def panel_e2(st, external):
    common = set.intersection(*(set(s.genes) for s in st + external))
    genes = sorted(common)
    totals = np.zeros(len(genes), np.int64)
    for s in st:
        lookup = {g: i for i, g in enumerate(s.genes)}
        columns = np.array([lookup[g] for g in genes])
        for part in np.array_split(np.arange(len(genes)), 16):
            totals[part] += s.counts[:, columns[part]].sum(0, dtype=np.int64)
    native_panel = [genes[i] for i in np.argsort(-totals, kind="stable")[:250]]
    require(len(native_panel) == 250, "E2 fixed panel has fewer than 250 shared genes")
    return native_panel


def a_predict_deepspot(runner, model, queries, prior):
    from virtualst.models.helix_a import OpenGeneTransfer, neighbor_mean

    torch = runner.torch
    output = {}
    with torch.inference_mode(), runner.autocast():
        heads = [member[-1] for member in model.members]
        weights = [torch.cat((h.local.weight, h.level.weight, h.level.bias[:, None]), 1) for h in heads]
        krr = OpenGeneTransfer(mode="krr", prior_dim=prior.shape[1], weight_dim=129).to(runner.device)
        stacked = torch.cat(weights, dim=1)
        unseen = krr(prior[200:], prior[:200], stacked).split(129, 1)
        for s in queries:
            tokens, cls, graph = runner.inputs(s.name)
            h = torch.cat((model._pool(tokens), model.cls(cls)), dim=-1)
            spatial = torch.cat((h, neighbor_mean(h, *graph.directed())), dim=-1)
            seen, transferred = [], []
            for member, w in zip(model.members, unseen):
                feature = member[:-1](spatial)
                seen.append(member[-1](feature).float())
                local, level, bias = w.split((64, 64, 1), 1)
                with torch.autocast(runner.device.type, enabled=False):
                    p = feature.float()
                    transferred.append((p - p.mean(0)) @ local.T + p.mean(0) @ level.T + bias[:, 0])
            y = torch.cat((torch.stack(seen).mean(0), torch.stack(transferred).mean(0)), dim=1)
            output[s.name] = y.cpu().numpy()
    return output


def e2_assay(s, genes, depth, seed, a, training=False):
    y = s.counts[:, panel_columns(s, genes)]
    paired = np.flatnonzero((y >= 0).all(1))
    require(len(paired), f"{s.name}: no scored native counts")
    return a["prepare_assay"](y[paired].astype(np.int64), np.ones(len(genes), dtype=bool),
                             paired, depth, seed, estimate_native=training)[0]


def run_e2(plans, fixed_panel, a, folder, args, device):
    from virtualst.models import helix_a

    st, ext = plans[-1].train, plans[-1].held
    public_rows, coverage, public_audit = a["external_priors"](a["public_metadata"](folder), fixed_panel)
    seen, unseen = a["split_genes"](fixed_panel, coverage)
    panel = seen + unseen
    public = np.stack([public_rows[g] for g in panel])
    covered = np.asarray([coverage[g] for g in panel])
    histology = {s.name: (s.tokens64, a["tissue_geometry"](s.tokens64, s.xy), s.cls) for s in st + ext}
    options = SimpleNamespace(lr=.0015, epochs=args.e2_epochs, second_order=False, scrna_only=False)
    results, external_cv, fits = defaultdict(list), defaultdict(list), []

    def score(s, name, p, depth, axes, section, seed):
        assay = e2_assay(s, panel, depth, a["stable_hash"](seed, "score", s.name), a)
        metrics, genes = a["score_prediction"](p, assay, histology[s.name][1], axes, covered, panel)
        results[section].append(dict(section=s.name, patient=s.patient, arm=name, metrics=metrics, per_gene=genes))

    for fold in plans:
        print(f"E2 {fold.name}", flush=True)
        fit = [s.source for s in fold.train]
        depth = a["patient_mean"]([np.median(s.counts[:, panel_columns(s, seen)].sum(1)) for s in fold.train],
                                  [s.patient for s in fold.train])
        depth = float(depth)
        seed = a["stable_hash"](SEED, fold.name) % (2 ** 32 - 1)
        assays = {s.name: e2_assay(s, seen, depth, a["stable_hash"](seed, "fit", s.name), a, training=True)
                  for s in fold.train}
        axes, program_valid = a["training_programs"](fit, assays)
        if fold.name.startswith("HER2ST"):
            score_axes, score_depth = axes, depth
        diagnosis = {}
        for arm in A_ARMS:
            print(f"  {arm}", flush=True)
            modules = SimpleNamespace(**vars(helix_a))
            modules.HELIX_A = lambda prior_dim, **kw: ba.LockInHELIXA(
                prior_dim, dropout=0. if arm == A_ARMS[1] else .2, identity_maps=arm == A_ARMS[3], **kw)
            runner = a["DeepShowdown"](ba.torch, modules, histology, options, device)
            model, _, audit = runner.fit(arm, fit, assays, public, None, axes, program_valid, seed)
            query = list(fold.held) + ([] if fold.name.startswith("HER2ST") else list(ext))
            if arm == A_ARMS[0]:
                p = a_predict_deepspot(runner, model.eval(), query, runner.tensor(public))
            else:
                p = runner.predict(model, arm, [s.source for s in query], public, seed)[0][arm]
            diagnosis[arm] = audit
            for s in fold.held:
                key = "HER2ST" if s.name in EXTERNAL else "STNet_OOF"
                label = arm + ("/all_STNet_refit" if key == "HER2ST" else "")
                score(s, label, p[s.name], depth, axes, key, SEED if key == "HER2ST" else seed)
            if fold.name.startswith("STNet"):
                external_cv[arm].append({s.name: p[s.name] for s in ext})
            del model
        fits.append(dict(name=fold.name, train=sorted({s.patient for s in fold.train}),
                         held=[s.name for s in fold.held], depth=depth, arms=diagnosis))
    for arm in A_ARMS:
        require(len(external_cv[arm]) == 5, f"{arm}: need five aligned fold checkpoints")
        for s in ext:
            p = np.mean([fold[s.name] for fold in external_cv[arm]], axis=0, dtype=np.float64)
            score(s, arm + "/CV5_ensemble", p, score_depth, score_axes, "HER2ST", SEED)
    summary = {}
    for key, rows in results.items():
        units = defaultdict(lambda: defaultdict(list))
        for row in rows:
            label = row["section"] if key == "HER2ST" else row["patient"]
            units[label][row["arm"]].append(row["metrics"])
        metrics = ("E1_pcc", "E1_program_feve", "E1_mse", "E2_edge_r",
                   "E2_beta_cal", "E4_mantel_r", "E3_unseen_pcc", "E3_unseen_feve")

        def avg(items):
            return {m: (float(np.mean(v)) if
                        (v := [r[m] for r in items if r.get(m) is not None and np.isfinite(r[m])]) else None)
                    for m in metrics}

        per_patient = {unit: {arm: avg(values) for arm, values in arms.items()} for unit, arms in units.items()}
        summary[key] = dict(per_patient=per_patient,
                            macro={arm: avg([x[arm] for x in per_patient.values()])
                                   for arm in next(iter(per_patient.values()))})
    return dict(panel=panel, seen=len(seen), unseen=len(unseen), reference=public_audit,
                fits=fits, sections=dict(results), **summary)


@dataclass(frozen=True)
class Molecular:
    genes: tuple
    symbols: dict
    sentinels: tuple
    ifn: tuple
    donors: tuple
    lineages: tuple
    groups: tuple
    cells: np.ndarray
    audit: dict

    def columns(self, genes):
        index = {gene: i for i, gene in enumerate(self.genes)}
        return np.asarray([index[g] for g in genes])

    def pooled(self, columns):
        return np.array([[[self.cells[idx][:, columns].sum(0) for idx in kind] for kind in individual]
                         for individual in self.groups])


def molecular_gene_map(folder):
    path = folder / "GSE96583_batch2.genes.tsv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        pairs = list(csv.reader(handle, delimiter="\t"))
    p3 = ROOT / "scripts/08_pilot_p3_double_contrast.py"
    # Read the two literal gene programs without importing the P3 SciPy entrypoint.
    import ast
    lists = {}
    for node in ast.parse(p3.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("IFN", "PBMC_CONTROLS"):
                lists[key] = ast.literal_eval(node.value.func.value).split()
    ifn_symbols = lists["IFN"]
    validation = ifn_symbols + lists["PBMC_CONTROLS"]
    selected = []
    for symbol in validation:
        matches = [g for g, s in pairs if s == symbol]
        require(len(matches) == 1, f"Ambiguous sentinel crosswalk for {symbol}")
        selected.extend(matches)
    require(len(dict(pairs)) == len(pairs), "Molecular Ensembl IDs are not unique")
    return pairs, tuple(selected), tuple(selected[:len(ifn_symbols)])


def read_molecular(folder, gene_map, sentinels, ifn, selected):
    """Stream verified integer matrices onto the union of the small ordered panels."""
    checksums = {}
    for receipt in ("matrix_acquisition.json", "metadata_acquisition.json"):
        for record in read_json(folder / receipt)["records"]:
            path = folder / record["file"]
            checksums[path.name] = sha256(path)
            require(path.stat().st_size == record["bytes"] and checksums[path.name] == record["sha256"],
                    f"GSE96583 checksum: {path.name}")
    with gzip.open(folder / "GSE96583_batch2.total.tsne.df.tsv.gz", "rt", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        require(next(reader) == ["tsne1", "tsne2", "ind", "stim", "cluster", "cell", "multiplets"],
                "GSE96583 annotation header")
        metadata = np.asarray(list(reader))
    with (folder / "declared_stim_barcode_map.tsv").open(encoding="utf-8", newline="") as handle:
        barcode_map = list(csv.DictReader(handle, delimiter="\t"))
    require(sha256(folder / "declared_stim_barcode_map.tsv") ==
            read_json(folder / "annotation_identity.json")["map_sha256"], "Stim barcode map checksum")
    genes = tuple(sorted(set(selected) | set(sentinels)))
    columns = {g: i for i, g in enumerate(genes)}
    full_index = np.array([columns.get(gene, -1) for gene, _ in gene_map])
    require(len(genes) == int((full_index >= 0).sum()), "Requested molecular gene absent")
    valid = (metadata[:, 7] == "singlet") & (metadata[:, 6] != "NA")
    compressed = np.full(len(valid), -1, dtype=int)
    compressed[valid] = np.arange(valid.sum())
    counts = np.zeros((valid.sum(), len(genes)), dtype=np.int32)
    library = np.zeros(len(valid), dtype=np.int64)
    offset = 0
    native_nnz = 0
    for accession, suffix, cond in (("GSM2560248", "2.1", "ctrl"), ("GSM2560249", "2.2", "stim")):
        with gzip.open(folder / f"{accession}_barcodes.tsv.gz", "rt") as handle:
            ids = [r.strip() for r in handle]
        if cond == "stim":
            require([r["raw_barcode"] for r in barcode_map] == ids and
                    all(r["condition"] == cond for r in barcode_map), "Stim barcode map order")
            ids = [r["annotation_barcode"] for r in barcode_map]
        sampled = metadata[offset:offset+len(ids)]
        require(ids == sampled[:, 0].tolist() and (sampled[:, 4] == cond).all(),
                f"{cond}: molecular barcode/condition order")
        n_rows = 0
        with gzip.open(folder / f"{accession}_{suffix}.mtx.gz", "rb") as stream:
            require(stream.readline().strip() in (b"%%MatrixMarket matrix coordinate integer general",
                                                 b"%%MatrixMarket matrix coordinate real general"),
                    "Expected integer coordinate MatrixMarket input")
            header = stream.readline()
            while header.startswith(b"%"):
                header = stream.readline()
            n_genes, n_cells, expected = map(int, header.split())
            require((n_genes, n_cells) == (len(gene_map), len(ids)), "Molecular matrix dimensions")
            while block := list(islice(stream, 200_000)):
                parsed = np.fromstring(b"".join(block), sep=" ", dtype=np.float64).reshape(-1, 3)
                require(np.isfinite(parsed).all() and (parsed == np.floor(parsed)).all(),
                        "Noninteger coordinate or molecular count")
                entries = parsed.astype(np.int64)
                gi, ci, value = entries.T
                require(len(entries) == len(block) and (value >= 0).all()
                        and (gi >= 1).all() and (gi <= n_genes).all()
                        and (ci >= 1).all() and (ci <= n_cells).all(), "Invalid MatrixMarket coordinate")
                idx = ci + offset - 1
                np.add.at(library, idx, value)
                target, gene = compressed[idx], full_index[gi - 1]
                keep = (target >= 0) & (gene >= 0) & (value > 0)
                np.add.at(counts, (target[keep], gene[keep]), value[keep])
                native_nnz += int(((target >= 0) & (value > 0)).sum())
                n_rows += len(entries)
        require(n_rows == expected, f"{cond}: incomplete molecular matrix")
        offset += len(ids)
    require(offset == len(metadata) == len(set(metadata[:, 0])), "Molecular all-cell inventory")
    metadata = metadata[valid]
    donors, kinds = tuple(sorted(set(metadata[:, 3]))), tuple(sorted(set(metadata[:, 6])))
    require(len(donors) == len(kinds) == 8, "Expected eight molecular donors and eight lineages")
    groups = tuple(tuple(tuple(np.flatnonzero((metadata[:, 3] == donor) & (metadata[:, 6] == kind)
                                              & (metadata[:, 4] == cond)) for cond in ("ctrl", "stim"))
                         for kind in kinds) for donor in donors)
    require(all(len(idx) for ds in groups for kind in ds for idx in kind), "Empty donor × lineage × condition")
    audit = dict(shape=[len(counts), len(gene_map)], loaded_shape=list(counts.shape),
                 zero_fraction=1 - native_nnz / (len(counts) * len(gene_map)),
                 library=distribution(library[valid]), input_sha256=checksums,
                 donor_library={d: distribution(library[valid][metadata[:, 3] == d]) for d in donors})
    return Molecular(genes, dict(gene_map), sentinels, ifn, donors, kinds, groups, counts, audit)


def unit_rows(counts):
    return counts / np.maximum(counts.sum(axis=-1, keepdims=True), np.finfo(np.float64).tiny)


def reference_profiles(pooled, held, indices, target):
    training = np.delete(pooled[:, indices], held, axis=0).astype(np.float64)
    require((training.sum(-1) > 0).all(), "Empty training donor endpoint on design panel")
    profiles = unit_rows(training)
    positive = unit_rows(profiles + 1e-8).mean(0)
    nuisance, null, audit = ba.nuisance_null(profiles, target, positive)
    require(audit["null_space_dim"] > 100 and audit["target_endpoint_rank"] == 2,
            f"Reference fails rank gate: {audit}")
    return profiles, positive, nuisance, null, audit


def rank_audit(molecular, panels):
    ranks = {}
    types = np.arange(len(molecular.lineages))
    target = molecular.lineages.index(TARGET)
    for fold, genes in panels.items():
        require(set(genes).isdisjoint(molecular.sentinels), f"{fold}: validation sentinel leak")
        pooled = molecular.pooled(molecular.columns(genes))
        ranks[fold] = {donor: reference_profiles(pooled, i, types, target)[-1]
                       for i, donor in enumerate(molecular.donors)}
    return ranks


def pca_basis(null, profiles, target):
    coords = profiles[:, target].reshape(-1, profiles.shape[-1]) @ null
    center = coords.mean(0)
    _, values, axes = np.linalg.svd(coords - center, full_matrices=True)
    rank = np.count_nonzero(values > np.finfo(np.float64).eps * max(coords.shape) * values[0])
    tail = axes[rank:]
    if len(tail) and rank < 32:
        _, _, q = np.linalg.svd((tail @ center)[None, :], full_matrices=True)
        axes[rank:] = q @ tail
    return null @ axes[:32].T


def cell_pools(values, groups, reps, target, rng):
    profiles = []
    for k, group in enumerate(groups):
        endpoints = []
        for indices in group:
            samples = rng.choice(indices, (reps, 16 if k == target else 4), replace=True)
            endpoints.append(values[samples].sum(axis=1))
        profiles.append(np.stack(endpoints, axis=1))
    return np.stack(profiles, axis=1)


def paired_mixtures(profiles, target, rng, regions, spots, confounder=None, groups=None):
    """All conditions share the same real endpoint reservoirs and background states."""
    source = profiles[rng.integers(len(profiles), size=(regions, 1)), rng.integers(profiles.shape[1],
                                                                                  size=(regions, spots))]
    kinds = source.shape[2]
    pi_lo, pi_hi = rng.uniform(.08, .20, regions), rng.uniform(.55, .80, regions)
    if confounder is not None:
        pi_hi = rng.uniform(.40, .55, regions)
    state_lo, state_hi = (np.full(regions, .15), np.full(regions, .85)) if groups is None else groups
    share = np.stack((pi_lo, pi_lo, pi_hi, pi_hi), axis=1)
    state = np.stack((state_lo, state_hi, state_lo, state_hi), axis=1)
    weights = rng.dirichlet(np.full(kinds - 1, .7), (regions, spots))
    bg = np.delete(source, target, axis=2)
    others = rng.uniform(.05, .95, (regions, spots, kinds - 1))
    bg = bg[..., 0, :] + others[..., None] * (bg[..., 1, :] - bg[..., 0, :])
    held_fcgr = None
    if confounder is not None:
        col = confounder - int(confounder > target)
        weights[..., col] = 0
        weights = unit_rows(weights)
        held_fcgr = rng.uniform(.2, .4, (regions, spots))
    background = np.einsum("rst,rstg->rsg", weights, bg)
    lo, hi = source[:, :, target].transpose(2, 0, 1, 3)
    target_rate = lo[:, None] + state[..., None, None] * (hi - lo)[:, None]
    if held_fcgr is None:
        spectra = (1 - share[..., None, None]) * background[:, None] + share[..., None, None] * target_rate
    else:
        spectra = ((1 - share[..., None, None] - held_fcgr[:, None, :, None]) * background[:, None]
                   + held_fcgr[:, None, :, None] * bg[:, None, :, col]
                   + share[..., None, None] * target_rate)
    return spectra, share, state, held_fcgr


def limit_depth(clean, rng):
    """Generate a single matched bank of clean, low-depth, and overdispersed observations."""
    observed = clean.copy()
    for i in range(len(clean)):
        mode = i % 3
        if mode != 2:
            continue
        depth = rng.choice((1200, 2500, 5000))
        for j, values in enumerate(clean[i].reshape(-1, clean.shape[-1])):
            values = rng.dirichlet(500 * values + 1e-5)
            observed[i].reshape(-1, clean.shape[-1])[j] = rng.multinomial(depth, values)
        observed[i] /= depth
    return observed


def training_bank(values, molecular, held, indices, target, rng):
    arrays = [[], [], [], []]
    for i, donor_groups in enumerate(molecular.groups):
        if i == held:
            continue
        profiles = unit_rows(cell_pools(values, [donor_groups[k] for k in indices], 128, target, rng))
        require((profiles.sum(-1) > .999).all(), "Zero-sum training endpoint pool")
        state = np.sort(rng.uniform(.05, .95, (72, 2)), axis=1).T
        clean, share, state, _ = paired_mixtures(profiles[None], target, rng, 72, SPOTS, groups=state)
        observed = limit_depth(clean, rng)
        chosen_groups = [donor_groups[k] for k in indices]
        for offset, cell_count in ((1, 10), (4, 20)):
            chosen = np.arange(offset, len(clean), 6)
            finite_x, finite_z, finite_share, _ = integer_mixtures(
                values, chosen_groups, target, cell_count, SPOTS, share[chosen], state[chosen], rng)
            keep = np.isfinite(finite_z).all(1) & (finite_x.sum(-1) > 0).all((1, 2))
            selected = chosen[keep]
            observed[selected] = clean[selected] = finite_x[keep]
            share[selected] = finite_share[keep]
        for output, datum in zip(arrays, (observed, clean, share, state), strict=True):
            output.append(datum.astype(np.float32))
    return tuple(np.concatenate(v) for v in arrays)


def matched_schedule(bank_size, steps=STEPS):
    require(bank_size % 7 == 0, "Expected equal training bank per donor")
    rng = np.random.default_rng(SEED)
    donors = 7
    width = bank_size // donors
    who = np.tile(np.arange(donors), math.ceil(REGIONS / donors))[:REGIONS]
    return np.stack([((who + step) % donors) * width + rng.integers(width, size=REGIONS)
                     for step in range(steps)])


def integer_mixtures(values, groups, target, n_cells, spots, share, state, rng):
    n = len(share)
    types = len(groups)
    shape = (n, spots, n_cells)
    target_selector, target_stim = rng.random(shape), rng.random(shape)
    backgrounds = np.delete(np.arange(types), target)
    bg_type = np.stack([rng.choice(backgrounds, (spots, n_cells), p=p)
                        for p in rng.dirichlet(np.full(types - 1, .7), n)])
    bg_stim = rng.integers(2, size=shape)
    bank = np.stack([np.stack([rng.choice(pool, shape, replace=True) for pool in kind]) for kind in groups])
    i, j, k = np.indices(shape)
    background = bank[bg_type, bg_stim, i, j, k]
    spectra, truth, depths, target_counts, target_share = [], [], [], [], []
    for pi, z_true in zip(share.T, state.T, strict=True):
        selected = target_selector < pi[:, None, None]
        stim = target_stim < z_true[:, None, None]
        cells = values[np.where(selected, bank[target, stim.astype(int), i, j, k], background)]
        mass = cells.sum(-1)
        total = cells.sum(2)
        target_mass = (mass * selected).sum((1, 2))
        stim_mass = (mass * (selected & stim)).sum((1, 2))
        mixture_mass = total.sum((1, 2))
        z = np.divide(stim_mass, target_mass, out=np.full(n, np.nan), where=target_mass > 0)
        contributed = np.divide(target_mass, mixture_mass, out=np.zeros(n), where=mixture_mass > 0)
        truth.append(z)
        target_share.append(contributed)
        spectra.append(unit_rows(total))
        depths.append(total.sum(-1))
        target_counts.append(selected.sum(2))
    audit = dict(cells_per_spot=n_cells, library=distribution(np.ravel(depths)),
                 target_cell_count=distribution(np.ravel(target_counts)))
    return (np.stack(spectra, axis=1), np.stack(truth, axis=1),
            np.stack(target_share, axis=1), audit)


def discrete_queries(values, groups, target, n_cells, rng):
    lo, hi = rng.uniform(.08, .20, 32), rng.uniform(.55, .80, 32)
    share = np.stack((lo, lo, hi, hi), axis=1)
    state = np.tile([.15, .85, .15, .85], (32, 1))
    x, truth, _, audit = integer_mixtures(values, groups, target, n_cells, 1, share, state, rng)
    return Query(x, truth, audit)

@dataclass(frozen=True)
class Query:
    spectra: np.ndarray
    truth: np.ndarray
    audit: dict


def make_queries(molecular, held, values, target, rng, unknown=False):
    grouped = molecular.groups[held]
    pooled = cell_pools(values, grouped, 384, target, rng)
    fcgr = molecular.lineages.index(FCGR) if unknown else None
    quota = pooled.sum(-1)
    x, pi, state, share = paired_mixtures(unit_rows(pooled)[None], target, rng, 32, SPOTS, confounder=fcgr)
    require(np.max(np.abs(x.sum(-1) - 1)) < 1e-12, "Invalid held-donor spectral closure")
    query = Query(x, state, dict(endpoint_pool_library=distribution(quota.ravel()),
                                 target_RNA_share=distribution(pi.ravel()),
                                 zero_fraction=float((x == 0).mean())))
    if share is not None:
        query.audit["held_FCGR_RNA_share"] = distribution(share.ravel())
        return {"3c_unmodeled_FCGR3A": query}
    return {"3a_standard_8_spot": query,
            "3b_N10": discrete_queries(values, grouped, target, 10, rng),
            "3b_N20": discrete_queries(values, grouped, target, 20, rng)}


def cascade_queries(query, oof, rng):
    # Sampling patients first avoids arbitrarily upweighting larger sections.
    pools = defaultdict(list)
    for patient, prediction, observed in oof.values():
        pools[patient].append(unit_rows(prediction) - unit_rows(observed))
    require(pools, "No OOF residuals for this panel")
    pools = {p: np.concatenate(xs) for p, xs in pools.items()}
    array = query.spectra
    ids = sorted(pools)
    residual = np.asarray([pools[p][rng.integers(len(pools[p]))]
                           for p in rng.choice(ids, size=array.shape[0] * array.shape[2])])
    residual = residual.reshape(len(array), 1, array.shape[2], -1)
    shapes = {}
    for scale in (.25, .5, 1.):
        clip = (array + scale * residual).clip(0)
        require((clip.sum(-1) > 0).all(), "OOF residual eliminated all query signal")
        shapes[f"3d_OOF_{scale:g}x"] = Query(unit_rows(clip), query.truth,
                                            dict(scale=scale, residual_patients=ids,
                                                 residual_rows=sum(map(len, pools.values())),
                                                 sampled_residual_l2=distribution(np.linalg.norm(residual, axis=-1).ravel())))
    return shapes


def fit_state(arm, bank, schedule, anchors, contrasts, common, target, basis, device):
    torch = ba.torch
    torch.manual_seed(SEED)
    model = ba.MatchedStateField(arm, anchors, contrasts, target, basis).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(schedule))
    bank = [torch.as_tensor(x, device=device) for x in bank]
    d_common = torch.as_tensor(common[:, 1], device=device, dtype=torch.float32)
    for batch in schedule:
        idx = torch.as_tensor(batch, device=device)
        x, clean, pi, target_state = (v[idx] for v in bank)
        opt.zero_grad(set_to_none=True)
        rate, state, share, _ = model(x.flatten(0, 2))
        spectrum = rate.reshape_as(x)
        share = share.reshape(*x.shape[:3])
        pooled_share = share.mean(2)
        weighted_state = (share * state.reshape(*share.shape)).mean(2) / pooled_share.clamp_min(1e-6)
        if arm == ba.E6_NEURAL[1]:
            c, d = (spectrum.mean(2) @ model.contrasts.float()).unbind(-1)
            # Bounded signed division avoids unstable updates near zero support.
            z = (c / d.clamp_min(.025)).clamp(-2, 3)
        else:
            z = weighted_state
        weight = (clean.mean(2) @ d_common).clamp(.02, 1)
        absolute = (weight * (z - target_state).square()).mean()
        invariant = (z[:, 2:] - z[:, :2]).square().mean()
        delta = ((z[:, 1::2] - z[:, ::2]) -
                 (target_state[:, 1::2] - target_state[:, ::2])).square().mean()
        ce = -(clean * spectrum.clamp_min(1e-30).log()).sum(-1).mean()
        share_loss = (share - pi[..., None]).square().mean()
        (absolute + 2 * invariant + delta + .25 * ce + .50 * share_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        decay.step()
    return model.eval()


def e6_predict(model, query, device):
    torch = ba.torch
    x = query.spectra
    rates, states, shares = [], [], []
    residual = None
    with torch.inference_mode():
        flat = x.reshape(-1, x.shape[-1])
        for batch in np.array_split(flat, math.ceil(len(flat) / 384)):
            rate, state, share, error = model(torch.as_tensor(batch, device=device), diagnostics=True)
            rates.append(rate.cpu().numpy())
            states.append(state.cpu().numpy())
            shares.append(share.cpu().numpy())
            if error is not None:
                residual = max(0. if residual is None else residual, float(error.cpu()))
    shape = x.shape[:3]
    pooled = np.concatenate(rates).reshape(x.shape).mean(2)
    weight = np.concatenate(shares).reshape(shape)
    share = weight.mean(2)
    if model.arm == ba.E6_NEURAL[0]:
        numerator = (weight * np.concatenate(states).reshape(shape)).mean(2)
        denominator = share
    else:
        numerator, denominator = (pooled @ model.contrasts.cpu().numpy()).transpose(2, 0, 1)
    return numerator, denominator, residual, np.sqrt(np.mean((pooled - x.mean(2)) ** 2, axis=(0, 1)))


def e6_metrics(pred, query, b):
    scored = {arm: (np.divide(c, d, out=np.full_like(d, np.nan), where=d > .025),
                    (d > .025) & np.isfinite(c) & np.isfinite(d), err, per_gene)
              for arm, (c, d, err, per_gene) in pred.items()}
    finite_truth = np.isfinite(query.truth)
    common = np.logical_and.reduce([m for _, m, _, _ in scored.values()]) & finite_truth
    out = {}
    for arm, (state, supported, error, per_gene) in scored.items():
        metrics = b["e6_metrics"](state, query.truth, common) if common.any() else dict.fromkeys(b["E6_METRICS"])
        out[arm] = dict(metrics, coverage=float(supported.mean()), abstention=float(1 - supported.mean()),
                        decoder_constraint_error=error, per_gene_spectral_rmse=per_gene)
    return dict(models=out, common_coverage=float(common.mean()), scoreable_truth=float(finite_truth.mean()),
                common_rows=int(common.sum()), total_rows=int(common.size), assay=query.audit)


def run_molecular_panel(molecular, genes, args, device, b, oof=None, only_cascade=False):
    from virtualst.pilots.p3_double_contrast_state import solve_contrasts

    values = molecular.cells[:, molecular.columns(genes)].copy()
    pooled = molecular.pooled(molecular.columns(genes))
    target_full = molecular.lineages.index(TARGET)
    fcgr = molecular.lineages.index(FCGR)
    rows = []
    for held, donor in enumerate(molecular.donors):
        regimes = {}
        for unknown in ((False,) if only_cascade else (False, True)):
            print(f"E6 {donor} {'without FCGR3A' if unknown else 'full reference'} ({len(genes)} genes)", flush=True)
            indices = [i for i in range(len(molecular.lineages)) if not unknown or i != fcgr]
            target = indices.index(target_full)
            profiles, anchors, nuisance, null, rank = reference_profiles(pooled, held, indices, target)
            initial, endpoint = profiles.mean(0).transpose(1, 0, 2)
            delta = endpoint - initial
            variance = profiles.var(axis=0, ddof=1).mean((0, 1)) + profiles.mean((0, 1, 2)) / 2500 + 1e-12
            p3 = solve_contrasts(initial.T, np.delete(delta, target, 0).T, delta[target], variance, target)
            linear = np.column_stack((p3.c, p3.d))
            lo, hi = anchors.transpose(1, 0, 2)
            shift = hi - lo
            exp = solve_contrasts(lo.T, np.delete(shift, target, 0).T, shift[target], variance, target)
            exp_contrast = np.column_stack((exp.c, exp.d))
            basis = pca_basis(null, profiles, target)
            target_cells = np.concatenate([np.concatenate(x[target_full]) for i, x in enumerate(molecular.groups)
                                           if i != held])
            target_counts = values[target_cells]
            target_counts = target_counts[target_counts.sum(1) > 0]
            noise = unit_rows(target_counts).var(0, ddof=1) + 1e-12
            snr = ba.snr_basis(null, profiles, target, noise)
            principal = ba.endpoint_contrasts(basis, nuisance, anchors[target])
            signal = ba.endpoint_contrasts(snr, nuisance, anchors[target])
            rng = np.random.default_rng([SEED, held, 10])
            bank = training_bank(values, molecular, held, indices, target, rng)
            schedule = matched_schedule(len(bank[0]), args.e6_steps)
            queries = make_queries(molecular, held, values, target_full,
                                   np.random.default_rng([SEED, held, 20]), unknown)
            if not unknown and oof:
                cascade = cascade_queries(queries["3a_standard_8_spot"], oof,
                                          np.random.default_rng([SEED, held, 30]))
                queries = cascade if only_cascade else {**queries, **cascade}
            predictions = {}
            for name, query in queries.items():
                c, d = (query.spectra.mean(2) @ linear).transpose(2, 0, 1)
                predictions[name] = {LINEAR: (c, d, None, None)}
            for arm, (contrast, projection) in zip(ba.E6_NEURAL, ((linear, None), (exp_contrast, None),
                                                                  (principal, basis), (signal, snr)), strict=True):
                model = fit_state(arm, bank, schedule, anchors, contrast, linear, target, projection, device)
                for key, query in queries.items():
                    pred = e6_predict(model, query, device)
                    if projection is not None:
                        require(np.isfinite(pred[2]) and pred[2] < 1e-12,
                                f"{donor}/{key}/{arm}: exact decoder invariance {pred[2]}")
                    predictions[key][arm] = pred
                del model
            for name, query in queries.items():
                outcome = e6_metrics(predictions[name], query, b)
                outcome["rank"] = rank
                outcome["dropped_training_lineage"] = FCGR if unknown else None
                outcome["training_lineages"] = [molecular.lineages[k] for k in indices]
                outcome["schedule_sha256"] = hashlib.sha256(schedule.tobytes()).hexdigest()
                outcome["steps"] = len(schedule)
                outcome["mixture_bank_sha256"] = hashlib.sha256(bank[0].tobytes()).hexdigest()
                outcome["regions_per_update"] = REGIONS
                outcome["state_members"] = 3
                outcome["training_assay"] = dict(shape=list(bank[0].shape),
                                                 zero_fraction=float((bank[0] == 0).mean()))
                held_profiles = unit_rows(pooled[held, indices].astype(np.float64))
                outcome["held_nuisance_projection_l2"] = distribution(
                    np.linalg.norm(np.delete(held_profiles, target, axis=0) @ basis, axis=-1).ravel())
                for decision in outcome["models"].values():
                    errors = decision["per_gene_spectral_rmse"]
                    if errors is not None:
                        decision["per_gene_spectral_rmse"] = dict(zip(genes, errors.tolist(), strict=True))
                regimes[name] = outcome
        rows.append(dict(held_donor=donor, training_donors=[d for d in molecular.donors if d != donor], regimes=regimes))
    macro = {}
    for key in rows[0]["regimes"]:
        selected = [f["regimes"][key] for f in rows]
        metrics = (*b["E6_METRICS"], "coverage", "abstention")
        score = {arm: b["average_metrics"]([r["models"][arm] for r in selected], metrics)
                 for arm in (LINEAR, *ba.E6_NEURAL)}
        macro[key] = dict(models=score, common_coverage=float(np.mean([r["common_coverage"] for r in selected])))
    comparison = {}
    for regime in macro:
        result = {}
        for candidate in ba.E6_NEURAL[2:]:
            for baseline in ba.E6_NEURAL[:2]:
                for metric in ("same_abundance_state_change_rmse", "same_state_abundance_change_rmse", "all_rmse"):
                    paired = {}
                    for fold in rows:
                        scores = fold["regimes"][regime]["models"]
                        left, right = scores[candidate].get(metric), scores[baseline].get(metric)
                        if left is not None and right is not None:
                            paired[fold["held_donor"]] = left - right
                    if paired:
                        delta = float(np.mean(list(paired.values())))
                    else:
                        delta = None
                    result[f"{candidate} vs {baseline} / {metric}"] = dict(
                        mean_delta=delta, by_donor=paired, wins=sum(d < 0 for d in paired.values()))
        comparison[regime] = result
    return dict(panel=genes, donors=rows, macro=macro, paired_comparison=comparison)


def preflight_e6(molecular, genes):
    values = molecular.cells[:, molecular.columns(genes)]
    pooled = molecular.pooled(molecular.columns(genes))
    cd14 = molecular.lineages.index(TARGET)
    fcgr = molecular.lineages.index(FCGR)
    audit = {}
    for held, donor in enumerate(molecular.donors):
        out = {}
        rng = np.random.default_rng([SEED, held, 20])
        for unknown in (False, True):
            indices = [i for i in range(len(molecular.lineages)) if not unknown or i != fcgr]
            target = indices.index(cd14)
            profiles, anchors, nuisance, null, rank = reference_profiles(pooled, held, indices, target)
            target_cells = np.concatenate([np.concatenate(x[cd14]) for i, x in enumerate(molecular.groups)
                                           if i != held])
            noise = unit_rows(values[target_cells]).var(0, ddof=1) + 1e-12
            basis_a = pca_basis(null, profiles, target)
            basis_b = ba.snr_basis(null, profiles, target, noise)
            basis_checks = {}
            for name, basis in (("PCA32", basis_a), ("SNR12", basis_b)):
                contrasts = ba.endpoint_contrasts(basis, nuisance, anchors[target])
                a = (.15 * anchors[target].mean(0) + .85 * nuisance[0]) @ basis
                b = (.65 * anchors[target].mean(0) + .35 * nuisance[-1]) @ basis
                displacement = float(np.max(np.abs(a / np.linalg.norm(a) - b / np.linalg.norm(b))))
                require(displacement < 1e-12, f"{donor}/{name}: projective abundance drift {displacement}")
                basis_checks[name] = dict(train_null_max=float(np.max(np.abs(nuisance @ basis))),
                                          neutral_direction_max_delta=displacement,
                                          endpoint_condition=float(np.linalg.cond(anchors[target] @ basis)),
                                          contrast_dimension=contrasts.shape[1])
            bank_audit = None
            if held == 0:
                bank = training_bank(values, molecular, held, indices, target, np.random.default_rng([SEED, held, 10]))
                schedule = matched_schedule(len(bank[0]))
                require(bank[0].shape[1:] == (4, SPOTS, len(genes)) and schedule.shape == (STEPS, REGIONS)
                        and np.isfinite(bank[0]).all(), "Invalid real matched-training bank")
                bank_audit = dict(shape=list(bank[0].shape), steps=len(schedule), regions_per_update=REGIONS,
                                  zero_fraction=float((bank[0] == 0).mean()),
                                  schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest())
            for key, query in make_queries(molecular, held, values, cd14, rng, unknown).items():
                out[key] = dict(shape=list(query.spectra.shape), truth_coverage=float(np.isfinite(query.truth).mean()),
                                rank=rank, bases=basis_checks, training_bank=bank_audit, **query.audit)
        audit[donor] = out
    return audit

def historical_panel_contract():
    """Read the frozen screening universe used by the red-team reconstruction."""
    old = read_json(ROOT / "results/helix_b_v2_showdown.json")["E5"]
    return {fold["name"]: tuple(fold["panel"])
            for key in ("STNet", "HER2ST", "No_2A") for fold in old[key]["folds"]}


def panel_plan(folds, gene_map, sentinels, eligible, mode):
    cache = {}
    candidates = historical_panel_contract()
    measurable = set(dict(gene_map))
    sentinels = set(sentinels)
    panels, unrestricted = {}, {}
    for fold in folds:
        common = measurable if fold.train[0].hexagonal else measurable & eligible
        universe = set(candidates[fold.name]) & common
        panel = ranked_panel(fold.train, universe, sentinels, cache)
        reconstructed = tuple(g for g in candidates[fold.name] if g in common and g not in sentinels)
        require(set(panel) == set(reconstructed),
                f"{fold.name}: published screening universe differs from real training assay")
        panels[fold.name] = panel
        unrestricted[fold.name] = dict(eligible_after_exclusion=len(common - sentinels),
                                       cap=250, candidate_universe=len(universe), selected=len(panel))
    st = [v for k, v in panels.items() if k.startswith("STNet")]
    intersection = set.intersection(*(set(p) for p in st))
    external = panels["HER2ST_A1_D1"]
    require(len(external) == 246 and all(len(p) == 246 for p in st), "Reconstructed breast panel must have 246 genes")
    shared = tuple(g for g in external if g in intersection) if mode == "intersection" else external
    selected = dict(panels)
    if mode in ("fixed", "intersection"):
        selected.update({key: shared for key in panels if key.startswith(("STNet", "HER2ST"))})
    return selected, shared, dict(fold_panel_sizes={k: len(p) for k, p in panels.items()},
                                  STNet_five_fold_intersection=len(intersection),
                                  STNet_five_fold_union=len(set.union(*(set(p) for p in st))),
                                  ranking_universes=unrestricted, reconstructed_panels=panels)


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [finite_json(x) for x in value]
    if isinstance(value, np.generic):
        return finite_json(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def fmt(value):
    return "NA" if value is None else f"{value:.5g}"


def metric_table(rows, metrics):
    lines = ["| Unit | Arm | " + " | ".join(metrics) + " |",
             "| " + " | ".join(["---"] * (2 + len(metrics))) + " |"]
    lines.extend(f"| {unit} | {arm} | " + " | ".join(fmt(values.get(m)) for m in metrics) + " |"
                 for unit, arms in rows.items() for arm, values in arms.items())
    return lines


def markdown(report):
    lines = ["# HELIX B ∘ A local lock-in verification", "", f"Status **{report['status']}**", "",
             f"Elapsed {report['elapsed_seconds']:.1f} s on {report['device']}.", "",
             "## Assumptions & Choices", "", "| Item | Choice |", "| --- | --- |"]
    lines.extend(f"| {k} | {v} |" for k, v in report["assumptions_and_choices"].items())
    for issue in report.get("blockers", []):
        lines.extend(("", f"- {issue}"))
    if "frozen_input_preflight" in report and report["frozen_input_preflight"]:
        inputs = report["frozen_input_preflight"]
        sections = len(inputs)
        measured = sum(info["cls_shape"][0] for info in inputs.values())
        lines.extend(("", "## Real spatial inputs", "",
                      f"- {sections} frozen breast sections and {measured:,} aligned native H&E spots. "
                      "Token headers and up to four patch arrays per section were checked."))
        if "E2_fixed_split" in report:
            counts = report["E2_fixed_split"]
            lines.append(f"- Fixed 200 seen / 50 unseen gene split. GSE reference support covers "
                         f"{counts['seen_covered']} seen and {counts['unseen_covered']} unseen genes.")
    if "rank_audit" in report:
        pairs = sum(map(len, report["rank_audit"].values()))
        lines.extend(("", "## Real donor-fold rank audit", "", f"{pairs} spatial-fold × donor-fold pairs.", "",
                      "| E5 split | Pairs | Nullity range | Endpoint ranks | Condition range |",
                      "| --- | --- | --- | --- | --- |"))
        for name, folds in report["rank_audit"].items():
            n = [d["null_space_dim"] for d in folds.values()]
            c = [d["condition_number"] for d in folds.values()]
            r = sorted({d["target_endpoint_rank"] for d in folds.values()})
            lines.append(f"| {name} | {len(n)} | {min(n)}–{max(n)} | {r} | {min(c):.3f}–{max(c):.3f} |")
    if "E6_real_preflight" in report:
        preflight = report["E6_real_preflight"]
        max_null = max(v["train_null_max"] for donor in preflight.values() for row in donor.values()
                       for v in row["bases"].values())
        max_direction = max(v["neutral_direction_max_delta"] for donor in preflight.values()
                            for row in donor.values() for v in row["bases"].values())
        lines.extend(("", "## Real molecular inputs and projection preflight", "",
                      f"- {len(preflight)} held donors with real pooled mixtures, N=10/N=20 integer-count mixtures, "
                      "and held FCGR3A+ mixtures.",
                      f"- Largest training nuisance projection {max_null:.3g}.",
                      f"- Largest projective direction change under modeled abundance shift {max_direction:.3g}."))
    if "E5" in report:
        lines.extend(("", "## Lock-In Test 1 · E5 matched cross-fit calibration", ""))
        for cohort in ("STNet", "HER2ST", "No_2A"):
            if cohort not in report["E5"]:
                continue
            result = report["E5"][cohort]
            scores = {"macro": result["macro"]}
            if cohort != "STNet":
                scores.update(result["by_unit"])
            lines.extend((f"### {cohort}", ""))
            lines.extend(metric_table(scores, ("within_pcc", "within_rmse", "top8_within_pcc",
                                               "conservation_relative_error")))
            lines.append("")
        pairs = report["E5"].get("STNet", {}).get("paired_bootstrap", {})
        if pairs:
            lines.extend(("### STNet paired patient bootstrap", "",
                          "| Difference | Patients | Mean | 95% CI |", "| --- | --- | --- | --- |"))
        for key, pair in pairs.items():
            ci = ", ".join(map(fmt, pair["ci95"])) if pair["ci95"] else "NA"
            lines.append(f"| {key} | {pair['n_patients']} | {fmt(pair['mean_delta'])} | {ci} |")
    if "E2" in report:
        lines.extend(("", "## Lock-In Test 2 · A-engine generalization", ""))
        for cohort in ("STNet_OOF", "HER2ST"):
            result = report["E2"][cohort]
            scores = {"macro": result["macro"]}
            if cohort == "HER2ST":
                scores.update(result["per_patient"])
            lines.extend((f"### {cohort}", ""))
            lines.extend(metric_table(scores, ("E1_pcc", "E1_program_feve", "E1_mse", "E2_edge_r",
                                               "E2_beta_cal", "E4_mantel_r")))
            lines.append("")
    if "E6" in report:
        lines.extend(("", "## Lock-In Test 3 · donor stress tests", ""))
        for panel, scored in report["E6"].items():
            lines.extend((f"### {panel}", ""))
            lines.extend(metric_table({k: v["models"] for k, v in scored["macro"].items()},
                                      ("same_state_abundance_change_rmse", "same_abundance_state_change_rmse",
                                       "all_rmse", "coverage", "abstention")))
            lines.append("")
            lines.extend(f"- {k} common coverage {fmt(v['common_coverage'])}" for k, v in scored["macro"].items())
    return "\n".join(lines) + "\n"


def write_report(report):
    report = finite_json(report)
    tmp_dir = ROOT / "work/tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for suffix, content in ((".json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
                            (".md", markdown(report))):
        target = ROOT / "results" / ("ba_lockin_verification" + suffix)
        tmp = tmp_dir / f"ba_lockin_{os.getpid()}{suffix}.tmp"
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=("all", "1", "2", "3"), default="all")
    parser.add_argument("--all", dest="test", action="store_const", const="all", help="Alias for --test all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-groups", type=int, default=32)
    parser.add_argument("--e5-epochs", type=int, default=10)
    parser.add_argument("--e2-epochs", type=int, default=30)
    parser.add_argument("--e6-steps", type=int, default=STEPS)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cascade-panel", choices=("fixed", "fold-local", "intersection"),
                        help="Choose the STNet OOF panel policy for Test 3d.")
    parser.add_argument("--resume", action="store_true",
                        help="Load/save per-test checkpoints under work/tmp/ba_lockin_cache.")
    args = parser.parse_args(argv)
    require(min(args.batch_groups, args.e5_epochs, args.e2_epochs, args.e6_steps, args.threads) > 0,
            "All budgets and thread counts must be positive")
    start = perf_counter()
    torch = ba.torch
    cuda = torch is not None and torch.cuda.is_available()
    if not args.dry_run and (torch is None or args.device == "cuda" and not cuda):
        parser.error("This interpreter has no suitable PyTorch runtime; --dry-run uses NumPy")
    device_name = "cuda" if cuda and args.device != "cpu" else "cpu"
    device = None if torch is None else torch.device(device_name)
    if torch is not None:
        torch.set_num_threads(args.threads)
        if cuda and device_name == "cuda":
            torch.set_float32_matmul_precision("high")
    if cuda and device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()
    a = legacy_protocol("14_train_helix_a_showdown.py")
    b = legacy_protocol("15_train_helix_b_showdown.py")
    manifest = read_json(ROOT / "DATA_MANIFEST.json")
    folder = ROOT / manifest["datasets"]["molecular_reference"]["geo_gse96583_batch2"]
    do_e5 = args.test in ("all", "1", "3")
    do_e2 = args.test in ("all", "2")
    do_e6 = args.test in ("all", "3")
    report = dict(status="real-data dry-run" if args.dry_run else "complete", device=device_name,
                  selected_test=args.test, seed=SEED, blockers=[],
                  runtime=dict(torch=None if torch is None else str(torch.__version__), cuda_available=cuda,
                               python=sys.version.split()[0]),
                  assumptions_and_choices=dict(ASSUMPTIONS,
                      Budget=f"{args.e5_epochs} E5 epochs, {args.e2_epochs} E2 epochs, {args.e6_steps} E6 steps, "
                             f"{args.batch_groups} groups per E5 tile, {args.threads} torch threads.",
                      Reconstruction="The audited implementation's published 250-gene screening sets fix the assay "
                                     "universe per fold. Sentinels are excluded before ranking within those sets. "
                                     "The unrestricted GSE-measurable candidate universe is larger than 250.",
                      Cascade_panel=args.cascade_panel or "Unresolved; retain fold-local E5 and run E6 3a–3c "
                                                            "on the frozen HER2ST reconstruction."))
    st, ext = breast_sources(manifest, a, b)
    breast = outer_folds(st, ext)
    panels = {}
    if do_e2:
        fixed_e2 = panel_e2(st, ext)
        report["E2_panel_assay"] = {s.name: panel_diagnostics(s, fixed_e2) for s in st + ext}
        report["E2_fixed_candidate_panel"] = fixed_e2
    if do_e5:
        pairs, sentinels, ifn = molecular_gene_map(folder)
        luad = []
        if args.test != "3" or args.dry_run:
            try:
                luad = load_no2a(manifest, b, device, args.dry_run)
            except ModuleNotFoundError as exc:
                if not args.dry_run:
                    raise
                _, receipt = b["no2a_paths"]()
                report["No_2A_input_inventory"] = receipt
                report["blockers"].append(f"No_2A matrix preflight needs {exc.name}; raw input checksums verified "
                                          "when the inventory status is verified.")
        use = breast + [Fold(s.name, tuple(q for q in luad if q is not s), (s,)) for s in luad]
        eligible = set.intersection(*(set(s.genes) for s in st + ext))
        panels, shared, contract = panel_plan(use, pairs, sentinels, eligible, args.cascade_panel)
        report["panel_contract"] = contract
        report["validation_sentinel_ids"] = sentinels
        report["panel_assay"] = {s.name: panel_diagnostics(s, panels[fold.name]) for fold in use for s in fold.held}
        unmodified = dict(contract["reconstructed_panels"])
        if not luad and report.get("No_2A_input_inventory", {}).get("status") == "verified":
            # PBMC ranks need only the recorded ordered probes and fresh molecular counts.
            measurable = set(dict(pairs)) - set(sentinels)
            no2a_audit = {name: tuple(g for g in genes if g in measurable)
                          for name, genes in historical_panel_contract().items() if name.startswith("No_2A")}
            unmodified.update(no2a_audit)
            report["No_2A_rank_source"] = "Frozen audited probe membership; no fresh Visium matrix ranking."
            report["No_2A_recorded_panels"] = no2a_audit
        load = set().union(*(set(p) for p in list(unmodified.values()) + list(panels.values())))
        if do_e2 and args.dry_run:
            load.update(set(fixed_e2) & set(dict(pairs)))
        mol = read_molecular(folder, pairs, sentinels, ifn, load)
        report["molecular_assay"] = mol.audit
        report["rank_audit"] = rank_audit(mol, unmodified)
        if args.cascade_panel in ("fixed", "intersection"):
            report["rank_audit"].update(rank_audit(mol, {"selected_cascade_panel": shared}))
        if args.dry_run and do_e6:
            report["E6_real_preflight"] = preflight_e6(mol, shared)
        if do_e6 and args.cascade_panel is None:
            report["blockers"].append("Test 3d needs an explicit --cascade-panel selection. Historical STNet "
                                      "folds share 207 genes across five distinct 246-gene panels.")
    if do_e2 and args.dry_run:
        if not do_e5:
            pairs, sentinels, ifn = molecular_gene_map(folder)
            mol = read_molecular(folder, pairs, sentinels, ifn, set(fixed_e2) & set(dict(pairs)))
        detected = np.mean(mol.cells > 0, axis=0) >= .005
        coverage = defaultdict(bool, zip(mol.genes, map(bool, detected), strict=True))
        seen, unseen = a["split_genes"](fixed_e2, coverage)
        require(len(seen) == 200 and len(unseen) == 50, "E2 expected 200/50 fixed gene split")
        report["E2_fixed_split"] = dict(seen=seen, unseen=unseen,
                                        seen_covered=sum(coverage[g] for g in seen),
                                        unseen_covered=sum(coverage[g] for g in unseen))
    use_32 = args.test in ("all", "1") or (do_e6 and args.cascade_panel is not None) or args.dry_run and do_e5
    widths = [w for w, active in ((32, use_32), (64, do_e2)) if active]
    if widths:
        report["frozen_input_preflight"] = open_breast_tokens(st + ext, a["token_archives"](manifest),
                                                              widths, a, args.dry_run)
    if not args.dry_run:
        import pickle
        cache_dir = ROOT / "work/tmp/ba_lockin_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        tag = args.cascade_panel or "none"
        e5_cache = cache_dir / f"e5_{tag}_ep{args.e5_epochs}.pkl"
        e2_cache = cache_dir / f"e2_ep{args.e2_epochs}.pkl"
        residuals = {}
        if use_32:
            if args.resume and e5_cache.is_file():
                with e5_cache.open("rb") as fh:
                    report["E5"], residuals = pickle.load(fh)
                print(f"Loaded cached E5 from {e5_cache}", flush=True)
            else:
                for s in st + ext + luad:
                    e5_geometry(s, a)
                report["E5"], residuals = run_e5(use, panels, args, device, b)
                with e5_cache.open("wb") as fh:
                    pickle.dump((report["E5"], residuals), fh)
                print(f"Saved E5 checkpoint to {e5_cache}", flush=True)
            for s in st + ext + luad:
                s.tokens = None
        if do_e2:
            if args.resume and e2_cache.is_file():
                with e2_cache.open("rb") as fh:
                    report["E2"] = pickle.load(fh)
                print(f"Loaded cached E2 from {e2_cache}", flush=True)
            else:
                report["E2"] = run_e2(breast, fixed_e2, a, folder, args, device)
                with e2_cache.open("wb") as fh:
                    pickle.dump(report["E2"], fh)
                print(f"Saved E2 checkpoint to {e2_cache}", flush=True)
        if do_e6:
            exact = args.cascade_panel in ("fixed", "intersection")
            merged = {s: row for group in residuals.values() for s, row in group.items()} if exact else None
            report["E6"] = {"shared": run_molecular_panel(mol, shared, args, device, b, merged)}
            if args.cascade_panel == "fold-local":
                for key, bank in residuals.items():
                    report["E6"][key] = run_molecular_panel(mol, panels[key], args, device, b, bank,
                                                             only_cascade=True)
    if args.dry_run:
        report["blockers"].append("Neural fitting, end-to-end cascade scores, CUDA peak memory, and the full runtime "
                                  "budget require a complete training run.")
        if torch is None:
            report["blockers"].append("The selected Python interpreter has no PyTorch.")
    if report["blockers"]:
        report["status"] += " with blocked checks"
    if cuda and device_name == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["device"] = torch.cuda.get_device_name()
    report["elapsed_seconds"] = perf_counter() - start
    write_report(report)
    print(f"{report['status']}: results/ba_lockin_verification.md ({report['elapsed_seconds']:.1f} s)", flush=True)
    return report


if __name__ == "__main__":
    main()
