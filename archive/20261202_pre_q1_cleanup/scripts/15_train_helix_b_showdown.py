"""Run the native-count E5 and eight-donor E6 HELIX-B benchmarks."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import runpy
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from virtualst.data.loaders import distribution, read_json, read_tsv_counts, sha256
from virtualst.models.helix_b import (
    CaptureIntegral, CoarseAggregateBaseline, CoarseRidgeBaseline, ExactDoubleContrastStateField,
    OrthogonalPrototypeResidualDecoder, PhysicalSubSpotFieldV2, ProjectiveInvariantStateModel,
    coarse_targets, fit_amplitude, fixed_groups, negative_binomial, projective_basis,
    reallocate_amplitude, torch,
)

SEED = 42
SIDE = 14
TOKENS = SIDE * SIDE
FEATURES = 64
EXTERNAL = ("A1", "B1", "C1", "D1")
LUAD_DIR = ROOT / "work/_legacy_temp_v001_v059/research_20261001/ncche_acquisition"
LUAD_FILES = {
    "matrix": ("filtered_feature_bc_matrix.h5", "5e20ef6fb590c3db3a05556969784fe20e6f420d545fc693cf7e3c906fb6e714"),
    "coordinates": ("tissue_positions_list.csv", "2c0c4d9c9de105c9d778392f4caff93e6b683ece2b40686de19a7d537d11cd2e"),
    "image": ("tissue_hires_image.png", "95bc419253c9568a788a1deffa568d06e4797b4dedc2f242d72af72d942f7d36"),
    "scale": ("scalefactors_json.json", "352571fea30410e17fd52928d6f8cd18e361f0e4e68542183812a74c59282d2f"),
}
FULL = "HELIX_B_Full"
NO_CALIBRATION = "HELIX_B_NoCalibration"
NEURAL_E5 = ("iStar_Style_SumMIL", "DeepSpot_Style_CoarseAgg", FULL,
             "HELIX_B_NoBoundarySmooth", "HELIX_B_NoFactorization")
EXACT = "HELIX_B_ProjectiveInvariantState_Neural"
EXP = "Unprojected_ExpState_Neural"
NAIVE = "Naive_Neural_Decoder"
LINEAR = "P3_Linear_DoubleContrast"
ASSUMPTIONS = {
    "E5 gene panel": "Top 250 mean native abundance ranked with equal training-patient weight, using only complete coarse groups. STNet/HER2ST share assay IDs through the checksum-verified P3 Ensembl-symbol crosswalk.",
    "E5 objective": "Raw integer coarse NB2, gene-wise learned inverse dispersion, log-rate edge TV 0.01 when boundary smoothing is enabled. Gate temperature 1. AdamW lr 0.002, decay 0.0001, five initial dispersion units, gradient norm 5.",
    "E5 morphology": "Fixed seed-42 orthonormal 768-to-64 streaming sketch stored as FP16. Shared 64d PCA whitening from up to 1024 uniform tokens per training section (run seed); eigenvalue floor 1e-6 of leading eigenvalue, followed by token-wise unit RMS. Sparse tile with a one-hop halo.",
    "E5 capture": "Spot-normalized quadrature over archived square crops; registered 10x spot disk on No_2A. Relative physical pixel offsets; RGB crop and token grid fix orientation. Rates are in counts per effective normalized capture area.",
    "E5 factor anchors": "Eight training-only NMF components on positive-panel coarse RNA fractions, with 1e-6 positivity floor and row closure. FP32 training and FP64 evaluation of the weighted orthogonal residual.",
    "E5 calibration": "One exponent per HELIX fit from centered coarse log1p MSE on disjoint parent blocks (2x2 lattice quads or adjacent Visium pairs); 41-point grid plus bounded refinement. Uniform block/gene weighting with normalized capture areas. NoCalibration uses the same fitted Full weights and raw output.",
    "E5 tiling": "Even lattice origin square 2x2; axial perfect-code 7-spot Visium lattice; drop incomplete groups from training and centered scoring; predict all native spots.",
    "E5 validation": "Five patient-grouped STNet folds and one all-STNet refit for the four disjoint HER2ST sections. No_2A four disjoint median-coordinate quadrants on one section, using the native registered Space Ranger hires image.",
    "E5 scoring": "Raw log1p and panel CPM log1p using each predicted or measured panel's own mass. Centered PCC and RMSE on log1p(raw); eight leading training-coarse PCA programs on the same transform. Constant centered predictions have undefined PCC. Capture error uses max(abs(direct mass), 1) as denominator and reports the worst group or section total.",
    "E5 comparators": "Uniform and broadcast Ridge alpha=10 in standardized frozen-token mean space. Uniform predicts coarse totals and splits; broadcast fits coarse totals divided by group size.",
    "E6 observations": "P3 top250_mean design panel, eight leave-one-donor folds, same 32 factorial regions and eight pooled molecular spots per condition for each holdout. IFN and control sentinel columns are excluded from inputs, fitting and design normalization.",
    "E6 projective basis": "FP64 SVD nulls all training-donor non-target ctrl/stim profiles and positive decoder anchors. Up to 32 target principal directions use the residual mean as a tie-breaker in the zero-variance subspace. The target endpoint contrasts are solved in that subspace. The bounded ratio applies its denominator floor on the unit circle.",
    "E6 fitting": "Balanced donor sampling from resampled training endpoint pools; projective model uses 24 paired regions of eight spots and cosine AdamW, lr 0.002, decay 0.0001, gradient norm 5. Legacy neural arms use 96 independent mixtures/update at a fixed learning rate. Decoder amplitude 2; exponential uses log-linear endpoints and residual tangency at ctrl.",
    "E6 scoring": "P3 fixed design-panel RNA shares and shared denominator >0.025. IFN sentinel calibrated using training donors only. Dual contrast residual measured on the actual conditional decoder spectra; donor drift reported separately.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def projection():
    return np.linalg.qr(np.random.default_rng(SEED).normal(size=(768, FEATURES)))[0].astype(np.float32)


def compact_tokens(raw, axes):
    return raw.astype(np.float32) @ axes


def fit_morphology_pca(sections, seed):
    """Accumulate training-section token moments without copying the token store."""
    rng = np.random.default_rng(seed)
    count = 0
    first = np.zeros(FEATURES)
    second = np.zeros((FEATURES, FEATURES))
    for he in sorted(sections, key=lambda row: row.name):
        tokens = he.tokens.reshape(-1, FEATURES)
        sample = tokens[rng.choice(len(tokens), min(1024, len(tokens)), replace=False)].astype(np.float64)
        count += len(sample)
        first += sample.sum(axis=0)
        second += sample.T @ sample
    require(count > FEATURES, "Insufficient training tokens for 64d PCA")
    center = first / count
    variance, axes = np.linalg.eigh(second / count - np.outer(center, center))
    variance, axes = variance[::-1], axes[:, ::-1]
    require(variance[0] > 0, "Training token covariance is degenerate")
    pivots = np.abs(axes).argmax(axis=0)
    axes = axes * np.sign(axes[pivots, np.arange(FEATURES)])
    whitening = axes / np.sqrt(np.maximum(variance, variance[0] * 1e-6))
    return center.astype(np.float32), whitening.astype(np.float32), count


@dataclass
class Histology:
    name: str
    patient: str
    xy: np.ndarray
    grid: np.ndarray
    tokens: np.ndarray
    crop: float
    diameter: float | None = None
    hexagonal: bool = False

    def __post_init__(self):
        self.groups = fixed_groups(self.grid, self.hexagonal)
        lookup = {tuple(p): i for i, p in enumerate(self.grid)}
        offsets = ((0, -2), (0, 2), (1, 1), (1, -1), (-1, 1), (-1, -1)) if self.hexagonal else (
            (0, 1), (0, -1), (1, 0), (-1, 0))
        self.adjacent = [[lookup[(a + da, b + db)] for da, db in offsets if (a + da, b + db) in lookup]
                         for a, b in self.grid]
        require(len(self.xy) > 0 and self.xy.shape == self.grid.shape == (len(self.tokens), 2)
                and self.tokens.shape == (len(self.xy), TOKENS, FEATURES)
                and np.isfinite(self.xy).all() and np.isfinite(self.tokens).all() and self.crop > 0,
                f"{self.name}: invalid morphology")
        pairs = [(i, j) for i, neighbors in enumerate(self.adjacent) for j in neighbors if i < j]
        lengths = [np.linalg.norm(self.xy[i] - self.xy[j]) for i, j in pairs]
        self.spacing = float(np.median(lengths)) if lengths else self.crop
        require(self.spacing > 0, f"{self.name}: duplicate physical coordinates")
        self.origin = np.median(self.xy, axis=0)
        offsets = (np.arange(SIDE) + .5) / SIDE - .5
        self.token_xy = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
        self.quadrature = np.ones(TOKENS)
        if self.diameter is not None:
            sub = ((np.arange(8) + .5) / 8 - .5) / SIDE
            sub = np.stack(np.meshgrid(sub, sub), -1).reshape(-1, 2)
            inside = np.linalg.norm(self.token_xy[:, None, :] + sub, axis=-1) <= self.diameter / (2 * self.crop)
            self.quadrature = inside.mean(1)
        self.quadrature /= self.quadrature.sum()
        ids = np.arange(TOKENS).reshape(SIDE, SIDE)
        a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
        b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
        self.inner_edges = np.stack((np.r_[a, b], np.r_[b, a]))
        self.border = ((ids[:, -1], ids[:, 0]), (ids[-1], ids[0]))
        self.morph = self.tokens.mean(axis=1)

    def tile(self, members, contextual):
        # Halo tokens supply the single neighbor update for selected spots.
        members = np.asarray(members)
        selected = members.ravel()
        keep = set(selected.tolist())
        if contextual:
            keep.update(j for i in selected for j in self.adjacent[i])
        ordered = np.r_[selected, sorted(keep.difference(selected))].astype(int)
        xy = ((self.xy[ordered, None] - self.origin + self.token_xy * self.crop) / self.spacing
              ).reshape(-1, 2).astype(np.float32)
        edges = np.empty((2, 0), dtype=np.int64)
        if contextual:
            local = {i: k for k, i in enumerate(ordered)}
            edges = (self.inner_edges[:, None, :] + np.arange(len(selected))[None, :, None] * TOKENS).reshape(2, -1)
            links = []
            for i, k in local.items():
                for j in self.adjacent[i]:
                    if j <= i or j not in local:
                        continue
                    if k >= len(selected) and local[j] >= len(selected):
                        continue
                    delta = self.xy[j] - self.xy[i]
                    axis = int(np.argmax(np.abs(delta)))
                    a, b = self.border[axis]
                    if delta[axis] < 0:
                        a, b = b, a
                    a, b = a + k * TOKENS, b + local[j] * TOKENS
                    links.append(np.stack((np.r_[a, b], np.r_[b, a])))
            if links:
                edges = np.concatenate([edges, *links], axis=1)
        capture = CaptureIntegral.tiled(len(selected), self.quadrature)
        groups = np.arange(members.size).reshape(members.shape)
        return self.tokens[ordered].reshape(-1, FEATURES), xy, edges, capture, groups

    def subset(self, row, name):
        return Histology(name, self.patient, self.xy[row], self.grid[row], self.tokens[row],
                         self.crop, self.diameter, self.hexagonal)


@dataclass
class SpatialSource:
    he: Histology
    genes: tuple
    counts: object
    provenance: dict

    def open_counts(self):
        rows = self.counts()
        require(rows.shape == (len(self.he.xy), len(self.genes)), f"{self.he.name}: RNA/HE alignment")
        return rows


def read_token_member(archive, name, ids, xy, weight, image, crop, axes):
    with archive.open(name + "/identity.npy") as f:
        identity = json.loads(np.lib.format.read_array(f, allow_pickle=False).item())
    require(identity == dict(format="kaiko-vitb16-224-patch-fp16-v1", crop=crop, image=image,
                             weight=weight, spots=ids.tolist(), xy=xy.tolist()),
            f"{name}: frozen token identity differs from source")
    result = np.empty((len(ids), TOKENS, axes.shape[1]), dtype=np.float16)
    with archive.open(name + "/tokens.npy") as f:
        version = np.lib.format.read_magic(f)
        require(version in ((1, 0), (2, 0)), f"{name}: NPY version")
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(f)
        require(shape == (len(ids), TOKENS, 768) and dtype == np.dtype("<f2") and not fortran,
                f"{name}: invalid frozen token member")
        for start in range(0, len(ids), 24):
            stop = min(start + 24, len(ids))
            raw = f.read((stop - start) * TOKENS * 768 * dtype.itemsize)
            result[start:stop] = compact_tokens(np.frombuffer(raw, dtype).reshape(-1, TOKENS, 768), axes)
        require(not f.read(1), f"{name}: trailing token data")
    return result


def paths_for(manifest):
    st, her = (manifest["datasets"][k] for k in ("STNet", "HER2ST"))
    return (st, her, ROOT / st["counts_dir"], ROOT / st["kaiko_embeddings_dir"],
            ROOT / her["kaiko_embeddings_dir"])


def archive_for(cohort, embed_dir):
    return embed_dir.parent / f"{cohort.lower()}_kaiko_patch_moments.npz"


def breast_crosswalk(manifest):
    geo = ROOT / manifest["datasets"]["molecular_reference"]["geo_gse96583_batch2"]
    path = geo / "GSE96583_batch2.genes.tsv.gz"
    record, = [row for row in read_json(geo / "metadata_acquisition.json")["records"] if row["file"] == path.name]
    require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], "P3 gene crosswalk checksum")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        pairs = list(csv.reader(handle, delimiter="\t"))
    ids, symbols = (Counter(column) for column in zip(*pairs))
    return {symbol: gene for gene, symbol in pairs if ids[gene] == symbols[symbol] == 1}, record["sha256"]


def external_header(path, folder, name, crosswalk):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        observed = tuple(next(csv.reader(f, delimiter="\t"))[1:])
    if name != "B1":
        require(list(observed) == read_json(folder / f"{name}_gene_header.json"), f"{name}: assay header")
    canonical = tuple(crosswalk.get(symbol, f"HER2ST_SYMBOL:{symbol}") for symbol in observed)
    require(len(set(canonical)) == len(observed), f"{name}: ambiguous canonical gene IDs")
    return observed, canonical


def load_breast(manifest):
    st, her, counts_dir, st_embed, her_embed = paths_for(manifest)
    axes = projection()
    training, external = [], []
    with ZipFile(archive_for("STNet", st_embed)) as archive:
        for path in sorted(counts_dir.glob("*/counts.json")):
            row = read_json(path)
            name, patient = path.parent.name, row["patient"]
            with np.load(st_embed / (name + ".npz"), allow_pickle=False) as f:
                ids, xy, grid = (f[key] for key in ("spot_ids", "xy", "grid_row_col"))
                weight = json.loads(f["provenance_json"].item())["model_weight_local_sha256"]
                require(str(f["patient_id"].item()) == patient and str(f["section_id"].item()) == name,
                        f"{name}: frozen donor/section identity")
            require(ids.tolist() == row["retained_spot_ids"] and name == row["section"]
                    and patient == name.split("_")[0], f"{name}: STNet row identity")
            image, = [r for r in row["raw_source_files"] if r["role"] == "histology_image"]
            tokens = read_token_member(archive, name, ids, xy, weight, image["sha256"], 224, axes)
            count_path = path.with_suffix(".npy")

            def counts(path=count_path, meta=row):
                require(path.stat().st_size == meta["npy_bytes"] and sha256(path) == meta["npy_sha256"],
                        f"{path}: native count checksum")
                y = np.load(path, mmap_mode="r", allow_pickle=False)
                require(y.shape == tuple(meta["shape"]) and y.dtype == np.uint32, f"{path}: count format")
                return y

            source = Histology(name, patient, xy, grid, tokens, 224)
            training.append(SpatialSource(source, tuple(row["gene_ids"]), counts,
                                          dict(weight_sha256=weight, image_sha256=image["sha256"],
                                               count_sha256=row["npy_sha256"])))
    require(len(training) == st["slides_expected"]
            and len({s.he.patient for s in training}) == st["patients_expected"], "STNet inventory")
    receipts = read_json(her_embed / "receipt.json")
    crosswalk, crosswalk_hash = breast_crosswalk(manifest)
    donors = {s.he.patient for s in training}
    known_images = {s.provenance["image_sha256"] for s in training}
    with ZipFile(archive_for("HER2ST", her_embed)) as archive:
        for name in EXTERNAL:
            record, = [r for r in receipts["sections"] if r["section"] == name]
            folder = ROOT / her["b1_raw_dir"] if name == "B1" else ROOT / her["raw_sections_dir"] / name
            image, = folder.glob("*.jpg")
            patient = re.search(r"\d{4,}", image.name).group()
            require(f"BC{patient}" not in donors and record["image_sha256"] not in known_images
                    and not list((ROOT / st["raw_dir"]).glob(f"HE_*{patient}_*.jpg")),
                    f"{name}: potential STNet donor overlap")
            embed = her_embed / f"{name}.npz"
            require(sha256(embed) == record["array_sha256"] and sha256(image) == record["image_sha256"],
                    f"{name}: frozen array or image checksum")
            with np.load(embed, allow_pickle=False) as f:
                ids, xy, grid = (f[key] for key in ("spot_ids", "pixel_xy", "grid_xy"))
            count_path = folder / f"{name}.tsv.gz"
            header, genes = external_header(count_path, folder, name, crosswalk)
            crop = record["crop_side_pixels"]
            tokens = read_token_member(archive, name, ids, xy, receipts["weight_sha256"],
                                       record["image_sha256"], crop, axes)

            def counts(path=count_path, expected=header, order=tuple(ids)):
                observed, raw_ids, values = read_tsv_counts(path)
                require(observed == expected and set(raw_ids) <= set(order), f"{path}: HER2ST count alignment")
                out = np.full((len(order), len(expected)), -1, dtype=np.int64)
                lookup = {key: i for i, key in enumerate(order)}
                out[[lookup[i] for i in raw_ids]] = values
                return out

            source = Histology(name, patient, xy, grid, tokens, crop)
            external.append(SpatialSource(source, genes, counts,
                                          dict(weight_sha256=receipts["weight_sha256"],
                                               image_sha256=record["image_sha256"],
                                               crosswalk_sha256=crosswalk_hash)))
    require(len({s.he.patient for s in external}) == len(EXTERNAL), "HER2ST external donor identity")
    require(len({s.provenance["weight_sha256"] for s in training + external}) == 1,
            "Frozen Kaiko checkpoint differs by cohort")
    return training, external


def no2a_paths():
    files = {k: LUAD_DIR / ("visium_no2a_" + suffix) for k, (suffix, _) in LUAD_FILES.items()}
    missing = [str(p.relative_to(ROOT)) for p in files.values() if not p.is_file()]
    if missing:
        return None, dict(status="skipped", missing=missing)
    for key, path in files.items():
        require(sha256(path) == LUAD_FILES[key][1], f"No_2A {key}: SHA-256 mismatch")
    return files, dict(status="verified", sha256={k: x[1] for k, x in LUAD_FILES.items()})


def freeze_luad(manifest, image, xy, crop, barcodes, device):
    import warnings
    from PIL import Image

    weight = ROOT / manifest["encoders"]["kaiko_vitb16"]["weights"]
    identity = dict(image=LUAD_FILES["image"][1], matrix=LUAD_FILES["matrix"][1],
                    coordinates=LUAD_FILES["coordinates"][1], scale=LUAD_FILES["scale"][1],
                    crop=crop, weights=sha256(weight), preprocess="kaiko-rgb-minus1-plus1-qr64-v2")
    sys.path.insert(0, str(ROOT / "data/runtime/b13_pkgs"))
    try:
        import timm
    finally:
        sys.path.pop(0)
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.eval().requires_grad_(False).to(device=device, dtype=dtype)
    axes = torch.as_tensor(projection(), device=device)
    tokens = np.empty((len(barcodes), TOKENS, FEATURES), dtype=np.float16)
    with Image.open(image) as im, torch.inference_mode():
        im = im.convert("RGB")
        batch = 24 if device.type == "cuda" else 8
        for start in range(0, len(xy), batch):
            crops = []
            for x, y in xy[start:start + batch]:
                require(0 <= x < im.width and 0 <= y < im.height, "No_2A pixel coordinate outside image")
                left, top = int(round(x)) - crop // 2, int(round(y)) - crop // 2
                # Extend boundary pixels for captures touching the registered crop extent.
                pad = max(0, -left, -top, left + crop - im.width, top + crop - im.height)
                if pad:
                    section = np.asarray(im.crop((max(left, 0), max(top, 0), min(left + crop, im.width),
                                                  min(top + crop, im.height))))
                    section = np.pad(section, ((max(-top, 0), max(top + crop - im.height, 0)),
                                               (max(-left, 0), max(left + crop - im.width, 0)), (0, 0)),
                                     mode="edge")
                    patch = Image.fromarray(section)
                else:
                    patch = im.crop((left, top, left + crop, top + crop))
                crops.append(np.asarray(patch.resize((224, 224), Image.Resampling.BICUBIC)))
            rgb = torch.as_tensor(np.stack(crops), device=device).permute(0, 3, 1, 2).to(dtype)
            raw = model.forward_features(rgb.div_(127.5).sub_(1))
            require(raw.shape == (len(crops), 197, 768), "Unexpected Kaiko token dimensions")
            compact = raw[:, 1:].float() @ axes
            tokens[start:start + len(crops)] = compact.cpu().numpy()
    return tokens, identity


def load_luad(manifest, files, device):
    import h5py
    from scipy.sparse import csr_matrix

    with h5py.File(files["matrix"], "r") as f:
        group = f["matrix"]
        shape = tuple(group["shape"][:])
        require(shape == (17943, 2575), "No_2A filtered matrix shape")
        barcodes = group["barcodes"].asstr()[:].tolist()
        features = group["features"]
        genes = features["id"].asstr()[:]
        gene_expression = features["feature_type"].asstr()[:] == "Gene Expression"
    multiplicity = Counter(genes[gene_expression])
    cols = np.flatnonzero(gene_expression & np.array([multiplicity[x] == 1 for x in genes]))
    with files["coordinates"].open(encoding="utf-8", newline="") as f:
        coords = {row[0]: [int(x) for x in row[1:]] for row in csv.reader(f)}
    aligned = np.array([coords[key] for key in barcodes])
    require(np.all(aligned[:, 0] == 1) and len(set(barcodes)) == len(barcodes), "No_2A barcode and tissue join")
    scales = read_json(files["scale"])
    scale = scales["tissue_hires_scalef"]
    diameter = scales["spot_diameter_fullres"] * scale
    xy = aligned[:, [4, 3]] * scale
    crop = max(2, round(2 * diameter))
    tokens, identity = freeze_luad(manifest, files["image"], xy, crop, barcodes, device)
    codes = (xy[:, 0] >= np.median(xy[:, 0])) + 2 * (xy[:, 1] >= np.median(xy[:, 1]))
    blocks = []
    for code in range(4):
        rows = np.flatnonzero(codes == code)
        he = Histology(f"No_2A_Q{code + 1}", "No_2A", xy[rows], aligned[rows, 1:3],
                       tokens[rows], crop, diameter, True)

        def counts(rows=rows):
            with h5py.File(files["matrix"], "r") as f:
                group = f["matrix"]
                values = group["data"][:]
                require(np.issubdtype(values.dtype, np.integer) and np.all(values >= 0), "No_2A native counts")
                sparse = csr_matrix((values, group["indices"][:], group["indptr"][:]), shape=shape[::-1])
                return sparse[rows][:, cols].toarray()

        blocks.append(SpatialSource(he, tuple(genes[cols]), counts, identity))
    return blocks


@dataclass(frozen=True)
class CoarseSlide:
    he: Histology
    groups: np.ndarray
    counts: np.ndarray

    def __post_init__(self):
        require(self.groups.shape == self.he.groups.shape and np.array_equal(self.groups, self.he.groups)
                and self.counts.ndim == 2 and len(self.counts) == len(self.groups)
                and self.counts.dtype == np.int64 and np.all(self.counts >= 0),
                f"{self.he.name}: invalid coarse supervision")


def panel_fit(sources, allowed, rank_cache):
    totals, n = defaultdict(float), Counter()
    for source in sources:
        groups = source.he.groups
        if not len(groups):
            continue
        if source.he.name not in rank_cache:
            y = source.open_counts()
            lookup = {g: i for i, g in enumerate(source.genes)}
            columns = np.array([lookup[g] for g in allowed])
            rank_cache[source.he.name] = np.concatenate([
                coarse_targets(y, groups, part).sum(0) for part in np.array_split(columns, 16)
            ])
        totals[source.he.patient] += rank_cache[source.he.name]
        n[source.he.patient] += groups.size
    score = np.mean([total / n[p] for p, total in sorted(totals.items())], axis=0)
    require(np.count_nonzero(score > 0) >= 250, "Fewer than 250 observed training coarse genes")
    return tuple(np.asarray(allowed)[np.argsort(-score, kind="stable")[:250]])


def columns_for(source, panel):
    where = {g: i for i, g in enumerate(source.genes)}
    return np.array([where[g] for g in panel])


def training_labels(sources, panel):
    output = []
    for source in sources:
        groups = source.he.groups
        if len(groups):
            counts = coarse_targets(source.open_counts(), groups, columns_for(source, panel))
            output.append(CoarseSlide(source.he, groups, counts))
    require(bool(output), "No complete training groups")
    return output


def reference_dictionary(counts, seed):
    from sklearn.decomposition import NMF

    positive = counts.sum(axis=1) > 0
    fractions = counts[positive] / counts[positive].sum(axis=1, keepdims=True)
    model = NMF(n_components=8, init="nndsvda", random_state=seed, max_iter=500, tol=1e-4)
    model.fit(fractions)
    spectra = model.components_ + 1e-6
    spectra /= spectra.sum(axis=1, keepdims=True)
    return spectra, dict(components=len(spectra), iterations=model.n_iter_,
                         reconstruction_error=float(model.reconstruction_err_))


def spectral_programs(counts, size):
    log_counts = np.log1p(counts / size)
    log_counts -= log_counts.mean(axis=0)
    _, axes = np.linalg.eigh(log_counts.T @ log_counts)
    top = axes[:, -8:][:, ::-1].copy()
    top *= np.sign(top[np.abs(top).argmax(axis=0), np.arange(8)])
    return top


def fit_spatial(rows, args, device, training_sections=None):
    labels = np.concatenate([r.counts for r in rows])
    morphology = np.concatenate([r.he.morph[r.groups] for r in rows]).astype(np.float32)
    per_patient = Counter()
    for row in rows:
        per_patient[row.he.patient] += len(row.groups)
    group_weights = np.concatenate([np.full(len(r.groups), 1 / per_patient[r.he.patient]) for r in rows])
    models = {
        name: CoarseRidgeBaseline(uniform).fit(morphology, labels, group_weights)
        for name, uniform in (("Uniform_Split", True), ("Coarse_Broadcast_Ridge", False))
    }
    spectra, diagnostics = reference_dictionary(labels, args.seed)
    token_center, token_whitening, token_count = fit_morphology_pca(
        [row.he for row in rows] if training_sections is None else training_sections, args.seed)
    genes = labels.shape[1]
    priors = np.average(labels, weights=group_weights, axis=0) / rows[0].groups.shape[1]
    schedule = [(row, start) for row in rows for start in range(0, len(row.groups), args.batch_groups)]
    calibration = {}
    for name in NEURAL_E5:
        torch.manual_seed(args.seed)
        contextual = name.startswith("HELIX")
        factorized = contextual and name != "HELIX_B_NoFactorization"
        boundary = contextual and name != "HELIX_B_NoBoundarySmooth"
        if contextual:
            decoder = OrthogonalPrototypeResidualDecoder(128, spectra) if factorized else None
            model = PhysicalSubSpotFieldV2(FEATURES, genes, decoder=decoder, boundary=boundary, seed=args.seed)
        else:
            model = CoarseAggregateBaseline(FEATURES, genes, deepsets=name.startswith("DeepSpot"))
        model.register_buffer("token_center", torch.from_numpy(token_center))
        model.register_buffer("token_whitening", torch.from_numpy(token_whitening))
        model.register_buffer("rate_scale", torch.as_tensor(float(priors.sum()) if factorized else
                                                            priors.clip(1e-3), dtype=torch.float32))
        model.register_parameter("log_phi", torch.nn.Parameter(torch.full((genes,), 1.6094379)))
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
        random = np.random.default_rng(args.seed)
        for _ in range(args.epochs):
            for index in random.permutation(len(schedule)):
                row, start = schedule[index]
                groups = row.groups[start:start + args.batch_groups]
                batch = make_batch(row.he, groups, contextual, device, model)
                y = torch.as_tensor(row.counts[start:start + len(groups)], device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                _, aggregate, smooth = model(*batch)
                phi = model.log_phi.clamp(-4, 8).exp()
                weight = len(groups) * len(labels) / (args.batch_groups * len(per_patient) *
                                                      per_patient[row.he.patient])
                loss = weight * (negative_binomial(y, aggregate.float(), phi) + .01 * smooth)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        if contextual:
            calibration[name] = calibrate_spatial(model, rows, args.batch_groups, device)
            model.calibration_tau = calibration[name]["tau"]
        models[name] = model.cpu()
    programs = spectral_programs(labels, rows[0].groups.shape[1])
    patient_libraries = defaultdict(list)
    for row in rows:
        patient_libraries[row.he.patient].append(row.counts.sum(axis=1))
    audit = dict(groups=len(labels), native_spots_supervised_individually=0, by_patient=dict(per_patient),
                 raw_shape=list(labels.shape), zero_fraction=float(np.mean(labels == 0)),
                 coarse_panel_library=distribution(labels.sum(1)), gene_max=int(labels.max()),
                 patient_coarse_panel_library={p: distribution(np.concatenate(v))
                                               for p, v in patient_libraries.items()},
                 dictionary=diagnostics, morphology_pca=dict(features=FEATURES, sampled_tokens=token_count),
                 calibration=dict(calibration, **{NO_CALIBRATION: dict(tau=1.)}))
    return models, programs, audit


def make_batch(he, groups, contextual, device, model):
    tokens, xy, edges, capture, groups = he.tile(groups, contextual)
    tokens = torch.as_tensor(tokens, device=device, dtype=torch.float32)
    if hasattr(model, "token_whitening"):
        tokens = (tokens - model.token_center) @ model.token_whitening
        tokens = tokens / tokens.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    return (tokens, torch.as_tensor(xy, device=device),
            torch.as_tensor(edges, device=device), capture, groups)


def super_coarse_groups(he, groups):
    centers = he.grid[groups[:, 0]]
    if not he.hexagonal:
        return fixed_groups(centers // 2)
    # Neighbor centers of the seven-spot hexagonal tiling have squared
    # distance 28 in (sqrt(3) * array_row, array_col) coordinates.
    lookup = {tuple(center): i for i, center in enumerate(centers)}
    offsets = [(dr, sign * dc) for dr, dc in ((1, 5), (2, 4), (3, 1)) for sign in (-1, 1)]
    used, selected = set(), []
    for i, (r, c) in enumerate(centers):
        if i in used:
            continue
        neighbors = [lookup[(r + dr, c + dc)] for dr, dc in offsets if (r + dr, c + dc) in lookup]
        available = sorted(j for j in neighbors if j not in used)
        if available:
            selected.append((i, available[0]))
            used.update(selected[-1])
    return np.asarray(selected, dtype=np.int64).reshape(-1, 2)


def calibrate_spatial(model, rows, batch_size, device):
    """Fit on coarse predictions and CoarseSlide counts exclusively."""
    estimates, areas, observed = [], [], []
    with torch.inference_mode():
        for row in rows:
            he, groups = row.he, row.groups
            parents = super_coarse_groups(he, groups)
            if not len(parents):
                continue
            selected = groups[parents.ravel()]
            predictions = []
            for start in range(0, len(selected), batch_size):
                batch = make_batch(he, selected[start:start + batch_size], True, device, model)
                predictions.append(model(*batch)[1].cpu().numpy())
            estimates.append(np.concatenate(predictions).reshape(*parents.shape, -1))
            areas.append(np.full(parents.shape, groups.shape[1] * he.quadrature.sum()))
            observed.append(row.counts[parents])
    require(bool(estimates), "No training super-coarse blocks for amplitude calibration")
    tau, loss = fit_amplitude(*map(np.concatenate, (estimates, areas, observed)))
    return dict(tau=tau, centered_log1p_mse=loss, parents=sum(map(len, estimates)))


def relative_mass(native, direct):
    value = float(np.max(np.abs(native - direct) / np.maximum(np.abs(direct), 1), initial=0))
    require(np.isfinite(value), "Nonfinite capture additivity error")
    return value


def predict_spatial(model, he, batch_size, device):
    if isinstance(model, CoarseRidgeBaseline):
        native = model.predict(he.morph.astype(np.float32), he.groups)
        if model.uniform and len(he.groups):
            totals = model.model.predict((he.morph[he.groups].astype(np.float32).mean(1) - model.center)
                                         / model.scale).clip(0)
        else:
            totals = native[he.groups].sum(axis=1)
        return native, relative_mass(native[he.groups].sum(axis=1), totals)
    contextual = isinstance(model, PhysicalSubSpotFieldV2)
    model.to(device)
    result = np.empty((len(he.xy), model.log_phi.numel()), dtype=np.float64)
    single = np.setdiff1d(np.arange(len(he.xy)), he.groups.ravel())[:, None]
    max_error = 0.
    total = np.zeros(result.shape[1])
    with torch.inference_mode():
        for part in (he.groups, single):
            for start in range(0, len(part), batch_size):
                member = part[start:start + batch_size]
                native, coarse, _, direct, whole = model(*make_batch(he, member, contextual, device, model), audit=True)
                result[member.ravel()] = native.cpu().numpy()
                total += whole.cpu().numpy()
                max_error = max(max_error, relative_mass(coarse.cpu().numpy(), direct.cpu().numpy()))
    max_error = max(max_error, relative_mass(result.sum(axis=0), total))
    model.cpu()
    require(np.isfinite(result).all() and np.all(result >= 0) and max_error < 1e-5,
            f"{he.name}: invalid output or failed capture additivity")
    return result, max_error


def calibrate_prediction(native, he, tau):
    calibrated = native.copy()
    mean = native[he.groups]
    area = np.full(he.groups.shape, he.quadrature.sum())
    calibrated[he.groups] = reallocate_amplitude(mean, area, tau)
    error = relative_mass(calibrated[he.groups].sum(axis=1), mean.sum(axis=1))
    require(error < 1e-14, f"{he.name}: amplitude calibration failed capture conservation")
    return calibrated, error


def rmse(a, b, axis=None):
    return np.sqrt(np.mean(np.square(a - b), axis=axis))


def pcc(a, b, axis=None):
    if axis is None:
        a, b = a.ravel(), b.ravel()
    a, b = a - a.mean(axis=axis, keepdims=True), b - b.mean(axis=axis, keepdims=True)
    den = np.sqrt(np.square(a).sum(axis=axis) * np.square(b).sum(axis=axis))
    value = np.divide((a * b).sum(axis=axis), den, out=np.full_like(den, np.nan), where=den > 1e-15)
    return float(value) if axis is None and np.isfinite(value) else (None if axis is None else value)


def panel_cpm(counts):
    return np.log1p(1e6 * counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-30))


def score_spatial(prediction, y, groups, programs, panel, mass):
    mask = np.all(y >= 0, axis=1)
    require(mask.any(), "No paired native truth")
    measured, predicted = np.log1p(y[mask]), np.log1p(prediction[mask])
    groups = groups[mask[groups].all(axis=1)]
    result = dict(paired_spots=int(mask.sum()), scored_complete_groups=len(groups),
                  log1p_raw_rmse=float(rmse(predicted, measured)),
                  log1p_cpm_rmse=float(rmse(panel_cpm(prediction[mask]), panel_cpm(y[mask]))),
                  conservation_relative_error=mass,
                  per_gene_log1p_raw_rmse=dict(zip(panel, rmse(predicted, measured, axis=0).tolist())))
    if not len(groups):
        return result
    a, b = np.log1p(prediction[groups]), np.log1p(y[groups])
    a = (a - a.mean(axis=1, keepdims=True)).reshape(-1, len(panel))
    b = (b - b.mean(axis=1, keepdims=True)).reshape(-1, len(panel))
    a[np.abs(a) < 1e-14] = 0
    pa, pb = a @ programs, b @ programs
    program_pcc = [float(x) if np.isfinite(x) else None for x in pcc(pa, pb, axis=0)]
    gene_pcc = [float(x) if np.isfinite(x) else None for x in pcc(a, b, axis=0)]
    defined = [x for x in program_pcc if x is not None]
    return dict(result, within_pcc=pcc(a, b), within_rmse=float(rmse(a, b)),
                top8_within_pcc=float(np.mean(defined)) if defined else None,
                top8_program_pcc=program_pcc,
                per_gene_within_pcc=dict(zip(panel, gene_pcc)),
                per_gene_within_rmse=dict(zip(panel, rmse(a, b, axis=0).tolist())))


E5_METRICS = ("within_pcc", "within_rmse", "top8_within_pcc",
              "log1p_raw_rmse", "log1p_cpm_rmse", "conservation_relative_error")


def average_metrics(rows, metrics):
    return {key: (float((max if key == "conservation_relative_error" else np.mean)(values))
                  if (values := [r[key] for r in rows if r.get(key) is not None]) else None)
            for key in metrics}


def macro_e5(folds, unit):
    grouped = defaultdict(lambda: defaultdict(list))
    for fold in folds:
        for row in fold["held"]:
            for name, score in row["models"].items():
                grouped[row[unit]][name].append(score)
    by_unit = {key: {model: average_metrics(rows, E5_METRICS) for model, rows in models.items()}
               for key, models in grouped.items()}
    return dict(by_unit=by_unit, macro={model: average_metrics([v[model] for v in by_unit.values()], E5_METRICS)
                                       for model in next(iter(by_unit.values()))})


def spatial_fold(training, query, allowed, cache, args, device, name):
    print(f"E5 {name}: {len(training)} training sections, {len(query)} held sections", flush=True)
    panel = panel_fit(training, allowed, cache)
    labels = training_labels(training, panel)
    models, programs, training_audit = fit_spatial(labels, args, device, [source.he for source in training])
    held = []
    for source in query:
        he = source.he
        predictions = {}
        calibration_errors = {}
        for model_name, model in models.items():
            native, mass = predict_spatial(model, he, args.batch_groups, device)
            if model_name == FULL:
                raw = native, mass
            if hasattr(model, "calibration_tau") and len(he.groups):
                native, error = calibrate_prediction(native, he, model.calibration_tau)
                calibration_errors[model_name] = error
                mass = max(mass, error)
            predictions[model_name] = native, mass
            if model_name == FULL:
                predictions[NO_CALIBRATION] = raw
        truth = source.open_counts()
        cols = columns_for(source, panel)
        labels_to_score = truth[:, cols]
        measured = labels_to_score[np.all(labels_to_score >= 0, axis=1)]
        held.append(dict(section=he.name, patient=he.patient, native_spots=len(he.xy),
                         predicted_spots=len(he.xy), truth_shape=list(truth.shape),
                         zero_fraction=float(np.mean(measured == 0)),
                         panel_library=distribution(measured.sum(1)), panel_count_max=int(measured.max()),
                         calibration_relative_mass_error=calibration_errors,
                         models={k: score_spatial(x, labels_to_score, he.groups, programs, panel, mass)
                                 for k, (x, mass) in predictions.items()}))
    return dict(name=name, train_patients=sorted({s.he.patient for s in training}), held=held,
                training=training_audit, panel=list(panel), program_loadings=programs.tolist())


def run_e5(manifest, args, device):
    from virtualst.baselines.models import grouped_folds

    luad_files, luad = no2a_paths()
    if luad_files:
        unavailable = [x for x in ("h5py", "torchvision") if find_spec(x) is None]
        if unavailable:
            luad.update(status="skipped", missing_dependencies=unavailable)
            luad_files = None
            print("No_2A skipped due to missing packages " + ", ".join(unavailable), flush=True)
    stnet, external = load_breast(manifest)
    allowed = sorted(set.intersection(*(set(s.genes) for s in stnet + external)))
    cache = {}
    folds = []
    for index, (train, test) in enumerate(grouped_folds([s.he.patient for s in stnet], 5, args.seed), 1):
        folded = [[s for s in stnet if s.he.patient in part] for part in (train, test)]
        folds.append(spatial_fold(*folded, allowed, cache, args, device, f"STNet_{index}"))
    ext = spatial_fold(stnet, external, allowed, cache, args, device, "HER2ST_A1_D1")
    provenance = {s.he.name: s.provenance for s in stnet + external}
    del stnet, external
    if luad_files:
        blocks = load_luad(manifest, luad_files, device)
        allowed = sorted(blocks[0].genes)
        cache = {}
        quadrants = [spatial_fold([s for s in blocks if s is not held], [held],
                                  allowed, cache, args, device, held.he.name) for held in blocks]
        luad.update(status="complete", folds=quadrants, **macro_e5(quadrants, "section"))
        provenance["No_2A"] = blocks[0].provenance
    return dict(STNet=dict(folds=folds, **macro_e5(folds, "patient")),
                HER2ST=dict(folds=[ext], **macro_e5([ext], "patient")), No_2A=luad, provenance=provenance)


def p3_protocol():
    # The existing CPU entry point sets CUDA and thread environment at import.
    keys = ("CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    previous = {key: os.environ.get(key) for key in keys}
    paths = sys.path[:]
    try:
        return runpy.run_path(str(ROOT / "scripts/08_pilot_p3_double_contrast.py"))
    finally:
        sys.path[:] = paths
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def unit_rows(counts):
    total = counts.sum(axis=-1, keepdims=True)
    return counts / np.where(total > 0, total, 1)


def sampled_endpoints(p3, cells, groups, target, replicates, rng):
    samples = [rng.choice(group, size=16 if j // 2 == target else 4, replace=True)
               for _ in range(replicates) for j, group in enumerate(groups)]
    return p3["pool"](cells, samples)


def mix_profiles(profiles, pi, state, back_weights, back_state, target):
    n_types = profiles.shape[-3]
    background = np.arange(n_types) != target
    mix = np.empty((*pi.shape, n_types))
    mix[..., background] = (1 - pi[..., None]) * back_weights
    mix[..., target] = pi
    all_states = np.empty_like(mix)
    all_states[..., background] = back_state
    all_states[..., target] = state
    lo, hi = profiles[..., 0, :], profiles[..., 1, :]
    return np.einsum("...t,...tg->...g", mix, lo + all_states[..., None] * (hi - lo))


def e6_profiles(sampled, design, shape):
    counts = sampled[:, design].toarray().astype(np.float64)
    depth = counts.sum(axis=1)
    require(np.all(depth > 0), "P3 mixture has zero design-panel library")
    return (counts / depth[:, None]).reshape(*shape, len(design)), depth


def factorial_holdout(sampled, design, types, target, rng):
    regions, reps = 32, 8
    profiles, depth = e6_profiles(sampled, design, (regions, reps, types, 2))
    lo, hi = rng.uniform(.08, .18, regions), rng.uniform(.55, .80, regions)
    background = rng.dirichlet(np.full(types - 1, .7), (regions, reps))
    states = rng.uniform(.05, .95, (regions, reps, types - 1))
    samples = [mix_profiles(profiles, np.broadcast_to(pi[:, None], (regions, reps)), state,
                            background, states, target)
               for pi, state in ((lo, .15), (lo, .85), (hi, .15), (hi, .85))]
    return np.stack(samples, axis=1), depth, np.stack((lo, lo, hi, hi), axis=1)


def sentinel_truth(sampled, validation, target, n_types, depth, ref, n_ifn):
    counts = (sampled[:, validation].toarray() / depth[:, None]).reshape(32, 8, n_types, 2, -1)
    counts = counts[:, :, target]
    measured = [unit_rows(((1 - s) * counts[:, :, 0] + s * counts[:, :, 1]).sum(axis=1))[:, :n_ifn]
                for s in (.15, .85)]
    by_gene = np.stack(measured * 2, axis=1)
    lo, hi = ref.sum(axis=-1)
    require(abs(hi - lo) > 1e-8, "No training sentinel state contrast")
    return (by_gene.sum(axis=-1) - lo) / (hi - lo), by_gene


def make_e6_model(name, anchors, args, device):
    from torch import nn

    class MolecularModel(nn.Module):
        def __init__(self):
            super().__init__()
            genes = len(anchors[2])
            self.encoder = nn.Sequential(nn.Linear(genes, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
            if name == NAIVE:
                self.dec = nn.Linear(64, genes)
                self.state = nn.Linear(64, 1)
            else:
                self.dec = ExactDoubleContrastStateField(64, *anchors, amplitude=2.)

        def forward(self, x):
            h = self.encoder((x * 1000).log1p())
            if name == NAIVE:
                return self.dec(h).double().softmax(-1), self.state(h).sigmoid(), None
            rate, residual, state, _ = self.dec(h, mode="exp", diagnostics=True)
            return rate, state, residual

    torch.manual_seed(args.seed)
    return MolecularModel().to(device)


def fit_molecular(name, profiles, query, anchors, target, args, device):
    model = make_e6_model(name, anchors, args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    rng = np.random.default_rng(args.seed)
    donors, samples, types = profiles.shape[:3]
    batch = 96
    for _ in range(args.e6_comparator_steps):
        source = profiles[rng.integers(donors, size=batch), rng.integers(samples, size=batch)]
        pi = rng.uniform(.08, .80, batch)
        state = rng.uniform(.05, .95, batch)
        values = mix_profiles(source, pi, state, rng.dirichlet(np.full(types - 1, .7), batch),
                              rng.uniform(.05, .95, (batch, types - 1)), target)
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        y = torch.as_tensor(state, dtype=torch.float64, device=device)
        opt.zero_grad(set_to_none=True)
        rate, z, _ = model(x)
        mass = rate.sum(dim=-1, keepdim=True)
        spectrum = rate / mass
        state_head = z[:, 0 if name == NAIVE else target]
        cross_entropy = -(x * spectrum.clamp_min(1e-30).log()).sum(-1).mean()
        loss = cross_entropy + (state_head - y).square().mean() + (mass - 1).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    rates, states, residual_max = [], [], 0.
    with torch.inference_mode():
        for x in np.array_split(query.reshape(-1, query.shape[-1]), 16):
            rate, state, residual = model(torch.as_tensor(x, dtype=torch.float32, device=device))
            require(torch.isfinite(rate).all() and torch.isfinite(state).all(), f"{name}: nonfinite prediction")
            rates.append(rate.cpu().numpy())
            states.append(state[:, 0 if name == NAIVE else target].cpu().numpy())
            if residual is not None:
                value = float(residual.cpu())
                require(np.isfinite(value), f"{name}: nonfinite contrast residual")
                residual_max = max(residual_max, value)
    mixed = np.concatenate(rates).reshape(query.shape).mean(axis=2)
    raw_heads = np.concatenate(states).reshape(query.shape[:3]).mean(axis=2)
    return mixed, raw_heads, residual_max if name != NAIVE else None


def paired_regions(profiles, target, rng):
    regions, spots = 24, 8
    donors, samples, types = profiles.shape[:3]
    source = profiles[rng.integers(donors, size=(regions, 1)),
                      rng.integers(samples, size=(regions, spots))]
    pi_lo, pi_hi = rng.uniform(.08, .20, regions), rng.uniform(.55, .80, regions)
    z_lo, z_hi = np.sort(rng.uniform(.05, .95, (regions, 2)), axis=1).T
    weights = rng.dirichlet(np.full(types - 1, .7), (regions, spots))
    other = rng.uniform(.05, .95, (regions, spots, types - 1))
    pi = np.stack((pi_lo, pi_lo, pi_hi, pi_hi), axis=1)
    state = np.stack((z_lo, z_hi, z_lo, z_hi), axis=1)
    others = np.delete(source, target, axis=2)
    background = np.einsum("rst,rstg->rsg", weights,
                           others[..., 0, :] + other[..., None] * (others[..., 1, :] - others[..., 0, :]))
    lo, hi = source[:, :, target].transpose(2, 0, 1, 3)
    target_rate = lo[:, None] + state[..., None, None] * (hi - lo)[:, None]
    share = pi[..., None, None]
    return (1 - share) * background[:, None] + share * target_rate, pi, state


def fit_projective(profiles, query, anchors, basis, target, args, device):
    torch.manual_seed(args.seed)
    model = ProjectiveInvariantStateModel(basis, *anchors, target).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.e6_steps)
    contrasts = model.field.constraints[:, 1:]
    c, d = contrasts.unbind(dim=1)
    rng = np.random.default_rng(args.seed)
    for _ in range(args.e6_steps):
        x, pi, state = (torch.as_tensor(value, device=device, dtype=torch.float64)
                        for value in paired_regions(profiles, target, rng))
        opt.zero_grad(set_to_none=True)
        rate, _, share, _ = model(x.flatten(0, 2))
        spectrum = rate.reshape_as(x)
        pooled = spectrum.mean(dim=2)
        z = (pooled @ c) / (pooled @ d).clamp_min(1e-6)
        weight = (x.mean(dim=2) @ d).clamp(.02, 1.)
        absolute = (weight * (z - state).square()).mean()
        invariant = (z[:, 2:] - z[:, :2]).square().mean()
        delta = ((z[:, 1::2] - z[:, ::2]) - (state[:, 1::2] - state[:, ::2])).square().mean()
        cross_entropy = -(x * spectrum.clamp_min(1e-30).log()).sum(dim=-1).mean()
        target_share = share[:, target].reshape(x.shape[:3])
        abundance = (target_share - pi[..., None]).square().mean()
        (absolute + 2 * invariant + delta + .25 * cross_entropy + .50 * abundance).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        decay.step()
    residual_max = 0.
    signals = []
    model.eval()
    with torch.inference_mode():
        for part in np.array_split(query, 16):
            x = torch.as_tensor(part, dtype=torch.float64, device=device)
            rate, state, _, residual = model(x.flatten(0, 2), diagnostics=True)
            require(torch.isfinite(rate).all() and torch.isfinite(state).all(), f"{EXACT}: nonfinite prediction")
            signals.append((rate.reshape_as(x).mean(dim=2) @ contrasts).cpu().numpy())
            residual_max = max(residual_max, float(residual))
    return np.concatenate(signals), residual_max


def e6_metrics(pred, truth, covered):
    flat = np.arange(truth.size).reshape(truth.shape)
    result = dict(all_rmse=float(rmse(pred[covered], truth[covered])),
                  all_pearson=pcc(pred[covered], truth[covered]))
    for label, indices in (("same_state_abundance_change", [[0, 2], [1, 3]]),
                           ("same_abundance_state_change", [[0, 1], [2, 3]])):
        pair = flat[:, indices].reshape(-1, 2)
        pair = pair[covered.ravel()[pair].all(axis=1)]
        pa, pb = pred.ravel()[pair[:, 1]] - pred.ravel()[pair[:, 0]], truth.ravel()[pair[:, 1]] - truth.ravel()[pair[:, 0]]
        result[label + "_rmse"] = float(rmse(pa, pb)) if len(pair) else None
        result[label + "_n_pairs"] = len(pair)
        if label == "same_abundance_state_change":
            supported = np.abs(pb) > 1e-12
            result["direction_accuracy"] = float((1 + (np.sign(pa[supported]) *
                                                       np.sign(pb[supported])).mean()) / 2) if supported.any() else None
    return result


E6_METRICS = ("same_state_abundance_change_rmse", "same_abundance_state_change_rmse",
              "all_pearson", "direction_accuracy", "all_rmse")


def run_e6(manifest, args, device):
    from virtualst.pilots.p3_double_contrast_state import disjoint, ratio, solve_contrasts

    p3 = p3_protocol()
    folder = ROOT / manifest["datasets"]["molecular_reference"]["geo_gse96583_batch2"]
    gene_map, cells, donors, types, groups, audit = p3["load_pbmc"](folder)
    st, _, counts_dir, _, _ = paths_for(manifest)
    sections = list(counts_dir.glob("*/counts.json"))
    require(len(sections) == st["slides_expected"], "STNet P3 panel header inventory")
    allowed = set.intersection(*(set(read_json(path)["gene_ids"]) for path in sections))
    ensembl, symbols = np.asarray(gene_map).T
    require(len(np.unique(ensembl)) == len(ensembl), "GSE96583 Ensembl IDs must be unique")
    validation_symbols = p3["IFN"] + p3["PBMC_CONTROLS"]
    validated = [np.flatnonzero(symbols == sym) for sym in validation_symbols]
    require(all(len(idx) == 1 for idx in validated), "GSE96583 sentinel symbol crosswalk is ambiguous")
    validation = [int(idx[0]) for idx in validated]
    validation_set = set(validation)
    design_allowed = np.array([i for i, gene in enumerate(ensembl) if gene in allowed and i not in validation_set])
    target = types.index(p3["TARGET"])
    pooled = p3["pool"](cells, [g for ds in groups for g in ds]).toarray().reshape(len(donors), len(types), 2, -1)
    n_ifn = len(p3["IFN"])
    folds = []
    for held, donor in enumerate(donors):
        print(f"E6 held donor {donor}", flush=True)
        train = np.arange(len(donors)) != held
        train_counts = pooled[train]
        totals = train_counts.sum(axis=(0, 1, 2))[design_allowed]
        design = design_allowed[np.lexsort((ensembl[design_allowed], -totals))[:250]]
        disjoint(ensembl[design].tolist(), ensembl[validation].tolist())
        unsmoothed = unit_rows(train_counts[..., design].astype(np.float64))
        pseudo = unit_rows(unsmoothed + 1e-8)
        initial, endpoint = unsmoothed.mean(axis=0).transpose(1, 0, 2)
        delta = endpoint - initial
        sigma = unsmoothed.var(axis=0, ddof=1).mean(axis=(0, 1)) + unsmoothed.mean(axis=(0, 1, 2)) / 2500 + 1e-12
        p3_fit = solve_contrasts(initial.T, np.delete(delta, target, axis=0).T, delta[target], sigma, target)
        ctrl, stim = pseudo.mean(axis=0).transpose(1, 0, 2)
        shift = stim - ctrl
        variance = pseudo.var(axis=0, ddof=1).mean(axis=(0, 1)) + pseudo.mean(axis=(0, 1, 2)) / 2500 + 1e-12
        contrast = solve_contrasts(ctrl.T, np.delete(shift, target, axis=0).T, shift[target], variance, target)
        anchors = (ctrl, stim, contrast.c, contrast.d)
        k = np.column_stack((contrast.c, contrast.d))
        held_profiles = unit_rows(pooled[held][..., design].astype(np.float64))
        held_shift = held_profiles[:, 1] - held_profiles[:, 0]
        rhs = np.zeros((2 * len(types), 2))
        rhs[-1, 0], rhs[target, 1] = 1, 1
        held_moments = np.vstack((held_profiles[:, 0], np.delete(held_shift, target, axis=0), held_shift[target]))
        empirical_drift = float(np.abs(held_moments @ k - rhs).max())
        rng = np.random.default_rng(args.seed + held)
        sampled = sampled_endpoints(p3, cells, groups[held], target, 32 * 8, rng)
        query, depths, pi = factorial_holdout(sampled, design, len(types), target, rng)
        train_profiles = []
        train_rng = np.random.default_rng([args.seed, held, 1])
        for index in np.flatnonzero(train):
            generated = sampled_endpoints(p3, cells, groups[index], target, 64, train_rng)
            profiles, _ = e6_profiles(generated, design, (64, len(types), 2))
            train_profiles.append(profiles)
        train_profiles = np.stack(train_profiles)
        signals = query.mean(axis=2) @ np.column_stack((p3_fit.c, p3_fit.d))
        pred, support = {}, {}
        pred[LINEAR], support[LINEAR] = ratio(signals[..., 0], signals[..., 1], floor=.025)
        residuals = {LINEAR: max(v for c in p3_fit.diagnostics["feasibility_residual"].values() for v in c.values())}
        for name in (NAIVE, EXP):
            rate, head, residuals[name] = fit_molecular(name, train_profiles, query, anchors, target, args, device)
            if name == NAIVE:
                pred[name], support[name] = head, np.isfinite(head)
            else:
                obs = rate @ k
                pred[name], support[name] = ratio(obs[..., 0], obs[..., 1], floor=.025)
        basis, projective_k = projective_basis(unsmoothed, target, pseudo.mean(axis=0))
        non_target = np.delete(unsmoothed, target, axis=1).reshape(-1, len(design))
        train_null = float(np.abs(non_target @ basis).max())
        holdout_null = np.linalg.norm(np.delete(held_profiles, target, axis=0) @ basis, axis=-1)
        signals, residuals[EXACT] = fit_projective(train_profiles, query, (ctrl, stim, *projective_k.T),
                                                    basis, target, args, device)
        pred[EXACT], support[EXACT] = ratio(signals[..., 0], signals[..., 1], floor=.025)
        anchor_error = max(v for c in contrast.diagnostics["feasibility_residual"].values() for v in c.values())
        require(max(residuals[EXACT], residuals[LINEAR], anchor_error) < 1e-12, "Exact double-contrast residual")
        ref = unit_rows(train_counts[:, target, :, :][..., validation].astype(np.float64)).mean(axis=0)[..., :n_ifn]
        truth, by_gene = sentinel_truth(sampled, validation, target, len(types), depths, ref, n_ifn)
        covered = np.logical_and.reduce(list(support.values())) & np.isfinite(truth)
        models = {name: (e6_metrics(prediction, truth, covered) if covered.any()
                         else dict.fromkeys(E6_METRICS)) for name, prediction in pred.items()}
        for name, result in models.items():
            result.update(contrast_max_residual=residuals[name], coverage=float(support[name].mean()))
        per_gene = {}
        for j, symbol in enumerate(validation_symbols[:n_ifn]):
            lo, hi = ref[:, j]
            if covered.any() and hi - lo > 1e-4:
                val = (by_gene[..., j] - lo) / (hi - lo)
                per_gene[symbol] = {name: float(rmse(y[covered], val[covered])) for name, y in pred.items()}
        folds.append(dict(held_donor=donor, train_donors=list(np.asarray(donors)[train]),
                          panel=ensembl[design].tolist(), validation_ids=ensembl[validation].tolist(),
                          assay_rows=32 * 4, common_coverage=float(covered.mean()), models=models,
                          assigned_target_share=distribution(pi.ravel()), design_endpoint_library=distribution(depths),
                          anchor_max_residual=anchor_error, held_reference_max_drift=empirical_drift,
                          projective_dimension=basis.shape[1], projective_train_null_max=train_null,
                          projective_held_non_target_null_drift=distribution(holdout_null.ravel()),
                          sentinel_per_gene_rmse=per_gene))
    macro = {name: average_metrics([f["models"][name] for f in folds], E6_METRICS) for name in folds[0]["models"]}
    for name, result in macro.items():
        maxima = [f["models"][name]["contrast_max_residual"] for f in folds if name != NAIVE]
        result["contrast_max_residual"] = max(maxima, default=None)
    metric = "same_state_abundance_change_rmse"
    base, exact = macro[EXP][metric], macro[EXACT][metric]
    gain = 1 - exact / base if base and exact is not None else None
    return dict(audit=audit, target=types[target], folds=folds, macro=macro,
                exact_vs_exp_abundance_rmse_gain=gain, gain_at_least_50_percent=gain >= .50 if gain is not None else None,
                gain_at_least_66_percent=gain >= .66 if gain is not None else None,
                common_coverage=float(np.mean([f["common_coverage"] for f in folds])))


def dry_run(manifest):
    st, her, counts, st_embed, her_embed = paths_for(manifest)
    meta = sorted(counts.glob("*/counts.json"))
    require(len(meta) == st["slides_expected"], "STNet metadata inventory")
    require(len({read_json(p)["patient"] for p in meta}) == st["patients_expected"], "STNet donor inventory")
    for name, directory, sections in (("STNet", st_embed, [p.parent.name for p in meta]),
                                      ("HER2ST", her_embed, EXTERNAL)):
        with ZipFile(archive_for(name, directory)) as f:
            require(all(f"{s}/{suffix}.npy" in f.namelist() for s in sections for suffix in ("tokens", "identity")),
                    f"{name}: frozen token inventory")
    crosswalk, _ = breast_crosswalk(manifest)
    assay = [set(read_json(p)["gene_ids"]) for p in meta]
    for name in EXTERNAL:
        folder = ROOT / her["b1_raw_dir"] if name == "B1" else ROOT / her["raw_sections_dir"] / name
        _, genes = external_header(folder / f"{name}.tsv.gz", folder, name, crosswalk)
        assay.append(set(genes))
    shared_genes = len(set.intersection(*assay))
    require(shared_genes >= 250, "Insufficient canonical genes shared between E5 cohorts")
    path = meta[0]
    row = read_json(path)
    with np.load(st_embed / (path.parent.name + ".npz"), allow_pickle=False) as f:
        ids, xy, grid = (f[key] for key in ("spot_ids", "xy", "grid_row_col"))
        weight = json.loads(f["provenance_json"].item())["model_weight_local_sha256"]
    image, = [r for r in row["raw_source_files"] if r["role"] == "histology_image"]
    with ZipFile(archive_for("STNet", st_embed)) as archive:
        tokens = read_token_member(archive, path.parent.name, ids, xy, weight, image["sha256"], 224, projection())
    he = Histology(path.parent.name, row["patient"], xy, grid, tokens, 224)
    groups = he.groups
    require(ids.tolist() == row["retained_spot_ids"] and len(groups) > 0, "STNet audit alignment")
    _, whitening, sampled = fit_morphology_pca([he], SEED)
    require(np.isfinite(whitening).all(), "Nonfinite STNet training PCA")
    native_path = path.with_suffix(".npy")
    require(sha256(native_path) == row["npy_sha256"], "STNet audit checksum")
    counts = np.load(native_path, mmap_mode="r", allow_pickle=False)
    coarse = coarse_targets(counts, groups)
    geo = ROOT / manifest["datasets"]["molecular_reference"]["geo_gse96583_batch2"]
    require(all((geo / p).is_file() for p in ("matrix_acquisition.json", "metadata_acquisition.json",
                                             "annotation_identity.json")), "GSE96583 receipt inventory")
    _, luad = no2a_paths()
    with open(geo / "matrix_acquisition.json", encoding="utf-8") as f:
        pbmc = json.load(f)["records"]
    print(json.dumps(dict(status="dry_run_passed", STNet_slides=len(meta), STNet_first_slide=path.parent.name,
                          STNet_first_shape=list(counts.shape), coarse_groups=len(coarse),
                          coarse_zero_fraction=float(np.mean(coarse == 0)),
                          coarse_library=distribution(coarse.sum(axis=1)),
                          morphology_shape=list(tokens.shape), morphology_pca_sampled_tokens=sampled,
                          super_coarse_groups=len(super_coarse_groups(he, groups)),
                          E5_common_gene_ids=shared_genes,
                          HER2ST=list(EXTERNAL), HER2ST_expected=her["sections_expected"],
                          GSE96583_receipt_files=len(pbmc), No_2A=luad,
                          available={k: find_spec(k) is not None
                                     for k in ("torch", "sklearn", "scipy", "h5py", "torchvision")}),
                     indent=2, allow_nan=False))


def report(result):
    def cells(values):
        return " | ".join("NA" if x is None else f"{x:.6g}" for x in values)

    lines = ["# HELIX-B v2 showdown", "", f"Runtime {result['runtime_seconds']:.1f} s on `{result['device']}`.",
             "", "## Assumptions & Choices", "", "| Choice | Setting |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in result["assumptions_and_choices"].items()]
    if "E5" in result:
        lines += ["", "## E5 native-spot spatial prediction", "",
                  "Held RNA was opened for scoring after pure H&E prediction. No_2A uses within-section spatial folds.",
                  "The E5 truth resolves native spots. Subspot fields are evaluated through their capture integrals.", ""]
        for cohort, data in result["E5"].items():
            if "macro" not in data:
                continue
            lines += [f"### {cohort}", "",
                      "| Method | Within PCC | Within RMSE | Top-8 PCC | log1p(raw) RMSE | log1p(CPM) RMSE | Capture relative error |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            lines += [f"| {k} | {cells([v.get(m) for m in E5_METRICS])} |" for k, v in data["macro"].items()]
            lines.append("")
        luad = result["E5"]["No_2A"]
        if luad["status"] == "skipped":
            if luad.get("missing"):
                lines += ["No_2A skipped. Missing registered inputs are " + ", ".join(luad["missing"]) + ".", ""]
            else:
                lines += ["No_2A skipped. Missing dependencies are " + ", ".join(luad["missing_dependencies"]) + ".", ""]
    if "E6" in result:
        data = result["E6"]
        lines += ["## E6 leave-one-donor molecular mixtures", "",
                  f"Shared donor-macro scoring coverage {data['common_coverage']:.1%}.", "",
                  "| Method | Abundance-change RMSE | State-change RMSE | All PCC | Direction accuracy | All RMSE | Max invariant residual |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {k} | {cells([v.get(m) for m in (*E6_METRICS, 'contrast_max_residual')])} |"
                  for k, v in data["macro"].items()]
        train_null = max(f["projective_train_null_max"] for f in data["folds"])
        held_null = max(f["projective_held_non_target_null_drift"]["max"] for f in data["folds"])
        lines += ["", f"Training nuisance projection max absolute coordinate {train_null:.3g}.",
                  f"Held-donor non-target projection max endpoint L2 drift {held_null:.3g}."]
        gain = data["exact_vs_exp_abundance_rmse_gain"]
        lines += ["", f"Exact vs exponential abundance-change RMSE reduction {gain:.1%}."
                  if gain is not None else "The relative RMSE reduction is undefined at the observed support.", ""]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Audit real inputs and 64d morphology without training")
    parser.add_argument("--experiment", choices=("all", "e5", "e6"), default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=12, help="Coarse E5 training epochs")
    parser.add_argument("--e6-steps", type=int, default=600, help="Projective updates per donor fold")
    parser.add_argument("--e6-comparator-steps", type=int, default=500, help="Legacy neural updates per donor fold")
    parser.add_argument("--batch-groups", type=int, default=8, help="Maximum capture groups per GPU tile")
    parser.add_argument("--out-prefix", type=Path, default=Path("results/helix_b_v2_showdown"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.epochs, args.e6_steps, args.e6_comparator_steps, args.batch_groups, args.threads) < 1:
        parser.error("epochs, step counts, batch-groups and threads must be positive")
    target = ROOT / args.out_prefix
    protected = ROOT / "results/helix_b_showdown"
    for extension in (".json", ".md"):
        path = target.with_suffix(extension)
        old = protected.with_suffix(extension)
        if path.resolve() == old.resolve() or (path.exists() and old.exists() and path.samefile(old)):
            parser.error("--out-prefix would overwrite the HELIX-B v1 results")
    manifest = read_json(ROOT / "DATA_MANIFEST.json")
    if args.dry_run:
        dry_run(manifest)
        return
    if torch is None:
        parser.error("The training run needs PyTorch. Use --dry-run for an inventory-only check.")
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        parser.error("CUDA unavailable in this Python interpreter")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and cuda) else "cpu")
    choices = dict(ASSUMPTIONS, Run=f"Seed {args.seed}, {args.epochs} E5 epochs, {args.e6_steps} projective updates, "
                                  f"{args.e6_comparator_steps} legacy neural updates per donor fold, "
                                  f"{args.batch_groups} coarse groups per tile, {args.threads} CPU threads.")
    result = dict(device=str(device), torch_version=str(torch.__version__), seed=args.seed,
                  device_name=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                  assumptions_and_choices=choices)
    start = perf_counter()
    with threadpool_limits(limits=args.threads):
        for name, run in (("E5", run_e5), ("E6", run_e6)):
            if args.experiment in ("all", name.lower()):
                result[name] = run(manifest, args, device)
    result["runtime_seconds"] = perf_counter() - start
    target.parent.mkdir(parents=True, exist_ok=True)
    for extension, content in ((".json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                               (".md", report(result))):
        path = target.with_suffix(extension)
        tmp = path.with_name(f".{path.name}-{os.getpid()}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"HELIX-B results written to {target.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    main()
