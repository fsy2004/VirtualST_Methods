"""Run the HELIX-A v3 matched-input comparison on STNet and HER2ST."""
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
import re
import sys
from time import perf_counter
from typing import NamedTuple
from zipfile import ZIP_STORED, ZipFile

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "4"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

EXTERNAL = ("A1", "B1", "C1", "D1")
SEED = 419
ARMS = (
    "CGL_Linear", "StrongDecoupledRidge", "MIST_Style_Transformer",
    "TIGEM_Style_GAT_GeneFiLM", "DeepSpot_Style_SubSpot", "Semantic_kNN_Impute",
    "HELIX_A_Full", "HELIX_A_SingleHead", "HELIX_A_NoSheaf", "HELIX_A_NoPMGate",
    "HELIX_A_NoTTT", "HELIX_A_SwappedZ", "HELIX_A_NoCovEdgeLoss",
    "HELIX_A_KRR_Only", "HELIX_A_NoCrossGeneAttn",
)
FULL, TIGEM, SEMANTIC = "HELIX_A_Full", ARMS[3], ARMS[5]
SWAPPED = "HELIX_A_SwappedZ"
KRR_ONLY = "HELIX_A_KRR_Only"
HYPER_ONLY = "HELIX_A_NoCrossGeneAttn"
DEFAULT_OUT_PREFIX = ROOT / "results/helix_a_v3_showdown"
V1_OUT_PREFIX = ROOT / "results/helix_a_showdown"
V2_OUT_PREFIX = ROOT / "results/helix_a_v2_showdown"
CACHE = ROOT / "work/tmp/helix_tokens64_cache.npz"
SEEN = 200
SUPPORT = 160
CPM = 1e6
BUDGET = 3_000_000_000


@dataclass
class ImageSlide:
    name: str
    patient: str
    xy: np.ndarray
    spot_ids: np.ndarray
    embeddings: np.ndarray
    weight: str
    counts_path: Path
    genes: tuple = ()
    counts: np.ndarray | None = None


class Geometry(NamedTuple):
    edges: np.ndarray
    left: np.ndarray
    right: np.ndarray
    jump: np.ndarray
    mmd: np.ndarray
    distance: np.ndarray
    node_jump: np.ndarray
    max_degree: int


def stable_hash(*values):
    return int.from_bytes(hashlib.sha256("|".join(map(str, values)).encode()).digest()[:8], "little")


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cohort(manifest):
    spec, external = (manifest["datasets"][x] for x in ("STNet", "HER2ST"))
    stnet = []
    for meta_path in sorted((ROOT / spec["counts_dir"]).glob("*/counts.json")):
        meta = read_json(meta_path)
        name = meta_path.parent.name
        with np.load(ROOT / spec["kaiko_embeddings_dir"] / f"{name}.npz") as d:
            cls, xy, ids = d["embeddings"], d["xy"], d["spot_ids"]
            name_ok = d["section_id"].item() == name == meta["section"]
            patient = d["patient_id"].item()
            weight = json.loads(d["provenance_json"].item())["model_weight_local_sha256"]
        counts_path = meta_path.with_suffix(".npy")
        counts = np.load(counts_path, mmap_mode="r", allow_pickle=False)
        genes = tuple(meta["gene_ids"])
        require(name_ok and patient == meta["patient"] == name.split("_")[0]
                and ids.tolist() == meta["retained_spot_ids"]
                and counts.shape == (len(ids), len(genes)) and counts.dtype == np.uint32
                and len(set(genes)) == len(genes) and counts_path.stat().st_size == meta["npy_bytes"],
                f"{name}: frozen count/embedding row identity mismatch")
        require(file_hash(counts_path) == meta["npy_sha256"], f"{name}: count payload checksum")
        stnet.append(ImageSlide(name, patient, xy, ids, cls, weight, counts_path, genes, counts))
    require(len(stnet) == spec["slides_expected"]
            and len({s.patient for s in stnet}) == spec["patients_expected"],
            "STNet slide/patient inventory differs from manifest")

    base = ROOT / external["kaiko_embeddings_dir"]
    receipt = read_json(base / "receipt.json")
    records = {s["section"]: s for s in receipt["sections"]}
    raw_st = ROOT / spec["raw_dir"]
    require(raw_st.is_dir(), "STNet image inventory is needed for external donor verification")
    her2 = []
    for name in EXTERNAL:
        directory = ROOT / external["b1_raw_dir"] if name == "B1" else ROOT / external["raw_sections_dir"] / name
        image, = directory.glob("*.jpg")
        donor = re.search(r"\d{4,}", image.name).group()
        frozen_path = base / f"{name}.npz"
        record = records[name]
        require(not list(raw_st.glob(f"HE_*{donor}_*.jpg"))
                and all(donor not in s.patient for s in stnet),
                f"{name}: external donor overlap")
        require(file_hash(frozen_path) == record["array_sha256"]
                and file_hash(image) == record["image_sha256"], f"{name}: frozen HER2ST checksum")
        with np.load(frozen_path) as d:
            xy, ids, cls = d["pixel_xy"], d["spot_ids"], d["embeddings"]
        require(len(ids) == record["sites"], f"{name}: external spot inventory")
        her2.append(ImageSlide(name, donor, xy, ids, cls, receipt["weight_sha256"],
                              directory / f"{name}.tsv.gz"))
    require(len({s.patient for s in her2}) == 4 and len({s.weight for s in stnet + her2}) == 1,
            "External donors or frozen encoder weights differ from the study contract")
    for s in stnet + her2:
        require(s.xy.shape == (len(s.spot_ids), 2) and s.embeddings.shape == (len(s.xy), 768)
                and np.isfinite(s.xy).all() and np.isfinite(s.embeddings).all()
                and len(set(s.spot_ids)) == len(s.xy) == len(np.unique(s.xy, axis=0)),
                f"{s.name}: invalid frozen H&E input")
    return stnet, her2


def spectra_panel(slides, totals):
    for slide in slides:
        if slide.name not in totals:
            totals[slide.name] = dict(zip(slide.genes, slide.counts.sum(0, dtype=np.int64)))
    common = set.intersection(*(set(totals[s.name]) for s in slides))
    require(len(common) >= 250, "Training fold lacks 250 common assayed genes")
    return sorted(common, key=lambda g: (-sum(totals[s.name][g] for s in slides), g))[:250]


def study_plans(stnet, her2, dev_fold):
    totals = {}
    patients = np.array(sorted({s.patient for s in stnet}))
    groups = np.array_split(np.random.default_rng(42).permutation(patients), 5)
    plans = []
    for i, group in enumerate(groups, 1):
        if dev_fold is not None and i != dev_fold:
            continue
        fit, query = ([s for s in stnet if (s.patient in group) == held] for held in (False, True))
        plans.append((f"STNet-{i}", fit, query, spectra_panel(fit, totals)))
    if dev_fold is None:
        plans.append(("HER2ST-frozen", stnet, her2, spectra_panel(stnet, totals)))
    return plans


def token_archives(manifest):
    declared = manifest["datasets"]
    return tuple(
        ROOT / declared[name].get("kaiko_patch_moments", f"data/derived/{name.lower()}_kaiko_patch_moments.npz")
        for name in ("STNet", "HER2ST")
    )


def cache_signature(slides, archives):
    names = {}
    for s in slides:
        digest = hashlib.sha256()
        for item in (s.xy, s.spot_ids):
            digest.update(np.ascontiguousarray(item).tobytes())
        names[s.name] = [len(s.xy), s.weight, digest.hexdigest()]
    return {"schema": 1, "seed": SEED, "names": names,
            "archives": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in archives]}


def archive_tokens(archive, slide, projection):
    with archive.open(f"{slide.name}/identity.npy") as stream:
        identity = json.loads(np.lib.format.read_array(stream, allow_pickle=False).item())
    require(identity["spots"] == slide.spot_ids.tolist() and identity["xy"] == slide.xy.tolist()
            and identity["weight"] == slide.weight, f"{slide.name}: frozen token identity differs")
    with archive.open(f"{slide.name}/tokens.npy") as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(stream) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(stream))
        require(not fortran and dtype == np.dtype("<f2") and shape == (len(slide.xy), 196, 768),
                f"{slide.name}: token header mismatch")
        for start in range(0, shape[0], 32):
            size = min(32, shape[0] - start) * 196 * 768
            data = np.frombuffer(stream.read(size * dtype.itemsize), dtype=dtype)
            require(len(data) == size, f"{slide.name}: truncated frozen token member")
            projected = (data.reshape(-1, 768).astype(np.float32) @ projection).reshape(-1, 196, 64)
            require(np.isfinite(projected).all(), f"{slide.name}: non-finite projected token")
            yield projected.astype(np.float16)
        require(not stream.read(1), f"{slide.name}: extra frozen token bytes")


def projection64():
    return np.linalg.qr(np.random.default_rng(SEED).standard_normal((768, 64)))[0].astype(np.float32)


def open_token_cache(groups, archives):
    from uuid import uuid4

    slides = [s for group in groups for s in group]
    signature = cache_signature(slides, archives)
    if CACHE.exists():
        result = np.load(CACHE, allow_pickle=False)
        try:
            require(json.loads(result["manifest"].item()) == signature
                    and set(result.files) == {"manifest", *(s.name for s in slides)}
                    and CACHE.stat().st_size < 800_000_000,
                    f"Stale token cache at {CACHE}; move the stale cache before rerunning")
        except BaseException:
            result.close()
            raise
        return result
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    stage = CACHE.with_suffix(f".{uuid4().hex}.part")
    try:
        with ZipFile(stage, "w", compression=ZIP_STORED) as output:
            with output.open("manifest.npy", "w") as dest:
                np.lib.format.write_array(dest, np.array(json.dumps(signature)), allow_pickle=False)
            projection = projection64()
            for source, group in zip(archives, groups):
                lookup = {s.name: s for s in group}
                with ZipFile(source) as archive:
                    entries = [x for x in archive.infolist() if x.filename.endswith("/tokens.npy")]
                    require(len(entries) == len(lookup)
                            and {x.filename.split("/")[0] for x in entries} == set(lookup),
                            f"{source.name}: token member inventory mismatch")
                    for item in sorted(entries, key=lambda x: x.header_offset):
                        slide = lookup[item.filename.split("/")[0]]
                        tokens = np.concatenate(list(archive_tokens(archive, slide, projection)))
                        with output.open(f"{slide.name}.npy", "w") as dest:
                            np.lib.format.write_array(dest, tokens, allow_pickle=False)
                print(f"Projected {source.name}", flush=True)
        require(stage.stat().st_size < 800_000_000, "Token cache exceeds 0.8 GB")
        stage.replace(CACHE)
    finally:
        stage.unlink(missing_ok=True)
    return np.load(CACHE, allow_pickle=False)


def physical_edges(xy, neighbors=6):
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return np.empty((2, 0), np.int64), np.empty(0, np.float32)
    k = min(neighbors, len(xy) - 1)
    neighbors_by_chunk, distances_by_chunk = [], []
    for start in range(0, len(xy), 128):
        block = xy[start:start + 128]
        dx = block[:, None, :] - xy[None, :, :]
        squared = (dx * dx).sum(-1)
        row = np.arange(len(block))
        squared[row, start + row] = np.inf
        near = np.argsort(squared, axis=1, kind="stable")[:, :k].copy()
        neighbors_by_chunk.append(near)
        distances_by_chunk.append(np.sqrt(np.take_along_axis(squared, near, axis=1)))
    nn, distances = np.concatenate(neighbors_by_chunk), np.concatenate(distances_by_chunk)
    nearest = distances[:, 0]
    pitch = np.median(nearest)
    require(pitch > 0, "Duplicate physical coordinates")
    source = np.repeat(np.arange(len(xy)), k)
    target = nn.ravel()
    local = np.minimum(nearest[source], nearest[target]).clip(.75 * pitch, 1.25 * pitch)
    keep = (distances.ravel() <= 1.8 * local) & (distances.ravel() <= 1.8 * pitch)
    pairs = np.unique(np.sort(np.column_stack((source[keep], target[keep])), axis=1), axis=0)
    i, j = pairs.T
    return pairs.T, (np.linalg.norm(xy[i] - xy[j], axis=1) / pitch).astype(np.float32)


def strips(tokens, edges, unit):
    """Take 28 most-facing patches and pool 4 tangential bins of 7."""
    grid = np.stack(np.meshgrid(np.arange(14), np.arange(14)), axis=-1).reshape(196, 2) - 6.5
    tangent = np.column_stack((-unit[:, 1], unit[:, 0]))
    t = tangent @ grid.T
    normal = unit @ grid.T
    borders = []
    for spot, sign in zip(edges, (1, -1)):
        order = np.argsort(-sign * normal, axis=1, kind="stable")[:, :28]
        tangent_order = np.argsort(np.take_along_axis(t, order, axis=1), axis=1, kind="stable")
        order = np.take_along_axis(order, tangent_order, axis=1)
        tangential = np.take_along_axis(t, order, axis=1)
        boundary = np.abs(np.diff(tangential, axis=1)) > 1e-8
        rank = np.arange(28)[None, :]
        edge_count = len(order)
        left = np.maximum.accumulate(np.where(
            np.column_stack((np.ones(edge_count, bool), boundary)), rank, 0), axis=1)
        right = np.minimum.accumulate(np.where(
            np.column_stack((boundary, np.ones(edge_count, bool))), rank + 1, 28)[:, ::-1], axis=1)[:, ::-1]
        # Divide a tangential tie across the bins that it overlaps equally.
        cuts = np.arange(4)[None, :, None] * 7
        overlap = np.minimum(right[:, None, :], cuts + 7) - np.maximum(left[:, None, :], cuts)
        weights = (overlap.clip(0) / (right - left)[:, None, :] / 7).astype(np.float32)
        borders.append(weights @ tokens[spot[:, None], order].astype(np.float32))
    return borders


def tissue_geometry(tokens, xy):
    xy = np.asarray(xy, dtype=np.float64)
    edges, distance = physical_edges(xy)
    i, j = edges
    delta = xy[j] - xy[i]
    unit = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    left, right = strips(tokens, edges, unit)
    denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    dot = (left * right).sum(-1)
    cosine = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)
    both_zero = (np.linalg.norm(left, axis=-1) <= 1e-12) & (np.linalg.norm(right, axis=-1) <= 1e-12)
    cosine[both_zero] = 1
    jump = (1 - cosine.clip(-1, 1)).mean(1)
    # Squared MMD with fixed random Fourier features for an RBF kernel.
    rng = np.random.default_rng(stable_hash(SEED, "mmd"))
    frequencies = (rng.standard_normal((64, 32)) / 8).astype(np.float32)
    summary = np.concatenate([
        np.concatenate((np.cos(phase).mean(1), np.sin(phase).mean(1)), axis=1)
        for chunk in np.array_split(tokens, max(1, math.ceil(len(tokens) / 64)))
        for phase in [chunk.astype(np.float32) @ frequencies]
    ])
    mmd = np.mean((summary[i] - summary[j]) ** 2, axis=1) * 2
    degree = np.bincount(np.r_[i, j], minlength=len(xy))
    node = np.zeros(len(xy), np.float32)
    np.add.at(node, i, jump)
    np.add.at(node, j, jump)
    node /= np.maximum(degree, 1)
    return Geometry(edges, left, right, jump, mmd, distance, node, int(degree.max(initial=0)))
def public_metadata(directory):
    gene_file = directory / "GSE96583_batch2.genes.tsv.gz"
    with gzip.open(gene_file, "rt", encoding="utf-8") as stream:
        entries = [tuple(line.rstrip("\n").split("\t")) for line in stream]
    require(all(len(row) == 2 for row in entries), "Expected Ensembl ID and gene symbol")
    row_lookup = defaultdict(list)
    symbols = defaultdict(set)
    for i, (gene, symbol) in enumerate(entries):
        row_lookup[gene].append(i)
        if symbol:
            symbols[gene].add(symbol)
    symbols = {gene: next(iter(values)) for gene, values in symbols.items() if len(values) == 1}

    annotation = directory / "GSE96583_batch2.total.tsne.df.tsv.gz"
    with gzip.open(annotation, "rt", encoding="utf-8") as stream:
        header = stream.readline().strip("\n").split("\t")
        require(header == ["tsne1", "tsne2", "ind", "stim", "cluster", "cell", "multiplets"],
                "Unexpected GEO annotation schema")
        rows = [line.rstrip("\n").split("\t") for line in stream]
    metadata = {r[0]: (r[3], r[4], r[6], r[7]) for r in rows}
    require(len(rows) == len(metadata), "Duplicated annotation barcodes")
    map_path = directory / "declared_stim_barcode_map.tsv"
    receipt = read_json(directory / "annotation_identity.json")
    require(file_hash(map_path) == receipt["map_sha256"], "GEO stim barcode map checksum")
    with map_path.open(encoding="utf-8", newline="") as stream:
        stim_rows = list(csv.DictReader(stream, delimiter="\t"))
    stim_map = {r["raw_barcode"]: r["annotation_barcode"] for r in stim_rows if r["condition"] == "stim"}
    require(len(stim_map) == len(stim_rows), "Invalid stim barcode map")
    lanes = []
    for sample, matrix, condition in (("GSM2560248", "2.1", "ctrl"), ("GSM2560249", "2.2", "stim")):
        with gzip.open(directory / f"{sample}_barcodes.tsv.gz", "rt", encoding="utf-8") as stream:
            barcodes = [line.rstrip("\n") for line in stream]
        if condition == "stim":
            require(set(barcodes) == set(stim_map), "GEO stim barcode map does not cover the lane")
            barcodes = [stim_map[b] for b in barcodes]
        labels = [metadata[b] for b in barcodes]
        require(len(set(barcodes)) == len(barcodes) and all(r[1] == condition for r in labels),
                "GEO barcode and condition alignment differs")
        lanes.append((directory / f"{sample}_{matrix}.mtx.gz", barcodes, labels))
    require([b for _, barcodes, _ in lanes for b in barcodes] == list(metadata),
            "GEO barcode order differs from the verified annotation")
    admitted = [r for _, _, labels in lanes for r in labels if r[-1] == "singlet" and r[2] != "NA"]
    donors = sorted({r[0] for r in admitted})
    types = sorted({r[2] for r in admitted})
    require(len(donors) == len(types) == 8, "GSE96583 needs 8 donors and 8 cell types")
    return row_lookup, symbols, lanes, donors, types, len(entries)


def read_public_matrix(path, cells, genes, selected_rows, width):
    """Read only the gene columns needed for projection and all-gene library totals."""
    matrix = np.zeros((cells, width), np.float32)
    library = np.zeros(cells, np.float64)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        require(stream.readline().startswith("%%MatrixMarket matrix coordinate"), f"{path}: matrix format")
        line = stream.readline()
        while line.startswith("%"):
            line = stream.readline()
        n_gene, n_cell, nnz = map(int, line.split())
        require((n_gene, n_cell) == (genes, cells), f"{path}: matrix dimensions")
        observed = 0
        while block := list(islice(stream, 200_000)):
            entries = np.loadtxt(block, dtype=np.float64, ndmin=2)
            row, col = entries[:, :2].astype(np.int64).T - 1
            count = entries[:, 2]
            require(np.all((0 <= row) & (row < genes) & (0 <= col) & (col < cells))
                    and np.isfinite(count).all() and (count >= 0).all(), f"{path}: invalid UMI triplets")
            library += np.bincount(col, weights=count, minlength=cells)
            mapped = selected_rows[row]
            keep = mapped >= 0
            np.add.at(matrix, (col[keep], mapped[keep]), count[keep])
            observed += len(entries)
    require(observed == nnz, f"{path}: incomplete UMI stream")
    matrix = np.log1p(matrix * (10_000 / library.clip(1))[:, None]).astype(np.float32)
    return matrix


PREFIXES = (
    r"RPL\d", r"RPS\d", r"MT-", r"HLA-", r"IG[HKL]", r"TR[ABDG][CVJ]",
    r"KRT\d", r"COL\d", r"CXCL|CCL", r"CXCR|CCR", r"IL\d", r"CD\d",
    r"IFIT|IFI\d|ISG", r"S100", r"MMP\d", r"TNF", r"MAPK", r"ATP",
    r"HIST|H[1234][A-Z]", r"ACT", r"TUB", r"EEF|EIF", r"APO", r"ZNF",
)


def prefix_channels(symbols):
    return np.array([[bool(re.match(pattern, name)) for pattern in PREFIXES] + [bool(name)]
                     for name in symbols], dtype=np.float32)


def gmt_channels(path, symbols):
    if path is None:
        return np.empty((len(symbols), 0), np.float32), []
    names, columns = [], []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            name, _, *genes = line.rstrip("\n").split("\t")
            members = set(genes)
            names.append(name)
            columns.append([s in members for s in symbols])
    require(len(set(names)) == len(names) and 0 < len(names) <= 1000,
            "Supply a unique MSigDB collection with at most 1000 pathways")
    return np.asarray(columns, dtype=np.float32).T, names


def external_priors(metadata, keys, gmt=None, scrna_only=False):
    rows, symbols, lanes, donors, types, size = metadata
    # Anchor selection is fixed from the public inventory alone. The ST panel only
    # decides which query rows are streamed and never changes this basis.
    anchors = sorted((g for g, symbol in symbols.items() if symbol and len(rows[g]) == 1),
                     key=lambda g: (stable_hash(SEED, "GEO-axis", g), g))[:768]
    genes = anchors + sorted(set(keys) - set(anchors))
    lookup = {g: i for i, g in enumerate(genes)}
    selected_rows = np.full(size, -1)
    for key, column in lookup.items():
        for row in rows.get(key, ()):
            selected_rows[row] = column
    blocks, labels = [], []
    for path, barcodes, annotation in lanes:
        logged = read_public_matrix(path, len(barcodes), size, selected_rows, len(genes))
        mask = np.array([row[-1] == "singlet" and row[2] != "NA" for row in annotation])
        blocks.append(logged[mask])
        labels.extend(row[:3] for row, ok in zip(annotation, mask) if ok)
    data = np.concatenate(blocks)
    donor, condition, cell_type = np.array(labels).T
    exp = []
    availability = {}
    for kind in types:
        for study_condition in ("ctrl", "stim"):
            means = []
            for individual in donors:
                ind = np.flatnonzero((donor == individual) & (condition == study_condition) & (cell_type == kind))
                if len(ind):
                    means.append(data[ind].mean(0))
            require(bool(means), f"Empty GEO stratum {kind}/{study_condition}")
            availability[f"{kind}/{study_condition}"] = len(means)
            exp.append(np.mean(means, axis=0))
    detected = np.mean(data > 0, axis=0) >= .005
    r = len(anchors)
    cross = np.zeros((len(genes), r), np.float64)
    for individual in donors:
        mask = donor == individual
        residual = data[mask]
        cc, tt = condition[mask], cell_type[mask]
        for kind in types:
            for study_condition in ("ctrl", "stim"):
                which = (cc == study_condition) & (tt == kind)
                if which.any():
                    residual[which] -= residual[which].mean(0)
        cross += (residual.T @ residual[:, :r]) / max(len(residual) - 1, 1) / len(donors)
    eigen, axes = np.linalg.eigh((cross[:r] + cross[:r].T) / 2)
    basis = axes[:, -32:][:, ::-1]
    sign = np.sign(basis[np.abs(basis).argmax(0), np.arange(32)])
    axes_scores = cross @ (basis * sign / np.sqrt(eigen[-32:][::-1].clip(1e-8)))
    q = [lookup[g] for g in keys]
    covered = detected[q]
    public = np.column_stack((np.stack(exp, axis=1)[q], axes_scores[q], covered))
    public[~covered, :-1] = 0
    pathway_names = []
    if not scrna_only:
        names = [symbols.get(g, "") for g in keys]
        pathways, pathway_names = gmt_channels(gmt, names)
        public = np.column_stack((public, prefix_channels(names), pathways))
    return (dict(zip(keys, public.astype(np.float32))), dict(zip(keys, map(bool, covered))),
            {"donors": donors, "cell_types": types, "pooled_singlets": len(data),
             "donors_by_stratum": availability, "pathways": pathway_names})


def split_genes(panel, coverage):
    """Exact proportional allocation across expression quintiles and GEO coverage."""
    groups = defaultdict(list)
    for rank, gene in enumerate(panel):
        groups[rank // 50, coverage[gene]].append(gene)
    allocation = {k: len(group) // 5 for k, group in groups.items()}
    remainders = sorted(groups, key=lambda k: (-(len(groups[k]) % 5), k))
    for k in remainders[:50 - sum(allocation.values())]:
        allocation[k] += 1
    unseen = {g for k, group in groups.items()
              for g in sorted(group, key=lambda g: (stable_hash(SEED, "gene-holdout", g), g))[:allocation[k]]}
    return [g for g in panel if g not in unseen], [g for g in panel if g in unseen]


def count_matrix(slide, genes, external_map):
    if slide.counts is None:
        from virtualst.data.loaders import read_tsv_counts

        names, ids, counts = read_tsv_counts(slide.counts_path)
        lookup = {k: i for i, k in enumerate(ids)}
        require(set(ids).issubset(set(slide.spot_ids)), f"{slide.name}: RNA cells absent in H&E")
        paired = np.flatnonzero(np.isin(slide.spot_ids, ids))
        counts = counts[[lookup[slide.spot_ids[i]] for i in paired]]
        wanted = [external_map.get(g) for g in genes]
    else:
        counts, names = slide.counts, slide.genes
        paired = np.arange(len(counts))
        wanted = genes
    columns = {g: i for i, g in enumerate(names)}
    copies = Counter(wanted)
    support = np.array([g in columns and copies[g] == 1 for g in wanted])
    y = np.zeros((len(paired), len(genes)), dtype=np.int64)
    y[:, support] = counts[:, [columns[g] for g, keep in zip(wanted, support) if keep]]
    require(support[:SEEN].any(), f"{slide.name}: no assayed seen genes")
    return y, support, paired


def cross_covariance(left, right):
    a, b = left - left.mean(0), right - right.mean(0)
    product = a.T @ b / max(len(a) - 1, 1)
    return (product + product.T) * .5


def correlation_matrix(covariance):
    diag = np.diag(covariance)
    sd = np.sqrt(np.maximum(diag, 1e-12))
    corr = (covariance / sd[:, None] / sd[None, :]).clip(-1, 1)
    return corr, diag > 1e-6


class Assay(NamedTuple):
    counts: np.ndarray
    observed: np.ndarray
    paired: np.ndarray
    log_cpm: np.ndarray
    left: np.ndarray
    right: np.ndarray


def fission_targets(y, seen_count, train_depth, random):
    """40/40/20 Poisson thinning with a shared, independent exposure pilot."""
    seen = y[:, :seen_count]
    pilot = random.binomial(seen, .2)
    available = seen - pilot
    left_seen = random.binomial(available, .5)
    right_seen = available - left_seen
    unseen = y[:, seen_count:]
    left_unseen = random.binomial(unseen, .4)
    right_unseen = random.binomial(unseen - left_unseen, 2 / 3)
    left = np.column_stack((left_seen, left_unseen))
    right = np.column_stack((right_seen, right_unseen))
    # A fold-fixed pseudocount stabilizes exposure estimates without query fitting.
    exposure = (pilot.sum(1) + .1 * train_depth) / .3
    return left, right, np.log1p(left * (CPM / (.4 * exposure.clip(1)))[:, None]).astype(np.float32), np.log1p(
        right * (CPM / (.4 * exposure.clip(1)))[:, None]).astype(np.float32)


def prepare_assay(y, observed, paired, train_depth, seed, *, seen_count=SEEN, estimate_native=False):
    target = np.log1p(y * (CPM / y[:, :seen_count].sum(1).clip(1))[:, None]).astype(np.float32)
    left, right, a, b = fission_targets(y, seen_count, train_depth, np.random.default_rng(seed))
    covariance = cross_covariance(left, right) / .16 if estimate_native else None
    return Assay(y, observed, paired, target, a, b), covariance


def patient_mean(values, patients):
    groups = defaultdict(list)
    for value, patient in zip(values, patients):
        groups[patient].append(value)
    return np.mean([np.mean(rows, axis=0) for rows in groups.values()], axis=0)


def fold_st_prior(covariance, public, support=None):
    """Project signed native fission correlations onto fixed external semantic anchors."""
    total = len(public)
    output = np.zeros((total, 17), np.float32)
    support = np.arange(SEEN) if support is None else np.asarray(support)
    sub = covariance[np.ix_(support, support)]
    corr, reliable = correlation_matrix(sub)
    corr *= reliable[:, None] & reliable[None, :]
    np.fill_diagonal(corr, 0)
    anchor = public[support, :16]
    anchor = anchor / np.linalg.norm(anchor, axis=0, keepdims=True).clip(1e-6)
    output[support, :16] = corr @ anchor / max(len(support), 1) ** .5
    output[support, 16] = reliable
    return output


def mask_spots(length, generator, torch, device):
    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if length > 1:
        mask[torch.randperm(length, generator=generator, device=device)[:max(1, round(length / 4))]] = True
    return mask


def train_batches(slides, epochs, seed):
    patients = defaultdict(list)
    for slide in slides:
        patients[slide.patient].append(slide.name)
    rng = np.random.default_rng(seed)
    queue = {p: rng.permutation(names).tolist() for p, names in patients.items()}
    for epoch in range(epochs):
        order = rng.permutation(sorted(queue))
        batches = [order[i:i + 2].tolist() for i in range(0, len(order), 2)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield [[queue[p][epoch % len(queue[p])] for p in batch] for batch in batches]


def neural_schedule(torch, optimizer, epochs, learning_rate):
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.5, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - 2, 1), eta_min=learning_rate * .05)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, (warmup, cosine), milestones=(2,))


class DeepShowdown:
    def __init__(self, torch, models, histology, args, device):
        self.torch, self.models = torch, models
        self.histology, self.args, self.device = histology, args, device
        self.cuda = device.type == "cuda"
        self.precision = torch.bfloat16 if self.cuda and torch.cuda.is_bf16_supported() else torch.float32

    def tensor(self, x, dtype=None):
        return self.torch.as_tensor(x, dtype=dtype, device=self.device)

    def graph(self, slide):
        geometry = self.histology[slide][1]
        return self.models.TissueGraph(*(self.tensor(x) for x in geometry[:-1]), geometry.max_degree)

    def inputs(self, slide):
        tokens, _, cls = self.histology[slide]
        return self.tensor(tokens), self.tensor(cls), self.graph(slide)

    def autocast(self):
        return self.torch.autocast(self.device.type, dtype=self.precision,
                                   enabled=self.precision != self.torch.float32)

    def predict(self, model, arm, slides, prior, seed, hyper_transfer=None):
        torch = self.torch
        prior = self.tensor(prior)
        prediction, states, open_weights = {arm: {}}, {}, {}
        model.eval()
        helix = arm.startswith("HELIX_A")
        ridge = None
        with torch.no_grad(), self.autocast():
            if helix:
                support, query = prior[:SEEN], prior[SEEN:]
                weights = model.seen_weights()
                fit = model.open_transfer.fit_krr(support, weights)
                ridge = float(fit.ridge)
                open_weights[arm] = model.open_transfer(query, support, weights, krr_fit=fit)
                if hyper_transfer is not None:
                    hyper_transfer.eval()
                    open_weights[KRR_ONLY] = model.open_transfer.predict_krr(query, fit)
                    open_weights[HYPER_ONLY] = hyper_transfer(query, support, weights)
                    prediction.update({KRR_ONLY: {}, HYPER_ONLY: {}})
            if arm == FULL:
                prediction[SWAPPED] = {}
            for slide in slides:
                tokens, cls, graph = self.inputs(slide.name)
                if helix:
                    generator = torch.Generator(device=self.device).manual_seed(stable_hash(seed, "eval", slide.name))
                    masked = mask_spots(len(tokens), generator, torch, self.device)
                    h, z, _ = model.slide_state(tokens, cls, graph, masked)
                    seen, program = model.read_seen(h, z, graph)
                    for method, weights in open_weights.items():
                        p = torch.cat((seen.log_cpm, model.decode_open(program, weights)), dim=-1)
                        prediction[method][slide.name] = p.cpu().numpy()
                    if arm == FULL:
                        states[slide.name] = h, z
                    continue
                if arm == TIGEM:
                    p, _ = model(tokens, cls, graph, prior)
                else:
                    p = model(tokens, cls, graph)
                prediction[arm][slide.name] = p.float().cpu().numpy()
            for slide in slides if arm == FULL else ():
                other = min((s for s in slides if s.patient != slide.patient),
                            key=lambda s: stable_hash(seed, "swap", slide.name, s.name), default=None)
                if other is not None:
                    h, _ = states[slide.name]
                    _, z = states[other.name]
                    seen, program = model.read_seen(h, z, self.graph(slide.name))
                    prediction[SWAPPED][slide.name] = torch.cat((
                        seen.log_cpm, model.decode_open(program, open_weights[FULL])
                    ), dim=-1).cpu().numpy()
        return prediction, ridge

    def memory(self):
        if not self.cuda:
            return {}
        return {"allocated_peak_bytes": self.torch.cuda.max_memory_allocated(),
                "reserved_peak_bytes": self.torch.cuda.max_memory_reserved()}

    def fit(self, arm, slides, assays, public, covariance, axes, program_valid, seed):
        torch, m = self.torch, self.models
        helix = arm.startswith("HELIX_A")
        tigem_st_prior = arm == TIGEM and not self.args.scrna_only
        prior_dim = public.shape[1] + (17 if tigem_st_prior else 0)
        torch.manual_seed(seed)
        hyper_transfer = None
        if helix:
            # Shared components start identically across spatial ablations.
            model = m.HELIX_A(prior_dim, n_seen=SEEN,
                              n_heads=1 if arm == "HELIX_A_SingleHead" else 3).to(self.device)
            if arm == "HELIX_A_NoSheaf":
                model.use_sheaf = False
                for module in (model.transport, model.global_attention, model.sheaf_residual):
                    module.requires_grad_(False)
                model.sheaf_scale.requires_grad_(False)
            if arm == "HELIX_A_NoPMGate":
                model.transport.alpha = None
                model.transport.use_pm_gate = False
            if arm == "HELIX_A_NoTTT":
                model.use_ttt = False
                model.adapter.requires_grad_(False)
                for _, modulation, _ in model.members:
                    modulation.requires_grad_(False)
            if arm == FULL:
                hyper_transfer = m.OpenGeneTransfer(prior_dim, 2 * model.program_dim + 1,
                                                     mode="hyper").to(self.device)
            # Independent clipping prevents any loss scale in one branch from rescaling another.
            groups = [[p for name, p in model.named_parameters() if p.requires_grad
                       and not name.startswith(("native_head.", "open_transfer.")) and name != "phi"],
                      [*model.native_head.parameters(), model.phi],
                      list(model.open_transfer.parameters())]
            if hyper_transfer is not None:
                groups.append(list(hyper_transfer.parameters()))
            axes, program_valid = self.tensor(axes, torch.float32), self.tensor(program_valid)
        else:
            constructor = getattr(m, arm)
            model = constructor(prior_dim if arm == TIGEM else SEEN).to(self.device)
            groups = [list(model.parameters())]
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(sum(p.numel() for group in groups for p in group) < 600_000,
                f"{arm}: parameter budget exceeded")
        optimizer = torch.optim.AdamW([{"params": group} for group in groups],
                                      lr=self.args.lr, weight_decay=1e-3)
        scheduler = neural_schedule(torch, optimizer, self.args.epochs, self.args.lr)
        rng = np.random.default_rng(seed)
        edge_rng = np.random.default_rng(stable_hash(seed, "edge-samples"))
        generator = torch.Generator(device=self.device).manual_seed(seed)
        train = {}
        for name, assay in assays.items():
            require(assay.observed.all(), f"{name}: selected training gene missing")
            a, b = assay.left, assay.right
            corr, reliable = correlation_matrix(cross_covariance(a, b))
            train[name] = (assay.log_cpm, assay.counts.astype(np.float32), a, b, corr.astype(np.float32), reliable)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        seen_public = self.tensor(public[:SEEN])
        curve, rates = [], []
        for batches in train_batches(slides, self.args.epochs, seed):
            rates.append(scheduler.get_last_lr()[0])
            epoch_losses = []
            for batch in batches:
                if helix or arm == TIGEM:
                    support = np.sort(rng.choice(SEEN, SUPPORT, replace=False))
                    query = np.setdiff1d(np.arange(SEEN), support)
                    sidx, qidx = self.tensor(support), self.tensor(query)
                prior = seen_public
                if tigem_st_prior:
                    st = fold_st_prior(covariance, public[:SEEN], support)
                    prior = torch.cat((seen_public, self.tensor(st)), dim=-1)
                optimizer.zero_grad(set_to_none=True)
                losses, patient_losses, hyper_losses = [], [], []
                if helix:
                    teacher = model.seen_weights().detach()
                    with self.autocast():
                        open_weights = model.open_transfer.episode(prior, teacher, qidx, sidx)
                        if hyper_transfer is not None:
                            hyper_weights = hyper_transfer.episode(prior, teacher, qidx, sidx)
                for name in batch:
                    tokens, cls, graph = self.inputs(name)
                    target, native, a, b, corr, valid = (self.tensor(x) for x in train[name])
                    masked = mask_spots(len(tokens), generator, torch, self.device)
                    with self.autocast():
                        if helix:
                            h, z, aux = model.slide_state(tokens, cls, graph, masked,
                                                         create_graph=self.args.second_order)
                            output, program = model.read_seen(h, z, graph)
                            p = output.log_cpm
                        elif arm == TIGEM:
                            p, aux = model(tokens, cls, graph, prior)
                        else:
                            p = model(tokens, cls, graph)
                    if arm == TIGEM:
                        primary = (m.cgl_loss(p[:, sidx], target[:, sidx])
                                   + m.cgl_loss(p[:, qidx], target[:, qidx])) * .5
                    else:
                        primary = m.cgl_loss(p, target)
                    extra = primary.new_zeros(())
                    if helix:
                        extra = .1 * m.nb_loss(output.native, output.dispersion, native) + .1 * aux
                        extra = extra + open_episode_loss(model, program, open_weights, target[:, qidx],
                                                          teacher[qidx], m, torch)
                        if hyper_transfer is not None:
                            hyper_losses.append(open_episode_loss(model, program, hyper_weights,
                                                                 target[:, qidx], teacher[qidx], m, torch))
                        extra = extra + structural_loss(p, a, b, corr, valid, graph, edge_rng, torch,
                                                       axes, program_valid,
                                                       use_cov_edge=arm != "HELIX_A_NoCovEdgeLoss")
                    elif arm == TIGEM:
                        extra = .05 * aux
                    patient_losses.append(primary)
                    losses.append(primary + extra)
                loss = torch.stack(losses).mean() + .05 * torch.stack(patient_losses).var(unbiased=False)
                loss.backward()
                if hyper_losses:
                    torch.stack(hyper_losses).mean().backward()
                for group in groups:
                    torch.nn.utils.clip_grad_norm_(group, 5., error_if_nonfinite=True)
                optimizer.step()
                epoch_losses.append(loss.detach())
            curve.append(float(torch.stack(epoch_losses).mean().cpu()))
            scheduler.step()
        audit = {"parameters": parameters, "loss_by_epoch": curve, "learning_rate_by_epoch": rates,
                 **self.memory()}
        return model, hyper_transfer, audit


def open_episode_loss(model, program, weights, target, teacher, models, torch):
    return (.30 * models.cgl_loss(model.decode_open(program, weights), target)
            + .50 * torch.nn.functional.mse_loss(weights, teacher.detach()))


def fission_program_loss(p, a, b, axes, program_valid):
    pk, ak, bk = ((x - x.mean(0)) @ axes for x in (p, a, b))
    risk = ((pk - ak) * (pk - bk)).mean(0)
    signal = (ak * bk).mean(0)
    return (risk / signal.clamp_min(.01) * program_valid).sum() / program_valid.sum().clamp_min(1)


def fission_mantel_loss(predicted, target, mask, torch):
    # Masked upper-triangle Pearson, with zero loss for an undefined target.
    count = mask.sum().clamp_min(1)
    x, y = (values * mask for values in (predicted, target))
    x, y = ((v - v.sum() / count) * mask for v in (x, y))
    denom = torch.linalg.vector_norm(y)
    r = (x * y).sum() / (torch.linalg.vector_norm(x).clamp_min(1e-8) * denom.clamp_min(1e-8))
    return (1 - r.clamp(-1, 1)) * (denom > 1e-8)


def structural_loss(p, a, b, corr, valid, graph, rng, torch, axes, program_valid, *, use_cov_edge=True):
    x = torch.nn.functional.normalize(p - p.mean(0), dim=0, eps=1e-6)
    predicted = x.T @ x
    mask = (valid[:, None] & valid[None, :]).triu(1)
    loss = (.10 * fission_program_loss(p, a, b, axes, program_valid)
            + .10 * fission_mantel_loss(predicted, corr, mask, torch))
    if use_cov_edge:
        idx = graph.jump.argsort(descending=True, stable=True)
        high = math.ceil(.15 * len(idx))
        number = min(high, len(idx) - high, 256)
        if number:
            # Equal samples of high-jump and ordinary edges.
            select = np.r_[rng.choice(high, number, replace=False),
                           high + rng.choice(len(idx) - high, number, replace=False)]
            i, j = graph.edges[:, idx[torch.as_tensor(select, device=idx.device)]]
            diff = p[i] - p[j]
            da, db = a[i] - a[j], b[i] - b[j]
            loss = loss + .10 * ((diff - da) * (diff - db)).mean()
        loss = loss + .10 * ((predicted - corr).square() * mask).sum() / mask.sum().clamp_min(1)
    return loss


def ratio(n, d):
    n, d = np.asarray(n), np.asarray(d)
    return np.divide(n, d, out=np.full(np.broadcast_shapes(n.shape, d.shape), np.nan), where=d > 1e-12)


def average(values):
    a = np.asarray(values, dtype=float)
    finite = np.isfinite(a)
    return float(a[finite].mean()) if finite.any() else float("nan")


def pcc(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return ratio((x * y).sum(0), np.sqrt((x * x).sum(0) * (y * y).sum(0)))


def fission_feve(p, a, b):
    p, a, b = (x - x.mean(0) for x in (p, a, b))
    signal = np.mean(a * b, axis=0)
    # Unbiased moment estimators, with the final FEVE formed as a ratio.
    risk = np.mean((p - a) * (p - b), axis=0)
    return 1 - ratio(risk, np.where(signal > 1e-6, signal, np.nan))


def edge_scores(p, a, b, edges):
    if len(edges.T) < 2:
        return dict.fromkeys(("E2_edge_r", "E2_edge_rmse", "E2_contrast_ratio", "E2_beta_cal"), float("nan"))
    i, j = edges
    dp, da, db = (x[i] - x[j] for x in (p, a, b))
    u, v, w = (x - x.mean(0) for x in (dp, da, db))
    r = ratio(np.sum(u * (v + w) / 2, 0), np.sqrt(np.sum(u * u, 0) * np.maximum(np.sum(v * w, 0), 0)))
    rmse = np.sqrt(max(float(np.mean((dp - da) * (dp - db))), 0.))
    contrast = np.sqrt(ratio(np.mean(dp ** 2), np.mean(da * db)))
    beta = ratio(np.sum(u * (v + w) / 2, axis=0), np.sum(u ** 2, axis=0))
    return dict(E2_edge_r=average(r), E2_edge_rmse=float(rmse), E2_contrast_ratio=float(contrast),
                E2_beta_cal=average(beta))


def score_prediction(p, assay, geometry, axes, covered, genes):
    p = np.asarray(p[assay.paired], dtype=np.float64)
    observed_seen = np.flatnonzero(assay.observed[:SEEN])
    y, a, b = (x[:, observed_seen].astype(np.float64) for x in (assay.log_cpm, assay.left, assay.right))
    result, by_gene = {}, {}
    if p.shape[1] >= SEEN and np.isfinite(p[:, observed_seen]).all():
        p_seen = p[:, observed_seen]
        err = p_seen - y
        pccs = pcc(p_seen, y)
        mse = (err * err).mean(0)
        within = ((err - err.mean(0)) ** 2).mean(0)
        result.update(E1_pcc=average(pccs), E1_mse=average(mse), E1_within_mse=average(within))
        loadings = axes[observed_seen]
        result["E1_program_feve"] = average(fission_feve(p_seen @ loadings, a @ loadings, b @ loadings))

        reindex = np.full(len(geometry.node_jump), -1)
        reindex[assay.paired] = np.arange(len(y))
        paired_edges = reindex[geometry.edges]
        available = np.flatnonzero(np.all(paired_edges >= 0, axis=0))
        top = available[np.argsort(-geometry.jump[available], kind="stable")[:math.ceil(.15 * len(available))]]
        result.update(edge_scores(p_seen, a, b, paired_edges[:, top]))

        target_corr, valid = correlation_matrix(cross_covariance(a, b))
        pred_corr, _ = correlation_matrix(cross_covariance(p_seen, p_seen))
        ii, jj = np.triu_indices(len(valid), 1)
        keep = valid[ii] & valid[jj]
        i, j = ii[keep], jj[keep]
        result["E4_frobenius"] = float(np.linalg.norm((pred_corr - target_corr)[i, j]) * 2 ** .5) if len(i) else float("nan")
        result["E4_mantel_r"] = float(pcc(pred_corr[i, j], target_corr[i, j])) if len(i) > 1 else float("nan")
        by_gene.update({genes[j]: {"pcc": v, "mse": m, "within_mse": w}
                        for j, v, m, w in zip(observed_seen, pccs, mse, within)})
    if p.shape[1] == len(genes):
        unseen = np.flatnonzero(assay.observed & (np.arange(len(genes)) >= SEEN))
        if len(unseen):
            use = np.isfinite(p[:, unseen]).all(0)
            ids = unseen[use]
            if len(ids):
                p_u = p[:, ids]
                y, a, b = (x[:, ids].astype(np.float64) for x in (assay.log_cpm, assay.left, assay.right))
                macro, feve = pcc(p_u, y), fission_feve(p_u, a, b)
                result.update(E3_unseen_pcc=average(macro), E3_unseen_feve=average(feve),
                              E3_covered_pcc=average(macro[covered[ids]]),
                              E3_covered_feve=average(feve[covered[ids]]))
                result["E3_n_unseen_assayed"] = len(ids)
                result["E3_n_unseen_covered"] = int(covered[ids].sum())
                by_gene.update({genes[j]: {"pcc": v, "feve": f, "scrna_covered": bool(covered[j])}
                                for j, v, f in zip(ids, macro, feve)})
    return result, by_gene


def assay_diagnostics(y, observed):
    selected = y[:, observed]
    library = y[:, :SEEN].sum(1)
    return {"shape": list(selected.shape), "zero_fraction": float(np.mean(selected == 0)),
            "seen_library_p01_median_p99": np.quantile(library, [.01, .5, .99]).tolist(),
            "seen_zero_library_spots": int((library == 0).sum()),
            "max_count": int(selected.max(initial=0))}


def training_programs(slides, assays):
    moments, sizes = [], []
    for slide in slides:
        assay = assays[slide.name]
        moments.append(cross_covariance(assay.left.astype(float), assay.right.astype(float)))
        sizes.append(len(assay.left))
    patients = [slide.patient for slide in slides]
    log_cov = patient_mean(moments, patients)
    axes = np.linalg.eigh(log_cov)[1][:, -8:]
    signal = patient_mean([((axes * (moment @ axes)).sum(0) * ((size - 1) / size))
                           for moment, size in zip(moments, sizes)], patients)
    return axes, signal > 1e-4


def fit_and_score(plan, histology, design, public_lookup, coverage, crosswalk, args, runner):
    label, train, query, panel = plan
    seen, unseen = split_genes(panel, coverage)
    genes = seen + unseen
    public = np.stack([public_lookup[g] for g in genes])
    covered = np.array([coverage[g] for g in genes])
    seed = stable_hash(SEED, label) % (2 ** 32 - 1)
    truth = {s.name: count_matrix(s, seen, {}) for s in train}
    depth = float(patient_mean([np.median(truth[s.name][0].sum(1)) for s in train],
                               [s.patient for s in train]))
    require(depth > 0, f"{label}: nonpositive training exposure")
    pairs = {s.name: prepare_assay(*truth[s.name], depth, stable_hash(seed, "fit", s.name), estimate_native=True)
             for s in train}
    assays = {k: value[0] for k, value in pairs.items()}
    patients = [s.patient for s in train]
    native_cov = patient_mean([pairs[s.name][1] for s in train], patients)
    axes, program_valid = training_programs(train, assays)
    tigem_prior = public if args.scrna_only else np.column_stack((public, fold_st_prior(native_cov, public)))
    models = runner.models
    features = [design[s.name] for s in train]
    responses = [assays[s.name].log_cpm for s in train]
    predictions, diagnostics = {}, {}
    for arm in ARMS:
        if arm in (SEMANTIC, SWAPPED, KRR_ONLY, HYPER_ONLY):
            continue
        print(f"{label}  {arm}", flush=True)
        started = perf_counter()
        if arm in ARMS[:2]:
            fit = getattr(models, arm)().fit(features, responses, patients)
            predictions[arm] = {s.name: fit.predict(design[s.name]) for s in query}
            diagnostics[arm] = {}
        else:
            runner.torch.cuda.empty_cache()
            model, hyper, audit = runner.fit(arm, train, assays, public, native_cov, axes, program_valid, seed)
            fitted, ridge = runner.predict(model, arm, query, tigem_prior if arm == TIGEM else public, seed, hyper)
            predictions.update(fitted)
            if ridge is not None:
                audit["open_krr_lambda"] = ridge
            if arm == FULL:
                open_parameters = sum(p.numel() for p in model.open_transfer.parameters())
                shared_parameters = audit["parameters"] - open_parameters
                diagnostics[KRR_ONLY] = {"uses_seen_weights_of": FULL, "parameters": shared_parameters,
                                         "open_krr_lambda": ridge}
                diagnostics[HYPER_ONLY] = {"uses_seen_weights_of": FULL,
                                           "parameters": shared_parameters + sum(p.numel() for p in hyper.parameters()),
                                           "learning_rate_by_epoch": audit["learning_rate_by_epoch"]}
                diagnostics[SWAPPED] = {"uses_weights_of": FULL, "donor_code_source": "different held-out patient"}
            del model, hyper
            audit.update(runner.memory())
            diagnostics[arm] = audit
        diagnostics[arm]["fit_and_inference_seconds"] = perf_counter() - started
    predictions[SEMANTIC] = {}
    for s in query:
        p = predictions["StrongDecoupledRidge"][s.name]
        unseen_prediction = models.Semantic_kNN_Impute().predict(p, public[:SEEN], public[SEEN:])
        predictions[SEMANTIC][s.name] = np.column_stack((np.full_like(p, np.nan), unseen_prediction))

    # Query expression is materialized only after all model predictions are complete.
    rows, query_audit = [], {}
    for slide in query:
        y, observed, paired = count_matrix(slide, genes, crosswalk)
        assay, _ = prepare_assay(y, observed, paired, depth, stable_hash(seed, "score", slide.name))
        geometry = histology[slide.name][1]
        query_audit[slide.name] = dict(assay_diagnostics(y, observed), patient=slide.patient,
                                       paired_rows=len(paired), image_rows=len(slide.xy),
                                       seen_genes_assayed=int(observed[:SEEN].sum()),
                                       unseen_genes_assayed=int(observed[SEEN:].sum()))
        for arm, pred in predictions.items():
            if arm == SWAPPED and slide.name not in pred:
                continue
            p = pred[slide.name]
            checked = p[:, SEEN:] if arm == SEMANTIC else p
            require(len(p) == len(slide.xy) and np.isfinite(checked).all(), f"{arm}: invalid {slide.name} prediction")
            metrics, by_gene = score_prediction(p, assay, geometry, axes, covered, genes)
            rows.append({"arm": arm, "patient": slide.patient, "slide": slide.name, "fold": label,
                         "metrics": metrics, "genes": by_gene})
    return ({"label": label, "train_patients": sorted(set(patients)),
             "test_patients": sorted({s.patient for s in query}), "seen": seen, "unseen": unseen,
             "covered_unseen": [g for g in unseen if coverage[g]], "fit_seen_library_depth": depth,
             "models": diagnostics, "query_assay": query_audit, "seed": seed,
             "program_valid": program_valid.tolist(),
             "fit_assay": {s.name: dict(assay_diagnostics(*truth[s.name][:2]), patient=s.patient)
                           for s in train}}, rows)


def bootstrap_mean(data, seed):
    if len(data) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    vals = data[rng.integers(len(data), size=(5000, len(data)))].mean(1)
    return np.quantile(vals, [.025, .975]).tolist()


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for metric, value in row["metrics"].items():
            if not metric.startswith("E3_n_"):
                groups[row["arm"], row["patient"], metric].append(value)
    patient = defaultdict(dict)
    for (arm, p, metric), values in sorted(groups.items()):
        mean = average(values)
        if np.isfinite(mean):
            patient[arm, metric][p] = mean
    means = {}
    comparisons = {}
    higher = ("pcc", "_r", "feve")
    for (arm, metric), patients in patient.items():
        values = np.fromiter(patients.values(), dtype=float)
        means.setdefault(arm, {})[metric] = {
            "mean": float(values.mean()), "ci95": bootstrap_mean(values, stable_hash(SEED, "mean", arm, metric)),
            "n": len(values), "patients": patients,
        }
        candidate = patient.get((FULL, metric), {})
        ids = sorted(patients.keys() & candidate.keys())
        if arm == FULL or not ids:
            continue
        a = np.array([candidate[p] for p in ids])
        b = np.array([patients[p] for p in ids])
        delta = a - b
        if metric in ("E2_contrast_ratio", "E2_beta_cal"):
            win = np.abs(b - 1) - np.abs(a - 1)
        else:
            win = delta if metric.endswith(higher) else -delta
        comparisons.setdefault(arm, {})[metric] = {
            "full_minus_comparator": float(delta.mean()),
            "paired_ci95": bootstrap_mean(delta, stable_hash(SEED, "paired", arm, metric)),
            "full_win_rate": float(np.mean(win > 0)), "ties": int((win == 0).sum()),
            "n": len(ids), "patients": dict(zip(ids, delta.tolist())),
        }
    return {"patient_equal_means": means, "paired_full_vs_comparator": comparisons}


def assumptions(args):
    return {
        "Cohort and split": "STNet five patient folds, seed 42. HER2ST A1–D1 assessed once with the model refitted on all STNet patients; no external recalibration.",
        "Top-250 / holdouts": "Train-only raw mean ranks on the common assayed inventory. 200 seen and 50 unseen; exact proportional quota by rank quintile and PBMC coverage, stable SHA-256 order (seed 419). The holdout is fold-specific. Panel ranking reads candidate-gene training counts; held genes supply no downstream fitted ST features or targets.",
        "Exposure": "One million times counts divided by the observed seen-gene total for the measured log1p_CPM target. Missing assay genes stay masked. HER2ST scoring uses matching seen genes available in each assay; prediction uses H&E and fitted priors.",
        "Fission": "Poisson 40/40/20 thinning; independent 20% seen exposure pilot with a fold-fixed depth pseudocount. Cross-products target the conditional expected half-assay log response. The TIGEM native-count ST prior uses cross-covariances unbiased under Poisson sampling. Pearson, FEVE, correlations and contrast are plug-in ratios; log half-assay and measured full log1p_CPM have distinct noise regimes.",
        "Reference": "GSE96583 batch 2, eight public donors with equal donor weights, singlets, eight cell types x two conditions, 0.5% detection coverage. Residual 32-axis SVD fitted against 768 fixed public-only anchor genes; public prefix/family features and any supplied GMT channels.",
        "Public gene features": "GSE96583 numeric features and coverage only" if args.scrna_only else "GSE96583 plus public symbol-family indicators and optional GMT channels.",
        "Gene episodes": "One seeded 40/160 query/support split of the 200 seen genes per optimizer step. All seen genes enter the primary and structural losses. Open episodes use only public priors and detached programs, support weights and teacher weights. Open ablations share the Full seen fit. They decode the same seen predictions and use all 200 support genes at inference.",
        "TIGEM protocol": "Retains equal support/query CGL weighting. Unless --scrna-only is set, the 17 native-count ST features use training-patient-equal cross-covariance, recomputed from episode support during fitting and from all 200 seen genes for inference. Query rows have zero ST features.",
        "Morphology": "Frozen Kaiko CLS and row-major 14 x 14 FP16 tokens with QR projection (seed 419). Physical pixel 6-NN union with a 1.8-pitch local and global distance cap. Two facing rows by normal rank, four common tangential bins with fractional ties; 32 fixed random Fourier frequencies for squared MMD.",
        "HELIX-A morphology": "64-wide DeepSets mean and population standard deviation (variance floor 1e-8), 64-wide CLS projection, and 128-wide GELU fusion. The base directly concatenates the fused spot and physical neighbor mean. The final sheaf residual projection starts at zero and the scalar residual multiplier at 1.",
        "Adaptation": "Whole-slide H&E initializer, 25% masked, visible-neighbor reconstruction of frozen token means. Two updates with step 0.5 and tether 0.1. Each member uses adaLN-Zero with a 64-wide linear map and GELU. A visible-only auxiliary reconstruction trains the reconstruction map. NoTTT disables the adaptation, uses zero slide code in transport and skips member modulation.",
        "Diffusion": "Two frozen-geometry residual steps with eight SO(8) fibers and the 2*d_max spectral bound. NoSheaf removes the complete sheaf, high-pass and global residual. NoPMGate removes explicit jump attenuation and retains learned morphology gating.",
        "Seen and native readouts": "Three decoupled local/level members (one in SingleHead) with standard PyTorch Linear initialization. The packed local and level maps use the concatenated member programs divided by the number of members. Native NB uses detached programs, softplus mean plus 1e-5 and softplus dispersion plus 0.05 on the seen panel.",
        "Open transfer": "L2-normalized public priors, equal mixture of shifted cosine and Gaussian RBF kernels with bandwidths 0.25, 1 and 4. Float64 KRR selects ridge 0.01, 0.1, 1, 10 or 100 by exact support-only LOO weight MSE. A 32-wide public projection and cosine attention (temperature 5) plus a width-48 hypernetwork are blended with KRR, starting with 0.05 semantic weight and 1e-3 hypernetwork output weight SD. KRR_Only has no learned open component. NoCrossGeneAttn uses a separate hypernetwork trained in the same episodes without KRR or attention.",
        "Structural losses": "Edge and fission log-correlation Frobenius terms each have weight 0.10. NoCovEdgeLoss disables these two terms. Program risk and Mantel loss each have weight 0.10. Program eligibility uses the training-patient-equal centered cross-half signal above 1e-4. The slide-specific denominator is floored at 0.01. An undefined target Mantel correlation contributes zero loss.",
        "Optimization": f"{args.epochs} epochs per neural arm, AdamW lr={args.lr:g}, weight decay 0.001. Two linear warmup epochs at 0.5 and 0.75 of base LR, then cosine decay to {args.lr * .05:g}. Norm cap 5 is applied independently to the seen, NB and open parameter groups. Each patient contributes one rotating slide per epoch. REx 0.05 on primary CGL. HELIX-A uses {'second' if args.second_order else 'first'}-order TTT, NB and TTT auxiliary weights 0.10, open CGL 0.30 and open weight MSE 0.50. TIGEM teacher weight is 0.05. Closed-form CGL/strong ridge penalties are 0.3/0.1.",
        "Parameter budget": "The 600,000-parameter cap applies to gradient-trained neural models. At 200 genes the CGL and strong ridge arms have 563,800 and 615,000 closed-form readout coefficients, respectively.",
        "Scoring": "Equal slides within patient and equal patients within cohort. Top-8 program axes use training-patient mean fission log cross-covariance. E2 uses the top 15% of paired morphology jumps. E2_beta_cal averages the centered edge slope over halves and eligible genes. E2 RMSE has a nonnegative moment floor. E2 Pearson uses cross-half variance. Mantel r is Pearson over upper-triangular pairs with positive fission variance.",
        "Uncertainty": "5,000 seed-419 patient bootstrap resamples. Paired differences are Full minus comparator. Wins use higher PCC/r/FEVE, smaller MSE/Frobenius, and smaller absolute distance to 1 for contrast ratio and beta calibration. Ties are reported separately. Undefined metrics are omitted with their effective n recorded.",
        "Matched-input controls": "MIST-style local/full-slide attention per protocol; TIGEM-style GATv2 and DeepSpot-style subspot sets adapted to frozen Kaiko inputs. Semantic kNN uses eight cosine neighbors and StrongDecoupledRidge seen predictions.",
    }


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def markdown(report):
    def fmt(x):
        return "—" if x is None else f"{x:.4g}"

    lines = ["# HELIX-A v3 showdown", "", f"Mode **{report['mode']}** · {report['gpu']}", "",
             "## Assumptions & Choices", "", "| Item | Choice |", "|---|---|"]
    for key, value in report["assumptions"].items():
        lines.append(f"| {key} | {value} |")
    for cohort, output in report["cohorts"].items():
        lines += ["", f"## {cohort}", "", "| Arm | Endpoint | Patients | Mean | 95% CI |",
                  "|---|---|---:|---:|---:|"]
        for arm in ARMS:
            for metric, row in output["patient_equal_means"].get(arm, {}).items():
                lo, hi = map(fmt, row["ci95"])
                lines.append(f"| {arm} | {metric} | {row['n']} | {fmt(row['mean'])} | {lo} to {hi} |")
        lines += ["", "### Paired comparisons and ablations", "",
                  "| Comparator | Endpoint | Pairs | Full minus comparator | Paired 95% CI | Full win rate |",
                  "|---|---|---:|---:|---:|---:|"]
        for arm in ARMS:
            for metric, row in output["paired_full_vs_comparator"].get(arm, {}).items():
                lo, hi = map(fmt, row["paired_ci95"])
                lines.append(f"| {arm} | {metric} | {row['n']} | {fmt(row['full_minus_comparator'])} | "
                             f"{lo} to {hi} | {row['full_win_rate']:.0%} |")
    lines += ["", "## Compute", "", "| Fold | Arm | Parameters | Peak allocated bytes | Peak reserved bytes | Seconds |",
              "|---|---|---:|---:|---:|---:|"]
    for fold in report["folds"]:
        for arm, data in fold["models"].items():
            lines.append(f"| {fold['label']} | {arm} | {data.get('parameters', '—')} | "
                         f"{data.get('allocated_peak_bytes', '—')} | {data.get('reserved_peak_bytes', '—')} | "
                         f"{fmt(data.get('fit_and_inference_seconds'))} |")
    lines += ["", "## Sources", "",
              "- Public donor reference. [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)",
              "- Topology-informed gene conditioning. [TIGEM](https://arxiv.org/abs/2611.33792)",
              "- Subspot sets and spatial context. [DeepSpot](https://github.com/ratschlab/he2st)"]
    return "\n".join(lines) + "\n"


def report_paths(prefix):
    return tuple(prefix.parent / f"{prefix.name}.{ext}" for ext in ("md", "json"))


def reserved_output(prefix):
    stems = (V1_OUT_PREFIX, V2_OUT_PREFIX)
    reserved = {path.resolve() for stem in stems for path in report_paths(stem)}
    return (prefix.name.casefold() in {stem.name for stem in stems}
            or any(path.resolve() in reserved for path in report_paths(prefix)))


def write_reports(report, prefix):
    from tempfile import TemporaryDirectory

    paths = report_paths(prefix)
    require(not reserved_output(prefix), "The v1 and v2 report paths are reserved")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="helix_report_", dir=CACHE.parent) as temp:
        stage = Path(temp)
        safe = finite_json(report)
        md, raw = (stage / path.name for path in paths)
        raw.write_text(json.dumps(safe, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        md.write_text(markdown(safe), encoding="utf-8")
        for file, path in zip((md, raw), paths):
            file.replace(path)


def crosswalk_for(symbols):
    # Reuse the locally recorded HGNC crosswalk wherever its mapping is unambiguous.
    prior = ROOT / "results/pilot_p1_enrichment.json"
    if not prior.exists():
        return symbols
    options = defaultdict(set)
    for fold in read_json(prior)["folds"]:
        for gene, name in fold.get("external_gene_map", {}).items():
            if name:
                options[gene].add(name)
    return dict(symbols, **{gene: next(iter(names)) for gene, names in options.items() if len(names) == 1})


def dry_run(plan, archives, stnet, her2, coverage, reference, public_dim, args):
    label, train, query, panel = plan
    seen, unseen = split_genes(panel, coverage)
    require(len(seen) == SEEN and len(unseen) == 50 and not set(seen) & set(unseen), "gene holdout split")
    slides = stnet + her2
    total_size = sum(len(s.xy) for s in slides) * 196 * 64 * 2
    require(total_size < 800_000_000, "cache budget")
    for source, group in zip(archives, (stnet, her2)):
        projection = projection64()
        by_name = {s.name: s for s in group}
        with ZipFile(source) as archive:
            entries = [x.filename.split("/")[0] for x in archive.infolist() if x.filename.endswith("/tokens.npy")]
            require(set(entries) == set(by_name) and len(entries) == len(group), f"{source.name}: token inventory")
            slide = train[0] if source == archives[0] else group[0]
            tokens = np.concatenate(list(archive_tokens(archive, slide, projection)))
        geometry = tissue_geometry(tokens, slide.xy)
        require(np.isfinite(geometry.jump).all() and len(geometry.jump) > 0, "real graph preflight")
        print(f"{source.name}: {slide.name} tokens {tokens.shape}, {len(geometry.jump)} edges, "
              f"jump p50/p95 {np.quantile(geometry.jump, [.5, .95]).round(4).tolist()}", flush=True)
    rows = [count_matrix(s, seen, {}) for s in train]
    audits = {s.name: dict(assay_diagnostics(y, observed), patient=s.patient)
              for s, (y, observed, _) in zip(train, rows)}
    depth = float(patient_mean([np.median(y.sum(1)) for y, _, _ in rows], [s.patient for s in train]))
    seed = stable_hash(SEED, label) % (2 ** 32 - 1)
    assays = {slide.name: prepare_assay(*row, depth, stable_hash(seed, "fit", slide.name))[0]
              for slide, row in zip(train, rows)}
    axes, program_valid = training_programs(train, assays)
    require(axes.shape == (SEEN, 8) and np.isfinite(axes).all() and program_valid.any(),
            "real fission program preflight")
    zero_fractions = [row["zero_fraction"] for row in audits.values()]
    libraries = [row["seen_library_p01_median_p99"][1] for row in audits.values()]
    print(json.dumps({"status": "dry-run passed", "fold": label, "fit_n": len({s.patient for s in train}),
                      "query_n": len({s.patient for s in query}), "stnet_slides": len(stnet),
                      "stnet_patients": len({s.patient for s in stnet}), "her2st_slides": len(her2),
                      "cache_payload_bytes": total_size, "seen": len(seen), "unseen": len(unseen),
                      "unseen_with_scrna": sum(coverage[g] for g in unseen),
                      "train_slide_zero_fraction_range": [min(zero_fractions), max(zero_fractions)],
                      "train_slide_median_library_range": [min(libraries), max(libraries)],
                      "train_max_count": max(row["max_count"] for row in audits.values()),
                      "train_program_axes": axes.shape[1],
                      "train_program_axes_positive": int(program_valid.sum()),
                      "public_singlets": reference["pooled_singlets"],
                      "helix_public_prior_dimensions": public_dim,
                      "tigem_prior_dimensions": public_dim + (0 if args.scrna_only else 17),
                      "epochs": args.epochs},
                     ensure_ascii=True), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Validate live inputs and real-data moments without fitting")
    modes.add_argument("--dev-fold", type=int, choices=range(1, 6), help="Run one STNet outer fold")
    modes.add_argument("--all-folds", action="store_true", help="Complete CV and frozen HER2ST transfer (default)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX,
                        help="Output stem for the v3 Markdown and JSON reports (relative to the project root)")
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--second-order", action="store_true")
    parser.add_argument("--scrna-only", action="store_true", help="Only public GSE96583 features in open readouts")
    parser.add_argument("--msigdb-gmt", type=Path, help="Optional local gene-symbol MSigDB GMT")
    args = parser.parse_args(argv)
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0 or (args.scrna_only and args.msigdb_gmt):
        parser.error("Use positive epochs/lr and select either scRNA-only or GMT augmentation")
    args.out_prefix = ROOT / args.out_prefix
    if reserved_output(args.out_prefix):
        parser.error("--out-prefix must preserve the reserved v1 and v2 reports")

    if not args.dry_run:
        import torch
        from virtualst.models import helix_a

        require(torch.cuda.is_available(), "An available CUDA PyTorch runtime is required for fitting")
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        torch.cuda.set_per_process_memory_fraction(min(.99, (BUDGET - 1) / props.total_memory), device)
        torch.set_float32_matmul_precision("high")

    start = perf_counter()
    manifest = read_json(ROOT / "DATA_MANIFEST.json")
    stnet, her2 = load_cohort(manifest)
    plans = study_plans(stnet, her2, args.dev_fold if not args.dry_run else 1)
    directory = ROOT / manifest["datasets"]["molecular_reference"]["geo_gse96583_batch2"]
    metadata = public_metadata(directory)
    keys = sorted(set().union(*(set(plan[3]) for plan in plans)))
    public, coverage, reference = external_priors(metadata, keys, args.msigdb_gmt, args.scrna_only)
    archives = token_archives(manifest)
    if args.dry_run:
        dry_run(plans[0], archives, stnet, her2, coverage, reference, len(public[keys[0]]), args)
        return
    histology = {}
    with open_token_cache((stnet, her2), archives) as cache:
        for s in stnet + her2:
            tokens = cache[s.name]
            require(tokens.shape == (len(s.xy), 196, 64) and tokens.dtype == np.float16
                    and np.isfinite(tokens).all(), f"{s.name}: invalid compact cached token")
            histology[s.name] = tokens, tissue_geometry(tokens, s.xy), s.embeddings.astype(np.float32)
    design = {name: helix_a.linear_design(tokens, cls, graph)
              for name, (tokens, graph, cls) in histology.items()}
    runner = DeepShowdown(torch, helix_a, histology, args, device)
    crosswalk = crosswalk_for(metadata[1])
    fold_reports, results = [], defaultdict(list)
    for plan in plans:
        fold, rows = fit_and_score(plan, histology, design, public, coverage, crosswalk, args, runner)
        fold_reports.append(fold)
        cohort = "STNet" if plan[0].startswith("STNet") else "HER2ST A1–D1"
        results[cohort].extend(rows)
    report = dict(schema="virtualst.helix_a_showdown.v3",
                  mode=f"dev-fold {args.dev_fold}" if args.dev_fold else "all-folds",
                  gpu=props.name, torch=torch.__version__, elapsed_seconds=perf_counter() - start,
                  cache_bytes=CACHE.stat().st_size, reference=reference,
                  assumptions=assumptions(args), folds=fold_reports,
                  cohorts={key: summarize(rows) for key, rows in results.items()},
                  per_slide=dict(results))
    write_reports(report, args.out_prefix)
    print(f"Finished in {report['elapsed_seconds']:.1f} s. Wrote {args.out_prefix}.md and .json",
          flush=True)


if __name__ == "__main__":
    main()
