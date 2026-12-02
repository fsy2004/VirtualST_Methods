"""Fit an aperture-integrated CoPIR field from completed Job 3C caches.

Real mode takes a source ledger with "slides" keyed by Job 3C cache name
({donor, tissue, accession}), "atlases" entries ({path, tissue, counts_layer,
donor_column, state_column, gene_id_column}), and a source-disjoint
"held_donors" list. Atlas gene IDs must be one-to-one Ensembl IDs. Optional
"bridges" are keyed by assay family and supply {genes, log_efficiency,
fit_donors}; their outputs use the corresponding measured, atlas-covered panel.
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.models.copir_2dgs_field import (
    AnisotropicTissueGaussianField, assay_fraction, grouped_conditional_odds_loss,
    log_cp10k, metacell_dictionary, wald_consistency_loss,
)
from virtualst.models.copir_apertures import Aperture, disk, polygon, square

ENCODERS = ("midnight", "phikon")
HD_THRESHOLDS = {"breast": .0901, "crc": .1292}
ASSUMPTIONS = {
    "Image": "Completed Job 3C terminal CLS and spatial sketches; completed Job 3 STNet terminal CLS "
             "and 112 um spatial pool. Frozen dual encoder caches, four area-pool anchors per "
             "footprint. BF16 image chart on CUDA; FP64 geometry, accumulation and conditional loss.",
    "Geometry": "Cached registration defines physical anchors. Native H&E-coverage cache sites supply "
                "regular seeds and area proxies. Local image structure tensors define the tangent. "
                "Published registration landmarks and H&E-only cell masks require separate inputs.",
    "Inventory": "One-to-one Ensembl IDs, native measured intersection with independent atlas, "
                 "unmeasured features excluded. Measured zeros retained. E3 hides numeric Ensembl "
                 "IDs divisible by five globally and uses the measured seen denominator.",
    "Readout": "Relative reference RNA mass. Unbridged assays are scored on common-panel "
               "composition. No target depth or assay offsets enter prediction.",
    "Training": "Equal source-family, donor and section sampling, 32 crop visits per fitting donor "
                "per epoch. AdamW head LR 3e-4, decay .01, norm clip 1, 5% warmup and cosine. "
                "Separate native and grouped event visits, depth-normalized exact NLL. "
                "Common-panel log1p-CP10k MSE and PCC with native HD local SSIM. "
                "Wald fit uses seen linear-fraction means on the 4x4 to 2x2 upper transition.",
    "Scoring": "Frozen donor holdout, section then donor macro. HD local SSIM uses 7x7 native "
               "16 um windows with fixed panel log1p-CP10k and source-independent 0–log1p(10000) "
               "range. Literature thresholds are reference values. Xenium known-mask comparison "
               "uses area Uniform_Split and the identical predicted parent mass. Count values "
               "are opened after H&E atom construction for held sections.",
    "Scope": "Frozen-cache field arm. Protected/contact donor adaptation, image LoRA, landmark "
             "admission, independent H&E contours and published Img2ST-Net protocol need their "
             "own assets and comparison runs.",
}


@dataclass
class Slide:
    name: str
    donor: str
    tissue: str
    family: str
    xy: np.ndarray
    grid: np.ndarray
    width: float
    features: tuple
    assay: object
    receipt: dict
    aperture: str = "square"
    compact_features: tuple = field(default=(), repr=False)


@dataclass
class Observations:
    xy: np.ndarray
    grid: np.ndarray
    ids: np.ndarray
    apertures: tuple
    area: np.ndarray
    genes: np.ndarray
    counts: object
    pitch: float


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npy(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def versionless(names):
    return np.asarray([str(n).split(".", 1)[0] for n in names])


def register_atlases(entries, base, held, blind):
    import anndata as ad

    atlases, genes, records = [], None, []
    for entry in entries:
        path = base / entry["path"]
        atlas = ad.read_h5ad(path)
        names = versionless(atlas.var[entry["gene_id_column"]].to_numpy())
        valid = np.array([g.startswith("ENSG") and g[4:].isdigit() for g in names])
        names = names[valid]
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: ambiguous atlas gene IDs")
        donor = atlas.obs[entry["donor_column"]].astype(str).to_numpy()
        state = atlas.obs[entry["state_column"]].astype(str).to_numpy()
        if atlas.obs[[entry["donor_column"], entry["state_column"]]].isna().any().any():
            raise ValueError(f"{path}: missing atlas donors or state annotations")
        keep = ~np.isin(donor, list(held))
        if not keep.any():
            raise ValueError(f"{path}: no independent atlas reference cells")
        layer = entry["counts_layer"]
        counts = sparse.csr_matrix(atlas.X if layer == "X" else atlas.layers[layer])[keep][:, valid]
        cells = (None if "n_cells_column" not in entry else
                 atlas.obs[entry["n_cells_column"]].to_numpy()[keep])
        atlases.append((counts, donor[keep], state[keep], names, cells))
        genes = set(names) if genes is None else genes | set(names)
        sizes = (np.ones(len(keep), dtype=int) if cells is None else
                 atlas.obs[entry["n_cells_column"]].to_numpy())
        records.append({"path": str(path), "tissue": entry["tissue"],
                        "cells": int(sizes[keep].sum()), "donors": sorted(set(donor[keep])),
                        "excluded_cells": int(sizes[~keep].sum())})
    if not atlases:
        raise ValueError("At least one independent reference atlas is required")
    genes = np.asarray(sorted(genes))
    seen = np.array([int(g[4:]) % 5 != 0 for g in genes]) if blind else np.ones(len(genes), bool)
    position = {g: i for i, g in enumerate(genes)}
    profiles = []
    for counts, donors, states, names, cells in atlases:
        cols = [position[g] for g in names]
        by_atlas, _ = metacell_dictionary(counts, donors, states, seen[cols], cell_counts=cells)
        out = torch.zeros(len(by_atlas), len(genes), dtype=torch.float64)
        out[:, cols] = by_atlas
        profiles.append(out)
    dictionary = torch.cat(profiles)
    if len(dictionary) > 512:
        raise ValueError("Register at most 512 eligible metacell states across atlases")
    return genes, seen, dictionary, records


def highres_inputs(args, ledger):
    from virtualst.server.geometry_warp import GEOMETRY_VERSION, transform_points

    catalog = read_json(ROOT / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]
    expected = (*catalog["xenium"], "visium_hd_crc", "oliveira_p1", "oliveira_p2", "visium_hd_11mm_tma")
    inventory = read_json(args.job3c / "inventory.json")
    if inventory["status"] != "complete" or set(inventory["slides"]) != set(expected):
        raise ValueError("Job 3C must have a complete seven-cache feature inventory")
    slides = []
    for name in expected:
        path = args.job3c / name
        info = read_json(path / "receipt.json")
        if info != inventory["slides"][name] or info["geometry"] != GEOMETRY_VERSION:
            raise ValueError(f"{name}: stale or inconsistent Job 3C receipt")
        specimen = ledger["slides"][name]
        if not all(specimen.get(key) for key in ("donor", "tissue", "accession")):
            raise ValueError(f"{name}: donor, tissue and accession are required")
        grid, xy, affine = (read_npy(path / f"{n}.npy") for n in ("grid", "xy", "patch_to_he"))
        if (grid.shape != (info["spots"], 2) or grid.dtype.kind not in "iu"
                or np.unique(grid, axis=0).shape != grid.shape
                or not np.allclose(transform_points(affine, [[.5, .5]])[:, 0], xy, atol=.01, rtol=0)):
            raise ValueError(f"{name}: geometry/feature row mismatch")
        family = "xenium" if name in catalog["xenium"] else "hd"
        width = float(info["footprint_um"])
        physical = grid[:, ::-1].astype(float) * width
        if family == "xenium":
            physical += np.asarray(info["origin_xy_um"]) + width / 2
            he_to_um = np.diag([info["xenium_pixel_um"], info["xenium_pixel_um"], 1.])
            he_to_um = he_to_um @ np.asarray(info["he_to_xenium_px"])
            if not np.allclose(transform_points(he_to_um, xy), physical, rtol=0, atol=1e-7):
                raise ValueError(f"{name}: cached H&E affine does not recover tissue coordinates")
            source = args.root / catalog["xenium"][name]
        else:
            expected_xy = transform_points(np.asarray(info["parent_colrow_to_he"]), grid[:, ::-1])
            if not np.allclose(expected_xy, xy, rtol=0, atol=1e-7):
                raise ValueError(f"{name}: cached HD lattice does not recover H&E centers")
            source = (args.source_root / info["matrix"], args.source_root / info["positions"])
        features = tuple(tuple(read_npy(path / f"{key}_{tag}.npy") for tag in ("cls", "tokens"))
                         for key in ENCODERS)
        for key, arrays in zip(ENCODERS, features):
            for tag, values in zip(("cls", "tokens"), arrays):
                if list(values.shape) != info["shapes"][f"{key}_{tag}"] or values.dtype != np.float16:
                    raise ValueError(f"{name}: invalid {key} {tag} cache")
        slides.append(Slide(name, str(specimen["donor"]), specimen["tissue"], family, physical,
                            grid, width, features, source, {**info, **specimen}))
    donors = {s.name: s.donor for s in slides}
    if (donors["visium_hd_crc"] != donors["oliveira_p2"]
            or donors["xenium_breast_rep1"] != donors["xenium_breast_rep2"]):
        raise ValueError("The documented CRC/P2 alias and Xenium breast replicates must share donors")
    return slides


def legacy_inputs(args, cohorts):
    from virtualst.data.dualfm_cohorts import load_histology_cohort

    slides = []
    for cohort in cohorts:
        for slide in load_histology_cohort(args.root, args.job3_work, cohort):
            path = args.job3_work / "features" / cohort / slide.name
            record = read_json(path / "receipt.json")
            if (not np.array_equal(read_npy(path / "ids.npy"), slide.ids)
                    or not np.array_equal(read_npy(path / "xy.npy"), slide.xy)):
                raise ValueError(f"{slide.name}: Job 3 H&E cache row identity mismatch")
            if cohort == "STNet":
                with np.load(args.job3_work / "alignment" / f"{slide.name}.npz", allow_pickle=False) as d:
                    grid = d["grid"]
            else:
                grid = np.zeros((len(slide.ids), 2), int)
            width = 100. if cohort in ("STNet", "HER2ST") else 55.
            slides.append(Slide(slide.name, str(slide.patient), cohort, "st", slide.xy * slide.mpp,
                                grid, width, tuple(read_npy(path / f"{key}.npy") for key in ENCODERS),
                                slide, record, "disk"))
    return slides


def read_10x(path, crosswalk, *, load_counts=True):
    import h5py

    with h5py.File(path) as handle:
        mat = handle["matrix"]
        ids = mat["barcodes"][:].astype(str)
        features = mat["features"]
        raw = features["id"][:].astype(str)
        labels = features["name"][:].astype(str)
        genes = np.array([identifier if identifier.startswith("ENSG") else crosswalk.get(label, "")
                          for identifier, label in zip(versionless(raw), labels)])
        include = (features["feature_type"][:].astype(str) == "Gene Expression") & (genes != "")
        counts = (sparse.csc_matrix((mat["data"][:], mat["indices"][:], mat["indptr"][:]),
                                    shape=tuple(mat["shape"][:])).T.tocsr()[:, include]
                  if load_counts else None)
    genes = genes[include]
    if len(set(genes)) != len(genes):
        raise ValueError(f"{path}: ambiguous mapped gene IDs")
    return ids, genes, counts


def observations(slide, args, crosswalk, *, load_counts=True):
    """Use design identities for HD and official polygons for Xenium measurements."""
    if slide.family == "st":
        from virtualst.data.dualfm_assays import load_assay

        cache = args.job3_work / "assays" / slide.assay.cohort / slide.name
        with np.load(cache / "meta.npz", allow_pickle=False) as d:
            genes, ids = d["genes"], d["ids"]
            missing = np.asarray(d["missing_spots"], dtype=str) if "missing_spots" in d else []
        if not np.array_equal(ids, slide.assay.ids):
            raise ValueError(f"{slide.name}: native cache identity mismatch")
        genes = np.asarray([g if g.startswith("ENSG") else crosswalk.get(g, g) for g in genes])
        if len(set(genes)) != len(genes):
            raise ValueError(f"{slide.name}: ambiguous mapped gene IDs")
        rows = np.flatnonzero(~np.isin(ids, missing))
        counts = load_assay(slide.assay, args.job3_work / "assays").counts[rows] if load_counts else None
        xy = slide.xy[rows]
        area = np.full(len(rows), np.pi * (slide.width / 2) ** 2)
        return Observations(xy, slide.grid[rows], ids[rows], None, area, genes, counts, slide.width)

    if slide.family == "hd":
        from virtualst.data.dualfm_highres import read_hd

        matrix, positions = slide.assay
        pitch = int(slide.receipt["native_input_bin_um"])
        grid, _ = read_hd(matrix, positions, pitch)
        crop_grid = grid // int(slide.width / pitch)
        allowed = {tuple(rc) for rc in slide.grid}
        rows = np.flatnonzero([tuple(rc) in allowed for rc in crop_grid])
        offset = (pitch - slide.width) / 2
        xy = grid[rows, ::-1].astype(float) * pitch + offset
        ids, genes, counts = read_10x(matrix, crosswalk, load_counts=load_counts)
        return Observations(xy, grid[rows], ids[rows], None, np.full(len(rows), pitch**2), genes,
                            counts[rows] if load_counts else None, pitch)

    import h5py
    import pandas as pd
    import shapely

    matrix = slide.assay / "cell_feature_matrix.h5"
    with h5py.File(matrix) as handle:
        barcodes = handle["matrix/barcodes"][:].astype(str)
    cells = pd.read_parquet(slide.assay / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    cells["cell_id"] = cells["cell_id"].astype(str)
    row_xy = cells.set_index("cell_id", verify_integrity=True).loc[barcodes].to_numpy()
    origin = np.asarray(slide.receipt["origin_xy_um"])
    grid = np.floor((row_xy - origin) / slide.width).astype(np.int64)[:, ::-1]
    allowed = {tuple(rc) for rc in slide.grid}
    indices = {barcode: i for i, barcode in enumerate(barcodes) if tuple(grid[i]) in allowed}
    vertices = pd.read_parquet(slide.assay / "cell_boundaries.parquet",
                               columns=["cell_id", "vertex_x", "vertex_y"])
    native_rows = vertices["cell_id"].astype(str).map(indices)
    eligible = native_rows.notna().to_numpy()
    xy = vertices.loc[eligible, ["vertex_x", "vertex_y"]].to_numpy()
    native_rows = native_rows[eligible].to_numpy(dtype=np.int64)
    source_ids, groups, lengths = np.unique(native_rows, return_inverse=True, return_counts=True)
    enough = lengths >= 3
    source_ids = source_ids[enough]
    admit = enough[groups]
    groups = np.cumsum(enough)[groups[admit]] - 1
    order = np.argsort(groups, kind="stable")
    rings = shapely.linearrings(xy[admit][order], indices=groups[order])
    shapes = shapely.polygons(rings)
    areas = shapely.area(shapes)
    good = shapely.is_valid(shapes) & (areas > 0)
    valid = source_ids[good]
    if not len(valid):
        raise ValueError(f"{slide.name}: no admitted native cell polygons")
    shapes = shapely.orient_polygons(shapes[good])
    bounds = shapely.bounds(shapes).reshape(-1, 2, 2)
    coords, group = shapely.get_coordinates(shapes, return_index=True)
    edges = group[:-1] == group[1:]
    lines = np.stack((coords[:-1][edges], coords[1:][edges]), axis=1)
    breaks = np.cumsum(np.bincount(group) - 1)[:-1]
    apertures = tuple(Aperture(local, (), bound)
                      for local, bound in zip(np.split(lines, breaks), bounds))
    ids, genes, counts = read_10x(matrix, crosswalk, load_counts=load_counts)
    return Observations(row_xy[valid], grid[valid], ids[valid], apertures, areas[good],
                        genes, counts[valid] if load_counts else None, slide.width)


@lru_cache
def legacy_sketch(dimension):
    from virtualst.server.encoders import OrthonormalSketcher
    return OrthonormalSketcher(dimension, 64, 42).axes


def compact_patch_features(slide):
    compact = []
    for features in slide.features:
        if slide.family == "st":
            raw = features[:, 0, -1]
            cls = raw[:, 0]
            axes = legacy_sketch(raw.shape[-1])
        else:
            cls, raw = features
        reduced = np.empty((len(cls), 4, 64), dtype=np.float32)
        for lo in range(0, len(cls), 512):
            block = slice(lo, lo + 512)
            if slide.family == "st":
                tokens = (np.asarray(raw[block, 1:17], dtype=np.float32) @ axes).reshape(-1, 4, 4, 64)
            else:
                tokens = np.asarray(raw[block], dtype=np.float32)
            side = tokens.shape[1] // 2
            reduced[block] = tokens.reshape(-1, 2, side, 2, side, 64).mean((2, 4)).reshape(-1, 4, 64)
        compact.append((cls, reduced))
    return tuple(compact)


def patch_views(slide, rows):
    """Return four registered quadrant features per captured H&E footprint."""
    if not slide.compact_features:
        slide.compact_features = compact_patch_features(slide)
    out = []
    for cls, reduced in slide.compact_features:
        cls = np.asarray(cls[rows], dtype=np.float32)
        out.append(np.concatenate((np.broadcast_to(cls[:, None], (len(rows), 4, cls.shape[-1])),
                                   reduced[rows]), axis=-1).reshape(4 * len(rows), -1))
    return out


def encode_atoms(model, slide, rows, device, *, scale=1.):
    local = patch_views(slide, rows)
    offset = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * (slide.width / 4)
    xy = (slide.xy[rows, None] + offset).reshape(-1, 2)
    tensor = lambda a: torch.as_tensor(a, device=device)
    area = tensor(np.full(len(xy), slide.width**2 / 4))
    local_texture = local[0][:, -64:].reshape(-1, 2, 2, 64)
    gx = (local_texture[:, :, 1] - local_texture[:, :, 0]).mean(1)
    gy = (local_texture[:, 1] - local_texture[:, 0]).mean(1)
    xx, yy, cross = (gx**2).mean(1), (gy**2).mean(1), (gx * gy).mean(1)
    tangent = np.repeat(.5 * np.arctan2(2 * cross, xx - yy) + np.pi / 2, 4)
    coherence = np.repeat(np.hypot(xx - yy, 2 * cross) / np.maximum(xx + yy, 1e-12), 4)
    # The same low-pass difference uses the upper or lower physical wavelength.
    distance, near = cKDTree(xy).query(xy, k=min(32, len(xy)))
    sd = slide.width * scale / 2
    weight = np.exp(-.5 * (distance / sd)**2).astype(np.float32)
    weight /= weight.sum(1, keepdims=True)
    k = near.shape[1]
    local = tuple(map(tensor, local))
    smoothing = torch.sparse_csr_tensor(
        tensor(np.arange(len(xy) + 1) * k), tensor(near.reshape(-1)),
        tensor(weight.reshape(-1)), size=(len(xy), len(xy)), device=device,
    )
    average = tuple(torch.sparse.mm(smoothing, value) for value in local)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(local, tensor(xy), area, tangent=tensor(tangent),
                     coherence=tensor(coherence), coarse_views=average)


def measurement_apertures(slide, obs, rows):
    if obs.apertures is not None:
        return tuple(obs.apertures[i] for i in rows)
    aperture = disk if slide.aperture == "disk" else square
    return tuple(aperture(xy, obs.pitch) for xy in obs.xy[rows])


def columns_for(obs, genes, eligible):
    lookup = {gene: j for j, gene in enumerate(obs.genes)}
    model = np.asarray([i for i in np.flatnonzero(eligible) if genes[i] in lookup], dtype=np.int64)
    return model, np.asarray([lookup[genes[i]] for i in model], dtype=np.int64)


def panel_efficiency(bridges, slide, panel, device):
    bridge = bridges.get(slide.family)
    if bridge is None:
        return None
    if any(g not in bridge for g in panel):
        raise ValueError(f"{slide.name}: source assay bridge does not cover its modeled inventory")
    return torch.tensor([bridge[g] for g in panel], dtype=torch.float64, device=device)


def exact_tables(mass, counts, xy, rng, events, *, grouped):
    """Sample geometry-defined contiguous or slide-wide tables and ratio pairs."""
    n, g = counts.shape
    if n < 2 or g < 2:
        return mass.sum() * 0, 0, 0
    abundant = np.argsort(-counts.sum(0), kind="stable")[:max(2, min(50, g // 4))]
    terms, useful = [], 0
    neighborhood = cKDTree(xy)
    for i in range(events):
        count = min(n, 4 if grouped else 2)
        first = int(rng.integers(n))
        if i % 2:
            rows = rng.choice(n, size=count, replace=False)
        else:
            rows = neighborhood.query(xy[first], k=count)[1]
        mode = i % 4
        if mode in (0, 1):
            cols = rng.choice(abundant, size=2, replace=False)
        elif mode == 2:
            one = rng.choice(abundant)
            other = rng.integers(g - 1)
            cols = np.array([one, other + (other >= one)])
        else:
            cols = rng.choice(g, size=2, replace=False)
        observed = counts[np.ix_(rows, cols)]
        if grouped:
            # Spatial ordering only determines which native rows are coarsened.
            rows_order = np.lexsort((xy[rows, 0], xy[rows, 1]))
            groups = np.empty(count, dtype=int)
            groups[rows_order] = np.arange(count) // ((count + 1) // 2)
        else:
            groups = np.arange(count)
        useful += int((observed.sum(0) > 0).all()
                      and len(np.unique(groups[observed.sum(1) > 0])) >= 2)
        terms.append(grouped_conditional_odds_loss(mass[rows][:, cols], observed, groups)
                     / max(1, observed.sum()))
    return torch.stack(terms).mean(), useful, len(terms)


def pcc(pred, target):
    x, y = pred - pred.mean(0), target - target.mean(0)
    corr = (x * y).sum(0) / (x.square().sum(0) * y.square().sum(0)).clamp_min(1e-20).sqrt()
    return corr, y.square().sum(0) > 0


def ssim_windows(pred, target, grid, *, full=False):
    """Differentiable uniform-window SSIM at native 16 um lattice centers."""
    lookup = {tuple(rc): i for i, rc in enumerate(grid)}
    if not lookup:
        return None
    offset = [(r, c) for r in range(-3, 4) for c in range(-3, 4)]
    windows = [[lookup.get((r + dr, c + dc), -1) for dr, dc in offset] for r, c in grid]
    rows = np.asarray(windows, dtype=np.int64)
    valid = rows >= 0
    keep = valid.sum(1) >= (49 if full else 4)
    if not keep.any():
        return None
    idx, mask = rows[keep].clip(min=0), valid[keep]
    c1, c2 = (.02 * np.log1p(10_000))**2, (.05 * np.log1p(10_000))**2
    total = pred.new_zeros(())
    for start in range(0, len(idx), 64):
        batch = slice(start, start + 64)
        x, y = pred[idx[batch]], target[idx[batch]]
        weights = torch.as_tensor(mask[batch], dtype=pred.dtype, device=pred.device)
        weights = (weights / weights.sum(1, keepdim=True))[:, :, None]
        mx, my = (weights * x).sum(1), (weights * y).sum(1)
        dx, dy = x - mx[:, None], y - my[:, None]
        vx, vy, cov = [(weights * z).sum(1) for z in (dx.square(), dy.square(), dx * dy)]
        total = total + (((2 * mx * my + c1) * (2 * cov + c2)) /
                          ((mx.square() + my.square() + c1) * (vx + vy + c2))).sum()
    return total / (len(idx) * pred.shape[1])


def wald_targets(counts, grid):
    _, child, n = np.unique(grid // 2, axis=0, return_inverse=True, return_counts=True)
    depth = counts.sum(1)
    weight = (depth > 0).astype(np.float64)
    child_xy = np.unique(grid // 2, axis=0)
    size = np.bincount(child, weights=weight, minlength=len(n))
    parents, parent, n_child = np.unique(child_xy // 2, axis=0, return_inverse=True, return_counts=True)
    complete = (n == 4) & (size > 0)
    parent_complete = np.bincount(parent, weights=complete, minlength=len(parents)) == 4
    rows = complete[child] & parent_complete[parent[child]]
    if not rows.any():
        return None
    ids, group = np.unique(child[rows], return_inverse=True)
    target = np.zeros((len(ids), counts.shape[1]))
    proportions = counts[rows] / np.maximum(depth[rows, None], 1)
    np.add.at(target, group, proportions)
    target /= size[ids, None]
    # Scale is computed on fitting upper-aggregate targets only.
    scale = np.maximum(np.sqrt(np.mean(np.square(target - target.mean(0)), axis=0)), 1e-3)
    return rows, group, parent[ids], weight[rows], target, scale


def fit_crop(model, slide, obs, panel, assay_columns, efficiency, device, rng, args, *, grouped,
             obs_tree=None, seed_tree=None):
    size = min(args.crop_rows, len(obs.xy))
    obs_tree = cKDTree(obs.xy) if obs_tree is None else obs_tree
    rows = obs_tree.query(obs.xy[rng.integers(len(obs.xy))], k=size)[1]
    rows = np.atleast_1d(rows)
    lo, hi = obs.xy[rows].min(0), obs.xy[rows].max(0)
    margin = 9 * 40. + 4 * slide.width
    candidates = (np.arange(len(slide.xy)) if seed_tree is None else np.asarray(
        seed_tree.query_ball_point((lo + hi)/2, (hi - lo).max()/2 + margin + 1e-8, p=np.inf,
                                   return_sorted=True), dtype=np.int64))
    local = slide.xy[candidates]
    seeds = candidates[np.all((local >= lo - margin) & (local <= hi + margin), axis=1)]
    counts = obs.counts[rows][:, assay_columns].toarray()
    wald = (wald_targets(counts, obs.grid[rows])
            if slide.family == "hd" and (args.arm == "wald" or efficiency is not None) else None)
    atoms = encode_atoms(model, slide, seeds, device, scale=2. if args.arm == "wald" else 1.)
    mass = model.integrate(atoms, measurement_apertures(slide, obs, rows), panel,
                           max_pair_nodes=args.pair_nodes, recompute=device.type == "cuda")
    if args.arm == "wald":
        if wald is None:
            return mass.sum() * 0, 0, 0
        mask, child, parent, weight, target, scale = wald
        tensors = [torch.as_tensor(x, device=device) for x in (child, parent, weight, target, scale)]
        return wald_consistency_loss(assay_fraction(mass[mask], efficiency), *tensors), 0, 0
    conditional, useful, tested = exact_tables(mass, counts, obs.xy[rows], rng,
                                              args.tables, grouped=grouped)
    ok = counts.sum(1) > 0
    if not ok.any():
        return conditional, useful, tested
    native = torch.from_numpy(counts[ok].astype(np.float64)).to(device)
    pred, true = log_cp10k(mass[ok], efficiency), log_cp10k(native)
    corr, varying = pcc(pred, true)
    mse = F.mse_loss(pred, true) / true.var(0, correction=0).mean().clamp_min(1e-4)
    loss = (.5 if grouped else 1.) * conditional + mse
    if varying.any():
        loss = loss + .25 * (1 - corr[varying].mean())
    if slide.family == "hd" and obs.pitch == 16:
        structural = ssim_windows(pred, true, obs.grid[rows][ok])
        if structural is not None:
            loss += .1 * (1 - structural)
    if wald is not None and efficiency is not None:
        mask, child, parent, weight, target, scale = wald
        tensors = [torch.as_tensor(x, device=device) for x in (child, parent, weight, target, scale)]
        loss += .1 * wald_consistency_loss(assay_fraction(mass[mask], efficiency), *tensors)
    return loss, useful, tested


def slide_audit(slide, obs):
    counts = obs.counts
    depth = np.asarray(counts.sum(1)).ravel()
    return {"slide": slide.name, "donor": slide.donor, "tissue": slide.tissue,
            "assay": slide.family, "accession": slide.receipt.get("accession"), "shape": list(counts.shape),
            "zero_fraction": 1 - counts.count_nonzero() / np.prod(counts.shape),
            "zero_libraries": int((depth == 0).sum()), "max_count": int(counts.max()),
            "library_quantiles_0_50_95_99_100": np.quantile(depth, [0, .5, .95, .99, 1]).tolist()}


def fit_model(model, slides, observed, genes, seen, bridges, device, args):
    rng = np.random.default_rng(args.seed)
    families = defaultdict(lambda: defaultdict(list))
    panels, trees = {}, {}
    for slide in slides:
        obs = observed[slide.name]
        panel, columns = columns_for(obs, genes, seen)
        if len(panel) < 2 or not len(obs.xy):
            raise ValueError(f"{slide.name}: no eligible measured atlas inventory")
        if args.arm == "wald" and (slide.family != "hd" or slide.family not in bridges):
            continue
        panels[slide.name] = panel, columns, panel_efficiency(bridges, slide, genes[panel], device)
        trees[slide.name] = cKDTree(obs.xy), cKDTree(slide.xy)
        families[slide.family][slide.donor].append(slide)
    if not families:
        raise ValueError("No eligible fitting source; strict Wald requires a source HD assay bridge")
    names = tuple(sorted(families))
    donor_count = len({slide.donor for slide in slides if slide.name in panels})
    visits = args.visits_per_donor * donor_count
    batch = args.microbatch or min(4, donor_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    train_trace, step, emitted = [], 0, 0
    last_progress = monotonic()
    for epoch in range(args.epochs):
        values, useful, tested = [], 0, 0
        done = 0
        while done < visits:
            take = min(batch, visits - done)
            optimizer.zero_grad(set_to_none=True)
            used, losses = set(), []
            for i in range(take):
                family = names[(done + i + epoch) % len(names)]
                pool = families[family]
                other = sorted(set(pool) - used)
                donor = rng.choice(other or sorted(pool))
                used.add(donor)
                slide = pool[donor][rng.integers(len(pool[donor]))]
                loss, informative, sampled = fit_crop(
                    model, slide, observed[slide.name], *panels[slide.name], device, rng, args,
                    grouped=bool((done + i + epoch) % 2),
                    obs_tree=trees[slide.name][0], seed_tree=trees[slide.name][1])
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"{slide.name}: nonfinite fit loss")
                losses.append(loss)
                useful += informative
                tested += sampled
            combined = torch.stack(losses).mean()
            combined.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            progress = (epoch * visits + done + take / 2) / (args.epochs * visits)
            factor = min(1., progress / .05) if progress < .05 else .5 * (
                1 + np.cos(np.pi * (progress - .05) / .95))
            optimizer.param_groups[0]["lr"] = float(3e-4 * factor)
            optimizer.step()
            values.append(float(combined.detach().cpu()))
            done += take
            step += 1
            emitted += take
            if monotonic() - last_progress >= 30:
                print(f"Epoch {epoch + 1}/{args.epochs}: {done}/{visits} crops, "
                      f"microbatch {batch}", flush=True)
                last_progress = monotonic()
            if device.type == "cuda" and not args.microbatch and step % 5 == 0:
                free, capacity = torch.cuda.mem_get_info(device)
                if free > (1 - args.vram_fraction) * capacity:
                    batch = min(args.max_microbatch, max(batch + 1, int(batch * 1.25)))
                else:
                    batch = max(1, batch // 2)
        record = {"epoch": epoch + 1, "loss": float(np.mean(values)), "events": tested,
                  "informative_events": useful, "effective_microbatch": batch, "steps": step, "crops": emitted}
        train_trace.append(record)
        print(json.dumps(record), flush=True)
    return train_trace


@torch.no_grad()
def frozen_atoms(model, slide, device, block):
    index = cKDTree(slide.xy)
    chunks = []
    for rows in np.array_split(np.arange(len(slide.xy)), max(1, int(np.ceil(len(slide.xy) / block)))):
        _, near = index.query(slide.xy[rows], k=min(16, len(slide.xy)))
        halo = np.unique(np.concatenate((rows, near.ravel())))
        subset = np.flatnonzero(np.isin(halo, rows))
        atom_rows = (4 * subset[:, None] + np.arange(4)).ravel()
        atoms = encode_atoms(model, slide, halo, device)
        chunks.append(type(atoms)(*[getattr(atoms, f.name)[atom_rows] if getattr(atoms, f.name) is not None
                                    else None for f in fields(atoms)]))
    return type(chunks[0])(*[torch.cat([getattr(c, f.name) for c in chunks])
                             if getattr(chunks[0], f.name) is not None else None for f in fields(chunks[0])])


def contrast_by_parent(values, groups):
    size = np.bincount(groups)
    means = np.zeros((len(size), values.shape[1]))
    np.add.at(means, groups, values)
    return values - (means / size[:, None])[groups]


def equal_parent_cell_scores(predicted, target, area, grid, pred_depth, true_depth):
    _, parent, size = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    dtype = predicted.dtype
    total_mass = np.zeros((len(size), predicted.shape[1]), dtype=dtype)
    np.add.at(total_mass, parent, predicted)
    area_total = np.bincount(parent, weights=area)[parent]
    uniform = total_mass[parent] * (area / area_total)[:, None]
    pm = np.bincount(parent, weights=pred_depth)[parent]
    ym = np.bincount(parent, weights=true_depth)[parent]
    keep = (size[parent] >= 2) & (ym > 0) & (pm > 0)
    if not keep.any():
        return None
    _, group = np.unique(parent[keep], return_inverse=True)
    scale = lambda a, depth: contrast_by_parent(np.log1p(10_000 * a[keep] / depth[keep, None]), group)
    y = scale(target, ym)
    result = {"cells": int(keep.sum()), "parents": len(np.unique(group))}
    for label, x in (("field", scale(predicted, pm)), ("Uniform_Split", scale(uniform, pm))):
        r, valid = pcc(torch.from_numpy(x), torch.from_numpy(y))
        result[label] = {"within_pcc": float(r[valid].mean()) if valid.any() else None,
                         "within_rmse": float(np.sqrt(np.square(x - y).mean()))}
    return result


def top_genes(slides, observed, genes, seen):
    donors = defaultdict(list)
    for slide in slides:
        obs = observed[slide.name]
        model, cols = columns_for(obs, genes, seen)
        available = obs.counts[:, cols].astype(np.float64).tocsr()
        depth = np.asarray(available.sum(1)).ravel()
        available.data *= np.repeat(10_000 / np.maximum(depth, 1), np.diff(available.indptr))
        np.log1p(available.data, out=available.data)
        scores = np.full(len(genes), np.nan)
        scores[model] = np.asarray(available.power(2).mean(0) - np.square(available.mean(0))).ravel()
        donors[slide.donor].append(scores)

    def present_mean(values):
        values = np.asarray(values)
        n = np.isfinite(values).sum(0)
        return np.divide(np.nansum(values, axis=0), n, out=np.full(len(genes), np.nan), where=n > 0)

    score = present_mean([present_mean(rows) for rows in donors.values()])
    return np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")


def baseline_features(slide, xy):
    _, nearest = cKDTree(slide.xy).query(xy)
    unique, inverse = np.unique(nearest, return_inverse=True)
    pairs = patch_views(slide, unique)
    bank = [v.reshape(len(unique), 4, -1)[:, :, -64:].mean(1) for v in pairs]
    return np.concatenate(bank, axis=1)[inverse]


def fit_same_atlas_krr(slides, observed, model, genes, seen, ordered, seed):
    """Source-only RBF KRR of simplex mixtures deconvolved on permitted seen genes."""
    rng = np.random.default_rng(seed)
    features, labels, weights = [], [], []
    dictionary = model.dictionary.detach().cpu().numpy()
    sections = defaultdict(int)
    for slide in slides:
        sections[slide.donor] += 1
    for slide in slides:
        obs = observed[slide.name]
        model_cols, assay = columns_for(obs, genes, seen)
        subset = rng.choice(len(obs.xy), min(16, len(obs.xy)), replace=False)
        heavy = set(ordered[:250])
        select = np.array([c in heavy for c in model_cols])
        if select.sum() < 2:
            continue
        design = dictionary[:, model_cols[select]]
        design = design / np.maximum(design.sum(1, keepdims=True), 1e-30)
        raw = obs.counts[subset][:, assay[select]].toarray()
        totals = raw.sum(1)
        if not (totals > 0).any():
            continue
        good = totals > 0
        y = raw[good] / totals[good, None]
        target = np.full((len(y), len(dictionary)), 1 / len(dictionary))
        gram = design @ design.T
        cross = y @ design.T
        rate = 1 / max(float(np.linalg.norm(gram, 2)), 1e-9)
        k = np.arange(1, len(dictionary) + 1)
        for _ in range(25):
            update = target - rate * (target @ gram - cross)
            ranked = np.sort(update, axis=1)[:, ::-1]
            threshold = (ranked.cumsum(1) - 1) / k
            shift = threshold[np.arange(len(y)), (ranked > threshold).sum(1) - 1]
            target = np.maximum(update - shift[:, None], 0)
        features.append(baseline_features(slide, obs.xy[subset[good]]))
        labels.append(target)
        weights.extend([1 / (len(y) * sections[slide.donor])] * len(y))
    if not features:
        raise ValueError("Same-atlas KRR needs source examples with seen expression")
    from scipy.spatial.distance import cdist

    x, labels = np.vstack(features), np.vstack(labels)
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-4)
    x = (x - center) / scale
    distances = cdist(x, x, "sqeuclidean")
    sigma = max(float(np.median(distances)), 1e-8)
    kernel = np.exp(-distances / sigma)
    weight = np.asarray(weights)
    kernel.flat[::len(kernel) + 1] += .01 * weight.mean() / weight
    coefficient = np.linalg.solve(kernel, labels)

    def predict(slide, xy):
        z = (baseline_features(slide, xy) - center) / scale
        state = np.maximum(np.exp(-cdist(z, x, "sqeuclidean") / sigma) @ coefficient, 0)
        sums = state.sum(1, keepdims=True)
        return np.divide(state, sums, out=np.full_like(state, 1 / len(dictionary)), where=sums > 0)

    return predict


def render_one(model, atoms, slide, geometry, panel, denominator, options, args):
    """Render on blinded geometry and retain just scored genes and their denominator."""
    genes, rel = np.unique(np.concatenate((panel, denominator)), return_inverse=True)
    num, den = rel[:len(panel)], rel[len(panel):]
    output, totals = [], []
    if not len(geometry.xy):
        raise ValueError(f"{slide.name}: no registered measurement apertures")
    centers = atoms.center.detach().cpu().numpy()
    radius = float(9 * atoms.sigma_max.detach().max().cpu())
    tree = cKDTree(centers)
    for start in range(0, len(geometry.xy), args.render_rows):
        rows = np.arange(start, min(start + args.render_rows, len(geometry.xy)))
        apertures = measurement_apertures(slide, geometry, rows)
        lower, upper = np.stack([a.bounds for a in apertures]).transpose(1, 0, 2)
        near = tree.query_ball_point((lower + upper) / 2, radius + np.linalg.norm(upper - lower, axis=1) / 2)
        ids = np.unique(np.concatenate([np.asarray(r, dtype=np.int64) for r in near]))
        local = type(atoms)(*[getattr(atoms, f.name)[ids] if getattr(atoms, f.name) is not None
                               else None for f in fields(atoms)])
        mass = model.integrate(local, apertures, genes, max_pair_nodes=args.pair_nodes)
        if options is not None:
            mass = mass * options
        output.append(mass[:, num].cpu().numpy())
        totals.append(mass[:, den].sum(1).cpu().numpy())
    return np.concatenate(output), np.concatenate(totals)


@torch.no_grad()
def score_slide(model, slide, geometry, assay_loader, genes, seen, ordered, bridges, device, args, krr):
    atoms = frozen_atoms(model, slide, device, args.render_rows)
    obs = geometry
    denominator, native_den = columns_for(obs, genes, seen)
    eligible = np.isin(genes, obs.genes)
    if args.arm == "e3":
        atlas_supported = model.dictionary.any(dim=0).cpu().numpy()
        panel = np.flatnonzero(eligible & ~seen & atlas_supported)
    else:
        panel = ordered[(eligible & seen)[ordered]][:250]
    if not len(panel) or not len(denominator):
        return {"slide": slide.name, "donor": slide.donor, "tissue": slide.tissue,
                "assay": slide.family, "status": "no eligible genes"}
    lookup = {g: i for i, g in enumerate(obs.genes)}
    native_cols = [lookup[genes[i]] for i in panel]
    bridge = bridges.get(slide.family)
    efficiency = None
    if bridge is not None and args.arm != "e3":
        efficiency = panel_efficiency(bridges, slide, genes[np.union1d(panel, denominator)], device).exp()
    predicted, pred_depth = render_one(model, atoms, slide, obs, panel, denominator, efficiency, args)
    # Query count values are opened only after the field's measurement render.
    counts = assay_loader()
    truth = counts[:, native_cols].toarray()
    depth = np.asarray(counts[:, native_den].sum(1)).ravel()
    a = np.log1p(10_000 * predicted / np.maximum(pred_depth[:, None], 1e-30))
    b = np.log1p(10_000 * truth / np.maximum(depth[:, None], 1))
    keep = depth > 0
    report = slide_audit(slide, Observations(obs.xy, obs.grid, obs.ids, obs.apertures, obs.area,
                                             obs.genes, counts, obs.pitch))
    report.update({"score_rows": int(keep.sum()), "score_genes": len(panel),
                   "aggregation_unit": slide.receipt.get("aggregation_unit", "donor"),
                   "scale": "bridged_panel" if efficiency is not None else "common_panel"})
    if not keep.any():
        return report
    x, y = (torch.from_numpy(value[keep]) for value in (a, b))
    r, valid = pcc(x, y)
    mse = (x - y).square().mean(0)
    report.update({"pcc": float(r[valid].mean()) if valid.any() else None, "mse": float(mse.mean()),
                   "per_gene": {genes[j]: {"pcc": float(v) if ok else None, "mse": float(m)}
                                for j, v, ok, m in zip(panel, r, valid, mse)}})
    if slide.family == "hd" and obs.pitch == 16 and args.arm != "e3":
        # Chunk by score windows to cap the temporary [site, 49, gene] tensor.
        ssim = ssim_windows(x, y, obs.grid[keep], full=True)
        report["native16_local_ssim"] = None if ssim is None else float(ssim)
        _, group = np.unique(obs.grid[keep] // 4, axis=0, return_inverse=True)
        report["within64_rmse"] = float(np.sqrt(np.square(contrast_by_parent((a - b)[keep], group)).mean()))
        report["literature_reference_ssim_st"] = HD_THRESHOLDS.get(slide.tissue.lower())
    if slide.family == "xenium" and args.arm != "e3":
        report["vendor_known_support"] = equal_parent_cell_scores(predicted, truth, obs.area, obs.grid,
                                                                 pred_depth, depth)
    if krr is not None:
        dictionary = model.dictionary.detach().cpu().numpy()
        chunks = []
        for rows in np.array_split(np.flatnonzero(keep), max(1, int(np.ceil(keep.sum() / args.render_rows)))):
            state = krr(slide, obs.xy[rows])
            chunks.append(np.log1p(10_000 * (state @ dictionary[:, panel]) /
                                   np.maximum(state @ dictionary[:, denominator].sum(1, keepdims=True), 1e-30)))
        comp, valid = pcc(torch.from_numpy(np.concatenate(chunks)), y)
        report["same_atlas_krr_pcc"] = float(comp[valid].mean()) if valid.any() else None
    return report


def write_report(prefix, report, temp_dir):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    rows = ["# CoPIR-Field Job 4", "", f"Run mode — {report['mode']} / {report['arm']}", "",
            "## Assumptions & Choices", "", "| Choice | Implementation |", "|---|---|"]
    rows.extend(f"| {key} | {value} |" for key, value in report["assumptions"].items())
    rows += ["", "## Held-donor results", "",
             "| Assay | Tissue | Donors | PCC | MSE | Native 16 um local SSIM |",
             "|---|---|---:|---:|---:|---:|"]
    for d in report["macro"]:
        metric = lambda key: format(d[key], ".6g") if d.get(key) is not None else "—"
        rows.append(f"| {d['assay']} | {d['tissue']} | {d['donors']} | {metric('pcc')} | "
                    f"{metric('mse')} | {metric('native16_local_ssim')} |")
    for key, note in report["pending"].items():
        rows.append(f"\n- **{key}** — {note}")
    with TemporaryDirectory(prefix="job4-report-", dir=temp_dir) as tmp:
        for suffix, data in ((".json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
                             (".md", "\n".join(rows) + "\n")):
            path = Path(tmp) / ("report" + suffix)
            path.write_text(data, encoding="utf-8")
            path.replace(prefix.with_suffix(suffix))


def macro_scores(scores):
    measures = ("pcc", "mse", "native16_local_ssim", "within64_rmse", "same_atlas_krr_pcc")
    measures += ("field_within_pcc", "field_within_rmse", "Uniform_Split_within_pcc",
                 "Uniform_Split_within_rmse")
    records = defaultdict(lambda: defaultdict(list))
    for score in scores:
        if score.get("aggregation_unit", "donor") != "donor":
            continue
        data = score.copy()
        for label, metrics in (score.get("vendor_known_support") or {}).items():
            if isinstance(metrics, dict):
                data.update({f"{label}_{key}": value for key, value in metrics.items()})
        records[(score["assay"], score["tissue"])][score["donor"]].append(data)
    output = []
    for (assay, tissue), patients in sorted(records.items()):
        macro = {"assay": assay, "tissue": tissue, "donors": len(patients), "per_donor": {}}
        for key in measures:
            donor_values = []
            for donor, sections in patients.items():
                values = [s[key] for s in sections if s.get(key) is not None]
                if values:
                    value = float(np.mean(values))
                    donor_values.append(value)
                    macro["per_donor"].setdefault(donor, {})[key] = value
            if donor_values:
                macro[key] = float(np.mean(donor_values))
                macro.setdefault("eligible_donors", {})[key] = len(donor_values)
        output.append(macro)
    return output


def synthetic_inputs(seed):
    rng = np.random.default_rng(seed)
    genes = np.array([f"ENSG{j:011d}" for j in range(1, 11)])
    seen = np.array([True] * 8 + [False] * 2)
    dictionary = torch.tensor(rng.gamma(2, 1, (4, 10)), dtype=torch.float64)
    slides, observed = [], {}
    for i, (family, width) in enumerate((("st", 55), ("hd", 16), ("xenium", 22), ("hd", 16))):
        grid = np.indices((4, 4)).reshape(2, -1).T
        xy = grid[:, ::-1] * width
        arrays = tuple((rng.standard_normal((len(xy), d), dtype=np.float32),
                        rng.standard_normal((len(xy), 4, 4, 64), dtype=np.float32))
                       for d in (8, 10))
        if family == "st":
            arrays = tuple(rng.standard_normal((len(xy), 1, 1, 18, d), dtype=np.float32)
                           for d in (64, 64))
        # Use the production 64-channel sketch for every cached family.
        if family != "st":
            arrays = tuple((np.pad(cls, ((0, 0), (0, 64 - cls.shape[1]))), tokens) for cls, tokens in arrays)
        aperture = "disk" if family == "st" else "square"
        slide = Slide(f"fixture{i}", f"donor{i}", "fixture", family,
                      xy, grid, width, arrays, None, {}, aperture)
        apertures = None
        area = np.full(len(xy), width**2)
        if family == "xenium":
            xy = (xy[:, None] + np.array([[-4, 0], [4, 0]])).reshape(-1, 2)
            grid = np.repeat(grid, 2, axis=0)
            shape = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3]])
            apertures, area = tuple(polygon(x + shape) for x in xy), np.full(len(xy), 36.)
        counts = rng.poisson(rng.uniform(.2, 4, (len(xy), len(genes))))
        observed[slide.name] = Observations(xy, grid, np.arange(len(xy)), apertures,
                                            area, genes, sparse.csr_matrix(counts), width)
        slides.append(slide)
    return slides[:3], slides[3:], observed, genes, seen, dictionary


def real_inputs(args):
    ledger = read_json(args.cohort_manifest)
    held = set(map(str, ledger["held_donors"]))
    slides = highres_inputs(args, ledger) + legacy_inputs(args, ("STNet",))
    if ledger.get("external_cohorts"):
        slides += legacy_inputs(args, tuple(ledger["external_cohorts"]))
    train = [s for s in slides if s.donor not in held]
    query = [s for s in slides if s.donor in held]
    if not held or {s.donor for s in query} != held or not train:
        raise ValueError("Holdout ledger must identify existing, whole donors and leave a fitting partition")
    if any(s.family == "st" and s.tissue != "STNet" for s in train):
        raise ValueError("External cohort donors must be held out")
    if args.arm == "oliveira-out":
        excluded = set(map(str, ledger["oliveira_donors"]))
        if not excluded or not excluded <= held:
            raise ValueError("Register all Oliveira donor aliases in the holdout for this arm")
        if any(s.name.startswith("oliveira_") and s.donor not in excluded for s in slides):
            raise ValueError("Oliveira cache aliases must appear in the excluded study donors")
    if args.arm == "xenium-out":
        train = [s for s in train if s.family != "xenium"]
    if args.arm == "st-only":
        train = [s for s in train if s.family == "st"]
    atlas_entries = ledger["atlases"]
    reference_scope = ledger.get("reference_scope", "atlas_guided")
    required = {"breast", "crc", "ccrcc"} if reference_scope == "atlas_guided" else {"breast", "crc"}
    if reference_scope not in ("atlas_guided", "strict_zero_shot"):
        raise ValueError(f"Unknown reference scope: {reference_scope}")
    if required != {row["tissue"].lower() for row in atlas_entries}:
        raise ValueError(f"{reference_scope}: expected registered atlases for {sorted(required)}")
    if ledger.get("score_cohorts"):
        query = [s for s in query if s.tissue in ledger["score_cohorts"]]
        if not query:
            raise ValueError("No held sections match the requested score cohorts")
    genes, seen, dictionary, reference = register_atlases(atlas_entries, args.cohort_manifest.parent,
                                                         held, args.arm == "e3")
    bridges = {}
    for assay, row in ledger.get("bridges", {}).items():
        source = set(map(str, row["fit_donors"]))
        values = np.asarray(row["log_efficiency"], dtype=float)
        if (not source or not source <= {s.donor for s in train} or source & held
                or values.shape != (len(row["genes"]),) or not np.isfinite(values).all()
                or len(set(row["genes"])) != len(values)):
            raise ValueError(f"{assay}: assay bridge must have registered source donors and finite offsets")
        if args.arm != "e3":
            bridges[assay] = dict(zip(row["genes"], values))
    crosswalk = ledger.get("symbol_to_ensembl", {})
    if isinstance(crosswalk, str):
        crosswalk = read_json(args.cohort_manifest.parent / crosswalk)
    if len(crosswalk) != len(set(crosswalk.values())):
        raise ValueError("Use one-to-one GENCODE symbol/Ensembl mappings")
    fit_obs = {}
    for slide in train:
        obs = observations(slide, args, crosswalk)
        if args.arm == "e3":
            hidden = np.array([g.startswith("ENSG") and g[4:].isdigit() and int(g[4:]) % 5 == 0
                               for g in obs.genes])
            obs = replace(obs, genes=obs.genes[~hidden], counts=obs.counts[:, ~hidden].tocsr())
        fit_obs[slide.name] = obs
    return train, query, fit_obs, genes, seen, dictionary, bridges, reference, crosswalk


def run(args):
    torch.random.default_generator.manual_seed(args.seed)
    if args.dry_run_synthetic:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        train, held, observed, genes, seen, dictionary = synthetic_inputs(args.seed)
        bridges, reference, crosswalk = {}, [], {}
    else:
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        print("Opening frozen donor ledger and real fitting inputs", flush=True)
        train, held, observed, genes, seen, dictionary, bridges, reference, crosswalk = real_inputs(args)
        print(f"Ready: {len(train)} fit sections, {len(held)} score sections, "
              f"{len(genes)} reference genes and {len(dictionary)} reference states", flush=True)
    dims = [v.shape[1] for v in patch_views(train[0], np.array([0]))]
    model = AnisotropicTissueGaussianField(dims, dictionary, seen).to(device)
    audit = [slide_audit(slide, observed[slide.name]) for slide in train]
    trace = fit_model(model, train, observed, genes, seen, bridges, device, args)
    model.eval()
    ordered = top_genes(train, observed, genes, seen)
    if args.checkpoint is not None:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="job4-checkpoint-", dir=args.checkpoint.parent) as tmp:
            path = Path(tmp) / "field.pt"
            torch.save({"state": model.state_dict(), "genes": genes.tolist(), "feature_dims": dims,
                        "fit_donors": sorted({s.donor for s in train}), "held_donors": sorted({s.donor for s in held}),
                        "assay_log_efficiency": bridges, "seen": seen.tolist(), "score_gene_order": ordered.tolist(),
                        "arm": args.arm, "seed": args.seed}, path)
            path.replace(args.checkpoint)
    krr = (fit_same_atlas_krr(train, observed, model, genes, seen, ordered, args.seed)
           if args.arm == "e3" else None)
    scores = []
    for slide in held:
        print(f"Evaluating {slide.name} ({slide.donor})", flush=True)
        if args.dry_run_synthetic:
            obs = observed[slide.name]
            load_counts = lambda: obs.counts
        else:
            obs = observations(slide, args, crosswalk, load_counts=False)
            def load_counts():
                measured = observations(slide, args, crosswalk)
                if not np.array_equal(obs.ids, measured.ids) or not np.array_equal(obs.genes, measured.genes):
                    raise ValueError(f"{slide.name}: evaluation matrix and sealed geometry differ")
                return measured.counts
        scores.append(score_slide(model, slide, obs, load_counts, genes, seen, ordered,
                                  bridges, device, args, krr))
        slide.compact_features = ()
    mode = "synthetic_cpu_smoke" if args.dry_run_synthetic else "real_donor_holdout"
    report = {"status": "complete", "mode": mode, "device": str(device), "arm": args.arm,
              "seed": args.seed, "assumptions": {**ASSUMPTIONS, "Run parameters":
                  f"Epochs {args.epochs}, visits per donor {args.visits_per_donor}, "
                  f"crop rows {args.crop_rows}, conditional tables {args.tables}, "
                  f"microbatch {args.microbatch or 'automatic'}, pair-node chunk {args.pair_nodes}, "
                  f"render rows {args.render_rows}."},
              "fit_donors": sorted({s.donor for s in train}),
              "held_donors": sorted({s.donor for s in held}),
              "reference": reference, "fit_audit": audit, "trace": trace,
              "measurements": scores, "macro": macro_scores(scores),
              "pending": {"HD author protocol": "Published folds, exact panel and matched Img2ST-Net "
                                               "training need their registered comparison assets.",
                          "Xenium whole tissue": "Independent landmarks and H&E-only contours are pending.",
                          "Job 4/5 matched arms": "Image LoRA, donor-conditioned protected/contact update "
                                                  "and dense-integral matched training are pending."}}
    if args.arm == "e3":
        atlas_support = model.dictionary.any(dim=0).cpu().numpy()
        report["e3"] = {g: {"seen_tangent_null_fraction": float(q), "atlas_nonzero": bool(atlas_support[i])}
                        for i, g, q in zip(np.flatnonzero(~seen), genes[~seen],
                                           model.unseen_null_fraction().detach().cpu().numpy())}
    if not args.dry_run_synthetic:
        ledger = read_json(args.cohort_manifest)
        report["reference_scope"] = ledger.get("reference_scope", "atlas_guided")
        report["held_donors"] = sorted(map(str, ledger["held_donors"]))
        report["assumptions"].update(ledger.get("assumptions", {}))
    if device.type == "cuda":
        report["cuda"] = {"name": torch.cuda.get_device_name(device),
                          "allocated_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                          "reserved_peak_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                          "capacity_gib": torch.cuda.get_device_properties(device).total_memory / 2**30}
    return report


def publish_run(args, prefix):
    report = run(args)
    if prefix is not None:
        write_report(prefix, report, ROOT / "work" / "tmp")
    print(f"Job 4 {report['mode']}: {report['status']} on {report['device']}", flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--job3c", type=Path, help="Completed scripts/27 feature output")
    parser.add_argument("--job3-work", type=Path, help="Job 3 alignment/features/assays root")
    parser.add_argument("--cohort-manifest", type=Path, help="Donors, source atlases and held aliases")
    parser.add_argument("--out", type=Path, help="Report prefix, with no extension")
    parser.add_argument("--checkpoint", type=Path, help="Optional frozen field state written before scoring")
    parser.add_argument("--arm", choices=("joint", "e3", "wald", "oliveira-out", "xenium-out", "st-only"),
                        default="joint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--visits-per-donor", type=int)
    parser.add_argument("--tables", type=int)
    parser.add_argument("--crop-rows", type=int)
    parser.add_argument("--render-rows", type=int, default=256)
    parser.add_argument("--pair-nodes", type=int, default=1_048_576)
    parser.add_argument("--microbatch", type=int, default=0)
    parser.add_argument("--max-microbatch", type=int, default=128)
    parser.add_argument("--vram-fraction", type=float, default=.90)
    args = parser.parse_args(argv)
    defaults = {"epochs": (1, 20), "visits_per_donor": (1, 32), "tables": (4, 128), "crop_rows": (8, 64)}
    for key, values in defaults.items():
        value = getattr(args, key)
        value = values[int(not args.dry_run_synthetic)] if value is None else value
        if value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
        setattr(args, key, value)
    if min(args.pair_nodes, args.render_rows, args.max_microbatch) < 1 or args.microbatch < 0:
        parser.error("Invalid node or batch limit")
    if not 0 < args.vram_fraction <= 1:
        parser.error("--vram-fraction must be in (0,1]")
    if args.dry_run_synthetic and args.arm != "joint":
        parser.error("The synthetic end-to-end fixture exercises the joint arm")
    if not args.dry_run_synthetic and not all((args.job3c, args.job3_work, args.cohort_manifest)):
        parser.error("Real mode requires --job3c, --job3-work and --cohort-manifest")
    prefix = args.out
    if not args.dry_run_synthetic and prefix is None:
        prefix = ROOT / "results" / "server_job4_copir_field"
    queue = prefix.with_suffix(".queue.json") if prefix is not None else None
    if queue is None or not queue.is_file():
        publish_run(args, prefix)
        return

    # The AutoDL supervisor and early-start worker share this explicitly queued invocation.
    import fcntl

    with queue.open(encoding="utf-8") as lease:
        if json.load(lease)["argv"] != (sys.argv[1:] if argv is None else list(argv)):
            raise ValueError(f"Queued job has different arguments: {queue}")
        fcntl.flock(lease, fcntl.LOCK_EX)
        output = prefix.with_suffix(".json")
        if output.is_file() and prefix.with_suffix(".md").is_file() and args.checkpoint.is_file():
            report = read_json(output)
            if (report["mode"], report["status"]) == ("real_donor_holdout", "complete"):
                print(f"Job 4 {report['mode']}: {report['status']} on {report['device']}", flush=True)
                return
        publish_run(args, prefix)


if __name__ == "__main__":
    main()
