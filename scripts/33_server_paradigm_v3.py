
"""Fit, predict and score the MOSAIC stages on registered DualFM caches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
try:
    import pyarrow  # Load before torch on Windows to avoid C++ allocator ABI clash
except ImportError:
    pyarrow = None
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.eval import v4_metrics as metrics
from virtualst.models.conditional_gene_router import (
    ConditionalGeneRouter, ObservableSubspace, conditional_contrast_loss,
)
from virtualst.models.conservative_spatial_field import (
    ConservativeSpatialField, NativeTokenPyramid, PixNetStyleDenseHead,
)
from virtualst.models.physical_bands import CellMaskNiche, OctaveScaleEvaluator, ProtectedSpotLevel
from virtualst.paradigm.observation_and_geometry import UnifiedObservationLoss
from virtualst.server.geometry_warp import polygon_token_areas
from virtualst.server.highres_token_store import HighResTokenStore

STAGES = ("v3_highres_p1", "v3_open_e3", "v3_spot_octave_p3", "v3_cell_mask_niche")
TABLES = dict(zip(STAGES, ("p1_highres", "open_e3", "spot_octave", "cell_niche")))
P1_ARMS = ("Uniform_Split", "UnbalancedDirectSoftmax", "PixNetStyleDenseHead",
           "Paradigm_v2.4_Summary", "Paradigm_v3_NoHalo", "Paradigm_v3_Full")
E3_ARMS = ("SharedBudgetOnly", "StratifiedShuffled_E3", "LinearRidgeQuery_E3",
           "Alpha_v2.4_E3", "Paradigm_v3_ConditionalRouter")
CELL_ARMS = ("IntrinsicOnly", "CellMaskNiche_Real", "CellMaskNiche_LocalRewired",
             "CellMaskNiche_StratifiedPermuted")
BACKBONES = ("Midnight_Only", "Phikon_Only", "DualFM")
HD = ("oliveira_p1", "visium_hd_crc", "oliveira_p2", "visium_hd_11mm_tma")
XENIUM = ("xenium_breast_rep1", "xenium_breast_rep2", "xenium_lung")
WIDTHS = (32., 64., 128., 256., 512.)
SPOT_WIDTHS = (0., 100., 200., 400.)
GENE_CHUNK = 64
REGION_STRIDES = {"coarse": 16, "fine": 4, "xenium": 1}
MACRO_BLOCKS = {"coarse": 2, "fine": 4, "xenium": 8}
P1_TEMPERATURES = (.25, .4, .55, .7, .85, 1., 1.25)
CALIBRATED_ARMS = P1_ARMS[-2:]
MARKERS = {"visium_hd_crc": ("EPCAM", "COL1A1"),
           **dict.fromkeys(XENIUM, ("EPCAM", "IL7R", "CD3D"))}
ASSUMPTIONS = {
    "Seed and optimization": "2026 by default. P1 uses 12 AdamW epochs with weight decay .01 and cosine "
                             "decay from .003 to .0003. E3 uses 120 cosine-scheduled updates per objective "
                             "with up to 256 source groups or informative tables per update. Smoke uses "
                             "reduced models and steps with artificial expression.",
    "P1 source validation": "Reserve the outer 20% of occupied source blocks ordered along the longer "
                            "axis, with lattice coordinates breaking ties. The HD partition is shared "
                            "between both regimes. Fit the panel, parent ridge, and heads on training counts. "
                            "Select each candidate temperature by pooled source-validation multinomial NLL, "
                            "breaking ties by grid order. Optical halo context can cross the split.",
    "Native support": "Fixed assay-frame cache geometry. Legacy cache occupancy is assay-selected. "
                      "CRC and P2 share one donor. TMA donor IDs are unresolved.",
    "P1 family and supervision": "HD Regime A fits 256-to-64 um source blocks and transfers to 64-to-16 um. "
                                 "Regime B fits source 64-to-16 um. Xenium scores 4x4 subtiles per 55 um tile "
                                 "using registered cell centroids. Parent totals come from one optical ridge per family. "
                                 "The breast technical replicate is reported descriptively outside donor-held-out analysis.",
    "P1 panel and scale": "Source-only log-count variance ranks the atlas-variable candidate set and retains eligible prespecified markers. "
                          "Scores use raw UMI multinomial NLL and conditional fractions. "
                          "Fixed 4x4 parent blocks support paired comparisons.",
    "E3 gene roles": "Salted stable-ID ordering assigns up to 500 held genes before any source count access. "
                     "Up to 100 measured source anchors. Query sizes are prefixes of the frozen held order. "
                     "Independent atlas pseudobulk profiles supply descriptors. Only source anchor counts supervise odds. "
                     "Exact source and score odds use count tables capped by deterministic table subsampling, "
                     "with a per-table upper margin of 128 to bound exact enumeration.",
    "Spot level and scale": "Five frozen STNet folds and external refit. Frozen 250/50 panel, native log1p(CP10k), "
                            "full-width DualFM ridge with matched archived penalties when available, and FP64 zero-mean band projections. "
                            "For missing-library rows the protection audit uses all optical rows; "
                            "positive-library metrics also report the measured-support bias difference.",
    "Compute layout": "Measured P1 windows group 4x4 fine HD, 2x2 coarse HD or 8x8 Xenium parents "
                      "with four windows per step on CUDA devices with at least 48 GiB. "
                      "FP16 optical slides can also reside on those GPUs when their payload fits within "
                      "40% of free VRAM. GPU convolutions and readouts use BF16 autocast when supported. "
                      "cuDNN benchmarks up to two algorithms per shape.",
    "Cell geometry and controls": "Prefer registered H&E exports with optional assay ID linkage. "
                                  "Raw Xenium segmentation is an assay-derived geometry fallback. Missing "
                                  "nuclei use cell polygons scaled by .55 about polygon centroids, retaining "
                                  "valid nested masks. "
                                  "Uses exponential contacts, local degree-preserving swaps and area/density strata.",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        output = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
        output.writeheader()
        output.writerows(rows)


def slices(n, width=GENE_CHUNK):
    for lo in range(0, n, width):
        yield slice(lo, min(lo + width, n))


def tensor(value, device, dtype=torch.float64):
    return torch.as_tensor(value, dtype=dtype, device=device)


def progress(stage, slide, arm, phase, device, started, **values):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    details = " ".join(f"{key}={val:.6g}" if isinstance(val, float) else f"{key}={val}"
                       for key, val in values.items())
    gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.
    print(f"{stamp} [{stage}] [{slide}] [{arm}] {phase} {details} "
          f"vram_GB={gb:.2f} elapsed={time.perf_counter() - started:.1f}s", flush=True)


def optical_tensor(value, device):
    if isinstance(value, torch.Tensor):
        return value
    host = torch.from_numpy(value)
    return host.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host


def summary_counts(values):
    flat = values.reshape(-1, values.shape[-1])
    depth = flat.sum(1)
    return {"shape": list(values.shape), "zero_fraction": float((flat == 0).mean()),
            "library_quantiles": np.quantile(depth, (0, .5, .95, .99, 1)).tolist()}


def repository_v2():
    spec = importlib.util.spec_from_file_location("virtualst_v2_runner", ROOT / "scripts/30_server_paradigm_v2_unified.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.imports()
    return module


def ridge(x, y, penalty, weights=None):
    """Weighted ridge with an unpenalized intercept and the smaller system."""
    x, y = x.double(), y.double()
    w = x.new_ones(len(x)) / len(x) if weights is None else weights.double() / weights.sum()
    mx, my = w @ x, w @ y
    rows = (x - mx) * w.sqrt()[:, None]
    rhs = (y - my) * w.sqrt()[:, None]
    dual = len(x) < x.shape[1]
    system = rows @ rows.T if dual else rows.T @ rows
    system.diagonal().add_(penalty)
    coef = torch.cholesky_solve(rhs if dual else rows.T @ rhs, torch.linalg.cholesky(system))
    if dual:
        coef = rows.T @ coef
    return my - mx @ coef, coef


def ridge_predict(fit, x):
    return x.double() @ fit[1] + fit[0]


def graph_metrics(xy, optical):
    nearby = cKDTree(xy).query(xy, k=min(7, len(xy)))[1][:, 1:]
    return metrics.physical_edges(nearby, np.asarray(optical, dtype=np.float64))


def octave_rows(evaluator, prediction, truth, **keys):
    scores = evaluator.evaluate(prediction, truth)["prediction"]
    rows = []
    for band, values in scores.items():
        if band == "global_dc":
            continue
        ratio = values["amplitude_ratio"]
        rows.append(dict(**keys, band=band, PCC=float(values["pcc"].mean()),
                         amplitude_ratio=float(ratio[ratio.isfinite()].mean()) if ratio.isfinite().any() else None))
    return rows


TOKEN_ARRAYS = ("midnight_spatial", "phikon_spatial", "midnight_cls", "phikon_cls")


def highres_store(job, name, *, preload_ram=False):
    store = HighResTokenStore.from_manifest(job["inventory"], name, cache_root=job["cache"])
    if preload_ram:
        arrays = {key: np.array(getattr(store, key), copy=True, order="C") for key in TOKEN_ARRAYS}
        store = replace(store, **arrays, provenance={**store.provenance, "mmap": False})
    return store


def highres_groups(store, mode):
    """Optically indexed layouts with 16 equal-area children per parent."""
    ids = np.flatnonzero(store.tissue_mask)
    if mode == "xenium":
        return store.grid[ids], ids[:, None]
    factor = REGION_STRIDES[mode]
    rc = store.grid[ids]
    coarse, inverse, counts = np.unique(rc // factor, axis=0, return_inverse=True, return_counts=True)
    live = np.flatnonzero(counts == factor ** 2)
    if not len(live):
        raise ValueError(f"Cache has no complete {factor}x{factor} tile blocks")
    slots = np.full(len(coarse), -1)
    slots[live] = np.arange(len(live))
    keep = slots[inverse] >= 0
    sub = rc[keep] % factor
    layout = np.empty((len(live), factor, factor), dtype=np.int64)
    layout[slots[inverse[keep]], sub[:, 0], sub[:, 1]] = ids[keep]
    return coarse[live], layout.reshape(len(live), factor ** 2)


def child_groups(ids, mode):
    if mode == "xenium":
        return np.repeat(ids[:, :, None], 16, axis=1)
    f = 4 if mode == "coarse" else 1
    return ids.reshape(-1, 4, f, 4, f).transpose(0, 1, 3, 2, 4).reshape(-1, 16, f * f)


class RegionOptics:
    """Index spatial windows and optionally keep the active FP16 slide on CUDA."""

    def __init__(self, store, device, *, stage_on_gpu=False):
        self.store, self.device = store, device
        self.arrays = tuple(getattr(store, key) for key in TOKEN_ARRAYS)
        self.origin = store.grid.min(0) - 1
        rc = store.grid - self.origin
        self.grid = np.full(tuple(rc.max(0) + 2), -1, dtype=np.int64)
        self.grid[tuple(rc[store.tissue_mask].T)] = np.flatnonzero(store.tissue_mask)
        if stage_on_gpu and device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            if total >= 48 * 2**30 and sum(a.nbytes for a in self.arrays) <= .4 * free:
                self.arrays = tuple(torch.from_numpy(a).to(device) for a in self.arrays)

    def gather(self, ids, native):
        arrays = self.arrays if native else self.arrays[:2]
        index = tensor(ids, self.device, torch.long) if isinstance(arrays[0], torch.Tensor) else ids
        return tuple(optical_tensor(array[index], self.device) for array in arrays)

    def pack(self, windows, halo):
        # An empty row between windows prevents arm-specific halo convolution
        # from connecting different windows. Each window retains its own halo.
        grids, cores = [], []
        for ids in windows:
            rc = self.store.grid[ids.ravel()] - self.origin
            lower, upper = rc.min(0) - halo, rc.max(0) + halo + 1
            grid = self.grid[lower[0]:upper[0], lower[1]:upper[1]]
            core = np.zeros(grid.shape, dtype=bool)
            core[tuple((rc - lower).T)] = True
            grids.append(grid)
            cores.append(core)
        shape = (sum(len(g) + 1 for g in grids) - 1, max(g.shape[1] for g in grids))
        index = np.full(shape, -1, dtype=np.int64)
        core = np.zeros(shape, dtype=bool)
        start = 0
        for g, mask in zip(grids, cores):
            stop = start + len(g)
            index[start:stop, :g.shape[1]] = g
            core[start:stop, :g.shape[1]] = mask
            start = stop + 1
        return index, core


def region_inputs(optics, windows, mode, model, *, direct=False):
    """Gather native FP16 in bulk and reduce on device to 16 physical children."""
    device = optics.device
    ids = np.concatenate(windows)
    cube = child_groups(ids, mode)
    if model is None:
        # The baselines only need core tokens, in the same order as the layout.
        take = tensor(child_groups(np.arange(ids.size).reshape(ids.shape), mode), device, torch.long)
        tokens = optics.gather(ids.ravel(), native=False)
    else:
        index, core = optics.pack(windows, int(model.use_halo))
        tissue = index >= 0
        core_ids = index[core]
        order = np.argsort(core_ids)
        take = tensor(order[np.searchsorted(core_ids[order], cube)], device, torch.long)
        packed = index[tissue]
        midnight, phikon, m_cls, p_cls = optics.gather(packed, native=True)
        batch = SimpleNamespace(midnight_spatial=midnight, phikon_spatial=phikon,
                                midnight_cls=m_cls, phikon_cls=p_cls,
                                tissue_mask=tissue, core_mask=core, parent_index_grid=index,
                                unit_to_um=optics.store.unit_to_um[packed])
        h = model.encode(batch).h_a.float()
        return h[take[:, 0, 0]] if mode == "xenium" else h.mean(1)[take].mean(2)
    moments = []
    for value in tokens:
        value = value.float()
        if direct:
            positions = tensor(np.floor((np.arange(4) + .5) * value.shape[1] / 4),
                               device, torch.long)
            samples = value[:, positions[:, None], positions[None, :]].reshape(len(value), 16, 64)
            item = torch.cat((samples, samples - samples.mean(1, keepdim=True)), dim=-1)
            moments.append(item[take[:, 0, 0]] if mode == "xenium" else item.mean(1)[take].mean(2))
        else:
            std, mean = torch.std_mean(value, dim=(1, 2), correction=0)
            moments.extend((mean[take].mean(2), std[take].mean(2)))
    return torch.cat(moments, dim=-1)


def region_batches(store, mode, ids, batch_blocks=None, batch_windows=1):
    batch_blocks = MACRO_BLOCKS[mode] if batch_blocks is None else batch_blocks
    blocks = store.grid[ids[:, 0]] // (REGION_STRIDES[mode] * batch_blocks)
    order = np.lexsort((blocks[:, 1], blocks[:, 0]))
    breaks = np.flatnonzero(np.any(np.diff(blocks[order], axis=0), axis=1)) + 1
    windows = np.split(order, breaks)
    for chunk in slices(len(windows), batch_windows):
        selected = windows[chunk]
        yield np.concatenate(selected), tuple(ids[index] for index in selected)


def region_settings(mode, device, smoke):
    if smoke:
        return {"batch_blocks": 4 if mode == "xenium" else 1, "batch_windows": 1}
    large_gpu = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 48 * 2**30
    return {"batch_blocks": MACRO_BLOCKS[mode], "batch_windows": 8 if large_gpu else 1}


def allocation_precision(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


class ParentAllocation(nn.Module):
    """Common optical inputs with distinct allocation readouts."""

    def __init__(self, arm, genes, *, token_width=8, cls_width=4, hidden_width=32):
        super().__init__()
        self.arm = arm
        if arm in ("PixNetStyleDenseHead", "Paradigm_v3_NoHalo", "Paradigm_v3_Full"):
            encoder = NativeTokenPyramid(token_width=token_width, cls_width=cls_width,
                                         use_halo=arm == "Paradigm_v3_Full")
            width = encoder.out_dim
            if arm == "PixNetStyleDenseHead":
                self.pixnet = PixNetStyleDenseHead(encoder, genes)
            else:
                self.encoder = encoder
                self.field = ConservativeSpatialField(width)
        else:
            width = 256
        if arm != "PixNetStyleDenseHead":
            self.readout = (nn.Linear(width, genes) if arm in CALIBRATED_ARMS and hidden_width == 32 else
                            nn.Sequential(nn.Linear(width, hidden_width), nn.SiLU(),
                                          nn.Linear(hidden_width, genes)))

    @property
    def backbone(self):
        if self.arm == "PixNetStyleDenseHead":
            return self.pixnet.backbone
        return getattr(self, "encoder", None)

    def log_density(self, features, genes):
        head = self.pixnet.head if self.arm == "PixNetStyleDenseHead" else self.readout
        hidden = features
        if isinstance(head, nn.Sequential):
            hidden = head[1](head[0](hidden))
            head = head[2]
        raw = F.linear(hidden, head.weight[genes], head.bias[genes]).double()
        if self.arm == "PixNetStyleDenseHead":
            return F.softplus(raw).log()
        if hasattr(self, "field"):
            return raw + self.field.budget(features)[..., None]
        return raw


def region_xy(store, ids, mode):
    if mode == "xenium":
        affine = store.unit_to_um[ids[:, 0]]
        offsets = (np.indices((4, 4)).reshape(2, -1).T[:, ::-1] + .5) / 4
        return offsets @ np.swapaxes(affine[:, :2, :2], -1, -2) + affine[:, None, :2, 2]
    affine = store.unit_to_um[child_groups(ids, mode)]
    return (affine[..., :2, :2].sum(-1) / 2 + affine[..., :2, 2]).mean(2)


def project_siblings(logits, mass, areas):
    """Fast batched projection for disjoint, fully sampled sibling apertures."""
    log_mass = ConservativeSpatialField.log_cell_mass(
        areas, torch.zeros_like(areas), logits)
    return mass[:, None] * log_mass.mT.contiguous().softmax(-1).mT


def xenium_raw_dir(args, name):
    catalog = load_json(ROOT / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]["xenium"]
    return args.data_root / catalog[name]


def highres_raw(args, name, store, v2):
    if args.smoke_synthetic:
        raw = Path(args.work_root) / "truth" / f"{name}.npz"
        with np.load(raw, allow_pickle=False) as result:
            genes, raw_tile, child = result["genes"], result["tile"], result["child"]
        return SimpleNamespace(matrix=raw, genes=genes, indices=raw_tile, child=child)
    import h5py
    from virtualst.data.dualfm_highres import read_hd

    inventory = load_json(args.inventory)["slides"][name]
    crosswalk = load_json(args.work_root / "job4/symbol_to_ensembl.json")
    if name in XENIUM:
        import pandas as pd

        raw_dir = xenium_raw_dir(args, name)
        matrix = raw_dir / "cell_feature_matrix.h5"
        with h5py.File(matrix) as file:
            ids = file["matrix/barcodes"][:].astype(str)
        cells = pd.read_parquet(raw_dir / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
        cells["cell_id"] = cells.cell_id.astype(str)
        xy = cells.set_index("cell_id", verify_integrity=True).loc[ids].to_numpy(dtype=np.float64)
        unit = (xy - np.asarray(inventory["origin_xy_um"])) / float(inventory["footprint_um"])
        grid = np.floor(unit).astype(np.int64)
        fine = np.floor((unit - grid) * 4).astype(np.int64)
        child = fine[:, 1] * 4 + fine[:, 0]
        grid = grid[:, ::-1]
    else:
        matrix, positions = (v2.data_path(args, inventory[key]) for key in ("matrix", "positions"))
        pitch = inventory["native_input_bin_um"]
        grid, _ = read_hd(matrix, positions, pitch)
        grid = np.asarray(grid, dtype=np.int64) // (16 // pitch)
        child = np.zeros(len(grid), dtype=np.int64)
    with h5py.File(matrix) as file:
        fields = file["matrix/features"]
        ids, names = (fields[key][:].astype(str) for key in ("id", "name"))
        genes = np.asarray([g.split(".")[0] if g.startswith("ENSG") else crosswalk.get(n, "")
                            for g, n in zip(ids, names)])
        genes[fields["feature_type"][:].astype(str) != "Gene Expression"] = ""
    measured = genes[genes != ""]
    if len(set(measured)) != len(measured):
        raise ValueError(f"{name}: ambiguous Ensembl feature IDs")
    valid = (grid >= 0).all(1)
    rows = np.full(len(grid), -1)
    rows[valid] = v2.grid_join(store.grid, grid[valid])
    return SimpleNamespace(matrix=matrix, genes=genes, indices=rows, child=child)


def aggregate_counts(args, raw, targets, panel, n_output):
    """Read only selected source/score gene columns and aggregate raw assay rows."""
    columns = {str(g): i for i, g in enumerate(panel)}
    gene_to_column = np.asarray([columns.get(str(g), -1) for g in raw.genes])
    measured = np.isin(panel, raw.genes)
    y = np.zeros((n_output, len(panel)), dtype=np.int64)
    if args.smoke_synthetic:
        with np.load(raw.matrix, allow_pickle=False) as file:
            selected = np.flatnonzero(gene_to_column >= 0)
            good = targets >= 0
            np.add.at(y, (targets[good, None], gene_to_column[selected]),
                      file["counts"][np.ix_(good, selected)])
        return y, measured
    import h5py

    with h5py.File(raw.matrix) as file:
        mat = file["matrix"]
        ptr = mat["indptr"][:]
        for block in slices(len(targets), 4096):
            destination = targets[block]
            if not (destination >= 0).any():
                continue
            bounds = ptr[block.start:block.stop + 1]
            span = slice(int(bounds[0]), int(bounds[-1]))
            cod = gene_to_column[mat["indices"][span]]
            row = np.repeat(destination, np.diff(bounds))
            good = (cod >= 0) & (row >= 0)
            count = mat["data"][span][good]
            if (count < 0).any() or not np.equal(count, count.astype(np.int64)).all():
                raise ValueError(f"{raw.matrix}: invalid count payload")
            np.add.at(y, (row[good], cod[good]), count)
    return y, measured


def region_counts(args, raw, groups, mode, panel, n_tiles):
    cube = child_groups(groups, mode)
    if mode == "xenium":
        mapping = np.full(n_tiles, -1)
        mapping[groups[:, 0]] = np.arange(len(groups)) * 16
    else:
        mapping = np.full(n_tiles, -1)
        mapping[cube] = np.arange(len(groups) * 16).reshape(len(groups), 16, 1)
    valid = raw.indices >= 0
    targets = np.full(len(raw.indices), -1)
    targets[valid] = mapping[raw.indices[valid]]
    if mode == "xenium":
        keep = targets >= 0
        targets[keep] += raw.child[keep]
    counts, measured = aggregate_counts(args, raw, targets, panel, len(groups) * 16)
    return counts.reshape(len(groups), 16, len(panel)), measured


def region_moments(optics, groups, mode, settings, *, direct=False):
    out = torch.empty((len(groups), 16, 256), device=optics.device, dtype=torch.float32)
    for rows, windows in region_batches(optics.store, mode, groups, **settings):
        out[rows] = region_inputs(optics, windows, mode, None, direct=direct)
    return out


def p1_panel(args, v2, raw, store, layout, mode, markers):
    eligible = {g for g in raw.genes if g}
    if args.smoke_synthetic:
        return list(markers) + [g for g in sorted(eligible) if g not in markers][:5]
    ledger = load_json(args.work_root / "job4/cohort_manifest.json")
    atlas = "atlas_wu2021.h5ad" if mode == "xenium" else "atlas_crc.h5ad"
    atlas_genes, profiles, _ = v2.atlas_pseudobulk(args.work_root / "job4" / atlas,
                                                 ledger, args.donors.values())
    order = np.argsort(-profiles.var(0), kind="stable")
    candidates = [atlas_genes[i] for i in order if atlas_genes[i] in eligible][:96]
    y, _ = region_counts(args, raw, layout, mode, candidates, len(store.grid))
    totals = np.log1p(y.sum(1)).var(0).tolist()
    ranked = sorted(zip(candidates, totals), key=lambda pair: (-pair[1], pair[0]))
    panel = [g for g in markers if g in candidates]
    panel.extend(g for g, score in ranked if g not in markers and score > 0)
    if len(panel) < 4:
        raise ValueError("P1 requires at least four source-measured genes")
    return panel[:32]


def source_validation(store, layouts, first_mode):
    stride = 8 if first_mode == "xenium" else 16
    anchor = np.unique(store.grid[layouts[first_mode][:, 0]] // stride, axis=0)
    if len(anchor) < 2:
        raise ValueError("P1 requires at least two occupied source spatial blocks for calibration")
    axis = int(np.argmax(np.ptp(anchor, axis=0)))
    across = 1 - axis
    order = np.lexsort((anchor[:, across], anchor[:, axis]))
    n_val = min(len(anchor) - 1, max(1, round(.2 * len(anchor))))
    edge, tie = anchor[order[-n_val], [axis, across]]
    validation = {}
    for mode, layout in layouts.items():
        block = store.grid[layout[:, 0]] // stride
        validation[mode] = ((block[:, axis] > edge)
                            | ((block[:, axis] == edge) & (block[:, across] >= tie)))
        if not validation[mode].any() or validation[mode].all():
            raise ValueError(f"{mode}: empty source training or validation partition")
    return validation


@torch.no_grad()
def calibrate_p1(model, optics, layout, mode, truth, settings):
    device = optics.device
    grid = tensor(P1_TEMPERATURES, device)
    target = truth.double()
    parent = target.sum(1)
    constant = (target.add(1).lgamma().sum(1) - parent.add(1).lgamma()).sum()
    nll = torch.zeros_like(grid)
    for rows, windows in region_batches(optics.store, mode, layout, **settings):
        with allocation_precision(device):
            features = region_inputs(optics, windows, mode, model.backbone)
            logits = model.log_density(features, slice(None))
        log_share = (logits[None] / grid[:, None, None, None]).log_softmax(dim=2)
        nll -= (target[rows] * log_share).sum(dim=(1, 2, 3))
    values = (nll + constant).cpu().tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite P1 source-validation NLL")
    best = min(range(len(values)), key=values.__getitem__)
    return {"tau": P1_TEMPERATURES[best], "grid": list(P1_TEMPERATURES),
            "pooled_multinomial_nll": values, "validation_molecules": int(parent.sum())}


def train_p1_arm(args, model, optics, name, mode, layout, target, settings, precomputed):
    device = optics.device
    model.train()
    epochs = 1 if args.smoke_synthetic else 12
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01,
                                  fused=device.type == "cuda" and not args.smoke_synthetic)
    batches = list(region_batches(optics.store, mode, layout, **settings))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * len(batches) - 1), eta_min=.0003)
    total = target.sum().clamp_min(1)
    counts = target.double()
    constant = (counts.add(1).lgamma().sum(1) - counts.sum(1).add(1).lgamma()).sum()
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_loss = target.new_zeros(())
        order = range(len(batches)) if args.smoke_synthetic else rng.permutation(len(batches))
        for step, batch_id in enumerate(order):
            rows, windows = batches[batch_id]
            optimizer.zero_grad(set_to_none=True)
            with allocation_precision(device):
                features = (precomputed[rows] if precomputed is not None else
                            region_inputs(optics, windows, mode, model.backbone))
                logits = model.log_density(features, slice(None))
            counts_batch = target[rows]
            cross_entropy = -(counts_batch * logits.float().log_softmax(dim=1)).sum()
            (cross_entropy / counts_batch.sum().clamp_min(1)).backward()
            optimizer.step()
            if not args.smoke_synthetic and (epoch < epochs or step + 1 < len(batches)):
                schedule.step()
            epoch_loss += cross_entropy.detach()
        loss = float((epoch_loss + constant) / total)
        if not np.isfinite(loss):
            raise FloatingPointError(f"{name}/{mode}/{model.arm}: nonfinite training NLL")
        progress(STAGES[0], name, model.arm, f"epoch {epoch}/{epochs}", device, started,
                 mode=mode, loss=loss, batches=len(batches))


def fit_p1(args, v2, device, internal):
    inventory = args.inventory
    donors = args.donors
    marker_map = args.marker_map
    jobs = []
    for family, names, modes in (("HD", HD, ("coarse", "fine")), ("Xenium", XENIUM, ("xenium",))):
        job = {"inventory": str(inventory), "cache": str(args.work_root / "job3/highres"),
               "kind": STAGES[0], "family": family, "source": names[0], "queries": list(names[1:]),
               "donors": {name: donors[name] for name in names}}
        # Keep the registered replicate as a fit-donor diagnostic only.
        progress(STAGES[0], names[0], "all", "loading", device, args.started, preload_ram=args.preload_ram)
        store = highres_store(job, names[0], preload_ram=args.preload_ram)
        optics = RegionOptics(store, device, stage_on_gpu=args.preload_ram)
        raw = highres_raw(args, names[0], store, v2)
        layouts = {mode: highres_groups(store, mode)[1] for mode in modes}
        validation = ({mode: np.zeros(len(layout), dtype=bool) for mode, layout in layouts.items()}
                      if args.smoke_synthetic else source_validation(store, layouts, modes[0]))
        layout_a = layouts[modes[0]][~validation[modes[0]]]
        markers = list(dict.fromkeys(marker_map[g] for name in names for g in MARKERS.get(name, ())))
        panel = p1_panel(args, v2, raw, store, layout_a, modes[0], markers)
        job["panel"] = panel
        job["optical_support"] = store.provenance["support_source"]
        job["source_counts"] = {}
        job["source_validation"] = {}
        job["temperature_calibration"] = {}
        job["preload_ram"] = args.preload_ram
        job["smoke"] = args.smoke_synthetic
        capacity = ({} if args.smoke_synthetic else
                    {"token_width": 48, "cls_width": 32, "hidden_width": 128})
        fitted = {}
        parent_fit = None
        for mode in modes:
            layout = layouts[mode]
            val = validation[mode]
            train = layout[~val]
            settings = region_settings(mode, device, args.smoke_synthetic)
            y, _ = region_counts(args, raw, layout, mode, panel, len(store.grid))
            y_train = y[~val]
            job["source_counts"][mode] = summary_counts(y_train)
            if val.any():
                job["source_validation"][mode] = summary_counts(y[val])
            moments = region_moments(optics, train, mode, settings)
            direct = region_moments(optics, train, mode, settings, direct=True)
            if parent_fit is None:
                # Regime A may use its 64-um child totals to fit the root without
                # exposing 16-um source labels prior to freezing that arm.
                if mode == "coarse":
                    root_features = moments.reshape(-1, 256)
                    root_y = y_train.reshape(-1, len(panel))
                else:
                    root_features = moments.mean(1)
                    root_y = y_train.sum(1)
                parent_fit = ridge(root_features, tensor(np.log1p(root_y), device), .1)
                del root_features
            target = tensor(y_train, device, torch.float32)
            held = tensor(y[val], device) if val.any() else None
            if held is not None and not y[val].any():
                raise ValueError(f"{names[0]} {mode}: P1 source validation panel has zero molecules")
            fitted[mode] = {}
            job["temperature_calibration"][mode] = {}
            for arm in P1_ARMS[1:]:
                model = ParentAllocation(arm, len(panel), **capacity).to(device)
                features = {"UnbalancedDirectSoftmax": direct, "Paradigm_v2.4_Summary": moments}.get(arm)
                train_p1_arm(args, model, optics, names[0], mode, train, target, settings, features)
                if held is not None and arm in CALIBRATED_ARMS:
                    record = calibrate_p1(model.eval(), optics, layout[val], mode, held, settings)
                    job["temperature_calibration"][mode][arm] = record
                    progress(STAGES[0], names[0], arm, "calibrated", device, args.started,
                             mode=mode, tau=record["tau"], molecules=record["validation_molecules"])
                fitted[mode][arm] = model.state_dict()
            del moments, direct, features
        checkpoint = internal / f"p1_{family}.pt"
        temperature = {mode: {arm: result["tau"] for arm, result in arms.items()}
                       for mode, arms in job["temperature_calibration"].items()}
        torch.save(_safe_checkpoint({"parent": parent_fit, "models": fitted, "capacity": capacity,
                                     "temperature": temperature}), checkpoint)
        job["checkpoint"] = str(checkpoint)
        jobs.append(job)
        del optics, store
    return jobs


@torch.no_grad()
def predict_p1(job, device, internal):
    saved = torch.load(job["checkpoint"], map_location=device, weights_only=True)
    panel = job["panel"]
    for name in job["queries"]:
        started = time.perf_counter()
        preload = job.get("preload_ram", False)
        progress(STAGES[0], name, "all", "loading", device, started, preload_ram=preload)
        store = highres_store(job, name, preload_ram=preload)
        optics = RegionOptics(store, device, stage_on_gpu=preload)
        mode = "xenium" if job["family"] == "Xenium" else "fine"
        settings = region_settings(mode, device, job.get("smoke", False))
        coords, groups = highres_groups(store, mode)
        xy = region_xy(store, groups, mode)
        folder = internal / name
        folder.mkdir(exist_ok=True)
        np.save(folder / "layout.npy", groups, allow_pickle=False)
        np.save(folder / "coords.npy", coords, allow_pickle=False)
        np.save(folder / "xy.npy", xy, allow_pickle=False)
        mass_file = np.lib.format.open_memmap(folder / "parent_mass.npy", mode="w+", dtype="float64",
                                              shape=(len(groups), len(panel)))
        moments = region_moments(optics, groups, mode, settings)
        direct = region_moments(optics, groups, mode, settings, direct=True)
        parent = ridge_predict(saved["parent"], moments.mean(1)).clamp(0., 25.).expm1().clamp_min(1e-8)
        mass_file[:] = parent.cpu()
        mass_file.flush()
        batches = list(region_batches(store, mode, groups, **settings))
        for fit_mode, states in saved["models"].items():
            for arm in P1_ARMS:
                model = None
                if arm != P1_ARMS[0]:
                    model = ParentAllocation(arm, len(panel), **saved.get("capacity", {})).to(device).eval()
                    model.load_state_dict(states[arm])
                precomputed = {"UnbalancedDirectSoftmax": direct, "Paradigm_v2.4_Summary": moments}.get(arm)
                tau = saved.get("temperature", {}).get(fit_mode, {}).get(arm, 1.)
                target = np.lib.format.open_memmap(folder / f"{fit_mode}.{arm}.npy", mode="w+", dtype="float64",
                                                   shape=(len(groups), 16, len(panel)))
                for rows, windows in batches:
                    mass = parent[rows]
                    physical_area = (55. / 4) ** 2 if mode == "xenium" else 16. ** 2
                    areas = mass.new_full((len(rows), 16), physical_area)
                    with allocation_precision(device):
                        if model is None:
                            logits = mass.new_zeros((len(rows), 16, len(panel)))
                        else:
                            features = (precomputed[rows] if precomputed is not None else
                                        region_inputs(optics, windows, mode, model.backbone))
                            logits = model.log_density(features, slice(None)) / tau
                    target[rows] = project_siblings(logits, mass, areas).cpu()
                target.flush()
                del target
                progress(STAGES[0], name, arm, "predicted", device, started, mode=fit_mode, tau=tau)
        del mass_file, optics, store, moments, direct, precomputed


def p1_scores(prediction, y, parent, windows):
    totals = y.sum(1)
    observed = totals > 0
    norm = prediction.sum(1, keepdims=True)
    p = np.divide(prediction, norm, out=np.full_like(prediction, 1 / 16), where=norm > 0)
    q = y / totals[:, None].clip(1)
    nll = UnifiedObservationLoss.multinomial(torch.from_numpy(y.swapaxes(1, 2)),
                                             torch.from_numpy(p.swapaxes(1, 2))).numpy()
    centered_p = np.where(observed[:, None], p - 1 / 16, 0).reshape(-1, p.shape[-1])
    centered_q = np.where(observed[:, None], q - 1 / 16, 0).reshape(-1, q.shape[-1])
    error = np.abs(prediction.sum(1) - parent) / np.maximum(parent, 1.)
    log_parent, log_truth = np.log1p(parent), np.log1p(totals)
    return dict(Within_PCC=float(metrics.corr(centered_p, centered_q, centered=False).mean()),
                Multinomial_NLL=float(nll[observed].mean()) if observed.any() else None,
                Multinomial_NLL_per_molecule=float(nll.sum() / max(1, y.sum())),
                Graph_SSIM=float(metrics.graph_ssim(centered_p, centered_q, windows, 1.).mean()),
                Parent_MSE=float(np.square(log_parent - log_truth).mean()),
                Parent_PCC=float(metrics.corr(log_parent, log_truth).mean()),
                max_parent_mass_relative_error=float(error.max()))


def score_p1(args, jobs, internal, v2, device):
    rows, bands, boundary, paired, gene_scores = [], [], [], [], []
    boundary_status = {}
    target_counts = {}
    for job in jobs:
        for name in job["queries"]:
            store = highres_store(job, name)
            folder = internal / name
            layout, coord, xy, parent = [np.load(folder / f"{key}.npy", mmap_mode="r")
                                          for key in ("layout", "coords", "xy", "parent_mass")]
            mode = "xenium" if name in XENIUM else "fine"
            raw = highres_raw(args, name, store, v2)
            truth, measured = region_counts(args, raw, layout, mode, job["panel"], len(store.grid))
            if not measured.any():
                raise ValueError(f"{name}: P1 panel has no measured overlap")
            y, m = truth[:, :, measured], parent[:, measured]
            target_counts[name] = summary_counts(y)
            genes = np.asarray(job["panel"])[measured]
            area = (55. / 4) ** 2 if mode == "xenium" else 16. ** 2
            octaves = OctaveScaleEvaluator(xy.reshape(-1, 2), torch.full((xy.size // 2,), area, device=device),
                                           cutoffs_um=WIDTHS, exact_max_nodes=256)
            _, block_id = np.unique(coord // 4, axis=0, return_inverse=True)
            order = np.argsort(block_id, kind="stable")
            breaks = np.flatnonzero(np.diff(block_id[order])) + 1
            blocks = {str(i): group for i, group in enumerate(np.split(order, breaks))}
            selections = {"all": slice(None), **blocks}
            windows = {}
            for block, selection in selections.items():
                points = xy[selection].reshape(-1, 2)
                windows[block] = graph_metrics(points, np.zeros((len(points), 1))).windows
            annotation = args.boundary_dir / f"{name}.geojson"
            signed = None
            available = annotation.is_file()
            boundary_status[name] = "manual_geojson" if available else "no_manual_geojson_skipped"
            progress(STAGES[0], name, "boundary", "scoring", device, args.started,
                     boundary_status=boundary_status[name])
            if available and name in MARKERS:
                from shapely import contains_xy, distance, points
                from shapely.geometry import shape
                from shapely.ops import unary_union

                tissue = unary_union([shape(feat["geometry"]) for feat in load_json(annotation)["features"]])
                coords = xy.reshape(-1, 2)
                signed = distance(tissue.boundary, points(coords))
                signed[contains_xy(tissue, coords[:, 0], coords[:, 1])] *= -1
            if job["donors"][name] == job["donors"][job["source"]]:
                relationship = "technical_replicate"
            else:
                relationship = "unresolved_array" if name == HD[-1] else "held_donor"
            for fit_mode in (("xenium",) if mode == "xenium" else ("coarse", "fine")):
                regime = {"fine": "Regime_B", "coarse": "Regime_A", "xenium": "Xenium"}[fit_mode]
                keys = dict(slide=name, donor=job["donors"][name], regime=regime, relationship=relationship,
                            measured_genes=int(measured.sum()), parents=len(layout))
                block_stats = defaultdict(dict)
                for arm in P1_ARMS:
                    prediction = np.load(folder / f"{fit_mode}.{arm}.npy", mmap_mode="r")[:, :, measured]
                    tau = job["temperature_calibration"][fit_mode].get(arm, {}).get("tau", 1.)
                    for block, selection in selections.items():
                        score = p1_scores(prediction[selection], y[selection], m[selection], windows[block])
                        rows.append(dict(**keys, arm=arm, block=block, tau=tau, **score))
                        if block != "all":
                            block_stats[block][arm] = score
                    pred_log = np.log1p(prediction.reshape(-1, len(genes)))
                    truth_log = np.log1p(y.reshape(-1, len(genes)))
                    bands.extend(octave_rows(octaves, pred_log, truth_log,
                                             stage=STAGES[0], **keys, arm=arm))
                    per_gene_mse = np.square(pred_log - truth_log).mean(0)
                    for gene, error in zip(genes, per_gene_mse):
                        gene_scores.append(dict(**keys, arm=arm, gene=gene, Log_MSE=float(error)))
                    if signed is not None:
                        for marker in MARKERS[name]:
                            index = np.flatnonzero(genes == args.marker_map[marker])
                            if len(index) != 1:
                                continue
                            for lo, hi in zip((-128, -64, -32, -16, 0, 16, 32, 64),
                                              (-64, -32, -16, 0, 16, 32, 64, 128)):
                                take = (signed >= lo) & (signed < hi)
                                if take.any():
                                    boundary.append(dict(**keys, arm=arm, marker=marker, low_um=lo, high_um=hi,
                                                         samples=int(take.sum()),
                                                         predicted=float(pred_log[take, index[0]].mean()),
                                                         observed=float(truth_log[take, index[0]].mean())))
                if relationship != "technical_replicate":
                    for baseline in P1_ARMS[:-1]:
                        stat_keys = ("Within_PCC", "Multinomial_NLL", "Graph_SSIM", "Parent_MSE", "Parent_PCC")
                        comparison = paired_blocks(block_stats, baseline, stat_keys, args.seed,
                                                   200 if args.smoke_synthetic else 10_000)
                        for metric, stats in comparison.items():
                            paired.append(dict(**keys, baseline=baseline, metric=metric, **stats))
    write_csv(args.output_dir / "fig_exports/p1_paired_blocks.csv", paired)
    write_csv(args.output_dir / "fig_exports/p1_per_gene_errors.csv", gene_scores)
    if boundary:
        write_csv(args.output_dir / "fig_exports/p1_pathology_boundary_profiles.csv", boundary)
    return rows, bands, {"models": [{k: job[k] for k in ("family", "source", "queries", "panel",
                                                         "optical_support", "source_counts",
                                                         "source_validation", "temperature_calibration")}
                                    for job in jobs],
                         "boundary_rows": len(boundary),
                         "boundary_status": boundary_status,
                         "target_counts": target_counts,
                         "boundary_annotations": {name: (args.boundary_dir / f"{name}.geojson").is_file()
                                                  for name in MARKERS if name != XENIUM[0]},
                         "descriptive_technical_replicates": [name for name in XENIUM[1:]
                                                            if args.donors[name] == args.donors[XENIUM[0]]]}


def paired_blocks(blocks, baseline, keys, seed, n_resamples):
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    record = {}
    for key in keys:
        pairs = [(arms[P1_ARMS[-1]][key], arms[baseline][key]) for arms in blocks.values()]
        d = np.asarray([a - b for a, b in pairs if a is not None and b is not None])
        if not len(d):
            record[key] = dict(pairs=0)
            continue
        means = []
        for chunk in slices(n_resamples, max(1, 100_000 // len(d))):
            means.extend(d[rng.integers(len(d), size=(chunk.stop - chunk.start, len(d)))].mean(1))
        lo, hi = np.quantile(means, [.025, .975])
        ranks = np.where(np.abs(d) <= 1e-12, 0., d)
        if key in ("Multinomial_NLL", "Parent_MSE"):
            ranks = -ranks
        record[key] = dict(pairs=len(d), delta=float(d.mean()), ci95_low=float(lo), ci95_high=float(hi),
                           p_value=float(wilcoxon(ranks).pvalue) if len(d) > 1 and np.any(ranks) else None,
                           wins=int((ranks > 0).sum()), ties=int((ranks == 0).sum()),
                           losses=int((ranks < 0).sum()))
    return record


def spot_input(args, v2):
    state = SimpleNamespace()
    root = args.work_root / "dualfm_multiscale"
    names = {**v2.EXTERNAL, "STNet": sorted(p.stem for p in (root / "alignment").glob("*.npz"))}
    if args.smoke_synthetic:
        names = load_json(args.work_root / "spot_inventory.json")
    elif len(names["STNet"]) != 67:
        raise ValueError(f"{root}: expected 67 STNet cache receipts")
    def optical_spot(cohort, name):
        path = root / "features" / cohort / name
        info = load_json(path / "receipt.json")
        ids = np.load(path / "ids.npy", allow_pickle=False)
        xy = np.load(path / "xy.npy", allow_pickle=False)
        if (info["cohort"] != cohort or info["slide"] != name or info["spots"] != len(ids)
                or info["fov_um"] != [112, 336, 560] or len(ids) < 2 or len(set(ids)) != len(ids)
                or xy.shape != (len(ids), 2) or not np.isfinite(xy).all()
                or not np.isfinite(info["mpp"]) or info["mpp"] <= 0):
            raise ValueError(f"{path}: inconsistent optical cache receipt")
        native = None
        geometry = {"STNet": root / "alignment" / f"{name}.npz",
                    "HER2ST": root / "her2st" / name / "geometry.npz"}.get(cohort)
        if geometry:
            with np.load(geometry, allow_pickle=False) as align:
                if (not np.array_equal(ids, align["ids"]) or not np.array_equal(xy, align["xy"])
                        or str(align["patient"].item()) != info["patient"]):
                    raise ValueError(f"{geometry}: optical cache barcode, coordinate or patient mismatch")
                if cohort == "HER2ST" and not (root / "assays" / cohort / name / "meta.npz").is_file():
                    native = geometry.parent / str(align["count"].item())
        for model, width in zip(v2.ENCODERS, v2.WIDTHS):
            with v2.open_mmap(path / f"{model}.npy") as cache:
                if (cache.dtype != np.float16 or cache.ndim != 5 or cache.shape[:4] != (len(ids), 3, 2, 18)
                        or cache.shape[-1] == 0 or (not args.smoke_synthetic and cache.shape[-1] != width)):
                    raise ValueError(f"{path}: incompatible {model} cache shape or dtype")
        return v2.Spot(cohort, name, info["patient"], ids, xy, info["mpp"], native)

    state.spots = {cohort: [optical_spot(cohort, name) for name in names[cohort]] for cohort in v2.COHORTS}
    if not args.smoke_synthetic and len({slide.patient for slide in state.spots["STNet"]}) != 23:
        raise ValueError(f"{root}: expected 23 distinct STNet donors")
    state.hgnc = {} if args.smoke_synthetic else v2.hgnc_map(args)
    return state


def spot_recipe(args, spot):
    base = args.work_root / "dualfm_multiscale/features" / spot.cohort / spot.name
    return {"slide": spot.name, "patient": spot.patient, "cohort": spot.cohort, "mpp": spot.mpp,
            "optical": str(base)}


def e3_optical(recipe):
    base = Path(recipe["optical"])
    xy = np.load(base / "xy.npy", allow_pickle=False) * recipe["mpp"]
    maps = [np.load(base / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in ("midnight", "phikon")]
    blocks = []
    for array in maps:
        # Keep both smallest-FOV terminal CLS views and the full channel width.
        x = np.asarray(array[:, 0, :, 0, :], dtype=np.float32).reshape(len(xy), -1)
        blocks.append(x)
    return xy, blocks


def e3_groups(xy):
    """Reproducible nearby spot groups, with explicit padding on the last block."""
    anchor = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]).clip(1e-8)
    tile = np.floor((xy - xy.min(0)) / (4 * anchor)).astype(np.int64)
    order = np.lexsort((xy[:, 0], xy[:, 1], tile[:, 0], tile[:, 1]))
    indices = np.full((-(-len(order) // 16) * 16,), -1, dtype=np.int64)
    indices[:len(order)] = order
    return indices.reshape(-1, 16)


def e3_basis(x, indices, scaler, device):
    means, scales, projections = scaler
    parts = []
    for arr, mean, scale, projection in zip(x, means, scales, projections):
        optical = (tensor(arr, device, torch.float32) - mean) / scale
        parts.append(optical @ projection)
    h = torch.cat(parts, dim=1)
    h = torch.cat((h, torch.zeros_like(h[:1])), dim=0)
    index = np.where(indices >= 0, indices, len(h) - 1)
    return h[index]


def e3_tables(y, rng, limit):
    """Sample unique sibling-by-gene tables from the fixed ordered panel."""
    n, length, genes = y.shape
    n_genes, n_pairs = genes // 2, length // 2
    if not n_genes:
        return np.empty((0, 2, 2), dtype=np.int64), (np.empty(0, dtype=np.int64),) * 5
    total = n * n_pairs * n_genes
    selected = rng.choice(total, min(total, limit * 3), replace=False)
    p, remainder = divmod(selected, n_pairs * n_genes)
    c = 2 * (remainder // n_genes)
    left = 2 * (remainder % n_genes)
    right = left + 1
    table = y[p[:, None, None], np.stack((c, c + 1), 1)[:, :, None],
              np.stack((left, right), 1)[:, None, :]]
    good = np.flatnonzero((table.sum(-1).min(-1) > 0) & (table.sum(-2).min(-1) > 0)
                          & (table.sum(-1).min(-1) <= 128))[:limit]
    return table[good], (p[good], c[good], c[good] + 1, left[good], right[good])


def take_tables(y, index):
    p, c, d, left, right = index
    return torch.stack((y[p, c, left], y[p, c, right], y[p, d, left], y[p, d, right]), 1).reshape(-1, 2, 2)


def cross_ratio(log_value):
    x, y = log_value.double().unbind(-1)
    diff = x - y
    return diff[..., 0] - diff[..., 1]


def router_from_bank(panel, descriptors, seen, basis, metadata):
    space = ObservableSubspace(basis, tuple(panel[:seen]), torch.ones(seen),
                               torch.zeros(basis.shape[0]), metadata)
    return ConditionalGeneRouter(panel, descriptors, space, hidden_dim=24)


def fit_router(phi, areas, counts, panel, descriptors, seen, *, seed, steps, metadata, smoke):
    """Fit and freeze shared optical budget before fitting fixed-margin odds."""
    device = phi.device
    field = ConservativeSpatialField(phi.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(field.parameters(), lr=.04, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps - 1, 1), eta_min=.004)
    target = counts.sum(-1)
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rows = slice(None) if smoke or len(phi) <= 256 else rng.choice(len(phi), 256, replace=False)
        budget = (field.budget(phi[rows]) + areas[rows].log()).softmax(-1)
        loss = UnifiedObservationLoss.multinomial(target[rows], budget).mean()
        loss.backward()
        optimizer.step()
        if not smoke and step < steps:
            schedule.step()
        if step == 1 or step == steps or step % 12 == 0:
            progress(STAGES[1], "STNet", "SharedBudgetOnly", f"step {step}/{steps}", device,
                     started, loss=float(loss.detach()))
    field.freeze_budget()
    # Each source spot is observed individually. Pool the optical design across
    # source siblings to determine which coefficient directions are observable.
    design = phi.double().flatten(0, 1)
    # Equal area and singleton spot apertures make the pooled observable
    # Jacobian a stack of the centered basis designs.
    centered = (design.reshape_as(phi) - design.reshape_as(phi).mean(1, keepdim=True)).flatten(0, 1)
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    basis = vh[singular > singular[0] * 1e-7].T.contiguous()
    if not basis.size(1):
        raise ValueError("E3 source optics have no observable within-group feature directions")
    router = router_from_bank(panel, descriptors, seen, basis, metadata).to(device)
    y = counts.detach().cpu().numpy().astype(np.int64, copy=False)
    tables, index = e3_tables(y, rng, 512)
    if not len(tables):
        raise ValueError("E3 source has no informative fixed-margin tables")
    tables = tensor(tables, device, torch.int64)
    optimizer = torch.optim.AdamW(router.parameters(), lr=.025, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps - 1, 1), eta_min=.0025)
    p, c, d, left, right = (tensor(i, device, torch.long) for i in index)
    weight = areas / areas.sum(-1, keepdim=True)
    centered_phi = phi.double() - (phi.double() * weight[..., None]).sum(1, keepdim=True)
    pair_design = centered_phi[p[:, None], torch.stack((c, d), dim=1)]
    pair_genes = torch.stack((left, right), dim=1)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if smoke:
            contrast = router(phi, areas, panel[:seen])
            loss = conditional_contrast_loss(tables, take_tables(contrast, index))
        else:
            rows = slice(None) if len(tables) <= 256 else rng.choice(len(tables), 256, replace=False)
            # Fit all anchor coefficients together, then evaluate only the
            # two-by-two contrasts supervised by each sampled source table.
            raw = router.hypernetwork(router.descriptor_bank[:seen]).double()
            contrast = raw - router.anchor_weights @ raw
            coefficient = (contrast @ router.U) @ router.U.mT
            fitted = pair_design[rows] @ coefficient[pair_genes[rows]].mT
            loss = conditional_contrast_loss(tables[rows], fitted)
        loss.backward()
        optimizer.step()
        if not smoke and step < steps:
            schedule.step()
        if step == 1 or step == steps or step % 12 == 0:
            progress(STAGES[1], "STNet", "Paradigm_v3_ConditionalRouter", f"step {step}/{steps}",
                     device, started, loss=float(loss.detach()))
    router.freeze_reference()
    return field, router, len(tables)


def query_log_share(router, phi, area, field, genes=None, *, descriptors=None):
    """Keep all spatial reductions fixed-shape for each requested gene."""
    parts = []
    budget = (field.budget(phi) + area.log()).contiguous()
    take = len(genes) if genes is not None else len(descriptors)
    for col in slices(take):
        z = router(phi, area, genes[col] if genes is not None else None,
                   descriptors=descriptors[col] if descriptors is not None else None)
        columns = [(z[..., i].contiguous() + budget).log_softmax(-1) for i in range(z.shape[-1])]
        parts.append(torch.stack(columns, dim=-1))
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def insertion(router, phi, area, field, seen_ids, held_ids):
    if len(held_ids) < 120:
        raise ValueError("Insertion audit requires 120 distinct unseen descriptors")
    anchors = min(15, len(seen_ids))
    probe = list(seen_ids[:anchors]) + list(held_ids[:50])
    # Insert before the original columns and across the 64-gene split.
    expanded = list(held_ids[50:85]) + probe + list(held_ids[85:120])
    small = query_log_share(router, phi, area, field, probe)
    large = query_log_share(router, phi, area, field, expanded)[..., 35:35 + len(probe)]
    return torch.equal(small, large), float((small - large).abs().max())


def e3_alpha(width, desc_dim, seen):
    from virtualst.paradigm.alpha_balanced_field import BalancedAllocationField, ResidualGeneQueryScorer

    return BalancedAllocationField(width, width, desc_dim, learn_budgets=True, hidden_dim=32,
                                   row_relaxation=.25, seen_genes=seen,
                                   query_scorer=ResidualGeneQueryScorer(desc_dim, 16, canonicalize=True))


def e3_bank(args, v2, state):
    """Freeze unseen membership from stable IDs independently of source expression."""
    if args.smoke_synthetic:
        with np.load(args.work_root / "atlas.npz", allow_pickle=False) as file:
            atlas_ids, desc = file["genes"], file["descriptors"]
        reference = {"source": "synthetic_independent_descriptors"}
    else:
        guide = load_json(args.work_root / "job4/cohort_manifest_atlas_guided.json")
        exclude = {slide.patient for group in state.spots.values() for slide in group}
        atlases = [v2.atlas_pseudobulk(args.work_root / "job4" / filename, guide, exclude)
                   for filename in ("atlas_wu2021.h5ad", "atlas_ccrcc.h5ad")]
        atlas_ids = sorted(set.intersection(*(set(a[0]) for a in atlases)))
        desc, _ = v2.atlas_programs(atlases, atlas_ids, args.seed, torch.device("cpu"))
        desc = desc.numpy()
        reference = {"source": "independent_atlas_pseudobulks", "atlases": [a[2] for a in atlases]}
    source_ids = []
    path = args.work_root / "dualfm_multiscale/assays/STNet"
    for slide in state.spots["STNet"]:
        with np.load(path / slide.name / "meta.npz", allow_pickle=False) as record:
            source_ids.append(set(record["genes"].astype(str)))
    lookup = {str(g): index for index, g in enumerate(atlas_ids)}
    eligible = set(lookup) & set.intersection(*source_ids)

    def stable(gene):
        return hashlib.sha256(f"{args.seed}:{gene}".encode()).digest()

    held = sorted(eligible, key=stable)[:500]
    seen = sorted(eligible.difference(held), key=stable)[:100]
    if len(seen) != 100 or len(held) != 500:
        raise ValueError("Full E3 anchor and held pool needs 600 stable IDs measured across source slides and atlas")
    panel = seen + held
    return panel, desc[[lookup[g] for g in panel]], reference


def fit_e3(args, state, v2, device, internal):
    panel, desc, reference = e3_bank(args, v2, state)
    seen = 100
    source = state.spots["STNet"]
    queries = [slide for cohort, slides in state.spots.items() if cohort != "STNet" for slide in slides]
    v2.assert_disjoint((s.patient for s in source), (s.patient for s in queries))
    rng = np.random.default_rng(args.seed)
    source_design, source_counts = [], []
    donor_slides = defaultdict(int)
    for slide in source:
        donor_slides[slide.patient] += 1
    from scipy import sparse

    for slide in source:
        assay_path = args.work_root / "dualfm_multiscale/assays/STNet" / slide.name
        with np.load(assay_path / "meta.npz", allow_pickle=False) as meta:
            if not np.array_equal(meta["ids"], slide.ids):
                raise ValueError(f"{slide.name}: E3 anchor barcode order differs from optical order")
            columns = {gene: i for i, gene in enumerate(meta["genes"])}
        # The artifact is a CSR archive. Slice the fixed anchors immediately,
        # before making any dense targets or computing source summaries.
        y = sparse.load_npz(assay_path / "counts.npz")[:, [columns[g] for g in panel[:seen]]].toarray()
        xy, modalities = e3_optical(spot_recipe(args, slide))
        idx = e3_groups(xy)
        eligible = np.flatnonzero((idx >= 0).all(1))
        quota = max(2, 10 // donor_slides[slide.patient])
        idx = idx[rng.choice(eligible, min(len(eligible), quota), replace=False)]
        if not len(idx):
            raise ValueError(f"{slide.name}: no complete E3 source spot groups")
        source_design.append((modalities, idx))
        source_counts.append(y[idx])
    counts = tensor(np.concatenate(source_counts), device)
    mean, scale, projection = [], [], []
    for modality in range(2):
        raw = np.concatenate([parts[modality][idx].reshape(-1, parts[modality].shape[-1])
                              for parts, idx in source_design])
        mean.append(tensor(raw.mean(0), device, torch.float32))
        scale.append(tensor(raw.std(0).clip(.01), device, torch.float32))
        matrix = rng.standard_normal((raw.shape[1], 8)) / np.sqrt(raw.shape[1])
        projection.append(tensor(matrix, device, torch.float32))
    scaler = mean, scale, projection
    features = torch.cat([e3_basis(parts, idx, scaler, device) for parts, idx in source_design])
    desc = tensor(desc, device, torch.float32)
    area = features.new_ones(features.shape[:2], dtype=torch.float64)
    trained = {}
    for backbone in BACKBONES:
        sub = backbone_features(features, backbone)
        iterations = 3 if args.smoke_synthetic else 120
        progress(STAGES[1], "STNet", backbone, "fitting", device, args.started,
                 groups=len(sub))
        field, router, informative = fit_router(sub, area, counts, panel, desc, seen, seed=args.seed,
                                                steps=iterations, metadata=reference, smoke=args.smoke_synthetic)
        normalized = torch.log1p(counts)
        response = normalized - normalized.mean(1, keepdim=True)
        descriptors = desc[:seen].double()
        ridge_x = (sub - sub.mean(1, keepdim=True)).reshape(-1, sub.shape[-1])
        linear = ridge(ridge_x, response.reshape(-1, seen), .1)
        transfer = ridge(descriptors, linear[1].T, .1)
        abundance = ridge(descriptors, normalized.flatten(0, 1).mean(0)[:, None], .1)
        alpha = e3_alpha(sub.shape[-1], desc.shape[-1], seen).to(device)
        anchors = torch.ones(seen, device=device, dtype=torch.bool)
        opt = torch.optim.AdamW(alpha.parameters(), lr=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(iterations - 1, 1), eta_min=.001)
        batch_size = 16 if args.smoke_synthetic else 256
        started = time.perf_counter()
        for step in range(1, iterations + 1):
            opt.zero_grad(set_to_none=True)
            indices = rng.choice(len(sub), min(batch_size, len(sub)), replace=False)
            x, y, a = sub[indices], counts[indices], area[indices]
            fitted = alpha.allocate_children(y.sum(1).clamp_min(1), x, a, desc[:seen], anchors,
                                             torch.ones(len(x), device=device, dtype=torch.bool))
            loss = UnifiedObservationLoss.multinomial(y.mT, fitted.mT).sum() / y.sum().clamp_min(1)
            loss.backward()
            opt.step()
            if not args.smoke_synthetic and step < iterations:
                schedule.step()
            if step == 1 or step == iterations or step % 12 == 0:
                progress(STAGES[1], "STNet", "Alpha_v2.4_E3", f"step {step}/{iterations}",
                         device, started, backbone=backbone, loss=float(loss.detach()))
        trained[backbone] = dict(field=field.state_dict(), router=router.state_dict(),
                                 alpha=alpha.state_dict(), linear=transfer, abundance=abundance,
                                 informative_tables=informative)
    path = internal / "e3.pt"
    torch.save(_safe_checkpoint(dict(models=trained, scaler=scaler, descriptors=desc)), path)
    return {"kind": STAGES[1], "checkpoint": str(path), "panel": panel, "reference": reference,
            "anchors": seen, "queries": [spot_recipe(args, s) for s in queries],
            "source_counts": summary_counts(counts.cpu().numpy()), "smoke": args.smoke_synthetic}


def _safe_checkpoint(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj.copy())
    if isinstance(obj, dict):
        return {k: _safe_checkpoint(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_safe_checkpoint(v) for v in obj)
    return obj


def backbone_features(features, backbone):
    if backbone == BACKBONES[0]:
        return features[..., :8]
    if backbone == BACKBONES[1]:
        return features[..., 8:]
    return features


@torch.no_grad()
def predict_e3(job, device, internal, seed):
    saved = torch.load(job["checkpoint"], map_location=device, weights_only=True)
    d = saved["descriptors"]
    seen = job["anchors"]
    panel = job["panel"]
    held_ids = panel[seen:]
    bins = np.quantile(d[seen:, 0].cpu().numpy(), [0.25, .5, .75])
    strata = np.searchsorted(bins, d[seen:, 0].cpu().numpy(), side="left")
    rng = np.random.default_rng(seed)
    perm = np.arange(len(held_ids))
    for stratum in np.unique(strata):
        where = np.flatnonzero(strata == stratum)
        perm[where] = rng.permutation(where)
    audit = {}
    batch_size = 8 if job.get("smoke", False) else 256
    for recipe in job["queries"]:
        started = time.perf_counter()
        xy, x = e3_optical(recipe)
        idx = e3_groups(xy)
        slide = recipe["slide"]
        folder = internal / f"e3_{slide}"
        folder.mkdir(exist_ok=True)
        np.save(folder / "groups.npy", idx, allow_pickle=False)
        features = e3_basis(x, idx, saved["scaler"], device)
        for backbone in BACKBONES:
            model = saved["models"][backbone]
            phi = backbone_features(features, backbone)
            area = phi.new_ones(phi.shape[:2], dtype=torch.float64)
            field = ConservativeSpatialField(phi.shape[-1]).to(device)
            field.load_state_dict(model["field"])
            state = model["router"]
            router = router_from_bank(panel, d, seen, state["U"], {}).to(device)
            router.load_state_dict(state)
            alpha = e3_alpha(phi.shape[-1], d.shape[-1], seen).to(device)
            alpha.load_state_dict(model["alpha"])
            equal, delta = insertion(router, phi[:4], area[:4], field, panel[:seen], held_ids)
            small, medium, full = (query_log_share(router, phi[:1], area[:1], field, held_ids[:size])
                                   for size in (100, 250, 500))
            for candidate in (small, medium):
                prefix = full[..., :candidate.shape[-1]]
                equal &= torch.equal(candidate, prefix)
                delta = max(delta, float((candidate - prefix).abs().max()))
            if not equal:
                raise AssertionError(f"{slide}/{backbone}: E3 query insertion changed logits by {delta}")
            odds = small[:, :2, :2]
            offset = odds.new_tensor([[.2], [1.4]]) + odds.new_tensor([[-.8, .7]])
            odds_error = float((cross_ratio(odds + offset) - cross_ratio(odds)).abs().max())
            if odds_error > 1e-12:
                raise AssertionError(f"{slide}/{backbone}: fixed-margin odds drift {odds_error}")
            audit[f"{slide}/{backbone}"] = {"insertion_torch_equal": equal, "insertion_delta": delta,
                                             "cross_ratio_invariance_error": odds_error,
                                             "source_informative_tables": model["informative_tables"]}
            files = {arm: np.lib.format.open_memmap(folder / f"{backbone}.{arm}.npy",
                                                   mode="w+", dtype="float64",
                                                   shape=(*phi.shape[:2], len(held_ids))) for arm in E3_ARMS}
            for block in slices(len(phi), batch_size):
                h, a = phi[block], area[block]
                shared = (field.budget(h) + a.log()).log_softmax(1)[..., None]
                routed = query_log_share(router, h, a, field, held_ids).cpu().numpy()
                files[E3_ARMS[4]][block] = routed
                files[E3_ARMS[1]][block] = routed[..., perm]
                for col in slices(len(held_ids)):
                    descriptor = d[seen:][col]
                    width = len(descriptor)
                    files[E3_ARMS[0]][block, :, col] = shared.expand(-1, -1, width).cpu()
                    slope = ridge_predict(model["linear"], descriptor)
                    linear = (h.double() @ slope.T).mT.contiguous().log_softmax(-1).mT
                    files[E3_ARMS[2]][block, :, col] = linear.cpu()
                    anchor_flag = torch.arange(seen + width, device=device) < seen
                    together = torch.cat((d[:seen], descriptor))
                    parent = ridge_predict(model["abundance"], together).squeeze(1)
                    parent = parent.clamp(-4, 8).exp().expand(len(h), -1)
                    pred = alpha.allocate_children(parent, h, a, together, anchor_flag,
                                                   torch.ones(len(h), device=device, dtype=torch.bool))
                    files[E3_ARMS[3]][block, :, col] = (pred[..., seen:] / parent[:, None, seen:]).log().cpu()
            for file in files.values():
                file.flush()
            del file, files
            progress(STAGES[1], slide, backbone, "predicted", device, started, groups=len(phi))
    save_json(internal / "e3_insertion.json", audit)


def score_e3(args, state, v2, job, internal):
    rows, gene_rows = [], []
    audit = load_json(internal / "e3_insertion.json")
    by_name = {slide.name: slide for slides in state.spots.values() for slide in slides}
    for recipe in job["queries"]:
        slide = by_name[recipe["slide"]]
        folder = internal / f"e3_{slide.name}"
        idx = np.load(folder / "groups.npy")
        # An incomplete last block can have optical context but no imputed target RNA.
        complete = (idx >= 0).all(1)
        assay = v2.spot_assay(args, state, slide)
        for size in (100, 250, 500):
            genes = job["panel"][job["anchors"]:job["anchors"] + size]
            counts, measured = v2.panel_counts(assay, genes)
            counts = counts[idx[complete]]
            if not measured.any() or not len(counts):
                for backbone in BACKBONES:
                    for arm in E3_ARMS:
                        row = dict(slide=slide.name, cohort=slide.cohort, donor=slide.patient,
                                   backbone=backbone, arm=arm, query_size=size,
                                   measured_genes=int(measured.sum()), measured_gene_coverage=float(measured.mean()),
                                   Within_PCC=None, Log_Cross_Ratio_PCC=None, Conditional_NLL=None,
                                   informative_tables=0)
                        if arm == E3_ARMS[-1]:
                            row.update(audit[f"{slide.name}/{backbone}"])
                        rows.append(row)
                continue
            tables, selection = e3_tables(counts, np.random.default_rng(args.seed), 4096)
            observed = np.log(tables + .5)
            omega = observed[:, 0, 0] - observed[:, 0, 1] - observed[:, 1, 0] + observed[:, 1, 1]
            q = counts / counts.sum(1, keepdims=True).clip(1)
            live = counts.sum(1) > 0
            for backbone in BACKBONES:
                audit_row = audit[f"{slide.name}/{backbone}"]
                for arm in E3_ARMS:
                    file = folder / f"{backbone}.{arm}.npy"
                    pred = np.load(file, mmap_mode="r")[complete, :, :size][..., measured]
                    if len(tables):
                        odds = cross_ratio(take_tables(torch.from_numpy(pred), selection))
                        exact = UnifiedObservationLoss.conditional_odds(torch.from_numpy(tables), log_odds=odds)
                        odds_pcc = float(metrics.corr(odds.numpy(), omega, axis=0))
                        odds_nll = float(exact.nll[exact.valid].mean())
                    else:
                        odds_pcc, odds_nll = None, None
                    p = np.where(live[:, None], np.exp(pred) - 1 / 16, 0).reshape(-1, pred.shape[-1])
                    target = np.where(live[:, None], q - 1 / 16, 0).reshape(-1, pred.shape[-1])
                    pcc = metrics.corr(p, target, centered=False)
                    row = dict(slide=slide.name, cohort=slide.cohort, donor=slide.patient, backbone=backbone,
                               arm=arm, query_size=size, measured_genes=int(measured.sum()),
                               measured_gene_coverage=float(measured.mean()), Within_PCC=float(pcc.mean()),
                               Log_Cross_Ratio_PCC=odds_pcc, Conditional_NLL=odds_nll, informative_tables=len(tables))
                    if arm == E3_ARMS[-1]:
                        row.update(audit_row)
                        if size == 500:
                            gene_rows.extend(dict(slide=slide.name, donor=slide.patient, backbone=backbone,
                                                  gene=g, Within_PCC=float(r))
                                             for g, r in zip(np.asarray(genes)[measured], pcc))
                    rows.append(row)
    if gene_rows:
        write_csv(args.output_dir / "fig_exports/e3_per_gene.csv", gene_rows)
    return rows, {"source_counts": job["source_counts"], "reference": job["reference"],
                  "anchors": job["panel"][:job["anchors"]], "held_ids": job["panel"][job["anchors"]:],
                  "insertion_delta_max": max(v["insertion_delta"] for v in audit.values()),
                  "insertion_torch_equal": all(v["insertion_torch_equal"] for v in audit.values())}


def fit_spot_bands(fit, evaluators, y, ridge_within, device):
    """Fit gene-specific scalar gains on ridge fields, with fixed DC protection."""
    gains = tensor([1., 0., 0., 1.], device)[:, None]
    columns = len(next(iter(y.values()))[0])
    n = len(gains)
    gram = torch.zeros((columns, n, n), device=device, dtype=torch.float64)
    rhs = torch.zeros((columns, n, 1), device=device, dtype=torch.float64)
    donors = defaultdict(int)
    for slide in fit:
        donors[slide.patient] += 1
    for slide in fit:
        values = ridge_within[slide.name]
        evaluator = evaluators[slide.name]
        design = spot_components(evaluator, values)
        target = y[slide.name].double() - y[slide.name].double().mean(0)
        scale = 1 / (len(donors) * donors[slide.patient] * len(target))
        x = design.permute(2, 0, 1).contiguous()
        gram += scale * (x @ x.mT)
        rhs += scale * (x @ target.T[..., None])
    # Center regularization around exact full-field reconstruction.
    eye = torch.eye(n, dtype=torch.float64, device=device)
    penalty = .05
    return torch.linalg.solve(gram + penalty * eye,
                              rhs + penalty * gains.expand(-1, columns).T[..., None]).squeeze(-1).T


def spot_octave(slide, morphology, device, smoke):
    area = 1. if smoke else np.pi * (50.) ** 2
    optical = tensor(morphology, device, torch.float32)
    return OctaveScaleEvaluator(slide.physical, tensor(np.full(len(slide.xy), area), device), optical,
                                sigma_opt=1.0, cutoffs_um=WIDTHS, exact_max_nodes=256)


def spot_components(evaluator, values):
    op = evaluator.operator
    pieces = torch.cat([op.apply(values[:, col], SPOT_WIDTHS) for col in slices(values.shape[1])], dim=-1)
    return torch.cat((pieces, (values - pieces.sum(0))[None]), dim=0)


def spot_plans(args, state, v2):
    if not args.smoke_synthetic:
        return v2.spot_plan(args, state.spots)[0]
    from virtualst.baselines.models import grouped_folds

    source = state.spots["STNet"]
    panel = load_json(args.work_root / "spot_panel.json")
    plans = []
    for index, (train, held) in enumerate(grouped_folds([s.patient for s in source], 5, 42), 1):
        fit = [s for s in source if s.patient in train]
        query = [s for s in source if s.patient in held]
        plans.append((f"fold{index}", fit, {"STNet": query}, panel, None))
    return plans + [("external", source, {c: state.spots[c] for c in v2.COHORTS if c != "STNet"}, panel, None)]


def frozen_spot_parameters(args, partition, fit, query, panel):
    if not args.spot_reference.is_file():
        return None
    reference = load_json(args.spot_reference)
    if reference.get("status") != "complete" or reference.get("errors"):
        raise ValueError(f"{args.spot_reference}: frozen ridge reference failed")
    record = reference["partitions"][partition]
    if (record["panel"] != panel
            or set(record["fit_patients"]) != {slide.patient for slide in fit}
            or set(record["query_patients"]) != {slide.patient for slide in query}):
        raise ValueError(f"{args.spot_reference}: panel or donor mismatch for {partition}")
    return record["selected"]["DualFM_Ridge"]


def spot_ridge_workspace(n, width, chunk):
    return 2 * n * width + 4 * (4 * n * n + 8 * n * chunk)


def spot_variances(v2, fit, optical, means):
    """Reuse each section's within-slide second moment across donor folds."""
    variances = {}
    for slide in fit:
        x, _ = optical[slide.name]
        mean = means[slide.name]
        variances[slide.name] = torch.cat([
            x[:, col].to(mean, copy=True).sub_(mean[col]).square_().mean(0)
            for col in v2.feature_slices(len(mean))
        ])
    return variances


def spot_stage(args, v2, state, device, *, extra_predictions=None):
    slides = [s for group in state.spots.values() for s in group]
    if args.smoke_synthetic:
        optical = {s.name: v2.spot_features(s, args) for s in slides}
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            values = pool.map(lambda s: v2.spot_features(s, args), slides)
            optical = {s.name: value for s, value in zip(slides, values)}
    if device.type == "cuda" and args.preload_ram:
        free, total = torch.cuda.mem_get_info(device)
        payload = sum(value.numel() * value.element_size() for value, _ in optical.values())
        n = sum(len(s.xy) for s in state.spots["STNet"])
        width = next(iter(optical.values()))[0].shape[1]
        workspace = spot_ridge_workspace(n, width, v2.FEATURE_CHUNK)
        if total >= 48 * 2**30 and workspace + payload <= .8 * free:
            optical = {k: (x.to(device), morphology) for k, (x, morphology) in optical.items()}
    means = v2.spot_feature_means(slides, optical, device)
    variances = spot_variances(v2, state.spots["STNet"], optical, means)
    evaluators = {s.name: spot_octave(s, optical[s.name][1], device, args.smoke_synthetic) for s in slides}
    source = {s.name: v2.spot_assay(args, state, s) for s in state.spots["STNet"]}
    rows, bands, coverage = [], [], {}

    for partition, fit, groups, panel, _ in spot_plans(args, state, v2):
        started = time.perf_counter()
        query = [s for group in groups.values() for s in group]
        v2.assert_disjoint((s.patient for s in fit), (s.patient for s in query))
        masses = v2.slide_weights(fit)
        scale = torch.zeros_like(variances[fit[0].name])
        for slide, mass in zip(fit, masses):
            scale.add_(variances[slide.name], alpha=mass)
        data = v2.DestainedSpots(optical, means, scale.sqrt_().clamp_min_(.01), {})
        y = v2.spot_targets(fit, source, panel, device)
        within = v2.within_targets(fit, y)
        if args.smoke_synthetic:
            penalty, level_penalty = .01, .01
        else:
            selected = frozen_spot_parameters(args, partition, fit, query, panel)
            if selected is None:
                best, _ = v2.tune_field(args, fit, source, optical, means, panel, device)
                selected = best["DualFM_Ridge"]
            penalty, level_penalty = selected["alpha"], selected["level_ridge_penalty"]
        weights = [(mass / len(y[s.name])) ** .5 for s, mass in zip(fit, masses)]
        n = sum(len(y[s.name]) for s in fit)
        workspace = spot_ridge_workspace(n, len(data.scale), v2.FEATURE_CHUNK)
        if device.type == "cuda" and workspace > .8 * torch.cuda.mem_get_info(device)[0]:
            data = replace(data, means={name: value.cpu() for name, value in data.means.items()},
                           scale=data.scale.cpu(), kernels={})
        design = v2.rkhs_rows(fit, data, "within", weights)
        rhs = torch.cat([within[s.name].to(data.scale) * w for s, w in zip(fit, weights)], dim=0)
        coef = v2.dual_coefficients(design, rhs, (penalty,))[penalty]
        del design, rhs
        progress(STAGES[2], partition, "DualFM_Ridge", "fit", device, started,
                 rows=n, gram_device=data.scale.device)

        def ridge_within(slide):
            predicted = torch.zeros((len(slide.xy), len(panel)), dtype=torch.float64, device=coef.device)
            for col, arr in data.blocks(slide.name, "within"):
                predicted += arr.double() @ coef[col].double()
            return ProtectedSpotLevel().project(predicted.to(device))

        y_bar, level_path = v2.spot_level_path(fit, query, means, y, (level_penalty,))
        fit_fields = {s.name: ridge_within(s) for s in fit}
        gains = fit_spot_bands(fit, evaluators, y, fit_fields, device)
        del fit_fields
        reference = np.concatenate([y[s.name].cpu().numpy() for s in fit])
        observed_range = np.maximum(1e-3, np.quantile(reference, .99, axis=0) - np.quantile(reference, .01, axis=0))
        ref_mean = reference.mean(0)
        coverage[partition] = {"fit_donors": sorted({s.patient for s in fit}), "panel_size": len(panel),
                               "feature_width": len(data.scale), "ridge_penalty": penalty,
                               "level_penalty": level_penalty, "gram_device": str(data.scale.device)}
        def optical_readouts(slide):
            level = (y_bar + level_path[level_penalty][slide.name]).double()
            within_ridge = ridge_within(slide)
            pieces = spot_components(evaluators[slide.name], within_ridge)
            return level, within_ridge, pieces * gains[:, None]

        sealed = extra_predictions(partition, fit, query, optical, y, optical_readouts) if extra_predictions else {}
        for slide in query:
            evaluator = evaluators[slide.name]
            if extra_predictions is None:
                level, within_ridge, pieces = optical_readouts(slide)
                readouts = {"DualFM_Ridge": ProtectedSpotLevel().predict(level, within_ridge[None]).cpu().numpy(),
                            "ProtectedSpotLevel": ProtectedSpotLevel().predict(level, pieces).cpu().numpy()}
            else:
                readouts = sealed[slide.name]
            assay = v2.spot_assay(args, state, slide)
            target, measured = v2.assay_io.target(assay, panel)
            keep = assay.depth > 0
            if not measured.any() or keep.sum() < 2:
                raise ValueError(f"{slide.name}: insufficient assayed support")
            graph = graph_metrics(slide.physical[keep], optical[slide.name][1][keep])
            target_measured = target[:, measured] if target.shape[1] == len(measured) else target
            truth = target_measured[keep].astype(np.float64)
            morph = optical[slide.name][1][keep]
            measured_octave = (evaluator if keep.all() else
                               OctaveScaleEvaluator(slide.physical[keep], tensor(np.ones(keep.sum()), device),
                                                    morph, sigma_opt=1.0, cutoffs_um=WIDTHS, exact_max_nodes=256))
            full_truth = target_measured.astype(np.float64)
            all_bias = {arm: float(np.square((pred[:, measured] - full_truth).mean(0)).mean())
                        for arm, pred in readouts.items()}
            delta = all_bias["ProtectedSpotLevel"] - all_bias["DualFM_Ridge"]
            if slide.cohort == "P08" and abs(delta) > 1e-10:
                raise AssertionError(f"{slide.name}: full-support bias drift {delta}")
            measured_bias = {}
            for arm, pred in readouts.items():
                pred = pred[keep][:, measured]
                values, by_gene = metrics.slide_metrics(pred, truth, graph, ref_mean[measured],
                                                        observed_range[measured],
                                                        (np.arange(len(panel)) < 50)[measured])
                measured_bias[arm] = values["bias_mse"]
                ari, nmi = domain_scores(pred, truth, args.seed)
                record = dict(partition=partition, cohort=slide.cohort, donor=slide.patient,
                              slide=slide.name, arm=arm, rows_scored=int(keep.sum()),
                              measured_genes=int(measured.sum()), total_mse=values["total_mse"],
                              bias_mse=values["bias_mse"], within_mse=values["within_mse"],
                              HVG50_PCC=values["top50_hvg_pcc"], HVG250_PCC=values["top250_hvg_pcc"],
                              Graph_SSIM=values["graph_ssim"], Signed_EdgeR=values["signed_edge_r"],
                              ARI=ari, NMI=nmi, full_optical_support_bias_mse=all_bias[arm],
                              delta_bias_mse=delta if arm == "ProtectedSpotLevel" else 0.)
                result = octave_rows(measured_octave, pred, truth, stage=STAGES[2], partition=partition,
                                     cohort=slide.cohort, donor=slide.patient, slide=slide.name, arm=arm)
                for band in result:
                    record[f"Octave_PCC_{band['band']}"] = band["PCC"]
                bands.extend(result)
                if arm == "ProtectedSpotLevel":
                    record["measured_support_delta_bias_mse"] = values["bias_mse"] - measured_bias["DualFM_Ridge"]
                rows.append(record)
                progress(STAGES[2], slide.name, arm, "scored", device, started, partition=partition,
                         loss=float(values["total_mse"]))
    audit = max(abs(row["delta_bias_mse"]) for row in rows if row["cohort"] == "P08")
    return rows, bands, {"partitions": coverage, "p08_max_abs_delta_bias_mse": audit}


def domain_scores(pred, truth, seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        target_size = min(4, len(np.unique(truth, axis=0)))
        pred_size = min(target_size, len(np.unique(pred, axis=0)))
        target = KMeans(n_clusters=target_size, random_state=seed, n_init=1).fit_predict(truth)
        estimate = KMeans(n_clusters=pred_size, random_state=seed, n_init=1).fit_predict(pred)
    return float(adjusted_rand_score(target, estimate)), float(normalized_mutual_info_score(target, estimate))


def polygon_data(path, ids):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from shapely.geometry import Polygon

    vertices = defaultdict(list)
    selected = pa.array(ids.tolist())
    for part in pq.ParquetFile(path).iter_batches(columns=["cell_id", "vertex_x", "vertex_y"]):
        strings = pc.cast(part.column(0), pa.string())
        chosen = part.filter(pc.is_in(strings, value_set=selected))
        keys, xs, ys = [col.to_pylist() for col in chosen.columns]
        for key, x, y in zip(keys, xs, ys):
            vertices[str(key)].append((x, y))
    return {cell: Polygon(xy) for cell, xy in vertices.items() if len(xy) >= 3}


def native_cell_features(store, masks, device, workers):
    """Integrate both native token maps over every cell's complete physical mask."""
    from shapely import area as polygon_area, intersection, polygons
    from shapely.strtree import STRtree

    corners = np.asarray([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    affines = store.unit_to_um
    boxes = polygons(corners @ np.swapaxes(affines[:, :2, :2], -1, -2) + affines[:, None, :2, 2])
    tree = STRtree(boxes)
    nuclei, outers = zip(*masks)
    rings = [outer.difference(inner) for inner, outer in masks]
    cells, tiles = tree.query(outers, predicate="intersects")
    coverage = polygon_area(intersection(boxes[tiles], np.asarray(outers, dtype=object)[cells]))
    valid = store.tissue_mask[tiles] & (coverage > 0)
    cells, tiles = cells[valid], tiles[valid]
    order = np.argsort(tiles, kind="stable")
    cells, tiles = cells[order], tiles[order]
    covered = np.bincount(cells, weights=coverage[valid][order], minlength=len(masks))
    if not np.any(covered > 0):
        raise ValueError("No cell mask intersects a registered optical tile")
    inner_area, outer_area = (polygon_area(polys) for polys in (nuclei, outers))
    ring_area = polygon_area(rings)
    geometry = np.column_stack((inner_area, outer_area,
                                [4 * np.pi * p.area / p.length**2 for p in nuclei],
                                [4 * np.pi * p.area / p.length**2 for p in outers]))
    values = torch.zeros((len(masks), 260), dtype=torch.float64, device=device)
    values[:, 256:] = tensor(geometry, device)
    arrays = store.midnight_spatial, store.phikon_spatial
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for chunk in slices(len(cells), 512):
            cell_rows = tensor(cells[chunk], device, torch.long)
            selected, indices = np.unique(tiles[chunk], return_inverse=True)
            index = tensor(indices, device, torch.long)
            for model, array in enumerate(arrays):
                width = array.shape[1]

                def stencil(pair):
                    cell, tile = pair
                    return np.stack((polygon_token_areas(nuclei[cell], affines[tile], width) / inner_area[cell],
                                     polygon_token_areas(rings[cell], affines[tile], width) / ring_area[cell]))

                pairs = zip(cells[chunk], tiles[chunk])
                overlaps = np.asarray(list(pool.map(stencil, pairs) if workers > 1 else map(stencil, pairs)))
                tokens = optical_tensor(array[selected], device).double().flatten(1, 2)
                pooled = (tensor(overlaps, device) @ tokens[index]).flatten(1)
                values[:, model * 128:(model + 1) * 128].index_add_(0, cell_rows, pooled)
    return values, covered / outer_area


def cell_geometry_dir(args, name):
    geometry = args.cell_mask_dir / name
    if (geometry / "cells.parquet").is_file():
        return geometry, "registered_he_masks"
    return xenium_raw_dir(args, name), "raw_xenium_assay_segmentation"


def cell_input(args, v2, job, name, device):
    import pandas as pd

    store = highres_store(job, name, preload_ram=args.preload_ram)
    geometry, segmentation = cell_geometry_dir(args, name)
    frame = pd.read_parquet(geometry / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    ids = frame.cell_id.astype(str).to_numpy()
    points = frame[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    if len(set(ids)) != len(ids) or not len(ids) or not np.isfinite(points).all():
        raise ValueError(f"{geometry}: invalid optical cell IDs or coordinates")
    if len(ids) > args.max_cells:
        # H&E-only spatial ROI, frozen before assay matrix access.
        distance = np.square(points - np.median(points, axis=0)).sum(1)
        keep = np.argsort(distance, kind="stable")[:args.max_cells]
        ids, points = ids[keep], points[keep]
    outer = polygon_data(geometry / "cell_boundaries.parquet", ids)
    nuclei = geometry / "nucleus_boundaries.parquet"
    if nuclei.is_file():
        inner = polygon_data(nuclei, ids)
        nuclear_source = "nucleus_boundaries.parquet"
    else:
        from shapely.affinity import scale

        inner = {key: scale(poly, xfact=.55, yfact=.55, origin="centroid")
                 for key, poly in outer.items() if poly.is_valid}
        nuclear_source = "inner_0.55_cell_polygon_proxy"
    eligible = np.asarray([i for i, cell in enumerate(ids) if cell in inner and cell in outer
                           and inner[cell].is_valid and outer[cell].is_valid
                           and outer[cell].covers(inner[cell]) and 0 < inner[cell].area < outer[cell].area])
    if len(eligible) < 24:
        raise ValueError(f"{geometry}: too few valid nested cell masks")
    ids, points = ids[eligible], points[eligible]
    masks = [(inner[cell], outer[cell]) for cell in ids]
    features, fraction = native_cell_features(store, masks, device, 1 if args.smoke_synthetic else 8)
    keep = fraction >= 1 - 1e-9
    if keep.sum() < 24:
        raise ValueError(f"{name}: too few completely optically supported masks")
    receipt = {"cell_mask_source": segmentation, "nuclear_mask_source": nuclear_source}
    progress(STAGES[3], name, "CellMaskNiche", "pooled", device, args.started,
             cells=int(keep.sum()), **receipt)
    return ids[keep], points[keep], features[keep], fraction[keep], receipt


def cell_truth(args, v2, job, name, ids):
    import h5py

    store = highres_store(job, name)
    raw = highres_raw(args, name, store, v2)
    matrix = args.work_root / "truth" / f"{name}.cells.h5" if args.smoke_synthetic else raw.matrix
    with h5py.File(matrix) as file:
        barcodes = file["matrix/barcodes"][:].astype(str)
    if len(set(barcodes)) != len(barcodes):
        raise ValueError(f"{matrix}: duplicate cell assay IDs")
    geometry, _ = cell_geometry_dir(args, name)
    links = geometry / "assay_crosswalk.json"
    cell_to_assay = load_json(links) if links.is_file() else dict(zip(ids, ids))
    mapped = [cell_to_assay.get(cell, "") for cell in ids]
    if len({x for x in mapped if x}) != sum(bool(x) for x in mapped):
        raise ValueError(f"{links}: H&E-to-assay links must be one-to-one")
    assay_to_cell = {assayed: i for i, assayed in enumerate(mapped) if assayed}
    rows = np.asarray([assay_to_cell.get(cell, -1) for cell in barcodes])
    keep = np.isin(np.arange(len(ids)), rows[rows >= 0])
    if keep.sum() < 24:
        raise ValueError(f"{name}: fewer than 24 H&E masks have a one-to-one assay link")
    raw.matrix = matrix
    # Both smoke and real use the same streamed CSC cell matrix reader.
    return raw, rows, keep


def cell_graph(points, state, area, seed, k=12, *, controls=True):
    distance, nearest = cKDTree(points).query(points, k=min(k + 1, len(points)))
    in_radius = (distance[:, 1:] <= 70.)
    dst = np.broadcast_to(np.arange(len(points))[:, None], in_radius.shape)[in_radius]
    src = nearest[:, 1:][in_radius]
    device = state.device
    weight = tensor(np.exp(-distance[:, 1:][in_radius] / 24.), device)
    graph = tensor(src, device, torch.long), tensor(dst, device, torch.long), weight
    density = tensor(1 / np.maximum(distance[:, min(6, distance.shape[1] - 1)], 1.) ** 2, device)
    if not controls:
        return graph, None, density, None, None, {}
    area_strata = torch.bucketize(area, area.quantile(area.new_tensor([.33, .66])).contiguous())
    density_strata = torch.bucketize(density, density.quantile(density.new_tensor([.33, .66])).contiguous())
    rewired, audit = CellMaskNiche.local_constrained_rewire(
        points, graph, state, area, distance_bins_um=(12., 24., 40., 55., 70.), decay_length_um=24.,
        seed=seed)
    return graph, rewired, density, area_strata, density_strata, audit


def cell_design(points, optical, project, seed, *, controls=True):
    area = optical[:, 257].contiguous()
    features = optical[:, :256] @ project
    intrinsic = torch.cat((features, (area.log())[:, None], optical[:, 258:]), dim=1)
    g, rewire, density, area_bin, density_bin, stats = cell_graph(points, intrinsic, area, seed,
                                                                controls=controls)
    real = CellMaskNiche.encode(intrinsic, area, g, nuclear_density=density)
    if not controls:
        return intrinsic, (real,), stats
    fake = CellMaskNiche.encode(intrinsic, area, rewire, nuclear_density=density)
    shuffled = CellMaskNiche.stratified_sender_permutation(intrinsic, area_bin, density_bin, seed=seed)
    exposure = CellMaskNiche.exposure(shuffled, area, g)
    degree = CellMaskNiche.exposure(torch.ones_like(area[:, None]), area, g)
    nuisance = torch.cat((torch.ones_like(area[:, None]), intrinsic, area[:, None], density[:, None], degree), dim=1)
    permuted = CellMaskNiche.orthogonalize(exposure, nuisance, area)
    return intrinsic, (real, fake, permuted), stats


def cell_stage(args, v2, device, *, fit_extras=None, cell_metrics=None):
    job = {"inventory": str(args.inventory), "cache": str(args.work_root / "job3/highres")}
    source, *queries = XENIUM
    queries = [name for name in queries if args.donors[name] != args.donors[source]]
    ids, xy, optical, support, receipt = cell_input(args, v2, job, source, device)
    masks = {source: receipt}
    rng = np.random.default_rng(args.seed)
    projection = tensor(rng.standard_normal((256, 12)) / 16, device)
    x, (real,), _ = cell_design(xy, optical, projection, args.seed, controls=False)
    raw, mapping, known = cell_truth(args, v2, job, source, ids)
    genes = sorted(g for g in raw.genes if g)
    if len(genes) > 256:
        atlas = args.work_root / "job4/atlas_wu2021.h5ad"
        atlas_gene, expression, _ = v2.atlas_pseudobulk(
            atlas, load_json(args.work_root / "job4/cohort_manifest_atlas_guided.json"), args.donors.values())
        ordered = sorted(zip(atlas_gene, expression.var(0)), key=lambda pair: -pair[1])
        eligible = set(genes)
        genes = [g for g, _ in ordered if g in eligible][:128]
    genes = genes[:128]
    count_args = SimpleNamespace(smoke_synthetic=False)
    y, _ = aggregate_counts(count_args, raw, mapping, genes, len(ids))
    order = np.argsort(-np.log1p(y[known]).var(0), kind="stable")[:32]
    panel = np.asarray(genes)[order].tolist()
    target = tensor(np.log1p(y[:, order]), device)
    intrinsic = ridge(x[known], target[known], .05)
    response = target - ridge_predict(intrinsic, x)
    scale = real[known].square().mean(0).sqrt().clamp_min(.01)
    niche = ridge((real / scale)[known], response[known], .1)
    extra = fit_extras(xy, optical, x, target, known, intrinsic, niche, scale) if fit_extras else None
    rows = []
    for name in queries:
        ids, xy, optical, support, receipt = cell_input(args, v2, job, name, device)
        masks[name] = receipt
        x, exposures, audit = cell_design(xy, optical, projection, args.seed)
        if audit["rewire_changed_fraction"] < .25 or audit["degree_l1_drift"] or audit["delta_exposure_rms"] <= 0.:
            raise RuntimeError(f"{name}: weak or invalid local rewire ({audit})")
        if extra is None:
            base = ridge_predict(intrinsic, x)
            predictions = dict(zip(CELL_ARMS, (base, *(base + ridge_predict(niche, n / scale) for n in exposures))))
        else:
            predictions = extra(xy, optical, x, exposures)
        raw, mapping, keep = cell_truth(args, v2, job, name, ids)
        reality, measured = aggregate_counts(count_args, raw, mapping, panel, len(ids))
        if not measured.any():
            raise ValueError(f"{name}: no measured genes in the source cell panel")
        truth = np.log1p(reality[keep][:, measured])
        for arm, prediction in predictions.items():
            pred = prediction[keep].cpu().numpy()[:, measured]
            live = np.ptp(truth, axis=0) > 0
            loss = float(np.square(pred - truth).mean())
            progress(STAGES[3], name, arm, "scored", device, args.started, loss=loss)
            rows.append(dict(slide=name, donor=args.donors[name], arm=arm, cells=int(keep.sum()),
                             measured_genes=int(measured.sum()), Log_MSE=loss, **receipt,
                             Gene_PCC=float(metrics.corr(pred, truth)[live].mean()) if live.any() else None,
                             mask_coverage_min=float(support.min()), **(audit if arm == CELL_ARMS[2] else {}),
                             **(cell_metrics(pred, truth, xy[keep]) if cell_metrics else {})))
    controls = [row for row in rows if row["arm"] == CELL_ARMS[2]]
    return rows, {"source": source, "donor": args.donors[source], "source_counts": summary_counts(y[known]),
                  "mask_provenance": masks,
                  "minimum_rewire_fraction": min(row["rewire_changed_fraction"] for row in controls),
                  "minimum_delta_exposure_rms": min(row["delta_exposure_rms"] for row in controls),
                  "excluded_technical_replicates": [s for s in XENIUM[1:] if s not in queries]}


def smoke_spots(args, genes, descriptors, rng):
    from scipy import sparse

    base = args.work_root / "dualfm_multiscale"
    cohorts = {"STNet": [f"STfixture{i}" for i in range(5)], "P08": ["P08_Vis"],
               "HER2ST": ["A1"], "Meylan": ["INT1"]}
    save_json(args.work_root / "spot_inventory.json", cohorts)
    save_json(args.work_root / "spot_panel.json", genes[:20])
    np.savez(args.work_root / "atlas.npz", genes=genes, descriptors=descriptors)
    grid = np.indices((4, 4)).reshape(2, -1).T
    for index, (cohort, names) in enumerate(cohorts.items()):
        for j, name in enumerate(names):
            patient = f"{cohort}_patient{j}"
            xy = grid[:, ::-1].astype(float) * 100
            ids = np.asarray([f"{name}_{k}" for k in range(len(xy))])
            u, v = (grid - 1.5).T
            latent = np.column_stack((np.sin(u + index), np.cos(v + .1 * j), u * v / 2))
            rates = np.exp((.55 * latent @ descriptors.T).clip(-2, 2))
            counts = rng.poisson(3 * rates * (1 + .15 * index))
            selected = np.arange(len(genes) if cohort in ("STNet", "P08") else len(genes) - 64)
            counts = counts[:, selected]
            assay = base / "assays" / cohort / name
            assay.mkdir(parents=True)
            np.savez(assay / "meta.npz", ids=ids, genes=np.asarray(genes)[selected], depth=counts.sum(1))
            sparse.save_npz(assay / "counts.npz", sparse.csr_matrix(counts), compressed=False)
            optics = base / "features" / cohort / name
            optics.mkdir(parents=True)
            np.save(optics / "ids.npy", ids, allow_pickle=False)
            np.save(optics / "xy.npy", xy, allow_pickle=False)
            for model in ("midnight", "phikon"):
                x = latent[:, None, None, None] + rng.normal(0, .1, (len(xy), 3, 2, 18, 3))
                np.save(optics / f"{model}.npy", x.astype(np.float16), allow_pickle=False)
            save_json(optics / "receipt.json", dict(cohort=cohort, slide=name, patient=patient, mpp=1.,
                                                   spots=len(ids), fov_um=[112, 336, 560]))
            geometry = {"STNet": base / "alignment" / f"{name}.npz",
                        "HER2ST": base / "her2st" / name / "geometry.npz"}.get(cohort)
            if geometry is not None:
                geometry.parent.mkdir(parents=True, exist_ok=True)
                np.savez(geometry, ids=ids, xy=xy, grid=grid, patient=patient, count="spots.tsv")


def smoke_highres(args, genes, rng, v2):
    import pandas as pd
    from virtualst.server.geometry_warp import GEOMETRY_VERSION, patch_transforms

    cache = args.work_root / "job3/highres"
    args.cell_mask_dir.mkdir(parents=True)
    args.boundary_dir.mkdir(parents=True)
    truth = args.work_root / "truth"
    truth.mkdir(parents=True)
    inventory = {"server_feature_root": str(cache), "status": "complete", "slides": {}}
    p1_genes = np.asarray(genes[:12])
    for index, name in enumerate((*HD, *XENIUM)):
        if name in XENIUM:
            width, pitch, side = 55., 55, 2
        else:
            width, pitch, side = 16., 16, 16 if name == HD[0] else 4
        folder = cache / name
        folder.mkdir(parents=True)
        grid = np.indices((side, side)).reshape(2, -1).T
        xy = grid[:, ::-1] * width
        if name in XENIUM:
            xy = xy + width / 2
        affine = patch_transforms(xy, np.eye(2) * width)
        tokens = {}
        # Signed neighbor cues and an oriented within-tile gradient.
        latent = np.sin(grid[:, 1] / 2 + index / 3) - .3 * np.cos(grid[:, 0] / 2)
        for model, size, cls in (("midnight", 16, 1536), ("phikon", 14, 1024)):
            key = f"{model}_tokens"
            shape = (len(grid), size, size, 64)
            tokens[key] = list(shape)
            data = np.lib.format.open_memmap(folder / f"{key}.npy", mode="w+", dtype="float16", shape=shape)
            data[:] = 0
            row, col = np.indices((size, size), dtype=float) / size
            data[..., 0] = latent[:, None, None] + .7 * col
            data[..., 1] = row - col
            data[..., 2] = np.sin(latent[:, None, None] + 3 * row)
            data[..., 3] = np.cos(4 * col + 2 * row + index / 2)
            data.flush()
            del data
            tokens[f"{model}_cls"] = [len(grid), cls]
            values = np.zeros((len(grid), cls), dtype=np.float16)
            values[:, :2] = np.column_stack((latent, latent ** 2))
            np.save(folder / f"{model}_cls.npy", values, allow_pickle=False)
        for key, array in (("grid", grid), ("xy", xy), ("patch_to_he", affine)):
            np.save(folder / f"{key}.npy", array, allow_pickle=False)
        record = dict(name=name, spots=len(grid), geometry=GEOMETRY_VERSION, feature_dtype="float16",
                      footprint_um=width, native_input_bin_um=pitch, shapes=tokens, token_sketch_seed=2026,
                      revisions={"midnight": "fixture", "phikon": "fixture"},
                      parent_colrow_to_he=np.diag((width, width, 1.)).tolist())
        if name in XENIUM:
            record.update(origin_xy_um=[0., 0.], xenium_pixel_um=1., he_to_xenium_px=np.eye(3).tolist())
            # Six rows and columns of cells per tile. Nucleus and outer masks
            # use ordered vertices in the registered optical coordinates.
            coords = np.indices((6, 6)).reshape(2, -1).T[:, ::-1] * 8. + 7.
            cells = ((grid[:, None, ::-1] * width) + coords).reshape(-1, 2)
            cells += rng.normal(0., .24, cells.shape)
            ids = np.asarray([f"cell{n:05d}" for n in range(len(cells))])
            tile = np.repeat(np.arange(len(grid)), len(coords))
            local = np.floor((cells - grid[tile, ::-1] * width) / width * 4).astype(int)
            child = local[:, 1] * 4 + local[:, 0]
            centers = args.cell_mask_dir / name
            centers.mkdir()
            pd.DataFrame(dict(cell_id=ids, x_centroid=cells[:, 0],
                              y_centroid=cells[:, 1])).to_parquet(centers / "cells.parquet")
            for file, r in (("nucleus_boundaries.parquet", 1.4), ("cell_boundaries.parquet", 2.8)):
                vertices = (cells[:, None] + r * np.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1]])).reshape(-1, 2)
                pd.DataFrame(dict(cell_id=np.repeat(ids, 4), vertex_x=vertices[:, 0],
                                  vertex_y=vertices[:, 1])).to_parquet(centers / file)
            values = np.sin(cells[:, 0] / 17) + .3 * np.cos(cells[:, 1] / 12)
        else:
            tile, child, values = np.arange(len(grid)), np.zeros(len(grid), dtype=np.int64), latent
        rates = np.exp(values[:, None] * np.linspace(-1.2, 1.2, len(p1_genes)))
        counts = rng.poisson(3 * rates)
        np.savez(truth / f"{name}.npz", genes=p1_genes, tile=tile, child=child, counts=counts)
        if name in XENIUM:
            v2.write_tenx(truth / f"{name}.cells.h5", ids, p1_genes.tolist(), counts)
        if name in MARKERS:
            divider = 40. if name in XENIUM else 30.
            save_json(args.boundary_dir / f"{name}.geojson",
                      {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                        "geometry": {"type": "Polygon", "coordinates": [[[-200., -200.], [divider, -200.],
                                       [divider, 200.], [-200., 200.], [-200., -200.]]]}}]})
        inventory["slides"][name] = record
    save_json(cache / "inventory.json", inventory)


def make_smoke(args, v2):
    seed = np.random.default_rng(args.seed)
    genes = [f"ENSG{i:011d}" for i in range(640)]
    smoke_spots(args, genes, seed.normal(0, .85, (len(genes), 3)).astype(np.float32), seed)
    smoke_highres(args, genes, seed, v2)
    args.donors = {slide: f"donor_{slide}" for slide in (*HD, *XENIUM)}
    args.donors["oliveira_p2"] = args.donors["visium_hd_crc"]
    args.donors["xenium_breast_rep2"] = args.donors["xenium_breast_rep1"]
    args.marker_map = dict(zip(("EPCAM", "COL1A1", "IL7R", "CD3D"), genes))


def real_inputs(args, stages):
    need_native = set(stages) & {STAGES[0], STAGES[3]}
    if need_native:
        ledger = load_json(args.work_root / "job4/cohort_manifest.json")
        args.donors = {name: ledger["slides"][name]["donor"] for name in (*HD, *XENIUM)}
        crosswalk = load_json(args.work_root / "job4/symbol_to_ensembl.json")
        args.marker_map = {gene: crosswalk[gene] for markers in MARKERS.values() for gene in markers}
        if args.donors["oliveira_p1"] in {args.donors[n] for n in HD[1:]}:
            raise ValueError("An HD target is mapped to the source donor")
    if STAGES[3] in stages:
        required = (XENIUM[0], *(name for name in XENIUM[1:] if args.donors[name] != args.donors[XENIUM[0]]))
        for name in required:
            geometry, _ = cell_geometry_dir(args, name)
            for path in ("cells.parquet", "cell_boundaries.parquet"):
                if not (geometry / path).is_file():
                    raise FileNotFoundError(f"Missing cell mask input: {geometry / path}")


def optical_inventory(job, internal):
    path = internal / "optical_inventory.json"
    info = load_json(job["inventory"])
    fields = {"name", "geometry", "feature_dtype", "spots", "shapes", "footprint_um",
              "he_to_xenium_px", "xenium_pixel_um", "origin_xy_um", "parent_colrow_to_he",
              "revisions", "token_sketch_seed"}
    slides = {name: {key: value for key, value in item.items() if key in fields}
              for name, item in info["slides"].items()}
    save_json(path, {"slides": slides, "server_feature_root": job["cache"]})
    return str(path)


def prediction_inputs(plan, plan_path):
    paths = {plan_path.resolve()}
    for job in plan["jobs"]:
        paths.add(Path(job["checkpoint"]).resolve())
        if job["kind"] == STAGES[0]:
            paths.add(Path(job["inventory"]).resolve())
            names = ("grid", "xy", "patch_to_he", "midnight_cls", "midnight_tokens",
                     "phikon_cls", "phikon_tokens")
            paths.update((Path(job["cache"]) / slide / f"{name}.npy").resolve()
                         for name in names for slide in job["queries"])
        else:
            paths.update((Path(s["optical"]) / f"{name}.npy").resolve()
                         for name in ("xy", "midnight", "phikon") for s in job["queries"])
    return paths


def prediction_audit(plan_path, inputs, stages, fit_score_pid, predict, *, write_root=None):
    import h5py

    plan_path = plan_path.resolve()
    if plan_path.suffix.lower() != ".json":
        raise ValueError("Expected an optical prediction plan in JSON")
    internal = plan_path.parent
    write_root = write_root or internal
    opened, blocked = set(), []
    sensitive = {".h5", ".h5ad", ".hdf5", ".loom", ".rds", ".mtx", ".parquet", ".npz", ".tsv",
                 ".pkl", ".pickle"}
    data_suffix = sensitive | {".npy", ".pt", ".csv", ".gz", ".zarr"}

    def forbidden(path):
        blocked.append(str(path))
        save_json(internal / "blocked_predict_access.json", {"blocked_attempts": blocked})
        raise PermissionError(f"Predict attempted to open a non-optical data file: {path}")

    def reject_hdf5(file, *args, **kwargs):
        return forbidden(file)

    def hook(event, values):
        if event != "open" or not isinstance(values[0], (str, bytes, Path)):
            return
        import os

        path = Path(os.fsdecode(values[0])).resolve()
        if path.suffix.lower() in sensitive:
            forbidden(path)
        if path in inputs:
            opened.add(path)
            return
        mode = values[1]
        flags = values[2] if len(values) > 2 and isinstance(values[2], int) else 0
        writing = (bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
                   or bool(mode and any(key in mode for key in "wax+")))
        if writing and (path.is_relative_to(internal) or path.is_relative_to(write_root)) and path.suffix not in sensitive:
            return
        if path.suffix.lower() in data_suffix or (
            path.suffix.lower() == ".json" and path.is_relative_to(ROOT)
            and any(ancestor in path.parts for ancestor in ("data", "work", "results"))
        ):
            forbidden(path)

    h5py.File = reject_hdf5
    sys.addaudithook(hook)
    predict()
    import os

    save_json(internal / "prediction_audit.json",
              {"predict_pid": os.getpid(), "fit_score_pid": fit_score_pid,
               "stages": sorted(stages),
               "rna_files_opened_in_predict": 0, "blocked_attempts": blocked,
               "optical_files_opened": sum(path.suffix == ".npy" for path in opened),
               "optical_files": sorted(str(path) for path in opened if path.suffix == ".npy"),
               "audit_boundary": "Python file-open allowlist and explicit h5py.File denial"})


def predict_only(plan_path, device):
    plan_path = plan_path.resolve()
    plan = load_json(plan_path)
    internal = plan_path.parent

    def predict():
        for job in plan["jobs"]:
            if job["kind"] == STAGES[0]:
                predict_p1(job, device, internal)
            else:
                predict_e3(job, device, internal, plan["seed"])
            if device.type == "cuda":
                torch.cuda.empty_cache()

    prediction_audit(plan_path, prediction_inputs(plan, plan_path),
                     {job["kind"] for job in plan["jobs"]}, plan["fit_score_pid"], predict)


def run_predictions(args, jobs, device, internal):
    import os

    recipes = []
    for original in jobs:
        fields = ("kind", "checkpoint", "panel", "queries")
        if original["kind"] == STAGES[0]:
            job = {key: original[key] for key in (*fields, "family", "cache", "preload_ram", "smoke")}
            job["inventory"] = optical_inventory(original, internal)
        else:
            job = {key: original[key] for key in (*fields, "anchors", "smoke")}
        recipes.append(job)
    plan_path = internal / "predict_plan.json"
    save_json(plan_path, {"jobs": recipes, "fit_score_pid": os.getpid(), "seed": args.seed})
    # Even ordinary runs use the isolated optical worker; the flag additionally
    # publishes the access log as a durable result.
    command = [sys.executable, "-B", str(Path(__file__).resolve()),
               "--predict-only", str(plan_path), "--device", device.type]
    subprocess.run(command, check=True)
    audit = load_json(internal / "prediction_audit.json")
    if audit["predict_pid"] == os.getpid() or audit["rna_files_opened_in_predict"] or audit["blocked_attempts"]:
        raise AssertionError("Predict worker did not satisfy the isolated optical input contract")
    return audit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--two-process-audit", action="store_true")
    parser.add_argument("--work-root", type=Path, default=ROOT / "work/tmp")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--spot-reference", type=Path,
                        default=ROOT / "results/paradigm_v2_4_server/spot_pareto.json",
                        help="Frozen v2.4 DualFM ridge selection, matched by panel and donor IDs")
    parser.add_argument("--boundary-dir", type=Path, help="Prespecified pathology GeoJSONs in registered um")
    parser.add_argument("--cell-mask-dir", type=Path, help="Registered H&E centroids and nuclear/outer polygons")
    parser.add_argument("--preload-ram", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep the active FP16 token slide in host RAM (default for measured runs)")
    parser.add_argument("--max-cells", type=int, help="Maximum ROI cells per section (8000 measured, 200 smoke)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--predict-only", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.preload_ram is None:
        args.preload_ram = not args.smoke_synthetic
    if args.max_cells is None:
        args.max_cells = 200 if args.smoke_synthetic else 8000
    if args.max_cells < 24:
        parser.error("--max-cells must be at least 24")
    if args.output_dir is None:
        suffix = "paradigm_v3_smoke" if args.smoke_synthetic else "paradigm_v3_server"
        args.output_dir = ROOT / "results" / suffix
    args.output_dir = args.output_dir.resolve()
    args.work_root = args.work_root.resolve()
    return args


def donor_macro(rows):
    """Average sections within donor, preserving independent arm/protocol groups."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("block", "all") != "all" or row.get("relationship", "held_donor") != "held_donor":
            continue
        keys = tuple((key, row[key]) for key in ("arm", "cohort", "regime", "backbone", "query_size")
                     if key in row)
        groups[keys][row["donor"]].append(row)
    result = []
    omitted = {"query_size", "parents", "measured_genes", "cells", "rows_scored", "informative_tables"}
    for keys, donors in groups.items():
        fields = set.intersection(*(set(row) for group in donors.values() for row in group)) - omitted
        entry = dict(**dict(keys), donors=len(donors))
        for field in sorted(fields):
            values = [[row[field] for row in group if type(row[field]) in (float, int)]
                      for group in donors.values()]
            values = [float(np.mean(item)) for item in values if item]
            if values:
                entry[field] = float(np.mean(values))
        result.append(entry)
    return result


def report(args, summary):
    detail = ["# Paradigm v3.0 MOSAIC", "", f"Evidence mode **{summary['evidence_mode']}**",
              f"Device **{summary['device']}**", f"Elapsed **{summary['elapsed_seconds']:.2f} seconds**", "",
              "## Assumptions & Choices", "", "| Choice | Setting |", "| --- | --- |"]
    detail += [f"| {key} | {value} |" for key, value in summary["assumptions"].items()]
    detail.extend(("", "## Stage results", ""))
    for stage, data in summary["stages"].items():
        detail.extend((f"### {stage}", "", f"Scored rows **{data['rows']}**.",
                       f"[Stage CSV](tables/table_v3_{TABLES[stage]}.csv)", ""))
    if STAGES[1] in summary["stages"]:
        e3 = summary["stages"][STAGES[1]]
        detail.extend((f"E3 insertion equality **{e3['insertion_torch_equal']}**, "
                       f"maximum absolute delta **{e3['insertion_delta_max']:.3g}**.", ""))
    if STAGES[2] in summary["stages"]:
        p08 = summary["stages"][STAGES[2]]["p08_max_abs_delta_bias_mse"]
        detail.extend((f"P08 maximum full-support absolute bias MSE delta **{p08:.3g}**.", ""))
    if STAGES[3] in summary["stages"]:
        cell = summary["stages"][STAGES[3]]
        detail.extend((f"Minimum cell rewire fraction **{cell['minimum_rewire_fraction']:.6g}**.",
                       f"Minimum relative exposure change **{cell['minimum_delta_exposure_rms']:.6g}**.", ""))
        detail.extend(f"- {slide} uses `{record['cell_mask_source']}` with "
                      f"`nuclear_mask_source` set to `{record['nuclear_mask_source']}`."
                      for slide, record in cell["mask_provenance"].items())
        detail.append("")
    if "prediction_audit" in summary:
        detail.extend(("Prediction used a separate optical worker. RNA files opened **0**.", ""))
    if STAGES[0] in summary["stages"]:
        p1 = summary["stages"][STAGES[0]]
        detail.extend(f"- {slide} boundary status is `{status}`."
                      for slide, status in p1["boundary_status"].items())
        detail.append("")
        detail.extend((f"Pathology boundary profile rows **{p1['boundary_rows']}**.",
                       f"Technical replicate diagnostics **{', '.join(p1['descriptive_technical_replicates']) or 'none'}**.",
                       ""))
    (args.output_dir / "REPORT.md").write_text("\n".join(detail), encoding="utf-8")


def run(args, stages, internal, device, started):
    args.started = started
    v2 = repository_v2()
    if args.smoke_synthetic:
        args.work_root = internal / "fixtures"
        args.boundary_dir = args.work_root / "pathology_boundaries"
        args.cell_mask_dir = args.work_root / "he_cell_masks"
        make_smoke(args, v2)
    else:
        args.boundary_dir = args.boundary_dir or args.work_root / "job3/pathology_boundaries"
        args.cell_mask_dir = args.cell_mask_dir or args.work_root / "job3/he_cell_masks"
        real_inputs(args, stages)
    args.inventory = args.work_root / "job3/highres/inventory.json"
    state = spot_input(args, v2) if set(stages) & {STAGES[1], STAGES[2]} else None
    bands, details, jobs = [], {}, []
    for stage in stages:
        if stage == STAGES[0]:
            jobs.extend(fit_p1(args, v2, device, internal))
        if stage == STAGES[1]:
            jobs.append(fit_e3(args, state, v2, device, internal))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    options = {}
    if jobs:
        audit = run_predictions(args, jobs, device, internal)
        options["prediction_audit"] = dict(rna_files_opened_in_predict=audit["rna_files_opened_in_predict"],
                                          predict_pid=audit["predict_pid"])
        if args.two_process_audit:
            save_json(args.output_dir / "zero_rna_leakage_audit.json", audit)
    for stage in stages:
        progress(stage, "all", "all", "scoring", device, started)
        if stage == STAGES[0]:
            rows, octave, diagnostics = score_p1(args, [job for job in jobs if job["kind"] == stage],
                                                  internal, v2, device)
            bands.extend(octave)
        elif stage == STAGES[1]:
            job = next(job for job in jobs if job["kind"] == stage)
            rows, diagnostics = score_e3(args, state, v2, job, internal)
        elif stage == STAGES[2]:
            rows, octave, diagnostics = spot_stage(args, v2, state, device)
            bands.extend(octave)
        else:
            rows, diagnostics = cell_stage(args, v2, device)
        details[stage] = {"rows": len(rows), "donor_macro": donor_macro(rows), **diagnostics}
        write_csv(args.output_dir / "tables" / f"table_v3_{TABLES[stage]}.csv", rows)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if bands:
        write_csv(args.output_dir / "tables/table_v3_octave_bands.csv", bands)
        write_csv(args.output_dir / "fig_exports/octave_frequency_curves.csv", bands)
    summary = {"status": "complete", "evidence_mode": "synthetic_contract" if args.smoke_synthetic else "measured",
               "device": str(device), "seed": args.seed, "elapsed_seconds": time.perf_counter() - started,
               "assumptions": {**ASSUMPTIONS, "Run seed": args.seed, "Cell ROI limit": args.max_cells,
                               "Active slide RAM preload": args.preload_ram},
               "stages": details, **options}
    save_json(args.output_dir / "summary.json", summary)
    report(args, summary)
    print(f"{summary['evidence_mode']} complete in {summary['elapsed_seconds']:.2f}s. {args.output_dir}", flush=True)


def main(argv=None):
    started = time.perf_counter()
    args = parse_args(argv)
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if cuda and args.device != "cpu" else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 2
    torch.set_num_threads(1 if args.smoke_synthetic or args.predict_only else min(torch.get_num_threads(), 16))
    torch.manual_seed(args.seed)
    if args.predict_only:
        predict_only(args.predict_only, device)
        return
    stages = STAGES if args.stage == "all" else (args.stage,)
    args.work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paradigm-v3-", dir=args.work_root) as tmp:
        run(args, stages, Path(tmp), device, started)


if __name__ == "__main__":
    main()
