"""Wave 2: native HD8 super-resolution, pre-masked open E3, and marker ROIs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import pyarrow  # Must precede torch on Windows.
import h5py
import numpy as np
from scipy import sparse
from scipy.special import gammaln
from scipy.stats import wilcoxon
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("virtualst_wave1", Path(__file__).with_name(
    "33_server_paradigm_v3.py"))
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)

from virtualst.data.dualfm_highres import read_hd
from virtualst.eval import v4_metrics as metrics
from virtualst.models.conditional_gene_router import ConditionalGeneRouter, ObservableSubspace
from virtualst.models.conservative_spatial_field import (
    ConservativeSpatialField, NativeTokenPyramid, PixNetStyleDenseHead,
)
from virtualst.models.physical_bands import OctaveScaleEvaluator
from virtualst.paradigm.observation_and_geometry import UnifiedObservationLoss

STAGES = ("native_8um_superres", "highres_open_e3", "fig_roi_exports")
P1_ARMS = ("Uniform_Split", "TileMeanSD_Summary", "UnbalancedDirectSoftmax",
           "PixNetStyleDenseHead", "Paradigm_v3_NoHalo", "Paradigm_v3_Full")
ROI_ARMS = (P1_ARMS[0], *P1_ARMS[2:])
E3_ARMS = (*wave.E3_ARMS[:-1], "Paradigm_v3_CalibratedRouter")
REGIME = {"coarse": "Regime_A", "fine": "Regime_B", "xenium": "Xenium"}
HD_MARKERS = ("EPCAM", "CEACAM5", "COL1A1", "SPP1")
XENIUM_MARKERS = ("EPCAM", "IL7R", "CD3D", "KRT7")
BANDS = (8., 16., 32., 64., 128., 256.)
E3_TAU = (.05, .1, .2, .35, .5, .75, 1.)
ASSUMPTIONS = {
    "Regime A": "Pool native HD8 source rows directly into 64 um labels. Learn the allocation of "
                "16 such labels inside 256 um optical windows. The model is evaluated on smaller "
                "physical apertures inside a 64 um target root.",
    "Regime B": "Pool source HD8 rows directly into 16 um labels inside 64 um roots. Evaluate "
                "native HD8 without any source HD8 count supervision in either regime.",
    "Optical apertures": "Pool all 8x8 Midnight and 7x7 Phikon post-convolution tokens in each "
                         "HD quadrant before physical context. Integrate the 4x4 dense PixNet "
                         "positive intensities to 2x2 after its readout. Xenium uses 4x4 subtiles.",
    "Source split and fit": "Use the Wave 1 outer 20% spatial block split within each sole source "
                            "donor. AdamW uses 12 epochs, .003 to .0003 cosine LR, .01 decay. "
                            "Fit raw count multinomial losses with a separate pooled-anchor "
                            "morphology budget term. Select full-model tau on source spatial validation. "
                            "Model RNG seeds are derived from the run seed and model identity.",
    "Gene panel": "Stage 1 uses up to 32 inner-training anchor IDs ranked by independent atlas "
                  "variation. No source-count panel selection. ROI fits reuse the same recipe "
                  "with the four prespecified markers, in separate models after E3.",
    "Root mass": "Ridge penalty .1 on source log1p counts using optical token mean/SD. E3 "
                 "transfers the root coefficient vectors to held genes by descriptor ridge. "
                 "All arms multiply their shares by the same H&E-only mass.",
    "E3 masking": "Hash order over the source feature header intersected with an independent "
                  "atlas, before opening any count values. HD reserves 400 IDs, scores the "
                  "50/150/300 held prefixes and audits 100/250/500 total-gene queries. Xenium "
                  "reserves remaining eligible IDs after at most 100 anchors and scores all "
                  "measured held IDs. Exclude 20% of anchors from the optical and inner router fits.",
    "E3 routing": "Use the top 16 source fit-only centered optical directions. Fit exact "
                  "fixed-margin odds with .05 AdamW decay and .01 mean squared contrast. "
                  "Keep the optical backbone and shared budget frozen. Tau is contrast "
                  "shrinkage in log b + tau*c. Minimize pseudo-unseen Conditional_NLL with "
                  "Within_PCC maximized on ties. Refit the router on seen spatial training rows "
                  "with all anchors after freezing tau.",
    "E3 controls": "Match descriptors across arms. Shuffle within independent atlas abundance "
                   "and variance strata. Ridge uses the same frozen h_a. Alpha v2.4 uses Wave 1's "
                   "alpha head with native token mean/SD inputs.",
    "Scoring": "Use UMI counts and within-parent fractions. Octave bands use log1p predicted and "
               "observed aperture mass on the exact adjacent 8 um graph. Score fixed-margin tables on a "
               "seeded common set of adjacent siblings and distinct genes. Wilcoxon compares Full "
               "against each control across occupied 4x4 blocks of 64 um roots. Report the CRC/P2 "
               "alias and breast technical replicate under their recorded donor IDs.",
    "ROI selection": "Use fixed physical windows, ranked by mean marker log1p(count) variance "
                     "on observed native support with at least 50% coverage. Use one ROI per "
                     "width and slide. Signed gradients are right/down per um on the upper "
                     "quartile of absolute ground-truth gradients by marker.",
    "Runtime": "Wave 1 slide-local FP16 RAM preload, VRAM residency when it fits, eight windows "
               "per batch on a large GPU, BF16 autocast for optical convolutions, FP64 projection "
               "and scoring. Smoke uses compact synthetic cohorts and reduced fit steps.",
}


@dataclass
class GeneRoles:
    seen: tuple
    held: tuple
    pseudo: tuple
    descriptors: torch.Tensor
    strata_values: np.ndarray
    reference: dict

    @property
    def bank(self):
        return self.seen + self.held

    @property
    def train(self):
        return tuple(g for g in self.seen if g not in self.pseudo)

    def receipt(self, panel):
        return dict(seen=self.seen, held=self.held, pseudo_unseen=self.pseudo,
                    basis_training_genes=panel, reference=self.reference)


def salted_order(ids, seed, salt):
    return sorted(ids, key=lambda gene: hashlib.sha256(f"{salt}:{seed}:{gene}".encode()).digest())


def seed_model(seed, *label):
    key = f"{seed}:" + ":".join(label)
    torch.manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))


def paths(args, name, *, native8=False):
    info = args.records[name]
    if name in wave.XENIUM:
        directory = (args.data_root / args.catalog["xenium"][name]
                     if not args.smoke_synthetic else Path(info["fixture_dir"]))
        return directory / "cell_feature_matrix.h5", directory / "cells.parquet", 55
    if name == "visium_hd_crc" and native8:
        if args.smoke_synthetic:
            return Path(info["fixture_native_matrix"]), Path(info["fixture_native_positions"]), 8
        bins = args.data_root / args.catalog["native_crc"] / "binned_outputs/square_008um"
        return bins / "filtered_feature_bc_matrix.h5", bins / "spatial/tissue_positions.parquet", 8
    matrix, positions = (Path(info[key]) if args.smoke_synthetic else
                         args.v2.data_path(args, info[key]) for key in ("matrix", "positions"))
    pitch = info["native_input_bin_um"]
    if native8 and pitch != 8:
        raise ValueError(f"{name}: native 8 um counts required, inventory has {pitch} um")
    return matrix, positions, pitch


def feature_ids(matrix, crosswalk):
    with h5py.File(matrix) as file:
        fields = file["matrix/features"]
        ids, names, assay = (fields[key].asstr()[:] for key in ("id", "name", "feature_type"))
    genes = np.asarray([g.split(".")[0] if g.startswith("ENSG") else crosswalk.get(n, "")
                        for g, n in zip(ids, names)])
    genes[assay != "Gene Expression"] = ""
    measured = genes[genes != ""]
    if len(set(measured)) != len(measured):
        raise ValueError(f"{matrix}: duplicate stable feature IDs")
    return genes


def plan_genes(args, source, device):
    """Read feature labels and independent atlas only. No source count values."""
    assay_ids = set(feature_ids(paths(args, source)[0], args.crosswalk))
    xenium = source in wave.XENIUM
    if args.smoke_synthetic:
        genes, desc = args.fixture_genes, args.fixture_descriptors
        variability = np.column_stack((desc[:, 0], np.abs(desc[:, 1]) + .1))
        reference = {"source": "independent synthetic descriptor fixture"}
    else:
        name = "atlas_wu2021.h5ad" if xenium else "atlas_crc.h5ad"
        atlas = args.v2.atlas_pseudobulk(args.work_root / "job4" / name,
                                       args.ledger, set(args.donors.values()))
        genes, profiles, reference = atlas
        desc, _ = args.v2.atlas_programs([atlas], genes, args.seed, torch.device("cpu"))
        variability = np.column_stack((profiles.mean(0), profiles.var(0)))
    lookup = {gene: i for i, gene in enumerate(genes)}
    eligible = set(lookup) & assay_ids
    order = salted_order(eligible, args.seed, "frontier-held-v1")
    hold = max(2, len(order) - 100, len(order) // 4) if xenium else 400
    held, seen = tuple(order[:hold]), tuple(order[hold:hold + 100])
    if len(seen) < 10 or len(held) < 2:
        raise ValueError(f"{source}: insufficient atlas-linked stable IDs for the prespecified E3 mask")
    pseudo = tuple(salted_order(seen, args.seed, "frontier-inner-v1")[:round(.2 * len(seen))])
    index = [lookup[g] for g in seen + held]
    return GeneRoles(seen, held, pseudo, torch.as_tensor(desc[index], device=device, dtype=torch.float32),
                     variability[index], reference)


def stage1_panel(roles):
    variation = dict(zip(roles.bank, roles.strata_values[:, 1]))
    return tuple(sorted(roles.train, key=lambda g: (-variation[g], g))[:32])


@dataclass
class AssayRows:
    matrix: Path
    genes: np.ndarray
    tile: np.ndarray
    subtile: np.ndarray
    pitch: int


def open_assay(args, name, optics, *, native8=False):
    matrix, positions, pitch = paths(args, name, native8=native8)
    if name in wave.XENIUM:
        import pandas as pd

        with h5py.File(matrix) as file:
            ids = file["matrix/barcodes"].asstr()[:]
        cells = pd.read_parquet(positions, columns=["cell_id", "x_centroid", "y_centroid"])
        cells["cell_id"] = cells.cell_id.astype(str)
        xy = cells.set_index("cell_id", verify_integrity=True).loc[ids].to_numpy(dtype=np.float64)
        unit = (xy - np.array(args.records[name]["origin_xy_um"])) / 55.
        xy_grid = np.floor(unit).astype(np.int64)
        native = np.floor((unit - xy_grid) * 4).astype(np.int64)
        grid, subtile = xy_grid[:, ::-1], native[:, 1] * 4 + native[:, 0]
    else:
        native, _ = read_hd(matrix, positions, pitch=pitch)
        factor = 16 // pitch
        grid, offsets = np.divmod(native, factor)
        subtile = offsets[:, 0] * factor + offsets[:, 1]
    grid = grid - optics.origin
    good = ((grid >= 0) & (grid < optics.grid.shape)).all(1)
    tile = np.full(len(grid), -1, dtype=np.int64)
    tile[good] = optics.grid[tuple(grid[good].T)]
    return AssayRows(matrix, feature_ids(matrix, args.crosswalk), tile, subtile, pitch)


def read_selected_counts(raw, destination, panel, n_output, *, held=()):
    """Read HDF5 data points only after indexing assay rows and allowed genes."""
    if set(panel).intersection(held):
        raise ValueError("A frozen E3 held gene reached the source count reader")
    columns = {g: i for i, g in enumerate(panel)}
    column_lookup = np.array([columns.get(g, -1) for g in raw.genes])
    counts = np.zeros((n_output, len(panel)), dtype=np.int64)
    with h5py.File(raw.matrix) as file:
        mat = file["matrix"]
        data = mat["data"]
        ptr = mat["indptr"][:]
        if len(ptr) != len(destination) + 1:
            raise ValueError(f"{raw.matrix}: barcode/count row mismatch")
        for block in wave.slices(len(destination), 4096):
            dest = destination[block]
            if not (dest >= 0).any():
                continue
            bounds = ptr[block.start:block.stop + 1]
            span = slice(int(bounds[0]), int(bounds[-1]))
            row = np.repeat(dest, np.diff(bounds))
            col = column_lookup[mat["indices"][span]]
            selected = np.flatnonzero((row >= 0) & (col >= 0))
            if not len(selected):
                continue
            coords = (selected + span.start).astype(np.uint64).reshape(-1, 1)
            output = np.empty(len(coords), dtype=data.dtype)
            source, target = data.id.get_space(), h5py.h5s.create_simple(output.shape)
            try:
                source.select_elements(coords)
                data.id.read(target, source, output)
            finally:
                source.close()
                target.close()
            if (output < 0).any() or not np.equal(output, output.astype(np.int64)).all():
                raise ValueError(f"{raw.matrix}: expected nonnegative integer counts")
            np.add.at(counts, (row[selected], col[selected]), output)
    return counts, np.isin(panel, raw.genes)


def assay_counts(raw, store, layout, mode, panel, *, native8=False, held=()):
    """Use only the measured aperture labels permitted by the training regime."""
    n = len(layout)
    valid = raw.tile >= 0
    destination = np.full(len(raw.tile), -1, dtype=np.int64)
    mapping = np.full(len(store.grid), -1, dtype=np.int64)
    if mode == "xenium":
        mapping[layout[:, 0]] = 16 * np.arange(n)
        destination[valid] = mapping[raw.tile[valid]]
        keep = destination >= 0
        destination[keep] += raw.subtile[keep]
        shape = (n, 16)
    else:
        cube = wave.child_groups(layout, mode)
        if native8:
            if raw.pitch != 8 or mode != "fine":
                raise ValueError("HD8 scoring requires native 8 um rows inside 16 um cached tiles")
            mapping[cube[..., 0]] = np.arange(n * 16).reshape(n, 16) * 4
        else:
            mapping[cube] = np.arange(n * 16).reshape(n, 16, 1)
        destination[valid] = mapping[raw.tile[valid]]
        keep = destination >= 0
        if native8:
            destination[keep] += raw.subtile[keep]
        shape = (n, 16, 4) if native8 else (n, 16)
    counts, measured = read_selected_counts(raw, destination, panel, int(np.prod(shape)), held=held)
    support = np.bincount(destination[destination >= 0], minlength=int(np.prod(shape))).reshape(shape)
    if mode != "xenium":
        if (native8 and (support > 1).any()) or (not native8 and (support == 0).any()):
            raise ValueError(f"{raw.matrix}: duplicate or missing registered HD support for {mode}")
    return counts.reshape(*shape, len(panel)), measured, support


def load_optics(args, name, device, stage):
    preload = getattr(args, "preload_ram", not args.smoke_synthetic)
    wave.progress(stage, name, "all", "loading native tokens", device, args.started,
                  preload_ram=preload)
    store = wave.highres_store(args.job, name, preload_ram=preload)
    return wave.RegionOptics(store, device, stage_on_gpu=not args.smoke_synthetic)


def native_pool(features):
    """Fill the pyramid's 4x4 integration grid with the exact native quadrant means."""
    return F.avg_pool2d(features, kernel_size=features.shape[-1] // 2).repeat_interleave(
        2, dim=-2).repeat_interleave(2, dim=-1)


def pool_to_quadrants(value):
    return value.reshape(*value.shape[:-2], 2, 2, 2, 2, value.shape[-1]).mean(dim=(-4, -2)).flatten(-3, -2)


def optical_children(optics, windows, mode, encoder=None, *, direct=False):
    """Return [parent, measured sibling, constituent optical cell, feature]."""
    layout = np.concatenate(windows)
    tiles = wave.child_groups(layout, mode)
    device = optics.device
    if encoder is None:
        midnight, phikon = optics.gather(layout.ravel(), native=False)
        summary = []
        for value in (midnight, phikon):
            value = value.float()
            if direct:
                side = 4 if mode == "xenium" else 2
                pooled = F.adaptive_avg_pool2d(value.permute(0, 3, 1, 2), side)
                summary.append(pooled.flatten(2).transpose(1, 2))
            else:
                std, mean = torch.std_mean(value, dim=(1, 2), correction=0)
                summary.extend((mean[:, None], std[:, None]))
        h = torch.cat(summary, dim=-1)
        if not direct:
            h = h.expand(-1, 16 if mode == "xenium" else 4, -1)
        core_ids = layout.ravel()
    else:
        index, core = optics.pack(windows, int(encoder.use_halo))
        tissue = index >= 0
        packed = index[tissue]
        midnight, phikon, m_cls, p_cls = optics.gather(packed, native=True)
        batch = SimpleNamespace(midnight_spatial=midnight, phikon_spatial=phikon,
                                midnight_cls=m_cls, phikon_cls=p_cls, tissue_mask=tissue,
                                core_mask=core, parent_index_grid=index,
                                unit_to_um=optics.store.unit_to_um[packed])
        field = encoder.encode(batch)
        h, core_ids = field.h_a.float(), index[core]
    order = np.argsort(core_ids)
    if mode == "xenium":
        take = order[np.searchsorted(core_ids[order], layout[:, 0])]
        return h[take, :, None]
    take = order[np.searchsorted(core_ids[order], tiles)]
    return h[take].flatten(2, 3)


class AllocationHead(nn.Module):
    def __init__(self, arm, genes, mode, smoke, *, halo_mode="affine"):
        super().__init__()
        self.arm, self.mode = arm, mode
        self.backbone = None
        if arm in P1_ARMS[3:]:
            self.backbone = NativeTokenPyramid(token_width=2 if smoke else 48,
                                               cls_width=2 if smoke else 32,
                                               use_halo=arm == P1_ARMS[-1], halo_mode=halo_mode)
            width = self.backbone.out_dim
            if mode != "xenium" and arm != "PixNetStyleDenseHead":
                for branch in (self.backbone.midnight, self.backbone.phikon):
                    branch.register_forward_hook(self._quadrant_hook)
        else:
            width = 128 if arm == "UnbalancedDirectSoftmax" else 256
        if arm == "PixNetStyleDenseHead":
            self.pixnet = PixNetStyleDenseHead(self.backbone, genes)
        else:
            self.readout = nn.Linear(width, genes)
            if arm in P1_ARMS[-2:]:
                self.field = ConservativeSpatialField(width)

    @staticmethod
    def _quadrant_hook(_module, _inputs, output):
        return native_pool(output)

    def basis(self, optics, windows, mode):
        h = optical_children(optics, windows, mode, self.backbone,
                             direct=self.arm == "UnbalancedDirectSoftmax")
        if self.backbone is not None and mode != "xenium":
            shape = h.shape
            h = pool_to_quadrants(h.reshape(*shape[:2], -1, 16, shape[-1])).flatten(2, 3)
        return h

    def forward(self, optics, windows, mode):
        if self.arm == "PixNetStyleDenseHead":
            h = optical_children(optics, windows, mode, self.backbone)
            density = F.softplus(self.pixnet.head(h).double()).clamp_min(1e-30)
            if mode != "xenium":
                shape = density.shape
                density = pool_to_quadrants(density.reshape(*shape[:2], -1, 16, shape[-1])).flatten(2, 3)
            return density.log(), None
        h = self.basis(optics, windows, mode)
        contrast = self.readout(h).double()
        if not hasattr(self, "field"):
            return contrast, None
        budget = self.field.budget(h)
        return contrast + budget.detach()[..., None], budget


def source_layouts(optics, modes, smoke):
    store = optics.store
    layouts = {mode: wave.highres_groups(store, mode)[1] for mode in modes}
    if modes == ("xenium",) and smoke:
        rc = store.grid[layouts["xenium"][:, 0]]
        validation = {"xenium": rc[:, 1] >= np.median(rc[:, 1])}
    elif modes == ("fine",):
        # Fine-only ROI fits use the same 256 um source partition as Regime B.
        first = wave.highres_groups(store, "coarse")[1]
        validation = wave.source_validation(store, {"coarse": first, **layouts}, "coarse")
    else:
        validation = wave.source_validation(store, layouts, modes[0])
    return layouts, validation


def batches(args, optics, mode, layout):
    return wave.region_batches(optics.store, mode, layout, **wave.region_settings(
        mode, optics.device, args.smoke_synthetic))


def fit_allocation(args, optics, name, mode, layout, val, counts, panel, arms, stage,
                   *, head_factory=AllocationHead, calibrated=(P1_ARMS[-1],)):
    device = optics.device
    train_batches = list(batches(args, optics, mode, layout[~val]))
    validation_batches = list(batches(args, optics, mode, layout[val]))
    train = wave.tensor(counts[~val], device, torch.float32)
    validation = wave.tensor(counts[val], device)
    if not train.sum() or not validation.sum():
        raise ValueError(f"{name}/{mode}: empty source training or calibration counts")
    models, temperature = {}, {}
    epochs = 1 if args.smoke_synthetic else 12
    rng = np.random.default_rng(args.seed)
    for arm in arms:
        if arm == "Uniform_Split":
            continue
        seed_model(args.seed, name, mode, arm)
        model = head_factory(arm, len(panel), mode, args.smoke_synthetic).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01,
                                fused=device.type == "cuda")
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, max(1, epochs * len(train_batches) - 1), eta_min=.0003)
        for epoch in range(epochs):
            for batch_id in rng.permutation(len(train_batches)):
                rows, windows = train_batches[batch_id]
                y = train[rows]
                opt.zero_grad(set_to_none=True)
                with wave.allocation_precision(device):
                    z, budget = model(optics, windows, mode)
                log_share = z.float().logsumexp(dim=2).log_softmax(1)
                loss = -(y * log_share).sum() / y.sum().clamp_min(1)
                if budget is not None:
                    shared = budget.float().logsumexp(dim=2).log_softmax(1)
                    loss -= (y.sum(-1) * shared).sum() / y.sum().clamp_min(1)
                loss.backward()
                opt.step()
                schedule.step()
            wave.progress(stage, name, arm, f"epoch {epoch + 1}/{epochs}", device,
                          args.started, mode=mode, loss=float(loss.detach()), batches=len(train_batches))
        model.eval().requires_grad_(False)
        if hasattr(model, "field"):
            model.field.freeze_budget()
        if arm in calibrated:
            with torch.no_grad():
                candidates = wave.tensor(wave.P1_TEMPERATURES, device).reshape(-1, 1, 1, 1, 1)
                score = candidates.new_zeros(len(candidates))
                for rows, windows in validation_batches:
                    with wave.allocation_precision(device):
                        logits, _ = model(optics, windows, mode)
                    log_share = (logits[None] / candidates).logsumexp(3).log_softmax(2)
                    score -= (validation[rows] * log_share).sum((1, 2, 3))
                tau = wave.P1_TEMPERATURES[int(score.argmin())]
                temperature[arm] = tau
                wave.progress(stage, name, arm, "source calibrated", device, args.started,
                              mode=mode, tau=tau)
        models[arm] = model
    return models, temperature


@torch.no_grad()
def summary_features(args, optics, mode, layout):
    return wave.region_moments(optics, layout, mode, wave.region_settings(
        mode, optics.device, args.smoke_synthetic))


def root_fit(args, optics, layout, val, counts, mode):
    design = summary_features(args, optics, mode, layout[~val])
    if mode == "coarse":
        design = design.flatten(0, 1)
        counts = counts[~val].reshape(-1, counts.shape[-1])
    else:
        design = design.mean(1)
        counts = counts[~val].sum(1)
    return wave.ridge(design, wave.tensor(np.log1p(counts), optics.device), .1)


def mass_prediction(fit, design):
    return wave.ridge_predict(fit, design).clamp(0., 25.).expm1().clamp_min(1e-8)


def nested_allocation(logits, root):
    """Independent flat and two-step projections of one common FP64 log field."""
    parent, tiles, quadrants, genes = logits.shape
    maximum = logits.amax(dim=(1, 2), keepdim=True)
    weight = (logits - maximum).exp()
    weight16 = weight.sum(2)
    flat_weight = weight.reshape(parent, tiles * quadrants, genes)
    flat = (flat_weight * (root / flat_weight.sum(1))[:, None]).reshape_as(weight)
    mass16 = weight16 * (root / weight16.sum(1))[:, None]
    nested = mass16[:, :, None] * (weight / weight16[:, :, None].clamp_min(1e-300))
    error = float((nested - flat).abs().max())
    root_error = ((nested.sum((1, 2)) - root).abs() / root.clamp_min(1.)).max()
    level_error = ((nested.sum(2) - mass16).abs() / mass16.clamp_min(1.)).max()
    relative = float(torch.maximum(root_error, level_error))
    return nested, error, relative


@torch.no_grad()
def optical_predictions(args, optics, name, mode, layout, models, temperature, root, arms, stage):
    device = optics.device
    cells = 1 if mode == "xenium" else 4
    shape = (len(layout), 16, cells, root.size(1))
    for arm in arms:
        prediction = np.empty(shape, dtype=np.float64)
        error = relative = 0.
        tau = temperature.get(arm, 1.)
        for rows, windows in batches(args, optics, mode, layout):
            with wave.allocation_precision(device):
                z = (models[arm](optics, windows, mode)[0] / tau if arm in models else
                     root.new_zeros((len(rows), *shape[1:])))
            allocated, drift, mass_error = nested_allocation(z, root[rows])
            if not np.isfinite((drift, mass_error)).all():
                raise FloatingPointError(f"{name}/{arm}: nonfinite native allocation")
            prediction[rows] = allocated.cpu().numpy()
            error, relative = max(error, drift), max(relative, mass_error)
        if error > 1e-12 or relative > 1e-12:
            raise AssertionError(f"{name}/{arm}: multilevel drift {error:g}, root drift {relative:g}")
        wave.progress(stage, name, arm, "optical prediction", device, args.started,
                      tau=tau, conservation=error, parents=len(layout))
        yield arm, prediction, error, relative


def aperture_geometry(optics, layout, mode, native8):
    if mode == "xenium":
        return wave.region_xy(optics.store, layout, mode)
    tiles = wave.child_groups(layout, mode)[..., 0]
    transforms = optics.store.unit_to_um[tiles]
    side = 2 if native8 else 1
    unit = (np.indices((side, side)).reshape(2, -1).T[:, ::-1] + .5) / side
    positions = np.einsum("qj,ptij->ptqi", unit, transforms[..., :2, :2])
    return positions + transforms[..., None, :2, 2]


def scores_per_gene(prediction, counts, windows=None):
    n_genes = counts.shape[-1]
    scores = {k: [] for k in ("Within_PCC", "Multinomial_NLL", "Graph_SSIM", "NLL_Sum", "Observed")}
    for cols in wave.slices(n_genes, 16):
        y = counts[..., cols]
        total = y.sum(1)
        live = total > 0
        p = prediction[..., cols]
        p = p / p.sum(1, keepdims=True)
        q = y / total[:, None].clip(1)
        constant = gammaln(y + 1.).sum(1) - gammaln(total + 1.)
        nll = constant - (y * np.log(p.clip(1e-300))).sum(1)
        basic = 1. / y.shape[1]
        p = np.where(live[:, None], p - basic, 0).reshape(-1, y.shape[-1])
        q = np.where(live[:, None], q - basic, 0).reshape(-1, y.shape[-1])
        scores["Within_PCC"].append(metrics.corr(p, q, centered=False))
        scores["Multinomial_NLL"].append(nll.sum(0) / live.sum(0).clip(1))
        scores["NLL_Sum"].append(nll.sum(0))
        scores["Observed"].append(live.sum(0))
        if windows is not None:
            scores["Graph_SSIM"].append(metrics.graph_ssim(p, q, windows, 1.))
    return {key: np.concatenate(value) for key, value in scores.items() if value}


def mean_scores(gene_scores):
    observed = gene_scores["Observed"] > 0
    return dict(Within_PCC=float(gene_scores["Within_PCC"][observed].mean()) if observed.any() else None,
                Multinomial_NLL=float(gene_scores["NLL_Sum"].sum() / gene_scores["Observed"].sum())
                if observed.any() else None,
                **({"Graph_SSIM": float(gene_scores["Graph_SSIM"][observed].mean())
                    if observed.any() else None} if "Graph_SSIM" in gene_scores else {}))


def graph_windows(xy, pitch):
    """Two-hop neighborhoods over true adjacent apertures in the section lattice."""
    from scipy.spatial import cKDTree

    edges = cKDTree(xy).query_pairs(pitch * 1.01, output_type="ndarray")
    own = np.arange(len(xy))
    row, col = np.r_[edges[:, 0], edges[:, 1], own], np.r_[edges[:, 1], edges[:, 0], own]
    stencil = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(xy), len(xy)))
    windows = stencil @ stencil
    windows.data[:] = 1.
    return windows.multiply(1. / np.asarray(windows.sum(1))).tocsr(), edges


def diagnostics(counts):
    return wave.summary_counts(counts)


def macro_blocks(rc):
    _, labels = np.unique(rc // 4, axis=0, return_inverse=True)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def native_views(pred, truth):
    return {(64, 16): (pred.sum(2), truth.sum(2)),
            (64, 8): (pred.reshape(len(pred), 64, -1), truth.reshape(len(truth), 64, -1)),
            (16, 8): (pred.reshape(-1, 4, pred.shape[-1]), truth.reshape(-1, 4, truth.shape[-1]))}


def signed_rank(left, right):
    valid = np.isfinite(left) & np.isfinite(right)
    delta = np.asarray(left)[valid] - np.asarray(right)[valid]
    if len(delta) < 2:
        return None, int(len(delta))
    return (float(wilcoxon(delta).pvalue) if np.any(delta) else 1.), int(len(delta))


def superres_stage(args, device, panel, fits, root_model, *, predictions=None, full_arm=P1_ARMS[-1]):
    stage = STAGES[0]
    name = "oliveira_p2"
    optics = load_optics(args, name, device, stage)
    rc, layout = wave.highres_groups(optics.store, "fine")
    root = mass_prediction(root_model, summary_features(args, optics, "fine", layout).mean(1))
    xy = aperture_geometry(optics, layout, "fine", True)
    if predictions is None:
        predictions = {mode: list(optical_predictions(args, optics, name, "fine", layout, *fits[mode],
                                                      root, P1_ARMS, stage)) for mode in ("coarse", "fine")}
    raw = open_assay(args, name, optics, native8=True)
    truth, measured, support = assay_counts(raw, optics.store, layout, "fine", panel, native8=True)
    if not support.all() or not measured.any():
        raise ValueError(f"{name}: complete native HD8 ground truth and shared measured genes required")
    truth = truth[..., measured]
    graph8, edges = graph_windows(xy.reshape(-1, 2), 8)
    graph16, _ = graph_windows(xy.mean(2).reshape(-1, 2), 16)
    blocks_by_root = macro_blocks(rc)
    evaluator = OctaveScaleEvaluator(xy.reshape(-1, 2), root.new_full((xy.size // 2,), 64.),
                                     edges=edges, cutoffs_um=BANDS,
                                     method="exact" if args.smoke_synthetic else "chebyshev")
    octave_names = {f"{lo:g}-{hi:g}um" for lo, hi in zip(BANDS, BANDS[1:])}
    octave_truth = wave.tensor(np.log1p(truth.reshape(-1, truth.shape[-1])), device)
    rows, octave, per_gene = [], [], []
    for mode, arms in predictions.items():
        paired = {}
        for arm, pred, drift, relative in arms:
            base = dict(slide=name, donor=args.donors[name], source="oliveira_p1", regime=REGIME[mode],
                        arm=arm, tau=fits[mode][1].get(arm, 1.), measured_genes=int(measured.sum()),
                        multilevel_conservation_error=drift, root_mass_relative_error=relative)
            pred = pred[..., measured]
            for (parent_um, child_um), (p, y) in native_views(pred, truth).items():
                windows = graph8 if child_um == 8 else graph16
                gene_scores = scores_per_gene(p, y, windows)
                summary = mean_scores(gene_scores)
                record = dict(**base, parent_um=parent_um, child_um=child_um, children_per_parent=y.shape[1],
                              parents=len(y), **summary)
                rows.append(record)
                blocks = []
                multiplier = 16 if parent_um == 16 else 1
                for block in blocks_by_root:
                    group = (block[:, None] * multiplier + np.arange(multiplier)).ravel()
                    indices = (group[:, None] * y.shape[1] + np.arange(y.shape[1])).ravel()
                    local = windows[indices][:, indices]
                    local = local.multiply(1. / np.asarray(local.sum(1))).tocsr()
                    blocks.append(mean_scores(scores_per_gene(p[group], y[group], local)))
                paired[parent_um, child_um, arm] = (record, blocks)
                per_gene.extend(dict(slide=name, donor=args.donors[name], regime=REGIME[mode],
                                     arm=arm, parent_um=parent_um, child_um=child_um, gene=gene,
                                     **{k: gene_scores[k][i] for k in summary})
                                for i, gene in enumerate(np.asarray(panel)[measured])
                                if gene_scores["Observed"][i])
            bands = evaluator.evaluate(wave.tensor(np.log1p(pred.reshape(-1, pred.shape[-1])), device),
                                       octave_truth)
            for band, values in bands["prediction"].items():
                if band in octave_names:
                    octave.append(dict(**base, band=band, PCC=float(values["pcc"].mean())))
        for (parent, child, arm), (row, blocks) in paired.items():
            full = paired[parent, child, full_arm][1]
            for field in ("Within_PCC", "Multinomial_NLL", "Graph_SSIM"):
                p, count = signed_rank(np.array([x[field] for x in full], dtype=float),
                                       np.array([x[field] for x in blocks], dtype=float))
                row[f"{field}_full_vs_arm_Wilcoxon_p"] = p if arm != full_arm else None
                row["paired_macro_blocks"] = count
    output = args.output_dir / "tables"
    wave.write_csv(output / "table_v3_native_8um.csv", rows)
    wave.write_csv(output / "table_v3_8um_octave.csv", octave)
    wave.write_csv(output / "table_v3_native_8um_per_gene.csv", per_gene)
    return dict(rows=len(rows), target_counts=diagnostics(truth), native_matrix=str(raw.matrix),
                optical_support=optics.store.provenance["support_source"])


@torch.no_grad()
def encoded_design(args, optics, layout, mode, model):
    """Integrate the frozen budget and pool the optical basis per measured aperture."""
    device = optics.device
    features = torch.empty((len(layout), 16, model.backbone.out_dim), device=device)
    budget = torch.empty((len(layout), 16), dtype=torch.float64, device=device)
    for rows, windows in batches(args, optics, mode, layout):
        with wave.allocation_precision(device):
            h = model.basis(optics, windows, mode)
            log_budget = model.field.budget(h)
        features[rows] = h.mean(2)
        budget[rows] = log_budget.logsumexp(2)
    return features, budget


def areas_for(h, mode):
    side = {"fine": 16., "coarse": 64., "xenium": 13.75}[mode]
    return h.new_full(h.shape[:2], side ** 2, dtype=torch.float64)


def informative_tables(counts, seed, limit, *, columns=None):
    """Draw the same adjacent-sibling 2x2 tables for every scoring arm."""
    n, children, genes = counts.shape
    if columns is not None:
        genes = len(columns)
    if genes < 2:
        return np.empty((0, 2, 2), dtype=np.int64), (np.empty(0, dtype=np.int64),) * 5
    side = int(np.sqrt(children))
    rc = np.indices((side, side)).reshape(2, -1).T
    c, d = np.where(np.triu((np.abs(rc[:, None] - rc).sum(-1) == 1)))
    rng = np.random.default_rng(seed)
    size = 32 * limit
    parent, edge = rng.integers(n, size=size), rng.integers(len(c), size=size)
    gene = rng.integers(genes, size=size)
    other = (gene + rng.integers(1, genes, size=size)) % genes
    sample = np.column_stack((parent, c[edge], d[edge], np.minimum(gene, other), np.maximum(gene, other)))
    _, first = np.unique(sample, axis=0, return_index=True)
    p, a, b, i, j = sample[np.sort(first)].T
    pair = np.stack((i, j), 1)
    if columns is not None:
        pair = columns[pair]
    tables = counts[p[:, None, None], np.stack((a, b), 1)[:, :, None], pair[:, None, :]]
    support = np.minimum(tables.sum(-1).min(-1), tables.sum(-2).min(-1))
    selected = np.flatnonzero((support > 0) & (support <= 128))[:limit]
    if len(selected) < max(16, limit // 8):
        pos = np.flatnonzero(support > 0)[:limit]
        if len(pos):
            sub = tables[pos].astype(np.float64)
            scale = np.maximum(1.0, np.ceil(np.maximum(sub.sum(-1).max(-1), sub.sum(-2).max(-1)) / 128.0))
            rescaled = np.rint(sub / scale[:, None, None]).astype(np.int64)
            ok = np.minimum(rescaled.sum(-1).min(-1), rescaled.sum(-2).min(-1)) > 0
            pos = pos[ok]
            return rescaled[ok], tuple(v[pos] for v in (p, a, b, i, j))
    return tables[selected], tuple(v[selected] for v in (p, a, b, i, j))


def table_odds(values, index):
    p, a, b, i, j = index
    return (values[p, a, i] - values[p, a, j]) - (values[p, b, i] - values[p, b, j])


def fixed_margin_scores(log_share, tables, index):
    if not len(tables):
        return dict(Conditional_NLL=None, Log_Cross_Ratio_PCC=None, informative_tables=0)
    odds = table_odds(log_share, index)
    exact = UnifiedObservationLoss.conditional_odds(torch.as_tensor(tables), log_odds=torch.as_tensor(odds))
    reference = wave.cross_ratio(torch.as_tensor(np.log(tables + .5))).numpy()
    return dict(Conditional_NLL=float(exact.nll[exact.valid].mean()),
                Log_Cross_Ratio_PCC=float(metrics.corr(np.asarray(odds), reference, axis=0)),
                informative_tables=int(exact.valid.sum()))


def low_rank(h):
    centered = (h - h.mean(1, keepdim=True)).flatten(0, 1).double()
    eigenvalues, directions = torch.linalg.eigh(centered.mT @ centered / len(centered))
    if eigenvalues[-1] <= 0:
        raise ValueError("Frozen source optics have no within-parent variation")
    live = int((eigenvalues > eigenvalues[-1] * 1e-8).sum())
    rank = min(16, live)
    return (directions[:, -rank:] / eigenvalues[-rank:].sqrt()).float()


def fit_router(args, source, mode, phi, counts, roles, anchors, *, prior=None):
    """Fit the Wave 1 router on a fit-only low-rank basis with contrast shrinkage."""
    device = phi.device
    rank = phi.shape[-1]
    seed_model(args.seed, source, mode, "router", str(len(anchors)))
    subspace = ObservableSubspace(torch.eye(rank, device=device, dtype=torch.float64), anchors,
                                  torch.ones(len(anchors)), torch.zeros(rank), roles.reference)
    router = ConditionalGeneRouter(roles.bank, roles.descriptors, subspace, hidden_dim=24)
    with torch.no_grad():
        router.hypernetwork[-1].weight.mul_(.1)
        router.hypernetwork[-1].bias.zero_()
    tables, index = informative_tables(counts, args.seed, 256 if args.smoke_synthetic else 4096)
    if not len(tables):
        raise ValueError(f"{source}: no informative training anchor tables")
    p, a, b, i, j = (wave.tensor(v, device, torch.long) for v in index)
    design = (phi[p, a] - phi[p, b]).double()
    centered = (phi - phi.mean(1, keepdim=True)).double()
    anchor_rows = wave.tensor([roles.bank.index(g) for g in anchors], device, torch.long)
    descriptors = roles.descriptors[anchor_rows]
    if prior is not None:
        router.set_linear_prior(prior, descriptors.double().mean(0))
        fixed = (descriptors.double() - router.prior_anchor_mean_desc) @ router.prior_weight
    tables = wave.tensor(tables, device, torch.long)
    opt = torch.optim.AdamW(router.parameters(), lr=.01, weight_decay=.05)
    steps = 4 if args.smoke_synthetic else 120
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps - 1, 1), eta_min=.001)
    rng = np.random.default_rng(args.seed)
    for step in range(1, steps + 1):
        take = rng.choice(len(tables), min(256, len(tables)), replace=False)
        regularize = rng.choice(len(phi), min(128, len(phi)), replace=False)
        opt.zero_grad(set_to_none=True)
        coef = router.hypernetwork(descriptors).double()
        coef = coef - coef.mean(0)
        if prior is not None:
            coef = coef + fixed
        omega = (design[take] * (coef[i[take]] - coef[j[take]])).sum(-1)
        exact = UnifiedObservationLoss.conditional_odds(tables[take], log_odds=omega)
        contrast = centered[regularize] @ coef.mT
        loss = exact.nll.mean() + .01 * contrast.square().mean()
        loss.backward()
        opt.step()
        if step < steps:
            schedule.step()
        if step == 1 or step == steps or step % 24 == 0:
            wave.progress(STAGES[1], source, E3_ARMS[-1], f"router step {step}/{steps}", device,
                          args.started, loss=float(loss.detach()), anchors=len(anchors), rank=rank)
    router.freeze_reference()
    return router


def routed_share(router, phi, budget, tau, gene_ids):
    """Fixed-shape per-gene contractions and reductions preserve insertion exactly."""
    coefficient = router.coefficients(gene_ids)
    return coefficient_share(coefficient, phi, budget, tau)


def coefficient_share(coefficient, phi, budget, tau):
    flat = phi.double().contiguous().flatten(0, 1)
    # A per-gene GEMV keeps the same reduction shape after insertion.
    columns = []
    for gene in coefficient:
        contrast = (flat @ gene.clone()).reshape_as(budget)
        contrast = contrast - contrast.mean(1, keepdim=True)
        columns.append((budget + tau * contrast).log_softmax(1))
    return torch.stack(columns, dim=-1)


@torch.no_grad()
def calibrate_e3(args, router, phi, budget, counts, pseudo):
    tables, index = informative_tables(counts, args.seed + 1, 512 if args.smoke_synthetic else 4096)
    if not len(tables):
        raise ValueError("No informative pseudo-unseen source-validation tables for tau_e3")
    candidates = []
    for tau in E3_TAU:
        log_share = routed_share(router, phi, budget, tau, pseudo).cpu().numpy()
        odds = fixed_margin_scores(log_share, tables, index)
        within = mean_scores(scores_per_gene(np.exp(log_share), counts))["Within_PCC"]
        candidates.append(dict(tau=tau, Within_PCC=within, **odds))
    best = min(candidates, key=lambda row: (row["Conditional_NLL"], -row["Within_PCC"], row["tau"]))
    return best["tau"], candidates


@torch.no_grad()
def audit_insertion(router, phi, budget, roles, tau, xenium):
    seen, held = roles.seen, roles.held
    probe = seen[:15] + held[:min(50, len(held) // 2)]
    inserted = held[len(probe) - min(15, len(seen)):]
    front, back = inserted[:len(inserted) // 2], inserted[len(inserted) // 2:]
    small = routed_share(router, phi, budget, tau, probe)
    large = routed_share(router, phi, budget, tau, front + probe + back)
    old = large[..., len(front):len(front) + len(probe)]
    pairs = [(small, old)]
    if not xenium:
        full = routed_share(router, phi, budget, tau, seen + held[:400])
        for size in (100, 250, 500):
            query = (seen + held)[:size]
            pairs.append((routed_share(router, phi, budget, tau, query), full[..., :size]))
    equal = all(torch.equal(a, b) for a, b in pairs)
    delta = max(float((a - b).abs().max()) for a, b in pairs)
    if not equal or delta != 0:
        raise AssertionError(f"E3 query insertion changed existing outputs by {delta:g}")
    return dict(insertion_torch_equal=equal, insertion_delta=delta)


def derangement(values, seed):
    """Rotate independently within balanced abundance/variance strata, with no fixed points."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(values))
    abundance = np.argsort(values[:, 0], kind="stable")
    for group in np.array_split(abundance, min(4, max(1, len(values) // 4))):
        by_variance = group[np.argsort(values[group, 1], kind="stable")]
        for stratum in np.array_split(by_variance, min(4, max(1, len(group) // 2))):
            order = rng.permutation(stratum)
            perm[order] = np.roll(order, 1)
    if np.any(perm == np.arange(len(values))):
        raise AssertionError("A shuffled descriptor remained in its original column")
    return perm


def fit_alpha(args, source, x, counts, descriptors, mode):
    device = x.device
    seed_model(args.seed, source, mode, "alpha")
    alpha = wave.e3_alpha(x.shape[-1], descriptors.size(-1), descriptors.size(0)).to(device)
    anchors = torch.ones(len(descriptors), device=device, dtype=torch.bool)
    rng = np.random.default_rng(args.seed)
    optimizer = torch.optim.AdamW(alpha.parameters(), lr=.01)
    steps = 1 if args.smoke_synthetic else 120
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, steps - 1), eta_min=.001)
    for _ in range(steps):
        rows = rng.choice(len(x), min(32 if args.smoke_synthetic else 256, len(x)), replace=False)
        h, y = x[rows], wave.tensor(counts[rows], device)
        optimizer.zero_grad(set_to_none=True)
        pred = alpha.allocate_children(y.sum(1).clamp_min(1), h, areas_for(h, mode), descriptors,
                                       anchors, torch.ones(len(rows), device=device, dtype=torch.bool))
        loss = UnifiedObservationLoss.multinomial(y.mT, pred.mT).sum() / y.sum().clamp_min(1)
        loss.backward()
        optimizer.step()
        schedule.step()
    return alpha.eval().requires_grad_(False)


@dataclass
class E3Fit:
    encoder: AllocationHead
    router: ConditionalGeneRouter
    projection: torch.Tensor
    alpha: nn.Module
    linear: tuple
    tau: float
    calibration: list


def fit_e3(args, optics, source, mode, layout, val, counts, roles, encoder):
    h, budget = encoded_design(args, optics, layout, mode, encoder)
    source_projection = low_rank(h[~val])
    phi = h @ source_projection
    index = {g: i for i, g in enumerate(roles.seen)}
    inner = [index[g] for g in roles.train]
    pseudo = [index[g] for g in roles.pseudo]
    train, y_val = counts[~val], counts[val]
    router = fit_router(args, source, mode, phi[~val], train[..., inner], roles, roles.train)
    tau, calibration = calibrate_e3(args, router, phi[val], budget[val], y_val[..., pseudo], roles.pseudo)
    router = fit_router(args, source, mode, phi[~val], train, roles, roles.seen)
    seen_desc = roles.descriptors[:len(roles.seen)]
    log_y = wave.tensor(np.log1p(train), optics.device)
    within = (log_y - log_y.mean(1, keepdim=True)).flatten(0, 1)
    optical = h[~val]
    optical = (optical - optical.mean(1, keepdim=True)).flatten(0, 1)
    fit = wave.ridge(optical, within, .1)
    linear = wave.ridge(seen_desc, fit[1].mT, .1)
    summary = summary_features(args, optics, mode, layout[~val])
    alpha = fit_alpha(args, source, summary, train, seen_desc, mode)
    return E3Fit(encoder, router, source_projection, alpha, linear, tau, calibration)


def transfer_root(roles, root):
    transfer = wave.ridge(roles.descriptors[:len(roles.seen)],
                          torch.cat((root[0][None], root[1]), 0).mT, .1)
    weights = wave.ridge_predict(transfer, roles.descriptors[len(roles.seen):]).mT
    return torch.cat((root[0], weights[0])), torch.cat((root[1], weights[1:]), dim=1)


@torch.no_grad()
def e3_predictions(args, optics, name, layout, mode, fit, roles, root, summary, *,
                   additional=None, destination=None):
    device = optics.device
    seen = len(roles.seen)
    total_mass = mass_prediction(root, summary.mean(1))
    h, budget = encoded_design(args, optics, layout, mode, fit.encoder)
    phi = h @ fit.projection
    audit = audit_insertion(fit.router, phi[:2], budget[:2], roles, fit.tau, mode == "xenium")
    coeff = fit.router.coefficients(roles.held)
    slopes = wave.ridge_predict(fit.linear, roles.descriptors[seen:])
    perm = derangement(roles.strata_values[seen:], args.seed)
    held_mass = total_mass[:, seen:]
    anchor_mask = torch.arange(len(roles.bank), device=device) < seen
    other = {}
    for arm, (router, tau) in (additional or {}).items():
        extra_audit = audit_insertion(router, phi[:2], budget[:2], roles, tau, mode == "xenium")
        probe = roles.held[:min(len(roles.held), 32)]
        order = torch.arange(len(probe) - 1, -1, -1, device=device)
        a = routed_share(router, phi[:2], budget[:2], tau, probe)
        b = routed_share(router, phi[:2], budget[:2], tau, probe[::-1])[..., order]
        if not torch.equal(a, b):
            raise AssertionError("E3 query permutation changed existing outputs")
        audit.update(extra_audit, permutation_torch_equal=True)
        other[arm] = (router.coefficients(roles.held), tau)
    shape = (*h.shape[:2], len(roles.held))
    output = {arm: (np.empty(shape, dtype=np.float64) if destination is None else
                    np.lib.format.open_memmap(destination / f"{arm}.npy", mode="w+",
                                              dtype=np.float64, shape=shape))
              for arm in (*E3_ARMS, *other)}
    audit["matched_parent_mass_relative_error"] = 0.
    # Wave 1 spatial windows bound working memory. Alpha chunks its gene interactions internally.
    for rows, _ in batches(args, optics, mode, layout):
        routed = coefficient_share(coeff, phi[rows], budget[rows], fit.tau)
        shared = budget[rows].log_softmax(1)[..., None]
        parts = {E3_ARMS[0]: shared.expand_as(routed), E3_ARMS[1]: routed[..., perm], E3_ARMS[-1]: routed}
        parts[E3_ARMS[2]] = (h[rows].double() @ slopes.mT).log_softmax(1)
        x = summary[rows]
        alpha = fit.alpha.allocate_children(total_mass[rows], x, areas_for(x, mode),
                                            roles.descriptors, anchor_mask,
                                            torch.ones(len(x), device=device, dtype=torch.bool))
        parts[E3_ARMS[3]] = (alpha[..., seen:] / held_mass[rows, None, :]).log()
        parts.update({arm: coefficient_share(weights, phi[rows], budget[rows], tau)
                      for arm, (weights, tau) in other.items()})
        for arm, log_share in parts.items():
            mass = held_mass[rows]
            computed = (mass[:, None] * log_share.exp()).sum(1)
            error = float(((computed - mass).abs() / mass.clamp_min(1.)).max())
            if not np.isfinite(error):
                raise FloatingPointError(f"{name}/{arm}: nonfinite E3 allocation")
            audit["matched_parent_mass_relative_error"] = max(audit["matched_parent_mass_relative_error"], error)
            output[arm][rows] = log_share.cpu().numpy()
    if audit["matched_parent_mass_relative_error"] > 1e-12:
        raise AssertionError(f"{name}: E3 arms fail the common H&E-only parent mass audit")
    wave.progress(STAGES[1], name, "all", "optical prediction", device, args.started,
                  parents=len(h), held=len(roles.held), tau_e3=fit.tau)
    return output, audit


def score_e3(args, name, mode, counts, measured, roles, fitted, prediction, audit, *, arm_metadata=None):
    rows, gene_rows = [], []
    sizes = (len(roles.held),) if mode == "xenium" else (50, 150, 300)
    for size in sizes:
        selected = np.flatnonzero(measured[:size])
        table_limit = 256 if args.smoke_synthetic else 4096
        tables, index = informative_tables(counts, args.seed + 2, table_limit, columns=selected)
        shared_nll = None
        for arm in prediction:
            target = prediction[arm]
            odds = fixed_margin_scores(target, tables, (*index[:3], selected[index[3]], selected[index[4]]))
            nll = odds["Conditional_NLL"]
            if arm == E3_ARMS[0]:
                shared_nll = nll
            # Bound the larger cohorts' temporary dense arrays by a gene block.
            gene_parts = [scores_per_gene(np.exp(target[..., selected[cols]]), counts[..., selected[cols]])
                          for cols in wave.slices(len(selected), 16)]
            genes = ({key: np.concatenate([p[key] for p in gene_parts]) for key in gene_parts[0]}
                     if gene_parts else None)
            summary = mean_scores(genes) if genes is not None else dict(Within_PCC=None, Multinomial_NLL=None)
            donor = args.donors[name]
            source = wave.XENIUM[0] if mode == "xenium" else wave.HD[0]
            row = dict(slide=name, donor=donor, source=source, regime=REGIME[mode],
                       donor_held_out=donor != args.donors[source],
                       independent_donor_role=args.target_roles[name],
                       arm=arm, query_size=size, seen_anchors=len(roles.seen),
                       measured_held_genes=len(selected), measured_held_gene_coverage=len(selected) / size,
                       tau_e3=fitted.tau if arm in (E3_ARMS[1], E3_ARMS[-1]) else None,
                       **audit, **summary, **odds)
            if nll is not None and shared_nll is not None:
                row.update(Conditional_NLL_delta_vs_shared=nll - shared_nll,
                           strictly_better_than_shared=nll < shared_nll)
            rows.append(row)
            row.update((arm_metadata or {}).get(arm, {}))
            if genes is not None:
                gene_rows.extend(dict(slide=name, donor=donor, regime=REGIME[mode], arm=arm,
                                      query_size=size, gene=roles.held[g],
                                      Within_PCC=genes["Within_PCC"][i],
                                      Multinomial_NLL=genes["Multinomial_NLL"][i])
                                 for i, g in enumerate(selected) if genes["Observed"][i])
    return rows, gene_rows


def e3_family(args, device, family, roles, fits, root):
    targets = wave.XENIUM[1:] if family == "Xenium" else wave.HD[1:]
    mode = "xenium" if family == "Xenium" else "fine"
    rows, per_gene, profiles = [], [], {}
    root = transfer_root(roles, root)
    for name in targets:
        optics = load_optics(args, name, device, STAGES[1])
        _, layout = wave.highres_groups(optics.store, mode)
        summary = summary_features(args, optics, mode, layout)
        # Target RNA is opened only after both applicable regimes finish optical inference.
        predictions = {fit_mode: e3_predictions(args, optics, name, layout, mode, fit, roles, root, summary)
                       for fit_mode, fit in fits.items()}
        raw = open_assay(args, name, optics)
        counts, measured, _ = assay_counts(raw, optics.store, layout, mode, roles.held)
        profiles[name] = diagnostics(counts[..., measured]) if measured.any() else {"measured_held_genes": 0}
        for fit_mode, (pred, audit) in predictions.items():
            table, gene_table = score_e3(args, name, fit_mode, counts, measured, roles, fits[fit_mode], pred, audit)
            rows.extend(table)
            per_gene.extend(gene_table)
        del optics, summary, predictions, counts
    return rows, per_gene, profiles


def roi_windows(xy, truth, support, width, pitch):
    """Rank a fixed lattice of half-overlapping physical windows by marker variance."""
    world_origin = xy.min(0) - pitch / 2
    stride = max(pitch, np.floor(width / (2 * pitch)) * pitch)
    log_truth = np.log1p(truth)
    available = np.flatnonzero(support)
    occupied = (xy[available] - world_origin) / stride
    indices = np.floor(occupied + 1e-9).astype(int)
    windows = {}
    # Visit only windows with observed points, retaining the same prespecified grid.
    overlap = int(np.ceil(width / stride))
    for row_shift in range(overlap):
        for col_shift in range(overlap):
            offset = indices - (col_shift, row_shift)
            inside = (((occupied - offset) * stride) < width - 1e-9).all(1) & (offset >= 0).all(1)
            selected = available[inside]
            if not len(selected):
                continue
            keys = offset[inside]
            order = np.lexsort((keys[:, 0], keys[:, 1]))
            splits = np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)) + 1
            for group in np.split(order, splits):
                key = tuple(keys[group[0]])
                windows.setdefault(key, []).append(selected[group])
    minimum = int(np.ceil(.5 * (width / pitch) ** 2))
    best = None
    for (col, row), pieces in windows.items():
        take = np.concatenate(pieces)
        if len(take) < minimum:
            continue
        score = float(log_truth[take].var(0).mean())
        key = (score, -row, -col)
        if best is None or key > best[0]:
            lower = world_origin + np.array([col, row]) * stride
            best = key, np.stack((lower, lower + width))
    if best is None:
        raise ValueError(f"No {width:g} um ROI with the prespecified 50% measured support")
    return best[1], best[0][0]


def in_roi(xy, bounds):
    return ((xy >= bounds[0] - 1e-9) & (xy < bounds[1] - 1e-9)).all(-1)


def dense_roi(xy, support, maps, bounds, pitch):
    side = int(np.ceil((bounds[1, 0] - bounds[0, 0]) / pitch))
    selected = in_roi(xy, bounds)
    xy = xy[selected]
    col, row = np.floor((xy - bounds[0]) / pitch + 1e-9).astype(int).T
    valid = np.zeros((side, side), dtype=bool)
    valid[row, col] = support[selected]
    positions = np.full((side, side, 2), np.nan)
    positions[row, col] = xy
    result = {"observed_support": valid, "xy_um": positions, "bounds_um": bounds}
    for name, values in maps.items():
        image = np.full((side, side, values.shape[-1]), np.nan)
        image[row, col] = np.where(support[selected, None], values[selected], np.nan)
        result[name] = image
    return result


def boundary_scores(roi, pitch, symbols):
    valid = roi["observed_support"]
    horizontal = valid[:, 1:] & valid[:, :-1]
    vertical = valid[1:, :] & valid[:-1, :]

    def edges(grid):
        image = np.log1p(grid)
        return np.concatenate((np.diff(image, axis=1)[horizontal],
                               np.diff(image, axis=0)[vertical])) / pitch

    true = edges(roi["ground_truth"])
    records = []
    for arm in ("ground_truth", "Uniform_Split", "DirectSoftmax", *P1_ARMS[3:]):
        pred = edges(roi[arm])
        for i, symbol in enumerate(symbols):
            y, p = true[:, i], pred[:, i]
            gradient = np.abs(y)
            live = (gradient > 0) & (gradient >= np.quantile(gradient, .75)) if len(y) else []
            y, p = y[live], p[live]
            records.append(dict(arm=arm, marker=symbol, boundary_edges=len(y),
                                truth_signed_gradient=float(y.mean()) if len(y) else None,
                                predicted_signed_gradient=float(p.mean()) if len(y) else None,
                                signed_gradient_PCC=float(metrics.corr(p, y, axis=0)) if len(y) else None,
                                signed_gradient_MAE=float(np.abs(p - y).mean()) if len(y) else None,
                                sign_agreement=float((np.sign(p) == np.sign(y)).mean()) if len(y) else None))
    return records


def export_slide_rois(args, device, name, symbols, panel, models, temperature, root_model, mode, *,
                      sealed_predictions=None):
    stage = STAGES[2]
    optics = load_optics(args, name, device, stage)
    _, layout = wave.highres_groups(optics.store, mode)
    xenium = mode == "xenium"
    raw = open_assay(args, name, optics, native8=not xenium)
    truth, measured, support = assay_counts(raw, optics.store, layout, mode, panel, native8=not xenium)
    if not measured.all():
        absent = np.asarray(symbols)[~measured].tolist()
        raise ValueError(f"{name}: prespecified ROI markers lack measured stable IDs: {absent}")
    xy = aperture_geometry(optics, layout, mode, not xenium)
    n = len(truth)
    truth = truth.reshape(n, -1, len(panel))
    support = np.ones(truth.shape[:2], dtype=bool) if xenium else support.reshape(n, -1) > 0
    xy = xy.reshape(n, -1, 2)
    pitch = 13.75 if xenium else 8
    widths = (64, 128) if args.smoke_synthetic else (256, 512)
    provenance = str(raw.matrix)
    native16 = None
    if name == "visium_hd_crc":
        # Use the native CRC release's directly measured 16 um count table.
        crc16 = open_assay(args, name, optics)
        counts16, measures16, mask16 = assay_counts(crc16, optics.store, layout, mode, panel)
        if not measures16.all() or crc16.pitch != 16:
            raise ValueError(f"{name}: required native 16 um ROI marker measurements are missing")
        native16 = (counts16, mask16 > 0, str(crc16.matrix))
    summary = []
    folder = args.output_dir / "fig_exports"
    folder.mkdir(parents=True, exist_ok=True)
    for width in widths:
        bounds, variance = roi_windows(xy.reshape(-1, 2), truth.reshape(-1, len(panel)),
                                       support.ravel(), width, pitch)
        take = in_roi(xy, bounds).any(1)
        region = layout[take]
        if sealed_predictions is None:
            root = mass_prediction(root_model, summary_features(args, optics, mode, region).mean(1))
            predictions = optical_predictions(args, optics, name, mode, region, models, temperature,
                                              root, ROI_ARMS, stage)
        else:
            predictions = ((arm, pred[take], drift, relative)
                           for arm, pred, drift, relative in sealed_predictions)
        maps = {"ground_truth": truth[take].reshape(-1, len(panel))}
        for arm, prediction, _, _ in predictions:
            artist = "DirectSoftmax" if arm == "UnbalancedDirectSoftmax" else arm
            maps[artist] = prediction.reshape(-1, len(panel))
        resolutions = [(pitch, xy[take], support[take], maps, provenance)]
        if not xenium:
            maps16 = {arm: values.reshape(len(region), 16, 4, len(panel)).sum(2).reshape(-1, len(panel))
                      for arm, values in maps.items()}
            xy16 = xy[take].reshape(-1, 16, 4, 2).mean(2)
            fine_support = support[take].reshape(-1, 16, 4).all(2)
            origin = provenance + " [sum of four measured HD8 bins]"
            if native16 is not None:
                counts16, mask16, origin = native16
                maps16["ground_truth"], fine_support = counts16[take].reshape(-1, len(panel)), mask16[take]
            resolutions.append((16, xy16, fine_support, maps16, origin))
        for resolution, coords, mask, values, origin in resolutions:
            roi = dense_roi(coords.reshape(-1, 2), mask.ravel(), values, bounds, resolution)
            archive = f"{name}_{width}um_{resolution:g}um.npz"
            np.savez_compressed(folder / archive, **roi, gene_symbols=np.asarray(symbols),
                                gene_ids=np.asarray(panel), pixel_um=resolution,
                                donor=args.donors[name], selection_marker_variance=variance)
            summary.extend(dict(slide=name, donor=args.donors[name], archive=archive,
                                resolution_um=resolution, roi_width_um=width,
                                support_fraction=float(roi["observed_support"].mean()),
                                marker_selection_variance=variance, native_truth=origin, **row)
                           for row in boundary_scores(roi, resolution, symbols))
    return summary


def fit_family(args, device, source, modes, roles, *, superres, e3):
    stage = STAGES[0] if superres else STAGES[1]
    optics = load_optics(args, source, device, stage)
    layouts, validation = source_layouts(optics, modes, args.smoke_synthetic)
    raw = open_assay(args, source, optics)
    panel = stage1_panel(roles)
    fits, routed, report = {}, {}, {}
    p1_root, e3_root = None, None
    for mode, layout in layouts.items():
        val = validation[mode]
        counts, measured, _ = assay_counts(raw, optics.store, layout, mode, panel,
                                          held=roles.held + roles.pseudo)
        if not measured.all():
            raise ValueError(f"{source}: frozen basis genes are missing from the count header")
        arms = P1_ARMS if superres else (P1_ARMS[-1],)
        fits[mode] = fit_allocation(args, optics, source, mode, layout, val, counts, panel, arms, stage)
        report[mode] = dict(training=diagnostics(counts[~val]), validation=diagnostics(counts[val]),
                            temperature=fits[mode][1])
        if superres and p1_root is None:
            p1_root = root_fit(args, optics, layout, val, counts, mode)
        if e3:
            y, measured, _ = assay_counts(raw, optics.store, layout, mode, roles.seen, held=roles.held)
            if not measured.all():
                raise ValueError(f"{source}: frozen anchors are missing from the count header")
            if e3_root is None:
                e3_root = root_fit(args, optics, layout, val, y, mode)
            routed[mode] = fit_e3(args, optics, source, mode, layout, val, y, roles,
                                  fits[mode][0][P1_ARMS[-1]])
            report[mode].update(e3_anchor_training=diagnostics(y[~val]),
                                e3_anchor_validation=diagnostics(y[val]),
                                e3_calibration=routed[mode].calibration)
    return (panel, fits, p1_root), (routed, e3_root), report


def roi_stage(args, device):
    summaries = []
    plans = ((wave.HD[0], ("visium_hd_crc", "oliveira_p2"), HD_MARKERS, "fine"),
             (wave.XENIUM[0], ("xenium_lung",), XENIUM_MARKERS, "xenium"))
    for source, targets, symbols, mode in plans:
        panel = tuple(args.crosswalk[g] for g in symbols)
        optics = load_optics(args, source, device, STAGES[2])
        layouts, validation = source_layouts(optics, (mode,), args.smoke_synthetic)
        layout, val = layouts[mode], validation[mode]
        raw = open_assay(args, source, optics)
        counts, measured, _ = assay_counts(raw, optics.store, layout, mode, panel)
        if not measured.all():
            raise ValueError(f"{source}: ROI source does not measure all prespecified marker IDs")
        models, temperature = fit_allocation(args, optics, source, mode, layout, val, counts,
                                             panel, ROI_ARMS, STAGES[2])
        root = root_fit(args, optics, layout, val, counts, mode)
        del optics, counts
        for target in targets:
            summaries.extend(export_slide_rois(args, device, target, symbols, panel, models,
                                               temperature, root, mode))
    wave.write_csv(args.output_dir / "fig_exports/fig_roi_summary.csv", summaries)
    return {"rows": len(summaries), "archives": len({row["archive"] for row in summaries})}


def write_fixture_matrix(path, barcodes, genes, counts):
    observations, indices = np.nonzero(counts)
    indptr = np.r_[0, np.bincount(observations, minlength=len(counts)).cumsum()]
    with h5py.File(path, "w") as file:
        mat = file.create_group("matrix")
        mat["barcodes"] = np.asarray(barcodes, dtype="S")
        mat["indptr"], mat["indices"] = indptr, indices.astype(np.int32)
        mat["data"], mat["shape"] = counts[observations, indices], np.array(counts.shape[::-1])
        features = mat.create_group("features")
        features["id"] = features["name"] = np.asarray(genes, dtype="S")
        features["feature_type"] = np.full(len(genes), b"Gene Expression", dtype="S15")


def smoke_fixture(args, directory):
    """Build real-format HDF5, parquet, and native token inputs without a server."""
    import pandas as pd

    from virtualst.server.geometry_warp import GEOMETRY_VERSION, patch_transforms

    rng = np.random.default_rng(args.seed)
    genes = np.array([f"ENSG{i:011d}" for i in range(510)])
    symbols = tuple(dict.fromkeys(HD_MARKERS + XENIUM_MARKERS))
    args.crosswalk = dict(zip(symbols, genes))
    args.fixture_genes = genes
    descriptors = rng.normal(0., .65, (len(genes), 3)).astype(np.float32)
    args.fixture_descriptors = descriptors
    args.donors = dict((n, n) for n in (*wave.HD, *wave.XENIUM))
    args.donors["visium_hd_crc"] = args.donors["oliveira_p2"]
    args.donors["xenium_breast_rep2"] = args.donors["xenium_breast_rep1"]
    cache = directory / "highres"
    records = {}
    for name in (*wave.HD, *wave.XENIUM):
        xenium = name in wave.XENIUM
        side = (4, 4) if xenium else ((16, 32) if name == wave.HD[0] else (8, 8))
        width = 55. if xenium else 16.
        grid = np.indices(side).reshape(2, -1).T
        if not xenium and name != wave.HD[0]:
            grid += 12  # Cross independent 4x4 parent-block boundaries.
        xy = grid[:, ::-1] * width + (width / 2 if xenium else 0.)
        affine = patch_transforms(xy, np.eye(2) * width)
        path = cache / name
        path.mkdir(parents=True)
        shapes = {}
        for model, dim, width_cls in (("midnight", 16, 1536), ("phikon", 14, 1024)):
            shape = (len(grid), dim, dim, 64)
            tokens = np.zeros(shape, dtype=np.float16)
            v, u = (np.indices((dim, dim)) + .5) / dim
            x = grid[:, 1, None, None] + u
            y = grid[:, 0, None, None] + v
            tokens[..., 0] = np.sin(x * .47) + .25 * np.cos(y * .39)
            tokens[..., 1] = np.sin(.2 * x + .18 * y)
            tokens[..., 2] = u - v
            cls = np.zeros((len(grid), width_cls), dtype=np.float16)
            cls[:, :3] = tokens[..., :3].mean((1, 2))
            for suffix, arr in (("tokens", tokens), ("cls", cls)):
                key = f"{model}_{suffix}"
                shapes[key] = list(arr.shape)
                np.save(path / f"{key}.npy", arr, allow_pickle=False)
        for key, value in (("grid", grid), ("xy", xy), ("patch_to_he", affine)):
            np.save(path / f"{key}.npy", value, allow_pickle=False)
        record = dict(name=name, spots=len(grid), geometry=GEOMETRY_VERSION, feature_dtype="float16",
                      footprint_um=width, shapes=shapes, token_sketch_seed=42,
                      revisions={"midnight": "fixture", "phikon": "fixture"},
                      parent_colrow_to_he=np.diag((width, width, 1.)).tolist())
        panel = genes[:120] if xenium else genes
        coeff = descriptors[:len(panel)]

        def expression(location):
            x, y = location.T
            signal = np.column_stack((np.sin(.47 * x), np.cos(.39 * y), np.sin(.2 * x + .18 * y)))
            return rng.poisson(3.5 * np.exp(.075 * signal @ coeff.T)).astype(np.int32)

        if xenium:
            record.update(fixture_dir=str(path), origin_xy_um=[0., 0.], xenium_pixel_um=1.,
                          he_to_xenium_px=np.eye(3).tolist())
            sub = (np.indices((4, 4)).reshape(2, -1).T[:, ::-1] + .5) / 4
            location = (grid[:, None, ::-1] + sub).reshape(-1, 2)
            x, y = (location * 55).T
            ids = [f"cell{i}" for i in range(len(x))]
            pd.DataFrame(dict(cell_id=ids, x_centroid=x, y_centroid=y)).to_parquet(path / "cells.parquet")
            write_fixture_matrix(path / "cell_feature_matrix.h5", ids, panel, expression(location))
        else:
            is_hd8 = name != "visium_hd_11mm_tma"
            offsets = np.indices((2, 2)).reshape(2, -1).T
            native = (grid[:, None, :] * 2 + offsets).reshape(-1, 2)
            counts8 = expression((native[:, ::-1] + .5) / 2)
            counts16 = counts8.reshape(len(grid), 4, -1).sum(1)

            def hd_files(pitch, rc, counts):
                h5, parquet = (path / f"matrix_{pitch}.h5", path / f"positions_{pitch}.parquet")
                row, col = rc.T
                ids = [f"s_{pitch:03d}um_{a:05d}_{b:05d}-1" for a, b in rc]
                pd.DataFrame(dict(barcode=ids, array_row=row, array_col=col,
                                  pxl_col_in_fullres=col * pitch, pxl_row_in_fullres=row * pitch,
                                  in_tissue=1)).to_parquet(parquet)
                write_fixture_matrix(h5, ids, panel, counts)
                return str(h5), str(parquet)

            primary_pitch = 8 if is_hd8 and name != "visium_hd_crc" else 16
            record["native_input_bin_um"] = primary_pitch
            record["matrix"], record["positions"] = (hd_files(8, native, counts8) if primary_pitch == 8
                                                     else hd_files(16, grid, counts16))
            if name == "visium_hd_crc":
                record["fixture_native_matrix"], record["fixture_native_positions"] = hd_files(8, native, counts8)
        records[name] = record
    return {"slides": records, "server_feature_root": str(cache)}


def donor_macro_e3(rows):
    groups = {}
    for row in rows:
        if row["independent_donor_role"] != "held_out_donor":
            continue
        key = row["regime"], row["query_size"], row["arm"]
        groups.setdefault(key, {}).setdefault(row["donor"], []).append(row)
    output = []
    for (regime, size, arm), donors in groups.items():
        score = {}
        for metric in ("Within_PCC", "Multinomial_NLL", "Conditional_NLL", "Log_Cross_Ratio_PCC"):
            per_donor = [[r[metric] for r in records if r[metric] is not None]
                         for records in donors.values()]
            means = [np.mean(v) for v in per_donor if v]
            score[metric] = float(np.mean(means)) if means else None
            score[f"{metric}_donors"] = len(means)
        output.append(dict(regime=regime, query_size=size, arm=arm, **score))
    return output


def run(args, device, directory):
    if args.smoke_synthetic:
        inventory = smoke_fixture(args, directory)
        location = directory / "inventory.json"
        wave.save_json(location, inventory)
        cache = inventory["server_feature_root"]
    else:
        args.v2 = wave.repository_v2()
        args.catalog = wave.load_json(ROOT / "DATA_MANIFEST.json")["autodl_job3_high_resolution"]
        args.ledger = wave.load_json(args.work_root / "job4/cohort_manifest.json")
        args.crosswalk = wave.load_json(args.work_root / "job4/symbol_to_ensembl.json")
        args.donors = {n: args.ledger["slides"][n]["donor"] for n in (*wave.HD, *wave.XENIUM)}
        cache = args.work_root / "job3/highres"
        location = cache / "inventory.json"
        inventory = wave.load_json(location)
    args.records = inventory["slides"]
    args.job = {"inventory": str(location), "cache": str(cache)}
    args.target_roles = {n: "held_out_donor" for n in (*wave.HD[1:], *wave.XENIUM[1:])}
    if args.donors["visium_hd_crc"] == args.donors["oliveira_p2"]:
        args.target_roles["visium_hd_crc"] = "same_donor_alias"
    if args.donors["xenium_breast_rep2"] == args.donors["xenium_breast_rep1"]:
        args.target_roles["xenium_breast_rep2"] = "same_donor_technical_replicate"
    args.target_roles["visium_hd_11mm_tma"] = "array_donor_id_unresolved"
    if args.donors[wave.HD[0]] in {args.donors[n] for n in wave.HD[1:]}:
        raise ValueError("An HD target resolves to the source donor")
    if args.donors["xenium_lung"] == args.donors[wave.XENIUM[0]]:
        raise ValueError("Xenium lung must be an independent cross-organ target donor")
    do_native = args.stage in ("all", STAGES[0])
    do_e3 = args.stage in ("all", STAGES[1])
    do_roi = args.stage in ("all", STAGES[2])
    output = args.output_dir
    report = dict(status="complete", evidence_mode="synthetic_contract" if args.smoke_synthetic else "measured",
                  device=str(device), seed=args.seed, stages={}, e3_gene_roles={}, source_diagnostics={},
                  target_donor_roles=args.target_roles, assumptions=ASSUMPTIONS)
    rows, gene_rows, profiles = [], [], {}
    if do_native or do_e3:
        # Freeze both families' gene roles before any source count values are read.
        sources = (wave.HD[0], wave.XENIUM[0]) if do_e3 else (wave.HD[0],)
        frozen = {source: plan_genes(args, source, device) for source in sources}
        for source in sources:
            xenium = source in wave.XENIUM
            modes = ("xenium",) if xenium else ("coarse", "fine")
            roles = frozen[source]
            native, e3, details = fit_family(args, device, source, modes, roles,
                                              superres=do_native and not xenium, e3=do_e3)
            report["e3_gene_roles"][source] = roles.receipt(stage1_panel(roles))
            report["source_diagnostics"][source] = details
            if do_native and not xenium:
                report["stages"][STAGES[0]] = superres_stage(args, device, *native)
            if do_e3:
                r, g, p = e3_family(args, device, "Xenium" if xenium else "HD", roles, *e3)
                rows.extend(r)
                gene_rows.extend(g)
                profiles.update(p)
        if do_e3:
            wave.write_csv(output / "tables/table_v3_highres_e3.csv", rows)
            if gene_rows:
                wave.write_csv(output / "tables/table_v3_highres_e3_per_gene.csv", gene_rows)
            macro = donor_macro_e3(rows)
            if macro:
                wave.write_csv(output / "tables/table_v3_highres_e3_donor_macro.csv", macro)
            candidate = [r for r in rows if r["arm"] == E3_ARMS[-1]]
            scored = [r for r in candidate if r["Conditional_NLL"] is not None]
            report["stages"][STAGES[1]] = dict(rows=len(rows), target_counts=profiles,
                                              scored_query_regimes=len(scored),
                                              strictly_better_query_regimes=sum(
                                                  r["strictly_better_than_shared"] for r in scored),
                                              all_strictly_better=len(scored) == len(candidate) and
                                              all(r["strictly_better_than_shared"] for r in scored))
            wave.progress(STAGES[1], "all", E3_ARMS[-1], "conditional NLL comparison", device,
                          args.started, scored=len(scored), queries=len(candidate),
                          strictly_better=report["stages"][STAGES[1]]["strictly_better_query_regimes"])
    if do_roi:
        report["stages"][STAGES[2]] = roi_stage(args, device)
    report["elapsed_seconds"] = time.perf_counter() - args.started
    wave.save_json(output / "summary.json", report)
    lines = ["# Wave 2 Frontier", "", "## Assumptions & Choices", "", "| Choice | Protocol |",
             "| --- | --- |"]
    lines.extend(f"| {key} | {value} |" for key, value in ASSUMPTIONS.items())
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    wave.progress(args.stage, "all", "all", report["evidence_mode"], device, args.started,
                  output=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--work-root", type=Path, default=ROOT / "work/tmp")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    args.started = time.perf_counter()
    args.work_root = args.work_root.resolve()
    args.data_root = args.data_root.resolve()
    if args.output_dir is None:
        suffix = "paradigm_v3_frontier_smoke" if args.smoke_synthetic else "paradigm_v3_frontier"
        args.output_dir = ROOT / "results" / suffix
    args.output_dir = args.output_dir.resolve()
    protected = (ROOT / "data").resolve()
    if any(p.is_relative_to(protected) for p in (args.work_root, args.output_dir)):
        parser.error("--work-root and --output-dir must be outside protected data/")
    device = torch.device(args.device or ("cpu" if args.smoke_synthetic else "cuda"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 2
    torch.set_num_threads(1 if args.smoke_synthetic else min(torch.get_num_threads(), 16))
    torch.manual_seed(args.seed)
    args.work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frontier-", dir=args.work_root) as directory:
        run(args, device, Path(directory))


if __name__ == "__main__":
    main()

