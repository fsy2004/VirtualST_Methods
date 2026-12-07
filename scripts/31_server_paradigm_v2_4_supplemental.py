"""Run the VirtualST v2.4 supplemental experiments on frozen server assets."""

import argparse
import csv
import importlib.util
import io
import os
import re
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
S1 = "s1_p1_p2_joint_e3"
S2 = "s2_real_xenium_beta_v2"
S3 = "s3_ablation_matrix"
S4 = "s4_biology_and_fig_exports"
STAGES = (S1, S2, S3, S4)
ALPHA = "Alpha_v2.3_Unified"
V1 = "Alpha_v1"
DIRECT = "UnbalancedDirectSoftmax"
UNIFORM = "Uniform_Split"
SHUFFLED = "ShuffledDescriptor_E3"
FULL = "Full_Alpha_v2.3_Unified"
TEMPS = (0., .25, .5, .75, 1.)
GAMMAS = (0., .25, .5, 1.)
P1_METRICS = ("Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM", "SVR", "Max_Conservation_Err")
LOWER = {"Multinomial_NLL", "Max_Conservation_Err", "total_mse", "moran_abs_err"}
LADDER = ("L1_Raw_PCA512_Ridge", "L2_DeStained_PCA512_Ridge", "L3_DeStained_Full46k_Ridge",
          "L4_FixedK6_Separate_Bilateral", "L5_PhysRadius_NestedRKHS")
SPOT_BASELINES = ("DualFM_Ridge", "DualFM_RidgeSmooth", "DualFM_MLP")
KNOCKOUTS = (FULL, "No_Nonlinear_BudgetHead", "No_Seen_Residual", "No_Nonlinear_ChildProgram",
             "No_Area_Temp_Scaling", "No_Learned_Budgets")

spec = importlib.util.spec_from_file_location("_virtualst_server_unified_v24",
                                             REPO / "scripts/30_server_paradigm_v2_unified.py")
unified = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = unified
spec.loader.exec_module(unified)

ASSUMPTIONS = {
    "Inference": "Frozen optical features and geometry only for Alpha and spot inference. Beta additionally "
                 "uses Xenium-provided cell masks/areas as an explicit segmentation input.",
    "Alpha panels": "Source-training log1p native child count variance within the atlas intersection. "
                    "S1 uses a fixed panel and spatial split across seeds, with 100/12 genes (real/smoke) and "
                    "30/4 masked per seed. S3/S4 use 32/12 seen genes.",
    "Alpha geometry and split": "Unified complete HD and occupied Xenium 4x4 pooling, fixed optical lattice. "
                               "Source-only 20% spatial-block validation. Regime A trains 256 to 64 µm with a "
                               "source-fitted optical prior and tests 64 to 16 µm. Regime B trains 64 to 16 µm.",
    "Alpha root": "Seen log1p counts are projected via descriptor ridge 2. Source-standardized parent H&E "
                  "predicts programs by optical ridge selected on source validation. Clamp expm1 mass "
                  "to [1e-4, 14]. All arms share the same FP64 parent mass.",
    "Alpha training": "AdamW lr 0.003, weight decay 0.01, multinomial allocation loss, 64 parents per batch. "
                      "Regime A uses a 0.005 optical area KL penalty where a learned budget exists.",
    "Alpha scoring": "Measured complete-support parents, proportion-based unified metrics and paired 4x4 "
                     "parent-grid macro-blocks within each target and seed. SD uses n-1 and seeds are "
                     "summarized within section. P-values are nominal and spatial blocks share a section.",
    "Replicate identity": "Xenium breast rep2 is a same-donor held section. Oliveira p2 and native Visium HD CRC "
                          "share a held donor. Xenium lung is cross-organ and donor-disjoint.",
    "Beta ROI and area": "Nearest assayed cells to the centroid of the densest cached tile, using registered "
                         "centroid locations only. Missing/degenerate area uses the ROI median positive area.",
    "Beta fit": "Source-only optical standardization, atlas pseudobulk spectra and signed loading programs. "
                "Full-batch log1p MSE AdamW (lr 0.003, decay 0.01) with count-scale intercept initialization. "
                "Niche competence uses fixed signed atlas projections of optical mixtures, "
                "weighted sender polygon area and a 40 µm radius capped at 12 neighbors.",
    "Beta nuisance and controls": "FP64 QR and Schur complement of the anchor-normalized log-mass Jacobian "
                                  "against per-gene [1,x,y], with ridge 1. Rewire preserves endpoint degree, "
                                  "source-defined area/density strata and true distance bins. Intensive arm refits "
                                  "both stages at constant 100 µm².",
    "Beta audits": "Fragmentation holds external niche exposure fixed and checks origin exclusion separately. "
                   "Warp measures a modeled affine coordinate artifact and a finite H&E tile lookup perturbation "
                   "against a measured RNA boundary signal. Only the fitted nuisance span has exact protection.",
    "Spot ladder": "Frozen Job 2 partitions (seed 42), panels and source-only unified tuning. L1/L2 share "
                   "the L3 slide-level term and ridge penalty on donor-weighted, feature-normalized PCA-512 "
                   "scores. L4 fits independent fixed-K6 low/high targets with the common level term and L3 "
                   "penalty. L5 is the nested physical kernel with its unified source-tuned settings.",
    "Markers": "Exploratory selection by held-section Within_PCC among measured HGNC-mapped genes from "
               "frozen predictions. HD uses bin-0 corner as the physical origin. Xenium uses the cache "
               "receipt origin in the Xenium physical frame.",
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--work-root", type=Path, default=REPO / "work/tmp")
    parser.add_argument("--data-root", type=Path, default=REPO.parent)
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/paradigm_v2_4_supplemental")
    parser.add_argument("--v24-results-dir", type=Path, default=REPO / "results/paradigm_v2_4_server")
    parser.add_argument("--smoke-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-hd-parents", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2**32 - 3 or args.max_hd_parents < 0:
        parser.error("Expected a nonnegative HD cap and three consecutive uint32 seeds")
    return args


def load_dependencies():
    global np, torch, alpha, beta, bilateral
    np, torch = unified.np, unified.torch
    from virtualst.paradigm import alpha_balanced_field as alpha
    from virtualst.paradigm import beta_cell_niche_field as beta
    from virtualst.paradigm import multiscale_bilateral_field as bilateral


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty publication table: {path}")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    unified.atomic_text(path, output.getvalue())


def table(args, name, rows):
    write_csv(args.output_dir / "tables" / (name + ".csv"), rows)


def batches(indices, size=64):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def describe_counts(y):
    return {"shape": list(y.shape), "zero_fraction": float(np.mean(y == 0)),
            "panel_sum_quantiles": np.quantile(y.sum(-1), [0, .5, .99, 1]).tolist()}


def rank_panel(atlas, native, mapping, n, size):
    """Stream source counts into a sparse child × candidate matrix to rank variance."""
    common = np.intersect1d(atlas[0], native.genes)
    columns = {gene: i for i, gene in enumerate(common)}
    gene_map = np.asarray([columns.get(gene, -1) for gene in native.genes], dtype=np.int32)
    raw_map = np.full(len(native.indices), -1, dtype=np.int32)
    valid = native.indices >= 0
    raw_map[valid] = mapping[native.indices[valid]]
    parts = []
    with unified.h5py.File(native.matrix) as handle:
        matrix = handle["matrix"]
        indptr = matrix["indptr"][:].astype(np.int64)
        for start in range(0, len(raw_map), 4096):
            end = min(start + 4096, len(raw_map))
            if not (raw_map[start:end] >= 0).any():
                continue
            first, last = indptr[start], indptr[end]
            col = gene_map[matrix["indices"][first:last]]
            row = np.repeat(raw_map[start:end], np.diff(indptr[start:end + 1]))
            keep = (col >= 0) & (row >= 0)
            values = matrix["data"][first:last][keep]
            if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
                raise ValueError(f"{native.matrix}: invalid native molecule counts")
            parts.append((row[keep], col[keep], values))
    if not parts or not len(common):
        raise ValueError(f"{native.matrix}: no atlas-matched source observations")
    rows, cols, y = (np.concatenate(values) for values in zip(*parts))
    del parts
    sparse_y = unified.sparse.coo_matrix((y.astype(np.float64), (rows, cols)), shape=(n, len(common))).tocsc()
    del rows, cols, y
    np.log1p(sparse_y.data, out=sparse_y.data)
    mean = np.asarray(sparse_y.sum(axis=0)).ravel() / n
    np.square(sparse_y.data, out=sparse_y.data)
    variance = np.asarray(sparse_y.sum(axis=0)).ravel() / n - mean**2
    order = np.argsort(-variance, kind="stable")
    panel = common[order[variance[order] > 1e-12][:size]].tolist()
    if len(panel) != size:
        raise ValueError(f"{native.matrix}: {len(panel)} of {size} source-variable genes available")
    return panel


def atlas_data(state, key):
    if key not in state.atlas_data:
        state.atlas_data[key] = unified.atlas_pseudobulk(
            state.atlases[key], state.guided, {item.donor for item in state.highres.values()})
    return state.atlas_data[key]


def lattice_groups(item, seed, limit, *, source=False, regime=""):
    """Return optical child indices and the unified parent-block split."""
    rng = np.random.default_rng(seed)
    hd = item.family == "hd"
    groups = list(unified.groups_on_grid(item.grid, complete=hd).values())
    roots = np.concatenate([root for root, _ in groups])
    if not source:
        return [(root[ids], child[ids], None) for root, child in groups
                for ids in [unified.capped(np.arange(len(root)), limit if hd else 0, rng)]]
    if hd:
        block, parent = unified.groups_on_grid(roots, complete=True)[16]
        training = unified.fit_validation_masks(block, rng, spatial_blocks=False)
        if regime == "Regime_A":
            groups = [(block, parent)]
        else:
            lookup = unified.grid_join(block, roots // 4)
            fit_64 = np.ones(len(roots), dtype=bool)
            fit_64[lookup >= 0] = training[lookup[lookup >= 0]]
            training = fit_64
    else:
        training = unified.fit_validation_masks(roots, rng, spatial_blocks=True)
    result = []
    offset = 0
    for root, child in groups:
        fit = training[offset:offset + len(root)]
        ids = np.r_[unified.capped(np.flatnonzero(fit), limit if hd else 0, rng),
                    unified.capped(np.flatnonzero(~fit), limit if hd else 0, rng)]
        result.append((root[ids], child[ids], fit[ids]))
        offset += len(root)
    return result


def pooled(optical, rows):
    return unified.pool_highres(optical, rows)


@dataclass
class AlphaSource:
    item: object
    atlas: tuple
    panel: list
    optical: object
    groups: list
    counts: object
    regime: str


def prepare_alpha(args, state, item, seed, regime, panel_size, optical=None, native=None):
    atlas = atlas_data(state, "crc" if item.family == "hd" else "wu2021")
    if optical is None:
        optical = unified.highres_features(item, torch.device("cpu"))
    if native is None:
        native = unified.native_index(item, state.crosswalk)
    groups = lattice_groups(item, seed, args.max_hd_parents, source=True, regime=regime)
    map_child = np.arange(len(item.grid))
    if regime == "Regime_A":
        _, fine = unified.groups_on_grid(item.grid, complete=True)[16]
        map_child = np.full(len(item.grid), -1)
        map_child[fine] = np.arange(len(fine))[:, None]
        optical = pooled(optical, fine)
    train_children = np.unique(np.concatenate([child[fit].ravel() for _, child, fit in groups]))
    train_map = np.full(len(optical), -1)
    train_map[train_children] = np.arange(len(train_children))
    mapping = np.full(len(map_child), -1)
    linked = map_child >= 0
    mapping[linked] = train_map[map_child[linked]]
    panel = rank_panel(atlas, native, mapping, len(train_children), panel_size)
    used = np.unique(np.concatenate([child.ravel() for _, child, _ in groups]))
    compact = np.full(len(optical), -1)
    compact[used] = np.arange(len(used))
    mapping[linked] = compact[map_child[linked]]
    counts, _ = unified.native_panel_counts(native, panel, mapping, len(used))
    if len(used) < len(optical):
        optical = optical[used]
    groups = [(root, compact[child], fit) for root, child, fit in groups]
    return AlphaSource(item, atlas, panel, optical, groups, counts, regime)


@dataclass
class AlphaFit:
    source: AlphaSource
    descriptor: object
    seen: object
    anchors: object
    seen_gene_index: object
    ridge: tuple
    mean: object
    scale: object
    models: dict
    calibration: dict
    provenance: dict

    def standardize(self, x):
        return (x.to(self.mean) - self.mean) / self.scale

    def log_mass(self, x, descriptor):
        programs = unified.ridge_predict(self.ridge, x).double()
        # Each descriptor contraction has the same reduction axis under insertion.
        return (programs.unsqueeze(-2) * descriptor.double()).sum(-1)

    def mass(self, x, descriptor):
        return self.log_mass(x.mean(1), descriptor).expm1().clamp(1e-4, 14.)

    def prior(self, x, descriptor):
        if self.source.regime == "Regime_A":
            logs = self.log_mass(x, descriptor)
            return (logs - logs.mT.contiguous().mean(-1).unsqueeze(-2)).clamp(-2., 2.)
        return None


def alpha_root(args, source, seed, device, holdout):
    descriptor, _ = unified.atlas_programs([source.atlas], source.panel, seed, device)
    rng = np.random.default_rng(seed)
    n = len(descriptor)
    held = np.sort(rng.choice(n, holdout, replace=False))
    anchors = torch.ones(n, dtype=torch.bool, device=device)
    anchors[held] = False
    seen = anchors.nonzero(as_tuple=True)[0]
    seen_gene_index = torch.full((n,), -1, device=device, dtype=torch.long)
    seen_gene_index[seen] = torch.arange(len(seen), device=device)
    seen_descriptor = descriptor[seen].double()
    projection = torch.linalg.solve(seen_descriptor.T @ seen_descriptor
                                    + 2 * torch.eye(descriptor.shape[1], device=device, dtype=torch.float64),
                                    seen_descriptor.T)
    # Only index seen count columns before constructing any optical regression target.
    source_seen = torch.from_numpy(source.counts[:, seen.cpu().numpy()])
    if source.regime == "Regime_A":
        # Fit the root on 64 µm labels and reserve whole 256 µm macro-blocks
        # for validation, matching the unified coarse-supervision geometry.
        counts = torch.cat([source_seen[child.ravel()] for _, child, _ in source.groups]).to(device)
        x = torch.cat([source.optical[child.ravel()] for _, child, _ in source.groups]).to(device)
        fit = np.concatenate([np.repeat(training, child.shape[1]) for _, child, training in source.groups])
    else:
        counts = torch.cat([source_seen[child].sum(1) for _, child, _ in source.groups]).to(device)
        x = torch.cat([pooled(source.optical, child) for _, child, _ in source.groups]).to(device)
        fit = np.concatenate([training for _, _, training in source.groups])
    program_targets = counts.double().log1p() @ projection.T
    grid = (10., 100.) if args.smoke_synthetic else unified.RIDGE_GRID
    x_train = x[fit]
    mean, scale = x_train.mean(0), x_train.std(0, correction=0).clamp_min(1e-5)
    x_train.sub_(mean).div_(scale)
    valid = (x[~fit] - mean) / scale
    weights = x_train.new_ones((len(x_train), 1))
    candidates = [(float((unified.ridge_predict(ridge, valid) - program_targets[~fit]).square().mean()),
                   penalty, ridge)
                  for penalty, ridge in unified.ridge_path(x_train, program_targets[fit], weights, grid)]
    mse, penalty, ridge = min(candidates, key=lambda row: row[0])
    provenance = {"source": source.item.name, "source_donor": source.item.donor, "atlas": source.atlas[2],
                  "regime": source.regime, "panel": source.panel, "seen": seen.cpu().tolist(),
                  "unseen": held.tolist(), "root_fit_rows": int(fit.sum()), "seed": seed,
                  "root_val_rows": int((~fit).sum()), "feature_width": x.shape[1],
                  "allocation_fit_parents": sum(int(training.sum()) for _, _, training in source.groups),
                  "ridge_penalty": penalty, "validation_program_mse": mse,
                  "source_fit_counts": describe_counts(counts[fit].cpu().numpy())}
    return AlphaFit(source, descriptor, seen, anchors, seen_gene_index, ridge, mean, scale, {}, {}, provenance)


def alpha_model(fit, arm, gamma):
    width, d, n = len(fit.mean), fit.descriptor.shape[1], len(fit.seen)
    nn = torch.nn
    if arm == DIRECT:
        model = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, n))
    elif arm == V1:
        model = alpha.ConservativeGeneAllocationField(width, width, d)
    else:
        model = alpha.BalancedAllocationField(
            width, width, d, hidden_dim=None if arm == "No_Nonlinear_ChildProgram" else 64,
            seen_genes=0 if arm == "No_Seen_Residual" else n, learn_budgets=arm != "No_Learned_Budgets",
            row_relaxation=gamma, query_scorer=alpha.ResidualGeneQueryScorer(d, 16, canonicalize=True))
        if arm == "No_Nonlinear_BudgetHead":
            model.budget_head = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(model.budget_head.weight)
        if arm == "No_Nonlinear_ChildProgram":
            # Keep the same seen residual MLP so the program/budget knockout changes only those heads.
            model.seen_residual_head = model._child_mlp(width, 64, n)
            nn.init.zeros_(model.seen_residual_head[-1].weight)
            nn.init.zeros_(model.seen_residual_head[-1].bias)
    return model.to(fit.mean.device)


def alpha_inputs(fit, model, x, descriptor, anchors, index):
    local = fit.prior(x, descriptor)
    logits = model.compute_raw_logits(x, descriptor, anchors, local_prior_logits=local, seen_gene_index=index)
    log_area = logits.new_zeros(x.shape[:2])
    if model.budget_head is not None:
        log_area = model.budget_head(x).squeeze(-1).double()
    if local is not None:
        log_area = log_area + alpha.prior_child_area_from_logits(local[..., anchors]).log()
    return logits, log_area


def allocate(fit, arm, model, x, parent_mass, descriptor, anchors, index, temperature, gamma):
    if arm == DIRECT:
        return parent_mass[:, None] * model(x).double().softmax(dim=1)
    if arm == V1:
        area = parent_mass.new_ones(x.shape[:2])
        return model.allocate_children(parent_mass, x, area, descriptor, anchors, anchors.new_ones(len(x)))
    if arm != "No_Area_Temp_Scaling":
        local = fit.prior(x, descriptor)
        area = (parent_mass.new_ones(x.shape[:2]) if local is None
                else alpha.prior_child_area_from_logits(local[..., anchors]))
        return model(parent_mass, x, area, descriptor, anchors, anchors.new_ones(len(x)),
                     local_prior_logits=local, seen_gene_index=index, temperature=temperature,
                     row_relaxation=gamma)
    # The existing forward always scales area when temperature differs from 1.
    # Match the calibrator's scale_area_with_temp=False path explicitly.
    raw, log_area = alpha_inputs(fit, model, x, descriptor, anchors, index)
    logits = raw * temperature
    log_share = log_area.log_softmax(1)
    columns = anchors.nonzero(as_tuple=True)[0]
    support = torch.ones_like(parent_mass, dtype=torch.bool)
    prices, _ = alpha._anchor_prices(logits, parent_mass, log_share.exp(), columns, support, gamma)
    scores = logits if gamma == 1 else logits + log_share[..., None]
    return parent_mass[:, None] * (scores + prices[..., None]).mT.contiguous().softmax(-1).mT


def source_batches(fit, training, rng=None):
    for _, child, train in fit.source.groups:
        ids = np.flatnonzero(train == training)
        if rng is not None:
            ids = rng.permutation(ids)
        for rows in batches(ids):
            children = child[rows]
            x = fit.standardize(fit.source.optical[children])
            y = fit.source.counts[children[..., None], fit.seen.cpu().numpy()]
            yield x, torch.as_tensor(y, device=x.device, dtype=torch.float64)


def calibrate_alpha(fit, arm, model, descriptor, anchors, index, gammas):
    # Sum exact per-parent validation NLLs across bounded batches for each grid point.
    grid = list(product(TEMPS, gammas))
    totals = dict.fromkeys(grid, 0.)
    n = 0
    with torch.no_grad():
        for x, y in source_batches(fit, False):
            m = fit.mass(x, descriptor)
            logits, log_area = alpha_inputs(fit, model, x, descriptor, anchors, index)
            for temperature, gamma in grid:
                _, _, nll = alpha.calibrate_allocation_hyperparams(
                    y, m, logits, log_area.exp(), anchors, temp_grid=(temperature,),
                    relaxation_grid=(gamma,), scale_area_with_temp=arm != "No_Area_Temp_Scaling")
                totals[temperature, gamma] += len(x) * nll
            n += len(x)
    temperature, gamma = min(grid, key=totals.get)
    return {"temperature": temperature, "row_relaxation": gamma, "source_validation_nll": totals[
            temperature, gamma] / n, "n_validation": n}


def train_alpha(args, fit, arms, seed):
    descriptor = fit.descriptor[fit.seen]
    anchors = fit.anchors[fit.seen]
    index = fit.seen_gene_index[fit.seen]
    epochs = 1 if args.smoke_synthetic else 6
    for arm, fixed_gamma in arms.items():
        gamma = .25 if fixed_gamma is None else fixed_gamma
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = alpha_model(fit, arm, gamma)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        for _ in range(epochs):
            for x, y in source_batches(fit, True, rng):
                m = fit.mass(x, descriptor)
                pred = allocate(fit, arm, model, x, m, descriptor, anchors, index, 1., gamma)
                loss = -(y * (pred / m[:, None]).clamp_min(1e-300).log()).sum() / y.sum().clamp_min(1.)
                if fit.source.regime == "Regime_A" and getattr(model, "budget_head", None) is not None:
                    area = alpha.prior_child_area_from_logits(fit.prior(x, descriptor))
                    loss = loss + .005 * alpha.budget_kl_penalty(model.budget_head(x).squeeze(-1), area)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        fit.models[arm] = model.eval()
        calibration = {"temperature": 1., "row_relaxation": 1.}
        if arm not in (V1, DIRECT):
            calibration = calibrate_alpha(fit, arm, model, descriptor, anchors, index,
                                          GAMMAS if fixed_gamma is None else (fixed_gamma,))
        fit.calibration[arm] = {**calibration, "training_epochs": epochs, "training_row_relaxation": gamma}


def alpha_predictions(fit, optical, shuffled, audit=False):
    x = fit.standardize(optical)
    mass = fit.mass(x, fit.descriptor)
    d, a, idx = fit.descriptor, fit.anchors, fit.seen_gene_index
    # Append query descriptors after the frozen anchor panel in the actual API
    # call, then restore the original panel order for scoring and exports.
    order = torch.cat((fit.seen, (~a).nonzero(as_tuple=True)[0]))
    restore = order.argsort()
    ordered_mass, ordered_d, ordered_a, ordered_idx = mass[:, order], d[order], a[order], idx[order]
    predictions = {}
    for arm, model in fit.models.items():
        calibration = fit.calibration[arm]
        if arm == DIRECT:
            predictions[arm] = allocate(fit, arm, model, x, mass[:, fit.seen], d[a], a[a], idx[a], 1., 1.)
        else:
            p = allocate(fit, arm, model, x, ordered_mass, ordered_d, ordered_a, ordered_idx,
                         calibration["temperature"], calibration["row_relaxation"])
            predictions[arm] = p[..., restore]
    predictions[UNIFORM] = mass[:, None].expand(-1, x.shape[1], -1) / x.shape[1]
    difference = 0.
    if shuffled is not None:
        c = fit.calibration[ALPHA]
        model = fit.models[ALPHA]
        predictions[SHUFFLED] = allocate(fit, ALPHA, model, x, ordered_mass, shuffled[order], ordered_a,
                                        ordered_idx, c["temperature"], c["row_relaxation"])[..., restore]
        if audit:
            seen_mass = fit.mass(x, d[a])
            if float((mass[..., a] - seen_mass).abs().max()) > 1e-12:
                raise FloatingPointError("E3 parent mass drifted beyond FP64 GEMM tolerance")
            seen_only = allocate(fit, ALPHA, model, x, mass[..., a], d[a], a[a], idx[a],
                                 c["temperature"], c["row_relaxation"])
            difference = float((predictions[ALPHA][..., a] - seen_only).abs().max())
            if difference > 1e-12:
                raise FloatingPointError(f"Alpha E3 anchor insertion changed mass by {difference}")
            if float((predictions[ALPHA][..., a] - predictions[SHUFFLED][..., a]).abs().max()) > 1e-12:
                raise FloatingPointError("Shuffling the E3 descriptors changed seen allocations")
    return predictions, mass, difference


def target_grid(args, state, item, seed, panel):
    groups = lattice_groups(item, seed, args.max_hd_parents)
    used = np.unique(np.concatenate([child.ravel() for _, child, _ in groups]))
    mapping = np.full(len(item.grid), -1)
    mapping[used] = np.arange(len(used))
    native = unified.native_index(item, state.crosswalk)
    counts, measured = unified.native_panel_counts(native, panel, mapping, len(used))
    coverage = np.bincount(native.indices[native.indices >= 0], minlength=len(item.grid)) > 0
    coordinates = (item.grid[:, ::-1] + .5) * item.info["footprint_um"]
    if item.family == "xenium":
        coordinates += np.asarray(item.info["origin_xy_um"])
    return SimpleNamespace(groups=groups, mapping=mapping, counts=counts, measured=measured,
                           coverage=coverage, xy_um=coordinates)


def score_update(acc, pred, y, mass, columns, xy, block):
    # Keep the unified proportion metrics, with additional block SVR/conservation.
    if not columns.any():
        return
    acc.update(pred, y, mass, columns, xy, block)
    acc.parent_pred.clear()
    acc.parent_target.clear()
    error = np.abs(pred[..., columns].sum(1) - mass[:, columns])
    np.maximum.at(acc.conservation_blocks, block, error.max(1))


def group_metrics(acc):
    values = {key: acc.sums[key] / acc.weights[key] if acc.weights[key] else None
              for key in P1_METRICS[:-1]}
    return {**values, "Max_Conservation_Err": acc.conservation}


def score_alpha(args, fit, item, target, optical, seed, *, e3=False, marker_symbols=None):
    roots = np.concatenate([root for root, _, _ in target.groups])
    blocks = np.unique(roots // 4, axis=0)
    seen = fit.anchors.cpu().numpy()
    strata = {"Seen": seen, "Unseen_E3": ~seen} if e3 else {"Seen": seen}
    shuffled = None
    if e3:
        shuffled = fit.descriptor.clone()
        held = np.flatnonzero(~seen)
        perm = np.random.default_rng(seed + 13).permutation(len(held))
        if np.array_equal(perm, np.arange(len(held))):
            perm = np.roll(perm, 1)
        shuffled[held] = fit.descriptor[held[perm]]
    scores = {group: {} for group in strata}
    conservation = defaultdict(float)
    difference = 0.
    marker_score = np.zeros(len(seen))
    marker_n = np.zeros(len(seen), dtype=np.int64)
    gene_stats = {}
    n_scored = np.zeros(len(blocks), dtype=np.int64)
    with torch.no_grad():
        for root, child, _ in target.groups:
            for rows in batches(np.arange(len(child))):
                siblings = child[rows]
                raw, mass, delta = alpha_predictions(fit, optical[siblings], shuffled, audit=e3)
                difference = max(difference, delta)
                mass_array = mass.cpu().numpy()
                predictions = {arm: value.cpu().numpy() for arm, value in raw.items()}
                for group, selector in strata.items():
                    for arm, pred in predictions.items():
                        if arm == DIRECT and group == "Unseen_E3":
                            continue
                        target_mass = mass_array[:, selector]
                        pred = pred if arm == DIRECT else pred[..., selector]
                        error = float(np.abs(pred.sum(1) - target_mass).max())
                        conservation[group, arm] = max(conservation[group, arm], error)
                covered = target.coverage[siblings].all(1)
                if not covered.any():
                    continue
                siblings = siblings[covered]
                block = unified.grid_join(blocks, root[rows][covered] // 4)
                np.add.at(n_scored, block, 1)
                y = target.counts[target.mapping[siblings]]
                m = mass_array[covered]
                if marker_symbols is not None:
                    p = predictions[ALPHA][covered] / m[:, None]
                    valid = (y.var(1) > 0) & target.measured
                    marker_score += np.where(valid, unified.metrics.corr(p, y, axis=1), 0).sum(0)
                    marker_n += valid.sum(0)
                for group, selector in strata.items():
                    for arm, prediction in predictions.items():
                        if arm == DIRECT and group == "Unseen_E3":
                            continue
                        if arm not in scores[group]:
                            acc = unified.ParentScores(len(blocks))
                            acc.block_sums["SVR"] = np.zeros(len(blocks))
                            acc.block_weights["SVR"] = np.zeros(len(blocks), dtype=np.int64)
                            acc.conservation_blocks = np.zeros(len(blocks))
                            scores[group][arm] = acc
                        cols = selector & target.measured
                        p = prediction[covered]
                        if arm == DIRECT:
                            score_update(scores[group][arm], p, y[..., seen], m[:, seen], cols[seen],
                                         target.xy_um[siblings], block)
                        else:
                            score_update(scores[group][arm], p[..., selector], y[..., selector], m[:, selector],
                                         cols[selector], target.xy_um[siblings], block)
                        gene = cols[seen] if arm == DIRECT else cols
                        values = y[..., seen] if arm == DIRECT else y
                        r = unified.metrics.corr(p[..., gene], values[..., gene], axis=1)
                        variable = values[..., gene].var(1) > 0
                        sums, support = gene_stats.setdefault((group, arm), (
                            np.zeros(int(cols.sum())), np.zeros(int(cols.sum()), dtype=np.int64)))
                        sums += np.where(variable, r, 0.).sum(0)
                        support += variable.sum(0)
    if not n_scored.sum():
        raise ValueError(f"{item.name}: no fully assayed parent groups")
    by_group = {}
    for group, arms in scores.items():
        paired_rows = {
            ",".join(map(str, blocks[i])): {
                arm: {**acc.block_summary(i), "Max_Conservation_Err": float(acc.conservation_blocks[i])}
                for arm, acc in arms.items()} for i in np.flatnonzero(n_scored)}
        comparisons = ((V1, SHUFFLED) if group == "Unseen_E3" else (DIRECT, V1)) if e3 else ()
        measured = (strata[group] & target.measured)
        if not measured.any():
            raise ValueError(f"{item.name}: no measured genes in {group}")
        for arm, acc in arms.items():
            acc.conservation = conservation[group, arm]
        by_group[group] = {
            "scores": {arm: group_metrics(acc) for arm, acc in arms.items()},
            "measured_genes": np.asarray(fit.source.panel)[measured].tolist(),
            "gene_within_pcc": {arm: [float(total / n) if n else None for total, n in
                                     zip(*gene_stats[group, arm])] for arm in arms},
            "paired_wilcoxon": {
                baseline: unified.paired_comparison(paired_rows, ALPHA, baseline, P1_METRICS, LOWER, seed,
                                                   200 if args.smoke_synthetic else 10_000)
                for baseline in comparisons},
        }
        if any(row["Max_Conservation_Err"] >= 1e-9 for row in by_group[group]["scores"].values()):
            raise FloatingPointError(f"{item.name}: parent mass conservation failed for {group}")
    result = {"donor": item.donor, "same_source_donor": item.donor == fit.source.item.donor,
              "groups": by_group, "max_abs_diff": difference, "scored_parents": int(n_scored.sum()),
              "spatial_blocks": int(np.count_nonzero(n_scored)),
              "target_counts": describe_counts(target.counts[:, target.measured])}
    if e3:
        result["unseen_e3"] = {DIRECT: "structurally_unsupported"}
    if marker_symbols is not None:
        rank = np.divide(marker_score, marker_n, out=np.full(len(seen), -np.inf), where=marker_n > 0)
        eligible = [i for i in np.argsort(-rank, kind="stable")
                    if np.isfinite(rank[i]) and fit.source.panel[i] in marker_symbols]
        if len(eligible) < 6:
            raise ValueError(f"{item.name}: fewer than six variable HGNC-mapped markers")
        result["markers"] = export_markers(args, fit, item, target, optical, eligible[:6], rank, marker_symbols)
    return result


def export_markers(args, fit, item, target, optical, columns, scores, symbols):
    genes = [fit.source.panel[i] for i in columns]
    arms = (ALPHA, DIRECT, V1, UNIFORM)
    chunks = defaultdict(list)
    with torch.no_grad():
        for root, child, _ in target.groups:
            for rows in batches(np.arange(len(child))):
                rows = rows[target.coverage[child[rows]].all(1)]
                if not len(rows):
                    continue
                siblings = child[rows]
                predictions, _, _ = alpha_predictions(fit, optical[siblings], None)
                chunks["coords_um"].append(target.xy_um[siblings.ravel()])
                chunks["parent_ids"].append(np.repeat(unified.grid_key(root[rows]), siblings.shape[1]))
                chunks["ground_truth"].append(target.counts[target.mapping[siblings]][..., columns].reshape(-1, 6))
                for arm in arms:
                    chunks[arm].append(predictions[arm][..., columns].cpu().numpy().reshape(-1, 6))
    arrays = {key: np.concatenate(parts) for key, parts in chunks.items()}
    directory = args.output_dir / "fig_exports"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{item.name}_markers.npz", **arrays,
                        x_um=arrays["coords_um"][:, 0], y_um=arrays["coords_um"][:, 1],
                        gene_ids=np.asarray(genes), gene_symbols=np.asarray([symbols[g] for g in genes]))
    return [{"section": item.name, "donor": item.donor, "regime": fit.source.regime, "rank": rank,
             "gene_id": g, "hgnc_symbol": symbols[g], "Within_PCC": float(scores[i]),
             "children": len(arrays["parent_ids"])}
            for rank, (g, i) in enumerate(zip(genes, columns), 1)]


def seed_summary(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return {"mean": float(np.mean(finite)) if finite else None,
            "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else None, "n_seeds": len(finite)}


def s1_joint(args, state):
    runs, flat, paired = [], defaultdict(list), []
    for names, regime in ((unified.HD[:3], "Regime_B"), (unified.XENIUM, "Xenium")):
        source_item = state.highres[names[0]]
        source_optical = unified.highres_features(source_item, torch.device("cpu"))
        native = unified.native_index(source_item, state.crosswalk)
        source = prepare_alpha(args, state, source_item, args.seed, regime, 12 if args.smoke_synthetic else 100,
                               source_optical, native)
        fits = []
        for seed in range(args.seed, args.seed + (2 if args.smoke_synthetic else 3)):
            print(f"S1 {source_item.name} seed={seed}", flush=True)
            fit = alpha_root(args, source, seed, state.device, 4 if args.smoke_synthetic else 30)
            train_alpha(args, fit, dict.fromkeys((ALPHA, V1, DIRECT)), seed)
            fit.source = replace(source, optical=None, groups=[], counts=None)
            fits.append((seed, fit))
        del source, source_optical
        for name in names[1:]:
            item = state.highres[name]
            if item.name != "xenium_breast_rep2":
                unified.assert_disjoint([source_item.donor], [item.donor])
            optical = unified.highres_features(item, torch.device("cpu"))
            for seed, fit in fits:
                if seed == args.seed:
                    target = target_grid(args, state, item, args.seed, fit.source.panel)
                result = score_alpha(args, fit, item, target, optical, seed, e3=True)
                runs.append({"source": fit.provenance, "calibration": fit.calibration, "section": name, **result})
                for group, details in result["groups"].items():
                    for arm, metrics in details["scores"].items():
                        for metric, value in metrics.items():
                            flat[(name, item.donor, group, arm, metric)].append(value)
                    for other, metrics in details["paired_wilcoxon"].items():
                        for metric, stats in metrics.items():
                            paired.append({"section": name, "donor": item.donor, "gene_group": group, "arm": ALPHA,
                                           "metric": metric, "row_type": "paired_spatial_block", "baseline": other,
                                           "seed": seed, **stats})
            del optical
    summary = [{"section": name, "donor": donor, "gene_group": group, "arm": arm, "metric": metric,
                "row_type": "seed_summary", **seed_summary(values)}
               for (name, donor, group, arm, metric), values in flat.items()]
    table(args, "table_s1_p1p2_joint_e3", summary + paired)
    return {"runs": runs, "summary": summary, "max_abs_diff": max(row["max_abs_diff"] for row in runs)}


def cell_tile_lookup(item, xy_um):
    from virtualst.server.geometry_warp import transform_points

    pixel_size = item.info["xenium_pixel_um"]
    matrix = np.asarray(item.info["he_to_xenium_px"], dtype=float)
    # Transform the fixed optical tile centers into the same frame as cell centroids.
    optical_centers = np.load(item.path / "xy.npy", allow_pickle=False)
    registered = transform_points(matrix, optical_centers) * pixel_size
    origin = np.asarray(item.info["origin_xy_um"])
    width = item.info["footprint_um"]
    expected = origin + width * (item.grid[:, ::-1] + .5)
    if not np.allclose(registered, expected, rtol=0, atol=1e-7):
        raise ValueError(f"{item.name}: inconsistent tile-to-Xenium affine")
    lattice = np.floor((xy_um - origin) / width).astype(np.int64)[:, ::-1]
    rows = np.full(len(lattice), -1)
    valid = ((lattice >= 0) & (lattice < 2**31)).all(1)
    rows[valid] = unified.grid_join(item.grid, lattice[valid])
    return rows


def cell_roi(item, crosswalk, limit):
    import pandas as pd

    matrix = item.raw / "cell_feature_matrix.h5"
    with unified.h5py.File(matrix) as handle:
        barcodes = handle["matrix/barcodes"][:].astype(str)
        features = handle["matrix/features"]
        ids, labels = (features[key][:].astype(str) for key in ("id", "name"))
        genes = np.asarray([g.split(".")[0] if g.startswith("ENSG") else crosswalk.get(label, "")
                            for g, label in zip(ids, labels)])
        genes[features["feature_type"][:].astype(str) != "Gene Expression"] = ""
    measured = genes[genes != ""]
    if len(np.unique(barcodes)) != len(barcodes) or len(np.unique(measured)) != len(measured):
        raise ValueError(f"{item.name}: ambiguous Xenium barcodes or stable gene IDs")
    cells = pd.read_parquet(item.raw / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    cells["cell_id"] = cells["cell_id"].astype(str)
    if not cells["cell_id"].is_unique:
        raise ValueError(f"{item.name}: duplicate cell_id in cells.parquet")
    xy = cells.set_index("cell_id").loc[barcodes].to_numpy(dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError(f"{item.name}: nonfinite cell coordinates")
    tiles = cell_tile_lookup(item, xy)
    valid = np.flatnonzero(tiles >= 0)
    if len(valid) < 4:
        raise ValueError(f"{item.name}: too few registered assayed cells")
    central = np.bincount(tiles[valid]).argmax()
    center = xy[tiles == central].mean(0)
    dist = np.square(xy[valid] - center).sum(1)
    rows = valid[np.argsort(dist, kind="stable")[:limit]]
    roi_map = np.full(len(xy), -1)
    roi_map[rows] = np.arange(len(rows))
    native = SimpleNamespace(matrix=matrix, genes=genes, indices=roi_map)
    return SimpleNamespace(ids=barcodes[rows], xy=xy[rows], tiles=tiles[rows], native=native)


def polygon_areas(item, ids):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import shapely

    path = item.raw / "cell_boundaries.parquet"
    selected = pa.array(ids.tolist())
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(columns=["cell_id", "vertex_x", "vertex_y"]):
        keep = pc.is_in(pc.cast(batch.column(0), pa.string()), value_set=selected)
        matches = batch.filter(keep)
        if matches.num_rows:
            parts.append(matches.to_pandas())
    if not parts:
        raise ValueError(f"{item.name}: no polygons found in ROI")
    vertices = pd.concat(parts, ignore_index=True)
    grouped = vertices.assign(cell_id=vertices.cell_id.astype(str)).groupby("cell_id", sort=False)
    areas = {}
    for cell, polygon in grouped:
        points = polygon[["vertex_x", "vertex_y"]].to_numpy()
        if len(points) >= 3 and np.isfinite(points).all():
            ring = shapely.linearrings(points)
            shape = shapely.polygons(ring)
            area = float(shapely.area(shape))
            if shapely.is_valid(shape) and area > 0:
                areas[cell] = area
    if not areas:
        raise ValueError(f"{item.name}: no positive polygon areas in ROI")
    median = float(np.median(list(areas.values())))
    return np.asarray([areas.get(cell, median) for cell in ids]), len(ids) - len(areas)


def cell_optical(item, tiles):
    # Same unified CLS/token moments on the selected tiles; no full section upload.
    from contextlib import ExitStack

    rows, inverse = np.unique(tiles, return_inverse=True)
    with ExitStack() as stack:
        features = []
        for encoder in unified.ENCODERS:
            cls = stack.enter_context(unified.open_mmap(item.path / f"{encoder}_cls.npy"))
            tokens = stack.enter_context(unified.open_mmap(item.path / f"{encoder}_tokens.npy"))
            parts = []
            for index in batches(rows, 128):
                patch = np.asarray(tokens[index], dtype=np.float32).reshape(len(index), -1, tokens.shape[-1])
                parts.append(np.column_stack((cls[index], patch.mean(1), patch.std(1))))
            features.append(np.concatenate(parts))
    return np.column_stack(features)[inverse]


def nuisance_columns(coords):
    xy = coords - coords.mean(0)
    return torch.column_stack((torch.ones_like(xy[:, 0]), xy / xy.abs().amax(0).clamp_min(1.)))


def cell_predict(model, x, area, exposure, **options):
    mask = torch.ones((len(x), 1), device=x.device, dtype=torch.bool)
    return model(x[:, None], mask, exposure, cell_area=area, **options).cell_mass


def cell_mixture(model, x):
    return model.intrinsic_head(x)[:, :-1].softmax(1)


def cell_exposure(model, x, area, graph, state_program, scale=None):
    src, dst, weights, _ = graph
    # Sender competence comes only from its optical atlas mixture. Weighted sums
    # use polygon area and do not normalize away local absolute sender support.
    competence = cell_mixture(model, x) @ state_program
    exposure = competence.new_zeros(competence.shape)
    exposure.index_add_(0, dst, weights[:, None] * (area[src, None] / 100.) * competence[src])
    return exposure if scale is None else exposure / scale


def fit_orthogonal_niche_response(model, x, area, exposure, nuisance, counts):
    """Profile per-gene affine nuisance from the frozen log1p-mass Jacobian."""
    with torch.no_grad():
        intrinsic = cell_predict(model, x, area, exposure, beta=0.)
        spectrum = intrinsic / intrinsic.sum(1, keepdim=True).clamp_min(1e-12)
        loading = model.program_loadings
        centered_loading = loading[None] - (spectrum @ loading)[:, None, :]
        jacobian = intrinsic.div(1. + intrinsic)[..., None] * centered_loading * exposure[:, None, :]
        target = counts.log1p() - intrinsic.log1p()
        q, r = torch.linalg.qr(nuisance, mode="reduced")
        if int(torch.linalg.matrix_rank(r)) != r.shape[1]:
            raise ValueError("Xenium ROI does not identify an affine nuisance basis")
        # QR computes the Schur complement without forming a cell-by-cell projector.
        j = jacobian.flatten(1)
        j = (j - q @ (q.T @ j)).reshape_as(jacobian).flatten(0, 1)
        residual = (target - q @ (q.T @ target)).flatten()
        gram = j.T @ j
        gram.diagonal().add_(1.)
        model.beta.copy_(torch.linalg.solve(gram, j.T @ residual))
        return {"qr_orthogonality_max": float((q.T @ j.reshape_as(jacobian).flatten(1)).abs().max()),
                "nuisance_rank": int(r.shape[1]), "beta": model.beta.cpu().tolist()}


def fit_beta(args, x, area, y, atlas, loading, graph, coords, program):
    anchors = torch.arange(y.shape[1], device=x.device)
    torch.manual_seed(args.seed)
    model = beta.CellNativeNicheField(x.shape[-1], atlas, anchors, loading)
    zero = x.new_zeros((len(x), loading.shape[1]))
    with torch.no_grad():
        density = (y.sum(1) * 100 / area).median().clamp_min(1.)
        model.intrinsic_head.bias[-1] = density + (-torch.expm1(-density)).log()
    optimizer = torch.optim.AdamW(model.intrinsic_head.parameters(), lr=.003, weight_decay=.01)
    for _ in range(2 if args.smoke_synthetic else 30):
        pred = cell_predict(model, x, area, zero, beta=0.)
        loss = (pred.log1p() - y.log1p()).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.freeze_intrinsic_and_unresolved()
    with torch.no_grad():
        exposure = cell_exposure(model, x, area, graph, program)
        scale = exposure.square().mean(0).sqrt().clamp_min(1e-3)
        fit = fit_orthogonal_niche_response(model, x, area, exposure / scale, nuisance_columns(coords), y)
    return model.eval(), scale, fit


def measured_corr(left, right):
    valid = right.var(0) > 1e-15
    return float(unified.metrics.corr(left[:, valid], right[:, valid]).mean()) if valid.any() else None


def beta_scores(pred, truth, intrinsic):
    p, y, base = (np.log1p(value) for value in (pred, truth, intrinsic))
    return {"Log_MSE": float(np.mean((p - y)**2)), "Cell_Gene_PCC": measured_corr(p, y),
            "Niche_Residual_Corr": measured_corr(p - base, y - base),
            "gene_log_mse": np.mean((p - y)**2, axis=0).tolist(),
            "gene_pcc": [measured_corr(p[:, i:i+1], y[:, i:i+1]) for i in range(y.shape[1])]}


def rewire_cells(args, coords, graph, area, area_cut, degree_cut, radius):
    src, dst, weights, distance_bins = graph
    degree = torch.bincount(dst, minlength=len(coords))
    strata = (area > area_cut).long() + 2 * (degree > degree_cut).long()
    points = coords.cpu().tolist()
    from math import hypot

    def distance_bin(i, j):
        d = hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])
        return min(3, int(4 * d / radius)) if d <= radius else -1

    rewired, receivers, weights, changed = beta.stratified_rewire_edges(
        src, dst, weights, strata, strata, distance_bins, n_swaps=len(src) * 20,
        generator=torch.Generator().manual_seed(args.seed), distance_bin_lookup=distance_bin)
    return (rewired, receivers, weights, distance_bins), changed


def beta_audits(args, item, roi, model, x, area, coords, graph, exposure, prediction, y,
                mean, scale, radius, state_program, niche_scale):
    n, d = len(x), model.program_loadings.shape[1]
    rng = np.random.default_rng(args.seed)
    split = np.sort(rng.choice(n, max(1, n // 5), replace=False))
    half = area.clone()
    half[split] *= .5
    child_mass = cell_predict(model, x, half, exposure)[split]
    mass_error = float((child_mass + child_mass - prediction[split]).abs().max())
    origin = torch.cat((torch.arange(n, device=x.device), torch.as_tensor(split, device=x.device)))
    child_coords = torch.cat((coords, coords[split]))
    src, dst, _, _ = beta.build_sparse_niche_edges(child_coords, radius=radius, max_k=12, origin_cell_id=origin)
    equal_origin = int((origin[src] == origin[dst]).sum())
    query = beta.QueryGenes(
        x.new_tensor(rng.lognormal(size=(model.atlas.shape[0], 50))),
        x.new_tensor(rng.normal(size=(50, d))))
    appended = cell_predict(model, x, area, exposure, query=query)
    insertion = float((appended[:, :prediction.shape[1]] - prediction).abs().max())
    if mass_error >= 1e-12 or equal_origin or insertion != 0.:
        raise FloatingPointError(f"{item.name}: Beta mechanism audit failed ({mass_error}, {equal_origin}, {insertion})")

    nuisance = nuisance_columns(coords)
    src, dst, weight, _ = graph
    measured = y.clamp_min(0).log1p()
    biological = x.new_zeros((n, 1))
    biological.index_add_(0, dst, weight[:, None] * (measured[src] - measured[dst]).square().mean(1, keepdim=True))
    edge_mass = x.new_zeros(n).index_add_(0, dst, weight)
    biological /= edge_mass.clamp_min(1e-12)[:, None]
    projected = model.project_niche_orthogonal_to_nuisance(exposure, nuisance)
    artifact = 6. * nuisance

    def projection(signal, design):
        if float(signal.norm()) == 0. or float(design.norm()) == 0.:
            return None
        return float((design.T @ signal).norm() / (design.norm() * signal.norm()))

    finite_warps = {}
    for axis, label in enumerate(("x", "y")):
        offset = np.eye(2)[axis] * 6.
        variants, covered = [], np.ones(n, dtype=bool)
        for sign in (-1, 1):
            tiles = cell_tile_lookup(item, roi.xy + sign * offset)
            covered &= tiles >= 0
            shifted = np.where(tiles >= 0, tiles, roi.tiles)
            xx = (x.new_tensor(cell_optical(item, shifted)) - mean) / scale
            ee = cell_exposure(model, xx, area, graph, state_program, niche_scale)
            variants.append(cell_predict(model, xx, area, ee, beta=0.).log1p())
        moved = (variants[1] - variants[0])[covered]
        if not len(moved):
            finite_warps[label] = {"cells": 0, "artifact_rms": None, "raw_overlap": None,
                                  "orthogonal_overlap": None}
            continue
        clean = model.project_niche_orthogonal_to_nuisance(exposure[covered], nuisance[covered])
        finite_warps[label] = {"cells": int(covered.sum()), "artifact_rms": float(moved.square().mean().sqrt()),
                              "raw_overlap": projection(moved, exposure[covered]),
                              "orthogonal_overlap": projection(moved, clean)}
    affine = projection(artifact, projected)
    if affine is not None and affine >= 1e-10:
        raise FloatingPointError(f"{item.name}: fitted affine nuisance span was not rejected")
    return {"fragmentation": {"max_abs_mass_error": mass_error, "same_origin_self_edges": equal_origin,
                              "split_cells": len(split)},
            "insertion": {"query_genes": 50, "max_abs_diff": insertion},
            "warp": {"perturbation_um": 6., "biological_boundary_overlap": projection(biological, projected),
                     "affine_artifact_overlap": affine, "finite_translation": finite_warps}}


def s2_cells(args, state):
    names = unified.XENIUM
    unified.assert_disjoint([state.highres[names[0]].donor], [state.highres[names[2]].donor])
    atlas = atlas_data(state, "wu2021")
    limit = 64 if args.smoke_synthetic else 4000
    rois = {name: cell_roi(state.highres[name], state.crosswalk, limit) for name in names}
    root = rois[names[0]]
    # Shared means measured in all three assays by feature metadata. Ranking
    # uses source molecules only; neither target count matrix is opened here.
    shared = set(atlas[0]).intersection(*(set(roi.native.genes) for roi in rois.values()))
    subset = np.isin(atlas[0], list(shared))
    panel_atlas = (atlas[0][subset], atlas[1][:, subset], atlas[2])
    panel = rank_panel(panel_atlas, root.native, np.arange(len(root.ids)), len(root.ids),
                       8 if args.smoke_synthetic else 32)
    descriptor, _ = unified.atlas_programs([atlas], panel, args.seed, state.device)
    lookup = {g: j for j, g in enumerate(atlas[0])}
    spectra = torch.as_tensor(np.expm1(atlas[1][:, [lookup[g] for g in panel]]),
                              dtype=torch.float64, device=state.device)
    spectra = spectra[spectra.sum(1) > 0]
    loading = descriptor[:, 1:].double()
    state_program = spectra.log1p() @ loading
    state_program -= state_program.mean(0)
    state_program /= state_program.std(0, correction=0).clamp_min(1e-6)

    def geometry(name):
        item, roi = state.highres[name], rois[name]
        optical = torch.as_tensor(cell_optical(item, roi.tiles), device=state.device, dtype=torch.float64)
        coords = optical.new_tensor(roi.xy)
        areas, fallbacks = polygon_areas(item, roi.ids)
        area = optical.new_tensor(areas)
        radius = 40.
        if args.smoke_synthetic:
            radius = max(radius, 1.25 * item.info["footprint_um"])
        graph = beta.build_sparse_niche_edges(coords, radius=radius, max_k=12)
        return optical, coords, area, graph, radius, fallbacks

    def cell_counts(roi):
        y, _ = unified.native_panel_counts(roi.native, panel, np.arange(len(roi.ids)), len(roi.ids))
        return spectra.new_tensor(y)

    raw, coords, area, graph, radius, fallbacks = geometry(names[0])
    mean, scale = raw.mean(0), raw.std(0, correction=0).clamp_min(1e-5)
    x = (raw - mean) / scale
    y = cell_counts(root)
    area_cut, degree_cut = area.median(), torch.bincount(graph[1], minlength=len(x)).median()
    model, niche_scale, fit = fit_beta(args, x, area, y, spectra, loading, graph, coords, state_program)
    intensive, intensive_scale, fit_intensive = fit_beta(
        args, x, torch.full_like(area, 100.), y, spectra, loading, graph, coords, state_program)
    result = {"panel": panel, "atlas": atlas[2], "source": names[0], "source_donor": state.highres[names[0]].donor,
              "source_counts": describe_counts(y.cpu().numpy()), "source_polygon_fallbacks": fallbacks,
              "source_radius_um": radius, "source_edges": len(graph[0]), "feature_width": x.shape[1],
              "intrinsic_steps": 2 if args.smoke_synthetic else 30,
              "orthogonal_fit": fit, "intensive_fit": fit_intensive, "sections": {}}
    flat = []
    with torch.no_grad():
        for name in names[1:]:
            print(f"S2 {name}", flush=True)
            roi, item = rois[name], state.highres[name]
            raw, coords, area, graph, radius, fallbacks = geometry(name)
            x = (raw - mean) / scale
            e = cell_exposure(model, x, area, graph, state_program, niche_scale)
            rewired, changed = rewire_cells(args, coords, graph, area, area_cut, degree_cut, radius)
            e_rewired = cell_exposure(model, x, area, rewired, state_program, niche_scale)
            constant = torch.full_like(area, 100.)
            e_intensive = cell_exposure(intensive, x, constant, graph, state_program, intensive_scale)
            pred = cell_predict(model, x, area, e)
            base = cell_predict(model, x, area, e, beta=0.)
            predictions = {"Beta_v2_CellNiche": pred, "Beta_v2_IntrinsicOnly": base,
                           "Beta_v2_RewiredNiche": cell_predict(model, x, area, e_rewired),
                           "Beta_v1_Intensive": cell_predict(intensive, x, constant, e_intensive)}
            y = cell_counts(roi)
            audits = beta_audits(args, item, roi, model, x, area, coords, graph, e, pred, y,
                                 mean, scale, radius, state_program, niche_scale)
            scores = {arm: beta_scores(value.cpu().numpy(), y.cpu().numpy(), base.cpu().numpy())
                      for arm, value in predictions.items()}
            result["sections"][name] = {"donor": item.donor, "same_source_donor": item.donor == result["source_donor"],
                                        "polygon_fallbacks": fallbacks, "areas_um2_quantiles":
                                            np.quantile(area.cpu().numpy(), [0, .5, .99, 1]).tolist(),
                                        "edges": len(graph[0]), "rewire_changed_fraction": changed, "radius_um": radius,
                                        "counts": describe_counts(y.cpu().numpy()), "roi_cell_ids": roi.ids.tolist(),
                                        "scores": scores, "audits": audits}
            flat.extend({"section": name, "donor": item.donor, "arm": arm, "cells": len(y),
                         **{k: v for k, v in values.items() if not k.startswith("gene_")},
                         "rewire_changed_fraction": changed,
                         "fragmentation_max_error": audits["fragmentation"]["max_abs_mass_error"],
                         "same_origin_self_edges": audits["fragmentation"]["same_origin_self_edges"],
                         "E3_max_abs_diff": audits["insertion"]["max_abs_diff"],
                         "biological_boundary_overlap": audits["warp"]["biological_boundary_overlap"],
                         "affine_warp_overlap": audits["warp"]["affine_artifact_overlap"],
                         **{f"warp_{axis}_{key}": value
                            for axis, warp in audits["warp"]["finite_translation"].items()
                            for key, value in warp.items()}}
                        for arm, values in scores.items())
    table(args, "table_s2_xenium_beta_v2", flat)
    return result


def archived_spots(args):
    path = args.v24_results_dir / "spot_pareto.json"
    if args.smoke_synthetic or not path.is_file():
        return None
    result = unified.read_json(path)
    if result.get("status") != "complete" or result.get("errors"):
        raise ValueError(f"{path}: expected complete v2.4 spot results")
    for cohort, n in zip(unified.COHORTS, (23, 8, 4, 4)):
        record = result["cohorts"][cohort]
        if record["donors"] != n or len(record["patients"]) != n:
            raise ValueError(f"{path}: unexpected donor inventory for {cohort}")
        for arms in record["patients"].values():
            for arm in (*SPOT_BASELINES, unified.SPOT_FIELD):
                if not np.isfinite(arms[arm]["moran_abs_err"]):
                    raise ValueError(f"{path}: missing Moran score for {cohort}/{arm}")
    return result


def spot_reference(args, state):
    if state.spot_result is None:
        archive = archived_spots(args)
        seed = None
        markdown = args.v24_results_dir / "REPORT.md"
        if archive is not None and markdown.is_file():
            match = re.search(r"(?m)^\*\*complete\*\*[^\n]*\bseed (\d+)\b",
                              markdown.read_text(encoding="utf-8"))
            seed = int(match[1]) if match else None
        if archive is not None:
            path = args.v24_results_dir / "spot_pareto.json"
            archive_provenance = {"mode": "archived", "path": str(path),
                                  "sha256": sha256(path.read_bytes()).hexdigest(), "reported_seed": seed}
            state.spot_archive = (archive, archive_provenance)
        if archive is not None and (not state.requires_ladder or seed == args.seed):
            state.spot_result = archive
            state.spot_provenance = archive_provenance
        else:
            optical = spot_optical(args, state)
            state.spot_result = unified.spot_pareto(args, state, optical)
            if state.spot_result["errors"]:
                raise RuntimeError(f"Live spot benchmark errors: {state.spot_result['errors']}")
            state.spot_provenance = {"mode": "unified_live", "seed": args.seed}
    return state.spot_result


def spot_optical(args, state):
    if state.spot_optical is None:
        state.spot_optical = {slide.name: unified.spot_features(slide, args)
                              for slides in state.spots.values() for slide in slides}
    return state.spot_optical


def verify_spot_partition(record, fit, groups, panel):
    if record["panel"] != panel or record["fit_patients"] != sorted({s.patient for s in fit}):
        raise ValueError("Archived fit donors or frozen gene panel differ from Job 2")
    if record["query_patients"] != sorted({s.patient for group in groups.values() for s in group}):
        raise ValueError("Archived held donors differ from Job 2")
    for cohort, slides in groups.items():
        if sorted((row["slide"], row["patient"]) for row in record["scores"][cohort]) != sorted(
                (slide.name, slide.patient) for slide in slides):
            raise ValueError(f"Archived slide-to-donor identities differ for {cohort}")


def raw_spot_features(fit, query, data):
    weights = unified.slide_weights(fit)
    center = sum(w * data.means[slide.name] for slide, w in zip(fit, weights))
    return replace(data, means=dict.fromkeys((s.name for s in (*fit, *query)), center))


def streaming_pca(fit, query, data, seed):
    """Donor-weighted randomized PCA with bounded feature-block workspaces."""
    weights = unified.row_weights(fit, {s.name: data.optical[s.name][0] for s in fit}, data.scale.device)
    n, width = len(weights), len(data.scale)
    if width <= 512:
        return unified.spot_pca(fit, query, data, seed=seed)
    rank = min(528, n - 1, width)
    rng = torch.Generator(device=data.scale.device).manual_seed(seed)
    omega = torch.randn((width, rank), device=data.scale.device, generator=rng)
    sqrt_weights = weights.sqrt()

    def row_blocks():
        offset = 0
        for slide in fit:
            end = offset + len(data.optical[slide.name][0])
            for cols, block in data.blocks(slide.name, "within"):
                yield slice(offset, end), cols, block.mul_(sqrt_weights[offset:end])
            offset = end

    q = omega.new_zeros((n, rank))
    for rows, cols, block in row_blocks():
        q[rows].addmm_(block, omega[cols])
    q = torch.linalg.qr(q, mode="reduced").Q
    for iteration in range(2):
        compressed = omega.new_zeros((width, rank))
        for rows, cols, block in row_blocks():
            compressed[cols].addmm_(block.T, q[rows])
        if iteration == 0:
            iterate = torch.linalg.qr(compressed, mode="reduced").Q
            q.zero_()
            for rows, cols, block in row_blocks():
                q[rows].addmm_(block, iterate[cols])
            q = torch.linalg.qr(q, mode="reduced").Q
    values, vectors = torch.linalg.eigh(compressed.T @ compressed)
    dim = min(512, rank)
    axes = (compressed @ vectors[:, -dim:]) / values[-dim:].clamp_min(1e-12).sqrt()
    projected = {}
    for slide in (*fit, *query):
        x = axes.new_zeros((len(data.optical[slide.name][0]), dim))
        for cols, block in data.blocks(slide.name, "within"):
            x.addmm_(block, axes[cols])
        projected[slide.name] = x
    mean, scale = unified.standardizer(torch.cat([projected[s.name] for s in fit]), weights)
    for x in projected.values():
        x.sub_(mean).div_(scale)
    return projected, weights


@dataclass
class FixedScaleSpots(unified.DestainedSpots):
    fixed_scale: str = "low"

    def blocks(self, name, component):
        yield from super().blocks(name, self.fixed_scale)


def separate_spot_predictions(fit, query, data, within, penalty):
    kernels = {}
    for slide in (*fit, *query):
        morphology = torch.as_tensor(data.optical[slide.name][1], device=data.scale.device)
        kernels[slide.name], _ = bilateral.build_bilateral_morphology_kernel(
            torch.as_tensor(slide.physical), morphology, k=6)
    low = {s.name: torch.sparse.mm(kernels[s.name], within[s.name]) for s in fit}
    detail = {s.name: within[s.name] - low[s.name] for s in fit}
    predictions = {}
    key = (penalty, 0., 0.)
    for component, targets in (("low", low), ("high", detail)):
        view = FixedScaleSpots(data.optical, data.means, data.scale, kernels, component)
        # multiscale_path may replace the dataclass to move a large Gram to CPU.
        path, device = unified.multiscale_path(fit, query, view, targets, (key,))
        predictions[component] = path[key], device
    return {s.name: predictions["low"][0][s.name] + predictions["high"][0][s.name] for s in query}, {
        k: record[1] for k, record in predictions.items()}


def run_ladder(args, state):
    archive = spot_reference(args, state)
    optical = spot_optical(args, state)
    means = unified.spot_feature_means([s for group in state.spots.values() for s in group],
                                      optical, state.device)
    source = {s.name: unified.spot_assay(args, state, s) for s in state.spots["STNet"]}
    scored, partitions = defaultdict(list), {}
    for name, fit, groups, panel, _ in state.plans[0]:
        print(f"S3 spot ladder {name}", flush=True)
        record = archive["partitions"][name]
        verify_spot_partition(record, fit, groups, panel)
        query = [s for group in groups.values() for s in group]
        data = unified.source_graphs(fit, query, optical, means)
        y = unified.spot_targets(fit, source, panel, state.device)
        within = unified.within_targets(fit, y)
        selected = record["selected"]["DualFM_Ridge"]
        penalty = selected["alpha"]
        level_penalty = selected["level_ridge_penalty"]
        intercept, level = unified.spot_level_path(fit, query, means, y, (level_penalty,))
        targets = torch.cat([within[s.name] for s in fit])
        estimates = {s.name: {} for s in query}
        for arm, view in zip(LADDER[:2], (raw_spot_features(fit, query, data), data)):
            pcs, weights = streaming_pca(fit, query, view, seed=args.seed)
            xs = torch.cat([pcs[s.name] for s in fit])
            model = unified.ridge_fit(xs, targets, weights, penalty * len(xs) * xs.shape[1])
            for slide in query:
                key = slide.name
                estimates[key][arm] = (intercept + level[level_penalty][key]
                                       + unified.ridge_predict(model, pcs[key])).cpu().numpy()
            del pcs, xs
        fixed, gram_devices = separate_spot_predictions(fit, query, data, within, penalty)
        for slide in query:
            key = slide.name
            estimates[key][LADDER[3]] = (intercept + level[level_penalty][key] + fixed[key]).cpu().numpy()
        reference = unified.target_reference(fit, y, weights)
        for cohort, slides in groups.items():
            frozen = {row["slide"]: row for row in record["scores"][cohort]}
            rows = unified.score_spot_partition(args, state, slides, panel, estimates, reference, optical)
            for row in rows:
                previous = frozen[row["slide"]]
                if row["genes"] != previous["genes"]:
                    raise ValueError(f"{row['slide']}: archived measured panel differs")
                row["scores"][LADDER[2]] = previous["scores"]["DualFM_Ridge"]
                row["scores"][LADDER[4]] = previous["scores"][unified.SPOT_FIELD]
            scored[cohort].extend({"slide": row["slide"], "patient": row["patient"], "scores": row["scores"]}
                                  for row in rows)
        partitions[name] = {"fit_donors": record["fit_patients"], "held_donors": record["query_patients"],
                            "alpha": penalty, "level_penalty": level_penalty, "fixed_k": 6,
                            "nested_selection": record["selected"][unified.SPOT_FIELD], "gram_devices": gram_devices,
                            "feature_width": len(data.scale), "pca_width": min(512, len(data.scale),
                                                                               len(targets) - 1)}
    cohorts = {name: unified.macro(rows) for name, rows in scored.items()}
    flat = []
    keys = (*unified.SPOT_PAIRED_METRICS, "moran_abs_err", "SVR", "BGR")
    for cohort, record in cohorts.items():
        for arm in LADDER:
            flat.append({"cohort": cohort, "arm": arm, "row_type": "donor_macro", "donors": record["donors"],
                         **record["macro"][arm]})
        for arm, baseline in zip(LADDER[1:], LADDER):
            compare = unified.paired_comparison(record["patients"], arm, baseline, keys, LOWER, args.seed,
                                                200 if args.smoke_synthetic else 10_000)
            for metric, paired in compare.items():
                flat.append({"cohort": cohort, "arm": arm, "baseline": baseline, "row_type": "paired_donor",
                             "metric": metric, **paired})
    table(args, "table_s3_p3_ladder", flat)
    return {"cohorts": cohorts, "partitions": partitions, "reference": state.spot_provenance,
            "split_seed": 42, "analysis_seed": args.seed}


def target_fits(args, state, *, ablations):
    for source_name, target_name, regimes in (
        (unified.HD[0], unified.HD[2], ("Regime_A", "Regime_B") if ablations else ("Regime_B",)),
        (unified.XENIUM[0], unified.XENIUM[2], ("Xenium",)),
    ):
        source_item, target_item = state.highres[source_name], state.highres[target_name]
        unified.assert_disjoint([source_item.donor], [target_item.donor])
        optical = native = None
        query_optical = unified.highres_features(target_item, torch.device("cpu"))
        for regime in regimes:
            print(f"{'S3' if ablations else 'S4'} {target_name} {regime}", flush=True)
            fit = state.figure_fits.get(regime) if not ablations else None
            if fit is None:
                if optical is None:
                    optical = unified.highres_features(source_item, torch.device("cpu"))
                    native = unified.native_index(source_item, state.crosswalk)
                source = prepare_alpha(args, state, source_item, args.seed, regime,
                                       12 if args.smoke_synthetic else 32, optical, native)
                fit = alpha_root(args, source, args.seed, state.device, holdout=0)
                arms = ({**dict.fromkeys(KNOCKOUTS), **{f"RowRelaxation_{g:g}": g for g in GAMMAS}}
                        if ablations else dict.fromkeys((ALPHA, V1, DIRECT)))
                # Publication figure controls share the same fitted full model as S3.
                if ablations and regime != "Regime_A" and state.export_figures:
                    arms.update(dict.fromkeys((V1, DIRECT)))
                train_alpha(args, fit, arms, args.seed)
                fit.source = replace(source, optical=None, groups=[], counts=None)
                if ablations and regime != "Regime_A" and state.export_figures:
                    state.figure_fits[regime] = replace(
                        fit, models={ALPHA: fit.models[FULL], V1: fit.models[V1], DIRECT: fit.models[DIRECT]},
                        calibration={ALPHA: fit.calibration[FULL], V1: fit.calibration[V1], DIRECT: fit.calibration[DIRECT]})
            target = target_grid(args, state, target_item, args.seed, fit.source.panel)
            yield fit, target_item, target, query_optical


def s3_ablation(args, state):
    flat, p1 = [], []
    for fit, item, target, optical in target_fits(args, state, ablations=True):
        result = score_alpha(args, fit, item, target, optical, args.seed)
        by_arm = result["groups"]["Seen"]["scores"]
        sweep = {g: by_arm[f"RowRelaxation_{g:g}"] for g in GAMMAS}
        interior = {
            metric: any(
                (sweep[g][metric] < min(sweep[0.][metric], sweep[1.][metric]) if metric in LOWER
                 else sweep[g][metric] > max(sweep[0.][metric], sweep[1.][metric])) for g in (.25, .5))
            for metric in ("Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM")
            if all(sweep[g].get(metric) is not None for g in GAMMAS)
        }
        p1.append({"section": item.name, "source": fit.provenance, "calibration": fit.calibration,
                   "interior_beats_both_endpoints": interior, **result})
        for arm in (*KNOCKOUTS, *(f"RowRelaxation_{g:g}" for g in GAMMAS)):
            flat.append({"section": item.name, "donor": item.donor, "regime": fit.source.regime, "arm": arm,
                         "scored_parents": result["scored_parents"], **fit.calibration[arm], **by_arm[arm]})
    table(args, "table_s3_p1_ablation", flat)
    return {"p1": p1, "p3": run_ladder(args, state)}


def s4_biology(args, state):
    spot = spot_reference(args, state)
    provenance = state.spot_provenance
    if state.spot_archive is not None:
        spot, provenance = state.spot_archive
    moran, flat = {}, []
    for name, cohort in spot["cohorts"].items():
        column = "moran_abs_err"
        donor_scores = {donor: {arm: row[arm][column] for arm in (*SPOT_BASELINES, unified.SPOT_FIELD)}
                        for donor, row in cohort["patients"].items()}
        paired = {baseline: unified.paired_comparison(cohort["patients"], unified.SPOT_FIELD, baseline,
                                                     (column,), {column}, args.seed,
                                                     200 if args.smoke_synthetic else 10_000)[column]
                  for baseline in SPOT_BASELINES}
        summaries = {}
        for arm in (*SPOT_BASELINES, unified.SPOT_FIELD):
            values = [row[arm] for row in donor_scores.values()]
            summaries[arm] = {"mean": float(np.mean(values)),
                              "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
            flat.append({"cohort": name, "arm": arm, "row_type": "donor_summary", "donors": len(values),
                         **summaries[arm], "metric": column})
        flat.extend({"cohort": name, "arm": unified.SPOT_FIELD, "baseline": baseline,
                     "row_type": "paired_donor", "metric": column, **row} for baseline, row in paired.items())
        moran[name] = {"donor_scores": donor_scores, "macro": summaries, "paired_wilcoxon": paired}
    table(args, "table_s4_moran_i", flat)
    symbols = {gene: symbol for symbol, gene in unified.hgnc_map(args).items()}
    markers, marker_sources = [], {}
    for fit, item, target, optical in target_fits(args, state, ablations=False):
        output = score_alpha(args, fit, item, target, optical, args.seed, marker_symbols=symbols)
        markers.extend(output["markers"])
        marker_sources[item.name] = {"fit": fit.provenance, "calibration": fit.calibration,
                                     "scored_parents": output["scored_parents"]}
    write_csv(args.output_dir / "fig_exports/marker_summary.csv", markers)
    return {"moran": moran, "spot_provenance": provenance, "markers": markers,
            "marker_sources": marker_sources}


def report_number(value):
    return "NA" if value is None else f"{value:.5g}"


def render_report(report):
    provenance = report["provenance"]
    lines = ["# VirtualST v2.4 supplemental experiments", "",
             f"**{report['status']}** · seed {provenance['seed']} · {provenance['device']}", ""]
    if provenance["synthetic"]:
        lines.extend(("Synthetic smoke execution. Scientific estimates require the real server assets.", ""))
    lines.extend(("## Assumptions & Choices", "", "| Item | Choice |", "|---|---|",
                  *(f"| {item} | {choice} |" for item, choice in ASSUMPTIONS.items()), ""))
    for stage, result in report["stages"].items():
        lines.extend((f"## {stage}", "", f"Status **{result['status']}**. Runtime {result['elapsed_s']:.1f} s.", ""))
        if result["errors"]:
            lines.extend(f"- {key} — {message}" for key, message in result["errors"].items())
        elif stage == S1:
            lines.extend((f"E3 maximum anchor insertion difference was {result['max_abs_diff']:.1f}.",
                          "", "| Section | Group | Arm | Within PCC mean ± SD | Seeds |",
                          "|---|---|---|---|---|"))
            for row in result["summary"]:
                if row["metric"] == "Within_PCC":
                    lines.append(f"| {row['section']} | {row['gene_group']} | {row['arm']} | "
                                 f"{report_number(row['mean'])} ± {report_number(row['sd'])} | {row['n_seeds']} |")
            lines.extend(("", "[All metrics and spatial-block comparisons](tables/table_s1_p1p2_joint_e3.csv)"))
        elif stage == S2:
            for name, row in result["sections"].items():
                frag, insertion = (row["audits"][k] for k in ("fragmentation", "insertion"))
                scores = ", ".join(f"{arm} {report_number(v['Log_MSE'])}" for arm, v in row["scores"].items())
                lines.extend((f"- {name} ({row['counts']['shape'][0]} cells). Log MSE {scores}. "
                              f"Fragmentation error {frag['max_abs_mass_error']:.3g}, "
                              f"{frag['same_origin_self_edges']} same-origin edges, "
                              f"E3 insertion difference {insertion['max_abs_diff']:.1f}. "
                              f"Orthogonalized overlaps for the measured boundary and affine artifact were "
                              f"{report_number(row['audits']['warp']['biological_boundary_overlap'])} and "
                              f"{report_number(row['audits']['warp']['affine_artifact_overlap'])}.",))
            lines.extend(("", "[Cell-native metrics and audits](tables/table_s2_xenium_beta_v2.csv)"))
        elif stage == S3:
            for row in result["p1"]:
                wins = ", ".join(k for k, value in row["interior_beats_both_endpoints"].items() if value)
                lines.append(f"- {row['section']} {row['source']['regime']}. Metrics favoring an interior row "
                             f"relaxation over both endpoints: {wins or 'none measured'}.")
            lines.extend(("", "| Cohort | Donors | L1 MSE | L2 MSE | L3 MSE | L4 MSE | L5 MSE |",
                          "|---|---:|---:|---:|---:|---:|---:|"))
            for name, c in result["p3"]["cohorts"].items():
                mse = " | ".join(report_number(c["macro"][arm]["total_mse"]) for arm in LADDER)
                lines.append(f"| {name} | {c['donors']} | {mse} |")
            lines.extend(("", "[P1 component ablation](tables/table_s3_p1_ablation.csv) · "
                              "[Spot ladder and paired increments](tables/table_s3_p3_ladder.csv)"))
        elif stage == S4:
            for name, row in result["moran"].items():
                comparison = ", ".join(f"{arm} p={report_number(v['p_value'])}" for arm, v in
                                       row["paired_wilcoxon"].items())
                error = report_number(row["macro"][unified.SPOT_FIELD]["mean"])
                lines.append(f"- {name}. Mean v2.4 Moran I absolute error {error}. Paired tests: {comparison}.")
            lines.extend(("", "[Moran I donor comparisons](tables/table_s4_moran_i.csv) · "
                              "[Marker bundle inventory](fig_exports/marker_summary.csv)"))
        lines.append("")
    return "\n".join(lines) + "\n"


def run(args, stages, dependencies, started):
    preflight, state = unified.preflight(args, dependencies)
    failed = [issue for issue in preflight["issues"] if not issue["optional"]]
    preflight["status"] = "failed" if failed else "complete"
    report = {"status": preflight["status"], "errors": {}, "preflight": preflight,
              "provenance": {"seed": args.seed, "synthetic": args.smoke_synthetic,
                             "device": preflight.get("device", args.device), "commit": unified.commit_hash(),
                             "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                             "unified_sha256": sha256(Path(spec.origin).read_bytes()).hexdigest(),
                             "max_hd_parents": args.max_hd_parents,
                             "work_root": str(args.work_root), "data_root": str(args.data_root)},
              "stages": {}}

    def publish(status):
        report["status"] = status
        report["elapsed_s"] = monotonic() - started
        unified.write_json(args.output_dir / "benchmark.json", report)
        unified.atomic_text(args.output_dir / "SUPPLEMENTAL_REPORT.md", render_report(report))

    unified.write_json(args.output_dir / "preflight.json", preflight)
    if failed:
        report["errors"]["preflight"] = failed
        for issue in failed:
            print(f"{issue['asset']}: {issue['error']}", file=sys.stderr)
        publish("failed")
        return 1
    load_dependencies()
    state.atlas_data = {}
    state.spot_result = state.spot_optical = state.spot_archive = None
    state.figure_fits = {}
    state.export_figures = S4 in stages
    state.requires_ladder = S3 in stages
    if args.smoke_synthetic:
        torch.set_num_threads(1)
    runners = {S1: s1_joint, S2: s2_cells, S3: s3_ablation, S4: s4_biology}
    for stage in stages:
        print(stage, flush=True)
        stage_start = monotonic()
        if state.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(state.device)
        try:
            result = {"status": "complete", "errors": {}, **runners[stage](args, state)}
        except Exception as exc:
            traceback.print_exc()
            result = {"status": "failed", "errors": {stage: f"{type(exc).__name__}: {exc}"}}
            report["errors"].update(result["errors"])
        result["elapsed_s"] = monotonic() - stage_start
        result["hardware"] = unified.stage_hardware(state.device)
        report["stages"][stage] = result
        unified.write_json(args.output_dir / f"{stage}.json", result)
        if stage == S4 or S4 not in stages:
            state.spot_optical = None
        publish("running")
    publish("failed" if report["errors"] else "complete")
    return int(bool(report["errors"]))


def main(argv=None):
    started = monotonic()
    args = arguments(argv)
    stages = STAGES if args.stage == "all" else (args.stage,)
    needs_spots = S3 in stages or (S4 in stages and
                                  (args.smoke_synthetic or not (args.v24_results_dir / "spot_pareto.json").is_file()))
    dependencies = ("spot_pareto", "highres_p1") if needs_spots else ("highres_p1",)
    if not args.smoke_synthetic:
        return run(args, stages, dependencies, started)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        unified.imports()
    except ImportError:
        return run(args, stages, dependencies, started)
    unified.torch.set_num_threads(1)
    with TemporaryDirectory(prefix="virtualst-supplemental-") as temp:
        fixture = replace_args_roots(args, Path(temp))
        unified.make_synthetic(fixture, dependencies)
        return run(fixture, stages, dependencies, started)


def replace_args_roots(args, temp):
    return argparse.Namespace(**{**vars(args), "work_root": temp / "work/tmp", "data_root": temp})


if __name__ == "__main__":
    raise SystemExit(main())
