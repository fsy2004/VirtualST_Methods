"""Stage S0 Minimal Decisive Server Validation for HELIX (B o A) — High-VRAM Parallel Edition.

Validates the two decisive server questions BEFORE scaling up to Stage S1:
  - S0-A: 10x Visium HD (64 um coarse training + 64->128 um zero-fine-label tau* -> 16 um truth)
  - S0-B: 10x Paired H&E-Xenium (55 um virtual-spot training + cell-polygon capture_W + tau* -> single-cell truth)
  - S0-C: HEST-1k 1-organ multi-patient 5-fold CV + tissue-matched scRNA prior under UNI2-h (E1/E2/R=I/E3/E4)

High-VRAM saturation (RTX PRO 6000 96 GB / A100 / 4090):
  - Auto-selects HardwareProfile by GPU VRAM (--profile auto|local|4090|a100|pro6000)
  - Multi-worker RAM-prefetched WSI DataLoader + single-pass multi-encoder extraction (--encoders uni2-h,virchow2)
  - Keeps slide features resident in FP16; OrthProto uses chunked checkpointed capture
  - Single-GPU multi-process `spawn` worker pool (--gpu-workers 6..8 on 96 GB) running independent
    (slide, arm) and (fold, arm) jobs concurrently with per-task atomic JSON checkpoints (--resume)

Usage:
  1) Local synthetic end-to-end verification:
       python scripts/17_server_s0_lockin.py --dry-run-synthetic --gpu-workers 2
  2) AutoDL RTX PRO 6000 (96 GB) saturation run:
       python scripts/17_server_s0_lockin.py --config s0_config.json --profile pro6000 \
         --encoders uni2-h,virchow2 --cache-dir /root/autodl-tmp/helix_s0 --resume
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.decomposition import NMF
import torch
from torch.nn import functional as F

from virtualst.models.helix_a import DecoupledLinearHead, SpatialAttention, center, cgl_loss, neighbor_mean
from virtualst.models.helix_b import fit_amplitude, negative_binomial
from virtualst.server.datasets import (
    CohortSplit,
    HestSlide,
    SuperResSlide,
    TissuePrior,
    build_tissue_matched_prior,
    load_hest1k_cohort,
    load_visium_hd_slide,
    load_xenium_paired_slide,
    make_synthetic_s0_suite,
)
from virtualst.server.encoders import (
    FrozenPathologyExtractor,
    HardwareProfile,
    extract_multi_encoder_slide,
    iter_wsi_patches,
    resolve_hardware_profile,
)
from virtualst.server.models import (
    ServerHELIX_A,
    ServerHELIX_BA_Field,
    build_spatial_graph,
    evaluate_s0_gates,
    induced_k_hop_subgraph,
    predict_and_calibrate_streaming,
    spatial_tile_batches,
)


SR_ARMS = (
    "iStar_Style_SumMIL",
    "DeepSpot_Style_CoarseAgg",
    "HELIX_BA_FreeHead",
    "HELIX_BA_OrthProto",
)
HEST_ARMS = ("DeepSpot", "MIST", "TIGEM", "HELIX_A_IdentityMaps", "HELIX_A_SO8")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _fourier_token_coords(xy: np.ndarray, grid_size: int, seed: int, device: torch.device) -> torch.Tensor:
    xy = np.asarray(xy, dtype=np.float64)
    scale = max(float(np.std(xy)), 1.0)
    xy_norm = (xy - xy.mean(axis=0, keepdims=True)) / scale
    offsets = (np.arange(grid_size) + 0.5) / grid_size - 0.5
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
    rel = np.column_stack((ox.reshape(-1), oy.reshape(-1))) * 0.05
    rng = np.random.default_rng(seed + 77)
    freqs = rng.standard_normal((2, 16)) * 2.0
    coarse_phase = torch.as_tensor(xy_norm @ freqs, dtype=torch.float32, device=device)
    token_phase = torch.as_tensor(rel @ freqs, dtype=torch.float32, device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    features = torch.empty((len(xy), len(rel), 32), dtype=dtype, device=device)
    for start in range(0, len(xy), 512):
        phase = coarse_phase[start : start + 512, None] + token_phase
        features[start : start + 512, :, :16] = phase.cos()
        features[start : start + 512, :, 16:] = phase.sin()
    return features


def _resident_features(tokens: np.ndarray, cls: np.ndarray, device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return tuple(torch.as_tensor(x, dtype=dtype, device=device) for x in (tokens, cls))


def _fit_nmf_prototypes(coarse_counts: np.ndarray, n_components: int = 8, seed: int = 42) -> np.ndarray:
    totals = np.maximum(coarse_counts.sum(axis=1, keepdims=True), 1.0)
    fracs = coarse_counts.astype(np.float64) / totals + 1e-6
    k = min(n_components, fracs.shape[0], fracs.shape[1])
    model = NMF(n_components=k, init="nndsvda", max_iter=300, random_state=seed)
    model.fit(fracs)
    comp = np.maximum(model.components_, 1e-6)
    comp /= comp.sum(axis=1, keepdims=True)
    return comp.astype(np.float32)


def _safe_pcc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    am, bm = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((am * am).sum() * (bm * bm).sum()))
    return float((am * bm).sum() / denom) if denom > 1e-12 else 0.0


def _score_superres_predictions(slide: SuperResSlide, pred_fine=None, *, parent_totals=None) -> dict[str, float]:
    parents = slide.fine_parent
    n_parents = len(slide.coarse_xy)
    counts = np.bincount(parents, minlength=n_parents).clip(1)
    n_genes = len(slide.genes)
    gene_pccs = np.empty(n_genes)
    squared_error = 0.0
    for start in range(0, n_genes, 16):
        genes = slice(start, start + 16)
        truth = np.log1p(slide.fine_counts[:, genes].astype(np.float64))
        prediction = (pred_fine[:, genes] if parent_totals is None
                      else parent_totals[:, genes][parents] * slide.fine_area[:, None])
        pred = np.log1p(np.maximum(prediction, 0.0))
        for values in (truth, pred):
            totals = np.zeros((n_parents, values.shape[1]))
            np.add.at(totals, parents, values)
            values -= (totals / counts[:, None])[parents]
        gene_pccs[genes] = [_safe_pcc(p, t) for p, t in zip(pred.T, truth.T, strict=True)]
        squared_error += float(np.square(pred - truth).sum())

    top8_idx = np.argsort(-slide.coarse_counts.mean(axis=0))[:8]
    return {
        "within_pcc": float(np.nanmean(gene_pccs)),
        "within_rmse": math.sqrt(squared_error / slide.fine_counts.size),
        "top8_pcc": float(np.nanmean(gene_pccs[top8_idx])),
    }


def _sr_worker_task(job: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Top-level picklable worker executing one (slide, arm) super-resolution job on GPU."""
    slide = _load_slide(job["slide_path"], SuperResSlide)
    arm: str = job["arm"]
    s_idx: int = job["s_idx"]
    epochs: int = job["epochs"]
    lr: float = job["lr"]
    seed: int = job["seed"]
    use_bf16: bool = job["use_bf16"]
    orth_proto = arm == "HELIX_BA_OrthProto"
    use_ckpt = job["use_checkpointing"] or orth_proto
    chunk_size: int = job["token_chunk_size"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    assert slide.coarse_tokens is not None and slide.coarse_cls is not None
    n_c, t_count, tok_dim = slide.coarse_tokens.shape
    g_side = int(round(math.sqrt(t_count)))
    cls_dim = slide.coarse_cls.shape[1]
    n_genes = slide.coarse_counts.shape[1]

    tokens, cls = _resident_features(slide.coarse_tokens, slide.coarse_cls, device)
    fourier = _fourier_token_coords(slide.coarse_xy, g_side, seed + s_idx, device)
    graph = build_spatial_graph(slide.coarse_tokens, slide.coarse_xy, device=device)
    quadrature = torch.as_tensor(slide.coarse_quadrature, dtype=torch.float32, device=device)
    counts = torch.as_tensor(slide.coarse_counts, dtype=torch.float32, device=device)

    n_prototypes = min(16, max(8, n_genes // 16))
    tile_size = 512 if n_c < 25000 else 1024

    def make_model(train_indices: np.ndarray) -> ServerHELIX_BA_Field:
        train_counts = slide.coarse_counts[train_indices]
        scale = np.maximum(train_counts.mean(axis=0), 1e-4).astype(np.float32)
        prototypes = _fit_nmf_prototypes(train_counts, n_prototypes, seed + s_idx) if orth_proto else None
        return ServerHELIX_BA_Field(
            arm, scale, cls_dim=cls_dim, token_dim=tok_dim, prototypes=prototypes,
            use_checkpointing=use_ckpt, chunk_size=chunk_size,
        ).to(device)

    def _fit_coarse_tiled(
        model_obj: ServerHELIX_BA_Field,
        train_indices: np.ndarray,
        n_epochs: int,
    ) -> None:
        opt_l = torch.optim.AdamW(model_obj.parameters(), lr=lr, weight_decay=1e-4)
        sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=max(1, n_epochs))
        tiles = spatial_tile_batches(slide.coarse_xy, train_indices, tile_size=tile_size)
        # Pre-extract 2-hop subgraphs once per tile so every epoch runs at full GPU speed!
        tile_packs = []
        for core_np in tiles:
            node_ids, sub_g, n_core = induced_k_hop_subgraph(graph, core_np, hops=2)
            tile_packs.append((node_ids, sub_g, n_core))

        model_obj.train()
        for _ in range(n_epochs):
            for node_ids, sub_g, n_core in tile_packs:
                core = node_ids[:n_core]
                opt_l.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    pred_c = model_obj(tokens[node_ids], cls[node_ids], fourier[core], sub_g,
                                       selected=n_core, quadrature=quadrature[core])
                loss = negative_binomial(counts[core], pred_c, model_obj.log_phi.exp()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_obj.parameters(), 5.0)
                opt_l.step()
                if model_obj.refiner is not None:
                    with torch.no_grad():
                        model_obj.refiner.residual_scale.clamp_(0, 1)
            sched_l.step()

    @torch.no_grad()
    def _predict_coarse_tiled(model_obj: ServerHELIX_BA_Field, eval_indices: np.ndarray) -> np.ndarray:
        model_obj.eval()
        out = np.zeros((n_c, n_genes), dtype=np.float64)
        for core_np in spatial_tile_batches(slide.coarse_xy, eval_indices, tile_size=tile_size):
            node_ids, sub_g, n_core = induced_k_hop_subgraph(graph, core_np, hops=2)
            core = node_ids[:n_core]
            pred_c = model_obj(tokens[node_ids], cls[node_ids], fourier[core], sub_g,
                               selected=n_core, quadrature=quadrature[core].double())
            out[core_np] = pred_c.cpu().numpy()
        return out

    sg = slide.super_groups
    n_sg = len(sg)
    sg_fold = np.arange(n_sg) % 2 if n_sg >= 2 else np.zeros(n_sg, dtype=np.int64)

    _seed_everything(seed + 101 * s_idx)
    if n_sg >= 2:
        oof_coarse_pred = np.zeros((n_sg, 4, n_genes), dtype=np.float64)
        oof_coarse_obs = np.zeros((n_sg, 4, n_genes), dtype=np.float64)
        for fold_id in (0, 1):
            val_sg_idx = np.flatnonzero(sg_fold == fold_id)
            val_coarse_arr = np.unique(sg[val_sg_idx].ravel())
            train_mask = np.ones(n_c, dtype=bool)
            train_mask[val_coarse_arr] = False
            if not np.any(train_mask):
                continue
            train_indices = np.flatnonzero(train_mask)
            m_inner = make_model(train_indices)
            _fit_coarse_tiled(m_inner, train_indices, max(4, epochs // 2))
            pred_c_eval = _predict_coarse_tiled(m_inner, val_coarse_arr)
            del m_inner
            for k_sg in val_sg_idx:
                members = sg[k_sg]
                oof_coarse_pred[k_sg] = pred_c_eval[members]
                oof_coarse_obs[k_sg] = slide.coarse_counts[members]
        tau_star, _ = fit_amplitude(oof_coarse_pred, np.ones((n_sg, 4), dtype=np.float64), oof_coarse_obs)
    else:
        tau_star = 0.5

    _seed_everything(seed + 101 * s_idx + 17)
    all_indices = np.arange(n_c, dtype=np.int64)
    model = make_model(all_indices)
    _fit_coarse_tiled(model, all_indices, epochs)

    cal_fine, cap_err = predict_and_calibrate_streaming(
        model,
        tokens,
        cls,
        fourier,
        graph,
        slide.coarse_xy,
        slide.coarse_quadrature,
        slide.fine_parent,
        slide.fine_capture_w,
        tau_star,
        device=device,
        tile_size=min(tile_size, 128) if orth_proto else tile_size,
    )
    metrics = _score_superres_predictions(slide, cal_fine)
    metrics["tau"] = float(tau_star)
    metrics["capture_err"] = float(cap_err)
    # Calibration conserves each model's parent integral, so the same predictions also yield tau=0.
    parent_totals = np.zeros((n_c, n_genes), dtype=np.float64)
    np.add.at(parent_totals, slide.fine_parent, cal_fine)
    del cal_fine
    uniform_metrics = _score_superres_predictions(slide, parent_totals=parent_totals)
    area_totals = np.bincount(slide.fine_parent, weights=slide.fine_area, minlength=n_c)
    uniform_error = np.abs(parent_totals * (area_totals[:, None] - 1)) / np.maximum(1, parent_totals)
    uniform_metrics.update(tau=0.0, capture_err=float(uniform_error.max()))
    metrics["tau0_within_rmse"] = uniform_metrics["within_rmse"]
    return {arm: metrics, **({"Uniform_Split": uniform_metrics} if arm == "DeepSpot_Style_CoarseAgg" else {})}


def _log_cpm(counts: np.ndarray, seen_count: int | None = None) -> np.ndarray:
    c = counts.astype(np.float64)
    lib = np.maximum(c[:, :seen_count].sum(axis=1, keepdims=True), 1.0)
    return np.log1p(1e4 * c / lib).astype(np.float32)


def _training_program_axes(targets: list[np.ndarray]) -> np.ndarray:
    # Pooled training-spot PCA via gene scatter, without concatenating the fold's spots.
    mean = sum(y.sum(axis=0, dtype=np.float64) for y in targets) / sum(map(len, targets))
    scatter = sum(x.T @ x for y in targets for x in (y - mean,))
    _, axes = np.linalg.eigh(scatter)
    return axes[:, -16:].astype(np.float32)


def _fission_loss(p, a, b, axes, edges, upper):
    pa, aa, ba = (x @ axes for x in (p, a, b))
    program = ((pa - aa) * (pa - ba)).mean()

    l, r = a - a.mean(0), b - b.mean(0)
    cross = (l.T @ r) / max(len(a) - 1, 1)
    cross = (cross + cross.T) * 0.5
    variance = cross.diag()
    sd = variance.clamp_min(1e-12).sqrt()
    corr_ab = (cross / (sd[:, None] * sd[None, :])).clamp(-1, 1)
    pred_norm = F.normalize(p - p.mean(0), dim=0, eps=1e-6)
    pred_corr = pred_norm.T @ pred_norm
    i, j = upper
    valid = ((variance[i] > 1e-6) & (variance[j] > 1e-6)).to(p.dtype)
    n_pairs = valid.sum().clamp_min(1)
    x, y = pred_corr[i, j], corr_ab[i, j]
    xc, yc = ((v - (v * valid).sum() / n_pairs) * valid for v in (x, y))
    ynorm = torch.linalg.vector_norm(yc)
    pcc = (xc @ yc) / (torch.linalg.vector_norm(xc).clamp_min(1e-8) * ynorm.clamp_min(1e-8))
    mantel = (1 - pcc.clamp(-1, 1)) * (ynorm > 1e-8)
    corr_mse = ((x - y).square() * valid).sum() / n_pairs

    i, j = edges
    diff, da, db = (x[i] - x[j] for x in (p, a, b))
    edge = ((diff - da) * (diff - db)).sum() / max(diff.numel(), 1)
    return 0.10 * (program + mantel + corr_mse + edge)


def _mantel_r(pred: np.ndarray, truth: np.ndarray) -> float:
    p = pred - pred.mean(axis=0, keepdims=True)
    t = truth - truth.mean(axis=0, keepdims=True)
    pn = p / np.maximum(np.linalg.norm(p, axis=0, keepdims=True), 1e-8)
    tn = t / np.maximum(np.linalg.norm(t, axis=0, keepdims=True), 1e-8)
    cp = pn.T @ pn
    ct = tn.T @ tn
    iu = np.triu_indices(cp.shape[0], k=1)
    return _safe_pcc(cp[iu], ct[iu])


def _edge_metrics(pred: np.ndarray, truth: np.ndarray, edges: np.ndarray, jump: np.ndarray) -> tuple[float, float]:
    if edges.shape[1] == 0:
        return 0.0, 1.0
    i, j = edges
    top_k = max(4, int(math.ceil(0.25 * len(jump))))
    sel = np.argsort(-jump)[:top_k]
    dp = pred[i[sel]] - pred[j[sel]]
    dt = truth[i[sel]] - truth[j[sel]]
    edge_r = _safe_pcc(dp.ravel(), dt.ravel())
    denom = float(np.sum(dp * dp))
    beta_cal = float(np.sum(dp * dt) / denom) if denom > 1e-12 else 0.0
    return edge_r, beta_cal


class _ServerPerceiverEncoder(torch.nn.Module):
    def __init__(self, token_dim: int, cls_dim: int):
        super().__init__()
        self.tokens = torch.nn.Linear(token_dim, 32)
        self.queries = torch.nn.Parameter(torch.randn(8, 32) * 0.2)
        self.cls = torch.nn.Sequential(torch.nn.LayerNorm(cls_dim), torch.nn.Linear(cls_dim, 32))
        self.fuse = torch.nn.Sequential(torch.nn.Linear(8 * 32 + 32, 64), torch.nn.LayerNorm(64), torch.nn.GELU())

    def forward(self, tokens: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        val = self.tokens(tokens.float())
        attn = F.scaled_dot_product_attention(self.queries[None].expand(len(cls), -1, -1), val, val)
        return self.fuse(torch.cat((attn.reshape(len(cls), -1), self.cls(cls.float())), dim=-1))


class _ServerDeepSpot(torch.nn.Module):
    def __init__(self, token_dim: int, cls_dim: int, n_seen: int):
        super().__init__()
        self.embed = torch.nn.Sequential(
            torch.nn.Linear(token_dim, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU()
        )
        self.cls = torch.nn.Sequential(torch.nn.LayerNorm(cls_dim), torch.nn.Linear(cls_dim, 64))
        self.members = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(256, 96), torch.nn.GELU(), torch.nn.Linear(96, 64), DecoupledLinearHead(64, n_seen)
                )
                for _ in range(3)
            ]
        )

    def encode_members(self, tokens: torch.Tensor, cls: torch.Tensor, graph) -> tuple[torch.Tensor, torch.Tensor]:
        spots = self.embed(tokens.float()).mean(dim=1)
        h = torch.cat((spots, self.cls(cls.float())), dim=-1)
        feat = torch.cat((h, neighbor_mean(h, *graph.directed())), dim=-1)
        progs, preds = [], []
        for m in self.members:
            p = m[:-1](feat)
            progs.append(p)
            preds.append(m[-1](p))
        return torch.stack(preds).mean(0), torch.cat(progs, dim=-1) / len(self.members)

    def seen_weights(self) -> torch.Tensor:
        heads = [m[-1] for m in self.members]
        local = torch.cat([h.local.weight for h in heads], dim=1)
        level = torch.cat([h.level.weight for h in heads], dim=1)
        bias = torch.stack([h.level.bias for h in heads]).mean(0)
        return torch.cat((local, level, bias[:, None]), dim=1)


class _ServerMIST(torch.nn.Module):
    def __init__(self, token_dim: int, cls_dim: int, n_seen: int):
        super().__init__()
        self.encoder = _ServerPerceiverEncoder(token_dim, cls_dim)
        self.local = SpatialAttention(width=64, heads=4, gat=False)
        self.global_attention = torch.nn.MultiheadAttention(64, 4, batch_first=True)
        self.fuse = torch.nn.Sequential(
            torch.nn.Linear(192, 128), torch.nn.GELU(), torch.nn.Linear(128, 64), torch.nn.LayerNorm(64)
        )
        self.readout = DecoupledLinearHead(64, n_seen)

    def encode_seen(self, tokens: torch.Tensor, cls: torch.Tensor, graph) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.local(self.encoder(tokens, cls), graph)
        g = self.global_attention(h[None], h[None], h[None], need_weights=False)[0][0]
        p = self.fuse(torch.cat((h, g, g.mean(0).expand_as(h)), dim=-1))
        return self.readout(p), p

    def seen_weights(self) -> torch.Tensor:
        return torch.cat((self.readout.local.weight, self.readout.level.weight, self.readout.level.bias[:, None]), dim=1)


class _ServerTIGEM(torch.nn.Module):
    def __init__(self, token_dim: int, cls_dim: int, prior_dim: int):
        super().__init__()
        self.encoder = _ServerPerceiverEncoder(token_dim, cls_dim)
        self.layers = torch.nn.ModuleList([SpatialAttention(width=64, heads=4, gat=True) for _ in range(2)])
        self.program = torch.nn.Linear(64, 32)
        self.film = torch.nn.Sequential(torch.nn.Linear(prior_dim, 96), torch.nn.GELU(), torch.nn.Linear(96, 65))
        self.level = torch.nn.Linear(32, 32)

    def forward(self, tokens: torch.Tensor, cls: torch.Tensor, graph, prior: torch.Tensor):
        h = self.encoder(tokens, cls)
        losses = []
        for layer in self.layers:
            h, kl = layer(h, graph)
            losses.append(kl)
        p = F.gelu(self.program(h))
        scale, shift, bias = self.film(prior).split((32, 32, 1), dim=-1)
        local_slope = torch.sigmoid(scale) * torch.tanh(shift)
        pred = (center(p) @ local_slope.T + self.level(p.mean(0)) @ scale.T) / (32.0 ** 0.5)
        return pred + bias.T, torch.stack(losses).mean()


def _krr_open_transfer_weights(e_seen: torch.Tensor, e_query: torch.Tensor, w_seen: torch.Tensor) -> torch.Tensor:
    es = F.normalize(e_seen.float(), dim=-1)
    eq = F.normalize(e_query.float(), dim=-1)
    gram = es @ es.T + 1.0 * torch.eye(len(es), device=es.device)
    dual = torch.linalg.solve(gram, w_seen.detach().float())
    return (eq @ es.T) @ dual


def _decode_packed_open(p: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    d = p.shape[1]
    local, level, bias = weights.split((d, d, 1), dim=-1)
    return center(p @ local.T) + p.mean(0) @ level.T + bias[:, 0]


def _hest_worker_task(job: dict[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    """Top-level picklable worker executing one (fold, arm) HEST-1k CV job on GPU."""
    split = CohortSplit(
        job["fold_name"],
        tuple(_load_slide(path, HestSlide) for path in job["train_paths"]),
        tuple(_load_slide(path, HestSlide) for path in job["held_paths"]),
    )
    f_idx: int = job["f_idx"]
    arm: str = job["arm"]
    seen_count: int = job["seen_count"]
    n_panel: int | None = job.get("n_panel")
    prior_emb = np.load(job["prior_path"], mmap_mode="c")
    epochs: int = job["epochs"]
    lr: float = job["lr"]
    seed: int = job["seed"]
    use_bf16: bool = job["use_bf16"]
    use_ckpt: bool = job["use_checkpointing"]
    chunk_size: int = job["token_chunk_size"]
    helix = arm.startswith("HELIX_A_")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Strict leak-free panel ranking using ONLY this fold's training slides (never held_slides!).
    total_genes = split.train_slides[0].counts.shape[1]
    if n_panel is not None and total_genes > n_panel:
        train_mean = np.mean([s.counts.mean(axis=0) for s in split.train_slides], axis=0)
        panel_idx = np.argsort(-train_mean, kind="stable")[:n_panel]
        prior_fold = prior_emb[panel_idx]
    else:
        panel_idx = None
        prior_fold = prior_emb

    prior_t = torch.as_tensor(prior_fold, dtype=torch.float32, device=device)
    sample_slide = split.train_slides[0]
    assert sample_slide.tokens is not None and sample_slide.cls is not None
    tok_dim = sample_slide.tokens.shape[2]
    cls_dim = sample_slide.cls.shape[1]

    def _inputs(slide: HestSlide):
        assert slide.tokens is not None and slide.cls is not None
        return (*_resident_features(slide.tokens, slide.cls, device),
                build_spatial_graph(slide.tokens, slide.xy, device=device))

    def _panel_counts(slide: HestSlide):
        return slide.counts[:, panel_idx] if panel_idx is not None else slide.counts

    train_counts = [_panel_counts(s)[:, :seen_count] for s in split.train_slides]
    train_targets = [_log_cpm(c) for c in train_counts]
    generators_seed = seed + 37 * f_idx
    rng = np.random.default_rng(generators_seed)
    generator = torch.Generator(device=device).manual_seed(generators_seed)
    if helix:
        axes = torch.as_tensor(_training_program_axes(train_targets), device=device)
        upper = torch.triu_indices(seen_count, seen_count, offset=1, device=device)
    train_pack = []
    for slide, counts, target in zip(split.train_slides, train_counts, train_targets, strict=True):
        tokens, cls, graph = _inputs(slide)
        edge_order = graph.jump.argsort(descending=True, stable=True)
        train_pack.append((tokens, cls, graph, torch.as_tensor(target, device=device), counts, edge_order))

    _seed_everything(generators_seed)
    if arm == "DeepSpot":
        model: torch.nn.Module = _ServerDeepSpot(tok_dim, cls_dim, seen_count).to(device)
    elif arm == "MIST":
        model = _ServerMIST(tok_dim, cls_dim, seen_count).to(device)
    elif arm == "TIGEM":
        model = _ServerTIGEM(tok_dim, cls_dim, prior_emb.shape[1]).to(device)
    else:
        model = ServerHELIX_A(
            prior_dim=prior_emb.shape[1],
            n_seen=seen_count,
            cls_dim=cls_dim,
            token_dim=tok_dim,
            dropout=0.2,
            identity_maps=(arm == "HELIX_A_IdentityMaps"),
            use_ttt=True,
            use_checkpointing=use_ckpt,
            chunk_size=chunk_size,
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    grad_groups = [list(model.parameters())]
    if helix:
        grad_groups = [
            [param for name, param in model.named_parameters() if not name.startswith("open_transfer.")],
            list(model.open_transfer.parameters()),
        ]
    model.train()

    for _ in range(epochs):
        for tokens, cls, graph, y_seen, counts, edge_order in train_pack:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                if arm == "DeepSpot":
                    pred_seen, _ = model.encode_members(tokens, cls, graph)
                    loss = F.mse_loss(pred_seen.float(), y_seen)
                elif arm == "MIST":
                    pred_seen, _ = model.encode_seen(tokens, cls, graph)
                    loss = F.mse_loss(pred_seen.float(), y_seen)
                elif arm == "TIGEM":
                    pred_seen, kl = model(tokens, cls, graph, prior_t[:seen_count])
                    loss = F.mse_loss(pred_seen.float(), y_seen) + 0.10 * kl.float()
                else:
                    masked = torch.zeros(len(tokens), dtype=torch.bool, device=device)
                    n_mask = round(0.15 * len(tokens))
                    masked[torch.randperm(len(tokens), generator=generator, device=device)[:n_mask]] = True
                    h, z, aux = model.slide_state(tokens, cls, graph, masked)
                    out, program = model.read_seen(h, z, graph)
                    loss = F.mse_loss(out.log_cpm, y_seen) + 0.05 * aux.float()
                    if seen_count > 1:
                        order = torch.randperm(seen_count, generator=generator, device=device)
                        n_query = max(1, round(0.20 * seen_count))
                        query, support = order[:n_query], order[n_query:]
                        teacher = model.seen_weights().detach()
                        weights = model.open_transfer.episode(prior_t[:seen_count], teacher, query, support)
                        open_pred = model.decode_open(program.detach(), weights)
                        loss = loss + 0.30 * cgl_loss(open_pred, y_seen[:, query])
                        loss = loss + 0.50 * F.mse_loss(weights.float(), teacher[query])
            if helix:
                ca = rng.binomial(counts, 0.5)
                a, b = (torch.as_tensor(_log_cpm(c), device=device) for c in (ca, counts - ca))
                high = math.ceil(0.15 * len(edge_order))
                number = min(high, len(edge_order) - high, 256)
                select = np.r_[rng.choice(high, number, replace=False),
                               high + rng.choice(len(edge_order) - high, number, replace=False)]
                edges = graph.edges[:, edge_order[torch.as_tensor(select, device=device)]]
                loss = loss + _fission_loss(out.log_cpm.float(), a, b, axes, edges, upper)
            loss.backward()
            for params in grad_groups:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

    model.eval()
    del train_pack, tokens, cls, graph
    rows: dict[str, list[dict[str, float]]] = {}
    with torch.no_grad():
        w_unseen = None
        if arm in ("DeepSpot", "MIST") and len(prior_t) > seen_count:
            w_unseen = _krr_open_transfer_weights(prior_t[:seen_count], prior_t[seen_count:], model.seen_weights())

        for slide in split.held_slides:
            tokens, cls, graph = _inputs(slide)
            if arm == "DeepSpot":
                pred_seen, prog = model.encode_members(tokens, cls, graph)
                pred_full = (
                    torch.cat((pred_seen, _decode_packed_open(prog, w_unseen)), dim=-1).cpu().numpy()
                    if w_unseen is not None
                    else pred_seen.cpu().numpy()
                )
            elif arm == "MIST":
                pred_seen, prog = model.encode_seen(tokens, cls, graph)
                pred_full = (
                    torch.cat((pred_seen, _decode_packed_open(prog, w_unseen)), dim=-1).cpu().numpy()
                    if w_unseen is not None
                    else pred_seen.cpu().numpy()
                )
            elif arm == "TIGEM":
                pred_full, _ = model(tokens, cls, graph, prior_t)
                pred_full = pred_full.cpu().numpy()
            else:
                masked = torch.zeros(len(tokens), dtype=torch.bool, device=device)
                n_mask = round(0.15 * len(tokens))
                if n_mask:
                    masked[torch.arange(n_mask, device=device) * len(tokens) // n_mask] = True
                out, _ = model(tokens, cls, graph, prior_t, masked)
                pred_full = out.log_cpm.cpu().numpy()

            y_np = _log_cpm(_panel_counts(slide), seen_count)
            p_seen, t_seen = pred_full[:, :seen_count], y_np[:, :seen_count]
            p_unseen, t_unseen = pred_full[:, seen_count:], y_np[:, seen_count:]
            e1_pcc = float(np.mean([_safe_pcc(p_seen[:, g], t_seen[:, g]) for g in range(seen_count)]))
            e1_mse = float(np.mean((p_seen - t_seen) ** 2))
            e2_r, e2_beta = _edge_metrics(p_seen, t_seen, graph.edges.cpu().numpy(), graph.jump.cpu().numpy())
            e3_pcc = (
                float(np.mean([_safe_pcc(p_unseen[:, g], t_unseen[:, g]) for g in range(p_unseen.shape[1])]))
                if p_unseen.shape[1] > 0
                else 0.0
            )
            e4_m = _mantel_r(p_seen, t_seen)
            rows.setdefault(slide.unique_patient_key, []).append(
                {
                    "e1_pcc": e1_pcc,
                    "e1_mse": e1_mse,
                    "e2_edge_r": e2_r,
                    "e2_beta_cal": e2_beta,
                    "e3_unseen_pcc": e3_pcc,
                    "e4_mantel_r": e4_m,
                }
            )

    return {arm: {patient: _mean_metrics(slides) for patient, slides in rows.items()}}


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _save_slide(path: Path, slide: SuperResSlide | HestSlide) -> None:
    path.mkdir()
    metadata = {}
    for name, value in vars(slide).items():
        if isinstance(value, np.ndarray):
            np.save(path / f"{name}.npy", value, allow_pickle=False)
        else:
            metadata[name] = value
    (path / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")


def _load_slide(path: Path, slide_type):
    fields = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    fields["genes"] = tuple(fields["genes"])
    fields.update({p.stem: np.load(p, mmap_mode="c") for p in path.glob("*.npy")})
    return slide_type(**fields)


def _execute_jobs(jobs, gpu_workers):
    if not jobs:
        return
    if gpu_workers <= 1 and not torch.cuda.is_available():
        for task_file, worker, job in jobs:
            yield task_file, worker(job)
        return

    workers = min(max(1, gpu_workers), len(jobs))
    regular = iter(job for job in jobs if job[2]["arm"] != "HELIX_BA_OrthProto")
    orth = iter(job for job in jobs if job[2]["arm"] == "HELIX_BA_OrthProto")
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        active = {}

        def submit(item, is_orth):
            task_file, worker, job = item
            active[pool.submit(worker, job)] = (task_file, is_orth)

        def submit_next(queue, is_orth):
            item = next(queue, None)
            if item is not None:
                submit(item, is_orth)

        submit_next(orth, True)
        for _ in range(workers - len(active)):
            submit_next(regular, False)
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                task_file, is_orth = active.pop(future)
                yield task_file, future.result()
                submit_next(orth if is_orth else regular, is_orth)
                if is_orth and not any(flag for _, flag in active.values()):
                    submit_next(regular, False)


def _train_all_stages(sr_stages, hest_splits, prior, seen_count, n_panel, args, hw, gpu_workers, task_dir):
    from virtualst.server.geometry_warp import GEOMETRY_VERSION

    settings = {
        "lr": args.lr, "use_bf16": hw.use_bf16, "use_checkpointing": hw.use_checkpointing,
        "token_chunk_size": hw.token_chunk_size, "superres_geometry": GEOMETRY_VERSION,
    }
    results = {}
    with TemporaryDirectory(prefix="slides-", dir=args.cache_dir) as cache:
        cache = Path(cache)
        slide_paths = {}
        jobs = []
        task_settings = {}

        def slide_path(slide):
            key = id(slide)
            if key not in slide_paths:
                path = cache / f"slide-{len(slide_paths)}"
                _save_slide(path, slide)
                slide_paths[key] = path
            return slide_paths[key]

        def queue(stage, index, arm, identity, choices, worker, inputs):
            task_file = task_dir / f"{stage}__{index}__{arm}.json"
            task_settings[task_file] = {**settings, **choices, "arm": arm, "identity": identity}
            results[task_file] = (stage, identity, None)
            if args.resume and task_file.exists():
                saved = json.loads(task_file.read_text(encoding="utf-8"))
                if saved["settings"] == task_settings[task_file]:
                    results[task_file] = (stage, identity, saved["metrics"])
                    return
            jobs.append((task_file, worker, {**settings, **choices, "arm": arm, **inputs()}))

        for stage, slides in sr_stages.items():
            seed = args.seed + (1000 if stage == "s0_b_xenium" else 0)
            for s_idx, slide in enumerate(slides):
                identity = {"slide": slide.slide_id, "patient": slide.donor_id or slide.slide_id,
                            "wsi": slide.wsi_path, "crop_px": slide.crop_px, "spots": len(slide.coarse_xy)}
                for arm in SR_ARMS:
                    queue(stage, s_idx, arm, identity, {"s_idx": s_idx, "epochs": args.epochs_sr, "seed": seed},
                          _sr_worker_task, lambda: {"slide_path": slide_path(slide)})

        prior_path = cache / "prior.npy"

        def hest_inputs(split):
            if not prior_path.exists():
                np.save(prior_path, prior.embeddings, allow_pickle=False)
            return {"train_paths": [slide_path(s) for s in split.train_slides],
                    "held_paths": [slide_path(s) for s in split.held_slides], "prior_path": prior_path}

        for f_idx, split in enumerate(hest_splits):
            identity = {part: [s.slide_id for s in getattr(split, part)] for part in ("train_slides", "held_slides")}
            choices = {"fold_name": split.fold_name, "f_idx": f_idx, "seed": args.seed, "n_panel": n_panel,
                       "seen_count": seen_count, "epochs": args.epochs_hest}
            for arm in HEST_ARMS:
                queue("s0_c_hest", f_idx, arm, identity, choices, _hest_worker_task, lambda: hest_inputs(split))

        for task_file, metrics in _execute_jobs(jobs, gpu_workers):
            stage, identity, _ = results[task_file]
            results[task_file] = (stage, identity, metrics)
            _atomic_write_json(task_file, {"settings": task_settings[task_file], "metrics": metrics})

    cohorts = {}
    for stage, identity, metrics in results.values():
        for arm, row in metrics.items():
            patients = cohorts.setdefault(stage, {}).setdefault(arm, {})
            patient_rows = row if stage == "s0_c_hest" else {identity["patient"]: row}
            for patient, score in patient_rows.items():
                patients.setdefault(patient, []).append(score)
    return {
        stage: {arm: _mean_metrics([_mean_metrics(rows) for rows in patients.values()])
                for arm, patients in arms.items()}
        for stage, arms in cohorts.items()
    }


def _attach_real_features_superres(
    slides: list[SuperResSlide],
    extractors: list[FrozenPathologyExtractor],
    primary_name: str,
    cache_dir: Path,
    hw: HardwareProfile,
    batch_size: int,
    num_workers: int,
) -> None:
    out_size = extractors[0].spec.img_size
    for s in slides:
        if s.coarse_tokens is not None and s.coarse_cls is not None:
            continue
        if not s.wsi_path:
            raise ValueError(f"{s.slide_id}: wsi_path required to extract real encoder features")
        xy_for_wsi = s.coarse_xy_px if s.coarse_xy_px is not None else s.coarse_xy
        res_map = extract_multi_encoder_slide(
            extractors,
            s.slide_id,
            xy_for_wsi,
            lambda p=s.wsi_path, xy=xy_for_wsi, cp=s.crop_px, affine=s.patch_to_he: iter_wsi_patches(
                p,
                xy,
                crop_px=cp,
                out_size=out_size,
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=hw.prefetch_factor,
                pin_memory=hw.pin_memory,
                patch_to_he=affine,
            ),
            cache_dir=cache_dir,
            crop_px=s.crop_px,
            patch_to_he=s.patch_to_he,
            wsi_path=s.wsi_path,
        )
        if res_map[primary_name]["tokens"].shape[1] != s.fine_capture_w.shape[1]:
            raise ValueError(f"{s.slide_id}: primary encoder grid and capture weights differ")
        s.coarse_tokens = res_map[primary_name]["tokens"]
        s.coarse_cls = res_map[primary_name]["cls"]


def _attach_real_features_hest(
    slides: list[HestSlide],
    extractors: list[FrozenPathologyExtractor],
    primary_name: str,
    cache_dir: Path,
    hw: HardwareProfile,
    batch_size: int,
    num_workers: int,
) -> None:
    out_size = extractors[0].spec.img_size
    for s in slides:
        if s.tokens is not None and s.cls is not None:
            continue
        if not s.wsi_path:
            raise ValueError(f"{s.slide_id}: wsi_path required to extract real encoder features")
        res_map = extract_multi_encoder_slide(
            extractors,
            s.slide_id,
            s.xy,
            lambda p=s.wsi_path, xy=s.xy, cp=s.crop_px: iter_wsi_patches(
                p,
                xy,
                crop_px=cp,
                out_size=out_size,
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=hw.prefetch_factor,
                pin_memory=hw.pin_memory,
            ),
            cache_dir=cache_dir,
            crop_px=s.crop_px,
        )
        s.tokens = res_map[primary_name]["tokens"]
        s.cls = res_map[primary_name]["cls"]


def _render_markdown(payload: dict[str, Any]) -> str:
    verdict = payload["verdict"]
    lines = [
        "# HELIX (B ∘ A) Stage S0 Server Validation Report",
        "",
        f"- **Mode**: `{payload['mode']}` | **Encoder**: `{payload['encoder']}` | **Profile**: `{payload['profile']}` "
        f"(`gpu_workers={payload['gpu_workers']}`) | **Elapsed**: `{payload['elapsed_sec']:.1f}s`",
        f"- **Gate S0-1a (Visium HD 64→16 µm)**: `{'PASS' if verdict['gate_s0_1a_visium_hd'] else 'FAIL'}`",
        f"- **Gate S0-1b (Paired H&E–Xenium)**: `{'PASS' if verdict['gate_s0_1b_xenium'] else 'FAIL'}`",
        f"- **Gate S0-2 (HEST-1k UNI2-h E2/R=I/E3/E4)**: `{'PASS' if verdict['gate_s0_2_hest_uni2h'] else 'FAIL'}`",
        f"- **OVERALL DECISION**: **`{'GO TO STAGE S1' if verdict['overall_go_to_s1'] else 'HOLD & ITERATE IN S0'}`**",
        "",
    ]
    for title, key in (
        ("## S0-A: Visium HD (64 µm → 16 µm, Zero-Fine-Label τ*)", "s0_a_visium_hd"),
        ("## S0-B: Paired H&E–Xenium (55 µm → Cell Polygons, Zero-Fine-Label τ*)", "s0_b_xenium"),
    ):
        block = payload.get(key, {})
        lines.append(title)
        if not block:
            lines.append("_Skipped or no slides provided._\n")
            continue
        lines.append("| Arm | Within PCC ↑ | Within RMSE ↓ | Top-8 PCC ↑ | τ* | τ=0 Within RMSE ↓ | Capture Err |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for arm, m in block.items():
            tau0 = m.get("tau0_within_rmse", m["within_rmse"])
            lines.append(
                f"| `{arm}` | {m['within_pcc']:.4f} | {m['within_rmse']:.4f} | "
                f"{m['top8_pcc']:.4f} | {m['tau']:.3f} | {tau0:.4f} | {m['capture_err']:.2e} |"
            )
        lines.append("")

    hest = payload.get("s0_c_hest", {})
    lines.append("## S0-C: HEST-1k Multi-Patient 5-Fold CV + Tissue-Matched scRNA Prior")
    if hest:
        lines.append("| Arm | E1 PCC ↑ | E1 MSE ↓ | E2 Edge r ↑ | E2 β_cal → 1 | E3 Unseen PCC ↑ | E4 Mantel r ↑ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for arm, m in hest.items():
            lines.append(
                f"| `{arm}` | {m['e1_pcc']:.4f} | {m['e1_mse']:.4f} | {m['e2_edge_r']:.4f} | "
                f"{m['e2_beta_cal']:.3f} | {m['e3_unseen_pcc']:.4f} | {m['e4_mantel_r']:.4f} |"
            )
    else:
        lines.append("_Skipped or no slides provided._")
    lines.extend(("", "## Assumptions & Choices", "", "| Item | Choice |", "|---|---|"))
    lines.extend(f"| {key} | {value} |" for key, value in payload["assumptions_and_choices"].items())
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage S0 decisive server validation for HELIX (B o A).")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run full S0 pipeline on UNI2-h-shaped synthetic data.")
    parser.add_argument("--config", type=Path, default=None, help="JSON config describing Visium HD / Xenium / HEST paths.")
    parser.add_argument("--encoder", type=str, default="uni2-h", help="Primary encoder for training/eval.")
    parser.add_argument(
        "--encoders",
        type=str,
        default=None,
        help="Comma-separated encoders to extract in ONE WSI pass (e.g. 'uni2-h,virchow2' on 96 GB pro6000).",
    )
    parser.add_argument("--profile", type=str, default="auto", choices=("auto", "local", "4090", "a100", "pro6000"))
    parser.add_argument("--gpu-workers", type=int, default=None, help="Parallel CUDA worker processes sharing the GPU.")
    parser.add_argument("--extract-batch-size", type=int, default=None)
    parser.add_argument("--extract-workers", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "work" / "tmp" / "server_s0_cache")
    parser.add_argument("--out-prefix", type=Path, default=None)
    parser.add_argument("--epochs-sr", type=int, default=25)
    parser.add_argument("--epochs-hest", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile-encoder", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume completed per-task checkpoints.")
    args = parser.parse_args(argv)

    t0 = perf_counter()
    hw = resolve_hardware_profile(args.profile)
    gpu_workers = args.gpu_workers if args.gpu_workers is not None else hw.gpu_workers
    extract_bs = args.extract_batch_size if args.extract_batch_size is not None else hw.extract_batch_size
    extract_nw = args.extract_workers if args.extract_workers is not None else hw.extract_num_workers

    encoder_names = (
        [e.strip().lower() for e in args.encoders.split(",") if e.strip()]
        if args.encoders
        else [args.encoder.strip().lower()]
    )
    primary_enc = encoder_names[0]
    if len(encoder_names) > 1 and args.extract_batch_size is None:
        # Leave comfortable headroom when two ViT-H models are co-resident on GPU.
        extract_bs = max(64, extract_bs // len(encoder_names))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    task_dir = args.cache_dir / f"tasks_v2_{'syn' if args.dry_run_synthetic else primary_enc}"
    task_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[S0] profile={hw.name} | gpu_workers={gpu_workers} | extract_bs={extract_bs} "
        f"| extract_nw={extract_nw} | bf16={hw.use_bf16} | ckpt={hw.use_checkpointing}",
        flush=True,
    )

    if args.dry_run_synthetic:
        suite = make_synthetic_s0_suite(seed=args.seed)
        vhd_slides = suite["visium_hd"]
        xen_slides = suite["xenium"]
        hest_splits = suite["hest_splits"]
        seen_count = suite["hest_seen_count"]
        hest_n_panel = None
        prior = suite["tissue_prior"]
        mode = "synthetic_dry_run"
        encoder_used = "synthetic-debug (UNI2-h shape: 256x64, CLS=1536)"
        out_prefix = args.out_prefix or (ROOT / "results" / "server_s0_lockin_synthetic")
    else:
        if args.config is None or not args.config.exists():
            raise FileNotFoundError(
                "Provide --config <s0_config.json> for real server data, or --dry-run-synthetic for local test."
            )
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        extractors = [
            FrozenPathologyExtractor(
                enc,
                sketch_width=64,
                sketch_seed=args.seed,
                dtype="bfloat16" if hw.use_bf16 else "float32",
                compile_model=args.compile_encoder,
            )
            for enc in encoder_names
        ]
        g_size = extractors[0].spec.grid_size

        vhd_slides = [
            load_visium_hd_slide(
                item["dir"],
                slide_id=item.get("slide_id"),
                coarse_um=64,
                fine_um=16,
                grid_size=g_size,
                wsi_path=item.get("wsi_path"),
                donor_id=item.get("donor_id"),
                feature_slice_h5=item.get("feature_slice_h5"),
                feature_slice_origin_colrow=item.get("feature_slice_origin_colrow", (0., 0.)),
            )
            for item in cfg.get("visium_hd", [])
        ]
        _attach_real_features_superres(
            vhd_slides, extractors, primary_enc, args.cache_dir / "features", hw, extract_bs, extract_nw
        )

        xen_slides = [
            load_xenium_paired_slide(
                item["dir"],
                slide_id=item.get("slide_id"),
                donor_id=item.get("donor_id"),
                virtual_spot_um=item.get("virtual_spot_um", 55.0),
                grid_size=g_size,
                wsi_path=item.get("wsi_path"),
                alignment_csv=item.get("alignment_csv"),
                xenium_um_per_px=item.get("xenium_um_per_px", 0.2125),
            )
            for item in cfg.get("xenium", [])
        ]
        _attach_real_features_superres(
            xen_slides, extractors, primary_enc, args.cache_dir / "features", hw, extract_bs, extract_nw
        )

        hest_cfg = cfg.get("hest1k")
        if hest_cfg:
            hest_slides, hest_splits = load_hest1k_cohort(
                hest_cfg["dir"],
                organ=hest_cfg["organ"],
                max_patients=hest_cfg.get("max_patients", 40),
                n_folds=hest_cfg.get("n_folds", 5),
                seed=args.seed,
                st_tech=hest_cfg.get("st_tech"),
            )
            _attach_real_features_hest(
                hest_slides, extractors, primary_enc, args.cache_dir / "features", hw, extract_bs, extract_nw
            )
            # Align all slides strictly to genes shared with the external scRNA prior (ZERO ST-expression peeking!).
            # Pre-filter to top 2000 candidates by EXTERNAL scRNA prior expression alone; final top `n_panel`
            # ranking is performed strictly per-fold inside `split.train_slides` (zero held-out leakage!).
            import anndata as ad
            from scipy import sparse as sp

            prior_ad = ad.read_h5ad(hest_cfg["scrna_prior_h5ad"])
            prior_genes = [str(g) for g in prior_ad.var_names]
            prior_x = prior_ad.X.toarray() if sp.issparse(prior_ad.X) else np.asarray(prior_ad.X, dtype=np.float64)
            prior_mean = dict(zip(prior_genes, prior_x.mean(axis=0).tolist(), strict=True))

            common_genes = set(hest_slides[0].genes) & set(prior_genes)
            for sl in hest_slides[1:]:
                common_genes &= set(sl.genes)
            ordered_common = sorted(common_genes, key=lambda g: (-prior_mean[g], g))
            max_candidates = int(hest_cfg.get("max_candidate_genes", 2000))
            candidate_genes = tuple(ordered_common[: min(max_candidates, len(ordered_common))])
            for sl in hest_slides:
                gmap = {g: i for i, g in enumerate(sl.genes)}
                sl.counts = sl.counts[:, [gmap[g] for g in candidate_genes]]
                sl.genes = candidate_genes

            hest_n_panel = int(hest_cfg.get("n_panel", 300))
            seen_count = int(hest_cfg.get("n_seen", min(200, int(0.8 * min(hest_n_panel, len(candidate_genes))))))
            prior = build_tissue_matched_prior(hest_cfg["scrna_prior_h5ad"], candidate_genes, n_components=64)
        else:
            hest_splits, seen_count, hest_n_panel, prior = [], 0, None, None

        # Free frozen ViT-H VRAM completely before spawning parallel training workers!
        del extractors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        mode = "server_real"
        encoder_used = ",".join(encoder_names)
        out_prefix = args.out_prefix or (ROOT / "results" / f"server_s0_lockin_{primary_enc}")

    state = _train_all_stages(
        {"s0_a_visium_hd": vhd_slides, "s0_b_xenium": xen_slides},
        hest_splits, prior, seen_count, hest_n_panel, args, hw, gpu_workers, task_dir,
    )

    verdict = evaluate_s0_gates(state)
    payload = {
        "mode": mode,
        "encoder": encoder_used,
        "profile": hw.name,
        "gpu_workers": gpu_workers,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "assumptions_and_choices": {
            "Split and aggregation": "S0-A/B use within-slide coarse supervision, two spatial calibration folds, "
            "and fine-only scoring. S0-C holds out entire patients. Metrics are averaged within and then across patients; "
            "missing SR donor IDs use slide IDs.",
            "Visium HD": "64 µm to 16 µm. Crops use the full-resolution bin pitch. Complete 4×4 child blocks are scored.",
            "SR objective": "Coarse NB2 on the existing gene panels. Tau=0 uses each model's predicted parent mass "
            "and capture-area weights. Uniform_Split uses DeepSpot_Style_CoarseAgg.",
            "HEST target": f"Fold-training abundance ranks up to {hest_n_panel or len(prior.genes) if prior else 0} genes "
            f"among prior candidates. log1p(10,000 × count / max(seen-gene library size, 1)) uses {seen_count} seen genes.",
            "HEST structural losses": "Top 16 pooled training-spot PCA axes. Mantel terms use symmetric split-half "
            "cross-correlation with positive split-half variance. Sample up to 256 edges from each jump stratum.",
            "HEST open transfer and TTT": "Episode weights 0.30 expression and 0.50 readout regression. First-order "
            "TTT uses evenly spaced 15% held-slide masks and an auxiliary training loss weighted 0.05.",
            "Optimization": f"AdamW with weight decay 1e-4 and cosine decay. Seed {args.seed}; LR {args.lr:g}; "
            f"{args.epochs_sr} SR and {args.epochs_hest} HEST epochs. One concurrent OrthProto task.",
        },
        **state,
        "verdict": {
            "gate_s0_1a_visium_hd": verdict.gate_s0_1a_visium_hd,
            "gate_s0_1b_xenium": verdict.gate_s0_1b_xenium,
            "gate_s0_2_hest_uni2h": verdict.gate_s0_2_hest_uni2h,
            "overall_go_to_s1": verdict.overall_go_to_s1,
            "details": verdict.details,
        },
    }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    _atomic_write_json(json_path, payload)
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote S0 report to {md_path} and {json_path} in {payload['elapsed_sec']:.1f}s")
    print(f"Overall S0 Verdict: {'GO TO STAGE S1' if verdict.overall_go_to_s1 else 'HOLD & ITERATE IN S0'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
