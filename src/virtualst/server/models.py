"""Encoder-agnostic HELIX (B o A) server models, fast spatial graph builder, and S0 gate evaluator.

Preserves the exact verified mathematical engines from:
- `src/virtualst/models/helix_a.py` (SheafPeronaMalikTransport, AdaLNZero, OpenGeneTransfer)
- `src/virtualst/models/helix_b.py` (OrthogonalPrototypeResidualDecoder, reallocate_amplitude, fit_amplitude)
while generalizing cleanly to arbitrary foundation encoder dimensions (`UNI2-h` 1536d / 256 tokens,
`Virchow2` 2560d / 256 tokens, `Kaiko` 768d / 196 tokens) and variable-child-count capture geometries
(`Visium HD` 16->8/2 um and paired `H&E-Xenium` cell polygons).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..models.helix_b import reallocate_amplitude

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = nn = F = checkpoint = None

if torch is not None:
    from ..models.helix_a import (
        AdaLNZero,
        DecoupledLinearHead,
        Expression,
        OpenGeneTransfer,
        SheafPeronaMalikTransport,
        SlideTTTFiLMAdapter,
        TissueGraph,
        center,
        neighbor_mean,
    )
    from ..models.helix_b import OrthogonalPrototypeResidualDecoder


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _physical_edges_kdtree(xy: np.ndarray, neighbors: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """O(N log N) exact kNN physical graph builder scaling cleanly to Visium HD / Xenium."""
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    if n < 2:
        return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)
    k = min(neighbors, n - 1)
    tree = cKDTree(xy)
    dists, idxs = tree.query(xy, k=k + 1)
    # Drop self (distance 0, column 0); guard duplicate coordinates gracefully.
    nn = idxs[:, 1 : k + 1]
    distances = dists[:, 1 : k + 1]
    nearest = distances[:, 0]
    positive_nearest = nearest[nearest > 0]
    if len(positive_nearest) == 0:
        raise ValueError("All spatial coordinates are identical")
    pitch = float(np.median(positive_nearest))
    source = np.repeat(np.arange(n, dtype=np.int64), k)
    target = nn.ravel().astype(np.int64)
    dist_flat = distances.ravel()
    local = np.minimum(nearest[source], nearest[target]).clip(0.75 * pitch, 1.25 * pitch)
    keep = (dist_flat > 0) & (dist_flat <= 1.8 * local) & (dist_flat <= 1.8 * pitch)
    if not np.any(keep):
        # Fallback: keep nearest positive neighbor per node so graph is never degenerate.
        keep = (dist_flat > 0) & (np.tile(np.arange(k), n) == 0)
    pairs = np.unique(np.sort(np.column_stack((source[keep], target[keep])), axis=1), axis=0)
    i, j = pairs.T
    return pairs.T.astype(np.int64), (np.linalg.norm(xy[i] - xy[j], axis=1) / pitch).astype(np.float32)


def _boundary_strips_general(tokens: np.ndarray, edges: np.ndarray, unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract [E, 4, 64] tangential boundary strips for any GxG token grid (14x14, 16x16, ...)."""
    n_tok = tokens.shape[1]
    g = int(round(math.sqrt(n_tok)))
    if g * g != n_tok:
        raise ValueError(f"Expected square spatial token grid G*G, got {n_tok}")
    facing = 2 * g  # 28 for G=14, 32 for G=16
    per_bin = facing / 4.0  # 7.0 for G=14, 8.0 for G=16

    coords = np.stack(np.meshgrid(np.arange(g), np.arange(g)), axis=-1).reshape(n_tok, 2) - (g - 1) / 2.0
    tangent = np.column_stack((-unit[:, 1], unit[:, 0]))
    t = tangent @ coords.T
    normal = unit @ coords.T

    borders = []
    for spot, sign in zip(edges, (1, -1)):
        order = np.argsort(-sign * normal, axis=1, kind="stable")[:, :facing]
        tangent_order = np.argsort(np.take_along_axis(t, order, axis=1), axis=1, kind="stable")
        order = np.take_along_axis(order, tangent_order, axis=1)
        tangential = np.take_along_axis(t, order, axis=1)
        boundary = np.abs(np.diff(tangential, axis=1)) > 1e-8
        rank = np.arange(facing)[None, :]
        edge_count = len(order)
        left = np.maximum.accumulate(
            np.where(np.column_stack((np.ones(edge_count, bool), boundary)), rank, 0), axis=1
        )
        right = np.minimum.accumulate(
            np.where(np.column_stack((boundary, np.ones(edge_count, bool))), rank + 1, facing)[:, ::-1], axis=1
        )[:, ::-1]
        cuts = np.arange(4)[None, :, None] * per_bin
        overlap = np.minimum(right[:, None, :], cuts + per_bin) - np.maximum(left[:, None, :], cuts)
        weights = (overlap.clip(0.0) / (right - left)[:, None, :] / per_bin).astype(np.float32)
        borders.append(weights @ tokens[spot[:, None], order].astype(np.float32))
    return borders[0], borders[1]


def build_spatial_graph(tokens_64: np.ndarray, xy: np.ndarray, *, neighbors: int = 6, seed: int = 42, device=None):
    """Build TissueGraph (exact contract of SheafPeronaMalikTransport) for any GxG token grid."""
    if torch is None:
        raise RuntimeError("PyTorch is required to instantiate TissueGraph")
    tokens = np.asarray(tokens_64)
    if tokens.ndim != 3 or tokens.shape[2] != 64:
        raise ValueError(f"Expected 64d sketched tokens [N, G*G, 64], got {tokens.shape}")
    xy = np.asarray(xy, dtype=np.float64)
    edges, distance = _physical_edges_kdtree(xy, neighbors=neighbors)
    i, j = edges
    if len(i) == 0:
        left = np.zeros((0, 4, 64), dtype=np.float32)
        right = np.zeros((0, 4, 64), dtype=np.float32)
        jump = np.zeros(0, dtype=np.float32)
        mmd = np.zeros(0, dtype=np.float32)
        node = np.zeros(len(xy), dtype=np.float32)
        max_deg = 0
    else:
        delta = xy[j] - xy[i]
        unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
        left, right = _boundary_strips_general(tokens, edges, unit)
        denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
        dot = (left * right).sum(-1)
        cosine = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)
        both_zero = (np.linalg.norm(left, axis=-1) <= 1e-12) & (np.linalg.norm(right, axis=-1) <= 1e-12)
        cosine[both_zero] = 1.0
        jump = (1.0 - cosine.clip(-1.0, 1.0)).mean(1).astype(np.float32)

        rng = np.random.default_rng(_stable_seed(seed, "mmd"))
        freqs = (rng.standard_normal((64, 32)) / 8.0).astype(np.float32)
        summary = np.concatenate(
            [
                np.concatenate((np.cos(phase).mean(1), np.sin(phase).mean(1)), axis=1)
                for chunk in np.array_split(tokens, max(1, math.ceil(len(tokens) / 64)))
                for phase in [chunk.astype(np.float32) @ freqs]
            ]
        )
        mmd = (np.mean((summary[i] - summary[j]) ** 2, axis=1) * 2.0).astype(np.float32)
        degree = np.bincount(np.r_[i, j], minlength=len(xy))
        node = np.zeros(len(xy), dtype=np.float32)
        np.add.at(node, i, jump)
        np.add.at(node, j, jump)
        node /= np.maximum(degree, 1)
        max_deg = int(degree.max(initial=0))

    dev = torch.device(device) if device is not None else torch.device("cpu")
    return TissueGraph(
        edges=torch.as_tensor(edges, dtype=torch.long, device=dev),
        left=torch.as_tensor(left, dtype=torch.float32, device=dev),
        right=torch.as_tensor(right, dtype=torch.float32, device=dev),
        jump=torch.as_tensor(jump, dtype=torch.float32, device=dev),
        mmd=torch.as_tensor(mmd, dtype=torch.float32, device=dev),
        distance=torch.as_tensor(distance, dtype=torch.float32, device=dev),
        node_jump=torch.as_tensor(node, dtype=torch.float32, device=dev),
        max_degree=max(max_deg, 1),
    )


def calibrate_rates_variable_groups(
    coarse_rates: np.ndarray,
    coarse_quadrature: np.ndarray,
    fine_parent: np.ndarray,
    fine_capture_w: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, float]:
    """Zero-fine-label amplitude calibration for variable-child-count parents (Visium HD & Xenium).

    Streams per-parent without EVER allocating `[N_fine, T, G]` (prevents 259 GiB RAM OOM on Visium HD).
    Returns:
      - calibrated_fine [N_fine, G] FP64
      - max_rel_conservation_error (strictly < 1e-12)
    """
    rates = np.asarray(coarse_rates, dtype=np.float64)
    c_quad = np.asarray(coarse_quadrature, dtype=np.float64)
    parents = np.asarray(fine_parent, dtype=np.int64)
    f_w = np.asarray(fine_capture_w, dtype=np.float64)

    n_fine = len(parents)
    n_genes = rates.shape[-1]
    calibrated = np.empty((n_fine, n_genes), dtype=np.float64)
    child_areas = f_w.sum(axis=1)

    order = np.argsort(parents, kind="stable")
    sorted_p = parents[order]
    uniq_p, starts, counts = np.unique(sorted_p, return_index=True, return_counts=True)

    max_err = 0.0
    for p_idx, st, cnt in zip(uniq_p, starts, counts, strict=True):
        idx = order[st : st + cnt]
        p_rates = rates[p_idx]  # [T, G]
        raw_grp = (f_w[idx] @ p_rates)[None, :, :]  # [1, M, G]
        area_grp = child_areas[idx][None, :]  # [1, M]
        cal_grp = reallocate_amplitude(raw_grp, area_grp, float(tau))[0]
        calibrated[idx] = cal_grp
        p_sum = cal_grp.sum(axis=0)
        ref = c_quad[p_idx] @ p_rates
        err = float(np.max(np.abs(p_sum - ref) / np.maximum(1.0, np.abs(ref))))
        if err > max_err:
            max_err = err

    if not np.isfinite(max_err) or max_err >= 1e-12:
        raise ValueError(f"Variable-group capture conservation violated: {max_err:.3e}")
    return calibrated, max_err


def spatial_tile_batches(xy: np.ndarray, indices: np.ndarray, tile_size: int = 1024) -> list[np.ndarray]:
    """Partition selected spot indices into spatially contiguous tiles to minimize 2-hop halos."""
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) <= tile_size:
        return [idx]
    pts = np.asarray(xy[idx], dtype=np.float64)
    # Recursive KD-style median split produces compact square-like tiles with minimal perimeter!
    tiles: list[np.ndarray] = []
    stack: list[np.ndarray] = [idx]
    while stack:
        cur = stack.pop()
        if len(cur) <= tile_size:
            tiles.append(cur)
            continue
        p = xy[cur]
        span = p.max(axis=0) - p.min(axis=0)
        axis = int(np.argmax(span))
        order = np.argsort(p[:, axis], kind="stable")
        mid = len(order) // 2
        stack.append(cur[order[mid:]])
        stack.append(cur[order[:mid]])
    return tiles


if torch is not None:

    def induced_k_hop_subgraph(
        graph: TissueGraph,
        core_indices: np.ndarray | torch.Tensor,
        *,
        hops: int = 2,
    ) -> tuple[torch.Tensor, TissueGraph, int]:
        """Extract exact k-hop halo subgraph around `core_indices`, preserving global `max_degree`.

        Returns (node_ids_in_full_graph [N_sub], sub_graph, n_core) where node_ids[:n_core] == core_indices.
        Because `max_degree` is preserved and all edges within `hops` of core nodes are retained,
        `SheafPeronaMalikTransport(steps=hops)` on `sub_graph` is mathematically identical on `[:n_core]`!
        """
        dev = graph.edges.device
        core = torch.as_tensor(core_indices, dtype=torch.long, device=dev)
        n_core = int(len(core))
        if graph.edges.shape[1] == 0:
            return core, graph, n_core

        src, dst = graph.edges
        n_nodes = int(len(graph.node_jump))
        in_sub = torch.zeros(n_nodes, dtype=torch.bool, device=dev)
        in_sub[core] = True
        frontier = in_sub.clone()
        for _ in range(hops):
            e_hit = frontier[src] | frontier[dst]
            if not bool(e_hit.any()):
                break
            nxt = torch.zeros(n_nodes, dtype=torch.bool, device=dev)
            nxt[src[e_hit]] = True
            nxt[dst[e_hit]] = True
            frontier = nxt & ~in_sub
            in_sub |= nxt

        halo = torch.nonzero(in_sub & ~torch.zeros(n_nodes, dtype=torch.bool, device=dev).scatter_(0, core, True), as_tuple=False).flatten()
        node_ids = torch.cat((core, halo), dim=0)
        remap = torch.full((n_nodes,), -1, dtype=torch.long, device=dev)
        remap[node_ids] = torch.arange(len(node_ids), dtype=torch.long, device=dev)

        keep_e = in_sub[src] & in_sub[dst]
        sub_edges = torch.stack((remap[src[keep_e]], remap[dst[keep_e]]), dim=0)
        sub_graph = TissueGraph(
            edges=sub_edges,
            left=graph.left[keep_e],
            right=graph.right[keep_e],
            jump=graph.jump[keep_e],
            mmd=graph.mmd[keep_e],
            distance=graph.distance[keep_e],
            node_jump=graph.node_jump[node_ids],
            max_degree=graph.max_degree,
        )
        return node_ids, sub_graph, n_core

    @torch.no_grad()
    def predict_and_calibrate_streaming(
        model: "ServerHELIX_BA_Field",
        tokens_cpu: np.ndarray | torch.Tensor,
        cls_cpu: np.ndarray | torch.Tensor,
        fourier_cpu: np.ndarray | torch.Tensor,
        full_graph: TissueGraph,
        coarse_xy: np.ndarray,
        coarse_quadrature: np.ndarray,
        fine_parent: np.ndarray,
        fine_capture_w: np.ndarray,
        tau: float,
        *,
        device: torch.device,
        tile_size: int = 1024,
    ) -> tuple[np.ndarray, float]:
        """Stream tile-by-tile FP64 sub-spot inference & calibration (< 1 GiB RAM even for 137k Visium HD bins!)."""
        model.eval()
        parents = np.asarray(fine_parent, dtype=np.int64)
        f_w = np.asarray(fine_capture_w, dtype=np.float64)
        c_quad = np.asarray(coarse_quadrature, dtype=np.float64)
        n_fine = len(parents)
        n_genes = int(model.log_phi.numel())
        calibrated = np.empty((n_fine, n_genes), dtype=np.float64)
        child_areas = f_w.sum(axis=1)

        order = np.argsort(parents, kind="stable")
        sorted_p = parents[order]
        uniq_p, starts, counts = np.unique(sorted_p, return_index=True, return_counts=True)
        parent_to_span = {int(p): (int(st), int(cnt)) for p, st, cnt in zip(uniq_p, starts, counts, strict=True)}

        tiles = spatial_tile_batches(coarse_xy, uniq_p, tile_size=tile_size)
        tokens, cls, fourier = (torch.as_tensor(x, device=device) for x in (tokens_cpu, cls_cpu, fourier_cpu))
        max_err = 0.0
        for core_np in tiles:
            node_ids, sub_graph, n_core = induced_k_hop_subgraph(full_graph, core_np, hops=2)
            rates_tile = model(tokens[node_ids], cls[node_ids], fourier[node_ids[:n_core]], sub_graph,
                               selected=n_core).cpu().numpy()

            for local_i, p_idx in enumerate(core_np):
                st, cnt = parent_to_span[int(p_idx)]
                idx = order[st : st + cnt]
                p_rates = rates_tile[local_i]  # [T, G]
                raw_grp = (f_w[idx] @ p_rates)[None, :, :]
                area_grp = child_areas[idx][None, :]
                cal_grp = reallocate_amplitude(raw_grp, area_grp, float(tau))[0]
                calibrated[idx] = cal_grp
                p_sum = cal_grp.sum(axis=0)
                ref = c_quad[p_idx] @ p_rates
                err = float(np.max(np.abs(p_sum - ref) / np.maximum(1.0, np.abs(ref))))
                if err > max_err:
                    max_err = err

        if not np.isfinite(max_err) or max_err >= 1e-12:
            raise ValueError(f"Streaming capture conservation violated: {max_err:.3e}")
        return calibrated, max_err

    class ServerDeepSetsSpotEncoder(nn.Module):
        """Encoder-agnostic DeepSets(mean + std) + CLS spot trunk (cls_dim=768/1280/1536/2560)."""

        def __init__(
            self,
            token_dim: int = 64,
            cls_dim: int = 1536,
            *,
            use_checkpointing: bool = False,
            chunk_size: int = 0,
        ):
            super().__init__()
            self.use_checkpointing = bool(use_checkpointing)
            self.chunk_size = int(chunk_size)
            self.embed = nn.Sequential(nn.Linear(token_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.cls_norm = nn.LayerNorm(cls_dim)
            self.cls = nn.Linear(cls_dim, 64)
            self.fuse = nn.Sequential(nn.Linear(192, 128), nn.GELU())

        def _chunk(self, tokens: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
            embedded = self.embed(tokens.to(self.embed[0].weight.dtype))
            variance, mean = torch.var_mean(embedded.float(), dim=1, correction=0)
            projected_cls = self.cls(self.cls_norm(cls.float()))
            return self.fuse(torch.cat((mean, variance.clamp_min(1e-8).sqrt(), projected_cls), dim=-1))

        def forward(self, tokens: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
            if self.chunk_size <= 0 and not self.use_checkpointing:
                return self._chunk(tokens, cls)
            step = self.chunk_size if self.chunk_size > 0 else 128
            return torch.cat(
                [
                    checkpoint(self._chunk, t, c, use_reentrant=False)
                    if (self.training and self.use_checkpointing)
                    else self._chunk(t, c)
                    for t, c in zip(tokens.split(step), cls.split(step))
                ]
            )

    class ServerHELIX_A(nn.Module):
        """Encoder-agnostic HELIX-A v3 + dropout=0.2 + exact R=I sheaf ablation toggle."""

        def __init__(
            self,
            prior_dim: int,
            n_seen: int,
            *,
            cls_dim: int = 1536,
            token_dim: int = 64,
            dropout: float = 0.2,
            identity_maps: bool = False,
            use_pm_gate: bool = True,
            use_ttt: bool = True,
            steps: int = 2,
            n_heads: int = 3,
            open_mode: str = "bridge",
            use_checkpointing: bool = False,
            chunk_size: int = 0,
        ):
            super().__init__()
            self.n_seen = n_seen
            self.n_heads = n_heads
            self.use_ttt = use_ttt
            self.use_sheaf = True
            self.encoder = ServerDeepSetsSpotEncoder(
                token_dim=token_dim,
                cls_dim=cls_dim,
                use_checkpointing=use_checkpointing,
                chunk_size=chunk_size,
            )
            self.to_fiber = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64))
            self.adapter = SlideTTTFiLMAdapter()
            self.transport = SheafPeronaMalikTransport(
                steps=steps,
                use_orthogonal_maps=True,
                use_pm_gate=use_pm_gate,
                program_selective_gate=True,
            )
            if identity_maps:
                # Delete restriction map AFTER init so common weights share identical init streams.
                self.transport.restriction = None
                self.transport.use_orthogonal_maps = False
            self.global_attention = nn.MultiheadAttention(64, 4, batch_first=True)
            self.sheaf_residual = nn.Sequential(
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 256),
            )
            nn.init.zeros_(self.sheaf_residual[-1].weight)
            nn.init.zeros_(self.sheaf_residual[-1].bias)
            self.sheaf_scale = nn.Parameter(torch.ones(()))
            self.members = nn.ModuleList(
                [
                    nn.ModuleList(
                        (
                            nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 64)),
                            AdaLNZero(),
                            DecoupledLinearHead(64, n_seen),
                        )
                    )
                    for _ in range(n_heads)
                ]
            )
            self.program_dim = n_heads * 64
            self.native_head = nn.Linear(self.program_dim, n_seen)
            self.phi = nn.Parameter(torch.zeros(n_seen))
            self.open_transfer = OpenGeneTransfer(prior_dim, 2 * self.program_dim + 1, open_mode)

        def slide_state(self, tokens, cls, graph, masked, create_graph=False):
            h = self.encoder(tokens, cls).float()
            if not self.use_ttt:
                return h, h.new_zeros(16), h.new_zeros(())
            z, aux = self.adapter.adapt(
                self.to_fiber(h).float(),
                tokens.mean(1, dtype=torch.float32),
                graph,
                masked,
                create_graph=create_graph,
                auxiliary=self.training,
            )
            return h, z, aux

        def spatial_features(self, h_spot, z, graph):
            h_nbr = neighbor_mean(h_spot, *graph.directed())
            f_base = torch.cat((h_spot, h_nbr), dim=-1)
            if not self.use_sheaf:
                return f_base
            s0 = self.to_fiber(h_spot).float()
            sheaf = self.transport(s0, graph, z if self.use_ttt else torch.zeros_like(z))
            slide = sheaf[None]
            global_context = self.global_attention(slide, slide, slide, need_weights=False)[0][0]
            residual = self.sheaf_residual(
                torch.cat((sheaf, s0 - sheaf, global_context, global_context.mean(0).expand_as(sheaf)), dim=-1)
            )
            return f_base + self.sheaf_scale * residual

        def seen_weights(self):
            heads = [head for _, _, head in self.members]
            local = torch.cat([head.local.weight for head in heads], dim=1)
            level = torch.cat([head.level.weight for head in heads], dim=1)
            bias = torch.stack([head.level.bias for head in heads]).mean(0)
            return torch.cat((local, level, bias[:, None]), dim=1)

        def read_seen(self, h, z, graph):
            spatial = self.spatial_features(h, z, graph)
            programs, predictions = [], []
            for features, modulation, head in self.members:
                p = features(spatial)
                p = modulation(p, z) if self.use_ttt else p
                programs.append(p.float())
                predictions.append(head(p).float())
            log_cpm = torch.stack(predictions).mean(0)
            p_all = torch.cat(programs, dim=-1) / self.n_heads
            native = F.softplus(self.native_head(p_all.detach()).float()) + 1e-5
            return Expression(log_cpm, native, F.softplus(self.phi) + 0.05), p_all

        def decode_open(self, p_all, weights):
            local, level, bias = weights.split((self.program_dim, self.program_dim, 1), dim=-1)
            with torch.autocast(p_all.device.type, enabled=False):
                p = p_all.detach().float()
                return center(p @ local.float().T) + p.mean(0) @ level.float().T + bias[:, 0]

        def read_state(self, h, z, graph, prior):
            seen, p_all = self.read_seen(h, z, graph)
            if len(prior) == self.n_seen:
                return seen
            weights = self.open_transfer(prior[self.n_seen :], prior[: self.n_seen], self.seen_weights())
            return seen._replace(log_cpm=torch.cat((seen.log_cpm, self.decode_open(p_all, weights)), dim=-1))

        def forward(self, tokens, cls, graph, prior, masked, *, create_graph=False):
            h, z, aux = self.slide_state(tokens, cls, graph, masked, create_graph)
            return self.read_state(h, z, graph, prior), aux

    class ServerUnifiedBAEngine(nn.Module):
        """Encoder-agnostic unified B o A context engine (DeepSets + SO(8) Sheaf x PM)."""

        def __init__(
            self,
            token_dim: int = 64,
            cls_dim: int = 1536,
            dropout: float = 0.2,
            identity_maps: bool = False,
            *,
            use_checkpointing: bool = False,
            chunk_size: int = 0,
        ):
            super().__init__()
            self.spot_enc = ServerDeepSetsSpotEncoder(
                token_dim=token_dim,
                cls_dim=cls_dim,
                use_checkpointing=use_checkpointing,
                chunk_size=chunk_size,
            )
            self.fiber = nn.Linear(128, 64)
            self.transport = SheafPeronaMalikTransport(steps=2, use_orthogonal_maps=True)
            if identity_maps:
                self.transport.restriction = None
                self.transport.use_orthogonal_maps = False
            self.residual = nn.Sequential(
                nn.Linear(128, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 256)
            )
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
            self.context = nn.Sequential(nn.Linear(256, 128), nn.GELU())

        def forward(self, tokens: torch.Tensor, cls: torch.Tensor, graph: TissueGraph, selected: int | None = None):
            n_sel = len(tokens) if selected is None else selected
            h = self.spot_enc(tokens, cls)
            nbr = neighbor_mean(h, *graph.directed())
            base = torch.cat((h, nbr), dim=-1)[:n_sel]
            s0 = self.fiber(h).float()
            sheaf = self.transport(s0, graph, s0.new_zeros(16))
            residual = self.residual(torch.cat((sheaf[:n_sel], (s0 - sheaf)[:n_sel]), dim=-1))
            return self.context(base + residual)

    class SubSpotAnisotropicRefiner(nn.Module):
        """One conservative Perona–Malik step on each square token grid."""

        def __init__(self, kappa: float = 0.2):
            super().__init__()
            self.kappa = kappa
            self.residual_scale = nn.Parameter(torch.zeros(()))

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            side = math.isqrt(tokens.shape[1])
            grid = tokens.float().unflatten(1, (side, side))
            unit = F.normalize(grid, dim=-1)
            jump_x = (1 - (unit[:, :, 1:] * unit[:, :, :-1]).sum(-1, keepdim=True)).clamp_min(0)
            jump_y = (1 - (unit[:, 1:] * unit[:, :-1]).sum(-1, keepdim=True)).clamp_min(0)
            flux_x = (grid[:, :, 1:] - grid[:, :, :-1]) / (1 + (jump_x / self.kappa).square())
            flux_y = (grid[:, 1:] - grid[:, :-1]) / (1 + (jump_y / self.kappa).square())
            horizontal = F.pad(flux_x, (0, 0, 0, 1)) - F.pad(flux_x, (0, 0, 1, 0))
            vertical = F.pad(flux_y, (0, 0, 0, 0, 0, 1)) - F.pad(flux_y, (0, 0, 0, 0, 1, 0))
            step = self.residual_scale.clamp(0, 1) / 4
            return tokens + (step * (horizontal + vertical)).flatten(1, 2).to(tokens.dtype)

    class ServerHELIX_BA_Field(nn.Module):
        """Encoder-agnostic sub-spot continuous rate field supporting 196 or 256 tokens & arbitrary CLS dim.

        Arms:
          - iStar_Style_SumMIL
          - DeepSpot_Style_CoarseAgg
          - HELIX_BA_FreeHead
          - HELIX_BA_OrthProto
          - HELIX_BA_IdentityMaps (ablation: R=I)
        """

        ARMS = (
            "iStar_Style_SumMIL",
            "DeepSpot_Style_CoarseAgg",
            "HELIX_BA_FreeHead",
            "HELIX_BA_OrthProto",
            "HELIX_BA_IdentityMaps",
        )

        def __init__(
            self,
            arm: str,
            scale: np.ndarray,
            *,
            cls_dim: int = 1536,
            token_dim: int = 64,
            prototypes: np.ndarray | None = None,
            dropout: float = 0.2,
            use_checkpointing: bool = False,
            chunk_size: int = 0,
        ):
            super().__init__()
            if arm not in self.ARMS:
                raise ValueError(f"Unknown arm '{arm}'. Expected one of {self.ARMS}")
            self.arm = arm
            self.contextual = arm.startswith("HELIX_BA_")
            self.pool = arm == "DeepSpot_Style_CoarseAgg"
            self.factorized = arm == "HELIX_BA_OrthProto"
            self.use_checkpointing = bool(use_checkpointing)
            self.chunk_size = int(chunk_size)
            identity_maps = arm == "HELIX_BA_IdentityMaps"

            self.engine = (
                ServerUnifiedBAEngine(
                    token_dim=token_dim,
                    cls_dim=cls_dim,
                    dropout=dropout,
                    identity_maps=identity_maps,
                    use_checkpointing=use_checkpointing,
                    chunk_size=chunk_size,
                )
                if self.contextual
                else None
            )
            self.cls = None if self.contextual else nn.Sequential(nn.LayerNorm(cls_dim), nn.Linear(cls_dim, 64))
            self.refiner = SubSpotAnisotropicRefiner() if self.contextual else None
            ctx_width = 128 if self.contextual else (64 + token_dim * int(self.pool))
            self.patch = nn.Sequential(
                nn.Linear(token_dim + 32 + ctx_width, 96),
                nn.GELU(),
                nn.Linear(96, 64),
                nn.GELU(),
            )
            self.head = (
                OrthogonalPrototypeResidualDecoder(64, prototypes)
                if self.factorized
                else nn.Linear(64, len(scale))
            )
            self.register_buffer(
                "rate_scale",
                torch.as_tensor(np.sum(scale) if self.factorized else scale, dtype=torch.float32),
            )
            self.log_phi = nn.Parameter(torch.full((len(scale),), math.log(5.0), dtype=torch.float32))

        def _patch_features(self, patches, fourier, context):
            if self.refiner is not None:
                patches = self.refiner(patches)
            features = torch.cat((patches.float(), fourier.float(), context[:, None].expand(-1, patches.shape[1], -1)),
                                 dim=-1)
            return self.patch(features)

        def _prototype_rates(self, hidden):
            with torch.autocast(hidden.device.type, enabled=False):
                return self.rate_scale * self.head(hidden.float(), audit=not self.training)

        def _capture_prototypes(self, patches, fourier, context, quadrature):
            hidden = self._patch_features(patches, fourier, context)
            rates = self._prototype_rates(hidden.flatten(0, 1)).unflatten(0, patches.shape[:2])
            return (rates * quadrature[..., None]).sum(dim=1)

        def forward(
            self,
            tokens: torch.Tensor,
            cls: torch.Tensor,
            fourier_xy: torch.Tensor,
            graph: TissueGraph,
            selected: int | None = None,
            quadrature: torch.Tensor | None = None,
        ) -> torch.Tensor:
            n_sel = len(tokens) if selected is None else selected
            patches = tokens[:n_sel]
            fourier = fourier_xy[:n_sel]
            t_count = patches.shape[1]
            if self.contextual:
                context = self.engine(tokens, cls, graph, selected=n_sel)
            else:
                context = self.cls(cls[:n_sel].float())
                if self.pool:
                    context = torch.cat((context, patches.mean(dim=1, dtype=torch.float32)), dim=-1)
            if self.factorized and quadrature is not None:
                # Checkpoint the capture integral itself so training only retains [spots, genes].
                spots = max(1, min(self.chunk_size or 1024, 1024) // t_count)
                packs = zip(*(x.split(spots) for x in (patches, fourier, context, quadrature)), strict=True)
                return torch.cat([
                    checkpoint(self._capture_prototypes, *pack, use_reentrant=False)
                    if self.training and self.use_checkpointing else self._capture_prototypes(*pack)
                    for pack in packs
                ])
            hidden = self._patch_features(patches, fourier, context)
            if self.factorized:
                chunks = hidden.flatten(0, 1).split(min(self.chunk_size or 1024, 1024))
                rates = torch.cat([
                    checkpoint(self._prototype_rates, h, use_reentrant=False)
                    if self.training and self.use_checkpointing else self._prototype_rates(h)
                    for h in chunks
                ]).reshape(n_sel, t_count, -1)
            else:
                rates = self.rate_scale * (F.softplus(self.head(hidden).float()) + 1e-7)
            return rates if quadrature is None else (rates * quadrature[..., None]).sum(dim=1)


@dataclass
class S0GateVerdict:
    gate_s0_1a_visium_hd: bool
    gate_s0_1b_xenium: bool
    gate_s0_2_hest_uni2h: bool
    overall_go_to_s1: bool
    details: dict[str, Any]


def evaluate_s0_gates(s0_results: dict[str, Any]) -> S0GateVerdict:
    """Apply the explicit S0 Go/No-Go criteria from SERVER_VALIDATION_PLAN.md."""
    details: dict[str, Any] = {}

    def _check_sr_gate(block: dict[str, Any], key: str) -> bool:
        if not block:
            details[key] = {"status": "missing"}
            return False
        helix_arms = [a for a in ("HELIX_BA_OrthProto", "HELIX_BA_FreeHead") if a in block]
        baselines = [a for a in ("iStar_Style_SumMIL", "DeepSpot_Style_CoarseAgg") if a in block]
        if not helix_arms or not baselines:
            details[key] = {"status": "incomplete_arms"}
            return False
        best_base_pcc = max(block[b]["within_pcc"] for b in baselines)
        best_base_rmse = min(block[b]["within_rmse"] for b in baselines)
        best_base_top8 = max(block[b]["top8_pcc"] for b in baselines)
        uniform_rmse = block.get("Uniform_Split", {}).get("within_rmse", float("inf"))

        arm_checks = {}
        passed_any = False
        for h in helix_arms:
            m = block[h]
            wins = int(m["within_pcc"] > best_base_pcc) + int(m["within_rmse"] < best_base_rmse) + int(
                m["top8_pcc"] > best_base_top8
            )
            beats_uniform = m["within_rmse"] < uniform_rmse
            conserved = m.get("capture_err", 1.0) < 1e-12
            ok = (wins >= 2) and beats_uniform and conserved
            arm_checks[h] = {
                "wins_vs_best_calibrated_baseline": wins,
                "beats_uniform_rmse": beats_uniform,
                "capture_conserved": conserved,
                "pass": ok,
            }
            passed_any = passed_any or ok
        details[key] = arm_checks
        return passed_any

    g1a = _check_sr_gate(s0_results.get("s0_a_visium_hd", {}), "gate_s0_1a_visium_hd")
    g1b = _check_sr_gate(s0_results.get("s0_b_xenium", {}), "gate_s0_1b_xenium")

    hest = s0_results.get("s0_c_hest", {})
    if "HELIX_A_SO8" in hest and "DeepSpot" in hest and "HELIX_A_IdentityMaps" in hest:
        h_so8 = hest["HELIX_A_SO8"]
        h_id = hest["HELIX_A_IdentityMaps"]
        ds = hest["DeepSpot"]
        e2_beats_ds = h_so8["e2_edge_r"] > ds["e2_edge_r"]
        e2_beats_ri = h_so8["e2_edge_r"] > h_id["e2_edge_r"]
        e4_beats_ds = h_so8["e4_mantel_r"] > ds["e4_mantel_r"]
        e3_beats_ds = h_so8["e3_unseen_pcc"] > ds["e3_unseen_pcc"]
        g2 = bool(e2_beats_ds and e2_beats_ri and e4_beats_ds and e3_beats_ds)
        details["gate_s0_2_hest_uni2h"] = {
            "e2_beats_deepspot": e2_beats_ds,
            "e2_beats_identity_maps_ablation": e2_beats_ri,
            "e4_mantel_beats_deepspot": e4_beats_ds,
            "e3_unseen_beats_deepspot": e3_beats_ds,
            "pass": g2,
        }
    else:
        g2 = False
        details["gate_s0_2_hest_uni2h"] = {"status": "incomplete_arms"}

    return S0GateVerdict(
        gate_s0_1a_visium_hd=g1a,
        gate_s0_1b_xenium=g1b,
        gate_s0_2_hest_uni2h=g2,
        overall_go_to_s1=bool(g1a and g1b and g2),
        details=details,
    )
