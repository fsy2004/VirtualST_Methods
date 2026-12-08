"""Matched-backbone heads for H&E-only prediction on frozen dual-FM features.

High-resolution arrays pack [parent, child, subcell, feature] in row-major
subcell order; [parent, subcell, feature] is the single-child case. Rates are
per-subcell masses. Spot/cell supervision and spot retrieval profiles use the
log1p expression scale. A caller fits all heads and BLEEP banks on source
donors. All forward methods take only optical features and optional geometry.
"""

from __future__ import annotations

from math import isfinite, isqrt, log

import torch
from torch import nn
from torch.nn import functional as F

from ..models.helix_a import sparse_softmax


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def log_mse_cosine(prediction, target):
    """MSE on the logged expression scale plus per-aperture cosine loss."""
    prediction, target = prediction.float(), target.float()
    return F.mse_loss(prediction, target) + (1 - F.cosine_similarity(prediction, target, dim=-1)).mean()


def _positive(logits):
    return F.softplus(logits.float()).clamp_min(torch.finfo(torch.float32).tiny)


def _broadcast_parent(context, subcells):
    return context.reshape(len(subcells), *([1] * (subcells.ndim - 2)), -1)


def _parent_context(local):
    return _broadcast_parent(local.float().flatten(1, -2).mean(dim=1).to(local), local)


def _knn(xy, k, device):
    from scipy.spatial import cKDTree

    points = xy.detach().to(device="cpu", dtype=torch.float64).numpy()
    count = min(k, len(points) - 1)
    if count <= 0:
        return torch.empty((len(points), 0), device=device, dtype=torch.long)
    distances, indices = cKDTree(points).query(points, k=count + 1)
    distances = torch.from_numpy(distances)
    indices = torch.from_numpy(indices)
    distances.masked_fill_(indices == torch.arange(len(points))[:, None], torch.inf)
    order = distances.argsort(dim=1, stable=True)[:, :count]
    return indices.gather(1, order).to(device=device)


def _subcell_ring(features):
    """Mean of the surrounding 8 grid sites, or adjacent sites on a line."""
    count = features.size(-2)
    side = isqrt(count)
    rows = side if side * side == count else 1
    grid = features.float().reshape(-1, rows, count // rows, features.size(-1)).permute(0, 3, 1, 2)
    # Use sums to divide only by the real neighbors along the tile edges.
    total = F.avg_pool2d(grid, 3, stride=1, padding=1, divisor_override=1) - grid
    support = F.avg_pool2d(torch.ones_like(grid[:1, :1]), 3, stride=1, padding=1, divisor_override=1) - 1
    return (total / support.clamp_min(1)).permute(0, 2, 3, 1).reshape_as(features).to(features)


def _set_mean(values, padding=None):
    if padding is None:
        return values.float().mean(-2).to(values)
    keep = (~padding)[..., None]
    return (values.float().masked_fill(~keep, 0).sum(-2) / keep.sum(-2).clamp_min(1)).to(values)


class iStarStyleSuperResHead(nn.Module):
    """Positive subcell mass from local tokens and enclosing optical context."""

    def __init__(self, width, genes, hidden=128):
        super().__init__()
        self.local = _mlp(width, hidden, hidden)
        self.context = _mlp(width, hidden, hidden)
        self.readout = _mlp(2 * hidden, hidden, genes)

    def forward(self, local, context=None):
        center = self.local(local)
        if context is None:
            context = _parent_context(local)
        elif context.ndim == 2:
            context = _broadcast_parent(context, local)
        parent = self.context(context)
        return _positive(self.readout(torch.cat((center, parent.expand_as(center)), dim=-1)))

    @staticmethod
    def parent_loss(children, counts, *, poisson=False):
        """Sum all subcells or use one count per child when supplied."""
        mass = children.float().flatten(counts.ndim - 1, -2).sum(-2)
        if mass.shape != counts.shape:
            raise ValueError("Expected counts for the same parent or child apertures")
        if poisson:
            return F.poisson_nll_loss(mass, counts.float(), log_input=False)
        return F.mse_loss(mass, counts.float())

    @staticmethod
    def compare_mass(children, parent_mass):
        """Compare raw predictions with projection to a common optical mass."""
        raw = children.double()
        mass = raw.flatten(1, -2).sum(1)
        scale = parent_mass.double() / mass.clamp_min(torch.finfo(mass.dtype).tiny)
        return raw, raw * _broadcast_parent(scale, raw)


class _Triplex(nn.Module):
    def __init__(self, width, genes, hidden=128):
        super().__init__()
        self.local = _mlp(width, hidden, hidden)
        self.ring = _mlp(width, hidden, hidden)
        self.context = _mlp(width, hidden, hidden)
        self.gate = nn.Linear(3 * hidden, 3)
        self.readout = _mlp(hidden, hidden, genes)

    def fuse(self, center, near, context):
        context = context.expand_as(center)
        logits = self.gate(torch.cat((center, near, context), dim=-1))
        gates = logits.float().softmax(-1).to(center)
        branches = torch.stack((center, near, context), dim=-2)
        return self.readout((gates[..., None] * branches).sum(-2))


class TRIPLEXStyleHighResHead(_Triplex):
    """Fuse subcell, intra-child ring and parent optical context."""

    def forward(self, local, ring=None, context=None, *, padding=None):
        near = _subcell_ring(self.ring(local)) if ring is None else _set_mean(self.ring(ring), padding)
        context = _parent_context(local) if context is None else context
        return _positive(self.fuse(self.local(local), near, self.context(context)))


class TRIPLEXStyleSpotHead(_Triplex):
    """Fuse spot, physical kNN and whole-slide optical context."""

    def forward(self, local, xy, *, neighbors=None):
        neighbors = _knn(xy, 8, local.device) if neighbors is None else neighbors
        ring = self.ring(local)
        near = ring[neighbors].float().sum(1).div(max(1, neighbors.size(1))).to(ring)
        return self.fuse(self.local(local), near, self.context(local.float().mean(0).to(local)))


class _DeepSpot(nn.Module):
    def __init__(self, width, genes, hidden=128):
        super().__init__()
        self.local = nn.Linear(width, hidden)
        self.phi = _mlp(width, hidden, hidden)
        self.rho = _mlp(2 * hidden, hidden, hidden)
        self.readout = _mlp(hidden, hidden, genes)

    def fuse(self, center, members, padding=None):
        maximum = members if padding is None else members.masked_fill(padding[..., None], -torch.inf)
        pooled = torch.cat((_set_mean(members, padding), maximum.amax(-2)), dim=-1)
        return self.readout(center + self.rho(pooled))


class DeepSpotStyleHighResHead(_DeepSpot):
    """Permutation-equivariant subcell prediction with a shared subtile set summary."""

    def forward(self, local, scales=None, ring=None, *, padding=None):
        if scales is None and ring is None:
            members = self.phi(local).unsqueeze(-3)
        else:
            members = torch.cat((self.phi(scales), self.phi(ring)), dim=-2)
            if padding is not None:
                padding = F.pad(padding, (scales.size(-2), 0), value=False)
        return _positive(self.fuse(self.local(local), members, padding))


class DeepSpotStyleSpotHead(_DeepSpot):
    """DeepSets over physical neighbors with optional same-spot optical scales."""

    def forward(self, local, xy, *, neighbors=None, scales=None):
        neighbors = _knn(xy, 8, local.device) if neighbors is None else neighbors
        encoded = self.phi(local)
        views = encoded[:, None] if scales is None else self.phi(scales)
        return self.fuse(self.local(local), torch.cat((views, encoded[neighbors]), dim=1))


class _BLEEP(nn.Module):
    def __init__(self, width, genes, hidden=128, k=32, temperature=.1):
        super().__init__()
        if k < 1 or not isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected positive retrieval count and finite positive temperature")
        self.optical = _mlp(width, hidden, hidden)
        self.expression = _mlp(genes, hidden, hidden)
        self.k, self.temperature = k, temperature
        self.register_buffer("reference_keys", torch.empty(0, hidden))
        self.register_buffer("reference_expression", torch.empty(0, genes))

    def contrastive_loss(self, source_optical, source_expression):
        """Symmetric InfoNCE over paired source training apertures or spots."""
        if source_optical.shape[:-1] != source_expression.shape[:-1] or source_optical.numel() == 0:
            raise ValueError("Expected aligned, nonempty source optical and expression arrays")
        x = F.normalize(self.optical(source_optical).float().flatten(0, -2), dim=-1, eps=1e-6)
        y = F.normalize(self.expression(source_expression).float().flatten(0, -2), dim=-1, eps=1e-6)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = x @ y.mT / self.temperature
            indices = torch.arange(len(x), device=x.device)
            return .5 * (F.cross_entropy(logits, indices) + F.cross_entropy(logits.mT, indices))

    @torch.no_grad()
    def set_reference(self, source_expression):
        """Snapshot projected source training profiles after the dual encoders are fitted."""
        profiles = source_expression.detach().float().flatten(0, -2)
        keys = F.normalize(self.expression(profiles.to(self.expression[0].weight)).float(), dim=-1, eps=1e-6)
        self.reference_keys = keys.contiguous()
        self.reference_expression = profiles.clone(memory_format=torch.contiguous_format)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The held source fold determines the row count of the persisted bank.
        for name in ("reference_keys", "reference_expression"):
            saved = state_dict.get(prefix + name)
            current = getattr(self, name)
            if saved is not None and saved.ndim == 2 and saved.size(1) == current.size(1):
                setattr(self, name, current.new_empty(saved.shape, dtype=saved.dtype))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, optical):
        if not len(self.reference_keys):
            raise RuntimeError("Fit the source expression reference before prediction")
        x = F.normalize(self.optical(optical).float().flatten(0, -2), dim=-1, eps=1e-6)
        keys = self.reference_keys.float()
        k = min(self.k, len(keys))
        result = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            for batch in x.split(256):
                top_scores = batch.new_empty(len(batch), 0)
                top_indices = torch.empty((len(batch), 0), device=batch.device, dtype=torch.long)
                for start, block in enumerate(keys.split(8192)):
                    scores, indices = (batch @ block.mT).topk(min(k, len(block)), dim=1)
                    candidates = torch.cat((top_scores, scores), dim=1)
                    top_scores, order = candidates.topk(min(k, candidates.size(1)), dim=1)
                    top_indices = torch.cat((top_indices, indices + start * 8192), dim=1).gather(1, order)
                weights = (top_scores / self.temperature).softmax(dim=1)
                profiles = self.reference_expression[top_indices].float()
                result.append(torch.bmm(weights[:, None], profiles).squeeze(1))
        return torch.cat(result).reshape(*optical.shape[:-1], self.reference_expression.size(1))


class BLEEPStyleHighResRetriever(_BLEEP):
    """Retrieve source rate profiles expressed on the common query aperture scale."""

    def forward(self, optical):
        return super().forward(optical).clamp_min(torch.finfo(torch.float32).tiny)


class BLEEPStyleSpotRetriever(_BLEEP):
    """Retrieve source-only log1p expression profiles for each optical spot."""


class HisToGeneStyleSpotHead(nn.Module):
    """Transformer with sinusoidal physical coordinates and bounded slide chunks."""

    def __init__(self, width, genes, hidden=128, *, window_size=1024, position_scale_um=100.):
        super().__init__()
        if not 1 <= window_size <= 1024 or not isfinite(position_scale_um) or position_scale_um <= 0:
            raise ValueError("Expected 1 to 1024 spots per window and a finite positive position scale")
        self.window_size = window_size
        self.position_scale_um = position_scale_um
        self.local = nn.Linear(width, hidden)
        frequency = torch.linspace(0, -log(10000), hidden // 4).exp()
        self.register_buffer("frequency", frequency)
        layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout=0., batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.readout = nn.Linear(hidden, genes)

    def forward(self, local, xy):
        xy = xy.to(device=local.device, dtype=torch.float32)
        phase = ((xy - xy.amin(dim=0)) / self.position_scale_um)[..., None] * self.frequency.float()
        pos = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)
        x = self.local(local)
        x = x + pos.to(x)
        if len(x) <= self.window_size:
            return self.readout(self.encoder(x))
        order = xy[:, 0].argsort(stable=True)
        order = order[xy[order, 1].argsort(stable=True)]
        encoded = torch.cat([self.encoder(window) for window in x[order].split(self.window_size)])
        return self.readout(encoded[order.argsort()])


class GHISTStyleCellHead(nn.Module):
    """Attend over directed source-to-receiver edges with optional physical weights."""

    def __init__(self, width, genes, hidden=128):
        super().__init__()
        self.intrinsic = _mlp(width, hidden, hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.expression = _mlp(2 * hidden, hidden, genes)
        self.morphology = _mlp(2 * hidden, hidden, width)

    def encode(self, local, edge_index, edge_weight=None):
        x = self.intrinsic(local)
        q, k, v = self.qkv(x).float().chunk(3, dim=-1)
        cells = torch.arange(len(x), device=x.device)
        src, dst = (torch.cat((end, cells)) for end in edge_index)
        score = (q[dst] * k[src]).sum(-1) * q.size(-1) ** -.5
        if edge_weight is not None:
            weight = edge_weight.float()
            log_weight = weight.clamp_min(torch.finfo(weight.dtype).tiny).log().masked_fill(weight <= 0, -torch.inf)
            score = score + F.pad(log_weight, (0, len(x)), value=0.)
        attention = sparse_softmax(score[:, None], dst, len(x))
        niche = torch.zeros_like(v).index_add_(0, dst, attention * v[src])
        return torch.cat((x, niche.to(x)), dim=-1)

    def forward(self, local, edge_index, edge_weight=None):
        return self.expression(self.encode(local, edge_index, edge_weight))

    def multitask_loss(self, local, edge_index, source_expression, *, edge_weight=None):
        features = self.encode(local, edge_index, edge_weight)
        expr_mse = F.mse_loss(self.expression(features).float(), source_expression.float())
        morph_mse = F.mse_loss(self.morphology(features).float(), local.detach().float())
        return expr_mse + .1 * morph_mse


class DeepSpot2CellStyleHead(nn.Module):
    """Fuse intrinsic features with one- and two-step physical graph context."""

    def __init__(self, width, genes, hidden=128):
        super().__init__()
        self.intrinsic = _mlp(width, hidden, hidden)
        self.readout = _mlp(3 * hidden, hidden, genes)

    def forward(self, local, edge_index, edge_weight=None):
        x = self.intrinsic(local).float()
        src, dst = edge_index
        weights = x.new_ones(len(src)) if edge_weight is None else edge_weight.float()
        mass = x.new_zeros(len(x)).index_add_(0, dst, weights)
        normalized = weights / mass[dst].clamp_min(torch.finfo(x.dtype).tiny)
        near = torch.zeros_like(x).index_add_(0, dst, normalized[:, None] * x[src])
        far = torch.zeros_like(x).index_add_(0, dst, normalized[:, None] * near[src])
        return self.readout(torch.cat((x, near, far), dim=-1).to(local))
