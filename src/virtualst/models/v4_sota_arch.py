"""Matched H&E readouts and two ridge-anchored spatial refinement architectures."""
from collections import Counter
from typing import NamedTuple

import torch
from torch import nn

from virtualst.models.v3_spatial_alloc import PaperMISTBackbone


class HistoContext(NamedTuple):
    cls: torch.Tensor
    regions: torch.Tensor
    parents: torch.Tensor
    center: torch.Tensor
    near: torch.Tensor
    face: torch.Tensor
    prototypes: torch.Tensor
    occupancy: torch.Tensor
    nn: torch.Tensor
    shared: torch.Tensor


def _distance(x, prototypes):
    return (x[:, None] - prototypes).square().mean(-1)


def fit_prototypes(slides, spatial):
    """Fit four morphology archetypes using equal patient and slide mass."""
    count = Counter(s.patient for s in slides)
    cls = torch.cat([spatial[s.name][0] for s in slides])
    w = torch.cat([cls.new_full((len(s.xy),), 1 / (count[s.patient] * len(s.xy)))
                   for s in slides])
    cuts = torch.quantile(cls[:, 0], cls.new_tensor([.125, .375, .625, .875]))
    centers = cls[(cls[:, 0, None] - cuts).abs().argmin(0)]
    for _ in range(10):
        assignment = _distance(cls, centers).argmin(1)
        a = (assignment[:, None] == torch.arange(4, device=cls.device)).float() * w[:, None]
        mass = a.sum(0)[:, None]
        centers = torch.where(mass > 0, a.T @ cls / mass.clamp_min(1e-8), centers)
    temperature = _distance(cls, centers).amin(1).median().clamp_min(.1)
    return centers, temperature


def build_context(spatial, archetypes):
    cls, regions, adjacent, weights = spatial
    n, _, width = regions.shape
    near6 = adjacent[:, :6]
    parents = regions.reshape(n, 2, 2, 2, 2, width).mean((2, 4)).reshape(n, 4, width)
    center = regions[:, [5, 6, 9, 10]].mean(1)
    home = weights @ regions
    remote = (weights.flip(-1)[..., None] * regions[near6]).sum(2)
    face = torch.cat((home, remote, remote - home), dim=-1)
    near = cls[near6]
    archetype, temp = archetypes
    assignment = (-_distance(cls, archetype) / temp).softmax(1)
    prototypes = (assignment.T @ cls) / assignment.sum(0).clamp_min(1e-8)[:, None]
    occupancy = assignment.mean(0)
    shared = torch.cat((cls, regions.flatten(1), parents.flatten(1), center, near.mean(1),
                        cls[adjacent].mean(1), face.mean(1)), dim=1)
    return HistoContext(cls, regions, parents, center, near, face, prototypes, occupancy, adjacent, shared)


def build_ridge_design(h):
    """Common spot features in local and slide-level patient-weighted regressions."""
    mean = h.shared.mean(0)
    level = torch.cat((mean, h.shared.std(0, correction=0), h.prototypes.flatten(), h.occupancy))
    return level, h.shared - mean


class PaperMIST_MSE_PCC(nn.Module):
    def __init__(self, input_width, genes):
        super().__init__()
        self.backbone = PaperMISTBackbone(input_width, genes)

    def forward(self, h):
        n = len(h.cls)
        global_tokens = torch.cat((h.prototypes, h.occupancy[:, None]), -1).flatten().expand(n, -1)
        return self.backbone(torch.cat((h.shared, global_tokens), dim=1), neighbors=h.nn)


class FacingInterface(nn.Module):
    """Shared edge map with target-conditioned transport across facing tissue."""
    def __init__(self, width, hidden):
        super().__init__()
        self.message = nn.Linear(width * 4, hidden)
        self.gate = nn.Linear(hidden, 1)

    def forward(self, h):
        m = torch.nn.functional.gelu(self.message(torch.cat((h.near, h.face), dim=-1)))
        return (m * self.gate(m).softmax(1)).sum(1), m


class TRIPLEX_Style(nn.Module):
    def __init__(self, width, genes, hidden=64):
        super().__init__()
        self.target = nn.Sequential(nn.Linear(width * 4, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.local = FacingInterface(width, hidden)
        self.global_proj = nn.Linear(width + 1, hidden)
        self.global_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.aux = nn.ModuleList(nn.Linear(hidden, genes) for _ in range(3))
        self.combine = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, genes))

    def forward(self, h):
        target = self.target(torch.cat((h.cls, h.center, h.parents.mean(1), h.regions.std(1)), 1))
        local, _ = self.local(h)
        contexts = self.global_proj(torch.cat((h.prototypes, h.occupancy[:, None]), 1))
        contexts = contexts[None].expand(len(target), -1, -1)
        glob = self.global_attention(target[:, None], contexts, contexts, need_weights=False)[0][:, 0]
        paths = (target, local, glob)
        result = self.combine(torch.cat(paths, 1))
        return result, tuple(head(x) for head, x in zip(self.aux, paths)) if self.training else ()


class DeepSpot_Style(nn.Module):
    def __init__(self, width, genes, hidden=64):
        super().__init__()
        self.subregion = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.interface = FacingInterface(width, hidden)
        self.head = nn.Sequential(nn.Linear(3 * hidden + width * 4, hidden), nn.GELU(),
                                  nn.LayerNorm(hidden), nn.Linear(hidden, genes))

    def forward(self, h):
        sub = self.subregion(h.regions)
        local, _ = self.interface(h)
        glob = h.occupancy @ h.prototypes
        return self.head(torch.cat((sub.mean(1), sub.amax(1), local, h.cls, h.center,
                                    h.parents.mean(1), glob.expand_as(h.cls)), 1))


def zero_mean_refine(anchor, residual, alpha):
    residual = residual.float()
    return anchor + alpha * (residual - residual.mean(0))


class RidgeAnchor_SpatialRes(nn.Module):
    def __init__(self, width, genes, hidden=64):
        super().__init__()
        self.local = FacingInterface(width, hidden)
        self.visual = nn.Linear(width, hidden)
        self.query = nn.Linear(width * 2, hidden)
        self.level_embedding = nn.Parameter(torch.zeros(3, hidden))
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(),
                                  nn.LayerNorm(hidden), nn.Linear(hidden, genes))

    def forward(self, h):
        q = self.query(torch.cat((h.cls, h.center), dim=-1))
        n = len(q)
        regions = self.visual(h.regions) + self.level_embedding[0]
        parents = self.visual(h.parents) + self.level_embedding[1]
        glob = self.visual(h.prototypes)[None].expand(n, -1, -1) + self.level_embedding[2]
        bank = torch.cat((regions, parents, glob), dim=1)
        feature = self.attention(q[:, None], bank, bank, need_weights=False)[0][:, 0]
        local, _ = self.local(h)
        return self.head(torch.cat((q, feature, local), 1))


class RidgeAnchor_GeneModuleQuery(nn.Module):
    def __init__(self, width, basis, hidden=48):
        super().__init__()
        self.register_buffer('basis', basis)
        self.gene_queries = nn.Parameter(torch.randn(len(basis), hidden) * .1)
        self.visual = nn.Linear(width, hidden)
        self.morphology = nn.Linear(width * 2, hidden)
        self.local = FacingInterface(width, hidden)
        self.level_embedding = nn.Parameter(torch.zeros(4, hidden))
        self.program_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.program_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        self.private = nn.Linear(hidden, len(basis), bias=False)

    def forward(self, h):
        query_context = self.morphology(torch.cat((h.cls, h.center), 1))
        query = (self.basis.T @ self.gene_queries)[None] + query_context[:, None]
        local_mean, local = self.local(h)
        bank = torch.cat((self.visual(h.regions) + self.level_embedding[0],
                          self.visual(h.parents) + self.level_embedding[1],
                          local + self.level_embedding[2],
                          self.visual(h.prototypes)[None].expand(len(h.cls), -1, -1)
                          + self.level_embedding[3]), 1)
        program = self.program_attention(query, bank, bank, need_weights=False)[0]
        shared = self.program_head(program + query).squeeze(-1) @ self.basis.T
        return shared + self.private(query_context + local_mean)

    def penalty(self):
        return self.private.weight.float().norm(dim=1).mean()
