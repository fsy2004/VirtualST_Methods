"""Area-consistent multiscale image conditioning and a full-rank spatial prior.

Source/design: work/research_hub_20261016/paradigm_evolution_20261026/morphology.md.
No pixels, segmentation, encoder acquisition or fitting is performed here.
Fixed hierarchy geometry is separate from trainable H conditioning and capture.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence, Any
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .evidence import FixedImageEvidence


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class HierarchyLevel:
    areas: Tensor
    edge_index: Tensor
    edge_weight: Tensor


@dataclass(frozen=True)
class HierarchyTransition:
    parent: Tensor
    children: tuple[tuple[int, ...], ...]
    orthogonal: tuple[Tensor, ...]
    detail_offsets: tuple[int, ...]


@dataclass(frozen=True)
class AreaHierarchy:
    atom_ids: tuple[str, ...]
    coordinate_id: str
    recipe_id: str
    levels: tuple[HierarchyLevel, ...]
    transitions: tuple[HierarchyTransition, ...]
    effective_areas: Tensor
    limits: tuple[tuple[str, int], ...]

    @classmethod
    def build(cls, *, areas: Tensor, atom_ids: tuple[str, ...],
              parent_maps: Sequence[Sequence[int] | Tensor], leaf_edge_index: Tensor,
              leaf_edge_weight: Tensor | None = None, recipe_id: str, coordinate_id: str,
              max_depth: int = 16, max_branching: int = 4, max_nodes: int = 1_000_000,
              max_edges: int = 4_000_000, max_degree: int = 32) -> "AreaHierarchy":
        limits = dict(max_depth=max_depth, max_branching=max_branching, max_nodes=max_nodes,
                      max_edges=max_edges, max_degree=max_degree)
        for k, v in limits.items():
            _positive_int(v, k)
        if len(parent_maps) > max_depth:
            raise ValueError("hierarchy depth cap exceeded")
        if not recipe_id or not coordinate_id or areas.ndim != 1 or areas.numel() < 1:
            raise ValueError("explicit hierarchy identity/nonempty areas required")
        if areas.requires_grad or areas.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(areas).all()) or not bool((areas > 0).all()):
            raise ValueError("fixed finite positive floating areas required")
        a = areas.numel()
        if not isinstance(atom_ids, tuple) or len(atom_ids) != a or len(set(atom_ids)) != a or not all(isinstance(x, str) and x for x in atom_ids):
            raise ValueError("unique ordered atom IDs required")
        if a > max_nodes:
            raise ValueError("hierarchy node cap exceeded")
        area = areas.detach().clone()
        if leaf_edge_index.ndim != 2 or leaf_edge_index.shape[0] != 2:
            raise ValueError("leaf edges require [2,E]")
        edges = leaf_edge_index.detach().clone()
        weights = torch.ones(edges.shape[1], dtype=area.dtype, device=area.device) if leaf_edge_weight is None else leaf_edge_weight.detach().clone()
        if leaf_edge_index.requires_grad or (leaf_edge_weight is not None and leaf_edge_weight.requires_grad):
            raise ValueError("hierarchy geometry must be fixed")
        levels: list[HierarchyLevel] = []
        maps: list[tuple[Tensor, tuple[tuple[int, ...], ...], tuple[Tensor, ...]]] = []
        total_nodes = total_edges = 0

        def admit_level() -> None:
            nonlocal total_nodes, total_edges
            n = area.numel()
            if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long or edges.device != area.device:
                raise ValueError("hierarchy edges require [2,E] int64 on area device")
            if weights.shape != (edges.shape[1],) or weights.dtype != area.dtype or weights.device != area.device or not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
                raise ValueError("positive finite hierarchy edge weights required")
            if not bool((edges >= 0).all()) or not bool((edges < n).all()) or not bool((edges[0] < edges[1]).all()):
                raise ValueError("hierarchy edges must be unique undirected in-range pairs")
            if torch.unique(edges[0] * n + edges[1]).numel() != edges.shape[1]:
                raise ValueError("duplicate hierarchy edge")
            degree = torch.bincount(edges.reshape(-1), minlength=n)
            if bool((degree > max_degree).any()):
                raise ValueError("hierarchy degree cap exceeded")
            total_nodes += n
            total_edges += edges.shape[1]
            if total_nodes > max_nodes or total_edges > max_edges:
                raise ValueError("hierarchy total work/storage cap exceeded")
            levels.append(HierarchyLevel(area, edges, weights))

        admit_level()
        for supplied in parent_maps:
            parent = torch.as_tensor(supplied, device=area.device)
            if parent.dtype != torch.long or parent.ndim != 1 or parent.numel() != area.numel() or parent.requires_grad or not bool((parent >= 0).all()):
                raise ValueError("each parent map requires nonnegative int64 child IDs")
            parent = parent.detach().clone()
            count = int(parent.max().item()) + 1
            if count >= parent.numel() or not torch.equal(torch.unique(parent), torch.arange(count, device=area.device)):
                raise ValueError("parent maps must compactly reduce the level; omit all-unary levels")
            child_lists: list[list[int]] = [[] for _ in range(count)]
            for child, p in enumerate(parent.tolist()):
                child_lists[p].append(child)
            children = tuple(tuple(ch) for ch in child_lists)
            if any(len(ch) > max_branching for ch in children):
                raise ValueError("hierarchy branching cap exceeded")
            # Every coarse support is connected in the supplied H-only graph.
            adjacency = [set() for _ in range(parent.numel())]
            for i, j in edges.T.tolist():
                adjacency[i].add(j)
                adjacency[j].add(i)
            for ch in children:
                allowed, seen, frontier = set(ch), {ch[0]}, [ch[0]]
                while frontier:
                    current = frontier.pop()
                    for neighbor in adjacency[current] & allowed:
                        if neighbor not in seen:
                            seen.add(neighbor)
                            frontier.append(neighbor)
                if seen != allowed:
                    raise ValueError("parent cannot merge disconnected retained supports")
            coarse = torch.zeros(count, dtype=area.dtype, device=area.device).index_add_(0, parent, area)
            if not bool(torch.isfinite(coarse).all()) or not bool((coarse > 0).all()):
                raise ValueError("coarse area accumulation is not finite positive")
            orthogonal: list[Tensor] = []
            for p, ch in enumerate(children):
                c = torch.sqrt(area[list(ch)] / coarse[p])
                o = torch.eye(len(ch), dtype=area.dtype, device=area.device)
                if len(ch) > 1:
                    # Stable positive-c Householder variant, avoiding e1-c cancellation.
                    v = c.clone()
                    v[0] += 1
                    o = 2 * v[:, None] * v[None, :] / v.square().sum() - o
                orthogonal.append(o)
            maps.append((parent, children, tuple(orthogonal)))
            pair_weights: dict[tuple[int, int], Tensor] = {}
            for e, (i, j) in enumerate(edges.T.tolist()):
                pi, pj = int(parent[i]), int(parent[j])
                if pi != pj:
                    key = (min(pi, pj), max(pi, pj))
                    pair_weights[key] = pair_weights.get(key, area.new_zeros(())) + weights[e]
            keys = sorted(pair_weights)
            edges = torch.tensor(keys, dtype=torch.long, device=area.device).reshape(-1, 2).T.contiguous()
            weights = torch.stack([pair_weights[k] for k in keys]) if keys else area.new_empty(0)
            area = coarse
            admit_level()

        # Coefficient order: all roots, then details coarse-to-fine and parent-ID.
        effective = [levels[-1].areas]
        offset = levels[-1].areas.numel()
        transitions: list[HierarchyTransition | None] = [None] * len(maps)
        for l in range(len(maps) - 1, -1, -1):
            parent, children, orthogonal = maps[l]
            offsets = []
            for ch, o in zip(children, orthogonal):
                offsets.append(offset)
                k = len(ch) - 1
                if k:
                    aeff = 1 / (o[:, 1:].square() / levels[l].areas[list(ch), None]).amax(0)
                    effective.append(aeff)
                    offset += k
            transitions[l] = HierarchyTransition(parent, children, orthogonal, tuple(offsets))
        if offset != a:
            raise RuntimeError("nonredundant hierarchy coefficient count mismatch")
        if not bool(torch.isfinite(torch.cat(effective)).all()):
            raise ValueError("effective hierarchy areas are not finite")
        return cls(atom_ids, coordinate_id, recipe_id, tuple(levels), tuple(transitions),
                   torch.cat(effective), tuple(limits.items()))

    def validate(self) -> None:
        # Frozen fields do not freeze Tensor storage; callers must retain fixed geometry.
        if not self.coordinate_id or not self.recipe_id or not self.levels or len(self.transitions) != len(self.levels) - 1:
            raise ValueError("invalid hierarchy structure/identity")
        if self.levels[0].areas.shape != (len(self.atom_ids),):
            raise ValueError("hierarchy atom area shape mismatch")
        if self.effective_areas.shape != (len(self.atom_ids),) or self.effective_areas.requires_grad or not bool(torch.isfinite(self.effective_areas).all()) or not bool((self.effective_areas > 0).all()):
            raise ValueError("invalid fixed effective areas")
        for level in self.levels:
            if any(x.requires_grad for x in (level.areas, level.edge_index, level.edge_weight)) or not bool(torch.isfinite(level.areas).all()) or not bool((level.areas > 0).all()):
                raise ValueError("hierarchy tensors must remain fixed and valid")
            edges = level.edge_index
            if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long or level.edge_weight.shape != (edges.shape[1],):
                raise ValueError("invalid hierarchy graph structure")
            if not bool((edges >= 0).all()) or not bool((edges < level.areas.numel()).all()) or not bool((edges[0] < edges[1]).all()) or not bool(torch.isfinite(level.edge_weight).all()) or not bool((level.edge_weight > 0).all()):
                raise ValueError("invalid hierarchy edge values")
        for l, tr in enumerate(self.transitions):
            if tr.parent.requires_grad or tr.parent.shape != self.levels[l].areas.shape or tr.parent.dtype != torch.long or len(tr.children) != self.levels[l + 1].areas.numel() or len(tr.orthogonal) != len(tr.children) or len(tr.detail_offsets) != len(tr.children):
                raise ValueError("invalid hierarchy transition structure")
            for children, o, offset in zip(tr.children, tr.orthogonal, tr.detail_offsets):
                if not children or o.requires_grad or o.shape != (len(children), len(children)) or not bool(torch.isfinite(o).all()) or offset < 0 or offset + len(children) - 1 > len(self.atom_ids):
                    raise ValueError("invalid hierarchy local transform")

    def synthesize(self, coefficients: Tensor, *, variance: bool = False) -> Tensor:
        """[... ,A,S] coefficients -> atom density coordinates or their variances."""
        if coefficients.ndim < 2 or coefficients.shape[-2] != len(self.atom_ids):
            raise ValueError("coefficient shape mismatch")
        root_n = self.levels[-1].areas.numel()
        current = coefficients[..., :root_n, :]
        for l in range(len(self.transitions) - 1, -1, -1):
            tr = self.transitions[l]
            output: list[Tensor | None] = [None] * self.levels[l].areas.numel()
            for p, (ch, o, offset) in enumerate(zip(tr.children, tr.orthogonal, tr.detail_offsets)):
                block = torch.cat((current[..., p:p + 1, :], coefficients[..., offset:offset + len(ch) - 1, :]), dim=-2)
                values = torch.einsum("ij,...js->...is", o.square() if variance else o, block)
                for i, child in enumerate(ch):
                    output[child] = values[..., i, :]
            current = torch.stack(output, dim=-2)
        scale = self.levels[0].areas if variance else self.levels[0].areas.sqrt()
        return current / scale[:, None]

    def restrict(self, values: Tensor, level: int) -> Tensor:
        tr = self.transitions[level]
        weighted = values * self.levels[level].areas[:, None]
        out = values.new_zeros((self.levels[level + 1].areas.numel(), values.shape[-1]))
        return out.index_add(0, tr.parent, weighted) / self.levels[level + 1].areas[:, None]

    def neighbor_mean(self, values: Tensor, level: int) -> Tensor:
        item = self.levels[level]
        i, j = item.edge_index
        weight = item.edge_weight
        out = torch.zeros_like(values).index_add(0, i, values[j] * weight[:, None]).index_add(0, j, values[i] * weight[:, None])
        degree = values.new_zeros(values.shape[0]).index_add(0, i, weight).index_add(0, j, weight)
        return out / degree.clamp_min(torch.finfo(values.dtype).tiny)[:, None]


@dataclass(frozen=True)
class EncodedPrior:
    fine_features: Tensor
    density: Tensor
    composition_location: Tensor
    coefficient_log_std: Tensor
    atom_variance: Tensor
    hierarchy_recipe_id: str
    atom_ids: tuple[str, ...]


class HierarchicalImagePrior(nn.Module):
    """Learnable evidence operator and explicit AS-dimensional Gaussian base law."""
    def __init__(self, evidence_width: int, n_states: int, hidden: int = 32,
                 cycles: int = 1, scale_min: float = .01, scale_max: float = 1.,
                 density_floor: float = 1e-8, noise_mode: str = "hierarchical",
                 representation_mode: str = "multiscale", max_tokens: int = 2_000_000):
        super().__init__()
        for k, v in dict(evidence_width=evidence_width, n_states=n_states, hidden=hidden,
                         cycles=cycles, max_tokens=max_tokens).items():
            _positive_int(v, k)
        if n_states < 2 or not (0 < scale_min < scale_max < math.inf) or not (0 < density_floor < 1):
            raise ValueError("invalid state/scale/density configuration")
        if noise_mode not in ("hierarchical", "independent") or representation_mode not in ("multiscale", "local"):
            raise ValueError("unknown prior/representation mode")
        self.config = dict(evidence_width=evidence_width, n_states=n_states, hidden=hidden,
                           cycles=cycles, scale_min=scale_min, scale_max=scale_max,
                           density_floor=density_floor, noise_mode=noise_mode,
                           representation_mode=representation_mode, max_tokens=max_tokens)
        self.evidence_width, self.n_states, self.hidden = evidence_width, n_states, hidden
        self.cycles, self.scale_min, self.scale_max = cycles, scale_min, scale_max
        self.density_floor, self.noise_mode = density_floor, noise_mode
        self.representation_mode, self.max_tokens = representation_mode, max_tokens
        self.stem = nn.Sequential(nn.Linear(evidence_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        if representation_mode == "multiscale":
            self.down = nn.Linear(hidden, hidden)
            self.skip = nn.Linear(hidden, hidden)
            self.up = nn.Linear(hidden, hidden, bias=False)
            self.neighbor = nn.Linear(hidden, hidden, bias=False)
        self.location = nn.Linear(hidden, n_states)
        self.scale_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_states))
        self.reset_work()

    def reset_work(self) -> None:
        self.work: dict[str, Any] = dict(encode_calls=0, token_visits=0, level_node_visits=0,
                                       level_edge_visits=0, variance_syntheses=0,
                                       fixed_restriction_child_visits=0, coefficient_node_visits=0,
                                       variance_node_visits=0, state_draws=0,
                                       state_atom_visits=0, state_basis_node_visits=0)

    def encode(self, evidence: FixedImageEvidence, hierarchy: AreaHierarchy,
               values: Tensor | None = None) -> EncodedPrior:
        evidence.validate()
        hierarchy.validate()
        if evidence.atom_ids != hierarchy.atom_ids or evidence.identity.coordinate_id != hierarchy.coordinate_id:
            raise ValueError("evidence/hierarchy identity mismatch")
        if self.representation_mode == "multiscale" and not hierarchy.transitions:
            raise ValueError("multiscale representation requires at least one hierarchy transition; use local explicitly")
        x = evidence.values if values is None else values
        if x.requires_grad or x.shape != evidence.values.shape or x.shape[-1] != self.evidence_width or x.dtype != hierarchy.levels[0].areas.dtype or x.device != hierarchy.levels[0].areas.device or not bool(torch.isfinite(x).all()):
            raise ValueError("normalized evidence override shape/dtype/device mismatch")
        if x.numel() // x.shape[-1] > self.max_tokens:
            raise ValueError("image evidence token work cap exceeded")
        self.work["encode_calls"] += 1
        self.work["token_visits"] += x.numel() // x.shape[-1]
        tokens = self.stem(x)
        weights = evidence.token_weights
        fine = (tokens * weights[..., None]).sum(1) / weights.sum(1)[:, None]
        levels = [fine]
        if self.representation_mode == "multiscale":
            for _ in range(self.cycles):
                down = [fine]
                for l in range(len(hierarchy.transitions)):
                    down.append(F.silu(self.down(hierarchy.restrict(down[-1], l))))
                    self.work["fixed_restriction_child_visits"] += hierarchy.levels[l].areas.numel()
                top = len(down) - 1
                levels = [None] * len(down)
                levels[top] = F.silu(self.skip(down[top]) + self.neighbor(hierarchy.neighbor_mean(down[top], top)))
                for l in range(top - 1, -1, -1):
                    levels[l] = F.silu(self.skip(down[l]) + self.up(levels[l + 1][hierarchy.transitions[l].parent]) + self.neighbor(hierarchy.neighbor_mean(down[l], l)))
                fine = levels[0]
                self.work["level_node_visits"] += sum(z.areas.numel() for z in hierarchy.levels)
                self.work["level_edge_visits"] += sum(z.edge_weight.numel() for z in hierarchy.levels)
        else:
            # Fixed area restriction supplies base-coordinate context without extra parameters.
            for l in range(len(hierarchy.transitions)):
                levels.append(hierarchy.restrict(levels[-1], l))
                self.work["fixed_restriction_child_visits"] += hierarchy.levels[l].areas.numel()
        raw = self.location(fine)
        density = F.softplus(raw[:, 0]) + self.density_floor
        if self.noise_mode == "independent":
            embeddings = torch.cat((fine, torch.zeros_like(fine)), -1)
            effective = torch.ones_like(hierarchy.effective_areas)
        else:
            embeddings_list = [torch.cat((levels[-1], torch.zeros_like(levels[-1])), -1)]
            for l in range(len(hierarchy.transitions) - 1, -1, -1):
                tr = hierarchy.transitions[l]
                for p, (children, o) in enumerate(zip(tr.children, tr.orthogonal)):
                    k = len(children) - 1
                    if k:
                        detail = o[:, 1:].T @ levels[l][list(children)]
                        embeddings_list.append(torch.cat((levels[l + 1][p].expand(k, -1), detail), -1))
            embeddings = torch.cat(embeddings_list, 0)
            effective = hierarchy.effective_areas
        s = self.scale_min + (self.scale_max - self.scale_min) * torch.sigmoid(self.scale_head(embeddings))
        self.work["coefficient_node_visits"] += embeddings.shape[0]
        sigma = effective.sqrt()[:, None] * s
        variance = hierarchy.synthesize(sigma.square(), variance=True) if self.noise_mode == "hierarchical" else sigma.square()
        self.work["variance_syntheses"] += self.noise_mode == "hierarchical"
        if self.noise_mode == "hierarchical":
            self.work["variance_node_visits"] += sum(z.areas.numel() for z in hierarchy.levels)
        if not bool(torch.isfinite(variance).all()) or not bool(torch.isfinite(fine).all()):
            raise FloatingPointError("nonfinite encoded hierarchy state")
        return EncodedPrior(fine, density, raw[:, 1:], sigma.log(), variance, hierarchy.recipe_id, hierarchy.atom_ids)

    def state_from_base(self, encoded: EncodedPrior, hierarchy: AreaHierarchy, xi: Tensor) -> Tensor:
        if encoded.hierarchy_recipe_id != hierarchy.recipe_id or encoded.atom_ids != hierarchy.atom_ids:
            raise ValueError("encoded state/hierarchy identity mismatch")
        if xi.ndim != 3 or xi.shape[1:] != encoded.coefficient_log_std.shape or not bool(torch.isfinite(xi).all()):
            raise ValueError("base draw requires finite [L,A,S]")
        self.work["state_draws"] += xi.shape[0]
        self.work["state_atom_visits"] += xi.shape[0] * xi.shape[1]
        if self.noise_mode == "hierarchical":
            self.work["state_basis_node_visits"] += xi.shape[0] * sum(z.areas.numel() for z in hierarchy.levels)
        r = hierarchy.synthesize(xi) if self.noise_mode == "hierarchical" else xi
        z = hierarchy.levels[0].areas.log() + encoded.density.log() - .5 * encoded.atom_variance[:, 0] + r[..., 0]
        v = encoded.composition_location + r[..., 1:]
        w = torch.cat((z[..., None], v), -1)
        if not bool(torch.isfinite(w).all()):
            raise FloatingPointError("nonfinite synthesized state")
        return w

    def sample_state(self, encoded: EncodedPrior, hierarchy: AreaHierarchy, eps: Tensor) -> Tensor:
        return self.state_from_base(encoded, hierarchy, eps * encoded.coefficient_log_std.exp())

    @staticmethod
    def base_log_prob(encoded: EncodedPrior, xi: Tensor) -> Tensor:
        if xi.ndim != 3 or xi.shape[1:] != encoded.coefficient_log_std.shape:
            raise ValueError("base log probability shape mismatch")
        logstd = encoded.coefficient_log_std
        return (-.5 * (xi * torch.exp(-logstd)).square() - logstd - .5 * math.log(2 * math.pi)).sum((-2, -1))
