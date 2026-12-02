"""Contact-projected in-context regression on registered H&E spot fields."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn

from ..eval.v4_metrics import physical_edges
from .copir_lora import attach_dual_lora, encode_lora_batch
from .copir_objective import CopirObjective, Episode, gene_pairs, pure_teacher


@dataclass(frozen=True)
class Image:
    z: torch.Tensor
    ref: torch.Tensor
    contact: torch.Tensor
    nn6: torch.Tensor
    edge: torch.Tensor
    group: torch.Tensor
    anchor: torch.Tensor
    window: torch.Tensor
    donor_id: str

    @classmethod
    def from_physical_graph(cls, z, ref, nn6, frozen_cls, anchor, donor_id, *,
                            type_ids=None, contact=None):
        """Freeze boundaries/windows from raw H&E and physical neighbor indices."""
        nn6 = np.asarray(nn6, dtype=np.int64)
        n = len(z)
        if (nn6.shape != (n, 6) or np.any((nn6 < 0) | (nn6 >= n))
                or np.any(np.diff(np.sort(nn6, axis=1), axis=1) == 0)
                or np.any(nn6 == np.arange(n)[:, None])):
            raise ValueError("Expected six distinct, non-self physical neighbors per spot")
        graph = physical_edges(nn6, np.asarray(frozen_cls))
        win = graph.windows
        if contact is None:
            if type_ids is None or len(type_ids) != n:
                raise ValueError("Provide H&E spot types or precomputed H&E contact features")
            contact = local_contact(type_ids, graph.edges, np.split(win.indices, win.indptr[1:-1]))
        device = z.device
        window = torch.sparse_csr_tensor(
            win.indptr.astype(np.int64), win.indices.astype(np.int64), win.data,
            size=win.shape, dtype=z.dtype, device=device,
        )
        return cls(z, ref, torch.as_tensor(contact, device=device), torch.as_tensor(nn6, device=device),
                   torch.as_tensor(graph.boundary, device=device),
                   torch.as_tensor(BoundaryPreservingProjector.components(n, graph.boundary), device=device),
                   anchor, window, donor_id)


def local_contact(types, edges, windows):
    """Excess unordered contacts over the finite-population composition null."""
    types = np.asarray(types, dtype=np.int64)
    if np.any((types < 0) | (types >= 4)):
        raise ValueError("Expected four shared H&E phenotype IDs in [0, 4)")
    upper = np.triu_indices(4)
    adj = [[] for _ in types]
    edge = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    for u, v in np.unique(np.sort(edge, axis=1), axis=0):
        if u != v:
            adj[u].append(v)
    out = np.zeros((len(windows), 10), np.float32)
    for row, ids in enumerate(windows):
        nodes = set(map(int, ids))
        pairs = [(types[u], types[v]) for u in nodes for v in adj[u] if v in nodes]
        if not pairs:
            continue
        a, b = np.asarray(pairs).T
        obs = np.zeros((4, 4))
        np.add.at(obs, (np.minimum(a, b), np.maximum(a, b)), 1)
        counts = np.bincount(types[list(nodes)], minlength=4)
        expected = 2 * np.outer(counts, counts) - np.diag(counts * (counts + 1))
        out[row] = (obs / len(a) - expected / (len(nodes) * (len(nodes) - 1)))[upper]
    return out


def edge_difference(values, edges):
    return values[edges[:, 0]] - values[edges[:, 1]]


class BoundaryPreservingProjector(nn.Module):
    """Orthogonal projection onto the kernel of the boundary incidence matrix."""

    @staticmethod
    def components(n, edges):
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
        return connected_components(graph, directed=False)[1].astype(np.int64)

    def forward(self, update, group):
        # Both scatter and final sum with the anchor use FP64, even under AMP.
        update = update.double()
        sums = torch.zeros_like(update).index_add(0, group, update)
        size = update.new_zeros(len(group)).index_add(0, group, torch.ones_like(update[:, 0]))
        return (sums / size.clamp_min(1)[:, None])[group]


@dataclass(frozen=True)
class SlopeMoments:
    gram: torch.Tensor
    cross: torch.Tensor
    association: torch.Tensor

    @classmethod
    def from_rows(cls, x, residual, target, *, signed=False):
        n = max(1, len(x))
        xc = x if signed else x - x.mean(0)
        yc = target if signed else target - target.mean(0)
        return cls(x.T @ x / n, x.T @ residual / n, xc.T @ yc / n)

    @classmethod
    def mean(cls, rows):
        return cls(*(torch.stack([getattr(row, name) for row in rows]).mean(0)
                     for name in ("gram", "cross", "association")))


def _normalized_bilateral_u(association):
    total = association.sum(0)
    p = len(association)
    u = (total @ total.T - (association @ association.mT).sum(0)) / (p * (p - 1))
    u = (u + u.T) * .5
    return u / u.norm().clamp_min(1e-8)


@dataclass(frozen=True)
class SlopeBank:
    gram: torch.Tensor
    cross: torch.Tensor
    morphology_metric: torch.Tensor
    gene_metric: torch.Tensor

    @classmethod
    def from_donors(cls, moments):
        gram, cross, association = (torch.stack([getattr(m, name) for m in moments])
                                    for name in ("gram", "cross", "association"))
        x = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
        y = torch.eye(cross.shape[-1], device=cross.device, dtype=cross.dtype)
        return cls(gram, cross, x - .5 * _normalized_bilateral_u(association),
                   y + .5 * _normalized_bilateral_u(association.mT))


@dataclass(frozen=True)
class SupportBank:
    donor_ids: tuple[str, ...]
    descriptors: torch.Tensor
    node: SlopeBank
    edge: SlopeBank

    def state_dict(self):
        """Tensor-only inference statistics plus donor IDs, loadable with weights_only."""
        def block(value):
            return {f.name: getattr(value, f.name).detach() for f in fields(value)}

        return {"donor_ids": self.donor_ids, "descriptors": self.descriptors.detach(),
                "node": block(self.node), "edge": block(self.edge)}

    @classmethod
    def from_state_dict(cls, state):
        return cls(tuple(state["donor_ids"]), state["descriptors"],
                   SlopeBank(**state["node"]), SlopeBank(**state["edge"]))


class InContextSlopeBorrower(nn.Module):
    """Retrieve three training donors in the fixed H&E descriptor space."""

    def retrieve(self, descriptor, bank):
        distance = (bank.descriptors - descriptor).square().mean(1)
        ids = distance.argsort(stable=True)[:3]
        weight = (1 + distance[ids] / .25).pow(-2)
        return ids, weight / weight.sum()

    def forward(self, block, ids, weight):
        weights = weight[:, None, None]
        gram = (weights * block.gram[ids]).sum(0)
        cross = (weights * block.cross[ids]).sum(0)
        ridge = .35 * gram.diagonal().mean().clamp_min(.01)
        return torch.linalg.solve(gram + ridge * block.morphology_metric, cross @ block.gene_metric)


class ContactBoundaryRefiner(nn.Module):
    """Learn eight small contact-by-morphology axes and cap signed edge energy."""

    def __init__(self):
        super().__init__()
        self.axis = nn.Linear(64, 8)
        nn.init.zeros_(self.axis.weight)
        nn.init.zeros_(self.axis.bias)

    def features(self, z, contact):
        h = (z[:, :8] + self.axis(z)).tanh()
        return torch.cat((contact, (contact[:, :, None] * h[:, None, :]).flatten(1)), dim=1)

    def forward(self, potential, component_mean, anchor, edges):
        detail = potential.double() - component_mean
        base_norm = edge_difference(anchor, edges).norm(dim=0)
        delta_norm = edge_difference(detail, edges).norm(dim=0)
        cap = (.25 * base_norm / delta_norm.clamp_min(1e-8)).clamp_max(1)
        return detail * cap


class CoPIR(nn.Module):
    """Fit-only support sufficient statistics and H&E-only query evaluation."""

    def __init__(self):
        super().__init__()
        self.borrower = InContextSlopeBorrower()
        self.projector = BoundaryPreservingProjector()
        self.refiner = ContactBoundaryRefiner()
        self.mix_logit = nn.Parameter(torch.zeros(()))

    def fields(self, image):
        z = image.z.to(self.refiner.axis.weight.dtype)
        x = torch.cat((torch.ones_like(z[:, :1]), z, z[image.nn6].mean(1)), dim=1)
        return x, self.refiner.features(z, image.contact.to(z.dtype))

    def make_bank(self, support, pair):
        """Map donor IDs to complete-panel (Image, counts, full-library depth) sections."""
        ids = tuple(sorted(support))
        if len(ids) < 2 or any(not support[key] for key in ids):
            raise ValueError("Provide at least two distinct support donors with sections")
        nodes, edges, descriptors = [], [], []
        ij, share, _ = pair
        with torch.autocast(self.mix_logit.device.type, enabled=False):
            for donor in ids:
                node, edge, desc = [], [], []
                for image, counts, depth in support[donor]:
                    if image.donor_id != donor:
                        raise ValueError("Support image donor does not match the bank key")
                    x, f = self.fields(image)
                    clean, _ = pure_teacher(counts.to(x.dtype), ij, share.to(x.dtype),
                                            self.mix_logit.sigmoid())
                    target = torch.log1p(1e4 * clean / depth.to(x.dtype).clamp_min(1)[:, None])
                    residual = target - image.anchor.to(x.dtype)
                    d = image.edge
                    node.append(SlopeMoments.from_rows(x, residual, target))
                    edge.append(SlopeMoments.from_rows(edge_difference(f, d),
                                edge_difference(residual, d), edge_difference(target, d), signed=True))
                    desc.append(image.ref.detach().to(x.dtype).mean(0))
                descriptors.append(torch.stack(desc).mean(0))
                nodes.append(SlopeMoments.mean(node))
                edges.append(SlopeMoments.mean(edge))
            return SupportBank(ids, torch.stack(descriptors), SlopeBank.from_donors(nodes),
                               SlopeBank.from_donors(edges))

    def forward(self, image, bank, alpha=1., gamma=1., *, donor_descriptor=None):
        if image.donor_id in bank.donor_ids:
            raise ValueError("Query donor overlaps the support bank")
        if not (0 <= alpha <= 1 and 0 <= gamma <= 1):
            raise ValueError("CoPIR gates must be in [0, 1]")
        with torch.autocast(image.z.device.type, enabled=False):
            anchor = image.anchor.double()
            if alpha == gamma == 0:
                return anchor
            descriptor = image.ref.mean(0) if donor_descriptor is None else donor_descriptor
            ids, weight = self.borrower.retrieve(descriptor.detach().to(bank.descriptors.dtype), bank)
            x, f = self.fields(image)
            if alpha:
                lift = self.projector(x @ self.borrower(bank.node, ids, weight), image.group)
                result = anchor + alpha * lift
            else:
                result = anchor
            if gamma:
                potential = f @ self.borrower(bank.edge, ids, weight)
                detail = self.refiner(potential, self.projector(potential, image.group), anchor, image.edge)
                result = result + gamma * detail
            return result


__all__ = [
    "BoundaryPreservingProjector", "CoPIR", "ContactBoundaryRefiner", "CopirObjective",
    "Episode", "Image", "InContextSlopeBorrower", "SupportBank", "attach_dual_lora",
    "encode_lora_batch", "gene_pairs", "local_contact", "pure_teacher",
]
