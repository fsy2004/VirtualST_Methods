"""Section-native expression masses and physical neighborhood exposure (B1)."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from random import Random

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RewireSpec:
    """Per-cell lineage, compartment and density strata and pairwise distance bins.

    ``attempts`` is the swap budget per eligible edge stratum and program.
    Equal distance labels may represent exact distances or prespecified bins.
    """

    cell_strata: Tensor
    distance_bins: Tensor
    seed: int
    attempts: int


@dataclass(frozen=True)
class RewireStats:
    """Final changed directed edges across programs, excluding self-edges."""

    original_edges: int
    changed_edges: int

    @property
    def changed_fraction(self) -> float:
        return self.changed_edges / max(self.original_edges, 1)


class PhysicalNicheExposure(nn.Module):
    """Geometry is measured in one registered physical coordinate frame."""

    @staticmethod
    def contact(shared_length: Tensor, receiver_perimeter: Tensor) -> Tensor:
        """Return [receiver, sender] contact fractions for positive perimeters."""
        if not (torch.isfinite(receiver_perimeter) & (receiver_perimeter > 0)).all():
            raise ValueError("Receiver perimeters must be positive and finite")
        return shared_length / receiver_perimeter[:, None]

    @staticmethod
    def paracrine(
        barrier_distance: Tensor,
        owned_area: Tensor,
        *,
        decay_length: float,
        cutoff: float,
        reference_area: float,
    ) -> Tensor:
        """Integrate truncated exp(-distance / decay_length) over sender support.

        Distances [receiver, site] follow H&E tissue barriers (inf is blocked).
        ``owned_area[site, sender]`` is physical quadrature area times ownership.
        Keep the distance field and quadrature fixed under sender subdivision and
        partition each site's owned area between its fragments.
        """
        if not all(isfinite(v) and v > 0 for v in (decay_length, cutoff, reference_area)):
            raise ValueError("Decay length, cutoff and reference area must be positive and finite")
        kernel = (-barrier_distance / decay_length).exp()
        kernel = kernel.masked_fill(barrier_distance > cutoff, 0)
        return (kernel @ owned_area) / reference_area

    @staticmethod
    def knn_graph(weights: Tensor, distances: Tensor, *, k: int) -> Tensor:
        """Keep up to k nearest available senders per receiver and program in COO.

        Exclude self-edges and blocked (infinite) distances. Sender index
        breaks distance ties. Use this same graph as the original and rewire
        input when measuring a sparse-topology negative control.
        """
        nodes, senders, programs = weights.shape
        if nodes != senders or distances.shape != (nodes, nodes) or k < 1:
            raise ValueError("Require a square contact graph, matching distances and positive k")
        edges = weights.to_sparse().coalesce()
        receiver, sender, program = edges.indices()
        distance = distances[receiver, sender]
        available = ((receiver != sender) & torch.isfinite(distance) & (edges.values() != 0)).nonzero().flatten()
        order = available[distance[available].argsort(stable=True)]
        group = receiver * programs + program
        order = order[group[order].argsort(stable=True)]
        positions = torch.arange(order.numel(), device=order.device)
        starts = torch.where(group[order] != group[order].roll(1), positions, 0).cummax(0).values
        keep = order[positions - starts < k]
        return torch.sparse_coo_tensor(
            edges.indices()[:, keep], edges.values()[keep], weights.shape
        ).coalesce()

    @staticmethod
    def rewire_graph(
        weights: Tensor, spec: RewireSpec, *, return_stats: bool = False
    ) -> Tensor | tuple[Tensor, RewireStats]:
        """Swap senders in directed, program-specific edges with matching strata.

        Both endpoint degrees and distance-label counts are preserved. Each edge
        carries its receiver-side weight, so receiver weight totals are preserved.
        Both dense and COO graphs are accepted. With return_stats=True, a
        saturated stratum is visible as zero final edge turnover. Compare a
        kNN graph and its rewire when dense support leaves no vacancies.
        """
        nodes, senders, _ = weights.shape
        if (nodes != senders or spec.cell_strata.shape[0] != nodes
                or spec.distance_bins.shape != (nodes, nodes) or spec.attempts < 0):
            raise ValueError("Rewire strata, distance bins and swap budget must match the graph")
        labels = spec.cell_strata.reshape(nodes, -1).detach().cpu().tolist() if nodes else []
        labels = [tuple(row) for row in labels]
        distances = spec.distance_bins.detach().cpu().numpy()
        rng = Random(spec.seed)
        sparse = weights.to_sparse().coalesce()
        receiver, sender, program = sparse.indices()
        keep = (receiver != sender) & (sparse.values() != 0)
        indices, values = sparse.indices()[:, keep], sparse.values()[keep]
        edges = [tuple(edge) for edge in indices.detach().T.cpu().tolist()]
        original = set(edges)
        occupied = original.copy()
        groups = defaultdict(list)
        for edge_id, (i, j, r) in enumerate(edges):
            groups[r, labels[i], labels[j], distances[i, j]].append(edge_id)
        for (_, _, _, distance), group in sorted(groups.items(), key=lambda entry: entry[0][0]):
            for _ in range(spec.attempts if len(group) > 1 else 0):
                a, b = rng.sample(group, 2)
                i, j, r = edges[a]
                k, l, _ = edges[b]
                new_a, new_b = (i, l, r), (k, j, r)
                if (i == l or k == j or new_a in occupied or new_b in occupied
                        or distances[i, l] != distance or distances[k, j] != distance):
                    continue
                occupied.difference_update((edges[a], edges[b]))
                occupied.update((new_a, new_b))
                edges[a], edges[b] = new_a, new_b
        indices = indices.new_tensor(edges).reshape(-1, 3).T
        rewired = torch.sparse_coo_tensor(indices, values, weights.shape).coalesce()
        if weights.layout == torch.strided:
            rewired = rewired.to_dense()
        if return_stats:
            return rewired, RewireStats(len(original), len(original - occupied))
        return rewired

    def forward(
        self,
        weights: Tensor,
        sender_competence: Tensor,
        receiver_competence: Tensor,
        *,
        rewire_graph: RewireSpec | None = None,
    ) -> Tensor:
        """Use [receiver, sender, program] weights and [cell, program] competence."""
        if rewire_graph is not None:
            weights = self.rewire_graph(weights, rewire_graph)
        if weights.layout == torch.sparse_coo:
            weights = weights.coalesce()
            receiver, sender, program = weights.indices()
            keep = receiver != sender
            receiver, sender, program = receiver[keep], sender[keep], program[keep]
            contribution = weights.values()[keep] * sender_competence[sender, program]
            bins = receiver * weights.size(2) + program
            exposure = contribution.new_zeros(receiver_competence.numel()).index_add(0, bins, contribution)
            return receiver_competence * exposure.reshape_as(receiver_competence)
        self_edges = torch.eye(weights.shape[0], dtype=torch.bool, device=weights.device)
        weights = weights.masked_fill(self_edges[..., None], 0)
        return receiver_competence * torch.einsum("ijr,jr->ir", weights, sender_competence)


@dataclass(frozen=True)
class QueryGenes:
    """Append frozen atlas columns [state, gene] and loadings [gene, program].

    Atlas columns use the same input units as the fitted panel. A zero loading
    retains the anchor-relative denominator and can yield a passive response.
    """

    atlas: Tensor
    loadings: Tensor


@dataclass(frozen=True)
class UnresolvedTissue:
    """Source profiles [region, gene] and their predicted anchor mass [region]."""

    spectrum: Tensor
    anchor_mass: Tensor
    query_spectrum: Tensor | None = None


@dataclass(frozen=True)
class CellNichePrediction:
    cell_mass: Tensor
    unresolved_mass: Tensor
    unresolved_fraction: Tensor

    def integrate(self, intersection_area: Tensor, support_area: Tensor) -> Tensor:
        """Integrate unit-mass kernels through any physical aperture.

        Sources are ordered as cells followed by unresolved regions. For uniform
        kernels, supply [aperture, source] actual overlap areas and [source] full
        areas. The optional final gene dimension supports gene-specific kernels
        with preweighted overlap and full integrals. A Visium disk, HD square or
        polygon uses its own intersection, including partial overlaps and gaps.
        """
        if not (torch.isfinite(support_area) & (support_area > 0)).all():
            raise ValueError("Kernel support integrals must be positive and finite")
        mass = torch.cat((self.cell_mass, self.unresolved_mass))
        sources, genes = mass.shape
        if intersection_area.ndim == 2 and intersection_area.size(1) == sources:
            if support_area.shape != (sources,):
                raise ValueError("Uniform kernels require [source] support integrals")
            return (intersection_area / support_area) @ mass
        if intersection_area.ndim != 3 or intersection_area.shape[1:] != (sources, genes):
            raise ValueError("Overlap must have shape [aperture, source] or [aperture, source, gene]")
        if support_area.shape == (sources,):
            support_area = support_area[:, None]
        if support_area.shape not in ((sources, 1), (sources, genes)):
            raise ValueError("Gene-specific kernels require [source] or [source, gene] support integrals")
        return torch.einsum("aig,ig->ag", intersection_area / support_area, mass)


class CellNativeNicheField(nn.Module):
    """Predict optical-cell anchor mass and composition, then apply B1.

    Pooling consumes pointwise intrinsic features and boolean nuclear/cytoplasmic
    ownership masks. Compute any receptive-field features inside each masked cell
    upstream to keep their provenance intrinsic. Exposure comes from the separate
    physical operator. The atlas, anchor indices and signed program loadings are
    fixed buffers. The shared response amplitudes start at zero.
    """

    def __init__(
        self, feature_dim: int, atlas: Tensor, anchor_indices: Tensor, program_loadings: Tensor
    ) -> None:
        super().__init__()
        anchors = torch.as_tensor(anchor_indices, device=atlas.device)
        if anchors.dtype == torch.bool:
            if anchors.shape != (atlas.shape[1],):
                raise ValueError("Anchor mask must cover the fitted gene panel")
            anchors = anchors.nonzero().flatten()
        if (anchors.dtype != torch.long or anchors.ndim != 1 or anchors.numel() == 0
                or anchors.unique().numel() != anchors.numel()
                or (anchors < 0).any() or (anchors >= atlas.shape[1]).any()):
            raise ValueError("Use a nonempty set of unique fixed anchor indices")
        atlas_totals = atlas.index_select(1, anchors).sum(1, keepdim=True)
        if not (torch.isfinite(atlas) & (atlas >= 0)).all() or not (atlas_totals > 0).all():
            raise ValueError("Atlas rows require finite spectra and positive anchor totals")
        if program_loadings.ndim != 2 or program_loadings.shape[0] != atlas.shape[1]:
            raise ValueError("Supply one signed loading row per fitted gene")
        self.register_buffer("anchor_indices", anchors.clone())
        self.register_buffer("atlas_totals", atlas_totals.detach().clone())
        self.register_buffer("atlas", (atlas / atlas_totals).detach())
        self.register_buffer("program_loadings", program_loadings.detach().to(atlas).clone())
        self.beta = nn.Parameter(atlas.new_zeros(program_loadings.shape[1]))
        self.intrinsic_head = nn.Linear(
            feature_dim, atlas.shape[0] + 1, dtype=atlas.dtype, device=atlas.device
        )

    def forward(
        self,
        features: Tensor,
        cell_mask: Tensor,
        exposure: Tensor,
        *,
        unresolved: UnresolvedTissue | None = None,
        query: QueryGenes | None = None,
        beta: Tensor | float | None = None,
    ) -> CellNichePrediction:
        """Pool [cell, sample, feature] inputs through [cell, sample] masks."""
        mask_size = cell_mask.sum(dim=1, keepdim=True)
        if (mask_size == 0).any():
            raise ValueError("Use unresolved tissue for empty optical masks")
        pooled = features.masked_fill(~cell_mask[..., None], 0).sum(dim=1) / mask_size
        intrinsic = self.intrinsic_head(pooled)
        return self.from_mixture(
            intrinsic[:, :-1].softmax(dim=1), F.softplus(intrinsic[:, -1]), exposure,
            unresolved=unresolved, query=query, beta=beta,
        )

    def from_mixture(
        self,
        mixture: Tensor,
        anchor_mass: Tensor,
        exposure: Tensor,
        *,
        unresolved: UnresolvedTissue | None = None,
        query: QueryGenes | None = None,
        beta: Tensor | float | None = None,
    ) -> CellNichePrediction:
        """Apply B1 to intrinsic state probabilities and reference anchor masses."""
        response = exposure * (self.beta if beta is None else beta)
        base = mixture.double() @ self.atlas.double()
        tilt = response.double() @ self.program_loadings.double().T
        anchor_base = base.index_select(1, self.anchor_indices)
        anchor_tilt = tilt.index_select(1, self.anchor_indices)
        if not (anchor_base.sum(1) > 0).all():
            raise ValueError("Intrinsic mixtures need positive anchor support")

        def log_positive(x: Tensor) -> Tensor:
            return torch.where(x > 0, x, 1.).log().masked_fill(x == 0, -torch.inf)

        log_denominator = (log_positive(anchor_base) + anchor_tilt).logsumexp(1, keepdim=True)

        def cell_mass(spectrum: Tensor, logits: Tensor) -> Tensor:
            if not anchor_tilt.count_nonzero() and not logits.count_nonzero():
                denominator = (anchor_base * anchor_tilt.exp()).sum(1, keepdim=True)
                return (anchor_mass[:, None] * (spectrum * logits.exp() / denominator)).to(mixture.dtype)
            log_mass = log_positive(anchor_mass[:, None].double()) + log_positive(spectrum)
            return (log_mass + (logits - log_denominator)).exp().to(mixture.dtype)

        resolved = cell_mass(base, tilt)
        if query is not None:
            query_base = mixture.double() @ (query.atlas.double() / self.atlas_totals.double())
            query_tilt = response.double() @ query.loadings.double().T
            resolved = torch.cat((resolved, cell_mass(query_base, query_tilt)), 1)

        if unresolved is None:
            return CellNichePrediction(resolved, resolved[:0], resolved.new_zeros(()))

        spectrum = unresolved.spectrum
        totals = spectrum.index_select(1, self.anchor_indices).sum(1, keepdim=True)
        if not (totals > 0).all():
            raise ValueError("Each unresolved tissue spectrum needs positive anchor support")
        if query is not None:
            if unresolved.query_spectrum is None:
                raise ValueError("Supply unresolved tissue spectra for the appended genes")
            spectrum = torch.cat((spectrum, unresolved.query_spectrum), 1)
        unresolved_mass = unresolved.anchor_mass[:, None] * (spectrum / totals)
        unresolved_total = unresolved.anchor_mass.sum()
        total = anchor_mass.sum() + unresolved_total
        fraction = unresolved_total / torch.where(total > 0, total, 1)
        return CellNichePrediction(resolved, unresolved_mass, fraction)
