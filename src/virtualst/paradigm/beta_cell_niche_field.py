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
    def rewire_graph(weights: Tensor, spec: RewireSpec) -> Tensor:
        """Swap senders in directed, program-specific edges with matching strata.

        Both endpoint degrees and distance-label counts are preserved. Each edge
        carries its receiver-side weight, so receiver weight totals are preserved.
        Edges without admissible swaps can survive the negative control.
        """
        nodes, senders, programs = weights.shape
        if (nodes != senders or spec.cell_strata.shape[0] != nodes
                or spec.distance_bins.shape != (nodes, nodes) or spec.attempts < 0):
            raise ValueError("Rewire strata, distance bins and swap budget must match the graph")
        labels = spec.cell_strata.reshape(nodes, -1).detach().cpu().tolist() if nodes else []
        labels = [tuple(row) for row in labels]
        distances = spec.distance_bins.detach().cpu().numpy()
        rng = Random(spec.seed)
        rewired = torch.zeros_like(weights)
        for program in range(programs):
            edges = weights[:, :, program].detach().nonzero().cpu().tolist()
            occupied = {(i, j) for i, j in edges if i != j}
            groups = defaultdict(list)
            for i, j in edges:
                if i != j:
                    groups[labels[i], labels[j], distances[i, j]].append((i, j, j))
            for (_, _, distance), group in groups.items():
                attempts = spec.attempts if len(group) > 1 else 0
                for _ in range(attempts):
                    a, b = rng.sample(range(len(group)), 2)
                    i, j, original_j = group[a]
                    k, l, original_l = group[b]
                    if (i == l or k == j or (i, l) in occupied or (k, j) in occupied
                            or distances[i, l] != distance or distances[k, j] != distance):
                        continue
                    occupied.difference_update(((i, j), (k, l)))
                    occupied.update(((i, l), (k, j)))
                    group[a] = (i, l, original_j)
                    group[b] = (k, j, original_l)
                receivers, new_senders, old_senders = zip(*group)
                rewired[receivers, new_senders, program] = weights[receivers, old_senders, program]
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
        fraction = intersection_area / support_area
        if fraction.ndim == 2:
            return fraction @ mass
        return torch.einsum("aig,ig->ag", fraction, mass)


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
        base = mixture @ self.atlas
        tilt = response @ self.program_loadings.T
        anchor_base = base.index_select(1, self.anchor_indices)
        anchor_tilt = tilt.index_select(1, self.anchor_indices)
        # Stabilize against the supported anchors alone, retaining exact atlas zeros.
        anchor_tilt = anchor_tilt.masked_fill(anchor_base == 0, -torch.inf)
        shift = anchor_tilt.amax(1, keepdim=True)
        denominator = (anchor_base * (anchor_tilt - shift).exp()).sum(1, keepdim=True)

        def cell_mass(spectrum: Tensor, logits: Tensor) -> Tensor:
            multiplier = (logits - shift).masked_fill(spectrum == 0, -torch.inf).exp()
            return anchor_mass[:, None] * (spectrum * multiplier / denominator)

        resolved = cell_mass(base, tilt)
        if query is not None:
            query_base = mixture @ (query.atlas / self.atlas_totals)
            resolved = torch.cat((resolved, cell_mass(query_base, response @ query.loadings.T)), 1)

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
