"""Section-native expression masses and physical neighborhood exposure (B1).

Assumptions & Choices
---------------------
| Input | Convention |
| --- | --- |
| Cell area | Optional physical area in µm², relative to 100 µm² by default. |
| Sparse graph | Directed sender→receiver edges, Euclidean radius, exp(-distance/radius), quarter-radius bins. |
| Barrier | Cross-compartment weights are multiplied by 1 - barrier_penalty. |
| Rewiring | Swap sender endpoints within strata; preserve each receiver slot's weight. |
| Stage two | Caller supplies nuisance columns and L2 strength using source observations only. |
"""

from collections import defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from itertools import product
from math import exp, floor, hypot, isfinite
from random import Random

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .observation_and_geometry import residualize_nuisance


def _origin_ids(origin_cell_id, nodes, device):
    ids = torch.arange(nodes, device=device) if origin_cell_id is None else torch.as_tensor(origin_cell_id, device=device)
    if ids.shape != (nodes,) or ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
        raise ValueError("Supply one integer origin cell ID per node")
    return ids


def _exclude_same_origin(weights, origin_cell_id):
    if origin_cell_id is None:
        return weights
    if weights.size(0) != weights.size(1):
        raise ValueError("Origin cell IDs require the same receiver and sender axes")
    origins = _origin_ids(origin_cell_id, weights.size(0), weights.device)
    return weights.masked_fill(origins[:, None] == origins, 0.)


def build_sparse_niche_edges(coords, radius, max_k=16, origin_cell_id=None,
                             compartment_id=None, barrier_penalty=0.0):
    """Build a radius-limited kNN edge list by scanning neighboring grid buckets.

    Edges are ordered by receiver, then distance and sender index. Bins 0–3
    divide the radius into equal intervals. Coordinates define fixed geometry.
    """
    if (coords.ndim != 2 or coords.size(1) != 2 or not torch.isfinite(coords).all()
            or not isfinite(radius) or radius <= 0 or max_k < 1 or not 0 <= barrier_penalty <= 1):
        raise ValueError("Require finite [cell, 2] coordinates, positive radius and k, and a barrier penalty in [0, 1]")
    nodes, device = coords.size(0), coords.device
    points = coords.detach().double().cpu().tolist()
    origins = _origin_ids(origin_cell_id, nodes, device).cpu().tolist()
    compartments = None
    if compartment_id is not None:
        compartments = torch.as_tensor(compartment_id).detach().cpu()
        if compartments.shape != (nodes,):
            raise ValueError("Supply one compartment ID per node")
        compartments = compartments.tolist()
    bucket_ids = [(floor(x / radius), floor(y / radius)) for x, y in points]
    grid = defaultdict(list)
    for node, key in enumerate(bucket_ids):
        grid[key].append(node)
    offsets = tuple(product((-1, 0, 1), repeat=2))

    def neighbors(dst, x, y, a, b):
        for da, db in offsets:
            for src in grid.get((a + da, b + db), ()):
                if origins[src] == origins[dst]:
                    continue
                cross = compartments is not None and compartments[src] != compartments[dst]
                attenuation = 1 - barrier_penalty if cross else 1.
                if attenuation:
                    sx, sy = points[src]
                    distance = hypot(sx - x, sy - y)
                    if distance <= radius:
                        yield distance, src, attenuation

    senders, receivers, weights, bins = [], [], [], []
    for dst, ((x, y), (a, b)) in enumerate(zip(points, bucket_ids)):
        for distance, src, attenuation in nsmallest(max_k, neighbors(dst, x, y, a, b)):
            senders.append(src)
            receivers.append(dst)
            weights.append(attenuation * exp(-distance / radius))
            bins.append(min(3, int(4 * (distance / radius))))
    src = torch.tensor(senders, dtype=torch.long, device=device)
    dst = torch.tensor(receivers, dtype=torch.long, device=device)
    dtype = coords.dtype if coords.is_floating_point() else torch.get_default_dtype()
    return src, dst, torch.tensor(weights, dtype=dtype, device=device), torch.tensor(bins, dtype=torch.long, device=device)


def stratified_rewire_edges(src_idx, dst_idx, weights, strata_src, strata_dst, dist_bins,
                            origin_cell_id=None, n_swaps=None, generator=None, *, distance_bin_lookup=None):
    """Swap senders within endpoint strata and distance-labeled receiver slots.

    Strata are indexed by node and distance bins by edge. Supply a callable
    ``distance_bin_lookup(src, dst)`` when new edges must match their receiver
    slots' *physical* bins. Return sender indices, receiver indices, weights
    and the fraction of original edges absent at the end of the swap attempts.
    """
    if src_idx.ndim != 1 or any(x.shape != src_idx.shape for x in (dst_idx, weights, dist_bins)):
        raise ValueError("Supply aligned one-dimensional edge lists")
    src, dst = (x.detach().cpu().tolist() for x in (src_idx, dst_idx))
    labels_src, labels_dst = (torch.as_tensor(x).detach().cpu() for x in (strata_src, strata_dst))
    nodes = max(labels_src.size(0), labels_dst.size(0))
    origin = _origin_ids(origin_cell_id, nodes, src_idx.device).cpu().tolist()
    if (src_idx.dtype != torch.long or dst_idx.dtype != torch.long
            or any(s < 0 or s >= labels_src.size(0) or d < 0 or d >= labels_dst.size(0) for s, d in zip(src, dst))):
        raise ValueError("Endpoint indices must be long indices into their node strata")
    edges = set(zip(src, dst))
    if len(edges) != len(src) or any(origin[s] == origin[d] for s, d in edges):
        raise ValueError("Input edges must be unique and connect distinct origins")
    attempts = len(src) if n_swaps is None else n_swaps
    if attempts < 0:
        raise ValueError("Swap attempts must be nonnegative")
    labels_src, labels_dst = (list(map(tuple, x.flatten(1).tolist())) if x.ndim > 1
                              else x.tolist() for x in (labels_src, labels_dst))
    bins = dist_bins.detach().cpu().tolist()
    groups = defaultdict(list)
    for edge, (s, d, distance) in enumerate(zip(src, dst, bins)):
        groups[labels_src[s], labels_dst[d], distance].append(edge)
    eligible = [group for group in groups.values() if len(group) > 1 for _ in range(len(group))]
    if not eligible or not attempts:
        return src_idx, dst_idx, weights, 0.
    device = None if generator is None else generator.device
    rng = Random(torch.randint(2**62, (), device=device, generator=generator).item())
    occupied = edges.copy()
    for _ in range(attempts):
        a, b = rng.sample(rng.choice(eligible), 2)
        sa, sb, da, db = src[a], src[b], dst[a], dst[b]
        first, second = (sb, da), (sa, db)
        if origin[sb] == origin[da] or origin[sa] == origin[db] or first in occupied or second in occupied:
            continue
        if distance_bin_lookup is not None and (distance_bin_lookup(*first) != bins[a]
                                                or distance_bin_lookup(*second) != bins[b]):
            continue
        occupied.difference_update(((sa, da), (sb, db)))
        occupied.update((first, second))
        src[a], src[b] = sb, sa
    return src_idx.new_tensor(src), dst_idx, weights, len(edges - occupied) / len(edges)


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
    def contact(shared_length: Tensor, receiver_perimeter: Tensor, *, origin_cell_id=None) -> Tensor:
        """Return [receiver, sender] contact fractions for positive perimeters."""
        if not (torch.isfinite(receiver_perimeter) & (receiver_perimeter > 0)).all():
            raise ValueError("Receiver perimeters must be positive and finite")
        return _exclude_same_origin(shared_length / receiver_perimeter[:, None], origin_cell_id)

    @staticmethod
    def paracrine(
        barrier_distance: Tensor,
        owned_area: Tensor,
        *,
        decay_length: float,
        cutoff: float,
        reference_area: float,
        origin_cell_id=None,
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
        return _exclude_same_origin((kernel @ owned_area) / reference_area, origin_cell_id)

    @staticmethod
    def knn_graph(weights: Tensor, distances: Tensor, *, k: int, origin_cell_id=None) -> Tensor:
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
        origins = _origin_ids(origin_cell_id, nodes, weights.device)
        available = ((origins[receiver] != origins[sender]) & torch.isfinite(distance)
                     & (edges.values() != 0)).nonzero().flatten()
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
        weights: Tensor, spec: RewireSpec, *, return_stats: bool = False, origin_cell_id=None,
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
        origins = _origin_ids(origin_cell_id, nodes, weights.device)
        keep = (origins[receiver] != origins[sender]) & (sparse.values() != 0)
        origins = origins.cpu().tolist()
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
                if (origins[i] == origins[l] or origins[k] == origins[j] or new_a in occupied or new_b in occupied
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
        origin_cell_id=None,
    ) -> Tensor:
        """Use [receiver, sender, program] weights and [cell, program] competence."""
        if rewire_graph is not None:
            weights = self.rewire_graph(weights, rewire_graph, origin_cell_id=origin_cell_id)
        origins = _origin_ids(origin_cell_id, weights.size(0), weights.device)
        if weights.layout == torch.sparse_coo:
            weights = weights.coalesce()
            receiver, sender, program = weights.indices()
            keep = origins[receiver] != origins[sender]
            receiver, sender, program = receiver[keep], sender[keep], program[keep]
            contribution = weights.values()[keep] * sender_competence[sender, program]
            bins = receiver * weights.size(2) + program
            exposure = contribution.new_zeros(receiver_competence.numel()).index_add(0, bins, contribution)
            return receiver_competence * exposure.reshape_as(receiver_competence)
        self_edges = origins[:, None] == origins
        weights = weights.masked_fill(self_edges[..., None], 0)
        return receiver_competence * torch.einsum("ijr,jr->ir", weights, sender_competence)


stratified_rewire_graph = PhysicalNicheExposure.rewire_graph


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
        self.register_buffer("_intrinsic_and_unresolved_frozen", torch.zeros((), dtype=torch.bool, device=atlas.device))
        self.register_load_state_dict_post_hook(self._restore_stage)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Checkpoints from before the two-stage fit are trainable on load.
        name = prefix + "_intrinsic_and_unresolved_frozen"
        state_dict.setdefault(name, torch.zeros_like(self._intrinsic_and_unresolved_frozen))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _restore_stage(self, module, incompatible_keys):
        self.intrinsic_head.requires_grad_(not bool(self._intrinsic_and_unresolved_frozen))
        if self._intrinsic_and_unresolved_frozen:
            for parameter in self.intrinsic_head.parameters():
                parameter.grad = None

    def freeze_intrinsic_and_unresolved(self):
        """Fit niche amplitudes with fixed optical and unresolved predictors."""
        self._intrinsic_and_unresolved_frozen.fill_(True)
        self._restore_stage(self, None)

    def unfreeze_all(self):
        self._intrinsic_and_unresolved_frozen.fill_(False)
        self.requires_grad_(True)

    def niche_l2_penalty(self):
        return self.beta.square().sum()

    @staticmethod
    def project_niche_orthogonal_to_nuisance(niche_design, nuisance_design, weights=None):
        """Residualize the niche design in the source observation metric."""
        return residualize_nuisance(niche_design, nuisance_design, weights)

    def forward(
        self,
        features: Tensor,
        cell_mask: Tensor,
        exposure: Tensor,
        *,
        unresolved: UnresolvedTissue | None = None,
        query: QueryGenes | None = None,
        beta: Tensor | float | None = None,
        cell_area: Tensor | None = None,
        reference_area: float = 100.,
    ) -> CellNichePrediction:
        """Pool [cell, sample, feature] inputs through [cell, sample] masks."""
        mask_size = cell_mask.sum(dim=1, keepdim=True)
        if (mask_size == 0).any():
            raise ValueError("Use unresolved tissue for empty optical masks")
        pooled = features.masked_fill(~cell_mask[..., None], 0).sum(dim=1) / mask_size
        intrinsic = self.intrinsic_head(pooled)
        return self.from_mixture(
            intrinsic[:, :-1].softmax(dim=1), F.softplus(intrinsic[:, -1]), exposure,
            unresolved=unresolved, query=query, beta=beta, cell_area=cell_area, reference_area=reference_area,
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
        cell_area: Tensor | None = None,
        reference_area: float = 100.,
    ) -> CellNichePrediction:
        """Apply B1 to state probabilities and anchor masses.

        With ``cell_area``, ``anchor_mass`` is the mass per reference area
        after the intrinsic softplus. Otherwise it is already extensive.
        """
        if cell_area is not None:
            area_dtype = anchor_mass.dtype if anchor_mass.is_floating_point() else torch.get_default_dtype()
            cell_area = torch.as_tensor(cell_area, dtype=area_dtype, device=anchor_mass.device)
            _require_nonnegative(cell_area, "Cell area")
            if cell_area.shape != (mixture.size(0),) or not isfinite(reference_area) or reference_area <= 0:
                raise ValueError("Supply one cell area per cell and a finite positive reference area")
            anchor_mass = (cell_area / reference_area) * anchor_mass
        frozen = bool(self._intrinsic_and_unresolved_frozen)
        if frozen:
            mixture, anchor_mass, exposure = mixture.detach(), anchor_mass.detach(), exposure.detach()
        _require_nonnegative(mixture, "Intrinsic mixture")
        _require_nonnegative(anchor_mass, "Cell anchor mass")
        response = exposure * (self.beta if beta is None else beta)
        base = mixture.double() @ self.atlas.double()
        _require_nonnegative(base, "Base spectrum")
        tilt = response.double() @ self.program_loadings.double().T
        anchor_base = base.index_select(1, self.anchor_indices)
        anchor_tilt = tilt.index_select(1, self.anchor_indices)
        if not (anchor_base.sum(1) > 0).all():
            raise ValueError("Intrinsic mixtures need positive anchor support")

        peak = tilt.amax(1, keepdim=True)
        anchor_peak = anchor_tilt.masked_fill(anchor_base == 0, -torch.inf).amax(1, keepdim=True)
        # Recenter on the anchors when a large non-anchor tilt would underflow
        # their partition. The anchor partition is shared with all query genes.
        shift = torch.where(peak - anchor_peak > 500, anchor_peak, peak).detach()
        denominator = _multiply_exp(anchor_base, anchor_tilt - shift).sum(1, keepdim=True)

        def cell_mass(spectrum: Tensor, logits: Tensor) -> Tensor:
            return (anchor_mass[:, None] * (_multiply_exp(spectrum, logits - shift) / denominator)).to(mixture.dtype)

        resolved = cell_mass(base, tilt)
        if query is not None:
            if frozen:
                query = QueryGenes(query.atlas.detach(), query.loadings.detach())
            _require_nonnegative(query.atlas, "Query base spectrum")
            query_base = mixture.double() @ (query.atlas.double() / self.atlas_totals.double())
            _require_nonnegative(query_base, "Query base spectrum")
            query_tilt = response.double() @ query.loadings.double().T
            resolved = torch.cat((resolved, cell_mass(query_base, query_tilt)), 1)

        if unresolved is None:
            return CellNichePrediction(resolved, resolved[:0], resolved.new_zeros(()))

        spectrum, unresolved_anchor = unresolved.spectrum, unresolved.anchor_mass
        if frozen:
            spectrum, unresolved_anchor = spectrum.detach(), unresolved_anchor.detach()
        _require_nonnegative(spectrum, "Unresolved spectrum")
        _require_nonnegative(unresolved_anchor, "Unresolved anchor mass")
        totals = spectrum.index_select(1, self.anchor_indices).sum(1, keepdim=True)
        if not (totals > 0).all():
            raise ValueError("Each unresolved tissue spectrum needs positive anchor support")
        if query is not None:
            if unresolved.query_spectrum is None:
                raise ValueError("Supply unresolved tissue spectra for the appended genes")
            query_spectrum = unresolved.query_spectrum.detach() if frozen else unresolved.query_spectrum
            _require_nonnegative(query_spectrum, "Unresolved query spectrum")
            spectrum = torch.cat((spectrum, query_spectrum), 1)
        unresolved_mass = unresolved_anchor[:, None] * (spectrum / totals)
        unresolved_total = unresolved_anchor.sum()
        total = anchor_mass.sum() + unresolved_total
        fraction = unresolved_total / torch.where(total > 0, total, 1)
        return CellNichePrediction(resolved, unresolved_mass, fraction)


def _require_nonnegative(values, name):
    if not (torch.isfinite(values) & (values >= 0)).all():
        raise ValueError(f"{name} must be finite and nonnegative")


def _multiply_exp(spectrum, log_weight):
    # Factor large positive exponents so a rare gene can remain representable.
    log_weight = torch.where((spectrum == 0) & (log_weight > 1400), 1400., log_weight)
    excess = (log_weight - 700).clamp_min(0.)
    return (spectrum * excess.exp()) * (log_weight - excess).exp()


CellNicheField = CellNativeNicheField
