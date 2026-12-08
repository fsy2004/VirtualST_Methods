"""Physical optical features and FP64 finite-volume allocation for MOSAIC."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..paradigm.observation_and_geometry import ApertureIntegrator, UnifiedObservationLoss

if TYPE_CHECKING:
    from ..server.highres_token_store import OpticalTokenBatch


@dataclass(frozen=True)
class OpticalField:
    h_a: Tensor       # [core parent, 16, feature]
    xy_um: Tensor     # [core parent, 16, 2], physical x/y, in native row-major order
    areas: Tensor     # [core parent, 16], square µm
    parent_indices: Tensor


class HaloConv(nn.Module):
    """Masked axial parent convolution with affine or tile-constant output."""

    def __init__(self, width, halo_mode: str = "affine"):
        super().__init__()
        if halo_mode not in ("affine", "coarse_bias"):
            raise ValueError(f"Unknown halo_mode: {halo_mode}")
        self.halo_mode = halo_mode
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.lift = nn.Linear(width, width if halo_mode == "coarse_bias" else 3 * width, bias=False)
        self.register_buffer("stencil", torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))

    def forward(self, parent_mean, tissue_mask, unit_xy):
        grid = parent_mean.new_zeros((*tissue_mask.shape, parent_mean.size(-1)))
        grid[tissue_mask] = parent_mean
        context = F.conv2d(grid.permute(2, 0, 1)[None], self.conv.weight * self.stencil, padding=1)
        tiles = self.lift(context[0].permute(1, 2, 0)[tissue_mask])
        if self.halo_mode == "coarse_bias":
            return tiles[:, None].expand(-1, unit_xy.size(1), -1)
        bias, slope_x, slope_y = tiles.chunk(3, dim=-1)
        return (bias[:, None] + slope_x[:, None] * (unit_xy[..., :1] - .5)
                + slope_y[:, None] * (unit_xy[..., 1:] - .5))


def _native_branch(width):
    return nn.Sequential(nn.Conv2d(64, width, 1), nn.SiLU(),
                         nn.Conv2d(width, width, 3, padding=1, groups=width),
                         nn.SiLU(), nn.Conv2d(width, width, 1))


class NativeTokenPyramid(nn.Module):
    """Sample both native grids at physical points and return core features only."""

    def __init__(self, *, token_width=32, cls_width=16, cls_dims=(1536, 1024),
                 spatial_sigma_um=8., boundary_sigma=1., use_halo=True,
                 halo_mode: str = "affine", subcell_damping: float = 0.):
        super().__init__()
        if not spatial_sigma_um > 0 or not boundary_sigma > 0:
            raise ValueError("Bilateral scales must be positive")
        self.midnight = _native_branch(token_width)
        self.phikon = _native_branch(token_width)
        self.midnight_cls = nn.Linear(cls_dims[0], cls_width)
        self.phikon_cls = nn.Linear(cls_dims[1], cls_width)
        self.out_dim = 2 * (token_width + cls_width)
        self.message = nn.Linear(self.out_dim, self.out_dim, bias=False)
        self.halo = HaloConv(self.out_dim, halo_mode)
        if not 0 <= subcell_damping <= 1:
            raise ValueError("subcell_damping must be in [0, 1]")
        self.subcell_damping = subcell_damping
        self.update = nn.Sequential(nn.Linear(3 * self.out_dim, self.out_dim), nn.SiLU(),
                                    nn.Linear(self.out_dim, self.out_dim))
        self.spatial_sigma_um, self.boundary_sigma = spatial_sigma_um, boundary_sigma
        self.use_halo = use_halo
        row, col = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
        rc = torch.stack((row.flatten(), col.flatten()), -1)
        self.register_buffer("unit_xy", (rc.flip(-1).double() + .5) / 4)
        self.register_buffer("neighbors", (rc[:, None] - rc[None, :]).abs().sum(-1) == 1)

    def encode(self, batch: OpticalTokenBatch, *, xy_um=None, areas=None) -> OpticalField:
        """Optional physical centroids and clipped areas are packed [tile, 16, ...]."""
        ref = self.midnight_cls.weight
        affine = torch.as_tensor(batch.unit_to_um, device=ref.device, dtype=torch.float64)
        linear, origin = affine[:, :2, :2], affine[:, None, :2, 2]
        if xy_um is None:
            unit = self.unit_xy.double().expand(len(affine), -1, -1)
            xy = unit @ linear.mT + origin
        else:
            xy = torch.as_tensor(xy_um, device=ref.device, dtype=torch.float64)
            unit = torch.linalg.solve(linear, (xy - origin).mT).mT
        if xy.shape != (len(affine), 16, 2) or not ((unit >= -1e-9) & (unit <= 1 + 1e-9)).all():
            raise ValueError("Expected physical centroids within each tile, in 4×4 row-major order")
        if areas is None:
            areas = (torch.linalg.det(linear).abs() / 16)[:, None].expand(-1, 16)
        areas = torch.as_tensor(areas, device=ref.device, dtype=torch.float64)
        if areas.shape != xy.shape[:2] or not (torch.isfinite(areas) & (areas >= 0)).all():
            raise ValueError("Expected nonnegative physical areas per sampled subcell")

        def sample(values, branch):
            tokens = torch.as_tensor(values, device=ref.device, dtype=ref.dtype).permute(0, 3, 1, 2)
            features = branch(tokens)
            grid = (2 * unit - 1).reshape(-1, 4, 4, 2).to(features)
            return F.grid_sample(features, grid, padding_mode="border", align_corners=False).flatten(2).transpose(1, 2)

        def cls(values, projection):
            return projection(torch.as_tensor(values, device=ref.device, dtype=ref.dtype))[:, None].expand(-1, 16, -1)

        native = torch.cat((sample(batch.midnight_spatial, self.midnight),
                            sample(batch.phikon_spatial, self.phikon)), dim=-1)
        local = torch.cat((native, cls(batch.midnight_cls, self.midnight_cls),
                           cls(batch.phikon_cls, self.phikon_cls)), dim=-1)
        supported = areas > 0
        # Squared pairwise distances in physical and optical coordinates.
        d2 = ((xy[:, :, None] - xy[:, None, :]) / self.spatial_sigma_um).square().sum(-1)
        optical = native.to(torch.promote_types(native.dtype, torch.float32))
        edge2 = ((optical[:, :, None] - optical[:, None, :]) / self.boundary_sigma).square().mean(-1)
        adjacent = self.neighbors & supported[:, :, None] & supported[:, None, :]
        weights = (-.5 * (d2 + edge2)).masked_fill(~adjacent, -torch.inf).exp()
        weights = (weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)).to(local)
        message = self.message(weights @ local - weights.sum(-1, keepdim=True) * local)
        decoupled = self.halo.halo_mode == "coarse_bias"
        if self.use_halo or decoupled:
            tile_area = areas.sum(-1, keepdim=True)
            share = areas / torch.where(tile_area > 0, tile_area, 1.)
            mean = (local * share.to(local)[..., None]).sum(1)
        if self.use_halo:
            tissue = torch.as_tensor(batch.tissue_mask, device=ref.device)
            context = self.halo(mean, tissue, unit.to(local))
        else:
            context = torch.zeros_like(local)
        if decoupled:
            h = local + self.update(torch.cat((local, torch.zeros_like(local), message), dim=-1))
            if self.subcell_damping:
                average = (h * share.to(h)[..., None]).sum(1, keepdim=True)
                h = torch.lerp(h, average, self.subcell_damping)
            if self.use_halo:
                zero = torch.zeros_like(mean)
                # Apply the nonlinear context update once per tile so it cannot
                # modulate native subcell contrast through the local features.
                delta = (self.update(torch.cat((mean, context[:, 0], zero), dim=-1))
                         - self.update(torch.cat((mean, zero, zero), dim=-1)))
                h = h + delta[:, None]
        else:
            h = local + self.update(torch.cat((local, context, message), dim=-1))
        core = batch.core_mask[batch.tissue_mask]
        keep = torch.as_tensor(core, device=ref.device)
        ids = torch.as_tensor(batch.parent_index_grid[batch.core_mask], device=ref.device)
        return OpticalField(h[keep], xy[keep], areas[keep], ids)

    forward = encode


def _overlap(stencil, ref):
    if hasattr(stencil, "tocoo"):
        coo = stencil.tocoo()
        indices = torch.stack((torch.as_tensor(coo.row), torch.as_tensor(coo.col)))
        stencil = torch.sparse_coo_tensor(indices, coo.data, coo.shape)
    stencil = torch.as_tensor(stencil, device=ref.device, dtype=torch.float64)
    return stencil if stencil.layout == torch.strided else stencil.to_sparse_coo().coalesce()


def _entries(stencil, ref, *, shape=None):
    stencil = _overlap(stencil, ref).to_sparse_coo().coalesce()
    if shape is not None and stencil.shape != shape:
        raise ValueError(f"Expected an overlap stencil of shape {shape}")
    values = stencil.values()
    if not (torch.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Overlap fractions must be finite and between zero and one")
    active = values > 0
    return stencil.indices()[:, active], values[active].log()


def _log_integral(log_terms, row, n_rows):
    index = row[:, None].expand_as(log_terms)
    peak = log_terms.new_full((n_rows, log_terms.size(1)), -torch.inf)
    peak.scatter_reduce_(0, index, log_terms.detach(), reduce="amax")
    total = torch.zeros_like(peak).scatter_add(0, index, (log_terms - peak[row]).exp())
    return peak, torch.where(total > 0, total, 1.).log()


class ConservativeSpatialField(nn.Module):
    """Shared optical budget plus gene contrast, with exact overlap stencils.

    Stencils contain fractions of canonical cell area. Use `ApertureIntegrator`
    for physical geometry and exact polygon or disk intersections.
    """

    def __init__(self, optical_dim):
        super().__init__()
        self.budget_head = nn.Linear(optical_dim, 1)
        self.register_buffer("_budget_frozen", torch.tensor(False))
        self.register_load_state_dict_post_hook(self._restore_budget)

    def _restore_budget(self, module, incompatible_keys):
        self.budget_head.requires_grad_(not bool(self._budget_frozen))

    def freeze_budget(self):
        self._budget_frozen.fill_(True)
        self.budget_head.requires_grad_(False).zero_grad(set_to_none=True)

    def budget(self, h_a):
        budget = self.budget_head(h_a).squeeze(-1).double()
        return budget if self.budget_head.weight.requires_grad else budget.detach()

    @staticmethod
    def log_cell_mass(areas, budget, contrast):
        area, budget, contrast = areas.double(), budget.double(), contrast.double()
        if area.shape != budget.shape or contrast.shape[:-1] != area.shape:
            raise ValueError("Expected matched cell areas, shared budgets, and [..., cell, gene] contrasts")
        if not (torch.isfinite(area) & (area > 0)).all():
            raise ValueError("Canonical cells must have positive finite area")
        return (area.log() + budget)[..., None] + contrast

    @classmethod
    def cell_mass(cls, areas, budget, contrast):
        return cls.log_cell_mass(areas, budget, contrast).exp()

    @staticmethod
    def integrate(mass, overlap):
        """Apply [aperture, cell] overlap fractions to [cell, gene] masses."""
        mass = mass.double()
        stencil = _overlap(overlap, mass)
        if stencil.layout == torch.strided:
            return stencil @ mass
        return ApertureIntegrator.apply(stencil, mass)

    @staticmethod
    def project(log_mass, parent_mass, parent_overlap, intersection_overlap):
        """KL-optimal projection with actual triple intersections as fractions.

        Shapes are [cell, gene], [parent, gene], [parent, cell], and
        [aperture * parent, cell] (or [aperture, parent, cell]). Flattened
        sparse row `q * n_parents + r` represents aperture q intersect parent r.
        A canonical cell can contribute to multiple parents and apertures.
        """
        log_mass = log_mass.double()
        parent_mass = torch.as_tensor(parent_mass, device=log_mass.device, dtype=torch.float64)
        parents, genes = parent_mass.shape
        if (parents == 0 or log_mass.ndim != 2 or log_mass.size(1) != genes
                or not torch.isfinite(log_mass).all()
                or not (torch.isfinite(parent_mass) & (parent_mass >= 0)).all()):
            raise ValueError("Expected finite log cell mass and nonnegative parent mass with matching genes")
        cells = len(log_mass)
        (r, a), fraction = _entries(parent_overlap, log_mass, shape=(parents, cells))
        peak, log_total = _log_integral(log_mass[a] + fraction[:, None], r, parents)
        if ((parent_mass > 0) & ~torch.isfinite(peak)).any():
            raise ValueError("Positive parent mass requires nonempty geometric support")
        joint = _overlap(intersection_overlap, log_mass)
        if joint.ndim == 3:
            if joint.shape[1:] != (parents, cells):
                raise ValueError("Joint overlap must use the same parent and cell axes")
            joint = joint.flatten(0, 1) if joint.layout == torch.strided else torch.sparse_coo_tensor(
                torch.stack((joint.indices()[0] * parents + joint.indices()[1], joint.indices()[2])),
                joint.values(), (joint.size(0) * parents, cells))
        if joint.ndim != 2 or joint.size(0) % parents or joint.size(1) != cells:
            raise ValueError("Joint overlap rows must encode aperture × parent")
        (qr, a), fraction = _entries(joint, log_mass)
        q, r = qr // parents, qr % parents
        if not torch.isfinite(peak[r]).all():
            raise ValueError("Joint overlap refers to a parent without geometric support")
        log_share = (log_mass[a] - peak[r]) + fraction[:, None] - log_total[r]
        # Split the exponent so a tiny share times a large mass can stay representable.
        half_share = (.5 * log_share).exp()
        allocation = (parent_mass[r] * half_share) * half_share
        return log_mass.new_zeros((joint.size(0) // parents, genes)).index_add(0, q, allocation)

    @classmethod
    def project_nested(cls, log_mass, root_mass, root_overlap, levels):
        """Return masses at successive disjoint partitions using adjacent intersections.

        Each level is `(overlap, intersection_with_previous_level)`. Intermediate
        partitions must refine the preceding one. The final apertures can cross
        intermediate boundaries. The same log field is used at every level.
        """
        mass, overlap = root_mass, root_overlap
        output = []
        for child_overlap, child_parent_overlap in levels:
            mass = cls.project(log_mass, mass, overlap, child_parent_overlap)
            output.append(mass)
            overlap = child_overlap
        return tuple(output)

    def forward(self, h_a, areas, contrast, overlap, *, parent_mass=None,
                parent_overlap=None, intersection_overlap=None):
        log_mass = self.log_cell_mass(areas, self.budget(h_a), contrast).flatten(0, -2)
        if parent_mass is None:
            return self.integrate(log_mass.exp(), overlap)
        return self.project(log_mass, parent_mass, parent_overlap, intersection_overlap)

    def anchor_budget_loss(self, h_a, areas, counts, overlap, *, capture=1., donor_ids=None):
        """Stage 1. Counts are source anchor totals in [..., sibling aperture] blocks."""
        counts = torch.as_tensor(counts, device=h_a.device)
        budget = self.budget(h_a)
        log_mass = self.log_cell_mass(areas, budget, torch.zeros_like(budget)[..., None]).reshape(-1, 1)
        (row, cell), fraction = _entries(overlap, log_mass, shape=(counts.numel(), len(log_mass)))
        peak, total = _log_integral(log_mass[cell] + fraction[:, None], row, counts.numel())
        log_q = (peak + total).reshape(counts.shape)
        shift = log_q.detach().amax(-1, keepdim=True)
        means = (log_q - torch.where(torch.isfinite(shift), shift, 0.)).exp()
        scores = UnifiedObservationLoss.multinomial(counts, means, capture=capture)
        valid = counts.sum(-1) > 0
        if donor_ids is not None:
            return UnifiedObservationLoss.donor_mean(scores, donor_ids, valid)
        return scores.sum() / valid.sum().clamp_min(1)


class PixNetStyleDenseHead(nn.Module):
    """Matched optical backbone with a direct dense mass-density readout."""

    def __init__(self, backbone: NativeTokenPyramid, n_genes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.out_dim, n_genes)

    def forward(self, batch, overlap, *, xy_um=None, areas=None):
        field = self.backbone.encode(batch, xy_um=xy_um, areas=areas)
        density = F.softplus(self.head(field.h_a).double())
        mass = (density * field.areas[..., None]).flatten(0, 1)
        return ConservativeSpatialField.integrate(mass, overlap)


@dataclass(frozen=True)
class CoarseObservableAudit:
    U: Tensor
    jacobian: Tensor
    singular_values: Tensor
    observable_rank: int

    @property
    def nullity(self):
        return self.jacobian.size(1) - self.observable_rank


@torch.no_grad()
def compute_coarse_observable_subspace(A_obs, p_unit, Phi, rank=None, *, rtol=1e-12):
    """SVD of A(diag(p)-ppᵀ)Phi without constructing a cell-by-cell matrix."""
    phi = torch.as_tensor(Phi, dtype=torch.float64)
    p = torch.as_tensor(p_unit, dtype=torch.float64, device=phi.device)
    if (phi.ndim != 2 or p.shape != phi.shape[:1] or not (torch.isfinite(p) & (p >= 0)).all()
            or not torch.isclose(p.sum(), p.new_tensor(1.), rtol=1e-6, atol=0)):
        raise ValueError("Expected a normalized cell-mass vector and a [cell, coefficient] basis")
    p = p / p.sum()
    weighted = p[:, None] * phi
    centered = weighted - p[:, None] * weighted.sum(0)
    jacobian = ConservativeSpatialField.integrate(centered, A_obs)
    _, singular, vh = torch.linalg.svd(jacobian, full_matrices=False)
    envelope = ConservativeSpatialField.integrate(weighted.abs() + p[:, None] * weighted.sum(0).abs(), A_obs)
    floor = rtol * torch.linalg.vector_norm(envelope)
    observable = int((singular > floor).sum())
    keep = observable if rank is None else min(index(rank), observable)
    if keep < 0:
        raise ValueError("Rank cap must be nonnegative")
    return CoarseObservableAudit(vh[:keep].mT.contiguous(), jacobian, singular, observable)
