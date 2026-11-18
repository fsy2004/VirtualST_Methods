"""Sparse physical measurement operator for molecular program fields.

Transfer: detector system matrices separate geometry from latent image values.
ASTRA's sparse projector visits only each detector row's nonzero pixel weights;
its strip projector uses pixel/footprint intersection areas. Here the weights
are captured AREA FRACTIONS, appropriate to per-pixel molecule amounts rather
than CT attenuation line integrals. This is a fresh PyTorch implementation:
https://astra-toolbox.com/docs/geom2d.html#sparse-matrix
https://astra-toolbox.com/docs/proj2d.html#strip
https://github.com/astra-toolbox/astra-toolbox/blob/master/include/astra/SparseMatrixProjector2D.inl

For memberships A[S,N], program amounts M[P,N], and saved-panel composition
W[P,G], expected counts are efficiency * (A @ M.T) @ W. Associativity avoids
an N*G gene map or S*N dense footprint matrix. A transpose is the matching
backprojector: native measurement residuals can propagate through the SAME
physical footprints to the molecular model. No CT reconstruction is asserted.

Overlapping queries are separate marginal expectations. Summing their rows
counts overlap multiple times. An additive merge is a geometric union only for
disjoint footprints (including disjoint subpixel areas supplied as fractions).
Fractional masks alone do not identify arbitrary overlapping subpixel unions.
Gene selection slices the saved normalized W without renormalizing its columns.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


class CaptureEdgeVariation:
    """Sparse signed change of capture weight across each transport edge."""

    def __init__(self, capture, template: Tensor, pixels: int):
        if isinstance(capture, Tensor):
            flat = capture.flatten(1).to(template)
            spots, positions = flat.nonzero(as_tuple=True)
            fractions = flat[spots,positions]
            self.spots = flat.shape[0]
        else:
            self.spots = capture.num_spots
            positions = capture.pixel_index.to(template.device)
            spots = capture.spot_index.to(template.device)
            fractions = capture.fractions.to(template)
        # Multiple subpixel pieces belonging to one footprint and pixel add.
        keys, reverse = (positions*self.spots+spots).unique(sorted=True,return_inverse=True)
        self.weights = fractions.new_zeros(len(keys)).index_add(0,reverse,fractions)
        if self.spots:
            self.spot_id = keys % self.spots
            positions = keys // self.spots
        else:
            self.spot_id = positions = keys
        self.offset = torch.cat((positions.new_zeros(1),positions.bincount(minlength=pixels).cumsum(0)))

    def _members(self, pixels):
        starts = self.offset[pixels]
        lengths = self.offset[pixels+1]-starts
        edges = torch.arange(len(pixels),device=pixels.device).repeat_interleave(lengths)
        within = torch.arange(len(edges),device=pixels.device) - (lengths.cumsum(0)-lengths)[edges]
        member = starts[edges]+within
        return edges*self.spots+self.spot_id[member], self.weights[member]

    def project(self, origin, target, channel, channels, change, error_candidate, error_mean):
        """Return point/lower/upper [3,S,channels] before nonnegative gene decoding."""
        out = change.new_zeros(3,self.spots*channels)
        if not self.spots:
            return out.reshape(3,0,channels)
        for start in range(0,len(origin),8192):
            block = slice(start,start+8192)
            sources,source_weights = self._members(origin[block])
            destinations,target_weights = self._members(target[block])
            keys,index = torch.cat((sources,destinations)).unique(return_inverse=True)
            weight = change.new_zeros(len(keys)).index_add(0,index,torch.cat((-source_weights,target_weights)))
            edge = keys // self.spots + start
            point = weight*change[edge]
            gain = weight.clamp_min(0)
            loss = (-weight).clamp_min(0)
            lower = point-gain*error_mean[edge]-loss*error_candidate[edge]
            upper = point+gain*error_candidate[edge]+loss*error_mean[edge]
            out = out.index_add(1,(keys%self.spots)*channels+channel[edge],torch.stack((point,lower,upper)))
        return out.reshape(3,self.spots,channels)


@dataclass(frozen=True)
class PhysicalGrid:
    """Isotropic pixels; origin is the upper-left pixel's outer x,y corner (um).

    Pixel (row, col) occupies [x0+col*s, x0+(col+1)*s] in x and the analogous
    interval in y. Array y increases with physical y in this registered frame.
    """
    height: int
    width: int
    pixel_size_um: float
    origin_xy_um: tuple[float, float] = (0., 0.)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def pixel_area_um2(self) -> float:
        return self.pixel_size_um ** 2


@dataclass
class CaptureProjector:
    """Sparse capture geometry, independent of H features and training counts.

    Indices are row-major pixel IDs in [0,H*W) and spot IDs in [0,num_spots).
    Fractions are nonnegative captured pixel-area fractions. Repeated (spot,
    pixel) entries add, allowing disjoint subpixel pieces; their per-pair total
    must be <=1 for ordinary capture footprints. No row/area normalization occurs.
    Empty rows retain their declared spot IDs and produce zero expectations.
    """
    grid: PhysicalGrid
    spot_index: Tensor
    pixel_index: Tensor
    fractions: Tensor
    num_spots: int

    @classmethod
    def from_memberships(cls, grid: PhysicalGrid, spot_index, pixel_index,
                         fraction, num_spots: int) -> CaptureProjector:
        fraction = torch.as_tensor(fraction)
        if not fraction.is_floating_point():
            fraction = fraction.to(torch.get_default_dtype())
        spot = torch.as_tensor(spot_index, dtype=torch.long, device=fraction.device)
        pixel = torch.as_tensor(pixel_index, dtype=torch.long, device=fraction.device)
        return cls(grid, spot.reshape(-1), pixel.reshape(-1),
                   fraction.reshape(-1), num_spots)

    @classmethod
    def from_dense_masks(cls, grid: PhysicalGrid, masks: Tensor) -> CaptureProjector:
        """Compatibility conversion from [S,H,W]; thereafter geometry is sparse."""
        flat = masks.reshape(masks.shape[0], grid.height * grid.width)
        spot, pixel = flat.nonzero(as_tuple=True)
        return cls.from_memberships(grid, spot, pixel, flat[spot, pixel], masks.shape[0])

    @classmethod
    def from_bin_map(cls, grid: PhysicalGrid, bin_map: Tensor,
                     num_spots: int | None = None, fraction: Tensor | None = None,
                     *, include_outside: bool = False) -> CaptureProjector:
        """One acquired bin per pixel; -1 means outside acquired bins.

        Optional fraction[H,W] gives the part assigned to that pixel's bin.
        include_outside appends one row at num_spots for every unassigned
        pixel AND the unassigned remainder of partially captured pixels. Thus
        summing all rows then gives the full program mass exactly. Outside is
        bookkeeping, not a newly observed training bin. IDs may include empty bins.
        """
        bins = bin_map.flatten().long()
        assigned = bins >= 0
        if num_spots is None:
            num_spots = int(bins[assigned].max().item()) + 1 if bool(assigned.any()) else 0
        weights = (torch.ones_like(bins, dtype=torch.get_default_dtype())
                   if fraction is None else fraction.flatten())
        pixel = torch.arange(bins.numel(), device=bins.device)
        spot, selected, values = bins[assigned], pixel[assigned], weights[assigned]
        if include_outside:
            remainder = 1 - torch.where(assigned, weights, torch.zeros_like(weights))
            outside = remainder != 0
            spot = torch.cat((spot, torch.full_like(pixel[outside], num_spots)))
            selected = torch.cat((selected, pixel[outside]))
            values = torch.cat((values, remainder[outside]))
            num_spots += 1
        return cls.from_memberships(grid, spot, selected, values, num_spots)

    @classmethod
    def from_boxes_um(cls, grid: PhysicalGrid, boxes: Tensor) -> CaptureProjector:
        """Exact axis-aligned rectangular detector footprints [S,4] in um.

        Rows are (xmin,ymin,xmax,ymax), including partial exterior boxes. Enumerate
        only intersected grid cells; clipped exterior area contributes no mass.
        Fraction = pixel/rectangle intersection area / pixel area. Integer support
        changes are discrete; values retain piecewise gradients in box boundaries.
        """
        boxes = torch.as_tensor(boxes)
        if not boxes.is_floating_point():
            boxes = boxes.to(torch.get_default_dtype())
        sx, sy = grid.origin_xy_um
        spacing = grid.pixel_size_um
        spots, pixels, weights = [], [], []
        for i, box in enumerate(boxes):
            left = max(0, math.floor(float((box[0].detach() - sx) / spacing)))
            right = min(grid.width, math.ceil(float((box[2].detach() - sx) / spacing)))
            top = max(0, math.floor(float((box[1].detach() - sy) / spacing)))
            bottom = min(grid.height, math.ceil(float((box[3].detach() - sy) / spacing)))
            if right <= left or bottom <= top:
                continue
            y, x = torch.meshgrid(torch.arange(top, bottom, device=boxes.device),
                                  torch.arange(left, right, device=boxes.device), indexing="ij")
            xlo = sx + x.to(boxes.dtype) * spacing
            ylo = sy + y.to(boxes.dtype) * spacing
            wx = (torch.minimum(box[2], xlo + spacing)
                  - torch.maximum(box[0], xlo)).clamp_min(0)
            wy = (torch.minimum(box[3], ylo + spacing)
                  - torch.maximum(box[1], ylo)).clamp_min(0)
            pixels.append((y * grid.width + x).flatten())
            spots.append(torch.full_like(pixels[-1], i))
            weights.append((wx * wy / grid.pixel_area_um2).flatten())
        if not weights:
            return cls.from_memberships(grid, [], [], boxes.new_empty(0), len(boxes))
        return cls.from_memberships(grid, torch.cat(spots), torch.cat(pixels),
                                    torch.cat(weights), len(boxes))

    def to(self, *, device=None, dtype=None) -> CaptureProjector:
        return CaptureProjector(self.grid, self.spot_index.to(device=device),
                                self.pixel_index.to(device=device),
                                self.fractions.to(device=device, dtype=dtype), self.num_spots)

    def _matrix(self, like: Tensor) -> Tensor:
        indices = torch.stack((self.spot_index, self.pixel_index)).to(like.device)
        values = self.fractions.to(device=like.device, dtype=like.dtype)
        return torch.sparse_coo_tensor(indices, values,
                                      (self.num_spots, self.grid.height*self.grid.width),
                                      device=like.device, dtype=like.dtype).coalesce()

    def project(self, program_field: Tensor) -> Tensor:
        """[P,H,W] amounts -> [S,P] amounts, O(nonzero memberships * P)."""
        programs = program_field.shape[0]
        return torch.sparse.mm(self._matrix(program_field),
                               program_field.reshape(programs, -1).T)

    def project_density(self, program_density: Tensor) -> Tensor:
        """[P,H,W] amount/um^2 -> integrated amount, applying pixel area ONCE."""
        return self.project(program_density) * self.grid.pixel_area_um2

    def adjoint(self, spot_values: Tensor) -> Tensor:
        """[S,P] -> [P,H,W] exact transpose; no heuristic backprojection weights."""
        flat = torch.sparse.mm(self._matrix(spot_values).transpose(0, 1), spot_values)
        return flat.T.reshape(spot_values.shape[1], *self.grid.shape)

    def counts(self, program_field: Tensor, composition: Tensor, gene_indices=None,
               efficiency: float | Tensor = 1.) -> Tensor:
        """Native marginal counts; composition already normalized over saved panel.

        Selection/reordering (including repeated gene IDs) is an exact projection
        of that panel; it never changes the program field or panel denominator.
        Efficiency is an externally calibrated scalar, never inferred from targets.
        """
        return efficiency * (self.project(program_field)
                             @ select_composition(composition, gene_indices))

    def coverage(self) -> Tensor:
        """Sum of memberships per pixel; overlaps may exceed 1 (not union area)."""
        return self.fractions.new_zeros(self.grid.height*self.grid.width).scatter_add(
            0, self.pixel_index, self.fractions).reshape(self.grid.shape)

    def aggregate_rows(self, row_to_group, num_groups: int) -> CaptureProjector:
        """Exact additive coarse-bin readout, sharing this physical grid.

        A mapping value -1 omits a row. If constituent footprints partition a
        coarse region, coarse counts equal their sum: no resampling or intensity
        averaging intervenes. For overlapping constituents this operation adds
        multiplicities, and must not be interpreted as a geometric union.
        """
        mapping = torch.as_tensor(row_to_group, dtype=torch.long, device=self.spot_index.device)
        group = mapping[self.spot_index]
        keep = group >= 0
        return CaptureProjector.from_memberships(self.grid, group[keep],
                                                  self.pixel_index[keep],
                                                  self.fractions[keep], num_groups)


def select_composition(composition: Tensor, gene_indices=None) -> Tensor:
    if gene_indices is None:
        return composition
    indices = torch.as_tensor(gene_indices, dtype=torch.long, device=composition.device)
    return composition.index_select(1, indices)


def gene_field(program_field: Tensor, composition: Tensor, gene_indices=None) -> Tensor:
    """Explicit dense-map request only: [P,H,W] -> [H,W,G_selected]."""
    return torch.einsum("phw,pg->hwg", program_field,
                        select_composition(composition, gene_indices))
