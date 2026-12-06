"""Physical H&E readout, source observation scores, and registration profiling.

Assumptions & Choices
---------------------
| Input | Convention |
| --- | --- |
| Geometry | Fixed H&E coordinates in micrometers, disjoint tissue-clipped source cells. |
| Mass | One reference-assay amount per cell and gene. Disk boundaries are analytic. |
| Records | Caller supplies a disjoint source block and its acquisition-supported likelihood. |
| Calibration | FP64 score. Unit exposure/efficiency and zero background unless specified. NB uses inverse dispersion. |
| Odds | Informative tables require positive predictions. Degenerate blocks have zero NLL and gradient. |
| Budget supervision | Same-support 2×2 odds eliminate shared child prices. Supply a fine multinomial or calibrated term for learned budgets. |
| Profiling | FP64, relative pseudoinverse cutoff 1e-12, zero ridge unless specified. |
| Source support | Equal donor Gram weighting, explicit information floor, two donors by default. |
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import shapely
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree
import torch
from torch import nn

from ..models.copir_apertures import _lines, disk


@dataclass(frozen=True)
class _DiskFootprint:
    center: np.ndarray
    radius: float
    bounds: np.ndarray
    tissue: object


def _disk_polygon_area(region, center, radius):
    """Sum oriented triangle/sector areas over a polygon, including its holes."""
    start, end = (_lines(region) - center).transpose(1, 0, 2)
    edge = end - start
    length = np.linalg.norm(edge, axis=1)
    unit = edge / np.where(length > 0, length, 1)[:, None]
    projection = -(unit * start).sum(axis=1)
    distance = np.abs(unit[:, 0] * start[:, 1] - unit[:, 1] * start[:, 0])
    half_chord = np.sqrt(np.maximum(radius - distance, 0) * (radius + distance))
    lo = np.clip(projection - half_chord, 0, length)
    hi = np.clip(projection + half_chord, 0, length)
    vertices = np.stack((start, start + lo[:, None] * unit, start + hi[:, None] * unit, end), axis=1)
    left, right = vertices[:, :-1], vertices[:, 1:]
    cross = left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]
    swept = radius**2 * np.arctan2(cross, (left * right).sum(axis=-1))
    swept[:, 1] = cross[:, 1]
    return 0.5 * swept.sum()


class ApertureIntegrator:
    """Build a sparse [aperture, cell] stencil and apply it to [cell, gene] mass.

    Cells and polygonal queries are Shapely geometries or exterior vertex arrays.
    Use ``disk`` for circles and ``square`` for rotated square footprints. Areas
    and sparse weights are FP64. Cast weights only when applying to training mass.
    Geometry is fixed; gradients propagate to mass. Reuse ``weights`` across steps.
    """

    def __init__(self, cells, *, tissue=None):
        cells = np.asarray([self.polygon(cell) for cell in cells], dtype=object)
        self.cells = cells if tissue is None else shapely.intersection(cells, tissue)
        self.areas = shapely.area(self.cells)
        self._tree = STRtree(self.cells)

    @staticmethod
    def polygon(exterior, holes=()):
        region = exterior if isinstance(exterior, shapely.Geometry) else Polygon(exterior, holes)
        if region.geom_type not in ("Polygon", "MultiPolygon") or not region.is_valid:
            raise ValueError("Expected a valid polygon or multipolygon")
        return region

    @staticmethod
    def disk(center, diameter=55.0, *, tissue=None):
        aperture = disk(center, diameter)
        center, radius, _, _ = aperture.arcs[0]
        return _DiskFootprint(center, radius, aperture.bounds, tissue)

    @staticmethod
    def square(center, width, *, angle=0.0):
        """A square rotated by angle radians about its physical center."""
        x, y = center
        if not np.isfinite([x, y, width, angle]).all() or width <= 0:
            raise ValueError("Expected finite center, rotation, and positive width")
        half = width / 2
        return rotate(box(x - half, y - half, x + half, y + half), angle, use_radians=True)

    def weights(self, apertures, *, device=None):
        """FP64 COO coefficients |aperture ∩ tissue cell| / |tissue cell|."""
        apertures = tuple(apertures)
        rows, cols, values = [], [], []
        for row, aperture in enumerate(apertures):
            circular = isinstance(aperture, _DiskFootprint)
            query = box(*aperture.bounds.ravel()) if circular else self.polygon(aperture)
            ids = self._tree.query(query)
            ids = ids[self.areas[ids] > 0]
            cells = self.cells[ids]
            if circular:
                if aperture.tissue is not None:
                    cells = shapely.intersection(cells, aperture.tissue)
                inside = shapely.distance(cells, Point(aperture.center)) < aperture.radius
                ids = ids[inside]
                areas = np.asarray([_disk_polygon_area(cell, aperture.center, aperture.radius)
                                    for cell in cells[inside]])
            else:
                areas = shapely.area(shapely.intersection(cells, query))
            fraction = np.clip(areas / self.areas[ids], 0, 1)
            keep = fraction > 0
            cols.extend(ids[keep])
            rows.extend([row] * int(keep.sum()))
            values.extend(fraction[keep])
        indices = torch.tensor([rows, cols], dtype=torch.long, device=device)
        values = torch.tensor(values, dtype=torch.float64, device=device)
        return torch.sparse_coo_tensor(indices, values, (len(apertures), len(self.cells))).coalesce()

    @staticmethod
    def apply(weights, mass):
        """Apply a stencil, including supplied exact normalized-kernel fractions."""
        dtype = torch.float64 if mass.dtype == torch.float64 else torch.float32
        return torch.sparse.mm(weights.to(device=mass.device, dtype=dtype), mass.to(dtype))

    def integrate(self, apertures, mass):
        weights = self.weights(apertures, device=mass.device)
        return weights, self.apply(weights, mass)

    __call__ = integrate


class ConditionalOdds(NamedTuple):
    nll: torch.Tensor
    valid: torch.Tensor
    score_gradient: torch.Tensor  # d log p / d delta = k - E[k]


def _as_tensors(reference, *values):
    return tuple(torch.as_tensor(v, dtype=reference.dtype, device=reference.device) for v in values)


class UnifiedObservationLoss(nn.Module):
    """Score batched source blocks, then reduce mixed block scores by donor.

    Calibrated blocks end in [support, gene], odds blocks in [2, 2], and
    multinomial blocks in [child] for one gene. Exposure arrays end in [support].
    Call ``loss(counts, prediction)`` for calibrated blocks and ``donor_mean``
    for mixed scores. Pass ``ConditionalOdds.valid`` only for an informative-only
    donor objective. Include every block when using predetermined block weights.
    """

    @staticmethod
    def calibrated(counts, integrated, *, exposure=1., efficiency=1., background=0., dispersion=None):
        """Poisson or NB2 NLL with efficiencies scalar, [G] or [..., 1, G]."""
        integrated = integrated.double()
        y, d, q, b = _as_tensors(integrated, counts, exposure, efficiency, background)
        if integrated.ndim < 2 or y.shape != integrated.shape:
            raise ValueError("Counts must match the explicit [..., support, gene] prediction shape")
        if (q.ndim >= 1 and q.shape[-1] not in (1, integrated.size(-1))
                or q.ndim > 1 and (q.ndim > integrated.ndim or q.shape[-2] != 1)):
            raise ValueError("Use a scalar, [G] or explicit [..., 1, G] gene efficiencies")
        if not all((torch.isfinite(x) & (x >= 0)).all() for x in (y, integrated, d, q, b)):
            raise ValueError("Counts, predicted mass and calibration must be finite and nonnegative")
        d = torch.broadcast_to(d, integrated.shape[:-1])
        q, b = (torch.broadcast_to(x, integrated.shape) for x in (q, b))
        mu = d[..., None] * q * integrated + b
        if not torch.isfinite(mu).all() or ((y > 0) & (mu == 0)).any():
            raise ValueError("Calibrated observations require finite means and positive support for positive counts")
        log_mu = torch.where(y == 0, 1., mu).log()
        nll = torch.lgamma(y + 1) - y * log_mu
        if dispersion is None:
            nll = nll + mu
        else:
            (size,) = _as_tensors(integrated, dispersion)
            size = torch.broadcast_to(size, integrated.shape)
            if not (torch.isfinite(size) & (size > 0)).all():
                raise ValueError("NB2 inverse dispersion must be finite and positive")
            nll = nll + (size + y) * torch.log1p(mu / size) + y * size.log()
            nll = nll + torch.lgamma(size) - torch.lgamma(size + y)
        return nll.sum(dim=(-2, -1))

    @staticmethod
    def conditional_odds(counts, integrated=None, *, log_odds=None, supervise_budgets=False):
        """Equation (1), with ragged, exact fixed-margin support in FP64.

        Supply positive integrated means or log odds directly. A zero count is
        legal in any cell. Degenerate tables yield zero score and gradient.
        Shared row prices cancel algebraically for same-support sibling pairs.
        Use an independent multinomial or calibrated score to supervise tau.
        """
        if supervise_budgets:
            raise ValueError("2×2 conditional odds cannot supervise shared child budgets; use multinomial or calibrated NLL")
        if (integrated is None) == (log_odds is None):
            raise ValueError("Supply exactly one of integrated or log_odds")
        reference = integrated if log_odds is None else log_odds
        tables = torch.as_tensor(counts, device=reference.device)
        if tables.shape[-2:] != (2, 2) or not torch.all((tables >= 0) & (tables == tables.long())):
            raise ValueError("Expected nonnegative integer 2-by-2 tables")
        tables = tables.long()
        n_left, n_right = tables.sum(dim=-1).unbind(dim=-1)
        k, other = tables[..., 0, 0], tables[..., 1, 0]
        gene_total = k + other
        lower = (gene_total - n_right).clamp_min(0)
        upper = torch.minimum(n_left, gene_total)
        valid = lower < upper
        if log_odds is None:
            if integrated.shape[-2:] != (2, 2):
                raise ValueError("Integrated odds predictions must end in [2, 2]")
            integrated = torch.broadcast_to(integrated, tables.shape)
            means = torch.where(valid[..., None, None], integrated.double(), 1.)
            if not (torch.isfinite(means) & (means > 0)).all():
                raise ValueError("Informative odds blocks require finite, strictly positive integrated means")
            log_means = means.log()
            log_odds = (log_means[..., 0, 0] - log_means[..., 0, 1]
                        - (log_means[..., 1, 0] - log_means[..., 1, 1]))
        delta = torch.where(valid, torch.broadcast_to(log_odds.double(), valid.shape), 0.)
        if not torch.isfinite(delta).all():
            raise ValueError("Informative odds blocks require finite log odds")
        lower, upper, k, other, n_left, n_right = (
            value[valid] for value in (lower, upper, k, other, n_left, n_right)
        )
        sizes = upper - lower + 1
        offsets = sizes.cumsum(0) - sizes
        block_ids = torch.arange(sizes.numel(), device=sizes.device).repeat_interleave(sizes)
        shift = torch.arange(block_ids.numel(), device=sizes.device) - offsets[block_ids]
        shift = shift + (lower - k)[block_ids]
        observed = torch.stack((k, n_left - k, other, n_right - other), dim=-1)
        direction = tables.new_tensor([1, -1, -1, 1])
        candidates = observed[block_ids] + shift[:, None] * direction
        combinatorial = (torch.lgamma(observed[block_ids].double() + 1)
                         - torch.lgamma(candidates.double() + 1)).sum(-1)
        log_weight = combinatorial + delta[valid][block_ids] * shift
        zeros = log_weight.new_zeros(sizes.numel())
        # Each block includes its observed table, whose centered log weight is zero.
        peak = zeros.scatter_reduce(0, block_ids, log_weight.detach(), reduce="amax")
        weight = (log_weight - peak[block_ids]).exp()
        total = zeros.scatter_add(0, block_ids, weight)
        nll = (delta * 0).masked_scatter(valid, peak + total.log())
        score = -zeros.scatter_add(0, block_ids, weight * shift) / total
        return ConditionalOdds(nll, valid, torch.zeros_like(delta).masked_scatter(valid, score))

    @staticmethod
    def multinomial(counts, integrated, *, capture=1.):
        """Exact child allocation NLL given the observed same-gene parent total."""
        integrated = integrated.double()
        y, capture = _as_tensors(integrated, counts, capture)
        if integrated.ndim == 0 or y.shape != integrated.shape:
            raise ValueError("Counts must match the [..., child] prediction shape")
        if not all((torch.isfinite(x) & (x >= 0)).all() for x in (y, integrated, capture)):
            raise ValueError("Counts, predicted mass and capture must be finite and nonnegative")
        parent = y.sum(-1)
        weighted = integrated * torch.broadcast_to(capture, integrated.shape)
        if not torch.isfinite(weighted).all() or ((y > 0) & (weighted == 0)).any():
            raise ValueError("Multinomial observations require finite mass and positive support for positive counts")
        normalizer = torch.where(parent > 0, weighted.sum(-1), 1.)
        log_mass = torch.where(y > 0, weighted, 1.).log()
        return (parent * normalizer.log() - (y * log_mass).sum(-1)
                + torch.lgamma(y + 1).sum(-1) - torch.lgamma(parent + 1))

    @staticmethod
    def donor_mean(block_nll, donor_ids, valid=None):
        """Equal weight per donor represented by at least one valid block."""
        ids = torch.as_tensor(donor_ids, device=block_nll.device).reshape(-1)
        if ids.numel() != block_nll.numel() or (
            ids.numel() and (ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool)
        ):
            raise ValueError("Supply one integer donor ID per pre-scored block")
        scores = block_nll.reshape(-1)
        if valid is not None:
            valid = torch.as_tensor(valid, dtype=torch.bool, device=scores.device).reshape(-1)
            if valid.numel() != scores.numel():
                raise ValueError("Supply one validity flag per pre-scored block")
            ids, scores = ids[valid], scores[valid]
        _, donor, count = ids.unique(return_inverse=True, return_counts=True)
        sums = scores.new_zeros(count.shape).scatter_add(0, donor, scores)
        return (sums / count).sum() / max(count.numel(), 1)

    def forward(self, block_nll, donor_ids, valid=None, **calibration):
        """Score a floating prediction tensor or reduce scores with integer IDs."""
        if isinstance(donor_ids, torch.Tensor) and donor_ids.is_floating_point():
            if valid is not None:
                raise ValueError("Apply validity flags in donor_mean after scoring observations")
            return self.calibrated(block_nll, donor_ids, **calibration)
        if calibration:
            raise ValueError("Calibration requires a floating prediction tensor")
        return self.donor_mean(block_nll, donor_ids, valid)


def profiled_fisher_information(j, J, W, Lambda=None, *, rtol=1e-12, ridge=0., dense_weight=None):
    """FP64 Schur information for response [..., n] and nuisances [..., n, p].

    W is a nonnegative diagonal vector or a PSD matrix. Use dense_weight=False
    for diagonal batches whose final two axes happen to both equal n. Lambda is
    a PSD matrix or a scalar precision. Optional ridge adds to that precision.
    """
    j, J = j.double(), J.double()
    (W,) = _as_tensors(j, W)
    n, p = J.shape[-2:]
    if dense_weight is None:
        dense_weight = W.ndim >= 2 and W.shape[-2:] == (n, n)
    if dense_weight:
        weighted_J = W @ J
        weighted_j = (W @ j.unsqueeze(-1)).squeeze(-1)
    else:
        weighted_J = W.unsqueeze(-1) * J
        weighted_j = W * j
    eye = torch.eye(p, dtype=J.dtype, device=J.device)
    prior = ridge * eye
    if Lambda is not None:
        (Lambda,) = _as_tensors(J, Lambda)
        prior = prior + (Lambda * eye if Lambda.ndim == 0 else Lambda)
    JT = J.transpose(-2, -1)
    gram = JT @ weighted_J + prior
    rhs = JT @ weighted_j.unsqueeze(-1)
    beta = torch.linalg.pinv(gram, rtol=rtol, hermitian=True) @ rhs
    # The weighted residual form is the Schur complement without subtracting
    # nearly equal energies when a proposed contrast is a free translation.
    residual = j.unsqueeze(-1) - J @ beta
    weighted_residual = weighted_j.unsqueeze(-1) - weighted_J @ beta
    value = (residual * weighted_residual).sum(-2) + (beta * (prior @ beta)).sum(-2)
    return value.squeeze(-1).clamp_min(0.)


def donor_supported_subspace(donor_grams, *, min_information, min_donors=2):
    """Filter the equal-source-donor eigenspectrum of profiled design Grams.

    Inputs are source-only [donor, feature, feature] PSD information matrices.
    A direction must exceed the information floor in the pooled spectrum and
    in at least min_donors individual donors. Columns are ordered strongest first.
    """
    grams = donor_grams.double()
    eigenvalues, basis = torch.linalg.eigh(grams.mean(0))
    donor_information = (basis * (grams @ basis)).sum(dim=-2)
    supported = (eigenvalues > min_information) & ((donor_information > min_information).sum(0) >= min_donors)
    return basis[:, supported].flip(-1)
