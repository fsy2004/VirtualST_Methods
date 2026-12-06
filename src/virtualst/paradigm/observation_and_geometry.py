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
| Risk | Optional per-kind units and equal donor means. Odds units include all declared tables. |
| Budget supervision | Same-support 2×2 odds eliminate shared child prices. Supply a fine multinomial or calibrated term for learned budgets. |
| Profiling | FP64, relative singular-value cutoff 1e-12, zero ridge unless specified. |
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


def _centered_log_rising_factorial(size, count):
    """Compute log Gamma(r+y) - log Gamma(r) - y log(r)."""
    large = size >= 1e4
    direct_size = torch.where(large, 1., size)
    direct_count = torch.where(large, 0., count)
    direct = (torch.lgamma(direct_size + direct_count) - torch.lgamma(direct_size)
              - direct_count * direct_size.log())

    # Stirling's series on the large-r branch, after canceling y log(r).
    r = torch.where(large, size, 1e4)
    y = torch.where(large, count, 0.)
    x = y / r
    log1px = torch.log1p(x)
    small = x < 1e-3
    z = torch.where(small, x, 0.)
    log1pmx = torch.where(small, z.square() * (-.5 + z * (1/3 + z * (-.25 + z/5))), log1px - x)
    inv_r, inv_end = r.reciprocal(), (r + y).reciprocal()
    correction = (inv_end - inv_r) / 12 - (inv_end.pow(3) - inv_r.pow(3)) / 360
    stable = r * log1pmx + (y - .5) * log1px + correction
    return torch.where(large, stable, direct)


def _odds_bounds(tables):
    row_a, row_b = tables.sum(-1).unbind(-1)
    col_a = tables[..., 0, 0] + tables[..., 1, 0]
    return (col_a - row_b).clamp_min(0), torch.minimum(row_a, col_a)


def sample_informative_odds_tables(counts_a, counts_b, candidate_gene_pairs=None,
                                   max_tables=64, generator=None):
    """Sample distinct informative gene pairs for two one-dimensional count rows.

    The returned factor multiplies the sampled sum to estimate the declared
    sum. For a declared-table mean, divide this estimate by the original table
    count. An empty informative population returns an empty [0, 2] and zero.
    """
    a = torch.as_tensor(counts_a)
    b = torch.as_tensor(counts_b, device=a.device)
    if a.ndim != 1 or a.shape != b.shape or max_tables < 1:
        raise ValueError("Supply matching count rows and a positive table budget")
    rows = torch.stack((a, b))
    if not ((rows >= 0) & (rows == rows.long())).all():
        raise ValueError("Odds sampling requires nonnegative integer counts")
    rows = rows.long()
    if candidate_gene_pairs is None:
        genes = rows.any(0).nonzero().flatten()
        pairs = genes[torch.triu_indices(genes.numel(), genes.numel(), 1, device=a.device).T]
    else:
        pairs = torch.as_tensor(candidate_gene_pairs, device=a.device)
        if pairs.numel() == 0:
            pairs = pairs.reshape(0, 2).long()
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.is_floating_point()
                or pairs.is_complex() or pairs.dtype == torch.bool
                or ((pairs < 0) | (pairs >= a.numel())).any()
                or (pairs[:, 0] == pairs[:, 1]).any()):
            raise ValueError("Candidate gene pairs must contain two distinct valid indices")
        pairs = pairs.long()
    lower, upper = _odds_bounds(rows[:, pairs].transpose(0, 1))
    pairs = pairs[upper > lower]
    population = pairs.size(0)
    selected = min(population, max_tables)
    if selected < population:
        device = a.device if generator is None else generator.device
        index = torch.randperm(population, device=device, generator=generator)[:selected]
        pairs = pairs[index.to(a.device)]
    return pairs, population / selected if selected else 0.


class UnifiedObservationLoss(nn.Module):
    """Score batched source blocks, then reduce mixed block scores by donor.

    Calibrated blocks end in [support, gene], odds blocks in [2, 2], and
    multinomial blocks in [child] for one gene. Exposure arrays end in [support].
    Call ``loss(counts, prediction)`` for calibrated blocks and ``donor_mean``
    for mixed scores. Pass ``ConditionalOdds.valid`` only for an informative-only
    donor objective. Include every block when using predetermined block weights.
    Set ``unit_normalize=True`` for scalar per-kind risk through ``forward``.
    """

    def __init__(self, unit_normalize: bool = False):
        super().__init__()
        self.unit_normalize = unit_normalize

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
            log_ratio = torch.log1p(mu / size)
            nll = nll + size * log_ratio + y * log_ratio - _centered_log_rising_factorial(size, y)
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
        lower, upper = _odds_bounds(tables)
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

    def forward(self, block_nll, donor_ids, valid=None, *, kind=None, observation_donor_ids=None, **calibration):
        """Score predictions by kind or reduce pre-scored blocks with integer IDs.

        While scoring, ``observation_donor_ids`` assigns one donor to each score
        block. Raw scores retain their legacy shapes when normalization is off.
        """
        if kind is not None or isinstance(donor_ids, torch.Tensor) and donor_ids.is_floating_point():
            if valid is not None:
                raise ValueError("Apply validity flags in donor_mean after scoring observations")
            if kind is None and not self.unit_normalize and observation_donor_ids is None:
                return self.calibrated(block_nll, donor_ids, **calibration)
            kind = "calibrated" if kind is None else kind
            if self.unit_normalize:
                return compute_unit_normalized_loss(
                    block_nll, donor_ids, kind=kind, donor_ids=observation_donor_ids, **calibration,
                )
            scores, _ = _score_observation_units(kind, block_nll, donor_ids, **calibration)
            return scores if observation_donor_ids is None else self.donor_mean(scores, observation_donor_ids)
        if calibration or observation_donor_ids is not None:
            raise ValueError("Calibration requires a floating prediction tensor")
        return self.donor_mean(block_nll, donor_ids, valid)


def _score_observation_units(kind, counts, prediction, **options):
    loss = UnifiedObservationLoss
    if kind == "calibrated":
        scores = loss.calibrated(counts, prediction, **options)
        return scores, torch.full_like(scores, prediction.size(-2) * prediction.size(-1))
    if kind == "multinomial":
        scores = loss.multinomial(counts, prediction, **options)
        active = torch.as_tensor(counts, device=scores.device).sum(-1) > 0
        return scores, active.to(scores)
    if kind == "conditional_odds":
        scores = loss.conditional_odds(counts, prediction, **options).nll
        return scores, torch.ones_like(scores)
    raise ValueError(f"Unknown observation kind: {kind}")


def compute_unit_normalized_loss(counts, prediction=None, *, kind="calibrated", donor_ids=None, **options):
    """Compute one scalar risk per likelihood kind, with optional donor macro averaging.

    Donor IDs align with the raw score shape: one per calibrated block,
    parent-gene allocation, or declared odds table. Donors with zero units are
    excluded. A single composite risk can sum the resulting per-kind scalars.
    """
    scores, units = _score_observation_units(kind, counts, prediction, **options)
    if donor_ids is None:
        return scores.sum() / units.sum().clamp_min(1)
    ids = torch.as_tensor(donor_ids, device=scores.device).reshape(-1)
    if ids.numel() != scores.numel() or (
        ids.numel() and (ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool)
    ):
        raise ValueError("Supply one integer donor ID per observation block")
    unique, donor = ids.unique(return_inverse=True)
    zero = scores.new_zeros((unique.numel(),))
    sums = zero.scatter_add(0, donor, scores.reshape(-1))
    totals = zero.scatter_add(0, donor, units.reshape(-1))
    return (sums / totals.clamp_min(1)).sum() / (totals > 0).sum().clamp_min(1)


def inverse_rms_loss_weights(gradient_norms, *, eps=1e-12):
    """Return frozen inverse RMS weights from calibration steps on axis zero."""
    norms = torch.as_tensor(gradient_norms).detach().double()
    rms = norms.square().mean(0).sqrt()
    return torch.where(rms > eps, rms.reciprocal(), 0.)


def _psd_sqrt_factor(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return values.clamp_min(0).sqrt().unsqueeze(-1) * vectors.mT


def _whiten_designs(target, nuisance, weights, dense_weight=None):
    if weights is None:
        return target, nuisance
    weights = torch.as_tensor(weights, dtype=target.dtype, device=target.device)
    n = target.size(-2)
    if dense_weight is None:
        dense_weight = weights.ndim >= 2 and weights.shape[-2:] == (n, n)
    if dense_weight:
        root = _psd_sqrt_factor(weights)
        return root @ target, root @ nuisance
    root = weights.sqrt().unsqueeze(-1)
    return root * target, root * nuisance


def _nuisance_projection(target, nuisance, rtol):
    q, singular, vh = torch.linalg.svd(nuisance.detach(), full_matrices=False)
    active = singular > rtol * singular[..., :1]
    coordinates = (q.mT @ target) * active.unsqueeze(-1)
    coefficients = vh.mT @ (coordinates / singular.masked_fill(~active, 1.).unsqueeze(-1))
    return q @ coordinates, coefficients


def residualize_nuisance(design, nuisance, weights=None, *, rtol=1e-12):
    """Residualize in the original units for a fixed nuisance design and metric."""
    target, nuisance = design.double(), nuisance.detach().double()
    if target.ndim == 1:
        target = target[:, None]
    if nuisance.ndim == 1:
        nuisance = nuisance[:, None]
    if isinstance(weights, torch.Tensor):
        weights = weights.detach()
    whitened, weighted_nuisance = _whiten_designs(target, nuisance, weights)
    _, coefficients = _nuisance_projection(whitened, weighted_nuisance, rtol)
    residual = target - nuisance @ coefficients
    if design.ndim == 1:
        residual = residual.squeeze(-1)
    return residual.to(design.dtype) if design.is_floating_point() else residual


def schur_profiled_fisher(J_B, N, W, Lambda=None, *, rtol=1e-12, ridge=0., dense_weight=None):
    """Profile FP64 target Jacobians [..., n, b] against nuisances [..., n, p].

    Project the whitened design onto the complement of the nuisance column
    space. Optional PSD precision enters as additional rows in that design.
    Use ``dense_weight=False`` for ambiguous batched diagonal weights.
    """
    target, nuisance = _whiten_designs(J_B.double(), N.double(), W, dense_weight)
    if Lambda is not None or ridge:
        p = nuisance.size(-1)
        eye = torch.eye(p, dtype=nuisance.dtype, device=nuisance.device)
        prior = ridge * eye
        if Lambda is not None:
            (Lambda,) = _as_tensors(nuisance, Lambda)
            prior = prior + (Lambda * eye if Lambda.ndim == 0 else Lambda)
        prior_root = _psd_sqrt_factor(prior)
        batch = torch.broadcast_shapes(target.shape[:-2], nuisance.shape[:-2], prior_root.shape[:-2])
        target = torch.cat((target.expand(*batch, *target.shape[-2:]),
                            target.new_zeros((*batch, p, target.size(-1)))), dim=-2)
        nuisance = torch.cat((nuisance.expand(*batch, *nuisance.shape[-2:]),
                              prior_root.expand(*batch, p, p)), dim=-2)
    projection, coefficients = _nuisance_projection(target, nuisance, rtol)
    residual = target - projection
    # At fixed rank the profile gradient follows the residual with the fitted
    # nuisance coefficients held fixed. This avoids differentiating the SVD.
    if nuisance.requires_grad:
        residual = residual - (nuisance - nuisance.detach()) @ coefficients.detach()
    return residual.mT @ residual


def profiled_fisher_information(j, J, W, Lambda=None, *, rtol=1e-12, ridge=0., dense_weight=None):
    """Scalar-contrast wrapper for FP64 orthogonal-projection Schur information."""
    information = schur_profiled_fisher(j.unsqueeze(-1), J, W, Lambda, rtol=rtol,
                                       ridge=ridge, dense_weight=dense_weight)
    return information[..., 0, 0]


def joint_subspace_identifiability(info_by_donor, basis_V, min_info=0.1, min_donors=2):
    """Check whether enough donors identify every direction in a proposed span."""
    info, basis = info_by_donor.double(), basis_V.double()
    if basis.ndim != 2 or info.ndim != 3 or info.shape[-2:] != (basis.size(0), basis.size(0)):
        raise ValueError("Expected [donor, feature, feature] information and a [feature, direction] basis")
    if not 0 < basis.size(1) <= basis.size(0):
        return False
    q, singular, _ = torch.linalg.svd(basis, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        return False
    restricted = q.mT @ info @ q
    weakest = torch.linalg.eigvalsh((restricted + restricted.mT) * .5)[..., 0]
    return bool((weakest >= min_info).sum() >= min_donors)


def donor_supported_subspace(donor_grams, *, min_information, min_donors=2):
    """Filter the equal-source-donor eigenspectrum of profiled design Grams.

    Inputs are source-only [donor, feature, feature] PSD information matrices.
    A direction must exceed the information floor in the pooled spectrum and
    in at least min_donors individual donors. Columns are ordered strongest first.
    Use ``joint_subspace_identifiability`` to validate a proposed joint span.
    """
    grams = donor_grams.double()
    eigenvalues, basis = torch.linalg.eigh(grams.mean(0))
    donor_information = (basis * (grams @ basis)).sum(dim=-2)
    supported = (eigenvalues > min_information) & ((donor_information > min_information).sum(0) >= min_donors)
    return basis[:, supported].flip(-1)
