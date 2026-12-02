"""H&E-conditioned reference RNA mass and exact conditional count likelihood."""
from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .copir_apertures import gaussian_stencil


def metacell_dictionary(counts, donors, states, seen, *, min_cells=10, cell_counts=None):
    """Close donor/state pseudobulks on seen genes before equal-donor averaging.

    State identities must be external annotations or clusters fitted on seen genes.
    The returned matrix retains the external reference spectrum at unseen genes.
    """
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    donors, states, seen = np.asarray(donors, str), np.asarray(states, str), np.asarray(seen, bool)
    if counts.shape != (len(donors), len(seen)) or states.shape != donors.shape or not seen.any():
        raise ValueError("Misaligned reference counts, donors, states or inventory")
    if not np.isfinite(counts.data).all() or np.any(
        (counts.data < 0) | (counts.data != np.floor(counts.data))
    ):
        raise ValueError("Metacell construction requires raw nonnegative counts")
    keys, inverse = np.unique(np.stack((states, donors), axis=1), axis=0, return_inverse=True)
    grouping = sparse.csr_matrix(
        (np.ones(len(inverse)), (inverse, np.arange(len(inverse)))), shape=(len(keys), len(inverse))
    )
    sums = (grouping @ counts).tocsr()
    totals = np.asarray(sums[:, seen].sum(1)).ravel()
    cells = np.ones(len(donors), dtype=np.int64) if cell_counts is None else np.asarray(cell_counts)
    if cells.shape != donors.shape or not np.isfinite(cells).all() or np.any(
        (cells <= 0) | (cells != np.floor(cells))
    ):
        raise ValueError("Invalid numbers of reference cells per count row")
    admit = (totals > 0) & (np.bincount(inverse, weights=cells) >= min_cells)
    labels = np.unique(keys[admit, 0])
    if not len(labels) or len(labels) > 512:
        raise ValueError("Expected 1–512 eligible atlas metacell states")
    profiles = []
    for state in labels:
        rows = np.flatnonzero(admit & (keys[:, 0] == state))
        profile = (sums[rows].T @ (1 / totals[rows])) / len(rows)
        profiles.append(profile)
    return torch.from_numpy(np.stack(profiles)), tuple(labels.tolist())


def _log_coefficient(log_odds, margins, degree, *, max_terms=262_144):
    """Evaluate one coefficient of a product of native binomial polynomials."""
    if degree == 0:
        return log_odds.sum() * 0
    if degree == sum(margins):
        return log_odds @ log_odds.new_tensor(margins)
    previous = log_odds.new_zeros(1)
    reached = 0
    for odds, trials in zip(log_odds.unbind(), margins):
        if trials == 0:
            continue
        width = min(trials, degree) + 1
        k = torch.arange(width, device=odds.device)
        log_binom = torch.lgamma(odds.new_tensor(trials + 1.)) - (
            torch.lgamma(k + odds.new_tensor(1.)) + torch.lgamma(trials - k + odds.new_tensor(1.))
        )
        term = log_binom + k * odds
        new_reached = min(reached + trials, degree)
        rows = torch.arange(new_reached + 1, device=odds.device)
        if reached == 0:
            previous = term
        else:
            def convolve(values, polynomial, targets, powers=k, limit=reached):
                j = targets[:, None] - powers
                overlap = (j >= 0) & (j <= limit)
                return torch.logsumexp(
                    (values[j.clamp(0, limit)] + polynomial).masked_fill(~overlap, -torch.inf), dim=1
                )

            block = max(1, max_terms // width)
            previous = torch.cat([
                checkpoint(convolve, previous, term, chunk, use_reentrant=False)
                if (new_reached + 1) * width > max_terms and torch.is_grad_enabled()
                else convolve(previous, term, chunk)
                for chunk in rows.split(block)
            ])
        reached = new_reached
    return previous[degree]


def grouped_conditional_odds_loss(mean, counts, groups):
    """Fixed-margin NLL for one same-assay table with arbitrary disjoint child groups.

    Each native row supplies its two-gene margin. Only the group totals of the
    first gene enter the numerator. Groups may be any integer labels. Jointly
    scored tables from different assays must call this function separately.
    """
    if mean.ndim != 2 or mean.shape[1] != 2 or not len(mean):
        raise ValueError("Expected nonempty [native sites, 2 co-assayed genes]")
    observed = np.asarray(torch.as_tensor(counts).detach().cpu())
    labels = np.asarray(torch.as_tensor(groups).detach().cpu())
    if observed.shape != tuple(mean.shape) or labels.shape != (len(mean),):
        raise ValueError("Conditional table dimensions disagree")
    if not np.isfinite(observed).all() or np.any((observed < 0) | (observed != np.floor(observed))):
        raise ValueError("Conditional table requires native nonnegative integer counts")
    margins = observed.astype(np.int64).sum(1)
    children = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    total = int(observed[:, 0].sum())
    depth = int(margins.sum())
    if len(children) < 2 or total in (0, depth):
        return mean.double().sum() * 0
    swap = total > depth - total
    goal = min(total, depth - total)
    column = int(swap)
    # Exact support zeros are handled via the declared numerical odds floor.
    # Rows with no molecules make no contribution to either coefficient.
    log_mean = mean.to(dtype=torch.float64).clamp_min(torch.finfo(torch.float64).tiny).log()
    log_odds = log_mean[:, column] - log_mean[:, 1 - column]
    log_odds = log_odds - log_odds.mean()
    if goal > 256:
        log_odds = log_odds.cpu()
    denominator = _log_coefficient(log_odds, margins.tolist(), goal)
    numerator = sum(
        _log_coefficient(log_odds[rows.tolist()], margins[rows].tolist(), int(observed[rows, column].sum()))
        for rows in children
    )
    return (denominator - numerator).to(mean.device)


@dataclass(frozen=True)
class TissueAtoms:
    """One physical field whose geometry is shared by every aperture request."""

    center: torch.Tensor
    whitening: torch.Tensor
    sigma_max: torch.Tensor
    mass: torch.Tensor
    mixture: torch.Tensor
    residual: torch.Tensor | None = None


class AnisotropicTissueGaussianField(nn.Module):
    def __init__(self, feature_dims, dictionary, seen, *, width=128, seen_residual_basis=None):
        super().__init__()
        atlas = torch.as_tensor(dictionary, dtype=torch.float64)
        seen = torch.as_tensor(seen, dtype=torch.bool)
        if atlas.ndim != 2 or seen.shape != (atlas.shape[1],) or not seen.any():
            raise ValueError("Expected an atlas and aligned seen inventory")
        denom = atlas[:, seen].sum(1, keepdim=True)
        if not torch.isfinite(atlas).all() or (atlas < 0).any() or (denom <= 0).any():
            raise ValueError("Each nonnegative atlas state needs seen reference mass")
        self.register_buffer("dictionary", atlas / denom)
        self.register_buffer("seen", seen)
        self.encoders = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width)) for d in feature_dims)
        self.chart = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.geometry = nn.Linear(width, 6)
        self.mixture = nn.Linear(width, len(atlas))
        self.detail = nn.Linear(width, len(atlas), bias=False)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.geometry.bias)
        basis = None
        if seen_residual_basis is not None:
            basis = torch.as_tensor(seen_residual_basis, dtype=torch.float64)
            if (basis.ndim != 2 or basis.shape[1] != atlas.shape[1] or not 0 < len(basis) <= 8
                    or not torch.isfinite(basis).all() or basis[:, ~seen].count_nonzero() != 0):
                raise ValueError("Residual basis must have rank 1–8 and seen-only support")
            basis = basis.clone()
            basis[:, seen] -= basis[:, seen].mean(1, keepdim=True)
        self.register_buffer("residual_basis", basis)
        self.residual_head = None if basis is None else nn.Linear(width, len(basis), bias=False)

    def encode(self, views):
        if len(views) != len(self.encoders):
            raise ValueError("One registered H&E view per encoder is required")
        return self.chart(torch.stack([m(v) for m, v in zip(self.encoders, views)]).mean(0))

    def forward(self, views, seed_xy_um, reference_mass, *, tangent=None, coherence=None,
                coarse_views=None):
        chart = self.encode(views)
        raw = self.geometry(chart).double()
        center = seed_xy_um.double() + 4 * raw[:, :2].tanh()
        normal = 2 + 8 * raw[:, 2].sigmoid()
        if tangent is None:
            tangent = torch.zeros_like(normal)
        if coherence is None:
            coherence = torch.ones_like(normal)
        major = normal * (1 + 3 * coherence.double().clamp(0, 1) * raw[:, 3].sigmoid())
        angle = tangent.double() + (pi / 6) * raw[:, 4].tanh()
        c, s = angle.cos(), angle.sin()
        whitening = torch.stack((c / major, s / major, -s / normal, c / normal), dim=-1)
        coarse = chart if coarse_views is None else self.encode(coarse_views)
        logits = self.mixture(coarse) + self.detail(chart - coarse)
        mixture = logits.double().softmax(1)
        residual = None
        if self.residual_head is not None:
            proposal = self.residual_head(coarse).double().tanh() @ self.residual_basis
            base = mixture @ self.dictionary
            decreasing = proposal < 0
            slack = torch.where(decreasing, .9 * base / (-proposal).clamp_min(1e-30), 1.)
            residual = proposal * slack.amin(1, keepdim=True).clamp(max=1)
        mass = reference_mass.double() * (2 * raw[:, 5].sigmoid())
        return TissueAtoms(center, whitening.reshape(-1, 2, 2), major, mass, mixture, residual)

    def integrate(self, atoms, apertures, genes=None, **quadrature):
        """Return physical linear mass with no dependence on the query's assay counts."""
        weights = gaussian_stencil(atoms.center, atoms.whitening, apertures,
                                   sigma_max=atoms.sigma_max, **quadrature)
        columns = self.dictionary if genes is None else self.dictionary[:, genes]
        state_mass = torch.sparse.mm(weights, (atoms.mass[:, None] * atoms.mixture).to(weights.dtype))
        result = state_mass @ columns.to(state_mass.dtype)
        if atoms.residual is not None:
            residual = atoms.residual if genes is None else atoms.residual[:, genes]
            result = result + torch.sparse.mm(weights, (atoms.mass[:, None] * residual).to(weights.dtype))
        return result

    def read_e3(self, atoms, apertures, unseen, **quadrature):
        unseen = torch.as_tensor(unseen, dtype=torch.long, device=self.seen.device)
        if unseen.ndim != 1 or (unseen < 0).any() or (unseen >= len(self.seen)).any() or self.seen[unseen].any():
            raise ValueError("E3 targets must be outside the spatial seen inventory")
        return self.integrate(atoms, apertures, unseen, **quadrature)

    def unseen_null_fraction(self):
        """Fraction of each blind state contrast unconstrained by the seen atlas."""
        atlas = self.dictionary
        designs = atlas[:, self.seen]
        centered = designs - designs.mean(0)
        u, s, _ = torch.linalg.svd(centered, full_matrices=False)
        basis = u[:, s > .05 * s.max()]
        targets = atlas[:, ~self.seen]
        targets = targets - targets.mean(0)
        return ((targets - basis @ (basis.T @ targets)).square().sum(0)
                / targets.square().sum(0).clamp_min(1e-30))


def assay_fraction(mass, log_efficiency=None, *, denominator=None):
    """Apply a frozen source assay bridge after integration, then close the panel."""
    calibrated = mass if log_efficiency is None else mass * log_efficiency.exp()
    size = calibrated.sum(-1, keepdim=True) if denominator is None else denominator
    return calibrated / size.clamp_min(torch.finfo(calibrated.dtype).tiny)


def log_cp10k(mass, log_efficiency=None, *, denominator=None):
    return torch.log1p(10_000 * assay_fraction(mass, log_efficiency, denominator=denominator))


def wald_consistency_loss(fractions, child, parent, weights, target, source_scale, *, delta=1.):
    """Fit measured upper-transition contrasts using geometrically averaged fractions.

    `child` maps native rows to middle-scale children, and `parent` maps those
    children to their upper parents. `target` has only middle-scale molecular rows.
    """
    weights = weights.to(fractions)
    size = weights.new_zeros(len(target)).index_add(0, child, weights)
    average = fractions.new_zeros(target.shape).index_add(0, child, weights[:, None] * fractions)
    error = average / size.clamp_min(1e-30)[:, None] - target
    if (size <= 0).any():
        raise ValueError("Every Wald child requires a supported aperture")
    _, group, n = torch.unique(parent, return_inverse=True, return_counts=True)
    centered = error - (torch.zeros_like(error).index_add(0, group, error)[:len(n)] / n[:, None])[group]
    return F.huber_loss(centered / source_scale, torch.zeros_like(centered), delta=delta)
