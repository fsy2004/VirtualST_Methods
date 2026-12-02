"""HELIX-B rate fields, capture quadrature and coarse-label comparators."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = nn = F = None

Module = nn.Module if nn is not None else object


def fixed_groups(grid, hexagonal=False):
    """Return disjoint complete groups in a single deterministic lattice tiling."""
    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.shape[1] != 2 or not np.all(grid == grid.astype(int)):
        raise ValueError("Expected integer lattice coordinates [spot, 2]")
    xy = [tuple(p) for p in grid.astype(int)]
    lookup = {p: i for i, p in enumerate(xy)}
    if len(lookup) != len(grid):
        raise ValueError("Duplicate lattice coordinates")
    if hexagonal:
        # Visium array_col has spacing two within a row. In axial coordinates,
        # (q + 3r) mod 7 labels each center and its six neighbors distinctly.
        offsets = ((0, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1))
        if any((c - r) % 2 for r, c in xy):
            raise ValueError("Unexpected Visium lattice parity")
        centers = [(r, c) for r, c in sorted(xy) if ((c - r) // 2 + 3 * r) % 7 == 0]
    else:
        offsets = ((0, 0), (0, 1), (1, 0), (1, 1))
        centers = [(a, b) for a, b in sorted(xy) if a % 2 == b % 2 == 0]
    groups = [[lookup[(a + da, b + db)] for da, db in offsets]
              for a, b in centers if all((a + da, b + db) in lookup for da, db in offsets)]
    return np.asarray(groups, dtype=np.int64).reshape(-1, len(offsets))


def coarse_targets(native, groups, columns=None):
    """The only training target constructor. Sum integers before any transform."""
    groups = np.asarray(groups)
    if (groups.ndim != 2 or not np.issubdtype(groups.dtype, np.integer)
            or len(groups) == 0 or groups.min() < 0 or groups.max() >= native.shape[0]
            or np.unique(groups).size != groups.size):
        raise ValueError("Coarse supervision requires disjoint complete groups")
    if not np.issubdtype(native.dtype, np.integer):
        raise ValueError("Coarse labels must come from native integer counts")
    columns = np.arange(native.shape[1]) if columns is None else np.asarray(columns)
    result = np.zeros((len(groups), len(columns)), dtype=np.int64)
    for member in groups.T:
        block = native[np.ix_(member, columns)]
        if np.any(block < 0):
            raise ValueError("Negative native count")
        result += block
    return result


def reallocate_amplitude(mean, area, tau):
    """Reallocate predicted parent totals across their children, gene by gene."""
    mean = np.asarray(mean, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)[..., None]
    if tau == 1:
        return mean.copy()
    if not 0 <= tau < 1:
        raise ValueError("Expected calibration exponent in [0, 1]")
    total = mean.sum(axis=1, keepdims=True)
    # Normalize the density by its maximum before exponentiation.
    density = mean / area
    peak = density.max(axis=1, keepdims=True)
    weights = area * np.power(density / np.where(peak > 0, peak, 1), tau)
    weight_sum = weights.sum(axis=1, keepdims=True)
    calibrated = total * (weights / np.where(weight_sum > 0, weight_sum, 1))
    # Absorb floating-point closure error at the largest child.
    largest = calibrated.argmax(axis=1, keepdims=True)
    correction = total - calibrated.sum(axis=1, keepdims=True)
    np.put_along_axis(calibrated, largest, np.take_along_axis(calibrated, largest, axis=1) + correction, axis=1)
    return calibrated


def fit_amplitude(mean, area, observed):
    """Fit one exponent using paired predicted and observed training coarse blocks."""
    mean, area, observed = map(np.asarray, (mean, area, observed))
    if (mean.ndim != 3 or not len(mean) or mean.shape[1] < 2 or observed.shape != mean.shape
            or area.shape != mean.shape[:2] or not np.all(np.isfinite(area) & (area > 0))
            or any(not np.all(np.isfinite(a) & (a >= 0)) for a in (mean, observed))):
        raise ValueError("Expected positive areas and paired nonnegative coarse blocks")

    def centered_log(values):
        log = np.log1p(values.astype(np.float64, copy=False))
        return log - log.mean(axis=1, keepdims=True)

    truth = centered_log(observed)

    def objective(tau):
        error = centered_log(reallocate_amplitude(mean, area, tau)) - truth
        return float(np.square(error).mean())

    grid = np.linspace(0, 1, 41)
    losses = np.array([objective(tau) for tau in grid])
    best = len(grid) - 1 - int(np.argmin(losses[::-1]))
    left, right = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    fraction = (np.sqrt(5.) - 1.) / 2.
    lo, hi = right - fraction * (right - left), left + fraction * (right - left)
    f_lo, f_hi = objective(lo), objective(hi)
    while right - left > 1e-7:
        if f_lo < f_hi:
            right, hi, f_hi = hi, lo, f_lo
            lo = right - fraction * (right - left)
            f_lo = objective(lo)
        else:
            left, lo, f_lo = lo, hi, f_hi
            hi = left + fraction * (right - left)
            f_hi = objective(hi)
    loss, negative_tau = min((losses[best], -grid[best]), (f_lo, -lo), (f_hi, -hi))
    return float(-negative_tau), float(loss)


def projected_spectrum_numpy(base, proposal, contrasts):
    """Double-precision reference implementation for a three-column constraint."""
    base, proposal, contrasts = (np.asarray(x, dtype=np.float64)
                                 for x in (base, proposal, contrasts))
    scale = np.maximum(1, np.max(np.abs(proposal), axis=-1, keepdims=True))
    proposal = proposal / scale
    weighted = base[..., None] * contrasts
    norm = np.linalg.norm(weighted, axis=-2, keepdims=True)
    weighted = weighted / np.where(norm > 0, norm, 1)
    transposed = weighted.swapaxes(-1, -2)
    gram = transposed @ weighted
    residual = proposal - (weighted @ (np.linalg.pinv(gram, hermitian=True) @
                                         (transposed @ proposal[..., None])))[..., 0]
    radius = np.max(np.abs(residual), axis=-1, keepdims=True)
    floor = 1 / scale
    return base * (((radius + residual) + floor) / (radius + floor))


@dataclass(frozen=True)
class CaptureIntegral:
    """Sparse W as edge lists, with optional disjoint C as a native-spot row map."""

    n_spots: int
    n_sites: int
    spot: np.ndarray
    site: np.ndarray
    weight: np.ndarray

    def __init__(self, n_spots, n_sites, spot, site, weight, tiled_quadrature=None):
        object.__setattr__(self, "n_spots", n_spots)
        object.__setattr__(self, "n_sites", n_sites)
        object.__setattr__(self, "spot", spot)
        object.__setattr__(self, "site", site)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "tiled_quadrature", tiled_quadrature)
        self.__post_init__()

    def __post_init__(self):
        spot, site = (np.asarray(x) for x in (self.spot, self.site))
        weight = np.asarray(self.weight, dtype=np.float64)
        if (spot.ndim != 1 or spot.shape != site.shape or site.shape != weight.shape
                or not all(np.issubdtype(x.dtype, np.integer) for x in (spot, site))
                or np.any((spot < 0) | (spot >= self.n_spots))
                or np.any((site < 0) | (site >= self.n_sites))
                or not np.all(np.isfinite(weight) & (weight > 0))):
            raise ValueError("Invalid sparse capture weights or indices")
        for key, value in (("spot", spot), ("site", site), ("weight", weight)):
            object.__setattr__(self, key, value)

    @classmethod
    def tiled(cls, n_spots, quadrature):
        weight = np.asarray(quadrature, dtype=np.float64)
        if weight.ndim != 1 or not np.all(np.isfinite(weight) & (weight >= 0)) or not np.any(weight > 0):
            raise ValueError("Capture quadrature must have finite nonnegative support")
        n = len(weight)
        active = np.flatnonzero(weight > 0)
        return cls(n_spots, n_spots * n, np.repeat(np.arange(n_spots), len(active)),
                   (np.arange(n_spots)[:, None] * n + active).ravel(),
                   np.tile(weight[active], n_spots),
                   tiled_quadrature=weight.copy())

    @staticmethod
    def _sum(values, row, size, weight=None):
        if torch is not None and isinstance(values, torch.Tensor):
            row = torch.as_tensor(row, device=values.device)
            if weight is not None:
                values = values * values.new_tensor(weight)[:, None]
            return values.new_zeros((size, values.shape[1])).index_add_(0, row, values)
        if weight is not None:
            values = values * weight[:, None]
        out = np.zeros((size, values.shape[1]), dtype=values.dtype)
        np.add.at(out, row, values)
        return out

    def _rows(self, groups):
        if groups is None:
            return self.spot, self.site, self.weight, self.n_spots
        groups = np.asarray(groups)
        if (groups.ndim != 2 or not np.issubdtype(groups.dtype, np.integer)
                or not groups.size or groups.min() < 0 or groups.max() >= self.n_spots
                or np.unique(groups).size != groups.size):
            raise ValueError("C must contain disjoint valid native spot indices")
        membership = np.full(self.n_spots, -1, dtype=np.int64)
        membership[groups.ravel()] = np.repeat(np.arange(len(groups)), groups.shape[1])
        row = membership[self.spot]
        keep = row >= 0
        return row[keep], self.site[keep], self.weight[keep], len(groups)

    def __call__(self, rates, groups=None):
        if rates.ndim != 2 or len(rates) != self.n_sites:
            raise ValueError("Expected [site, gene] rates")
        if groups is None and self.tiled_quadrature is not None and torch is not None and isinstance(rates, torch.Tensor):
            q = rates.new_tensor(self.tiled_quadrature)
            return (rates.reshape(self.n_spots, len(q), rates.shape[1]) * q[None, :, None]).sum(dim=1)
        row, site, weight, n = self._rows(groups)
        return self._sum(rates[site], row, n, weight)

    def condition_on_counts(self, rates, observed, groups=None):
        """One multiplicative calibration for disjoint effective capture support."""
        row, site, _, _ = self._rows(groups)
        owner = np.full(self.n_sites, -1, dtype=np.int64)
        owner[site] = row
        if np.any(owner[site] != row):
            raise ValueError("One-step exact calibration needs disjoint capture rows")
        expected = self(rates, groups)
        active = np.flatnonzero(owner >= 0)
        if torch is not None and isinstance(rates, torch.Tensor):
            observed = torch.as_tensor(observed, device=rates.device, dtype=rates.dtype)
            if (observed.shape != expected.shape or not torch.isfinite(observed).all()
                    or (observed < 0).any() or ((expected <= 0) & (observed > 0)).any()):
                raise ValueError("Invalid observed counts or zero predicted support")
            denominator = torch.where(expected > 0, expected, 1)
            result = rates.clone()
        else:
            observed = np.asarray(observed)
            if (observed.shape != expected.shape or not np.all(np.isfinite(observed) & (observed >= 0))
                    or np.any((expected <= 0) & (observed > 0))):
                raise ValueError("Invalid observed counts or zero predicted support")
            denominator = np.where(expected > 0, expected, 1)
            result = rates.copy()
        result[active] = rates[active] * (observed / denominator)[owner[active]]
        return result


def negative_binomial(counts, mean, dispersion):
    """NB2 with trainable inverse overdispersion and an additive mean."""
    mean = mean.clamp_min(1e-8)
    phi = dispersion
    log_ratio = torch.log1p(mean / phi)
    return -(torch.lgamma(counts + phi) - torch.lgamma(phi) - torch.lgamma(counts + 1)
             - phi * log_ratio + counts * ((mean / phi).log() - log_ratio)).mean()


class ExactDoubleContrastStateField(Module):
    """Finite-amplitude lineage spectra; the gene axis is streamed by lineage."""

    def __init__(self, width, ctrl, stim, c, d, amplitude=1.0, fast_train_fp32=False,
                 conditional_only=False):
        super().__init__()
        ctrl, stim, c, d = (torch.as_tensor(x, dtype=torch.float64) for x in (ctrl, stim, c, d))
        if ctrl.ndim != 2 or ctrl.shape != stim.shape or c.shape != d.shape or c.shape != ctrl.shape[1:]:
            raise ValueError("Expected [lineage, gene] anchors and two gene contrasts")
        if not torch.isfinite(ctrl).all() or not torch.isfinite(stim).all() or (ctrl <= 0).any() or (stim <= 0).any():
            raise ValueError("Both anchors must be finite and strictly positive")
        matrix = torch.stack((torch.ones_like(c), c, d), -1)
        if not torch.isfinite(matrix).all():
            raise ValueError("Nonfinite contrast coefficients")
        # A fixed orthonormal basis handles redundant constraint columns. All
        # subsequent differentiable systems have dimension at most three.
        scale = matrix.norm(dim=0)
        basis, singular, _ = torch.linalg.svd(matrix / torch.where(scale > 0, scale, 1), full_matrices=False)
        rank = int((singular > 1e-13 * singular[0]).sum())
        self.register_buffer("constraints", matrix)
        self.register_buffer("basis", basis[:, :rank].contiguous())
        self.register_buffer("ctrl", ctrl)
        self.register_buffer("stim", stim)
        types, genes = ctrl.shape
        if not conditional_only:
            self.mix = nn.Linear(width, types)
            self.state = nn.Linear(width, types)
            self.intensity = nn.Linear(width, 1)
        self.proposal = nn.ModuleList([nn.Linear(width, genes) for _ in range(types)])
        self.amplitude = amplitude
        self.fast_train_fp32 = fast_train_fp32

    @staticmethod
    def _solve_spd_small(gram, rhs):
        rank = gram.shape[-1]
        if rank == 1:
            return rhs / gram[..., 0, 0].clamp_min(1e-30)[..., None, None]
        if rank == 2:
            a, b, d = gram[..., 0, 0], gram[..., 0, 1], gram[..., 1, 1]
            det = (a * d - b * b).clamp_min(1e-30)
            r0, r1 = rhs[..., 0, 0], rhs[..., 1, 0]
            return torch.stack(((d * r0 - b * r1) / det, (-b * r0 + a * r1) / det), dim=-1)[..., None]
        if rank == 3:
            g00, g01, g02 = gram[..., 0, 0], gram[..., 0, 1], gram[..., 0, 2]
            g11, g12, g22 = gram[..., 1, 1], gram[..., 1, 2], gram[..., 2, 2]
            c00 = g11 * g22 - g12 * g12
            c01 = g02 * g12 - g01 * g22
            c02 = g01 * g12 - g02 * g11
            c11 = g00 * g22 - g02 * g02
            c12 = g01 * g02 - g00 * g12
            c22 = g00 * g11 - g01 * g01
            det = (g00 * c00 + g01 * c01 + g02 * c02).clamp_min(1e-30)
            r0, r1, r2 = rhs[..., 0, 0], rhs[..., 1, 0], rhs[..., 2, 0]
            return torch.stack((
                (c00 * r0 + c01 * r1 + c02 * r2) / det,
                (c01 * r0 + c11 * r1 + c12 * r2) / det,
                (c02 * r0 + c12 * r1 + c22 * r2) / det,
            ), dim=-1)[..., None]
        return torch.linalg.solve_ex(gram, rhs).result

    def project(self, base, proposal):
        basis = self.basis.to(dtype=base.dtype)
        weighted = base[..., None] * basis
        weighted = weighted / weighted.norm(dim=-2, keepdim=True).clamp_min(1e-30)
        transpose = weighted.transpose(-1, -2)
        rhs = transpose @ proposal[..., None]
        solution = self._solve_spd_small(transpose @ weighted, rhs)
        return proposal - (weighted @ solution).squeeze(-1)

    def spectrum(self, base, proposal):
        # Scale before projection. The quotient avoids cancellation of the
        # positive floor for very large negative residuals.
        scale = proposal.abs().amax(-1, keepdim=True).clamp_min(1)
        tangent = self.project(base, proposal / scale)
        radius = tangent.abs().amax(-1, keepdim=True)
        floor = scale.reciprocal()
        return base * (((radius + tangent) + floor) / (radius + floor))

    def forward(self, h, mode="exact", diagnostics=False):
        use_fp32 = self.fast_train_fp32 and self.training and not diagnostics
        dtype = torch.float32 if use_fp32 else torch.float64
        state = self.state(h).to(dtype=dtype).sigmoid()
        share = self.mix(h).to(dtype=dtype).softmax(-1)
        rho = F.softplus(self.intensity(h)).to(dtype=dtype)
        rate, invariance = self.decode(h, share, state, rho, mode, diagnostics)
        return (rate, invariance, state, share) if diagnostics else rate

    def decode(self, h, share, state, rho=1, mode="exact", diagnostics=False):
        dtype = state.dtype
        ctrl = self.ctrl.to(dtype=dtype)
        stim = self.stim.to(dtype=dtype)
        mixture = 0
        invariance = h.new_zeros((), dtype=torch.float64)
        for t, layer in enumerate(self.proposal):
            lo, hi = ctrl[t], stim[t]
            z = state[:, t:t + 1]
            base = lo + z * (hi - lo)
            proposal = self.amplitude * layer(h).to(dtype=dtype)
            if mode == "exact":
                spectrum = self.spectrum(base, proposal)
            elif mode == "exp":
                # The residual is orthogonal to first order at the ctrl anchor.
                # Exponentiation and closure need not preserve the finite contrasts.
                tangent = self.project(lo, proposal)
                log_spectrum = lo.log() + z * (hi.log() - lo.log()) + tangent
                spectrum = log_spectrum.softmax(-1)
            else:
                raise ValueError(f"Unknown state field mode {mode}")
            if diagnostics:
                invariance = torch.maximum(
                    invariance, ((spectrum - base) @ self.constraints).abs().amax())
            mixture = mixture + share[:, t:t + 1] * spectrum
        return rho * mixture, invariance


def projective_basis(profiles, target, decoder_profiles=None):
    """Fit target principal directions inside the training nuisance nullspace."""
    profiles = np.asarray(profiles, dtype=np.float64)
    genes = profiles.shape[-1]
    nuisance = np.delete(profiles, target, axis=1).reshape(-1, genes)
    anchors = profiles.mean(axis=0) if decoder_profiles is None else np.asarray(decoder_profiles, dtype=np.float64)
    # Include the actual positive decoder anchors in the same nullspace.
    nuisance = np.vstack((nuisance, np.delete(anchors, target, axis=0).reshape(-1, genes)))
    _, singular, vh = np.linalg.svd(nuisance, full_matrices=True)
    tolerance = np.finfo(np.float64).eps * max(nuisance.shape) * singular[0]
    null = vh[np.count_nonzero(singular > tolerance):].T
    if not null.shape[1]:
        raise ValueError("No non-target nullspace on this gene panel")
    coords = profiles[:, target].reshape(-1, genes) @ null
    center = coords.mean(axis=0)
    _, variance, axes = np.linalg.svd(coords - center, full_matrices=True)
    n_axes = min(32, null.shape[1])
    active = np.count_nonzero(variance > np.finfo(np.float64).eps * max(coords.shape) * variance[0])
    if active < n_axes:
        tail = axes[active:]
        # In the tied zero-variance subspace, retain the target mean first.
        _, _, rotation = np.linalg.svd((tail @ center)[None, :], full_matrices=True)
        axes[active:] = rotation @ tail
    basis = null @ axes[:n_axes].T
    anchor_coords = anchors[target] @ basis
    coefficients, _, rank, _ = np.linalg.lstsq(anchor_coords, [[0., 1.], [1., 1.]], rcond=None)
    contrasts = basis @ coefficients
    if (rank != 2 or np.abs(nuisance @ basis).max() >= 1e-12
            or np.abs(nuisance @ contrasts).max() >= 1e-12
            or np.abs(anchor_coords @ coefficients - [[0., 1.], [1., 1.]]).max() >= 1e-12):
        raise ValueError("Training profiles do not support two exact projective contrasts")
    return basis, contrasts


class ProjectiveInvariantStateModel(Module):
    """Predict target state on the nuisance-null sphere and abundance separately."""

    def __init__(self, basis, ctrl, stim, c, d, target):
        super().__init__()
        basis = torch.as_tensor(basis, dtype=torch.float64)
        self.register_buffer("projective_basis", basis.contiguous())
        self.target = target
        genes, components = basis.shape
        self.state_ensemble = nn.ModuleList([
            nn.Sequential(nn.Linear(components + 3, 64), nn.SiLU(),
                          nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).double()
            for _ in range(3)
        ])
        self.abundance_encoder = nn.Sequential(nn.Linear(genes + 2, 64), nn.SiLU(),
                                               nn.Linear(64, 64), nn.SiLU())
        self.share_head = nn.Linear(64, len(ctrl))
        self.other_state_head = nn.Linear(64, len(ctrl) - 1)
        self.field = ExactDoubleContrastStateField(64, ctrl, stim, c, d, amplitude=2.,
                                                   conditional_only=True)
        self.register_buffer("angular_axes", basis.T @ self.field.constraints[:, 1:])

    def state_features(self, x):
        proj = x.double() @ self.projective_basis
        u = proj / proj.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        c, d = (u @ self.angular_axes).unbind(dim=-1)
        theta = torch.atan2(c, d)
        # A fixed floor on the raw denominator would depend on abundance.
        # Apply the denominator floor on the unit circle before taking the ratio.
        sin, cos = theta.sin(), theta.cos()
        ratio = (sin / cos.clamp_min(1e-6)).clamp(-50, 50).asinh()
        return torch.cat((u, torch.stack((sin, cos, ratio), dim=-1)), dim=-1)

    def forward(self, x, diagnostics=False):
        features = self.state_features(x)
        state = torch.stack([member(features).sigmoid() for member in self.state_ensemble]).mean(0)
        abund = torch.cat(((1000 * x.double()).log1p(), x.double() @ self.field.constraints[:, 1:]), -1)
        h = self.abundance_encoder(abund.to(dtype=self.share_head.weight.dtype))
        share = self.share_head(h).double().softmax(-1)
        other = self.other_state_head(h).double().sigmoid()
        states = torch.cat((other[:, :self.target], state, other[:, self.target:]), dim=-1)
        rate, residual = self.field.decode(h, share, states, diagnostics=diagnostics)
        if diagnostics:
            anchors = self.field.ctrl + states[..., None] * (self.field.stim - self.field.ctrl)
            base = (share[..., None] * anchors).sum(dim=1)
            residual = torch.maximum(residual, ((rate - base) @ self.field.constraints).abs().amax())
        return rate, states, share, residual


class OrthogonalPrototypeResidualDecoder(Module):
    """A positive NMF mixture with a free residual orthogonal to the dictionary."""

    def __init__(self, width, spectra):
        super().__init__()
        spectra = torch.as_tensor(spectra, dtype=torch.float64)
        if spectra.ndim != 2 or not torch.all(torch.isfinite(spectra) & (spectra > 0)):
            raise ValueError("Expected strictly positive dictionary spectra")
        spectra = spectra / spectra.sum(dim=-1, keepdim=True)
        constraints = torch.cat((torch.ones_like(spectra[:1]).T, spectra.T), dim=1)
        basis, singular, _ = torch.linalg.svd(constraints, full_matrices=False)
        rank = int((singular > 1e-13 * singular[0]).sum())
        self.register_buffer("spectra", spectra)
        self.register_buffer("orth_basis", basis[:, :rank].contiguous())
        self.mix_head = nn.Linear(width, len(spectra))
        self.free_head = nn.Linear(width, spectra.shape[1])
        self.alpha_r = nn.Parameter(torch.tensor(0.0))
        self.intensity_head = nn.Linear(width, 1)

    def spectrum(self, h, audit=False):
        dtype = torch.float32 if self.training and not audit else torch.float64
        base = self.mix_head(h).to(dtype).softmax(-1) @ self.spectra.to(dtype)
        proposal = self.alpha_r.to(dtype) * self.free_head(h).to(dtype)
        scale = proposal.abs().amax(dim=-1, keepdim=True).clamp_min(1)
        proposal = proposal / scale
        weighted = base[..., None] * self.orth_basis.to(dtype)
        weighted = weighted / weighted.norm(dim=-2, keepdim=True)
        transposed = weighted.transpose(-1, -2)
        weights = torch.linalg.solve_ex(transposed @ weighted, transposed @ proposal[..., None]).result
        residual = proposal - (weighted @ weights).squeeze(-1)
        radius = (-residual).clamp_min(0).amax(dim=-1, keepdim=True)
        floor = scale.reciprocal()
        return base * (((radius + residual) + floor) / (radius + floor)), base

    def forward(self, h, audit=False):
        spectrum, _ = self.spectrum(h, audit)
        return F.softplus(self.intensity_head(h).to(spectrum.dtype)) * spectrum


class PhysicalSubSpotFieldV2(Module):
    """A single morphology-gated neighbor step and within-spot context."""

    def __init__(self, features, genes, decoder=None, boundary=True, seed=42, temperature=1.):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("frequencies", torch.randn(2, 16, generator=generator))
        self.encode = nn.Sequential(nn.Linear(features + 32, 96), nn.SiLU(),
                                    nn.Linear(96, 64), nn.SiLU())
        self.kappa_logit = nn.Parameter(torch.tensor(-2.944))
        self.decoder = decoder if decoder is not None else nn.Linear(128, genes)
        self.boundary = boundary
        self.temperature = temperature

    def forward(self, tokens, xy, edges, capture, groups=None, audit=False):
        phases = 2 * torch.pi * (xy @ self.frequencies)
        h = self.encode(torch.cat((tokens, phases.sin(), phases.cos()), dim=-1))
        src, dst = edges[:, edges[1] < capture.n_sites]
        if self.boundary:
            gate = torch.exp(-(tokens[src] - tokens[dst]).square().mean(-1) / self.temperature)
        else:
            gate = torch.ones(len(src), dtype=h.dtype, device=h.device)
        local = h[:capture.n_sites]
        normalizer = h.new_zeros(len(local)).index_add_(0, dst, gate)
        incoming = torch.zeros_like(local).index_add_(0, dst, (h[src] - local[dst]) * gate[:, None])
        h = local + self.kappa_logit.sigmoid() * (incoming / normalizer.clamp_min(1e-30)[:, None])
        h = h.reshape(capture.n_spots, -1, 64)
        context = torch.cat((h, h.mean(dim=1, keepdim=True).expand_as(h)), dim=-1).flatten(0, 1)
        if isinstance(self.decoder, OrthogonalPrototypeResidualDecoder):
            rate = self.decoder(context, audit=audit)
        else:
            rate = F.softplus(self.decoder(context))
        if audit or not self.training:
            rate = rate.double()
        rate = rate * getattr(self, "rate_scale", 1)
        smooth = rate.new_zeros(())
        if self.boundary and self.training:
            central = src < capture.n_sites
            log_rate = rate.clamp_min(1e-30).log()
            difference = (log_rate[src[central]] - log_rate[dst[central]]).abs().mean(-1)
            smooth = (gate[central] * difference).sum() / central.sum().clamp_min(1)
        return integrate(rate, capture, groups, smooth, audit)


def integrate(rates, capture, groups, smooth, audit):
    native = capture(rates)
    coarse = native[groups].sum(dim=1) if groups is not None else None
    if audit:
        direct = capture(rates, groups)
        whole_tile = capture(rates, np.arange(capture.n_spots)[None, :])[0]
        return native, coarse, smooth, direct, whole_tile
    return native, coarse, smooth


class CoarseAggregateBaseline(Module):
    """SumMIL pointwise MLP or a DeepSets head informed by within-spot context."""

    def __init__(self, features, genes, deepsets=False, width=64):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(features + 2, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU())
        self.readout = nn.Linear(width * (2 if deepsets else 1), genes)
        self.deepsets = deepsets

    def forward(self, tokens, xy, edges, capture, groups=None, audit=False):
        h = self.encode(torch.cat((tokens, xy), dim=-1))
        if self.deepsets:
            h = h.reshape(capture.n_spots, -1, h.shape[-1])
            h = torch.cat((h, h.mean(1, keepdim=True).expand_as(h)), -1).flatten(0, 1)
        rates = F.softplus(self.readout(h))
        if audit or not self.training:
            rates = rates.double()
        rates = rates * getattr(self, "rate_scale", 1)
        return integrate(rates, capture, groups, h.new_zeros(()), audit)


class CoarseRidgeBaseline:
    """Positive raw-count ridge with an H&E-only native or uniform readout."""

    def __init__(self, uniform, alpha=10.0):
        from sklearn.linear_model import Ridge

        self.model = Ridge(alpha=alpha)
        self.uniform = uniform

    def fit(self, morph, counts, patient_weight):
        # morph is [complete group, spot, feature], counts is [group, gene].
        n = morph.shape[1]
        self.group_size = n
        x = morph.mean(1) if self.uniform else morph.reshape(-1, morph.shape[-1])
        y = counts if self.uniform else np.repeat(counts / n, n, axis=0)
        weight = patient_weight if self.uniform else np.repeat(patient_weight / n, n)
        self.center = np.average(x, axis=0, weights=weight)
        self.scale = np.sqrt(np.average((x - self.center) ** 2, axis=0, weights=weight)).clip(1e-5)
        self.model.fit((x - self.center) / self.scale, y, sample_weight=weight / weight.mean())
        return self

    def predict(self, morph, groups):
        native = self.model.predict((morph - self.center) / self.scale).clip(0)
        if self.uniform:
            native /= self.group_size
            if len(groups):
                totals = self.model.predict((morph[groups].mean(1) - self.center) / self.scale).clip(0)
                native[groups] = totals[:, None] / self.group_size
        return native
