"""State-dependent formation and fixed capture; no count/teacher inputs.

See knowledge/methods/molecular_grounded_virtualst/COMPUTATION.md.
Only first-order implicit derivatives are supported by the finite-volume solver.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


class NumericalFailure(RuntimeError):
    """A finite computation failed; callers must not silently change the model."""


@dataclass(frozen=True)
class SolverConfig:
    rtol: float = 1e-8
    atol: float = 1e-12
    max_iter: int = 1000

    def __post_init__(self):
        if not (math.isfinite(self.rtol) and 0 < self.rtol < 1):
            raise ValueError("rtol must be finite and in (0,1)")
        if not (math.isfinite(self.atol) and self.atol >= 0):
            raise ValueError("atol must be finite and nonnegative")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")


def _finite(name: str, x: Tensor) -> None:
    if not bool(torch.isfinite(x).all()):
        raise NumericalFailure(f"nonfinite {name}")


def _laplacian(x: Tensor, edges: Tensor, weights: Tensor) -> Tensor:
    """x [L,A,K], one undirected edge per column, no dense operator."""
    i, j = edges
    flux = (x[:, i] - x[:, j]) * weights[None, :, None]
    out = torch.zeros_like(x)
    out.index_add_(1, i, flux)
    out.index_add_(1, j, -flux)
    return out


def _pcg(rhs, areas, edges, weights, tau, solver, work, phase):
    work[f"{phase}_calls"] += 1
    work[f"{phase}_rhs"] += rhs.shape[0] * rhs.shape[2]
    degree = torch.zeros_like(areas)
    degree.index_add_(0, edges[0], weights)
    degree.index_add_(0, edges[1], weights)
    diagonal = areas[:, None] + degree[:, None] * tau[None, :]

    def apply(x):
        work[f"{phase}_matvecs"] += 1
        work[f"{phase}_edge_rhs_visits"] += edges.shape[1] * rhs.shape[0] * rhs.shape[2]
        return areas[None, :, None] * x + tau[None, None, :] * _laplacian(x, edges, weights)

    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    threshold = solver.atol + solver.rtol * torch.linalg.vector_norm(rhs, dim=1)
    z = residual / diagonal[None]
    direction = z.clone()
    rz = (residual * z).sum(dim=1)
    active = torch.linalg.vector_norm(residual, dim=1) > threshold
    iterations = 0
    for _ in range(solver.max_iter):
        if not bool(active.any()):
            break
        # Inactive systems are masked to avoid 0/0 while other RHS continue.
        direction = torch.where(active[:, None, :], direction, torch.zeros_like(direction))
        ad = apply(direction)
        denom = (direction * ad).sum(dim=1)
        if bool((active & ((denom <= 0) | ~torch.isfinite(denom))).any()):
            raise NumericalFailure(f"{phase} PCG lost positive curvature")
        alpha = torch.where(active, rz / torch.where(active, denom, torch.ones_like(denom)), 0.)
        x = x + alpha[:, None, :] * direction
        residual = residual - alpha[:, None, :] * ad
        iterations += 1
        work[f"{phase}_iterations"] += 1
        work[f"{phase}_rhs_iterations"] += int(active.sum())
        _finite(f"{phase} PCG iterate", x)
        next_active = torch.linalg.vector_norm(residual, dim=1) > threshold
        z = residual / diagonal[None]
        next_rz = (residual * z).sum(dim=1)
        beta = torch.where(next_active, next_rz / torch.where(active, rz, torch.ones_like(rz)), 0.)
        direction = z + beta[:, None, :] * direction
        rz, active = next_rz, next_active
    # True residual, not just recursive CG residual, determines acceptance.
    actual = torch.linalg.vector_norm(rhs - apply(x), dim=1)
    _finite(f"{phase} residual", actual)
    work[f"{phase}_max_residual"] = max(work[f"{phase}_max_residual"], float(actual.max()))
    ratio = actual / threshold.clamp_min(torch.finfo(rhs.dtype).tiny)
    work[f"{phase}_max_tolerance_ratio"] = max(work[f"{phase}_max_tolerance_ratio"], float(ratio.max()))
    if bool((actual > threshold).any()):
        raise NumericalFailure(f"{phase} PCG residual exceeds tolerance after {iterations} iterations")
    return x


class _FiniteVolume(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rhs, areas, edges, weights, tau, solver, work):
        u = _pcg(rhs, areas, edges, weights, tau, solver, work, "primal")
        ctx.save_for_backward(u, areas, edges, weights, tau)
        ctx.solver, ctx.work = solver, work
        return u

    @staticmethod
    @once_differentiable
    def backward(ctx, gu):
        u, areas, edges, weights, tau = ctx.saved_tensors
        v = _pcg(gu, areas, edges, weights, tau, ctx.solver, ctx.work, "adjoint")
        i, j = edges
        dw = -((v[:, i] - v[:, j]) * (u[:, i] - u[:, j]) * tau[None, None, :]).sum(dim=(0, 2))
        dtau = -(v * _laplacian(u, edges, weights)).sum(dim=(0, 1))
        # Fixed geometry deliberately has no area/topology derivatives.
        return v, None, None, dw, dtau, None, None


def sparse_project(matrix: Tensor, values: Tensor) -> Tensor:
    """Fixed sparse matrix [I,A] times values [L,A,G], preserving joint draws."""
    if matrix.layout != torch.sparse_coo:
        raise ValueError("matrix must be sparse COO")
    l, a, g = values.shape
    projected = torch.sparse.mm(matrix, values.permute(1, 0, 2).reshape(a, l * g))
    return projected.reshape(matrix.shape[0], l, g).permute(1, 0, 2)


class FormationCapture(nn.Module):
    """Full stochastic capacity/composition -> field -> occupancy -> count rates.

    Scaled features are provided by the fitting-only external scaler. Geometry
    validation/identity belongs to QueryInputs; raw tensor calls must obey it too.
    """
    def __init__(self, n_features: int, n_genes: int, n_states: int = 4,
                 n_channels: int = 3, hidden: int = 32,
                 solver: SolverConfig | dict | None = None, gene_chunk: int = 128,
                 scale_min: float = .01, scale_max: float = 2., positive_floor: float = 1e-8,
                 conductance_min: float = .1, conductance_max: float = 2.):
        super().__init__()
        for name, value, minimum in (("n_features", n_features, 1), ("n_genes", n_genes, 1),
                                      ("n_states", n_states, 2), ("n_channels", n_channels, 2),
                                      ("hidden", hidden, 1), ("gene_chunk", gene_chunk, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not (0 < scale_min < scale_max and math.isfinite(scale_max)):
            raise ValueError("require finite 0 < scale_min < scale_max")
        if not (0 < positive_floor < 1 and 0 < conductance_min < conductance_max < math.inf):
            raise ValueError("invalid positive floor or conductance bounds")
        self.solver = SolverConfig(**solver) if isinstance(solver, dict) else (solver or SolverConfig())
        self.n_features, self.n_genes = n_features, n_genes
        self.n_states, self.n_channels = n_states, n_channels
        self.gene_chunk = gene_chunk
        self.scale_min, self.scale_max, self.positive_floor = scale_min, scale_max, positive_floor
        self.conductance_min, self.conductance_max = conductance_min, conductance_max
        self.config = dict(n_features=n_features, n_genes=n_genes, n_states=n_states,
                           n_channels=n_channels, hidden=hidden, solver=asdict(self.solver),
                           gene_chunk=gene_chunk, scale_min=scale_min, scale_max=scale_max,
                           positive_floor=positive_floor, conductance_min=conductance_min,
                           conductance_max=conductance_max)
        self.prior_net = nn.Sequential(nn.Linear(n_features, hidden), nn.SiLU(), nn.Linear(hidden, 2 * n_states))
        self.interface_net = nn.Sequential(nn.Linear(n_features, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.raw_sender = nn.Parameter(.2 * torch.randn(n_states, n_channels))
        self.raw_receiver = nn.Parameter(.2 * torch.randn(n_states, n_channels))
        self.raw_profiles = nn.Parameter(.2 * torch.randn(n_states, n_channels + 1, n_genes))
        self.raw_tau = nn.Parameter(torch.zeros(n_channels))
        self.raw_eta = nn.Parameter(torch.zeros(n_channels))
        self.log_gamma = nn.Parameter(torch.zeros(n_channels))
        self.work: dict[str, Any] = {}
        self.reset_work()

    def reset_work(self):
        self.work.clear()
        self.work.update(formation_calls=0, joint_draws=0, capture_blocks=0,
                         prior_calls=0, prior_atoms=0, conductance_calls=0, conductance_edges=0)
        for phase in ("primal", "adjoint"):
            for suffix in ("calls", "rhs", "iterations", "rhs_iterations", "matvecs", "edge_rhs_visits"):
                self.work[f"{phase}_{suffix}"] = 0
            self.work[f"{phase}_max_residual"] = 0.
            self.work[f"{phase}_max_tolerance_ratio"] = 0.

    def _positive(self, x):
        return F.softplus(x) + self.positive_floor

    def prior(self, features: Tensor, areas: Tensor) -> tuple[Tensor, Tensor]:
        if features.ndim != 2 or features.shape[1] != self.n_features or areas.shape != features.shape[:1]:
            raise ValueError("prior feature/area shape mismatch")
        if areas.requires_grad or not bool((areas > 0).all()):
            raise ValueError("areas must be fixed positive relative areas")
        _finite("features", features)
        _finite("areas", areas)
        self.work["prior_calls"] += 1
        self.work["prior_atoms"] += features.shape[0]
        output = self.prior_net(features)
        location, raw_scale = output.split(self.n_states, dim=-1)
        scale = self.scale_min + (self.scale_max - self.scale_min) * torch.sigmoid(raw_scale)
        density = self._positive(location[:, :1])
        mu_z = torch.log(areas[:, None]) + torch.log(density) - .5 * scale[:, :1].square()
        mu = torch.cat((mu_z, location[:, 1:]), dim=-1)
        _finite("prior location", mu)
        return mu, scale.log()

    def profiles(self):
        sender = self._positive(self.raw_sender)
        receiver = self._positive(self.raw_receiver)
        profile = self._positive(self.raw_profiles)
        return (sender / sender.sum(0, keepdim=True),
                receiver / receiver.sum(0, keepdim=True),
                profile / profile.sum(-1).mean())

    def conductances(self, features, edge_index, edge_weight):
        self.work["conductance_calls"] += 1
        self.work["conductance_edges"] += edge_index.shape[1]
        difference = (features[edge_index[0]] - features[edge_index[1]]).abs()
        modulation = self.conductance_min + (self.conductance_max - self.conductance_min) * torch.sigmoid(self.interface_net(difference).squeeze(-1))
        return edge_weight * modulation

    def _coefficients(self, w, *, features, areas, edge_index, edge_weight, contact):
        if w.ndim != 3 or w.shape[1:] != (features.shape[0], self.n_states):
            raise ValueError("w must have shape [draws, atoms, states]")
        if w.shape[0] < 1:
            raise ValueError("at least one joint draw is required")
        if any(t.requires_grad for t in (areas, edge_weight, contact)):
            raise ValueError("geometry/contact are fixed; learned graph modulation is separate")
        self.work["formation_calls"] += 1
        self.work["joint_draws"] += w.shape[0]
        _finite("latent", w)
        z = w[:, :, 0].exp()
        if bool((z <= 0).any()):
            raise NumericalFailure("capacity underflowed to zero")
        p = torch.softmax(torch.cat((w[:, :, 1:], torch.zeros_like(w[:, :, :1])), -1), -1)
        sender, receiver, profiles = self.profiles()
        t = z[:, :, None] * (p @ sender)
        r = p @ receiver
        weights = self.conductances(features, edge_index, edge_weight)
        tau = F.softplus(self.raw_tau)
        eta = torch.sigmoid(self.raw_eta)
        gamma = self.log_gamma.exp()
        for name, value in (("capacity", z), ("emission", t), ("conductance", weights), ("tau", tau), ("gamma", gamma)):
            _finite(name, value)
        u = _FiniteVolume.apply(t, areas, edge_index, weights, tau, self.solver, self.work)
        if bool((u < 0).any()):
            raise NumericalFailure("negative field from finite solve; tighten tolerance, do not clip")
        exposure = eta * sparse_project(contact, t / areas[None, :, None]) + (1 - eta) * u
        x = gamma * r * exposure
        _finite("occupancy input", x)
        denominator = 1 + x.sum(-1, keepdim=True)
        _finite("occupancy denominator", denominator)
        omega = torch.cat((torch.ones_like(x[:, :, :1]), x), -1) / denominator
        coefficients = z[:, :, None, None] * p[:, :, :, None] * omega[:, :, None, :]
        _finite("formation coefficients", coefficients)
        return coefficients.flatten(-2), profiles.flatten(0, 1)

    def formation(self, w: Tensor, *, features, areas, edge_index, edge_weight, contact) -> Tensor:
        single = w.ndim == 2
        coeff, profiles = self._coefficients(w.unsqueeze(0) if single else w, features=features,
            areas=areas, edge_index=edge_index, edge_weight=edge_weight, contact=contact)
        formed = coeff @ profiles
        _finite("formed measure", formed)
        return formed[0] if single else formed

    def forward(self, w: Tensor, *, features, areas, edge_index, edge_weight, contact, capture) -> Tensor:
        if capture.requires_grad:
            raise ValueError("capture is fixed and separate from formation")
        single = w.ndim == 2
        coeff, profiles = self._coefficients(w.unsqueeze(0) if single else w, features=features,
            areas=areas, edge_index=edge_index, edge_weight=edge_weight, contact=contact)
        chunks = []
        for start in range(0, self.n_genes, self.gene_chunk):
            formed = coeff @ profiles[:, start:start + self.gene_chunk]
            chunks.append(sparse_project(capture, formed))
            self.work["capture_blocks"] += 1
        rates = torch.cat(chunks, -1)
        _finite("native count rates", rates)
        if bool((rates < 0).any()):
            raise NumericalFailure("negative native rate")
        return rates[0] if single else rates


