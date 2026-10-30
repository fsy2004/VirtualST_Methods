"""Global H-amplitude and exact finite native calibration construction.

No production/pilot routing is changed by this module. Scene callbacks must use
the full canonical universe and the SAME deterministic parameter state on replay.
Only sufficient statistics retain a graph across scenes; encoder graphs need not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor, nn

from .profile_fit import coordinate_solve


def _finite(*values):
    if not all(bool(torch.isfinite(x).all()) for x in values):
        raise ValueError("finite calibration inputs required")


def eligible_scene_weights(eligible: Tensor, groups: Sequence[str]) -> Tensor:
    """Fixed availability only: equal eligible groups, then equal their scenes."""
    if eligible.dtype != torch.bool or eligible.ndim != 2 or len(groups) != eligible.shape[0]:
        raise ValueError("scene-by-gene eligibility and aligned groups required")
    if not groups or not all(isinstance(g, str) and g for g in groups):
        raise ValueError("nonempty fitting groups required")
    weights = torch.zeros_like(eligible, dtype=torch.float64)
    for gene in range(eligible.shape[1]):
        active = [g for g in dict.fromkeys(groups)
                  if any(groups[d] == g and bool(eligible[d, gene]) for d in range(len(groups)))]
        for group in active:
            rows = [d for d in range(len(groups)) if groups[d] == group and bool(eligible[d, gene])]
            weights[rows, gene] = 1. / (len(active) * len(rows))
    return weights


def normalized_amplitude(ell: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return amplitude, saved log-RMS and ALL-query unsupported-gene bypass."""
    if ell.ndim != 2 or weights.shape != ell.shape or weights.requires_grad:
        raise ValueError("fixed scene/gene availability weights required")
    _finite(ell, weights)
    if bool((weights < 0).any()):
        raise ValueError("nonnegative availability weights required")
    supported = (weights > 0).sum(0) >= 2
    sums = weights.sum(0)
    if bool(((sums != 0) & ((sums - 1).abs() > 1e-12)).any()):
        raise ValueError("weights must sum to one on eligible genes")
    # Empty columns use a harmless placeholder BEFORE logsumexp. Their entire
    # amplitude path is then bypassed, avoiding an all-minus-infinity backward.
    safe = weights.clone()
    empty = sums == 0
    safe[0, empty] = 1
    logw = torch.where(safe > 0, safe.log(), torch.full_like(safe, -torch.inf))
    raw_k = .5 * torch.logsumexp(logw + 2 * ell, 0)
    bypass = ~supported
    k = torch.where(bypass, torch.zeros_like(raw_k), raw_k)
    loga = torch.where(bypass[None], torch.zeros_like(ell), ell - k[None])
    return loga.exp(), k, bypass


def query_amplitude(ell: Tensor, saved_log_rms: Tensor, bypass: Tensor) -> Tensor:
    """Uses training state; never recenters the requested query population."""
    if ell.shape[-1:] != saved_log_rms.shape or bypass.shape != saved_log_rms.shape or bypass.dtype != torch.bool:
        raise ValueError("saved ordered-gene amplitude state required")
    _finite(ell, saved_log_rms)
    return torch.where(bypass, torch.zeros_like(ell), ell - saved_log_rms).exp()


class SharedLogAmplitude(nn.Module):
    """Bounded low-rank H-to-gene amplitude, without source IDs or RNA inputs."""
    def __init__(self, summary_width: int, n_genes: int, rank: int, *, rho_max: float = 1.):
        super().__init__()
        if min(summary_width, n_genes, rank) < 1 or not 0 < rho_max <= 10:
            raise ValueError("positive dimensions and finite bounded amplitude required")
        self.rho_max = float(rho_max)
        self.coordinates = nn.Linear(summary_width, rank, dtype=torch.float64)
        self.loadings = nn.Parameter(torch.randn(n_genes, rank, dtype=torch.float64))
        self.raw_rho = nn.Parameter(torch.full((rank,), -4., dtype=torch.float64))
        with torch.no_grad():
            self.coordinates.weight.mul_(.05)
            self.coordinates.bias.mul_(.05)

    def forward(self, summary: Tensor, first: int = 0, last: int | None = None) -> Tensor:
        norms = self.loadings.norm(dim=0)
        _finite(summary, norms)
        if bool((norms <= 1e-10).any()):
            raise ValueError("nonzero shared gene-loading columns required")
        v = self.loadings[first:last] / norms
        u = self.coordinates(summary.to(dtype=self.loadings.dtype)).tanh()
        return (u * (self.rho_max * self.raw_rho.sigmoid())) @ v.T


@dataclass
class SceneStatistics:
    squared_shape: Tensor  # G: sum native W*qbar^2
    target_shape: Tensor   # G: sum native W*qbar*y
    squared_target: Tensor # G: sum native W*y^2, fixed
    basis: Tensor          # P: N*simplex basis, full native scene
    log_amplitude: Tensor  # G: full-H shared amplitude head


def native_statistics(qbar: Tensor, basis: Tensor, ell: Tensor, counts: Tensor,
                      observed: Tensor, raw_group_weight: float) -> SceneStatistics:
    if qbar.ndim != 2 or qbar.shape != counts.shape or observed.shape != counts.shape:
        raise ValueError("full native-by-gene shapes/counts/masks required")
    if observed.dtype != torch.bool or counts.requires_grad or observed.requires_grad:
        raise ValueError("fixed fitting counts and masks required")
    if basis.ndim != 1 or ell.shape != qbar.shape[1:] or not raw_group_weight > 0:
        raise ValueError("canonical basis/amplitude and original raw group weight required")
    y = counts.to(qbar)
    w = observed.to(qbar) * raw_group_weight
    _finite(qbar, basis, ell, y)
    if bool((qbar < 0).any()) or bool((basis < 0).any()):
        raise ValueError("nonnegative native design required")
    return SceneStatistics((w*qbar.square()).sum(0), (w*qbar*y).sum(0),
                           (w*y.square()).sum(0), basis, ell)


@dataclass
class CalibrationResult:
    objective: Tensor
    coefficients: Tensor
    log_rms: Tensor
    bypass: Tensor
    gram_data: Tensor
    metric: Tensor
    amplitude: Tensor


def calibrate_statistics(s: Tensor, t: Tensor, yy: Tensor, basis: Tensor, ell: Tensor,
                         amplitude_weights: Tensor, initial: Tensor, *,
                         ridge: float, sweeps: int,
                         metric_mode: str = "coefficient",
                         metric_builder: Callable[[Tensor], Tensor] | None = None) -> CalibrationResult:
    """Literal finite algorithm. A supplied dynamic metric MUST retain its graph.

    s,t,yy,ell are D,G; basis D,P; initial G,P fixed versus model theta.
    The default metric preserves the historical coefficient ridge alternative.
    A metric builder receives the full fitting design Gram, NOT target moments.
    """
    if s.ndim != 2 or t.shape != s.shape or yy.shape != s.shape or ell.shape != s.shape:
        raise ValueError("aligned scene/gene sufficient statistics required")
    if basis.ndim != 2 or basis.shape[0] != s.shape[0] or initial.shape != (s.shape[1], basis.shape[1]):
        raise ValueError("basis and gene-first fixed initialization required")
    if initial.requires_grad or yy.requires_grad or not ridge > 0:
        raise ValueError("fixed initialization/target-square and positive ridge required")
    _finite(s, t, yy, basis, ell, initial)
    if bool((s<0).any()) or bool((yy<0).any()) or bool((basis<0).any()):
        raise ValueError("nonnegative squared statistics and native basis required")
    a, k, bypass = normalized_amplitude(ell, amplitude_weights)
    v = a[:, :, None] * basis[:, None, :]
    gram = torch.einsum('dg,dgm,dgn->gmn', s, v, v)
    rhs = torch.einsum('dg,dgm->gm', t, v)
    p = basis.shape[1]
    if metric_mode not in ("coefficient", "design_diagonal", "prediction_energy"):
        raise ValueError("explicit calibration metric required")
    if metric_builder is not None:
        if metric_mode != "coefficient":
            raise ValueError("one explicit metric rule required")
        metric = metric_builder(gram)
    elif metric_mode in ("design_diagonal", "prediction_energy"):
        # A changed learner: fixed reference population, dynamic design norms.
        # Zero c0 makes finite trajectories covariant to positive column scales.
        if bool((initial != 0).any()):
            raise ValueError("design-diagonal finite learner requires zero c0")
        metric = (gram if metric_mode == "prediction_energy" else
                  torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1)))
    else:
        metric = torch.eye(p, dtype=gram.dtype, device=gram.device)[None].expand_as(gram)
    if metric.shape != gram.shape:
        raise ValueError("gene-first calibration metric required")
    _finite(metric)
    if not torch.allclose(metric, metric.transpose(-1, -2), atol=1e-12, rtol=1e-10):
        raise ValueError("symmetric calibration metric required")
    tolerance=64*p*torch.finfo(metric.dtype).eps*float(metric.detach().abs().max())
    if bool((torch.linalg.eigvalsh(metric.detach()) < -tolerance).any()):
        raise ValueError("positive semidefinite calibration metric required")
    curvature = gram + ridge * metric
    null = curvature.diagonal(dim1=-2, dim2=-1) == 0
    if bool(null.any()):
        # A true zero column contains no prediction information. Its coefficient
        # is exactly zero; this solver-only unit diagonal is NOT a metric floor.
        if bool((curvature.masked_select(null[:, :, None].expand_as(curvature)) != 0).any()) or bool((rhs[null] != 0).any()) or bool((initial[null] != 0).any()):
            raise ValueError("null-coordinate contract violated")
    solve_curvature = curvature + torch.diag_embed(null.to(curvature))
    c = coordinate_solve(solve_curvature, rhs, initial, sweeps)
    objective = .5 * ((c * torch.einsum('gmn,gn->gm', curvature, c)).sum()
                       - 2 * (rhs*c).sum() + yy.sum())
    _finite(objective, c, k)
    return CalibrationResult(objective, c, k, bypass, gram, metric, a)


def replay_calibration(scene_forward: Callable[[int], SceneStatistics], scene_count: int,
                        amplitude_weights: Tensor, initial: Tensor, *, ridge: float,
                        sweeps: int, parameters: Sequence[Tensor], metric_mode="coefficient",
                        metric_builder=None):
    """Exact small-graph adjoint then deterministic full-scene encoder replay.

    Returns result and parameter gradients; it DOES NOT update model parameters.
    Any explicit model regularizer is separately differentiated by the consumer.
    Callback graphs must depend only on the supplied parameters plus fixed inputs.
    Fresh scene statistics are compared to the first pass before applying VJPs;
    stochastic/stale forward callbacks are rejected, not silently approximated.
    """
    if scene_count < 1:
        raise ValueError("fitting scenes required")
    rows = []
    # enable_grad keeps encoder dispatch identical on both passes (e.g attention).
    with torch.enable_grad():
        for d in range(scene_count):
            stat = scene_forward(d)
            rows.append(tuple(x.detach().clone() for x in
                (stat.squared_shape, stat.target_shape, stat.squared_target,
                 stat.basis, stat.log_amplitude)))
            del stat
        stacked = [torch.stack([row[j] for row in rows]) for j in range(5)]
        leaves = [x.requires_grad_(j != 2) for j, x in enumerate(stacked)]
        result = calibrate_statistics(*leaves, amplitude_weights, initial,
            ridge=ridge, sweeps=sweeps, metric_mode=metric_mode, metric_builder=metric_builder)
        active = [leaves[j] for j in (0, 1, 3, 4)]
        # A custom metric may also depend directly on a supplied parameter.
        # Its path is distinct from the detached scene-statistic leaves.
        all_covectors = torch.autograd.grad(result.objective, active+list(parameters),allow_unused=True)
        covectors = all_covectors[:len(active)]
        gradients = [torch.zeros_like(p) if g is None else g.detach()
                     for p,g in zip(parameters,all_covectors[len(active):])]
        for d in range(scene_count):
            stat = scene_forward(d)
            outputs = (stat.squared_shape, stat.target_shape, stat.basis, stat.log_amplitude)
            if not torch.equal(stat.squared_target.detach(),rows[d][2]):
                raise ValueError("scene target-square state changed between adjoint and replay")
            for out, j in zip(outputs, (0, 1, 3, 4)):
                if not torch.equal(out.detach(), rows[d][j]):
                    raise ValueError("scene state changed between global adjoint and replay")
            surrogate = sum((out * cov[d].detach()).sum() for out, cov in zip(outputs, covectors))
            local = torch.autograd.grad(surrogate, parameters, allow_unused=True)
            gradients = [g + (torch.zeros_like(p) if v is None else v.detach())
                         for g, p, v in zip(gradients, parameters, local)]
            del stat, outputs, surrogate, local
    detached = CalibrationResult(*(x.detach() for x in
        (result.objective, result.coefficients, result.log_rms, result.bypass,
         result.gram_data, result.metric, result.amplitude)))
    return detached, gradients
