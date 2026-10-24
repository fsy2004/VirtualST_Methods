"""Finite positive ridge projection; arithmetic is differentiated as executed."""
from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass(frozen=True)
class HeadConfig:
    ridge: float = 1e-3
    epsilon: float = 1e-6
    max_steps: int = 64
    max_backtracks: int = 16
    tolerance: float = 1e-7


@dataclass
class HeadResult:
    B: torch.Tensor
    objective: torch.Tensor
    residual: torch.Tensor
    status: str
    trace: list


def _finite(value, name):
    if not bool(torch.isfinite(value).all().detach()):
        raise FloatingPointError(name)
    return value


def solve_head(phi, y, mask, weights, config=HeadConfig(), *, charge: Optional[Callable] = None):
    """Start at zero; missing targets are indexed out BEFORE any arithmetic.

    `weights` contains caller's 1/(P_fit*N_patient) weights. Scalar branch
    predicates are fixed during autodiff; curvature and step values are not.
    charge(kind) accounts work and may raise a caller-owned budget exception.
    """
    import math
    if (not math.isfinite(config.ridge) or config.ridge <= 0
            or not math.isfinite(config.epsilon) or config.epsilon <= 0
            or not math.isfinite(config.tolerance) or config.tolerance < 0
            or config.max_steps < 0 or config.max_backtracks < 1):
        raise ValueError('invalid head configuration')
    if phi.ndim != 2 or y.ndim != 2 or mask.shape != y.shape or phi.shape[0] != y.shape[0]:
        raise ValueError('head axes')
    if mask.dtype != torch.bool:
        raise ValueError('mask must be boolean')
    _finite(phi, 'nonfinite basis')
    if bool((phi < 0).any().detach()):
        raise ValueError('negative basis')
    weights = weights[:, None] if weights.ndim == 1 else weights
    weights = torch.broadcast_to(weights, y.shape)
    target = _finite(y[mask], 'nonfinite observed target')
    w = _finite(weights[mask], 'nonfinite observed weights')
    if bool((w <= 0).any().detach()):
        raise ValueError('observed weights must be positive')
    rows, genes = mask.nonzero(as_tuple=True)
    design = phi[rows]
    # Sum weighted squared row norms bounds every gene Hessian spectral norm.
    L = _finite((w[:, None] * design.square()).sum() + config.ridge, 'curvature overflow')
    B = phi.new_zeros((phi.shape[1], y.shape[1]))
    trace = []

    def objective_grad(value):
        if charge:
            charge('head_objective_gradient')
        pred = _finite((design * value[:, genes].T).sum(1) + config.epsilon, 'prediction overflow')
        error = _finite(pred - target, 'residual overflow')
        objective = _finite(0.5 * (w * error.square()).sum() + 0.5 * config.ridge * value.square().sum(), 'objective overflow')
        contributions = _finite(design * (w * error)[:, None], 'gradient overflow')
        gradient = value * config.ridge
        gradient = gradient.index_add(1, genes, contributions.T)
        return objective, _finite(gradient, 'gradient overflow')

    status = 'MAX_STEPS'
    for iteration in range(config.max_steps):
        obj, grad = objective_grad(B)
        residual = _finite(torch.linalg.vector_norm(B - torch.clamp(B - grad, min=0)), 'projected residual')
        if bool((residual <= config.tolerance).detach()):
            status = 'CONVERGED'
            break
        accepted = False
        for trial in range(config.max_backtracks):
            if charge:
                charge('head_backtrack_trial')
            candidate = _finite(torch.clamp(B - grad / L, min=0), 'candidate overflow')
            candidate_obj, _ = objective_grad(candidate)
            delta = candidate - B
            majorizer = _finite(obj + (grad * delta).sum() + 0.5 * L * delta.square().sum(), 'majorizer overflow')
            accepted = bool(((candidate_obj <= majorizer) & (candidate_obj <= obj)).detach())
            trace.append({'iteration': iteration, 'trial': trial, 'accepted': accepted,
                          'L': float(L.detach()), 'objective': float(candidate_obj.detach())})
            if accepted:
                B = candidate
                break
            L = _finite(L * 2, 'backtracking curvature overflow')
        if not accepted:
            status = 'BACKTRACK_LIMIT'
            break
    objective, gradient = objective_grad(B)
    residual = _finite(torch.linalg.vector_norm(B - torch.clamp(B - gradient, min=0)), 'final projected residual')
    if bool((residual <= config.tolerance).detach()):
        status = 'CONVERGED'
    return HeadResult(B, objective, residual, status, trace)
