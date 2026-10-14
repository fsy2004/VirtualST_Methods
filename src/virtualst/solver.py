"""Count-moment roots, untied monotone controls and implicit differentiation.

No dense NK-by-NK matrix is formed. Numerical failures are explicit; residual
bounds refer to the model root, not biological prediction error.
"""
from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch.autograd.function import once_differentiable


class SolveFailure(RuntimeError):
    """The requested numerical root/adjoint was not obtained."""


@dataclass(frozen=True)
class SolverOptions:
    atol: float = 1e-9
    rtol: float = 1e-7
    newton_steps: int = 30
    linear_rtol: float = 1e-7
    linear_atol: float = 1e-12
    gmres_steps: int = 100
    restart: int = 20
    backtracks: int = 24
    armijo: float = 1e-4
    precondition: bool = True

    def __post_init__(self):
        for name in ('atol', 'rtol', 'linear_rtol', 'linear_atol'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'invalid {name}')
        if self.atol + self.rtol <= 0 or not 0 < self.linear_rtol < 1:
            raise ValueError('positive root tolerance and linear_rtol in (0,1) required')
        if min(self.newton_steps, self.gmres_steps, self.restart, self.backtracks) < 1:
            raise ValueError('work limits must be positive')
        if not 0 < self.armijo < 1:
            raise ValueError('invalid Armijo constant')


def _norm(x):
    value = float(torch.linalg.vector_norm(x).detach())
    if not math.isfinite(value):
        raise SolveFailure('nonfinite vector norm; no convergence claim')
    return value


def _rate(log_mean):
    if not torch.isfinite(log_mean).all():
        raise SolveFailure('nonfinite log mean')
    if float(log_mean.max().detach()) >= math.log(torch.finfo(log_mean.dtype).max) - 2:
        raise SolveFailure('count exponential outside representable range; not clipped')
    return log_mean.exp()


def _probability(logit):
    if not torch.isfinite(logit).all():
        raise SolveFailure('nonfinite softplus argument')
    return logit.sigmoid()


def _validate_geometry(geometry):
    if geometry not in ('count', 'softplus'):
        raise ValueError('geometry must be count or softplus')


def _local_curvature(z, loading, beta, geometry):
    _validate_geometry(geometry)
    argument = z @ loading.T + beta
    if geometry == 'count':
        return _rate(argument)
    probability = _probability(argument)
    return probability * (1 - probability)


def spatial_apply(z, edges, conductance):
    """Undirected diagonal-block graph Laplacian; one row per edge."""
    out = torch.zeros_like(z)
    if edges.numel():
        i, j = edges.unbind(1)
        flux = conductance * (z[i] - z[j])
        out = out.index_add(0, i, flux).index_add(0, j, -flux)
    return out


def count_residual(z, drive, loading, beta, conductance, skew, mu, alpha, edges,
                   *, centered=True, geometry='count'):
    """Common root; softplus uses independent directions/offsets as loading/beta."""
    _validate_geometry(geometry)
    change = z @ loading.T
    if geometry == 'softplus':
        moments = _probability(beta + change)
        if centered:
            moments = moments - _probability(beta)
    elif centered:
        # Stable exp(beta+change)-exp(beta), including change=0 gradients.
        # Multiplying change*phi first avoids large*large intermediate overflow.
        magnitude = change.abs()
        denominator = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude))
        phi = -torch.expm1(-magnitude) / denominator
        phi = torch.where(magnitude > 0, phi, torch.ones_like(phi))
        moments = _rate(torch.maximum(beta + change, beta)) * (change * phi)
    else:
        moments = _rate(change + beta)
    out = mu * z + (moments * alpha) @ loading
    out = out + spatial_apply(z, edges, conductance) + z @ skew.T - drive
    if not torch.isfinite(out).all():
        raise SolveFailure(f'nonfinite {geometry} residual')
    return out


def jacobian_apply(v, z, loading, beta, conductance, skew, mu, alpha, edges,
                   *, transpose=False, geometry='count'):
    rates = _local_curvature(z, loading, beta, geometry)
    out = mu * v + ((v @ loading.T) * rates * alpha) @ loading
    out = out + spatial_apply(v, edges, conductance)
    return out + (v @ skew if transpose else v @ skew.T)


def _preconditioner(z, loading, beta, conductance, mu, alpha, edges, enabled,
                    *, geometry='count'):
    _validate_geometry(geometry)
    if not enabled:
        return lambda v: v
    n, k = z.shape
    rates = _local_curvature(z, loading, beta, geometry) * alpha
    blocks = torch.einsum('ng,gk,gl->nkl', rates, loading, loading)
    diagonal = torch.ones_like(z) * mu
    if edges.numel():
        i, j = edges.unbind(1)
        diagonal = diagonal.index_add(0, i, conductance).index_add(0, j, conductance)
    blocks = blocks + torch.diag_embed(diagonal)
    chol, info = torch.linalg.cholesky_ex(blocks)
    if torch.any(info != 0) or not torch.isfinite(chol).all():
        raise SolveFailure('local SPD preconditioner factorization failed')
    return lambda v: torch.cholesky_solve(v.reshape(n, k, 1), chol).reshape_as(v)


def gmres(apply: Callable, rhs, precondition: Callable, *, rtol, atol,
          max_steps, restart):
    """Restarted right-preconditioned GMRES with true residual acceptance.

    Two modified Gram-Schmidt passes; preconditioning changes the numerical
    coordinates, never the residual contract. Also valid for nonsymmetric J^T.
    """
    x = torch.zeros_like(rhs)
    tolerance = atol + rtol * _norm(rhs)
    if not math.isfinite(tolerance):
        raise SolveFailure('nonfinite GMRES tolerance')
    steps, matvecs = 0, 0
    while steps < max_steps:
        residual = rhs - apply(x)
        matvecs += 1
        size = _norm(residual)
        if size <= tolerance:
            return x, dict(converged=True, iterations=steps, matvecs=matvecs,
                           residual=size, tolerance=tolerance)
        width = min(restart, max_steps - steps, rhs.numel())
        basis, directions = [residual / size], []
        h = rhs.new_zeros((width + 1, width))
        target = rhs.new_zeros(width + 1)
        target[0] = size
        candidate = x
        for j in range(width):
            direction = precondition(basis[j])
            directions.append(direction)
            w = apply(direction)
            matvecs += 1
            before = _norm(w)
            for _ in range(2):
                for i in range(j + 1):
                    projection = (basis[i] * w).sum()
                    h[i, j] += projection
                    w = w - projection * basis[i]
            next_size = _norm(w)
            h[j + 1, j] = next_size
            coefficients = torch.linalg.lstsq(h[:j+2, :j+1], target[:j+2]).solution
            candidate = x + sum(c * d for c, d in zip(coefficients, directions))
            true_residual = _norm(rhs - apply(candidate))
            matvecs += 1
            steps += 1
            if not math.isfinite(true_residual):
                raise SolveFailure('nonfinite GMRES residual')
            if true_residual <= tolerance:
                return candidate, dict(converged=True, iterations=steps,
                                       matvecs=matvecs, residual=true_residual,
                                       tolerance=tolerance)
            breakdown = next_size <= torch.finfo(rhs.dtype).eps * max(1., before)
            if breakdown:
                break
            basis.append(w / next_size)
        x = candidate
    residual = _norm(rhs - apply(x))
    return x, dict(converged=residual <= tolerance, iterations=steps,
                   matvecs=matvecs + 1, residual=residual, tolerance=tolerance)


def _validate(drive, loading, beta, conductance, skew, mu, alpha, edges):
    if drive.ndim != 2 or loading.ndim != 2 or min(drive.shape) < 1:
        raise ValueError('drive N,K and loading M,K required')
    n, k = drive.shape
    m = len(loading)
    if m < 1 or loading.shape[1] != k or beta.shape != (n, m):
        raise ValueError('anchor loading/beta dimensions differ')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype != torch.long:
        raise ValueError('edges must be E,2 int64')
    if conductance.shape != (len(edges), k) or skew.shape != (k, k):
        raise ValueError('edge/skew dimensions differ')
    if alpha.shape != (m,) or mu.numel() != 1:
        raise ValueError('alpha M and scalar mu required')
    tensors = (drive, loading, beta, conductance, skew, mu, alpha)
    if drive.dtype not in (torch.float32, torch.float64):
        raise ValueError('float32 or float64 required')
    if any(t.dtype != drive.dtype or t.device != drive.device for t in tensors):
        raise ValueError('floating tensor dtype/device mismatch')
    if edges.device != drive.device or any(not torch.isfinite(t).all() for t in tensors):
        raise ValueError('nonfinite coefficients or edge device mismatch')
    if float(mu) <= 0 or torch.any(alpha < 0) or torch.any(conductance < 0):
        raise ValueError('mu>0 and nonnegative count/edge weights required')
    if not torch.equal(skew, -skew.T):
        raise ValueError('skew must be antisymmetric and fixed during the solve')
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= n
                          or torch.any(edges[:, 0] == edges[:, 1])):
        raise ValueError('invalid edge indices')


def _forward_solve(drive, loading, beta, conductance, skew, mu, alpha, edges,
                   options, centered, geometry):
    z = torch.zeros_like(drive)
    args = (drive, loading, beta, conductance, skew, mu, alpha, edges)
    residual = count_residual(z, *args, centered=centered, geometry=geometry)
    initial = _norm(residual)
    tolerance = options.atol + options.rtol * initial
    if not math.isfinite(tolerance):
        raise SolveFailure('nonfinite root tolerance')
    history = []
    for step in range(options.newton_steps + 1):
        size = _norm(residual)
        if size <= tolerance:
            return z, dict(converged=True, newton_steps=step, residual=size,
                           tolerance=tolerance, state_error_bound=size/float(mu),
                           initial_residual=initial, history=history,
                           preconditioned=options.precondition, centered=centered,
                           geometry=geometry)
        if step == options.newton_steps:
            break
        pre = _preconditioner(z, loading, beta, conductance, mu, alpha, edges,
                              options.precondition, geometry=geometry)
        apply = lambda v: jacobian_apply(v, z, loading, beta, conductance,
                                         skew, mu, alpha, edges, geometry=geometry)
        direction, linear = gmres(apply, -residual, pre,
                                 rtol=options.linear_rtol, atol=options.linear_atol,
                                 max_steps=options.gmres_steps, restart=options.restart)
        newton_usable = linear['converged'] and linear['residual'] < size
        accepted = False
        for kind in (('newton', 'residual') if newton_usable else ('residual',)):
            if kind == 'residual':
                # r^T J r >= mu||r||^2; -r is a residual-merit descent
                # direction even with skew. -P^-1 r need not be one.
                direction = -residual
            derivative = 2 * float(((residual / size) * (apply(direction) / size)).sum())
            if not math.isfinite(derivative) or derivative >= 0:
                continue
            damping = 1.
            for backtrack in range(options.backtracks):
                trial = z + damping * direction
                try:
                    trial_residual = count_residual(trial, *args, centered=centered,
                                                    geometry=geometry)
                    trial_size = _norm(trial_residual)
                except SolveFailure:
                    trial_size = math.inf
                if trial_size / size <= math.sqrt(max(0., 1 + options.armijo * damping * derivative)):
                    accepted = True
                    break
                damping *= .5
            if accepted:
                break
        if not accepted:
            raise SolveFailure('Newton residual line search exhausted; no root returned')
        history.append(dict(residual=size, step=damping, linear=linear,
                            backtracks=backtrack, direction=kind))
        z, residual = trial, trial_residual
    raise SolveFailure(f'Newton work limit: residual={size}, tolerance={tolerance}')


class _ImplicitCountRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, loading, beta, conductance, skew, mu, alpha, edges,
                options, centered, geometry, report):
        _validate(drive, loading, beta, conductance, skew, mu, alpha, edges)
        z, diagnostics = _forward_solve(drive, loading, beta, conductance, skew,
                                       mu, alpha, edges, options, centered, geometry)
        ctx.save_for_backward(z, drive, loading, beta, conductance, skew, mu, alpha, edges)
        ctx.options, ctx.centered, ctx.report = options, centered, report
        ctx.geometry = geometry
        report.update(diagnostics)
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_z):
        z, drive, loading, beta, conductance, skew, mu, alpha, edges = ctx.saved_tensors
        o = ctx.options
        with torch.no_grad():
            pre = _preconditioner(z, loading, beta, conductance, mu, alpha,
                                  edges, o.precondition, geometry=ctx.geometry)
            apply = lambda v: jacobian_apply(v, z, loading, beta, conductance,
                                             skew, mu, alpha, edges, transpose=True,
                                             geometry=ctx.geometry)
            adjoint, diag = gmres(apply, grad_z, pre, rtol=o.linear_rtol,
                                  atol=o.linear_atol, max_steps=o.gmres_steps,
                                  restart=o.restart)
            ctx.report['adjoint'] = diag
            diag['fixed_state_error_bound'] = diag['residual'] / float(mu)
            if not diag['converged']:
                raise SolveFailure(f'adjoint work limit: {diag}')
        original = (drive, loading, beta, conductance, skew, mu, alpha)
        active_indices = [i for i in range(7) if ctx.needs_input_grad[i]]
        gradients = [None] * 12
        if active_indices:
            with torch.enable_grad():
                copies = [t.detach().requires_grad_(i in active_indices)
                          for i, t in enumerate(original)]
                residual = count_residual(z.detach(), *copies, edges,
                                          centered=ctx.centered, geometry=ctx.geometry)
                partials = (torch.autograd.grad(residual,
                    [copies[i] for i in active_indices], grad_outputs=-adjoint,
                    allow_unused=True) if residual.requires_grad else [None] * len(active_indices))
            for i, value in zip(active_indices, partials):
                gradients[i] = torch.zeros_like(original[i]) if value is None else value
        return tuple(gradients)


def solve_count_state(drive, loading, beta, conductance, skew, mu, alpha, edges,
                      *, options=None, centered=True, geometry='count'):
    """Return the common state and forward/adjoint diagnostics.

    Centered form uses b_total=drive+Q^T(alpha*exp(beta)); the original uncentered
    equation is available for exact equivalence checks. geometry='softplus' is
    an untied generic monotone control: loading/beta are independent directions
    and offsets, with sigmoid moment differences and logistic curvature. Its
    output count decoder belongs to the caller, not this state geometry.
    First-order gradients only; coefficients are fixed with respect to z.
    """
    report = {}
    z = _ImplicitCountRoot.apply(drive, loading, beta, conductance, skew, mu,
                                alpha, edges, options or SolverOptions(), centered,
                                geometry, report)
    return z, report
