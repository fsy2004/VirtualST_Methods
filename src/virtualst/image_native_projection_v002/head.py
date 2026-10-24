"""New finite Gram route with native predicates; only B has a promised VJP.

Reported objective/residual and trace are nondifferentiable diagnostics.
Caller-owned charge exceptions propagate, so budget exhaustion cannot succeed.
"""
import math
import torch
from ..image_native_projection_v001.head import HeadConfig, HeadResult
from .stats import compile_stats, native_evaluate


def _finite(x, name):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError(name)
    return x


def solve_head(phi, y, mask, weights, config=HeadConfig(), *, row_block=32, charge=None):
    if (not math.isfinite(config.epsilon) or config.epsilon <= 0
            or not math.isfinite(config.ridge) or config.ridge <= 0
            or not math.isfinite(config.tolerance) or config.tolerance < 0
            or not isinstance(config.max_steps, int) or config.max_steps < 0
            or not isinstance(config.max_backtracks, int) or config.max_backtracks < 1):
        raise ValueError('invalid head configuration')
    raw, r, c = compile_stats(phi, y, mask, weights, epsilon=config.epsilon,
                              row_block=row_block, charge=charge)
    H = _finite(.5 * (raw + raw.transpose(1, 2)), 'symmetrization overflow')
    L = phi.new_zeros(())
    for g in range(y.shape[1]):
        L = _finite(L + torch.trace(H[g]), 'trace accumulation overflow')
    L = _finite(L + config.ridge, 'curvature overflow')
    # Zero connection keeps a valid zero VJP even when no iteration is taken.
    B = r * 0
    trace = []
    status = 'MAX_STEPS'

    def evaluate(value):
        with torch.no_grad():
            q, ng = native_evaluate(phi, y, mask, weights, value,
                                   epsilon=config.epsilon, ridge=config.ridge,
                                   row_block=row_block, charge=charge)
            z = _finite(value - ng, 'native projected step overflow')
            res = _finite(torch.linalg.vector_norm(value - torch.clamp(z, min=0)),
                          'native projected residual overflow')
        return q, res

    for iteration in range(config.max_steps):
        q, residual = evaluate(B)
        stop_margin = config.tolerance - float(residual)
        if stop_margin >= 0:
            trace.append(dict(iteration=iteration, trial=None, accepted=False,
                              L=float(L.detach()), Q=float(q), stop_margin=stop_margin,
                              majorization_margin=None, decrease_margin=None,
                              clamp_zero_proximity=None, stopped=True))
            status = 'CONVERGED'
            break
        if charge is not None:
            charge('head_gram_gradient')
        G = _finite(torch.stack([(H[g] @ B[:, g] - r[:, g])
                                  + config.ridge * B[:, g]
                                  for g in range(y.shape[1])], dim=1), 'Gram gradient overflow')
        accepted = False
        for trial in range(config.max_backtracks):
            if charge is not None:
                charge('head_backtrack_trial')
            Z = _finite(B - G / L, 'step overflow')
            candidate = _finite(torch.clamp(Z, min=0), 'candidate overflow')
            cq, _ = evaluate(candidate)
            with torch.no_grad():
                delta = _finite(candidate - B, 'delta overflow')
                majorizer = _finite(q + (G * delta).sum()
                                    + .5 * L * delta.square().sum(), 'majorizer overflow')
                mm = _finite(majorizer - cq, 'majorization margin overflow')
                dm = _finite(q - cq, 'decrease margin overflow')
                accepted = bool((cq <= majorizer) & (cq <= q))
                proximity = float(Z.abs().min()) if Z.numel() else None
            trace.append(dict(iteration=iteration, trial=trial, accepted=accepted,
                              L=float(L.detach()), Q=float(cq), objective=float(cq),
                              stop_margin=stop_margin, majorization_margin=float(mm),
                              decrease_margin=float(dm), clamp_zero_proximity=proximity))
            if accepted:
                B = candidate
                break
            L = _finite(L * 2, 'backtracking curvature overflow')
        if not accepted:
            status = 'BACKTRACK_LIMIT'
            break
    objective, residual = evaluate(B)
    if bool(residual <= config.tolerance):
        status = 'CONVERGED'
    return HeadResult(B, objective, residual, status, trace)
