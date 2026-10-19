"""Schur-profiled precision and a finite, differentiable response PCG solver.

Ordinary solves unroll the actual finite arithmetic and detach only stopping
decisions. These gradients are not claimed to be exact inverse derivatives.
No dense Q or K is built on that path. A general exactly zero RHS needs a
separate first-order treatment, because early-stop zeros lose derivatives.
"""
from __future__ import annotations

import math
import time
import torch

from .operator import _float64, _checked_blocks, _apply, _adjoint

ZERO_RHS_DENSE_LIMIT = 128


def _scalar(value, name, device):
    _float64(value, name, device=device)
    if value.ndim != 0 or not bool(value.detach() > 0):
        raise ValueError('Positive scalar float64 ' + name + ' required')


def _profile_inputs(omega, nuisance, gamma):
    _float64(omega, 'omega')
    _float64(nuisance, 'nuisance', device=omega.device)
    if omega.ndim != 2 or any(d < 1 for d in omega.shape) or not bool((omega.detach() > 0).all()):
        raise ValueError('Strictly positive omega[N,m] required')
    if nuisance.ndim != 3 or tuple(nuisance.shape[:2]) != tuple(omega.shape):
        raise ValueError('nuisance[N,m,q] must use the complete response roster')
    _scalar(gamma, 'gamma', omega.device)


class _ProfilePrecision:
    def __init__(self, omega, nuisance, gamma):
        self.omega, self.nuisance, self.gamma = omega, nuisance, gamma
        self.n, self.m = omega.shape
        self.q = nuisance.shape[2]
        self.design = nuisance.reshape(-1, self.q) if self.q else nuisance.reshape(omega.numel(), 0)
        self.weight = omega.reshape(-1)
        if self.q:
            gram = self.design.T @ (self.weight[:, None] * self.design)
            gram = gram + gamma * torch.eye(self.q, dtype=omega.dtype, device=omega.device)
            self.factor = torch.linalg.cholesky(gram)
        else:
            self.factor = None

    def __call__(self, v):
        multiple = v.ndim == 3
        flat = v.reshape(self.n*self.m, v.shape[2] if multiple else 1)
        weighted = self.weight[:, None] * flat
        if self.q:
            rhs = self.design.T @ weighted
            fitted = torch.cholesky_solve(rhs, self.factor)
            weighted = weighted - self.weight[:, None] * (self.design @ fitted)
        else:
            # Keep the mathematically zero parameter derivatives available.
            weighted = weighted + 0. * (self.nuisance.sum() + self.gamma)
        return weighted.reshape(v.shape)


def profile_precision(v, omega, nuisance, gamma):
    """Apply Q=Omega-Omega N(N^T Omega N+gamma I)^-1 N^T Omega.

The only factorized matrix is q×q. A trailing T axis is a collection of RHS
vectors on the same full slide, not a batch of independent slides.
    """
    _profile_inputs(omega, nuisance, gamma)
    _float64(v, 'v', device=omega.device)
    if v.ndim not in (2, 3) or tuple(v.shape[:2]) != tuple(omega.shape) or (v.ndim == 3 and v.shape[2] < 1):
        raise ValueError('v[N,m] or v[N,m,T] must match omega')
    return _ProfilePrecision(omega, nuisance, gamma)(v)


def _norm(v):
    return float(torch.linalg.vector_norm(v.detach()).cpu())


def solve_response(self_blocks, edge_blocks, graph, r, omega, nuisance, lambda_, gamma,
        *, max_iterations, rtol, atol, deadline=math.inf):
    """Return full-slide z and a plain finite-work/residual report.

The ridge/weighted-block diagonal is a positive differentiable preconditioner.
Each accepted PCG proposal is checked by a fresh Kz, so the reported residual
is b-Kz rather than only the recursive CG residual. A deadline can roll back
an unverified proposal to the last verified candidate. Incomplete candidates
must not be used as model output or differentiated as a completed inverse.

At exactly A=0, b/lambda has the exact primal and correct first derivative.
For A!=0,b=0, a differentiable dense K solve is allowed only for NK<=128;
its storage/factorization are disclosed. Larger cases are incomplete even
though the zero primal residual alone would pass: its derivative is unresolved.
    """
    n, m, k, receiver, sender = _checked_blocks(self_blocks, edge_blocks, graph)
    for value, name in ((r, 'r'), (omega, 'omega'), (nuisance, 'nuisance')):
        _float64(value, name, device=self_blocks.device)
    if tuple(r.shape) != (n, m) or tuple(omega.shape) != (n, m):
        raise ValueError('r and omega must have full-slide shape [N,m]')
    _profile_inputs(omega, nuisance, gamma)
    _scalar(lambda_, 'lambda_', self_blocks.device)
    if type(max_iterations) is not int or not 0 <= max_iterations <= 1000000:
        raise ValueError('Finite nonnegative integer iteration budget required')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (rtol, atol)) or rtol+atol == 0:
        raise ValueError('Finite nonnegative tolerances, at least one positive, required')
    if type(deadline) not in (int, float) or math.isnan(deadline):
        raise ValueError('Numeric cooperative deadline required')
    e, d, q = receiver.numel(), n*k, nuisance.shape[2]
    costs = dict(response_forward_calls=0, response_adjoint_calls=0,
        precision_calls=0, matvec_calls=0, schur_cholesky_solve_calls=0,
        schur_cholesky_factorizations=0,
        schur_factorization_order=q, schur_factor_elements=q*q,
        dense_k_factorizations=0, dense_k_assembly_columns=0, dense_k_elements=0,
        dense_k_column_cache_elements=0, dense_basis_vector_elements=0,
        dense_basis_elements_constructed=0, attempted_iterations=0,
        self_block_elements=n*m*k, cached_edge_block_elements=e*m*k,
        forward_or_adjoint_multiply_terms_per_call=(n+e)*m*k,
        precision_design_multiply_terms_per_rhs=2*n*m*q,
        preconditioner_elements=0,
        dense_storage_disclosure='stacked K plus cached columns and basis vectors; autograd retains intermediates; internal solve workspace unmeasured',
        response_block_construction='outside solver; charge operator.construction_costs separately',
        backward_work='not executed or counted in forward report; finite autograd graph retains iteration intermediates')
    started = time.monotonic()
    # Connected placeholder used only when no RHS can be computed in time.
    connected_zero = sum((value*0.).sum() for value in
        (self_blocks, edge_blocks, r, omega, nuisance, lambda_, gamma))
    z = self_blocks.new_zeros((n, k)) + connected_zero
    residual_norm = tolerance = None
    iterations = 0

    def expired():
        return time.monotonic() >= deadline

    def report(complete, reason, method):
        return dict(complete=bool(complete), reason=reason, iterations=iterations,
            max_iterations=max_iterations, residual_norm=residual_norm,
            primal_residual_norm=residual_norm, residual_kind='fresh_b_minus_Kz' if residual_norm is not None else 'unavailable',
            tolerance=tolerance, rtol=float(rtol), atol=float(atol),
            error_bound=None if residual_norm is None else residual_norm/float(lambda_.detach().cpu()),
            error_bound_interpretation='numerical ||z-z_exact||<=||b-Kz||/lambda in exact arithmetic',
            gradient_method=method, stopping_decisions_detached=True,
            higher_order_derivative_guarantee=False,
            zero_rhs_dense_limit=ZERO_RHS_DENSE_LIMIT,
            preconditioner='lambda_plus_weighted_squared_blocks_diagonal',
            elapsed_seconds=time.monotonic()-started, costs=dict(costs))

    if expired():
        return z, report(False, 'deadline_before_profile', 'incomplete_do_not_differentiate')
    try:
        precision = _ProfilePrecision(omega, nuisance, gamma)
    except torch.linalg.LinAlgError:
        costs['schur_cholesky_factorizations'] = int(q > 0)
        return z, report(False, 'schur_factorization_failed', 'incomplete_do_not_differentiate')
    costs['schur_cholesky_factorizations'] = int(q > 0)

    def apply(v):
        costs['response_forward_calls'] += 1
        return _apply(self_blocks, edge_blocks, receiver, sender, v)

    def adjoint(v):
        costs['response_adjoint_calls'] += 1
        return _adjoint(self_blocks, edge_blocks, receiver, sender, v)

    def profiled(v):
        costs['precision_calls'] += 1
        costs['schur_cholesky_solve_calls'] += int(q > 0)
        return precision(v)

    def matvec(v):
        costs['matvec_calls'] += 1
        return adjoint(profiled(apply(v))) + lambda_*v

    if expired():
        return z, report(False, 'deadline_after_profile', 'incomplete_do_not_differentiate')
    b = adjoint(profiled(r))
    bnorm = _norm(b)
    residual_norm = bnorm  # K*0=0 exactly; no extra matvec is needed.
    tolerance = max(float(atol), float(rtol)*bnorm)
    if not math.isfinite(bnorm):
        residual_norm = tolerance = None
        return z, report(False, 'nonfinite_rhs', 'incomplete_do_not_differentiate')
    z = b*0.
    if expired():
        return z, report(False, 'deadline_after_rhs', 'incomplete_do_not_differentiate')
    zero_rhs = bool((b.detach() == 0).all())
    zero_operator = bool((self_blocks.detach() == 0).all()) and bool((edge_blocks.detach() == 0).all())
    if zero_operator:
        z = b/lambda_
        # Only at A=0: dK=0 to first order and K=lambda*I, so this branch
        # retains dz/dA=Q*r/lambda, including the potentially nonzero term.
        complete = not expired()
        return z, report(complete, 'exact_zero_operator' if complete else 'deadline_zero_operator',
            'exact_zero_operator_first_order' if complete else 'incomplete_do_not_differentiate')
    if zero_rhs:
        if d > ZERO_RHS_DENSE_LIMIT:
            return z, report(False, 'zero_rhs_gradient_dense_limit', 'incomplete_do_not_differentiate')
        columns = []
        costs['dense_basis_vector_elements'] = d
        for j in range(d):
            if expired():
                return z, report(False, 'deadline_zero_rhs_assembly', 'incomplete_do_not_differentiate')
            basis = self_blocks.new_zeros(d)
            basis[j] = 1.
            columns.append(matvec(basis.reshape(n, k)).reshape(-1))
            costs['dense_k_assembly_columns'] += 1
            costs['dense_k_column_cache_elements'] += d
            costs['dense_basis_elements_constructed'] += d
        if expired():
            return z, report(False, 'deadline_zero_rhs_factorization', 'incomplete_do_not_differentiate')
        dense_k = torch.stack(columns, dim=1)
        costs['dense_k_elements'] = d*d
        costs['dense_k_factorizations'] = 1
        try:
            proposal = torch.linalg.solve(dense_k, b.reshape(-1)).reshape(n, k)
        except torch.linalg.LinAlgError:
            return z, report(False, 'zero_rhs_dense_solve_failed', 'incomplete_do_not_differentiate')
        if expired():
            return z, report(False, 'deadline_zero_rhs_verification', 'incomplete_do_not_differentiate')
        true_residual = b-matvec(proposal)
        z, residual_norm = proposal, _norm(true_residual)
        complete = math.isfinite(residual_norm) and residual_norm <= tolerance and not expired()
        return z, report(complete, 'exact_zero_rhs_dense' if complete else 'zero_rhs_dense_residual_or_deadline',
            'differentiable_dense_zero_rhs' if complete else 'incomplete_do_not_differentiate')
    if residual_norm <= tolerance:
        complete = not expired()
        return z, report(complete, 'initial_tolerance' if complete else 'deadline_initial_tolerance',
            'actual_finite_unrolled_pcg' if complete else 'incomplete_do_not_differentiate')
    diagonal = lambda_ + torch.einsum('nmk,nm->nk', self_blocks.square(), omega)
    edge_diagonal = torch.einsum('emk,em->ek', edge_blocks.square(), omega.index_select(0, receiver))
    diagonal = diagonal.index_add(0, sender, edge_diagonal)
    costs['preconditioner_elements'] = d
    if not bool(torch.isfinite(diagonal.detach()).all()) or not bool((diagonal.detach() > 0).all()):
        return z, report(False, 'invalid_preconditioner', 'incomplete_do_not_differentiate')
    residual = b
    preconditioned = residual/diagonal
    direction = preconditioned
    pairing = (residual*preconditioned).sum()
    for _ in range(max_iterations):
        if expired():
            return z, report(False, 'deadline', 'incomplete_do_not_differentiate')
        costs['attempted_iterations'] += 1
        product = matvec(direction)
        denominator = (direction*product).sum()
        if not bool(torch.isfinite(denominator.detach())) or not bool(denominator.detach() > 0):
            return z, report(False, 'nonpositive_or_nonfinite_curvature', 'incomplete_do_not_differentiate')
        if not bool(torch.isfinite(pairing.detach())) or not bool(pairing.detach() > 0):
            return z, report(False, 'zero_or_nonfinite_direction', 'incomplete_do_not_differentiate')
        step = pairing/denominator
        proposal = z + step*direction
        next_residual = residual-step*product
        if expired():
            return z, report(False, 'deadline_before_proposal_verification', 'incomplete_do_not_differentiate')
        actual_residual = b-matvec(proposal)
        actual_norm = _norm(actual_residual)
        if not math.isfinite(actual_norm) or not bool(torch.isfinite(proposal.detach()).all()):
            return z, report(False, 'nonfinite_proposal', 'incomplete_do_not_differentiate')
        z, residual_norm = proposal, actual_norm
        iterations += 1
        if expired():
            return z, report(False, 'deadline_after_proposal_verification', 'incomplete_do_not_differentiate')
        if actual_norm <= tolerance:
            return z, report(True, 'residual_tolerance', 'actual_finite_unrolled_pcg')
        preconditioned = next_residual/diagonal
        next_pairing = (next_residual*preconditioned).sum()
        if not bool(torch.isfinite(next_pairing.detach())) or not bool(next_pairing.detach() > 0):
            return z, report(False, 'zero_direction_before_tolerance', 'incomplete_do_not_differentiate')
        direction = preconditioned + (next_pairing/pairing)*direction
        residual, pairing = next_residual, next_pairing
    return z, report(False, 'iteration_budget', 'actual_finite_unrolled_pcg_incomplete')
