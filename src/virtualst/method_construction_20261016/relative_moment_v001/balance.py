"""Finite fixed-margin log balancing and its implicit, P-weighted derivative.

This CPU/float64 primitive accepts a positive rectangular table or a batch of
small tables. Margins are frozen probabilities, never empirical profiles fitted
inside this operation. No epsilon, renormalization, regularization, fallback or
differentiation through a finite number of Sinkhorn sweeps is used.

Ledger keys are ``balanced_calls`` (attempted individual table balances),
``balancing_sweeps`` (completed row/column update pairs), ``adjoint_solves``
(attempted dense, gauge-fixed small-table solves), ``balance_seconds``,
``solve_seconds`` and ``errors`` (failed public operations). A batch is one
time-capped operation, but charges each table/sweep/solve. Result.cost and error
receipts contain per-operation increments; the supplied dict accumulates them.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import MutableMapping

import torch


_KEYS = ("balanced_calls", "balancing_sweeps", "adjoint_solves",
         "balance_seconds", "solve_seconds", "errors")


@dataclass(frozen=True, slots=True)
class BalanceOptions:
    max_iterations: int = 500
    max_seconds: float = 1.0
    tolerance: float = 1e-10
    solve_tolerance: float = 1e-9

    def __post_init__(self):
        if (type(self.max_iterations) is not int or self.max_iterations < 1):
            raise ValueError("max_iterations must be a positive finite integer")
        for name in ("max_seconds", "tolerance", "solve_tolerance"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if self.tolerance >= 1 or self.solve_tolerance >= 1:
            raise ValueError("Numerical tolerances must be less than one")


@dataclass(frozen=True, slots=True)
class BalanceResult:
    P: torch.Tensor
    logP: torch.Tensor
    status: str
    residual: float
    sweeps: int
    cost: dict


class BalanceError(RuntimeError):
    """Fail-closed numerical/contract error with a plain, serializable receipt."""

    def __init__(self, message: str, receipt: dict):
        super().__init__(message)
        self.receipt = receipt


class _Failure(Exception):
    pass


class _Operation:
    def __init__(self, stage, options, ledger):
        self.start = time.perf_counter()
        self.stage = stage
        self.options = options
        self.ledger = ledger
        self.cost = {key: 0.0 if key.endswith("seconds") else 0 for key in _KEYS}
        self.residual = None
        if ledger is not None and not isinstance(ledger, MutableMapping):
            raise TypeError("ledger must be a mutable mapping or None")
        if ledger is not None:
            for key in _KEYS:
                ledger.setdefault(key, 0.0 if key.endswith("seconds") else 0)

    def charge(self, name, value=1):
        self.cost[name] += value
        if self.ledger is not None:
            self.ledger[name] += value

    def check_time(self):
        if time.perf_counter() - self.start > self.options.max_seconds:
            raise _Failure("Time cap exceeded; no result released")

    def finish(self):
        elapsed = time.perf_counter() - self.start
        self.charge("balance_seconds" if self.stage == "balance" else "solve_seconds", elapsed)
        return dict(self.cost)

    def error(self, error):
        self.charge("errors")
        cost = self.finish()
        return BalanceError(str(error), {"status": "FAILED_CLOSED", "stage": self.stage,
            "reason": str(error), "residual": self.residual, "cost": cost})


def _options(options):
    if options is None:
        return BalanceOptions()
    if type(options) is not BalanceOptions:
        raise TypeError("options must be BalanceOptions or None")
    return options


def _tensor(value, name):
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.float64 or value.device.type != "cpu":
            raise _Failure(f"{name} requires CPU torch.float64")
        result = value.detach()
    else:
        result = torch.tensor(value, dtype=torch.float64, device="cpu")
    if not bool(torch.isfinite(result).all()):
        raise _Failure(f"{name} must be finite")
    return result


def _inputs(table, r, s):
    table = _tensor(table, "table")
    if table.ndim not in (2, 3) or any(size == 0 for size in table.shape):
        raise _Failure("A nonempty 2D table or 3D edge batch is required")
    tables = table.unsqueeze(0) if table.ndim == 2 else table
    batch, rows, cols = tables.shape
    margins = []
    for name, value, size in (("r", r, rows), ("s", s, cols)):
        if isinstance(value, torch.Tensor) and value.requires_grad:
            raise _Failure("Margins must be frozen: requires_grad is forbidden")
        margin = _tensor(value, name)
        if margin.shape == (size,):
            margin = margin.unsqueeze(0).expand(batch, -1)
        elif table.ndim != 3 or margin.shape != (batch, size):
            raise _Failure(f"{name} shape must match its table axis and optional edge batch")
        if not bool((margin > 0).all()):
            raise _Failure("All margin entries must be strictly positive; no pseudocount")
        # This roundoff allowance is independent of the solver tolerance. Invalid
        # margins cannot be made valid by requesting a loose numerical solve.
        allowance = 32 * torch.finfo(torch.float64).eps * size
        if bool((torch.abs(margin.sum(dim=-1) - 1) > allowance).any()):
            raise _Failure("Margins must sum to one; no renormalization")
        margins.append(margin)
    return table, tables, margins[0], margins[1]


def _margin_residual(P, r, s):
    return max(float(torch.abs(P.sum(dim=-1) - r).max()),
               float(torch.abs(P.sum(dim=-2) - s).max()))


def _positive(P):
    if not bool(torch.isfinite(P).all()) or not bool((P > 0).all()):
        raise _Failure("Nonpositive/nonfinite probability or numerical underflow/overflow")


def balance_log(B, r, s, options=None, ledger=None) -> BalanceResult:
    """Balance detached log affinities; never release an unresolved table.

    Shared 1D margins or per-edge 2D margins are accepted for 3D B. All Tensor
    inputs require CPU float64; array-like inputs are copied to that type.
    ``sweeps`` sums completed table sweeps and ``residual`` is the maximum
    absolute row/column marginal mismatch. The last column potential is fixed
    to zero after every sweep. Returned tensors do not carry an iteration graph.
    """
    op = _Operation("balance", _options(options), ledger)
    try:
        with torch.no_grad():
            original, tables, rs, ss = _inputs(B, r, s)
            op.check_time()
            probabilities, logs = [], []
            worst = 0.0
            for matrix, row, col in zip(tables, rs, ss):
                op.charge("balanced_calls")
                alpha = torch.zeros_like(row)
                beta = torch.zeros_like(col)
                logrow, logcol = row.log(), col.log()
                for _ in range(op.options.max_iterations):
                    op.check_time()
                    alpha = logrow - torch.logsumexp(matrix + beta[None, :], dim=1)
                    beta = logcol - torch.logsumexp(matrix + alpha[:, None], dim=0)
                    shift = beta[-1].clone()
                    alpha = alpha + shift
                    beta = beta - shift
                    logP = matrix + alpha[:, None] + beta[None, :]
                    op.charge("balancing_sweeps")
                    if not bool(torch.isfinite(logP).all()):
                        raise _Failure("Nonfinite log probability during balancing")
                    P = logP.exp()
                    _positive(P)
                    op.residual = _margin_residual(P, row, col)
                    op.check_time()
                    if op.residual <= op.options.tolerance:
                        break
                else:
                    raise _Failure("Iteration cap reached with unresolved margin residual")
                probabilities.append(P)
                logs.append(logP)
                worst = max(worst, op.residual)
            P, logP = torch.stack(probabilities), torch.stack(logs)
            if original.ndim == 2:
                P, logP = P[0], logP[0]
            op.residual = worst
            op.check_time()  # Include validation, all tables and final assembly.
            cost = op.finish()
            return BalanceResult(P, logP, "CONVERGED", worst,
                                 cost["balancing_sweeps"], cost)
    except Exception as error:
        raise op.error(error) from error


def implicit_project(P, F, r, s, options=None, ledger=None) -> torch.Tensor:
    """Return dL/dB for arbitrary F=dL/dlogP at fixed margins.

    The gauge is b[-1]=0. The (rows+cols-1) system is solved only after the
    positive forward table passes its margin check. Ill-conditioning is rejected
    when cond(A)*float64_eps exceeds solve_tolerance; no ridge/pseudoinverse is
    used. Both the complete adjoint equations and projected row/column sums are
    checked at solve_tolerance relative to max(1, ||F||_1). Zero F returns zero
    without dropping a table or inventing a solve. This numerical operator is
    detached: higher-order autograd is outside this primitive's contract.
    """
    op = _Operation("solve", _options(options), ledger)
    try:
        with torch.no_grad():
            original, tables, rs, ss = _inputs(P, r, s)
            upstream = _tensor(F, "F")
            if upstream.shape != original.shape:
                raise _Failure("F must have exactly the same shape as P")
            upstream = upstream.unsqueeze(0) if upstream.ndim == 2 else upstream
            op.check_time()
            gradients = []
            for table, force, row, col in zip(tables, upstream, rs, ss):
                _positive(table)
                op.residual = _margin_residual(table, row, col)
                if op.residual > op.options.tolerance:
                    raise _Failure("Adjoint requires a converged forward table")
                if not bool(force.any()):
                    gradients.append(torch.zeros_like(force))
                    op.check_time()
                    continue
                rows, cols = table.shape
                A = torch.cat((
                    torch.cat((torch.diag(row), table[:, :-1]), dim=1),
                    torch.cat((table[:, :-1].T, torch.diag(col[:-1])), dim=1)), dim=0)
                rowforce, colforce = force.sum(dim=1), force.sum(dim=0)
                rhs = torch.cat((rowforce, colforce[:-1]))
                scale = max(1.0, float(force.abs().sum()))
                if not math.isfinite(scale) or not bool(torch.isfinite(rhs).all()):
                    raise _Failure("Nonfinite adjoint right-hand side")
                op.charge("adjoint_solves")
                condition = float(torch.linalg.cond(A))
                op.check_time()
                if (not math.isfinite(condition) or
                        condition * torch.finfo(torch.float64).eps > op.options.solve_tolerance):
                    raise _Failure("Ill-conditioned gauge-fixed adjoint system")
                solution = torch.linalg.solve(A, rhs)
                a = solution[:rows]
                b = torch.cat((solution[rows:], torch.zeros(1, dtype=torch.float64)))
                gradient = force - table * (a[:, None] + b[None, :])
                residual = max(float((A @ solution - rhs).abs().max()),
                    float((row * a + table @ b - rowforce).abs().max()),
                    float((table.T @ a + col * b - colforce).abs().max()),
                    float(gradient.sum(dim=0).abs().max()),
                    float(gradient.sum(dim=1).abs().max()))
                if not bool(torch.isfinite(gradient).all()) or not math.isfinite(residual):
                    raise _Failure("Nonfinite implicit gradient")
                if residual > op.options.solve_tolerance * scale:
                    raise _Failure("Inaccurate adjoint equations or nonzero projected margins")
                gradients.append(gradient)
                op.check_time()
            result = torch.stack(gradients)
            if original.ndim == 2:
                result = result[0]
            op.check_time()
            op.finish()
            return result
    except Exception as error:
        raise op.error(error) from error


class _BalancedLogProbability(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, r, s, options, ledger):
        result = balance_log(B, r, s, options, ledger)
        # Freeze independent copies: caller mutation of nuisance inputs cannot
        # change the mathematical backward of this already-computed logP.
        ctx.save_for_backward(result.P.clone(), _tensor(r, "r").clone(),
                              _tensor(s, "s").clone())
        ctx.options, ctx.ledger = options, ledger
        return result.logP

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, F):
        P, r, s = ctx.saved_tensors
        return implicit_project(P, F, r, s, ctx.options, ctx.ledger), None, None, None, None


def balanced_log_probability(B, r, s, options=None, ledger=None) -> torch.Tensor:
    """Autograd logP with a converged detached forward and implicit backward.

    B must be a CPU float64 Tensor. Margins cannot require gradients. Finite
    differences of arbitrary weighted logP losses, not just product CE, are the
    derivative contract. Second derivatives are deliberately unsupported.
    """
    if not isinstance(B, torch.Tensor):
        raise TypeError("Autograd B must be a torch.Tensor")
    return _BalancedLogProbability.apply(B, r, s, _options(options), ledger)
