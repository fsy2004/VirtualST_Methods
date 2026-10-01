"""REG-R1 correctness package: fixed binomial registration estimators.

Public features are [patient, shift, native_site, descriptor]. Counts and
totals enter fitting only. Predictions use the supplied image/metadata prior,
never fit responsibilities. Binomial combinatorial constants are omitted by
default because they do not depend on the shift or field parameters.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("joint", "site_mixture", "expected_log", "mean_field", "native", "MAP")


def _tensor(value: Any) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
    result = torch.as_tensor(value, dtype=torch.float64, device="cpu")
    if not torch.isfinite(result).all().item():
        raise ValueError("Inputs must be finite CPU float64-compatible values")
    return result


def _prior(prior: Any, patients: int, shifts: int) -> torch.Tensor:
    rho = _tensor(prior)
    if rho.shape != (patients, shifts):
        raise ValueError("prior must have shape [P,K]")
    if (rho < 0).any().item() or not torch.allclose(rho.sum(1), torch.ones(patients, dtype=torch.float64), atol=1e-12, rtol=1e-12):
        raise ValueError("prior must be nonnegative and sum to one per patient")
    return rho


def _count_inputs(logits: Any, counts: Any, totals: Any):
    z, c, l = _tensor(logits), _tensor(counts), _tensor(totals)
    if z.ndim != 3 or min(z.shape) < 1:
        raise ValueError("logits must have shape [P,K,N] with positive dimensions")
    if c.shape != (z.shape[0], z.shape[2]) or l.shape != c.shape:
        raise ValueError("counts and totals must have shape [P,N]")
    if (c < 0).any().item() or (l < c).any().item() or not torch.equal(c, c.round()) or not torch.equal(l, l.round()):
        raise ValueError("counts/totals must be nonnegative integers with counts <= totals")
    return z, c, l


def binomial_log_likelihood(logits: Any, counts: Any, totals: Any,
                            include_constant: bool = False) -> torch.Tensor:
    """Stable per-site log likelihood [P,K,N]; zero-total sites contribute 0."""
    z, c, l = _count_inputs(logits, counts, totals)
    ell = c[:, None]*F.logsigmoid(z)+(l-c)[:, None]*F.logsigmoid(-z)
    if include_constant:
        ell = ell+(torch.lgamma(l+1)-torch.lgamma(c+1)-torch.lgamma(l-c+1))[:, None]
    return ell


def registration_objective(logits: Any, counts: Any, totals: Any,
                           prior: Any, mode: str = "joint",
                           center_index: int = 0) -> torch.Tensor:
    """Patient-equal negative data log likelihood, normalized OUTSIDE mixture.

    MAP is a hard joint assignment (including log prior); its shift-invariant
    value includes an additive -log(max prior)/N, unlike marginal likelihood.
    No ridge term is included here, enabling independent objective inspection.
    """
    z, c, l = _count_inputs(logits, counts, totals)
    p, k, n = z.shape
    rho = _prior(prior, p, k)
    if mode not in MODES:
        raise ValueError(f"Unknown registration mode: {mode}")
    if not isinstance(center_index, int) or not 0 <= center_index < k:
        raise ValueError("center_index must index the declared shift bank")
    log_rho = torch.log(rho)
    ell_i = c[:, None]*F.logsigmoid(z)+(l-c)[:, None]*F.logsigmoid(-z)
    ell = ell_i.sum(2)
    if mode == "joint":
        patient_value = torch.logsumexp(log_rho+ell, dim=1)/n
    elif mode == "site_mixture":
        patient_value = torch.logsumexp(log_rho[:, :, None]+ell_i, dim=1).mean(1)
    elif mode == "expected_log":
        patient_value = (rho*ell).sum(1)/n
    elif mode == "mean_field":
        log_probability = torch.logsumexp(log_rho[:, :, None]+F.logsigmoid(z), dim=1)
        log_complement = torch.logsumexp(log_rho[:, :, None]+F.logsigmoid(-z), dim=1)
        patient_value = (c*log_probability+(l-c)*log_complement).mean(1)
    elif mode == "native":
        patient_value = ell[:, center_index]/n
    else:  # Hard MAP ties choose the first bank index, as torch.max specifies.
        patient_value = (log_rho+ell).max(1).values/n
    return -patient_value.mean()


def registration_posterior(logits: Any, counts: Any, totals: Any,
                           prior: Any) -> torch.Tensor:
    """Fit-only nuisance responsibilities; never accepted by predict()."""
    z, c, l = _count_inputs(logits, counts, totals)
    rho = _prior(prior, z.shape[0], z.shape[1])
    ell = binomial_log_likelihood(z, c, l).sum(2)
    return torch.softmax(torch.log(rho)+ell, dim=1)


def frozen_configs(field_type: str = "shared") -> tuple[dict, ...]:
    """The four prespecified configurations, without executing or tuning them."""
    widths = {"shared": (4, 8), "flex_context": (8, 16)}
    if field_type not in widths:
        raise ValueError("field_type must be shared or flex_context")
    return tuple({"width": width, "ridge": ridge, "seed": 0,
                  "field_type": field_type}
                 for width in widths[field_type] for ridge in (0., .01))


class RegistrationField(nn.Module):
    """One deterministic one-hidden-layer field, with frozen fitting modes.

    shared: theta(x)=b_out+w_out*tanh(W*x+b_hidden), reused for each shift.
    flex_context: same MLP template applied to full K*D local bank, its global
    native-site mean, and the supplied prior. Its one logit is repeated across
    shifts; use mean_field as the ordinary binomial flexible-field comparator.
    native explicitly restricts both fitting and prediction to center_index.
    All other modes deploy sum_k rho_k sigmoid(theta_k), including hard MAP.
    """
    MODES = MODES

    def __init__(self, n_features: int, n_shifts: int, width: int = 4,
                 ridge: float = 0., mode: str = "joint",
                 field_type: str = "shared", seed: int = 0,
                 center_index: int = 0):
        super().__init__()
        if n_features < 1 or n_shifts < 1 or mode not in MODES:
            raise ValueError("Positive descriptor/shift dimensions and a declared mode are required")
        if field_type not in ("shared", "flex_context"):
            raise ValueError("Unknown field_type")
        if width not in ((4, 8) if field_type == "shared" else (8, 16)) or ridge not in (0., .01):
            raise ValueError("Configuration lies outside the frozen width/ridge menu")
        if seed != 0 or not isinstance(center_index, int) or not 0 <= center_index < n_shifts:
            raise ValueError("Frozen seed is 0; center_index must index the bank")
        torch.set_num_threads(1)
        self.n_features, self.n_shifts = n_features, n_shifts
        self.width, self.ridge, self.mode = width, ridge, mode
        self.field_type, self.seed, self.center_index = field_type, seed, center_index
        input_dim = n_features if field_type == "shared" else 2*n_shifts*n_features+n_shifts
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # Local RNG: constructing a model does not reset/consume global RNG.
        def parameter(shape, scale):
            value = torch.empty(shape, dtype=torch.float64, device="cpu")
            value.uniform_(-scale, scale, generator=generator)
            return nn.Parameter(value)
        self.hidden_weight = parameter((width, input_dim), 1/math.sqrt(input_dim))
        self.hidden_bias = parameter((width,), .1)
        self.output_weight = parameter((width,), 1/math.sqrt(width))
        self.output_bias = parameter((), .1)
        self.fit_stats: dict | None = None

    def logits(self, features: Any, prior: Any) -> torch.Tensor:
        """Differentiable logits [P,K,N], with no expression/count arguments."""
        x = _tensor(features)
        if x.ndim != 4 or min(x.shape) < 1 or x.shape[1] != self.n_shifts or x.shape[3] != self.n_features:
            raise ValueError("features must have shape [P,K,N,D] matching the model")
        p, k, n, d = x.shape
        rho = _prior(prior, p, k)
        if self.field_type == "shared":
            hidden = torch.tanh(F.linear(x, self.hidden_weight, self.hidden_bias))
            return hidden@self.output_weight+self.output_bias
        local = x.permute(0, 2, 1, 3).reshape(p, n, k*d)
        global_context = local.mean(1, keepdim=True).expand(-1, n, -1)
        descriptors = torch.cat((local, global_context, rho[:, None].expand(-1, n, -1)), dim=2)
        hidden = torch.tanh(F.linear(descriptors, self.hidden_weight, self.hidden_bias))
        field_logits = hidden@self.output_weight+self.output_bias
        return field_logits[:, None].expand(-1, k, -1)

    def objective(self, features: Any, prior: Any, counts: Any,
                  totals: Any) -> torch.Tensor:
        data = registration_objective(self.logits(features, prior), counts, totals,
                                      prior, self.mode, self.center_index)
        theta = torch.cat([value.reshape(-1) for value in self.parameters()])
        return data+self.ridge*theta.square().mean()

    def predict(self, features: Any, prior: Any) -> np.ndarray:
        """Image/metadata-only native field [P,N]; no posterior/RNA API."""
        with torch.no_grad():
            z = self.logits(features, prior)
            if self.mode == "native":
                result = torch.sigmoid(z[:, self.center_index])
            else:
                rho = _prior(prior, z.shape[0], z.shape[1])
                result = (rho[:, :, None]*torch.sigmoid(z)).sum(1)
            return result.numpy().copy()

    def fit(self, features: Any, prior: Any, counts: Any, totals: Any,
            max_iter: int = 80) -> "RegistrationField":
        """Full-batch bounded LBFGS, one init; no stochastic search/line search.

        Fixed step lr=.5, history_size=10, max_iter=max_eval<=80. Using no line
        search makes its additional line-search function budget exactly zero.
        All actual objective calls in the closure are counted. No fitting
        arrays, RNA, or posterior are retained on the fitted module.
        """
        if not isinstance(max_iter, int) or not 1 <= max_iter <= 80:
            raise ValueError("max_iter must be an integer in [1,80]")
        # Validate all inputs before allocating optimizer state.
        x = _tensor(features); rho = _prior(prior, x.shape[0], self.n_shifts)
        z = self.logits(x, rho); _, c, l = _count_inputs(z, counts, totals)
        optimizer = torch.optim.LBFGS(self.parameters(), lr=.5, max_iter=max_iter,
                                      max_eval=max_iter, history_size=10,
                                      tolerance_grad=1e-7, tolerance_change=1e-9,
                                      line_search_fn=None)
        evaluations = 0
        losses: list[float] = []
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        def closure():
            nonlocal evaluations
            if evaluations >= max_iter:
                raise RuntimeError("Fixed objective-evaluation budget exceeded")
            optimizer.zero_grad(set_to_none=True)
            loss = self.objective(x, rho, c, l)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite fitting objective")
            loss.backward()
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all().item() for parameter in self.parameters()):
                raise FloatingPointError("Nonfinite fitting gradient")
            evaluations += 1; losses.append(float(loss.detach()))
            return loss
        optimizer.step(closure)
        state = optimizer.state[next(iter(self.parameters()))]
        self.fit_stats = {
            "objective_evaluations": evaluations, "optimizer_iterations": int(state.get("n_iter", 0)),
            "max_iter": max_iter, "max_eval": max_iter, "line_search_fn": None,
            "line_search_evaluation_budget": 0, "lr": .5, "history_size": 10,
            "objective_trace": losses, "wall_seconds_optimizer": time.perf_counter()-wall_start,
            "cpu_seconds_optimizer": time.process_time()-cpu_start,
            "torch_threads": torch.get_num_threads(), "dtype": "float64", "device": "cpu",
        }
        return self
