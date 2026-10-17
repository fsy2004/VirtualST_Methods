"""Deterministic full-Q GEM and identical-forward ordinary backpropagation.

No fit is started on import. Fixed defaults describe a finite constructed budget,
not convergence or an efficacy claim. All raw target use goes through the same
masked score or its exact old-allocation Q representation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Mapping

import numpy as np
import torch

from .allocation import neural_exposures, stream_allocations
from .initialization import _record_identity, validate_fit_sources
from .score import masked_score
from .profiles import solve_profiles


@dataclass(frozen=True)
class FitOptions:
    kappa: float = 2.0
    beta: float = 0.001
    lambda_R: float = 0.0001
    gem_max_steps: int = 64
    bp_max_steps: int = 128
    max_line_trials: int = 8
    armijo_shrink: float = 0.5
    armijo_c: float = 0.0001
    initial_step: float = 0.1
    rms_momentum: float = 0.9
    rms_epsilon: float = 1e-8
    bp_learning_rate: float = 0.02
    bp_weight_decay: float = 0.0
    max_seconds: float = 120.0
    profile_max_iterations: int = 128
    profile_tolerance: float = 1e-10
    gene_chunk: int = 2
    observed_descent_tolerance: float = 1e-9
    stationarity_tolerance: float = 1e-10

    def __post_init__(self):
        for name in ("kappa", "beta", "rms_epsilon", "initial_step", "bp_learning_rate",
                     "max_seconds", "profile_tolerance", "observed_descent_tolerance"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("lambda_R", "stationarity_tolerance"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, upper in (("gem_max_steps", 64), ("bp_max_steps", 128),
                            ("max_line_trials", 8), ("profile_max_iterations", 128)):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or not 0 <= value <= upper:
                raise ValueError(f"{name} must be an integer between 0 and {upper}")
        if self.profile_max_iterations < 1 or self.max_line_trials < 1:
            raise ValueError("profile and line-search budgets must be positive")
        if not (0 < self.armijo_shrink < 1 and 0 < self.armijo_c < 1 and 0 <= self.rms_momentum < 1):
            raise ValueError("invalid Armijo or RMS constants")
        if self.bp_weight_decay != 0.0:
            raise ValueError("BP weight_decay must be zero; lambda_R is explicit")
        if isinstance(self.gene_chunk, bool) or int(self.gene_chunk) != self.gene_chunk or self.gene_chunk < 1:
            raise ValueError("gene_chunk must be a positive integer")


@dataclass
class FitResult:
    model: object
    status: str
    history: list[dict]
    cost: dict
    fit_info: dict

    @property
    def deployable(self):
        return bool(self.fit_info["deployable"])

    @property
    def resolved(self):
        return self.deployable


def snapshot_neural_state(model) -> dict[str, torch.Tensor]:
    neural_ids = {id(p) for p in model.neural_parameters()}
    return {name: p.detach().clone() for name, p in model.named_parameters() if id(p) in neural_ids}


def _named_neural(model):
    ids = {id(p) for p in model.neural_parameters()}
    return [(name, p) for name, p in model.named_parameters() if id(p) in ids]


def _reference(model, initial_neural_state):
    named = _named_neural(model)
    initial = snapshot_neural_state(model) if initial_neural_state is None else initial_neural_state
    if not isinstance(initial, Mapping) or set(initial) != {name for name, _ in named}:
        raise ValueError("initial_neural_state must match every named neural parameter exactly")
    result = {}
    for name, p in named:
        ref = torch.as_tensor(initial[name], dtype=p.dtype, device=p.device).detach().clone()
        if ref.shape != p.shape or not bool(torch.isfinite(ref).all()):
            raise ValueError("invalid initial neural reference")
        result[name] = ref
    return result


def _neural_penalty(model, reference, lambda_R):
    named = _named_neural(model)
    return float(lambda_R) * sum(((p - reference[name]) ** 2).sum() for name, p in named)


def frozen_neural_q(model, pixels, T, E, reference, lambda_R=0.0001):
    """One full deterministic frozen-Q forward; T and E are never re-estimated.

    At the unchanged old B/V, its neural derivative equals minus the observed
    penalized score derivative. After a profile update this remains the correct
    conditional Q objective with OLD T/ehat and NEW B exposures.
    """
    components = model.components(pixels)
    V = components["V"]
    T_tensor = torch.as_tensor(np.array(T, copy=True), dtype=V.dtype, device=V.device).detach()
    E_tensor = torch.as_tensor(np.array(E, copy=True), dtype=V.dtype, device=V.device).detach()
    if T_tensor.shape != V.shape or E_tensor.shape != V.shape:
        raise ValueError("frozen allocation/exposure shape differs from V")
    if not bool(torch.isfinite(V).all()) or not bool((V > 0).all()):
        raise FloatingPointError("neural V must remain finite and positive")
    return (T_tensor * torch.log(V) - E_tensor * V).sum() - _neural_penalty(model, reference, lambda_R)


def _new_cost():
    return dict(initializer_calls=0, neural_forward_calls=0, backward_calls=0,
                allocation_calls=0, exposure_passes=0, profile_calls=0,
                profile_iterations=0, q_evaluations=0, objective_evaluations=0,
                line_search_calls=0, line_trials=0, rejected_line_trials=0,
                accepted_line_trials=0, neural_updates=0, bp_optimizer_steps=0,
                completed_outer_steps=0, block_rollbacks=0, seconds=0.0,
                profile_cost={}, allocation_cost={})


def _merge_cost(destination, source):
    if source is None:
        return
    if not isinstance(source, Mapping) and hasattr(source, "__dict__"):
        source = vars(source)
    for key, value in dict(source).items():
        if isinstance(value, bool):
            destination[key] = bool(destination.get(key, False) or value)
            continue
        if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
            destination[key] = (max(destination.get(key, 0), float(value))
                                if key.startswith(("max_", "largest_"))
                                else destination.get(key, 0) + float(value))


def _score(model, record, pixels, reference, options, cost, *, gradients=False):
    cost["neural_forward_calls"] += 1
    cost["objective_evaluations"] += 1
    mu = model(pixels, record.image.operator)
    B = model.components_profiles() if hasattr(model, "components_profiles") else torch.softmax(model.profile_logits, dim=1)
    penalty = _neural_penalty(model, reference, options.lambda_R)
    value = masked_score(mu, record, kappa=options.kappa, beta=options.beta, B=B, neural_penalty=penalty)
    if not bool(torch.isfinite(value)):
        raise FloatingPointError("observed penalized score is nonfinite")
    return value


def _scalar(value):
    return float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)


def _state_copy(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _restore_neural(named, saved):
    with torch.no_grad():
        for name, p in named:
            p.copy_(saved[name])


def _setup(record, model, options, initial_neural_state, allowed_fit_sources, held_sources):
    opts = FitOptions() if options is None else options
    if not isinstance(opts, FitOptions):
        raise TypeError("options must be FitOptions")
    allowed, held = validate_fit_sources(record, allowed_fit_sources, held_sources)
    model.eval()
    for p in model.parameters():
        if p.device.type != "cpu" or p.dtype != torch.float64:
            raise ValueError("constructed learner requires CPU float64 model parameters")
    reference = _reference(model, initial_neural_state)
    pixels = torch.as_tensor(np.array(record.image.pixels, copy=True), dtype=torch.float64)
    return opts, allowed, held, reference, pixels


def _finish(model, record, options, status, history, cost, start, allowed, held,
            initial_objective, final_objective, stationarity, failure=None, algorithm="GEM"):
    cost["seconds"] = time.monotonic() - start
    resolved = status in {"MAX_STEPS", "STATIONARY", "STALLED_LINE_SEARCH", "TIME_LIMIT"}
    deployable = bool(resolved and final_objective is not None and math.isfinite(final_objective))
    receipt = getattr(model, "_initialization_receipt", None)
    initialization = receipt.to_dict() if hasattr(receipt, "to_dict") else receipt
    if stationarity is not None and not math.isfinite(stationarity):
        stationarity = None
    info = dict(
        algorithm=algorithm, status=status, options=asdict(options),
        history=history, cost=cost, fit_source_groups=list(allowed), held_source_groups=list(held),
        training_record_identity=_record_identity(record), initialization=initialization,
        objective_initial=initial_objective, objective_final=final_objective,
        stationarity=dict(value=stationarity, norm="l2",
                          evaluated_at="last_pre_step",
                          objective="frozen_neural_Q" if algorithm == "GEM" else "observed_penalized_score"),
        deployable=deployable, model_pooling=str(model.pooling),
    )
    if failure is not None:
        history.append(dict(status=status, failure=failure))
    return FitResult(model, status, history, cost, info)


def fit_gem(record, model, *, initial_neural_state=None, options=None,
            allowed_fit_sources, held_sources=()):
    """Finite GEM with exact profile Q blocks and one full neural gradient per block.

    There is no rescue, restart, hidden initializer or checkpoint selection. A
    rejected entire block restores the previous model; failures remain explicit.
    """
    start = time.monotonic()
    opts, allowed, held, reference, pixels = _setup(
        record, model, options, initial_neural_state, allowed_fit_sources, held_sources)
    cost = _new_cost()
    named = _named_neural(model)
    rms = {name: torch.zeros_like(p) for name, p in named}
    history, status, failure, stationarity = [], "MAX_STEPS", None, None
    current = initial = None
    try:
        with torch.no_grad():
            current = initial = _scalar(_score(model, record, pixels, reference, opts, cost))
        history.append(dict(step=0, objective=current, status="INITIAL"))
        for iteration in range(1, opts.gem_max_steps + 1):
            if time.monotonic() - start >= opts.max_seconds:
                status = "TIME_LIMIT"
                break
            previous = _state_copy(model)
            old_objective = current
            with torch.no_grad():
                cost["neural_forward_calls"] += 1
                V_old = model.components(pixels)["V"].detach().cpu().numpy().copy()
                B_old = model.get_profiles()
            cost["allocation_calls"] += 1
            stats = stream_allocations(record, V_old, B_old, kappa=opts.kappa, gene_chunk=opts.gene_chunk)
            _merge_cost(cost["allocation_cost"], stats.cost)
            cost["profile_calls"] += 1
            profile = solve_profiles(stats.C, stats.D, beta=opts.beta,
                                     max_iterations=opts.profile_max_iterations,
                                     tolerance=opts.profile_tolerance)
            cost["profile_iterations"] += int(profile.iterations)
            _merge_cost(cost["profile_cost"], profile.cost)
            profile_status = str(profile.status)
            profile_kkt = float(profile.kkt_residual)
            if profile_status not in {"CONVERGED", "OK"} or not math.isfinite(profile_kkt):
                model.load_state_dict(previous)
                cost["block_rollbacks"] += 1
                status, failure = "PROFILE_FAILURE", dict(step=iteration, profile_status=profile_status)
                break
            model.set_profiles(profile.B)
            cost["exposure_passes"] += 1
            E = neural_exposures(record, profile.B, stats.ehat, gene_chunk=opts.gene_chunk)
            model.zero_grad(set_to_none=True)
            cost["neural_forward_calls"] += 1
            cost["q_evaluations"] += 1
            q = frozen_neural_q(model, pixels, stats.T, E, reference, opts.lambda_R)
            if not bool(torch.isfinite(q)):
                raise FloatingPointError("frozen neural Q is nonfinite")
            cost["backward_calls"] += 1
            q.backward()
            q_old = _scalar(q)
            gradients = {name: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                         for name, p in named}
            if any(not bool(torch.isfinite(g).all()) for g in gradients.values()):
                raise FloatingPointError("neural Q gradient is nonfinite")
            gradient_norm = math.sqrt(sum(_scalar((g * g).sum()) for g in gradients.values()))
            stationarity = gradient_norm
            directions = {}
            for name, p in named:
                rms[name] = opts.rms_momentum * rms[name] + (1 - opts.rms_momentum) * gradients[name].square()
                directions[name] = gradients[name] / (torch.sqrt(rms[name]) + opts.rms_epsilon)
            directional = sum(_scalar((gradients[name] * directions[name]).sum()) for name, _ in named)
            saved_neural = {name: p.detach().clone() for name, p in named}
            accepted, q_new, step_size, attempts = False, q_old, 0.0, 0
            trial_q_values = []
            stationary = gradient_norm <= opts.stationarity_tolerance
            if not stationary:
                if not math.isfinite(directional) or directional <= 0:
                    raise FloatingPointError("positive preconditioner did not give an ascent direction")
                cost["line_search_calls"] += 1
                for trial in range(opts.max_line_trials):
                    if time.monotonic() - start >= opts.max_seconds:
                        break
                    attempts += 1
                    step_size = opts.initial_step * opts.armijo_shrink ** trial
                    cost["line_trials"] += 1
                    with torch.no_grad():
                        for name, p in named:
                            p.copy_(saved_neural[name] + step_size * directions[name])
                        cost["neural_forward_calls"] += 1
                        cost["q_evaluations"] += 1
                        try:
                            candidate = frozen_neural_q(model, pixels, stats.T, E, reference, opts.lambda_R)
                            q_new = _scalar(candidate)
                        except (FloatingPointError, ValueError, RuntimeError, ArithmeticError):
                            q_new = -math.inf
                    trial_q_values.append(q_new if math.isfinite(q_new) else None)
                    if math.isfinite(q_new) and q_new >= q_old + opts.armijo_c * step_size * directional:
                        accepted = True
                        cost["accepted_line_trials"] += 1
                        cost["neural_updates"] += 1
                        break
                    cost["rejected_line_trials"] += 1
                if not accepted:
                    _restore_neural(named, saved_neural)
                    q_new, step_size = q_old, 0.0
            with torch.no_grad():
                current = _scalar(_score(model, record, pixels, reference, opts, cost))
            descent_bound = opts.observed_descent_tolerance * (1 + abs(old_objective))
            if current > old_objective + descent_bound:
                candidate_objective = current
                model.load_state_dict(previous)
                cost["block_rollbacks"] += 1
                current = old_objective
                status = "OBSERVED_DESCENT_FAILURE"
                failure = dict(step=iteration, candidate_objective=candidate_objective, previous_objective=old_objective)
                break
            cost["completed_outer_steps"] += 1
            row = dict(step=iteration, objective=current, objective_previous=old_objective,
                       neural_q_before=q_old, neural_q_after=q_new, neural_q_gradient_norm=gradient_norm,
                       preconditioned_directional_derivative=directional, step_size=step_size,
                       line_trials=attempts, line_trial_q=trial_q_values,
                       profile_status=profile_status, profile_kkt=profile_kkt,
                       profile_iterations=int(profile.iterations), inactive_profiles=int(np.sum(np.asarray(stats.C).sum(axis=1) == 0)),
                       status="STATIONARY" if stationary else "ACCEPTED" if accepted else "STALLED_LINE_SEARCH")
            history.append(row)
            if stationary:
                status = "STATIONARY"
                break
            if not accepted:
                status = "TIME_LIMIT" if time.monotonic() - start >= opts.max_seconds else "STALLED_LINE_SEARCH"
                break
    except (FloatingPointError, RuntimeError, ValueError, ArithmeticError) as exc:
        if "previous" in locals():
            model.load_state_dict(previous)
            cost["block_rollbacks"] += 1
            current = old_objective
        status, failure = "NUMERICAL_FAILURE", dict(type=type(exc).__name__, message=str(exc))
    return _finish(model, record, opts, status, history, cost, start, allowed, held,
                   initial, current, stationarity, failure, algorithm="GEM")


def fit_bp(record, model, *, initial_neural_state=None, options=None,
           allowed_fit_sources, held_sources=()):
    """AdamW on the identical forward, raw masked score, B prior and neural penalty."""
    start = time.monotonic()
    opts, allowed, held, reference, pixels = _setup(
        record, model, options, initial_neural_state, allowed_fit_sources, held_sources)
    cost, history = _new_cost(), []
    status, failure, stationarity, current, initial = "MAX_STEPS", None, None, None, None
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.bp_learning_rate, weight_decay=opts.bp_weight_decay)
    try:
        with torch.no_grad():
            current = initial = _scalar(_score(model, record, pixels, reference, opts, cost))
        history.append(dict(step=0, objective=current, status="INITIAL"))
        for iteration in range(1, opts.bp_max_steps + 1):
            if time.monotonic() - start >= opts.max_seconds:
                status = "TIME_LIMIT"
                break
            previous, old_objective = _state_copy(model), current
            optimizer.zero_grad(set_to_none=True)
            loss = _score(model, record, pixels, reference, opts, cost, gradients=True)
            cost["backward_calls"] += 1
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if any(not bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError("ordinary score gradient is nonfinite")
            stationarity = math.sqrt(sum(_scalar((g * g).sum()) for g in gradients))
            if stationarity <= opts.stationarity_tolerance:
                status = "STATIONARY"
                history.append(dict(step=iteration, objective=current, gradient_norm=stationarity, status=status))
                break
            optimizer.step()
            cost["bp_optimizer_steps"] += 1
            cost["neural_updates"] += 1
            with torch.no_grad():
                current = _scalar(_score(model, record, pixels, reference, opts, cost))
            cost["completed_outer_steps"] += 1
            history.append(dict(step=iteration, objective=current, objective_previous=old_objective,
                                gradient_norm=stationarity, status="UPDATED"))
    except (FloatingPointError, RuntimeError, ValueError, ArithmeticError) as exc:
        if "previous" in locals():
            model.load_state_dict(previous)
            cost["block_rollbacks"] += 1
            current = old_objective
        status, failure = "NUMERICAL_FAILURE", dict(type=type(exc).__name__, message=str(exc))
    return _finish(model, record, opts, status, history, cost, start, allowed, held,
                   initial, current, stationarity, failure, algorithm="BP")
