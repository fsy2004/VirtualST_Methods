"""D405 restricted shared-emission count core; no fitting/data/encoder pipeline.

K coarse gates, L H-independent fine weights, G product-NB count coordinates.
H is an already supplied finite descriptor matrix; gate = softmax(H @ W + b).
The current document's source-private mean-conserving refinement is NOT covered.
Only observed Y entries are read. Sources are explicit strings, not donor claims.
All computations are CPU float64. No implicit global dtype or thread mutation.
"""
from dataclasses import dataclass
import math
import torch

PARAMETERS = ("W", "b", "rho_logits", "log_mean", "log_shape")
BOUNDS = {"W": (-6., 6.), "b": (-6., 6.), "rho_logits": (-6., 6.),
          "log_mean": (math.log(.1), math.log(20.)),
          "log_shape": (math.log(.2), math.log(30.))}


def _tensor(x):
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64 or x.device.type != "cpu":
        raise ValueError("CPU float64 tensor required")


def validate_state(p):
    if set(p) != set(PARAMETERS):
        raise ValueError("exact parameter keys required")
    for key in PARAMETERS:
        x = p[key]
        _tensor(x)
        lo, hi = BOUNDS[key]
        if not bool(torch.isfinite(x).all()) or not bool(((x >= lo) & (x <= hi)).all()):
            raise ValueError("nonfinite/out-of-bounds parameter: " + key)
    W, b, r, m, s = (p[k] for k in PARAMETERS)
    if W.ndim != 2 or b.ndim != 1 or r.ndim != 2 or m.ndim != 3:
        raise ValueError("parameter ranks")
    K, L, G = m.shape
    if min(K, L, G, W.shape[0]) < 1 or W.shape[1] != K or b.shape != (K,) or r.shape != (K, L) or s.shape != m.shape:
        raise ValueError("parameter shapes")


def validate_h(H, p):
    validate_state(p)
    _tensor(H)
    if H.ndim != 2 or H.shape[0] < 1 or H.shape[1] != p["W"].shape[0] or not bool(torch.isfinite(H).all()):
        raise ValueError("H shape/finite contract")


def validate_data(H, Y, mask, sources, p):
    validate_h(H, p)
    _tensor(Y)
    if Y.shape != (len(H), p["log_mean"].shape[2]) or not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.device.type != "cpu" or mask.shape != Y.shape:
        raise ValueError("Y/mask shape or dtype")
    observed = Y[mask]  # Unobserved sentinel values never enter arithmetic.
    if not bool(torch.isfinite(observed).all()) or not bool((observed >= 0).all()) or not bool((observed == observed.floor()).all()):
        raise ValueError("observed counts must be finite nonnegative integers")
    if not isinstance(sources, (list, tuple)) or len(sources) != len(H) or any(not isinstance(s, str) or not s for s in sources):
        raise ValueError("explicit nonempty source IDs required")
    for source in set(sources):
        ids = [i for i, s in enumerate(sources) if s == source]
        if not bool(mask[ids].any()):
            raise ValueError("each source needs observed native entries")


def gate_logprob(H, p):
    return torch.log_softmax(H @ p["W"] + p["b"], dim=1)


def predict_mean(H, fitted_parameters):
    """New-query callable: only H and fitted parameter values; no Y/mask/teacher."""
    p = fitted_parameters
    validate_h(H, p)
    pi = gate_logprob(H, p).exp()
    rho = torch.softmax(p["rho_logits"], dim=1)
    regime_mean = (rho[:, :, None] * p["log_mean"].exp()).sum(dim=1)
    return pi @ regime_mean


def observed_logjoint(H, Y, mask, sources, p):
    validate_data(H, Y, mask, sources, p)
    logpi = gate_logprob(H, p)
    logrho = torch.log_softmax(p["rho_logits"], dim=1)
    mean, shape = p["log_mean"].exp(), p["log_shape"].exp()
    joints = []
    for i in range(len(H)):
        obs = mask[i]
        y = Y[i, obs]
        mu, phi = mean[:, :, obs], shape[:, :, obs]
        logpmf = (torch.lgamma(y + phi) - torch.lgamma(phi) - torch.lgamma(y + 1)
                  + phi * (torch.log(phi) - torch.log(phi + mu))
                  + y * (torch.log(mu) - torch.log(phi + mu)))
        joints.append(logpi[i, :, None] + logrho + logpmf.sum(dim=2))
    return torch.stack(joints)


def posterior(H, Y, mask, sources, p):
    joint = observed_logjoint(H, Y, mask, sources, p)
    logprob = torch.logsumexp(joint.flatten(1), dim=1)
    return logprob, (joint - logprob[:, None, None]).exp()


def _source_mean(values, sources):
    return torch.stack([values[[i for i, s in enumerate(sources) if s == source]].mean()
                        for source in sorted(set(sources))]).mean()


def native_risk(H, Y, mask, sources, p):
    mean = predict_mean(H, p)
    losses = []
    for source in sorted(set(sources)):
        ids = [i for i, s in enumerate(sources) if s == source]
        obs = mask[ids]
        losses.append(((mean[ids][obs] - Y[ids][obs]) ** 2).mean())
    return torch.stack(losses).mean()


def penalty(p, strength):
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("penalty strength must be finite nonnegative")
    # Declared weak bounded raw-coordinate L2 penalty, applied exactly once.
    return strength * sum((p[key] ** 2).sum() for key in PARAMETERS)


def composite(H, Y, mask, sources, p, beta, penalty_strength, frozen_posterior=None):
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite nonnegative")
    joint = observed_logjoint(H, Y, mask, sources, p)
    if frozen_posterior is None:
        vector_loss = -torch.logsumexp(joint.flatten(1), dim=1)
    else:
        r = frozen_posterior
        _tensor(r)
        if r.shape != joint.shape or r.requires_grad or not bool(torch.isfinite(r).all()) or not bool((r >= 0).all()) or not torch.allclose(r.sum((1, 2)), torch.ones(len(H), dtype=torch.float64), atol=1e-12, rtol=0):
            raise ValueError("frozen normalized detached posterior required")
        vector_loss = -(r * joint).sum((1, 2))
    return _source_mean(vector_loss, sources) + beta * native_risk(H, Y, mask, sources, p) + penalty(p, penalty_strength)


@dataclass(frozen=True)
class StepSpec:
    beta: float = .2
    penalty_strength: float = .003
    initial_step: float = .05
    max_backtracks: int = 8
    gradient_cap: float = 5.


def gem_step(H, Y, mask, sources, old, spec=StepSpec()):
    """ONE frozen-posterior joint gradient/backtracking step; old-state fallback.

    All five parameter blocks active; no likelihood-only closed form. Acceptance
    uses the entire Q_old + beta*R_native + penalty, with zero upward tolerance.
    This is a restricted mathematical update, not a scientific training program.
    """
    if not isinstance(spec.max_backtracks, int) or not 1 <= spec.max_backtracks <= 32 or not math.isfinite(spec.initial_step) or spec.initial_step <= 0 or not math.isfinite(spec.gradient_cap) or spec.gradient_cap <= 0:
        raise ValueError("finite bounded step budget required")
    validate_data(H, Y, mask, sources, old)
    p = {k: old[k].detach().clone().requires_grad_(True) for k in PARAMETERS}
    r = posterior(H, Y, mask, sources, p)[1].detach()
    q = composite(H, Y, mask, sources, p, spec.beta, spec.penalty_strength, r)
    gradients = torch.autograd.grad(q, [p[k] for k in PARAMETERS])
    old_q = float(q.detach())
    norm = float(torch.sqrt(sum((g ** 2).sum() for g in gradients)))
    receipt = {"old_surrogate": old_q, "gradient_norm": norm, "trials": [],
               "accepted": False, "active_parameters": list(PARAMETERS)}
    fallback = {k: old[k].detach().clone() for k in PARAMETERS}
    if not math.isfinite(norm) or not math.isfinite(old_q):
        receipt["fallback_reason"] = "nonfinite gradient/surrogate"
        return fallback, receipt
    scale = min(1., spec.gradient_cap / max(norm, 1e-300))
    with torch.no_grad():
        for j in range(spec.max_backtracks):
            step = spec.initial_step * .5 ** j
            proposal = {k: (p[k] - step * scale * g).clamp(*BOUNDS[k]) for k, g in zip(PARAMETERS, gradients)}
            value = float(composite(H, Y, mask, sources, proposal, spec.beta, spec.penalty_strength, r))
            receipt["trials"].append({"step": step, "surrogate": value})
            if math.isfinite(value) and value <= old_q:
                receipt["accepted"] = True
                receipt["new_surrogate"] = value
                return proposal, receipt
    receipt["fallback_reason"] = "no full-surrogate decrease within fixed budget"
    receipt["new_surrogate"] = old_q
    return fallback, receipt
