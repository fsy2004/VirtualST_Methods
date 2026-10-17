"""Masked shared-frailty working score; no observed-total normalization."""
import math
import numpy as np
import torch


def _parameters(kappa, beta):
    if not math.isfinite(kappa) or kappa <= 0 or not math.isfinite(beta) or beta < 0:
        raise ValueError("kappa must be positive and beta nonnegative, both finite")


def validate_mean(mu, record):
    shape = record.targets.shape
    if isinstance(mu, torch.Tensor):
        if mu.dtype != torch.float64 or mu.device.type != "cpu" or tuple(mu.shape) != shape:
            raise ValueError("modeled means must be aligned CPU float64")
        if not bool(torch.isfinite(mu).all()) or bool((mu <= 0).any()):
            raise ValueError("modeled means must be finite and positive; positive targets cannot lie outside modeled support")
    else:
        mu = np.asarray(mu)
        if mu.dtype != np.float64 or mu.shape != shape or not np.isfinite(mu).all() or np.any(mu <= 0):
            raise ValueError("modeled means must be aligned finite positive float64; no targets outside modeled support")
    return mu


def masked_score(mu, record, kappa=2., beta=0., B=None, neural_penalty=0.):
    _parameters(kappa, beta)
    record.validate_binding()
    mu = validate_mean(mu, record)
    y = np.where(record.observed, record.targets, 0.)
    n = y.sum(axis=1)
    active = record.observed.any(axis=1)
    if isinstance(mu, torch.Tensor):
        m = torch.tensor(record.observed.copy(), dtype=torch.bool)
        yt = torch.tensor(y, dtype=torch.float64)
        wt = torch.tensor(record.weights.copy(), dtype=torch.float64)
        nt = torch.tensor(n, dtype=torch.float64)
        at = torch.tensor(active, dtype=torch.bool)
        total = torch.where(m, mu, torch.zeros_like(mu)).sum(dim=1)
        row = (kappa + nt) * torch.log(kappa + total) - (yt * torch.log(mu)).sum(dim=1)
        result = (wt * torch.where(at, row, torch.zeros_like(row))).sum()
        if beta:
            if B is None:
                raise ValueError("positive beta requires B")
            bt = B if isinstance(B, torch.Tensor) else torch.tensor(np.asarray(B), dtype=torch.float64)
            if bt.dtype != torch.float64 or bt.device.type != "cpu" or bt.ndim != 2 or not bool(torch.isfinite(bt).all()) or bool((bt <= 0).any()):
                raise ValueError("B prior requires finite positive CPU float64 profiles")
            result = result - beta * torch.log(bt).sum()
        penalty = neural_penalty if isinstance(neural_penalty, torch.Tensor) else torch.tensor(neural_penalty, dtype=torch.float64)
        if penalty.numel() != 1 or not bool(torch.isfinite(penalty).all()) or bool((penalty < 0).any()):
            raise ValueError("neural penalty must be a finite nonnegative scalar")
        return result + penalty.reshape(())
    total = np.where(record.observed, mu, 0.).sum(axis=1)
    row = (kappa + n) * np.log(kappa + total) - (y * np.log(mu)).sum(axis=1)
    result = float(np.sum(record.weights * np.where(active, row, 0.)))
    if beta:
        if B is None:
            raise ValueError("positive beta requires B")
        b = np.asarray(B)
        if b.dtype != np.float64 or b.ndim != 2 or not np.isfinite(b).all() or np.any(b <= 0):
            raise ValueError("B prior requires finite positive float64 profiles")
        result -= beta * float(np.log(b).sum())
    if not np.isscalar(neural_penalty) or not np.isfinite(neural_penalty) or neural_penalty < 0:
        raise ValueError("neural penalty must be a finite nonnegative scalar")
    return result + float(neural_penalty)


def masked_score_gradient(mu, record, kappa=2.):
    """Analytic derivative with respect to native means, for primitive checks."""
    _parameters(kappa, 0.)
    mu = validate_mean(mu, record)
    if isinstance(mu, torch.Tensor):
        raise TypeError("analytic check helper accepts numpy means")
    y = np.where(record.observed, record.targets, 0.)
    n = y.sum(axis=1)
    total = np.where(record.observed, mu, 0.).sum(axis=1)
    return record.weights[:, None] * record.observed * ((kappa + n)[:, None] / (kappa + total)[:, None] - y / mu)
