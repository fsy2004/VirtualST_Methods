"""Closed-form, equal-patient level and spatial regressions."""
from collections import Counter
from dataclasses import dataclass

import torch

from virtualst.baselines.models import grouped_folds


RIDGE_GRID = (.01, .1, 1., 10., 100.)


def crossfit_groups(slides, seed):
    """Three held-donor groups covering every training slide exactly once."""
    for train, held in grouped_folds([s.patient for s in slides], 3, seed):
        yield ([s for s in slides if s.patient in train],
               [s for s in slides if s.patient in held])


@dataclass(frozen=True)
class DecoupledSpatialRidge:
    level_coef: torch.Tensor
    level_intercept: torch.Tensor
    local_coef: torch.Tensor

    def __call__(self, design):
        level, local = design
        spatial = local @ self.local_coef
        return (level @ self.level_coef + self.level_intercept) + (spatial - spatial.mean(0))


def patient_mean(slides, targets):
    weights = Counter(s.patient for s in slides)
    means = [targets[s.name][0].mean(0) / weights[s.patient] for s in slides]
    return torch.stack(means).sum(0) / len(weights)


def _design_rows(data, targets, slides, level):
    multiplicity = Counter(s.patient for s in slides)
    xs, ys, ws = [], [], []
    for s in slides:
        a, x = data[s.name]
        y = targets[s.name][0]
        ybar = y.mean(0, keepdim=True)
        features, truth = (a[None], ybar) if level else (x, y - ybar)
        w = 1 / (len(multiplicity) * multiplicity[s.patient] * len(truth))
        xs.append(features)
        ys.append(truth)
        ws.append(y.new_full((len(truth),), w))
    return torch.cat(xs), torch.cat(ys), torch.cat(ws)


def _ridge_part(data, targets, fit, val, level, fixed):
    x, y, weights = _design_rows(data, targets, fit, level)
    if level:
        xbar, ybar = weights @ x, weights @ y
    else:
        xbar, ybar = x.new_zeros(x.shape[1]), y.new_zeros(y.shape[1])
    rows = (x - xbar) * weights.sqrt()[:, None]
    scale = rows.square().sum(0).sqrt().clamp_min(.01)
    rows = rows / scale
    target = (y - ybar) * weights.sqrt()[:, None]
    if level:
        gram, rhs = rows @ rows.T, target
    else:
        gram, rhs = rows.T @ rows, rows.T @ target
    values = (fixed,) if fixed is not None else RIDGE_GRID
    penalty = torch.tensor(values, device=x.device)[:, None, None]
    eye = torch.eye(len(gram), device=x.device)
    chol = torch.linalg.cholesky_ex(gram + eye * penalty)[0]
    parameters = torch.cholesky_solve(rhs.expand(len(values), -1, -1).contiguous(), chol)
    if level:
        parameters = rows.T @ parameters
    coef = parameters / scale[None, :, None]
    intercept = ybar - (xbar @ coef)
    if fixed is not None:
        return coef[0], intercept[0], fixed
    xv, yv, wv = _design_rows(data, targets, val, level)
    residual = xv @ coef + intercept[:, None] - yv
    loss = residual.square().nanmean(-1) @ wv
    best = int(loss.argmin())
    return coef[best], intercept[best], values[best]


def fit_ridge(data, targets, fit, val, fixed=None):
    lambda_level, lambda_local = (None, None) if fixed is None else fixed
    level, intercept, ll = _ridge_part(data, targets, fit, val, True, lambda_level)
    local, _, ls = _ridge_part(data, targets, fit, val, False, lambda_local)
    return DecoupledSpatialRidge(level, intercept, local), (ll, ls)
