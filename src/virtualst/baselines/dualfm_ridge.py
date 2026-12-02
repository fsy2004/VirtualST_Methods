"""Full-width dual ridge with independent slide-level and within-slide slopes."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch


PENALTIES = (1e-5, 1e-4, .001, .01, .1)


def slide_weights(slides):
    multiplicity = Counter(s.patient for s in slides)
    return [1 / (len(multiplicity) * multiplicity[s.patient]) for s in slides]


def _weight_cholesky(gram, rhs, penalty):
    regularized = gram.clone()
    regularized.diagonal().add_(penalty)
    factor, info = torch.linalg.cholesky_ex(regularized)
    if int(info):
        raise FloatingPointError(f"Ridge Cholesky failed at penalty {penalty}")
    del regularized
    return torch.cholesky_solve(rhs, factor)


def _weighted_parts(slides, images, targets, level):
    weights = slide_weights(slides)
    x = [images(s.name) for s in slides]
    y = [targets[s.name] for s in slides]
    if level:
        xm = torch.stack([part.mean(0, dtype=torch.float32) for part in x])
        ym = torch.stack([part.mean(0) for part in y])
        w = xm.new_tensor(weights)
        xbar, ybar = w @ xm, w @ ym
        return [a[None] - xbar for a in xm], [a[None] - ybar for a in ym], weights, xbar, ybar
    return x, [a - a.mean(0) for a in y], weights, None, None


def _matrix(x, y, weights, level):
    d = x[0].shape[1]
    scale = torch.zeros(d, device="cuda")
    for part, mass in zip(x, weights):
        z = part.float()
        if not level:
            z.sub_(z.mean(0))
        scale.add_(z.square().mean(0), alpha=mass)
    scale.sqrt_().clamp_min_(.01)
    rows = torch.empty((sum(len(a) for a in x), d),
                       dtype=torch.float64 if level else torch.float16, device="cuda")
    targets = []
    start = 0
    for part, truth, mass in zip(x, y, weights):
        z = part.float()
        if not level:
            z.sub_(z.mean(0))
        weight = (mass / len(part)) ** .5
        transformed = rows[start:start + len(part)]
        transformed.copy_(z.div(scale).mul_(weight))
        targets.append(truth * weight)
        start += len(part)
    return rows, torch.cat(targets), scale


def _channel_average_kernel(x, y):
    width = x.shape[1]
    if x.dtype == torch.float64:
        return (x @ y.T) / width
    gram = torch.zeros((len(x), len(y)), dtype=torch.float32, device="cuda")
    for start in range(0, width, 8192):
        slc = slice(start, start + 8192)
        gram.add_(torch.mm(x[:, slc], y[:, slc].T, out_dtype=torch.float32), alpha=1 / width)
    return gram


def _validation_kernel(slides, images, targets, level, rows, scale, xbar, ybar):
    vectors, truth, weights = [], [], []
    for slide, mass in zip(slides, slide_weights(slides)):
        x, y = images(slide.name), targets[slide.name]
        if level:
            x, y = x.mean(0, dtype=torch.float32)[None] - xbar, y.mean(0, keepdim=True) - ybar
        else:
            x = x.float()
            x.sub_(x.mean(0))
            y = y - y.mean(0)
        vectors.append(_channel_average_kernel((x / scale).to(rows.dtype), rows))
        truth.append(y)
        weights.append(y.new_full((len(y),), mass / len(y)))
    return torch.cat(vectors), torch.cat(truth), torch.cat(weights)


def _estimator(images, targets, fit, validation, level, fixed):
    x, y, weights, xbar, ybar = _weighted_parts(fit, images, targets, level)
    rows, rhs, scale = _matrix(x, y, weights, level)
    gram = _channel_average_kernel(rows, rows)
    rhs = rhs.to(gram.dtype)
    if fixed is None:
        cross, truth, w = _validation_kernel(validation, images, targets, level, rows, scale, xbar, ybar)
        best = (float("inf"), None, None)
        for alpha in PENALTIES:
            dual = _weight_cholesky(gram, rhs, alpha)
            error = cross @ dual - truth
            score = float(error.square().mean(1) @ w.to(error.dtype))
            if score < best[0]:
                best = (score, alpha, dual)
        del cross
        _, penalty, dual = best
    else:
        penalty = fixed
        dual = _weight_cholesky(gram, rhs, penalty)
    del gram
    coef = torch.empty((rows.shape[1], rhs.shape[1]), device="cuda")
    for start in range(0, len(coef), 8192):
        slc = slice(start, start + 8192)
        coef[slc] = (rows[:, slc].T.to(dual.dtype) @ dual) / (scale[slc, None] * rows.shape[1])
    return coef, ybar - xbar @ coef if level else None, penalty


@dataclass
class FullWidthRidge:
    level: torch.Tensor
    intercept: torch.Tensor
    within: torch.Tensor

    def __call__(self, x):
        x = x.float()
        center = x.mean(0)
        return (center @ self.level + self.intercept) + ((x - center) @ self.within)


@torch.no_grad()
def fit_full_ridge(images, targets, fit, validation=(), fixed=None):
    a, b = fixed if fixed is not None else (None, None)
    level, intercept, a = _estimator(images, targets, fit, validation, True, a)
    within, _, b = _estimator(images, targets, fit, validation, False, b)
    return FullWidthRidge(level, intercept, within), (a, b)
