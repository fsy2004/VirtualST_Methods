"""Transparent LOCA-inspired, H&E/support-conditioned finite-rank field.

This is a new S4 prototype, not a reproduction or a proven innovation.
The fixed-basis linear learner is exactly ordinary ridge on its design.
Native support is patient-specific; no query or target RNA enters inference.
"""
from __future__ import annotations

import numpy as np


def support_modes(q, mass=None, *, bandwidth=0.75, coupled=True):
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Two finite lawful descriptor columns required")
    if len(q) == 0 or bandwidth <= 0:
        raise ValueError("Empty support or invalid bandwidth")
    m = np.ones(len(q)) if mass is None else np.asarray(mass, dtype=float)
    if m.shape != (len(q),) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("Strictly positive support masses required")
    m = m / m.sum()
    g = np.column_stack((q[:, 0], q[:, 1], -q[:, 0] - q[:, 1]))
    if coupled:
        distance = ((q[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
        kernel = np.exp(-distance / (2 * bandwidth ** 2))
        degree = kernel @ m
        normalized = kernel / np.sqrt(degree[:, None] * degree[None, :])
        u = normalized @ (m[:, None] * g)
    else:
        u = g
    exponent = np.exp(u - u.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True), u, m


def field_design(q, mass=None, *, family="coupled", bandwidth=0.75):
    q = np.asarray(q, dtype=float)
    phi, u, m = support_modes(q, mass, bandwidth=bandwidth)
    h = np.r_[1., m @ q, m @ (q * q), m @ (q[:, 0] * q[:, 1])]
    anchor = np.column_stack((np.ones(len(q)), q))
    if family == "anchor":
        return anchor
    if family == "uncoupled":
        basis = support_modes(q, mass, bandwidth=bandwidth, coupled=False)[0]
    elif family == "kernel_modes":
        basis = u
    elif family == "coupled":
        basis = phi
    elif family == "flexible_context":
        # Same cross-site construction rights, including the candidate modes.
        # Extra local nonlinear features challenge an apparent rank advantage.
        basis = np.column_stack((phi, u, q, q ** 2, q[:, 0] * q[:, 1],
                                 np.sin(7 * q[:, 0]), np.cos(7 * q[:, 1])))
    else:
        raise ValueError("Unknown field family")
    interactions = (basis[:, :, None] * h[None, None, :]).reshape(len(q), -1)
    return np.column_stack((anchor, interactions))


def fit_field(designs, targets, *, ridge, operators=None, report_weight=0.):
    """Patient-equal native loss, optional patient-equal linear-report loss.

    Preprocessing is fixed descriptor algebra. Only supplied fit patients
    enter coefficients. The common penalty includes the anchor/intercept.
    """
    if ridge <= 0 or not designs or len(designs) != len(targets):
        raise ValueError("Positive ridge and paired nonempty fit patients required")
    dimension = designs[0].shape[1]
    gram = np.zeros((dimension, dimension))
    rhs = np.zeros(dimension)
    for p, (x, y) in enumerate(zip(designs, targets)):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != (len(y), dimension) or not np.isfinite(y).all():
            raise ValueError("Invalid fit pair")
        gram += x.T @ x / (len(y) * len(designs))
        rhs += x.T @ y / (len(y) * len(designs))
        if report_weight:
            a = np.asarray(operators[p])
            ax, ay = a @ x, a @ y
            gram += report_weight * ax.T @ ax / (len(a) * len(designs))
            rhs += report_weight * ax.T @ ay / (len(a) * len(designs))
    return np.linalg.solve(gram + ridge * np.eye(dimension), rhs)


def predict_field(q, coefficients, mass=None, *, family="coupled", bandwidth=0.75):
    return field_design(q, mass, family=family, bandwidth=bandwidth) @ coefficients


def bounded_fraction(q, coefficients, mass=None, *, bandwidth=0.75):
    # L is deliberately absent: library depth is an observation, not H&E.
    logits = predict_field(q, coefficients, mass, bandwidth=bandwidth)
    return 1. / (1. + np.exp(-np.clip(logits, -700, 700)))
