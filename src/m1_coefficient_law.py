"""Finite training-reference coefficient law on H&E-aligned native modes.

Inspired by functional distributional regression; not fDRF reproduction.
References are fit patients. Their native row indices are never transferred.
Empirical variation includes projection/noise error, not calibrated biology.
"""
import numpy as np


def fit_coefficient_bank(h, bases, targets, *, projection_ridge=0.01):
    h = np.asarray(h, dtype=float)
    if h.ndim != 2 or len(h) != len(bases) or len(h) != len(targets):
        raise ValueError("Fitting-patient pairs required")
    if projection_ridge <= 0 or not np.isfinite(h).all():
        raise ValueError("Invalid fitting descriptors/ridge")
    coefficients = []
    rank = bases[0].shape[1]
    for basis, target in zip(bases, targets):
        b, y = np.asarray(basis, dtype=float), np.asarray(target, dtype=float)
        if b.shape != (len(y), rank) or not np.isfinite(b).all() or not np.isfinite(y).all():
            raise ValueError("Invalid fixed support basis/target")
        coefficients.append(np.linalg.solve(b.T @ b / len(y) + projection_ridge * np.eye(rank),
                                            b.T @ y / len(y)))
    scale = h.std(axis=0)
    scale[scale < 1e-12] = 1.
    return {"h": h.copy(), "scale": scale, "coefficients": np.asarray(coefficients),
            "projection_ridge": projection_ridge}


def predict_law(bank, h_new, basis_new, *, bandwidth=1.):
    h = np.asarray(h_new, dtype=float)
    b = np.asarray(basis_new, dtype=float)
    if bandwidth <= 0 or h.shape != bank["h"].shape[1:] or b.shape[1] != bank["coefficients"].shape[1]:
        raise ValueError("Descriptor/basis contract mismatch")
    distances = (((bank["h"] - h) / bank["scale"]) ** 2).sum(axis=1)
    log_weight = -distances / (2 * bandwidth ** 2)
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    native_fields = bank["coefficients"] @ b.T
    mean = weight @ native_fields
    deviations = native_fields - mean
    covariance = (deviations.T * weight) @ deviations
    return {"weights": weight, "native_fields": native_fields, "mean": mean,
            "covariance": covariance, "effective_reference_patients": float(1 / (weight @ weight))}


def expected_quadratic(law, matrix):
    m = np.asarray(matrix)
    return float(law["mean"] @ m @ law["mean"] + np.trace(m @ law["covariance"]))


def empirical_report(law, report_function):
    return float(law["weights"] @ np.asarray([report_function(f) for f in law["native_fields"]]))
