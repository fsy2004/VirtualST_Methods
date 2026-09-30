"""New prospective measured marker-fraction report, separate from frozen M1A.

Binomial sampling identities are conditional measurement-model calculations.
They do not estimate biological dispersion, dependence or patient risk.
"""
from __future__ import annotations

import numpy as np

SCALE = 5000.0  # CP10k mean of two fixed marker channels.


def compartment_operator(geometry):
    """Freeze count-ID/annotation support before values; never use marker zeros."""
    labels = np.asarray(geometry['compartments'])
    present = np.asarray(geometry['count_row_present'], dtype=bool)
    plus = (labels == 'connective tissue') & present
    minus = (labels == 'invasive cancer') & present
    if plus.sum() < 2 or minus.sum() < 2:
        return None
    return plus.astype(float) / plus.sum() - minus.astype(float) / minus.sum()


def measured_fraction(marker_counts, library_totals):
    c, total = np.asarray(marker_counts, float), np.asarray(library_totals, float)
    if c.ndim != 2 or c.shape[1] != 2 or total.shape != (len(c),):
        raise ValueError('exact two-marker/site contract required')
    ok = np.isfinite(c).all(axis=1) & np.isfinite(total) & (total > 1)
    combined = c.sum(axis=1)
    if np.any(ok & ((combined < 0) | (combined > total))):
        raise ValueError('marker count inconsistent with stored library')
    fraction = np.full(len(c), np.nan)
    variance = np.full(len(c), np.nan)
    fraction[ok] = SCALE * combined[ok] / total[ok]
    variance[ok] = SCALE**2 * combined[ok] * (total[ok]-combined[ok]) / (
        total[ok]**2 * (total[ok]-1))
    return fraction, variance


def report_observation(operator, fraction, variance):
    if operator is None:
        return {'available': False, 'reason': 'insufficient_metadata_compartment_support'}
    a, z, v = map(lambda t: np.asarray(t, float), (operator, fraction, variance))
    need = a != 0
    if not np.isfinite(z[need]).all() or not np.isfinite(v[need]).all():
        return {'available': False, 'reason': 'required_library_or_marker_unavailable'}
    tau = float(a[need] @ z[need])
    sampling_var = float((a[need]**2) @ v[need])
    return {'available': True, 'contrast': tau,
            'conditional_independent_sampling_variance_estimate': sampling_var,
            'noise_corrected_zero_squared_error': tau*tau-sampling_var,
            'operational_margin': 2*np.sqrt(sampling_var),
            'above_operational_margin': bool(abs(tau) > 2*np.sqrt(sampling_var)),
            'positive_support': int((a > 0).sum()), 'negative_support': int((a < 0).sum())}
