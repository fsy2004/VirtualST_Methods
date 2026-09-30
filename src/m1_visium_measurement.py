"""Pure one-patient marker-fraction measurement, with no input-file access.

The plug-in noise estimator below is unbiased only under the working model
C_i | L_i, p_i ~ Binomial(L_i, p_i), conditionally independent across sites.
It does not estimate capture dependence, biological dispersion, patient risk,
calibration, or predictive efficacy. Operators and support must be frozen by
the caller before counts; this module cannot certify their provenance.
"""
from __future__ import annotations

import numpy as np

SCALE = 5000.0
_MAX_EXACT_FLOAT_INTEGER = 2**53


def _vector(value, name):
    original = np.asarray(value)
    if original.ndim != 1 or original.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a one-dimensional native-site vector')
    return original.astype(float)


def _precision_limit(value):
    # Inspect integers before float conversion: 2**53 + 1 rounds down to 2**53.
    original = np.asarray(value)
    if original.dtype.kind == 'u':
        return original > _MAX_EXACT_FLOAT_INTEGER
    if original.dtype.kind == 'i':
        return ((original > _MAX_EXACT_FLOAT_INTEGER)
                | (original < -_MAX_EXACT_FLOAT_INTEGER))
    return np.abs(original) > _MAX_EXACT_FLOAT_INTEGER


def summarize_marker_fraction(C, L, A, m, projection=None):
    """Summarize two fixed linear reports on one complete native support.

    C is the *combined* two-marker count, L the declared assay denominator.
    Every site requires finite exact integers 0 <= C <= L and L >= 2. Counts
    beyond 2**53 are unavailable because this implementation uses float64.
    Invalid observations make the entire packet unavailable, including sites
    with zero operator or spatial weight. They are never dropped or padded.
    Malformed vector/matrix shapes and spatial weights raise ValueError.

    A has exactly two rows. Nonnegative spatial masses m are normalized to
    sum one; the normalized weights are returned. Optional projection is a
    finite n-by-n *fixed* linear operator, intended to be H&E/geometry-only
    piecewise leaf averaging. Shape/finite checks cannot prove that intent or
    establish that a supplied matrix is a projector; provenance is external.

    The returned entry Boolean is only the declared technical measurement
    screen (both reports strictly above 2 sampling SD and corrected ZERO
    energy positive). It triggers no model fit or scientific decision.
    Arrays are returned as lists, so unavailable values can be JSON null.
    """
    c, total, mass = (_vector(C, 'C'), _vector(L, 'L'), _vector(m, 'm'))
    n = len(c)
    if n == 0 or total.shape != c.shape or mass.shape != c.shape:
        raise ValueError('C, L, and m require the same nonempty native support')
    operator = np.asarray(A, dtype=float)
    if operator.shape != (2, n) or not np.isfinite(operator).all():
        raise ValueError('A must be a finite matrix with exactly two native-site rows')
    if (not np.isfinite(mass).all() or np.any(mass < 0)
            or not np.isfinite(mass.sum()) or mass.sum() <= 0):
        raise ValueError('m must contain finite nonnegative masses with positive sum')
    mass = mass / mass.sum()
    fixed_projection = None
    if projection is not None:
        fixed_projection = np.asarray(projection, dtype=float)
        if (fixed_projection.shape != (n, n)
                or not np.isfinite(fixed_projection).all()):
            raise ValueError('projection must be a finite n-by-n fixed matrix')

    invalid = {
        'nonfinite_count_or_library': ~np.isfinite(c) | ~np.isfinite(total),
        'noninteger_count_or_library': ((np.isfinite(c) & (c != np.floor(c)))
                                        | (np.isfinite(total) & (total != np.floor(total)))),
        'float64_integer_precision_limit': _precision_limit(C) | _precision_limit(L),
        'library_below_two': total < 2,
        'count_outside_library': (c < 0) | (c > total),
    }
    bad = np.logical_or.reduce(list(invalid.values()))
    result = {
        'available': not bool(bad.any()),
        'available_count': 0 if bad.any() else 2,
        'configured_report_count': 2,
        'site_count': n,
        'retained_site_count': n,
        'invalid_site_indices': np.flatnonzero(bad).tolist(),
        'unavailable_reasons': {key: np.flatnonzero(mask).tolist()
                                for key, mask in invalid.items() if mask.any()},
        'scale': SCALE,
        'working_noise_model': 'conditional_independent_binomial',
        'scope': 'one_patient_technical_measurement_only',
        'normalized_mass': mass.tolist(),
        'projection_supplied': fixed_projection is not None,
        'field': None,
        'native_variance': None,
        'reports': None,
        'report_variance': None,
        'report_covariance': None,
        'report_sd': None,
        'margin_2sd': None,
        'above_2sd': None,
        'above_2sd_count': 0,
        'corrected_zero_energy': None,
        'spatial_mean': None,
        'spatial_mean_variance': None,
        'native_heterogeneity': None,
        'native_heterogeneity_noise': None,
        'corrected_native_heterogeneity': None,
        'projection': None,
        'technical_entry_eligible': False,
    }
    if bad.any():
        return result

    z = SCALE * c / total
    v = SCALE**2 * c * (total - c) / (total**2 * (total - 1))
    reports = operator @ z
    report_variance = (operator * operator) @ v
    margins = 2 * np.sqrt(report_variance)
    above = np.abs(reports) > margins
    corrected_zero = float(np.mean(reports**2 - report_variance))
    spatial_mean = float(mass @ z)
    heterogeneity = float(mass @ ((z - spatial_mean)**2))
    heterogeneity_noise = float((mass * (1 - mass)) @ v)
    result.update({
        'field': z.tolist(),
        'native_variance': v.tolist(),
        'reports': reports.tolist(),
        'report_variance': report_variance.tolist(),
        'report_covariance': ((operator * v) @ operator.T).tolist(),
        'report_sd': np.sqrt(report_variance).tolist(),
        'margin_2sd': margins.tolist(),
        'above_2sd': above.tolist(),
        'above_2sd_count': int(above.sum()),
        'corrected_zero_energy': corrected_zero,
        'spatial_mean': spatial_mean,
        'spatial_mean_variance': float((mass * mass) @ v),
        'native_heterogeneity': heterogeneity,
        'native_heterogeneity_noise': heterogeneity_noise,
        'corrected_native_heterogeneity': heterogeneity - heterogeneity_noise,
        'technical_entry_eligible': bool(above.all() and corrected_zero > 0),
    })
    if fixed_projection is not None:
        projected_operator = operator @ fixed_projection
        discrepancy_operator = projected_operator - operator
        projected_reports = projected_operator @ z
        projected_variance = (projected_operator**2) @ v
        discrepancy = discrepancy_operator @ z
        discrepancy_variance = (discrepancy_operator**2) @ v
        result['projection'] = {
            'reports': projected_reports.tolist(),
            'report_variance': projected_variance.tolist(),
            'report_covariance': ((projected_operator * v) @ projected_operator.T).tolist(),
            'report_difference_from_native': discrepancy.tolist(),
            'difference_variance': discrepancy_variance.tolist(),
            'corrected_squared_bias': (discrepancy**2 - discrepancy_variance).tolist(),
            'operator_provenance_verified_by_function': False,
        }
    return result
