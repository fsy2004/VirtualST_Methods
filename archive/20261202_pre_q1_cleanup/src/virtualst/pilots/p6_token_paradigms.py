"""P6 sub-spot feature maps, training boundaries, and numerical primitives."""

from dataclasses import dataclass

import numpy as np


QUANTILES = (.1, .25, .5, .75, .9)


def training_rows(patients, train, query):
    """Admit the complete set of rows for each fitting patient."""
    patients = np.asarray(patients)
    train, query = np.asarray(train, dtype=int), np.asarray(query, dtype=int)
    for rows in (train, query):
        if np.any((rows < 0) | (rows >= len(patients))) or len(np.unique(rows)) != len(rows):
            raise ValueError('invalid or repeated slide indices')
    donors = np.unique(patients[train])
    if not len(donors) or np.intersect1d(donors, patients[query]).size:
        raise ValueError('empty training partition or patient overlap')
    if not np.array_equal(np.sort(train), np.flatnonzero(np.isin(patients, donors))):
        raise ValueError('training partition omits slides from an admitted patient')
    return train


def spot_quantiles(tokens):
    return np.moveaxis(np.quantile(tokens, QUANTILES, axis=1), 0, -1).reshape(len(tokens), -1)


def nested_quantiles(spots):
    return np.quantile(spots, QUANTILES, axis=0).T.ravel()


def grid_energy(tokens):
    """Four-neighbor normalized Dirichlet energy, zero for constant grids."""
    z = np.asarray(tokens)
    if z.ndim != 3 or z.shape[1] != 196:
        raise ValueError('expected 196 row-major tokens per spot')
    z = z.reshape(len(z), 14, 14, -1)
    dx = np.diff(z, axis=2)
    dy = np.diff(z, axis=1)
    edge = (np.sum(dx * dx, axis=(1, 2, 3)) + np.sum(dy * dy, axis=(1, 2, 3))) / 364
    centered = z - z.mean(axis=(1, 2), keepdims=True)
    variance = np.sum(centered * centered, axis=(1, 2, 3)) / 196
    # After unit-RMS normalization, the formula's dimensionless floor is 1e-6.
    return np.divide(edge, variance * (2 + 1e-6), out=np.zeros_like(edge), where=variance > 0)


def scrambled_energy(tokens, rng):
    order = np.argsort(rng.random(tokens.shape[:2]), axis=1)
    return grid_energy(np.take_along_axis(tokens, order[..., None], axis=1))


def projection_energy(features, a, b, weight):
    """Weighted cross-energy of two residuals projected onto the same feature space."""
    a, b = np.asarray(a), np.asarray(b)
    weights = np.asarray(weight, dtype=float)
    weights = weights / weights.sum()
    if a.shape != b.shape or len(a) != len(weights) or np.any(weights < 0):
        raise ValueError('incompatible residuals or weights')
    root = np.sqrt(weights)
    u, s, _ = np.linalg.svd(np.asarray(features) * root[:, None], full_matrices=False)
    basis = u[:, s > (s[0] * 1e-10 if len(s) else 0)]
    shape = (len(root),) + (1,) * (a.ndim - 1)
    return np.sum((basis.T @ (a * root.reshape(shape))) * (basis.T @ (b * root.reshape(shape))), axis=0)


def neighborhood(x, indices, quantiles=False):
    """Spatial block features computed using the full H&E section."""
    if quantiles:
        blocks = [spot_quantiles(x[block]) for block in (indices[:, :6], indices)]
        return np.column_stack((x, *blocks)).astype(np.float32)
    return np.column_stack((x, x[indices[:, :6]].mean(1), x[indices].mean(1)))


@dataclass
class FeaturePCA:
    mean: np.ndarray
    scale: np.ndarray
    axes: np.ndarray

    def __call__(self, x):
        return ((x - self.mean) / self.scale) @ self.axes


def fit_pca(x, weights, rank, standardize=True):
    """Weighted training PCA, with fixed random range finding for wide spot banks."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mean = (w.astype(np.float32) @ x).astype(np.float32)
    z = x - mean
    if standardize:
        scales = np.sqrt(w.astype(np.float32) @ np.square(z))
        scales = np.where(scales > 1e-7, scales, 1)
    else:
        scales = np.ones(x.shape[1], dtype=np.float32)
    z *= np.sqrt(w[:, None]).astype(np.float32) / scales
    if min(z.shape) > max(128, rank + 16):
        sketch = np.random.default_rng(419).standard_normal((z.shape[1], rank + 16), dtype=np.float32)
        q = np.linalg.qr(z @ sketch, mode='reduced')[0]
        q = np.linalg.qr(z @ (z.T @ q), mode='reduced')[0]
        z = q.T @ z
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    keep = min(rank, int(np.sum(s > s[0] * 1e-7)))
    axes = vt[:keep].copy()
    index = np.argmax(np.abs(axes), axis=1)
    axes *= np.sign(axes[np.arange(keep), index, None])
    return FeaturePCA(mean, scales, axes.T.copy())


def token_histograms(tokens, dictionary):
    z = np.asarray(tokens, dtype=np.float32)
    flat = z.reshape(-1, z.shape[-1])
    distances = np.sum(dictionary * dictionary, axis=1) - 2 * (flat @ dictionary.T)
    labels = distances.argmin(axis=1).reshape(z.shape[:2])
    bins = np.arange(len(z))[:, None] * len(dictionary)
    return (np.bincount((labels + bins).ravel(), minlength=len(z) * len(dictionary))
            .reshape(len(z), -1).astype(np.float32) / z.shape[1])


def median_bandwidth(sample, rng, pairs=8192):
    a, b = rng.integers(0, len(sample), size=(2, pairs))
    d = np.sqrt(np.sum((sample[a] - sample[b]) ** 2, axis=1))
    if not np.any(d > 0):
        raise ValueError('training tokens have no pairwise variation')
    return float(np.median(d[d > 0]))


def rff_embedding(tokens, frequency, phase):
    z = np.asarray(tokens, dtype=np.float32)
    values = z @ frequency
    values += phase
    np.cos(values, out=values)
    return values.mean(1) * np.float32(np.sqrt(2 / len(phase)))


def count_composition(h, theta, adjustment=None):
    rates = h @ theta
    if adjustment is not None:
        rates *= np.exp(adjustment)
    return rates / rates.sum(axis=1, keepdims=True)


def multiplicative_deconvolution(h, y, iterations=180, weights=None, equal_rates=False):
    """Monotone EM/MM on the conditional multinomial likelihood.

    With free row totals, fix the global scale by setting the mean row total to one.
    With equal row totals, the M-step normalizes each row and the objective is convex.
    """
    h, y = np.asarray(h, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not np.allclose(h.sum(1), 1) or (h < 0).any() or (y < 0).any():
        raise ValueError('nonnegative counts and simplex mixtures required')
    if weights is not None:
        y = y * np.asarray(weights)[:, None]
    library = y.sum(1, keepdims=True)
    marginal = y.sum(0)
    if not library.sum() or not np.any(h.sum(0)):
        raise ValueError('empty count likelihood')
    active = h.sum(0) > 0
    theta = np.broadcast_to((marginal + 1e-9) / (marginal.sum() + y.shape[1]*1e-9),
                            (h.shape[1], y.shape[1])).copy()
    trace = []
    total = library.sum()
    for step in range(iterations + 1):
        rates = h @ theta
        norm = rates.sum(1, keepdims=True)
        likelihood = np.sum(y * (np.log(np.maximum(rates, 1e-300)) - np.log(norm))) / total
        if trace and likelihood < trace[-1] - 1e-11:
            raise ArithmeticError(f'likelihood decreased at step {step}')
        trace.append(float(likelihood))
        if step == iterations:
            break
        allocated = theta * (h.T @ (y / np.maximum(rates, 1e-300)))
        divisor = allocated.sum(1, keepdims=True) if equal_rates else h.T @ (library / norm)
        np.divide(allocated, divisor, out=theta, where=(divisor > 0) & active[:, None])
        if not equal_rates:
            theta /= theta.sum(1)[active].mean()
    return theta, np.asarray(trace)


MARKER_GROUPS = {
    'epithelial': 'EPCAM KRT8 KRT18 KRT19 TACSTD2 MUC1',
    'luminal': 'ESR1 PGR FOXA1 GATA3 KRT8 KRT18 MUC1 SCGB2A2',
    'basal': 'KRT5 KRT14 KRT17 TP63 ACTA2 MYLK',
    'her2': 'ERBB2 GRB7 STARD3 PGAP3 MIEN1',
    'stromal': 'COL1A1 COL1A2 COL3A1 DCN LUM FAP ACTA2 VIM COL6A1',
    'immune': 'PTPRC CD3D CD3E CD8A MS4A1 CD79A LST1 TYROBP FCER1G HLA-DRA',
    'proliferation': 'MKI67 TOP2A PCNA BIRC5 UBE2C CDK1 CCNB1',
}


def marker_attribution(loadings, symbols, mean_expression, zero_fraction):
    symbols = np.asarray(symbols, dtype=str)
    mt = np.char.startswith(symbols, 'MT-')
    ribosome = np.char.startswith(symbols, 'RPL') | np.char.startswith(symbols, 'RPS')
    stress = np.isin(symbols, 'FOS JUN JUNB EGR1 HSPA1A HSP90 HSP90AA1 HSP90AB1'.split())
    technical = np.column_stack((mt, ribosome, stress, mean_expression, zero_fraction))
    biological = np.column_stack([np.isin(symbols, v.split()) for v in MARKER_GROUPS.values()])
    base = np.mean((loadings - loadings.mean(0))**2, axis=0)

    def residual(design):
        x = np.column_stack((np.ones(len(design)), design))
        return np.mean((loadings - x @ np.linalg.lstsq(x, loadings, rcond=None)[0])**2, axis=0)

    t, b, both = (residual(x) for x in (technical, biological, np.column_stack((technical, biological))))
    return dict(technical_r2=1-t/base, biological_r2=1-b/base, joint_r2=1-both/base,
                technical_partial_r2=1-both/b, biological_partial_r2=1-both/t,
                technical_support=technical[:, :3].sum(0), biological_support=biological.sum(0),
                mapped=int(np.count_nonzero(symbols != '')))
