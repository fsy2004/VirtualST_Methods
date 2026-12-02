"""Patient-balanced slope estimators and held-section diagnostics for P7."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def amplitude(signal, variance, covariance):
    """Use signed alignment; with a constant predictor the optimal scale is undefined."""
    t = np.sqrt(ratio(variance, signal))
    rho = ratio(covariance, np.sqrt(np.maximum(variance * signal, 0)))
    rho = np.where((variance == 0) & (signal > 0), 0, rho)
    direction, loss = rho**2, (t - rho)**2
    return dict(feve=ratio(2 * covariance - variance, signal), t=t, rho=rho,
                direction_ceiling=direction, amplitude_loss=loss,
                alpha=ratio(covariance, variance),
                amplitude_mismatch=(direction >= .10) & (variance > 2 * covariance),
                direction_mismatch=direction < .05)


def procrustes(covariance):
    left, singular, right = np.linalg.svd(covariance)
    orthogonal = left @ right
    proper = left.copy()
    proper[:, -1] *= np.linalg.det(orthogonal)
    rotation = proper @ right
    stretch = (right.T * singular) @ right
    return dict(rotation=rotation, reflection=np.linalg.det(orthogonal) < 0,
                proper_rotation_residual=np.linalg.norm(rotation - orthogonal),
                plane_angles_degrees=np.sort(np.abs(np.angle(np.linalg.eigvals(rotation), deg=True))),
                axis_angles_degrees=np.degrees(np.arccos(np.clip(np.diag(rotation), -1, 1))),
                principal_stretches=singular, stretch=stretch)


def projector(features, weights, rank=None):
    """Orthonormal basis in sqrt(W) coordinates, using the P6 SVD cutoff."""
    u, s, _ = np.linalg.svd(features * np.sqrt(weights[:, None]), full_matrices=False)
    keep = np.count_nonzero(s > s[0] * 1e-10)
    if rank is not None and keep != rank:
        raise ValueError(f'Expected projection rank {rank}, got {keep}')
    return u[:, :keep]


def projection_decomposition(features, a, b, h, weights, patients=None, reference=None):
    """Arrays are spot × fission seed × program, with a fixed correction per spot."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    a, b, h = (np.asarray(x, dtype=float) for x in (a, b, h))
    shape = a.shape
    root = np.sqrt(weights[:, None])
    basis = projector(features, weights)
    aw, bw, hw = [root * x.reshape(len(root), -1) for x in (a, b, h)]
    ab, bb, hb = (basis.T @ x for x in (aw, bw, hw))
    h_perp = hw - basis @ hb
    energy = lambda x: x.reshape(shape[1:])
    result = dict(q=energy((ab * bb).sum(0)),
                  actual=energy((hw * (aw + bw - hw)).sum(0)),
                  mismatch=energy(((ab - hb) * (bb - hb)).sum(0)),
                  outside=energy((h_perp * (aw + bw - h_perp)).sum(0)))
    if patients is not None:
        ids = np.unique(patients)
        contributions = [(basis[patients == p].T @ aw[patients == p],
                          basis[patients == p].T @ bw[patients == p]) for p in ids]
        la, lb = (np.stack(x) for x in zip(*contributions))
        cross = np.einsum('pid,qid->pqd', la, lb).reshape(len(ids), len(ids), *shape[1:])
        diagonal = np.einsum('ppsk->sk', cross)
        result.update(patients=ids, patient_terms=cross, diagonal=diagonal,
                      cross=result['q'] - diagonal)
        loo = []
        for p in ids:
            keep = patients != p
            q = projector(features[keep], weights[keep])
            loo.append(energy(((q.T @ aw[keep]) * (q.T @ bw[keep])).sum(0) / weights[keep].sum()))
        result['leave_one_out'] = np.array(loo)
    if reference is not None:
        rw = root * (features @ reference)
        norm = np.sum(rw**2, axis=0)
        va = ratio(np.einsum('nsk,nk->sk', aw.reshape(shape), rw), norm)
        vb = ratio(np.einsum('nsk,nk->sk', bw.reshape(shape), rw), norm)
        result.update(parallel=va * vb * norm, scale_a=va, scale_b=vb)
        result['orthogonal'] = result['q'] - result['parallel']
    return result


def spatial_spectrum(features, neighbors):
    """Basis of the unweighted, symmetrized section adjacency Laplacian."""
    n = len(features)
    adjacency = np.zeros((n, n))
    adjacency[np.arange(n)[:, None], neighbors] = 1
    adjacency = np.maximum(adjacency, adjacency.T)
    laplacian = np.diag(adjacency.sum(1)) - adjacency
    eigenvalues, basis = np.linalg.eigh(laplacian)
    return basis, eigenvalues, basis.T @ center(features.astype(float))


def spatial_null(spectra, rng):
    """Randomize spatial phases while retaining every graph spectral cross-moment."""
    out = []
    for basis, eigenvalues, coefficients in spectra:
        signs = rng.choice((-1, 1), size=len(eigenvalues))
        signs[eigenvalues <= 1e-10] = 1
        out.append(basis @ (coefficients * signs[:, None]))
    return out


def spatial_coherence(x, neighbors):
    """Neighbor cross-energy divided by marginal energy, averaged across axes."""
    z = center(np.asarray(x, dtype=float))
    return ratio(np.sum(z * z[neighbors]), np.sum(z**2)).item()


def sister_pairs(patients):
    patients = np.asarray(patients)
    return [(int(i), int(j)) for p in np.unique(patients)
            for i, j in combinations(np.flatnonzero(patients == p), 2)]


def mantel(distance, transfer, permutations=999, seed=1729):
    """Two-sided test on symmetric transfers; joint row/column patient relabeling."""
    distance, transfer = np.asarray(distance), np.asarray(transfer)
    if distance.shape != transfer.shape or not np.allclose(distance, distance.T):
        raise ValueError('Mantel requires aligned patient matrices and symmetric distances')
    ij = np.triu_indices(len(distance), 1)
    similarity = (transfer + transfer.T) / 2
    x, y = distance[ij], similarity[ij]
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(scale) or scale == 0:
        return dict(r=np.nan, p=np.nan, permutations=permutations)
    r = x @ y / scale
    rng = np.random.default_rng(seed)
    indices = np.array([rng.permutation(len(distance)) for _ in range(permutations)])
    null = (similarity[indices[:, ij[0]], indices[:, ij[1]]] - similarity[ij].mean()) @ x / scale
    return dict(r=r, p=(1 + np.count_nonzero(np.abs(null) >= abs(r))) / (permutations + 1),
                permutations=permutations)


def patient_moments(x, y, patients):
    """Slice-balanced, then patient-balanced, within-section sufficient statistics."""
    rows = np.asarray(patients)
    groups = [np.flatnonzero(rows == p) for p in np.unique(rows)]
    gram = np.stack([a.T @ a / len(a) for a in x])
    cross = np.stack([a.T @ b / len(a) for a, b in zip(x, y)])
    return np.stack([gram[g].mean(0) for g in groups]), cross, groups


def stable_slopes(gram, cross, groups, penalty, penalty_ratio):
    """Estimate reproducible cross-moment variance with distinct sister sections."""
    means = np.stack([cross[g].mean(0) for g in groups])
    repeated = [cross[g] for g in groups if len(g) > 1]
    if repeated:
        repeat_means = np.stack([r.mean(0) for r in repeated])
        n = len(repeat_means)
        within = np.mean([(r.sum(0)**2 - (r**2).sum(0)) / (len(r) * (len(r)-1))
                          for r in repeated], axis=0)
        between = ((repeat_means.sum(0)**2 - (repeat_means**2).sum(0)) / (n * (n - 1))
                   if n > 1 else within)
        variance = np.maximum(within - between, 0)
    else:
        variance = np.zeros_like(means[0])
    norm = variance.mean(0)
    variance = np.divide(variance, norm, out=np.zeros_like(variance), where=norm > 0)
    system = gram.mean(0)[None] + penalty * np.eye(gram.shape[-1])[None] * (
        1 + penalty_ratio * variance.T[:, None, :])
    slopes = np.linalg.solve(system, means.mean(0).T[..., None])[..., 0].T
    return slopes, variance


def positive_semidefinite(x):
    values, vectors = np.linalg.eigh(x)
    return (vectors * np.maximum(values, 0)[..., None, :]) @ vectors.swapaxes(-1, -2)


def rema(x, y, patients, penalty):
    """Multivariate generalized DerSimonian–Laird method of moments, per response."""
    patients = np.asarray(patients)
    d = x[0].shape[1]
    eye = np.eye(d)
    estimates, variances = [], []
    for p in np.unique(patients):
        ids = np.flatnonzero(patients == p)
        a, b = (np.concatenate([rows[i] for i in ids]) for rows in (x, y))
        gram = a.T @ a
        inverse = np.linalg.solve(gram + len(a) * penalty * eye, eye)
        beta = inverse @ (a.T @ b)
        residual = b - a @ beta
        # Spatial dependence is addressed by section cluster scores; the
        # model-based component gives positive support with two or three slices.
        scores, start = [], 0
        for i in ids:
            end = start + len(x[i])
            scores.append(inverse @ (a[start:end].T @ residual[start:end]))
            start = end
        scores = np.stack(scores)
        if len(ids) > 1:
            scores -= scores.mean(0)
        clustered = np.einsum('sik,sjk->kij', scores, scores) * len(ids) / max(len(ids) - 1, 1)
        variance = np.maximum(np.sum(residual**2, axis=0) / max(len(a) - d, 1), 1e-10)
        variances.append(clustered + variance[:, None, None] * inverse)
        estimates.append(beta.T)
    beta, sampling = np.stack(estimates), np.stack(variances)
    weights = 1 / np.trace(sampling, axis1=-2, axis2=-1)
    weights /= weights.sum(0)
    delta = beta - np.einsum('pk,pki->ki', weights, beta)
    scatter = np.einsum('pk,pki,pkj->kij', weights, delta, delta)
    correction = np.einsum('pk,pkij->kij', weights * (1 - weights), sampling)
    heterogeneity = positive_semidefinite(
        (scatter - correction) / np.maximum(1 - (weights**2).sum(0), 1e-12)[:, None, None])
    precision = np.linalg.inv(sampling + heterogeneity)
    common = np.linalg.solve(precision.sum(0), (precision @ beta[..., None]).sum(0))[..., 0]
    return common.T, heterogeneity, beta.transpose(0, 2, 1), sampling


def weighted_quantiles(x, weights, q):
    order = np.argsort(x, axis=0, kind='stable')
    mass = np.cumsum(weights[order], axis=0)
    mass /= mass[-1]
    return np.stack([np.interp(q, mass[:, i], x[order[:, i], i]) for i in range(x.shape[1])], axis=1)


def assign_anchors(x, centers):
    return np.argmin(np.sum(centers**2, axis=1) - 2 * x @ centers.T, axis=1)


@dataclass
class Support:
    centers: np.ndarray
    protected: np.ndarray
    axes: np.ndarray
    limits: np.ndarray

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        labels = assign_anchors(x, self.centers)
        out = x.copy()
        for k, limits in enumerate(self.limits):
            mask = labels == k
            if mask.sum() >= 32:
                z = center(x[mask]) @ self.axes
                delta = center(np.clip(z, *limits) - z) @ self.axes.T
                out[mask] += delta
        return out, labels


def fit_support(blocks, weights, seed, drift_rank=3):
    """Train hard anchors and high between-section variance axes in their complement."""
    x = np.asarray(np.concatenate(blocks), dtype=float)
    weights = weights / weights.sum()
    rng = np.random.default_rng(seed)
    seeds = [rng.choice(len(x), p=weights)]
    for _ in range(2):
        dist = np.square(x[:, None] - x[seeds]).sum(2).min(1)
        mass = dist * weights
        seeds.append(rng.choice(len(x), p=mass / mass.sum()))
    anchors = x[seeds].copy()
    for _ in range(60):
        labels = assign_anchors(x, anchors)
        updated = np.stack([np.average(x[labels == k], axis=0, weights=weights[labels == k])
                            if np.any(labels == k) else anchors[k] for k in range(3)])
        if np.allclose(anchors, updated, atol=1e-10, rtol=0):
            break
        anchors = updated
    labels = assign_anchors(x, anchors)
    _, s, vh = np.linalg.svd(anchors[1:] - anchors[0], full_matrices=True)
    rank = np.count_nonzero(s > s[0] * 1e-12)
    protected, remainder = vh[:rank].T, vh[rank:].T
    residual = x.copy()
    cursor = 0
    variance, mass = [], []
    for block in blocks:
        idx = np.arange(cursor, cursor + len(block))
        cursor += len(block)
        for k in range(3):
            rows = idx[labels[idx] == k]
            if len(rows):
                residual[rows] = center(x[rows])
        z = residual[idx] @ remainder
        variance.append((z.T * weights[idx]) @ z / weights[idx].sum())
        mass.append(weights[idx].sum())
    # Contrast high slice-to-slice dispersion of within-anchor variances.
    variance, mass = np.stack(variance), np.asarray(mass)
    delta = variance - np.average(variance, axis=0, weights=mass)
    drift = np.einsum('s,sij,sjk->ik', mass, delta, delta)
    axes = remainder @ np.linalg.eigh(drift)[1][:, -drift_rank:]
    limits = np.stack([weighted_quantiles(residual[labels == k] @ axes, weights[labels == k], [.02, .98])
                       for k in range(3)])
    return Support(anchors, protected, axes, limits)


def shape_weights(distance, min_neighbors=8):
    """Smallest grid bandwidth with effective neighbor count at least eight."""
    if len(distance) < min_neighbors:
        raise ValueError('Insufficient distinct training neighbors')
    z = (distance - distance.min()) / max(float(np.median(distance)), 1e-12)
    bandwidth = np.r_[2. ** np.arange(-6, 9, dtype=float), np.inf]
    w = np.exp(-z[None]**2 / (2 * bandwidth[:, None]**2))
    w /= w.sum(1, keepdims=True)
    return w[np.flatnonzero(1 / np.sum(w**2, axis=1) >= min_neighbors)[0]]

