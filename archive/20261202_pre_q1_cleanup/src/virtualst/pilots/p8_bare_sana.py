"""Training-only BARE readouts and H&E-only alignment for Pilot P8."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


CELLS = {
    'Clipped_Linear_Pooled': ('linear', 0),
    'Clipped_Linear_REMA': ('linear', 8),
    'Bounded_Additive_Pooled': ('additive', 0),
    'BARE_FullWidth': ('additive', 8),
    'BARE_Compact256': ('compact', 4),
}
PENALTIES = (.1, 1., 10., 100.)
ETAS = (0., .25, .5, 1.)


def center(x):
    return x - x.mean(axis=0)


def weights(patient, section):
    """Equal patient mass, split equally across sections, then spots."""
    section = np.asarray(section)
    _, first, index, size = np.unique(section, return_index=True, return_inverse=True,
                                     return_counts=True)
    patient = np.asarray(patient)
    donors, group, sections = np.unique(patient[first], return_inverse=True, return_counts=True)
    if np.any(patient != patient[first][index]):
        raise ValueError('A section must belong to exactly one patient')
    return 1. / (len(donors) * sections[group[index]] * size[index])


def patient_split(patient, train, valid):
    patient = np.asarray(patient)
    donors = np.unique(patient[train])
    if (not len(donors) or not len(valid) or np.intersect1d(donors, patient[valid]).size
            or not np.array_equal(np.sort(train), np.flatnonzero(np.isin(patient, donors)))):
        raise ValueError('Patient leakage or incomplete fitting patient')


def patient_mse(y, pred, patient):
    row_loss = np.mean((y - pred)**2, axis=1)
    donors, index = np.unique(patient, return_inverse=True)
    return dict(zip(donors, np.bincount(index, row_loss) / np.bincount(index)))


def pca(x, w, rank):
    mu = w @ x
    z = x - mu
    _, axes = np.linalg.eigh((z.T * w) @ z)
    return mu, np.ascontiguousarray(axes[:, -rank:][:, ::-1])


@dataclass
class Basis:
    limits: np.ndarray
    knots: np.ndarray
    projection: tuple | None
    linear: bool
    scale: np.ndarray | None = None

    @classmethod
    def fit(cls, x, w, kind):
        projection = pca(x, w, 32) if kind == 'compact' else None
        linear = kind != 'compact'
        if projection is not None:
            mu, axes = projection
            x = (x - mu) @ axes
        limits = np.quantile(x, (.005, .995), axis=0)
        q = {'linear': (), 'additive': (.25, .5, .75),
             'compact': np.arange(1, 9) / 9}[kind]
        knots = np.quantile(np.clip(x, *limits), q, axis=0)
        return cls(limits, knots, projection, linear)

    def __call__(self, x, section):
        if self.projection is not None:
            mu, axes = self.projection
            x = (x - mu) @ axes
        x = np.clip(x, *self.limits)
        columns = [x] if self.linear else []
        columns.extend(np.maximum(x - knot, 0) for knot in self.knots)
        z = np.concatenate(columns, axis=1)
        for s in np.unique(section):
            take = section == s
            z[take] -= z[take].mean(axis=0)
        return z if self.scale is None else z / self.scale


def ridge_path(x, y, w, penalties, *, iterative=False):
    """Patient-weighted ridge; blockwise float64 CG for the wide hinge design."""
    rhs = x.T @ (w[:, None] * y)
    if not iterative:
        values, vectors = np.linalg.eigh((x.T * w) @ x)
        return {a: vectors @ ((vectors.T @ rhs) / (np.maximum(values, 0)[:, None] + a))
                for a in penalties}

    diagonal = np.einsum('n,nd,nd->d', w, x, x)[:, None]

    def gram(v):
        out = np.zeros_like(v)
        for start in range(0, len(x), 2048):
            rows = slice(start, start + 2048)
            block = x[rows]
            out += block.T @ (w[rows, None] * (block @ v))
        return out

    solutions = {}
    coef = np.zeros_like(rhs)
    tol = 1e-9 * np.maximum(np.linalg.norm(rhs, axis=0), 1e-12)
    for a in sorted(penalties, reverse=True):
        r = rhs - (gram(coef) + a * coef)
        direction = r / (diagonal + a)
        previous = (r * direction).sum(axis=0)
        for _ in range(600):
            active = np.linalg.norm(r, axis=0) > tol
            if not np.any(active):
                break
            direction[:, ~active] = 0
            h = gram(direction) + a * direction
            step = np.divide(previous, (direction * h).sum(axis=0),
                             out=np.zeros_like(previous), where=active)
            coef += direction * step
            r -= h * step
            z = r / (diagonal + a)
            current = (r * z).sum(axis=0)
            direction = z + direction * np.divide(current, previous,
                                                  out=np.zeros_like(previous), where=active)
            previous = current
        if np.any(np.linalg.norm(rhs - gram(coef) - a * coef, axis=0) > 2 * tol):
            raise ArithmeticError(f'Wide ridge failed its residual certificate at alpha={a}')
        solutions[a] = coef.copy()
    return solutions


def local_slopes(x, y, patient, section, alpha):
    """Per-patient ridge estimates and section-cluster sandwich covariance."""
    slopes, covariance = [], []
    for donor in np.unique(patient):
        select = patient == donor
        z, r, groups = x[select], y[select], section[select]
        w = weights(patient[select], groups)
        bread = np.linalg.inv((z.T * w) @ z + alpha * np.eye(z.shape[1]))
        beta = bread @ (z.T @ (w[:, None] * r))
        score = w[:, None] * (r - z @ beta)
        index = np.unique(groups, return_inverse=True)[1]
        n = index.max() + 1
        if n > 1:
            influence = np.stack([z[index == j].T @ score[index == j] for j in range(n)])
            influence -= influence.mean(axis=0)
            influence = (bread @ influence) * np.sqrt(n / (n - 1))
        else:
            # Within-section score covariance is the one-cluster sensitivity rule.
            influence = (z @ bread)[:, :, None] * score[:, None, :]
        slopes.append(beta)
        covariance.append(np.einsum('srk,stk->krt', influence, influence))
    return np.stack(slopes), np.stack(covariance)


def rema_update(z, residual, patient, section, alpha):
    """Diagonal DerSimonian–Laird T and full (S_p + T)^-1 GLS per program."""
    beta, cov = local_slopes(z, residual, patient, section, alpha)
    marginal = np.diagonal(cov, axis1=-2, axis2=-1).transpose(0, 2, 1)
    floor = np.maximum(np.mean(marginal, axis=0) * 1e-6, 1e-10)
    w = 1 / (marginal + floor)
    total = w.sum(axis=0)
    mean = (w * beta).sum(axis=0) / total
    q = (w * (beta - mean)**2).sum(axis=0)
    denom = total - (w**2).sum(axis=0) / total
    tau = np.maximum(q - (len(beta) - 1), 0) / np.maximum(denom, 1e-30)
    diag = np.eye(z.shape[1]) * (tau + floor).T[:, None, :]
    precision = np.linalg.inv(cov + diag)
    weighted = (precision @ beta.transpose(0, 2, 1)[..., None]).sum(axis=0)
    return np.linalg.solve(precision.sum(axis=0), weighted)[..., 0].T, tau


@dataclass
class Readout:
    basis: Basis
    beta: np.ndarray
    limits: np.ndarray
    tau: np.ndarray | None

    def predict(self, x, section):
        p = self.basis(x, section) @ self.beta
        return np.clip(p, *self.limits)


def fit_readouts(x, y, patient, section, kind, ranks, penalties=PENALTIES):
    """Share the exact pooled fit between the two cells in a basis family."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    patient, section = np.asarray(patient), np.asarray(section)
    w = weights(patient, section)
    basis = Basis.fit(x, w, kind)
    z = basis(x, section)
    basis.scale = np.sqrt(np.einsum('n,nd,nd->d', w, z, z))
    basis.scale[basis.scale < 1e-8] = 1
    z /= basis.scale
    limits = np.quantile(y, (.005, .995), axis=0)
    pooled = ridge_path(z, y, w, penalties, iterative=kind == 'additive')
    rank = min(max(ranks), z.shape[1])
    if rank:
        _, q = pca(z, w, rank)
        low = z @ q
    result = {}
    for a, beta in pooled.items():
        for r in ranks:
            tau = None
            coef = beta
            if r:
                correction, tau = rema_update(low[:, :r], y - z @ beta, patient, section, a)
                coef = beta + q[:, :r] @ correction
            result[r, a] = Readout(basis, coef, limits, tau)
    return result


def procrustes(source, reference, eta, mass=None):
    """Row-vector alignment with the minimum-motion completion of null directions."""
    source, reference = np.asarray(source), np.asarray(reference)
    d = source.shape[1]
    mass = np.ones(len(source)) if mass is None else np.asarray(mass)
    cov = (source.T * mass) @ reference
    u, s, vt = np.linalg.svd(cov)
    rank = np.count_nonzero(s > s[0] * 1e-10)
    v = vt.T
    u0, v0 = u[:, rank:], v[:, rank:]
    a, _, bt = np.linalg.svd(u0.T @ v0)
    rotation = u[:, :rank] @ v[:, :rank].T + u0 @ (a @ bt) @ v0.T
    left, _, right = np.linalg.svd((1 - eta) * np.eye(d) + eta * rotation)
    return left @ right


def distances(x, centers):
    return (x*x).sum(1)[:, None] + (centers*centers).sum(1) - 2 * x @ centers.T


@dataclass
class Anchors:
    mean: np.ndarray
    axes: np.ndarray
    centers: np.ndarray
    coverage: np.ndarray

    def align(self, x, eta):
        if eta == 0:
            return x
        z = (x - self.mean) @ self.axes
        labels = distances(z, self.centers).argmin(axis=1)
        counts = np.bincount(labels, minlength=len(self.centers))
        valid = (counts >= max(4, int(np.ceil(.01 * len(x))))) & (self.coverage > .5)
        if valid.sum() < 2:
            return x
        local = np.stack([z[labels == k].mean(0) for k in np.flatnonzero(valid)])
        r = procrustes(local, self.centers[valid], eta)
        return x + (z @ r - z) @ self.axes.T


def fit_anchors(x, patient, section, seed, rank=32, k=6):
    w = weights(patient, section)
    mu, axes = pca(x, w, rank)
    z = (x - mu) @ axes
    rng = np.random.default_rng(seed)
    centers = [z[rng.choice(len(z), p=w)]]
    for _ in range(k - 1):
        prob = np.maximum(distances(z, np.asarray(centers)).min(1), 0) * w
        centers.append(z[rng.choice(len(z), p=prob / prob.sum() if prob.sum() else w)])
    centers = np.stack(centers)
    for _ in range(100):
        labels = distances(z, centers).argmin(axis=1)
        new = np.stack([np.average(z[labels == j], axis=0, weights=w[labels == j])
                        if np.any(labels == j) else centers[j] for j in range(k)])
        if np.allclose(new, centers, rtol=0, atol=1e-9):
            break
        centers = new
    labels = distances(z, centers).argmin(axis=1)
    donors = np.unique(patient)
    coverage = np.array([np.unique(patient[labels == j]).size / len(donors) for j in range(k)])
    return Anchors(mu, axes, centers, coverage)


def sister_pairs(patient, test):
    return [(s, t) for donor in np.unique(patient[test])
            for a, b in combinations([i for i in test if patient[i] == donor], 2)
            for s, t in ((a, b), (b, a))]


def section_feve(pred, halves):
    h = halves - halves.mean(axis=2, keepdims=True)
    p = center(pred)
    sig = (h[:, 0] * h[:, 1]).mean(axis=(0, 1))
    explained = (2 * p * h.mean(axis=(0, 1)) - p*p).mean(axis=0)
    return np.divide(explained, sig, out=np.full_like(sig, np.nan), where=sig > 0)


STAIN = np.array([[.650, .072], [.704, .990], [.286, .105]])
STAIN /= np.linalg.norm(STAIN, axis=0)


def rgb_to_od(rgb):
    return -np.log((np.asarray(rgb, dtype=float) + 1) / 256)


def od_to_rgb(od):
    return 256 * np.exp(-np.asarray(od)) - 1


def stain_perturbations(rgb, delta=.03):
    """Paired log-concentration and independent, plane-tangent angular changes."""
    od = rgb_to_od(rgb)
    concentration = np.maximum(od @ np.linalg.pinv(STAIN.T), 0)
    background = od - concentration @ STAIN.T
    tangent = STAIN[:, ::-1] - STAIN * (STAIN[:, 0] @ STAIN[:, 1])
    tangent /= np.linalg.norm(tangent, axis=0)
    for j in range(4):
        pair = []
        a = j % 2
        for sign in (1, -1):
            matrix = STAIN.copy()
            if j < 2:
                matrix[:, a] *= np.exp(sign * delta)
            else:
                matrix[:, a] = np.cos(delta) * STAIN[:, a] + sign * np.sin(delta) * tangent[:, a]
            pair.append(np.clip(od_to_rgb(background + concentration @ matrix.T), 0, 255))
        yield pair


def central_difference(positive, negative, delta):
    return (np.asarray(positive, dtype=float) - negative) / (2 * delta)


def stain_axes(jacobian, rank):
    j = np.asarray(jacobian, dtype=float).reshape(-1, jacobian.shape[-1])
    _, singular, vt = np.linalg.svd(j, full_matrices=False)
    if rank > np.count_nonzero(singular > singular[0] * 1e-10):
        raise ValueError('Stain Jacobian has insufficient rank')
    return vt[:rank].T


def null_coordinates(axes):
    return np.linalg.qr(axes, mode='complete')[0][:, axes.shape[1]:]


def stain_energy(beta, axes, seed=1729, permutations=1000, return_null=False):
    """Equal weight to patient slope fractions, with a shared Haar null per draw."""
    beta = np.asarray(beta, dtype=float)
    norm = np.square(beta).sum(axis=(1, 2))
    if np.any(norm <= 0):
        raise ValueError('A patient slope deviation has zero energy')
    cov = np.mean((beta @ beta.transpose(0, 2, 1)) / norm[:, None, None], axis=0)
    observed = np.einsum('ij,ij->', axes, cov @ axes)
    rng = np.random.default_rng(seed)
    random = np.linalg.qr(rng.standard_normal((permutations, *axes.shape)))[0]
    null = np.einsum('npr,pq,nqr->n', random, cov, random)
    result = dict(fraction=float(observed), expected=axes.shape[1] / axes.shape[0],
                  per_patient=np.square(axes.T @ beta).sum(axis=(1, 2)) / norm,
                  p=float((1 + np.count_nonzero(null >= observed)) / (1 + len(null))))
    if return_null:
        result['null'] = null
    return result
