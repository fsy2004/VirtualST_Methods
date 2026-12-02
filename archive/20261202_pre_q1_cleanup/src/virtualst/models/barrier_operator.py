"""Float64 tissue-barrier fields and patient-weighted residual operators."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.linalg.blas import dsyrk
from scipy.sparse import coo_matrix, diags

from virtualst.baselines.models import neighbors
from virtualst.baselines.strong import context

TAUS = (1., 4., 16.)
DOFS = (0., 2., 6., 12., 24.)
ETAS = (0., 3.)
DESIGNS = ("isotropic", "barrier", "interaction")


def center(rows):
    return rows - rows.mean(axis=0)


def gram(rows):
    upper = dsyrk(1., rows, trans=1)
    return upper + np.triu(upper, 1).T


@dataclass(frozen=True)
class ImageDesign:
    centered: np.ndarray
    spatial: np.ndarray
    i: np.ndarray
    j: np.ndarray
    geometry: np.ndarray

    @classmethod
    def from_image(cls, embeddings, xy, spatial=None):
        nn = neighbors(xy, 6)
        src, dst = np.repeat(np.arange(len(xy)), nn.shape[1]), nn.ravel()
        i, j = np.unique(np.sort(np.column_stack((src, dst)), axis=1), axis=0).T
        distance = np.linalg.norm(np.asarray(xy, dtype=np.float64)[i] - xy[j], axis=1)
        geometry = 1 / (distance / np.median(distance) + .25) if len(distance) else distance
        return cls(center(np.asarray(embeddings, dtype=np.float64)),
                   context(embeddings, xy) if spatial is None else spatial, i, j, geometry)


def patient_weights(slides):
    patients, sizes = np.unique([s.patient for s in slides], return_counts=True)
    slides_per_patient = dict(zip(patients, sizes))
    return [np.full(len(s.library), 1 / (len(patients) * slides_per_patient[s.patient] *
                                        len(s.library))) for s in slides]


def fit_morphology(slides, images, weights):
    paired = np.concatenate([s.paired_rows(image.centered) * np.sqrt(w[:, None])
                             for s, image, w in zip(slides, images, weights)])
    d = paired.shape[1]
    eigenvalues, vectors = eigh(gram(paired), subset_by_index=(max(0, d - 8), d - 1))
    eigenvalues, vectors = eigenvalues[::-1], vectors[:, ::-1]
    keep = eigenvalues > 1e-8 * eigenvalues[0]
    basis = np.zeros((d, 8))
    basis[:, np.flatnonzero(keep)] = vectors[:, keep] / np.sqrt(eigenvalues[keep])
    stages = []
    for image in images:
        z = image.centered @ basis
        stages.append((z, ((z[image.i] - z[image.j]) ** 2).sum(axis=1)))
    distances = np.concatenate([sq for _, sq in stages])
    m = max(float(np.median(distances)), 1e-8) if len(distances) else 1e-8
    return basis, m, stages


def laplacian(image, conductance):
    i, j = image.i, image.j
    n = len(image.centered)
    adjacency = coo_matrix((np.tile(conductance, 2), (np.r_[i, j], np.r_[j, i])),
                           shape=(n, n)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    average = degree.mean()
    lap = (diags(degree) - adjacency) / average if average > 0 else adjacency
    return lap.tocsr(), degree


def resolvent(lap, z):
    dense = lap.toarray()
    diag = np.diag_indices(len(z))
    znorm = max(np.linalg.norm(z), 1e-12)
    fields, errors = [], []
    for tau in TAUS:
        system = dense * tau
        system[diag] += 1.
        field = cho_solve(cho_factor(system, overwrite_a=True, check_finite=False),
                          z, check_finite=False)
        fields.append(field)
        errors.append(float(np.linalg.norm(field + tau * (lap @ field) - z) / znorm))
    return fields, errors


def field_design(image, z, sq_distance, m, barrier):
    w = image.geometry * np.exp(-sq_distance / (2 * m)) if barrier else image.geometry
    lap, degree = laplacian(image, w)
    (fine, niche, coarse), errors = resolvent(lap, z)
    edge_energy = w[:, None] * (z[image.i] - z[image.j]) ** 2
    gradient = np.zeros_like(z)
    np.add.at(gradient, image.i, edge_energy)
    np.add.at(gradient, image.j, edge_energy)
    boundary = np.sqrt(gradient / np.maximum(degree[:, None], 1e-8))
    u = center(np.column_stack((fine - niche, niche - coarse, coarse, boundary)))
    v = center((z[:, :, None] * niche[:, None, :]).reshape(len(z), -1)) if barrier else None
    return u, v, errors


@dataclass(frozen=True)
class Projection:
    T: np.ndarray
    whitening: np.ndarray

    def query(self, spatial, features):
        return center((features - spatial @ self.T) @ self.whitening)


def orthogonalize(x, blocks, weights):
    root_w = np.sqrt(weights[:, None])
    wx = x * root_w
    gx = gram(wx)
    damping = 1e-2 * np.trace(gx) / x.shape[1]
    rhs = wx.T @ (np.column_stack(blocks) * root_w)
    if damping > 0:
        gx[np.diag_indices_from(gx)] += damping
        t = cho_solve(cho_factor(gx, overwrite_a=True, check_finite=False),
                      rhs, check_finite=False)
    else:
        t = np.zeros_like(rhs)
    starts = np.cumsum([0] + [block.shape[1] for block in blocks])
    projections, scores = {}, {}
    for name, block, a, b in zip(DESIGNS, blocks, starts, starts[1:]):
        coeff = t[:, a:b].copy()
        residual = block - x @ coeff
        eigenvalues, vectors = eigh(gram(residual * root_w), check_finite=False)
        keep = eigenvalues > 1e-6 * eigenvalues[-1]
        whitening = vectors[:, keep] / np.sqrt(eigenvalues[keep])
        projections[name] = Projection(coeff, whitening)
        scores[name] = residual @ whitening
    return projections, scores, float(damping)


def cross_patient_sum(moments):
    """Sum ordered cross terms directly, avoiding subtraction of large self terms."""
    total = np.zeros_like(moments[0])
    s = np.zeros((len(total), len(total)))
    for md in moments:
        cross = total @ md.T
        s += cross + cross.T
        total += md
    return s


def program_subspace(s):
    values, vectors = eigh(s, check_finite=False)
    values, vectors = values[::-1], vectors[:, ::-1]
    positive = int(np.count_nonzero(values > 0))
    k = min(8, positive)
    if positive > 8 and values[7] - values[8] <= 1e-12:
        while k and values[k - 1] - values[k] <= 1e-12:
            k -= 1
    return vectors[:, :k], positive, values[:8].tolist()


def program_prior(slides, weights, q, block_size=512):
    patients = sorted({s.patient for s in slides})
    genes = sorted(set.intersection(*(set(s.genes) for s in slides)))
    patient_idx = {p: d for d, p in enumerate(patients)}
    # Gene columns are resolved separately in each slide's native ordering.
    columns = []
    for slide in slides:
        lookup = {gene: col for col, gene in enumerate(slide.genes)}
        columns.append(np.array([lookup[g] for g in genes]))
    bounds = np.cumsum([0] + [len(w) for w in weights])
    d, p = len(patients), q.shape[1]
    n_lib = sum(w @ slide.library for w, slide in zip(weights, slides))
    weighted_q = [(q[a:b] * (d * w[:, None])).T
                  for a, b, w in zip(bounds, bounds[1:], weights)]
    moment = np.zeros((p, p))
    if d > 1 and p:
        for start in range(0, len(genes), block_size):
            stop = start + block_size
            raw = [np.ascontiguousarray(slide.counts[:, cols[start:stop]].T,
                                        dtype=np.float64).T
                   for slide, cols in zip(slides, columns)]
            prior = sum(w @ counts for w, counts in zip(weights, raw)) / max(n_lib, 1e-12)
            contrasts, variance = [], np.zeros(len(prior))
            for slide, w, counts in zip(slides, weights, raw):
                counts += 500. * prior
                counts *= (10000. / (slide.library + 500.))[:, None]
                np.log1p(counts, out=counts)
                counts -= counts.mean(axis=0)
                variance += np.einsum("i,ij,ij->j", w, counts, counts)
                contrasts.append(counts)
            rms = np.maximum(np.sqrt(variance), .1)
            md = np.zeros((d, p, len(prior)))
            for slide, a, wq in zip(slides, contrasts, weighted_q):
                a /= rms
                np.clip(a, -3., 3., out=a)
                a -= a.mean(axis=0)
                md[patient_idx[slide.patient]] += wq @ a
            moment += cross_patient_sum(md)
        moment /= d * (d - 1) * len(genes)
    eigenspace, positive, top = program_subspace(moment)
    return moment, eigenspace, dict(auxiliary_genes=len(genes), positive_eigenvalues=positive,
                                   top_eigenvalues=top, retained_programs=eigenspace.shape[1])


@dataclass(frozen=True)
class BarrierDesign:
    basis: np.ndarray
    m: float
    projections: dict

    def query(self, image):
        z = image.centered @ self.basis
        sq = ((z[image.i] - z[image.j]) ** 2).sum(axis=1)
        iso, _, iso_err = field_design(image, z, sq, self.m, False)
        u, v, barrier_err = field_design(image, z, sq, self.m, True)
        blocks = (iso, u, np.column_stack((u, v)))
        q = {key: projection.query(image.spatial, block)
             for (key, projection), block in zip(self.projections.items(), blocks)}
        return q, dict(cholesky_relative_residual=dict(isotropic=iso_err, barrier=barrier_err),
                       q_query_rms={key: float(np.sqrt(np.mean(x ** 2))) if x.size else 0.
                                    for key, x in q.items()})


@dataclass
class TrainingDesign:
    image_model: BarrierDesign
    q: dict
    weights: np.ndarray
    s: np.ndarray
    programs: np.ndarray
    diagnostics: dict

    @classmethod
    def fit(cls, slides, images):
        weights = patient_weights(slides)
        basis, m, stages = fit_morphology(slides, images, weights)
        blocks = [[], [], []]
        x = []
        for slide, image, (z, sq) in zip(slides, images, stages):
            iso, _, _ = field_design(image, z, sq, m, False)
            u, v, _ = field_design(image, z, sq, m, True)
            for dest, block in zip(blocks, (iso, u, np.column_stack((u, v)))):
                dest.append(center(slide.paired_rows(block)))
            x.append(center(np.asarray(slide.paired_rows(image.spatial), dtype=np.float64)))
        w = np.concatenate(weights)
        projections, q, damping = orthogonalize(np.concatenate(x),
                                                [np.concatenate(parts) for parts in blocks], w)
        moment, programs, diagnostics = program_prior(slides, weights, q["interaction"])
        diagnostics.update(barrier_edge_median=m, ridge_projection=damping,
                           ranks={key: value.shape[1] for key, value in q.items()},
                           weighted_whitening_max_error={
                               key: float(np.max(np.abs(gram(value * np.sqrt(w[:, None])) -
                                                         np.eye(value.shape[1])), initial=0.))
                               for key, value in q.items()})
        return cls(BarrierDesign(basis, m, projections), q, w, moment, programs, diagnostics)

    def residual_moments(self, residual):
        return {key: (q * self.weights[:, None]).T @ residual for key, q in self.q.items()}


def shrinkage(p, programs, h, eta):
    if not p or not h:
        return np.zeros((p, p)), 0.
    k = programs.shape[1] if eta else 0
    target = min(h, .8 * p)
    enhanced = 1. + eta if k else 1.
    lo, hi = 0., enhanced * (p / target - 1.)
    for _ in range(80):
        lam = (lo + hi) / 2.
        trace = (p - k) / (1. + lam) + k / (1. + lam / enhanced)
        if trace > target:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) / 2.
    ordinary = 1. / (1. + lam)
    smoother = ordinary * np.eye(p)
    if k:
        smoother += (1. / (1. + lam / enhanced) - ordinary) * (programs @ programs.T)
    return smoother, float(np.trace(smoother))


@dataclass(frozen=True)
class BarrierPredictor:
    baseline: object
    image_model: BarrierDesign
    design: str
    coefficient: np.ndarray

    def add_correction(self, baseline, q):
        if not np.any(self.coefficient):
            return baseline
        return baseline + q @ self.coefficient

    def predict(self, embeddings, xy):
        baseline = self.baseline.predict(embeddings, xy)
        if not np.any(self.coefficient):
            return baseline
        q, _ = self.image_model.query(ImageDesign.from_image(embeddings, xy))
        return self.add_correction(baseline, q[self.design])
