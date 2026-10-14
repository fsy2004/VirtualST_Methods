"""Unintegrated v0.7: fitting-only low-rank native-count score residuals.

The frozen base log mean and its decoder remain separate. The returned factors
produce a log-mean correction; gene_loadings must not replace the base decoder.
Only the supplied fitting cases determine these factors. base_id identifies
the caller's frozen base; validating that base's own ancestry remains the
caller's responsibility. No I/O, whitening, tuning or nonlinear solve occurs.
"""
from collections import Counter
from dataclasses import dataclass
import math
from numbers import Real

import torch

from .observation import ImageCase, CountObservation


def _floating(value, label):
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.float64):
        raise ValueError(f'float32/float64 {label} tensor required')
    if not torch.isfinite(value).all():
        raise ValueError(f'finite {label} required')


def _finite(value, label):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'nonfinite {label}; not clipped')


def _ridge_solve(matrix, rhs):
    _finite(matrix, 'ridge normal matrix')
    _finite(rhs, 'ridge normal right-hand side')
    # The mathematical systems are symmetric; remove floating accumulation
    # asymmetry without changing their quadratic objective or ridge strength.
    matrix = (matrix + matrix.transpose(-1, -2)) / 2
    factor, info = torch.linalg.cholesky_ex(matrix)
    if torch.any(info != 0):
        raise FloatingPointError('positive-ridge normal system was not numerically SPD')
    answer = torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)
    _finite(answer, 'ridge factor solution')
    return answer


def _objective(u, v, normal, score, ridge):
    # normal[g]=A_g and score[g]=b_g; no outcome or residual pseudo-data needed.
    coefficients = v @ u.T
    quadratic = .5*torch.einsum('gp,gpq,gq->', coefficients, normal, coefficients)
    linear = (score*coefficients).sum()
    value = quadratic-linear+ridge*(u.square().sum()+v.square().sum())/2
    _finite(value, 'quadratic residual objective')
    return float(value)


@dataclass(frozen=True)
class ScoreResidualPrior:
    image_factor: torch.Tensor
    gene_loadings: torch.Tensor
    gene_ids: tuple[str, ...]
    assay: str
    support: str
    fit_groups: tuple[str, ...]
    fit_case_ids: tuple[str, ...]
    base_id: str
    ridge: float
    steps: int
    history: tuple[dict, ...]
    section_weights: tuple[dict, ...]
    case_ancestry: tuple[dict, ...]

    @property
    def rank(self):
        return self.gene_loadings.shape[1]

    def predict(self, phi):
        """Return only phi @ U @ V.T, without adding/changing the frozen base."""
        _floating(phi, 'residual image features')
        if phi.ndim != 2 or phi.shape[1] != self.image_factor.shape[0]:
            raise ValueError('residual feature width differs from fitted prior')
        if phi.device != self.image_factor.device:
            raise ValueError('residual feature/prior device mismatch')
        correction = phi.to(dtype=torch.float64) @ self.image_factor @ self.gene_loadings.T
        _finite(correction, 'predicted log-mean correction')
        return correction


@torch.no_grad()
def fit_score_residual_prior(training_cases, initial_loadings, *, rank, steps=3,
                             ridge, base_id):
    """Fit the fixed-step native-score quadratic plus factor ridge.

    Each tuple is (ImageCase, CountObservation, phi[N,P], base_log_mean[N,G]).
    For section c in source p, each observed native cell has weight
    1/(number_sources * number_sections_in_p * observed_cells_in_c).
    Score=Y-exp(base_log_mean); curvature=exp(base_log_mean). Missing cells are
    excluded, and observed zeros remain active. Computation uses float64 on the
    input device; supplied tensors are not modified and gradients are detached.

    Accumulate A_g=Phi.T diag(w*m*mu0) Phi and b_g=Phi.T(w*m*score).
    Column-major vec(U) stacks U's columns: its normal matrix is
    sum_g kron(v_g v_g.T,A_g)+ridge*I and RHS sum_g v_g tensor b_g.
    Recover U as vec.reshape(rank,P).T, then solve each gene's K-by-K system.
    A nonzero fixed initial V and zero U preserve the initial zero correction.
    Every declared step updates U first, then V; history is never used to pick
    a checkpoint. The omitted base-only constant does not affect this objective.
    """
    for name, value in (('rank', rank), ('steps', steps)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'positive integer {name} required')
    if isinstance(ridge, bool) or not isinstance(ridge, Real) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('fixed finite positive ridge required')
    ridge = float(ridge)
    if not isinstance(base_id, str) or not base_id.strip():
        raise ValueError('explicit frozen base identity required')
    _floating(initial_loadings, 'initial gene loadings')
    if initial_loadings.ndim != 2 or initial_loadings.shape[1] != rank or not torch.any(initial_loadings != 0):
        raise ValueError('nonzero G-by-rank initial loadings required')
    training_cases = tuple(training_cases)
    if not training_cases:
        raise ValueError('declared fitting cases required')
    device = initial_loadings.device
    prepared, seen = [], set()
    genes = assay = support = width = None
    for item in training_cases:
        if not isinstance(item, (tuple, list)) or len(item) != 4:
            raise ValueError('image,observation,phi,base_log_mean fitting tuple required')
        image, observation, phi, eta0 = item
        if not isinstance(image, ImageCase) or not isinstance(observation, CountObservation):
            raise ValueError('native image/count observation types required')
        observation.validate(image)
        if any(not isinstance(x, str) or not x.strip() for x in (image.case_id, image.source_group)):
            raise ValueError('literal fitting case and source identities required')
        if image.case_id in seen:
            raise ValueError('duplicate fitting section identity')
        seen.add(image.case_id)
        _floating(phi, 'fitting residual features')
        _floating(eta0, 'frozen base log mean')
        if phi.ndim != 2 or phi.shape[0] != len(image.support_ids) or phi.shape[1] < 1:
            raise ValueError('residual feature/native support dimensions differ')
        if eta0.shape != observation.counts.shape:
            raise ValueError('base log-mean/native count dimensions differ')
        if any(x.device != device for x in (image.features, observation.counts, phi, eta0)):
            raise ValueError('all fitting tensors and initial loadings must share a device')
        if genes is None:
            genes, assay, support, width = tuple(observation.gene_ids), image.assay, image.support, phi.shape[1]
            if initial_loadings.shape[0] != len(genes) or any(not isinstance(g, str) or not g for g in genes):
                raise ValueError('initial loading/gene identities differ')
        if (tuple(observation.gene_ids), image.assay, image.support, phi.shape[1]) != (genes, assay, support, width):
            raise ValueError('fitting gene order, assay, support or residual feature width differs')
        mu0 = eta0.detach().to(dtype=torch.float64).exp()
        if not torch.isfinite(mu0).all() or torch.any(mu0 <= 0):
            raise FloatingPointError('frozen base mean outside positive representable range')
        original = observation.counts[observation.observed]
        converted = original.to(dtype=torch.float64)
        if not torch.equal(original, converted.to(dtype=original.dtype)):
            raise ValueError('observed integer counts lose precision in float64')
        prepared.append((image, observation, phi.detach().to(dtype=torch.float64), mu0))
    prepared.sort(key=lambda item: (item[0].source_group, item[0].case_id))
    group_sizes = Counter(image.source_group for image, *_ in prepared)
    gene_count = len(genes)
    normal = torch.zeros((gene_count, width, width), dtype=torch.float64, device=device)
    score = torch.zeros((gene_count, width), dtype=torch.float64, device=device)
    section_weights, ancestry = [], []
    for image, observation, phi, mu0 in prepared:
        cells = int(observation.observed.sum())
        section_mass = 1/(len(group_sizes)*group_sizes[image.source_group])
        weight = section_mass/cells
        section_weights.append(dict(case_id=image.case_id, source_group=image.source_group,
                                    section_mass=section_mass, observed_cells=cells, cell_weight=weight))
        ancestry.append(dict(case_id=image.case_id, source_group=image.source_group,
                             image_source=image.feature_source, observation_source=observation.source))
        for g in range(gene_count):
            use = observation.observed[:, g]
            if not torch.any(use):
                continue
            x, mu = phi[use], mu0[use, g]
            y = observation.counts[use, g].to(dtype=torch.float64)
            normal[g].add_(x.T @ ((weight*mu)[:, None]*x))
            score[g].add_(x.T @ (weight*(y-mu)))
    _finite(normal, 'accumulated count curvature')
    _finite(score, 'accumulated count score')
    normal = (normal+normal.transpose(-1, -2))/2
    v = initial_loadings.detach().to(dtype=torch.float64).clone()
    u = torch.zeros((width, rank), dtype=torch.float64, device=device)
    history = [dict(step=0, block='initial', objective=_objective(u, v, normal, score, ridge))]
    image_identity = torch.eye(width*rank, dtype=torch.float64, device=device)
    gene_identity = torch.eye(rank, dtype=torch.float64, device=device)
    for step in range(1, steps+1):
        system = ridge*image_identity
        rhs = torch.zeros(width*rank, dtype=torch.float64, device=device)
        for g in range(gene_count):
            system = system+torch.kron(torch.outer(v[g], v[g]), normal[g])
            rhs = rhs+torch.outer(v[g], score[g]).reshape(-1)
        u = _ridge_solve(system, rhs).reshape(rank, width).T.contiguous()
        history.append(dict(step=step, block='image', objective=_objective(u, v, normal, score, ridge)))
        gene_system = torch.einsum('pk,gpq,ql->gkl', u, normal, u)+ridge*gene_identity
        gene_rhs = torch.einsum('pk,gp->gk', u, score)
        v = _ridge_solve(gene_system, gene_rhs)
        history.append(dict(step=step, block='gene', objective=_objective(u, v, normal, score, ridge)))
    return ScoreResidualPrior(u.detach().clone(), v.detach().clone(), genes, assay, support,
        tuple(sorted(group_sizes)), tuple(x[0].case_id for x in prepared), base_id, ridge, steps,
        tuple(history), tuple(section_weights), tuple(ancestry))
