"""Image-only cases, explicit count observations and training-only scaling."""
from dataclasses import dataclass
from collections import Counter
import torch


@dataclass(frozen=True)
class ImageCase:
    case_id: str
    source_group: str
    support_ids: tuple[str, ...]
    features: torch.Tensor
    edges: torch.Tensor
    assay: str
    support: str
    feature_source: str

    def validate(self):
        n = len(self.support_ids)
        if not all((self.case_id, self.source_group, self.assay, self.support,
                    self.feature_source)) or n == 0 or len(set(self.support_ids)) != n:
            raise ValueError('case/source/assay/support/feature provenance and unique IDs required')
        if self.features.ndim != 2 or self.features.shape[0] != n:
            raise ValueError('feature/native support alignment mismatch')
        if self.features.dtype not in (torch.float32, torch.float64) or not torch.isfinite(self.features).all():
            raise ValueError('finite floating image features required')
        if self.edges.dtype != torch.long or self.edges.ndim != 2 or self.edges.shape[1] != 2:
            raise ValueError('E,2 int64 image/support graph required')
        if self.edges.device != self.features.device:
            raise ValueError('graph/feature device mismatch')
        if self.edges.numel():
            if int(self.edges.min()) < 0 or int(self.edges.max()) >= n:
                raise ValueError('graph support index outside case')
            pairs = [tuple(sorted(x)) for x in self.edges.detach().cpu().tolist()]
            if any(i == j for i, j in pairs) or len(set(pairs)) != len(pairs):
                raise ValueError('self or duplicated undirected edge')


@dataclass(frozen=True)
class CountObservation:
    support_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    counts: torch.Tensor
    observed: torch.Tensor
    assay: str
    support: str
    source: str

    def validate(self, image: ImageCase):
        image.validate()
        if self.support_ids != image.support_ids or self.assay != image.assay or self.support != image.support:
            raise ValueError('count/image native IDs, assay or support mismatch')
        if not self.source or not self.gene_ids or len(set(self.gene_ids)) != len(self.gene_ids):
            raise ValueError('unique genes and observation source required')
        shape = (len(self.support_ids), len(self.gene_ids))
        if self.counts.shape != shape or self.observed.shape != shape or self.observed.dtype != torch.bool:
            raise ValueError('count/mask dimensions differ')
        if self.counts.device != image.features.device or self.observed.device != self.counts.device:
            raise ValueError('observation/image device mismatch')
        selected = self.counts[self.observed]
        if selected.numel() == 0 or not torch.isfinite(selected).all() or torch.any(selected < 0):
            raise ValueError('finite nonnegative observed counts required')
        if torch.any(selected != selected.round()):
            raise ValueError('native counts must be integer valued; no transformed expression')


class FeatureScaler(torch.nn.Module):
    def __init__(self, width, *, dtype=torch.float64):
        super().__init__()
        self.register_buffer('center', torch.zeros(width, dtype=dtype))
        self.register_buffer('scale', torch.ones(width, dtype=dtype))
        self.fit_groups = ()

    @torch.no_grad()
    def fit(self, images):
        images = tuple(images)
        if not images:
            raise ValueError('training images required')
        for image in images:
            image.validate()
            if image.features.shape[1] != len(self.center):
                raise ValueError('feature width mismatch')
        if len({x.case_id for x in images}) != len(images):
            raise ValueError('duplicate training case')
        counts = Counter(x.source_group for x in images)
        weights = [1 / (len(counts) * counts[x.source_group]) for x in images]
        center = sum(w * x.features.mean(0) for w, x in zip(weights, images))
        variance = sum(w * ((x.features - center)**2).mean(0) for w, x in zip(weights, images))
        self.center.copy_(center)
        self.scale.copy_(variance.sqrt().clamp_min(1e-8))
        self.fit_groups = tuple(sorted(counts))

    def forward(self, features):
        if not self.fit_groups:
            raise ValueError('fit preprocessing on declared training groups first')
        return (features - self.center) / self.scale


def native_count_score(log_mean, observation, *, gene_weights=None):
    """Proper observed native-mean score, without count-dependent weighting.

    Caller supplies fixed/training-fitted gene weights; absent cells are never
    evaluated, so their placeholders cannot act as zero-count labels.
    """
    if log_mean.shape != observation.counts.shape:
        raise ValueError('predicted field/count dimensions differ')
    if gene_weights is None:
        gene_weights = log_mean.new_ones(log_mean.shape[1])
    if gene_weights.shape != (log_mean.shape[1],) or not torch.isfinite(gene_weights).all() or torch.any(gene_weights < 0):
        raise ValueError('fixed finite nonnegative gene weights required')
    weights = gene_weights.expand_as(log_mean)[observation.observed]
    eta = log_mean[observation.observed]
    y = observation.counts[observation.observed]
    if weights.numel() == 0 or float(weights.sum()) <= 0:
        raise ValueError('positive observed supervision weight required')
    if not torch.isfinite(eta).all() or not torch.isfinite(y).all() or torch.any(y < 0):
        raise ValueError('invalid observed score input')
    value = (weights * (eta.exp() - y * eta)).sum() / weights.sum()
    if not torch.isfinite(value):
        raise FloatingPointError('nonfinite native count score; not clipped')
    return value
