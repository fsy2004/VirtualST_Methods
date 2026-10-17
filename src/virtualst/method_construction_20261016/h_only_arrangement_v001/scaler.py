"""Fitting-source-only full-coordinate H scaling and shared H descriptors."""
from collections import Counter
from dataclasses import dataclass, field, asdict
import numpy as np

from .contract import HOnlySection, validate_training_sections
from .kernel import OverlapKernel
from .utils import readonly, array_hash, digest, plain, frozen


@dataclass(frozen=True, slots=True, eq=False)
class HScaler:
    mean: np.ndarray
    scale: np.ndarray
    metadata: dict
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        mean, scale = np.asarray(self.mean), np.asarray(self.scale)
        if (mean.dtype.kind not in 'iuf' or scale.dtype.kind not in 'iuf' or mean.ndim != 1
                or mean.shape != scale.shape or not len(mean) or not np.isfinite(mean).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError('Finite full-coordinate scaler with positive divisors required')
        metadata = plain(self.metadata)
        if metadata.get('schema') != 'h_only_arrangement_h_scaler.v1' or metadata.get('input_dim') != len(mean):
            raise ValueError('Declared H scaler schema/input width required')
        if set(metadata['allowed_fit_sources']) & set(metadata['held_sources']):
            raise ValueError('Fitting and held sources must be disjoint')
        object.__setattr__(self, 'mean', readonly(mean)); object.__setattr__(self, 'scale', readonly(scale))
        object.__setattr__(self, 'metadata', frozen(metadata))
        object.__setattr__(self, 'identity', digest({'mean': array_hash(self.mean),
            'scale': array_hash(self.scale), 'metadata': self.metadata}))
        names = ('mean', 'scale', 'metadata', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    @property
    def input_dim(self):
        return len(self.mean)

    @property
    def descriptor_dim(self):
        return 3 * self.input_dim

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('H scaler replaced after fitting-boundary binding')

    def transform(self, image, kernel):
        """Every H coordinate, whole-section mean and closed-neighbor mean."""
        self.validate_binding()
        if type(image) is not HOnlySection or type(kernel) is not OverlapKernel:
            raise TypeError('Count-free HOnlySection and its explicit overlap kernel required')
        image.validate_binding(); kernel.validate_binding()
        if (kernel.image is not image or image.features.shape[1] != self.input_dim
                or image.feature_producer_id != self.metadata['feature_producer_id']
                or image.assay != self.metadata['assay'] or image.graph_rule != self.metadata['graph_rule']
                or tuple(image.gene_ids) != tuple(self.metadata['gene_ids'])):
            raise ValueError('Exact H feature producer/catalogue/assay/graph-rule binding required')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            x = (image.features - self.mean) / self.scale
            whole = np.broadcast_to(x.mean(axis=0), x.shape)
            neighbor = np.asarray([x[list(rows)].mean(axis=0) for rows in kernel.neighbors])
            result = np.concatenate((x, whole, neighbor), axis=1)
        if not np.isfinite(result).all():
            raise ValueError('H descriptors exceed finite supported arithmetic')
        return readonly(result)


def fit_scaler(records, *, allowed_fit_sources, held_sources, evidence_kind='constructed'):
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Explicit source identity sequences required')
    allowed_fit_sources, held_sources = tuple(allowed_fit_sources), tuple(held_sources)
    records = validate_training_sections(records, allowed_fit_sources=allowed_fit_sources,
        held_sources=held_sources, evidence_kind=evidence_kind)
    counts = Counter(r.source_group for r in records)
    dim = records[0].image.features.shape[1]
    values = np.concatenate([r.image.features for r in records])
    weights = np.concatenate([np.full(len(r.image.support_ids),
        1 / (len(counts) * counts[r.source_group] * len(r.image.support_ids))) for r in records])
    with np.errstate(over='raise', invalid='raise'):
        mean = values[0] + weights @ (values - values[0])
        variance = weights @ ((values - mean) ** 2)
        scale = np.sqrt(variance)
    zero = np.flatnonzero(scale == 0); scale[zero] = 1.
    metadata = {'schema': 'h_only_arrangement_h_scaler.v1', 'input_dim': dim,
        'feature_producer_id': records[0].image.feature_producer_id,
        'assay': records[0].image.assay, 'graph_rule': records[0].image.graph_rule,
        'gene_ids': records[0].image.gene_ids, 'evidence_kind': evidence_kind,
        'allowed_fit_sources': sorted(allowed_fit_sources), 'held_sources': sorted(held_sources),
        'weight_policy': 'source_equal_section_equal_support_uniform',
        'descriptor_rule': 'standardized_full_H; whole_section_mean; closed_neighbor_mean',
        'zero_scale_columns': zero.tolist(), 'fitting_records': [
            {'source_group': r.source_group, 'section_id': r.section_id,
             'H_identity': r.image.identity, 'H_input_identity': r.image.input_identity,
             'H_array_hash': array_hash(r.image.features), 'n_supports': len(r.image.support_ids),
             'source_section_weight': 1 / (len(counts) * counts[r.source_group])}
            for r in records], 'input_ancestry': [asdict(a) for r in records
                for a in r.input_ancestry if a.modality == 'h_only']}
    return HScaler(mean, scale, metadata)
