"""H-only source-balanced scaler fitted without constructing RNA containers."""
from collections import Counter
from dataclasses import asdict
import numpy as np

from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from ..h_only_arrangement_v001.scaler import HScaler
from ..h_only_arrangement_v001.utils import array_hash


def fit_feature_scaler(images, *, allowed_fit_sources, held_sources=(), evidence_kind='constructed'):
    if isinstance(allowed_fit_sources, (str, bytes)) or isinstance(held_sources, (str, bytes)):
        raise ValueError('Explicit fitting/held source sequences required')
    images = tuple(images)
    allowed, held = tuple(allowed_fit_sources), tuple(held_sources)
    if (not images or not allowed or len(set(allowed)) != len(allowed)
            or len(set(held)) != len(held) or set(allowed) & set(held)
            or evidence_kind not in ('constructed', 'constructed_oracle')):
        raise ValueError('Nonempty disjoint declared constructed fitting boundary required')
    for image in images:
        if type(image) is not HOnlySection:
            raise TypeError('Only exact count-free HOnlySection enters scaler fitting')
        image.validate_binding()
    first = images[0]
    if (len({i.section_id for i in images}) != len(images)
            or {i.source_group for i in images} != set(allowed)
            or any((i.feature_producer_id, i.assay, i.graph_rule, i.gene_ids, i.features.shape[1]) !=
                   (first.feature_producer_id, first.assay, first.graph_rule, first.gene_ids,
                    first.features.shape[1]) for i in images)):
        raise ValueError('Exact homogeneous H schema and complete fitting sources required')
    counts = Counter(i.source_group for i in images)
    values = np.concatenate([i.features for i in images])
    weights = np.concatenate([np.full(i.n_supports, 1 / (len(counts) * counts[i.source_group] * i.n_supports))
                              for i in images])
    with np.errstate(over='raise', invalid='raise'):
        mean = values[0] + weights @ (values - values[0])
        scale = np.sqrt(weights @ ((values - mean) ** 2))
    zero = np.flatnonzero(scale == 0)
    scale[zero] = 1.
    metadata = {'schema': 'h_only_arrangement_h_scaler.v1', 'input_dim': values.shape[1],
        'feature_producer_id': first.feature_producer_id, 'gene_ids': first.gene_ids,
        'assay': first.assay, 'graph_rule': first.graph_rule, 'evidence_kind': evidence_kind,
        'allowed_fit_sources': sorted(allowed), 'held_sources': sorted(held),
        'weight_policy': 'source_equal_section_equal_support_uniform',
        'descriptor_rule': 'standardized_full_H; whole_section_mean; closed_neighbor_mean',
        'zero_scale_columns': zero.tolist(), 'fitting_records': [
            {'source_group': i.source_group, 'section_id': i.section_id, 'H_identity': i.identity,
             'H_input_identity': i.input_identity, 'H_array_hash': array_hash(i.features),
             'n_supports': i.n_supports, 'source_section_weight': 1 / (len(counts) * counts[i.source_group])}
            for i in images], 'input_ancestry': [asdict(InputAncestry(i.input_identity, i.source_group))
                                               for i in images]}
    return HScaler(mean, scale, metadata)
