"""Original native4x4 ROI bank and all15 oriented gene-pair arrangements.

All occupied ROI statuses remain visible. The query population is the fixed,
metadata-predeclared AVAILABLE bank; later observation masks never rebuild it.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from ..h_only_arrangement_v001.contract import HOnlySection, Quartet
from ..h_only_arrangement_v001.utils import array_hash, digest, frozen, readonly

SIX_GENE_IDS = ('CXCL9', 'CXCL10', 'CD3D', 'CD3E', 'CD8A', 'CD8B')
GENE_PAIRS = tuple(combinations(SIX_GENE_IDS, 2))
GRAPH_RULE = 'complete_retained_native_cardinal_graph_no_bridges_v001'


def native_cardinal_edges(native_xy):
    """One edge per existing Manhattan1 pair, oriented by numeric coordinates."""
    xy = np.asarray(native_xy)
    if xy.dtype.kind not in 'iu' or xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError('Exact integer native n-by2 coordinates required')
    lookup = {tuple(map(int, row)): i for i, row in enumerate(xy)}
    if len(lookup) != len(xy):
        raise ValueError('Native coordinates must be unique')
    edges = []
    for position in sorted(lookup):
        for neighbor in ((position[0], position[1] + 1), (position[0] + 1, position[1])):
            if neighbor in lookup:
                edges.append((lookup[position], lookup[neighbor]))
    edges.sort(key=lambda pair: (tuple(xy[pair[0]]), tuple(xy[pair[1]])))
    return readonly(np.asarray(edges, dtype=np.int64).reshape(-1, 2), dtype=np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class NativeROI:
    roi_id: str
    tile_key: tuple[int, int]
    support_indices: tuple[int, ...]
    edge_indices: np.ndarray
    quartet_indices: tuple[int, ...]
    status: str
    identity: str = field(init=False)

    def __post_init__(self):
        if self.status not in ('AVAILABLE', 'EDGE_EMPTY', 'UNAVAILABLE_GENE_COVERAGE', 'UNAVAILABLE_COUNT_ROWS'):
            raise ValueError('Explicit original metadata ROI status required')
        edges = readonly(self.edge_indices, dtype=np.int64)
        object.__setattr__(self, 'edge_indices', edges)
        object.__setattr__(self, 'identity', digest({'roi_id': self.roi_id, 'tile_key': self.tile_key,
            'support_indices': self.support_indices, 'edges_hash': array_hash(edges),
            'quartet_indices': self.quartet_indices, 'status': self.status}))

    @property
    def n_edges(self):
        return len(self.edge_indices)

    @property
    def n_declared_quartets(self):
        return len(self.quartet_indices)


@dataclass(frozen=True, slots=True, eq=False)
class SectionDesign:
    image: HOnlySection
    case_id: str
    rois: tuple[NativeROI, ...]
    quartets: tuple[Quartet, ...]
    quartet_weights: np.ndarray
    roi_metadata: tuple
    coverage: dict
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _roi_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        self.image.validate_binding()
        weights = readonly(self.quartet_weights)
        if (weights.shape != (len(self.quartets),) or not np.isfinite(weights).all()
                or np.any(weights < 0) or (len(weights) and not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0))):
            raise ValueError('Original available-ROI-equal declared-quartet weights required')
        object.__setattr__(self, 'quartet_weights', weights)
        object.__setattr__(self, 'roi_metadata', frozen(self.roi_metadata))
        object.__setattr__(self, 'coverage', frozen(self.coverage))
        object.__setattr__(self, 'identity', digest({'schema': 'h_only_arrangement_section_design.v1',
            'H': self.image.identity, 'case_id': self.case_id, 'rois': [r.identity for r in self.rois],
            'quartets': [q.identity for q in self.quartets], 'weights': array_hash(weights),
            'roi_metadata': self.roi_metadata, 'coverage': self.coverage}))
        names = ('image', 'case_id', 'rois', 'quartets', 'quartet_weights', 'roi_metadata', 'coverage', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, k) for k in names)))
        object.__setattr__(self, '_roi_binding', tuple((r, tuple(getattr(r, k) for k in
            ('roi_id', 'tile_key', 'support_indices', 'edge_indices', 'quartet_indices', 'status', 'identity'))) for r in self.rois))

    def validate_binding(self):
        if any(getattr(self, k) is not v for k, v in zip(*self._binding)):
            raise ValueError('Original section design was replaced after binding')
        self.image.validate_binding()
        keys = ('roi_id', 'tile_key', 'support_indices', 'edge_indices', 'quartet_indices', 'status', 'identity')
        if any(getattr(r, k) is not value for r, values in self._roi_binding for k, value in zip(keys, values)):
            raise ValueError('Original ROI field was replaced after binding')


def compile_section_design(image, *, case_id, coverage_support_ids, coverage_gene_ids):
    if type(image) is not HOnlySection:
        raise TypeError('Exact frozen-core HOnlySection required')
    image.validate_binding()
    if tuple(image.gene_ids) != SIX_GENE_IDS or not isinstance(case_id, str) or case_id != image.section_id:
        raise ValueError('Original six-gene order and exact section/case binding required')
    supports, genes = tuple(coverage_support_ids), tuple(coverage_gene_ids)
    if len(set(supports)) != len(supports) or len(set(genes)) != len(genes):
        raise ValueError('Predeclared count coverage IDs must be unique')
    expected_edges = native_cardinal_edges(image.native_xy)
    canonical = np.sort(expected_edges, axis=1)
    canonical = np.asarray(sorted(map(tuple, canonical)), dtype=np.int64).reshape(-1, 2)
    if not np.array_equal(image.edges, canonical):
        raise ValueError('H-only graph must retain every native cardinal edge including across ROI boundaries')
    xy = image.native_xy
    for identity, position in zip(image.support_ids, xy):
        if identity != f'{int(position[0])}x{int(position[1])}':
            raise ValueError('Adapter native IDs must exactly encode original integer coordinates')
    tiles = {}
    for i, (x, y) in enumerate(xy):
        tiles.setdefault((int(x) // 4, int(y) // 4), []).append(i)
    members_by_tile = {key: tuple(sorted(rows, key=lambda i: tuple(xy[i]))) for key, rows in sorted(tiles.items())}
    all_rois, union, index, ledger = [], [], {}, []
    present, missing_genes = set(supports), set(SIX_GENE_IDS) - set(genes)
    for key, members in members_by_tile.items():
        selected = set(members)
        edges = readonly([edge for edge in expected_edges if int(edge[0]) in selected and int(edge[1]) in selected], dtype=np.int64).reshape(-1, 2)
        required = {image.support_ids[int(i)] for edge in edges for i in edge}
        status = ('UNAVAILABLE_GENE_COVERAGE' if missing_genes else 'EDGE_EMPTY' if not len(edges)
                  else 'UNAVAILABLE_COUNT_ROWS' if required - present else 'AVAILABLE')
        q_indices = []
        if status == 'AVAILABLE':
            for a, b in edges:
                for g, h in GENE_PAIRS:
                    q = Quartet(image.support_ids[int(a)], image.support_ids[int(b)], g, h)
                    if q not in index:
                        index[q] = len(union); union.append(q)
                    q_indices.append(index[q])
        roi = NativeROI(f'{case_id}:tile:{key[0]},{key[1]}', key, members, edges, tuple(q_indices), status)
        all_rois.append(roi)
        if status == 'AVAILABLE':
            ledger.append({'roi_id': roi.roi_id, 'quartet_indices': roi.quartet_indices,
                           'n_declared_quartets': len(q_indices), 'n_edges': len(edges)})
    weights = np.zeros(len(union))
    for roi in ledger:
        np.add.at(weights, np.asarray(roi['quartet_indices'], dtype=np.int64),
                  1 / (len(ledger) * roi['n_declared_quartets']))
    statuses = dict(Counter(r.status for r in all_rois))
    coverage = {'case_id': case_id, 'source_group': image.source_group,
        'coverage_support_ids': supports, 'coverage_gene_ids': genes,
        'n_occupied': len(all_rois), 'n_available': len(ledger), 'status_counts': statuses,
        'n_declared_quartets': len(union), 'n_available_edges': sum(r.n_edges for r in all_rois if r.status == 'AVAILABLE'),
        'n_all_geometric_edges': sum(r.n_edges for r in all_rois),
        'tile_width': 4, 'tile_origin': (0, 0), 'gene_pairs': GENE_PAIRS,
        'weight_policy': 'exact_legacy_PREDECLARED_AVAILABLE_ROI_equal_then_original_declared_quartet_uniform',
        'unavailable_roi_mass': 'retained statuses; not part of the frozen available-bank denominator',
        'later_mask_policy': 'keep original quartet/weight; unknown term contributes0 without redistribution; incomplete evaluation blocks screen'}
    return SectionDesign(image, case_id, tuple(all_rois), tuple(union), weights, tuple(ledger), coverage)
