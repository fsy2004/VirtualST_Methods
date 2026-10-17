"""Distinct raw products, expected moments and frozen population-margin inputs.

Same-gene cells across distinct supports are retained. Expected moments are an
explicit constructed-law object, never an alias for one empirical product table.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry, MAX_EXACT_COUNT
from ..h_only_arrangement_v001.utils import array_hash, digest, frozen, plain, readonly

_MARGIN_TOKEN = object()


def _binding(obj, names):
    return names, tuple(getattr(obj, name) for name in names)


def _check(obj, binding):
    if any(getattr(obj, key) is not value for key, value in zip(*binding)):
        raise ValueError('Immutable moment input field replaced after binding')


def _edges(image, edge_pairs):
    if type(image) is not HOnlySection:
        raise TypeError('Exact count-free HOnlySection required')
    image.validate_binding(); pairs = np.asarray(edge_pairs)
    if (pairs.dtype.kind not in 'iu' or pairs.ndim != 2 or pairs.shape[1:] != (2,)
            or np.any(pairs < 0) or np.any(pairs >= image.n_supports)
            or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError('Original distinct-support integer edge pairs required')
    ids = tuple((image.support_ids[int(i)], image.support_ids[int(j)]) for i, j in pairs)
    canonical = tuple(tuple(sorted((int(i), int(j)))) for i, j in pairs)
    native = {tuple(int(v) for v in row) for row in image.edges}
    if len(set(canonical)) != len(canonical) or not set(canonical) <= native:
        raise ValueError('Each original native undirected edge may occur in one orientation only')
    return readonly(pairs, dtype=np.int64), ids


def _ancestry(entries, image):
    entries = tuple(entries)
    if (not entries or any(type(a) is not InputAncestry or a.role != 'fitting'
            or a.source_group != image.source_group for a in entries)
            or len({a.input_id for a in entries}) != len(entries)
            or {a.modality for a in entries} != {'h_only', 'training_truth'}
            or not any(a.input_id == image.input_identity and a.modality == 'h_only' for a in entries)):
        raise ValueError('Exact source-matched H and fitting-truth ancestry required')
    return entries


@dataclass(frozen=True, slots=True, eq=False)
class RawMomentSection:
    image: HOnlySection
    counts: np.ndarray = field(repr=False)
    observed: np.ndarray = field(repr=False)
    edge_pairs: np.ndarray
    input_ancestry: tuple[InputAncestry, ...]
    role: str = 'fitting'
    edge_ids: tuple = field(init=False)
    tables: np.ndarray = field(init=False, repr=False)
    eligible: np.ndarray = field(init=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        edges, ids = _edges(self.image, self.edge_pairs)
        if self.role != 'fitting':
            raise ValueError('RawMomentSection is fitting-only')
        counts, mask = np.asarray(self.counts), np.asarray(self.observed)
        shape = (self.image.n_supports, self.image.n_genes)
        if (counts.dtype.kind not in 'iuf' or counts.shape != shape or mask.dtype != np.bool_
                or mask.shape != shape or np.isinf(counts).any()):
            raise ValueError('Raw native count table and exact boolean mask required')
        finite = np.isfinite(counts)
        if (np.any(mask & ~finite) or np.any(counts[finite] < 0) or np.any(counts[finite] > MAX_EXACT_COUNT)
                or np.any(counts[finite] != np.floor(counts[finite]))):
            raise ValueError('Observed raw entries must be finite nonnegative exact integers; unknowns stay masked')
        ancestry = _ancestry(self.input_ancestry, self.image)
        counts = readonly(counts); mask = readonly(mask, dtype=bool)
        keep = mask[edges[:, 0]].all(axis=1) & mask[edges[:, 1]].all(axis=1)
        tables = np.full((len(edges), self.image.n_genes, self.image.n_genes), np.nan)
        rows = edges[keep]
        tables[keep] = counts[rows[:, 0], :, None] * counts[rows[:, 1], None, :]
        for name, value in (('edge_pairs', edges), ('edge_ids', ids), ('counts', counts), ('observed', mask),
                            ('input_ancestry', ancestry), ('tables', readonly(tables)), ('eligible', readonly(keep, dtype=bool))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'identity', digest({'schema': 'relative_raw_moment_section.v1',
            'H': self.image.identity, 'edge_ids': ids, 'counts': array_hash(counts), 'observed': array_hash(mask),
            'ancestry': [asdict(a) for a in ancestry], 'role': self.role, 'units': 'raw_native_integer_count_products'}))
        names = ('image', 'counts', 'observed', 'edge_pairs', 'edge_ids', 'input_ancestry', 'role', 'tables', 'eligible', 'identity')
        object.__setattr__(self, '_binding', _binding(self, names))

    def validate_binding(self):
        _check(self, self._binding); self.image.validate_binding()

    source_group = property(lambda self: self.image.source_group)
    section_id = property(lambda self: self.image.section_id)


@dataclass(frozen=True, slots=True, eq=False)
class ExpectedMomentSection:
    image: HOnlySection
    edge_pairs: np.ndarray
    tables: np.ndarray = field(repr=False)
    input_ancestry: tuple[InputAncestry, ...]
    role: str = 'constructed_expected_moments'
    edge_ids: tuple = field(init=False)
    eligible: np.ndarray = field(init=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        edges, ids = _edges(self.image, self.edge_pairs); tables = np.asarray(self.tables)
        if (self.role != 'constructed_expected_moments' or tables.dtype.kind not in 'iuf'
                or tables.shape != (len(edges), self.image.n_genes, self.image.n_genes)
                or not np.isfinite(tables).all() or np.any(tables < 0)):
            raise ValueError('Explicit nonnegative finite constructed expected G-by-G tables required')
        ancestry = _ancestry(self.input_ancestry, self.image)
        for name, value in (('edge_pairs', edges), ('edge_ids', ids), ('tables', readonly(tables)),
                            ('input_ancestry', ancestry), ('eligible', readonly(np.ones(len(edges)), dtype=bool))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'identity', digest({'schema': 'relative_constructed_expected_moments.v1',
            'H': self.image.identity, 'edge_ids': ids, 'expected_tables': array_hash(self.tables),
            'ancestry': [asdict(a) for a in ancestry], 'role': self.role}))
        object.__setattr__(self, '_binding', _binding(self, ('image', 'edge_pairs', 'edge_ids', 'tables', 'input_ancestry', 'role', 'eligible', 'identity')))

    def validate_binding(self):
        _check(self, self._binding); self.image.validate_binding()

    source_group = property(lambda self: self.image.source_group)
    section_id = property(lambda self: self.image.section_id)


@dataclass(frozen=True, slots=True, eq=False)
class FixedBalancedProgram:
    gene_ids: tuple[str, ...]
    weights: np.ndarray
    program_id: str
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        genes, w = tuple(self.gene_ids), np.asarray(self.weights)
        if (not genes or len(set(genes)) != len(genes) or any(not isinstance(g, str) or not g or g != g.strip() for g in genes)
                or w.dtype.kind not in 'iuf' or w.shape != (len(genes),) or not np.isfinite(w).all()
                or abs(float(w.sum())) > 1e-12 or not np.any(w != 0)
                or not isinstance(self.program_id, str) or not self.program_id or self.program_id != self.program_id.strip()):
            raise ValueError('Fixed nonzero sum-zero gene-aligned program weights and identity required')
        object.__setattr__(self, 'gene_ids', genes); object.__setattr__(self, 'weights', readonly(w))
        object.__setattr__(self, 'identity', digest({'genes': genes, 'weights': array_hash(self.weights), 'program_id': self.program_id}))
        object.__setattr__(self, '_binding', _binding(self, ('gene_ids', 'weights', 'program_id', 'identity')))

    def validate_binding(self):
        _check(self, self._binding)


def _write_archive(path, arrays):
    if not isinstance(arrays, Mapping) or not arrays:
        raise ValueError('A nonempty bounded numerical archive mapping is required')
    for key, value in arrays.items():
        value = np.asarray(value)
        if (not isinstance(key, str) or not key or not key.replace('_', '').isalnum()
                or value.dtype != np.float64 or value.ndim > 6):
            raise ValueError('Exact float64 arrays and simple archive member names required')
    if sum(np.asarray(v).nbytes + 16384 for v in arrays.values()) > 64 * 1024 ** 2:
        raise ValueError('Numerical archive exceeds bounded allocation')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
    return {key: {'shape': list(np.shape(value)), 'dtype': np.asarray(value).dtype.str, 'hash': array_hash(value)} for key, value in arrays.items()}


def _read_archive(path, specs):
    path = Path(path); cap = 64 * 1024 ** 2
    if not isinstance(specs, dict) or not specs:
        raise ValueError('Nonempty numerical member specifications required')
    for key, spec in specs.items():
        if (not isinstance(key, str) or not key or not key.replace('_', '').isalnum()
                or not isinstance(spec, dict) or set(spec) != {'shape', 'dtype', 'hash'}
                or not isinstance(spec['shape'], list) or len(spec['shape']) > 6
                or spec['dtype'] != np.dtype(np.float64).str
                or not isinstance(spec['hash'], str) or len(spec['hash']) != 64
                or math_prod(spec['shape']) * 8 > cap):
            raise ValueError('Invalid bounded float64 numerical specifications')
    if path.stat().st_size > cap:
        raise ValueError('Nuisance archive exceeds bounded allocation')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != len(specs) or {m.filename for m in members} != {k + '.npy' for k in specs}:
            raise ValueError('Nuisance archive schema/member mismatch')
        expanded = 0
        for member in members:
            spec = specs[member.filename[:-4]]
            with archive.open(member) as stream:
                if stream.read(6) != b'\x93NUMPY':
                    raise ValueError('Missing numerical archive header')
                version = tuple(stream.read(2)); width = 2 if version == (1, 0) else 4
                if version not in ((1, 0), (2, 0)):
                    raise ValueError('Unsupported NPY header version')
                length = struct.unpack('<H' if width == 2 else '<I', stream.read(width))[0]
                if not 0 < length <= 16384:
                    raise ValueError('NPY header exceeds bounded allocation')
                header = ast.literal_eval(stream.read(length).decode('latin1'))
            if (not isinstance(header, dict) or set(header) != {'descr', 'fortran_order', 'shape'}
                    or type(header['fortran_order']) is not bool or type(header['shape']) is not tuple
                    or len(header['shape']) > 6):
                raise ValueError('Malformed bounded numerical header')
            dtype = np.dtype(header['descr']); size = math_prod(header['shape']) * dtype.itemsize
            if (list(header['shape']) != spec['shape'] or dtype.str != spec['dtype'] or dtype != np.float64
                    or size + 8 + width + length != member.file_size):
                raise ValueError('NPY shape/dtype/allocation mismatch before loading')
            expanded += member.file_size
        if expanded > cap:
            raise ValueError('Nuisance expanded allocation exceeds cap')
    with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
        result = {key: readonly(archive[key]) for key in specs}
    if any(array_hash(value) != specs[key]['hash'] for key, value in result.items()):
        raise ValueError('Nuisance numerical content integrity failure')
    return result


def math_prod(shape):
    result = 1
    for value in shape:
        if type(value) is not int or value < 0:
            raise ValueError('Exact bounded array dimensions required')
        result *= value
    return result


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FrozenMargins:
    row: np.ndarray
    column: np.ndarray
    image_identity: str
    source_group: str
    section_id: str
    gene_ids: tuple
    edge_ids: tuple
    evidence_kind: str
    input_ancestry: tuple
    provenance: dict
    identity: str
    _binding: tuple = field(repr=False)

    def __init__(self, token, *, row, column, image_identity, source_group, section_id, gene_ids, edge_ids,
                 evidence_kind, input_ancestry, provenance):
        if token is not _MARGIN_TOKEN:
            raise TypeError('Margins require an explicit expected-law or cross-fitted factory')
        row, column = np.asarray(row), np.asarray(column)
        genes, edges = tuple(gene_ids), tuple(tuple(e) for e in edge_ids)
        ancestry = tuple(input_ancestry)
        if (not genes or len(set(genes)) != len(genes) or not ancestry
                or any(type(a) is not InputAncestry for a in ancestry)
                or len({(a.input_id, a.modality) for a in ancestry}) != len(ancestry)
                or not isinstance(provenance, Mapping)
                or any(not isinstance(v, str) or not v or v != v.strip()
                       for v in (image_identity, source_group, section_id))):
            raise ValueError('Exact identities, typed fitting ancestry and explicit provenance required')
        if evidence_kind == 'constructed_oracle':
            if not isinstance(provenance.get('expected_moment_section_identity'), str):
                raise ValueError('Constructed oracle must name its exact expected-moment object')
        elif evidence_kind == 'cross_fitted':
            if (not isinstance(provenance.get('fold_plan_identity'), str)
                    or len(provenance.get('edge_fold_ids', ())) != len(edges)
                    or not provenance.get('fold_receipts')):
                raise ValueError('Cross-fitted provenance requires a fixed plan and per-edge fold receipts')
        if (evidence_kind not in ('cross_fitted', 'constructed_oracle') or row.shape != (len(edges), len(genes))
                or column.shape != row.shape or row.dtype.kind not in 'iuf' or column.dtype.kind not in 'iuf'
                or not np.isfinite(row).all() or not np.isfinite(column).all() or np.any(row <= 0) or np.any(column <= 0)
                or not np.allclose(row.sum(1), 1., rtol=0, atol=1e-12) or not np.allclose(column.sum(1), 1., rtol=0, atol=1e-12)):
            raise ValueError('Positive finite population pair margins summing to1 required; no fallback/floor')
        for name, value in (('row', readonly(row)), ('column', readonly(column)), ('image_identity', image_identity),
            ('source_group', source_group), ('section_id', section_id), ('gene_ids', genes), ('edge_ids', edges),
            ('evidence_kind', evidence_kind), ('input_ancestry', ancestry), ('provenance', frozen(plain(provenance)))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'identity', digest(self.metadata()))
        names = ('row', 'column', 'image_identity', 'source_group', 'section_id', 'gene_ids', 'edge_ids', 'evidence_kind', 'input_ancestry', 'provenance', 'identity')
        object.__setattr__(self, '_binding', _binding(self, names))

    def metadata(self):
        return {'schema': 'relative_frozen_population_margins.v1', 'row_hash': array_hash(self.row), 'column_hash': array_hash(self.column),
            'image_identity': self.image_identity, 'source_group': self.source_group, 'section_id': self.section_id,
            'gene_ids': self.gene_ids, 'edge_ids': self.edge_ids, 'evidence_kind': self.evidence_kind,
            'input_ancestry': [asdict(a) for a in self.input_ancestry], 'provenance': self.provenance}

    def validate_binding(self):
        _check(self, self._binding)

    def validate_for(self, section):
        self.validate_binding()
        if type(section) not in (RawMomentSection, ExpectedMomentSection):
            raise TypeError('Exact raw or expected moment section required')
        section.validate_binding()
        if (section.image.identity != self.image_identity or section.edge_ids != self.edge_ids
                or section.image.gene_ids != self.gene_ids or section.source_group != self.source_group
                or section.section_id != self.section_id):
            raise ValueError('Frozen pair margins differ from exact H/edge/gene/section identity')
        if self.evidence_kind == 'constructed_oracle' and (type(section) is not ExpectedMomentSection
                or self.provenance['expected_moment_section_identity'] != section.identity):
            raise ValueError('Constructed oracle margins require their exact expected-moment section')
        if self.evidence_kind == 'cross_fitted' and type(section) is not RawMomentSection:
            raise ValueError('Cross-fitted empirical margins require a raw moment section')

    def save(self, directory):
        self.validate_binding(); directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        path = directory / 'margins.npz'; specs = _write_archive(path, {'row': self.row, 'column': self.column})
        metadata = plain(self.metadata()) | {'identity': self.identity, 'arrays': specs, 'archive_sha256': sha256(path.read_bytes()).hexdigest()}
        metadata['metadata_hash'] = digest(metadata)
        meta = directory / 'margins.json'; meta.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False), encoding='utf-8')
        return meta

    @classmethod
    def load(cls, directory):
        directory = Path(directory); meta = directory / 'margins.json'; path = directory / 'margins.npz'
        if meta.stat().st_size > 8 * 1024 ** 2:
            raise ValueError('Margin metadata allocation cap exceeded')
        record = json.loads(meta.read_text(encoding='utf-8'))
        if record.pop('metadata_hash', None) != digest(record) or record.pop('schema') != 'relative_frozen_population_margins.v1':
            raise ValueError('Margin metadata integrity/schema mismatch')
        identity = record.pop('identity'); specs = record.pop('arrays')
        if path.stat().st_size > 64 * 1024 ** 2:
            raise ValueError('Margin archive allocation cap exceeded before hashing')
        if sha256(path.read_bytes()).hexdigest() != record.pop('archive_sha256'):
            raise ValueError('Margin archive byte integrity failure')
        arrays = _read_archive(path, specs)
        if array_hash(arrays['row']) != record.pop('row_hash') or array_hash(arrays['column']) != record.pop('column_hash'):
            raise ValueError('Margin array identity mismatch')
        record['input_ancestry'] = tuple(InputAncestry(**a) for a in record['input_ancestry'])
        result = cls(_MARGIN_TOKEN, **arrays, **record)
        if result.identity != identity:
            raise ValueError('Frozen margin identity changed on load')
        return result


def oracle_margins(section):
    if type(section) is not ExpectedMomentSection:
        raise TypeError('Constructed true-population oracle requires ExpectedMomentSection, never empirical products')
    section.validate_binding(); tables = section.tables
    total = tables.sum(axis=(1, 2))
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError('Zero/nonfinite expected pair mass has no identified population margins')
    row, column = tables.sum(2) / total[:, None], tables.sum(1) / total[:, None]
    return FrozenMargins(_MARGIN_TOKEN, row=row, column=column, image_identity=section.image.identity,
        source_group=section.source_group, section_id=section.section_id, gene_ids=section.image.gene_ids,
        edge_ids=section.edge_ids, evidence_kind='constructed_oracle', input_ancestry=section.input_ancestry,
        provenance={'expected_moment_section_identity': section.identity, 'not_cross_fitted': True,
                    'factory': 'exact_expected_cross_moment_row_column_sums; not raw empirical fractions'})


def perturbed_oracle_margins(section, row, column, provenance):
    """Explicit wrong-margin constructed condition; never an empirical crossfit."""
    if type(section) is not ExpectedMomentSection:
        raise TypeError('Perturbed oracle requires an exact constructed ExpectedMomentSection')
    section.validate_binding()
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError('A declared constructed perturbation provenance is required')
    if ('expected_moment_section_identity' in provenance
            and provenance['expected_moment_section_identity'] != section.identity):
        raise ValueError('Perturbation provenance names a different expected-moment section')
    declaration = plain(provenance) | {'expected_moment_section_identity': section.identity,
        'not_cross_fitted': True, 'is_true_margin_oracle': False,
        'factory': 'explicit_constructed_population_margin_perturbation'}
    return FrozenMargins(_MARGIN_TOKEN, row=row, column=column, image_identity=section.image.identity,
        source_group=section.source_group, section_id=section.section_id, gene_ids=section.image.gene_ids,
        edge_ids=section.edge_ids, evidence_kind='constructed_oracle', input_ancestry=section.input_ancestry,
        provenance=declaration)


def cross_fitted_margins(section, row, column, *, input_ancestry, provenance):
    """Freeze complementary-RNA predictions with their predetermined fold receipt."""
    if type(section) is not RawMomentSection:
        raise TypeError('Cross-fitted margins require an exact RawMomentSection')
    section.validate_binding()
    own_truth = {a.input_id for a in section.input_ancestry if a.modality == 'training_truth'}
    # A section can contain separate mixing blocks of the same RNA input. Such a
    # declaration is explicit in the plan receipt; independent fields cannot alias.
    if (provenance.get('independence_kind') == 'independent_fields'
            and any(a.modality == 'training_truth' and a.input_id in own_truth for a in input_ancestry)):
        raise ValueError('Independent-field nuisance ancestry includes scored RNA identity')
    return FrozenMargins(_MARGIN_TOKEN, row=row, column=column, image_identity=section.image.identity,
        source_group=section.source_group, section_id=section.section_id, gene_ids=section.image.gene_ids,
        edge_ids=section.edge_ids, evidence_kind='cross_fitted', input_ancestry=input_ancestry,
        provenance=provenance)
