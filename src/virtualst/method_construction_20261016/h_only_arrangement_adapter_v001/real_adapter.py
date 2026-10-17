"""New-release-only full768 H intake and lazy raw six-gene count decoding.

Every complete H section and fixed ROI/query design is prepared before any
count value. Held counts require the global four-model/four-source prediction
barrier. This enforces local workflow integrity, not a Python/filesystem sandbox.
"""
from __future__ import annotations

import ast
import csv
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO, StringIO
import gzip
import json
import math
import re
import struct
from threading import RLock
from types import MappingProxyType
import zipfile

import numpy as np

from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry, MAX_EXACT_COUNT
from ..h_only_arrangement_v001.utils import array_hash, digest, frozen, readonly
from .geometry import GRAPH_RULE, SIX_GENE_IDS, compile_section_design, native_cardinal_edges
from . import release as _release

MAX_FILE_BYTES = 16 * 1024 ** 2
MAX_ARRAY_BYTES = 32 * 1024 ** 2
MAX_DECOMPRESSED_BYTES = 128 * 1024 ** 2
MAX_NPY_HEADER_BYTES = 16384
MAX_COUNT_HEADER_BYTES = 1024 ** 2
ASSAY = 'HER2ST_original_array_provided_catalogue_counts'
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
_MISSING = frozenset(('', 'NA', 'NaN', 'nan'))


def _assert_active(release):
    if type(release) is not _release.VerifiedArrangementRelease:
        raise TypeError('Only the distinct NEW VerifiedArrangementRelease permits input decoding')
    release.assert_active()


def _payload(release, spec):
    relative = spec['path']; path = _release._path(release.input_root, relative, 'arrangement input')
    pin = _release.FilePin(path, release.input_root, relative, spec['bytes'], spec['sha256'], MAX_FILE_BYTES)
    pin.verify()
    with path.open('rb') as stream:
        payload = stream.read(MAX_FILE_BYTES + 1)
    if len(payload) != pin.bytes or sha256(payload).hexdigest() != pin.sha256:
        raise ValueError('Pinned input bytes changed before decoding')
    return payload


def _integer_coordinate(value):
    try:
        coordinate = Decimal(value)
        if not coordinate.is_finite() or coordinate != coordinate.to_integral_value() or abs(coordinate) > 10 ** 9:
            raise ValueError('Selection native coordinates must be finite exact integers')
        return int(coordinate)
    except (InvalidOperation, TypeError) as exc:
        raise ValueError('Invalid exact native selection coordinate') from exc


def _selection(payload, expected_n):
    reader = csv.DictReader(StringIO(payload.decode('utf-8')), delimiter='\t')
    names = reader.fieldnames
    if (not names or len(set(names)) != len(names)
            or not {'x', 'y', 'pixel_x', 'pixel_y'} <= set(names)):
        raise ValueError('Original selection requires unique native and pixel-coordinate columns')
    result = {}
    for row in reader:
        if None in row or any(row[k] is None for k in ('x', 'y', 'pixel_x', 'pixel_y')):
            raise ValueError('Selection row width differs from its header')
        x, y = _integer_coordinate(row['x']), _integer_coordinate(row['y'])
        pixel = tuple(float(row[k]) for k in ('pixel_x', 'pixel_y'))
        if not all(math.isfinite(v) for v in pixel):
            raise ValueError('Finite original pixel-coordinate metadata required')
        identity = f'{x}x{y}'
        if identity in result:
            raise ValueError('Duplicate native selection identity')
        result[identity] = ((x, y), pixel)
        if len(result) > expected_n:
            raise ValueError('Selection exceeds pinned native support allocation')
    if len(result) != expected_n:
        raise ValueError('Selection differs from pinned original support count')
    return result


def _npy_header(archive, member):
    with archive.open(member) as stream:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError('Missing NPY magic')
        version = tuple(stream.read(2))
        if version not in ((1, 0), (2, 0)):
            raise ValueError('Only bounded NPY1/2 header formats supported')
        width = 2 if version == (1, 0) else 4
        raw_length = stream.read(width)
        if len(raw_length) != width:
            raise ValueError('Truncated NPY header length')
        length = struct.unpack('<H' if width == 2 else '<I', raw_length)[0]
        if not 0 < length <= MAX_NPY_HEADER_BYTES:
            raise ValueError('NPY header exceeds prospective allocation cap')
        raw_header = stream.read(length)
        if len(raw_header) != length:
            raise ValueError('Truncated NPY header')
        header = ast.literal_eval(raw_header.decode('latin1'))
    if not isinstance(header, dict) or set(header) != {'descr', 'fortran_order', 'shape'}:
        raise ValueError('Unexpected NPY header schema')
    return header['shape'], np.dtype(header['descr']), 8 + width + length


def _feature_arrays(payload, n, width):
    if width != 768 or type(n) is not int or not 1 <= n <= 100000:
        raise ValueError('Pinned full768 feature width and bounded original native count required')
    shapes = {'embeddings.npy': (n, width), 'spot_ids.npy': (n,), 'grid_xy.npy': (n, 2), 'pixel_xy.npy': (n, 2)}
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != 4 or {m.filename for m in members} != set(shapes):
            raise ValueError('Exactly four unique native feature NPZ members required')
        if sum(m.file_size for m in members) > 64 * 1024 ** 2 or n * width * 8 > MAX_ARRAY_BYTES:
            raise ValueError('Full-H expanded allocation exceeds declared cap')
        for member in members:
            if (member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or member.file_size > MAX_ARRAY_BYTES):
                raise ValueError('Feature archive encryption/compression/allocation unsupported')
            shape, dtype, header = _npy_header(archive, member)
            valid = (dtype.kind == 'U' and 0 < dtype.itemsize <= 1024 if member.filename == 'spot_ids.npy'
                     else dtype.kind in 'iu' and dtype.itemsize <= 8 if member.filename == 'grid_xy.npy'
                     else dtype.kind == 'f' and dtype.itemsize in (4, 8))
            if (shape != shapes[member.filename] or dtype.hasobject or dtype.fields is not None or not dtype.isnative
                    or not valid or header + math.prod(shape) * dtype.itemsize != member.file_size):
                raise ValueError('Feature NPY dtype/shape/expanded-byte allocation mismatch')
    with np.load(BytesIO(payload), allow_pickle=False, max_header_size=MAX_NPY_HEADER_BYTES) as archive:
        return {name: archive[name] for name in ('embeddings', 'spot_ids', 'grid_xy', 'pixel_xy')}


def _load_image(release, case_id):
    record = release.cases[case_id]
    selection = _selection(_payload(release, record['selection']), record['features']['n_support'])
    arrays = _feature_arrays(_payload(release, record['features']), record['features']['n_support'], record['features']['width'])
    ids = tuple(arrays['spot_ids'].tolist())
    if len(set(ids)) != len(ids) or set(ids) != set(selection):
        raise ValueError('Cached H support IDs differ from the original selection catalogue')
    grid = np.asarray([selection[identity][0] for identity in ids], dtype=np.int64)
    pixels = np.asarray([selection[identity][1] for identity in ids], dtype=np.float64)
    if (not np.array_equal(arrays['grid_xy'], grid) or not np.isfinite(arrays['pixel_xy']).all()
            or not np.allclose(arrays['pixel_xy'], pixels, atol=1e-6, rtol=0)
            or not np.isfinite(arrays['embeddings']).all()):
        raise ValueError('H/native coordinates/order or selection pixel metadata changed')
    if not set(record['coverage']['support_ids']) <= set(ids):
        raise ValueError('Pinned count-row coverage must lie in the full retained H catalogue')
    input_identity = 'arrangement_full768_H:' + digest({'case_id': case_id,
        'source_group': record['source_group'], 'features': dict(record['features']), 'selection': dict(record['selection'])})
    return HOnlySection(support_ids=ids, native_xy=grid, gene_ids=SIX_GENE_IDS,
        features=arrays['embeddings'], edges=native_cardinal_edges(grid),
        feature_producer_id=record['image_producer_identity'], input_identity=input_identity,
        source_group=record['source_group'], section_id=case_id, assay=ASSAY, patient_id=None, graph_rule=GRAPH_RULE)


def _native_integer(token):
    if len(token) > 128 or _NUMBER.fullmatch(token) is None:
        raise ValueError('Raw count token must be a finite nonnegative exact integer')
    try:
        value = Decimal(token)
        if not value.is_finite() or value < 0 or value > MAX_EXACT_COUNT or value != value.to_integral_value():
            raise ValueError('Raw native count cannot be normalized, fractional, infinite or rounded')
        return float(int(value))
    except InvalidOperation as exc:
        raise ValueError('Invalid exact native count token') from exc


def _decode_counts(release, case_id, image):
    record = release.cases[case_id]; spec = record['counts']
    if spec is None or case_id == 'A1':
        raise PermissionError('A1 lacks the fixed six-gene coverage and its counts are never opened')
    payload = _payload(release, spec)
    counts = np.full((len(image.support_ids), 6), np.nan); observed = np.zeros(counts.shape, dtype=bool)
    positions = {identity: i for i, identity in enumerate(image.support_ids)}
    expected_rows = set(record['coverage']['support_ids']); rows = set(); consumed = 0

    def line(stream, *, header=False):
        nonlocal consumed
        limit = min(MAX_DECOMPRESSED_BYTES - consumed, MAX_COUNT_HEADER_BYTES if header else MAX_DECOMPRESSED_BYTES - consumed)
        raw = stream.readline(limit + 1); consumed += len(raw)
        if len(raw) > limit or consumed > MAX_DECOMPRESSED_BYTES:
            raise ValueError('Raw count decompression exceeds prospective byte cap')
        return raw.decode('utf-8').rstrip('\r\n') if raw else None

    with gzip.GzipFile(fileobj=BytesIO(payload), mode='rb') as stream:
        header = line(stream, header=True)
        if header is None:
            raise ValueError('Missing full original count header')
        fields = header.split('\t'); genes = tuple(fields[1:])
        if (len(genes) != spec['header_columns'] or len(set(genes)) != len(genes) or any(not g for g in genes)
                or sha256(json.dumps(genes, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() != spec['ordered_gene_ids_sha256']
                or tuple(g for g in SIX_GENE_IDS if g in genes) != tuple(record['coverage']['gene_ids'])):
            raise ValueError('Pinned ordered full count header/schema differs')
        columns = [(j, genes.index(g) + 1) for j, g in enumerate(SIX_GENE_IDS) if g in genes]
        while True:
            stored = line(stream)
            if stored is None:
                break
            values = stored.split('\t'); identity = values[0]
            if len(values) != len(fields) or identity not in expected_rows or identity in rows:
                raise ValueError('Raw count row width/identity differs from pinned original coverage')
            rows.add(identity)
            for j, column in columns:
                token = values[column]
                if token in _MISSING:
                    continue
                counts[positions[identity], j] = _native_integer(token)
                observed[positions[identity], j] = True
    if rows != expected_rows:
        raise ValueError('Raw count row coverage shrank or changed from pinned metadata')
    identity = 'arrangement_raw_counts:' + digest({'case_id': case_id, 'pin': dict(spec), 'coverage': dict(record['coverage'])})
    role = record['role']
    ancestry = ((InputAncestry(image.input_identity, image.source_group),
        InputAncestry(identity, image.source_group, modality='training_truth')) if role == 'fitting' else ())
    return CountsFrame(case_id, image.identity, counts, observed, ancestry, identity, role,
        {'source_group': image.source_group, 'patient_id': None, 'assay': ASSAY,
         'count_units': 'raw_native_integer_counts', 'count_transform': 'none',
         'source_metadata_pin': dict(spec), 'coverage_support_ids': tuple(record['coverage']['support_ids']),
         'declared_role': role, 'release_identity': release.identity,
         'unknown_cells_preserved': int((~observed).sum())})


@dataclass(frozen=True, slots=True, eq=False)
class CountsFrame:
    case_id: str
    image_identity: str
    counts: np.ndarray = field(repr=False)
    observed: np.ndarray = field(repr=False)
    input_ancestry: tuple
    count_input_identity: str
    role: str
    provenance: dict
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _ancestry_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        values, mask = np.asarray(self.counts), np.asarray(self.observed)
        if (values.dtype.kind not in 'iuf' or values.ndim != 2 or values.shape[1] != 6
                or mask.dtype != np.bool_ or mask.shape != values.shape
                or np.isinf(values).any()
                or not np.isfinite(values[mask]).all() or np.any(values[mask] < 0)
                or np.any(values[mask] > MAX_EXACT_COUNT) or np.any(values[mask] != np.floor(values[mask]))):
            raise ValueError('Full-H-aligned raw six-gene integer counts and explicit mask required')
        if self.role not in ('fitting', 'adaptive_evaluation') or (self.role == 'adaptive_evaluation' and self.input_ancestry):
            raise ValueError('Held observations cannot be labeled fitting input ancestry')
        ancestry = tuple(self.input_ancestry)
        if self.role == 'fitting' and (not ancestry or any(type(a) is not InputAncestry or a.role != 'fitting'
                or a.source_group != self.provenance['source_group'] for a in ancestry)
                or {a.modality for a in ancestry} != {'h_only', 'training_truth'}
                or len({a.input_id for a in ancestry}) != len(ancestry)
                or not any(a.input_id == self.count_input_identity and a.modality == 'training_truth' for a in ancestry)):
            raise ValueError('Fitting frame requires its exact typed H and raw-count ancestry')
        object.__setattr__(self, 'counts', readonly(values)); object.__setattr__(self, 'observed', readonly(mask, dtype=bool))
        object.__setattr__(self, 'input_ancestry', tuple(self.input_ancestry)); object.__setattr__(self, 'provenance', frozen(self.provenance))
        object.__setattr__(self, 'identity', digest({'schema': 'arrangement_native_counts_frame.v1',
            'case': self.case_id, 'H': self.image_identity, 'counts': array_hash(self.counts),
            'observed': array_hash(self.observed), 'count_input_identity': self.count_input_identity,
            'role': self.role, 'provenance': self.provenance, 'input_ancestry': [asdict(a) for a in ancestry]}))
        names = ('case_id', 'image_identity', 'counts', 'observed', 'input_ancestry', 'count_input_identity', 'role', 'provenance', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, name) for name in names)))
        object.__setattr__(self, '_ancestry_binding', tuple((a, a.input_id, a.source_group, a.role, a.modality) for a in ancestry))

    def validate_binding(self):
        if any(getattr(self, name) is not value for name, value in zip(*self._binding)):
            raise ValueError('Raw count frame replaced after immutable binding')
        if any((a.input_id, a.source_group, a.role, a.modality) != (i, s, r, m)
               for a, i, s, r, m in self._ancestry_binding):
            raise ValueError('Fitting count ancestry replaced after immutable binding')


class _CountAccess:
    def __init__(self, release, images, designs, events):
        self._release, self._images, self._designs, self._events = release, images, designs, events
        self._attempted = set(); self._lock = RLock()

    def _read(self, case_id, gate=None):
        with self._lock:
            if case_id in self._attempted:
                raise PermissionError('One count decode attempt per source, including failed attempts')
            self._attempted.add(case_id)
        self._events.append('COUNT_DECODE_ATTEMPT:' + case_id)
        frame = _decode_counts(self._release, case_id, self._images[case_id])
        _assert_active(self._release)
        if gate is not None:
            self._release.assert_prediction_barrier(gate)
        return frame

    def load_fitting_counts(self, case_id):
        _assert_active(self._release)
        if case_id not in _release.FIT_CASE_IDS:
            raise PermissionError('Fitting count access is only B1/C1/D1; A1 is never opened')
        return self._read(case_id)

    def load_held_counts(self, case_id, gate):
        _assert_active(self._release)
        if case_id not in _release.HELD_CASE_IDS:
            raise PermissionError('Held count access is only E1/F1/G2/H1')
        gate = self._release.assert_prediction_barrier(gate)
        if any(gate.geometry_identities[case] != self._designs[case].identity for case in _release.HELD_CASE_IDS):
            raise ValueError('Global persisted predictions must bind all exact held H/query designs')
        return self._read(case_id, gate)


@dataclass(frozen=True, slots=True)
class ArrangementInputs:
    images: object
    designs: object
    coverage: object
    load_fitting_counts: object
    load_held_counts: object
    _events: list = field(repr=False)

    @property
    def events(self):
        return tuple(self._events)


def load_inputs(release):
    """All eight full-H contexts/metadata geometries once, then lazy count access."""
    _assert_active(release)
    # A failed H decode also consumes this single numerical-intake boundary.
    marker = release.output_dir / 'arrangement_H_intake_started.json'
    with marker.open('x', encoding='utf-8') as stream:
        json.dump({'release_identity': release.identity, 'all_H_before_counts': True, 'retry_allowed': False}, stream)
    images, designs, events = {}, {}, []
    for case_id in _release.ALL_CASE_IDS:
        _assert_active(release)
        image = _load_image(release, case_id); images[case_id] = image
        record = release.cases[case_id]
        designs[case_id] = compile_section_design(image, case_id=case_id,
            coverage_support_ids=record['coverage']['support_ids'], coverage_gene_ids=record['coverage']['gene_ids'])
        events.append('H_GEOMETRY_PREPARED:' + case_id)
    _assert_active(release)
    bank = (sum(d.coverage['n_occupied'] for d in designs.values()),
        sum(designs[c].coverage['n_available'] for c in _release.FIT_CASE_IDS),
        sum(designs[c].coverage['n_available'] for c in _release.HELD_CASE_IDS))
    if not release.is_fixture and bank != (304, 67, 189):
        raise ValueError('Original metadata-predeclared304/67/189 ROI bank changed')
    events.append('ALL_EIGHT_H_GEOMETRY_BEFORE_ANY_COUNT_ARRAY')
    images, designs = MappingProxyType(images), MappingProxyType(designs)
    coverage = MappingProxyType({case: design.coverage for case, design in designs.items()})
    access = _CountAccess(release, images, designs, events)
    return ArrangementInputs(images, designs, coverage, access.load_fitting_counts, access.load_held_counts, events)
