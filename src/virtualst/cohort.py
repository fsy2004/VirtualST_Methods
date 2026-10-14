"""Pinned cached H&E cases and fitting-header-only panel construction.

No RNA quantity enters ImageCase. The original author-retained count catalogue
still defines available supervision; a header intersection cannot recover
filtered genes or spots. Real roles, panel/descriptors and resource limits are
owned by the prospective runner, not inferred from cached outcomes here.
"""
import csv
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
import struct
import zipfile

import numpy as np
import torch

from .observation import ImageCase


_DIGEST = re.compile(r'[0-9a-fA-F]{64}\Z')
_MEMBERS = {'embeddings.npy', 'spot_ids.npy', 'pixel_xy.npy', 'grid_xy.npy'}


def _cap(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'positive integer {name} required')


def _ids(values, name):
    if isinstance(values, (str, bytes, set, frozenset, dict)):
        raise ValueError(f'ordered {name} ID sequence required')
    values = tuple(values)
    if not values or any(not isinstance(x, str) or not x or any(c in x for c in '\t\r\n') for x in values):
        raise ValueError(f'nonempty literal {name} IDs required')
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate {name} IDs')
    return values


def _path(root, value):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not isinstance(value, str) or not value:
        raise ValueError('explicit repository root and file path required')
    raw = Path(value)
    if '..' in raw.parts:
        raise ValueError('parent traversal outside declared repository path')
    if not raw.is_absolute() and any(part.startswith('.') for part in raw.parts):
        raise ValueError('hidden record path not allowed')
    candidate = (raw if raw.is_absolute() else root/raw).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('file path outside declared repository root')
    relative = candidate.relative_to(root)
    if any(part.startswith('.') or ':' in part for part in relative.parts):
        raise ValueError('hidden or alternate-stream path not allowed')
    return candidate, relative.as_posix()


def _pinned_bytes(spec, root, limit):
    _cap(limit, 'file byte cap')
    try:
        expected, size, name = spec['sha256'], spec['bytes'], spec['path']
    except (KeyError, TypeError) as exc:
        raise ValueError('pinned path, byte size and SHA-256 required') from exc
    if not isinstance(expected, str) or _DIGEST.fullmatch(expected) is None:
        raise ValueError('pinned SHA-256 required')
    _cap(size, 'pinned byte size')
    path, relative = _path(root, name)
    if size > limit or path.stat().st_size > limit:
        raise ValueError('pinned file exceeds compressed/file byte cap')
    with path.open('rb') as handle:
        payload = handle.read(limit + 1)
    if len(payload) > limit:
        raise ValueError('pinned file exceeds compressed/file byte cap')
    if sha256(payload).hexdigest() != expected.lower():
        raise ValueError('pinned file SHA-256 mismatch')
    if len(payload) != size:
        raise ValueError('pinned file byte size mismatch')
    return payload, relative


def _npy_header(archive, member, max_header_bytes):
    # Bound the declared header length BEFORE NumPy's header reader can read it.
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0)):
            raise ValueError('unsupported cached NPY header version')
        width, form = (2, '<H') if version == (1, 0) else (4, '<I')
        length_bytes = stream.read(width)
        if len(length_bytes) != width:
            raise ValueError('truncated NPY header length')
        length = struct.unpack(form, length_bytes)[0]
        if length < 1 or length > max_header_bytes:
            raise ValueError('NPY header exceeds byte cap')
        text = stream.read(length)
        if len(text) != length:
            raise ValueError('truncated NPY header')
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, _, dtype = reader(BytesIO(length_bytes+text), max_header_size=max_header_bytes)
        return shape, dtype, 8+width+length


def _preflight_npz(payload, n, width, *, max_uncompressed_bytes, max_array_bytes, max_header_bytes):
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        names = [x.filename for x in members]
        if len(names) != len(_MEMBERS) or set(names) != _MEMBERS:
            raise ValueError('exactly four unique cached image NPY members required')
        if any(x.flag_bits & 1 or x.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for x in members):
            raise ValueError('encrypted or unsupported archive member')
        if sum(x.file_size for x in members) > max_uncompressed_bytes:
            raise ValueError('archive uncompressed bytes exceed cap')
        expected_shapes = {'embeddings.npy': (n, width), 'spot_ids.npy': (n,),
                           'pixel_xy.npy': (n, 2), 'grid_xy.npy': (n, 2)}
        for member in members:
            if member.file_size > max_array_bytes:
                raise ValueError('archive member exceeds array allocation cap')
            shape, dtype, header_bytes = _npy_header(archive, member, max_header_bytes)
            if dtype.hasobject or dtype.fields is not None or not dtype.isnative:
                raise ValueError('object/structured/non-native NPY dtype rejected before allocation')
            if shape != expected_shapes[member.filename]:
                raise ValueError('cached feature/native support shape differs from pinned metadata')
            allowed = (dtype.kind == 'U' and 0 < dtype.itemsize <= 1024 if member.filename == 'spot_ids.npy'
                       else dtype.kind in 'iu' and dtype.itemsize <= 8 if member.filename == 'grid_xy.npy'
                       else dtype.kind == 'f' and dtype.itemsize in (4, 8))
            if not allowed:
                raise ValueError('unexpected cached NPY scalar dtype')
            allocation = math.prod(shape)*dtype.itemsize
            if allocation > max_array_bytes or header_bytes+allocation != member.file_size:
                raise ValueError('NPY size/allocation inconsistent or exceeds cap')
        if n*width*8 > max_array_bytes:
            raise ValueError('float64 feature conversion exceeds allocation cap')


def _selection_map(payload, expected_n):
    reader = csv.DictReader(StringIO(payload.decode('utf-8')), delimiter='\t')
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)) or not {'x', 'y', 'pixel_x', 'pixel_y'} <= set(fields):
        raise ValueError('selection grid/pixel columns required')
    rows = {}
    for row in reader:
        if None in row or any(row[k] is None for k in ('x', 'y', 'pixel_x', 'pixel_y')):
            raise ValueError('selection row width invalid')
        x, y, px, py = (float(row[k]) for k in ('x', 'y', 'pixel_x', 'pixel_y'))
        if not all(math.isfinite(x) for x in (x, y, px, py)) or max(abs(x), abs(y)) > 1e9:
            raise ValueError('finite bounded selection geometry required')
        # Exact cached producer semantics, src/m1_her2st_encoder.py:sources().
        grid = (int(x), int(y))
        ident = f'{grid[0]}x{grid[1]}'
        if ident in rows:
            raise ValueError('duplicate selection native ID after producer truncation')
        rows[ident] = (grid, (px, py))
        if len(rows) > expected_n:
            raise ValueError('selection row allocation exceeds pinned native support')
    return rows


def _grid_edges(grid, radius):
    lookup = {tuple(int(x) for x in xy): i for i, xy in enumerate(grid)}
    if len(lookup) != len(grid):
        raise ValueError('duplicate native grid locations')
    edges = []
    for i, xy in enumerate(grid):
        x, y = (int(v) for v in xy)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and dx*dx+dy*dy <= radius*radius+1e-12:
                    j = lookup.get((x+dx, y+dy))
                    if j is not None and j > i:
                        edges.append((i, j))
    return torch.tensor(sorted(edges), dtype=torch.long).reshape(-1, 2)


def load_cached_image(record, root, *, assay, support, max_bytes=16*1024*1024,
                      max_uncompressed_bytes=64*1024*1024, max_array_bytes=32*1024*1024,
                      max_header_bytes=16384, graph_radius=1.5):
    """Load one pinned H&E archive, preserving native feature/support order.

    All member headers, scalar types, shapes and allocation sizes are checked
    before np.load(allow_pickle=False). Exact ID/grid and 1e-6 pixel agreement
    with pinned source selection are required. Grid IDs follow the producer's
    int(float(x/y)) truncation toward zero, without remapping stored IDs.
    Edges connect existing native
    lattice sites within radius<=1.5; no forced bridge or kNN completion exists.
    The feature_source JSON binds image-only file/selection/source ancestry.
    """
    for name, value in (('uncompressed byte cap', max_uncompressed_bytes),
                        ('array byte cap', max_array_bytes), ('header byte cap', max_header_bytes)):
        _cap(value, name)
    if not isinstance(graph_radius, (int, float)) or isinstance(graph_radius, bool) or not math.isfinite(graph_radius) or not 0 < graph_radius <= 1.5:
        raise ValueError('native grid radius must be finite in (0,1.5]')
    try:
        spec, selection = record['features'], record['selection']
        n, width = spec['n_support'], spec['width']
        section, group = record['section'], record['source_group']
    except (KeyError, TypeError) as exc:
        raise ValueError('pinned feature/selection/source metadata required') from exc
    _cap(n, 'expected native support count')
    _cap(width, 'expected feature width')
    if any(not isinstance(x, str) or not x for x in (section, group, assay, support)):
        raise ValueError('case/source/assay/support metadata required')
    payload, feature_path = _pinned_bytes(spec, root, max_bytes)
    selection_payload, selection_path = _pinned_bytes(selection, root, max_bytes)
    try:
        rows = _selection_map(selection_payload, n)
        _preflight_npz(payload, n, width, max_uncompressed_bytes=max_uncompressed_bytes,
                       max_array_bytes=max_array_bytes, max_header_bytes=max_header_bytes)
        with np.load(BytesIO(payload), allow_pickle=False, max_header_size=max_header_bytes) as loaded:
            embeddings, ids, pixel, grid = (loaded[key] for key in ('embeddings', 'spot_ids', 'pixel_xy', 'grid_xy'))
        support_ids = _ids(ids.tolist(), 'cached support')
        if not all(np.isfinite(x).all() for x in (embeddings, pixel, grid)):
            raise ValueError('finite cached embeddings and positions required')
        if set(rows) != set(support_ids):
            raise ValueError('cached native IDs differ from source selection')
        expected_grid = np.array([rows[x][0] for x in support_ids], dtype=np.int64)
        expected_pixel = np.array([rows[x][1] for x in support_ids], dtype=np.float64)
        if not np.array_equal(grid, expected_grid) or not np.allclose(pixel, expected_pixel, rtol=0., atol=1e-6):
            raise ValueError('cached grid/pixel coordinates differ from source selection')
        edges = _grid_edges(grid, graph_radius)
    except (OSError, EOFError, UnicodeError, OverflowError, struct.error, zipfile.BadZipFile) as exc:
        raise ValueError('invalid cached feature archive or selection metadata') from exc
    ancestry = dict(section=section, source_group=group,
        author_patient_group=record.get('author_patient_group'),
        source_filename_identifier=record.get('source_filename_identifier'), block_id=record.get('block_id'),
        features=dict(path=feature_path, sha256=spec['sha256'].lower(), bytes=spec['bytes'], n_support=n, width=width),
        selection=dict(path=selection_path, sha256=selection['sha256'].lower(), bytes=selection['bytes']),
        graph=dict(rule='existing native lattice radius; isolated nodes retained', radius=graph_radius, unit='array grid'),
        coordinates=dict(grid='int(float(selection x/y)); producer truncation toward zero', pixel_absolute_tolerance=1e-6))
    image = ImageCase(section, group, support_ids, torch.from_numpy(embeddings).to(dtype=torch.float64),
                      edges, assay, support, json.dumps(ancestry, sort_keys=True, allow_nan=False))
    image.validate()
    return image


def read_gene_header(record, root, *, max_bytes=16*1024*1024, max_header_bytes=1024*1024):
    """Read only a pinned count header; no numeric row is parsed or selected."""
    _cap(max_header_bytes, 'count header byte cap')
    try:
        spec = record['counts']
    except (KeyError, TypeError) as exc:
        raise ValueError('pinned count-source metadata required') from exc
    payload, _ = _pinned_bytes(spec, root, max_bytes)
    try:
        with gzip.GzipFile(fileobj=BytesIO(payload)) as stream:
            header = stream.readline(max_header_bytes+1)
        if not header or len(header) > max_header_bytes:
            raise ValueError('count header absent or exceeds byte cap')
        genes = _ids(header.decode('utf-8').rstrip('\r\n').split('\t')[1:], 'stored gene')
    except (OSError, EOFError, UnicodeError) as exc:
        raise ValueError('invalid count header stream') from exc
    if len(genes) != spec.get('header_columns'):
        raise ValueError('count header width differs from pinned metadata')
    encoded = json.dumps(genes, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if sha256(encoded).hexdigest() != spec.get('ordered_gene_ids_sha256'):
        raise ValueError('ordered count header SHA-256 differs from metadata')
    return genes


def freeze_panel(training_records, root, *, genes=None, cap=None, seed=0):
    """Ordered fitting-header intersection, optionally hash-subsampled.

    Explicit genes preserve caller order and must occur in every fitting
    catalogue. Otherwise the common genes are sorted. If capped, choose the
    smallest SHA256(seed + NUL + literal gene) ranks, then preserve the initial
    order. Pass fitting records only and serialize this tuple, seed and exact
    source records before numeric reads. No held-out record or count is read.
    """
    training_records = tuple(training_records)
    if not training_records or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('training records and integer panel seed required')
    if cap is not None:
        _cap(cap, 'gene panel cap')
    sections = [x.get('section') for x in training_records]
    if any(not isinstance(s, str) or not s for s in sections) or len(set(sections)) != len(sections):
        raise ValueError('unique fitting section identities required')
    headers = [set(read_gene_header(x, root)) for x in training_records]
    common = set.intersection(*headers)
    candidates = tuple(sorted(common)) if genes is None else _ids(genes, 'requested panel')
    if not candidates or not set(candidates) <= common:
        raise ValueError('panel genes must occur in every fitting catalogue')
    if cap is not None and len(candidates) > cap:
        key = lambda g: (sha256((str(seed)+'\0'+g).encode('utf-8')).digest(), g)
        selected = set(sorted(candidates, key=key)[:cap])
        candidates = tuple(g for g in candidates if g in selected)
    return candidates
