"""Bounded native-count intake and image-only prediction persistence.

HER2ST ST-cnts is an author-published, selected/filtered catalogue at source
capture spots. Retaining its stored zeros does not recover excluded genes or
spots, or identify a selection-free biological abundance. The caller freezes
the panel, support, assay and source ancestry. No RNA QC, library offset or
normalization is performed here; counts never enter ImageCase.
"""
from decimal import Decimal, InvalidOperation
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import torch

from .observation import CountObservation


_SHA256 = re.compile(r'[0-9a-fA-F]{64}\Z')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
_MAX_EXACT_COUNT = 2**53


def _ids(values, label):
    if isinstance(values, (str, bytes, set, frozenset, dict)):
        raise ValueError(f'explicit ordered {label} ID sequence required')
    values = tuple(values)
    if not values or any(not isinstance(x, str) or not x or any(c in x for c in '\t\r\n') for x in values):
        raise ValueError(f'nonempty literal {label} IDs required')
    if len(set(values)) != len(values):
        raise ValueError(f'duplicate {label} IDs')
    return values


def _positive_cap(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'positive integer {label} byte cap required')


def _native_integer(token):
    # Parse exactly before float conversion; never round transformed labels.
    if len(token) > 128 or _NUMBER.fullmatch(token) is None:
        raise ValueError('native count token must be a finite nonnegative integer')
    try:
        value = Decimal(token)
        if not value.is_finite() or value < 0 or value > _MAX_EXACT_COUNT or value != value.to_integral_value():
            raise ValueError('native count must be integer valued and exactly representable in float64')
        return float(int(value))
    except InvalidOperation as exc:
        raise ValueError('invalid native integer count') from exc


def load_her2st_counts(path, *, support_ids, gene_ids, expected_sha256,
                       assay, support, source, max_compressed_bytes=16*1024*1024,
                       max_decompressed_bytes=128*1024*1024):
    """Read one pinned TSV.gz in explicit requested native/gene order.

    Absent rows/columns remain NaN with observed=False. Every stored requested
    integer, including zero and zero-only rows, is observed. Extra count rows
    are allowed, duplicate requested rows and ambiguous headers are rejected.
    Numeric tokens in unrequested rows/genes are not interpreted. Both byte
    caps include the entire stream; finding requested IDs never ends integrity
    checking early. The compressed SHA-256 is required before decompression.
    """
    support_ids, gene_ids = _ids(support_ids, 'support'), _ids(gene_ids, 'gene')
    if any(not isinstance(x, str) or not x.strip() for x in (assay, support, source)):
        raise ValueError('explicit assay, support and observation source required')
    if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
        raise ValueError('expected compressed SHA-256 required')
    _positive_cap(max_compressed_bytes, 'compressed')
    _positive_cap(max_decompressed_bytes, 'decompressed')
    path = Path(path)
    if path.stat().st_size > max_compressed_bytes:
        raise ValueError('compressed count file exceeds byte cap')
    with path.open('rb') as handle:
        payload = handle.read(max_compressed_bytes + 1)
    if len(payload) > max_compressed_bytes:
        raise ValueError('compressed count file exceeds byte cap')
    if sha256(payload).hexdigest() != expected_sha256.lower():
        raise ValueError('compressed count SHA-256 mismatch')

    counts = torch.full((len(support_ids), len(gene_ids)), float('nan'), dtype=torch.float64)
    observed = torch.zeros(counts.shape, dtype=torch.bool)
    support_index = {ident: i for i, ident in enumerate(support_ids)}
    found_rows = set()
    consumed = 0

    def line_from(stream):
        nonlocal consumed
        raw = stream.readline(max_decompressed_bytes - consumed + 1)
        consumed += len(raw)
        if consumed > max_decompressed_bytes:
            raise ValueError('decompressed count stream exceeds byte cap')
        return raw.decode('utf-8').rstrip('\r\n') if raw else None

    try:
        with gzip.GzipFile(fileobj=BytesIO(payload), mode='rb') as stream:
            header = line_from(stream)
            if header is None:
                raise ValueError('missing native count header')
            columns = header.split('\t')
            if len(columns) < 2:
                raise ValueError('gene header columns required')
            stored_genes = _ids(columns[1:], 'stored gene')
            stored_index = {ident: j + 1 for j, ident in enumerate(stored_genes)}
            requested_columns = [(j, stored_index[g]) for j, g in enumerate(gene_ids) if g in stored_index]
            while True:
                line = line_from(stream)
                if line is None:
                    break
                fields = line.split('\t')
                if len(fields) != len(columns) or not fields[0]:
                    raise ValueError('native count row width or support ID invalid')
                ident = fields[0]
                if ident not in support_index:
                    continue
                if ident in found_rows:
                    raise ValueError('duplicate requested support row')
                found_rows.add(ident)
                i = support_index[ident]
                for j, source_column in requested_columns:
                    counts[i, j] = _native_integer(fields[source_column])
                    observed[i, j] = True
    except (OSError, EOFError, UnicodeError) as exc:
        raise ValueError('invalid, truncated or non-UTF8 gzip count stream') from exc
    return CountObservation(support_ids, gene_ids, counts, observed, assay, support,
                            f'{source}; compressed_sha256={expected_sha256.lower()}')


def persist_prediction(prediction, path, *, model_id, metadata=None):
    """Save a Prediction ducktype as a no-pickle NPZ, without evaluation.

    Requires a caller-frozen model identity. Existing files are protected.
    Optional JSON metadata can bind assay/support/configuration provenance.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError('explicit model identity required')
    support_ids = _ids(prediction.support_ids, 'prediction support')
    gene_ids = _ids(prediction.gene_ids, 'prediction gene')
    arrays = {}
    for name in ('mean', 'log_mean', 'state'):
        value = getattr(prediction, name)
        if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.float64):
            raise ValueError('floating prediction tensors required')
        if value.ndim != 2 or value.shape[0] != len(support_ids) or not torch.isfinite(value).all():
            raise ValueError('finite prediction/native support alignment required')
        if name != 'state' and value.shape[1] != len(gene_ids):
            raise ValueError('prediction/gene query alignment mismatch')
        if name == 'mean' and torch.any(value < 0):
            raise ValueError('nonnegative predicted count means required')
        arrays[name] = value.detach().cpu().numpy()
    if not isinstance(prediction.case_id, str) or not prediction.case_id or not prediction.units:
        raise ValueError('prediction case and units required')
    record = dict(schema='virtualst.native_count_prediction.v1', model_id=model_id,
                  case_id=prediction.case_id, units=prediction.units,
                  diagnostics=prediction.diagnostics, metadata=metadata or {})
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with Path(path).open('xb') as handle:
        np.savez_compressed(handle, **arrays, support_ids=np.asarray(support_ids, dtype=np.str_),
                            gene_ids=np.asarray(gene_ids, dtype=np.str_),
                            metadata_json=np.asarray(encoded, dtype=np.str_))
