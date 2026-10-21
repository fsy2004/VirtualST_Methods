"""Incremental owned NPY deployment with pure preflight before every factory.

CheckedDeployment retains a manifest and numeric-root lease, not model tensors.
The model's pure bundle validator receives a lazy read-only state Mapping. Each
lookup authenticates its complete bounded member; the caller must budget this
work instead of assuming that state/frozen guards have constant cost.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

import numpy as np
import torch

from .contracts import SCHEMA, Limits, Ledger, canonical, stable_id, check_deadline

_SCHEMA = SCHEMA+'.directory'
_PRODUCTION = {'__init__.py', 'contracts.py', 'source.py', 'imaging.py', 'adapters.py',
    'preparation.py', 'model.py', 'operator.py', 'persistence.py', 'learning.py', 'study.py',
    'assay_cache.py'}
_TOP = {'schema', 'bundle', 'source_pins', 'arrays', 'total_array_bytes', 'identity'}
_MEMBER = {'file', 'shape', 'dtype', 'data_bytes', 'header_bytes', 'file_bytes',
    'data_sha256', 'sha256', 'order', 'endian'}
_DTYPES = {'float64': np.dtype('<f8'), 'float32': np.dtype('<f4'),
           'int64': np.dtype('<i8'), 'bool': np.dtype('|b1')}
_TOKEN = object()
_IO = 1024*1024
_HEADER = 16384
_METADATA = 16*1024*1024


def _plain(value):
    return json.loads(canonical(value))


def _keys(value, expected, name):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError('Exact '+name+' fields required')


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Bounded integer '+name+' required')
    return value


def _sha(value):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('Canonical SHA256 required')
    return value


def _plain_path(directory, *, present):
    raw = Path(directory)
    if '..' in raw.parts:
        raise ValueError('Parent traversal is not a deployment path')
    root = raw.absolute()
    for path in (root, *root.parents):
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('Plain deployment path without symbolic links/junctions required')
    if present and not root.is_dir():
        raise ValueError('Existing plain deployment directory required')
    return root


def _regular(path):
    if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
        raise ValueError('Plain numeric deployment member required')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Regular numeric deployment file required')
    return info


def _signature(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _root_lease(root):
    return (_signature(root), tuple((p.name, _signature(p)) for p in sorted(root.iterdir())))


def _source_snapshot(supplied=None, *, deadline=math.inf, ledger=None):
    """Hash the actual local import closure, including ALL twelve sources.

This function parses source for imports only; it never imports dependencies or
evaluates model code. A supplied ROOT snapshot must equal the complete actual
closure, so it cannot waive files or substitute an old schema/source inventory.
    """
    package = Path(__file__).absolute().parent
    repository = package.parents[2]
    actual = {p.relative_to(package).as_posix() for p in package.rglob('*.py')}
    if actual != _PRODUCTION:
        raise ValueError('Exact registered twelve-file optimized source package required')
    pending = list(package.glob('*.py')); seen = {}
    def enqueue(module):
        if not module or module.split('.')[0] != 'virtualst': return
        parts = module.split('.')
        for j in range(1, len(parts)+1):
            candidate = repository.joinpath('src', *parts[:j], '__init__.py')
            if candidate.is_file() and candidate not in seen: pending.append(candidate)
        candidate = repository.joinpath('src', *parts).with_suffix('.py')
        if candidate.is_file() and candidate not in seen: pending.append(candidate)
    while pending:
        check_deadline(deadline)
        path = pending.pop()
        if path in seen: continue
        _regular(path)
        raw = path.read_bytes()
        if ledger is not None:
            ledger.add('deployment_source_hash_bytes', len(raw))
            ledger.add('deployment_source_file_reads')
        if len(raw) > 16*1024**2:
            raise ValueError('Bounded source file required')
        seen[path] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
        parts = path.relative_to(repository/'src').with_suffix('').parts[:-1]
        for node in ast.walk(ast.parse(raw, filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names: enqueue(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = ('.'.join((*parts[:len(parts)-node.level+1],
                    *((node.module or '').split('.') if node.module else ())))
                    if node.level else node.module or '')
                enqueue(module)
                for alias in node.names: enqueue(module+'.'+alias.name)
        if len(seen) > 256:
            raise ValueError('Unexpected source closure expansion')
    result = [dict(path=p.relative_to(repository).as_posix(), **seen[p]) for p in sorted(seen)]
    if supplied is not None and (type(supplied) is not list or supplied != result):
        raise ValueError('Supplied source pins differ from actual complete source closure')
    return result


def _spec(meta, limits):
    from .model import bundle_state_spec
    expected = bundle_state_spec(meta)
    if type(expected) is not dict or not expected or len(expected) > 8192:
        raise ValueError('Bounded closed model-state inventory required')
    result = {}
    for name, spec in expected.items():
        if type(name) is not str or re.fullmatch('[A-Za-z0-9_.]{1,256}', name) is None:
            raise ValueError('Bounded closed numeric state name required')
        _keys(spec, {'shape', 'dtype'}, 'pure tensor specification')
        shape = spec['shape']; dtype = spec['dtype']
        if (type(shape) not in (list, tuple) or len(shape) > 8
                or any(type(axis) is not int or axis < 0 for axis in shape)
                or type(dtype) is not str or dtype not in _DTYPES):
            raise ValueError('Closed numeric shape/dtype required')
        count = math.prod(shape)
        size = count*_DTYPES[dtype].itemsize
        if size > limits.max_array_bytes:
            raise ValueError('Numeric member exceeds declared per-array byte bound')
        result[name] = dict(shape=list(shape), dtype=dtype, data_bytes=size)
    return result


def current_source_pins():
    """Return the exact ordered local source closure before a ROOT fit protocol."""
    return _source_snapshot()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _read_metadata(root, limits):
    path = root/'metadata.json'; info = _regular(path)
    if info.st_size > min(_METADATA, limits.max_artifact_bytes):
        raise ValueError('Deployment metadata byte bound exceeded')
    raw = path.read_bytes()
    try:
        value = json.loads(raw, object_pairs_hook=_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON value')))
    except (UnicodeError, RecursionError) as error:
        raise ValueError('Bounded UTF8 deployment metadata required') from error
    if canonical(value) != raw:
        raise ValueError('Canonical complete deployment metadata required')
    return value, raw


def _header(stream, record):
    prefix = stream.read(10)
    if len(prefix) != 10 or prefix[:8] != b'\x93NUMPY\x01\x00':
        raise ValueError('Owned bounded NPY version1 header required')
    length = struct.unpack('<H', prefix[8:10])[0]
    if length < 1 or length+10 > _HEADER or length+10 != record['header_bytes']:
        raise ValueError('NPY header byte bound mismatch')
    encoded = stream.read(length)
    if len(encoded) != length or not encoded.endswith(b'\n'):
        raise ValueError('Truncated NPY header')
    try:
        expression = ast.parse(encoded.decode('latin1').strip(), mode='eval').body
        if (not isinstance(expression, ast.Dict)
                or any(not isinstance(key, ast.Constant) or type(key.value) is not str for key in expression.keys)
                or len({key.value for key in expression.keys}) != len(expression.keys)):
            raise ValueError('Unique plain NPY header keys required')
        value = ast.literal_eval(expression)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ValueError('Plain NPY header required') from error
    _keys(value, {'descr', 'fortran_order', 'shape'}, 'NPY header')
    if (value['descr'] != _DTYPES[record['dtype']].str or value['fortran_order'] is not False
            or type(value['shape']) is not tuple or list(value['shape']) != record['shape']
            or any(type(v) is not int for v in value['shape'])):
        raise ValueError('NPY descriptor/shape/order differs from pure model specification')
    return prefix+encoded


def _read_tensor(root, record, *, deadline=math.inf, costs=None):
    """Authenticate one member physically in bounded reads before exposing it."""
    path = root/record['file']; info = _regular(path); before = _signature(path)
    if info.st_size != record['file_bytes']:
        raise ValueError('Numeric file size changed')
    with path.open('rb') as stream:
        header = _header(stream, record)
        array = np.empty(tuple(record['shape']), dtype=_DTYPES[record['dtype']], order='C')
        payload = memoryview(array.reshape(-1)).cast('B')
        file_hash = sha256(header); data_hash = sha256(); position = 0
        while position < len(payload):
            check_deadline(deadline)
            stop = min(position+_IO, len(payload)); block = payload[position:stop]
            received = stream.readinto(block)
            if costs is not None:
                costs['numeric_read_calls'] += 1; costs['numeric_read_bytes'] += received or 0
            if received != len(block): raise ValueError('Truncated numeric NPY payload')
            values = np.frombuffer(block, dtype=_DTYPES[record['dtype']])
            if record['dtype'] == 'bool':
                raw = np.frombuffer(block, dtype=np.uint8)
                if np.any(raw > 1): raise ValueError('Boolean payload must contain actual zero/one bytes')
            elif not np.isfinite(values).all():
                raise ValueError('Finite deployment numeric state required')
            data_hash.update(block); file_hash.update(block); position = stop
        if stream.read(1): raise ValueError('Trailing numeric NPY bytes')
    if (_signature(path) != before or data_hash.hexdigest() != record['data_sha256']
            or file_hash.hexdigest() != record['sha256']):
        raise ValueError('Numeric state content/hash/lease changed')
    return torch.from_numpy(array)


class _StateView(Mapping):
    def __init__(self, root, arrays, deadline=math.inf, costs=None):
        self.root, self.arrays, self.deadline, self.costs = root, arrays, deadline, costs
    def __len__(self): return len(self.arrays)
    def __iter__(self): return iter(self.arrays)
    def __getitem__(self, key):
        return _read_tensor(self.root, self.arrays[key], deadline=self.deadline, costs=self.costs)


def _validate_directory(root, manifest, limits, *, sources, metadata_present, deadline=math.inf, ledger=None):
    from .model import validate_bundle
    _keys(manifest, _TOP, 'optimized deployment manifest')
    if manifest['schema'] != _SCHEMA: raise ValueError('Own optimized directory schema required')
    _sha(manifest['identity'])
    if manifest['identity'] != stable_id({k: v for k, v in manifest.items() if k != 'identity'}):
        raise ValueError('Deployment manifest identity mismatch')
    if manifest['source_pins'] != sources:
        raise ValueError('Actual complete source closure differs from deployment')
    expected = _spec(manifest['bundle'], limits)
    _keys(manifest['arrays'], expected, 'complete numeric inventory')
    total = total_file = 0; names = set()
    for index, name in enumerate(sorted(expected)):
        record = manifest['arrays'][name]; spec = expected[name]
        _keys(record, _MEMBER, 'numeric member')
        filename = 'state_'+str(index).zfill(6)+'.npy'
        if record['file'] != filename or filename in names:
            raise ValueError('Exact closed numeric member filename required')
        names.add(filename)
        if (type(record['shape']) is not list or any(type(v) is not int for v in record['shape'])
                or any(record[key] != spec[key] for key in ('shape', 'dtype', 'data_bytes'))):
            raise ValueError('Numeric manifest differs from derived model state specification')
        _integer(record['data_bytes'], 0, limits.max_array_bytes, 'payload bytes')
        header = _integer(record['header_bytes'], 10, _HEADER, 'header bytes')
        file_bytes = _integer(record['file_bytes'], 10, limits.max_array_bytes+_HEADER, 'file bytes')
        if file_bytes != header+record['data_bytes'] or record['order'] != 'C' or record['endian'] != 'little_or_byte':
            raise ValueError('Numeric size/order/endian declaration mismatch')
        _sha(record['sha256']); _sha(record['data_sha256'])
        total += record['data_bytes']; total_file += file_bytes
    if (type(manifest['total_array_bytes']) is not int or manifest['total_array_bytes'] != total
            or total_file > limits.max_artifact_bytes or total_file > limits.max_store_bytes):
        raise ValueError('Aggregate deployment numeric quota exceeded')
    inventory = names | ({'metadata.json'} if metadata_present else set())
    if {path.name for path in root.iterdir()} != inventory:
        raise ValueError('Exact completed deployment inventory required; partial/failed/extras unloadable')
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0,
        source_files=len(sources), source_bytes=sum(v['bytes'] for v in sources))
    for path in root.iterdir(): _regular(path)
    # Authenticate every member even if its semantics do not enter the model's
    # current prediction branch. The subsequent pure validator may reread some.
    try:
        for record in manifest['arrays'].values():
            value = _read_tensor(root, record, deadline=deadline, costs=costs); del value
        validate_bundle(manifest['bundle'], _StateView(root, manifest['arrays'], deadline, costs))
        if metadata_present:
            metadata_bytes = (root/'metadata.json').stat().st_size
            if total_file+metadata_bytes > min(limits.max_artifact_bytes, limits.max_store_bytes):
                raise ValueError('Complete artifact exceeds declared aggregate byte bound')
        check_deadline(deadline)
    finally:
        if ledger is not None:
            ledger.add('deployment_preflight_numeric_read_bytes', costs['numeric_read_bytes'])
            ledger.add('deployment_preflight_numeric_read_calls', costs['numeric_read_calls'])
    return costs


class CheckedDeployment:
    """Immutable pure-validated manifest/root lease; contains no numeric arrays."""
    __slots__ = ('_root', '_raw', '_lease', '_costs', '_locked')
    def __init__(self, token, root, raw, lease, costs):
        if token is not _TOKEN: raise TypeError('Use complete pure preflight')
        object.__setattr__(self, '_root', root); object.__setattr__(self, '_raw', raw)
        object.__setattr__(self, '_lease', lease); object.__setattr__(self, '_costs', canonical(costs))
        object.__setattr__(self, '_locked', True)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False): raise AttributeError('Checked deployment is immutable')
        object.__setattr__(self, name, value)
    @property
    def directory(self): return str(self._root)
    @property
    def metadata(self): return json.loads(self._raw)
    @property
    def bundle(self): return self.metadata['bundle']
    @property
    def identity(self): return self.metadata['identity']
    @property
    def costs(self): return json.loads(self._costs)


def _preflight(directory, *, limits, source_pins, deadline, ledger=None):
    if type(limits) is not Limits: raise TypeError('Exact finite deployment limits required')
    root = _plain_path(directory, present=True); initial = _root_lease(root)
    manifest, raw = _read_metadata(root, limits)
    sources = _source_snapshot(source_pins, deadline=deadline, ledger=ledger)
    costs = _validate_directory(root, manifest, limits, sources=sources, metadata_present=True, deadline=deadline, ledger=ledger)
    if _root_lease(root) != initial or (root/'metadata.json').read_bytes() != raw:
        raise ValueError('Deployment root changed during pure preflight')
    return CheckedDeployment(_TOKEN, root, raw, initial, costs)


def preflight_h_only(directory, *, limits, source_pins=None):
    """ALL schema/domain/state/source checks; no caller factory is accepted here."""
    return _preflight(directory, limits=limits, source_pins=source_pins, deadline=math.inf)


def _write_tensor(path, tensor, spec, ledger, deadline):
    if (type(tensor) is not torch.Tensor or tensor.device.type != 'cpu'
            or list(tensor.shape) != spec['shape']
            or str(tensor.dtype).removeprefix('torch.') != spec['dtype']):
        raise ValueError('Owned CPU tensor must match derived deployment specification')
    value = tensor.detach().contiguous(); array = value.numpy()
    if array.dtype.str != _DTYPES[spec['dtype']].str:
        raise ValueError('Explicit little-endian/byte numeric state required')
    record = dict(file=path.name, **spec, order='C', endian='little_or_byte')
    with path.open('xb') as stream:
        np.lib.format.write_array_header_1_0(stream,
            dict(descr=array.dtype.str, fortran_order=False, shape=array.shape))
        record['header_bytes'] = stream.tell()
        if record['header_bytes'] > _HEADER: raise ValueError('NPY header exceeds bounded grammar')
        ledger.add('deployment_numeric_header_write_bytes', record['header_bytes'])
        payload = memoryview(array.reshape(-1)).cast('B'); digest = sha256()
        for start in range(0, len(payload), _IO):
            check_deadline(deadline); block = payload[start:min(start+_IO, len(payload))]
            written = stream.write(block)
            ledger.add('deployment_numeric_write_calls'); ledger.add('deployment_numeric_write_bytes', written or 0)
            if written != len(block): raise OSError('Incomplete numeric payload write')
            digest.update(block)
        stream.flush(); os.fsync(stream.fileno())
    record['data_sha256'] = digest.hexdigest(); record['file_bytes'] = path.stat().st_size
    file_digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(_IO), b''):
            check_deadline(deadline); file_digest.update(block)
            ledger.add('deployment_numeric_hash_read_bytes', len(block))
    record['sha256'] = file_digest.hexdigest()
    return record


def _failure(root, error, phase):
    try:
        receipt = canonical(dict(schema=_SCHEMA+'.failure', status='UNLOADABLE', phase=phase,
            error_type=type(error).__name__, reason=str(error)[:2048]))
        with (root/'FAILED.json').open('xb') as stream:
            stream.write(receipt); stream.flush(); os.fsync(stream.fileno())
    except BaseException as receipt_error:
        error.add_note('Failure receipt unavailable: '+type(receipt_error).__name__)


def save_h_only(predictor, directory, *, limits, ledger, deadline, source_pins=None):
    from .model import state_bundle, validate_bundle
    if type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Exact finite limits and work ledger required')
    root = _plain_path(directory, present=False); root.mkdir(parents=True, exist_ok=False)
    phase = 'state_admission'
    try:
        check_deadline(deadline)
        meta, state = state_bundle(predictor); meta = _plain(meta)
        expected = _spec(meta, limits)
        if not isinstance(state, Mapping) or set(state) != set(expected):
            raise ValueError('Exact complete model state required')
        validate_bundle(meta, state)
        sources = _source_snapshot(source_pins, deadline=deadline, ledger=ledger)
        ledger.add('deployment_state_export_bytes', sum(v.numel()*v.element_size() for v in state.values()))
        arrays = {}; total = 0; phase = 'numeric_write'
        for index, name in enumerate(sorted(expected)):
            check_deadline(deadline)
            record = _write_tensor(root/('state_'+str(index).zfill(6)+'.npy'), state[name],
                                   expected[name], ledger, deadline)
            arrays[name] = record; total += record['file_bytes']
            if total > min(limits.max_artifact_bytes, limits.max_store_bytes):
                raise ValueError('Incremental deployment quota exceeded')
        manifest = dict(schema=_SCHEMA, bundle=meta, source_pins=sources, arrays=arrays,
                        total_array_bytes=sum(v['data_bytes'] for v in arrays.values()))
        manifest['identity'] = stable_id(manifest)
        phase = 'draft_full_preflight'
        costs = _validate_directory(root, manifest, limits, sources=sources,
                                    metadata_present=False, deadline=deadline, ledger=ledger)
        terminal_sources = _source_snapshot(source_pins, deadline=deadline, ledger=ledger)
        if terminal_sources != sources:
            raise ValueError('Source closure changed during deployment write')
        raw = canonical(manifest)
        if len(raw) > _METADATA or total+len(raw) > min(limits.max_artifact_bytes, limits.max_store_bytes):
            raise ValueError('Complete deployment artifact byte bound exceeded')
        phase = 'metadata_commit'; check_deadline(deadline)
        with (root/'metadata.partial').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        check_deadline(deadline)
        (root/'metadata.partial').rename(root/'metadata.json')
        ledger.add('deployment_metadata_commits')
        return dict(schema=_SCHEMA+'.save_receipt', complete=True, directory=str(root),
                    identity=manifest['identity'], numeric_members=len(arrays),
                    numeric_file_bytes=total, validation_costs=costs)
    except BaseException as error:
        _failure(root, error, phase); raise


def load_h_only(checked, *, factory, device, limits, ledger, deadline):
    """Recheck the complete original root immediately before ANY new factory."""
    from .imaging import ImageEngine
    from .model import restore_bundle
    if type(checked) is not CheckedDeployment or type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Pure checked deployment, limits and ledger required')
    if not callable(factory): raise TypeError('Declared genuine backbone factory required')
    check_deadline(deadline)
    if _root_lease(checked._root) != checked._lease:
        raise ValueError('Deployment root lease changed after preflight')
    fresh = _preflight(checked.directory, limits=limits, source_pins=None, deadline=deadline, ledger=ledger)
    if fresh._raw != checked._raw or fresh._lease != checked._lease:
        raise ValueError('Deployment changed before factory admission')
    meta = fresh.bundle
    if type(device) is not str or device != meta['image_spec']['device']:
        raise ValueError('Explicit reload device must match admitted saved execution recipe')
    check_deadline(deadline)
    engine = ImageEngine(factory, device=device, base_reference=meta['image_spec']['base_reference'],
                         limits=limits, ledger=ledger)
    restore_costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        if _root_lease(checked._root) != checked._lease:
            raise ValueError('Deployment changed during factory construction')
        if engine.image_spec != meta['image_spec']:
            raise ValueError('Genuine factory image architecture/base identity differs from saved model')
        _source_snapshot(fresh.metadata['source_pins'], deadline=deadline, ledger=ledger)
        predictor = restore_bundle(meta, _StateView(fresh._root, fresh.metadata['arrays'], deadline, restore_costs), engine)
        check_deadline(deadline)
        if _root_lease(checked._root) != checked._lease:
            raise ValueError('Deployment root changed before restored predictor return')
        ledger.add('deployment_load_returns')
        return predictor, engine
    except BaseException:
        if callable(getattr(engine, 'close', None)): engine.close()
        raise
    finally:
        ledger.add('deployment_restore_numeric_read_bytes', restore_costs['numeric_read_bytes'])
        ledger.add('deployment_restore_numeric_read_calls', restore_costs['numeric_read_calls'])
