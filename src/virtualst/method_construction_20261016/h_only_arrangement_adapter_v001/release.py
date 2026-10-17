"""Stdlib-only exact-byte release, fresh lease, and global prediction barrier.

Default verification permits constructed fixtures only.  A future actual run
requires an explicit exact-configuration/card authorization callback.  Nothing
here imports numerical libraries, decodes counts, or inherits an old release.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
from threading import RLock
from types import MappingProxyType


REPOSITORY = Path(__file__).resolve().parents[4]
WORK_ROOT = REPOSITORY / 'work/method_construction_20261016/h_only_arrangement_adapter_v001'
FIXTURE_ROOT = WORK_ROOT / 'releasefixtures'
SCHEMA = 'virtualst.h_only_arrangement.release.v1'
CARD_SCHEMA = 'virtualst.h_only_arrangement.resource_card.v1'
PROTOCOL_PATH = 'protocols/H_ONLY_ARRANGEMENT_FALSIFIER_20261017_v001.md'
PROTOCOL_SHA256 = '2db82fa8fcfce8fc825ca863aeb2643c756228d54371ac22eb2d09cd59c8cbeb'
ORIGINAL_CONFIG_SHA256 = '7e986ed778d765e681e7f0a15c4c81087c5fc84ad5c1b13aeca7c203a2da97f5'
ALL_CASE_IDS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
FIT_CASE_IDS = ('B1', 'C1', 'D1')
HELD_CASE_IDS = ('E1', 'F1', 'G2', 'H1')
SIX_GENE_IDS = ('CXCL9', 'CXCL10', 'CD3D', 'CD3E', 'CD8A', 'CD8B')
GENE_PAIRS = tuple((g, h) for g in range(6) for h in range(g + 1, 6))
ARMS = ('field', 'mean_only', 'direct_pair', 'ppml_mean')
CASE_SOURCE_GROUPS = MappingProxyType(dict(zip(ALL_CASE_IDS, (
    'HER2ST_2021_A', 'HER2ST_2021_B', 'HER2ST_2021_C', 'HER2ST_2021_D',
    'STNET_HER2ST_BC23567', 'STNET_HER2ST_BC23810',
    'STNET_HER2ST_BC23903', 'STNET_HER2ST_BC24044'))))
CASE_ROLES = MappingProxyType({case: 'unavailable_coverage' if case == 'A1'
    else 'fitting' if case in FIT_CASE_IDS else 'adaptive_evaluation' for case in ALL_CASE_IDS})
FIXED_QUERY = MappingProxyType({'tile_width': 4, 'tile_origin': (0, 0),
    'roi_bank': MappingProxyType({'total': 304, 'fitting': 67, 'adaptive_evaluation': 189}),
    'pair_rule': 'all_unordered_gene_pairs', 'quartet_rule': 'native_cardinal_edges_canonical_orientation'})
DEFAULT_OPTIONS = MappingProxyType({'max_steps': 100, 'max_seconds': 60.,
    'learning_rate': .001, 'penalty': .001, 'width': 64, 'rank': 4, 'seed': 20261017,
    'cpu_threads': 1})
SCREEN = MappingProxyType({'primary_arm': 'field',
    'comparators': ('mean_only', 'direct_pair', 'ppml_mean'),
    'minimum_relative_raw_product_logscore_reduction': .20,
    'each_held_source_strictly_lower': True,
    'weighting': 'source_equal_original_available_ROI_equal_declared_quartet_equal',
    'incomplete_policy': 'UNASSESSED/FAIL_INCOMPLETE'})
_CONFIG_CAP = 8 * 1024 ** 2
_INPUT_CAP = 64 * 1024 ** 2
_SOURCE_CAP = 4 * 1024 ** 2
_OUTPUT_CAP = 64 * 1024 ** 2
_LEASE_NAME = 'arrangement_release_lease.json'
_INVOCATION_NAME = 'arrangement_invocation_started.json'
_BARRIER_NAME = 'global_prediction_barrier.json'
_TOKEN = object()
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_NATIVE = re.compile(r'-?(?:0|[1-9][0-9]*)x-?(?:0|[1-9][0-9]*)\Z')


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _encoded(value):
    return (json.dumps(_plain(value), sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def _hash(value):
    return sha256(_encoded(value)).hexdigest()


def _keys(value, names, label):
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError(label + ' requires exactly its declared schema keys')


def _text(value, label):
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(c in value for c in '\x00\t\r\n')):
        raise ValueError(label + ' requires an exact nonempty string')
    return value


def _digest(value, label):
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(label + ' requires lowercase SHA256')
    return value


def _fixed(value, expected, label):
    if isinstance(expected, Mapping):
        _keys(value, expected, label)
        for k, v in expected.items():
            _fixed(value[k], v, label + '.' + k)
    elif isinstance(expected, (tuple, list)):
        if not isinstance(value, (tuple, list)) or len(value) != len(expected):
            raise ValueError(label + ' differs from the fixed protocol')
        for a, b in zip(value, expected):
            _fixed(a, b, label)
    elif type(value) is not type(expected) or value != expected:
        raise ValueError(label + ' differs from the fixed protocol')


def _integer(value, label, minimum=1, maximum=1000000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(label + ' requires a bounded exact integer')
    return value


def _relative(value, label):
    _text(value, label)
    relative = PurePosixPath(value)
    if ('\\' in value or ':' in value or relative.is_absolute() or relative.as_posix() != value
            or any(p in ('.', '..') or p.startswith('.') for p in relative.parts)):
        raise ValueError(label + ' requires a canonical visible relative POSIX path')
    return relative


def _no_links(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError('Path escapes its declared root') from exc
    current = root
    for part in (None,) + relative.parts:
        if part is not None:
            current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Symlink, junction or reparse paths are forbidden')
        if current != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError('Existing path ancestor must be a directory')
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Resolved path escapes its root')


def _path(root, relative, label='path'):
    result = Path(root).joinpath(*_relative(relative, label).parts)
    _no_links(result, root)
    return result


def _hash_file(path, size, maximum):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != size or not 0 < size <= maximum:
        raise ValueError('Pinned file size/type/cap mismatch: ' + str(path))
    digest = sha256(); consumed = 0
    with path.open('rb') as stream:
        while chunk := stream.read(min(1024 ** 2, maximum - consumed + 1)):
            consumed += len(chunk)
            if consumed > size or consumed > maximum:
                raise ValueError('Pinned file grew during verification')
            digest.update(chunk)
    if consumed != size:
        raise ValueError('Pinned file changed length during verification')
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FilePin:
    path: Path
    root: Path
    relative_path: str
    bytes: int
    sha256: str
    maximum: int

    def verify(self):
        _no_links(self.path, self.root)
        if _hash_file(self.path, self.bytes, self.maximum) != self.sha256:
            raise ValueError('Pinned bytes changed: ' + self.relative_path)

    def record(self):
        return {'path': self.relative_path, 'bytes': self.bytes, 'sha256': self.sha256}


def file_pin(path, *, root=REPOSITORY):
    """Return a JSON-ready exact-byte pin for explicit source/fixture/output use."""
    path, root = Path(path).absolute(), Path(root).absolute()
    _no_links(path, root)
    size = path.stat().st_size
    return {'path': path.relative_to(root).as_posix(), 'bytes': size,
            'sha256': _hash_file(path, size, max(_INPUT_CAP, _OUTPUT_CAP))}


def _pin(record, root, maximum, extra=()):
    _keys(record, ('path', 'bytes', 'sha256') + tuple(extra), 'file pin')
    size = _integer(record['bytes'], 'pin bytes', maximum=maximum)
    pin = FilePin(_path(root, record['path']), Path(root), record['path'], size,
                  _digest(record['sha256'], 'pin digest'), maximum)
    pin.verify()
    return pin


def _read_json(path, expected=None):
    size = _integer(path.stat().st_size, 'JSON bytes', maximum=_CONFIG_CAP)
    with path.open('rb') as stream:
        blob = stream.read(_CONFIG_CAP + 1)
    if len(blob) != size:
        raise ValueError('Bounded JSON size changed during verification')
    if expected is not None and sha256(blob).hexdigest() != expected:
        raise ValueError('Exact approved JSON digest differs')
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(blob.decode('utf-8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON value'))), size


def _exclusive_json(path, record):
    blob = _encoded(record)
    with path.open('xb') as stream:
        stream.write(blob); stream.flush(); os.fsync(stream.fileno())
    return sha256(blob).hexdigest()


def configuration_binding(data):
    """Commit every configuration field except its resource card's self pin."""
    return _hash({k: v for k, v in data.items() if k != 'resource_card'})


def _module_path(name):
    base = REPOSITORY / 'src' / name.replace('.', '/')
    if base.with_suffix('.py').is_file():
        return base.with_suffix('.py')
    if (base / '__init__.py').is_file():
        return base / '__init__.py'
    if base.is_dir():
        return None  # A namespace package has no source bytes of its own.
    raise ValueError('Unresolved local source import: ' + name)


def required_source_paths():
    """AST-only complete local closure of every new adapter source module."""
    prefix = 'virtualst.method_construction_20261016.h_only_arrangement_adapter_v001'
    folder = Path(__file__).parent
    pending = [prefix + ('' if p.stem == '__init__' else '.' + p.stem) for p in folder.glob('*.py')]
    visited, paths = set(), set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        visited.add(module)
        path = _module_path(module)
        pending.extend('.'.join(module.split('.')[:i]) for i in range(1, len(module.split('.'))))
        if path is None:
            continue
        _no_links(path, REPOSITORY)
        if path.stat().st_size > _SOURCE_CAP:
            raise ValueError('Source exceeds finite text cap')
        paths.add(path.relative_to(REPOSITORY).as_posix())
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(a.name for a in node.names if a.name == 'virtualst' or a.name.startswith('virtualst.'))
            elif isinstance(node, ast.ImportFrom):
                target = node.module or ''
                if node.level:
                    parts = package.split('.')
                    if node.level > len(parts):
                        raise ValueError('Relative import escapes local package')
                    target = '.'.join(parts[:len(parts) - node.level + 1]) + ('.' + target if target else '')
                if target == 'virtualst' or target.startswith('virtualst.'):
                    pending.append(target)
                    base = _module_path(target)
                    if base is None or base.name == '__init__.py':
                        for alias in node.names:
                            candidate = target + '.' + alias.name
                            location = REPOSITORY / 'src' / candidate.replace('.', '/')
                            if location.with_suffix('.py').is_file() or (location / '__init__.py').is_file():
                                pending.append(candidate)
    return tuple(sorted(paths))


def _options(options, *, constructed):
    _keys(options, DEFAULT_OPTIONS, 'options')
    _integer(options['max_steps'], 'max_steps', minimum=0, maximum=100)
    seconds = options['max_seconds']
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 <= seconds <= 60:
        raise ValueError('max_seconds must remain within finite source defaults')
    for name in ('learning_rate', 'penalty'):
        if type(options[name]) not in (int, float) or options[name] != DEFAULT_OPTIONS[name]:
            raise ValueError('Fixed optimizer contract differs')
    for name in ('width', 'rank', 'cpu_threads', 'seed'):
        _fixed(options[name], DEFAULT_OPTIONS[name], name)
    if not constructed and (options['max_steps'] != 100 or options['max_seconds'] != 60):
        raise ValueError('Actual finite defaults must be bound by a new prospective card')


@dataclass(slots=True)
class _LeaseState:
    lock: object = field(default_factory=RLock)
    claimed: bool = False
    started: bool = False
    claim_attempted: bool = False
    output_identity: tuple | None = None
    lease_hash: str | None = None
    invocation_hash: str | None = None
    barrier: object = None


@dataclass(frozen=True, slots=True, init=False)
class GlobalPredictionBarrier:
    release_identity: str
    identity: str
    path: Path
    model_pins: Mapping
    prediction_pins: Mapping
    geometry_identities: Mapping
    _capability: object = field(repr=False)
    _pin: FilePin = field(repr=False)
    _files: tuple = field(repr=False)
    _binding: tuple = field(repr=False)

    def __init__(self, token, *, release_identity, path, model_pins, prediction_pins,
                 geometry_identities, capability, pin, files):
        if token is not _TOKEN:
            raise TypeError('Prediction barriers can only be issued by an active verified release')
        for name, value in (('release_identity', release_identity), ('path', path),
                ('model_pins', _freeze(model_pins)), ('prediction_pins', _freeze(prediction_pins)),
                ('geometry_identities', _freeze(geometry_identities)), ('_capability', capability),
                ('_pin', pin), ('_files', tuple(files)), ('identity', pin.sha256)):
            object.__setattr__(self, name, value)
        names = ('release_identity', 'identity', 'path', 'model_pins', 'prediction_pins',
                 'geometry_identities', '_capability', '_pin', '_files')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def _verify(self, release):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Prediction barrier field replaced after authenticated binding')
        if self.release_identity != release.identity or self._capability is not release._capability:
            raise ValueError('Prediction barrier belongs to a different release capability')
        self._pin.verify()
        for pin in self._files:
            pin.verify()


@dataclass(frozen=True, slots=True, init=False)
class VerifiedArrangementRelease:
    configuration: Mapping
    cases: Mapping
    options: Mapping
    input_root: Path
    output_dir: Path
    config_path: Path
    config_sha256: str
    identity: str
    evidence_kind: str
    is_fixture: bool
    source_pins: tuple
    input_pins: tuple
    resource_card: Mapping | None
    runtime_limits: Mapping | None
    _config_pin: FilePin = field(repr=False)
    _metadata_pins: tuple = field(repr=False)
    _nonce: str = field(repr=False)
    _state: _LeaseState = field(repr=False)
    _capability: object = field(repr=False)
    _binding: tuple = field(repr=False)

    def __init__(self, token, **fields):
        if token is not _TOKEN:
            raise TypeError('Use verify_release for a new arrangement capability')
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'cases', self.configuration['cases'])
        object.__setattr__(self, 'options', self.configuration['options'])
        names = ('configuration', 'cases', 'options', 'input_root', 'output_dir', 'config_path',
            'config_sha256', 'identity', 'evidence_kind', 'is_fixture', 'source_pins', 'input_pins',
            'resource_card', 'runtime_limits', '_config_pin', '_metadata_pins', '_nonce', '_state', '_capability')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    def _assert_pins(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Verified release field replaced after immutable binding')
        for pin in (self._config_pin,) + self.source_pins + self.input_pins + self._metadata_pins:
            pin.verify()

    def claim_output(self):
        with self._state.lock:
            if self._state.claim_attempted:
                raise RuntimeError('Output claim already attempted; no retry or inheritance')
            self._state.claim_attempted = True
            self._assert_pins(); _no_links(self.output_dir, self.input_root)
            self.output_dir.mkdir(parents=True, exist_ok=False)
            self._state.output_identity = (self.output_dir.stat().st_dev, self.output_dir.stat().st_ino)
            self._state.lease_hash = _exclusive_json(self.output_dir / _LEASE_NAME, {
                'schema': 'virtualst.h_only_arrangement.lease.v1', 'release_identity': self.identity,
                'nonce': self._nonce, 'config_sha256': self.config_sha256,
                'one_invocation': True, 'retry_allowed': False})
            self._state.claimed = True
        return self.output_dir

    def _assert_claimed(self):
        self._assert_pins()
        if not self._state.claimed:
            raise RuntimeError('This release has not claimed a fresh output directory')
        _no_links(self.output_dir, self.input_root)
        info = self.output_dir.stat()
        if (info.st_dev, info.st_ino) != self._state.output_identity:
            raise ValueError('Claimed output directory was replaced')
        pin = self.output_dir / _LEASE_NAME
        _no_links(pin, self.output_dir)
        if _hash_file(pin, pin.stat().st_size, _CONFIG_CAP) != self._state.lease_hash:
            raise ValueError('New arrangement lease bytes changed')

    def begin_invocation(self):
        with self._state.lock:
            if self._state.started:
                raise RuntimeError('Arrangement invocation already consumed; no retry')
            self._assert_claimed()
            self._state.started = True
            self._state.invocation_hash = _exclusive_json(self.output_dir / _INVOCATION_NAME, {
                'schema': 'virtualst.h_only_arrangement.invocation.v1',
                'release_identity': self.identity, 'config_sha256': self.config_sha256,
                'nonce': self._nonce, 'retry_allowed': False})
        return self

    def assert_active(self):
        with self._state.lock:
            self._assert_claimed()
            if not self._state.started or self._state.invocation_hash is None:
                raise RuntimeError('Begin the one new invocation before numerical intake')
            marker = self.output_dir / _INVOCATION_NAME
            _no_links(marker, self.output_dir)
            if _hash_file(marker, marker.stat().st_size, _CONFIG_CAP) != self._state.invocation_hash:
                raise ValueError('Invocation marker bytes changed')
        return self

    def publish_prediction_barrier(self, model_pins, prediction_pins, geometry_identities):
        with self._state.lock:
            self.assert_active()
            if self._state.barrier is not None:
                raise RuntimeError('Global prediction barrier already published; no replacement')
            _keys(model_pins, ARMS, 'all four fitted model pins')
            _keys(prediction_pins, ARMS, 'all four arms predictions')
            _keys(geometry_identities, HELD_CASE_IDS, 'all held geometry identities')
            for case in HELD_CASE_IDS:
                _digest(geometry_identities[case], 'held geometry identity')
            pins = []; model_paths = {}; prediction_paths = []
            def files(records):
                if not isinstance(records, (tuple, list)) or not records:
                    raise ValueError('Every arm/model/source needs explicit nonempty persisted file pins')
                result = [_pin(record, self.output_dir, _OUTPUT_CAP) for record in records]
                pins.extend(result)
                if len({p.path for p in result}) != len(result):
                    raise ValueError('A payload group cannot repeat a file pin')
                return {p.path for p in result}
            for arm in ARMS:
                model_paths[arm] = files(model_pins[arm])
                _keys(prediction_pins[arm], HELD_CASE_IDS, 'held predictions for ' + arm)
                for case in HELD_CASE_IDS:
                    prediction_paths.extend(files(prediction_pins[arm][case]))
            for arm in ARMS:
                other_models = set().union(*(model_paths[a] for a in ARMS if a != arm))
                if not model_paths[arm] - other_models:
                    raise ValueError('Every arm needs its own persisted model artifact')
            models = set().union(*model_paths.values())
            if len(set(prediction_paths)) != len(prediction_paths) or models.intersection(prediction_paths):
                raise ValueError('Prediction payloads cannot impersonate another arm/source or model')
            paths = [p.path for p in pins]
            reserved = {self.output_dir / name for name in (_LEASE_NAME, _INVOCATION_NAME, _BARRIER_NAME)}
            if any(path in reserved for path in paths):
                raise ValueError('A barrier/lease marker cannot be a model or prediction payload')
            record = {'schema': 'virtualst.h_only_arrangement.global_prediction_barrier.v1',
                'release_identity': self.identity, 'config_sha256': self.config_sha256,
                'model_pins': _plain(model_pins), 'prediction_pins': _plain(prediction_pins),
                'geometry_identities': _plain(geometry_identities), 'all_models_and_predictions_before_held_decode': True}
            path = self.output_dir / _BARRIER_NAME
            digest = _exclusive_json(path, record)
            pin = FilePin(path, self.output_dir, _BARRIER_NAME, path.stat().st_size, digest, _CONFIG_CAP)
            barrier = GlobalPredictionBarrier(_TOKEN, release_identity=self.identity, path=path,
                model_pins=model_pins, prediction_pins=prediction_pins,
                geometry_identities=geometry_identities, capability=self._capability, pin=pin,
                files={p.path: p for p in pins}.values())
            self._state.barrier = barrier
            barrier._verify(self)
            return barrier

    def assert_prediction_barrier(self, barrier=None):
        with self._state.lock:
            self.assert_active()
            expected = self._state.barrier
            if type(expected) is not GlobalPredictionBarrier:
                raise RuntimeError('All four arms/all four held sources must persist before ANY held count decode')
            if barrier is not None and barrier is not expected:
                raise ValueError('Only this exact active authenticated barrier is accepted')
            expected._verify(self)
            return expected


def verify_release(config_path, expected_sha, fixture_root=None, authorize_actual=None):
    """Verify metadata and exact bytes; do not claim or invoke anything."""
    expected = _digest(expected_sha, 'approved configuration digest')
    if fixture_root is None:
        root = REPOSITORY.absolute(); constructed = False
    else:
        root = Path(fixture_root).absolute()
        work = WORK_ROOT.absolute()
        if root == work or not root.is_relative_to(work) or not root.is_dir():
            raise ValueError('Fixture root must be a distinct existing child of new adapter work')
        _no_links(root, work); constructed = True
    _no_links(root, root)
    config = Path(config_path).absolute(); _no_links(config, root)
    data, size = _read_json(config, expected)
    _keys(data, ('schema', 'execution_kind', 'genes', 'gene_pairs', 'query', 'cases',
        'arms', 'options', 'source_pins', 'output_dir', 'resource_card', 'protocol',
        'population_provenance'), 'arrangement configuration')
    _fixed(data['schema'], SCHEMA, 'schema')
    _fixed(data['execution_kind'], 'constructed_fixture' if constructed else 'actual_scientific', 'execution_kind')
    if not constructed and authorize_actual is None:
        raise PermissionError('No actual release: explicit exact-SHA/prospective-card authorization is required')
    _fixed(data['genes'], SIX_GENE_IDS, 'ordered six genes')
    _fixed(data['gene_pairs'], GENE_PAIRS, 'all fifteen gene pairs')
    _fixed(data['query'], FIXED_QUERY, 'native original ROI protocol')
    _fixed(data['arms'], ARMS, 'four model arms')
    _options(data['options'], constructed=constructed)
    output = _path(root, data['output_dir'], 'new output directory')
    allowed = root if constructed else WORK_ROOT.absolute()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError('Output must be a fresh child of new owned work')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Output already exists; no old lease or retry is accepted')
    if config == output or config.is_relative_to(output):
        raise ValueError('Configuration cannot live inside claimed output')
    if not isinstance(data['source_pins'], list) or not data['source_pins']:
        raise ValueError('Explicit source closure pins required')
    sources = tuple(_pin(p, REPOSITORY, _SOURCE_CAP) for p in data['source_pins'])
    if len({p.path for p in sources}) != len(sources) or {p.relative_path for p in sources} != set(required_source_paths()):
        raise ValueError('Source pins must exactly cover the new adapter/frozen-core AST closure')
    _keys(data['cases'], ALL_CASE_IDS, 'all eight retained cases')
    inputs = []; producers = set()
    for case_id in ALL_CASE_IDS:
        case = data['cases'][case_id]
        _keys(case, ('section', 'source_group', 'role', 'features', 'selection', 'counts',
                     'coverage', 'image_producer_identity'), 'case ' + case_id)
        for name, wanted in (('section', case_id), ('source_group', CASE_SOURCE_GROUPS[case_id]), ('role', CASE_ROLES[case_id])):
            _fixed(case[name], wanted, case_id + '.' + name)
        producers.add(_text(case['image_producer_identity'], 'H feature producer identity'))
        inputs.append(_pin(case['features'], root, _INPUT_CAP, ('n_support', 'width')))
        _integer(case['features']['n_support'], 'feature native support count', maximum=100000)
        _fixed(case['features']['width'], 768, 'full H-only width; no PCA')
        inputs.append(_pin(case['selection'], root, _INPUT_CAP))
        _keys(case['coverage'], ('support_ids', 'gene_ids'), 'native six-gene coverage metadata')
        support = case['coverage']['support_ids']
        if (not isinstance(support, list) or not support or len(set(support)) != len(support)
                or any(not isinstance(v, str) or _NATIVE.fullmatch(v) is None
                       or v != 'x'.join(str(int(x)) for x in v.split('x')) for v in support)):
            raise ValueError('Coverage requires exact unique native coordinate IDs')
        genes = tuple(g for g in SIX_GENE_IDS if not (case_id == 'A1' and g == 'CD3E'))
        _fixed(case['coverage']['gene_ids'], genes, 'six-gene coverage/A1 unavailable CD3E')
        if case_id == 'A1':
            if case['counts'] is not None:
                raise ValueError('A1 CD3E remains unavailable; no count provider is released')
        else:
            inputs.append(_pin(case['counts'], root, _INPUT_CAP, ('header_columns', 'ordered_gene_ids_sha256')))
            _integer(case['counts']['header_columns'], 'count header columns', minimum=6, maximum=100000)
            _digest(case['counts']['ordered_gene_ids_sha256'], 'ordered count gene header')
    if len(producers) != 1:
        raise ValueError('One fixed H-only feature producer required')
    if len(inputs) != 23 or len({p.path for p in inputs}) != 23:
        raise ValueError('Exactly sixteen H/selection and seven count inputs must be distinct')
    metadata = []; card = None; runtime_limits = None
    if constructed:
        if any(data[key] is not None for key in ('resource_card', 'protocol', 'population_provenance')):
            raise ValueError('Source-only fixtures do not manufacture an actual card/protocol/population release')
    else:
        _keys(data['protocol'], ('path', 'bytes', 'sha256'), 'frozen protocol byte pin')
        _fixed(data['protocol']['path'], PROTOCOL_PATH, 'frozen protocol path')
        _fixed(data['protocol']['sha256'], PROTOCOL_SHA256, 'frozen protocol bytes')
        protocol_pin = _pin(data['protocol'], root, _CONFIG_CAP)
        provenance = data['population_provenance']
        _keys(provenance, ('original_config', 'case_plan_metadata'), 'original population provenance')
        original = provenance['original_config']
        _keys(original, ('path', 'bytes', 'sha256'), 'original population configuration pin')
        _fixed(original['sha256'], ORIGINAL_CONFIG_SHA256, 'original population configuration digest')
        original_pin = _pin(original, root, _CONFIG_CAP)
        plans = provenance['case_plan_metadata']
        if not isinstance(plans, list) or not plans:
            raise ValueError('Original case-plan/status metadata pins must be explicitly supplied')
        plan_pins = tuple(_pin(record, root, _CONFIG_CAP) for record in plans)
        if original_pin.path.suffix != '.json' or any(p.path.suffix != '.json' for p in plan_pins):
            raise ValueError('Original population provenance must pin opaque JSON metadata only')
        metadata.extend((protocol_pin, original_pin) + plan_pins)
        card_pin = _pin(data['resource_card'], root, _CONFIG_CAP)
        card, _ = _read_json(card_pin.path, card_pin.sha256)
        _keys(card, ('schema', 'prospective', 'configuration_binding', 'options', 'screen',
                    'constructed_timing', 'runtime_limits'), 'prospective card')
        for name, wanted in (('schema', CARD_SCHEMA), ('prospective', True), ('configuration_binding', configuration_binding(data)), ('options', data['options'])):
            _fixed(card[name], wanted, 'prospective card ' + name)
        if not isinstance(card['screen'], dict) or not card['screen'] or not isinstance(card['constructed_timing'], dict):
            raise ValueError('Actual screen/timing must be supplied by the future frozen card')
        _fixed(card['screen'], SCREEN, 'fixed prospective comparison screen')
        runtime_limits = card['runtime_limits']
        _keys(runtime_limits, ('max_total_seconds', 'max_stage_seconds', 'max_rss_bytes',
                              'max_output_bytes', 'cpu_threads'), 'prospective runtime limits')
        for key in ('max_total_seconds', 'max_stage_seconds'):
            value = runtime_limits[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError('Prospective seconds must be positive and finite')
        for key in ('max_rss_bytes', 'max_output_bytes'):
            _integer(runtime_limits[key], key, maximum=2 ** 63 - 1)
        _fixed(runtime_limits['cpu_threads'], 1, 'CPU thread count')
        if runtime_limits['max_stage_seconds'] > runtime_limits['max_total_seconds']:
            raise ValueError('Prospective stage ceiling exceeds total ceiling')
        authorization = {'authorized': True, 'config_sha256': expected,
            'resource_card_sha256': card_pin.sha256, 'configuration_binding': configuration_binding(data),
            'protocol_sha256': protocol_pin.sha256, 'runtime_limits': _plain(runtime_limits)}
        if not callable(authorize_actual):
            raise PermissionError('Actual callback did not authorize this exact configuration/card binding')
        response = authorize_actual(_freeze(authorization))
        try:
            _fixed(response, authorization, 'exact actual authorization response')
        except ValueError as exc:
            raise PermissionError('Actual callback did not authorize this exact configuration/card binding') from exc
        metadata.append(card_pin)
    all_pins = tuple(inputs) + tuple(metadata)
    all_paths = [p.path for p in all_pins]
    if len(set(all_paths)) != len(all_paths) or any(p == config or p in {s.path for s in sources}
            or p == output or p.is_relative_to(output) for p in all_paths):
        raise ValueError('Input/source/config/output paths must not overlap')
    config_pin = FilePin(config, root, config.relative_to(root).as_posix(), size, expected, _CONFIG_CAP)
    for pin in (config_pin,) + sources + all_pins:
        pin.verify()
    nonce = secrets.token_hex(32)
    identity = _hash({'schema': SCHEMA, 'config_sha256': expected, 'input_root': str(root),
                      'output_dir': str(output), 'capability_nonce': nonce})
    return VerifiedArrangementRelease(_TOKEN, configuration=_freeze(data), input_root=root,
        output_dir=output, config_path=config, config_sha256=expected, identity=identity,
        evidence_kind='constructed' if constructed else 'scientific', is_fixture=constructed,
        source_pins=sources, input_pins=tuple(inputs), _config_pin=config_pin,
        resource_card=_freeze(card), runtime_limits=_freeze(runtime_limits),
        _metadata_pins=tuple(metadata), _nonce=nonce, _state=_LeaseState(), _capability=object())
