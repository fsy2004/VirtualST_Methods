"""Independent verification of SAVED native execution artifacts, never raw RNA.

Importing this module uses only the standard library.  A mandatory external
expected card and the complete terminal/barrier gate precede numeric imports.
Constructed fixtures are restricted to this verifier's own work directory.
No execution-package, Torch, pretrained-loader, or original input file is used.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import sys
import zipfile


FIT_CASES = ('A1', 'B1', 'C1', 'D1')
SCORE_CASES = ('E1', 'F1', 'G2', 'H1')
ARM_IDS = ('frozen_pooled_mil', 'frozen_token_mil', 'adapted_token_mil',
           'adapted_profile_bp', 'adapted_profile_observed')
CANDIDATE_ARM, PRIMARY_ARM = ARM_IDS[-1], ARM_IDS[1]
VALID_STATES = frozenset(('PASS', 'CONVERGED', 'TIME_LIMIT', 'MAX_OUTER',
    'MAX_STEPS', 'WORK_LIMIT', 'MAX_HEAD', 'MAX_CG', 'PROFILE_ROOT_LIMIT',
    'STALLED_LINE_SEARCH', 'IMAGE_GRADIENT_ZERO'))
REPO = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO / 'work/research_hub_20261016/native_execution_verifier_v001'
HARD_LIMITS = {'max_output_bytes': 4 * 1024**3, 'max_artifact_bytes': 512 * 1024**2,
               'max_array_bytes': 512 * 1024**2, 'max_json_bytes': 8 * 1024**2}
DEFAULT_LIMITS = {'max_output_bytes': 256 * 1024**2, 'max_artifact_bytes': 64 * 1024**2,
                  'max_array_bytes': 32 * 1024**2, 'max_json_bytes': 4 * 1024**2}
HEX = re.compile(r'[0-9a-f]{64}\Z')
TENSOR_NAME = re.compile(r'[A-Za-z0-9_.]{1,200}\Z')
SELECTED_SOURCE_MODULES = frozenset(('virtualst.he_st_native_learner_v001.contracts',
    'virtualst.he_st_native_learner_v001.encoder', 'virtualst.he_st_native_learner_v001.model',
    'virtualst.he_st_native_learner_v001.render', 'virtualst.he_st_native_learner_v001.persistence',
    'virtualst.he_st_native_geometry_v001.geometry', 'virtualst.he_st_measure_v001.operator'))
FORBIDDEN = frozenset(('pixels', 'pixelvalues', 'rgb', 'canvas', 'counts', 'count',
    'targets', 'target', 'targetvalues', 'targetcounts', 'observed', 'mask', 'masks',
    'weights', 'depth', 'librarydepth', 'rna', 'targetrna', 'estate', 'estepstate',
    'allocations', 'sufficientstatistics', 'gradients', 'gradient', 'trainingcache',
    'trainingpayload', 'optimizerstate', 'optimizer', 'y', 'ehat'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def _json(raw):
    def finite_float(value):
        result = float(value)
        require(math.isfinite(result), 'nonfinite JSON numeric literal')
        return result
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_float=finite_float,
                          parse_constant=lambda v: require(False, 'nonfinite JSON: ' + v))
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('invalid or excessively nested UTF-8 JSON') from exc


def read_json(path, cap=8 * 1024**2):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'regular JSON file required')
    require(0 < path.stat().st_size <= cap, 'JSON file exceeds finite bound')
    with path.open('rb') as stream:
        raw = stream.read(cap + 1)
    require(len(raw) <= cap, 'JSON file grew beyond bound')
    return _json(raw)


def _ids(value, label):
    require(type(value) is list and bool(value)
            and all(type(v) is str and v.strip() for v in value)
            and len(set(value)) == len(value), label + ': ordered unique strings required')
    return value


def _hash(value, label):
    require(type(value) is str and HEX.fullmatch(value) is not None, label + ': SHA256 required')
    return value


def _clean_h_only(value, depth=0):
    require(depth <= 16, 'H-only metadata nesting cap')
    if type(value) is dict:
        require(len(value) <= 256, 'H-only metadata dictionary cap')
        for key, item in value.items():
            require(type(key) is str and key and len(key) <= 256, 'H-only metadata key')
            require(key.casefold().replace('_', '').replace('-', '') not in FORBIDDEN,
                    'payload-bearing H-only metadata: ' + key)
            _clean_h_only(item, depth + 1)
    elif type(value) is list:
        require(len(value) <= 4096, 'H-only metadata list cap')
        for item in value:
            _clean_h_only(item, depth + 1)
    elif type(value) is str:
        require(len(value) <= 4096, 'H-only metadata string cap')
    else:
        require(value is None or type(value) is bool
                or type(value) is int and abs(value) < 2**63
                or type(value) is float and math.isfinite(value), 'H-only metadata scalar')


class SavedStore:
    """Finite, no-link, output-relative reads with role-specific path ownership."""
    def __init__(self, output, limits):
        original = Path(output).absolute()
        require(original.is_dir() and not original.is_symlink(), 'regular output directory required')
        for ancestor in (original,) + tuple(original.parents):
            info = ancestor.lstat()
            require(not stat.S_ISLNK(info.st_mode)
                    and not (getattr(info, 'st_file_attributes', 0) & 0x400),
                    'linked/reparse output ancestry')
        self.output = original.resolve(strict=True)
        self.limits = limits
        self.roles, self.identities = {}, {}
        self.files = {}
        self.bytes_hashed = 0
        total = 0
        for directory, subdirs, files in os.walk(self.output, followlinks=False):
            for name in subdirs + files:
                path = Path(directory) / name
                info = path.lstat()
                require(not stat.S_ISLNK(info.st_mode)
                        and not (getattr(info, 'st_file_attributes', 0) & 0x400),
                        'linked/reparse output path')
                if path.is_file():
                    require(stat.S_ISREG(info.st_mode) and getattr(info, 'st_nlink', 1) == 1,
                            'regular unlinked artifact required')
                    total += info.st_size
                    require(total <= limits['max_output_bytes'], 'output exceeds finite byte cap')
                    require(len(self.files) < 10000, 'output file-count cap')
                    self.files[path.relative_to(self.output).as_posix()] = info.st_size
        self.total_bytes = total

    def path(self, relative):
        require(type(relative) is str and bool(relative) and '\\' not in relative
                and ':' not in relative and '\x00' not in relative, 'unsafe relative artifact path')
        parsed = PurePosixPath(relative)
        require(not parsed.is_absolute() and str(parsed) == relative
                and all(p not in ('', '.', '..') and not p.endswith(('.', ' ')) for p in parsed.parts),
                'unsafe relative artifact path')
        path = self.output.joinpath(*parsed.parts)
        require(path.resolve(strict=True).is_relative_to(self.output), 'artifact path escaped output')
        require(relative in self.files and path.is_file(), 'missing saved artifact')
        return path

    def pin(self, ref, role, *, kind=None, card_id=None, case_id=None, arm_id=None):
        require(type(ref) is dict and type(ref.get('bytes')) is int and ref['bytes'] >= 0,
                'malformed artifact pin')
        path = self.path(ref.get('path'))
        require(ref['bytes'] <= self.limits['max_artifact_bytes']
                and path.stat().st_size == ref['bytes'], 'artifact size/cap mismatch')
        _hash(ref.get('sha256'), 'artifact hash')
        canonical_path = str(path.resolve()).casefold()
        previous = self.roles.setdefault(canonical_path, role)
        require(previous == role, 'duplicate artifact path used for distinct roles')
        previous_ref = self.identities.setdefault(role, ref)
        require(previous_ref == ref, 'conflicting repeated artifact reference')
        for key, expected in (('kind', kind), ('card_id', card_id),
                              ('case_id', case_id), ('arm_id', arm_id)):
            if expected is not None:
                require(ref.get(key) == expected, 'artifact reference identity mismatch: ' + key)
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            opened = os.fstat(stream.fileno())
            require(stat.S_ISREG(opened.st_mode) and opened.st_size == ref['bytes']
                    and getattr(opened, 'st_nlink', 1) == 1
                    and not getattr(opened, 'st_file_attributes', 0) & 0x400, 'artifact changed before open')
            remaining = ref['bytes']
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                require(bool(block), 'artifact truncated during bounded hash')
                hasher.update(block)
                self.bytes_hashed += len(block)
                remaining -= len(block)
            require(stream.read(1) == b'' and os.fstat(stream.fileno()).st_size == ref['bytes'],
                    'artifact grew past declared byte bound')
        require(path.stat().st_size == ref['bytes'] and hasher.hexdigest() == ref['sha256'],
                'artifact tampering/hash mismatch')
        return path

    def json(self, ref, role, **identity):
        path = self.pin(ref, role, **identity)
        return read_json(path, self.limits['max_json_bytes'])

    def npz(self, ref, role, expected):
        """Check ALL expanded array headers/sizes before any numeric allocation."""
        path = self.pin(ref, role)
        return path, inspect_npz(path, expected, self.limits['max_array_bytes'])


def _npy_header(stream, max_bytes=16384):
    require(stream.read(6) == b'\x93NUMPY', 'invalid NPY magic')
    version = stream.read(2)
    require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'), 'unsupported NPY version')
    width = 2 if version == b'\x01\x00' else 4
    raw_length = stream.read(width)
    require(len(raw_length) == width, 'truncated NPY length')
    length = int.from_bytes(raw_length, 'little')
    require(0 < length <= max_bytes, 'NPY header cap')
    raw = stream.read(length)
    require(len(raw) == length, 'truncated NPY header')
    try:
        value = ast.literal_eval(raw.decode('utf-8' if version == b'\x03\x00' else 'latin1').strip())
    except (SyntaxError, ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError('invalid bounded NPY literal') from exc
    require(type(value) is dict and set(value) == {'descr', 'fortran_order', 'shape'}
            and value['fortran_order'] is False and type(value['shape']) is tuple,
            'noncanonical/object/Fortran NPY header')
    shape = value['shape']
    require(len(shape) <= 4 and all(type(n) is int and 0 <= n <= 2**31 for n in shape),
            'NPY shape bounds')
    dtype = value['descr']
    # Scalar numeric dtype descriptors only; no object/structured/string arrays.
    dtypes = {'<f8': ('float64', 8), '=f8': ('float64', 8),
              '<f4': ('float32', 4), '=f4': ('float32', 4),
              '|b1': ('bool', 1), '|?': ('bool', 1),
              '<i8': ('int64', 8), '=i8': ('int64', 8)}
    require(type(dtype) is str and dtype in dtypes, 'unsupported/object NPY dtype')
    name, width = dtypes[dtype]
    return list(shape), name, math.prod(shape) * width, stream.tell()


def inspect_npz(path, expected, cap, *, member_hashes=None, require_finite=False):
    """Only ZIP_STORED NPZ, exact unique members, bounded expanded bytes."""
    total = 0
    headers = {}
    try:
        # Bound the central directory BEFORE ZipFile builds its member objects.
        # Per-array writers may use ZIP64 local headers; these finite archives
        # never require an unbounded/ZIP64 central directory.
        with Path(path).open('rb') as source:
            source.seek(0, 2)
            file_size = source.tell()
            source.seek(max(0, file_size - 65557))
            tail = source.read(65557)
        position = tail.rfind(b'PK\x05\x06')
        require(position >= 0 and len(tail) - position >= 22, 'missing bounded ZIP directory')
        end = struct.unpack('<4s4H2LH', tail[position:position + 22])
        require(end[1] == end[2] == 0 and 0 < end[3] == end[4] <= 128
                and end[5] <= 1024**2 and end[6] + end[5] <= file_size
                and len(tail) - position == 22 + end[7], 'ZIP directory/member-count cap')
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            require(0 < len(infos) <= 128 and len(infos) == len(expected)
                    and len({i.filename for i in infos}) == len(infos)
                    and {i.filename for i in infos} == set(expected), 'NPZ duplicate/member mismatch')
            for info in infos:
                require(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1
                        and info.file_size == info.compress_size and 0 < info.file_size <= cap + 16384,
                        'compressed/encrypted/oversized NPZ member')
                with archive.open(info) as stream:
                    shape, dtype, nbytes, offset = _npy_header(stream)
                    wanted_shape, wanted_dtype = expected[info.filename]
                    require(shape == list(wanted_shape) and dtype == wanted_dtype,
                            'NPZ shape/dtype mismatch')
                    total += nbytes
                    require(nbytes <= cap and total <= cap, 'expanded array byte cap')
                    require(info.file_size == offset + nbytes, 'NPY payload byte mismatch')
                if member_hashes is not None:
                    spec = member_hashes[info.filename]
                    require(spec['npy_bytes'] == info.file_size, 'selected NPY byte mismatch')
                    hasher = hashlib.sha256()
                    with archive.open(info) as stream:
                        hasher.update(stream.read(offset))
                        for block in iter(lambda: stream.read(1024 * 1024), b''):
                            hasher.update(block)
                            if require_finite:
                                code = '<d' if dtype == 'float64' else '<f'
                                require(dtype in ('float32', 'float64')
                                        and all(math.isfinite(item[0]) for item in struct.iter_unpack(code, block)),
                                        'nonfinite selected numeric state')
                    require(hasher.hexdigest() == spec['sha256'], 'selected tensor hash mismatch')
                headers[info.filename] = (shape, dtype)
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError) as exc:
        raise ValueError('invalid bounded NPZ archive') from exc
    return headers


def _limits(card, mode):
    require(type(card.get('limits')) is dict, 'card finite limits required')
    result = {}
    for key, default in DEFAULT_LIMITS.items():
        value = card['limits'].get(key, default if mode == 'constructed_fixture' else None)
        require(type(value) is int and 0 < value <= HARD_LIMITS[key], 'invalid finite limit: ' + key)
        result[key] = value
    return result


def _ancestry(value, kind, card, *, case=None, arm=None):
    wanted = {'schema': 'virtualst.native_' + kind + '_artifact.v001',
              'card_id': card['card_id'], 'source_digest': card['source_digest'],
              'panel_identity': card['panel']['identity']}
    if case is not None:
        wanted['case_id'] = case
    if arm is not None:
        wanted['arm_id'] = arm
    require(type(value) is dict and all(value.get(k) == v for k, v in wanted.items()),
            kind + ' manifest ancestry mismatch')


def _metadata(value, card, case):
    case_card = next(c for c in card['cases'] if c['case_id'] == case)
    require(value.get('source_key') == case_card['source_key'], 'case source mismatch')
    supports = _ids(value.get('support_ids'), 'support_ids')
    genes = _ids(value.get('gene_ids'), 'gene_ids')
    require(genes == card['panel']['gene_ids'], 'panel/order mismatch')
    for key in ('input_identity', 'geometry_identity', 'image_identity'):
        _hash(value.get(key), key)
    require(value['input_identity'] == digest(dict(card_id=card['card_id'], case=case_card,
            panel_identity=card['panel']['identity'], gene_ids=genes)), 'card input binding mismatch')
    require(len(supports) <= card['limits'].get('max_supports', 2048), 'support count cap')
    for key in ('expected_support_count', 'selection_rows'):
        require(key not in case_card or len(supports) == case_card[key], 'selection support count mismatch')
    require(value.get('order_identity') == digest([case, value['source_key'], supports, genes]),
            'support/gene order digest mismatch')
    pairs = value.get('neighbor_pairs')
    if pairs is not None:
        require(type(pairs) is list and len(pairs) <= card['limits'].get('max_neighbor_pairs', 32768),
                'neighbor graph bounds')
        require(all(type(p) is list and len(p) == 2 and all(type(i) is int for i in p)
                    and 0 <= p[0] < p[1] < len(supports) for p in pairs), 'invalid graph edge')
        require(sorted(pairs) == pairs and len(set(map(tuple, pairs))) == len(pairs),
                'neighbor graph duplicate/order mismatch')
    return {key: value[key] for key in ('source_key', 'input_identity', 'geometry_identity',
            'image_identity', 'support_ids', 'gene_ids', 'neighbor_pairs', 'order_identity')}


def _equal(actual, expected, label):
    """Exact saved result recomputation; no tolerance can change a success band."""
    require(canonical(actual) == canonical(expected), label + ' differs from saved-artifact recomputation')


def _plain_source_pin(path):
    path = Path(path)
    require(path.suffix == '.py' and path.is_file() and not path.is_symlink()
            and 0 < path.stat().st_size <= 1024**2, 'bounded plain source required')
    raw = path.read_bytes()
    return dict(path=path.resolve().relative_to(REPO).as_posix(), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def verify_run(output, *, expected_card, mode='actual'):
    """Verify a complete 5-model/20-prediction run using saved truth only.

    ``expected_card`` is an independently selected dict or JSON path; never infer
    it from output/card.json.  ``constructed_fixture`` is explicit and confined
    to FIXTURE_ROOT.  Success authenticates internal records and arithmetic, not
    actual execution history, scientific efficacy or truthfulness of a producer.
    """
    require(mode in ('actual', 'constructed_fixture'), 'explicit known verifier mode required')
    output = Path(output).absolute()
    if mode == 'constructed_fixture':
        require(output.resolve().is_relative_to(FIXTURE_ROOT.resolve())
                and output.resolve() != FIXTURE_ROOT.resolve(), 'fixture output outside owned work scope')
    card = read_json(expected_card) if isinstance(expected_card, (str, os.PathLike)) else expected_card
    require(type(card) is dict, 'independent expected card required')
    # Copy through strict JSON so no mutable custom mappings or NaN pass the gate.
    card = _json(canonical(card))
    require(card.get('schema') == 'virtualst.native_execution_card.v001'
            and card.get('mode') == ('fixture' if mode == 'constructed_fixture' else 'actual'),
            'expected card schema/mode mismatch')
    _hash(card.get('card_id'), 'expected card_id')
    card_identity = dict(card)
    card_identity.pop('card_id')
    require(card['card_id'] == digest(card_identity), 'expected card canonical digest mismatch')
    _hash(card.get('source_digest'), 'expected source_digest')
    require(type(card.get('source_pins')) is list and bool(card['source_pins'])
            and all(type(p) is dict for p in card['source_pins'])
            and len({p.get('path') for p in card['source_pins']}) == len(card['source_pins'])
            and card['source_digest'] == digest(card['source_pins']), 'expected source freeze mismatch')
    require(type(card.get('panel')) is dict, 'expected panel required')
    _hash(card['panel'].get('identity'), 'expected panel identity')
    _ids(card['panel'].get('gene_ids'), 'expected panel gene_ids')
    require(card['panel']['identity'] == digest({k: card['panel'].get(k)
            for k in ('gene_ids', 'metadata_pin')}), 'expected panel digest mismatch')
    require(type(card.get('cases')) is list
            and [c.get('case_id') for c in card['cases']] == list(FIT_CASES + SCORE_CASES),
            'expected eight ordered cases required')
    for row in card['cases']:
        require(row.get('role') == ('fit' if row['case_id'] in FIT_CASES else 'score')
                and type(row.get('source_key')) is str and bool(row['source_key']), 'expected case role/source')
    require(type(card.get('needs')) is list and not card['needs'], 'fully prepared expected card required')
    require(type(card.get('proposal')) is dict
            and [a.get('id') for a in card['proposal'].get('arms', [])] == list(ARM_IDS),
            'expected five ordered arms required')
    if mode == 'actual':
        for path in (Path(__file__), REPO / 'src/virtualst/he_st_native_scoring_v001.py'):
            actual_pin = _plain_source_pin(path)
            expected_pin = next((p for p in card['source_pins'] if p.get('path') == actual_pin['path']), None)
            require(expected_pin == actual_pin, 'verifier/scoring source differs from exact frozen card')
    store = SavedStore(output, _limits(card, mode))
    require(type(card.get('output_relative')) is str
            and (REPO / card['output_relative']).resolve() == store.output,
            'expected card/output directory mismatch')
    require('failure.json' not in store.files, 'failed/partial output cannot carry a primary result')
    result = read_json(store.path('finalresult.json'), store.limits['max_json_bytes'])
    require(type(result) is dict and result.get('schema') == 'virtualst.native_execution_result.v001'
            and result.get('status') == 'PASS', 'complete PASS result required; no partial primary')
    require(result.get('card_id') == card['card_id'] and result.get('mode') ==
            ('fixture' if mode == 'constructed_fixture' else 'actual'), 'result/card/mode mismatch')
    require(result.get('source_digest') == card['source_digest']
            and result.get('panel_identity') == card['panel']['identity'], 'result source/panel ancestry mismatch')
    require(type(result.get('cuda')) is dict and result['cuda'].get('status') == 'PASS',
            'finite CUDA-stage PASS record required')
    if mode == 'actual':
        _cuda_evidence(result['cuda'], card['limits'])
    saved_card = store.json(result.get('card'), 'card', kind='card', card_id=card['card_id'])
    _equal(saved_card, card, 'exact external expected card')
    return _verify_complete(store, card, result, mode)


def _cuda_evidence(value, limits):
    expected = dict(base_loads=2, prefix_pairs=2, late_pairs=2, backward_calls=1,
                    optimizer_updates=0, biological_RNA_reads=0)
    require(value.get('schema') == 'virtualst.native_execution_CUDA_interface.v001'
            and value.get('calls') == expected and value.get('token_shape') == [2, 197, 768]
            and value.get('CPU64_head') is True and value.get('frozen_prefix_gradient_tensors') == 0
            and value.get('old_probe_invoked') is False
            and value.get('actual_fit_mean_initialization_used') is False
            and value.get('complete_forward_features_calls') == 0
            and value.get('full_backbone_equivalent_window_pairs') == 2, 'actual NEW CUDA interface contract')
    for branch in ('local_tokens', 'mapped_context_tokens', 'late_attention', 'late_mlp', 'final_norm'):
        number = value.get('gradient_l1', {}).get(branch)
        require(type(number) in (int, float) and math.isfinite(number) and number > 0,
                'actual CUDA gradient branch missing/nonfinite/zero')
    for field, maximum in (('reload_max_absolute_error', 1e-6),
            ('elapsed_seconds', limits['first_cuda_seconds']),
            ('CUDA_peak_allocated_bytes', limits['CUDA_peak_allocated_bytes'])):
        number = value.get(field)
        require(type(number) in (int, float) and math.isfinite(number) and 0 <= number <= maximum,
                'actual CUDA measured interface bound: ' + field)


def _verify_complete(store, card, result, mode):
    cid = card['card_id']
    models, predictions = result.get('models'), result.get('predictions')
    require(type(models) is dict and set(models) == set(ARM_IDS), 'exactly five model refs required')
    require(type(predictions) is dict and set(predictions) == set(SCORE_CASES),
            'exactly four prediction cases required')
    for key in ('truths', 'case_scores'):
        require(type(result.get(key)) is dict and set(result[key]) == set(SCORE_CASES),
                'every case required in ' + key)
    seal = store.json(result.get('seal'), 'seal', kind='seal', card_id=cid)
    require(type(seal) is dict and seal.get('schema') == 'virtualst.native_execution_seal.v001'
            and seal.get('card_id') == cid and seal.get('source_digest') == card['source_digest']
            and seal.get('panel_identity') == card['panel']['identity']
            and seal.get('held_counts_opened') is False, 'pre-observation complete seal required')
    for key in ('card', 'models', 'predictions'):
        _equal(seal.get(key), result[key], 'seal/final ' + key)
    gate_refs = [models[arm] for arm in ARM_IDS]
    for case in SCORE_CASES:
        require(type(predictions[case]) is dict and set(predictions[case]) == set(ARM_IDS),
                'exactly twenty prediction refs required')
        gate_refs.extend(predictions[case][arm] for arm in ARM_IDS)
    require(seal.get('gate_identity') == digest(gate_refs), 'all-five/all-twenty gate digest mismatch')
    events = _events(store, result, card, mode)
    # Full identity/header/hash inspection completes before NumPy/scorer imports.
    model_statuses = {}
    for arm in ARM_IDS:
        model_statuses[arm] = _model(store, models[arm], card, arm, mode)
    case_metadata, data_paths, saved_scores = {}, {}, {}
    for case in SCORE_CASES:
        baseline = None
        data_paths[case] = {}
        for arm in ARM_IDS:
            ref = predictions[case][arm]
            value = store.json(ref, 'prediction:' + case + ':' + arm, kind='prediction',
                               card_id=cid, case_id=case, arm_id=arm)
            _ancestry(value, 'prediction', card, case=case, arm=arm)
            metadata = _metadata(value, card, case)
            if baseline is None:
                baseline = metadata
            _equal(metadata, baseline, 'cross-arm H-only identity')
            shape = [len(metadata['support_ids']), len(metadata['gene_ids'])]
            data = value.get('data')
            require(type(data) is dict and data.get('shape') == shape and data.get('dtype') == 'float64',
                    'prediction data shape/dtype metadata')
            path, _ = store.npz(data, 'mean:' + case + ':' + arm, {'mean.npy': (shape, 'float64')})
            data_paths[case][arm] = path
        truth = store.json(result['truths'][case], 'truth:' + case, kind='truth', card_id=cid, case_id=case)
        _ancestry(truth, 'truth', card, case=case)
        _equal(_metadata(truth, card, case), baseline, 'truth/prediction identity')
        case_card = next(c for c in card['cases'] if c['case_id'] == case)
        _equal(truth.get('source_count_ref'), case_card['counts'], 'declared original count source')
        shape = [len(baseline['support_ids']), len(baseline['gene_ids'])]
        data = truth.get('data')
        require(type(data) is dict and data.get('shape') == shape
                and data.get('dtypes') == {'Y': 'float64', 'M': 'bool'}, 'truth data shape/dtypes metadata')
        path, _ = store.npz(data, 'truth_data:' + case,
                            {'Y.npy': (shape, 'float64'), 'M.npy': (shape, 'bool')})
        data_paths[case]['truth'] = path
        case_metadata[case] = baseline
        saved_scores[case] = store.json(result['case_scores'][case], 'score:' + case,
                                       kind='score', card_id=cid, case_id=case)
    saved_aggregate = store.json(result.get('aggregate'), 'aggregate', kind='aggregate', card_id=cid)
    for row in events:
        if row['stage'] == 'MODEL_SEALED':
            require(row.get('status') == model_statuses[row['arm_id']], 'model event status mismatch')
    import numpy as np
    scoring_path = REPO / 'src/virtualst/he_st_native_scoring_v001.py'
    specification = importlib.util.spec_from_file_location('virtualst_saved_native_scoring_v001', scoring_path)
    scoring = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(scoring)
    recomputed = []
    for case in SCORE_CASES:
        metadata = case_metadata[case]
        with np.load(data_paths[case]['truth'], allow_pickle=False, max_header_size=16384) as archive:
            Y, M = archive['Y'], archive['M']
        means = {}
        for arm in ARM_IDS:
            with np.load(data_paths[case][arm], allow_pickle=False, max_header_size=16384) as archive:
                means[arm] = archive['mean']
        score = scoring.score_case(case, Y, M, means, support_ids=metadata['support_ids'],
                    gene_ids=metadata['gene_ids'], source_key=metadata['source_key'],
                    expected_arms=ARM_IDS, neighbor_pairs=metadata['neighbor_pairs'])
        _equal(score, saved_scores[case], 'complete case score ' + case)
        recomputed.append(score)
        del Y, M, means
    aggregate = scoring.aggregate_scores(recomputed, candidate_arm=CANDIDATE_ARM, primary_arm=PRIMARY_ARM,
                    expected_case_ids=SCORE_CASES, expected_arms=ARM_IDS, target_percent=30., minimum_percent=20.)
    _equal(aggregate, saved_aggregate, 'complete aggregate score')
    return dict(schema='virtualst.native_execution_verification.v001', status='PASS', mode=mode,
                evidence_kind='constructed_saved_artifact_consistency' if mode == 'constructed_fixture'
                              else 'saved_artifact_consistency',
                card_id=cid, source_digest=card['source_digest'], panel_identity=card['panel']['identity'],
                model_count=5, prediction_count=20, truth_count=4, case_score_count=4,
                event_count=len(events), output_file_count=len(store.files), output_bytes=store.total_bytes,
                artifact_hash_bytes=store.bytes_hashed, original_inputs_opened=0,
                models_constructed=0, fits=0, primary_status=aggregate['primary']['status'],
                verifier_source=_plain_source_pin(__file__), scorer_source=_plain_source_pin(scoring_path),
                limitation='Saved records establish internal consistency; unrecorded execution history is not observable.')


def _events(store, result, card, mode):
    path = store.pin(result.get('events'), 'events', kind='events', card_id=card['card_id'])
    require(path.stat().st_size <= store.limits['max_json_bytes'], 'event file byte cap')
    rows = []
    with path.open('rb') as stream:
        for index, raw in enumerate(stream):
            require(index < 10000 and len(raw) <= 65536 and raw.endswith(b'\n'), 'bounded complete JSONL events')
            row = _json(raw)
            require(type(row) is dict and type(row.get('index')) is int and row['index'] == index,
                    'contiguous event indices required')
            elapsed = row.get('elapsed_seconds')
            require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
                    and (not rows or elapsed >= rows[-1]['elapsed_seconds']), 'finite monotonic event time')
            rows.append(row)
    require(bool(rows), 'nonempty event log required')
    required = [('STARTED', None, None), ('CUDA_PASSED', None, None)]
    required.extend(('MODEL_SEALED', None, arm) for arm in ARM_IDS)
    required.extend(('PREDICTION_SEALED', case, arm) for arm in ARM_IDS for case in SCORE_CASES)
    required.append(('ALL_PREDICTIONS_SEALED', None, None))
    required.extend((stage, case, None) for case in SCORE_CASES
                    for stage in ('HELD_COUNTS_OPENED', 'TRUTH_SEALED', 'SCORED'))
    required.append(('COMPLETE', None, None))
    stages = {row[0] for row in required}
    actual = [(row.get('stage'), row.get('case_id'), row.get('arm_id')) for row in rows
              if row.get('stage') in stages]
    require(actual == required, 'five-model/twenty-prediction/once-held event barrier order')
    start, cuda = rows[0], next(row for row in rows if row['stage'] == 'CUDA_PASSED')
    require(start['stage'] == 'STARTED' and start.get('card_id') == card['card_id']
            and start.get('mode') == result['mode'], 'started event card/mode')
    _equal(cuda.get('details'), result['cuda'], 'CUDA stage details')
    require(rows[-1]['stage'] == 'COMPLETE' and rows[-1].get('status') == 'PASS', 'complete final event')
    barrier = next(i for i, row in enumerate(rows) if row['stage'] == 'ALL_PREDICTIONS_SEALED')
    require(rows[barrier].get('seal_sha256') == result['seal']['sha256'], 'barrier seal SHA mismatch')
    count_cases = []
    for i, row in enumerate(rows):
        stage = row.get('stage')
        if stage in stages:
            continue
        require(stage in ('image_loaded', 'counts_loaded', 'fitting_loaded', 'RUNTIME_INITIALIZED', 'RUNTIME_STAGE', 'FIT_STEP'),
                'unknown execution event stage')
        if stage == 'FIT_STEP':
            first_prediction = next(j for j, e in enumerate(rows) if e['stage'] == 'PREDICTION_SEALED')
            cuda_index = next(j for j, e in enumerate(rows) if e['stage'] == 'CUDA_PASSED')
            require(mode == 'actual' and cuda_index < i < first_prediction
                    and type(row.get('step')) is int and row['step'] > 0
                    and type(row.get('status')) is str
                    and type(row.get('accepted_head')) is bool and type(row.get('accepted_image')) is bool,
                    'fit-step event outside finite fitting phase')
            continue
        if stage == 'RUNTIME_INITIALIZED':
            require(mode == 'actual' and i < next(j for j, e in enumerate(rows) if e['stage'] == 'CUDA_PASSED'),
                    'runtime initialized outside admitted CUDA stage')
            continue
        if stage == 'RUNTIME_STAGE':
            require(mode == 'actual' and i < barrier and type(row.get('name')) is str, 'runtime stage outside H-only work')
            continue
        if stage == 'image_loaded':
            require(i < barrier and row.get('case_id') in FIT_CASES + SCORE_CASES,
                    'image intake after H-only barrier or unknown case')
        elif stage == 'fitting_loaded':
            require(i < barrier and row.get('case_ids') == list(FIT_CASES), 'fitting event role/order')
        else:
            case, purpose = row.get('case_id'), row.get('purpose')
            if purpose == 'fit':
                require(i < barrier and case in FIT_CASES, 'fit count intake role/order')
            else:
                require(purpose == 'score' and i > barrier and case in SCORE_CASES,
                        'held count read before all predictions or invalid role')
                open_index = next(j for j, e in enumerate(rows)
                                  if e['stage'] == 'HELD_COUNTS_OPENED' and e.get('case_id') == case)
                previous = barrier if case == SCORE_CASES[0] else next(j for j, e in enumerate(rows)
                    if e['stage'] == 'SCORED' and e.get('case_id') == SCORE_CASES[SCORE_CASES.index(case) - 1])
                require(previous < i < open_index, 'held count read outside its case intake interval')
                count_cases.append(case)
    if mode == 'actual':
        require(count_cases == list(SCORE_CASES), 'actual once-only saved held-read events required')
    elif count_cases:
        require(count_cases == list(SCORE_CASES), 'constructed held-read events duplicated/dropped')
    costs = result.get('costs')
    require(type(costs) is dict and type(costs.get('counts')) is dict
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in costs['counts'].values()),
            'finite nonnegative cost counts/durations')
    require(type(costs.get('elapsed_seconds')) in (int, float)
            and math.isfinite(costs['elapsed_seconds']) and costs['elapsed_seconds'] >= rows[-1]['elapsed_seconds'],
            'finite complete cost elapsed time')
    _equal(costs.get('events'), [{k: v for k, v in row.items() if k != 'index'} for row in rows],
           'cost ledger/JSONL events')
    return rows


def _model(store, ref, card, arm, mode):
    value = store.json(ref, 'model:' + arm, kind='model', card_id=card['card_id'], arm_id=arm)
    _ancestry(value, 'model', card, arm=arm)
    require(value.get('fitting_case_ids') == list(FIT_CASES) and value.get('status') in VALID_STATES
            and value.get('state_valid') is True, 'complete valid accepted fit state required')
    require(value.get('optimization_limited') is (value['status'] not in ('PASS', 'CONVERGED')),
            'fit optimization-limited tag mismatch')
    files = value.get('artifact_files')
    require(type(files) is list and bool(files) and all(type(p) is dict for p in files)
            and len({p.get('path') for p in files}) == len(files), 'unique nonempty model file pins required')
    paths = {store.pin(pin, 'model_file:' + arm + ':' + str(pin.get('path'))).name: pin for pin in files}
    require(len(paths) == len(files), 'duplicate model leaf name')
    if mode == 'constructed_fixture' and set(paths) == {'literal_state.json'}:
        stub = store.json(paths['literal_state.json'], 'model_file:' + arm + ':' + paths['literal_state.json']['path'])
        require(stub.get('schema') == 'virtualst.native_execution_stub_model.v001'
                and stub.get('kind') == 'handwritten_constructed_state' and stub.get('card_id') == card['card_id']
                and stub.get('arm_id') == arm and stub.get('optimizer_updates') == 0
                and stub.get('values') == [0.25, 0.5, 1.0], 'explicit literal constructed model required')
        return value['status']
    require(set(paths) == {'metadata.json', 'state.npz'}, 'actual models require only selected H-only metadata/state')
    require(PurePosixPath(paths['metadata.json']['path']).parent == PurePosixPath(paths['state.npz']['path']).parent,
            'H-only metadata/state directory mismatch')
    metadata = store.json(paths['metadata.json'], 'model_file:' + arm + ':' + paths['metadata.json']['path'])
    _selected_model(store, card, arm, metadata, paths['state.npz'], mode=mode)
    return value['status']


def _selected_model(store, card, arm_id, metadata, archive_ref, *, mode='actual'):
    _clean_h_only(metadata)
    keys = {'schema', 'architecture', 'base_reference', 'transform', 'source_identity', 'frozen_base_sha256',
            'backbone_identity', 'gene_panel_sha256', 'fit_ancestry', 'deployment_inputs', 'archive'}
    require(type(metadata) is dict and set(metadata) == keys
            and metadata['schema'] == 'virtualst.native_learner.h_only.v001', 'selected H-only model schema')
    architecture = metadata['architecture']
    akeys = {'schema', 'arm', 'gene_ids', 'K', 'seed', 'feature_width', 'head_dtype', 'head_device', 'encoder'}
    require(type(architecture) is dict and set(architecture) == akeys
            and architecture['schema'] == 'virtualst.native_learner.model.v001'
            and architecture['head_dtype'] == 'float64' and architecture['head_device'] == 'cpu'
            and architecture['gene_ids'] == card['panel']['gene_ids'], 'CPU64 head/common panel contract')
    proposal = next(a for a in card['proposal']['arms'] if a['id'] == arm_id)
    model_config = card['proposal'].get('model_proposal', {})
    encoder = architecture['encoder']
    require(type(encoder) is dict and architecture['arm'] == proposal['arm']
            and encoder.get('adapt_late') == proposal['adapt_late']
            and encoder.get('token_retention') == proposal['token_retention'], 'selected model arm mismatch')
    require(type(model_config.get('K')) is int and type(model_config.get('hidden')) is int
            and type(model_config.get('seed')) is int
            and architecture['K'] == model_config['K'] and architecture['seed'] == model_config['seed']
            and architecture['feature_width'] == model_config['hidden'] + 1
            and encoder.get('hidden') == model_config['hidden'] and encoder.get('seed') == model_config['seed'],
            'selected architecture differs from prospective model configuration')
    if mode == 'actual':
        require(type(metadata['backbone_identity']) is dict
                and metadata['backbone_identity'].get('constructed_fake') is False
                and encoder.get('execution_kind') == 'cuda_image_path'
                and type(encoder.get('image_device')) is str and encoder['image_device'].startswith('cuda'),
                'actual selected model requires real CUDA image ancestry')
    require(type(metadata['base_reference']) is dict and metadata['base_reference']
            and encoder.get('base_reference') == metadata['base_reference']
            and encoder.get('transform') == metadata['transform'], 'saved base/transform ancestry mismatch')
    if mode == 'actual':
        _actual_base_transform(metadata, card)
    _hash(metadata['frozen_base_sha256'], 'selected frozen base')
    require(metadata['deployment_inputs'] == ['RGB_uint8', 'NEW_ImageBagGeometry']
            and metadata['gene_panel_sha256'] == digest(architecture['gene_ids']), 'H-only deployment/panel inputs')
    ancestry = metadata['fit_ancestry']
    require(type(ancestry) is dict and ancestry.get('config_sha256') == card['card_id']
            and ancestry.get('fit_id') == arm_id and ancestry.get('run_id') == card['card_id']
            and ancestry.get('method_id') == 'native_execution_v001'
            and ancestry.get('evidence_kind') == 'adaptive_engineering'
            and ancestry.get('source_ids') == [c['source_key'] for c in card['cases'] if c['case_id'] in FIT_CASES]
            and ancestry.get('seed') == card['proposal'].get('model_proposal', {}).get('seed'),
            'selected fitted state config ancestry')
    identity = metadata['source_identity']
    require(type(identity) is dict and identity.get('protocol') == 'global_native_selected_image_cpu64_head_v001'
            and type(identity.get('sha256_by_module')) is dict
            and set(identity['sha256_by_module']) == SELECTED_SOURCE_MODULES,
            'selected source identity required')
    source_pins = {pin['path']: pin['sha256'] for pin in card['source_pins']}
    for module, sha in identity['sha256_by_module'].items():
        _hash(sha, 'selected source module')
        source_path = 'src/' + module.replace('.', '/') + '.py'
        require(source_path in source_pins and source_pins[source_path] == sha,
                'selected source module differs from frozen card')
    for key, low, high in (('K', 1, 4096), ('feature_width', 2, 4097), ('seed', 0, 2**63 - 1)):
        require(type(architecture[key]) is int and low <= architecture[key] <= high,
                'selected architecture bounds')
    spec = metadata['archive']
    require(type(spec) is dict and set(spec) == {'file', 'bytes', 'sha256', 'tensors'}
            and spec['file'] == 'state.npz' and spec['bytes'] == archive_ref['bytes']
            and spec['sha256'] == archive_ref['sha256'] and type(spec['tensors']) is list
            and 1 <= len(spec['tensors']) <= 128, 'selected numeric archive spec')
    expected, hashes, names = {}, {}, {}
    for index, entry in enumerate(spec['tensors']):
        require(type(entry) is dict and set(entry) == {'name', 'member', 'shape', 'dtype', 'npy_bytes', 'sha256'}
                and type(entry['name']) is str and TENSOR_NAME.fullmatch(entry['name'])
                and entry['name'] not in names and entry['member'] == f'tensor_{index:03d}.npy'
                and type(entry['shape']) is list and 1 <= len(entry['shape']) <= 4
                and all(type(n) is int and 1 <= n <= 16384 for n in entry['shape'])
                and type(entry['npy_bytes']) is int and entry['npy_bytes'] > 0,
                'selected tensor namespace/shape specification')
        name = entry['name']
        heads = ('head.alpha', 'head.W', 'head.eta') if architecture['arm'] == 'profile' else ('head.D',)
        require(name in heads or name.startswith(('encoder.backbone.blocks.11.',
                'encoder.backbone.norm.', 'encoder.fusion.')), 'unselected/full-base/optimizer numeric state')
        require(entry['dtype'] == ('float64' if name.startswith('head.') else 'float32'),
                'selected tensor precision mismatch')
        _hash(entry['sha256'], 'selected member')
        expected[entry['member']] = (entry['shape'], entry['dtype'])
        hashes[entry['member']] = entry
        names[name] = entry['shape']
    d, K, G = architecture['feature_width'], architecture['K'], len(architecture['gene_ids'])
    heads = {'head.alpha': [d], 'head.W': [d, K], 'head.eta': [K, G]} if architecture['arm'] == 'profile' else {'head.D': [d, G]}
    require(all(names.get(name) == shape for name, shape in heads.items()), 'selected terminal head missing/shape')
    require(all(any(name.startswith(prefix) for name in names) for prefix in
            ('encoder.backbone.blocks.11.', 'encoder.backbone.norm.', 'encoder.fusion.')),
            'selected late/norm/fusion state missing')
    path = store.path(archive_ref['path'])
    inspect_npz(path, expected, store.limits['max_array_bytes'], member_hashes=hashes, require_finite=True)


def _actual_base_transform(metadata, card):
    resources = card.get('resource_refs')
    require(type(resources) is list and len(resources) == 2
            and {p.get('kind') for p in resources} == {'weight', 'license'}, 'frozen weight/license declarations required')
    weight = next(p for p in resources if p['kind'] == 'weight')
    license_pin = next(p for p in resources if p['kind'] == 'license')
    runtime = card.get('runtime_expected', {})
    vision_path = str(runtime.get('runtime_path')) + '/timm/models/vision_transformer.py'
    vision = next((p for p in card['source_pins'] if p.get('path') == vision_path), None)
    require(vision is not None, 'frozen image implementation source required')
    expected_base = dict(schema='virtualst.he_st_tokens.base_reference.v001',
        weight_path=weight['path'], weight_sha256=weight['sha256'], weight_bytes=weight['bytes'],
        license_path=license_pin['path'], license_sha256=license_pin['sha256'],
        runtime_path=runtime['runtime_path'], timm_version=runtime['timm'],
        vision_transformer_sha256=vision['sha256'], constructor=runtime['constructor'])
    _equal(metadata['base_reference'], expected_base, 'frozen declared base reference')
    # Literal metadata contract of accepted render.transform_metadata, without
    # importing its Torch-dependent implementation or sampling any image.
    expected_transform = {
        'schema': 'virtualst.native_learner.transform.v001', 'backend': 'torch.nn.functional.grid_sample',
        'backend_version': runtime['torch'], 'device': 'cpu', 'dtype': 'float32', 'output_hw': [224, 224],
        'source_pixel_centers': '(x+0.5,y+0.5)',
        'output_centers': 'box_min+(index+0.5)*(box_max-box_min)/224',
        'coordinate_rule': 'grid=(2*x/image_width-1,2*y/image_height-1)',
        'interpolation': 'bilinear', 'align_corners': False, 'outside_rgb': [255, 255, 255],
        'white_padding_rule': 'sample(rgb/255-1,zeros)+1 BEFORE normalization',
        'normalization': '(uint8/255-0.5)/0.5',
        'box_rule': 'nominal local and context boxes; no crop-then-resize', 'view_order': ['local', 'context'],
        'roi_rule': 'clipped bounding union of source bilinear taps for both nominal-box sample-center grids',
        'roi_coordinate_rule': 'subtract integer ROI origin before align_corners=False grid normalization'}
    _equal(metadata['transform'], expected_transform, 'source-frozen deployment transform')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-card', required=True)
    parser.add_argument('--mode', choices=('actual', 'constructed_fixture'), default='actual')
    args = parser.parse_args(argv)
    try:
        report = verify_run(args.output, expected_card=args.expected_card, mode=args.mode)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        print(json.dumps({'status': 'FAIL', 'error_type': type(exc).__name__, 'detail': str(exc)},
                         sort_keys=True, allow_nan=False))
        return 1
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
