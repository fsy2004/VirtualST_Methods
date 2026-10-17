"""Prospective one-shot token probe card.  Standard library only; no model import."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

CARD_PATH = 'knowledge/method_construction_20261016/he_st_tokens_v001/probe_card_v001.json'
OUTPUT_PATH = 'work/method_construction_20261016/he_st_tokens_v001/probe01'
CONTROLLER_PATH = 'work/method_construction_20261016/he_st_tokens_v001/controller_v012/run_probe.py'
PREFLIGHT_PATH = 'knowledge/method_construction_20261016/he_st_tokens_v001/preflight_v001.json'
INPUT_DIRECTORY = 'work/method_construction_20261016/he_st_tokens_v001/inputs_v001'
PYTHON_EXECUTABLE = 'C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe'
CAPS = {'outer_wall_seconds': 180, 'cpu_rss_bytes': 3 * 1024**3,
        'cuda_peak_allocated_bytes': 3 * 1024**3, 'persisted_bytes': 128 * 1024**2}
CONFIG = {'seed': 20261017, 'device': 'cuda:0', 'backbone_dtype': 'float32',
          'native_device': 'cpu', 'native_dtype': 'float64', 'batch_size': 2,
          'max_base_loads': 2, 'max_model_initializations': 2,
          'max_full_backbone_forwards': 4, 'planned_full_backbone_forwards': 3,
          'planned_forward_order': ['adapter_graph', 'legacy_CLS', 'fresh_H_only_reload'],
          'native_backwards': 1, 'optimizer_updates': 0, 'optimizer_constructions': 0,
          'cpu_threads': 1, 'cpu_interop_threads': 1, 'kappa': 2.0, 'beta': 0.0,
          'lambda_R': 0.0, 'reload_tolerance': 1e-6, 'legacy_CLS_tolerance': 1e-6,
          'deterministic_algorithms': True, 'eval_mode': True, 'tf32': False,
          'flash_sdp': False, 'memory_efficient_sdp': False, 'cudnn_sdp': False, 'math_sdp': True,
          'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'automatic_fallback': False,
          'retry': False, 'cap_extension': False, 'actual_biological_payload': False}
RUNTIME = {'python': '3.12.5', 'torch': '2.6.0+cu124', 'timm': '1.0.30',
           'python_executable': PYTHON_EXECUTABLE}
BASE_FILES = [
    {'path': 'data/encoders/kaiko-vitb16/0.0.1/vitb16.pth', 'bytes': 343240902,
     'sha256': 'a7fce9a8bd97f4ab005facde9059489461ae085f91f2ece102f71a6d602a3c78'},
    {'path': 'data/encoders/kaiko-vitb16/0.0.1/LICENSE.original.txt', 'bytes': 17818,
     'sha256': '58d29a8cbffdf401be211864482425bcb5023eeeecf20e0218d883fdd9bd83d2'},
    {'path': 'data/runtime/b13_pkgs/timm/models/vision_transformer.py', 'bytes': 218502,
     'sha256': '88891e4af894a7797b2d625db1be93c85c9843110d8491fd6aba927320b06df7'}]
NATIVE_FILES = [
    {'path': 'src/virtualst/he_st_measure_v001/__init__.py', 'bytes': 74,
     'sha256': 'd32e09667ce9ccd3d4ce0ed08c3efbfd82fb3be0eb48b37d06f4610b159a8abb'},
    {'path': 'src/virtualst/he_st_measure_v001/contract.py', 'bytes': 5570,
     'sha256': 'a7b7ebb8c0eb1c00e5380ed86ffc6204effc171ed9281063ff849f31fbf4f9d2'},
    {'path': 'src/virtualst/he_st_measure_v001/operator.py', 'bytes': 6806,
     'sha256': '197b2cf16b2321c224d08ec452c9c03dc8d922eb432e5e2d06533edc7bd14f47'},
    {'path': 'src/virtualst/he_st_measure_v001/score.py', 'bytes': 4098,
     'sha256': 'e0a2f7c56b925039b625c23914980149d133da7422cb8b1ec90a2e0a8deaab85'}]
INPUT_ARCHIVE_SHA256 = 'b33659d4eff7ba3faf7a2f05c0a75d3f3c75f2701f64842e513cfe079403c119'
INPUT_IDENTITY = {
    'directory': INPUT_DIRECTORY, 'archive_sha256': INPUT_ARCHIVE_SHA256,
    'canvas_sha256': '0d0846cf6f632215f6063c4202c1a0f7156ede498f80ab9a9f8e777d871bd150',
    'count_free_image_identity': '1da4de10d63253bc775a77e240ed4b90423e021db53b3317a831c3fb40bbf3c0',
    'native_record_identity': '1712cd0f62105001f54ed66fd73bbcf11a3c5c3ac3f3a9d4937e1d4d176ddbc6',
    'canvas_shape': [448, 448, 3], 'gene_ids': ['g1', 'g2', 'g3'],
    'input_id': 'fixed_synthetic448_rgb_no_biological_image',
    'truth_input_id': 'handwritten_probe_integer_targets',
    'source_group': 'synthetic_token_probe', 'section_id': 'synthetic448_section',
    'evidence_kind': 'constructed_integer', 'actual_biological_payload': False}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _read_json(path):
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError('Card/reference JSON allocation cap exceeded')
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_no_duplicates,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _file(root, value, *, existing=True):
    path = Path(value)
    candidate = path if path.is_absolute() else root / path
    try:
        lexical_parts = candidate.relative_to(root).parts
    except ValueError as exc:
        raise ValueError('Pinned path escapes the sole repository') from exc
    if '..' in lexical_parts:
        raise ValueError('Parent traversal is prohibited in a pinned path')
    current = root
    for part in lexical_parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlinked dependency is prohibited')
    resolved = candidate.resolve(strict=existing)
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError('Pinned path escapes the sole repository')
    if existing and not resolved.is_file():
        raise ValueError('Pinned dependency must be a regular file')
    return resolved


def _pin(root, value, events):
    path = _file(root, value)
    started = time.perf_counter()
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    after = path.stat()
    if (before.st_size != size or after.st_size != size
            or before.st_mtime_ns != after.st_mtime_ns):
        raise ValueError('Dependency changed while hashing')
    row = {'path': path.relative_to(root).as_posix(), 'bytes': size, 'sha256': digest.hexdigest()}
    events.append({**row, 'hash_seconds': time.perf_counter() - started})
    return row


def _check_pin(root, expected, events):
    if set(expected) != {'path', 'bytes', 'sha256'} or type(expected['bytes']) is not int:
        raise ValueError('Invalid pin schema')
    actual = _pin(root, expected['path'], events)
    if actual != expected:
        raise ValueError('Pinned dependency changed: ' + str(expected['path']))


def _required_sources(root):
    paths = {'src/virtualst/__init__.py', CONTROLLER_PATH}
    paths.update(row['path'] for row in NATIVE_FILES)
    for prefix in ('src/virtualst/he_st_tokens_v001', 'tests/he_st_tokens_v001'):
        paths.update(p.relative_to(root).as_posix() for p in (root / prefix).rglob('*.py'))
    if not (root / 'src/virtualst/he_st_tokens_v001/card.py').is_file():
        raise ValueError('Card source is absent')
    return paths


def _preflight(root):
    record = _read_json(_file(root, PREFLIGHT_PATH))
    if any(record.get(key) != value for key, value in RUNTIME.items() if key != 'python_executable'):
        raise ValueError('Preflight package versions differ from the fixed runtime')
    if Path(record.get('python_executable', '')).as_posix().lower() != Path(PYTHON_EXECUTABLE).as_posix().lower():
        raise ValueError('Preflight Python executable differs from explicit Python312')
    if (record.get('cuda_available') is not True or record.get('selected_device') != 'cuda:0'
            or record.get('status') != 'CUDA_RUNTIME_AVAILABLE_NO_MODEL_CONNECTIVITY_CLAIM'
            or record.get('cuda_device_count', 0) < 1):
        raise ValueError('Preflight did not select the available CUDA0; no fallback')
    for key in ('model_constructions', 'base_tensor_loads', 'full_backbone_forwards',
                'native_backwards', 'optimizer_updates'):
        if type(record.get(key)) is not int or record[key] != 0:
            raise ValueError('Preflight already performed heavyweight work')
    pins = [{key: row[key] for key in ('path', 'bytes', 'sha256')}
            for row in record.get('local_asset_hashes', [])]
    if pins != BASE_FILES:
        raise ValueError('Preflight asset identities differ from the frozen base')
    return record


def _input_metadata(root):
    metadata = _read_json(_file(root, INPUT_DIRECTORY + '/synthetic_inputs.json'))
    for key in ('seed', 'kappa', 'beta', 'lambda_R'):
        if metadata.get(key) != CONFIG[key]:
            raise ValueError('Fixed synthetic configuration changed: ' + key)
    for key in ('input_id', 'truth_input_id', 'gene_ids', 'source_group', 'section_id',
                'evidence_kind', 'actual_biological_payload'):
        if metadata.get(key) != INPUT_IDENTITY[key]:
            raise ValueError('Synthetic input identity changed: ' + key)
    if (metadata.get('archive_sha256') != INPUT_ARCHIVE_SHA256
            or metadata.get('generated_random_draws') != 0
            or metadata.get('schema') != 'he_st_tokens.synthetic_probe_inputs.v001'
            or metadata.get('arrays', {}).get('canvas') != {
                'shape': [448, 448, 3], 'dtype': '|u1', 'sha256': INPUT_IDENTITY['canvas_sha256']}):
        raise ValueError('Synthetic archive/canvas identity changed')
    return metadata


def _fixed_fields():
    fields = {'schema': 'virtualst.he_st_tokens.probe_card.v001', 'status': 'FROZEN_PROSPECTIVE',
            'probe_id': 'probe01', 'output_path': OUTPUT_PATH, 'seed': 20261017,
            'caps': CAPS, 'config': CONFIG, 'runtime': RUNTIME,
            'base_reference': {'files': BASE_FILES, 'constructor': {
                'model_name': 'vit_base_patch16_224', 'num_classes': 0,
                'dynamic_img_size': True, 'pretrained': False}},
            'native_dependencies': NATIVE_FILES, 'input_identity': INPUT_IDENTITY,
            'all_writers_stopped': True,
            'evidence_kind': 'constructed_input_actual_weight_connectivity_only'}
    # A caller mutating the returned record must never mutate module policy.
    return json.loads(_canonical(fields))


def freeze_card(root, card_path, source_paths, all_writers_stopped, input_pins=None):
    """Exclusively freeze exact sources/inputs/assets without importing model code.

    ``source_paths`` must include the complete current token source/test tree,
    controller and frozen native API. ``input_pins`` may add paths or exact pin
    dictionaries; the existing input archive and its metadata are always included.
    """
    started = time.perf_counter()
    root = Path(root).resolve(strict=True)
    destination = _file(root, card_path, existing=False)
    if destination != root / CARD_PATH:
        raise ValueError('Only the sole prospective card path is permitted')
    if all_writers_stopped is not True:
        raise ValueError('All source/test/controller writers must be explicitly stopped')
    if destination.exists() or (root / OUTPUT_PATH).exists():
        raise FileExistsError('Card/probe01 already exists; no retry or refreeze')
    if isinstance(source_paths, (str, bytes)):
        raise TypeError('source_paths must be a collection')
    sources = {_file(root, value).relative_to(root).as_posix() for value in source_paths}
    if not _required_sources(root).issubset(sources):
        raise ValueError('Source closure omits required production/test/controller dependencies')
    events = []
    preflight = _preflight(root)
    metadata = _input_metadata(root)
    for expected in BASE_FILES + NATIVE_FILES:
        _check_pin(root, expected, events)
    sources_pinned = [_pin(root, path, events) for path in sorted(sources)]
    inputs = {INPUT_DIRECTORY + '/synthetic_inputs.npz', INPUT_DIRECTORY + '/synthetic_inputs.json'}
    provided = [] if input_pins is None else input_pins
    if isinstance(provided, (str, bytes, dict)):
        raise TypeError('input_pins must be a collection of paths or pin dictionaries')
    for item in provided:
        if isinstance(item, dict):
            _check_pin(root, item, events)
            inputs.add(item['path'])
        else:
            inputs.add(_file(root, item).relative_to(root).as_posix())
    inputs_pinned = [_pin(root, path, events) for path in sorted(inputs)]
    archive = next(row for row in inputs_pinned if row['path'].endswith('/synthetic_inputs.npz'))
    if archive['sha256'] != INPUT_ARCHIVE_SHA256:
        raise ValueError('The original fixed synthetic archive changed; do not regenerate')
    preflight_pin = _pin(root, PREFLIGHT_PATH, events)
    record = {**_fixed_fields(), 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_pins': sources_pinned, 'input_pins': inputs_pinned,
              'input_metadata': metadata, 'preflight': {'pin': preflight_pin, 'record': preflight},
              'freeze_costs': {'wall_seconds_before_write': time.perf_counter() - started,
                               'hash_calls': len(events), 'hash_events': events,
                               'actual_model_constructions': 0, 'base_tensor_loads': 0,
                               'full_backbone_forwards': 0, 'native_backwards': 0,
                               'optimizer_updates': 0}}
    record['content_sha256'] = _digest(record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return record


def load_card(root, path, verify_pins=True):
    """Validate the immutable configuration and, by default, every file identity.

    The returned ``_validation_costs`` is transient and never written to the card.
    Passing ``verify_pins=False`` skips file hashes, never fixed-config validation.
    """
    started = time.perf_counter()
    root = Path(root).resolve(strict=True)
    path = _file(root, path)
    if path != root / CARD_PATH:
        raise ValueError('Only the sole prospective card path is permitted')
    record = _read_json(path)
    digest = record.get('content_sha256')
    content = {key: value for key, value in record.items() if key != 'content_sha256'}
    if digest != _digest(content):
        raise ValueError('Frozen card content digest changed')
    for key, value in _fixed_fields().items():
        if _canonical(record.get(key)) != _canonical(value):
            raise ValueError('Fixed prospective card field changed: ' + key)
    expected_keys = set(_fixed_fields()) | {'created_utc', 'source_pins', 'input_pins',
        'input_metadata', 'preflight', 'freeze_costs', 'content_sha256'}
    if set(record) != expected_keys:
        raise ValueError('Frozen card schema changed')
    source_paths = [row['path'] for row in record['source_pins']]
    if len(source_paths) != len(set(source_paths)) or not _required_sources(root).issubset(source_paths):
        raise ValueError('Card source closure is incomplete or duplicated')
    input_paths = [row['path'] for row in record['input_pins']]
    if (len(input_paths) != len(set(input_paths)) or not {
            INPUT_DIRECTORY + '/synthetic_inputs.npz', INPUT_DIRECTORY + '/synthetic_inputs.json'
            }.issubset(input_paths)):
        raise ValueError('Card fixed input pins are missing or duplicated')
    events = []
    if verify_pins:
        for row in (BASE_FILES + NATIVE_FILES + record['source_pins']
                    + record['input_pins'] + [record['preflight']['pin']]):
            _check_pin(root, row, events)
        if _canonical(_preflight(root)) != _canonical(record['preflight']['record']):
            raise ValueError('Preflight reference changed')
        if _canonical(_input_metadata(root)) != _canonical(record['input_metadata']):
            raise ValueError('Input metadata changed')
    record['_validation_costs'] = {'wall_seconds': time.perf_counter() - started,
                                   'hash_calls': len(events), 'hash_events': events}
    return record
