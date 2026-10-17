"""Metadata-only preparation and strict, standard-library execution admission.

Preparation never opens a payload. Payload hashes below are declarations copied
from metadata, not evidence that this module inspected image/RNA/weight bytes.
There is deliberately no function which writes an actual release.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import secrets
import socket
import sys

from .contracts import ARM_IDS, CASES, FIT_CASES, SCORE_CASES, ExecutionError, digest, json_write

SCHEMA = 'virtualst.native_execution_card.v001'
RELEASE_SCHEMA = 'virtualst.native_execution_release.v001'
STAGES = frozenset(('cuda_interface', 'fit_predict_score'))
WORK_SCOPE = 'work/method_construction_20261016/he_st_native_execution_v001'
FIXTURE_SCOPES = (WORK_SCOPE, 'work/research_hub_20261016/native_execution_verifier_v001')
CARD_SCOPE = 'knowledge/method_construction_20261016/he_st_native_execution_v001'
TOKEN_PREFLIGHT = 'knowledge/method_construction_20261016/he_st_tokens_v001/preflight_v001.json'
RUNTIME_EXPECTED = {'python': '3.12.5', 'torch': '2.6.0+cu124', 'timm': '1.0.30',
                    'runtime_path': 'data/runtime/b13_pkgs',
                    'constructor': {'model_name': 'vit_base_patch16_224', 'num_classes': 0,
                                    'dynamic_img_size': True, 'pretrained': False}}
ORIENTATION_POLICY = 'raw RGB; no autorotate; unknown metadata allowed only authorized runtime header requiring absent/1 BEFORE decode'
SHA = re.compile(r'[0-9a-f]{64}\Z')
DEFAULT_METADATA = {
    'geometry': 'manifests/m1_her2st_geometry_v001.json',
    'count_contract': 'knowledge/native_count_contract_20261014.json',
    'headers': 'manifests/her2st_cohort_inputs_20260930_v001.json',
    'b1_header': 'experiments/B03_G0_B1/contract_result.json',
    'panel': 'work/count_development_20261014/run01/panel_before_counts.json',
    'protocol': 'protocols/HE_ST_NATIVE_ENGINEERING_20261017_v001.md',
}
DEFAULT_LIMITS = {
    'max_selection_bytes': 4 * 2**20, 'max_image_compressed_bytes': 64 * 2**20,
    'max_image_pixels': 100_000_000, 'max_image_array_bytes': 300_000_000,
    'max_count_compressed_bytes': 16 * 2**20, 'max_count_decompressed_bytes': 128 * 2**20,
    'max_count_array_bytes': 64 * 2**20, 'max_supports': 2048,
    'max_neighbor_pairs': 32768, 'max_fitting_bytes': 2 * 2**30,
    'max_output_bytes': 4 * 2**30, 'max_artifact_bytes': 512 * 2**20,
    'max_array_bytes': 512 * 2**20, 'max_json_bytes': 8 * 2**20,
    'max_adapter_working_bytes': 3 * 2**30,
    'total_wall_seconds': 14400, 'process_RSS_bytes': 12 * 2**30,
    'CUDA_peak_allocated_bytes': 3 * 2**30, 'fit_wall_seconds_per_arm': 1800,
    'prediction_seconds': 180, 'first_cuda_seconds': 180, 'max_base_loads': 12,
    'first_cuda_base_loads': 2, 'first_cuda_prefix_pairs': 2,
    'first_cuda_late_pairs': 2, 'first_cuda_backward_calls': 1,
    'first_cuda_optimizer_updates': 0, 'first_cuda_biological_RNA_reads': 0,
}
_ISSUER = object()


def _fail(status, detail):
    raise ExecutionError(status, detail)


def _root(value):
    path = Path(value).absolute()
    if path.is_symlink():
        _fail('UNSAFE_PATH', 'Repository root is a symlink')
    return path.resolve()


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        _fail('UNSAFE_PATH', 'A portable relative POSIX path is required')
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or any(p in ('..', '.') for p in value.split('/')):
        _fail('UNSAFE_PATH', 'Absolute paths and traversal are forbidden')
    if ':' in value or str(posix) != value:
        _fail('UNSAFE_PATH', 'Noncanonical path reference')
    return value


def _path(root, relative):
    relative = _relative(relative)
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, 'is_junction') and current.is_junction()):
            _fail('UNSAFE_PATH', 'Symlink/junction references are forbidden')
    if not current.resolve().is_relative_to(root):
        _fail('UNSAFE_PATH', 'Reference escapes repository')
    return current


def _ref(root, value):
    """Convert an existing authoritative absolute metadata path into a reference."""
    candidate = Path(value)
    if candidate.is_absolute():
        try:
            value = candidate.relative_to(root).as_posix()
        except ValueError:
            _fail('UNSAFE_PATH', 'Metadata reference escapes repository')
    else:
        value = str(value).replace('\\', '/')
    _path(root, value)
    return value


def _within(value, prefix):
    return PurePosixPath(value).is_relative_to(PurePosixPath(prefix))


def _fixture_scope(reference):
    _relative(reference)
    if not any(reference != prefix and _within(reference, prefix) for prefix in FIXTURE_SCOPES):
        _fail('FIXTURE_SCOPE', 'Use one dedicated registered NEW fixture directory')


def _json(path, cap=8 * 2**20):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail('INVALID_JSON', 'Duplicate JSON key')
            result[key] = value
        return result
    if path.stat().st_size > cap:
        _fail('JSON_LIMIT', str(path))
    try:
        raw = path.read_bytes()
        if len(raw) > cap:
            _fail('JSON_LIMIT', str(path))
        return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=pairs,
                          parse_constant=lambda x: _fail('INVALID_JSON', x))
    except (ValueError, UnicodeError) as exc:
        _fail('INVALID_JSON', str(exc))


def _pin(root, reference):
    path = _path(root, reference)
    hasher = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
            size += len(chunk)
    return {'path': reference, 'bytes': size, 'sha256': hasher.hexdigest()}


def _valid_pin(pin, *, missing=False):
    if not isinstance(pin, dict):
        _fail('INVALID_PIN', 'Pin must be an object')
    if missing and pin.get('path') is None:
        return
    _relative(pin.get('path'))
    if missing and (pin.get('bytes') is None or pin.get('sha256') is None):
        return
    if (isinstance(pin.get('bytes'), bool) or not isinstance(pin.get('bytes'), int)
            or pin['bytes'] < 0 or not isinstance(pin.get('sha256'), str)
            or SHA.fullmatch(pin['sha256']) is None):
        _fail('INVALID_PIN', 'Exact bytes and lowercase SHA256 required')


def _limits(proposal, overrides):
    result = dict(DEFAULT_LIMITS)
    prospective = proposal.get('finite_budget_proposal', {})
    for name in ('process_RSS_bytes', 'CUDA_peak_allocated_bytes', 'fit_wall_seconds_per_arm'):
        if name in prospective:
            result[name] = prospective[name]
    if 'total_wall_seconds_upper_proposal' in prospective:
        result['total_wall_seconds'] = prospective['total_wall_seconds_upper_proposal']
    if overrides:
        result.update(overrides)
    for name, value in result.items():
        if name == 'geometry_limits':
            if not isinstance(value, dict):
                _fail('INVALID_LIMIT', name)
            for number in value.values():
                if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number) or number <= 0:
                    _fail('INVALID_LIMIT', name)
            continue
        allow_zero = name in ('first_cuda_optimizer_updates', 'first_cuda_biological_RNA_reads')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < (0 if allow_zero else 1):
            _fail('INVALID_LIMIT', name)
        if not name.endswith('seconds') and not isinstance(value, int):
            _fail('INVALID_LIMIT', 'Integer count/byte bound required: ' + name)
    exact = {k: DEFAULT_LIMITS[k] for k in DEFAULT_LIMITS if k.startswith('first_cuda_') and k != 'first_cuda_seconds'}
    if any(result[k] != v for k, v in exact.items()):
        _fail('INVALID_LIMIT', 'First-CUDA call contract is exact')
    return result


def _proposal(proposal):
    roles = proposal.get('data_roles', {})
    if roles.get('fitting') != list(FIT_CASES) or roles.get('adaptive_scoring') != list(SCORE_CASES):
        _fail('ROLE_MISMATCH', 'A-D fit and E-H score are fixed')
    if [a.get('id') for a in proposal.get('arms', [])] != list(ARM_IDS):
        _fail('ARM_MISMATCH', 'All five proposal arm IDs and order are fixed')
    primary = proposal.get('primary', {})
    if (primary.get('target_percent') != 30 or primary.get('minimum_useful_percent_strictly_greater_than') != 20
            or primary.get('hard_case_win_requirement') is not None
            or primary.get('strongest_internal_primary_veto') is not False):
        _fail('PRIMARY_MISMATCH', 'Mean30/strictly>20 criterion and no case gate are fixed')
    for arm, family, adapted, retention in zip(proposal['arms'], ('mil', 'mil', 'mil', 'profile', 'profile'),
                                              (False, False, True, True, True), ('cls_broadcast', 'patch', 'patch', 'patch', 'patch')):
        if arm.get('arm') != family or arm.get('adapt_late') is not adapted or arm.get('token_retention') != retention:
            _fail('ARM_MISMATCH', 'Proposal family/retention/adaptation roles changed')


def _source_reference(reference):
    runtime_metadata = reference in {
        'data/runtime/b13_pkgs/timm-1.0.30.dist-info/METADATA',
        'data/runtime/b13_pkgs/timm-1.0.30.dist-info/WHEEL'}
    if PurePosixPath(reference).suffix.lower() not in ('.py', '.json', '.md') and not runtime_metadata:
        _fail('SOURCE_KIND', 'Only Python/source/JSON metadata may be source-pinned')


def _actual_source_refs(root):
    # This conservative closure deliberately includes all local virtualst Python
    # sources, plus the historical outer loader/input seam and isolated runtime.
    references = {p.relative_to(root).as_posix() for p in (root / 'src' / 'virtualst').rglob('*.py')}
    references.update(('src/frozen_kaiko_encoder.py', 'src/stnet_input.py',
                       'tools/research_hub_20261016/verify_native_execution_v001.py',
                       'data/runtime/b13_pkgs/timm/__init__.py',
                       'data/runtime/b13_pkgs/timm/models/vision_transformer.py', TOKEN_PREFLIGHT))
    for name in ('METADATA', 'WHEEL'):
        reference = 'data/runtime/b13_pkgs/timm-1.0.30.dist-info/' + name
        if _path(root, reference).is_file():
            references.add(reference)
    return references


def _metadata_cases(root, paths, read, needs):
    geometry, counts, headers, b1 = (read(paths[k]) for k in ('geometry', 'count_contract', 'headers', 'b1_header'))
    geo = {x['section']: x for x in geometry.get('sections', [])}
    inv = {x['section']: x for x in counts.get('observed_inventory', [])}
    hdr = {x['section']: x.get('image', {}) for x in headers.get('schema_checks', [])}
    hdr['B1'] = b1.get('image', {})
    cases = []
    for case_id in CASES:
        row, grow, header = inv.get(case_id, {}), geo.get(case_id, {}), hdr.get(case_id, {})
        item = {'case_id': case_id, 'role': 'fit' if case_id in FIT_CASES else 'score',
                'source_key': row.get('source_group'), 'window_side': row.get('features', {}).get('crop_side_pixels'),
                'width': header.get('width'), 'height': header.get('height'),
                'orientation': header.get('EXIF_orientation', header.get('orientation'))}
        for kind in ('image', 'selection', 'counts'):
            pin = grow.get('source_identities', {}).get('he_image', {}) if kind == 'image' else row.get(kind, {})
            item[kind] = {k: pin.get(k) for k in ('path', 'bytes', 'sha256')}
            if pin.get('path'):
                item[kind]['path'] = _ref(root, pin['path'])
        for key in ('source_key', 'window_side', 'width', 'height'):
            if item[key] is None:
                needs.append(f'{case_id}.{key}: missing metadata')
        for kind in ('image', 'selection', 'counts'):
            if any(v is None for v in item[kind].values()):
                needs.append(f'{case_id}.{kind}: incomplete pin')
        cases.append(item)
    return cases, counts.get('proposed_adapter', {})


def prepare_card(root, proposal_path, output_path, *, mode='actual', fixture_manifest=None,
                 host=None, limits=None, source_paths=None, output_relative=None):
    """Write one immutable card, reading metadata/source and payload size ONLY.

    ``source_paths`` is a mapping overriding DEFAULT_METADATA plus optional
    ``sources`` (relative source-file list). Fixture manifests contain
    ``fixture_root``, ``panel`` and ``cases``; omit cases to exercise metadata
    extraction using newly handwritten metadata overrides inside fixture_root.
    Missing actual metadata is recorded in ``needs`` and blocks every release.
    """
    root = _root(root)
    if mode not in ('actual', 'fixture'):
        _fail('INVALID_MODE', mode)
    proposal_ref, card_ref = _ref(root, proposal_path), _ref(root, output_path)
    manifest_ref = None
    if isinstance(fixture_manifest, (str, Path)):
        manifest_ref = _ref(root, fixture_manifest)
        fixture_manifest = _json(_path(root, manifest_ref))
    fixture = deepcopy(fixture_manifest or {})
    fixture_root = fixture.get('fixture_root') if mode == 'fixture' else None
    if mode == 'fixture':
        _fixture_scope(fixture_root)
        for reference in (proposal_ref, card_ref, manifest_ref):
            if reference is not None and not _within(reference, fixture_root):
                _fail('FIXTURE_SCOPE', 'Fixture metadata/cards must remain within fixture_root')
    elif fixture_manifest is not None:
        _fail('INVALID_MODE', 'An actual card cannot accept a fixture manifest')
    elif not (_within(card_ref, WORK_SCOPE) or _within(card_ref, CARD_SCOPE)):
        _fail('UNSAFE_PATH', 'Actual card outside owned NEW card scopes')
    proposal = _json(_path(root, proposal_ref))
    _proposal(proposal)
    needs, sources = [], {proposal_ref}
    if manifest_ref:
        sources.add(manifest_ref)
    paths = dict(DEFAULT_METADATA)
    if source_paths:
        unknown = set(source_paths) - set(DEFAULT_METADATA) - {'sources'}
        if unknown:
            _fail('SOURCE_KIND', 'Unknown metadata source keys: ' + ','.join(sorted(unknown)))
        paths.update({k: v for k, v in source_paths.items() if k != 'sources'})
    def read(reference):
        reference = _ref(root, reference)
        _source_reference(reference)
        if mode == 'fixture' and not _within(reference, fixture_root):
            _fail('FIXTURE_SCOPE', 'Fixture extraction cannot read existing metadata')
        path = _path(root, reference)
        if not path.is_file():
            needs.append(reference + ': missing metadata file')
            return {}
        sources.add(reference)
        return _json(path)
    if mode == 'fixture' and 'cases' in fixture:
        cases, panel, adapter = fixture['cases'], fixture.get('panel', {}), fixture
        if 'metadata_pin' not in panel:
            # A dict manifest is already bound by the card. Its declared panel
            # has an explicit semantic digest without an invented file pin.
            panel = {**panel, 'metadata_pin': _pin(root, manifest_ref or proposal_ref)}
    else:
        cases, adapter = _metadata_cases(root, paths, read, needs)
        panel_data = read(paths['panel'])
        panel_ref = _ref(root, paths['panel'])
        panel = {'gene_ids': panel_data.get('gene_ids', []),
                 'metadata_pin': _pin(root, panel_ref) if _path(root, panel_ref).is_file() else {'path': None, 'bytes': None, 'sha256': None}}
        if mode == 'actual' and proposal.get('panel_proposal', {}).get('sha256') != panel['metadata_pin'].get('sha256'):
            needs.append('panel: historical metadata SHA differs from proposal')
    panel['identity'] = digest({'gene_ids': panel.get('gene_ids'), 'metadata_pin': panel.get('metadata_pin')})
    output_relative = _ref(root, output_relative) if output_relative is not None else (fixture_root + '/output' if fixture_root else 'work/method_construction_20261016/he_st_native_execution_v001/actual/output')
    if mode == 'fixture' and not _within(output_relative, fixture_root):
        _fail('FIXTURE_SCOPE', 'Fixture output escapes fixture_root')
    if mode == 'actual' and (output_relative == WORK_SCOPE or not _within(output_relative, WORK_SCOPE)):
        _fail('UNSAFE_PATH', 'Actual output outside owned NEW work scope')
    source_refs = set(source_paths.get('sources', [])) if source_paths else set()
    resources = []
    if mode == 'actual':
        source_refs.update(_actual_source_refs(root))
        source_refs.add(paths['protocol'])
        preflight = read(TOKEN_PREFLIGHT)
        for item in preflight.get('local_asset_hashes', []):
            if item.get('kind') in ('weight', 'license'):
                resources.append({k: item.get(k) for k in ('kind', 'path', 'bytes', 'sha256')})
        if {p.get('kind') for p in resources} != {'weight', 'license'}:
            needs.append('resources: missing historical weight/license metadata pins')
        if any(preflight.get(k) != v for k, v in RUNTIME_EXPECTED.items() if k in ('python', 'torch', 'timm')):
            needs.append('runtime_expected: historical runtime metadata differs')
    for reference in source_refs:
        reference = _ref(root, reference)
        _source_reference(reference)
        if mode == 'fixture' and not _within(reference, fixture_root):
            _fail('FIXTURE_SCOPE', 'Fixture sources escape fixture_root')
        if not _path(root, reference).is_file():
            needs.append(reference + ': missing source')
        else:
            sources.add(reference)
    pinned = [_pin(root, reference) for reference in sorted(sources)]
    host_data = deepcopy(host) if host is not None else {
        'python_executable': sys.executable, 'hostname': socket.gethostname(), 'os': platform.platform(),
        'RAM_nominal_bytes': None, 'GPU_nominal_bytes': None, 'device': None,
    }
    if mode == 'actual':
        for field in ('python_executable', 'hostname', 'os', 'RAM_nominal_bytes', 'GPU_nominal_bytes', 'device'):
            if not host_data.get(field):
                needs.append('host.' + field + ': concrete value required')
    result = {'schema': SCHEMA, 'mode': mode, 'proposal': proposal, 'panel': panel,
              'cases': cases, 'limits': _limits(proposal, limits), 'host': host_data,
              'source_pins': pinned, 'source_digest': digest(pinned),
              'output_relative': output_relative, 'fixture_root': fixture_root,
              'assay': adapter.get('assay'), 'support': adapter.get('support'), 'needs': needs,
              'resource_refs': resources,
              'runtime_expected': deepcopy(RUNTIME_EXPECTED) if mode == 'actual' else {'kind': 'constructed_only'},
              'orientation_policy': ORIENTATION_POLICY}
    for case in cases:
        for kind in ('image', 'selection', 'counts'):
            pin = case[kind]
            if pin.get('path') is None:
                continue
            path = _path(root, pin['path'])
            if mode == 'fixture' and not _within(pin['path'], fixture_root):
                _fail('FIXTURE_SCOPE', 'Fixture payload escapes fixture_root')
            if not path.is_file():
                needs.append(f"{case['case_id']}.{kind}: missing payload (stat only)")
            elif path.stat().st_size != pin.get('bytes'):
                needs.append(f"{case['case_id']}.{kind}: payload size differs (stat only)")
    for key in ('assay', 'support'):
        if not result[key]:
            needs.append(key + ': missing metadata')
    result['card_id'] = digest(result)
    _validate_card(root, result)
    json_write(_path(root, card_ref), result)
    return deepcopy(result)


def _validate_card(root, card):
    if not isinstance(card, dict) or card.get('schema') != SCHEMA or card.get('mode') not in ('actual', 'fixture'):
        _fail('INVALID_CARD', 'Schema/mode mismatch')
    identity = dict(card)
    card_id = identity.pop('card_id', None)
    if card_id != digest(identity):
        _fail('CARD_ID_MISMATCH', 'Canonical card identity differs')
    _proposal(card.get('proposal', {}))
    if card.get('orientation_policy') != ORIENTATION_POLICY:
        _fail('INVALID_ORIENTATION', 'Explicit raw/no-autorotate runtime header policy required')
    if card.get('limits') != _limits(card['proposal'], card.get('limits')):
        _fail('INVALID_LIMIT', 'Incomplete limits')
    if [c.get('case_id') for c in card.get('cases', [])] != list(CASES):
        _fail('CASE_MISMATCH', 'Exactly eight ordered case identities required')
    fixture_root = card.get('fixture_root')
    if card['mode'] == 'fixture':
        _fixture_scope(fixture_root)
    elif fixture_root is not None:
        _fail('INVALID_MODE', 'Actual card has fixture_root')
    elif card['output_relative'] == WORK_SCOPE or not _within(card['output_relative'], WORK_SCOPE):
        _fail('UNSAFE_PATH', 'Actual output outside NEW work scope')
    for reference in (card['output_relative'],):
        _path(root, reference)
        if fixture_root and not _within(reference, fixture_root):
            _fail('FIXTURE_SCOPE', 'Output outside fixture root')
    missing = bool(card.get('needs')) and card['mode'] == 'actual'
    for key in ('assay', 'support'):
        if not missing and (not isinstance(card.get(key), str) or not card[key].strip()):
            _fail('INVALID_CARD', 'Explicit native ' + key + ' is required')
    for case in card['cases']:
        if case.get('role') != ('fit' if case['case_id'] in FIT_CASES else 'score'):
            _fail('ROLE_MISMATCH', case['case_id'])
        for name in ('width', 'height', 'window_side'):
            value = case.get(name)
            if value is None and missing:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                _fail('INVALID_GEOMETRY', name)
        if case.get('orientation') not in (1, None):
            _fail('INVALID_ORIENTATION', 'No implicit rotation is permitted')
        if not case.get('source_key') and not missing:
            _fail('SOURCE_MISMATCH', case['case_id'])
        for kind in ('image', 'selection', 'counts'):
            pin = case.get(kind)
            _valid_pin(pin, missing=missing)
            if pin.get('path') is not None:
                _path(root, pin['path'])
                if fixture_root and not _within(pin['path'], fixture_root):
                    _fail('FIXTURE_SCOPE', 'Input outside fixture root')
    panel = card.get('panel', {})
    genes = panel.get('gene_ids')
    if not isinstance(genes, list) or not genes or len(set(genes)) != len(genes) or any(not isinstance(g, str) or not g or any(c in g for c in '\t\r\n') for g in genes):
        if not missing:
            _fail('INVALID_PANEL', 'Ordered unique literal genes required')
    if panel.get('identity') != digest({k: panel.get(k) for k in ('gene_ids', 'metadata_pin')}):
        _fail('PANEL_MISMATCH', 'Panel identity differs')
    _valid_pin(panel.get('metadata_pin'), missing=missing)
    pins = card.get('source_pins')
    if not isinstance(pins, list) or not pins or len({p.get('path') for p in pins}) != len(pins):
        _fail('SOURCE_MISMATCH', 'Unique source pins required')
    payloads = {c[k]['path'] for c in card['cases'] for k in ('image', 'selection', 'counts')}
    for pin in pins:
        _valid_pin(pin)
        _source_reference(pin['path'])
        _path(root, pin['path'])
        if pin['path'] in payloads:
            _fail('SOURCE_KIND', 'Payload cannot be read as a source')
        if fixture_root and not _within(pin['path'], fixture_root):
            _fail('FIXTURE_SCOPE', 'Source outside fixture root')
    if card.get('source_digest') != digest(pins):
        _fail('SOURCE_MISMATCH', 'Source digest differs')
    if panel.get('metadata_pin', {}).get('path') is not None:
        _path(root, panel['metadata_pin']['path'])
        if fixture_root and not _within(panel['metadata_pin']['path'], fixture_root):
            _fail('FIXTURE_SCOPE', 'Panel metadata outside fixture root')
        if panel['metadata_pin'] not in pins:
            _fail('PANEL_MISMATCH', 'Panel metadata must be a verified source pin')
    if card['mode'] == 'actual':
        if not _actual_source_refs(root).issubset({p['path'] for p in pins}) and not missing:
            _fail('SOURCE_MISMATCH', 'Mandatory executed source/runtime closure is incomplete')
        if card.get('runtime_expected') != RUNTIME_EXPECTED:
            _fail('SOURCE_MISMATCH', 'Expected runtime/constructor differs')
        for pin in card.get('resource_refs', []):
            _valid_pin(pin)
            _path(root, pin['path'])  # scope/lstat only: NEVER hash resources here


def _verify_sources(root, card):
    for pin in card['source_pins']:
        if _pin(root, pin['path']) != pin:
            _fail('SOURCE_MISMATCH', pin['path'])


def load_card(root, path, verify_sources=True):
    root = _root(root)
    reference = _ref(root, path)
    card = _json(_path(root, reference))
    _validate_card(root, card)
    if card['mode'] == 'fixture' and not _within(reference, card['fixture_root']):
        _fail('FIXTURE_SCOPE', 'Fixture card outside fixture root')
    if card['mode'] == 'actual' and not (_within(reference, WORK_SCOPE) or _within(reference, CARD_SCOPE)):
        _fail('UNSAFE_PATH', 'Actual card outside owned NEW card scopes')
    if verify_sources:
        _verify_sources(root, card)
    return card


class ExecutionPermit:
    """Issued only by validate_release, with immutable admission ancestry."""
    def __init__(self, root, card, card_ref, release_ref, release, *, _issuer=None):
        if _issuer is not _ISSUER:
            _fail('PERMIT_REQUIRED', 'Use validate_release')
        self._root_path, self.card = root, deepcopy(card)
        self._card_id, self._mode = card['card_id'], card['mode']
        self._allowed_stages = frozenset(release['allowed_stages'])
        self._card_ref, self._release_ref = card_ref, release_ref
        self._card_pin, self._release_pin = _pin(root, card_ref), _pin(root, release_ref)

    @property
    def root(self):
        return self._root_path

    @property
    def card_id(self):
        return self._card_id

    @property
    def mode(self):
        return self._mode

    @property
    def allowed_stages(self):
        return self._allowed_stages

    @property
    def rootPath(self):
        return self.root

    @property
    def fixture_root(self):
        return _path(self.root, self.card['fixture_root']) if self.mode == 'fixture' else None

    def require(self, stage):
        if stage not in self.allowed_stages or stage not in STAGES:
            _fail('STAGE_NOT_RELEASED', stage)
        _validate_card(self.root, self.card)
        if self.card['card_id'] != self.card_id or self.card['mode'] != self.mode:
            _fail('PERMIT_TAMPER', 'Permit identity changed')
        if _pin(self.root, self._card_ref) != self._card_pin or _pin(self.root, self._release_ref) != self._release_pin:
            _fail('PERMIT_TAMPER', 'Card/release file changed after admission')
        _verify_sources(self.root, self.card)
        return self

    def case(self, case_id):
        for item in self.card['cases']:
            if item['case_id'] == case_id:
                return deepcopy(item)
        _fail('CASE_MISMATCH', str(case_id))

    def input_path(self, case_id, kind):
        if kind not in ('image', 'selection', 'counts'):
            _fail('INPUT_KIND', str(kind))
        # A permit may span both stages. The data adapter owns the stricter
        # fit/held-count ordering gate; admission happens before any payload I/O.
        self.require('fit_predict_score')
        return _path(self.root, self.case(case_id)[kind]['path'])


def validate_release(root, card_path, release_path, *, stage, backend_kind):
    root = _root(root)
    if stage not in STAGES or backend_kind not in ('constructed', 'real'):
        _fail('RELEASE_REJECTED', 'Explicit supported stage/backend kind required')
    card_ref, release_ref = _ref(root, card_path), _ref(root, release_path)
    card = load_card(root, card_ref, verify_sources=True)
    if (card['mode'] == 'fixture') != (backend_kind == 'constructed'):
        _fail('BACKEND_MODE_MISMATCH', 'Constructed and real execution cannot cross modes')
    if card.get('needs'):
        _fail('CARD_NOT_READY', '; '.join(card['needs']))
    if card['mode'] == 'actual':
        for field in ('python_executable', 'hostname', 'os', 'RAM_nominal_bytes', 'GPU_nominal_bytes', 'device'):
            if not isinstance(card.get('host'), dict) or not card['host'].get(field):
                _fail('CARD_NOT_READY', 'Concrete actual host required: ' + field)
    release = _json(_path(root, release_ref), card['limits']['max_json_bytes'])
    if (release.get('schema') != RELEASE_SCHEMA or release.get('mode') != card['mode']
            or release.get('backend_kind') != backend_kind or release.get('card_id') != card['card_id']
            or release.get('card_file_sha256') != _pin(root, card_ref)['sha256']
            or release.get('source_digest') != card['source_digest']):
        _fail('RELEASE_REJECTED', 'Release must match exact card file/identity/source/mode/backend')
    stages = release.get('allowed_stages')
    if (not isinstance(stages, list) or not stages or len(set(stages)) != len(stages)
            or not set(stages).issubset(STAGES) or stage not in stages):
        _fail('STAGE_NOT_RELEASED', stage)
    if card['mode'] == 'fixture' and not _within(release_ref, card['fixture_root']):
        _fail('FIXTURE_SCOPE', 'Fixture release escapes fixture root')
    permit = ExecutionPermit(root, card, card_ref, release_ref, release, _issuer=_ISSUER)
    return permit.require(stage)


def acquire_lease(permit, output=None):
    """Claim the card's fixed output directory atomically, with no retry reuse."""
    if not isinstance(permit, ExecutionPermit):
        _fail('PERMIT_REQUIRED', 'Validated ExecutionPermit required')
    permit.require('fit_predict_score' if 'fit_predict_score' in permit.allowed_stages else 'cuda_interface')
    expected = _path(permit.root, permit.card['output_relative'])
    if output is not None and _path(permit.root, _ref(permit.root, output)) != expected:
        _fail('OUTPUT_MISMATCH', 'Only the card-bound output may be leased')
    expected.parent.mkdir(parents=True, exist_ok=True)
    # Do not catch/remove a directory on any later failure: the attempt remains.
    try:
        expected.mkdir()
    except FileExistsError:
        _fail('OUTPUT_ALREADY_CLAIMED', str(expected))
    lease = {'schema': 'virtualst.native_execution_lease.v001', 'card_id': permit.card_id,
             'nonce': secrets.token_hex(24), 'output': str(expected), 'owner_pid': os.getpid()}
    json_write(expected / 'lease.json', lease)
    return lease


def verify_lease(permit, lease):
    if not isinstance(permit, ExecutionPermit) or not isinstance(lease, dict):
        _fail('LEASE_REJECTED', 'Permit and lease object required')
    permit.require('fit_predict_score' if 'fit_predict_score' in permit.allowed_stages else 'cuda_interface')
    expected = _path(permit.root, permit.card['output_relative'])
    if (lease.get('schema') != 'virtualst.native_execution_lease.v001'
            or lease.get('card_id') != permit.card_id or lease.get('output') != str(expected)
            or not isinstance(lease.get('nonce'), str) or re.fullmatch(r'[0-9a-f]{48}', lease['nonce']) is None
            or isinstance(lease.get('owner_pid'), bool) or not isinstance(lease.get('owner_pid'), int)
            or lease['owner_pid'] < 1):
        _fail('LEASE_REJECTED', 'Lease identity/output/owner mismatch')
    persisted = _json(_path(permit.root, permit.card['output_relative'] + '/lease.json'))
    if persisted != lease:
        _fail('LEASE_REJECTED', 'Persisted lease nonce/identity differs')
    return expected
