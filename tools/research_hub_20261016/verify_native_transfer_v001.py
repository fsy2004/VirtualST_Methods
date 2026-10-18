"""Independently check saved Native Transfer outputs; never fit or build a model.

Only the declared output tree is opened. Historical source/input pins are data,
not paths to follow. NumPy archives are bounded before allocating their arrays.
"""
import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import statistics
import struct
import zipfile

import numpy as np


ARMS = ('softplus_direct', 'span_ridge', 'hierarchical_erm', 'patient_meta')
FIT = ('A1', 'B1', 'C1', 'D1')
HELD = ('E1', 'F1', 'G2', 'H1')
ENGINES = {a: 'softplus_adam' if a == 'softplus_direct' else 'native_transfer' for a in ARMS}
MODES = dict(span_ridge='ridge', hierarchical_erm='erm', patient_meta='meta')
CONTEXT_RULE = 'sha256(native-transfer-context-v001|seed|case_id|support_id)_ascending_lexical_ties'
NORMALIZATION = 'h/max(l2_norm(h),1e-12);native_W_sum/original_positive_row_mass'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _loads(value):
    return json.loads(value, object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(
                          ValueError('Nonfinite JSON: ' + value)))


def _json(path):
    require(path.is_file() and path.stat().st_size <= 32 * 1024**2,
            'Missing/oversized saved JSON: ' + str(path))
    return _loads(path.read_text(encoding='utf-8-sig'))


def _number(value, name, *, nonnegative=True):
    require(type(value) in (int, float) and math.isfinite(value)
            and (not nonnegative or value >= 0), 'Invalid finite number: ' + name)
    return value


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _historical_pin(pin):
    require(isinstance(pin, dict) and set(pin) == {'path', 'bytes', 'sha256'}, 'Exact historical pin required')
    require(isinstance(pin['path'], str) and bool(pin['path']) and type(pin['bytes']) is int
            and pin['bytes'] > 0 and _sha(pin['sha256']), 'Invalid historical pin')


def _identity(obj, field='identity'):
    require(isinstance(obj, dict) and obj.get(field) == digest({k: v for k, v in obj.items() if k != field}),
            'Canonical object identity differs: ' + field)


def _path(root, relative, original=None):
    require(isinstance(relative, str) and bool(relative), 'Artifact path must be text')
    windows = PureWindowsPath(relative)
    if Path(relative).is_absolute() or windows.is_absolute():
        kind = PureWindowsPath if windows.is_absolute() else Path
        try:
            relative = kind(relative).relative_to(kind(str(original or root))).as_posix()
        except ValueError as exc:
            raise ValueError('Absolute artifact escapes original output') from exc
    require('\\' not in relative, 'Portable relative artifact path required')
    value = PurePosixPath(relative)
    require(not value.is_absolute() and value.parts and all(p not in ('.', '..') for p in value.parts),
            'Artifact path traversal')
    result = root.joinpath(*value.parts)
    require(result.resolve().is_relative_to(root), 'Artifact escapes output')
    for part in (result, *result.parents):
        if part == root.parent:
            break
        require(not part.is_symlink() and (not part.exists() or not getattr(part.lstat(), 'st_file_attributes', 0) & 0x400),
                'Output artifact symlink/reparse point forbidden')
    return result


def file_pin(path, root):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=value.hexdigest())


def _pin(root, pin, original=None):
    _historical_pin(pin)
    path = _path(root, pin['path'], original)
    require(path.is_file() and path.stat().st_size == pin['bytes'], 'Saved artifact size differs: ' + pin['path'])
    require(file_pin(path, root)['sha256'] == pin['sha256'], 'Saved artifact SHA differs: ' + pin['path'])
    return path


def _archive(path, *, fields=None, cap=16 * 1024**2, numeric=False):
    """Check ZIP directory and every NPY header before materializing any payload."""
    require(type(cap) is int and 0 < cap <= 512 * 1024**2, 'Bounded archive cap required')
    require(path.is_file() and 22 <= path.stat().st_size <= cap, 'Missing/oversized saved NPZ')
    with path.open('rb') as stream:
        stream.seek(-22, 2)
        end = stream.read(22)
    sig, disk, cdisk, dcount, count, size, offset, comment = struct.unpack('<4s4H2LH', end)
    require(sig == b'PK\x05\x06' and disk == cdisk == comment == 0 and 0 < count == dcount <= 128
            and size <= 128 * (46 + 512) and offset + size == path.stat().st_size - 22,
            'Bounded non-ZIP64 NPZ directory required')
    payloads = {}
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            names = [m.filename for m in members]
            require(len(members) == count and len(set(names)) == count
                    and all('/' not in n and '\\' not in n and n.endswith('.npy') for n in names)
                    and sum(m.file_size for m in members) <= cap, 'NPZ member/expanded-byte cap')
            if fields is not None:
                require(set(names) == {n + '.npy' for n in fields}, 'Unexpected NPZ members')
            for member in members:
                require(member.flag_bits & 1 == 0 and member.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                        'Encrypted/unsupported NPZ member')
                require(not numeric or member.compress_type == zipfile.ZIP_STORED, 'Stored predictor NPZ required')
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1, 0), (2, 0)), 'Unsupported NPY header version')
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = reader(stream, max_header_size=65536)
                    require(not dtype.hasobject and dtype.fields is None and dtype.kind in ('b', 'i', 'u', 'f', 'U')
                            and len(shape) <= 8 and all(type(n) is int and n >= 0 for n in shape),
                            'Unsafe NPY dtype/shape')
                    require(not numeric or dtype.kind in ('b', 'i', 'u', 'f') and not fortran, 'C-order numeric predictor arrays required')
                    require(math.prod(shape) * dtype.itemsize == member.file_size - stream.tell(),
                            'NPY payload/header size differs')
            for member in members:
                payloads[member.filename] = archive.read(member)
        arrays = {name[:-4]: np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=65536)
                  for name, raw in payloads.items()}
        require(not numeric or all(a.dtype.kind != 'f' or np.isfinite(a).all() for a in arrays.values()),
                'Nonfinite predictor array')
        return arrays, payloads
    except (OSError, EOFError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise ValueError('Unreadable saved NPZ') from exc


def _ordered_ids(value, name):
    require(isinstance(value, list) and bool(value) and len(set(value)) == len(value)
            and all(isinstance(v, str) and v and len(v) <= 512 and v.strip() == v
                    and all(ord(c) >= 32 for c in v) for v in value),
            'Ordered distinct text IDs required: ' + name)


def _npz(path, fields):
    arrays, _ = _archive(path, fields=fields)
    metadata = arrays.pop('metadata_json')
    require(metadata.shape == () and metadata.dtype.kind == 'U', 'Scalar unicode NPZ metadata required')
    arrays['metadata'] = _loads(str(metadata.item()))
    require(isinstance(arrays['metadata'], dict), 'NPZ metadata object required')
    for key in ('support_ids', 'gene_ids'):
        require(arrays[key].ndim == 1 and arrays[key].dtype.kind == 'U', 'Unicode NPZ ' + key)
        _ordered_ids(arrays[key].tolist(), key)
    return arrays


def _equal_numbers(actual, expected, name):
    if expected is None:
        require(actual is None, name + ' must be null')
    else:
        require(type(actual) in (int, float) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), name + ' differs')


def contrast(per_case, candidate, reference, *, primary=False):
    reductions = {row['case_id']: 100 * (row['mse'][reference] - row['mse'][candidate]) / row['mse'][reference]
                  if row['mse'][reference] > 0 else None for row in per_case}
    known = [v for v in reductions.values() if v is not None]
    mean = statistics.mean(known) if len(known) == len(per_case) else None
    result = dict(reference_arm=reference, candidate_arm=candidate, case_relative_reduction_percent=reductions,
                  mean_case_relative_reduction_percent=mean,
                  median_case_relative_reduction_percent=statistics.median(known) if known else None,
                  wins=sum(row['mse'][candidate] < row['mse'][reference] for row in per_case))
    if primary:
        result.update(minimum_percent=20., target_percent=30.,
                      status='UNKNOWN' if mean is None else 'TARGET_MET' if mean >= 30 else
                      'ABOVE_MINIMUM' if mean > 20 else 'BELOW_MINIMUM')
    return result


def _check_contrast(actual, expected):
    require(isinstance(actual, dict), 'Saved contrast missing')
    for key, value in expected.items():
        if key == 'case_relative_reduction_percent':
            require(set(actual.get(key, {})) == set(value), 'Contrast case set differs')
            for case, number in value.items():
                _equal_numbers(actual[key][case], number, 'Case relative reduction')
        elif type(value) in (int, float) or value is None:
            _equal_numbers(actual.get(key), value, 'Contrast ' + key)
        else:
            require(actual.get(key) == value, 'Contrast ' + key + ' differs')


def decomposition(mean, counts, observed):
    """Observed-entry weighted gene-bias/centered residual identity; no fitting."""
    residual = np.where(observed, mean - counts, 0.)
    n = observed.sum(axis=0)
    sums = residual.sum(axis=0)
    bias = np.divide(sums, n, out=np.zeros_like(sums), where=n > 0)
    total_n = int(n.sum())
    raw = float(np.square(residual).sum() / total_n)
    bias_mse = float(np.dot(n, np.square(bias)) / total_n)
    centered = float(np.square(np.where(observed, residual - bias[None, :], 0.)).sum() / total_n)
    _equal_numbers(raw, bias_mse + centered, 'Residual decomposition identity')
    return dict(raw_mse=raw, squared_gene_mean_residual_component=bias_mse,
                centered_residual_component=centered,
                scope='Descriptive saved observed entries; no fitted held calibration or identified cause.')


def _check_decomposition(actual, expected):
    require(isinstance(actual, dict) and set(actual) == set(expected), 'Residual decomposition fields differ')
    for key, value in expected.items():
        if isinstance(value, str):
            require(actual[key] == value, 'Residual decomposition scope differs')
        else:
            _equal_numbers(actual[key], value, 'Residual decomposition ' + key)


def _check_panel(panel, train, card, bycase):
    _identity(panel)
    require(panel.get('schema') == 'virtualst.fusion.fit_panel.v001'
            and panel.get('training_case_ids') == list(train)
            and panel.get('patient_ids') == [bycase[c]['patient_id'] for c in train],
            'Fit-only panel ancestry differs')
    _ordered_ids(panel.get('gene_ids'), 'panel genes')
    require(panel.get('size') == card['panel']['size'] == len(panel['gene_ids'])
            and panel.get('rule') == card['panel']['rule'], 'Prospective panel size/ranking differs')


def _card(card, mode):
    _identity(card, 'card_id')
    require(card.get('schema') == 'virtualst.native_transfer.card.v001', 'NEW transfer card schema required')
    require(card.get('arm_ids') == list(ARMS) and card.get('fit_case_ids') == list(FIT)
            and card.get('held_case_ids') == list(HELD), 'Exact four-arm/eight-case partition required')
    require(type(card.get('configuration_count_per_arm')) is int and card['configuration_count_per_arm'] == 1
            and set(card.get('configurations', {})) == set(ARMS)
            and all(isinstance(v, dict) and v for v in card['configurations'].values()),
            'One prospective configuration per arm required')
    require(type(card.get('seed')) is int and card.get('support_selection_seed') == card['seed']
            and type(card.get('model_seed')) is int and card['model_seed'] == 20261018,
            'Distinct explicit support/model seeds required')
    policy = card.get('support_policy', {})
    require(set(policy) == {'fit', 'held'} and all(type(v) is int and v > 0 for v in policy.values())
            and type(card.get('context_size')) is int and card['context_size'] == policy['fit'] <= policy['held'],
            'Explicit fit/held/context sizes required')
    require(type(card.get('feature_width')) is int and card['feature_width'] > 0
            and _sha(card.get('feature_basis_identity')), 'Declared H basis/width required')
    require(type(card.get('panel', {}).get('size')) is int and card['panel']['size'] > 0,
            'Declared positive panel size required')
    if mode == 'actual':
        require(card['seed'] == 20261017 and policy == dict(fit=16, held=32)
                and card['context_size'] == 16 and card['panel']['size'] == 128
                and card['feature_width'] == 1536, 'Strict actual support/selection/context/panel/H-width gate')
    sources = card.get('source_pins')
    require(isinstance(sources, list) and sources and len({p.get('path') for p in sources}) == len(sources),
            'Distinct prospective source pins required')
    for pin in sources:
        _historical_pin(pin)
    require(card.get('source_digest') == digest(sorted(sources, key=lambda p: p['path'])), 'Source digest differs')
    cases = card.get('cases')
    require(isinstance(cases, list) and [c.get('case_id') for c in cases] == list(FIT + HELD)
            and len({c.get('patient_id') for c in cases}) == 8, 'Ordered eight independent patient groups required')
    for case in cases:
        require(all(isinstance(case.get(k), str) and case[k] for k in ('patient_id', 'source_key'))
                and case.get('role') == ('fit' if case['case_id'] in FIT else 'held'), 'Case patient/source/role differs')
        for key in ('image', 'counts', 'selection', 'features'):
            _historical_pin(case.get(key))
    limits = card.get('limits', {})
    for key in ('wall_seconds', 'RSS_bytes', 'GPU_bytes'):
        require(_number(limits.get(key), 'limit ' + key) > 0, 'Positive measured resource caps required')
    return {c['case_id']: c for c in cases}


def _plans(root, card, bycase, final):
    plans = _json(_path(root, 'support_plan.json')).get('cases')
    require(isinstance(plans, list) and [p.get('case_id') for p in plans] == list(FIT + HELD), 'Eight support plans required')
    plans = {p['case_id']: p for p in plans}
    require(card.get('support_plans') == plans, 'Prospectively frozen support plans differ')
    for case, plan in plans.items():
        count = card['support_policy']['fit' if case in FIT else 'held']
        _ordered_ids(plan.get('support_ids'), 'support plan')
        require(len(plan['support_ids']) == count, 'Support plan count differs')
        indices = plan.get('indices')
        require(isinstance(indices, list) and len(indices) == count and indices == sorted(set(indices))
                and all(type(i) is int and 0 <= i < plan.get('original_rows', 0) for i in indices),
                'Source-order support indices differ')
        xy = np.asarray(plan.get('centers_xy'))
        require(xy.shape == (count, 2) and np.isfinite(xy).all() and np.all(xy >= 0)
                and np.all(xy[:, 0] < bycase[case]['width']) and np.all(xy[:, 1] < bycase[case]['height']),
                'Support center bounds differ')
        require(plan.get('selection_pin') == bycase[case]['selection'], 'Support selection pin differs')
    context = _json(_path(root, 'context_plan.json'))
    require(context.get('context_size') == card['context_size'] and context.get('context_seed') == card['model_seed']
            and set(context.get('cases', {})) == set(FIT + HELD) and final.get('contexts') == context['cases'],
            'Eight fixed H-only contexts differ')
    for case, metadata in context['cases'].items():
        _identity(metadata)
        chosen = sorted(plans[case]['support_ids'], key=lambda name: (
            sha256(('native-transfer-context-v001|%d|%s|%s' % (card['model_seed'], case, name)).encode()).hexdigest(), name))[:card['context_size']]
        require(set(metadata) == {'schema', 'case_id', 'patient_id', 'feature_identity', 'support_ids', 'chosen_ids',
                'context_size', 'seed', 'rule', 'normalization', 'vectors', 'masses', 'mean', 'identity'}
                and metadata['schema'] == 'virtualst.native_transfer.context.v001'
                and metadata['case_id'] == case and metadata['patient_id'] == bycase[case]['patient_id']
                and metadata['feature_identity'] == card['feature_basis_identity']
                and metadata['support_ids'] == plans[case]['support_ids'] and metadata['chosen_ids'] == chosen
                and metadata['context_size'] == card['context_size'] and metadata['seed'] == card['model_seed']
                and metadata['rule'] == CONTEXT_RULE and metadata['normalization'] == NORMALIZATION,
                'Fixed H-only full-inventory context schema/selection differs')
        for key, shape in (('vectors', [len(plans[case]['support_ids']), card['feature_width']]),
                           ('masses', [len(plans[case]['support_ids'])]), ('mean', [card['feature_width']])):
            record = metadata[key]
            require(isinstance(record, dict) and set(record) == {'shape', 'dtype', 'sha256'}
                    and record['shape'] == shape and record['dtype'] == 'float64' and _sha(record['sha256']),
                    'Context array descriptor differs')
    require(card.get('context_selection') == dict(rule=CONTEXT_RULE, seed=card['model_seed'], context_size=card['context_size'],
            cases={case: dict(support_ids=plans[case]['support_ids'], chosen_ids=context['cases'][case]['chosen_ids']) for case in FIT + HELD}),
            'Prospectively frozen H-only context selections differ')
    features = final.get('features', {})
    require(set(features) == set(FIT + HELD), 'Eight saved feature metadata entries required')
    paths = set()
    for case, value in features.items():
        path = _pin(root, value.get('pin'))
        require(path == root / 'features' / (case + '.npz') and value.get('feature_identity') == value['pin']['sha256']
                and (value['pin']['bytes'], value['pin']['sha256']) ==
                (bycase[case]['features']['bytes'], bycase[case]['features']['sha256']), 'Saved H-cache pin/parent differs')
        paths.add(path)
    require(set((root / 'features').glob('*.npz')) == paths, 'Exactly eight copied H-cache files required')
    return plans, context['cases'], features


def _supervisor(value, card):
    require(value.get('schema') == 'virtualst.native_transfer.supervisor.v001'
            and value.get('card_id') == card['card_id'] and value.get('status') == 'PASS'
            and type(value.get('exit_code')) is int and value['exit_code'] == 0,
            'Strict actual supervisor terminal PASS required')
    require(all(value.get(key) is False for key in ('wall_cap_exceeded', 'RSS_cap_exceeded', 'GPU_cap_exceeded')),
            'Supervisor reported a cap violation')
    require(_number(value.get('elapsed_seconds'), 'supervisor seconds') <= card['limits']['wall_seconds']
            and _number(value.get('process_tree_RSS_peak_bytes'), 'supervisor RSS') <= card['limits']['RSS_bytes'],
            'Supervisor measured resource cap exceeded')


def _array_manifest(root, directory, metadata):
    archive = metadata.get('archive', {})
    require(set(archive) == {'name', 'bytes', 'sha256'} and archive['name'] == 'state.npz', 'Exact predictor archive metadata required')
    path = directory / 'state.npz'
    require(file_pin(path, root) == dict(path=path.relative_to(root).as_posix(), bytes=archive['bytes'], sha256=archive['sha256']),
            'Predictor archive bytes/hash differ')
    arrays, payloads = _archive(path, cap=256 * 1024**2, numeric=True)
    require(list(payloads) == sorted(payloads), 'Sorted predictor array members required')
    records = metadata.get('arrays')
    require(isinstance(records, dict) and set(records) == set(payloads), 'Exact predictor array manifest required')
    for name, raw in payloads.items():
        value, record = arrays[name[:-4]], records[name]
        require(isinstance(record, dict) and set(record) == {'shape', 'dtype', 'bytes', 'sha256', 'data_sha256'}
                and record['shape'] == list(value.shape) and record['dtype'] == str(value.dtype)
                and record['bytes'] == len(raw) and record['sha256'] == sha256(raw).hexdigest()
                and record['data_sha256'] == sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
                'Predictor array content/shape/dtype manifest differs')
    return arrays


def _model(root, arm, manifest, card, panel, plans, bycase, contexts):
    directory = _path(root, manifest.get('directory'))
    require(directory == root / 'models' / arm, 'Canonical model directory required')
    files = manifest.get('files')
    require(isinstance(files, list) and len(files) == 2 and files == sorted(files, key=lambda p: p['path'])
            and len({p['path'] for p in files}) == 2 and manifest.get('identity') == digest(files),
            'Exact sorted two-file model manifest required')
    paths = {_pin(root, pin) for pin in files}
    require(paths == {directory / 'metadata.json', directory / 'state.npz'}
            and {p for p in directory.rglob('*') if p.is_file()} == paths, 'Unexpected/missing predictor state files')
    metadata = _json(directory / 'metadata.json')
    ancestry = metadata.get('ancestry', {})
    require(isinstance(ancestry, dict) and all(ancestry.get(k) == v for k, v in dict(
            card_id=card['card_id'], arm_id=arm, source_digest=card['source_digest'], panel_identity=panel['identity'],
            feature_contract=card['feature_contract'], backbone_adapted=False).items()), 'Final model ancestry differs')
    arrays = _array_manifest(root, directory, metadata)
    if arm == 'softplus_direct':
        _softplus_model(metadata, arrays, card, panel, plans, bycase)
    else:
        _transfer_model(metadata, arrays, card, panel, plans, bycase, arm, contexts)
    return metadata


def _source_closure(metadata, card, expected, *, old=False):
    source = metadata.get('source_pins')
    if old:
        require(isinstance(source, dict), 'Old softplus local-source pin mapping required')
        source = [dict(path='src/virtualst/fused_native_v001/' + name, **pin) for name, pin in source.items()]
    else:
        require(isinstance(source, dict), 'New transfer full-path source pin mapping required')
        source = [dict(path=name, **pin) for name, pin in source.items()]
    require(isinstance(source, list) and len(source) == len(expected) and {p.get('path') for p in source} == expected,
            'Exact typed predictor source closure required')
    pinned = {p['path']: p for p in card['source_pins']}
    for pin in source:
        _historical_pin(pin)
        require(pinned.get(pin['path']) == pin, 'Predictor source absent/different in card closure')


def _softplus_model(meta, arrays, card, panel, plans, bycase):
    require(set(meta) == {'schema', 'config', 'config_sha256', 'bank', 'flags', 'expected_feature_identity',
            'conventions', 'source_pins', 'ancestry', 'arrays', 'archive'}
            and meta['schema'] == 'virtualst.fused_native_h_only.v001', 'Explicit legacy softplus schema required')
    config = meta.get('config', {})
    require(set(config) == {'input_dim', 'gene_ids', 'hidden', 'shared_rank', 'latent_dim', 'seed', 'loading_cap',
            'loading_init', 'reference_cap', 'dtype', 'reference_quality_features'}
            and meta.get('config_sha256') == digest(config) and config['gene_ids'] == panel['gene_ids']
            and config['input_dim'] == card['feature_width'] and config['seed'] == card['model_seed']
            and config['dtype'] == 'float64' and config['reference_quality_features'] == ['max_cosine', 'normalized_entropy']
            and meta['expected_feature_identity'] == card['feature_basis_identity'], 'Legacy softplus config/basis differs')
    require(meta['flags'] == dict(reference_enabled=False, joint_training_enabled=False), 'Legacy softplus flags differ')
    require(meta['conventions'] == dict(features='declared_shared_H_basis_recipe_no_query_RNA',
            support='fixed_nonnegative_COO_W_row_mass_positive', output='native_observed_gene_expression_mean_W_times_atomic_m',
            preprocessing='caller_supplies_declared_H_basis_or_reconstructs_lawful_transform_separately'), 'Legacy softplus conventions differ')
    expected = {'src/virtualst/fused_native_v001/' + name for name in
                ('__init__.py', 'contracts.py', 'joint.py', 'model.py', 'persistence.py', 'reference.py', 'training.py')}
    _source_closure(meta, card, expected, old=True)
    bank = meta['bank']
    _identity(bank)
    require(bank.get('schema') == 'virtualst.fused_native_reference_bank.v001' and bank.get('gene_ids') == panel['gene_ids']
            and bank.get('fitted_case_ids') == list(FIT)
            and bank.get('fitted_patient_ids') == [bycase[c]['patient_id'] for c in FIT]
            and bank.get('feature_identities') == [card['feature_basis_identity']], 'Legacy bank final fit ancestry differs')
    rows = [(c, bycase[c]['patient_id'], s) for c in FIT for s in plans[c]['support_ids']]
    require(list(zip(bank.get('case_ids', []), bank.get('patient_ids', []), bank.get('support_ids', []))) == rows,
            'Legacy bank row ancestry differs')
    require(bank.get('normalization') == 'patient_equal_observed_mean_native_count_per_support_mass_then_ratio_minus_one'
            and bank.get('patient_exclusion') == 'refit_scale_and_values_using_only_other_patient_groups'
            and bank.get('support_convention') == 'fixed_nonnegative_COO_W_row_mass_positive'
            and bank.get('storage_limits') == dict(max_patients=64, max_excluded_elements=20000000)
            and _number(bank.get('epsilon'), 'bank epsilon') > 0, 'Legacy bank conventions differ')
    n, g, d = len(rows), len(panel['gene_ids']), card['feature_width']
    h, r, q = (config[x] for x in ('hidden', 'shared_rank', 'latent_dim'))
    require(all(type(x) is int and x > 0 for x in (h, r, q)) and h <= 1024 and r <= 256 and q <= 32,
            'Bounded legacy softplus dimensions required')
    model_shapes = {'shared_mean_factor': (r, g), 'mean_bias': (g,), 'residual_logit': (g,),
        'reference_mean_weight': (g,), 'reference_mean_bias': (g,), 'reference_loading_weight': (g, q),
        'reference_loading_bias': (g, q), 'image_adapter.weight': (h, d), 'image_adapter.bias': (h,),
        'shared_programs.weight': (r, h), 'shared_programs.bias': (r,), 'gene_residual.weight': (g, h),
        'gene_residual.bias': (g,), 'key_projection.weight': (h, d), 'reference_gate.weight': (1, h + 2),
        'reference_gate.bias': (1,), 'loading_head.weight': (g * q, h), 'loading_head.bias': (g * q,)}
    shapes = {'model.' + key: shape for key, shape in model_shapes.items()}
    bank_shapes = {'base_keys': (n, d), 'values': (n, g), 'value_mask': (n, g), 'gene_scale': (g,)}
    for index, patient in enumerate(bank['fitted_patient_ids']):
        count = n - bank['patient_ids'].count(patient)
        bank_shapes['excluded_%04d_values' % index] = (count, g)
        bank_shapes['excluded_%04d_gene_scale' % index] = (g,)
    require(set(bank.get('tensors', {})) == set(bank_shapes), 'Exact legacy bank tensor manifest required')
    shapes.update({'bank.' + key: shape for key, shape in bank_shapes.items()})
    require(set(arrays) == set(shapes) and all(arrays[key].shape == shape for key, shape in shapes.items()),
            'Exact legacy predictor numeric shapes required')
    for key, array in arrays.items():
        require(array.dtype == (np.bool_ if key == 'bank.value_mask' else np.float64), 'Legacy predictor numeric dtype differs')
        if key.startswith('bank.'):
            require(bank['tensors'][key[5:]] == dict(shape=list(array.shape), dtype=str(array.dtype),
                    sha256=sha256(np.ascontiguousarray(array).tobytes()).hexdigest()), 'Legacy bank content digest differs')
            if key.endswith('gene_scale'):
                require(np.all(array > 0), 'Positive legacy fitting gene scale required')
    require(np.all(arrays['bank.values'][~arrays['bank.value_mask']] == 0), 'Legacy missing bank entries differ')
    for index, patient in enumerate(bank['fitted_patient_ids']):
        allowed = np.asarray(bank['patient_ids']) != patient
        require(np.all(arrays['bank.excluded_%04d_values' % index][~arrays['bank.value_mask'][allowed]] == 0),
                'Legacy missing excluded bank entries differ')


def _report(core, arm, train, panel, card, bycase, union):
    if arm != 'softplus_direct':
        return _transfer_report(core, arm, train, panel, card, bycase, union)
    require(core.get('case_ids') == train and core.get('gene_ids') == panel['gene_ids']
            and core.get('patient_ids') == [bycase[c]['patient_id'] for c in train]
            and core.get('expected_feature_identity') == card['feature_basis_identity']
            and core.get('latest_finite_state') is True, 'Legacy source fit ancestry/finite state differs')
    config = card['configurations'][arm]
    require(core.get('control') == config['control'] and core.get('seed') == card['model_seed']
            and core.get('max_steps') == config['max_steps'] and core.get('reference_enabled') is False
            and core.get('joint_training_enabled') is False and core.get('posterior_saved_for_deployment') is False,
            'Legacy source fixed configuration/flags differ')
    names = ('optimizer_attempts', 'optimizer_executed', 'optimizer_committed', 'model_constructions',
             'bank_constructions', 'reference_bank_constructions', 'posterior_constructions', 'posterior_count')
    require(all(type(core.get(k)) is int and core[k] >= 0 for k in names), 'Explicit legacy source counters required')
    require(core['optimizer_committed'] <= core['optimizer_executed'] <= core['optimizer_attempts'] <= config['max_steps']
            and core['model_constructions'] == core['bank_constructions'] == core['reference_bank_constructions'] == 1
            and core['posterior_constructions'] == core['posterior_count'] == 0, 'Legacy optimizer/construction counter order differs')
    require(isinstance(core.get('history'), list)
            and sum(item.get('committed') is True for item in core['history']) == core['optimizer_committed'],
            'Legacy committed transaction receipts differ')
    # History also has pre-step/rollback semantics; its length is deliberately NOT
    # equated to Adam calls. The three actual call counters govern their own units.
    units = dict(optimizer_attempts='optimizer.step calls begun', optimizer_executed='optimizer.step calls returned',
                 optimizer_committed='finite unexpired optimizer proposals committed', model_constructions='FusionModel constructors',
                 bank_constructions='ReferenceBank constructors', reference_bank_constructions='ReferenceBank constructors alias',
                 posterior_constructions='variational posterior constructors', posterior_count='variational posterior objects')
    return dict(engine='softplus_adam', source_schema='legacy_fused_native_fit_report_unmodified',
                counters={key: core[key] for key in names}, cost_units=units,
                elapsed_seconds=_number(core.get('elapsed_seconds'), 'legacy fit seconds'),
                unknown_diagnostics={'native_transfer_counters': 'Not applicable to legacy softplus engine'})


def _final_model_report(metadata, report, arm):
    if arm == 'softplus_direct':
        require(metadata['bank']['identity'] == report.get('reference_bank_identity'), 'Final legacy bank/source report differs')
    else:
        _transfer_final_report(metadata, report)


def _transfer_model(meta, arrays, card, panel, plans, bycase, arm, contexts):
    require(set(meta) == {'schema', 'config', 'config_sha256', 'preprocessor', 'panel', 'conventions',
            'source_pins', 'ancestry', 'training_metadata', 'arrays', 'archive', 'identity'}
            and meta.get('schema') == 'virtualst.native_transfer.h_only.v001', 'Explicit composed-transfer deployment schema required')
    _identity(meta)
    config = meta.get('config', {})
    require(set(config) == {'input_dim', 'gene_ids', 'beta_between', 'beta_within', 'mode', 'dtype'}
            and meta.get('config_sha256') == digest(config) and config['input_dim'] == card['feature_width']
            and config['gene_ids'] == panel['gene_ids'] and config['mode'] == MODES[arm] and config['dtype'] == 'float64',
            'Transfer predictor config/panel/mode differs')
    require(all(.25 <= _number(config[k], k) <= 4 for k in ('beta_between', 'beta_within')),
            'Transfer predictor beta bounds differ')
    require(arm != 'span_ridge' or config['beta_between'] == config['beta_within'] == 1., 'Fixed ridge unit betas required')
    require(meta['conventions'] == dict(input='frozen_H_native_COO_positive_mass_and_explicit_fixed_context',
            output='expected_observed_native_count', prediction='relu(native_mass_times_q_plus_native_design_times_composed_B)',
            relu_derivative_at_zero=0, query_nuisance=False, positive_atomic_field=False, arbitrary_support_additivity=False,
            normalization=NORMALIZATION, context_rule=CONTEXT_RULE), 'Transfer native-only conventions differ')
    expected = {'src/virtualst/__init__.py', *('src/virtualst/native_transfer_v001/' + name for name in
        ('__init__.py', 'context.py', 'preprocessing.py', 'solver.py', 'model.py', 'training.py', 'persistence.py')),
        *('src/virtualst/fused_native_v001/' + name for name in
        ('__init__.py', 'contracts.py', 'model.py', 'reference.py', 'persistence.py'))}
    _source_closure(meta, card, expected)
    pp = meta.get('preprocessor')
    _identity(pp)
    require(set(pp) == {'schema', 'input_dim', 'feature_identity', 'dtype', 'context_size', 'context_seed',
            'context_rule', 'normalization', 'case_ids', 'patient_ids', 'context_identities', 'between', 'within',
            'arrays', 'construction_costs', 'identity'} and pp.get('schema') == 'virtualst.native_transfer.preprocessing.v001'
            and pp['input_dim'] == card['feature_width'] and pp['feature_identity'] == card['feature_basis_identity']
            and pp['dtype'] == 'float64' and pp['context_size'] == card['context_size'] and pp['context_seed'] == card['model_seed']
            and pp['case_ids'] == list(FIT) and pp['patient_ids'] == [bycase[c]['patient_id'] for c in FIT]
            and pp['context_identities'] == [contexts[c]['identity'] for c in FIT]
            and pp['context_rule'] == CONTEXT_RULE and pp['normalization'] == NORMALIZATION,
            'Final transfer preprocessing ancestry/protocol differs')
    require(meta['panel'] == panel, 'Final transfer T-only panel differs')
    shapes = {'preprocessor.mbar': (card['feature_width'],), 'preprocessor.between_scale': (), 'preprocessor.within_scale': ()}
    for branch, rows in (('between', len(FIT)), ('within', len(FIT) * card['context_size'])):
        report = pp[branch]
        require(set(report) == {'shape', 'rank', 'tolerance', 'singular_values', 'borderline_indices', 'borderline_rule', 'retention_rule'}
                and report['shape'] == [rows, card['feature_width']], 'Transfer SVD input shape/schema differs')
        singular = arrays['preprocessor.' + branch + '_singular_values']
        require(singular.shape == (min(rows, card['feature_width']),) and np.all(singular >= 0)
                and np.all(singular[:-1] >= singular[1:]), 'Transfer singular-value ordering differs')
        tolerance = max(rows, card['feature_width']) * np.finfo(np.float64).eps * float(singular[0])
        rank = int((singular > tolerance).sum())
        border = [] if tolerance == 0 else np.flatnonzero((singular >= tolerance / 2) & (singular <= tolerance * 2)).tolist()
        require(report['rank'] == rank and report['tolerance'] == tolerance and report['singular_values'] == singular.tolist()
                and report['borderline_indices'] == border and report['borderline_rule'] == '[threshold/2,2*threshold],diagnostic_only'
                and report['retention_rule'] == 'singular_value_strictly_greater_than_threshold', 'Fixed complete-span SVD rule differs')
        shapes['preprocessor.' + branch + '_basis'] = (card['feature_width'], rank)
        shapes['preprocessor.' + branch + '_singular_values'] = singular.shape
        basis = arrays['preprocessor.' + branch + '_basis']
        require(basis.shape == shapes['preprocessor.' + branch + '_basis'], 'Transfer basis shape differs')
        scale = arrays['preprocessor.' + branch + '_scale']
        require(scale.shape == () and (float(scale) > 0 if rank else float(scale) == 0), 'Transfer RMS/empty-branch scale differs')
        _equal_numbers(float(scale), float(np.sqrt(np.square(singular).sum() / rows)) if rank else 0., 'Transfer branch RMS')
        if rank:
            require(np.allclose(basis.T @ basis, np.eye(rank), rtol=1e-10, atol=1e-10)
                    and np.all(basis[np.abs(basis).argmax(axis=0), np.arange(rank)] > 0), 'Transfer basis orthogonality/sign differs')
    k = 1 + pp['between']['rank'] + pp['within']['rank']
    shapes.update({'model.q': (len(panel['gene_ids']),), 'model.coefficients': (k, len(panel['gene_ids'])), 'model.betas': (2,)})
    require(set(arrays) == set(shapes) and all(a.shape == shapes[name] and a.dtype == np.float64 for name, a in arrays.items()),
            'Exact transfer predictor arrays/shapes required; training D/L/targets/optimizer forbidden')
    require(np.linalg.norm(arrays['preprocessor.mbar']) <= 1 + 1e-10 and np.all(arrays['model.q'] >= 0)
            and arrays['model.betas'].tolist() == [config['beta_between'], config['beta_within']], 'Transfer anchor/beta/mean numerical contract differs')
    require(set(pp['arrays']) == {name[13:] for name in arrays if name.startswith('preprocessor.')}, 'Exact preprocessing array records required')
    for name, record in pp['arrays'].items():
        a = arrays['preprocessor.' + name]
        require(record == dict(shape=list(a.shape), dtype='float64', sha256=sha256(a.tobytes(order='C')).hexdigest()),
                'Transfer preprocessing array digest differs')
    require(isinstance(pp['construction_costs'], dict) and all(type(v) is int and v >= 0 for v in pp['construction_costs'].values()),
            'Transfer preprocessing costs must be explicit integers')
    training = meta.get('training_metadata')
    require(isinstance(training, dict) and set(training) == {'status', 'mode', 'geometry', 'panel_metadata', 'training_case_ids',
            'training_patient_ids', 'context_identities', 'owned_gene_union_identity', 'final_head_theta_identity'}
            and training['status'] == 'COMPLETE' and training['mode'] == MODES[arm]
            and training['geometry'] == ('identity' if arm == 'span_ridge' else 'learned')
            and training['panel_metadata'] == panel and training['training_case_ids'] == list(FIT)
            and training['training_patient_ids'] == pp['patient_ids'] and training['context_identities'] == pp['context_identities']
            and _sha(training['owned_gene_union_identity']) and _sha(training['final_head_theta_identity']),
            'Bounded final transfer training provenance differs')


def _transfer_final_report(metadata, report):
    training = metadata['training_metadata']
    require(metadata['preprocessor']['identity'] == report['boundaries'][0]['preprocessing_identity']
            and training['owned_gene_union_identity'] == report['owned_gene_union_identity']
            and training['final_head_theta_identity'] == report['final_head_theta_identity'] == report['final_theta_identity']
            and training['panel_metadata'] == report['final_panel'], 'Exported transfer final head/accepted theta differs')
    for key in ('beta_between', 'beta_within'):
        _equal_numbers(metadata['config'][key], report['final_scalars'][key], 'Exported final transfer ' + key)


TRANSFER_COUNTERS = ('wrapper_fit_calls', 'context_calls', 'support_aggregation_calls', 'panel_calls',
    'boundary_calls', 'preprocessing_calls', 'preprocessing_svd_calls', 'core_solve_calls', 'core_solve_returns',
    'core_solve_failures', 'local_cholesky_factorizations_completed', 'shared_cholesky_factorizations_completed',
    'objective_evaluations', 'gradient_evaluations', 'autograd_backward_calls', 'trial_evaluations', 'projection_svds',
    'accepted_proposals', 'rejected_proposals', 'expired_proposals', 'expired_objectives', 'expired_final_heads',
    'final_head_calls', 'final_compositions', 'model_constructions', 'initialization_svds', 'initialization_qrs',
    'geometry_eigendecompositions', 'native_risk_evaluations', 'geometry_gram_products', 'geometry_covariance_products')


def _costs(value, units, name, *, expected=None):
    require(isinstance(value, dict) and value and isinstance(units, dict)
            and (expected is None or set(value) == set(expected))
            and all(type(count) is int and count >= 0 and isinstance(units.get(key), str) and units[key]
                    for key, count in value.items()), 'Explicit counter values/units required: ' + name)


def _transfer_report(core, arm, train, panel, card, bycase, union):
    require(core.get('schema') == 'virtualst.native_transfer.fit.v001' and core.get('status') == 'COMPLETE'
            and core.get('mode') == MODES[arm] and core.get('geometry') == ('identity' if arm == 'span_ridge' else 'learned')
            and core.get('seed') == card['model_seed'] and core.get('training_case_ids') == train
            and core.get('training_patient_ids') == [bycase[c]['patient_id'] for c in train]
            and core.get('panel_size') == card['panel']['size'] and core.get('context_size') == card['context_size']
            and core.get('max_steps') == card['configurations'][arm]['max_steps']
            and core.get('all_fitting_gene_union_identity') == union, 'Transfer source fit ancestry/configuration differs')
    require(core.get('final_reserve_seconds_requested') == card['configurations'][arm]['final_reserve_seconds']
            and core.get('geometry') == card['configurations'][arm]['geometry'], 'Explicit transfer geometry/final reserve differs')
    genes = core.get('all_fitting_gene_ids')
    _ordered_ids(genes, 'full permitted fitting gene union')
    require(genes == sorted(genes) and digest(genes) == union and core.get('final_panel') == panel,
            'Transfer full fitting gene union/final T-only panel differs')
    require(core.get('final_head_complete') is True and core.get('final_predictor_complete') is True
            and core.get('deadline_met') is True and core.get('deployment_nuisance') is False
            and core.get('backbone_adapted') is False and core.get('output_units') == 'expected_observed_native_count',
            'Complete unexpired H-only native transfer predictor required')
    require(_number(core.get('elapsed_seconds'), 'transfer fit seconds') < _number(core.get('seconds'), 'transfer seconds limit')
            and core['seconds'] == card['fit']['seconds'] - 2., 'Transfer deadline/finite fit budget differs')
    require(core.get('scalar_bounds') == dict(beta=[.25, 4.], ridge=[.01, 10.], nuisance_ridge=[.01, 10.])
            and core.get('loading_spectral_bound') == 2. and core.get('eta') == .1
            and core.get('halving_trials') == 6 and core.get('armijo') == 1e-4, 'Fixed outer algorithm controls differ')
    contexts = core.get('contexts')
    require(isinstance(contexts, list) and [c.get('case_id') for c in contexts] == train, 'Transfer context training boundary differs')
    for context in contexts:
        _identity(context)
    episodes = core.get('episode_panels')
    require(isinstance(episodes, list) and len(episodes) == (0 if arm == 'span_ridge' else len(train)), 'Exact internal patient-excluded panels required')
    panels = {panel['identity']: panel}
    for episode, query in zip(episodes, train):
        support = [c for c in train if c != query]
        require(episode.get('query_case_id') == query and episode.get('query_patient_id') == bycase[query]['patient_id']
                and episode.get('training_case_ids') == support
                and episode.get('training_patient_ids') == [bycase[c]['patient_id'] for c in support]
                and episode.get('preprocessing_fitted') is (arm == 'patient_meta'), 'Excluded-patient internal episode ancestry differs')
        _check_panel(episode.get('panel_metadata'), support, card, bycase)
        ep = episode['panel_metadata']
        require(panels.setdefault(ep['identity'], ep) == ep, 'Internal panel identity reuse differs')
    owned = sorted({g for p in panels.values() for g in p['gene_ids']})
    require(core.get('owned_gene_ids') == owned and core.get('owned_gene_union_identity') == digest(owned)
            and set(owned).issubset(genes), 'Owned episode/final gene union differs')
    initialization = core.get('initialization', {})
    require(initialization.get('restricted_rows_reorthogonalized') is False, 'Episode loading rows must not be re-QR fitted')
    if arm == 'span_ridge':
        require(initialization == dict(protocol='identity', rank=0, restricted_rows_reorthogonalized=False), 'Fixed ridge identity initialization differs')
    else:
        require(initialization.get('hash_protocol') == 'native-transfer-L-v001' and initialization.get('seed') == card['model_seed']
                and initialization.get('gene_order') == owned and initialization.get('rank') == 4
                and initialization.get('qr_positive_diagonal') is True, 'Deterministic whole-union QR initialization differs')
    boundaries = core.get('boundaries')
    expected = [train] + ([[c for c in train if c != query] for query in train] if arm == 'patient_meta' else [])
    require(isinstance(boundaries, list) and len(boundaries) == len(expected), 'Exact fitted preprocessing boundaries required')
    boundary_map = {}
    for boundary, support in zip(boundaries, expected):
        require(boundary.get('schema') == 'virtualst.native_transfer.boundary.v001'
                and boundary.get('case_ids') == support and boundary.get('patient_ids') == [bycase[c]['patient_id'] for c in support]
                and boundary.get('panel_identity') in panels and panels[boundary['panel_identity']]['training_case_ids'] == support
                and boundary.get('gene_ids') == panels[boundary['panel_identity']]['gene_ids']
                and _sha(boundary.get('preprocessing_identity')), 'Panel/q/span/head boundary ancestry differs')
        inventory = boundary.get('full_assay_inventory')
        _identity(inventory)
        require(inventory.get('schema') == 'virtualst.native_transfer.full_assay_inventory.v001'
                and inventory.get('gene_ids') == genes and inventory.get('training_case_ids') == support
                and inventory.get('array_widths') == [len(genes)] * len(support)
                and inventory.get('missing_rule') == 'NaN/False_only;observed_zero_is_observed', 'Full permitted assay inventory differs')
        _costs(boundary.get('costs'), boundary.get('cost_units'), 'boundary preparation')
        require(boundary.get('row_shape', [])[0] == len(support) * card['context_size'], 'Boundary row units differ')
        boundary_map[boundary['panel_identity']] = boundary
    costs, units = core.get('costs'), core.get('cost_units')
    _costs(costs, units, 'transfer wrapper', expected=TRANSFER_COUNTERS)
    require(costs['wrapper_fit_calls'] == costs['final_head_calls'] == costs['final_compositions'] == costs['model_constructions'] == 1
            and costs['context_calls'] == len(train) and costs['boundary_calls'] == len(boundaries)
            and costs['preprocessing_calls'] == len(boundaries) and costs['preprocessing_svd_calls'] == 2 * len(boundaries)
            and costs['panel_calls'] == 1 + len(episodes), 'Transfer preparation/final predictor call units differ')
    records = core.get('core_solve_records')
    require(isinstance(records, list) and len(records) == costs['core_solve_calls'], 'Core invocation receipts differ')
    returned, failed, local, shared = 0, 0, 0, 0
    for record in records:
        identity = record.get('panel_identity')
        require(identity in boundary_map and record.get('boundary_case_ids') == boundary_map[identity]['case_ids'], 'Nested head ancestry differs')
        _number(record.get('wall_seconds'), 'core solve seconds')
        if record.get('status') == 'RETURNED':
            returned += 1
            head, boundary = record.get('report', {}), boundary_map[identity]
            require(head.get('schema') == 'virtualst.native_transfer.hierarchical_solve.v001'
                    and head.get('gene_count') == len(boundary['gene_ids']) and head.get('rows') == boundary['row_shape'][0]
                    and head.get('features') == boundary['row_shape'][1]
                    and head.get('nuisance_columns') == (0 if arm == 'span_ridge' else len(boundary['case_ids']))
                    and head.get('program_columns') == (0 if arm == 'span_ridge' else 4)
                    and head.get('local_factorizations') == head['gene_count']
                    and head.get('shared_factorizations') == int(head['program_columns'] > 0)
                    and head.get('local_dimension') == head['features'] + head['nuisance_columns']
                    and head.get('shared_dimension') == head['features'] * head['program_columns']
                    and head.get('exact_linear_system_solves') is True and head.get('iterative_optimizer_steps') == 0,
                    'Exact nested head dimensions/factorization units differ')
            require(record.get('local_factorizations_completed') == head['local_factorizations']
                    and record.get('shared_factorizations_completed') == head['shared_factorizations'], 'Nested returned factor counts differ')
            for key in ('objective', 'stationarity_residual_norm', 'conditional_signed_objective_gap_upper', 'normalized_signed_gap_upper', 'elapsed_seconds'):
                _number(head.get(key), 'head ' + key)
            local += head['local_factorizations']
            shared += head['shared_factorizations']
        else:
            failed += 1
            require(record.get('status') == 'FAILED_PARTIAL_COUNTS_UNKNOWN'
                    and record.get('local_factorizations_completed') is None and record.get('shared_factorizations_completed') is None,
                    'Failed nested factorization counts must remain unknown')
    require(returned == costs['core_solve_returns'] and failed == costs['core_solve_failures']
            and returned + failed == costs['core_solve_calls'] and local == costs['local_cholesky_factorizations_completed']
            and shared == costs['shared_cholesky_factorizations_completed'], 'Returned nested core/factorization accounting differs')
    finals = [r for r in records if r.get('phase') == 'final_all_T_head']
    require(len(finals) == 1 and finals[0].get('status') == 'RETURNED' and finals[0]['report'] == core.get('final_head')
            and finals[0]['boundary_case_ids'] == train, 'Complete final all-T head receipt differs')
    trace = core.get('optimization_trace')
    require(isinstance(trace, list), 'Explicit outer transaction trace required')
    trials = [p for update in trace for p in update.get('trials', [])]
    require(len(trials) == costs['trial_evaluations'] and sum(p.get('status') == 'ACCEPTED' for p in trials) == costs['accepted_proposals']
            and sum(p.get('status') == 'EXPIRED_NO_COMMIT' for p in trials) == costs['expired_proposals']
            and sum(p.get('status') in ('REJECTED_ARMIJO', 'ZERO_PROJECTED_DIRECTION', 'FAILED_NO_COMMIT') for p in trials) == costs['rejected_proposals']
            and core.get('accepted_updates') == costs['accepted_proposals'], 'Projected transaction acceptance/expiry units differ')
    require(core.get('final_head_theta_identity') == core.get('final_theta_identity') and _sha(core.get('final_theta_identity')),
            'Latest verified theta/final head identity differs')
    require(core.get('autograd_backward_kernel_solve_counts') is None
            and isinstance(core.get('autograd_backward_kernel_solve_count_status'), str)
            and isinstance(core.get('partial_failed_core_factorization_counts'), str), 'Explicit unknown nested kernel/partial work required')
    return dict(engine='native_transfer', source_schema=core['schema'], counters=costs, cost_units=units,
                elapsed_seconds=core['elapsed_seconds'],
                unknown_diagnostics={k: core[k] for k in ('autograd_backward_kernel_solve_counts',
                    'autograd_backward_kernel_solve_count_status', 'partial_failed_core_factorization_counts')},
                nested_head_units=dict(local_factorizations='returned gene-local SPD factors', shared_factorizations='returned shared SPD factors',
                    iterative_optimizer_steps='iterative optimizer updates inside exact linear core; zero for this schema'))


def _events(root, card, reports, models, features, contexts, seal, original):
    path = _path(root, 'events.jsonl')
    require(path.is_file() and path.stat().st_size <= 32 * 1024**2, 'Missing/oversized event ledger')
    events = [_loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    seq, elapsed = -1, -1.
    for event in events:
        require(isinstance(event, dict) and type(event.get('seq')) is int and event['seq'] > seq
                and _number(event.get('elapsed_s'), 'event elapsed') >= elapsed
                and isinstance(event.get('event'), str), 'Event sequence/time differs')
        seq, elapsed = event['seq'], event['elapsed_s']
    def named(name):
        return [(i, e) for i, e in enumerate(events) if e['event'] == name]
    starts, returns = named('FIT_STARTED'), named('FIT_RETURNED')
    require(len(starts) == len(returns) == 20 and {e.get('fit_id') for _, e in starts} == set(reports)
            and {e.get('fit_id') for _, e in returns} == set(reports), 'Exact20 wrapper fit events required')
    for fit_id, wrapper in reports.items():
        si, start = next((i, e) for i, e in starts if e['fit_id'] == fit_id)
        ri, returned = next((i, e) for i, e in returns if e['fit_id'] == fit_id)
        require(si < ri and all(start.get(k) == wrapper[k] for k in
                ('arm_id', 'engine', 'held_case_id', 'train_case_ids', 'all_fitting_gene_union_identity'))
                and start.get('panel_identity') == wrapper['final_panel_identity']
                and returned.get('arm_id') == wrapper['arm_id']
                and returned.get('report_path') == 'fit_runs/' + fit_id + '.json'
                and returned.get('status') == wrapper['report']['status'], 'Fit event/report ancestry differs')
    saved, seals = named('PREDICTION_SAVED'), named('PREDICTION_SEALED')
    keys = {a + '/' + c for a in ARMS for c in HELD}
    require(len(saved) == 16 and len(seals) == 1 and seals[0][1].get('seal_identity') == seal['identity']
            and {e.get('arm_id', '') + '/' + e.get('case_id', '') for _, e in saved} == keys
            and max(i for i, _ in returns) < min(i for i, _ in saved)
            and max(i for i, _ in saved) < seals[0][0], 'All20fits then16predictions then one seal required')
    for _, event in saved:
        key = event['arm_id'] + '/' + event['case_id']
        require(_pin(root, event.get('pin'), original) == _pin(root, seal['predictions'][key], original),
                'Prediction event/seal pin differs')
    reloads = named('DEPLOYMENT_MODEL_RELOADED')
    require(len(reloads) == 4 and {e.get('arm_id') for _, e in reloads} == set(ARMS), 'Four deployment reload events required')
    for index, event in reloads:
        require(event.get('model_identity') == models[event['arm_id']]['identity']
                and max(i for i, _ in returns) < index < min(i for i, e in saved if e['arm_id'] == event['arm_id']),
                'Model reload identity/order differs')
    feature_reads = [(i, e) for i, e in named('PINNED_INPUT_READ') if e.get('kind') == 'features']
    selection_reads = [(i, e) for i, e in named('PINNED_INPUT_READ') if e.get('kind') == 'selection']
    ready, context_ready = named('CACHED_H_FEATURE_READY'), named('H_ONLY_CONTEXT_READY')
    require(len(feature_reads) == len(ready) == len(context_ready) == 8
            and all({e.get('case_id') for _, e in group} == set(FIT + HELD)
                    for group in (feature_reads, ready, context_ready)), 'Eight H/cache/context events required')
    require(not [e for _, e in named('PINNED_INPUT_READ') if e.get('kind') == 'image'], 'Unexpected original image read')
    require(len(selection_reads) == 8 and {e.get('case_id') for _, e in selection_reads} == set(FIT + HELD)
            and max(i for i, _ in selection_reads) < min(i for i, _ in feature_reads)
            and all(e.get('kind') in ('selection', 'features', 'counts') for _, e in named('PINNED_INPUT_READ')),
            'Exactly eight selection reads and declared input kinds required')
    reads = [(i, e) for i, e in named('PINNED_INPUT_READ') if e.get('kind') == 'counts']
    traversals = named('COUNT_GZIP_TRAVERSAL')
    require(len(reads) == len(traversals) == 8 and all({e.get('case_id') for _, e in group} == set(FIT + HELD)
            for group in (reads, traversals)), 'Exactly one original read/traversal per case required')
    bycase = {c['case_id']: c for c in card['cases']}
    for case in FIT + HELD:
        _, selection = next((i, e) for i, e in selection_reads if e['case_id'] == case)
        require(selection.get('bytes') == bycase[case]['selection']['bytes']
                and selection.get('sha256') == bycase[case]['selection']['sha256'], 'Selection input pin differs')
        hi, he = next((i, e) for i, e in feature_reads if e['case_id'] == case)
        ci, ce = next((i, e) for i, e in ready if e['case_id'] == case)
        xi, xe = next((i, e) for i, e in context_ready if e['case_id'] == case)
        require(he.get('bytes') == bycase[case]['features']['bytes']
                and he.get('sha256') == bycase[case]['features']['sha256']
                and _pin(root, ce.get('pin')) == root / 'features' / (case + '.npz')
                and hi < ci < xi < min(i for i, _ in starts)
                and xe.get('context_identity') == digest(contexts[case]), 'H/cache/context provenance differs')
        ri, re = next((i, e) for i, e in reads if e['case_id'] == case)
        ti, te = next((i, e) for i, e in traversals if e['case_id'] == case)
        require(re.get('bytes') == bycase[case]['counts']['bytes']
                and re.get('sha256') == bycase[case]['counts']['sha256']
                and te.get('role') == bycase[case]['role'] and ri < ti
                and max(i for i, _ in context_ready) < ri, 'Count/context source/order differs')
        require(ri > seals[0][0] if case in HELD else ti < min(i for i, _ in starts),
                'Held-before-seal or fit-after-start RNA read')
    truth_events = named('HELD_TRUTH_SAVED')
    require(len(truth_events) == 4 and {e.get('case_id') for _, e in truth_events} == set(HELD), 'Four held truth events required')
    for index, event in truth_events:
        require(index > next(i for i, e in traversals if e['case_id'] == event['case_id'])
                and _pin(root, event.get('pin')) == root / 'truth' / (event['case_id'] + '.npz'), 'Truth save order/pin differs')
    results = named('RESULT_SAVED')
    require(len(results) == 1 and results[0][0] > max(i for i, _ in truth_events)
            and results[0][1].get('status') == 'COMPLETE', 'One complete result after truths required')
    diagnostic = named('DIAGNOSTIC_FOLD_SCORED')
    require(len(diagnostic) == 16 and {(e.get('arm_id'), e.get('held_case_id')) for _, e in diagnostic}
            == {(a, c) for a in ARMS for c in FIT}, 'Sixteen diagnostic fold score events required')
    for index, event in diagnostic:
        fit_id = event['arm_id'] + '__' + event['held_case_id']
        require(index > next(i for i, e in returns if e['fit_id'] == fit_id), 'Diagnostic scored before fit return')
    return len(events)


def _fits(root, card, bycase, panel, models, *, mode, contexts=None):
    diagnostics = _json(_path(root, 'diagnostic_folds.json'))
    require(diagnostics.get('purpose') == 'Diagnostics only; no arm/config selection'
            and set(diagnostics.get('by_arm', {})) == set(ARMS), 'Fixed diagnostic-only fold receipt required')
    expected, panels = {}, {panel['identity']: panel}
    for arm in ARMS:
        folds = diagnostics['by_arm'][arm]
        require(isinstance(folds, list) and [f.get('held_case_id') for f in folds] == list(FIT), 'Four ordered LOPO folds per arm required')
        for fold in folds:
            held = fold['held_case_id']
            train = [c for c in FIT if c != held]
            require(fold.get('train_case_ids') == train, 'Outer diagnostic held patient leaked into train boundary')
            _check_panel(fold.get('panel'), train, card, bycase)
            value = fold['panel']
            require(panels.setdefault(value['identity'], value) == value, 'Reused panel identity differs')
            require(type(fold.get('n_observed')) is int and fold['n_observed'] > 0, 'Diagnostic observed count required')
            _equal_numbers(fold.get('sse'), _number(fold.get('mse'), 'diagnostic MSE') * fold['n_observed'], 'Diagnostic SSE/MSE')
            path = fold.get('fit_report_path')
            require(path not in expected, 'Repeated diagnostic report')
            expected[path] = (arm, held, train, value)
        path = models[arm].get('final_fit_report')
        require(path not in expected, 'Repeated final report')
        expected[path] = (arm, None, list(FIT), panel)
    require(len(expected) == 20 and len(panels) == 5
            and {tuple(p['training_case_ids']) for p in panels.values()} ==
            {tuple(FIT), *(tuple(c for c in FIT if c != h) for h in FIT)}, '20 wrappers/five shared root panels required')
    reports, unions, source_costs = {}, {}, {}
    for path, (arm, held, train, fit_panel) in expected.items():
        fit_id = arm + '__' + (held or 'final')
        require(path == 'fit_runs/' + fit_id + '.json', 'Canonical wrapper path required')
        wrapper = _json(_path(root, path))
        require(wrapper.get('fit_id') == fit_id and wrapper.get('card_id') == card['card_id']
                and wrapper.get('arm_id') == arm and wrapper.get('engine') == ENGINES[arm]
                and wrapper.get('held_case_id') == held and wrapper.get('train_case_ids') == train
                and wrapper.get('final_panel_identity') == fit_panel['identity']
                and wrapper.get('configuration') == card['configurations'][arm]
                and _sha(wrapper.get('all_fitting_gene_union_identity')), 'Wrapper prospective boundary/configuration differs')
        union = wrapper['all_fitting_gene_union_identity']
        require(unions.setdefault(tuple(train), union) == union, 'Same train boundary gene union differs across arms')
        core = wrapper.get('report')
        require(isinstance(core, dict) and core, 'Unmodified source report required')
        require(isinstance(core.get('status'), str) and core['status']
                and core['status'] != 'NO_COMPLETE_PREDICTOR'
                and not any(s in core['status'].lower() for s in ('exception', 'nonfinite', 'failed')),
                'No admissible complete source predictor')
        if arm != 'softplus_direct' and contexts is not None:
            require(core.get('contexts') == [contexts[c] for c in train], 'Source/root fixed fitting contexts differ')
        source_costs[fit_id] = _report(core, arm, train, fit_panel, card, bycase, union)
        reports[fit_id] = wrapper
    require(set((root / 'fit_runs').glob('*.json')) == {_path(root, p) for p in expected}, 'Exactly20 saved fit reports required')
    for arm in ARMS:
        for fold in diagnostics['by_arm'][arm]:
            fit_id = arm + '__' + fold['held_case_id']
            require(reports[fit_id]['final_panel_identity'] == fold['panel']['identity'], 'Fold/wrapper panel differs')
    if contexts is not None:
        for held in (*FIT, None):
            suffix = '__' + (held or 'final')
            meta, erm = reports['patient_meta' + suffix]['report'], reports['hierarchical_erm' + suffix]['report']
            require(meta['owned_gene_ids'] == erm['owned_gene_ids'] and meta['initialization'] == erm['initialization'],
                    'Matched meta/ERM owned panel union/initialization differs')
    summary = _json(_path(root, 'fitting_summary.json'))
    for key, value in dict(fit_started=20, fit_returned=20, selected_states=4, deployment_model_reloads=4,
                           root_panel_constructions=5, fitting_original_count_reads=4, held_original_count_reads=4,
                           scientific_fit_calls=20 if mode == 'actual' else 0).items():
        require(type(summary.get(key)) is int and summary[key] == value, 'Fitting summary boundary differs: ' + key)
    require(summary.get('wrapper_fits_by_arm') == {arm: 5 for arm in ARMS}
            and isinstance(summary.get('nested_cost_policy'), str) and summary['nested_cost_policy'],
            'Separate wrapper/nested accounting required')
    return reports, summary, source_costs


def verify(output_dir, *, mode='actual', original_output_root=None):
    require(mode in ('actual', 'constructed'), 'Explicit actual/constructed verification mode required')
    root = Path(output_dir).resolve(strict=True)
    require(root.is_dir(), 'Saved output directory required')
    read = lambda name: _json(_path(root, name))
    card = read('card.json')
    bycase = _card(card, mode)
    cid = card['card_id']
    require(read('owner_release.json') == dict(schema='virtualst.native_transfer.owner_release.v001', card_id=cid,
            source_digest=card['source_digest'], authority='D234', allowed_stage='one_finite_actual_micro', invocations=1),
            'Exact one-finite-invocation D234 release required')
    lease = read('lease.json')
    require(lease.get('card_id') == cid and type(lease.get('pid')) is int and lease['pid'] > 0
            and isinstance(lease.get('started_utc'), str) and lease['started_utc']
            and lease.get('reservation') == 'EXCLUSIVE_ONE_INVOCATION', 'Exclusive invocation lease required')
    final = read('finalresult.json')
    require(final.get('schema') == 'virtualst.native_transfer.result.v001' and final.get('status') == 'COMPLETE'
            and final.get('mode') == mode and final.get('card_id') == cid
            and final.get('source_digest') == card['source_digest'], 'Exact complete result/mode/card required')
    plans, contexts, features = _plans(root, card, bycase, final)
    panel = read('panel.json')
    _check_panel(panel, FIT, card, bycase)
    require(final.get('panel_identity') == panel['identity'], 'Final panel identity differs')
    models = final.get('models', {})
    require(set(models) == set(ARMS), 'Exactly four selected model manifests required')
    metadata = {arm: _model(root, arm, models[arm], card, panel, plans, bycase, contexts) for arm in ARMS}
    # Mode is passed independently; never add a key to the prospective card/hash.
    reports, summary, costs = _fits(root, card, bycase, panel, models, mode=mode, contexts=contexts)
    require(final.get('fitting_summary') == summary, 'Final fitting summary differs')
    for arm in ARMS:
        _final_model_report(metadata[arm], reports[arm + '__final']['report'], arm)
    anchor = metadata['span_ridge']
    for arm in ('hierarchical_erm', 'patient_meta'):
        require(metadata[arm]['preprocessor'] == anchor['preprocessor']
                and metadata[arm]['arrays']['model.q.npy'] == anchor['arrays']['model.q.npy'],
                'Matched final T-only preprocessing/q anchor differs')
    seal = read('prediction_seal.json')
    _identity(seal)
    require(seal.get('schema') == 'virtualst.fusion.prediction_seal.v001' and seal.get('card_id') == cid
            and set(seal.get('predictions', {})) == {a + '/' + c for a in ARMS for c in HELD}, 'Complete16 prediction seal required')
    predictions, paths = {}, set()
    nheld, ngenes = card['support_policy']['held'], len(panel['gene_ids'])
    for key, pin in seal['predictions'].items():
        arm, case = key.split('/')
        path = _pin(root, pin, original_output_root)
        require(path == root / 'predictions' / (arm + '__' + case + '.npz'), 'Canonical prediction path required')
        value = _npz(path, ('mean', 'support_ids', 'gene_ids', 'metadata_json'))
        mean, meta = value['mean'], value['metadata']
        require(mean.dtype == np.float64 and mean.shape == (nheld, ngenes)
                and np.isfinite(mean).all() and np.all(mean >= 0), 'Finite aligned native prediction required')
        require(value['support_ids'].tolist() == plans[case]['support_ids'] and value['gene_ids'].tolist() == panel['gene_ids'],
                'Prediction support/gene order differs')
        require(all(meta.get(k) == v for k, v in dict(schema='virtualst.native_transfer.prediction.v001', card_id=cid,
                arm_id=arm, case_id=case, model_identity=models[arm]['identity'], panel_identity=panel['identity'],
                feature_identity=features[case]['feature_identity'], feature_basis_identity=card['feature_basis_identity'],
                context_identity=digest(contexts[case]), units='expected_observed_native_count').items())
                and meta.get('backbone_adapted') is False, 'Prediction H-only ancestry differs')
        predictions[key] = mean
        paths.add(path)
    require(set((root / 'predictions').glob('*.npz')) == paths, 'Exactly16 saved predictions required')
    per_case, decompositions = [], {}
    for case in HELD:
        require(read('held_read_' + case + '.json') == dict(card_id=cid, case_id=case, seal_identity=seal['identity'],
                state='RESERVED_ONCE_BEFORE_ORIGINAL_READ'), 'Once-only held-read reservation differs')
        value = _npz(_path(root, 'truth/' + case + '.npz'), ('counts', 'observed', 'support_ids', 'gene_ids', 'metadata_json'))
        y, observed, meta = value['counts'], value['observed'], value['metadata']
        require(y.dtype == np.float64 and observed.dtype == np.bool_ and y.shape == observed.shape == (nheld, ngenes)
                and np.array_equal(np.isnan(y), ~observed) and np.isfinite(y[observed]).all()
                and np.all(y[observed] >= 0) and np.all(y[observed] == np.floor(y[observed]))
                and np.all(y[observed] <= 2**53) and observed.any(), 'Original native integer/missing truth differs')
        require(value['support_ids'].tolist() == plans[case]['support_ids'] and value['gene_ids'].tolist() == panel['gene_ids'],
                'Truth support/gene order differs')
        require(all(meta.get(k) == v for k, v in dict(schema='virtualst.native_transfer.truth.v001', card_id=cid,
                case_id=case, source_key=bycase[case]['source_key'], input_counts_sha256=bycase[case]['counts']['sha256'],
                seal_identity=seal['identity']).items()), 'Truth input/card/seal ancestry differs')
        mses, decompositions[case] = {}, {}
        for arm in ARMS:
            error = predictions[arm + '/' + case][observed] - y[observed]
            sse, n = float(np.dot(error, error)), int(observed.sum())
            mse = sse / n
            _number(sse, 'saved SSE')
            score = read('scores/' + arm + '__' + case + '.json')
            require(score.get('card_id') == cid and score.get('arm_id') == arm and score.get('case_id') == case
                    and type(score.get('n_observed')) is int and score['n_observed'] == n, 'Score/card/case binding differs')
            _equal_numbers(score.get('sse'), sse, 'Saved SSE')
            _equal_numbers(score.get('mse'), mse, 'Saved raw MSE')
            dec = decomposition(predictions[arm + '/' + case], y, observed)
            _check_decomposition(score.get('decomposition'), dec)
            mses[arm], decompositions[case][arm] = mse, dec
        per_case.append(dict(case_id=case, mse=mses))
    require({p.name for p in (root / 'truth').glob('*.npz')} == {c + '.npz' for c in HELD}
            and {p.name for p in root.glob('held_read_*.json')} == {'held_read_' + c + '.json' for c in HELD}
            and {p.name for p in (root / 'scores').glob('*.json')} == {a + '__' + c + '.json' for a in ARMS for c in HELD},
            'Exact4 truth/reservations and16 scores required')
    aggregate = read('aggregate.json')
    require(aggregate.get('card_id') == cid and [r.get('case_id') for r in aggregate.get('per_case', [])] == list(HELD),
            'Aggregate case order/card differs')
    for saved, computed in zip(aggregate['per_case'], per_case):
        require(set(saved.get('mse', {})) == set(ARMS), 'Aggregate arm set differs')
        for arm in ARMS:
            _equal_numbers(saved['mse'][arm], computed['mse'][arm], 'Aggregate raw MSE')
    _check_contrast(aggregate.get('primary'), contrast(per_case, 'patient_meta', 'softplus_direct', primary=True))
    comparisons = aggregate.get('comparisons', {})
    require(set(comparisons) == {'meta_vs_erm', 'meta_vs_ridge'}, 'Planned explanatory comparisons differ')
    for key, reference in (('meta_vs_erm', 'hierarchical_erm'), ('meta_vs_ridge', 'span_ridge')):
        _check_contrast(comparisons[key], contrast(per_case, 'patient_meta', reference))
    require(set(aggregate.get('residual_decomposition', {})) == set(HELD), 'All-case decomposition required')
    for case in HELD:
        require(set(aggregate['residual_decomposition'][case]) == set(ARMS), 'All-arm decomposition required')
        for arm in ARMS:
            _check_decomposition(aggregate['residual_decomposition'][case][arm], decompositions[case][arm])
    require(final.get('aggregate') == aggregate, 'Final aggregate differs')
    _scope(aggregate.get('scope'), card, mode)
    runtime = read('runtime.json')
    require(runtime == final.get('runtime') and runtime.get('card_id') == cid
            and runtime.get('new_base_model_constructions') == 0 and runtime.get('new_image_decodes') == 0
            and runtime.get('pure_H_cache_parent') == card.get('cache_parent')
            and isinstance(card.get('cache_parent'), dict) and bool(card['cache_parent']), 'Runtime/cache/new-work provenance differs')
    for key, cap in (('elapsed_seconds', 'wall_seconds'), ('own_RSS_peak_bytes', 'RSS_bytes'), ('cuda_peak_allocated_bytes', 'GPU_bytes')):
        require(_number(runtime.get(key), key) <= card['limits'][cap], 'Runtime cap exceeded: ' + key)
    if mode == 'actual':
        require(runtime.get('python') == '3.12.5' and runtime.get('torch') == '2.6.0+cu124', 'Exact actual runtime required')
        _supervisor(read('supervisor_result.json'), card)
    events = _events(root, card, reports, models, features, contexts, seal, original_output_root)
    return dict(schema='virtualst.native_transfer.saved_verification.v001', status='PASS', mode=mode,
                card_id=cid, source_digest=card['source_digest'], saved_fit_reports_verified=20,
                models_verified=4, predictions_verified=16, truths_verified=4, root_panels_verified=5,
                saved_feature_pins_verified=8, contexts_verified=8, events_verified=events,
                original_inputs_opened=0, H_caches_decoded=0, pretrained_weights_opened=0, models_constructed=0, fits=0,
                scientific_confirmation=False, primary=aggregate['primary'], comparisons=comparisons,
                per_case=per_case, residual_decomposition=decompositions, fitting_summary=summary,
                source_reported_costs_by_fit=costs,
                limitation='Saved consistency only; no independently observed conduct or scientific confirmation.')


def _scope(scope, card, mode):
    allowed = ('HER2ST_one_repeatedly_adaptive_cohort',) if mode == 'actual' else ('invented_computational_fixture', 'HER2ST_one_repeatedly_adaptive_cohort')
    require(scope == card.get('scientific_scope') and isinstance(scope, dict) and scope.get('cohort') in allowed
            and scope.get('fit_cases') == list(FIT) and scope.get('held_cases') == list(HELD)
            and scope.get('fit_supports') == card['support_policy']['fit']
            and scope.get('score_supports') == card['support_policy']['held'] and scope.get('genes') == card['panel']['size'],
            'Prospective adaptive sampled-support scope differs')
    require(all(scope.get(k) is False for k in ('independent_confirmation', 'full_pixel_adaptation',
            'fine_resolution_truth', 'data_efficiency_curve', 'joint_auxiliary_fitted')), 'Unsupported scientific scope claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', '--output', dest='output_dir', required=True)
    parser.add_argument('--mode', choices=('actual', 'constructed'), default='actual')
    parser.add_argument('--original-output-root')
    args = parser.parse_args()
    try:
        result = verify(args.output_dir, mode=args.mode, original_output_root=args.original_output_root)
        print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError, EOFError, RecursionError) as exc:
        print(json.dumps(dict(schema='virtualst.native_transfer.saved_verification.v001', status='FAIL', mode=args.mode,
                             error=str(exc), original_inputs_opened=0, models_constructed=0, fits=0), sort_keys=True))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
