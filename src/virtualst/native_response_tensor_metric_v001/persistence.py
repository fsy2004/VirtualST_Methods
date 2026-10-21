"""Strict tensor-training provenance around the frozen H-only field forward.

The new full report is admitted on its own schema before projecting compact
forward-family completion counts. An inner field capsule alone does not certify
tensor training. Hashes bind local reproducibility, not historical execution.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat

from .contracts import TensorMetricConfig
from .metric import validate_tensor_proof
from virtualst.native_response_metric_v001 import persistence as _frozen
from virtualst.native_response_field_v001 import persistence as _field
from virtualst.native_response_field_v001.model import FieldResidualPredictor, FieldPredictor
from virtualst.native_response_optimized_v001.contracts import (
    Limits, Ledger, canonical, stable_id, tensor_record, check_deadline)
from virtualst.native_response_optimized_v001.preparation import Preparation, plain

_SCHEMA = 'virtualst.native_response_tensor_metric.h_only.v001.directory'
_FIT = 'virtualst.tensor_metric.full_fit.v001'
_MODE = 'native_tensor_metric_field_inverse'
_STAGE = 'native_tensor_metric_joint'
_SEAL = 'virtualst.tensor_metric.fit_result.v001'
_PRODUCTION = {'__init__.py', 'contracts.py', 'metric.py', 'learning.py', 'persistence.py'}
_TOP = {'schema', 'mode', 'tensor_config', 'full_report', 'tensor_proofs',
        'source_pins', 'forward', 'compatibility', 'identity'}
_REPORT = {'schema', 'mode', 'complete', 'stages', 'started', 'B_case_ids',
    'C_case_ids', 'field_spec', 'field_config', 'optimizer_meaning',
    'inverse_unknown_width', 'global_dictionary_width', 'field_coordinates',
    'energy', 'final_scaled_risk', 'calibration', 's_Z', 'c_R', 'no_final_F_refit',
    'teachers_in_deployment', 'preparation_identity', 'elapsed_seconds',
    'elapsed_scope', 'final_B_verified', 'tensor_config', 'tensor_proofs',
    'tensor_source_pins'}
_TOKEN = object()
_METADATA = 16*1024*1024
_keys, _number, _sha = _field._keys, _field._number, _field._sha


def _charge(ledger, key, value=1):
    if ledger is not None:
        ledger.add('tensor_'+key, value)


def _plain_path(directory, *, present):
    root = _field._plain_path(directory, present=present)
    for path in (root, *root.parents):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024)):
            raise ValueError('Plain tensor deployment path without symbolic links/junctions/reparse points required')
    return root


def _regular(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024)):
        raise ValueError('No-follow regular tensor deployment member required')
    return info


def _metadata(root, limits):
    _regular(root/'metadata.json')
    return _field._read_metadata(root, limits)


def _tensor_config(value):
    if type(value) is not dict:
        raise ValueError('Closed tensor metric configuration required')
    config = TensorMetricConfig(**value)
    if config.to_dict() != value or config.external_reserved_bytes <= 0:
        raise ValueError('Exact tensor config with positive declared opaque reservation required')
    return config


def current_source_pins(*, ledger=None, deadline=math.inf):
    """Bind five NEW files and the authentic frozen primitive closure.

    The frozen full-metric closure is obtained by its unchanged source traversal.
    Every NEW import is additionally resolved against this closure plus these
    five files. Unexpected local dependencies reject instead of escaping pins.
    AST parsing below is a future runtime action, never an authoring check.
    """
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original source-accounting ledger required')
    check_deadline(deadline)
    package = _plain_path(Path(__file__).absolute().parent, present=True)
    repository = package.parents[2]
    actual = set()
    for index, path in enumerate(package.iterdir()):
        check_deadline(deadline)
        if index >= 1024:
            raise ValueError('Bounded tensor source package inventory required')
        if path.suffix == '.py':
            actual.add(path.name)
        elif path.is_dir() and path.name != '__pycache__':
            raise ValueError('No nested production namespace in five-file tensor package')
    if actual != _PRODUCTION:
        raise ValueError('Exact registered five-file tensor package required')
    result = _frozen.current_source_pins(ledger=ledger, deadline=deadline)
    for row in result:
        check_deadline(deadline)
        path = repository/row['path']
        _plain_path(path.parent, present=True)
        _regular(path)
    owned = []
    for name in sorted(_PRODUCTION):
        check_deadline(deadline)
        path = package/name
        size = _regular(path).st_size
        if size > _METADATA:
            raise ValueError('Bounded tensor source file required')
        before = _field._container._signature(path)
        raw = path.read_bytes()
        _charge(ledger, 'source_file_reads')
        _charge(ledger, 'source_hash_bytes', len(raw))
        if len(raw) != size or _field._container._signature(path) != before:
            raise ValueError('Tensor source changed during authentication')
        result.append(dict(path=path.relative_to(repository).as_posix(),
            bytes=len(raw), sha256=sha256(raw).hexdigest()))
        owned.append((path, raw))
    registered = {row['path'] for row in result}
    if len(registered) != len(result):
        raise ValueError('Unique tensor/frozen source closure required')
    def check_import(module):
        if not module or module.split('.')[0] != 'virtualst':
            return
        parts = module.split('.')
        candidates = [repository.joinpath('src', *parts[:i], '__init__.py')
                      for i in range(1, len(parts)+1)]
        candidates.append(repository.joinpath('src', *parts).with_suffix('.py'))
        for candidate in candidates:
            check_deadline(deadline)
            if candidate.is_file():
                _plain_path(candidate.parent, present=True)
                _regular(candidate)
                if candidate.relative_to(repository).as_posix() not in registered:
                    raise ValueError('Unregistered actual tensor import dependency')
    for path, raw in owned:
        parts = path.relative_to(repository/'src').with_suffix('').parts[:-1]
        for node in ast.walk(ast.parse(raw, filename=str(path))):
            check_deadline(deadline)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    check_import(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = ('.'.join((*parts[:len(parts)-node.level+1],
                    *((node.module or '').split('.') if node.module else ())))
                    if node.level else node.module or '')
                check_import(module)
                for alias in node.names:
                    check_import(module+'.'+alias.name)
    check_deadline(deadline)
    return sorted(result, key=lambda row: row['path'])


def _sources(supplied=None, *, ledger=None, deadline=math.inf):
    actual = current_source_pins(ledger=ledger, deadline=deadline)
    if supplied is not None and (type(supplied) is not list or supplied != actual):
        raise ValueError('Complete actual tensor trainer source closure differs')
    return actual


def _admit_report(report, *, prep, config, fs, fc, alpha, nu, records,
                  baseline_identity, s_Z, c_R, tensor_config, sources,
                  ledger=None, deadline=math.inf):
    """Validate the real tensor report, then project ONLY compact counts."""
    check_deadline(deadline)
    _keys(report, _REPORT, 'actual complete tensor metric fit report')
    if (report['schema'] != _FIT or report['mode'] != _MODE
            or report['complete'] is not True
            or report['B_case_ids'] != list(prep.B_case_ids)
            or report['field_spec'] != fs.to_dict() or report['field_config'] != fc.to_dict()
            or report['preparation_identity'] != prep.identity
            or type(report['inverse_unknown_width']) is not int
            or report['inverse_unknown_width'] != fs.local_dim
            or type(report['global_dictionary_width']) is not int
            or report['global_dictionary_width'] != fs.global_dim
            or report['no_final_F_refit'] is not True or report['final_B_verified'] is not True
            or report['teachers_in_deployment'] is not False
            or report['tensor_config'] != tensor_config.to_dict()
            or report['tensor_source_pins'] != sources
            or report['optimizer_meaning'] != 'Finite complete-patient schedule, not optimum'
            or report['elapsed_scope'] != 'Before final report persistence; TENSOR_METRIC_FIT_RETURN includes sealing and persistence'):
        raise ValueError('Incomplete or mismatched actual tensor metric fit report')
    _tensor_config(report['tensor_config'])
    _field._ids(report['C_case_ids'], 'tensor C roster', empty=True)
    if set(report['C_case_ids']) & set(prep.B_case_ids):
        raise ValueError('Independent tensor C boundary required')
    _number(alpha, 'tensor alpha', 0.); _number(nu, 'tensor nu', 1e-8)
    if alpha > 1:
        raise ValueError('Tensor calibration scalar outside [0,1]')
    for key in ('started', 'elapsed_seconds', 'final_scaled_risk'):
        _number(report[key], 'tensor '+key, 0.)
    if (_number(report['s_Z'], 'tensor coordinate unit', 1e-8) != s_Z
            or _number(report['c_R'], 'tensor count unit', 0.) != c_R):
        raise ValueError('Tensor full-report frozen count units differ')
    schedule = (('direct_warm', config.warm_steps),
        ('operator_initializer', config.initializer_steps), (_STAGE, config.joint_steps))
    if type(report['stages']) is not list or len(report['stages']) != sum(n for _, n in schedule):
        raise ValueError('Every configured tensor fit stage must commit')
    plan = ((stage, index) for stage, count in schedule for index in range(count))
    for row, (stage, index) in zip(report['stages'], plan):
        check_deadline(deadline)
        _keys(row, {'stage', 'index', 'status', 'training_value', 'verification_value'}, 'actual tensor stage')
        if (row['stage'] != stage or type(row['index']) is not int or row['index'] != index
                or row['status'] != 'COMMITTED'):
            raise ValueError('Exact actual tensor stage order/commit required')
        _number(row['training_value'], 'tensor training risk', 0.)
        _number(row['verification_value'], 'tensor verified risk', 0.)
        _charge(ledger, 'report_stage_validation_rows')
    # These are original pure field primitives, not its full-fit validator.
    _field._initialization(report['field_coordinates'], prep, config, fs, fc, baseline_identity)
    init = report['field_coordinates']
    if init['s_Z'] != s_Z or init['c_R'] != c_R:
        raise ValueError('Actual final teacher and tensor model count units differ')
    prepared_ids = init['ancestry']['prepared_identities']
    ancestry = {row['case_id']:row for row in prep.ancestry}
    proofs = report['tensor_proofs']
    if type(proofs) is not list or len(proofs) != config.joint_steps:
        raise ValueError('One actual tensor proof per committed native update required')
    for index, row in enumerate(proofs):
        check_deadline(deadline)
        _keys(row, {'stage', 'index', 'proof'}, 'committed tensor proof row')
        if row['stage'] != _STAGE or type(row['index']) is not int or row['index'] != index:
            raise ValueError('Committed native tensor proof sequence differs')
        validate_tensor_proof(row['proof'], tensor_config=tensor_config, config=config,
            field_spec=fs, ledger=ledger, deadline=deadline)
        old = row['proof']['old_state']
        if (old['preparation'] != prep.identity or old['B_case_ids'] != list(prep.B_case_ids)
                or old['patient_N'] != prep.patient_N
                or sorted(old['patient_N']) != list(prep.B_patient_ids)
                or [case['case_id'] for case in old['prepared']] != list(prep.B_case_ids)):
            raise ValueError('Tensor proof actual B/preparation ancestry differs')
        for case in old['prepared']:
            check_deadline(deadline)
            original = ancestry[case['case_id']]
            if (case['patient_id'] != original['patient_id']
                    or case['supports'] != original['support_count']
                    or case['identity'] != prepared_ids[case['case_id']]):
                raise ValueError('Tensor proof patient/support/prepared initialization ancestry differs')
            _charge(ledger, 'proof_ancestry_validation_rows')
        _charge(ledger, 'report_proof_validation_rows')
        _charge(ledger, 'report_proof_validation_bytes', len(canonical(row['proof'])))
    _frozen._validate_calibration(report['calibration'], report['C_case_ids'], alpha)
    _field._validate_energy(report['energy'], prep, fs, nu, records)
    cal = report['calibration']
    compact = dict(schema='virtualst.field.deployment_receipt.v001', complete=True,
        energy=plain(report['energy']), fit=dict(complete=True, kind='field_inverse',
            B_case_ids=list(prep.B_case_ids), C_case_ids=list(report['C_case_ids']),
            stage_commits=_field._stage_counts(config, fc),
            initialization_identity=stable_id(init),
            final_teacher_refresh=init['final_teacher_refresh_complete'],
            final_B_verified=report['final_B_verified'], no_final_F_refit=report['no_final_F_refit']),
        calibration=dict(complete=True, alpha=alpha, rule='finite_C_scalar_after_all_predictions_sealed',
            prediction_seal=cal['prediction_seal'], all_predictions_before_targets=True))
    _field._validate_receipt(compact, prep, config, fs, fc, alpha, nu, records)
    check_deadline(deadline)
    _charge(ledger, 'full_report_validation_bytes', len(canonical(report)))
    return compact


def _compatibility(config, fc):
    return dict(schema='virtualst.tensor_metric.forward_projection.v001',
        rule='Validated actual tensor full report to compact unchanged forward-family completion counts',
        native_stage=_STAGE, compact_forward_stage='field_native_joint',
        stage_commits=_field._stage_counts(config, fc),
        bare_inner_old_api='LOADABLE_WITHOUT_TENSOR_TRAINING_AUTHENTICATION')


class TensorMetricFitResult:
    """Owned immutable full report/config/identity and guarded frozen forward."""
    __slots__ = ('_predictor', '_report', '_identity', '_forward_identity', '_locked')
    def __init__(self, token, predictor, report, forward_identity):
        if token is not _TOKEN:
            raise TypeError('Use seal_fit_result after actual complete tensor fitting')
        identity = stable_id(dict(schema=_SEAL, full_report=report,
            forward_bundle_identity=forward_identity))
        for name, value in (('_predictor', predictor), ('_report', canonical(report)),
                ('_identity', identity), ('_forward_identity', forward_identity), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Tensor fit result is sealed and immutable')
        object.__setattr__(self, name, value)
    @property
    def predictor(self): return self._predictor
    @property
    def report(self): return json.loads(self._report)
    @property
    def identity(self): return self._identity
    @property
    def tensor_config(self): return TensorMetricConfig(**self.report['tensor_config'])


def seal_fit_result(model, prep, alpha, nu, report, *, tensor_config,
                    ledger=None, deadline=math.inf):
    if (type(model) is not FieldResidualPredictor or type(prep) is not Preparation
            or type(tensor_config) is not TensorMetricConfig):
        raise TypeError('Exact field model/preparation and tensor configuration required')
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original tensor completion ledger required')
    check_deadline(deadline); prep.validate(); model._field_guard()
    if model.prep.identity != prep.identity:
        raise ValueError('Actual tensor model/preparation identity differs')
    sources = _sources(report.get('tensor_source_pins') if type(report) is dict else None,
        ledger=ledger, deadline=deadline)
    records = {}
    for prefix, values in (('preparation.', prep.state_dict()), ('model.', model.state_dict())):
        for key, value in values.items():
            check_deadline(deadline)
            records[prefix+key] = tensor_record(value)
            _charge(ledger, 'sealing_state_hash_bytes', value.numel()*value.element_size())
    compact = _admit_report(report, prep=prep, config=model.config, fs=model.field_spec,
        fc=model.field_config, alpha=alpha, nu=nu, records=records,
        baseline_identity=model.baseline.frozen_identity, s_Z=float(model.s_Z), c_R=float(model.c_R),
        tensor_config=tensor_config, sources=sources, ledger=ledger, deadline=deadline)
    predictor = FieldPredictor(model, prep, alpha, nu, compact)
    bundle, _ = _field.state_bundle(predictor)
    check_deadline(deadline)
    result = TensorMetricFitResult(_TOKEN, predictor, report, bundle['identity'])
    _charge(ledger, 'fit_result_seals')
    return result


def _result_bundle(result, *, sources, ledger, deadline):
    if type(result) is not TensorMetricFitResult:
        raise TypeError('Sealed actual TensorMetricFitResult required; bare forward predictor insufficient')
    check_deadline(deadline)
    meta, state = _field.state_bundle(result.predictor)
    config, fs, fc, _, _, _ = _field._architecture(meta)
    report = result.report
    compact = _admit_report(report, prep=result.predictor.prep, config=config, fs=fs, fc=fc,
        alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
        baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
        c_R=float(state['model.c_R']), tensor_config=result.tensor_config,
        sources=sources, ledger=ledger, deadline=deadline)
    if (meta['receipt'] != compact or meta['identity'] != result._forward_identity
            or result.identity != stable_id(dict(schema=_SEAL, full_report=report,
                forward_bundle_identity=meta['identity']))):
        raise ValueError('Sealed tensor fit result or forward state changed')
    return meta


class CheckedTensorMetricDeployment:
    """Immutable two-level lease with no factory, model, targets or arrays."""
    __slots__ = ('_root', '_raw', '_lease', '_inner', '_costs', '_locked')
    def __init__(self, token, root, raw, lease, inner, costs):
        if token is not _TOKEN:
            raise TypeError('Use pure tensor outer-envelope preflight')
        for name, value in (('_root', root), ('_raw', raw), ('_lease', lease),
                ('_inner', inner), ('_costs', canonical(costs)), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Checked tensor deployment is immutable')
        object.__setattr__(self, name, value)
    @property
    def directory(self): return str(self._root)
    @property
    def metadata(self): return json.loads(self._raw)
    @property
    def identity(self): return self.metadata['identity']
    @property
    def costs(self): return json.loads(self._costs)
    @property
    def bundle(self): return self._inner.bundle
    @property
    def provenance(self): return self.metadata


def _outer_members(root, *, committed, deadline):
    expected = {'forward'} | ({'metadata.json'} if committed else set())
    names = set()
    for member in root.iterdir():
        check_deadline(deadline)
        names.add(member.name)
        if len(names) > len(expected):
            raise ValueError('Exact tensor outer inventory required; failed/partial/extras unloadable')
    if names != expected:
        raise ValueError('Exact tensor outer inventory required; failed/partial/extras unloadable')


def _inventory(root, limits, outer_bytes, *, committed, deadline):
    _outer_members(root, committed=committed, deadline=deadline)
    inner = _plain_path(root/'forward', present=True)
    total = outer_bytes
    for index, member in enumerate(inner.iterdir()):
        check_deadline(deadline)
        if index >= 8193:
            raise ValueError('Bounded inner field inventory required')
        total += _regular(member).st_size
        if total > min(limits.max_artifact_bytes, limits.max_store_bytes):
            raise ValueError('Aggregate tensor outer metadata + inner metadata/numeric quota exceeded')
    return total


def _forward_binding(inner):
    meta = inner.metadata
    return dict(directory='forward', identity=inner.identity,
        bundle_identity=inner.bundle['identity'], metadata_sha256=sha256(inner._raw).hexdigest(),
        metadata_bytes=len(inner._raw),
        numeric_file_bytes=sum(row['file_bytes'] for row in meta['arrays'].values()))


def _validate_outer(manifest, raw, inner, sources, *, ledger, deadline):
    _keys(manifest, _TOP, 'tensor method outer envelope')
    if manifest['schema'] != _SCHEMA or manifest['mode'] != _MODE:
        raise ValueError('Own tensor method outer schema/mode required')
    _sha(manifest['identity'])
    if manifest['identity'] != stable_id({k:v for k,v in manifest.items() if k != 'identity'}):
        raise ValueError('Tensor outer envelope identity mismatch')
    if manifest['source_pins'] != sources:
        raise ValueError('Tensor outer trainer source closure differs')
    tensor_config = _tensor_config(manifest['tensor_config'])
    report = manifest['full_report']
    if type(report) is not dict or report.get('tensor_proofs') != manifest['tensor_proofs']:
        raise ValueError('Exact tensor full report/proof binding required')
    _keys(manifest['forward'], {'directory', 'identity', 'bundle_identity', 'metadata_sha256',
        'metadata_bytes', 'numeric_file_bytes'}, 'tensor inner forward binding')
    if (manifest['forward'] != _forward_binding(inner)
            or any(type(manifest['forward'][key]) is not int
                for key in ('metadata_bytes', 'numeric_file_bytes'))):
        raise ValueError('Tensor outer/inner identity/hash/bytes binding differs')
    meta = inner.bundle
    config, fs, fc, _, _, _ = _field._architecture(meta)
    if manifest['compatibility'] != _compatibility(config, fc):
        raise ValueError('Explicit tensor-to-compact forward projection required')
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        state = _field._StateView(inner._root, inner.metadata['arrays'], deadline, costs)
        prep = Preparation({key:state['preparation.'+key] for key in
            ('c_B', 'initial_means', 'mean', 'scale', 'projection', 'centers')}, meta['preparation'])
        compact = _admit_report(report, prep=prep, config=config, fs=fs, fc=fc,
            alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
            baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
            c_R=float(state['model.c_R']), tensor_config=tensor_config, sources=sources,
            ledger=ledger, deadline=deadline)
        if compact != meta['receipt']:
            raise ValueError('Tensor report compact projection differs from inner receipt')
    finally:
        _charge(ledger, 'provenance_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'provenance_numeric_read_calls', costs['numeric_read_calls'])
    _charge(ledger, 'outer_metadata_hash_bytes', len(raw))
    check_deadline(deadline)


def _preflight(directory, *, limits, source_pins, ledger=None, deadline=math.inf):
    if type(limits) is not Limits or (ledger is not None and type(ledger) is not Ledger):
        raise TypeError('Exact original tensor deployment limits/ledger required')
    check_deadline(deadline)
    root = _plain_path(directory, present=True)
    _outer_members(root, committed=True, deadline=deadline)
    lease = _field._root_lease(root)
    manifest, raw = _metadata(root, limits)
    _charge(ledger, 'outer_metadata_read_bytes', len(raw)); _charge(ledger, 'outer_metadata_read_calls')
    _keys(manifest, _TOP, 'tensor method outer envelope')
    total = _inventory(root, limits, len(raw), committed=True, deadline=deadline)
    sources = _sources(source_pins, ledger=ledger, deadline=deadline)
    inner = _field._preflight(root/'forward', limits=limits, source_pins=None,
        deadline=deadline, ledger=ledger)
    _charge(ledger, 'inner_metadata_read_bytes', 2*len(inner._raw))
    _charge(ledger, 'inner_metadata_read_calls', 2)
    _validate_outer(manifest, raw, inner, sources, ledger=ledger, deadline=deadline)
    _, final_raw = _metadata(root, limits)
    _charge(ledger, 'outer_metadata_read_bytes', len(final_raw)); _charge(ledger, 'outer_metadata_read_calls')
    if (_field._root_lease(root) != lease or final_raw != raw
            or _field._root_lease(inner._root) != inner._lease):
        raise ValueError('Tensor outer/inner lease changed during pure preflight')
    check_deadline(deadline)
    return CheckedTensorMetricDeployment(_TOKEN, root, raw, lease, inner,
        dict(total_artifact_bytes=total, outer_metadata_bytes=len(raw), inner=inner.costs))


def preflight_h_only(directory, *, limits, source_pins=None, ledger=None, deadline=math.inf):
    """Pure strict two-level validation; accepts no model or factory."""
    return _preflight(directory, limits=limits, source_pins=source_pins,
        ledger=ledger, deadline=deadline)


def _failure(root, error, phase):
    try:
        raw = canonical(dict(schema=_SCHEMA+'.failure', status='UNLOADABLE', phase=phase,
            error_type=type(error).__name__, reason=str(error)[:2048]))
        with (root/'FAILED.json').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    except BaseException as receipt_error:
        error.add_note('Tensor failure receipt unavailable: '+type(receipt_error).__name__)


def save_h_only(result, directory, *, limits, ledger, deadline, source_pins=None):
    if type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Original tensor limits/ledger required')
    root = _plain_path(directory, present=False)
    root.mkdir(parents=True, exist_ok=False)
    phase = 'tensor_result_admission'
    try:
        check_deadline(deadline)
        sources = _sources(source_pins, ledger=ledger, deadline=deadline)
        bundle = _result_bundle(result, sources=sources, ledger=ledger, deadline=deadline)
        if bundle['execution']['limits'] != limits.to_dict():
            raise ValueError('Exact saved tensor execution limits required')
        phase = 'inner_forward_export'
        _field.save_h_only(result.predictor, root/'forward', limits=limits, ledger=ledger, deadline=deadline)
        inner = _field._preflight(root/'forward', limits=limits, source_pins=None,
            ledger=ledger, deadline=deadline)
        if inner.bundle != bundle:
            raise ValueError('Forward state changed during tensor export')
        config, _, fc, _, _, _ = _field._architecture(bundle)
        manifest = dict(schema=_SCHEMA, mode=_MODE, tensor_config=result.tensor_config.to_dict(),
            full_report=result.report, tensor_proofs=result.report['tensor_proofs'], source_pins=sources,
            forward=_forward_binding(inner), compatibility=_compatibility(config, fc))
        manifest['identity'] = stable_id(manifest)
        raw = canonical(manifest)
        if len(raw) > _METADATA:
            raise ValueError('Bounded tensor outer metadata required')
        phase = 'two_level_draft_preflight'
        total = _inventory(root, limits, len(raw), committed=False, deadline=deadline)
        _validate_outer(manifest, raw, inner, sources, ledger=ledger, deadline=deadline)
        _sources(sources, ledger=ledger, deadline=deadline)
        if _field._root_lease(inner._root) != inner._lease:
            raise ValueError('Inner forward changed before tensor outer commit')
        phase = 'outer_metadata_commit'
        check_deadline(deadline)
        with (root/'metadata.partial').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        check_deadline(deadline)
        # Hard-link publication is atomic AND refuses an existing destination
        # on both Windows and POSIX. No replace/overwrite fallback is allowed.
        os.link(root/'metadata.partial', root/'metadata.json', follow_symlinks=False)
        (root/'metadata.partial').unlink()
        _charge(ledger, 'outer_metadata_commits')
        checked = _preflight(root, limits=limits, source_pins=sources, ledger=ledger, deadline=deadline)
        return dict(schema=_SCHEMA+'.save_receipt', complete=True, directory=str(root),
            identity=checked.identity, forward_identity=inner.identity,
            total_artifact_bytes=total, outer_metadata_bytes=len(raw))
    except BaseException as error:
        _failure(root, error, phase)
        raise


def _unchanged(checked, fresh):
    if (fresh._raw != checked._raw or fresh._lease != checked._lease
            or fresh._inner._raw != checked._inner._raw or fresh._inner._lease != checked._inner._lease):
        raise ValueError('Tensor outer/inner capsule changed after admission')


def load_h_only(checked, *, factory, device, limits, ledger, deadline):
    """Authenticate both layers before factory, before restore and after it."""
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    if (type(checked) is not CheckedTensorMetricDeployment or type(limits) is not Limits
            or type(ledger) is not Ledger):
        raise TypeError('Own checked tensor outer envelope and original limits/ledger required')
    if not callable(factory):
        raise TypeError('Declared genuine unchanged forward factory required')
    check_deadline(deadline)
    fresh = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
    _unchanged(checked, fresh)
    if fresh.bundle['execution']['limits'] != limits.to_dict():
        raise ValueError('Exact saved tensor execution limits required before factory')
    if type(device) is not str or device != fresh.bundle['image_spec']['device']:
        raise ValueError('Exact saved tensor image device required before factory')
    engine = None
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        engine = ImageEngine(factory, device=device,
            base_reference=fresh.bundle['image_spec']['base_reference'], limits=limits, ledger=ledger)
        before_restore = _preflight(checked.directory, limits=limits,
            source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, before_restore)
        if engine.image_spec != before_restore.bundle['image_spec']:
            raise ValueError('Genuine tensor forward factory ancestry differs')
        inner = before_restore._inner
        predictor = _field.restore_bundle(inner.bundle,
            _field._StateView(inner._root, inner.metadata['arrays'], deadline, costs), engine)
        after = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, after)
        bundle, _ = _field.state_bundle(predictor)
        if bundle != after.bundle:
            raise ValueError('Restored tensor forward identity differs')
        check_deadline(deadline)
        _charge(ledger, 'deployment_load_returns')
        return predictor, engine, after.provenance
    except BaseException as error:
        if engine is not None and callable(getattr(engine, 'close', None)):
            try:
                engine.close()
            except BaseException as close_error:
                error.add_note('Tensor engine close failed: '+type(close_error).__name__)
        raise
    finally:
        _charge(ledger, 'restore_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'restore_numeric_read_calls', costs['numeric_read_calls'])
