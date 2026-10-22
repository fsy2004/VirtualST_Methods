"""Energy-replay training provenance around the unchanged field H-only capsule.

The complete NEW report is admitted before projecting compact forward counts.
An inner field capsule remains usable through its old API without authenticating
energy-replay training. Local hashes bind source/state, not historical execution.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from .contracts import EnergyReplayConfig
from .backward import validate_replay_proof
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_tensor_metric_v001.metric import validate_tensor_proof
from virtualst.native_response_tensor_metric_v001 import persistence as _tensor
from virtualst.native_response_metric_v001.persistence import _validate_calibration
from virtualst.native_response_field_v001 import persistence as _field
from virtualst.native_response_field_v001.model import FieldResidualPredictor, FieldPredictor
from virtualst.native_response_optimized_v001.contracts import (
    Limits, Ledger, canonical, stable_id, tensor_record, check_deadline)
from virtualst.native_response_optimized_v001.preparation import Preparation, plain

_SCHEMA = 'virtualst.native_response_energy_replay.h_only.v001.directory'
_FIT = 'virtualst.energy_replay.full_fit.v001'
_MODE = 'native_energy_replay_tensor_field_inverse'
_STAGE = 'native_energy_replay_joint'
_SEAL = 'virtualst.energy_replay.fit_result.v001'
_PRODUCTION = {'__init__.py', 'contracts.py', 'backward.py', 'learning.py', 'persistence.py'}
_TOP = {'schema', 'mode', 'tensor_config', 'energy_config', 'full_report',
    'tensor_proofs', 'energy_proofs', 'source_pins', 'forward', 'compatibility', 'identity'}
_REPORT = {'schema', 'mode', 'complete', 'stages', 'started', 'B_case_ids',
    'C_case_ids', 'field_spec', 'field_config', 'optimizer_meaning',
    'inverse_unknown_width', 'global_dictionary_width', 'field_coordinates',
    'energy', 'final_scaled_risk', 'calibration', 's_Z', 'c_R', 'no_final_F_refit',
    'teachers_in_deployment', 'preparation_identity', 'elapsed_seconds',
    'elapsed_scope', 'final_B_verified', 'tensor_config', 'energy_config',
    'tensor_proofs', 'energy_proofs', 'replay_source_pins'}
_TOKEN = object()
_METADATA = 16*1024*1024
_keys, _number, _sha = _field._keys, _field._number, _field._sha

# Schema-independent frozen no-follow I/O, inventory and two-level lease guards.
# Their authentic sources are included by current_source_pins, not copied here.
_plain_path, _regular, _metadata = _tensor._plain_path, _tensor._regular, _tensor._metadata
_outer_members, _inventory = _tensor._outer_members, _tensor._inventory
_forward_binding, _unchanged = _tensor._forward_binding, _tensor._unchanged


def _charge(ledger, key, value=1):
    if ledger is not None:
        ledger.add('energy_replay_'+key, value)


def _energy_config(value):
    if type(value) is not dict:
        raise ValueError('Closed energy replay configuration required')
    config = EnergyReplayConfig(**value)
    if config.to_dict() != value:
        raise ValueError('Exact energy replay configuration required')
    return config


def current_source_pins(*, ledger=None, deadline=math.inf):
    """Authenticate frozen tensor closure plus five NEW files and every import.

    AST traversal is an eventual runtime action; authoring this source does not
    parse, import or execute the package. Unexpected actual local imports reject.
    """
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original source-accounting ledger required')
    check_deadline(deadline)
    package = _plain_path(Path(__file__).absolute().parent, present=True)
    repository = package.parents[2]
    names = set()
    for index, member in enumerate(package.iterdir()):
        check_deadline(deadline)
        if index >= 1024:
            raise ValueError('Bounded energy source inventory required')
        if member.suffix == '.py':
            names.add(member.name)
        elif member.is_dir() and member.name != '__pycache__':
            raise ValueError('No nested energy production namespace')
    if names != _PRODUCTION:
        raise ValueError('Exact registered five-file energy replay package required')
    result = _tensor.current_source_pins(ledger=ledger, deadline=deadline)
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
            raise ValueError('Bounded energy source file required')
        before = _field._container._signature(path)
        raw = path.read_bytes()
        _charge(ledger, 'source_file_reads')
        _charge(ledger, 'source_hash_bytes', len(raw))
        if len(raw) != size or _field._container._signature(path) != before:
            raise ValueError('Energy replay source changed during authentication')
        result.append(dict(path=path.relative_to(repository).as_posix(),
            bytes=len(raw), sha256=sha256(raw).hexdigest()))
        owned.append((path, raw))
    registered = {row['path'] for row in result}
    if len(result) != len(registered):
        raise ValueError('Unique actual energy/frozen source closure required')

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
                    raise ValueError('Unregistered actual energy replay import dependency')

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
        raise ValueError('Complete actual energy replay source closure differs')
    return actual


def _proof_pair(tensor, energy, index, *, prep, config, fs, init,
                tensor_config, energy_config, sources, records, ledger, deadline):
    for row, name in ((tensor, 'tensor'), (energy, 'energy')):
        _keys(row, {'stage', 'index', 'proof'}, 'committed '+name+' replay proof row')
        if row['stage'] != _STAGE or type(row['index']) is not int or row['index'] != index:
            raise ValueError('Exact paired committed energy/tensor proof sequence required')
    validate_tensor_proof(tensor['proof'], tensor_config=tensor_config,
        config=config, field_spec=fs, ledger=ledger, deadline=deadline)
    validate_replay_proof(energy['proof'], tensor_config=tensor_config,
        energy_config=energy_config, config=config, field_spec=fs,
        ledger=ledger, deadline=deadline)
    old_t, old_e = tensor['proof']['old_state'], energy['proof']['old_state']
    for key, expected in (('preparation', prep.identity), ('B_case_ids', list(prep.B_case_ids)),
            ('patient_N', prep.patient_N)):
        if old_t[key] != expected or old_e[key] != expected:
            raise ValueError('Paired proof original B/preparation/patient ancestry differs')
    if (sorted(old_t['patient_N']) != list(prep.B_patient_ids)
            or old_e['prepared'] != old_t['prepared']
            or [case['case_id'] for case in old_t['prepared']] != list(prep.B_case_ids)):
        raise ValueError('Paired proof complete native prepared ancestry differs')
    ancestry = {row['case_id']: row for row in prep.ancestry}
    prepared_ids = init['ancestry']['prepared_identities']
    for case in old_t['prepared']:
        check_deadline(deadline)
        original = ancestry[case['case_id']]
        if (case['patient_id'] != original['patient_id']
                or case['supports'] != original['support_count']
                or case['identity'] != prepared_ids[case['case_id']]):
            raise ValueError('Energy replay patient/support/field initialization ancestry differs')
        _charge(ledger, 'proof_ancestry_validation_rows')
    if old_e['source_pins'] != sources:
        raise ValueError('Energy proof complete source closure differs from own report')
    for key in ('U', 'S', 'context_weight', 'context_bias'):
        if old_e['parameters'].get(key) != old_t[key]:
            raise ValueError('Paired energy/tensor actual old-state parameter differs: '+key)
    if energy['proof']['gradient_records'].get('U') != old_t['native_covector']:
        raise ValueError('Tensor native covector differs from full energy replay U gradient')
    if energy['proof']['nu'] != tensor['proof']['geometry']['old_nu']:
        raise ValueError('Paired energy replay and tensor geometry old all-B scale differs')
    for key in ('s_Z', 'c_R'):
        if old_e['buffers'].get(key) != records['model.'+key]:
            raise ValueError('Energy replay fixed coordinate/count units changed')
    if index == 0 and (old_e['parameters'].get('S') != init['S']
            or old_e['parameters'].get('W') != init['W']):
        raise ValueError('First replay old dictionary/charts differ from completed initialization')
    _charge(ledger, 'report_proof_pair_validation_rows')
    _charge(ledger, 'report_proof_validation_bytes', len(canonical(tensor))+len(canonical(energy)))


def _admit_report(report, *, prep, config, fs, fc, alpha, nu, records,
                  baseline_identity, s_Z, c_R, tensor_config, energy_config, sources,
                  ledger=None, deadline=math.inf):
    """Own strict full-fit validation; never forge an old trainer full report."""
    check_deadline(deadline)
    _keys(report, _REPORT, 'actual complete energy replay fit report')
    if (report['schema'] != _FIT or report['mode'] != _MODE
            or report['complete'] is not True or report['B_case_ids'] != list(prep.B_case_ids)
            or report['field_spec'] != fs.to_dict() or report['field_config'] != fc.to_dict()
            or report['preparation_identity'] != prep.identity
            or type(report['inverse_unknown_width']) is not int
            or report['inverse_unknown_width'] != fs.local_dim
            or type(report['global_dictionary_width']) is not int
            or report['global_dictionary_width'] != fs.global_dim
            or report['no_final_F_refit'] is not True or report['final_B_verified'] is not True
            or report['teachers_in_deployment'] is not False
            or report['tensor_config'] != tensor_config.to_dict()
            or report['energy_config'] != energy_config.to_dict()
            or report['replay_source_pins'] != sources
            or report['optimizer_meaning'] != 'Finite complete-patient schedule, not optimum'
            or report['elapsed_scope'] != 'Before final report persistence; ENERGY_REPLAY_FIT_RETURN includes sealing and persistence'):
        raise ValueError('Incomplete or mismatched actual energy replay fit report')
    _tensor._tensor_config(report['tensor_config'])
    _energy_config(report['energy_config'])
    _field._ids(report['C_case_ids'], 'energy replay C roster', empty=True)
    if set(report['C_case_ids']) & set(prep.B_case_ids):
        raise ValueError('Independent energy replay C boundary required')
    _number(alpha, 'energy replay alpha', 0.)
    _number(nu, 'energy replay nu', 1e-8)
    if alpha > 1:
        raise ValueError('Energy replay calibration scalar outside [0,1]')
    for key in ('started', 'elapsed_seconds', 'final_scaled_risk'):
        _number(report[key], 'energy replay '+key, 0.)
    if (_number(report['s_Z'], 'coordinate unit', 1e-8) != s_Z
            or _number(report['c_R'], 'count unit', 0.) != c_R):
        raise ValueError('Energy replay full-report frozen count units differ')
    schedule = (('direct_warm', config.warm_steps),
        ('operator_initializer', config.initializer_steps), (_STAGE, config.joint_steps))
    if type(report['stages']) is not list or len(report['stages']) != sum(n for _, n in schedule):
        raise ValueError('Every configured energy replay fit stage must commit')
    plan = ((stage, index) for stage, count in schedule for index in range(count))
    for row, (stage, index) in zip(report['stages'], plan):
        check_deadline(deadline)
        _keys(row, {'stage', 'index', 'status', 'training_value', 'verification_value'}, 'actual replay stage')
        if (row['stage'] != stage or type(row['index']) is not int or row['index'] != index
                or row['status'] != 'COMMITTED'):
            raise ValueError('Exact actual energy replay stage order/commit required')
        _number(row['training_value'], 'training risk', 0.)
        _number(row['verification_value'], 'verified risk', 0.)
        _charge(ledger, 'report_stage_validation_rows')
    _field._initialization(report['field_coordinates'], prep, config, fs, fc, baseline_identity)
    init = report['field_coordinates']
    if init['s_Z'] != s_Z or init['c_R'] != c_R:
        raise ValueError('Actual final teacher and energy replay model count units differ')
    for key in ('tensor_proofs', 'energy_proofs'):
        if type(report[key]) is not list or len(report[key]) != config.joint_steps:
            raise ValueError('One paired actual energy/tensor proof per committed joint step required')
    for index, (tensor, energy) in enumerate(zip(report['tensor_proofs'], report['energy_proofs'])):
        check_deadline(deadline)
        _proof_pair(tensor, energy, index, prep=prep, config=config, fs=fs, init=init,
            tensor_config=tensor_config, energy_config=energy_config, sources=sources,
            records=records, ledger=ledger, deadline=deadline)
    _validate_calibration(report['calibration'], report['C_case_ids'], alpha)
    _field._validate_energy(report['energy'], prep, fs, nu, records)
    cal = report['calibration']
    compact = dict(schema='virtualst.field.deployment_receipt.v001', complete=True,
        energy=plain(report['energy']), fit=dict(complete=True, kind='field_inverse',
            B_case_ids=list(prep.B_case_ids), C_case_ids=list(report['C_case_ids']),
            stage_commits=_field._stage_counts(config, fc), initialization_identity=stable_id(init),
            final_teacher_refresh=init['final_teacher_refresh_complete'],
            final_B_verified=report['final_B_verified'], no_final_F_refit=report['no_final_F_refit']),
        calibration=dict(complete=True, alpha=alpha, rule='finite_C_scalar_after_all_predictions_sealed',
            prediction_seal=cal['prediction_seal'], all_predictions_before_targets=True))
    _field._validate_receipt(compact, prep, config, fs, fc, alpha, nu, records)
    check_deadline(deadline)
    _charge(ledger, 'full_report_validation_bytes', len(canonical(report)))
    return compact


def _compatibility(config, fc):
    return dict(schema='virtualst.energy_replay.forward_projection.v001',
        rule='Validated actual energy replay full report to compact unchanged forward-family completion counts',
        native_stage=_STAGE, compact_forward_stage='field_native_joint',
        stage_commits=_field._stage_counts(config, fc),
        bare_inner_old_api='LOADABLE_WITHOUT_ENERGY_REPLAY_TRAINING_AUTHENTICATION')


class EnergyReplayFitResult:
    """Immutable own report/config/identity plus guarded original field forward."""
    __slots__ = ('_predictor', '_report', '_identity', '_forward_identity', '_locked')
    def __init__(self, token, predictor, report, forward_identity):
        if token is not _TOKEN:
            raise TypeError('Use seal_fit_result after actual complete energy replay fitting')
        identity = stable_id(dict(schema=_SEAL, full_report=report, forward_bundle_identity=forward_identity))
        for name, value in (('_predictor', predictor), ('_report', canonical(report)),
                ('_identity', identity), ('_forward_identity', forward_identity), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Energy replay fit result is sealed and immutable')
        object.__setattr__(self, name, value)
    @property
    def predictor(self): return self._predictor
    @property
    def report(self): return json.loads(self._report)
    @property
    def identity(self): return self._identity
    @property
    def tensor_config(self): return TensorMetricConfig(**self.report['tensor_config'])
    @property
    def energy_config(self): return EnergyReplayConfig(**self.report['energy_config'])


def seal_fit_result(model, prep, alpha, nu, report, *, tensor_config,
                    energy_config, ledger=None, deadline=math.inf):
    if (type(model) is not FieldResidualPredictor or type(prep) is not Preparation
            or type(tensor_config) is not TensorMetricConfig or type(energy_config) is not EnergyReplayConfig):
        raise TypeError('Exact field model/preparation and energy/tensor configurations required')
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original energy completion ledger required')
    check_deadline(deadline)
    prep.validate()
    model._field_guard()
    if model.prep.identity != prep.identity:
        raise ValueError('Actual energy replay model/preparation identity differs')
    sources = _sources(report.get('replay_source_pins') if type(report) is dict else None,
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
        tensor_config=tensor_config, energy_config=energy_config, sources=sources,
        ledger=ledger, deadline=deadline)
    predictor = FieldPredictor(model, prep, alpha, nu, compact)
    bundle, _ = _field.state_bundle(predictor)
    check_deadline(deadline)
    result = EnergyReplayFitResult(_TOKEN, predictor, report, bundle['identity'])
    _charge(ledger, 'fit_result_seals')
    return result


def _result_bundle(result, *, sources, ledger, deadline):
    if type(result) is not EnergyReplayFitResult:
        raise TypeError('Sealed actual EnergyReplayFitResult required; bare forward predictor insufficient')
    check_deadline(deadline)
    meta, state = _field.state_bundle(result.predictor)
    config, fs, fc, _, _, _ = _field._architecture(meta)
    report = result.report
    compact = _admit_report(report, prep=result.predictor.prep, config=config, fs=fs, fc=fc,
        alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
        baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
        c_R=float(state['model.c_R']), tensor_config=result.tensor_config,
        energy_config=result.energy_config, sources=sources, ledger=ledger, deadline=deadline)
    if (meta['receipt'] != compact or meta['identity'] != result._forward_identity
            or result.identity != stable_id(dict(schema=_SEAL, full_report=report,
                forward_bundle_identity=meta['identity']))):
        raise ValueError('Sealed energy replay report or forward state changed')
    return meta


class CheckedEnergyReplayDeployment:
    """Immutable two-layer lease; contains no model, targets or numeric arrays."""
    __slots__ = ('_root', '_raw', '_lease', '_inner', '_costs', '_locked')
    def __init__(self, token, root, raw, lease, inner, costs):
        if token is not _TOKEN:
            raise TypeError('Use pure energy replay outer-envelope preflight')
        for name, value in (('_root', root), ('_raw', raw), ('_lease', lease),
                ('_inner', inner), ('_costs', canonical(costs)), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Checked energy replay deployment is immutable')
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


def _validate_outer(manifest, raw, inner, sources, *, ledger, deadline):
    _keys(manifest, _TOP, 'energy replay method outer envelope')
    if manifest['schema'] != _SCHEMA or manifest['mode'] != _MODE:
        raise ValueError('Own energy replay outer schema/mode required')
    _sha(manifest['identity'])
    if manifest['identity'] != stable_id({k:v for k,v in manifest.items() if k != 'identity'}):
        raise ValueError('Energy replay outer identity mismatch')
    if manifest['source_pins'] != sources:
        raise ValueError('Energy replay outer trainer source closure differs')
    tensor_config = _tensor._tensor_config(manifest['tensor_config'])
    energy_config = _energy_config(manifest['energy_config'])
    report = manifest['full_report']
    if (type(report) is not dict or report.get('tensor_proofs') != manifest['tensor_proofs']
            or report.get('energy_proofs') != manifest['energy_proofs']):
        raise ValueError('Exact energy replay full report/paired proof binding required')
    _keys(manifest['forward'], {'directory', 'identity', 'bundle_identity', 'metadata_sha256',
        'metadata_bytes', 'numeric_file_bytes'}, 'energy replay inner forward binding')
    if (manifest['forward'] != _forward_binding(inner)
            or any(type(manifest['forward'][key]) is not int
                for key in ('metadata_bytes', 'numeric_file_bytes'))):
        raise ValueError('Energy replay outer/inner identity/hash/bytes binding differs')
    meta = inner.bundle
    config, fs, fc, _, _, _ = _field._architecture(meta)
    if manifest['compatibility'] != _compatibility(config, fc):
        raise ValueError('Explicit energy replay-to-compact forward projection required')
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        state = _field._StateView(inner._root, inner.metadata['arrays'], deadline, costs)
        prep = Preparation({key: state['preparation.'+key] for key in
            ('c_B', 'initial_means', 'mean', 'scale', 'projection', 'centers')}, meta['preparation'])
        compact = _admit_report(report, prep=prep, config=config, fs=fs, fc=fc,
            alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
            baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
            c_R=float(state['model.c_R']), tensor_config=tensor_config, energy_config=energy_config,
            sources=sources, ledger=ledger, deadline=deadline)
        if compact != meta['receipt']:
            raise ValueError('Energy replay report compact projection differs from inner receipt')
    finally:
        _charge(ledger, 'provenance_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'provenance_numeric_read_calls', costs['numeric_read_calls'])
    _charge(ledger, 'outer_metadata_hash_bytes', len(raw))
    check_deadline(deadline)


def _preflight(directory, *, limits, source_pins, ledger=None, deadline=math.inf):
    if type(limits) is not Limits or (ledger is not None and type(ledger) is not Ledger):
        raise TypeError('Exact original energy replay deployment limits/ledger required')
    check_deadline(deadline)
    root = _plain_path(directory, present=True)
    _outer_members(root, committed=True, deadline=deadline)
    lease = _field._root_lease(root)
    manifest, raw = _metadata(root, limits)
    _charge(ledger, 'outer_metadata_read_bytes', len(raw))
    _charge(ledger, 'outer_metadata_read_calls')
    _keys(manifest, _TOP, 'energy replay method outer envelope')
    # Count BOTH metadata layers and every numeric member before a factory can run.
    total = _inventory(root, limits, len(raw), committed=True, deadline=deadline)
    sources = _sources(source_pins, ledger=ledger, deadline=deadline)
    inner = _field._preflight(root/'forward', limits=limits, source_pins=None,
        deadline=deadline, ledger=ledger)
    _charge(ledger, 'inner_metadata_read_bytes', 2*len(inner._raw))
    _charge(ledger, 'inner_metadata_read_calls', 2)
    _validate_outer(manifest, raw, inner, sources, ledger=ledger, deadline=deadline)
    _, final_raw = _metadata(root, limits)
    _charge(ledger, 'outer_metadata_read_bytes', len(final_raw))
    _charge(ledger, 'outer_metadata_read_calls')
    if (_field._root_lease(root) != lease or final_raw != raw
            or _field._root_lease(inner._root) != inner._lease):
        raise ValueError('Energy replay outer/inner lease changed during pure preflight')
    check_deadline(deadline)
    return CheckedEnergyReplayDeployment(_TOKEN, root, raw, lease, inner,
        dict(total_artifact_bytes=total, outer_metadata_bytes=len(raw), inner=inner.costs))


def preflight_h_only(directory, *, limits, source_pins=None, ledger=None, deadline=math.inf):
    """Pure own-envelope admission with no model or factory."""
    return _preflight(directory, limits=limits, source_pins=source_pins, ledger=ledger, deadline=deadline)


def _failure(root, error, phase):
    try:
        raw = canonical(dict(schema=_SCHEMA+'.failure', status='UNLOADABLE', phase=phase,
            error_type=type(error).__name__, reason=str(error)[:2048]))
        with (root/'FAILED.json').open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as receipt_error:
        error.add_note('Energy replay failure receipt unavailable: '+type(receipt_error).__name__)


def save_h_only(result, directory, *, limits, ledger, deadline, source_pins=None):
    if type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Original energy replay limits/ledger required')
    root = _plain_path(directory, present=False)
    root.mkdir(parents=True, exist_ok=False)
    phase = 'energy_replay_result_admission'
    try:
        check_deadline(deadline)
        sources = _sources(source_pins, ledger=ledger, deadline=deadline)
        bundle = _result_bundle(result, sources=sources, ledger=ledger, deadline=deadline)
        if bundle['execution']['limits'] != limits.to_dict():
            raise ValueError('Exact saved energy replay execution limits required')
        phase = 'inner_forward_export'
        _field.save_h_only(result.predictor, root/'forward', limits=limits, ledger=ledger, deadline=deadline)
        inner = _field._preflight(root/'forward', limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
        if inner.bundle != bundle:
            raise ValueError('Forward state changed during energy replay export')
        config, _, fc, _, _, _ = _field._architecture(bundle)
        report = result.report
        manifest = dict(schema=_SCHEMA, mode=_MODE, tensor_config=result.tensor_config.to_dict(),
            energy_config=result.energy_config.to_dict(), full_report=report,
            tensor_proofs=report['tensor_proofs'], energy_proofs=report['energy_proofs'], source_pins=sources,
            forward=_forward_binding(inner), compatibility=_compatibility(config, fc))
        manifest['identity'] = stable_id(manifest)
        raw = canonical(manifest)
        if len(raw) > _METADATA:
            raise ValueError('Bounded energy replay outer metadata required')
        phase = 'two_level_draft_preflight'
        total = _inventory(root, limits, len(raw), committed=False, deadline=deadline)
        _validate_outer(manifest, raw, inner, sources, ledger=ledger, deadline=deadline)
        _sources(sources, ledger=ledger, deadline=deadline)
        if _field._root_lease(inner._root) != inner._lease:
            raise ValueError('Inner forward changed before energy replay outer commit')
        phase = 'outer_metadata_commit'
        check_deadline(deadline)
        with (root/'metadata.partial').open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        check_deadline(deadline)
        # Atomic exclusive publication; existing destinations are never replaced.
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


def load_h_only(checked, *, factory, device, limits, ledger, deadline):
    """Check source, quotas and both leases before factory and around restore."""
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    if (type(checked) is not CheckedEnergyReplayDeployment or type(limits) is not Limits
            or type(ledger) is not Ledger):
        raise TypeError('Own checked energy replay envelope and original limits/ledger required')
    if not callable(factory):
        raise TypeError('Declared genuine unchanged forward factory required')
    check_deadline(deadline)
    fresh = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
    _unchanged(checked, fresh)
    if fresh.bundle['execution']['limits'] != limits.to_dict():
        raise ValueError('Exact saved energy replay limits required before factory')
    if type(device) is not str or device != fresh.bundle['image_spec']['device']:
        raise ValueError('Exact saved energy replay device required before factory')
    engine = None
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        engine = ImageEngine(factory, device=device,
            base_reference=fresh.bundle['image_spec']['base_reference'], limits=limits, ledger=ledger)
        before = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, before)
        if engine.image_spec != before.bundle['image_spec']:
            raise ValueError('Genuine energy replay forward factory ancestry differs')
        inner = before._inner
        predictor = _field.restore_bundle(inner.bundle,
            _field._StateView(inner._root, inner.metadata['arrays'], deadline, costs), engine)
        after = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, after)
        bundle, _ = _field.state_bundle(predictor)
        if bundle != after.bundle:
            raise ValueError('Restored energy replay forward identity differs')
        check_deadline(deadline)
        _charge(ledger, 'deployment_load_returns')
        return predictor, engine, after.provenance
    except BaseException as error:
        if engine is not None and callable(getattr(engine, 'close', None)):
            try:
                engine.close()
            except BaseException as close_error:
                error.add_note('Energy replay engine close failed: '+type(close_error).__name__)
        raise
    finally:
        _charge(ledger, 'restore_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'restore_numeric_read_calls', costs['numeric_read_calls'])
