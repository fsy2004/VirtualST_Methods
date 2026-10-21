"""Metric training provenance around the unchanged H-only field capsule.

Only this API authenticates a metric-trained method. The historical field API
can still load a stripped ``forward/`` capsule; its compact receipt describes
the forward family and does not certify which native optimizer produced it.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path

from .contracts import MetricConfig
from .metric import validate_metric_proof
from virtualst.native_response_field_v001 import persistence as _field
from virtualst.native_response_field_v001.model import FieldResidualPredictor, FieldPredictor
from virtualst.native_response_optimized_v001.contracts import (
    Limits, Ledger, canonical, stable_id, tensor_record, check_deadline)
from virtualst.native_response_optimized_v001.preparation import Preparation, plain

_SCHEMA = 'virtualst.native_response_metric.h_only.v001.directory'
_FIT = 'virtualst.metric.full_fit.v001'
_MODE = 'native_metric_field_inverse'
_SEAL = 'virtualst.metric.fit_result.v001'
_PRODUCTION = {'__init__.py', 'contracts.py', 'metric.py', 'learning.py', 'persistence.py'}
_TOP = {'schema', 'mode', 'metric_config', 'full_report', 'metric_proofs',
        'source_pins', 'forward', 'compatibility', 'identity'}
_REPORT = {'schema', 'mode', 'complete', 'stages', 'started', 'B_case_ids',
    'C_case_ids', 'field_spec', 'field_config', 'optimizer_meaning',
    'inverse_unknown_width', 'global_dictionary_width', 'field_coordinates',
    'energy', 'final_scaled_risk', 'calibration', 's_Z', 'c_R', 'no_final_F_refit',
    'teachers_in_deployment', 'preparation_identity', 'elapsed_seconds',
    'elapsed_scope', 'final_B_verified', 'metric_config', 'metric_proofs',
    'metric_source_pins'}
_TOKEN = object()
_METADATA = 16*1024*1024
_keys = _field._keys
_number = _field._number
_sha = _field._sha


def _charge(ledger, name, value=1):
    if ledger is not None:
        ledger.add(name, value)


def _metric_config(value):
    if type(value) is not dict:
        raise ValueError('Closed metric configuration required')
    config = MetricConfig(**value)
    if config.to_dict() != value:
        raise ValueError('Exact prospective metric configuration required')
    if config.external_reserved_bytes <= 0:
        raise ValueError('Positive declared opaque native/image/allocator reservation required')
    return config


def current_source_pins(*, ledger=None, deadline=math.inf):
    """Hash exact five metric sources plus the actual frozen field closure.

    The field traversal parses its frozen dependency imports at future runtime;
    it does not evaluate dependency code. No copied old closure is trusted.
    Metric production deliberately imports only that closure and its own files.
    """
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original source-accounting ledger required')
    check_deadline(deadline)
    package = Path(__file__).absolute().parent
    repository = package.parents[2]
    _field._plain_path(package, present=True)
    if {p.relative_to(package).as_posix() for p in package.rglob('*.py')} != _PRODUCTION:
        raise ValueError('Exact registered five-file metric package required')
    result = _field._source_snapshot(deadline=deadline, ledger=ledger)
    for name in sorted(_PRODUCTION):
        check_deadline(deadline)
        path = package/name
        size = _field._regular(path).st_size
        if size > _METADATA:
            raise ValueError('Bounded metric source file required')
        before = _field._container._signature(path)
        raw = path.read_bytes()
        _charge(ledger, 'metric_source_file_reads')
        _charge(ledger, 'metric_source_hash_bytes', len(raw))
        if len(raw) != size or _field._container._signature(path) != before:
            raise ValueError('Metric source changed during authentication')
        result.append(dict(path=path.relative_to(repository).as_posix(),
            bytes=len(raw), sha256=sha256(raw).hexdigest()))
    result.sort(key=lambda row: row['path'])
    if len({row['path'] for row in result}) != len(result):
        raise ValueError('Unique metric/frozen-field source closure required')
    check_deadline(deadline)
    return result


def _sources(supplied=None, *, ledger=None, deadline=math.inf):
    actual = current_source_pins(ledger=ledger, deadline=deadline)
    if supplied is not None and (type(supplied) is not list or supplied != actual):
        raise ValueError('Complete actual metric trainer source closure differs')
    return actual


def _validate_calibration(cal, C, alpha):
    _keys(cal, {'complete', 'alpha', 'a', 'b', 'patient_D', 'unusable',
        'prediction_seal', 'all_predictions_before_targets', 'float_checks',
        'direct_scaled_risk', 'mixture_scaled_risk', 'claim'}, 'actual metric C scalar report')
    if (cal['complete'] is not True or cal['all_predictions_before_targets'] is not True
            or type(cal['alpha']) not in (int, float) or cal['alpha'] != alpha):
        raise ValueError('Actual metric C predictions must seal before targets')
    _number(cal['a'], 'C moment'); _number(cal['b'], 'C squared moment', 0.)
    _sha(cal['prediction_seal'])
    patients = cal['patient_D']
    if (type(patients) is not dict or any(type(k) is not str or not k or len(k)>512 for k in patients)
            or any(type(v) is not int or v<0 for v in patients.values())):
        raise ValueError('Finite actual C patient denominators required')
    if (type(cal['unusable']) is not list
            or sorted(cal['unusable']) != sorted(k for k, v in patients.items() if v == 0)):
        raise ValueError('Actual unusable C patient receipt differs')
    if not C and patients:
        raise ValueError('Empty C roster cannot carry patient targets')
    usable = any(v>0 for v in patients.values())
    _field._integer(cal['float_checks'], 1 if usable else 0, 33, 'C float verification attempts')
    if usable:
        direct = _number(cal['direct_scaled_risk'], 'C direct risk', 0.)
        mixture = _number(cal['mixture_scaled_risk'], 'C mixture risk', 0.)
        if mixture > direct:
            raise ValueError('Actual metric C scalar risk verification failed')
    elif cal['direct_scaled_risk'] is not None or cal['mixture_scaled_risk'] is not None or alpha != 0.:
        raise ValueError('Unusable C must use direct scalar zero')
    if cal['claim'] != 'Finite C aggregate risk only; no unseen-patient safety':
        raise ValueError('Exact original finite C claim required')


def _validated_projection(report, *, prep, config, fs, fc, alpha, nu,
                          records, baseline_identity, s_Z, c_R, metric_config,
                          sources, ledger=None, deadline=math.inf):
    """Validate the real NEW report, then explicitly project forward counts.

    No old full-fit row is constructed or passed into an old full-fit validator.
    Only the frozen compact receipt validator is used after this admission.
    """
    check_deadline(deadline)
    _keys(report, _REPORT, 'actual complete metric fit report')
    if (report['schema'] != _FIT or report['mode'] != _MODE
            or report['complete'] is not True or report['B_case_ids'] != list(prep.B_case_ids)
            or report['field_spec'] != fs.to_dict() or report['field_config'] != fc.to_dict()
            or report['preparation_identity'] != prep.identity
            or type(report['inverse_unknown_width']) is not int or report['inverse_unknown_width'] != fs.local_dim
            or type(report['global_dictionary_width']) is not int or report['global_dictionary_width'] != fs.global_dim
            or report['no_final_F_refit'] is not True or report['final_B_verified'] is not True
            or report['teachers_in_deployment'] is not False
            or report['metric_config'] != metric_config.to_dict()
            or report['metric_source_pins'] != sources
            or report['optimizer_meaning'] != 'Finite complete-patient schedule, not optimum'
            or report['elapsed_scope'] != 'Before final report persistence; METRIC_FIT_RETURN includes sealing and persistence'):
        raise ValueError('Incomplete or mismatched actual metric fit report')
    _metric_config(report['metric_config'])
    _field._ids(report['C_case_ids'], 'metric C roster', empty=True)
    if set(report['C_case_ids']) & set(prep.B_case_ids):
        raise ValueError('Independent metric C boundary required')
    _number(alpha, 'metric alpha', 0.); _number(nu, 'metric nu', 1e-8)
    if alpha > 1:
        raise ValueError('Metric scalar outside [0,1]')
    for key in ('started', 'elapsed_seconds', 'final_scaled_risk'):
        _number(report[key], 'metric '+key, 0.)
    if (_number(report['s_Z'], 'metric coordinate unit', 1e-8) != s_Z
            or _number(report['c_R'], 'metric count unit', 0.) != c_R):
        raise ValueError('Metric full-report frozen count units differ')
    schedule = (('direct_warm', config.warm_steps),
        ('operator_initializer', config.initializer_steps), ('native_metric_joint', config.joint_steps))
    if type(report['stages']) is not list or len(report['stages']) != sum(n for _, n in schedule):
        raise ValueError('Every configured metric fit stage must commit')
    plan = ((stage, index) for stage, count in schedule for index in range(count))
    for row, (stage, index) in zip(report['stages'], plan):
        check_deadline(deadline)
        _keys(row, {'stage', 'index', 'status', 'training_value', 'verification_value'}, 'actual metric stage')
        if (row['stage'] != stage or type(row['index']) is not int or row['index'] != index
                or row['status'] != 'COMMITTED'):
            raise ValueError('Exact actual metric stage order/commit required')
        _number(row['training_value'], 'metric training risk', 0.)
        _number(row['verification_value'], 'metric verified risk', 0.)
        _charge(ledger, 'metric_report_stage_validation_rows')
    proofs = report['metric_proofs']
    if type(proofs) is not list or len(proofs) != config.joint_steps:
        raise ValueError('One actual proof per committed native metric update required')
    ancestry = {row['case_id']:row for row in prep.ancestry}
    for index, row in enumerate(proofs):
        check_deadline(deadline)
        _keys(row, {'stage', 'index', 'proof'}, 'committed metric proof row')
        if row['stage'] != 'native_metric_joint' or type(row['index']) is not int or row['index'] != index:
            raise ValueError('Committed native metric proof sequence differs')
        validate_metric_proof(row['proof'], metric_config=metric_config, config=config,
            field_spec=fs, ledger=ledger, deadline=deadline)
        old = row['proof']['old_state']
        if (old['preparation'] != prep.identity or old['B_case_ids'] != list(prep.B_case_ids)
                or old['patient_N'] != prep.patient_N
                or sorted(old['patient_N']) != list(prep.B_patient_ids)):
            raise ValueError('Metric proof actual B/preparation ancestry differs')
        for case in old['prepared']:
            check_deadline(deadline)
            original = ancestry[case['case_id']]
            if (case['patient_id'] != original['patient_id']
                    or case['supports'] != original['support_count']):
                raise ValueError('Metric proof case/patient/full-support ancestry differs')
            _charge(ledger, 'metric_proof_ancestry_validation_rows')
        _charge(ledger, 'metric_report_proof_validation_rows')
        _charge(ledger, 'metric_report_proof_validation_bytes', len(canonical(row['proof'])))
    check_deadline(deadline)
    _field._initialization(report['field_coordinates'], prep, config, fs, fc, baseline_identity)
    prepared_ids = report['field_coordinates']['ancestry']['prepared_identities']
    for row in proofs:
        for case in row['proof']['old_state']['prepared']:
            check_deadline(deadline)
            if case['identity'] != prepared_ids[case['case_id']]:
                raise ValueError('Metric proof prepared identity differs from actual initialization')
    if report['field_coordinates']['s_Z'] != s_Z or report['field_coordinates']['c_R'] != c_R:
        raise ValueError('Actual final teacher and model count units differ')
    _validate_calibration(report['calibration'], report['C_case_ids'], alpha)
    _field._validate_energy(report['energy'], prep, fs, nu, records)
    cal = report['calibration']
    compact = dict(schema='virtualst.field.deployment_receipt.v001', complete=True,
        energy=plain(report['energy']), fit=dict(complete=True, kind='field_inverse',
            B_case_ids=list(prep.B_case_ids), C_case_ids=list(report['C_case_ids']),
            stage_commits=_field._stage_counts(config, fc),
            initialization_identity=stable_id(report['field_coordinates']),
            final_teacher_refresh=report['field_coordinates']['final_teacher_refresh_complete'],
            final_B_verified=report['final_B_verified'], no_final_F_refit=report['no_final_F_refit']),
        calibration=dict(complete=True, alpha=alpha, rule='finite_C_scalar_after_all_predictions_sealed',
            prediction_seal=cal['prediction_seal'], all_predictions_before_targets=True))
    _field._validate_receipt(compact, prep, config, fs, fc, alpha, nu, records)
    check_deadline(deadline)
    _charge(ledger, 'metric_full_report_validation_bytes', len(canonical(report)))
    return compact


def _compatibility(config, fc):
    return dict(schema='virtualst.metric.forward_projection.v001',
        rule='Validated actual metric full report to compact unchanged forward-family completion counts',
        native_stage='native_metric_joint', compact_forward_stage='field_native_joint',
        stage_commits=_field._stage_counts(config, fc),
        bare_inner_old_api='LOADABLE_WITHOUT_METRIC_TRAINING_AUTHENTICATION')


class MetricFitResult:
    """Token-sealed immutable report/identity and a guarded frozen predictor."""
    __slots__ = ('_predictor', '_report', '_identity', '_forward_identity', '_locked')
    def __init__(self, token, predictor, report, forward_identity):
        if token is not _TOKEN:
            raise TypeError('Use seal_fit_result after actual complete metric fitting')
        raw = canonical(report)
        identity = stable_id(dict(schema=_SEAL, full_report=report, forward_bundle_identity=forward_identity))
        for name, value in (('_predictor', predictor), ('_report', raw), ('_identity', identity),
                ('_forward_identity', forward_identity), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Metric fit result is sealed and immutable')
        object.__setattr__(self, name, value)
    @property
    def predictor(self): return self._predictor
    @property
    def report(self): return json.loads(self._report)
    @property
    def identity(self): return self._identity
    @property
    def metric_config(self): return MetricConfig(**self.report['metric_config'])


def seal_fit_result(model, prep, alpha, nu, report, *, metric_config,
                    ledger=None, deadline=math.inf):
    """Strict NEW completion admission precedes original predictor freezing."""
    if (type(model) is not FieldResidualPredictor or type(prep) is not Preparation
            or type(metric_config) is not MetricConfig):
        raise TypeError('Exact owned field model/preparation and metric config required')
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Original completion ledger required')
    check_deadline(deadline); prep.validate(); model._field_guard()
    if model.prep.identity != prep.identity:
        raise ValueError('Actual metric model/preparation identity differs')
    sources = _sources(report.get('metric_source_pins') if type(report) is dict else None,
        ledger=ledger, deadline=deadline)
    records = {}
    for prefix, values in (('preparation.', prep.state_dict()), ('model.', model.state_dict())):
        for key, value in values.items():
            check_deadline(deadline); records[prefix+key] = tensor_record(value)
            _charge(ledger, 'metric_sealing_state_hash_bytes', value.numel()*value.element_size())
    compact = _validated_projection(report, prep=prep, config=model.config, fs=model.field_spec,
        fc=model.field_config, alpha=alpha, nu=nu, records=records,
        baseline_identity=model.baseline.frozen_identity, s_Z=float(model.s_Z), c_R=float(model.c_R),
        metric_config=metric_config, sources=sources, ledger=ledger, deadline=deadline)
    predictor = FieldPredictor(model, prep, alpha, nu, compact)
    bundle, _ = _field.state_bundle(predictor)
    check_deadline(deadline)
    result = MetricFitResult(_TOKEN, predictor, report, bundle['identity'])
    _charge(ledger, 'metric_fit_result_seals')
    return result


def _result_bundle(result, *, sources, ledger, deadline):
    if type(result) is not MetricFitResult:
        raise TypeError('Sealed actual MetricFitResult required; bare forward predictor is insufficient')
    check_deadline(deadline)
    meta, state = _field.state_bundle(result.predictor)
    report = result.report
    config, fs, fc, _, _, _ = _field._architecture(meta)
    compact = _validated_projection(report, prep=result.predictor.prep, config=config, fs=fs, fc=fc,
        alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
        baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
        c_R=float(state['model.c_R']), metric_config=result.metric_config,
        sources=sources, ledger=ledger, deadline=deadline)
    if (meta['receipt'] != compact or meta['identity'] != result._forward_identity
            or result.identity != stable_id(dict(schema=_SEAL, full_report=report,
                forward_bundle_identity=meta['identity']))):
        raise ValueError('Sealed metric fit result or forward state changed')
    return meta


class CheckedMetricDeployment:
    """Immutable two-level lease; no model, arrays, targets or factory retained."""
    __slots__ = ('_root', '_raw', '_lease', '_inner', '_costs', '_locked')
    def __init__(self, token, root, raw, lease, inner, costs):
        if token is not _TOKEN:
            raise TypeError('Use pure metric outer-envelope preflight')
        for name, value in (('_root', root), ('_raw', raw), ('_lease', lease),
                ('_inner', inner), ('_costs', canonical(costs)), ('_locked', True)):
            object.__setattr__(self, name, value)
    def __setattr__(self, name, value):
        if getattr(self, '_locked', False):
            raise AttributeError('Checked metric deployment is immutable')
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


def _outer_members(root, *, metadata_present, deadline):
    expected = {'forward'} | ({'metadata.json'} if metadata_present else set())
    names = set()
    for path in root.iterdir():
        check_deadline(deadline)
        names.add(path.name)
        if len(names)>len(expected):
            raise ValueError('Exact completed metric outer inventory required; failed/partial/extras unloadable')
    if names != expected:
        raise ValueError('Exact completed metric outer inventory required; failed/partial/extras unloadable')


def _inventory_bytes(root, limits, outer_bytes, *, metadata_present, deadline):
    check_deadline(deadline)
    _outer_members(root, metadata_present=metadata_present, deadline=deadline)
    inner = _field._plain_path(root/'forward', present=True)
    total = outer_bytes
    for index, member in enumerate(inner.iterdir()):
        check_deadline(deadline)
        if index>=8193:
            raise ValueError('Bounded field member inventory required')
        total += _field._regular(member).st_size
        if total > min(limits.max_artifact_bytes, limits.max_store_bytes):
            raise ValueError('Aggregate metric outer metadata + inner metadata/numeric quota exceeded')
    return total


def _validate_outer(root, manifest, raw, inner, sources, limits, *, ledger, deadline):
    _keys(manifest, _TOP, 'metric method outer envelope')
    if manifest['schema'] != _SCHEMA or manifest['mode'] != _MODE:
        raise ValueError('Own metric method envelope schema/mode required')
    _sha(manifest['identity'])
    if manifest['identity'] != stable_id({k:v for k,v in manifest.items() if k!='identity'}):
        raise ValueError('Metric outer envelope identity mismatch')
    if manifest['source_pins'] != sources:
        raise ValueError('Metric outer trainer source closure differs')
    metric_config = _metric_config(manifest['metric_config'])
    report = manifest['full_report']
    if type(report) is not dict or report.get('metric_proofs') != manifest['metric_proofs']:
        raise ValueError('Exact original metric full report/proof binding required')
    meta = inner.bundle
    config, fs, fc, _, _, _ = _field._architecture(meta)
    forward = manifest['forward']
    _keys(forward, {'directory', 'identity', 'bundle_identity', 'metadata_sha256',
        'metadata_bytes', 'numeric_file_bytes'}, 'metric inner forward binding')
    inner_meta = inner.metadata
    numeric = sum(row['file_bytes'] for row in inner_meta['arrays'].values())
    if (forward != dict(directory='forward', identity=inner.identity, bundle_identity=meta['identity'],
            metadata_sha256=sha256(inner._raw).hexdigest(), metadata_bytes=len(inner._raw), numeric_file_bytes=numeric)
            or any(type(forward[key]) is not int for key in ('metadata_bytes', 'numeric_file_bytes'))):
        raise ValueError('Metric outer/inner capsule identity/bytes binding differs')
    if manifest['compatibility'] != _compatibility(config, fc):
        raise ValueError('Explicit metric-to-compact forward projection required')
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        state = _field._StateView(inner._root, inner_meta['arrays'], deadline, costs)
        prep = Preparation({key:state['preparation.'+key] for key in
            ('c_B', 'initial_means', 'mean', 'scale', 'projection', 'centers')}, meta['preparation'])
        compact = _validated_projection(report, prep=prep, config=config, fs=fs, fc=fc,
            alpha=meta['alpha'], nu=meta['nu'], records=meta['state_specs'],
            baseline_identity=stable_id(meta['frozen_direct']), s_Z=float(state['model.s_Z']),
            c_R=float(state['model.c_R']), metric_config=metric_config, sources=sources,
            ledger=ledger, deadline=deadline)
        if compact != meta['receipt']:
            raise ValueError('Metric report compact projection differs from inner receipt')
    finally:
        _charge(ledger, 'metric_provenance_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'metric_provenance_numeric_read_calls', costs['numeric_read_calls'])
    _charge(ledger, 'metric_outer_metadata_hash_bytes', len(raw))
    check_deadline(deadline)


def _preflight(directory, *, limits, source_pins, ledger=None, deadline=math.inf):
    if type(limits) is not Limits or (ledger is not None and type(ledger) is not Ledger):
        raise TypeError('Exact original metric deployment limits/ledger required')
    check_deadline(deadline)
    root = _field._plain_path(directory, present=True)
    _outer_members(root, metadata_present=True, deadline=deadline)
    lease = _field._root_lease(root)
    manifest, raw = _field._read_metadata(root, limits)
    _charge(ledger, 'metric_outer_metadata_read_bytes', len(raw))
    _charge(ledger, 'metric_outer_metadata_read_calls')
    _keys(manifest, _TOP, 'metric method outer envelope')
    total = _inventory_bytes(root, limits, len(raw), metadata_present=True, deadline=deadline)
    sources = _sources(source_pins, ledger=ledger, deadline=deadline)
    inner = _field._preflight(root/'forward', limits=limits, source_pins=None,
        deadline=deadline, ledger=ledger)
    _charge(ledger, 'metric_inner_metadata_read_bytes', 2*len(inner._raw))
    _charge(ledger, 'metric_inner_metadata_read_calls', 2)
    _validate_outer(root, manifest, raw, inner, sources, limits, ledger=ledger, deadline=deadline)
    _, final_raw = _field._read_metadata(root, limits)
    _charge(ledger, 'metric_outer_metadata_read_bytes', len(final_raw))
    _charge(ledger, 'metric_outer_metadata_read_calls')
    if (_field._root_lease(root) != lease or final_raw != raw
            or _field._root_lease(inner._root) != inner._lease):
        raise ValueError('Metric outer/inner lease changed during pure preflight')
    check_deadline(deadline)
    return CheckedMetricDeployment(_TOKEN, root, raw, lease, inner,
        dict(total_artifact_bytes=total, outer_metadata_bytes=len(raw), inner=inner.costs))


def preflight_h_only(directory, *, limits, source_pins=None, ledger=None, deadline=math.inf):
    """Pure strict two-level validation, with no model or factory argument."""
    return _preflight(directory, limits=limits, source_pins=source_pins, ledger=ledger, deadline=deadline)


def _failure(root, error, phase):
    try:
        raw = canonical(dict(schema=_SCHEMA+'.failure', status='UNLOADABLE', phase=phase,
            error_type=type(error).__name__, reason=str(error)[:2048]))
        with (root/'FAILED.json').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    except BaseException as receipt_error:
        error.add_note('Metric failure receipt unavailable: '+type(receipt_error).__name__)


def save_h_only(result, directory, *, limits, ledger, deadline, source_pins=None):
    if type(limits) is not Limits or type(ledger) is not Ledger:
        raise TypeError('Original metric limits/ledger required')
    root = _field._plain_path(directory, present=False)
    root.mkdir(parents=True, exist_ok=False)
    phase = 'metric_result_admission'
    try:
        check_deadline(deadline)
        sources = _sources(source_pins, ledger=ledger, deadline=deadline)
        bundle = _result_bundle(result, sources=sources, ledger=ledger, deadline=deadline)
        if bundle['execution']['limits'] != limits.to_dict():
            raise ValueError('Exact saved metric execution limits required')
        phase = 'inner_forward_export'
        _field.save_h_only(result.predictor, root/'forward', limits=limits, ledger=ledger,
            deadline=deadline)
        inner = _field._preflight(root/'forward', limits=limits, source_pins=None,
            ledger=ledger, deadline=deadline)
        if inner.bundle != bundle:
            raise ValueError('Forward state changed during metric export')
        config, _, fc, _, _, _ = _field._architecture(bundle)
        numeric = sum(row['file_bytes'] for row in inner.metadata['arrays'].values())
        manifest = dict(schema=_SCHEMA, mode=_MODE, metric_config=result.metric_config.to_dict(),
            full_report=result.report, metric_proofs=result.report['metric_proofs'], source_pins=sources,
            forward=dict(directory='forward', identity=inner.identity, bundle_identity=bundle['identity'],
                metadata_sha256=sha256(inner._raw).hexdigest(), metadata_bytes=len(inner._raw), numeric_file_bytes=numeric),
            compatibility=_compatibility(config, fc))
        manifest['identity'] = stable_id(manifest)
        raw = canonical(manifest)
        if len(raw)>_METADATA:
            raise ValueError('Bounded metric outer metadata required')
        phase = 'two_level_draft_preflight'
        total = _inventory_bytes(root, limits, len(raw), metadata_present=False, deadline=deadline)
        _validate_outer(root, manifest, raw, inner, sources, limits, ledger=ledger, deadline=deadline)
        _sources(sources, ledger=ledger, deadline=deadline)
        if _field._root_lease(inner._root) != inner._lease:
            raise ValueError('Inner forward changed before outer commit')
        phase = 'outer_metadata_commit'
        check_deadline(deadline)
        with (root/'metadata.partial').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        check_deadline(deadline)
        (root/'metadata.partial').rename(root/'metadata.json')
        _charge(ledger, 'metric_outer_metadata_commits')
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
        raise ValueError('Metric outer/inner capsule changed after admission')


def load_h_only(checked, *, factory, device, limits, ledger, deadline):
    """Both preflights and exact device precede factory; both rechecked after."""
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    if (type(checked) is not CheckedMetricDeployment or type(limits) is not Limits
            or type(ledger) is not Ledger):
        raise TypeError('Own checked metric outer envelope and original limits/ledger required')
    if not callable(factory):
        raise TypeError('Declared genuine unchanged forward factory required')
    check_deadline(deadline)
    fresh = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
    _unchanged(checked, fresh)
    if fresh.bundle['execution']['limits'] != limits.to_dict():
        raise ValueError('Exact saved metric execution limits required before factory')
    if type(device) is not str or device != fresh.bundle['image_spec']['device']:
        raise ValueError('Exact saved metric image device required before factory')
    engine = None
    costs = dict(numeric_read_calls=0, numeric_read_bytes=0)
    try:
        engine = ImageEngine(factory, device=device,
            base_reference=fresh.bundle['image_spec']['base_reference'], limits=limits, ledger=ledger)
        # The factory is caller code. It may have changed either layer, so both
        # levels are authenticated again BEFORE restoring any fitted parameter.
        before_restore = _preflight(checked.directory, limits=limits,
            source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, before_restore)
        if engine.image_spec != before_restore.bundle['image_spec']:
            raise ValueError('Genuine metric forward factory ancestry differs')
        inner = before_restore._inner
        predictor = _field.restore_bundle(inner.bundle,
            _field._StateView(inner._root, inner.metadata['arrays'], deadline, costs), engine)
        after = _preflight(checked.directory, limits=limits, source_pins=None, ledger=ledger, deadline=deadline)
        _unchanged(checked, after)
        bundle, _ = _field.state_bundle(predictor)
        if bundle != after.bundle:
            raise ValueError('Restored metric forward identity differs')
        check_deadline(deadline)
        _charge(ledger, 'metric_deployment_load_returns')
        return predictor, engine, after.provenance
    except BaseException:
        if engine is not None and callable(getattr(engine, 'close', None)):
            engine.close()
        raise
    finally:
        _charge(ledger, 'metric_restore_numeric_read_bytes', costs['numeric_read_bytes'])
        _charge(ledger, 'metric_restore_numeric_read_calls', costs['numeric_read_calls'])
