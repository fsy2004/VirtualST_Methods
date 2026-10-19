"""All-five H-only prediction seal, once-held truth, and saved-only scoring.

Files are cooperative integrity artifacts, not a malicious-Python sandbox. No
model/factory/original-path reader is used by prediction preflight or score_saved.
"""
from __future__ import annotations

from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from virtualst.native_query_v001.persistence import (
    MAX_METADATA_BYTES, MAX_ARCHIVE_BYTES, MAX_ELEMENTS, MAX_HEADER_BYTES,
    _plain_path, _read_file, _json_domain, _unique_pairs,
)
from .contracts import (ARM_IDS, NativeHOnlyBatch, canonical, identity, checked_ids,
    checked_sha, array_identity, image_tensor_digest, deadline_check)
from .data import NativeStudyPlan, NativeTruth, validate_native_truth, _check_H

PREDICTION_SCHEMA = 'virtualst.native_paradigm.prediction_seal.v001'
EVALUATION_SCHEMA = 'virtualst.native_paradigm.evaluation.v001'
SCORE_SCHEMA = 'virtualst.native_paradigm.saved_score.v001'
SCORE_RECIPE = 'native_masked_case_patient_source_descriptive_risk_v001'
MAX_RECORDS = 8192
MAX_SET_BYTES = 2 * 1024**3


def _plain(value):
    _json_domain(value)
    raw = canonical(value)
    if len(raw) > MAX_METADATA_BYTES: raise ValueError('Bounded plain evaluation metadata required')
    return json.loads(raw)


def _keys(value, expected, label):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(label + ' has missing or unknown fields')


def _sealed(value):
    value = _plain(value)
    if 'identity' in value: raise ValueError('Identity is assigned only after complete metadata')
    return dict(value, identity=identity(value))


def _check_identity(value):
    if type(value) is not dict: raise ValueError('Plain identity-bearing metadata required')
    checked_sha(value.get('identity'))
    if identity({key: item for key, item in value.items() if key != 'identity'}) != value['identity']:
        raise ValueError('Saved metadata identity mismatch')


def _read_json(path):
    raw = _read_file(path, MAX_METADATA_BYTES)
    try:
        value = json.loads(raw, object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError, RecursionError) as error:
        raise ValueError('Invalid bounded plain JSON') from error
    return _plain(value)


def _write_json(path, value):
    raw = canonical(_plain(value))
    with _plain_path(path).open('xb') as handle: handle.write(raw)
    return dict(name=Path(path).name, bytes=len(raw), sha256=sha256(raw).hexdigest())


def _inventory(directory, expected):
    directory = _plain_path(directory, directory=True)
    if not directory.is_dir(): raise ValueError('Existing plain evaluation directory required')
    if (directory / 'FAILED.json').exists(): raise ValueError('Failed/partial output is unloadable')
    found = set()
    for path in directory.iterdir():
        _plain_path(path)
        if not path.is_file(): raise ValueError('Only declared plain files are admitted')
        found.add(path.name)
    if found != set(expected): raise ValueError('Missing or unknown saved evaluation files')
    return directory


def _failure(directory, error, phase):
    directory = _plain_path(directory, directory=True)
    if directory.is_dir() and not (directory / 'FAILED.json').exists():
        _write_json(directory / 'FAILED.json', dict(schema='virtualst.native_paradigm.evaluation_failure.v001',
            status='FAILED_UNLOADABLE', phase=str(phase)[:128], error_type=type(error).__name__))


def _plan(plan):
    if type(plan) is not NativeStudyPlan: raise TypeError('Exact NativeStudyPlan required')
    plan.identity
    result = NativeStudyPlan.from_metadata(plan.metadata())
    if not result.held_case_ids: raise ValueError('Nonempty declared held case inventory required')
    if (result.protocol['primary_contrast'] == 'MEAN_CASE_RELATIVE'
            and result.protocol['aggregation'] != 'CASE'):
        raise ValueError('MEAN_CASE_RELATIVE primary requires CASE aggregation')
    return result


def _model_refs(value):
    _keys(value, ARM_IDS, 'Exact five-arm model references')
    for model_id in value.values(): checked_sha(model_id)
    return dict(value)


def _deadline(value):
    if type(value) not in (int, float) or math.isnan(value) or value == -math.inf:
        raise ValueError('Explicit monotonic deadline or positive infinity required')
    deadline_check(value)
    return value


def _matrix(value, shape, *, dtype, finite=True, nonnegative=False):
    if isinstance(value, torch.Tensor):
        if (value.device.type != 'cpu' or value.dtype != torch.float64
                or value.requires_grad or dtype != 'float64'):
            raise ValueError('Detached CPU64 prediction tensor required')
        value = value.numpy()
    if (type(value) is not np.ndarray or value.dtype != np.dtype(dtype)
            or value.shape != tuple(shape) or value.size > MAX_ELEMENTS
            or value.nbytes + MAX_HEADER_BYTES + 12 > MAX_ARCHIVE_BYTES):
        raise ValueError('Bounded exact dtype/shape plain numeric array required')
    if finite and not np.isfinite(value).all(): raise ValueError('Finite prediction values required')
    if nonnegative and np.any(value < 0): raise ValueError('Nonnegative native means required')
    return np.array(value, order='C', copy=True)


def _array_record(name, array, raw):
    return dict(name=name, shape=list(array.shape), dtype=array.dtype.name, bytes=len(raw),
        sha256=sha256(raw).hexdigest(), data_sha256=sha256(array.tobytes(order='C')).hexdigest())


def _write_array(directory, name, array, deadline):
    deadline_check(deadline)
    if (type(array) is not np.ndarray or array.size > MAX_ELEMENTS
            or array.nbytes + MAX_HEADER_BYTES + 12 > MAX_ARCHIVE_BYTES):
        raise ValueError('Bounded owned numeric array required before NPY serialization')
    stream = io.BytesIO(); np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=False)
    raw = stream.getvalue()
    if len(raw) > MAX_ARCHIVE_BYTES: raise ValueError('NPY exceeds bounded array size')
    with _plain_path(directory / name).open('xb') as handle: handle.write(raw)
    deadline_check(deadline)
    return _array_record(name, array, raw)


def _array_spec(record, name, shape, dtype):
    _keys(record, ('name', 'shape', 'dtype', 'bytes', 'sha256', 'data_sha256'), 'NPY array record')
    if (type(record['name']) is not str or record['name'] != name or Path(name).name != name
            or type(record['shape']) is not list or record['shape'] != list(shape)
            or any(type(axis) is not int for axis in record['shape'])
            or record['dtype'] != dtype or any(type(axis) is not int or axis < 1 for axis in shape)
            or math.prod(shape) > MAX_ELEMENTS or type(record['bytes']) is not int
            or not 10 <= record['bytes'] <= MAX_ARCHIVE_BYTES):
        raise ValueError('Exact bounded array name/shape/dtype/bytes required')
    checked_sha(record['sha256']); checked_sha(record['data_sha256'])
    if not math.prod(shape) * np.dtype(dtype).itemsize + 10 <= record['bytes'] <= math.prod(shape) * np.dtype(dtype).itemsize + MAX_HEADER_BYTES + 12:
        raise ValueError('NPY payload/header size mismatch')


def _read_array(directory, record, name, shape, dtype):
    """Validate exact bounded NPY header before allocating a numerical array."""
    _array_spec(record, name, shape, dtype)
    raw = _read_file(directory / name, MAX_ARCHIVE_BYTES)
    if len(raw) != record['bytes'] or sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('NPY saved-byte identity mismatch')
    stream = io.BytesIO(raw)
    try:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0)): raise ValueError('Only plain NPY1/2 admitted')
        length_size = 2 if version == (1, 0) else 4
        length = stream.read(length_size)
        if len(length) != length_size or int.from_bytes(length, 'little') > MAX_HEADER_BYTES:
            raise ValueError('Bounded NPY header required')
        stream.seek(8)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        actual_shape, fortran, actual_dtype = reader(stream, max_header_size=MAX_HEADER_BYTES)
        offset = stream.tell()
    except (EOFError, TypeError, OverflowError) as error:
        raise ValueError('Invalid bounded NPY header') from error
    expected_dtype = np.dtype(dtype)
    if (tuple(actual_shape) != tuple(shape) or any(type(axis) is not int for axis in actual_shape)
            or fortran or actual_dtype.hasobject or actual_dtype != expected_dtype
            or actual_dtype.str not in ('<f8', '|b1') or offset > MAX_HEADER_BYTES + 12
            or offset + math.prod(shape) * expected_dtype.itemsize != len(raw)):
        raise ValueError('NPY header shape/dtype/order/length mismatch')
    body = memoryview(raw)[offset:]
    if sha256(body).hexdigest() != record['data_sha256']: raise ValueError('NPY data hash mismatch')
    if dtype == 'bool' and np.any(np.frombuffer(body, dtype=np.uint8) > 1):
        raise ValueError('Canonical bool NPY payload must contain only zero/one bytes')
    return np.frombuffer(body, dtype=expected_dtype).reshape(shape).copy()


def _H_identity(image):
    return identity(dict(case_id=image.case_id, patient_id=image.patient_id,
        support_ids=list(image.support_ids), input_recipe_id=image.input_recipe_id,
        geometry_feature_names=list(image.geometry_feature_names),
        arrays={name: image_tensor_digest(getattr(image, name)) for name in
            ('local_views', 'context_views', 'native_weights', 'token_positions', 'geometry')}))


def _prediction_name(case_index, arm_index): return f'prediction_{case_index:04d}_{arm_index:02d}.npy'


def _prediction_metadata(plan, manifest, directory, *, files=None):
    _keys(manifest, ('schema', 'complete', 'study_metadata', 'study_identity', 'panel_gene_ids',
        'panel_identity', 'model_refs', 'input_recipe_id', 'records', 'identity'), 'Prediction seal')
    _check_identity(manifest)
    if (manifest['schema'] != PREDICTION_SCHEMA or manifest['complete'] is not True
            or manifest['study_metadata'] != plan.metadata() or manifest['study_identity'] != plan.identity
            or manifest['input_recipe_id'] != plan.input_recipe_id):
        raise ValueError('Prediction seal/plan/input recipe mismatch')
    genes = checked_ids(manifest['panel_gene_ids'], 'common prediction panel')
    checked_sha(manifest['panel_identity']); refs = _model_refs(manifest['model_refs'])
    records = manifest['records']
    if type(records) is not list or len(records) != len(ARM_IDS) * len(plan.held_case_ids) or len(records) > MAX_RECORDS:
        raise ValueError('Exact ALL5 by held-case prediction inventory required')
    expected_names = [_prediction_name(case_index, arm_index)
        for case_index in range(len(plan.held_case_ids)) for arm_index in range(len(ARM_IDS))]
    if files is not None: _inventory(directory, set(expected_names) | set(files))
    total_bytes = 0; H_ids = {}
    for index, record in enumerate(records):
        case_index, arm_index = divmod(index, len(ARM_IDS))
        arm, case = ARM_IDS[arm_index], plan.case(plan.held_case_ids[case_index])
        _keys(record, ('arm_id', 'case_id', 'model_patient_id', 'case_identity', 'support_ids',
            'gene_ids', 'input_recipe_id', 'H_identity', 'model_identity', 'array'), 'Prediction record')
        if (record['arm_id'] != arm or record['case_id'] != case.case_id
                or record['model_patient_id'] != case.model_patient_id or record['case_identity'] != case.identity
                or record['support_ids'] != list(case.support_ids) or record['gene_ids'] != list(genes)
                or record['input_recipe_id'] != plan.input_recipe_id or record['model_identity'] != refs[arm]):
            raise ValueError('Prediction case/patient/panel/support/model identity mismatch')
        checked_sha(record['H_identity'])
        previous = H_ids.setdefault(case.case_id, record['H_identity'])
        if previous != record['H_identity']: raise ValueError('Arms received different H inputs for one case')
        name = expected_names[index]
        _array_spec(record['array'], name, (len(case.support_ids), len(genes)), 'float64')
        total_bytes += record['array']['bytes']
        if total_bytes > MAX_SET_BYTES: raise ValueError('Prediction set exceeds total byte bound')
    # Validate the entire roster and allocation bounds before reading any payload.
    for record in records:
        case = plan.case(record['case_id'])
        value = _read_array(directory, record['array'], record['array']['name'],
            (len(case.support_ids), len(genes)), 'float64')
        if not np.isfinite(value).all() or np.any(value < 0): raise ValueError('Invalid saved native mean domain')
    return _plain(records)


class PredictionWriter:
    def __init__(self, plan, directory, *, panel_gene_ids, panel_identity, model_refs,
                 input_recipe_id, deadline=math.inf):
        self._plan = _plan(plan)
        self._genes = checked_ids(panel_gene_ids, 'common prediction panel')
        checked_sha(panel_identity); checked_sha(input_recipe_id)
        if input_recipe_id != self._plan.input_recipe_id: raise ValueError('Prediction input recipe differs from study')
        self._refs = _model_refs(model_refs); self._panel_identity = panel_identity
        if len(ARM_IDS) * len(self._plan.held_case_ids) > MAX_RECORDS: raise ValueError('Prediction inventory bound exceeded')
        deadline = _deadline(deadline); self._directory = _plain_path(directory, directory=True)
        self._directory.mkdir(exist_ok=False)
        self._deadline, self._records, self._H_ids = deadline, {}, {}
        self._finished = self._failed = False

    def add(self, arm_id, H_batch, means):
        if self._finished or self._failed: raise ValueError('Prediction writer is already sealed or failed')
        try:
            deadline_check(self._deadline)
            if arm_id not in ARM_IDS or type(H_batch) is not NativeHOnlyBatch:
                raise ValueError('Declared arm and separate H-only batch required')
            if H_batch.case_id not in self._plan.held_case_ids: raise ValueError('Only declared held H is admitted')
            case = self._plan.case(H_batch.case_id); _check_H(case, H_batch)
            key = (case.case_id, arm_id)
            if key in self._records: raise ValueError('Duplicate arm/case prediction is forbidden')
            H_id = _H_identity(H_batch)
            if self._H_ids.setdefault(case.case_id, H_id) != H_id:
                raise ValueError('All arms must receive the exact same H input')
            value = _matrix(means, (len(case.support_ids), len(self._genes)), dtype='float64', nonnegative=True)
            name = _prediction_name(self._plan.held_case_ids.index(case.case_id), ARM_IDS.index(arm_id))
            record = dict(arm_id=arm_id, case_id=case.case_id, model_patient_id=case.model_patient_id,
                case_identity=case.identity, support_ids=list(case.support_ids), gene_ids=list(self._genes),
                input_recipe_id=self._plan.input_recipe_id, H_identity=H_id, model_identity=self._refs[arm_id],
                array=_write_array(self._directory, name, value, self._deadline))
            self._records[key] = record
            return _plain(record)
        except Exception as error:
            self.fail(error, phase='prediction_add'); raise

    def finish(self):
        if self._finished or self._failed: raise ValueError('Prediction writer is already sealed or failed')
        try:
            expected = [(case, arm) for case in self._plan.held_case_ids for arm in ARM_IDS]
            if set(self._records) != set(expected): raise ValueError('ALL5 by exact held inventory must finish before seal')
            manifest = _sealed(dict(schema=PREDICTION_SCHEMA, complete=True,
                study_metadata=self._plan.metadata(), study_identity=self._plan.identity,
                panel_gene_ids=list(self._genes), panel_identity=self._panel_identity,
                model_refs=self._refs, input_recipe_id=self._plan.input_recipe_id,
                records=[self._records[key] for key in expected]))
            _prediction_metadata(self._plan, manifest, self._directory, files=())
            deadline_check(self._deadline)
            _write_json(self._directory / 'manifest.json', manifest)
            deadline_check(self._deadline); self._finished = True
            return _plain(manifest)
        except Exception as error:
            self.fail(error, phase='prediction_seal'); raise

    def fail(self, error, phase='prediction'):
        if self._finished: raise ValueError('A complete immutable prediction seal cannot be failed later')
        self._failed = True
        _failure(self._directory, error, phase)


def preflight_prediction_set(plan, directory):
    plan = _plan(plan); directory = _plain_path(directory, directory=True)
    manifest = _read_json(directory / 'manifest.json')
    records = _prediction_metadata(plan, manifest, directory, files=('manifest.json',))
    if _read_json(directory / 'manifest.json') != manifest: raise ValueError('Prediction seal changed during preflight')
    return dict(manifest=manifest, records=records, directory=str(directory))


def _align_truth(case, genes, truth_metadata, Y, M):
    if truth_metadata['case_id'] != case.case_id: raise ValueError('Held truth case identity mismatch')
    if (case.source_id is not None and truth_metadata['source_id'] is not None
            and case.source_id != truth_metadata['source_id']): raise ValueError('Held truth source identity mismatch')
    support_lookup = {value: i for i, value in enumerate(truth_metadata['support_ids'])}
    if set(case.support_ids) != set(support_lookup):
        raise ValueError('Truth must have the exact original held support set')
    rows = [support_lookup[value] for value in case.support_ids]
    lookup = {value: i for i, value in enumerate(truth_metadata['gene_ids'])}
    if not set(genes) <= set(lookup): raise ValueError('Original truth misses a declared common panel gene')
    columns = [lookup[gene] for gene in genes]
    out, mask = Y[np.ix_(rows, columns)], M[np.ix_(rows, columns)]
    out, mask = validate_native_truth(out, mask, support_ids=case.support_ids, gene_ids=genes)
    return out, mask


def _relative(value, comparator, *, unavailable=None):
    if unavailable: return dict(status=unavailable, value=None, percent=None)
    if comparator == 0: return dict(status='UNDEFINED_ZERO_COMPARATOR', value=None, percent=None)
    result = 1. - value / comparator
    if not math.isfinite(result) or not math.isfinite(100 * result):
        return dict(status='UNDEFINED_NONFINITE_RATIO', value=None, percent=None)
    return dict(status='DEFINED', value=result, percent=100 * result)


def _score(plan, prediction_manifest, predictions, aligned_truth):
    protocol = plan.protocol; case_rows = []
    patient_parts = {}
    for case_id in plan.held_case_ids:
        case = plan.case(case_id); Y, M = aligned_truth[case_id]
        n = int(M.sum())
        if n == 0: raise ValueError('Empty held panel observations cannot be dropped')
        arms = {}
        for arm in ARM_IDS:
            with np.errstate(over='raise', invalid='raise'):
                sse = float(np.square(predictions[(case_id, arm)][M] - Y[M]).sum(dtype=np.float64))
            if not math.isfinite(sse): raise FloatingPointError('Nonfinite native held SSE')
            arms[arm] = dict(sse=sse, n_obs=n, risk=sse / n)
        case_rows.append(dict(case_id=case_id, model_patient_id=case.model_patient_id,
            source_id=case.source_id, arms=arms))
        patient_parts.setdefault(case.model_patient_id, []).append(case_rows[-1])
    patients = []
    for patient, rows in sorted(patient_parts.items()):
        n = sum(row['arms'][ARM_IDS[0]]['n_obs'] for row in rows)
        values = {arm: dict(sse=math.fsum(row['arms'][arm]['sse'] for row in rows), n_obs=n)
            for arm in ARM_IDS}
        for value in values.values(): value['risk'] = value['sse'] / n
        patients.append(dict(model_patient_id=patient, case_ids=[row['case_id'] for row in rows],
            source_ids=sorted({row['source_id'] for row in rows if row['source_id'] is not None}), arms=values))
    case_agg = {arm: math.fsum(row['arms'][arm]['risk'] for row in case_rows) / len(case_rows) for arm in ARM_IDS}
    patient_agg = {arm: math.fsum(row['arms'][arm]['risk'] for row in patients) / len(patients) for arm in ARM_IDS}
    sources = []; unknown = [row['case_id'] for row in case_rows if row['source_id'] is None]
    if unknown:
        source_status, source_agg = 'UNAVAILABLE_UNKNOWN_SOURCE', None
    else:
        parents = {source: source for row in patients for source in row['source_ids']}
        def root(source):
            while parents[source] != source:
                parents[source] = parents[parents[source]]; source = parents[source]
            return source
        for row in patients:
            first = row['source_ids'][0]
            for source in row['source_ids'][1:]: parents[root(source)] = root(first)
        components = {}
        for source in sorted(parents): components.setdefault(root(source), []).append(source)
        for members in sorted(components.values()):
            own = [row for row in patients if set(row['source_ids']) & set(members)]
            sources.append(dict(source_ids=members, model_patient_ids=[row['model_patient_id'] for row in own],
                arms={arm: math.fsum(row['arms'][arm]['risk'] for row in own) / len(own) for arm in ARM_IDS}))
        source_agg = {arm: math.fsum(row['arms'][arm] for row in sources) / len(sources) for arm in ARM_IDS}
        source_status = 'AVAILABLE_CONSERVATIVE_SOURCE_COMPONENTS' if any(len(row['source_ids']) > 1 for row in sources) else 'AVAILABLE'
    aggregates = dict(CASE=dict(status='AVAILABLE', arms=case_agg),
        PATIENT=dict(status='AVAILABLE', arms=patient_agg),
        SOURCE=dict(status=source_status, arms=source_agg, unknown_case_ids=unknown))
    primary, comparator = protocol['primary_arm'], protocol['comparator_arm']
    case_contrasts = [dict(case_id=row['case_id'], **_relative(row['arms'][primary]['risk'],
        row['arms'][comparator]['risk'])) for row in case_rows]
    if all(row['status'] == 'DEFINED' for row in case_contrasts):
        mean = math.fsum(row['value'] for row in case_contrasts) / len(case_contrasts)
        mean_relative = dict(status='DEFINED', value=mean, percent=100 * mean)
    else:
        mean_relative = dict(status='UNDEFINED_AT_LEAST_ONE_CASE_CONTRAST', value=None, percent=None)
    mean_relative.update(case_values=case_contrasts, defined_cases=sum(row['status'] == 'DEFINED' for row in case_contrasts), total_cases=len(case_rows))
    ratios = {aggregation: _relative(0., 0., unavailable=value['status']) if value['arms'] is None else
        _relative(value['arms'][primary], value['arms'][comparator]) for aggregation, value in aggregates.items()}
    chosen = mean_relative if protocol['primary_contrast'] == 'MEAN_CASE_RELATIVE' else ratios[protocol['aggregation']]
    return _sealed(dict(schema=SCORE_SCHEMA, complete=True, recipe=SCORE_RECIPE,
        study_identity=plan.identity, prediction_seal_identity=prediction_manifest['identity'],
        panel_identity=prediction_manifest['panel_identity'], panel_gene_ids=prediction_manifest['panel_gene_ids'],
        model_refs=prediction_manifest['model_refs'], protocol=protocol,
        case_metrics=case_rows, patient_metrics=patients, source_metrics=sources, aggregate_risks=aggregates,
        risk_formulas=dict(case='SSE_case/n_observed_case',
            patient='sum_case_in_model_patient(SSE_case)/sum_case_in_model_patient(n_observed_case)',
            patient_aggregate='mean_model_patient(R_patient)',
            source='mean_model_patient_in_conservative_source_component(R_patient)',
            source_aggregate='mean_conservative_source_component(R_source)',
            case_aggregate='mean_case(R_case)'),
        contrasts=dict(primary_arm=primary, comparator_arm=comparator, mean_case_relative=mean_relative,
            relative_of_aggregate=ratios, formula_mean_case_relative='mean_case(1-R_primary_case/R_comparator_case)',
            formula_relative_of_aggregate='1-R_primary_declared_aggregate/R_comparator_declared_aggregate'),
        primary=dict(contrast=protocol['primary_contrast'], aggregation=protocol['aggregation'],
            status=chosen['status'], value=chosen['value'], percent=chosen['percent']),
        identity_statuses=[plan.case(key).metadata() for key in plan.held_case_ids],
        independence=dict(unit='DECLARED_CONSERVATIVE_MODEL_PATIENT_AND_SOURCE_COMPONENT',
            unknown_patient_case_ids=[key for key in plan.held_case_ids if plan.case(key).patient_id is None],
            unknown_source_case_ids=unknown,
            unknown_global_donor_case_ids=[key for key in plan.held_case_ids
                if plan.case(key).metadata()['global_donor_alias_status'] == 'UNKNOWN'],
            inferential_claim='NONE_DESCRIPTIVE_ONLY'),
        interpretation='DESCRIPTIVE_DECLARED_PATIENT_SOURCE_POPULATION_NO_PVALUES_OR_AUTOMATIC_CONFIRMATION'))


def _file_record(directory, record, name):
    _keys(record, ('name', 'bytes', 'sha256'), 'Saved JSON byte record')
    checked_sha(record['sha256'])
    if record['name'] != name or type(record['bytes']) is not int or not 1 <= record['bytes'] <= MAX_METADATA_BYTES:
        raise ValueError('Exact saved JSON name/size required')
    raw = _read_file(directory / name, MAX_METADATA_BYTES)
    if len(raw) != record['bytes'] or sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('Saved JSON byte record mismatch')
    return _read_json(directory / name)


def _saved_evaluation(directory, manifest, *, require_report):
    _keys(manifest, ('schema', 'complete', 'recipe', 'study_metadata', 'study_identity',
        'prediction_seal_identity', 'prediction_manifest_file', 'truth_records', 'truth_read_calls',
        'report_file', 'identity'), 'Complete evaluation manifest')
    _check_identity(manifest)
    if manifest['schema'] != EVALUATION_SCHEMA or manifest['complete'] is not True or manifest['recipe'] != SCORE_RECIPE:
        raise ValueError('Exact complete saved evaluation required')
    plan = _plan(NativeStudyPlan.from_metadata(manifest['study_metadata']))
    if manifest['study_identity'] != plan.identity: raise ValueError('Saved evaluation plan identity mismatch')
    prediction_manifest = _file_record(directory, manifest['prediction_manifest_file'], 'prediction_manifest.json')
    if prediction_manifest['identity'] != manifest['prediction_seal_identity']:
        raise ValueError('Saved prediction seal differs from evaluation binding')
    records = _prediction_metadata(plan, prediction_manifest, directory)
    genes = tuple(prediction_manifest['panel_gene_ids']); predictions = {}
    for row in records:
        case = plan.case(row['case_id']); name = row['array']['name']
        predictions[(row['case_id'], row['arm_id'])] = _read_array(directory,
            row['array'], name, (len(case.support_ids), len(genes)), 'float64')
    rows = manifest['truth_records']
    if type(rows) is not list or len(rows) != len(plan.held_case_ids): raise ValueError('Exact saved held truth roster required')
    if (type(manifest['truth_read_calls']) is not dict
            or manifest['truth_read_calls'] != {key: 1 for key in plan.held_case_ids}
            or any(type(value) is not int for value in manifest['truth_read_calls'].values())):
        raise ValueError('Saved evaluator must record one truth call for each held case')
    aligned = {}; names = {row['array']['name'] for row in records}
    total_bytes = sum(row['array']['bytes'] for row in records)
    for index, row in enumerate(rows):
        _keys(row, ('case_id', 'case_identity', 'truth_metadata', 'truth_identity', 'Y', 'M',
            'aligned_counts', 'aligned_observed'), 'Saved truth record')
        case = plan.case(plan.held_case_ids[index])
        if row['case_id'] != case.case_id or row['case_identity'] != case.identity:
            raise ValueError('Saved held truth case order/identity mismatch')
        metadata = row['truth_metadata']
        _keys(metadata, ('schema', 'case_id', 'support_ids', 'gene_ids', 'source_id', 'counts', 'observed'), 'NativeTruth metadata')
        supports = checked_ids(metadata['support_ids'], 'saved truth supports')
        truth_genes = checked_ids(metadata['gene_ids'], 'saved truth genes')
        shape = (len(supports), len(truth_genes))
        Yname, Mname = f'truth_{index:04d}.Y.npy', f'truth_{index:04d}.M.npy'
        _array_spec(row['Y'], Yname, shape, 'float64'); _array_spec(row['M'], Mname, shape, 'bool')
        total_bytes += row['Y']['bytes'] + row['M']['bytes']
        if total_bytes > MAX_SET_BYTES: raise ValueError('Saved prediction/truth set exceeds total byte bound')
        Y = _read_array(directory, row['Y'], Yname, shape, 'float64')
        M = _read_array(directory, row['M'], Mname, shape, 'bool'); names.update((Yname, Mname))
        truth = NativeTruth(Y, M, case_id=metadata['case_id'], support_ids=supports,
            gene_ids=truth_genes, source_id=metadata['source_id'])
        if truth.metadata() != metadata or truth.identity != row['truth_identity']:
            raise ValueError('Saved original NativeTruth identity changed')
        target, mask = _align_truth(case, genes, metadata, Y, M)
        if array_identity(target) != row['aligned_counts'] or array_identity(mask) != row['aligned_observed']:
            raise ValueError('Saved truth alignment identity mismatch')
        aligned[case.case_id] = target, mask
    names.update(('prediction_manifest.json', 'report.json', 'manifest.json'))
    if require_report: _inventory(directory, names)
    report = _score(plan, prediction_manifest, predictions, aligned)
    if require_report:
        saved = _file_record(directory, manifest['report_file'], 'report.json')
        if saved != report: raise ValueError('Saved score differs from independent saved-array recomputation')
    return report


def evaluate_saved_predictions(plan, predictions_directory, output_directory, *, truth_reader,
                               deadline=math.inf):
    plan = _plan(plan)
    if not callable(truth_reader): raise TypeError('Explicit once-only held truth reader required')
    deadline = _deadline(deadline)
    prepared = preflight_prediction_set(plan, predictions_directory)
    deadline_check(deadline)
    destination = _plain_path(output_directory, directory=True); destination.mkdir(exist_ok=False)
    stage = 'copy_complete_prediction_seal'; calls = {key: 0 for key in plan.held_case_ids}
    try:
        prediction_manifest = prepared['manifest']; source = Path(prepared['directory'])
        # Copy/recheck every prediction before the FIRST original truth call.
        for row in prepared['records']:
            deadline_check(deadline); record = row['array']
            raw = _read_file(source / record['name'], MAX_ARCHIVE_BYTES)
            if len(raw) != record['bytes'] or sha256(raw).hexdigest() != record['sha256']:
                raise ValueError('Prediction changed between preflight and copy')
            with (destination / record['name']).open('xb') as handle: handle.write(raw)
        pred_file = _write_json(destination / 'prediction_manifest.json', prediction_manifest)
        genes = tuple(prediction_manifest['panel_gene_ids']); truth_records = []
        saved_bytes = sum(row['array']['bytes'] for row in prepared['records'])
        for index, case_id in enumerate(plan.held_case_ids):
            deadline_check(deadline); stage = 'once_only_held_truth'
            calls[case_id] += 1; truth = truth_reader(case_id)
            if type(truth) is not NativeTruth: raise TypeError('Truth reader must return exact NativeTruth')
            bound = truth.identity; metadata = truth.metadata(); Y, M = truth.Y, truth.M
            if truth.identity != bound or array_identity(Y) != metadata['counts'] or array_identity(M) != metadata['observed']:
                raise ValueError('Original truth changed while taking owned snapshot')
            case = plan.case(case_id); target, mask = _align_truth(case, genes, metadata, Y, M)
            truth_records.append(dict(case_id=case_id, case_identity=case.identity,
                truth_metadata=metadata, truth_identity=bound,
                Y=_write_array(destination, f'truth_{index:04d}.Y.npy', Y, deadline),
                M=_write_array(destination, f'truth_{index:04d}.M.npy', M, deadline),
                aligned_counts=array_identity(target), aligned_observed=array_identity(mask)))
            saved_bytes += truth_records[-1]['Y']['bytes'] + truth_records[-1]['M']['bytes']
            if saved_bytes > MAX_SET_BYTES: raise ValueError('Saved prediction/truth set exceeds total byte bound')
        stage = 'saved_only_score'
        provisional = _sealed(dict(schema=EVALUATION_SCHEMA, complete=True, recipe=SCORE_RECIPE,
            study_metadata=plan.metadata(), study_identity=plan.identity,
            prediction_seal_identity=prediction_manifest['identity'], prediction_manifest_file=pred_file,
            truth_records=truth_records, truth_read_calls=calls, report_file=None))
        report = _saved_evaluation(destination, provisional, require_report=False)
        report_file = _write_json(destination / 'report.json', report)
        final = dict(provisional); final.pop('identity'); final['report_file'] = report_file; final = _sealed(final)
        deadline_check(deadline); stage = 'evaluation_complete_manifest'
        _write_json(destination / 'manifest.json', final)
        deadline_check(deadline)
        verified = score_saved(destination)
        deadline_check(deadline)
        return dict(status='COMPLETE', complete=True, manifest=final, report=verified,
            manifest_path=str(destination / 'manifest.json'), report_path=str(destination / 'report.json'),
            prediction_seal_identity=prediction_manifest['identity'], truth_read_calls=dict(calls))
    except Exception as error:
        _failure(destination, error, stage); raise


def score_saved(evaluation_directory):
    directory = _plain_path(evaluation_directory, directory=True)
    manifest = _read_json(directory / 'manifest.json')
    report = _saved_evaluation(directory, manifest, require_report=True)
    if _read_json(directory / 'manifest.json') != manifest: raise ValueError('Saved evaluation manifest changed during checking')
    return _plain(report)
