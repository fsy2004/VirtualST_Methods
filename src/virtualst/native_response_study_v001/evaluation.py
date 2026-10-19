"""Own four-arm prediction seal and once-held, independently saved-only scoring.

Only generic bounded JSON/NPY helpers are reused from the accepted evaluator.
Its old arm vocabulary, plan, H-batch and scoring logic are never called here.
The files are cooperative integrity artifacts, not a malicious-Python sandbox.
"""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from virtualst.native_paradigm_v001.evaluation import (
    MAX_RECORDS, MAX_SET_BYTES, MAX_ARCHIVE_BYTES, _plain_path, _read_file,
    _plain, _keys, _sealed, _check_identity, _read_json, _write_json, _inventory,
    _matrix, _write_array, _array_spec, _read_array, _file_record,
)
from virtualst.native_paradigm_v001.contracts import array_identity
from virtualst.native_paradigm_v001.data import NativeTruth, validate_native_truth
from .contracts import (
    ARM_IDS, StudyPlan, NativeResponseSlide, checked_ids, checked_arm,
    checked_sha, canonical, identity, deadline_check,
)

PREDICTION_SCHEMA = 'virtualst.native_response_study.v001.prediction_seal'
EVALUATION_SCHEMA = 'virtualst.native_response_study.v001.evaluation'
SCORE_SCHEMA = 'virtualst.native_response_study.v001.saved_score'
SCORE_RECIPE = 'response_four_arm_masked_case_pooled_patient_source_components_v001'
SOURCE_NAMES = (
    'native_response_study_v001/evaluation.py',
    'native_response_study_v001/contracts.py',
    'native_response_v002/contracts.py',
    'native_paradigm_v001/contracts.py',
    'native_paradigm_v001/data.py',
    'native_paradigm_v001/evaluation.py',
    'native_query_v001/contracts.py',
    'native_query_v001/persistence.py',
)


def _deadline(value):
    if type(value) not in (int, float) or math.isnan(value) or value == -math.inf:
        raise ValueError('Explicit monotonic deadline or positive infinity required')
    deadline_check(value)
    return value


def _plan(plan):
    if type(plan) is not StudyPlan:
        raise TypeError('Exact own-family StudyPlan required')
    result = StudyPlan.from_metadata(plan.metadata())
    if result.identity != plan.identity:
        raise ValueError('Original study plan identity changed')
    if not result.held_case_ids:
        raise ValueError('Nonempty declared held inventory required')
    return result


def _model_refs(value):
    _keys(value, ARM_IDS, 'Exact own four-arm prediction model references')
    for model_id in value.values():
        checked_sha(model_id)
    return dict(value)


def _code_refs(value):
    _keys(value, SOURCE_NAMES, 'Exact bounded evaluation source references')
    for digest in value.values():
        checked_sha(digest)
    return dict(value)


def _current_code_refs(deadline):
    # Writer provenance only. Independent score_saved never reopens source files.
    base = Path(__file__).parent.parent
    result = {}
    for name in SOURCE_NAMES:
        deadline_check(deadline)
        result[name] = sha256(_read_file(base / name, MAX_ARCHIVE_BYTES)).hexdigest()
    return _code_refs(result)


def _failure(directory, error, phase, *, truth_read_calls=None):
    directory = _plain_path(directory, directory=True)
    if directory.is_dir() and not (directory / 'FAILED.json').exists():
        record = dict(schema='virtualst.native_response_study.v001.evaluation_failure',
            status='FAILED_UNLOADABLE', complete=False, phase=str(phase)[:128],
            error_type=type(error).__name__)
        if truth_read_calls is not None:
            record['truth_read_calls'] = dict(truth_read_calls)
        _write_json(directory / 'FAILED.json', record)


def _prediction_name(case_index, arm_index):
    return f'prediction_{case_index:04d}_{arm_index:02d}.npy'


def _prediction_metadata(plan, manifest, directory, *, files=None):
    _keys(manifest, ('schema', 'complete', 'study_metadata', 'study_identity',
        'panel_gene_ids', 'panel_identity', 'model_refs', 'input_recipe_id',
        'code_refs', 'records', 'identity'), 'Own four-arm prediction seal')
    _check_identity(manifest)
    if (manifest['schema'] != PREDICTION_SCHEMA or manifest['complete'] is not True
            or canonical(manifest['study_metadata']) != canonical(plan.metadata())
            or manifest['study_identity'] != plan.identity
            or manifest['input_recipe_id'] != plan.input_recipe_id):
        raise ValueError('Prediction seal/plan/input recipe mismatch')
    genes = checked_ids(manifest['panel_gene_ids'], 'common original B panel')
    checked_sha(manifest['panel_identity'])
    refs = _model_refs(manifest['model_refs'])
    _code_refs(manifest['code_refs'])
    records = manifest['records']
    expected = len(ARM_IDS) * len(plan.held_case_ids)
    if type(records) is not list or len(records) != expected or expected > MAX_RECORDS:
        raise ValueError('Exact ALL4 by held-case prediction roster required')
    names = [_prediction_name(i, j) for i in range(len(plan.held_case_ids))
        for j in range(len(ARM_IDS))]
    if files is not None:
        _inventory(directory, set(names) | set(files))
    total_bytes = 0
    for index, row in enumerate(records):
        case_index, arm_index = divmod(index, len(ARM_IDS))
        arm = ARM_IDS[arm_index]
        case = plan.case(plan.held_case_ids[case_index])
        _keys(row, ('arm_id', 'case_id', 'model_patient_id', 'reported_patient_id',
            'source_id', 'alias_ids', 'slide_identity', 'support_ids', 'gene_ids',
            'input_recipe_id', 'panel_identity', 'model_identity', 'array'),
            'Own four-arm original-slide prediction record')
        for field in ('case_id', 'model_patient_id', 'reported_patient_id', 'source_id',
                'alias_ids', 'slide_identity', 'support_ids', 'input_recipe_id'):
            if row[field] != case[field]:
                raise ValueError('Original held slide binding mismatch: ' + field)
        if (row['arm_id'] != arm or row['gene_ids'] != list(genes)
                or row['panel_identity'] != manifest['panel_identity']
                or row['model_identity'] != refs[arm]):
            raise ValueError('Prediction arm/panel/model identity mismatch')
        _array_spec(row['array'], names[index],
            (len(case['support_ids']), len(genes)), 'float64')
        total_bytes += row['array']['bytes']
        if total_bytes > MAX_SET_BYTES:
            raise ValueError('Prediction set exceeds total byte bound')
    # Every record, allocation bound, header, byte hash and domain is checked
    # before a caller can obtain a successful preflight (and before any truth).
    for row in records:
        case = plan.case(row['case_id'])
        values = _read_array(directory, row['array'], row['array']['name'],
            (len(case['support_ids']), len(genes)), 'float64')
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Finite nonnegative native mean domain required')
    return _plain(records)


class PredictionWriter:
    def __init__(self, plan, directory, *, panel_gene_ids, panel_identity,
                 model_refs, deadline=math.inf):
        self._plan = _plan(plan)
        self._genes = checked_ids(panel_gene_ids, 'common original B panel')
        checked_sha(panel_identity)
        self._panel_identity = panel_identity
        self._refs = _model_refs(model_refs)
        if len(ARM_IDS) * len(self._plan.held_case_ids) > MAX_RECORDS:
            raise ValueError('Prediction inventory bound exceeded')
        self._deadline = _deadline(deadline)
        self._code_refs = _current_code_refs(self._deadline)
        self._directory = _plain_path(directory, directory=True)
        self._directory.mkdir(exist_ok=False)
        self._records = {}
        self._finished = self._failed = False

    def add(self, arm_id, slide, means):
        if self._finished or self._failed:
            raise ValueError('Prediction writer is already sealed or failed')
        try:
            deadline_check(self._deadline)
            checked_arm(arm_id)
            if type(slide) is not NativeResponseSlide:
                raise TypeError('Exact own-family original H-only slide required')
            if slide.case_id not in self._plan.held_case_ids:
                raise ValueError('Only declared original held H is admitted')
            self._plan.validate_slide(slide)
            case = self._plan.case(slide.case_id)
            key = (slide.case_id, arm_id)
            if key in self._records:
                raise ValueError('Duplicate arm/case prediction is forbidden')
            values = _matrix(means, (len(case['support_ids']), len(self._genes)),
                dtype='float64', nonnegative=True)
            name = _prediction_name(self._plan.held_case_ids.index(slide.case_id),
                ARM_IDS.index(arm_id))
            row = {field: case[field] for field in ('case_id', 'model_patient_id',
                'reported_patient_id', 'source_id', 'alias_ids', 'slide_identity',
                'support_ids', 'input_recipe_id')}
            row.update(arm_id=arm_id, gene_ids=list(self._genes),
                panel_identity=self._panel_identity, model_identity=self._refs[arm_id],
                array=_write_array(self._directory, name, values, self._deadline))
            self._records[key] = row
            return _plain(row)
        except Exception as error:
            self.fail(error, 'prediction_add')
            raise

    def finish(self):
        if self._finished or self._failed:
            raise ValueError('Prediction writer is already sealed or failed')
        try:
            expected = [(case_id, arm) for case_id in self._plan.held_case_ids
                for arm in ARM_IDS]
            if set(self._records) != set(expected):
                raise ValueError('ALL4 by exact held inventory must finish before seal')
            manifest = _sealed(dict(schema=PREDICTION_SCHEMA, complete=True,
                study_metadata=self._plan.metadata(), study_identity=self._plan.identity,
                panel_gene_ids=list(self._genes), panel_identity=self._panel_identity,
                model_refs=self._refs, input_recipe_id=self._plan.input_recipe_id,
                code_refs=self._code_refs, records=[self._records[key] for key in expected]))
            _prediction_metadata(self._plan, manifest, self._directory, files=())
            deadline_check(self._deadline)
            _write_json(self._directory / 'manifest.json', manifest)
            deadline_check(self._deadline)
            self._finished = True
            return dict(status='COMPLETE', complete=True, manifest=manifest,
                directory=str(self._directory), manifest_path=str(self._directory / 'manifest.json'),
                prediction_seal_identity=manifest['identity'])
        except Exception as error:
            self.fail(error, 'prediction_seal')
            raise

    def fail(self, error, phase='prediction'):
        if self._finished:
            raise ValueError('Complete immutable prediction seal cannot be failed later')
        self._failed = True
        _failure(self._directory, error, phase)


def preflight_prediction_set(plan, directory):
    plan = _plan(plan)
    directory = _plain_path(directory, directory=True)
    manifest = _read_json(directory / 'manifest.json')
    records = _prediction_metadata(plan, manifest, directory, files=('manifest.json',))
    if _read_json(directory / 'manifest.json') != manifest:
        raise ValueError('Prediction seal changed during preflight')
    return dict(status='COMPLETE', complete=True, manifest=manifest,
        records=records, directory=str(directory))


def _align_truth(case, genes, metadata, Y, M):
    if metadata['case_id'] != case['case_id']:
        raise ValueError('Original held truth case identity mismatch')
    if metadata['source_id'] != case['source_id']:
        raise ValueError('Original held truth source must exactly preserve known/unknown identity')
    support_lookup = {value: i for i, value in enumerate(metadata['support_ids'])}
    if set(case['support_ids']) != set(support_lookup):
        raise ValueError('Truth requires exact original held support SET')
    gene_lookup = {value: i for i, value in enumerate(metadata['gene_ids'])}
    if not set(genes) <= set(gene_lookup):
        raise ValueError('Original truth misses a declared common B-panel gene')
    rows = [support_lookup[value] for value in case['support_ids']]
    columns = [gene_lookup[value] for value in genes]
    target, mask = Y[np.ix_(rows, columns)], M[np.ix_(rows, columns)]
    return validate_native_truth(target, mask,
        support_ids=case['support_ids'], gene_ids=genes)


def _relative(risk, comparator, *, unavailable=None):
    if unavailable is not None:
        return dict(status=unavailable, value=None, percent=None)
    if comparator == 0:
        return dict(status='UNDEFINED_ZERO_COMPARATOR', value=None, percent=None)
    value = 1. - risk / comparator
    if not math.isfinite(value) or not math.isfinite(100. * value):
        return dict(status='UNDEFINED_NONFINITE_RATIO', value=None, percent=None)
    return dict(status='DEFINED', value=value, percent=100. * value)


def _score(plan, prediction_manifest, predictions, aligned_truth, truth_records):
    cases, patient_parts = [], {}
    for case_id in plan.held_case_ids:
        case = plan.case(case_id)
        Y, M = aligned_truth[case_id]
        n = int(M.sum())
        if n == 0:
            raise ValueError('Every frozen held case requires usable common-panel observations')
        values = {}
        for arm in ARM_IDS:
            with np.errstate(over='raise', invalid='raise'):
                sse = float(np.square(predictions[(case_id, arm)][M] - Y[M]).sum(dtype=np.float64))
            if not math.isfinite(sse):
                raise FloatingPointError('Finite native held SSE required')
            values[arm] = dict(sse=sse, n_obs=n, risk=sse / n)
        cases.append(dict(case_id=case_id, model_patient_id=case['model_patient_id'],
            reported_patient_id=case['reported_patient_id'], source_id=case['source_id'], arms=values))
        patient_parts.setdefault(case['model_patient_id'], []).append(cases[-1])
    patients = []
    for patient, rows in sorted(patient_parts.items()):
        n = sum(row['arms'][ARM_IDS[0]]['n_obs'] for row in rows)
        values = {arm: dict(sse=math.fsum(row['arms'][arm]['sse'] for row in rows), n_obs=n)
            for arm in ARM_IDS}
        for value in values.values():
            value['risk'] = value['sse'] / n
        patients.append(dict(model_patient_id=patient, case_ids=[r['case_id'] for r in rows],
            source_ids=sorted({r['source_id'] for r in rows if r['source_id'] is not None}), arms=values))
    case_risk = {arm: math.fsum(row['arms'][arm]['risk'] for row in cases) / len(cases)
        for arm in ARM_IDS}
    patient_risk = {arm: math.fsum(row['arms'][arm]['risk'] for row in patients) / len(patients)
        for arm in ARM_IDS}
    unknown = [row['case_id'] for row in cases if row['source_id'] is None]
    sources = []
    if unknown:
        source_status, source_risk = 'UNAVAILABLE_UNKNOWN_SOURCE', None
    else:
        parents = {source: source for row in patients for source in row['source_ids']}
        def find(source):
            while parents[source] != source:
                parents[source] = parents[parents[source]]
                source = parents[source]
            return source
        for row in patients:
            first = row['source_ids'][0]
            for source in row['source_ids'][1:]:
                parents[find(source)] = find(first)
        components = {}
        for source in sorted(parents):
            components.setdefault(find(source), []).append(source)
        for members in sorted(components.values()):
            own = [row for row in patients if set(row['source_ids']) & set(members)]
            sources.append(dict(source_ids=members,
                model_patient_ids=[row['model_patient_id'] for row in own],
                arms={arm: math.fsum(row['arms'][arm]['risk'] for row in own) / len(own)
                    for arm in ARM_IDS}))
        source_risk = {arm: math.fsum(row['arms'][arm] for row in sources) / len(sources)
            for arm in ARM_IDS}
        source_status = ('AVAILABLE_CONSERVATIVE_SOURCE_COMPONENTS'
            if any(len(row['source_ids']) > 1 for row in sources) else 'AVAILABLE')
    aggregates = dict(CASE=dict(status='AVAILABLE', arms=case_risk),
        PATIENT=dict(status='AVAILABLE', arms=patient_risk),
        SOURCE=dict(status=source_status, arms=source_risk, unknown_case_ids=unknown))
    protocol = plan.protocol
    primary, comparator = protocol['primary_arm'], protocol['comparator_arm']
    per_case = [dict(case_id=row['case_id'], **_relative(row['arms'][primary]['risk'],
        row['arms'][comparator]['risk'])) for row in cases]
    if all(row['status'] == 'DEFINED' for row in per_case):
        value = math.fsum(row['value'] for row in per_case) / len(per_case)
        mean_relative = dict(status='DEFINED', value=value, percent=100. * value)
    else:
        mean_relative = dict(status='UNDEFINED_AT_LEAST_ONE_CASE_CONTRAST', value=None, percent=None)
    mean_relative.update(case_values=per_case, defined_cases=sum(r['status'] == 'DEFINED' for r in per_case),
        total_cases=len(cases))
    ratios = {kind: (_relative(0., 0., unavailable=row['status']) if row['arms'] is None else
        _relative(row['arms'][primary], row['arms'][comparator])) for kind, row in aggregates.items()}
    chosen = (mean_relative if protocol['primary_contrast'] == 'MEAN_CASE_RELATIVE'
        else ratios[protocol['aggregation']])
    return _sealed(dict(schema=SCORE_SCHEMA, complete=True, recipe=SCORE_RECIPE,
        study_identity=plan.identity, prediction_seal_identity=prediction_manifest['identity'],
        panel_identity=prediction_manifest['panel_identity'], panel_gene_ids=prediction_manifest['panel_gene_ids'],
        model_refs=prediction_manifest['model_refs'], protocol=protocol,
        case_metrics=cases, patient_metrics=patients, source_metrics=sources, aggregate_risks=aggregates,
        risk_formulas=dict(case='SSE_case/n_observed_case',
            patient='sum_case_in_model_patient(SSE_case)/sum_case_in_model_patient(n_observed_case)',
            patient_aggregate='mean_model_patient(R_patient)', case_aggregate='mean_case(R_case)',
            source='mean_model_patient_in_conservative_source_component(R_patient)',
            source_aggregate='mean_conservative_source_component(R_source)'),
        contrasts=dict(primary_arm=primary, comparator_arm=comparator, mean_case_relative=mean_relative,
            relative_of_aggregate=ratios,
            formula_mean_case_relative='mean_case(1-R_primary_case/R_comparator_case)',
            formula_relative_of_aggregate='1-R_primary_declared_aggregate/R_comparator_declared_aggregate'),
        primary=dict(contrast=protocol['primary_contrast'], aggregation=protocol['aggregation'],
            status=chosen['status'], value=chosen['value'], percent=chosen['percent']),
        identity_statuses=[plan.case(key) for key in plan.held_case_ids],
        independence=dict(unit='DECLARED_CONSERVATIVE_MODEL_PATIENT_AND_SOURCE_COMPONENT',
            unknown_patient_case_ids=[key for key in plan.held_case_ids
                if plan.case(key)['reported_patient_id'] is None], unknown_source_case_ids=unknown,
            inferential_claim='NONE_DESCRIPTIVE_ONLY'),
        provenance=dict(code_refs=prediction_manifest['code_refs'], study_metadata_identity=plan.identity,
            original_slide_refs={key: plan.case(key)['slide_identity'] for key in plan.held_case_ids},
            original_truth_refs={row['case_id']: row['truth_identity'] for row in truth_records},
            model_refs=prediction_manifest['model_refs'], panel_identity=prediction_manifest['panel_identity']),
        interpretation='DESCRIPTIVE_DECLARED_PATIENT_SOURCE_POPULATION_NO_PVALUES_OR_AUTOMATIC_CONFIRMATION'))


def _saved_evaluation(directory, manifest, *, require_report):
    _keys(manifest, ('schema', 'complete', 'recipe', 'study_metadata', 'study_identity',
        'prediction_seal_identity', 'prediction_manifest_file', 'truth_records',
        'truth_read_calls', 'report_file', 'identity'), 'Complete own-family saved evaluation')
    _check_identity(manifest)
    if (manifest['schema'] != EVALUATION_SCHEMA or manifest['complete'] is not True
            or manifest['recipe'] != SCORE_RECIPE):
        raise ValueError('Exact complete own-family saved evaluation required')
    plan = _plan(StudyPlan.from_metadata(manifest['study_metadata']))
    if manifest['study_identity'] != plan.identity:
        raise ValueError('Saved evaluation plan identity mismatch')
    pred_manifest = _file_record(directory, manifest['prediction_manifest_file'], 'prediction_manifest.json')
    if pred_manifest['identity'] != manifest['prediction_seal_identity']:
        raise ValueError('Saved prediction seal differs from evaluation binding')
    records = _prediction_metadata(plan, pred_manifest, directory)
    genes = tuple(pred_manifest['panel_gene_ids'])
    predictions = {}
    for row in records:
        case = plan.case(row['case_id'])
        predictions[(row['case_id'], row['arm_id'])] = _read_array(directory, row['array'],
            row['array']['name'], (len(case['support_ids']), len(genes)), 'float64')
    rows = manifest['truth_records']
    if type(rows) is not list or len(rows) != len(plan.held_case_ids):
        raise ValueError('Exact ordered saved held truth roster required')
    calls = manifest['truth_read_calls']
    if (type(calls) is not dict or calls != {key: 1 for key in plan.held_case_ids}
            or any(type(value) is not int for value in calls.values())):
        raise ValueError('Exactly one original truth call per held case required')
    aligned = {}
    names = {row['array']['name'] for row in records}
    total_bytes = sum(row['array']['bytes'] for row in records)
    # Check every saved allocation record before loading any original truth arrays.
    for index, row in enumerate(rows):
        _keys(row, ('case_id', 'slide_identity', 'truth_metadata', 'truth_identity',
            'Y', 'M', 'aligned_counts', 'aligned_observed'), 'Saved original truth record')
        case = plan.case(plan.held_case_ids[index])
        if row['case_id'] != case['case_id'] or row['slide_identity'] != case['slide_identity']:
            raise ValueError('Saved original held truth order/slide binding mismatch')
        checked_sha(row['truth_identity'])
        metadata = row['truth_metadata']
        _keys(metadata, ('schema', 'case_id', 'support_ids', 'gene_ids', 'source_id',
            'counts', 'observed'), 'Original NativeTruth metadata')
        supports = checked_ids(metadata['support_ids'], 'original saved truth supports')
        truth_genes = checked_ids(metadata['gene_ids'], 'original saved truth genes')
        shape = (len(supports), len(truth_genes))
        _array_spec(row['Y'], f'truth_{index:04d}.Y.npy', shape, 'float64')
        _array_spec(row['M'], f'truth_{index:04d}.M.npy', shape, 'bool')
        total_bytes += row['Y']['bytes'] + row['M']['bytes']
        if total_bytes > MAX_SET_BYTES:
            raise ValueError('Saved predictions/truth exceeds total byte bound')
        names.update((row['Y']['name'], row['M']['name']))
    names.update(('prediction_manifest.json', 'report.json', 'manifest.json'))
    if require_report:
        _inventory(directory, names)
    for index, row in enumerate(rows):
        case = plan.case(row['case_id'])
        metadata = row['truth_metadata']
        supports, truth_genes = metadata['support_ids'], metadata['gene_ids']
        shape = (len(supports), len(truth_genes))
        Y = _read_array(directory, row['Y'], f'truth_{index:04d}.Y.npy', shape, 'float64')
        M = _read_array(directory, row['M'], f'truth_{index:04d}.M.npy', shape, 'bool')
        truth = NativeTruth(Y, M, case_id=metadata['case_id'], support_ids=supports,
            gene_ids=truth_genes, source_id=metadata['source_id'])
        if canonical(truth.metadata()) != canonical(metadata) or truth.identity != row['truth_identity']:
            raise ValueError('Saved original truth identity changed')
        target, mask = _align_truth(case, genes, metadata, Y, M)
        if (canonical(array_identity(target)) != canonical(row['aligned_counts'])
                or canonical(array_identity(mask)) != canonical(row['aligned_observed'])):
            raise ValueError('Saved common-panel alignment identity mismatch')
        aligned[row['case_id']] = target, mask
    report = _score(plan, pred_manifest, predictions, aligned, rows)
    if require_report:
        saved = _file_record(directory, manifest['report_file'], 'report.json')
        if canonical(saved) != canonical(report):
            raise ValueError('Saved report differs from independent saved-array recomputation')
    return report


def evaluate_saved_predictions(plan, predictions_directory, output_directory, *,
                               truth_reader, deadline=math.inf):
    plan = _plan(plan)
    if not callable(truth_reader):
        raise TypeError('Explicit once-only original held truth reader required')
    deadline = _deadline(deadline)
    prepared = preflight_prediction_set(plan, predictions_directory)
    deadline_check(deadline)
    destination = _plain_path(output_directory, directory=True)
    destination.mkdir(exist_ok=False)
    calls = {key: 0 for key in plan.held_case_ids}
    phase = 'copy_complete_prediction_seal'
    try:
        pred_manifest = prepared['manifest']
        source = Path(prepared['directory'])
        for row in prepared['records']:
            deadline_check(deadline)
            record = row['array']
            raw = _read_file(source / record['name'], MAX_ARCHIVE_BYTES)
            if len(raw) != record['bytes'] or sha256(raw).hexdigest() != record['sha256']:
                raise ValueError('Prediction changed between preflight and copying')
            with _plain_path(destination / record['name']).open('xb') as handle:
                handle.write(raw)
        pred_file = _write_json(destination / 'prediction_manifest.json', pred_manifest)
        # Recheck every copied array before the first callback, including the last.
        _prediction_metadata(plan, pred_manifest, destination, files=('prediction_manifest.json',))
        genes = tuple(pred_manifest['panel_gene_ids'])
        truth_records = []
        saved_bytes = sum(row['array']['bytes'] for row in prepared['records'])
        for index, case_id in enumerate(plan.held_case_ids):
            deadline_check(deadline)
            phase = 'once_only_original_held_truth'
            calls[case_id] += 1
            truth = truth_reader(case_id)
            if type(truth) is not NativeTruth:
                raise TypeError('Truth reader must return exact immutable NativeTruth')
            bound = truth.identity
            metadata, Y, M = truth.metadata(), truth.Y, truth.M
            if (truth.identity != bound or array_identity(Y) != metadata['counts']
                    or array_identity(M) != metadata['observed']):
                raise ValueError('Original truth changed while taking owned snapshot')
            case = plan.case(case_id)
            target, mask = _align_truth(case, genes, metadata, Y, M)
            truth_records.append(dict(case_id=case_id, slide_identity=case['slide_identity'],
                truth_metadata=metadata, truth_identity=bound,
                Y=_write_array(destination, f'truth_{index:04d}.Y.npy', Y, deadline),
                M=_write_array(destination, f'truth_{index:04d}.M.npy', M, deadline),
                aligned_counts=array_identity(target), aligned_observed=array_identity(mask)))
            saved_bytes += truth_records[-1]['Y']['bytes'] + truth_records[-1]['M']['bytes']
            if saved_bytes > MAX_SET_BYTES:
                raise ValueError('Saved predictions/truth exceeds total byte bound')
        phase = 'independent_saved_only_score'
        provisional = _sealed(dict(schema=EVALUATION_SCHEMA, complete=True, recipe=SCORE_RECIPE,
            study_metadata=plan.metadata(), study_identity=plan.identity,
            prediction_seal_identity=pred_manifest['identity'], prediction_manifest_file=pred_file,
            truth_records=truth_records, truth_read_calls=calls, report_file=None))
        report = _saved_evaluation(destination, provisional, require_report=False)
        deadline_check(deadline)
        report_file = _write_json(destination / 'report.json', report)
        final = {key: value for key, value in provisional.items() if key != 'identity'}
        final['report_file'] = report_file
        final = _sealed(final)
        phase = 'evaluation_complete_manifest_last'
        deadline_check(deadline)
        _write_json(destination / 'manifest.json', final)
        deadline_check(deadline)
        verified = score_saved(destination)
        deadline_check(deadline)
        return dict(status='COMPLETE', complete=True, manifest=final, report=verified,
            directory=str(destination), manifest_path=str(destination / 'manifest.json'),
            report_path=str(destination / 'report.json'),
            prediction_seal_identity=pred_manifest['identity'], truth_read_calls=dict(calls))
    except Exception as error:
        _failure(destination, error, phase, truth_read_calls=calls)
        raise


def score_saved(directory):
    """Recompute using only self-contained saved predictions, original truth and metadata."""
    directory = _plain_path(directory, directory=True)
    manifest = _read_json(directory / 'manifest.json')
    report = _saved_evaluation(directory, manifest, require_report=True)
    if _read_json(directory / 'manifest.json') != manifest:
        raise ValueError('Saved evaluation manifest changed during checking')
    return _plain(report)
