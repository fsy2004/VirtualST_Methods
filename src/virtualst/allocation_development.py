"""One finite matched-total-architecture tree/flat allocation comparison.

The historical best arm is copied as original persisted bytes, never refitted or
repredicted. Held counts remain closed until every planned arm is terminal.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from .allocation_field import AllocationField, AllocationFieldOptions
from .cohort import freeze_panel, load_cached_image
from .data import persist_prediction
from .development import ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, _counts, count_metrics, digest, write_json
from .feature_identity import bind_feature_producer
from .model import Prediction
from .molecular_development import (ResourceMonitor, _relative, verify_pins, validate_roles,
    exact_prediction_agreement, source_equal_aggregate, training_constant,
    REQUIRED_SOURCE_PATHS as MOLECULAR_SOURCE_PATHS, FIT_SECTIONS, EVAL_SECTIONS)


ARMS = ('tree_allocation', 'flat_allocation', 'frozen_best', 'constant')
SCHEMA = 'virtualst.allocation_development_config.v1'
WORK_AREA = Path('work/allocation_development_20261016')
REQUIRED_SOURCE_PATHS = (*MOLECULAR_SOURCE_PATHS, 'src/virtualst/allocation_field.py',
    'src/virtualst/allocation_development.py')
FIXED_OPTIONS = AllocationFieldOptions()
RESOURCE_LIMITS = dict(arm_seconds=300, total_seconds=900, rss_bytes=3*1024**3,
    output_bytes=512*1024**2)


def verify_source_closure(pins):
    paths = [Path(pin['path']).as_posix() for pin in pins]
    if len(paths) != len(set(paths)) or not set(REQUIRED_SOURCE_PATHS) <= set(paths):
        raise ValueError('unique complete allocation execution dependency pins required')


def validate_config(config, *, root=ROOT, output=None):
    if (config.get('schema') != SCHEMA or config.get('date') != '2026-10-16'
            or config.get('status') != 'FROZEN_BEFORE_REAL_INTAKE'
            or config.get('seed') != 20261016 or tuple(config.get('arms', ())) != ARMS
            or tuple(config.get('fit_sections', ())) != FIT_SECTIONS
            or tuple(config.get('eval_sections', ())) != EVAL_SECTIONS or config.get('genes') != 128):
        raise ValueError('fixed prospective allocation arm/role/panel schedule required')
    options = AllocationFieldOptions(**config['allocation_options'])
    options.validate()
    if asdict(options) != asdict(FIXED_OPTIONS) or options.steps != 80 or options.mode != 'tree':
        raise ValueError('fixed matched allocation architecture/initialization/80-update options required')
    if any(type(config.get(key)) not in (int, float) or config[key] != value
           for key, value in RESOURCE_LIMITS.items()):
        raise ValueError('fixed finite allocation invocation/arm/RSS/output budgets required')
    if not isinstance(config.get('feature_producer'), dict) or not config['feature_producer']:
        raise ValueError('frozen H&E producer required')
    if tuple(item['case'] for item in config['base_predictions']) != EVAL_SECTIONS:
        raise ValueError('four ordered frozen best fields required')
    selection = config['frozen_best_selection']
    if (selection.get('adaptive_choice') is not True or not selection.get('arm')
            or not isinstance(selection.get('selection_basis'), str) or not selection['selection_basis']):
        raise ValueError('historical best selection and its adaptive basis must be explicit')
    cost = config['base_historical_cost']
    if (type(cost['steps']) is not int or cost['steps'] < 0
            or type(cost['trainable_parameters']) is not int or cost['trainable_parameters'] < 0
            or isinstance(cost['fit_seconds'], bool) or not isinstance(cost['fit_seconds'], (int, float))
            or not math.isfinite(cost['fit_seconds']) or cost['fit_seconds'] < 0):
        raise ValueError('finite historical best update/time/capacity metadata required')
    target = _relative(root, config['output'])
    if target != (Path(root)/WORK_AREA/'run01').resolve():
        raise ValueError('one exclusive allocation run01 output required')
    if output is not None and _relative(root, output) != target:
        raise ValueError('CLI output differs from frozen config')
    return options, target


def verify_frozen_inputs(config, root):
    pins = list(config['code_pins'])+list(config.get('test_pins', ()))
    pins += [config[name] for name in ('contract', 'parent_panel', 'base_checkpoint')]
    pins += list(config['base_predictions'])+[config['base_historical_cost']['source']]
    for name in ('protocol', 'cohort_manifest', 'constructed_check_evidence'):
        if name in config: pins.append(config[name])
    if 'source_result' in config['frozen_best_selection']:
        pins.append(config['frozen_best_selection']['source_result'])
    verify_pins(root, pins)
    verify_source_closure(config['code_pins'])
    contract = json.loads(_relative(root, config['contract']['path']).read_text(encoding='utf-8'))
    inventory = {row['section']:row for row in contract['observed_inventory']}
    if len(inventory) != len(contract['observed_inventory']):
        raise ValueError('ambiguous source inventory')
    fit_groups, eval_groups = validate_roles(inventory)
    panel = json.loads(_relative(root, config['parent_panel']['path']).read_text(encoding='utf-8'))
    genes = tuple(panel['gene_ids'])
    if (len(genes) != 128 or len(set(genes)) != 128
            or tuple(panel['fit_sections']) != FIT_SECTIONS
            or freeze_panel([inventory[s] for s in FIT_SECTIONS], root, genes=genes) != genes):
        raise ValueError('exact historical 128-gene fitting panel required')
    history = json.loads(_relative(root, config['base_historical_cost']['source']['path']).read_text(encoding='utf-8'))
    cost, actual = config['base_historical_cost'], history['cost']
    steps = actual.get('student_updates', history.get('steps'))
    parameters = actual.get('trainable_parameters', actual.get('student_parameters'))
    if (history['status'] != 'COMPLETE' or history['arm'] != config['frozen_best_selection']['arm']
            or history['model_sha256'] != config['base_checkpoint']['sha256']
            or history['fit_seconds'] != cost['fit_seconds'] or steps != cost['steps']
            or parameters != cost['trainable_parameters']):
        raise ValueError('frozen best cost/checkpoint/source receipt differs')
    return inventory, panel, genes, fit_groups, eval_groups


def read_mean_field(path, *, image, genes, model_id, expected_sha256):
    """Read a no-pickle mean field only after its original identity is verified."""
    if digest(path) != expected_sha256:
        raise ValueError('persisted allocation comparison field identity differs')
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata_json']))
        if (tuple(saved['support_ids'].tolist()) != image.support_ids
                or tuple(saved['gene_ids'].tolist()) != genes
                or metadata.get('schema') != 'virtualst.native_count_prediction.v1'
                or metadata.get('case_id') != image.case_id or metadata.get('model_id') != model_id
                or metadata.get('units') != 'native captured-count mean'):
            raise ValueError('persisted field native/case/model/units ordering differs')
        mean = torch.from_numpy(saved['mean'].copy())
        if (mean.dtype != torch.float64 or mean.shape != (len(image.support_ids), len(genes))
                or not bool(torch.isfinite(mean).all()) or not bool((mean > 0).all())):
            raise ValueError('finite positive float64 native captured-count means required')
    return mean


def prediction_barrier(entries, attempts, output):
    if tuple(attempt['arm'] for attempt in attempts) != ARMS:
        raise ValueError('all four planned allocation arm receipts required')
    complete = set()
    for attempt in attempts:
        if attempt['status'] == 'COMPLETE': complete.add(attempt['arm'])
        elif attempt['status'] != 'FAILED' or not attempt.get('error'):
            raise ValueError('every arm must complete or explicitly fail before held truth')
    expected = {(arm, case) for arm in complete for case in EVAL_SECTIONS}
    if {(item['arm'], item['case']) for item in entries} != expected or len(entries) != len(expected):
        raise ValueError('complete persisted allocation fields absent before held truth')
    for item in entries:
        path = _relative(output, item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('persisted allocation field identity differs')
    return dict(planned_fields=16, complete_fields=len(entries),
        failed_arms=[attempt['arm'] for attempt in attempts if attempt['status'] == 'FAILED'])


def deviance_decomposition(mean, observation):
    """Descriptive observed-mass/allocation identity; never a selection endpoint.

    Missing cells are selected before arithmetic. Observed mass is not a full
    native total when a gene has a partial observation mask.
    """
    rows, native_total, total_total, allocation_total = [], 0., 0., 0.
    for index, gene in enumerate(observation.gene_ids):
        mask = observation.observed[:, index]
        y, mu = observation.counts[mask, index], mean[mask, index]
        if (not bool(torch.isfinite(mu).all()) or not bool((mu > 0).all())
                or not bool(torch.isfinite(y).all()) or not bool((y >= 0).all())):
            raise ValueError('finite nonnegative observed counts and positive means required for decomposition')
        n = y.numel()
        if n == 0:
            s = m = native = total = allocation = 0.
        else:
            s, m = float(y.sum()), float(mu.sum())
            positive = y > 0
            native = float(2*(mu-y).sum()+2*(y[positive]*(y[positive].log()-mu[positive].log())).sum())
            total = 2*(m-s+(s*(math.log(s)-math.log(m)) if s > 0 else 0.))
            allocation = native-total if s > 0 else 0.
            tolerance = 256*torch.finfo(torch.float64).eps*max(1., abs(native), abs(total))
            if (not all(math.isfinite(value) for value in (s, m, native, total, allocation))
                    or min(native, total, allocation) < -tolerance
                    or abs(native-total-allocation) > tolerance):
                raise FloatingPointError('observed-mass deviance decomposition failed finite/tolerance check')
            native, total, allocation = max(0., native), max(0., total), max(0., allocation)
        native_total += native; total_total += total; allocation_total += allocation
        rows.append(dict(gene_id=gene, observed_cells=n, observed_count_mass=s,
            observed_predicted_mass=m, native_deviance_sum=native,
            observed_mass_deviance_sum=total, allocation_deviance_sum=allocation))
    nobs = int(observation.observed.sum())
    if nobs == 0: raise ValueError('observed evaluation cells required')
    tolerance = 512*torch.finfo(torch.float64).eps*max(1., abs(native_total), abs(total_total))
    if abs(native_total-total_total-allocation_total) > tolerance:
        raise FloatingPointError('aggregate observed-mass deviance decomposition differs')
    return dict(per_gene=rows, observed_cells=nobs, native_deviance=native_total/nobs,
        observed_mass_deviance=total_total/nobs, allocation_deviance=allocation_total/nobs,
        identity_error=abs(native_total-total_total-allocation_total)/nobs,
        interpretation='diagnostic under actual observed masks; observed mass is not full-native T; no new selection endpoint')


def _copy(source, destination):
    with Path(source).open('rb') as reader:
        with Path(destination).open('xb') as writer: shutil.copyfileobj(reader, writer)


def _execute_arm(arm, config, root, output, training, images, genes, options, monitor):
    start = time.perf_counter()
    path = output/(arm+'_model.npz')
    model = restored = None
    if arm in ARMS[:2]:
        model = AllocationField.fit(training, options=replace(options,
            mode='tree' if arm == 'tree_allocation' else 'flat'), guard=monitor.guard)
        fit_seconds = time.perf_counter()-start
        identity = model.save(path)
        restored = AllocationField.load(path, expected_sha256=identity)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if model.report['training']['steps'] != 80:
            raise ValueError('fixed allocation 80-update schedule differs')
        cost = dict(student_updates=80, teacher_fits=0, teacher_updates=0,
            trainable_parameters=parameters, student_parameter_updates=80*parameters,
            matching='identical total architecture/initialization/opportunity; partial masks permit different fitted totals')
    elif arm == 'frozen_best':
        _copy(_relative(root, config['base_checkpoint']['path']), path)
        identity = digest(path)
        if identity != config['base_checkpoint']['sha256']:
            raise ValueError('frozen best checkpoint copy changed')
        fit_seconds = 0.
        cost = dict(student_updates=0, teacher_fits=0, teacher_updates=0,
            historical_training=config['base_historical_cost'], selection=config['frozen_best_selection'],
            operation='original checkpoint and fields copied; no model load/fit/reprediction')
    else:
        mean = training_constant(training, genes, options.mean_floor)
        with path.open('xb') as stream:
            np.savez_compressed(stream, mean=mean.numpy(), gene_ids=np.asarray(genes),
                fit_sections=np.asarray(FIT_SECTIONS), mean_floor=np.asarray(options.mean_floor))
        identity = digest(path)
        with np.load(path, allow_pickle=False) as saved:
            restored_mean = torch.from_numpy(saved['mean'].copy())
            if not torch.equal(mean, restored_mean) or tuple(saved['gene_ids'].tolist()) != genes:
                raise ValueError('constant snapshot differs exactly')
        fit_seconds = time.perf_counter()-start
        cost = dict(student_updates=0, teacher_fits=0, teacher_updates=0,
            trainable_parameters=0, fitted_scalar_means=len(genes))
    monitor.guard()
    prediction_start, entries = time.perf_counter(), []
    for case in EVAL_SECTIONS:
        monitor.guard()
        image, target = images[case], output/(arm+'_'+case+'.npz')
        if arm == 'frozen_best':
            historical = next(item for item in config['base_predictions'] if item['case'] == case)
            source = _relative(root, historical['path'])
            read_mean_field(source, image=image, genes=genes, model_id=identity,
                expected_sha256=historical['sha256'])
            _copy(source, target)
            if digest(target) != historical['sha256']:
                raise ValueError('frozen best field original bytes changed')
        else:
            if arm == 'constant':
                prediction = Prediction(case, image.support_ids, genes,
                    restored_mean.log().expand(len(image.support_ids), -1),
                    torch.zeros((len(image.support_ids), 0), dtype=torch.float64),
                    dict(training_only_constant=True, assay=ASSAY, support=SUPPORT))
            else:
                prediction = restored.predict(image, genes)
                exact_prediction_agreement(model.predict(image, genes), prediction)
            persist_prediction(prediction, target, model_id=identity, metadata=dict(arm=arm,
                assay=ASSAY, support=SUPPORT, source_group=image.source_group,
                inputs='H&E only; no target RNA or target total at deployment', save_reload_exact=True,
                prospective_config=config.get('prospective_config_identity')))
        read_mean_field(target, image=image, genes=genes, model_id=identity,
            expected_sha256=digest(target))
        entries.append(dict(arm=arm, case=case, path=target.name,
            sha256=digest(target), model_id=identity, original_bytes=arm == 'frozen_best'))
        monitor.guard()
    return entries, dict(fit_seconds=fit_seconds,
        artifact_and_prediction_seconds=time.perf_counter()-prediction_start,
        model_path=path.name, model_sha256=identity, cost=cost,
        model_report=model.report if model is not None else None)


def _failure(attempt, exc, output, prefix):
    attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
        partial_artifacts=[dict(path=path.name, sha256=digest(path)) for path in sorted(output.glob(prefix+'*.npz'))],
        failure_policy='no retry, replacement, checkpoint selection or outcome-dependent reconfiguration')


def _run(config, root, output, options, monitor):
    record = dict(schema='virtualst.allocation_development_attempt.v1', status='STARTED', config=config,
        training=[], predictions=[], held_truth_opened=False,
        interpretation='adaptive development; matched total architecture, not identical fitted T; no population significance')
    write_json(output/'started.json', record)
    try:
        monitor.guard()
        inventory, panel, genes, fit_groups, eval_groups = verify_frozen_inputs(config, root)
        write_json(output/'panel_before_counts.json', dict(gene_ids=genes, fit_sections=FIT_SECTIONS,
            eval_sections=EVAL_SECTIONS, fit_source_groups=fit_groups, eval_source_groups=eval_groups,
            inherited_panel_sha256=config['parent_panel']['sha256'], held_truth_opened=False))
        images = {}
        for case in (*FIT_SECTIONS, *EVAL_SECTIONS):
            images[case] = bind_feature_producer(load_cached_image(inventory[case], root,
                assay=ASSAY, support=SUPPORT), config['feature_producer'])
            monitor.guard()
        write_json(output/'image_intake.json', [dict(section=case, source_group=images[case].source_group,
            nodes=len(images[case].support_ids), feature_width=images[case].features.shape[1],
            edges=len(images[case].edges), ancestry=json.loads(images[case].feature_source))
            for case in (*FIT_SECTIONS, *EVAL_SECTIONS)])
        training = []
        for case in FIT_SECTIONS:
            training.append((images[case], _counts(inventory[case], images[case], genes, root)))
            monitor.guard()
        for arm in ARMS:
            attempt = dict(arm=arm, status='STARTED', planned_prediction_fields=4,
                planned_student_updates=80 if arm in ARMS[:2] else 0, planned_teacher_fits=0)
            record['training'].append(attempt)
            start = time.perf_counter()
            try:
                monitor.begin_arm(arm)
                entries, detail = _execute_arm(arm, config, root, output, training, images,
                    genes, options, monitor)
                if arm == 'flat_allocation':
                    tree = record['training'][0]
                    if (tree['status'] == 'COMPLETE'
                            and tree['cost']['trainable_parameters'] != detail['cost']['trainable_parameters']):
                        raise ValueError('matched tree/flat trainable parameter counts differ')
                record['predictions'].extend(entries)
                attempt.update(detail, status='COMPLETE', persisted_prediction_fields=len(entries))
            except GlobalBudgetExceeded as exc:
                _failure(attempt, exc, output, arm+'_')
                attempt['elapsed_seconds'] = time.perf_counter()-start
                write_json(output/(arm+'_attempt.json'), attempt)
                raise
            except Exception as exc:
                _failure(attempt, exc, output, arm+'_')
                attempt['persisted_prediction_fields'] = 0
            finally:
                attempt['elapsed_seconds'] = time.perf_counter()-start
                monitor.end_arm()
            write_json(output/(arm+'_attempt.json'), attempt)
            monitor.guard()
        barrier = prediction_barrier(record['predictions'], record['training'], output)
        write_json(output/'prediction_barrier.json', dict(status='ALL_PLANNED_ARMS_COMPLETE_OR_EXPLICITLY_FAILED',
            held_truth_opened=False, entries=record['predictions'], attempts=record['training'], **barrier))
        monitor.guard()
        record['held_truth_opened'] = True
        evaluation = {}
        for case in EVAL_SECTIONS:
            evaluation[case] = _counts(inventory[case], images[case], genes, root)
            monitor.guard()
        metrics, diagnostics = [], []
        for entry in record['predictions']:
            monitor.guard()
            image, observation = images[entry['case']], evaluation[entry['case']]
            mean = read_mean_field(output/entry['path'], image=image, genes=genes,
                model_id=entry['model_id'], expected_sha256=entry['sha256'])
            score = count_metrics(mean, observation, image)
            decomposition = deviance_decomposition(mean, observation)
            if not math.isclose(score['poisson_deviance'], decomposition['native_deviance'], rel_tol=1e-11, abs_tol=1e-11):
                raise FloatingPointError('diagnostic and primary native Poisson deviance disagree')
            metrics.append(dict(arm=entry['arm'], **score))
            diagnostics.append(dict(arm=entry['arm'], case_id=entry['case'], **decomposition))
        record.update(status='COMPLETE_WITH_FAILED_ARMS' if barrier['failed_arms'] else 'COMPLETE',
            metrics=metrics, source_group_means=source_equal_aggregate(metrics), barrier=barrier,
            deviance_diagnostics=diagnostics,
            failed_arms={attempt['arm']:attempt['error'] for attempt in record['training'] if attempt['status'] == 'FAILED'},
            cost_accounting=dict(planned_new_student_fits=2, planned_new_student_updates=160,
                planned_teacher_fits=0, planned_teacher_updates=0,
                completed_new_student_fits=sum(attempt['status'] == 'COMPLETE'
                    for attempt in record['training'][:2]),
                completed_new_student_updates=sum(attempt['cost']['student_updates']
                    for attempt in record['training'][:2] if attempt['status'] == 'COMPLETE'),
                historical_best_cost=config['base_historical_cost'], historical_best_refits=0,
                failed_partial_work='retained in terminal attempt receipts; no completed cost inferred'),
            resources=monitor.report())
        monitor.guard()
        write_json(output/'result.json', record)
        print(json.dumps(dict(status=record['status'], source_group_means=record['source_group_means'],
            resources=monitor.report(), output=str(output)), allow_nan=False), flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
            resources=monitor.report())
        write_json(output/('failure_after_result.json' if (output/'result.json').exists() else 'result.json'), record)
        raise


def run(config, *, root=ROOT, output=None, config_path=None):
    root = Path(root).resolve()
    options, target = validate_config(config, root=root, output=output)
    config = json.loads(json.dumps(config, allow_nan=False))
    if config_path is not None:
        path = _relative(root, config_path)
        if json.loads(path.read_text(encoding='utf-8')) != config:
            raise ValueError('prospective config file differs')
        config['prospective_config_identity'] = dict(path=path.relative_to(root).as_posix(),
            bytes=path.stat().st_size, sha256=digest(path))
    target.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limits = nullcontext()
    else:
        limits = threadpool_limits(limits=1)
    with limits:
        return _run(config, root, target, options, ResourceMonitor(config, target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = _relative(ROOT, args.config)
    run(json.loads(path.read_text(encoding='utf-8')), output=args.output, config_path=args.config)


if __name__ == '__main__':
    main()
