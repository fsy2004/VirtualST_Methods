"""One cached full-coordinate versus fixed full-thin-SVD basis cost screen.

The saved common fine checkpoint is reused without fitting. Only A/B fine RNA
enters the two new twenty-update learners. This is an adaptive cached-head screen.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .allocation_development import read_mean_field, _copy
from .cohort import freeze_panel, load_cached_image
from .compiled_band import CompiledBandField, fit_compiled
from .data import persist_prediction
from .development import ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, _counts, count_metrics, digest, write_json
from .feature_identity import bind_feature_producer
from .molecular_development import (ResourceMonitor, _relative, verify_pins, validate_roles,
    exact_prediction_agreement, source_equal_aggregate, FIT_SECTIONS, EVAL_SECTIONS)
from .projective_development import (REQUIRED_SOURCE_PATHS as PROJECTIVE_SOURCE_PATHS,
    FIXED_OPTIONS, FINE_SECTIONS, BAND_POLICY, band_definitions, canonical_case, frontier_from_native)
from .projective_staged import StagedProjectiveField


ARMS = ('cached_full', 'compiled_basis', 'frozen_fine')
SCHEMA = 'virtualst.compiled_band_development_config.v1'
WORK_AREA = Path('work/compiled_band_development_20261016')
REQUIRED_SOURCE_PATHS = (*PROJECTIVE_SOURCE_PATHS, 'src/virtualst/compiled_band.py',
    'src/virtualst/compiled_band_development.py')
RESOURCE_LIMITS = dict(arm_seconds=300, total_seconds=900, rss_bytes=3*1024**3,
    output_bytes=512*1024**2)
SCREEN = dict(min_additional_fit_speedup=2., max_mean_primary_relative_worsening=.01,
    min_sources_within_one_percent=3, max_source_primary_relative_worsening=.05)
CONTROL_LOG_MEAN_TOLERANCE = 1e-9


def verify_source_closure(pins):
    paths = [Path(pin['path']).as_posix() for pin in pins]
    if len(paths) != len(set(paths)) or not set(REQUIRED_SOURCE_PATHS) <= set(paths):
        raise ValueError('unique complete compiled-band execution dependency pins required')


def validate_config(config, *, root=ROOT, output=None):
    if (config.get('schema') != SCHEMA or config.get('date') != '2026-10-16'
            or config.get('status') != 'FROZEN_BEFORE_REAL_INTAKE' or config.get('seed') != 20261016
            or tuple(config.get('arms', ())) != ARMS or tuple(config.get('fit_sections', ())) != FIT_SECTIONS
            or tuple(config.get('fine_sections', ())) != FINE_SECTIONS
            or tuple(config.get('eval_sections', ())) != EVAL_SECTIONS or config.get('genes') != 128
            or config.get('new_steps') != 20 or config.get('planned_new_updates') != 40):
        raise ValueError('fixed two-by-twenty cached fine-only schedule required')
    if (config['projective_options'] != asdict(FIXED_OPTIONS)
            or config['screen'] != SCREEN or config['control_log_mean_tolerance'] != CONTROL_LOG_MEAN_TOLERANCE):
        raise ValueError('inherited fixed options and prospective descriptive screen required')
    geometry = config['geometry_options']
    if (geometry != dict(coarse_cut_depth=2, band_count=geometry.get('band_count'), band_policy=BAND_POLICY)):
        raise ValueError('inherited computational geometry contract required; no coarse RNA intake')
    band_definitions(geometry['band_count'])
    if any(type(config.get(key)) not in (int, float) or config[key] != value
           for key, value in RESOURCE_LIMITS.items()):
        raise ValueError('fixed compiled-band arm/invocation/RSS/output limits required')
    if not isinstance(config.get('feature_producer'), dict) or not config['feature_producer']:
        raise ValueError('inherited frozen H-only producer required')
    if tuple(item['case'] for item in config['frozen_predictions']) != EVAL_SECTIONS:
        raise ValueError('four ordered original isolated-fine prediction fields required')
    if (config['historical_cost']['frozen_additional_fit_seconds'] != 11.495728599998984
            or config['historical_cost']['parent_updates'] != 20
            or config['historical_cost']['frozen_additional_updates'] != 20
            or config['historical_cost']['frozen_ancestry_updates'] != 40):
        raise ValueError('exact historical parent/fine-continuation opportunity required')
    target = _relative(root, config['output'])
    if target != (Path(root)/WORK_AREA/'run01').resolve():
        raise ValueError('one exclusive compiled-band run01 required')
    if output is not None and _relative(root, output) != target:
        raise ValueError('CLI output differs from frozen compiled-band config')
    return target


def verify_frozen_inputs(config, root):
    pins = list(config['code_pins'])+list(config.get('test_pins', ()))
    pins += [config[name] for name in ('contract', 'parent_panel', 'parent_config',
        'common_checkpoint', 'common_history', 'frozen_checkpoint', 'frozen_history', 'image_intake_metadata')]
    pins += list(config['frozen_predictions'])
    for name in ('protocol', 'constructed_check_evidence'):
        if name in config: pins.append(config[name])
    verify_pins(root, pins); verify_source_closure(config['code_pins'])
    parent_config = json.loads(_relative(root, config['parent_config']['path']).read_text(encoding='utf-8'))
    if parent_config['schema'] != 'virtualst.projective_development_config.v1':
        raise ValueError('prospectively frozen parent projective configuration required')
    for name in ('contract', 'parent_panel', 'feature_producer', 'image_intake_metadata', 'geometry_options'):
        if config[name] != parent_config[name]: raise ValueError('parent native/H-only contract differs: '+name)
    if config['projective_options'] != parent_config['projective_options']:
        raise ValueError('parent model options differ')
    verify_pins(root, parent_config['code_pins'])
    contract = json.loads(_relative(root, config['contract']['path']).read_text(encoding='utf-8'))
    inventory = {row['section']:row for row in contract['observed_inventory']}
    if len(inventory) != len(contract['observed_inventory']): raise ValueError('ambiguous source inventory')
    fit_groups, eval_groups = validate_roles(inventory)
    panel = json.loads(_relative(root, config['parent_panel']['path']).read_text(encoding='utf-8'))
    genes = tuple(panel['gene_ids'])
    if (len(genes) != 128 or len(set(genes)) != 128 or tuple(panel['fit_sections']) != FIT_SECTIONS
            or freeze_panel([inventory[s] for s in FIT_SECTIONS], root, genes=genes) != genes):
        raise ValueError('exact historical literal 128-gene fitting panel required')
    metadata = json.loads(_relative(root, config['image_intake_metadata']['path']).read_text(encoding='utf-8'))
    if (tuple(row['section'] for row in metadata) != (*FIT_SECTIONS, *EVAL_SECTIONS)
            or any(type(row['nodes']) is not int or row['nodes'] < 1 for row in metadata)
            or any(row['feature_width'] != config['feature_producer']['feature_width'] for row in metadata)
            or max(1, math.ceil(math.log2(max(row['nodes'] for row in metadata)))) != config['geometry_options']['band_count']):
        raise ValueError('inherited H-only node/feature/band metadata differs')
    common = json.loads(_relative(root, config['common_history']['path']).read_text(encoding='utf-8'))
    frozen = json.loads(_relative(root, config['frozen_history']['path']).read_text(encoding='utf-8'))
    if (common['status'] != 'COMPLETE' or common['new_updates'] != 20
            or common['model_sha256'] != config['common_checkpoint']['sha256']
            or common['model_report']['kind'] != 'common isolated fine checkpoint'
            or common['parameter_sha256'] != common['model_report']['fine_checkpoint_parameter_sha256']
            or frozen['status'] != 'COMPLETE' or frozen['arm'] != 'isolated_fine_only'
            or frozen['model_sha256'] != config['frozen_checkpoint']['sha256']
            or frozen['fit_seconds'] != config['historical_cost']['frozen_additional_fit_seconds']
            or frozen['cost']['new_updates'] != 20 or frozen['cost']['ancestry_updates'] != 40
            or frozen['model_report']['common_fine_checkpoint_parameter_sha256'] != common['parameter_sha256']):
        raise ValueError('exact common20 versus historical fine40 checkpoint ancestry differs')
    return inventory, genes, metadata, common, frozen, fit_groups, eval_groups


def prediction_barrier(entries, attempts, output):
    if tuple(attempt['arm'] for attempt in attempts) != ARMS:
        raise ValueError('all three planned compiled-band arm receipts required')
    complete = set()
    for attempt in attempts:
        if attempt['status'] == 'COMPLETE': complete.add(attempt['arm'])
        elif attempt['status'] != 'FAILED' or not attempt.get('error'):
            raise ValueError('every compiled arm must complete or explicitly fail before held truth')
    expected = {(arm, case) for arm in complete for case in EVAL_SECTIONS}
    if {(entry['arm'], entry['case']) for entry in entries} != expected or len(entries) != len(expected):
        raise ValueError('complete compiled-band fields absent before held truth')
    for entry in entries:
        path = _relative(output, entry['path'])
        if not path.is_file() or digest(path) != entry['sha256']:
            raise ValueError('persisted compiled-band field identity differs')
    return dict(planned_fields=12, complete_fields=len(entries),
        failed_arms=[attempt['arm'] for attempt in attempts if attempt['status'] == 'FAILED'])


def compare_frozen_log_mean(prediction, source, *, image, genes, model_id, expected_sha256):
    reference = read_mean_field(source, image=image, genes=genes, model_id=model_id,
        expected_sha256=expected_sha256)
    with np.load(source, allow_pickle=False) as saved:
        log_reference = torch.from_numpy(saved['log_mean'].copy())
    if log_reference.shape != prediction.log_mean.shape or not bool(torch.isfinite(log_reference).all()):
        raise ValueError('historical fine log-mean dimensions/finite values differ')
    error = float((prediction.log_mean-log_reference).abs().max())
    relative = float(((prediction.mean-reference).abs()/reference).max())
    if not math.isfinite(error) or error > CONTROL_LOG_MEAN_TOLERANCE:
        raise ValueError('cached-full versus original fine log-mean discrepancy exceeds frozen tolerance')
    return dict(max_abs_log_mean_error=error, max_relative_mean_error=relative,
        absolute_log_tolerance=CONTROL_LOG_MEAN_TOLERANCE, bitwise_agreement_claim=False)


def continuation_screen(source_means, attempts):
    completed = {attempt['arm']:attempt for attempt in attempts if attempt['status'] == 'COMPLETE'}
    if any(arm not in completed or arm not in source_means for arm in ARMS):
        return dict(status='UNAVAILABLE_FAILED_ARM', passed=False,
            interpretation='descriptive cost screen unavailable; no rescue or efficacy inference for missing arms')
    full, basis = source_means['cached_full'], source_means['compiled_basis']
    reference, candidate = full['source_groups'], basis['source_groups']
    if set(reference) != set(candidate) or len(reference) != 4:
        raise ValueError('four matched source groups required for the descriptive cost screen')
    differences = {source:candidate[source]['poisson_deviance']/reference[source]['poisson_deviance']-1
                   for source in reference}
    full_time = completed['cached_full']['additional_fit_wall_seconds']
    basis_time = completed['compiled_basis']['additional_fit_wall_seconds']
    if min(full_time, basis_time) <= 0: raise ValueError('positive measured additional fitting times required')
    speedup = full_time/basis_time
    mean_difference = basis['mean']['poisson_deviance']/full['mean']['poisson_deviance']-1
    within = sum(candidate[source]['poisson_deviance'] <= reference[source]['poisson_deviance']*
        (1+SCREEN['max_mean_primary_relative_worsening']) for source in reference)
    passed = (speedup >= SCREEN['min_additional_fit_speedup']
        and basis['mean']['poisson_deviance'] <= full['mean']['poisson_deviance']*
            (1+SCREEN['max_mean_primary_relative_worsening'])
        and within >= SCREEN['min_sources_within_one_percent']
        and all(candidate[source]['poisson_deviance'] <= reference[source]['poisson_deviance']*
            (1+SCREEN['max_source_primary_relative_worsening']) for source in reference))
    secondary = {metric:dict(relative_vs_cached_full=basis['mean'][metric]/full['mean'][metric]-1,
        relative_vs_frozen_fine=basis['mean'][metric]/source_means['frozen_fine']['mean'][metric]-1)
        for metric in ('count_mse', 'graph_difference_mse')
        if all(source_means[arm]['mean'][metric] is not None and source_means[arm]['mean'][metric] > 0 for arm in ARMS)}
    return dict(status='PASS_DESCRIPTIVE_SCREEN' if passed else 'FAIL_DESCRIPTIVE_SCREEN', passed=passed,
        additional_fit_wall_speedup=speedup, primary_relative_worsening=mean_difference,
        source_primary_relative_worsening=differences, sources_within_one_percent=within,
        secondary=secondary, thresholds=SCREEN,
        single_model_historical_total_speedup=completed['cached_full']['single_model_historical_total_seconds']/
            completed['compiled_basis']['single_model_historical_total_seconds'],
        interpretation='adaptive descriptive cached-head cost screen; no noninferiority confidence interval, whole-pipeline speed or scientific-goal completion claim')


def _failure(attempt, exc, output, prefix):
    attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
        partial_artifacts=[dict(path=path.name, sha256=digest(path)) for path in sorted(output.glob(prefix+'*.npz'))],
        failure_policy='terminal; no retry, rank selection, replacement or post-result rescue')


def _execute_arm(arm, config, root, output, cases, genes, pairs, base, history, parent_load_seconds, monitor):
    path, model, restored = output/(arm+'_model.npz'), None, None
    checks, fit_seconds = [], 0.
    if arm == 'frozen_fine':
        _copy(_relative(root, config['frozen_checkpoint']['path']), path)
        identity = digest(path)
        if identity != config['frozen_checkpoint']['sha256']: raise ValueError('frozen fine checkpoint original bytes changed')
        cost = dict(new_updates=0, historical_additional_fit_seconds=history[1]['fit_seconds'],
            operation='original fine40 checkpoint and fields copied; no fit/model-load/reprediction')
        total = history[0]['elapsed_seconds']+history[1]['fit_seconds']
    else:
        if base is None: raise ValueError('saved common fine checkpoint unavailable; no substitute or refit')
        parameterization = 'full' if arm == 'cached_full' else 'basis'
        start = time.perf_counter()
        model = fit_compiled(base, pairs, parameterization=parameterization, steps=20,
            diagnostic_cases=tuple(cases.values()), guard=monitor.guard)
        fit_seconds = time.perf_counter()-start
        report = model.report
        if (report['common_fine_checkpoint_parameter_sha256'] != base.report['fine_checkpoint_parameter_sha256']
                or report['first_stage']['steps'] != 20 or report['second_stage']['steps'] != 20
                or report['new_optimizer_updates'] != 20 or report['ancestry_optimizer_updates'] != 40
                or report['optimizer_reset'] is not True or report['weight_decay'] != 0.
                or report['cache']['RNA_values'] is not False):
            raise ValueError('compiled common checkpoint/fine opportunity/cache ancestry differs')
        expected_rank = min(len(base.bands)*base.options.hidden_width, base.bands[0].program[0].in_features)
        if (model.parameterization != parameterization or model.basis_rows != (expected_rank if parameterization == 'basis' else 0)):
            raise ValueError('complete fixed thin-SVD row count differs; no rank menu')
        measured = report['costs']
        for name in ('initialization_seconds', 'svd_seconds', 'cache_seconds', 'optimization_seconds',
                     'inference_compilation_seconds', 'total_fit_seconds'):
            if not math.isfinite(measured[name]) or measured[name] < 0:
                raise ValueError('finite nonnegative declared fitting component times required')
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if measured['trainable_parameters'] != parameters:
            raise ValueError('reported compiled trainable capacity differs')
        identity = model.save(path); restored = CompiledBandField.load(path, expected_sha256=identity)
        cost = dict(new_updates=20, ancestry_updates=40, parent_refits=0, teacher_fits=0,
            trainable_parameters=parameters, components=measured, initialization=report['initialization'],
            fit_wall_scope='entire fit_compiled call: initialization/SVD, H cache,20 optimization updates and inference composition')
        total = history[0]['elapsed_seconds']+parent_load_seconds+fit_seconds
    monitor.guard()
    entries = []
    for section in EVAL_SECTIONS:
        case, target = cases[section], output/(arm+'_'+section+'.npz')
        historical = next(item for item in config['frozen_predictions'] if item['case'] == section)
        source = _relative(root, historical['path'])
        if arm == 'frozen_fine':
            read_mean_field(source, image=case.image, genes=genes,
                model_id=config['frozen_checkpoint']['sha256'], expected_sha256=historical['sha256'])
            _copy(source, target)
            if digest(target) != historical['sha256']: raise ValueError('frozen fine field original bytes changed')
        else:
            prediction = restored.predict(case, genes)
            exact_prediction_agreement(model.predict(case, genes), prediction)
            if arm == 'cached_full':
                checks.append(dict(case=section, **compare_frozen_log_mean(prediction, source,
                    image=case.image, genes=genes, model_id=config['frozen_checkpoint']['sha256'],
                    expected_sha256=historical['sha256'])))
            persist_prediction(prediction, target, model_id=identity, metadata=dict(arm=arm,
                assay=ASSAY, support=SUPPORT, inputs='H-only native fine means; no target RNA/total',
                tree_id=case.tree.identity(), save_reload_exact=True,
                prospective_config=config.get('prospective_config_identity')))
        read_mean_field(target, image=case.image, genes=genes, model_id=identity, expected_sha256=digest(target))
        entries.append(dict(arm=arm, case=section, path=target.name, sha256=digest(target), model_id=identity))
        monitor.guard()
    return entries, dict(additional_fit_wall_seconds=fit_seconds,
        single_model_historical_total_seconds=total,
        total_cost_scope='historical common-stage elapsed plus this additional fit and parent load where used; cached-head receipt sum, not newly measured end-to-end pipeline',
        model_path=path.name, model_sha256=identity, cost=cost, original_fine_equivalence=checks,
        model_report=model.report if model is not None else None)


def _run(config, root, output, monitor):
    record = dict(schema='virtualst.compiled_band_development_attempt.v1', status='STARTED', config=config,
        parent_load=dict(status='NOT_STARTED'), training=[], predictions=[], held_truth_opened=False,
        interpretation='same adaptive native cases; full-thin-SVD restriction and generic H caching separated')
    write_json(output/'started.json', record)
    try:
        monitor.guard()
        inventory, genes, metadata, common, frozen, fit_groups, eval_groups = verify_frozen_inputs(config, root)
        definitions, cases = band_definitions(config['geometry_options']['band_count']), {}
        expected_nodes = {row['section']:row['nodes'] for row in metadata}
        for section in (*FIT_SECTIONS, *EVAL_SECTIONS):
            image = bind_feature_producer(load_cached_image(inventory[section], root,
                assay=ASSAY, support=SUPPORT), config['feature_producer'])
            if len(image.support_ids) != expected_nodes[section]: raise ValueError('frozen H-only support count differs')
            cases[section] = canonical_case(image, definitions); monitor.guard()
        write_json(output/'inputs_before_counts.json', dict(gene_ids=genes,
            fine_RNA_sections=FINE_SECTIONS, coarse_RNA_sections=[], H_only_cases=list(cases),
            parent_preprocessing_H_sections=FIT_SECTIONS, parent_offset_RNA_sections=FINE_SECTIONS,
            fit_source_groups=fit_groups, eval_source_groups=eval_groups, band_definitions=definitions,
            tree_ids={section:case.tree.identity() for section,case in cases.items()}, held_truth_opened=False))
        pairs = []
        for section in FINE_SECTIONS:
            native = _counts(inventory[section], cases[section].image, genes, root)
            pairs.append((cases[section], frontier_from_native(cases[section], native))); del native
            monitor.guard()
        pairs = tuple(pairs); base = None; start = time.perf_counter(); load = record['parent_load']
        try:
            load['status'] = 'STARTED'
            base = StagedProjectiveField.load(_relative(root, config['common_checkpoint']['path']),
                expected_sha256=config['common_checkpoint']['sha256'])
            if (base.report['kind'] != 'common isolated fine checkpoint'
                    or base.report['fine_checkpoint_parameter_sha256'] != common['parameter_sha256']
                    or base.report['training']['steps'] != 20 or asdict(base.options) != asdict(FIXED_OPTIONS)
                    or base.gene_ids != genes or base.assay != ASSAY or base.support != SUPPORT
                    or base.fit_case_ids != FINE_SECTIONS or base.offset_fit_case_ids != FINE_SECTIONS
                    or base.image_fit_case_ids != FIT_SECTIONS):
                raise ValueError('loaded checkpoint is not exact common fine20 with inherited H/RNA boundaries')
            load.update(status='COMPLETE', new_updates=0, parent_refits=0,
                historical_common_stage_seconds=common['elapsed_seconds'],
                historical_common_optimizer_seconds=common['model_report']['training']['seconds'],
                parameter_sha256=common['parameter_sha256'])
        except Exception as exc:
            _failure(load, exc, output, 'parent'); base = None
        finally:
            load['elapsed_seconds'] = time.perf_counter()-start
            write_json(output/'parent_load_attempt.json', load)
        monitor.guard()
        for arm in ARMS:
            attempt = dict(arm=arm, status='STARTED', planned_prediction_fields=4,
                planned_new_updates=0 if arm == 'frozen_fine' else 20)
            record['training'].append(attempt); start = time.perf_counter()
            try:
                monitor.begin_arm(arm)
                entries, detail = _execute_arm(arm, config, root, output, cases, genes, pairs,
                    base, (common, frozen), load['elapsed_seconds'], monitor)
                record['predictions'].extend(entries)
                attempt.update(detail, status='COMPLETE', persisted_prediction_fields=len(entries))
            except GlobalBudgetExceeded as exc:
                _failure(attempt, exc, output, arm+'_'); raise
            except Exception as exc: _failure(attempt, exc, output, arm+'_')
            finally:
                attempt['elapsed_seconds'] = time.perf_counter()-start; monitor.end_arm()
                write_json(output/(arm+'_attempt.json'), attempt)
            monitor.guard()
        barrier = prediction_barrier(record['predictions'], record['training'], output)
        write_json(output/'prediction_barrier.json', dict(status='ALL_PLANNED_ARMS_COMPLETE_OR_EXPLICITLY_FAILED',
            held_truth_opened=False, entries=record['predictions'], attempts=record['training'], **barrier))
        monitor.guard(); record['held_truth_opened'] = True
        evaluation = {}
        for section in EVAL_SECTIONS:
            evaluation[section] = _counts(inventory[section], cases[section].image, genes, root); monitor.guard()
        metrics = []
        for entry in record['predictions']:
            image = cases[entry['case']].image
            mean = read_mean_field(output/entry['path'], image=image, genes=genes,
                model_id=entry['model_id'], expected_sha256=entry['sha256'])
            metrics.append(dict(arm=entry['arm'], **count_metrics(mean, evaluation[entry['case']], image)))
            monitor.guard()
        aggregate = source_equal_aggregate(metrics)
        record.update(status='COMPLETE_WITH_FAILED_ARMS' if barrier['failed_arms'] else 'COMPLETE',
            metrics=metrics, source_group_means=aggregate, barrier=barrier,
            descriptive_screen=continuation_screen(aggregate, record['training']),
            failed_arms={a['arm']:a['error'] for a in record['training'] if a['status'] == 'FAILED'},
            cost_accounting=dict(planned_new_fits=2, planned_new_updates=40, parent_refits=0,
                completed_new_updates=sum(a['cost']['new_updates'] for a in record['training'] if a['status'] == 'COMPLETE'),
                historical_common_stage_seconds=common['elapsed_seconds'],
                historical_common_optimizer_seconds=common['model_report']['training']['seconds'],
                historical_frozen_additional_fit_seconds=frozen['fit_seconds'], parent_load_seconds=load['elapsed_seconds'],
                failed_partial_updates='not inferred; errors/elapsed/partial artifacts retained'), resources=monitor.report())
        monitor.guard(); write_json(output/'result.json', record)
        print(json.dumps(dict(status=record['status'], descriptive_screen=record['descriptive_screen'],
            source_group_means=aggregate, resources=monitor.report(), output=str(output)), allow_nan=False), flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
            resources=monitor.report())
        write_json(output/('failure_after_result.json' if (output/'result.json').exists() else 'result.json'), record)
        raise


def run(config, *, root=ROOT, output=None, config_path=None):
    root = Path(root).resolve(); target = validate_config(config, root=root, output=output)
    config = json.loads(json.dumps(config, allow_nan=False))
    if config_path is not None:
        path = _relative(root, config_path)
        if json.loads(path.read_text(encoding='utf-8')) != config: raise ValueError('prospective config file differs')
        config['prospective_config_identity'] = dict(path=path.relative_to(root).as_posix(),
            bytes=path.stat().st_size, sha256=digest(path))
    target.mkdir(parents=True, exist_ok=False); torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError: limits = nullcontext()
    else: limits = threadpool_limits(limits=1)
    with limits: return _run(config, root, target, ResourceMonitor(config, target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); path = _relative(ROOT, args.config)
    run(json.loads(path.read_text(encoding='utf-8')), output=args.output, config_path=args.config)


if __name__ == '__main__': main()
