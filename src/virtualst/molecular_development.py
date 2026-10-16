"""One prospectively frozen molecular/raw/teaching native-count comparison.

This is a finite runner, not a search interface. Held count readers are reached
only after every planned arm has either persisted its complete image-only field
set or acquired an explicit failed-arm receipt. Old outcomes remain adaptive.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import psutil
import torch

from .cohort import freeze_panel, load_cached_image
from .count_operator import OperatorOptions, SourceRegretCountOperator
from .data import persist_prediction
from .development import (ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, _counts,
                          count_metrics, digest, load_model, write_json)
from .feature_identity import bind_feature_producer
from .model import Prediction
from .molecular_field import MolecularField, MolecularFieldOptions


ARMS = ('molecular_raw', 'molecular_teaching', 'spectral_mean', 'direct_mlp', 'constant')
FIT_SECTIONS = ('A1', 'B1', 'C1', 'D1')
EVAL_SECTIONS = ('E1', 'F1', 'G2', 'H1')
SCHEMA = 'virtualst.molecular_development_config.v1'
WORK_AREA = Path('work/molecular_development_20261016')
METRICS = ('poisson_deviance', 'count_mse', 'graph_difference_mse')
REQUIRED_SOURCE_PATHS = tuple('src/virtualst/'+name+'.py' for name in (
    '__init__', 'cohort', 'data', 'development', 'model', 'solver', 'observation',
    'operator_features', 'operator_solver', 'count_operator', 'molecular_circuit',
    'molecular_field', 'compiled_circuit', 'feature_identity', 'molecular_development'))


def _relative(root, path):
    if not isinstance(path, str) or not path or Path(path).is_absolute():
        raise ValueError('repository-relative explicit path required')
    target = (Path(root)/path).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError('path escapes repository')
    return target


def verify_pins(root, pins):
    """Verify frozen byte identities without interpreting scientific arrays."""
    for pin in pins:
        target = _relative(root, pin['path'])
        if (type(pin['bytes']) is not int or pin['bytes'] < 0
                or target.stat().st_size != pin['bytes'] or digest(target) != pin['sha256']):
            raise ValueError('prospective input/source identity differs: '+pin['path'])


def verify_source_closure(pins):
    """Pin executed dependencies while allowing independent new source work."""
    if not set(REQUIRED_SOURCE_PATHS) <= {Path(pin['path']).as_posix() for pin in pins}:
        raise ValueError('complete molecular execution source closure pins required')


def validate_config(config, *, root=ROOT, output=None):
    """Reject changed schedules, grids, capacity mismatch and unbounded work."""
    if (config.get('schema') != SCHEMA or config.get('date') != '2026-10-16'
            or config.get('status') != 'FROZEN_BEFORE_REAL_INTAKE'
            or config.get('seed') != 20261016 or tuple(config.get('arms', ())) != ARMS
            or tuple(config.get('fit_sections', ())) != FIT_SECTIONS
            or tuple(config.get('eval_sections', ())) != EVAL_SECTIONS
            or config.get('genes') != 128):
        raise ValueError('one fixed date/seed/panel/arm/case schedule required')
    if not isinstance(config.get('feature_producer'), dict) or not config['feature_producer']:
        raise ValueError('frozen shared image feature producer contract required')
    for name in ('arm_seconds', 'total_seconds', 'rss_bytes', 'output_bytes'):
        value = config.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('finite positive resource limit required: '+name)
    if config['arm_seconds'] > config['total_seconds']:
        raise ValueError('arm limit exceeds invocation limit')
    molecular = MolecularFieldOptions(**config['molecular_options'])
    spectral = OperatorOptions(**config['spectral_options'])
    molecular.validate()
    spectral.validate()
    if (molecular.seed != config['seed'] or spectral.seed != config['seed']
            or spectral.aggregation != 'mean' or spectral.steps < 1
            or (molecular.fourier_width, molecular.bandwidth)
                != (spectral.fourier_width, spectral.bandwidth)):
        raise ValueError('same full image dictionary and fixed mean comparator required')
    if type(config['base_historical_cost']['steps']) is not int or config['base_historical_cost']['steps'] < 1:
        raise ValueError('historical MLP update cost required')
    seconds = config['base_historical_cost']['fit_seconds']
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('historical MLP fitting seconds required')
    if tuple(item['case'] for item in config['base_predictions']) != EVAL_SECTIONS:
        raise ValueError('all four fixed historical MLP fields required')
    for name in ('contract', 'parent_panel', 'base_checkpoint'):
        if not isinstance(config.get(name), dict):
            raise ValueError('prospective pin required: '+name)
    declared = _relative(root, config['output'])
    area = (Path(root)/WORK_AREA).resolve()
    if declared == area or not declared.is_relative_to(area):
        raise ValueError('output must be a new invocation below the ignored molecular work area')
    if output is not None and _relative(root, output) != declared:
        raise ValueError('CLI output differs from prospective config')
    return molecular, spectral, declared


def validate_roles(inventory, fit_ids=FIT_SECTIONS, eval_ids=EVAL_SECTIONS):
    if tuple(fit_ids) != FIT_SECTIONS or tuple(eval_ids) != EVAL_SECTIONS:
        raise ValueError('frozen section schedule differs')
    groups = [inventory[section]['source_group'] for section in (*fit_ids, *eval_ids)]
    if any(not isinstance(group, str) or not group for group in groups) or len(set(groups)) != 8:
        raise ValueError('four distinct fitting and four distinct evaluation source groups required')
    return tuple(groups[:4]), tuple(groups[4:])


def verify_frozen_inputs(config, root):
    pins = list(config['code_pins'])+list(config.get('test_pins', ()))
    pins += [config[name] for name in ('contract', 'parent_panel', 'base_checkpoint')]
    pins += list(config['base_predictions'])
    pins += [config['base_historical_cost']['source']]
    for name in ('protocol', 'cohort_manifest', 'constructed_check_evidence'):
        if name in config:
            pins.append(config[name])
    verify_pins(root, pins)
    verify_source_closure(config['code_pins'])
    contract = json.loads(_relative(root, config['contract']['path']).read_text(encoding='utf-8'))
    records = contract['observed_inventory']
    inventory = {item['section']: item for item in records}
    if len(inventory) != len(records):
        raise ValueError('ambiguous source inventory section identity')
    fit_groups, eval_groups = validate_roles(inventory)
    panel = json.loads(_relative(root, config['parent_panel']['path']).read_text(encoding='utf-8'))
    genes = tuple(panel['gene_ids'])
    if (len(genes) != 128 or len(set(genes)) != 128
            or tuple(panel['fit_sections']) != FIT_SECTIONS):
        raise ValueError('historical 128-gene fitting panel required')
    # Header-only membership check; held numeric RNA has no path into this call.
    if freeze_panel([inventory[s] for s in FIT_SECTIONS], root, genes=genes) != genes:
        raise ValueError('historical panel absent from fitting catalogues')
    cost = config['base_historical_cost']
    historical = json.loads(_relative(root, cost['source']['path']).read_text(encoding='utf-8'))
    if (historical['status'] != 'COMPLETE' or historical['arm'] != 'direct_mlp'
            or historical['steps'] != cost['steps'] or historical['fit_seconds'] != cost['fit_seconds']
            or historical['model_sha256'] != config['base_checkpoint']['sha256']):
        raise ValueError('historical MLP cost/checkpoint receipt differs')
    return inventory, panel, genes, fit_groups, eval_groups


class ResourceMonitor:
    """Cooperative checks inside finite fit steps and at every artifact boundary."""
    def __init__(self, config, output, *, clock=time.perf_counter, process=None):
        self.config, self.output = config, Path(output)
        self.clock, self.process = clock, process or psutil.Process()
        self.start = self.clock()
        self.peak_rss = self.peak_output = self.samples = 0
        self.arm_start = None
        self.arm_name = None
        self.arm_peaks = {}
        try:
            from threadpoolctl import threadpool_info
        except ImportError:
            self.threadpool_info = None
        else:
            self.threadpool_info = threadpool_info
        self.threadpools = []

    def begin_arm(self, name):
        self.arm_name, self.arm_start = name, self.clock()
        self.arm_peaks[name] = dict(peak_rss_bytes=0, samples=0)
        self.guard()

    def end_arm(self):
        self.arm_start, self.arm_name = None, None

    def guard(self):
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        self.samples += 1
        if self.arm_name is not None:
            arm = self.arm_peaks[self.arm_name]
            arm['peak_rss_bytes'] = max(arm['peak_rss_bytes'], rss)
            arm['samples'] += 1
        self.peak_output = max(self.peak_output,
            sum(path.stat().st_size for path in self.output.rglob('*') if path.is_file()))
        if (rss > self.config['rss_bytes'] or self.clock()-self.start > self.config['total_seconds']
                or self.peak_output > self.config['output_bytes']):
            raise GlobalBudgetExceeded('declared invocation RSS/wall/output limit')
        if torch.get_num_threads() != 1:
            raise GlobalBudgetExceeded('declared single Torch CPU thread changed')
        if self.threadpool_info is not None:
            self.threadpools = [dict(internal_api=pool.get('internal_api'),
                user_api=pool.get('user_api'), num_threads=pool.get('num_threads'))
                for pool in self.threadpool_info()]
            if any(pool['num_threads'] is not None and pool['num_threads'] > 1
                   for pool in self.threadpools):
                raise GlobalBudgetExceeded('declared single native compute thread changed')
        if self.arm_start is not None and self.clock()-self.arm_start > self.config['arm_seconds']:
            raise TimeoutError('declared per-arm wall limit')

    def report(self):
        return dict(elapsed_seconds=self.clock()-self.start, peak_rss_bytes=self.peak_rss,
            peak_output_bytes=self.peak_output, resource_samples=self.samples,
            torch_cpu_threads=torch.get_num_threads(), arms=self.arm_peaks,
            native_threadpool_monitor_available=self.threadpool_info is not None,
            native_threadpools=self.threadpools,
            monitoring='cooperative within fit steps/folds and artifact boundaries; no asynchronous kill')


def prediction_barrier(entries, attempts, output):
    """Verify complete terminal arm states and bytes before any held count read."""
    if tuple(attempt['arm'] for attempt in attempts) != ARMS:
        raise ValueError('all five planned arm receipts required before held truth')
    complete = set()
    for attempt in attempts:
        if attempt['status'] == 'COMPLETE':
            complete.add(attempt['arm'])
        elif attempt['status'] != 'FAILED' or not attempt.get('error'):
            raise ValueError('every planned arm must persist or explicitly fail')
    expected = {(arm, section) for arm in complete for section in EVAL_SECTIONS}
    actual = {(item['arm'], item['case']) for item in entries}
    if actual != expected or len(entries) != len(expected):
        raise ValueError('complete per-arm persisted prediction set absent before held truth')
    for item in entries:
        path = _relative(Path(output), item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('prediction identity changed before held truth')
    return dict(planned_fields=20, complete_fields=len(entries), failed_arms=[
        attempt['arm'] for attempt in attempts if attempt['status'] == 'FAILED'])


def exact_prediction_agreement(left, right):
    if (left.case_id != right.case_id or left.support_ids != right.support_ids
            or left.gene_ids != right.gene_ids or left.units != right.units
            or any(not torch.equal(getattr(left, name), getattr(right, name))
                   for name in ('log_mean', 'mean', 'state'))):
        raise ValueError('save/reload prediction differs exactly')


def compare_historical_prediction(prediction, path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('historical MLP prediction identity differs')
    with np.load(path, allow_pickle=False) as saved:
        if (tuple(saved['support_ids'].tolist()) != prediction.support_ids
                or tuple(saved['gene_ids'].tolist()) != prediction.gene_ids
                or not torch.equal(torch.from_numpy(saved['mean'].copy()), prediction.mean)):
            raise ValueError('unchanged historical MLP native field differs exactly')


def source_equal_aggregate(metrics):
    """Average sections inside sources, then give each declared source one vote."""
    by_arm = defaultdict(lambda: defaultdict(list))
    for row in metrics:
        by_arm[row['arm']][row['source_group']].append(row)
    result = {}
    for arm, sources in by_arm.items():
        source_means = {}
        for source, rows in sources.items():
            source_means[source] = {key: (sum(row[key] for row in rows)/len(rows)
                if all(row[key] is not None for row in rows) else None) for key in METRICS}
        result[arm] = dict(source_groups=source_means, source_count=len(sources),
            mean={key: (sum(row[key] for row in source_means.values())/len(source_means)
                if all(row[key] is not None for row in source_means.values()) else None) for key in METRICS})
    return result


def training_constant(training, genes, floor):
    groups = Counter(image.source_group for image, _ in training)
    numerator = torch.zeros(len(genes), dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for image, observation in training:
        mask = observation.observed
        if not mask.any():
            raise ValueError('training constant needs observed native cells')
        weight = 1/(len(groups)*groups[image.source_group]*int(mask.sum()))
        safe = torch.zeros_like(observation.counts)
        safe[mask] = observation.counts[mask]
        numerator += weight*safe.sum(0)
        denominator += weight*mask.sum(0).to(torch.float64)
    if torch.any(denominator <= 0):
        raise ValueError('every historical query gene needs fitting observations')
    return (numerator/denominator).clamp_min(floor)


def _model_cost(model, arm, config):
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    buffers = sum(buffer.numel() for buffer in model.buffers())
    cost = dict(parameter_elements=parameters, trainable_parameters=trainable,
        buffer_elements=buffers, capacity_matched=False)
    if arm.startswith('molecular_'):
        folds = model.report['teacher_folds']
        teacher_updates = sum(fold['training']['steps'] for fold in folds)
        if len(folds) != (4 if arm == 'molecular_teaching' else 0):
            raise ValueError('declared four out-of-source teacher fits differ')
        cost.update(student_updates=model.report['training']['steps'],
            teacher_fits=len(folds), teacher_updates=teacher_updates,
            total_updates=model.report['training']['steps']+teacher_updates,
            total_parameter_updates=parameters*(model.report['training']['steps']+teacher_updates),
            matched_final_student='identical MolecularFieldOptions and final student update count',
            teacher_fit_seconds=sum(fold['training']['seconds'] for fold in folds),
            final_student_fit_seconds=model.report['training']['seconds'])
    elif arm == 'spectral_mean':
        cost.update(completed_steps=model.fit_report['completed_steps'],
            requested_steps=model.fit_report['requested_steps'],
            stored_atoms=model.fit_report['stored_atoms'],
            coefficient_matrix_elements=model.dictionary.output_width*len(model.gene_ids),
            learned_factor_elements=model.intercept.numel()+model.left_atoms.numel()
                +model.right_atoms.numel()+model.coefficients.numel(),
            solver='finite exact-SVD Frank-Wolfe; mean source objective')
    else:
        cost.update(historical_training=config['base_historical_cost'],
            historical_trainable_parameters=parameters, invocation_updates=0)
    return cost


def _execute_arm(arm, config, root, output, training, images, genes, base,
                 molecular_options, spectral_options, monitor):
    before = time.perf_counter()
    if arm.startswith('molecular_'):
        model = MolecularField.fit(training, options=molecular_options,
            teaching=arm == 'molecular_teaching', guard=monitor.guard)
    elif arm == 'spectral_mean':
        model = SourceRegretCountOperator.fit(training, options=spectral_options, guard=monitor.guard)
    elif arm == 'direct_mlp':
        model = base
    else:
        model = None
    fit_seconds = time.perf_counter()-before
    monitor.guard()
    if model is None:
        mean = training_constant(training, genes, molecular_options.mean_floor)
        model_path = output/'constant_model.npz'
        with model_path.open('xb') as stream:
            np.savez_compressed(stream, mean=mean.numpy(), gene_ids=np.asarray(genes),
                metadata_json=np.asarray(json.dumps(dict(fit_sections=FIT_SECTIONS,
                    fit_source_groups=sorted({image.source_group for image, _ in training}),
                    assay=ASSAY, support=SUPPORT, mean_floor=molecular_options.mean_floor))))
        model_hash = digest(model_path)
        with np.load(model_path, allow_pickle=False) as saved:
            restored_mean = torch.from_numpy(saved['mean'].copy())
            if not torch.equal(mean, restored_mean) or tuple(saved['gene_ids'].tolist()) != genes:
                raise ValueError('training constant artifact changed')
        fit_seconds = time.perf_counter()-before
        cost = dict(trainable_parameters=0, fitted_scalar_means=len(genes), teacher_fits=0,
            teacher_updates=0, invocation_updates=0, capacity_matched=False)
        restored = None
    else:
        cost = _model_cost(model, arm, config)
        model_path = output/(arm+'_model.npz')
        if arm == 'direct_mlp':
            with _relative(root, config['base_checkpoint']['path']).open('rb') as source:
                with model_path.open('xb') as destination:
                    shutil.copyfileobj(source, destination)
            model_hash = digest(model_path)
            if model_hash != config['base_checkpoint']['sha256']:
                raise ValueError('copied historical checkpoint changed')
            restored = load_model(model_path, expected_sha256=model_hash)
            restored.requires_grad_(False)
        else:
            model_hash = model.save(model_path)
            restored = type(model).load(model_path, expected_sha256=model_hash)
        monitor.guard()
    entries = []
    prediction_start = time.perf_counter()
    for section in EVAL_SECTIONS:
        monitor.guard()
        image = images[section]
        if model is None:
            eta = restored_mean.log().expand(len(image.support_ids), -1)
            prediction = Prediction(section, image.support_ids, genes, eta,
                torch.zeros((len(image.support_ids), 0), dtype=torch.float64),
                dict(training_only_constant=True, assay=ASSAY, support=SUPPORT))
        elif arm == 'direct_mlp':
            reference, prediction = model.predict(image), restored.predict(image)
            exact_prediction_agreement(reference, prediction)
            historical = next(item for item in config['base_predictions'] if item['case'] == section)
            compare_historical_prediction(prediction, _relative(root, historical['path']), historical['sha256'])
        else:
            reference, prediction = model.predict(image, genes), restored.predict(image, genes)
            exact_prediction_agreement(reference, prediction)
        path = output/(arm+'_'+section+'.npz')
        persist_prediction(prediction, path, model_id=model_hash,
            metadata=dict(arm=arm, assay=ASSAY, support=SUPPORT,
                source_group=image.source_group, inputs='H&E only; no evaluation RNA',
                save_reload_exact=True, prospective_config=config.get('prospective_config_identity')))
        entries.append(dict(arm=arm, case=section, path=path.name, sha256=digest(path),
            model_id=model_hash))
        monitor.guard()
    return entries, dict(fit_seconds=fit_seconds,
        prediction_seconds=time.perf_counter()-prediction_start,
        model_sha256=model_hash, model_path=model_path.name, cost=cost,
        model_report=(model.report if arm.startswith('molecular_') else
            model.fit_report if arm == 'spectral_mean' else None))


def _run(config, root, output, molecular_options, spectral_options, monitor):
    record = dict(schema='virtualst.molecular_development_attempt.v1', status='STARTED',
        config=config, training=[], predictions=[], held_truth_opened=False,
        interpretation='One adaptive development split; no independent confirmation or population significance')
    write_json(output/'started.json', record)
    try:
        monitor.guard()
        inventory, panel, genes, fit_groups, eval_groups = verify_frozen_inputs(config, root)
        write_json(output/'panel_before_counts.json', dict(gene_ids=genes,
            anchor_genes=panel['anchor_genes'], fit_sections=FIT_SECTIONS, eval_sections=EVAL_SECTIONS,
            fit_source_groups=fit_groups, eval_source_groups=eval_groups,
            inherited_panel_sha256=config['parent_panel']['sha256'], held_truth_opened=False))
        images = {}
        for section in (*FIT_SECTIONS, *EVAL_SECTIONS):
            images[section] = bind_feature_producer(load_cached_image(
                inventory[section], root, assay=ASSAY, support=SUPPORT), config['feature_producer'])
            monitor.guard()
        write_json(output/'image_intake.json', [dict(section=section,
            source_group=images[section].source_group, nodes=len(images[section].support_ids),
            edges=len(images[section].edges), feature_width=images[section].features.shape[1],
            ancestry=json.loads(images[section].feature_source)) for section in (*FIT_SECTIONS, *EVAL_SECTIONS)])
        base = load_model(_relative(root, config['base_checkpoint']['path']),
            expected_sha256=config['base_checkpoint']['sha256'])
        if (base.family != 'direct_mlp' or base.gene_ids != genes
                or base.anchor_genes != tuple(panel['anchor_genes'])
                or set(base.scaler.fit_groups) != set(fit_groups)
                or not set(base.prior_fit_groups) <= set(fit_groups)
                or base.assay != ASSAY or base.support != SUPPORT):
            raise ValueError('historical MLP panel/native/source ancestry differs')
        base.requires_grad_(False)
        training = []
        for section in FIT_SECTIONS:
            training.append((images[section], _counts(inventory[section], images[section], genes, root)))
            monitor.guard()
        entries = record['predictions']
        for arm in ARMS:
            attempt = dict(arm=arm, status='STARTED', planned_prediction_fields=len(EVAL_SECTIONS),
                planned_student_updates=molecular_options.student_steps if arm.startswith('molecular_') else 0,
                planned_teacher_fits=4 if arm == 'molecular_teaching' else 0,
                planned_teacher_updates=4*molecular_options.teacher_steps if arm == 'molecular_teaching' else 0)
            record['training'].append(attempt)
            arm_start = time.perf_counter()
            try:
                monitor.begin_arm(arm)
                fields, details = _execute_arm(arm, config, root, output, training, images, genes, base,
                    molecular_options, spectral_options, monitor)
                entries.extend(fields)
                attempt.update(details, status='COMPLETE', persisted_prediction_fields=len(fields))
            except GlobalBudgetExceeded as exc:
                attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc),
                    traceback=traceback.format_exc(), persisted_prediction_fields=0,
                    failure_policy='invocation aborted; held truth remains closed',
                    partial_artifacts=[dict(path=path.name, sha256=digest(path))
                        for path in sorted(output.glob(arm+'_*.npz'))])
                attempt['elapsed_seconds'] = time.perf_counter()-arm_start
                write_json(output/(arm+'_attempt.json'), attempt)
                raise
            except Exception as exc:
                attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc),
                    traceback=traceback.format_exc(), persisted_prediction_fields=0,
                    partial_artifacts=[dict(path=path.name, sha256=digest(path))
                        for path in sorted(output.glob(arm+'_*.npz'))],
                    failure_policy='no retry, substitution or outcome-dependent reconfiguration')
            finally:
                attempt['elapsed_seconds'] = time.perf_counter()-arm_start
                monitor.end_arm()
            write_json(output/(arm+'_attempt.json'), attempt)
            monitor.guard()
        record['predictions'] = entries
        barrier = prediction_barrier(entries, record['training'], output)
        write_json(output/'prediction_barrier.json', dict(
            status='ALL_PLANNED_ARMS_COMPLETE_OR_EXPLICITLY_FAILED', held_truth_opened=False,
            entries=entries, attempts=record['training'], **barrier))
        monitor.guard()
        # This is the sole gate into held numeric observation intake.
        record['held_truth_opened'] = True
        evaluation = {}
        for section in EVAL_SECTIONS:
            evaluation[section] = _counts(inventory[section], images[section], genes, root)
            monitor.guard()
        metrics = []
        for item in entries:
            monitor.guard()
            path = output/item['path']
            if digest(path) != item['sha256']:
                raise ValueError('prediction bytes changed after barrier')
            with np.load(path, allow_pickle=False) as stored:
                metadata = json.loads(str(stored['metadata_json']))
                if (tuple(stored['support_ids'].tolist()) != images[item['case']].support_ids
                        or tuple(stored['gene_ids'].tolist()) != genes
                        or metadata['model_id'] != item['model_id'] or metadata['case_id'] != item['case']):
                    raise ValueError('persisted native prediction identity differs')
                mean = torch.from_numpy(stored['mean'].copy())
            metrics.append(dict(arm=item['arm'], **count_metrics(mean,
                evaluation[item['case']], images[item['case']])))
        record.update(status='COMPLETE_WITH_FAILED_ARMS' if barrier['failed_arms'] else 'COMPLETE',
            metrics=metrics, source_group_means=source_equal_aggregate(metrics),
            barrier=barrier, resources=monitor.report(),
            failed_arms={attempt['arm']:attempt['error'] for attempt in record['training']
                if attempt['status'] == 'FAILED'})
        monitor.guard()
        write_json(output/'result.json', record)
        monitor.guard()
        print(json.dumps(dict(status=record['status'], source_group_means=record['source_group_means'],
            resources=monitor.report(), output=str(output)), allow_nan=False), flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED', error=type(exc).__name__+': '+str(exc),
            traceback=traceback.format_exc(), resources=monitor.report())
        # Preserve the first terminal receipt if a final-output budget check fails.
        failure_path = output/('failure_after_result.json' if (output/'result.json').exists() else 'result.json')
        write_json(failure_path, record)
        raise


def run(config, *, root=ROOT, output=None, config_path=None):
    root = Path(root).resolve()
    molecular, spectral, target = validate_config(config, root=root, output=output)
    config = json.loads(json.dumps(config, allow_nan=False))
    if config_path is not None:
        path = _relative(root, config_path)
        if json.loads(path.read_text(encoding='utf-8')) != config:
            raise ValueError('config file differs from supplied prospective configuration')
        config['prospective_config_identity'] = dict(path=path.relative_to(root).as_posix(),
            bytes=path.stat().st_size, sha256=digest(path))
    target.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    # Torch controls its own BLAS pools; clamp other installed pools when available.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limits = nullcontext()
    else:
        limits = threadpool_limits(limits=1)
    with limits:
        monitor = ResourceMonitor(config, target)
        return _run(config, root, target, molecular, spectral, monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='frozen repository-relative JSON')
    parser.add_argument('--output', required=True, help='same exclusive ignored work path as frozen JSON')
    args = parser.parse_args()
    path = _relative(ROOT, args.config)
    run(json.loads(path.read_text(encoding='utf-8')), output=args.output, config_path=args.config)


if __name__ == '__main__':
    main()
