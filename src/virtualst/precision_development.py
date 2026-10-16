"""One fixed native/diagonal/full covariance mean-learning comparison."""
import argparse
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from .cohort import freeze_panel, load_cached_image
from .data import persist_prediction
from .development import ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, _counts, count_metrics, digest, write_json
from .feature_identity import bind_feature_producer
from .model import Prediction
from .molecular_development import (ResourceMonitor, _relative, verify_pins, validate_roles,
    exact_prediction_agreement, compare_historical_prediction, source_equal_aggregate,
    training_constant, REQUIRED_SOURCE_PATHS as MOLECULAR_SOURCE_PATHS,
    FIT_SECTIONS, EVAL_SECTIONS)
from .molecular_field import MolecularField, MolecularFieldOptions
from .precision_learning import PrecisionField, prepare_crossfit_geometry


ARMS = ('native_mean', 'diagonal_covariance', 'full_covariance', 'molecular_raw', 'constant')
SCHEMA = 'virtualst.precision_development_config.v1'
WORK_AREA = Path('work/precision_development_20261016')
REQUIRED_SOURCE_PATHS = (*MOLECULAR_SOURCE_PATHS, 'src/virtualst/tree_precision.py',
    'src/virtualst/precision_learning.py', 'src/virtualst/precision_development.py')
FIXED_OPTIONS = MolecularFieldOptions(student_steps=80)
GEOMETRY_OPTIONS = dict(diagonal_floor=1.0, innovation_ridge=0.0)
RESOURCE_LIMITS = dict(arm_seconds=300, total_seconds=1200, rss_bytes=3*1024**3,
    output_bytes=512*1024**2)


def verify_source_closure(pins):
    if not set(REQUIRED_SOURCE_PATHS) <= {Path(pin['path']).as_posix() for pin in pins}:
        raise ValueError('complete precision execution dependency pins required')


def validate_config(config, *, root=ROOT, output=None):
    if (config.get('schema') != SCHEMA or config.get('date') != '2026-10-16'
            or config.get('status') != 'FROZEN_BEFORE_REAL_INTAKE'
            or config.get('seed') != 20261016 or tuple(config.get('arms', ())) != ARMS
            or tuple(config.get('fit_sections', ())) != FIT_SECTIONS
            or tuple(config.get('eval_sections', ())) != EVAL_SECTIONS or config.get('genes') != 128):
        raise ValueError('fixed prospective precision arm/role/panel schedule required')
    options = MolecularFieldOptions(**config['molecular_options'])
    options.validate()
    if asdict(options) != asdict(FIXED_OPTIONS) or config['geometry_options'] != GEOMETRY_OPTIONS:
        raise ValueError('fixed same-capacity mean learner and declared working covariance required')
    if any(type(config.get(key)) not in (int, float) or config[key] != value
           for key, value in RESOURCE_LIMITS.items()):
        raise ValueError('fixed finite invocation/arm/RSS/output budgets required')
    if not isinstance(config.get('feature_producer'), dict) or not config['feature_producer']:
        raise ValueError('frozen H&E producer required')
    if tuple(item['case'] for item in config['base_predictions']) != EVAL_SECTIONS:
        raise ValueError('four ordered frozen molecular raw fields required')
    cost = config['base_historical_cost']
    if (cost['steps'] != 80 or cost['fit_seconds'] != 21.275270600001022
            or cost['trainable_parameters'] != 60830):
        raise ValueError('declared historical molecular raw fitting cost differs')
    target = _relative(root, config['output'])
    area = (Path(root)/WORK_AREA).resolve()
    if target == area or not target.is_relative_to(area):
        raise ValueError('exclusive precision output must stay below the ignored work area')
    if output is not None and _relative(root, output) != target:
        raise ValueError('CLI output differs from frozen config')
    return options, target


def verify_frozen_inputs(config, root):
    pins = list(config['code_pins'])+list(config.get('test_pins', ()))
    pins += [config[name] for name in ('contract', 'parent_panel', 'base_checkpoint')]
    pins += list(config['base_predictions'])+[config['base_historical_cost']['source']]
    for name in ('protocol', 'cohort_manifest', 'constructed_check_evidence'):
        if name in config: pins.append(config[name])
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
    cost = config['base_historical_cost']
    if (history['arm'] != 'molecular_raw' or history['status'] != 'COMPLETE'
            or history['model_sha256'] != config['base_checkpoint']['sha256']
            or history['fit_seconds'] != cost['fit_seconds']
            or history['cost']['student_updates'] != cost['steps']
            or history['cost']['trainable_parameters'] != cost['trainable_parameters']):
        raise ValueError('frozen molecular raw cost/checkpoint receipt differs')
    return inventory, panel, genes, fit_groups, eval_groups


def _flatten_geometry(geometry):
    """Flatten tensor caches and static structure; count targets are absent."""
    arrays, descriptors = {}, []
    def flatten(value, path):
        if isinstance(value, torch.Tensor):
            if value.requires_grad or value.device.type != 'cpu':
                raise ValueError('geometry cache tensors must be detached CPU snapshots')
            name = 'tensor_'+str(len(arrays)).zfill(5)
            array = value.detach().contiguous().numpy().copy()
            arrays[name] = array
            descriptors.append(dict(name=name, path=path, shape=list(array.shape),
                dtype=str(array.dtype), bytes=array.nbytes, sha256=sha256(array.tobytes()).hexdigest()))
            return dict(kind='tensor', name=name)
        if is_dataclass(value):
            return dict(kind='dataclass', type=type(value).__name__, fields={
                field.name:flatten(getattr(value, field.name), path+'.'+field.name) for field in fields(value)})
        if isinstance(value, Mapping):
            return dict(kind='mapping', entries={key:flatten(value[key], path+'.'+str(key)) for key in sorted(value)})
        if isinstance(value, (tuple, list)):
            return dict(kind='tuple' if isinstance(value, tuple) else 'list',
                items=[flatten(item, path+'.'+str(index)) for index, item in enumerate(value)])
        return dict(kind='scalar', value=value)
    structure = flatten(geometry, 'geometry')
    return arrays, dict(schema='virtualst.precision_geometry_snapshot.v1',
        geometry_sha256=geometry.sha256, structure=structure, arrays=descriptors,
        contents='H-only nuisance moments, factors, topology, masks and ancestry; no count target values',
        loader_claim='verified numeric snapshot only; complete object reconstruction is not implemented')


def verify_geometry_snapshot(geometry, npz_path, *, expected_sha256, metadata):
    """Verify saved bits against the live fixed cache without reconstructing it."""
    if digest(npz_path) != expected_sha256:
        raise ValueError('geometry snapshot file identity differs')
    expected, description = _flatten_geometry(geometry)
    if description != metadata:
        raise ValueError('geometry snapshot structure/ancestry differs')
    with np.load(npz_path, allow_pickle=False) as saved:
        if set(saved.files) != set(expected):
            raise ValueError('geometry snapshot array names differ')
        for name, value in expected.items():
            actual = saved[name]
            if (actual.shape != value.shape or actual.dtype != value.dtype
                    or actual.tobytes() != value.tobytes()):
                raise ValueError('geometry numeric snapshot differs exactly: '+name)
    return dict(status='EXACT_NUMERIC_SNAPSHOT_VERIFIED', arrays=len(expected),
        uncompressed_tensor_bytes=sum(value.nbytes for value in expected.values()),
        geometry_sha256=geometry.sha256)


def save_geometry_snapshot(geometry, output):
    output = Path(output)
    arrays, metadata = _flatten_geometry(geometry)
    path = output/'shared_geometry.npz'
    with path.open('xb') as stream: np.savez_compressed(stream, **arrays)
    identity = digest(path)
    verified = verify_geometry_snapshot(geometry, path, expected_sha256=identity, metadata=metadata)
    write_json(output/'shared_geometry_structure.json', metadata)
    return dict(path=path.name, bytes=path.stat().st_size, sha256=identity,
        structure_path='shared_geometry_structure.json',
        structure_sha256=digest(output/'shared_geometry_structure.json'), verification=verified)


def prediction_barrier(entries, attempts, output):
    if tuple(attempt['arm'] for attempt in attempts) != ARMS:
        raise ValueError('all five planned precision arm receipts required')
    complete = set()
    for attempt in attempts:
        if attempt['status'] == 'COMPLETE': complete.add(attempt['arm'])
        elif attempt['status'] != 'FAILED' or not attempt.get('error'):
            raise ValueError('every arm must complete or explicitly fail before held truth')
    expected = {(arm, section) for arm in complete for section in EVAL_SECTIONS}
    if {(item['arm'], item['case']) for item in entries} != expected or len(entries) != len(expected):
        raise ValueError('complete persisted precision fields absent before held truth')
    for item in entries:
        path = _relative(output, item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('persisted precision field identity differs')
    return dict(planned_fields=20, complete_fields=len(entries),
        failed_arms=[attempt['arm'] for attempt in attempts if attempt['status'] == 'FAILED'])


def _execute_arm(arm, config, root, output, training, images, genes, base, options, geometry, monitor):
    start = time.perf_counter()
    if arm in ARMS[:3]:
        risk = dict(native_mean='native', diagonal_covariance='diagonal', full_covariance='full')[arm]
        if risk != 'native' and geometry is None:
            raise ValueError('shared covariance stage failed; no alternative geometry or retry')
        model = PrecisionField.fit(training, options=options, risk=risk,
            geometry=geometry if risk != 'native' else None, guard=monitor.guard)
        if model.report['cost']['new_teacher_fits'] != 0:
            raise ValueError('student unexpectedly refitted shared nuisance teachers')
    elif arm == 'molecular_raw':
        model = base
    else:
        model = None
    fit_seconds = time.perf_counter()-start
    monitor.guard()
    path = output/(arm+'_model.npz')
    if model is None:
        mean = training_constant(training, genes, options.mean_floor)
        with path.open('xb') as stream:
            np.savez_compressed(stream, mean=mean.numpy(), gene_ids=np.asarray(genes),
                fit_sections=np.asarray(FIT_SECTIONS), mean_floor=np.asarray(options.mean_floor))
        identity = digest(path)
        with np.load(path, allow_pickle=False) as saved:
            restored_mean = torch.from_numpy(saved['mean'].copy())
            if not torch.equal(mean, restored_mean) or tuple(saved['gene_ids'].tolist()) != genes:
                raise ValueError('constant snapshot differs exactly')
        cost = dict(student_updates=0, teacher_fits=0, teacher_updates=0, trainable_parameters=0,
            fitted_scalar_means=len(genes), capacity_matched=False)
        fit_seconds = time.perf_counter()-start
        restored = None
    elif arm == 'molecular_raw':
        with _relative(root, config['base_checkpoint']['path']).open('rb') as source:
            with path.open('xb') as destination: shutil.copyfileobj(source, destination)
        identity = digest(path)
        if identity != config['base_checkpoint']['sha256']:
            raise ValueError('frozen molecular checkpoint copy changed')
        restored = MolecularField.load(path, expected_sha256=identity)
        cost = dict(invocation_student_updates=0, invocation_teacher_fits=0,
            historical_training=config['base_historical_cost'], capacity_matched=False)
    else:
        identity = model.save(path)
        restored = PrecisionField.load(path, expected_sha256=identity)
        cost = dict(model.report['cost'], shared_geometry_allocation=(
            'four teacher fits charged once in geometry stage; zero new nuisance fits in this arm'
            if arm != 'native_mean' else 'native mean consumes no nuisance geometry'))
    entries = []
    prediction_start = time.perf_counter()
    for section in EVAL_SECTIONS:
        monitor.guard()
        image = images[section]
        if model is None:
            prediction = Prediction(section, image.support_ids, genes,
                restored_mean.log().expand(len(image.support_ids), -1),
                torch.zeros((len(image.support_ids), 0), dtype=torch.float64),
                dict(training_only_constant=True, assay=ASSAY, support=SUPPORT))
        else:
            reference, prediction = model.predict(image, genes), restored.predict(image, genes)
            exact_prediction_agreement(reference, prediction)
            if arm == 'molecular_raw':
                historical = next(item for item in config['base_predictions'] if item['case'] == section)
                compare_historical_prediction(prediction, _relative(root, historical['path']), historical['sha256'])
        target = output/(arm+'_'+section+'.npz')
        persist_prediction(prediction, target, model_id=identity, metadata=dict(arm=arm,
            assay=ASSAY, support=SUPPORT, source_group=image.source_group,
            inputs='H&E only; no evaluation RNA', save_reload_exact=True,
            prospective_config=config.get('prospective_config_identity')))
        entries.append(dict(arm=arm, case=section, path=target.name, sha256=digest(target), model_id=identity))
        monitor.guard()
    return entries, dict(fit_seconds=fit_seconds, prediction_seconds=time.perf_counter()-prediction_start,
        model_path=path.name, model_sha256=identity, cost=cost,
        model_report=model.report if model is not None else None)


def _failure(attempt, exc, output, prefix):
    attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
        partial_artifacts=[dict(path=path.name, sha256=digest(path)) for path in sorted(output.glob(prefix+'*.npz'))],
        failure_policy='no retry, substitute geometry, checkpoint selection or outcome-dependent reconfiguration')


def _run(config, root, output, options, monitor):
    record = dict(schema='virtualst.precision_development_attempt.v1', status='STARTED', config=config,
        geometry_stage=dict(status='NOT_STARTED'), training=[], predictions=[], held_truth_opened=False,
        interpretation='One adaptive development split; no independent confirmation or population significance')
    write_json(output/'started.json', record)
    try:
        monitor.guard()
        inventory, panel, genes, fit_groups, eval_groups = verify_frozen_inputs(config, root)
        write_json(output/'panel_before_counts.json', dict(gene_ids=genes, fit_sections=FIT_SECTIONS,
            eval_sections=EVAL_SECTIONS, fit_source_groups=fit_groups, eval_source_groups=eval_groups,
            inherited_panel_sha256=config['parent_panel']['sha256'], held_truth_opened=False))
        images = {}
        for section in (*FIT_SECTIONS, *EVAL_SECTIONS):
            images[section] = bind_feature_producer(load_cached_image(inventory[section], root,
                assay=ASSAY, support=SUPPORT), config['feature_producer'])
            monitor.guard()
        write_json(output/'image_intake.json', [dict(section=section,
            source_group=images[section].source_group, nodes=len(images[section].support_ids),
            feature_width=images[section].features.shape[1], edges=len(images[section].edges),
            ancestry=json.loads(images[section].feature_source)) for section in (*FIT_SECTIONS, *EVAL_SECTIONS)])
        base = MolecularField.load(_relative(root, config['base_checkpoint']['path']),
            expected_sha256=config['base_checkpoint']['sha256'])
        if (base.gene_ids != genes or set(base.fit_groups) != set(fit_groups)
                or base.assay != ASSAY or base.support != SUPPORT or base.report['teaching']
                or asdict(base.options) != asdict(options)
                or sum(parameter.numel() for parameter in base.parameters()) != 60830):
            raise ValueError('frozen molecular raw model native/panel/source/capacity ancestry differs')
        base.requires_grad_(False)
        training = []
        for section in FIT_SECTIONS:
            training.append((images[section], _counts(inventory[section], images[section], genes, root)))
            monitor.guard()
        geometry = None
        stage = record['geometry_stage']
        stage.update(status='STARTED', planned_teacher_fits=4, planned_teacher_updates=160,
            working_covariance='Poisson shot-noise max(pilot mean,1) plus latent covariance; changed below mean1',
            geometry_options=config['geometry_options'])
        stage_start = time.perf_counter()
        try:
            monitor.begin_arm('geometry')
            geometry = prepare_crossfit_geometry(training, options=options,
                guard=monitor.guard, **config['geometry_options'])
            geometry.validate(training, options)
            if geometry.cost['teacher_fits'] != 4 or geometry.cost['teacher_updates'] != 160:
                raise ValueError('declared shared four-teacher schedule differs')
            snapshot = save_geometry_snapshot(geometry, output)
            monitor.guard()
            stage.update(status='COMPLETE', geometry_sha256=geometry.sha256, snapshot=snapshot,
                cost=geometry.cost, teacher_folds=list(geometry.teacher_folds),
                allocation='charged once for this invocation; full and diagonal students share the same fixed object')
        except GlobalBudgetExceeded as exc:
            _failure(stage, exc, output, 'shared_geometry')
            raise
        except Exception as exc:
            _failure(stage, exc, output, 'shared_geometry')
            geometry = None
        finally:
            stage['elapsed_seconds'] = time.perf_counter()-stage_start
            monitor.end_arm()
            write_json(output/'geometry_attempt.json', stage)
        monitor.guard()
        for arm in ARMS:
            attempt = dict(arm=arm, status='STARTED', planned_prediction_fields=4,
                planned_student_updates=80 if arm in ARMS[:3] else 0, planned_new_teacher_fits=0)
            record['training'].append(attempt)
            arm_start = time.perf_counter()
            try:
                monitor.begin_arm(arm)
                entries, detail = _execute_arm(arm, config, root, output, training, images,
                    genes, base, options, geometry, monitor)
                record['predictions'].extend(entries)
                attempt.update(detail, status='COMPLETE', persisted_prediction_fields=len(entries))
            except GlobalBudgetExceeded as exc:
                _failure(attempt, exc, output, arm+'_')
                attempt['elapsed_seconds'] = time.perf_counter()-arm_start
                write_json(output/(arm+'_attempt.json'), attempt)
                raise
            except Exception as exc:
                _failure(attempt, exc, output, arm+'_')
                attempt['persisted_prediction_fields'] = 0
            finally:
                attempt['elapsed_seconds'] = time.perf_counter()-arm_start
                monitor.end_arm()
            write_json(output/(arm+'_attempt.json'), attempt)
            monitor.guard()
        barrier = prediction_barrier(record['predictions'], record['training'], output)
        write_json(output/'prediction_barrier.json', dict(status='ALL_PLANNED_ARMS_COMPLETE_OR_EXPLICITLY_FAILED',
            held_truth_opened=False, entries=record['predictions'], attempts=record['training'],
            geometry_stage=stage, **barrier))
        monitor.guard()
        record['held_truth_opened'] = True
        evaluation = {}
        for section in EVAL_SECTIONS:
            evaluation[section] = _counts(inventory[section], images[section], genes, root)
            monitor.guard()
        metrics = []
        for entry in record['predictions']:
            monitor.guard()
            path = output/entry['path']
            if digest(path) != entry['sha256']:
                raise ValueError('persisted field changed after prediction barrier')
            with np.load(path, allow_pickle=False) as saved:
                metadata = json.loads(str(saved['metadata_json']))
                if (tuple(saved['support_ids'].tolist()) != images[entry['case']].support_ids
                        or tuple(saved['gene_ids'].tolist()) != genes
                        or metadata['case_id'] != entry['case'] or metadata['model_id'] != entry['model_id']):
                    raise ValueError('persisted prediction native/case/model ordering differs')
                mean = torch.from_numpy(saved['mean'].copy())
            metrics.append(dict(arm=entry['arm'], **count_metrics(mean,
                evaluation[entry['case']], images[entry['case']])))
        record.update(status='COMPLETE_WITH_FAILED_ARMS' if barrier['failed_arms'] else 'COMPLETE',
            metrics=metrics, source_group_means=source_equal_aggregate(metrics), barrier=barrier,
            failed_arms={attempt['arm']:attempt['error'] for attempt in record['training'] if attempt['status'] == 'FAILED'},
            cost_accounting=dict(shared_teacher_fits_charged=stage['cost']['teacher_fits']
                if stage['status'] == 'COMPLETE' else None,
                shared_teacher_updates_charged=stage['cost']['teacher_updates']
                if stage['status'] == 'COMPLETE' else None,
                per_arm_new_teacher_fits={arm:0 for arm in ARMS},
                shared_cost_allocation='geometry charged once; repeated nuisance ancestry in full/diagonal reports is not added twice',
                failed_geometry_cost='incomplete teacher work remains in the failed stage receipt; no completed cost is inferred'),
            resources=monitor.report())
        monitor.guard()
        write_json(output/'result.json', record)
        monitor.guard()
        print(json.dumps(dict(status=record['status'], source_group_means=record['source_group_means'],
            resources=monitor.report(), output=str(output)), allow_nan=False), flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED', error=type(exc).__name__+': '+str(exc),
            traceback=traceback.format_exc(), resources=monitor.report())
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
