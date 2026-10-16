"""One cached native-support fine/coarse staged projective discriminator.

Computational graph-tree unions supply coarse labels; they establish no physical
resolution or new fine truth. One common fine checkpoint precedes four branches.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
import traceback

import torch

from .allocation_development import (REQUIRED_SOURCE_PATHS as ALLOCATION_SOURCE_PATHS,
    read_mean_field, _copy, verify_frozen_inputs as verify_common_inputs)
from .cohort import load_cached_image
from .data import persist_prediction
from .development import ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, _counts, count_metrics, digest, write_json
from .feature_identity import bind_feature_producer
from .molecular_development import (ResourceMonitor, _relative, verify_pins,
    exact_prediction_agreement, source_equal_aggregate, FIT_SECTIONS, EVAL_SECTIONS)
from .molecular_field import image_region_tree
from .projective_field import (CanonicalTree, ProjectiveImageCase, FrontierCountObservation,
    ProjectiveFieldOptions)
from .projective_staged import StagedProjectiveField, initialize_fine, fork_stage, embed_shared


ARMS = ('isolated_fine_only', 'isolated_plus_coarse', 'shared_fine_only',
        'shared_plus_coarse', 'frozen_best')
FINE_SECTIONS, COARSE_SECTIONS = ('A1', 'B1'), ('C1', 'D1')
SCHEMA = 'virtualst.projective_development_config.v1'
WORK_AREA = Path('work/projective_development_20261016')
REQUIRED_SOURCE_PATHS = (*ALLOCATION_SOURCE_PATHS, 'src/virtualst/projective_field.py',
    'src/virtualst/projective_staged.py', 'src/virtualst/projective_development.py')
FIXED_OPTIONS = ProjectiveFieldOptions(weight_decay=0.)
RESOURCE_LIMITS = dict(arm_seconds=300, total_seconds=1200, rss_bytes=3*1024**3,
    output_bytes=512*1024**2)
BAND_POLICY = 'ceil(log2(max historical H-only native support count)); at least one'
GEOMETRY_SOURCE = 'deterministic image_region_tree balanced native graph-BFS; computational hierarchy only'


def band_definitions(count):
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError('one to sixteen fixed computational depth bands required')
    return tuple('computational native graph-tree split depth '+str(index)+'; no physical scale'
                 for index in range(count))


def verify_source_closure(pins):
    paths = [Path(pin['path']).as_posix() for pin in pins]
    if len(paths) != len(set(paths)) or not set(REQUIRED_SOURCE_PATHS) <= set(paths):
        raise ValueError('unique complete projective execution dependency pins required')


def validate_config(config, *, root=ROOT, output=None):
    if (config.get('schema') != SCHEMA or config.get('date') != '2026-10-16'
            or config.get('status') != 'FROZEN_BEFORE_REAL_INTAKE' or config.get('seed') != 20261016
            or tuple(config.get('arms', ())) != ARMS or tuple(config.get('fit_sections', ())) != FIT_SECTIONS
            or tuple(config.get('fine_sections', ())) != FINE_SECTIONS
            or tuple(config.get('coarse_sections', ())) != COARSE_SECTIONS
            or tuple(config.get('eval_sections', ())) != EVAL_SECTIONS or config.get('genes') != 128
            or config.get('fine_steps') != 20 or config.get('second_steps') != 20):
        raise ValueError('fixed cached projective roles/arms/common20 plus four20 schedule required')
    options = ProjectiveFieldOptions(**config['projective_options']); options.validate()
    if asdict(options) != asdict(FIXED_OPTIONS) or options.steps != 40 or options.weight_decay != 0.:
        raise ValueError('fixed isolated initialization and zero-decay 40-step ancestry options required')
    geometry = config['geometry_options']
    if (geometry.get('coarse_cut_depth') != 2 or geometry.get('band_policy') != BAND_POLICY
            or set(geometry) != {'coarse_cut_depth', 'band_count', 'band_policy'}):
        raise ValueError('fixed computational depth-two cut and H-only band policy required')
    band_definitions(geometry['band_count'])
    if any(type(config.get(key)) not in (int, float) or config[key] != value
           for key, value in RESOURCE_LIMITS.items()):
        raise ValueError('fixed finite projective invocation/arm/RSS/output budgets required')
    if not isinstance(config.get('feature_producer'), dict) or not config['feature_producer']:
        raise ValueError('frozen H-only feature producer required')
    if tuple(item['case'] for item in config['base_predictions']) != EVAL_SECTIONS:
        raise ValueError('four ordered frozen tree-allocation fields required')
    selection = config['frozen_best_selection']
    if (selection.get('arm') != 'tree_allocation' or selection.get('adaptive_choice') is not True
            or not isinstance(selection.get('selection_basis'), str) or not selection['selection_basis']):
        raise ValueError('historical all-four-fine tree reference adaptive selection must be explicit')
    cost = config['base_historical_cost']
    if (cost['steps'] != 80 or cost['trainable_parameters'] != 118456
            or type(cost['fit_seconds']) not in (int, float)
            or not math.isfinite(cost['fit_seconds']) or cost['fit_seconds'] <= 0):
        raise ValueError('frozen tree historical update/capacity/time metadata differs')
    target = _relative(root, config['output'])
    if target != (Path(root)/WORK_AREA/'run01').resolve():
        raise ValueError('one exclusive cached projective run01 required')
    if output is not None and _relative(root, output) != target:
        raise ValueError('CLI output differs from frozen projective config')
    return options, target


def verify_frozen_inputs(config, root):
    inventory, panel, genes, fit_groups, eval_groups = verify_common_inputs(config, root)
    verify_source_closure(config['code_pins'])
    verify_pins(root, [config['image_intake_metadata']])
    metadata = json.loads(_relative(root, config['image_intake_metadata']['path']).read_text(encoding='utf-8'))
    expected = (*FIT_SECTIONS, *EVAL_SECTIONS)
    if (tuple(row['section'] for row in metadata) != expected
            or any(type(row['nodes']) is not int or row['nodes'] < 1 for row in metadata)
            or any(row['feature_width'] != config['feature_producer']['feature_width'] for row in metadata)):
        raise ValueError('exact ordered historical H-only native node/feature metadata required')
    count = max(1, math.ceil(math.log2(max(row['nodes'] for row in metadata))))
    if count != config['geometry_options']['band_count']:
        raise ValueError('band count must equal the prospectively declared H-only maximum rule')
    return inventory, panel, genes, fit_groups, eval_groups, metadata


def canonical_case(image, definitions):
    tree = image_region_tree(image)
    leaves = set(tree.leaf_nodes.tolist())
    depths = [0]*len(tree.parent)
    for node in range(1, len(depths)):
        depths[node] = depths[int(tree.parent[node])]+1
    bands = tuple(-1 if node in leaves else depth for node, depth in enumerate(depths))
    if any(band >= len(definitions) for band in bands):
        raise ValueError('inference tree exceeds frozen computational band contract')
    canonical = CanonicalTree(tree.parent.clone(), tree.leaf_nodes.clone(),
        tuple(image.case_id+':computational_node:'+str(node) for node in range(len(tree.parent))),
        image.support_ids, bands, definitions, GEOMETRY_SOURCE)
    case = ProjectiveImageCase(image, canonical); case.validate()
    return case


def depth_cut(case, depth=2):
    layout = case.validate()
    frontier = []
    def descend(node, level):
        children = (layout.topology.parent == node).nonzero().flatten().tolist()
        if level == depth or not children: frontier.append(node)
        else:
            for child in children: descend(child, level+1)
    descend(0, 0)
    return tuple(frontier)


def frontier_from_native(case, observation, *, coarse=False):
    """Exact declared unions; a gene is observed only if every descendant is."""
    observation.validate(case.image)
    rows = depth_cut(case) if coarse else tuple(case.tree.leaf_nodes.tolist())
    descendants = {node:[] for node in rows}
    for native_row, leaf in enumerate(case.tree.leaf_nodes.tolist()):
        node = leaf
        while node >= 0:
            if node in descendants: descendants[node].append(native_row)
            node = int(case.tree.parent[node])
    if sorted(index for selected in descendants.values() for index in selected) != list(range(len(case.image.support_ids))):
        raise ValueError('computational frontier must cover each native support exactly once')
    mask = torch.stack([observation.observed[descendants[node]].all(0) for node in rows])
    counts = torch.full(mask.shape, float('nan'), dtype=torch.float64)
    for index, node in enumerate(rows):
        selected = mask[index]
        # Exclude unknown gene columns before arithmetic, never fill them by zero.
        counts[index, selected] = observation.counts[descendants[node]][:, selected].sum(0)
    return FrontierCountObservation(case.image.case_id, case.image.source_group, case.tree.identity(),
        tuple(case.tree.node_ids[node] for node in rows), observation.gene_ids, counts, mask,
        observation.assay, observation.support,
        observation.source+('; exact computational depth2 descendant unions, complete-gene masks'
                            if coarse else '; original native leaf frontier'))


def prediction_barrier(entries, attempts, output):
    if tuple(attempt['arm'] for attempt in attempts) != ARMS:
        raise ValueError('all five planned projective arm receipts required')
    complete = set()
    for attempt in attempts:
        if attempt['status'] == 'COMPLETE': complete.add(attempt['arm'])
        elif attempt['status'] != 'FAILED' or not attempt.get('error'):
            raise ValueError('every projective arm must complete or explicitly fail before held truth')
    expected = {(arm, case) for arm in complete for case in EVAL_SECTIONS}
    if {(item['arm'], item['case']) for item in entries} != expected or len(entries) != len(expected):
        raise ValueError('complete persisted projective fields absent before held truth')
    for item in entries:
        path = _relative(output, item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('persisted projective field identity differs')
    return dict(planned_fields=20, complete_fields=len(entries),
        failed_arms=[attempt['arm'] for attempt in attempts if attempt['status'] == 'FAILED'])


def _h_only_checks(base, model, cases, *, protect=False, guard=None):
    checks = []
    for section, case in cases.items():
        if guard is not None: guard()
        before, after = base.infer(case), model.infer(case)
        parent_bands = torch.tensor(case.tree.node_band, dtype=torch.long)[case.tree.parent[1:]]
        deeper = parent_bands >= 2
        same = torch.equal(before.log_child_probability[deeper], after.log_child_probability[deeper])
        if protect and not same:
            raise ValueError('isolated coarse branch changed a protected deeper H-only conditional')
        predicted = model.predict(case, model.gene_ids).mean
        relative = float(((predicted.sum(0)-after.log_total.exp()).abs()/after.log_total.exp()).max())
        if not math.isfinite(relative) or relative > 1e-12:
            raise FloatingPointError('native fine means do not conserve H-only total within tolerance')
        checks.append(dict(case=section, tree_id=case.tree.identity(), protected_deeper_edges=int(deeper.sum()),
            deeper_conditionals_bitwise_equal=same, fine_total_relative_error=relative,
            inputs='H-only; no evaluation RNA'))
    return checks


def _failure(attempt, exc, output, prefix):
    attempt.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
        partial_artifacts=[dict(path=path.name, sha256=digest(path)) for path in sorted(output.glob(prefix+'*.npz'))],
        failure_policy='terminal; no retry, replacement, seed/checkpoint selection or outcome-dependent rescue')


def _execute_arm(arm, config, root, output, cases, genes, fine_pairs, coarse_pairs, base, monitor):
    start, path = time.perf_counter(), output/(arm+'_model.npz')
    model = restored = None
    if arm == 'frozen_best':
        _copy(_relative(root, config['base_checkpoint']['path']), path)
        identity = digest(path)
        if identity != config['base_checkpoint']['sha256']: raise ValueError('frozen tree model bytes changed')
        fit_seconds, checks = 0., []
        cost = dict(new_updates=0, teacher_fits=0, historical_training=config['base_historical_cost'],
            comparison='all four fitting sources had full native fine RNA; different capacity/information budget',
            operation='original checkpoint and fields copied; no model load/fit/reprediction')
    else:
        if base is None: raise ValueError('common fine initialization failed; no replacement checkpoint')
        sharing = 'isolated' if arm.startswith('isolated') else 'shared'
        coarse = arm.endswith('plus_coarse')
        if coarse and coarse_pairs is None: raise ValueError('coarse label producer failed; no substitute labels')
        model = fork_stage(base, coarse_pairs if coarse else fine_pairs, sharing=sharing,
            steps=20, stage='coarse' if coarse else 'fine_only', guard=monitor.guard)
        fit_seconds = time.perf_counter()-start
        if (model.report['common_fine_checkpoint_parameter_sha256'] != base.report['fine_checkpoint_parameter_sha256']
                or model.report['first_stage']['steps'] != 20 or model.report['second_stage']['steps'] != 20
                or model.report['optimizer_reset'] is not True):
            raise ValueError('common fine checkpoint/fresh-optimizer twenty-step branch ancestry differs')
        checks = _h_only_checks(base, model, cases, protect=arm == 'isolated_plus_coarse', guard=monitor.guard)
        identity = model.save(path)
        restored = StagedProjectiveField.load(path, expected_sha256=identity)
        cost = dict(new_updates=20, ancestry_updates=40, teacher_fits=0,
            trainable_parameters=sum(parameter.numel() for parameter in model.parameters()),
            common_fine_updates_charged_here=0, common_fine_allocation='charged once in common_fine_attempt.json')
    monitor.guard()
    entries = []
    for section in EVAL_SECTIONS:
        case, target = cases[section], output/(arm+'_'+section+'.npz')
        if arm == 'frozen_best':
            historical = next(item for item in config['base_predictions'] if item['case'] == section)
            source = _relative(root, historical['path'])
            read_mean_field(source, image=case.image, genes=genes, model_id=identity,
                expected_sha256=historical['sha256'])
            _copy(source, target)
            if digest(target) != historical['sha256']: raise ValueError('frozen tree field original bytes changed')
        else:
            prediction = restored.predict(case, genes)
            exact_prediction_agreement(model.predict(case, genes), prediction)
            persist_prediction(prediction, target, model_id=identity, metadata=dict(arm=arm,
                assay=ASSAY, support=SUPPORT, inputs='H-only native leaf means; no target RNA/total',
                tree_id=case.tree.identity(), computational_hierarchy_only=True,
                prospective_config=config.get('prospective_config_identity'), save_reload_exact=True))
        read_mean_field(target, image=case.image, genes=genes, model_id=identity, expected_sha256=digest(target))
        entries.append(dict(arm=arm, case=section, path=target.name, sha256=digest(target), model_id=identity))
        monitor.guard()
    return entries, dict(fit_seconds=fit_seconds, elapsed_seconds=time.perf_counter()-start,
        model_path=path.name, model_sha256=identity, cost=cost, H_only_checks=checks,
        model_report=model.report if model is not None else None)


def _run(config, root, output, options, monitor):
    record = dict(schema='virtualst.projective_development_attempt.v1', status='STARTED', config=config,
        common_fine=dict(status='NOT_STARTED'), training=[], predictions=[], held_truth_opened=False,
        interpretation='reused adaptive HER2ST computational hierarchy only; no physical-resolution/population claim')
    write_json(output/'started.json', record)
    try:
        monitor.guard()
        inventory, panel, genes, fit_groups, eval_groups, metadata = verify_frozen_inputs(config, root)
        definitions = band_definitions(config['geometry_options']['band_count'])
        cases, expected_nodes = {}, {row['section']:row['nodes'] for row in metadata}
        for section in (*FIT_SECTIONS, *EVAL_SECTIONS):
            image = bind_feature_producer(load_cached_image(inventory[section], root,
                assay=ASSAY, support=SUPPORT), config['feature_producer'])
            if len(image.support_ids) != expected_nodes[section]: raise ValueError('frozen H-only node count differs')
            cases[section] = canonical_case(image, definitions); monitor.guard()
        write_json(output/'geometry_before_counts.json', dict(gene_ids=genes, band_definitions=definitions,
            hierarchy_claim='computational native-support unions only; no physical resolution',
            cases=[dict(section=section, nodes=len(case.image.support_ids), tree_id=case.tree.identity(),
                parent=case.tree.parent.tolist(), leaf_nodes=case.tree.leaf_nodes.tolist(),
                node_ids=case.tree.node_ids, node_band=case.tree.node_band,
                coarse_cut_nodes=depth_cut(case), feature_source=case.image.feature_source)
                for section,case in cases.items()], held_truth_opened=False))
        fine_pairs, coarse_pairs, coarse_error = [], [], None
        for section in FIT_SECTIONS:
            native = _counts(inventory[section], cases[section].image, genes, root)
            frontier = frontier_from_native(cases[section], native, coarse=section in COARSE_SECTIONS)
            if section in FINE_SECTIONS: fine_pairs.append((cases[section], frontier))
            else:
                try:
                    frontier.validate(cases[section]); coarse_pairs.append((cases[section], frontier))
                except Exception as exc: coarse_error = type(exc).__name__+': '+str(exc)
            del native
            monitor.guard()
        fine_pairs = tuple(fine_pairs); coarse_pairs = tuple(coarse_pairs) if coarse_error is None else None
        write_json(output/'supervision_intake.json', dict(fine_RNA_sections=FINE_SECTIONS,
            coarse_RNA_sections=COARSE_SECTIONS, dictionary_H_sections=FIT_SECTIONS,
            offset_RNA_sections=FINE_SECTIONS, coarse_producer_error=coarse_error,
            coarse_gene_rule='observed iff all descendant native cells observed; other cells unknown',
            frontiers=[dict(section=case.image.case_id, node_ids=obs.node_ids,
                observed_gene_cells=int(obs.observed.sum()), tree_id=obs.tree_id)
                for case,obs in (*fine_pairs, *(coarse_pairs or ()))], held_truth_opened=False))
        base, common = None, record['common_fine']
        common.update(status='STARTED', planned_new_updates=20)
        start = time.perf_counter()
        try:
            monitor.begin_arm('common_fine')
            base = initialize_fine(fine_pairs, image_cases=tuple(cases[s] for s in FIT_SECTIONS),
                options=options, fine_steps=20, guard=monitor.guard)
            if base.report['training']['steps'] != 20:
                raise ValueError('common fine initialization did not use twenty updates')
            path = output/'common_fine_model.npz'; identity = base.save(path)
            restored = StagedProjectiveField.load(path, expected_sha256=identity)
            for case in cases.values():
                exact_prediction_agreement(base.predict(case, genes), restored.predict(case, genes)); monitor.guard()
            embedded = embed_shared(base, diagnostic_cases=tuple(cases.values()))
            embedding = embedded.report['embedding']
            if (embedding['max_abs_log_mean_error'] > 1e-12
                    or embedding['max_abs_log_split_error'] > 1e-12):
                raise ValueError('all-H common-function shared embedding exceeds tolerance')
            del embedded, restored
            common.update(status='COMPLETE', new_updates=20, model_path=path.name, model_sha256=identity,
                parameter_sha256=base.report['fine_checkpoint_parameter_sha256'],
                trainable_parameters=sum(parameter.numel() for parameter in base.parameters()), model_report=base.report,
                shared_initial_embedding_H_only=embedding, shared_initial_embedding_new_optimizer_updates=0)
        except GlobalBudgetExceeded as exc:
            _failure(common, exc, output, 'common_fine'); raise
        except Exception as exc:
            _failure(common, exc, output, 'common_fine'); base = None
        finally:
            common['elapsed_seconds'] = time.perf_counter()-start; monitor.end_arm()
            write_json(output/'common_fine_attempt.json', common)
        for arm in ARMS:
            attempt = dict(arm=arm, status='STARTED', planned_prediction_fields=4,
                planned_new_updates=0 if arm == 'frozen_best' else 20)
            record['training'].append(attempt); start = time.perf_counter()
            try:
                monitor.begin_arm(arm)
                entries, detail = _execute_arm(arm, config, root, output, cases, genes,
                    fine_pairs, coarse_pairs, base, monitor)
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
        record.update(status='COMPLETE_WITH_FAILED_ARMS' if barrier['failed_arms'] else 'COMPLETE',
            metrics=metrics, source_group_means=source_equal_aggregate(metrics), barrier=barrier,
            failed_arms={attempt['arm']:attempt['error'] for attempt in record['training'] if attempt['status'] == 'FAILED'},
            cost_accounting=dict(planned_new_fitting_objects=5, planned_new_updates=100,
                common_fine_updates_charged_once=20 if common['status'] == 'COMPLETE' else None,
                completed_branch_updates=sum(attempt['cost']['new_updates'] for attempt in record['training']
                    if attempt['status'] == 'COMPLETE'), teacher_fits=0,
                failed_partial_work='elapsed/errors retained; incomplete updates are not inferred',
                historical_reference_cost=config['base_historical_cost']), resources=monitor.report())
        monitor.guard(); write_json(output/'result.json', record)
        print(json.dumps(dict(status=record['status'], source_group_means=record['source_group_means'],
            resources=monitor.report(), output=str(output)), allow_nan=False), flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc(),
            resources=monitor.report())
        write_json(output/('failure_after_result.json' if (output/'result.json').exists() else 'result.json'), record)
        raise


def run(config, *, root=ROOT, output=None, config_path=None):
    root = Path(root).resolve(); options, target = validate_config(config, root=root, output=output)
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
    with limits: return _run(config, root, target, options, ResourceMonitor(config, target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); path = _relative(ROOT, args.config)
    run(json.loads(path.read_text(encoding='utf-8')), output=args.output, config_path=args.config)


if __name__ == '__main__': main()
