"""Finite, serial four-arm response study with a saved-prediction truth barrier.

The wall bound is cooperative, including opaque caller work. No fit opportunity
is resized, no live predictor is returned, and an incomplete directory never
receives the final study report.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import gc
import time
import weakref

import torch

from virtualst.native_response_v002.contracts import (
    ResponseConfig, ResponseFitConfig, ResponseTrainingCase, tensor_identity)
from virtualst.native_response_v002.model import NativeResponseModel
from virtualst.native_response_v002.training import fit_response
from virtualst.native_response_v002.persistence import (
    save_h_only, preflight_h_only, load_h_only)
from .contracts import (
    ARM_IDS, MODES, StudyPlan, StudyConfig, canonical, identity, plain,
    checked_ids, checked_sha)
from .resources import StudyLedger
from .evaluation import (
    PredictionWriter, preflight_prediction_set, evaluate_saved_predictions,
    score_saved)


def _write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value))
        stream.flush()


def _sources():
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory/name).read_bytes()).hexdigest() for name in
            ('__init__.py', 'contracts.py', 'resources.py', 'evaluation.py', 'runner.py')}


class _IndependentFactory:
    """Weak observations only: an audit must not become an all-arm model bank."""
    def __init__(self, factory, ledger, guard):
        self.factory = factory
        self.ledger = ledger
        self.guard = guard
        self.phase = None
        self.arm_id = None
        self._backbones = []
        self._parameters = []
        self._models = []
        self.counts = {phase: dict(attempted=0, returned=0,
            by_arm={arm: dict(attempted=0, returned=0) for arm in ARM_IDS})
            for phase in ('fit', 'reload')}

    def activate(self, phase, arm_id):
        self.phase = phase
        self.arm_id = arm_id

    def __call__(self, base_reference):
        self.guard()
        phase, arm = self.phase, self.arm_id
        if phase not in self.counts or arm not in ARM_IDS:
            raise ValueError('Factory needs a declared fit/reload arm phase')
        count = self.counts[phase]
        count['attempted'] += 1
        count['by_arm'][arm]['attempted'] += 1
        self.ledger.event('FACTORY_ENTRY', phase, arm_id=arm,
            opaque_factory_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
        backbone = self.factory(plain(base_reference))
        count['returned'] += 1
        count['by_arm'][arm]['returned'] += 1
        self.ledger.event('FACTORY_RETURN', phase, arm_id=arm)
        # Record a returned object even when post-return admission fails.
        if not isinstance(backbone, torch.nn.Module):
            raise TypeError('Factory must return an independent torch module')
        for previous, owner in self._backbones:
            live = previous()
            if live is backbone:
                raise ValueError('Reused live backbone from '+owner)
        parameters = tuple(backbone.parameters())
        for parameter in parameters:
            for previous, owner in self._parameters:
                live = previous()
                if live is not None and (live is parameter or
                        live.numel() and parameter.numel() and
                        live.device == parameter.device and
                        live.untyped_storage().data_ptr() == parameter.untyped_storage().data_ptr()):
                    raise ValueError('Aliased live backbone parameter from '+owner)
        owner = phase+':'+arm
        self._backbones.append((weakref.ref(backbone), owner))
        self._parameters.extend((weakref.ref(p), owner) for p in parameters)
        self.guard()
        return backbone

    def observe_model(self, model):
        self._models.append(weakref.ref(model))

    def require_models_released(self):
        gc.collect()
        if any(reference() is not None for reference in self._models):
            raise ValueError('A prior fitted/reloaded model remains alive at a serial boundary')

    def require_two(self, phase, arm_id):
        if self.counts[phase]['by_arm'][arm_id] != dict(attempted=2, returned=2):
            raise ValueError('Each independent arm needs two genuine '+phase+' encoders')


def _clear_result(result, model):
    # Incomplete fits can retain a model/optimizer in their checkpoint, even
    # while result.model is None. No result/checkpoint escapes this scope.
    candidates = [model]
    if result is not None:
        candidates.append(getattr(result, 'model', None))
        checkpoint = getattr(result, 'checkpoint', None)
        if type(checkpoint) is dict:
            candidates.append(checkpoint.get('model'))
    for candidate in candidates:
        if candidate is not None and callable(getattr(candidate, 'clear_caches', None)):
            candidate.clear_caches()


def _fit_export_arm(arm, B, C, *, factory, base_reference, model_config,
        fit_config, panel_size, panel_gene_ids, directory, ledger, guard):
    result = model = None
    report_record_attempted = False
    try:
        factory.activate('fit', arm)
        ledger.event('FIT_ENTRY', 'fit', arm_id=arm, mode=MODES[arm],
            B_case_ids=[case.case_id for case in B], C_case_ids=[case.case_id for case in C],
            declared_seconds=fit_config.seconds, declared_fit_config=plain(fit_config.__dict__))
        result = fit_response(B, C, backbone_factory=factory, base_reference=base_reference,
            config=model_config, fit_config=fit_config, panel_size=panel_size,
            panel_gene_ids=panel_gene_ids, device='cpu')
        report = plain(result.report)
        # record_fit retains the report before its exclusive file write. A failed
        # write must not trigger a second record and hide the original I/O error.
        report_record_attempted = True
        ledger.record_fit(arm, report)
        model = result.model
        if model is not None:
            factory.observe_model(model)
        checkpoint = getattr(result, 'checkpoint', None)
        if type(checkpoint) is dict and checkpoint.get('model') is not None:
            factory.observe_model(checkpoint['model'])
        checkpoint = None
        guard()
        if report.get('complete_predictor') is not True or type(model) is not NativeResponseModel:
            raise RuntimeError('Incomplete independent arm fit: '+arm)
        factory.require_two('fit', arm)
        if (report.get('mode') != MODES[arm] or
                [row['case_id'] for row in report.get('original_B_inputs', [])] != [c.case_id for c in B] or
                [row['case_id'] for row in report.get('original_C_inputs', [])] != [c.case_id for c in C]):
            raise ValueError('Returned arm report differs from declared independent inputs/mode')
        genes = checked_ids(list(model.gene_ids), 'common panel gene')
        if panel_gene_ids is not None and set(genes) != set(panel_gene_ids):
            raise ValueError('Independent control changed original B panel gene set')
        fitted_identity = checked_sha(report.get('prediction_identity'))
        if model.prediction_identity() != fitted_identity:
            raise ValueError('Returned fit identity differs from its live predictor')
        preparation_identity = checked_sha(model.preparation.identity)
        ledger.event('EXPORT_ENTRY', 'export', arm_id=arm)
        metadata = plain(save_h_only(model, directory, deadline=ledger.deadline))
        guard()
        if (metadata.get('prediction_identity') != fitted_identity or
                tuple(metadata['architecture']['gene_ids']) != genes or
                metadata['architecture']['config'] != plain(model_config.__dict__)):
            raise ValueError('Exported model differs from completed fitted arm')
        ledger.event('EXPORT_RETURN', 'export', arm_id=arm,
            prediction_identity=fitted_identity, deployment_identity=metadata['identity'])
        return report, metadata, genes, preparation_identity
    except BaseException as error:
        if not report_record_attempted:
            try:
                ledger.record_fit(arm, dict(status='FAILED_TO_RETURN', complete_predictor=False,
                    mode=MODES[arm], failure=dict(type=type(error).__name__, message=str(error)[:1000]),
                    unreturned_internal_fit_work='UNKNOWN', declared_fit_config=plain(fit_config.__dict__)))
            except BaseException as record_error:
                error.add_note('Fit failure recording also failed: '+type(record_error).__name__+
                    ': '+str(record_error)[:1000])
        raise
    finally:
        _clear_result(result, model)
        result = model = None
        gc.collect()


def _admit_fitting(plan, loaded):
    if type(loaded) is not dict or set(loaded) != set(plan.F_case_ids):
        raise ValueError('Fitting loader must return exactly the planned original F case map')
    for case_id in plan.F_case_ids:
        case = loaded[case_id]
        if type(case) is not ResponseTrainingCase or case.case_id != case_id:
            raise TypeError('Exact keyed native response training case required')
        case.validate()
        plan.validate_slide(case.slide)
    return tuple(loaded[case_id] for case_id in plan.B_case_ids), tuple(loaded[case_id] for case_id in plan.C_case_ids)


def _input_receipts(cases):
    return [dict(case_id=c.case_id, slide_identity=c.slide.identity,
        gene_ids=list(c.gene_ids), counts=tensor_identity(c.counts), observed=tensor_identity(c.observed))
        for c in cases]


def _reload_predict_arm(arm, *, plan, directory, metadata, factory, held_loader,
        common_genes, writer, ledger, guard):
    model = None
    try:
        factory.activate('reload', arm)
        ledger.event('RELOAD_ENTRY', 'reload', arm_id=arm)
        model, restored = load_h_only(directory, backbone_factory=factory, device='cpu')
        factory.observe_model(model)
        guard()
        factory.require_two('reload', arm)
        if (plain(restored) != metadata or model.prediction_identity() != metadata['prediction_identity'] or
                set(model.gene_ids) != set(common_genes)):
            raise ValueError('Reloaded independent predictor binding changed')
        ledger.event('RELOAD_RETURN', 'reload', arm_id=arm, prediction_identity=metadata['prediction_identity'])
        columns = [model.gene_ids.index(gene) for gene in common_genes]
        for case_id in plan.held_case_ids:
            guard()
            ledger.event('HELD_LOADER_ENTRY', 'prediction', arm_id=arm, case_id=case_id,
                opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
            slide = held_loader(case_id)
            guard()
            plan.validate_slide(slide)
            if slide.case_id != case_id:
                raise ValueError('Held loader returned a different planned original case')
            ledger.event('HELD_LOADER_RETURN', 'prediction', arm_id=arm, case_id=case_id)
            with torch.no_grad():
                means = model.forward(slide, branch='deployed', deadline=ledger.deadline)
                means = means[:, columns].detach().to(device='cpu', dtype=torch.float64).contiguous().clone()
            guard()
            writer.add(arm, slide, means)
            ledger.event('PREDICTION_RETURN', 'prediction', arm_id=arm, case_id=case_id,
                costs=plain(model.costs), counter_scope='Source-labelled last forward; do not sum cumulative aliases')
            model.clear_caches()
            means = slide = None
            guard()
    finally:
        if model is not None:
            model.clear_caches()
        model = None
        gc.collect()


def run_study(plan, *, fitting_loader, held_loader, truth_reader, backbone_factory,
        base_reference, config, output_directory, device='cpu'):
    """Return plain saved results; all four arms fit independently and serially."""
    if type(plan) is not StudyPlan or type(config) is not StudyConfig:
        raise TypeError('Exact own-family study plan and finite config required')
    if any(not callable(value) for value in (fitting_loader, held_loader, truth_reader, backbone_factory)):
        raise TypeError('Explicit fitting/H-only/truth/factory callbacks required')
    if device != 'cpu':
        raise ValueError('This local-only study admits CPU execution only')
    config_metadata = plain(config.metadata())
    config_identity = config.identity
    plan_metadata = plain(plan.metadata())
    plan_identity = plan.identity
    base_reference = plain(base_reference)
    model_config = ResponseConfig(**config_metadata['model_config'])
    recipes = {arm: ResponseFitConfig(**config_metadata['arm_fit_configs'][arm]) for arm in ARM_IDS}
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=False)
    # This clock starts before every original input loader and B preparation.
    ledger = StudyLedger(destination/'resources', seconds=config_metadata['total_seconds'], run_id=plan.study_id)
    report = dict(schema='virtualst.native_response_study.result.v001', status='INCOMPLETE', complete=False,
        study_id=plan.study_id, plan_identity=plan_identity, config_identity=config_identity,
        plan=plan_metadata, config=config_metadata, source_pins={},
        output_directory=str(destination.resolve()), bundle_directory=str((destination/'bundle').resolve()),
        predictions_directory=str((destination/'predictions').resolve()),
        evaluation_directory=str((destination/'evaluation').resolve()),
        resources_directory=str((destination/'resources').resolve()),
        report_path=str((destination/'study_report.json').resolve()),
        fit_reports={}, model_exports={}, model_refs={}, panel_gene_ids=None, panel_identity=None,
        truth_read_calls={case_id: 0 for case_id in plan.held_case_ids},
        enforcement='COOPERATIVE_NOT_PREEMPTIVE', opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
    phase = 'entry'
    writer = None

    def guard():
        ledger.check()
        if config.identity != config_identity or config.metadata() != config_metadata:
            raise ValueError('Study config changed after entry; opportunities cannot drift')
        if plan.identity != plan_identity or plan.metadata() != plan_metadata:
            raise ValueError('Study original roster/protocol changed after entry')

    factory = _IndependentFactory(backbone_factory, ledger, guard)
    try:
        guard()
        report['source_pins'] = _sources()
        guard()
        (destination/'bundle').mkdir(exist_ok=False)
        phase = 'fitting_loader'
        ledger.event('FITTING_LOADER_ENTRY', phase, opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
        loaded = fitting_loader(plan)
        guard()
        B, C = _admit_fitting(plan, loaded)
        initial_inputs = _input_receipts(B+C)
        report['fitting_inputs'] = initial_inputs
        ledger.event('FITTING_LOADER_RETURN', phase, F_case_ids=list(plan.F_case_ids),
            input_identity=identity(initial_inputs), opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
        common_genes = None
        for index, arm in enumerate(ARM_IDS):
            phase = 'fit:'+arm
            guard()
            factory.require_models_released()
            if _input_receipts(B+C) != initial_inputs:
                raise ValueError('Original fitting arrays changed between independent arms')
            remaining = ledger.deadline-time.monotonic()
            required = sum(recipes[a].seconds for a in ARM_IDS[index:]) + \
                config_metadata['export_reserve_seconds'] + config_metadata['prediction_reserve_seconds']
            ledger.event('FIT_BUDGET_CHECK', 'fit', arm_id=arm, remaining_seconds=remaining,
                required_seconds=required, declared_arm_seconds=recipes[arm].seconds,
                unchanged_downstream_fit_seconds=sum(recipes[a].seconds for a in ARM_IDS[index+1:]))
            if remaining < required:
                raise TimeoutError('Cannot give remaining arms declared opportunities and downstream reserves')
            arm_B, arm_C = (B, C) if arm == 'response_inverse' else ((B+C, ()) if arm == 'full_F_direct' else (B, ()))
            fit_report, metadata, genes, preparation = _fit_export_arm(arm, arm_B, arm_C,
                factory=factory, base_reference=base_reference,
                model_config=replace(model_config, mode=MODES[arm]), fit_config=recipes[arm],
                panel_size=config_metadata['panel_size'], panel_gene_ids=common_genes,
                directory=destination/'bundle'/arm, ledger=ledger, guard=guard)
            factory.require_models_released()
            report['fit_reports'][arm] = fit_report
            report['model_exports'][arm] = metadata
            report['model_refs'][arm] = checked_sha(metadata['prediction_identity'])
            if common_genes is None:
                common_genes = genes
                report['panel_gene_ids'] = list(genes)
                report['panel_identity'] = preparation
            guard()
        loaded = B = C = None
        phase = 'all_model_preflight'
        # No RELOAD factory is admitted until every leaf has passed preflight.
        for arm in ARM_IDS:
            guard()
            metadata = plain(preflight_h_only(destination/'bundle'/arm))
            if metadata != report['model_exports'][arm]:
                raise ValueError('Exported arm changed before all-arm preflight')
            ledger.event('MODEL_PREFLIGHT_RETURN', phase, arm_id=arm,
                prediction_identity=metadata['prediction_identity'])
        guard()
        writer = PredictionWriter(plan, destination/'predictions', panel_gene_ids=common_genes,
            panel_identity=report['panel_identity'], model_refs=report['model_refs'], deadline=ledger.deadline)
        for arm in ARM_IDS:
            phase = 'prediction:'+arm
            factory.require_models_released()
            _reload_predict_arm(arm, plan=plan, directory=destination/'bundle'/arm,
                metadata=report['model_exports'][arm], factory=factory, held_loader=held_loader,
                common_genes=common_genes, writer=writer, ledger=ledger, guard=guard)
            factory.require_models_released()
        phase = 'prediction_seal'
        guard()
        seal = plain(writer.finish())
        if seal.get('complete') is not True:
            raise RuntimeError('Incomplete all-arm held prediction seal')
        report['prediction_seal_identity'] = seal['prediction_seal_identity']
        report['prediction_seal'] = seal
        preflight_prediction_set(plan, destination/'predictions')
        guard()
        factory.require_models_released()
        truth_calls = report['truth_read_calls']

        def guarded_truth(case):
            guard()
            factory.require_models_released()
            case_id = case if type(case) is str else case['case_id']
            if case_id not in truth_calls or truth_calls[case_id]:
                raise ValueError('Original held truth callback is once-only on declared cases')
            if type(case) is not str and case != plan.case(case_id):
                raise ValueError('Original held truth metadata changed')
            truth_calls[case_id] += 1
            ledger.event('TRUTH_READER_ENTRY', 'evaluation', case_id=case_id,
                original_read_number=truth_calls[case_id], opaque_loader_work='UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
            truth = truth_reader(case)
            guard()
            factory.require_models_released()
            ledger.event('TRUTH_READER_RETURN', 'evaluation', case_id=case_id)
            return truth

        phase = 'evaluation'
        evaluated = plain(evaluate_saved_predictions(plan, destination/'predictions', destination/'evaluation',
            truth_reader=guarded_truth, deadline=ledger.deadline))
        guard()
        if evaluated.get('complete') is not True or any(value != 1 for value in truth_calls.values()):
            raise RuntimeError('Incomplete original held truth evaluation')
        report['evaluation'] = evaluated
        report['truth_read_calls'] = truth_calls
        phase = 'saved_rescore'
        ledger.event('SAVED_RESCORE_ENTRY', phase, original_inputs_used=False, model_factory_used=False)
        rescored = plain(score_saved(destination/'evaluation'))
        guard()
        if rescored != evaluated['report']:
            raise ValueError('Independent saved-only rescore differs from saved evaluation report')
        report['report'] = rescored
        report['saved_rescore_identity'] = identity(rescored)
        ledger.event('SAVED_RESCORE_RETURN', phase, report_identity=identity(rescored))
        factory.require_models_released()
        report['factory_counts'] = plain(factory.counts)
        phase = 'resource_summary'
        report['resources'] = ledger.finish('COMPUTATION_COMPLETE',
            status_scope='Computation/resources only; final study status is study_report.json or FAILED.json',
            prediction_seal_identity=report['prediction_seal_identity'],
            saved_rescore_identity=report['saved_rescore_identity'])
        # Include final resource I/O in the ordinary cooperative bound too.
        guard()
        phase = 'study_report'
        report.update(status='COMPLETE', complete=True)
        _write(destination/'study_report.json', report)
        # A report write that consumed the bound is still a failed study.
        guard()
        return plain(report)
    except BaseException as error:
        report.update(status='INCOMPLETE_'+type(error).__name__, complete=False, failure_phase=phase,
            failure=dict(type=type(error).__name__, message=str(error)[:1000]))
        if getattr(error, '__notes__', None):
            report['failure']['recording_notes'] = list(error.__notes__)
        report['factory_counts'] = plain(factory.counts)
        # The ledger owns actual reports even when an arm failed before export.
        report['fit_reports'] = ledger.metadata()['fit_reports']
        if writer is not None:
            try:
                writer.fail(error, phase)
            except BaseException as marker_error:
                report['prediction_failure_marker_error'] = dict(type=type(marker_error).__name__, message=str(marker_error)[:1000])
        try:
            if not getattr(ledger, '_terminal', False):
                report['resources'] = ledger.finish(report['status'], failure_phase=phase, failure=report['failure'])
            else:
                report['resources'] = dict(ledger.metadata(), status=report['status'],
                    terminal=dict(failure_phase=phase, failure=report['failure']),
                    prior_summary_status='COMPUTATION_COMPLETE', final_study_report_committed=False)
                # Preserve the earlier computation snapshot and append a separate
                # failure record when final study-report I/O/deadline fails.
                _write(destination/'resources'/'failure_summary.json', report['resources'])
        except BaseException as resource_error:
            report['resource_record_error'] = dict(type=type(resource_error).__name__, message=str(resource_error)[:1000])
        # Retain a late-written report as an explicitly uncommitted artifact;
        # no final success report remains after a failed post-write bound.
        try:
            success = destination/'study_report.json'
            if success.exists():
                success.rename(destination/'study_report.uncommitted.json')
        except BaseException as marker_error:
            report['uncommitted_report_marker_error'] = dict(type=type(marker_error).__name__, message=str(marker_error)[:1000])
        # FAILED takes precedence over every lower-level seal.
        try:
            _write(destination/'FAILED.json', report)
        except BaseException as marker_error:
            report['failure_marker_error'] = dict(type=type(marker_error).__name__, message=str(marker_error)[:1000])
        return plain(report)
