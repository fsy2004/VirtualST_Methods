"""One-use arrangement pipeline: all held H predictions precede any held RNA.

This source provides an unreleased future entry point. No actual configuration,
approval, release or invocation is created by importing or calling fixture code.
"""
from pathlib import Path
from time import perf_counter, process_time
import json
import os
import ctypes
import numpy as np
import torch

from ..h_only_arrangement_v001.contract import TrainingSection
from ..h_only_arrangement_v001.scaler import fit_scaler
from ..h_only_arrangement_v001.learning import FitOptions
from ..h_only_arrangement_v001.ppml import fit_ppml_mean, PPMLFitOptions
from ..h_only_arrangement_v001.utils import plain, array_hash, digest
from . import release as gate
from .real_adapter import load_inputs
from .weighted_fit import WeightedTrainingSection, fit_weighted
from .evaluation import score_case, summarize

QUERY_BATCH_SIZE = 1024  # Fixed computational batching, never a tuning grid.


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(plain(value), stream, sort_keys=True, allow_nan=False,
                  default=lambda x: x.item() if isinstance(x, np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__)))
    return path


def _rss():
    if os.name == 'nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        data = Counters(); data.cb = ctypes.sizeof(data)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
            raise OSError('Process RSS sampling unavailable')
        return int(data.WorkingSetSize)
    page = os.sysconf('SC_PAGE_SIZE')
    return int(Path('/proc/self/statm').read_text().split()[1]) * page


class PipelineBudget:
    def __init__(self, release):
        self.release = release; self.started = perf_counter(); self.stages = []; self.fits = []
        self.peak_sampled_rss = 0
        if release.runtime_limits is None:
            if not release.is_fixture:
                raise ValueError('Actual pipeline requires prospective card-bound runtime limits')
            # These bound invented test execution only, not a proposed actual card.
            self.limits = {'max_total_seconds': 60., 'max_stage_seconds': 60.,
                'max_rss_bytes': 3 * 1024 ** 3, 'max_output_bytes': 64 * 1024 ** 2, 'cpu_threads': 1}
            self.limits_kind = 'constructed_test_only_not_actual_resource_card'
        else:
            self.limits = dict(release.runtime_limits); self.limits_kind = 'prospective_verified_actual_card'

    def check(self):
        self.release.assert_active()
        rss = _rss(); self.peak_sampled_rss = max(self.peak_sampled_rss, rss)
        size = sum(p.stat().st_size for p in self.release.output_dir.rglob('*') if p.is_file())
        if (perf_counter() - self.started > self.limits['max_total_seconds']
                or rss > self.limits['max_rss_bytes'] or size > self.limits['max_output_bytes']):
            raise RuntimeError('Declared pipeline resource boundary exceeded; no extension/retry')

    def stage(self, name, action):
        self.check(); wall, cpu = perf_counter(), process_time()
        try:
            value = action()
        except Exception:
            self.stages.append({'name': name, 'status': 'failed', 'seconds': perf_counter() - wall,
                                'cpu_seconds': process_time() - cpu})
            raise
        elapsed = perf_counter() - wall
        self.stages.append({'name': name, 'status': 'returned', 'seconds': elapsed,
                            'cpu_seconds': process_time() - cpu})
        if elapsed > self.limits['max_stage_seconds']:
            raise RuntimeError('Declared named-stage time exceeded; no cap rescue')
        self.check(); return value

    def account(self, name, cost, status, returned=True):
        self.fits.append({'name': name, 'status': status, 'cost': plain(cost), 'fit_result_returned': returned})

    def receipt(self):
        return {'limits': self.limits, 'limits_kind': self.limits_kind, 'stages': self.stages,
            'completed_fits': self.fits,
            'fitting_objects_returned': sum(f['cost'].get('fitting_objects', 1) for f in self.fits if f['fit_result_returned']),
            'fitting_objects_initialized_including_failed': sum(f['cost'].get('fitting_objects', 1) for f in self.fits),
            'optimizer_updates': sum(f['cost'].get('optimizer_updates', 0) for f in self.fits),
            'ppml_profile_calls': sum(f['cost'].get('profile_calls', 0) for f in self.fits),
            'elapsed_seconds': perf_counter() - self.started, 'sampled_peak_rss_bytes': self.peak_sampled_rss,
            'rss_boundary': 'Samples between finite stages, not continuous peak monitoring',
            'clock_boundary': 'Finite H/fit/persistence/query/score operations charged; no hard interrupt within an operation'}


def _prediction_files(model, design, output, arm):
    prepared = model.prepare(design.image)
    Ts, ps = [], []
    for start in range(0, len(design.quartets), QUERY_BATCH_SIZE):
        result = model.query(prepared, design.quartets[start:start + QUERY_BATCH_SIZE])
        Ts.append(result.T); ps.append(result.p)
    T = np.concatenate(Ts) if Ts else np.empty(0)
    p = np.concatenate(ps) if ps else np.empty(0)
    directory = output / 'predictions' / arm; directory.mkdir(parents=True, exist_ok=True)
    arrays = directory / (design.case_id + '.npz')
    with arrays.open('xb') as stream:
        np.savez(stream, T=T, p=p)
    metadata = {'schema': 'arrangement_h_only_predictions.v1', 'arm': arm, 'case_id': design.case_id,
        'source_group': design.image.source_group, 'patient_id': None,
        'model_identity': model.identity, 'scaler_identity': model.scaler.identity,
        'design_identity': design.identity, 'H_identity': design.image.identity,
        'n_unique_quartets': len(design.quartets),
        'quartet_ids_hash': digest([q.identity for q in design.quartets]),
        'T_hash': array_hash(T), 'p_hash': array_hash(p), 'query_batch_size': QUERY_BATCH_SIZE,
        'all_H_context_prepared_once': True, 'no_target_counts_or_masks': True}
    meta = _write(directory / (design.case_id + '.json'), metadata)
    return [gate.file_pin(meta, root=output), gate.file_pin(arrays, root=output)]


def _load_prediction(output, arm, case_id, design):
    directory = output / 'predictions' / arm
    metadata = json.loads((directory / (case_id + '.json')).read_text(encoding='utf-8'))
    with np.load(directory / (case_id + '.npz'), allow_pickle=False) as archive:
        if set(archive.files) != {'T', 'p'}:
            raise ValueError('Unexpected persisted prediction array members')
        T, p = archive['T'], archive['p']
    if (metadata['design_identity'] != design.identity
            or metadata['quartet_ids_hash'] != digest([q.identity for q in design.quartets])
            or metadata['T_hash'] != array_hash(T) or metadata['p_hash'] != array_hash(p)
            or T.dtype != np.float64 or p.dtype != np.float64 or T.shape != (len(design.quartets),)
            or p.shape != T.shape or not np.isfinite(T).all() or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)):
        raise ValueError('Persisted H-only prediction/query binding differs')
    return T


def run_pipeline(release):
    """Consume a distinct new release once; never reuses an old scientific lease."""
    if type(release) is not gate.VerifiedArrangementRelease:
        raise TypeError('Distinct newly verified arrangement release required')
    torch.set_num_threads(1)
    output = release.claim_output()
    release.begin_invocation()
    budget = PipelineBudget(release)
    models, inputs = {}, None
    try:
        inputs = budget.stage('complete_H_geometry_before_counts', lambda: load_inputs(release))
        geometry_record = {case: {'design_identity': d.identity, 'H_identity': d.image.identity,
            'coverage': d.coverage, 'quartet_weights_hash': array_hash(d.quartet_weights),
            'roi_statuses': [{'roi_id': roi.roi_id, 'status': roi.status, 'n_edges': roi.n_edges,
                              'n_declared_quartets': len(roi.quartet_indices)} for roi in d.rois]}
            for case, d in inputs.designs.items()}
        bank = {'total': sum(d.coverage['n_occupied'] for d in inputs.designs.values()),
            'fitting': sum(inputs.designs[c].coverage['n_available'] for c in gate.FIT_CASE_IDS),
            'adaptive_evaluation': sum(inputs.designs[c].coverage['n_available'] for c in gate.HELD_CASE_IDS)}
        bank_mode = 'constructed_tiny_not_real_bank' if release.is_fixture else 'actual_predeclared_304_67_189'
        _write(output / 'H_geometry.json', {'cases': geometry_record, 'all_eight_H_before_counts': True,
            'bank_mode': bank_mode, 'observed_geometry_bank': bank,
            'reference_actual_bank': {'total': 304, 'fitting': 67, 'adaptive_evaluation': 189}})
        allowed = tuple(gate.CASE_SOURCE_GROUPS[c] for c in gate.FIT_CASE_IDS)
        held = tuple(gate.CASE_SOURCE_GROUPS[c] for c in gate.HELD_CASE_IDS)
        records, weighted = [], []
        for case in gate.FIT_CASE_IDS:
            frame = budget.stage('fitting_counts:' + case, lambda c=case: inputs.load_fitting_counts(c))
            frame.validate_binding(); design = inputs.designs[case]
            if frame.image_identity != design.image.identity or frame.role != 'fitting':
                raise ValueError('Fitting frame differs from exact full-H context/role')
            record = TrainingSection(design.image, frame.counts, frame.observed,
                                     design.quartets, frame.input_ancestry)
            records.append(record)
            weighted.append(WeightedTrainingSection(record=record, quartet_weights=design.quartet_weights,
                design_identity=design.identity, roi_metadata=design.roi_metadata))
        def fit_shared_scaler():
            result = fit_scaler(records, allowed_fit_sources=allowed, held_sources=held,
                                evidence_kind=release.evidence_kind)
            budget.account('shared_H_scaler', {'fitting_objects': 1, 'optimizer_updates': 0}, 'COMPLETE')
            return result
        scaler = budget.stage('shared_train_only_scaler', fit_shared_scaler)
        scaler_dir = output / 'shared_scaler'; scaler_dir.mkdir(exist_ok=False)
        with (scaler_dir / 'arrays.npz').open('xb') as stream:
            np.savez(stream, mean=scaler.mean, scale=scaler.scale)
        _write(scaler_dir / 'scaler.json', {'identity': scaler.identity, 'metadata': scaler.metadata,
            'mean_hash': array_hash(scaler.mean), 'scale_hash': array_hash(scaler.scale)})
        shared_pins = [gate.file_pin(p, root=output) for p in sorted(scaler_dir.iterdir())]
        options = {k: release.options[k] for k in FitOptions.__dataclass_fields__}
        model_pins = {}
        for arm in gate.ARMS:
            def fit_arm(a=arm):
                try:
                    if a == 'ppml_mean':
                        result = fit_ppml_mean(records, allowed_fit_sources=allowed, held_sources=held,
                            evidence_kind=release.evidence_kind, scaler=scaler,
                            options=PPMLFitOptions(**{k: v for k, v in options.items() if k != 'rank'}))
                        budget.account(a, result.cost, result.status)
                    else:
                        result = fit_weighted(weighted, allowed_fit_sources=allowed, held_sources=held,
                            evidence_kind=release.evidence_kind, scaler=scaler, mode=a, options=FitOptions(**options))
                        budget.account(a, result.cost, result.fit_info['status'])
                    return result
                except Exception as error:
                    if hasattr(error, 'fit_info'):
                        budget.account(a, error.fit_info['cost'], error.fit_info['status'], returned=False)
                        _write(output / 'fit_receipts' / (a + '_failure.json'), error.fit_info)
                    raise
            if arm == 'ppml_mean':
                result = budget.stage('fit:' + arm, fit_arm)
                _write(output / 'fit_receipts' / (arm + '.json'), result.fit_info)
                if result.deployment is None:
                    result_record = {'status': 'COMPARATOR_UNAVAILABLE', 'screen': 'UNASSESSED',
                        'reason': 'PPML_' + result.status, 'risk': None, 'scientific_evidence': False,
                        'cost': budget.receipt(), 'events': inputs.events,
                        'comparison_status': {a: ('AVAILABLE' if a in models else 'UNAVAILABLE') for a in gate.ARMS}}
                    _write(output / 'result.json', result_record)
                    return result_record
                model = result.deployment
            else:
                model = budget.stage('fit:' + arm, fit_arm)
                _write(output / 'fit_receipts' / (arm + '.json'), model.fit_info)
                if 'NONFINITE' in model.fit_info['status'] or 'FAIL' in model.fit_info['status']:
                    raise RuntimeError('Finite comparison unavailable: ' + arm + ':' + model.fit_info['status'])
            models[arm] = model
            model_dir = output / 'models' / arm
            budget.stage('persist_model:' + arm, lambda m=model, p=model_dir: m.save(p))
            model_pins[arm] = [gate.file_pin(p, root=output) for p in sorted(model_dir.iterdir())] + shared_pins
        prediction_pins = {arm: {} for arm in gate.ARMS}
        for case in gate.HELD_CASE_IDS:
            for arm in gate.ARMS:
                prediction_pins[arm][case] = budget.stage('persist_H_only_predictions:' + case + ':' + arm,
                    lambda a=arm, c=case: _prediction_files(models[a], inputs.designs[c], output, a))
        barrier = budget.stage('seal_all_models_all_held_predictions', lambda: release.publish_prediction_barrier(
            model_pins, prediction_pins, {c: inputs.designs[c].identity for c in gate.HELD_CASE_IDS}))
        case_scores = {}
        for case in gate.HELD_CASE_IDS:
            frame = budget.stage('held_counts_after_global_predictions:' + case,
                                 lambda c=case: inputs.load_held_counts(c, barrier))
            frame.validate_binding(); design = inputs.designs[case]
            if frame.image_identity != design.image.identity or frame.role != 'adaptive_evaluation':
                raise ValueError('Held count frame differs from declared source/native H context')
            persisted = {arm: _load_prediction(output, arm, case, design) for arm in gate.ARMS}
            score = budget.stage('score_original_ROI_products:' + case,
                                lambda d=design, f=frame, p=persisted: score_case(d, f.counts, f.observed, p))
            case_scores[case] = score
            _write(output / 'scores' / (case + '.json'), score)
        summary = summarize(case_scores)
        result_record = {'schema': 'arrangement_pipeline_result.v1', **summary,
            'scientific_evidence': not release.is_fixture and summary['status'] == 'COMPLETE',
            'execution_kind': release.configuration['execution_kind'], 'release_identity': release.identity,
            'config_sha256': release.config_sha256, 'models': {a: m.identity for a, m in models.items()},
            'bank_mode': bank_mode, 'observed_geometry_bank': bank,
            'shared_scaler_identity': scaler.identity, 'cost': budget.receipt(), 'events': inputs.events,
            'limits': ['Existing eight cases are adaptive; source aliases are not proved independent patients.',
                'No population-cycle, clinical or absolute-count claim; this arrangement alternative preserves old captured-count endpoints.',
                'PPML uses raw observed-cell fitting risk; all four arms are scored on the same original ROI/quartet product risk.',
                'No success with any missing declared evaluation quartet/source/comparator.']}
        _write(output / 'result.json', result_record)
        return result_record
    except Exception as error:
        failure = {'schema': 'arrangement_pipeline_failure.v1', 'status': 'FAILED', 'screen': 'UNASSESSED',
            'risk': None, 'error_type': type(error).__name__, 'error': str(error),
            'release_identity': release.identity, 'scientific_evidence': False,
            'cost': budget.receipt(), 'events': () if inputs is None else inputs.events,
            'completed_model_arms': list(models), 'retry_allowed': False}
        _write(output / 'failure.json', failure)
        return failure
