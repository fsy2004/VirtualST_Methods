"""Serial fit/export/drop/reload and persistent all-arm prediction sealing."""
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import gc
import json
import time
import math
from .contracts import ARMS
from .persistence import file_hash


def _read_json(path):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 16*1024**2:
        raise ValueError('Saved metadata limit')
    return json.loads(path.read_text(encoding='utf8'))


def _write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True)


def run_study(plan, directory, *, system_factory, fit_cases, held_scenes,
              load_kwargs, truth_provider, common_deadline=math.inf,
              export_reserve_seconds=0.):
    """Factory receives arm, mode, programs, width, seed; provider has no fit access.

    Callers supply pre-bound F-only FitScenes and H-only scenes. The callback
    providing held RNA is invoked only after durable complete seal validation.
    """
    import numpy as np
    from .initialization import initialize_common, state_hash
    from .training import fit
    from .persistence import save, load
    root = Path(directory)
    if math.isnan(common_deadline) or not math.isfinite(export_reserve_seconds) or export_reserve_seconds < 0:
        raise ValueError('Common deadline/export reserve')
    plan.validate()
    if tuple(c.scene.case_id for c in fit_cases) != plan.fit_ids or tuple(c.case_id for c in held_scenes) != plan.held_ids:
        raise ValueError('Exact frozen scene order')
    for scene in [c.scene for c in fit_cases]+list(held_scenes):
        if list(scene.support_ids) != list(plan.identity[scene.case_id]['support_ids']):
            raise ValueError('Support binding')
        with scene.bank._source.lease([scene.case_id]):
            source = scene.bank._source.require_lease(scene.case_id)
            identity = plan.identity[scene.case_id]
            if source.identity != identity['H_identity']:
                raise ValueError('Source image/geometry H identity binding')
            if source.patient_id != identity['patient_id']:
                raise ValueError('Source patient binding')
            metadata = source.metadata
            for key in ('source_id', 'reported_patient_id', 'alias_ids'):
                if key in identity and metadata.get(key) != identity[key]:
                    raise ValueError('Source identity binding: '+key)
    root.mkdir(parents=True, exist_ok=False)
    _write(root/'plan.json', plan.record())
    files, reports, shared = {}, {}, None
    def expired(stage, arm=None, reserve=0.):
        if time.monotonic() < common_deadline-reserve:
            return None
        result = {'status': 'inconclusive_common_deadline', 'stage': stage,
                  'arm': arm, 'truth_consumed': False}
        _write(root/'inconclusive.json', result)
        return result
    for arm, (mode, programs, frozen) in ARMS.items():
        stopped = expired('before_factory', arm, export_reserve_seconds)
        if stopped:
            return stopped
        system = system_factory(arm=arm, mode=mode, programs=programs, width=16, seed=plan.seed)
        if tuple(system.model.spec.genes) != plan.genes or system.model.spec.mode != mode or system.model.spec.programs != programs or system.model.spec.width != 16:
            raise ValueError('Factory arm contract')
        init = initialize_common(system, fit_cases)
        signature = (init['tail_hash'], init['encoder_hash'], init['mean'])
        if shared is None:
            shared = signature
        elif signature != shared:
            raise ValueError('Unmatched common initial state')
        started = time.monotonic()
        fit_deadline = min(started+plan.seconds_per_arm, common_deadline-export_reserve_seconds)
        if started >= fit_deadline:
            stopped = expired('before_fit', arm, export_reserve_seconds)
            if stopped:
                del system
                gc.collect()
                return stopped
        receipt = fit(system, fit_cases, steps=plan.steps, lr=plan.lr,
                      deadline=fit_deadline, frozen_image=frozen)
        receipt.pop('optimizer_state')
        receipt['fit_seconds'] = time.monotonic()-started
        receipt['tail_final_hash'] = state_hash(system.model.tail.state_dict())
        if frozen and receipt['tail_final_hash'] != init['tail_hash']:
            raise ValueError('Frozen image changed')
        provenance = {'arm': arm, 'init': init, 'fit': receipt,
                      'plan_sha256': sha256((root/'plan.json').read_bytes()).hexdigest()}
        save(system, root/arm, provenance=provenance)
        del system
        gc.collect()
        if receipt['status'] != 'complete' or receipt['commits'] != plan.steps:
            _write(root/'inconclusive.json', {'arm': arm, 'fit': receipt, 'truth_consumed': False})
            return {'status': 'inconclusive_partial_fit', 'arm': arm, 'fit': receipt}
        restored = load(root/arm, **load_kwargs)
        for scene in held_scenes:
            stopped = expired('before_prediction', arm)
            if stopped:
                del restored
                gc.collect()
                return stopped
            pred = restored.predict(scene).detach().cpu().numpy()
            path = root/(arm+'__'+scene.case_id+'.npy')
            np.save(path, pred, allow_pickle=False)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
        del restored
        gc.collect()
        reports[arm] = provenance
    stopped = expired('before_prediction_seal')
    if stopped:
        return stopped
    seal = {'schema': 'virtualst.study.predictions.v001', 'files': files,
            'plan_sha256': sha256((root/'plan.json').read_bytes()).hexdigest(), 'reports': reports}
    _write(root/'predictions_sealed.json', seal)
    validate_seal(root)
    stopped = expired('before_truth')
    if stopped:
        return stopped
    # Exclusive persisted marker prevents a restarted workflow from re-opening truth.
    _write(root/'truth_access_started.json', {'once': True})
    truth = truth_provider()
    if set(truth) != set(plan.held_ids):
        raise ValueError('Truth cases')
    truth_files = {}
    for cid in plan.held_ids:
        record = truth[cid]
        if tuple(record['genes']) != plan.genes or list(record['support_ids']) != list(plan.identity[cid]['support_ids']) or record['patient_id'] != plan.identity[cid]['patient_id']:
            raise ValueError('Truth identity')
        for key in ('counts', 'observed'):
            path = root/('truth__'+cid+'__'+key+'.npy')
            np.save(path, record[key], allow_pickle=False)
            truth_files[path.name] = sha256(path.read_bytes()).hexdigest()
    _write(root/'truth_sealed.json', {'files': truth_files})
    if time.monotonic() >= common_deadline:
        result = {'status': 'inconclusive_common_deadline', 'stage': 'after_truth_seal', 'truth_consumed': True}
        _write(root/'inconclusive.json', result)
        return result
    result = score_saved(root)
    _write(root/'scores.json', result)
    return result


def validate_seal(directory):
    import numpy as np
    root = Path(directory)
    plan = _read_json(root/'plan.json')
    seal = _read_json(root/'predictions_sealed.json')
    expected = {arm+'__'+cid+'.npy' for arm in ARMS for cid in plan['held_ids']}
    if set(seal['files']) != expected or seal['plan_sha256'] != sha256((root/'plan.json').read_bytes()).hexdigest():
        raise ValueError('Incomplete prediction seal')
    total_bytes = 0
    for name, digest in seal['files'].items():
        p = root/name
        total_bytes += p.stat().st_size
        if p.stat().st_size > 512*1024**2 or total_bytes > 2*1024**3:
            raise ValueError('Saved prediction byte limit')
        if p.is_symlink() or file_hash(p) != digest:
            raise ValueError('Prediction pin')
    for arm in ARMS:
        from .persistence import preflight
        meta = preflight(root/arm)
        if meta['provenance'] != seal['reports'][arm] or meta['provenance']['plan_sha256'] != seal['plan_sha256']:
            raise ValueError('Model/plan provenance')
        for cid in plan['held_ids']:
            value = np.load(root/(arm+'__'+cid+'.npy'), allow_pickle=False)
            expected_shape = (len(plan['identity'][cid]['support_ids']), len(plan['genes']))
            if value.shape != expected_shape or value.dtype != np.float64 or not np.isfinite(value).all() or (value <= 0).any():
                raise ValueError('Invalid prediction before truth')
    return plan, seal


def score_saved(directory):
    """Saved-only full-panel raw MSE; no model or provider is imported."""
    import numpy as np
    root = Path(directory)
    plan, seal = validate_seal(root)
    truthseal = _read_json(root/'truth_sealed.json')
    expected_truth = {'truth__'+cid+'__'+key+'.npy' for cid in plan['held_ids'] for key in ('counts', 'observed')}
    if set(truthseal) != {'files'} or set(truthseal['files']) != expected_truth:
        raise ValueError('Truth seal inventory')
    total_bytes = 0
    for name, digest in truthseal['files'].items():
        p = root/name
        total_bytes += p.stat().st_size
        if p.stat().st_size > 512*1024**2 or total_bytes > 2*1024**3:
            raise ValueError('Saved truth byte limit')
        if p.is_symlink() or Path(name).name != name or file_hash(p) != digest:
            raise ValueError('Truth pin')
    mse = {arm: {} for arm in ARMS}
    for cid in plan['held_ids']:
        y = np.load(root/('truth__'+cid+'__counts.npy'), allow_pickle=False)
        mask = np.load(root/('truth__'+cid+'__observed.npy'), allow_pickle=False)
        shape = (len(plan['identity'][cid]['support_ids']), len(plan['genes']))
        if y.shape != shape or mask.shape != shape or mask.dtype != np.bool_ or not mask.any() or not np.isfinite(y[mask]).all() or (y[mask] < 0).any() or (y[mask] != np.round(y[mask])).any() or not np.isnan(y[~mask]).all():
            raise ValueError('Truth axes/values')
        for arm in ARMS:
            p = np.load(root/(arm+'__'+cid+'.npy'), allow_pickle=False)
            if p.shape != shape or not np.isfinite(p).all() or (p <= 0).any():
                raise ValueError('Prediction axes/values')
            mse[arm][cid] = float(np.mean((p[mask]-y[mask])**2))
    ref = plan['primary_reference']
    if any(v <= 0 for v in mse[ref].values()):
        raise ValueError('Zero reference MSE; relative primary undefined')
    relative = {a: {c: 1-v/mse[ref][c] for c, v in values.items()} for a, values in mse.items()}
    # Equal cases within patient, patients within source, then sources.
    primary = {}
    for arm, values in relative.items():
        grouped = {}
        for cid, value in values.items():
            identity = plan['identity'][cid]
            grouped.setdefault(identity['source_id'], {}).setdefault(identity['patient_id'], []).append(value)
        primary[arm] = float(np.mean([np.mean([np.mean(v) for v in patients.values()]) for patients in grouped.values()]))
    return {'raw_mse': mse, 'case_relative_improvement': relative,
            'source_patient_equal_mean_case_relative_improvement': primary,
            'primary_reference': ref, 'adaptive_cases': True,
            'cost': {a: r['fit'] for a, r in seal['reports'].items()}}
