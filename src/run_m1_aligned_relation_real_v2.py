"""One NEW carded adaptive aligned-relation comparison; import is metadata-only.

Actual scientific input requires an external root release of the exact new card.
No old reader/validator/card is invoked. Fit boundaries and full field inference
are explicit, and candidate futility leaves fresh controls unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
KIND = 'M1_ALIGNED_RELATION_REAL_V1'
PATIENTS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
PRIMARY_PATIENTS = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
CANDIDATE = 'ALIGNED28'
ROW = 'AUDITED_TUNED_ROW'
FRESH = ('NATIVE28', 'EDGE_GAUSSIAN_FINITE', 'NEIGHBOR_GLOBAL_NATIVE_FINITE')
MENU = (.01, .1)
SCALE = 5000.


def contained(path):
    result = pathlib.Path(path)
    if not result.is_absolute():
        result = ROOT / result
    result = result.resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError('Path escapes sole repository')
    return result


def digest(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(w) for w in v]
    if hasattr(v, 'tolist'):
        return v.tolist()
    return v


def save(path, value):
    pathlib.Path(path).write_text(json.dumps(jsonable(value), indent=2,
                                           allow_nan=False)+'\n', encoding='utf-8')


def validate_release(release_arg):
    """Opaque byte/metadata checks only, before imports or exclusive invocation."""
    release_path = contained(release_arg)
    release = json.loads(release_path.read_text(encoding='utf-8-sig'))
    if (release['kind'] != 'ALIGNED_RELATION_NEW_CARD_RELEASE_V1' or
            release['root_scientific_release'] is not True or
            release['invocations_max'] != 1 or release['scientific_retries'] != 0):
        raise ValueError('An explicit root release of the new card is required')
    pin = release['card']
    path = contained(pin['path'])
    if path.stat().st_size != pin['bytes'] or digest(path) != pin['sha256']:
        raise ValueError('Externally released new card changed')
    card = json.loads(path.read_text(encoding='utf-8-sig'))
    if (card['kind'] != 'ALIGNED_RELATION_NEW_CARD_RELEASE_V1' or
            card['experiment_kind'] != KIND or card['payload_release'] is not True or
            card['invocations_max'] != 1 or card['scientific_retries'] != 0 or
            tuple(card['patients']) != PATIENTS or
            tuple(card['primary_patients']) != PRIMARY_PATIENTS or
            tuple(card['lambda_menu']) != MENU or card['candidate'] != CANDIDATE or
            tuple(card['required_rivals']) != (ROW,)+FRESH or
            card['fit_attempt_cap'] != 103 or card['baseline_fit_attempt_cap'] != 15 or
            card['correction_fit_attempt_cap'] != 88 or
            card['gate'] != {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6}):
        raise ValueError('Fixed new roles/menu/fit schedule/gate changed')
    mandatory_sources = {'src/run_m1_aligned_relation_real_v2.py',
                         'src/m1_aligned_relation_v2.py',
                         'src/m1_aligned_relation_data_v1.py',
                         'protocols/M1_ALIGNED_RELATION_DEVELOPMENT_v001.md',
                         'PLAN.md', 'USER_RESEARCH_PROMPT.md'}
    if not mandatory_sources.issubset(card['source_byte_locks']):
        raise ValueError('Mandatory new source locks missing')
    for prefix in ('source', 'input'):
        if card[prefix+'_locks'] != {name: lock['sha256'] for name, lock in
                                     card[prefix+'_byte_locks'].items()}:
            raise ValueError('Adapter SHA locks and opaque byte locks disagree')
    validation = {'opaque_source_files': 0, 'opaque_input_files': 0,
                  'opaque_source_bytes': 0, 'opaque_input_bytes': 0,
                  'JSON_metadata_parses': 3}
    for table, prefix in (('source_byte_locks', 'source'), ('input_byte_locks', 'input')):
        for name, lock in card[table].items():
            item = contained(name)
            if item.stat().st_size != lock['bytes'] or digest(item) != lock['sha256']:
                raise ValueError('New card byte lock mismatch: '+name)
            validation['opaque_'+prefix+'_files'] += 1
            validation['opaque_'+prefix+'_bytes'] += lock['bytes']
    contract_path = contained(card['data_contract'])
    if card['data_contract'] not in card['source_byte_locks']:
        raise ValueError('New data contract file must itself be source-locked')
    contract = json.loads(contract_path.read_text(encoding='utf-8-sig'))
    canonical = hashlib.sha256(json.dumps(contract, sort_keys=True,
                                         separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    if canonical != card['data_contract_sha256']:
        raise ValueError('New canonical role-aware data contract changed')
    for name in ('wall_cap_seconds', 'cpu_cap_seconds', 'memory_cap_bytes', 'output_cap_bytes'):
        if not isinstance(card[name], (int, float)) or card[name] <= 0:
            raise ValueError('Source/resource accepted positive stopping caps required')
    if (card['processes_max'] != 1 or card['native_threads_max'] != 1 or
            not isinstance(card['numerical_call_caps'], dict) or
            not card['numerical_call_caps']):
        raise ValueError('New observable counter/thread contract missing')
    out = contained(card['output_dir'])
    if out != ROOT/'experiments'/KIND/'run01':
        raise ValueError('Only the single new scientific output allowed')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Existing output means no retry or replay')
    return release_path, release, path, card, contract, out, validation


def tuner_for(held):
    if held not in PATIENTS:
        raise ValueError('Unknown held patient')
    return 'B1' if held == 'A1' else 'A1'


def roles_for(held):
    tuner = tuner_for(held)
    return (tuple(p for p in PATIENTS if p not in (held, tuner)),
            tuple(p for p in PATIENTS if p != held), tuner)


def model_key(fitting, arm, ridge_lambda):
    value = {'fit_ids': sorted(fitting), 'arm': arm, 'lambda': ridge_lambda}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def observation(report):
    if not report['available']:
        return None
    value = report['observation']['relative_depth_gradient']
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('Required fixed measured report missing')
    return float(value)


def score_packet(packet, image, report, np):
    if packet.get('status') != 'CERTIFIED_FINITE_FIELD':
        raise ValueError('Only a certified finite prediction is scoreable')
    if packet['patient'] != image['patient'] or tuple(packet['native_ids']) != tuple(image['native_ids']):
        raise ValueError('Native field patient/order changed')
    raw = np.asarray(packet['raw_field'], dtype=float)
    field = np.asarray(packet['clipped_field'], dtype=float)
    if (raw.shape != (len(image['native_ids']),) or field.shape != raw.shape or
            not np.isfinite(raw).all() or not np.isfinite(field).all() or
            not np.array_equal(field, np.clip(raw, 0, 1))):
        raise ValueError('Complete finite raw/once-clipped field required')
    observed = observation(report)
    if observed is None:
        return {'available': False, 'native_field_available': True,
                'prediction_available': report['operator'] is not None,
                'reason': 'FROZEN_DATA_DEFINED_PRIMARY_UNAVAILABLE'}
    a = np.asarray(report['operator'], dtype=float)
    if a.shape != raw.shape or not np.isfinite(a).all():
        raise ValueError('Frozen operator shape/nonfinite changed')
    pred, raw_pred = SCALE*float(a@field), SCALE*float(a@raw)
    return {'available': True, 'native_field_available': True,
            'predicted_gradient': pred, 'observed_gradient': observed,
            'squared_error': float((pred-observed)**2),
            'raw_field_diagnostic': {'predicted_gradient': raw_pred,
                                     'squared_error': float((raw_pred-observed)**2),
                                     'outside_fraction_rows': int(np.sum((raw < 0)|(raw > 1)))}}


def evaluate_gate(rows, rivals):
    available = tuple(p for p in rows if rows[p]['data_available'])
    if tuple(rows) != PATIENTS or available != PRIMARY_PATIENTS:
        raise ValueError('Fixed all8/primary6 measurement set changed')
    missing = [(p, arm) for p in PRIMARY_PATIENTS for arm in (CANDIDATE,)+tuple(rivals)
               if not rows[p]['arms'].get(arm, {}).get('available')]
    if missing:
        return {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY', 'missing': missing}
    candidate = [rows[p]['arms'][CANDIDATE]['squared_error'] for p in PRIMARY_PATIENTS]
    if any(not math.isfinite(v) or v < 0 for v in candidate):
        raise ValueError('Invalid candidate loss')
    c = sum(candidate)/6
    comparisons = {}
    for arm in rivals:
        rival = [rows[p]['arms'][arm]['squared_error'] for p in PRIMARY_PATIENTS]
        if any(not math.isfinite(v) or v < 0 for v in rival):
            raise ValueError('Invalid rival loss')
        mean = sum(rival)/6
        wins = sum(a < b for a, b in zip(candidate, rival))
        comparisons[arm] = {'candidate_mse': c, 'rival_mse': mean,
                            'patient_differences': [a-b for a, b in zip(candidate, rival)],
                            'relative_mse_gain': (mean-c)/mean if mean > 0 else None,
                            'strict_wins': wins, 'passed': bool(mean > 0 and c < mean and
                                                              c <= .9*mean and wins >= 4)}
    passed = all(v['passed'] for v in comparisons.values())
    return {'passed': passed, 'decision': 'ADAPTIVE_ONE_SOURCE_SIGNAL' if passed else 'STOP_ABSORBED_ADAPTIVE',
            'patients': PRIMARY_PATIENTS, 'comparisons': comparisons,
            'inference': 'Adaptive finite estimator screen; no calibration/confirmation/cause/physical cost/fullN3.'}


class Engine:
    def __init__(self, out, guard, learner, provider, np, counters):
        self.out, self.guard, self.learner, self.provider = out, guard, learner, provider
        self.np, self.counters = np, counters
        self.preparations, self.models, self.selected = {}, {}, {}
        self.prep_journal, self.fit_journal, self.prediction_journal, self.selections = [], [], [], []
        (self.out/'models').mkdir(exist_ok=True)
        (self.out/'fields').mkdir(exist_ok=True)

    def checkpoint(self):
        save(self.out/'engine_journal.json', {'preparations': self.prep_journal,
                                             'fits': self.fit_journal,
                                             'predictions': self.prediction_journal,
                                             'selections': self.selections,
                                             'learner_counters': dict(self.counters)})

    def failed_diagnostics(self, key, value):
        """Keep numerical diagnostic arrays local, with metadata-only journals."""
        arrays = {}

        def split(item, name):
            if isinstance(item, self.np.ndarray):
                field = name.replace('.', '__')
                arrays[field] = item
                return {'saved_array': field, 'shape': item.shape, 'dtype': str(item.dtype)}
            if isinstance(item, dict):
                return {str(k): split(v, name+'.'+str(k)) for k, v in item.items()}
            if isinstance(item, (tuple, list)):
                return [split(v, name+'.'+str(i)) for i, v in enumerate(item)]
            scalar = jsonable(item)
            if isinstance(scalar, float) and not math.isfinite(scalar):
                return {'nonfinite_diagnostic': repr(scalar)}
            return scalar

        metadata = split(value, 'diagnostics')
        if arrays:
            filename = key+'_diagnostic_arrays.npz'
            self.np.savez_compressed(self.out/'models'/filename, **arrays)
            return {'metadata': metadata, 'array_file': 'models/'+filename,
                    'array_names': tuple(arrays)}
        return {'metadata': metadata, 'array_file': None, 'array_names': ()}

    def preparation(self, fitting):
        fitting = tuple(fitting)
        if fitting in self.preparations:
            return self.preparations[fitting]
        row = {'fit_ids': fitting, 'status': 'ATTEMPTED'}
        self.prep_journal.append(row)
        self.checkpoint()
        self.guard()
        try:
            images = {p: self.provider.image(p) for p in fitting}
            truth = self.provider.fit_truth(fitting)
            result = self.learner.prepare(images, truth, fitting, self.counters)
            self.preparations[fitting] = result
            row['status'] = 'ACCEPTED'
            self.checkpoint()
            self.guard()
            return result
        except Exception as exc:
            row.update(status='FAILED_UNCERTAIN', error=repr(exc))
            if hasattr(exc, 'diagnostics'):
                row['diagnostics'] = self.failed_diagnostics('baseline_'+model_key(fitting, 'BASELINE', .01),
                                                             exc.diagnostics)
                row['failed_vector'] = ('AVAILABLE_FAILED_COEFFICIENT_SAVED' if
                    any(name.endswith('__coefficient') for name in row['diagnostics']['array_names'])
                    else 'NOT_AVAILABLE_FROM_EXCEPTION')
            self.checkpoint()
            raise

    def model(self, fitting, arm, ridge_lambda):
        key = model_key(fitting, arm, ridge_lambda)
        if key in self.models:
            return key, self.models[key]
        prep = self.preparation(fitting)
        row = {'key': key, 'fit_ids': fitting, 'arm': arm, 'lambda': ridge_lambda,
               'status': 'ATTEMPTED'}
        self.fit_journal.append(row)
        self.checkpoint()
        self.guard()
        try:
            model = self.learner.fit(prep, arm, ridge_lambda, self.counters)
            state = self.learner.model_state(model)
            self.np.savez_compressed(self.out/'models'/(key+'.npz'), **state['arrays'])
            save(self.out/'models'/(key+'.json'), state['metadata'])
            self.models[key] = model
            row['status'] = 'ACCEPTED'
            self.checkpoint()
            self.guard()
            return key, model
        except Exception as exc:
            # Available exception diagnostics are saved without re-fitting or
            # reconstructing a failed coefficient. Absent values stay absent.
            row.update(status='FAILED_UNCERTAIN', error=repr(exc),
                       failed_vector='NOT_AVAILABLE_FROM_EXCEPTION')
            for name in ('diagnostics', 'failed_state'):
                if hasattr(exc, name):
                    value = getattr(exc, name)
                    if name == 'failed_state' and isinstance(value, dict) and 'arrays' in value:
                        self.np.savez_compressed(self.out/'models'/(key+'_failed.npz'), **value['arrays'])
                        save(self.out/'models'/(key+'_failed.json'),
                             self.failed_diagnostics(key+'_failed_metadata', value.get('metadata', {})))
                        row['failed_vector'] = 'AVAILABLE_FAILED_STATE_SAVED'
                    else:
                        row[name] = self.failed_diagnostics(key, value)
                        if any(n.endswith('__coefficient') for n in row[name]['array_names']):
                            row['failed_vector'] = 'AVAILABLE_FAILED_COEFFICIENT_SAVED'
            self.checkpoint()
            raise

    def predict_score(self, key, model, recipient, purpose):
        row = {'key': key, 'recipient': recipient, 'purpose': purpose, 'status': 'ATTEMPTED'}
        self.prediction_journal.append(row)
        self.checkpoint()
        self.guard()
        image = self.provider.image(recipient)
        packet = self.learner.predict(model, image, self.counters)
        score = score_packet(packet, image, self.provider.report(recipient), self.np)
        filename = f'{key}_{recipient}_{purpose}.npz'
        self.np.savez_compressed(self.out/'fields'/filename,
                                raw_field=packet['raw_field'], clipped_field=packet['clipped_field'],
                                native_ids=self.np.asarray(packet['native_ids']))
        row.update(status='ACCEPTED', score=score, file='fields/'+filename)
        self.checkpoint()
        self.guard()
        return score

    def select(self, held, arm):
        if (held, arm) in self.selected:
            return self.selected[(held, arm)]
        inner, outer, tuner = roles_for(held)
        self.provider.tuner_truth(held)
        trials = []
        for ridge_lambda in MENU:
            key, model = self.model(inner, arm, ridge_lambda)
            score = self.predict_score(key, model, tuner, 'TUNER')
            if not score['available']:
                raise ValueError('Fixed tuner report unavailable')
            trials.append({'lambda': ridge_lambda, 'key': key, 'score': score})
        selected = min(range(len(trials)), key=lambda i: trials[i]['score']['squared_error'])
        ridge_lambda = trials[selected]['lambda']
        selection = {'held': held, 'arm': arm, 'inner': inner, 'outer': outer,
                     'tuner': tuner, 'trials': trials, 'selected_slot': selected,
                     'selected_lambda': ridge_lambda, 'tie_rule': 'FIRST_EXACT_MINIMUM',
                     'status': 'SELECTED_BEFORE_OUTER_LABEL_SCORE'}
        self.selections.append(selection)
        self.checkpoint()
        key, model = self.model(outer, arm, ridge_lambda)
        # The explicit evaluation truth is validated by the data provider; it
        # is never passed into prepare/fit/predict for this held field.
        self.provider.evaluation_truth(held)
        result = self.predict_score(key, model, held, 'HELD')
        selection.update(status='HELD_FIELD_ACCEPTED', outer_key=key)
        self.selected[(held, arm)] = result
        self.checkpoint()
        self.guard()
        return result


def run(release_arg):
    release_path, release, path, card, contract, out, validation = validate_release(release_arg)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as f:
        json.dump({'release_sha256': digest(release_path), 'card_sha256': digest(path),
                   'started_utc': datetime.now(timezone.utc).isoformat(),
                   'invocations': 1, 'scientific_retries': 0}, f)
    started, cpu_started = time.monotonic(), time.process_time()
    provider = engine = proc = None
    rows, counters = {}, {}
    sampled, peak = 0, None

    def counts():
        value = dict(counters)
        if provider is not None:
            value.update({'data_'+k: v for k, v in provider.stats()['counters'].items()
                          if type(v) is int})
        if engine is not None:
            value.update(preparations=len(engine.prep_journal), correction_attempts=len(engine.fit_journal),
                         prediction_attempts=len(engine.prediction_journal), outer_selections=len(engine.selections))
        return value

    def guard():
        nonlocal sampled, peak
        if proc is not None:
            mem = proc.memory_info()
            sampled = max(sampled, mem.rss)
            reported = getattr(mem, 'peak_wset', None)
            if reported is not None:
                peak = max(peak or 0, reported)
        if (time.monotonic()-started > card['wall_cap_seconds'] or
                time.process_time()-cpu_started > card['cpu_cap_seconds'] or
                max(sampled, peak or 0) > card['memory_cap_bytes']):
            raise RuntimeError('New real stopping cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > card['output_cap_bytes']:
            raise RuntimeError('New real output stopping cap exceeded')
        current = counts()
        for name, cap in card['numerical_call_caps'].items():
            if current.get(name, 0) > cap:
                raise RuntimeError('New real numerical stopping cap exceeded: '+name)
        for name, cap in (('callbacks_started', 103), ('baseline_fit_callbacks', 15),
                          ('correction_fit_callbacks', 88)):
            if current.get(name, 0) > cap:
                raise RuntimeError('New finite fit schedule exceeded: '+name)

    def manifest():
        files = {p.relative_to(ROOT).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                 for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'}
        save(out/'output_manifest.json', {'files': files,
                                         'bytes_without_manifest': sum(v['bytes'] for v in files.values())})

    def finish(status, result):
        if engine is not None:
            engine.checkpoint()
        if provider is not None:
            save(out/'data_journal.json', provider.stats())
        save(out/'patient_losses.json', rows)
        try:
            guard()
        except Exception as exc:
            status = 'CLOSED_COMPUTATION_UNCERTAINTY'
            result.update(final_resource_error=repr(exc),
                          gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
        result.update(status=status, release_sha256=digest(release_path), card_sha256=digest(path),
                      wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu_started,
                      OS_peak_memory_bytes=peak, sampled_RSS_bytes=sampled,
                      counts=counts(), opaque_preflight=validation,
                      unused_fit_allowance=max(0, 103-counters.get('callbacks_started', 0)),
                      unused_status='CLOSED_NO_RETRY',
                      inference='One adaptive HER2ST source; independence/pretraining unresolved; no calibrated risk/confirmation/physical cost/fullN3.',
                      coverage_limits=['Source-level algebra counters do not exhaust internal BLAS/LAPACK floating work.',
                                       'Synchronous steps checked before/after; a native operation may overshoot before the next cap check.',
                                       'OS peak remains NULL when unavailable; RSS samples separate.',
                                       'Opaque card validation is recorded separately from reader payload/role events.'])
        save(out/'summary.json', result)
        manifest()
        try:
            guard()
        except Exception as exc:
            result.update(status='CLOSED_COMPUTATION_UNCERTAINTY', final_egress_error=repr(exc),
                          gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
            save(out/'summary.json', result)
            manifest()
        print(json.dumps(jsonable(result), allow_nan=False))
        return result

    try:
        import numpy as np
        import psutil
        from threadpoolctl import threadpool_limits, threadpool_info
        proc = psutil.Process()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src import m1_aligned_relation_v2 as learner
        from src.m1_aligned_relation_data_v1 import AlignedRelationData
        with threadpool_limits(limits=1):
            if any(pool['num_threads'] != 1 for pool in threadpool_info()):
                raise RuntimeError('One native thread required')
            provider = AlignedRelationData(ROOT, contract, release=release, ledger={})
            for held in PATIENTS:
                provider.evaluation_truth(held)
                image, report = provider.image(held), provider.report(held)
                field = provider.row_field(held)
                row_packet = {'patient': held, 'native_ids': image['native_ids'],
                              'raw_field': field, 'clipped_field': field,
                              'status': 'CERTIFIED_FINITE_FIELD'}
                score = score_packet(row_packet, image, report, np)
                rows[held] = {'data_available': report['available'], 'arms': {ROW: score}}
                guard()
            mean_row = sum(rows[p]['arms'][ROW]['squared_error'] for p in PRIMARY_PATIENTS)/6
            if abs(mean_row-.23006225293258906) > 1e-14:
                raise ValueError('Immutable audited ROW floor changed')
            engine = Engine(out, guard, learner, provider, np, counters)
            for held in PATIENTS:
                rows[held]['arms'][CANDIDATE] = engine.select(held, CANDIDATE)
                save(out/'patient_losses.json', rows)
                guard()
            necessary = evaluate_gate(rows, (ROW,))
            if not necessary['passed']:
                for row in rows.values():
                    for arm in FRESH:
                        row['arms'][arm] = {'available': False, 'status': 'NOT_COMPUTED_UNKNOWN'}
                if necessary['decision'] == 'UNCERTAIN_COMPUTATION_NOT_EFFICACY':
                    return finish('CLOSED_COMPUTATION_UNCERTAINTY', {'gate': necessary,
                                                                    'fresh_controls': 'NOT_COMPUTED_UNKNOWN',
                                                                    'full_comparison': False})
                necessary['decision'] = 'STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE'
                return finish('CLOSED_ADAPTIVE_FUTILITY', {'gate': necessary,
                                                          'fresh_controls': 'NOT_COMPUTED_UNKNOWN',
                                                          'full_comparison': False})
            for arm in FRESH:
                for held in PATIENTS:
                    rows[held]['arms'][arm] = engine.select(held, arm)
                    save(out/'patient_losses.json', rows)
                    guard()
            return finish('CLOSED_ADAPTIVE_COMPARISON', {'gate': evaluate_gate(rows, (ROW,)+FRESH),
                                                       'full_comparison': True})
    except Exception as exc:
        return finish('CLOSED_COMPUTATION_UNCERTAINTY',
                      {'error': repr(exc), 'traceback': traceback.format_exc(),
                       'gate': {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'}})


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('One exact external NEW root release path required')
    result = run(sys.argv[1])
    raise SystemExit(1 if result['status'] == 'CLOSED_COMPUTATION_UNCERTAINTY' else 0)
