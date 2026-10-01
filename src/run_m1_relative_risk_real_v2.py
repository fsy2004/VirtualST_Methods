"""One prospective patient-relative correction invocation; root evaluator.

No fitting or input opening occurs on import. Saved historical ROW losses are
an immutable necessary gate, not an additional fit or a new control result.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import time
import traceback
import sys
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_her2st_encoder import ROOT, digest
from src.run_m1_soft_reference_real import save, jsonable

CANDIDATE = 'RELATIVE_REPORT_DRO'
MEAN = 'MEAN_TRUST_CORRECTION'
ABSOLUTE = 'ABSOLUTE_REPORT_DRO'
SHRUNK = 'CONTINUOUS_SHRUNK_MEAN'
OLD_ROW = 'AUDITED_TUNED_ROW'
PRIMARY = (OLD_ROW, MEAN, SHRUNK, ABSOLUTE)
VALID = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
ROBUST_MENU = ((.01, .1), (.01, 1.), (1., .1), (1., 1.))
MEAN_MENU = ((.001, 1.), (.01, 1.), (.1, 1.), (1., 1.))


def model_key(fitting, arm, config):
    signature = {'fitting': sorted(fitting), 'arm': arm,
                 'lambda': float(config[0]), 'tau': 1. if arm == MEAN else float(config[1])}
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24], signature


def exact_shrink(baseline, delta, operator, observed_fraction):
    """Exact one-dimensional piecewise-clipped line minimizer.

    The report is affine between all clipping events. An event sweep uses
    O(n log n) time, no RNA-derived feature, and smallest-alpha mathematical
    ties. Return the actual deployed field for independent score arithmetic.
    """
    b, d, a = [np.asarray(x, float) for x in (baseline, delta, operator)]
    if (b.ndim != 1 or b.shape != d.shape or b.shape != a.shape or
        not np.isfinite(b).all() or not np.isfinite(d).all() or
        not np.isfinite(a).all() or np.any(b < 0) or np.any(b > 1) or
        not np.isfinite(observed_fraction)):
        raise ValueError('Finite complete clipped baseline, delta, and report required')
    events = {}
    for i in np.flatnonzero(d):
        for boundary in (0., 1.):
            x = float((boundary - b[i]) / d[i])
            if 0 < x < 1:
                entering = (d[i] > 0 and boundary == 0) or (d[i] < 0 and boundary == 1)
                events[x] = events.get(x, 0.) + float(a[i]*d[i])*(1 if entering else -1)
    active = ((b > 0) & (b < 1)) | ((b == 0) & (d > 0)) | ((b == 1) & (d < 0))
    slope = float(a[active] @ d[active])
    value = float(a @ b)
    best = ((value-observed_fraction)**2, 0.)
    left = 0.; evaluations = 1
    for right in sorted(events) + [1.]:
        if slope != 0:
            root = left + (observed_fraction-value)/slope
            if left <= root <= right:
                # Interior line roots have exactly zero mathematical loss;
                # arithmetic reevaluation is retained separately below.
                option = (0., float(root)); evaluations += 1
                if option < best: best = option
        value += slope*(right-left)
        option = ((value-observed_fraction)**2, float(right)); evaluations += 1
        if option < best: best = option
        slope += events.get(right, 0.)
        left = right
    alpha = best[1]
    field = np.clip(b+alpha*d, 0, 1)
    actual_loss = float((a@field-observed_fraction)**2)
    return {'alpha': alpha, 'field': field, 'fraction_squared_error': actual_loss,
            'analytic_fraction_squared_error': float(best[0]),
            'breakpoints': len(events)+2, 'intervals': len(events)+1,
            'scalar_evaluations': evaluations,
            'tie_rule': 'smallest_alpha_among_mathematical_minimizers'}


def score_prediction(packet, image, truth):
    field = np.asarray(packet['field'], float)
    raw = np.asarray(packet['unclipped_field'], float)
    if (field.shape != (len(image.embeddings),) or raw.shape != field.shape or
        not np.isfinite(field).all() or not np.isfinite(raw).all() or
        np.any(field < 0) or np.any(field > 1) or
        not np.array_equal(field, np.clip(raw, 0, 1))):
        raise ValueError('Full raw and once-clipped finite native field required')
    a = image.operator
    if not truth.primary_available:
        return {'available': False, 'reason': 'data_defined_primary_unavailable',
                'prediction_available': a is not None, 'native_field_available': True}
    support = image.anchored_tumor & image.count_present
    if (a is None or truth.operator is None or not np.array_equal(a, truth.operator) or
        not truth.valid_native[support].all() or not np.isfinite(truth.fraction[support]).all()):
        raise ValueError('Entire unchanged required support must be valid')
    obs = 5000.*float(a[support] @ truth.fraction[support])
    pred = 5000.*float(a @ field)
    raw_pred = 5000.*float(a @ raw)
    return {'available': True, 'prediction_available': True, 'native_field_available': True,
            'predicted_gradient': pred, 'observed_gradient': obs,
            'squared_error': float((pred-obs)**2),
            'raw_fitting_field_diagnostic': {'predicted_gradient': raw_pred,
                'squared_error': float((raw_pred-obs)**2),
                'outside_fraction_rows': int(np.sum((raw < 0) | (raw > 1)))}}


def evaluate_gate(rows, rivals):
    available = tuple(p for p, row in rows.items() if row['data_available'])
    if available != VALID:
        raise ValueError('Fixed six-patient measurement set changed')
    missing = [(p, arm) for p in VALID for arm in (CANDIDATE,)+tuple(rivals)
               if not rows[p]['arms'].get(arm, {}).get('available')]
    if missing:
        return {'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY', 'passed': False, 'missing': missing}
    candidate = np.array([rows[p]['arms'][CANDIDATE]['squared_error'] for p in VALID])
    if not np.isfinite(candidate).all() or np.any(candidate < 0):
        raise ValueError('Invalid candidate loss')
    comparisons = {}
    for arm in rivals:
        rival = np.array([rows[p]['arms'][arm]['squared_error'] for p in VALID])
        if not np.isfinite(rival).all() or np.any(rival < 0): raise ValueError('Invalid rival loss')
        c, r = float(candidate.mean()), float(rival.mean())
        wins = int(np.sum(candidate < rival))
        comparisons[arm] = {'candidate_mse': c, 'rival_mse': r,
            'candidate_minus_rival_patient_losses': (candidate-rival).tolist(),
            'mean_difference': c-r, 'relative_mse_gain': (r-c)/r if r > 0 else None,
            'strict_wins': wins, 'required_wins': 4,
            'passed': bool(r > 0 and c < r and c <= .9*r and wins >= 4)}
    passed = all(x['passed'] for x in comparisons.values())
    return {'decision': 'ADAPTIVE_ONE_SOURCE_SIGNAL' if passed else 'STOP_ABSORBED_ADAPTIVE',
            'passed': passed, 'patients': list(VALID), 'comparisons': comparisons,
            'inference': 'Pragmatic finite adaptive development gate; no calibration, confirmation or biological MID.'}


def _snapshot(path, payload):
    arrays, metadata = {}, {}
    for name, value in payload.items():
        if isinstance(value, np.ndarray): arrays[name] = value
        elif name in ('coef', 'feature_mean', 'feature_sd') and isinstance(value, list):
            arrays[name] = np.asarray(value, float)
        else: metadata[name] = value
    np.savez_compressed(path, **arrays)
    save(Path(path).with_suffix('.json'), metadata)


class Engine:
    """Exact-F shared caches with attempts recorded before each fit."""
    def __init__(self, images, truths, out, guard, learner, provider):
        self.images, self.truths, self.out, self.guard = images, truths, Path(out), guard
        self.learner, self.baseline = learner, provider
        self.preps, self.models, self.predictions = {}, {}, {}
        self.baseline_packets = {}
        self.prep_journal, self.fit_journal, self.prediction_journal = [], [], []
        self.selections, self.shrink_journal = [], []

    def checkpoint(self):
        save(self.out/'correction_journal.json', {'preparations': self.prep_journal,
            'fits': self.fit_journal, 'predictions': self.prediction_journal,
            'selections': self.selections, 'shrink': self.shrink_journal})

    def baseline_packet(self, fitting, recipient):
        key = (tuple(sorted(fitting)), recipient)
        if key not in self.baseline_packets:
            self.baseline_packets[key] = self.baseline.predict(key[0], recipient)
        return self.baseline_packets[key]

    def prep(self, fitting):
        key = tuple(sorted(fitting))
        if key not in self.preps:
            fields = self.baseline.crossfit(key)
            row = {'fitting': list(key), 'status': 'STARTED'}
            self.prep_journal.append(row); self.checkpoint(); self.guard()
            try:
                prep = self.learner.prepare_fitting({p:self.images[p] for p in key},
                    {p:self.truths[p] for p in key}, fields)
                self.preps[key] = prep
                row['status'] = 'ACCEPTED'
                stats = {name:getattr(prep, name) for name in
                         ('H', 'h', 'N0', 'T', 'r', 'sigma', 'c_F', 'patients', 'report_patients', 'native_counts')}
                stats.update(feature_mean=prep.feature_map.mean, feature_sd=prep.feature_map.sd)
                _snapshot(self.out/('statistics_'+hashlib.sha256('|'.join(key).encode()).hexdigest()[:16]+'.npz'), stats)
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc)); self.checkpoint(); raise
            self.checkpoint(); self.guard()
        return self.preps[key]

    def model(self, fitting, arm, config):
        key, sig = model_key(fitting, arm, config)
        if key not in self.models:
            prep = self.prep(fitting)
            row = {'key': key, **sig, 'status': 'STARTED'}
            self.fit_journal.append(row); self.checkpoint(); self.guard()
            try:
                model = self.learner.fit_correction(prep, arm, config[0], None if arm == MEAN else config[1])
                diagnostics = getattr(model, 'diagnostics', {})
                row['diagnostics'] = diagnostics
                if getattr(model, 'status', 'UNKNOWN') not in ('CONVERGED', 'ACCEPTED', 'ZERO_CORRECTION'):
                    raise RuntimeError('Configured correction lacks accepted fresh certificate')
                row['status'] = 'CONVERGED'
                self.models[key] = model
                _snapshot(self.out/('model_'+key+'.npz'), self.learner.model_snapshot(model))
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc))
                if hasattr(exc, 'diagnostics'): row['diagnostics'] = exc.diagnostics
                self.checkpoint(); raise
            self.checkpoint(); self.guard()
        return key, self.models[key]

    def predict(self, fitting, arm, config, recipient, alpha=1.):
        key, model = self.model(fitting, arm, config)
        pkey = (key, recipient, float(alpha))
        if pkey not in self.predictions:
            baseline = self.baseline_packet(fitting, recipient)
            row = {'model': key, 'recipient': recipient, 'alpha': float(alpha), 'status': 'STARTED'}
            self.prediction_journal.append(row); self.checkpoint(); self.guard()
            try:
                packet = self.learner.predict_correction(model, self.images[recipient], baseline, alpha)
                self.predictions[pkey] = packet
                row['status'] = 'ACCEPTED'
                suffix = hashlib.sha256(repr(pkey).encode()).hexdigest()[:20]
                _snapshot(self.out/('prediction_'+suffix+'.npz'), packet)
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc)); self.checkpoint(); raise
            self.checkpoint(); self.guard()
        return self.predictions[pkey]

    def select(self, held, arm):
        tuner = 'B1' if held == 'A1' else 'A1'
        inner = tuple(p for p in self.images if p not in (held, tuner))
        outer = tuple(p for p in self.images if p != held)
        fit_arm = MEAN if arm == SHRUNK else arm
        menu = MEAN_MENU if fit_arm == MEAN else ROBUST_MENU
        options = []
        for config in menu:
            packet = self.predict(inner, fit_arm, config, tuner)
            alpha = 1.
            if arm == SHRUNK:
                baseline = self.baseline_packet(inner, tuner)['field']
                delta = np.asarray(packet['unclipped_field'])-baseline
                truth = self.truths[tuner]; image = self.images[tuner]
                if not truth.primary_available: raise ValueError('Registered tuner report unavailable')
                support = image.anchored_tumor & image.count_present
                target = float(image.operator[support]@truth.fraction[support])
                shrink = exact_shrink(baseline, delta, image.operator, target)
                alpha = shrink['alpha']
                self.shrink_journal.append({'held': held, 'tuner': tuner, 'lambda': config[0],
                    **{k:v for k,v in shrink.items() if k != 'field'}})
                raw = baseline+alpha*delta
                packet = {**packet, 'field': shrink['field'], 'unclipped_field': raw}
            score = score_prediction(packet, self.images[tuner], self.truths[tuner])
            options.append({'lambda': config[0], 'tau': config[1], 'alpha': alpha, 'score': score})
        chosen = min(range(len(options)), key=lambda j: (options[j]['score']['squared_error'], j))
        selected = options[chosen]
        row = {'held': held, 'tuner': tuner, 'arm': arm, 'inner': list(inner), 'outer': list(outer),
            'selected_index': chosen, 'options': options, 'selected': selected}
        self.selections.append(row); self.checkpoint(); self.guard()
        packet = self.predict(outer, fit_arm, menu[chosen], held, selected['alpha'])
        return score_prediction(packet, self.images[held], self.truths[held])


def run(card_arg):
    from src import m1_relative_risk_learner_v2 as learner
    from src.m1_relative_risk_data import validate_card, load_images, load_truths, BaselineProvider
    card_path, card = validate_card(card_arg)
    out = ROOT/card['output_dir']; out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as handle:
        json.dump({'card_sha256': digest(card_path), 'started_utc': datetime.now(timezone.utc).isoformat()}, handle)
    started, cpu = time.monotonic(), time.process_time()
    proc = psutil.Process(); sampled = 0; engine = provider = None
    baseline_events = []; rows = {}

    def counts():
        result = {} if provider is None else provider.stats()
        if engine is not None:
            result.update(correction_preparations=len(engine.prep_journal),
                correction_fits=len(engine.fit_journal), correction_predictions=len(engine.prediction_journal),
                outer_selections=len(engine.selections), scalar_optimizations=len(engine.shrink_journal),
                scalar_evaluations=sum(x['scalar_evaluations'] for x in engine.shrink_journal),
                scalar_intervals=sum(x['intervals'] for x in engine.shrink_journal))
            for row in engine.fit_journal:
                for k, v in row.get('diagnostics', {}).get('counters', {}).items():
                    result['correction_'+k] = result.get('correction_'+k, 0)+int(v)
        result['total_supervised_fit_attempts'] = result.get('baseline_fit_attempts',0)+result.get('correction_fits',0)
        return result

    def guard():
        nonlocal sampled
        mem = proc.memory_info(); sampled = max(sampled, mem.rss)
        peak = max(sampled, getattr(mem, 'peak_wset', sampled))
        if (time.monotonic()-started > card['wall_cap_seconds'] or
            time.process_time()-cpu > card['cpu_cap_seconds'] or peak > card['memory_cap_bytes']):
            raise RuntimeError('Prospective runtime or memory cap exceeded')
        size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if size > card['output_cap_bytes']: raise RuntimeError('Prospective output cap exceeded')
        for name, cap in card['numerical_call_caps'].items():
            if counts().get(name, 0) > cap: raise RuntimeError('Prospective numerical cap exceeded: '+name)

    def event(name, detail):
        baseline_events.append({'event': name, **detail})
        save(out/'baseline_events.json', baseline_events)
        guard()

    def finish(status, result):
        mem = proc.memory_info()
        result.update(status=status, card_sha256=digest(card_path), counts=counts(),
            wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
            peak_memory_bytes=max(sampled, getattr(mem, 'peak_wset', mem.rss)),
            inference='Repeated adaptive HER2ST development source; no confirmation/calibration/cost/full N3 claim.')
        save(out/'patient_losses.json', rows)
        if provider is not None:
            save(out/'baseline_journal.json', {'preparations': provider.preparation_journal,
                'fits': provider.fit_journal, 'predictions': provider.prediction_journal})
            from src.m1_soft_reference_learner import model_snapshot
            for fitting, model in provider.models.items():
                key = hashlib.sha256('|'.join(fitting).encode()).hexdigest()[:20]
                _snapshot(out/('baseline_model_'+key+'.npz'), model_snapshot(model))
            for pkey, packet in provider.predictions.items():
                key = hashlib.sha256(repr(pkey).encode()).hexdigest()[:20]
                _snapshot(out/('baseline_prediction_'+key+'.npz'), packet)
        if engine is not None: engine.checkpoint()
        try:
            guard()
        except Exception as exc:
            result.update(status='FAILED_COMPUTATION_UNCERTAIN', final_resource_error=repr(exc),
                gate={'passed':False,'decision':'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
        result.update(wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
            peak_memory_bytes=max(sampled,getattr(proc.memory_info(),'peak_wset',sampled)))
        save(out/'summary.json', result)
        files = {p.relative_to(ROOT).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                 for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'}
        save(out/'output_manifest.json', {'files': files, 'total_bytes_without_manifest': sum(v['bytes'] for v in files.values())})
        try:
            guard()
        except Exception as exc:
            result.update(status='FAILED_COMPUTATION_UNCERTAIN', final_resource_error=repr(exc),
                gate={'passed':False,'decision':'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
            save(out/'summary.json',result)
            files[(out/'summary.json').relative_to(ROOT).as_posix()] = {'sha256':digest(out/'summary.json'),'bytes':(out/'summary.json').stat().st_size}
            save(out/'output_manifest.json',{'files':files,'total_bytes_without_manifest':sum(v['bytes'] for v in files.values())})
        print(json.dumps(jsonable(result), allow_nan=False))
        return result

    try:
        with threadpool_limits(limits=1):
            images, geometry, reports = load_images(card); guard()
            truths, measurement = load_truths(card_path, card, geometry, reports); guard()
            save(out/'measurement.json', measurement)
            old = json.loads((ROOT/card['audited_row_patient_losses']).read_text(encoding='utf-8-sig'))
            if tuple(p for p in truths if truths[p].primary_available) != VALID:
                raise ValueError('Frozen availability changed')
            for p in images:
                rows[p] = {'data_available': bool(truths[p].primary_available), 'arms': {}}
                rows[p]['arms'][OLD_ROW] = old[p]['arms']['ROW_RESIDUAL']
                if truths[p].primary_available:
                    support = images[p].anchored_tumor & images[p].count_present
                    observed = 5000.*float(images[p].operator[support]@truths[p].fraction[support])
                    if abs(observed-rows[p]['arms'][OLD_ROW]['observed_gradient']) > 1e-12:
                        raise ValueError('Cached ROW target identity changed')
            row_mean = np.mean([rows[p]['arms'][OLD_ROW]['squared_error'] for p in VALID])
            if abs(row_mean-.23006225293258906) > 1e-14: raise ValueError('Audited ROW floor changed')
            provider = BaselineProvider(images, truths, callback=event)
            engine = Engine(images, truths, out, guard, learner, provider)
            for p in images:
                rows[p]['arms'][CANDIDATE] = engine.select(p, CANDIDATE)
                save(out/'patient_losses.json', rows); guard()
            necessary = evaluate_gate(rows, (OLD_ROW,))
            if not necessary['passed']:
                for p in rows:
                    for arm in (MEAN, SHRUNK, ABSOLUTE):
                        rows[p]['arms'][arm] = {'available': False, 'status': 'NOT_COMPUTED_UNKNOWN'}
                necessary['decision'] = 'STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE'
                return finish('CLOSED', {'gate': necessary, 'full_four_control_comparison': False,
                    'uncomputed_controls': [MEAN, SHRUNK, ABSOLUTE]})
            for arm in (MEAN, SHRUNK, ABSOLUTE):
                for p in images:
                    rows[p]['arms'][arm] = engine.select(p, arm)
                    save(out/'patient_losses.json', rows); guard()
            gate = evaluate_gate(rows, PRIMARY); guard()
            return finish('CLOSED', {'gate': gate, 'full_four_control_comparison': True})
    except Exception as exc:
        return finish('FAILED_COMPUTATION_UNCERTAIN', {'error': repr(exc), 'traceback': traceback.format_exc(),
            'gate': {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'}})


if __name__ == '__main__':
    result = run(sys.argv[1])
    sys.exit(1 if result['status'] == 'FAILED_COMPUTATION_UNCERTAIN' else 0)
