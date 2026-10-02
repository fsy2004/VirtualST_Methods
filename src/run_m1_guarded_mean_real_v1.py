"""One prospective NEW guarded-mean comparison, using locked cached inputs.

Import does not load any cache or run any fit. The old card is never validated
or invoked. Report targets are the exact saved scored beta, not RNA vectors.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import time
import traceback

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

ROOT = Path('C:/Users/fsy/Desktop/VirtualST_Methods')
KIND = 'M1_GUARDED_MEAN_CORRECTION_REAL_V1'
CANDIDATE = 'GUARDED_MEAN_REPORT_CORRECTION'
MEAN = 'MEAN_TRUST_CORRECTION'
HARD_MAX = 'DIRECT_HARD_MAX_RELATIVE_CORRECTION'
SHRUNK = 'CONTINUOUS_SHRUNK_MEAN'
OLD_ROW = 'AUDITED_TUNED_ROW'
PRIMARY = (OLD_ROW, MEAN, SHRUNK, HARD_MAX)
PATIENTS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
VALID = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
MENU = (.001, .01, .1, 1.)
SCALE = 5000.


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def save(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def contained(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise ValueError('Path escapes the sole repository')
    return p


def validate_card(card_arg):
    """Metadata/opaque-byte verification only, before exclusive invocation."""
    path = contained(card_arg)
    card = json.loads(path.read_text(encoding='utf-8-sig'))
    if (card['kind'] != KIND or card['invocations_max'] != 1 or
            card['scientific_retries'] != 0 or tuple(card['patients']) != PATIENTS or
            tuple(card['primary_patients']) != VALID or tuple(card['lambda_menu']) != MENU or
            card['candidate_alpha'] != 1 or tuple(card['required_rivals']) != PRIMARY):
        raise ValueError('New frozen card identity, roles, menu or gate changed')
    if card['fit_attempt_cap'] != 116:
        raise ValueError('One finite116-fit cached allowance required')
    if card['gate'] != {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6}:
        raise ValueError('The fixed conjunction changed')
    for table in ('source_locks', 'input_locks'):
        for name, lock in card[table].items():
            item = contained(name)
            if item.stat().st_size != lock['bytes'] or digest(item) != lock['sha256']:
                raise ValueError('Prospective byte lock mismatch: '+name)
    contract_path = contained(card['cache_contract'])
    if digest(contract_path) != card['cache_contract_sha256']:
        raise ValueError('Cache contract bytes changed')
    contract = json.loads(contract_path.read_text(encoding='utf-8-sig'))
    if (contract['status'] != 'CONDITIONAL_CACHE_CONTRACT_ACCEPTED_NEW_ADAPTER_ONLY_NO_REAL_NUMERIC_RELEASE'
            or contract['input_locks'] != card['input_locks'] or
            contract['prospective_numeric_opens']['unique_total_NPZ'] != 39):
        raise ValueError('New card must explicitly supersede the metadata-only input release')
    output = contained(card['output_dir'])
    if output != ROOT / 'experiments' / KIND / 'run01':
        raise ValueError('Only the new registered output directory is allowed')
    if output.exists() and any(output.iterdir()):
        raise ValueError('New output must be empty; no retries or replay')
    return path, card, contract


def model_key(fitting, arm, lambda_):
    signature = {'fitting': sorted(fitting), 'arm': arm, 'lambda': float(lambda_), 'tau': None}
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24], signature


def exact_shrink_beta(baseline, delta, operator, observed_beta):
    """Piecewise-clipped line minimizer in the frozen saved-beta units.

    Exact mathematical event sweep; float64 reductions and roots are numerical
    approximations. The old fractional target bits are neither reconstructed
    nor claimed. Smallest alpha wins exact analytic ties; the actual final beta
    and its squared error are recomputed using the common evaluator expression.
    """
    b, d, a = [np.asarray(x, float) for x in (baseline, delta, operator)]
    if (b.ndim != 1 or b.shape != d.shape or b.shape != a.shape or
            not np.isfinite(b).all() or not np.isfinite(d).all() or
            not np.isfinite(a).all() or np.any(b < 0) or np.any(b > 1) or
            not np.isfinite(observed_beta)):
        raise ValueError('Finite full baseline/delta/operator and saved beta required')
    events = {}
    for i in np.flatnonzero(d):
        for boundary in (0., 1.):
            x = float((boundary-b[i])/d[i])
            if 0 < x < 1:
                entering = (d[i] > 0 and boundary == 0) or (d[i] < 0 and boundary == 1)
                change = SCALE*float(a[i]*d[i])*(1 if entering else -1)
                events[x] = events.get(x, 0.)+change
    active = ((b > 0) & (b < 1)) | ((b == 0) & (d > 0)) | ((b == 1) & (d < 0))
    slope = SCALE*float(a[active] @ d[active])
    value = SCALE*float(a @ b)
    best = ((value-observed_beta)**2, 0.)
    left = 0.
    evaluations = 1
    for right in sorted(events)+[1.]:
        if slope != 0:
            root = left+(observed_beta-value)/slope
            if left <= root <= right:
                option = (0., float(root))
                evaluations += 1
                if option < best:
                    best = option
        value += slope*(right-left)
        option = ((value-observed_beta)**2, float(right))
        evaluations += 1
        if option < best:
            best = option
        slope += events.get(right, 0.)
        left = right
    alpha = best[1]
    raw = b+alpha*d
    field = np.clip(raw, 0, 1)
    beta = SCALE*float(a @ field)
    return {'alpha': alpha, 'field': field, 'raw': raw,
            'predicted_gradient': beta, 'squared_error': float((beta-observed_beta)**2),
            'analytic_beta_squared_error': float(best[0]),
            'analytic_to_actual_loss_difference': float((beta-observed_beta)**2-best[0]),
            'breakpoints': len(events)+2, 'intervals': len(events)+1,
            'scalar_evaluations': evaluations, 'final_beta_evaluations': 1,
            'tie_rule': 'smallest_alpha_on_exact_analytic_tie',
            'target_units': 'exact_saved_scored_beta_scale5000'}


def score_prediction(packet, image, observed_beta):
    field = np.asarray(packet['field'], float)
    raw = np.asarray(packet['unclipped_field'], float)
    if (field.shape != (len(image.embeddings),) or raw.shape != field.shape or
            not np.isfinite(field).all() or not np.isfinite(raw).all() or
            np.any(field < 0) or np.any(field > 1) or
            not np.array_equal(field, np.clip(raw, 0, 1))):
        raise ValueError('Full finite raw and once-clipped field required')
    a = image.operator
    if observed_beta is None:
        return {'available': False, 'reason': 'data_defined_primary_unavailable',
                'prediction_available': a is not None, 'native_field_available': True}
    if a is None or not np.isfinite(observed_beta):
        raise ValueError('Frozen available report operator/target missing')
    pred = SCALE*float(a @ field)
    raw_pred = SCALE*float(a @ raw)
    return {'available': True, 'prediction_available': True, 'native_field_available': True,
            'predicted_gradient': pred, 'observed_gradient': observed_beta,
            'squared_error': float((pred-observed_beta)**2),
            'raw_fitting_field_diagnostic': {'predicted_gradient': raw_pred,
                'squared_error': float((raw_pred-observed_beta)**2),
                'outside_fraction_rows': int(np.sum((raw < 0) | (raw > 1)))}}


def evaluate_gate(rows, rivals):
    if tuple(p for p in rows if rows[p]['data_available']) != VALID:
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
        if not np.isfinite(rival).all() or np.any(rival < 0):
            raise ValueError('Invalid rival loss')
        c, r = float(candidate.mean()), float(rival.mean())
        wins = int(np.sum(candidate < rival))
        comparisons[arm] = {'candidate_mse': c, 'rival_mse': r,
            'candidate_minus_rival_patient_losses': (candidate-rival).tolist(),
            'mean_difference': c-r, 'relative_mse_gain': (r-c)/r if r > 0 else None,
            'strict_wins': wins, 'required_wins': 4,
            'passed': bool(r > 0 and c < r and c <= .9*r and wins >= 4)}
    passed = all(v['passed'] for v in comparisons.values())
    return {'decision': 'ADAPTIVE_ONE_SOURCE_SIGNAL' if passed else 'STOP_ABSORBED_ADAPTIVE',
            'passed': passed, 'patients': list(VALID), 'comparisons': comparisons,
            'inference': 'Pragmatic adaptive gate; no biological MID, calibration or confirmation.'}


def snapshot(path, payload):
    arrays, metadata = {}, {}
    for name, value in payload.items():
        if isinstance(value, np.ndarray):
            arrays[name] = value
        elif name in ('coef', 'feature_mean', 'feature_sd') and isinstance(value, list):
            arrays[name] = np.asarray(value, float)
        else:
            metadata[name] = value
    np.savez_compressed(path, **arrays)
    save(Path(path).with_suffix('.json'), metadata)


def arithmetic_acceptance_audit(prep, model):
    """Outward binary64 evaluation bounds at the actual saved coefficient.

    This only audits the original numerical tolerances; it adds no optimizer,
    new lower-bound solve, exact-feasibility or patient-transfer guarantee.
    Positive reductions include a conservative subnormal rounding allowance.
    """
    w = np.asarray(model.coef, float)
    cert = model.diagnostics['certificate']
    dimension = len(w)
    eps = np.finfo(float).eps
    tiny = float(np.nextafter(0., 1.))

    def gamma(k):
        return k*eps/(1-k*eps)

    def upper(value, k):
        value = np.asarray(value, float)
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('Finite nonnegative arithmetic bound required')
        result = np.nextafter((value+k*tiny)/(1-gamma(k)), np.inf)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite outward arithmetic bound')
        return result

    absolute_w = np.abs(w)
    absolute_Hw = upper(np.abs(prep.H) @ absolute_w, dimension)
    absolute_z = upper(np.abs(prep.T) @ absolute_w, dimension)
    native_size = float(upper(absolute_w @ absolute_Hw
                              +2*(np.abs(prep.h) @ absolute_w), 2*dimension+4))
    underflow_native = tiny*(dimension*float(upper(np.sum(absolute_w), dimension))
                             +3*dimension+8)
    dq = float(upper(gamma(2*dimension+4)*native_size+underflow_native, 5))
    dz = upper(gamma(dimension)*absolute_z+dimension*tiny, 3)
    null = cert['certificate_type'] == 'EXACT_ZERO_H_NULLSPACE'
    if null:
        if not np.all(w == 0):
            raise ValueError('Null certificate requires exact zero coefficient')
        z = np.zeros(len(prep.r))
    else:
        z = np.asarray(cert['band_predictions'], float)
    losses = np.asarray(cert['report_losses'], float)
    if z.shape != prep.r.shape or losses.shape != prep.r.shape:
        raise ValueError('Fresh report certificate order changed')
    # Absolute positive sums are inflated before entering error formulas.
    product_size = upper(z*z+2*np.abs(prep.r)*np.abs(z), 5)
    dloss = upper(2*(np.abs(z)+np.abs(prep.r))*dz+dz*dz
                  +gamma(3)*product_size, 9)
    m = len(losses)
    risk_size = float(upper(np.mean(np.abs(losses)), m+2))
    if model.arm == HARD_MAX:
        risk_error = float(np.max(dloss))
        risk_size = float(np.max(upper(np.abs(losses), 1)))
    else:
        risk_error = float(upper(np.mean(dloss), m+2))+gamma(m+2)*risk_size
    squared_norm = float(upper(w @ w, dimension))
    ridge_size = float(upper(float(model.lambda_)*squared_norm, 2))
    ridge_error = (gamma(dimension)+gamma(1))*ridge_size
    dprimal = float(upper(risk_error+ridge_error
                         +gamma(3)*(risk_size+ridge_size), 6))
    q_upper = float(np.nextafter(float(cert['native_q'])+dq, np.inf))
    native_tol = float(cert.get('native_feasibility_tolerance', 1e-9*(1+prep.N0)))
    low, high = np.minimum(0., 2*prep.r), np.maximum(0., 2*prep.r)
    band_upper = float(max(0., np.max(np.nextafter(
        np.nextafter(z+dz, np.inf)-high, np.inf))))
    band_lower = float(max(0., np.max(np.nextafter(
        np.nextafter(low-z, np.inf)+dz, np.inf))))
    band_tol = float(cert.get('band_feasibility_tolerance',
                             1e-9*(1+2*float(np.max(np.abs(prep.r))))))
    gap_upper = None if null else float(np.nextafter(
        np.nextafter(float(cert['primal'])+dprimal, np.inf)
        -float(cert['dual_lower_bound']), np.inf))
    accepted = bool(q_upper <= native_tol
        and (model.arm != CANDIDATE or max(band_upper, band_lower) <= band_tol)
        and (null or gap_upper <= float(cert['gap_tolerance'])))
    return {'accepted': accepted, 'native_evaluation_error_bound': dq,
        'native_upper': q_upper, 'native_tolerance': native_tol,
        'report_dot_error_bounds': dz.tolist(),
        'band_upper_worst_violation': band_upper, 'band_lower_worst_violation': band_lower,
        'band_tolerance': band_tol, 'band_checked': model.arm == CANDIDATE,
        'primal_evaluation_error_bound': dprimal, 'gap_upper': gap_upper,
        'gap_tolerance': None if null else cert['gap_tolerance'],
        'distinct_null_certificate': null,
        'cost': {'absolute_H_matvecs': 1, 'absolute_T_matvecs': 1,
                 'positive_dot_evaluations': 3},
        'scope': 'Original numerical tolerances only; no exact feasibility or utility guarantee.'}


class Engine:
    def __init__(self, out, guard, learner, provider):
        self.out, self.guard, self.learner, self.provider = Path(out), guard, learner, provider
        self.images, self.observations = provider.images, provider.observations
        self.models, self.predictions, self.preps = {}, {}, {}
        self.prep_journal, self.fit_journal, self.prediction_journal = [], [], []
        self.selections, self.shrink_journal = [], []
        self.arithmetic_journal = []
        self.score_calls = 0

    def checkpoint(self):
        save(self.out/'correction_journal.json', {'preparations': self.prep_journal,
            'fits': self.fit_journal, 'predictions': self.prediction_journal,
            'selections': self.selections, 'shrink': self.shrink_journal,
            'arithmetic_audits': self.arithmetic_journal,
            'score_calls': self.score_calls})

    def prep(self, fitting):
        fitting = tuple(sorted(fitting))
        if fitting not in self.preps:
            row = {'fitting': list(fitting), 'status': 'STARTED', 'source': 'FROZEN_CACHED_STATS_NO_REFIT'}
            self.prep_journal.append(row)
            self.checkpoint()
            self.guard()
            try:
                self.preps[fitting] = self.provider.prepare(fitting)
                row['status'] = 'ACCEPTED'
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc))
                self.checkpoint()
                raise
            self.checkpoint()
            self.guard()
        return self.preps[fitting]

    def model(self, fitting, arm, lambda_):
        key, signature = model_key(fitting, arm, lambda_)
        if key not in self.models:
            prep = self.prep(fitting)
            row = {'key': key, **signature, 'status': 'STARTED'}
            self.fit_journal.append(row)
            self.checkpoint()
            self.guard()
            try:
                model = self.learner.fit_correction(prep, arm, lambda_, None)
                row['diagnostics'] = model.diagnostics
                if model.status not in ('CONVERGED', 'ACCEPTED', 'ZERO_CORRECTION'):
                    raise ValueError('Fresh correction certificate required')
                audit_row = {'model': key, 'status': 'STARTED'}
                self.arithmetic_journal.append(audit_row)
                self.checkpoint()
                audit_row.update(arithmetic_acceptance_audit(prep, model), status='RETURNED')
                if not audit_row['accepted']:
                    raise ValueError('Original tolerance arithmetic audit rejected')
                row['status'] = 'CONVERGED'
                self.models[key] = model
                snapshot(self.out/('model_'+key+'.npz'), self.learner.model_snapshot(model))
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc))
                if hasattr(exc, 'diagnostics'):
                    row['diagnostics'] = exc.diagnostics
                self.checkpoint()
                raise
            self.checkpoint()
            self.guard()
        return key, self.models[key]

    def predict(self, fitting, arm, lambda_, recipient, alpha=1.):
        key, model = self.model(fitting, arm, lambda_)
        pkey = (key, recipient, float(alpha))
        if pkey not in self.predictions:
            row = {'model': key, 'recipient': recipient, 'alpha': float(alpha), 'status': 'STARTED'}
            self.prediction_journal.append(row)
            self.checkpoint()
            self.guard()
            try:
                baseline = {'field': self.provider.baseline(tuple(sorted(fitting)), recipient)}
                packet = self.learner.predict_correction(model, self.images[recipient], baseline, alpha)
                self.predictions[pkey] = packet
                row['status'] = 'ACCEPTED'
                suffix = hashlib.sha256(repr(pkey).encode()).hexdigest()[:20]
                snapshot(self.out/('prediction_'+suffix+'.npz'), packet)
            except Exception as exc:
                row.update(status='FAILED', error=repr(exc))
                self.checkpoint()
                raise
            self.checkpoint()
            self.guard()
        return self.predictions[pkey]

    def score(self, packet, patient):
        self.score_calls += 1
        return score_prediction(packet, self.images[patient], self.observations[patient])

    def select(self, held, arm):
        tuner = 'B1' if held == 'A1' else 'A1'
        inner = tuple(p for p in PATIENTS if p not in (held, tuner))
        outer = tuple(p for p in PATIENTS if p != held)
        fit_arm = MEAN if arm == SHRUNK else arm
        options = []
        for lambda_ in MENU:
            packet = self.predict(inner, fit_arm, lambda_, tuner)
            alpha = 1.
            if arm == SHRUNK:
                baseline = self.provider.baseline(inner, tuner)
                # Use the actual sigma*Phi*w packet, preserving the same
                # addition order when applying alpha in the outer forward.
                delta = np.asarray(packet['correction'], float)
                target = self.observations[tuner]
                if target is None:
                    raise ValueError('Registered tuner unavailable')
                shrink = exact_shrink_beta(baseline, delta, self.images[tuner].operator, target)
                alpha = shrink['alpha']
                self.shrink_journal.append({'held': held, 'tuner': tuner, 'lambda': lambda_,
                    **{k: v for k, v in shrink.items() if k not in ('field', 'raw')}})
                packet = {**packet, 'field': shrink['field'], 'unclipped_field': shrink['raw']}
            options.append({'lambda': lambda_, 'tau': None, 'alpha': alpha, 'score': self.score(packet, tuner)})
        chosen = min(range(len(options)), key=lambda j: (options[j]['score']['squared_error'], j))
        selected = options[chosen]
        row = {'held': held, 'tuner': tuner, 'arm': arm, 'inner': list(inner), 'outer': list(outer),
               'selected_index': chosen, 'options': options, 'selected': selected}
        self.selections.append(row)
        self.checkpoint()
        self.guard()
        packet = self.predict(outer, fit_arm, MENU[chosen], held, selected['alpha'])
        return self.score(packet, held)


def run(card_arg):
    path, card, contract = validate_card(card_arg)
    out = contained(card['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as handle:
        json.dump({'card_sha256': digest(path), 'started_utc': datetime.now(timezone.utc).isoformat()}, handle)
    started, cpu = time.monotonic(), time.process_time()
    proc = psutil.Process()
    sampled = 0
    engine = provider = None
    rows = {}

    def counts():
        result = {} if provider is None else {'cache_'+k: v for k, v in provider.stats().items() if isinstance(v, int)}
        if engine is not None:
            result.update(correction_preparations=len(engine.prep_journal),
                correction_fits=len(engine.fit_journal), correction_predictions=len(engine.prediction_journal),
                outer_selections=len(engine.selections), scalar_optimizations=len(engine.shrink_journal),
                scalar_evaluations=sum(v['scalar_evaluations'] for v in engine.shrink_journal),
                scalar_intervals=sum(v['intervals'] for v in engine.shrink_journal),
                scalar_final_beta_evaluations=sum(v['final_beta_evaluations'] for v in engine.shrink_journal),
                score_calls=engine.score_calls)
            result.update(arithmetic_audits=len(engine.arithmetic_journal),
                arithmetic_absolute_H_matvecs=len(engine.arithmetic_journal),
                arithmetic_absolute_T_matvecs=len(engine.arithmetic_journal),
                arithmetic_positive_dot_evaluations=3*len(engine.arithmetic_journal))
            for row in engine.fit_journal:
                for key, value in row.get('diagnostics', {}).get('counters', {}).items():
                    result['correction_'+key] = result.get('correction_'+key, 0)+int(value)
        result['total_supervised_fit_attempts'] = result.get('correction_fits', 0)
        result['baseline_fit_attempts'] = 0
        result['RNA_reads'] = 0
        return result

    def guard():
        nonlocal sampled
        mem = proc.memory_info()
        sampled = max(sampled, mem.rss)
        peak = max(sampled, getattr(mem, 'peak_wset', sampled))
        if (time.monotonic()-started > card['wall_cap_seconds'] or
                time.process_time()-cpu > card['cpu_cap_seconds'] or peak > card['memory_cap_bytes']):
            raise RuntimeError('Prospective runtime/memory cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > card['output_cap_bytes']:
            raise RuntimeError('Prospective output cap exceeded')
        for name, cap in card['numerical_call_caps'].items():
            if counts().get(name, 0) > cap:
                raise RuntimeError('Prospective numerical cap exceeded: '+name)

    def finish(status, result):
        save(out/'patient_losses.json', rows)
        if provider is not None:
            # Include the first lazy metadata read in the final cache snapshot.
            # A failed load has no measurement payload; preserve its journal
            # and complete the uncertainty summary without calling loaded APIs.
            if provider.stats().get('loaded'):
                try:
                    save(out/'measurement.json', provider.measurement_metadata)
                except Exception as exc:
                    status = 'FAILED_COMPUTATION_UNCERTAIN'
                    result.update(final_measurement_error=repr(exc),
                        gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
            save(out/'cache_journal.json', provider.snapshot())
        if engine is not None:
            engine.checkpoint()
        result.update(status=status, card_sha256=digest(path), counts=counts(),
            wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
            peak_memory_bytes=max(sampled, getattr(proc.memory_info(), 'peak_wset', sampled)),
            inference='Repeated adaptive one-source HER2ST development; no confirmation/calibration/cost/fullN3.')
        result['counter_coverage_limits'] = [
            'Internal SLSQP QP/BFGS and dual fun/jac cache requests are uninstrumented.',
            'Nullspace SVD/products are source-derived work, not zero-cost counters.',
            'An exception inside immutable mean retains its original partial helper counters; no complete operation count is inferred.']
        def manifest():
            files = {p.relative_to(ROOT).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                     for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'}
            save(out/'output_manifest.json', {'files': files,
                'total_bytes_without_manifest': sum(v['bytes'] for v in files.values())})
        for attempt in range(2):
            save(out/'summary.json', result)
            manifest()
            try:
                guard()
                break
            except Exception as exc:
                result.update(status='FAILED_COMPUTATION_UNCERTAIN', final_resource_error=repr(exc),
                    gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
        save(out/'summary.json', result)
        manifest()
        print(json.dumps(jsonable(result), allow_nan=False))
        return result

    try:
        from src import m1_guarded_mean_learner as learner
        from src.m1_guarded_mean_cached_data import CachedProvider
        with threadpool_limits(limits=1):
            provider = CachedProvider(ROOT, contract)
            provider.load()
            guard()
            if tuple(provider.images) != PATIENTS or tuple(p for p in PATIENTS if provider.observations[p] is not None) != VALID:
                raise ValueError('Frozen patient/availability order changed')
            old = json.loads(contained(card['audited_row_patient_losses']).read_text(encoding='utf-8-sig'))
            for patient in PATIENTS:
                row_score = old[patient]['arms'][OLD_ROW]
                rows[patient] = {'data_available': provider.observations[patient] is not None,
                                 'arms': {OLD_ROW: row_score}}
                if provider.observations[patient] is not None and row_score['observed_gradient'] != provider.observations[patient]:
                    raise ValueError('Audited ROW/canonical saved beta target mismatch')
            row_mean = float(np.mean([rows[p]['arms'][OLD_ROW]['squared_error'] for p in VALID]))
            if abs(row_mean-.23006225293258906) > 1e-14:
                raise ValueError('Audited ROW floor changed')
            engine = Engine(out, guard, learner, provider)
            for patient in PATIENTS:
                rows[patient]['arms'][CANDIDATE] = engine.select(patient, CANDIDATE)
                save(out/'patient_losses.json', rows)
                guard()
            necessary = evaluate_gate(rows, (OLD_ROW,))
            if not necessary['passed']:
                for row in rows.values():
                    for arm in (MEAN, SHRUNK, HARD_MAX):
                        row['arms'][arm] = {'available': False, 'status': 'NOT_COMPUTED_UNKNOWN'}
                necessary['decision'] = 'STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE'
                return finish('CLOSED', {'gate': necessary, 'full_four_control_comparison': False,
                    'uncomputed_controls': [MEAN, SHRUNK, HARD_MAX]})
            for arm in (MEAN, SHRUNK, HARD_MAX):
                for patient in PATIENTS:
                    rows[patient]['arms'][arm] = engine.select(patient, arm)
                    save(out/'patient_losses.json', rows)
                    guard()
            return finish('CLOSED', {'gate': evaluate_gate(rows, PRIMARY), 'full_four_control_comparison': True})
    except Exception as exc:
        return finish('FAILED_COMPUTATION_UNCERTAIN', {'error': repr(exc), 'traceback': traceback.format_exc(),
            'gate': {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'}})


if __name__ == '__main__':
    result = run(sys.argv[1])
    sys.exit(1 if result['status'] == 'FAILED_COMPUTATION_UNCERTAIN' else 0)
