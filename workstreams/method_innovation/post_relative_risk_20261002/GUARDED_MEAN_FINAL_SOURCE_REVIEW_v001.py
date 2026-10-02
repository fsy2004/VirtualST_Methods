"""One prospectively frozen independent review; no real payload or replay.

4 public new fits + 2 egress mocks, 2 small oracle solves, 4 arithmetic calls.
This script must be hash-locked in the review JSON before its sole execution.
"""
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import copy
import hashlib
import io
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVIEW = HERE / 'GUARDED_MEAN_FINAL_SOURCE_REVIEW_v001.json'
RUN = HERE / 'GUARDED_MEAN_FINAL_SOURCE_REVIEW_RUN_v001.json'
PINS = {
    'src/m1_guarded_mean_learner.py': '6152d6751793e221d368024f03a8798b098b4036afe555a8d8953096d3b68c4c',
    'src/m1_guarded_mean_cached_data.py': 'e08b12fa630487dcf6c53e9d9070de9264ba5d9bbac59791425b3e463bc5146a',
    'src/run_m1_guarded_mean_real_v1.py': '4baa8e18b97ad05a0b0d78ec2e7bcd54f25eb28a2165cca15f4fca42a9d16f91',
    'protocols/M1_GUARDED_MEAN_CORRECTION_v002.md': 'ff60c46b528003e31680275b8694d911a44b07e6463b0aad84789a1a4f8a943a',
    'workstreams/method_innovation/post_relative_risk_20261002/PROSPECTIVE_REAL_CAPS_v002.json': 'a1a656439bbce8d13fd974231fe0f8f58c723b0151027638b71e7bdd06f025fa',
    'workstreams/method_innovation/post_relative_risk_20261002/FINAL_SOURCE_REVIEW_RELEASE_v001.json': 'c208aec92e5556edb64c1ae3696a40bb52e50446de713334cd0f32c0b66c3f53',
}
CASES = [
    ('R1_GUARD_EQUALITY_NATIVE_BOUNDARY', 'GUARDED_MEAN_REPORT_CORRECTION', .1, [1., 1.], [.2, .05], [[1., 0.], [0., 1.], [1., 1.]], [.7, 0., .7]),
    ('R2_SIGNED_HARDMAX_DIFFERENT_GEOMETRY', 'DIRECT_HARD_MAX_RELATIVE_CORRECTION', .1, [.5, 2.], [.2, .1], [[3., 0.], [0., 2.], [1., -1.]], [.6, .5, -.4]),
    ('R3_SYMMETRIC_NATIVE_ACTIVE_MEAN', 'MEAN_TRUST_CORRECTION', .01, [1., 1.], [.1, .1], [[1., 0.], [0., 1.], [1., 1.]], [1., 1., 2.]),
    ('R4_NATIVE_HEADROOM_OUTSIDE_EQUALITY_FACE', 'GUARDED_MEAN_REPORT_CORRECTION', .1, [1., 1.], [0., .1], [[1., 0.], [0., 1.], [1., 0.]], [.5, 0., .5]),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    # Only standard-library source/hash checks precede scientific imports.
    review = json.loads(REVIEW.read_text(encoding='utf-8-sig'))
    freeze = review['preexecution_freeze']
    if freeze['script_sha256'] != digest(__file__) or freeze['status'] != 'FROZEN_BEFORE_FIRST_ACTUAL_EXECUTION':
        raise RuntimeError('Missing exact prospective script freeze')
    for name, expected in PINS.items():
        if digest(ROOT/name) != expected:
            raise RuntimeError('Exact source/release mismatch: '+name)
    if RUN.exists():
        raise RuntimeError('One invocation only; review run already exists')
    started, cpu = time.monotonic(), time.process_time()
    state = {'schema': 1, 'status': 'STARTED', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'source_pins': PINS, 'script_sha256': digest(__file__),
             'public_fit_attempts': 0, 'egress_mock_attempts': 0, 'small_oracle_attempts': 0,
             'arithmetic_attempts': 0, 'NPZ_open_attempts': 0, 'preparation_attempts': 0,
             'journal': [], 'checks': [], 'source_hash_checks_after': None}

    def save():
        RUN.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n', encoding='utf-8')

    save()
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import scipy
    import psutil
    from scipy.optimize import minimize
    from threadpoolctl import threadpool_limits
    from src import m1_guarded_mean_learner as learner
    from src import m1_guarded_mean_cached_data as cached
    from src import run_m1_guarded_mean_real_v1 as runner
    state['runtime'] = {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
                        'model_identity': 'UNAVAILABLE', 'native_threads_limit': 1}

    def clean(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value

    def check(name, condition, evidence=None):
        state['checks'].append({'name': name, 'passed': bool(condition), 'evidence': clean(evidence)})
        save()

    def attempt(kind, case, action):
        key = {'fit': 'public_fit_attempts', 'mock': 'egress_mock_attempts',
               'oracle': 'small_oracle_attempts', 'arithmetic': 'arithmetic_attempts'}[kind]
        state[key] += 1
        limits = {'public_fit_attempts': 4, 'egress_mock_attempts': 2,
                  'small_oracle_attempts': 2, 'arithmetic_attempts': 4}
        if state[key] > limits[key]:
            raise RuntimeError('Prospective review cap exceeded: '+key)
        row = {'kind': kind, 'case': case, 'status': 'STARTED', 'started_utc': datetime.now(timezone.utc).isoformat()}
        state['journal'].append(row)
        save()
        t = time.monotonic()
        try:
            value = action()
            row.update(status='RETURNED', wall_seconds=time.monotonic()-t)
            save()
            return value, row
        except Exception as exc:
            row.update(status='EXCEPTION_RETAINED', error=repr(exc), traceback=traceback.format_exc(),
                       diagnostics=clean(getattr(exc, 'diagnostics', {})), wall_seconds=time.monotonic()-t)
            save()
            return None, row

    def no_npz(*args, **kwargs):
        state['NPZ_open_attempts'] += 1
        save()
        raise RuntimeError('No NPZ allowed in this independent review')

    preparations, models = {}, {}
    with threadpool_limits(limits=1), patch.object(np, 'load', no_npz):
        for case, arm, penalty, Hactive, hactive, Tactive, ractive in CASES:
            state['preparation_attempts'] += 1
            save()
            H = np.eye(773)
            H[1, 1], H[2, 2] = Hactive
            h, T = np.zeros(773), np.zeros((3, 773))
            h[1:3], T[:, 1:3] = hactive, Tactive
            patients = ('P1', 'P2', 'P3', 'P4')
            fmap = learner.FeatureMap(patients, np.zeros(773), np.ones(773))
            prep = learner.FittingPreparation(fmap, .1, 1., H, h, .3, T, np.array(ractive),
                                             patients, patients[:3], (1, 1, 1, 1))
            preparations[case] = prep
            model, row = attempt('fit', case, lambda: learner.fit_correction(prep, arm, penalty))
            if model is not None:
                models[case] = model
                row['model'] = {'arm': arm, 'lambda': penalty, 'coef': model.coef.tolist(),
                                'diagnostics': clean(model.diagnostics)}
                cert = model.diagnostics['certificate']
                check(case+'_accepted_fresh_source', cert['accepted'] and model.status == 'CONVERGED', cert)
                inactive = np.delete(model.coef, [1, 2])
                check(case+'_all773_retained_inactive_zero', np.max(np.abs(inactive)) <= 1e-13,
                      {'max_inactive': float(np.max(np.abs(inactive)))})
                counters = model.diagnostics['counters']
                check(case+'_combined_caps', counters['optimizer_iterations'] <= 300 and
                      counters['joint_evaluations'] <= 800 and counters['fit_calls'] == 1, counters)
                if case.startswith('R1'):
                    check(case+'_equality_and_known_optimum', abs(model.coef[2]) <= cert['band_feasibility_tolerance'] and
                          abs(model.coef[1]-.4) < 1e-6 and abs(cert['primal']-(-.25066666666666665)) < cert['gap_tolerance'])
                if case.startswith('R2'):
                    check(case+'_fixed_epigraph_and_true_simplex', counters['primal_optimizer_invocations'] == 1 and
                          counters['dual_optimizer_invocations'] == 1 and min(cert['patient_weights']) >= 0 and
                          abs(sum(cert['patient_weights'])-1) <= 1e-12, model.diagnostics['primal_epigraph_stage'])
                if case.startswith('R3'):
                    check(case+'_closed_form_and_strengthened_mean', np.max(np.abs(model.coef[1:3]-.2)) < 1e-6 and
                          abs(cert['primal']-(-.7192)) < cert['gap_tolerance'] and
                          model.diagnostics['strengthened_mean_acceptance'] == 'UNCHANGED_COEFFICIENT_FRESH_WEAK_BOUND' and
                          counters['fresh_certificates'] == 2)
                if case.startswith('R4'):
                    check(case+'_no_silent_null_bypass', model.status != 'ZERO_CORRECTION' and
                          cert['certificate_type'] == 'FRESH_ORIGINAL_WEAK_DUAL',
                          {'exact_primal_feasible_set': 'w=0', 'returned_at_tolerances': model.coef[1:3].tolist()})
            else:
                check(case+'_expected_or_retained_uncertainty', case.startswith('R4') and
                      row['diagnostics'].get('status') == 'UNCERTAIN_COMPUTATION_NOT_EFFICACY', row['error'])
            save()

        # One independent small optimization per ordinary R1/R2; no full773 QCQP.
        for case in [CASES[0][0], CASES[1][0]]:
            prep = preparations[case]
            penalty = CASES[0][2] if case.startswith('R1') else CASES[1][2]
            smallH, smallh, smallT, r = prep.H[1:3, 1:3], prep.h[1:3], prep.T[:, 1:3], prep.r

            def oracle():
                if case.startswith('R1'):
                    def objective(w):
                        z = smallT @ w
                        return float(np.mean(z*z-2*r*z)+penalty*(w @ w))
                    def jac(w):
                        return 2*smallT.T @ ((smallT @ w-r)/3)+2*penalty*w
                    nz = np.flatnonzero(r)
                    low, high = np.minimum(0., 2*r[nz]), np.maximum(0., 2*r[nz])
                    constraints = [
                        {'type': 'ineq', 'fun': lambda w: float(2*smallh @ w-w @ smallH @ w),
                         'jac': lambda w: 2*(smallh-smallH @ w)},
                        {'type': 'ineq', 'fun': lambda w: np.r_[smallT[nz] @ w-low, high-smallT[nz] @ w],
                         'jac': lambda w: np.vstack([smallT[nz], -smallT[nz]])},
                        {'type': 'eq', 'fun': lambda w: float(w[1]), 'jac': lambda w: np.array([0., 1.])}]
                    result = minimize(objective, np.zeros(2), jac=jac, method='SLSQP', constraints=constraints,
                                      options={'maxiter': 200, 'ftol': 1e-13, 'disp': False})
                    w, objective_value = result.x, objective(result.x)
                else:
                    def objective(v):
                        return float(v[2]+penalty*(v[:2] @ v[:2]))
                    def jac(v):
                        return np.r_[2*penalty*v[:2], 1.]
                    def cons(v):
                        z = smallT @ v[:2]
                        return np.r_[v[2]-(z*z-2*r*z), 2*smallh @ v[:2]-v[:2] @ smallH @ v[:2]]
                    def cjac(v):
                        z = smallT @ v[:2]
                        return np.vstack([np.column_stack([-2*(z-r)[:, None]*smallT, np.ones(3)]),
                                          np.r_[2*(smallh-smallH @ v[:2]), 0.]])
                    result = minimize(objective, np.zeros(3), jac=jac, method='SLSQP',
                                      constraints=[{'type': 'ineq', 'fun': cons, 'jac': cjac}],
                                      options={'maxiter': 200, 'ftol': 1e-13, 'disp': False})
                    w = result.x[:2]
                    z = smallT @ w
                    objective_value = float(np.max(z*z-2*r*z)+penalty*(w @ w))
                return {'success': bool(result.success), 'status': int(result.status), 'message': str(result.message),
                        'iterations': int(result.nit), 'x': result.x.tolist(), 'primal': objective_value,
                        'native_q': float(w @ smallH @ w-2*smallh @ w)}

            value, row = attempt('oracle', case+'_SMALL_ORACLE', oracle)
            row['oracle'] = value
            if value is not None and case in models:
                cert = models[case].diagnostics['certificate']
                check(case+'_independent_small_oracle_agreement', value['success'] and value['native_q'] <= 1e-9 and
                      abs(cert['primal']-value['primal']) <= cert['gap_tolerance'] and
                      cert['dual_lower_bound'] <= value['primal']+1e-10, value)
            else:
                check(case+'_independent_small_oracle_agreement', False, value)
            save()

        # Four calls maximum: two genuine accepts, one boundary unit rejection,
        # one nonzero coefficient falsely labeled exact-null rejection.
        audit_results = {}
        for case in [CASES[0][0], CASES[1][0]]:
            if case not in models:
                check(case+'_arithmetic_model_available', False)
                continue
            value, row = attempt('arithmetic', case+'_ACTUAL_COEFFICIENT',
                                 lambda: runner.arithmetic_acceptance_audit(preparations[case], models[case]))
            row['audit'] = value
            audit_results[case] = value
            check(case+'_arithmetic_accept', value is not None and value['accepted'], value)
        case = CASES[0][0]
        if case in models and audit_results.get(case) is not None:
            model, prep = models[case], preparations[case]
            copied = copy.deepcopy(model.diagnostics)
            dq = audit_results[case]['native_evaluation_error_bound']
            native_tol = copied['certificate']['native_feasibility_tolerance']
            copied['certificate']['native_q'] = native_tol-.5*dq
            boundary_model = SimpleNamespace(coef=model.coef, diagnostics=copied, arm=model.arm, lambda_=model.lambda_)
            value, row = attempt('arithmetic', 'A3_CONTROLLED_NATIVE_MARGIN_UNIT_REJECT',
                                 lambda: runner.arithmetic_acceptance_audit(prep, boundary_model))
            row['audit'] = value
            row['fixture_scope'] = 'Deliberately copied certificate near threshold; unit branch check, not a self-consistent fitted certificate.'
            check('A3_OUTWARD_MARGIN_REJECT', value is not None and not value['accepted'] and
                  value['native_upper'] > value['native_tolerance'], value)
            copied_null = copy.deepcopy(model.diagnostics)
            copied_null['certificate']['certificate_type'] = 'EXACT_ZERO_H_NULLSPACE'
            false_null = SimpleNamespace(coef=model.coef, diagnostics=copied_null, arm=model.arm, lambda_=model.lambda_)
            value, row = attempt('arithmetic', 'A4_NONZERO_FALSE_NULL_UNIT_REJECT',
                                 lambda: runner.arithmetic_acceptance_audit(prep, false_null))
            check('A4_DISTINCT_NULL_REQUIRES_EXACT_ZERO', value is None and
                  'Null certificate requires exact zero coefficient' in row.get('error', ''), row.get('error'))

        # Actual run orchestration, synthetic JSON-only provider and selector.
        for name, fail_load in [('M1_FAILED_LOAD_EGRESS', True), ('M2_LAZY_MEASUREMENT_FAILURE_EGRESS', False)]:
            def orchestration():
                mockroot = HERE/'final_review_mock_outputs_v001'/name
                mockroot.mkdir(parents=True, exist_ok=False)
                out = mockroot/'run01'
                cardpath = mockroot/'mock_card.json'
                card = {'output_dir': 'run01', 'audited_row_patient_losses': 'mock_ROW.json',
                        'wall_cap_seconds': 60, 'cpu_cap_seconds': 30, 'memory_cap_bytes': 2147483648,
                        'output_cap_bytes': 1048576, 'numerical_call_caps': {}}
                cardpath.write_text(json.dumps(card), encoding='utf-8')
                old = {p: {'arms': {runner.OLD_ROW: {'available': p in runner.VALID,
                       'observed_gradient': 0. if p in runner.VALID else None,
                       'squared_error': .23006225293258906 if p in runner.VALID else None}}} for p in runner.PATIENTS}
                (mockroot/'mock_ROW.json').write_text(json.dumps(old), encoding='utf-8')
                events = []

                class Provider:
                    def __init__(self, root, contract):
                        self.loaded = False
                        self.images = {p: object() for p in runner.PATIENTS}
                        self.observations = {p: 0. if p in runner.VALID else None for p in runner.PATIENTS}
                        self.measurement_attempts = 0
                    def load(self):
                        events.append('load_attempt')
                        if fail_load:
                            raise RuntimeError('REVIEW_MOCK_LOAD_FAILURE')
                        self.loaded = True
                    def stats(self):
                        return {'loaded': self.loaded, 'measurement_attempts': self.measurement_attempts}
                    @property
                    def measurement_metadata(self):
                        self.measurement_attempts += 1
                        events.append('measurement_attempt')
                        raise RuntimeError('REVIEW_MOCK_LAZY_MEASUREMENT_FAILURE')
                    def snapshot(self):
                        events.append('snapshot')
                        return {'stats': self.stats(), 'events': list(events), 'numeric_payloads': 0}

                class Selector:
                    def __init__(self, out, guard, learner_module, provider):
                        self.out = out
                        self.prep_journal, self.fit_journal, self.prediction_journal = [], [], []
                        self.selections, self.shrink_journal, self.arithmetic_journal = [], [], []
                        self.score_calls = 0
                    def select(self, patient, arm):
                        self.selections.append({'held': patient, 'arm': arm})
                        self.score_calls += 1
                        return {'available': patient in runner.VALID, 'squared_error': 1. if patient in runner.VALID else None}
                    def checkpoint(self):
                        runner.save(self.out/'mock_selection_journal.json', self.selections)

                stdout = io.StringIO()
                with (patch.object(runner, 'ROOT', mockroot), patch.object(runner, 'validate_card',
                      return_value=(cardpath, card, {})), patch.object(cached, 'CachedProvider', Provider),
                      patch.object(runner, 'Engine', Selector), contextlib.redirect_stdout(stdout)):
                    result = runner.run('mock_card.json')
                cache_snapshot = json.loads((out/'cache_journal.json').read_text(encoding='utf-8'))
                summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
                manifest = json.loads((out/'output_manifest.json').read_text(encoding='utf-8'))
                return {'result': result, 'summary': summary, 'cache_snapshot': cache_snapshot, 'manifest': manifest,
                        'files': {p.relative_to(mockroot).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                                  for p in mockroot.rglob('*') if p.is_file()}, 'stdout': stdout.getvalue(),
                        'mock_selector_public_fit_calls': 0, 'card_validation_mocked': True}

            value, row = attempt('mock', name, orchestration)
            row['egress'] = value
            check(name+'_failed_summary_and_manifest', value is not None and
                  value['summary']['status'] == 'FAILED_COMPUTATION_UNCERTAIN' and
                  value['summary']['gate']['decision'] == 'UNCERTAIN_COMPUTATION_NOT_EFFICACY' and
                  len(value['manifest']['files']) >= 4 and value['summary']['counts']['total_supervised_fit_attempts'] == 0)
            if value is not None:
                cache_stats = value['cache_snapshot']['stats']
                check(name+'_lazy_read_snapshot_order', cache_stats['measurement_attempts'] == (0 if fail_load else 1) and
                      (fail_load or value['cache_snapshot']['events'].index('measurement_attempt') <
                       value['cache_snapshot']['events'].index('snapshot')), value['cache_snapshot'])
                if not fail_load:
                    check(name+'_candidate_futility_three_controls_stay_unknown',
                          value['summary']['counts']['outer_selections'] == 8 and
                          value['summary']['uncomputed_controls'] == [runner.MEAN, runner.SHRUNK, runner.HARD_MAX])
            save()

    state['source_hash_checks_after'] = {name: {'sha256': digest(ROOT/name), 'matches': digest(ROOT/name) == expected}
                                         for name, expected in PINS.items()}
    check('ALL_FROZEN_SOURCES_UNCHANGED', all(v['matches'] for v in state['source_hash_checks_after'].values()))
    check('NO_NPZ_OPEN_ATTEMPTS', state['NPZ_open_attempts'] == 0)
    check('EXACT_ECONOMICAL_REVIEW_COUNTS', state['public_fit_attempts'] == 4 and state['egress_mock_attempts'] == 2 and
          state['small_oracle_attempts'] == 2 and state['arithmetic_attempts'] == 4)
    state['fit_counter_totals'] = {}
    for row in state['journal']:
        if row['kind'] == 'fit':
            counters = row.get('model', {}).get('diagnostics', row.get('diagnostics', {})).get('counters', {})
            for key, value in counters.items():
                state['fit_counter_totals'][key] = state['fit_counter_totals'].get(key, 0)+int(value)
    state['status'] = 'COMPLETED_BOUNDED_REVIEW' if all(c['passed'] for c in state['checks']) else 'COMPLETED_WITH_RETAINED_REVIEW_FAILURES'
    state['wall_seconds'] = time.monotonic()-started
    state['cpu_seconds'] = time.process_time()-cpu
    mem = psutil.Process().memory_info()
    state['process_peak_bytes'] = getattr(mem, 'peak_wset', None)
    state['scope'] = 'Computational synthetic/source review only; no efficacy, real resource success, exact feasibility, final mainline or universal theorem.'
    save()
    print(json.dumps({'status': state['status'], 'fit': state['public_fit_attempts'], 'mocks': state['egress_mock_attempts'],
                      'oracles': state['small_oracle_attempts'], 'arithmetic': state['arithmetic_attempts'],
                      'checks': len(state['checks']), 'failed_checks': [c['name'] for c in state['checks'] if not c['passed']],
                      'wall_seconds': state['wall_seconds'], 'cpu_seconds': state['cpu_seconds'],
                      'run_sha256': digest(RUN)}, indent=2))


if __name__ == '__main__':
    main()
