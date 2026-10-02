"""D137 root essential evaluator/caching/failure checks, four mock fits only."""
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import tempfile
import traceback
import sys

import numpy as np
from src import run_m1_guarded_mean_real_v1 as runner

CHECKS = []
MOCK_FITS = []


def check(label, condition):
    CHECKS.append({'label': label, 'passed': bool(condition)})
    if not condition:
        raise AssertionError(label)


def run():
    b = np.array([.2, .8])
    delta = np.array([-.8, .8])
    a = np.array([-1., 1.])
    result = runner.exact_shrink_beta(b, delta, a, 4000.)
    check('saved-beta interior root and common final score', abs(result['alpha']-.125) < 1e-14
          and result['squared_error'] < 1e-18)
    result = runner.exact_shrink_beta(b, delta, a, 6000.)
    check('clipping-event optimum and smallest plateau alpha', abs(result['alpha']-.25) < 1e-14
          and result['predicted_gradient'] == 5000. and result['squared_error'] == 1000000.)
    result = runner.exact_shrink_beta(b, np.zeros(2), a, 4000.)
    check('flat exact tie retains zero alpha', result['alpha'] == 0.)
    image = SimpleNamespace(embeddings=np.zeros((2, 768)), operator=a)
    raw = np.array([-.1, .1])
    packet = {'field': np.clip(raw, 0, 1), 'unclipped_field': raw}
    score = runner.score_prediction(packet, image, 1000.)
    check('signed raw report is not clipped safety', score['squared_error'] == 250000.
          and score['raw_fitting_field_diagnostic']['squared_error'] == 0.)
    unavailable = runner.score_prediction(packet, image, None)
    check('unavailable label retains complete field', not unavailable['available']
          and unavailable['native_field_available'])
    try:
        runner.score_prediction({**packet, 'field': raw}, image, 1000.)
    except ValueError:
        check('unclipped field cannot masquerade as deployment', True)
    else:
        raise AssertionError('bad clip accepted')

    rows = {p: {'data_available': p in runner.VALID,
                'arms': {runner.CANDIDATE: {'available': p in runner.VALID, 'squared_error': .8},
                         runner.OLD_ROW: {'available': p in runner.VALID, 'squared_error': 1.}}}
            for p in runner.PATIENTS}
    check('fixed conjunction passes meaningful mean and six wins', runner.evaluate_gate(rows, (runner.OLD_ROW,))['passed'])
    for j, p in enumerate(runner.VALID):
        rows[p]['arms'][runner.CANDIDATE]['squared_error'] = .1 if j < 2 else 1.1
    gate = runner.evaluate_gate(rows, (runner.OLD_ROW,))
    check('mean gain with two wins fails conjunction', not gate['passed']
          and gate['comparisons'][runner.OLD_ROW]['relative_mse_gain'] > .1
          and gate['comparisons'][runner.OLD_ROW]['strict_wins'] == 2)
    rows['C1']['data_available'] = True
    try:
        runner.evaluate_gate(rows, (runner.OLD_ROW,))
    except ValueError:
        check('no measurement-set substitution', True)
    else:
        raise AssertionError('changed availability accepted')

    temp_parent = runner.ROOT/'work/research_20261002/guarded_runner_tests'
    temp_parent.mkdir(parents=True, exist_ok=True)
    # Temporary fixtures are retained under work; no raw/scientific inputs.
    temp = Path(tempfile.mkdtemp(prefix='first_', dir=temp_parent))
    old_card = temp/'old_card.json'
    runner.save(old_card, {'kind': 'M1_RELATIVE_RISK_CORRECTION_REAL_V2'})
    try:
        runner.validate_card(old_card)
    except ValueError:
        check('old card rejected before any input or invocation', True)
    else:
        raise AssertionError('old card accepted')

    class DeliberateFailure(Exception):
        def __init__(self):
            self.diagnostics = {'status': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY',
                                'counters': {'fit_calls': 1}, 'reason': 'DELIBERATE_MOCK_CERT_REJECTION'}

    class MockLearner:
        @staticmethod
        def fit_correction(prep, arm, lambda_, tau):
            MOCK_FITS.append({'arm': arm, 'lambda': lambda_, 'tau': tau})
            if lambda_ == .1:
                raise DeliberateFailure()
            # A coherent zero/null packet lets the new mandatory arithmetic
            # audit run while this fixture still tests orchestration only.
            return SimpleNamespace(status='CONVERGED', arm=arm, lambda_=lambda_,
                diagnostics={'counters': {'fit_calls': 1}, 'certificate': {
                    'certificate_type': 'EXACT_ZERO_H_NULLSPACE',
                    'native_q': 0., 'report_losses': [0., 0.]}}, coef=np.zeros(773))

        @staticmethod
        def model_snapshot(model):
            return {'coef': model.coef}

    class MockProvider:
        images = {}
        observations = {}
        preparations = 0

        def prepare(self, fitting):
            self.preparations += 1
            return SimpleNamespace(H=np.zeros((773, 773)), h=np.zeros(773),
                                   T=np.zeros((2, 773)), r=np.array([1., -1.]), N0=.3)

    provider = MockProvider()
    engine = runner.Engine(temp, lambda: None, MockLearner, provider)
    fitting = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
    for lambda_ in runner.MENU:
        try:
            engine.model(fitting, runner.CANDIDATE, lambda_)
        except DeliberateFailure:
            pass
    before = len(MOCK_FITS)
    engine.model(tuple(reversed(fitting)), runner.CANDIDATE, .001)
    check('same-F exact config cache prevents duplicate callback', len(MOCK_FITS) == before == 4
          and provider.preparations == 1)
    saved = json.loads((temp/'correction_journal.json').read_text(encoding='utf-8'))
    failed = [x for x in saved['fits'] if x['status'] == 'FAILED']
    check('attempt and failed certificate diagnostics survive', len(saved['fits']) == 4
          and len(failed) == 1 and failed[0]['diagnostics']['counters']['fit_calls'] == 1)
    check('immutable four configs and tauNone', [v['lambda'] for v in MOCK_FITS] == list(runner.MENU)
          and all(v['tau'] is None for v in MOCK_FITS))
    check('fit key preserves arm distinction', runner.model_key(fitting, runner.CANDIDATE, .001)[0]
          != runner.model_key(fitting, runner.MEAN, .001)[0])


if __name__ == '__main__':
    failure = None
    try:
        run()
    except Exception as exc:
        failure = repr(exc)
        traceback.print_exc()
    print('D137_ROOT_JOURNAL='+json.dumps({'status': 'PASS' if failure is None else 'FAILED',
        'checks': CHECKS, 'mock_fit_callbacks': MOCK_FITS, 'scientific_fits': 0,
        'generic_oracles': 0, 'real_NPZ_array_parses': 0, 'failure': failure}, allow_nan=False))
    sys.exit(1 if failure else 0)
