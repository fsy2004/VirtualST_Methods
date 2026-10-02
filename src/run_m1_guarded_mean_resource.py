"""One D137 resource fixture, three new correction fits, no real inputs."""
import time
START = time.monotonic()
CPU_START = time.process_time()
from pathlib import Path
import json
import hashlib
import sys
import traceback

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src import m1_guarded_mean_learner as learner
from src.run_m1_guarded_mean_real_v1 import snapshot, save, exact_shrink_beta

ROOT = Path('C:/Users/fsy/Desktop/VirtualST_Methods')


def fixture():
    rng = np.random.default_rng(42)
    images, truths, baselines = {}, {}, {}
    for j in range(6):
        patient, n = 'RESOURCE_'+str(j), 875
        embeddings = rng.normal(size=(n, 768))+.03*j
        anchored = np.arange(n) < n-75
        depth = np.full(n, np.nan)
        depth[anchored] = np.linspace(0, 1, anchored.sum())
        operator = np.zeros(n)
        centered = depth[anchored]-depth[anchored].mean()
        operator[anchored] = centered/np.sum(centered**2)
        images[patient] = learner.ImagePatient(patient, embeddings, depth, anchored,
            anchored.copy(), ~anchored, np.ones(n, bool), operator)
        # Fixed synthetic offset, no nuisance training or fitted baseline.
        baselines[patient] = np.full(n, .001)
        if j < 4:
            y = np.clip(.001+.00005*np.tanh(embeddings[:, 0])+rng.normal(0, .00008, n), 0, 1)
            truths[patient] = learner.FitTruth(patient, y, np.ones(n, bool), operator, True)
    return images, truths, baselines


def run(folder):
    out = Path(folder).resolve()
    expected = ROOT/'work/m1_guarded_mean_resource_v001'
    if out != expected.resolve() or (out.exists() and any(out.iterdir())):
        raise ValueError('Only the one empty registered resource directory is allowed')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as handle:
        json.dump({'kind': 'D137_RESOURCE_ENGINEERING_ONLY', 'seed': 42,
            'native_fitting_rows': 3500, 'feature_dimension': 773, 'fit_cap': 3,
            'baseline_fits': 0, 'threads': 1, 'processes': 1}, handle)
    proc = psutil.Process()
    sampled = proc.memory_info().rss
    attempts = []
    forwards, shrink_calls = 0, 0

    def guard():
        nonlocal sampled
        mem = proc.memory_info()
        sampled = max(sampled, mem.rss)
        peak = max(sampled, getattr(mem, 'peak_wset', sampled))
        if (time.monotonic()-START > 180 or time.process_time()-CPU_START > 120 or
                peak > 1024**3 or sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 8*1024**2):
            raise RuntimeError('One prospective resource-fixture ceiling exceeded')

    try:
        with threadpool_limits(limits=1):
            images, truths, baselines = fixture()
            fitting = tuple(sorted(truths))
            prep = learner.prepare_fitting({p: images[p] for p in fitting}, truths,
                                           {p: baselines[p] for p in fitting})
            guard()
            for arm in (learner.GUARD, learner.HARD_MAX, learner.MEAN):
                attempts.append({'arm': arm, 'lambda': .01, 'tau': None, 'status': 'STARTED'})
                save(out/'correction_journal.json', attempts)
                guard()
                try:
                    model = learner.fit_correction(prep, arm, .01, None)
                    if model.status not in ('CONVERGED', 'ZERO_CORRECTION'):
                        raise ValueError('Fixture correction certificate not accepted')
                    attempts[-1].update(status='CONVERGED', diagnostics=model.diagnostics)
                    snapshot(out/(arm+'__model.npz'), learner.model_snapshot(model))
                    for recipient in ('RESOURCE_4', 'RESOURCE_5'):
                        forwards += 1
                        packet = learner.predict_correction(model, images[recipient], {'field': baselines[recipient]})
                        if packet['field'].shape != (875,) or not np.array_equal(packet['field'], np.clip(packet['unclipped_field'], 0, 1)):
                            raise ValueError('Full resource forward contract failed')
                        snapshot(out/(arm+'__'+recipient+'.npz'), packet)
                        if arm == learner.MEAN:
                            shrink_calls += 1
                            shrink = exact_shrink_beta(baselines[recipient], packet['correction'],
                                images[recipient].operator, 0.)
                            attempts[-1].setdefault('engineering_scalar_work', []).append(
                                {k: v for k, v in shrink.items() if k not in ('field', 'raw')})
                    save(out/'correction_journal.json', attempts)
                    guard()
                except Exception as exc:
                    attempts[-1].update(status='FAILED', error=repr(exc))
                    if hasattr(exc, 'diagnostics'):
                        attempts[-1]['diagnostics'] = exc.diagnostics
                    save(out/'correction_journal.json', attempts)
                    raise
            stats = {name: getattr(prep, name) for name in ('H', 'h', 'T', 'r', 'sigma', 'c_F', 'N0', 'patients', 'report_patients', 'native_counts')}
            stats.update(feature_mean=prep.feature_map.mean, feature_sd=prep.feature_map.sd)
            snapshot(out/'synthetic_statistics.npz', stats)
            guard()
        result = {'status': 'PASS_RESOURCE_FIXTURE_NOT_SCIENCE', 'seed': 42,
            'fit_calls': len(attempts), 'baseline_fit_calls': 0, 'real_numeric_input_reads': 0,
            'correctness_callback_budget_used': 0, 'generic_oracle_optimizations': 0,
            'feature_map_fits': 1, 'preparation_eigendecompositions': 1,
            'native_fitting_rows': 3500, 'feature_dimension': 773, 'prediction_calls': forwards,
            'scalar_optimizations': shrink_calls, 'correction_diagnostics': attempts,
            'wall_seconds': time.monotonic()-START, 'cpu_seconds': time.process_time()-CPU_START,
            'max_sampled_rss_bytes': sampled,
            'windows_peak_working_set_bytes': getattr(proc.memory_info(), 'peak_wset', None),
            'output_bytes_before_record': sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
            'source_locks': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                ('src/m1_guarded_mean_learner.py', 'src/m1_relative_risk_learner_v2.py',
                 'src/run_m1_guarded_mean_real_v1.py', 'src/run_m1_guarded_mean_resource.py')},
            'threads': 1, 'processes': 1, 'benefit_established': False,
            'limit': 'One generic engineering workload, no real utility, patient transfer or guaranteed cost bound.'}
        save(out/'fixture.json', result)
        guard()
        print(json.dumps({k: result[k] for k in ('status', 'fit_calls', 'wall_seconds', 'cpu_seconds',
            'max_sampled_rss_bytes', 'windows_peak_working_set_bytes', 'output_bytes_before_record')}))
    except Exception as exc:
        save(out/'failure.json', {'status': 'RESOURCE_FIXTURE_FAILED_NO_REPLAY', 'error': repr(exc),
            'traceback': traceback.format_exc(), 'attempts': attempts, 'prediction_attempts': forwards,
            'wall_seconds': time.monotonic()-START, 'cpu_seconds': time.process_time()-CPU_START})
        raise


if __name__ == '__main__':
    run(sys.argv[1])
