"""Exactly one D133 synthetic resource fixture, never efficacy evidence."""
import time
START = time.monotonic()
CPU_START = time.process_time()
from pathlib import Path
import sys
import json
import traceback
import hashlib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_soft_reference_learner import ImagePatient, FitTruth, model_snapshot as baseline_snapshot
from src.m1_relative_risk_data import BaselineProvider
from src import m1_relative_risk_learner as learner
from src.run_m1_relative_risk_real import _snapshot, exact_shrink, CANDIDATE, MEAN, ABSOLUTE
from src.run_m1_soft_reference_real import save


def fixture():
    rng = np.random.default_rng(42)
    images, truths = {}, {}
    for j in range(6):
        p = 'RESOURCE_'+str(j); n = 875
        x = rng.normal(size=(n, 768))+.03*j
        anchored = np.arange(n) < n-75
        depth = np.full(n, np.nan); depth[anchored] = np.linspace(0, 1, anchored.sum())
        a = np.zeros(n); u = depth[anchored]
        a[anchored] = (u-u.mean())/np.sum((u-u.mean())**2)
        images[p] = ImagePatient(p, x, depth, anchored, anchored.copy(), ~anchored,
                                 np.ones(n, bool), a)
        if j < 4:
            # Arbitrary generic resource workload, independent small row noise;
            # its behavior cannot establish the scientific risk hypothesis.
            y = np.clip(.001 + .00005*np.tanh(x[:, 0]) + rng.normal(0, .00008, n), 0, 1)
            truths[p] = FitTruth(p, y, np.ones(n, bool), a, True)
    return images, truths


def run(folder):
    out = Path(folder).resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as handle:
        json.dump({'kind':'D133_SYNTHETIC_RESOURCE_ONLY', 'seed':42, 'native_fitting_rows':3500,
                   'embedding_columns':768, 'correction_columns':773, 'fit_cap':8,
                   'threads':1, 'processes':1}, handle)
    proc = psutil.Process(); sampled = proc.memory_info().rss
    events, corrections = [], []
    provider = None

    def guard():
        nonlocal sampled
        memory = proc.memory_info(); sampled = max(sampled, memory.rss)
        peak = max(sampled, getattr(memory, 'peak_wset', sampled))
        if (time.monotonic()-START > 180 or time.process_time()-CPU_START > 120 or
            peak > 1024**3 or sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 8*1024**2):
            raise RuntimeError('One prospective resource fixture cap exceeded')

    def event(name, detail):
        events.append({'event':name, **detail})
        save(out/'baseline_events.json', events); guard()

    try:
        with threadpool_limits(limits=1):
            images, truths = fixture()
            fitting = tuple(sorted(truths))
            provider = BaselineProvider(images, truths, callback=event)
            fields = provider.crossfit(fitting)
            prep = learner.prepare_fitting({p:images[p] for p in fitting}, truths, fields)
            guard()
            # Include the full-F nuisance refit plus two image-only recipients.
            baseline_packets = {p:provider.predict(fitting, p) for p in images if p not in fitting}
            for arm in (CANDIDATE, ABSOLUTE, MEAN):
                corrections.append({'arm':arm, 'status':'STARTED'}); save(out/'correction_journal.json', corrections); guard()
                try:
                    model = learner.fit_correction(prep, arm, .01, .1 if arm != MEAN else None)
                    if model.status not in ('CONVERGED', 'ACCEPTED', 'ZERO_CORRECTION'): raise RuntimeError('Unaccepted fixture fit')
                    corrections[-1].update(status='CONVERGED', diagnostics=model.diagnostics)
                    _snapshot(out/(arm+'__model.npz'), learner.model_snapshot(model))
                    for recipient, baseline in baseline_packets.items():
                        packet = learner.predict_correction(model, images[recipient], baseline)
                        if (packet['field'].shape != (875,) or not np.isfinite(packet['field']).all() or
                            not np.array_equal(packet['field'], np.clip(packet['unclipped_field'], 0, 1))):
                            raise RuntimeError('Complete fixture prediction contract failed')
                        _snapshot(out/(arm+'__'+recipient+'.npz'), packet)
                        if arm == MEAN:
                            shrink = exact_shrink(baseline['field'], packet['unclipped_field']-baseline['field'],
                                                  images[recipient].operator, 0.)
                            corrections[-1].setdefault('resource_scalar_shrink', []).append(
                                {k:v for k,v in shrink.items() if k != 'field'})
                    guard()
                except Exception as exc:
                    corrections[-1].update(status='FAILED', error=repr(exc))
                    if hasattr(exc, 'diagnostics'): corrections[-1]['diagnostics'] = exc.diagnostics
                    save(out/'correction_journal.json', corrections); raise
            if len(provider.fit_journal) != 5 or len(corrections) != 3:
                raise RuntimeError('Fixture eight-fit identity failed')
            # One full baseline state represents deploy storage cost; no labels.
            _snapshot(out/'baseline_model.npz', baseline_snapshot(provider.models[fitting]))
            stats = {k:getattr(prep,k) for k in ('H','h','T','r','sigma','c_F','N0','patients','report_patients')}
            _snapshot(out/'sufficient_statistics.npz', stats)
            save(out/'correction_journal.json', corrections)
            save(out/'baseline_journal.json', {'preparations':provider.preparation_journal,
                 'fits':provider.fit_journal, 'predictions':provider.prediction_journal})
            guard()
        memory = proc.memory_info()
        result = {'status':'PASS_RESOURCE_FIXTURE_NOT_SCIENCE', 'seed':42,
            'real_numeric_input_reads':0, 'benefit_established':False, 'fit_calls':8,
            'baseline_counts':provider.stats(), 'correction_fit_calls':len(corrections),
            'correction_diagnostics':corrections, 'wall_seconds':time.monotonic()-START,
            'cpu_seconds':time.process_time()-CPU_START, 'max_sampled_rss_bytes':sampled,
            'windows_peak_working_set_bytes':getattr(memory,'peak_wset',None),
            'output_bytes_before_record':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
            'source_locks':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                ('src/m1_relative_risk_learner.py','src/m1_relative_risk_data.py',
                 'src/run_m1_relative_risk_real.py','src/run_m1_relative_risk_resource.py')},
            'threads':1, 'processes':1}
        save(out/'fixture.json',result); guard()
        print(json.dumps({k:result[k] for k in ('status','fit_calls','wall_seconds','cpu_seconds',
            'max_sampled_rss_bytes','windows_peak_working_set_bytes','output_bytes_before_record')}))
    except Exception as exc:
        save(out/'failure.json', {'status':'RESOURCE_FIXTURE_FAILED_NO_REPLAY',
            'error':repr(exc),'traceback':traceback.format_exc(), 'events':events,'correction_attempts':corrections,
            'baseline_counts':None if provider is None else provider.stats(),
            'wall_seconds':time.monotonic()-START,'cpu_seconds':time.process_time()-CPU_START})
        raise


if __name__ == '__main__': run(sys.argv[1])
