"""One prospectively released, generic engineering fixture; no real inputs.

This script is never a scientific efficacy test or a resource replay. Source
locks and an exclusive invocation are required. It measures a new baseline and
four finite correction fits under one native thread, including model export.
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
PATIENTS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
SIZES = (348, 295, 177, 309, 587, 691, 467, 613)
HELD = 'C1'
FIT = tuple(p for p in PATIENTS if p != HELD)
ARMS = ('ALIGNED28', 'NATIVE28', 'EDGE_GAUSSIAN_FINITE',
        'NEIGHBOR_GLOBAL_NATIVE_FINITE')
KIND = 'M1_ALIGNED_RELATION_RESOURCE_V1'
FIXED_CAPS = {'body_wall_seconds': 600, 'CPU_seconds': 300,
              'OS_peak_memory_bytes': 2**31, 'output_bytes': 2**24,
              'processes': 1, 'native_threads': 1, 'retries': 0}


def contained(path):
    result = pathlib.Path(path)
    if not result.is_absolute():
        result = ROOT / result
    result = result.resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError('Resource path escapes sole repository')
    return result


def digest(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def validate_release(path):
    path = contained(path)
    release = json.loads(path.read_text(encoding='utf-8-sig'))
    if (release['kind'] != KIND or release['invocations_max'] != 1 or
            release['fit_cap'] != 5 or release['stopping_caps'] != FIXED_CAPS or
            release['held'] != HELD or tuple(release['fit_ids']) != FIT or
            tuple(release['arms']) != ARMS or release['seed'] != 42 or
            release['lambda'] != .01 or release['real_inputs'] != 0):
        raise ValueError('New fixed resource release changed')
    for name, pin in release['source_locks'].items():
        item = contained(name)
        if item.stat().st_size != pin['bytes'] or digest(item) != pin['sha256']:
            raise ValueError('Resource source lock mismatch: '+name)
    out = contained(release['output_dir'])
    if out != ROOT / 'work/research_20261002/aligned_resource/run01':
        raise ValueError('Only the single new ignored fixture output allowed')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Existing resource output; no replay or retry')
    return path, release, out


def run(path):
    path, release, out = validate_release(path)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'invocation.json').open('x', encoding='utf-8') as f:
        json.dump({'release_sha256': digest(path),
                   'started_utc': datetime.now(timezone.utc).isoformat(),
                   'invocations': 1, 'retries': 0}, f)
    started, cpu_started = time.monotonic(), time.process_time()
    counters, rows = {}, []
    sampled = 0
    peak = None
    observed_threadpools = []
    np = proc = None

    def jsonable(v):
        if np is not None and isinstance(v, np.ndarray):
            return v.tolist()
        if np is not None and isinstance(v, np.generic):
            return v.item()
        if isinstance(v, dict):
            return {str(k): jsonable(w) for k, w in v.items()}
        if isinstance(v, (list, tuple)):
            return [jsonable(w) for w in v]
        return v

    def save(name, value):
        (out/name).write_text(json.dumps(jsonable(value), indent=2,
                                       allow_nan=False)+'\n', encoding='utf-8')

    def guard():
        nonlocal peak, sampled
        if proc is not None:
            mem = proc.memory_info()
            sampled = max(sampled, mem.rss)
            # Windows supplies the process lifetime OS peak working set. RSS
            # samples do not become an invented OS peak on other platforms.
            reported = getattr(mem, 'peak_wset', None)
            if reported is not None:
                peak = max(peak or 0, reported)
        measured = max(sampled, peak or 0)
        if (time.monotonic()-started > FIXED_CAPS['body_wall_seconds'] or
                time.process_time()-cpu_started > FIXED_CAPS['CPU_seconds'] or
                measured > FIXED_CAPS['OS_peak_memory_bytes']):
            raise RuntimeError('New fixture resource stopping cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > FIXED_CAPS['output_bytes']:
            raise RuntimeError('New fixture storage stopping cap exceeded')
        if counters.get('callbacks_started', 0) > 5:
            raise RuntimeError('Resource fit cap exceeded')

    def manifest():
        files = {p.relative_to(ROOT).as_posix():
                 {'sha256': digest(p), 'bytes': p.stat().st_size}
                 for p in out.rglob('*') if p.is_file()
                 and p.name != 'output_manifest.json'}
        save('output_manifest.json', {'files': files,
                                     'bytes_without_manifest': sum(q['bytes'] for q in files.values())})

    def finish(status, error=None):
        try:
            guard()
        except Exception as exc:
            status = 'CLOSED_RESOURCE_UNCERTAINTY'
            error = {'original': error, 'final_cap_error': repr(exc)}
        result = {'status': status, 'kind': KIND,
                  'release_sha256': digest(path), 'actual_invocations': 1,
                  'retries': 0, 'fit_callbacks': counters.get('callbacks_started', 0),
                  'unused_fit_allowance': max(0, 5-counters.get('callbacks_started', 0)),
                  'unused_status': 'CLOSED_NO_RESOURCE_REPLAY',
                  'wall_seconds': time.monotonic()-started,
                  'cpu_seconds': time.process_time()-cpu_started,
                  'OS_peak_memory_bytes': peak, 'sampled_RSS_bytes': sampled,
                  'stopping_caps': FIXED_CAPS, 'counters': counters,
                  'fits': rows, 'observed_threadpools': observed_threadpools,
                  'error': error, 'real_input_payloads': 0,
                  'scientific_utility': 'NOT_TESTED_GENERIC_ENGINEERING_ONLY',
                  'coverage_limits': [
                      'Generic full-dimensional model path, not real RNA CSV parsing, image/geometry payload or source-card acquisition.',
                      'Internal BLAS/LAPACK work is represented by source-level calls/dimensions, not exhaustive floating operations.',
                      'Caps checked before/after synchronous model steps; a single native operation may overshoot before the next check.',
                      'OS peak remains NULL if process platform does not supply peak_wset; sampled RSS is reported separately.']}
        save('summary.json', result)
        manifest()
        # Include mandatory egress bytes in stopping acceptance. This changes
        # only closure metadata; it never repeats any fit/predict operation.
        try:
            guard()
        except Exception as exc:
            result.update(status='CLOSED_RESOURCE_UNCERTAINTY', final_egress_error=repr(exc))
            save('summary.json', result)
            manifest()
        print(json.dumps(jsonable(result), allow_nan=False))
        return result

    try:
        import numpy as numpy
        import psutil
        from threadpoolctl import threadpool_info, threadpool_limits
        np = numpy
        proc = psutil.Process()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src import m1_aligned_relation_v2 as learner
        with threadpool_limits(limits=1):
            observed_threadpools = [{k: p.get(k) for k in
                                    ('user_api', 'internal_api', 'num_threads', 'version')}
                                   for p in threadpool_info()]
            if any(p['num_threads'] != 1 for p in observed_threadpools):
                raise RuntimeError('Exactly one native thread required')
            rng = np.random.Generator(np.random.PCG64(42))
            images, truths = {}, {}
            for number, (patient, n) in enumerate(zip(PATIENTS, SIZES)):
                embeddings = rng.standard_normal((n, 768))
                # Generic context and low-rank image signal; used only for
                # numerical dimensions and cost, never favorable efficacy.
                embeddings[:, :8] += (number-3.5)*.05
                width = math.ceil(math.sqrt(n))
                coords = np.column_stack((np.arange(n) % width, np.arange(n) // width)).astype(float)
                depth = coords[:, 1]/max(1, coords[:, 1].max())
                tumor = (np.arange(n) % 3 != 0).astype(float)
                anchor = tumor.copy()
                depth[anchor == 0] = 0.
                metadata = np.column_stack((depth, anchor, tumor, 1-tumor))
                ids = tuple(f'{i:06d}' for i in range(n))
                images[patient] = {'patient': patient, 'native_ids': ids,
                                   'embeddings': embeddings, 'he_metadata': metadata,
                                   'grid_coordinates': coords}
                y = np.clip(.002+.0002*embeddings[:, 0]+.0001*rng.standard_normal(n), 1e-8, .01)
                valid = np.ones(n, dtype=bool)
                valid[::13] = False
                y[~valid] = np.nan
                truths[patient] = {'patient': patient, 'native_ids': ids,
                                   'y_fraction': y, 'valid': valid}
            save('fixture.json', {'seed': 42, 'sizes': dict(zip(PATIENTS, SIZES)),
                                  'total_native_rows': 3487, 'fit_ids': FIT,
                                  'held': HELD, 'embedding_width': 768,
                                  'he_metadata_width': 4, 'valid_rule': 'generic every13th invalid',
                                  'target_generation': 'Generic positive linear+noise fraction; not a scientific validation.'})
            guard()
            rows.append({'arm': 'SHARED_BASELINE', 'status': 'ATTEMPTED'})
            save('fit_journal.json', rows)
            preparation = learner.prepare({p: images[p] for p in FIT},
                                          {p: truths[p] for p in FIT}, FIT, counters)
            rows[-1]['status'] = 'RETURNED_ACCEPTED'
            guard()
            for arm in ARMS:
                rows.append({'arm': arm, 'lambda': .01, 'status': 'ATTEMPTED'})
                save('fit_journal.json', rows)
                model = learner.fit(preparation, arm, .01, counters)
                packet = learner.predict(model, images[HELD], counters)
                raw, field = np.asarray(packet['raw_field']), np.asarray(packet['clipped_field'])
                if (packet.get('status') != 'CERTIFIED_FINITE_FIELD' or
                        raw.shape != (SIZES[2],) or not np.isfinite(raw).all()
                        or not np.array_equal(field, np.clip(raw, 0, 1))
                        or tuple(packet['native_ids']) != images[HELD]['native_ids']):
                    raise ValueError('Resource complete raw/clipped field contract failed')
                state = learner.model_state(model)
                np.savez_compressed(out/(arm+'_model.npz'), **state['arrays'])
                save(arm+'_model.json', state['metadata'])
                np.savez_compressed(out/(arm+'_field.npz'), raw_field=raw, clipped_field=field,
                                    native_ids=np.asarray(images[HELD]['native_ids']))
                rows[-1].update(status='RETURNED_ACCEPTED', native_field_rows=len(raw))
                save('fit_journal.json', rows)
                guard()
            if (counters.get('callbacks_started') != 5 or
                    counters.get('baseline_fit_callbacks') != 1 or
                    counters.get('correction_fit_callbacks') != 4):
                raise ValueError('Exactly one baseline/four correction callbacks required')
            return finish('CLOSED_RESOURCE_ACCEPTED')
    except Exception as exc:
        if rows and rows[-1]['status'] == 'ATTEMPTED':
            rows[-1].update(status='FAILED_UNCERTAIN', error=repr(exc),
                            failed_coefficient='NOT_AVAILABLE_FROM_EXCEPTION')
            if hasattr(exc, 'diagnostics'):
                arrays = {}
                def split(value, name):
                    if np is not None and isinstance(value, np.ndarray):
                        arrays[name] = value
                        return {'saved_array': name, 'shape': list(value.shape), 'dtype': str(value.dtype)}
                    if isinstance(value, dict):
                        return {str(k): split(v, name+'__'+str(k)) for k, v in value.items()}
                    if isinstance(value, (tuple, list)):
                        return [split(v, name+'__'+str(i)) for i, v in enumerate(value)]
                    if np is not None and isinstance(value, np.generic):
                        value = value.item()
                    if isinstance(value, float) and not math.isfinite(value):
                        return {'nonfinite_diagnostic': repr(value)}
                    return value
                rows[-1]['diagnostics'] = split(exc.diagnostics, 'diagnostics')
                if arrays:
                    np.savez_compressed(out/'failed_diagnostic_arrays.npz', **arrays)
                    rows[-1]['diagnostic_array_file'] = 'failed_diagnostic_arrays.npz'
            save('fit_journal.json', rows)
        return finish('CLOSED_RESOURCE_UNCERTAINTY',
                      {'message': repr(exc), 'traceback': traceback.format_exc()})


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('One new root resource-release path required')
    result = run(sys.argv[1])
    raise SystemExit(0 if result['status'] == 'CLOSED_RESOURCE_ACCEPTED' else 1)
