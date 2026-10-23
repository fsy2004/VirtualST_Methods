"""ONE released, bounded, invented-CPU initial-chain diagnosis; zero updates.

The parent imports stdlib and the declared psutil only. The worker imports the
frozen v001 production path only after exact root release/pin admission. This is
neither an optimization run nor a scientific efficacy test.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[3]
SCOPE = Path(__file__).resolve().parent
WORK = REPO / 'work/research_hub_20261016/image_context_measure_v002'
PYTHON = Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
MAX_SECONDS, MAX_RSS, MAX_OUTPUT = 60., 1073741824, 16777216


def expected_paths():
    packages = {
        'image_context_measure_v001': '__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001': '__init__ contracts learning model objective persistence',
        'native_response_optimized_v001': '__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002': '__init__ operator solver',
        'he_st_tokens_v001': '__init__ loader',
    }
    paths = ['src/virtualst/__init__.py']
    paths += ['src/virtualst/' + package + '/' + name + '.py'
              for package, names in packages.items() for name in names.split()]
    paths += [
        'tests/native_response_optimized_v001/_fixtures.py',
        'tests/research_hub_20261016/image_context_measure_v001/fixtures_v001.py',
        'tests/research_hub_20261016/image_context_measure_v001/test_integration_v001.py',
        'tests/research_hub_20261016/image_context_measure_v001/run_bounded_v001.py',
        'tests/research_hub_20261016/image_context_measure_v002/diagnose_initial_v001.py',
    ]
    return sorted(paths)


def record(relative):
    data = (REPO / relative).read_bytes()
    return {'path': relative, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def worker(output):
    # Entry is private to the root-released parent. No optimizer is constructed.
    sys.path.append(str(USER_SITE))
    sys.path.insert(0, str(REPO / 'src'))
    sys.path.insert(0, str(REPO / 'tests/research_hub_20261016/image_context_measure_v001'))
    import torch
    from torch.nn import functional as F
    from unittest.mock import patch
    from fixtures_v001 import make_system
    torch.set_num_threads(1)
    output = Path(output)
    def stats(value):
        v = value.detach().to(torch.float64)
        return {'shape': list(v.shape), 'min': float(v.min()), 'max': float(v.max()),
                'mean': float(v.mean()), 'L2': float(v.norm()), 'max_abs': float(v.abs().max()),
                'query': v[0].tolist(), 'sender': v[1].tolist() if len(v) > 1 else None}
    def forbidden_optimizer(*a, **kw):
        raise AssertionError('No optimizer construction/update is released')
    with patch.object(torch.optim, 'Adam', forbidden_optimizer):
        system, scenes, cases, session, calls = make_system(
            output / 'fixture', programs=1, width=8, learning=True)
        model = system.model
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ancestry = {k: v.clone() for k, v in system.ancestry.items()}
        stages, diagnostics, objective = [], [], torch.zeros((), dtype=torch.float64)
        denominator = {c.patient_id: int(c.observed.sum()) for c in cases}
        # Independent expansion uses the actual bank/tail features and unchanged
        # v001 equations. Both manual and production rows are compared before a
        # single backward, which does not mutate parameters.
        for case in cases:
            scene = case.scene
            with scene.bank.lease([scene.case_id]):
                chunks = [scene.bank.rows(scene.case_id, s, min(s+system.limits.row_block, len(scene.support_ids)))
                          for s in range(0, len(scene.support_ids), system.limits.row_block)]
                raw = {name: torch.cat([getattr(c, name) for c in chunks])
                       for name in ('local', 'context', 'rgb', 'geometry')}
                features = model.features(scene, system.limits.row_block)
                zpre = model.core.encoder[0](features)
                z = F.silu(zpre)
                context = (z[scene.graph.indices] * scene.graph.weights[:, :, None]).sum(1)
                h = torch.cat((z, context, z*context), 1)
                amp_pre = model.core.amplitude(h)
                a = F.softplus(amp_pre) + 1e-12
                qpre = model.core.modulation(h)
                q = torch.tanh(qpre)
                d = model.core.D-model.core.D.mean(1, keepdim=True)
                logits = model.core.V[None].expand(len(features), -1, -1) + torch.einsum('tr,kr,rg->tkg', q, model.core.S, d)
                profile = torch.softmax(logits, -1)
                mu = torch.einsum('tk,tkg->tg', a, profile)
                actual = model.rows(features, scene.graph, 0, len(features))
                torch.testing.assert_close(actual, mu, rtol=0, atol=0)
                values = dict(features=features, encoder_pre=zpre, encoder=z,
                              context=context, h=h, amplitude_pre=amp_pre,
                              amplitude=a, modulation_pre=qpre, q=q,
                              logits=logits, profile=profile, mu=mu)
                for v in values.values(): v.retain_grad()
                pred = mu[case.observed]
                loss = (pred-case.counts[case.observed]*pred.log()).sum()/denominator[case.patient_id]/len(denominator)
                objective = objective+loss
                sat = {'q_derivative_abs_query': (1-q[0].square()).detach().tolist(),
                       'q_abs_ge_0_99_fraction': float((q.detach().abs() >= .99).to(torch.float64).mean()),
                       'amplitude_derivative_query': torch.sigmoid(amp_pre[0]).detach().tolist(),
                       'encoder_sigmoid_query': torch.sigmoid(zpre[0]).detach().tolist()}
                diagnostics.append({'case_id': scene.case_id, 'patient_id': case.patient_id,
                    'target_query': case.counts[0].tolist(), 'observed_entries': int(case.observed.sum()),
                    'graph_indices': scene.graph.indices.tolist(), 'graph_weights': scene.graph.weights.tolist(),
                    'bank': {k: stats(v.flatten(1)) for k, v in raw.items()},
                    'stages': {k: stats(v) for k, v in values.items()}, 'saturation': sat,
                    'initial_parameters': {'V': model.core.V.detach().tolist(), 'S': model.core.S.detach().tolist(),
                                           'D': model.core.D.detach().tolist(), 'centered_D': d.detach().tolist()},
                    'equation_exact_equal': True})
                stages.append((raw, values))
        # Exactly one patient-balanced native objective backward; no step/replay.
        objective.backward()
        for result, (_, values) in zip(diagnostics, stages):
            result['initial_covectors'] = {k: None if v.grad is None else stats(v.grad)
                                           for k, v in values.items()}
        differences = {}
        for group, names in [('bank', ('local', 'context', 'rgb', 'geometry')),
                             ('stages', tuple(stages[0][1]))]:
            left, right = (stages[0][0], stages[1][0]) if group == 'bank' else (stages[0][1], stages[1][1])
            differences[group] = {k: stats((left[k]-right[k]).flatten(1)) for k in names}
        grads = {n: None if p.grad is None else {'L2': float(p.grad.norm()),
                  'max_abs': float(p.grad.abs().max()), 'finite': bool(torch.isfinite(p.grad).all())}
                 for n, p in model.named_parameters() if p.requires_grad}
        unchanged = all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        ancestry_unchanged = all(torch.equal(v, system.ancestry[k]) for k, v in ancestry.items())
        if not unchanged or not ancestry_unchanged: raise AssertionError('Backward mutated predictor/ancestry')
        counts = system.ledger.counts
        if any(counts.get(k, 0) for k in ('joint_attempts', 'joint_commits', 'joint_rollbacks')):
            raise AssertionError('Fitting was entered')
        imports = {n: str(m.__file__) for n, m in sys.modules.items()
                   if n.startswith('virtualst') and getattr(m, '__file__', None)}
        write(output/'diagnostic.json', {'schema': 'virtualst.image_context.initial_diagnostic.v001',
            'status': 'INITIAL_ONLY_NO_OPTIMIZATION', 'initial_objective': float(objective.detach()),
            'cases': diagnostics, 'two_scene_differences': differences, 'parameter_gradients': grads,
            'parameters_unchanged': unchanged, 'ancestry_unchanged': ancestry_unchanged,
            'optimizer_constructions': 0, 'optimizer_steps': 0, 'backward_calls': 1,
            'factory_calls': calls, 'ledger_counts': dict(counts), 'actual_project_imports': imports,
            'limits': 'No fitted terminal model was saved by old failed runs; terminal mechanism UNKNOWN. Initial signal/gradient evidence alone does not identify the 180-step failure cause or scientific utility.'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name')
    parser.add_argument('--plan')
    parser.add_argument('--release')
    parser.add_argument('--worker-output')
    args = parser.parse_args()
    if args.worker_output:
        try: worker(args.worker_output)
        except BaseException:
            write(Path(args.worker_output)/'worker_error.json', {'traceback': traceback.format_exc()})
            raise
        return
    started = time.monotonic()
    if Path(sys.executable).resolve() != PYTHON.resolve(): raise ValueError('Pinned Python312 required')
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):
        raise ValueError('Exclusive simple NEW run-name required')
    planpath, releasepath = Path(args.plan), Path(args.release)
    plan = json.loads(planpath.read_text(encoding='utf-8-sig'))
    release = json.loads(releasepath.read_text(encoding='utf-8-sig'))
    if release != {'stage': 'initial_diagnostic', 'approved': True,
                   'all_production_sources_stopped': True, 'run_name': args.run_name,
                   'plan_sha256': hashlib.sha256(planpath.read_bytes()).hexdigest()}:
        raise ValueError('Exact finite root release required')
    wanted = plan['initial_diagnostic']['pins']
    if sorted(r['path'] for r in wanted) != expected_paths(): raise ValueError('Independent named pin closure')
    before = [record(p) for p in expected_paths()]
    if wanted != before: raise ValueError('Frozen source/test bytes changed')
    if not USER_SITE.is_dir(): raise ValueError('Declared existing user site required')
    sys.path.append(str(USER_SITE))
    import psutil
    out = WORK/args.run_name
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'PYTHONNOUSERSITE': '1',
                'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': ''})
    command = [str(PYTHON), '-s', '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker-output', str(out)]
    write(out/'launch.json', {'command': command, 'release': release, 'before_pins': before,
          'caps': {'seconds': MAX_SECONDS, 'aggregate_sampled_RSS': MAX_RSS, 'output_bytes': MAX_OUTPUT},
          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'no_pth_processing': True})
    me = psutil.Process(os.getpid())
    child, failure, code, peak, disk_peak, identity = None, None, None, me.memory_info().rss, 0, None
    owned = {}
    try:
        with (out/'stdout.txt').open('wb') as stdout, (out/'stderr.txt').open('wb') as stderr:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            identity = psutil.Process(child.pid).create_time()
            while True:
                rss = me.memory_info().rss
                for process in me.children(recursive=True):
                    try:
                        born = process.create_time()
                        if process.pid in owned and owned[process.pid] != born: raise RuntimeError('Owned PID reused')
                        owned[process.pid] = born
                        rss += process.memory_info().rss
                    except psutil.NoSuchProcess: pass
                disk = 0
                for path in out.rglob('*'):
                    try:
                        if path.is_file(): disk += path.stat().st_size
                    except FileNotFoundError: pass
                peak, disk_peak = max(peak, rss), max(disk_peak, disk)
                if rss > MAX_RSS: raise MemoryError('Owned-tree sampled RSS cap')
                if disk > MAX_OUTPUT: raise RuntimeError('Owned output cap')
                if time.monotonic()-started >= MAX_SECONDS: raise TimeoutError('Whole diagnosis cap')
                code = child.poll()
                if code is not None: break
                time.sleep(.05)
    except BaseException as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        if child is not None and child.poll() is None:
            try:
                process = psutil.Process(child.pid)
                if identity is None or process.create_time() != identity: raise RuntimeError('Unbound child kill refused')
                for descendant in reversed(process.children(recursive=True)):
                    try:
                        if descendant.pid in owned and owned[descendant.pid] != descendant.create_time(): raise RuntimeError('Reused PID kill refused')
                        descendant.kill()
                    except psutil.NoSuchProcess: pass
                process.kill()
            except psutil.NoSuchProcess: pass
            code = child.wait(timeout=5)
    finally:
        after = [record(p) for p in expected_paths()]
        elapsed = time.monotonic()-started
        final_disk = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        success = failure is None and code == 0 and before == after and (out/'diagnostic.json').is_file() and final_disk <= MAX_OUTPUT
        terminal = {'success': success, 'failure': failure, 'child_exit_code': code,
                    'elapsed_seconds': elapsed, 'sampled_aggregate_RSS_peak_bytes': peak,
                    'sampled_output_peak_bytes': disk_peak, 'final_output_bytes_before_terminal': final_disk,
                    'source_test_pins_unchanged': before == after, 'before_pins': before, 'after_pins': after,
                    'scope': 'ONE invented RGB CPU initial forward/backward; no optimizer/fit/update/realdata/weights/GPU/server',
                    'sampling_limit': 'RSS/output are sampled, continuous peaks UNKNOWN'}
        write(out/'supervisor_terminal.json', terminal)
        print(json.dumps({k: terminal[k] for k in ('success', 'failure', 'child_exit_code', 'elapsed_seconds', 'sampled_aggregate_RSS_peak_bytes')}), flush=True)
    raise SystemExit(0 if terminal['success'] else 1)


if __name__ == '__main__': main()
