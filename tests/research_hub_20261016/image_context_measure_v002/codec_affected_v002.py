"""Bounded zero-fit codec migration and the missing public deployment boundary.

The executed original bundle is immutable. This explicit test migrator authenticates
its executed source snapshot and permits only the reviewed NPY-reader substitution,
reconstructs its exact prediction state, then uses actual public save/load. It never
changes source hashes in the original artifact or bypasses a load provenance check.
"""
import argparse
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
PYTHON = Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
WORK = REPO/'work/research_hub_20261016/image_context_measure_v002'
PLAN = REPO/'knowledge/research_hub_20261016/image_context_measure_v002/validation_plan_codec_v002.json'
CAP_SECONDS, CAP_RSS, CAP_OUTPUT = 90., 1610612736, 33554432


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def pin(path, base=REPO):
    path = Path(path); raw = path.read_bytes()
    return dict(path=str(path.relative_to(base)).replace('\\', '/'), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def expected_paths():
    packages = {
        'image_context_measure_v002': '__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001': '__init__ contracts learning model objective persistence',
        'native_response_optimized_v001': '__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002': '__init__ operator solver',
        'he_st_tokens_v001': '__init__ loader',
    }
    paths = ['src/virtualst/__init__.py']
    paths += ['src/virtualst/'+package+'/'+name+'.py' for package, names in packages.items() for name in names.split()]
    paths += ['tests/native_response_optimized_v001/_fixtures.py',
              'tests/research_hub_20261016/image_context_measure_v002/fixtures_v002.py',
              'tests/research_hub_20261016/image_context_measure_v002/test_repair_v002.py',
              'tests/research_hub_20261016/image_context_measure_v002/codec_affected_v002.py']
    return sorted(paths)


def admit_previous(plan):
    oldrun = REPO/plan['previous']['run']
    snapshot = REPO/plan['previous']['source_snapshot']
    oldplan = REPO/plan['previous']['plan']
    for record in plan['previous']['evidence_pins']:
        if pin(REPO/record['path']) != record: raise ValueError('Old evidence changed')
    executed = json.loads(oldplan.read_text(encoding='utf-8-sig'))['constructed']['pins']
    terminal = json.loads((oldrun/'supervisor_terminal.json').read_text())
    if executed != terminal['before_pins'] or executed != terminal['after_pins']:
        raise ValueError('Old executed source/test identity mismatch')
    for record in executed:
        if pin(snapshot/record['path'], snapshot) != record: raise ValueError('Old RAW source/test snapshot changed')
    meta = json.loads((oldrun/'public/predictor/bundle.json').read_text())
    for inventory in meta['inventory'].values():
        for record in inventory.values():
            raw = (oldrun/'public/predictor'/record['file']).read_bytes()
            if len(raw) != record['bytes'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
                raise ValueError('Original saved tensor bytes changed')
    wanted_sources = {r['path'][len('src/virtualst/'):]: r['sha256'] for r in executed if r['path'].startswith('src/')}
    if any(meta['source_pins'].get(name) != value for name, value in wanted_sources.items()):
        raise ValueError('Old saved model does not bind executed source')
    changed = []
    for name, digest in meta['source_pins'].items():
        current = REPO/'src/virtualst'/name
        if hashlib.sha256(current.read_bytes()).hexdigest() != digest: changed.append(name)
    if changed != ['image_context_measure_v002/persistence.py']:
        raise ValueError('Only reviewed persistence codec may change: '+repr(changed))
    relative = 'src/virtualst/image_context_measure_v002/persistence.py'
    old_raw, new_raw = (snapshot/relative).read_bytes(), (REPO/relative).read_bytes()
    old_text, new_text = old_raw.decode('utf-8').replace('\r\n', '\n'), new_raw.decode('utf-8').replace('\r\n', '\n')
    old_reader = '                shape,fortran,dtype=np.lib.format._read_array_header(stream,version)\n'
    new_reader = ('                if version==(1,0): reader=np.lib.format.read_array_header_1_0\n'
                  '                elif version==(2,0): reader=np.lib.format.read_array_header_2_0\n'
                  "                else: raise ValueError('Only NPY versions 1.0 and 2.0 supported')\n"
                  '                shape,fortran,dtype=reader(stream)\n')
    if new_text.count(new_reader) != 1 or new_text.replace(new_reader, old_reader).rstrip('\n') != old_text.rstrip('\n'):
        raise ValueError('Exact reviewed reader-only source substitution required')
    return oldrun, snapshot, meta, dict(executed_pin_count=len(executed),
        old_bundle_source_count=len(meta['source_pins']), changed_source=changed,
        exact_reader_only_diff=True, terminal_blank_LF_normalization=True, old_codec_sha256=hashlib.sha256(old_raw).hexdigest(),
        new_codec_sha256=hashlib.sha256(new_raw).hexdigest())


def worker(output):
    sys.path.append(str(USER_SITE)); sys.path.insert(0, str(REPO/'src')); sys.path.insert(0, str(SCOPE))
    import copy
    import gc
    import math
    import shutil
    from unittest.mock import patch
    import numpy as np
    import torch
    from fixtures_v002 import factory, trusted_layout, limits, make_hcase, make_system
    from test_repair_v002 import state, flags, modes
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    from virtualst.native_response_optimized_v001.contracts import Ledger
    from virtualst.native_response_optimized_v001.source import HOnlySession
    from virtualst.image_context_measure_v002 import System, MeasureSpec, load, preflight
    from virtualst.image_context_measure_v002.layout import validate_layout, source_pins
    torch.set_num_threads(1)
    output = Path(output); plan = json.loads(PLAN.read_text(encoding='utf-8-sig'))
    oldrun, snapshot, oldmeta, migration = admit_previous(plan)
    def no_optimizer(*a, **kw): raise AssertionError('No optimizer/fit/step is released')
    with patch.object(torch.optim, 'Adam', no_optimizer):
        folder, authenticated = preflight(oldrun/'public/predictor', limits())
        if authenticated != oldmeta: raise AssertionError('Authenticated old metadata mismatch')
        parsed = dict(oldmeta['spec']); parsed['genes'] = tuple(parsed['genes']); spec = MeasureSpec(**parsed)
        validate_layout(oldmeta, spec, trusted_layout(), limits())
        # The current public load must reject the old source map before factory.
        calls = []
        def poison(): calls.append(1); raise AssertionError('Factory before provenance admission')
        try: load(folder, root=REPO, device='cpu', limits=limits(), ledger=Ledger(), constructed_factory=poison, trusted_layout=trusted_layout())
        except ValueError as error:
            if 'Source provenance changed' not in str(error): raise
        else: raise AssertionError('Old source-bound artifact was silently accepted')
        if calls: raise AssertionError('Rejected old public load constructed a model')
        states = {group: {name: torch.from_numpy(np.load(folder/record['file'], allow_pickle=False).copy())
                  for name, record in inventory.items()} for group, inventory in oldmeta['inventory'].items()}
        def restored_backbone():
            value = factory(); value.load_state_dict(states['ancestry'], strict=True); return value
        ledger = Ledger()
        engine = ImageEngine(restored_backbone, device='cpu', base_reference=oldmeta['image_spec']['base_reference'], limits=limits(), ledger=ledger)
        if engine.image_spec != oldmeta['image_spec']: raise AssertionError('Migrated image specification changed')
        system = System(engine, spec, architecture=oldmeta['architecture'])
        system.model.load_state_dict(states['model'], strict=True); system.model.eval()
        if flags(system.model) != oldmeta['flags']: raise AssertionError('Canonical flags changed')
        derived = system.save(output/'derived_predictor')
        newmeta = json.loads((derived/'bundle.json').read_text())
        tensor_hashes = {}
        for group, inventory in oldmeta['inventory'].items():
            if set(inventory) != set(newmeta['inventory'][group]): raise AssertionError('Migration state keys changed')
            for name, record in inventory.items():
                current = newmeta['inventory'][group][name]
                for key in ('shape', 'dtype', 'bytes', 'sha256'):
                    if current[key] != record[key]: raise AssertionError('Migration tensor bytes changed: '+name)
                tensor_hashes[group+':'+name] = current['sha256']
        if newmeta['source_pins'] != source_pins(): raise AssertionError('Public save did not bind new sources')
        for key in ('schema', 'spec', 'architecture', 'image_spec', 'flags', 'module_policy'):
            if newmeta[key] != oldmeta[key]: raise AssertionError('Migration prediction metadata changed: '+key)
        expected_state, expected_flags, expected_modes = state(system.model), flags(system.model), modes(system.model)
        restored = load(derived, root=REPO, device='cpu', limits=limits(), ledger=Ledger(), constructed_factory=factory, trusted_layout=trusted_layout())
        if flags(restored.model) != expected_flags or modes(restored.model) != expected_modes: raise AssertionError('Public load flags/modes mismatch')
        for key, value in expected_state.items(): torch.testing.assert_close(restored.model.state_dict()[key], value, rtol=0, atol=0)
        hc, hparams = make_hcase(output/'new_H', 'new_rgb', 'new_patient', sign=-1)
        session = HOnlySession({hc.case_id: hc}, limits=limits(), ledger=Ledger())
        scene = restored.prepare(session, [hc.case_id], output/'new_bank', math.inf, k=2)[0]
        expected = system.predict(scene)
        torch.testing.assert_close(restored.predict(scene), expected, rtol=0, atol=0)
        torch.testing.assert_close(restored.predict(scene, support_indices=[4, 0], gene_indices=[2, 0]), expected[[4, 0]][:, [2, 0]], rtol=0, atol=0)
        # Derivative does not claim a new fit. All old tensor hashes are retained.
        migration.update(old_bundle=pin(folder/'bundle.json'), new_bundle=pin(derived/'bundle.json'),
            all_73_tensor_byte_hashes_unchanged=True, tensor_sha256=tensor_hashes,
            lineage='Derived from constructed_repair01 180-step predictor; ZERO new fitting/optimization',
            public_old_source_rejection=True, explicit_authenticated_state_reconstruction=True,
            public_save_and_sameprocess_load=True, model_state_flags_modes_equal=True)
        write(output/'migration_receipt.json', migration)
        write(output/'child_request.json', dict(bundle=str(derived), H_params=hparams,
            expected_flags=expected_flags, expected_modes=expected_modes))
        np.save(output/'expected_new_rgb.npy', expected.numpy(), allow_pickle=False)
        del system, restored, session, scene, hc, engine, states, expected_state
        gc.collect()
        child = subprocess.run([sys.executable, '-s', '-B', '-X', 'utf8', str(SCOPE/'test_repair_v002.py'),
            '--fresh-child', str(output/'child_request.json'), '--child-output', str(output/'child')],
            cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=30, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        (output/'child_stdout.txt').write_bytes(child.stdout); (output/'child_stderr.txt').write_bytes(child.stderr)
        if child.returncode: raise AssertionError(child.stderr.decode(errors='replace'))
        np.testing.assert_array_equal(np.load(output/'child/new_rgb.npy', allow_pickle=False), expected.numpy())
        child_receipt = json.loads((output/'child/receipt.json').read_text())
        if not child_receipt['zero_RNA_access'] or child_receipt['original_base_loads'] != 0: raise AssertionError('Unlawful fresh H-only input access')
        # Minimal affected codec/preflight checks; no model/optimizer updates.
        system, scenes, _, _, _ = make_system(output/'negative_fixture')
        base = system.save(output/'negative_valid'); metadata = json.loads((base/'bundle.json').read_text())
        rejected = []
        def attempt(name, mutate):
            destination = output/name; shutil.copytree(base, destination)
            meta = copy.deepcopy(metadata); mutate(destination, meta); write(destination/'bundle.json', meta)
            try: load(destination, root=REPO, device='cpu', limits=limits(), ledger=Ledger(), constructed_factory=poison, trusted_layout=trusted_layout())
            except (ValueError, TypeError, FileNotFoundError, MemoryError): rejected.append(name)
            else: raise AssertionError('Invalid codec artifact accepted: '+name)
            if calls: raise AssertionError('Preflight invoked poison factory')
        def rewrite_npy(destination, meta, *, version=(1, 0), wrongshape=False):
            record = meta['inventory']['model']['core.V']; path = destination/record['file']
            array = np.load(path, allow_pickle=False)
            if wrongshape: array = np.concatenate((array, array[:1]), axis=0)
            with path.open('wb') as stream: np.lib.format.write_array(stream, array, version=version, allow_pickle=False)
            record.update(shape=list(array.shape), dtype=str(array.dtype), bytes=path.stat().st_size,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        attempt('authenticated_wrongshape', lambda d, m: rewrite_npy(d, m, wrongshape=True))
        attempt('flag_string', lambda d, m: m['flags'].__setitem__('tail.norm.weight', 'false'))
        attempt('flag_boolean', lambda d, m: m['flags'].__setitem__('core.direct.0.weight', True))
        attempt('huge_spec', lambda d, m: m['spec'].__setitem__('width', 10**9))
        attempt('missing_import', lambda d, m: m['source_pins'].pop('native_response_v002/solver.py'))
        attempt('bad_source', lambda d, m: m['source_pins'].__setitem__('image_context_measure_v002/model.py', '0'*64))
        attempt('unsupported_v3', lambda d, m: rewrite_npy(d, m, version=(3, 0)))
        version2 = output/'legitimate_v2'; shutil.copytree(base, version2); meta2 = copy.deepcopy(metadata)
        rewrite_npy(version2, meta2, version=(2, 0)); write(version2/'bundle.json', meta2)
        preflight(version2, limits())
        before = state(system.model); scene = scenes[0]
        cached = next(p for p in scene.bank.directory.glob('*.npy') if '_local.npy' in p.name)
        raw = bytearray(cached.read_bytes()); raw[-1] ^= 1; cached.write_bytes(raw)
        try: system.predict(scene)
        except (ValueError, RuntimeError): pass
        else: raise AssertionError('Mutated bank was used for prediction')
        for key, value in before.items(): torch.testing.assert_close(system.model.state_dict()[key], value, rtol=0, atol=0)
        if any(system.ledger.counts.get(k, 0) for k in ('joint_attempts', 'joint_commits', 'joint_rollbacks')):
            raise AssertionError('Fitting entered')
        write(output/'test_result.json', dict(schema='virtualst.image_context_measure.codec_affected.v001',
            testsRun=3, successful=True, failures=0, errors=0,
            observations=dict(migration=migration, public_fresh_Honly=child_receipt,
                same_and_fresh_newRGB_exact=True, rejected=rejected, poison_factory_calls=len(calls),
                NPY1_default_and_NPY2_public_readers=True, unsupported_NPY3_rejected=True,
                cache_mutation_rejected_model_unchanged=True, optimizer_constructions=0, optimizer_steps=0,
                fit_invocations=0, old_fit_reused=True),
            actual_project_imports={n: str(m.__file__) for n, m in sys.modules.items() if n.startswith('virtualst') and getattr(m, '__file__', None)},
            scope='Zero-fit codec migration/public deployment computational acceptance only; old3PASS2ERROR retained'))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run-name'); parser.add_argument('--release'); parser.add_argument('--worker-output')
    args = parser.parse_args()
    if args.worker_output:
        try: worker(args.worker_output)
        except BaseException:
            write(Path(args.worker_output)/'worker_error.json', dict(traceback=traceback.format_exc()))
            raise
        return
    started = time.monotonic()
    if Path(sys.executable).resolve() != PYTHON.resolve(): raise ValueError('Pinned Python312 required')
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name): raise ValueError('Exclusive NEW run required')
    release = json.loads(Path(args.release).read_text(encoding='utf-8-sig'))
    if release != dict(stage='codec_affected', approved=True, all_production_sources_stopped=True,
                       run_name=args.run_name, plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest()): raise ValueError('Exact finite release required')
    plan = json.loads(PLAN.read_text(encoding='utf-8-sig'))
    if sorted(p['path'] for p in plan['pins']) != expected_paths(): raise ValueError('Independent named NEW closure')
    before = [pin(REPO/p) for p in expected_paths()]
    if before != plan['pins']: raise ValueError('New source/test bytes changed')
    admit_previous(plan)
    sys.path.append(str(USER_SITE)); import psutil
    output = WORK/args.run_name; output.mkdir(parents=True, exist_ok=False)
    command = [str(PYTHON), '-s', '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker-output', str(output)]
    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='')
    write(output/'launch.json', dict(command=command, release=release, before_pins=before,
        caps=dict(seconds=CAP_SECONDS, sampled_ownedtree_RSS=CAP_RSS, output_bytes=CAP_OUTPUT)))
    me = psutil.Process(os.getpid()); child = None; identity = None; owned = {}; failure = None; code = None
    peak, disk_peak = me.memory_info().rss, 0
    try:
        with (output/'stdout.txt').open('wb') as stdout, (output/'stderr.txt').open('wb') as stderr:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            identity = psutil.Process(child.pid).create_time()
            while True:
                rss = me.memory_info().rss
                for process in me.children(recursive=True):
                    try:
                        born = process.create_time()
                        if process.pid in owned and owned[process.pid] != born: raise RuntimeError('Owned PID reused')
                        owned[process.pid] = born; rss += process.memory_info().rss
                    except psutil.NoSuchProcess: pass
                disk = 0
                for path in output.rglob('*'):
                    try:
                        if path.is_file(): disk += path.stat().st_size
                    except FileNotFoundError: pass
                peak, disk_peak = max(peak, rss), max(disk_peak, disk)
                if rss > CAP_RSS: raise MemoryError('Owned-tree RSS cap')
                if disk > CAP_OUTPUT: raise RuntimeError('Output cap')
                if time.monotonic()-started >= CAP_SECONDS: raise TimeoutError('Whole codec check cap')
                code = child.poll()
                if code is not None: break
                time.sleep(.05)
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error))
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
        after = [pin(REPO/p) for p in expected_paths()]
        old_evidence_unchanged = True
        try: admit_previous(plan)
        except Exception: old_evidence_unchanged = False
        report = json.loads((output/'test_result.json').read_text()) if (output/'test_result.json').exists() else None
        elapsed = time.monotonic()-started
        final_disk = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        success = failure is None and code == 0 and before == after and old_evidence_unchanged and report is not None and report['successful'] and final_disk <= CAP_OUTPUT
        terminal = dict(success=success, failure=failure, child_exit_code=code, elapsed_seconds=elapsed,
            sampled_aggregate_ownedtree_RSS_peak_bytes=peak, sampled_output_peak_bytes=disk_peak,
            final_output_bytes_before_terminal=final_disk, source_test_pins_unchanged=before == after,
            old_evidence_unchanged=old_evidence_unchanged, before_pins=before, after_pins=after,
            testsRun=None if report is None else report['testsRun'], scope='ZERO new optimization; explicit derived predictor migration only',
            sampling_limit='Continuous RSS/output peaks and opaque workspace UNKNOWN')
        write(output/'supervisor_terminal.json', terminal)
        print(json.dumps({k: terminal[k] for k in ('success', 'failure', 'child_exit_code', 'elapsed_seconds', 'sampled_aggregate_ownedtree_RSS_peak_bytes')}), flush=True)
    raise SystemExit(0 if terminal['success'] else 1)


if __name__ == '__main__': main()
