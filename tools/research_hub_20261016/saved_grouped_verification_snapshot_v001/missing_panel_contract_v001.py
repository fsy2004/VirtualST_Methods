"""Root-released, saved-only missing-panel regression; preparation is not execution.

One worker imports only the two stdlib checker modules, never project models.
The supervisor alone appends the identity-pinned existing psutil monitor path.
"""
import argparse
from array import array
import ast
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

REPO = Path('C:/Users/fsy/Desktop/VirtualST_Methods')
SCOPE = REPO/'work/research_hub_20261016'
ACTUAL = SCOPE/'image_study_grouped_local_v003/run01'
PYTHON = Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
OLD = SCOPE/'hub030_grouped_saved_audit_v003.py'
NEW = SCOPE/'hub030_grouped_saved_audit_v004.py'
RUN = 'hub030_missing_panel_contract01'
SECONDS, RSS, OUTPUT = 30.0, 268435456, 4194304
FORBIDDEN = {'virtualst', 'torch', 'torchvision', 'numpy', 'PIL', 'timm'}
NAMED = [
    'work/research_hub_20261016/hub030_missing_panel_contract_v001.py',
    'work/research_hub_20261016/hub030_grouped_saved_audit_v003.py',
    'work/research_hub_20261016/hub030_grouped_saved_audit_v004.py',
    'src/virtualst/image_context_study_v001/data.py',
    'src/virtualst/image_context_study_v001/workflow.py',
    'src/virtualst/native_response_optimized_v001/source.py',
    'tools/research_hub_20261016/profile_image_study_local_v003.py',
    'work/research_hub_20261016/image_study_grouped_local_v003/run01/study/plan.json',
    'work/research_hub_20261016/image_study_grouped_local_v003/run01/study/truth_sealed.json',
    'work/research_hub_20261016/image_study_grouped_local_v003/run01/held_truth/F1/assay.json',
    'work/research_hub_20261016/image_study_grouped_local_v003/run01/held_truth/G2/assay.json',
]
for _cid in ('F1', 'G2'):
    for _kind in ('counts', 'observed'):
        NAMED.append('work/research_hub_20261016/image_study_grouped_local_v003/run01/study/truth__'+_cid+'__'+_kind+'.npy')
NAMED = sorted(NAMED)


def read(path):
    path = Path(path)
    if path.stat().st_size > 1024**2:
        raise ValueError('Bounded metadata required')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    raw = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode('utf-8')
    with Path(path).open('xb') as stream:
        stream.write(raw)


def identity(path, label):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError('Identity changed during hash: '+label)
    return dict(path=label, bytes=after.st_size, sha256=digest.hexdigest())


class NoScience(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in FORBIDDEN:
            raise AssertionError('Forbidden scientific import '+fullname)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def old_actual_expression():
    """Select the immutable v003 actual check argument, never restate its rule."""
    tree = ast.parse(OLD.read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Audit')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'saved_truth')
    calls = [n for n in ast.walk(method) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == 'check' and len(n.args) >= 2
             and any(isinstance(c, ast.Constant) and c.value == 'truth.source_axes.' for c in ast.walk(n.args[0]))]
    assert len(calls) == 1, 'One actual old axis condition required'
    return compile(ast.Expression(calls[0].args[1]), str(OLD)+':truth.source_axes', 'eval')


def panel_npy(path, rows, width, boolean):
    """Independent stdlib decoder for only the four frozen saved panel files."""
    path = Path(path)
    if path.parent != ACTUAL/'study' or path.name not in {
            'truth__'+cid+'__'+kind+'.npy' for cid in ('F1', 'G2') for kind in ('counts', 'observed')}:
        raise ValueError('Only named saved panel truth numeric files admitted')
    if path.stat().st_size > 16*1024**2:
        raise ValueError('Panel NPY byte cap')
    raw = path.read_bytes()
    assert raw[:6] == b'\x93NUMPY'
    version = tuple(raw[6:8])
    if version == (1, 0):
        length, offset = struct.unpack('<H', raw[8:10])[0], 10
    elif version == (2, 0):
        length, offset = struct.unpack('<I', raw[8:12])[0], 12
    else:
        raise ValueError('Only NPY1/2 admitted')
    assert 0 < length <= 65536
    header = raw[offset:offset+length].decode('latin1')
    match = re.fullmatch(r"\{\s*'descr':\s*'([^']+)',\s*'fortran_order':\s*(False),\s*'shape':\s*\((\d+),\s*(\d+)\),?\s*\}\s*", header)
    assert match and header.endswith('\n'), 'Canonical two-dimensional C-order header'
    descr, _, n, g = match.groups()
    assert (int(n), int(g)) == (rows, width)
    assert descr == ('|b1' if boolean else '<f8')
    payload = raw[offset+length:]
    assert len(payload) == rows*width*(1 if boolean else 8)
    values = array('B' if boolean else 'd')
    values.frombytes(payload)
    if not boolean and sys.byteorder != 'little':
        values.byteswap()
    if boolean:
        assert all(v in (0, 1) for v in values)
    return values, dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                        shape=[rows, width], dtype=descr, version=list(version))


def worker(out, deadline):
    out = Path(out)
    if not sys.flags.no_site or not sys.flags.no_user_site:
        raise ValueError('Worker requires -S -s')
    started = time.monotonic()
    observations, failures, count = {}, [], 0
    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError('Common30s deadline')
    def check(name, fn):
        nonlocal count
        count += 1
        try:
            guard()
            observations[name] = fn()
        except BaseException:
            failures.append(dict(contract=name, traceback=traceback.format_exc()))
    blocker = NoScience()
    sys.meta_path.insert(0, blocker)
    try:
        old = module(OLD, 'missing_panel_old_v003')
        new = module(NEW, 'missing_panel_new_v004')
        assert old.__file__ == str(OLD) and new.__file__ == str(NEW)
        helper = new.truth_axis_mask_contract
        expression = old_actual_expression()
        newtree = ast.parse(NEW.read_text(encoding='utf-8-sig'))
        cls = next(n for n in newtree.body if isinstance(n, ast.ClassDef) and n.name == 'Audit')
        saved_truth = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'saved_truth')
        assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == 'truth_axis_mask_contract' for n in ast.walk(saved_truth)) == 1
        supports, genes, panel = ['s0', 's1'], ['g0'], ['g0', 'absent']
        y, mask = [2.0, math.nan, 0.0, math.nan], [True, False, True, False]
        def positives():
            actual_old = eval(expression, {'__builtins__': {'len': len, 'set': set}},
                              dict(self=SimpleNamespace(plan={'genes': panel}),
                                   assay={'support_ids': supports, 'gene_ids': genes},
                                   identity={'support_ids': supports}))
            assert actual_old is False, 'Actual old membership must reject legitimate absent gene'
            legal = helper(supports, supports, genes, panel, y, mask)
            complete = helper(supports, supports, ['g0', 'absent'], panel,
                              [2., 4., 0., 3.], [True]*4)
            assert legal['valid'] and legal['missing_genes'] == ['absent'] and legal['missing_zero_based_indices'] == [1]
            assert complete['valid'] and complete['missing_genes'] == []
            fields = {'valid', 'support_order_exact', 'original_gene_unique', 'shape_valid',
                      'missing_columns_valid', 'missing_genes', 'missing_zero_based_indices', 'rows'}
            assert set(legal) == set(complete) == fields
            assert all(legal[k] is True and complete[k] is True for k in
                       ('valid', 'support_order_exact', 'original_gene_unique', 'shape_valid', 'missing_columns_valid'))
            return dict(actual_old_expression_RED=True, actual_new_helper_missing_GREEN=legal,
                        actual_new_helper_no_missing_GREEN=complete, helper_used_by_actual_saved_truth=True)
        check('01_actual_old_RED_new_helper_GREEN', positives)
        def negatives():
            rows = []
            badmask = mask.copy(); badmask[1] = True
            badcount = y.copy(); badcount[1] = 0.0
            cases = [('absent_mask_true', supports, genes, y, badmask, 'missing_columns_valid'),
                     ('absent_finite_zero', supports, genes, badcount, mask, 'missing_columns_valid'),
                     ('wrong_support_order', list(reversed(supports)), genes, y, mask, 'support_order_exact'),
                     ('duplicate_gene_ids', supports, ['g0', 'g0'], y, mask, 'original_gene_unique'),
                     ('shape_mismatch', supports, genes, y[:-1], mask, 'shape_valid')]
            for name, source_rows, source_genes, values, present, flag in cases:
                result = helper(source_rows, supports, source_genes, panel, values, present)
                assert result['valid'] is False and result[flag] is False, name
                rows.append(dict(case=name, rejected=True, contract=result))
            return rows
        check('02_five_negative_corruptions_rejected', negatives)
        def actual_saved():
            plan = read(ACTUAL/'study/plan.json')
            seal = read(ACTUAL/'study/truth_sealed.json')
            rows = []
            for cid, wanted_gene, col, nrows in [('F1', 'SCGB2A2', 41, 691), ('G2', 'MUC6', 69, 467)]:
                guard()
                assay = read(ACTUAL/'held_truth'/cid/'assay.json')
                panel_genes = plan['genes']
                assert len(panel_genes) == 128 and panel_genes[col] == wanted_gene
                assert len(plan['identity'][cid]['support_ids']) == nrows
                values, y_pin = panel_npy(ACTUAL/'study'/('truth__'+cid+'__counts.npy'), nrows, 128, False)
                present, m_pin = panel_npy(ACTUAL/'study'/('truth__'+cid+'__observed.npy'), nrows, 128, True)
                assert y_pin['sha256'] == seal['files']['truth__'+cid+'__counts.npy']
                assert m_pin['sha256'] == seal['files']['truth__'+cid+'__observed.npy']
                assert all(math.isnan(values[r*128+col]) and present[r*128+col] == 0 for r in range(nrows))
                result = helper(assay['support_ids'], plan['identity'][cid]['support_ids'],
                                assay['gene_ids'], panel_genes, values, present)
                assert result['valid'] and result['missing_genes'] == [wanted_gene]
                assert result['missing_zero_based_indices'] == [col] and result['rows'] == nrows
                rows.append(dict(case=cid, missing_column=col, missing_gene=wanted_gene,
                                 independently_checked_nan_false_cells=nrows,
                                 counts_pin=y_pin, mask_pin=m_pin, actual_helper=result))
            assert sum(r['independently_checked_nan_false_cells'] for r in rows) == 1158
            return rows
        check('03_actual_saved_F1_G2_missing_columns_and_seal_SHA', actual_saved)
        assert not any(n.split('.')[0] in FORBIDDEN for n in sys.modules)
        guard()
    except BaseException:
        failures.append(dict(contract='worker_setup_or_cleanup', traceback=traceback.format_exc()))
    finally:
        sys.meta_path.remove(blocker)
    report = dict(schema='virtualst.missing_panel.contract.result.v001', successful=not failures,
                  testsRun=count, failures=len(failures), elapsed_seconds=time.monotonic()-started,
                  observations=observations, failure_details=failures,
                  scope='Two checker modules and four saved panel truth files only; no scientific imports, original/full-assay numeric, images, weights, model, fit or score')
    write(out/'test_result.json', report)
    print(json.dumps({k: report[k] for k in ('successful', 'testsRun', 'failures')}), flush=True)
    return 0 if report['successful'] else 1


def disk(out):
    size = 0
    for path in out.rglob('*'):
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('Output alias')
        if path.is_file():
            size += path.stat().st_size
        elif not path.is_dir():
            raise ValueError('Nonregular output')
    if size > OUTPUT:
        raise MemoryError('Output4MiB cap')
    return size


def main():
    started = time.monotonic(); deadline = started+SECONDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True); parser.add_argument('--release', required=True)
    args = parser.parse_args()
    if not sys.flags.no_site or not sys.flags.no_user_site or Path(sys.executable).resolve() != PYTHON.resolve():
        raise ValueError('Frozen Python -S -s required')
    planpath = Path(args.plan).resolve(); plan = read(planpath); release = read(args.release)
    assert plan['run_name'] == RUN and plan['caps'] == dict(whole_seconds=SECONDS, sampled_aggregate_owned_tree_RSS_bytes=RSS, output_bytes=OUTPUT)
    assert release == dict(stage='missing_panel_contract', approved=True, actual_grouped_job_terminal=True,
                           all_production_sources_stopped=True, all_test_sources_stopped=True,
                           run_name=RUN, plan_sha256=hashlib.sha256(planpath.read_bytes()).hexdigest())
    before = [identity(REPO/p, p) for p in NAMED]
    assert before == plan['pins']
    monitoring = plan['supervisor_runtime_entry_pins']
    assert [identity(p['path'], p['path']) for p in monitoring] == monitoring
    systemsite = PYTHON.parent/'Lib/site-packages'
    assert any(Path(p['path']) == systemsite/'psutil/__init__.py' for p in monitoring)
    sys.path.append(str(systemsite))
    import psutil
    assert Path(psutil.__file__).resolve() == systemsite/'psutil/__init__.py'
    me = psutil.Process(os.getpid())
    out = SCOPE/RUN; out.mkdir(exist_ok=False)
    command = [str(PYTHON), '-S', '-s', '-B', '-X', 'utf8', str(Path(__file__).resolve()),
               '--worker', str(out), '--deadline', repr(deadline)]
    env = dict(os.environ); env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='',
                                     CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    write(out/'launch.json', dict(command=command, release=release, before_pins=before, caps=plan['caps']))
    child, code, failure, owned = None, None, None, {}
    peak, samples, output_peak = me.memory_info().rss, 0, 0
    def discover():
        for proc in me.children(recursive=True):
            try:
                born = proc.create_time()
                if proc.pid in owned and owned[proc.pid] != born:
                    raise RuntimeError('Owned PID reused')
                owned[proc.pid] = born
            except psutil.NoSuchProcess:
                pass
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError('Bootstrap30s cap')
        with (out/'stdout.txt').open('xb') as stdout, (out/'stderr.txt').open('xb') as stderr:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                proc = psutil.Process(child.pid); owned[child.pid] = proc.create_time()
            except psutil.NoSuchProcess:
                pass
            while True:
                discover(); current = me.memory_info().rss
                for pid, born in list(owned.items()):
                    try:
                        proc = psutil.Process(pid)
                        if proc.create_time() != born:
                            raise RuntimeError('Owned PID reused')
                        current += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, current); samples += 1; output_peak = max(output_peak, disk(out))
                if current > RSS:
                    raise MemoryError('Sampled aggregate owned-tree RSS256MiB cap')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Common30s cap')
                code = child.poll()
                if code is not None:
                    break
                time.sleep(.03)
            child.wait(timeout=max(.01, deadline-time.monotonic()))
            for pid, born in owned.items():
                try:
                    proc = psutil.Process(pid)
                    if proc.create_time() == born and proc.is_running():
                        raise RuntimeError('Observed owned descendant remains')
                except psutil.NoSuchProcess:
                    pass
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error)); discover()
        for pid, born in reversed(list(owned.items())):
            try:
                proc = psutil.Process(pid)
                if proc.create_time() == born:
                    proc.kill()
            except psutil.NoSuchProcess:
                pass
        if child is not None:
            try:
                code = child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = 'UNKNOWN_TERMINATION_PENDING'
    after = [identity(REPO/p, p) for p in NAMED]
    report = read(out/'test_result.json') if (out/'test_result.json').exists() else None
    candidate = failure is None and code == 0 and before == after and report is not None and report['successful'] and report['testsRun'] == 3 and peak <= RSS
    write(out/'supervisor_summary.json', dict(candidate_success=candidate, failure=failure, child_exit_code=code,
          before_pins=before, after_pins=after, pins_before_after_MATCH=before == after,
          elapsed_prewrite_seconds=time.monotonic()-started, sampled_owned_tree_RSS_peak_bytes=peak,
          samples=samples, sampled_output_peak_bytes=output_peak,
          limitations='RSS sampled; only observed creation-bound new descendants; runtime/native OS closure not attested; summary candidate requires final stdout/exit/postwrite time/disk admission'))
    final = disk(out); elapsed = time.monotonic()-started
    success = candidate and elapsed < SECONDS and final <= OUTPUT
    print(json.dumps(dict(success=success, child_exit_code=code, testsRun=None if report is None else report['testsRun'],
                          pins_before_after_MATCH=before == after, elapsed_postwrite_seconds=elapsed,
                          sampled_owned_tree_RSS_peak_bytes=peak, final_output_bytes=final, failure=failure)), flush=True)
    return 0 if success else 1


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker_parser = argparse.ArgumentParser()
        worker_parser.add_argument('--worker', required=True)
        worker_parser.add_argument('--deadline', required=True, type=float)
        worker_args = worker_parser.parse_args()
        raise SystemExit(worker(worker_args.worker, worker_args.deadline))
    raise SystemExit(main())
