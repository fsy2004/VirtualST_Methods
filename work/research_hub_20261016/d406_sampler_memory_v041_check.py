"""Actual Windows samplers: isolated red/green10000-call regression, no fits."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent
RESULT=HERE/'d406_sampler_memory_v041_result.json'
NAMES=['d406_count_context_qualification_v041.py','d406_fit_control_v041.py','d405_countfield_whole_v040.py','d405_countfield_context_v040.py']


def hashes():return {n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in NAMES}


def measure(which):
    if os.name!='nt':raise RuntimeError('this regression requires actual Windows private counters')
    if which=='runner':
        from work.research_hub_20261016 import d406_count_context_qualification_v041 as module
        sampler=module.stdlib_memory
    else:
        from work.research_hub_20261016 import d406_fit_control_v041 as module
        sampler=module.process_memory_bytes
    for _ in range(100):sampler()
    first=sampler();before=len(ctypes._pointer_type_cache);start=time.monotonic()
    for _ in range(10000):sampler()
    last=sampler();after=len(ctypes._pointer_type_cache)
    result=dict(sampler=which,warm_calls=100,measured_calls=10000,before=first,after=last,
        pointer_cache_before=before,pointer_cache_after=after,pointer_cache_growth=after-before,
        private_growth_bytes=last['private_bytes']-first['private_bytes'],seconds=time.monotonic()-start,
        torch_in_modules='torch' in sys.modules)
    result['bounded']=result['pointer_cache_growth']<=2 and result['private_growth_bytes']<=8*1024**2
    if which=='runner':
        # Parent supervisor remains usable under an import guard against Torch.
        import builtins
        original_import=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name=='torch' or name.startswith('torch.'):raise AssertionError('supervisor imported Torch')
            return original_import(name,*args,**kwargs)
        builtins.__import__=guarded
        try:
            with tempfile.TemporaryDirectory(prefix='d406_sampler_memory_v041_tmp_',dir=HERE) as temporary:
                terminal=module.supervise([sys.executable,'-c','pass'],Path(temporary),time.monotonic()+5,10**12,0)
            result['Torch_free_supervisor']=terminal['returncode']==0 and 'torch' not in sys.modules
        finally:builtins.__import__=original_import
    print(json.dumps(result))


def contracts():
    from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
    from work.research_hub_20261016 import d406_fit_control_v041 as F
    checks=[]
    def ok(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,status='PASS'))
    q=Q.stdlib_memory();f=F.process_memory_bytes()
    ok('actual_positive_Windows_private_available_counters',all(type(v[k]) is int and v[k]>0 for v in (q,f) for k in ('private_bytes','available_bytes')))
    ok('unchanged_public_counter_keys',set(f)=={'private_bytes','available_bytes'} and {'private_bytes','RSS_bytes','peak_RSS_bytes','OS_peak_commit_bytes','available_bytes'}==set(q))
    ok('same_native_process_memory_API',abs(q['private_bytes']-f['private_bytes'])<=1024**2 and Q.sample_child(os.getpid())>0 and Q.host_available_bytes()>0)
    c=F.FitControl(memory_limit_bytes=10**12,min_available_bytes=0)
    c.check('default.sampler');ok('default_controller_actual_sampler',c.memory_sample is F.process_memory_bytes and c.checks==1)
    cache_before=len(ctypes._pointer_type_cache)
    for _ in range(1000):Q.stdlib_memory();F.process_memory_bytes()
    ok('mixed_module_fixed_signatures_no_pointer_growth',len(ctypes._pointer_type_cache)==cache_before)
    # Native API failures must stay failures, never become zero/free success.
    for name,fn in [('Q_process',lambda:Q.sample_child(os.getpid())),('Q_available',Q.host_available_bytes),('F_default',lambda:F.FitControl(memory_limit_bytes=10**12,min_available_bytes=0).check('native.failure'))]:
        module=F if name=='F_default' else Q
        attr='_WIN_GLOBAL_MEMORY_STATUS_EX' if name=='Q_available' else '_WIN_GET_PROCESS_MEMORY_INFO'
        old=getattr(module,attr);setattr(module,attr,lambda *args:0)
        try:
            try:fn()
            except (OSError,F.FitStopped) as exc:
                ok('native_failure_closed_'+name,not isinstance(exc,F.FitStopped) or exc.terminal=='RESOURCE_STOP')
            else:raise AssertionError('native failure accepted')
        finally:setattr(module,attr,old)
    bad=F.FitControl(memory_limit_bytes=1,memory_sample=lambda:dict(private_bytes=float('nan'),available_bytes=1))
    try:bad.check('nonfinite.sample')
    except F.FitStopped as exc:ok('nonfinite_sample_RESOURCE_STOP',exc.terminal=='RESOURCE_STOP')
    else:raise AssertionError('invalid memory accepted')
    draft=json.loads((ROOT/'protocols/d406_count_context_fit_qualification_v041.json').read_text(encoding='utf-8-sig'))
    ok('draft_2GiB_OS_floor_unchanged',draft['budget']['live_available_bytes']==2*1024**3)
    c=F.FitControl(memory_limit_bytes=10**12,min_available_bytes=2*1024**3,memory_sample=lambda:dict(private_bytes=1,available_bytes=2*1024**3-1))
    try:c.check('below.OS.reserve')
    except F.FitStopped as exc:ok('2GiB_reserve_still_stops',exc.terminal=='RESOURCE_STOP')
    else:raise AssertionError('OS reserve weakened')
    with tempfile.TemporaryDirectory(prefix='d406_sampler_memory_v041_tmp_',dir=HERE) as temporary:
        c=F.FitControl(memory_limit_bytes=10**12,min_available_bytes=0,checkpoint_path=Path(temporary)/'accepted.pt')
        state={'scalar':1};c.accept(state);state['scalar']=2
        ok('default_control_accept_clone_and_checkpoint',c.accepted_state=={'scalar':1} and c.checkpoint_path.exists())
        bad=F.FitControl(checkpoint_path=Path(temporary)/'missing'/'bad.pt')
        try:bad.accept({'scalar':1})
        except F.FitStopped as exc:ok('checkpoint_failure_stays_IO_FAILURE',exc.terminal=='IO_FAILURE')
        else:raise AssertionError('IO failure swallowed')
        try:bad.check('later')
        except F.FitStopped as exc:ok('IO_failure_sticky',exc.terminal=='IO_FAILURE')
        else:raise AssertionError('IO failure not sticky')
    print(json.dumps(checks))


def run(phase):
    before=hashes();start=time.monotonic();rows=[]
    for which in ('runner','helper'):
        p=subprocess.run([sys.executable,str(Path(__file__)),'--measure',which],cwd=ROOT,capture_output=True,text=True,timeout=60)
        if p.returncode:raise AssertionError(p.stderr)
        rows.append(json.loads(p.stdout))
    history=json.loads(RESULT.read_text(encoding='utf-8-sig')) if RESULT.exists() else {}
    if phase=='before':
        if not all(not row['bounded'] for row in rows):raise AssertionError('expected real pre-fix sampler regression did not fail')
        result=dict(status='RED_REPRODUCED',before=dict(source_hashes=before,rows=rows),real_data_reads=0,fit_calls=0)
    else:
        if not all(row['bounded'] for row in rows):raise AssertionError(json.dumps(rows))
        if not rows[0]['Torch_free_supervisor']:raise AssertionError('Torch-free supervisor failure')
        p=subprocess.run([sys.executable,str(Path(__file__)),'--contracts'],cwd=ROOT,capture_output=True,text=True,timeout=60)
        if p.returncode:raise AssertionError(p.stderr)
        if not history.get('before') or not all(not row['bounded'] for row in history['before']['rows']):raise AssertionError('actual red evidence required before green')
        result=dict(status='PASS',before=history['before'],after=dict(source_hashes=before,rows=rows),checks=json.loads(p.stdout),
            source_unchanged=before==hashes(),elapsed_seconds=time.monotonic()-start,
            scope='WINDOWS_RESOURCE_SAMPLER_ONLY_NO_MODEL_OR_DATA',actual_fit01='TERMINAL_PRESERVED_NOT_RESUMED',
            actual_teacher='RETURNED_OPTIMIZATION_INCOMPLETE_NOT_REFIT',real_data_reads=0,original14_reads=0,prefix_reads=0,fit_calls=0,
            scientific_suite_runs=0,goals='BOTH_ACTIVE_UNPROVEN')
    RESULT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],rows=rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['before','after']);p.add_argument('--measure',choices=['runner','helper']);p.add_argument('--contracts',action='store_true');args=p.parse_args()
    if args.measure:measure(args.measure)
    elif args.contracts:contracts()
    elif args.phase:run(args.phase)
    else:p.error('--phase before/after is required; this checker never launches a fit')
