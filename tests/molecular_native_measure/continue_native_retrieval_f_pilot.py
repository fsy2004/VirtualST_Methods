"""Explicit manual IO-only completion; original study and failed evidence immutable."""
import os
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
DEADLINE=None


def write(path,value):
    """Atomic JSON replacement; only transient Windows deny-delete gets a retry."""
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    until=time.monotonic()+1.
    if DEADLINE is not None: until=min(until,DEADLINE)
    while True:
        try:
            temp.replace(path)
            return
        except PermissionError as error:
            if os.name!='nt' or getattr(error,'winerror',None) not in (5,32): raise
            left=until-time.monotonic()
            if left<=0: raise
            time.sleep(min(.01,left))
            if time.monotonic()>=until: raise


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def pinned(entry):
    path=(ROOT/entry['path']).resolve()
    if not path.is_relative_to(ROOT) or sha(path)!=entry['sha256']:
        raise ValueError('Frozen identity mismatch: '+entry['path'])
    return path


def original_module(card):
    path=pinned(card['original_driver'])
    spec=importlib.util.spec_from_file_location('frozen_native_retrieval_original',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify_retained(card):
    for entry in card['retained_files']: pinned(entry)
    oldroot=ROOT/card['original_output']
    expected={entry['path'] for entry in card['retained_files']}
    current={p.relative_to(ROOT).as_posix() for p in oldroot.rglob('*') if p.is_file()}
    if current!=expected: raise ValueError('Original run file inventory changed')
    for name in card['retained_arms']:
        result=json.loads((oldroot/name/'result.json').read_text(encoding='utf8'))
        if result['status']!='COMPLETE': raise ValueError('Retained arm incomplete')
        for record in result['models']+[result['final_model']]:
            path=(oldroot/record['path']).resolve()
            if not path.is_relative_to(oldroot.resolve()) or sha(path)!=record['sha256']:
                raise ValueError('Retained model receipt mismatch')
    status=json.loads(pinned(card['original_status']).read_text(encoding='utf8'))
    partial=json.loads(pinned(card['original_partial_work']).read_text(encoding='utf8'))
    state,work=partial['state'],partial['work']
    if (status['status']!='FAILED_PARTIAL' or status['source_commit']!=card['original_source_commit']
            or status['elapsed_seconds']!=card['original_active_wall_seconds']):
        raise ValueError('Original failed launch status drift')
    if (state['arm']!='direct_native_mlp' or state['fit']!='fold_0' or work['completed_fits']!=10
            or work['attempted_fits']!=11 or state['in_progress_known_adam_updates']!=56
            or state['in_progress_fit_gradient_calls']!=57
            or work['completed_joint_backwards']-10*101!=57
            or work['completed_adam_updates']!=1000):
        raise ValueError('Discarded prefix accounting mismatch')
    return status,partial


def worker(args,card):
    verify_retained(card)
    original=original_module(card)
    original.write=write
    phase=json.loads(pinned(card['original_card']).read_text(encoding='utf8'))
    selected=[arm for arm in phase['arms'] if arm['name']=='direct_native_mlp']
    if len(selected)!=1 or selected[0]!=card['direct_arm']:
        raise ValueError('Original direct arm configuration changed')
    phase['arms']=selected; phase['output']=card['output']; phase['limits']=card['limits']
    # The original frozen worker is reused unchanged; its only replacement is JSON IO.
    original.worker(args,phase)
    oldstatus,partial=verify_retained(card)
    fresh=json.loads((args.output/'result.json').read_text(encoding='utf8'))
    if set(fresh['arms'])!={'direct_native_mlp'} or fresh['status']!='COMPLETE':
        raise ValueError('Only the original direct arm may be completed')
    newwork=fresh['actual_work']; oldwork=partial['work']
    if newwork['completed_fits']!=5 or newwork['completed_adam_updates']!=500 or newwork['completed_joint_backwards']!=505:
        raise ValueError('Completion work differs from frozen five-fit schedule')
    totals={key:oldwork[key]+newwork[key] for key in oldwork}
    totals['actual_adam_updates_including_discarded']=totals['completed_adam_updates']+partial['state']['in_progress_known_adam_updates']
    if (totals['attempted_fits']!=16 or totals['completed_fits']!=15 or
            totals['actual_adam_updates_including_discarded']!=1556 or totals['completed_joint_backwards']!=1572):
        raise ValueError('Cumulative work accounting mismatch')
    roots={name:card['original_output'] for name in card['retained_arms']}
    roots['direct_native_mlp']=card['output']; combined={}
    for name,root in roots.items():
        path=ROOT/root/name/'result.json'; result=json.loads(path.read_text(encoding='utf8'))
        combined[name]=dict(artifact_root=root,result_path=f'{name}/result.json',result_sha256=sha(path),
            status=result['status'],crossfit_before_transfer=result['crossfit_before_transfer'],
            crossfit_baseline=result['crossfit_baseline'],crossfit_after_transfer_SELECTION=result['crossfit_after_transfer_SELECTION'],
            transfer_alpha=result['transfer_alpha'],refit_alpha=result['refit_alpha'],final_alpha=result['final_alpha'])
    # New direct receipts are also verified before assembling the comparison.
    for record in fresh['arms']['direct_native_mlp']['models']+[fresh['arms']['direct_native_mlp']['final_model']]:
        path=args.output/record['path']
        if sha(path)!=record['sha256']: raise ValueError('New direct model receipt mismatch')
    write(args.output/'assembled_result.json',dict(status='COMPLETE_AWAITING_SUPERVISOR_ACCOUNTING',
        original_source_commit=card['original_source_commit'],completion_source_commit=args.source_commit,
        original_status=card['original_status'],original_active_wall_seconds=oldstatus['elapsed_seconds'],
        arms=combined,common_fold_baseline=fresh['common_fold_baseline'],actual_work=totals,
        canonical_schedule=dict(model_fits=15,adam_updates=1500,joint_backwards=1515),
        discarded_prefix=dict(arm='direct_native_mlp',fold=0,adam_updates=56,joint_backwards=57,
            reason='IO failure; optimizer moments/parameters were not exported, so this prefix cannot resume',
            evidence=card['original_partial_work']),
        policy=card['continuation_policy'],interpretation=phase['interpretation'],H_access=False))
def supervise(args, card):
    global DEADLINE
    if os.name != 'nt':
        raise RuntimeError('Frozen bounded supervisor requires Windows')
    if args.output.resolve() != (ROOT / card['output']).resolve():
        raise ValueError('Output must equal the prospectively fixed fresh path')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); peak = None; proc = None
    DEADLINE=started+card['limits']['wall_seconds']
    status = args.output / 'status.json'
    write(status, dict(status='STARTED', source_commit=args.source_commit))
    try:
        verify_retained(card)
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=card['limits']['wall_seconds']).strip()
        if head != args.source_commit:
            raise ValueError('Source commit must be the current frozen HEAD')
        for entry in card['source_pins'] + [card['driver']]:
            pinned(entry)
        # Freeze includes the driver and card; reject uncommitted scientific bytes.
        for path in [e['path'] for e in card['source_pins']] + [card['driver']['path'], str(args.card.resolve().relative_to(ROOT)).replace('\\', '/')]:
            blob = subprocess.check_output(['git', 'show', args.source_commit + ':' + path], cwd=ROOT, timeout=max(.001,card['limits']['wall_seconds']-(time.monotonic()-started)))
            if blob != (ROOT / path).read_bytes():
                raise ValueError('Working bytes differ from frozen commit: ' + path)
        if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Source verification exhausted wall cap')
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]; api.restype = wintypes.BOOL
        with (args.output / 'stdout.txt').open('w', encoding='utf8') as stdout, (args.output / 'stderr.txt').open('w', encoding='utf8') as stderr:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--card', str(args.card.resolve()),
                '--output', str(args.output.resolve()), '--source-commit', args.source_commit, '--worker', '--deadline', str(DEADLINE)],
                cwd=ROOT, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                counters = Counters(); counters.cb = ctypes.sizeof(counters)
                if not api(wintypes.HANDLE(int(proc._handle)), ctypes.byref(counters), counters.cb):
                    if proc.poll() is not None: break
                    raise ctypes.WinError(ctypes.get_last_error())
                peak = max(peak or 0, counters.PeakWorkingSetSize)
                if peak > card['limits']['rss_bytes']: raise MemoryError('Frozen RSS cap reached')
                if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
                time.sleep(.1)
            if proc.wait() != 0: raise RuntimeError('Worker failed; retained stderr/partial progress')
        if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
        assembled_path=args.output/'assembled_result.json'
        assembled=json.loads(assembled_path.read_text(encoding='utf8'))
        elapsed=time.monotonic()-started
        cumulative=card['original_active_wall_seconds']+elapsed
        if cumulative>300.: raise TimeoutError('Cumulative active wall exceeded300s')
        assembled.update(status='COMPLETE_IO_AMENDED',completion_active_wall_seconds=elapsed,
            cumulative_active_wall_seconds=cumulative,completion_peak_worker_rss_bytes=peak,
            cumulative_peak_worker_rss_bytes=max(card['original_peak_worker_rss_bytes'],peak or 0),
            amendment_card_sha256=sha(args.card))
        write(assembled_path,assembled)
        if time.monotonic()>DEADLINE: raise TimeoutError('Final assembly exhausted remaining wall')
        write(status, dict(status='COMPLETE_IO_AMENDED', source_commit=args.source_commit, card_sha256=sha(args.card),
            original_active_wall_seconds=card['original_active_wall_seconds'],
            cumulative_active_wall_seconds=card['original_active_wall_seconds']+time.monotonic()-started,
            elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak, sample_seconds=.1,
            limits=card['limits'], H_access=False))
    except BaseException as error:
        # Persist failure before terminating an in-flight fit; previous fold states survive.
        try:
            write(status, dict(status='FAILED_PARTIAL', error_type=type(error).__name__, message=str(error),
                elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak,
                source_commit=args.source_commit, partial_progress='progress.json', no_rescue=True,
                original_active_wall_seconds=card['original_active_wall_seconds'],
                cumulative_active_wall_seconds=card['original_active_wall_seconds']+time.monotonic()-started))
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill(); proc.wait()
        raise




def main():
    global DEADLINE
    parser=argparse.ArgumentParser(); parser.add_argument('--card',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--source-commit',required=True)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--deadline',type=float,help=argparse.SUPPRESS)
    args=parser.parse_args(); card=json.loads(args.card.read_text(encoding='utf8'))
    if args.worker:
        if args.deadline is None: raise ValueError('Supervised whole-phase deadline required')
        DEADLINE=args.deadline
        try: worker(args,card)
        except BaseException as error:
            import traceback
            write(args.output/'worker_failure.json',dict(status='FAILED_PARTIAL',type=type(error).__name__,message=str(error)))
            (args.output/'worker_error.txt').write_text(traceback.format_exc(),encoding='utf8')
            raise
    else: supervise(args,card)


if __name__=='__main__': main()
