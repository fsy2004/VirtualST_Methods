"""ONLY affected I01 with NEW v002 tools; saved metadata8 PASS is reused."""
import time
STARTED=time.monotonic()
import argparse
import hashlib
import json
import os
from pathlib import Path
import site
import stat
import subprocess
import sys
import traceback

REPO=Path(__file__).resolve().parents[3]
SCOPE=Path(__file__).resolve().parent
PYTHON=Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
WORK=REPO/'work/research_hub_20261016/hub032_resource_executor_verifier'
RUN='constructed_executor_affected_run01'
CAPS=dict(whole_seconds=180,sampled_aggregate_owned_tree_RSS_bytes=1610612736,output_bytes=134217728)


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def records(paths):
    out=[]
    for name in paths:
        path=REPO/name;raw=path.read_bytes()
        out.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    return out


def disk_size(path,*,writer_live):
    total=0;stack=[path]
    def transient(member):
        for part in member.relative_to(path).parts:
            if part.endswith('.pending'):return True
            candidate=part.rsplit('.partial-',1)[-1] if '.partial-' in part else ''
            if part.endswith('.partial'):candidate=part.rsplit('.',2)[-2]
            if len(candidate)==32 and all(c in '0123456789abcdef' for c in candidate):return True
        return False
    while stack:
        directory=stack.pop()
        try:listing=os.scandir(directory)
        except FileNotFoundError:
            if writer_live and transient(directory):continue
            raise
        with listing:
            for item in listing:
                member=Path(item.path)
                if item.is_symlink() or (hasattr(member,'is_junction') and member.is_junction()):raise ValueError('Output alias')
                try:info=item.stat(follow_symlinks=False)
                except FileNotFoundError:
                    if writer_live and transient(member):continue
                    raise
                if stat.S_ISDIR(info.st_mode):stack.append(member)
                elif stat.S_ISREG(info.st_mode):total+=info.st_size
                else:raise ValueError('Nonregular output')
    return total


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--release',required=True)
    args=parser.parse_args();deadline=STARTED+CAPS['whole_seconds']
    if Path(sys.executable).resolve()!=PYTHON.resolve() or not sys.flags.no_user_site:
        raise ValueError('Exact existing Python with -s required')
    planpath=Path(args.plan);raw=planpath.read_bytes();plan=json.loads(raw)
    release=json.loads(Path(args.release).read_text(encoding='utf-8-sig'))
    expected=dict(stage='constructed_executor',approved=True,all_production_sources_stopped=True,
        all_test_sources_stopped=True,run_name=RUN,plan_sha256=hashlib.sha256(raw).hexdigest())
    if release!=expected:raise ValueError('Exact bounded ROOT release required')
    if plan['schema']!='virtualst.projection.resource.executor_validation_plan.affected.v002' or plan['status']!='AUTHORED_UNEXECUTED':
        raise ValueError('Exact validation frontier required')
    if plan['constructed']['run_name']!=RUN or plan['constructed']['caps']!=CAPS:raise ValueError('Exact run/caps required')
    from test_metadata_v001 import recursive_paths
    required=recursive_paths()|{
        'tools/research_hub_20261016/profile_projection_train_resource_local_v001.py',
        'tools/research_hub_20261016/supervise_projection_train_resource_local_v001.py',
        'tests/native_response_optimized_v001/_fixtures.py'}|{
        'tests/research_hub_20261016/projection_train_resource_local_v001/'+name for name in
        ('test_metadata_v001.py','test_execute_invented_v001.py','run_bounded_v001.py')}
    original_plan_pin=plan['reuse']['original_plan_pin']
    if records([original_plan_pin['path']])[0]!=original_plan_pin:raise ValueError('Original immutable plan changed')
    original=json.loads((REPO/original_plan_pin['path']).read_text(encoding='utf8'))
    original55=original['constructed']['pins']
    if sorted(required)!=[row['path'] for row in original55] or len(original55)!=55:
        raise ValueError('Independent original55 closure mismatch')
    extra=['tools/research_hub_20261016/profile_projection_train_resource_local_v002.py',
        'tools/research_hub_20261016/supervise_projection_train_resource_local_v002.py',
        'tests/research_hub_20261016/projection_train_resource_local_v001/test_execute_invented_v002.py',
        'tests/research_hub_20261016/projection_train_resource_local_v001/run_affected_bounded_v002.py']
    ordered=[row['path'] for row in original55]+extra
    if len(set(ordered))!=59 or plan['constructed']['pins'][:55]!=original55:
        raise ValueError('Original ordered55 prefix must remain immutable')
    if ordered!=[row['path'] for row in plan['constructed']['pins']]:
        raise ValueError('Exact original55 plus NEW4 ordered closure required')
    if records([plan['reuse']['metadata8_receipt_pin']['path']])[0]!=plan['reuse']['metadata8_receipt_pin']:
        raise ValueError('Saved metadata8 receipt identity changed')
    before=records(ordered)
    if before!=plan['constructed']['pins']:raise ValueError('Frozen source/test bytes changed')
    if time.monotonic()>=deadline:raise TimeoutError('Common pre-launch deadline')
    # Normal system-site startup is retained; this explicit append does not process .pth files.
    for root in [*site.getsitepackages(),site.getusersitepackages()]:
        if root not in sys.path:sys.path.append(root)
    import psutil
    me=psutil.Process(os.getpid());owned={me.pid:me.create_time()};child=None
    out=WORK/RUN;out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        PYTHONPATH='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    write(out/'launch.json',dict(started_monotonic=STARTED,deadline_monotonic=deadline,caps=CAPS,
        release=release,before_pins=before,supervisor=dict(pid=me.pid,create_time=me.create_time()),
        scope='ONLY affected I01 with NEW v002 tools; metadata8 saved PASS reused; no actual resource qualification'))
    peak_rss=0;peak_disk=0;samples=0;results=[];failure=None;kills=[]
    after=None;identity_status='UNKNOWN';identity_error=None;partial_end_pins=[]
    def terminate():
        for pid,born in reversed(list(owned.items())):
            if pid==me.pid:continue
            try:
                proc=psutil.Process(pid)
                if proc.create_time()==born:proc.kill();kills.append(dict(pid=pid,create_time=born))
            except psutil.NoSuchProcess:pass
        if child is not None:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
    def guard():
        nonlocal peak_rss,peak_disk,samples
        if time.monotonic()>=deadline:raise TimeoutError('Whole constructed validation cap')
        for proc in me.children(recursive=True):
            try:owned[proc.pid]=proc.create_time()
            except psutil.NoSuchProcess:pass
        total=0
        for pid,born in list(owned.items()):
            try:
                proc=psutil.Process(pid)
                if proc.create_time()==born:total+=proc.memory_info().rss
            except psutil.NoSuchProcess:pass
        peak_rss=max(peak_rss,total);samples+=1
        if total>CAPS['sampled_aggregate_owned_tree_RSS_bytes']:raise MemoryError('Constructed aggregate RSS cap')
        size=disk_size(out,writer_live=child is not None and child.poll() is None);peak_disk=max(peak_disk,size)
        if size>CAPS['output_bytes']:raise MemoryError('Constructed output cap')
    try:
        for mode,script,flags in [('integration','test_execute_invented_v002.py',['-s'])]:
            guard();target=out/mode;target.mkdir()
            command=[str(PYTHON),*flags,'-B','-X','utf8',str(SCOPE/script),'--worker',str(target)]
            with (out/(mode+'.stdout.txt')).open('xb') as stdout,(out/(mode+'.stderr.txt')).open('xb') as stderr:
                child=subprocess.Popen(command,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                proc=psutil.Process(child.pid);owned[proc.pid]=proc.create_time()
                while child.poll() is None:guard();time.sleep(min(.2,max(0.,deadline-time.monotonic())))
                code=child.wait();guard()
            result_path=target/('metadata_result.json' if mode=='metadata' else 'integration_result.json')
            result=json.loads(result_path.read_text(encoding='utf8')) if result_path.is_file() else None
            results.append(dict(mode=mode,exit_code=code,result=result))
            if code or result is None or result.get('successful') is not True:raise RuntimeError(mode+' validation incomplete')
    except BaseException:failure=traceback.format_exc();terminate()
    finally:
        # On an ordinary child error collect source identity before reporting.
        # A hard deadline or incomplete collection remains UNKNOWN, never False.
        try:
            if child is not None and child.poll() is None:
                raise RuntimeError('Owned child termination pending; end identity UNKNOWN')
            for name in ordered:
                if time.monotonic()>=deadline:raise TimeoutError('No end-hash work after common cap')
                partial_end_pins.extend(records([name]))
            if time.monotonic()>=deadline:raise TimeoutError('End identity collection crossed common cap')
            after=partial_end_pins
            identity_status='MATCH' if after==before else 'MISMATCH'
            if identity_status=='MISMATCH':failure=failure or 'Observed source/test before-after mismatch'
        except BaseException:
            identity_error=traceback.format_exc();after=None;identity_status='UNKNOWN'
            failure=failure or 'Source/test end identity could not be fully collected'
    final=dict(schema='virtualst.projection.resource.executor_validation_result.affected.v002',successful=failure is None,
        run_name=RUN,elapsed_seconds=time.monotonic()-STARTED,caps=CAPS,sampled_owned_tree_RSS_peak_bytes=peak_rss,
        sampled_output_peak_bytes=peak_disk,samples=samples,before_pins=before,after_pins=after,
        before_after_match=(identity_status=='MATCH' if identity_status!='UNKNOWN' else None),
        source_identity_status=identity_status,after_pins_collected=after is not None,
        end_identity_collection_error=identity_error,partial_end_pins=partial_end_pins,
        reused_metadata_contracts=8,reexecuted_metadata_contracts=0,affected_integration_contracts=1,
        results=results,failure=failure,owned_processes=owned,kill_actions=kills,
        limitations='Sampled process RSS/output only; opaque peaks and real768/actualresource/GPU qualification UNKNOWN')
    write(out/'validation_result.json',final)
    if final['successful']:
        try:guard()
        except BaseException:
            (out/'validation_result.json').rename(out/'validation_result.uncommitted.json')
            final['successful']=False;final['failure']=traceback.format_exc()
            final['terminal_admission']='Failed post-write wall/output admission; reporting only'
            write(out/'validation_result.json',final)
    print(json.dumps({k:final[k] for k in ('successful','elapsed_seconds','sampled_owned_tree_RSS_peak_bytes','before_after_match')}),flush=True)
    return 0 if final['successful'] else 1


if __name__=='__main__':raise SystemExit(main())
