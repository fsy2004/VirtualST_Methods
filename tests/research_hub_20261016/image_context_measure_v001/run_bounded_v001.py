"""NEW isolated <=300s/3.5GiB constructed validation supervisor.

This supervisor has no dependency on retired runs, process IDs or old test tools.
Use only after explicit root execution release. Parent imports no model package.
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

REPO=Path(__file__).resolve().parents[3]
PYTHON=Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
USER_SITE=Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
SCOPE=Path(__file__).resolve().parent
WORK=REPO/'work/research_hub_20261016/image_context_measure_v001'
MAX_SECONDS=300.
MAX_RSS=3758096384
MAX_OUTPUT=268435456


def record(path):
    b=path.read_bytes()
    return {'path':str(path),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}


def pins(paths):
    return [record(p) for p in paths]


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    started=time.monotonic();deadline=started+MAX_SECONDS
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',required=True);parser.add_argument('--methods',nargs='*');args=parser.parse_args()
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):raise ValueError('Simple exclusive run name required')
    if Path(sys.executable).resolve()!=PYTHON.resolve():raise ValueError('Explicit Python312 required')
    card=REPO/'protocols/NATIVE_ENERGY_OWNFIT_LOCAL_QUALIFICATION_20261022_v002.json'
    declared=json.loads(card.read_text(encoding='utf-8-sig'))['runtime']['declared_user_site']
    if Path(declared).resolve()!=USER_SITE.resolve() or not USER_SITE.is_dir():raise ValueError('Declared existing user site mismatch')
    # Appending a directory does not run its .pth files.
    sys.path.append(str(USER_SITE))
    import psutil
    out=WORK/args.run_name;out.mkdir(parents=True,exist_ok=False)
    me=psutil.Process(os.getpid());self_identity={'pid':me.pid,'create_time':me.create_time()}
    source_paths=sorted((REPO/'src/virtualst').rglob('*.py'))
    source_paths+=[REPO/'src/virtualst/__init__.py']
    test_paths=sorted(SCOPE.glob('*.py'))
    receipt=REPO/'knowledge/research_hub_20261016/image_context_measure_v001/implementation_v001.json'
    all_paths=source_paths+test_paths+[receipt,REPO/'tests/native_response_optimized_v001/_fixtures.py']
    before=pins(all_paths)
    implementation=json.loads(receipt.read_text(encoding='utf-8-sig'))
    declared_sources=implementation if isinstance(implementation,list) else implementation['files']
    for expected in declared_sources:
        observed=record(Path(expected.get('Path',expected.get('path'))))
        expected_hash=expected.get('Hash',expected.get('sha256'))
        if observed['sha256'].lower()!=expected_hash.lower():raise ValueError('Constructor source pin mismatch')
    command=[str(PYTHON),'-s','-B','-X','utf8',str(SCOPE/'test_integration_v001.py'),'--artifact-dir',str(out)]
    if args.methods:command+=['--methods',*args.methods]
    env=os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':''})
    write(out/'launch.json',{'schema':'image_context_measure.constructed.supervisor.v001','recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':command,'caps':{'whole_seconds':MAX_SECONDS,'sampled_aggregate_owned_tree_RSS_bytes':MAX_RSS,'output_bytes':MAX_OUTPUT},'before_pins':before,'supervisor':self_identity,'user_site':str(USER_SITE),'no_pth_processing':True,'environment':{k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONNOUSERSITE','PYTHONPATH']},'scope':'Constructed RGB/retained Tiny, CPUfloat32-tail+float64-core only; no realdata/weights/CUDA/server/oldPIDs'})
    peak=me.memory_info().rss;samples=0;normal_exit_races=0;disk_races=0;disk_peak=0;final_disk=None;child=None;identity=None;failure=None;returncode=None;terminal=None;owned={}
    try:
        with (out/'stdout.txt').open('wb') as stdout,(out/'stderr.txt').open('wb') as stderr:
            child=subprocess.Popen(command,cwd=str(REPO),env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                cp=psutil.Process(child.pid);identity={'pid':child.pid,'create_time':cp.create_time()}
            except psutil.NoSuchProcess:
                normal_exit_races+=1
            owned={}
            while True:
                if me.create_time()!=self_identity['create_time']:raise RuntimeError('Supervisor identity mismatch')
                try:
                    descendants=me.children(recursive=True)
                except psutil.NoSuchProcess:
                    normal_exit_races+=1;descendants=[]
                current=me.memory_info().rss
                for process in descendants:
                    try:
                        born=process.create_time()
                        if process.pid==child.pid and identity and born!=identity['create_time']:raise RuntimeError('Child PID reused')
                        if process.pid in owned and owned[process.pid]!=born:raise RuntimeError('Owned descendant PID reused')
                        owned[process.pid]=born;current+=process.memory_info().rss
                    except psutil.NoSuchProcess:
                        normal_exit_races+=1
                disk=0
                for path in out.rglob('*'):
                    try:
                        if path.is_file():disk+=path.stat().st_size
                    except FileNotFoundError:
                        # An owned staging directory may atomically become its final name.
                        # Other OSError classes retain their failure semantics.
                        disk_races+=1
                disk_peak=max(disk_peak,disk)
                if disk>MAX_OUTPUT:raise RuntimeError('Owned output byte cap')
                samples+=1;peak=max(peak,current)
                if current>MAX_RSS:raise MemoryError('Aggregate owned-tree sampled RSS cap')
                if time.monotonic()>=deadline:raise TimeoutError('Whole validation deadline')
                returncode=child.poll()
                if returncode is not None:break
                time.sleep(.05)
            returncode=child.wait(timeout=max(.01,deadline-time.monotonic()))
            # No child writer remains; final stable disk scan permits no disappearance.
            final_disk=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            if final_disk>MAX_OUTPUT:raise RuntimeError('Final stable output byte cap')
    except BaseException as error:
        failure={'type':type(error).__name__,'message':str(error)}
        # Only the known direct child and its currently bound descendants.
        if child is not None and child.poll() is None:
            try:
                process=psutil.Process(child.pid)
                if identity is None or process.create_time()!=identity['create_time']:raise RuntimeError('Refuse unbound child termination')
                children=process.children(recursive=True)
                for descendant in reversed(children):
                    try:
                        born=descendant.create_time()
                        if descendant.pid in owned and owned[descendant.pid]!=born:raise RuntimeError('Refuse reused descendant')
                        descendant.kill()
                    except psutil.NoSuchProcess:normal_exit_races+=1
                process.kill()
            except psutil.NoSuchProcess:normal_exit_races+=1
            returncode=child.wait(timeout=5)
    finally:
        after=pins(all_paths)
        unchanged=before==after
        test_report=None
        if (out/'test_result.json').exists():test_report=json.loads((out/'test_result.json').read_text(encoding='utf-8'))
        elapsed=time.monotonic()-started
        success=failure is None and returncode==0 and unchanged and test_report is not None and test_report['successful'] and elapsed<MAX_SECONDS and peak<=MAX_RSS
        terminal={'schema':'image_context_measure.constructed.supervisor.terminal.v001','success':success,'child_exit_code':returncode,'failure':failure,'elapsed_seconds':elapsed,'sampled_aggregate_owned_tree_RSS_peak_bytes':peak,'samples':samples,'normal_NoSuchProcess_exit_races':normal_exit_races,'disk_scan_disappearance_races':disk_races,'sampled_output_disk_peak_bytes':disk_peak,'final_stable_output_bytes_before_terminal':final_disk,'sample_limits':'RSS samples are not true continuous maxima; opaque/OS allocation and unsampled intervals UNKNOWN','supervisor_identity':self_identity,'child_identity':identity,'source_and_test_before_after_match':unchanged,'before_pins':before,'after_pins':after,'testsRun':None if test_report is None else test_report['testsRun'],'tests_successful':None if test_report is None else test_report['successful'],'scope':'NEW RGB/retainedTiny integration validation only; no actualKaiko/efficacy/clinical/physicalresolution result'}
        write(out/'supervisor_terminal.json',terminal)
        print(json.dumps({k:terminal[k] for k in ['success','child_exit_code','failure','elapsed_seconds','sampled_aggregate_owned_tree_RSS_peak_bytes','source_and_test_before_after_match','testsRun']}),flush=True)
    raise SystemExit(0 if terminal['success'] else 1)


if __name__=='__main__':main()
