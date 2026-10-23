"""NEW root-released actual-factory Tiny CPU supervisor, <=300s/1.5GiB/64MiB.

One exclusive invocation. Freeze all named old/new source and test bytes before
launch, pass one common clock, and retain old results without rerunning suites.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[3]
SCOPE=Path(__file__).resolve().parent
WORK=REPO/'work/research_hub_20261016/image_context_study_v001'
PYTHON=Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
SECONDS=300.;RSS=1610612736;OUTPUT=67108864;RUN='executor_factory01'


def read(path):
    path=Path(path)
    if path.stat().st_size>4*1024**2:raise ValueError('Bounded root/result JSON required')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path,value):
    with path.open('xb') as stream:stream.write((json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def pin(path,label):
    path=Path(path);before=path.stat();raw=path.read_bytes();after=path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise ValueError('Identity changed during hash')
    return dict(path=label,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def independent_paths():
    packages={'image_context_study_v001':'__init__ contracts data initialization model persistence training workflow',
        'image_context_measure_v002':'__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001':'__init__ contracts learning model objective persistence',
        'native_response_optimized_v001':'__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002':'__init__ operator solver','he_st_tokens_v001':'__init__ loader'}
    result=['src/virtualst/__init__.py']+['src/virtualst/'+p+'/'+n+'.py' for p,names in packages.items() for n in names.split()]
    tests='tests/research_hub_20261016/image_context_study_v001/'
    old_tests=['_fixtures_v001.py','_oracles_v001.py','test_constructed_v001.py','run_bounded_v001.py',
        '_fixtures_v002.py','test_constructed_v002.py','run_bounded_v002.py','test_local_executor_v001.py',
        'test_local_executor_v002.py','run_tools_bounded_v002.py','test_local_executor_v003.py','run_tools_bounded_v003.py']
    result+=['tests/native_response_optimized_v001/_fixtures.py']+[tests+p for p in old_tests]
    result+=[tests+'test_executor_factory_v001.py',tests+'run_executor_factory_bounded_v001.py']
    result+=['tools/research_hub_20261016/'+p for p in ('profile_image_study_local_v001.py','supervise_image_study_local_v001.py',
        'profile_image_study_local_v002.py','supervise_image_study_local_v002.py')]
    return sorted(result)


def disk(out,*,active=False,writer_alive=lambda:False):
    active_writer=active and writer_alive();total=0;races=0;stack=[out]
    def transient(path):
        relative=Path(path).relative_to(out)
        return active_writer and any(p.endswith('.pending') or ('.partial-' in p and
            len(p.rsplit('.partial-',1)[1])==32 and all(c in '0123456789abcdef' for c in p.rsplit('.partial-',1)[1])) for p in relative.parts)
    while stack:
        directory=stack.pop()
        try:iterator=os.scandir(directory)
        except FileNotFoundError:
            if transient(directory):races+=1;continue
            raise
        with iterator:
            for entry in iterator:
                try:
                    if entry.is_symlink() or (hasattr(Path(entry.path),'is_junction') and Path(entry.path).is_junction()):raise ValueError('Output alias')
                    info=entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    if transient(entry.path):races+=1;continue
                    raise
                if stat.S_ISDIR(info.st_mode):stack.append(entry.path)
                elif stat.S_ISREG(info.st_mode):total+=info.st_size
                else:raise ValueError('Nonregular output')
                if total>OUTPUT:raise MemoryError('Output64MiB cap')
    return total,races


def main():
    started=time.monotonic();deadline=started+SECONDS
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',required=True);parser.add_argument('--plan',required=True);parser.add_argument('--release',required=True);args=parser.parse_args()
    if not sys.flags.no_site or not sys.flags.no_user_site:raise ValueError('Supervisor requires -S -s')
    if Path(sys.executable).resolve()!=PYTHON.resolve():raise ValueError('Explicit frozen Python required')
    planpath=Path(args.plan).resolve();plan=read(planpath);release=read(args.release)
    if args.run_name!=RUN or args.run_name!=plan['run_name']:raise ValueError('Exact exclusive NEW run required')
    if plan['caps']!=dict(whole_seconds=SECONDS,sampled_aggregate_owned_tree_RSS_bytes=RSS,output_bytes=OUTPUT):raise ValueError('Frozen finite caps required')
    if release!=dict(stage='executor_factory',approved=True,all_production_sources_stopped=True,
        all_test_sources_stopped=True,run_name=args.run_name,plan_sha256=hashlib.sha256(planpath.read_bytes()).hexdigest()):raise ValueError('Exact byte-pinned root release required')
    paths=independent_paths();before=[pin(REPO/p,p) for p in paths]
    if before!=plan['pins']:raise ValueError('Named59 frozen/new source/test bytes changed')
    monitoring=plan['supervisor_runtime_entry_pins']
    if [pin(p['path'],p['path']) for p in monitoring]!=monitoring:raise ValueError('Existing monitor/interpreter identity changed')
    systemsite=PYTHON.parent/'Lib/site-packages'
    if not any(Path(p['path'])==systemsite/'psutil/__init__.py' for p in monitoring):raise ValueError('Named monitor entry required')
    sys.path.append(str(systemsite))  # Does not process .pth files.
    import psutil
    if Path(psutil.__file__).resolve()!=systemsite/'psutil/__init__.py':raise ValueError('Monitor origin changed')
    me=psutil.Process(os.getpid());self_identity=dict(pid=me.pid,create_time=me.create_time())
    out=WORK/args.run_name;out.mkdir(parents=True,exist_ok=False)
    command=[str(PYTHON),'-S','-s','-B','-X','utf8',str(SCOPE/'test_executor_factory_v001.py'),'--worker',str(out),'--deadline-monotonic',repr(deadline)]
    env=dict(os.environ);env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='',CUDA_VISIBLE_DEVICES='-1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    write(out/'launch.json',dict(schema='virtualst.image_study.executor_factory.supervisor.v001',command=command,release=release,
        caps=plan['caps'],before_pins=before,supervisor=self_identity,started_monotonic=started,deadline_monotonic=deadline,
        scope='NEW actual executor factory lifecycle, invented Tiny CPU only; old suites and actual data/weights/CUDA/server not entered',
        startup='-S -s, explicit existing monitor and worker dependency paths; no .pth processing'))
    child=None;bound=None;owned={};failure=None;code=None;samples=0;peak=me.memory_info().rss;disk_peak=0;races=0;disk_races=0
    def discover():
        nonlocal races
        try:descendants=me.children(recursive=True)
        except psutil.NoSuchProcess:races+=1;return
        for proc in descendants:
            try:
                born=proc.create_time()
                if proc.pid in owned and owned[proc.pid]!=born:raise RuntimeError('Observed PID reused')
                owned[proc.pid]=born
            except psutil.NoSuchProcess:races+=1
    def sample():
        nonlocal races
        discover();total=me.memory_info().rss
        for pid,born in list(owned.items()):
            try:
                proc=psutil.Process(pid)
                if proc.create_time()!=born:raise RuntimeError('Observed PID reused')
                total+=proc.memory_info().rss
            except psutil.NoSuchProcess:races+=1
        return total
    try:
        if time.monotonic()>=deadline:raise TimeoutError('Bootstrap common300s cap')
        with (out/'stdout.txt').open('xb') as stdout,(out/'stderr.txt').open('xb') as stderr:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                cp=psutil.Process(child.pid);bound=dict(pid=child.pid,create_time=cp.create_time());owned[child.pid]=bound['create_time']
            except psutil.NoSuchProcess:races+=1
            while True:
                current=sample();samples+=1;peak=max(peak,current)
                amount,missing=disk(out,active=True,writer_alive=lambda:child.poll() is None)
                disk_peak=max(disk_peak,amount);disk_races+=missing
                if current>RSS:raise MemoryError('Sampled aggregate owned-tree RSS1.5GiB cap')
                if time.monotonic()>=deadline:raise TimeoutError('Whole factory300s cap')
                code=child.poll()
                if code is not None:break
                time.sleep(.05)
            child.wait(timeout=max(.01,deadline-time.monotonic()))
            live=[]
            for pid,born in owned.items():
                try:
                    proc=psutil.Process(pid)
                    if proc.create_time()==born and proc.is_running():live.append(pid)
                except psutil.NoSuchProcess:races+=1
            if live:raise RuntimeError('Observed owned descendants remain')
            amount,missing=disk(out);disk_peak=max(disk_peak,amount);disk_races+=missing
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));discover()
        for pid,born in reversed(list(owned.items())):
            try:
                proc=psutil.Process(pid)
                if proc.create_time()==born:proc.kill()
            except psutil.NoSuchProcess:races+=1
        if child is not None:
            try:code=child.wait(timeout=2)
            except subprocess.TimeoutExpired:code='UNKNOWN_TERMINATION_PENDING'
    after=[pin(REPO/p,p) for p in paths]
    report=read(out/'test_result.json') if (out/'test_result.json').exists() else None
    imported=[] if report is None else [Path(p).resolve().relative_to(REPO).as_posix() for p in report['actual_project_imports'].values()]
    closure=all(p in paths for p in imported)
    elapsed=time.monotonic()-started
    success=failure is None and code==0 and before==after and closure and report is not None and report['successful'] and report['testsRun']==3 and elapsed<SECONDS and peak<=RSS
    terminal=dict(schema='virtualst.image_study.executor_factory.supervisor.terminal.v001',success=success,child_exit_code=code,failure=failure,
        elapsed_seconds=elapsed,sampled_aggregate_owned_tree_RSS_peak_bytes=peak,samples=samples,sampled_output_disk_peak_bytes=disk_peak,
        normal_exit_races=races,disk_scan_disappearing_owned_paths=disk_races,source_and_test_before_after_match=before==after,
        actual_project_imports_within_pinned_closure=closure,before_pins=before,after_pins=after,
        testsRun=None if report is None else report['testsRun'],tests_successful=None if report is None else report['successful'],
        supervisor=self_identity,child=bound,scope='Only actual factory Tiny CPU lifecycle contracts; no real fit/held truth/efficacy',
        limitations='RSS is sampled; runtime entry/source identities do not attest every native binary or dynamic submodule')
    write(out/'supervisor_terminal.json',terminal)
    final,_=disk(out)
    if time.monotonic()>=deadline or final>OUTPUT:
        success=False;write(out/'terminal_admission_failure.json',dict(success=False,reason='Terminal post-write wall/output cap',elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(success=success,child_exit_code=code,failure=failure,elapsed_seconds=time.monotonic()-started,
        sampled_aggregate_owned_tree_RSS_peak_bytes=peak,source_and_test_before_after_match=before==after,testsRun=terminal['testsRun'])),flush=True)
    return 0 if success else 1


if __name__=='__main__':raise SystemExit(main())
