"""Root-gated NEW constructed-only supervisor. Authoring grants no execution."""
import time
STARTED = time.monotonic()
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
SCOPE = Path(__file__).resolve().parent
PYTHON = Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
WORK = REPO/'work/research_hub_20261016/image_native_projection_v002'
CAPS = dict(whole_seconds=300, sampled_aggregate_owned_tree_RSS_bytes=3758096384,
            output_bytes=67108864)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n',encoding='utf8')


def records(paths):
    result=[]
    for name in paths:
        raw=(REPO/name).read_bytes()
        result.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    return result


def independent_paths():
    # Named import closure, independently checked against plan and actual imports.
    packages={
        'image_native_projection_v001':'__init__ contracts features head training adapters persistence',
        'image_context_measure_v002':'__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001':'__init__ contracts learning model objective persistence',
        'native_response_optimized_v001':'__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002':'__init__ contracts geometry model observations operator persistence preprocessing solver training',
        'he_st_tokens_v001':'__init__ card checks contract geometry inputs loader model persistence preflight probe'}
    names=['src/virtualst/__init__.py']
    names += ['src/virtualst/'+p+'/'+m+'.py' for p,modules in packages.items() for m in modules.split()]
    names += ['tests/native_response_optimized_v001/_fixtures.py']
    names += ['tests/research_hub_20261016/image_native_projection_v001/fixtures_v001.py']
    names += ['src/virtualst/image_native_projection_v002/'+x+'.py' for x in ('__init__','stats','replay','dictionary','head','training','fit','public')]
    names += ['tests/research_hub_20261016/image_native_projection_v002/'+x for x in ('test_constructed_v001.py','run_bounded_v001.py')]
    names += ['tests/research_hub_20261016/image_native_projection_v002/'+x for x in ('dispatch_affected03_v001.py','run_bounded_affected03_v001.py')]
    names += ['tests/research_hub_20261016/image_native_projection_v002/'+x for x in ('test_constructed_identity_v002.py','dispatch_affected03_v002.py','run_bounded_affected03_v002.py')]
    return sorted(names)


def disk_size(root, *, writer_live):
    total=0; races=0
    for path in root.rglob('*'):
        try:
            if path.is_file(): total+=path.stat().st_size
        except FileNotFoundError:
            if not writer_live: raise
            races+=1
    return total,races


def main():
    p=argparse.ArgumentParser()
    for name in ('run-name','plan','release'): p.add_argument('--'+name,required=True)
    args=p.parse_args(); deadline=STARTED+CAPS['whole_seconds']
    if Path(sys.executable).resolve()!=PYTHON.resolve(): raise ValueError('Explicit Python312 required')
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):
        raise ValueError('Simple exclusive NEW run name required')
    if args.run_name!='constructed_affected03_identity_run01': raise ValueError('Exact NEW identity run required')
    planpath=Path(args.plan); plan=json.loads(planpath.read_text(encoding='utf-8-sig'))
    if plan['constructed']['exclusive_run_name']!=args.run_name or plan['constructed']['caps']!=CAPS:
        raise ValueError('Exact plan/run/caps required')
    if plan['constructed']['methods'] != ['test_03_cached_dictionary_tail_cast_replay_and_state_guards']:
        raise ValueError('ONLY identity-repaired original03 method may execute')
    release=json.loads(Path(args.release).read_text(encoding='utf-8-sig'))
    expected_release=dict(stage='constructed',approved=True,all_production_sources_stopped=True,
        all_test_sources_stopped=True,run_name=args.run_name,
        plan_sha256=hashlib.sha256(planpath.read_bytes()).hexdigest())
    if release!=expected_release: raise ValueError('Exact finite ROOT release required')
    names=independent_paths(); before=records(names)
    if before!=plan['constructed']['pins']: raise ValueError('Exact independent named closure required')
    if Path(plan['runtime']['declared_user_site']).resolve()!=USER_SITE.resolve() or not USER_SITE.is_dir():
        raise ValueError('Declared existing runtime path')
    sys.path.append(str(USER_SITE))  # No .pth processing.
    import psutil
    me=psutil.Process(os.getpid()); parent_id=dict(pid=me.pid,create_time=me.create_time())
    out=WORK/args.run_name; out.mkdir(parents=True,exist_ok=False)
    command=[str(PYTHON),'-s','-B','-X','utf8',str(SCOPE/'dispatch_affected03_v002.py'),
             '--artifact-dir',str(out)]
    env=os.environ.copy(); env.update(dict(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=''))
    write(out/'launch.json',dict(schema='virtualst.projection.constructed.affected03.launch.v002',
        recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        command=command,caps=CAPS,release=release,before_pins=before,supervisor=parent_id,
        scope='Invented RGB/counts + retained fake8dim backbone only; no real payload/weights/network/server',
        whole_deadline_includes='parent admission + child imports + ONLY identity-repaired original03 affected method; no fresh deployment child + final accounting'))
    child=None; child_id=None; owned={}; peak=me.memory_info().rss; samples=0
    races=0; peak_disk=0; final_disk=None; failure=None; returncode=None
    def terminate_owned():
        nonlocal races
        # Only processes observed as descendants with exact PID/create-time binding.
        for pid,born in reversed(list(owned.items())):
            try:
                proc=psutil.Process(pid)
                if proc.create_time()!=born: raise RuntimeError('Refuse reused owned PID')
                proc.kill()
            except psutil.NoSuchProcess: races+=1
        if child is not None and child.poll() is None:
            proc=psutil.Process(child.pid)
            if child_id is None or proc.create_time()!=child_id['create_time']:
                raise RuntimeError('Refuse unbound direct child')
            proc.kill()
        if child is not None: child.wait(timeout=5)
    try:
        with (out/'stdout.txt').open('wb') as stdout,(out/'stderr.txt').open('wb') as stderr, \
             (out/'samples.jsonl').open('x',encoding='utf8') as samplelog:
            child=subprocess.Popen(command,cwd=str(REPO),env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            cp=psutil.Process(child.pid); child_id=dict(pid=cp.pid,create_time=cp.create_time())
            owned[cp.pid]=child_id['create_time']
            while True:
                if me.create_time()!=parent_id['create_time']: raise RuntimeError('Supervisor PID changed')
                aggregate=me.memory_info().rss
                descendants=me.children(recursive=True)
                for proc in descendants:
                    try:
                        born=proc.create_time()
                        if proc.pid in owned and owned[proc.pid]!=born: raise RuntimeError('Owned PID reused')
                        owned[proc.pid]=born; aggregate+=proc.memory_info().rss
                    except psutil.NoSuchProcess: races+=1
                live=child.poll() is None  # Capture BEFORE iterating possibly renamed paths.
                size,rr=disk_size(out,writer_live=live); races+=rr
                samples+=1; peak=max(peak,aggregate); peak_disk=max(peak_disk,size)
                samplelog.write(json.dumps(dict(elapsed_seconds=time.monotonic()-STARTED,
                    aggregate_RSS_bytes=aggregate,output_bytes=size,live_owned=len(descendants)))+'\n');samplelog.flush()
                if aggregate>CAPS['sampled_aggregate_owned_tree_RSS_bytes']: raise MemoryError('Sampled aggregate owned RSS cap')
                if size>CAPS['output_bytes']: raise RuntimeError('Owned output cap')
                if time.monotonic()>=deadline: raise TimeoutError('Whole constructed deadline')
                returncode=child.poll()
                if returncode is not None: break
                time.sleep(.05)
            child.wait(timeout=max(.001,deadline-time.monotonic()))
            if any(q.is_running() for q in me.children(recursive=True)):
                raise RuntimeError('Descendant writer outlived test child')
        final_disk,_=disk_size(out,writer_live=False)
        if final_disk>CAPS['output_bytes']: raise RuntimeError('Strict final output cap')
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error))
        terminate_owned()
        returncode=None if child is None else child.poll()
    after=records(names); report=None
    if (out/'test_result.json').exists(): report=json.loads((out/'test_result.json').read_text(encoding='utf8'))
    imported=[] if report is None else report['actual_project_imports']
    closure_ok=bool(report) and all(x in names for x in imported)
    elapsed=time.monotonic()-STARTED
    success=(failure is None and returncode==0 and before==after and closure_ok and report['successful']
        and report['testsRun']==1 and report.get('methods')==plan['constructed']['methods']
        and elapsed<CAPS['whole_seconds'])
    terminal=dict(schema='virtualst.projection.constructed.affected03.terminal.v002',success=success,
        child_exit_code=returncode,failure=failure,elapsed_seconds=elapsed,samples=samples,
        sampled_aggregate_owned_tree_RSS_peak_bytes=peak,sampled_output_peak_bytes=peak_disk,
        strict_final_output_bytes_before_terminal=final_disk,observed_exit_or_rename_races=races,
        supervisor_identity=parent_id,child_identity=child_id,source_before_after_match=before==after,
        actual_imports_within_named_closure=closure_ok,before_pins=before,after_pins=after,
        testsRun=None if report is None else report['testsRun'],
        measured_limits='RSS sampled at50ms, not a continuous maximum; OS/opaque and unsampled peaks UNKNOWN',
        scientific_scope='Constructed conduct only, no utility/convergence/risk-estimate or real cost claim')
    write(out/'supervisor_terminal.json',terminal)
    stable_bytes,_=disk_size(out,writer_live=False)
    if stable_bytes>CAPS['output_bytes']:
        terminal['success']=False;terminal['final_cap_failure']=True
        write(out/'supervisor_terminal.json',terminal)
    print(json.dumps({k:terminal[k] for k in ('success','child_exit_code','failure','elapsed_seconds',
        'sampled_aggregate_owned_tree_RSS_peak_bytes','source_before_after_match','testsRun')}),flush=True)
    raise SystemExit(0 if terminal['success'] else 1)


if __name__=='__main__': main()
