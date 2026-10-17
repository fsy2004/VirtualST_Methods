"""One frozen D186 H-only discriminator; outer600s includes cold startup.

The scientific output and controller receipts are exclusive. This entry cannot
resume or retry an existing invocation. Metadata-only preparation is separate.
"""
from pathlib import Path
from datetime import datetime, timezone
from hashlib import sha256
from time import perf_counter
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIG = 'experiments/H_ONLY_ARRANGEMENT_20261017/actual_config_v001.json'
CONFIG_SHA = '61adf05003e6246c9a38c58d4d1901654dc2e3bd42213042c8e851f4bd6bdf1e'
RELEASE = 'manifests/h_only_arrangement_development_20261017_release_v001.json'
OUTPUT = 'work/method_construction_20261016/h_only_arrangement_adapter_v001/actual_run01'
WORK = ROOT/'work/research_hub_20261016'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def dump_exclusive(path, value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def bindings(expected_commit):
    assert re.fullmatch(r'[0-9a-f]{40}',expected_commit)
    assert git('rev-parse','HEAD')==expected_commit
    assert sha256((ROOT/CONFIG).read_bytes()).hexdigest()==CONFIG_SHA
    release=read(ROOT/RELEASE)
    assert release['status']=='RELEASED_ONCE_METADATA_VERIFIED_NOT_INVOKED'
    assert release['actual_config']['sha256']==CONFIG_SHA
    for pin in (release['resource_card'],release['protocol'],release['independent_verifier']):
        assert sha256((ROOT/pin['path']).read_bytes()).hexdigest()==pin['sha256']
    return release


def child(expected_commit):
    release_record=bindings(expected_commit)
    sys.path.insert(0,str(ROOT/'src'))
    from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.release import verify_release
    expected=release_record['authorization_binding']
    def authorize(value):
        # Frozen JSON bindings: no open-ended authorization or new config.
        def plain(x):
            if hasattr(x,'items'):return {k:plain(v) for k,v in x.items()}
            if isinstance(x,(list,tuple)):return [plain(v) for v in x]
            return x
        assert plain(value)==expected
        return expected
    release=verify_release(ROOT/CONFIG,CONFIG_SHA,authorize_actual=authorize)
    from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001.runner import run_pipeline
    result=run_pipeline(release)
    status=result['status']
    print(json.dumps(dict(status=status,scientific_evidence=result['scientific_evidence'],
                         output_dir=str(ROOT/OUTPUT))),flush=True)
    return 0 if status=='COMPLETE' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-source-commit',required=True)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.child:return child(args.expected_source_commit)
    release=bindings(args.expected_source_commit)
    sync=read(WORK/'latest_private_sync.json')
    tree=git('rev-parse',args.expected_source_commit+'^{tree}')
    assert sync['commit']==args.expected_source_commit and sync['tree']==tree
    assert sync['status']=='VERIFIED_EXACT_COMMIT_TREE_VIA_GIT_DATABASE_API'
    paths={k:WORK/('h_only_arrangement_actual01_'+suffix) for k,suffix in
           dict(stdout='stdout.log',stderr='stderr.log',start='started.json',process='process.json').items()}
    assert not any(p.exists() for p in paths.values()),'Controller receipts already exist; no retry'
    assert not (ROOT/OUTPUT).exists(),'Output may have consumed its lease; no retry'
    assert release['authorization_binding']['runtime_limits']['max_total_seconds']==600.
    env=os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    command=[sys.executable,str(Path(__file__).resolve()),'--expected-source-commit',
             args.expected_source_commit,'--child']
    timed_out=False
    with paths['stdout'].open('xb') as out,paths['stderr'].open('xb') as err:
        before=perf_counter()
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        common=dict(config_sha256=CONFIG_SHA,output_dir=str(ROOT/OUTPUT),source_commit=args.expected_source_commit,
                    source_tree=tree,pid=proc.pid,controller_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        started=dict(common,kind='scientific_process_start_not_completion',
                     created_utc=datetime.now(timezone.utc).isoformat(),no_retry=True)
        dump_exclusive(paths['start'],started);print(json.dumps(started),flush=True)
        try:
            code=proc.wait(timeout=600.)
        except subprocess.TimeoutExpired:
            timed_out=True;proc.terminate();code=proc.wait(timeout=30.)
        elapsed=perf_counter()-before
    terminal=dict(common,kind='terminal_process_receipt',created_utc=datetime.now(timezone.utc).isoformat(),
                  exit_code=int(code),outer_seconds=elapsed,outer_deadline_seconds=600.,
                  outer_watchdog_terminated=timed_out,no_retry=True)
    dump_exclusive(paths['process'],terminal);print(json.dumps(terminal),flush=True)
    return 1 if timed_out else int(code)


if __name__=='__main__':
    raise SystemExit(main())
