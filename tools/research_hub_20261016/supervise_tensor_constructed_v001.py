"""One NEW bounded constructed-test child tree, after original actual terminal."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--output',required=True)
p.add_argument('--record',required=True);p.add_argument('--tests',nargs='*');a=p.parse_args()
repo=Path(a.repo).resolve();record=Path(a.record).resolve()
terminal=repo/'manifests/native_response_optimized_local_actual_20261021_result_v002.json'
if not terminal.is_file() or json.loads(terminal.read_bytes()).get('status')!='CLOSED_FIXED_7200S_DEADLINE_INCOMPLETE_NO_EFFICACY_SCORE':
    raise RuntimeError('Original actual terminal required before NEW constructed child')
if record.exists():raise FileExistsError('Exclusive test supervisor receipt required')
record.parent.mkdir(parents=True,exist_ok=True)
command=[sys.executable,str(repo/'tools/research_hub_20261016/run_tensor_constructed_v001.py'),
    '--repo',str(repo),'--output',a.output]
if a.tests is not None:command+=['--tests']+a.tests
peak=0;samples=0;reason=None;started=time.monotonic()
with record.with_suffix('.stdout.txt').open('x',encoding='utf-8') as out,record.with_suffix('.stderr.txt').open('x',encoding='utf-8') as err:
    child=subprocess.Popen(command,stdout=out,stderr=err,cwd=repo,env=dict(os.environ),
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    owner=psutil.Process(child.pid);created=owner.create_time()
    record.with_suffix('.launch.json').write_text(json.dumps(dict(pid=child.pid,create_time=created,command=command))+'\n',encoding='utf-8')
    print(json.dumps(dict(pid=child.pid,create_time=created,output=a.output)),flush=True)
    while child.poll() is None:
        try:
            tree=[owner]+owner.children(recursive=True)
            rss=sum(proc.memory_info().rss for proc in tree if proc.is_running())
        except psutil.NoSuchProcess:continue
        peak=max(peak,rss);samples+=1
        if rss>3758096384:reason='OWNED_TEST_TREE_RSS_CAP'
        if time.monotonic()-started>600:reason='TEST_600S_WALL_CAP'
        if reason:
            for proc in reversed(tree):
                try:proc.kill()
                except psutil.NoSuchProcess:pass
            break
        time.sleep(.2)
    code=child.wait()
result=dict(pid=child.pid,create_time=created,exit_code=code,elapsed_seconds=time.monotonic()-started,
    sampled_owned_tree_RSS_peak=peak,samples=samples,termination_reason=reason,
    scope='NEW explicitly launched invented-only test child plus its descendants; summed sampled RSS, not continuous unique memory',
    original_actual_reinvoked=False,real_data_or_models=False)
record.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
sys.exit(0 if code==0 and reason is None else 1)
