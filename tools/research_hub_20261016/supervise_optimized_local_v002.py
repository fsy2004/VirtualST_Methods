"""One owned local process; sampled RSS/wall caps and retained raw streams."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
import psutil

p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--script',required=True);p.add_argument('--output',required=True);p.add_argument('--record',required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text(encoding='utf-8'));record=Path(a.record);record.parent.mkdir(parents=True,exist_ok=True)
if record.exists():raise FileExistsError('Exclusive supervisor record required')
env=dict(os.environ);env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
start=time.monotonic();peak=0;samples=0;reason=None
with record.with_suffix('.stdout.txt').open('x',encoding='utf-8') as stdout,record.with_suffix('.stderr.txt').open('x',encoding='utf-8') as stderr:
 child=subprocess.Popen([sys.executable,a.script,'--plan',a.plan,'--output',a.output],env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 launch=dict(pid=child.pid,script=a.script,plan=a.plan,output=a.output)
 record.with_suffix('.launch.json').write_text(json.dumps(launch,indent=2)+'\n',encoding='utf-8');print(json.dumps(launch),flush=True)
 proc=psutil.Process(child.pid);last=0
 while child.poll() is None:
  try:rss=proc.memory_info().rss
  except psutil.NoSuchProcess:break
  peak=max(peak,rss);samples+=1;elapsed=time.monotonic()-start
  if rss>plan['max_process_RSS_bytes']:reason='PROCESS_RSS_CAP';child.kill();break
  if elapsed>plan['total_seconds']+30:reason='WALL_CAP';child.kill();break
  if elapsed-last>=30:print(json.dumps(dict(pid=child.pid,elapsed_seconds=elapsed,sampled_RSS_peak=peak)),flush=True);last=elapsed
  time.sleep(.2)
 code=child.wait()
result=dict(pid=child.pid,exit_code=code,elapsed_seconds=time.monotonic()-start,sampled_process_RSS_peak=peak,sample_interval_seconds=.2,samples=samples,termination_reason=reason,
 scope='Explicitly launched child process only; sampled RSS not a continuous peak; CUDA allocator peak recorded by child')
record.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
sys.exit(0 if code==0 and reason is None else 1)
