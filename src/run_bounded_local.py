"""Finite local process monitor; no model/data logic and no retry."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
import psutil

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory');parser.add_argument('module');parser.add_argument('card')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    card=json.loads((root/args.card).read_text(encoding='utf-8-sig'))
    directory=root/args.directory;directory.mkdir(exist_ok=True,parents=True)
    receipt=directory/'resource_guard.json'
    if receipt.exists():raise RuntimeError('Invocation receipt already exists')
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):env[key]='1'
    begin=time.monotonic();observed_rss=observed_cpu=0;reason=None;samples=0
    with (directory/'stdout.txt').open('x',encoding='utf-8') as out,(directory/'stderr.txt').open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-m',args.module,args.card],cwd=root,env=env,stdout=out,stderr=err)
        process=psutil.Process(child.pid)
        while True:
            try:
                observed_rss=max(observed_rss,process.memory_info().rss)
                observed_cpu=max(observed_cpu,sum(process.cpu_times()[:2]));samples+=1
            except psutil.NoSuchProcess:pass
            status=child.poll()
            if status is not None:break
            if time.monotonic()-begin>card['wall_cap_seconds']:reason='WALL_CAP'
            elif observed_cpu>card['cpu_cap_seconds']:reason='CPU_CAP'
            elif observed_rss>card['memory_cap_bytes']:reason='RSS_CAP'
            if reason:
                child.terminate();child.wait(timeout=30);status=child.returncode;break
            time.sleep(.05)
    result=dict(schema='virtualst.local_resource_guard.v1',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),module=args.module,card=args.card,invocations=1,retries=0,exit_code=status,termination_reason=reason,startup_inclusive_wall_seconds=time.monotonic()-begin,observed_cpu_max_seconds=observed_cpu,sampled_rss_max_bytes=observed_rss,sample_interval_seconds=.05,samples=samples,continuous_peak_verified=False,scope='Child process and its threads only; sampled CPU/RSS may miss final interval. Scientific summary has internal finalCPU/wall. No scientific pass inferred.')
    with receipt.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(status if status else (1 if reason else 0))

if __name__=='__main__':main()
