"""Hard owned-process budget for an explicit full13538 H-only probe retry."""
import hashlib,json,subprocess,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];FOLDER=Path(__file__).resolve().parent
out=FOLDER/'d405_full_h_resource_fullpanel_v039_attempt02_supervisor.json'
log=FOLDER/'d405_full_h_resource_fullpanel_v039_attempt02_stdout.log'
if out.exists() or log.exists():raise RuntimeError('fresh attempt only, old failures preserved')
start=time.monotonic();deadline=start+240
with log.open('xb') as stream:
    command=[sys.executable,'-m','work.research_hub_20261016.d405_full_h_resource_v039','--outputs','13538','--attempt','2']
    child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    print(json.dumps(dict(supervisor_pid=os.getpid(),owned_child_pid=child.pid,deadline_seconds=240)),flush=True)
    while child.poll() is None and time.monotonic()<deadline:
        try:child.wait(timeout=min(1,max(.01,deadline-time.monotonic())))
        except subprocess.TimeoutExpired:pass
    timed_out=child.poll() is None
    if timed_out:
        child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait()
receipt=dict(supervisor_pid=os.getpid(),owned_child_pid=child.pid,returncode=child.returncode,
    status='OWNED_HARD_DEADLINE_TERMINATED' if timed_out else 'OWNED_CHILD_TERMINAL',
    hard_seconds=240,elapsed_seconds=time.monotonic()-start,no_input_reduction=True,RNA_read=False,optimizer_steps=0,
    source_pins={n:hashlib.sha256((FOLDER/n).read_bytes()).hexdigest() for n in (
        'd405_full_h_resource_v039.py','d405_overlap_model_v039.py')})
out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2),flush=True)
raise SystemExit(1 if timed_out else child.returncode)
