from pathlib import Path
import json,struct,time,hashlib,sys,inspect,zipfile
from datetime import datetime,timezone
sys.path.insert(0,str(Path('experiments/N3_UTOPIA_ARCHIVE_DIRECTORY').resolve()))
import inspect_directory as m
h=Path('experiments/N3_UTOPIA_ARCHIVE_DIRECTORY')
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
old=load(h/'run01_directory.json'); start=load(h/'run01_receipt.json')
assert old['http_attempts']==5 and old['body_bytes']==25264
raw=Path('work/n3_archive_directory/attempt_002.bin').read_bytes()
sig,sz,made,needed,disk,cd_disk,n1,n2,cs,co=struct.unpack_from('<IQHHIIQQQQ',raw)
lsig,ldisk,offset,disks=struct.unpack_from('<IIQI',raw,56)
total=old['archives'][0]['publisher_bytes']; e=old['archives'][0]['eocd']
assert (sig,sz,disk,cd_disk,lsig,ldisk,disks)==(0x06064b50,44,0,0,0x07064b50,0,0)
assert n1==n2==e['entries'] and cs==e['cd_size'] and co+cs==offset==total-98
_, archives=m.validate_inputs()
original_mono=start['monotonic_ns']/1e9
assert 0<=time.monotonic()-original_mono<900
registration={'decision':'D053','utc':m.now_utc(),'reason':'Preserved total_disks=0 anomaly; stdlib zipfile accepts 0, all disk numbers, counts, offsets and boundaries independently consistent. One remaining metadata request; original ceilings retained.','prior_attempts':5,'prior_body_bytes':25264,'original_start':start['utc'],'range':[co,co+cs-1],'source_sha256':m.sha256_file(Path(__file__)),'stdlib_rule':inspect.getsource(zipfile._EndRecData64)}
m.write_exclusive(h/'run01_supplement_registration.json',registration)
with (h/'run01_supplement_requests.jsonl').open('x',encoding='utf-8') as journal:
 c=m.RangeClient(journal,original_mono); c.attempts=5; c.body_bytes=25264
 out={'status':'incomplete','preserved_locator_total_disks':0,'registered_assessment':'metadata-only compatibility continuation, no archive extraction or payload validation'}
 try:
  body=c.get(archives[0],co,co+cs-1,'N1_central_directory_with_preserved_locator_anomaly')
  entries=m.parse_central(body,n2,co)
  out.update(status='complete_directory_with_locator_anomaly',entries=entries)
 except m.StopInspection as exc: out['reason']=str(exc)
 out.update(total_http_attempts=c.attempts,total_body_bytes=c.body_bytes,elapsed_since_original_start_seconds=time.monotonic()-original_mono,completed_at_utc=m.now_utc())
m.write_exclusive(h/'run01_supplement_directory.json',out)
print(json.dumps({k:v for k,v in out.items() if k!='entries'})); print('entries',len(out.get('entries',[])))
