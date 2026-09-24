import io,zipfile,json,hashlib
from pathlib import Path
h=Path('experiments/N3_UTOPIA_ARCHIVE_DIRECTORY')
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
a=load(h/'run01_directory.json'); b=load(h/'run01_supplement_directory.json')
logs=[json.loads(l) for p in [h/'run01_requests.jsonl',h/'run01_supplement_requests.jsonl'] for l in p.read_text().splitlines()]
requests={v['attempt']:v for v in logs if v['event']=='request_start'}
segments={'N1':[], 'N2':[]}; total_bytes=0
for row in logs:
 if row['event']!='request_end':continue
 p=Path(row['body_path']); raw=p.read_bytes(); assert len(raw)==row['body_bytes'] and hashlib.sha256(raw).hexdigest()==row['body_sha256']
 req=requests[row['attempt']]; first,last=map(int,req['range'].split('=')[1].split('-')); assert len(raw)==last-first+1 and row['status']==206
 segments[req['role']].append((first,raw)); total_bytes+=len(raw)
class OnlyDirectory(io.RawIOBase):
 def __init__(self,size,parts):self.size=size;self.parts=parts;self.pos=0
 def seek(self,off,whence=0):self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off;return self.pos
 def tell(self):return self.pos
 def read(self,n=-1):
  n=self.size-self.pos if n<0 else n
  for off,raw in self.parts:
   if off<=self.pos and self.pos+n<=off+len(raw):start=self.pos-off;self.pos+=n;return raw[start:start+n]
  raise ValueError('Attempt to read outside retained directory ranges')
verified=[]
for idx,role in enumerate(['N1','N2']):
 listing=b['entries'] if role=='N1' else a['archives'][1]['entries']; stream=OnlyDirectory(a['archives'][idx]['publisher_bytes'],segments[role])
 with zipfile.ZipFile(stream) as z: independently=[{'name':i.filename,'compressed_bytes':i.compress_size,'uncompressed_bytes':i.file_size,'crc32':f'{i.CRC:08x}','compression_method':i.compress_type} for i in z.infolist()]
 assert independently==listing
 verified.append({'role':role,'entries':len(listing),'stdlib_metadata_match':True})
assert len(requests)==6 and total_bytes==48303
out={'status':'passed','network_requests_in_verification':0,'scientific_member_reads':0,'http_attempts':6,'body_bytes':total_bytes,'independent_parser':'stdlib zipfile, virtual file restricted to retained directory ranges','archives':verified,'N1_anomaly':'locator total disks 0 retained; stdlib accepts 0; all other verified fields consistent'}
(h/'independent_verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
print('N1 substantive names:')
for x in b['entries']:
 n=x['name'].split('/',1)[-1]
 if not n.startswith('aux_outputs/per_cycle_channel_images/') and not n.startswith('analysis/'):print(n)
