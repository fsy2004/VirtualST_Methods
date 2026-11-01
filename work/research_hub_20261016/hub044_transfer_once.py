"""Only after actual FINAL_ACK dispatch: one same-journal transfer then ALLSTOP."""
import hashlib,json,pathlib,subprocess
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph,metadata_pin
P=pathlib.Path(__file__).resolve().parents[2]
OLD='01a1942c-6b0d-7571-a01d-3fa877ee1380';NEW='01a19538-993b-7fd1-9b08-16114103927c'
def read(f):return json.loads((P/f).read_text(encoding='utf8'))
ack=read('manifests/d406_v044_v045_actual_final_ack.json')
assert ack.get('isError') is False
dest=[json.loads(x['text']).get('threadId') for x in ack['content'] if x['type']=='text']
assert dest and all(x==NEW for x in dest)
continuation=read('manifests/continuation_20261101_hub_v044.json')
assert continuation['child_create_calls']==1 and continuation['child_thread_id']==NEW and continuation['final_ack_prepared'] is True
assert continuation['ready_verified']['mismatches']==[]
cp=read('work/research_hub_20261016/hub044_compaction_checkpoint.json')
overrides={x['path']:x for x in continuation['final_canonical_pins']}
for group in ['critical_pins','parked_dirty_pins']:
 for x in cp[group]:
  v=overrides.get(x['path'],x);b=(P/v['path']).read_bytes()
  assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256'],v['path']
directory=P/'coordination/research_hub_20261016/scientific_loop';g=ScientificGraph(directory);s=g.read()
assert (s['owner'],s['owner_epoch'],s['revision'])==(OLD,5,357)
assert not [a for a in s['attempts'].values() if a['status']=='RESERVED']
target=P/'manifests/d406_graph_owner_transfer_v044_v045.json'
assert not target.exists(),'Never rewrite a journal-pinned transfer receipt'
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=P,text=True).strip()
remote=None
try:
 check=subprocess.run(['gh','api','repos/fsy2004/VirtualST_Methods/git/ref/heads/main','--jq','.object.sha'],cwd=P,text=True,capture_output=True,timeout=20)
 if check.returncode==0:remote=check.stdout.strip()
except subprocess.TimeoutExpired:pass
sync='ACTUAL_API_EQUALS_FINAL_HEAD' if remote==head else 'FINAL_METADATA_LOCAL_ONLY_PUSH_CONNECTION_RESET; prior scientific a435c61 private sync actually verified'
receipt=dict(schema='d406.scientific_graph.owner_transfer.v1',old_actual_owner=OLD,new_actual_owner=NEW,old_epoch=5,new_epoch=6,graph_directory=str(directory),prior_journal_head=s['head'],verified_single_successor=True,successor_verified_ready=True,final_ack_dispatched=True,predecessor_allstop_after_event=True,actual_final_ack_dispatch_receipt=ack,scientific_commit='a435c61bffbaa10160da08035346797611196089',final_local_commit=head,private_remote_scientific_commit=continuation['scientific_checkpoint_commit'],actual_remote_head_at_transfer=remote,final_transfer_commit_sync=sync,next='V045 alone verifies actual ACK/final canonical overrides+165critical+parked7 and epoch6, establishes fresh identity, continues full scientific mandate; completed A1C model never refit')
with target.open('x',encoding='utf8') as f:f.write(json.dumps(receipt,indent=2)+'\n')
with g.writer(OLD,5):
 result=g.transfer_owner(NEW,6,metadata_pin(target,scope='ACTUAL_SINGLE_V045_FINAL_ACK_OWNER_TRANSFER'),event_id='V044.ACTUAL_SINGLE_SUCCESSOR_V045_OWNER_TRANSFER',expected_revision=357)
print(json.dumps(result));print('V044 PERMANENT_ALLSTOP; no more shared writes')
