"""Actual FINAL_ACK first, unique original-journal transfer, permanent ALLSTOP."""
import hashlib,json,pathlib,subprocess
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph,metadata_pin
P=pathlib.Path(__file__).resolve().parents[2]
OLD='01a19538-993b-7fd1-9b08-16114103927c';NEW='01a1972a-722c-7810-9c05-1981db8e0797'
def read(n):return json.loads((P/n).read_text(encoding='utf8'))
ack=read('manifests/d406_v045_v046_actual_final_ack.json');assert ack.get('isError') is False
dest=[json.loads(x['text']).get('threadId') for x in ack['content'] if x['type']=='text']
assert dest and all(v==NEW for v in dest)
c=read('manifests/continuation_20261101_hub_v045.json')
assert c['child_create_calls']==1 and c['child_thread_id']==NEW and c['ready_verified']['mismatches']==[]
cp=read('work/research_hub_20261016/hub045_compaction_checkpoint.json')
overrides={x['path']:x for x in c['final_canonical_pins']}
for x in cp['critical_pins']+cp['parked_dirty_pins']:
 v=overrides.get(x['path'],x);b=(P/v['path']).read_bytes();assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256'],v['path']
g=ScientificGraph(P/'coordination/research_hub_20261016/scientific_loop');s=g.read()
assert (s['owner'],s['owner_epoch'],s['revision'])==(OLD,6,389)
assert not [a for a in s['attempts'].values() if a['status']=='RESERVED']
target=P/'manifests/d406_graph_owner_transfer_v045_v046.json';assert not target.exists()
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=P,text=True).strip()
receipt=dict(schema='d406.scientific_graph.owner_transfer.v1',old_actual_owner=OLD,new_actual_owner=NEW,old_epoch=6,new_epoch=7,graph_directory=str(g.directory),prior_journal_head=s['head'],verified_single_successor=True,successor_verified_ready=True,final_ack_dispatched=True,predecessor_allstop_after_event=True,actual_final_ack_dispatch_receipt=ack,scientific_commit='2749ffa61a450e992bd7afe139545353c205b5f7',checkpoint_commit='0906f02df9caa94c99f3a561230dec14f400e0a4',final_local_commit=head,actual_remote_head_at_transfer='ad1823e29dfce57eaca2b4b270878fa5ea2201fe',remote_verification='ACTUAL_GH_API_HEAD; later bounded GitIPv4 push failed low speed; no sync claim',next='V046 alone verifies original actualACK/canonical overrides/29critical+7parked/uniqueevent390epoch7, fresh execution identity; due45/35 review then runner repair/fullH inventedcounts resource. Parent permanent ALLSTOP.')
with target.open('x',encoding='utf8') as f:f.write(json.dumps(receipt,indent=2)+'\n')
with g.writer(OLD,6):
 result=g.transfer_owner(NEW,7,metadata_pin(target,scope='ACTUAL_SINGLE_V046_FINAL_ACK_OWNER_TRANSFER'),event_id='V045.ACTUAL_SINGLE_SUCCESSOR_V046_OWNER_TRANSFER',expected_revision=389)
print(json.dumps(result));print('V045 PERMANENT_ALLSTOP; no more shared writes')
