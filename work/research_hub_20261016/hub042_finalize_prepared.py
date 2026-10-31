"""Run once after actual successor independent READY; stop before ACK."""
import hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];H=Path(__file__).parent
PARENT='01a1917d-0459-71d1-9e6c-2128341ea36b';CHILD='01a192cf-2fe8-7b32-b0df-0bfe778c0c84'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pin(path):
 p=R/path;return dict(path=path,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def run():
 receipt=R/'manifests/continuation_20261101_hub_v042.json';m=read(receipt)
 assert m['child_thread_id']==CHILD and m['create_calls']==1 and not m['final_ack_dispatched']
 ready=read(H/'hub042_child_readonly_READY.json');text=json.dumps(ready)
 assert ready['actual_thread_id']==CHILD and ready['parent_actual_thread_id']==PARENT
 assert ready['status']=='READY_READ_ONLY_NOT_OWNER' and ready['read_only']['canonical_source_git_index_graph_writes'] is False
 cp=read(H/'hub042_compaction_checkpoint.json')
 for key,count in [('critical_pins',39),('parked_dirty_pins',7)]:
  rows=ready['pin_checks'][key];assert len(rows)==count and all(x['match'] and x['expected_sha256']==x['actual_sha256'] for x in rows)
  assert {x['path']:x['actual_sha256'] for x in rows}=={x['path']:x['sha256'] for x in cp[key]}
 for row in cp['critical_pins']+cp['parked_dirty_pins']:assert pin(row['path'])==row,row['path']
 s=read(R/'coordination/research_hub_20261016/scientific_loop/state.json')
 assert (s['owner'],s['owner_epoch'],s['revision'])==(PARENT,3,223)
 assert not any(a['status']=='RESERVED' for a in s['attempts'].values())
 header=f'''# FINAL TRANSFER PREPARED V042 -> V043 / 2026-11-01

Actual successor {CHILD}, parent {PARENT}.
Independent39 critical+7 parked pins matched. Root42/app32, prior review40/30
complete, next45/35. PLAN21.19/full goals ACTIVE_UNPROVEN. Stable20percent not
established: A1gain21.077percent,D1gain4.136percent,B1optimizationNA,full3primaryNA;
available2 descriptive13.5529percent. No server/data expansion/frozenfold retry.
All scientific/source/canonical/Git writers STOP on actual-ID FINAL_ACK dispatch.
V042 retains graph epoch3 until ONE final graph-only transfer to V043 epoch4;
then V042 permanent ALLSTOP. V043 stays READONLY until ACK, final pins/parked7
and same-journal epoch4 verified. No source/fit effect is replayed.
Receipt manifests/continuation_20261101_hub_v042.json. Historical flags create
no new event. Exact next substantive method/finite-learning reconstruction in STATE.

'''
 p=R/'AGENTS.md';p.write_text(header+p.read_text(encoding='utf-8'),encoding='utf-8')
 p=R/'docs/agents/continuation.md';p.write_text(header+p.read_text(encoding='utf-8'),encoding='utf-8')
 for name in ['STATE.md','HANDOFF_N3.md']:
  p=R/name;p.write_text(p.read_text(encoding='utf-8')+f'\nActual single successor {CHILD} independently READY39+7.\nV042 stopped on FINAL_ACK except one graph-only epoch3->4 transaction; final\ncanonical pins and graph transfer receipt govern takeover. No competing writer.\n',encoding='utf-8')
 p=R/'coordination/research_hub_20261016/thread_registry.json';d=read(p)
 d['central_hub'].update(status='STOP_ON_ACK_EXCEPT_FINAL_GRAPH_TRANSFER_THEN_PERMANENT_ALLSTOP')
 d['pending_successor'].update(status='READONLY_READY_VERIFIED_FINAL_ACK_PREPARED')
 write(p,d)
 p=R/'coordination/research_hub_20261016/reanchor_cycle.json';d=read(p);d['last_event'].update(read_only_ready_verified=True,final_ack_prepared=True,final_ack_dispatched=False);write(p,d)
 p=R/'knowledge/project.json';d=read(p);d.update(continuation='manifests/continuation_20261101_hub_v042.json',ownership_barrier=dict(parent=PARENT,successor=CHILD,status='STOP_ON_ACK_EXCEPT_FINAL_GRAPH_ONLY_THEN_ALLSTOP',old_epoch=3,new_epoch=4));write(p,d)
 m.update(status='FINAL_TRANSFER_PREPARED_CHILD_READY39_PLUS7_VERIFIED',child_ready=pin('work/research_hub_20261016/hub042_child_readonly_READY.json'),ready_verified=dict(parent_critical_matches=39,child_critical_matches=39,parent_parked_matches=7,child_parked_matches=7,mismatches=[]),parent_shared_writes='STOP_ON_ACK_EXCEPT_ONE_GRAPH_TRANSFER_THEN_PERMANENT_ALLSTOP',final_ack_prepared=True,
 graph_transfer=dict(directory='coordination/research_hub_20261016/scientific_loop',old_owner=PARENT,old_epoch=3,new_owner=CHILD,new_epoch=4,receipt_path='manifests/d406_graph_owner_transfer_v042_v043.json',status='PENDING_ACTUAL_ACK_DISPATCH'))
 paths=['AGENTS.md','PLAN.md','STATE.md','HANDOFF_N3.md','docs/agents/continuation.md','knowledge/project.json','coordination/research_hub_20261016/thread_registry.json','coordination/research_hub_20261016/reanchor_cycle.json']
 m['final_canonical_pins']=[pin(p) for p in paths];write(receipt,m)
 print(json.dumps(dict(prepared=True,child=CHILD,final_pins=len(paths),parked7=True,graph_revision=s['revision'])))
if __name__=='__main__':run()
