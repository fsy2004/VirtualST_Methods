"""One-time scoped continuation and explicit model-policy reconciliation."""
import json
import shutil
from pathlib import Path
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph, metadata_pin, ASTRA_HIGH_MODEL_POLICY

ROOT = Path(__file__).resolve().parents[2]
OWNER = '01a1b986-1f9f-7c41-a029-55636cc19a89'
BACKUP = ROOT/'work/research_hub_20261016/v048_reconcile_before'

def read(name):
    return (ROOT/name).read_text(encoding='utf-8-sig')

def write(name, text):
    p=ROOT/name; previous=p.read_bytes(); b=BACKUP/name
    if not b.exists():
        b.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,b)
    newline='\r\n' if b'\r\n' in previous else '\n'
    p.write_bytes(text.replace('\r\n','\n').replace('\n',newline).encode('utf-8'))

def save(name, value):
    write(name,json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
    graph=ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop')
    state=graph.read()
    assert (state['owner'],state['owner_epoch'])==(OWNER,9)
    policy=json.loads(read('knowledge/model_policy.json'))
    policy.update(date='2026-11-08',authority='Latest direct user: fix ALL roles to gpt-6-astra/high; supersedes all low routing')
    for value in policy.values():
        if isinstance(value,dict) and 'reasoning_effort' in value:value['reasoning_effort']='high'
    save('knowledge/model_policy.json',policy)
    for name in ['AGENTS.md','README.md','PLAN.md','docs/agents/continuation.md']:
        text=read(name).replace('gpt-6-astra/low','gpt-6-astra/high').replace('Astra/low','Astra/high')
        text=text.replace('V046 solely owns epoch7 in the original journal; policy event427 preserves legacy\nhistory.', 'V048 solely owns epoch9 in the original journal after transfer event483; versioned model policy preserves legacy history.')
        if name=='PLAN.md':text=text.replace('21.52','21.53')
        write(name,text)
    name='coordination/research_hub_20261016/WORK_PACKAGES_D396.md'
    text=read(name);current,history=text.split('## Historical D396 record',1)
    current=current.replace('21.47','21.53').replace('gpt-6-astra/low','gpt-6-astra/high').replace('V047','V048')
    current=current.replace('Complete reference learner and 7 constructed checks delivered; real adapter next','Joint morphology-distribution/count learner under construction; real studies remain deferred')
    write(name,current+'## Historical D396 record'+history)
    name='PROJECT_MAP.md';text=read(name).replace('PLAN21.45 is soleactiveplan','PLAN21.53 is sole active plan').replace('V046 epoch7 original journal427','V048 epoch9 original journal483').replace('V046 epoch7','V048 epoch9');write(name,text)
    name='knowledge/project.json';value=json.loads(read(name));value['model']={'model':'gpt-6-astra','reasoning_effort':'high'};value['immediate_next']='Complete token-duplication-invariant morphology distribution/count learner, retain full multidisciplinary reading coverage, then concentrated real comparison';save(name,value)
    name='knowledge/project_components.json';value=json.loads(read(name))
    for item in value['active']:
        if item['id']=='coordination:scientific_discovery_graph':item['status']='SOLE_V048_EPOCH9_JOURNAL483_VERSIONED_ASTRA_HIGH_POLICY'
    save(name,value)
    name='coordination/research_hub_20261016/thread_registry.json';value=json.loads(read(name));value['current_scientific_frontier']['plan']='21.53';save(name,value)
    with graph.writer(OWNER,9):
        graph.apply({'op':'MODEL_POLICY','payload':{'policy_id':ASTRA_HIGH_MODEL_POLICY,'authority_pin':metadata_pin(ROOT/'knowledge/model_policy.json',scope='DIRECT_USER_ALL_ROLES_ASTRA_HIGH')}},event_id='V048.DIRECT_USER_ASTRA_HIGH',expected_revision=graph.read()['revision'])
    print(json.dumps({'owner':graph.read()['owner'],'epoch':9,'revision':graph.read()['revision'],'policy':graph.read()['policy']['model_routing_id']}))

if __name__=='__main__':main()
