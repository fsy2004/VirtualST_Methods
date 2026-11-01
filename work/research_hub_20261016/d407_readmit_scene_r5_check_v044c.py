"""Rebind an unexecuted checker preflight repair; one actual final check follows."""
import copy,hashlib,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2);f.write('\n')
def pin(p,scope):return dict(E.metadata_pin(ROOT/p,scope=scope),artifact_id=p)
def main():
    checker='work/research_hub_20261016/d407_scene_transfer_r5_check_v044c.py';review=read('work/research_hub_20261016/d407_scene_r5_predispatch_checker_review_v044c.json')
    data=(ROOT/checker).read_bytes();assert hashlib.sha256(data).hexdigest()=='f3f5a9cca085d97b1ebb1849a74b1857a60bc9c0852f96788e738c32496d0cb8'
    lines=data.splitlines(keepends=True);patch=review['reverse_patch'];lines.insert(patch['zero_based_line'],patch['line'].encode())
    assert hashlib.sha256(b''.join(lines)).hexdigest()==review['checker_before_sha256'],'exact preflight source recoverable from one-line reverse patch'
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();n=copy.deepcopy(s['nodes'][s['current']['D407_SCENE_R5_BOUND_SOLVER_CHECK_V044C']]);ad=read('work/research_hub_20261016/d407_scene_r5_check_admission_v044c.json')
    contract=read('work/research_hub_20261016/d407_scene_r5_check_contract_v044c.json');contract.update(checker=pin(checker,'FROZEN_REPAIRED_R5_CHECKER'),predispatch_review=pin('work/research_hub_20261016/d407_scene_r5_predispatch_checker_review_v044c.json','ACTUAL_STATIC_REVIEW_AND_EXACT_REVERSE_PATCH'),prior_numeric_dispatch=False,repair='Remove one false newest-evaluation membership assertion; qualification/identity/Armijo/caps unchanged')
    cp='work/research_hub_20261016/d407_scene_r5_check_contract_v044c_run02.json';write(cp,contract)
    for k in ('version','semantic_key','premise_key'):n.pop(k,None)
    n['status']='OPEN';n['source_pins']=[contract['checker'] if p['artifact_id']==checker else p for p in n['source_pins']]
    n['required_inputs']=[pin(cp,'EXPLICIT_REPAIRED_R5_CHECK_CONTRACT') if p['artifact_id']=='work/research_hub_20261016/d407_scene_r5_check_contract_v044c.json' else p for p in n['required_inputs']]
    job=copy.deepcopy(ad['attempt']['job']);job['card_sha']=pin(cp,'contract')['sha256']
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044c.R5_PRE_DISPATCH_ASSERTION_REPAIRED',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044c.BEGIN_R5_REPAIRED_ACTUAL_CHECK',expected_revision=s['revision'],ordinal=2)
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_r5_check_admission_v044c_run02.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],revision=g.read()['revision'],checker_sha=contract['checker']['sha256'],model_sha=contract['model']['sha256'])))
if __name__=='__main__':main()
