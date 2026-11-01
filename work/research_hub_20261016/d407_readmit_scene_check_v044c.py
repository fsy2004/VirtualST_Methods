"""Preserve an actual checker failure and admit its one-line compatibility repair."""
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
    checker='work/research_hub_20261016/d407_scene_transfer_check_v044c.py';old='work/research_hub_20261016/d407_scene_transfer_check_v044c_failed_numpy_scalar.py'
    b=(ROOT/checker).read_bytes();prior=b.replace(b'variance=(full@np.diag(mu)@full.T).item()',b'variance=float(full@np.diag(mu)@full.T)')
    assert hashlib.sha256(prior).hexdigest()=='2e4c51b1ab0132dd51d7f5269e531473f3a5e85365071ab1ff4c317809f01378'
    with (ROOT/old).open('xb') as f:f.write(prior)
    assert pin(checker,'repaired')['sha256']=='07fc9a97f1afe9068ada39f767904e2c1a843ee8349fdc7dd84587ae48b310f5'
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');ad=read('work/research_hub_20261016/d407_scene_check_admission_v044c.json');s=g.read();node=copy.deepcopy(s['nodes'][s['current'][ad['attempt']['node_id']]])
    contract=read('work/research_hub_20261016/d407_scene_check_contract_v044c.json');contract.update(checker=pin(checker,'FROZEN_INDEPENDENT_CHECKER'),prior_failure=pin('work/d407_scene_transfer_constructed_v044c/check_9dd1131bbcd8/receipt.json','ACTUAL_NUMPY_SCALAR_CHECKER_FAILURE'),old_checker_recovery=pin(old,'EXACT_OLD_CHECKER_BYTES_RECOVERED_AND_HASH_VERIFIED'),repair='Only float(1x1array) -> .item(); model/thresholds unchanged')
    cp='work/research_hub_20261016/d407_scene_check_contract_v044c_run02.json';write(cp,contract)
    for key in ('version','semantic_key','premise_key'):node.pop(key,None)
    node['source_pins']=[pin(checker,'FROZEN_INDEPENDENT_CHECKER') if p['artifact_id']==checker else p for p in node['source_pins']]
    node['required_inputs']=[pin(cp,'EXPLICIT_REPAIRED_CHECK_CONTRACT') if p['artifact_id']=='work/research_hub_20261016/d407_scene_check_contract_v044c.json' else p for p in node['required_inputs']]
    node['status']='OPEN';job=copy.deepcopy(ad['attempt']['job']);job.update(card_sha=pin(cp,'contract')['sha256'],source_sha=E.digest(sorted(p['sha256'] for p in node['source_pins'])))
    with g.writer(s['owner'],5):
        g.finish(ad['attempt']['id'],dict(summary='Actual independent checker stopped at NumPy nonzero-dimensional scalar conversion; no model/math failure inferred. Exact failed checker recovered by verified hash; one-line compatibility repair only.',failure='FAILED_EXECUTION',external_execution_receipt=contract['prior_failure'],failed_checker_recovery=contract['old_checker_recovery']),[],event_id='V044c.CHECKER_NUMPY_FAILURE',expected_revision=g.read()['revision'])
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044c.CHECKER_NUMPY_REPAIR_VERSION',expected_revision=g.read()['revision'])
        a=g.begin(node['id'],job,event_id='V044c.BEGIN_SCENE_CHECK_RUN02',expected_revision=s['revision'],ordinal=2)
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_check_admission_v044c_run02.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],checker_sha=contract['checker']['sha256'],revision=g.read()['revision'],model_unchanged=True)))
if __name__=='__main__':main()
