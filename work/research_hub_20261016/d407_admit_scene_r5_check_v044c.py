"""Admit final independent SciPy-bound solver checks; no real RNA experiment."""
import copy,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2);f.write('\n')
def pin(p,scope):return dict(E.metadata_pin(ROOT/p,scope=scope),artifact_id=p)
def main():
    model='work/research_hub_20261016/d407_scene_transfer_v044c_r5.py';checker='work/research_hub_20261016/d407_scene_transfer_r5_check_v044c.py'
    assert pin(model,'model')['sha256']=='49b0619bd97a3773eacdef6b042d82b2ccc2df0f3988e30284e20e0174e192e3'
    assert pin(checker,'checker')['sha256']=='04c3466f768d9014fe09ba0d39e86535d8ad8bb5b1e3b6e9e9439ce323a7f448'
    contract=dict(scope='INVENTED_ONLY_GENUINE_BOUND_SOLVER_TRANSACTIONS_AND_ONE_COLD_FIT',model=pin(model,'FROZEN_R5_BOUND_SOLVER'),checker=pin(checker,'FROZEN_R5_INDEPENDENT_CHECKER'),real_fit_authorized=False,
        mathematics_reused=['R2 field/finite40/warm gradients','R4 hard gamma J chain/objective consistency'],caps=dict(seconds=180,private_bytes=3*1024**3,OS_reserve=2*1024**3,device='CPU',dtype='float64'),scientific_endpoint='unchanged raw native MSE20percent')
    cp='work/research_hub_20261016/d407_scene_r5_check_contract_v044c.json';write(cp,contract)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_SCENE_R4_COMPOSITE_FITTING_CHECK_V044C']]
    n={k:copy.deepcopy(v) for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_SCENE_R5_BOUND_SOLVER_CHECK_V044C',status='OPEN',unresolved_joint='Actual bound-aware solver accepted-state/clock/strict trial semantics and one complete cold invented full-field learner; source proof not scientific benefit.',output_contract=dict(kind='SOURCE_TEST',scope='SCENE_R5_BOUND_SOLVER_TRANSACTIONS_AND_QUALIFIED_FIT'),premise=dict(id='TrueActiveSetSubspaceLBFGSBReplacesClippedUnconstrainedDirection',version_sha=contract['model']['sha256']))
    n['semantic']['learning_operation']='GenuineLBFGSBWarmHardCompositeJWithAuditedNEWXAndJQualification'
    n['source_pins']=[p for p in n['source_pins'] if 'scene_transfer_r4_check_' not in p['artifact_id']]+[contract['model'],contract['checker']]
    n['required_inputs']=[pin(cp,'EXACT_R5_CHECK_CONTRACT'),pin('work/research_hub_20261016/d407_scene_reconstruction_v044.md','FROZEN_R5_SCIENTIFIC_NUMERICAL_SPEC'),pin('work/d407_scene_transfer_r4_constructed_v044c/check_6ebd15c2ebb8/receipt.json','REUSED_R4_EXACT_CHAIN_AND_INCOMPLETE_EVIDENCE')]
    n['owner']['write_scope']=[str(ROOT/'work/d407_scene_transfer_r5_constructed_v044c')]
    job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=contract['model']['sha256'],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']))
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044c.R5_BOUND_SOLVER_CHECK_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044c.BEGIN_R5_ACTUAL_SOURCE_CHECK',expected_revision=s['revision'])
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_r5_check_admission_v044c.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],revision=g.read()['revision'],model_sha=contract['model']['sha256'],checker_sha=contract['checker']['sha256'])))
if __name__=='__main__':main()
