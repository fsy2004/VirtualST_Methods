"""Admit objective-consistent R4 numerical checks, never a real-data experiment."""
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
    model='work/research_hub_20261016/d407_scene_transfer_v044c_r4.py';checker='work/research_hub_20261016/d407_scene_transfer_r4_check_v044c.py';r3='work/research_hub_20261016/d407_scene_transfer_v044c_r3.py'
    assert pin(model,'model')['sha256']=='dedb6bc26c53a61e4bbff011c7f3ae80767529252079c75ac099ff906156472a'
    assert pin(checker,'checker')['sha256']=='5eabd06f4985eabb7f99d87a0cff673479ff5bab4622bf55aae931ad58e597f0'
    contract=dict(scope='INVENTED_ONLY_SCENE_R4_COMPOSITE_FITTING_AND_QUALIFICATION',model=pin(model,'FROZEN_SCENE_R4'),checker=pin(checker,'FROZEN_INDEPENDENT_R4_CHECKER'),predictor=pin('work/research_hub_20261016/d407_scene_transfer_v044c.py','FROZEN_R2_PREDICTOR'),helpers=pin(r3,'FROZEN_R3_NUMERICAL_HELPERS'),real_fit_authorized=False,
        qualification='Exact J fitting/selection/probes; scientific rawMSE20percent endpoint unchanged',caps=dict(seconds=180,private_bytes=3*1024**3,OS_reserve=2*1024**3,device='CPU',dtype='float64'))
    cp='work/research_hub_20261016/d407_scene_r4_check_contract_v044c.json';write(cp,contract)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_SCENE_R2_INTEGRATED_SOURCE_CHECK_V044C']]
    n={k:copy.deepcopy(v) for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_SCENE_R4_COMPOSITE_FITTING_CHECK_V044C',status='OPEN',unresolved_joint='Objective-consistent full composite-gradient, fitting transactions/caps/stationary paths and honest J-probe qualification; no real RNA or real experiment.',output_contract=dict(kind='SOURCE_TEST',scope='SCENE_R4_COMPOSITE_FIT_PROBE_PERSISTENCE'),premise=dict(id='RegularizedObjectiveConsistencyAfterExactCounterexample',version_sha=contract['model']['sha256']))
    n['semantic']['learning_operation']='EntropyWarmProjectedCurvatureHardCompositeJWithJQualification'
    n['source_pins']=[p for p in n['source_pins'] if 'scene_transfer_check_' not in p['artifact_id']]+[contract['model'],contract['checker'],contract['helpers']]
    n['required_inputs']=[pin(cp,'EXACT_R4_CHECK_CONTRACT'),pin('work/research_hub_20261016/d407_scene_reconstruction_v044.md','CURRENT_FROZEN_R4_MATH_SPEC'),pin('work/d407_scene_transfer_constructed_v044c/check_82a525877ea1/receipt.json','REUSED_ACTUAL_R2_PREDICTOR_MATH_PROOFS')]
    n['owner']['write_scope']=[str(ROOT/'work/d407_scene_transfer_r4_constructed_v044c')]
    job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=contract['model']['sha256'],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']))
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044c.R4_SOURCE_CHECK_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044c.BEGIN_R4_ACTUAL_SOURCE_CHECK',expected_revision=s['revision'])
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_r4_check_admission_v044c.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],revision=g.read()['revision'],model_sha=contract['model']['sha256'],checker_sha=contract['checker']['sha256'])))
if __name__=='__main__':main()
