"""Admit actual independent invented-only scene operator checks, not a real study."""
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
    model='work/research_hub_20261016/d407_scene_transfer_v044c.py';checker='work/research_hub_20261016/d407_scene_transfer_check_v044c.py'
    m=pin(model,'FROZEN_SCENE_R2_IMPLEMENTATION');assert m['sha256']=='3fae828aecf11ab1198eb69a1c07407b3f77e9bedabdd98c41612f2336215fb4'
    contract=dict(scope='INVENTED_ONLY_SCENE_R2_OPERATOR_GRADIENT_NATIVE_FIELD_SAVED_QUERY',real_arrays_read=False,real_fit_authorized=False,model=m,checker=pin(checker,'FROZEN_INDEPENDENT_CHECKER'),resource=dict(seconds=180,private_bytes=3*1024**3,OS_reserve_bytes=2*1024**3,device='CPU',dtype='float64',threads=1),required_checks=['full anchor-contrast covariance and masks','D4 grouped-cache/direct equality and explicit relation diagonal','finite40 gauge null-map and16parameter warm-envelope gradients','qualified gamma root and limited gamma0 reachability','complete60step/61incumbent fit/save/freshH-only query'])
    cp='work/research_hub_20261016/d407_scene_check_contract_v044c.json';write(cp,contract)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();old=s['nodes'][s['current']['D407_MOTIF_INTERFACE_LOCAL_REAL_V044B']]
    n={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')}
    inherited=read('protocols/d407_motif_interface_minimum_v044b.json')['source_pins']
    n.update(id='D407_SCENE_R2_INTEGRATED_SOURCE_CHECK_V044C',action='CHECK_SOURCE',route='INTEGRATION',status='OPEN',budget=dict(seconds=180,bytes=3*1024**3,fit_calls=0),permitted_information=dict(numeric_cases=[],query_inputs=['INVENTED_H']),
      unresolved_joint='Actual source R2 full finite graph/count-field/warm-gradient and saved-only predictor verification; invented checks do not establish science or release real fitting.',
      output_contract=dict(kind='SOURCE_TEST',scope='SCENE_R2_NATIVE_FIELD_FINITE_MAP_GRADIENT_PERSISTENCE'),
      premise=dict(id='CompleteDenoisedMolecularSceneOperationAfterSevenRealNegatives',version_sha=m['sha256']))
    n['owner'].update(id='/root/cold_warm_verification',write_scope=[str(ROOT/'work/d407_scene_transfer_constructed_v044c')])
    n['semantic'].update(learning_operation='QualifiedEntropyContinuationNativeMolecularSceneTransfer',predictive_operation='DenoisedCenteredFieldNullSceneCorrespondence',information=['INVENTED_H_COUNTS_MASKS_XY_ONLY'])
    n['source_pins']=[pin(p['path'],'FROZEN_IMPORT_CLOSURE') for p in inherited]+[m,contract['checker']]
    n['required_inputs']=[pin(cp,'EXPLICIT_INVENTED_CHECK_CONTRACT'),pin('work/research_hub_20261016/d407_scene_reconstruction_v044.md','FROZEN_R2_AND_SEAM_SPEC'),pin('work/research_hub_20261016/d407_scene_challenge_v044.md','ACTUAL_INDEPENDENT_MATH_REPAIR')]
    job=dict(card_sha=E.metadata_pin(ROOT/cp,scope='contract')['sha256'],source_sha=E.digest(sorted(p['sha256'] for p in n['source_pins'])),input_sha=E.digest(dict(seed=405,invented=True)),config_sha=E.digest(contract['resource']))
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044c.INTEGRATED_SCENE_CHECK_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044c.BEGIN_ACTUAL_INTEGRATED_SCENE_CHECK',expected_revision=s['revision'])
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_check_admission_v044c.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],model_sha=m['sha256'],checker_sha=contract['checker']['sha256'],revision=g.read()['revision'],real_fit=False)))
if __name__=='__main__':main()
