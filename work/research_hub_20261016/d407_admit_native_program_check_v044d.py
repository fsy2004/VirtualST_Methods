"""Admit one independent whole native-program contract check, invented data only."""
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
    model='work/research_hub_20261016/d407_native_program_v044d.py';helper='work/research_hub_20261016/d407_program_bounded_solver_v044d.py';checker='work/research_hub_20261016/d407_native_program_check_v044d.py'
    expected={model:'252efb3251bfe9299c938c8024f8c195d5ed51817fa73e9eafd0c43ca0a68597',helper:'a0417202ed54d85927a209baf9c2d3c94ce54f1b82b57d94b8ef2fb544d24461',checker:'9643efbcaa776e1000604d57d2bdd04d616def4e7ab53c305daad2e23e4fb04a'}
    for p,h in expected.items():assert pin(p,'frozen')['sha256']==h
    contract=dict(scope='INVENTED_ONLY_NATIVE_PROGRAM_COUNT_LAW_MEAN_BOUNDARIES_FIT_NEW_H',sources=[pin(p,'FROZEN_PROGRAMME_SOURCE') for p in expected],real_fit_authorized=False,
        required=['Exact32local/3sharedpatient probabilities and covariance','Independent430digit zero and positive-tiny variance scores','WholeJ firstgrad customVJP and modes/gauges/wholefield formation','One cold complete finite fit with all12Jprobes','Fresh typedH query-only artifact with no sourceH/RNA/posterior or fitting'],caps=dict(seconds=180,private_bytes=3*1024**3,OS_reserve=2*1024**3,device='CPU',dtype='float64'))
    cp='work/research_hub_20261016/d407_native_program_check_contract_v044d.json';write(cp,contract)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_SCENE_R5_BOUND_SOLVER_CHECK_V044C']]
    n={k:copy.deepcopy(v) for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_NATIVE_PROGRAM_JOINT_LAW_SOURCE_CHECK_V044D',status='OPEN',unresolved_joint='Whole mean-preserving molecular-program/native count-law implementation and numerical boundary/fit/publicnewH closure, not real utility.',output_contract=dict(kind='SOURCE_TEST',scope='NATIVE_PROGRAM_EXACT_LAW_BOUNDARIES_FIT_PUBLIC_H'),premise=dict(id='HVisibleProgramCountFormationWithSeparateMeanPreservingRNAFluctuationAfterEightNegatives',version_sha=expected[model]))
    n['semantic'].update(learning_operation='ExactHierarchicalNativeCountProgramMarginalCompositeFit',predictive_operation='WholeHProgramSuperpositionNativeUnconditionalMean')
    n['source_pins']=[p for p in n['source_pins'] if 'scene_transfer_r5_check_' not in p['artifact_id']]+contract['sources']
    n['required_inputs']=[pin(cp,'EXACT_SOURCE_CHECK_CONTRACT'),pin('work/research_hub_20261016/d407_next_native_operation_v044d.md','FROZEN_FINAL_R2_PROGRAMME_SPEC'),pin('work/research_hub_20261016/d407_next_native_challenge_v044d.md','INDEPENDENT_CONSTRUCTIVE_DERIVATION'),pin('work/d407_scene_transfer_r5_constructed_v044c/check_bb53fde94079/receipt.json','REUSED_IMMUTABLE_BOUNDED_SOLVER_MATH')]
    n['owner']['write_scope']=[str(ROOT/'work/d407_native_program_constructed_v044d')]
    job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=expected[model],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']))
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044d.WHOLE_NATIVE_PROGRAM_SOURCE_CHECK_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044d.BEGIN_ACTUAL_NATIVE_PROGRAM_CHECK',expected_revision=s['revision'])
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_native_program_check_admission_v044d.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],revision=g.read()['revision'],model_sha=expected[model],checker_sha=expected[checker])))
if __name__=='__main__':main()
