"""Admit source-equivalent acceleration checks, not a statistical opportunity."""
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
    model='work/research_hub_20261016/d407_native_program_v044d_fast.py';checker='work/research_hub_20261016/d407_native_program_fast_check_v044d.py'
    assert pin(model,'model')['sha256']=='ec8db64b9e459eda76290df5f63f770ef1e11d00ba27fc25aee06bfd4a770b69'
    assert pin(checker,'checker')['sha256']=='c6c9d2dc92b08fd0193b823fe69e376d47826718f7bc6c91c87cde0872b59560'
    contract=dict(scope='NUMERICAL_EQUIVALENCE_FAST_SAME_NATIVE_PROGRAM_LAW',sources=[pin(model,'FROZEN_EQUIVALENT_FAST_BACKEND'),pin(checker,'FROZEN_INDEPENDENT_EQUIVALENCE_CHECKER')],
        unchanged='Same prediction/likelihood/params/priors/precision/masks/fullstates; same100MAX/240s/30reserve/300worker/12J1e-4',
        required='Old/new F/J/R ALLparametergradients, fourmodes/boundaries/tiny/currentposterior, value-only same12Jprobes, onecoldfit/publicH',real_fit_authorized=False,caps=dict(seconds=180,private_bytes=3*1024**3,OS_reserve=2*1024**3,device='CPU',dtype='float64'))
    cp='work/research_hub_20261016/d407_native_program_fast_check_contract_v044d.json';write(cp,contract)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_NATIVE_PROGRAM_JOINT_LAW_SOURCE_CHECK_V044D']]
    n={k:copy.deepcopy(v) for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_NATIVE_PROGRAM_EQUIVALENT_FAST_CHECK_V044D',status='OPEN',unresolved_joint='Same full native count-law evaluation must become fast without changing objective/gradients/precision or final scientific endpoint.',output_contract=dict(kind='SOURCE_TEST',scope='NATIVE_PROGRAM_FAST_FULL_EQUIVALENCE_FIT_PUBLIC_H'),premise=dict(id='BatchedExactPairedScoresAndEquivalentValueOnlyDirectionalProbes',version_sha=contract['sources'][0]['sha256']))
    n['source_pins']=[p for p in n['source_pins'] if 'd407_native_program_check_' not in p['artifact_id']]+contract['sources']
    n['required_inputs']=[pin(cp,'EXACT_EQUIVALENCE_CONTRACT'),pin('work/d407_native_program_constructed_v044d/check_6923dceb28d2/receipt.json','REUSED_ACTUAL_ORIGINAL_LAW_MATH_CHECKS'),pin('work/research_hub_20261016/d407_native_program_fast_implementation_v044d.json','ACTUAL_DEVELOPER_PROFILE_AND_EQUIVALENCE')]
    n['owner']['write_scope']=[str(ROOT/'work/d407_native_program_fast_constructed_v044d')]
    job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=contract['sources'][0]['sha256'],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']))
    with g.writer(s['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044d.EQUIVALENT_FAST_SOURCE_CHECK_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044d.BEGIN_EQUIVALENT_FAST_ACTUAL_CHECK',expected_revision=s['revision'])
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_native_program_fast_check_admission_v044d.json',a)
    print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],revision=g.read()['revision'],model_sha=contract['sources'][0]['sha256'],checker_sha=contract['sources'][1]['sha256'])))
if __name__=='__main__':main()
