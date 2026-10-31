"""Freeze the explicit G run02 opportunity after actual scoped independent checks."""
import argparse,copy,hashlib,json,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as graph
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p):
    f=ROOT/p
    return dict(path=p,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--verification',required=True);p.add_argument('--admit',action='store_true');a=p.parse_args()
    verification=read(a.verification)
    assert verification['status']=='PASS', 'Actual independent checks must pass'
    model='work/research_hub_20261016/d407_count_native_v044a.py'
    assert verification['model_sha256']==pin(model)['sha256'], 'Verification must bind final model bytes'
    assert verification['old_model_sha256']=='4fb20e48476b2634db3c51eeddb75610187498bcf580be025350682aaaaa9685'
    assert verification['scientific_evidence'] is False and verification['real_arrays_read'] is False
    # The checker schema is independently authored: root explicitly checks its
    # source pin against the final implementation before invoking this builder.
    owner='01a1942c-6b0d-7571-a01d-3fa877ee1380'
    c=read('protocols/d407_count_native_minimum_v043g.json')
    c.update(status='ROOT_FROZEN_COUNT_NATIVE_V044A',owner=owner,epoch=5,
        variant='SOFTPLUS_COUNT_PATIENT_BANK_V044A',
        execution_identity=pin('manifests/d407_worker_execution_identity_v044a.json'),
        output='work/research_hub_20261016/d407_count_native_local_v044a/run02')
    sources=[x['path'] for x in c['source_pins']]
    sources=[s.replace('d407_count_native_runner_v043g','d407_count_native_runner_v044a').replace('d407_count_native_v043g','d407_count_native_v044a') for s in sources]
    sources.append('work/research_hub_20261016/d407_execution_identity_v044a.py')
    c['source_pins']=[pin(s) for s in sorted(set(sources))]
    for arm in c['arms']:
        arm['module']='work.research_hub_20261016.d407_count_native_v044a'
        if arm['config']['mode'] in ('transfer','generic'):arm['config']['warm_head_cache']=True
    sc=c['scientific_contract'];sc.update(study_id='D407_RELATIVE_COUNT_POISSON_NATIVE_V044A_RUN02',version='NUMERICAL_EQUIVALENT_WARM_HEAD_EXPLICIT_NEW_OPPORTUNITY')
    sc['inner']=sc['inner'].replace('coldheadbeta0','worker/sourcebranch-local qualified numerical beta warmstart; sameuniqueoptimum')
    sc['previous_attempt']='G_run01 terminal optimization incomplete/no score; frozen exact bytes and artifacts retained'
    sc['independent_numerical_verification']=pin(a.verification)
    sc['theta_initialization']='COLD seed405 for every wrapper; no previous-run accepted theta imported'
    sc['retries']=0
    from work.research_hub_20261016 import d407_count_native_runner_v044a as runner
    runner.checked(c)
    identity=runner.R.identity(c)
    # Exercise the fresh process caller using the actual runner import. No model fit.
    cp='protocols/d407_count_native_minimum_v044a_run02.json';write(cp,c)
    code="import json;from pathlib import Path;from work.research_hub_20261016 import d407_count_native_runner_v044a as r;c=json.loads(Path('"+cp+"').read_text());r.checked(c);print(json.dumps(r.R.identity(c)))"
    child=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True,timeout=45)
    assert child.returncode==0,child.stderr
    execution=dict(status='PASS',scope='FRESH_PROCESS_CALLER_IDENTITY_AND_FULL_PINNED_CARD_CHECK_NO_MODEL',parent=identity,child=json.loads(child.stdout),model=pin(model),card=pin(cp))
    write('work/research_hub_20261016/d407_execution_check_v044a.json',execution)
    state=graph.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop').read()
    old=state['nodes'][state['current']['D407_RELATIVE_COUNT_NATIVE_LOCAL_REAL_V043G']]
    node={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')}
    node.update(id='D407_RELATIVE_COUNT_NATIVE_LOCAL_REAL_V044A',status='OPEN',
        unresolved_joint='New explicit run02 after independently verified source-equivalent warm-head numerical repair; unchanged raw endpoint/controls/data/thresholds; all3 all5 seal before score.',
        premise=dict(id='QualifiedUniqueConvexHeadWarmInitializationRepairsMeasuredColdSolveCostNoScientificChange',version_sha=pin(a.verification)['sha256']))
    node['owner'].update(id=owner,write_scope=[str(ROOT/c['output'])])
    def gp(rec,scope):return dict(rec,path=str(ROOT/rec['path']),artifact_id=rec['path'],scope=scope)
    node['required_inputs']=[gp(pin(cp),'EXPLICIT_NEW_G_RUN02_CARD'),gp(pin(a.verification),'ACTUAL_INDEPENDENT_COLD_WARM_VERIFICATION')]
    node['source_pins']=[gp(x,'EXACT_V044_G_SOURCE_CLOSURE') for x in c['source_pins']]
    node['controls']=['SAME_COUNT_GENERIC_G','REMOVAL_C0','FROZEN_STRONG_F_GENERIC_R','EXACT_CONSTANT_MEAN_M']
    job=dict(card_sha=pin(cp)['sha256'],source_sha=graph.digest(sorted(x['sha256'] for x in node['source_pins'])),input_sha=graph.digest(c['folds']),config_sha=graph.digest(c['arms']),protocol_id=sc['study_id'])
    write('work/research_hub_20261016/d407_new_opportunity_v044a.json',dict(status='ROOT_AUTHORIZED_BEFORE_G_QUERY_SCORES',owner=owner,epoch=5,previous='8d8ed442b85a604403722d122fcfacf923cb05b155a06e588435175b29f43e0a',numerical_change_only=True,all_arms_matched=True,cold_theta=True,card=pin(cp),verification=pin(a.verification),job=job))
    g=graph.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop')
    if a.admit:
        with g.writer(owner,5):
            tested=copy.deepcopy(node)
            tested.update(id='D407_EQUIVALENT_COUNT_HEAD_VERIFICATION_V044A',action='CHECK_SOURCE',route='INTEGRATION',permitted_information=dict(numeric_cases=[],query_inputs=['INVENTED_H']),budget=dict(seconds=0,bytes=3221225472,fit_calls=0),output_contract=dict(kind='SOURCE_TEST',scope='COLD_WARM_IMPLICIT_GRADIENT_TRANSACTION_SAVED_QUERY'))
            s=g.apply(dict(op='NODE',payload=dict(node=tested)),event_id='V044a.ACTUAL_NUMERICAL_VERIFICATION_NODE',expected_revision=g.read()['revision'])
            receipt=gp(pin(a.verification),'ACTUAL_INDEPENDENT_CONSTRUCTED_CHECKS')
            receipt.update(executor='/root/cold_warm_verification',receipt_id='V044A_INDEPENDENT_COLD_WARM_CHECKS')
            evidence=dict(id='EVIDENCE.V044A_COLD_WARM',kind='SOURCE_TEST',scope=tested['output_contract']['scope'],source_sha=pin(model)['sha256'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=True,tool_receipt=receipt,claims=['scoped_correctness'],outputs=[receipt])
            s=g.apply(dict(op='ADOPT_EVIDENCE',payload=dict(node_id=tested['id'],evidence=evidence)),event_id='V044a.ADOPT_ACTUAL_NUMERICAL_VERIFICATION',expected_revision=s['revision'])
            s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044a.NEW_EQUIVALENT_COUNT_OPPORTUNITY',expected_revision=g.read()['revision'])
            edge=dict(id='V044A_CHECKS_REQUIRED_BEFORE_RUN02',kind='requires',producer=tested['id'],consumer=node['id'],producer_version=s['current'][tested['id']],required_scope=tested['output_contract']['scope'],acceptance='VERIFIED_SCOPED')
            s=g.apply(dict(op='EDGE',payload=dict(edge=edge)),event_id='V044a.REQUIRE_ACTUAL_CHECKS_BEFORE_RUN02',expected_revision=s['revision'])
            admission=g.begin(node['id'],job,event_id='V044a.BEGIN_RUN02',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[sc['study_id']],card_sha=job['card_sha']))
        assert admission['dispatch_allowed']
        write('work/research_hub_20261016/d407_real_admission_v044a.json',admission)
    print(json.dumps(dict(card=pin(cp),identity=execution['child'],admitted=a.admit)))
if __name__=='__main__':main()
