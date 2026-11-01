"""Admit only remaining work under explicit preserved scientific opportunity."""
import copy,json,sys,pathlib
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
base='work/research_hub_20261016/';cp='protocols/d407_program_remaining_minimum_v045.json';c=read(cp)
from work.research_hub_20261016 import d407_program_remaining_runner_v045 as runner
runner.checked(c)
# Independent source review is required before any action can be reserved.
review=read(base+'d407_remaining_review_v045.json');assert review['status']=='PASS'
old_admission=read(base+'d407_native_program_real_admission_v044d.json');g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();old_attempt=s['attempts'][old_admission['attempt']['id']];assert old_attempt['status']=='FINISHED' and s['statuses'][old_attempt['node_id']]['failure']=='FAILED_EXECUTION'
op=base+'d407_remaining_administrative_opportunity_v045.json'
write(op,dict(status='AUTHORIZED_REMAINING_ONLY_NO_REPLAY',owner=c['owner'],epoch=6,prior_attempt=old_attempt['id'],prior_failure='FAILED_EXECUTION_NO_SCORE',completed_A1_C='REUSED_ONCE_NO_OPTIMIZER_NO_NEW_OPPORTUNITY',remaining_wrappers=23,cold_learners=11,refs_and_mean=12,original_trace='MISSING_NOT_RECONSTRUCTED',original_scientific_contract_unchanged=True,budgets_unchanged=True,all24_seals_before_score=True,card=pin(cp,'REMAINING_ONLY_CARD'),review=pin(base+'d407_remaining_review_v045.json','ACTUAL_INDEPENDENT_CONTROLLER_REVIEW')))
old=s['nodes'][old_attempt['node_version']];n={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')};n.update(id='D407_PROGRAM_REMAINING_ADMINISTRATIVE_V045',status='OPEN',unresolved_joint='Complete same frozen programme comparison after IO publication fault; preserve qualified completed model once and fit only remaining cold learners.',premise=dict(id='SameProgrammeRemainingOnlyAfterLosslessIORepairAndExactRecovery',version_sha=pin(base+'d407_program_remaining_runner_v045.py','runner')['sha256']))
n['source_pins']=[pin(x['path'],'EXACT_REMAINING_PROGRAMME_CLOSURE') for x in c['source_pins']];n['required_inputs']=[pin(cp,'EXACT_REMAINING_ONLY_CARD'),pin(op,'EXPLICIT_ADMINISTRATIVE_OPPORTUNITY'),pin(base+'d407_remaining_closure_v045.json','FRESH_CALLER_AND_RECOVERY_CLOSURE'),pin(base+'d407_remaining_review_v045.json','INDEPENDENT_SOURCE_REVIEW')];n['owner'].update(id=c['owner'],write_scope=[str(ROOT/c['output'])]);n['budget']['fit_calls']=23
job=dict(card_sha=pin(cp,'card')['sha256'],source_sha=E.digest(sorted(x['sha256'] for x in n['source_pins'])),input_sha=E.digest(c['folds']),config_sha=E.digest(dict(arms=c['arms'],administrative=c['administrative_continuation'])),protocol_id='D407_SAME_PROGRAMME_REMAINING_ONLY_V045')
with g.writer(c['owner'],6):
 s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.REMAINING_ONLY_NODE',expected_revision=s['revision'])
 a=g.begin(n['id'],job,event_id='V045.REMAINING_ONLY_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
assert a['dispatch_allowed'];write(base+'d407_remaining_admission_v045.json',a);print(json.dumps(dict(admitted=True,attempt=a['attempt']['id'],card_sha=job['card_sha'])))
