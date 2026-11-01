"""Independent rank-selector check: fresh lease, exact pins, invented inputs only."""
import copy,json,pathlib,sys,time,uuid,subprocess
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf8'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
base='work/research_hub_20261016/';model=base+'d407_rank_response_v045.py';checker=base+'d407_rank_response_check_v045.py';meta=read(base+'d407_rank_response_check_v045.json');pins=meta['source_pins'];assert Q.host_available_bytes()>=2*Q.GIB+512*1024**2,'WAIT_OS_HEADROOM_NO_ADMISSION'
assert pins[model]=='4898cddc5e9bcdafc8f3370f25f042dabca536fc2d6a14d7e1f7ceff677baa63' and pins[checker]=='f04ef36ab7b9f4b8970b1115a6c20fc9d41ff3d57ec258df8fea70f664d8632d'
for f,h in pins.items():assert pin(f,'source')['sha256']==h,f
old=read('protocols/d407_distribution_minimum_v045.json');lease=dict(owner=old['owner'],epoch=6,execution_identity=old['execution_identity'],source_pins=[dict(path='tools/research_hub_20261016/scientific_loop_graph.py',sha256=pin('tools/research_hub_20261016/scientific_loop_graph.py','graph')['sha256'])]);identity(lease)
out='work/d407_rank_response_constructed_v045/check_'+uuid.uuid4().hex[:12];assert subprocess.run(['git','check-ignore','--no-index','-q','--',out+'/private.npz'],cwd=ROOT).returncode==0
cp=base+'d407_rank_response_check_contract_v045.json';contract=dict(identity=lease,sources=pins,scope='INVENTED_ONLY_CLOSED_RRR_SELECTOR_AND_BUNDLE_INTERFACES',caps=dict(seconds=180,private_bytes=3*Q.GIB,OS_available_bytes=2*Q.GIB),output=out,real_data_reads=False,geometry_scope='Analytic geometry mocks for fullnested pipeline; exact Gaussian tiny kernel oracle separately; NOT fullactualHresource proof');write(cp,contract)
g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();p=s['nodes'][s['current']['D407_DISTRIBUTION_RESPONSE_CPU_EQUIV_CHECK04_V045']];n={k:copy.deepcopy(v) for k,v in p.items() if k not in ('version','semantic_key','premise_key')}
n.update(id='D407_RANK_RESPONSE_INDEPENDENT_CHECK_V045',status='OPEN',unresolved_joint='Closed mask-group RRR/source-only selection/globalfactor qualification/G0 shared publication must match independent oracles.',premise=dict(id='CalibratedClosedRankResponseAfterTenNegatives',version_sha=pins[model]),source_pins=[pin(f,'EXACT_RANK_CHECK_CLOSURE') for f in pins]+[pin(base+'d407_execution_identity_v045.py','FRESH_LEASE'),pin('tools/research_hub_20261016/scientific_loop_graph.py','CANONICAL_ENGINE')],required_inputs=[pin(cp,'EXACT_INVENTED_CHECK_CONTRACT'),pin(base+'d407_rank_response_check_v045.json','INDEPENDENT_STATIC_REVIEW')],output_contract=dict(kind='SOURCE_TEST',scope='RANK_RESPONSE_INVENTED_MATH_SELECTOR_BUNDLE'),controls=['AUGMENTED_LS_AND_RANK_ORACLE','JOINT_FACTOR_PROBES','NATIVE_ALLENTRY_DENOMINATORS','EXPLICIT_G0_STRONG_REFERENCE','FOLD_LOCAL_SELECTION','OUTER_FAILURE_PUBLICATION'])
n['semantic'].update(learning_operation='MaskedGroupedClosedRRRWithFullyFoldLocalSourceSelection',predictive_operation='HOnlyFullKernelSignedRankResponseAndFixedRidgeReference');n['owner'].update(id=lease['owner'],write_scope=[str(ROOT/out)]);n['budget'].update(seconds=180,fit_calls=16);n['permitted_information']=dict(numeric_cases=[],query_inputs=['INVENTED_H_COUNTS_MASKS']);n['invented_effect_scope']='Engine numericfit class; scientific_real_data_fits=0'
job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=pins[model],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']),protocol_id='D407_INVENTED_CLOSED_RANK_RESPONSE_CHECK_V045')
with g.writer(lease['owner'],6):
 s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.RANK_RESPONSE_CHECK_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.RANK_RESPONSE_CHECK_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
assert a['dispatch_allowed'];write(base+'d407_rank_response_check_admission_v045.json',a)
monitor=ROOT/'work/d407_rank_response_check_supervision_v045';monitor.mkdir()
code='from pathlib import Path;from work.research_hub_20261016.d407_execution_identity_v045 import identity;from work.research_hub_20261016.d407_rank_response_check_v045 import perform;identity('+repr(lease)+');r=perform(Path('+repr(str(ROOT/out))+'),'+repr(pins)+');print(r);raise SystemExit(0 if r["status"]=="PASS" else 2)'
v=Q.supervise([sys.executable,'-B','-c',code],monitor,time.monotonic()+180,3*Q.GIB,2*Q.GIB);write(base+'d407_rank_response_check_supervision_v045.json',dict(output=out,supervision=v));print(json.dumps(dict(output=out,supervision=v)))
