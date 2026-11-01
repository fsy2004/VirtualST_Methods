"""Fresh V045 admission and directly supervised invented-only source interface check."""
import copy,json,sys,time,pathlib,uuid
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 if (ROOT/f).exists():assert read(f)==v;return
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
assert Q.host_available_bytes()>=2*Q.GIB+512*1024**2,'WAIT_OS_RESERVE_PLUS_PLANNED_CHECK_HEADROOM_NO_ADMISSION'
base='work/research_hub_20261016/';model=base+'d407_distribution_response_v045.py';checker=base+'d407_distribution_response_check_v045.py';math=base+'d407_whole_alternative_v045.md';owner='01a19538-993b-7fd1-9b08-16114103927c'
assert pin(model,'model')['sha256']=='da7265dfca15bcc1047d7b900f96d7a34342dd64288473f7a6c0bee0f8ecd24b'
assert pin(checker,'checker')['sha256']=='5a8d87f4b033f408d849310d751f5b760209a9895ca6091b9088c949d4001375'
assert pin(math,'math')['sha256']=='efc3a95a8649f0dbd1e089af4f05a00e551adb38999bbb015aa48f317e7cbac1'
old=read('protocols/d407_program_remaining_minimum_v045.json');sources={r['path']:dict(pin(r['path'],'EXACT_INVENTED_CHECK_IMPORT_CLOSURE')) for r in old['source_pins']}
for f in (model,checker,base+'d407_encoded_Hfield_v045.py',base+'d407_distribution_dependency_equivalence_v045.py',base+'d407_distribution_minimum_runner_v045.py',base+'d407_distribution_minimum_runner_v045_executed01.py',base+'d407_execution_identity_v045.py','tools/research_hub_20261016/scientific_loop_graph.py'):sources[f]=pin(f,'FROZEN_DISTRIBUTION_CHECK_CLOSURE')
card=dict(owner=owner,epoch=6,execution_identity=old['execution_identity'],source_pins=[dict(path=f,sha256=v['sha256'],bytes=v['bytes']) for f,v in sources.items()]);identity(card)
cp=base+'d407_distribution_check_contract_v045_cpu04.json';contract=dict(identity=card,model=pin(model,'FROZEN_SOURCE'),checker=pin(checker,'FROZEN_INDEPENDENT_CHECK'),mathematics=pin(math,'FROZEN_MATH'),scope='INVENTED_H_COUNTS_MASKS_ONLY_NO_REAL_ARRAY_OR_UTILITY',caps=dict(seconds=180,private_bytes=3*Q.GIB,OS_available_bytes=2*Q.GIB),public_fit_scope='paired_fe full256 only; othercontrols independent algebra/features not allmodepublicfits',source_status='SAME_MATH_DA726_CPU_HELPER_LAZY_IMPORT_EQUIVALENCE_AFTER_RETAINED_H_RESOURCE_STOP; old243f/oracle/AST_pinned',prior_resource_terminal=pin(base+'d407_distribution_cpu03_resource_terminal.json','RETAINED_ACTUAL_IMMEDIATE_CPU03_RESOURCE_NONADMISSION'));write(cp,contract)
g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();oldnode=s['nodes'][s['current']['D407_PROGRAM_REPORT_IO_INDEPENDENT_V045']];n={k:copy.deepcopy(v) for k,v in oldnode.items() if k not in ('version','semantic_key','premise_key')}
n.update(id='D407_DISTRIBUTION_RESPONSE_CPU_EQUIV_CHECK04_V045',status='OPEN',unresolved_joint='Actual new complete native fixed-effects tissue-distribution estimator must match independent mask/dual/gradient oracle and public saved-newH/failure interfaces.',premise=dict(id='CompletePairedMeasureFixedEffectsNativeResponseAfterNineNegatives',version_sha=pin(model,'source')['sha256']),source_pins=list(sources.values()),required_inputs=[pin(cp,'EXACT_INVENTED_SOURCE_CHECK_CONTRACT'),pin(math,'DEFINITIVE_MATHEMATICAL_OPERATION'),pin(base+'d407_distribution_response_check_v045.json','INDEPENDENT_STATIC_SOURCE_REVIEW')],output_contract=dict(kind='SOURCE_TEST',scope='DISTRIBUTION_CPU_EQUIVALENT_INVENTED_INTERFACE'),controls=['INDEPENDENT_NUISANCE_AUGMENTED_LS','MASK_ENTRYWEIGHTS','FULL_J_GRADIENT_12PROBES','Gpoly_CONTAINMENT','SAVE_NEW_H_NO_RNA','EXCLUSIVE_PARTIAL_PUBLICATION'])
n['action']='REAL_FIT';n['invented_effect_scope']='ENGINE_FIT_EFFECT_CLASS_ONLY_INVENTED_SOURCE_TEST; scientific_real_data_fits=0';n['budget'].update(seconds=180,fit_calls=16);n['owner']['write_scope']=[str(ROOT/'work/d407_distribution_constructed_v045')];n['semantic'].update(learning_operation='MaskedNativeFixedEffectsExactDualSPD',predictive_operation='PairedRoleMeasureNonlinearResponseNativeAnchor');n['permitted_information']=dict(numeric_cases=[],query_inputs=['INVENTED_H_COUNTS_MASKS'])
job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=pin(model,'model')['sha256'],input_sha=E.digest(dict(invented=True,seed=405,publicgenes=256)),config_sha=E.digest(contract['caps']),protocol_id='D407_INVENTED_DISTRIBUTION_SOURCECHECK_V045_CPU_EQUIV04')
with g.writer(owner,6):
 s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.DISTRIBUTION_CPU_EQUIV_CHECK04_NUMERIC_EFFECT_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.DISTRIBUTION_CPU_EQUIV_CHECK04_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
assert a['dispatch_allowed'];write(base+'d407_distribution_check_admission_v045_cpu04.json',a)
out='work/d407_distribution_constructed_v045/check_'+uuid.uuid4().hex[:12];monitor=ROOT/'work/d407_distribution_check_supervision_v045_cpu04';monitor.mkdir()
code='from pathlib import Path;from work.research_hub_20261016.d407_execution_identity_v045 import identity;from work.research_hub_20261016.d407_distribution_response_check_v045 import perform;identity('+repr(card)+');r=perform(Path('+repr(str(ROOT/out))+'));print(r);raise SystemExit(0 if r["status"]=="PASS" else 2)'
v=Q.supervise([sys.executable,'-B','-c',code],monitor,time.monotonic()+180,3*Q.GIB,2*Q.GIB);write(base+'d407_distribution_check_supervision_v045_cpu04.json',dict(output=out,supervision=v));print(json.dumps(dict(output=out,supervision=v)))
