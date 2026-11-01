"""Fresh exact source/lease admission for independent kernel response checker."""
import copy,json,pathlib,sys,time,uuid,subprocess
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf8'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
base='work/research_hub_20261016/';model=base+'d407_kernel_response_v045.py';checker=base+'d407_kernel_response_check_v045.py';meta=read(base+'d407_kernel_response_check_v045.json');pins=meta['source_pins']
assert Q.host_available_bytes()>=2*Q.GIB+512*1024**2,'NO_ADMISSION_WAIT_OS_HEADROOM'
assert pins[model]=='e61eb576bf5d71584549ed56283440975d2fd042e80ba1cd0cef0fc317766e89' and pins[checker]=='250e68e554f4dcc827969f6a2f686820323ff786e6f1f0ed6ebd831d27841d26'
for f,h in pins.items():assert pin(f,'source')['sha256']==h,f
old=read('protocols/d407_distribution_minimum_v045.json');lease=dict(owner=old['owner'],epoch=6,execution_identity=old['execution_identity'],source_pins=[dict(path='tools/research_hub_20261016/scientific_loop_graph.py',sha256=pin('tools/research_hub_20261016/scientific_loop_graph.py','canonical')['sha256'])]);identity(lease)
out='work/d407_kernel_response_constructed_v045/check_'+uuid.uuid4().hex[:12]
assert subprocess.run(['git','check-ignore','--no-index','-q','--',out+'/private_state.npz'],cwd=ROOT).returncode==0
cp=base+'d407_kernel_response_check_contract_v045.json';contract=dict(identity=lease,sources=pins,scope='INVENTED_ONLY_KERNEL_MASKED_MULTIGENE_PROX_PUBLIC_G_SAVEQUERY',caps=dict(seconds=180,private_bytes=3*Q.GIB,OS_available_bytes=2*Q.GIB),output=out,real_data_reads=False,public_fit_scope=meta['limitations']);write(cp,contract)
g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();parent=s['nodes'][s['current']['D407_DISTRIBUTION_RESPONSE_CPU_EQUIV_CHECK04_V045']];n={k:copy.deepcopy(v) for k,v in parent.items() if k not in ('version','semantic_key','premise_key')}
n.update(id='D407_KERNEL_RESPONSE_INDEPENDENT_SOURCE_CHECK_V045',status='OPEN',unresolved_joint='New full-kernel masked multigene nuclear operation must satisfy independent numerical/kernel/subgradient/transaction/publicsavedquery tests.',premise=dict(id='FullKernelMultigeneResponseAfterTenNegatives',version_sha=pins[model]),source_pins=[pin(f,'EXACT_KERNEL_CHECK_CLOSURE') for f in pins]+[pin(base+'d407_execution_identity_v045.py','FRESH_ACTUAL_OWNER_LEASE'),pin('tools/research_hub_20261016/scientific_loop_graph.py','CANONICAL_GRAPH')],required_inputs=[pin(cp,'FROZEN_INVENTED_CHECK_CONTRACT'),pin(base+'d407_kernel_response_check_v045.json','ACTUAL_INDEPENDENT_STATIC_REVIEW')],output_contract=dict(kind='SOURCE_TEST',scope='KERNEL_RESPONSE_INVENTED_MATH_AND_PUBLIC_INTERFACE'))
n['semantic'].update(learning_operation='FullRKHSNativeMaskedNuclearProximalResponse',predictive_operation='HOnlySourceKernelSignedMultigeneOperator');n['owner'].update(id=lease['owner'],write_scope=[str(ROOT/out)]);n['budget'].update(seconds=180,fit_calls=16);n['permitted_information']=dict(numeric_cases=[],query_inputs=['INVENTED_H_COUNTS_MASKS']);n['invented_effect_scope']='Numeric fit effect engine class; scientific_real_data_fits=0'
job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=pins[model],input_sha=E.digest(dict(invented=True,seed=405)),config_sha=E.digest(contract['caps']),protocol_id='D407_INVENTED_KERNEL_RESPONSE_CHECK_V045')
with g.writer(lease['owner'],6):
 s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.KERNEL_RESPONSE_CHECK_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.KERNEL_RESPONSE_CHECK_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
assert a['dispatch_allowed'];write(base+'d407_kernel_response_check_admission_v045.json',a)
monitor=ROOT/'work/d407_kernel_response_check_supervision_v045';monitor.mkdir()
code='from pathlib import Path;from work.research_hub_20261016.d407_execution_identity_v045 import identity;from work.research_hub_20261016.d407_kernel_response_check_v045 import perform;identity('+repr(lease)+');r=perform(Path('+repr(str(ROOT/out))+'),'+repr(pins)+');print(r);raise SystemExit(0 if r["status"]=="PASS" else 2)'
v=Q.supervise([sys.executable,'-B','-c',code],monitor,time.monotonic()+180,3*Q.GIB,2*Q.GIB);write(base+'d407_kernel_response_check_supervision_v045.json',dict(output=out,supervision=v));print(json.dumps(dict(output=out,supervision=v)))
