"""Fresh V045 identity/admission for frozen independent synthetic report checker."""
import copy,json,sys,time,pathlib,hashlib
sys.dont_write_bytecode=True
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f,scope='FROZEN_IO_SYNTHETIC_CHECK'):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 if (ROOT/f).exists():assert read(f)==v;return
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
owner='01a19538-993b-7fd1-9b08-16114103927c';base='work/research_hub_20261016/'
checker=base+'d407_program_report_io_independent_v044d.py';helper=base+'d407_program_report_io_v044d.py'
assert pin(checker)['sha256']=='ac91c4edde079826be63b847b6b79790630600745d390596fdcf8675cce65683'
assert pin(helper)['sha256']=='b0a09f8e479ce682efff79c0e42fa4226bb3e8c660f5b27f814d1a6c1cc2a91f'
card=dict(owner=owner,epoch=6,execution_identity=dict(path='manifests/d407_worker_execution_identity_v045.json',sha256=pin('manifests/d407_worker_execution_identity_v045.json')['sha256']),source_pins=[dict(path='tools/research_hub_20261016/scientific_loop_graph.py',sha256=pin('tools/research_hub_20261016/scientific_loop_graph.py')['sha256'])])
assert identity(card)['epoch']==6
contract=dict(card=card,checker=pin(checker),helper=pin(helper),scope='SYNTHETIC_JSON_ONLY_NO_MODEL_H_RNA_OPTIMIZER',seconds=180,private=3*1024**3,OS=2*1024**3)
cp=base+'d407_program_report_io_independent_contract_v045.json';write(cp,contract)
g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();old=s['nodes'][s['current']['D407_NATIVE_PROGRAM_EQUIVALENT_FAST_CHECK_V044D']];n={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')}
n.update(id='D407_PROGRAM_REPORT_IO_INDEPENDENT_V045',status='OPEN',unresolved_joint='Lossless private archive plus unchanged bounded metadata retains exact original qualification values.',premise=dict(id='FrozenIOIndependentSynthetic2181Check',version_sha=pin(checker)['sha256']),source_pins=[pin(checker),pin(helper),pin(base+'d407_execution_identity_v045.py'),pin('tools/research_hub_20261016/scientific_loop_graph.py')],required_inputs=[pin(cp)],output_contract=dict(kind='SOURCE_TEST',scope='SYNTHETIC_REPORT_IO_LOSSLESS_QUALIFICATION_EXACT'),controls=['UNCHANGED_2MIB_WRITER','EXACT_QUALIFICATION_VALUES','CORRUPTION_AND_CAP_REJECTION'])
n['owner']=dict(id=owner,role='implementation',model='gpt-6.1-sol',effort='high',write_scope=[str(ROOT/'work/d407_program_report_io_independent_v044d')]);n['semantic']['learning_operation']='SyntheticJSONArchiveSerialization';n['semantic']['predictive_operation']='NO_PREDICTION';n['permitted_information']=dict(numeric_cases=[],query_inputs=['SYNTHETIC_JSON'])
job=dict(card_sha=pin(cp)['sha256'],source_sha=pin(checker)['sha256'],input_sha=E.digest(dict(synthetic2181=True)),config_sha=E.digest(dict(seconds=180,private=3*1024**3,OS=2*1024**3)))
with g.writer(owner,6):
 s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.IO_INDEPENDENT_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.IO_INDEPENDENT_BEGIN',expected_revision=s['revision'])
assert a['dispatch_allowed'];write(base+'d407_program_report_io_independent_admission_v045.json',a)
# Fresh child repeats the current actual-ID certificate before checker main.
code='import json;from work.research_hub_20261016.d407_execution_identity_v045 import identity;from work.research_hub_20261016.d407_program_report_io_independent_v044d import main;identity('+repr(card)+');raise SystemExit(main())'
out=ROOT/'work/d407_io_supervision_v045';out.mkdir();v=Q.supervise([sys.executable,'-B','-c',code],out,time.monotonic()+180,3*Q.GIB,2*Q.GIB)
write(base+'d407_io_supervision_v045.json',v)
print(json.dumps(v))
