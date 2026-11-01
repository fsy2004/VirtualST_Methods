"""One retained-H/invented-count four-mode worker closure; no RNA or scoring."""
import copy,json,pathlib,sys,time,hashlib
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2,allow_nan=False);h.write('\n')
base='work/research_hub_20261016/';runner=base+'d407_distribution_minimum_runner_v045.py';model=base+'d407_distribution_response_v045.py';owner='01a19538-993b-7fd1-9b08-16114103927c'
def prepare():
 assert Q.host_available_bytes()>=2*Q.GIB+512*1024**2,'WAIT_OS_RESERVE_PLUS_RESOURCE_HEADROOM'
 review=read(base+'d407_distribution_runner_review_v045_cpu.json');assert review['status']=='PASS'
 assert pin(runner,'runner')['sha256']==review['runner_sha256']
 old=read('protocols/d407_program_remaining_minimum_v045.json');source={x['path']:pin(x['path'],'RESOURCE_CLOSURE_EXACT_IMPORT') for x in old['source_pins']}
 for f in (runner,model,base+'d407_encoded_Hfield_v045.py',base+'d407_whole_alternative_v045.md',base+'d407_distribution_resource_v045_cpu02.py'):source[f]=pin(f,'EXACT_NEW_OPERATION_AND_RESOURCE_DRIVER')
 card=dict(owner=owner,epoch=6,execution_identity=old['execution_identity'],source_pins=[dict(path=k,sha256=v['sha256'],bytes=v['bytes']) for k,v in source.items()]);identity(card)
 bounds=[dict(path=k,max=v) for k,v in dict(maximum_positive_relative_J_drop=1e-4,maximum_relative_normal_residual=1e-10,accepted_steps=100,numerical_trials=12,seconds=240.,peak_private_bytes=3*Q.GIB).items()]+[dict(path='minimum_OS_available_bytes',min=2*Q.GIB)]
 modes=[('C','paired_fe','candidate'),('G','paired_pooled','reference'),('P','gpoly_fe','reference'),('C0','additive_fe','removal')]
 arms=[dict(id=k,role=role,module='work.research_hub_20261016.d407_distribution_response_v045',config=dict(mode=m,seed=405,solver_seconds=240.,probe_reserve_seconds=30.,max_steps=100),accepted_statuses=['QUALIFIED'],diagnostic_bounds=bounds) for k,m,role in modes]
 cp=base+'d407_distribution_resource_contract_v045_cpu02.json';contract=dict(identity=card,ids=old['ids'],panel=old['panel'],bank=old['precomputed_H_bank'],arms=arms,scope='RETAINED_H_ONLY_PLUS_NEW_INVENTED_COUNTS_NO_ORIGINAL_RNA',outer_case='A1',train=['B1','D1'],output='work/d407_distribution_resource_v045/run02_cpu',fit_seconds=300,query_seconds=30,total_seconds=1320,model=pin(model,'INDEPENDENTLY_CHECKED_SOURCE'),runner=pin(runner,'INDEPENDENTLY_REVIEWED_WORKER'),proof=pin('work/d407_distribution_constructed_v045/check_678d4d445824/receipt.json','ACTUAL_INVENTED_CHECK_PASS'),real_RNA_read=False,scientific_scoring=False);write(cp,contract)
 g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();n={k:copy.deepcopy(v) for k,v in s['nodes'][s['current']['D407_DISTRIBUTION_RESPONSE_STREAMED_CHECK02_V045']].items() if k not in ('version','semantic_key','premise_key')}
 n.update(id='D407_DISTRIBUTION_CPU_FULL_H_INVENTED_RESOURCE02_V045',status='OPEN',unresolved_joint='Four actual public fit/save/query paths must finish at retained complete H without opening real RNA, preserving original qualification/resources.',premise=dict(id='ActualRetainedHFourModeProductionClosure',version_sha=pin(runner,'runner')['sha256']),source_pins=list(source.values()),required_inputs=[pin(cp,'EXACT_RESOURCE_SCOPE'),pin(base+'d407_distribution_runner_review_v045_cpu.json','ACTUAL_STATIC_RUNNER_REVIEW')],output_contract=dict(kind='SOURCE_TEST',scope='RETAINED_H_FOURMODE_INVENTED_FIT_SAVE_QUERY'),controls=['FOUR_NEW_ARMS_COLD','TYPED_SAVED_H_ONLY_QUERY','ORIGINAL_RESOURCE_AND_QUALIFICATION'])
 n['budget'].update(seconds=1320,fit_calls=4);n['owner']['write_scope']=[str(ROOT/contract['output'])];n['permitted_information']=dict(numeric_cases=[],query_inputs=['EXISTING_AUTHORIZED_H_ONLY','INVENTED_COUNTS_MASKS'])
 job=dict(card_sha=pin(cp,'contract')['sha256'],source_sha=pin(runner,'runner')['sha256'],input_sha=E.digest(dict(bank=contract['bank'],invented=True,seed=405)),config_sha=E.digest(arms),protocol_id='D407_RETAINED_H_INVENTED_FOURMODE_RESOURCE_V045_CPU02')
 with g.writer(owner,6):
  s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.DISTRIBUTION_CPU_FOURMODE_RESOURCE02_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.DISTRIBUTION_CPU_FOURMODE_RESOURCE02_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
 assert a['dispatch_allowed'];write(base+'d407_distribution_resource_admission_v045_cpu02.json',a)
 print(json.dumps(dict(admitted=True,card=cp,sha=job['card_sha'])))
def run():
 import numpy as np
 from work.research_hub_20261016 import d407_distribution_minimum_runner_v045 as W
 c=read(base+'d407_distribution_resource_contract_v045_cpu02.json');identity(c['identity']);W.R.check_sources(c['identity']['source_pins']);out=ROOT/c['output'];out.mkdir(parents=True,exist_ok=False);fold=out/'A1';fold.mkdir();start=time.monotonic();phases=[]
 try:
  bank=ROOT/c['bank']['path'];assert Q.sha(bank)==c['bank']['sha256'];b=read(c['bank']['path'])
  packet=dict(panel=np.array(c['panel']))
  for j,p in enumerate(c['train']):
   row=np.arange(36)[:,None];gene=np.arange(256)[None,:];y=((row*(gene%3+1)+gene+j*3)%13).astype(float);mask=np.ones((36,256),bool);mask[::7,0]=False
   packet.update({p+'_ids':np.array(c['ids'][p]),p+'_y':y,p+'_mask':mask})
  npz=out/'invented_source_packet.npz';rec=W.R.save_npz(npz,**packet);packetpin=dict(path=npz.relative_to(ROOT).as_posix(),sha256=rec['sha256']);del packet
  for arm in c['arms']:
   for phase in ('fit','query'):
    directory=fold/(arm['id']+'_'+phase);directory.mkdir();deadline=min(start+1320,time.monotonic()+(300 if phase=='fit' else 30));spec=dict(c['identity'],ids=c['ids'],panel=c['panel'],bank=str(bank),arm=arm,case='A1',phase=phase,parent_pid=__import__('os').getpid(),deadline=deadline,card_sha256=Q.sha(ROOT/(base+'d407_distribution_resource_contract_v045_cpu02.json')))
    if phase=='fit':spec.update(train=c['train'],packet=packetpin)
    else:
     fit=read((fold/(arm['id']+'_fit/fit_result.json')).relative_to(ROOT).as_posix());W.qualified_new(fit['report'],arm);spec.update(qualified_state=fit['qualified_state'],publication_receipt=fit['publication_receipt'])
    ticket=directory/'worker_spec.json';Q.atomic_json(ticket,spec);v=Q.supervise([sys.executable,'-B','-m',W.MODULE,'--worker',ticket.relative_to(ROOT).as_posix(),'--sha',Q.sha(ticket)],directory,deadline,3*Q.GIB,2*Q.GIB);phases.append(dict(arm=arm['id'],phase=phase,**v));assert v['status']=='CHILD_EXITED' and v['returncode']==0,(arm['id'],phase,v)
  result=dict(status='PASS',scope=c['scope'],phases=phases,real_RNA_read=False,scientific_scoring=False,seconds=time.monotonic()-start)
 except BaseException as e:result=dict(status='FAIL',error=repr(e),phases=phases,real_RNA_read=False,scientific_scoring=False,seconds=time.monotonic()-start)
 write(c['output']+'/receipt.json',result);print(json.dumps(result))
if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run()
