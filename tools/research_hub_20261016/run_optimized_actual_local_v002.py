"""ONE prospective adaptive HER2ST four-arm native-count study, local only."""
from pathlib import Path
import argparse,datetime,json,os,sys,threading,time,traceback

R=Path('C:/Users/fsy/Desktop/VirtualST_Methods');sys.path.insert(0,str(R/'src'))
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text(encoding='utf-8'));out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
started=time.monotonic();deadline=started+plan['total_seconds'];stop=threading.Event();phase='runtime';monitor=None
def emit(phase,**fields):
 payload=dict(phase=phase,elapsed_seconds=time.monotonic()-started);payload.update(fields)
 print(json.dumps(payload),flush=True)
def write(name,value):
 with (out/name).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2);stream.write('\n')
try:
 import torch,psutil
 from virtualst.native_response_optimized_v001.contracts import FitConfig,Limits,Ledger,file_record
 from virtualst.native_response_optimized_v001.adapters import hcase_her2st,ingest_her2st,retained_kaiko_factory
 from virtualst.native_response_optimized_v001.source import SourceSession
 from virtualst.native_response_optimized_v001.study import StudyPlan,run_study,score_saved,_record_study_failure
 from virtualst.native_response_optimized_v001.persistence import current_source_pins
 from virtualst.he_st_tokens_v001.loader import base_reference
 if current_source_pins()!=plan['source_pins']:raise ValueError('Prospective actual source changed')
 for pin in plan['execution_scripts']:
  if file_record(R/pin['path'])['sha256']!=pin['sha256']:raise ValueError('Actual execution program changed after freeze')
 inputs_path=R/plan['input_manifest']['path']
 if file_record(inputs_path)['sha256']!=plan['input_manifest']['sha256']:raise ValueError('Actual original-input manifest changed')
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if not torch.cuda.is_available():raise RuntimeError('Prespecified CUDA backend unavailable; no fallback')
 device=torch.device(plan['device']);torch.cuda.init();torch.cuda.set_device(device);torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
 ledger=Ledger();ledger.event('ACTUAL_TASK_ENTRY',started_monotonic=started)
 limits=Limits(**plan['limits']);config=FitConfig(**plan['model_config']);proc=psutil.Process()
 peaks=dict(sampled_RSS=0,allocated=0,reserved=0,samples=0)
 def observe():
  while not stop.wait(.2):
   try:
    peaks['sampled_RSS']=max(peaks['sampled_RSS'],proc.memory_info().rss)
    peaks['allocated']=max(peaks['allocated'],torch.cuda.max_memory_allocated(device));peaks['reserved']=max(peaks['reserved'],torch.cuda.max_memory_reserved(device));peaks['samples']+=1
   except Exception:pass
 def heartbeat():
  while not stop.wait(30):
   try:
    counts=dict(ledger.counts);last=dict(ledger.events[-1]) if ledger.events else {}
    status=dict(phase=phase,elapsed_seconds=time.monotonic()-started,counts=counts,last_event=last,peaks=dict(peaks))
    temp=out/'progress.pending.json';target=out/'progress.json'
    assert temp.resolve().parent==out.resolve() and target.resolve().parent==out.resolve()
    temp.write_text(json.dumps(status,indent=2),encoding='utf-8');temp.replace(target)
    emit('HEARTBEAT',stage=phase,fit_entries=counts.get('fit_entries',0),returned=counts.get('fit_predictors_returned',0),commits=counts.get('optimizer_commits',0),prefix_views=counts.get('prefix_view_forwards',0),RSS_peak=peaks['sampled_RSS'])
   except Exception:emit('HEARTBEAT_PARTIAL',stage=phase,opaque_progress='UNKNOWN')
 threading.Thread(target=observe,daemon=True).start();threading.Thread(target=heartbeat,daemon=True).start()
 def guard():
  if time.monotonic()>=deadline:raise TimeoutError('Prospective end-to-end actual deadline')
  if torch.cuda.max_memory_allocated(device)>plan['max_gpu_allocated_bytes']:raise MemoryError('Prospective CUDA allocator cap')
  if proc.memory_info().rss>plan['max_process_RSS_bytes']:raise MemoryError('Prospective process RSS cap')
 inputs=json.loads(inputs_path.read_text(encoding='utf-8'));specs={}
 for row in inputs['cases']:
  spec={key:row[key] for key in ('case_id','patient_id','reported_patient_id','source_id','alias_ids')}
  for kind,record in row['files'].items():spec[kind]=dict(record,path=str(R/record['path']))
  specs[row['case_id']]=spec
 phase='H_only_original_intake';cases={}
 for cid in plan['B_case_ids']+plan['C_case_ids']+plan['held_case_ids']:
  guard();cases[cid]=hcase_her2st(specs[cid],limits=limits,ledger=ledger,deadline=deadline)
  if cases[cid].n_supports!=plan['original_support_counts'][cid]:raise ValueError('Complete original H roster changed')
  emit('H_CASE_ADMITTED',case_id=cid,supports=cases[cid].n_supports)
 phase='B_C_original_assay_conversion';assays={}
 for cid in plan['B_case_ids']+plan['C_case_ids']:
  guard();h,assay=ingest_her2st(specs[cid],out/'original_assays'/cid,limits=limits,ledger=ledger,deadline=deadline)
  if h.identity!=cases[cid].identity:raise ValueError('Fitting original H/assay identity join changed')
  assays[cid]=assay;emit('FITTING_ASSAY_CONVERTED',case_id=cid,supports=len(assay.support_ids),original_genes=len(assay.gene_ids))
 session=SourceSession(cases,assays,limits=limits,ledger=ledger)
 session.check_roles(tuple(plan['B_case_ids']),tuple(plan['C_case_ids']),tuple(plan['held_case_ids']))
 factory0=retained_kaiko_factory(R,device='cpu',ledger=ledger)
 def factory():
  guard();emit('STRICT_FACTORY_ENTRY');result=factory0();guard();emit('STRICT_FACTORY_RETURN');return result
 truth_calls={cid:0 for cid in plan['held_case_ids']}
 def truth_reader(cid):
  guard()
  if not (out/'study'/'prediction_seal.json').exists() or truth_calls[cid]:raise ValueError('Held original truth must follow complete all-arm seal and open once')
  truth_calls[cid]+=1;emit('ONCE_HELD_TRUTH_ENTRY',case_id=cid)
  h,truth=ingest_her2st(specs[cid],out/'original_held_truth'/cid,limits=limits,ledger=ledger,deadline=deadline)
  if h.identity!=cases[cid].identity:raise ValueError('Held original H/truth support identity changed')
  guard();return truth
 phase='four_independent_finite_learners';guard()
 study_plan=StudyPlan(plan['study_id'],tuple(plan['B_case_ids']),tuple(plan['C_case_ids']),tuple(plan['held_case_ids']),purpose='adaptive_minimum_real',
  useful_minimum_percent=plan['primary']['useful_minimum_percent'],target_percent=plan['primary']['target_percent'])
 result=run_study(study_plan,session,factory=factory,base_reference=base_reference(),device=plan['device'],config=config,limits=limits,
  output_directory=out/'study',total_seconds=max(.001,deadline-time.monotonic()),truth_reader=truth_reader)
 guard();phase='independent_saved_only_rescore';rescored=score_saved(out/'study')
 if rescored!=result['score']:raise ValueError('Saved-only actual arithmetic mismatch')
 if any(n!=1 for n in truth_calls.values()):raise ValueError('Incomplete once-only held truth roster')
 phase='terminal';guard();stop.set()
 report=dict(complete=True,study_id=plan['study_id'],source_pins=current_source_pins(),input_manifest=plan['input_manifest'],
  execution_scripts=plan['execution_scripts'],original_H_identities={cid:c.identity for cid,c in cases.items()},truth_read_calls=truth_calls,
  source_commit=plan['source_commit'],elapsed_seconds=time.monotonic()-started,peaks=peaks,actual_cuda_peak_allocated=torch.cuda.max_memory_allocated(device),
  actual_cuda_peak_reserved=torch.cuda.max_memory_reserved(device),score=rescored,resources=ledger.snapshot(),
  source_intake_at_study_entry=result['source_intake_at_entry'],scientific_scope='ONE adaptive development comparison on all8registered HER2ST original native-support rosters; not independent confirmation',
  enforcement='External sampled process RSS/wall; CUDA peak checked at every factory/truth boundary and terminal. Cooperative opaque calls cannot be preempted by child checks.')
 write('actual_result.json',report);emit('ACTUAL_COMPLETE',primary_mean_patient_relative_percent=rescored['primary_mean_patient_relative_percent'],elapsed_seconds=report['elapsed_seconds'])
except BaseException as error:
 stop.set();failure=dict(complete=False,phase=phase,error=dict(type=type(error).__name__,message=str(error)),elapsed_seconds=time.monotonic()-started,
  resources=ledger.snapshot() if 'ledger' in locals() else 'UNKNOWN',peaks=peaks if 'peaks' in locals() else 'UNKNOWN')
 try:
  if (out/'study').exists():_record_study_failure(out/'study',failure,error)
 except BaseException as marker_error:error.add_note('Outer study marker error: '+repr(marker_error))
 write('FAILED.json',failure);emit('ACTUAL_FAILED',stage=phase,error_type=type(error).__name__,message=str(error));traceback.print_exc();raise
