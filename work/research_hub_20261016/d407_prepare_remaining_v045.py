"""New administrative SAME-comparison remaining-only card; no numerical dispatch."""
import copy,json,sys,pathlib,hashlib,subprocess
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f):return dict(path=f,bytes=(ROOT/f).stat().st_size,sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest())
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2);h.write('\n')
base='work/research_hub_20261016/';oldpath='protocols/d407_native_program_minimum_v044d.json';c=copy.deepcopy(read(oldpath));c.update(owner='01a19538-993b-7fd1-9b08-16114103927c',epoch=6,execution_identity=pin('manifests/d407_worker_execution_identity_v045.json'),output=base+'d407_program_remaining_local_v045/run01')
modelbase=base+'d407_native_program_local_v044d/run01/A1/C_fit/'
c['completed_model_reuse']=dict(original_card=pin(oldpath),state_arrays=pin(modelbase+'state_arrays.npz'),state_meta=pin(modelbase+'state_meta.json'),qualification=pin('work/d407_program_saved_model_recovery_v044d/run03/receipt.json'),original_trace='MISSING_NOT_RECONSTRUCTED',original_worker_final_success=False,no_optimizer=True)
c['source_pins']=[pin(f) for f in sorted(set(x['path'] for x in c['source_pins'])|{base+'d407_program_remaining_runner_v045.py',base+'d407_execution_identity_v045.py',base+'d407_program_report_io_v044d.py'})]
c['administrative_continuation']=dict(original_failure='FAILED_EXECUTION_NO_SCORE_REPORT_2MIB',old_card_consumed=True,completed_A1_C_count=1,reused_without_updates=True,remaining_fit_wrappers=23,remaining_cold_learners=11,reference_mean_wrappers=12,total_queries=24,all_sealed_before_score=True,budgets_unchanged=True,scientific_contract_unchanged=True,missing_history='MISSING_NOT_RECONSTRUCTED',IO_check=pin('work/d407_program_report_io_independent_v044d/check_62c868da575f/receipt.json'))
from work.research_hub_20261016 import d407_program_remaining_runner_v045 as runner
runner.checked(c)
cp='protocols/d407_program_remaining_minimum_v045.json';write(cp,c)
code='import json;from pathlib import Path;from work.research_hub_20261016 import d407_program_remaining_runner_v045 as r;c=json.loads(Path('+repr(cp)+').read_text());r.checked(c);print(json.dumps(r.R.identity(c)))'
v=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr
write(base+'d407_remaining_closure_v045.json',dict(status='PASS',card=pin(cp),fresh_child_identity=json.loads(v.stdout),recovered_qualification_exact=True,original_arm_configs_and_folds_unchanged=True,real_fit_dispatched=False,review_pending=True))
print(json.dumps(pin(cp)))
