"""Author remaining-only administrative continuation; never edits frozen sources."""
from pathlib import Path
p=Path(__file__).resolve().parents[2];base=p/'work/research_hub_20261016'
s=(base/'d407_program_minimum_runner_v044d.py').read_text()
s=s.replace('First prospective programme native-count minimum; no mode rescue or replay.','Remaining-only SAME programme comparison; exact A1/C reuse without optimization.')
s=s.replace('R=C.R;Q=C.Q;D=C.D;CASES=C.CASES','R=C.R;Q=C.Q;D=C.D;CASES=C.CASES\nfrom work.research_hub_20261016.d407_execution_identity_v045 import identity\nfrom work.research_hub_20261016 import d407_program_report_io_v044d as IO\nR.identity=identity')
s=s.replace("def checked(c):\n    R.identity(c)","def checked(c):\n    validate_reuse(c)\n    R.identity(c)")
insert='''
def validate_reuse(c):
    r=c['completed_model_reuse'];old=R.read_json(R.pin(r['original_card']));receipt=R.read_json(R.pin(r['qualification']))
    R.require(old['output']=='work/research_hub_20261016/d407_native_program_local_v044d/run01' and old['seed']==c['seed'] and old['panel']==c['panel'] and old['ids']==c['ids'] and old['folds']==c['folds'] and old['arms']==c['arms'],'same frozen scientific comparison')
    R.require(receipt['status']=='PASS' and receipt['worker']['no_optimizer_called'] and receipt['worker']['no_probe_adopted'] and receipt['worker']['raw_theta_exactly_preserved'] and receipt['worker']['decoded_model_parameters_bitwise_equal'] and all(receipt['worker']['source_preprocessing_bitwise_equal'].values()),'exact read-only recovered qualification')
    w=receipt['worker'];R.require(w['model_arrays']=={k:r['state_arrays'][k] for k in ('path','sha256')} and w['model_meta']=={k:r['state_meta'][k] for k in ('path','sha256')},'recovered seals')
    R.pin(r['state_arrays']);R.pin(r['state_meta']);R.require(w['recovered_report']['original_optimizer_trace_available'] is False and w['recovered_report']['original_worker_success'] is False,'missing history explicit')
    R.qualified(w['recovered_report'],next(a for a in c['arms'] if a['id']=='C'))
    return w['recovered_report']

'''
s=s.replace('def reference_scene(fields,config):',insert+'def reference_scene(fields,config):')
s=s.replace("        R.finite_json(report)\n", "        R.finite_json(report)\n        report=IO.persist_report(report,directory/'full_fit_report.json.gz',private_root=directory,required_paths=[b['path'] for b in s['arm']['diagnostic_bounds']],provenance=dict(kind='NEW_REMAINING_COLD_WRAPPER',case=case,arm=s['arm']['id'],original_failure_disclosed=True)) if report['status']=='QUALIFIED' else IO.persist_report(report,directory/'full_fit_report.json.gz',private_root=directory,provenance=dict(kind='FAILED_REMAINING_WRAPPER'))\n")
needle="                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();"
replacement="""                    if case=='A1' and arm['id']=='C' and phase=='fit':
                        recovered=validate_reuse(c);pd=fd/'C_fit';pd.mkdir()
                        Q.atomic_json(pd/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=recovered,reuse=c['completed_model_reuse'],original_trace='MISSING_NOT_RECONSTRUCTED',optimizer_called=False))
                        phases.append(dict(case=case,arm='C',phase='REUSE_COMPLETED_MODEL',optimizer_calls=0));continue
                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();"""
assert needle in s;s=s.replace(needle,replacement)
needle="spec.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))"
replacement="spec.update(state_arrays=c['completed_model_reuse']['state_arrays'],state_meta=c['completed_model_reuse']['state_meta']) if case=='A1' and arm['id']=='C' else spec.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))"
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("spec.update(bank=bank,arm=arm", "spec.update(bank=bank,arm=arm")
s=s.replace('work.research_hub_20261016.d407_program_minimum_runner_v044d\',\'--worker','work.research_hub_20261016.d407_program_remaining_runner_v045\',\'--worker')
# New import closure must include actual new caller and report helper.
s=s.replace("    for case in CASES:R.require", "    R.require({'work/research_hub_20261016/d407_program_remaining_runner_v045.py','work/research_hub_20261016/d407_execution_identity_v045.py','work/research_hub_20261016/d407_program_report_io_v044d.py'}<={p['path'] for p in c['source_pins']},'fresh V045 source closure')\n    for case in CASES:R.require")
with (base/'d407_program_remaining_runner_v045.py').open('x',encoding='utf8') as h:h.write(s)
import ast;ast.parse(s);print('New remaining-only runner authored, AST PASS; no execution')
