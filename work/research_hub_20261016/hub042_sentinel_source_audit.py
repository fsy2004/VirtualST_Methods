"""Static operative-source audit only; no runtime/model/data import."""
import ast
import hashlib
import json
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
FILES=dict(driver='d406_count_context_qualification_v041.py',count='d405_countfield_whole_v040.py',context='d405_countfield_context_v040.py',ridge='d405_full_descriptor_ridge_v040.py',front='d405_full_h_v039.py')
def run():
    start=time.monotonic();out={};trees={}
    for name,f in FILES.items():
        p=HERE/f;b=p.read_bytes();t=ast.parse(b.decode('utf-8-sig'));trees[name]=t
        out[name]=dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(b).hexdigest(),objects=[dict(name=n.name,line=n.lineno,end_line=n.end_lineno) for n in ast.walk(t) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('fit_core','fit_normalization','predict','state','from_state','fit_phase','prepare_h_only','execute','normalize_once','CountFieldNative','ContextNative','FullDescriptorRidge')])
    cases=next(ast.literal_eval(n.value) for n in trees['driver'].body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CASES' for x in n.targets))
    assert cases==('A1','B1','D1')
    core=next(n for n in trees['count'].body if isinstance(n,ast.FunctionDef) and n.name=='fit_core')
    assert 'teacher_enabled' in [x.arg for x in core.args.kwonlyargs]
    for kind,klass in [('count','CountFieldNative'),('context','ContextNative'),('ridge','FullDescriptorRidge')]:
        cls=next(n for n in trees[kind].body if isinstance(n,ast.ClassDef) and n.name==klass)
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='predict')
        assert [a.arg for a in method.args.args][1:] in (['h','target_ids'],['field','target_ids'])
    result=dict(status='STATIC_SOURCE_AUDIT_COMPLETE_END_TO_END_SENTINEL_UNPROVEN',seconds=time.monotonic()-start,sources=out,current_driver_cases=list(cases),reusable=['Complete H-only Count/context/ridge prediction entrypoints exist','Count teacher_enabled=False removal and context clean mode exist','Front source-equal normalization can take explicit fitting fields','Count/context states and full ridge state/from_state exist'],unclosed=['Current runner fixes all3 F cases for normalization and fitting; no train2/query1 card','Fresh raw2312 derivation/train2-only scaler/query transform joint; old allF3-normalized cache forbidden','Driver lacks clean Count and clean GNN arm dispatch','Attach train2 saved original adapter to all five deployment states; fresh-process complete new-query reload has not been exercised at current integrated version','No current driver patient-out predict/seal/score/save-only endpoint path','All-arm finite adequacy short-circuit and Count native feasible-direction diagnostic need explicit frozen criteria','Current full952x13538 resource price is not train2/query1 trajectory evidence'],real_fits=0,query_RNA_reads=0,torch_imported=False,scope='AST_SIGNATURES_AND_OPERATIVE_CODE_INSPECTION_NOT_BEHAVIOR_OR_SCIENCE_PROOF',goals='BOTH_ACTIVE_UNPROVEN')
    (HERE/'hub042_sentinel_source_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(status=result['status'],unclosed=len(result['unclosed']),real_fits=0)))
if __name__=='__main__':run()
