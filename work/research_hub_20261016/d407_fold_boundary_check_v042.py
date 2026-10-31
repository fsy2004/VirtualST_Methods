"""NumPy/AST fold boundary checks; no models or original RNA inputs."""
import ast,hashlib,json,time
from pathlib import Path
import numpy as np
from work.research_hub_20261016.d407_fold_consistency_v042 import normalize

def run():
 start=time.monotonic();raw={'A1':np.arange(12,dtype=float).reshape(4,3),'B1':np.arange(15,dtype=float).reshape(5,3)+10,'D1':np.arange(18,dtype=float).reshape(6,3)-20};checks=[]
 for q in ('B1','D1'):
  train=[c for c in ('A1','B1','D1') if c!=q];m,s=normalize(raw,train);mut=dict(raw);mut[q]=raw[q]*1e6+1e9;mm,ss=normalize(mut,train);assert np.array_equal(m,mm) and np.array_equal(s,ss);expected=sum(raw[c].mean(0) for c in train)/2;assert np.array_equal(m,expected);checks.append(dict(query=q,train=train,query_perturbation_leaves_scaler_identical=True))
 p=Path(__file__).with_name('d407_fold_consistency_v042.py');tree=ast.parse(p.read_text(encoding='utf-8'));functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
 assert any(isinstance(n,ast.Compare) and any(isinstance(v,ast.Subscript) and isinstance(v.slice,ast.Constant) and v.slice.value=='query' for v in ast.walk(n)) for n in ast.walk(functions['prepare']))
 # Actual source uses case-specific source/assay identities, not B1/D1 aliases.
 text=p.read_text(encoding='utf-8');assert "'HER2ST_2021_'+case[0]" in text and "'roi6:'+case" in text
 assert "if case==card['query']:continue" in text and "card['query']+'_y' not in a.files" in text
 result=dict(status='PASS',scope='NUMPY_SCALER_EXCLUSION_AND_AST_ACTUAL_CASE_DISPATCH_NOT_FITTING_PROOF',checks=checks,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),seconds=time.monotonic()-start,modelimports=0,real_fits=0,original_input_reads=0)
 p.with_name('d407_fold_boundary_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
