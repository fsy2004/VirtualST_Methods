"""Reuse unchanged locality mathematics; check the newly added saved-query boundary."""
import ast,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from tools.research_hub_20261016.morphology_count_v048 import fit_dictionary
from tools.research_hub_20261016.locality_dictionary_v048 import integrate_local,save_local_predictor

ROOT=Path(__file__).resolve().parents[2]
def main():
    start=time.perf_counter();directory=ROOT/'work/research_hub_20261016/morphology_count_v048'
    prior=ROOT/'archive/construct_history/locality_dictionary_v048_before_persistence.py'
    current=ROOT/'tools/research_hub_20261016/locality_dictionary_v048.py'
    def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    before,after=functions(prior),functions(current)
    reused=['entropy_probabilities','integrate_local'];assert all(before[n]==after[n] for n in reused)
    old=json.loads((directory/'locality_probe.json').read_text());assert hashlib.sha256(prior.read_bytes()).hexdigest()==old['locality_source_sha256']
    rng=np.random.default_rng(405);x=rng.normal(size=(4,5,3));w=np.ones((4,5));dictionary=fit_dictionary([x],[w],4);response=rng.gamma(2,2,size=(4,3))
    expected=integrate_local(dictionary,x,w,perplexity=2.)[0]@response
    save_local_predictor(directory/'local_predictor.npz',dictionary,response,perplexity=2.)
    np.savez(directory/'local_query.npz',tokens=x,weights=w)
    code="import numpy as np,json;from tools.research_hub_20261016.locality_dictionary_v048 import predict_local_saved;p='work/research_hub_20261016/morphology_count_v048/';d=np.load(p+'local_query.npz',allow_pickle=False);print(json.dumps(predict_local_saved(p+'local_predictor.npz',d['tokens'],d['weights']).tolist()))"
    completed=subprocess.run([sys.executable,'-B','-X','utf8','-c',code],cwd=ROOT,check=True,capture_output=True,text=True)
    observed=np.array(json.loads(completed.stdout));error=float(abs(observed-expected).max());assert error==0
    report=dict(status='PASS_NEW_PERSISTENCE_AND_AST_IDENTICAL_REUSE',synthetic_new_check=True,new_real_data_reads=0,new_native_fits=0,functions_reused=reused,h_evidence_reused='work/research_hub_20261016/morphology_count_v048/locality_probe.json',h_evidence_sha256=hashlib.sha256((directory/'locality_probe.json').read_bytes()).hexdigest(),prior_source_sha256=old['locality_source_sha256'],current_source_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),fresh_process_prediction_error=error,seconds=time.perf_counter()-start)
    (directory/'locality_persistence.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
