"""Locality repair: exact synthetic invariances and existing H-only contrast."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json,time
import numpy as np
import psutil
from tools.research_hub_20261016.probe_dictionary_v048 import ROOT,sha
from tools.research_hub_20261016.morphology_count_v048 import fit_dictionary
from tools.research_hub_20261016.locality_dictionary_v048 import entropy_probabilities,integrate_local

def main():
    started=time.perf_counter();process=psutil.Process();peak=0
    rng=np.random.default_rng(405);d=rng.uniform(1,10,(13,8))
    p,_=entropy_probabilities(d,3.);p2,_=entropy_probabilities(7*d+12,3.)
    entropy_error=float(np.max(abs(-np.sum(p*np.log(p),axis=1)-np.log(3.))))
    scale_error=float(np.max(abs(p-p2)));assert max(entropy_error,scale_error)<1e-12
    tied,info=entropy_probabilities(np.ones((1,8)),3.);assert np.allclose(tied,1/8) and info['equal_distance_floor_rows']==1
    card=json.loads((ROOT/'protocols/molecular_state_real_v047_04.json').read_text());bp=ROOT/card['bank']['path'];assert sha(bp)==card['bank']['sha256'];meta=json.loads(bp.read_text())
    for pin in card['bank_files']:assert sha(ROOT/pin['path'])==pin['sha256']
    tokens=np.load(bp.parent/meta['tokens']['file'],mmap_mode='r',allow_pickle=False);weights=np.load(bp.parent/meta['weights']['file'],mmap_mode='r',allow_pickle=False)
    lookup={(c,i):j for j,(c,i) in enumerate(zip(meta['cases'],meta['ids']))};results={};duplication=[]
    for held in card['cases']:
        sources=[c for c in card['cases'] if c!=held];results[held]=[]
        for role in [0,1]:
            bags=[];ws=[]
            for case in sources:
                ids=[lookup[(case,i)] for i in card['ids'][case]];bags.append(np.asarray(tokens[ids,role,1:],float));ws.append(np.asarray(weights[ids],float) if role==0 else np.ones(bags[-1].shape[:2]))
            dictionary=fit_dictionary(bags,ws,32);s=[];floors=0
            for bag,w in zip(bags,ws):
                for x,weight in zip(bag,w):
                    mem=process.memory_info();peak=max(peak,getattr(mem,'private',mem.rss))
                    if peak>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('existing memory limit')
                    if time.perf_counter()-started>240:raise TimeoutError('H locality240seconds')
                    q,info=integrate_local(dictionary,x[None],weight[None],perplexity=np.sqrt(32));s.append(q[0]);floors+=info['equal_distance_floor_rows']
            x,w=bags[0][:1],ws[0][:1]
            q,_=integrate_local(dictionary,x,w,perplexity=np.sqrt(32));qd,_=integrate_local(dictionary,np.repeat(x,2,axis=1),np.repeat(w/2,2,axis=1),perplexity=np.sqrt(32));duplication.append(float(abs(q-qd).max()))
            s=np.stack(s);ratio=float(np.max(s.max(0)/s.min(0)))
            results[held].append(dict(role=['local','context'][role],source_rows=len(s),mean_entropy=float(-np.sum(s*np.log(s),axis=1).mean()),average_dictionary_range=float(np.ptp(s,axis=0).mean()),maximum_positive_prediction_ratio_bound=ratio,equal_distance_floor_rows=floors,centered_singular_values=np.linalg.svd(s-s.mean(0),compute_uv=False).tolist()))
            print(json.dumps(dict(held=held,role=role,range=results[held][-1]['average_dictionary_range'],seconds=time.perf_counter()-started)),flush=True)
    assert max(duplication)<1e-12
    report=dict(status='LOCALITY_REPAIR_H_ONLY_CHECKED',real_RNA_reads=0,new_native_fits=0,new_native_predictions=0,source_rows_per_fold=72,perplexity_rule='sqrt(dictionary_size), fixed before H outcomes',entropy_equation_error=entropy_error,distance_rescale_error=scale_error,duplication_error=max(duplication),results=results,seconds=time.perf_counter()-started,peak_private_bytes=peak,source_sha256=sha(__file__),locality_source_sha256=sha(ROOT/'tools/research_hub_20261016/locality_dictionary_v048.py'),scope='Representation dispersion and mathematical invariance, not molecular relevance or prediction gain')
    (ROOT/'work/research_hub_20261016/morphology_count_v048/locality_probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],seconds=report['seconds'],peak_private_bytes=peak)))

if __name__=='__main__':main()
