"""Actual existing H-only seam; no RNA or native-expression fitting/scoring."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import psutil
from tools.research_hub_20261016.morphology_count_v048 import fit_dictionary

ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    start=time.perf_counter();process=psutil.Process();peak=0
    def boundary():
        nonlocal peak
        m=process.memory_info();peak=max(peak,getattr(m,'private',m.rss))
        if peak>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('existing memory boundary')
        if time.perf_counter()-start>240:raise TimeoutError('H-only seam240seconds')
    card=json.loads((ROOT/'protocols/molecular_state_real_v047_04.json').read_text());bp=ROOT/card['bank']['path']
    assert sha(bp)==card['bank']['sha256'];meta=json.loads(bp.read_text())
    for pin in card['bank_files']:assert sha(ROOT/pin['path'])==pin['sha256']
    tokens=np.load(bp.parent/meta['tokens']['file'],mmap_mode='r',allow_pickle=False)
    weights=np.load(bp.parent/meta['weights']['file'],mmap_mode='r',allow_pickle=False)
    lookup={(c,i):j for j,(c,i) in enumerate(zip(meta['cases'],meta['ids']))}
    results={}
    for held in card['cases']:
        sources=[c for c in card['cases'] if c!=held];results[held]=[]
        for role in [0,1]:
            boundary();bags=[];ws=[]
            for case in sources:
                ids=[lookup[(case,i)] for i in card['ids'][case]]
                bags.append(np.asarray(tokens[ids,role,1:],float))
                ws.append(np.asarray(weights[ids],float) if role==0 else np.ones(bags[-1].shape[:2]))
            dictionary=fit_dictionary(bags,ws,32)
            mapped={}
            # Bound memory by integrating one support, not an NTVF broadcast.
            for case in card['cases']:
                rows=[]
                for id_ in card['ids'][case]:
                    boundary();j=lookup[(case,id_)];x=np.asarray(tokens[j,role,1:],float)[None]
                    w=np.asarray(weights[j],float)[None] if role==0 else np.ones(x.shape[:2])
                    rows.append(dictionary.integrate(x,w)[0])
                mapped[case]=np.stack(rows)
            source=np.concatenate([mapped[c] for c in sources]);centered=source-source.mean(0)
            sing=np.linalg.svd(centered,compute_uv=False);entropy=-np.sum(source*np.log(source),axis=1)
            results[held].append(dict(role=['local','context'][role],source_rows=len(source),query_rows=len(mapped[held]),
                simplex_error=float(np.max(abs(source.sum(1)-1))),mean_entropy=float(entropy.mean()),maximum_entropy=float(np.log(32)),
                average_dictionary_range=float(np.ptp(source,axis=0).mean()),centered_singular_values=sing.tolist(),
                bandwidth2=dictionary.bandwidth2))
            print(json.dumps(dict(held=held,role=role,mean_entropy=float(entropy.mean()),seconds=time.perf_counter()-start)),flush=True)
    report=dict(status='ACTUAL_H_ONLY_SEAM',real_RNA_reads=0,new_native_fits=0,new_native_predictions=0,
                source_rows_per_fold=72,results=results,peak_private_bytes=peak,seconds=time.perf_counter()-start,
                source_sha256=sha(__file__),model_source_sha256=sha(ROOT/'tools/research_hub_20261016/morphology_count_v048.py'),
                bank_pin=card['bank'],interpretation='H dictionary computation/variation only; no molecular relevance or efficacy evidence')
    p=ROOT/'work/research_hub_20261016/morphology_count_v048/h_dictionary_probe.json'
    p.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],seconds=report['seconds'],peak_private_bytes=peak)))

if __name__=='__main__':main()
