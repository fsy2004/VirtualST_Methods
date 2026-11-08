"""Verify exact batching and measure the production-shaped invented seam."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,time,hashlib
from pathlib import Path
import numpy as np
from tools.research_hub_20261016.morphology_count_v048 import allocate_counts,sample_joint
from tools.research_hub_20261016.morphology_allocation_v048 import allocate_counts_batched

def main():
    start=time.perf_counter();rng=np.random.default_rng(405)
    s=rng.dirichlet(np.ones(32),size=72);W=rng.dirichlet(np.ones(4),size=32);theta=rng.gamma(2,3,size=(4,256));y=rng.poisson(s@W@theta);mask=rng.uniform(size=y.shape)>.1;y[~mask]=0
    results={};times={}
    for name,f in [('scalar',allocate_counts),('batched',allocate_counts_batched)]:
        t=time.perf_counter();results[name]=f(s,W,theta,y,mask,np.random.default_rng(405));times[name]=time.perf_counter()-t
    equal=[np.array_equal(a,b) for a,b in zip(results['scalar'],results['batched'])]
    assert all(equal) and all(a.sum()==y.sum() for a in results['batched'])
    tiny_s=[s[:3,:4]/s[:3,:4].sum(1,keepdims=True),s[3:6,:4]/s[3:6,:4].sum(1,keepdims=True)]
    tiny_y=[y[:3,:3],y[3:6,:3]];tiny_m=[mask[:3,:3],mask[3:6,:3]]
    kw=dict(programs=2,burn=30,draws=50)
    slow=sample_joint(tiny_s,tiny_y,tiny_m,5.,**kw);fast=sample_joint(tiny_s,tiny_y,tiny_m,5.,allocator=allocate_counts_batched,**kw)
    chain_equal=bool(np.array_equal(slow.response_samples,fast.response_samples));assert chain_equal
    t=time.perf_counter();production=sample_joint([s[:36],s[36:]],[y[:36],y[36:]],[mask[:36],mask[36:]],5.,programs=4,burn=50,draws=100,allocator=allocate_counts_batched);production_seconds=time.perf_counter()-t
    report=dict(status='EXACT_BATCHED_ALLOCATION_AND_CHAIN_MATCH',synthetic=True,real_data_reads=0,new_real_fits=0,
                production_shape=[72,32,4,256],single_allocation_seconds=times,seeded_sufficient_statistics_equal=equal,
                exact_full_chain_match=chain_equal,production_150_iterations_seconds=production_seconds,
                production_output_finite=bool(np.isfinite(production.response_mean).all()),seconds=time.perf_counter()-start,
                meaning='Computational seam and exact stochastic equivalence only;150iterations do not establish mixing',
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('morphology_count_v048.py'),Path(__file__).with_name('morphology_allocation_v048.py')]})
    p=Path(__file__).resolve().parents[2]/'work/research_hub_20261016/morphology_count_v048/allocation_check.json';p.write_bytes(json.dumps(report,indent=2).encode());print(json.dumps(report,indent=2))
if __name__=='__main__':main()
