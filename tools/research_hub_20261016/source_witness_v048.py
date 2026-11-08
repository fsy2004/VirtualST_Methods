"""Reproducible script recovered from the executed V048 stdin witness.

The original execution and receipt precede this file; do not rerun implicitly.
All counts and image distributions are invented, not the real72-ROI study.
"""
import json,time
from pathlib import Path
import numpy as np
from tools.research_hub_20261016.morphology_count_v048 import sample_joint
from tools.research_hub_20261016.morphology_direct_v048 import fit_direct

def main():
    start=time.perf_counter();rng=np.random.default_rng(405)
    W=np.array([[.9,.1],[.1,.9],[.5,.5]]);theta=np.array([[8.,2.,4.],[1.,9.,5.]])
    s=[rng.dirichlet(np.array([7.,2.,1.]),size=36),rng.dirichlet(np.array([2.,7.,1.]),size=36)]
    y=[rng.poisson(1.5*s[0]@W@theta),rng.poisson(.5*s[1]@W@theta)]
    mask=[np.ones_like(a,bool) for a in y];prior=np.concatenate(y).mean(0)
    query=rng.dirichlet(np.ones(3),size=101);truth=query@W@theta
    post=sample_joint(s,y,mask,prior,programs=2,burn=1000,draws=4000)
    none=sample_joint(s,y,mask,prior,programs=2,burn=1000,draws=4000,models=[dict(scope='none',kappa=None,prior=1.)])
    direct=fit_direct(s,y,mask,prior,penalty=.01)
    def error(response):return float(np.mean((query@response-truth)**2))
    batches=post.response_samples.reshape(20,-1,3,3).mean(1)
    se=batches.std(0,ddof=1)/np.sqrt(20)
    result=dict(synthetic=True,real_data_reads=0,real_fits=0,
                construction='72 invented fitting rows from two simulated sources; 101 independent invented query mixtures',
                conditional_mean_mse=dict(joint=error(post.response_mean),no_activity=error(none.response_mean),direct_native=error(direct['response'])),
                model_probabilities=post.model_probabilities.tolist(),models=post.models,
                maximum_response_batch_se=float(se.max()),response_mean=post.response_mean.tolist(),
                truth_response=(W@theta).tolist(),direct_kkt=direct['maximum_kkt_residual'],
                seconds=time.perf_counter()-start,scientific_efficacy='UNTESTED')
    # A deliberate future replay writes a different record and does not erase the original.
    p=Path('work/research_hub_20261016/morphology_count_v048/source_witness_replay.json')
    p.write_bytes(json.dumps(result,indent=2).encode());print(json.dumps(result,indent=2))

if __name__=='__main__':main()
