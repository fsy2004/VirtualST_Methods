"""Narrow exact-kernel differential checks, no real data/fitting."""
from pathlib import Path
import json,time
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
from work.research_hub_20261016.d407_exact_h_moments_v042 import CompiledH

def run():
    start=time.monotonic();torch.set_num_threads(1);maximum=0.;checks=[]
    for family,K in [('full_symmetric_centered',3),('full_symmetric_centered',1),('potts',3)]:
        torch.manual_seed(772);spec=C.CountFieldSpec(states=K,interaction_family=family,interaction_residual_ridge=.013);fields=[]
        for j,n in enumerate((3,4)):
            h=C.CoreH(tuple('s%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.arange(n)%2),1).double(),torch.randn(n,4,dtype=torch.float64))
            y=torch.arange(n*3).reshape(n,3).double()%4;mask=torch.ones_like(y,dtype=torch.bool);mask[0,2]=False;y[~mask]=float('nan')
            fields.append(C.CoreCounts(h,'p'+str(j),y,mask,'a'+str(j)))
        weights,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,weights,spec);theta,c=C.initial_parameters(fields,spec,prior,weights)
        theta=C.project_theta({k:v+.037*torch.randn_like(v) for k,v in theta.items()},spec)
        posts=[C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)];stats=H.compress_posterior(posts,trees);compiled=CompiledH(C,fields,spec,trees)
        expected,g=H.compressed_value_gradient(C,fields,stats,theta,spec,trees,weights)
        got,gg=compiled.evaluate(theta,stats,weights);err=max(float((g[k]-gg[k]).abs().max()) for k in g);maximum=max(maximum,err)
        assert abs(float(expected-got))<2e-11 and err<2e-11,(family,K,err)
        value,_=compiled.evaluate(theta,stats,weights,gradient=False);assert abs(float(value-got))<1e-12
        assert abs(C.h_support_gap(theta,g,spec)['gap']-C.h_support_gap(theta,gg,spec)['gap'])<1e-10
        # Posterior tree mass zero is lawful: no entropy of an averaged mixture.
        z=C.detached(stats)
        for rows in z:
            rows[0]={k:torch.zeros_like(v) for k,v in rows[0].items()}
        e,eg=H.compressed_value_gradient(C,fields,z,theta,spec,trees,weights);v,vg=compiled.evaluate(theta,z,weights)
        assert abs(float(e-v))<2e-11 and max(float((eg[k]-vg[k]).abs().max()) for k in eg)<2e-11
        checks.append(dict(family=family,K=K,max_gradient_error=err))
    import hashlib
    source=Path(__file__).with_name('d407_exact_h_moments_v042.py')
    result=dict(status='PASS',cases=checks,max_gradient_error=maximum,seconds=time.monotonic()-start,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scope='TINY_EXACT_VALUE_GRADIENT_GAP_AND_ZERO_TREE_MASS',real_data_reads=0,real_fits=0,goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d407_exact_h_moments_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':run()
