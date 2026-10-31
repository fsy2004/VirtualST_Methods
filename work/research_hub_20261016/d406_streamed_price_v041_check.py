"""Check the actual resource-selector closure against the fixed-q reference."""
import ast
import hashlib
import json
from pathlib import Path
import time
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
from work.research_hub_20261016.d406_fit_control_v041 import FitControl


def run():
    start=time.monotonic();torch.set_num_threads(1)
    source=Path(Q.__file__);before=Q.sha(source);tree=ast.parse(source.read_text(encoding='utf-8'))
    resource=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_resource_only')
    closure=next(n for n in resource.body if isinstance(n,ast.FunctionDef) and n.name=='surrogate_backward')
    spec=C.CountFieldSpec(states=2);fields=[]
    for j,n in enumerate((2,3)):
        h=C.CoreH(tuple('p%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.zeros(n)),1).double(),torch.arange(n*2).reshape(n,2).double()/5)
        y=torch.arange(n*2).reshape(n,2).double();mask=torch.ones_like(y,dtype=torch.bool)
        fields.append(C.CoreCounts(h,'s'+str(j),y,mask,'a'+str(j)))
    support,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields]
    prior=C.prepare_gamma_prior(fields,support,spec);theta,c=C.initial_parameters(fields,spec,prior,support)
    posts=[C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)]
    active={k:v.detach().requires_grad_() for k,v in theta.items()}
    ref=sum(w*C.expected_prior_nll(p,f.h,active,spec,t) for w,p,f,t in zip(support,posts,fields,trees))+C.theta_penalty(active,spec)
    gradients=torch.autograd.grad(ref,tuple(active.values()))
    namespace=dict(current_H_solver=H,C=C,fields=fields,stats=H.compress_posterior(posts,trees),theta=theta,spec=spec,trees=trees,support=support,control=FitControl())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[closure],type_ignores=[])),str(source),'exec'),namespace)
    value,got=namespace['surrogate_backward']()
    error=max(float((got[k]-g).abs().max()) for k,g in zip(active,gradients))
    assert abs(float(value-ref))<1e-11 and error<1e-11
    assert Q.sha(source)==before
    draft=json.loads((Q.ROOT/'protocols/d406_count_context_fit_qualification_v041.json').read_text(encoding='utf-8'))
    assert Q.checked_sources(draft['source_hashes'])==draft['source_hashes']
    result={'status':'PASS','checks':['actual_resource_closure_uses_stream_helper','full_weighted_loss_gradient_equal','current_source_map_exact','source_unchanged'],
        'seconds':time.monotonic()-start,'source_hashes':draft['source_hashes'],'max_gradient_error':error,
        'real_data_reads':0,'real_fits':0,'scope':'SYNTHETIC_RESOURCE_SELECTOR_ONLY','goals':'BOTH_ACTIVE_UNPROVEN'}
    Path(__file__).with_name('d406_streamed_price_v041_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','seconds':result['seconds'],'max_gradient_error':error}))


if __name__=='__main__':run()
