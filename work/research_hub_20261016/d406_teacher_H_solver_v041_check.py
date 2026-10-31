"""Tiny same-law optimizer checks, CPU1; no original14/real arrays/models."""
from dataclasses import replace,asdict
import importlib.util
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d405_countfield_context_v040 as G
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as S
from work.research_hub_20261016 import d406_fit_control_v041 as F
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q


def run():
    start=time.monotonic();torch.set_num_threads(1);checks=[]
    def ok(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,status='PASS'))
    spec=C.CountFieldSpec(states=2,teacher_steps=2,teacher_h_solver='compact_pqn',teacher_h_inner_steps=8,teacher_h_quadratic_steps=6,
        teacher_h_armijo_trials=8,native_steps=1,native_qp_steps=32,backtracks=2,gene_block=2)
    fields=[]
    for j,n in enumerate((2,3)):
        h=C.CoreH(tuple('c%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.zeros(n)),1).double(),
            torch.tensor([[.4,-.5],[-.2,.8],[.7,.2]],dtype=torch.float64)[:n])
        y=torch.tensor([[0.,2.],[3.,1.],[2.,0.]],dtype=torch.float64)[:n];mask=torch.ones_like(y,dtype=torch.bool)
        fields.append(C.CoreCounts(h,'patient'+str(j),y,mask,'whole_assay'+str(j)))
    fields=tuple(fields);panel=('g0','g1');weights,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields]
    prior=C.prepare_gamma_prior(fields,weights,spec);prior['panel']=panel;theta,c=C.initial_parameters(fields,spec,prior,weights)
    source_paths=[Path(C.__file__),Path(S.__file__),Path(F.__file__),Path(G.__file__),Path(Q.__file__)]
    before={p.name:C.hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    posts=[C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)]
    stats=S.compress_posterior(posts,trees)
    active={k:v.detach().requires_grad_() for k,v in theta.items()}
    old=sum(a*C.expected_prior_nll(p,f.h,active,spec,t) for f,p,t,a in zip(fields,posts,trees,weights))+C.theta_penalty(active,spec)
    new=S.compressed_surrogate(C,fields,stats,active,spec,trees,weights)
    go=torch.autograd.grad(old,tuple(active.values()),retain_graph=True);gn=torch.autograd.grad(new,tuple(active.values()))
    ok('D_compressed_true_loss_and_gradient_equivalence',abs(float(old-new))<1e-12 and all(torch.allclose(a,b,atol=1e-12,rtol=1e-12) for a,b in zip(go,gn)))
    budget=S.Budget(spec);candidate,hr=S.solve_H(C,fields,stats,theta,spec,trees,weights,budget)
    ok('PQN_SPG_feasible_surrogate_descent',hr['final']<=hr['initial'] and all(e['after']<=e['before'] for e in hr['events']) and all(torch.allclose(v,C.project_theta(candidate,spec)[k],atol=1e-12,rtol=0) for k,v in candidate.items()))
    ok('actual_compact_PQN_route_exercised',any(e['route']=='PQN' for e in hr['events']) and hr['memory_pairs']<=8 and not hr['dense_hessian'])
    projected=C.project_theta({k:v*100 for k,v in theta.items()},spec)
    ok('matrix_ball_projection_exact_feasibility',all(float(v.abs().max())<=spec.theta_bound for k,v in projected.items() if k!='edge') and float((projected['edge']-projected['edge'].transpose(1,2)).abs().max())<1e-12 and float(projected['edge'].sum(-1).abs().max())<1e-12 and bool((projected['edge'].square().sum((1,2)).sqrt()<=spec.interaction_bound*math.sqrt(spec.states-1)+1e-12).all()))
    num,den=S.emission_statistics(fields,posts,weights,c,spec,budget)
    proposal=C.emission_proposal(fields,posts,weights,c,spec,prior)
    # Enumerate ONLY tiny invented states to independently establish the exact
    # weighted EM identity, including unequal source-support weights and D.
    def joint(post):
        out=[]
        for r,rows in enumerate(post['components']):
            for q,part in enumerate(rows):
                # Recover full tree joint from consistent node/edge marginals.
                edges=post['prior']['parts'][r]['topology'];n=len(part['nodes']);degree=[0]*n
                for i,j in edges:degree[i]+=1;degree[j]+=1
                for z in itertools.product(range(spec.states),repeat=n):
                    p=post['weights'][r,q].clone()
                    for e,(i,j) in enumerate(edges):p=p*part['edges'][e,z[i],z[j]]
                    for i in range(n):p=p/part['nodes'][i,z[i]]**(degree[i]-1)
                    out.append(p)
        return torch.stack(out)
    j0=float(C.teacher_objective(fields,theta,c,spec,trees,weights,prior));j1=float(C.teacher_objective(fields,candidate,proposal,spec,trees,weights,prior))
    delta=float(S.compressed_surrogate(C,fields,stats,candidate,spec,trees,weights)-S.compressed_surrogate(C,fields,stats,theta,spec,trees,weights)+S.emission_value(proposal,num,den,prior)-S.emission_value(c,num,den,prior))
    kl=0.
    for f,t,p,a in zip(fields,trees,posts,weights):
        q0=joint(p);q1=joint(C.count_posterior(f,candidate,proposal,spec,t));kl+=a*float(torch.special.xlogy(q0,q0/q1).sum())
    ok('weighted_exact_GEM_identity_and_bound',abs(delta-(j1-j0+kl))<1e-10 and delta<=1e-12 and j1<=j0 and kl>=-1e-12)
    out_theta,out_c,report=C.fit_teacher(fields,theta,c,spec,trees,weights,prior)
    ok('one_original_J_per_normal_atomic_outer',report['solver_work']['original_objective_calls']==1+len(report['events']) and all(e['after']<=([j0]+[v['after'] for v in report['events']])[i] for i,e in enumerate(report['events'])))
    diagnostic=C.teacher_diagnostics(fields,out_theta,out_c,spec,trees,weights,prior)
    ok('unchanged_fresh_original_FW_and_emission_gap',abs(diagnostic['gap']-report['diagnostics']['gap'])<1e-10 and abs(diagnostic['emission_relative_gain']-report['diagnostics']['emission_relative_gain'])<1e-10 and report['diagnostics']['additional_bound_used'] is False)
    control=F.FitControl(deadline=start+100)
    ct,cc,cr=C.fit_teacher(fields,theta,c,spec,trees,weights,prior,control=control)
    ok('new_public_controlled_same_implementation_numeric',torch.equal(cc,out_c) and all(torch.equal(ct[k],v) for k,v in out_theta.items()) and cr['solver_work']==report['solver_work'])
    limited=replace(spec,teacher_h_max_calls=100)
    bt,bc,br=C.fit_teacher(fields,theta,c,limited,trees,weights,prior)
    ok('finite_total_call_budget_rolls_back_provisional_outer',br['status']=='CALL_BUDGET_EXHAUSTED' and torch.equal(bc,c) and all(torch.equal(bt[k],v) for k,v in theta.items()) and br['solver_work']['total_budgeted_calls']<=100)
    objective_eval=S.objective_and_posts;calls=[0]
    def reject_outer(*args,**kwargs):
        value,p=objective_eval(*args,**kwargs);calls[0]+=1
        return (value if calls[0]==1 else value+1e8),p
    S.objective_and_posts=reject_outer
    try:rt,rc,rr=C.fit_teacher(fields,theta,c,spec,trees,weights,prior)
    finally:S.objective_and_posts=objective_eval
    ok('original_guard_both_blocks_rollback_and_one_fallback',torch.equal(rc,c) and all(torch.equal(rt[k],v) for k,v in theta.items()) and rr['status']=='NUMERICAL_TRANSACTION_FAILURE' and calls[0]==3)
    control=F.FitControl(deadline=start+100);control.cancel=lambda:control.last_phase=='teacher.pqn.atomic.before_accept'
    try:C.fit_teacher(fields,theta,c,spec,trees,weights,prior,control=control)
    except F.FitStopped as exc:ok('cancel_before_atomic_publish_keeps_both_accepted_blocks',exc.terminal=='CANCELLED' and torch.equal(exc.accepted_state['cT'],c) and all(torch.equal(exc.accepted_state['theta'][k],v) for k,v in theta.items()))
    else:raise AssertionError('atomic cancel not reached')
    # Load immutable old source in an owned temp fixture, no historical tensors.
    with tempfile.TemporaryDirectory(prefix='d406_teacher_H_v041_tmp_',dir=ROOT/'work/research_hub_20261016') as temporary:
        oldpath=Path(temporary)/'immutable_count.py'
        oldpath.write_bytes(subprocess.check_output(['git','cat-file','blob','1ad65b5d51652b9d38cbeb6e5b4e93ed2165a41d:work/research_hub_20261016/d405_countfield_whole_v040.py'],cwd=ROOT))
        load=importlib.util.spec_from_file_location('immutable_count_toy',oldpath);legacy=importlib.util.module_from_spec(load);sys.modules[load.name]=legacy;load.loader.exec_module(legacy)
        oldspec=legacy.CountFieldSpec(states=2,teacher_steps=2,teacher_h_steps=1,backtracks=2,native_steps=1,native_qp_steps=32,gene_block=2)
        newlegacy=C.CountFieldSpec(**asdict(oldspec));lt,lc,lr=legacy.fit_teacher(fields,theta,c,oldspec,trees,weights,prior);nt,nc,nr=C.fit_teacher(fields,theta,c,newlegacy,trees,weights,prior)
        ok('default_legacy_numeric_path_equals_immutable_0d',torch.equal(lc,nc) and all(torch.equal(lt[k],v) for k,v in nt.items()) and lr==nr)
        import ast
        def definition(path,name):return ast.dump(next(n for n in ast.parse(Path(path).read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        ok('native_head_function_untouched_by_teacher_patch',definition(C.__file__,'refit_native')==definition(oldpath,'refit_native'))
        bundle=C.prepare_teacher_bundle(fields,panel,spec=spec)
        ok('optimizer_module_SHA_enters_teacher_spec_and_report',bundle['teacher_spec']['teacher_optimizer_source_sha256']==S.source_sha()==bundle['teacher_report']['optimizer']['source_sha256'])
        try:C.prepare_teacher_bundle(fields,panel,spec=spec,initializer_bundle={'producer_sha':legacy.producer_sha()})
        except ValueError:ok('old_initializer_explicitly_unavailable_no_producer_forgery',True)
        else:raise AssertionError('unsupported old initializer accepted')
        stale=C.detached(bundle);stale['producer_sha']=legacy.producer_sha()
        try:C.validate_teacher_bundle(stale,fields,panel,spec)
        except ValueError:ok('stale_old_producer_bundle_rejected',True)
        else:raise AssertionError('stale producer accepted')
        candidate=C.fit_core(fields,panel,spec=spec,teacher_bundle=bundle)
        gs=G.ContextSpec(width=4,heads=1,distill_steps=1,native_steps=1,backtracks=1,native_qp_steps=32,gene_block=2)
        generic=G.fit_core(fields,panel,teacher_spec=spec,spec=gs,mode='unconstrained',bundle=bundle)
        ok('new_canonical_same_signed_teacher_C_G',candidate['state']['provenance']['teacher_bundle_identity']==generic['state']['provenance']['teacher_bundle_identity']==bundle['bundle_identity'])
        path=Path(temporary)/'tiny_states.pt';torch.save(dict(C=candidate['state'],G=generic['state']),path);saved=torch.load(path,weights_only=True)
        h=fields[0].h;query=C.CoreH(h.ids,h.positions,h.x+.1)
        ok('save_reload_new_H_only_both_predictors',torch.equal(C.CountFieldNative(saved['C']).predict(query),candidate['model'].predict(query)) and torch.equal(G.ContextNative(saved['G']).predict(query),generic['model'].predict(query)))
    draft=ROOT/'protocols/d406_count_context_fit_qualification_v041.json'
    try:Q.read_card(draft,Q.sha(draft),'fit')
    except ValueError as exc:ok('updated_driver_DRAFT_noexecution','DRAFT/no execution' in str(exc))
    else:raise AssertionError('DRAFT executed')
    ok('driver_current_Count_solver_helper_G_source_pins',Q.checked_sources(Q.source_hashes())==Q.source_hashes())
    p=subprocess.run([sys.executable,'-c',"import sys;from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q;Q.checked_sources(Q.source_hashes());print('torch' not in sys.modules)"],cwd=ROOT,capture_output=True,text=True,timeout=10)
    ok('updated_driver_source_guard_remains_Torch_free',p.returncode==0 and p.stdout.strip()=='True')
    after={p.name:C.hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    ok('source_unchanged_across_checks',before==after)
    elapsed=time.monotonic()-start;ok('targeted_checks_under120s',elapsed<120)
    result=dict(status='PASS',checks=checks,seconds=elapsed,source_hashes=after,CPU_threads=1,torch_version=str(torch.__version__),
        actual_admission_attempt='a7d3af6e10fb0809a6a7d809bec84c2a60d5ec7b10412158e371daad51941114',
        real_data_reads=0,original14_reads=0,prefix_reads=0,real_fits=0,legacy_full_suite_runs=0,held_scores=0,
        initializer='DEFERRED_EXPLICIT_REJECTION_NO_OLD_ARTIFACT_READ',goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d406_teacher_H_solver_v041_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=elapsed,solver_work=report['solver_work'])))


if __name__=='__main__':run()
