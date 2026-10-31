"""Affected streamed-H gradient/tape/atomic tests only; invented CPU1 inputs."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as S
from work.research_hub_20261016 import d406_fit_control_v041 as F
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q


class SavedStorage:
    """Actual saved_tensors_hooks, live backing-storage bytes deduplicated."""
    def __init__(self):self.references={};self.live_bytes=0;self.peak_bytes=0;self.live_slots=0;self.peak_slots=0;self.packs=0
    class Holder:
        def __init__(self,tracker,tensor,key):self.tracker=tracker;self.tensor=tensor.detach();self.key=key
        def __del__(self):self.tracker.release(self.key)
    def pack(self,tensor):
        storage=tensor.untyped_storage();key=(str(tensor.device),storage.data_ptr(),storage.nbytes())
        if self.references.get(key,0)==0:self.live_bytes+=key[2]
        self.references[key]=self.references.get(key,0)+1;self.live_slots+=1;self.packs+=1
        self.peak_bytes=max(self.peak_bytes,self.live_bytes);self.peak_slots=max(self.peak_slots,self.live_slots)
        return self.Holder(self,tensor,key)
    def release(self,key):
        self.references[key]-=1;self.live_slots-=1
        if self.references[key]==0:self.live_bytes-=key[2];del self.references[key]
    def unpack(self,holder):return holder.tensor
    def record(self):return dict(peak_live_unique_saved_storage_bytes=self.peak_bytes,peak_live_saved_slots=self.peak_slots,
        final_live_saved_storage_bytes=self.live_bytes,final_live_saved_slots=self.live_slots,total_saved_slots=self.packs)


def run():
    started=time.monotonic();torch.set_num_threads(1);checks=[]
    def ok(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,status='PASS'))
    source_paths=[Path(C.__file__),Path(S.__file__),Path(F.__file__),Path(Q.__file__),ROOT/'work/research_hub_20261016/d405_countfield_context_v040.py',ROOT/'work/research_hub_20261016/d406_adaptive_native_head_v041.py']
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    generator=torch.Generator().manual_seed(90);fields=[]
    for j,n in enumerate((3,5,7)):
        h=C.CoreH(tuple('field%d_%d'%(j,i) for i in range(n)),torch.stack((torch.arange(n),torch.arange(n)%2),1).double(),torch.randn(n,7,dtype=torch.float64,generator=generator))
        y=torch.randint(0,6,(n,4),generator=generator).double();mask=torch.ones_like(y,dtype=torch.bool)
        mask[j::2,j%4]=False
        if j==2:mask[-1]=False
        y[~mask]=float('nan')
        fields.append(C.CoreCounts(h,'patientA' if j!=1 else 'patientB',y,mask,'complete_assay'+str(j)))
    fields=tuple(fields)
    spec=C.CountFieldSpec(states=3,theta_ridge=.07,interaction_residual_ridge=.02,teacher_h_solver='compact_pqn',teacher_steps=1,
        teacher_h_inner_steps=3,teacher_h_quadratic_steps=3,teacher_h_armijo_trials=4,teacher_h_memory=2)
    weights,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields]
    prior=C.prepare_gamma_prior(fields,weights,spec);prior['panel']=('g0','g1','g2','g3');theta,c=C.initial_parameters(fields,spec,prior,weights)
    posts=[C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)];stats=S.compress_posterior(posts,trees)
    ok('all_uneven_fields_sources_masks_preserved',weights==[.05,.1,.05] and [len(f.h.ids) for f in fields]==[3,5,7] and int(fields[2].mask[-1].sum())==0)
    def all_field_reference(theta,spec,budget=None):
        active={k:v.detach().requires_grad_() for k,v in theta.items()}
        if budget:budget.tick('surrogate_value_calls');budget.tick('surrogate_gradient_calls')
        loss=S.compressed_surrogate(C,fields,stats,active,spec,trees,weights,budget)
        gs=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
        return loss.detach(),{k:torch.zeros_like(v) if g is None else g.detach() for (k,v),g in zip(active.items(),gs)}
    original_storage=SavedStorage()
    with torch.autograd.graph.saved_tensors_hooks(original_storage.pack,original_storage.unpack):old_loss,old_grad=all_field_reference(theta,spec)
    streamed_storage=SavedStorage()
    with torch.autograd.graph.saved_tensors_hooks(streamed_storage.pack,streamed_storage.unpack):new_loss,new_grad=S.compressed_value_gradient(C,fields,stats,theta,spec,trees,weights)
    max_gradient_error=max(float((old_grad[k]-new_grad[k]).abs().max()) for k in theta)
    ok('same_full_weighted_loss',torch.allclose(old_loss,new_loss,atol=1e-12,rtol=1e-12))
    ok('same_CPU64_exact_sum_gradient',max_gradient_error<1e-12 and all(v.dtype==torch.float64 and not v.requires_grad for v in new_grad.values()))
    old_gap=C.h_support_gap(theta,old_grad,spec);new_gap=C.h_support_gap(theta,new_grad,spec)
    ok('same_true_original_FW_gap',abs(old_gap['gap']-new_gap['gap'])<1e-12 and all(abs(old_gap['parts'][k]-new_gap['parts'][k])<1e-12 for k in old_gap['parts']))
    ok('actual_saved_storage_peak_reduced',streamed_storage.peak_bytes<original_storage.peak_bytes)
    ok('actual_live_saved_slots_peak_reduced',streamed_storage.peak_slots<original_storage.peak_slots)
    ok('tapes_released_after_each_evaluation',streamed_storage.live_bytes==original_storage.live_bytes==0 and streamed_storage.live_slots==original_storage.live_slots==0)
    # Penalty once: difference between nonzero and zero global penalties must
    # equal one analytic penalty value/gradient, not three copies.
    zero_spec=replace(spec,theta_ridge=0.,interaction_residual_ridge=0.)
    zero_loss,zero_grad=S.compressed_value_gradient(C,fields,stats,theta,zero_spec,trees,weights)
    active={k:v.detach().requires_grad_() for k,v in theta.items()};penalty=C.theta_penalty(active,spec);pg=torch.autograd.grad(penalty,tuple(active.values()))
    ok('global_penalty_value_and_gradient_exactly_once',abs(float(new_loss-zero_loss-penalty))<1e-12 and all(torch.allclose(new_grad[k]-zero_grad[k],g,atol=1e-12,rtol=1e-12) for k,g in zip(active,pg)))
    old_budget=S.Budget(spec);all_field_reference(theta,spec,old_budget)
    new_budget=S.Budget(spec);S.compressed_value_gradient(C,fields,stats,theta,spec,trees,weights,new_budget)
    ok('logical_calls_caps_and_prior_tree_counts_unchanged',old_budget.total==new_budget.total and old_budget.work==new_budget.work)
    # Compare affected public teacher path against the pre-streaming all-field
    # helper through an in-memory seam; outer state/caches/guard stay untouched.
    streaming=S.compressed_value_gradient
    def reference_helper(Carg,fs,st,th,sp,tr,ws,budget=None):
        active={k:v.detach().requires_grad_() for k,v in th.items()}
        if budget:budget.tick('surrogate_value_calls');budget.tick('surrogate_gradient_calls')
        loss=S.compressed_surrogate(Carg,fs,st,active,sp,tr,ws,budget);gs=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True)
        return loss.detach(),{k:torch.zeros_like(v) if g is None else g.detach() for (k,v),g in zip(active.items(),gs)}
    S.compressed_value_gradient=reference_helper
    try:rt,rc,rr=C.fit_teacher(fields,theta,c,spec,trees,weights,prior)
    finally:S.compressed_value_gradient=streaming
    nt,nc,nr=C.fit_teacher(fields,theta,c,spec,trees,weights,prior)
    ok('public_atomic_teacher_matches_all_field_path',torch.allclose(nc,rc,atol=1e-11,rtol=1e-11) and all(torch.allclose(nt[k],v,atol=1e-11,rtol=1e-11) for k,v in rt.items()) and abs(nr['final']-rr['final'])<1e-11)
    ok('normal_outer_original_J_call_count_preserved',nr['solver_work']['original_objective_calls']==rr['solver_work']['original_objective_calls']==2 and nr['solver_work']==rr['solver_work'])
    budget=S.Budget(spec);emission=S.emission_statistics(fields,posts,weights,c,spec,budget)
    diagnostic,_=S.fresh_diagnostics(C,fields,stats,theta,c,spec,trees,weights,prior,float(C.teacher_objective(fields,theta,c,spec,trees,weights,prior)),emission,budget)
    ok('fresh_diagnostics_uses_same_streamed_FW',abs(diagnostic['gap']-old_gap['gap'])<1e-12 and diagnostic['criterion']=='unchanged_FW1e-3_and_emission1e-4' and not diagnostic['additional_bound_used'])
    actual_objective=S.objective_and_posts;calls=[0]
    def reject(*args,**kwargs):
        value,p=actual_objective(*args,**kwargs);calls[0]+=1;return (value if calls[0]==1 else value+1e8),p
    S.objective_and_posts=reject
    try:bt,bc,br=C.fit_teacher(fields,theta,c,spec,trees,weights,prior)
    finally:S.objective_and_posts=actual_objective
    ok('affected_original_guard_double_block_rollback',br['status']=='NUMERICAL_TRANSACTION_FAILURE' and calls[0]==3 and torch.equal(bc,c) and all(torch.equal(bt[k],v) for k,v in theta.items()))
    ctl=F.FitControl(deadline=started+100);ctl.cancel=lambda:ctl.last_phase=='teacher.pqn.atomic.before_accept'
    try:C.fit_teacher(fields,theta,c,spec,trees,weights,prior,control=ctl)
    except F.FitStopped as exc:ok('affected_atomic_cancel_preserves_previous_state',exc.terminal=='CANCELLED' and torch.equal(exc.accepted_state['cT'],c) and all(torch.equal(exc.accepted_state['theta'][k],v) for k,v in theta.items()))
    else:raise AssertionError('expected atomic cancellation')
    ok('driver_exact_source_pins_updated',Q.checked_sources(Q.source_hashes())==Q.source_hashes())
    draft=ROOT/'protocols/d406_count_context_fit_qualification_v041.json';card=json.loads(draft.read_text(encoding='utf-8-sig'))
    ok('DRAFT_OS2GiB_and_full_caps_unchanged',card['status']=='DRAFT_NOT_RUN' and not card['root_execution_approved'] and card['budget']['live_available_bytes']==2*1024**3 and card['count_spec']['teacher_h_inner_steps']==64 and card['count_spec']['states']==8)
    after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths};ok('all_tested_and_frozen_sources_unchanged',before==after)
    elapsed=time.monotonic()-started;ok('targeted_checks_under120s',elapsed<120)
    result=dict(status='PASS',checks=checks,seconds=elapsed,source_hashes=after,checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        actual_admission_attempt='4194ddff16815b766b5d5505543ed83db2d00d6b0445fb1375b3f6a456dde24b',
        tape=dict(all_field=original_storage.record(),streamed=streamed_storage.record(),measurement='Actual autograd saved_tensors_hooks; live unique backing-storage bytes retained by saved slots, not process-RSS or full-fit peak'),
        errors=dict(loss_abs=float((old_loss-new_loss).abs()),gradient_max_abs=max_gradient_error,FW_abs=abs(old_gap['gap']-new_gap['gap'])),
        full_fixture=dict(field_supports=[3,5,7],source_weights=weights,genes=4,states=3,descriptor_width=7),
        real_data_reads=0,original14_reads=0,prefix_reads=0,real_model_jobs=0,real_fit_calls=0,full_scientific_suite_runs=0,
        real_fit02='TERMINAL_RESOURCE_STOP_NO_RESTART_NO_CONVERGENCE_OR_COMPARISON_CONCLUSION',goals='BOTH_ACTIVE_UNPROVEN')
    Path(__file__).with_name('d406_stream_H_gradient_v041_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=elapsed,tape=result['tape'],errors=result['errors'])))


if __name__=='__main__':run()
