"""One current-source tiny collective interface check, never real data."""
import copy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C
from work.research_hub_20261016 import d405_countfield_context_v040 as G
from work.research_hub_20261016 import d406_fit_control_v041 as F
from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
from work.research_hub_20261016 import d406_adaptive_native_head_v041 as A
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).with_name('d406_collective_solver_v041_result.json')


def run():
    start=time.monotonic();torch.set_num_threads(1);checks=[]
    paths=[Path(m.__file__) for m in [C,G,F,H,A,Q]]
    hashes=lambda:{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    before=hashes()
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    fields=[]
    for j,n in enumerate((3,2)):
        x=torch.tensor([[.2,-.4,.6],[-.1,.8,.2],[.7,.3,-.2]],dtype=torch.float64)[:n]+j*.05
        pos=torch.stack((torch.arange(n),torch.zeros(n)),1).double()
        h=C.CoreH(tuple('joint%d_%d'%(j,i) for i in range(n)),pos,x)
        y=torch.tensor([[1.,2.,0.],[3.,0.,0.],[0.,4.,0.]],dtype=torch.float64)[:n]
        mask=torch.ones_like(y,dtype=torch.bool)
        if j==0:mask[-1,0]=False;y[-1,0]=float('nan')
        fields.append(C.CoreCounts(h,'patient'+str(j),y,mask,'assay'+str(j)))
    panel=('g0','g1','zero');fields=tuple(fields)
    ts=C.CountFieldSpec(states=2,teacher_steps=2,teacher_h_solver='compact_pqn',
        teacher_h_inner_steps=8,teacher_h_quadratic_steps=6,teacher_h_armijo_trials=8,
        native_steps=1,native_qp_steps=32,backtracks=2,gene_block=2)
    gs=G.ContextSpec(width=4,heads=1,distill_steps=1,native_steps=1,
        backtracks=2,native_qp_steps=32,gene_block=2)
    bundle=C.prepare_teacher_bundle(fields,panel,spec=ts,control=F.FitControl())
    check('actual_atomic_teacher_solver_used',bundle['teacher_report']['optimizer']['mode']=='compact_pqn')
    check('original_objective_outer_monotone',all(e['after']<=bundle['teacher_report']['initial'] for e in bundle['teacher_report']['events']))
    check('external_optimizer_source_in_signed_teacher',bundle['teacher_spec']['teacher_optimizer_source_sha256']==H.source_sha())
    frozen=C.digest(bundle);calls=[];actual=A.refit_native_head
    def shared(*args,**kwargs):
        result=actual(*args,**kwargs);calls.append(result[1]);return result
    def no_teacher(*args,**kwargs):raise AssertionError('duplicate teacher fit')
    with patch.object(A,'refit_native_head',side_effect=shared),patch.object(C,'fit_teacher',side_effect=no_teacher):
        candidate=C.fit_core(fields,panel,spec=ts,teacher_bundle=bundle,control=F.FitControl())
        generic=G.fit_core(fields,panel,teacher_spec=ts,spec=gs,mode='unconstrained',bundle=bundle,control=F.FitControl())
    check('both_public_consumers_use_actual_same_adaptive_module',len(calls)>=2)
    check('all_returned_heads_adequate_same_raw_accuracy',all(c['status']=='HEAD_ADEQUATE' and c['aggregate_normalized']<=1e-4 and c['maximum_output_normalized']<=1e-3 and c['guarded_excess_upper_bound']<=1e-3*c['raw_risk_scale'] for c in calls))
    check('same_signed_teacher_without_refit_or_mutation',C.digest(bundle)==frozen and candidate['report']['teacher_work']['bundle_identity']==generic['report']['teacher_bundle_identity']==bundle['bundle_identity'])
    cc=candidate['report']['native']['certificate'];gc=generic['report']['native']['certificate']
    check('C_G_adapter_summaries_and_zero_gene',cc['backend']==gc['backend']=='adaptive_native_head_v041' and gc['normalized_sum']==gc['aggregate_normalized'] and bool((candidate['state']['cN'][:,-1]==0).all()) and bool((generic['state']['cN'][:,-1]==0).all()))
    check('all_output_masks_entries_covered',cc['outputs']==gc['outputs']==3 and cc['observed_entries']==gc['observed_entries']==14)
    fresh=C.CoreH(('new0','new1'),torch.tensor([[0.,0.],[.3,.9]],dtype=torch.float64),torch.tensor([[.3,.2,.6],[-.2,.8,.4]],dtype=torch.float64))
    def trap(*args,**kwargs):raise AssertionError('query touched fitting teacher')
    with patch.object(C,'count_posterior',side_effect=trap):cp=candidate['model'].predict(fresh)
    with patch.object(C,'count_posterior',side_effect=trap),patch.object(C,'prior_field',side_effect=trap):gp=generic['model'].predict(fresh)
    check('actual_new_H_queries_no_teacher_or_RNA',cp.shape==gp.shape==(2,3) and bool(torch.isfinite(cp).all()&torch.isfinite(gp).all()))
    buffer=io.BytesIO();torch.save({'C':candidate['state'],'G':generic['state']},buffer);buffer.seek(0);saved=torch.load(buffer,weights_only=True)
    check('saved_only_new_H_roundtrip',torch.equal(cp,C.CountFieldNative(saved['C']).predict(fresh)) and torch.equal(gp,G.ContextNative(saved['G']).predict(fresh)))
    check('whole_context_subset_rule',torch.equal(cp[[1]],candidate['model'].predict(fresh,('new1',))) and torch.equal(gp[[1]],generic['model'].predict(fresh,('new1',))))
    clean=G.fit_core(fields,panel,teacher_spec=ts,spec=gs,mode='clean',control=F.FitControl())
    check('clean_still_excludes_teacher_ancestry',clean['state']['provenance']['teacher_bundle_identity'] is None)
    class Cancel(F.FitControl):
        def check(self,phase,work=None):
            if phase.startswith('native.head.') and self.accepted_state is not None:self.stop('CANCELLED',phase)
            return super().check(phase,work)
    ctl=Cancel();ctl.accept({'sentinel':'complete_previous'})
    try:C.fit_core(fields,panel,spec=ts,teacher_bundle=bundle,control=ctl)
    except F.FitStopped as exc:check('public_C_cancel_keeps_complete_previous_no_partial_head',exc.terminal=='CANCELLED' and exc.accepted_state=={'sentinel':'complete_previous'})
    else:raise AssertionError('expected controlled cancel')
    draft=json.loads((ROOT/'protocols/d406_count_context_fit_qualification_v041.json').read_text(encoding='utf-8'))
    check('driver_draft_source_map_exact',Q.checked_sources(draft['source_hashes'])==before)
    check('source_bytes_unchanged',hashes()==before)
    elapsed=time.monotonic()-start;check('bounded_targeted_check',elapsed<120)
    result={'status':'PASS','checks':checks,'check_count':len(checks),'seconds':elapsed,'source_hashes':before,
        'source_bytes_unchanged':True,'real_data_reads':0,'original14_reads':0,'real_fits':0,'held_scores':0,
        'scope':'COLLECTIVE_PUBLIC_CURRENT_SOLVER_CONSTRUCTED_ONLY','goals':'BOTH_ACTIVE_UNPROVEN'}
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':elapsed}))


if __name__=='__main__':run()
