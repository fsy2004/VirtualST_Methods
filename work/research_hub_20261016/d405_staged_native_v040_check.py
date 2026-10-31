"""Bounded CPU whole full197 ORIGINAL14 seam; constructed roles/counts only."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import traceback
import subprocess
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from work.research_hub_20261016 import d405_staged_native_v040 as S
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016.d405_full_h_v039_check import raw_field
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
BASE=Path(__file__).parent


def main(result):
    torch.set_num_threads(2)
    started=time.monotonic()
    def guard():
        if time.monotonic()-started>180:raise TimeoutError('bounded constructed CPU180s deadline')
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        result['checks'].append(name)
    fields=[];panel=('aux0','native','aux1');aux=('aux0','aux1')
    for j,n in enumerate((2,3)):
        h=raw_field('staged_constructed_'+str(j),n,shift=.3+j)
        y=torch.tensor([[9.,3.,1.],[1.,8.,9.],[4.,2.,6.]][:n],dtype=torch.float64)
        mask=torch.ones_like(y,dtype=torch.bool)
        if j==1:mask[-1,0]=False;y[-1,0]=float('nan')
        fields.append(F.FullTrainingField(h,'invented_source_'+str(j),panel,y,mask,dict(scope='constructed_only')))
    fields=tuple(fields)
    contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),
        tuple(t.source_id for t in fields),('excluded_invented_source',),'constructed source groups')
    original,origin,receipt=load_original14()
    result['original14']=dict(selected_members=receipt['selected_members'],initial_tail_identity=receipt['initial_tail_identity'])
    config=H.FullHConfig(representation=2,unit_batch=2,checkpoint_tail=False,tail_trainable=True,
        allow_constructed=True,device='cpu',attention_backend='sdpa')
    shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405040)
    shared_before={k:v.detach().clone() for k,v in shared['front'].state_dict().items()}
    spec=S.StagedSpec(teacher_steps=1,h_steps=1,h_step=.1,native_gene_block=2,native_steps=32)
    guard();teacher=S.fit_teacher_conditional(fields,contract,shared,aux,spec=spec,guard=guard)
    result['teacher']=teacher['report']
    ck('teacher conditional objective nonincreasing',teacher['report']['final']<=teacher['report']['initial'])
    ck('accepted actual FP32 conditional H classifier update',teacher['report']['events'][0]['accepted'] and teacher['report']['head_committed']>0)
    delta=sum(float((teacher['front'].state_dict()[k].double()-v.double()).square().sum()) for k,v in shared_before.items() if k.startswith('tail.'))**.5
    result['teacher_tail_delta_L2']=delta
    ck('teacher route exposes actual ORIGINAL14 tail_trainable True',teacher['front'].full_config.tail_trainable)
    ck('default conditional policy is profiled actual affine gate',teacher['report']['teacher_h_policy']=='profiled_affine_gate')
    ck('unknown emissions positive simplex',bool((teacher['emissions']>0).all()) and torch.allclose(teacher['emissions'].sum(0),torch.ones(2,dtype=torch.float64),atol=1e-14,rtol=0))
    ck('shared original front remains unmodified',all(torch.equal(v,shared['front'].state_dict()[k]) for k,v in shared_before.items()))
    mismatched=dict(teacher,ancestry=dict(teacher['ancestry'],initial_full_front_signature='mismatched'))
    try:S.fit_native_complement(fields,contract,shared,teacher=mismatched,spec=spec,guard=guard)
    except ValueError:ck('teacher shared-initial-front mismatch rejected before native fit',True)
    else:raise AssertionError('strict teacher/shared binding')
    guard();fit=S.fit_native_complement(fields,contract,shared,teacher=teacher,spec=spec,guard=guard)
    result['candidate_native']=fit['report']
    ck('all native output genes solved through blocks',sum(b['stop']-b['begin'] for b in fit['report']['blocks'])==len(panel))
    ck('native bounded quadratic actual monotonic acceptance',all(b['final']<=b['initial'] for b in fit['report']['blocks']))
    ck('native final conditional solver certificate',all(b['failing_genes']==0 for b in fit['report']['blocks']))
    ck('nonnegative deployment cannot raise constructed raw-count risk',fit['report']['native_deployed_risk']<=fit['report']['native_preclip_risk']+1e-12)
    ck('no training targets/private emissions in prediction state',not any(k in fit['state'] for k in ('counts','observed','targets','emissions','C_training_only','weighting')))
    with torch.no_grad():
        ts,xs=S._features(teacher['front'],shared['front'],fields)
        wh=S._h_weights(fields);A=fit['state']['projection']
        tc=[t[:,1:]-fit['state']['teacher_mean'] for t in ts]
        xc=[x-fit['state']['native_mean'] for x in xs]
        cross=sum(t.T@(w[:,None]*(x-t@A)) for t,x,w in zip(tc,xc,wh))
        ck('global approximate residual orthogonality eps A',torch.allclose(cross,spec.projection_ridge*A,atol=1e-13,rtol=1e-8))
        coeff=fit['state']['coefficients'];B=coeff[:,1:2].T;C=coeff[:,2:].T;bg=B-A@C
        for t,x in zip(tc,xc):
            ck('projection equals unprojected generic with transformed coefficients',torch.allclose(t@B+(x-t@A)@C,t@bg+x@C,atol=1e-13,rtol=1e-10))
        penalty=(spec.lambda_teacher*B.square().sum()+spec.lambda_residual*C.square().sum())/len(panel)
        transformed=(spec.lambda_teacher*(bg+A@C).square().sum()+spec.lambda_residual*C.square().sum())/len(panel)
        ck('directional penalty equals exact transformed generic penalty',torch.allclose(penalty,transformed,atol=1e-14,rtol=1e-12))
        generic=S.equivalent_generic_parameters(fit['state'])
        generic_penalty=torch.einsum('gi,ij,gj->',generic['coefficients'],generic['penalty_matrix'],generic['coefficients'])
        ck('implemented generic penalty matrix equals complete native penalty',abs(float(generic_penalty)-fit['report']['penalty'])<1e-12)
        ck('per-output penalties preserve full-panel scale',fit['report']['effective_teacher_penalty']==spec.lambda_teacher/len(panel) and fit['report']['effective_residual_penalty']==spec.lambda_residual/len(panel))
    guard();removal=S.fit_native_complement(fields,contract,shared,spec=spec,guard=guard)
    result['clean_removal_native']=removal['report']
    ck('clean removal has identical parameter dimensions',fit['report']['parameter_dimensions']==removal['report']['parameter_dimensions'])
    ck('clean removal teacher front retains initial tail',all(torch.equal(removal['state']['teacher_front']['predictor_tensors']['encoder.'+k],v) for k,v in shared_before.items()))
    saved=io.BytesIO();S.save_prediction(saved,fit['state']);result['saved_bytes']=saved.getbuffer().nbytes
    saved.seek(0);reloaded=S.load_prediction(saved);direct=S.SavedNative(fit['state'])
    query=raw_field('unseen_constructed_H_no_RNA',2,shift=5.)
    guard();a=direct.predict(query);b=reloaded.predict(query)
    ck('weights-only saved reload unseen full197 H prediction exact',torch.equal(a,b))
    ck('query full-domain identity slicing after complete context',torch.equal(reloaded.predict(query,(query.support_ids[1],)),b[1:2]))
    ck('deployed predictions nonnegative finite',bool(torch.isfinite(b).all() and (b>=0).all()))
    bad=dict(fit['state'],counts=torch.ones(1))
    try:S.SavedNative(bad)
    except ValueError:ck('strict deployment rejects training-array field',True)
    else:raise AssertionError('strict prediction schema')
    ck('no source/private/RNA argument at H-only query',list(__import__('inspect').signature(reloaded.predict).parameters)==['field','target_ids'])
    ck('native source-entry mask weights exact risk',abs(sum(float(((direct.predict(t.h)[t.observed]-t.counts[t.observed])**2).sum())/(2*sum(int(u.observed.sum()) for u in fields if u.source_id==t.source_id)) for t in fields)-fit['report']['native_deployed_risk'])<1e-10)
    # New learned-route seam; the frozen version is preserved in Git1103cc4.
    profiled_spec=replace(spec,backtracks=6,profile_steps=1,profile_initial_step=.001)
    profiled={}
    for mode in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'):
        guard();item=S.fit_profiled_native(fields,contract,shared,aux,mode=mode,spec=profiled_spec,guard=guard)
        profiled[mode]=item
        result[mode]=dict(profile=item['profile_report'],native=item['report'],teacher=item['teacher_report'])
        ck(mode+' actual native route update accepted',any(e['accepted'] for e in item['profile_report']['events']))
        ck(mode+' every proposal head refitted and original profiled objective guarded',
            item['profile_report']['head_refit_returned']>=2 and all(e['after']<=e['before'] for e in item['profile_report']['events']))
        ck(mode+' final partial native mapping finite',math.isfinite(item['profile_report']['final_projected_mapping_max']))
        ck(mode+' distinct initial route parameter bytes',item['state']['route_initialization']['teacher_initial_front_signature']!=item['state']['route_initialization']['native_initial_front_signature'])
        ck(mode+' distinct ACTUAL initial H prior functions',item['state']['route_initialization']['actual_initial_max_probability_difference']>0)
    staged,direct_profiled=(profiled[k] for k in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'))
    ck('candidate/direct SAME two clean independent starts',staged['state']['route_initialization']==direct_profiled['state']['route_initialization'])
    ck('same-capacity direct trains BOTH routes',direct_profiled['profile_report']['trainable_native_parameter_count']==direct_profiled['profile_report']['full_parameter_count'] and staged['profile_report']['trainable_native_parameter_count']*2==direct_profiled['profile_report']['full_parameter_count'])
    for role in ('teacher_front','native_front'):
        tensors=direct_profiled['state'][role]['predictor_tensors']
        dd=sum(float((tensors['encoder.tail.'+k].double()-v.double()).square().sum()) for k,v in original.items())**.5
        ck('direct native '+role+' actual ORIGINAL14 tail step',dd>0)
    # Snapshot ownership: mutation of the caller's state must not alter a predictor.
    owner_state=copy.deepcopy(direct_profiled['state']);snapshot=S.SavedNative(owner_state)
    old_coeff=snapshot.state['coefficients'].clone();owner_state['coefficients'].zero_()
    ck('saved predictor snapshots caller-owned tensors',torch.equal(snapshot.state['coefficients'],old_coeff))
    serialized=io.BytesIO();S.save_prediction(serialized,direct_profiled['state'])
    code="""import io,sys,json,torch
torch.set_num_threads(2)
from work.research_hub_20261016 import d405_staged_native_v040 as S
from work.research_hub_20261016.d405_full_h_v039_check import raw_field
m=S.load_prediction(io.BytesIO(sys.stdin.buffer.read()))
print(json.dumps(m.predict(raw_field('unseen_constructed_H_no_RNA',2,shift=5.)).tolist()))
"""
    guard();child=subprocess.run([sys.executable,'-c',code],input=serialized.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT,timeout=max(1.,180-(time.monotonic()-started)))
    if child.returncode:raise RuntimeError('fresh process: '+child.stderr.decode(errors='replace')[-2000:])
    child_prediction=torch.tensor(json.loads(child.stdout),dtype=torch.float64)
    ck('profiled two-route weights-only FRESH PROCESS unseen H equality',torch.equal(snapshot.predict(query),child_prediction))
    # Force deadline AFTER a returned trial refit, before commit. Old head and
    # both original starts must be retained atomically, not trial frontend only.
    def deadline_on_returned_trial():
        guard();frame=__import__('inspect').currentframe().f_back
        if frame.f_code.co_name=='refit' and frame.f_locals.get('warm') is not None and 'result' in frame.f_locals:
            raise TimeoutError('constructed deadline after returned trial refit')
    stopped=S.fit_profiled_native(fields,contract,shared,aux,mode='DIRECT_NATIVE_TWO_ROUTES',spec=profiled_spec,guard=deadline_on_returned_trial)
    result['deadline_rollback_profile']=stopped['profile_report']
    ck('expired returned profile proposal never committed',stopped['profile_report']['status'].startswith('BUDGET_STOPPED') and stopped['profile_report']['head_refit_returned']==2 and stopped['profile_report']['head_refit_committed']==1)
    ck('deadline rollback preserves initial head objective',stopped['report']['objective']==stopped['profile_report']['events'][0]['before'])
    for role in ('teacher_front','native_front'):
        ck('deadline rollback preserves '+role+' original tail',all(torch.equal(stopped['state'][role]['predictor_tensors']['encoder.tail.'+k],v) for k,v in original.items()))
    result['elapsed_seconds']=time.monotonic()-started
    guard()


if __name__=='__main__':
    pins={n:hashlib.sha256((BASE/n).read_bytes()).hexdigest() for n in (
        'd405_staged_native_v040.py','d405_staged_native_v040_check.py',
        'd405_full_h_v039.py','d405_full_h_fit_v039.py','d405_full_h_original14_v039.py',
        'd405_native_certificates_v040.py','d405_fit_only_qualification_v039.py',
        'd405_conditional_gate_solver_v040.py')}
    result=dict(schema='d405.staged_native_constructed_check.v040',status='RUNNING',checks=[],source_pins=pins,
        scope='CPU bounded constructed full197 roles/counts plus verified ORIGINAL14; no real prefix/count/held data or real fitting/card release',
        scientific_goals='BOTH ACTIVE_UNPROVEN',prior_complete_source_commit='3f22565',legacy_fixed_source_commit='1103cc4')
    try:
        main(result);result['status']='PASS_CONSTRUCTED_COMPLETE_OPERATION_ONLY'
    except BaseException as exc:
        result.update(status='FAILED_CONSTRUCTED_SEAM',error=repr(exc),traceback=traceback.format_exc())
    result['source_bytes_unchanged']=all(hashlib.sha256((BASE/n).read_bytes()).hexdigest()==s for n,s in pins.items())
    previous=BASE/'d405_staged_native_v040_result.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        history=old.get('prior_attempts',[])+[{k:old[k] for k in ('status','source_pins','error','checks') if k in old}]
        result['prior_attempts']=[dict({k:v for k,v in a.items() if k!='checks'},check_count=len(a['checks'])) if 'checks'in a else a for a in history]
    (BASE/'d405_staged_native_v040_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
    if not result['status'].startswith('PASS'):raise SystemExit(1)
