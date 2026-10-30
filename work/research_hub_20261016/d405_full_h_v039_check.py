"""Original14 + CONSTRUCTED full197 whole-operation interface check.

No real prefix/count/held values. Only the explicit original14 helper reads
existing ancestral weights. Its fresh verification receipt is retained here.
Owns only this checker and its result JSON/MD; every failed attempt is retained.
"""
import base64
import copy
from dataclasses import asdict,replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
from work.research_hub_20261016.d405_overlap_initialization_v039 import SpectralSpec
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig
from work.research_hub_20261016.d405_overlap_fit_v039 import OverlapFitSpec
from work.research_hub_20261016.d405_joint_teacher_fit import FitSpec
from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
from work.research_hub_20261016.d405_pgf_gmm_v039 import WeightingSpec

HERE=Path(__file__).resolve().parent
RESULT=HERE/'d405_full_h_v039_result.json'
MD=HERE/'d405_full_h_v039_result.md'
PINS={'d405_full_h_v039.py':'499e5f5b3036996aa306dd4b7d87b34634a25fcf52438a74edda55d7fe933bcb',
      'd405_full_h_fit_v039.py':'c68f0261b6bf18ff25cb6924cfa97181f35cbfa828ec9912631dc84cbe203bee'}


def raw_field(name,n,shift=0):
    shape=(n,197,768)
    indices=torch.arange(n*197*768,dtype=torch.float32).reshape(shape)
    roles=dict(local=torch.sin(indices*.007+shift)*.2,
               context=torch.cos(indices*.011+shift*.3)*.3,
               weights=(1.+torch.arange(n*196,dtype=torch.float64).reshape(n,196)%5)/5.,
               geometry=torch.stack((torch.ones(n,dtype=torch.float64),torch.full((n,),.9,dtype=torch.float64)),1),
               rgb=torch.arange(n*6,dtype=torch.float64).reshape(n,6)/(n*60)+.1)
    ids=tuple(f'{name}_{i}' for i in range(n))
    recipe=dict(frozen_prefix_identity=H.ORIGINAL_PREFIX_IDENTITY,prefix_boundary='complete197_before_block11',
                layout='CLS_then_row_major14x14',fixture='CONSTRUCTED_NOT_ORIGINAL_IMAGE_PREFIX')
    provider=H.TensorRoleProvider(roles,recipe=recipe,support_ids=ids)
    pos=torch.stack((torch.arange(n,dtype=torch.float64),torch.arange(n,dtype=torch.float64)%3),1)
    return H.FullHField(name,ids,pos,provider)


def fixture():
    # Source-equal average exactly equals .5Bin(3,.25)+.5Bin(3,.75).
    # Frequencies differ by source (8 versus16 rows), avoiding spot-iid weighting.
    panel=('B','aux1','aux0');aux=('aux0','aux1');fields=[]
    for j,frequency in enumerate(((1,3,2,2),(5,3,5,3))):
        rows=[]
        for first,count in enumerate(frequency):
            rows.extend([[1.+((first+r)%3),3.-first,float(first)] for r in range(count)])
        if j==0:
            rows.append([2.,float('nan'),2.])  # partial A: native yes, teacher no
        n=len(rows)+1  # complete raw H node with absent count row
        h=raw_field(f'constructed_source{j}',n,j+.2)
        values=torch.tensor(rows,dtype=torch.float64)
        order=list(range(len(rows)))[::-1]
        cp=('aux0','B','aux1');columns=[2,0,1]
        values=values[order][:,columns]
        field=F.FullTrainingField.align_counts(h,f'constructed_patient{j}',panel,
             [h.support_ids[i] for i in order],cp,values,torch.isfinite(values),
             dict(scope='invented exact quadrature and masks only'))
        fields.append(field)
    identity='full197:'+H.plain_hash(fields[0].h.provider.recipe)
    contract=F.FullPartitionContract(panel,identity,tuple(t.source_id for t in fields),('constructed_excluded',),'invented patient/source groups')
    return tuple(fields),contract,aux


def plain(value):
    if isinstance(value,torch.Tensor):
        return value.detach().tolist()
    if isinstance(value,dict):
        return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [plain(v) for v in value]
    return value


def main(receipt):
    torch.set_num_threads(1)
    started=time.perf_counter()
    def phase(name):
        receipt['phase']=name
        print(json.dumps(dict(phase=name,pid=os.getpid(),seconds=time.perf_counter()-started)),flush=True)
    def ck(name,condition,detail=None):
        if time.perf_counter()-started>300:
            raise RuntimeError('300s constructed full-interface computation cap exceeded')
        if not bool(condition):
            raise AssertionError(name+': '+str(detail))
        receipt['checks'].append(dict(name=name,passed=True,detail=plain(detail)))
    def close(a,b,tol=1e-8):
        return torch.allclose(torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(b,dtype=torch.float64),atol=tol,rtol=tol)
    def rejects(name,fn):
        try:
            fn()
        except (ValueError,RuntimeError,TypeError):
            ck(name,True)
        else:
            ck(name,False)
    for name,pin in PINS.items():
        ck('frozen source '+name,receipt['source_pins'][name]==pin)
    if not torch.cuda.is_available():
        raise RuntimeError('explicit constructed fixture cuda:0 unavailable; no silent CPU/AMP fallback')
    receipt['runtime']=dict(torch=torch.__version__,device='cuda:0',name=torch.cuda.get_device_name(0),
                            cuda_free_total_bytes=list(torch.cuda.mem_get_info(0)))
    torch.cuda.reset_peak_memory_stats(0)
    phase('explicit_original14_only_read')
    original,origin,read_receipt=load_original14()
    receipt['original14_receipt']=read_receipt
    ck('actual original14 material identity verified',read_receipt['selected_members']==14 and H.tail_state_identity(original)==H.OriginalTailProvenance.from_dict(origin).initial_tail_identity)
    fields,contract,aux=fixture()
    cfg=H.FullHConfig(representation=3,unit_batch=4,checkpoint_tail=True,tail_trainable=True,
                      allow_constructed=True,device='cuda:0')
    receipt['full_config']=asdict(cfg)
    phase('actual_full_input_shared_initial_normalization')
    shared=F.make_shared_front(fields,contract,original,origin,config=cfg,seed=405)
    ck('all H nodes missing and partial counts retained',len(fields[0].h.support_ids)==10 and len(fields[1].h.support_ids)==17 and not bool(fields[0].observed[-1].any()) and not bool(fields[1].observed[-1].any()) and not bool(fields[0].observed[-2,1]) and float(fields[0].counts[0,2])==0.)
    with torch.no_grad():
        x=[shared['front'].derived(t.h) for t in fields]
    expected_mean=sum(v.mean(0) for v in x)/2
    expected_second=sum((v*v).mean(0) for v in x)/2
    expected_scale=(expected_second-expected_mean**2).clamp_min(cfg.scaler_floor**2).sqrt()
    ck('actual source-equal initial-tail2312 normalization on full H',all(tuple(v.shape)==(len(t.h.support_ids),2312) for v,t in zip(x,fields)) and close(shared['front'].derived_mean,expected_mean,1e-10) and close(shared['front'].derived_scale,expected_scale,1e-9))
    ck('normalizer fitting boundary exact field signatures',shared['front'].scaler_fitting_fields==tuple(t.h.field_id for t in fields) and shared['front'].scaler_fitting_raw_signatures==tuple(t.h.signature() for t in fields))
    changed=copy.copy(shared);changed['front']=copy.deepcopy(shared['front'])
    with torch.no_grad():
        changed['front'].projection.bias[0]+=.01
    rejects('shared frontend changed after sealing rejected',lambda:F._clone_front(changed,fields,contract))
    del changed,x
    phase('checkpoint_functional_tail_gradient')
    front=F._clone_front(shared,fields,contract)
    params=tuple(p for p in front.parameters() if p.requires_grad)
    score=(front(fields[0].h).exp()*torch.tensor([.2,-.7,.9],dtype=torch.float64)).sum()
    checkpoint_grad=torch.autograd.grad(score,params,allow_unused=True)
    front.full_config=replace(cfg,checkpoint_tail=False)
    score2=(front(fields[0].h).exp()*torch.tensor([.2,-.7,.9],dtype=torch.float64)).sum()
    direct_grad=torch.autograd.grad(score2,params,allow_unused=True)
    grad_errors=[]
    for a,b in zip(checkpoint_grad,direct_grad):
        if a is None or b is None:
            grad_errors.append(0. if a is None and b is None else float('inf'))
        else:
            grad_errors.append(float((a-b).to(torch.float64).norm()/b.to(torch.float64).norm().clamp_min(1e-12)))
    ck('checkpoint versus direct actual full frontend gradients',max(grad_errors)<2e-5,dict(max_relative_error=max(grad_errors)))
    names=[name for name,p in front.named_parameters() if p.requires_grad]
    ck('complete original tail projection context gradients live and finite',all(g is None or bool(torch.isfinite(g).all()) for g in direct_grad) and all(any(name.startswith(prefix) and g is not None and float(g.abs().max())>0 for name,g in zip(names,direct_grad)) for prefix in ('tail.','projection.','context.')))
    # A non-CLS context-token perturbation must change the late context branch.
    roles={k:v[:1].clone() for k,v in fields[0].h.provider.values.items()}
    tiny=raw_field('tiny_placeholder',1,0)
    def tiny_field(values):
        return H.FullHField('tiny_query',('tiny_0',),torch.zeros(1,2,dtype=torch.float64),
             H.TensorRoleProvider(values,recipe=fields[0].h.provider.recipe,support_ids=('tiny_0',)))
    with torch.no_grad():
        derived1=front.derived(tiny_field(roles))
        roles['context'][0,196,0]+=.5
        derived2=front.derived(tiny_field(roles))
    ck('all197 context tokens participate through shared tail before CLS',torch.equal(derived1[:,:1536],derived2[:,:1536]) and float((derived1[:,1536:2304]-derived2[:,1536:2304]).abs().max())>1e-7)
    del params,checkpoint_grad,direct_grad,score,score2,front,tiny,roles
    phase('actual_cache_dependency_closure')
    bcfg=OverlapConfig(programmes=1,representation=3,gene_block=1,total_upper=20.)
    testmodel=H.FullWalshPredictor(bcfg,contract.panel,aux,F._clone_front(shared,fields,contract))
    original_mean=testmodel.encoder.derived_mean.clone()
    with testmodel.fixed_H_cache(fields):
        with torch.no_grad():
            testmodel.encoder.derived_mean[0]+=.1
        rejects('fixed H cache rejects changed normalizer buffer',lambda:testmodel.maps(fields[0].h))
    with torch.no_grad():
        testmodel.encoder.derived_mean.copy_(original_mean)
    position=fields[0].h.positions.clone()
    with testmodel.fixed_H_cache(fields):
        with torch.no_grad():
            fields[0].h.positions[0,0]+=.01
        rejects('fixed H cache rejects changed raw position version',lambda:testmodel.maps(fields[0].h))
    with torch.no_grad():
        fields[0].h.positions.copy_(position)
    ck('cache unconditionally cleared after contexts',testmodel._H_cache is None and testmodel._H_fields is None)
    del testmodel
    phase('actual_full_spectral_H_nativeB_total_warm')
    ospec=OverlapFitSpec(outer_steps=1,m_steps=1,backtracks=2,initial_step=.0001,native_steps=1,qp_steps=8)
    spectral=SpectralSpec(contractions=3,minimum_rows=8,h_steps=1,b_steps=1,total_steps=1)
    warm=F.make_full_walsh_warm(fields,contract,shared,aux,config=bcfg,spec=ospec,spectral_spec=spectral)
    receipt['walsh_warm_report']=plain(warm['initialization_report'])
    ck('actual FULL typed spectral cube admitted no latent input',warm['initialization_report']['status']=='SPECTRAL_CUBE_ADMITTED')
    ck('full preferred H B GN total warm actually attempted',warm['initialization_report']['actual_h_steps']==1 and warm['initialization_report']['actual_B_passes']==1 and warm['initialization_report']['actual_total_steps']==1 and [e['phase'] for e in warm['initialization_report']['warm_events']]==['full_H_conditional_U_fixed','native_B_GN_QP','full_total_native'])
    flat=F.paired_full_flat_warm(warm)
    wm=H.predictor_from_state(warm['prediction_state']);fm=H.predictor_from_state(flat['prediction_state'])
    ck('actual learned full front and LOW paired with zero HIGH',all(torch.equal(wm.state_dict()[name],fm.state_dict()[name]) for name in wm.state_dict()) and all(torch.equal(wm(t.h),fm(t.h)) for t in fields) and torch.equal(F.full_objective(wm,fields,ospec),F.full_objective(fm,fields,ospec)))
    del wm,fm
    result=F.fit_full_walsh_from_warm(warm,fields,contract,spec=ospec)
    flat_result=F.fit_full_walsh_from_warm(flat,fields,contract,spec=ospec)
    receipt['walsh_continuation']=plain(result['report'])
    receipt['flat_continuation']=plain(flat_result['report'])
    ck('actual full preferred and paired continuation finite objectives',all(r['report']['final_objective']<=r['report']['initial_objective'] for r in (result,flat_result)))
    phase('actual_P2_full_front_HIGH_comparison_seam')
    p2warm=F.make_full_walsh_warm(fields,contract,shared,aux,config=replace(bcfg,programmes=2),spec=ospec,spectral_spec=spectral)
    p2flat=F.paired_full_flat_warm(p2warm)
    pm=H.predictor_from_state(p2warm['prediction_state']);pf=H.predictor_from_state(p2flat['prediction_state'])
    ck('P2 full-input rank-unsupported fallback pairs actual zero HIGH',p2warm['initialization_report']['status']=='SEEDED_FALLBACK' and p2warm['initialization_report']['reason']=='spectral_P_rank_or_auxiliary_cap_unsupported' and pf.Dr==1 and pf.Dp==0 and all(torch.equal(pm(t.h),pf(t.h)) for t in fields) and torch.equal(F.full_objective(pm,fields,ospec),F.full_objective(pf,fields,ospec)))
    with torch.no_grad():
        before=pf(fields[0].h)
        pf.flat_lograte.fill_(.15)
        after=pf(fields[0].h)
    ck('actual full-H HIGH response can change B while preserving A',torch.equal(before[:,list(pf.A)],after[:,list(pf.A)]) and not torch.equal(before[:,list(pf.B)],after[:,list(pf.B)]))
    del pm,pf
    p2_result=F.fit_full_walsh_from_warm(p2warm,fields,contract,spec=ospec)
    p2_flat_result=F.fit_full_walsh_from_warm(p2flat,fields,contract,spec=ospec)
    receipt['P2_continuations']=[plain(r['report']) for r in (p2_result,p2_flat_result)]
    ck('actual full-H P2 pooled HIGH GN continuations preserve full objectives',all(r['report']['final_objective']<=r['report']['initial_objective'] for r in (p2_result,p2_flat_result)) and [next(e['dimension'] for e in r['report']['events'] if e.get('phase')=='native_B_GN_QP') for r in (p2_result,p2_flat_result)]==[3,4])
    phase('actual_full_PGF_shared_warm_and_fixed_covariance_modes')
    pspec=FitSpec(initializer_steps=1,outer_steps=1,inner_steps=1,backtracks=2,initial_step=.0001,gradient_cap=2.,nnls_sweeps=8,maximum_probes=6)
    pconfig=ModelConfig(K=3,L=2)
    pgf_warm=F.make_full_pgf_warm(fields,contract,shared,config=pconfig,spec=pspec)
    receipt['PGF_warm_report']=plain(pgf_warm['initialization_report'])
    ck('actual full PGF initializer steps and native head executed',pgf_warm['initialization_report']['initializer_steps']==1 and len(pgf_warm['initialization_report']['trace'])==1 and 'native_head' in pgf_warm['initialization_report'])
    trace=pgf_warm['initialization_report']['trace'][0]
    ck('configured common PGF gradient cap honored',trace['gradient_factor']<=1. and close(trace['gradient_factor'],min(1.,pspec.gradient_cap/max(trace['gradient_norm'],1e-300)),1e-12))
    restored=[F._restore_full_pgf_warm(pgf_warm,fields,contract) for _ in range(3)]
    ck('full diagonal identity restore SAME full front A C bank',all(all(torch.equal(restored[0][0].state_dict()[name],entry[0].state_dict()[name]) for name in restored[0][0].state_dict()) and torch.equal(restored[0][1].C,entry[1].C) and restored[0][2]==entry[2] for entry in restored[1:]))
    del restored
    pgf_results=[]
    for mode in ('full','diagonal','identity'):
        pgf_results.append(F.fit_full_pgf(fields,contract,warm=pgf_warm,spec=pspec,weighting_spec=WeightingSpec(mode=mode)))
    receipt['PGF_modes']={mode:dict(initial=r['report']['initial_objective'],final=r['report']['final_objective'],teaching=r['report']['teaching_scope']) for mode,r in zip(('full','diagonal','identity'),pgf_results)}
    ck('actual three covariance references full input finite objectives',all(r['report']['final_objective']<=r['report']['initial_objective'] and r['report']['teaching_scope']=='FULL_PGF_TEACHING' for r in pgf_results))
    warm_native=F.fit_full_pgf(fields,contract,warm=pgf_warm,spec=pspec,native_only=True)
    clean_native=F.fit_full_native(fields,contract,shared,config=pconfig,spec=pspec)
    ck('warmstart-only and clean native controls have honest distinct history',warm_native['report']['teaching_scope']=='WARMSTART_ONLY_TEACHING' and clean_native['report']['teaching_scope']=='CLEAN_NATIVE_NO_PGF_WARM' and clean_native['report']['initialization']['PGF_steps']==0)
    phase('saved_learned_vs_original14_and_new_fullH_query')
    state=result['prediction_state']
    ck('original14 ancestor identity separated from bounded learned tail',H.tail_state_identity(state['original_tail_tensors'])==read_receipt['initial_tail_identity'] and all(bool((state['predictor_tensors']['encoder.tail.'+name]-tensor).abs().max()<=cfg.tail_delta_bound+1e-7) for name,tensor in original.items()))
    newh=raw_field('new_constructed_H',2,4.)
    selected=(p2_flat_result,pgf_results[0])
    predictions=[H.predict_from_state(r['prediction_state'],newh) for r in selected]
    ck('full context before query slicing from saved state',all(close(H.predict_from_state(r['prediction_state'],newh,(newh.support_ids[1],)),pred[1:2],1e-9) for r,pred in zip(selected,predictions)))
    ck('artifacts exclude fitting providers RNA teachers and totals',all('provider' not in r['prediction_state'] and 'counts' not in r['prediction_state'] and 'C' not in r['prediction_state']['predictor_tensors'] for r in selected))
    payload=dict(states=[r['prediction_state'] for r in selected],raw=dict(field_id=newh.field_id,support_ids=list(newh.support_ids),positions=newh.positions,roles=newh.provider.values,recipe=newh.provider.recipe))
    # Deduplicate only IDENTICAL original ancestor storage in the wire payload;
    # learned tail/frontend/body tensors stay distinct and are independently read.
    payload['states'][1]=dict(payload['states'][1],original_tail_tensors=payload['states'][0]['original_tail_tensors'])
    buffer=io.BytesIO();torch.save(payload,buffer)
    child="""import sys,base64,io,json,torch
from work.research_hub_20261016.d405_full_h_v039 import FullHField,TensorRoleProvider,predict_from_state
torch.set_num_threads(1)
p=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
r=p['raw'];ids=tuple(r['support_ids'])
h=FullHField(r['field_id'],ids,r['positions'],TensorRoleProvider(r['roles'],recipe=r['recipe'],support_ids=ids))
print(json.dumps([predict_from_state(s,h).tolist() for s in p['states']]))
"""
    process=subprocess.Popen([sys.executable,'-c',child],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=HERE.parents[1])
    receipt['fresh_query_child_pid']=process.pid
    stdout,stderr=process.communicate(base64.b64encode(buffer.getvalue()).decode(),timeout=90)
    loaded=json.loads(stdout) if process.returncode==0 else []
    ck('fresh process weights-only HIGH-Walsh and PGF full query without fitting provider RNA',process.returncode==0 and len(loaded)==2 and all(close(pred,torch.tensor(value,dtype=torch.float64),1e-9) for pred,value in zip(predictions,loaded)),stderr[-1500:] or None)
    receipt['cuda_fixture_peak_allocated_bytes']=torch.cuda.max_memory_allocated(0)
    receipt['cuda_fixture_peak_reserved_bytes']=torch.cuda.max_memory_reserved(0)
    receipt['compute_seconds']=time.perf_counter()-started
    receipt['source_pins_after']={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in PINS}
    ck('execution sources unchanged through constructed check',all(receipt['source_pins_after'][name]==pin for name,pin in PINS.items()))


if __name__=='__main__':
    receipt=dict(schema='d405.full197.independent_constructed_check.v039',checks=[],pid=os.getpid(),
      source_pins={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [*PINS,Path(__file__).name,'d405_full_h_original14_v039.py']},
      scope='actual original14 material+constructed full raw197 roles/counts only; no F/H numerical arrays, held RNA, scientific fit/rank or hardware admission',scientific_goal_status='both UNPROVEN')
    try:
        main(receipt);receipt['passed']=True
    except Exception:
        receipt['passed']=False;receipt['failure']=traceback.format_exc()
    prior=json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    prior['attempts'].append(receipt);prior['latest_passed']=receipt['passed']
    RESULT.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    MD.write_text('# Full197 constructed whole-interface check\n\n'+f"Latest {'PASS' if receipt['passed'] else 'FAIL'}, {len(receipt['checks'])} passed properties, {len(prior['attempts'])} retained attempts.\n\n"+'Uses actual verified ORIGINAL14 and explicitly constructed local/context197 roles, never original F/H numeric prefixes or real RNA. Actual full normalization, checkpoint/frontend gradients, cache guards, P1 admitted preferred warm/continuation, P2 genuine HIGH seeded-fallback comparison, PGF shared warm/modes and weights-only fresh-process HIGH-Walsh/PGF new-H query are checked. The P2 two-gene auxiliary block is honestly rank-unsupported for its spectralK4 initializer; its fallback is not renamed a spectral recovery. All phase outcomes and executed pins remain in JSON. Measured CUDA use is fixture-only, not original F/H resource admission. Both scientific goals remain UNPROVEN.\n',encoding='utf-8')
    print(json.dumps(dict(passed=receipt['passed'],checks=len(receipt['checks']),phase=receipt.get('phase'),failure=receipt.get('failure')),indent=2),flush=True)
    sys.exit(0 if receipt['passed'] else 1)
