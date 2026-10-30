"""Invented conditional-moment oracles and actual ORIGINAL14/full-H conduct.

Execute only after the full-H/solver source owner has frozen its modules.
No real F/H counts/prefixes. Only the authorized original14 helper reads weights.
"""
import base64
import copy
from dataclasses import asdict,replace
from fractions import Fraction
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from work.research_hub_20261016 import d405_conditional_moment_v039 as C
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016 import d405_full_native_solver_v039 as S
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
from work.research_hub_20261016.d405_joint_teacher_model import ModelConfig
from work.research_hub_20261016.d405_pgf_gmm_v039 import WeightingSpec

HERE=Path(__file__).resolve().parent
RESULT=HERE/'d405_conditional_moment_v039_result.json'
MD=HERE/'d405_conditional_moment_v039_result.md'
# Source owner/root confirmed this exact freeze before independent execution.
PINS={
    'd405_full_h_v039.py':'499e5f5b3036996aa306dd4b7d87b34634a25fcf52438a74edda55d7fe933bcb',
    'd405_full_h_fit_v039.py':'0a173fbccd5ade1e4d244bd16b39779106175c4a94d8b9d5185047b606671590',
    'd405_full_native_solver_v039.py':'004a9f4cfd6a7db1fe71a4715724b3e763826adeee310316042b2558ab3f5cfa',
}


def molecule_target(counts,subset,order):
    # Independent ordered molecule identities, not S-count falling products.
    tokens=[g for g,y in enumerate(counts) for _ in range(int(y))]
    tuples=list(itertools.permutations(range(len(tokens)),order))
    return sum(all(tokens[i] in subset for i in indices) for indices in tuples)/len(tuples)


def field(name,n,shift):
    shape=(n,197,768);x=torch.arange(n*197*768,dtype=torch.float32).reshape(shape)
    roles=dict(local=torch.sin(x*.009+shift)*.2,context=torch.cos(x*.013+shift)*.25,
               weights=torch.ones(n,196,dtype=torch.float64),
               geometry=torch.stack((torch.ones(n,dtype=torch.float64),torch.full((n,),.9,dtype=torch.float64)),1),
               rgb=torch.arange(n*6,dtype=torch.float64).reshape(n,6)/(n*60)+.1)
    ids=tuple(f'{name}_{i}' for i in range(n))
    recipe=dict(frozen_prefix_identity=H.ORIGINAL_PREFIX_IDENTITY,prefix_boundary='complete197_before_block11',
                layout='CLS_then_row_major14x14',fixture='CONSTRUCTED_CONDITIONAL_MOMENT_ONLY')
    provider=H.TensorRoleProvider(roles,recipe=recipe,support_ids=ids)
    positions=torch.stack((torch.arange(n,dtype=torch.float64),torch.arange(n,dtype=torch.float64)%3),1)
    return H.FullHField(name,ids,positions,provider)


def fixture():
    panel=('B0','a3','a7','B1','a0','a6','a2','B2','a5','a1','a4')
    auxiliary=tuple(f'a{i}' for i in range(8))
    auxrows=[[[0]*8,[1,0,0,0,0,0,0,0],[0,2,0,0,0,0,0,0],[1,1,1,0,0,0,0,0],
              [3,0,0,0,0,float('nan'),0,0]],
             [[0,0,0,3,0,0,0,0],[1,1,0,0,0,0,2,0],[0,0,0,0,0,0,0,2]]]
    fields=[]
    for j,rows in enumerate(auxrows):
        h=field(f'conditional_source{j}',len(rows)+1,j+.3)
        matrix=[]
        for i,row in enumerate(rows):
            values={f'a{g}':float(y) for g,y in enumerate(row)}
            values.update(B0=float(i%3),B1=float((i+j+1)%4),B2=float(2+(i%2)))
            matrix.append([values[g] for g in panel])
        matrix.append([float('nan')]*len(panel))
        y=torch.tensor(matrix,dtype=torch.float64)
        fields.append(F.FullTrainingField(h,f'conditional_patient{j}',panel,y,torch.isfinite(y),dict(scope='invented conditional directional moments')))
    identity='full197:'+H.plain_hash(fields[0].h.provider.recipe)
    contract=F.FullPartitionContract(panel,identity,tuple(t.source_id for t in fields),('conditional_excluded',),'invented independent source grouping')
    return tuple(fields),contract,auxiliary


def independent_objective(model,teacher,fields,bank,weighting,spec):
    sources=sorted({t.source_id for t in fields})
    counts={s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    rows={s:sum(len(t.counts) for t in fields if t.source_id==s) for s in sources}
    native=model.A.new_zeros(());moment=native.clone()
    for t in fields:
        f=model.gate_logprob(t.h).exp();pred=f@model.A.T
        native+=((pred[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*counts[t.source_id])
        means=f@teacher.C[teacher.sources.index(t.source_id)].T
        a_indices=[t.panel.index(g) for g in bank['auxiliary']]
        for block in weighting['source_blocks'][t.source_id]:
            residual=[]
            for i in range(len(t.counts)):
                rr=[]
                complete=all(bool(t.observed[i,g]) for g in a_indices)
                ys=[int(t.counts[i,g]) for g in a_indices] if complete else []
                for p in block['indices']:
                    probe=bank['probes'][p]
                    if complete and sum(ys)>=probe['order']:
                        target=molecule_target(ys,set(probe['indices']),probe['order'])
                        rr.append(means[i,p]-target)
                    else:
                        rr.append(means[i,p]*0.)
                residual.append(torch.stack(rr))
            residual=torch.stack(residual)
            moment+=torch.einsum('ni,ij,nj->',residual,block['omega'],residual)/(len(sources)*3*rows[t.source_id]*len(block['indices']))
    lamA=S.effective_A_penalty(spec,len(model.panel));lamH=S.effective_encoder_penalty(spec)
    penalty=lamA*model.A.square().sum()+lamH*sum(p.to(torch.float64).square().sum() for name,p in model.named_parameters() if name!='A')+spec.private_penalty*teacher.C.square().mean()
    return native+spec.pgf_weight*moment+penalty


def plain(value):
    if isinstance(value,torch.Tensor):
        t=value.detach().cpu().contiguous()
        return dict(shape=list(t.shape),dtype=str(t.dtype),
                    sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),
                    scope='numeric/private tensor fingerprint only; no model weights in tracked check receipt')
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def main(receipt):
    torch.set_num_threads(1);started=time.perf_counter()
    def phase(name):
        receipt['phase']=name;print(json.dumps(dict(phase=name,pid=os.getpid(),seconds=time.perf_counter()-started)),flush=True)
    def ck(name,condition,detail=None):
        if time.perf_counter()-started>240:raise RuntimeError('240s invented interface cap exceeded')
        if not bool(condition):raise AssertionError(name+': '+str(detail))
        receipt['checks'].append(dict(name=name,passed=True,detail=plain(detail)))
    def close(a,b,tol=1e-9):
        return torch.allclose(torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(b,dtype=torch.float64),atol=tol,rtol=tol)
    def rejects(name,fn):
        try:fn()
        except (ValueError,RuntimeError,TypeError):ck(name,True)
        else:ck(name,False)
    for name,pin in PINS.items():ck('frozen dependency '+name,receipt['source_pins'][name]==pin)
    fields,contract,aux=fixture()
    bank=C.fixed_direction_bank(aux)
    ck('same A8 deterministic64directions and192actual targets',len(bank['directions'])==64 and len(bank['probes'])==192 and bank==C.fixed_direction_bank(aux) and bank['auxiliary']==list(aux))
    ck('all singletons pairs and no constant full direction',all([i] in bank['directions'] for i in range(8)) and all(list(ix) in bank['directions'] for ix in itertools.combinations(range(8),2)) and all(0<len(ix)<8 for ix in bank['directions']))
    targets={t.h.field_id:C.conditional_targets(t,bank) for t in fields}
    for t in fields:
        values,mask=targets[t.h.field_id]
        ai=[t.panel.index(g) for g in aux]
        expected=torch.zeros_like(mask)
        errors=[]
        for i in range(len(t.counts)):
            complete=all(bool(t.observed[i,g]) for g in ai)
            yy=[int(t.counts[i,g]) for g in ai] if complete else []
            for p,probe in enumerate(bank['probes']):
                valid=complete and sum(yy)>=probe['order'];expected[i,p]=valid
                if valid:
                    errors.append(abs(float(values[i,p])-molecule_target(yy,set(probe['indices']),probe['order'])))
        ck('ordered molecule enumeration '+t.h.field_id,max(errors)<1e-12,dict(max_error=max(errors),scalar_targets_compared=len(errors)))
        ck('full A order eligibility N0 masks and boundedness '+t.h.field_id,torch.equal(mask,expected) and bool(torch.isnan(values[~mask]).all()) and bool(((values[mask]>=0)&(values[mask]<=1)).all()))
    bigS,bigN=10**12,3*10**12
    actual=C.falling_ratio(torch.tensor([float(bigS)],dtype=torch.float64),torch.tensor([float(bigN)],dtype=torch.float64),3)
    exact=float(Fraction(bigS*(bigS-1)*(bigS-2),bigN*(bigN-1)*(bigN-2)))
    ck('large-count stable product agrees exact integer rational',abs(float(actual)-exact)<1e-16)
    # Independent categorical molecule population, no latent state supplied.
    pi=(.2,.3,.5);expectations=[0.,0.,0.]
    for sequence in itertools.product(range(3),repeat=3):
        probability=math.prod(pi[g] for g in sequence)
        yy=[sequence.count(g) for g in range(3)]
        for order in (1,2,3):expectations[order-1]+=probability*molecule_target(yy,{0,2},order)
    ck('without-replacement conditional moment population identity',all(abs(value-.7**order)<1e-12 for order,value in enumerate(expectations,1)))
    rejects('budget cannot silently discard singleton pair information',lambda:C.fixed_direction_bank(aux,C.DirectionSpec(maximum_directions=8)))
    phase('real_original14_plus_constructed_full197_only')
    if not torch.cuda.is_available():raise RuntimeError('explicit fixture cuda:0 unavailable; no silent fallback')
    receipt['runtime']=dict(torch=torch.__version__,device='cuda:0',gpu=torch.cuda.get_device_name(0),
                            cuda_free_total_bytes=list(torch.cuda.mem_get_info(0)))
    torch.cuda.reset_peak_memory_stats(0)
    original,origin,read_receipt=load_original14();receipt['original14_receipt']=read_receipt
    hconfig=H.FullHConfig(representation=2,unit_batch=2,checkpoint_tail=True,tail_trainable=True,allow_constructed=True,device='cuda:0')
    shared=F.make_shared_front(fields,contract,original,origin,config=hconfig,seed=405)
    spec=S.FullFitSpec(initializer_steps=1,outer_steps=1,inner_steps=1,backtracks=2,initial_step=.0001,
                      native_solver='batched',native_gene_block=4,native_row_block=2,native_qp_steps=6,
                      native_A_penalty=.01,encoder_penalty=.000001,native_A_normalization='per_output')
    receipt['fit_spec']=asdict(spec)
    phase('actual_generic_conditional_moment_warm')
    warm=C.make_warm_start(fields,contract,shared,aux,config=ModelConfig(K=2),spec=spec)
    receipt['warm_report']=plain(warm['report'])
    ck('actual full conditional warm native batched head and192targets',warm['report']['targets']==192 and warm['report']['directions']==64 and warm['report']['initializer_steps']==1 and warm['report']['native_head']['kind']=='batched_masked_native_A_projected_NNLS' and warm['report']['final_objective']<=warm['report']['initial_objective'])
    model,teacher,bank=C.restore_warm(warm,fields,contract)
    ck('generic predictor has no programme hypercube decoder',warm['prediction_state']['kind']=='native_pgf' and warm['prediction_state']['auxiliary'] is None and not hasattr(model,'U') and not hasattr(model,'configurations'))
    w,tt=C.make_weighting(fields,contract,bank,WeightingSpec())
    expected=independent_objective(model,teacher,fields,bank,w,spec)
    actual=C.full_objective(model,teacher,fields,tt,w,spec)
    ck('independent all-panel native conditional quadratic penalties',close(actual,expected,1e-8),dict(actual=float(actual),reference=float(expected)))
    params=tuple(model.parameters())+tuple(teacher.parameters())
    ga=torch.autograd.grad(actual,params,allow_unused=True)
    ge=torch.autograd.grad(expected,params,allow_unused=True)
    errors=[float((a-b).double().norm()/b.double().norm().clamp_min(1e-10)) for a,b in zip(ga,ge) if a is not None and b is not None]
    ck('independent complete frontend A C objective gradient',all((a is None)==(b is None) for a,b in zip(ga,ge)) and max(errors)<1e-4,dict(max_relative_error=max(errors)))
    ck('source order precision fixed SPD with actual eligible fallback',all(not b['omega'].requires_grad and bool(torch.linalg.eigvalsh(b['omega']).min()>0) and close(torch.trace(b['omega']),len(b['indices'])) for bs in w['source_blocks'].values() for b in bs) and any(b['report']['fallback'] is not None for bs in w['source_blocks'].values() for b in bs))
    wdiag,_=C.make_weighting(fields,contract,bank,WeightingSpec(mode='diagonal'))
    wgamma,_=C.make_weighting(fields,contract,bank,WeightingSpec(shrinkage=1.))
    ck('fullgamma1 exactly diagonal with same moment masks',all(torch.equal(a['omega'],b['omega']) for source in contract.fitting_sources for a,b in zip(wdiag['source_blocks'][source],wgamma['source_blocks'][source])))
    changed={name:(values.clone(),mask.clone()) for name,(values,mask) in tt.items()}
    for values,mask in changed.values():values[~mask]=float('inf')
    ck('unobserved moment sentinel never enters arithmetic',close(C.full_objective(model,teacher,fields,tt,w,spec),C.full_objective(model,teacher,fields,changed,w,spec)))
    ck('declared per-output independent native and encoder penalties',S.effective_A_penalty(spec,len(contract.panel))==spec.native_A_penalty/len(contract.panel) and S.effective_encoder_penalty(spec)==spec.encoder_penalty)
    restored=C.restore_warm(warm,fields,contract)
    ck('weight modes share exact initialized full front A C',all(torch.equal(value,restored[0].state_dict()[name]) for name,value in model.state_dict().items()) and torch.equal(teacher.C,restored[1].C))
    phase('actual_full_identity_diagonal_continuations')
    results=[]
    for mode in ('full','identity','diagonal'):
        results.append(C.fit_conditional_moment(fields,contract,warm=warm,spec=spec,weighting_spec=WeightingSpec(mode=mode)))
    receipt['mode_reports']={mode:plain(result['report']) for mode,result in zip(('full','identity','diagonal'),results)}
    ck('actual all-panel finite continuation original composite guards',all(r['report']['final_objective']<=r['report']['initial_objective'] and r['report']['events'][0]['native_head']['kind']=='batched_masked_native_A_projected_NNLS' for r in results))
    ck('native solver covers every original panel gene with observed masks',all(sum(block['stop']-block['begin'] for block in r['report']['events'][0]['native_head']['blocks'])==len(contract.panel) for r in results))
    ck('shared warm and fixed precision not refitted by continuation',warm['signature']==C._warm_signature(warm) and all(torch.equal(b['omega'],results[0]['report']['private_training_state']['weighting']['source_blocks'][source][j]['omega']) for source,blocks in w['source_blocks'].items() for j,b in enumerate(blocks)))
    bad=list(fields);v=fields[0].counts.clone();v[0,0]+=1;bad[0]=replace(fields[0],counts=v)
    rejects('actual changed RNA count signature rejects warm',lambda:C.restore_warm(warm,bad,contract))
    rejects('held source cannot enter weighting',lambda:C.make_weighting(fields,replace(contract,fitting_sources=('conditional_patient0','conditional_excluded')),bank))
    phase('native_predictor_artifact_and_new_fullH_query')
    newh=field('new_H_only',2,4.)
    selected=(results[0],results[1])
    predictions=[H.predict_from_state(r['prediction_state'],newh) for r in selected]
    ck('same original full native output panel no target N input',all(tuple(p.shape)==(2,len(contract.panel)) and bool(torch.isfinite(p).all()) and bool((p>=0).all()) for p in predictions))
    ck('C Omega targets discarded from prediction artifact',all(r['prediction_state']['kind']=='native_pgf' and not any(name.startswith('C') for name in r['prediction_state']['predictor_tensors']) and 'private_training_state' not in r['prediction_state'] for r in selected))
    payload=dict(states=[r['prediction_state'] for r in selected],raw=dict(name=newh.field_id,ids=list(newh.support_ids),positions=newh.positions,recipe=newh.provider.recipe,roles=newh.provider.values))
    payload['states'][1]=dict(payload['states'][1],original_tail_tensors=payload['states'][0]['original_tail_tensors'])
    buf=io.BytesIO();torch.save(payload,buf)
    child="""import sys,io,base64,json,torch
from work.research_hub_20261016.d405_full_h_v039 import TensorRoleProvider,FullHField,predict_from_state
torch.set_num_threads(1)
p=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
r=p['raw'];ids=tuple(r['ids'])
h=FullHField(r['name'],ids,r['positions'],TensorRoleProvider(r['roles'],recipe=r['recipe'],support_ids=ids))
print(json.dumps([predict_from_state(s,h).tolist() for s in p['states']]))
"""
    process=subprocess.Popen([sys.executable,'-c',child],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=HERE.parents[1]);receipt['child_pid']=process.pid
    stdout,stderr=process.communicate(base64.b64encode(buf.getvalue()).decode(),timeout=90)
    loaded=json.loads(stdout) if process.returncode==0 else []
    ck('fresh process weights-only full identity reference query without RNA total',process.returncode==0 and len(loaded)==2 and all(close(a,torch.tensor(b,dtype=torch.float64),1e-9) for a,b in zip(predictions,loaded)),stderr[-1000:] or None)
    receipt['CUDA_fixture_peak_allocated_bytes']=torch.cuda.max_memory_allocated(0)
    receipt['CUDA_fixture_peak_reserved_bytes']=torch.cuda.max_memory_reserved(0)
    receipt['compute_seconds']=time.perf_counter()-started
    receipt['source_pins_after']={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in PINS}
    ck('source dependencies stayed frozen during check',all(receipt['source_pins_after'][name]==pin for name,pin in PINS.items()))


if __name__=='__main__':
    receipt=dict(schema='d405.conditional_moment.independent_check.v039',checks=[],pid=os.getpid(),
        source_pins={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [*PINS,Path(C.__file__).name,Path(__file__).name]},
        scope='only invented A8 count/full197 fields plus actual bounded original14; no F/H numeric data or real fit/ranking/resource admission',
        teacher_feature_count='64directions x3orders =192 targets, NOT64probes and NOT equal feature count to legacy64PGF',scientific_goal_status='both UNPROVEN')
    try:main(receipt);receipt['passed']=True
    except Exception:receipt['passed']=False;receipt['failure']=traceback.format_exc()
    prior=json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    prior['attempts'].append(receipt);prior['latest_passed']=receipt['passed']
    RESULT.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    MD.write_text('# Conditional-moment independent constructed interface check\n\n'+f"Latest {'PASS' if receipt['passed'] else 'FAIL'}, {len(receipt['checks'])} passed properties; attempts{len(prior['attempts'])}.\n\n"+'Uses64directions x3orders =192 ACTUAL targets, explicitly more teacher features than legacy64PGF. Ordered-molecule oracles settle without-replacement targets, masks/N0 and large-count stability. The actual full197/original14 warm, fixed covariance/identity/diagonal continuation, all-panel batched native head and saved new-H query are construction evidence only. No programme geometry, real F/H numeric inputs, scientific ranking, full-data resource admission or20% result.\n',encoding='utf-8')
    print(json.dumps(dict(passed=receipt['passed'],checks=len(receipt['checks']),phase=receipt.get('phase'),failure=receipt.get('failure')),indent=2),flush=True)
    sys.exit(0 if receipt['passed'] else 1)
