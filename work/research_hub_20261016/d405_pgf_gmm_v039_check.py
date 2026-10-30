"""Invented independent covariance-PGF full-path conduct; no scientific claim."""
import base64
import copy
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from work.research_hub_20261016 import d405_pgf_gmm_v039 as G
from work.research_hub_20261016 import d405_joint_teacher_fit as F
from work.research_hub_20261016 import d405_joint_teacher_model as M

HERE=Path(__file__).resolve().parent
RESULT=HERE/'d405_pgf_gmm_v039_result.json'
MD=HERE/'d405_pgf_gmm_v039_result.md'
PINS={'d405_joint_teacher_model.py':'f947af59a5ab48c4c875a31aa516f285d522a35843e8a31a271b534ef98b3a67',
      'd405_joint_teacher_fit.py':'f98e948321bd6752a6892228d0f16461445a67044eaa287aee7b3911dd50c57b'}


def hfield(name,n,shift):
    return M.HField(name,tuple(f'{name}_{i}' for i in range(n)),
                    torch.sin(torch.arange(n*768,dtype=torch.float32).reshape(n,768)*.017+shift)*.2,
                    torch.arange(n*2,dtype=torch.float64).reshape(n,2),'invented-pgf768','a'*64)


def fixture():
    panel=('g0','g1','g2')
    arrays=[('A0','patientA',[[0,1,3],[2,0,1],[3,2,0],[float('nan')]*3]),
            ('A1','patientA',[[1,4,2],[0,2,2]]),
            ('B0','patientB',[[2,float('nan'),0],[1,3,float('nan')],[float('nan'),1,2]])]
    fields=[]
    for j,(name,source,y) in enumerate(arrays):
        y=torch.tensor(y,dtype=torch.float64)
        fields.append(M.TrainingField(hfield(name,len(y),j),source,panel,y,torch.isfinite(y)))
    contract=F.PartitionContract(panel,'invented-pgf768',('patientA','patientB'),('excluded_patient',),'invented patient/source isolation')
    return tuple(fields),contract


def independent_objective(predictor,teacher,fields,weighting,spec):
    sources=sorted({t.source_id for t in fields})
    n={s:sum(len(t.counts) for t in fields if t.source_id==s) for s in sources}
    entries={s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    native=predictor.A.new_zeros(())
    moment=native.clone()
    for t in fields:
        ff=predictor.gate_logprob(t.h).exp()
        source=teacher.sources.index(t.source_id)
        for i in range(len(t.counts)):
            for g in range(len(t.panel)):
                if bool(t.observed[i,g]):
                    mu=sum(ff[i,k]*predictor.A[g,k] for k in range(predictor.config.K))
                    native=native+(mu-t.counts[i,g])**2/(len(sources)*entries[t.source_id])
            for block in weighting['source_blocks'][t.source_id]:
                residuals=[]
                for p in block['indices']:
                    probe=weighting['bank']['probes'][p]
                    valid=all(bool(t.observed[i,g]) for g in probe['genes'])
                    if valid:
                        target=math.exp(-sum(float(t.counts[i,g])*band for g,band in zip(probe['genes'],probe['bandwidth'])))
                        residuals.append(sum(teacher.C[source,p,k]*ff[i,k] for k in range(predictor.config.K))-target)
                    else:
                        residuals.append(ff[i,0]*0.)
                for p in range(len(residuals)):
                    for q in range(len(residuals)):
                        moment=moment+residuals[p]*block['omega'][p,q]*residuals[q]/(len(sources)*len(weighting['families'])*n[t.source_id]*len(residuals))
    penalty=spec.predictor_penalty*sum((p.to(torch.float64)**2).sum() for p in predictor.parameters())+spec.private_penalty*sum(x*x for x in teacher.C.flatten())/teacher.C.numel()
    return native+spec.pgf_weight*moment+penalty


def main(receipt):
    torch.set_num_threads(1)
    started=time.perf_counter()
    def ck(name,condition,detail=None):
        if time.perf_counter()-started>60:
            raise RuntimeError('60s invented CPU check cap exceeded')
        receipt['checks'].append(dict(name=name,passed=bool(condition),detail=detail))
    def close(a,b,tol=1e-10):
        return torch.allclose(torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(b,dtype=torch.float64),atol=tol,rtol=tol)
    def rejects(name,fn):
        try:
            fn()
        except (ValueError,RuntimeError,TypeError):
            ck(name,True)
        else:
            ck(name,False)
    for name,pin in PINS.items():
        ck('unchanged dependency '+name,receipt['source_pins'][name]==pin)
    values=torch.tensor([[.1,.8],[.2,.6],[.4,.2],[.5,.1]],dtype=torch.float64)
    mask=torch.ones_like(values,dtype=torch.bool)
    ws=G.WeightingSpec(shrinkage=.3,jitter=.01)
    omega,report=G.precision_from_targets(values,mask,ws)
    # Pair-difference sample covariance, independent of centered matrix product.
    cov=torch.tensor([[sum(float(values[i,a]-values[j,a])*float(values[i,b]-values[j,b]) for i in range(4) for j in range(i+1,4))/(4*3) for b in range(2)] for a in range(2)],dtype=torch.float64)
    a=float(cov[0,0])+.01;d=float(cov[1,1])+.01;b=.7*float(cov[0,1])
    analytic=2/(a+d)*torch.tensor([[d,-b],[-b,a]],dtype=torch.float64)
    ck('independent pair-difference covariance and scalar2x2 inverse',close(report['raw_covariance'],cov,1e-12) and close(omega,analytic,1e-12))
    ck('SPD precision normalized trace equals block dimension',float(torch.linalg.eigvalsh(omega).min())>0 and close(torch.trace(omega),2.))
    diag,_=G.precision_from_targets(values,mask,replace(ws,mode='diagonal'))
    gamma1,_=G.precision_from_targets(values,mask,replace(ws,shrinkage=1.))
    identity,_=G.precision_from_targets(values,mask,replace(ws,mode='identity'))
    ck('fullgamma1 exactly diagonal and identity exactly I',torch.equal(diag,gamma1) and torch.equal(identity,torch.eye(2,dtype=torch.float64)))
    missing=torch.tensor([[.1,float('nan')],[.4,float('nan')],[float('nan'),.3],[float('nan'),.8]],dtype=torch.float64)
    fallback,fallback_report=G.precision_from_targets(missing,torch.isfinite(missing),ws)
    ck('insufficient common rows use actual available-probe variances',fallback_report['covariance_origin']=='available_per_probe_diagonal' and close(torch.diag(fallback_report['raw_covariance']),torch.tensor([.045,.125],dtype=torch.float64),1e-12) and float(fallback[0,1])==0.)
    empty=torch.full((2,2),float('inf'),dtype=torch.float64)
    emptyomega,emptyreport=G.precision_from_targets(empty,torch.zeros_like(empty,dtype=torch.bool),ws)
    ck('unavailable probes use declared identity variance no fabricated targets',emptyreport['identity_variance_probe_indices']==[0,1] and close(emptyomega,torch.eye(2,dtype=torch.float64)))
    fallbackI,reportI=G.precision_from_targets(missing,torch.isfinite(missing),replace(ws,insufficient='identity'))
    ck('explicit insufficient identity fallback',torch.equal(fallbackI,torch.eye(2,dtype=torch.float64)) and reportI['fallback']=='insufficient_common_rows')
    constant,constantreport=G.precision_from_targets(torch.full((3,2),.5,dtype=torch.float64),torch.ones(3,2,dtype=torch.bool),ws)
    ck('constant targets regularized without inversion failure',close(constant,torch.eye(2,dtype=torch.float64)) and constantreport['fallback'] is None)
    fields,contract=fixture()
    spec=F.FitSpec(initializer_steps=1,outer_steps=1,inner_steps=1,backtracks=3,nnls_sweeps=30,maximum_probes=8)
    config=M.ModelConfig(K=2,L=2)
    warm=F.make_warm_start(fields,contract,config,spec)
    savedwarm=copy.deepcopy(warm)
    predictor,teacher,bank=G.restore_shared(fields,contract,warm,spec)
    weighting,targets=G.make_weighting(fields,contract,bank,ws)
    expected=independent_objective(predictor,teacher,fields,weighting,spec)
    actual=G.weighted_composite(predictor,teacher,fields,targets,weighting,spec)
    ck('independent complete native weighted quadratic mask penalties',close(actual,expected),dict(actual=float(actual),reference=float(expected)))
    params=tuple(predictor.parameters())+tuple(teacher.parameters())
    ga=torch.autograd.grad(actual,params)
    ge=torch.autograd.grad(expected,params)
    ck('independent complete quadratic gradient every actual parameter',all(close(a,b,1e-8) for a,b in zip(ga,ge)))
    altered={key:(value.clone(),mask.clone()) for key,(value,mask) in targets.items()}
    for value,mm in altered.values():
        value[~mm]=float('inf')
    ck('unobserved target sentinels excluded before residual arithmetic',close(G.weighted_composite(predictor,teacher,fields,altered,weighting,spec),G.weighted_composite(predictor,teacher,fields,targets,weighting,spec)))
    ck('source-degree blocks have common versus fallback provenance',all(block['report']['covariance_origin']=='same_complete_common_rows' for block in weighting['source_blocks']['patientA']) and all(block['report']['fallback']=='insufficient_common_rows' for block in weighting['source_blocks']['patientB']))
    ck('all fixed blocks SPD trace normalized and detached',all(not block['omega'].requires_grad and bool(torch.linalg.eigvalsh(block['omega']).min()>0) and close(torch.trace(block['omega']),len(block['indices'])) for blocks in weighting['source_blocks'].values() for block in blocks))
    wdiag,_=G.make_weighting(fields,contract,bank,replace(ws,mode='diagonal'))
    wgamma,_=G.make_weighting(fields,contract,bank,replace(ws,shrinkage=1.))
    ck('fullgamma1 diagonal weights identical even with fallback masks',all(torch.equal(x['omega'],y['omega']) for source in contract.fitting_sources for x,y in zip(wdiag['source_blocks'][source],wgamma['source_blocks'][source])))
    ck('actual full weighting supplies distinct correlated-probe operation',any(float((block['omega']-torch.diag(torch.diag(block['omega']))).abs().max())>1e-7 for blocks in weighting['source_blocks'].values() for block in blocks) and abs(float(G.weighted_composite(predictor,teacher,fields,targets,weighting,spec)-G.weighted_composite(predictor,teacher,fields,targets,wdiag,spec)))>1e-7)
    initial=[]
    for _ in ('full','diagonal','identity'):
        pp,tt,_=G.restore_shared(fields,contract,warm,spec)
        initial.append((pp,tt))
    ck('all weighting controls share exact f A H scaler C initializer',all(torch.equal(initial[0][0].state_dict()[key],pp.state_dict()[key]) for pp,_ in initial[1:] for key in initial[0][0].state_dict()) and all(torch.equal(initial[0][1].C,tt.C) for _,tt in initial[1:]))
    output=G.fit_pgf_full(fields,contract,warm,spec,ws)
    diagonal_output=G.fit_pgf_diagonal(fields,contract,warm,spec,ws)
    identity_output=G.fit_pgf_identity(fields,contract,warm,spec,ws)
    gamma_output=G.fit_pgf_full(fields,contract,warm,spec,replace(ws,shrinkage=1.))
    outputs=(output,diagonal_output,identity_output)
    receipt['finite_fit_reports']={mode:dict(trace=result['training']['trace'],initial=result['training']['private_state']['initial_objective'],final=result['training']['private_state']['final_objective'],components=result['training']['private_state']['components']) for mode,result in zip(('full','diagonal','identity'),outputs)}
    ck('actual full diagonal identity finite objective and NNLS acceptance',all(result['training']['private_state']['final_objective']<=result['training']['private_state']['initial_objective'] and all(row['after']<=row['before'] and len(row['steps'])==spec.inner_steps for row in result['training']['trace']) for result in outputs))
    ck('target precision remains exact fixed fitted state throughout learning',all(torch.equal(block['omega'],output['training']['private_state']['weighting']['source_blocks'][source][j]['omega']) for source,blocks in weighting['source_blocks'].items() for j,block in enumerate(blocks)))
    ck('gamma1 full actual finite fitted predictor and C equal diagonal',all(torch.equal(gamma_output['predictor']['predictor_tensors'][key],diagonal_output['predictor']['predictor_tensors'][key]) for key in gamma_output['predictor']['predictor_tensors']) and torch.equal(gamma_output['training']['private_state']['PGF_tensors']['C'],diagonal_output['training']['private_state']['PGF_tensors']['C']))
    ck('original shared warm bundle remains unmodified',all(torch.equal(warm['predictor']['predictor_tensors'][key],savedwarm['predictor']['predictor_tensors'][key]) for key in warm['predictor']['predictor_tensors']) and torch.equal(warm['private_PGF_tensors_training_only']['C'],savedwarm['private_PGF_tensors_training_only']['C']))
    identityweight,_=G.make_weighting(fields,contract,bank,replace(ws,mode='identity'))
    newidentity=G.weighted_composite(predictor,teacher,fields,targets,identityweight,spec)
    legacy=F.pgf_composite(predictor,teacher,fields,{'bank':bank,**targets},spec)
    ck('legacy availability normalization deliberately differs under masks',abs(float(newidentity-legacy))>1e-7,dict(new_identity=float(newidentity),legacy_identity=float(legacy)))
    # The actual outer acceptance must restore BOTH predictor and C even when a
    # proposed inner operation falsely reports acceptance of a harmful state.
    real_step,real_head=G.finite_gradient_step,G.update_A_nnls
    def harmful(parameters,objective,project,step_spec):
        with torch.no_grad():
            for parameter in parameters:
                parameter.fill_(100000.)
        project()
        return dict(accepted=True,deliberate_harmful_proposal=True)
    try:
        G.finite_gradient_step=harmful
        G.update_A_nnls=lambda *args:dict(deliberate_noop=True)
        rejected=G.fit_pgf_full(fields,contract,warm,spec,ws)
    finally:
        G.finite_gradient_step,G.update_A_nnls=real_step,real_head
    receipt['deliberate_rejection_trace']=rejected['training']['trace']
    ck('full outer native composite rejects and restores every parameter',not rejected['training']['trace'][0]['accepted'] and all(torch.equal(rejected['predictor']['predictor_tensors'][key],warm['predictor']['predictor_tensors'][key]) for key in warm['predictor']['predictor_tensors']) and torch.equal(rejected['training']['private_state']['PGF_tensors']['C'],warm['private_PGF_tensors_training_only']['C']))
    rejects('held source cannot enter covariance fitting',lambda:G.make_weighting(fields,replace(contract,fitting_sources=('patientA','excluded_patient')),bank,ws))
    changed=list(fields);cy=fields[0].counts.clone();cy[0,0]+=1;changed[0]=replace(fields[0],counts=cy)
    rejects('shared warm rejects changed fitting RNA signature',lambda:G.restore_shared(changed,contract,warm,spec))
    badwarm=copy.deepcopy(warm);badwarm['bank']['probes'][0]['bandwidth'][0]*=2
    rejects('original fixed probe bank cannot be replaced',lambda:G.restore_shared(fields,contract,badwarm,spec))
    newh=hfield('new_H',2,3)
    preds=[M.predict_from_state(result['predictor'],newh) for result in outputs]
    ck('query artifacts retain exactly original strict native predictor schema',all(set(result['predictor'])==set(warm['predictor']) and 'weighting' not in result['predictor'] and 'C' not in result['predictor']['predictor_tensors'] for result in outputs))
    rejects('query rejects count-bearing TrainingField',lambda:M.predict_from_state(output['predictor'],fields[0]))
    payload=dict(states=[result['predictor'] for result in outputs],H=dict(field_id=newh.field_id,support_ids=list(newh.support_ids),features=newh.features,positions=newh.positions,feature_identity=newh.feature_identity,payload_sha256=newh.payload_sha256))
    buf=io.BytesIO();torch.save(payload,buf)
    child="""import sys,base64,io,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField,predict_from_state
torch.set_num_threads(1)
p=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
p['H']['support_ids']=tuple(p['H']['support_ids'])
print(json.dumps([predict_from_state(state,HField(**p['H'])).tolist() for state in p['states']]))
"""
    child_result=subprocess.run([sys.executable,'-c',child],input=base64.b64encode(buf.getvalue()).decode(),text=True,capture_output=True,cwd=HERE.parents[1],timeout=25)
    loaded=json.loads(child_result.stdout) if child_result.returncode==0 else []
    ck('fresh process full diagonal identity save reload new H only',child_result.returncode==0 and len(loaded)==3 and all(close(a,torch.tensor(b,dtype=torch.float64),1e-12) for a,b in zip(preds,loaded)),child_result.stderr[-1000:] or None)
    receipt['compute_seconds']=time.perf_counter()-started


if __name__=='__main__':
    receipt=dict(schema='d405.pgf_gmm.independent_source_check.v039',checks=[],source_pins={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [*PINS,Path(G.__file__).name,Path(__file__).name]},scope='tiny invented CPU fitting-interface checks; no real arrays, held counts, scientific ranking, data/resources or server',scientific_goal_status='UNPROVEN; construction is not20percent evidence')
    try:
        main(receipt);receipt['passed']=all(row['passed'] for row in receipt['checks'])
    except Exception:
        receipt['passed']=False;receipt['failure']=traceback.format_exc()
    prior=json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    prior['attempts'].append(receipt);prior['latest_passed']=receipt['passed']
    RESULT.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    failed=[row['name'] for row in receipt['checks'] if not row['passed']]
    MD.write_text('# D405 covariance-PGF independent construction check\n\n'+f"Latest {'PASS' if receipt['passed'] else 'FAIL'}: {sum(row['passed'] for row in receipt['checks'])}/{len(receipt['checks'])} checks; preserved attempts{len(prior['attempts'])}.\n\n"+'Independent scalar covariance/inverse and complete quadratic/native/gradient reconstruction, masks, shrinkage1=diagonal, fallbacks, shared warm state, actual finite controls/NNLS/restoration and fresh-process strict new-H predictor reload are checked only on invented tensors.\n\n'+'This is unconditional target-covariance weighting, not efficient conditional residual GMM. New all-H-row/fixed-family normalization deliberately differs from legacy availability-normalized identity. Teacher/C/Omega/probes are training-only. No scientific gain or real endpoint was measured.\n'+('\nFailed: '+', '.join(failed)+'\n' if failed else ''),encoding='utf-8')
    print(json.dumps(dict(passed=receipt['passed'],checks=len(receipt['checks']),failed=failed,failure=receipt.get('failure')),indent=2))
    sys.exit(0 if receipt['passed'] else 1)
