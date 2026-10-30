"""Independent invented initializer and complete warm/fit/query seam checks.

No original data/resources or scientific success. Writes only its JSON/MD
receipts and preserves every attempt with exact executed source pins.
"""
import base64
from dataclasses import replace
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from work.research_hub_20261016 import d405_overlap_initialization_v039 as I
from work.research_hub_20261016 import d405_overlap_model_v039 as M
from work.research_hub_20261016 import d405_overlap_fit_v039 as F
from work.research_hub_20261016.d405_joint_teacher_model import HField,TrainingField

HERE=Path(__file__).resolve().parent
RESULT=HERE/'d405_overlap_initialization_v039_result.json'
MD=HERE/'d405_overlap_initialization_v039_result.md'
SOURCE_NAMES=('d405_joint_teacher_model.py','d405_joint_teacher_fit.py','d405_overlap_model_v039.py',
              'd405_overlap_fit_v039.py','d405_overlap_initialization_v039.py',Path(__file__).name)
FROZEN_INITIALIZER='7d37be9cd6f3f167688a3c84c89e72ede9a4cc8f25828e5d674de1831d7d52d2'


def hfield(name,n,shift=0):
    return HField(name,tuple(f'{name}_{i}' for i in range(n)),
                  torch.sin(torch.arange(n*768,dtype=torch.float32).reshape(n,768)*.017+shift)*.3,
                  torch.arange(n*2,dtype=torch.float64).reshape(n,2),'invented-initializer-768','a'*64)


def tuple_oracle(y,eta):
    # Enumerate ACTUAL ordered molecule identities, never count multiplicities.
    tokens=[g for g,n in enumerate(y.tolist()) for _ in range(int(n))]
    A,C=len(y),len(eta)
    m1=torch.zeros(A,dtype=torch.float64)
    m2=torch.zeros(A,A,dtype=torch.float64)
    m3=torch.zeros(C,A,A,dtype=torch.float64)
    for token in tokens:
        m1[token]+=1/len(tokens)
    pairs=list(itertools.permutations(range(len(tokens)),2))
    triples=list(itertools.permutations(range(len(tokens)),3))
    for i,j in pairs:
        m2[tokens[i],tokens[j]]+=1/len(pairs)
    for i,j,k in triples:
        m3[:,tokens[i],tokens[j]]+=eta[:,tokens[k]]/len(triples)
    return m1,m2,m3


def masked_fixture():
    panel=('B','a2','a0','a3','a1');aux=('a0','a1','a2','a3')
    # Rows are declared in auxiliary order, then placed into the full panel.
    records=[('A0','patientA',[[2,1,1,0],[1,0,1,0],[2,float('nan'),1,0]]),
             ('A1','patientA',[[0,1,1,1]]),
             ('B0','patientB',[[1,1,0,1],[3,1,1,1],[0,2,1,1]]),
             ('C0','patientC',[[1,1,0,0]])]
    fields=[]
    for shift,(name,source,rows) in enumerate(records):
        a=torch.tensor(rows,dtype=torch.float64)
        y=torch.stack((torch.ones(len(a),dtype=torch.float64),a[:,2],a[:,0],a[:,3],a[:,1]),dim=1)
        fields.append(TrainingField(hfield(name,len(y),shift),source,panel,y,torch.isfinite(y)))
    contract=F.PartitionContract(panel,'invented-initializer-768',('patientA','patientB','patientC'),('excluded',),'invented patient/source isolation')
    return tuple(fields),contract,aux


def exact_count_fixture():
    # Predeclared deterministic finite quadrature of the population mixture:
    # .5 Bin(3,.25)+.5 Bin(3,.75), frequency vector(7,9,9,7)/32.
    # This is NOT a random-count recovery experiment or a selected winning seed.
    panel=('target','aux1','aux0');aux=('aux0','aux1')
    fields=[]
    for j,freq in enumerate(((3,5,4,4),(4,4,5,3))):
        counts=[]
        for first,repeats in enumerate(freq):
            counts.extend([[1.+((r+first)%3),3.-first,float(first)] for r in range(repeats)])
        y=torch.tensor(counts,dtype=torch.float64)
        fields.append(TrainingField(hfield(f'quad_{j}',len(y),j),f'quad_patient{j}',panel,y,torch.ones_like(y,dtype=torch.bool)))
    contract=F.PartitionContract(panel,'invented-initializer-768',tuple(t.source_id for t in fields),('quad_excluded',),'invented exact quadrature patient/source isolation')
    return tuple(fields),contract,aux


def population(pi,weights,eta):
    A=len(pi[0]);M1=torch.zeros(A,dtype=torch.float64);M2=torch.zeros(A,A,dtype=torch.float64)
    M3=torch.zeros(len(eta),A,A,dtype=torch.float64)
    # Direct latent population expectation constructs the oracle. Only these
    # moments and contraction directions reach recover_spectral.
    for k in range(len(pi)):
        M1+=weights[k]*pi[k]
        for a,b in itertools.product(range(A),repeat=2):
            M2[a,b]+=weights[k]*pi[k,a]*pi[k,b]
            for c in range(A):
                M3[:,a,b]+=weights[k]*pi[k,a]*pi[k,b]*pi[k,c]*eta[:,c]
    return dict(M1=M1,M2=M2,M3=M3,contractions=eta)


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
    def ck(name,condition,detail=None):
        if time.perf_counter()-started>60:
            raise RuntimeError('60s invented computation cap exceeded')
        receipt['checks'].append(dict(name=name,passed=bool(condition),detail=plain(detail)))
    def close(a,b,tol=1e-9):
        return torch.allclose(torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(b,dtype=torch.float64),atol=tol,rtol=tol)
    def rejects(name,fn):
        try:
            fn()
        except (ValueError,RuntimeError,TypeError):
            ck(name,True)
        else:
            ck(name,False)
    ck('frozen initializer pin',receipt['source_pins']['d405_overlap_initialization_v039.py']==FROZEN_INITIALIZER)
    eta=torch.tensor([[.3,-.2,.7],[-.4,.6,.1]],dtype=torch.float64)
    for row in ([2.,1.,1.],[3.,0.,1.],[1.,1.,1.]):
        y=torch.tensor(row,dtype=torch.float64)
        ck('ordered molecule tuple factorial oracle '+str(row),all(close(x,z,1e-12) for x,z in zip(I.factorial_row(y,eta),tuple_oracle(y,eta))))
    fields,contract,aux=masked_fixture()
    spec=I.SpectralSpec(contractions=4,minimum_rows=8,h_steps=1,b_steps=1,total_steps=1)
    contractions=I.saved_contractions(4,spec)
    moments=I.factorial_moments(fields,contract,aux,spec,contractions)
    sources=contract.fitting_sources
    expected_by_source={s:[] for s in sources}
    for t in fields:
        for row,mask in zip(t.counts,t.observed):
            indices=[t.panel.index(g) for g in aux]
            if all(bool(mask[g]) for g in indices):
                y=row[indices]
                if int(y.sum())>=3:
                    expected_by_source[t.source_id].append(tuple_oracle(y,contractions))
    expected=[]
    active=[s for s in sources if expected_by_source[s]]
    for order in range(3):
        expected.append(sum(sum(row[order] for row in expected_by_source[s])/len(expected_by_source[s]) for s in active)/len(active))
    ck('independent tuple source-equal masks and common N3 moments',all(close(moments[key],value,1e-12) for key,value in zip(('M1','M2','M3'),expected)))
    ck('eligible source inventory includes low-N and partial exclusions',moments['metadata']['eligible_N3_by_source']=={'patientA':2,'patientB':3,'patientC':0} and moments['metadata']['complete_A_by_source']=={'patientA':3,'patientB':3,'patientC':1} and moments['metadata']['zero_eligible_sources']==['patientC'])
    empirical=I.recover_spectral(moments,4,spec)
    ck('honest empirical minimum-row fallback',not empirical['admitted'] and empirical['reason']=='insufficient_active_sources_or_N3_rows')
    # Four distinct full-rank unknown compositions generated by a cube. The
    # checker knows them solely for error matching; the recovery API does not.
    z=torch.tensor(list(itertools.product((0.,1.),repeat=2)),dtype=torch.float64)
    v=torch.tensor([-math.log(4),-math.log(4),-math.log(16)],dtype=torch.float64)
    U=torch.tensor([[math.log(16),0.],[0.,math.log(16)],[math.log(16),math.log(16)]],dtype=torch.float64)
    pi=torch.cat((torch.zeros(4,1,dtype=torch.float64),v[None,:]+z@U.T),dim=1).softmax(1)
    weights=torch.tensor([.1,.2,.3,.4],dtype=torch.float64)
    pop=population(pi,weights,contractions)
    recovered=I.recover_spectral(pop,4,replace(spec,reconstruction_tolerance=1e-7))
    receipt['population_spectral_report']=plain(I._spectral_plain_report(recovered))
    ck('population unknown-emission recovery admitted',recovered['admitted'])
    if not recovered['admitted']:
        return
    permutation=min(itertools.permutations(range(4)),key=lambda ix:float((recovered['pi'][list(ix)]-pi).abs().max()))
    ck('population compositions and weights recovered up to checker-only permutation',close(recovered['pi'][list(permutation)],pi,1e-8) and close(recovered['weights'][list(permutation)],weights,1e-8))
    singular=population(pi[:1].expand(4,-1),weights,contractions)
    rank_report=I.recover_spectral(singular,4,spec)
    ck('genuine rank failure rejected without whitening ridge',not rank_report['admitted'] and rank_report['reason']=='M2_rank_floor_failed')
    negative={key:value.clone() for key,value in pop.items()};negative['M2'][0,0]-=1.
    negative_report=I.recover_spectral(negative,4,spec)
    ck('negative M2 mass explicitly rejected',not negative_report['admitted'] and negative_report['reason']=='negative_M2_mass_exceeds_tolerance')
    ones=population(pi,weights,torch.ones(2,4,dtype=torch.float64))
    gap_report=I.recover_spectral(ones,4,spec)
    ck('genuine constant-contraction eigen gap rejected',not gap_report['admitted'] and all(row['reason']=='contraction_gap_failed' for row in gap_report['contractions']))
    cube=I.reconstruct_cube(recovered['pi'],2,4.,replace(spec,cube_tolerance=1e-7))
    receipt['population_cube_report']=plain(cube)
    ck('unordered recovered emission cube assigned within complete finite cap',cube['admitted'] and cube['candidates']==24 and cube['required_candidates']==24)
    if cube['admitted']:
        chosen=cube['ties'][0]
        reconstructed=torch.cat((torch.zeros(4,1,dtype=torch.float64),chosen['v'][None,:]+(2*z-1)@chosen['U'].T),dim=1).softmax(1)
        ck('independent SPIN cube logratio assignment and refit',close(reconstructed,recovered['pi'][list(chosen['assignment'])],1e-8) and len(set(chosen['assignment']))==4 and min(chosen['singular_values'])>spec.cube_rank_floor)
    spin_bound_cube=I.reconstruct_cube(recovered['pi'],2,2.,replace(spec,cube_tolerance=1e-7))
    ck('cube converts binary to spin before natural-bound admission',spin_bound_cube['admitted'] and max(float(tie['U'].abs().max()) for tie in spin_bound_cube['ties'])<2. and max(float(tie['functional_projection_displacement']) for tie in spin_bound_cube['ties'])<1e-12)
    ck('cube signed-bit gauge copies not charged as distinct starts',cube['gauge_classes']==1 and cube['retained_ties']==1 and cube['material_ties']>cube['retained_ties'] and len(cube['gauge_copies'])==cube['material_ties']-cube['gauge_classes'])
    cap=I.reconstruct_cube(recovered['pi'],2,4.,replace(spec,cube_candidates=1))
    ck('cube finite search cap rejects rather than partial success',not cap['admitted'] and cap['reason']=='cube_search_cap_exhausted' and cap['candidates']==1)
    rankcube=I.reconstruct_cube(torch.full((4,4),.25,dtype=torch.float64),2,4.,spec)
    ck('genuine cube axes rank deficiency rejected',not rankcube['admitted'] and rankcube['reason']=='cube_fit_rank_or_natural_bounds_failed')
    boundcube=I.reconstruct_cube(recovered['pi'],2,.01,spec)
    ck('spin cube natural and functional projection rejection recorded',not boundcube['admitted'] and boundcube['reason']=='cube_fit_rank_or_natural_bounds_failed' and boundcube['natural_bound_rejections']>0 and boundcube['maximum_coefficient_projection_displacement']>0 and boundcube['maximum_functional_projection_displacement']>0)
    negative_pi=recovered['pi'].clone();negative_pi[0,0]=-.1
    ck('noninterior cube rejected',I.reconstruct_cube(negative_pi,2,4.,spec)['reason']=='noninterior_cube_compositions')
    rejects('auxiliary dense moment cap enforced',lambda:I.factorial_moments(fields,contract,aux,replace(spec,auxiliary_cap=3)))
    config=M.OverlapConfig(programmes=2,representation=3,gene_block=1,total_upper=20.)
    fit=F.OverlapFitSpec(outer_steps=1,m_steps=1,backtracks=3,initial_step=.001)
    seeded,_=F.initialize(fields,contract,aux,config,fit)
    fallback=I.make_warm_start(fields,contract,aux,config,fit,spec)
    receipt['empirical_fallback_report']=plain(fallback['report'])
    ck('actual make-warm fallback exact original seed state',fallback['report']['status']=='SEEDED_FALLBACK' and I._model_hash(seeded)==fallback['model_hash'] and not fallback['report']['warm_events'])
    overcap=I.make_warm_start(fields,contract,aux,config,fit,replace(spec,auxiliary_cap=3))
    ck('unsupported moment cap whole-pipeline fallback exact seed',overcap['report']['reason']=='spectral_P_rank_or_auxiliary_cap_unsupported' and I._model_hash(overcap['model'])==I._model_hash(seeded))
    # P2 has one genuine response/auxiliary HIGH character but no prior HIGH.
    # This checks the altered flat warm interface at nonempty residual size;
    # the separately admitted quadrature below is intentionally still P1.
    fallback_flat=I.paired_flat_warm(fallback)
    ck('P2 fallback warm pairs genuine disjoint Walsh HIGH tensors',fallback_flat['model'].Dr==1 and fallback_flat['model'].Dp==0 and fallback_flat['model'].flat_gate is None and bool((fallback_flat['model'].flat_auxiliary==0).all()) and bool((fallback_flat['model'].flat_lograte==0).all()) and all(torch.equal(fallback['model'](t.h),fallback_flat['model'](t.h)) for t in fields) and torch.equal(F.full_objective(fallback['model'],fields,fit),F.full_objective(fallback_flat['model'],fields,fit)))
    fallback_final=I.fit_from_warm(fallback,fields,contract,fit)
    fallback_flat_final=I.fit_from_warm(fallback_flat,fields,contract,fit)
    receipt['P2_fallback_continuation_reports']=[plain(result['report']) for result in (fallback_final,fallback_flat_final)]
    ck('P2 structured flat continuation uses actual native GN dimensions',all(result['report']['final_objective']<=result['report']['initial_objective'] for result in (fallback_final,fallback_flat_final)) and [next(event['dimension'] for event in result['report']['events'] if event.get('phase')=='native_B_GN_QP') for result in (fallback_final,fallback_flat_final)]==[3,4])
    # This finite quadrature deliberately equals one population law. It settles
    # ADMITTED warm path conduct; the empirical fixture above remains fallback.
    qfields,qcontract,qaux=exact_count_fixture()
    qconfig=replace(config,programmes=1)
    warm=I.make_warm_start(qfields,qcontract,qaux,qconfig,fit,spec)
    receipt['analytic_quadrature_warm_report']=plain(warm['report'])
    ck('actual analytic-count quadrature spectral cube pipeline admitted',warm['report']['status']=='SPECTRAL_CUBE_ADMITTED')
    if warm['report']['status']!='SPECTRAL_CUBE_ADMITTED':
        return
    phases=[event['phase'] for event in warm['report']['warm_events']]
    def valid_warm_event(event):
        if event['phase_iteration']!=0 or event['after']>event['before']:
            return False
        if event['phase']=='native_B_GN_QP':
            return event['warm_stage']=='B_native_warm' and event['dimension']==2 and len(event['retries'])<=fit.native_damping_retries and all(retry['QP']['iterations']<=fit.qp_steps and len(retry['proposals'])<=fit.backtracks for retry in event['retries']) and (not event['accepted'] or event['accepted_step']>0)
        return event['trials']<=fit.backtracks and (not event['accepted'] or event['step']>0)
    ck('actual H native-GN B total warm phases have current bounded receipts',phases==['H_conditional_U_v_fixed','native_B_GN_QP','A_native_total'] and all(valid_warm_event(event) for event in warm['report']['warm_events']))
    ck('admitted warm emissions reflect recovered geometry not true seed',close(torch.sort(warm['model'].auxiliary_logprob().exp()[:,0]).values,torch.tensor([.25,.75],dtype=torch.float64),1e-8))
    flat=I.paired_flat_warm(warm)
    ck('actual paired-flat warm preserves all shared parameters and predictions',all(torch.equal(value,flat['model'].state_dict()[name]) for name,value in warm['model'].state_dict().items()) and all(torch.equal(warm['model'](t.h),flat['model'](t.h)) for t in qfields))
    ck('paired-flat exact full objective including zero residual ridge',torch.equal(F.full_objective(warm['model'],qfields,fit),F.full_objective(flat['model'],qfields,fit)))
    badfields=list(qfields);newcounts=badfields[0].counts.clone();newcounts[0,0]+=1.;badfields[0]=replace(badfields[0],counts=newcounts)
    rejects('full continuation checks actual count signatures',lambda:I.fit_from_warm(warm,badfields,qcontract,fit))
    final=I.fit_from_warm(warm,qfields,qcontract,fit)
    flat_final=I.fit_from_warm(flat,qfields,qcontract,fit)
    receipt['structured_continuation_report']=plain(final['report'])
    receipt['flat_continuation_report']=plain(flat_final['report'])
    ck('actual full objective finite GEM plus GN continuation',all(result['report']['final_objective']<=result['report']['initial_objective'] and len(result['report']['events'])==2 and result['report']['events'][1]['phase']=='native_B_GN_QP' and all(event['after']<=event['before'] for event in result['report']['events']) for result in (final,flat_final)))
    native_warm=I.make_warm_start(qfields,qcontract,qaux,qconfig,replace(fit,alpha=0.),spec)
    native_final=I.fit_from_warm(native_warm,qfields,qcontract,replace(fit,alpha=0.))
    receipt['alpha0_warm_report']=plain(native_final['report'])
    ck('alpha0 warm consumption correctly labelled warmstart-only',native_warm['report']['actual_h_conditional_steps']==0 and 'WARMSTART_ONLY_TEACHING' in native_final['report']['teaching_control'] and native_final['report']['components']['conditional_loss']==0.)
    ck('native-only seed route remains separate source API',F.fit_overlap is not I.fit_from_warm and 'alpha=0 removes the fitting teacher' in F.fit_overlap.__doc__)
    newh=hfield('new_H',3,3)
    predictions=[M.predict_from_state(result['prediction_state'],newh) for result in (final,flat_final)]
    ck('saved structured flat new-H original full native panel',all(tuple(value.shape)==(3,len(qcontract.panel)) and bool(torch.isfinite(value).all()) and bool((value>0).all()) for value in predictions))
    child="""import sys,io,base64,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField
from work.research_hub_20261016.d405_overlap_model_v039 import predict_from_state
torch.set_num_threads(1)
p=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
p['H']['support_ids']=tuple(p['H']['support_ids'])
h=HField(**p['H'])
print(json.dumps([predict_from_state(s,h).tolist() for s in p['states']]))
"""
    payload=dict(states=[result['prediction_state'] for result in (final,flat_final)],H=dict(field_id=newh.field_id,support_ids=list(newh.support_ids),features=newh.features,positions=newh.positions,feature_identity=newh.feature_identity,payload_sha256=newh.payload_sha256))
    buf=io.BytesIO();torch.save(payload,buf)
    child_result=subprocess.run([sys.executable,'-c',child],input=base64.b64encode(buf.getvalue()).decode(),text=True,capture_output=True,cwd=HERE.parents[1],timeout=25)
    loaded=json.loads(child_result.stdout) if child_result.returncode==0 else []
    ck('fresh-process complete warm-fit-save-reload structured and flat new-H',child_result.returncode==0 and len(loaded)==2 and all(close(value,torch.tensor(saved,dtype=torch.float64),1e-12) for value,saved in zip(predictions,loaded)),child_result.stderr[-1000:] or None)
    rejects('prediction RNA TrainingField rejected',lambda:M.predict_from_state(final['prediction_state'],qfields[0]))
    receipt['conduct_scope']='NEW spin/Walsh bounds, penalties and GN warm/continuation; population moment success, designed exact-count admitted warm and separate ordinary-count fallback; no old nonlinear binary-model equivalence or scientific recovery/utility'
    receipt['compute_seconds']=time.perf_counter()-started


if __name__=='__main__':
    receipt=dict(schema='d405.overlap.initializer.source_check.v039',checks=[],source_pins={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCE_NAMES},scope='tiny invented CPU initializer/continuation conduct only; no real arrays, scientific fit, held-source use, server or install',scientific_goal_status='both UNPROVEN; no >=20percent evidence')
    try:
        main(receipt);receipt['passed']=bool(receipt['checks']) and all(row['passed'] for row in receipt['checks'])
    except Exception:
        receipt['passed']=False;receipt['failure']=traceback.format_exc()
    prior=json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    prior['attempts'].append(receipt);prior['latest_passed']=receipt['passed']
    RESULT.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    failures=[row['name'] for row in receipt['checks'] if not row['passed']]
    MD.write_text('# D405 overlap initializer independent source check\n\n'+f"Latest {'PASS' if receipt['passed'] else 'FAIL'}; {sum(row['passed'] for row in receipt['checks'])}/{len(receipt['checks'])} targeted checks; {len(prior['attempts'])} preserved attempts.\n\n"+'Ordered molecule tuple enumeration checks every factorial correction. UNKNOWN population emissions are recovered from moments only, then assigned to a cube. Binary geometry converts to the NEW spin bounds before admission; actual functional projection and signed-bit gauge deduplication are checked. Ordinary tiny counts retain honest fallback. P2 fallback paired-flat continuation exercises genuine HIGH residuals; P1 exact32-row quadrature exercises admitted H/native-GN B/total warm phases and full GEM+GN continuation with fresh-process H-only reload. The quadrature is designed algebra, not a random recovery win.\n\n'+'Old binary FAIL21 and PASS33 records remain pinned to their old source versions, not recertified as the new nonlinear spin law. Old GD-only warm receipt expectations were updated to the actual new GN/QP branch. Alpha0 continuation after RNA-consuming initialization remains warmstart-only teaching. Full source pins, all rejections/fallbacks and finite outcomes are in JSON. No scientific benefit, latent biological identification or >=20% endpoint is established.\n'+('\nFailed: '+', '.join(failures)+'\n' if failures else ''),encoding='utf-8')
    print(json.dumps(dict(passed=receipt['passed'],checks=len(receipt['checks']),failed=failures,failure=receipt.get('failure')),indent=2))
    sys.exit(0 if receipt['passed'] else 1)
