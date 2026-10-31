"""Independent finite full-panel solver/probe checks, invented counts only."""
import hashlib
import itertools
import json
import time
import sys
import traceback
from pathlib import Path
import torch
from work.research_hub_20261016.d405_full_native_solver_v039 import (
    FullFitSpec,FullWalshFitSpec,bounded_probe_bank,combination_unrank,
    native_B_batched,update_A_batched,effective_A_penalty,
    _walsh_layout,_theta,_B_statistics,_source_weights)
from work.research_hub_20261016.d405_joint_teacher_fit import (
    fixed_probe_bank,PartitionContract,native_risk)
from work.research_hub_20261016.d405_joint_teacher_model import (
    HField,TrainingField,NativePredictor,ModelConfig,FeatureScaler)
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig
from work.research_hub_20261016.d405_overlap_fit_v039 import initialize
from work.research_hub_20261016.d405_full_h_fit_v039 import full_objective,predictor_penalty

torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(13538)
ROOT=Path(__file__).resolve().parent
names=('d405_full_native_solver_v039.py','d405_full_h_fit_v039.py')
pins={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names};checks=[]
def fail(kind,value,tb):
    target=ROOT/'d405_full_native_solver_v039_result.json'
    previous=json.loads(target.read_text()) if target.exists() else None
    result=dict(scope='invented solver checker; no science',passed=False,checks=checks,source_pins=pins,
                failure=''.join(traceback.format_exception(kind,value,tb)))
    if previous:result['previous_attempts']=previous.get('previous_attempts',[])+[{k:v for k,v in previous.items() if k!='previous_attempts'}]
    target.write_text(json.dumps(result,indent=2)+'\n');sys.__excepthook__(kind,value,tb)
sys.excepthook=fail
def ck(name,a,b,tol=1e-9):
    err=float((torch.as_tensor(a)-torch.as_tensor(b)).detach().abs().max())
    checks.append(dict(name=name,error=err,tolerance=tol,passed=err<=tol))
for n in range(1,10):
    for degree in range(1,min(n,3)+1):
        expected=list(itertools.combinations(range(n),degree))
        if any(combination_unrank(n,degree,r)!=x for r,x in enumerate(expected)):raise AssertionError('lex unranking')
checks.append(dict(name='all_small_combinations_vs_independent_itertools',passed=True))
small=tuple('abcdef');spec=FullFitSpec(maximum_probes=12)
checks.append(dict(name='small_panel_bank_exact_legacy_dictionary',passed=bounded_probe_bank(small,spec)==fixed_probe_bank(small,spec)))
paneldata=json.loads((ROOT/'d405_common_panel_v039.json').read_text());large=tuple(paneldata['genes'])
start=time.monotonic();bank=bounded_probe_bank(large,FullFitSpec(include_triples=True));elapsed=time.monotonic()-start
checks.append(dict(name='complete13538_gene_probe_sampling_bounded_work',passed=len(large)==13538 and len(bank['probes'])<=64 and elapsed<5,
                   seconds=elapsed,probes=len(bank['probes'])))
checks.append(dict(name='large_bank_unique_valid_probe_coordinates',passed=all(len(p['genes'])==p['degree'] and len(set(p['genes']))==p['degree'] and all(0<=g<13538 for g in p['genes']) for p in bank['probes']) and len({tuple(p['genes']) for p in bank['probes']})==len(bank['probes'])))
checks.append(dict(name='large_bank_reproducible_without_count_argument',passed=bank==bounded_probe_bank(large,FullFitSpec(include_triples=True))))
def hf(name,n):return HField(name,tuple(name+str(i) for i in range(n)),torch.randn(n,768,dtype=torch.float32),torch.randn(n,2),'invented_solver','0'*64)
panel=tuple('G'+str(i) for i in range(19));h1,h2=hf('x',5),hf('y',4)
y1=(torch.arange(95).reshape(5,19)%7).double();y2=(torch.arange(76).reshape(4,19)%5).double()
y1[1,3]=float('nan');y1[4]=float('nan');y2[1,8]=float('nan');y1[:,0]=0.;y2[:,0]=0.
fields=(TrainingField(h1,'s1',panel,y1,torch.isfinite(y1)),TrainingField(h2,'s2',panel,y2,torch.isfinite(y2)))
contract=PartitionContract(panel,'invented_solver',('s1','s2'),('held',),'invented source units')
ws=FullWalshFitSpec(outer_steps=1,m_steps=1,native_solver='batched',native_gene_block=4,native_row_block=2,
    native_qp_steps=48,backtracks=8,native_coef_normalization='per_output',native_constant_penalty=.01,native_single_penalty=.02,native_high_penalty=.03)
model,_d=initialize(fields,contract,panel[:4],OverlapConfig(programmes=3,representation=3,free_flat=True),ws)
before=float(full_objective(model,fields,ws).detach())
objective=lambda:full_objective(model,fields,ws)
event=native_B_batched(model,fields,ws,objective)
after=float(objective().detach())
checks.append(dict(name='batched_B_original_complete_objective_nondecrease_rejected',before=before,after=after,passed=after<=before+1e-9))
checks.append(dict(name='batched_B_records_actual_gene_and_row_blocks',passed=bool(event) and 'block' in str(event)))
basis,bounds,penalty=_walsh_layout(model,ws);theta=_theta(model,0,len(model.B))
probabilities=[model.maps(t.h)[1].detach().exp() for t in fields]
_,batchgrad,batchmat,_=_B_statistics(model,fields,probabilities,_source_weights(fields),basis,penalty,theta,0,2)
g0,g1,g2=torch.autograd.grad(objective(),(model.b,model.W,model.flat_lograte))
ck('batched_B_gradient_vs_actual_complete_autograd',batchgrad,torch.cat((g0[:,None],g1,g2.T),1))
oracle=[]
for j,original_gene in enumerate(model.B):
    matrix=2*torch.diag(penalty)
    rates=torch.exp(basis@theta[j])
    for t,pp in zip(fields,probabilities):
        valid=t.observed[:,original_gene]
        J=(pp[valid]*rates)@basis
        matrix+=2*(J.T@J)/(2*int(t.observed.sum()))
    oracle.append(matrix)
ck('batched_B_GN_matrix_vs_independent_observed_J_Gram',batchmat,torch.stack(oracle))
# A-head: compare against exhaustive 3^R box active sets for an independent optimum.
cfg=ModelConfig(K=3,A_upper=2.)
native=NativePredictor(cfg,panel,FeatureScaler.fit(fields))
with torch.no_grad():native.A.uniform_(0.,2.)
ns=FullFitSpec(native_solver='batched',native_gene_block=5,native_row_block=2,native_qp_steps=512,
    native_A_penalty=.07,encoder_penalty=.00001,native_A_normalization='per_output',nnls_kkt_tolerance=1e-9)
obj=lambda:native_risk(native,fields)+predictor_penalty(native,ns)
beforeA=float(obj().detach());evA=update_A_batched(native,fields,ns,obj);afterA=float(obj().detach())
checks.append(dict(name='batched_A_original_complete_objective_nondecrease_rejected',before=beforeA,after=afterA,passed=afterA<=beforeA+1e-9))
f=[native.gate_logprob(t.h).detach().exp() for t in fields];ridge=effective_A_penalty(ns,len(panel))
expected=[]
for g in range(len(panel)):
    H=ridge*torch.eye(3);rhs=torch.zeros(3)
    for t,x in zip(fields,f):
        valid=t.observed[:,g];xx=x[valid];yy=t.counts[:,g][valid]
        w=1/(2*int(t.observed.sum()));H+=w*xx.T@xx;rhs+=w*xx.T@yy
    candidates=[]
    for active in itertools.product((-1,0,1),repeat=3):
        free=[i for i,v in enumerate(active) if v==0];fixed=[i for i,v in enumerate(active) if v!=0]
        a=torch.tensor([0. if v<=0 else 2. for v in active])
        if free:
            ff=torch.tensor(free);fixedidx=torch.tensor(fixed,dtype=torch.long)
            rr=rhs[ff]-(H[ff][:,fixedidx]@a[fixedidx] if fixed else 0.)
            a[ff]=torch.linalg.solve(H[ff][:,ff],rr)
        if bool((a>=-1e-9).all() and (a<=2+1e-9).all()):candidates.append((float(a@H@a-2*rhs@a),a))
    expected.append(min(candidates,key=lambda x:x[0])[1])
ck('batched_A_vs_exhaustive_box_active_set_oracle',native.A,torch.stack(expected),2e-5)
ck('A_penalty_exact_panel_dimension_normalization',ridge,.07/19,0.)
ck('observed_allzero_gene_not_dropped_or_fabricated',native.A[0],torch.zeros(3),2e-5)
for label,event,count,scope in (
    ('A',evA,len(panel),'fixed_H_conditional_quadratic_excess'),
    ('B',event,len(model.B),'local_first_order_only_NO_global_excess_bound')):
    certificate=event['native_certificate']
    checks.append(dict(name=label+'_integrated_certificate_covers_actual_retained_head',
        passed=certificate['outputs']==count and certificate['applies_to_retained_state']==event['accepted']
            and certificate['scope']==scope and certificate['numerator_sum']>=0
            and certificate['reference_energy_sum']>0))
    ck(label+'_certificate_block_sums_match_solver_summary',certificate['numerator_sum'],
        sum(b['native_certificate']['numerator_sum'] for b in event['blocks']))
for n in names:
    if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=pins[n]:raise RuntimeError('source changed during solver check')
result=dict(scope='invented solver conduct; no full-H/RNA scientific fit or real gain',source_pins=pins,
            checks=checks,passed=all(c['passed'] for c in checks),B_event=event,A_event=evA)
target=ROOT/'d405_full_native_solver_v039_result.json'
if target.exists():
    previous=json.loads(target.read_text());result['previous_attempts']=previous.get('previous_attempts',[])+[{k:v for k,v in previous.items() if k!='previous_attempts'}]
target.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('A_event','B_event','previous_attempts')},indent=2))
if not result['passed']:raise SystemExit(1)
