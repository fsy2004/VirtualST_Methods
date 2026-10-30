"""Actual whole-H overlap learner on invented counts, not efficacy evidence."""
import copy
import hashlib
import io
import itertools
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
import torch
from work.research_hub_20261016.d405_joint_teacher_model import HField,TrainingField
from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig,predict_from_state
from work.research_hub_20261016.d405_overlap_fit_v039 import (
    OverlapFitSpec,initialize,conditional_logjoint,exact_posteriors,full_objective,fit_overlap)
from work.research_hub_20261016.d405_programme_model_v039 import chain_log_partition

torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(390)
ROOT=Path(__file__).resolve().parent
files=('d405_overlap_model_v039.py','d405_overlap_fit_v039.py')
pins={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}
checks=[]
def ck(name,a,b,tol=1e-9):
    err=float((torch.as_tensor(a)-torch.as_tensor(b)).detach().abs().max())
    checks.append(dict(name=name,error=err,tolerance=tol,passed=err<=tol))
def hfield(name,n):
    return HField(name,tuple(f'{name}_{i}' for i in range(n)),torch.randn(n,768,dtype=torch.float32),
        torch.randn(n,2), 'invented_fullH','0'*64)
panel=tuple('abcdef');auxiliary=tuple('acbd')
h1,h2=hfield('f1',4),hfield('f2',3)
y1=torch.tensor([[0.,0.,0.,0.,1.,2.],[1.,2.,1.,0.,3.,1.],
                 [2.,float('nan'),1.,2.,0.,1.],[float('nan')]*6])
y2=torch.tensor([[1.,2.,0.,2.,1.,1.],[3.,1.,1.,0.,2.,0.],[0.,1.,2.,2.,1.,3.]])
fields=(TrainingField(h1,'S1',panel,y1,torch.isfinite(y1)),TrainingField(h2,'S2',panel,y2,torch.isfinite(y2)))
contract=PartitionContract(panel,'invented_fullH',('S1','S2'),('X',),'invented source isolation')
config=OverlapConfig(programmes=2,representation=3,gene_block=1)
spec=OverlapFitSpec(outer_steps=1,m_steps=2,backtracks=3,initial_step=.001)
p,init=initialize(fields,contract,auxiliary,config,spec)
f,lp,total=p.maps(h1);z=p.configurations
logits=torch.cat((torch.zeros(4,1),p.v[None,:]+z@p.U.T),1)
ck('unknown_auxiliary_probabilities_normalized',p.auxiliary_logprob().exp().sum(1),torch.ones(4))
ck('reference_row_logratio_gauge',p.auxiliary_logprob()[:,1:]-p.auxiliary_logprob()[:,:1],logits[:,1:])
ck('hypercube_auxiliary_logratio_parallelogram',logits[3]+logits[0],logits[1]+logits[2])
rates=p.state_logrates()
ck('hypercube_native_lograte_parallelogram',rates[3]+rates[0],rates[1]+rates[2])
native=p(h1)
ck('all_panel_auxiliary_total_H_only',native[:,list(p.A)].sum(1),total)
oracle=torch.zeros_like(native)
for i in range(len(h1.support_ids)):
    for state in range(4):
        for a,g in enumerate(p.A): oracle[i,g]+=total[i]*lp[i,state].exp()*logits[state].softmax(0)[a]
        for b,g in enumerate(p.B): oracle[i,g]+=lp[i,state].exp()*rates[state,b].exp()
ck('native_allpanel_vs_scalar_configuration_enumeration',native,oracle)
B=config.potential_bound
eta=B*torch.tanh(p.node_head(f)/B);J=B*torch.tanh(p.edge_head(f)/B)
tilted=torch.stack([torch.exp(p.b[g]+chain_log_partition(eta+p.W[g],J)-chain_log_partition(eta,J)) for g in range(len(p.B))],1)
ck('B_enumeration_vs_independent_tree_tilt',native[:,list(p.B)],tilted)
posterior=exact_posteriors(p,fields)
ref_native=torch.tensor(0.);ref_teacher=torch.tensor(0.)
for t in fields:
    ff,lpp,dd=p.maps(t.h)
    mm=p.native_from_maps(ff,lpp,dd)
    ref_native+=((mm[t.observed]-t.counts[t.observed])**2).sum()/(2*int(t.observed.sum()))
    complete=t.observed[:,list(p.A)].all(1)
    terms=[]
    for i in complete.nonzero().flatten().tolist():
        yy=t.counts[i,list(p.A)];N=int(yy.sum())
        prob=0.
        for state in range(4):
            mult=math.factorial(N)
            for aa in range(4):mult=mult/math.factorial(int(yy[aa]))*logits[state].softmax(0)[aa]**yy[aa]
            prob=prob+lpp[i,state].exp()*mult
        terms.append(-torch.log(prob))
    ref_teacher+=torch.stack(terms).sum()/(2*int(complete.sum()))
actual,parts=full_objective(p,fields,spec,components=True)
ck('native_source_entry_weights',parts['native_risk'],ref_native)
ck('conditional_multinomial_mixture_vs_scalar_PMF',parts['conditional_loss'],ref_teacher)
bound=full_objective(p,fields,spec,posterior)
ck('tight_composite_EM_bound',bound,actual)
pars=(p.U,p.W,p.v)
gg1=torch.autograd.grad(actual,pars,retain_graph=True)
gg2=torch.autograd.grad(bound,pars,retain_graph=True)
for name,a,b in zip(('U','W','v'),gg1,gg2):ck('tangent_full_gradient_'+name,a,b)
flat,_=initialize(fields,contract,auxiliary,replace(config,free_flat=True),spec)
common=dict(p.named_parameters())
checks.append(dict(name='sufficient_K_flat_shared_parameters_identical',passed=all(torch.equal(v,dict(flat.named_parameters())[k]) for k,v in common.items())))
ck('flat_zero_residual_initial_predictions_exact',flat(h1),p(h1),0.)
ck('flat_zero_residual_initial_FULL_objective_exact',full_objective(flat,fields,spec),actual,0.)
checks.append(dict(name='flat_has_all_K_states_and_charged_parameters',passed=len(flat.configurations)==4 and flat.extra_flat_parameters()>0,extra_parameters=flat.extra_flat_parameters()))
# Free a state interaction unavailable in the shared lograte factorization.
with torch.no_grad():flat.flat_lograte[3,0]=.4
checks.append(dict(name='flat_state_interaction_relaxes_programme_constraint',passed=not torch.allclose(flat.state_logrates()[3]+flat.state_logrates()[0],flat.state_logrates()[1]+flat.state_logrates()[2])))
ck('flat_B_perturbation_leaves_auxiliary_teacher',flat.auxiliary_logprob(),p.auxiliary_logprob(),0.)
result=fit_overlap(fields,contract,auxiliary,config,spec)
report=result['report']
checks.append(dict(name='actual_finite_complete_objective_nonincrease',initial=report['initial_objective'],final=report['final_objective'],passed=report['final_objective']<=report['initial_objective']))
checks.append(dict(name='every_finite_step_nonincreasing',passed=all(e['after']<=e['before'] for e in report['events'])))
new=hfield('new',5);state=result['prediction_state'];expected=predict_from_state(state,new)
buffer=io.BytesIO();torch.save(dict(state=state,H=vars(new)),buffer)
code="""import io,sys,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField
from work.research_hub_20261016.d405_overlap_model_v039 import predict_from_state
torch.set_num_threads(1)
x=torch.load(io.BytesIO(sys.stdin.buffer.read()),weights_only=True)
print(json.dumps(predict_from_state(x['state'],HField(**x['H'])).tolist()))
"""
sub=subprocess.run([sys.executable,'-c',code],input=buffer.getvalue(),capture_output=True,check=True)
ck('fresh_process_newH_reload',expected,torch.tensor(json.loads(sub.stdout)),1e-12)
ck('subset_keeps_full_H_context',expected[[3,1]],predict_from_state(state,new,(new.support_ids[3],new.support_ids[1])),2e-6)
edgefree,_=initialize(fields,contract,auxiliary,replace(config,edge_zero=True),spec)
checks.append(dict(name='actual_edge_zero_control_removes_edge_head',passed=edgefree.edge_head is None))
native_only=fit_overlap(fields,contract,auxiliary,config,replace(spec,alpha=0))
checks.append(dict(name='actual_alpha0_native_fit_finite',passed=math.isfinite(native_only['report']['final_objective'])))
for n in files:
    if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=pins[n]:raise RuntimeError('source changed while executing')
output=dict(scope='invented fullH/native counts only; no scientific utility or fitting admission',source_pins=pins,
    checks=checks,passed=all(c['passed'] for c in checks),finite_report=report)
(ROOT/'d405_overlap_joint_v039_result.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({k:v for k,v in output.items() if k!='finite_report'},indent=2))
if not output['passed']:raise SystemExit(1)
