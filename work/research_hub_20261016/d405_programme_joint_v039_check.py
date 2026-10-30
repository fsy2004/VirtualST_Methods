"""Actual full-H programme prototype on invented counts: conduct, not efficacy."""
import hashlib
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
import torch
from work.research_hub_20261016.d405_joint_teacher_model import HField,TrainingField
from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract
from work.research_hub_20261016.d405_programme_model_v039 import (
    ProgrammeConfig,chain_log_partition,chain_moments,predict_from_state)
from work.research_hub_20261016.d405_programme_fit_v039 import (
    ProgrammeFitSpec,initialize,full_objective,fit_programme,local_profile,gamma_kl)
from work.research_hub_20261016.d405_programme_oracle_v039 import enumerated,augmented

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(39)
ROOT=Path(__file__).resolve().parent
pins={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
    'd405_programme_model_v039.py','d405_programme_fit_v039.py')}
checks=[]
def ck(name,a,b,tol=1e-9):
    error=float((torch.as_tensor(a)-torch.as_tensor(b)).detach().abs().max())
    checks.append(dict(name=name,error=error,tolerance=tol,passed=error<=tol))
def field(name,n):
    return HField(name,tuple(f'{name}_{i}' for i in range(n)),torch.randn(n,768,dtype=torch.float32),
                  torch.randn(n,2,dtype=torch.float64),'invented_768','0'*64)
panel=('g0','g1','g2')
h1,h2=field('A',3),field('B',2)
y1=torch.tensor([[0.,2.,1.],[float('nan')]*3,[3.,float('nan'),2.]])
y2=torch.tensor([[1.,0.,3.],[2.,4.,1.]])
fields=(TrainingField(h1,'source_A',panel,y1,torch.isfinite(y1)),
        TrainingField(h2,'source_B',panel,y2,torch.isfinite(y2)))
contract=PartitionContract(panel,'invented_768',('source_A','source_B'),('excluded_X',),'invented isolated sources')
config=ProgrammeConfig(programmes=2,representation=3,gene_block=1,checkpoint_blocks=False)
spec=ProgrammeFitSpec(outer_steps=1,q_sweeps=1,model_steps=1,backtracks=3,initial_step=.001)
p,d,q=initialize(fields,contract,config,spec)
u=torch.tensor([.3,-.4],requires_grad=True); edge=torch.tensor([.7],requires_grad=True)
z,prob,A=enumerated(u,edge)
ck('production_partition_vs_independent_enumeration',chain_log_partition(u,edge),A)
_,rho,pair=chain_moments(u,edge)
ck('production_marginals_vs_enumeration',rho,prob@z)
ck('production_edge_marginal_vs_enumeration',pair,prob@(z[:,:-1]*z[:,1:]))
# Independently reconstruct COMPLETE weighted objective by full z enumeration.
ref_risk=p.b.new_zeros(()); ref_neg=p.b.new_zeros(())
for j,t in enumerate(fields):
    s=q.sources.index(t.source_id)
    weight=1/(2*int(t.observed.sum()))
    eta,J=p.prior(t.h)
    for i in range(len(t.counts)):
        zz,pp,Ap=enumerated(eta[i],J[i])
        _,qq,Aq=enumerated(q.nodes[j][i],q.edges[j][i])
        rates=(p.b[None,:]+zz@p.W.T).exp()
        mean=pp@rates
        obs=t.observed[i]; yy=t.counts[i,obs]
        ref_risk=ref_risk+weight*((mean[obs]-yy)**2).sum()
        kl=(qq*(qq.log()-pp.log())).sum()
        B=qq@rates; elog=p.b+(qq@zz)@p.W.T
        rr=d.r[obs]; aa=rr+yy; dd=rr+(q.a[s]/q.d[s])*B[obs]
        ell=augmented(yy,B[obs],elog[obs],rr,q.a[s],q.d[s],aa,dd)
        ref_neg=ref_neg+weight*(kl-ell)
for s,t in enumerate(fields):
    ref_neg=ref_neg+gamma_kl(q.a[s],q.d[s],config.source_shape)/(2*int(t.observed.sum()))
pen=spec.ridge*(sum((x.double()**2).sum() for x in p.parameters())+(d.r**2).sum())
actual,parts=full_objective(p,d,q,fields,spec,components=True)
ck('full_native_risk_with_missing_rows_vs_enumeration',parts['native_risk'],ref_risk)
ck('full_source_weighted_ELBO_vs_augmented_enumeration',parts['weighted_negative_elbo'],ref_neg)
ck('complete_production_objective_vs_independent_enumeration',actual,ref_risk+spec.alpha*ref_neg+pen)
# Check actual q second-derivative path against finite differences.
grad=torch.autograd.grad(actual,q.nodes[0],retain_graph=True)[0][0,0]
eps=1e-5
with torch.no_grad(): q.nodes[0][0,0]+=eps
plus=full_objective(p,d,q,fields,spec)
with torch.no_grad(): q.nodes[0][0,0]-=2*eps
minus=full_objective(p,d,q,fields,spec)
with torch.no_grad(): q.nodes[0][0,0]+=eps
ck('actual_q_tree_gradient_vs_central_difference',grad,(plus-minus)/(2*eps),2e-7)
result=fit_programme(fields,contract,config,spec)
report=result['report']
checks.append(dict(name='actual_finite_fit_complete_objective_nondecrease_rejected',
                   initial=report['initial_objective'],final=report['final_objective'],
                   passed=report['final_objective']<=report['initial_objective']+1e-10))
checks.append(dict(name='every_transaction_nonincreasing',passed=all(e['after']<=e['before']+1e-10 for e in report['events'])))
new=field('new_H',4)
pred=predict_from_state(result['prediction_state'],new)
buf=io.BytesIO()
torch.save(dict(state=result['prediction_state'],H=dict(field_id=new.field_id,support_ids=new.support_ids,
    features=new.features,positions=new.positions,feature_identity=new.feature_identity,payload_sha256=new.payload_sha256)),buf)
code="""import sys,io,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField
from work.research_hub_20261016.d405_programme_model_v039 import predict_from_state
torch.set_num_threads(1)
x=torch.load(io.BytesIO(sys.stdin.buffer.read()),weights_only=True)
print(json.dumps(predict_from_state(x['state'],HField(**x['H'])).tolist()))
"""
sub=subprocess.run([sys.executable,'-c',code],input=buf.getvalue(),capture_output=True,check=True)
ck('fresh_process_new_H_prediction_only_reload',pred,torch.tensor(json.loads(sub.stdout)),1e-12)
ck('target_subset_retains_full_H_context',pred[[2,0]],predict_from_state(result['prediction_state'],new,(new.support_ids[2],new.support_ids[0])),2e-6)
checks.append(dict(name='query_artifact_excludes_fitting_private_tensors',passed=not any(x in result['prediction_state'] for x in ('counts','observed','q','dispersion','source_posteriors'))))
# Edge-free is an actual architectural removal; q remains a likelihood posterior.
pe,de,qe=initialize(fields,contract,replace(config,edge_zero=True),spec)
ck('edge_zero_control_prior_edges_exact_zero',pe.prior(h1)[1],torch.zeros(3,1))
single=replace(config,programmes=1)
ps,ds,qs=initialize(fields,contract,single,spec)
checks.append(dict(name='one_programme_empty_edge_objective_finite',passed=bool(torch.isfinite(full_objective(ps,ds,qs,fields,spec)))))
after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in pins}
if pins!=after: raise RuntimeError('source changed during execution')
out=dict(scope='Invented H/counts only; actual full prototype conduct, no scientific efficacy',source_pins=pins,
         checks=checks,passed=all(c['passed'] for c in checks),finite_report=report)
(ROOT/'d405_programme_joint_v039_result.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='finite_report'},indent=2))
if not out['passed']:raise SystemExit(1)
