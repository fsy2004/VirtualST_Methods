"""Independent all-Walsh/native-GN conduct checks; invented inputs only."""
import copy
import hashlib
import io
import itertools
import json
import subprocess
import sys
from pathlib import Path
import torch
from work.research_hub_20261016.d405_joint_teacher_model import HField,TrainingField
from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig,prediction_state,predict_from_state
from work.research_hub_20261016.d405_overlap_fit_v039 import (
    OverlapFitSpec,initialize,full_objective,parameter_penalty,native_gene_statistics,
    simultaneous_box_qp,native_gn_blocks,fit_overlap,exact_posteriors)

torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(391)
ROOT=Path(__file__).resolve().parent
names=('d405_overlap_model_v039.py','d405_overlap_fit_v039.py','d405_overlap_initialization_v039.py')
pins={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
checks=[]
def ck(name,a,b,tol=1e-9):
    err=float((torch.as_tensor(a)-torch.as_tensor(b)).detach().abs().max())
    checks.append(dict(name=name,error=err,tolerance=tol,passed=err<=tol))
def makeH(name,n):
    return HField(name,tuple(f'{name}_{i}' for i in range(n)),torch.randn(n,768,dtype=torch.float32),
                  torch.randn(n,2),'invented_walsh','0'*64)
panel=tuple(f'g{i}' for i in range(10));aux=panel[:8]
h1,h2=makeH('a',4),makeH('b',3)
y1=(torch.arange(40).reshape(4,10)%4).double();y1[2,1]=float('nan');y1[3]=float('nan')
y2=(torch.arange(30).reshape(3,10)%5).double()
fields=(TrainingField(h1,'source_a',panel,y1,torch.isfinite(y1)),TrainingField(h2,'source_b',panel,y2,torch.isfinite(y2)))
contract=PartitionContract(panel,'invented_walsh',('source_a','source_b'),('excluded',),'invented independent groups')
config=OverlapConfig(programmes=3,representation=3,free_flat=True)
spec=OverlapFitSpec(outer_steps=1,m_steps=1,backtracks=6,initial_step=.001,native_steps=1,qp_steps=24,
                   prior_pair_penalty=.0003,prior_high_penalty=.0007,auxiliary_high_penalty=.0005,native_high_penalty=.0009)
p,_=initialize(fields,contract,aux,config,spec)
with torch.no_grad():
    for name,t in p.named_parameters():
        if name.startswith('flat_'):t.normal_(0.,.05)
    p.project_()
ck('Walsh_basis_orthonormal_uniform_state_metric',p.walsh_basis.T@p.walsh_basis/8,torch.eye(8),0.)
checks.append(dict(name='P3_nonredundant_allpair_dimensions',passed=p.Dr==4 and p.Dp==1 and p.edge_statistics.shape==(8,3)))
# x_old[j] = sign[j]*x_new[perm[j]]; all families transform together.
perm=(2,0,1);sign=(-1.,1.,-1.)
subsets=list(p.subsets);index={tuple(s):i for i,s in enumerate(subsets)}
S=torch.zeros(8,8)
for k,ss in enumerate(subsets):
    target=tuple(sorted(perm[j] for j in ss));factor=1.
    for j in ss:factor*=sign[j]
    S[index[target],k]=factor
q=copy.deepcopy(p)
with torch.no_grad():
    q.U.copy_(p.U@S[1:4,1:4].T);q.W.copy_(p.W@S[1:4,1:4].T)
    for attr,degrees in (('node_head',[1]),('edge_head',[2]),('flat_gate',[3])):
        old=getattr(p,attr);new=getattr(q,attr)
        ix=[i for i,s in enumerate(subsets) if len(s) in degrees]
        T=S[ix][:,ix]
        new.weight.copy_(T@old.weight);new.bias.copy_(T@old.bias)
    high=[i for i,s in enumerate(subsets) if len(s)>=2]
    q.flat_auxiliary.copy_(S[high][:,high]@p.flat_auxiliary)
    q.flat_lograte.copy_(S[high][:,high]@p.flat_lograte)
q.project_()
oldstates=p.spins[:,list(perm)]*torch.tensor(sign)
order=[next(i for i,row in enumerate(p.spins) if torch.equal(row,state)) for state in oldstates]
ck('allpair_high_prior_gauge_relabels_states',q.maps(h1)[1],p.maps(h1)[1][:,order])
ck('auxiliary_emissions_gauge_relabel_states',q.auxiliary_logprob(),p.auxiliary_logprob()[order])
ck('native_state_rates_gauge_relabel',q.state_logrates(),p.state_logrates()[order])
ck('all_native_outputs_gauge_invariant',q(h1),p(h1))
ck('degree_penalty_gauge_invariant',parameter_penalty(q,spec),parameter_penalty(p,spec),1e-12)
ck('FULL_composite_gauge_invariant',full_objective(q,fields,spec),full_objective(p,fields,spec))
# The complete native derivative is checked by autograd through the actual map.
stats=native_gene_statistics(p,fields,0,spec)
F=full_objective(p,fields,spec)
gb,gW,gh=torch.autograd.grad(F,(p.b,p.W,p.flat_lograte),retain_graph=True)
gradient=torch.cat((gb[:1],gW[0],gh[:,0]))
ck('native_GN_gradient_vs_complete_autograd',stats['gradient'],gradient)
H=stats['curvature']
checks.append(dict(name='native_GN_matrix_symmetric_PSD',passed=torch.allclose(H,H.T,atol=1e-12,rtol=0) and float(torch.linalg.eigvalsh(H).min())>=-1e-12))
stats2=native_gene_statistics(q,fields,0,spec)
ck('native_gradient_signed_permutation_equivariance',stats2['gradient'],S@stats['gradient'])
ck('native_GN_curvature_equivariance',stats2['curvature'],S@H@S.T)
damping=spec.native_damping_floor+spec.native_damping_relative*float(H.trace())/len(H)
mat=H+damping*torch.eye(8)
qp=simultaneous_box_qp(stats['gradient'],mat,-stats['bounds']-stats['theta'],stats['bounds']-stats['theta'],32,1e-10)
qp2=simultaneous_box_qp(stats2['gradient'],S@mat@S.T,-stats2['bounds']-stats2['theta'],stats2['bounds']-stats2['theta'],32,1e-10)
ck('finite_SIMULTANEOUS_QP_equivariance',qp2['direction'],S@qp['direction'])
checks.append(dict(name='QP_iterates_decrease_actual_quadratic',passed=all(b<=a for a,b in zip([0.]+qp['history'],qp['history']))))
before=float(F.detach());events=native_gn_blocks(p,fields,spec);events2=native_gn_blocks(q,fields,spec)
after=float(full_objective(p,fields,spec).detach())
checks.append(dict(name='native_GN_accepts_only_original_full_F_decrease',before=before,after=after,passed=after<=before))
ck('actual_native_GN_transaction_gauge_equivariance',p(h1),q(h1),2e-9)
checks.append(dict(name='native_GN_diagnostics_record_QP_KKT',passed=any('projected_KKT' in str(e) for e in events)))
fresh=makeH('newH',5);state=prediction_state(p,{'scope':'invented gauge checker'})
expected=predict_from_state(state,fresh)
buf=io.BytesIO();torch.save({'state':state,'H':vars(fresh)},buf)
code="""import sys,io,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField
from work.research_hub_20261016.d405_overlap_model_v039 import predict_from_state
torch.set_num_threads(1)
x=torch.load(io.BytesIO(sys.stdin.buffer.read()),weights_only=True)
print(json.dumps(predict_from_state(x['state'],HField(**x['H'])).tolist()))
"""
sub=subprocess.run([sys.executable,'-c',code],input=buf.getvalue(),capture_output=True,check=True)
ck('Walsh_fresh_process_new_H_prediction',expected,torch.tensor(json.loads(sub.stdout)),1e-12)
old=copy.deepcopy(state);old['schema']='d405.overlap.predictor.v039'
reject=False
try:predict_from_state(old,fresh)
except ValueError:reject=True
checks.append(dict(name='binary_schema_not_silently_reinterpreted',passed=reject))
fit=fit_overlap(fields,contract,aux,config,spec)
report=fit['report']
checks.append(dict(name='actual_whole_Walsh_EM_and_native_GN_nonincrease',initial=report['initial_objective'],final=report['final_objective'],passed=report['final_objective']<=report['initial_objective']))
checks.append(dict(name='native_B_blocks_present_in_whole_finite_fit',passed=any('native' in str(e) for e in report['events'])))
for name in names:
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=pins[name]:raise RuntimeError('source changed during check')
result=dict(scope='invented conduct only; no real efficacy, admission, identification or20percent claim',source_pins=pins,
            checks=checks,passed=all(c['passed'] for c in checks),native_events=events,finite_report=report)
target=ROOT/'d405_overlap_gauge_v039_result.json'
if target.exists():
    previous=json.loads(target.read_text());result['previous_attempts']=previous.get('previous_attempts',[])+[{k:v for k,v in previous.items() if k!='previous_attempts'}]
target.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('native_events','finite_report','previous_attempts')},indent=2))
if not result['passed']:raise SystemExit(1)
