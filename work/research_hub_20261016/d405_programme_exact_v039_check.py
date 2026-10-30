"""Finite exact-source oracle; no real data or model fitting."""
import hashlib
import itertools
import json
from pathlib import Path
import torch
from work.research_hub_20261016.d405_programme_exact_v039 import (
    source_joint,exact_loglik,exact_posterior,tight_negative_surrogate)

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
eta=torch.tensor([[.3,-.2],[-.4,.6]],requires_grad=True)
edge=torch.tensor([[.7],[-.3]],requires_grad=True)
b=torch.tensor([.2,.4],requires_grad=True)
W=torch.tensor([[.5,-.4],[-.2,.3]],requires_grad=True)
r=torch.tensor([1.3,2.1],requires_grad=True)
y=torch.tensor([[1.,float('nan')],[0.,3.]])
mask=torch.tensor([[True,False],[True,True]])
t=torch.tensor([.5,1.5]); weights=torch.tensor([.5,.5])
joint,logw,z=source_joint(eta,edge,b,W,r,y,mask,t,weights)
ll=exact_loglik(joint,logw)
post=exact_posterior(joint,logw)
q=tight_negative_surrogate(joint,logw,post)
checks=[]
def ck(name,a,c,tol=1e-10):
    e=float((torch.as_tensor(a)-torch.as_tensor(c)).detach().abs().max())
    checks.append(dict(name=name,error=e,tolerance=tol,passed=e<=tol))
# Independently enumerate every joint (T,Z1,Z2) state with public NB PMF.
terms=[]
for qi,z0,z1 in itertools.product(range(2),range(4),range(4)):
    term=weights[qi]
    for i,zi in enumerate((z0,z1)):
        scores=eta[i]@z.T+edge[i,0]*(z[:,0]*z[:,1])
        term=term*scores.softmax(0)[zi]
        rate=(b+W@z[zi]).exp()*t[qi]
        for g in range(2):
            if bool(mask[i,g]):
                nb=torch.distributions.NegativeBinomial(total_count=r[g],logits=(rate[g]/r[g]).log())
                term=term*nb.log_prob(y[i,g]).exp()
    terms.append(term)
ck('full_T_Z1_Z2_enumeration_likelihood',ll,torch.stack(terms).sum().log())
ck('frozen_exact_surrogate_tangent',q,-ll)
params=(eta,edge,b,W,r)
g1=torch.autograd.grad(-ll,params,retain_graph=True)
g2=torch.autograd.grad(q,params,retain_graph=True)
for name,a,c in zip(('eta','edges','b','W','dispersion'),g1,g2):
    ck('tangent_gradient_'+name,a,c)
# At a changed model the SAME frozen posterior upper bounds the new NLL.
j2,l2,_=source_joint(eta+.2,edge-.1,b+.3,W-.15,r+.1,y,mask,t,weights)
gap=float((tight_negative_surrogate(j2,l2,post)+exact_loglik(j2,l2)).detach())
checks.append(dict(name='frozen_surrogate_upper_bound_changed_parameters',gap=gap,passed=gap>=-1e-10))
wrong=torch.logsumexp(logw[:,None]+torch.logsumexp(joint,2),0).sum()
gap2=float((wrong-ll).abs().detach())
checks.append(dict(name='source_shared_likelihood_distinct_from_per_spot_source_mix',difference=gap2,passed=gap2>1e-5))
empty=torch.zeros_like(mask)
je,le,_=source_joint(eta,edge,b,W,r,torch.full_like(y,float('nan')),empty,t,weights)
ck('all_missing_source_loglik_zero',exact_loglik(je,le),0.)
pe=exact_posterior(je,le)
ck('all_missing_source_posterior_is_source_prior',pe[0],weights)
ck('all_missing_config_posterior_is_H_prior',pe[1][0],torch.exp(je[0]))
rejected=False
try:
    source_joint(eta,edge,b,W,r,y,mask,t,torch.tensor([.4,.6]))
except ValueError:
    rejected=True
checks.append(dict(name='non_mean_one_source_prior_rejected',passed=rejected))
bad_inputs = (
    ('rank_two_intercept',b[:,None],W,t,weights),
    ('rank_two_source_scale',b,W,t[:,None],weights[:,None]),
    ('finite_derived_overflow',torch.full_like(b,1e308),torch.full_like(W,1e308),t,weights),
)
for name,bb,ww,tt,vv in bad_inputs:
    rejected=False
    try:
        source_joint(eta,edge,bb,ww,r,y,mask,tt,vv)
    except (ValueError,FloatingPointError):
        rejected=True
    checks.append(dict(name=name+'_rejected',passed=rejected))
rejected=False
try:
    exact_posterior(torch.tensor([[[0.,float('-inf')]]]),torch.tensor([0.]))
except ValueError:
    rejected=True
checks.append(dict(name='impossible_states_outside_full_support_contract_rejected',passed=rejected))
for name,action in (
    ('finite_terms_overflow_source_sum',lambda:exact_loglik(torch.full((1,2,2),-1e308),torch.tensor([0.]))),
    ('finite_terms_overflow_source_posterior',lambda:exact_posterior(torch.full((1,2,2),-1e308),torch.tensor([0.]))),
    ('subnormal_shape',lambda:source_joint(eta,edge,b,W,torch.full_like(r,1e-320),y,mask,t,weights)),
):
    rejected=False
    try: action()
    except (ValueError,FloatingPointError): rejected=True
    checks.append(dict(name=name+'_rejected',passed=rejected))
root=Path(__file__).resolve().parent
result=dict(scope='exact finite-discrete source count algebra only; no scientific fitting or gain',
            checks=checks,passed=all(x['passed'] for x in checks),
            source_pins={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
                'd405_programme_exact_v039.py','d405_programme_exact_v039_check.py')})
target=root/'d405_programme_exact_v039_result.json'
previous=json.loads(target.read_text()) if target.exists() else None
attempts=(previous.get('attempts',[]) if previous else [])
if previous:
    attempts.append({k:v for k,v in previous.items() if k!='attempts'})
result['attempts']=attempts
target.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if not result['passed']: raise SystemExit(1)
