"""Independent tiny invented full-H allocation checks, no scientific claim.

Only writes its owned JSON/MD receipts; every attempted version is preserved.
Run with the canonical module namespace from the sole repository root.
"""
import base64
import copy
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
from work.research_hub_20261016.d405_joint_teacher_model import HField, TrainingField
from work.research_hub_20261016.d405_joint_teacher_fit import PartitionContract
from work.research_hub_20261016 import d405_allocation_model_v039 as M
from work.research_hub_20261016 import d405_allocation_fit_v039 as F

HERE = Path(__file__).resolve().parent
RESULT = HERE/'d405_allocation_joint_v039_result.json'
MD = HERE/'d405_allocation_joint_v039_result.md'
SOURCE_NAMES = ('d405_joint_teacher_model.py', 'd405_joint_teacher_fit.py',
                'd405_allocation_model_v039.py', 'd405_allocation_fit_v039.py', Path(__file__).name)


def field(name, n, shift):
    x = torch.sin(torch.arange(n*768,dtype=torch.float32).reshape(n,768)*.021+shift)*.3
    return HField(name, tuple(f'{name}_{i}' for i in range(n)), x,
                  torch.arange(n*2,dtype=torch.float64).reshape(n,2), 'invented-allocation-768', 'a'*64)


def fixture():
    # Non-adjacent/reversed auxiliary pair checks output order and A/B partition.
    panel = ('target0','auxsecond','target1','auxfirst')
    auxiliary = ('auxfirst','auxsecond')
    y0 = torch.tensor([[2.,2.,1.,1.], [0.,0.,4.,0.], [float('nan')]*4,
                       [3.,float('nan'),2.,2.]],dtype=torch.float64)
    y1 = torch.tensor([[1.,3.,0.,2.],[4.,1.,2.,1.]],dtype=torch.float64)
    y2 = torch.tensor([[2.,float('nan'),1.,2.]],dtype=torch.float64)
    fields = (TrainingField(field('invented_A',4,0), 'invented_patientA', panel,y0,torch.isfinite(y0)),
              TrainingField(field('invented_B',2,1), 'invented_patientB', panel,y1,torch.isfinite(y1)),
              TrainingField(field('invented_C',1,2), 'invented_patientC', panel,y2,torch.isfinite(y2)))
    contract = PartitionContract(panel,'invented-allocation-768',tuple(t.source_id for t in fields),
                                  ('invented_excluded',),'invented patient=source IDs only')
    return fields, contract, auxiliary


def reference(predictor, fields, spec, frozen=None):
    """Reconstruct ALL terms and gradients independently from declared maps.

    Representation uses actual whole-H encoder, then independently applies every
    head and native/binomial equation. No objective/native_from_maps helper.
    """
    sources = sorted({t.source_id for t in fields})
    E = {s:sum(int(t.observed.sum()) for t in fields if t.source_id==s) for s in sources}
    Q = {s:sum(sum(bool(row[predictor.A[0]] and row[predictor.A[1]]) for row in t.observed) for t in fields if t.source_id==s) for s in sources}
    c = predictor.config
    p0 = c.probability_floor+(1-2*c.probability_floor-c.emission_gap)*torch.sigmoid(predictor.emission_raw[0])
    p1 = p0+c.emission_gap+(1-c.probability_floor-p0-c.emission_gap)*torch.sigmoid(predictor.emission_raw[1])
    ps = (p0,p1)
    native = predictor.emission_raw.new_zeros(())
    teacher = native.clone()
    means, joints, posts = [], [], []
    for j,t in enumerate(fields):
        f = predictor.encoder(t.h,predictor.scaler).exp()
        a = c.probability_floor+(1-2*c.probability_floor)*torch.sigmoid((f@predictor.activity_head.weight.T+predictor.activity_head.bias).flatten())
        d = c.total_lower+(c.total_upper-c.total_lower)*torch.sigmoid((f@predictor.total_head.weight.T+predictor.total_head.bias).flatten())
        rows, fieldjoint = [], []
        for i in range(len(t.counts)):
            probability = (1-a[i])*p0+a[i]*p1
            cols = []
            for g in range(len(predictor.panel)):
                if g == predictor.A[0]:
                    val = d[i]*probability
                elif g == predictor.A[1]:
                    val = d[i]*(1-probability)
                else:
                    b = predictor.B.index(g)
                    if c.free_B:
                        val = c.mean_lower+(c.mean_upper-c.mean_lower)*torch.sigmoid(predictor.free_B_head.weight[b]@f[i]+predictor.free_B_head.bias[b])
                    else:
                        val = (1-a[i])*predictor.c[b,0]+a[i]*predictor.c[b,1]
                        if c.nested_B:
                            features = torch.cat((f[i],a[i,None]))
                            residual = predictor.nested_B_head.weight[b]@features+predictor.nested_B_head.bias[b]
                            x = (val-c.mean_lower)/(c.mean_upper-c.mean_lower)
                            # Independent direct odds form; production uses the
                            # cancellation-safe expm1 correction instead.
                            val = c.mean_lower+(c.mean_upper-c.mean_lower)*x/(x+(1-x)*torch.exp(-residual))
                cols.append(val)
                if bool(t.observed[i,g]):
                    native = native+(val-t.counts[i,g])**2/(len(sources)*E[t.source_id])
            rows.append(torch.stack(cols))
            if bool(t.observed[i,predictor.A[0]] and t.observed[i,predictor.A[1]]):
                y0,y1 = (float(t.counts[i,g]) for g in predictor.A)
                logcoef = math.lgamma(y0+y1+1)-math.lgamma(y0+1)-math.lgamma(y1+1)
                fieldjoint.append(torch.stack([torch.log(1-a[i])+logcoef+y0*torch.log(p0)+y1*torch.log1p(-p0),
                                               torch.log(a[i])+logcoef+y0*torch.log(p1)+y1*torch.log1p(-p1)]))
        means.append(torch.stack(rows))
        joint = torch.stack(fieldjoint) if fieldjoint else p0.new_empty((0,2))
        joints.append(joint)
        posts.append(joint.softmax(1).detach())
        if spec.alpha > 0 and Q[t.source_id]:
            if frozen is None:
                value = -torch.logsumexp(joint,1).sum()
            else:
                q = frozen[j]
                # Independent finite sum, zero slots use continuous 0log0 limit.
                value = sum(q[i,k]*(math.log(float(q[i,k]))-joint[i,k])
                            for i in range(len(q)) for k in range(2) if float(q[i,k]) > 0)
            teacher = teacher+value/(len(sources)*Q[t.source_id])
    penalty = spec.ridge*sum(torch.sum(parameter.to(torch.float64)**2) for parameter in predictor.parameters())
    return native+spec.alpha*teacher+penalty, means, joints, tuple(posts), (native,teacher,penalty)


def gamma_poisson_joint(y, pi, t, total, shape):
    n = sum(y)
    return math.exp(math.lgamma(shape+n)-math.lgamma(shape)+shape*math.log(shape)
                    +n*math.log(t*total)-(shape+n)*math.log(shape+t*total)
                    +sum(yy*math.log(pp)-math.lgamma(yy+1) for yy,pp in zip(y,pi)))


def main(receipt):
    torch.set_num_threads(1)
    started = time.perf_counter()
    def ck(name, condition, detail=None):
        if time.perf_counter()-started > 60:
            raise RuntimeError('60s computation cap exceeded')
        receipt['checks'].append({'name':name,'passed':bool(condition),'detail':detail})
    def close(x,y,tol=1e-9):
        return torch.allclose(torch.as_tensor(x,dtype=torch.float64),torch.as_tensor(y,dtype=torch.float64),atol=tol,rtol=tol)
    def rejects(name,fn):
        try:
            fn()
        except (ValueError,TypeError,RuntimeError,FloatingPointError):
            ck(name,True)
        else:
            ck(name,False)
    fields,contract,auxiliary = fixture()
    config = M.AllocationConfig(representation=3,total_upper=30.,mean_upper=20.)
    spec = F.AllocationFitSpec(outer_steps=2,m_steps=1,backtracks=5,initial_step=.001)
    p,init = F.initialize(fields,contract,auxiliary,config,spec)
    truth,means,joints,post,parts = reference(p,fields,spec)
    actual,components = F.full_objective(p,fields,spec,components=True)
    ck('independent complete source-weighted native A+B binomial mixture ridge objective',close(actual,truth),{'actual':float(actual),'reference':float(truth)})
    ck('independent native maps and original gene order',all(close(p(t.h),m) for t,m in zip(fields,means)))
    ck('independent binomial joints and exact responsibilities including N0',all(close(F.conditional_logjoint(p,t),j) for t,j in zip(fields,joints)) and all(close(x,y) for x,y in zip(F.exact_posteriors(p,fields),post)))
    ck('native risk unchanged for no-eligible source',components['native_risk']>0 and F.denominators(p,fields)[2][fields[2].source_id]==0 and close(components['native_risk'],float(parts[0])))
    ck('A pair sums exactly to predicted H-only total',all(close(p(t.h)[:,list(p.A)].sum(1),p.maps(t.h)[2]) for t in fields))
    ps = p.emissions()
    ck('ordered unknown emissions interior and separated',float(ps[0])>config.probability_floor and float(ps[1])<1-config.probability_floor and float(ps[1]-ps[0])>=config.emission_gap)
    bound = F.full_objective(p,fields,spec,post)
    ck('tight full objective value',close(bound,actual))
    params = tuple(p.parameters())
    gradients = torch.autograd.grad(actual,params,retain_graph=True,allow_unused=True)
    expected = torch.autograd.grad(truth,params,retain_graph=True,allow_unused=True)
    bounded = torch.autograd.grad(bound,params,allow_unused=True)
    ck('complete independent objective gradient all production parameters',all((x is None and y is None) or (x is not None and y is not None and close(x,y)) for x,y in zip(gradients,expected)))
    ck('tight complete surrogate gradient all production parameters',all((x is None and y is None) or (x is not None and y is not None and close(x,y)) for x,y in zip(gradients,bounded)))
    raw = p.emission_raw.detach().clone()
    with torch.no_grad():
        p.emission_raw.add_(torch.tensor([.15,-.1],dtype=torch.float64))
    offactual = F.full_objective(p,fields,spec)
    offbound = F.full_objective(p,fields,spec,post)
    independent_bound = reference(p,fields,spec,post)[0]
    ck('off-point complete surrogate majorization and independent entropy',float(offbound-offactual)>=-1e-10 and close(offbound,independent_bound))
    with torch.no_grad():
        p.emission_raw.copy_(raw)
    native_spec = replace(spec,alpha=0.,ridge=0.)
    actual_native = F.full_objective(p,fields,native_spec)
    native_gradient = torch.autograd.grad(actual_native,p.emission_raw)[0]
    independent_native_gradient = torch.autograd.grad(reference(p,fields,native_spec)[0],p.emission_raw)[0]
    ck('shared emissions receive actual native-A gradient',float(native_gradient.abs().max())>1e-7 and close(native_gradient,independent_native_gradient))
    frozen_counts = tuple(t.counts.clone() for t in fields)
    sentinels = tuple(replace(t,counts=torch.where(t.observed,t.counts,torch.full_like(t.counts,float('inf')))) for t in fields)
    ck('missing sentinels never read in complete objective',close(F.full_objective(p,fields,spec),F.full_objective(p,sentinels,spec)))
    ck('partial A and allmissing rows excluded only from teacher',F.conditional_logjoint(p,fields[0]).shape==(2,2) and F.conditional_logjoint(p,fields[2]).shape==(0,2))
    ck('N0 likelihood exactly1 and posterior equals activity',close(torch.logsumexp(F.conditional_logjoint(p,fields[0])[1],0),0.,1e-12) and close(F.exact_posteriors(p,fields)[0][1,1],p.maps(fields[0].h)[1][1]))
    rejects('held patient fitting contract rejected',lambda:F.initialize(fields,replace(contract,fitting_sources=contract.fitting_sources[:-1]),auxiliary,config,spec))
    rejects('query rejects TrainingField with RNA',lambda:p(fields[0]))
    q1,_ = F.initialize(fields,contract,auxiliary,config,spec)
    q2,_ = F.initialize(fields,contract,auxiliary,replace(config,free_B=True),spec)
    shared = [name for name in q1.state_dict() if name!='c']
    ck('free-B control identical actual shared initializer tensors',all(torch.equal(q1.state_dict()[name],q2.state_dict()[name]) for name in shared))
    ck('free-B control initial full-panel native predictions matched',all(close(q1(t.h),q2(t.h)) for t in fields))
    free_value,free_means,_,_,_ = reference(q2,fields,spec)
    ck('free-B actual full positive head objective',q2.c is None and q2.free_B_head is not None and close(F.full_objective(q2,fields,spec),free_value) and all(close(q2(t.h),m) for t,m in zip(fields,free_means)))
    output = F.fit_allocation(fields,contract,auxiliary,config,spec)
    receipt['finite_fit_report'] = output['report']
    ck('complete finite objective monotonicity and declared step budgets',output['report']['final_objective']<=output['report']['initial_objective'] and all(e['after']<=e['before'] and e['trials']<=spec.backtracks for e in output['report']['events']))
    ck('fitting targets remain unmodified including missing NaNs',all(torch.equal(t.counts[t.observed],before[t.observed]) and torch.equal(t.counts.isnan(),before.isnan()) for t,before in zip(fields,frozen_counts)))
    rejected,_ = F.initialize(fields,contract,auxiliary,config,spec)
    old = {k:v.clone() for k,v in rejected.state_dict().items()}
    # A one-trial enormous finite proposal checks the actual implementation's
    # restoration path without substituting the acceptance objective.
    event = F._step(rejected,fields,replace(spec,initial_step=1e8,backtracks=1),F.exact_posteriors(rejected,fields))
    receipt['rejection_event'] = event
    ck('finite harmful proposal rejected with exact full-state restoration',not event['accepted'] and all(torch.equal(rejected.state_dict()[k],v) for k,v in old.items()))
    logjoint_original = F.conditional_logjoint
    def forbidden_teacher(*args,**kwargs):
        raise RuntimeError('alpha0 must not evaluate conditional RNA teacher')
    try:
        F.conditional_logjoint = forbidden_teacher
        native_output = F.fit_allocation(fields,contract,auxiliary,config,replace(spec,alpha=0.))
    finally:
        F.conditional_logjoint = logjoint_original
    ck('alpha0 actual native removal never touches teacher',native_output['report']['components']['conditional_loss']==0. and native_output['report']['final_objective']<=native_output['report']['initial_objective'])
    freed = F.fit_allocation(fields,contract,auxiliary,replace(config,free_B=True),spec)
    receipt['free_B_fit_report'] = freed['report']
    ck('free-B control actual initialize-fit-native interface',freed['prediction_state']['config']['free_B'] and freed['report']['final_objective']<=freed['report']['initial_objective'])
    loaded = M.predictor_from_state(output['prediction_state'])
    ck('p0 p1 remain saved lawful prediction ancestors',torch.equal(loaded.emission_raw,output['prediction_state']['predictor_tensors']['emission_raw']) and close(loaded.emissions(),torch.tensor(output['report']['p'],dtype=torch.float64)))
    newh = field('invented_new_H_only',2,3)
    prediction = M.predict_from_state(output['prediction_state'],newh)
    ck('query subset uses whole field context without RNA total',close(M.predict_from_state(output['prediction_state'],newh,(newh.support_ids[1],)),prediction[1:2]))
    altered = copy.deepcopy(output['prediction_state']); altered['predictor_tensors']['emission_raw'][0]+=.1
    ck('saved emissions materially affect A query but not B at fixed H',not close(M.predict_from_state(altered,newh)[:,list(loaded.A)],prediction[:,list(loaded.A)]) and close(M.predict_from_state(altered,newh)[:,list(loaded.B)],prediction[:,list(loaded.B)]))
    bad = copy.deepcopy(output['prediction_state']); bad['posterior']=[]
    rejects('query artifact rejects posterior nuisance insertion',lambda:M.predictor_from_state(bad))
    payload = {'state':output['prediction_state'],'H':{'field_id':newh.field_id,'support_ids':list(newh.support_ids),'features':newh.features,'positions':newh.positions,'feature_identity':newh.feature_identity,'payload_sha256':newh.payload_sha256}}
    buffer=io.BytesIO();torch.save(payload,buffer)
    child = """import io,sys,base64,json,torch
from work.research_hub_20261016.d405_joint_teacher_model import HField
from work.research_hub_20261016.d405_allocation_model_v039 import predict_from_state
torch.set_num_threads(1)
p=torch.load(io.BytesIO(base64.b64decode(sys.stdin.read())),weights_only=True,map_location='cpu')
p['H']['support_ids']=tuple(p['H']['support_ids'])
print(json.dumps(predict_from_state(p['state'],HField(**p['H'])).tolist()))
"""
    result=subprocess.run([sys.executable,'-c',child],input=base64.b64encode(buffer.getvalue()).decode(),text=True,capture_output=True,cwd=HERE.parents[1],timeout=25)
    ck('fresh process saved-state full new-H prediction',result.returncode==0 and close(torch.tensor(json.loads(result.stdout),dtype=torch.float64),prediction),result.stderr[-1000:] or None)
    # Independent source-shared T and Gamma-U integration: evaluate joint count
    # mass, not a product of separately source-mixed support likelihoods.
    yy=((1,2),(2,0)); aa=(.3,.6); pp=(.2,.7); totals=(.7,3.2); shapes=(.8,2.4)
    allocation = math.prod(sum((1-aa[i] if z==0 else aa[i])*math.comb(sum(yy[i]),yy[i][0])*pp[z]**yy[i][0]*(1-pp[z])**yy[i][1] for z in (0,1)) for i in range(2))
    ratios=[]
    for scales in ((.4,1.6),(.8,1.2)):
        numerator=0.;denominator=0.
        for scalar in scales:
            denominator+=.5*math.prod(math.exp(math.lgamma(shapes[i]+sum(yy[i]))-math.lgamma(shapes[i])-math.lgamma(sum(yy[i])+1)+shapes[i]*math.log(shapes[i]/(shapes[i]+scalar*totals[i]))+sum(yy[i])*math.log(scalar*totals[i]/(shapes[i]+scalar*totals[i]))) for i in range(2))
            for states in itertools.product((0,1),repeat=2):
                numerator+=.5*math.prod((1-aa[i] if states[i]==0 else aa[i])*gamma_poisson_joint(yy[i],(pp[states[i]],1-pp[states[i]]),scalar,totals[i],shapes[i]) for i in range(2))
        ratios.append(numerator/denominator)
    ck('joint source scalar and block-shared Gamma cancel given full totals',all(abs(ratio-allocation)<1e-12 for ratio in ratios),{'conditional_allocation':allocation,'integrated_joint_ratios':ratios})
    m0,m1=.8*math.exp(-.8),.2*math.exp(-.2)
    missing_actual=(.75*m0+.25*m1)/(m0+m1)
    ck('arbitrary missing-gene renormalization counterexample retained',abs(missing_actual-.5935175523841687)<1e-14 and abs(missing_actual-.5)>.09,{'actual':missing_actual,'naive_original_gate':.5})
    ck('gene-private Gamma conditional is not multinomial',all(abs((1/3)-v)>.08 for v in (.25,.5,.25)),{'actual_N2_Y1_probabilities':[1/3]*3,'binomial':[.25,.5,.25]})
    # Changed source: actual nested residual branch, tested separately from the
    # older independent sigmoid head (which remains a nonnested rival).
    nested_config=replace(config,nested_B=True)
    nested,_=F.initialize(fields,contract,auxiliary,nested_config,spec)
    common,_=F.initialize(fields,contract,auxiliary,config,spec)
    ck('nested control same actual common parameter seeds',all(torch.equal(nested.state_dict()[name],x) for name,x in common.state_dict().items()))
    ck('nested residual weights and biases exactly zero',all(bool((parameter==0).all()) for parameter in nested.nested_B_head.parameters()))
    nvalue,nparts=F.full_objective(nested,fields,spec,components=True)
    cvalue,cparts=F.full_objective(common,fields,spec,components=True)
    ck('nested zero exact native prediction objective and ridge containment',all(torch.equal(nested(t.h),common(t.h)) for t in fields) and torch.equal(nvalue,cvalue) and nparts==cparts)
    rejects('independent and nested B modes exclusive',lambda:replace(config,nested_B=True,free_B=True).validate())
    base=torch.tensor([config.mean_lower,1.,7.,config.mean_upper],dtype=torch.float64,requires_grad=True)
    zero=torch.zeros_like(base,requires_grad=True)
    response=M.nested_bounded_response(base,zero,config.mean_lower,config.mean_upper)
    dx,dr=torch.autograd.grad(response.sum(),(base,zero))
    xx=(base.detach()-config.mean_lower)/(config.mean_upper-config.mean_lower)
    ck('zero residual branch retains analytic nonzero interior derivative',torch.equal(response,base) and close(dx,torch.ones_like(dx)) and close(dr,(config.mean_upper-config.mean_lower)*xx*(1-xx)) and bool((dr[1:-1]>0).all()))
    base2=torch.tensor([config.mean_lower,1.,7.,config.mean_upper],dtype=torch.float64,requires_grad=True)
    res2=torch.tensor([-5.,-2.,3.,5.],dtype=torch.float64,requires_grad=True)
    response2=M.nested_bounded_response(base2,res2,config.mean_lower,config.mean_upper)
    xx=(base2-config.mean_lower)/(config.mean_upper-config.mean_lower)
    denominator=xx+(1-xx)*torch.exp(-res2)
    odds=config.mean_lower+(config.mean_upper-config.mean_lower)*xx/denominator
    derivative=torch.autograd.grad(response2.sum(),res2)[0]
    analytic=(config.mean_upper-config.mean_lower)*xx*(1-xx)*torch.exp(-res2)/denominator**2
    ck('perturbed rational expm1 response and analytic residual derivative',close(response2,odds) and close(derivative,analytic))
    gridbase=torch.tensor([config.mean_lower,1.,7.,config.mean_upper],dtype=torch.float64)[:,None].expand(4,5)
    gridr=torch.tensor([-60.,-1.,0.,1.,60.],dtype=torch.float64)[None,:].expand(4,5)
    grid=M.nested_bounded_response(gridbase,gridr,config.mean_lower,config.mean_upper)
    ck('nested response bounds and exact x0 x1 endpoint values',bool(torch.isfinite(grid).all()) and bool((grid>=config.mean_lower-1e-12).all()) and bool((grid<=config.mean_upper+1e-12).all()) and torch.equal(grid[0],gridbase[0]) and torch.equal(grid[-1],gridbase[-1]))
    nparams=tuple(nested.parameters())
    ng=torch.autograd.grad(F.full_objective(nested,fields,spec),nparams,allow_unused=True)
    independent_nested=reference(nested,fields,spec)[0]
    nr=torch.autograd.grad(independent_nested,nparams,allow_unused=True)
    residual_grads=[g for (name,_),g in zip(nested.named_parameters(),ng) if name.startswith('nested_B_head.')]
    ck('nested zero residual full objective gradient is live and independently correct',all((left is None and right is None) or (left is not None and right is not None and close(left,right)) for left,right in zip(ng,nr)) and any(float(g.abs().max())>1e-8 for g in residual_grads))
    original_native=[nested(t.h).detach() for t in fields]
    original_teacher=[F.conditional_logjoint(nested,t).detach() for t in fields]
    with torch.no_grad():
        nested.nested_B_head.bias.fill_(.2)
        nested.nested_B_head.weight[0,0]=.1
    changed_native=[nested(t.h).detach() for t in fields]
    ck('perturbed nested residual changes B only and leaves A teacher intact',any(not close(left[:,list(nested.B)],right[:,list(nested.B)]) for left,right in zip(original_native,changed_native)) and all(torch.equal(left[:,list(nested.A)],right[:,list(nested.A)]) for left,right in zip(original_native,changed_native)) and all(torch.equal(joint,F.conditional_logjoint(nested,t)) for joint,t in zip(original_teacher,fields)))
    perturbed_reference=reference(nested,fields,spec)[0]
    ck('perturbed nested complete objective independently reconstructed',close(F.full_objective(nested,fields,spec),perturbed_reference))
    nested_output=F.fit_allocation(fields,contract,auxiliary,nested_config,spec)
    receipt['nested_B_fit_report']=nested_output['report']
    ck('actual nested finite fit accepts changes with full objective decrease',nested_output['report']['response_control']=='nested_B' and nested_output['report']['initial_objective']==output['report']['initial_objective'] and nested_output['report']['final_objective']<=nested_output['report']['initial_objective'] and any(event['accepted'] for event in nested_output['report']['events']) and any(bool((value!=0).any()) for name,value in nested_output['prediction_state']['predictor_tensors'].items() if name.startswith('nested_B_head.')))
    nested_saved=M.predictor_from_state(nested_output['prediction_state'])
    ck('nested saved residual tensor closure and configuration retained',nested_saved.config.nested_B and all(torch.equal(nested_saved.state_dict()[name],value) for name,value in nested_output['prediction_state']['predictor_tensors'].items() if name.startswith('nested_B_head.')))
    payload['state']=nested_output['prediction_state']
    buffer=io.BytesIO();torch.save(payload,buffer)
    result=subprocess.run([sys.executable,'-c',child],input=base64.b64encode(buffer.getvalue()).decode(),text=True,capture_output=True,cwd=HERE.parents[1],timeout=25)
    ck('fresh process nested finite-fit saved-state new-H prediction',result.returncode==0 and close(torch.tensor(json.loads(result.stdout),dtype=torch.float64),M.predict_from_state(nested_output['prediction_state'],newh)),result.stderr[-1000:] or None)
    receipt['nested_scope']='strict function containment via zero residual; not an actual tied-fit warm-start or optimum/usefulness claim'
    receipt['compute_seconds']=time.perf_counter()-started


if __name__=='__main__':
    receipt={'schema':'d405.allocation.independent_source_check.v1','checks':[],
             'source_pins':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCE_NAMES},
             'scope':'tiny invented CPU whole-H conduct only; no real data, fit, held panel, tuning or scientific endpoint',
             'scientific_goal_status':'UNPROVEN; no score toward >=20 percent real goal'}
    try:
        main(receipt)
        receipt['passed']=all(row['passed'] for row in receipt['checks'])
    except Exception:
        receipt['passed']=False;receipt['failure']=traceback.format_exc()
    prior=json.loads(RESULT.read_text(encoding='utf-8')) if RESULT.exists() else {'attempts':[]}
    prior['attempts'].append(receipt);prior['latest_passed']=receipt['passed']
    RESULT.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    failures=[row['name'] for row in receipt['checks'] if not row['passed']]
    MD.write_text('# D405 allocation full-H independent construction check\n\n'
                  +f"Latest: {'PASS' if receipt['passed'] else 'FAIL'}; {sum(row['passed'] for row in receipt['checks'])}/{len(receipt['checks'])} checks. Preserved attempts: {len(prior['attempts'])}.\n\n"
                  +'Complete source-balanced native A+B risk, conditional binomial likelihood, tight surrogate, gradients, actual finite controls, rejection restoration, saved p ancestors and fresh-process H-only prediction are checked on tiny invented counts. Joint shared-scalar/Gamma cancellation and arbitrary missing-gene failure are independently reconstructed.\n\n'
                  +('Failed properties: '+', '.join(failures)+'.\n\n' if failures else '')
                  +'The changed nested_B branch additionally checks exact zero prediction/objective/ridge containment, common seeds, live analytic residual derivative, endpoint bounds, B-only perturbation, actual finite updates, and fresh-process nested prediction. free_B remains a distinct nonnested comparator. Strict function containment is not a claim of an implemented tied-fit warm-start, better algorithmic optimum, or usefulness.\n\n'
                  +'Exact source pins and all finite accepted/rejected outcomes are in JSON. No scientific benefit, real fit, selection, original-panel adequacy or >=20% endpoint is established.\n',encoding='utf-8')
    print(json.dumps({'passed':receipt['passed'],'checks':len(receipt['checks']),'failed':failures,'failure':receipt.get('failure')},indent=2))
    sys.exit(0 if receipt['passed'] else 1)
