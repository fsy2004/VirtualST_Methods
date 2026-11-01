"""Independent finite-distribution/custom-VJP native program checks, invented only."""
import os,sys,time,json,traceback,subprocess,uuid,itertools,math
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def decimal_reference(a,b,W,v,y,mask,which,precision=430):
    """ONE-site direct96-state probabilities and analytic scores, Decimal only.
    Positive variance uses actual sqrt/division, even at1e-300; exact0 uses the
    second-amplitude probability derivative rather than a floating FD.
    """
    from decimal import Decimal,localcontext
    with localcontext() as ctx:
        ctx.prec=precision;D=lambda x:Decimal.from_float(float(x));aa=[[D(z) for z in row] for row in a[0]]
        bb=list(map(D,b));ww=list(map(D,W));vv=list(map(D,v));yy=[int(z) for z in y[0]];mm=mask[0]
        P=Decimal(0);derivative=Decimal(0);zero=vv[which]==0
        for node,prior in zip((-1,0,1),map(Decimal,('.25','.5','.25'))):
            s=1+node*vv[0].sqrt()
            for signs in itertools.product((-1,1),repeat=5):
                base=[bb[g]+sum(aa[g][k]*(1+signs[k]*vv[k+1].sqrt()) for k in range(4)) for g in range(len(b))]
                relative=[1+signs[4]*vv[5].sqrt()*ww[g] for g in range(len(b))]
                rate=[s*base[g]*relative[g] for g in range(len(b))]
                prob=Decimal(1)
                for g in range(len(b)):
                    if mm[g]:prob*=(-rate[g]).exp()*rate[g]**yy[g]/Decimal(math.factorial(yy[g]))
                if zero:
                    # At0 the repeated signs/nodes are exact duplicates. Each
                    # summand's second derivative has coefficient1/2(local) or
                    #1/4(patient); average original priors still sums to1.
                    if which==0:increment=[base[g]*relative[g] for g in range(len(b))];factor=Decimal('.25')
                    elif which==5:increment=[s*base[g]*ww[g] for g in range(len(b))];factor=Decimal('.5')
                    else:increment=[s*aa[g][which-1]*relative[g] for g in range(len(b))];factor=Decimal('.5')
                    B=sum((Decimal(yy[g])/rate[g]-1)*increment[g] for g in range(len(b)) if mm[g])
                    C=sum(Decimal(yy[g])*increment[g]**2/rate[g]**2 for g in range(len(b)) if mm[g])
                    score=factor*(B*B-C)
                else:
                    if which==0:dr=[node*base[g]*relative[g]/(2*vv[0].sqrt()) for g in range(len(b))]
                    elif which==5:dr=[s*base[g]*ww[g]*signs[4]/(2*vv[5].sqrt()) for g in range(len(b))]
                    else:dr=[s*aa[g][which-1]*relative[g]*signs[which-1]/(2*vv[which].sqrt()) for g in range(len(b))]
                    score=sum((Decimal(yy[g])/rate[g]-1)*dr[g] for g in range(len(b)) if mm[g])
                weight=prior/32;P+=weight*prob;derivative+=weight*prob*score
        return float(P.ln()),float(derivative/P)

def distribution_checks(M):
    import numpy as np,torch
    V=np.array([[.7,.2,.5,.3],[.3,.8,.5,.7]]);f=np.array([[1.,2.,.5,1.5],[1.4,.7,2.,1.]])
    a=f[:,None,:]*V[None];b=np.array([.4,.6]);W=np.array([.7,.9]);v=np.array([.09,.04,.07,.03,.06,.08])
    y=np.array([[0.,2.],[3.,1.]]);mask=np.ones_like(y,bool);detail=M.likelihood_details(a,b,W,v,y,mask)
    signs=np.array(list(itertools.product((-1.,1.),repeat=5)));base=b[None,None,:]+np.einsum('igk,zk->izg',a,1+signs[:,:4]*np.sqrt(v[1:5]))
    rates=base*(1+signs[:,4,None]*np.sqrt(v[5])*W)[None,:,:]
    probabilities=[];node_local=[];mean=np.zeros(4);second=np.zeros((4,4))
    for s,prior in zip((1-np.sqrt(v[0]),1.,1+np.sqrt(v[0])),(.25,.5,.25)):
        probabilities.append(prior*np.prod(np.mean(np.exp(np.sum(y[:,None,:]*np.log(s*rates)-s*rates-np.vectorize(math.lgamma)(y+1)[:,None,:],axis=2)),axis=1)))
        node_local.append(np.mean(np.exp(np.sum(y[:,None,:]*np.log(s*rates)-s*rates-np.vectorize(math.lgamma)(y+1)[:,None,:],axis=2)),axis=1))
        for i,j in itertools.product(range(32),repeat=2):
            r=np.r_[s*rates[0,i],s*rates[1,j]];weight=prior/1024;mean+=weight*r;second+=weight*np.outer(r,r)
    expected_log=math.log(sum(probabilities));assert abs(detail['logP']-expected_log)<1e-12
    wrong=math.log(np.prod(np.array([.25,.5,.25])@np.array(node_local)));assert abs(wrong-expected_log)>1e-4
    mu=b+a.sum(2);cov=second-np.outer(mean,mean)+np.diag(mean);reference=np.zeros((4,4))
    for i,g,j,h in itertools.product(range(2),repeat=4):
        value=v[0]/2*mu[i,g]*mu[j,h]
        if i==j:
            program=sum(v[k+1]*a[i,g,k]*a[i,h,k] for k in range(4))
            value+=(1+v[0]/2)*(program*(1+v[5]*W[g]*W[h])+v[5]*W[g]*W[h]*mu[i,g]*mu[i,h])
            if g==h:value+=mu[i,g]
        reference[2*i+g,2*j+h]=value
    np.testing.assert_allclose(mean,mu.ravel(),atol=1e-13);np.testing.assert_allclose(cov,reference,atol=2e-13)
    # Independent ordinary torch law, not the model custom VJP implementation.
    at=M.S.tensor(a).requires_grad_(True);bt=M.S.tensor(b).requires_grad_(True);wt=M.S.tensor(W).requires_grad_(True);vt=M.S.tensor(v).requires_grad_(True)
    z=M.S.tensor(signs);r=(bt[None,None,:]+torch.einsum('igk,zk->izg',at,1+z[:,:4]*torch.sqrt(vt[1:5])))*(1+z[:,4,None]*torch.sqrt(vt[5])*wt)[None]
    logs=[]
    for node,prior in zip((-1,0,1),(.25,.5,.25)):
        rr=(1+node*torch.sqrt(vt[0]))*r;ell=(M.S.tensor(y)[:,None,:]*torch.log(rr)-rr-torch.lgamma(M.S.tensor(y+1))[:,None,:]).sum(2)
        logs.append(math.log(prior)+(torch.logsumexp(ell,1)-math.log(32)).sum())
    direct=torch.logsumexp(torch.stack(logs),0);grad=torch.autograd.grad(direct,(at,bt,wt,vt))
    errors=[]
    for key,g in zip(('a_gradient','b_gradient','W_gradient','variance_gradient'),grad):errors.append(float(np.max(np.abs(detail[key]-g.numpy()))))
    assert max(errors)<1e-10,errors
    empty=mask.copy();empty[1]=False;masked=M.likelihood_details(a,b,W,v,y,empty)
    one=M.likelihood_details(a[:1],b,W,v,y[:1],empty[:1]);assert abs(masked['logP']-one['logP'])<1e-12
    # Actual public custom first-order primitive must reproduce these gradients.
    aa=M.S.tensor(a).requires_grad_(True);bb=M.S.tensor(b).requires_grad_(True);ww=M.S.tensor(W).requires_grad_(True);vv=M.S.tensor(v).requires_grad_(True)
    logP,info=M.CountMarginal.apply(aa,bb,ww,vv,M.S.tensor(y),torch.as_tensor(mask), 'joint',math.inf)
    cg=torch.autograd.grad(logP,(aa,bb,ww,vv))
    for actual,expected in zip(cg,grad):np.testing.assert_allclose(actual.numpy(),expected.numpy(),atol=1e-10)
    # Direct Decimal96-state score reference at zero and strictly positive tiny
    # variances. No positive value is replaced by a boundary limit.
    decimal_rows=[]
    for which in range(6):
        for value in (0.,1e-8,1e-40,1e-300):
            variance=v.copy();variance[which]=value
            actual=M.likelihood_details(a[:1],b,W,variance,y[:1],mask[:1])
            lp,score=decimal_reference(a[:1],b,W,variance,y[:1],mask[:1],which)
            error=abs(actual['variance_gradient'][which]-score)
            assert error<=1e-11+1e-9*abs(score),(which,value,error,score,actual['variance_gradient'][which])
            assert abs(actual['logP']-lp)<1e-11
            decimal_rows.append(dict(variance_index=which,value=value,score=score,absolute_error=error,precision=actual['numerics']['precision']))
    zero=np.zeros(6);collapsed=M.likelihood_details(a[:1],b,W,zero,y[:1],mask[:1])
    zero_errors=[]
    for which in range(6):
        lp,score=decimal_reference(a[:1],b,W,zero,y[:1],mask[:1],which)
        error=abs(collapsed['variance_gradient'][which]-score);assert error<1e-11;zero_errors.append(error)
    return dict(shared_patient_logP_error=abs(detail['logP']-expected_log),wrong_sitewise_logP_difference=wrong-expected_log,
        exact_mean_and_covariance_with_tau_u=True,covariance_max_error=float(np.max(np.abs(cov-reference))),
        ordinary_and_custom_first_order_gradient_max=max(errors),empty_site_likelihood_identity=True,
        simultaneous_all_zero_variance_score_errors=zero_errors,Decimal96state_scores=decimal_rows)

def scalar_guards(M):
    import numpy as np
    from decimal import Decimal,localcontext
    rows=[]
    for x in (0.,1e-8,.001):
        with localcontext() as c:
            c.prec=100;d=Decimal.from_float(x);ex=d.exp();em=(-d).exp()
            atan=Decimal(1) if not x else ((1+d).ln()-(1-d).ln())/(2*d)
            tan=Decimal(1) if not x else (ex-em)/(ex+em)/d
            errA=abs(Decimal.from_float(float(M.atanhc(np.array(x))))-atan)
            errT=abs(Decimal.from_float(float(M.tanhc(np.array(x))))-tan)
            boundA=d**12/(13*(1-d*d)) if x else Decimal(0)
            boundT=d**12/(Decimal(math.factorial(13))*(1-d*d/210)) if x else Decimal(0)
        assert float(errA)<3e-16+float(boundA) and float(errT)<3e-16+float(boundT)
        rows.append(dict(x=x,atanhc_error=float(errA),tanhc_error=float(errT),atanhc_tail_bound=float(boundA),sinhc_tail_bound=float(boundT)))
    # Strict abs+relative agreement rejects a small absolute discrepancy near0.
    original=M._decimal_patient
    from decimal import Decimal
    calls=0
    def disagree(*args,**kw):
        nonlocal calls
        calls+=1;answer=original(*args,**kw)
        return (Decimal(0),Decimal('5e-11') if calls==1 else Decimal(0),answer[2],answer[3])
    M._decimal_patient=disagree
    try:
        try:M.patient_marginal(np.zeros((1,2)),np.ones((1,2)),np.ones(1),.04)
        except M.NumericalIncomplete:pass
        else:raise AssertionError('nearzero two-precision disagreement falsely accepted')
    finally:M._decimal_patient=original
    try:M.patient_marginal(np.zeros((1,2)),np.ones((1,2)),np.ones(1),.04,deadline=-1.)
    except M.B.R5.BudgetExpired:pass
    else:raise AssertionError('expired Decimal routine returned')
    tiny=np.nextafter(0.,1.);smallest=M.patient_marginal(-np.ones((1,2)),np.ones((1,2)),np.ones(1),tiny)
    assert smallest[4]['precision']<=512 and abs(smallest[1]+.25)<1e-12
    try:M.patient_marginal(np.full((1,2),np.inf),np.ones((1,2)),np.ones(1),.04)
    except M.NumericalIncomplete:pass
    else:raise AssertionError('nonfinite sufficient statistics accepted')
    return dict(primitives=rows,strict_absolute_relative_precision_guard=True,expired_precision_guard=True,
        smallest_float_variance=tiny,smallest_float_precision=smallest[4]['precision'],smallest_float_score=smallest[1],nonfinite_input_rejected=True)

def integrated_checks(M,p):
    import numpy as np,torch,copy
    from work.research_hub_20261016.d407_scene_transfer_check_v044c import fixture
    bank,original,query=fixture(M.S,p);fields=[]
    for f in original:
        ff=dict(f,y=f['y'][:,:2].copy(),mask=f['mask'][:,:2].copy());ff['y'][:,1]=0.;fields.append(ff)
    fields[0]['mask'][0]=False # empty site still belongs to the H field
    problems={mode:M.prepare_problem(bank,fields,mode) for mode in M.MODES};joint=problems['joint'];setup=joint['parameters']
    init=setup['initial'];active=setup['active'];unit=(init[active]-setup['lower'][active])/(setup['upper'][active]-setup['lower'][active])
    pred=setup['predictive'];initial_predictions=[];reports={}
    for mode,problem in problems.items():
        cfg=problem['parameters'];np.testing.assert_array_equal(cfg['initial'][pred],init[pred])
        pp=M.parameters(M.S.tensor(cfg['initial']),problem);mu=torch.cat([pp['b']+M.formation(f,pp,problem['D'])@pp['V'].T for f in problem['frames']])
        initial_predictions.append(mu.numpy());np.testing.assert_allclose(pp['V'].sum(0).numpy(),np.ones(4),atol=1e-14)
        np.testing.assert_allclose(float((pp['W']**16).sum()),1.,atol=1e-14)
        ix=cfg['active'];uu=(cfg['initial'][ix]-cfg['lower'][ix])/(cfg['upper'][ix]-cfg['lower'][ix]);value=M.evaluate(problem,uu)
        raw=sum(float((f['weight']*(pp['b']+M.formation(f,pp,problem['D'])@pp['V'].T-f['y'])**2).sum()) for f in problem['frames'])
        np.testing.assert_allclose(value['R'],raw,atol=1e-12)
        np.testing.assert_allclose(value['J'],raw/problem['Q']+value['numerics']['N']+value['numerics']['ridge']+value['numerics']['variance_prior'],atol=1e-12)
        np.testing.assert_allclose(value['numerics']['variance_prior'],.01*float(pp['variance'].sum())/6,atol=1e-14)
        if mode=='mean_only':assert value['numerics']['N']==0.
        if mode=='poisson':
            oracle=sum(float((f['weight']*((pp['b']+M.formation(f,pp,problem['D'])@pp['V'].T)-f['y']*torch.log(pp['b']+M.formation(f,pp,problem['D'])@pp['V'].T)+torch.lgamma(f['y']+1))).sum()) for f in problem['frames'])
            np.testing.assert_allclose(value['numerics']['N'],oracle,atol=1e-12)
        assert problem['source_observed_gene_counts'][1]>0 and problem['mplus'][1]==1e-5
        shifted=uu.copy();shifted[0]+=.02;sv=M.evaluate(problem,shifted)
        expected=1e-4*.02**2/len(pred)
        np.testing.assert_allclose(sv['numerics']['ridge'],expected,atol=1e-14)
        reports[mode]=dict(active_parameters=len(ix),R=value['R'],N=value['numerics']['N'],variance_prior=value['numerics']['variance_prior'],predictor_ridge_same=expected)
    for mean in initial_predictions[1:]:np.testing.assert_array_equal(mean,initial_predictions[0])
    value=M.evaluate(joint,unit);rng=np.random.default_rng(990405);errors={};eps=2e-5
    for name,(sl,shape) in setup['layout'].items():
        indexes=sorted(set((sl.start,sl.stop-1)));maximum=0.
        for fullindex in indexes:
            k=int(np.flatnonzero(active==fullindex)[0]);up=unit.copy();um=unit.copy();up[k]+=eps;um[k]-=eps
            fd=(M.evaluate(joint,up)['J']-M.evaluate(joint,um)['J'])/(2*eps);maximum=max(maximum,abs(fd-value['g'][k]))
        assert maximum<2e-6,(name,maximum);errors[name]=maximum
    direction_errors=[]
    for _ in range(3):
        d=rng.normal(size=len(unit));d/=np.linalg.norm(d)
        fd=(M.evaluate(joint,unit+eps*d)['J']-M.evaluate(joint,unit-eps*d)['J'])/(2*eps)
        err=abs(fd-float(value['g']@d));assert err<2e-6;direction_errors.append(err)
    # Native mean is independent of all variance and nuisance-shape parameters.
    altered=init.copy();altered[setup['layout']['variance'][0]]=.4;altered[setup['layout']['xi'][0]]=2.
    p0=M.parameters(M.S.tensor(init),joint);p1=M.parameters(M.S.tensor(altered),joint)
    for frame in joint['frames']:
        np.testing.assert_array_equal((p0['b']+M.formation(frame,p0,joint['D'])@p0['V'].T).numpy(),(p1['b']+M.formation(frame,p1,joint['D'])@p1['V'].T).numpy())
    # Before-pool nonlinearity: same weighted mean tokens do not imply same f.
    frame=copy.deepcopy(joint['frames'][0]);frame['local'][:]=0.;frame['local'][:,0,0]=-2.;frame['local'][:,1,0]=2.;frame['weights'][:]=.25
    simple={name:torch.zeros_like(p0[name]) for name in ('w','context_u','cls_q','field_r','beta')};simple['w'][:,0]=1.
    actual=M.formation(frame,simple,joint['D']);pooled=(frame['weights'][:,:,None]*frame['local']).sum(1)@simple['w'].T
    wrong=torch.logaddexp(torch.zeros_like(pooled),pooled)*joint['D']/(8*math.log(2))
    assert float(torch.max(torch.abs(actual-wrong)))>1e-3
    # Positive WHOLE-field circuit: only the explicit field map is active. A
    # different site's context changes site0's f, though site0 H is unchanged.
    whole=copy.deepcopy(joint['frames'][0]);other=copy.deepcopy(whole)
    np.testing.assert_allclose(whole['field_context'].numpy(),whole['context'].mean(0).numpy(),atol=1e-14,rtol=0)
    other['context'][1,0]+=3.;other['field_context']=other['context'].mean(0)
    field_only={name:torch.zeros_like(p0[name]) for name in ('w','context_u','cls_q','field_r','beta')}
    field_only['field_r'][:,0]=1.
    first=M.formation(whole,field_only,joint['D']);second=M.formation(other,field_only,joint['D'])
    delta_context=3./len(whole['context'])
    expected_first=torch.logaddexp(torch.tensor(0.),whole['field_context'][0])*joint['D']/(8*math.log(2))
    expected_second=torch.logaddexp(torch.tensor(0.),whole['field_context'][0]+delta_context)*joint['D']/(8*math.log(2))
    np.testing.assert_allclose(first[0].numpy(),float(expected_first),atol=1e-13)
    np.testing.assert_allclose(second[0].numpy(),float(expected_second),atol=1e-13)
    assert float(torch.max(torch.abs(second[0]-first[0])))>1e-3
    # Source-only support failures, no held input used; all-zero observed retained.
    missing=copy.deepcopy(fields)
    for f in missing:f['mask'][:,1]=False
    state,unsupported=M.fit(missing,dict(panel=['signal','zero'],mode='joint'))
    assert state is None and unsupported['status']=='INVALID_FITTING_SUPPORT'
    empty=copy.deepcopy(fields);empty[0]['mask'][:]=False
    state,empty_report=M.fit(empty,dict(panel=['signal','zero'],mode='joint'))
    assert state is None and empty_report['status']=='INVALID_FITTING_SUPPORT'
    return bank,fields,query,joint,dict(modes=reports,block_coordinate_J_gradient_errors=errors,full_random_direction_errors=direction_errors,
        unconditional_raw_mean_risk_exact=True,noise_changes_mean_identical=True,signature_and_Lp16_gauges=True,
        before_token_pool_nonlinearity_confirmed=True,wholefield_other_site_context_changes_first_site_f=True,
        wholefield_positive_effect=float(torch.max(torch.abs(second[0]-first[0]))),source_only_support_failures=True,empty_H_site_retained=True)

def actual_fit(M,fields,query,problem,p):
    import numpy as np
    state,report=M.fit(fields,dict(panel=['signal','zero'],mode='joint'))
    assert state is not None,'single invented fit failed to return numerical state'
    assert state['meta']['fitting']['numerical_precision_cap']==512
    np.savez(p/'state.npz',**state['arrays']);dump(p/'meta.json',state['meta']);dump(p/'query.json',query);dump(p/'fit_report.json',report)
    prediction=M.predict(state,query,{})
    bank=problem['bank'];tokens=np.asarray(bank.data['tokens'][query['rows']]);weights=np.asarray(bank.data['weights'][query['rows']])
    np.save(p/'query_tokens.npy',tokens);np.save(p/'query_weights.npy',weights)
    field=M.make_Hfield(roi_id=query['case'],ids=query['ids'],complete_ids=query['ids'],tokens=tokens,weights=weights,encoding=state['meta']['encoding_contract'])
    np.testing.assert_array_equal(M.predict_Hfield(state,field),prediction)
    np.testing.assert_array_equal(M.predict_Hfield(state,field,requested_ids=[query['ids'][1]]),prediction[1:2])
    selected=dict(query,requested_ids=[query['ids'][1]])
    np.testing.assert_array_equal(M.predict(state,selected,{}),prediction[1:2])
    singleton=dict(query,ids=[query['ids'][1]],rows=[query['rows'][1]])
    try:M.predict(state,singleton,{})
    except ValueError:pass
    else:raise AssertionError('singleton substituted for complete H field')
    # Fresh pure query closure is filled against the frozen public H-field API.
    np.save(p/'expected_prediction.npy',prediction)
    proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_native_program_check_v044d','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=30)
    (p/'fresh.log').write_bytes(proc.stdout+proc.stderr);assert proc.returncode==0,(proc.stdout+proc.stderr).decode(errors='replace')
    np.testing.assert_array_equal(prediction,np.load(p/'fresh_prediction.npy',allow_pickle=False))
    return dict(status=report['status'],accepted_steps=report.get('accepted_steps'),report=report,
        requested_IDs_after_full_field=True,singleton_field_rejected=True,fresh_pure_H_mean_exact=True,
        public_typed_Hfield_new_ROI_no_bank_sourceRNA_or_posteriors=True,legacy_same_bank_adapter_restriction_retained=True)

def perform(p):
    import torch
    torch.set_num_threads(1)
    from work.research_hub_20261016 import d407_native_program_v044d as M
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    sha=M.H.sha(Path(M.__file__));helper=M.H.sha(Path(M.B.__file__));start=time.monotonic();mem=memory()
    checks=dict(distribution=distribution_checks(M),scalar_precision=scalar_guards(M));memory()
    bank,fields,query,problem,integrated=integrated_checks(M,p);checks['integrated']=integrated;memory()
    checks['single_actual_cold_fit']=actual_fit(M,fields,query,problem,p)
    assert M.H.sha(Path(M.__file__))==sha and M.H.sha(Path(M.B.__file__))==helper
    return dict(status='PASS',model_sha256=sha,bounded_helper_sha256=helper,checker_sha256=M.H.sha(Path(__file__)),checks=checks,
        scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-start,memory_before=mem,memory_after=memory(),
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,CPU_float64=True,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['Finite invented distribution and first-order checks only; no Hessian/identification/scientific gain claim',
            'Two source patients cannot identify deployment amplitude law; H-only mean is not capture prediction',
            'Bounded SciPy callback contracts reused from prior immutable R5 checks'])

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np,torch
        torch.set_num_threads(1)
        from work.research_hub_20261016 import d407_native_program_v044d as M
        from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
        memory();p=Path(sys.argv[2]);meta=json.loads((p/'meta.json').read_text());query=json.loads((p/'query.json').read_text())
        with np.load(p/'state.npz',allow_pickle=False) as loaded:arrays={k:loaded[k] for k in loaded.files}
        field=M.make_Hfield(roi_id=query['case'],ids=query['ids'],complete_ids=query['ids'],tokens=np.load(p/'query_tokens.npy',allow_pickle=False),weights=np.load(p/'query_weights.npy',allow_pickle=False),encoding=meta['encoding_contract'])
        def fail(*a,**kw):raise RuntimeError('pure H query attempted source bank/RNA/posterior/fitting access')
        M.fit=M.evaluate=M.prepare_problem=M.likelihood_details=M.patient_marginal=M.CountMarginal=M.H.rows=M.H.Bank=M.H.sha=M.E.native=M.S._scaler=fail
        np.save(p/'fresh_prediction.npy',M.predict_Hfield(dict(arrays=arrays,meta=meta),field));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_native_program_constructed_v044d'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_native_program_check_v044d','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(proc.stdout+proc.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=proc.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r);print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
