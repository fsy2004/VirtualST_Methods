"""Independent constructed stable-count, convex-root and implicit-chain audits."""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_count_native_v043g as G
E=G.E;H=G.H

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def perform(directory):
    import numpy as np
    from decimal import Decimal,localcontext
    tail_metrics=[];native_scale_test=3.7
    baseline_probe=np.array([1e-5,.1,1.,100.,10000.]);scale_probe=baseline_probe/np.log(2.)
    np.testing.assert_allclose(scale_probe*G.softplus(np.zeros(5)),baseline_probe,rtol=1e-15)
    np.testing.assert_allclose(scale_probe*G.softplus(np.full(5,np.log(3.))),2*baseline_probe,rtol=1e-15)
    for eta in (-1000.,-100.,-20.,-10.,0.,20.,1000.):
        mu,lm,s,u,h=G.count_stats(np.array([eta]),np.array([3.]),native_scale_test)
        with localcontext() as ctx:
            ctx.prec=80;t=Decimal(str(eta)).exp();m=(1+t).ln() if eta>-100 else t # controlled tiny-tail oracle
            ss=1-(-m).exp() if eta>-100 else t;rr=ss/m;uu=Decimal(str(native_scale_test))*ss-Decimal(3)*rr
            # At -1000 Decimal1-exp(-m) loses subtraction; analytic first terms exact at this precision.
            dd=rr-(-m).exp() if eta>-100 else m/2
            hh=Decimal(str(native_scale_test))*ss*(-m).exp()+Decimal(3)*rr*dd
            logm=Decimal(str(native_scale_test)).ln()+m.ln()
        assert np.isfinite(lm).all() and h[0]>=0 and abs(lm[0]-float(logm))<1e-10
        assert abs(u[0]-float(uu))<1e-10 and abs(h[0]-float(hh))<1e-10,(eta,u,h,uu,hh)
        tail_metrics.append(dict(eta=eta,mu=float(mu[0]),logmu=float(lm[0]),u=float(u[0]),h=float(h[0])))
    increment_errors=[]
    for eta in (-100.,-11.,.2,20.,1000.):
        for step in (-1e-12,1e-8,1.5):
            actual=float(G.count_loss_increment(np.array([eta]),np.array([step]),np.array([3.]),native_scale_test)[0])
            with localcontext() as ctx:
                ctx.prec=100;e=Decimal(str(eta));d=Decimal(str(step));m=(1+e.exp()).ln();n=(1+(e+d).exp()).ln();expected=Decimal(str(native_scale_test))*(n-m)-Decimal(3)*(n.ln()-m.ln())
            error=abs(actual-float(expected));assert error<1e-11*max(1.,abs(float(expected)))
            increment_errors.append(error)
    rng=np.random.default_rng(405);phi=rng.normal(scale=.5,size=(5,32));y=np.array([[0.,0.],[1.,0.],[3.,0.],[0.,0.],[2.,0.]]);w=np.full_like(y,1/10)
    head=G.count_head(phi,y,w,{})
    # Independent dense Newton uses the direct eta derivatives, not mu-series implementation.
    X=np.column_stack((phi/np.sqrt(32),np.ones(5)));lam=.05;reference=np.zeros((33,2))
    for gene in range(2):
        b=np.zeros(33);native_scale=head['native_baseline_scale'][gene]
        def direct(beta):
            eta=X@beta;t=np.log1p(np.exp(eta));mu=native_scale*t;s=1/(1+np.exp(-eta));d=s*(1-s);r=s/t;uu=native_scale*s-y[:,gene]*r;hh=native_scale*d+y[:,gene]*(r*r-d/t)
            loss=float((w[:,gene]*(mu-y[:,gene]*np.log(mu))).sum()+lam/2*(beta@beta));grad=X.T@(w[:,gene]*uu)+lam*beta;A=X.T@((w[:,gene]*hh)[:,None]*X)+lam*np.eye(33);return loss,grad,A
        for _ in range(100):
            value,grad,A=direct(b)
            if np.linalg.norm(grad)<1e-13:break
            step=-np.linalg.solve(A,grad);t=1.
            for _ in range(40):
                if direct(b+t*step)[0]<=value+1e-4*t*float(grad@step):break
                t*=.5
            b+=t*step
        reference[:,gene]=b
    np.testing.assert_allclose(head['beta'],reference,atol=1e-8)
    assert head['report']['maximum_normalized_head_residual']<=1e-10 and head['report']['maximum_native_mean_error_bound']<=1e-5
    assert ((head['native_baseline_scale']*G.softplus(X@head['beta']))[:,1]>0).all() # all-zero gene remains smooth positive
    # Nontrivial strong-convexity mean bound around a perturbed head, not only root roundoff.
    b=head['beta'][:,0]+rng.normal(scale=.01,size=33);mu,lm,s,u,h=G.count_stats(X@b,y[:,0],head['native_baseline_scale'][0]);score=X.T@(w[:,0]*u)+lam*b;bound=head['native_baseline_scale'][0]*np.sqrt(2)*np.linalg.norm(score)/lam
    q=rng.normal(size=(4,32));q=np.tanh(q);Q=np.column_stack((q/np.sqrt(32),np.ones(4)));actual=float(np.max(np.abs(head['native_baseline_scale'][0]*(G.softplus(Q@b)-G.softplus(Q@reference[:,0])))));assert actual<=bound+1e-10
    # Inject a wrong SPD solve to demonstrate bounded head failure, never success.
    solve=np.linalg.solve
    try:
        np.linalg.solve=lambda a,b:np.zeros_like(b)
        try:G.count_head(phi,y,w,{})
        except G.HeadIncomplete:head_failure=True
        else:raise AssertionError('incomplete head accepted')
    finally:np.linalg.solve=solve
    tokens=rng.normal(size=(9,2,5,8)).astype(np.float32);tokens[3:6]=tokens[3:6]*1.5+1.;weights=rng.uniform(.1,1,size=(9,4));weights[0,0]=0;pos=rng.normal(size=(9,2));ids=[c+str(i) for c in ('A','B','Q') for i in range(3)];cases=[c for c in ('A','B','Q') for i in range(3)]
    for n,a in [('tokens',tokens),('weights',weights),('positions',pos)]:np.save(directory/(n+'.npy'),a)
    bp=directory/'bank.json';dump(bp,dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{n:dict(file=n+'.npy',sha256=H.sha(directory/(n+'.npy'))) for n in ('tokens','weights','positions')}));bank=H.Bank(str(bp));fields=[]
    for c in ('A','B'):
        rr=[i for i,v in enumerate(cases) if v==c];yy=np.array([[0.,1.,0.],[2.,np.nan,0.],[3.,0.,0.]])+(np.array([0.,2.,0.]) if c=='B' else 0)
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rr),rows=rr,bank=str(bp),y=yy,mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)))
    norms=[E.scaler(bank,[fields[0]]),E.scaler(bank,[fields[1]]),None];theta0=E.initialize(8);theta=theta0+rng.normal(scale=.02,size=len(theta0));gradient_metrics={}
    for mode in ('transfer','generic'):
        value,g,diag=G.objective(bank,theta,theta0,fields,norms,mode);tight,tg,td=G.objective(bank,theta,theta0,fields,norms,mode,head_config={'head_tolerance':1e-12});errors=[]
        for _ in range(5):
            d=rng.normal(size=len(theta));d/=np.linalg.norm(d);eps=2e-5
            plus=G.objective(bank,theta+eps*d,theta0,fields,norms,mode,False,{'head_tolerance':1e-12})[0];minus=G.objective(bank,theta-eps*d,theta0,fields,norms,mode,False,{'head_tolerance':1e-12})[0];err=abs((plus-minus)/(2*eps)-float(g@d));errors.append(err);assert err<3e-7,(mode,err)
        sensitivity=float(np.max(np.abs(g-tg)));assert sensitivity<1e-7 and diag['adjoint_residual']<=1e-10
        gradient_metrics[mode]=dict(max_directional_error=max(errors),tightened_head_gradient_difference=sensitivity,head_residual=diag['head_residual'],adjoint_residual=diag['adjoint_residual'])
    small=[dict(f,y=f['y'][:,:2],mask=f['mask'][:,:2]) for f in fields];wide=[dict(f,y=np.tile(f['y'],(1,128)),mask=np.tile(f['mask'],(1,128))) for f in small]
    a,ag,_=G.objective(bank,theta,theta0,small,norms,'generic',head_config={'head_tolerance':1e-12});b,bg,bd=G.objective(bank,theta,theta0,wide,norms,'generic',head_config={'head_tolerance':1e-12});np.testing.assert_allclose(a,b,atol=1e-8);np.testing.assert_allclose(ag,bg,atol=1e-7);assert bd['lambda_value']==.1/256
    hquery=dict(case='Q',ids=tuple(ids[6:]),rows=[6,7,8],bank=str(bp));states={};mode_reports={}
    # Constructed end-to-end learning capped small; adequacy remains truthful, no cap success.
    for mode in ('transfer','generic','frozen'):
        state,report=G.fit(fields,dict(mode=mode,panel=['g1','g2','zero'],step_rule='lbfgs',lbfgs_memory=3,max_steps=3,solver_seconds=12,probe_reserve_seconds=3));states[mode]=state;pred=G.predict(state,hquery,{})
        assert np.isfinite(pred).all() and (pred>0).all() and report['final_head_residual']<=1e-10
        if mode!='frozen':assert report['accepted_steps']>0 and report['probe']['completed_trials']==12
        md=directory/mode;md.mkdir();np.savez(md/'state.npz',**state['arrays']);dump(md/'meta.json',state['meta']);dump(md/'query.json',{k:list(v) if isinstance(v,tuple) else v for k,v in hquery.items()})
        p=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_count_native_check_v043g','--fresh',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10);(md/'fresh.log').write_bytes(p.stdout);assert p.returncode==0,p.stdout.decode(errors='replace');np.testing.assert_array_equal(np.load(md/'pred.npy',allow_pickle=False),pred)
        mode_reports[mode]=dict(status=report['status'],accepted_steps=report.get('accepted_steps'),head_residual=report['final_head_residual'])
    # New R parser: only registered qualified linear F_G terminal state is reusable.
    refcfg=dict(mode='generic',panel=['g1','g2','zero'],step_rule='lbfgs',lbfgs_memory=100,max_steps=100,solver_seconds=15)
    refstate,refreport=G.F.fit(fields,refcfg);assert refreport['status']=='QUALIFIED'
    pd=directory/'linear_parent'/'Q'/'G_fit';pd.mkdir(parents=True);np.savez(pd/'state_arrays.npz',**refstate['arrays']);dump(pd/'state_meta.json',refstate['meta']);dump(pd/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=refreport,arrays=dict(sha256=H.sha(pd/'state_arrays.npz')),meta_sha256=H.sha(pd/'state_meta.json')))
    def pin(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=H.sha(p))
    pc=directory/'linear_parent_card.json';dump(pc,dict(status='ROOT_FROZEN_PATIENT_OPERATOR_V043F',seed=405,roi=36,panel=refcfg['panel'],source_pins=[pin(Path(G.F.__file__))],folds=dict(Q=dict(train=['A','B'])),arms=[dict(id='G',config=refcfg)],output=(directory/'linear_parent').relative_to(ROOT).as_posix()))
    parent=dict(card=pin(pc),fit_result=pin(pd/'fit_result.json'),state_arrays=pin(pd/'state_arrays.npz'),state_meta=pin(pd/'state_meta.json'),outer_case='Q',arm_id='G',source_sha256=H.sha(Path(G.F.__file__)))
    reference,rr=G.reference_state(fields,dict(mode='reference',panel=refcfg['panel'],parent=parent));np.testing.assert_array_equal(G.predict(reference,hquery,{}),G.F.predict(refstate,hquery,{}))
    import copy
    reference_rejections=[]
    for key in ('source','panel','state_sha','fold'):
        bad=copy.deepcopy(parent);cfg=dict(mode='reference',panel=refcfg['panel'],parent=bad)
        if key=='source':bad['source_sha256']='0'*64
        elif key=='panel':cfg['panel']=['wrong','g2','zero']
        elif key=='state_sha':bad['state_arrays']['sha256']='0'*64
        else:bad['outer_case']='unknown'
        try:G.reference_state(fields,cfg)
        except (ValueError,KeyError):reference_rejections.append(key)
        else:raise AssertionError('reference ancestry accepted '+key)

    # Original supportwise adapter code unchanged; fullproduction shape exercised again.
    pt=rng.normal(size=(2,197,768)).astype(np.float32);pw=rng.uniform(.1,1,size=196);ptheta=E.initialize(768);adj=rng.normal(size=32);direction=rng.normal(size=len(ptheta));direction/=np.linalg.norm(direction);begin=time.perf_counter();pf,pg=E.adapter(ptheta,pt,pw,np.zeros((2,768)),np.ones((2,768)),np.array([.2,.1]),adj);production_seconds=time.perf_counter()-begin;eps=1e-5
    fd=float((E.adapter(ptheta+eps*direction,pt,pw,np.zeros((2,768)),np.ones((2,768)),np.array([.2,.1]))-E.adapter(ptheta-eps*direction,pt,pw,np.zeros((2,768)),np.ones((2,768)),np.array([.2,.1])))@adj)/(2*eps);assert abs(fd-float(pg@direction))<1e-7
        # One invented production-sized source head, not an outer scientific fit.
    pp=np.tanh(rng.normal(size=(36,32)));py=rng.poisson(.7,size=(36,256)).astype(float);py[:,0]=0.;py[:,1]=0.;py[0,1]=50.;py[:,2]=0.;py[7,2]=1.;pm=rng.random(size=py.shape)>.1;pw=pm/pm.sum();begin=time.perf_counter();production_head=G.count_head(pp,np.where(pm,py,0.),pw,{});production_head_seconds=time.perf_counter()-begin
    assert production_head['report']['maximum_normalized_head_residual']<=1e-10
    from work.research_hub_20261016 import d406_count_context_qualification_v041 as Qmemory
    qdesign=np.column_stack((np.tanh(rng.normal(size=(7,32)))/np.sqrt(32),np.ones(7)));e=rng.normal(scale=.01,size=(7,256));rhs=qdesign.T@e;v=np.linalg.solve(production_head['A'],rhs.T[...,None])[...,0].T
    adjres=np.einsum('gjk,kg->jg',production_head['A'],v)-rhs;production_adjoint_residual=float(np.max(np.linalg.norm(adjres,axis=0)/np.maximum(1.,np.linalg.norm(rhs,axis=0))));assert production_adjoint_residual<=1e-10
    production_memory=Qmemory.stdlib_memory()
    return dict(status='COUNT_NATIVE_CONSTRUCTED_PASS',scientific_evidence=False,real_arrays_read=False,source_sha256=H.sha(Path(G.__file__)),reference_negative_checks=reference_rejections,checks=['beta0 nativebaseline and common doublingeta=log3 across1e-5..1e4 baselines','strict registered linearG reference ancestry/no-refit and four negativechecks','stable scalar tails/convex observed h against Decimal','independent dense Newton head minimum inclzero gene','nontrivial native mean error bound conditional on theta','incomplete head fails before outer/query','implicit fullchain transfer/generic FD plus tighter-head sensitivity','G256units/allmasks/zeros','threecoldmode finitefit/query freshsaved no headsolver','production196x768 analytic adapterVJP'],stable_increment_max_decimal_error=max(increment_errors),production_head=dict(seconds=production_head_seconds,rows=36,genes=256,adjoint_normalized_residual=production_adjoint_residual,memory=production_memory,heterogeneous_sparse_integer=True,all_zero_gene=True,rare_large_count=50,report=production_head['report']),tail_metrics=tail_metrics,head= head['report'],native_error_bound=dict(actual=actual,bound=float(bound)),gradients=gradient_metrics,gene256_objective_difference=abs(a-b),modes=mode_reports,production_row=dict(forward_vjp_seconds=production_seconds,directional_error=abs(fd-float(pg@direction))))

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        p=Path(sys.argv[2])
        def fail(*a,**kw):raise RuntimeError('saved query headfit/solver forbidden')
        G.fit=G.optimize=G.count_head=G.compile_bank=E.ridge=fail
        with np.load(p/'state.npz',allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
        np.save(p/'pred.npy',G.predict(dict(arrays=arrays,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='COUNT_NATIVE_CONSTRUCTED_FAILED',error=repr(e),traceback=traceback.format_exc(),source_sha256=H.sha(Path(G.__file__)),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='COUNT_NATIVE_CONSTRUCTED_PASS' else 2
    p=ROOT/'work/d407_count_native_constructed_v043g'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True);start=time.monotonic();proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_count_native_check_v043g','--worker',str(p)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60);(p/'worker.log').write_bytes(proc.stdout);r=json.loads((p/'result.json').read_text());r.update(output=p.relative_to(ROOT).as_posix(),seconds=time.monotonic()-start,returncode=proc.returncode);dump(p/'receipt.json',r);print(json.dumps(r));return proc.returncode
if __name__=='__main__':raise SystemExit(main())
