"""Independent invented full-chain derivative and persistence contracts for E."""
import os,sys,json,time,subprocess,traceback,uuid
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_joint_native_v043e as E
H=E.H

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def perform(directory):
    import numpy as np
    from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
    prod_rng=np.random.default_rng(4405);pt=prod_rng.normal(size=(2,197,768)).astype(np.float32);pw=prod_rng.uniform(.01,1,size=196);pw[0]=0.
    pm=np.zeros((2,768));ps=np.ones((2,768));pxy=np.array([.2,-.3]);ptheta=E.initialize(768);padj=prod_rng.normal(size=32);pd=prod_rng.normal(size=len(ptheta));pd/=np.linalg.norm(pd)
    begin=time.perf_counter();pv,pg=E.adapter(ptheta,pt,pw,pm,ps,pxy,padj);production_vjp_seconds=time.perf_counter()-begin
    peps=1e-5;pfd=float((E.adapter(ptheta+peps*pd,pt,pw,pm,ps,pxy)-E.adapter(ptheta-peps*pd,pt,pw,pm,ps,pxy))@padj)/(2*peps);perror=abs(pfd-float(pg@pd));assert perror<1e-7
    W,b,q,U,t=E.unpack(ptheta,768);pdense=[]
    for role in range(2):
        z=pt[role].astype(float);v=np.tanh(z@W.T+b);w=pw/pw.sum() if role==0 else np.full(196,1/196);logits=v[1:]@(q[role]+U[role]@pxy)+E.token_grid(196)@t[role];a=w*np.exp(logits-logits[w>0].max());a/=a.sum();pdense.extend([a@v[1:],v[0]])
    np.testing.assert_allclose(pv,np.concatenate(pdense),atol=1e-12)
    production=dict(shape=[2,197,768],forward_plus_analytic_vjp_seconds=production_vjp_seconds,directional_error=perror,memory=Q.stdlib_memory(),real_H_reads=0)
    rng=np.random.default_rng(405);tokens=rng.normal(size=(9,2,5,8)).astype(np.float32);weights=rng.uniform(.1,1,size=(9,4));weights[0,0]=0;positions=rng.normal(size=(9,2))
    ids=[c+str(i) for c in ('A','B','Q') for i in range(3)];cases=[c for c in ('A','B','Q') for i in range(3)]
    for name,value in [('tokens',tokens),('weights',weights),('positions',positions)]:np.save(directory/(name+'.npy'),value)
    manifest=dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{n:dict(file=n+'.npy',sha256=H.sha(directory/(n+'.npy'))) for n in ('tokens','weights','positions')});bp=directory/'bank.json';dump(bp,manifest);bank=H.Bank(str(bp));fields=[]
    for c in ('A','B'):
        rr=[i for i,v in enumerate(cases) if v==c];y=np.array([[0.,1.,0.],[2.,np.nan,0.],[3.,0.,0.]])+(np.array([0.,2.,0.]) if c=='B' else 0)
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rr),rows=rr,bank=str(bp),y=y,mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)))
    h=dict(case='Q',ids=tuple(ids[6:]),rows=[6,7,8],bank=str(bp));theta0=E.initialize(8);theta=theta0+rng.normal(scale=.02,size=len(theta0));W=E.unpack(theta0,8)[0];np.testing.assert_allclose(W@W.T,np.eye(8),atol=1e-12)
    norms=[E.scaler(bank,[fields[0]]),E.scaler(bank,[fields[1]]),E.scaler(bank,fields)]
    assert not np.allclose(norms[0][0],norms[1][0]);np.testing.assert_allclose(norms[2][0],(norms[0][0]+norms[1][0])/2)
    direction=rng.normal(size=len(theta));direction/=np.linalg.norm(direction);adjoint=rng.normal(size=32);xy=np.array([.2,-.3])
    feature,g=E.adapter(theta,tokens[0],weights[0],*norms[0],xy,adjoint)
    # Independent dense attention reconstruction, with direct logweight softmax.
    W,b,q,U,t=E.unpack(theta,8);dense=[]
    for role in range(2):
        z=(tokens[0,role].astype(float)-norms[0][0][role])/norms[0][1][role];v=np.tanh(np.einsum('nd,kd->nk',z,W)+b)
        w=weights[0]/weights[0].sum() if role==0 else np.full(4,.25);positive=w>0;logits=np.full(4,-np.inf);logits[positive]=np.log(w[positive])+v[1:][positive]@(q[role]+U[role]@xy)+E.token_grid(4)[positive]@t[role]
        a=np.exp(logits-np.max(logits));a/=a.sum();dense.extend([a@v[1:],v[0]])
    np.testing.assert_allclose(feature,np.concatenate(dense),atol=1e-12)
    eps=1e-5;fd=((E.adapter(theta+eps*direction,tokens[0],weights[0],*norms[0],xy)-E.adapter(theta-eps*direction,tokens[0],weights[0],*norms[0],xy))@adjoint)/(2*eps);analytic=float(g@direction);assert abs(fd-analytic)<1e-7;adapter_directional_error=abs(fd-analytic)
    checks=['orthonormal initializer row norm1','support-only/final-balanced scalers','dense attention versus streamed adapter and analytic VJP']
    gradients={}
    for mode in ('transfer','generic'):
        value,gradient,diag=E.objective(bank,theta,theta0,fields,norms,mode)
        errors=[]
        for i in range(8):
            d=rng.normal(size=len(theta));d/=np.linalg.norm(d)
            up=E.objective(bank,theta+eps*d,theta0,fields,norms,mode,False)[0];down=E.objective(bank,theta-eps*d,theta0,fields,norms,mode,False)[0]
            fd=(up-down)/(2*eps);actual=float(gradient@d);errors.append(abs(fd-actual));assert abs(fd-actual)<2e-7,(mode,fd,actual)
        gradients[mode]=dict(max_directional_error=max(errors),gradient_norm=float(np.linalg.norm(gradient)),initial_accessible_Wgradient_norm=float(np.linalg.norm(E.unpack(gradient,8)[0])),lambda_value=diag['lambda_value'])
        assert diag['lambda_value']==.1/3 and gradients[mode]['initial_accessible_Wgradient_norm']>1e-8
    checks.append('full solver+clip+mask+adapter+rho gradient finite differences for transfer and BOTH-adjoint generic')
    # Exact units audit: 2 genes tiled128 times preserve ridge predictions,
    # averaged outer objective and total adapter gradient when lambda=.1/G.
    small=[];duplicated=[]
    for f in fields:
        a=dict(f,y=f['y'][:,:2],mask=f['mask'][:,:2]);small.append(a)
        duplicated.append(dict(f,y=np.tile(a['y'],(1,128)),mask=np.tile(a['mask'],(1,128))))
    duplication={}
    for mode in ('transfer','generic'):
        value,g,_=E.objective(bank,theta,theta0,small,norms,mode);wide,wg,wd=E.objective(bank,theta,theta0,duplicated,norms,mode)
        assert wd['lambda_value']==.1/256
        np.testing.assert_allclose(value,wide,atol=1e-11);np.testing.assert_allclose(g,wg,atol=1e-10)
        duplication[mode]=dict(objective_error=abs(value-wide),max_gradient_error=float(np.max(np.abs(g-wg))),lambda_value=wd['lambda_value'])
    sp=E.features(bank,small[0]['rows'],theta,norms[0]);sy,sw=E.native([small[0]]);yy,ww=E.native([duplicated[0]]);bh=E.ridge(sp,sy,sw);wh=E.ridge(sp,yy,ww)
    np.testing.assert_allclose(wh['beta'],np.tile(bh['beta'],(1,128)),atol=1e-10)
    init_value,init_gradient,_=E.objective(bank,theta0,theta0,fields,norms,'transfer');assert np.linalg.norm(E.unpack(init_gradient,8)[0])>1e-8
    # At raw=0 with positive pseudoquery targets, declared clip derivative is0.
    zero_query=dict(fields[1]);zero_query['mask']=np.zeros_like(zero_query['mask']);zero_query['mask'][:,2]=True;zero_query['y']=zero_query['y'].copy();zero_query['y'][:,2]=[1.,2.,3.]
    zl,zg,zd=E.episode(bank,theta,[fields[0]],[zero_query],norms[0]);assert zl>0;np.testing.assert_array_equal(zg,np.zeros_like(zg))
    checks.extend(['invented full196x768 dense/streamed adapter and directional VJP with bounded memory/time','G2 duplicated128 toG256 preserves beta/objective/totalgradient and .1/G units','theta0 Wgradient accessible; zero preclip positive-target derivative exactlyzero'])
    # Mask poison excludes unavailable target values; observed zero gene retained.
    changed=[]
    for f in fields:
        q=dict(f);q['y']=f['y'].copy();q['y'][~f['mask']]=987654321.;changed.append(q)
    a,ga,_=E.objective(bank,theta,theta0,fields,norms,'transfer');b,gb,_=E.objective(bank,theta,theta0,changed,norms,'transfer');assert a==b;np.testing.assert_array_equal(ga,gb)
    original=E.scaler;scopes=[]
    def spy(bb,fs):scopes.append([f['case'] for f in fs]);return original(bb,fs)
    E.scaler=spy;modes={}
    for mode in ('transfer','generic','frozen'):
        state,report=E.fit(fields,dict(mode=mode,panel=['g1','g2','zero'],max_steps=100,lbfgs_memory=100,solver_seconds=15,gradient_tolerance=1e-5,initial_step=3,step_rule='lbfgs'))
        assert state['meta']['lambda_value']==.1/3 and report['final_head_residual']<1e-10
        pred=E.predict(state,h,{})
        assert np.isfinite(pred).all() and (pred>=0).all() and np.array_equal(pred[:,2],np.zeros(3))
        if mode!='frozen':
            assert report['accepted_steps']>0 and report['theta_displacement']>0
            objectives=[r['objective'] for r in report['trajectory']];assert all(b<=a+1e-12 for a,b in zip(objectives,objectives[1:]))
            assert report['status']==('QUALIFIED' if report['probe']['feasible_trials']>0 and report['probe']['maximum_raw_risk_scaled_decrease']<=1e-4 else 'OPTIMIZATION_INCOMPLETE')
        else:np.testing.assert_array_equal(state['arrays']['theta'],theta0)
        for key in ('y','mask'):
            bad=dict(h);bad[key]=np.zeros((3,3))
            try:E.predict(state,bad,{})
            except ValueError:pass
            else:raise AssertionError('query target accepted')
        md=directory/mode;md.mkdir();np.savez(md/'state.npz',**state['arrays']);dump(md/'meta.json',state['meta']);dump(md/'query.json',{k:(list(v) if isinstance(v,tuple) else v) for k,v in h.items()})
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_joint_native_check_v043e','--fresh',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10);(md/'fresh.log').write_bytes(proc.stdout);assert proc.returncode==0,proc.stdout.decode(errors='replace');np.testing.assert_array_equal(np.load(md/'pred.npy',allow_pickle=False),pred)
        modes[mode]={k:report[k] for k in ('status','accepted_steps','theta_displacement','lambda_value')};modes[mode]['probe']=report.get('probe')
    E.scaler=original;assert scopes[:3]==[['A'],['B'],['A','B']]
    checks.extend(['lambda .1/G all33coefficients including constant, observed zeros and masked poison','optimizer original objective decreases; finite probe qualification truthful at cap','frozen-init removal exactly unchanged; saved fresh query no solver/fit/gradient and no targets'])
    return dict(status='CONSTRUCTED_FULL_CHAIN_PASS',scientific_evidence=False,real_arrays_read=False,checks=checks,adapter_directional_error=adapter_directional_error,production_row=production,gene_duplication=duplication,gradients=gradients,modes=modes,source_sha256=H.sha(Path(E.__file__)))

def lbfgs_quadratic_test():
    import numpy as np
    from types import SimpleNamespace
    old=(E.initialize,E.scaler,E.objective,E.lbfgs_direction)
    bank=SimpleNamespace(data={'tokens':np.empty((1,2,5,8))})
    results={}
    try:
        E.initialize=lambda *a:np.zeros(2)
        E.scaler=lambda *a:(np.zeros((2,8)),np.ones((2,8)))
        for name,A,target,force in [('anisotropic',np.diag([.01,100.]),np.array([.2,-.3]),False),('projected',np.array([[2.,.5],[.5,3.]]),np.array([3.,-2.]),False),('nondescent',np.diag([1.,3.]),np.array([.2,-.3]),True)]:
            def objective(bank,theta,theta0,fields,norms,mode,need_gradient=True):
                delta=theta-target
                return .5*float(delta@A@delta),A@delta if need_gradient else None,dict(head_residual=0.,clipped_fraction=0.,lambda_value=.05)
            E.objective=objective;calls=[0]
            if force:
                def bad_direction(g,pairs,initial):
                    calls[0]+=1
                    return g if calls[0]==1 else old[3](g,pairs,initial)
                E.lbfgs_direction=bad_direction
            else:E.lbfgs_direction=old[3]
            theta,_,r=E.optimize(bank,[{},{}],dict(mode='generic',panel=['a','b'],step_rule='lbfgs',max_steps=100,lbfgs_memory=100,solver_seconds=10,gradient_tolerance=1e-10))
            if np.linalg.norm(target)<=1:optimum=target
            else:
                lo=0.;hi=100.
                for _ in range(100):
                    eta=(lo+hi)/2;x=np.linalg.solve(A+eta*np.eye(2),A@target)
                    if np.linalg.norm(x)>1:lo=eta
                    else:hi=eta
                optimum=np.linalg.solve(A+hi*np.eye(2),A@target)
            delta=theta-target;best=optimum-target;excess=.5*float(delta@A@delta)-.5*float(best@A@best)
            assert excess<1e-7,(name,excess,r)
            assert np.linalg.norm(theta)<=1+1e-12 and r['accepted_steps']<=100
            for step in r['step_receipts']:
                assert step['directional_slope']<0 and step['new_objective']<=step['armijo_bound']<=step['old_objective']
                assert step['trials']<=12 and step['memory_pairs']<=100
            if force:assert r['nondescent_fallbacks']>=1
            results[name]=dict(status=r['status'],accepted_steps=r['accepted_steps'],objective_excess=excess,parameter_error=float(np.linalg.norm(theta-optimum)),nondescent_fallbacks=r['nondescent_fallbacks'],memory_pairs=r['curvature_pairs_retained'],history_capacity=r['curvature_history_capacity'],probe=r['probe'])
    finally:E.initialize,E.scaler,E.objective,E.lbfgs_direction=old
    return results


def partial_probe_test():
    """A completed overshooting first trial cannot stand for twelve trials."""
    import numpy as np
    from types import SimpleNamespace
    original_objective=E.objective;original_scaler=E.scaler;original_clock=E.time.monotonic
    bank=SimpleNamespace(data={'tokens':np.empty((1,2,5,8))})
    def fake_scaler(*a):return np.zeros((2,8)),np.ones((2,8))
    def fake_objective(bank,theta,theta0,fields,norms,mode,need_gradient=True):
        return 1.,np.ones_like(theta) if need_gradient else None,dict(head_residual=0.,clipped_fraction=0.,lambda_value=.05)
    try:
        E.scaler=fake_scaler;E.objective=fake_objective
        ticks=iter([0.,0.,20.,20.]);E.time.monotonic=lambda:next(ticks)
        _,_,partial=E.optimize(bank,[{},{}],dict(mode='generic',panel=['a','b'],max_steps=0,solver_seconds=10))
        assert partial['status']=='OPTIMIZATION_INCOMPLETE'
        assert partial['probe']['completed_trials']==partial['probe']['feasible_trials']==1
        assert partial['probe']['planned_trials']==12 and partial['probe']['all_trials_completed'] is False
        assert partial['probe']['maximum_raw_risk_scaled_decrease']==0.
        E.time.monotonic=lambda:0.
        _,_,complete=E.optimize(bank,[{},{}],dict(mode='generic',panel=['a','b'],max_steps=0,solver_seconds=10))
        assert complete['status']=='QUALIFIED'
        assert complete['probe']['completed_trials']==complete['probe']['feasible_trials']==12
        assert complete['probe']['all_trials_completed'] is True
    finally:E.objective=original_objective;E.scaler=original_scaler;E.time.monotonic=original_clock
    return dict(status='PARTIAL_PROBE_GUARD_PASS',scientific_evidence=False,real_arrays_read=False,partial=partial['probe'],partial_status=partial['status'],complete=complete['probe'],complete_status=complete['status'],source_sha256=H.sha(Path(E.__file__)),reused_numerical_evidence='work/d407_joint_native_constructed_v043e/check_b4ceea6ac278/receipt.json')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--lbfgs-only':
        p=ROOT/'work/d407_joint_native_constructed_v043e'/('lbfgs_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
        try:r=dict(status='LBFGS_CONSTRUCTED_PASS',quadratics=lbfgs_quadratic_test(),end_to_end=perform(p),scientific_evidence=False,source_sha256=H.sha(Path(E.__file__)))
        except BaseException as e:r=dict(status='LBFGS_CONSTRUCTED_FAILED',error=repr(e),traceback=traceback.format_exc(),source_sha256=H.sha(Path(E.__file__)),scientific_evidence=False)
        dump(p/'receipt.json',r);print(json.dumps(dict(r,output=p.relative_to(ROOT).as_posix())));return 0 if r['status']=='LBFGS_CONSTRUCTED_PASS' else 2
    if len(sys.argv)>1 and sys.argv[1]=='--partial-probe-only':
        p=ROOT/'work/d407_joint_native_constructed_v043e'/('probe_guard_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True);r=partial_probe_test();dump(p/'receipt.json',r);print(json.dumps(dict(r,output=p.relative_to(ROOT).as_posix())));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        p=Path(sys.argv[2])
        def nofit(*a,**kw):raise RuntimeError('saved query attempted fitting/solve')
        E.fit=E.ridge=E.optimize=E.backward=nofit
        with np.load(p/'state.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        np.save(p/'pred.npy',E.predict(dict(arrays=arrays,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='CONSTRUCTED_FAILED',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='CONSTRUCTED_FULL_CHAIN_PASS' else 2
    p=ROOT/'work/d407_joint_native_constructed_v043e'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True);start=time.monotonic();proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_joint_native_check_v043e','--worker',str(p)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60);(p/'worker.log').write_bytes(proc.stdout);r=json.loads((p/'result.json').read_text());r.update(output=p.relative_to(ROOT).as_posix(),seconds=time.monotonic()-start,returncode=proc.returncode);dump(p/'receipt.json',r);print(json.dumps(r));return proc.returncode
if __name__=='__main__':raise SystemExit(main())
