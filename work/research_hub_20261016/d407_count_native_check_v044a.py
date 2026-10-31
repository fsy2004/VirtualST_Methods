"""Independent invented-only verification of V044 strict-convex head acceleration.

No real RNA, study card, journal, or historical result is opened. Runs in a
bounded worker; full coordinate finite differences exercise the actual adapter.
"""
import os, sys, time, json, subprocess, traceback, uuid, copy, hashlib
from pathlib import Path
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def memory():
    from work.research_hub_20261016.d406_count_context_qualification_v041 import stdlib_memory
    result = stdlib_memory()
    assert result['available_bytes'] >= 2*1024**3, result
    assert result['private_bytes'] <= 3*1024**3, result
    return result


def fixture(directory, G):
    import numpy as np
    rng = np.random.default_rng(771405)
    tokens = rng.normal(size=(9,2,5,8)).astype(np.float32)
    tokens[3:6] = tokens[3:6]*1.4+.6
    weights = rng.uniform(.1,1,size=(9,4)); weights[0,0] = 0
    positions = rng.normal(size=(9,2))
    ids = [c+str(i) for c in ('A','B','Q') for i in range(3)]
    cases = [c for c in ('A','B','Q') for i in range(3)]
    for name,a in [('tokens',tokens),('weights',weights),('positions',positions)]:
        np.save(directory/(name+'.npy'),a)
    bp = directory/'bank.json'
    dump(bp,dict(status='H_ONLY_BANK_SEALED', ids=ids, cases=cases,
                 **{n:dict(file=n+'.npy',sha256=G.H.sha(directory/(n+'.npy')))
                    for n in ('tokens','weights','positions')}))
    fields=[]
    for c in ('A','B'):
        rows=[i for i,v in enumerate(cases) if v==c]
        y=np.array([[0.,1.,0.],[2.,np.nan,0.],[4.,0.,0.]])
        if c=='B': y=y+np.array([1.,3.,0.])
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rows),rows=rows,
                           bank=str(bp),y=y,mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)))
    bank=G.H.Bank(str(bp)); E=G.E
    norms=[E.scaler(bank,[f]) for f in fields]+[None]
    theta0=E.initialize(8);theta=theta0+rng.normal(scale=.035,size=len(theta0))
    query=dict(case='Q',ids=tuple(ids[6:]),rows=[6,7,8],bank=str(bp))
    return rng,bank,fields,norms,theta0,theta,query


def snapshot(cache):
    import pickle
    return hashlib.sha256(pickle.dumps(vars(cache),protocol=5)).hexdigest()


def isolation_checks(G,bank,fields,norms,theta0,theta):
    import numpy as np
    cache=G.HeadWarmCache();other=G.HeadWarmCache()
    G.objective(bank,theta,theta0,fields,norms,'transfer',head_cache=cache)
    assert other._scope is None and not other._betas
    before=snapshot(cache);rejected=[]
    for name,args in [
        ('new_bank',(G.H.Bank(str(bank.path)),theta0,fields,norms,'transfer')),
        ('new_theta0',(bank,theta0.copy(),fields,norms,'transfer')),
        ('new_fields',(bank,theta0,copy.deepcopy(fields),norms,'transfer')),
        ('source_order',(bank,theta0,list(reversed(fields)),norms,'transfer')),
        ('new_norms',(bank,theta0,fields,copy.deepcopy(norms),'transfer')),
        ('mode',(bank,theta0,fields,norms,'generic'))]:
        b,t0,fs,ns,mode=args
        try:G.objective(b,theta,t0,fs,ns,mode,head_cache=cache)
        except ValueError as e:assert 'local to one optimize' in str(e);rejected.append(name)
        else:raise AssertionError('cross-context cache accepted '+name)
        assert snapshot(cache)==before
    # Each stored beta belongs to the corresponding source, not the most recent
    # head or another fit. The source baseline and count structure differ.
    for s,f in enumerate(fields):
        y,w=G.E.native([f]);phi=G.E.features(bank,f['rows'],theta,norms[s])
        head=G.count_head(phi,y,w,{})
        np.testing.assert_array_equal(cache._betas[s],head['beta'])
    assert not np.array_equal(cache._betas[0],cache._betas[1])
    G.objective(bank,theta+.01,theta0,fields,norms,'transfer',head_cache=other)
    assert snapshot(cache)==before
    # Failure on source two cannot publish source one's successful update.
    count_head=G.count_head;calls=0
    def injected(*a,**kw):
        nonlocal calls
        calls+=1
        if calls==2:raise G.HeadIncomplete('injected second source failure')
        return count_head(*a,**kw)
    G.count_head=injected
    try:
        try:G.objective(bank,theta+.02,theta0,fields,norms,'transfer',head_cache=cache)
        except G.HeadIncomplete:pass
        else:raise AssertionError('second-source failure accepted')
    finally:G.count_head=count_head
    assert snapshot(cache)==before
    # Stale or empty transactions cannot replace accepted state.
    stale=cache.fork();empty=cache.fork()
    try:cache.commit_from(empty)
    except ValueError:pass
    else:raise AssertionError('empty transaction committed')
    G.objective(bank,theta,theta0,fields,norms,'transfer',head_cache=cache)
    G.objective(bank,theta,theta0,fields,norms,'transfer',head_cache=stale)
    try:cache.commit_from(stale)
    except ValueError:pass
    else:raise AssertionError('stale transaction committed')
    return dict(context_rejections=rejected,per_source_beta_exact=True,separate_fit_isolation=True,
                second_source_failure_atomic=True,empty_and_stale_commit_rejected=True,
                scope_contract='bank/theta0/fields/norms object identity and mode; fixed optimize inputs')


def optimizer_transactions(G,bank,fields):
    import numpy as np
    real=G.objective;initial_cache=None;initial_digest=None;false_calls=0
    config=dict(mode='generic',panel=['g1','g2','zero'],max_steps=1,lbfgs_memory=1,
                solver_seconds=10,probe_reserve_seconds=1,warm_head_cache=True,step_rule='bb',initial_step=1.)
    def reject(bank,theta,theta0,fields,norms,mode,need_gradient=True,head_config=None,head_cache=None):
        nonlocal initial_cache,initial_digest,false_calls
        result=real(bank,theta,theta0,fields,norms,mode,need_gradient,head_config,head_cache)
        if need_gradient:
            initial_cache=head_cache;initial_digest=snapshot(head_cache);return result
        false_calls+=1
        assert head_cache._parent is initial_cache and snapshot(initial_cache)==initial_digest
        return result[0]+1e6,result[1],result[2]
    G.objective=reject
    try:theta,_,report=G.optimize(bank,fields,config)
    finally:G.objective=real
    np.testing.assert_array_equal(theta,G.initialize(8))
    assert report['accepted_steps']==0 and report['rejected_trials']==12 and false_calls==24
    assert snapshot(initial_cache)==initial_digest and report['status']=='OPTIMIZATION_INCOMPLETE'
    # A candidate may pass Armijo but its full gradient can fail. The accepted
    # theta and beta parent must remain at the initial state, not that candidate.
    gradient_calls=0
    def fail_gradient(bank,theta,theta0,fields,norms,mode,need_gradient=True,head_config=None,head_cache=None):
        nonlocal initial_cache,initial_digest,gradient_calls
        result=real(bank,theta,theta0,fields,norms,mode,need_gradient,head_config,head_cache)
        if need_gradient:
            gradient_calls+=1
            if gradient_calls==1:initial_cache=head_cache;initial_digest=snapshot(head_cache)
            else:
                assert head_cache._parent is initial_cache
                raise RuntimeError('injected accepted gradient failure')
        return result
    G.objective=fail_gradient
    try:
        try:G.optimize(bank,fields,config)
        except RuntimeError as e:assert 'accepted gradient failure' in str(e)
        else:raise AssertionError('accepted gradient failure not reached')
    finally:G.objective=real
    assert gradient_calls==2 and snapshot(initial_cache)==initial_digest
    # Isolate the zero-step qualification predicate with known differentiable
    # objectives. Exact stationary constant versus tiny nonzero linear slope;
    # both have finite zero-decrease probes at float precision.
    zero_reports={}
    for slope in (0.,1e-8):
        def controlled(bank,theta,theta0,fields,norms,mode,need_gradient=True,head_config=None,head_cache=None):
            _,_,diag=real(bank,theta,theta0,fields,norms,mode,need_gradient,head_config,head_cache)
            return 100.+slope*float(np.sum(theta-theta0)),np.full_like(theta,slope) if need_gradient else None,diag
        G.objective=controlled
        try:zt,_,zr=G.optimize(bank,fields,dict(config,max_steps=0,lbfgs_memory=0))
        finally:G.objective=real
        assert zr['accepted_steps']==0 and zr['probe']['all_trials_completed']
        assert zr['status']==('QUALIFIED' if slope==0 else 'OPTIMIZATION_INCOMPLETE')
        assert zr['zero_step_constrained_stationary']==(slope==0)
        np.testing.assert_array_equal(zt,G.initialize(8))
        zero_reports[str(slope)]=dict(status=zr['status'],projected_gradient=zr['projected_gradient'])
    return dict(rejected_trials=12,disposable_probe_trials=12,parent_unchanged=True,
                accepted_gradient_failure_atomic=True,cold_theta_seed405=True,zero_step=zero_reports)


def objective_checks(G, OLD, bank, fields, norms, theta0, theta, rng):
    import numpy as np
    reports={}
    for mode in ('transfer','generic'):
        cache=G.HeadWarmCache()
        cfg={'head_tolerance':1e-12}
        cold=G.objective(bank,theta,theta0,fields,norms,mode,head_config=cfg)
        old=OLD.objective(bank,theta,theta0,fields,norms,mode,head_config=cfg)
        np.testing.assert_allclose(cold[0],old[0],atol=1e-12,rtol=0)
        np.testing.assert_allclose(cold[1],old[1],atol=1e-11,rtol=0)
        G.objective(bank,theta+.003*rng.normal(size=len(theta)),theta0,fields,norms,mode,head_config=cfg,head_cache=cache)
        warm=G.objective(bank,theta,theta0,fields,norms,mode,head_config=cfg,head_cache=cache)
        normal=G.objective(bank,theta,theta0,fields,norms,mode,head_cache=cache)
        np.testing.assert_allclose(cold[0],warm[0],atol=2e-10,rtol=0)
        np.testing.assert_allclose(cold[1],warm[1],atol=2e-9,rtol=0)
        np.testing.assert_allclose(cold[1],normal[1],atol=1e-7,rtol=0)
        # Every parameter, including the attention and coordinate terms. Cold
        # solves make the finite-difference oracle independent of cache order.
        eps=2e-5; fd=np.empty_like(theta)
        for i in range(len(theta)):
            plus=theta.copy();minus=theta.copy();plus[i]+=eps;minus[i]-=eps
            vp=G.objective(bank,plus,theta0,fields,norms,mode,False,cfg)[0]
            vm=G.objective(bank,minus,theta0,fields,norms,mode,False,cfg)[0]
            fd[i]=(vp-vm)/(2*eps)
        error=float(np.max(np.abs(fd-warm[1])))
        assert error<3e-7,(mode,error)
        assert warm[2]['head_residual']<=1e-12 and warm[2]['adjoint_residual']<=1e-10
        # Complete outer failures cannot publish roots, including after both
        # source roots succeeded but the adapter backward subsequently failed.
        before=snapshot(cache); backward=G.E.backward
        def fail(*a,**kw): raise RuntimeError('injected backward failure')
        G.E.backward=fail
        try:
            try:G.objective(bank,theta+.01,theta0,fields,norms,mode,head_config=cfg,head_cache=cache)
            except RuntimeError as e:assert 'injected backward' in str(e)
            else:raise AssertionError('injected failure did not propagate')
        finally:G.E.backward=backward
        assert snapshot(cache)==before,'failed full gradient changed cache'
        child=cache.fork(); before=snapshot(cache)
        G.objective(bank,theta+.02,theta0,fields,norms,mode,False,cfg,child)
        assert snapshot(cache)==before,'uncommitted trial changed parent'
        cache.commit_from(child)
        assert snapshot(cache)!=before,'commit did not publish'
        reports[mode]=dict(parameters=len(theta),finite_difference_evaluations=2*len(theta),
            maximum_full_coordinate_fd_error=error,cold_warm_gradient_max=float(np.max(np.abs(cold[1]-warm[1]))),
            tightened_vs_default_gradient_max=float(np.max(np.abs(cold[1]-normal[1]))),
            old_new_gradient_max=float(np.max(np.abs(cold[1]-old[1]))),diagnostics=warm[2],
            backward_failure_transaction=True,uncommitted_trial_isolation=True)
    return reports


def head_checks(G,OLD,rng):
    import numpy as np
    phi=np.tanh(rng.normal(size=(36,32)));y=rng.poisson(.8,size=(36,256)).astype(float)
    y[:,0]=0.;y[:,1]=0.;y[0,1]=50.;y[:,2]=0.;y[7,2]=1.
    mask=rng.random(y.shape)>.08;mask[:,3]=False
    w=mask/mask.sum();y=np.where(mask,y,0.)
    configs=({}, {'head_tolerance':1e-12})
    reports=[]
    for cfg in configs:
        cold=G.count_head(phi,y,w,cfg);old=OLD.count_head(phi,y,w,cfg)
        warm=G.count_head(phi+.0003*rng.normal(size=phi.shape),y,w,cfg,initial_beta=cold['beta'])
        final=G.count_head(phi,y,w,cfg,initial_beta=warm['beta'])
        np.testing.assert_allclose(cold['beta'],old['beta'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(cold['beta'],final['beta'],atol=1e-7,rtol=0)
        # Include invented unseen H-feature queries as well as the fitting X.
        query_phi=np.vstack((phi,np.tanh(rng.normal(size=(7,32)))))
        Q=np.column_stack((query_phi/np.sqrt(32),np.ones(len(query_phi))))
        X=np.column_stack((phi/np.sqrt(32),np.ones(len(phi))))
        pred=lambda h:h['native_baseline_scale']*G.softplus(Q@h['beta'])
        perr=float(np.max(np.abs(pred(cold)-pred(final))))
        assert perr<=1e-5
        assert final['report']['maximum_normalized_head_residual']<=cfg.get('head_tolerance',1e-10)
        # Independently assemble observed score/Hessian at the returned root.
        beta=final['beta'];eta=X@beta;t=np.logaddexp(0,eta);s=1/(1+np.exp(-eta));r=s/t
        a=final['native_baseline_scale'];u=a*s-y*r;h=a*s*(1-s)+y*(r*r-s*(1-s)/t)
        grad=X.T@(w*u)+(.1/y.shape[1])*beta
        A=np.einsum('ig,ij,ik->gjk',w*h,X,X)+(.1/y.shape[1])*np.eye(33)[None]
        np.testing.assert_allclose(A,final['A'],atol=1e-12,rtol=0)
        assert np.max(np.linalg.norm(grad,axis=0))<2e-10
        reports.append(dict(tolerance=cfg.get('head_tolerance',1e-10),beta_max=float(np.max(np.abs(cold['beta']-final['beta']))),
                            native_prediction_max=perr,independent_score=float(np.max(np.linalg.norm(grad,axis=0))),
                            cold_updates=cold['report']['newton_updates'],warm_updates=final['report']['newton_updates']))
    # Nearby repeated evaluations at full invented source shape: actual measured
    # time and update counts; no claim about a real study or wall-clock guarantee.
    sequence=[phi+i*.0001*rng.normal(size=phi.shape) for i in range(6)]
    timings={};betas={}
    for mode in ('cold','warm'):
        memory();start=time.perf_counter();updates=0;initial=None;last=[]
        for p in sequence:
            h=G.count_head(p,y,w,{},initial_beta=initial if mode=='warm' else None)
            updates+=h['report']['newton_updates'];last.append(h['beta'].copy());initial=h['beta']
        timings[mode]=dict(seconds=time.perf_counter()-start,newton_updates=updates);betas[mode]=last
    difference=max(float(np.max(np.abs(a-b))) for a,b in zip(betas['cold'],betas['warm']))
    assert difference<1e-6
    assert timings['warm']['newton_updates']<timings['cold']['newton_updates']
    return dict(shape=[36,256],all_zero=True,unavailable_gene=True,rare_count=50,
                equivalence=reports,sequence=timings,sequence_beta_max=difference)


def saved_checks(G,directory,fields,query):
    import numpy as np
    results={}
    for mode in ('transfer','generic','frozen'):
        cfg=dict(mode=mode,panel=['g1','g2','zero'],step_rule='lbfgs',lbfgs_memory=3,
                 max_steps=3,solver_seconds=10,probe_reserve_seconds=2,warm_head_cache=True)
        state,report=G.fit(fields,cfg);pred=G.predict(state,query,{})
        assert np.isfinite(pred).all() and (pred>0).all()
        assert report['final_head_residual']<=1e-10
        cold_report=None;comparison=None
        if mode!='frozen':
            assert report['accepted_steps']>0
            cold_state,cold_report=G.fit(fields,dict(cfg,warm_head_cache=False))
            cold_pred=G.predict(cold_state,query,{})
            np.testing.assert_allclose(state['arrays']['theta'],cold_state['arrays']['theta'],atol=1e-7,rtol=0)
            np.testing.assert_allclose(pred,cold_pred,atol=1e-6,rtol=0)
            assert cold_report['head_cache_work']['warm_head_solves']==0
            assert not cold_report['head_cache_work']['enabled']
            assert report['trajectory'][0]['theta_displacement']==cold_report['trajectory'][0]['theta_displacement']==0.
            assert report['trajectory'][0]['head_initializations']==['COLD_ZERO','COLD_ZERO']
            comparison=dict(theta_max=float(np.max(np.abs(state['arrays']['theta']-cold_state['arrays']['theta']))),
                            native_new_H_prediction_max=float(np.max(np.abs(pred-cold_pred))),
                            beta_max=float(np.max(np.abs(state['arrays']['betas']-cold_state['arrays']['betas']))),
                            cold_work=cold_report['head_cache_work'],warm_work=report['head_cache_work'],
                            cold_status=cold_report['status'],cold_accepted=cold_report['accepted_steps'])
        p=directory/mode;p.mkdir();np.savez(p/'state.npz',**state['arrays']);dump(p/'meta.json',state['meta']);dump(p/'query.json',query)
        run=subprocess.run([sys.executable,'-B','-m',__name__ if __name__!='__main__' else 'work.research_hub_20261016.d407_count_native_check_v044a','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=15)
        (p/'fresh.log').write_bytes(run.stdout+run.stderr);assert run.returncode==0,(run.stdout+run.stderr).decode(errors='replace')
        np.testing.assert_array_equal(pred,np.load(p/'pred.npy',allow_pickle=False))
        results[mode]=dict(status=report['status'],accepted_steps=report.get('accepted_steps'),fresh_saved_new_H_exact=True,
                           cold_warm_optimization=comparison,fit_report=report)
    return results


def perform(directory):
    from work.research_hub_20261016 import d407_count_native_v044a as G
    from work.research_hub_20261016 import d407_count_native_v043g as OLD
    source_sha=G.H.sha(Path(G.__file__));before_memory=memory();start=time.monotonic()
    rng,bank,fields,norms,theta0,theta,query=fixture(directory,G)
    heads=head_checks(G,OLD,rng);memory()
    gradients=objective_checks(G,OLD,bank,fields,norms,theta0,theta,rng);memory()
    isolation=isolation_checks(G,bank,fields,norms,theta0,theta)
    transactions=optimizer_transactions(G,bank,fields);memory()
    saved=saved_checks(G,directory,fields,query)
    assert G.H.sha(Path(G.__file__))==source_sha,'source changed during checks'
    return dict(status='PASS',scientific_evidence=False,real_arrays_read=False,
        model_sha256=source_sha,old_model_sha256=G.H.sha(Path(OLD.__file__)),checker_sha256=G.H.sha(Path(__file__)),
        heads=heads,gradients=gradients,isolation=isolation,transactions=transactions,saved=saved,memory_before=before_memory,memory_after=memory(),
        seconds=time.monotonic()-start,limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,
        BLAS_threads=1,worker_timeout_seconds=150),
        limitations=['Invented arrays only; no scientific gain or real-model speedup inferred',
                    'Saved-only prediction is inference persistence, not optimizer resume'])


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        from work.research_hub_20261016 import d407_count_native_v044a as G
        def fail(*a,**kw):raise RuntimeError('saved-only query attempted fitting')
        G.fit=G.optimize=G.count_head=G.compile_bank=G.E.ridge=G.F.fit=fail
        p=Path(sys.argv[2])
        with np.load(p/'state.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
        np.save(p/'pred.npy',G.predict(dict(arrays=arrays,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}))
        return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:result=perform(p)
        except BaseException as e:result=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',result);return 0 if result['status']=='PASS' else 2
    p=ROOT/'work/d407_count_native_constructed_v044a'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    command=[sys.executable,'-B','-m','work.research_hub_20261016.d407_count_native_check_v044a','--worker',str(p)]
    try:
        run=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=150)
        (p/'worker.log').write_bytes(run.stdout+run.stderr)
        result=json.loads((p/'result.json').read_text());result.update(output=p.relative_to(ROOT).as_posix(),returncode=run.returncode)
    except subprocess.TimeoutExpired:
        result=dict(status='FAIL',error='150-second worker cap',scientific_evidence=False,output=p.relative_to(ROOT).as_posix(),returncode=3)
    dump(p/'receipt.json',result);print(json.dumps(dict(status=result['status'],output=result['output'],error=result.get('error'))))
    return result['returncode']


if __name__=='__main__':raise SystemExit(main())
