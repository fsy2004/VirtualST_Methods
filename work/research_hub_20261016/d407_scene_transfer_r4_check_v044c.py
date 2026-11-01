"""Named R4 composite-gradient, transactional solver and saved-query checks.

Reuses the frozen R2 predictor proof and invented fixture, never real arrays.
"""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def manual_profile(local,joint,target,weight,penalty):
    """Analytic full gamma chain in independent NumPy coordinates [l,j]."""
    import numpy as np
    l=np.asarray(local,float).ravel();j=np.asarray(joint,float).ravel();y=np.asarray(target,float).ravel();w=np.asarray(weight,float).ravel()
    delta=j-l;n=len(l);A=float(np.sum(w*delta**2)+penalty);b=float(np.sum(w*delta*(y-l)));ratio=b/A;gamma=float(np.clip(ratio,0,1))
    dA=np.r_[-2*w*delta,2*w*delta];db=np.r_[-w*(y-l+delta),w*(y-l)]
    dgamma=(db-gamma*dA)/A if 0<ratio<1 else np.zeros(2*n)
    raw=l+gamma*delta;mu=np.maximum(0,raw);direct=np.column_stack(((1-gamma)*np.eye(n),gamma*np.eye(n)))
    draw=direct+delta[:,None]*dgamma[None,:]
    gR=(2*w*(mu-y)*(raw>0))@draw;gJ=gR+2*penalty*gamma*dgamma
    risk=float(np.sum(w*(mu-y)**2));objective=risk+penalty*gamma**2
    return dict(raw=risk,J=objective,gamma=gamma,gradient_raw=gR,gradient_J=gJ,negative_predictions=int(np.sum(raw<0)),
                dgamma=dgamma,detached_J_gradient=(2*w*(mu-y)*(raw>0))@direct)

def profile_checks(R):
    import numpy as np,torch
    cases=[('interior_negative',[-2.,2.],[-1.,0.],[0.,1.]),
           ('saturated_zero',[-2.,2.],[-3.,3.],[0.,1.]),
           ('saturated_one',[-3.,1.],[-2.,2.],[0.,5.])]
    reports={}
    for name,l,j,y in cases:
        w=np.array([.5,.5]);pen=.1;x=np.r_[l,j]
        value=R.S.tensor(x).requires_grad_(True)
        h=R.hard_profile(value[:2],value[2:],R.S.tensor(y),R.S.tensor(w),pen)
        gR=torch.autograd.grad(h['R'],value,retain_graph=True)[0].numpy()
        gJ=torch.autograd.grad(h['J'],value)[0].numpy();manual=manual_profile(l,j,y,w,pen)
        np.testing.assert_allclose([float(h['R']),float(h['J'])],[manual['raw'],manual['J']],atol=1e-13)
        np.testing.assert_allclose(gR,manual['gradient_raw'],atol=1e-12)
        np.testing.assert_allclose(gJ,manual['gradient_J'],atol=1e-12)
        fdR=[];fdJ=[]
        for index in range(4):
            plus=x.copy();minus=x.copy();plus[index]+=2e-6;minus[index]-=2e-6
            a=R.hard_profile(R.S.tensor(plus[:2]),R.S.tensor(plus[2:]),R.S.tensor(y),R.S.tensor(w),pen)
            b=R.hard_profile(R.S.tensor(minus[:2]),R.S.tensor(minus[2:]),R.S.tensor(y),R.S.tensor(w),pen)
            fdR.append((float(a['R'])-float(b['R']))/4e-6);fdJ.append((float(a['J'])-float(b['J']))/4e-6)
        error=max(float(np.max(np.abs(fdR-gR))),float(np.max(np.abs(fdJ-gJ))));assert error<1e-8
        if name=='interior_negative':assert 0<float(h['gamma'])<1 and np.max(np.abs(gJ-manual['detached_J_gradient']))>.1
        else:assert float(h['gamma'])==(0 if name.endswith('zero') else 1)
        reports[name]=dict(gamma=float(h['gamma']),negative_predictions=manual['negative_predictions'],full_chain_fd_max=error,
            detached_envelope_error=float(np.max(np.abs(gJ-manual['detached_J_gradient']))))
    # Exact saturation/clip boundaries have derivative0 by convention; central
    # differences there need not equal the chosen one-sided subgradient.
    l=R.S.tensor([0.]).requires_grad_(True);j=l+0.;h=R.hard_profile(l,j,R.S.tensor([1.]),R.S.tensor([1.]),.1)
    g=torch.autograd.grad(h['J'],l)[0];np.testing.assert_array_equal(g.numpy(),np.zeros(1))
    return reports

def actual_gradient_checks(R,problem):
    import numpy as np
    active,_,u=R.coordinates('scene');hard=R.evaluate(problem,u,'scene','hard',None,active)
    warm=R.evaluate(problem,u,'scene','warm',.1*problem['count_scale'],active);errors={}
    for name,stage,key,gradkey in [('raw','hard','R','g_R'),('hard_J','hard','J','g_J'),('warm','warm','F','g')]:
        fd=[];base=hard if stage=='hard' else warm;tau=None if stage=='hard' else .1*problem['count_scale']
        for index in range(len(u)):
            plus=u.copy();minus=u.copy();plus[index]+=2e-6;minus[index]-=2e-6
            vp=R.evaluate(problem,plus,'scene',stage,tau,active)[key];vm=R.evaluate(problem,minus,'scene',stage,tau,active)[key]
            fd.append((vp-vm)/4e-6)
        error=float(np.max(np.abs(fd-base[gradkey])));assert error<2e-6,(name,error)
        errors[name]=error
    assert len(R.coordinates('local')[0])==13 and len(R.coordinates('unsmoothed')[0])==15
    return dict(full_unitbox_parameters=16,coordinate_fd=errors,initial_hard_gamma=hard['gamma'],inactive_modes_scoped=True)

def criterion_counterexample(R):
    import numpy as np,torch
    lam=.961;theta_star=lam/(.5+2*lam)
    def values(theta):
        unit=R.S.tensor(float(theta)).requires_grad_(True)
        local=torch.stack((30+unit,31+unit))[:,None];joint=local+R.S.tensor([[1.],[0.]])
        h=R.hard_profile(local,joint,R.S.tensor([[31.],[31.]]),R.S.tensor([[.5],[.5]]),lam)
        gJ=torch.autograd.grad(h['J'],unit,retain_graph=True)[0];gR=torch.autograd.grad(h['R'],unit)[0]
        return dict(J=float(h['J'].detach()),R=float(h['R'].detach()),gJ=float(gJ),gR=float(gR),gamma=float(h['gamma'].detach()))
    optimum=values(theta_star);expected_raw_gradient=theta_star/(1+2*lam)
    np.testing.assert_allclose(optimum['gR'],expected_raw_gradient,atol=1e-14)
    assert abs(optimum['gJ'])<1e-13 and optimum['gR']>.1
    old_raw=[];new_J=[];raw_on_J=[]
    for k in range(12):
        step=2*2.**(-k)
        old=values(np.clip(theta_star-step*optimum['gR'],0,1))
        new=values(np.clip(theta_star-step*optimum['gJ'],0,1))
        old_raw.append((optimum['R']-old['R'])/max(1,abs(optimum['R'])))
        new_J.append((optimum['J']-new['J'])/max(1,abs(optimum['J'])))
        raw_on_J.append((optimum['R']-new['R'])/max(1,abs(optimum['R'])))
    assert max(old_raw)>1e-4 and max(new_J)<=1e-12
    hessian=2-1/(1+2*lam);assert hessian>0
    return dict(native_observed_counts=[31,31],patient_entry_weights=[.5,.5],count_scale=961.,lambda_gamma=lam,
        theta_J_global_optimum=theta_star,positive_J_hessian=hessian,gradient_J=optimum['gJ'],gradient_raw=optimum['gR'],
        old_raw_probe_maximum_decline=max(old_raw),R4_J_probe_maximum_decline=max(new_J),raw_on_same_J_probes_descriptive_max=max(raw_on_J),
        old_raw_criterion_false_rejection=True,R4_same_J_criterion_pass=True,
        scope='Exact one-dimensional prediction circuit; preserves RAW scientific endpoint and all12 step scales/thresholds')

def fake_result(R,u,mode,F,g,Rvalue=None,gR=None,J=None,gJ=None):
    import numpy as np
    u=np.asarray(u,float);g=np.asarray(g,float)
    return dict(u=u.copy(),theta=R.theta_from_unit(R.S.tensor(u),mode).numpy(),F=float(F),g=g.copy(),
        R=float(F if Rvalue is None else Rvalue),J=float(F if J is None else J),
        g_R=g.copy() if gR is None else np.asarray(gR,float).copy(),g_J=g.copy() if gJ is None else np.asarray(gJ,float).copy(),
        gamma=0.,surrogate=float(F),gamma_warm=None,root=None,diagnostics=dict(maximum_field_residual=0.))

def solver_checks(R):
    import numpy as np
    original=R.evaluate;active,_,u0=R.coordinates('scene');n=len(u0)
    problem=dict(count_scale=1.,target=np.zeros((1,4)))
    reports={}
    def run(fn,config=None,clock=None):
        previous_time=R.time;R.evaluate=fn
        if clock is not None:R.time=clock
        try:return R.optimize(problem,'scene',config or {},start_time=0. if clock is not None else None)
        finally:R.evaluate=original;R.time=previous_time
    # Initial exact stationarity and after-accepted genuine stationarity.
    for label,center in [('initial_zero',u0.copy()),('after_accepted',u0.copy())]:
        if label=='after_accepted':center[0]-=.02
        def quadratic(problem,u,mode,stage,tau=None,active=None):
            d=u-center;return fake_result(R,u,mode,.5*(d@d),d)
        theta,gamma,r=run(quadratic)
        assert r['status']=='QUALIFIED' and r['probe']['all_trials_completed']
        assert r['accepted_steps']==(0 if label=='initial_zero' else 1)
        for phase in r['stages']:
            assert phase['status']=='STATIONARY'
            expected=1e-4 if phase['accepted_steps'] else 1e-12
            assert phase['stationarity_threshold']==expected and phase['projected_gradient_infinity']<=expected
        reports[label]=dict(accepted_steps=r['accepted_steps'],evaluations=r['complete_evaluations_attempted'],
                            stages=r['stages'])
    # Tiny nonzero phase-initial PG must not be called stationary. A valid exact
    # quadratic descends once, then qualifies at its actual minimizer.
    center=u0.copy();center[0]-=1e-8
    def tiny(problem,u,mode,stage,tau=None,active=None):
        d=u-center;return fake_result(R,u,mode,.5*(d@d),d)
    _,_,tiny_report=run(tiny);assert tiny_report['accepted_steps']==1
    # Rejected finite candidates and failed numerical candidates may advertise
    # a better J, but neither can replace the accepted hard incumbent.
    calls=0
    def rejected(problem,u,mode,stage,tau=None,active=None):
        nonlocal calls
        calls+=1
        if stage=='warm' and calls>1:
            if calls%2==0:raise R.S.FitIncomplete('injected unqualified trial')
            return fake_result(R,u,mode,2.,np.ones(n),Rvalue=0.,J=0.)
        return fake_result(R,u,mode,1.,np.ones(n) if stage=='warm' else np.zeros(n))
    theta,gamma,r=run(rejected)
    assert r['status']=='OPTIMIZATION_INCOMPLETE' and r['accepted_steps']==0 and r['rejected_trials']==12
    assert r['complete_evaluations_failed']==6 and r['selected_J']==1.
    np.testing.assert_array_equal(r['unit'],u0)
    assert r['complete_evaluations_attempted']==r['complete_evaluations_returned_qualified']+r['complete_evaluations_failed']
    reports['rejected_and_failed_transactions']=dict(rejected=12,failed=6,accepted_incumbent_unchanged=True,evaluations=r['complete_evaluations_attempted'])
    # Independent dense inverse-BFGS reference for the actual two-loop helper.
    rng=np.random.default_rng(32);A=rng.normal(size=(n,n));A=A.T@A+np.eye(n);pairs=[]
    for _ in range(3):
        s=rng.normal(size=n);pairs.append((s,A@s))
    scale=float(np.clip((pairs[-1][0]@pairs[-1][1])/(pairs[-1][1]@pairs[-1][1]),1e-6,1e6));H=scale*np.eye(n)
    for s,y in pairs:
        rho=1/(s@y);V=np.eye(n)-rho*np.outer(s,y);H=V@H@V.T+rho*np.outer(s,s)
    g=rng.normal(size=n);np.testing.assert_allclose(R.lbfgs_direction(g,pairs),-H@g,atol=1e-11)
    # One ill-conditioned convex circuit exercises actual curvature history,
    # Armijo and the four phase caps without a scientific model grid.
    center=np.full(n,.15);D=np.diag(np.geomspace(.001,1000.,n))
    def ill(problem,u,mode,stage,tau=None,active=None):
        d=u-center;return fake_result(R,u,mode,.5*d@D@d,D@d)
    _,_,r=run(ill)
    assert r['accepted_steps']<=100 and all(s['accepted_steps']<=s['maximum_steps'] for s in r['stages'])
    assert r['complete_evaluations_attempted']<=1217
    for step in r['step_receipts']:
        old=np.asarray(step['old_u']);new=np.asarray(step['new_u']);gd=D@(old-center)
        bound=step['old_F']+1e-4*float(gd@(new-old))
        np.testing.assert_allclose(step['armijo_bound'],bound,atol=1e-10)
        assert step['new_F']<step['old_F'] and step['new_F']<=bound and step['memory_pairs']<=10
        assert 1<=step['trials']<=12
    reports['curvature_armijo_caps']=dict(accepted=r['accepted_steps'],evaluations=r['complete_evaluations_attempted'],
        phases=r['stages'],status=r['status'],two_loop_dense_reference=True,all_Armijo_receipts_independently_verified=True)
    # A real quadratic is interrupted before its first acceptance. Qualification
    # still probes its nonstationary J incumbent, using the reserved wall time.
    # This isolates exact probe scale/non-adoption without an inconsistent J/g.
    center=u0.copy();center[0]+=.2
    class ProbeClock:
        def __init__(self):self.now=0.
        def monotonic(self):return self.now
    probe_clock=ProbeClock();probe_calls=0
    def probe(problem,u,mode,stage,tau=None,active=None):
        nonlocal probe_calls
        probe_calls+=1
        if probe_calls==2:probe_clock.now=211.
        d=u-center;return fake_result(R,u,mode,float(d@d),2*d)
    _,_,r=run(probe,clock=probe_clock);assert r['status']=='OPTIMIZATION_INCOMPLETE' and r['probe']['all_trials_completed']
    for k,record in enumerate(r['probe']['steps']):
        expected=np.clip(u0-4*2.**(-k)*(2*(u0-center)),0,1)
        np.testing.assert_array_equal(record['u'],expected)
        assert record['step']==4*2.**(-k)
    np.testing.assert_array_equal(r['unit'],u0)
    assert r['probe']['maximum_relative_selection_decrease']>1e-4 and r['probe']['training_update'] is False
    reports['J_probe_exact_scale_no_adopt']=dict(trials=12,maximum_decline=r['probe']['maximum_relative_selection_decrease'],status=r['status'])
    hard_calls=0
    def probe_failure(problem,u,mode,stage,tau=None,active=None):
        nonlocal hard_calls
        if stage=='hard':
            hard_calls+=1
            if hard_calls==3:raise R.S.FitIncomplete('injected first probe failure')
        return fake_result(R,u,mode,0.,np.zeros(n))
    _,_,r=run(probe_failure);assert r['status']=='OPTIMIZATION_INCOMPLETE' and not r['probe']['all_trials_completed']
    assert r['probe']['completed_trials']==0 and r['complete_evaluations_failed']==1
    reports['failed_probe_incomplete']=True
    warm_center=u0.copy();warm_center[0]=.8;hard_center=u0.copy();hard_center[0]=.3
    def warm_escape(problem,u,mode,stage,tau=None,active=None):
        dw=u-warm_center;dh=u-hard_center;J=.5*float(dh@dh)
        return fake_result(R,u,mode,.5*float(dw@dw) if stage=='warm' else J,dw if stage=='warm' else dh,
                           Rvalue=J,gR=dh,J=J,gJ=dh)
    _,_,r=run(warm_escape)
    phase_initial=[next(v for v in r['trajectory'] if v['phase']==phase) for phase in range(4)]
    np.testing.assert_allclose(phase_initial[1]['u'],warm_center,atol=1e-14)
    np.testing.assert_array_equal(phase_initial[3]['u'],u0)
    assert r['stages'][0]['accepted_steps']==1 and r['stages'][3]['accepted_steps']==1
    assert r['status']=='QUALIFIED' and r['selected_J']==0
    reports['warm_trajectory_hard_incumbent_transition']=dict(warm_continues_despite_worse_hard_J=True,hard_starts_best_incumbent=True)
    return reports

def budgets_and_entry_clock(R,bank,fields):
    import numpy as np
    from types import SimpleNamespace
    original_evaluate=R.evaluate;original_time=R.time;original_prepare=R.S.prepare_training
    class Clock:
        def __init__(self):self.now=0.
        def monotonic(self):return self.now
    clock=Clock();active,_,u0=R.coordinates('scene');n=len(u0);problem=dict(count_scale=1.,target=np.zeros((1,4)))
    def constant(problem,u,mode,stage,tau=None,active=None):return fake_result(R,u,mode,0.,np.zeros(n))
    R.time=clock;R.evaluate=constant
    try:
        budget=R.EvaluationBudget(0.,{})
        for _ in range(300):budget.run(problem,u0,'scene','hard',None,active,'CONTROL_LEARNING')
        assert budget.calls==budget.completed==300 and budget.failed==0
        clock.now=210.
        try:budget.run(problem,u0,'scene','hard',None,active,'FORBIDDEN_LEARNING')
        except R.BudgetExpired as error:assert 'LEARNING_TIME' in str(error)
        else:raise AssertionError('learning 210-second reserve exceeded')
        budget.run(problem,u0,'scene','hard',None,active,'RESERVED_QUALIFICATION',True)
        assert budget.calls==301
        clock.now=240.;timed=R.EvaluationBudget(0.,{})
        try:timed.run(problem,u0,'scene','hard',None,active,'EXPIRED',True)
        except R.BudgetExpired:pass
        else:raise AssertionError('total 240-second deadline extended')
        assert timed.calls==0
        clock.now=0.;calls=0
        def late(problem,u,mode,stage,tau=None,active=None):
            nonlocal calls
            calls+=1
            if calls==2:clock.now=211.
            return fake_result(R,u,mode,1. if calls!=2 else 0.,np.ones(n) if stage=='warm' else np.zeros(n))
        R.evaluate=late;theta,gamma,report=R.optimize(problem,'scene',{},start_time=0.)
        assert report['accepted_steps']==0 and report['status']=='OPTIMIZATION_INCOMPLETE'
        assert report['probe']['all_trials_completed'] and report['complete_evaluations_failed']==1
        np.testing.assert_array_equal(report['unit'],u0)
        assert 'DEADLINE' in report['stop_reason']
        clock.now=0.
        def costly_cache(bank,fs):clock.now=211.;return problem
        R.S.prepare_training=costly_cache;R.evaluate=constant
        state,prep=R.fit(fields,dict(panel=['signal','constant','A_only','unsupported']))
        assert state is None and prep['status']=='OPTIMIZATION_INCOMPLETE' and prep['phase']=='PREPARATION'
        assert prep['complete_evaluations_attempted']==0 and prep['seconds']==211.
    finally:R.evaluate=original_evaluate;R.time=original_time;R.S.prepare_training=original_prepare
    return dict(no_240_evaluation_cap_300_controlled_calls_passed=True,all_calls_charged=True,
        actual_wall_210_learning_240_total_enforced=True,reserved_qualification_wall_seconds=30,cache_charged_from_fit_entry=True,
        returned_after_learning_deadline_not_accepted=True,final_probes_still_use_reserved_time=True,
        scope='Controlled clock/evaluator fault injection; no real waits or altered scientific budgets')

def fit_and_saved(R,bank,fields,query,problem,p):
    import numpy as np
    state,report=R.fit(fields,dict(mode='scene',panel=['signal','constant','A_only','unsupported']))
    assert state is not None,'invented complete fit returned no numerical state'
    assert report['accepted_steps']<=100 and report['complete_evaluations_attempted']<=1217
    assert report['complete_evaluations_attempted']==report['complete_evaluations_returned_qualified']+report['complete_evaluations_failed']
    assert state['meta']['fit_version']==R.VERSION and state['meta']['prediction_source_sha256']==R.PREDICTION_SOURCE_SHA256
    assert state['meta']['fitting']['probe_reserve_seconds']==30. and state['meta']['fitting']['worker_watchdog_seconds']==300
    assert report['probe']['all_trials_completed'] and len(report['probe']['steps'])==12
    assert report['probe']['training_update'] is False
    active=R.coordinates('scene')[0];u=np.asarray(report['unit']);final=R.evaluate(problem,u,'scene','hard',None,active)
    for k,record in enumerate(report['probe']['steps']):
        expected=np.clip(u-4*2.**(-k)*final['g_J'],0,1)
        np.testing.assert_allclose(record['u'],expected,atol=1e-14)
        direct=R.evaluate(problem,expected,'scene','hard',None,active)
        np.testing.assert_allclose(record['J'],direct['J'],atol=1e-10)
        np.testing.assert_allclose(record['R'],direct['R'],atol=1e-10)
        np.testing.assert_allclose(record['relative_decrease'],(final['J']-direct['J'])/max(1.,abs(final['J'])),atol=1e-10)
        np.testing.assert_allclose(record['raw_relative_decrease_descriptive'],(final['R']-direct['R'])/max(1.,abs(final['R'])),atol=1e-10)
    # All actual accepted Armijo states and same-evaluation objective/gradient
    # receipts are consistent; no probe or rejected point enters step receipts.
    events={v['index']:v for v in report['evaluation_receipts']}
    assert len(events)==report['complete_evaluations_attempted']
    for step in report['step_receipts']:
        event=events[step['evaluation']]
        assert event['role']=='ARMIJO_TRIAL' and event['status']=='QUALIFIED'
        assert step['new_F']==event['F'] and step['new_F']<step['old_F'] and step['new_F']<=step['armijo_bound']
        assert step['memory_pairs']<=10 and 1<=step['trials']<=12
    assert len(report['step_receipts'])==report['accepted_steps']
    learning=[v for v in report['evaluation_receipts'] if v['role'] in ('PHASE_INITIAL','ARMIJO_TRIAL') and v['status']=='QUALIFIED']
    # Rejected qualified Armijo evaluations can have lower J while higher stage
    # F, so the exact accepted set, rather than all finite trials, defines best.
    accepted_indices={step['evaluation'] for step in report['step_receipts']}|{v['evaluation'] for v in report['trajectory'] if v['accepted_phase']==0}
    accepted=[v for v in learning if v['index'] in accepted_indices]
    expected_best=min(accepted,key=lambda v:(v['J'],v['index']))
    assert report['selected_evaluation']==expected_best['index']
    expected_qualification=report['learning_complete'] and report['probe']['maximum_relative_selection_decrease']<=1e-4
    assert report['status']==('QUALIFIED' if expected_qualification else 'OPTIMIZATION_INCOMPLETE')
    pred=R.predict(state,query,{})
    np.testing.assert_array_equal(pred,R.S.predict(state,query,{}))
    np.savez(p/'state.npz',**state['arrays']);dump(p/'meta.json',state['meta']);dump(p/'query.json',query);dump(p/'fit_report.json',report)
    run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_r4_check_v044c','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=30)
    (p/'fresh.log').write_bytes(run.stdout+run.stderr);assert run.returncode==0,(run.stdout+run.stderr).decode(errors='replace')
    np.testing.assert_array_equal(pred,np.load(p/'pred.npy',allow_pickle=False))
    return dict(status=report['status'],stop_reason=report['stop_reason'],accepted_steps=report['accepted_steps'],
        stages=report['stages'],evaluations=report['complete_evaluations_attempted'],failed_evaluations=report['complete_evaluations_failed'],
        probe=report['probe'],seconds=report['seconds'],selected_J=report['selected_J'],selected_R=report['selected_R'],
        J_unitbox_probe_formula_and_J_raw_descriptive_risks_independently_recomputed=True,
        same_frozen_R2_prediction_exact=True,fresh_saved_H_only_no_fit_no_RNA_exact=True)

def perform(p):
    import torch
    torch.set_num_threads(1)
    from work.research_hub_20261016 import d407_scene_transfer_v044c_r4 as R
    from work.research_hub_20261016.d407_scene_transfer_check_v044c import fixture
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    sha=R.H.sha(Path(R.__file__));base_sha=R.H.sha(Path(R.S.__file__));assert base_sha==R.PREDICTION_SOURCE_SHA256
    helper_sha=R.H.sha(Path(R.R3.__file__));assert helper_sha==R.R3_SOURCE_SHA256
    started=time.monotonic();mem=memory();bank,fields,query=fixture(R.S,p);problem=R.S.prepare_training(bank,fields)
    results=dict(profile=profile_checks(R),criterion_counterexample=criterion_counterexample(R),
        actual_gradient=actual_gradient_checks(R,problem),solver=solver_checks(R),budget=budgets_and_entry_clock(R,bank,fields))
    memory();results['actual_fit']=fit_and_saved(R,bank,fields,query,problem,p)
    assert R.H.sha(Path(R.__file__))==sha and R.H.sha(Path(R.S.__file__))==base_sha and R.H.sha(Path(R.R3.__file__))==helper_sha
    return dict(status='PASS',model_sha256=sha,prediction_model_sha256=base_sha,mathematical_helper_sha256=helper_sha,checker_sha256=R.H.sha(Path(__file__)),
        checks=results,scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-started,memory_before=mem,memory_after=memory(),
        reused_R2_receipt='work/d407_scene_transfer_constructed_v044c/check_82a525877ea1/receipt.json',
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['Invented finite solver/gradient tests only; actual-fit adequacy status reported separately',
            'Controlled optimizer/clock circuits test transactions and budgets, not scientific benefit',
            'No real arrays/card/release; R2 predictor mathematical checks reused without rerun'])

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np,torch
        torch.set_num_threads(1)
        from work.research_hub_20261016 import d407_scene_transfer_v044c_r4 as R
        from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
        memory()
        def fail(*a,**kw):raise RuntimeError('saved R4 query tried fitting or source RNA reload')
        R.fit=R.optimize=R.evaluate=R.S.fit=R.S.optimize=R.S.prepare_training=R.S._scaler=R.S.count_field=R.S.native_anchor=R.E.native=fail
        p=Path(sys.argv[2])
        with np.load(p/'state.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
        np.save(p/'pred.npy',R.predict(dict(arrays=a,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_scene_transfer_r4_constructed_v044c'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_r4_check_v044c','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=run.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180-second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r)
    print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
