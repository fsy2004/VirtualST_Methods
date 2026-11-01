"""Independent named SciPy integration checks for scene R5, invented only.

R2 predictor mathematics and R4 composite-gradient checks are reused unchanged.
"""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def phase_checks(R):
    import numpy as np
    from scipy.optimize import OptimizeResult
    from work.research_hub_20261016.d407_scene_transfer_r4_check_v044c import fake_result
    original_evaluate=R.evaluate;original_minimize=R.minimize;original_time=R.time
    class Clock:
        def __init__(self):self.now=0.
        def monotonic(self):return self.now
    clock=Clock();R.time=clock;problem=dict(count_scale=1.,target=np.zeros((1,4)))
    def build(fn,mode='scene',cap=10,phase_number=0):
        R.evaluate=fn;active,_,u0=R.coordinates(mode);budget=R.EvaluationBudget(0.,{})
        initial=budget.run(problem,u0,mode,'warm',1.,active,'PHASE_INITIAL')
        shared=dict(incumbent=R.snapshot(initial),accepted=0,steps=[],trajectory=[])
        phase=R.SolverPhase(problem,mode,'warm',1.,phase_number,cap,active,budget,initial,shared)
        return phase,shared,budget,u0
    results={}
    try:
        active,_,u0=R.coordinates('scene');n=len(u0)
        def constant(problem,u,mode,stage,tau=None,active=None):
            return fake_result(R,u,mode,1.,np.ones(len(u)),J=1. if np.array_equal(u,u0) else 0.)
        phase,shared,budget,u0=build(constant)
        phase.fun(u0.copy());phase.fun(u0.copy())
        assert budget.calls==1 and phase.new_trials==0
        for k in range(12):
            point=u0.copy();point[0]+=(k+1)*.001;phase.fun(point)
            if k==5:phase.fun(u0.copy()) # library-memory restart duplicate
        refused=u0.copy();refused[0]+=.013
        try:phase.fun(refused)
        except R.S.FitIncomplete as error:assert 'THIRTEENTH' in str(error)
        else:raise AssertionError('internal restart exceeded12 NEW trials')
        assert budget.calls==13 and shared['accepted']==0 and shared['incumbent']['J']==1.
        assert len(phase.requests)==16 and phase.new_trials==12
        results['FG_cache_restart_trial_limit']=dict(full_evaluations=13,initial_cached_requests=3,uncached_trials=12,
            thirteenth_refused_before_evaluation=True,FG_never_published_lower_J=True)
        center=u0.copy();center[0]-=.02
        def quadratic(problem,u,mode,stage,tau=None,active=None):
            d=u-center;return fake_result(R,u,mode,.5*float(d@d),d)
        # Full qualified trial before deadline, callback arrives after deadline.
        clock.now=0.;phase,shared,budget,u0=build(quadratic);phase.fun(center);clock.now=211.
        try:phase.callback(center)
        except R.BudgetExpired:pass
        else:raise AssertionError('expired NEW_X callback committed')
        assert shared['accepted']==0 and np.array_equal(shared['incumbent']['u'],u0)
        results['late_callback_atomic']=True
        # Library success/result.x cannot replace a point that never had NEW_X.
        clock.now=0.;phase,shared,budget,u0=build(quadratic)
        def false_success(fun,x0,**kw):
            fun(center)
            return OptimizeResult(x=center,success=True,status=0,message='fabricated success without NEW_X',nit=0,nfev=1)
        R.minimize=false_success
        try:phase.run()
        except R.S.FitIncomplete as error:assert 'WITHOUT_OWN_PG_OR_CAP' in str(error)
        else:raise AssertionError('library success was blindly admitted')
        assert shared['accepted']==0 and np.array_equal(shared['incumbent']['u'],u0)
        results['success_and_result_x_not_publication']=True
        clock.now=0.;phase,shared,budget,u0=build(quadratic)
        def late_return(fun,x0,**kw):
            fun(center);clock.now=211.
            return OptimizeResult(x=center,success=True,status=0,message='late return',nit=0,nfev=1)
        R.minimize=late_return
        try:phase.run()
        except R.BudgetExpired:pass
        else:raise AssertionError('late successful result.x was published')
        assert shared['accepted']==0 and np.array_equal(phase.current['u'],u0)
        results['late_library_return_not_publication']=True
        clock.now=0.
        def numerical_failure(problem,u,mode,stage,tau=None,active=None):
            if not np.array_equal(u,u0):raise R.S.FitIncomplete('injected field/root qualification failure')
            return fake_result(R,u,mode,1.,np.ones(len(u)))
        phase,shared,budget,u0=build(numerical_failure);point=u0.copy();point[0]-=.001
        try:phase.fun(point)
        except R.S.FitIncomplete:pass
        else:raise AssertionError('numerical failure replaced by surrogate objective')
        assert budget.failed==1 and phase.new_trials==1 and len(phase.cache)==1 and shared['accepted']==0
        results['numerical_FG_failure_no_surrogate_or_publication']=True
        # Equal F with nonstationary committed point is never a fake accepted
        # update. Exact zero-gradient committed point can complete with zero.
        def equal_nonstationary(problem,u,mode,stage,tau=None,active=None):
            return fake_result(R,u,mode,1.,np.ones(len(u)))
        phase,shared,budget,u0=build(equal_nonstationary);point=u0.copy();point[0]-=.001;phase.fun(point)
        try:phase.callback(point)
        except R.S.FitIncomplete as error:assert 'STAGNATION' in str(error)
        else:raise AssertionError('equal-F nonstationarity admitted')
        assert shared['accepted']==0
        def zero(problem,u,mode,stage,tau=None,active=None):return fake_result(R,u,mode,1.,np.zeros(len(u)))
        phase,shared,budget,u0=build(zero)
        try:phase.callback(u0.copy())
        except StopIteration:pass
        else:raise AssertionError('genuine zero-gradient stop missing')
        assert phase.reason=='STATIONARY' and shared['accepted']==0
        results['equal_F_no_fake_acceptance_and_true_zero_PG']=True
        close_center=u0.copy();close_center[0]-=1e-8
        def ulp_flat(problem,u,mode,stage,tau=None,active=None):
            d=u-close_center;return fake_result(R,u,mode,1.+.5*float(d@d),d)
        phase,shared,budget,u0=build(ulp_flat);phase.fun(close_center)
        assert phase.current['F']==phase.cache[phase.key(close_center)]['F']
        try:phase.callback(close_center)
        except R.S.FitIncomplete as error:assert 'STAGNATION' in str(error)
        else:raise AssertionError('unqualified OLD PG was replaced by stationary equal-F candidate')
        np.testing.assert_array_equal(phase.current['u'],u0);assert shared['accepted']==0
        phase,shared,budget,u0=build(ulp_flat,phase_number=1);shared['accepted']=1;phase.fun(close_center)
        try:phase.callback(close_center)
        except StopIteration:pass
        else:raise AssertionError('globally post-accepted OLD PG did not complete phase')
        assert phase.reason=='STATIONARY' and phase.accepted==0 and shared['accepted']==1
        np.testing.assert_array_equal(phase.current['u'],u0)
        np.testing.assert_array_equal(shared['incumbent']['u'],u0)
        results['global_accepted_PG_equal_F_OLD_state_oracle']=dict(global0_old_PG_1e_minus8_incomplete=True,
            globally_postaccepted_old_PG_1e_minus8_stationary=True,candidate_PG0_never_published=True)
        # Missing callback qualification cannot trigger uncharged recomputation.
        phase,shared,budget,u0=build(quadratic)
        try:phase.callback(center)
        except R.S.FitIncomplete as error:assert 'MISSING_QUALIFIED_RECORD' in str(error)
        else:raise AssertionError('unqualified NEW_X accepted')
        assert budget.calls==1 and shared['accepted']==0
        results['callback_requires_previously_qualified_exact_point']=True
        # Actual SciPy, not a synthetic callback sequence: curved active-bound QP.
        # x0>=0 binds; solving free gradient gives x1=.55 and active gradient=.35.
        R.minimize=original_minimize;clock.now=0.;mode='local';active,_,start=R.coordinates(mode)
        c=start.copy();c[:2]=[-.2,.7];H=np.eye(len(start));H[:2,:2]=[[4.,3.],[3.,4.]]
        def curved(problem,u,mode,stage,tau=None,active=None):
            d=u-c;return fake_result(R,u,mode,.5*float(d@H@d),H@d)
        phase,shared,budget,start=build(curved,mode=mode)
        calls=[]
        def spy(fun,x0,**kw):
            calls.append(kw);return original_minimize(fun,x0,**kw)
        R.minimize=spy;phase.run();record=phase.report()
        np.testing.assert_allclose(phase.current['u'][:2],[0.,.55],atol=3e-5,rtol=0)
        assert phase.reason=='STATIONARY' and 0<shared['accepted']<=10
        assert phase.current['g'][0]>.3 and abs(phase.current['g'][1])<=1e-4
        assert len(active)==13 and len(calls)==1
        options=calls[0]['options'];assert calls[0]['method']=='L-BFGS-B' and calls[0]['jac'] is True
        assert options['maxcor']==16 and options['maxls']==12 and options['maxiter']==10
        assert options['ftol']==0 and options['gtol']==1e-12 and np.isinf(options['maxfun'])
        assert len(calls[0]['bounds'])==13
        for step in shared['steps']:
            old=np.asarray(step['old_u']);new=np.asarray(step['new_u']);g=H@(old-c)
            bound=step['old_F']+1e-4*float(g@(new-old))
            np.testing.assert_allclose(step['armijo_bound'],bound,atol=1e-12)
            assert step['new_F']<step['old_F'] and step['new_F']<=bound and step['new_full_trials']<=12
        results['actual_scipy_curved_active_bound']=dict(unit_solution=phase.current['u'][:2].tolist(),
            gradient=phase.current['g'][:2].tolist(),accepted=shared['accepted'],full_evaluations=budget.calls,
            scipy_library=record['library'],inactive_dimensions_removed=True,settings_verified=True,
            all_NEW_X_Armijo_transactions_independently_recomputed=True)
        # Legal callback stop at the phase accepted cap is sufficient even when
        # SciPy's result.success is false; 100MAX, not 100 fabricated iterations.
        def capped(problem,u,mode,stage,tau=None,active=None):return fake_result(R,u,mode,float(u@u),2*u)
        R.evaluate=capped;clock.now=0.
        def capped_library(fun,x0,**kw):
            x=np.asarray(x0).copy();fun(x)
            for count in range(kw['options']['maxiter']+1):
                x=.99*x;fun(x)
                try:kw['callback'](x)
                except StopIteration:
                    return OptimizeResult(x=np.ones_like(x),success=False,status=99,message='audited callback cap',nit=count+1,nfev=count+2)
            raise AssertionError('callback failed to stop at phase cap')
        R.minimize=capped_library
        theta,gamma,cap_report=R.optimize(problem,'scene',{},start_time=0.)
        assert cap_report['learning_complete'] and cap_report['accepted_steps']==100
        assert [v['accepted_steps'] for v in cap_report['stages']]==[10,10,10,70]
        np.testing.assert_allclose(cap_report['unit'],R.coordinates('scene')[2]*.99**100,atol=1e-14)
        assert all(not v['library']['success'] for v in cap_report['stages'])
        assert cap_report['probe']['all_trials_completed'] and not cap_report['probe']['training_update']
        results['100MAX_audited_callbacks_not_library_success']=dict(accepted=100,phase_counts=[10,10,10,70],
            result_x_ignored=True,probe_better_points_not_adopted=True)
    finally:R.evaluate=original_evaluate;R.minimize=original_minimize;R.time=original_time
    return results

def budget_checks(R,fields):
    import numpy as np
    from work.research_hub_20261016.d407_scene_transfer_r4_check_v044c import fake_result
    original_evaluate=R.evaluate;original_time=R.time;original_prepare=R.S.prepare_training
    class Clock:
        def __init__(self):self.now=0.
        def monotonic(self):return self.now
    clock=Clock();active,_,u=R.coordinates('scene');problem=dict(count_scale=1.,target=np.zeros((1,4)))
    def zero(problem,u,mode,stage,tau=None,active=None):return fake_result(R,u,mode,0.,np.zeros(len(u)))
    R.time=clock;R.evaluate=zero
    try:
        budget=R.EvaluationBudget(0.,{})
        for _ in range(300):budget.run(problem,u,'scene','hard',None,active,'CONTROL')
        assert budget.calls==budget.completed==300
        clock.now=210.
        try:budget.run(problem,u,'scene','hard',None,active,'EXPIRED_LEARNING')
        except R.BudgetExpired:pass
        else:raise AssertionError('learning reserve was extended')
        budget.run(problem,u,'scene','hard',None,active,'RESERVED_QUALIFICATION',True)
        clock.now=240.
        try:budget.run(problem,u,'scene','hard',None,active,'EXPIRED_TOTAL',True)
        except R.BudgetExpired:pass
        else:raise AssertionError('total wall deadline was extended')
        clock.now=0.
        def late(problem,u,mode,stage,tau=None,active=None):clock.now=211.;return zero(problem,u,mode,stage,tau,active)
        R.evaluate=late;budget=R.EvaluationBudget(0.,{})
        try:budget.run(problem,u,'scene','warm',1.,active,'LATE_FG')
        except R.BudgetExpired:pass
        else:raise AssertionError('late FG was counted qualified')
        assert budget.calls==budget.failed==1 and budget.completed==0
        clock.now=0.;R.evaluate=zero
        def cache_cost(bank,fs):clock.now=211.;return problem
        R.S.prepare_training=cache_cost
        state,report=R.fit(fields,dict(panel=['signal','constant','A_only','unsupported']))
        assert state is None and report['phase']=='PREPARATION' and report['status']=='OPTIMIZATION_INCOMPLETE'
        assert report['seconds']==211. and report['complete_evaluations_attempted']==0
    finally:R.evaluate=original_evaluate;R.time=original_time;R.S.prepare_training=original_prepare
    return dict(no_240_call_cap_300_controlled_evaluations_passed=True,learning_cutoff_seconds=210,total_seconds=240,
        late_FG_failed_not_qualified=True,cache_time_charged_from_fit_entry=True,qualification_30second_reserve=True)

def actual_fit_check(R,fields,query,problem,p):
    import numpy as np
    original_minimize=R.minimize;options_seen=[]
    def spy(fun,x0,**kw):
        options_seen.append(dict(dimension=len(x0),method=kw['method'],jac=kw['jac'],options=kw['options'].copy()))
        return original_minimize(fun,x0,**kw)
    R.minimize=spy
    try:state,report=R.fit(fields,dict(mode='scene',panel=['signal','constant','A_only','unsupported']))
    finally:R.minimize=original_minimize
    assert state is not None,'invented R5 fit returned no coherent numerical state'
    assert report['accepted_steps']<=100 and report['complete_evaluations_attempted']<=1217
    assert report['complete_evaluations_attempted']==report['complete_evaluations_returned_qualified']+report['complete_evaluations_failed']
    assert state['meta']['fit_version']==R.VERSION and state['meta']['prediction_source_sha256']==R.PREDICTION_SOURCE_SHA256
    assert state['meta']['fitting']['maxcor']==16 and state['meta']['fitting']['maxls']==12
    for row in options_seen:
        opt=row['options'];assert row['dimension']==16 and row['method']=='L-BFGS-B' and row['jac'] is True
        assert opt['maxcor']==16 and opt['maxls']==12 and opt['maxiter'] in (10,70)
        assert opt['ftol']==0. and opt['gtol']==1e-12 and np.isinf(opt['maxfun'])
    events={row['index']:row for row in report['evaluation_receipts']};committed=[]
    for phase in report['stages']:
        assert phase['accepted_steps']<=phase['maximum_steps']
        for request in phase.get('FG_requests',[]):
            if request['status']=='CACHE_HIT':assert request['evaluation'] in events
            if 'new_trials_since_commit' in request:assert request['new_trials_since_commit']<=12
        commits=[row for row in phase.get('callback_receipts',[]) if row['status']=='COMMITTED']
        assert len(commits)==phase['accepted_steps']
        committed.extend(row['evaluation'] for row in commits)
    assert len(committed)==report['accepted_steps']==len(report['step_receipts'])
    for step in report['step_receipts']:
        event=events[step['evaluation']]
        assert event['status']=='QUALIFIED' and event['role']=='SCIPY_FG_TRIAL' and event['F']==step['new_F']
        assert step['new_full_trials']<=12 and len(step['new_trial_evaluation_ids'])==step['new_full_trials']
        assert step['slope']<0 and step['new_F']<step['old_F']
        np.testing.assert_allclose(step['armijo_bound'],step['old_F']+1e-4*step['slope'],atol=1e-12)
        assert step['new_F']<=step['armijo_bound']
    eligible={row['index'] for row in events.values() if row['role']=='PHASE_INITIAL' and row['status']=='QUALIFIED'}|set(committed)
    best=min((events[i] for i in eligible),key=lambda row:(row['J'],row['index']))
    assert best['index']==report['selected_evaluation']
    assert report['probe']['all_trials_completed'] and len(report['probe']['steps'])==12
    assert report['probe']['training_update'] is False
    u=np.asarray(report['unit']);active=R.coordinates('scene')[0]
    final=R.evaluate(problem,u,'scene','hard',None,active)
    for k,record in enumerate(report['probe']['steps']):
        expected=np.clip(u-4*2.**(-k)*final['g_J'],0,1)
        np.testing.assert_allclose(record['u'],expected,atol=1e-14)
        replay=R.evaluate(problem,expected,'scene','hard',None,active)
        np.testing.assert_allclose([record['J'],record['R']],[replay['J'],replay['R']],atol=1e-10)
        np.testing.assert_allclose(record['relative_decrease'],(final['J']-replay['J'])/max(1,abs(final['J'])),atol=1e-10)
        np.testing.assert_allclose(record['raw_relative_decrease_descriptive'],(final['R']-replay['R'])/max(1,abs(final['R'])),atol=1e-10)
    expected_status='QUALIFIED' if report['learning_complete'] and report['probe']['maximum_relative_selection_decrease']<=1e-4 else 'OPTIMIZATION_INCOMPLETE'
    assert report['status']==expected_status
    pred=R.predict(state,query,{});np.testing.assert_array_equal(pred,R.S.predict(state,query,{}))
    np.savez(p/'state.npz',**state['arrays']);dump(p/'meta.json',state['meta']);dump(p/'query.json',query);dump(p/'fit_report.json',report)
    proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_r5_check_v044c','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=30)
    (p/'fresh.log').write_bytes(proc.stdout+proc.stderr);assert proc.returncode==0,(proc.stdout+proc.stderr).decode(errors='replace')
    np.testing.assert_array_equal(pred,np.load(p/'pred.npy',allow_pickle=False))
    return dict(status=report['status'],stop_reason=report['stop_reason'],accepted_steps=report['accepted_steps'],
        phase_summaries=[{k:phase.get(k) for k in ('phase','kind','accepted_steps','maximum_steps','status','projected_gradient_infinity','cache_hits','library')} for phase in report['stages']],
        full_evaluations=report['complete_evaluations_attempted'],failed_evaluations=report['complete_evaluations_failed'],seconds=report['seconds'],
        J_probe_maximum_decline=report['probe']['maximum_relative_selection_decrease'],
        same_probe_raw_maximum_decline_descriptive=report['probe']['maximum_relative_raw_risk_decrease_descriptive'],
        all12_probes_recomputed=True,probe_points_never_adopted=True,accepted_vs_FG_transactions_audited=True,
        independent_replay_evaluations=13,selected_J=report['selected_J'],selected_R=report['selected_R'],
        fresh_saved_H_only_fit_RNA_reload_trapped_exact=True,same_frozen_R2_predictor_exact=True,
        maximum_field_residual=report['maximum_field_residual'],maximum_gamma_root_residual=report['maximum_gamma_root_residual'])

def perform(p):
    import torch
    torch.set_num_threads(1)
    from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as R
    from work.research_hub_20261016.d407_scene_transfer_check_v044c import fixture
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    sha=R.H.sha(Path(R.__file__));source4=R.H.sha(Path(R.R4.__file__));assert source4==R.R4_SOURCE_SHA256
    base=R.H.sha(Path(R.S.__file__));assert base==R.PREDICTION_SOURCE_SHA256
    start=time.monotonic();mem=memory();bank,fields,query=fixture(R.S,p);problem=R.S.prepare_training(bank,fields)
    checks=dict(SciPy_integration=phase_checks(R),budget=budget_checks(R,fields));memory()
    checks['single_actual_cold_fit']=actual_fit_check(R,fields,query,problem,p)
    assert R.H.sha(Path(R.__file__))==sha and R.H.sha(Path(R.R4.__file__))==source4 and R.H.sha(Path(R.S.__file__))==base
    return dict(status='PASS',model_sha256=sha,helper_R4_sha256=source4,prediction_model_sha256=base,checker_sha256=R.H.sha(Path(__file__)),
        checks=checks,scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-start,memory_before=mem,memory_after=memory(),
        reused_R2_receipt='work/d407_scene_transfer_constructed_v044c/check_82a525877ea1/receipt.json',
        reused_R4_receipt='work/d407_scene_transfer_r4_constructed_v044c/check_6ebd15c2ebb8/receipt.json',
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['SciPy integration contracts and one invented cold fit only; numerical adequacy reported separately',
            'R2/R4 mathematical proofs reused without rerunning their full tests',
            'No real data/card/release or scientific benefit; no global optimality claim'])

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np,torch
        torch.set_num_threads(1)
        from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as R
        from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
        memory()
        def fail(*a,**kw):raise RuntimeError('saved R5 query attempted fitting/source RNA reload')
        R.fit=R.optimize=R.evaluate=R.minimize=R.S.fit=R.S.optimize=R.S.prepare_training=R.S._scaler=R.S.count_field=R.S.native_anchor=R.E.native=fail
        p=Path(sys.argv[2])
        with np.load(p/'state.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
        np.save(p/'pred.npy',R.predict(dict(arrays=a,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_scene_transfer_r5_constructed_v044c'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_r5_check_v044c','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=run.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180-second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r)
    print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
