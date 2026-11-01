"""R5 genuine bound-aware L-BFGS-B fitting of the immutable whole scene model.

SciPy FG requests are evaluations, never accepted model updates. Only audited
NEW_X callbacks commit state. All field/prediction/composite-gradient helpers
reuse immutable R2/R3/R4 source; no source globals are monkeypatched.
"""
import copy
import time
import numpy as np
import scipy
from scipy.optimize import minimize
import torch
from work.research_hub_20261016 import d407_scene_transfer_v044c_r4 as R4

S=R4.S
H=R4.H
E=R4.E
require=R4.require
VERSION='d407.scene_transfer.v044c_r5'
PREDICTION_SOURCE_SHA256=R4.PREDICTION_SOURCE_SHA256
R3_SOURCE_SHA256=R4.R3_SOURCE_SHA256
R4_SOURCE_SHA256='dedb6bc26c53a61e4bbff011c7f3ae80767529252079c75ac099ff906156472a'
BudgetExpired=R4.BudgetExpired
coordinates=R4.coordinates
theta_from_unit=R4.theta_from_unit
hard_profile=R4.hard_profile
evaluate=R4.evaluate
projected_norm=R4.projected_norm


def snapshot(record):
    return copy.deepcopy(record)


class EvaluationBudget(R4.EvaluationBudget):
    """Same entry-origin wall deadline; this new module owns testable bindings."""
    def check(self,qualification=False):
        limit=self.deadline if qualification else self.learning_deadline
        if time.monotonic()>=limit:raise BudgetExpired('TOTAL_TIME' if qualification else 'LEARNING_TIME_RESERVED_FOR_PROBE')

    def run(self,problem,u,mode,stage,tau,active,role,qualification=False):
        self.check(qualification);self.calls+=1;index=self.calls
        try:
            answer=evaluate(problem,u,mode,stage,tau,active)
            self.check(qualification)
        except Exception as error:
            self.failed+=1;self.receipts.append(dict(index=index,role=role,status='FAILED',reason=type(error).__name__+': '+str(error)))
            raise
        self.completed+=1;answer['evaluation']=index
        self.receipts.append(dict(index=index,role=role,status='QUALIFIED',F=answer['F'],J=answer['J'],R=answer['R'],gamma=answer['gamma'],
            maximum_field_residual=answer['diagnostics']['maximum_field_residual'],root=answer['root']))
        return answer


class SolverPhase:
    """Transactional interface between SciPy requests and committed model state."""
    def __init__(self,problem,mode,kind,tau,phase,cap,active,budget,initial,shared):
        self.problem=problem;self.mode=mode;self.kind=kind;self.tau=tau;self.phase=phase;self.cap=cap
        self.active=active;self.budget=budget;self.shared=shared
        self.current=snapshot(initial);self.accepted=0;self.new_trials=0;self.trial_ids=[]
        self.requests=[];self.callbacks=[];self.reason=None;self.library_result=None
        first=snapshot(initial);first['phase_identity']=(self.phase,self.kind,self.tau)
        self.cache={self.key(initial['u']):first}

    def key(self,u):
        a=np.ascontiguousarray(u,dtype=np.float64)
        return (self.phase,self.kind,self.tau,a.shape,a.tobytes())

    def validate(self,u):
        a=np.asarray(u,dtype=np.float64)
        if a.shape!=self.current['u'].shape or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
            raise S.FitIncomplete('SCIPY_UNITBOX_CONTRACT')
        return a.copy()

    def fun(self,u):
        self.budget.check(False);a=self.validate(u);key=self.key(a)
        request=dict(request=len(self.requests)+1,phase=self.phase,u=a.tolist())
        self.requests.append(request)
        if key in self.cache:
            answer=self.cache[key];request.update(status='CACHE_HIT',evaluation=answer['evaluation'],new_trials_since_commit=self.new_trials)
        else:
            if self.new_trials>=12:
                request.update(status='REFUSED_THIRTEENTH_NEW_TRIAL',new_trials_since_commit=self.new_trials)
                raise S.FitIncomplete('SCIPY_THIRTEENTH_NEW_FULL_TRIAL_REFUSED')
            self.new_trials+=1
            try:
                answer=self.budget.run(self.problem,a,self.mode,self.kind,self.tau,self.active,'SCIPY_FG_TRIAL')
            except Exception as error:
                request.update(status='FAILED',reason=type(error).__name__+': '+str(error),new_trials_since_commit=self.new_trials)
                raise
            cached=snapshot(answer);cached['phase_identity']=(self.phase,self.kind,self.tau)
            self.cache[key]=cached;self.trial_ids.append(answer['evaluation'])
            request.update(status='NEW_FULL_EVALUATION',evaluation=answer['evaluation'],new_trials_since_commit=self.new_trials)
        self.budget.check(False)
        return float(answer['F']),np.asarray(answer['g'],float).copy()

    def threshold(self):
        return 1e-12 if self.shared['accepted']==0 else 1e-4

    def callback(self,u):
        """Called only by SciPy NEW_X. result.x is never used for publication."""
        self.budget.check(False);a=self.validate(u);key=self.key(a)
        receipt=dict(callback=len(self.callbacks)+1,phase=self.phase,u=a.tolist(),status='UNCOMMITTED')
        self.callbacks.append(receipt)
        if key not in self.cache:raise S.FitIncomplete('SCIPY_NEW_X_MISSING_QUALIFIED_RECORD')
        candidate=self.cache[key];old=self.current
        if candidate.get('phase_identity')!=(self.phase,self.kind,self.tau):raise S.FitIncomplete('SCIPY_CALLBACK_PHASE_IDENTITY')
        if not all(np.isfinite(candidate[k]).all() for k in ('F','g','R','J','g_R','g_J','gamma','theta')):
            raise S.FitIncomplete('NONFINITE_SCIPY_CALLBACK_RECORD')
        if not np.array_equal(candidate['u'],a):raise S.FitIncomplete('SCIPY_CALLBACK_CACHE_IDENTITY')
        delta=a-old['u'];slope=float(old['g']@delta);bound=old['F']+1e-4*slope
        if not np.any(delta) or candidate['F']==old['F']:
            pg=projected_norm(old['u'],old['g'])
            receipt.update(status='NO_COMMIT_EQUAL_OR_ZERO',projected_gradient_infinity=pg)
            if pg<=self.threshold():
                self.reason='STATIONARY';raise StopIteration
            raise S.FitIncomplete('SCIPY_STAGNATION_NOT_STATIONARY')
        if not (slope<0 and candidate['F']<old['F'] and candidate['F']<=bound):
            receipt.update(status='EXPLICIT_ARMIJO_REJECTED',old_F=old['F'],new_F=candidate['F'],slope=slope,armijo_bound=bound)
            raise S.FitIncomplete('SCIPY_NEW_X_FAILED_EXPLICIT_ARMIJO')
        # Prepare every owned object before the final deadline check/commit.
        committed=snapshot(candidate);new_incumbent=self.shared['incumbent']
        if committed['J']<new_incumbent['J']:new_incumbent=snapshot(committed)
        step_receipt=dict(phase=self.phase,evaluation=committed['evaluation'],old_F=old['F'],new_F=committed['F'],slope=slope,armijo_bound=bound,
            old_u=old['u'].tolist(),new_u=committed['u'].tolist(),new_trial_evaluation_ids=list(self.trial_ids),
            new_full_trials=self.new_trials,callback=receipt['callback'])
        self.budget.check(False)
        self.current=committed;self.shared['incumbent']=new_incumbent
        self.accepted+=1;self.shared['accepted']+=1;self.shared['steps'].append(step_receipt)
        self.new_trials=0;self.trial_ids=[]
        pg=projected_norm(committed['u'],committed['g'])
        receipt.update(status='COMMITTED',evaluation=committed['evaluation'],projected_gradient_infinity=pg,
            accepted_phase=self.accepted,accepted_total=self.shared['accepted'])
        self.shared['trajectory'].append(dict(phase=self.phase,evaluation=committed['evaluation'],accepted_total=self.shared['accepted'],
            accepted_phase=self.accepted,F=committed['F'],J=committed['J'],R=committed['R'],gamma=committed['gamma'],
            projected_gradient_infinity=pg,u=committed['u'].tolist()))
        self.budget.check(False)
        if pg<=1e-4:
            self.reason='STATIONARY_AT_CAP' if self.accepted>=self.cap else 'STATIONARY';raise StopIteration
        if self.accepted>=self.cap:self.reason='ACCEPTED_CAP';raise StopIteration

    def run(self):
        pg=projected_norm(self.current['u'],self.current['g'])
        if pg<=self.threshold():self.reason='STATIONARY';return
        self.library_result=minimize(self.fun,self.current['u'].copy(),jac=True,method='L-BFGS-B',
            bounds=[(0.,1.)]*len(self.active),callback=self.callback,
            options=dict(maxcor=16,maxls=12,maxiter=self.cap,ftol=0.,gtol=1e-12,maxfun=np.inf))
        self.budget.check(False)
        # Neither success nor result.x may override application-owned criteria.
        if self.reason is not None:return
        pg=projected_norm(self.current['u'],self.current['g'])
        if pg<=self.threshold():self.reason='STATIONARY';return
        if self.accepted>=self.cap:self.reason='ACCEPTED_CAP';return
        raise S.FitIncomplete('SCIPY_TERMINATED_WITHOUT_OWN_PG_OR_CAP: '+str(self.library_result.message))

    def report(self):
        library=None if self.library_result is None else dict(status=int(self.library_result.status),success=bool(self.library_result.success),
            message=str(self.library_result.message),nit=int(self.library_result.nit),nfev=int(self.library_result.nfev))
        return dict(phase=self.phase,kind=self.kind,tau=self.tau,accepted_steps=self.accepted,maximum_steps=self.cap,
            status=self.reason or 'OPTIMIZATION_INCOMPLETE',stationarity_threshold=self.threshold(),projected_gradient_infinity=projected_norm(self.current['u'],self.current['g']),
            history_reset=True,new_full_trials_since_last_commit=self.new_trials,FG_requests=self.requests,callback_receipts=self.callbacks,
            library=library,cache_entries=len(self.cache),cache_hits=sum(r['status']=='CACHE_HIT' for r in self.requests))


def qualify(problem,incumbent,mode,active,budget):
    """Exactly12 unchanged panel-scaled gJ probes; no probe can be adopted."""
    probe=dict(planned_trials=12,completed_trials=0,feasible_trials=0,all_trials_completed=False,training_update=False,threshold=1e-4,
        maximum_relative_selection_decrease=None,maximum_relative_raw_risk_decrease_descriptive=None,steps=[])
    final=None;failure=None
    if incumbent is None:return final,probe,'NO_QUALIFIED_INCUMBENT'
    try:
        final=budget.run(problem,incumbent['u'],mode,'hard',None,active,'INCUMBENT_REEVALUATION',True)
        for k in range(12):
            step=float(problem['target'].shape[1])*2.**(-k);u=np.clip(final['u']-step*final['g_J'],0.,1.)
            candidate=budget.run(problem,u,mode,'hard',None,active,'OBJECTIVE_J_PROBE',True)
            probe['completed_trials']+=1;probe['feasible_trials']+=1
            probe['steps'].append(dict(k=k,step=step,u=u.tolist(),J=candidate['J'],R=candidate['R'],evaluation=candidate['evaluation'],
                relative_decrease=(final['J']-candidate['J'])/max(1.,abs(final['J'])),
                raw_relative_decrease_descriptive=(final['R']-candidate['R'])/max(1.,abs(final['R']))))
        probe['all_trials_completed']=True
        probe['maximum_relative_selection_decrease']=max(0.,max(r['relative_decrease'] for r in probe['steps']))
        probe['maximum_relative_raw_risk_decrease_descriptive']=max(0.,max(r['raw_relative_decrease_descriptive'] for r in probe['steps']))
    except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:failure=type(error).__name__+': '+str(error)
    return final,probe,failure


def optimize(problem,mode='scene',config=None,start_time=None,budget=None):
    config={} if config is None else config
    if budget is None:budget=EvaluationBudget(time.monotonic() if start_time is None else start_time,config)
    active,theta0,u0=coordinates(mode);u=u0.copy()
    shared=dict(incumbent=None,accepted=0,steps=[],trajectory=[]);stages=[];complete=True;stop='ALL_PHASES_COMPLETE'
    for phase,(kind,tau,cap) in enumerate([('warm',problem['count_scale']*f,10) for f in (1.,.1,.01)]+[('hard',None,70)]):
        runner=None
        try:
            if kind=='hard' and shared['incumbent'] is not None:u=shared['incumbent']['u'].copy()
            initial=budget.run(problem,u,mode,kind,tau,active,'PHASE_INITIAL')
            if shared['incumbent'] is None or initial['J']<shared['incumbent']['J']:shared['incumbent']=snapshot(initial)
            runner=SolverPhase(problem,mode,kind,tau,phase,cap,active,budget,initial,shared)
            runner.run();u=runner.current['u'].copy();stages.append(runner.report())
        except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            stop=type(error).__name__+': '+str(error);complete=False
            record=runner.report() if runner is not None else dict(phase=phase,kind=kind,tau=tau,accepted_steps=0,maximum_steps=cap)
            record.update(status='OPTIMIZATION_INCOMPLETE',reason=stop);stages.append(record);break
    final,probe,failure=qualify(problem,shared['incumbent'],mode,active,budget)
    passed=complete and final is not None and probe['all_trials_completed'] and probe['maximum_relative_selection_decrease']<=1e-4
    if complete and not passed:stop='OBJECTIVE_J_PROBE_INCOMPLETE_OR_FAILED'
    selected=final if final is not None else shared['incumbent']
    report=dict(status='QUALIFIED' if passed else 'OPTIMIZATION_INCOMPLETE',version=VERSION,stop_reason=stop,learning_complete=complete,
        accepted_steps=shared['accepted'],maximum_accepted_steps=100,stages=stages,step_receipts=shared['steps'],trajectory=shared['trajectory'],
        complete_evaluations_attempted=budget.calls,complete_evaluations_returned_qualified=budget.completed,complete_evaluations_failed=budget.failed,
        complete_evaluations_finite_upper_bound=1217,evaluation_receipts=budget.receipts,probe=probe,probe_failure=failure,
        scipy_version=scipy.__version__,optimizer='L-BFGS-B',curvature_memory=16,maximum_new_full_trials_between_commits=12,
        active_parameters=active.tolist(),inactive_parameters=[i for i in range(16) if i not in set(active)],
        total_wall_seconds=budget.seconds,learning_wall_seconds=budget.seconds-30.,probe_reserve_seconds=30.,outer_worker_watchdog_seconds=300,
        seconds=time.monotonic()-budget.start,initial_theta=theta0.tolist(),initial_unit=u0.tolist(),
        maximum_field_residual=max((r.get('maximum_field_residual',0.) for r in budget.receipts),default=0.),
        maximum_gamma_root_residual=max((r['root']['residual'] for r in budget.receipts if r.get('root') is not None),default=0.),
        scientific_evidence=False,qualification='audited NEW_X phase completion plus12 directional J probes; no global optimum claim')
    accepted_ids={r['evaluation'] for r in shared['steps']}
    report['rejected_full_trial_evaluations']=[r['index'] for r in budget.receipts if r['role']=='SCIPY_FG_TRIAL' and r['index'] not in accepted_ids]
    report['rejected_trials']=len(report['rejected_full_trial_evaluations'])
    report['FG_request_count']=sum(len(s.get('FG_requests',[])) for s in stages)
    report['FG_cache_hits']=sum(s.get('cache_hits',0) for s in stages)
    if selected is None:return None,None,report
    report.update(theta=selected['theta'].tolist(),unit=selected['u'].tolist(),gamma=selected['gamma'],selected_J=selected['J'],selected_R=selected['R'],
        selected_surrogate=selected['surrogate'],selected_evaluation=shared['incumbent']['evaluation'],
        theta_displacement=float(np.linalg.norm(selected['theta']-theta0)),unit_displacement=float(np.linalg.norm(selected['u']-u0)),
        final_gradient_J_unit=selected['g_J'].tolist(),final_gradient_R_unit=selected['g_R'].tolist(),
        final_gradient_J_norm=float(np.linalg.norm(selected['g_J'])),final_gradient_R_norm=float(np.linalg.norm(selected['g_R'])),
        final_projected_gradient_J_infinity=projected_norm(selected['u'],selected['g_J']),final_projected_gradient_R_infinity=projected_norm(selected['u'],selected['g_R']))
    return S.tensor(selected['theta']),selected['gamma'],report


def fit(fields,config):
    start=time.monotonic();torch.set_num_threads(1);budget=EvaluationBudget(start,config)
    mode=config.get('mode','scene');require(mode in S.MODES and config.get('seed',405)==405,'declared R5 scene mode/cold seed405')
    panel=list(config['panel']);require(panel and len(set(panel))==len(panel),'unique nonempty ordered panel')
    require(all(np.shape(f['y'])==(len(f['rows']),len(panel)) for f in fields),'native panel/count dimensions')
    try:
        budget.check(False);bank,_=H.rows(fields);budget.check(False)
        problem=S.prepare_training(bank,fields);budget.check(False)
        theta,gamma,report=optimize(problem,mode,config,budget=budget)
    except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        return None,dict(status='OPTIMIZATION_INCOMPLETE',version=VERSION,phase='PREPARATION',stop_reason=type(error).__name__+': '+str(error),
            seconds=time.monotonic()-start,complete_evaluations_attempted=budget.calls,scientific_evidence=False)
    if theta is None:return None,report
    try:
        budget.check(True);state=S._save_state(problem,fields,bank,theta,gamma,mode,panel);budget.check(True)
    except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        report.update(status='OPTIMIZATION_INCOMPLETE',stop_reason=type(error).__name__+': '+str(error),seconds=time.monotonic()-start)
        return None,report
    state['meta'].update(fit_version=VERSION,prediction_source_sha256=PREDICTION_SOURCE_SHA256,
        mathematical_helper_source_sha256=R3_SOURCE_SHA256,qualification_helper_source_sha256=R4_SOURCE_SHA256)
    for key in ('proposal_step','steps_per_temperature'):state['meta']['constants'].pop(key,None)
    state['meta']['fitting']=dict(optimizer='SciPy L-BFGS-B with audited NEW_X transactions',scipy_version=scipy.__version__,maxcor=16,maxls=12,
        ftol=0.,gtol=1e-12,maxfun='infinity; no independent full-evaluation cap',phase_accepted_maxima=[10,10,10,70],
        total_wall_seconds=budget.seconds,learning_wall_seconds=budget.seconds-30.,probe_reserve_seconds=30.,worker_watchdog_seconds=300,
        objective_probe='12 projected panel*2^-k exact gJ probes; relative J decline<=1e-4; rawR descriptive only',
        scientific_endpoint='unpenalized patient-grouped native raw-count MSE',status=report['status'],accepted_steps=report['accepted_steps'])
    report.update(seconds=time.monotonic()-start,state_source_field_rebuilds=1,maximum_saved_field_residual=state['meta']['maximum_final_field_residual'])
    if report['seconds']>=budget.seconds:
        report.update(status='OPTIMIZATION_INCOMPLETE',stop_reason='FINAL_PUBLICATION_AFTER_TOTAL_DEADLINE');return None,report
    return state,report


def predict(state,h,config):
    require(state['meta'].get('fit_version')==VERSION,'R5 fitted-state version')
    return S.predict(state,h,config)
