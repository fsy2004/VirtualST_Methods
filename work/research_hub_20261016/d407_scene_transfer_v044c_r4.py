"""R4 objective-consistent qualification for the frozen whole scene learner.

Prediction and every model/learning operation reuse immutable R2/R3 helpers.
Only final directional qualification uses the same J as fitting/selection.
Scientific scoring remains unpenalized native raw-count MSE.
"""
import time
import numpy as np
import torch
from work.research_hub_20261016 import d407_scene_transfer_v044c_r3 as R3

S=R3.S
H=R3.H
E=R3.E
require=R3.require
VERSION='d407.scene_transfer.v044c_r4'
PREDICTION_SOURCE_SHA256=R3.PREDICTION_SOURCE_SHA256
R3_SOURCE_SHA256='029a4284bd4ac7312082350cb010460f7f839ab021c2e1a2124e90566c8bf0c0'
BudgetExpired=R3.BudgetExpired
coordinates=R3.coordinates
theta_from_unit=R3.theta_from_unit
hard_profile=R3.hard_profile
evaluate=R3.evaluate
projected_norm=R3.projected_norm
lbfgs_direction=R3.lbfgs_direction
boundary_filter=R3.boundary_filter


class EvaluationBudget(R3.EvaluationBudget):
    """Identical wall/call accounting, bound to this new module's evaluator."""
    def check(self,qualification=False):
        if time.monotonic()>=(self.deadline if qualification else self.learning_deadline):
            raise BudgetExpired('TOTAL_TIME' if qualification else 'LEARNING_TIME_RESERVED_FOR_PROBE')

    def run(self,problem,u,mode,stage,tau,active,role,qualification=False):
        self.check(qualification);self.calls+=1;index=self.calls
        try:
            result=evaluate(problem,u,mode,stage,tau,active)
            # A returned computation is never accepted after its wall deadline.
            wall_limit=self.deadline if qualification else self.learning_deadline
            if time.monotonic()>=wall_limit:raise BudgetExpired('OBJECTIVE_RETURNED_AFTER_DEADLINE')
        except Exception as error:
            self.failed+=1;self.receipts.append(dict(index=index,role=role,status='FAILED',reason=type(error).__name__+': '+str(error)))
            raise
        self.completed+=1;result['evaluation']=index
        self.receipts.append(dict(index=index,role=role,status='QUALIFIED',F=result['F'],R=result['R'],J=result['J'],
            gamma=result['gamma'],maximum_field_residual=result['diagnostics']['maximum_field_residual'],root=result['root']))
        return result


def optimize(problem,mode='scene',config=None,start_time=None,budget=None):
    """Cold theta; four limited-memory phases; rejected trials never commit."""
    config={} if config is None else config
    if budget is None:budget=EvaluationBudget(time.monotonic() if start_time is None else start_time,config)
    active,theta0,u0=coordinates(mode);u=u0.copy();incumbent=None;accepted=0;rejected=0
    stages=[];trajectory=[];steps=[];learning_complete=True;stop='ALL_PHASES_COMPLETE';curvature_rejected=0;fallbacks=0
    stage_plan=[('warm',problem['count_scale']*factor,10) for factor in (1.,.1,.01)]+[('hard',None,70)]
    for phase,(kind,tau,limit) in enumerate(stage_plan):
        stage_record=dict(phase=phase,kind=kind,tau=tau,accepted_steps=0,maximum_steps=limit,status='RUNNING',history_reset=True)
        stages.append(stage_record);pairs=[]
        if kind=='hard' and incumbent is not None:u=incumbent['u'].copy()
        try:
            current=budget.run(problem,u,mode,kind,tau,active,'PHASE_INITIAL')
            if incumbent is None or current['J']<incumbent['J']:incumbent=current
            while True:
                pg=projected_norm(current['u'],current['g'])
                trajectory.append(dict(phase=phase,evaluation=current['evaluation'],accepted_total=accepted,
                    accepted_phase=stage_record['accepted_steps'],F=current['F'],J=current['J'],R=current['R'],gamma=current['gamma'],
                    projected_gradient_infinity=pg,gradient_norm=float(np.linalg.norm(current['g'])),u=current['u'].tolist()))
                threshold=1e-12 if stage_record['accepted_steps']==0 else 1e-4
                if pg<=threshold:
                    stage_record.update(status='STATIONARY',projected_gradient_infinity=pg,stationarity_threshold=threshold);break
                if stage_record['accepted_steps']>=limit:
                    stage_record.update(status='ACCEPTED_CAP',projected_gradient_infinity=pg);break
                budget.check(False)
                direction=boundary_filter(current['u'],lbfgs_direction(current['g'],pairs))
                if float(current['g']@direction)>=-1e-12*np.linalg.norm(current['g'])*max(1.,np.linalg.norm(direction)):
                    direction=boundary_filter(current['u'],-current['g']);fallbacks+=1
                if not np.any(direction):raise S.FitIncomplete('ZERO_NONSTATIONARY_DIRECTION')
                chosen=None;step=1.
                for trial in range(12):
                    trial_u=np.clip(current['u']+step*direction,0.,1.)
                    delta=trial_u-current['u'];slope=float(current['g']@delta)
                    try:
                        candidate=budget.run(problem,trial_u,mode,kind,tau,active,'ARMIJO_TRIAL')
                    except BudgetExpired:raise
                    except (S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError):
                        rejected+=1;step*=.5;continue
                    bound=current['F']+1e-4*slope
                    if slope<0 and candidate['F']<current['F'] and candidate['F']<=bound:
                        # Deadline precedes atomic acceptance; no partial trial
                        # or work returned after the learning reserve can commit.
                        if time.monotonic()>=budget.learning_deadline:raise BudgetExpired('PRECOMMIT_LEARNING_DEADLINE')
                        chosen=candidate
                        steps.append(dict(phase=phase,evaluation=candidate['evaluation'],step=step,trials=trial+1,
                            old_F=current['F'],new_F=candidate['F'],armijo_bound=bound,slope=slope,
                            old_u=current['u'].tolist(),new_u=candidate['u'].tolist(),memory_pairs=len(pairs)))
                        break
                    rejected+=1;step*=.5
                if chosen is None:raise S.FitIncomplete('ARMIJO_12_TRIALS_INCOMPLETE')
                s=chosen['u']-current['u'];y=chosen['g']-current['g'];sy=float(s@y)
                if np.isfinite(sy) and sy>1e-10*np.linalg.norm(s)*np.linalg.norm(y):pairs=(pairs+[(s.copy(),y.copy())])[-10:]
                else:curvature_rejected+=1
                current=chosen;u=chosen['u'].copy();accepted+=1;stage_record['accepted_steps']+=1
                if chosen['J']<incumbent['J']:incumbent=chosen
        except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            stop=str(error);stage_record.update(status='OPTIMIZATION_INCOMPLETE',reason=stop)
            learning_complete=False;break
    probe=dict(planned_trials=12,completed_trials=0,feasible_trials=0,all_trials_completed=False,
               maximum_relative_selection_decrease=None,maximum_relative_raw_risk_decrease_descriptive=None,training_update=False,steps=[],threshold=1e-4)
    final=None;probe_failure=None
    if incumbent is not None:
        try:
            final=budget.run(problem,incumbent['u'],mode,'hard',None,active,'INCUMBENT_REEVALUATION',True)
            for k in range(12):
                step=float(problem['target'].shape[1])*2.**(-k)
                proposal=np.clip(final['u']-step*final['g_J'],0.,1.)
                probe_result=budget.run(problem,proposal,mode,'hard',None,active,'OBJECTIVE_J_PROBE',True)
                decline=(final['J']-probe_result['J'])/max(1.,abs(final['J']))
                raw_decline=(final['R']-probe_result['R'])/max(1.,abs(final['R']))
                probe['completed_trials']+=1;probe['feasible_trials']+=1
                probe['steps'].append(dict(k=k,step=step,J=probe_result['J'],R=probe_result['R'],relative_decrease=decline,raw_relative_decrease_descriptive=raw_decline,u=proposal.tolist(),evaluation=probe_result['evaluation']))
            probe['all_trials_completed']=True
            probe['maximum_relative_selection_decrease']=max(0.,max(r['relative_decrease'] for r in probe['steps']))
            probe['maximum_relative_raw_risk_decrease_descriptive']=max(0.,max(r['raw_relative_decrease_descriptive'] for r in probe['steps']))
        except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            probe_failure=type(error).__name__+': '+str(error)
    qualified=learning_complete and final is not None and probe['all_trials_completed'] and probe['maximum_relative_selection_decrease']<=1e-4
    if not qualified and learning_complete:stop='OBJECTIVE_J_PROBE_INCOMPLETE_OR_FAILED'
    selected=final if final is not None else incumbent
    report=dict(status='QUALIFIED' if qualified else 'OPTIMIZATION_INCOMPLETE',stop_reason=stop,version=VERSION,
        accepted_steps=accepted,rejected_trials=rejected,maximum_accepted_steps=100,stages=stages,learning_complete=learning_complete,
        complete_evaluations_attempted=budget.calls,complete_evaluations_returned_qualified=budget.completed,
        complete_evaluations_failed=budget.failed,complete_evaluations_finite_upper_bound=1217,
        total_wall_seconds=budget.seconds,probe_reserve_seconds=30.,learning_wall_seconds=budget.seconds-30.,
        seconds=time.monotonic()-budget.start,outer_worker_watchdog_seconds=300,probe=probe,probe_failure=probe_failure,
        maximum_field_residual=max((r.get('maximum_field_residual',0.) for r in budget.receipts),default=0.),
        maximum_gamma_root_residual=max((r['root']['residual'] for r in budget.receipts if r.get('root') is not None),default=0.),
        active_parameters=active.tolist(),inactive_parameters=[i for i in range(16) if i not in set(active)],
        curvature_memory=10,curvature_pairs_rejected=curvature_rejected,nondescent_fallbacks=fallbacks,
        initial_theta=theta0.tolist(),initial_unit=u0.tolist(),trajectory=trajectory,step_receipts=steps,evaluation_receipts=budget.receipts,
        scientific_evidence=False,qualification='finite Armijo/PG phase completion plus12 directional regularized-J probes; not global optimality')
    if selected is None:return None,None,report
    report.update(gamma=selected['gamma'],selected_evaluation=incumbent['evaluation'],selected_J=selected['J'],selected_R=selected['R'],
        selected_surrogate=selected['surrogate'],theta=selected['theta'].tolist(),unit=selected['u'].tolist(),
        theta_displacement=float(np.linalg.norm(selected['theta']-theta0)),unit_displacement=float(np.linalg.norm(selected['u']-u0)),
        final_projected_gradient_J_infinity=projected_norm(selected['u'],selected['g_J']),
        final_projected_gradient_R_infinity=projected_norm(selected['u'],selected['g_R']),
        final_gradient_J_norm=float(np.linalg.norm(selected['g_J'])),final_gradient_R_norm=float(np.linalg.norm(selected['g_R'])),
        final_gradient_R_unit=selected['g_R'].tolist(),final_gradient_J_unit=selected['g_J'].tolist())
    return S.tensor(selected['theta']),selected['gamma'],report


def fit(fields,config):
    """Entry wall clock includes immutable-H loading, scaler/cache and saving."""
    start=time.monotonic();torch.set_num_threads(1);budget=EvaluationBudget(start,config)
    mode=config.get('mode','scene');require(mode in S.MODES,'declared R4 scene mode')
    require(config.get('seed',405)==405,'cold fixed source projection seed405')
    panel=list(config['panel']);require(len(panel)>0 and len(set(panel))==len(panel),'unique ordered native panel')
    require(all(np.shape(f['y'])==(len(f['rows']),len(panel)) for f in fields),'count/panel shape')
    try:
        budget.check(False);bank,_=H.rows(fields);budget.check(False)
        problem=S.prepare_training(bank,fields);budget.check(False)
        theta,gamma,report=optimize(problem,mode,config,budget=budget)
    except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        return None,dict(status='OPTIMIZATION_INCOMPLETE',version=VERSION,stop_reason=type(error).__name__+': '+str(error),
            phase='PREPARATION',seconds=time.monotonic()-start,complete_evaluations_attempted=budget.calls,scientific_evidence=False)
    if theta is None:return None,report
    try:
        if time.monotonic()>=budget.deadline:raise BudgetExpired('PRE_SAVE_TOTAL_DEADLINE')
        state=S._save_state(problem,fields,bank,theta,gamma,mode,panel)
        if time.monotonic()>=budget.deadline:raise BudgetExpired('STATE_RETURNED_AFTER_TOTAL_DEADLINE')
    except (BudgetExpired,S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        report.update(status='OPTIMIZATION_INCOMPLETE',stop_reason=type(error).__name__+': '+str(error),seconds=time.monotonic()-start)
        return None,report
    # Mutate only NEW returned metadata, never the immutable source or its globals.
    state['meta']['fit_version']=VERSION;state['meta']['prediction_source_sha256']=PREDICTION_SOURCE_SHA256
    state['meta']['mathematical_helper_source_sha256']=R3_SOURCE_SHA256
    state['meta']['constants'].pop('proposal_step',None);state['meta']['constants'].pop('steps_per_temperature',None)
    state['meta']['fitting']=dict(optimizer='unit-box L-BFGS memory10, Armijo12, exact hard composite gamma chain',
        warm_accepted_maxima=[10,10,10],hard_accepted_maximum=70,total_wall_seconds=budget.seconds,probe_reserve_seconds=30.,
        worker_watchdog_seconds=300,complete_evaluations_finite_upper_bound=1217,objective_probe='clip(u-len(panel)*2^-k*g_J,0,1), k0..11; no normalization; relative J decline<=1e-4',
        scientific_endpoint='unpenalized patient-grouped native raw-count MSE; no lambda penalty enters scoring',
        status=report['status'],accepted_steps=report['accepted_steps'])
    report.update(seconds=time.monotonic()-start,state_source_field_rebuilds=1,
        maximum_saved_field_residual=state['meta']['maximum_final_field_residual'],scientific_evidence=False)
    if report['seconds']>=budget.seconds:
        report.update(status='OPTIMIZATION_INCOMPLETE',stop_reason='FINAL_PUBLICATION_AFTER_TOTAL_DEADLINE')
        return None,report
    state['meta']['fitting']['status']=report['status']
    return state,report


def predict(state,h,config):
    require(state['meta'].get('fit_version')==VERSION,'R4 fitted-state version')
    return S.predict(state,h,config)
