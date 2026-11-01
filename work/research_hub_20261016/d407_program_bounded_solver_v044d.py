"""Clean dynamic-parameter adapter of immutable verified scene R5 transactions.
No monkeypatches: caller supplies a complete objective and entry-origin clock.
"""
import time
import numpy as np
from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as R5


class Budget(R5.EvaluationBudget):
    def __init__(self,start,config,evaluator):
        super().__init__(start,config);self.evaluator=evaluator
    def check(self,qualification=False):
        if time.monotonic()>=(self.deadline if qualification else self.learning_deadline):
            raise R5.BudgetExpired('TOTAL_TIME' if qualification else 'LEARNING_TIME_RESERVED_FOR_PROBE')
    def run(self,problem,u,mode,stage,tau,active,role,qualification=False):
        self.check(qualification);self.calls+=1;index=self.calls
        try:
            answer=self.evaluator(u,self.deadline if qualification else self.learning_deadline)
            self.check(qualification)
        except Exception as error:
            self.failed+=1;self.receipts.append(dict(index=index,role=role,status='FAILED',reason=type(error).__name__+': '+str(error)));raise
        self.completed+=1;answer['evaluation']=index
        # Required only by the reused generic transaction record. This is NOT a
        # model/gamma parameter; the adapter removes it from public trajectories.
        answer['gamma']=0.
        self.receipts.append(dict(index=index,role=role,status='QUALIFIED',J=answer['J'],R=answer['R'],numerics=answer.get('numerics',{})))
        return answer


def solve(initial_u,evaluator,panel_count,start,config,budget=None):
    if budget is None:budget=Budget(start,config,evaluator)
    else:budget.evaluator=evaluator
    active=np.arange(len(initial_u));shared=dict(incumbent=None,accepted=0,steps=[],trajectory=[])
    problem=dict(target=np.empty((0,panel_count)));phase=None;complete=True;reason='ALL_PHASES_COMPLETE'
    try:
        initial=budget.run(problem,initial_u,'program','hard',None,active,'INITIAL')
        shared['incumbent']=R5.snapshot(initial)
        phase=R5.SolverPhase(problem,'program','hard',None,0,100,active,budget,initial,shared)
        phase.run()
    except (R5.BudgetExpired,R5.S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        complete=False;reason=type(error).__name__+': '+str(error)
    incumbent=shared['incumbent'];final=None;failure=None
    probe=dict(planned_trials=12,completed_trials=0,feasible_trials=0,all_trials_completed=False,training_update=False,threshold=1e-4,
        maximum_relative_selection_decrease=None,maximum_relative_raw_risk_decrease_descriptive=None,steps=[])
    if incumbent is not None:
        try:
            final=budget.run(problem,incumbent['u'],'program','hard',None,active,'INCUMBENT_REEVALUATION',True)
            for k in range(12):
                step=float(panel_count)*2.**(-k);u=np.clip(final['u']-step*final['g_J'],0,1)
                r=budget.run(problem,u,'program','hard',None,active,'OBJECTIVE_J_PROBE',True)
                probe['completed_trials']+=1;probe['feasible_trials']+=1
                probe['steps'].append(dict(k=k,step=step,u=u.tolist(),J=r['J'],R=r['R'],evaluation=r['evaluation'],
                    relative_decrease=(final['J']-r['J'])/max(1,abs(final['J'])),raw_relative_decrease_descriptive=(final['R']-r['R'])/max(1,abs(final['R']))))
            probe['all_trials_completed']=True
            probe['maximum_relative_selection_decrease']=max(0.,max(s['relative_decrease'] for s in probe['steps']))
            probe['maximum_relative_raw_risk_decrease_descriptive']=max(0.,max(s['raw_relative_decrease_descriptive'] for s in probe['steps']))
        except (R5.BudgetExpired,R5.S.FitIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            failure=type(error).__name__+': '+str(error)
    passed=complete and final is not None and probe['all_trials_completed'] and probe['maximum_relative_selection_decrease']<=1e-4
    if complete and not passed:reason='OBJECTIVE_J_PROBE_INCOMPLETE_OR_FAILED'
    stage=phase.report() if phase is not None else None
    trajectory=[{k:v for k,v in r.items() if k!='gamma'} for r in shared['trajectory']]
    selected=final if final is not None else incumbent
    accepted_ids={r['evaluation'] for r in shared['steps']}
    diagnostic_reason=reason+' '+str(failure)
    status='QUALIFIED' if passed else ('OPTIMIZATION_INCOMPLETE_TIME' if 'BudgetExpired' in diagnostic_reason else ('NUMERICAL_INCOMPLETE' if 'NumericalIncomplete' in diagnostic_reason else 'OPTIMIZATION_INCOMPLETE'))
    report=dict(status=status,stop_reason=reason,learning_complete=complete,
        accepted_steps=shared['accepted'],maximum_accepted_steps=100,stage=stage,step_receipts=shared['steps'],trajectory=trajectory,
        complete_evaluations_attempted=budget.calls,complete_evaluations_returned_qualified=budget.completed,complete_evaluations_failed=budget.failed,
        rejected_trials=sum(r['role']=='SCIPY_FG_TRIAL' and r['index'] not in accepted_ids for r in budget.receipts),evaluation_receipts=budget.receipts,
        probe=probe,probe_failure=failure,total_wall_seconds=budget.seconds,probe_reserve_seconds=30.,outer_worker_watchdog_seconds=300,
        solver='genuine SciPy L-BFGS-B maxcor16/maxls12/maxiter100/ftol0/gtol1e-12/maxfuninfinity; auditedNEW_X',
        gamma_model_parameter=False,scientific_evidence=False,seconds=time.monotonic()-start)
    if selected is not None:
        report.update(selected_J=selected['J'],selected_R=selected['R'],selected_evaluation=incumbent['evaluation'],unit=selected['u'].tolist(),
            final_gradient_J_unit=selected['g_J'].tolist(),final_gradient_R_unit=selected['g_R'].tolist(),
            final_projected_gradient_J_infinity=R5.projected_norm(selected['u'],selected['g_J']))
    return selected,report,budget
