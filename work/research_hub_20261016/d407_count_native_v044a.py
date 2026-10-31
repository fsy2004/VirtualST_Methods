"""V044 numerical warm initialization of the frozen V043g count objective.
Poisson quasi-likelihood is a working mean objective; no sampling-law claim.
"""
import time
from pathlib import Path
import numpy as np
from work.research_hub_20261016 import d407_patient_operator_v043f as F
E=F.E;H=E.H;require=E.require;initialize=E.initialize;scaler=E.scaler;lbfgs_direction=E.lbfgs_direction

class HeadIncomplete(RuntimeError):pass

class HeadWarmCache:
    """Ephemeral, source-indexed beta guesses; never prediction or theta state.

    A successful objective atomically replaces all branches. Optimizer trials
    fork the accepted cache; only a full accepted gradient may commit that fork.
    Strong references bind an instance to one optimization context, prohibiting
    reuse by a different fit, objective mode, source ordering or norm collection.
    """
    def __init__(self):
        self._scope=None;self._betas={};self._revision=0
        self._parent=None;self._parent_revision=None

    def _bind(self,bank,theta0,fields,norms,mode):
        scope=(bank,theta0,fields,norms,mode)
        if self._scope is not None:
            require(all(a is b for a,b in zip(self._scope[:4],scope[:4])) and self._scope[4]==mode,'warm cache is local to one optimize/source context')
        return scope

    def fork(self):
        child=HeadWarmCache();child._scope=self._scope
        child._betas={k:v.copy() for k,v in self._betas.items()}
        child._parent=self;child._parent_revision=self._revision
        return child

    def commit_from(self,child):
        require(child._parent is self and child._parent_revision==self._revision,'cache transaction parent/revision')
        require(child._revision>0 and child._scope is not None,'complete successful objective transaction')
        if self._scope is not None:
            require(all(a is b for a,b in zip(self._scope[:4],child._scope[:4])) and self._scope[4]==child._scope[4],'cache transaction source context')
        self._betas={k:v.copy() for k,v in child._betas.items()}
        self._scope=child._scope;self._revision+=1
        child._parent=None

    def _publish(self,scope,heads):
        # Construct every copy before mutation: exceptions never publish a prefix.
        betas={s:head[0]['beta'].copy() for s,head in enumerate(heads)}
        self._betas=betas;self._scope=scope;self._revision+=1


def softplus(eta):return np.logaddexp(0.,eta)

def count_stats(eta,y,native_scale=1.):
    """Dimensionless t/sp link is distinct from calibrated raw-count mu=a*t."""
    eta=np.asarray(eta,float);y=np.asarray(y,float);a=np.asarray(native_scale,float)
    require(np.isfinite(a).all() and (a>0).all(),'positive fitting-only native scale')
    t=softplus(eta);s=-np.expm1(-t);decay=np.exp(-t);r=np.empty_like(t);d=np.empty_like(t);small=t<1e-3;m=t[small]
    r[small]=1-m/2+m*m/6-m**3/24+m**4/120
    d[small]=m/2-m*m/3+m**3/8-m**4/30
    np.divide(s,t,out=r,where=~small);d[~small]=r[~small]-decay[~small]
    logt=np.empty_like(t);tail=eta < -20;ex=np.exp(eta[tail]);logt[tail]=eta[tail]+np.log1p(-ex/2+ex*ex/3-ex**3/4)
    logt[~tail]=np.log(t[~tail]);u=a*s-y*r;h=a*s*decay+y*r*d
    mu=a*t;logmu=np.log(a)+logt
    require(np.isfinite(mu).all() and np.isfinite(logmu).all() and np.isfinite(u).all() and np.isfinite(h).all() and (h>=0).all(),'finite stable observed count curvature')
    return mu,logmu,s,u,h


def count_loss_increment(eta,de,y,native_scale=1.):
    """Stable original per-entry count loss increment; no changed objective."""
    eta=np.asarray(eta,float);de=np.asarray(de,float);y=np.asarray(y,float)
    mu=np.logaddexp(0.,eta);sig=-np.expm1(-mu)
    change=np.empty_like(mu);logchange=np.empty_like(mu);near=np.abs(de)<=.5
    increment=np.expm1(de[near]);a=sig[near]*increment;change[near]=np.log1p(a)
    factor=np.empty_like(a);tiny=np.abs(a)<1e-5;v=a[tiny]
    factor[tiny]=1-v/2+v*v/3-v**3/4+v**4/5
    factor[~tiny]=np.log1p(a[~tiny])/a[~tiny]
    ratio=np.empty_like(mu);smallmu=mu<1e-3;m=mu[smallmu]
    ratio[smallmu]=1-m/2+m*m/6-m**3/24+m**4/120
    np.divide(sig,mu,out=ratio,where=~smallmu)
    logchange[near]=np.log1p(ratio[near]*increment*factor)
    if (~near).any():
        newmu,newlog,_,_,_=count_stats(eta[~near]+de[~near],np.zeros(np.count_nonzero(~near)))
        _,oldlog,_,_,_=count_stats(eta[~near],np.zeros(np.count_nonzero(~near)))
        change[~near]=newmu-mu[~near];logchange[~near]=newlog-oldlog
    return native_scale*change-y*logchange


def count_head(phi,y,w,config,initial_beta=None):
    X=np.column_stack((phi/np.sqrt(32),np.ones(len(phi))));genes=y.shape[1];lam=.1/genes;total=w.sum(0);baseline=np.zeros(genes);np.divide((w*y).sum(0),total,out=baseline,where=total>0);native_baseline_scale=np.maximum(baseline,1e-5)/np.log(2.);beta=np.zeros((33,genes));tol=config.get('head_tolerance',1e-10);prediction_tol=1e-5
    require(0<tol<=1e-10,'prospective strict head tolerance')
    initialization='COLD_ZERO' if initial_beta is None else 'WARM_SOURCE_BETA'
    if initial_beta is not None:
        require(np.shape(initial_beta)==beta.shape and np.isfinite(initial_beta).all(),'finite same-source warm beta shape')
        beta=np.asarray(initial_beta,float).copy()
    ledger=[];last=None
    def evaluate(b):
        mu,logmu,s,u,h=count_stats(X@b,y,native_baseline_scale);value=(w*(mu-y*logmu)).sum(0)+lam/2*(b*b).sum(0);gradient=X.T@(w*u)+lam*b;A=np.einsum('ig,ij,ik->gjk',w*h,X,X)+lam*np.eye(33)[None]
        score=np.linalg.norm(gradient,axis=0);normal=score/np.maximum(1.,np.linalg.norm(X.T@(w*u),axis=0)+lam*np.linalg.norm(b,axis=0));return value,gradient,A,score,normal,mu,s,u,h
    def loss_difference(candidate,current):
        delta=candidate-current
        return (w*count_loss_increment(X@current,X@delta,y,native_baseline_scale)).sum(0)+lam*(current*delta).sum(0)+lam/2*(delta*delta).sum(0)
    for iteration in range(101):
        value,g,A,score,normal,mu,s,u,h=evaluate(beta);bound=native_baseline_scale*np.sqrt(2)*score/lam;good=(normal<=tol)&(bound<=prediction_tol);last=(value,g,A,score,normal,mu,s,u,h)
        ledger.append(dict(iteration=iteration,unqualified_genes=int((~good).sum()),maximum_normalized_score=float(normal.max()),maximum_native_mean_error_bound=float(bound.max())))
        if good.all():break
        if iteration==100:raise HeadIncomplete('100 Newton updates exhausted: '+str(ledger[-1]))
        direction=np.linalg.solve(A,-g.T[...,None])[...,0].T;direction[:,good]=0.;slope=(g*direction).sum(0);step=np.ones(genes);accepted=good.copy();proposal=beta.copy()
        residual=np.einsum('gjk,kg->jg',A,direction)+g;linear=np.linalg.norm(residual[:,~good],axis=0)/np.maximum(1.,np.linalg.norm(g[:,~good],axis=0))
        if linear.size and linear.max()>1e-10:raise HeadIncomplete('Newton linear residual')
        for trial in range(30):
            pending=~accepted
            if not pending.any():break
            candidate=beta+direction*step;candidate[:,accepted]=proposal[:,accepted];change=loss_difference(candidate,beta)
            actual_slope=(g*(candidate-beta)).sum(0)
            passed=pending&np.isfinite(change)&(actual_slope<0)&(change<=1e-4*actual_slope);proposal[:,passed]=candidate[:,passed];accepted|=passed;step[~accepted]*=.5
        if not accepted.all():raise HeadIncomplete('30 original-count-objective Armijo trials exhausted')
        beta=proposal
    value,g,A,score,normal,mu,s,u,h=last
    return dict(X=X,beta=beta,native_baseline_scale=native_baseline_scale,A=A,u=u,h=h,lambda_value=lam,report=dict(status='QUALIFIED',initialization=initialization,newton_updates=iteration,maximum_normalized_head_residual=float(normal.max()),maximum_native_mean_error_bound=float((native_baseline_scale*np.sqrt(2)*score/lam).max()),head_objective=float(value.sum()),maximum_gap_bound=float((score*score/(2*lam)).max()),unavailable_genes=int((total==0).sum()),ledger=ledger))

def objective(bank,theta,theta0,fields,norms,mode,need_gradient=True,head_config=None,head_cache=None):
    config={} if head_config is None else head_config;P=len(fields);heads=[];maps={};indices=[f['rows'] for f in fields]
    scope=None if head_cache is None else head_cache._bind(bank,theta0,fields,norms,mode)
    for s in range(P):
        maps[s,s]=E.features(bank,indices[s],theta,norms[s]);y,w=E.native([fields[s]]);heads.append((count_head(maps[s,s],y,w,config,None if head_cache is None else head_cache._betas.get(s)),y,w))
    for s in range(P):
        for t in range(P):
            if s!=t:maps[s,t]=E.features(bank,indices[t],theta,norms[s])
    adj={k:np.zeros_like(v) for k,v in maps.items()};loss=0.;adjoint_residuals=[]
    for t in range(P):
        branches=[s for s in range(P) if s!=t] if mode=='transfer' else list(range(P));raws={};designs={};means={};sigmoid={}
        for s in branches:
            head=heads[s][0];Q=np.column_stack((maps[s,t]/np.sqrt(32),np.ones(len(indices[t]))));designs[s]=Q;raws[s]=Q@head['beta'];dimensionless=softplus(raws[s]);means[s]=head['native_baseline_scale']*dimensionless;sigmoid[s]=head['native_baseline_scale']*(-np.expm1(-dimensionless))
        ensemble=sum(means[s] for s in branches)/len(branches);y,wout=E.native([fields[t]]);error=ensemble-y;loss+=float((wout*error*error).sum())/P
        for s in branches:
            if not need_gradient:continue
            head,sy,sw=heads[s];X=head['X'];beta=head['beta'];Q=designs[s];e=2*wout*error*sigmoid[s]/(P*len(branches));rhs=Q.T@e
            v=np.linalg.solve(head['A'],rhs.T[...,None])[...,0].T;residual=np.einsum('gjk,kg->jg',head['A'],v)-rhs;normalized=np.linalg.norm(residual,axis=0)/np.maximum(1.,np.linalg.norm(rhs,axis=0));adjoint_residuals.append(float(normalized.max()))
            if normalized.max()>1e-10:raise HeadIncomplete('observed-Hessian adjoint residual')
            dQ=e@beta.T;dX=-(sw*head['u'])@v.T-(sw*head['h']*(X@v))@beta.T
            adj[s,t]+=dQ[:,:32]/np.sqrt(32);adj[s,s]+=dX[:,:32]/np.sqrt(32)
    displacement=theta-theta0;loss+=.005*float(displacement@displacement);gradient=None
    if need_gradient:
        gradient=.01*displacement
        for (s,t),a in adj.items():
            if np.any(a):gradient+=E.backward(bank,indices[t],theta,norms[s],a)
    require(np.isfinite(loss) and (gradient is None or np.isfinite(gradient).all()),'finite complete count objective')
    if head_cache is not None:head_cache._publish(scope,heads)
    return loss,gradient,dict(head_initializations=[x[0]['report']['initialization'] for x in heads],head_newton_updates=[x[0]['report']['newton_updates'] for x in heads],head_residual=max(x[0]['report']['maximum_normalized_head_residual'] for x in heads),adjoint_residual=max(adjoint_residuals,default=0.),lambda_value=heads[0][0]['lambda_value'],maximum_native_mean_error_bound=max(x[0]['report']['maximum_native_mean_error_bound'] for x in heads),maximum_head_newton_updates=max(x[0]['report']['newton_updates'] for x in heads),clipped_fraction=0.)

def compile_bank(bank,fields,theta,config):
    norms=[];betas=[];native_scales=[];reports=[]
    for f in fields:
        norm=E.scaler(bank,[f]);phi=E.features(bank,f['rows'],theta,norm);y,w=E.native([f]);head=count_head(phi,y,w,config);norms.append(norm);betas.append(head['beta']);native_scales.append(head['native_baseline_scale']);reports.append(head['report'])
    return dict(arrays=dict(theta=theta,means=np.stack([v[0] for v in norms]),scales=np.stack([v[1] for v in norms]),betas=np.stack(betas),native_baseline_scales=np.stack(native_scales)),meta=dict(schema='d407.count_native.relative_baseline.v043g',mode=config['mode'],bank=str(bank.path),bank_sha256=H.sha(bank.path),source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],panel=config['panel'],lambda_value=.1/len(config['panel']),config=config,head_reports=reports,link='native_baseline_scale_times_softplus_relative_response',stability='mu_series1e-3_logsoftplus_tail_minus20_observed_hessian')),reports

def reference_state(fields,config):
    from work.research_hub_20261016 import d407_minimum_runner_v043b as R
    p=config['parent'];card=R.read_json(R.pin(p['card']));meta=R.read_json(R.pin(p['state_meta']));r=R.read_json(R.pin(p['fit_result']));arrays=R.load_npz(R.pin(p['state_arrays']));expected='9720b4881f4028ff2c4af6784951a5f12fc963f591359c8b6e15d9afa02cab13'
    require(p['source_sha256']==expected==H.sha(Path(F.__file__)),'frozen linearF source');require(any(x['path']=='work/research_hub_20261016/d407_patient_operator_v043f.py' and x['sha256']==expected for x in card['source_pins']),'parent registered source')
    require(card['status']=='ROOT_FROZEN_PATIENT_OPERATOR_V043F' and card['panel']==config['panel'] and card['seed']==405 and card['roi']==36,'reference prospective card/panel');fold=p['outer_case'];require(card['folds'][fold]['train']==[f['case'] for f in fields] and meta['source_cases']==[f['case'] for f in fields] and meta['source_ids']==[list(f['ids']) for f in fields],'reference patient/ID ancestry')
    arm=next(a for a in card['arms'] if a['id']==p['arm_id']);require(arm['config']['mode']==meta['mode']=='generic' and meta['schema']=='d407.patient_operator.v043f','exact strongest linearG operator')
    require(meta['panel']==config['panel'] and meta['lambda_value']==.1/len(config['panel']) and all(f['bank']==meta['bank'] for f in fields) and H.sha(meta['bank'])==meta['bank_sha256'],'reference H/panel/units')
    require(r['status']=='QUALIFIED_RETURNED_MODEL' and r['report']['status']=='QUALIFIED' and r['report']['probe']['all_trials_completed'] is True,'qualified terminal reference')
    require(r['arrays']['sha256']==p['state_arrays']['sha256'] and r['meta_sha256']==p['state_meta']['sha256'],'registered reference seals')
    base=(R.ROOT/card['output']/fold/(p['arm_id']+'_fit')).resolve();require(all(R.pin(p[k]).parent==base for k in ('state_arrays','state_meta','fit_result')),'exact terminal reference paths')
    for k,v in arm['config'].items():require(meta['config'].get(k)==v,'reference config identity '+k)
    return dict(arrays=arrays,meta=meta),dict(status='QUALIFIED',reuse='EXACT_FROZEN_LINEAR_GBANK',parent=p,final_head_residual=r['report']['final_head_residual'],parent_qualification=r['report'])

def fit(fields,config):
    require(len(fields)==2 and config['mode'] in ('transfer','generic','frozen','reference','mean'),'new count-native modes');require(len(config['panel'])==fields[0]['y'].shape[1],'ordered panel')
    if config['mode']=='mean':return F.fit_mean(fields,config)
    if config['mode']=='reference':return reference_state(fields,config)
    bank,_=H.rows(fields)
    if config['mode']=='frozen':theta=initialize(bank.data['tokens'].shape[-1]);report=dict(status='QUALIFIED',accepted_steps=0,theta_displacement=0.,operator='FROZEN_ADAPTER_COUNT_HEAD')
    else:theta,_,report=optimize(bank,fields,config)
    state,heads=compile_bank(bank,fields,theta,config);report.update(final_head_residual=max(h['maximum_normalized_head_residual'] for h in heads),maximum_native_mean_error_bound=max(h['maximum_native_mean_error_bound'] for h in heads),head_reports=heads,scientific_evidence=False);return state,report

def branch_predictions(state,h):
    meta=state['meta'];a=state['arrays'];require(not {'y','mask'}&set(h) and h['case'] not in meta['source_cases'],'H-only independent count query');require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'saved fullH identity');bank,ix=H.rows([h]);out=[]
    for s in range(len(meta['source_cases'])):
        phi=E.features(bank,ix,a['theta'],(a['means'][s],a['scales'][s]));eta=np.column_stack((phi/np.sqrt(32),np.ones(len(phi))))@a['betas'][s];mu=a['native_baseline_scales'][s]*softplus(eta);require(np.isfinite(mu).all(),'finite native positive link');out.append(mu)
    return np.stack(out)

def predict(state,h,config):
    if state['meta']['schema']!='d407.count_native.relative_baseline.v043g':return F.predict(state,h,config)
    return branch_predictions(state,h).mean(0)


# Exact frozen F finite optimizer; new observed-count-head objective closure.
def optimize(bank,fields,config):
    dim=bank.data['tokens'].shape[-1];theta0=initialize(dim);theta=theta0.copy();radius=2*np.linalg.norm(theta0)+1
    norms=[scaler(bank,[fields[0]]),scaler(bank,[fields[1]]),None]
    mode=config['mode'];start=time.monotonic();deadline=start+config.get('solver_seconds',90);trajectory=[];accepted=0;stop='MAX_ACCEPTED_STEPS';previous=None;step=float(config.get('initial_step',len(config['panel'])));maxsteps=min(100,config.get('max_steps',100));probe_reserve=config.get('probe_reserve_seconds',min(10.,config.get('solver_seconds',90)*.2));tol=config.get('gradient_tolerance',1e-4)
    def project(v):return v*min(1.,radius/max(np.linalg.norm(v),1e-30))
    history_limit=config.get('lbfgs_memory',maxsteps)
    require(type(history_limit) is int and 0<=history_limit<=maxsteps and (maxsteps==0 or history_limit>=1),'positive curvature memory bounded by accepted-step cap')
    cache=HeadWarmCache() if config.get('warm_head_cache',True) else None
    cache_work=dict(enabled=cache is not None,objective_evaluations=0,cold_head_solves=0,warm_head_solves=0,total_head_newton_updates=0)
    def evaluate(v,need_gradient=True,trial_cache=None):
        value,gradient,diagnostics=objective(bank,v,theta0,fields,norms,mode,need_gradient,config,trial_cache)
        cache_work['objective_evaluations']+=1
        cache_work['cold_head_solves']+=diagnostics['head_initializations'].count('COLD_ZERO')
        cache_work['warm_head_solves']+=diagnostics['head_initializations'].count('WARM_SOURCE_BETA')
        cache_work['total_head_newton_updates']+=sum(diagnostics['head_newton_updates'])
        return value,gradient,diagnostics
    loss,g,diag=evaluate(theta,trial_cache=cache);initial_objective=loss;rejected=0;pairs=[];curvature_rejected=0;fallbacks=0;steps=[]
    for it in range(maxsteps+1):
        pg=theta-project(theta-g);gn=float(np.linalg.norm(pg));trajectory.append(dict(accepted=accepted,objective=loss,projected_gradient=gn,gradient_norm=float(np.linalg.norm(g)),theta_displacement=float(np.linalg.norm(theta-theta0)),step=step,**diag))
        if gn<=1e-12 or (accepted>0 and gn<=tol):stop='PROJECTED_GRADIENT_TOLERANCE';break
        if accepted>=maxsteps:break
        if time.monotonic()>=deadline-probe_reserve:stop='TIME_BUDGET_RESERVED_FOR_PROBE';break
        rule=config.get('step_rule','bb')
        if rule=='lbfgs':
            if previous is not None:
                s=theta-previous[0];y=g-previous[1];sy=float(s@y)
                if np.isfinite(sy) and sy>1e-10*np.linalg.norm(s)*np.linalg.norm(y):
                    pairs.append((s.copy(),y.copy()));pairs=pairs[-history_limit:]
                else:curvature_rejected+=1
            direction=lbfgs_direction(g,pairs,len(config['panel']));step=1.;method='LBFGS'
            delta=project(theta+direction)-theta
            if not np.isfinite(direction).all() or float(g@delta)>=0:
                direction=-g;step=float(len(config['panel']));fallbacks+=1;method='PROJECTED_GRADIENT_FALLBACK'
        else:
            if previous is not None and rule=='bb':
                s=theta-previous[0];y=g-previous[1];curvature=float(s@y)
                step=float(np.clip((s@s)/curvature,1e-6,1e4)) if curvature>0 else float(len(config['panel']))
            direction=-g;method='PROJECTED_GRADIENT'
        chosen=None
        for trial in range(12):
            if time.monotonic()>=deadline:stop='TIME_BUDGET';break
            proposal=project(theta+step*direction);delta=proposal-theta;slope=float(g@delta)
            trial_cache=None if cache is None else cache.fork()
            value,_,trial_diag=evaluate(proposal,False,trial_cache)
            bound=loss+1e-4*slope if rule=='lbfgs' else loss-1e-4*float(delta@delta)/step
            if slope<0 and np.isfinite(value) and value<=bound:
                chosen=proposal;steps.append(dict(method=method,step=step,trials=trial+1,old_objective=loss,new_objective=value,head_initializations=trial_diag['head_initializations'],head_newton_updates=trial_diag['head_newton_updates'],directional_slope=slope,armijo_bound=bound,memory_pairs=len(pairs)));break
            rejected+=1;step*=.5
        if chosen is None:
            if stop!='TIME_BUDGET':stop='ARMIJO_INCOMPLETE'
            break
        new_loss,new_g,new_diag=evaluate(chosen,True,trial_cache)
        if cache is not None:cache.commit_from(trial_cache)
        previous=(theta.copy(),g.copy());theta=chosen;accepted+=1;loss,g,diag=new_loss,new_g,new_diag
    pg=theta-project(theta-g)
    probe_step=float(len(config['panel']));feasible=0;completed=0;planned=12;decreases=[]
    for trial in range(planned):
        if time.monotonic()>=deadline:break
        candidate=project(theta-probe_step*g)
        probe_cache=None if cache is None else cache.fork()
        probe_value,_,_=evaluate(candidate,False,probe_cache)
        completed+=1
        if np.isfinite(probe_value):feasible+=1;decreases.append(max(0.,loss-probe_value))
        probe_step*=.5
    descent=max(decreases)/max(1.,initial_objective) if decreases else None
    all_trials_completed=completed==planned and feasible==planned
    zero_step_stationary=float(np.linalg.norm(pg))<=1e-12
    qualified=all_trials_completed and descent is not None and descent<=1e-4 and (accepted>0 or zero_step_stationary)
    return theta,norms[2],dict(status='QUALIFIED' if qualified else 'OPTIMIZATION_INCOMPLETE',stop_reason=stop,head_cache_work=cache_work,zero_step_constrained_stationary=zero_step_stationary,accepted_steps=accepted,rejected_trials=rejected,step_rule=config.get('step_rule','bb'),step_receipts=steps,curvature_pairs_retained=len(pairs),curvature_history_capacity=history_limit,curvature_pairs_rejected=curvature_rejected,nondescent_fallbacks=fallbacks,trajectory=trajectory,initial_objective=initial_objective,final_objective=loss,projected_gradient=float(np.linalg.norm(pg)),gradient_norm=float(np.linalg.norm(g)),theta_displacement=float(np.linalg.norm(theta-theta0)),theta0_norm=float(np.linalg.norm(theta0)),parameter_radius=float(radius),probe=dict(feasible_trials=feasible,completed_trials=completed,planned_trials=planned,all_trials_completed=all_trials_completed,maximum_raw_risk_scaled_decrease=descent,training_update=False),seconds=time.monotonic()-start,**diag)

