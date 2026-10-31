"""Source-specific complete patient operators with differentiated ensemble ERM.
Frozen E numerical primitives are reused; no IO or fitting on import.
"""
import time
from pathlib import Path
import numpy as np
from work.research_hub_20261016 import d407_joint_native_v043e as E
H=E.H;require=E.require;initialize=E.initialize;scaler=E.scaler;lbfgs_direction=E.lbfgs_direction

def objective(bank,theta,theta0,fields,norms,mode,need_gradient=True):
    P=len(fields);heads=[];maps={};indices=[f['rows'] for f in fields]
    for s in range(P):
        maps[s,s]=E.features(bank,indices[s],theta,norms[s]);y,w=E.native([fields[s]]);heads.append((E.ridge(maps[s,s],y,w),y,w))
    for s in range(P):
        for t in range(P):
            if s!=t:maps[s,t]=E.features(bank,indices[t],theta,norms[s])
    adj={k:np.zeros_like(v) for k,v in maps.items()};loss=0.;clipped=[]
    for t in range(P):
        branches=[s for s in range(P) if s!=t] if mode=='transfer' else list(range(P))
        require(branches,'nonempty LOO bank');raws={};designs={}
        for s in branches:
            head= heads[s][0];Q=np.column_stack((maps[s,t]/np.sqrt(32),np.ones(len(indices[t]))));designs[s]=Q;raws[s]=head['baseline']+Q@head['beta']
        ensemble=sum(np.maximum(raws[s],0.) for s in branches)/len(branches);y,wout=E.native([fields[t]]);error=ensemble-y;loss+=float((wout*error*error).sum())/P
        for s in branches:
            raw=raws[s];clipped.append(float((raw<=0).mean()))
            if not need_gradient:continue
            head,sy,sw=heads[s];X=head['X'];beta=head['beta'];Q=designs[s];e=2*wout*error*(raw>0)/(P*len(branches))
            v=np.linalg.solve(head['A'],(Q.T@e).T[...,None])[...,0].T
            dQ=e@beta.T;dX=(sw*(sy-head['baseline']-X@beta))@v.T-(sw*(X@v))@beta.T
            adj[s,t]+=dQ[:,:32]/np.sqrt(32);adj[s,s]+=dX[:,:32]/np.sqrt(32)
    displacement=theta-theta0;loss+=.005*float(displacement@displacement)
    gradient=None
    if need_gradient:
        gradient=.01*displacement
        for (s,t),a in adj.items():
            if np.any(a):gradient+=E.backward(bank,indices[t],theta,norms[s],a)
    return loss,gradient,dict(head_residual=max(h[0]['head_residual'] for h in heads),clipped_fraction=float(np.mean(clipped)),lambda_value=heads[0][0]['lambda_value'],source_heads=P,feature_maps=P*P)

def parent_state(fields,config):
    """Only exact registered qualified terminal theta; no checkpoint selection."""
    from work.research_hub_20261016 import d407_minimum_runner_v043b as R
    p=config['parent'];card=R.read_json(R.pin(p['card']));meta=R.read_json(R.pin(p['state_meta']));result=R.read_json(R.pin(p['fit_result']));arrays=R.load_npz(R.pin(p['state_arrays']))
    expected_source='faad94864dc46ec2d3bc66f451a0231c34a645f859aa482f87e06cddbc0099f2'
    require(p['source_sha256']==expected_source==H.sha(Path(E.__file__)),'frozen E source identity')
    require(any(r['path']=='work/research_hub_20261016/d407_joint_native_v043e.py' and r['sha256']==expected_source for r in card['source_pins']),'parent registered source')
    require(card['status']=='ROOT_FROZEN_JOINT_NATIVE_V043E' and card['seed']==405 and card['roi']==36 and card['panel']==config['panel'],'parent prospective panel/config')
    fold=p['outer_case'];require(card['folds'][fold]['train']==[f['case'] for f in fields] and meta['training_cases']==[f['case'] for f in fields],'parent patient exclusion')
    require(meta['training_ids']==[sid for f in fields for sid in f['ids']] and meta['panel']==config['panel'],'parent ordered training IDs/panel')
    require(meta['schema']=='d407.joint_native.v043e' and meta['mode']=='transfer' and meta['lambda_value']==.1/len(config['panel']),'parent exact transfer/native units')
    arm=next(a for a in card['arms'] if a['id']==p['arm_id']);require(arm['config']['mode']=='transfer' and arm['config']['step_rule']=='lbfgs' and arm['config']['lbfgs_memory']==100,'parent cold optimizer identity')
    require(result['status']=='QUALIFIED_RETURNED_MODEL' and result['report']['status']=='QUALIFIED' and result['report']['probe']['all_trials_completed'] is True,'qualified terminal state only')
    require(result['arrays']['sha256']==p['state_arrays']['sha256'] and result['meta_sha256']==p['state_meta']['sha256'],'terminal arrays/meta seals')
    root=R.ROOT;expected=(root/card['output']/fold/(p['arm_id']+'_fit')).resolve()
    require(R.pin(p['state_arrays']).parent==expected and R.pin(p['state_meta']).parent==expected and R.pin(p['fit_result']).parent==expected,'exact registered terminal artifact paths')
    require(all(f['bank']==meta['bank'] for f in fields) and H.sha(meta['bank'])==meta['bank_sha256'],'parent same immutable full H bank')
    # Every model-defining setting is compared against the registered parent arm.
    for key,value in arm['config'].items():
        require(meta['config'].get(key)==value,'parent source config drift '+key)
    return dict(arrays=arrays,meta=meta),dict(status='QUALIFIED',reuse='EXACT_REGISTERED_FITTING_ONLY_TERMINAL_THETA',parent=p,source_sha256=expected_source,parent_qualification=result['report'])

def compile_bank(bank,fields,theta,config):
    norms=[];betas=[];baselines=[];residuals=[]
    for f in fields:
        norm=E.scaler(bank,[f]);phi=E.features(bank,f['rows'],theta,norm);y,w=E.native([f]);head=E.ridge(phi,y,w);norms.append(norm);betas.append(head['beta']);baselines.append(head['baseline']);residuals.append(head['head_residual'])
    arrays=dict(theta=theta,means=np.stack([v[0] for v in norms]),scales=np.stack([v[1] for v in norms]),betas=np.stack(betas),baselines=np.stack(baselines))
    meta=dict(schema='d407.patient_operator.v043f',mode=config['mode'],bank=str(bank.path),bank_sha256=H.sha(bank.path),source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],panel=config['panel'],lambda_value=.1/len(config['panel']),weights=[1/len(fields)]*len(fields),seed=405,config=config,scaler_scope='SINGLE_SOURCE_NO_POOLED_REFIT')
    return dict(arrays=arrays,meta=meta),max(residuals)

def fit_mean(fields,config):
    """Exact unpenalized patient-entry weighted constant native-risk minimizer."""
    require(len({f['case'] for f in fields})==2 and all(f['bank']==fields[0]['bank'] for f in fields),'constant source identity')
    y,w=E.native(fields);require(y.shape[1]==len(config['panel']),'constant panel')
    total=w.sum(0);mean=np.zeros(y.shape[1]);np.divide((w*y).sum(0),total,out=mean,where=total>0)
    gradient=2*(w*(mean-y)).sum(0);residual=float(np.max(np.abs(gradient)))
    state=dict(arrays=dict(mean=mean),meta=dict(schema='d407.native_mean.v043f',mode='mean',bank=fields[0]['bank'],bank_sha256=H.sha(fields[0]['bank']),source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],panel=config['panel'],weights='M/(P*Npatient_observed), no per-gene patient renormalization',missing_gene_policy='zero_when_no_fitting_observations',config=config))
    return state,dict(status='QUALIFIED' if residual<=1e-8 else 'OPTIMIZATION_INCOMPLETE',constant_gradient_residual=residual,final_head_residual=residual,observed=int((w>0).sum()),measured_zeros=int(((w>0)&(y==0)).sum()),unavailable_genes=int((total==0).sum()),optimizer_updates=0,scientific_evidence=False)


def fit(fields,config):
    require(len(fields)==2 and config['mode'] in ('reuse','generic','frozen','pooled','mean'),'F exactly2 fitting patients/mode');
    if config['mode']=='mean':return fit_mean(fields,config)
    bank,_=H.rows(fields);require(len(config['panel'])==fields[0]['y'].shape[1],'ordered gene panel')
    if config['mode'] in ('reuse','pooled'):
        parent,report=parent_state(fields,config)
        if config['mode']=='pooled':return parent,dict(report,operator='EXACT_PARENT_POOLED_PREDICTOR_NO_REFIT',final_head_residual=report['parent_qualification']['final_head_residual'])
        theta=parent['arrays']['theta'].copy()
    elif config['mode']=='frozen':theta=initialize(bank.data['tokens'].shape[-1]);report=dict(status='QUALIFIED',accepted_steps=0,theta_displacement=0.,operator='FROZEN_INITIALIZER_BANK')
    else:theta,_,report=optimize(bank,fields,config)
    state,residual=compile_bank(bank,fields,theta,config);report.update(final_head_residual=residual,lambda_value=state['meta']['lambda_value'],source_heads=2,pooled_head_refit=False,scientific_evidence=False);return state,report

def branch_predictions(state,h):
    meta=state['meta'];a=state['arrays'];require(not {'y','mask'}&set(h),'H-only complete operator query');require(h['case'] not in meta['source_cases'],'query source exclusion')
    require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'saved H identity');bank,ix=H.rows([h]);out=[]
    for s in range(len(meta['source_cases'])):
        phi=E.features(bank,ix,a['theta'],(a['means'][s],a['scales'][s]));raw=a['baselines'][s]+np.column_stack((phi/np.sqrt(32),np.ones(len(phi))))@a['betas'][s];require(np.isfinite(raw).all(),'finite branch means');out.append(np.maximum(raw,0.))
    return np.stack(out)

def predict(state,h,config):
    if state['meta']['schema']=='d407.native_mean.v043f':
        meta=state['meta'];require(not {'y','mask'}&set(h) and h['case'] not in meta['source_cases'],'constant H-only independent query')
        require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'constant saved H metadata identity')
        # Only metadata/rowcount are used. No token array, solver or fitting RNA.
        import json
        bankmeta=json.loads(Path(h['bank']).read_text(encoding='utf-8'))
        require(len(h['ids'])==len(h['rows']) and all(bankmeta['ids'][r]==sid and bankmeta['cases'][r]==h['case'] for r,sid in zip(h['rows'],h['ids'])),'constant query IDs')
        return np.broadcast_to(state['arrays']['mean'],(len(h['ids']),len(meta['panel']))).copy()
    if state['meta']['schema']=='d407.joint_native.v043e':return E.predict(state,h,config)
    require(state['meta']['schema']=='d407.patient_operator.v043f','saved operator bank identity');return branch_predictions(state,h).mean(0)


# Exact frozen E finite optimizer core; only objective and norm-bank closure differ.
def optimize(bank,fields,config):
    dim=bank.data['tokens'].shape[-1];theta0=initialize(dim);theta=theta0.copy();radius=2*np.linalg.norm(theta0)+1
    norms=[scaler(bank,[fields[0]]),scaler(bank,[fields[1]]),None]
    mode=config['mode'];start=time.monotonic();deadline=start+config.get('solver_seconds',90);trajectory=[];accepted=0;stop='MAX_ACCEPTED_STEPS';previous=None;step=float(config.get('initial_step',len(config['panel'])));maxsteps=min(100,config.get('max_steps',100));probe_reserve=config.get('probe_reserve_seconds',min(10.,config.get('solver_seconds',90)*.2));tol=config.get('gradient_tolerance',1e-4)
    def project(v):return v*min(1.,radius/max(np.linalg.norm(v),1e-30))
    history_limit=config.get('lbfgs_memory',maxsteps)
    require(type(history_limit) is int and 0<=history_limit<=maxsteps and (maxsteps==0 or history_limit>=1),'positive curvature memory bounded by accepted-step cap')
    loss,g,diag=objective(bank,theta,theta0,fields,norms,mode);initial_objective=loss;rejected=0;pairs=[];curvature_rejected=0;fallbacks=0;steps=[]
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
            value,_,_=objective(bank,proposal,theta0,fields,norms,mode,False)
            bound=loss+1e-4*slope if rule=='lbfgs' else loss-1e-4*float(delta@delta)/step
            if slope<0 and np.isfinite(value) and value<=bound:
                chosen=proposal;steps.append(dict(method=method,step=step,trials=trial+1,old_objective=loss,new_objective=value,directional_slope=slope,armijo_bound=bound,memory_pairs=len(pairs)));break
            rejected+=1;step*=.5
        if chosen is None:
            if stop!='TIME_BUDGET':stop='ARMIJO_INCOMPLETE'
            break
        previous=(theta.copy(),g.copy());theta=chosen;accepted+=1;loss,g,diag=objective(bank,theta,theta0,fields,norms,mode)
    pg=theta-project(theta-g)
    probe_step=float(len(config['panel']));feasible=0;completed=0;planned=12;decreases=[]
    for trial in range(planned):
        if time.monotonic()>=deadline:break
        candidate=project(theta-probe_step*g)
        probe_value,_,_=objective(bank,candidate,theta0,fields,norms,mode,False)
        completed+=1
        if np.isfinite(probe_value):feasible+=1;decreases.append(max(0.,loss-probe_value))
        probe_step*=.5
    descent=max(decreases)/max(1.,initial_objective) if decreases else None
    all_trials_completed=completed==planned and feasible==planned
    qualified=all_trials_completed and descent is not None and descent<=1e-4
    return theta,norms[2],dict(status='QUALIFIED' if qualified else 'OPTIMIZATION_INCOMPLETE',stop_reason=stop,accepted_steps=accepted,rejected_trials=rejected,step_rule=config.get('step_rule','bb'),step_receipts=steps,curvature_pairs_retained=len(pairs),curvature_history_capacity=history_limit,curvature_pairs_rejected=curvature_rejected,nondescent_fallbacks=fallbacks,trajectory=trajectory,initial_objective=initial_objective,final_objective=loss,projected_gradient=float(np.linalg.norm(pg)),gradient_norm=float(np.linalg.norm(g)),theta_displacement=float(np.linalg.norm(theta-theta0)),theta0_norm=float(np.linalg.norm(theta0)),parameter_radius=float(radius),probe=dict(feasible_trials=feasible,completed_trials=completed,planned_trials=planned,all_trials_completed=all_trials_completed,maximum_raw_risk_scaled_decrease=descent,training_update=False),seconds=time.monotonic()-start,**diag)

