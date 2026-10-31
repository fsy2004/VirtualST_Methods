"""Streamed solver-differentiated native tissue adapter; no IO on import."""
import time
import numpy as np
from work.research_hub_20261016 import d407_whole_histology_v043d as H
WIDTH=8;FEATURES=32

def require(v,m):
    if not v:raise ValueError(m)

def layout(dim):
    shapes=[(8,dim),(8,),(2,8),(2,8,2),(2,2)];offset=0;out=[]
    for shape in shapes:
        n=int(np.prod(shape));out.append((slice(offset,offset+n),shape));offset+=n
    return out,offset

def unpack(theta,dim):return [theta[s].reshape(shape) for s,shape in layout(dim)[0]]
def pack(parts):return np.concatenate([v.ravel() for v in parts])
def initialize(dim,seed=405):
    require(dim>=8,'at least8 token channels');rng=np.random.default_rng(seed);q,_=np.linalg.qr(rng.normal(size=(dim,8)))
    return pack([q.T,np.zeros(8),rng.normal(scale=.05,size=(2,8)),np.zeros((2,8,2)),np.zeros((2,2))])

def token_grid(n):
    side=int(np.sqrt(n));require(side*side==n,'verified square token grid');axis=np.linspace(-1,1,side);y,x=np.meshgrid(axis,axis,indexing='ij');return np.column_stack((x.ravel(),y.ravel()))

def relative_xy(bank,case):
    ix=[i for i,c in enumerate(bank.meta['cases']) if c==case];p=np.asarray(bank.data['positions'][ix],float);p-=p.mean(0);return {r:v for r,v in zip(ix,(p/max(1.,float(np.abs(p).max()))).astype(np.float32).astype(np.float64))}

def scaler(bank,fields):
    means=[];seconds=[]
    for f in fields:
        mean=np.zeros((2,bank.data['tokens'].shape[-1]));second=np.zeros_like(mean)
        for row in f['rows']:
            t=np.asarray(bank.data['tokens'][row],float);w=np.asarray(bank.data['weights'][row],float);w=w/w.sum()
            for role in range(2):
                weight=w if role==0 else np.full(len(w),1/len(w));z=t[role,1:];mean[role]+=weight@z/len(f['rows']);second[role]+=weight@(z*z)/len(f['rows'])
        means.append(mean);seconds.append(second)
    mean=sum(means)/len(means);scale=np.sqrt(np.maximum(sum(seconds)/len(seconds)-mean*mean,1e-10));return mean,scale

def adapter(theta,tokens,weights,mean,scale,xy,adjoint=None):
    dim=tokens.shape[-1];W,b,q0,U,t=unpack(theta,dim);out=[];cache=[]
    for role in range(2):
        z=(np.asarray(tokens[role],float)-mean[role])/scale[role];v=np.tanh(z@W.T+b)
        weight=np.asarray(weights,float);weight=weight/weight.sum() if role==0 else np.full(len(weight),1/len(weight))
        grid=token_grid(len(weight));query=q0[role]+U[role]@xy
        logits=v[1:]@query+grid@t[role];positive=weight>0;logits=logits-np.max(logits[positive]);a=np.zeros(len(weight));a[positive]=weight[positive]*np.exp(logits[positive]);a/=a.sum()
        pooled=a@v[1:];out.extend([pooled,v[0]]);cache.append((z,v,a,grid,query,pooled))
    feature=np.concatenate(out)
    if adjoint is None:return feature
    dW=np.zeros_like(W);db=np.zeros_like(b);dq=np.zeros_like(q0);dU=np.zeros_like(U);dt=np.zeros_like(t)
    for role,(z,v,a,grid,query,pooled) in enumerate(cache):
        dh=adjoint[role*16:role*16+8];dc=adjoint[role*16+8:role*16+16]
        ds=a*((v[1:]-pooled)@dh)
        dv=np.zeros_like(v);dv[1:]=a[:,None]*dh+ds[:,None]*query;dv[0]=dc
        dquery=v[1:].T@ds;dq[role]=dquery;dU[role]=np.outer(dquery,xy);dt[role]=grid.T@ds
        da=dv*(1-v*v);dW+=da.T@z;db+=da.sum(0)
    return feature,pack([dW,db,dq,dU,dt])

def features(bank,indices,theta,norm):
    out=np.empty((len(indices),32));maps={}
    for j,row in enumerate(indices):
        case=bank.meta['cases'][row]
        if case not in maps:maps[case]=relative_xy(bank,case)
        out[j]=adapter(theta,bank.data['tokens'][row],bank.data['weights'][row],*norm,maps[case][row])
    return out

def backward(bank,indices,theta,norm,adjoint):
    gradient=np.zeros_like(theta);maps={}
    for j,row in enumerate(indices):
        case=bank.meta['cases'][row]
        if case not in maps:maps[case]=relative_xy(bank,case)
        _,g=adapter(theta,bank.data['tokens'][row],bank.data['weights'][row],*norm,maps[case][row],adjoint[j]);gradient+=g
    return gradient

def native(fields):
    y=[];weight=[]
    for f in fields:
        a=np.asarray(f['y'],float);m=np.asarray(f['mask']);require(m.dtype==np.bool_ and a.shape==m.shape and m.any(),'observed native masks');v=a[m];require(np.isfinite(v).all() and (v>=0).all() and np.equal(v,np.floor(v)).all(),'native integer observed counts')
        y.append(np.where(m,a,0.));weight.append(m/(len(fields)*int(m.sum())))
    return np.concatenate(y),np.concatenate(weight)

def ridge(phi,y,weight):
    X=np.column_stack((phi/np.sqrt(32),np.ones(len(phi))));genes=y.shape[1];lam=.1/genes;total=weight.sum(0);baseline=np.zeros(genes);np.divide((weight*y).sum(0),total,out=baseline,where=total>0)
    matrices=np.einsum('ig,ij,ik->gjk',weight,X,X)+lam*np.eye(33)[None]
    rhs=X.T@(weight*(y-baseline));beta=np.linalg.solve(matrices,rhs.T[...,None])[...,0].T
    residual=np.max(np.abs(np.einsum('gjk,kg->jg',matrices,beta)-rhs))
    return dict(X=X,beta=beta,baseline=baseline,A=matrices,lambda_value=lam,head_residual=float(residual/max(1.,np.max(np.abs(rhs)))),unavailable=int((total==0).sum()))

def episode(bank,theta,support,query,norm,need_gradient=True):
    si=[r for f in support for r in f['rows']];qi=[r for f in query for r in f['rows']]
    sp=features(bank,si,theta,norm);same=si==qi;qp=sp if same else features(bank,qi,theta,norm)
    sy,sw=native(support);qy,qw=native(query);head=ridge(sp,sy,sw);X=head['X'];Q=np.column_stack((qp/np.sqrt(32),np.ones(len(qp))))
    raw=head['baseline']+Q@head['beta'];prediction=np.maximum(raw,0.);error=prediction-qy;loss=float((qw*error*error).sum())
    report=dict(head_residual=head['head_residual'],lambda_value=head['lambda_value'],clipped_fraction=float((raw<=0).mean()),unavailable=head['unavailable'])
    if not need_gradient:return loss,None,report
    e=2*qw*error*(raw>0);rhs=Q.T@e;t=np.linalg.solve(head['A'],rhs.T[...,None])[...,0].T
    dQ=e@head['beta'].T
    dX=(sw*(sy-head['baseline']-X@head['beta']))@t.T-(sw*(X@t))@head['beta'].T
    ds=dX[:,:32]/np.sqrt(32);dq=dQ[:,:32]/np.sqrt(32)
    if same:g=backward(bank,si,theta,norm,ds+dq)
    else:g=backward(bank,si,theta,norm,ds)+backward(bank,qi,theta,norm,dq)
    return loss,g,report

def objective(bank,theta,theta0,fields,norms,mode,need_gradient=True):
    if mode=='transfer':
        runs=[episode(bank,theta,[fields[0]],[fields[1]],norms[0],need_gradient),episode(bank,theta,[fields[1]],[fields[0]],norms[1],need_gradient)]
        loss=sum(r[0] for r in runs)/2;g=sum(r[1] for r in runs)/2 if need_gradient else None
    else:
        runs=[episode(bank,theta,fields,fields,norms[2],need_gradient)];loss=runs[0][0];g=runs[0][1]
    displacement=theta-theta0;loss+=.005*float(displacement@displacement)
    if need_gradient:g+=.01*displacement
    return loss,g,dict(head_residual=max(r[2]['head_residual'] for r in runs),clipped_fraction=float(np.mean([r[2]['clipped_fraction'] for r in runs])),lambda_value=runs[0][2]['lambda_value'])

def lbfgs_direction(gradient,pairs,initial_scale):
    """Conventional positive-curvature two-loop inverse-Hessian action."""
    q=gradient.copy();alphas=[]
    for s,y in reversed(pairs):
        rho=1./float(s@y);a=rho*float(s@q);alphas.append(a);q-=a*y
    scale=float(initial_scale)
    if pairs:
        s,y=pairs[-1];scale=float(np.clip((s@y)/(y@y),1e-6,1e4))
    r=scale*q
    for (s,y),a in zip(pairs,reversed(alphas)):
        rho=1./float(s@y);r+=s*(a-rho*float(y@r))
    return -r


def optimize(bank,fields,config):
    dim=bank.data['tokens'].shape[-1];theta0=initialize(dim);theta=theta0.copy();radius=2*np.linalg.norm(theta0)+1
    norms=[scaler(bank,[fields[0]]),scaler(bank,[fields[1]]),scaler(bank,fields)]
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


def fit(fields,config):
    require(len(fields)==2 and config['mode'] in ('transfer','generic','frozen'),'new E two-patient learning mode');bank,ix=H.rows(fields);require(len(config['panel'])==fields[0]['y'].shape[1],'panel counts')
    if config['mode']=='frozen':theta=initialize(bank.data['tokens'].shape[-1]);norm=scaler(bank,fields);report=dict(status='QUALIFIED',stop_reason='FROZEN_REMOVAL_NO_ADAPTER_UPDATES',accepted_steps=0,theta_displacement=0.,trajectory=[])
    else:theta,norm,report=optimize(bank,fields,config)
    y,w=native(fields);phi=features(bank,ix,theta,norm);head=ridge(phi,y,w)
    state=dict(arrays=dict(theta=theta,mean=norm[0],scale=norm[1],beta=head['beta'],baseline=head['baseline']),meta=dict(schema='d407.joint_native.v043e',mode=config['mode'],bank=str(bank.path),bank_sha256=H.sha(bank.path),training_cases=[f['case'] for f in fields],training_ids=[s for f in fields for s in f['ids']],panel=config['panel'],seed=405,lambda_value=head['lambda_value'],final_scaler_scope='BOTH_FITTING_PATIENTS_REFIT_SIZE_SHIFT',config=config))
    report.update(final_head_residual=head['head_residual'],lambda_value=head['lambda_value'],final_unavailable_genes=head['unavailable'],scientific_evidence=False);return state,report

def predict(state,h,config):
    require(not {'y','mask'}&set(h),'H-only saved query');meta=state['meta'];require(meta['schema']=='d407.joint_native.v043e' and h['case'] not in meta['training_cases'],'independent saved patient')
    require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'frozen H dependency');bank,ix=H.rows([h]);a=state['arrays'];phi=features(bank,ix,a['theta'],(a['mean'],a['scale']));pred=a['baseline']+np.column_stack((phi/np.sqrt(32),np.ones(len(phi))))@a['beta'];require(np.isfinite(pred).all(),'finite native predictions');return np.maximum(pred,0.)
