"""Finite native K4 predictive programs and exact nested patient count law.
CPUfloat64. Custom CURRENT-posterior first-order VJP, not an autograd Hessian.
No data/model IO on import; no RNA or source-H memory in saved point inference.
"""
import hashlib,itertools,json,math,time
from dataclasses import dataclass
from types import SimpleNamespace
from decimal import Decimal,localcontext,DecimalException
import numpy as np
import torch
from torch.autograd.function import once_differentiable
from work.research_hub_20261016 import d407_scene_transfer_v044c as S
from work.research_hub_20261016 import d407_program_bounded_solver_v044d as B

H=S.H
E=S.E
MODES=('joint','mean_only','poisson','no_nuisance')
SCHEMA='d407.native_program.v044d'
K=4


class NumericalIncomplete(S.FitIncomplete):pass
class InvalidFittingSupport(ValueError):pass


def guard(deadline):
    if time.monotonic()>=deadline:raise B.R5.BudgetExpired('PROGRAM_EVALUATION_DEADLINE')


def fsum_axis(a):
    a=np.asarray(a,float)
    return np.array([math.fsum(row) for row in a.reshape(-1,a.shape[-1])]).reshape(a.shape[:-1])


def logsumexp(a,axis=-1):
    a=np.asarray(a,float);maximum=np.max(a,axis=axis,keepdims=True)
    return np.squeeze(maximum,axis=axis)+np.log(np.exp(a-maximum).sum(axis=axis))


def atanhc(x):
    x=np.asarray(x,float);out=np.empty_like(x);small=np.abs(x)<=1e-3
    out[small]=sum(x[small]**(2*j)/(2*j+1) for j in range(6))
    out[~small]=np.arctanh(x[~small])/x[~small]
    return out


def tanhc(x):
    x=np.asarray(x,float);out=np.empty_like(x);small=np.abs(x)<=1e-3
    out[small]=sum(x[small]**(2*j)/math.factorial(2*j+1) for j in range(6))/np.cosh(x[small])
    out[~small]=np.tanh(x[~small])/x[~small]
    return out


def logcosh(x):
    x=np.asarray(x,float);out=np.empty_like(x);small=np.abs(x)<=1e-3
    out[small]=np.log1p(2*np.sinh(x[small]/2)**2)
    v=np.abs(x[~small]);out[~small]=v+np.log1p(np.exp(-2*v))-math.log(2.)
    return out


def paired_score(lambda0,a,y,mask,s,variance):
    """Stable exact positive-variance paired score AND analytic exact0 value."""
    r=a/lambda0;x=r*math.sqrt(variance);den=1-r*r*variance
    if not np.all(den>0):raise NumericalIncomplete('positive paired rates violated')
    yy=np.where(mask,y,0.);aa=np.where(mask,a,0.)
    T=fsum_axis(yy*r*atanhc(x))-s*fsum_axis(aa)
    Bu=fsum_axis(yy*r/den)-s*fsum_axis(aa);C=fsum_axis(yy*r*r/den)
    score=.5*(Bu*T*tanhc(math.sqrt(variance)*T)-C)
    even=.5*fsum_axis(yy*np.log1p(-r*r*variance))
    odd=math.sqrt(variance)*T
    return score,even+logcosh(odd)


def _decimal_patient(Ks,Lambda,T,t,precision,deadline):
    """Every Decimal intermediate is rebuilt from ORIGINAL float64 sufficient stats."""
    with localcontext() as ctx:
        ctx.prec=precision
        dec=lambda v:Decimal.from_float(float(v))
        dd=dec(t);h=dd.sqrt();sites=len(Ks);states=Ks.shape[1];lnZ=Decimal(states).ln()
        kd=[[dec(v) for v in row] for row in Ks];ld=[[dec(v) for v in row] for row in Lambda];td=[dec(v) for v in T]
        logs=[];derivatives=[];local=[]
        for s in (1-h,Decimal(1),1+h):
            guard(deadline);total=Decimal(0);D=sum(td)/s;post=[]
            for i in range(sites):
                guard(deadline);values=[kd[i][z]-(s-1)*ld[i][z] for z in range(states)];m=max(values)
                ex=[(v-m).exp() for v in values];den=sum(ex);q=[v/den for v in ex]
                total+=td[i]*s.ln()+m+den.ln()-lnZ
                D-=sum(q[z]*ld[i][z] for z in range(states));post.append(q)
            logs.append(total);derivatives.append(D);local.append(post)
        m=max(logs);prior=(Decimal('.25'),Decimal('.5'),Decimal('.25'))
        weights=[prior[j]*(logs[j]-m).exp() for j in range(3)];normal=sum(weights)
        probability=m+normal.ln();score=((logs[2]-m).exp()*derivatives[2]-(logs[0]-m).exp()*derivatives[0])/(8*h*normal)
        return probability,score,np.array([float(v/normal) for v in weights]),np.array([[[float(q) for q in row] for row in node] for node in local])


def patient_marginal(Ks,Lambda,T,t,deadline=math.inf):
    """Three-state S outside ALL sites. ALL positive t uses precision+20 Decimal."""
    Ks=np.asarray(Ks,float);Lambda=np.asarray(Lambda,float);T=np.asarray(T,float)
    if not (np.isfinite(Ks).all() and np.isfinite(Lambda).all() and np.isfinite(T).all() and 0<=t<=.81):
        raise NumericalIncomplete('finite patient sufficient quantities')
    if t==0:
        L=logsumexp(Ks);q=np.exp(Ks-L[:,None]);Ai=T[:,None]-Lambda
        average=fsum_axis(q*Ai);variance=fsum_axis(q*(Ai-average[:,None])**2)
        score=.25*(math.fsum(average)**2+math.fsum(variance)-math.fsum(T))
        value=math.fsum(L-math.log(Ks.shape[1]))
        return value,score,np.array([1.]),q[None,:,:],dict(precision=0,score_agreement=0.,logP_agreement=0.,shared_boundary_local_variance_included=True)
    p=80+int(math.ceil(max(0.,-math.log10(t))))
    if p+20>512:raise NumericalIncomplete('Decimal512 precision bound')
    try:
        low=_decimal_patient(Ks,Lambda,T,t,p,deadline);high=_decimal_patient(Ks,Lambda,T,t,p+20,deadline)
    except DecimalException as error:raise NumericalIncomplete('Decimal patient score: '+str(error)) from error
    log_error=abs(low[0]-high[0]);score_error=abs(low[1]-high[1])
    if log_error>Decimal('1e-12')+Decimal('1e-10')*abs(high[0]) or score_error>Decimal('1e-12')+Decimal('1e-10')*abs(high[1]):
        raise NumericalIncomplete('Decimal precision+20 disagreement')
    value=float(high[0]);score=float(high[1])
    if not np.isfinite([value,score]).all():raise NumericalIncomplete('nonfinite Decimal final conversion')
    return value,score,high[2],high[3],dict(precision=p+20,score_agreement=float(score_error),logP_agreement=float(log_error),shared_boundary_local_variance_included=True)


def likelihood_details(a,b,W,variance,y,mask,mode='joint',deadline=math.inf):
    """Current exact posterior first-order scores for a[N,G,K],b[G],W[G]."""
    guard(deadline);a=np.asarray(a,float);b=np.asarray(b,float);W=np.asarray(W,float);y=np.asarray(y,float);mask=np.asarray(mask,bool)
    vv=np.asarray(variance,float);t=vv[0];u=vv[1:5];tau=vv[5]
    signs=np.array(list(itertools.product((-1.,1.),repeat=5 if mode=='joint' else 4)))
    if mode=='no_nuisance':signs=np.column_stack((signs,np.zeros(len(signs))))
    if mode=='poisson':signs=np.zeros((1,5))
    amplitudes=np.sqrt(u);factor=1+signs[:,:4]*amplitudes
    base=b[None,None,:]+np.einsum('igk,zk->izg',a,factor)
    relative=1+signs[:,4,None]*math.sqrt(tau)*W[None,:]
    rates=base*relative[None,:,:]
    if not np.isfinite(rates).all() or not (rates>0).all():raise NumericalIncomplete('strictlypositive finite factorial rates')
    clean=np.where(mask,y,0.);lgamma=np.array([[math.lgamma(v+1) if m else 0. for v,m in zip(row,mm)] for row,mm in zip(clean,mask)])
    Ks=fsum_axis(np.where(mask[:,None,:],clean[:,None,:]*np.log(rates)-rates-lgamma[:,None,:],0.))
    Lambda=fsum_axis(np.where(mask[:,None,:],rates,0.));T=fsum_axis(clean)
    logP,dt,outer,post,numerics=patient_marginal(Ks,Lambda,T,float(t),deadline)
    patient_s=np.array([1.]) if t==0 else np.array([1-math.sqrt(t),1.,1+math.sqrt(t)])
    ga=np.zeros_like(a);gb=np.zeros_like(b);gW=np.zeros_like(W);dv=np.zeros(6);dv[0]=dt
    for node,s in enumerate(patient_s):
        guard(deadline);responsibility=outer[node]*post[node]
        rate_score=responsibility[:,:,None]*mask[:,None,:]*(clean[:,None,:]/rates-s)
        gb+=fsum_axis(np.moveaxis(rate_score*relative[None,:,:],2,0).reshape(len(b),-1))
        ga+=np.einsum('izg,zg,zk->igk',rate_score,relative,factor)
        gW+=np.sum(rate_score*base*(signs[:,4]*math.sqrt(tau))[None,:,None],axis=(0,1))
        for bit in range(5):
            if mode=='poisson' or (bit==4 and mode=='no_nuisance'):continue
            var=float(u[bit]) if bit<4 else float(tau)
            for minus in np.flatnonzero(signs[:,bit]<0):
                other=signs[minus].copy();other[bit]=1
                plus=int(np.flatnonzero(np.all(signs==other,axis=1))[0])
                if bit<4:
                    fac=factor[minus].copy();fac[bit]=1
                    lambda0=(b[None,:]+np.einsum('igk,k->ig',a,fac))*relative[minus][None,:]
                    increment=a[:,:,bit]*relative[minus][None,:]
                else:lambda0=base[:,minus,:];increment=lambda0*W[None,:]
                score,_=paired_score(lambda0,increment,clean,mask,s,var)
                pair_mass=post[node,:,minus]+post[node,:,plus]
                dv[bit+1 if bit<4 else 5]+=outer[node]*math.fsum(pair_mass*score)
    if not all(np.isfinite(v).all() for v in (ga,gb,gW,dv)):raise NumericalIncomplete('nonfinite current posterior score')
    return dict(logP=logP,a_gradient=ga,b_gradient=gb,W_gradient=gW,variance_gradient=dv,
        outer_posterior=outer,local_posterior=post,numerics=numerics,states=len(signs),rates=rates)


class CountMarginal(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,W,variance,y,mask,mode,deadline):
        detail=likelihood_details(a.detach().numpy(),b.detach().numpy(),W.detach().numpy(),variance.detach().numpy(),y.numpy(),mask.numpy(),mode,deadline)
        ctx.gradients=[S.tensor(detail[k]) for k in ('a_gradient','b_gradient','W_gradient','variance_gradient')]
        info=S.tensor([detail['numerics']['precision'],detail['numerics']['score_agreement'],detail['numerics']['logP_agreement']])
        ctx.mark_non_differentiable(info)
        return S.tensor(detail['logP']),info
    @staticmethod
    @once_differentiable
    def backward(ctx,gradient,info_gradient):
        return tuple(gradient*g for g in ctx.gradients)+(None,None,None,None)


def parameter_layout(genes):
    shapes=[('w',(4,32),-4.,4.),('context_u',(4,32),-4.,4.),('cls_q',(4,64),-4.,4.),('field_r',(4,32),-4.,4.),
        ('beta',(4,),-4.,4.),('bg_log',(genes,),-8.,4.),('epsilon',(genes-1,4),-8.,8.),('xi',(genes-1,),-4.,4.),('variance',(6,),0.,.81)]
    layout={};lower=[];upper=[];cursor=0
    for name,shape,lo,hi in shapes:
        count=int(np.prod(shape));layout[name]=(slice(cursor,cursor+count),shape);lower.extend([lo]*count);upper.extend([hi]*count);cursor+=count
    return layout,np.array(lower),np.array(upper)


def initialize(genes,mode):
    if mode not in MODES:raise ValueError('declared program mode')
    layout,lower,upper=parameter_layout(genes);rng=np.random.default_rng(405);initial=np.zeros(len(lower))
    for name in ('w','context_u','cls_q','field_r'):
        sl,shape=layout[name];initial[sl]=rng.normal(0,.01,size=shape).ravel()
    initial[layout['bg_log'][0]]=-math.log(2.)
    for name in ('epsilon','xi'):
        sl,shape=layout[name];initial[sl]=rng.normal(0,.01,size=shape).ravel()
    initial[layout['variance'][0]]=.04;active=np.ones(len(initial),bool)
    if mode in ('mean_only','poisson'):
        active[layout['variance'][0]]=False;initial[layout['variance'][0]]=0.;active[layout['xi'][0]]=False
    if mode=='no_nuisance':
        active[layout['xi'][0]]=False;last=layout['variance'][0].stop-1;active[last]=False;initial[last]=0.
    pred=np.arange(layout['xi'][0].start);xi=np.arange(layout['xi'][0].start,layout['xi'][0].stop)
    return dict(layout=layout,lower=lower,upper=upper,initial=initial,active=np.flatnonzero(active),predictive=pred,xi_indices=xi)


def parameters(theta,problem):
    values={name:theta[sl].reshape(shape) for name,(sl,shape) in problem['parameters']['layout'].items()}
    eps=torch.cat((torch.zeros((1,4),dtype=torch.float64),values['epsilon']),0)
    values['V']=torch.softmax(torch.log(problem['mplus'])[:,None]+eps,dim=0)
    values['b']=problem['mplus']*torch.exp(values['bg_log'])
    xi=torch.cat((torch.zeros(1,dtype=torch.float64),values['xi']))
    values['W']=torch.exp(xi-torch.logsumexp(16*xi,dim=0)/16)
    return values


def prepare_frame(bank,field,projection,mean,scale,active):
    local=[];context=[];cls=[];weights=[]
    for row in field['rows']:
        raw,w=S._raw_site(bank,row,projection);z=(raw-mean)/scale*active
        local.append(z[0,1:]);context.append(z[1,1:].mean(0));cls.append(np.concatenate((z[0,0],z[1,0])));weights.append(w[0])
    context=np.array(context)
    return dict(local=S.tensor(np.array(local)),context=S.tensor(context),cls=S.tensor(np.array(cls)),weights=S.tensor(np.array(weights)),
        field_context=S.tensor(context.mean(0)),ids=list(field['ids']),case=field['case'])


def formation(frame,p,D):
    activation=torch.einsum('njd,kd->njk',frame['local'],p['w'])
    offset=frame['context']@p['context_u'].T+frame['cls']@p['cls_q'].T+frame['field_context']@p['field_r'].T+p['beta']
    activation=activation+offset[:,None,:]
    positive=torch.logaddexp(torch.zeros_like(activation),activation)
    return (frame['weights'][:,:,None]*positive).sum(1)*(D/(8*math.log(2.)))


def prepare_problem(bank,fields,mode,deadline=math.inf):
    guard(deadline)
    if len(fields)!=2:raise InvalidFittingSupport('exactly two fitting patients required')
    for f in fields:
        source_mask=np.asarray(f['mask'])
        if source_mask.dtype!=np.bool_ or source_mask.ndim!=2 or source_mask.shape!=np.shape(f['y']) or not source_mask.any():
            raise InvalidFittingSupport('SOURCE_ONLY_EMPTY_OR_INVALID_PATIENT_MASK: '+str(f['case']))
    y,w=E.native(fields);counts=np.concatenate([np.asarray(f['mask']) for f in fields]).sum(0)
    unsupported=np.flatnonzero(counts==0)
    if len(unsupported):raise InvalidFittingSupport('SOURCE_ONLY_UNOBSERVED_GENES: '+str(unsupported.tolist()))
    total=w.sum(0);mean=(w*y).sum(0)/total;mplus=np.maximum(mean,1e-5);D=float(mplus.sum());Q=max(1.,float((w*y*y).sum()))
    projection=np.random.default_rng(405).choice([-1.,1.],size=(bank.data['tokens'].shape[-1],32))/math.sqrt(bank.data['tokens'].shape[-1])
    channel_mean,channel_scale,channel_active=S._scaler(bank,fields,projection);guard(deadline)
    frames=[];offset=0
    for f in fields:
        frame=prepare_frame(bank,f,projection,channel_mean,channel_scale,channel_active);n=len(f['rows'])
        frame.update(y=S.tensor(y[offset:offset+n]),mask=torch.as_tensor(np.asarray(f['mask']),dtype=torch.bool),
            weight=S.tensor(w[offset:offset+n]),N=int(np.asarray(f['mask']).sum()))
        frames.append(frame);offset+=n;guard(deadline)
    setup=initialize(len(mplus),mode)
    return dict(frames=frames,mplus=S.tensor(mplus),D=D,Q=Q,parameters=setup,mode=mode,projection=projection,
        channel_mean=channel_mean,channel_scale=channel_scale,channel_active=channel_active,source_observed_gene_counts=counts,
        fields=fields,bank=bank,full_H_universe={case:[sid for c,sid in zip(bank.meta['cases'],bank.meta['ids']) if c==case] for case in sorted(set(bank.meta['cases']))})


def evaluate(problem,unit,deadline=math.inf):
    guard(deadline);setup=problem['parameters'];u=S.tensor(unit).requires_grad_(True)
    theta=S.tensor(setup['initial']).clone();ix=setup['active'];width=setup['upper']-setup['lower']
    theta[ix]=S.tensor(setup['lower'][ix])+S.tensor(width[ix])*u
    p=parameters(theta,problem);R=theta.sum()*0.;N=R;precisions=[];score_errors=[];log_errors=[]
    for frame in problem['frames']:
        guard(deadline);f=formation(frame,p,problem['D']);a=f[:,None,:]*p['V'][None,:,:];mu=p['b']+a.sum(2)
        R=R+(frame['weight']*(mu-frame['y']).square()).sum()
        if problem['mode']!='mean_only':
            value,info=CountMarginal.apply(a,p['b'],p['W'],p['variance'],frame['y'],frame['mask'],problem['mode'],deadline)
            N=N-value/(len(problem['frames'])*frame['N']);precisions.append(float(info[0]));score_errors.append(float(info[1]));log_errors.append(float(info[2]))
    unit_full=(theta-S.tensor(setup['lower']))/S.tensor(width);unit_initial=S.tensor((setup['initial']-setup['lower'])/width)
    pred=setup['predictive'];ridge=1e-4*(unit_full[pred]-unit_initial[pred]).square().mean()
    xi=setup['xi_indices']
    if problem['mode']=='joint' and len(xi):ridge=ridge+1e-4*(unit_full[xi]-unit_initial[xi]).square().mean()
    prior=.01*p['variance'].sum()/6
    J=R/problem['Q']+N+ridge+prior
    gR=torch.autograd.grad(R,u,retain_graph=True)[0];gJ=torch.autograd.grad(J,u)[0]
    if not all(bool(torch.isfinite(v).all()) for v in (J,R,N,gR,gJ)):raise NumericalIncomplete('finite complete native program objective')
    guard(deadline)
    return dict(u=np.asarray(unit,float).copy(),theta=theta.detach().numpy(),F=float(J.detach()),J=float(J.detach()),R=float(R.detach()),
        g=gJ.detach().numpy(),g_J=gJ.detach().numpy(),g_R=gR.detach().numpy(),surrogate=float(J.detach()),root=None,
        diagnostics=dict(maximum_field_residual=0.,field_solve_used=False),
        numerics=dict(maximum_Decimal_precision=max(precisions,default=0),maximum_score_agreement=max(score_errors,default=0),
            maximum_logP_agreement=max(log_errors,default=0),N=float(N.detach()),prediction_R_over_Q=float(R.detach())/problem['Q'],ridge=float(ridge.detach()),variance_prior=float(prior.detach())))


def save_state(problem,selected,config,report):
    setup=problem['parameters'];p=parameters(S.tensor(selected['theta']),problem)
    arrays={name:value.detach().numpy() for name,value in p.items()}
    arrays.update(projection=problem['projection'],channel_mean=problem['channel_mean'],channel_scale=problem['channel_scale'],channel_active=problem['channel_active'],
        mplus=problem['mplus'].numpy(),D=np.array(problem['D']),Q=np.array(problem['Q']),theta=selected['theta'],initial_theta=setup['initial'],
        parameter_lower=setup['lower'],parameter_upper=setup['upper'],active_parameters=setup['active'],source_observed_gene_counts=problem['source_observed_gene_counts'])
    assert all(v.ndim<=4 and v.dtype.kind!='O' for v in arrays.values())
    initial_p=parameters(S.tensor(setup['initial']),problem);init_mu=[]
    with torch.no_grad():
        for frame in problem['frames']:init_mu.append((initial_p['b']+formation(frame,initial_p,problem['D'])@initial_p['V'].T).numpy())
    initial=np.concatenate(init_mu);error=initial-problem['mplus'].numpy()[None,:]
    meta=dict(schema=SCHEMA,mode=problem['mode'],panel=list(config['panel']),bank=str(problem['bank'].path),bank_sha256=H.sha(problem['bank'].path),
        source_cases=[f['case'] for f in problem['fields']],source_ids=[list(f['ids']) for f in problem['fields']],
        whole_H_universe=problem['full_H_universe'],whole_field_contract='FULL declared ROI required to compute arithmetic mean of context patchmeans; only afterwards may requested_ids slice',
        source_mask_sha256=[S.array_sha(np.asarray(f['mask'])) for f in problem['fields']],source_target_sha256=[S.array_sha(np.asarray(f['y'])) for f in problem['fields']],
        encoding_contract=encoding_contract(problem['bank']),
        arrays_sha256={k:S.array_sha(v) for k,v in arrays.items()},seed=405,programs=4,local_bits=5 if problem['mode']=='joint' else (4 if problem['mode']=='no_nuisance' else 0),
        shared_patient_nodes=[.25,.5,.25] if problem['mode'] in ('joint','no_nuisance') else [1.],
        custom_derivative='current posterior first-order VJP; variance paired scores and ALLpositivepatientt Decimal precision+20; once_differentiable, no autogradHessian claim',
        initializer=dict(RNG_order=['w','context_u','cls_q','field_r','epsilon_free','xi_free'],sd=.01,beta=0,bg_log=-math.log(2.),
            first_gene_signature_epsilon=0,first_gene_xi=0,variance_initial=.04,actual_initial_mean_shape=list(initial.shape),
            actual_initial_mean_sha256=S.array_sha(initial),maximum_abs_mean_error_vs_mplus=float(np.max(abs(error))),rms_mean_error_vs_mplus=float(np.sqrt(np.mean(error**2)))),
        fitting=dict(status=report['status'],accepted_steps=report['accepted_steps'],objective='R/Q + exact patient-balanced NLL + separate unitboxpredictor/xi ridge + .01sumvariance/6',
            numerical_precision_cap=512,solver='immutableR5 NEW_X transactions, oneJobjective/max100; no gamma/warmphases'),
        point_query='b+f(Hfield)V.T; meanonepriors integrated; no RNA, posterior, sourceHmemory or fitting',scientific_evidence=False)
    return dict(arrays=arrays,meta=meta)


def fit(fields,config):
    start=time.monotonic();torch.set_num_threads(1);preflight=B.Budget(start,config,None);mode=config.get('mode','joint')
    if mode not in MODES or config.get('seed',405)!=405:raise ValueError('fixed program mode/seed405')
    panel=list(config['panel'])
    if not panel or len(set(panel))!=len(panel):raise ValueError('unique nonempty panel')
    try:
        learning=preflight.learning_deadline;guard(learning)
        bank,_=H.rows(fields);problem=prepare_problem(bank,fields,mode,learning)
        if len(panel)!=len(problem['mplus']):raise InvalidFittingSupport('source/panel dimensions')
        setup=problem['parameters'];active=setup['active'];u0=(setup['initial'][active]-setup['lower'][active])/(setup['upper'][active]-setup['lower'][active])
        selected,report,budget=B.solve(u0,lambda u,deadline:evaluate(problem,u,deadline),len(panel),start,config,budget=preflight)
        if selected is None:return None,report
        budget.check(True);state=save_state(problem,selected,config,report);budget.check(True)
        report.update(seconds=time.monotonic()-start,mode=mode,version=SCHEMA,active_parameter_count=len(active),initial_mean=state['meta']['initializer'])
        budget.check(True)
        return state,report
    except InvalidFittingSupport as error:
        return None,dict(status='INVALID_FITTING_SUPPORT',reason=str(error),panel=panel,source_mask_only=True,held_inputs_read=False,scientific_evidence=False)
    except (B.R5.BudgetExpired,NumericalIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        status='OPTIMIZATION_INCOMPLETE_TIME' if isinstance(error,B.R5.BudgetExpired) else ('NUMERICAL_INCOMPLETE' if isinstance(error,NumericalIncomplete) else 'OPTIMIZATION_INCOMPLETE')
        return None,dict(status=status,reason=type(error).__name__+': '+str(error),seconds=time.monotonic()-start,scientific_evidence=False)


def predict(state,h,config):
    meta=state['meta'];a=state['arrays']
    if meta['schema']!=SCHEMA or {'y','mask'}&set(h) or h['case'] in meta['source_cases']:raise ValueError('independent H-only native program query')
    if h['bank']!=meta['bank'] or H.sha(h['bank'])!=meta['bank_sha256']:raise ValueError('immutable admittedH bank')
    if list(h['ids'])!=meta['whole_H_universe'].get(h['case']):raise ValueError('FULL declared H ROI required; no singleton field substitution')
    if not all(S.array_sha(v)==meta['arrays_sha256'].get(k) for k,v in a.items()):raise ValueError('saved program state identity')
    bank,_=H.rows([h]);frame=prepare_frame(bank,h,a['projection'],a['channel_mean'],a['channel_scale'],a['channel_active'])
    params={k:S.tensor(a[k]) for k in ('w','context_u','cls_q','field_r','beta')}
    with torch.no_grad():result=(S.tensor(a['b'])+formation(frame,params,float(a['D']))@S.tensor(a['V']).T).numpy()
    requested=h.get('requested_ids',config.get('requested_ids'))
    if requested is not None:
        if len(set(requested))!=len(requested) or not set(requested)<=set(h['ids']):raise ValueError('requestedIDs are unique slices ofFULL field')
        index={sid:i for i,sid in enumerate(h['ids'])};result=result[[index[s] for s in requested]]
    if not np.isfinite(result).all() or not (result>0).all():raise NumericalIncomplete('positive finite native program mean')
    return result


def encoding_contract(bank):
    """Compatibility of ENCODED role arrays, separate from a bank's row inventory."""
    meta=bank.meta;spec=next((p.get('image_spec',{}) for p in meta.get('provider_provenance',[]) if p.get('image_spec')), {})
    render=spec.get('render_recipe')
    return dict(schema='d407.program.complete_Hfield.v1',roles=['local','context'],
        feature_level='original14_late_complete197' if meta.get('original14_state_sha256') else 'CONSTRUCTED_ONLY_NO_ENCODER_CLAIM',
        original14_state_sha256=meta.get('original14_state_sha256'),prefix_identity=spec.get('frozen_prefix_identity'),
        foundation_weight_sha256=spec.get('base_reference',{}).get('weight_sha256'),
        render_recipe_sha256=hashlib.sha256(json.dumps(render,sort_keys=True,separators=(',',':')).encode()).hexdigest() if render else None,
        token_order=meta.get('grid','ROWMAJOR_SQUARE_CONSTRUCTED'),CLS=meta.get('CLS','SEPARATE_FIRST_TOKEN'),
        tokens_per_role=int(bank.data['tokens'].shape[2]),channels=int(bank.data['tokens'].shape[3]),
        token_dtype=np.dtype(bank.data['tokens'].dtype).str,weight_dtype=np.dtype(bank.data['weights'].dtype).str,
        weight_convention='normalized_nonnegative_local_patch_weights; uniform_context_patch_weights')


@dataclass(frozen=True)
class HField:
    """Closed H-only complete ROI artifact; caller-provided payload hashes checked."""
    roi_id:str
    ids:tuple
    complete_ids:tuple
    tokens:np.ndarray
    weights:np.ndarray
    encoding:dict
    tokens_sha256:str
    weights_sha256:str


def make_Hfield(*,roi_id,ids,complete_ids,tokens,weights,encoding):
    """Seal already produced legal H arrays, never run an image/encoder extractor."""
    tokens=np.asarray(tokens);weights=np.asarray(weights)
    return HField(str(roi_id),tuple(ids),tuple(complete_ids),tokens,weights,dict(encoding),S.array_sha(tokens),S.array_sha(weights))


def predict_Hfield(state,field,requested_ids=None):
    """Pure new-H artifact prediction. Does not open ANY bank, RNA or fit state."""
    meta=state['meta'];a=state['arrays']
    if meta['schema']!=SCHEMA or not isinstance(field,HField):raise ValueError('closed typed native program Hfield')
    if field.encoding!=meta['encoding_contract']:raise ValueError('incompatible encoded H roles/prefix/tail/render/grid/dtype')
    if not field.roi_id or field.ids!=field.complete_ids or not field.ids or len(set(field.ids))!=len(field.ids):
        raise ValueError('complete declared unique wholeROI IDs required')
    contract=meta['encoding_contract'];n=len(field.ids);patches=contract['tokens_per_role']-1
    if field.tokens.shape!=(n,2,contract['tokens_per_role'],contract['channels']) or field.weights.shape!=(n,patches):
        raise ValueError('complete encoded role/grid dimensions')
    if field.tokens.dtype.str!=contract['token_dtype'] or field.weights.dtype.str!=contract['weight_dtype']:
        raise ValueError('explicit encoded H dtype compatibility')
    if S.array_sha(field.tokens)!=field.tokens_sha256 or S.array_sha(field.weights)!=field.weights_sha256:raise ValueError('Hfield payload identity')
    if not all(S.array_sha(v)==meta['arrays_sha256'].get(k) for k,v in a.items()):raise ValueError('saved program state identity')
    provided=SimpleNamespace(data=dict(tokens=field.tokens,weights=field.weights))
    frame=prepare_frame(provided,dict(rows=list(range(n)),ids=list(field.ids),case=field.roi_id),a['projection'],a['channel_mean'],a['channel_scale'],a['channel_active'])
    params={k:S.tensor(a[k]) for k in ('w','context_u','cls_q','field_r','beta')}
    with torch.no_grad():result=(S.tensor(a['b'])+formation(frame,params,float(a['D']))@S.tensor(a['V']).T).numpy()
    if requested_ids is not None:
        if len(set(requested_ids))!=len(requested_ids) or not set(requested_ids)<=set(field.ids):raise ValueError('slice IDs must belong to supplied WHOLE field')
        index={sid:i for i,sid in enumerate(field.ids)};result=result[[index[s] for s in requested_ids]]
    if S.array_sha(field.tokens)!=field.tokens_sha256 or S.array_sha(field.weights)!=field.weights_sha256:raise ValueError('Hfield changed during prediction')
    if not np.isfinite(result).all() or not (result>0).all():raise NumericalIncomplete('finite positive new H mean')
    return result
