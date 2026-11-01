"""Source-equivalent batching for the frozen V044d native program law.

No changed states/objective/precision. Pair statistics use compensated gene sums
once, then broadcast exact patient-node dependence. Typed mean query unchanged.
"""
import math,time
import itertools
import numpy as np
import torch
from torch.autograd.function import once_differentiable
from work.research_hub_20261016 import d407_native_program_v044d as P

S=P.S
H=P.H
E=P.E
B=P.B
VERSION='d407.native_program.v044d_fast'
MODES=P.MODES
SCHEMA=P.SCHEMA
NumericalIncomplete=P.NumericalIncomplete
InvalidFittingSupport=P.InvalidFittingSupport
prepare_problem=P.prepare_problem
parameters=P.parameters
formation=P.formation
patient_marginal=P.patient_marginal
paired_score=P.paired_score
HField=P.HField
make_Hfield=P.make_Hfield
predict_Hfield=P.predict_Hfield
predict=P.predict


def pair_statistics(a,b,W,u,tau,mask,clean,signs,factor,base,relative,mode,deadline):
    """T0/B0/C independent of S; nuisance ratios independent of base/programs.

    Every gene sum still uses math.fsum. Every full latent pair is retained in
    posterior averaging; sharing arithmetic does not collapse its probability.
    """
    result=[]
    for bit in range(5):
        if mode=='poisson' or (bit==4 and mode=='no_nuisance'):continue
        P.guard(deadline);minus=np.flatnonzero(signs[:,bit]<0);plus=[]
        for row in minus:
            other=signs[row].copy();other[bit]=1
            plus.append(int(np.flatnonzero(np.all(signs==other,axis=1))[0]))
        variance=float(u[bit]) if bit<4 else float(tau)
        if bit<4:
            # Multiplicative nuisance c cancels exactly in a_eff/lambda_eff.
            # T/B/C therefore share the same values for its two signs.
            unique={};bases=[];mapping=[]
            for row in minus:
                key=tuple(signs[row,:4][np.arange(4)!=bit])
                if key not in unique:
                    unique[key]=len(bases);fac=factor[row].copy();fac[bit]=1
                    bases.append(b[None,:]+np.einsum('igk,k->ig',a,fac))
                mapping.append(unique[key])
            baseline=np.stack(bases,axis=1)
            r=a[:,:,bit][:,None,:]/baseline
            yy=clean[:,None,:];den=1-r*r*variance
            T0=P.fsum_axis(yy*r*P.atanhc(r*math.sqrt(variance)))
            B0=P.fsum_axis(yy*r/den);C0=P.fsum_axis(yy*r*r/den)
            T0=T0[:,mapping];B0=B0[:,mapping];C0=C0[:,mapping]
            increment=a[:,:,bit][:,None,:]*relative[minus][None,:,:]
            A=P.fsum_axis(np.where(mask[:,None,:],increment,0.))
        else:
            r=W[None,:];den=1-r*r*variance
            Tbase=P.fsum_axis(clean*r*P.atanhc(r*math.sqrt(variance)))
            Bbase=P.fsum_axis(clean*r/den);Cbase=P.fsum_axis(clean*r*r/den)
            T0=np.broadcast_to(Tbase[:,None],(len(a),len(minus)))
            B0=np.broadcast_to(Bbase[:,None],T0.shape);C0=np.broadcast_to(Cbase[:,None],T0.shape)
            A=P.fsum_axis(np.where(mask[:,None,:],base[:,minus,:]*W[None,None,:],0.))
        result.append(dict(bit=bit,variance=variance,minus=minus,plus=np.array(plus),T0=T0,B0=B0,C0=C0,A=A))
    return result


def likelihood_details(a,b,W,variance,y,mask,mode='joint',deadline=math.inf,need_gradient=True):
    P.guard(deadline);a=np.asarray(a,float);b=np.asarray(b,float);W=np.asarray(W,float);y=np.asarray(y,float);mask=np.asarray(mask,bool)
    vv=np.asarray(variance,float);t=vv[0];u=vv[1:5];tau=vv[5]
    signs=np.array(list(itertools.product((-1.,1.),repeat=5 if mode=='joint' else 4)))
    if mode=='no_nuisance':signs=np.column_stack((signs,np.zeros(len(signs))))
    if mode=='poisson':signs=np.zeros((1,5))
    factor=1+signs[:,:4]*np.sqrt(u)
    base=b[None,None,:]+np.einsum('igk,zk->izg',a,factor)
    relative=1+signs[:,4,None]*math.sqrt(tau)*W[None,:];rates=base*relative[None,:,:]
    if not np.isfinite(rates).all() or not (rates>0).all():raise NumericalIncomplete('strictlypositive finite factorial rates')
    clean=np.where(mask,y,0.);lgamma=np.array([[math.lgamma(v+1) if m else 0. for v,m in zip(row,mm)] for row,mm in zip(clean,mask)])
    Ks=P.fsum_axis(np.where(mask[:,None,:],clean[:,None,:]*np.log(rates)-rates-lgamma[:,None,:],0.))
    Lambda=P.fsum_axis(np.where(mask[:,None,:],rates,0.));T=P.fsum_axis(clean)
    # Immutable P keeps ALLpositive Decimal p/p+20 and analytic exact0 unchanged.
    logP,dt,outer,post,numerics=P.patient_marginal(Ks,Lambda,T,float(t),deadline)
    result=dict(logP=logP,outer_posterior=outer,local_posterior=post,numerics=numerics,states=len(signs),rates=rates)
    if not need_gradient:return result
    statistics=pair_statistics(a,b,W,u,tau,mask,clean,signs,factor,base,relative,mode,deadline)
    patient_s=np.array([1.]) if t==0 else np.array([1-math.sqrt(t),1.,1+math.sqrt(t)])
    ga=np.zeros_like(a);gb=np.zeros_like(b);gW=np.zeros_like(W);dv=np.zeros(6);dv[0]=dt
    for node,s in enumerate(patient_s):
        P.guard(deadline);responsibility=outer[node]*post[node]
        rate_score=responsibility[:,:,None]*mask[:,None,:]*(clean[:,None,:]/rates-s)
        gb+=P.fsum_axis(np.moveaxis(rate_score*relative[None,:,:],2,0).reshape(len(b),-1))
        ga+=np.einsum('izg,zg,zk->igk',rate_score,relative,factor)
        gW+=np.sum(rate_score*base*(signs[:,4]*math.sqrt(tau))[None,:,None],axis=(0,1))
        for stat in statistics:
            Tnode=stat['T0']-s*stat['A'];Bnode=stat['B0']-s*stat['A']
            scores=.5*(Bnode*Tnode*P.tanhc(math.sqrt(stat['variance'])*Tnode)-stat['C0'])
            masses=post[node,:,stat['minus']].T+post[node,:,stat['plus']].T
            slot=stat['bit']+1 if stat['bit']<4 else 5
            # Same outer-node/pair accumulation order as immutable P.
            for pair in range(len(stat['minus'])):dv[slot]+=outer[node]*math.fsum(masses[:,pair]*scores[:,pair])
    if not all(np.isfinite(v).all() for v in (ga,gb,gW,dv)):raise NumericalIncomplete('nonfinite current posterior score')
    result.update(a_gradient=ga,b_gradient=gb,W_gradient=gW,variance_gradient=dv)
    return result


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
    def backward(ctx,gradient,info_gradient):return tuple(gradient*g for g in ctx.gradients)+(None,None,None,None)


def _objective(problem,unit,deadline,gradient):
    P.guard(deadline);setup=problem['parameters'];u=S.tensor(unit).requires_grad_(gradient)
    theta=S.tensor(setup['initial']).clone();ix=setup['active'];width=setup['upper']-setup['lower']
    theta[ix]=S.tensor(setup['lower'][ix])+S.tensor(width[ix])*u
    params=P.parameters(theta,problem);R=theta.sum()*0.;N=R;precisions=[];score_errors=[];log_errors=[]
    for frame in problem['frames']:
        P.guard(deadline);f=P.formation(frame,params,problem['D']);a=f[:,None,:]*params['V'][None,:,:];mu=params['b']+a.sum(2)
        R=R+(frame['weight']*(mu-frame['y']).square()).sum()
        if problem['mode']!='mean_only':
            if gradient:
                value,info=CountMarginal.apply(a,params['b'],params['W'],params['variance'],frame['y'],frame['mask'],problem['mode'],deadline)
                precision,score_error,log_error=map(float,info)
            else:
                detail=likelihood_details(a.numpy(),params['b'].numpy(),params['W'].numpy(),params['variance'].numpy(),frame['y'].numpy(),frame['mask'].numpy(),problem['mode'],deadline,False)
                value=S.tensor(detail['logP']);numeric=detail['numerics'];precision=numeric['precision'];score_error=numeric['score_agreement'];log_error=numeric['logP_agreement']
            N=N-value/(len(problem['frames'])*frame['N']);precisions.append(precision);score_errors.append(score_error);log_errors.append(log_error)
    unit_full=(theta-S.tensor(setup['lower']))/S.tensor(width);unit_initial=S.tensor((setup['initial']-setup['lower'])/width)
    pred=setup['predictive'];ridge=1e-4*(unit_full[pred]-unit_initial[pred]).square().mean();xi=setup['xi_indices']
    if problem['mode']=='joint' and len(xi):ridge=ridge+1e-4*(unit_full[xi]-unit_initial[xi]).square().mean()
    prior=.01*params['variance'].sum()/6;J=R/problem['Q']+N+ridge+prior
    answer=dict(u=np.asarray(unit,float).copy(),theta=theta.detach().numpy(),F=float(J.detach()),J=float(J.detach()),R=float(R.detach()),surrogate=float(J.detach()),root=None,
        diagnostics=dict(maximum_field_residual=0.,field_solve_used=False),gradient_computed=gradient,
        numerics=dict(maximum_Decimal_precision=max(precisions,default=0),maximum_score_agreement=max(score_errors,default=0),maximum_logP_agreement=max(log_errors,default=0),
            N=float(N.detach()),prediction_R_over_Q=float(R.detach())/problem['Q'],ridge=float(ridge.detach()),variance_prior=float(prior.detach())))
    if gradient:
        gR=torch.autograd.grad(R,u,retain_graph=True)[0];gJ=torch.autograd.grad(J,u)[0]
        if not all(bool(torch.isfinite(v).all()) for v in (gR,gJ)):raise NumericalIncomplete('finite complete fast native-program gradients')
        answer.update(g=gJ.detach().numpy(),g_J=gJ.detach().numpy(),g_R=gR.detach().numpy())
    if not all(np.isfinite(answer[k]) for k in ('J','R')):raise NumericalIncomplete('finite native-program objective')
    P.guard(deadline)
    return answer


def evaluate(problem,unit,deadline=math.inf):return _objective(problem,unit,deadline,True)

def evaluate_value(problem,unit,deadline=math.inf):
    with torch.no_grad():return _objective(problem,unit,deadline,False)


class FastBudget(B.Budget):
    """Full gradients for all FG/incumbent work; J-only for12 nonadopted probes."""
    def __init__(self,start,config,problem):
        self.problem=problem;super().__init__(start,config,lambda u,d:evaluate(problem,u,d))
    def run(self,problem,u,mode,stage,tau,active,role,qualification=False):
        self.check(qualification);self.calls+=1;index=self.calls
        try:
            deadline=self.deadline if qualification else self.learning_deadline
            answer=evaluate_value(self.problem,u,deadline) if role=='OBJECTIVE_J_PROBE' else self.evaluator(u,deadline)
            self.check(qualification)
        except Exception as error:
            self.failed+=1;self.receipts.append(dict(index=index,role=role,status='FAILED',reason=type(error).__name__+': '+str(error)));raise
        self.completed+=1;answer['evaluation']=index;answer['gamma']=0.
        self.receipts.append(dict(index=index,role=role,status='QUALIFIED',J=answer['J'],R=answer['R'],gradient_computed=answer['gradient_computed'],numerics=answer['numerics']))
        return answer


def fit(fields,config):
    start=time.monotonic();torch.set_num_threads(1);preflight=B.Budget(start,config,None);mode=config.get('mode','joint')
    if mode not in MODES or config.get('seed',405)!=405:raise ValueError('fixed native-program mode/seed405')
    panel=list(config['panel'])
    if not panel or len(set(panel))!=len(panel):raise ValueError('unique nonempty panel')
    try:
        P.guard(preflight.learning_deadline);bank,_=H.rows(fields);problem=P.prepare_problem(bank,fields,mode,preflight.learning_deadline)
        if len(panel)!=len(problem['mplus']):raise InvalidFittingSupport('source/panel dimensions')
        setup=problem['parameters'];active=setup['active'];u0=(setup['initial'][active]-setup['lower'][active])/(setup['upper'][active]-setup['lower'][active])
        budget=FastBudget(start,config,problem)
        selected,report,budget=B.solve(u0,lambda u,d:evaluate(problem,u,d),len(panel),start,config,budget=budget)
        if selected is None:return None,report
        budget.check(True);state=P.save_state(problem,selected,config,report);budget.check(True)
        state['meta']['numerical_backend']=VERSION
        state['meta']['probe_evaluation']='sameJ/precision/finite at all12 probes; no new-point gradient required; returnedincumbent gradient FULL'
        report.update(seconds=time.monotonic()-start,mode=mode,version=VERSION,active_parameter_count=len(active),initial_mean=state['meta']['initializer'],
            full_gradient_evaluations=sum(r.get('gradient_computed',False) for r in budget.receipts),value_only_probe_evaluations=sum(r.get('status')=='QUALIFIED' and r.get('gradient_computed') is False for r in budget.receipts))
        budget.check(True);return state,report
    except InvalidFittingSupport as error:return None,dict(status='INVALID_FITTING_SUPPORT',reason=str(error),panel=panel,source_mask_only=True,held_inputs_read=False,scientific_evidence=False)
    except (B.R5.BudgetExpired,NumericalIncomplete,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        status='OPTIMIZATION_INCOMPLETE_TIME' if isinstance(error,B.R5.BudgetExpired) else ('NUMERICAL_INCOMPLETE' if isinstance(error,NumericalIncomplete) else 'OPTIMIZATION_INCOMPLETE')
        return None,dict(status=status,reason=type(error).__name__+': '+str(error),seconds=time.monotonic()-start,scientific_evidence=False)
