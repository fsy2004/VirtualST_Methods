"""Independent V2.3 invented checker. SOURCE ONLY until parent admits exact pins.

Importing this file performs no numerical/model/data work. Parent owns process
identity, worker180 and OS2GiB/private3GiB supervision. No scientific inference
is made by PASS. All numerical arrays originate from formulas in this source.
"""
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODULE = 'work.research_hub_20261016.d407_kernel_response_v045'


def demand(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class UnitBudget:
    """Only small algebra. Public entry points retain their true budget checks."""
    def check(self, qualification=False, allocate=0):
        demand(allocate >= 0, 'negative allocation reservation')


def fixtures(np):
    fields = []
    for p in range(2):
        r = np.arange(36)[:, None]; g = np.arange(256)[None, :]
        y = ((r*(g % 3+1)+g+3*p) % 13).astype(float)
        mask = np.ones((36,256), bool)
        mask[:24,0] = False; mask[::3,1] = False
        if p == 0:
            mask[:,2] = False
        y[~mask] = np.nan
        fields.append(dict(case='INVENTED_DONOR_'+str(p),
            ids=tuple('p%d_%02d' % (p,i) for i in range(36)),
            rows=list(range(36*p,36*(p+1))), y=y, mask=mask,
            bank='INVENTED_MEMORY_ONLY'))
    r = np.arange(72, dtype=float)
    return fields, np.column_stack((np.sin(.37*r), np.cos(.19*r), r/72))


def nuisance_oracle(np, x, fields, gene, pooled=False, beta=None):
    """Explicit nuisance regression; never implementation centered Gram matrices.

    Simultaneous augmented least squares independently solves slope+intercepts.
    Fixing beta profiles only nuisance columns, providing objective and gradient.
    """
    xx=[]; yy=[]; ww=[]; groups=[]
    for p,f in enumerate(fields):
        take=np.flatnonzero(f['mask'][:,gene])
        xx.append(x[f['rows']][take]); yy.append(f['y'][take,gene])
        ww.extend([1/(len(fields)*int(f['mask'].sum()))]*len(take))
        groups.extend([p]*len(take))
    design=np.concatenate(xx); y=np.concatenate(yy); w=np.asarray(ww)
    group=np.asarray(groups); present=sorted(set(groups))
    nuisance=np.ones((len(y),1)) if pooled else np.column_stack([group==p for p in present]).astype(float)
    root=np.sqrt(w); lam=.01/fields[0]['y'].shape[1]; d=design.shape[1]
    if beta is None:
        full=np.column_stack((design,nuisance))
        ridge=np.zeros((d,full.shape[1])); ridge[:,:d]=math.sqrt(lam)*np.eye(d)
        sol=np.linalg.lstsq(np.vstack((root[:,None]*full,ridge)),
            np.r_[root*y,np.zeros(d)],rcond=None)[0]
        beta=sol[:d]; offset=sol[d:]
    else:
        offset=np.linalg.lstsq(root[:,None]*nuisance,root*(y-design@beta),rcond=None)[0]
    residual=design@beta+nuisance@offset-y
    return dict(beta=beta, alpha=float(offset.mean()),
        F=float(w@(residual**2)+lam*(beta@beta)),
        gradient=2*design.T@(w*residual)+2*lam*beta)


def independent_value(np, x, fields, B, pooled, tau):
    columns=[nuisance_oracle(np,x,fields,g,pooled,B[:,g]) for g in range(B.shape[1])]
    return dict(F=math.fsum(c['F'] for c in columns),
        J=math.fsum(c['F'] for c in columns)+tau*float(np.linalg.svd(B,compute_uv=False).sum()),
        alpha=np.array([c['alpha'] for c in columns]),
        gradient=np.column_stack([c['gradient'] for c in columns]))


def broadcast_kernel(np, local_x, weight_x, context_x, local_y, weight_y, context_y, bandwidth):
    """Tiny direct distance broadcast, independent of tiled dot-product solver."""
    distance=((local_x[:,None,:]-local_y[None,:,:])**2).sum(axis=2)
    context=float(((context_x-context_y)**2).sum())
    return float(weight_x@np.exp(-distance/(2*bandwidth[0]))@weight_y
                 *math.exp(-context/(2*bandwidth[1])))


class StreamTokens:
    """72-row lawful H shape, one generated row at a time; no full H broadcast."""
    shape=(72,2,197,768)
    dtype=None
    def __init__(self,np):
        self.np=np; self.dtype=np.dtype('float64')
    def __getitem__(self,row):
        np=self.np
        demand(isinstance(row,(int,np.integer)), 'fixture only admits streamed single-row access')
        role=np.arange(2)[:,None,None]; tok=np.arange(197)[None,:,None]
        channel=np.arange(768)[None,None,:]
        result=np.sin(.11*int(row)+.3*role+.07*tok+.17*(channel%11))
        result[:,0]=12345.  # CLS excluded everywhere
        return result


def fake_bank(np,fields):
    return SimpleNamespace(path='INVENTED_MEMORY_ONLY',
        data=dict(tokens=StreamTokens(np),weights=np.tile(np.arange(1,197,dtype=float),(72,1))),
        meta=dict(cases=[f['case'] for f in fields for _ in f['ids']],
                  ids=[s for f in fields for s in f['ids']]))


def expected_moments(np,bank,fields):
    """Independent streamed source-measure integrals, with scalar role RMS."""
    mass_by_row={r:1/(len(fields)*len(f['rows'])) for f in fields for r in f['rows']}
    means=[]; scales=[]; bands=[]
    for role in range(2):
        mean=np.zeros(768)
        for row,mass in mass_by_row.items():
            w=bank.data['weights'][row]; w=w/w.sum() if role==0 else np.full(196,1/196)
            mean+=mass*(w@bank.data['tokens'][row][role,1:])
        total=0.; summary_second=0.; summary_mean=np.zeros(768)
        for row,mass in mass_by_row.items():
            w=bank.data['weights'][row]; w=w/w.sum() if role==0 else np.full(196,1/196)
            x=bank.data['tokens'][row][role,1:]
            total+=mass*float(w@np.sum((x-mean)**2,axis=1))
            summary=w@x; summary_mean+=mass*summary; summary_second+=mass*float(summary@summary)
        scale=math.sqrt(total/768) if total>0 else 1.
        # E||X-X'||²=2 Var(X), context uses spot summaries, not token variance.
        bandwidth=max(1e-8,2*(total if role==0 else max(0.,summary_second-float(summary_mean@summary_mean)))/scale**2)
        means.append(mean); scales.append(scale); bands.append(bandwidth)
    return np.array(means),np.array(scales),np.array(bands)


def check_support(np,B,D,tau,gmin,points):
    """Subgradient definition, independent of a complementary-block algorithm."""
    if tau==0:
        demand(np.allclose(gmin,D,atol=1e-12),'tau0 full gradient')
        return
    Z=(gmin-D)/tau
    norm=float(np.linalg.svd(B,compute_uv=False).sum())
    demand(np.linalg.norm(Z,ord=2)<=1+1e-10,'dual spectral unit ball')
    demand(abs(float((Z*B).sum())-norm)<=1e-10*max(1,norm),'support equality')
    for C in points:
        right=norm+float((Z*(C-B)).sum())
        demand(float(np.linalg.svd(C,compute_uv=False).sum())>=right-1e-10,'nuclear supporting hyperplane')


def algebra_checks(np,M):
    fields,x=fixtures(np); budget=UnitBudget(); rng=np.random.default_rng(907)
    B=rng.normal(size=(3,256))*.03; zero=np.zeros_like(B)
    fe=M.prepare_problem(x,fields,False,budget)
    D0=M.smooth(fe,zero)[1]; tau=.01*float(np.linalg.norm(D0,ord=2))
    for pooled in (False,True):
        problem=M.prepare_problem(x,fields,pooled,budget)
        truth=independent_value(np,x,fields,B,pooled,tau)
        J,F,D=M.objective(problem,B,tau)
        demand(np.allclose((J,F),(truth['J'],truth['F']),rtol=1e-11,atol=1e-12),'native weighted profiled objective')
        demand(np.allclose(D,truth['gradient'],rtol=1e-10,atol=1e-11),'gradient explicit nuisance oracle')
        for index in ((0,0),(1,2),(2,255)):
            plus=B.copy();minus=B.copy();h=1e-5;plus[index]+=h;minus[index]-=h
            fd=(M.smooth(problem,plus)[0]-M.smooth(problem,minus)[0])/(2*h)
            demand(math.isclose(fd,D[index],rel_tol=1e-7,abs_tol=1e-8),'independent finite difference smooth gradient')
        report={}; solved=M.solve(problem,0.,True,budget,report)
        solvedB,alpha=solved['B'],solved['alpha']
        expected=[nuisance_oracle(np,x,fields,g,pooled) for g in range(256)]
        demand(np.allclose(solvedB,np.column_stack([t['beta'] for t in expected]),rtol=1e-8,atol=1e-9),'tau0 SPD versus augmented primal least squares')
        demand(np.allclose(alpha,[t['alpha'] for t in expected],rtol=1e-10,atol=1e-10),'FE equal-supported or pooled entry-weighted intercept')
        # Explicit independent probe values, never use implementation objective as oracle.
        saved=M.objective(problem,solvedB,0.)
        for k in range(12):
            proposed=solvedB-256*2.**(-k)*saved[2]
            probe=independent_value(np,x,fields,proposed,pooled,0.)
            demand(math.isclose(M.objective(problem,proposed,0.)[0],probe['J'],rel_tol=1e-11,abs_tol=1e-11),'all12 full unnormalized native-panel probes')
    # rho0 is a real empty design, not a failed SVD/min-eigenvalue operation.
    for pooled in (False,True):
        empty=np.empty((72,0)); problem=M.prepare_problem(empty,fields,pooled,budget)
        result=M.solve(problem,0.,True,budget,{})
        B0,s,alpha=result['B'],result['s'],result['alpha']
        demand(B0.shape==(0,256) and s.size==0,'rho0 legal empty operator')
        truth=independent_value(np,empty,fields,B0,pooled,0.)
        demand(np.allclose(alpha,truth['alpha'],atol=1e-11),'rho0 native intercept')
    return ['explicit_nuisance_augmented_LS_all256_FE_pooled','ALL_panel_Np_entry_weights_observed_zeros',
            'lambda_0p01_over_G','smooth_independent_finite_difference','tau0_primal_SPD',
            'rho0_intercept_only','independent_all12_panel_gradient_probe_values']


def nonsmooth_checks(np,M):
    rng=np.random.default_rng(177); points=[rng.normal(size=(3,4)) for _ in range(4)]
    # Analytic diagonal cases have independently known scalar derivatives.
    for entries,tau,expected in (
        ([.2,-3.,.8],1.,[0.,-2.,0.]),
        ([.2,-3.,.8],0.,[.2,-3.,.8])):
        D=np.zeros((3,4));D[:,:3]=np.diag(entries)
        U=np.empty((3,0));V=np.empty((4,0));s=np.empty(0)
        g,cert=M.minnorm_subgradient(D,tau,U,s,V)
        want=np.zeros((3,4));want[:,:3]=np.diag(expected)
        demand(np.allclose(g,want,atol=1e-12),'rank0 scalar soft-threshold analytic minnorm')
        check_support(np,np.zeros((3,4)),D,tau,g,points)
    U=np.eye(3)[:,:1];V=np.eye(4)[:,:1];s=np.array([2.])
    B=(U*s)@V.T;D=np.zeros((3,4));D[0,0]=-.4;D[0,2]=.7;D[2,0]=-.3;D[1,1]=2.;D[2,2]=-.2
    g,cert=M.minnorm_subgradient(D,1.,U,s,V)
    expected=D.copy();expected[0,0]+=.9999999999999999;expected[1,1]=1.;expected[2,2]=0.
    demand(np.allclose(g,expected,atol=1e-12),'mixedrank tangent fixed/complement projected analytic solution')
    check_support(np,B,D,1.,g,points)
    # An independent feasible W family demonstrates min norm, without copying
    # the implementation's projection algorithm as an oracle.
    best=float((g*g).sum())
    for a,b in ((-1.,0.),(0.,0.),(.4,-.7),(1.,1.)):
        Z=np.zeros((3,4));Z[0,0]=1.;Z[1,1]=a;Z[2,2]=b
        demand(float(((D+Z)**2).sum())>=best-1e-12,'analytic feasible subgradient min norm')
    # Actual tiny positive singular value cannot be relabelled numerical zero.
    tiny=np.array([1e-18]); u=np.ones((1,1));v=np.ones((1,1));d=np.zeros((1,1))
    g,_=M.minnorm_subgradient(d,1.,u,tiny,v)
    demand(g.shape==(1,1) and g[0,0]==1.,'strictly positive tiny singular value retains derivative')
    # Prox analytic diagonal solution, including positive mode near threshold.
    initial=np.diag([3.,1.+2e-12,.5]); D=np.zeros((3,3))
    B,U,s,V=M.proximal(initial,D,1.,1.)
    demand(len(s)==2 and np.all(s>0),'prox retains EVERY strictly positive subtraction')
    demand(np.allclose(B,np.diag([2.,2e-12,0.]),rtol=2e-4,atol=1e-15),'prox independent diagonal closed form')
    demand(np.allclose(B,(U*s)@V.T,atol=1e-15),'typed factors actual accepted reconstruction')
    # Nuclear supporting inequality remains true after orthogonal coordinate change.
    left=np.linalg.qr(rng.normal(size=(3,3)))[0];right=np.linalg.qr(rng.normal(size=(4,4)))[0]
    U=left[:,:1];V=right[:,:1];s=np.array([2.]);B=(U*s)@V.T
    D=rng.normal(size=(3,4));g,_=M.minnorm_subgradient(D,.7,U,s,V)
    check_support(np,B,D,.7,g,points)
    return ['rank0_tau0_mixedrank_analytic_minnorm','orthogonal_block_minimum_norm',
            'nuclear_supporting_inequality_rotated','tiny_positive_not_rank0','prox_strict_positive_factor_state']


def kernel_checks(np,M):
    budget=UnitBudget(); diagnostic={'maximum_negative_distance_clamp':0.}; rng=np.random.default_rng(83)
    # Three actual support patches, padded with zero-mass patches to source shape.
    x=np.zeros((196,768)); y=np.zeros_like(x)
    x[:3]=rng.normal(size=(3,768))*.02;y[:3]=rng.normal(size=(3,768))*.03
    w=np.zeros(196);v=np.zeros(196);w[:3]=[.2,.3,.5];v[:3]=[.1,.7,.2]
    c=rng.normal(size=768)*.01;d=rng.normal(size=768)*.02;band=np.array([1.3,.8])
    def call(a,wa,ca,b,wb,cb):
        return M.spot_kernel(a,(a*a).sum(axis=1),wa,ca,b,(b*b).sum(axis=1),wb,cb,band,budget,diagnostic)
    expected=broadcast_kernel(np,x[:3],w[:3],c,y[:3],v[:3],d,band)
    demand(math.isclose(call(x,w,c,y,v,d),expected,rel_tol=1e-11,abs_tol=1e-12),'tiled dot distance versus independent tiny broadcast')
    self_expected=broadcast_kernel(np,x[:3],w[:3],c,x[:3],w[:3],c,band)
    demand(self_expected<.999 and math.isclose(call(x,w,c,x,w,c),self_expected,rel_tol=1e-11),'self diagonal is actual distribution cross sum, not1')
    order=np.roll(np.arange(196),39);other=np.arange(196)[::-1];channels=np.arange(768)[::-1]
    demand(math.isclose(call(x[order][:,channels],w[order],c[channels],y[other][:,channels],v[other],d[channels]),expected,rel_tol=1e-11),'independent role token permutations and all768 channel permutation')
    # Every channel contributes to a single independently known norm, then the
    # formerly vulnerable final coordinate is perturbed separately.
    one=np.zeros((196,768));two=np.zeros_like(one);mass=np.zeros(196);mass[0]=1.
    two[0]=np.arange(1,769)/(768*math.sqrt(768))
    got=call(one,mass,np.zeros(768),two,mass,np.zeros(768))
    demand(math.isclose(got,math.exp(-float(two[0]@two[0])/(2*band[0])),rel_tol=1e-11,abs_tol=1e-20),'all768 directions retained without random projection')
    two[0]=0.;two[0,767]=1.
    demand(math.isclose(call(one,mass,np.zeros(768),two,mass,np.zeros(768)),math.exp(-1/(2*band[0])),rel_tol=1e-11),'last768 coordinate retained')
    arrays=[(x,w,c),(y,v,d),(one,mass,np.zeros(768))]
    K=np.array([[call(*a,*b) for b in arrays] for a in arrays])
    demand(np.allclose(K,K.T,atol=1e-12) and np.linalg.eigvalsh(K).min()>-1e-10,'full tiny distribution kernel PSD')
    return ['tiled_kernel_direct_broadcast_oracle','distribution_selfdiag_not1',
            'independent_role_permutation','all768_no_projection','full_kernel_PSD']


def span_checks(np,M):
    # Isolated eigensystem seam, no duplicated implementation eigencut oracle.
    matrices=(np.diag([2.,1e-13,0.]),np.zeros((3,3)),np.diag([1.,.2,-1e-6]))
    for index,K in enumerate(matrices):
        arrays={}
        diagnostic={'maximum_negative_distance_clamp':0.}
        if index==2:
            try:
                M.eigen_span(K,arrays,diagnostic)
            except M.Incomplete:
                pass
            else:
                raise AssertionError('material negative kernel eigenvalue must fail')
            continue
        z=M.eigen_span(K,arrays,diagnostic)
        if index==0:
            demand(z.shape==(3,1),'declared numerical eigenspan cutoff')
            demand(math.isclose(diagnostic['excluded_positive_trace'],1e-13,rel_tol=1e-12),'genuine small positive excluded trace is approximation')
            demand(np.allclose(z@z.T,np.diag([2.,0.,0.]),atol=1e-15),'Psi is QsqrtLambda, not Q')
            demand(math.isclose(diagnostic['query_amplification'],1/math.sqrt(2),rel_tol=1e-12),'query inverse-sqrt conditioning')
        else:
            demand(z.shape==(3,0) and diagnostic['query_amplification']=='not_applicable','rho0 legal source span')
    return ['numerical_span_QsqrtLambda','rho0_no_fake_inverse','negative_eigenvalue_fail','small_positive_exclusion_is_approximation']


def preprocess_checks(np,M):
    fields,_=fixtures(np);bank=fake_bank(np,fields)
    expected=expected_moments(np,bank,fields)
    actual=M.preprocess(bank,fields,UnitBudget())
    for key,want in zip(('role_mean','role_scale','bandwidth_squared'),expected):
        demand(np.allclose(actual[key],want,rtol=1e-10,atol=1e-10),'independent source moments '+key)
    # The scalar scale must not silently whiten individual channels.
    demand(actual['role_scale'].shape==(2,),'one scalar RMS per role')
    t=bank.data['tokens'][71]
    demand(np.allclose(actual['source_local'][71],(t[0,1:]-expected[0][0])/expected[1][0],rtol=1e-12,atol=1e-12),'all768 exact standardized patch coordinates')
    demand(np.allclose(actual['source_context'][71],(t[1,1:].mean(0)-expected[0][1])/expected[1][1],rtol=1e-12,atol=1e-12),'uniform context196 summary')
    return bank,fields,actual,['streamed_H_fixture_no_full_broadcast','source_scalar_RMS_native_role_bandwidth','CLS_excluded_uniform_context']


def solver_transaction_checks(np,M):
    G=256;A=np.tile(.5*np.eye(2),(G,1,1));t=np.zeros((2,G))
    def problem(target):
        return dict(A=A,t=target,constant=2.,ridge=.01/G,
            anchors=[[(np.zeros(2),0.)] for _ in range(G)],support=[2]*G,
            z=np.zeros((2,2)),y=np.zeros((2,G)),mask=np.ones((2,G),bool),weights=np.full(2,1/(2*G)))
    # One diagonal proximal step has a closed-form global solution.
    t[0,0]=.75;t[1,1]=.25;p=problem(t);report={}
    result=M.solve(p,.1,False,UnitBudget(),report)
    want=np.zeros((2,G));want[0,0]=1.4;want[1,1]=.4
    demand(np.allclose(result['B'],want,atol=1e-12),'one-step analytic convex nuclear solution')
    demand(report['accepted_steps']==1,'one accepted nonzero proximal update')
    oldF=2.;newF=2.+.5*float((want*want).sum())-2*float((want*t).sum())
    D0=-2*t;delta=want
    demand(newF<=oldF+float((D0*delta).sum())+.5*float((delta*delta).sum())+1e-12,'analytic full smooth majorization')
    demand(all(b['J']<=a['J']+1e-12 for a,b in zip(report['trace'],report['trace'][1:])),'complete objective monotone commits')
    # More than twelve TOTAL proposals is lawful: cap applies BETWEEN commits.
    slow=problem(t);slow['A']=A.copy();slow['A'][:,1,1]=.1
    slowreport={};proposal_groups={};last_trial=[0];original_prox=M.proximal
    def count_prox(*args,**kwargs):
        trial=slowreport.get('numerical_trials',0)
        if trial>last_trial[0]:
            group=slowreport['accepted_steps'];proposal_groups[group]=proposal_groups.get(group,0)+1;last_trial[0]=trial
        return original_prox(*args,**kwargs)
    with patch.object(M,'proximal',side_effect=count_prox):
        slowresult=M.solve(slow,.1,False,UnitBudget(),slowreport)
    demand(slowreport['numerical_trials']>12 and sum(proposal_groups.values())==slowreport['numerical_trials'],'cumulative proposals may exceed12; independent returned count')
    demand(max(proposal_groups.values())==slowreport['maximum_trials_between_commits']<=12,'independent per-commit trial cap and summary')
    demand(slowreport['accepted_steps']<=100,'100 accepted maximum retained')
    demand(abs(slowresult['B'][0,0]-1.4)<1e-8 and abs(slowresult['B'][1,1]-2.)<1e-3,'slow convex solution analytic coefficients within mapping tolerance')
    # Near-kink stationarity: nonzero minnorm while raw gradient is large.
    t=np.zeros((2,G));t[0,0]=.5000005;t[1,1]=.1;p=problem(t);report={};seen=[]
    original=M.objective
    def observe(problem,B,tau):
        seen.append(B.copy());return original(problem,B,tau)
    with patch.object(M,'objective',side_effect=observe):
        result=M.solve(p,1.,False,UnitBudget(),report)
    B=result['B'];direction=np.zeros((2,G));direction[0,0]=-1e-6
    demand(report['accepted_steps']==0 and not B.any(),'stationary initializer no fake commits')
    demand(len(report['probes'])==12,'exactly12 full-objective probes')
    for k,(receipt,probeB) in enumerate(zip(report['probes'],seen[-12:])):
        step=G*2.**(-k);candidate=B-step*direction
        demand(np.allclose(probeB,candidate,rtol=1e-9,atol=1e-13),'actual full minnorm unnormalized probe direction')
        # Independent diagonal nuclear norm is absolute diagonal sum here.
        J=2.+.5*float((candidate*candidate).sum())-2*float((candidate*t).sum())+abs(candidate[0,0])
        demand(receipt['step']==step and math.isclose(receipt['J'],J,rel_tol=1e-12,abs_tol=1e-12),'12 retained exact independent probe objectives')
    # Invalid proposals never replace accepted initializer; twelve is hard cap.
    badB=np.zeros((2,G));badB[0,0]=1e5
    badU=np.eye(2)[:,:1];badV=np.eye(G)[:,:1];bads=np.array([1e5]);receipt={};calls=[0]
    def invalid(*args):
        calls[0]+=1;return badB.copy(),badU.copy(),bads.copy(),badV.copy()
    # mapping_residual first calls proximal; exclude that one from trial count.
    with patch.object(M,'mapping_residual',return_value=1.),patch.object(M,'proximal',side_effect=invalid):
        try:
            M.solve(problem(t),1.,False,UnitBudget(),receipt)
        except M.Incomplete:
            pass
        else:
            raise AssertionError('invalid majorization must fail')
    demand(calls[0]==12 and receipt['accepted_steps']==0 and receipt['maximum_trials_between_commits']==12,'12 rejected proposals no partial commit')
    class Cancel:
        def check(self,*args,**kwargs):
            raise M.Incomplete('INVENTED_CANCELLED')
    receipt={}
    try:
        M.solve(problem(t),1.,False,Cancel(),receipt)
    except M.Incomplete:
        pass
    else:
        raise AssertionError('cancel must not return model')
    demand(receipt['accepted_steps']==0,'cancel preserves zero accepted state')
    # A late column failure cannot commit earlier solved columns.
    original_cholesky=np.linalg.cholesky;count=[0];receipt={}
    def late_cholesky(*args,**kwargs):
        count[0]+=1
        if count[0]==5:
            raise np.linalg.LinAlgError('INVENTED_LATE_COLUMN_FAILURE')
        return original_cholesky(*args,**kwargs)
    with patch.object(np.linalg,'cholesky',side_effect=late_cholesky):
        try:
            M.solve(problem(t),0.,True,UnitBudget(),receipt)
        except np.linalg.LinAlgError:
            pass
        else:
            raise AssertionError('late SPD failure must not return partial model')
    demand(count[0]==5 and receipt['accepted_steps']==0,'all256 SPD columns form one atomic commit')
    return ['prox_analytic_global_solution_majorization_monotone',
            'full_minnorm_all12_native_panel_probes_not_smooth_direction',
            'twelve_rejected_proposals_atomic','cumulative_trials_over12_per_commit_cap_independent_counter',
            'cancel_no_qualified_partial_state','late_SPD_column_atomic_failure']


def common_tau_routing_checks(np,M):
    """Isolated routing with no fitted/published model; real solve checked above."""
    fields,z=fixtures(np); bank=fake_bank(np,fields); budget=UnitBudget()
    fe=M.prepare_problem(z,fields,False,budget); pooled=M.prepare_problem(z,fields,True,budget)
    expected=.01*float(np.linalg.norm(independent_value(np,z,fields,np.zeros((3,256)),False,0.)['gradient'],2))
    pooled_tau=.01*float(np.linalg.norm(independent_value(np,z,fields,np.zeros((3,256)),True,0.)['gradient'],2))
    demand(abs(expected-pooled_tau)>1e-7,'fixture discriminates shared FE tau from pooled tau')
    calls=[]
    def record(problem,tau,exact,budget,report):
        calls.append((tau,exact,problem['t'].copy()))
        return dict(B=np.zeros((3,256)),U=np.empty((3,0)),s=np.empty(0),V=np.empty((256,0)),
                    alpha=np.zeros(256),supported_patient_counts=np.ones(256,dtype=np.int64))
    real_sha=M.H.sha
    def safe_sha(path):
        return 'INVENTED_BANK_SHA' if str(path)=='INVENTED_MEMORY_ONLY' else real_sha(path)
    with patch.object(M.H,'rows',return_value=(bank,[])),patch.object(M.H,'sha',side_effect=safe_sha),\
         patch.object(M,'preprocess',return_value={}),patch.object(M,'kernel_matrix',return_value=z),\
         patch.object(M,'solve',side_effect=record),patch.object(M,'save_state',return_value={'status':'MOCK_ISOLATED_NO_PUBLICATION'}):
        for mode in ('C','G','P','C0'):
            _,report=M.fit(fields,dict(mode=mode,panel=['invented_gene_%03d'%g for g in range(256)],state_path='INVENTED_NOT_WRITTEN'))
            demand(report['status']=='QUALIFIED','isolated mode routing completes')
    for (tau,exact,target),mode in zip(calls,('C','G','P','C0')):
        demand(math.isclose(tau,expected if mode in ('C','P') else 0.,rel_tol=1e-12,abs_tol=1e-12),'ONE common source FE tau for both nuclear modes')
        demand(exact==(mode in ('G','C0')),'tau0 cold SPD routing')
        demand(np.allclose(target,(pooled if mode in ('P','C0') else fe)['t'],atol=1e-12),'FE removal routes correct independently masked problem')
    return ['isolated_all_four_modes_common_FE_tau_C_P','C0_pooled_tau0_same_span','no_mocked_result_is_numerical_qualification_evidence']


def public_checks(np,M,out):
    fields,_=fixtures(np);bank=fake_bank(np,fields)
    panel=['invented_gene_%03d'%g for g in range(256)]
    config=dict(mode='G',panel=panel,state_path=str(out/'invented_G.npz'))
    actual_sha=M.H.sha
    def safe_sha(path):
        return 'INVENTED_BANK_SHA' if str(path)=='INVENTED_MEMORY_ONLY' else actual_sha(path)
    with patch.object(M.H,'rows',return_value=(bank,[])),patch.object(M.H,'sha',side_effect=safe_sha):
        state,report=M.fit(fields,config)
    demand(state is not None and report['status']=='QUALIFIED','public full72 source/all256 fit-save must qualify')
    demand(report['accepted_steps'] in (0,1),'atomic full256 SPD commit')
    loaded=M.load_state(config['state_path'])
    for name,value in state['arrays'].items():
        demand(np.array_equal(value,loaded['arrays'][name]),'saved/reloaded exact numerical array '+name)
    a=loaded['arrays'];z=a['kernel_Q']*np.sqrt(a['kernel_lambda']);B=a['B']
    oracle=independent_value(np,z,fields,B,False,0.)
    demand(math.isclose(report['J'],oracle['J'],rel_tol=1e-10,abs_tol=1e-10),'public final J explicit nuisance objective')
    demand(np.allclose(a['alpha'],oracle['alpha'],rtol=1e-10,atol=1e-10),'public native FE final anchor')
    for k,probe in enumerate(report['probes']):
        candidate=B-256*2.**(-k)*oracle['gradient']
        truth=independent_value(np,z,fields,candidate,False,0.)
        demand(math.isclose(probe['J'],truth['J'],rel_tol=1e-10,abs_tol=1e-10),'public saved full12 independent objective probes')
    occupied=out/'existing_unknown.npz';occupied.write_bytes(b'INVENTED_UNKNOWN_PRESERVE')
    try:
        M.save_state(loaded,occupied)
    except M.Incomplete:
        pass
    else:
        raise AssertionError('existing archive destination must fail')
    demand(occupied.read_bytes()==b'INVENTED_UNKNOWN_PRESERVE','unknown existing bytes preserved')
    # Full lawful ROI36 new H, generated one row at a time into final array only.
    tokens=np.empty((36,2,197,768),dtype=float)
    for r in range(36):
        tokens[r]=bank.data['tokens'][r]+.025
    weights=bank.data['weights'][:36].copy();ids=tuple('NEW_QUERY_%02d'%r for r in range(36))
    field=M.make_Hfield(roi_id='NEW_INVENTED_ROI36',ids=ids,complete_ids=ids,
        tokens=tokens,weights=weights,encoding=state['meta']['encoding_contract'])
    try:
        M.predict_Hfield(loaded,replace(field,tokens_sha256='INVENTED_WRONG_HASH'))
    except M.Incomplete:
        pass
    else:
        raise AssertionError('query payload hash mismatch must fail before kernel use')
    no=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('new-H query touched source bank/RNA/fitting'))
    output=out/'newH_prediction.npy';start=time.monotonic()
    with patch.object(M,'fit',side_effect=no),patch.object(M.H,'rows',side_effect=no):
        prediction=M.predict_Hfield(config['state_path'],field,output_path=output)
    query_seconds=time.monotonic()-start
    demand(query_seconds<=30. and prediction.shape==(36,256) and np.isfinite(prediction).all() and (prediction>=0).all(),'complete newH query publication within30s')
    demand(np.array_equal(prediction,np.load(output,allow_pickle=False)),'exclusive published prediction exact bytes')
    demand(loaded['meta']['bank_sha256']=='INVENTED_BANK_SHA' and loaded['meta']['source_cases']==[f['case'] for f in fields],'source provenance roundtrip')
    # Deadline/OS failure is exclusive, preserves the qualified model already saved.
    before=sha(config['state_path'])
    with patch.object(M.H,'rows',return_value=(bank,[])),patch.object(M.H,'sha',side_effect=safe_sha),\
         patch.object(M.Budget,'check',side_effect=M.Incomplete('INVENTED_DEADLINE')):
        failed,receipt=M.fit(fields,dict(config,state_path=str(out/'never_published.npz')))
    demand(failed is None and receipt['status']=='INCOMPLETE' and 'INVENTED_DEADLINE' in receipt['reason'],'entry deadline never qualified')
    demand(sha(config['state_path'])==before,'failed attempt preserves previous published state')
    with patch.object(M.H,'rows',return_value=(bank,[])),patch.object(M.H,'sha',side_effect=safe_sha),\
         patch.object(M.psutil,'virtual_memory',return_value=SimpleNamespace(available=1024**3)):
        failed,receipt=M.fit(fields,dict(config,state_path=str(out/'never_OS_published.npz')))
    demand(failed is None and receipt['status']=='INCOMPLETE' and '2GiB' in receipt['reason'],'OS reserve failure never qualifies')
    # Inject expiry immediately after hardlink publication: bytes must remain,
    # while the sidecar must be INCOMPLETE and load must reject it.
    class LateBudget:
        def __init__(self):
            self.armed=False
        def check(self,*args,**kwargs):
            if self.armed:
                raise M.Incomplete('INVENTED_POSTPUBLICATION_EXPIRY')
        def summary(self):
            return dict(seconds=0.,peak_private_bytes=0,minimum_OS_available_bytes=None)
    bad=out/'failed_publication.npz'
    late=LateBudget();original_link=M.os.link
    def link_then_expire(*args,**kwargs):
        original_link(*args,**kwargs);late.armed=True
    with patch.object(M.os,'link',side_effect=link_then_expire):
        try:
            M.save_state(loaded,bad,budget=late)
        except M.Incomplete:
            pass
        else:
            raise AssertionError('late save deadline must fail')
    demand(bad.exists() and bad.stat().st_size>0,'failed publication bytes preserved')
    try:
        M.load_state(bad)
    except M.Incomplete:
        pass
    else:
        raise AssertionError('INCOMPLETE publication must never load')
    # Exact OUTER fit seam: publication returns success, THEN outer budget fails.
    # Reuse accepted invented arrays; no hidden second kernel/optimizer run.
    fitlate=LateBudget();original_save=M.save_state
    preprocessing={k:v for k,v in a.items() if k.startswith('source_') or k.startswith('role_') or k=='bandwidth_squared'}
    def span_reuse(arrays,*args):
        arrays.update({k:v for k,v in a.items() if k.startswith('kernel_')});return z
    def solve_reuse(problem,tau,exact,budget,report):
        return {k:a[k] for k in ('B','U','s','V','alpha','supported_patient_counts')}
    def save_then_arm(state,path,budget=None):
        evidence=original_save(state,path,budget);fitlate.armed=True;return evidence
    outerfit=out/'outer_fit_expiry.npz'
    with patch.object(M,'Budget',return_value=fitlate),patch.object(M.H,'rows',return_value=(bank,[])),\
         patch.object(M.H,'sha',side_effect=safe_sha),patch.object(M,'preprocess',return_value=preprocessing),\
         patch.object(M,'kernel_matrix',side_effect=span_reuse),patch.object(M,'solve',side_effect=solve_reuse),\
         patch.object(M,'save_state',side_effect=save_then_arm):
        failed,receipt=M.fit(fields,dict(config,state_path=str(outerfit)))
    demand(failed is None and receipt['status']=='INCOMPLETE' and outerfit.exists(),'OUTER fit expiry no predictor, archive preserved')
    fitseal=json.loads(Path(receipt['publication_evidence']['receipt']).read_text(encoding='utf-8'))
    demand(fitseal['status']=='INCOMPLETE','OUTER fit expiry revokes own qualified sidecar')
    try:
        M.load_state(outerfit)
    except M.Incomplete:
        pass
    else:
        raise AssertionError('OUTER failed fit must never load')
    # Exact OUTER query seam after publish_prediction returns. Array is retained
    # as failed evidence; downstream consumers must reject its INCOMPLETE seal.
    querylate=LateBudget();original_publish=M.publish_prediction;queryevidence=[]
    def publish_then_arm(value,path,budget):
        evidence=original_publish(value,path,budget);queryevidence.append(evidence);querylate.armed=True;return evidence
    outerquery=out/'outer_query_expiry.npy'
    with patch.object(M,'_predict_Hfield',return_value=prediction),patch.object(M,'publish_prediction',side_effect=publish_then_arm):
        try:
            M.predict_Hfield(loaded,field,output_path=outerquery,_budget=querylate)
        except M.Incomplete:
            pass
        else:
            raise AssertionError('OUTER query expiry must not return prediction')
    demand(outerquery.exists() and queryevidence,'OUTER query failed bytes preserved')
    queryseal=json.loads(Path(queryevidence[0]['receipt']).read_text(encoding='utf-8'))
    demand(queryseal['status']=='INCOMPLETE','OUTER query expiry revokes qualified prediction seal')
    return dict(checks=['public72_source256genes_fit_save_reload','public_final_objective_anchor_independent',
        'public_all12_saved_probes_independent','exclusive_unknown_preserved','new_H_ROI36_no_RNA','query_provenance_hash_rejected',
        'complete_query30_publication','source_provenance_roundtrip','deadline_no_qualified_state','OSreserve_no_qualification',
        'failed_publication_bytes_preserved_and_unloadable','outer_fit_returned_publication_then_deadline_revokes',
        'outer_query_returned_publication_then_deadline_revokes'],query_seconds=query_seconds,
        fit_seconds=report.get('seconds'),active_rho=int(B.shape[0]))


def perform(outputdir,source_pins):
    """Parent must admit exact checker/source pins and supervise this direct call.

    Required pins map repository-relative paths to SHA256. Exact model, this
    checker, frozen whole math, challenge, Hfield and loader must all be pinned.
    No CLI/automatic execution is offered. Parent verifies the exclusive private
    runtime directory under work/ is outside Git tracking before calling this.
    """
    required={'work/research_hub_20261016/d407_kernel_response_check_v045.py',
        'work/research_hub_20261016/d407_kernel_response_v045.py',
        'work/research_hub_20261016/d407_whole_learning_v045.md',
        'work/research_hub_20261016/d407_kernel_response_challenge_v045.md',
        'work/research_hub_20261016/d407_encoded_Hfield_v045.py',
        'work/research_hub_20261016/d407_whole_histology_v043d.py'}
    demand(required<=set(source_pins),'complete parent source closure pins')
    for relative,expected in source_pins.items():
        path=(ROOT/relative).resolve()
        demand(path.is_relative_to(ROOT) and sha(path)==expected,'admitted exact source pin '+relative)
    out=Path(outputdir).resolve()
    demand(out.is_relative_to(ROOT/'work') and not out.exists(),'exclusive parent-admitted private invented output under work')
    out.mkdir(parents=True);start=time.monotonic()
    receipt=dict(status='RUNNING',scope='INVENTED_ONLY_NO_SCIENTIFIC_GAIN',source_pins=source_pins,
                 real_data_reads=0,checks=[],worker_seconds_limit=180,query_seconds_limit=30)
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits
        demand('torch' not in sys.modules,'fresh checker no Torch preload')
        M=importlib.import_module(MODULE)
        demand('torch' not in sys.modules,'new source closure imports no Torch')
        with threadpool_limits(limits=1):
            receipt['checks']+=kernel_checks(np,M)
            receipt['checks']+=span_checks(np,M)
            receipt['checks']+=algebra_checks(np,M)
            receipt['checks']+=nonsmooth_checks(np,M)
            receipt['checks']+=solver_transaction_checks(np,M)
            receipt['checks']+=common_tau_routing_checks(np,M)
            bank,fields,arrays,checks=preprocess_checks(np,M)
            receipt['checks']+=checks
            del bank,fields,arrays
            public=public_checks(np,M,out);receipt['checks']+=public.pop('checks');receipt['public']=public
        demand(time.monotonic()-start<=180.,'checker180s total')
        for relative,expected in source_pins.items():
            demand(sha(ROOT/relative)==expected,'source immutable during check '+relative)
        receipt['status']='PASS'
    except BaseException as error:
        receipt.update(status='FAIL',error=type(error).__name__+': '+str(error))
    receipt['seconds']=time.monotonic()-start
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf-8')
    return receipt
