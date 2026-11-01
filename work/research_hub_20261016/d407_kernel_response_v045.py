"""V045 full distribution-kernel multigene response, frozen mathematics V2.3.

Source construction only: no data/model reads or numerical execution on import.
Every mode cold-builds the complete kernel within its own fit transaction.
"""
import json
import math
import os
from pathlib import Path
import time
import uuid
import zipfile
import numpy as np
import psutil
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from work.research_hub_20261016 import d407_encoded_Hfield_v045 as E

H = E.H
HField = E.HField
make_Hfield = E.make_Hfield
SCHEMA = 'd407.kernel_response.v045.V2.3'
CONTRACT_SHA256 = '473357357d22e929bd2e8eec72fd9a15056b0c5a25c0e65eda4704328af481d5'
CHALLENGE_SHA256 = 'ab56f2eac8762819e5cbd35c1d0b5539948bb2ae8dda9168901fb012c1f45b2b'
MODES = ('C', 'G', 'P', 'C0')
GENES, SOURCES, TOL = 256, 72, 1e-10


class Incomplete(RuntimeError):
    """No qualified predictor escapes a failed transaction."""


def require(ok, message):
    if not ok:
        raise Incomplete(message)


def array_sha(x):
    return E.array_sha(x)


class Budget:
    def __init__(self, seconds=240., reserve=30.):
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.learning_deadline = self.deadline - reserve
        self.process = psutil.Process()
        self.peak_private = 0
        self.minimum_available = None

    def check(self, qualification=False, allocate=0):
        require(time.monotonic() < (self.deadline if qualification else self.learning_deadline), 'TIME_LIMIT_OR_PROBE_RESERVE')
        info = self.process.memory_info()
        private = int(getattr(info, 'private', info.rss))
        available = int(psutil.virtual_memory().available)
        self.peak_private = max(self.peak_private, private)
        self.minimum_available = available if self.minimum_available is None else min(self.minimum_available, available)
        require(private+allocate <= 3*1024**3 and available-allocate >= 2*1024**3, 'PRIVATE3GiB_OR_OSAVAILABLE2GiB')

    def summary(self):
        return dict(seconds=time.monotonic()-self.start, peak_private_bytes=self.peak_private,
                    minimum_OS_available_bytes=self.minimum_available)


def raw_row(bank, row, budget, qualification=False):
    budget.check(qualification, allocate=8*2*197*768*3)
    t = np.asarray(bank.data['tokens'][row], dtype=np.float64)
    w = np.asarray(bank.data['weights'][row], dtype=np.float64)
    require(t.shape == (2,197,768) and np.isfinite(t).all(), 'complete197x768 two-role H')
    require(w.shape == (196,) and np.isfinite(w).all() and (w >= 0).all()
            and np.isfinite(w.sum()) and w.sum() > 0, 'positive-mass local weights')
    return t[:,1:], w/w.sum()


def source_contract(bank, fields, panel):
    require(len(fields) == 2 and len({f['case'] for f in fields}) == 2, 'two distinct source patients')
    universe = {}
    for case, sid in zip(bank.meta['cases'], bank.meta['ids']):
        universe.setdefault(case, []).append(sid)
    for f in fields:
        require(isinstance(f['case'], str) and list(f['ids']) == universe.get(f['case'])
                and len(f['ids']) == len(set(f['ids'])) == len(f['rows']) == 36, 'complete ordered ROI36')
        require(all(isinstance(s,str) for s in f['ids']), 'string source IDs')
        for row, sid in zip(f['rows'], f['ids']):
            require(bank.meta['cases'][row] == f['case'] and bank.meta['ids'][row] == sid, 'row/case/ID correspondence')
        y, m = np.asarray(f['y']), np.asarray(f['mask'])
        require(y.shape == m.shape == (36,len(panel)) and m.dtype == np.bool_ and m.any(), 'native panel mask')
        v = y[m]
        require(np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all(), 'observed native integer counts')
    return universe


def preprocess(bank, fields, budget):
    """Patient-equal H-only moments; scalar role RMS preserves all768 directions."""
    rows = [r for f in fields for r in f['rows']]
    mass = np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields])
    mean = np.zeros((2,768))
    for row, q in zip(rows,mass):
        t, w = raw_row(bank,row,budget)
        mean[0] += q*(w@t[0]); mean[1] += q*t[1].mean(0)
    variance = np.zeros(2)
    for row, q in zip(rows,mass):
        t, w = raw_row(bank,row,budget)
        variance[0] += q*(w@np.sum((t[0]-mean[0])**2,axis=1))/768
        variance[1] += q*np.mean(np.sum((t[1]-mean[1])**2,axis=1))/768
    require(np.isfinite(variance).all() and (variance >= 0).all(), 'finite scalar variances')
    scale = np.sqrt(variance); scale[scale == 0] = 1.
    budget.check(allocate=8*SOURCES*196*768*2)
    local = np.empty((SOURCES,196,768)); context = np.empty((SOURCES,768)); weights = np.empty((SOURCES,196))
    for i,row in enumerate(rows):
        t,w = raw_row(bank,row,budget)
        local[i] = (t[0]-mean[0])/scale[0]
        context[i] = (t[1].mean(0)-mean[1])/scale[1]
        weights[i] = w
    local_mu = np.einsum('i,ij,ijk->k',mass,weights,local)
    local_second = np.einsum('i,ij,ij->',mass,weights,np.sum(local*local,axis=2))
    context_mu = mass@context
    context_second = mass@np.sum(context*context,axis=1)
    bandwidth = np.maximum(2*np.asarray([local_second-local_mu@local_mu,
                                        context_second-context_mu@context_mu]),1e-8)
    require(np.isfinite(bandwidth).all(), 'finite bandwidths')
    return dict(role_mean=mean,role_scale=scale,bandwidth_squared=bandwidth,
                source_local=local,source_context=context,source_weights=weights,source_norms=np.sum(local*local,axis=2))


def spot_kernel(x, xn, w, c, y, yn, v, d, bandwidth, budget, diagnostic, qualification=False):
    """Exact64x64 local distribution Gaussian times uniform-context-mean Gaussian."""
    pieces = []
    for a in range(0,len(x),64):
        for b in range(0,len(y),64):
            budget.check(qualification, allocate=64*64*8*4)
            distance = xn[a:a+64,None]+yn[None,b:b+64]-2*(x[a:a+64]@y[b:b+64].T)
            diagnostic['maximum_negative_distance_clamp'] = max(diagnostic['maximum_negative_distance_clamp'], max(0.,-float(distance.min())))
            np.maximum(distance,0.,out=distance)
            distance *= -1/(2*bandwidth[0]); np.exp(distance,out=distance)
            pieces.append(float(w[a:a+64]@distance@v[b:b+64]))
    delta = c-d
    answer = math.fsum(pieces)*math.exp(-float(delta@delta)/(2*bandwidth[1]))
    require(math.isfinite(answer), 'finite exact kernel')
    return answer


def kernel_matrix(a, budget, diagnostic):
    K = np.empty((SOURCES,SOURCES))
    for i in range(SOURCES):
        for j in range(i,SOURCES):
            value = spot_kernel(a['source_local'][i],a['source_norms'][i],a['source_weights'][i],a['source_context'][i],
                                a['source_local'][j],a['source_norms'][j],a['source_weights'][j],a['source_context'][j],
                                a['bandwidth_squared'],budget,diagnostic)
            K[i,j] = K[j,i] = value
    budget.check()
    return eigen_span(K,a,diagnostic)


def eigen_span(K, a, diagnostic):
    """Declared numerical RKHS span; isolated from expensive kernel construction."""
    require(K.ndim == 2 and K.shape[0] == K.shape[1] and K.shape[0] > 0
            and np.isfinite(K).all() and np.array_equal(K,K.T), 'finite symmetric kernel')
    values, vectors = np.linalg.eigh(K)
    ceiling = max(1.,float(values[-1])); cutoff = 1e-12*ceiling
    require(float(values[0]) >= -1e-10*ceiling, 'negative kernel eigenvalue threshold')
    keep = values > cutoff; lam, Q = values[keep], vectors[:,keep]
    diagnostic.update(eigen_cutoff=cutoff,negative_failure_threshold=-1e-10*ceiling,
                      excluded_eigenvalue_indices=np.flatnonzero(~keep).tolist(),excluded_positive_trace=float(values[(~keep)&(values > 0)].sum()),
                      eigen_reconstruction_relative=float(np.linalg.norm(K-(Q*lam)@Q.T)/max(1.,np.linalg.norm(K))),
                      query_amplification=float(1/np.sqrt(lam.min())) if lam.size else 'not_applicable',rho=int(lam.size))
    a.update(kernel_eigenvalues=values,kernel_Q=Q,kernel_lambda=lam)
    return Q*np.sqrt(lam)


def prepare_problem(z, fields, pooled, budget):
    """Gene-specific centered normal operators, endpoint weights1/(P*Np)."""
    y = np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]).astype(np.float64)
    mask = np.concatenate([f['mask'] for f in fields])
    patient = np.concatenate([np.full(len(f['rows']),p) for p,f in enumerate(fields)])
    weights = np.concatenate([np.full(len(f['rows']),1/(len(fields)*np.asarray(f['mask']).sum())) for f in fields])
    rho = z.shape[1]; genes = y.shape[1]; ridge = .01/genes
    A = np.empty((genes,rho,rho)); t = np.empty((rho,genes)); constant = 0.; anchors = []; support=[]
    for g in range(genes):
        budget.check()
        ix = np.flatnonzero(mask[:,g]); require(len(ix) > 0, 'positive gene support')
        x = z[ix].copy(); target = y[ix,g].copy(); w = weights[ix]; pp = patient[ix]
        means=[]; support.append(len(np.unique(pp)))
        if pooled:
            xm=np.average(x,axis=0,weights=w); ym=float(np.average(target,weights=w))
            x-=xm;target-=ym;means.append((xm,ym))
        else:
            for p in range(len(fields)):
                hit=pp == p
                if hit.any():
                    xm=x[hit].mean(0);ym=float(target[hit].mean())
                    means.append((xm,ym));x[hit]-=xm;target[hit]-=ym
        A[g]=x.T@(w[:,None]*x)+ridge*np.eye(rho)
        t[:,g]=x.T@(w*target);constant+=float(w@(target*target));anchors.append(means)
    return dict(A=A,t=t,constant=constant,anchors=anchors,support=support,z=z,y=y,mask=mask,weights=weights,ridge=ridge)


def smooth(problem, B):
    AB=np.einsum('gij,jg->ig',problem['A'],B)
    F=problem['constant']+float(np.sum(B*AB)-2*np.sum(B*problem['t']))
    D=2*(AB-problem['t'])
    require(np.isfinite(F) and np.isfinite(D).all(), 'finite smooth value/gradient')
    return float(F),D


def nuclear(B):
    return float(np.linalg.svd(B,compute_uv=False).sum()) if min(B.shape) else 0.


def objective(problem,B,tau):
    F,D=smooth(problem,B)
    return F+tau*nuclear(B),F,D


def factor_certificate(B,U,s,V):
    r=len(s)
    require(U.shape == (B.shape[0],r) and V.shape == (B.shape[1],r) and np.isfinite(s).all() and (s > 0).all(), 'actual positive active factors')
    require(np.linalg.norm(B-(U*s)@V.T) <= TOL*max(1.,np.linalg.norm(B)), 'factor reconstruction')
    require(np.linalg.norm(U.T@U-np.eye(r)) <= TOL*max(1.,math.sqrt(r))
            and np.linalg.norm(V.T@V-np.eye(r)) <= TOL*max(1.,math.sqrt(r)), 'factor orthogonality')
    require(abs(nuclear(B)-float(s.sum())) <= TOL*max(1.,float(s.sum())), 'nuclear support')


def canonicalize(U,s,V):
    """QR/coreSVD, retaining all positives; rank ambiguity fails qualification."""
    if not len(s):
        return U,s,V
    Qu,Ru=np.linalg.qr(U,mode='reduced');Qv,Rv=np.linalg.qr(V,mode='reduced')
    u,t,vt=np.linalg.svd((Ru*s)@Rv.T,full_matrices=False)
    require(len(t) == len(s) and (t > 0).all(), 'active rank precision ambiguity')
    return Qu@u,t,Qv@vt.T


def proximal(B,D,L,tau):
    if not min(B.shape):
        return B.copy(),np.empty((B.shape[0],0)),np.empty(0),np.empty((B.shape[1],0))
    u,s,vt=np.linalg.svd(B-D/L,full_matrices=False)
    s=np.maximum(s-tau/L,0.);keep=s > 0
    U,s,V=canonicalize(u[:,keep],s[keep],vt[keep].T)
    result=(U*s)@V.T;factor_certificate(result,U,s,V)
    return result,U,s,V


def minnorm_subgradient(D,tau,U,s,V):
    if tau == 0 or not min(D.shape):
        return D.copy(),dict(W_orthogonal_left=0.,W_orthogonal_right=0.,W_opnorm=0.)
    perp=D-U@(U.T@D);perp=perp-(perp@V)@V.T
    u,q,vt=np.linalg.svd(-perp/tau,full_matrices=False)
    W=(u*np.minimum(q,1.))@vt
    left=float(np.linalg.norm(U.T@W));right=float(np.linalg.norm(W@V))
    op=float(np.linalg.norm(W,2)) if min(W.shape) else 0.
    require(left <= TOL*max(1.,np.linalg.norm(W)) and right <= TOL*max(1.,np.linalg.norm(W)) and op <= 1+TOL, 'nuclear subgradient support')
    return D+tau*(U@V.T+W),dict(W_orthogonal_left=left,W_orthogonal_right=right,W_opnorm=op)


def lipschitz(problem):
    return 2*max(float(np.linalg.eigvalsh(a)[-1]) for a in problem['A']) if problem['A'].shape[1] else 2*problem['ridge']


def mapping_residual(B,D,L,tau):
    candidate,_,_,_=proximal(B,D,L,tau)
    return float(L*np.linalg.norm(B-candidate)/max(1.,np.linalg.norm(B)))


def solve(problem, tau, exact, budget, report):
    rho,G=problem['t'].shape
    B=np.zeros((rho,G));U=np.empty((rho,0));s=np.empty(0);V=np.empty((G,0))
    J,F,D=objective(problem,B,tau);initial=J;L=lipschitz(problem)
    require(math.isfinite(L) and L > 0, 'positive finite Lipschitz constant')
    report.update(initial_J=J,accepted_steps=0,numerical_trials=0,maximum_trials_between_commits=0,returned_proposals=0,
                  last_accepted_B_sha256=array_sha(B),trace=[dict(accepted=0,J=J)])
    if exact and rho:
        candidate=np.empty_like(B)
        for g in range(G):
            budget.check()
            chol=np.linalg.cholesky(problem['A'][g])
            candidate[:,g]=solve_triangular(chol.T,solve_triangular(chol,problem['t'][:,g],lower=True),lower=False)
        newJ,_,_=objective(problem,candidate,tau)
        require(newJ <= J+1e-12*max(1.,abs(J)), 'SPD objective nonincrease')
        B=candidate
        uu,ss,vv=np.linalg.svd(B,full_matrices=False);keep=ss > 0
        U,s,V=canonicalize(uu[:,keep],ss[keep],vv[keep].T);factor_certificate(B,U,s,V)
        report['accepted_steps']=int(np.any(B != 0.));report['numerical_trials']=1;report['returned_proposals']=1
        report['maximum_trials_between_commits']=1
        report['last_accepted_B_sha256']=array_sha(B)
        report['trace'].append(dict(accepted=report['accepted_steps'],J=newJ))
    elif not exact and rho:
        for step in range(100):
            budget.check();J,F,D=objective(problem,B,tau)
            committed=False;converged=False
            for trial in range(12):
                budget.check();report['numerical_trials']+=1
                report['maximum_trials_between_commits']=max(report['maximum_trials_between_commits'],trial+1)
                newB,newU,news,newV=proximal(B,D,L,tau);delta=newB-B
                report['returned_proposals']+=1
                if not np.any(delta) or L*np.linalg.norm(delta)/max(1.,np.linalg.norm(B)) <= 1e-4:
                    committed=True;converged=True;break
                newJ,newF,_=objective(problem,newB,tau);tol=1e-12*max(1.,abs(J))
                if newJ <= J+tol and newF <= F+float(np.sum(D*delta))+.5*L*float(np.sum(delta*delta))+tol:
                    budget.check();B,U,s,V=newB,newU,news,newV
                    report['accepted_steps']+=1
                    report['last_accepted_B_sha256']=array_sha(B)
                    report['trace'].append(dict(accepted=report['accepted_steps'],J=newJ,L=L,active_rank=len(s)))
                    committed=True;break
                L*=2
            require(committed, '12_PROPOSALS_WITHOUT_VALID_COMMIT')
            if converged:
                break
    budget.check(True);factor_certificate(B,U,s,V)
    J,F,D=objective(problem,B,tau);residuals=[]
    for g in range(G):
        normal=problem['A'][g]@B[:,g]-problem['t'][:,g]
        residuals.append(float(np.max(np.abs(normal),initial=0.)/max(1.,np.max(np.abs(problem['t'][:,g]),initial=0.))))
    gmin,certificate=minnorm_subgradient(D,tau,U,s,V);residual=mapping_residual(B,D,L,tau);probes=[]
    for k in range(12):
        budget.check(True);step=G*2.**(-k);probeJ,_,_=objective(problem,B-step*gmin,tau)
        probes.append(dict(k=k,step=step,J=probeJ,relative_drop=(J-probeJ)/max(1.,abs(J))))
    maximum=max(0.,max(p['relative_drop'] for p in probes))
    report.update(J=J,smooth_J=F,nuclear_norm=nuclear(B),tau=tau,L=L,initial_J=initial,proximal_mapping_residual=residual,
                  minimum_norm_subgradient_norm=float(np.linalg.norm(gmin)),subgradient_certificate=certificate,probes=probes,
                  maximum_positive_relative_J_drop=maximum,relative_normal_residuals=residuals,active_rank=len(s))
    require(residual <= 1e-4 and maximum <= 1e-4, 'COMPLETE_OBJECTIVE_QUALIFICATION')
    require(not exact or max(residuals) <= 1e-10, 'EXACT_SPD_RESIDUAL')
    alpha=np.asarray([np.mean([ym-xm@B[:,g] for xm,ym in means]) for g,means in enumerate(problem['anchors'])])
    raw=problem['z']@B+alpha
    report['native_unclipped_source_risk']=float(np.sum(problem['weights'][:,None]*np.where(problem['mask'],(raw-problem['y'])**2,0.)))
    report['native_clipped_source_risk']=float(np.sum(problem['weights'][:,None]*np.where(problem['mask'],(np.maximum(0.,raw)-problem['y'])**2,0.)))
    require(np.isfinite(alpha).all(), 'finite final anchor')
    return dict(B=B,U=U,s=s,V=V,alpha=alpha,supported_patient_counts=np.asarray(problem['support'],dtype=np.int64))


def fit(fields, config):
    """Return(state,receipt); config mode,panel,state_path required, no warm input.

    Publication belongs to the240s entry-origin transaction; source arrays private.
    Every mode builds its kernel cold. Failure returns no qualified predictor.
    """
    budget=Budget();report=dict(status='RUNNING',scientific_evidence=False,kernel_creation='COLD_EACH_MODE')
    try:
        require(config.get('solver_seconds',240.) == 240. and config.get('probe_reserve_seconds',30.) == 30.
                and config.get('max_steps',100) == 100 and config.get('seed',405) == 405, 'frozen budgets and seed')
        require(config.get('state_path') is not None, 'complete private publication path required')
        mode=config['mode'];panel=list(config['panel'])
        require(mode in MODES and len(panel) == len(set(panel)) == GENES and all(isinstance(g,str) for g in panel), 'fixed mode/panel')
        with threadpool_limits(limits=1):
            bank,_=H.rows(fields);universe=source_contract(bank,fields,panel)
            a=preprocess(bank,fields,budget);diagnostic=dict(maximum_negative_distance_clamp=0.)
            z=kernel_matrix(a,budget,diagnostic);fe=prepare_problem(z,fields,False,budget)
            _,D0=smooth(fe,np.zeros_like(fe['t']))
            tau=.01*float(np.linalg.norm(D0,2)) if min(D0.shape) else 0.
            report['common_tau_FE_gradient_zero_sha256']=array_sha(D0)
            problem=prepare_problem(z,fields,True,budget) if mode in ('P','C0') else fe
            a.update(solve(problem,tau if mode in ('C','P') else 0.,mode in ('G','C0'),budget,report))
            report.update(status='NUMERICALLY_QUALIFIED_PENDING_PUBLICATION',kernel=diagnostic,common_tau=tau)
            report['zero_common_tau_equivalence']=bool(tau == 0.)
            budget.check(True,allocate=max(v.nbytes for v in a.values()))
            meta=dict(schema=SCHEMA,mode=mode,mathematical_contract='FROZEN IMPLEMENTATION CONTRACT V2.3',
                      contract_sha256=CONTRACT_SHA256,challenge_sha256=CHALLENGE_SHA256,
                      panel=panel,lambda_effective=.01/GENES,common_tau=tau,mode_tau=tau if mode in ('C','P') else 0.,
                      encoding_contract=E.encoding_contract(bank),source_cases=[f['case'] for f in fields],
                      source_ids=[list(f['ids']) for f in fields],whole_H_universe=universe,bank=str(bank.path),bank_sha256=H.sha(bank.path),
                      source_mask_sha256=[array_sha(np.asarray(f['mask'])) for f in fields],source_target_sha256=[array_sha(np.asarray(f['y'])) for f in fields],
                      implementation_sha256=H.sha(__file__),loader_sha256=H.sha(H.__file__),Hfield_source_sha256=H.sha(E.__file__),
                      arrays_sha256={k:array_sha(v) for k,v in a.items()},fitting=report.copy(),scientific_evidence=False)
            state=dict(arrays=a,meta=meta)
            report['publication_evidence']=save_state(state,config['state_path'],budget)
        budget.check(True);report.update(status='QUALIFIED',**budget.summary())
        return state,report
    except Exception as error:
        if report.get('publication_evidence') is not None:
            invalidate_publication(report['publication_evidence'],error)
        report.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error),**budget.summary())
        report['publication_evidence']=getattr(error,'publication_evidence',report.get('publication_evidence'))
        return None,report


def array_specs(rho, rank):
    return dict(role_mean=((2,768),'float64'),role_scale=((2,),'float64'),bandwidth_squared=((2,),'float64'),
                source_local=((72,196,768),'float64'),source_context=((72,768),'float64'),source_weights=((72,196),'float64'),
                source_norms=((72,196),'float64'),kernel_eigenvalues=((72,),'float64'),kernel_Q=((72,rho),'float64'),
                kernel_lambda=((rho,),'float64'),B=((rho,256),'float64'),U=((rho,rank),'float64'),s=((rank,),'float64'),
                V=((256,rank),'float64'),alpha=((256,),'float64'),supported_patient_counts=((256,),'int64'))


def validate_state(state, budget=None):
    m,a=state['meta'],state['arrays']
    require(m['schema'] == SCHEMA and m['mode'] in MODES and m['mathematical_contract'] == 'FROZEN IMPLEMENTATION CONTRACT V2.3', 'state schema')
    require(m['contract_sha256'] == CONTRACT_SHA256 and m['challenge_sha256'] == CHALLENGE_SHA256, 'frozen mathematics identity')
    require(len(m['panel']) == len(set(m['panel'])) == 256 and all(isinstance(g,str) for g in m['panel']), 'saved panel')
    require(m['lambda_effective'] == .01/256 and np.isfinite(m['common_tau']) and m['common_tau'] >= 0
            and m['mode_tau'] == (m['common_tau'] if m['mode'] in ('C','P') else 0.), 'saved penalties')
    rho=a['B'].shape[0];rank=len(a['s'])
    require(0 <= rho <= 72 and 0 <= rank <= rho, 'bounded kernel and active spans')
    specs=array_specs(rho,rank)
    require(set(a) == set(specs) == set(m['arrays_sha256']), 'exact array inventory')
    for k,(shape,dtype) in specs.items():
        if budget is not None:
            budget.check(True,allocate=a[k].nbytes)
        require(a[k].shape == shape and a[k].dtype == np.dtype(dtype) and np.isfinite(a[k]).all()
                and array_sha(a[k]) == m['arrays_sha256'][k], 'saved array identity '+k)
    require((a['role_scale'] > 0).all() and (a['bandwidth_squared'] >= 1e-8).all(), 'positive preprocessing scales')
    require((a['source_weights'] >= 0).all() and np.allclose(a['source_weights'].sum(1),1.,atol=1e-12,rtol=0), 'normalized source weights')
    require((a['kernel_lambda'] > 0).all() and ((a['supported_patient_counts'] >= 1)&(a['supported_patient_counts'] <= 2)).all(), 'retained eigenspan/support')
    enc=m['encoding_contract']
    require(enc['schema'] == 'd407.program.complete_Hfield.v1' and enc['roles'] == ['local','context']
            and enc['tokens_per_role'] == 197 and enc['channels'] == 768, 'encoding identity')
    fitting=m['fitting']
    require(fitting['status'] == 'NUMERICALLY_QUALIFIED_PENDING_PUBLICATION'
            and len(fitting['probes']) == 12 and fitting['proximal_mapping_residual'] <= 1e-4
            and fitting['maximum_positive_relative_J_drop'] <= 1e-4, 'complete saved numerical qualification')
    factor_certificate(a['B'],a['U'],a['s'],a['V'])
    return m,a


def invalidate_publication(evidence, error):
    """Revoke only this transaction's exclusively owned sidecar, keeping bytes."""
    path=Path(evidence['receipt'])
    with path.open('r+',encoding='utf-8') as stream:
        previous=json.load(stream)
        require(previous['transaction'] == evidence['transaction'], 'owned publication identity on rollback')
        evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error))
        stream.seek(0);stream.truncate();json.dump(evidence,stream,sort_keys=True,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())


def save_state(state, path, budget=None):
    """Exclusive private archive+sidecar; preserve failed bytes, no replacement."""
    budget=budget or Budget(30.,0.);budget.check(True);validate_state(state,budget)
    path=Path(path);require(not path.exists(), 'exclusive new private archive')
    # The admitted controller chooses an ignored private work directory and checks
    # Git exclusion. A private runtime directory inside the sole repo is lawful.
    path.parent.mkdir(parents=True,exist_ok=True)
    tx=uuid.uuid4().hex;partial=path.with_name(path.name+'.'+tx+'.partial')
    receipt_path=path.with_name(path.name+'.'+tx+'.publication.json')
    meta=dict(state['meta'],publication=dict(transaction=tx,receipt_file=receipt_path.name))
    encoded=json.dumps(meta,sort_keys=True,allow_nan=False)
    require(len(encoded.encode('utf-8')) <= 2*1024**2, 'metadata2MiB')
    evidence=dict(transaction=tx,archive=str(path),partial=str(partial),receipt=str(receipt_path),status='INCOMPLETE',published=False)
    receipt=receipt_path.open('x',encoding='utf-8')
    def record():
        receipt.seek(0);receipt.truncate();json.dump(evidence,receipt,sort_keys=True,allow_nan=False)
        receipt.flush();os.fsync(receipt.fileno())
    try:
        record()
        with partial.open('xb') as stream:
            np.savez_compressed(stream,__meta__=np.asarray(encoded),**state['arrays'])
            stream.flush();os.fsync(stream.fileno())
        budget.check(True);os.link(partial,path)
        evidence.update(published=True,archive_sha256=H.sha(path));budget.check(True)
        evidence['status']='QUALIFIED';record();budget.check(True)
        return evidence.copy()
    except Exception as error:
        evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error));record()
        error.publication_evidence=evidence.copy()
        raise
    finally:
        receipt.close()


def load_state(path, _budget=None):
    """Bound primitive ZIP/NPY headers before allocation; qualified sidecar required."""
    budget=_budget or Budget(30.,0.);budget.check(True)
    path=Path(path);cap=192*1024**2;membercap=96*1024**2
    require(path.stat().st_size <= cap, 'compressed archive192MiB cap')
    with zipfile.ZipFile(path) as zipped:
        members=zipped.infolist();names=[x.filename for x in members]
        require(len(names) == len(set(names)) == 17 and all('/' not in s and '\\' not in s and s.endswith('.npy') for s in names), '17 flat unique members')
        require(sum(x.file_size for x in members) <= cap and all(x.file_size <= membercap and not x.flag_bits&1 for x in members), 'expanded/member bounds')
        headers={}
        for item in members:
            budget.check(True)
            with zipped.open(item) as stream:
                version=np.lib.format.read_magic(stream);require(version in ((1,0),(2,0)), 'bounded NPY version')
                reader=np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                shape,fortran,dtype=reader(stream,max_header_size=16384)
                require(not fortran and not dtype.hasobject and dtype.kind in 'fiuU' and len(shape) <= 3, 'primitive bounded C-order NPY')
                size=math.prod(shape)*dtype.itemsize
                require(0 <= size <= membercap and stream.tell()+size == item.file_size, 'exact bounded NPY bytes')
                headers[item.filename[:-4]]=(shape,dtype)
        shape,dtype=headers.get('__meta__',(None,None))
        require(shape == () and dtype.kind == 'U' and dtype.itemsize <= 8*1024**2, 'bounded scalar metadata')
        with zipped.open('__meta__.npy') as stream:
            text=str(np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384).item())
        require(len(text.encode('utf-8')) <= 2*1024**2, 'metadata2MiB');meta=json.loads(text)
        require(meta['schema'] == SCHEMA and meta['mode'] in MODES, 'schema before allocation')
        bshape=headers.get('B',((),None))[0];sshape=headers.get('s',((),None))[0]
        require(len(bshape) == 2 and bshape[1] == 256 and 0 <= bshape[0] <= 72 and len(sshape) == 1 and 0 <= sshape[0] <= bshape[0], 'bounded dynamic dimensions')
        specs=array_specs(bshape[0],sshape[0]);require(set(headers) == set(specs)|{'__meta__'}, 'exact member inventory')
        require(all(headers[k] == (shape,np.dtype(dtype)) for k,(shape,dtype) in specs.items()), 'typed headers before allocation')
        pub=meta['publication'];name=pub['receipt_file']
        require(name and Path(name).name == name and '/' not in name and '\\' not in name, 'local sidecar')
        rp=path.parent/name;require(rp.stat().st_size <= 16384, 'small sidecar');receipt=json.loads(rp.read_text(encoding='utf-8'))
        require(receipt['status'] == 'QUALIFIED' and receipt['published'] is True and receipt['transaction'] == pub['transaction'] and receipt['archive_sha256'] == H.sha(path), 'qualified publication identity')
        budget.check(True,allocate=sum(math.prod(shape)*np.dtype(dtype).itemsize for shape,dtype in specs.values()));arrays={}
        for key in specs:
            budget.check(True)
            with zipped.open(key+'.npy') as stream:
                arrays[key]=np.lib.format.read_array(stream,allow_pickle=False,max_header_size=16384)
    state=dict(meta=meta,arrays=arrays);validate_state(state,budget);budget.check(True)
    return state


def _predict_Hfield(state, field, requested_ids, budget):
    meta,a=validate_state(state,budget);budget.check(True)
    require(isinstance(field,HField) and field.encoding == meta['encoding_contract'], 'typed compatible H only')
    require(field.roi_id not in meta['source_cases'] and field.ids == field.complete_ids and len(field.ids) == len(set(field.ids)) == 36, 'independent complete ROI36')
    require(field.tokens.shape == (36,2,197,768) and field.weights.shape == (36,196), 'new H complete shape')
    require(field.tokens.dtype.str == field.encoding['token_dtype'] and field.weights.dtype.str == field.encoding['weight_dtype'], 'encoded dtype')
    require(array_sha(field.tokens) == field.tokens_sha256 and array_sha(field.weights) == field.weights_sha256, 'sealed H hashes')
    bank=type('ProvidedH',(),{'data':dict(tokens=field.tokens,weights=field.weights)})()
    prediction=np.empty((36,256));diag=dict(maximum_negative_distance_clamp=0.)
    for i in range(36):
        t,w=raw_row(bank,i,budget,True)
        x=np.ascontiguousarray((t[0]-a['role_mean'][0])/a['role_scale'][0]);xn=np.sum(x*x,axis=1)
        c=(t[1].mean(0)-a['role_mean'][1])/a['role_scale'][1];row=np.empty(72)
        for j in range(72):
            row[j]=spot_kernel(x,xn,w,c,a['source_local'][j],a['source_norms'][j],a['source_weights'][j],a['source_context'][j],a['bandwidth_squared'],budget,diag,True)
        psi=(row@a['kernel_Q'])/np.sqrt(a['kernel_lambda'])
        prediction[i]=np.maximum(0.,a['alpha']+psi@a['B'])
    require(np.isfinite(prediction).all(), 'finite native prediction')
    if requested_ids is not None:
        require(len(set(requested_ids)) == len(requested_ids) and set(requested_ids) <= set(field.ids), 'unique requested subset')
        index={s:i for i,s in enumerate(field.ids)};prediction=prediction[[index[s] for s in requested_ids]]
    require(array_sha(field.tokens) == field.tokens_sha256 and array_sha(field.weights) == field.weights_sha256, 'query inputs unchanged')
    budget.check(True)
    return prediction


def publish_prediction(prediction, path, budget):
    """Exclusive query array and qualified receipt, with all IO inside30s."""
    path=Path(path);require(not path.exists(), 'new prediction path');path.parent.mkdir(parents=True,exist_ok=True)
    tx=uuid.uuid4().hex;partial=path.with_name(path.name+'.'+tx+'.partial');rp=path.with_name(path.name+'.'+tx+'.publication.json')
    receipt=rp.open('x',encoding='utf-8');evidence=dict(transaction=tx,status='INCOMPLETE',published=False,archive=str(path),partial=str(partial),receipt=str(rp))
    def record():
        receipt.seek(0);receipt.truncate();json.dump(evidence,receipt,sort_keys=True,allow_nan=False);receipt.flush();os.fsync(receipt.fileno())
    try:
        record()
        with partial.open('xb') as stream:
            np.save(stream,np.ascontiguousarray(prediction),allow_pickle=False);stream.flush();os.fsync(stream.fileno())
        budget.check(True);os.link(partial,path)
        evidence.update(published=True,archive_sha256=H.sha(path),array_sha256=array_sha(prediction));budget.check(True)
        evidence['status']='QUALIFIED';record();budget.check(True)
        return evidence
    except Exception as error:
        evidence.update(status='INCOMPLETE',reason=type(error).__name__+': '+str(error));record();raise
    finally:
        receipt.close()


def predict_Hfield(state, field, requested_ids=None, output_path=None, _budget=None):
    """New H only; optional exclusive publication shares30s entry-origin clock."""
    budget=_budget or Budget(30.,0.)
    evidence=None
    try:
        if isinstance(state,(str,Path)):
            state=load_state(state,_budget=budget)
        with threadpool_limits(limits=1):
            result=_predict_Hfield(state,field,requested_ids,budget)
            if output_path is not None:
                evidence=publish_prediction(result,output_path,budget)
        budget.check(True)
        return result
    except Exception as error:
        if evidence is not None:
            invalidate_publication(evidence,error)
        raise


def predict(state, h, config):
    """Bank adapter; clock begins before identity reads, source load and H copy.

    state may be a private archive path, so reload plus prediction plus optional
    publication share one30s deadline. An already loaded state is also supported.
    """
    budget=Budget(30.,0.);budget.check(True)
    if isinstance(state,(str,Path)):
        state=load_state(state,_budget=budget)
    meta,_=validate_state(state,budget)
    require(not ({'y','mask'}&set(h)) and h['case'] not in meta['source_cases'], 'independent H only')
    require(h['bank'] == meta['bank'] and H.sha(h['bank']) == meta['bank_sha256'], 'immutable bank identity')
    require(list(h['ids']) == meta['whole_H_universe'].get(h['case']), 'complete held ROI')
    bank,_=H.rows([h])
    require(len(h['rows']) == len(h['ids']) == 36, 'query row inventory')
    for row,sid in zip(h['rows'],h['ids']):
        require(bank.meta['cases'][row] == h['case'] and bank.meta['ids'][row] == sid, 'query row identity')
    field=make_Hfield(roi_id=h['case'],ids=h['ids'],complete_ids=h['ids'],tokens=np.asarray(bank.data['tokens'][h['rows']]),
                      weights=np.asarray(bank.data['weights'][h['rows']]),encoding=E.encoding_contract(bank))
    return predict_Hfield(state,field,h.get('requested_ids',config.get('requested_ids')),config.get('output_path'),budget)
