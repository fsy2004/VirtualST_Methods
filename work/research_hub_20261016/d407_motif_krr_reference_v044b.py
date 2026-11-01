"""Gaussian RKHS strong reference on frozen V044b complete motif features.

Only new source: frozen M/G closures are read-only. No import-time IO or fits.
Objective: sum_ig w_ig (y_ig-b0_g-f_g(x_i))^2 + lambda sum_g ||f_g||_RKHS^2.
Kernel amplitude1; no extra patient-count penalty and no support routing.
"""
import time
import numpy as np
from work.research_hub_20261016 import d407_motif_interface_v044b as M

H=M.H
E=M.E
require=M.require
SCHEMA='d407.motif_krr_reference.v044b'
MODE='motif_krr'
LAMBDAS=(1e-4,1e-3,1e-2)


def kernel(x,z,bandwidth):
    require(np.isfinite(bandwidth) and bandwidth>=1e-3,'fixed positive Gaussian bandwidth')
    result=np.exp(-M._distances(x,z)/(2*bandwidth**2))
    require(np.isfinite(result).all(),'finite unit-amplitude Gaussian kernel')
    return result


def kernel_bandwidth(x):
    """Unweighted strictly-positive unordered-pair distances; fallback1, floor1e-3."""
    d=np.sqrt(M._distances(x,x)[np.triu_indices(len(x),1)])
    positive=d[d>0]
    return max(float(np.median(positive)) if len(positive) else 1.,1e-3)


def solve_head(K,y,w,lam):
    """Observed-only weighted symmetric dual. Missing targets are never fitted.

    I_g={i:w_ig>0}; A_g=sqrt(W_g) K_II sqrt(W_g)+lambda I.
    A_g u_g=sqrt(W_g)(y_Ig-b0_g); c_Ig=sqrt(W_g)u_g, other c=0.
    This is the unique RKHS function minimizer even with a singular Gram matrix.
    b0 is fixed at the same weighted native per-gene source mean as candidate.
    """
    require(K.shape==(len(y),len(y)) and y.shape==w.shape and 0<lam,'weighted KRR dimensions/positive ridge')
    require(np.isfinite(K).all() and np.allclose(K,K.T,rtol=0,atol=1e-14),'finite symmetric Gaussian Gram')
    require(np.isfinite(w).all() and (w>=0).all(),'finite nonnegative native entry weights')
    c=np.zeros_like(y,dtype=float);b0=np.zeros(y.shape[1]);supported=np.zeros(y.shape[1],bool)
    residuals=[];observations=[]
    for g in range(y.shape[1]):
        ix=np.flatnonzero(w[:,g]>0);observations.append(len(ix))
        if not len(ix):residuals.append(0.);continue
        weight=w[ix,g];target=y[ix,g]
        require(np.isfinite(target).all() and np.isfinite(weight).all(),'finite observed targets and weights')
        supported[g]=True;b0[g]=float(weight@target/weight.sum());sw=np.sqrt(weight)
        A=sw[:,None]*K[np.ix_(ix,ix)]*sw[None,:]+lam*np.eye(len(ix))
        rhs=sw*(target-b0[g]);chol=np.linalg.cholesky(A)
        u=np.linalg.solve(chol.T,np.linalg.solve(chol,rhs))
        residual=float(np.linalg.norm(A@u-rhs)/max(1.,np.linalg.norm(rhs)))
        if not np.isfinite(u).all() or residual>1e-10:raise M.FitIncomplete('KRR observed weighted-dual SPD residual exceeds 1e-10')
        c[ix,g]=sw*u;residuals.append(residual)
    raw=b0+K@c;native_loss=0.
    for g in range(y.shape[1]):
        ix=np.flatnonzero(w[:,g]>0)
        native_loss+=float((w[ix,g]*(raw[ix,g]-y[ix,g])**2).sum())
    squared_norm=float(np.einsum('ig,ij,jg->',c,K,c))
    require(np.isfinite(native_loss) and squared_norm>=-1e-10,'finite nonnegative RKHS norm up to roundoff')
    penalty=lam*max(0.,squared_norm)
    return c,b0,supported,dict(status='QUALIFIED',maximum_spd_residual=max(residuals,default=0.),
        native_loss_unclipped=native_loss,rkhs_penalty=penalty,objective=native_loss+penalty,
        observed_counts_per_gene=observations,unsupported_genes=np.flatnonzero(~supported).tolist(),
        dual_dimension_maximum=max(observations,default=0),kernel_amplitude=1.)


def _fit_fixed(bank,fields,lam):
    # Same exact full motif/x normalization as frozen pooled candidate. The helper
    # also returns support geometry; discard it, never use it to fit or predict.
    a,x=M._preprocess(bank,fields,'full_pooled')
    a.pop('source_anchors');a.pop('source_offsets');a.pop('radii')
    anchors=x[:,1:].copy();bandwidth=kernel_bandwidth(anchors);K=kernel(anchors,anchors,bandwidth)
    y,w=E.native(fields);c,b0,supported,report=solve_head(K,y,w,lam)
    a.update(kernel_anchors=anchors,kernel_bandwidth=np.asarray(bandwidth),coefficients=c,b0=b0,supported=supported)
    report.update(lambda_value=lam,kernel_bandwidth=bandwidth,effective_motifs=len(a['centers']),
        basis_dimension=x.shape[1],kernel_input_dimension=anchors.shape[1],source_cases=[f['case'] for f in fields])
    return a,report


def _predict_rows(bank,rows,a):
    x=M.normalized_basis(bank,rows,a)[:,1:]
    result=np.maximum(0.,a['b0']+kernel(x,a['kernel_anchors'],float(a['kernel_bandwidth']))@a['coefficients'])
    require(np.isfinite(result).all(),'finite nonnegative native KRR query')
    return result


def fit(fields,config):
    """Same three-lambda global source-LOO opportunity, all transforms refitted."""
    start=time.monotonic()
    require(config.get('mode',MODE)==MODE and len(fields)>=1,'motif KRR mode and >=1 fitting source')
    require(config.get('seed',405)==405,'fixed inherited H-only projection seed405')
    panel=list(config['panel']);require(len(panel)>0 and len(set(panel))==len(panel),'nonempty unique ordered panel')
    require(all(np.shape(f['y'])==(len(f['rows']),len(panel)) for f in fields),'target/panel/source dimensions')
    bank,_=H.rows(fields);records=[]
    for lam in (LAMBDAS if len(fields)>1 else ()):
        folds=[]
        for held in range(len(fields)):
            train=[f for j,f in enumerate(fields) if j!=held]
            a,report=_fit_fixed(bank,train,lam)
            q=fields[held];prediction=_predict_rows(bank,q['rows'],a)
            target,weight=E.native([q]);risk=float((weight*(prediction-target)**2).sum())
            folds.append(dict(held_case=q['case'],training_cases=report['source_cases'],native_mse=risk,
                maximum_spd_residual=report['maximum_spd_residual'],unsupported_genes=report['unsupported_genes'],
                kernel_bandwidth=report['kernel_bandwidth'],effective_motifs=report['effective_motifs'],
                preprocessing_sha256={k:M.array_sha(a[k]) for k in ('projection','token_mean','token_scale','centers','x_mean','x_scale','kernel_anchors','kernel_bandwidth')}))
        records.append(dict(lambda_value=lam,native_patient_mean_risk=float(np.mean([r['native_mse'] for r in folds])),folds=folds))
    selected=min(records,key=lambda r:(r['native_patient_mean_risk'],-r['lambda_value']))['lambda_value'] if records else 1e-3
    a,report=_fit_fixed(bank,fields,selected)
    meta=dict(schema=SCHEMA,mode=MODE,bank=str(bank.path),bank_sha256=H.sha(bank.path),panel=panel,
        source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],seed=405,lambda_value=selected,
        representation='frozen_full_motif_interface_nonintercept_standardized_features',
        working_objective='sum_ig w_ig*(y_ig-b0_g-f_g(x_i))^2 + lambda*sum_g ||f_g||_RKHS^2',
        weight_convention='w_ig=M_ig/(P*N_p); N_p is all observed entries in the declared panel; no per-gene renormalization',
        constants=dict(kernel='exp(-squared_distance/(2*sigma^2))',amplitude=1.,
            bandwidth='unweighted strictly positive unordered fitting-pair Euclidean-distance median; fallback1; floor1e-3',
            support_gate=False,lambda_grid=list(LAMBDAS),selection='source-LOO mean patient clipped raw MSE; exact ties larger lambda',
            penalty_scale='lambda without extra /P; RKHS norm differs from finite-feature ridge norm, so identical numeric lambda is not identical shrinkage'),
        arrays_sha256={k:M.array_sha(v) for k,v in a.items()},inner_selection=records,
        single_source_selection_fallback=len(fields)==1,numerical_certificates=report.copy(),scientific_evidence=False)
    report.update(mode=MODE,inner_selection=records,source_fits=len(fields)*len(LAMBDAS)+1 if records else 1,
        seconds=time.monotonic()-start,qualification='observed-only weighted dual SPD solve',scientific_evidence=False)
    return dict(arrays=a,meta=meta),report


def predict(state,h,config):
    """Saved H-only transforms and dual coefficients; no target/fitting access."""
    meta=state['meta'];require(meta['schema']==SCHEMA,'saved motif KRR schema')
    require(not {'y','mask'}&set(h) and h['case'] not in meta['source_cases'],'independent H-only KRR query')
    require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'immutable H bank identity')
    require(all(M.array_sha(v)==meta['arrays_sha256'].get(k) for k,v in state['arrays'].items()),'saved KRR state identity')
    bank,rows=H.rows([h])
    return _predict_rows(bank,rows,state['arrays'])
