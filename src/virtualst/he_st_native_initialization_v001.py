"""Fit-only common constant-mean initialization; no data loading or fitting.

All families start from the same positive per-gene atomic mean. The profile
family still has unequal gates/profiles. Smoothing changes INITIAL PARAMETERS
only; targets, masks, objective and deployment inputs are untouched. A caller
must compute ordered means exclusively within the declared fitting boundary,
then capture the ORIGINAL ridge reference after this initialization.
"""
import hashlib
import math
import numpy as np
import torch


def initialize_fit_means(learner, fit_gene_means, *, seed=20261017, epsilon=.01,
                         profile_perturbation=.2):
    """Initialize CPU64 head only, before optimizer construction or gradients.

    Count-free H/encoder parameters are unchanged. The caller owns fit ancestry;
    this array-only function cannot establish patient/source membership itself.
    Returned metadata contains a digest, never raw training summaries.
    """
    genes=tuple(learner.gene_ids)
    means=np.asarray(fit_gene_means)
    if (means.dtype!=np.float64 or means.shape!=(len(genes),) or not len(genes)
            or not np.isfinite(means).all() or np.any(means<0)):
        raise ValueError("ordered finite nonnegative float64 fitting gene means required")
    if type(seed) is not int or not 0<=seed<2**63:
        raise ValueError("bounded nonnegative private seed required")
    if (not math.isfinite(epsilon) or epsilon<=0 or not math.isfinite(profile_perturbation)
            or not 0<profile_perturbation<1):
        raise ValueError("positive initialization-only epsilon and perturbation in(0,1) required")
    q=means+epsilon
    total=float(q.sum())
    if not np.isfinite(q).all() or not math.isfinite(total) or total<=0:
        raise ValueError("initial mean scale overflow")
    head=learner.head
    if learner.arm=='profile':
        alpha,W,eta=head.alpha,head.W,head.eta
        if alpha.ndim!=1 or W.ndim!=2 or eta.ndim!=2 or W.shape[0]!=len(alpha) or W.shape[1]!=eta.shape[0] or eta.shape[1]!=len(genes):
            raise ValueError("profile head dimensions disagree")
        K=eta.shape[0]
        pi=np.arange(1,K+1,dtype=np.float64);pi/=pi.sum()
        b=q/total
        rng=np.random.default_rng(seed)
        r=rng.normal(size=(K,len(genes)))
        r-=(r*b).sum(1)[:,None]
        r-=(pi[:,None]*r).sum(0)[None,:]
        bound=float(np.abs(r).max())
        if bound:r*=profile_perturbation/bound
        B=b[None,:]*(1+r)
        aa=np.zeros(tuple(alpha.shape),dtype=np.float64);aa[-1]=math.log(total)
        ww=np.zeros(tuple(W.shape),dtype=np.float64);ww[-1]=np.log(pi)
        ee=np.log(B)
        updates=((alpha,aa),(W,ww),(eta,ee))
    elif learner.arm=='mil':
        D=head.D
        if D.ndim!=2 or D.shape[0]<1 or D.shape[1]!=len(genes):
            raise ValueError("unrestricted decoder dimensions disagree")
        dd=np.zeros(tuple(D.shape),dtype=np.float64);dd[-1]=np.log(q)
        updates=((D,dd),)
    else:
        raise ValueError("profile or mil arm required")
    # Validate every target and complete proposed value before the first mutation.
    for parameter,value in updates:
        if (not isinstance(parameter,torch.nn.Parameter) or parameter.device.type!='cpu'
                or parameter.dtype!=torch.float64 or parameter.grad is not None
                or tuple(parameter.shape)!=value.shape or not np.isfinite(value).all()):
            raise ValueError("fresh CPU64 head parameters without existing gradients required")
    tensors=[torch.tensor(value,dtype=torch.float64) for _,value in updates]
    with torch.no_grad():
        for (parameter,_),tensor in zip(updates,tensors):parameter.copy_(tensor)
    return dict(schema='virtualst.native_count_initialization.v001',arm=learner.arm,
        policy='same constant per-gene mean; unequal seeded simplex profiles/gates when nondegenerate',
        fitting_mean_sha256=hashlib.sha256(means.tobytes()).hexdigest(),seed=seed,
        epsilon_initialization_only=float(epsilon),profile_perturbation=float(profile_perturbation),
        original_ridge_reference='capture AFTER initialization; retain throughout all updates',
        fitting_updates=0,biological_file_reads=0)
