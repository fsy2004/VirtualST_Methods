"""Bounded exact finite-source/programme reference, not a full H learner.

Actual model: discrete positive mean-one source scale; local Gamma integrated
exactly. This is NOT exact integration of a continuous Gamma source prior.
Dense posterior storage and autograd restrict this reference to small inputs.
"""
import itertools
import torch


def source_joint(eta, edges, b, W, shape, y, observed, scales, weights):
    """One independent source, all its supports; never sum per-spot source logs.

    Returns h[q,i,z] = log p_i(z|H) + log p(Y_i|z,T=q) and
    a SINGLE source-level log p(T=q). Missing counts never enter arithmetic.
    Input natural potentials already came from a caller's lawful H map.
    """
    n, P = eta.shape
    G = len(b)
    tensors = (eta,edges,b,W,shape,y,scales,weights)
    if any(t.dtype != torch.float64 or t.device.type != 'cpu' for t in tensors):
        raise ValueError('CPU float64 reference only')
    if n < 1 or G < 1 or not 1 <= P <= 8 or not 1 <= len(scales) <= 16:
        raise ValueError('exact reference caps P<=8,Q<=16')
    if b.ndim != 1 or scales.ndim != 1 or weights.ndim != 1:
        raise ValueError('intercept/source vectors must have rank one')
    if edges.shape != (n,P-1) or W.shape != (G,P) or y.shape != (n,G) or observed.shape != y.shape or observed.dtype != torch.bool:
        raise ValueError('shape/mask contract')
    if shape.shape != (G,) or weights.shape != scales.shape:
        raise ValueError('dispersion/source shape')
    if not all(bool(torch.isfinite(t).all()) for t in (eta,edges,b,W,shape,scales,weights)):
        raise ValueError('finite model parameters')
    if not bool((shape>=1e-8).all() and (scales>0).all() and (weights>0).all()):
        raise ValueError('numerical reference domain shape>=1e-8; positive scales/weights')
    if not torch.allclose(weights.sum(),weights.new_tensor(1.),atol=1e-12,rtol=0) or not torch.allclose(weights@scales,weights.new_tensor(1.),atol=1e-12,rtol=0):
        raise ValueError('source prior normalized and mean-one required')
    obs_y = y[observed]
    if not bool(torch.isfinite(obs_y).all() and (obs_y>=0).all() and (obs_y==obs_y.floor()).all()):
        raise ValueError('observed native integer counts')
    z = eta.new_tensor(list(itertools.product([0.,1.],repeat=P)))
    prior = eta@z.T + edges@(z[:,:-1]*z[:,1:]).T
    prior = prior-torch.logsumexp(prior,dim=1,keepdim=True)
    log_rate = b[None,:]+z@W.T
    qrows = []
    for t in scales:
        rows=[]
        for i in range(n):
            ix=observed[i]
            yy, rr = y[i,ix],shape[ix]
            logmu = log_rate[:,ix]+t.log()
            logden = torch.logaddexp(rr.log()[None,:],logmu)
            logp=(torch.lgamma(yy+rr)-torch.lgamma(rr)-torch.lgamma(yy+1)
                  +rr*(rr.log()-logden)+yy*(logmu-logden)).sum(1)
            rows.append(prior[i]+logp)
        qrows.append(torch.stack(rows))
    joint = torch.stack(qrows)
    if not bool(torch.isfinite(joint).all()):
        raise FloatingPointError('nonfinite derived exact-reference likelihood')
    return joint,weights.log(),z


def _validate_joint(joint, log_source):
    if joint.ndim != 3 or log_source.ndim != 1 or joint.shape[0] != len(log_source) or min(joint.shape) < 1:
        raise ValueError('Q,N,state likelihood and Q source-vector shapes required')
    # NB with positive parameters has full support. Impossible-state -inf terms
    # belong to a different contract; reject rather than silently form 0*(-inf).
    if not bool(torch.isfinite(joint).all() and torch.isfinite(log_source).all()):
        raise ValueError('finite full-support log probabilities required')
    if not torch.allclose(torch.logsumexp(log_source,0),log_source.new_tensor(0.),atol=1e-10,rtol=0):
        raise ValueError('normalized source log weights required')


def exact_loglik(joint, log_source):
    _validate_joint(joint,log_source)
    scores=_source_scores(joint,log_source)
    return torch.logsumexp(scores,dim=0)


def _source_scores(joint,log_source):
    scores=log_source+torch.logsumexp(joint,dim=2).sum(1)
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError('nonfinite source aggregation')
    return scores


@torch.no_grad()
def exact_posterior(joint,log_source):
    _validate_joint(joint,log_source)
    loga=torch.logsumexp(joint,dim=2)
    u=(joint-loga[:,:,None]).exp()
    v=_source_scores(joint,log_source).softmax(0)
    return v.detach(),u.detach()


def tight_negative_surrogate(joint,log_source,posterior):
    """Expected complete NLL minus entropy, tangent at frozen exact posterior.

    The entropy is H(v)+sum_q v_q sum_i H(u_iq), not H(v) per spot.
    Positive finite softmax arrays expected for this bounded reference.
    """
    _validate_joint(joint,log_source)
    v,u=posterior
    if v.requires_grad or u.requires_grad or u.shape != joint.shape or v.shape != log_source.shape:
        raise ValueError('frozen exact posterior shape')
    if not bool(torch.isfinite(v).all() and torch.isfinite(u).all()):
        raise ValueError('finite posterior')
    if bool((v<0).any() or (u<0).any()) or not torch.allclose(v.sum(),v.new_tensor(1.),atol=1e-10,rtol=0) or not torch.allclose(u.sum(2),torch.ones_like(u[:,:,0]),atol=1e-10,rtol=0):
        raise ValueError('normalized posterior')
    # xlogy handles probability zero without undefined zero*log(0).
    complete=-(v*log_source).sum()-(v[:,None,None]*u*joint).sum()
    neg_entropy=torch.special.xlogy(v,v).sum()+(v[:,None,None]*torch.special.xlogy(u,u)).sum()
    return complete+neg_entropy
