"""Native count learning from a fixed image-distribution dictionary.

Tokens are integration points, not independent biological random states.
RNA learns a simplex dictionary-to-program map jointly with positive profiles.
All examples/checks are constructed; this file admits no real study.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from tools.research_hub_20261016.shared_morphology_adaptive_v047 import model_prior, activity_log_factor
from tools.research_hub_20261016.shared_morphology_construction_v047 import rescale_parameters


@dataclass
class ImageDictionary:
    center: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    bandwidth2: float

    def integrate(self, tokens, weights):
        z=(np.asarray(tokens,float)-self.center)/self.scale
        distance=np.sum((z[...,None,:]-self.anchors)**2,axis=-1)
        logp=-distance/(2*self.bandwidth2)
        rho=np.exp(logp-logsumexp(logp,axis=-1,keepdims=True))
        w=np.asarray(weights,float);w=w/w.sum(axis=-1,keepdims=True)
        return np.einsum('it,itv->iv',w,rho)


def fit_dictionary(source_tokens, source_weights, size):
    """Source-balanced centering/within variance; full-feature farthest anchors."""
    means=[]; variances=[]; points=[]
    for tokens, weights in zip(source_tokens,source_weights):
        x=np.asarray(tokens,float); w=np.asarray(weights,float)
        w=w/w.sum(axis=1,keepdims=True)/len(x)
        mean=np.einsum('it,itf->f',w,x)
        means.append(mean);variances.append(np.einsum('it,itf->f',w,(x-mean)**2))
        points.append(x[w>0])
    center=np.mean(means,axis=0);variance=np.mean(variances,axis=0)
    # Constant dimensions remain constant and contribute zero distance.
    scale=np.where(variance>0,np.sqrt(variance),1.)
    z=(np.concatenate(points)-center)/scale
    selected=[int(np.argmax(np.sum(z*z,axis=1)))]
    nearest=np.sum((z-z[selected[0]])**2,axis=1)
    for _ in range(1,size):
        j=int(np.argmax(nearest))
        if nearest[j]==0:raise ValueError('dictionary size exceeds distinct image points')
        selected.append(j);nearest=np.minimum(nearest,np.sum((z-z[j])**2,axis=1))
    anchors=z[selected]
    distances=np.sum((anchors[:,None]-anchors[None,:])**2,axis=-1)
    bandwidth2=float(np.median(distances[np.triu_indices(size,1)])/2)
    if bandwidth2<=0:raise ValueError('at least two distinct dictionary anchors required')
    return ImageDictionary(center,scale,anchors,bandwidth2)


def tilted_dirichlet_step(current, shapes, coefficients, rng):
    """Invariant auxiliary-variable step for Dir(shapes) exp(-c dot w)."""
    rate=(coefficients.max(axis=1,keepdims=True)-coefficients)*current
    auxiliary=rng.poisson(rate)
    draw=rng.gamma(shapes+auxiliary,1.)
    return draw/draw.sum(axis=1,keepdims=True)


def allocate_counts(s, W, theta, counts, observed, rng):
    """Exact two-stage multinomial; never allocate an N x V x K x G tensor."""
    q=s@W; N,K=q.shape;G=theta.shape[1]
    n_rg=np.zeros((K,G),np.int64);n_ir=np.zeros((N,K),np.int64)
    for i,g in zip(*np.nonzero(observed & (counts>0))):
        prob=q[i]*theta[:,g];prob=prob/prob.sum()
        n=rng.multinomial(int(counts[i,g]),prob)
        n_rg[:,g]+=n;n_ir[i]+=n
    n_vr=np.zeros_like(W,dtype=np.int64)
    for i,k in zip(*np.nonzero(n_ir)):
        prob=s[i]*W[:,k];prob=prob/prob.sum()
        n_vr[:,k]+=rng.multinomial(int(n_ir[i,k]),prob)
    return n_rg,n_vr


@dataclass
class NativePosterior:
    response_mean: np.ndarray
    response_samples: np.ndarray
    model_probabilities: np.ndarray
    theta_mean: np.ndarray
    mapping_mean: np.ndarray
    models: list

    def predict(self, image_distribution):
        return np.asarray(image_distribution)@self.response_mean

    def save(self, path):
        # Deployment needs neither source effects, counts, masks, nor a sampler.
        np.savez(path,response_mean=self.response_mean)


def save_predictor(path, dictionary, posterior):
    np.savez(path,center=dictionary.center,scale=dictionary.scale,
             anchors=dictionary.anchors,bandwidth2=dictionary.bandwidth2,
             response_mean=posterior.response_mean)


def predict_saved(path, tokens, weights):
    with np.load(path,allow_pickle=False) as data:
        dictionary=ImageDictionary(data['center'],data['scale'],data['anchors'],float(data['bandwidth2']))
        return dictionary.integrate(tokens,weights)@data['response_mean']


def sample_joint(distributions, counts, masks, prior_mean, *, programs=2,
                 profile_shape=1., mapping_concentration=1., burn=500, draws=2000,
                 seed=405, models=None, allocator=allocate_counts):
    models=model_prior() if models is None else models
    sizes=[len(s) for s in distributions]
    s=np.concatenate(distributions).astype(float)
    y=np.concatenate(counts);mask=np.concatenate(masks).astype(bool)
    if np.any(y[mask]<0) or np.any(y[mask]!=np.floor(y[mask])):
        raise ValueError('observed native counts must be nonnegative integers')
    if np.any(s<0) or not np.allclose(s.sum(1),1):
        raise ValueError('image distributions must lie on the simplex')
    y=np.where(mask,y,0).astype(np.int64)
    group=np.repeat(np.arange(len(sizes)),sizes);D=len(sizes);V=s.shape[1];G=y.shape[1]
    rng=np.random.default_rng(seed);alpha=np.full((V,programs),mapping_concentration/programs)
    a0=np.full((programs,G),profile_shape);b0=a0/np.broadcast_to(prior_mean,a0.shape)
    if np.any(b0<=0) or not np.isfinite(b0).all():raise ValueError('proper positive profile prior required')
    W=np.stack([rng.dirichlet(a) for a in alpha]);theta=rng.gamma(a0,1/b0)
    total=np.stack([y[group==d].sum(0) for d in range(D)])
    response=[];theta_sum=np.zeros_like(theta);W_sum=np.zeros_like(W);prob_sum=np.zeros(len(models))
    for iteration in range(burn+draws):
        n_rg,n_vr=allocator(s,W,theta,y,mask,rng)
        q=s@W;mu=q@theta
        intensity=np.stack([(mask[group==d]*mu[group==d]).sum(0) for d in range(D)])
        logp=np.array([np.log(m['prior'])+activity_log_factor(total,intensity,m) for m in models])
        prob=np.exp(logp-logsumexp(logp));model=models[int(rng.choice(len(models),p=prob))]
        scope=model['scope']
        if scope=='none':e=np.ones((D,G))
        else:
            t,v=(total.sum(1,keepdims=True),intensity.sum(1,keepdims=True)) if scope=='shared' else (total,intensity)
            k=model['kappa'];e=rng.gamma(k+t,1/(k+v))
        exposure=mask*e[group]
        theta=rng.gamma(a0+n_rg,1/(b0+q.T@exposure))
        if scope!='none':theta,e=rescale_parameters(theta,e,a0,b0,model['kappa'],rng,scope)
        exposure=mask*e[group]
        coefficients=s.T@(exposure@theta.T)
        W=tilted_dirichlet_step(W,alpha+n_vr,coefficients,rng)
        if iteration>=burn:
            response.append(W@theta);theta_sum+=theta;W_sum+=W;prob_sum+=prob
    samples=np.stack(response)
    return NativePosterior(samples.mean(0),samples,prob_sum/draws,theta_sum/draws,W_sum/draws,models)
