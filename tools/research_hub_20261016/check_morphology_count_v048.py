"""Independent finite oracles and changed prediction-functional checks, invented only."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp
from tools.research_hub_20261016.morphology_count_v048 import (
    fit_dictionary, sample_joint, tilted_dirichlet_step, save_predictor, predict_saved)

ROOT=Path(__file__).resolve().parents[2]

def two_profile_oracle(total, exposure, a0, b0, alpha):
    """Integrate W and analytically integrate both Gamma profiles; no Gibbs reuse."""
    allocations=np.arange(total+1)
    def weights(w):
        n=allocations
        return (gammaln(total+1)-gammaln(n+1)-gammaln(total-n+1)
                +(n+alpha-1)*np.log(w)+(total-n+alpha-1)*np.log1p(-w)
                +gammaln(a0+n)-(a0+n)*np.log(b0+exposure*w)
                +gammaln(a0+total-n)-(a0+total-n)*np.log(b0+exposure*(1-w)))
    shift=max(logsumexp(weights(w)) for w in np.linspace(.001,.999,1000))
    def integrand(w, moment):
        logp=weights(w);n=allocations
        means=np.ones_like(n,float) if moment==0 else (w*(a0+n)/(b0+exposure*w)+(1-w)*(a0+total-n)/(b0+exposure*(1-w)))
        return float(np.exp(logp-shift)@means)
    z=quad(lambda w:integrand(w,0),0,1,epsabs=1e-10,epsrel=1e-10)[0]
    return quad(lambda w:integrand(w,1),0,1,epsabs=1e-10,epsrel=1e-10)[0]/z

def main():
    start=time.perf_counter();rng=np.random.default_rng(405)
    out=ROOT/'work/research_hub_20261016/morphology_count_v048';out.mkdir(exist_ok=True)
    # First settle the NEW W/profile joint, not a repetition of the old fixed-Q oracle.
    oracle=two_profile_oracle(6,2,1.,.2,1.)
    post=sample_joint([np.ones((2,1))],[np.array([[2],[4]])],[np.ones((2,1),bool)],5.,
                      programs=2,mapping_concentration=2.,burn=2000,draws=12000,
                      models=[dict(scope='none',kappa=None,prior=1.)])
    mean=float(post.response_mean[0,0]);batches=post.response_samples[:,0,0].reshape(24,-1).mean(1)
    se=float(batches.std(ddof=1)/np.sqrt(len(batches)))
    product=float((post.mapping_mean@post.theta_mean)[0,0])
    assert abs(mean-oracle)<max(.025,5*se),(mean,oracle,se)
    # Independent tilted Beta quadrature checks actual invariant transition.
    a=np.array([[2.,3.]]);c=np.array([[.3,8.]])
    norm=quad(lambda w:w*(1-w)**2*np.exp(-.3*w-8*(1-w)),0,1)[0]
    exact=quad(lambda w:w*w*(1-w)**2*np.exp(-.3*w-8*(1-w)),0,1)[0]/norm
    w=np.array([[.5,.5]]);values=[]
    for t in range(22000):
        w=tilted_dirichlet_step(w,a,c,rng)
        if t>=2000:values.append(w[0,0])
    tilted=float(np.mean(values));assert abs(tilted-exact)<.012
    # Same image content duplicated with split integration weight must be identical.
    tokens=rng.normal(size=(6,9,4));weights=np.ones((6,9))
    dictionary=fit_dictionary([tokens[:3],tokens[3:]],[weights[:3],weights[3:]],4)
    s=dictionary.integrate(tokens,weights)
    sd=dictionary.integrate(np.repeat(tokens,2,axis=1),np.repeat(weights/2,2,axis=1))
    duplication=float(np.max(abs(s-sd)));assert duplication<1e-14
    W=rng.dirichlet(np.ones(3),size=4);theta=rng.gamma(2,2,size=(3,5));mu=s@W@theta
    mask=rng.uniform(size=mu.shape)>.2;e=rng.uniform(.5,1.5,size=(6,5))
    coefficients=s.T@((mask*e)@theta.T)
    exposure_error=abs(float(np.sum(W*coefficients)-np.sum(mask*e*mu)))
    assert exposure_error<1e-10
    perm=[2,0,1];assert np.allclose(s@W[:,perm]@theta[perm],mu)
    # Whole H -> joint fit -> H-only saved predictor on invented counts only.
    ys=rng.poisson(mu)
    fitted=sample_joint([s[:3],s[3:]],[ys[:3],ys[3:]],[mask[:3],mask[3:]],3.,
                        programs=3,burn=200,draws=800,models=[dict(scope='none',kappa=None,prior=1.)])
    target=out/'invented_predictor.npz';save_predictor(target,dictionary,fitted)
    reload_error=float(np.max(abs(predict_saved(target,tokens,weights)-fitted.predict(s))))
    assert reload_error==0
    report=dict(status='PASS_SCOPED_CONSTRUCTED_ONLY',synthetic=True,real_data_reads=0,real_fits=0,
                joint_posterior=dict(exact_mean=oracle,sampled_mean=mean,batch_se=se,product_of_means=product,
                                     joint_error=mean-oracle,product_error=product-oracle),
                tilted_beta=dict(exact_mean=exact,sampled_mean=tilted),
                duplication_error=duplication,exposure_identity_error=exposure_error,reload_error=reload_error,
                seconds=time.perf_counter()-start,
                remaining=['source-activity joint mixing and larger constructed transfer regimes',
                           'full original-paper coverage and actual dictionary computational seam',
                           'strong direct-dictionary comparator and real efficacy'])
    report['source_pins']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'tools/research_hub_20261016/morphology_count_v048.py']}
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
