"""Strong convex native-risk control using the identical fixed H dictionary."""
import numpy as np
from scipy.optimize import nnls


def fit_direct(distributions, counts, masks, prior_mean, *, penalty):
    """Equal-source observed-entry MSE + explicit shrinkage to prior response."""
    if penalty<=0:raise ValueError('positive declared shrinkage penalty required')
    s=np.concatenate(distributions);y=np.concatenate(counts);m=np.concatenate(masks).astype(bool)
    D=len(distributions);V=s.shape[1];G=y.shape[1]
    weights=np.concatenate([np.full(len(x),1/(D*np.asarray(mask).sum())) for x,mask in zip(distributions,masks)])
    baseline=np.broadcast_to(prior_mean,(G,));response=np.empty((V,G));kkt=[]
    for g in range(G):
        take=m[:,g];rootw=np.sqrt(weights[take]);A=s[take]*rootw[:,None];b=y[take,g]*rootw
        augmented=np.vstack((A,np.sqrt(penalty)*np.eye(V)))
        target=np.concatenate((b,np.sqrt(penalty)*np.full(V,baseline[g])))
        coef,_=nnls(augmented,target,maxiter=20*V)
        gradient=A.T@(A@coef-b)+penalty*(coef-baseline[g])
        residual=np.where(coef>1e-10,np.abs(gradient),np.maximum(-gradient,0))
        kkt.append(float(residual.max()));response[:,g]=coef
    risk=float(np.sum(weights[:,None]*np.where(m,(s@response-y)**2,0)))
    return dict(response=response,native_training_risk=risk,maximum_kkt_residual=max(kkt),penalty=penalty)
