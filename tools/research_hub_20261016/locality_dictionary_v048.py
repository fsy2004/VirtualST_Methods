"""H-only entropy-calibrated dictionary assignments; no low-dimensional t-SNE map."""
import numpy as np
from scipy.special import logsumexp
from tools.research_hub_20261016.morphology_count_v048 import ImageDictionary


def entropy_probabilities(distance, perplexity):
    distance=np.asarray(distance,float)
    if not 1<perplexity<distance.shape[1]:raise ValueError('perplexity must lie strictly between1 and dictionary size')
    d=distance-distance.min(axis=1,keepdims=True)
    nearest=d==0;ties=nearest.sum(1);floor=ties>=perplexity
    answer=np.zeros_like(d);answer[floor]=nearest[floor]/ties[floor,None]
    active=~floor;da=d[active]
    if len(da):
        gap=np.where(da>0,da,np.inf).min(1)
        lo=np.zeros(len(da));hi=(np.log(distance.shape[1])+32.)/gap
        target=np.log(perplexity)
        for _ in range(64):
            beta=(lo+hi)/2;logp=-beta[:,None]*da
            logp-=logsumexp(logp,axis=1,keepdims=True);p=np.exp(logp)
            entropy=-np.sum(p*logp,axis=1)
            higher=entropy>target;lo=np.where(higher,beta,lo);hi=np.where(higher,hi,beta)
        logp=-((lo+hi)/2)[:,None]*da;logp-=logsumexp(logp,axis=1,keepdims=True)
        answer[active]=np.exp(logp)
    return answer,dict(equal_distance_floor_rows=int(floor.sum()))


def integrate_local(dictionary:ImageDictionary,tokens,weights,*,perplexity):
    """Integrate each support separately; bounded TV output, no NTVF tensor."""
    result=[];floor=0
    for x,w in zip(np.asarray(tokens,float),np.asarray(weights,float)):
        z=(x-dictionary.center)/dictionary.scale
        distance=np.maximum(np.sum(z*z,axis=1)[:,None]+np.sum(dictionary.anchors**2,axis=1)[None,:]-2*z@dictionary.anchors.T,0)
        rho,info=entropy_probabilities(distance,perplexity)
        result.append((w/w.sum())@rho);floor+=info['equal_distance_floor_rows']
    return np.stack(result),dict(equal_distance_floor_rows=floor,perplexity=perplexity)


def save_local_predictor(path,dictionary,response_mean,*,perplexity):
    np.savez(path,center=dictionary.center,scale=dictionary.scale,anchors=dictionary.anchors,
             bandwidth2=dictionary.bandwidth2,response_mean=response_mean,perplexity=float(perplexity))


def predict_local_saved(path,tokens,weights):
    with np.load(path,allow_pickle=False) as data:
        dictionary=ImageDictionary(data['center'],data['scale'],data['anchors'],float(data['bandwidth2']))
        s,_=integrate_local(dictionary,tokens,weights,perplexity=float(data['perplexity']))
        return s@data['response_mean']
