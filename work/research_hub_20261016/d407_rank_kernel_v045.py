"""Dynamic36/72 source-only exact tissue kernel; no numerical work on import."""
import time
import numpy as np
from work.research_hub_20261016 import d407_kernel_response_v045 as K


class _ReservedTiles:
    """Pair-level allocation reserved; every tile still checks absolute time."""
    def __init__(self,budget):
        self.budget=budget

    def check(self,qualification=False,allocate=0):
        deadline=getattr(self.budget,'deadline',float('inf')) if qualification else getattr(self.budget,'learning_deadline',float('inf'))
        K.require(time.monotonic() < deadline,'EXACT_KERNEL_TILE_DEADLINE')


def spot_kernel(x,xn,w,c,y,yn,v,d,bandwidth,budget,diagnostic,qualification=False):
    budget.check(qualification,allocate=64*64*8*4)
    answer=K.spot_kernel(x,xn,w,c,y,yn,v,d,bandwidth,_ReservedTiles(budget),diagnostic,qualification)
    budget.check(qualification)
    return answer


def preprocess(bank, fields, budget):
    rows=[r for f in fields for r in f['rows']];n=len(rows)
    mass=np.concatenate([np.full(len(f['rows']),1/(len(fields)*len(f['rows']))) for f in fields])
    mean=np.zeros((2,768))
    for row,q in zip(rows,mass):
        t,w=K.raw_row(bank,row,budget)
        mean[0]+=q*(w@t[0]);mean[1]+=q*t[1].mean(0)
    variance=np.zeros(2)
    for row,q in zip(rows,mass):
        t,w=K.raw_row(bank,row,budget)
        variance[0]+=q*(w@np.sum((t[0]-mean[0])**2,axis=1))/768
        variance[1]+=q*np.mean(np.sum((t[1]-mean[1])**2,axis=1))/768
    K.require(np.isfinite(variance).all() and (variance >= 0).all(),'scalar role RMS')
    scale=np.sqrt(variance);scale[scale == 0]=1.
    budget.check(allocate=8*n*196*768*2)
    local=np.empty((n,196,768));context=np.empty((n,768));weights=np.empty((n,196))
    for i,row in enumerate(rows):
        t,w=K.raw_row(bank,row,budget)
        local[i]=(t[0]-mean[0])/scale[0];context[i]=(t[1].mean(0)-mean[1])/scale[1];weights[i]=w
    mu=np.einsum('i,ij,ijk->k',mass,weights,local)
    second=np.einsum('i,ij,ij->',mass,weights,np.sum(local*local,axis=2))
    cm=mass@context;cs=mass@np.sum(context*context,axis=1)
    bandwidth=np.maximum(2*np.asarray([second-mu@mu,cs-cm@cm]),1e-8)
    a=dict(role_mean=mean,role_scale=scale,bandwidth_squared=bandwidth,source_local=local,
           source_context=context,source_weights=weights,source_norms=np.sum(local*local,axis=2))
    diagnostic=dict(maximum_negative_distance_clamp=0.)
    kernel=np.empty((n,n))
    for i in range(n):
        for j in range(i,n):
            kernel[i,j]=kernel[j,i]=spot_kernel(local[i],a['source_norms'][i],weights[i],context[i],
                local[j],a['source_norms'][j],weights[j],context[j],bandwidth,budget,diagnostic)
    budget.check();z=K.eigen_span(kernel,a,diagnostic)
    return a,z,diagnostic


def cross_features(a, field, budget, qualification=False):
    """Whole independent H field; no target RNA, fitted scales or marginal update."""
    K.require(isinstance(field,K.HField) and field.ids == field.complete_ids and len(field.ids) == len(set(field.ids)) == 36,
              'complete typed ROI36')
    K.require(field.tokens.shape == (36,2,197,768) and field.weights.shape == (36,196),'H field shapes')
    budget.check(qualification,allocate=field.tokens.nbytes+field.weights.nbytes)
    K.require(K.array_sha(field.tokens) == field.tokens_sha256 and K.array_sha(field.weights) == field.weights_sha256,'H payload identities')
    bank=type('ProvidedH',(),{'data':dict(tokens=field.tokens,weights=field.weights)})()
    n=len(a['source_local']);result=np.empty((36,a['kernel_Q'].shape[1]));diag=dict(maximum_negative_distance_clamp=0.)
    for i in range(36):
        t,w=K.raw_row(bank,i,budget,qualification)
        local=np.ascontiguousarray((t[0]-a['role_mean'][0])/a['role_scale'][0]);norm=np.sum(local*local,axis=1)
        context=(t[1].mean(0)-a['role_mean'][1])/a['role_scale'][1];row=np.empty(n)
        for j in range(n):
            row[j]=spot_kernel(local,norm,w,context,a['source_local'][j],a['source_norms'][j],a['source_weights'][j],
                a['source_context'][j],a['bandwidth_squared'],budget,diag,qualification)
        result[i]=(row@a['kernel_Q'])/np.sqrt(a['kernel_lambda'])
    K.require(np.isfinite(result).all(),'finite exact cross features')
    budget.check(qualification)
    return result,diag
