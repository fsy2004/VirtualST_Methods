"""Patient-balanced native objective and exact old-state allocation reference."""
import torch


def weights(cases,spec):
    if not cases: raise ValueError('Training cases required')
    denominators={}
    for c in cases:
        c.validate(spec)
        denominators[c.patient_id]=denominators.get(c.patient_id,0)+int(c.observed.sum())
    if any(v==0 for v in denominators.values()): raise ValueError('Patient without observed entries')
    return [1.0/(len(denominators)*denominators[c.patient_id]) for c in cases]


def regularizer(model,strength=0.):
    if strength<0: raise ValueError('Nonnegative penalty required')
    if model.spec.mode not in ('dynamic','local'): return model.V.sum()*0
    d=model.D-model.D.mean(1,keepdim=True)
    return strength*(d.square().sum()+model.S.square().sum())


def marginal_loss(model,cases,penalty=0.):
    result=regularizer(model,penalty)
    for c,w in zip(cases,weights(cases,model.spec)):
        mu=model.native_mean(c.image)[c.observed]
        y=c.counts[c.observed]
        result=result+w*(mu-y*mu.log()).sum()
    return result


def allocation_loss(model,old_model,cases,penalty=0.):
    if model.spec!=old_model.spec or model.spec.mode=='direct': raise ValueError('Allocation requires matching mixture models')
    result=regularizer(model,penalty)
    for c,w in zip(cases,weights(cases,model.spec)):
        with torch.no_grad():
            old=old_model.components(c.image)
            old_mu=c.image.overlap@old['field']
            if not bool((old_mu>0).all()) or not bool(torch.isfinite(old_mu).all()): raise FloatingPointError('Invalid old mean')
            y=torch.where(c.observed,c.counts,torch.zeros_like(c.counts))
            ratio=torch.where(c.observed,y/old_mu,torch.zeros_like(y))
            z=old['a'][:,:,None]*old['B']*(c.image.overlap.T@ratio)[:,None,:]
            exposure=c.image.overlap.T@c.observed.to(torch.float64)
        now=model.components(c.image)
        rate=now['a'][:,:,None]*now['B']
        result=result+w*(exposure[:,None,:]*rate-z*(now['a'].log()[:,:,None]+torch.log_softmax(now['logits'],dim=-1))).sum()
    return result
