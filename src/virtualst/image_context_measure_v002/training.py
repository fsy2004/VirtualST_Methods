"""Joint old-state image VJP replay with rollback and patient weighting."""
from copy import deepcopy
from contextlib import ExitStack
import torch

def fit(system,cases,steps=1,lr=1e-3):
    model=system.model; spec=model.spec; block=system.limits.row_block
    if any(m.training for m in model.modules()): raise ValueError('Deterministic eval policy required')
    if type(steps)!=int or steps<1 or not cases or lr<=0: raise ValueError('Schedule')
    denominators={}
    for case in cases:
        case.validate(spec); denominators[case.patient_id]=denominators.get(case.patient_id,0)+int(case.observed.sum())
    if any(x==0 for x in denominators.values()): raise ValueError('Empty patient')
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=lr); receipt=[]
    for step in range(steps):
        old=deepcopy(model.state_dict()); oldopt=deepcopy(optimizer.state_dict()); optimizer.zero_grad(set_to_none=True)
        system.ledger.add('joint_attempts')
        try:
            with ExitStack() as stack:
                for bank in {id(c.scene.bank):c.scene.bank for c in cases}.values(): stack.enter_context(bank.lease())
                versions=tuple((id(p),p._version) for p in model.parameters()); total=0.
                for case in cases:
                    scene=case.scene
                    f=model.features(scene,block,detach_chunks=True)
                    f=f.detach().requires_grad_(True)
                    for start in range(0,len(f),block):
                        stop=min(start+block,len(f)); mu=model.rows(f,scene.graph,start,stop); mask=case.observed[start:stop]
                        pred=mu[mask]; y=case.counts[start:stop][mask]
                        loss=(pred-y*pred.log()).sum()/denominators[case.patient_id]/len(denominators)
                        if not bool(torch.isfinite(loss)): raise FloatingPointError('Loss')
                        loss.backward(); total+=float(loss.detach())
                    for start in range(0,len(f),block):
                        if versions!=tuple((id(p),p._version) for p in model.parameters()): raise ValueError('Old state changed')
                        stop=min(start+block,len(f)); value=model.tail(scene.bank.rows(scene.case_id,start,stop))
                        if not torch.equal(value.detach(),f.detach()[start:stop]): raise ValueError('Replay forward changed')
                        value.backward(f.grad[start:stop])
                if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in params): raise FloatingPointError('Joint gradients')
                optimizer.step()
                if any(not bool(torch.isfinite(p).all()) for p in params): raise FloatingPointError('Joint update')
            system.ledger.add('joint_commits'); receipt.append({'step':step,'loss':total})
        except Exception:
            model.load_state_dict(old); optimizer.load_state_dict(oldopt); optimizer.zero_grad(set_to_none=True); system.ledger.add('joint_rollbacks'); raise
    return receipt


